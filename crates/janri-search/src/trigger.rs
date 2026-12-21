//! Adaptive search trigger gating (`SearchTriggerConfig`, `TriggerReason`, `should_trigger_search`).
//!
//! Decides purely from public table state and `PublicObs` base policy/value outputs whether
//! a decision warrants posterior belief sampling and blind 1~2 turn rollout evaluation.

use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, TieBreakPolicy, V2Action, V2DecodedAction,
    V2LegalMask, V2TileFamily,
};
use janri_nn::{InferenceOutput, V2InferenceOutput};
use serde::{Deserialize, Serialize};

/// Diagnostic reason explaining why posterior rollout search was triggered at the root decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TriggerReason {
    /// Policy Shannon entropy over legal actions exceeded `min_entropy_nats`.
    HighPolicyEntropy,
    /// Top-1 minus Top-2 legal action probability margin was within `top2_prob_gap_max`.
    CloseTop2Margin,
    /// All-Last (or West extension) decision with tight score boundaries affecting final placement.
    AllLastRankBoundary,
    /// `HORA` and `PASS` are simultaneously legal while placement/points are not comfortably locked in 1st.
    MinogashiCheck,
}

const fn default_max_skip_top1_prob() -> f32 {
    0.85
}

/// Thresholds controlling selective activation of posterior rollout search.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchTriggerConfig {
    /// Minimum policy Shannon entropy (in nats) over legal actions to trigger search (`0.85` default).
    pub min_entropy_nats: f32,
    /// Maximum probability gap `p_top1 - p_top2` between the top two legal actions to trigger search.
    pub top2_prob_gap_max: f32,
    /// Fast-path skip threshold (`0.85` default): whenever `p_top1 >= max_skip_top1_prob`,
    /// skip posterior rollout search except on explicit `MinogashiCheck` (`HORA` vs `PASS`).
    #[serde(default = "default_max_skip_top1_prob")]
    pub max_skip_top1_prob: f32,
    /// Trigger search in All-Last (or West sudden-death) whenever the player is in a close point race.
    pub always_in_all_last_close_race: bool,
    /// Point distance threshold defining a close placement race in All-Last (`8,000` = 1 Mangan).
    pub close_race_point_margin: i32,
    /// Always evaluate `HORA` vs `PASS` (`Minogashi` / 見逃し) when not comfortably locked in 1st place.
    pub always_on_minogashi_check: bool,
}

impl Default for SearchTriggerConfig {
    fn default() -> Self {
        Self {
            min_entropy_nats: 0.85,
            top2_prob_gap_max: 0.22,
            max_skip_top1_prob: 0.85,
            always_in_all_last_close_race: true,
            close_race_point_margin: 8_000,
            always_on_minogashi_check: true,
        }
    }
}

/// Compute `observer_seat`'s current 0-based table rank (`0 = 1st .. 3 = 4th`) and point margins
/// strictly from public `kyoku.scores` and ruleset tie-break rules.
#[inline]
fn observer_rank_and_margins(kyoku: &KyokuState, observer_seat: u8) -> (usize, i32, i32) {
    let p_cnt = kyoku.rules.active_players();
    let obs = (observer_seat as usize) % p_cnt;
    let my_score = kyoku.scores[obs];
    let split_ties = kyoku.rules.tie_break == TieBreakPolicy::SplitRankWeights;

    let mut rank = 0usize;
    let mut best_other_score = i32::MIN;
    let mut min_abs_diff = i32::MAX;

    for (s, &sc) in kyoku.scores[..p_cnt].iter().enumerate() {
        if s == obs {
            continue;
        }
        let beats_me = sc > my_score || (!split_ties && sc == my_score && s < obs);
        if beats_me {
            rank += 1;
        }
        if sc > best_other_score {
            best_other_score = sc;
        }
        let diff = (my_score - sc).abs();
        if diff < min_abs_diff {
            min_abs_diff = diff;
        }
    }

    let lead_over_second = my_score - best_other_score;
    (rank, lead_over_second, min_abs_diff)
}

/// Evaluate whether posterior belief rollout search should run for `observer_seat`.
///
/// Never triggers when `legal_mask.count() < 2` or `kyoku.phase == DecisionPhase::Finished`.
/// Depends strictly on public table state and `base_out`.
pub fn should_trigger_search(
    kyoku: &KyokuState,
    observer_seat: u8,
    legal_mask: LegalActionMask,
    base_out: &InferenceOutput,
    cfg: &SearchTriggerConfig,
) -> Option<TriggerReason> {
    let p_u8 = kyoku.rules.num_players;
    let p_cnt = kyoku.rules.active_players();
    if kyoku.phase == DecisionPhase::Finished || legal_mask.count() < 2 || observer_seat >= p_u8 {
        return None;
    }

    let round_num = kyoku.round_wind * p_u8 + kyoku.kyoku_idx;
    let is_all_last_or_later = round_num + 1 >= kyoku.rules.base_rounds;
    let my_score = kyoku.scores[observer_seat as usize];
    let (my_rank, lead_over_second, min_opp_diff) = observer_rank_and_margins(kyoku, observer_seat);

    // 1. Minogashi (見逃し) gate: both HORA and PASS are legal, and player is either not comfortably 1st
    //    or in All-Last / West extension needing specific points for rank / return_score termination.
    if cfg.always_on_minogashi_check
        && legal_mask.contains(Action::HORA)
        && legal_mask.contains(Action::PASS)
    {
        let comfortable_lead = cfg.close_race_point_margin.max(12_000);
        let needs_return_threshold = is_all_last_or_later
            && kyoku.rules.west_extension
            && my_score < kyoku.rules.return_score;
        let comfortably_first = my_rank == 0
            && !needs_return_threshold
            && if is_all_last_or_later {
                lead_over_second > cfg.close_race_point_margin.max(0)
            } else {
                lead_over_second > comfortable_lead
            };

        if !comfortably_first {
            return Some(TriggerReason::MinogashiCheck);
        }
    }

    // 2. High-confidence fast-path guard (`p_top1 >= max_skip_top1_prob`, default `0.85`):
    //    prevents wasteful search on obvious single-choice discards (even in All-Last),
    //    while `MinogashiCheck` above remains unconditionally protected.
    let mut top1 = 0.0f32;
    let mut top2 = 0.0f32;
    for act in legal_mask.iter() {
        let p = base_out.probs[act.index()];
        if p >= top1 {
            top2 = top1;
            top1 = p;
        } else if p > top2 {
            top2 = p;
        }
    }
    if cfg.max_skip_top1_prob > 0.0 && top1 >= cfg.max_skip_top1_prob {
        return None;
    }

    // 3. All-Last / West sudden-death close placement boundary check.
    if cfg.always_in_all_last_close_race && is_all_last_or_later {
        let margin = cfg.close_race_point_margin.max(0);
        let max_table_score = kyoku.scores[..p_cnt]
            .iter()
            .copied()
            .max()
            .unwrap_or(my_score);
        let near_west_cutoff = kyoku.rules.west_extension
            && max_table_score < kyoku.rules.return_score
            && (kyoku.rules.return_score - my_score) <= margin;

        if min_opp_diff <= margin || near_west_cutoff {
            return Some(TriggerReason::AllLastRankBoundary);
        }
    }

    // 4. Policy Shannon entropy gate.
    let entropy = base_out.policy_entropy(legal_mask);
    if entropy >= cfg.min_entropy_nats {
        return Some(TriggerReason::HighPolicyEntropy);
    }

    // 5. Top-1 vs Top-2 action probability margin gate.
    if (top1 - top2) <= cfg.top2_prob_gap_max {
        return Some(TriggerReason::CloseTop2Margin);
    }

    None
}

/// Evaluate whether posterior belief rollout search should run for `observer_seat` on a `Janri v2`
/// `684`-action [`V2InferenceOutput`].
pub fn should_trigger_v2_search(
    kyoku: &KyokuState,
    observer_seat: u8,
    legal_mask: V2LegalMask,
    base_out: &V2InferenceOutput,
    cfg: &SearchTriggerConfig,
) -> Option<TriggerReason> {
    let p_u8 = kyoku.rules.num_players;
    let p_cnt = kyoku.rules.active_players();
    if kyoku.phase == DecisionPhase::Finished || legal_mask.count() < 2 || observer_seat >= p_u8 {
        return None;
    }

    let round_num = kyoku.round_wind * p_u8 + kyoku.kyoku_idx;
    let is_all_last_or_later = round_num + 1 >= kyoku.rules.base_rounds;
    let my_score = kyoku.scores[observer_seat as usize];
    let (my_rank, lead_over_second, min_opp_diff) = observer_rank_and_margins(kyoku, observer_seat);

    let has_hora = legal_mask.iter().any(|a| {
        matches!(
            a.decode(),
            Some(V2DecodedAction::Tile {
                family: V2TileFamily::Ron | V2TileFamily::Tsumo,
                ..
            })
        )
    });

    if cfg.always_on_minogashi_check && has_hora && legal_mask.contains(V2Action::PASS) {
        let comfortable_lead = cfg.close_race_point_margin.max(12_000);
        let needs_return_threshold = is_all_last_or_later
            && kyoku.rules.west_extension
            && my_score < kyoku.rules.return_score;
        let comfortably_first = my_rank == 0
            && !needs_return_threshold
            && if is_all_last_or_later {
                lead_over_second > cfg.close_race_point_margin.max(0)
            } else {
                lead_over_second > comfortable_lead
            };

        if !comfortably_first {
            return Some(TriggerReason::MinogashiCheck);
        }
    }

    let mut top1 = 0.0f32;
    let mut top2 = 0.0f32;
    for act in legal_mask.iter() {
        let p = base_out.probs[act.index()];
        if p >= top1 {
            top2 = top1;
            top1 = p;
        } else if p > top2 {
            top2 = p;
        }
    }
    if cfg.max_skip_top1_prob > 0.0 && top1 >= cfg.max_skip_top1_prob {
        return None;
    }

    if cfg.always_in_all_last_close_race && is_all_last_or_later {
        let margin = cfg.close_race_point_margin.max(0);
        let max_table_score = kyoku.scores[..p_cnt]
            .iter()
            .copied()
            .max()
            .unwrap_or(my_score);
        let near_west_cutoff = kyoku.rules.west_extension
            && max_table_score < kyoku.rules.return_score
            && (kyoku.rules.return_score - my_score) <= margin;

        if min_opp_diff <= margin || near_west_cutoff {
            return Some(TriggerReason::AllLastRankBoundary);
        }
    }

    let entropy = base_out.policy_entropy(legal_mask);
    if entropy >= cfg.min_entropy_nats {
        return Some(TriggerReason::HighPolicyEntropy);
    }

    if (top1 - top2) <= cfg.top2_prob_gap_max {
        return Some(TriggerReason::CloseTop2Margin);
    }

    None
}
