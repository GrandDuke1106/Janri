//! Multi-format Riichi Mahjong replay log converter (Tenhou `<mjloggm>` XML, `tenhou.net/6` JSON,
//! Mahjong Soul JSON, and `mjai` `.mjson`/`.jsonl` with automatic `0x1f 0x8b` gzip decompression)
//! and quantitative EV-loss / opponent-danger game reviewer (`text`, `json`, and self-contained `html`).

use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// Output format for `janri review`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReviewFormat {
    Text,
    Json,
    Html,
}

/// Auto-detected source log format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectedLogFormat {
    MjaiJsonl,
    TenhouXml,
    TenhouJson,
    MajsoulJson,
}

impl DetectedLogFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MjaiJsonl => "mjai-jsonl",
            Self::TenhouXml => "tenhou-xml",
            Self::TenhouJson => "tenhou-json",
            Self::MajsoulJson => "majsoul-json",
        }
    }
}

/// Decision EV-loss blunder severity classification (`ΔQ = max_a A(s, a) - A(s, a_human) >= 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BlunderSeverity {
    Optimal,
    Inaccuracy,
    Mistake,
    Blunder,
}

impl BlunderSeverity {
    #[inline]
    pub fn from_ev_loss(ev_loss: f32) -> Self {
        if ev_loss > 0.18 {
            Self::Blunder
        } else if ev_loss > 0.08 {
            Self::Mistake
        } else if ev_loss > 0.03 {
            Self::Inaccuracy
        } else {
            Self::Optimal
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Optimal => "Optimal",
            Self::Inaccuracy => "Inaccuracy",
            Self::Mistake => "Mistake",
            Self::Blunder => "Blunder",
        }
    }
}

/// Per-action policy, advantage, Q-value, and opponent deal-in danger evaluation.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateActionReview {
    pub action_id: u16,
    pub label: String,
    pub prob: f32,
    pub advantage: f32,
    pub q_value: f32,
    pub deal_in_risk: f32,
}

/// Complete diagnostic review for a single non-forced player decision (`legal_mask.count() >= 2`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecisionReview {
    pub decision_index: usize,
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub turn: u8,
    pub seat: u8,
    pub phase_kind: String,
    pub at_kan_select: bool,
    pub at_reach_discard: bool,
    pub hand_str: String,
    pub dora_indicators: Vec<String>,
    pub scores: [i32; 4],
    pub v_dp: [f32; 4],
    pub rank_probs: [f32; 4],
    pub expected_utility: f32,
    pub player_action_id: u16,
    pub player_action_label: String,
    pub player_prob: f32,
    pub player_q_value: f32,
    pub top_ai_action_id: u16,
    pub top_ai_action_label: String,
    pub top_ai_prob: f32,
    pub top_ai_q_value: f32,
    pub is_top1_match: bool,
    pub is_top2_match: bool,
    pub ev_loss: f32,
    pub severity: BlunderSeverity,
    pub candidates: Vec<CandidateActionReview>,
    /// Debiased `[Shimocha, Toimen, Kamicha] x 34` active tenpai wait probabilities in `[0, 1]`.
    pub opp_wait_probs: [Vec<f32>; 3],
    /// Number of 136-tile posterior worlds evaluated by `janri-search` on this decision (`0` if fast single-pass).
    #[serde(default)]
    pub search_worlds_evaluated: usize,
}

/// Per-kyoku aggregated review summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct KyokuReviewSummary {
    pub kyoku_index: usize,
    pub kyoku_label: String,
    pub decisions: usize,
    pub top1_matches: usize,
    pub mean_ev_loss: f64,
    pub inaccuracies: usize,
    pub mistakes: usize,
    pub blunders: usize,
}

/// Overall match-level accuracy and rating summary.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewSummary {
    pub total_decisions: usize,
    pub top1_matches: usize,
    pub top2_matches: usize,
    pub top1_match_rate: f64,
    pub top2_match_rate: f64,
    pub mean_ev_loss: f64,
    pub optimal_count: usize,
    pub inaccuracy_count: usize,
    pub mistake_count: usize,
    pub blunder_count: usize,
    /// Estimated decision quality rating in `[0.0, 100.0]`.
    pub rating_score: f64,
}

/// Top-level structured review report emitted by `janri review`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ReviewReport {
    pub source_format: DetectedLogFormat,
    pub ruleset_name: String,
    pub rank_weights: [f32; 4],
    pub reviewed_seat: Option<u8>,
    pub player_names: Vec<String>,
    pub total_kyokus: usize,
    pub summary: ReviewSummary,
    pub kyokus: Vec<KyokuReviewSummary>,
    pub decisions: Vec<DecisionReview>,
}


mod eval_v1;
mod eval_v2;
mod parse_majsoul;
mod parse_tenhou;
mod render;

pub use eval_v1::{evaluate_game_review, evaluate_game_review_with_oracle};
pub use parse_tenhou::{
    convert_log_to_mjai_events, decode_tenhou_16bit_meld, decode_tenhou_16bit_meld_for_players,
    parse_tenhou_xml_to_mjai, read_log_file_text,
};
pub use render::{render_review_html, render_review_report, render_review_text};

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::eval_v2::match_v2_claim_action_in_log;
    use janri_core::{KyokuState, MjaiEvent, PlayerState, RulesetConfig, V2Action, V2TileFamily};
    use janri_shanten::{HandCounts, Tile34};

    #[test]
    fn test_match_v2_claim_action_in_log_masks_right_censored_claims() {
        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("39m19p19s12345677z").unwrap();
        p0.last_drawn = Some((Tile34(2), false));
        let mut p1 = PlayerState::default();
        p1.hand = HandCounts::from_tenhou_str("45m124p458s22346z").unwrap(); // ChiLow 3m only (prio 1)
        let mut p2 = PlayerState::default();
        p2.hand = HandCounts::from_tenhou_str("33m235p568s33467z").unwrap(); // Pon 3m only (prio 2)
        let mut p3 = PlayerState::default();
        p3.hand = HandCounts::from_tenhou_str("12m789p789s55566z").unwrap(); // Ron 3m (prio 3)

        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 50;
        ks.execute_discard_without_auto_resolve(0, Tile34(2), false, false, Some(true));

        let pon_tail = [MjaiEvent::Pon {
            actor: 2,
            target: 0,
            pai: "3m".to_string(),
            consumed: ["3m".to_string(), "3m".to_string()],
        }];

        // Seat 1 (`Chi`-only) was preempted by Seat 2's `Pon`: right-censored -> `None` (not reviewable blunder).
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 1, Tile34(2)),
            None
        );
        // Seat 2 (`Pon` caller) -> `Some(Pon 3m)`.
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 2, Tile34(2)),
            Some(V2Action::from_tile_family(Tile34(2), V2TileFamily::Pon))
        );
        // Seat 3 (`Ron`-capable, higher priority than `Pon`) genuinely chose `PASS` -> `Some(PASS)`.
        assert_eq!(
            match_v2_claim_action_in_log(&ks, &pon_tail, 0, 3, Tile34(2)),
            Some(V2Action::PASS)
        );
    }
}
