//! Strictly blind `PublicObs`-only 1~2 turn posterior rollout search engine
//! (`SearchConfig`, `CandidateEval`, `SearchResult`, `PosteriorSearchEngine`).
//!
//! Eliminates imperfect-information strategy fusion: every player at every rollout decision acts strictly
//! on its own `PublicObs::encode(&sim, seat)` (`ora_obs = None`), never observing any opponent's
//! sampled hand or future wall tiles.

use crate::sampler::{
    BeliefSamplerConfig, SampledWorld, sample_consistent_worlds, sample_consistent_worlds_v2,
};
use crate::trigger::{
    SearchTriggerConfig, TriggerReason, should_trigger_search, should_trigger_v2_search,
};
use janri_core::{
    Action, DecisionPhase, FuritenState, GameState, KyokuState, LegalActionMask, NUM_V2_ACTIONS,
    PlayerState, RankWeights, RulesetConfig, V2Action, V2DecodedAction, V2LegalMask, V2RewardCond,
    V2TableStepper, V2TileFamily,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput, V2RingHistory, select_v2_greedy_with_gating,
    v2_gated_action_score,
};
use janri_obs::{PublicObs, TABLE_OBS_DIM, V2EntityObs, encode_table_obs};
use janri_shanten::{HandCounts, Tile34};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Full configuration for inference-time posterior belief sampling and blind rollout search.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Adaptive trigger heuristics.
    pub trigger: SearchTriggerConfig,
    /// `AuxHiddenHead`-guided 136-tile posterior sampler parameters.
    pub sampler: BeliefSamplerConfig,
    /// When `true`, runs posterior search unconditionally whenever `legal_mask.count() >= 2`.
    pub force_trigger: bool,
    /// Maximum number of non-terminal rollout decisions per trajectory (`8` ≈ 1.5–2 table turns).
    pub horizon_decisions: usize,
    /// Number of top policy-prior actions evaluated at the root (`HORA` and `PASS` are always included if legal).
    pub top_k_candidates: usize,
    /// Weight blending root `AdvHead` (`base_out.advantages[a]`) into mean rollout utility for tie-breaking.
    pub prior_utility_blend: f32,
    /// Optional wall-clock latency budget in milliseconds (`0` = unlimited).
    pub budget_ms: u64,
    /// Base deterministic 64-bit PRNG seed mixed with public table state.
    pub seed: u64,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            trigger: SearchTriggerConfig::default(),
            sampler: BeliefSamplerConfig::default(),
            force_trigger: false,
            horizon_decisions: 8,
            top_k_candidates: 4,
            prior_utility_blend: 0.15,
            budget_ms: 0,
            seed: 0x5EED_2026_1211_CAFE,
        }
    }
}

/// Posterior rollout evaluation summary for a single root candidate action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CandidateEval {
    /// Root candidate action (`0..=45`).
    pub action: Action,
    /// Base `PublicObs` policy prior probability `π(a | PublicObs)`.
    pub prior_prob: f32,
    /// Mean leaf expected rank utility across all evaluated `SampledWorld`s.
    pub mean_rollout_utility: f32,
    /// Combined decision score `mean_rollout_utility + prior_utility_blend * base_out.advantages[a]`.
    pub score: f32,
}

/// Complete output of [`PosteriorSearchEngine::search_or_greedy`].
#[derive(Clone, Debug)]
pub struct SearchResult {
    /// Selected legal action (`candidates[0].action` when search ran, else `base_output.greedy_action`).
    pub chosen_action: Action,
    /// Heuristic reason that triggered search (`None` if skipped or triggered solely by `force_trigger`).
    pub trigger_reason: Option<TriggerReason>,
    /// Number of consistent posterior worlds evaluated (`0` when greedy fast-path was taken).
    pub num_worlds_evaluated: usize,
    /// Root `PublicObs` neural network forward output.
    pub base_output: InferenceOutput,
    /// Evaluated root candidate actions sorted by `score` descending (empty if search did not run).
    pub candidates: Vec<CandidateEval>,
}

/// Posterior rollout evaluation summary for a single `Janri v2` (`684`-action) root candidate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct V2CandidateEval {
    /// Root candidate atomic V2 action (`0..684`).
    pub action: V2Action,
    /// Base policy prior probability `\pi(a | I_t)`.
    pub prior_prob: f32,
    /// Mean leaf expected rank utility across all evaluated `SampledWorld`s.
    pub mean_rollout_utility: f32,
    /// Combined decision score.
    pub score: f32,
}

/// Complete output of [`PosteriorSearchEngine::search_v2_with_ring`].
#[derive(Clone, Debug)]
pub struct V2SearchResult {
    /// Selected legal V2 action (`0..684`).
    pub chosen_action: V2Action,
    /// Heuristic reason that triggered search (`None` if skipped or triggered solely by `force_trigger`).
    pub trigger_reason: Option<TriggerReason>,
    /// Number of consistent posterior worlds evaluated (`0` when greedy fast-path was taken).
    pub num_worlds_evaluated: usize,
    /// Root `RingHistory` neural network forward output.
    pub base_output: Box<V2InferenceOutput>,
    /// Evaluated root candidate actions sorted by `score` descending.
    pub candidates: Vec<V2CandidateEval>,
}

/// Stateless inference-time posterior rollout search engine.
#[derive(Clone, Copy, Debug, Default)]
pub struct PosteriorSearchEngine;

/// Derive a 64-bit PRNG seed strictly from `base_seed` and public table scalars (zero hidden state).
#[inline]
fn derive_public_rng_seed(base_seed: u64, kyoku: &KyokuState, observer_seat: u8) -> u64 {
    let mut h = base_seed ^ 0x9E37_79B9_7F4A_7C15;
    let public_words: [u64; 6] = [
        observer_seat as u64,
        ((kyoku.round_wind as u64) << 8) | (kyoku.kyoku_idx as u64),
        ((kyoku.honba as u64) << 8) | (kyoku.kyotaku as u64),
        ((kyoku.global_turn_counter as u64) << 8) | (kyoku.live_remaining as u64),
        (kyoku.total_kans as u64) ^ ((kyoku.dora_indicators.len() as u64) << 4),
        (kyoku.scores[0] as i64 as u64)
            .wrapping_mul(31)
            .wrapping_add(kyoku.scores[1] as i64 as u64)
            .wrapping_mul(31)
            .wrapping_add(kyoku.scores[2] as i64 as u64)
            .wrapping_mul(31)
            .wrapping_add(kyoku.scores[3] as i64 as u64),
    ];
    for w in public_words {
        h ^= w.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h ^ (h >> 31)
}

/// Reconstruct an opponent's [`FuritenState`] strictly from public discard rivers and their sampled closed hand.
///
/// Never reads `kyoku.players[opp].furiten.{temp_furiten, riichi_furiten}`, preventing any subtle
/// omniscient state leakage while enforcing exact furiten rules in the simulated world.
pub(crate) fn recompute_sampled_opponent_furiten(sim: &KyokuState, opp: u8) -> FuritenState {
    let p_cnt = sim.rules.active_players();
    let opp_idx = opp as usize;
    let pl = &sim.players[opp_idx];

    let mut discarded_mask = 0u64;
    for d in &pl.discards {
        discarded_mask |= 1u64 << d.tile.0;
    }

    let waits = pl.current_waits_mask_for_players(sim.rules.num_players);
    if waits == 0 {
        return FuritenState {
            discarded_mask,
            temp_furiten: false,
            riichi_furiten: false,
        };
    }

    let pending_claim = match sim.phase {
        DecisionPhase::Claim {
            discarder,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
            ..
        } => sim.players[discarder as usize]
            .discards
            .last()
            .map(|d| (discarder as usize, d.turn_idx)),
        _ => None,
    };
    let pending_kita = match sim.phase {
        DecisionPhase::Claim {
            discarder,
            is_kita: true,
            ..
        } => sim.players[discarder as usize]
            .kita_turns
            .last()
            .copied()
            .map(|kt| (discarder as usize, kt)),
        _ => None,
    };

    let mut riichi_furiten = false;
    if pl.is_riichi
        && let Some(riichi_d) = pl.discards.iter().find(|d| d.is_riichi_declare)
    {
        let r_turn = riichi_d.turn_idx;
        'riichi_scan: for (s, other) in sim.players[..p_cnt].iter().enumerate() {
            for d in &other.discards {
                if d.turn_idx > r_turn
                    && Some((s, d.turn_idx)) != pending_claim
                    && (waits & (1u64 << d.tile.0)) != 0
                {
                    riichi_furiten = true;
                    break 'riichi_scan;
                }
            }
            // Include `s == opp_idx`: post-riichi self-`Kita` on `4z` triggers permanent
            // `riichi_furiten` when `opp_idx` waits on `4z`.
            for &kt in &other.kita_turns {
                if kt > r_turn
                    && Some((s, kt)) != pending_kita
                    && (waits & (1u64 << Tile34::N.0)) != 0
                {
                    riichi_furiten = true;
                    break 'riichi_scan;
                }
            }
        }
    }

    let mut temp_furiten = false;
    let last_own_turn = pl.discards.last().map(|d| d.turn_idx);
    'temp_scan: for (s, other) in sim.players[..p_cnt].iter().enumerate() {
        if s == opp_idx {
            continue;
        }
        for d in &other.discards {
            let after_own = last_own_turn.is_none_or(|lt| d.turn_idx > lt);
            if after_own
                && !d.was_called
                && Some((s, d.turn_idx)) != pending_claim
                && (waits & (1u64 << d.tile.0)) != 0
            {
                temp_furiten = true;
                break 'temp_scan;
            }
        }
        for &kt in &other.kita_turns {
            let after_own = last_own_turn.is_none_or(|lt| kt > lt);
            if after_own && Some((s, kt)) != pending_kita && (waits & (1u64 << Tile34::N.0)) != 0 {
                temp_furiten = true;
                break 'temp_scan;
            }
        }
    }

    FuritenState {
        discarded_mask,
        temp_furiten,
        riichi_furiten,
    }
}

/// Clone `kyoku` and install `world`, sanitizing all opponent hidden-dependent fields (`hand`, `wall`,
/// `furiten`, `last_drawn`, and `claim_responses`) so the simulation depends 100% strictly on
/// public state + `observer_seat`'s hand + `world`.
pub(crate) fn build_sanitized_world_sim(
    kyoku: &KyokuState,
    observer_seat: u8,
    world: &SampledWorld,
) -> KyokuState {
    let p_u8 = kyoku.rules.num_players;
    let mut sim = kyoku.clone();
    sim.install_sampled_wall_for_search(
        observer_seat,
        world.sampled_hands,
        world.sampled_wall.clone(),
    );

    for s in 0..p_u8 {
        if s != observer_seat {
            sim.players[s as usize].furiten = recompute_sampled_opponent_furiten(&sim, s);
        }
    }

    // Defensive safeguard if search were ever invoked on a non-observer `SelfTurn`: ensure `last_drawn` is populated.
    if let DecisionPhase::SelfTurn { actor } = sim.phase
        && actor != observer_seat
        && sim.players[actor as usize].last_drawn.is_none()
    {
        let hand = &sim.players[actor as usize].hand;
        for t in 0..34u8 {
            if hand.counts[t as usize] > 0 {
                let tile = Tile34(t);
                let is_aka = tile.aka_slot().is_some_and(|slot| hand.aka[slot]);
                sim.players[actor as usize].last_drawn = Some((tile, is_aka));
                break;
            }
        }
    }

    // Re-initialize simultaneous claim responses strictly from the sampled hands in `world`.
    if let DecisionPhase::Claim {
        discarder,
        tile,
        is_ankan,
        ..
    } = sim.phase
    {
        sim.claim_responses = [None; 4];
        sim.claim_responses[discarder as usize] = Some(Action::PASS);
        for s in p_u8..4u8 {
            sim.claim_responses[s as usize] = Some(Action::PASS);
        }
        for s in 0..p_u8 {
            if s == discarder || s == observer_seat {
                continue;
            }
            if sim.legal_actions(s).is_empty() {
                if !is_ankan {
                    let waits = sim.players[s as usize].current_waits_mask_for_players(p_u8);
                    let in_r = sim.players[s as usize].is_riichi;
                    sim.players[s as usize]
                        .furiten
                        .record_passed_tile(tile, waits, in_r);
                }
                sim.claim_responses[s as usize] = Some(Action::PASS);
            }
        }
    }

    sim
}

/// Construct a deterministic, neutral start-of-next-kyoku [`PublicObs`] for inter-kyoku leaf value estimation
/// when a kyoku terminates mid-game (`compute_next_kyoku_params` returns `Some(...)`).
fn build_next_kyoku_public_obs(
    rules: &RulesetConfig,
    next_round: u8,
    next_honba: u8,
    next_kyotaku: u8,
    next_scores: [i32; 4],
    observer_seat: u8,
) -> PublicObs {
    const NEUTRAL_HAIPAI_13: [u8; 13] = [0, 8, 9, 12, 15, 18, 21, 24, 26, 27, 28, 29, 31];
    let p_u8 = rules.active_players() as u8;
    let next_oya = next_round % p_u8;

    let mut players: [PlayerState; 4] = Default::default();
    for (s, pl) in players.iter_mut().enumerate().take(p_u8 as usize) {
        if s == observer_seat as usize {
            let mut hc = HandCounts::new();
            for &t in &NEUTRAL_HAIPAI_13 {
                hc.add(Tile34(t), false);
            }
            if s as u8 == next_oya {
                hc.add(Tile34::F, false);
                pl.last_drawn = Some((Tile34::F, false));
            }
            pl.hand = hc;
            pl.unknown_tiles = 0;
        } else {
            pl.unknown_tiles = if s as u8 == next_oya { 14 } else { 13 };
        }
    }

    let mut next_ks = KyokuState::new_from_stream(
        *rules,
        next_round / p_u8,
        next_round % p_u8,
        next_honba,
        next_kyotaku,
        next_oya,
        next_scores,
        Tile34::P,
        players,
    );
    next_ks.live_remaining = if rules.is_sanma() { 54 } else { 69 };
    PublicObs::encode(&next_ks, observer_seat)
}

/// Select top-K root legal actions ordered by policy log-probability, always including `HORA` and `PASS` if legal.
fn select_root_candidates(
    legal_mask: LegalActionMask,
    base_out: &InferenceOutput,
    top_k: usize,
) -> Vec<Action> {
    let mut ordered: Vec<Action> = legal_mask.iter().collect();
    ordered.sort_by(|&a, &b| {
        base_out.masked_log_probs[b.index()]
            .total_cmp(&base_out.masked_log_probs[a.index()])
            .then_with(|| a.0.cmp(&b.0))
    });

    let keep = top_k.max(2).min(ordered.len());
    let mut cands: Vec<Action> = ordered[..keep].to_vec();

    for special in [Action::HORA, Action::PASS, Action::REACH] {
        if legal_mask.contains(special) && !cands.contains(&special) {
            cands.push(special);
        }
    }
    cands
}

impl PosteriorSearchEngine {
    /// Run selective `AuxHiddenHead` posterior belief sampling and strictly blind `PublicObs`-only
    /// 1~2 turn rollout search for `observer_seat`, falling back to fast single-pass greedy inference
    /// when search is not triggered.
    pub fn search_or_greedy(
        engine: &InferenceEngine,
        kyoku: &KyokuState,
        observer_seat: u8,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
        cfg: &SearchConfig,
    ) -> SearchResult {
        let legal_mask = kyoku.legal_actions(observer_seat);
        let root_pub_obs = PublicObs::encode(kyoku, observer_seat);
        let base_out = engine.forward_single(&root_pub_obs, None, legal_mask, rank_weights, gating);
        Self::search_with_base_output(
            engine,
            base_out,
            kyoku,
            observer_seat,
            rank_weights,
            gating,
            cfg,
        )
    }

    /// Same as [`Self::search_or_greedy`], reusing a pre-computed root [`InferenceOutput`] (e.g. from
    /// a coalesced [`BatchInferenceQueue`] pass during parallel duplicate evaluation).
    pub fn search_with_base_output(
        engine: &InferenceEngine,
        base_out: InferenceOutput,
        kyoku: &KyokuState,
        observer_seat: u8,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
        cfg: &SearchConfig,
    ) -> SearchResult {
        let legal_mask = kyoku.legal_actions(observer_seat);
        let greedy_fallback = base_out.greedy_action(legal_mask);

        if kyoku.phase == DecisionPhase::Finished || legal_mask.count() < 2 || observer_seat >= 4 {
            return SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason: None,
                num_worlds_evaluated: 0,
                base_output: base_out,
                candidates: Vec::new(),
            };
        }

        let trigger_reason =
            should_trigger_search(kyoku, observer_seat, legal_mask, &base_out, &cfg.trigger);
        if trigger_reason.is_none() && !cfg.force_trigger {
            return SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason: None,
                num_worlds_evaluated: 0,
                base_output: base_out,
                candidates: Vec::new(),
            };
        }

        if cfg.sampler.num_worlds == 0 || cfg.top_k_candidates == 0 {
            return SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason,
                num_worlds_evaluated: 0,
                base_output: base_out,
                candidates: Vec::new(),
            };
        }

        let deadline = (cfg.budget_ms > 0)
            .then(|| std::time::Instant::now() + std::time::Duration::from_millis(cfg.budget_ms));

        let rng_seed = derive_public_rng_seed(cfg.seed, kyoku, observer_seat);
        let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);
        let worlds =
            sample_consistent_worlds(kyoku, observer_seat, &base_out, &cfg.sampler, &mut rng);
        let num_worlds = worlds.len();
        if num_worlds == 0 {
            return SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason,
                num_worlds_evaluated: 0,
                base_output: base_out,
                candidates: Vec::new(),
            };
        }

        let root_actions = select_root_candidates(legal_mask, &base_out, cfg.top_k_candidates);
        let num_cands = root_actions.len();
        let total_trajs = num_cands * num_worlds;

        // 1. Initialize all `(a_root, world)` trajectories, resolving intra-turn root micro-steps
        //    (`Reach -> ReachDiscard`, multi-kan `Kan -> KanSelect`) once on public state so two-step
        //    root actions receive the full `horizon_decisions` opponent-response depth
        let mut sims: Vec<KyokuState> = Vec::with_capacity(total_trajs);
        for &a_root in &root_actions {
            let mut micro_followup_act: Option<Action> = None;
            {
                let mut proto = build_sanitized_world_sim(kyoku, observer_seat, &worlds[0]);
                let ok = proto.apply_action(observer_seat, a_root);
                debug_assert!(ok, "root candidate action must be legal");
                if matches!(
                    proto.phase,
                    DecisionPhase::ReachDiscard { actor } | DecisionPhase::KanSelect { actor }
                    if actor == observer_seat
                ) {
                    let m_mask = proto.legal_actions(observer_seat);
                    if !m_mask.is_empty() {
                        micro_followup_act = Some(if m_mask.is_forced() {
                            m_mask.first_action().expect("forced micro mask has 1 bit")
                        } else {
                            let m_obs = PublicObs::encode(&proto, observer_seat);
                            engine
                                .forward_single(&m_obs, None, m_mask, rank_weights, gating)
                                .greedy_action(m_mask)
                        });
                    }
                }
            }
            for world in &worlds {
                let mut sim = build_sanitized_world_sim(kyoku, observer_seat, world);
                let applied = sim.apply_action(observer_seat, a_root);
                debug_assert!(applied, "root candidate action must be legal");
                if let Some(m_act) = micro_followup_act {
                    sim.apply_action(observer_seat, m_act);
                }
                sims.push(sim);
            }
        }

        // 2. Lockstep batched blind `PublicObs` rollout up to `cfg.horizon_decisions` non-terminal steps.
        //    critical ANTI-FUSION INVARIANT: `ora_obs` is always `None`; every acting seat `s` only
        //    ever sees its own `PublicObs::encode(&sim, s)`.
        let mut step_pending: Vec<(usize, u8, LegalActionMask)> = Vec::with_capacity(total_trajs);
        let mut step_obs: Vec<PublicObs> = Vec::with_capacity(total_trajs);
        let mut step_masks: Vec<LegalActionMask> = Vec::with_capacity(total_trajs);
        let mut step_rws: Vec<RankWeights> = Vec::with_capacity(total_trajs);

        for _step in 0..cfg.horizon_decisions {
            if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                break;
            }
            step_pending.clear();
            step_obs.clear();
            step_masks.clear();
            step_rws.clear();
            let mut any_progressed = false;

            for (idx, sim) in sims.iter_mut().enumerate() {
                if sim.phase == DecisionPhase::Finished {
                    continue;
                }
                let p_u8 = sim.rules.active_players() as u8;
                let mut active_seat_mask: Option<(u8, LegalActionMask)> = None;
                for s in 0..p_u8 {
                    let m = sim.legal_actions(s);
                    if !m.is_empty() {
                        active_seat_mask = Some((s, m));
                        break;
                    }
                }
                let Some((s, m)) = active_seat_mask else {
                    continue;
                };
                any_progressed = true;

                if m.is_forced() {
                    let forced_act = m.first_action().expect("forced mask has 1 bit");
                    sim.apply_action(s, forced_act);
                } else {
                    let pub_s = PublicObs::encode(sim, s);
                    step_pending.push((idx, s, m));
                    step_obs.push(pub_s);
                    step_masks.push(m);
                    step_rws.push(rank_weights);
                }
            }

            if !step_obs.is_empty() {
                let outs = engine.forward_batch(&step_obs, None, &step_masks, &step_rws, gating);
                for (&(idx, s, m), out) in step_pending.iter().zip(outs.iter()) {
                    let act = out.greedy_action(m);
                    sims[idx].apply_action(s, act);
                }
            }

            if !any_progressed {
                break;
            }
        }

        // 3. Leaf Utility Evaluation for `observer_seat`:
        //    - Terminal Game Over (`compute_next_kyoku_params == None`): exact `settle_final_game` utility
        //    - Terminal Kyoku continuing to next hand (`Some((nr, nh, nk, next_scores))`):
        //      on `Janri v2`, directly evaluates hand-free `TableValueHead` (`V_table(s_{table, j+1}, Δw)`);
        //      on `Janri v1`, falls back to `ValueHead` on neutral next-kyoku `PublicObs`.
        //    - Mid-kyoku horizon cutoff: `ValueHead` on `PublicObs::encode(&sim, observer_seat)`.
        let is_v2_engine = engine.config().generation == ModelGeneration::V2;
        let mut traj_utilities = vec![0.0f32; total_trajs];
        let mut leaf_indices: Vec<usize> = Vec::with_capacity(total_trajs);
        let mut leaf_obs: Vec<PublicObs> = Vec::with_capacity(total_trajs);
        let mut table_leaf_indices: Vec<usize> = Vec::new();
        let mut table_leaf_obs: Vec<[f32; TABLE_OBS_DIM]> = Vec::new();

        for (idx, sim) in sims.iter().enumerate() {
            if sim.phase == DecisionPhase::Finished
                && let Some(ref outcome) = sim.outcome
            {
                let p_u8 = sim.rules.active_players() as u8;
                let round_num = sim.round_wind * p_u8 + sim.kyoku_idx;
                match GameState::compute_next_kyoku_params(
                    &sim.rules,
                    round_num,
                    sim.honba,
                    sim.kyotaku,
                    sim.scores,
                    outcome,
                ) {
                    None => {
                        let mut r_cfg = sim.rules;
                        r_cfg.rank_weights = rank_weights;
                        let (_, final_utils) = r_cfg.settle_final_game(sim.scores, sim.kyotaku);
                        traj_utilities[idx] = final_utils[observer_seat as usize];
                    }
                    Some((nr, nh, nk, next_scores)) => {
                        if is_v2_engine {
                            table_leaf_indices.push(idx);
                            for seat in 0..p_u8 {
                                table_leaf_obs.push(encode_table_obs(
                                    &sim.rules,
                                    nr / p_u8,
                                    nr % p_u8,
                                    nh,
                                    nk,
                                    next_scores,
                                    seat,
                                ));
                            }
                        } else {
                            let next_pub = build_next_kyoku_public_obs(
                                &sim.rules,
                                nr,
                                nh,
                                nk,
                                next_scores,
                                observer_seat,
                            );
                            leaf_indices.push(idx);
                            leaf_obs.push(next_pub);
                        }
                    }
                }
            } else {
                leaf_indices.push(idx);
                leaf_obs.push(PublicObs::encode(sim, observer_seat));
            }
        }

        if !table_leaf_obs.is_empty() {
            let p_cnt = sims.first().map_or(4, |s| s.rules.active_players());
            let cond = sims
                .first()
                .map_or(V2RewardCond::new(rank_weights, 0.0), |s| {
                    V2RewardCond::new(rank_weights, s.rules.point_bonus_per_10k)
                });
            let tbl_conds = vec![cond; table_leaf_obs.len()];
            let tbl_vs = engine.forward_table_values(&table_leaf_obs, &tbl_conds);
            let w = rank_weights.0;
            let obs_s = (observer_seat as usize) % p_cnt;
            if p_cnt == 3 {
                let (tri_chunks, _) = tbl_vs.as_chunks::<3>();
                for (&idx, tri_tv) in table_leaf_indices.iter().zip(tri_chunks) {
                    let mut rows = [[0.0f32; 4]; 3];
                    for (s, raw_row) in rows.iter_mut().zip(tri_tv.iter()) {
                        let r_mean = (raw_row[0] + raw_row[1] + raw_row[2]) / 3.0;
                        s[0] = raw_row[0] - r_mean;
                        s[1] = raw_row[1] - r_mean;
                        s[2] = raw_row[2] - r_mean;
                        s[3] = 0.0;
                    }
                    let mut col_mean = [0.0f32; 3];
                    for r in 0..3 {
                        col_mean[r] = (rows[0][r] + rows[1][r] + rows[2][r]) / 3.0;
                    }
                    let s_mean = (tri_tv[0][4] + tri_tv[1][4] + tri_tv[2][4]) / 3.0;
                    let centered_s = tri_tv[obs_s][4] - s_mean;
                    let centered = [
                        rows[obs_s][0] - col_mean[0],
                        rows[obs_s][1] - col_mean[1],
                        rows[obs_s][2] - col_mean[2],
                        0.0,
                    ];
                    traj_utilities[idx] = w[0] * centered[0]
                        + w[1] * centered[1]
                        + w[2] * centered[2]
                        + cond.point_bonus_per_10k * centered_s;
                }
            } else {
                for (&idx, quad_tv) in table_leaf_indices.iter().zip(tbl_vs.as_chunks::<4>().0) {
                    let mut col_mean = [0.0f32; 4];
                    let mut s_mean = 0.0f32;
                    for row in quad_tv {
                        for r in 0..4 {
                            col_mean[r] += 0.25 * row[r];
                        }
                        s_mean += 0.25 * row[4];
                    }
                    let mut centered = [
                        quad_tv[obs_s][0] - col_mean[0],
                        quad_tv[obs_s][1] - col_mean[1],
                        quad_tv[obs_s][2] - col_mean[2],
                        quad_tv[obs_s][3] - col_mean[3],
                    ];
                    let row_mean = 0.25 * (centered[0] + centered[1] + centered[2] + centered[3]);
                    for v in &mut centered {
                        *v -= row_mean;
                    }
                    let centered_s = quad_tv[obs_s][4] - s_mean;
                    traj_utilities[idx] = w[0] * centered[0]
                        + w[1] * centered[1]
                        + w[2] * centered[2]
                        + w[3] * centered[3]
                        + cond.point_bonus_per_10k * centered_s;
                }
            }
        }

        if !leaf_obs.is_empty() {
            let empty_masks = vec![LegalActionMask::EMPTY; leaf_obs.len()];
            let leaf_rws = vec![rank_weights; leaf_obs.len()];
            let leaf_outs = engine.forward_batch(&leaf_obs, None, &empty_masks, &leaf_rws, gating);
            for (&idx, out) in leaf_indices.iter().zip(leaf_outs.iter()) {
                traj_utilities[idx] = out.expected_utility;
            }
        }

        // 4. Aggregate candidate utilities across worlds and rank by blended score.
        //    When `AdvHead` outputs are all ~0 (e.g. uncalibrated or zero-init head), gracefully
        //    fall back to a weak centered `masked_log_probs` prior for stable tie-breaking.
        let mut max_abs_adv = 0.0f32;
        let mut sum_legal_lp = 0.0f32;
        let mut cnt_legal_lp = 0usize;
        for act in legal_mask.iter() {
            let a_i = act.index();
            max_abs_adv = max_abs_adv.max(base_out.advantages[a_i].abs());
            let lp = base_out.masked_log_probs[a_i];
            if lp.is_finite() {
                sum_legal_lp += lp;
                cnt_legal_lp += 1;
            }
        }
        let use_lp_fallback = max_abs_adv < 1e-6;
        let mean_legal_lp = if cnt_legal_lp > 0 {
            sum_legal_lp / (cnt_legal_lp as f32)
        } else {
            0.0
        };

        let inv_worlds = 1.0f32 / (num_worlds as f32);
        let mut candidates: Vec<CandidateEval> = Vec::with_capacity(num_cands);

        for (c_idx, &act) in root_actions.iter().enumerate() {
            let slice = &traj_utilities[c_idx * num_worlds..(c_idx + 1) * num_worlds];
            let mut sum_u = 0.0f32;
            for &u in slice {
                sum_u += u;
            }
            let mean_u = sum_u * inv_worlds;
            let a_i = act.index();
            let prior_prob = base_out.probs[a_i];
            let prior_scale = {
                let p_u8 = kyoku.rules.active_players() as u8;
                let c = V2RewardCond::new(rank_weights, kyoku.rules.point_bonus_per_10k);
                0.05 * (c.rms_total(p_u8) / 3.5_f32.sqrt())
            };
            let prior_adv = if use_lp_fallback {
                prior_scale * (base_out.masked_log_probs[a_i] - mean_legal_lp).clamp(-2.0, 2.0)
            } else {
                base_out.advantages[a_i]
            };
            let score = mean_u + cfg.prior_utility_blend * prior_adv;

            candidates.push(CandidateEval {
                action: act,
                prior_prob,
                mean_rollout_utility: mean_u,
                score,
            });
        }

        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| {
                    base_out.masked_log_probs[b.action.index()]
                        .total_cmp(&base_out.masked_log_probs[a.action.index()])
                })
                .then_with(|| a.action.0.cmp(&b.action.0))
        });

        let chosen_action = candidates[0].action;

        SearchResult {
            chosen_action,
            trigger_reason,
            num_worlds_evaluated: num_worlds,
            base_output: base_out,
            candidates,
        }
    }

    /// Run `Janri v2` (`684`-action stateful FTT) selective `AuxHiddenHead` 136-tile posterior
    /// belief sampling and strictly blind batched `RingPool` rollout search.
    ///
    /// Always advances `parent_ring` by committing the current public root frame once (`commit = true`),
    /// then branches `(candidate, world)` trajectories in-place inside `engine`'s `RingPool` with
    /// lockstep batched `v2_pool_forward_batch` execution (`ora_obs = None` everywhere).
    #[allow(clippy::too_many_arguments)]
    pub fn search_v2_with_ring(
        engine: &InferenceEngine,
        parent_ring: &mut V2RingHistory,
        kyoku: &KyokuState,
        observer_seat: u8,
        legal_mask: V2LegalMask,
        awaiting_daiminkan_noop: bool,
        cond: V2RewardCond,
        alpha: f32,
        cfg: &SearchConfig,
    ) -> V2SearchResult {
        Self::search_v2_with_gating(
            engine,
            parent_ring,
            kyoku,
            observer_seat,
            legal_mask,
            awaiting_daiminkan_noop,
            cond,
            alpha,
            InferenceGatingConfig::default(),
            cfg,
        )
    }

    ///Strictly blind `Janri v2` posterior rollout search with [`InferenceGatingConfig`].
    ///
    /// Never accepts any opponent `V2RingHistory` (preventing hidden-hand leakage in replay review)
    /// and never injects out-of-distribution passive opponent frames outside authentic `V2TableStepper`
    /// emission ticks.
    #[allow(clippy::too_many_arguments)]
    pub fn search_v2_with_gating(
        engine: &InferenceEngine,
        parent_ring: &mut V2RingHistory,
        kyoku: &KyokuState,
        observer_seat: u8,
        legal_mask: V2LegalMask,
        awaiting_daiminkan_noop: bool,
        cond: V2RewardCond,
        alpha: f32,
        gating: InferenceGatingConfig,
        cfg: &SearchConfig,
    ) -> V2SearchResult {
        let root_obs =
            V2EntityObs::encode(kyoku, observer_seat, cond, alpha, awaiting_daiminkan_noop);
        let base_out =
            engine.v2_forward_with_ring(parent_ring, &root_obs, None, legal_mask, cond, true);
        Self::run_v2_search_from_root(
            engine,
            HeroRootSource::HostRing(parent_ring),
            base_out,
            kyoku,
            observer_seat,
            legal_mask,
            awaiting_daiminkan_noop,
            cond,
            alpha,
            gating,
            cfg,
        )
    }

    /// Zero-PCIe-copy `Janri v2` posterior rollout search branching directly on-device from an
    /// already-committed user `RingPool` slot (`committed_hero_slot`) and its `base_out` from
    /// batched `v2_pool_forward_batch(..., commit = true, ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn search_v2_from_committed_pool_slot(
        engine: &InferenceEngine,
        committed_hero_slot: u32,
        base_out: V2InferenceOutput,
        kyoku: &KyokuState,
        observer_seat: u8,
        legal_mask: V2LegalMask,
        awaiting_daiminkan_noop: bool,
        cond: V2RewardCond,
        alpha: f32,
        gating: InferenceGatingConfig,
        cfg: &SearchConfig,
    ) -> V2SearchResult {
        engine.v2_pool_init((committed_hero_slot as usize) + 1);
        Self::run_v2_search_from_root(
            engine,
            HeroRootSource::PoolSlot(committed_hero_slot),
            base_out,
            kyoku,
            observer_seat,
            legal_mask,
            awaiting_daiminkan_noop,
            cond,
            alpha,
            gating,
            cfg,
        )
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn run_v2_search_from_root(
        engine: &InferenceEngine,
        hero_root: HeroRootSource<'_>,
        base_out: V2InferenceOutput,
        kyoku: &KyokuState,
        observer_seat: u8,
        legal_mask: V2LegalMask,
        awaiting_daiminkan_noop: bool,
        cond: V2RewardCond,
        alpha: f32,
        gating: InferenceGatingConfig,
        cfg: &SearchConfig,
    ) -> V2SearchResult {
        let greedy_fallback =
            select_v2_greedy_with_gating(kyoku, observer_seat, legal_mask, &base_out, gating);

        let p_u8 = kyoku.rules.num_players;
        let p_cnt = kyoku.rules.active_players();
        if kyoku.phase == DecisionPhase::Finished
            || awaiting_daiminkan_noop
            || legal_mask.count() < 2
            || observer_seat >= p_u8
        {
            return V2SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason: None,
                num_worlds_evaluated: 0,
                base_output: Box::new(base_out),
                candidates: Vec::new(),
            };
        }

        let trigger_reason =
            should_trigger_v2_search(kyoku, observer_seat, legal_mask, &base_out, &cfg.trigger);
        if trigger_reason.is_none() && !cfg.force_trigger {
            return V2SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason: None,
                num_worlds_evaluated: 0,
                base_output: Box::new(base_out),
                candidates: Vec::new(),
            };
        }

        if cfg.sampler.num_worlds == 0 || cfg.top_k_candidates == 0 {
            return V2SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason,
                num_worlds_evaluated: 0,
                base_output: Box::new(base_out),
                candidates: Vec::new(),
            };
        }

        let deadline = (cfg.budget_ms > 0)
            .then(|| std::time::Instant::now() + std::time::Duration::from_millis(cfg.budget_ms));

        let rng_seed = derive_public_rng_seed(cfg.seed, kyoku, observer_seat);
        let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);
        let worlds =
            sample_consistent_worlds_v2(kyoku, observer_seat, &base_out, &cfg.sampler, &mut rng);
        let num_worlds = worlds.len();
        if num_worlds == 0 {
            return V2SearchResult {
                chosen_action: greedy_fallback,
                trigger_reason,
                num_worlds_evaluated: 0,
                base_output: Box::new(base_out),
                candidates: Vec::new(),
            };
        }

        let mut gated_lp = [f32::NEG_INFINITY; NUM_V2_ACTIONS];
        for act in legal_mask.iter() {
            gated_lp[act.index()] =
                v2_gated_action_score(kyoku, observer_seat, legal_mask, &base_out, act, gating);
        }

        let root_actions = select_v2_root_candidates(legal_mask, &gated_lp, cfg.top_k_candidates);
        let num_cands = root_actions.len();
        let total_trajs = num_cands * num_worlds;
        let num_opps = p_cnt - 1;
        let active_v2_seats = if p_cnt == 3 {
            [true, true, true, false]
        } else {
            [true; 4]
        };

        // 1. Build 1 sanitized world state per sampled world (`0..num_worlds`) on CPU first
        //    (maximizing parallel CPU throughput before holding any ephemeral GPU slot lease).
        let mut base_world_sims: Vec<KyokuState> = Vec::with_capacity(num_worlds);
        for world in &worlds {
            base_world_sims.push(build_sanitized_world_sim(kyoku, observer_seat, world));
        }

        // Lease a collision-free block of `total_trajs * p_cnt` slots in `engine`'s `RingPool`:
        // for trajectory `idx in 0..total_trajs`:
        // - `slot_base + idx * p_cnt + 0`: `observer_seat`
        // - `slot_base + idx * p_cnt + 1 + rel`: active opponent `rel in 0..num_opps`
        let needed_slots = (total_trajs * p_cnt) as u32;
        let slot_lease = engine.v2_acquire_ephemeral_slots(needed_slots);
        let slot_base = slot_lease.base_slot();
        let p_stride = p_cnt as u32;
        let hero_slot = |idx: usize| -> u32 { slot_base + (idx as u32) * p_stride };
        let opp_slot = |idx: usize, rel: usize| -> u32 {
            slot_base + (idx as u32) * p_stride + 1 + (rel as u32)
        };

        let mut clone_srcs: Vec<u32> = Vec::with_capacity(total_trajs);
        let mut clone_dsts: Vec<u32> = Vec::with_capacity(total_trajs);
        match hero_root {
            HeroRootSource::HostRing(parent_ring) => {
                engine.v2_pool_import_slot(hero_slot(0), parent_ring);
                for idx in 1..total_trajs {
                    clone_srcs.push(hero_slot(0));
                    clone_dsts.push(hero_slot(idx));
                }
            }
            HeroRootSource::PoolSlot(src_slot) => {
                for idx in 0..total_trajs {
                    clone_srcs.push(src_slot);
                    clone_dsts.push(hero_slot(idx));
                }
            }
        }
        if !clone_srcs.is_empty() {
            engine.v2_pool_clone_slots(&clone_srcs, &clone_dsts);
        }

        // Reset all opponent rollout KV slots cleanly (`total_steps = 0`) without injecting any OOD
        // pre-root `SelfTurn` passive frames: each opponent's first authentic `V2TableStepper`
        // `Claim` / `SelfTurn` frame already carries the full cumulative 4-seat discard rivers,
        // melds, scores, `table_history`, and sampled world hand + 16-yaku DP.
        let mut reset_opp_slots: Vec<u32> = Vec::with_capacity(total_trajs * num_opps);
        for idx in 0..total_trajs {
            for rel in 0..num_opps {
                reset_opp_slots.push(opp_slot(idx, rel));
            }
        }
        if !reset_opp_slots.is_empty() {
            engine.v2_pool_reset_slots(&reset_opp_slots);
        }

        // Instantiate `(a_root, world)` trajectories and apply `a_root`.
        let mut sims: Vec<KyokuState> = Vec::with_capacity(total_trajs);
        let mut steppers: Vec<V2TableStepper> = Vec::with_capacity(total_trajs);
        for &a_root in &root_actions {
            for w_sim in &base_world_sims {
                let mut sim = w_sim.clone();
                let mut stepper = V2TableStepper::new(&sim, active_v2_seats);
                assert!(
                    stepper.has_pending_v2_frame(observer_seat),
                    "V2 Frame Emission Contract violation at search root: seat {} has no pending frame (phase={:?})",
                    observer_seat,
                    sim.phase
                );
                let ok = stepper.submit_v2_action(&mut sim, observer_seat, a_root);
                debug_assert!(ok, "V2 root candidate action must be legal");
                sims.push(sim);
                steppers.push(stepper);
            }
        }

        // Track `observer_seat`'s latest authentic post-root legal-frame value along each rollout trajectory.
        let mut last_hero_utility = vec![base_out.expected_utility; total_trajs];
        let mut hero_refreshed = vec![false; total_trajs];

        // 2. Lockstep Batched Blind V2 Rollout (`ora_obs = None` everywhere).
        let mut batch_slots: Vec<u32> = Vec::with_capacity(total_trajs * 3);
        let mut batch_frames: Vec<V2EntityObs> = Vec::with_capacity(total_trajs * 3);
        let mut batch_masks: Vec<V2LegalMask> = Vec::with_capacity(total_trajs * 3);
        let mut batch_conds: Vec<V2RewardCond> = Vec::with_capacity(total_trajs * 3);
        let mut batch_meta: Vec<(usize, u8)> = Vec::with_capacity(total_trajs * 3);
        let mut chosen_by_traj: Vec<[Option<V2Action>; 4]> = vec![[None; 4]; total_trajs];
        let mut active_trajs: Vec<usize> = Vec::with_capacity(total_trajs);

        for _step in 0..cfg.horizon_decisions {
            if deadline.is_some_and(|dl| std::time::Instant::now() >= dl) {
                break;
            }
            batch_slots.clear();
            batch_frames.clear();
            batch_masks.clear();
            batch_conds.clear();
            batch_meta.clear();
            active_trajs.clear();

            for idx in 0..total_trajs {
                let sim = &sims[idx];
                let stepper = &steppers[idx];
                let pending_mask = stepper.pending_v2_frames_mask();
                if pending_mask == 0 {
                    continue;
                }
                active_trajs.push(idx);
                chosen_by_traj[idx] = [None; 4];
                let awaiting_dmk = stepper.is_awaiting_daiminkan_noop();

                for seat in 0..p_u8 {
                    if (pending_mask & (1u8 << seat)) == 0 {
                        continue;
                    }
                    assert!(
                        stepper.has_pending_v2_frame(seat),
                        "V2 Frame Emission Contract violation during rollout: seat {} has no pending frame (phase={:?})",
                        seat,
                        sim.phase
                    );
                    let mask = stepper.pending_v2_legal_mask(sim, seat);
                    let (sid, seat_alpha) = if seat == observer_seat {
                        (hero_slot(idx), alpha)
                    } else {
                        let rel = (((seat + p_u8 - observer_seat) % p_u8) as usize) - 1;
                        (opp_slot(idx, rel), alpha)
                    };
                    batch_slots.push(sid);
                    batch_frames.push(V2EntityObs::encode(
                        sim,
                        seat,
                        cond,
                        seat_alpha,
                        awaiting_dmk,
                    ));
                    batch_masks.push(mask);
                    batch_conds.push(cond);
                    batch_meta.push((idx, seat));
                }
            }

            if batch_slots.is_empty() {
                break;
            }

            let batch_outs = engine.v2_pool_forward_batch(
                &batch_slots,
                true,
                &batch_frames,
                None,
                &batch_masks,
                &batch_conds,
            );

            for (((idx, seat), mask), out) in batch_meta
                .iter()
                .copied()
                .zip(batch_masks.iter().copied())
                .zip(batch_outs.iter())
            {
                let act = if seat == observer_seat {
                    hero_refreshed[idx] = true;
                    last_hero_utility[idx] = out.expected_utility;
                    select_v2_greedy_with_gating(&sims[idx], seat, mask, out, gating)
                } else {
                    out.greedy_action(mask)
                };
                chosen_by_traj[idx][seat as usize] = Some(act);
            }

            for &idx in &active_trajs {
                apply_v2_stepper_tick(&mut steppers[idx], &mut sims[idx], &chosen_by_traj[idx]);
            }
        }

        const MAX_HERO_SYNC_TICKS: usize = 8;
        for sync_tick in 0..MAX_HERO_SYNC_TICKS {
            if sync_tick >= (p_u8 as usize)
                && deadline.is_some_and(|dl| std::time::Instant::now() >= dl)
            {
                break;
            }
            batch_slots.clear();
            batch_frames.clear();
            batch_masks.clear();
            batch_conds.clear();
            batch_meta.clear();
            active_trajs.clear();

            for idx in 0..total_trajs {
                if hero_refreshed[idx] || steppers[idx].has_pending_v2_frame(observer_seat) {
                    continue;
                }
                let pending_mask = steppers[idx].pending_v2_frames_mask();
                if pending_mask == 0 {
                    continue;
                }
                let sim = &sims[idx];
                let stepper = &steppers[idx];
                active_trajs.push(idx);
                chosen_by_traj[idx] = [None; 4];
                let awaiting_dmk = stepper.is_awaiting_daiminkan_noop();

                for seat in 0..p_u8 {
                    if (pending_mask & (1u8 << seat)) == 0 {
                        continue;
                    }
                    let mask = stepper.pending_v2_legal_mask(sim, seat);
                    let rel = (((seat + p_u8 - observer_seat) % p_u8) as usize) - 1;
                    let sid = opp_slot(idx, rel);
                    batch_slots.push(sid);
                    batch_frames.push(V2EntityObs::encode(sim, seat, cond, alpha, awaiting_dmk));
                    batch_masks.push(mask);
                    batch_conds.push(cond);
                    batch_meta.push((idx, seat));
                }
            }

            if batch_slots.is_empty() {
                break;
            }

            let batch_outs = engine.v2_pool_forward_batch(
                &batch_slots,
                true,
                &batch_frames,
                None,
                &batch_masks,
                &batch_conds,
            );

            for (((idx, seat), mask), out) in batch_meta
                .iter()
                .copied()
                .zip(batch_masks.iter().copied())
                .zip(batch_outs.iter())
            {
                chosen_by_traj[idx][seat as usize] = Some(out.greedy_action(mask));
            }

            for &idx in &active_trajs {
                apply_v2_stepper_tick(&mut steppers[idx], &mut sims[idx], &chosen_by_traj[idx]);
            }
        }

        // 3. Leaf Utility Evaluation for `observer_seat`:
        //    - Game Over (`None`): exact `settle_final_game` utility
        //    - Kyoku boundary (`Some(...)`): active-seat doubly-zero-sum `TableValueHead`
        //    - Mid-kyoku cutoff with genuine pending hero frame: batched `commit = false` peek
        //    - Mid-kyoku cutoff during opponent hidden `SelfTurn`: `last_hero_utility` (zero OOD frame)
        let mut traj_utilities = vec![0.0f32; total_trajs];
        let mut table_leaf_indices: Vec<usize> = Vec::new();
        let mut table_leaf_obs: Vec<[f32; TABLE_OBS_DIM]> = Vec::new();
        let mut peek_indices: Vec<usize> = Vec::new();
        let mut peek_slots: Vec<u32> = Vec::new();
        let mut peek_frames: Vec<V2EntityObs> = Vec::with_capacity(total_trajs);
        let mut peek_masks: Vec<V2LegalMask> = Vec::new();

        for idx in 0..total_trajs {
            let sim = &sims[idx];
            let stepper = &steppers[idx];
            if sim.phase == DecisionPhase::Finished
                && stepper.pending_v2_frames_mask() == 0
                && let Some(ref outcome) = sim.outcome
            {
                let round_num = sim.round_wind * p_u8 + sim.kyoku_idx;
                match GameState::compute_next_kyoku_params(
                    &sim.rules,
                    round_num,
                    sim.honba,
                    sim.kyotaku,
                    sim.scores,
                    outcome,
                ) {
                    None => {
                        let mut r_cfg = sim.rules;
                        r_cfg.rank_weights = cond.rank_weights;
                        r_cfg.point_bonus_per_10k = cond.point_bonus_per_10k;
                        let (_, final_utils) = r_cfg.settle_final_game(sim.scores, sim.kyotaku);
                        traj_utilities[idx] = final_utils[observer_seat as usize];
                    }
                    Some((nr, nh, nk, next_scores)) => {
                        table_leaf_indices.push(idx);
                        for seat in 0..p_u8 {
                            table_leaf_obs.push(encode_table_obs(
                                &sim.rules,
                                nr / p_u8,
                                nr % p_u8,
                                nh,
                                nk,
                                next_scores,
                                seat,
                            ));
                        }
                    }
                }
            } else if stepper.has_pending_v2_frame(observer_seat) {
                assert!(
                    stepper.has_pending_v2_frame(observer_seat),
                    "V2 Frame Emission Contract violation at leaf peek"
                );
                peek_indices.push(idx);
                peek_slots.push(hero_slot(idx));
                peek_frames.push(V2EntityObs::encode(
                    sim,
                    observer_seat,
                    cond,
                    alpha,
                    stepper.is_awaiting_daiminkan_noop(),
                ));
                peek_masks.push(stepper.pending_v2_legal_mask(sim, observer_seat));
            } else {
                traj_utilities[idx] = last_hero_utility[idx];
            }
        }

        if !peek_slots.is_empty() {
            let peek_conds = vec![cond; peek_slots.len()];
            let peek_outs = engine.v2_pool_forward_batch(
                &peek_slots,
                false,
                &peek_frames,
                None,
                &peek_masks,
                &peek_conds,
            );
            for (&idx, out) in peek_indices.iter().zip(peek_outs.iter()) {
                traj_utilities[idx] = out.expected_utility;
            }
        }

        if !table_leaf_obs.is_empty() {
            let tbl_conds = vec![cond; table_leaf_obs.len()];
            let tbl_vs = engine.forward_table_values(&table_leaf_obs, &tbl_conds);
            let w = cond.rank_weights.0;
            let obs_s = (observer_seat as usize) % p_cnt;
            if p_cnt == 3 {
                let (tri_chunks, _) = tbl_vs.as_chunks::<3>();
                for (&idx, tri_tv) in table_leaf_indices.iter().zip(tri_chunks) {
                    let mut rows = [[0.0f32; 4]; 3];
                    for (s, raw_row) in rows.iter_mut().zip(tri_tv.iter()) {
                        let r_mean = (raw_row[0] + raw_row[1] + raw_row[2]) / 3.0;
                        s[0] = raw_row[0] - r_mean;
                        s[1] = raw_row[1] - r_mean;
                        s[2] = raw_row[2] - r_mean;
                        s[3] = 0.0;
                    }
                    let mut col_mean = [0.0f32; 3];
                    for r in 0..3 {
                        col_mean[r] = (rows[0][r] + rows[1][r] + rows[2][r]) / 3.0;
                    }
                    let s_mean = (tri_tv[0][4] + tri_tv[1][4] + tri_tv[2][4]) / 3.0;
                    let centered_s = tri_tv[obs_s][4] - s_mean;
                    let centered = [
                        rows[obs_s][0] - col_mean[0],
                        rows[obs_s][1] - col_mean[1],
                        rows[obs_s][2] - col_mean[2],
                        0.0,
                    ];
                    traj_utilities[idx] = w[0] * centered[0]
                        + w[1] * centered[1]
                        + w[2] * centered[2]
                        + cond.point_bonus_per_10k * centered_s;
                }
            } else {
                for (&idx, quad_tv) in table_leaf_indices.iter().zip(tbl_vs.as_chunks::<4>().0) {
                    let mut col_mean = [0.0f32; 4];
                    let mut s_mean = 0.0f32;
                    for row in quad_tv {
                        for r in 0..4 {
                            col_mean[r] += 0.25 * row[r];
                        }
                        s_mean += 0.25 * row[4];
                    }
                    let mut centered = [
                        quad_tv[obs_s][0] - col_mean[0],
                        quad_tv[obs_s][1] - col_mean[1],
                        quad_tv[obs_s][2] - col_mean[2],
                        quad_tv[obs_s][3] - col_mean[3],
                    ];
                    let row_mean = 0.25 * (centered[0] + centered[1] + centered[2] + centered[3]);
                    for v in &mut centered {
                        *v -= row_mean;
                    }
                    let centered_s = quad_tv[obs_s][4] - s_mean;
                    traj_utilities[idx] = w[0] * centered[0]
                        + w[1] * centered[1]
                        + w[2] * centered[2]
                        + w[3] * centered[3]
                        + cond.point_bonus_per_10k * centered_s;
                }
            }
        }

        // 4. Rank root candidates by mean rollout utility + gated policy log-prob tie-breaker.
        let mut sum_legal_lp = 0.0f32;
        let mut cnt_legal_lp = 0usize;
        for act in legal_mask.iter() {
            let lp = gated_lp[act.index()];
            if lp.is_finite() {
                sum_legal_lp += lp;
                cnt_legal_lp += 1;
            }
        }
        let mean_legal_lp = if cnt_legal_lp > 0 {
            sum_legal_lp / (cnt_legal_lp as f32)
        } else {
            0.0
        };

        let prior_scale = 0.05
            * (alpha.clamp(1e-5, 1.0) / V2_DEFAULT_EVAL_ALPHA)
            * (cond.rms_total(p_u8) / 3.5_f32.sqrt());
        let inv_worlds = 1.0f32 / (num_worlds as f32);
        let mut candidates: Vec<V2CandidateEval> = Vec::with_capacity(num_cands);
        for (c_idx, &act) in root_actions.iter().enumerate() {
            let slice = &traj_utilities[c_idx * num_worlds..(c_idx + 1) * num_worlds];
            let mean_u: f32 = slice.iter().copied().sum::<f32>() * inv_worlds;
            let a_i = act.index();
            let prior_prob = base_out.probs[a_i];
            let prior_adv = prior_scale * (gated_lp[a_i] - mean_legal_lp).clamp(-2.0, 2.0);
            let score = mean_u + cfg.prior_utility_blend * prior_adv;
            candidates.push(V2CandidateEval {
                action: act,
                prior_prob,
                mean_rollout_utility: mean_u,
                score,
            });
        }

        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| gated_lp[b.action.index()].total_cmp(&gated_lp[a.action.index()]))
                .then_with(|| a.action.0.cmp(&b.action.0))
        });

        let chosen_action = candidates[0].action;
        V2SearchResult {
            chosen_action,
            trigger_reason,
            num_worlds_evaluated: num_worlds,
            base_output: Box::new(base_out),
            candidates,
        }
    }
}

enum HeroRootSource<'a> {
    HostRing(&'a V2RingHistory),
    PoolSlot(u32),
}

fn select_v2_root_candidates(
    legal_mask: V2LegalMask,
    gated_lp: &[f32; NUM_V2_ACTIONS],
    top_k: usize,
) -> Vec<V2Action> {
    let mut ordered: Vec<V2Action> = legal_mask.iter().collect();
    ordered.sort_by(|&a, &b| {
        gated_lp[b.index()]
            .total_cmp(&gated_lp[a.index()])
            .then_with(|| a.0.cmp(&b.0))
    });

    let keep = top_k.max(2).min(ordered.len());
    let mut cands: Vec<V2Action> = ordered[..keep].to_vec();

    if legal_mask.contains(V2Action::PASS) && !cands.contains(&V2Action::PASS) {
        cands.push(V2Action::PASS);
    }
    if legal_mask.contains(V2Action::KITA) && !cands.contains(&V2Action::KITA) {
        cands.push(V2Action::KITA);
    }
    for act in legal_mask.iter() {
        if matches!(
            act.decode(),
            Some(V2DecodedAction::Tile {
                family: V2TileFamily::Ron | V2TileFamily::Tsumo,
                ..
            })
        ) && !cands.contains(&act)
        {
            cands.push(act);
        }
    }
    let has_riichi_cand = cands.iter().any(|&act| {
        matches!(
            act.decode(),
            Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
        )
    });
    if !has_riichi_cand
        && let Some(&top_riichi) = ordered.iter().find(|&&act| {
            matches!(
                act.decode(),
                Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
            )
        })
    {
        cands.push(top_riichi);
    }
    cands
}

fn apply_v2_stepper_tick(
    stepper: &mut V2TableStepper,
    kyoku: &mut KyokuState,
    v2_actions: &[Option<V2Action>; 4],
) {
    let initial_pending = stepper.pending_v2_frames_mask();
    let initial_dmk = stepper.is_awaiting_daiminkan_noop();
    let meld_caller = match kyoku.phase {
        DecisionPhase::MeldDiscard { actor } => Some(actor),
        _ => None,
    };
    let mut rem = *v2_actions;
    for seat in 0..4u8 {
        let s = seat as usize;
        if (initial_pending & (1u8 << seat)) != 0
            && (initial_dmk || (meld_caller.is_some() && meld_caller != Some(seat)))
            && let Some(act) = rem[s].take()
        {
            let ok = stepper.submit_v2_action(kyoku, seat, act);
            debug_assert!(ok);
        }
    }
    for seat in 0..4u8 {
        let s = seat as usize;
        if (initial_pending & (1u8 << seat)) != 0
            && let Some(act) = rem[s].take()
        {
            let ok = stepper.submit_v2_action(kyoku, seat, act);
            debug_assert!(ok);
        }
    }
}
