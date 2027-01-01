//! Live `mjai` (`mjsonp` JSONL) game session state machine and `stdio` / `TCP` client & server bot.
//!
//! Bridges Janri's canonical 46-action discrete policy/search space (including two-step
//! `Reach -> ReachDiscard` and `Kan -> KanSelect` micro-states) to external `mjai` coordinators
//! and the `riichi.dev` WebSocket daemon.

use anyhow::{Context, Result, bail};
use clap::Args;
use janri_core::mjai::parse_known_tile;
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent, RankWeights, RulesetConfig,
    V2DecodedAction, V2LegalMask, V2MjaiFrameDisposition, V2TileFamily, action_to_mjai_response,
    classify_v2_mjai_frame_emission, v2_action_to_mjai_response,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput, V2RingHistory,
};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::{BeliefSamplerConfig, PosteriorSearchEngine, SearchConfig, SearchTriggerConfig};
use janri_shanten::Tile34;
use serde_json::{Value, json};
use std::cell::{Cell, RefCell};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

/// Optional fine-grained blind posterior search trigger & belief sampler CLI overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Args)]
pub struct CliSearchTuningArgs {
    /// Minimum legal-action policy Shannon entropy (nats) to trigger search (default `0.85`).
    #[arg(long)]
    pub search_min_entropy: Option<f32>,
    /// Maximum `p_top1 - p_top2` probability gap to trigger search (default `0.22`).
    #[arg(long)]
    pub search_max_gap: Option<f32>,
    /// High-confidence fast-path skip threshold `p_top1 >= thresh` except on `MinogashiCheck` (`0.0` disables; default `0.85`).
    #[arg(long)]
    pub search_max_top1_skip: Option<f32>,
    /// All-Last close-race point distance threshold to trigger search (`0` disables All-Last margin trigger; default `8000`).
    #[arg(long)]
    pub search_close_points: Option<i32>,
    /// Number of top root policy candidates evaluated per posterior world (default `4`).
    #[arg(long)]
    pub search_top_k: Option<usize>,
    /// Root `AdvHead` utility blend weight for rollout tie-breaking (default `0.15`).
    #[arg(long)]
    pub search_prior_blend: Option<f32>,
    /// Number of 136-tile Gibbs sweeps per sampled posterior world (default `2`).
    #[arg(long)]
    pub search_gibbs_sweeps: Option<usize>,
    /// Unconditionally trigger posterior rollout search on every non-forced decision (`legal >= 2`).
    #[arg(long)]
    pub search_force: bool,
}

/// Build an optional [`SearchConfig`] from CLI search arguments (`--search-worlds`, `--search-depth`, `--search-budget-ms`).
pub fn build_optional_search_config(
    search_worlds: usize,
    search_depth_turns: usize,
    search_budget_ms: u64,
) -> Option<SearchConfig> {
    build_optional_search_config_with_tuning(
        search_worlds,
        search_depth_turns,
        search_budget_ms,
        CliSearchTuningArgs::default(),
    )
}

/// Build an optional [`SearchConfig`] incorporating fine-grained [`CliSearchTuningArgs`] overrides.
pub fn build_optional_search_config_with_tuning(
    search_worlds: usize,
    search_depth_turns: usize,
    search_budget_ms: u64,
    tuning: CliSearchTuningArgs,
) -> Option<SearchConfig> {
    if search_worlds == 0 {
        return None;
    }
    let mut num_worlds = search_worlds;
    let mut horizon_decisions = (search_depth_turns.max(1) * 4).clamp(4, 16);
    if !tuning.search_force {
        if search_budget_ms > 0 && search_budget_ms < 80 {
            num_worlds = num_worlds.min(16);
            horizon_decisions = horizon_decisions.min(4);
        } else if search_budget_ms > 0 && search_budget_ms < 200 {
            num_worlds = num_worlds.min(32);
            horizon_decisions = horizon_decisions.min(6);
        }
    }

    let mut trigger = SearchTriggerConfig::default();
    if let Some(ent) = tuning.search_min_entropy {
        trigger.min_entropy_nats = ent.max(0.0);
    }
    if let Some(gap) = tuning.search_max_gap {
        trigger.top2_prob_gap_max = gap.clamp(0.0, 1.0);
    }
    if let Some(skip) = tuning.search_max_top1_skip {
        trigger.max_skip_top1_prob = skip.clamp(0.0, 1.0);
    }
    if let Some(pts) = tuning.search_close_points {
        if pts <= 0 {
            trigger.always_in_all_last_close_race = false;
            trigger.close_race_point_margin = 0;
        } else {
            trigger.always_in_all_last_close_race = true;
            trigger.close_race_point_margin = pts;
        }
    }

    let mut sampler = BeliefSamplerConfig {
        num_worlds,
        ..BeliefSamplerConfig::default()
    };
    if let Some(sweeps) = tuning.search_gibbs_sweeps {
        sampler.gibbs_sweeps = sweeps;
    }

    let mut cfg = SearchConfig {
        trigger,
        sampler,
        force_trigger: tuning.search_force,
        horizon_decisions,
        budget_ms: search_budget_ms,
        ..SearchConfig::default()
    };
    if let Some(k) = tuning.search_top_k {
        cfg.top_k_candidates = k.max(2);
    }
    if let Some(blend) = tuning.search_prior_blend {
        cfg.prior_utility_blend = blend.max(0.0);
    }
    Some(cfg)
}

/// Incremental live `mjai` game session shared by `janri bot` (`stdio` / `TCP`) and `janri riichi-dev`.
#[derive(Clone, Debug)]
pub struct LiveMjaiSession {
    pub hero_seat: u8,
    pub rules: RulesetConfig,
    pub rank_weights: RankWeights,
    pub gating: InferenceGatingConfig,
    pub search_cfg: Option<SearchConfig>,
    pub tracked_scores: [i32; 4],
    pub table_history: [janri_core::SeatGameHistory; 4],
    pub kyoku: Option<KyokuState>,
    pub player_names: Vec<String>,
    /// Tracks whether `decide_response` has already answered the current actionable phase prompt,
    /// preventing duplicate emissions when non-actionable notifications (`reach_accepted`, `dora`)
    /// arrive in line-by-line `stdio` mode while still supporting batched `riichi.dev` observations.
    responded_current_prompt: Cell<bool>,
    /// Tracks whether Hero just emitted `MjaiEvent::Reach` and is awaiting either the server's
    /// echoed `reach` event or a direct follow-up discard prompt (`none` or empty-events `request_action`).
    pending_hero_reach_echo: Cell<bool>,
    /// Stateful `W = 128` temporal KV ring buffer allocated lazily when driving a `ModelGeneration::V2` FTT engine.
    pub(crate) v2_ring: RefCell<Option<V2RingHistory>>,
    /// Queued `(obs, mask)` frames emitted since the previous `decide_response` call under the V2 Frame Emission Contract.
    pub(crate) v2_pending_frames: RefCell<Vec<(V2EntityObs, V2LegalMask)>>,
    /// Cached follow-up `MjaiEvent::Dahai` chosen by a V2 atomic `Riichi*` (`4..=7`) action so step 2 replies in 0 extra frames.
    pub(crate) v2_pending_riichi_dahai: RefCell<Option<MjaiEvent>>,
    /// Most recent root [`V2InferenceOutput`] evaluated on the active prompt (used by `riichi.dev` zero-forfeit fallback).
    v2_last_output: RefCell<Option<Box<V2InferenceOutput>>>,
}

impl LiveMjaiSession {
    pub fn new(
        hero_seat: u8,
        rules: RulesetConfig,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
        search_cfg: Option<SearchConfig>,
    ) -> Self {
        let mut tracked_scores = [rules.start_score; 4];
        if rules.is_sanma() {
            tracked_scores[3] = 0;
        }
        Self {
            hero_seat,
            rules,
            rank_weights,
            gating,
            search_cfg,
            tracked_scores,
            table_history: [janri_core::SeatGameHistory::default(); 4],
            kyoku: None,
            player_names: Vec::new(),
            responded_current_prompt: Cell::new(false),
            pending_hero_reach_echo: Cell::new(false),
            v2_ring: RefCell::new(None),
            v2_pending_frames: RefCell::new(Vec::with_capacity(16)),
            v2_pending_riichi_dahai: RefCell::new(None),
            v2_last_output: RefCell::new(None),
        }
    }

    fn reset_v2_kyoku_state(&self) {
        if let Some(ref mut r) = *self.v2_ring.borrow_mut() {
            r.reset();
        }
        self.v2_pending_frames.borrow_mut().clear();
        *self.v2_pending_riichi_dahai.borrow_mut() = None;
        *self.v2_last_output.borrow_mut() = None;
    }

    /// Reset table state at `start_game`.
    pub fn reset_game(
        &mut self,
        hero_seat: Option<u8>,
        names: Vec<String>,
        rank_weights_override: Option<RankWeights>,
    ) -> Result<()> {
        let max_seats = self.rules.active_players() as u8;
        if let Some(seat) = hero_seat {
            if seat >= max_seats {
                bail!(
                    "invalid hero seat id {seat} in start_game (expected 0..={})",
                    max_seats - 1
                );
            }
            self.hero_seat = seat;
        }
        if let Some(rw) = rank_weights_override {
            self.rank_weights = rw;
            self.rules.rank_weights = rw;
        }
        let active_players = self.rules.active_players();
        if matches!(names.len(), 3 | 4) && names.len() != active_players {
            bail!(
                "start_game player count ({}) mismatches configured ruleset active_players ({})",
                names.len(),
                active_players
            );
        }
        if !names.is_empty() {
            self.player_names = names;
        }
        self.tracked_scores = [self.rules.start_score; 4];
        if self.rules.is_sanma() {
            self.tracked_scores[3] = 0;
        }
        self.table_history = [janri_core::SeatGameHistory::default(); 4];
        self.kyoku = None;
        self.responded_current_prompt.set(false);
        self.pending_hero_reach_echo.set(false);
        self.reset_v2_kyoku_state();
        Ok(())
    }

    /// Clear the per-prompt response latch (used when an explicit `request_action` frame arrives).
    pub fn clear_prompt_latch(&self) {
        self.responded_current_prompt.set(false);
    }

    /// If Hero previously emitted `MjaiEvent::Reach` and the coordinator immediately prompts for the
    /// riichi declaration discard without echoing `{"type":"reach"}` back first, advance `KyokuState`
    /// into `DecisionPhase::ReachDiscard { actor: hero_seat }`.
    pub fn materialize_pending_reach_if_needed(&mut self) {
        if !self.pending_hero_reach_echo.get() {
            return;
        }
        self.pending_hero_reach_echo.set(false);
        if let Some(ks) = self.kyoku.as_mut()
            && ks.phase
                == (DecisionPhase::SelfTurn {
                    actor: self.hero_seat,
                })
        {
            let _ = ks.apply_action(self.hero_seat, Action::REACH);
            self.responded_current_prompt.set(false);
        }
    }

    /// Advance the live session state on an incoming [`MjaiEvent`].
    pub fn ingest_event(&mut self, ev: &MjaiEvent) -> Result<()> {
        match ev {
            MjaiEvent::StartGame { id, names, .. } => {
                self.reset_game(*id, names.clone(), None)?;
            }
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = self.kyoku.as_mut() {
                    prev.record_completed_into_history(&mut self.table_history);
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    self.rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    self.tracked_scores,
                    tehais,
                )?;
                ks.table_history = self.table_history;
                self.tracked_scores = ks.scores;
                self.kyoku = Some(ks);
                self.responded_current_prompt.set(false);
                self.pending_hero_reach_echo.set(false);
                self.reset_v2_kyoku_state();
            }
            MjaiEvent::Reach { actor } => {
                if *actor == self.hero_seat {
                    self.pending_hero_reach_echo.set(false);
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
                self.responded_current_prompt.set(false);
            }
            MjaiEvent::Tsumo { .. }
            | MjaiEvent::Chi { .. }
            | MjaiEvent::Pon { .. }
            | MjaiEvent::Daiminkan { .. } => {
                self.pending_hero_reach_echo.set(false);
                *self.v2_pending_riichi_dahai.borrow_mut() = None;
                *self.v2_last_output.borrow_mut() = None;
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
                self.responded_current_prompt.set(false);
                self.capture_v2_emitted_frame_if_needed(ev);
            }
            MjaiEvent::Dahai { .. }
            | MjaiEvent::Ankan { .. }
            | MjaiEvent::Kakan { .. }
            | MjaiEvent::Kita { .. } => {
                self.pending_hero_reach_echo.set(false);
                *self.v2_pending_riichi_dahai.borrow_mut() = None;
                *self.v2_last_output.borrow_mut() = None;
                let mut deferred_claim = false;
                if let Some(ks) = self.kyoku.as_mut() {
                    let p_cnt = ks.rules.active_players();
                    let p_u8 = p_cnt as u8;
                    // Unconditionally open the pre-resolution `DecisionPhase::Claim` window first
                    // (both in omniscient replay and in live non-omniscient online play) so
                    // `capture_v2_emitted_frame_if_needed` encodes the exact pre-resolution state
                    // (`is_ippatsu` preserved, `total_kans` pre-increment, `Kita` `any_call_or_kan`
                    // pre-set, and red-five `Ankan` `has_aka` exact) matching `V2TableStepper` bit-for-bit
                    match ev {
                        MjaiEvent::Dahai {
                            actor,
                            pai,
                            tsumogiri,
                        } if *actor < p_u8 => {
                            ks.resolve_pending_claims_as_all_pass();
                            let (tile, is_aka) = parse_known_tile(pai)?;
                            let is_reach_discard =
                                matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                                    || (ks.players[*actor as usize].reach_declared
                                        && !ks.players[*actor as usize].is_riichi);
                            ks.kuikae_forbidden = 0;
                            ks.execute_discard_without_auto_resolve(
                                *actor,
                                tile,
                                is_aka,
                                is_reach_discard,
                                Some(*tsumogiri),
                            );
                            deferred_claim = true;
                        }
                        MjaiEvent::Ankan { actor, consumed } if *actor < p_u8 => {
                            ks.resolve_pending_claims_as_all_pass();
                            let (kt, a0) = parse_known_tile(&consumed[0])?;
                            let (_, a1) = parse_known_tile(&consumed[1])?;
                            let (_, a2) = parse_known_tile(&consumed[2])?;
                            let (_, a3) = parse_known_tile(&consumed[3])?;
                            ks.execute_self_kan_without_auto_resolve_ext(
                                *actor,
                                kt,
                                Some((true, a0 || a1 || a2 || a3)),
                            );
                            deferred_claim = true;
                        }
                        MjaiEvent::Kakan { actor, pai, .. } if *actor < p_u8 => {
                            ks.resolve_pending_claims_as_all_pass();
                            let (kt, add_aka) = parse_known_tile(pai)?;
                            ks.execute_self_kan_without_auto_resolve_ext(
                                *actor,
                                kt,
                                Some((false, add_aka)),
                            );
                            deferred_claim = true;
                        }
                        MjaiEvent::Kita { actor, pai } if ks.rules.is_sanma() && *actor < p_u8 => {
                            if !pai.is_empty() && pai != "N" && pai != "4z" {
                                ks.apply_live_mjai_event(ev)?;
                            } else {
                                ks.resolve_pending_claims_as_all_pass();
                                ks.execute_kita_without_auto_resolve(*actor);
                                deferred_claim = true;
                            }
                        }
                        _ => {
                            ks.apply_live_mjai_event(ev)?;
                        }
                    }
                    self.tracked_scores = ks.scores;
                }
                self.responded_current_prompt.set(false);
                self.capture_v2_emitted_frame_if_needed(ev);
                if deferred_claim
                    && let Some(ks) = self.kyoku.as_mut()
                    && let DecisionPhase::Claim {
                        discarder,
                        tile,
                        is_ankan,
                        ..
                    } = ks.phase
                {
                    let p_u8 = ks.rules.active_players() as u8;
                    let mut any_open = false;
                    for opp in 0..p_u8 {
                        if opp == discarder {
                            continue;
                        }
                        if ks.legal_actions(opp).is_empty() {
                            if !is_ankan && ks.players[opp as usize].unknown_tiles == 0 {
                                let waits = ks.players[opp as usize]
                                    .current_waits_mask_for_players(ks.rules.num_players);
                                let in_r = ks.players[opp as usize].is_riichi;
                                ks.players[opp as usize]
                                    .furiten
                                    .record_passed_tile(tile, waits, in_r);
                            }
                            ks.claim_responses[opp as usize] = Some(Action::PASS);
                        } else {
                            any_open = true;
                        }
                    }
                    let has_hidden_opponents = (0..p_u8)
                        .any(|opp| opp != discarder && ks.players[opp as usize].unknown_tiles > 0);
                    if !any_open && !has_hidden_opponents {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                    self.tracked_scores = ks.scores;
                }
            }
            MjaiEvent::ReachAccepted { scores, deltas, .. }
            | MjaiEvent::Hora { scores, deltas, .. }
            | MjaiEvent::Ryukyoku { scores, deltas, .. } => {
                if matches!(ev, MjaiEvent::Hora { .. } | MjaiEvent::Ryukyoku { .. }) {
                    self.pending_hero_reach_echo.set(false);
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                } else if let Some(sc) = scores {
                    self.tracked_scores = *sc;
                    if self.rules.is_sanma() {
                        self.tracked_scores[3] = 0;
                    }
                } else if let Some(d) = deltas {
                    for (dst, &dv) in self
                        .tracked_scores
                        .iter_mut()
                        .take(self.rules.active_players())
                        .zip(d.iter())
                    {
                        *dst += dv;
                    }
                }
            }
            MjaiEvent::None => {
                if self.pending_hero_reach_echo.get() {
                    self.materialize_pending_reach_if_needed();
                } else if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dora { .. } | MjaiEvent::EndKyoku => {
                if matches!(ev, MjaiEvent::EndKyoku) {
                    self.pending_hero_reach_echo.set(false);
                    self.reset_v2_kyoku_state();
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    if matches!(ev, MjaiEvent::EndKyoku) {
                        ks.record_completed_into_history(&mut self.table_history);
                    }
                }
            }
            MjaiEvent::EndGame => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    ks.record_completed_into_history(&mut self.table_history);
                }
                self.kyoku = None;
                self.responded_current_prompt.set(false);
                self.pending_hero_reach_echo.set(false);
                self.reset_v2_kyoku_state();
            }
        }
        Ok(())
    }

    /// Capture a `K = 39` [`V2EntityObs`] frame whenever `ev` satisfies `classify_v2_mjai_frame_emission`
    /// (`<= 96` frames per kyoku, matching `V2TableStepper` bit-for-bit).
    fn capture_v2_emitted_frame_if_needed(&mut self, ev: &MjaiEvent) {
        if self.hero_seat >= self.rules.active_players() as u8 {
            return;
        }
        if classify_v2_mjai_frame_emission(self.hero_seat, ev) != V2MjaiFrameDisposition::EmitFrame
        {
            return;
        }
        let Some(ks) = self.kyoku.as_mut() else {
            return;
        };
        if ks.players[self.hero_seat as usize].unknown_tiles > 0 {
            return;
        }

        let awaiting_dmk =
            matches!(ev, MjaiEvent::Daiminkan { actor, .. } if *actor != self.hero_seat);
        if awaiting_dmk {
            let cond =
                janri_core::V2RewardCond::new(self.rank_weights, self.rules.point_bonus_per_10k);
            let obs = V2EntityObs::encode(ks, self.hero_seat, cond, V2_DEFAULT_EVAL_ALPHA, true);
            self.v2_pending_frames
                .borrow_mut()
                .push((obs, V2LegalMask::NOOP_ONLY));
            return;
        }

        // If `ks.phase` already auto-resolved an unclaimable opponent discard/kan (e.g. when all 4 hands are known),
        // temporarily restore the transient `DecisionPhase::Claim` window so `V2EntityObs` matches `V2TableStepper` identically.
        let saved_phase = ks.phase;
        let restored_claim = match ev {
            MjaiEvent::Dahai { actor, pai, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(pai)
                    .ok()
                    .map(|(tile, is_aka)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka,
                        is_kakan: false,
                        is_ankan: false,
                        is_kita: false,
                    })
            }
            MjaiEvent::Ankan { actor, consumed }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(&consumed[0])
                    .ok()
                    .map(|(tile, _)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka: false,
                        is_kakan: false,
                        is_ankan: true,
                        is_kita: false,
                    })
            }
            MjaiEvent::Kakan { actor, pai, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                parse_known_tile(pai)
                    .ok()
                    .map(|(tile, is_aka)| DecisionPhase::Claim {
                        discarder: *actor,
                        tile,
                        is_aka,
                        is_kakan: true,
                        is_ankan: false,
                        is_kita: false,
                    })
            }
            MjaiEvent::Kita { actor, .. }
                if *actor != self.hero_seat
                    && !matches!(saved_phase, DecisionPhase::Claim { .. }) =>
            {
                Some(DecisionPhase::Claim {
                    discarder: *actor,
                    tile: Tile34(30),
                    is_aka: false,
                    is_kakan: false,
                    is_ankan: false,
                    is_kita: true,
                })
            }
            _ => None,
        };

        if let Some(claim_ph) = restored_claim {
            ks.phase = claim_ph;
        }
        let mask = match ev {
            MjaiEvent::Chi { actor, .. } | MjaiEvent::Pon { actor, .. }
                if *actor != self.hero_seat =>
            {
                V2LegalMask::NOOP_ONLY
            }
            _ if restored_claim.is_some() => V2LegalMask::NOOP_ONLY,
            _ => {
                let m = ks.legal_v2_actions(self.hero_seat);
                if m.is_empty() {
                    V2LegalMask::NOOP_ONLY
                } else {
                    m
                }
            }
        };
        let cond = janri_core::V2RewardCond::new(self.rank_weights, self.rules.point_bonus_per_10k);
        let obs = V2EntityObs::encode(ks, self.hero_seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
        ks.phase = saved_phase;
        self.v2_pending_frames.borrow_mut().push((obs, mask));
    }

    /// True iff `hero_seat` currently holds an actionable turn or open claim window.
    fn is_hero_actionable(&self, ks: &KyokuState) -> bool {
        if self.hero_seat >= ks.rules.active_players() as u8 || self.responded_current_prompt.get()
        {
            return false;
        }
        let hero_player = &ks.players[self.hero_seat as usize];
        if hero_player.unknown_tiles > 0 {
            return false;
        }
        match ks.phase {
            DecisionPhase::SelfTurn { actor } if actor == self.hero_seat => {
                // In stream mode (`wall == None`), `KyokuState` enters `SelfTurn { actor }` after
                // `StartKyoku`, a passed `Dahai`, or `Ankan/Kakan/Daiminkan` while waiting for the
                // server's `Tsumo` event. Hero has drawn their 14th (or post-meld `3k + 2`) tile
                // iff `hand.total_tiles() % 3 == 2`
                hero_player.hand.total_tiles() % 3 == 2
            }
            DecisionPhase::ReachDiscard { actor }
            | DecisionPhase::MeldDiscard { actor }
            | DecisionPhase::KanSelect { actor } => actor == self.hero_seat,
            DecisionPhase::Claim { discarder, .. } => {
                discarder != self.hero_seat && ks.claim_responses[self.hero_seat as usize].is_none()
            }
            _ => false,
        }
    }

    /// Decide the outgoing [`MjaiEvent`] response for `hero_seat` along with the root [`InferenceOutput`]
    /// (if neural evaluation ran).
    pub fn decide_response_with_output(
        &self,
        engine: &InferenceEngine,
    ) -> Result<(MjaiEvent, Option<InferenceOutput>)> {
        if engine.generation() == ModelGeneration::V2 {
            let ev = self.decide_v2_response(engine)?;
            return Ok((ev, None));
        }

        let Some(ks) = &self.kyoku else {
            return Ok((MjaiEvent::None, None));
        };
        if !self.is_hero_actionable(ks) {
            return Ok((MjaiEvent::None, None));
        }

        let legal = ks.legal_actions(self.hero_seat);
        if legal.is_empty() {
            return Ok((MjaiEvent::None, None));
        }

        self.responded_current_prompt.set(true);

        let (chosen, base_out) = self.select_action_on_state(engine, ks, legal);

        // Two-step `KanSelect` micro-state resolution:
        // When `Action::KAN` is chosen on a self turn with >= 2 distinct Ankan/Kakan candidates,
        // immediately transition a cloned `KyokuState` into `DecisionPhase::KanSelect { actor: hero_seat }`
        // (`at_kan_select == true`, routing through dedicated `kan_select_head`) to pick the exact quad tile
        // and emit a single protocol-compliant `ankan` or `kakan` `MjaiEvent`
        let mut resolved_kan_tile: Option<Tile34> = None;
        if chosen == Action::KAN
            && !matches!(ks.phase, DecisionPhase::Claim { .. })
            && ks.kan_candidates_mask(self.hero_seat).count_ones() >= 2
        {
            let mut ks2 = ks.clone();
            if ks2.apply_action(self.hero_seat, Action::KAN) {
                let legal2 = ks2.legal_actions(self.hero_seat);
                if !legal2.is_empty() {
                    let (kan_act, _) = self.select_action_on_state(engine, &ks2, legal2);
                    resolved_kan_tile = kan_act.as_kan_tile();
                }
            }
        }

        let response = action_to_mjai_response(ks, self.hero_seat, chosen, resolved_kan_tile);
        if matches!(response, MjaiEvent::Reach { actor } if actor == self.hero_seat) {
            self.pending_hero_reach_echo.set(true);
        }
        Ok((response, Some(base_out)))
    }

    /// Decide the outgoing [`MjaiEvent`] response for `hero_seat`.
    pub fn decide_response(&self, engine: &InferenceEngine) -> Result<MjaiEvent> {
        let (ev, _) = self.decide_response_with_output(engine)?;
        Ok(ev)
    }

    /// Evaluate `engine` on `ks` for `hero_seat` even over a custom [`LegalActionMask`]
    /// (used by `riichi.dev` fallback scoring when `possible_actions` diverges from local state).
    pub fn evaluate_custom_mask(
        &self,
        engine: &InferenceEngine,
        mask: LegalActionMask,
    ) -> Option<InferenceOutput> {
        if engine.generation() != ModelGeneration::V1 {
            return None;
        }
        let ks = self.kyoku.as_ref()?;
        if self.hero_seat >= 4 || mask.is_empty() {
            return None;
        }
        let pub_obs = PublicObs::encode(ks, self.hero_seat);
        Some(engine.forward_single(&pub_obs, None, mask, self.rank_weights, self.gating))
    }

    /// Evaluate `engine` in `DecisionPhase::KanSelect` (`at_kan_select == true`, routing `0..=33`
    /// through `kan_select_head`) over `mask` for multi-kan fallback disambiguation.
    pub fn evaluate_kan_select_mask(
        &self,
        engine: &InferenceEngine,
        mask: LegalActionMask,
    ) -> Option<InferenceOutput> {
        if engine.generation() != ModelGeneration::V1 {
            return None;
        }
        let mut ks2 = self.kyoku.as_ref()?.clone();
        if self.hero_seat >= 4 || mask.is_empty() {
            return None;
        }
        ks2.phase = DecisionPhase::KanSelect {
            actor: self.hero_seat,
        };
        let pub_obs = PublicObs::encode(&ks2, self.hero_seat);
        Some(engine.forward_single(&pub_obs, None, mask, self.rank_weights, self.gating))
    }

    /// Re-mask the most recent committed V2 root [`V2InferenceOutput`] over `custom_mask` (zero
    /// duplicate temporal `t + 1` forward pass), falling back to a non-mutating [`V2RingHistory::probe`]
    /// Only when called before `decide_response` has evaluated the current prompt.
    pub fn evaluate_v2_custom_mask(
        &self,
        engine: &InferenceEngine,
        custom_mask: V2LegalMask,
    ) -> Option<Box<V2InferenceOutput>> {
        if engine.generation() != ModelGeneration::V2
            || self.hero_seat >= 4
            || custom_mask.is_empty()
        {
            return None;
        }
        if let Some(ref cached) = *self.v2_last_output.borrow() {
            let mut remasked = cached.clone();
            remasked.masked_log_probs.fill(f32::NEG_INFINITY);
            remasked.probs.fill(0.0);
            let mut max_logit = f32::NEG_INFINITY;
            for act in custom_mask.iter() {
                let l = remasked.policy_logits[act.index()];
                if l > max_logit {
                    max_logit = l;
                }
            }
            if max_logit.is_finite() {
                let mut sum_exp = 0.0f64;
                for act in custom_mask.iter() {
                    let e = ((remasked.policy_logits[act.index()] - max_logit) as f64).exp();
                    remasked.probs[act.index()] = e as f32;
                    sum_exp += e;
                }
                let log_z = (max_logit as f64) + sum_exp.max(1e-30).ln();
                let inv_z = (1.0 / sum_exp.max(1e-30)) as f32;
                for act in custom_mask.iter() {
                    let idx = act.index();
                    remasked.probs[idx] *= inv_z;
                    remasked.masked_log_probs[idx] =
                        ((remasked.policy_logits[idx] as f64) - log_z) as f32;
                }
            }
            return Some(remasked);
        }
        let ks = self.kyoku.as_ref()?;
        let mut ring_borrow = self.v2_ring.borrow_mut();
        let ring = ring_borrow.get_or_insert_with(|| engine.v2_new_ring());
        let mut probe = ring.probe();
        let pending = self.v2_pending_frames.borrow();
        let prior_count = pending.len().saturating_sub(1);
        let eval_alpha = engine.config().v2_eval_alpha.clamp(1e-5, 1.0);
        let cond = janri_core::V2RewardCond::new(self.rank_weights, self.rules.point_bonus_per_10k);
        for (f_obs, f_mask) in pending.iter().take(prior_count) {
            let mut stamped = *f_obs;
            stamped.set_alpha(eval_alpha);
            let _ = engine.v2_probe_with_ring(&mut probe, &stamped, None, *f_mask, cond);
        }
        let obs = pending
            .last()
            .map(|(o, _)| {
                let mut stamped = *o;
                stamped.set_alpha(eval_alpha);
                stamped
            })
            .unwrap_or_else(|| V2EntityObs::encode(ks, self.hero_seat, cond, eval_alpha, false));
        let out = engine.v2_probe_with_ring(&mut probe, &obs, None, custom_mask, cond);
        Some(Box::new(out))
    }

    /// Store a follow-up Riichi declaration discard when `riichi.dev` fallback picks `"reach"` on a V2 engine.
    pub fn set_v2_pending_riichi_dahai(&self, dahai: MjaiEvent) {
        *self.v2_pending_riichi_dahai.borrow_mut() = Some(dahai);
        self.pending_hero_reach_echo.set(true);
    }

    /// Clear any pending V2 Riichi declaration discard when an external fallback overrides `"reach"`.
    pub fn clear_v2_pending_riichi_dahai(&self) {
        *self.v2_pending_riichi_dahai.borrow_mut() = None;
        self.pending_hero_reach_echo.set(false);
    }

    #[cfg(test)]
    pub(crate) fn debug_has_v2_pending_riichi_dahai(&self) -> bool {
        self.v2_pending_riichi_dahai.borrow().is_some()
    }

    #[cfg(test)]
    pub(crate) fn debug_v2_ring_steps(&self) -> usize {
        self.v2_ring.borrow().as_ref().map_or(0, |r| r.total_steps)
    }

    #[cfg(test)]
    pub(crate) fn debug_v2_pending_frames(&self) -> Vec<(V2EntityObs, V2LegalMask)> {
        self.v2_pending_frames.borrow().clone()
    }

    fn decide_v2_response(&self, engine: &InferenceEngine) -> Result<MjaiEvent> {
        let Some(ks) = &self.kyoku else {
            self.v2_pending_frames.borrow_mut().clear();
            return Ok(MjaiEvent::None);
        };

        // Step 2 of an atomic V2 `Riichi*` action: reply immediately with the pre-selected `Dahai`
        // without advancing `V2RingHistory` a second time
        if !self.responded_current_prompt.get()
            && ks.phase
                == (DecisionPhase::ReachDiscard {
                    actor: self.hero_seat,
                })
            && let Some(dahai_ev) = self.v2_pending_riichi_dahai.borrow_mut().take()
        {
            self.responded_current_prompt.set(true);
            return Ok(dahai_ev);
        }

        let eval_alpha = engine.config().v2_eval_alpha.clamp(1e-5, 1.0);
        let mut pending = std::mem::take(&mut *self.v2_pending_frames.borrow_mut());
        // Stamp all buffered frames with the active engine's persisted evaluation alpha
        // before any early return so the RingHistory KV cache stays at one consistent temperature.
        for (f_obs, _) in &mut pending {
            f_obs.set_alpha(eval_alpha);
        }
        let actionable = self.is_hero_actionable(ks);

        let mut ring_guard = self.v2_ring.borrow_mut();
        let ring = ring_guard.get_or_insert_with(|| engine.v2_new_ring());

        let cond = janri_core::V2RewardCond::new(self.rank_weights, self.rules.point_bonus_per_10k);
        if !actionable {
            // Advance `V2RingHistory` across all passive / non-actionable frames (`NOOP`).
            for (f_obs, f_mask) in &pending {
                let _ = engine.v2_forward_with_ring(ring, f_obs, None, *f_mask, cond, true);
            }
            return Ok(MjaiEvent::None);
        }

        // Flush any strictly-preceding passive frames before Hero's active decision frame.
        let prior_count = pending.len().saturating_sub(1);
        for (f_obs, f_mask) in pending.iter().take(prior_count) {
            let _ = engine.v2_forward_with_ring(ring, f_obs, None, *f_mask, cond, true);
        }

        let legal = ks.legal_v2_actions(self.hero_seat);
        if legal.is_empty() || legal == V2LegalMask::NOOP_ONLY {
            if let Some((last_obs, last_mask)) = pending.last() {
                let _ = engine.v2_forward_with_ring(ring, last_obs, None, *last_mask, cond, true);
            }
            return Ok(MjaiEvent::None);
        }

        self.responded_current_prompt.set(true);

        let (chosen, base_out) = if let Some(ref scfg) = self.search_cfg {
            let res = PosteriorSearchEngine::search_v2_with_gating(
                engine,
                ring,
                ks,
                self.hero_seat,
                legal,
                false,
                cond,
                eval_alpha,
                self.gating,
                scfg,
            );
            (res.chosen_action, res.base_output)
        } else {
            let root_obs = pending.last().map(|(o, _)| *o).unwrap_or_else(|| {
                V2EntityObs::encode(ks, self.hero_seat, cond, eval_alpha, false)
            });
            let out = engine.v2_forward_with_ring(ring, &root_obs, None, legal, cond, true);
            let act = select_v2_greedy_with_gating(ks, self.hero_seat, legal, &out, self.gating);
            (act, Box::new(out))
        };

        *self.v2_last_output.borrow_mut() = Some(base_out);

        if let Some(V2DecodedAction::Tile { family, .. }) = chosen.decode()
            && matches!(
                family,
                V2TileFamily::RiichiTedashi
                    | V2TileFamily::RiichiTedashiRed
                    | V2TileFamily::RiichiTsumogiri
                    | V2TileFamily::RiichiTsumogiriRed
            )
        {
            let followup_dahai = v2_action_to_mjai_response(ks, self.hero_seat, chosen, false);
            *self.v2_pending_riichi_dahai.borrow_mut() = Some(followup_dahai);
            self.pending_hero_reach_echo.set(true);
            return Ok(MjaiEvent::Reach {
                actor: self.hero_seat,
            });
        }

        Ok(v2_action_to_mjai_response(ks, self.hero_seat, chosen, true))
    }

    fn select_action_on_state(
        &self,
        engine: &InferenceEngine,
        ks: &KyokuState,
        legal: LegalActionMask,
    ) -> (Action, InferenceOutput) {
        if let Some(ref scfg) = self.search_cfg {
            let res = PosteriorSearchEngine::search_or_greedy(
                engine,
                ks,
                self.hero_seat,
                self.rank_weights,
                self.gating,
                scfg,
            );
            (res.chosen_action, res.base_output)
        } else {
            let pub_obs = PublicObs::encode(ks, self.hero_seat);
            let out = engine.forward_single(&pub_obs, None, legal, self.rank_weights, self.gating);
            let act = out.greedy_action(legal);
            (act, out)
        }
    }
}

pub(crate) use janri_nn::select_v2_greedy_with_gating;

/// Process a single newline-delimited `mjai` / `mjsonp` JSON line and serialize the single-line JSON response.
pub fn handle_mjai_json_line(
    session: &mut LiveMjaiSession,
    engine: &InferenceEngine,
    line: &str,
    bot_name: &str,
    room: &str,
) -> Result<Option<String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let raw_val: Value =
        serde_json::from_str(trimmed).with_context(|| format!("invalid mjai JSON: {trimmed}"))?;
    let msg_type = raw_val
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();

    // Support `mjsonp` initial handshake (`{"type":"hello","protocol":"mjsonp",...}`).
    if msg_type == "hello" {
        let resp = if raw_val.get("protocol").and_then(Value::as_str) == Some("mjsonp") {
            json!({
                "type": "join",
                "name": bot_name,
                "room": room,
            })
        } else {
            json!({ "type": "none" })
        };
        return Ok(Some(serde_json::to_string(&resp)?));
    }

    if msg_type == "error" {
        eprintln!("[janri-bot] server notification: {trimmed}");
        return Ok(Some(r#"{"type":"none"}"#.to_string()));
    }

    if !is_known_mjai_event_type(msg_type) {
        eprintln!("[janri-bot] ignoring unknown extension event type '{msg_type}'");
        return Ok(Some(r#"{"type":"none"}"#.to_string()));
    }

    let ev: MjaiEvent = serde_json::from_value(raw_val)
        .with_context(|| format!("unsupported mjai event payload: {trimmed}"))?;
    session.ingest_event(&ev)?;
    let resp_ev = session.decide_response(engine)?;
    Ok(Some(serde_json::to_string(&resp_ev)?))
}

/// True iff `kind` is one of the standard `mjai` game event types (including 3-player Sanma `"kita"` / `"nuki"`).
pub fn is_known_mjai_event_type(kind: &str) -> bool {
    matches!(
        kind,
        "start_game"
            | "start_kyoku"
            | "tsumo"
            | "dahai"
            | "reach"
            | "reach_accepted"
            | "pon"
            | "chi"
            | "daiminkan"
            | "ankan"
            | "kakan"
            | "kita"
            | "nuki"
            | "dora"
            | "hora"
            | "ryukyoku"
            | "end_kyoku"
            | "end_game"
            | "none"
    )
}

/// Drive a bidirectional line-delimited `mjai` stream (`stdin/stdout` or `TcpStream`) until EOF or `end_game`.
pub fn serve_mjai_stream<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    session: &mut LiveMjaiSession,
    engine: &InferenceEngine,
    bot_name: &str,
    room: &str,
) -> Result<usize> {
    const MAX_MJAI_LINE_BYTES: usize = 1024 * 1024;
    let mut lines_processed = 0usize;
    let mut line = String::with_capacity(4096);
    loop {
        line.clear();
        let n = (&mut reader)
            .take((MAX_MJAI_LINE_BYTES + 1) as u64)
            .read_line(&mut line)
            .context("failed reading from mjai input stream")?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_MJAI_LINE_BYTES && !line.ends_with('\n') {
            bail!("incoming mjai JSONL line exceeded 1 MiB safety limit");
        }
        if let Some(resp_json) = handle_mjai_json_line(session, engine, &line, bot_name, room)? {
            writeln!(writer, "{resp_json}").context("failed writing to mjai output stream")?;
            writer
                .flush()
                .context("failed flushing mjai output stream")?;
            lines_processed += 1;
        }
    }
    Ok(lines_processed)
}

/// Runtime options for `janri bot`.
#[derive(Clone, Debug)]
pub struct BotRunOptions {
    pub initial_seat: u8,
    pub rules: RulesetConfig,
    pub gating: InferenceGatingConfig,
    pub search_cfg: Option<SearchConfig>,
    pub bot_name: String,
    pub room: String,
    pub transport: BotTransport,
}

/// Transport mode for `janri bot`.
#[derive(Clone, Debug)]
pub enum BotTransport {
    Stdio,
    TcpConnect(String),
    TcpListen(String),
}

/// Execute `janri bot` over `--stdio`, `--tcp <HOST:PORT>`, or `--tcp-listen <HOST:PORT>`.
pub fn run_bot(engine: Arc<InferenceEngine>, opts: BotRunOptions) -> Result<()> {
    match opts.transport {
        BotTransport::Stdio => {
            let stdin = std::io::stdin();
            let stdout = std::io::stdout();
            let reader = BufReader::new(stdin.lock());
            let writer = BufWriter::new(stdout.lock());
            let mut session = LiveMjaiSession::new(
                opts.initial_seat,
                opts.rules,
                opts.rules.rank_weights,
                opts.gating,
                opts.search_cfg,
            );
            serve_mjai_stream(
                reader,
                writer,
                &mut session,
                &engine,
                &opts.bot_name,
                &opts.room,
            )?;
            Ok(())
        }
        BotTransport::TcpConnect(ref addr) => {
            eprintln!("[janri-bot] connecting to mjai TCP server at {addr}...");
            let stream = TcpStream::connect(addr)
                .with_context(|| format!("failed to connect to mjai TCP host {addr}"))?;
            let _ = stream.set_nodelay(true);
            let reader = BufReader::new(
                stream
                    .try_clone()
                    .context("failed to clone mjai TcpStream")?,
            );
            let writer = BufWriter::new(stream);
            let mut session = LiveMjaiSession::new(
                opts.initial_seat,
                opts.rules,
                opts.rules.rank_weights,
                opts.gating,
                opts.search_cfg,
            );
            serve_mjai_stream(
                reader,
                writer,
                &mut session,
                &engine,
                &opts.bot_name,
                &opts.room,
            )?;
            Ok(())
        }
        BotTransport::TcpListen(ref bind_addr) => {
            let listener = TcpListener::bind(bind_addr)
                .with_context(|| format!("failed to bind mjai TCP listener on {bind_addr}"))?;
            eprintln!("[janri-bot] listening for mjai TCP connections on {bind_addr}...");
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let peer = stream.peer_addr().ok();
                        let _ = stream.set_nodelay(true);
                        let eng = Arc::clone(&engine);
                        let conn_opts = opts.clone();
                        let _ = thread::Builder::new()
                            .name("janri-tcp-bot".to_string())
                            .stack_size(16 * 1024 * 1024)
                            .spawn(move || {
                                eprintln!("[janri-bot] accepted mjai session from {peer:?}");
                                let Ok(read_half) = stream.try_clone() else {
                                    return;
                                };
                                let reader = BufReader::new(read_half);
                                let writer = BufWriter::new(stream);
                                let mut session = LiveMjaiSession::new(
                                    conn_opts.initial_seat,
                                    conn_opts.rules,
                                    conn_opts.rules.rank_weights,
                                    conn_opts.gating,
                                    conn_opts.search_cfg,
                                );
                                if let Err(err) = serve_mjai_stream(
                                    reader,
                                    writer,
                                    &mut session,
                                    &eng,
                                    &conn_opts.bot_name,
                                    &conn_opts.room,
                                ) {
                                    eprintln!(
                                        "[janri-bot] session {peer:?} ended with error: {err:#}"
                                    );
                                } else {
                                    eprintln!("[janri-bot] session {peer:?} completed cleanly");
                                }
                            });
                    }
                    Err(err) => {
                        eprintln!("[janri-bot] TCP accept error: {err}");
                    }
                }
            }
            Ok(())
        }
    }
}
