//! Stateful `RingHistory` `Janri v2` (`684`-action FTT) self-play rollout engine,
//! `< 2 KB/game` compact wire replay packet (`CompactV2SelfPlayGame`, zero observation tensors
//! transmitted over network), and multi-core Rayon CPU deterministic trajectory reconstructor.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use crate::league::OpponentLeague;
use crate::runner::{RulesetMixConfig, SelfPlayStats, sample_policy_action};
use anyhow::{Result, bail};
use janri_core::{
    Action, DecisionPhase, GameState, LegalActionMask, NUM_V2_ACTIONS, RankWeights, V2Action,
    V2LegalMask, V2RewardCond, V2TableStepper,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput, compute_v2_masked_log_softmax,
};
use janri_obs::{PublicObs, V2EntityObs};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::Arc;

pub(super) const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
pub(super) const MAX_TICKS_PER_V2_GAME: usize = 50_000;
/// Default concurrent V2 tables per GPU worker (`128`, fitting `24 GB` GPUs within `~15 GiB` BF16 VRAM).
pub const DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES: usize = 128;
/// Hard upper clamp on concurrent V2 self-play tables per GPU shard (`256`, for `32 GB+` GPUs such as `RTX 5090`).
pub const MAX_CONCURRENT_V2_SELF_PLAY_TABLES: usize = 256;

const fn default_max_concurrent_v2_tables() -> usize {
    DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES
}

/// Configuration for `Janri v2` stateful `RingHistory` self-play rollouts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct V2SelfPlayConfig {
    pub num_games: usize,
    /// Minimum observation QRE temperature `\alpha` (`0.003` default = fixed `alpha_obs`).
    pub alpha_min: f32,
    /// Maximum observation QRE temperature `\alpha` (`0.003` default = fixed `alpha_obs`).
    pub alpha_max: f32,
    /// Optional fixed `\alpha` override (`None` = log-uniform `[alpha_min, alpha_max]`; `Some(0.003)` in eval).
    pub fixed_alpha: Option<f32>,
    /// Sampling temperature on `policy_logits` (`1.0` default for standard QRE softmax policy sampling).
    pub temperature: f32,
    pub ruleset_mix: RulesetMixConfig,
    pub base_seed: u64,
    /// Maximum concurrent self-play tables on a single GPU worker (`128` default).
    #[serde(default = "default_max_concurrent_v2_tables")]
    pub max_concurrent_tables: usize,
}

impl Default for V2SelfPlayConfig {
    fn default() -> Self {
        Self {
            num_games: 128,
            alpha_min: 0.003,
            alpha_max: 0.003,
            fixed_alpha: None,
            temperature: 1.0,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            base_seed: 20261218,
            max_concurrent_tables: DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES,
        }
    }
}

impl V2SelfPlayConfig {
    /// Sample a single shared table QRE temperature `\alpha` log-uniformly in `[alpha_min, alpha_max]`
    /// **once at Hanchan start** (geometric center `0.0030` = `0.120 pt_7d / nat`).
    #[inline]
    pub fn sample_table_alpha(&self, rng: &mut impl Rng) -> f32 {
        if let Some(fixed) = self.fixed_alpha {
            return fixed.clamp(1e-5, 1.0);
        }
        let lo = self.alpha_min.clamp(1e-5, 1.0).ln();
        let hi = self.alpha_max.clamp(self.alpha_min.max(1e-5), 1.0).ln();
        if (hi - lo).abs() <= 1e-9 {
            lo.exp()
        } else {
            rng.random_range(lo..=hi).exp()
        }
    }

    #[inline]
    pub fn sample_seat_alphas(&self, rng: &mut impl Rng) -> [f32; 4] {
        [self.sample_table_alpha(rng); 4]
    }
}

mod replay;

pub use replay::{
    CompactV2SelfPlayGame, MaterializedV2TableKyoku, V2_CRITIC_REPLAY_MAGIC,
    V2CompactHanchanReplay, V2CompactTableKyoku, V2FrameRecord, V2KyokuRecord,
    V2TableTickRecord, V2TickSeatFrameRef, apply_stepper_tick_actions,
    classify_v2_kyoku_ending, extract_v2_aux_targets, permute_aux_tile3_s3,
    permute_oracle_obs_s3, permute_v2_entity_obs_s3, read_v2_critic_replay_stream,
    rotate_abs_g20_to_rel, rotate_rel_g20_to_abs, write_v2_critic_replay_stream,
};
pub(crate) use replay::{
    DeterministicV2TableSetup, replay_compact_v2_self_play_game_hanchan,
    setup_v2_table_deterministic,
};

/// Sample a legal `684`-dim [`V2Action`] and its behavior log-probability `\ln \pi(a | I_t)`.
pub fn sample_v2_policy_action(
    out: &V2InferenceOutput,
    legal_mask: V2LegalMask,
    temperature: f32,
    rng: &mut impl Rng,
) -> (V2Action, f32) {
    if legal_mask.is_forced() {
        let act = legal_mask
            .first_action()
            .expect("forced V2LegalMask has 1 bit set");
        return (act, 0.0);
    }
    if temperature <= 1e-4 {
        let act = out.greedy_action(legal_mask);
        return (act, out.masked_log_probs[act.index()]);
    }

    let (log_probs, probs) = if (temperature - 1.0).abs() <= 1e-6 {
        (out.masked_log_probs, out.probs)
    } else {
        let inv_t = 1.0 / temperature;
        let mut scaled = [0.0f32; NUM_V2_ACTIONS];
        for (dst, &src) in scaled.iter_mut().zip(out.policy_logits.iter()) {
            *dst = src * inv_t;
        }
        compute_v2_masked_log_softmax(&scaled, legal_mask)
    };

    let u: f32 = rng.random::<f32>();
    let mut cum = 0.0f32;
    let mut last_pos = legal_mask.first_action().unwrap_or(V2Action::NOOP);
    let mut chosen = last_pos;
    let mut matched = false;
    for act in legal_mask.iter() {
        let p = probs[act.index()];
        if p > 0.0 {
            last_pos = act;
            cum += p;
            if u < cum {
                chosen = act;
                matched = true;
                break;
            }
        }
    }
    if !matched {
        chosen = last_pos;
    }
    (chosen, log_probs[chosen.index()])
}

struct V2EngineSlotAllocator {
    weak_eng: std::sync::Weak<InferenceEngine>,
    free_list: Vec<u32>,
    next_id: u32,
    active_count: usize,
}

/// Lazy per-`InferenceEngine` `RingHistory` slot pool allocator:
/// assigns GPU/CPU ring slots ONLY to seats actually controlled by a given V2 `InferenceEngine`,
/// keeping total KV-cache VRAM bounded by active seats (`<= 4 * num_active_tables`) even when
/// multiple PFSP league opponents are resident, and immediately freeing GPU `RingPool` buffers
/// via `v2_pool_clear()` as soon as an unpinned engine drains to `active_count == 0`.
pub(crate) struct V2MultiEngineRingPool {
    allocators: HashMap<usize, V2EngineSlotAllocator>,
    pinned_ptrs: std::collections::HashSet<usize>,
    has_explicit_pin_set: bool,
}

impl V2MultiEngineRingPool {
    pub(crate) fn new() -> Self {
        Self {
            allocators: HashMap::new(),
            pinned_ptrs: std::collections::HashSet::new(),
            has_explicit_pin_set: false,
        }
    }

    /// Update the set of currently active `InferenceEngine` pointers (`Arc::as_ptr(eng) as usize`)
    /// and immediately clear the GPU/CPU `RingPool` of any unpinned engine with `active_count == 0`.
    pub(crate) fn set_active_engines(&mut self, active_ptrs: &[usize]) {
        self.has_explicit_pin_set = true;
        self.pinned_ptrs.clear();
        self.pinned_ptrs.extend(active_ptrs.iter().copied());
        self.allocators.retain(|key, entry| {
            let Some(eng) = entry.weak_eng.upgrade() else {
                return false;
            };
            if entry.active_count == 0 && !self.pinned_ptrs.contains(key) {
                eng.v2_pool_clear();
                return false;
            }
            true
        });
    }

    /// Pre-size the GPU/CPU `RingPool` of `eng` in a single allocation before acquiring a wave
    /// of `add_slots` seats, avoiding repeated 32-slot staircase reallocations.
    pub(crate) fn reserve_additional_slots(&self, eng: &Arc<InferenceEngine>, add_slots: usize) {
        if eng.generation() != ModelGeneration::V2 || add_slots == 0 {
            return;
        }
        let key = Arc::as_ptr(eng) as usize;
        let needed = match self.allocators.get(&key) {
            Some(entry) if entry.weak_eng.upgrade().is_some() => {
                (entry.next_id as usize).max(entry.active_count + add_slots)
            }
            _ => add_slots,
        };
        let cap = needed.div_ceil(32).saturating_mul(32).max(16);
        eng.v2_pool_init(cap);
    }

    /// Acquire and reset a `u32` ring slot on `eng` (returns `None` if `eng` is `ModelGeneration::V1`).
    pub(crate) fn acquire_slot(&mut self, eng: &Arc<InferenceEngine>) -> Option<u32> {
        if eng.generation() != ModelGeneration::V2 {
            return None;
        }
        let key = Arc::as_ptr(eng) as usize;
        let entry = self
            .allocators
            .entry(key)
            .or_insert_with(|| V2EngineSlotAllocator {
                weak_eng: Arc::downgrade(eng),
                free_list: Vec::new(),
                next_id: 0,
                active_count: 0,
            });
        if entry.weak_eng.upgrade().is_none() {
            entry.weak_eng = Arc::downgrade(eng);
            entry.free_list.clear();
            entry.next_id = 0;
            entry.active_count = 0;
        }
        let slot = if let Some(s) = entry.free_list.pop() {
            s
        } else {
            let s = entry.next_id;
            entry.next_id += 1;
            let cap = (entry.next_id as usize)
                .div_ceil(32)
                .saturating_mul(32)
                .max(16);
            eng.v2_pool_init(cap);
            s
        };
        entry.active_count += 1;
        eng.v2_pool_reset_slots(&[slot]);
        Some(slot)
    }

    pub(crate) fn release_slot(&mut self, eng: &Arc<InferenceEngine>, slot_opt: Option<u32>) {
        if let Some(slot) = slot_opt {
            let key = Arc::as_ptr(eng) as usize;
            let mut should_evict = false;
            if let Some(entry) = self.allocators.get_mut(&key) {
                entry.free_list.push(slot);
                entry.active_count = entry.active_count.saturating_sub(1);
                if entry.active_count == 0
                    && ((self.has_explicit_pin_set && !self.pinned_ptrs.contains(&key))
                        || entry.weak_eng.strong_count() <= 1)
                {
                    should_evict = true;
                }
            }
            if should_evict {
                self.allocators.remove(&key);
                eng.v2_pool_clear();
            }
        }
    }
    pub(crate) fn clear_all(&mut self) {
        self.pinned_ptrs.clear();
        self.has_explicit_pin_set = false;
        for (_, entry) in self.allocators.drain() {
            if let Some(eng) = entry.weak_eng.upgrade() {
                eng.v2_pool_clear();
            }
        }
    }
}

impl Drop for V2MultiEngineRingPool {
    fn drop(&mut self) {
        for (_, entry) in self.allocators.drain() {
            if let Some(eng) = entry.weak_eng.upgrade() {
                eng.v2_pool_clear();
            }
        }
    }
}

pub(crate) struct ActiveV2RolloutSlot {
    pub(crate) job_id: u64,
    pub(crate) epoch_rev: u64,
    pub(crate) generation_id: u64,
    pub(crate) lease_id: u64,
    pub(crate) game_idx: u32,
    pub(crate) cfg: V2SelfPlayConfig,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) wall_seed: u64,
    pub(crate) rank_weights: RankWeights,
    pub(crate) cond: V2RewardCond,
    pub(crate) is_learner: [bool; 4],
    pub(crate) seat_engines: [Arc<InferenceEngine>; 4],
    pub(crate) is_v2_seat: [bool; 4],
    pub(crate) ring_slots: [Option<u32>; 4],
    pub(crate) game: GameState,
    pub(crate) stepper: V2TableStepper,
    pub(crate) table_alpha: f32,
    pub(crate) non_forced_actions: Vec<u16>,
    pub(crate) beh_log_probs: Vec<f32>,
    pub(crate) safety_ticks: usize,
}

impl ActiveV2RolloutSlot {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_setup(
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        lease_id: u64,
        game_idx: u32,
        cfg: &V2SelfPlayConfig,
        setup: DeterministicV2TableSetup,
        learner_eng: &Arc<InferenceEngine>,
        opp_lookup: impl Fn(usize) -> Option<Arc<InferenceEngine>>,
        ring_pool: &mut V2MultiEngineRingPool,
    ) -> Self {
        let p_cnt = setup.game.rules.active_players();
        let seat_engines: [Arc<InferenceEngine>; 4] = std::array::from_fn(|s| {
            if s >= p_cnt || setup.is_learner[s] {
                Arc::clone(learner_eng)
            } else {
                setup.opp_indices[s]
                    .and_then(&opp_lookup)
                    .unwrap_or_else(|| Arc::clone(learner_eng))
            }
        });
        let is_v2_seat: [bool; 4] = std::array::from_fn(|s| {
            s < p_cnt && seat_engines[s].generation() == ModelGeneration::V2
        });
        let ring_slots: [Option<u32>; 4] = std::array::from_fn(|s| {
            if s < p_cnt {
                ring_pool.acquire_slot(&seat_engines[s])
            } else {
                None
            }
        });
        let stepper = V2TableStepper::new(&setup.game.kyoku, is_v2_seat);

        Self {
            job_id,
            epoch_rev,
            generation_id,
            lease_id,
            game_idx,
            cfg: *cfg,
            rng: setup.rng,
            wall_seed: setup.wall_seed,
            rank_weights: setup.rank_weights,
            cond: setup.cond,
            is_learner: setup.is_learner,
            seat_engines,
            is_v2_seat,
            ring_slots,
            game: setup.game,
            stepper,
            table_alpha: setup.table_alpha,
            non_forced_actions: Vec::with_capacity(280),
            beh_log_probs: Vec::with_capacity(280),
            safety_ticks: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        lease_id: u64,
        game_idx: u32,
        cfg: &V2SelfPlayConfig,
        learner_eng: &Arc<InferenceEngine>,
        opp_lookup: impl Fn(usize) -> Option<Arc<InferenceEngine>>,
        sample_opps: impl FnOnce(&mut ChaCha8Rng) -> ([Option<usize>; 4], [bool; 4]),
        ring_pool: &mut V2MultiEngineRingPool,
    ) -> Self {
        let setup = setup_v2_table_deterministic(game_idx as usize, cfg, sample_opps);
        Self::from_setup(
            job_id,
            epoch_rev,
            generation_id,
            lease_id,
            game_idx,
            cfg,
            setup,
            learner_eng,
            opp_lookup,
            ring_pool,
        )
    }

    /// Settle any finished kyoku(s), resetting all V2 seats' `RingHistory` slots at kyoku boundaries.
    /// Does NOT touch `self.rng` (keeping `table_alpha` fixed across the Hanchan and RNG stream strictly synchronized).
    pub(crate) fn settle_kyoku_boundaries(&mut self) -> bool {
        while !self.game.is_game_over
            && self.game.kyoku.phase == DecisionPhase::Finished
            && self.stepper.pending_v2_frames_mask() == 0
            && self.stepper.pending_v1_actions_mask() == 0
        {
            self.game.advance_after_kyoku();
            if !self.game.is_game_over {
                for s in 0..4 {
                    if let Some(rslot) = self.ring_slots[s] {
                        self.seat_engines[s].v2_pool_reset_slots(&[rslot]);
                    }
                }
                self.stepper = V2TableStepper::new(&self.game.kyoku, self.is_v2_seat);
            }
        }
        !self.game.is_game_over
    }

    pub(crate) fn release_rings_and_into_compact(
        self,
        ring_pool: &mut V2MultiEngineRingPool,
    ) -> CompactV2SelfPlayGame {
        for s in 0..4 {
            ring_pool.release_slot(&self.seat_engines[s], self.ring_slots[s]);
        }
        let mut learner_mask = 0u8;
        for s in 0..4 {
            if self.is_learner[s] {
                learner_mask |= 1u8 << s;
            }
        }
        CompactV2SelfPlayGame {
            job_id: self.job_id,
            epoch_rev: self.epoch_rev,
            generation_id: self.generation_id,
            lease_id: self.lease_id,
            game_idx: self.game_idx,
            wall_seed: self.wall_seed,
            rank_weights: self.rank_weights.0,
            point_bonus_per_10k: self.cond.point_bonus_per_10k,
            learner_mask,
            table_alpha: self.table_alpha,
            non_forced_actions: self.non_forced_actions,
            beh_log_probs: self.beh_log_probs,
        }
    }
}

/// Execute one lockstep neural tick across all occupied `ActiveV2RolloutSlot`s in `slots`,
/// coalescing all pending `T = 1` V2 `RingHistory` frames per `InferenceEngine` (plus any V1
/// league opponent decisions) into single batched GPU calls!
#[allow(clippy::needless_range_loop)]
pub(crate) fn step_active_v2_rollout_slots(
    slots: &mut [Option<ActiveV2RolloutSlot>],
) -> Result<Vec<ActiveV2RolloutSlot>> {
    struct PendingV2FrameReq {
        table_idx: usize,
        seat: u8,
        ring_slot: u32,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
        obs: V2EntityObs,
    }
    struct PendingV1ActReq {
        table_idx: usize,
        seat: u8,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        pub_obs: PublicObs,
    }

    let mut finished = Vec::new();
    for slot_opt in slots.iter_mut() {
        if let Some(sl) = slot_opt.as_mut() {
            if !sl.settle_kyoku_boundaries() {
                finished.push(slot_opt.take().unwrap());
                continue;
            }
            sl.safety_ticks += 1;
            if sl.safety_ticks > MAX_TICKS_PER_V2_GAME {
                bail!(
                    "V2 self-play game_idx={} exceeded {MAX_TICKS_PER_V2_GAME} ticks",
                    sl.game_idx
                );
            }
        }
    }

    // Encode all pending V2 frames and V1 observations in parallel across Rayon threads!
    let encoded_per_table: Vec<(
        usize,
        Vec<(usize, Arc<InferenceEngine>, PendingV2FrameReq)>,
        Vec<(usize, Arc<InferenceEngine>, PendingV1ActReq)>,
    )> = slots
        .par_iter()
        .enumerate()
        .filter_map(|(t_idx, slot_opt)| {
            let sl = slot_opt.as_ref()?;
            let mut v2_list = Vec::with_capacity(4);
            let mut v1_list = Vec::with_capacity(2);
            let awaiting_dmk = sl.stepper.is_awaiting_daiminkan_noop();

            for seat in 0..4u8 {
                let s = seat as usize;
                if sl.stepper.has_pending_v2_frame(seat) {
                    let mask = sl.stepper.pending_v2_legal_mask(&sl.game.kyoku, seat);
                    let alpha = if sl.is_learner[s] {
                        sl.table_alpha
                    } else {
                        V2_DEFAULT_EVAL_ALPHA
                    };
                    let obs = V2EntityObs::encode(
                        &sl.game.kyoku,
                        seat,
                        sl.cond,
                        alpha,
                        awaiting_dmk,
                    );
                    let eng = Arc::clone(&sl.seat_engines[s]);
                    let ptr_key = Arc::as_ptr(&eng) as usize;
                    v2_list.push((
                        ptr_key,
                        eng,
                        PendingV2FrameReq {
                            table_idx: t_idx,
                            seat,
                            ring_slot: sl.ring_slots[s].expect("V2 seat owns ring slot"),
                            legal_mask: mask,
                            cond: sl.cond,
                            obs,
                        },
                    ));
                } else if sl.stepper.has_pending_v1_action(seat) {
                    let mask = sl.game.kyoku.legal_actions(seat);
                    let pub_obs = PublicObs::encode(&sl.game.kyoku, seat);
                    let eng = Arc::clone(&sl.seat_engines[s]);
                    let ptr_key = Arc::as_ptr(&eng) as usize;
                    v1_list.push((
                        ptr_key,
                        eng,
                        PendingV1ActReq {
                            table_idx: t_idx,
                            seat,
                            legal_mask: mask,
                            rank_weights: sl.rank_weights,
                            pub_obs,
                        },
                    ));
                }
            }
            Some((t_idx, v2_list, v1_list))
        })
        .collect();

    if encoded_per_table.is_empty() {
        return Ok(finished);
    }

    let mut v2_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<PendingV2FrameReq>)> =
        HashMap::new();
    let mut v1_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<PendingV1ActReq>)> =
        HashMap::new();

    for (_, v2s, v1s) in encoded_per_table {
        for (k, eng, req) in v2s {
            v2_groups
                .entry(k)
                .or_insert_with(|| (eng, Vec::new()))
                .1
                .push(req);
        }
        for (k, eng, req) in v1s {
            v1_groups
                .entry(k)
                .or_insert_with(|| (eng, Vec::new()))
                .1
                .push(req);
        }
    }

    let n_tables = slots.len();
    let mut resolved_v2: Vec<[Option<(V2LegalMask, V2InferenceOutput)>; 4]> =
        (0..n_tables).map(|_| [None, None, None, None]).collect();
    let mut resolved_v1: Vec<[Option<(LegalActionMask, InferenceOutput)>; 4]> =
        (0..n_tables).map(|_| [None, None, None, None]).collect();

    for (_, (eng, reqs)) in v2_groups {
        let b = reqs.len();
        let mut rslots = Vec::with_capacity(b);
        let mut frames = Vec::with_capacity(b);
        let mut masks = Vec::with_capacity(b);
        let mut conds = Vec::with_capacity(b);
        for r in &reqs {
            rslots.push(r.ring_slot);
            frames.push(r.obs);
            masks.push(r.legal_mask);
            conds.push(r.cond);
        }
        let outs = eng.v2_pool_forward_policy_only_batch(&rslots, true, &frames, &masks, &conds);
        for (r, out) in reqs.into_iter().zip(outs) {
            resolved_v2[r.table_idx][r.seat as usize] = Some((r.legal_mask, out));
        }
    }

    let gating = InferenceGatingConfig::default();
    for (_, (eng, reqs)) in v1_groups {
        let b = reqs.len();
        let mut pubs = Vec::with_capacity(b);
        let mut masks = Vec::with_capacity(b);
        let mut rws = Vec::with_capacity(b);
        for r in &reqs {
            pubs.push(r.pub_obs.clone());
            masks.push(r.legal_mask);
            rws.push(r.rank_weights);
        }
        let outs = eng.forward_batch(&pubs, None, &masks, &rws, gating);
        for (r, out) in reqs.into_iter().zip(outs) {
            resolved_v1[r.table_idx][r.seat as usize] = Some((r.legal_mask, out));
        }
    }

    // Sample actions deterministically in ascending seat order `0..4` per table and advance `V2TableStepper`!
    slots
        .par_iter_mut()
        .zip(resolved_v2.into_par_iter().zip(resolved_v1.into_par_iter()))
        .try_for_each(|(slot_opt, (rv2, rv1))| -> Result<()> {
            let Some(sl) = slot_opt.as_mut() else {
                return Ok(());
            };
            let mut chosen_v2: [Option<V2Action>; 4] = [None; 4];
            let mut chosen_v1: [Option<Action>; 4] = [None; 4];

            for seat in 0..4usize {
                if let Some((mask, ref out)) = rv2[seat] {
                    let (act, lp) =
                        sample_v2_policy_action(out, mask, sl.cfg.temperature, &mut sl.rng);
                    if !mask.is_forced() {
                        sl.non_forced_actions.push(act.0);
                        sl.beh_log_probs.push(lp);
                    }
                    chosen_v2[seat] = Some(act);
                } else if let Some((mask, ref out)) = rv1[seat] {
                    let (act, _) = sample_policy_action(out, mask, sl.cfg.temperature, &mut sl.rng);
                    if !mask.is_forced() {
                        sl.non_forced_actions.push(act.0 as u16);
                    }
                    chosen_v1[seat] = Some(act);
                }
            }

            apply_stepper_tick_actions(&mut sl.stepper, &mut sl.game.kyoku, &chosen_v2, &chosen_v1)
        })?;

    Ok(finished)
}

/// Deterministically validate a `< 2 KB` [`CompactV2SelfPlayGame`] on CPU and build an
/// [`Arc<V2CompactHanchanReplay>`] retaining **every occurred table kyoku `m in 0..M`**
/// (including `0`-frame idle seats on Turn-1 Tenhou / Kyuushu / Turn-1 Ron) with zero eager
/// observation tensor allocation!
#[allow(clippy::needless_range_loop)]

pub fn aggregate_v2_compact_hanchans_stats(
    hanchans: &[Arc<V2CompactHanchanReplay>],
) -> SelfPlayStats {
    let games_completed = hanchans.len();
    let mut kyokus_completed = 0usize;
    let mut total_steps = 0usize;
    let mut active_steps = 0usize;
    let mut learner_rank_counts = [0usize; 4];
    let mut util_sum = 0.0f64;
    let mut ep_count = 0usize;

    for hc in hanchans {
        let p_cnt = hc.rules.active_players();
        kyokus_completed += hc.kyokus.len();
        for s in 0..p_cnt {
            if !hc.is_learner[s] || !hc.is_v2_seat[s] {
                continue;
            }
            for tk in hc.kyokus.iter() {
                total_steps += tk.seat_frame_counts[s] as usize;
                active_steps += tk.seat_active_counts[s] as usize;
            }
            learner_rank_counts[(hc.final_ranks[s] as usize).min(3)] += 1;
            util_sum += hc.final_utilities[s] as f64;
            ep_count += 1;
        }
    }

    let forced_steps = total_steps.saturating_sub(active_steps);
    let mean_learner_utility = if ep_count == 0 {
        0.0
    } else {
        (util_sum / (ep_count as f64)) as f32
    };

    SelfPlayStats {
        games_completed,
        kyokus_completed,
        total_steps,
        active_steps,
        micro_followup_steps: 0,
        forced_steps,
        mean_learner_utility,
        learner_rank_counts,
    }
}

/// One local device shard (`GPU g` or CPU test shard) owning its dedicated `learner_eng`
/// and per-entry `OpponentLeague` snapshot replicas resident on the same device.
#[derive(Clone)]
pub struct V2RolloutDeviceShard {
    pub learner_eng: Arc<InferenceEngine>,
    /// Aligned with `league.entries()`: `Some(eng)` for active entries replicated on this device.
    pub opp_engines: Vec<Option<Arc<InferenceEngine>>>,
}

fn run_single_v2_shard_loop(
    shard: &V2RolloutDeviceShard,
    cfg: &V2SelfPlayConfig,
    league_spec: Option<&crate::league::LeagueSamplingSpec>,
    max_slots: usize,
    claim_next_game: impl Fn() -> Option<u32>,
) -> Result<Vec<CompactV2SelfPlayGame>> {
    let num_players = cfg.ruleset_mix.num_players();
    let default_learners = if num_players == 3 {
        [true, true, true, false]
    } else {
        [true; 4]
    };
    let mut ring_pool = V2MultiEngineRingPool::new();
    let mut slots: Vec<Option<ActiveV2RolloutSlot>> = (0..max_slots).map(|_| None).collect();
    let mut active_count = 0usize;
    let mut exhausted = false;
    let mut compact_games: Vec<CompactV2SelfPlayGame> = Vec::new();

    let res = (|| -> Result<Vec<CompactV2SelfPlayGame>> {
        loop {
            let mut pending_spawns: Vec<(usize, u32, DeterministicV2TableSetup)> = Vec::new();
            if !exhausted {
                for (slot_idx, s_opt) in slots.iter().enumerate() {
                    if s_opt.is_none() {
                        let Some(g_idx) = claim_next_game() else {
                            exhausted = true;
                            break;
                        };
                        let setup = setup_v2_table_deterministic(g_idx as usize, cfg, |rng| {
                            match league_spec {
                                Some(spec) => {
                                    spec.sample_table_opponents_for_players(num_players, rng)
                                }
                                None => ([None; 4], default_learners),
                            }
                        });
                        pending_spawns.push((slot_idx, g_idx, setup));
                    }
                }
            }
            if !pending_spawns.is_empty() {
                let mut add_counts: HashMap<usize, (Arc<InferenceEngine>, usize)> = HashMap::new();
                for (_, _, setup) in &pending_spawns {
                    let p_cnt = setup.game.rules.active_players();
                    for s in 0..p_cnt {
                        let eng = if setup.is_learner[s] {
                            Arc::clone(&shard.learner_eng)
                        } else {
                            setup.opp_indices[s]
                                .and_then(|idx| {
                                    shard.opp_engines.get(idx).and_then(|o| o.as_ref()).cloned()
                                })
                                .unwrap_or_else(|| Arc::clone(&shard.learner_eng))
                        };
                        if eng.generation() == ModelGeneration::V2 {
                            let key = Arc::as_ptr(&eng) as usize;
                            add_counts.entry(key).or_insert((eng, 0)).1 += 1;
                        }
                    }
                }
                let mut sorted_keys: Vec<usize> = add_counts.keys().copied().collect();
                sorted_keys.sort_unstable();
                for key in sorted_keys {
                    let (eng, add_n) = &add_counts[&key];
                    ring_pool.reserve_additional_slots(eng, *add_n);
                }
                for (slot_idx, g_idx, setup) in pending_spawns {
                    slots[slot_idx] = Some(ActiveV2RolloutSlot::from_setup(
                        0,
                        0,
                        0,
                        0,
                        g_idx,
                        cfg,
                        setup,
                        &shard.learner_eng,
                        |idx| shard.opp_engines.get(idx).and_then(|o| o.as_ref()).cloned(),
                        &mut ring_pool,
                    ));
                    active_count += 1;
                }
            }
            if active_count == 0 {
                break;
            }
            let done = step_active_v2_rollout_slots(&mut slots)?;
            for d in done {
                active_count -= 1;
                compact_games.push(d.release_rings_and_into_compact(&mut ring_pool));
            }
        }
        Ok(compact_games)
    })();

    // Always release all RingHistory KV slots on this shard before returning.
    for sl in slots.into_iter().flatten() {
        let _ = sl.release_rings_and_into_compact(&mut ring_pool);
    }
    ring_pool.clear_all();
    shard.learner_eng.v2_pool_clear();
    for eng in shard.opp_engines.iter().flatten() {
        eng.v2_pool_clear();
    }
    res
}

/// Run `cfg.num_games` `Janri v2` self-play games sharded across one or more isolated
/// [`V2RolloutDeviceShard`] instances (each owning its dedicated `learner_eng` and replicated
/// opponent snapshots), sorting completed games by `game_idx` for exact `0.0`-diff determinism.
pub fn run_v2_self_play_compact_hanchans_sharded(
    shards: &[V2RolloutDeviceShard],
    mut league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    if shards.is_empty() {
        bail!("run_v2_self_play_compact_hanchans_sharded requires >= 1 device shard");
    }
    let total_games = cfg.num_games;
    if total_games == 0 {
        let empty: Vec<Arc<V2CompactHanchanReplay>> = Vec::new();
        let stats = aggregate_v2_compact_hanchans_stats(&empty);
        return Ok((empty, stats));
    }

    let league_spec = league
        .as_ref()
        .map(|lg| lg.build_sampling_spec(|_| String::new()));
    let opp_is_v2: Vec<bool> = league
        .as_ref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| e.client.engine().generation() == ModelGeneration::V2)
                .collect()
        })
        .unwrap_or_default();

    let num_players = cfg.ruleset_mix.num_players();
    let per_shard_cap = cfg
        .max_concurrent_tables
        .clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
    let max_slots = total_games
        .div_ceil(shards.len())
        .max(1)
        .min(per_shard_cap);

    let mut compact_games = if shards.len() == 1 {
        let local_idx = std::cell::Cell::new(0usize);
        run_single_v2_shard_loop(&shards[0], cfg, league_spec.as_ref(), max_slots, || {
            let idx = local_idx.get();
            if idx < total_games {
                local_idx.set(idx + 1);
                Some(idx as u32)
            } else {
                None
            }
        })?
    } else {
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let shard_results: Vec<Result<Vec<CompactV2SelfPlayGame>>> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(shards.len());
            for shard in shards {
                let spec_ref = league_spec.as_ref();
                let next_ref = &next_idx;
                handles.push(sc.spawn(move || {
                    run_single_v2_shard_loop(shard, cfg, spec_ref, max_slots, || {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        (idx < total_games).then_some(idx as u32)
                    })
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| bail!("V2 rollout shard thread panicked"))
                })
                .collect()
        });
        let mut all = Vec::with_capacity(total_games);
        for res in shard_results {
            all.extend(res?);
        }
        all
    };

    compact_games.sort_by_key(|p| p.game_idx);
    let hanchans: Vec<Arc<V2CompactHanchanReplay>> = compact_games
        .par_iter()
        .map(|pkt| {
            replay_compact_v2_self_play_game_hanchan(
                pkt,
                league_spec.as_ref(),
                Some(&opp_is_v2),
                cfg,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    if let Some(lg) = league.as_mut() {
        for hc in &hanchans {
            lg.record_game_outcome_for_players(
                num_players,
                &hc.opp_indices,
                &hc.is_learner,
                hc.final_ranks,
            );
        }
    }

    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}

pub(crate) fn collect_local_v2_compact_hanchans_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<Vec<Arc<V2CompactHanchanReplay>>> {
    let opp_engines: Vec<Option<Arc<InferenceEngine>>> = league
        .as_ref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| Some(Arc::clone(e.client.engine())))
                .collect()
        })
        .unwrap_or_default();
    let shard = V2RolloutDeviceShard {
        learner_eng: Arc::clone(learner_eng),
        opp_engines,
    };
    let (hanchans, _) =
        run_v2_self_play_compact_hanchans_sharded(std::slice::from_ref(&shard), league, cfg)?;
    Ok(hanchans)
}

pub fn run_v2_self_play_compact_hanchans_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    let hanchans = collect_local_v2_compact_hanchans_updating_league(learner_eng, league, cfg)?;
    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}
