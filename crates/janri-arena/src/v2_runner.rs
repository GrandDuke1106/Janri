//! Stateful `RingHistory` `Janri v2` (`684`-action FTT) self-play rollout engine,
//! `< 2 KB/game` compact wire replay packet (`CompactV2SelfPlayGame`, zero observation tensors
//! transmitted over network), multi-core Rayon CPU deterministic trajectory reconstructor,
//! and Online `V1 Teacher -> V2 FTT Student` sequence distillation generator.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use crate::buffer::compute_terminal_v5;
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::{RulesetMixConfig, SelfPlayStats, sample_policy_action};
use anyhow::{Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    Action, DecisionPhase, GameState, KyokuOutcome, KyokuState, LegalActionMask, NUM_ACTIONS,
    NUM_V2_ACTIONS, RankWeights, RulesetConfig, SeatGameHistory, V2Action, V2DecodedAction,
    V2LegalMask, V2RewardCond, V2TableStepper, V2TileFamily, Wall,
    v2_meld_capped_waits_mask_for_players,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput, compute_v2_masked_log_softmax,
};
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, PublicObs, TABLE_OBS_DIM, V2EntityObs, V2OracleHandsView,
    V2OracleObs, compute_public_dead_counts, encode_table_obs, encode_v2_entity_obs_with_dp_into,
    permute_tile34, permute_v2_oracle_obs_s3,
};
use janri_shanten::{PrivateDistanceResult, Tile34, compute_private_distances_public_capped};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::Arc;

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MAX_TICKS_PER_V2_GAME: usize = 50_000;
/// Cap concurrent V2 tables per GPU worker to `128` (`<= 512` active ring slots),
/// saturating local `RTX 3090 Ti` (`22.49 GiB`) within `<= 14.0 GiB` BF16 VRAM budget.
pub const MAX_CONCURRENT_V2_SELF_PLAY_TABLES: usize = 128;

const fn default_max_concurrent_v2_tables() -> usize {
    MAX_CONCURRENT_V2_SELF_PLAY_TABLES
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
    pub collect_oracle_obs: bool,
    pub ruleset_mix: RulesetMixConfig,
    pub base_seed: u64,
    /// Optional extra continuous score bonus (kept `0.0` in v3; driven by `rules.point_bonus_per_10k`).
    #[serde(default)]
    pub raw_score_bonus_per_10k: f32,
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
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            base_seed: 20261218,
            raw_score_bonus_per_10k: 0.0,
            max_concurrent_tables: MAX_CONCURRENT_V2_SELF_PLAY_TABLES,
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

/// Rotate an absolute-seat `[4_abs, 5]` outcome/value matrix into `hero_seat`'s relative
/// `[4_rel, 5]` frame (`rel in 0..P` -> `(hero + rel) % P`; Sanma mask `[1, 1, 1, 0, 1]` keeps col `4`!).
#[inline]
pub fn rotate_abs_g20_to_rel(
    abs_g20: &[[f32; 5]; 4],
    hero_seat: u8,
    active_players: usize,
) -> [[f32; 5]; 4] {
    let p = active_players.clamp(3, 4);
    let h = (hero_seat as usize) % p;
    let mut out = [[0.0f32; 5]; 4];
    for rel in 0..p {
        let abs_s = (h + rel) % p;
        for c in 0..5 {
            if p == 3 && c == 3 {
                out[rel][c] = 0.0;
            } else {
                out[rel][c] = abs_g20[abs_s][c];
            }
        }
    }
    out
}

/// Rotate a `hero_seat`-relative `[4_rel, 5]` matrix back into absolute-seat `[4_abs, 5]`
/// coordinates (`abs = (hero + rel) % P`; Sanma mask `[1, 1, 1, 0, 1]` keeps col `4`!).
#[inline]
pub fn rotate_rel_g20_to_abs(
    rel_g20: &[[f32; 5]; 4],
    hero_seat: u8,
    active_players: usize,
) -> [[f32; 5]; 4] {
    let p = active_players.clamp(3, 4);
    let h = (hero_seat as usize) % p;
    let mut out = [[0.0f32; 5]; 4];
    for rel in 0..p {
        let abs_s = (h + rel) % p;
        for c in 0..5 {
            if p == 3 && c == 3 {
                out[abs_s][c] = 0.0;
            } else {
                out[abs_s][c] = rel_g20[rel][c];
            }
        }
    }
    out
}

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

/// Classify the 8-way `$S_3$`-invariant egocentric kyoku ending class (`0..8`) for `AuxHidden`:
/// - `0`: Hero Tsumo win
/// - `1`: Hero Ron win
/// - `2`: Hero Deal-in
/// - `3`: Opponent Tsumo win
/// - `4`: Sideways Ron between opponents
/// - `5`: Exhaustive draw — Hero Tenpai
/// - `6`: Exhaustive draw — Hero Noten
/// - `7`: Abortive draw / Nagashi Mangan
#[inline]
pub fn classify_v2_kyoku_ending(outcome: &KyokuOutcome, hero_seat: u8) -> u8 {
    match outcome {
        KyokuOutcome::Hora { wins, .. } => {
            if let Some(&(w, target, _, _)) = wins.iter().find(|&&(w, _, _, _)| w == hero_seat) {
                return if w == target { 0 } else { 1 };
            }
            if wins
                .iter()
                .any(|&(w, target, _, _)| w != target && target == hero_seat)
            {
                return 2;
            }
            if wins.iter().any(|&(w, target, _, _)| w == target) {
                3
            } else {
                4
            }
        }
        KyokuOutcome::Ryukyoku { reason, tenpai, .. } => {
            if reason.is_abortive() || *reason == janri_core::DrawReason::NagashiMangan {
                7
            } else if tenpai[(hero_seat as usize) & 3] {
                5
            } else {
                6
            }
        }
    }
}

/// Compute `AuxHidden` per-frame ground-truth targets `(wait[3][34], own[3][34], danger[3][34])`
/// strictly from the active opponents' current closed hands & furiten status (zero future wall spoiler).
/// In 3-player Sanma, only `rel = 0, 1` (`(hero + 1) % 3` and `(hero + 2) % 3`) are populated while
/// dummy opponent `rel = 2` remains strictly all `0.0`.
pub fn extract_v2_aux_targets(
    kyoku: &KyokuState,
    hero_seat: u8,
) -> (
    [[f32; NUM_TILE_TOKENS]; 3],
    [[f32; NUM_TILE_TOKENS]; 3],
    [[f32; NUM_TILE_TOKENS]; 3],
) {
    let mut wait = [[0.0f32; NUM_TILE_TOKENS]; 3];
    let mut own = [[0.0f32; NUM_TILE_TOKENS]; 3];
    let mut danger = [[0.0f32; NUM_TILE_TOKENS]; 3];

    let p_cnt = kyoku.rules.active_players();
    let num_opps = p_cnt.saturating_sub(1);
    for rel in 0..num_opps {
        let opp = ((hero_seat as usize) + 1 + rel) % p_cnt;
        let pl = &kyoku.players[opp];
        for t in 0..NUM_TILE_TOKENS {
            if pl.hand.counts[t] > 0 {
                own[rel][t] = 1.0;
            }
        }
        let w_mask = v2_meld_capped_waits_mask_for_players(
            &pl.hand.counts,
            &pl.melds,
            kyoku.rules.num_players,
            pl.kita_count,
        );
        if w_mask != 0 {
            let can_ron = !pl.furiten.is_any_furiten(w_mask);
            let mut bits = w_mask;
            while bits != 0 {
                let t = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if t < NUM_TILE_TOKENS {
                    wait[rel][t] = 1.0;
                    if can_ron {
                        danger[rel][t] = 1.0;
                    }
                }
            }
        }
    }
    (wait, own, danger)
}

/// Apply an `$S_3$` suit permutation `suit_perm` (`old_suit -> new_suit`) directly to a [`V2EntityObs`]
/// in O(1) by permuting the three 9-row suited tile blocks `0..9`, `9..18`, `18..27` while leaving
/// honor/seat/register rows `27..39` untouched.
#[inline]
pub fn permute_v2_entity_obs_s3(obs: &V2EntityObs, suit_perm: &[usize; 3]) -> V2EntityObs {
    let mut out = *obs;
    for old_s in 0..3 {
        let new_s = suit_perm[old_s];
        for d in 0..9 {
            out.cells[new_s * 9 + d] = obs.cells[old_s * 9 + d];
            out.cont[new_s * 9 + d] = obs.cont[old_s * 9 + d];
        }
    }
    out
}

/// Apply an `$S_3$` suit permutation `suit_perm` to [`HandsOnlyOracleObs`].
#[inline]
pub fn permute_oracle_obs_s3(
    ora: &HandsOnlyOracleObs,
    suit_perm: &[usize; 3],
) -> HandsOnlyOracleObs {
    let mut out = ora.clone();
    let n_ch = ora.spatial.len() / NUM_TILE_TOKENS;
    for ch in 0..n_ch {
        let base = ch * NUM_TILE_TOKENS;
        for t in 0..27 {
            let pt = permute_tile34(t, *suit_perm);
            out.spatial[base + pt] = ora.spatial[base + t];
        }
    }
    out
}

/// Apply an `$S_3$` suit permutation `suit_perm` to `[3][34]` auxiliary tile targets.
#[inline]
pub fn permute_aux_tile3_s3(
    src: &[[f32; NUM_TILE_TOKENS]; 3],
    suit_perm: &[usize; 3],
) -> [[f32; NUM_TILE_TOKENS]; 3] {
    let mut dst = *src;
    for opp in 0..3 {
        for t in 0..27 {
            let pt = permute_tile34(t, *suit_perm);
            dst[opp][pt] = src[opp][t];
        }
    }
    dst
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

/// Single emitted V2 frame along one seat's single-kyoku sequence (`T_j <= 96`).
#[derive(Clone, Debug)]
pub struct V2FrameRecord {
    pub obs: V2EntityObs,
    pub ora_obs: Option<Box<V2OracleObs>>,
    pub legal_mask: V2LegalMask,
    pub executed_action: V2Action,
    /// True iff `legal_mask.count() == 1` (passive `NOOP` or forced Riichi `TSUMOGIRI`).
    pub is_forced: bool,
    /// True iff this non-forced `DecisionPhase::Claim` frame was causally preempted / right-censored
    /// by another seat's higher-priority claim (`Ron > Pon/OpenKan > Chi`) or upstream `Atamahane` Ron.
    /// Kept in the sequence for lossless `W = 128` KV-cache / RoPE alignment, while excluded from
    /// Actor policy/KL gradients, `M_k` simultaneous-claim variance/IS terms, and active `Q(s, a)` targets.
    pub actor_overridden: bool,
    /// Log-probability recorded by the rollout worker (`0.0` on forced frames).
    pub worker_old_log_prob: f32,
    pub aux_wait: [[f32; NUM_TILE_TOKENS]; 3],
    pub aux_own: [[f32; NUM_TILE_TOKENS]; 3],
    pub aux_danger: [[f32; NUM_TILE_TOKENS]; 3],
    /// Optional Teacher target distribution (`[f32; 684]`) populated during Online Sequence Distillation / BC.
    pub teacher_policy_probs: Option<Box<[f32; NUM_V2_ACTIONS]>>,
}

/// Complete frame sequence (`0 <= frames.len() <= 96`) of one seat across one finished kyoku.
#[derive(Clone, Debug)]
pub struct V2KyokuRecord {
    pub game_id: u64,
    pub seat: u8,
    pub kyoku_seq: u16,
    pub alpha: f32,
    pub rank_weights: RankWeights,
    pub cond: V2RewardCond,
    /// Scoreboard `table_obs[48]` at the start of this kyoku for `seat`.
    pub start_table_obs: [f32; TABLE_OBS_DIM],
    /// 4-seat scoreboard `table_obs` at the start of the NEXT kyoku if the game continued (`None` on final kyoku).
    pub post_kyoku_table_obs_4seat: Option<[[f32; TABLE_OBS_DIM]; 4]>,
    /// Zero-sum 5-col terminal outcome of `seat` at the end of the full Hanchan (`== terminal_g20_rel[0]`).
    pub terminal_v5: [f32; 5],
    /// Hero-relative `[4_rel, 5]` whole-table terminal outcome (`rel in 0..P` -> `(seat + rel) % P`; Sanma `[1,1,1,0,1]`).
    pub terminal_g20_rel: [[f32; 5]; 4],
    pub ending_class: u8,
    pub frames: Vec<V2FrameRecord>,
}

impl V2FrameRecord {
    #[inline]
    pub const fn is_actor_inactive(&self) -> bool {
        self.is_forced || self.actor_overridden
    }
}

impl V2KyokuRecord {
    /// Count of non-forced frames (`!is_forced`, matching `V2CompactHanchanReplay` `seat_active_counts`).
    #[inline]
    pub fn active_frames(&self) -> usize {
        self.frames.iter().filter(|f| !f.is_forced).count()
    }

    /// Return a new `V2KyokuRecord` transformed by `$S_3$` suit permutation `suit_perm` (`old_suit -> new_suit`).
    pub fn permute_s3(&self, suit_perm: &[usize; 3]) -> Self {
        if *suit_perm == [0, 1, 2] {
            return self.clone();
        }
        let frames = self
            .frames
            .iter()
            .map(|f| V2FrameRecord {
                obs: permute_v2_entity_obs_s3(&f.obs, suit_perm),
                ora_obs: f
                    .ora_obs
                    .as_ref()
                    .map(|o| Box::new(permute_v2_oracle_obs_s3(o, *suit_perm))),
                legal_mask: f.legal_mask.permute_suit(suit_perm),
                executed_action: f.executed_action.permute_suit(suit_perm),
                is_forced: f.is_forced,
                actor_overridden: f.actor_overridden,
                worker_old_log_prob: f.worker_old_log_prob,
                aux_wait: permute_aux_tile3_s3(&f.aux_wait, suit_perm),
                aux_own: permute_aux_tile3_s3(&f.aux_own, suit_perm),
                aux_danger: permute_aux_tile3_s3(&f.aux_danger, suit_perm),
                teacher_policy_probs: f
                    .teacher_policy_probs
                    .as_ref()
                    .map(|tp| Box::new(janri_core::permute_v2_action_array(tp, suit_perm))),
            })
            .collect();
        Self {
            game_id: self.game_id,
            seat: self.seat,
            kyoku_seq: self.kyoku_seq,
            alpha: self.alpha,
            rank_weights: self.rank_weights,
            cond: self.cond,
            start_table_obs: self.start_table_obs,
            post_kyoku_table_obs_4seat: self.post_kyoku_table_obs_4seat,
            terminal_v5: self.terminal_v5,
            terminal_g20_rel: self.terminal_g20_rel,
            ending_class: self.ending_class,
            frames,
        }
    }
}

/// Complete multi-kyoku Hanchan trajectory of one learner seat in `Janri v2`.
#[derive(Clone, Debug)]
pub struct V2PlayerEpisode {
    pub game_id: u64,
    pub seat: u8,
    pub rank_weights: RankWeights,
    pub final_rank: u8,
    pub final_utility: f32,
    /// Non-empty kyoku frame sequences (`0`-frame Turn-1 dealer abort/Tenhou kyokus are cleanly omitted).
    pub kyokus: Vec<V2KyokuRecord>,
}

impl V2PlayerEpisode {
    #[inline]
    pub fn total_frames(&self) -> usize {
        self.kyokus.iter().map(|k| k.frames.len()).sum()
    }

    #[inline]
    pub fn active_frames(&self) -> usize {
        self.kyokus.iter().map(|k| k.active_frames()).sum()
    }
}

/// Ultra-compact (`~1.5 KB/game`, strictly `< 12 KB/game`) `Janri v2` distributed self-play replay packet.
///
/// **Never** transmits expanded frame observation tensors over the network: carries only the
/// deterministic seed/ruleset/`table_alpha` metadata, executed non-forced `u16` action ID stream,
/// and V2 behavior `log_softmax` log-probabilities (`beh_log_probs`) so Master multi-core Rayon CPU
/// reconstructs every `V2EntityObs` and `V2OracleObs` deterministically!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactV2SelfPlayGame {
    pub job_id: u64,
    pub epoch_rev: u64,
    pub generation_id: u64,
    pub lease_id: u64,
    pub game_idx: u32,
    pub wall_seed: u64,
    pub rank_weights: [f32; 4],
    pub point_bonus_per_10k: f32,
    pub learner_mask: u8,
    /// Shared QRE temperature `\alpha` sampled once at Hanchan start (`[0.0024, 0.0038]` log-uniform default).
    pub table_alpha: f32,
    /// Non-forced actions (`u16`: `0..684` for V2 seats, `0..46` for any V1 league seat) in exact tick & seat order.
    pub non_forced_actions: Vec<u16>,
    /// Behavior `log_softmax` log-probabilities (`f32`) for all non-forced V2 frames on the table.
    pub beh_log_probs: Vec<f32>,
}

impl CompactV2SelfPlayGame {
    pub fn write_binary(&self, w: &mut impl Write) -> Result<()> {
        w.write_u64::<LittleEndian>(self.job_id)?;
        w.write_u64::<LittleEndian>(self.epoch_rev)?;
        w.write_u64::<LittleEndian>(self.generation_id)?;
        w.write_u64::<LittleEndian>(self.lease_id)?;
        w.write_u32::<LittleEndian>(self.game_idx)?;
        w.write_u64::<LittleEndian>(self.wall_seed)?;
        for &rw in &self.rank_weights {
            w.write_f32::<LittleEndian>(rw)?;
        }
        w.write_f32::<LittleEndian>(self.point_bonus_per_10k)?;
        w.write_u8(self.learner_mask)?;
        w.write_f32::<LittleEndian>(self.table_alpha)?;

        w.write_u32::<LittleEndian>(self.non_forced_actions.len() as u32)?;
        for &act in &self.non_forced_actions {
            w.write_u16::<LittleEndian>(act)?;
        }

        w.write_u32::<LittleEndian>(self.beh_log_probs.len() as u32)?;
        for &lp in &self.beh_log_probs {
            w.write_f32::<LittleEndian>(lp)?;
        }
        Ok(())
    }

    pub fn read_binary(r: &mut impl Read) -> Result<Self> {
        let job_id = r.read_u64::<LittleEndian>()?;
        let epoch_rev = r.read_u64::<LittleEndian>()?;
        let generation_id = r.read_u64::<LittleEndian>()?;
        let lease_id = r.read_u64::<LittleEndian>()?;
        let game_idx = r.read_u32::<LittleEndian>()?;
        let wall_seed = r.read_u64::<LittleEndian>()?;
        let rank_weights = [
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
        ];
        let point_bonus_per_10k = r.read_f32::<LittleEndian>()?;
        let learner_mask = r.read_u8()?;
        let table_alpha = r.read_f32::<LittleEndian>()?;

        let n_acts = r.read_u32::<LittleEndian>()? as usize;
        if n_acts > MAX_TICKS_PER_V2_GAME {
            bail!("CompactV2SelfPlayGame action count {n_acts} > {MAX_TICKS_PER_V2_GAME}");
        }
        let mut non_forced_actions = Vec::with_capacity(n_acts);
        for _ in 0..n_acts {
            non_forced_actions.push(r.read_u16::<LittleEndian>()?);
        }

        let n_lps = r.read_u32::<LittleEndian>()? as usize;
        if n_lps > n_acts {
            bail!("CompactV2SelfPlayGame beh_log_probs ({n_lps}) > actions ({n_acts})");
        }
        let mut beh_log_probs = Vec::with_capacity(n_lps);
        for _ in 0..n_lps {
            beh_log_probs.push(r.read_f32::<LittleEndian>()?);
        }

        Ok(Self {
            job_id,
            epoch_rev,
            generation_id,
            lease_id,
            game_idx,
            wall_seed,
            rank_weights,
            point_bonus_per_10k,
            learner_mask,
            table_alpha,
            non_forced_actions,
            beh_log_probs,
        })
    }

    pub fn encoded_byte_len(&self) -> usize {
        let mut buf = Vec::with_capacity(2048);
        let _ = self.write_binary(&mut buf);
        buf.len()
    }
}

/// Compact per-kyoku metadata inside [`V2CompactHanchanReplay`].
///
/// **Every occurred table kyoku `m` (`0..M`) is unconditionally retained** (even when idle non-dealer
/// seats have `seat_frame_counts[s] == 0` on Turn-1 Tenhou / Kyuushu / Turn-1 Ron), ensuring:
/// 1. `kyokus[m + 1].start_table_obs_4seat` always equals the exact post-kyoku scoreboard $S_{m+1}$;
/// 2. Dealer / declarer frames in `m` participate normally in whole-table backward Q-boosting;
/// 3. All $P$ active seats of kyoku `m` supervise `TableValueHead`.
#[derive(Clone, Debug, PartialEq)]
pub struct V2CompactTableKyoku {
    pub kyoku_seq: u16,
    pub kyoku_counter: u64,
    pub round_number: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub scores: [i32; 4],
    pub table_history: [SeatGameHistory; 4],
    pub start_table_obs_4seat: [[f32; TABLE_OBS_DIM]; 4],
    pub seat_frame_counts: [u16; 4],
    pub seat_active_counts: [u16; 4],
    pub ending_classes: [u8; 4],
    pub act_start: u32,
    pub act_end: u32,
    pub lp_start: u32,
    pub lp_end: u32,
}

/// Reference linking one synchronous `V2TableStepper` tick `k` to seat `s`'s frame index in `seat_kyokus[s].frames`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V2TickSeatFrameRef {
    pub frame_idx: usize,
    pub is_forced: bool,
    pub actor_overridden: bool,
}

/// Synchronous whole-table `V2TableStepper` tick record (`k in 0..K_m`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V2TableTickRecord {
    pub seat_frames: [Option<V2TickSeatFrameRef>; 4],
}

/// Whole-table materialized kyoku `m` (`seat_kyokus` for seats `0..4` + synchronous `ticks`).
#[derive(Clone, Debug)]
pub struct MaterializedV2TableKyoku {
    pub kyoku_idx: usize,
    pub seat_kyokus: [V2KyokuRecord; 4],
    pub ticks: Vec<V2TableTickRecord>,
}

/// Compact whole-Hanchan trajectory (`~6-12 KB/game`, `8,192` replay games `< 100 MB` RAM) for Stage 2 VRPO.
#[derive(Clone, Debug, PartialEq)]
pub struct V2CompactHanchanReplay {
    pub game_id: u64,
    pub rules: RulesetConfig,
    pub wall_seed: u64,
    pub table_alpha: f32,
    pub is_v2_seat: [bool; 4],
    pub is_learner: [bool; 4],
    pub opp_indices: [Option<usize>; 4],
    pub final_ranks: [u8; 4],
    pub final_utilities: [f32; 4],
    /// Whole-table `[4_abs, 5]` pure terminal outcome (cols `0..4` pure rank offsets, col `4` zero-sum score delta `/ 10k`).
    pub terminal_v5_all: [[f32; 5]; 4],
    /// Complete chronological list of EVERY occurred table kyoku `0..M`.
    pub kyokus: Box<[V2CompactTableKyoku]>,
    pub non_forced_actions: Box<[u16]>,
    pub beh_log_probs: Box<[f32]>,
}

impl V2CompactHanchanReplay {
    #[inline]
    pub fn active_players(&self) -> usize {
        self.rules.active_players()
    }

    #[inline]
    pub fn seat_alpha(&self, seat: usize) -> f32 {
        if seat < 4 && self.is_learner[seat] {
            self.table_alpha
        } else {
            V2_DEFAULT_EVAL_ALPHA
        }
    }

    /// Serialize this compact whole-Hanchan replay losslessly to a binary stream.
    pub fn write_binary(&self, w: &mut impl Write) -> Result<()> {
        w.write_u64::<LittleEndian>(self.game_id)?;
        let rules_bytes = serde_json::to_vec(&self.rules)?;
        w.write_u32::<LittleEndian>(rules_bytes.len() as u32)?;
        w.write_all(&rules_bytes)?;
        w.write_u64::<LittleEndian>(self.wall_seed)?;
        w.write_f32::<LittleEndian>(self.table_alpha)?;
        for s in 0..4 {
            w.write_u8(u8::from(self.is_v2_seat[s]))?;
        }
        for s in 0..4 {
            w.write_u8(u8::from(self.is_learner[s]))?;
        }
        for s in 0..4 {
            let encoded = match self.opp_indices[s] {
                Some(idx) => i64::try_from(idx).unwrap_or(-1),
                None => -1,
            };
            w.write_i64::<LittleEndian>(encoded)?;
        }
        w.write_all(&self.final_ranks)?;
        for s in 0..4 {
            w.write_f32::<LittleEndian>(self.final_utilities[s])?;
        }
        for abs_s in 0..4 {
            for c in 0..5 {
                w.write_f32::<LittleEndian>(self.terminal_v5_all[abs_s][c])?;
            }
        }
        w.write_u32::<LittleEndian>(self.kyokus.len() as u32)?;
        for ky in self.kyokus.iter() {
            w.write_u16::<LittleEndian>(ky.kyoku_seq)?;
            w.write_u64::<LittleEndian>(ky.kyoku_counter)?;
            w.write_u8(ky.round_number)?;
            w.write_u8(ky.honba)?;
            w.write_u8(ky.kyotaku)?;
            for s in 0..4 {
                w.write_i32::<LittleEndian>(ky.scores[s])?;
            }
            for s in 0..4 {
                let th = &ky.table_history[s];
                w.write_u16::<LittleEndian>(th.rounds_played)?;
                w.write_u16::<LittleEndian>(th.call_rounds)?;
                w.write_u16::<LittleEndian>(th.riichi_rounds)?;
                w.write_u16::<LittleEndian>(th.win_rounds)?;
                w.write_u16::<LittleEndian>(th.deal_in_rounds)?;
                w.write_u16::<LittleEndian>(th.early_riichi_rounds)?;
                w.write_u16::<LittleEndian>(th.v3_rounds)?;
                w.write_u32::<LittleEndian>(th.vs_riichi_push_discards)?;
                w.write_u32::<LittleEndian>(th.vs_riichi_total_discards)?;
                w.write_u32::<LittleEndian>(th.tsumogiri_discards)?;
                w.write_u32::<LittleEndian>(th.total_discards)?;
                w.write_u32::<LittleEndian>(th.win_points_div100_sum)?;
                w.write_u16::<LittleEndian>(th.v3_win_rounds)?;
            }
            for s in 0..4 {
                for d in 0..TABLE_OBS_DIM {
                    w.write_f32::<LittleEndian>(ky.start_table_obs_4seat[s][d])?;
                }
            }
            for s in 0..4 {
                w.write_u16::<LittleEndian>(ky.seat_frame_counts[s])?;
            }
            for s in 0..4 {
                w.write_u16::<LittleEndian>(ky.seat_active_counts[s])?;
            }
            w.write_all(&ky.ending_classes)?;
            w.write_u32::<LittleEndian>(ky.act_start)?;
            w.write_u32::<LittleEndian>(ky.act_end)?;
            w.write_u32::<LittleEndian>(ky.lp_start)?;
            w.write_u32::<LittleEndian>(ky.lp_end)?;
        }
        w.write_u32::<LittleEndian>(self.non_forced_actions.len() as u32)?;
        for &act in self.non_forced_actions.iter() {
            w.write_u16::<LittleEndian>(act)?;
        }
        w.write_u32::<LittleEndian>(self.beh_log_probs.len() as u32)?;
        for &lp in self.beh_log_probs.iter() {
            w.write_f32::<LittleEndian>(lp)?;
        }
        Ok(())
    }

    /// Deserialize a compact whole-Hanchan replay written by [`Self::write_binary`].
    pub fn read_binary(r: &mut impl Read) -> Result<Self> {
        let game_id = r.read_u64::<LittleEndian>()?;
        let rules_len = r.read_u32::<LittleEndian>()? as usize;
        if rules_len > 65_536 {
            bail!("corrupt V2CompactHanchanReplay rules_len ({rules_len})");
        }
        let mut rules_bytes = vec![0u8; rules_len];
        r.read_exact(&mut rules_bytes)?;
        let rules: RulesetConfig = serde_json::from_slice(&rules_bytes)?;
        let wall_seed = r.read_u64::<LittleEndian>()?;
        let table_alpha = r.read_f32::<LittleEndian>()?;
        let mut is_v2_seat = [false; 4];
        for s in 0..4 {
            is_v2_seat[s] = r.read_u8()? != 0;
        }
        let mut is_learner = [false; 4];
        for s in 0..4 {
            is_learner[s] = r.read_u8()? != 0;
        }
        let mut opp_indices = [None; 4];
        for s in 0..4 {
            let v = r.read_i64::<LittleEndian>()?;
            if v >= 0 {
                opp_indices[s] = Some(v as usize);
            }
        }
        let mut final_ranks = [0u8; 4];
        r.read_exact(&mut final_ranks)?;
        let mut final_utilities = [0.0f32; 4];
        for s in 0..4 {
            final_utilities[s] = r.read_f32::<LittleEndian>()?;
        }
        let mut terminal_v5_all = [[0.0f32; 5]; 4];
        for abs_s in 0..4 {
            for c in 0..5 {
                terminal_v5_all[abs_s][c] = r.read_f32::<LittleEndian>()?;
            }
        }
        let n_kyokus = r.read_u32::<LittleEndian>()? as usize;
        if n_kyokus > 256 {
            bail!("corrupt V2CompactHanchanReplay kyoku count ({n_kyokus})");
        }
        let mut kyokus = Vec::with_capacity(n_kyokus);
        for _ in 0..n_kyokus {
            let kyoku_seq = r.read_u16::<LittleEndian>()?;
            let kyoku_counter = r.read_u64::<LittleEndian>()?;
            let round_number = r.read_u8()?;
            let honba = r.read_u8()?;
            let kyotaku = r.read_u8()?;
            let mut scores = [0i32; 4];
            for s in 0..4 {
                scores[s] = r.read_i32::<LittleEndian>()?;
            }
            let mut table_history = [SeatGameHistory::default(); 4];
            for s in 0..4 {
                table_history[s] = SeatGameHistory {
                    rounds_played: r.read_u16::<LittleEndian>()?,
                    call_rounds: r.read_u16::<LittleEndian>()?,
                    riichi_rounds: r.read_u16::<LittleEndian>()?,
                    win_rounds: r.read_u16::<LittleEndian>()?,
                    deal_in_rounds: r.read_u16::<LittleEndian>()?,
                    early_riichi_rounds: r.read_u16::<LittleEndian>()?,
                    v3_rounds: r.read_u16::<LittleEndian>()?,
                    vs_riichi_push_discards: r.read_u32::<LittleEndian>()?,
                    vs_riichi_total_discards: r.read_u32::<LittleEndian>()?,
                    tsumogiri_discards: r.read_u32::<LittleEndian>()?,
                    total_discards: r.read_u32::<LittleEndian>()?,
                    win_points_div100_sum: r.read_u32::<LittleEndian>()?,
                    v3_win_rounds: r.read_u16::<LittleEndian>()?,
                };
            }
            let mut start_table_obs_4seat = [[0.0f32; TABLE_OBS_DIM]; 4];
            for s in 0..4 {
                for d in 0..TABLE_OBS_DIM {
                    start_table_obs_4seat[s][d] = r.read_f32::<LittleEndian>()?;
                }
            }
            let mut seat_frame_counts = [0u16; 4];
            for s in 0..4 {
                seat_frame_counts[s] = r.read_u16::<LittleEndian>()?;
            }
            let mut seat_active_counts = [0u16; 4];
            for s in 0..4 {
                seat_active_counts[s] = r.read_u16::<LittleEndian>()?;
            }
            let mut ending_classes = [0u8; 4];
            r.read_exact(&mut ending_classes)?;
            let act_start = r.read_u32::<LittleEndian>()?;
            let act_end = r.read_u32::<LittleEndian>()?;
            let lp_start = r.read_u32::<LittleEndian>()?;
            let lp_end = r.read_u32::<LittleEndian>()?;
            kyokus.push(V2CompactTableKyoku {
                kyoku_seq,
                kyoku_counter,
                round_number,
                honba,
                kyotaku,
                scores,
                table_history,
                start_table_obs_4seat,
                seat_frame_counts,
                seat_active_counts,
                ending_classes,
                act_start,
                act_end,
                lp_start,
                lp_end,
            });
        }
        let n_acts = r.read_u32::<LittleEndian>()? as usize;
        if n_acts > 1_000_000 {
            bail!("corrupt V2CompactHanchanReplay non_forced_actions len ({n_acts})");
        }
        let mut non_forced_actions = Vec::with_capacity(n_acts);
        for _ in 0..n_acts {
            non_forced_actions.push(r.read_u16::<LittleEndian>()?);
        }
        let n_lps = r.read_u32::<LittleEndian>()? as usize;
        if n_lps > n_acts {
            bail!(
                "corrupt V2CompactHanchanReplay beh_log_probs len ({n_lps}) > non_forced_actions len ({n_acts})"
            );
        }
        let mut beh_log_probs = Vec::with_capacity(n_lps);
        for _ in 0..n_lps {
            beh_log_probs.push(r.read_f32::<LittleEndian>()?);
        }
        Ok(Self {
            game_id,
            rules,
            wall_seed,
            table_alpha,
            is_v2_seat,
            is_learner,
            opp_indices,
            final_ranks,
            final_utilities,
            terminal_v5_all,
            kyokus: kyokus.into_boxed_slice(),
            non_forced_actions: non_forced_actions.into_boxed_slice(),
            beh_log_probs: beh_log_probs.into_boxed_slice(),
        })
    }
}

pub const V2_CRITIC_REPLAY_MAGIC: &[u8; 8] = b"JV2CRPL2";

/// Write a sequence of [`V2CompactHanchanReplay`] trajectories with versioned `JV2CRPL2` header.
pub fn write_v2_critic_replay_stream<'a, I>(
    w: &mut impl Write,
    count: usize,
    games: I,
) -> Result<()>
where
    I: IntoIterator<Item = &'a V2CompactHanchanReplay>,
{
    w.write_all(V2_CRITIC_REPLAY_MAGIC)?;
    w.write_u32::<LittleEndian>(count as u32)?;
    let mut written = 0usize;
    for g in games {
        g.write_binary(w)?;
        written += 1;
    }
    if written != count {
        bail!("write_v2_critic_replay_stream expected {count} games, wrote {written}");
    }
    Ok(())
}

/// Read a sequence of [`V2CompactHanchanReplay`] trajectories written by [`write_v2_critic_replay_stream`].
pub fn read_v2_critic_replay_stream(r: &mut impl Read) -> Result<Vec<Arc<V2CompactHanchanReplay>>> {
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != V2_CRITIC_REPLAY_MAGIC {
        bail!(
            "invalid V2 critic replay magic {:?} (expected {:?})",
            magic,
            V2_CRITIC_REPLAY_MAGIC
        );
    }
    let count = r.read_u32::<LittleEndian>()? as usize;
    if count > 262_144 {
        bail!("corrupt V2 critic replay game count ({count})");
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        out.push(Arc::new(V2CompactHanchanReplay::read_binary(r)?));
    }
    Ok(out)
}

impl V2CompactHanchanReplay {
    /// Deterministically materialize any subset of seats (`seat_mask` bitmask over `0..4`) for
    /// `kyoku_idx`, optionally recording synchronous `V2TableTickRecord`s.
    ///
    /// **Whole-table DP deduplication guarantee**: on every `table_tick`, `compute_private_distances_public_capped`
    /// is invoked **at most 1 time per active seat `s in 0..P`** (`<= P` calls per tick), and its
    /// `PrivateDistanceResult` is shared simultaneously across seat `s`'s own `V2EntityObs` and the
    /// other `P - 1` seats' `V2OracleObs`.
    #[allow(clippy::needless_range_loop)]
    pub fn materialize_selected_seats_kyoku(
        &self,
        kyoku_idx: usize,
        seat_mask: u8,
        record_ticks: bool,
        include_oracle: bool,
        include_aux: bool,
    ) -> (Option<Vec<V2TableTickRecord>>, [Option<V2KyokuRecord>; 4]) {
        let tk = &self.kyokus[kyoku_idx];
        let p_cnt = self.rules.active_players();
        let p_u8 = p_cnt as u8;
        let active_mask = seat_mask & ((1u8 << p_cnt) - 1);

        let wall =
            Wall::from_seed_for_players(self.wall_seed, tk.kyoku_counter, self.rules.num_players);
        let mut kyoku = KyokuState::new_with_wall(
            self.rules,
            tk.round_number / p_u8,
            tk.round_number % p_u8,
            tk.honba,
            tk.kyotaku,
            tk.scores,
            wall,
        );
        kyoku.table_history = tk.table_history;
        let mut stepper = V2TableStepper::new(&kyoku, self.is_v2_seat);

        let act_slice = &self.non_forced_actions[tk.act_start as usize..tk.act_end as usize];
        let lp_slice = &self.beh_log_probs[tk.lp_start as usize..tk.lp_end as usize];
        let mut act_cursor = 0usize;
        let mut lp_cursor = 0usize;

        let mut seat_frames_vec: [Vec<V2FrameRecord>; 4] = std::array::from_fn(|s| {
            if (active_mask & (1u8 << s)) != 0 {
                Vec::with_capacity(tk.seat_frame_counts[s] as usize)
            } else {
                Vec::new()
            }
        });
        let mut ticks_opt = record_ticks.then(|| Vec::with_capacity(96));

        while kyoku.phase != DecisionPhase::Finished
            || stepper.pending_v2_frames_mask() != 0
            || stepper.pending_v1_actions_mask() != 0
        {
            let awaiting_dmk = stepper.is_awaiting_daiminkan_noop();
            let pending_v2 = stepper.pending_v2_frames_mask();
            let wanted_v2 = pending_v2 & active_mask;

            // Compute `public_dead_counts` once and `compute_private_distances_public_capped`
            // strictly AT MOST ONCE per active seat `s in 0..p_cnt` needed on this tick!
            let mut pub_dead = [0u8; NUM_TILE_TOKENS];
            let mut seat_dps: [Option<PrivateDistanceResult>; 4] = [None, None, None, None];
            if wanted_v2 != 0 {
                pub_dead = compute_public_dead_counts(&kyoku);
                let mut need_dp_mask = wanted_v2;
                if include_oracle {
                    for s in 0..p_cnt {
                        if (wanted_v2 & (1u8 << s)) != 0 {
                            for rel in 1..p_cnt {
                                need_dp_mask |= 1u8 << ((s + rel) % p_cnt);
                            }
                        }
                    }
                }
                for s in 0..p_cnt {
                    if (need_dp_mask & (1u8 << s)) != 0 {
                        seat_dps[s] = Some(compute_private_distances_public_capped(
                            &kyoku.players[s].hand.counts,
                            &kyoku.players[s].melds,
                            &pub_dead,
                            kyoku.seat_wind(s as u8),
                            kyoku.round_wind,
                        ));
                    }
                }
            }

            let mut chosen_v2: [Option<V2Action>; 4] = [None; 4];
            let mut chosen_v1: [Option<Action>; 4] = [None; 4];
            let mut tick_v2_masks: [Option<V2LegalMask>; 4] = [None; 4];
            let mut chosen_prios = [0u8; 4];
            let mut pushed_active = [false; 4];
            let mut tick_rec = V2TableTickRecord::default();

            for seat in 0..4u8 {
                let s = seat as usize;
                if stepper.has_pending_v2_frame(seat) {
                    let mask = stepper.pending_v2_legal_mask(&kyoku, seat);
                    tick_v2_masks[s] = Some(mask);
                    let is_forced = mask.is_forced();
                    let (act, old_lp) = if is_forced {
                        (mask.first_action().expect("forced V2 action"), 0.0)
                    } else {
                        let raw_u16 = act_slice[act_cursor];
                        act_cursor += 1;
                        let a =
                            V2Action::new(raw_u16).expect("verified V2Action in compact hanchan");
                        let lp = lp_slice[lp_cursor];
                        lp_cursor += 1;
                        (a, lp)
                    };
                    chosen_prios[s] = janri_core::v2_action_claim_priority(act);

                    if (active_mask & (1u8 << s)) != 0 {
                        let f_idx = seat_frames_vec[s].len();
                        tick_rec.seat_frames[s] = Some(V2TickSeatFrameRef {
                            frame_idx: f_idx,
                            is_forced,
                            actor_overridden: false,
                        });
                        pushed_active[s] = true;

                        let mut obs = V2EntityObs::default();
                        encode_v2_entity_obs_with_dp_into(
                            &kyoku,
                            seat,
                            V2RewardCond::from_rules(&self.rules),
                            self.seat_alpha(s),
                            awaiting_dmk,
                            seat_dps[s].as_ref(),
                            &mut obs,
                        );
                        let ora_obs = if include_oracle {
                            let view = V2OracleHandsView::from_kyoku_with_dead_counts(
                                &kyoku, seat, pub_dead,
                            );
                            if p_cnt == 3 {
                                let d0 = seat_dps[(s + 1) % 3]
                                    .as_ref()
                                    .expect("precomputed Sanma opp0 DP");
                                let d1 = seat_dps[(s + 2) % 3]
                                    .as_ref()
                                    .expect("precomputed Sanma opp1 DP");
                                Some(Box::new(V2OracleObs::encode_with_dp(view, &[d0, d1])))
                            } else {
                                let d0 = seat_dps[(s + 1) % 4]
                                    .as_ref()
                                    .expect("precomputed 4P opp0 DP");
                                let d1 = seat_dps[(s + 2) % 4]
                                    .as_ref()
                                    .expect("precomputed 4P opp1 DP");
                                let d2 = seat_dps[(s + 3) % 4]
                                    .as_ref()
                                    .expect("precomputed 4P opp2 DP");
                                Some(Box::new(V2OracleObs::encode_with_dp(view, &[d0, d1, d2])))
                            }
                        } else {
                            None
                        };
                        let (aux_wait, aux_own, aux_danger) = if include_aux {
                            extract_v2_aux_targets(&kyoku, seat)
                        } else {
                            (
                                [[0.0f32; NUM_TILE_TOKENS]; 3],
                                [[0.0f32; NUM_TILE_TOKENS]; 3],
                                [[0.0f32; NUM_TILE_TOKENS]; 3],
                            )
                        };
                        seat_frames_vec[s].push(V2FrameRecord {
                            obs,
                            ora_obs,
                            legal_mask: mask,
                            executed_action: act,
                            is_forced,
                            actor_overridden: false,
                            worker_old_log_prob: old_lp,
                            aux_wait,
                            aux_own,
                            aux_danger,
                            teacher_policy_probs: None,
                        });
                    }
                    chosen_v2[s] = Some(act);
                } else if stepper.has_pending_v1_action(seat) {
                    let mask = kyoku.legal_actions(seat);
                    let act = if mask.is_forced() {
                        mask.first_action().expect("forced V1 action")
                    } else {
                        let raw_u16 = act_slice[act_cursor];
                        act_cursor += 1;
                        Action(raw_u16 as u8)
                    };
                    chosen_prios[s] = janri_core::v1_action_claim_priority(act);
                    chosen_v1[s] = Some(act);
                }
            }

            if !awaiting_dmk && matches!(kyoku.phase, DecisionPhase::Claim { .. }) {
                let overridden = janri_core::compute_v2_claim_overridden_seats(
                    &kyoku,
                    &tick_v2_masks,
                    &chosen_prios,
                    false,
                );
                for s in 0..p_cnt {
                    if overridden[s] {
                        if let Some(ref mut fref) = tick_rec.seat_frames[s] {
                            fref.actor_overridden = true;
                        }
                        if pushed_active[s]
                            && let Some(last_fr) = seat_frames_vec[s].last_mut()
                        {
                            last_fr.actor_overridden = true;
                        }
                    }
                }
            }

            if let Some(ref mut t_vec) = ticks_opt
                && tick_rec.seat_frames.iter().any(Option::is_some)
            {
                t_vec.push(tick_rec);
            }

            apply_stepper_tick_actions(&mut stepper, &mut kyoku, &chosen_v2, &chosen_v1)
                .expect("verified V2CompactHanchanReplay action stream");
        }

        debug_assert_eq!(act_cursor, act_slice.len());
        debug_assert_eq!(lp_cursor, lp_slice.len());

        let post_tbl = self
            .kyokus
            .get(kyoku_idx + 1)
            .map(|nk| nk.start_table_obs_4seat);

        let records: [Option<V2KyokuRecord>; 4] = std::array::from_fn(|s| {
            if (active_mask & (1u8 << s)) == 0 {
                return None;
            }
            let frames = std::mem::take(&mut seat_frames_vec[s]);
            debug_assert_eq!(frames.len(), tk.seat_frame_counts[s] as usize);
            let rel_g20 = rotate_abs_g20_to_rel(&self.terminal_v5_all, s as u8, p_cnt);
            Some(V2KyokuRecord {
                game_id: self.game_id,
                seat: s as u8,
                kyoku_seq: tk.kyoku_seq,
                alpha: self.seat_alpha(s),
                rank_weights: self.rules.rank_weights,
                cond: V2RewardCond::from_rules(&self.rules),
                start_table_obs: tk.start_table_obs_4seat[s],
                post_kyoku_table_obs_4seat: post_tbl,
                terminal_v5: rel_g20[0],
                terminal_g20_rel: rel_g20,
                ending_class: tk.ending_classes[s],
                frames,
            })
        });

        (ticks_opt, records)
    }

    /// Materialize the whole table (`0..P` active seats + dummy empty records for `s >= P`) and
    /// synchronous `ticks` for kyoku `kyoku_idx`, deduplicating DP to `1` call per active seat per tick.
    pub fn materialize_table_kyoku(
        &self,
        kyoku_idx: usize,
        include_oracle: bool,
        include_aux: bool,
    ) -> MaterializedV2TableKyoku {
        let p_cnt = self.rules.active_players();
        let tk = &self.kyokus[kyoku_idx];
        let post_tbl = self
            .kyokus
            .get(kyoku_idx + 1)
            .map(|nk| nk.start_table_obs_4seat);
        let mask = (1u8 << p_cnt) - 1;
        let (ticks_opt, mut opt_recs) = self.materialize_selected_seats_kyoku(
            kyoku_idx,
            mask,
            true,
            include_oracle,
            include_aux,
        );
        let seat_kyokus = std::array::from_fn(|s| {
            opt_recs[s].take().unwrap_or_else(|| V2KyokuRecord {
                game_id: self.game_id,
                seat: s as u8,
                kyoku_seq: tk.kyoku_seq,
                alpha: V2_DEFAULT_EVAL_ALPHA,
                rank_weights: self.rules.rank_weights,
                cond: V2RewardCond::from_rules(&self.rules),
                start_table_obs: [0.0; TABLE_OBS_DIM],
                post_kyoku_table_obs_4seat: post_tbl,
                terminal_v5: [0.0; 5],
                terminal_g20_rel: [[0.0; 5]; 4],
                ending_class: 7,
                frames: Vec::new(),
            })
        });
        MaterializedV2TableKyoku {
            kyoku_idx,
            seat_kyokus,
            ticks: ticks_opt.unwrap_or_default(),
        }
    }

    /// Materialize a single seat's `V2KyokuRecord` for kyoku `kyoku_idx`.
    pub fn materialize_single_seat_kyoku(
        &self,
        kyoku_idx: usize,
        seat: u8,
        include_oracle: bool,
        include_aux: bool,
    ) -> V2KyokuRecord {
        let (_, mut opt_recs) = self.materialize_selected_seats_kyoku(
            kyoku_idx,
            1u8 << seat,
            false,
            include_oracle,
            include_aux,
        );
        opt_recs[seat as usize]
            .take()
            .expect("requested active seat in materialize_single_seat_kyoku")
    }
}

/// Lightweight single-seat kyoku handle referencing a shared [`V2CompactHanchanReplay`].
#[derive(Clone, Debug)]
pub struct V2CompactSeatKyoku {
    pub hanchan: Arc<V2CompactHanchanReplay>,
    pub kyoku_idx: u16,
    pub collect_oracle_obs: bool,
    pub game_id: u64,
    pub seat: u8,
    pub kyoku_seq: u16,
    pub frame_count: u16,
    pub active_frame_count: u16,
    pub alpha: f32,
    pub rank_weights: RankWeights,
    pub cond: V2RewardCond,
    pub start_table_obs: [f32; TABLE_OBS_DIM],
    pub post_kyoku_table_obs_4seat: Option<Box<[[f32; TABLE_OBS_DIM]; 4]>>,
    pub terminal_v5: [f32; 5],
    pub terminal_g20_rel: [[f32; 5]; 4],
    pub ending_class: u8,
}

impl V2CompactSeatKyoku {
    /// Deterministically reconstruct this learner seat's full [`V2KyokuRecord`] (`V2EntityObs` +
    /// `V2OracleObs` + `AuxHidden` targets) on CPU.
    pub fn materialize(&self) -> V2KyokuRecord {
        self.hanchan.materialize_single_seat_kyoku(
            self.kyoku_idx as usize,
            self.seat,
            self.collect_oracle_obs,
            true,
        )
    }
}

pub(crate) struct CompletedV2CompactSeatEpisode {
    pub(crate) game_id: u64,
    pub(crate) seat: u8,
    pub(crate) rank_weights: RankWeights,
    pub(crate) final_rank: u8,
    pub(crate) final_utility: f32,
    pub(crate) kyokus: Vec<V2CompactSeatKyoku>,
}

pub(crate) struct CompletedV2CompactGameOutcome {
    pub(crate) hanchan: Arc<V2CompactHanchanReplay>,
    pub(crate) episodes: Vec<CompletedV2CompactSeatEpisode>,
    pub(crate) kyokus_completed: usize,
    pub(crate) opp_indices: [Option<usize>; 4],
    pub(crate) is_learner: [bool; 4],
    pub(crate) final_ranks: [u8; 4],
}

impl CompletedV2CompactGameOutcome {
    pub(crate) fn into_materialized(self) -> CompletedV2GameOutcome {
        let episodes = self
            .episodes
            .into_iter()
            .map(|ep| V2PlayerEpisode {
                game_id: ep.game_id,
                seat: ep.seat,
                rank_weights: ep.rank_weights,
                final_rank: ep.final_rank,
                final_utility: ep.final_utility,
                kyokus: ep
                    .kyokus
                    .iter()
                    .map(V2CompactSeatKyoku::materialize)
                    .collect(),
            })
            .collect();
        CompletedV2GameOutcome {
            episodes,
            kyokus_completed: self.kyokus_completed,
        }
    }
}

pub(crate) struct CompletedV2GameOutcome {
    pub(crate) episodes: Vec<V2PlayerEpisode>,
    pub(crate) kyokus_completed: usize,
}

pub(crate) struct DeterministicV2TableSetup {
    pub(crate) game_id: u64,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) wall_seed: u64,
    pub(crate) rank_weights: RankWeights,
    pub(crate) cond: V2RewardCond,
    pub(crate) opp_indices: [Option<usize>; 4],
    pub(crate) is_learner: [bool; 4],
    pub(crate) game: GameState,
    pub(crate) table_alpha: f32,
}

pub(crate) fn setup_v2_table_deterministic(
    game_idx: usize,
    cfg: &V2SelfPlayConfig,
    sample_opps: impl FnOnce(&mut ChaCha8Rng) -> ([Option<usize>; 4], [bool; 4]),
) -> DeterministicV2TableSetup {
    let game_id = cfg.base_seed.wrapping_add(game_idx as u64);
    let rng_seed = cfg
        .base_seed
        .wrapping_add((game_idx as u64).wrapping_mul(GOLDEN_GAMMA));
    let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);

    let rules = cfg.ruleset_mix.sample_ruleset(&mut rng);
    let rank_weights = rules.rank_weights;
    let cond = V2RewardCond::from_rules(&rules);
    let (opp_indices, is_learner) = sample_opps(&mut rng);
    let wall_seed = rng.random::<u64>();
    let table_alpha = cfg.sample_table_alpha(&mut rng);
    let game = GameState::new(rules, wall_seed);

    DeterministicV2TableSetup {
        game_id,
        rng,
        wall_seed,
        rank_weights,
        cond,
        opp_indices,
        is_learner,
        game,
        table_alpha,
    }
}

/// Submit all chosen V2 & V1 actions for a single `V2TableStepper` tick in protocol-safe order:
/// passive non-actor `MeldDiscard` / `Daiminkan` `NOOP` V2 actions FIRST, followed by active V2
/// actions, followed by any V1 actions.
pub fn apply_stepper_tick_actions(
    stepper: &mut V2TableStepper,
    kyoku: &mut KyokuState,
    v2_actions: &[Option<V2Action>; 4],
    v1_actions: &[Option<Action>; 4],
) -> Result<()> {
    let initial_v2_pending = stepper.pending_v2_frames_mask();
    let initial_v1_pending = stepper.pending_v1_actions_mask();
    let initial_dmk = stepper.is_awaiting_daiminkan_noop();
    let meld_caller = match kyoku.phase {
        DecisionPhase::MeldDiscard { actor } => Some(actor),
        _ => None,
    };

    let mut rem_v2 = *v2_actions;
    let mut rem_v1 = *v1_actions;

    // Pass 1: passive V2 NOOP frames (e.g. non-caller seats during MeldDiscard or Daiminkan)
    for seat in 0..4u8 {
        let s = seat as usize;
        if (initial_v2_pending & (1u8 << seat)) != 0
            && (initial_dmk || (meld_caller.is_some() && meld_caller != Some(seat)))
            && let Some(act) = rem_v2[s].take()
            && !stepper.submit_v2_action(kyoku, seat, act)
        {
            bail!(
                "V2TableStepper rejected passive V2 action {:?} for seat {} in phase {:?}",
                act,
                seat,
                kyoku.phase
            );
        }
    }

    // Pass 2: active / remaining V2 actions from this tick ONLY (`rem_v2[s].take()`)
    for seat in 0..4u8 {
        let s = seat as usize;
        if (initial_v2_pending & (1u8 << seat)) != 0
            && let Some(act) = rem_v2[s].take()
            && !stepper.submit_v2_action(kyoku, seat, act)
        {
            bail!(
                "V2TableStepper rejected V2 action {:?} for seat {} in phase {:?}",
                act,
                seat,
                kyoku.phase
            );
        }
    }

    // Pass 3: V1 actions from this tick ONLY (on cross-generation tables)
    for seat in 0..4u8 {
        let s = seat as usize;
        if (initial_v1_pending & (1u8 << seat)) != 0
            && let Some(act) = rem_v1[s].take()
            && !stepper.submit_v1_action(kyoku, seat, act)
        {
            bail!(
                "V2TableStepper rejected V1 action {:?} for seat {} in phase {:?}",
                act,
                seat,
                kyoku.phase
            );
        }
    }

    Ok(())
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
        let outs = eng.v2_pool_forward_batch(&rslots, true, &frames, None, &masks, &conds);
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
pub(crate) fn replay_compact_v2_self_play_game_hanchan(
    pkt: &CompactV2SelfPlayGame,
    league_spec: Option<&LeagueSamplingSpec>,
    opp_is_v2: Option<&[bool]>,
    cfg: &V2SelfPlayConfig,
) -> Result<Arc<V2CompactHanchanReplay>> {
    let num_players = cfg.ruleset_mix.num_players();
    let default_learners = if num_players == 3 {
        [true, true, true, false]
    } else {
        [true; 4]
    };
    let setup = setup_v2_table_deterministic(pkt.game_idx as usize, cfg, |rng| match league_spec {
        Some(spec) => spec.sample_table_opponents_for_players(num_players, rng),
        None => ([None; 4], default_learners),
    });
    if setup.wall_seed != pkt.wall_seed {
        bail!(
            "CompactV2SelfPlayGame wall_seed mismatch on game_idx={}: expected {}, got {}",
            pkt.game_idx,
            setup.wall_seed,
            pkt.wall_seed
        );
    }
    if (setup.table_alpha - pkt.table_alpha).abs() > 1e-6 {
        bail!(
            "CompactV2SelfPlayGame table_alpha mismatch on game_idx={}: expected {}, got {}",
            pkt.game_idx,
            setup.table_alpha,
            pkt.table_alpha
        );
    }
    for r in 0..4 {
        if (setup.game.rules.rank_weights.0[r] - pkt.rank_weights[r]).abs() > 1e-4 {
            bail!(
                "CompactV2SelfPlayGame rank_weights mismatch on game_idx={}: expected {:?}, got {:?}",
                pkt.game_idx,
                setup.game.rules.rank_weights.0,
                pkt.rank_weights
            );
        }
    }

    if (setup.game.rules.point_bonus_per_10k - pkt.point_bonus_per_10k).abs() > 1e-5 {
        bail!(
            "CompactV2SelfPlayGame point_bonus_per_10k mismatch on game_idx={}: expected {}, got {}",
            pkt.game_idx,
            setup.game.rules.point_bonus_per_10k,
            pkt.point_bonus_per_10k
        );
    }

    let p_cnt = setup.game.rules.active_players();
    let p_u8 = setup.game.rules.num_players;
    let is_v2_seat: [bool; 4] = std::array::from_fn(|s| {
        if s >= p_cnt {
            false
        } else if setup.is_learner[s] {
            true
        } else if let (Some(flags), Some(e_idx)) = (opp_is_v2, setup.opp_indices[s]) {
            flags.get(e_idx).copied().unwrap_or(true)
        } else {
            true
        }
    });

    let mut game = setup.game;
    let wire_rw = janri_core::RankWeights(pkt.rank_weights);
    game.rules.rank_weights = wire_rw;
    game.rules.point_bonus_per_10k = pkt.point_bonus_per_10k;
    game.kyoku.rules.rank_weights = wire_rw;
    game.kyoku.rules.point_bonus_per_10k = pkt.point_bonus_per_10k;
    let mut stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
    let mut kyoku_idx_cursor = 0usize;
    let mut act_cursor = 0usize;
    let mut lp_cursor = 0usize;

    let mut table_kyokus: Vec<V2CompactTableKyoku> = Vec::with_capacity(14);
    let mut cur_start_tbl: [[f32; TABLE_OBS_DIM]; 4] = std::array::from_fn(|s| {
        if s < p_cnt {
            encode_table_obs(
                &game.rules,
                game.round_number / p_u8,
                game.round_number % p_u8,
                game.honba,
                game.kyotaku,
                game.scores,
                s as u8,
            )
        } else {
            [0.0; TABLE_OBS_DIM]
        }
    });

    let mut safety_ticks = 0usize;
    while !game.is_game_over {
        let pre_kyoku_counter = game.kyoku_counter;
        let pre_round_number = game.round_number;
        let pre_honba = game.honba;
        let pre_kyotaku = game.kyotaku;
        let pre_scores = game.scores;
        let pre_table_history = game.table_history;
        let kyoku_act_start = act_cursor;
        let kyoku_lp_start = lp_cursor;
        let mut seat_frame_counts = [0u16; 4];
        let mut seat_active_counts = [0u16; 4];

        while game.kyoku.phase != DecisionPhase::Finished
            || stepper.pending_v2_frames_mask() != 0
            || stepper.pending_v1_actions_mask() != 0
        {
            safety_ticks += 1;
            if safety_ticks > MAX_TICKS_PER_V2_GAME {
                bail!("replay_compact_v2_self_play_game exceeded {MAX_TICKS_PER_V2_GAME} ticks");
            }

            let mut chosen_v2: [Option<V2Action>; 4] = [None; 4];
            let mut chosen_v1: [Option<Action>; 4] = [None; 4];

            for seat in 0..4u8 {
                let s = seat as usize;
                if stepper.has_pending_v2_frame(seat) {
                    let mask = stepper.pending_v2_legal_mask(&game.kyoku, seat);
                    let is_forced = mask.is_forced();
                    let act = if is_forced {
                        mask.first_action().expect("forced V2 action")
                    } else {
                        if act_cursor >= pkt.non_forced_actions.len() {
                            bail!(
                                "CompactV2SelfPlayGame truncated non_forced_actions at {act_cursor}"
                            );
                        }
                        let raw_u16 = pkt.non_forced_actions[act_cursor];
                        act_cursor += 1;
                        let Some(a) = V2Action::new(raw_u16) else {
                            bail!("CompactV2SelfPlayGame invalid V2Action({raw_u16})");
                        };
                        if !mask.contains(a) {
                            bail!(
                                "CompactV2SelfPlayGame illegal V2Action {:?} for seat {} in phase {:?}",
                                a,
                                seat,
                                game.kyoku.phase
                            );
                        }
                        if lp_cursor >= pkt.beh_log_probs.len() {
                            bail!("CompactV2SelfPlayGame truncated beh_log_probs at {lp_cursor}");
                        }
                        lp_cursor += 1;
                        a
                    };

                    seat_frame_counts[s] = seat_frame_counts[s].saturating_add(1);
                    if !is_forced {
                        seat_active_counts[s] = seat_active_counts[s].saturating_add(1);
                    }
                    chosen_v2[s] = Some(act);
                } else if stepper.has_pending_v1_action(seat) {
                    let mask = game.kyoku.legal_actions(seat);
                    let act = if mask.is_forced() {
                        mask.first_action().expect("forced V1 action")
                    } else {
                        if act_cursor >= pkt.non_forced_actions.len() {
                            bail!(
                                "CompactV2SelfPlayGame truncated non_forced_actions (V1 seat) at {act_cursor}"
                            );
                        }
                        let raw_u16 = pkt.non_forced_actions[act_cursor];
                        act_cursor += 1;
                        if raw_u16 as usize >= NUM_ACTIONS {
                            bail!("CompactV2SelfPlayGame V1 action {raw_u16} >= {NUM_ACTIONS}");
                        }
                        let a = Action(raw_u16 as u8);
                        if !mask.contains(a) {
                            bail!(
                                "CompactV2SelfPlayGame illegal V1 Action {:?} for seat {}",
                                a,
                                seat
                            );
                        }
                        a
                    };
                    chosen_v1[s] = Some(act);
                }
            }

            apply_stepper_tick_actions(&mut stepper, &mut game.kyoku, &chosen_v2, &chosen_v1)?;
        }

        let outcome = game
            .kyoku
            .outcome
            .clone()
            .ok_or_else(|| anyhow::anyhow!("finished V2 kyoku missing outcome"))?;
        let finished_kyoku_seq = kyoku_idx_cursor as u16;
        let ending_classes: [u8; 4] = std::array::from_fn(|s| {
            if s < p_cnt {
                classify_v2_kyoku_ending(&outcome, s as u8)
            } else {
                7
            }
        });

        // Unconditionally retain EVERY occurred table kyoku `m` (even with `0`-frame idle seats)!
        table_kyokus.push(V2CompactTableKyoku {
            kyoku_seq: finished_kyoku_seq,
            kyoku_counter: pre_kyoku_counter,
            round_number: pre_round_number,
            honba: pre_honba,
            kyotaku: pre_kyotaku,
            scores: pre_scores,
            table_history: pre_table_history,
            start_table_obs_4seat: cur_start_tbl,
            seat_frame_counts,
            seat_active_counts,
            ending_classes,
            act_start: kyoku_act_start as u32,
            act_end: act_cursor as u32,
            lp_start: kyoku_lp_start as u32,
            lp_end: lp_cursor as u32,
        });

        game.advance_after_kyoku();

        if !game.is_game_over {
            kyoku_idx_cursor += 1;
            cur_start_tbl = std::array::from_fn(|s| {
                if s < p_cnt {
                    encode_table_obs(
                        &game.rules,
                        game.round_number / p_u8,
                        game.round_number % p_u8,
                        game.honba,
                        game.kyotaku,
                        game.scores,
                        s as u8,
                    )
                } else {
                    [0.0; TABLE_OBS_DIM]
                }
            });
            stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
        }
    }

    if act_cursor != pkt.non_forced_actions.len() || lp_cursor != pkt.beh_log_probs.len() {
        bail!(
            "CompactV2SelfPlayGame trailing unused records: acts {act_cursor}/{}, lps {lp_cursor}/{}",
            pkt.non_forced_actions.len(),
            pkt.beh_log_probs.len()
        );
    }

    let final_ranks = game
        .final_ranks
        .ok_or_else(|| anyhow::anyhow!("completed V2 game missing final_ranks"))?;
    let final_utilities = game
        .final_utilities
        .ok_or_else(|| anyhow::anyhow!("completed V2 game missing final_utilities"))?;
    // Pure 5-column terminal outcome (zero double-counting: cols 0..4 pure rank offsets, col 4 score delta / 10k).
    let terminal_v5_all = compute_terminal_v5(&game.rules, game.scores, game.kyotaku);

    Ok(Arc::new(V2CompactHanchanReplay {
        game_id: setup.game_id,
        rules: game.rules,
        wall_seed: game.seed,
        table_alpha: pkt.table_alpha,
        is_v2_seat,
        is_learner: setup.is_learner,
        opp_indices: setup.opp_indices,
        final_ranks,
        final_utilities,
        terminal_v5_all,
        kyokus: table_kyokus.into_boxed_slice(),
        non_forced_actions: pkt.non_forced_actions.clone().into_boxed_slice(),
        beh_log_probs: pkt.beh_log_probs.clone().into_boxed_slice(),
    }))
}

pub(crate) fn hanchan_to_compact_game_outcome(
    hanchan: Arc<V2CompactHanchanReplay>,
    collect_oracle_obs: bool,
) -> CompletedV2CompactGameOutcome {
    let p_cnt = hanchan.rules.active_players();
    let kyokus_completed = hanchan.kyokus.len();
    let mut episodes = Vec::with_capacity(p_cnt);
    let cond = V2RewardCond::from_rules(&hanchan.rules);

    for s in 0..p_cnt {
        if !hanchan.is_learner[s] || !hanchan.is_v2_seat[s] {
            continue;
        }
        let rel_g20 = rotate_abs_g20_to_rel(&hanchan.terminal_v5_all, s as u8, p_cnt);
        let mut kyokus = Vec::with_capacity(kyokus_completed);
        for (m, tk) in hanchan.kyokus.iter().enumerate() {
            if tk.seat_frame_counts[s] == 0 {
                continue;
            }
            let next_tbl = hanchan
                .kyokus
                .get(m + 1)
                .map(|nk| Box::new(nk.start_table_obs_4seat));
            kyokus.push(V2CompactSeatKyoku {
                hanchan: Arc::clone(&hanchan),
                kyoku_idx: m as u16,
                collect_oracle_obs,
                game_id: hanchan.game_id,
                seat: s as u8,
                kyoku_seq: tk.kyoku_seq,
                frame_count: tk.seat_frame_counts[s],
                active_frame_count: tk.seat_active_counts[s],
                alpha: hanchan.seat_alpha(s),
                rank_weights: hanchan.rules.rank_weights,
                cond,
                start_table_obs: tk.start_table_obs_4seat[s],
                post_kyoku_table_obs_4seat: next_tbl,
                terminal_v5: rel_g20[0],
                terminal_g20_rel: rel_g20,
                ending_class: tk.ending_classes[s],
            });
        }
        episodes.push(CompletedV2CompactSeatEpisode {
            game_id: hanchan.game_id,
            seat: s as u8,
            rank_weights: hanchan.rules.rank_weights,
            final_rank: hanchan.final_ranks[s],
            final_utility: hanchan.final_utilities[s],
            kyokus,
        });
    }

    let opp_indices = hanchan.opp_indices;
    let is_learner = hanchan.is_learner;
    let final_ranks = hanchan.final_ranks;

    CompletedV2CompactGameOutcome {
        hanchan,
        episodes,
        kyokus_completed,
        opp_indices,
        is_learner,
        final_ranks,
    }
}

pub(crate) fn replay_compact_v2_self_play_game_compact(
    pkt: &CompactV2SelfPlayGame,
    league_spec: Option<&LeagueSamplingSpec>,
    opp_is_v2: Option<&[bool]>,
    cfg: &V2SelfPlayConfig,
) -> Result<CompletedV2CompactGameOutcome> {
    let hanchan = replay_compact_v2_self_play_game_hanchan(pkt, league_spec, opp_is_v2, cfg)?;
    Ok(hanchan_to_compact_game_outcome(
        hanchan,
        cfg.collect_oracle_obs,
    ))
}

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

pub(crate) fn aggregate_v2_compact_self_play_outcomes(
    outcomes: Vec<CompletedV2CompactGameOutcome>,
) -> (Vec<V2CompactSeatKyoku>, SelfPlayStats) {
    let games_completed = outcomes.len();
    let mut kyokus_completed = 0usize;
    let mut total_steps = 0usize;
    let mut active_steps = 0usize;
    let mut learner_rank_counts = [0usize; 4];
    let mut util_sum = 0.0f64;
    let mut ep_count = 0usize;
    let mut compact_kyokus = Vec::with_capacity(games_completed * 36);

    for out in outcomes {
        kyokus_completed += out.kyokus_completed;
        for ep in out.episodes {
            for ky in &ep.kyokus {
                total_steps += ky.frame_count as usize;
                active_steps += ky.active_frame_count as usize;
            }
            learner_rank_counts[(ep.final_rank as usize).min(3)] += 1;
            util_sum += ep.final_utility as f64;
            ep_count += 1;
            compact_kyokus.extend(ep.kyokus);
        }
    }
    let forced_steps = total_steps.saturating_sub(active_steps);
    let mean_learner_utility = if ep_count == 0 {
        0.0
    } else {
        (util_sum / (ep_count as f64)) as f32
    };

    (
        compact_kyokus,
        SelfPlayStats {
            games_completed,
            kyokus_completed,
            total_steps,
            active_steps,
            micro_followup_steps: 0,
            forced_steps,
            mean_learner_utility,
            learner_rank_counts,
        },
    )
}

pub(crate) fn aggregate_v2_self_play_outcomes(
    outcomes: Vec<CompletedV2GameOutcome>,
) -> (Vec<V2PlayerEpisode>, SelfPlayStats) {
    let games_completed = outcomes.len();
    let mut kyokus_completed = 0usize;
    let mut total_steps = 0usize;
    let mut active_steps = 0usize;
    let mut learner_rank_counts = [0usize; 4];
    let mut util_sum = 0.0f64;
    let mut episodes = Vec::with_capacity(games_completed * 4);

    for out in outcomes {
        kyokus_completed += out.kyokus_completed;
        for ep in out.episodes {
            let tf = ep.total_frames();
            let af = ep.active_frames();
            total_steps += tf;
            active_steps += af;
            learner_rank_counts[(ep.final_rank as usize).min(3)] += 1;
            util_sum += ep.final_utility as f64;
            episodes.push(ep);
        }
    }
    let forced_steps = total_steps.saturating_sub(active_steps);
    let mean_learner_utility = if episodes.is_empty() {
        0.0
    } else {
        (util_sum / (episodes.len() as f64)) as f32
    };

    (
        episodes,
        SelfPlayStats {
            games_completed,
            kyokus_completed,
            total_steps,
            active_steps,
            micro_followup_steps: 0,
            forced_steps,
            mean_learner_utility,
            learner_rank_counts,
        },
    )
}

pub(crate) fn collect_local_v2_compact_outcomes_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<Vec<CompletedV2CompactGameOutcome>> {
    let total_games = cfg.num_games;
    if total_games == 0 {
        return Ok(Vec::new());
    }

    let league_spec = league
        .as_ref()
        .map(|lg| lg.build_sampling_spec(|_| String::new()));
    let opp_engines: Vec<Arc<InferenceEngine>> = league
        .as_ref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| Arc::clone(e.client.engine()))
                .collect()
        })
        .unwrap_or_default();
    let opp_is_v2: Vec<bool> = opp_engines
        .iter()
        .map(|e| e.generation() == ModelGeneration::V2)
        .collect();

    let num_players = cfg.ruleset_mix.num_players();
    let default_learners = if num_players == 3 {
        [true, true, true, false]
    } else {
        [true; 4]
    };
    let max_slots = total_games.min(
        cfg.max_concurrent_tables
            .clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES),
    );
    let mut ring_pool = V2MultiEngineRingPool::new();
    let mut slots: Vec<Option<ActiveV2RolloutSlot>> = (0..max_slots).map(|_| None).collect();
    let mut next_game_idx = 0usize;
    let mut active_count = 0usize;
    let mut compact_games: Vec<CompactV2SelfPlayGame> = Vec::with_capacity(total_games);

    loop {
        for s_opt in &mut slots {
            if s_opt.is_none() && next_game_idx < total_games {
                let g_idx = next_game_idx as u32;
                next_game_idx += 1;
                *s_opt = Some(ActiveV2RolloutSlot::new(
                    0,
                    0,
                    0,
                    0,
                    g_idx,
                    cfg,
                    learner_eng,
                    |idx| opp_engines.get(idx).cloned(),
                    |rng| match league_spec.as_ref() {
                        Some(spec) => spec.sample_table_opponents_for_players(num_players, rng),
                        None => ([None; 4], default_learners),
                    },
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

    compact_games.sort_by_key(|p| p.game_idx);
    let outcomes: Vec<CompletedV2CompactGameOutcome> = compact_games
        .par_iter()
        .map(|pkt| {
            replay_compact_v2_self_play_game_compact(
                pkt,
                league_spec.as_ref(),
                Some(&opp_is_v2),
                cfg,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    if let Some(lg) = league.as_mut() {
        for out in &outcomes {
            lg.record_game_outcome_for_players(
                num_players,
                &out.opp_indices,
                &out.is_learner,
                out.final_ranks,
            );
        }
    }

    Ok(outcomes)
}

/// Run `cfg.num_games` local `Janri v2` self-play games returning compact whole-Hanchan
/// [`Arc<V2CompactHanchanReplay>`] trajectories (`~6-12 KB/game`, retaining every occurred table kyoku).
pub fn run_v2_self_play_compact_hanchans_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    let outcomes = collect_local_v2_compact_outcomes_updating_league(learner_eng, league, cfg)?;
    let hanchans: Vec<Arc<V2CompactHanchanReplay>> =
        outcomes.into_iter().map(|o| o.hanchan).collect();
    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}

/// Run `cfg.num_games` local `Janri v2` self-play games returning ultra-compact (`~480 B/kyoku`)
/// [`V2CompactSeatKyoku`] handles for zero-RAM-bloat on-the-fly microbatch replay.
pub fn run_v2_self_play_compact_kyokus_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<V2CompactSeatKyoku>, SelfPlayStats)> {
    let outcomes = collect_local_v2_compact_outcomes_updating_league(learner_eng, league, cfg)?;
    Ok(aggregate_v2_compact_self_play_outcomes(outcomes))
}

/// Run `cfg.num_games` local `Janri v2` self-play games using stateful `RingHistory` pool batching,
/// updating `league` Elo/winrates if provided.
pub fn run_v2_self_play_games_updating_league(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<V2PlayerEpisode>, SelfPlayStats)> {
    let compact_outcomes =
        collect_local_v2_compact_outcomes_updating_league(learner_eng, league, cfg)?;
    let outcomes: Vec<CompletedV2GameOutcome> = compact_outcomes
        .into_par_iter()
        .map(CompletedV2CompactGameOutcome::into_materialized)
        .collect();
    Ok(aggregate_v2_self_play_outcomes(outcomes))
}

// ============================================================================
// Online `Teacher (V1 46-action janri_v1_ppo) -> FTT-Student (684-action)`
// Sequence Distillation Generator
// ============================================================================

/// Map a `Janri v1` Teacher's 46-action policy distribution (`teacher_out.probs`) onto a `684`-action
/// `V2LegalMask`, assigning **symmetric `50% / 50%` probability priors** whenever both `Tedashi` and
/// `Tsumogiri` of the same `(tile, is_red)` are simultaneously legal, and querying `teacher` on the
/// cloned `ReachDiscard` / `KanSelect` micro-state when `Action::REACH` or multi-candidate `Action::KAN`
/// has non-zero probability!
pub fn map_v1_teacher_probs_to_v2_684(
    teacher: &InferenceEngine,
    kyoku: &KyokuState,
    seat: u8,
    rank_weights: RankWeights,
    v1_mask: LegalActionMask,
    v1_probs: &[f32; NUM_ACTIONS],
    v2_mask: V2LegalMask,
) -> [f32; NUM_V2_ACTIONS] {
    let mut target = [0.0f32; NUM_V2_ACTIONS];
    if v2_mask.is_empty() {
        return target;
    }
    if v2_mask.is_forced() {
        if let Some(only) = v2_mask.first_action() {
            target[only.index()] = 1.0;
        }
        return target;
    }

    let add_symmetric = |dst: &mut [f32; NUM_V2_ACTIONS], cands: &[V2Action], mass: f32| {
        if mass <= 0.0 {
            return;
        }
        let mut legal_cands = [V2Action::NOOP; 4];
        let mut cnt = 0usize;
        for &c in cands {
            if v2_mask.contains(c) {
                legal_cands[cnt] = c;
                cnt += 1;
            }
        }
        if cnt > 0 {
            let share = mass / (cnt as f32);
            for &c in &legal_cands[..cnt] {
                dst[c.index()] += share;
            }
        }
    };

    for act in v1_mask.iter() {
        let p = v1_probs[act.index()];
        if p <= 1e-9 {
            continue;
        }
        match act.0 {
            0..=33 => {
                let t = Tile34(act.0);
                add_symmetric(
                    &mut target,
                    &[
                        V2Action::from_tile_family(t, V2TileFamily::Tedashi),
                        V2Action::from_tile_family(t, V2TileFamily::Tsumogiri),
                    ],
                    p,
                );
            }
            34..=36 => {
                let suit = (act.0 - 34) as usize;
                let t = Tile34((suit * 9 + 4) as u8);
                add_symmetric(
                    &mut target,
                    &[
                        V2Action::from_tile_family(t, V2TileFamily::TedashiRed),
                        V2Action::from_tile_family(t, V2TileFamily::TsumogiriRed),
                    ],
                    p,
                );
            }
            37 => {
                // `Action::REACH`: query Teacher's conditional discard distribution on `ReachDiscard`!
                let mut ks_r = kyoku.clone();
                if ks_r.apply_action(seat, Action::REACH) {
                    let r_mask = ks_r.legal_actions(seat);
                    if !r_mask.is_empty() {
                        let r_obs = PublicObs::encode(&ks_r, seat);
                        let r_out = teacher.forward_single(
                            &r_obs,
                            None,
                            r_mask,
                            rank_weights,
                            InferenceGatingConfig::default(),
                        );
                        for rd in r_mask.iter() {
                            let q = r_out.probs[rd.index()];
                            if q <= 1e-9 {
                                continue;
                            }
                            if rd.0 < 34 {
                                let t = Tile34(rd.0);
                                add_symmetric(
                                    &mut target,
                                    &[
                                        V2Action::from_tile_family(t, V2TileFamily::RiichiTedashi),
                                        V2Action::from_tile_family(
                                            t,
                                            V2TileFamily::RiichiTsumogiri,
                                        ),
                                    ],
                                    p * q,
                                );
                            } else if (34..=36).contains(&rd.0) {
                                let suit = (rd.0 - 34) as usize;
                                let t = Tile34((suit * 9 + 4) as u8);
                                add_symmetric(
                                    &mut target,
                                    &[
                                        V2Action::from_tile_family(
                                            t,
                                            V2TileFamily::RiichiTedashiRed,
                                        ),
                                        V2Action::from_tile_family(
                                            t,
                                            V2TileFamily::RiichiTsumogiriRed,
                                        ),
                                    ],
                                    p * q,
                                );
                            }
                        }
                    }
                }
            }
            38..=41 => {
                if let DecisionPhase::Claim { tile: ct, .. } = kyoku.phase {
                    let pair = match act {
                        Action::CHI_LOW => [
                            V2Action::from_tile_family(ct, V2TileFamily::ChiLow),
                            V2Action::from_tile_family(ct, V2TileFamily::ChiLowRed),
                        ],
                        Action::CHI_MID => [
                            V2Action::from_tile_family(ct, V2TileFamily::ChiMid),
                            V2Action::from_tile_family(ct, V2TileFamily::ChiMidRed),
                        ],
                        Action::CHI_HIGH => [
                            V2Action::from_tile_family(ct, V2TileFamily::ChiHigh),
                            V2Action::from_tile_family(ct, V2TileFamily::ChiHighRed),
                        ],
                        _ => [
                            V2Action::from_tile_family(ct, V2TileFamily::Pon),
                            V2Action::from_tile_family(ct, V2TileFamily::PonRed),
                        ],
                    };
                    add_symmetric(&mut target, &pair, p);
                }
            }
            42 => {
                // `Action::KAN`
                if let DecisionPhase::Claim { tile: ct, .. } = kyoku.phase {
                    add_symmetric(
                        &mut target,
                        &[V2Action::from_tile_family(ct, V2TileFamily::OpenKan)],
                        p,
                    );
                } else {
                    let mut kan_v2_cands = Vec::new();
                    for va in v2_mask.iter() {
                        if matches!(
                            va.decode(),
                            Some(V2DecodedAction::Tile {
                                family: V2TileFamily::Kan,
                                ..
                            })
                        ) {
                            kan_v2_cands.push(va);
                        }
                    }
                    if kan_v2_cands.len() == 1 {
                        target[kan_v2_cands[0].index()] += p;
                    } else if kan_v2_cands.len() >= 2 {
                        let mut ks_k = kyoku.clone();
                        if ks_k.apply_action(seat, Action::KAN) {
                            let k_mask = ks_k.legal_actions(seat);
                            let k_obs = PublicObs::encode(&ks_k, seat);
                            let k_out = teacher.forward_single(
                                &k_obs,
                                None,
                                k_mask,
                                rank_weights,
                                InferenceGatingConfig::default(),
                            );
                            for kd in k_mask.iter() {
                                if kd.0 < 34 {
                                    let va =
                                        V2Action::from_tile_family(Tile34(kd.0), V2TileFamily::Kan);
                                    if v2_mask.contains(va) {
                                        target[va.index()] += p * k_out.probs[kd.index()];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            43 => {
                // `Action::HORA` -> `Tsumo` or `Ron`
                for va in v2_mask.iter() {
                    if matches!(
                        va.decode(),
                        Some(V2DecodedAction::Tile {
                            family: V2TileFamily::Tsumo | V2TileFamily::Ron,
                            ..
                        })
                    ) {
                        target[va.index()] += p;
                        break;
                    }
                }
            }
            44 => {
                add_symmetric(&mut target, &[V2Action::KYUUSHU], p);
            }
            45 => {
                add_symmetric(&mut target, &[V2Action::PASS], p);
            }
            _ => {}
        }
    }

    let sum: f32 = v2_mask.iter().map(|a| target[a.index()]).sum();
    if sum > 1e-8 {
        let inv = 1.0 / sum;
        for a in v2_mask.iter() {
            target[a.index()] *= inv;
        }
    } else {
        let u = 1.0 / (v2_mask.count().max(1) as f32);
        for a in v2_mask.iter() {
            target[a.index()] = u;
        }
    }
    target
}

/// Generate `cfg.num_games` complete 4-seat Hanchan trajectories using a `Janri v1` Teacher
/// (`models/janri_v1_ppo.safetensors`) while emitting exact `Janri v2` `V2KyokuRecord` sequences
/// with mapped `684`-action Teacher distributions (`teacher_policy_probs`), `HandsOnlyOracleObs`,
/// `AuxHidden` targets, and terminal 4-rank outcomes for Online Sequence Distillation Warmup!
#[allow(clippy::needless_range_loop)]
pub fn generate_v1_teacher_distill_episodes(
    teacher: &InferenceEngine,
    cfg: &V2SelfPlayConfig,
) -> Result<(Vec<V2PlayerEpisode>, SelfPlayStats)> {
    assert_eq!(
        teacher.generation(),
        ModelGeneration::V1,
        "generate_v1_teacher_distill_episodes expects a ModelGeneration::V1 Teacher checkpoint"
    );
    let total_games = cfg.num_games;
    if total_games == 0 {
        return Ok((Vec::new(), SelfPlayStats::default()));
    }

    // Batched multi-table lockstep rollout on Teacher GPU/CPU (`<= 128` concurrent stateless V1 tables),
    // recording compact V2 actions + 684-dim Teacher targets directly!
    struct DistillSlot {
        setup: DeterministicV2TableSetup,
        stepper: V2TableStepper,
        table_alpha: f32,
        kyoku_seq: u16,
        cur_start_tbl: [[f32; TABLE_OBS_DIM]; 4],
        cur_frames: [Vec<V2FrameRecord>; 4],
        seat_kyokus: [Vec<V2KyokuRecord>; 4],
        kyokus_completed: usize,
        safety_ticks: usize,
    }

    let max_slots = total_games.min(128);
    let mut slots: Vec<Option<DistillSlot>> = (0..max_slots).map(|_| None).collect();
    let mut next_game_idx = 0usize;
    let mut active_count = 0usize;
    let mut outcomes: Vec<CompletedV2GameOutcome> = Vec::with_capacity(total_games);
    let gating = InferenceGatingConfig::default();

    loop {
        for s_opt in &mut slots {
            if s_opt.is_none() && next_game_idx < total_games {
                let g_idx = next_game_idx;
                next_game_idx += 1;
                let setup = setup_v2_table_deterministic(g_idx, cfg, |_| ([None; 4], [true; 4]));
                let stepper = V2TableStepper::new_all_v2(&setup.game.kyoku);
                let cur_start_tbl = std::array::from_fn(|s| {
                    encode_table_obs(
                        &setup.game.rules,
                        setup.game.round_number / 4,
                        setup.game.round_number % 4,
                        setup.game.honba,
                        setup.game.kyotaku,
                        setup.game.scores,
                        s as u8,
                    )
                });
                let table_alpha = setup.table_alpha;
                *s_opt = Some(DistillSlot {
                    setup,
                    stepper,
                    table_alpha,
                    kyoku_seq: 0,
                    cur_start_tbl,
                    cur_frames: Default::default(),
                    seat_kyokus: Default::default(),
                    kyokus_completed: 0,
                    safety_ticks: 0,
                });
                active_count += 1;
            }
        }
        if active_count == 0 {
            break;
        }

        // Settle any completed kyokus & games
        for s_opt in &mut slots {
            let mut finished_game = false;
            if let Some(sl) = s_opt.as_mut() {
                while !sl.setup.game.is_game_over
                    && sl.setup.game.kyoku.phase == DecisionPhase::Finished
                    && sl.stepper.pending_v2_frames_mask() == 0
                {
                    let outcome = sl
                        .setup
                        .game
                        .kyoku
                        .outcome
                        .clone()
                        .expect("finished kyoku outcome");
                    sl.kyokus_completed += 1;
                    sl.setup.game.advance_after_kyoku();

                    let next_tbl = (!sl.setup.game.is_game_over).then(|| {
                        std::array::from_fn(|s| {
                            encode_table_obs(
                                &sl.setup.game.rules,
                                sl.setup.game.round_number / 4,
                                sl.setup.game.round_number % 4,
                                sl.setup.game.honba,
                                sl.setup.game.kyotaku,
                                sl.setup.game.scores,
                                s as u8,
                            )
                        })
                    });

                    for s in 0..4usize {
                        let frames = std::mem::take(&mut sl.cur_frames[s]);
                        if !frames.is_empty() {
                            sl.seat_kyokus[s].push(V2KyokuRecord {
                                game_id: sl.setup.game_id,
                                seat: s as u8,
                                kyoku_seq: sl.kyoku_seq,
                                alpha: sl.table_alpha,
                                rank_weights: sl.setup.rank_weights,
                                cond: sl.setup.cond,
                                start_table_obs: sl.cur_start_tbl[s],
                                post_kyoku_table_obs_4seat: next_tbl,
                                terminal_v5: [0.0; 5],
                                terminal_g20_rel: [[0.0; 5]; 4],
                                ending_class: classify_v2_kyoku_ending(&outcome, s as u8),
                                frames,
                            });
                        }
                    }

                    if !sl.setup.game.is_game_over {
                        sl.kyoku_seq = sl.kyoku_seq.saturating_add(1);
                        sl.cur_start_tbl = next_tbl.unwrap();
                        sl.stepper = V2TableStepper::new_all_v2(&sl.setup.game.kyoku);
                    }
                }
                if sl.setup.game.is_game_over {
                    finished_game = true;
                } else {
                    sl.safety_ticks += 1;
                    if sl.safety_ticks > MAX_TICKS_PER_V2_GAME {
                        bail!("Distillation rollout exceeded {MAX_TICKS_PER_V2_GAME} ticks");
                    }
                }
            }
            if finished_game {
                let mut done = s_opt.take().unwrap();
                active_count -= 1;
                let final_ranks = done.setup.game.final_ranks.unwrap();
                let final_utils = done.setup.game.final_utilities.unwrap();
                let term_v = compute_terminal_v5(
                    &done.setup.game.rules,
                    done.setup.game.scores,
                    done.setup.game.kyotaku,
                );
                let mut eps = Vec::with_capacity(4);
                for s in 0..4usize {
                    let rel_g20 = rotate_abs_g20_to_rel(&term_v, s as u8, 4);
                    let mut kyokus = std::mem::take(&mut done.seat_kyokus[s]);
                    for k in &mut kyokus {
                        k.terminal_v5 = rel_g20[0];
                        k.terminal_g20_rel = rel_g20;
                        k.frames.shrink_to_fit();
                    }
                    kyokus.shrink_to_fit();
                    eps.push(V2PlayerEpisode {
                        game_id: done.setup.game_id,
                        seat: s as u8,
                        rank_weights: done.setup.rank_weights,
                        final_rank: final_ranks[s],
                        final_utility: final_utils[s],
                        kyokus,
                    });
                }
                outcomes.push(CompletedV2GameOutcome {
                    episodes: eps,
                    kyokus_completed: done.kyokus_completed,
                });
            }
        }

        // Gather all active (`count >= 2`) V1 Teacher queries across all active slots into ONE batched forward pass!
        let mut query_meta: Vec<(usize, u8, LegalActionMask, V2LegalMask, RankWeights)> =
            Vec::new();
        let mut query_pubs: Vec<PublicObs> = Vec::new();
        let mut query_v1_masks: Vec<LegalActionMask> = Vec::new();
        let mut query_rws: Vec<RankWeights> = Vec::new();

        for (t_idx, s_opt) in slots.iter().enumerate() {
            let Some(sl) = s_opt.as_ref() else {
                continue;
            };
            for seat in 0..4u8 {
                if sl.stepper.has_pending_v2_frame(seat) {
                    let v2_mask = sl.stepper.pending_v2_legal_mask(&sl.setup.game.kyoku, seat);
                    if !v2_mask.is_forced() {
                        let v1_mask = sl.setup.game.kyoku.legal_actions(seat);
                        query_pubs.push(PublicObs::encode(&sl.setup.game.kyoku, seat));
                        query_v1_masks.push(v1_mask);
                        query_rws.push(sl.setup.rank_weights);
                        query_meta.push((t_idx, seat, v1_mask, v2_mask, sl.setup.rank_weights));
                    }
                }
            }
        }

        let teacher_outs = if !query_pubs.is_empty() {
            teacher.forward_batch(&query_pubs, None, &query_v1_masks, &query_rws, gating)
        } else {
            Vec::new()
        };

        let mut mapped_by_table: Vec<[Option<[f32; NUM_V2_ACTIONS]>; 4]> =
            (0..slots.len()).map(|_| [None, None, None, None]).collect();
        for ((t_idx, seat, v1_m, v2_m, rw), t_out) in query_meta.into_iter().zip(teacher_outs) {
            let sl = slots[t_idx].as_ref().unwrap();
            let dist684 = map_v1_teacher_probs_to_v2_684(
                teacher,
                &sl.setup.game.kyoku,
                seat,
                rw,
                v1_m,
                &t_out.probs,
                v2_m,
            );
            mapped_by_table[t_idx][seat as usize] = Some(dist684);
        }

        slots
            .par_iter_mut()
            .zip(mapped_by_table.into_par_iter())
            .try_for_each(|(s_opt, mapped4)| -> Result<()> {
                let Some(sl) = s_opt.as_mut() else {
                    return Ok(());
                };
                let awaiting_dmk = sl.stepper.is_awaiting_daiminkan_noop();
                let mut chosen_v2: [Option<V2Action>; 4] = [None; 4];

                for seat in 0..4u8 {
                    let s = seat as usize;
                    if !sl.stepper.has_pending_v2_frame(seat) {
                        continue;
                    }
                    let v2_mask = sl.stepper.pending_v2_legal_mask(&sl.setup.game.kyoku, seat);
                    let is_forced = v2_mask.is_forced();
                    let obs = V2EntityObs::encode(
                        &sl.setup.game.kyoku,
                        seat,
                        sl.setup.cond,
                        sl.table_alpha,
                        awaiting_dmk,
                    );
                    let ora_obs = cfg.collect_oracle_obs.then(|| {
                        Box::new(V2OracleObs::encode(V2OracleHandsView::from_kyoku(
                            &sl.setup.game.kyoku,
                            seat,
                        )))
                    });
                    let (aux_wait, aux_own, aux_danger) =
                        extract_v2_aux_targets(&sl.setup.game.kyoku, seat);

                    let (act, lp, teacher_pi) = if is_forced {
                        (v2_mask.first_action().unwrap(), 0.0, None)
                    } else {
                        let pi = mapped4[s].expect("active seat mapped 684 dist");
                        // Sample categorically from `pi` (with optional `cfg.temperature`!)
                        let u: f32 = sl.setup.rng.random::<f32>();
                        let mut cum = 0.0f32;
                        let mut last_pos = v2_mask.first_action().unwrap();
                        let mut picked = last_pos;
                        for la in v2_mask.iter() {
                            let prob = pi[la.index()];
                            if prob > 0.0 {
                                last_pos = la;
                                cum += prob;
                                if u < cum {
                                    picked = la;
                                    break;
                                }
                            }
                        }
                        if pi[picked.index()] <= 0.0 {
                            picked = last_pos;
                        }
                        let old_lp = pi[picked.index()].max(1e-12).ln();
                        (picked, old_lp, Some(Box::new(pi)))
                    };

                    sl.cur_frames[s].push(V2FrameRecord {
                        obs,
                        ora_obs,
                        legal_mask: v2_mask,
                        executed_action: act,
                        is_forced,
                        actor_overridden: false,
                        worker_old_log_prob: lp,
                        aux_wait,
                        aux_own,
                        aux_danger,
                        teacher_policy_probs: teacher_pi,
                    });
                    chosen_v2[s] = Some(act);
                }

                apply_stepper_tick_actions(
                    &mut sl.stepper,
                    &mut sl.setup.game.kyoku,
                    &chosen_v2,
                    &[None; 4],
                )
            })?;
    }

    outcomes.sort_by_key(|o| o.episodes.first().map_or(0, |e| e.game_id));
    Ok(aggregate_v2_self_play_outcomes(outcomes))
}
