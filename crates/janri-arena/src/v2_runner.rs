//! Stateful `RingHistory` `Janri v2` (`684`-action FTT) self-play rollout engine,
//! `< 2 KB/game` compact wire replay packet (`CompactV2SelfPlayGame`, zero observation tensors
//! transmitted over network), multi-core Rayon CPU deterministic trajectory reconstructor,
//! and Online `V1 Teacher -> V2 FTT Student` sequence distillation generator.

#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use crate::buffer::compute_terminal_v_dp_with_score_bonus;
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::{RulesetMixConfig, SelfPlayStats, sample_policy_action};
use anyhow::{Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    Action, DecisionPhase, GameState, KyokuOutcome, KyokuState, LegalActionMask, NUM_ACTIONS,
    NUM_V2_ACTIONS, RankWeights, RulesetConfig, SeatGameHistory, V2Action, V2DecodedAction,
    V2LegalMask, V2TableStepper, V2TileFamily, Wall, v2_meld_capped_waits_mask_for_players,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput, compute_v2_masked_log_softmax,
};
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, OracleHandsView, PublicObs, TABLE_OBS_DIM, V2EntityObs,
    encode_table_obs, permute_tile34,
};
use janri_shanten::Tile34;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::{Read, Write};
use std::sync::Arc;

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MAX_TICKS_PER_V2_GAME: usize = 50_000;
/// Cap concurrent V2 tables per GPU worker to `64` (`<= 256` active ring slots = `~3.9 GB` BF16 KV cache),
/// comfortably fitting 24 GB `RTX 3090 Ti` and 32 GB `RTX 5090` while saturating Tensor Cores.
pub const MAX_CONCURRENT_V2_SELF_PLAY_TABLES: usize = 64;

/// Configuration for `Janri v2` stateful `RingHistory` self-play rollouts.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct V2SelfPlayConfig {
    pub num_games: usize,
    /// Minimum QRE exploration temperature `\alpha` sampled log-uniformly per `(kyoku, seat)` (`0.002` default).
    pub alpha_min: f32,
    /// Maximum QRE exploration temperature `\alpha` sampled log-uniformly per `(kyoku, seat)` (`0.040` default).
    pub alpha_max: f32,
    /// Optional fixed `\alpha` override (`None` = log-uniform `[alpha_min, alpha_max]` in training; `Some(0.003)` in eval).
    pub fixed_alpha: Option<f32>,
    /// Sampling temperature on `policy_logits` (`1.0` default for standard QRE softmax policy sampling).
    pub temperature: f32,
    pub collect_oracle_obs: bool,
    pub ruleset_mix: RulesetMixConfig,
    pub base_seed: u64,
    /// Optional continuous zero-sum raw-score terminal reward shaping per `10,000` points above table mean (`0.0` default in Arena; `0.25` default in `train-v2-vrpo`).
    #[serde(default)]
    pub raw_score_bonus_per_10k: f32,
}

impl Default for V2SelfPlayConfig {
    fn default() -> Self {
        Self {
            num_games: 32,
            alpha_min: 0.002,
            alpha_max: 0.040,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            base_seed: 20261218,
            raw_score_bonus_per_10k: 0.0,
        }
    }
}

impl V2SelfPlayConfig {
    #[inline]
    pub fn sample_seat_alphas(&self, rng: &mut impl Rng) -> [f32; 4] {
        if let Some(fixed) = self.fixed_alpha {
            let a = fixed.clamp(1e-5, 1.0);
            return [a; 4];
        }
        let lo = self.alpha_min.clamp(1e-5, 1.0).ln();
        let hi = self.alpha_max.clamp(self.alpha_min.max(1e-5), 1.0).ln();
        if (hi - lo).abs() <= 1e-9 {
            return [lo.exp(); 4];
        }
        std::array::from_fn(|_| rng.random_range(lo..=hi).exp())
    }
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
    pub ora_obs: Option<HandsOnlyOracleObs>,
    pub legal_mask: V2LegalMask,
    pub executed_action: V2Action,
    /// True iff `legal_mask.count() == 1` (passive `NOOP` or forced Riichi `TSUMOGIRI`).
    pub is_forced: bool,
    /// Log-probability recorded by the rollout worker (`0.0` on forced frames).
    pub worker_old_log_prob: f32,
    pub aux_wait: [[f32; NUM_TILE_TOKENS]; 3],
    pub aux_own: [[f32; NUM_TILE_TOKENS]; 3],
    pub aux_danger: [[f32; NUM_TILE_TOKENS]; 3],
    /// Optional Teacher target distribution (`[f32; 684]`) populated during Online Sequence Distillation / BC.
    pub teacher_policy_probs: Option<Box<[f32; NUM_V2_ACTIONS]>>,
}

/// Complete frame sequence (`1 <= frames.len() <= 96`) of one learner seat across one finished kyoku.
#[derive(Clone, Debug)]
pub struct V2KyokuRecord {
    pub game_id: u64,
    pub seat: u8,
    pub kyoku_seq: u16,
    pub alpha: f32,
    pub rank_weights: RankWeights,
    /// Scoreboard `table_obs[48]` at the start of this kyoku for `seat`.
    pub start_table_obs: [f32; TABLE_OBS_DIM],
    /// 4-seat scoreboard `table_obs` at the start of the NEXT kyoku if the game continued (`None` on final kyoku).
    pub post_kyoku_table_obs_4seat: Option<[[f32; TABLE_OBS_DIM]; 4]>,
    /// Zero-sum 4-rank terminal outcome of `seat` at the end of the full Hanchan.
    pub terminal_v_dp: [f32; 4],
    pub ending_class: u8,
    pub frames: Vec<V2FrameRecord>,
}

impl V2KyokuRecord {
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
                    .map(|o| permute_oracle_obs_s3(o, suit_perm)),
                legal_mask: f.legal_mask.permute_suit(suit_perm),
                executed_action: f.executed_action.permute_suit(suit_perm),
                is_forced: f.is_forced,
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
            start_table_obs: self.start_table_obs,
            post_kyoku_table_obs_4seat: self.post_kyoku_table_obs_4seat,
            terminal_v_dp: self.terminal_v_dp,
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
/// deterministic seed/ruleset/alphas metadata, executed non-forced `u16` action ID stream, and
/// active learner `old_log_prob`s so Master multi-core Rayon CPU reconstructs every `V2EntityObs`
/// and `HandsOnlyOracleObs` deterministically!
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactV2SelfPlayGame {
    pub job_id: u64,
    pub epoch_rev: u64,
    pub generation_id: u64,
    pub lease_id: u64,
    pub game_idx: u32,
    pub wall_seed: u64,
    pub rank_weights: [f32; 4],
    pub learner_mask: u8,
    /// Per-kyoku sampled `[f32; 4]` QRE temperatures `\alpha` for the 4 seats.
    pub kyoku_seat_alphas: Vec<[f32; 4]>,
    /// Non-forced actions (`u16`: `0..684` for V2 seats, `0..46` for any V1 league seat) in exact tick & seat order.
    pub non_forced_actions: Vec<u16>,
    /// Behavior `old_log_prob` (`f32`) strictly for non-forced learner V2 frames.
    pub learner_old_log_probs: Vec<f32>,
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
        w.write_u8(self.learner_mask)?;

        w.write_u16::<LittleEndian>(self.kyoku_seat_alphas.len() as u16)?;
        for ka in &self.kyoku_seat_alphas {
            for &a in ka {
                w.write_f32::<LittleEndian>(a)?;
            }
        }

        w.write_u32::<LittleEndian>(self.non_forced_actions.len() as u32)?;
        for &act in &self.non_forced_actions {
            w.write_u16::<LittleEndian>(act)?;
        }

        w.write_u32::<LittleEndian>(self.learner_old_log_probs.len() as u32)?;
        for &lp in &self.learner_old_log_probs {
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
        let learner_mask = r.read_u8()?;

        let n_kyokus = r.read_u16::<LittleEndian>()? as usize;
        if n_kyokus > 512 {
            bail!("CompactV2SelfPlayGame kyoku_seat_alphas len {n_kyokus} > 512");
        }
        let mut kyoku_seat_alphas = Vec::with_capacity(n_kyokus);
        for _ in 0..n_kyokus {
            kyoku_seat_alphas.push([
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
            ]);
        }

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
            bail!("CompactV2SelfPlayGame learner_old_log_probs ({n_lps}) > actions ({n_acts})");
        }
        let mut learner_old_log_probs = Vec::with_capacity(n_lps);
        for _ in 0..n_lps {
            learner_old_log_probs.push(r.read_f32::<LittleEndian>()?);
        }

        Ok(Self {
            job_id,
            epoch_rev,
            generation_id,
            lease_id,
            game_idx,
            wall_seed,
            rank_weights,
            learner_mask,
            kyoku_seat_alphas,
            non_forced_actions,
            learner_old_log_probs,
        })
    }

    pub fn encoded_byte_len(&self) -> usize {
        let mut buf = Vec::with_capacity(2048);
        let _ = self.write_binary(&mut buf);
        buf.len()
    }
}

/// Ultra-compact (`~580 B/table-kyoku`) shared kyoku state & action stream snapshot allowing
/// any single learner seat's whole-kyoku [`V2KyokuRecord`] (`~435 KB`) to be reconstructed on the
/// fly in `~120 µs` on Rayon worker threads during micro-batch packing (`> 900x` RAM reduction).
#[derive(Clone, Debug)]
pub struct V2CompactTableKyoku {
    pub rules: RulesetConfig,
    pub wall_seed: u64,
    pub kyoku_counter: u64,
    pub round_number: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub scores: [i32; 4],
    pub table_history: [SeatGameHistory; 4],
    pub is_v2_seat: [bool; 4],
    pub is_learner: [bool; 4],
    pub collect_oracle_obs: bool,
    pub non_forced_actions: Box<[u16]>,
    pub learner_old_log_probs: Box<[f32]>,
}

/// Lightweight (`~480 B`) single-seat kyoku handle storing pre-computed boundary metadata and a
/// shared [`V2CompactTableKyoku`] action stream for zero-RAM-bloat on-the-fly micro-batch replay.
#[derive(Clone, Debug)]
pub struct V2CompactSeatKyoku {
    pub table: Arc<V2CompactTableKyoku>,
    pub game_id: u64,
    pub seat: u8,
    pub kyoku_seq: u16,
    pub frame_count: u16,
    pub active_frame_count: u16,
    pub alpha: f32,
    pub rank_weights: RankWeights,
    pub start_table_obs: [f32; TABLE_OBS_DIM],
    pub post_kyoku_table_obs_4seat: Option<Box<[[f32; TABLE_OBS_DIM]; 4]>>,
    pub terminal_v_dp: [f32; 4],
    pub ending_class: u8,
}

impl V2CompactSeatKyoku {
    /// Deterministically reconstruct this learner seat's full [`V2KyokuRecord`] (`V2EntityObs` +
    /// `HandsOnlyOracleObs` + `AuxHidden` targets) on CPU without encoding non-target seats.
    #[allow(clippy::needless_range_loop)]
    pub fn materialize(&self) -> V2KyokuRecord {
        let tbl = &*self.table;
        let hero_seat = self.seat;
        let p_u8 = tbl.rules.active_players() as u8;
        let wall =
            Wall::from_seed_for_players(tbl.wall_seed, tbl.kyoku_counter, tbl.rules.num_players);
        let mut kyoku = KyokuState::new_with_wall(
            tbl.rules,
            tbl.round_number / p_u8,
            tbl.round_number % p_u8,
            tbl.honba,
            tbl.kyotaku,
            tbl.scores,
            wall,
        );
        kyoku.table_history = tbl.table_history;
        let mut stepper = V2TableStepper::new(&kyoku, tbl.is_v2_seat);

        let mut act_cursor = 0usize;
        let mut lp_cursor = 0usize;
        let mut frames = Vec::with_capacity(self.frame_count as usize);

        while kyoku.phase != DecisionPhase::Finished
            || stepper.pending_v2_frames_mask() != 0
            || stepper.pending_v1_actions_mask() != 0
        {
            let awaiting_dmk = stepper.is_awaiting_daiminkan_noop();
            let mut chosen_v2: [Option<V2Action>; 4] = [None; 4];
            let mut chosen_v1: [Option<Action>; 4] = [None; 4];

            for seat in 0..4u8 {
                let s = seat as usize;
                if stepper.has_pending_v2_frame(seat) {
                    let mask = stepper.pending_v2_legal_mask(&kyoku, seat);
                    let is_forced = mask.is_forced();
                    let (act, old_lp) = if is_forced {
                        (mask.first_action().expect("forced V2 action"), 0.0)
                    } else {
                        let raw_u16 = tbl.non_forced_actions[act_cursor];
                        act_cursor += 1;
                        let a = V2Action::new(raw_u16).expect("verified V2Action in compact kyoku");
                        let lp = if tbl.is_learner[s] {
                            let v = tbl.learner_old_log_probs[lp_cursor];
                            lp_cursor += 1;
                            v
                        } else {
                            0.0
                        };
                        (a, lp)
                    };

                    if seat == hero_seat {
                        let obs = V2EntityObs::encode(
                            &kyoku,
                            seat,
                            self.rank_weights,
                            self.alpha,
                            awaiting_dmk,
                        );
                        let ora_obs = tbl.collect_oracle_obs.then(|| {
                            HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&kyoku, seat))
                        });
                        let (aux_wait, aux_own, aux_danger) = extract_v2_aux_targets(&kyoku, seat);
                        frames.push(V2FrameRecord {
                            obs,
                            ora_obs,
                            legal_mask: mask,
                            executed_action: act,
                            is_forced,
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
                        let raw_u16 = tbl.non_forced_actions[act_cursor];
                        act_cursor += 1;
                        Action(raw_u16 as u8)
                    };
                    chosen_v1[s] = Some(act);
                }
            }

            apply_stepper_tick_actions(&mut stepper, &mut kyoku, &chosen_v2, &chosen_v1)
                .expect("verified V2CompactTableKyoku action stream");
        }

        debug_assert_eq!(act_cursor, tbl.non_forced_actions.len());
        debug_assert_eq!(lp_cursor, tbl.learner_old_log_probs.len());
        debug_assert_eq!(frames.len(), self.frame_count as usize);

        V2KyokuRecord {
            game_id: self.game_id,
            seat: self.seat,
            kyoku_seq: self.kyoku_seq,
            alpha: self.alpha,
            rank_weights: self.rank_weights,
            start_table_obs: self.start_table_obs,
            post_kyoku_table_obs_4seat: self.post_kyoku_table_obs_4seat.as_deref().copied(),
            terminal_v_dp: self.terminal_v_dp,
            ending_class: self.ending_class,
            frames,
        }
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
    pub(crate) opp_indices: [Option<usize>; 4],
    pub(crate) is_learner: [bool; 4],
    pub(crate) game: GameState,
    pub(crate) first_kyoku_alphas: [f32; 4],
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
    let (opp_indices, is_learner) = sample_opps(&mut rng);
    let wall_seed = rng.random::<u64>();
    let first_kyoku_alphas = cfg.sample_seat_alphas(&mut rng);
    let game = GameState::new(rules, wall_seed);

    DeterministicV2TableSetup {
        game_id,
        rng,
        wall_seed,
        rank_weights,
        opp_indices,
        is_learner,
        game,
        first_kyoku_alphas,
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
    pub(crate) is_learner: [bool; 4],
    pub(crate) seat_engines: [Arc<InferenceEngine>; 4],
    pub(crate) is_v2_seat: [bool; 4],
    pub(crate) ring_slots: [Option<u32>; 4],
    pub(crate) game: GameState,
    pub(crate) stepper: V2TableStepper,
    pub(crate) cur_alphas: [f32; 4],
    pub(crate) kyoku_seat_alphas: Vec<[f32; 4]>,
    pub(crate) non_forced_actions: Vec<u16>,
    pub(crate) learner_old_log_probs: Vec<f32>,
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
        let mut kyoku_seat_alphas = Vec::with_capacity(16);
        kyoku_seat_alphas.push(setup.first_kyoku_alphas);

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
            is_learner: setup.is_learner,
            seat_engines,
            is_v2_seat,
            ring_slots,
            game: setup.game,
            stepper,
            cur_alphas: setup.first_kyoku_alphas,
            kyoku_seat_alphas,
            non_forced_actions: Vec::with_capacity(280),
            learner_old_log_probs: Vec::with_capacity(180),
            safety_ticks: 0,
        }
    }

    /// Settle any finished kyoku(s), resetting all V2 seats' `RingHistory` slots at kyoku boundaries.
    /// Returns `true` iff the game is still active and needs neural frame evaluation.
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
                self.cur_alphas = self.cfg.sample_seat_alphas(&mut self.rng);
                self.kyoku_seat_alphas.push(self.cur_alphas);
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
            learner_mask,
            kyoku_seat_alphas: self.kyoku_seat_alphas,
            non_forced_actions: self.non_forced_actions,
            learner_old_log_probs: self.learner_old_log_probs,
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
        rank_weights: RankWeights,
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
                        sl.cur_alphas[s]
                    } else {
                        V2_DEFAULT_EVAL_ALPHA
                    };
                    let obs = V2EntityObs::encode(
                        &sl.game.kyoku,
                        seat,
                        sl.rank_weights,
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
                            rank_weights: sl.rank_weights,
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
        let mut rws = Vec::with_capacity(b);
        for r in &reqs {
            rslots.push(r.ring_slot);
            frames.push(r.obs);
            masks.push(r.legal_mask);
            rws.push(r.rank_weights);
        }
        let outs = eng.v2_pool_forward_batch(&rslots, true, &frames, None, &masks, &rws);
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
                        if sl.is_learner[seat] {
                            sl.learner_old_log_probs.push(lp);
                        }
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

/// Validate a `< 2 KB` [`CompactV2SelfPlayGame`] on CPU and split it into lightweight (`~480 B`)
/// per-kyoku [`V2CompactSeatKyoku`] handles with **zero** eager observation tensor allocation!
#[allow(clippy::needless_range_loop)]
pub(crate) fn replay_compact_v2_self_play_game_compact(
    pkt: &CompactV2SelfPlayGame,
    league_spec: Option<&LeagueSamplingSpec>,
    opp_is_v2: Option<&[bool]>,
    cfg: &V2SelfPlayConfig,
) -> Result<CompletedV2CompactGameOutcome> {
    let num_players = cfg.ruleset_mix.num_players();
    let default_learners = if num_players == 3 {
        [true, true, true, false]
    } else {
        [true; 4]
    };
    let mut setup =
        setup_v2_table_deterministic(pkt.game_idx as usize, cfg, |rng| match league_spec {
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
    let mut stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
    let mut kyoku_idx_cursor = 0usize;
    let mut act_cursor = 0usize;
    let mut lp_cursor = 0usize;
    let mut kyokus_completed = 0usize;

    let mut seat_kyokus: [Vec<V2CompactSeatKyoku>; 4] = Default::default();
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
    let mut cur_alphas = pkt
        .kyoku_seat_alphas
        .first()
        .copied()
        .unwrap_or(setup.first_kyoku_alphas);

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
                        if setup.is_learner[s] {
                            if lp_cursor >= pkt.learner_old_log_probs.len() {
                                bail!(
                                    "CompactV2SelfPlayGame truncated learner_old_log_probs at {lp_cursor}"
                                );
                            }
                            lp_cursor += 1;
                        }
                        a
                    };

                    if setup.is_learner[s] {
                        seat_frame_counts[s] = seat_frame_counts[s].saturating_add(1);
                        if !is_forced {
                            seat_active_counts[s] = seat_active_counts[s].saturating_add(1);
                        }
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
        kyokus_completed += 1;
        game.advance_after_kyoku();

        let next_tbl_4seat = if !game.is_game_over {
            Some(std::array::from_fn(|s| {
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
            }))
        } else {
            None
        };

        let any_learner_frames =
            (0..p_cnt).any(|s| setup.is_learner[s] && seat_frame_counts[s] > 0);
        if any_learner_frames {
            let shared_table = Arc::new(V2CompactTableKyoku {
                rules: game.rules,
                wall_seed: game.seed,
                kyoku_counter: pre_kyoku_counter,
                round_number: pre_round_number,
                honba: pre_honba,
                kyotaku: pre_kyotaku,
                scores: pre_scores,
                table_history: pre_table_history,
                is_v2_seat,
                is_learner: setup.is_learner,
                collect_oracle_obs: cfg.collect_oracle_obs,
                non_forced_actions: pkt.non_forced_actions[kyoku_act_start..act_cursor]
                    .to_vec()
                    .into_boxed_slice(),
                learner_old_log_probs: pkt.learner_old_log_probs[kyoku_lp_start..lp_cursor]
                    .to_vec()
                    .into_boxed_slice(),
            });
            for s in 0..p_cnt {
                if setup.is_learner[s] && seat_frame_counts[s] > 0 {
                    seat_kyokus[s].push(V2CompactSeatKyoku {
                        table: Arc::clone(&shared_table),
                        game_id: setup.game_id,
                        seat: s as u8,
                        kyoku_seq: finished_kyoku_seq,
                        frame_count: seat_frame_counts[s],
                        active_frame_count: seat_active_counts[s],
                        alpha: cur_alphas[s],
                        rank_weights: setup.rank_weights,
                        start_table_obs: cur_start_tbl[s],
                        post_kyoku_table_obs_4seat: next_tbl_4seat.map(Box::new),
                        terminal_v_dp: [0.0; 4],
                        ending_class: classify_v2_kyoku_ending(&outcome, s as u8),
                    });
                }
            }
        }

        if !game.is_game_over {
            kyoku_idx_cursor += 1;
            let sampled_a = cfg.sample_seat_alphas(&mut setup.rng);
            cur_alphas = pkt
                .kyoku_seat_alphas
                .get(kyoku_idx_cursor)
                .copied()
                .unwrap_or(sampled_a);
            cur_start_tbl = next_tbl_4seat.unwrap();
            stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
        }
    }

    if act_cursor != pkt.non_forced_actions.len() || lp_cursor != pkt.learner_old_log_probs.len() {
        bail!(
            "CompactV2SelfPlayGame trailing unused records: acts {act_cursor}/{}, lps {lp_cursor}/{}",
            pkt.non_forced_actions.len(),
            pkt.learner_old_log_probs.len()
        );
    }

    let final_ranks = game
        .final_ranks
        .ok_or_else(|| anyhow::anyhow!("completed V2 game missing final_ranks"))?;
    let final_utilities = game
        .final_utilities
        .ok_or_else(|| anyhow::anyhow!("completed V2 game missing final_utilities"))?;
    let term_v_dps = compute_terminal_v_dp_with_score_bonus(
        &game.rules,
        game.scores,
        game.kyotaku,
        cfg.raw_score_bonus_per_10k,
    );

    let mut episodes = Vec::with_capacity(p_cnt);
    for s in 0..p_cnt {
        if !setup.is_learner[s] {
            continue;
        }
        let mut kyokus = std::mem::take(&mut seat_kyokus[s]);
        for k in &mut kyokus {
            k.terminal_v_dp = term_v_dps[s];
        }
        kyokus.shrink_to_fit();
        episodes.push(CompletedV2CompactSeatEpisode {
            game_id: setup.game_id,
            seat: s as u8,
            rank_weights: setup.rank_weights,
            final_rank: final_ranks[s],
            final_utility: final_utilities[s],
            kyokus,
        });
    }

    Ok(CompletedV2CompactGameOutcome {
        episodes,
        kyokus_completed,
        opp_indices: setup.opp_indices,
        is_learner: setup.is_learner,
        final_ranks,
    })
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
    let max_slots = total_games.min(MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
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
        cur_alphas: [f32; 4],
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
                let cur_alphas = setup.first_kyoku_alphas;
                *s_opt = Some(DistillSlot {
                    setup,
                    stepper,
                    cur_alphas,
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
                                alpha: sl.cur_alphas[s],
                                rank_weights: sl.setup.rank_weights,
                                start_table_obs: sl.cur_start_tbl[s],
                                post_kyoku_table_obs_4seat: next_tbl,
                                terminal_v_dp: [0.0; 4],
                                ending_class: classify_v2_kyoku_ending(&outcome, s as u8),
                                frames,
                            });
                        }
                    }

                    if !sl.setup.game.is_game_over {
                        sl.kyoku_seq = sl.kyoku_seq.saturating_add(1);
                        sl.cur_alphas = cfg.sample_seat_alphas(&mut sl.setup.rng);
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
                let term_v = compute_terminal_v_dp_with_score_bonus(
                    &done.setup.game.rules,
                    done.setup.game.scores,
                    done.setup.game.kyotaku,
                    cfg.raw_score_bonus_per_10k,
                );
                let mut eps = Vec::with_capacity(4);
                for s in 0..4usize {
                    let mut kyokus = std::mem::take(&mut done.seat_kyokus[s]);
                    for k in &mut kyokus {
                        k.terminal_v_dp = term_v[s];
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
                        sl.setup.rank_weights,
                        sl.cur_alphas[s],
                        awaiting_dmk,
                    );
                    let ora_obs = cfg.collect_oracle_obs.then(|| {
                        HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                            &sl.setup.game.kyoku,
                            seat,
                        ))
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
