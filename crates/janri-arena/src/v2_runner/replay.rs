#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use anyhow::{Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    Action, DecisionPhase, GameState, KyokuOutcome, KyokuState, NUM_ACTIONS, RankWeights,
    RulesetConfig, SeatGameHistory, V2Action, V2LegalMask, V2RewardCond, V2TableStepper, Wall,
    v2_meld_capped_waits_mask_for_players,
};
use janri_nn::V2_DEFAULT_EVAL_ALPHA;
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, TABLE_OBS_DIM, V2EntityObs, V2OracleHandsView,
    V2OracleObs, compute_public_dead_counts, encode_table_obs, encode_v2_entity_obs_with_dp_into,
    permute_tile34, permute_v2_oracle_obs_s3,
};
use janri_shanten::{PrivateDistanceResult, compute_private_distances_public_capped};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};
use std::sync::Arc;

use super::{GOLDEN_GAMMA, MAX_TICKS_PER_V2_GAME, V2SelfPlayConfig};
use crate::buffer::compute_terminal_v5;
use crate::league::LeagueSamplingSpec;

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
/// Strictly from the active opponents' current closed hands & furiten status (zero future wall spoiler).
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

/// Ultra-compact (`~1.5 KB/game`, strictly `< 12 KB/game`) `Janri v2` distributed self-play replay packet.
///
/// **Never** transmits expanded frame observation tensors over the network: carries only the
/// deterministic seed/ruleset/`seat_alphas` metadata, executed non-forced `u16` action ID stream,
/// and V2 behavior `log_softmax` log-probabilities (`beh_log_probs`) so Master multi-core Rayon CPU
/// reconstructs every `V2EntityObs` and `V2OracleObs` deterministically.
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
    /// Per-seat QRE temperature `\alpha`: learner seats share one log-uniform draw per Hanchan,
    /// while league opponent seats record their snapshot's persisted `v2_eval_alpha`.
    pub seat_alphas: [f32; 4],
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
        for &a in &self.seat_alphas {
            w.write_f32::<LittleEndian>(a)?;
        }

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
        let seat_alphas = [
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
        ];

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
            seat_alphas,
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
/// 1. `kyokus[m + 1].start_table_obs_4seat` Always equals the exact post-kyoku scoreboard $S_{m+1}$;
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
    pub seat_alphas: [f32; 4],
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
        if seat < 4 {
            self.seat_alphas[seat]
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
        for &a in &self.seat_alphas {
            w.write_f32::<LittleEndian>(a)?;
        }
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
        let seat_alphas = [
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
            r.read_f32::<LittleEndian>()?,
        ];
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
            seat_alphas,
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

pub const V2_CRITIC_REPLAY_MAGIC: &[u8; 8] = b"JV2CRPL3";

/// Write a sequence of [`V2CompactHanchanReplay`] trajectories with versioned `JV2CRPL3` header.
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
            // Strictly AT MOST ONCE per active seat `s in 0..p_cnt` needed on this tick.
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

    // Pass 2: active / remaining V2 actions from this tick only (`rem_v2[s].take()`)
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

    // Pass 3: V1 actions from this tick only (on cross-generation tables)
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
    let p_cnt = setup.game.rules.active_players();
    for s in 0..p_cnt {
        if setup.is_learner[s] && (setup.table_alpha - pkt.seat_alphas[s]).abs() > 1e-6 {
            bail!(
                "CompactV2SelfPlayGame seat_alphas[{s}] mismatch on game_idx={}: expected {}, got {}",
                pkt.game_idx,
                setup.table_alpha,
                pkt.seat_alphas[s]
            );
        }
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

        // Unconditionally retain EVERY occurred table kyoku `m` (even with `0`-frame idle seats).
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
        seat_alphas: pkt.seat_alphas.map(|a| a.clamp(1e-5, 1.0)),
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
