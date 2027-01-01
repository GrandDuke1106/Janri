//! Parallel Rayon in-memory self-play arena (`run_self_play_games`), table-coherent
//! multi-ruleset conditioning (`RulesetMixConfig`), and temperature-controlled policy sampling.

use crate::batcher::BatchClient;
use crate::buffer::{PlayerEpisode, StepRecord, compute_terminal_v_dp};
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use anyhow::{Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    Action, DecisionPhase, GameState, LegalActionMask, NUM_ACTIONS, RankWeights, RulesetConfig,
    V2RewardCond,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, compute_masked_log_softmax,
};
use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs, TABLE_OBS_DIM, encode_table_obs};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MAX_STEPS_PER_GAME: usize = 50_000;

/// Multi-ruleset sampling distribution for table-coherent self-play conditioning.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RulesetMixConfig {
    #[serde(default)]
    pub is_sanma: bool,
    pub tenhou_prob: f32,
    #[serde(default)]
    pub tonpu_prob: f32,
    pub openskill_prob: f32,
    #[serde(default)]
    pub majsoul_prob: f32,
    pub m_league_prob: f32,
    pub dirichlet_prob: f32,
}

impl RulesetMixConfig {
    #[inline]
    pub const fn num_players(&self) -> u8 {
        if self.is_sanma { 3 } else { 4 }
    }

    /// `Janri v2-Apex` 4-player multi-ruleset curriculum (`30%` Tenhou, `20%` `riichi.dev` OpenSkill,
    /// `20%` Mahjong Soul `κ=0.12`, `20%` official M-League `κ=0.50`, `10%` symmetric Dirichlet with `κ ~ U(0.05, 0.60)`).
    pub const fn v2_multi_ruleset() -> Self {
        Self {
            is_sanma: false,
            tenhou_prob: 0.30,
            tonpu_prob: 0.0,
            openskill_prob: 0.20,
            majsoul_prob: 0.20,
            m_league_prob: 0.20,
            dirichlet_prob: 0.10,
        }
    }

    /// `Janri v2` 3-player Sanma multi-ruleset curriculum (`35%` Tenhou Sanma, `5%` Tenhou Sanma Tonpu,
    /// `25%` Sanma OpenSkill, `20%` Mahjong Soul Sanma, `5%` Sanma Marudori no-tsumo-loss, `10%` 3P Dirichlet).
    pub const fn v2_sanma_multi_ruleset() -> Self {
        Self {
            is_sanma: true,
            tenhou_prob: 0.35,
            tonpu_prob: 0.05,
            openskill_prob: 0.25,
            majsoul_prob: 0.20,
            m_league_prob: 0.05,
            dirichlet_prob: 0.10,
        }
    }

    /// `Janri v1` pure Tenhou Phoenix Hanchan (`100%` Tenhou).
    pub const fn v1_tenhou_only() -> Self {
        Self {
            is_sanma: false,
            tenhou_prob: 1.0,
            tonpu_prob: 0.0,
            openskill_prob: 0.0,
            majsoul_prob: 0.0,
            m_league_prob: 0.0,
            dirichlet_prob: 0.0,
        }
    }

    /// Return the primary preset [`RulesetConfig`] with the highest configured probability weight.
    pub fn primary_ruleset(&self) -> RulesetConfig {
        if self.is_sanma {
            let candidates = [
                (self.tenhou_prob, RulesetConfig::tenhou_sanma_hanchan()),
                (self.tonpu_prob, RulesetConfig::tenhou_sanma_tonpu()),
                (self.openskill_prob, RulesetConfig::sanma_openskill()),
                (
                    self.majsoul_prob,
                    RulesetConfig::mahjong_soul_sanma_hanchan(),
                ),
                (
                    self.m_league_prob,
                    RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(false),
                ),
            ];
            return candidates
                .into_iter()
                .max_by(|(pa, _), (pb, _)| pa.total_cmp(pb))
                .filter(|(p, _)| *p > 0.0)
                .map(|(_, r)| r)
                .unwrap_or_else(RulesetConfig::tenhou_sanma_hanchan);
        }

        let candidates = [
            (self.tenhou_prob, RulesetConfig::tenhou_hanchan()),
            (self.tonpu_prob, RulesetConfig::tenhou_tonpu()),
            (self.openskill_prob, RulesetConfig::riichi_dev_openskill()),
            (self.majsoul_prob, RulesetConfig::mahjong_soul_hanchan()),
            (self.m_league_prob, RulesetConfig::m_league()),
        ];
        candidates
            .into_iter()
            .max_by(|(pa, _), (pb, _)| pa.total_cmp(pb))
            .filter(|(p, _)| *p > 0.0)
            .map(|(_, r)| r)
            .unwrap_or_else(RulesetConfig::tenhou_hanchan)
    }

    /// Sample monotone zero-sum 4-rank utility weights `w = [w1 >= w2 >= w3 >= w4]` with
    /// exact `sum(w) == 0.0` and total spread `w1 - w4` in `[2.5, 6.0]` via a 3-gap `Dirichlet(1, 1, 1)` simplex.
    pub fn sample_dirichlet_rank_weights(rng: &mut impl Rng) -> RankWeights {
        let e1 = (-rng.random_range(1e-6_f64..1.0_f64).ln()).max(1e-3);
        let e2 = (-rng.random_range(1e-6_f64..1.0_f64).ln()).max(1e-3);
        let e3 = (-rng.random_range(1e-6_f64..1.0_f64).ln()).max(1e-3);
        let sum_e = e1 + e2 + e3;
        let p1 = e1 / sum_e;
        let p2 = e2 / sum_e;
        let p3 = e3 / sum_e;

        let spread = rng.random_range(2.501_f64..=5.999_f64);
        let g1 = spread * p1;
        let g2 = spread * p2;
        let g3 = spread * p3;

        let u4 = 0.0_f64;
        let u3 = g3;
        let u2 = g2 + g3;
        let u1 = g1 + g2 + g3;
        let mean = (u1 + u2 + u3 + u4) * 0.25;

        let w1 = (u1 - mean) as f32;
        let w2 = (u2 - mean) as f32;
        let w3 = (u3 - mean) as f32;
        // Exact IEEE-754 zero-sum closure (`(w1 + w2 + w3) + w4 == 0.0`).
        let w4 = -(w1 + w2 + w3);

        debug_assert!(w1 >= w2 && w2 >= w3 && w3 >= w4);
        debug_assert!((2.5..=6.0).contains(&(w1 - w4)));
        RankWeights([w1, w2, w3, w4])
    }

    /// Sample monotone zero-sum 3-player Sanma utility weights `w = [w1 >= w2 >= w3, 0.0]` with
    /// exact `w1 + w2 + w3 == 0.0`, `w4 == 0.0`, and total spread `w1 - w3` in `[2.2, 5.0]`
    /// via a 2-gap `Dirichlet(1, 1)` simplex.
    pub fn sample_sanma_dirichlet_rank_weights(rng: &mut impl Rng) -> RankWeights {
        let e1 = (-rng.random_range(1e-6_f64..1.0_f64).ln()).max(1e-3);
        let e2 = (-rng.random_range(1e-6_f64..1.0_f64).ln()).max(1e-3);
        let sum_e = e1 + e2;
        let p1 = e1 / sum_e;
        let p2 = e2 / sum_e;

        let spread = rng.random_range(2.201_f64..=4.999_f64);
        let g1 = spread * p1;
        let g2 = spread * p2;

        let u3 = 0.0_f64;
        let u2 = g2;
        let u1 = g1 + g2;
        let mean = (u1 + u2 + u3) / 3.0_f64;

        let w1 = (u1 - mean) as f32;
        let w2 = (u2 - mean) as f32;
        let w3 = -(w1 + w2);

        debug_assert!(w1 >= w2 && w2 >= w3);
        debug_assert!((2.2..=5.0).contains(&(w1 - w3)));
        RankWeights([w1, w2, w3, 0.0])
    }

    /// Sample a single [`RulesetConfig`] ONCE for the entire table/game so all active seats
    /// share identical rules and `RankWeights` throughout the game (table-coherent conditioning).
    pub fn sample_ruleset(&self, rng: &mut impl Rng) -> RulesetConfig {
        let p_ten = self.tenhou_prob.max(0.0);
        let p_ton = self.tonpu_prob.max(0.0);
        let p_osk = self.openskill_prob.max(0.0);
        let p_mjs = self.majsoul_prob.max(0.0);
        let p_mlg = self.m_league_prob.max(0.0);
        let p_dir = self.dirichlet_prob.max(0.0);
        let total = p_ten + p_ton + p_osk + p_mjs + p_mlg + p_dir;

        if self.is_sanma {
            if total <= 0.0 {
                return RulesetConfig::tenhou_sanma_hanchan();
            }
            let draw = rng.random::<f32>() * total;
            let c1 = p_ten;
            let c2 = c1 + p_ton;
            let c3 = c2 + p_osk;
            let c4 = c3 + p_mjs;
            let c5 = c4 + p_mlg;
            return if draw < c1 {
                RulesetConfig::tenhou_sanma_hanchan()
            } else if draw < c2 {
                RulesetConfig::tenhou_sanma_tonpu()
            } else if draw < c3 {
                RulesetConfig::sanma_openskill()
            } else if draw < c4 {
                RulesetConfig::mahjong_soul_sanma_hanchan()
            } else if draw < c5 {
                RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(false)
            } else {
                let use_tsumo_loss = rng.random::<bool>();
                let mut cfg = RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(use_tsumo_loss);
                cfg.rank_weights = Self::sample_sanma_dirichlet_rank_weights(rng);
                cfg.point_bonus_per_10k = rng.random_range(0.04_f32..=0.50_f32);
                cfg
            };
        }

        if total <= 0.0 {
            return RulesetConfig::tenhou_hanchan();
        }

        let draw = rng.random::<f32>() * total;
        let c1 = p_ten;
        let c2 = c1 + p_ton;
        let c3 = c2 + p_osk;
        let c4 = c3 + p_mjs;
        let c5 = c4 + p_mlg;
        if draw < c1 {
            RulesetConfig::tenhou_hanchan()
        } else if draw < c2 {
            RulesetConfig::tenhou_tonpu()
        } else if draw < c3 {
            RulesetConfig::riichi_dev_openskill()
        } else if draw < c4 {
            RulesetConfig::mahjong_soul_hanchan()
        } else if draw < c5 {
            RulesetConfig::m_league()
        } else {
            let mut cfg = RulesetConfig::tenhou_hanchan();
            cfg.rank_weights = Self::sample_dirichlet_rank_weights(rng);
            cfg.point_bonus_per_10k = rng.random_range(0.05_f32..=0.60_f32);
            cfg
        }
    }
}

impl Default for RulesetMixConfig {
    fn default() -> Self {
        Self::v2_multi_ruleset()
    }
}

/// Configuration for a parallel self-play generation batch.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SelfPlayConfig {
    pub num_games: usize,
    pub temperature: f32,
    pub collect_oracle_obs: bool,
    pub ruleset_mix: RulesetMixConfig,
    /// Per-opponent-seat probability (`0.15` for `v2`, `0.0` for `v1`) of injecting an extreme top-heavy
    /// or extreme 4th-avoiding `RankWeights` conditioning vector onto non-learner historical league seats
    /// (while learner seats & final game settlement strictly use `table_ruleset.rank_weights`).
    #[serde(default)]
    pub exploiter_cond_prob: f32,
    pub base_seed: u64,
}

impl Default for SelfPlayConfig {
    fn default() -> Self {
        Self {
            num_games: 16,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            exploiter_cond_prob: 0.0,
            base_seed: 42,
        }
    }
}

/// Aggregated statistics across a completed batch of self-play games.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SelfPlayStats {
    pub games_completed: usize,
    pub kyokus_completed: usize,
    pub total_steps: usize,
    pub active_steps: usize,
    pub micro_followup_steps: usize,
    pub forced_steps: usize,
    pub mean_learner_utility: f32,
    pub learner_rank_counts: [usize; 4],
}

/// Sample a legal [`Action`] and its exact behavior log-probability `log π_beh(a | s)` from `out`:
/// - When `legal_mask.is_forced()`, returns the sole legal action immediately with `behavior_log_prob = 0.0`.
/// - When `temperature <= 1e-4`, selects `out.greedy_action(legal_mask)` deterministically with `behavior_log_prob = 0.0`.
/// - Otherwise computes `SafeLogSoftmax(policy_logits / temperature)` over `legal_mask` and samples categorically.
pub fn sample_policy_action(
    out: &InferenceOutput,
    legal_mask: LegalActionMask,
    temperature: f32,
    rng: &mut impl Rng,
) -> (Action, f32) {
    if legal_mask.is_forced() {
        let act = legal_mask
            .first_action()
            .expect("forced legal_mask has exactly 1 bit set");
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
        let mut scaled_logits = [0.0_f32; NUM_ACTIONS];
        for (dst, &src) in scaled_logits.iter_mut().zip(out.policy_logits.iter()) {
            *dst = src * inv_t;
        }
        compute_masked_log_softmax(&scaled_logits, legal_mask)
    };

    let u: f32 = rng.random::<f32>();
    let mut cum = 0.0_f32;
    let mut last_positive = legal_mask.first_action().unwrap_or(Action::PASS);
    let mut chosen = last_positive;
    let mut matched = false;
    for act in legal_mask.iter() {
        let p = probs[act.index()];
        if p > 0.0 {
            last_positive = act;
            cum += p;
            if u < cum {
                chosen = act;
                matched = true;
                break;
            }
        }
    }
    if !matched {
        chosen = last_positive;
    }

    (chosen, log_probs[chosen.index()])
}

/// Lossless `FP32` scalar outputs recorded by a distributed Worker on a single non-forced learner step.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactLearnerStep {
    pub action_u8: u8,
    pub legal_mask_u64: u64,
    pub behavior_log_prob: f32,
    pub v_public_pred: [f32; 4],
    pub v_oracle_pred: Option<[f32; 4]>,
    /// Reference/anchor policy `masked_log_probs` Strictly for the `legal_mask.count()` legal actions
    /// in ascending [`LegalActionMask::iter`] order (unpacked losslessly into `[f32; 46]`).
    pub legal_ref_log_probs: Vec<f32>,
}

/// Compact `flate2`-compressible replay packet returned by a distributed self-play Worker,
/// enabling Master multi-core CPU to reconstruct [`StepRecord`]s (`PublicObs` + `HandsOnlyOracleObs`)
/// bit-for-bit with **zero** Master GPU forward inference passes.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CompactSelfPlayGame {
    pub job_id: u64,
    pub epoch_rev: u64,
    pub generation_id: u64,
    pub lease_id: u64,
    pub game_idx: u32,
    /// Every non-forced action (`0..46`) taken across all 4 seats in exact state-machine turn order.
    pub non_forced_actions: Vec<u8>,
    pub learner_steps: Vec<CompactLearnerStep>,
    /// `TableValueHead` predictions `V_table(s_{table, j+1}, Δw)` evaluated on the Worker GPU
    /// across all non-terminal kyoku boundaries (`empty` for `Janri v1`).
    pub post_kyoku_table_v_dps: Vec<[f32; 4]>,
}

impl CompactSelfPlayGame {
    pub fn write_binary(&self, w: &mut impl Write) -> Result<()> {
        w.write_u64::<LittleEndian>(self.job_id)?;
        w.write_u64::<LittleEndian>(self.epoch_rev)?;
        w.write_u64::<LittleEndian>(self.generation_id)?;
        w.write_u64::<LittleEndian>(self.lease_id)?;
        w.write_u32::<LittleEndian>(self.game_idx)?;

        w.write_u32::<LittleEndian>(self.non_forced_actions.len() as u32)?;
        w.write_all(&self.non_forced_actions)?;

        w.write_u32::<LittleEndian>(self.learner_steps.len() as u32)?;
        for s in &self.learner_steps {
            w.write_u8(s.action_u8)?;
            w.write_u64::<LittleEndian>(s.legal_mask_u64)?;
            w.write_f32::<LittleEndian>(s.behavior_log_prob)?;
            for &v in &s.v_public_pred {
                w.write_f32::<LittleEndian>(v)?;
            }
            match s.v_oracle_pred {
                Some(ov) => {
                    w.write_u8(1)?;
                    for &v in &ov {
                        w.write_f32::<LittleEndian>(v)?;
                    }
                }
                None => w.write_u8(0)?,
            }
            w.write_u8(s.legal_ref_log_probs.len() as u8)?;
            for &lp in &s.legal_ref_log_probs {
                w.write_f32::<LittleEndian>(lp)?;
            }
        }

        w.write_u16::<LittleEndian>(self.post_kyoku_table_v_dps.len() as u16)?;
        for tv in &self.post_kyoku_table_v_dps {
            for &v in tv {
                w.write_f32::<LittleEndian>(v)?;
            }
        }
        Ok(())
    }

    pub fn read_binary(r: &mut impl Read) -> Result<Self> {
        let job_id = r.read_u64::<LittleEndian>()?;
        let epoch_rev = r.read_u64::<LittleEndian>()?;
        let generation_id = r.read_u64::<LittleEndian>()?;
        let lease_id = r.read_u64::<LittleEndian>()?;
        let game_idx = r.read_u32::<LittleEndian>()?;

        let n_acts = r.read_u32::<LittleEndian>()? as usize;
        if n_acts > MAX_STEPS_PER_GAME {
            bail!("CompactSelfPlayGame action count {n_acts} exceeds {MAX_STEPS_PER_GAME}");
        }
        let mut non_forced_actions = vec![0u8; n_acts];
        r.read_exact(&mut non_forced_actions)?;

        let n_steps = r.read_u32::<LittleEndian>()? as usize;
        if n_steps > n_acts {
            bail!("CompactSelfPlayGame learner_steps ({n_steps}) > non_forced_actions ({n_acts})");
        }
        let mut learner_steps = Vec::with_capacity(n_steps);
        for _ in 0..n_steps {
            let action_u8 = r.read_u8()?;
            let legal_mask_u64 = r.read_u64::<LittleEndian>()?;
            let behavior_log_prob = r.read_f32::<LittleEndian>()?;
            let v_public_pred = [
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
            ];
            let has_ora = r.read_u8()? != 0;
            let v_oracle_pred = if has_ora {
                Some([
                    r.read_f32::<LittleEndian>()?,
                    r.read_f32::<LittleEndian>()?,
                    r.read_f32::<LittleEndian>()?,
                    r.read_f32::<LittleEndian>()?,
                ])
            } else {
                None
            };
            let n_ref = r.read_u8()? as usize;
            if n_ref > NUM_ACTIONS {
                bail!("CompactLearnerStep legal_ref_log_probs len {n_ref} > {NUM_ACTIONS}");
            }
            let mut legal_ref_log_probs = Vec::with_capacity(n_ref);
            for _ in 0..n_ref {
                legal_ref_log_probs.push(r.read_f32::<LittleEndian>()?);
            }
            learner_steps.push(CompactLearnerStep {
                action_u8,
                legal_mask_u64,
                behavior_log_prob,
                v_public_pred,
                v_oracle_pred,
                legal_ref_log_probs,
            });
        }

        let n_tv = r.read_u16::<LittleEndian>()? as usize;
        if n_tv > 1024 {
            bail!("CompactSelfPlayGame post_kyoku_table_v_dps len {n_tv} exceeds 1024");
        }
        let mut post_kyoku_table_v_dps = Vec::with_capacity(n_tv);
        for _ in 0..n_tv {
            post_kyoku_table_v_dps.push([
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
                r.read_f32::<LittleEndian>()?,
            ]);
        }

        Ok(Self {
            job_id,
            epoch_rev,
            generation_id,
            lease_id,
            game_idx,
            non_forced_actions,
            learner_steps,
            post_kyoku_table_v_dps,
        })
    }
}

pub(crate) struct CompletedGameOutcome {
    pub(crate) episodes: Vec<PlayerEpisode>,
    pub(crate) kyokus_completed: usize,
    pub(crate) learner_forced_steps: usize,
    pub(crate) opp_indices: [Option<usize>; 4],
    pub(crate) is_learner: [bool; 4],
    pub(crate) final_ranks: [u8; 4],
}

pub(crate) const MAX_CONCURRENT_SELF_PLAY_TABLES: usize = 512;
pub(crate) const MAX_FORWARD_SUBBATCH: usize = 512;

pub(crate) struct PendingPostKyokuBoundary {
    pub(crate) seat_ranges: [Option<(usize, usize)>; 4],
    pub(crate) table_obs_4seat: [[f32; TABLE_OBS_DIM]; 4],
}

/// Evaluate `TableValueHead` on 4-seat kyoku-boundary scoreboard states and project each `4 x 4`
/// table matrix `(seat s in 0..4, rank r in 0..4)` onto the exact doubly-zero-sum subspace
/// (`sum_r v[s][r] == 0` for every seat `s`, AND `sum_s v[s][r] == 0` for every rank `r`).
pub(crate) fn eval_centered_table_values_4seat(
    engine: &InferenceEngine,
    quad_obs: &[[[f32; TABLE_OBS_DIM]; 4]],
    quad_rws: &[RankWeights],
) -> Vec<[[f32; 4]; 4]> {
    debug_assert_eq!(quad_obs.len(), quad_rws.len());
    let n_quads = quad_obs.len();
    if n_quads == 0 {
        return Vec::new();
    }
    let total_flat = n_quads * 4;
    let mut flat_obs = Vec::with_capacity(total_flat);
    let mut flat_conds = Vec::with_capacity(total_flat);
    for (q_obs, &rw) in quad_obs.iter().zip(quad_rws.iter()) {
        flat_obs.extend_from_slice(q_obs);
        flat_conds.extend([V2RewardCond::new(rw, 0.0); 4]);
    }
    let mut flat_outs = Vec::with_capacity(total_flat);
    let mut start = 0usize;
    while start < total_flat {
        let end = (start + MAX_FORWARD_SUBBATCH).min(total_flat);
        let mut part = engine.forward_table_values(&flat_obs[start..end], &flat_conds[start..end]);
        flat_outs.append(&mut part);
        start = end;
    }

    let mut out_quads = Vec::with_capacity(n_quads);
    for quad_raw in flat_outs.as_chunks::<4>().0 {
        let mut col_mean = [0.0f32; 4];
        for row in quad_raw {
            for r in 0..4 {
                col_mean[r] += 0.25 * row[r];
            }
        }
        let mut centered = [[0.0f32; 4]; 4];
        for (dst_row, src_row) in centered.iter_mut().zip(quad_raw.iter()) {
            for r in 0..4 {
                dst_row[r] = src_row[r] - col_mean[r];
            }
            let row_mean = 0.25 * (dst_row[0] + dst_row[1] + dst_row[2] + dst_row[3]);
            for dst in dst_row.iter_mut() {
                *dst -= row_mean;
            }
        }
        out_quads.push(centered);
    }
    out_quads
}

pub(crate) struct ActiveSelfPlayTable {
    pub(crate) orig_game_idx: usize,
    pub(crate) game_id: u64,
    pub(crate) rng: ChaCha8Rng,
    pub(crate) rank_weights: RankWeights,
    pub(crate) seat_cond_weights: [RankWeights; 4],
    pub(crate) opp_indices: [Option<usize>; 4],
    pub(crate) is_learner: [bool; 4],
    pub(crate) game: GameState,
    pub(crate) cur_kyoku_seq: u16,
    pub(crate) kyoku_start_scores: [i32; 4],
    pub(crate) kyoku_step_start_idx: [usize; 4],
    pub(crate) pending_table_queries: Vec<PendingPostKyokuBoundary>,
    pub(crate) seat_steps: [Vec<StepRecord>; 4],
    pub(crate) learner_forced_steps: usize,
    pub(crate) kyokus_completed: usize,
    pub(crate) safety_steps: usize,
}

pub(crate) struct PendingTableDecision {
    pub(crate) table_slot: usize,
    pub(crate) seat: u8,
    pub(crate) kyoku_seq: u16,
    pub(crate) legal_mask: LegalActionMask,
    pub(crate) rank_weights: RankWeights,
    pub(crate) is_micro_followup: bool,
    pub(crate) is_forced: bool,
    pub(crate) is_learner_seat: bool,
    pub(crate) opp_entry_idx: Option<usize>,
    pub(crate) pub_obs: PublicObs,
    pub(crate) ora_obs: Option<HandsOnlyOracleObs>,
}

pub(crate) struct ResolvedTableDecision {
    pub(crate) out: InferenceOutput,
    pub(crate) ref_log_probs: Option<[f32; NUM_ACTIONS]>,
}

pub(crate) fn forward_engine_chunked(
    engine: &InferenceEngine,
    pubs: &[PublicObs],
    oras: Option<&[HandsOnlyOracleObs]>,
    masks: &[LegalActionMask],
    rws: &[RankWeights],
    gating: InferenceGatingConfig,
) -> Vec<InferenceOutput> {
    let n = pubs.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= MAX_FORWARD_SUBBATCH {
        return engine.forward_batch(pubs, oras, masks, rws, gating);
    }
    let mut all = Vec::with_capacity(n);
    let mut start = 0usize;
    while start < n {
        let end = (start + MAX_FORWARD_SUBBATCH).min(n);
        let ora_sub = oras.map(|o| &o[start..end]);
        let mut sub = engine.forward_batch(
            &pubs[start..end],
            ora_sub,
            &masks[start..end],
            &rws[start..end],
            gating,
        );
        all.append(&mut sub);
        start = end;
    }
    all
}

pub(crate) fn init_self_play_table(
    game_idx: usize,
    league: Option<&OpponentLeague>,
    cfg: &SelfPlayConfig,
) -> ActiveSelfPlayTable {
    init_self_play_table_inner(game_idx, cfg, |rng| match league {
        Some(lg) => lg.sample_table_opponents(rng),
        None => ([None; 4], [true; 4]),
    })
}

pub(crate) fn init_self_play_table_from_spec(
    game_idx: usize,
    league_spec: Option<&LeagueSamplingSpec>,
    cfg: &SelfPlayConfig,
) -> ActiveSelfPlayTable {
    init_self_play_table_inner(game_idx, cfg, |rng| match league_spec {
        Some(spec) => spec.sample_table_opponents(rng),
        None => ([None; 4], [true; 4]),
    })
}

fn init_self_play_table_inner(
    game_idx: usize,
    cfg: &SelfPlayConfig,
    sample_opps: impl FnOnce(&mut ChaCha8Rng) -> ([Option<usize>; 4], [bool; 4]),
) -> ActiveSelfPlayTable {
    let game_id = cfg.base_seed.wrapping_add(game_idx as u64);
    let rng_seed = cfg
        .base_seed
        .wrapping_add((game_idx as u64).wrapping_mul(GOLDEN_GAMMA));
    let mut rng = ChaCha8Rng::seed_from_u64(rng_seed);

    // Sample ruleset ONCE per 4-player table so all seats share identical `RulesetConfig` & `RankWeights`.
    let rules = cfg.ruleset_mix.sample_ruleset(&mut rng);
    let rank_weights = rules.rank_weights;
    let (opp_indices, is_learner) = sample_opps(&mut rng);

    let exp_prob = cfg.exploiter_cond_prob.clamp(0.0, 1.0);
    let mut seat_cond_weights = [rank_weights; 4];
    if exp_prob > 0.0 {
        for s in 0..4 {
            if !is_learner[s] && rng.random::<f32>() < exp_prob {
                seat_cond_weights[s] = if rng.random::<bool>() {
                    // Extreme top-hunting exploiter (`sum == 0.0`)
                    RankWeights([3.0, 0.4, -0.8, -2.6])
                } else {
                    // Extreme 4th-avoiding survival exploiter (`sum == 0.0`)
                    RankWeights([1.5, 1.0, 0.5, -3.0])
                };
            }
        }
    }

    let wall_seed = rng.random::<u64>();
    let game = GameState::new(rules, wall_seed);
    let kyoku_start_scores = game.kyoku.scores;
    let seat_steps: [Vec<StepRecord>; 4] = std::array::from_fn(|s| {
        if is_learner[s] {
            Vec::with_capacity(96)
        } else {
            Vec::new()
        }
    });

    ActiveSelfPlayTable {
        orig_game_idx: game_idx,
        game_id,
        rng,
        rank_weights,
        seat_cond_weights,
        opp_indices,
        is_learner,
        game,
        cur_kyoku_seq: 0,
        kyoku_start_scores,
        kyoku_step_start_idx: [0; 4],
        pending_table_queries: Vec::with_capacity(16),
        seat_steps,
        learner_forced_steps: 0,
        kyokus_completed: 0,
        safety_steps: 0,
    }
}

fn settle_completed_self_play_kyokus(table: &mut ActiveSelfPlayTable) {
    while !table.game.is_game_over && table.game.kyoku.phase == DecisionPhase::Finished {
        let post_scores = table.game.kyoku.scores;
        for (s, &post_sc) in post_scores.iter().enumerate() {
            if !table.is_learner[s] {
                continue;
            }
            let start_i = table.kyoku_step_start_idx[s];
            let end_i = table.seat_steps[s].len();
            let net_delta = (post_sc - table.kyoku_start_scores[s]) as f32;
            for step in &mut table.seat_steps[s][start_i..end_i] {
                step.kyoku_net_delta = net_delta;
            }
        }

        table.kyokus_completed += 1;
        table.game.advance_after_kyoku();

        if !table.game.is_game_over {
            let nr = table.game.round_number;
            let nh = table.game.honba;
            let nk = table.game.kyotaku;
            let next_sc = table.game.scores;
            let mut seat_ranges: [Option<(usize, usize)>; 4] = [None; 4];
            let mut any_active_seat = false;
            for s in 0..4usize {
                if !table.is_learner[s] {
                    continue;
                }
                let start_i = table.kyoku_step_start_idx[s];
                let end_i = table.seat_steps[s].len();
                if end_i > start_i {
                    seat_ranges[s] = Some((start_i, end_i));
                    any_active_seat = true;
                }
                table.kyoku_step_start_idx[s] = end_i;
            }
            if any_active_seat {
                let table_obs_4seat: [[f32; TABLE_OBS_DIM]; 4] = std::array::from_fn(|seat| {
                    encode_table_obs(
                        &table.game.rules,
                        nr / 4,
                        nr % 4,
                        nh,
                        nk,
                        next_sc,
                        seat as u8,
                    )
                });
                table.pending_table_queries.push(PendingPostKyokuBoundary {
                    seat_ranges,
                    table_obs_4seat,
                });
            }
            table.cur_kyoku_seq = table.cur_kyoku_seq.saturating_add(1);
            table.kyoku_start_scores = table.game.kyoku.scores;
        } else {
            for s in 0..4usize {
                table.kyoku_step_start_idx[s] = table.seat_steps[s].len();
            }
        }
    }
}

/// Fast-forward any finished kyokus and single-action forced turns on `table`, returning
/// `Some(PendingTableDecision)` when the table next requires a non-forced neural decision,
/// or `Ok(None)` when `table.game.is_game_over`.
///
/// Note on GAE exactness: in both `v1` and `v2` R-NaD GAE (`gamma_t = 1.0, lambda_t = 1.0` across
/// forced states, zero policy/KL loss, and zero RNG draw in `sample_policy_action`), intermediate
/// forced-step value predictions telescope algebraically (`+v_mix[k] - v_mix[k] == 0`), so skipping
/// neural inference on forced turns preserves 100% identical RNG trajectories and GAE targets while
/// cutting GPU forward/backward passes and trajectory RAM by ~40%.
pub(crate) fn advance_table_to_next_neural_decision(
    table_slot: usize,
    table: &mut ActiveSelfPlayTable,
    collect_oracle_obs: bool,
) -> Result<Option<PendingTableDecision>> {
    loop {
        settle_completed_self_play_kyokus(table);
        if table.game.is_game_over {
            return Ok(None);
        }

        table.safety_steps += 1;
        if table.safety_steps > MAX_STEPS_PER_GAME {
            bail!(
                "Self-play game {} exceeded {MAX_STEPS_PER_GAME} decision steps",
                table.game_id
            );
        }

        let mut next_seat_mask: Option<(u8, LegalActionMask)> = None;
        for seat in 0..4u8 {
            let mask = table.game.kyoku.legal_actions(seat);
            if !mask.is_empty() {
                next_seat_mask = Some((seat, mask));
                break;
            }
        }
        let Some((seat, legal_mask)) = next_seat_mask else {
            bail!(
                "No seat had legal actions in non-terminal phase {:?}",
                table.game.kyoku.phase
            );
        };

        let s_idx = seat as usize;
        if legal_mask.is_forced() {
            if table.is_learner[s_idx] {
                table.learner_forced_steps += 1;
            }
            let forced_act = legal_mask
                .first_action()
                .expect("forced legal_mask has 1 action");
            if !table.game.kyoku.apply_action(seat, forced_act) {
                bail!(
                    "Failed to apply forced action {:?} for seat {} in phase {:?}",
                    forced_act,
                    seat,
                    table.game.kyoku.phase
                );
            }
            continue;
        }

        let is_learner_seat = table.is_learner[s_idx];
        let is_micro_followup = table.game.kyoku.phase.is_micro_followup();
        let pub_obs = PublicObs::encode(&table.game.kyoku, seat);
        let ora_obs = if is_learner_seat && collect_oracle_obs {
            Some(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &table.game.kyoku,
                seat,
            )))
        } else {
            None
        };

        return Ok(Some(PendingTableDecision {
            table_slot,
            seat,
            kyoku_seq: table.cur_kyoku_seq,
            legal_mask,
            rank_weights: table.seat_cond_weights[s_idx],
            is_micro_followup,
            is_forced: false,
            is_learner_seat,
            opp_entry_idx: table.opp_indices[s_idx],
            pub_obs,
            ora_obs,
        }));
    }
}

pub(crate) fn finalize_table_outcome(table: ActiveSelfPlayTable) -> Result<CompletedGameOutcome> {
    let final_ranks = table
        .game
        .final_ranks
        .ok_or_else(|| anyhow::anyhow!("completed game missing final_ranks"))?;
    let final_utilities = table
        .game
        .final_utilities
        .ok_or_else(|| anyhow::anyhow!("completed game missing final_utilities"))?;
    let term_v_dps =
        compute_terminal_v_dp(&table.game.rules, table.game.scores, table.game.kyotaku);

    let mut episodes = Vec::with_capacity(4);
    for (s_idx, mut steps) in table.seat_steps.into_iter().enumerate() {
        if !table.is_learner[s_idx] {
            continue;
        }
        let seat_term_v = term_v_dps[s_idx];
        let seat_term_u = final_utilities[s_idx];
        for step in &mut steps {
            step.terminal_v_dp = seat_term_v;
            step.terminal_utility = seat_term_u;
        }
        // Release power-of-two Vec growth slack (~40-45% RAM reduction across 1,024-game rollouts).
        steps.shrink_to_fit();
        episodes.push(PlayerEpisode {
            game_id: table.game_id,
            seat: s_idx as u8,
            rank_weights: table.rank_weights,
            final_rank: final_ranks[s_idx],
            final_utility: seat_term_u,
            steps,
        });
    }

    Ok(CompletedGameOutcome {
        episodes,
        kyokus_completed: table.kyokus_completed,
        learner_forced_steps: table.learner_forced_steps,
        opp_indices: table.opp_indices,
        is_learner: table.is_learner,
        final_ranks,
    })
}

/// Rolling vectorized multi-table lockstep runner keeping up to `MAX_CONCURRENT_SELF_PLAY_TABLES` games
/// active simultaneously and immediately replenishing completed table slots so GPU `forward_batch` stays
/// saturated without end-of-wave straggler tail decay, while preserving 100% per-table `ChaCha8Rng`
/// determinism and exact `0..cfg.num_games` output ordering.
fn run_all_vectorized_games(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    league: Option<&OpponentLeague>,
    cfg: &SelfPlayConfig,
) -> Result<Vec<CompletedGameOutcome>> {
    let total_games = cfg.num_games;
    if total_games == 0 {
        return Ok(Vec::new());
    }
    let gating = InferenceGatingConfig::default();
    let learner_eng = learner.engine();
    let anchor_eng = ref_anchor.map(|c| c.engine());
    let num_league_entries = league.map_or(0, |lg| lg.len());

    let num_slots = total_games.min(MAX_CONCURRENT_SELF_PLAY_TABLES);
    let mut slots: Vec<Option<ActiveSelfPlayTable>> = (0..num_slots)
        .into_par_iter()
        .map(|game_idx| Some(init_self_play_table(game_idx, league, cfg)))
        .collect();
    let mut next_game_idx = num_slots;
    let mut finished_tables: Vec<Option<ActiveSelfPlayTable>> =
        (0..total_games).map(|_| None).collect();

    loop {
        let mut slot_decisions: Vec<Option<PendingTableDecision>> =
            (0..num_slots).map(|_| None).collect();

        let first_pass: Vec<(usize, Option<PendingTableDecision>)> = slots
            .par_iter_mut()
            .enumerate()
            .filter_map(|(slot_idx, slot_opt)| {
                slot_opt.as_mut().map(|tbl| {
                    advance_table_to_next_neural_decision(slot_idx, tbl, cfg.collect_oracle_obs)
                        .map(|dec| (slot_idx, dec))
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut to_replenish = Vec::new();
        for (slot_idx, dec_opt) in first_pass {
            if let Some(dec) = dec_opt {
                slot_decisions[slot_idx] = Some(dec);
            } else {
                let done_tbl = slots[slot_idx].take().expect("finished slot was occupied");
                let orig_idx = done_tbl.orig_game_idx;
                finished_tables[orig_idx] = Some(done_tbl);
                if next_game_idx < total_games {
                    to_replenish.push((slot_idx, next_game_idx));
                    next_game_idx += 1;
                }
            }
        }

        while !to_replenish.is_empty() {
            let batch_to_init = std::mem::take(&mut to_replenish);
            let newly_ready: Vec<(usize, ActiveSelfPlayTable, Option<PendingTableDecision>)> =
                batch_to_init
                    .into_par_iter()
                    .map(|(slot_idx, game_idx)| -> Result<_> {
                        let mut tbl = init_self_play_table(game_idx, league, cfg);
                        let dec = advance_table_to_next_neural_decision(
                            slot_idx,
                            &mut tbl,
                            cfg.collect_oracle_obs,
                        )?;
                        Ok((slot_idx, tbl, dec))
                    })
                    .collect::<Result<Vec<_>>>()?;
            for (slot_idx, tbl, dec_opt) in newly_ready {
                if let Some(dec) = dec_opt {
                    slots[slot_idx] = Some(tbl);
                    slot_decisions[slot_idx] = Some(dec);
                } else {
                    let orig_idx = tbl.orig_game_idx;
                    finished_tables[orig_idx] = Some(tbl);
                    if next_game_idx < total_games {
                        to_replenish.push((slot_idx, next_game_idx));
                        next_game_idx += 1;
                    }
                }
            }
        }

        let pending: Vec<PendingTableDecision> = slot_decisions.into_iter().flatten().collect();
        if pending.is_empty() {
            break;
        }

        let p_len = pending.len();
        let mut resolved: Vec<Option<ResolvedTableDecision>> = (0..p_len).map(|_| None).collect();

        // 1. Coalesce all learner decisions (plus any fallback opponent decisions) into ONE large batch
        let mut lrn_indices = Vec::with_capacity(p_len);
        let mut lrn_pubs = Vec::with_capacity(p_len);
        let mut lrn_oras = cfg.collect_oracle_obs.then(|| Vec::with_capacity(p_len));
        let mut lrn_masks = Vec::with_capacity(p_len);
        let mut lrn_rws = Vec::with_capacity(p_len);

        let mut opp_buckets: Vec<Vec<usize>> = vec![Vec::new(); num_league_entries];

        for (p_idx, req) in pending.iter().enumerate() {
            if req.is_learner_seat {
                lrn_indices.push(p_idx);
                lrn_pubs.push(req.pub_obs.clone());
                if let Some(ref mut oras_vec) = lrn_oras {
                    oras_vec.push(
                        req.ora_obs
                            .clone()
                            .expect("learner decision collected ora_obs"),
                    );
                }
                lrn_masks.push(req.legal_mask);
                lrn_rws.push(req.rank_weights);
            } else if let Some(e_idx) = req.opp_entry_idx
                && e_idx < num_league_entries
            {
                opp_buckets[e_idx].push(p_idx);
            } else {
                // Fallback to learner engine without Oracle observations
                opp_buckets.resize(num_league_entries + 1, Vec::new());
                opp_buckets[num_league_entries].push(p_idx);
            }
        }

        if !lrn_indices.is_empty() {
            let lrn_outs = forward_engine_chunked(
                learner_eng,
                &lrn_pubs,
                lrn_oras.as_deref(),
                &lrn_masks,
                &lrn_rws,
                gating,
            );
            if let Some(a_eng) = anchor_eng {
                let anc_outs =
                    forward_engine_chunked(a_eng, &lrn_pubs, None, &lrn_masks, &lrn_rws, gating);
                for ((&p_idx, out), a_out) in lrn_indices.iter().zip(lrn_outs).zip(anc_outs) {
                    resolved[p_idx] = Some(ResolvedTableDecision {
                        out,
                        ref_log_probs: Some(a_out.masked_log_probs),
                    });
                }
            } else {
                for (&p_idx, out) in lrn_indices.iter().zip(lrn_outs) {
                    resolved[p_idx] = Some(ResolvedTableDecision {
                        out,
                        ref_log_probs: None,
                    });
                }
            }
        }

        // 2. Coalesce each active historical opponent snapshot into ONE batched forward call
        for (b_idx, bucket) in opp_buckets.into_iter().enumerate() {
            if bucket.is_empty() {
                continue;
            }
            let opp_eng = if b_idx < num_league_entries {
                league
                    .and_then(|lg| lg.entries().get(b_idx))
                    .map(|e| e.client.engine())
                    .unwrap_or(learner_eng)
            } else {
                learner_eng
            };
            let mut b_pubs = Vec::with_capacity(bucket.len());
            let mut b_masks = Vec::with_capacity(bucket.len());
            let mut b_rws = Vec::with_capacity(bucket.len());
            for &p_idx in &bucket {
                let req = &pending[p_idx];
                b_pubs.push(req.pub_obs.clone());
                b_masks.push(req.legal_mask);
                b_rws.push(req.rank_weights);
            }
            let b_outs = forward_engine_chunked(opp_eng, &b_pubs, None, &b_masks, &b_rws, gating);
            for (&p_idx, out) in bucket.iter().zip(b_outs) {
                resolved[p_idx] = Some(ResolvedTableDecision {
                    out,
                    ref_log_probs: None,
                });
            }
        }

        // 3. Apply sampled actions and record learner `StepRecord`s in parallel across active slots.
        let mut by_slot: Vec<Option<(PendingTableDecision, ResolvedTableDecision)>> =
            (0..num_slots).map(|_| None).collect();
        for (req, res_opt) in pending.into_iter().zip(resolved) {
            let slot = req.table_slot;
            by_slot[slot] = Some((req, res_opt.expect("every pending decision resolved")));
        }

        slots
            .par_iter_mut()
            .zip(by_slot.into_par_iter())
            .try_for_each(|(slot_opt, item_opt)| -> Result<()> {
                let (Some(tbl), Some((req, res))) = (slot_opt.as_mut(), item_opt) else {
                    return Ok(());
                };
                let (action, behavior_log_prob) =
                    sample_policy_action(&res.out, req.legal_mask, cfg.temperature, &mut tbl.rng);
                if req.is_learner_seat {
                    let ref_lp = res.ref_log_probs.unwrap_or(res.out.masked_log_probs);
                    tbl.seat_steps[req.seat as usize].push(StepRecord {
                        game_id: tbl.game_id,
                        seat: req.seat,
                        kyoku_seq: req.kyoku_seq,
                        is_micro_followup: req.is_micro_followup,
                        is_forced: req.is_forced,
                        pub_obs: req.pub_obs,
                        ora_obs: req.ora_obs,
                        rank_weights: req.rank_weights,
                        legal_mask: req.legal_mask,
                        action,
                        behavior_log_prob,
                        ref_log_probs: ref_lp,
                        v_public_pred: res.out.v_dp,
                        v_oracle_pred: res.out.oracle_v_dp,
                        kyoku_net_delta: 0.0,
                        post_kyoku_table_v_dp: None,
                        terminal_v_dp: [0.0; 4],
                        terminal_utility: 0.0,
                    });
                }
                if !tbl.game.kyoku.apply_action(req.seat, action) {
                    bail!(
                        "Failed to apply legal action {:?} for seat {} in phase {:?}",
                        action,
                        req.seat,
                        tbl.game.kyoku.phase
                    );
                }
                Ok(())
            })?;
    }

    let mut tables: Vec<ActiveSelfPlayTable> = finished_tables
        .into_iter()
        .enumerate()
        .map(|(idx, t_opt)| {
            t_opt.unwrap_or_else(|| panic!("self-play game {idx} did not reach completion"))
        })
        .collect();

    // Batch-evaluate 4-seat doubly-zero-sum centered `TableValueHead` (`V_table(s_{table, j+1}, Δw)`) across all non-terminal kyoku boundaries.
    if learner_eng.config().generation == janri_nn::ModelGeneration::V2 {
        let total_boundaries: usize = tables.iter().map(|t| t.pending_table_queries.len()).sum();
        if total_boundaries > 0 {
            let mut tv_meta = Vec::with_capacity(total_boundaries);
            let mut quad_obs = Vec::with_capacity(total_boundaries);
            let mut quad_rws = Vec::with_capacity(total_boundaries);
            for (g_idx, tbl) in tables.iter().enumerate() {
                for q in &tbl.pending_table_queries {
                    tv_meta.push((g_idx, q.seat_ranges));
                    quad_obs.push(q.table_obs_4seat);
                    quad_rws.push(tbl.rank_weights);
                }
            }
            let centered_quads =
                eval_centered_table_values_4seat(learner_eng, &quad_obs, &quad_rws);
            for ((g_idx, seat_ranges), centered_4) in tv_meta.into_iter().zip(centered_quads) {
                for (s_idx, range_opt) in seat_ranges.into_iter().enumerate() {
                    if let Some((step_start, step_end)) = range_opt {
                        let tv = centered_4[s_idx];
                        for step in &mut tables[g_idx].seat_steps[s_idx][step_start..step_end] {
                            step.post_kyoku_table_v_dp = Some(tv);
                        }
                    }
                }
            }
        }
    }

    tables
        .into_par_iter()
        .map(finalize_table_outcome)
        .collect::<Result<Vec<_>>>()
}

/// Run `cfg.num_games` self-play games in vectorized multi-table lockstep across Rayon + coalesced GPU batches,
/// collecting learner [`PlayerEpisode`]s and aggregated [`SelfPlayStats`].
pub fn run_self_play_games(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    league: Option<&OpponentLeague>,
    cfg: &SelfPlayConfig,
) -> Result<(Vec<PlayerEpisode>, SelfPlayStats)> {
    let outcomes = run_all_vectorized_games(learner, ref_anchor, league, cfg)?;
    Ok(aggregate_self_play_outcomes(outcomes))
}

/// Run `cfg.num_games` self-play games in vectorized multi-table lockstep and deterministically update
/// `league` (`games_played`, `win_score_ema`, and 4-player pairwise Elo) across all completed games.
pub fn run_self_play_games_updating_league(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &SelfPlayConfig,
) -> Result<(Vec<PlayerEpisode>, SelfPlayStats)> {
    let outcomes = {
        let league_ref: Option<&OpponentLeague> = league.as_deref();
        run_all_vectorized_games(learner, ref_anchor, league_ref, cfg)?
    };

    if let Some(lg) = league.as_mut() {
        for out in &outcomes {
            lg.record_game_outcome(&out.opp_indices, &out.is_learner, out.final_ranks);
        }
    }

    Ok(aggregate_self_play_outcomes(outcomes))
}

pub(crate) fn aggregate_self_play_outcomes(
    outcomes: Vec<CompletedGameOutcome>,
) -> (Vec<PlayerEpisode>, SelfPlayStats) {
    let games_completed = outcomes.len();
    let mut kyokus_completed = 0usize;
    let mut active_steps = 0usize;
    let mut micro_followup_steps = 0usize;
    let mut forced_steps = 0usize;
    let mut learner_rank_counts = [0usize; 4];
    let mut utility_sum = 0.0_f64;

    let total_episodes: usize = outcomes.iter().map(|o| o.episodes.len()).sum();
    let mut all_episodes = Vec::with_capacity(total_episodes);

    for out in outcomes {
        kyokus_completed += out.kyokus_completed;
        forced_steps += out.learner_forced_steps;
        for ep in out.episodes {
            let ep_total = ep.steps.len();
            let ep_active = ep.active_steps();
            let ep_micro = ep.micro_followup_steps();
            active_steps += ep_active;
            forced_steps += ep_total - ep_active;
            micro_followup_steps += ep_micro;

            let r = (ep.final_rank as usize).min(3);
            learner_rank_counts[r] += 1;
            utility_sum += ep.final_utility as f64;
            all_episodes.push(ep);
        }
    }
    let total_steps = active_steps + forced_steps;

    let mean_learner_utility = if all_episodes.is_empty() {
        0.0
    } else {
        (utility_sum / (all_episodes.len() as f64)) as f32
    };

    let stats = SelfPlayStats {
        games_completed,
        kyokus_completed,
        total_steps,
        active_steps,
        micro_followup_steps,
        forced_steps,
        mean_learner_utility,
        learner_rank_counts,
    };

    (all_episodes, stats)
}

/// Deterministically replay a [`CompactSelfPlayGame`] returned by a remote Worker on CPU,
/// reconstructing full [`StepRecord`]s (`PublicObs` + `HandsOnlyOracleObs`) with zero GPU forward calls.
pub(crate) fn replay_compact_self_play_game(
    pkt: &CompactSelfPlayGame,
    league_spec: Option<&LeagueSamplingSpec>,
    cfg: &SelfPlayConfig,
) -> Result<CompletedGameOutcome> {
    let mut tbl = init_self_play_table_from_spec(pkt.game_idx as usize, league_spec, cfg);
    let mut act_cursor = 0usize;
    let mut lrn_cursor = 0usize;

    while let Some(req) =
        advance_table_to_next_neural_decision(0, &mut tbl, cfg.collect_oracle_obs)?
    {
        if act_cursor >= pkt.non_forced_actions.len() {
            bail!(
                "CompactSelfPlayGame (game_idx={}) truncated non_forced_actions at cursor {act_cursor}",
                pkt.game_idx
            );
        }
        let act_u8 = pkt.non_forced_actions[act_cursor];
        act_cursor += 1;
        if act_u8 as usize >= NUM_ACTIONS {
            bail!("CompactSelfPlayGame action index {act_u8} >= {NUM_ACTIONS}");
        }
        let action = Action(act_u8);
        if !req.legal_mask.contains(action) {
            bail!(
                "CompactSelfPlayGame illegal action {:?} for mask {:012x} at seat {}",
                action,
                req.legal_mask.0,
                req.seat
            );
        }

        if req.is_learner_seat {
            if lrn_cursor >= pkt.learner_steps.len() {
                bail!(
                    "CompactSelfPlayGame (game_idx={}) truncated learner_steps at cursor {lrn_cursor}",
                    pkt.game_idx
                );
            }
            let cs = &pkt.learner_steps[lrn_cursor];
            lrn_cursor += 1;
            if cs.action_u8 != act_u8 || cs.legal_mask_u64 != req.legal_mask.0 {
                bail!(
                    "CompactLearnerStep mismatch at step {}: expected (act={}, mask={:012x}), got (act={}, mask={:012x})",
                    lrn_cursor - 1,
                    act_u8,
                    req.legal_mask.0,
                    cs.action_u8,
                    cs.legal_mask_u64
                );
            }
            let expected_ref_len = req.legal_mask.count() as usize;
            if cs.legal_ref_log_probs.len() != expected_ref_len {
                bail!(
                    "CompactLearnerStep legal_ref_log_probs len {} != legal_mask.count() {}",
                    cs.legal_ref_log_probs.len(),
                    expected_ref_len
                );
            }
            let mut ref_log_probs = [f32::NEG_INFINITY; NUM_ACTIONS];
            for (legal_act, &lp) in req.legal_mask.iter().zip(cs.legal_ref_log_probs.iter()) {
                ref_log_probs[legal_act.index()] = lp;
            }
            tbl.seat_steps[req.seat as usize].push(StepRecord {
                game_id: tbl.game_id,
                seat: req.seat,
                kyoku_seq: req.kyoku_seq,
                is_micro_followup: req.is_micro_followup,
                is_forced: false,
                pub_obs: req.pub_obs,
                ora_obs: req.ora_obs,
                rank_weights: req.rank_weights,
                legal_mask: req.legal_mask,
                action,
                behavior_log_prob: cs.behavior_log_prob,
                ref_log_probs,
                v_public_pred: cs.v_public_pred,
                v_oracle_pred: cs.v_oracle_pred,
                kyoku_net_delta: 0.0,
                post_kyoku_table_v_dp: None,
                terminal_v_dp: [0.0; 4],
                terminal_utility: 0.0,
            });
        }

        if !tbl.game.kyoku.apply_action(req.seat, action) {
            bail!(
                "Failed applying replayed action {:?} for seat {} in phase {:?}",
                action,
                req.seat,
                tbl.game.kyoku.phase
            );
        }
    }

    if act_cursor != pkt.non_forced_actions.len() || lrn_cursor != pkt.learner_steps.len() {
        bail!(
            "CompactSelfPlayGame trailing unused records: acts {act_cursor}/{}, learner_steps {lrn_cursor}/{}",
            pkt.non_forced_actions.len(),
            pkt.learner_steps.len()
        );
    }

    if !pkt.post_kyoku_table_v_dps.is_empty() {
        let expected_tv_len: usize = tbl
            .pending_table_queries
            .iter()
            .map(|q| q.seat_ranges.iter().filter(|r| r.is_some()).count())
            .sum();
        if pkt.post_kyoku_table_v_dps.len() != expected_tv_len {
            bail!(
                "CompactSelfPlayGame post_kyoku_table_v_dps len {} != expected active seat ranges {expected_tv_len}",
                pkt.post_kyoku_table_v_dps.len()
            );
        }
        let mut tv_iter = pkt.post_kyoku_table_v_dps.iter().copied();
        for q in &tbl.pending_table_queries {
            for (s_idx, range_opt) in q.seat_ranges.iter().copied().enumerate() {
                if let Some((step_start, step_end)) = range_opt {
                    let tv = tv_iter.next().expect("checked expected_tv_len");
                    for step in &mut tbl.seat_steps[s_idx][step_start..step_end] {
                        step.post_kyoku_table_v_dp = Some(tv);
                    }
                }
            }
        }
    }

    finalize_table_outcome(tbl)
}

/// Replay a [`CompactSelfPlayGame`] and return its reconstructed [`PlayerEpisode`]s.
pub fn replay_compact_self_play_episodes(
    pkt: &CompactSelfPlayGame,
    league_spec: Option<&LeagueSamplingSpec>,
    cfg: &SelfPlayConfig,
) -> Result<Vec<PlayerEpisode>> {
    Ok(replay_compact_self_play_game(pkt, league_spec, cfg)?.episodes)
}
