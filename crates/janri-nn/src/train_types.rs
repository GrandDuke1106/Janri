//! Shared training minibatch containers, optimizer LLRD/weight-decay schedules,
//! step metrics, and pure-Rust CPU head-calibration smoke trainer.

use crate::config::{InferenceGatingConfig, LN_WAIT_POS_WEIGHT, ModelConfig, V2_ENDING_CLASSES};
use crate::ftt_v2::V2RingHistory;
use crate::params::{JanriWeights, ParamGroupKind};
use crate::pure_cpu::PureCpuEngine;
use anyhow::{Result, bail};
use janri_core::{
    LegalActionMask, MAX_PUBLIC_EVENTS, NUM_ACTIONS, NUM_V2_ACTIONS, RankWeights, V2LegalMask,
};
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_FLOATS,
    PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_FLOATS, PublicObs, TABLE_OBS_DIM, V2_CONT_DIM,
    V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_FLOATS, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs, V2OracleObs,
};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const fn default_v2_side_lr_mult() -> f64 {
    3.5
}

/// Optimizer group hyperparameters for LLRD (`0.88^d`), `v2` side-branch wakeup, and decoupled 2D AdamW weight decay.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct OptimGroupConfig {
    /// Per-layer learning rate decay `0.88^depth` from top of backbone (`1.0` disables LLRD).
    pub llrd_decay: f64,
    /// Multiplier `lr_policy / base_lr` for `PolicyHead`.
    pub policy_lr_mult: f64,
    /// Multiplier `lr_v2_side / base_lr` for newly initialized `v2.*` side-branches (`3.5x` by default in online RL).
    #[serde(default = "default_v2_side_lr_mult")]
    pub v2_side_lr_mult: f64,
    /// Multiplier `lr_critic / base_lr` for `ValueHead`, `AdvHead`, `AuxHiddenHead`, `v2.table_value`, `v2.hl_gauss`, `v2.oracle_critic`.
    pub critic_lr_mult: f64,
    /// Decoupled AdamW weight decay on 2D matrices in Stem/Backbone/Pool/PolicyHead/V2SideBranch.
    pub backbone_policy_wd_2d: f64,
    /// Decoupled AdamW weight decay on 2D matrices in Critic/Aux heads.
    pub critic_wd_2d: f64,
}

impl OptimGroupConfig {
    /// Foundation SL schedule (`peak_lr = 6e-4 -> 6e-5`, uniform LR, `weight_decay = 0.05` on 2D matrices).
    pub const fn foundation_sl() -> Self {
        Self {
            llrd_decay: 1.0,
            policy_lr_mult: 1.0,
            v2_side_lr_mult: 1.0,
            critic_lr_mult: 1.0,
            backbone_policy_wd_2d: 0.05,
            critic_wd_2d: 0.05,
        }
    }

    /// Stage 4 Offline MPO & Empirical-Bayes `AdvHead` calibration schedule.
    pub const fn offline_mpo() -> Self {
        Self {
            llrd_decay: 0.88,
            policy_lr_mult: 1.0,
            v2_side_lr_mult: 1.0,
            critic_lr_mult: 4.0,
            backbone_policy_wd_2d: 0.0,
            critic_wd_2d: 1e-4,
        }
    }

    /// Online RL (`v1` KL-PPO and `v2` Multi-Ruleset `R-NaD`) schedule:
    /// `base_lr = lr_top_backbone = 1.5e-5`, `lr_policy = 1.5e-5` (`1.0x`), `lr_v2_side = 5.25e-5` (`3.5x`),
    /// `lr_critic = 1.2e-4` (`8.0x`), `llrd_decay = 0.88`, `wd = 0.0` on backbone/policy, `wd = 1e-4` on 2D critic/aux matrices.
    pub const fn online_rl() -> Self {
        Self {
            llrd_decay: 0.88,
            policy_lr_mult: 1.0,
            v2_side_lr_mult: 3.5,
            critic_lr_mult: 8.0,
            backbone_policy_wd_2d: 0.0,
            critic_wd_2d: 1e-4,
        }
    }

    /// Compute `(param_lr_mults, param_wds)` aligned 1:1 with `weights.tensors`.
    pub fn build_param_schedules(&self, weights: &JanriWeights) -> (Vec<f64>, Vec<f64>) {
        self.build_param_schedules_for_phase(weights, false)
    }

    /// Compute `(param_lr_mults, param_wds)` with optional Actor (`Stem/Backbone/Pool/PolicyHead`) freezing
    /// during `warmup_critic_epochs` (`freeze_actor == true` updates only `CriticOrAuxHead`).
    pub fn build_param_schedules_for_phase(
        &self,
        weights: &JanriWeights,
        freeze_actor: bool,
    ) -> (Vec<f64>, Vec<f64>) {
        let nl = weights.config.num_layers;
        let mut lr_mults = Vec::with_capacity(weights.tensors.len());
        let mut wds = Vec::with_capacity(weights.tensors.len());

        for pt in &weights.tensors {
            let (kind, is_2d) = JanriWeights::classify_param(&pt.name, &pt.shape);
            let lr_m = if freeze_actor && !matches!(kind, ParamGroupKind::CriticOrAuxHead) {
                0.0
            } else {
                match kind {
                    ParamGroupKind::Pool => 1.0,
                    ParamGroupKind::BackboneBlock { layer_idx } => {
                        let depth = nl.saturating_sub(layer_idx) as i32;
                        self.llrd_decay.powi(depth)
                    }
                    ParamGroupKind::Stem => self.llrd_decay.powi((nl + 1) as i32),
                    ParamGroupKind::PolicyHead => self.policy_lr_mult,
                    ParamGroupKind::CriticOrAuxHead => self.critic_lr_mult,
                }
            };
            let wd = if !is_2d {
                0.0
            } else if matches!(kind, ParamGroupKind::CriticOrAuxHead) {
                self.critic_wd_2d
            } else {
                self.backbone_policy_wd_2d
            };
            lr_mults.push(lr_m);
            wds.push(wd);
        }

        (lr_mults, wds)
    }
}

/// Contiguous Structure-of-Arrays minibatch for Foundation SL.
#[derive(Clone, Debug)]
pub struct SlBatch {
    pub batch_size: usize,
    pub pub_sp: Vec<f32>,
    pub pub_gl: Vec<f32>,
    pub delta_w: Vec<f32>,
    pub legal_masks: Vec<u64>,
    /// Target action probability vector (`1-hot` or label-smoothed over legal actions).
    pub target_policy: Vec<f32>,
    /// Zero-sum 4-rank offset `target_v_dp[4]`.
    pub target_v_dp: Vec<f32>,
    /// `[3, 34]` flattened (`102` floats) binary `0/1` opponent tenpai wait labels.
    pub target_wait: Vec<f32>,
    /// Optional `[3, 34]` flattened (`102` floats) binary opponent hand ownership labels for Foundation SL.
    pub target_owns: Option<Vec<f32>>,
}

impl SlBatch {
    pub fn with_capacity(cap: usize, include_owns: bool) -> Self {
        Self {
            batch_size: 0,
            pub_sp: Vec::with_capacity(cap * PUBLIC_SPATIAL_FLOATS),
            pub_gl: Vec::with_capacity(cap * PUBLIC_GLOBAL_DIM),
            delta_w: Vec::with_capacity(cap * 4),
            legal_masks: Vec::with_capacity(cap),
            target_policy: Vec::with_capacity(cap * NUM_ACTIONS),
            target_v_dp: Vec::with_capacity(cap * 4),
            target_wait: Vec::with_capacity(cap * 3 * NUM_TILE_TOKENS),
            target_owns: include_owns.then(|| Vec::with_capacity(cap * 3 * NUM_TILE_TOKENS)),
        }
    }

    pub fn clear(&mut self) {
        self.batch_size = 0;
        self.pub_sp.clear();
        self.pub_gl.clear();
        self.delta_w.clear();
        self.legal_masks.clear();
        self.target_policy.clear();
        self.target_v_dp.clear();
        self.target_wait.clear();
        if let Some(owns) = &mut self.target_owns {
            owns.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        obs: &PublicObs,
        rank_weights: RankWeights,
        legal_mask: LegalActionMask,
        target_policy: &[f32; NUM_ACTIONS],
        target_v_dp: &[f32; 4],
        target_wait: &[[f32; NUM_TILE_TOKENS]; 3],
        target_owns: Option<&[[f32; NUM_TILE_TOKENS]; 3]>,
    ) {
        self.batch_size += 1;
        self.pub_sp.extend_from_slice(&obs.spatial);
        self.pub_gl.extend_from_slice(&obs.global);
        self.delta_w
            .extend_from_slice(&rank_weights.delta_from_tenhou());
        self.legal_masks.push(legal_mask.0);
        self.target_policy.extend_from_slice(target_policy);
        self.target_v_dp.extend_from_slice(target_v_dp);
        for row in target_wait {
            self.target_wait.extend_from_slice(row);
        }
        if let (Some(dst), Some(src)) = (&mut self.target_owns, target_owns) {
            for row in src {
                dst.extend_from_slice(row);
            }
        }
    }
}

/// Metrics returned by a Foundation SL step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct SlStepMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub wait_loss: f32,
    pub grad_norm: f32,
    #[serde(default)]
    pub top1_acc: f32,
}

/// Contiguous Structure-of-Arrays minibatch for Stage 4 Offline MPO & `AdvHead` calibration.
#[derive(Clone, Debug)]
pub struct MpoBatch {
    pub batch_size: usize,
    pub pub_sp: Vec<f32>,
    pub pub_gl: Vec<f32>,
    pub delta_w: Vec<f32>,
    pub legal_masks: Vec<u64>,
    pub actions: Vec<i64>,
    pub target_adv: Vec<f32>,
    pub target_v_dp: Vec<f32>,
    pub prior_log_probs: Vec<f32>,
}

impl MpoBatch {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            batch_size: 0,
            pub_sp: Vec::with_capacity(cap * PUBLIC_SPATIAL_FLOATS),
            pub_gl: Vec::with_capacity(cap * PUBLIC_GLOBAL_DIM),
            delta_w: Vec::with_capacity(cap * 4),
            legal_masks: Vec::with_capacity(cap),
            actions: Vec::with_capacity(cap),
            target_adv: Vec::with_capacity(cap),
            target_v_dp: Vec::with_capacity(cap * 4),
            prior_log_probs: Vec::with_capacity(cap * NUM_ACTIONS),
        }
    }

    pub fn clear(&mut self) {
        self.batch_size = 0;
        self.pub_sp.clear();
        self.pub_gl.clear();
        self.delta_w.clear();
        self.legal_masks.clear();
        self.actions.clear();
        self.target_adv.clear();
        self.target_v_dp.clear();
        self.prior_log_probs.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        obs: &PublicObs,
        rank_weights: RankWeights,
        legal_mask: LegalActionMask,
        action: usize,
        target_adv: f32,
        target_v_dp: &[f32; 4],
        prior_log_probs: &[f32; NUM_ACTIONS],
    ) {
        self.batch_size += 1;
        self.pub_sp.extend_from_slice(&obs.spatial);
        self.pub_gl.extend_from_slice(&obs.global);
        self.delta_w
            .extend_from_slice(&rank_weights.delta_from_tenhou());
        self.legal_masks.push(legal_mask.0);
        self.actions.push(action as i64);
        self.target_adv.push(target_adv);
        self.target_v_dp.extend_from_slice(target_v_dp);
        self.prior_log_probs.extend_from_slice(prior_log_probs);
    }
}

/// Metrics returned by an Offline MPO & `AdvHead` calibration step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct MpoStepMetrics {
    pub mpo_policy_loss: f32,
    pub adv_loss: f32,
    pub value_loss: f32,
    pub grad_norm: f32,
    #[serde(default)]
    pub top1_acc: f32,
}

/// Contiguous Structure-of-Arrays minibatch for Online RL (`v1` KL-PPO & `v2` Multi-Ruleset `R-NaD`).
#[derive(Clone, Debug)]
pub struct RlBatch {
    pub batch_size: usize,
    pub pub_sp: Vec<f32>,
    pub pub_gl: Vec<f32>,
    pub v2_sp: Vec<f32>,
    pub v2_gl: Vec<f32>,
    pub events_u32: Vec<u32>,
    pub event_lens: Vec<u8>,
    pub table_obs: Vec<f32>,
    pub delta_w: Vec<f32>,
    pub rank_w: Vec<f32>,
    pub legal_masks: Vec<u64>,
    pub actions: Vec<i64>,
    pub old_log_probs: Vec<f32>,
    pub ref_log_probs: Vec<f32>,
    pub advantages: Vec<f32>,
    pub raw_advantages: Vec<f32>,
    pub target_v_dp: Vec<f32>,
    pub terminal_v_dp: Vec<f32>,
    pub kyoku_net_delta: Vec<f32>,
    /// Per-step inverse kyoku step-count weight `1.0 / K` (`1.0` default) so every `(game, seat, kyoku)`
    /// contributes equal `1.0` weight to `TableValueHead` and `HL-Gauss` regardless of post-Riichi skipped turns.
    pub kyoku_step_weights: Vec<f32>,
    pub actor_active_mask: Vec<f32>,
    pub kl_active_mask: Vec<f32>,
    pub ora_sp: Option<Vec<f32>>,
    pub ora_gl: Option<Vec<f32>>,
    /// Direct active-state Shannon entropy bonus coefficient (`>= 0.0`, activated by `Entropy Guard` when entropy drops below floor).
    pub entropy_bonus_coef: f32,
}

/// Borrowed view of one prepared online RL sample for parallel vectorized [`RlBatch::pack_v2_parallel`] gathering.
#[derive(Clone, Copy)]
pub struct RlSampleView<'a> {
    pub pub_obs: &'a PublicObs,
    pub ora_obs: Option<&'a HandsOnlyOracleObs>,
    pub rank_weights: RankWeights,
    pub legal_mask: LegalActionMask,
    pub action: usize,
    pub old_log_prob: f32,
    pub ref_log_probs: &'a [f32; NUM_ACTIONS],
    pub advantage: f32,
    pub raw_advantage: f32,
    pub target_v_dp: &'a [f32; 4],
    pub terminal_v_dp: &'a [f32; 4],
    pub kyoku_net_delta: f32,
    pub kyoku_step_weight: f32,
    pub is_actor_active: bool,
    pub is_kl_active: bool,
}

impl RlBatch {
    /// Gather `real_count` scattered RL samples in parallel across Rayon threads into `padded_batch_size`
    /// (`padded_batch_size >= real_count > 0`), filling any tail `real_count..padded_batch_size` slots
    /// with zero-weight dummy rows (`actor_active_mask = -1.0`, `kl_active_mask = 0.0`, `legal_mask = 1`)
    /// so static-shape GPU CUDA Graphs never need to recapture on epoch remainder minibatches.
    pub fn pack_v2_parallel<'a, F>(
        &mut self,
        padded_batch_size: usize,
        real_count: usize,
        include_oracle: bool,
        fetch: F,
    ) where
        F: Fn(usize) -> RlSampleView<'a> + Sync,
    {
        assert!(real_count > 0 && padded_batch_size >= real_count);
        let b = padded_batch_size;
        self.batch_size = b;
        self.entropy_bonus_coef = 0.0;

        self.pub_sp.resize(b * PUBLIC_SPATIAL_FLOATS, 0.0);
        self.pub_gl.resize(b * PUBLIC_GLOBAL_DIM, 0.0);
        self.v2_sp.resize(b * V2_EXTRA_SPATIAL_FLOATS, 0.0);
        self.v2_gl.resize(b * V2_EXTRA_GLOBAL_DIM, 0.0);
        self.events_u32.resize(b * MAX_PUBLIC_EVENTS, 0);
        self.event_lens.resize(b, 0);
        self.table_obs.resize(b * TABLE_OBS_DIM, 0.0);
        self.delta_w.resize(b * 4, 0.0);
        self.rank_w.resize(b * 4, 0.0);
        self.legal_masks.resize(b, 1);
        self.actions.resize(b, 0);
        self.old_log_probs.resize(b, 0.0);
        self.ref_log_probs.resize(b * NUM_ACTIONS, 0.0);
        self.advantages.resize(b, 0.0);
        self.raw_advantages.resize(b, 0.0);
        self.target_v_dp.resize(b * 4, 0.0);
        self.terminal_v_dp.resize(b * 4, 0.0);
        self.kyoku_net_delta.resize(b, 0.0);
        self.kyoku_step_weights.resize(b, 0.0);
        self.actor_active_mask.resize(b, -1.0);
        self.kl_active_mask.resize(b, 0.0);

        if include_oracle {
            self.ora_sp
                .get_or_insert_with(|| Vec::with_capacity(b * ORACLE_SPATIAL_FLOATS))
                .resize(b * ORACLE_SPATIAL_FLOATS, 0.0);
            self.ora_gl
                .get_or_insert_with(|| Vec::with_capacity(b * ORACLE_GLOBAL_DIM))
                .resize(b * ORACLE_GLOBAL_DIM, 0.0);
        } else {
            self.ora_sp = None;
            self.ora_gl = None;
        }

        const STRIPE: usize = 32;
        let pub_sp_stripes = self.pub_sp.par_chunks_mut(STRIPE * PUBLIC_SPATIAL_FLOATS);
        let pub_gl_stripes = self.pub_gl.par_chunks_mut(STRIPE * PUBLIC_GLOBAL_DIM);
        let v2_sp_stripes = self.v2_sp.par_chunks_mut(STRIPE * V2_EXTRA_SPATIAL_FLOATS);
        let v2_gl_stripes = self.v2_gl.par_chunks_mut(STRIPE * V2_EXTRA_GLOBAL_DIM);
        let ev_u32_stripes = self.events_u32.par_chunks_mut(STRIPE * MAX_PUBLIC_EVENTS);
        let ev_len_stripes = self.event_lens.par_chunks_mut(STRIPE);
        let tbl_stripes = self.table_obs.par_chunks_mut(STRIPE * TABLE_OBS_DIM);
        let dw_stripes = self.delta_w.par_chunks_mut(STRIPE * 4);
        let rw_stripes = self.rank_w.par_chunks_mut(STRIPE * 4);
        let mask_stripes = self.legal_masks.par_chunks_mut(STRIPE);
        let act_stripes = self.actions.par_chunks_mut(STRIPE);
        let old_lp_stripes = self.old_log_probs.par_chunks_mut(STRIPE);
        let ref_lp_stripes = self.ref_log_probs.par_chunks_mut(STRIPE * NUM_ACTIONS);
        let adv_stripes = self.advantages.par_chunks_mut(STRIPE);
        let raw_adv_stripes = self.raw_advantages.par_chunks_mut(STRIPE);
        let vdp_stripes = self.target_v_dp.par_chunks_mut(STRIPE * 4);
        let term_stripes = self.terminal_v_dp.par_chunks_mut(STRIPE * 4);
        let kd_stripes = self.kyoku_net_delta.par_chunks_mut(STRIPE);
        let kw_stripes = self.kyoku_step_weights.par_chunks_mut(STRIPE);
        let act_m_stripes = self.actor_active_mask.par_chunks_mut(STRIPE);
        let kl_m_stripes = self.kl_active_mask.par_chunks_mut(STRIPE);

        pub_sp_stripes
            .zip(pub_gl_stripes)
            .zip(v2_sp_stripes)
            .zip(v2_gl_stripes)
            .zip(ev_u32_stripes)
            .zip(ev_len_stripes)
            .zip(tbl_stripes)
            .zip(dw_stripes)
            .zip(rw_stripes)
            .zip(mask_stripes)
            .zip(act_stripes)
            .zip(old_lp_stripes)
            .zip(ref_lp_stripes)
            .zip(adv_stripes)
            .zip(raw_adv_stripes)
            .zip(vdp_stripes)
            .zip(term_stripes)
            .zip(kd_stripes)
            .zip(kw_stripes)
            .zip(act_m_stripes)
            .zip(kl_m_stripes)
            .enumerate()
            .for_each(|(stripe_idx, nested)| {
                let (
                    (
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (
                                                    (
                                                        (
                                                            (
                                                                (
                                                                    (
                                                                        (
                                                                            (
                                                                                (
                                                                                    (
                                                                                        (
                                                                                            (
                                                                                                s_psp,
                                                                                                s_pgl,
                                                                                            ),
                                                                                            s_v2sp,
                                                                                        ),
                                                                                        s_v2gl,
                                                                                    ),
                                                                                    s_ev,
                                                                                ),
                                                                                s_evl,
                                                                            ),
                                                                            s_tbl,
                                                                        ),
                                                                        s_dw,
                                                                    ),
                                                                    s_rw,
                                                                ),
                                                                s_msk,
                                                            ),
                                                            s_act,
                                                        ),
                                                        s_olp,
                                                    ),
                                                    s_rlp,
                                                ),
                                                s_adv,
                                            ),
                                            s_radv,
                                        ),
                                        s_vdp,
                                    ),
                                    s_term,
                                ),
                                s_kd,
                            ),
                            s_kw,
                        ),
                        s_am,
                    ),
                    s_km,
                ) = nested;

                let base_i = stripe_idx * STRIPE;
                let n_rows = s_evl.len();
                for local_i in 0..n_rows {
                    let row_i = base_i + local_i;
                    if row_i < real_count {
                        let sv = fetch(row_i);
                        s_psp[local_i * PUBLIC_SPATIAL_FLOATS
                            ..(local_i + 1) * PUBLIC_SPATIAL_FLOATS]
                            .copy_from_slice(&sv.pub_obs.spatial);
                        s_pgl[local_i * PUBLIC_GLOBAL_DIM..(local_i + 1) * PUBLIC_GLOBAL_DIM]
                            .copy_from_slice(&sv.pub_obs.global);
                        s_v2sp[local_i * V2_EXTRA_SPATIAL_FLOATS
                            ..(local_i + 1) * V2_EXTRA_SPATIAL_FLOATS]
                            .copy_from_slice(&sv.pub_obs.v2_spatial);
                        s_v2gl[local_i * V2_EXTRA_GLOBAL_DIM..(local_i + 1) * V2_EXTRA_GLOBAL_DIM]
                            .copy_from_slice(&sv.pub_obs.v2_global);
                        s_ev[local_i * MAX_PUBLIC_EVENTS..(local_i + 1) * MAX_PUBLIC_EVENTS]
                            .copy_from_slice(&sv.pub_obs.events);
                        s_evl[local_i] = sv.pub_obs.event_len;
                        s_tbl[local_i * TABLE_OBS_DIM..(local_i + 1) * TABLE_OBS_DIM]
                            .copy_from_slice(&sv.pub_obs.table_obs);
                        s_dw[local_i * 4..(local_i + 1) * 4]
                            .copy_from_slice(&sv.rank_weights.delta_from_tenhou());
                        s_rw[local_i * 4..(local_i + 1) * 4].copy_from_slice(&sv.rank_weights.0);
                        s_msk[local_i] = sv.legal_mask.0;
                        s_act[local_i] = sv.action as i64;
                        s_olp[local_i] = sv.old_log_prob;
                        s_rlp[local_i * NUM_ACTIONS..(local_i + 1) * NUM_ACTIONS]
                            .copy_from_slice(sv.ref_log_probs);
                        s_adv[local_i] = sv.advantage;
                        s_radv[local_i] = sv.raw_advantage;
                        s_vdp[local_i * 4..(local_i + 1) * 4].copy_from_slice(sv.target_v_dp);
                        s_term[local_i * 4..(local_i + 1) * 4].copy_from_slice(sv.terminal_v_dp);
                        s_kd[local_i] = sv.kyoku_net_delta;
                        s_kw[local_i] = sv.kyoku_step_weight;
                        s_am[local_i] = if sv.is_actor_active { 1.0 } else { 0.0 };
                        s_km[local_i] = if sv.is_kl_active { 1.0 } else { 0.0 };
                    } else {
                        s_psp[local_i * PUBLIC_SPATIAL_FLOATS
                            ..(local_i + 1) * PUBLIC_SPATIAL_FLOATS]
                            .fill(0.0);
                        s_pgl[local_i * PUBLIC_GLOBAL_DIM..(local_i + 1) * PUBLIC_GLOBAL_DIM]
                            .fill(0.0);
                        s_v2sp[local_i * V2_EXTRA_SPATIAL_FLOATS
                            ..(local_i + 1) * V2_EXTRA_SPATIAL_FLOATS]
                            .fill(0.0);
                        s_v2gl[local_i * V2_EXTRA_GLOBAL_DIM..(local_i + 1) * V2_EXTRA_GLOBAL_DIM]
                            .fill(0.0);
                        s_ev[local_i * MAX_PUBLIC_EVENTS..(local_i + 1) * MAX_PUBLIC_EVENTS]
                            .fill(0);
                        s_evl[local_i] = 0;
                        s_tbl[local_i * TABLE_OBS_DIM..(local_i + 1) * TABLE_OBS_DIM].fill(0.0);
                        s_dw[local_i * 4..(local_i + 1) * 4].fill(0.0);
                        s_rw[local_i * 4..(local_i + 1) * 4]
                            .copy_from_slice(&RankWeights::TENHOU.0);
                        s_msk[local_i] = 1;
                        s_act[local_i] = 0;
                        s_olp[local_i] = 0.0;
                        s_rlp[local_i * NUM_ACTIONS..(local_i + 1) * NUM_ACTIONS].fill(0.0);
                        s_adv[local_i] = 0.0;
                        s_radv[local_i] = 0.0;
                        s_vdp[local_i * 4..(local_i + 1) * 4].fill(0.0);
                        s_term[local_i * 4..(local_i + 1) * 4].fill(0.0);
                        s_kd[local_i] = 0.0;
                        s_kw[local_i] = 0.0;
                        s_am[local_i] = -1.0;
                        s_km[local_i] = 0.0;
                    }
                }
            });

        if let (Some(osp), Some(ogl)) = (&mut self.ora_sp, &mut self.ora_gl) {
            osp.par_chunks_mut(STRIPE * ORACLE_SPATIAL_FLOATS)
                .zip(ogl.par_chunks_mut(STRIPE * ORACLE_GLOBAL_DIM))
                .enumerate()
                .for_each(|(stripe_idx, (s_osp, s_ogl))| {
                    let base_i = stripe_idx * STRIPE;
                    let n_rows = s_ogl.len() / ORACLE_GLOBAL_DIM;
                    for local_i in 0..n_rows {
                        let row_i = base_i + local_i;
                        if row_i < real_count
                            && let Some(ora) = fetch(row_i).ora_obs
                        {
                            s_osp[local_i * ORACLE_SPATIAL_FLOATS
                                ..(local_i + 1) * ORACLE_SPATIAL_FLOATS]
                                .copy_from_slice(&ora.spatial);
                            s_ogl[local_i * ORACLE_GLOBAL_DIM..(local_i + 1) * ORACLE_GLOBAL_DIM]
                                .copy_from_slice(&ora.global);
                        } else {
                            s_osp[local_i * ORACLE_SPATIAL_FLOATS
                                ..(local_i + 1) * ORACLE_SPATIAL_FLOATS]
                                .fill(0.0);
                            s_ogl[local_i * ORACLE_GLOBAL_DIM..(local_i + 1) * ORACLE_GLOBAL_DIM]
                                .fill(0.0);
                        }
                    }
                });
        }
    }

    pub fn with_capacity(cap: usize, include_oracle: bool) -> Self {
        Self {
            batch_size: 0,
            pub_sp: Vec::with_capacity(cap * PUBLIC_SPATIAL_FLOATS),
            pub_gl: Vec::with_capacity(cap * PUBLIC_GLOBAL_DIM),
            v2_sp: Vec::with_capacity(cap * V2_EXTRA_SPATIAL_FLOATS),
            v2_gl: Vec::with_capacity(cap * V2_EXTRA_GLOBAL_DIM),
            events_u32: Vec::with_capacity(cap * MAX_PUBLIC_EVENTS),
            event_lens: Vec::with_capacity(cap),
            table_obs: Vec::with_capacity(cap * TABLE_OBS_DIM),
            delta_w: Vec::with_capacity(cap * 4),
            rank_w: Vec::with_capacity(cap * 4),
            legal_masks: Vec::with_capacity(cap),
            actions: Vec::with_capacity(cap),
            old_log_probs: Vec::with_capacity(cap),
            ref_log_probs: Vec::with_capacity(cap * NUM_ACTIONS),
            advantages: Vec::with_capacity(cap),
            raw_advantages: Vec::with_capacity(cap),
            target_v_dp: Vec::with_capacity(cap * 4),
            terminal_v_dp: Vec::with_capacity(cap * 4),
            kyoku_net_delta: Vec::with_capacity(cap),
            kyoku_step_weights: Vec::with_capacity(cap),
            actor_active_mask: Vec::with_capacity(cap),
            kl_active_mask: Vec::with_capacity(cap),
            ora_sp: include_oracle.then(|| Vec::with_capacity(cap * ORACLE_SPATIAL_FLOATS)),
            ora_gl: include_oracle.then(|| Vec::with_capacity(cap * ORACLE_GLOBAL_DIM)),
            entropy_bonus_coef: 0.0,
        }
    }

    pub fn clear(&mut self) {
        self.batch_size = 0;
        self.pub_sp.clear();
        self.pub_gl.clear();
        self.v2_sp.clear();
        self.v2_gl.clear();
        self.events_u32.clear();
        self.event_lens.clear();
        self.table_obs.clear();
        self.delta_w.clear();
        self.rank_w.clear();
        self.legal_masks.clear();
        self.actions.clear();
        self.old_log_probs.clear();
        self.ref_log_probs.clear();
        self.advantages.clear();
        self.raw_advantages.clear();
        self.target_v_dp.clear();
        self.terminal_v_dp.clear();
        self.kyoku_net_delta.clear();
        self.kyoku_step_weights.clear();
        self.actor_active_mask.clear();
        self.kl_active_mask.clear();
        if let Some(sp) = &mut self.ora_sp {
            sp.clear();
        }
        if let Some(gl) = &mut self.ora_gl {
            gl.clear();
        }
        self.entropy_bonus_coef = 0.0;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push(
        &mut self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        rank_weights: RankWeights,
        legal_mask: LegalActionMask,
        action: usize,
        old_log_prob: f32,
        ref_log_probs: &[f32; NUM_ACTIONS],
        advantage: f32,
        raw_advantage: f32,
        target_v_dp: &[f32; 4],
        is_actor_active: bool,
        is_kl_active: bool,
    ) {
        self.push_v2(
            pub_obs,
            ora_obs,
            rank_weights,
            legal_mask,
            action,
            old_log_prob,
            ref_log_probs,
            advantage,
            raw_advantage,
            target_v_dp,
            target_v_dp,
            0.0,
            is_actor_active,
            is_kl_active,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_v2(
        &mut self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        rank_weights: RankWeights,
        legal_mask: LegalActionMask,
        action: usize,
        old_log_prob: f32,
        ref_log_probs: &[f32; NUM_ACTIONS],
        advantage: f32,
        raw_advantage: f32,
        target_v_dp: &[f32; 4],
        terminal_v_dp: &[f32; 4],
        kyoku_net_delta: f32,
        is_actor_active: bool,
        is_kl_active: bool,
    ) {
        self.push_v2_weighted(
            pub_obs,
            ora_obs,
            rank_weights,
            legal_mask,
            action,
            old_log_prob,
            ref_log_probs,
            advantage,
            raw_advantage,
            target_v_dp,
            terminal_v_dp,
            kyoku_net_delta,
            1.0,
            is_actor_active,
            is_kl_active,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn push_v2_weighted(
        &mut self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        rank_weights: RankWeights,
        legal_mask: LegalActionMask,
        action: usize,
        old_log_prob: f32,
        ref_log_probs: &[f32; NUM_ACTIONS],
        advantage: f32,
        raw_advantage: f32,
        target_v_dp: &[f32; 4],
        terminal_v_dp: &[f32; 4],
        kyoku_net_delta: f32,
        kyoku_step_weight: f32,
        is_actor_active: bool,
        is_kl_active: bool,
    ) {
        self.batch_size += 1;
        self.pub_sp.extend_from_slice(&pub_obs.spatial);
        self.pub_gl.extend_from_slice(&pub_obs.global);
        self.v2_sp.extend_from_slice(&pub_obs.v2_spatial);
        self.v2_gl.extend_from_slice(&pub_obs.v2_global);
        self.events_u32.extend_from_slice(&pub_obs.events);
        self.event_lens.push(pub_obs.event_len);
        self.table_obs.extend_from_slice(&pub_obs.table_obs);
        self.delta_w
            .extend_from_slice(&rank_weights.delta_from_tenhou());
        self.rank_w.extend_from_slice(&rank_weights.0);
        self.legal_masks.push(legal_mask.0);
        self.actions.push(action as i64);
        self.old_log_probs.push(old_log_prob);
        self.ref_log_probs.extend_from_slice(ref_log_probs);
        self.advantages.push(advantage);
        self.raw_advantages.push(raw_advantage);
        self.target_v_dp.extend_from_slice(target_v_dp);
        self.terminal_v_dp.extend_from_slice(terminal_v_dp);
        self.kyoku_net_delta.push(kyoku_net_delta);
        self.kyoku_step_weights.push(kyoku_step_weight);
        self.actor_active_mask
            .push(if is_actor_active { 1.0 } else { 0.0 });
        self.kl_active_mask
            .push(if is_kl_active { 1.0 } else { 0.0 });
        if let (Some(osp), Some(ogl), Some(ora)) = (&mut self.ora_sp, &mut self.ora_gl, ora_obs) {
            osp.extend_from_slice(&ora.spatial);
            ogl.extend_from_slice(&ora.global);
        }
    }
}

/// Metrics returned by an Online RL (`v1` KL-PPO or `v2` `R-NaD`) step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct RlStepMetrics {
    pub policy_loss: f32,
    pub value_loss: f32,
    pub kl_div: f32,
    pub oracle_value_loss: f32,
    pub grad_norm: f32,
    #[serde(default)]
    pub policy_entropy: f32,
    #[serde(default)]
    pub clip_fraction: f32,
    #[serde(default)]
    pub table_value_loss: f32,
    #[serde(default)]
    pub hl_gauss_loss: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aux_loss: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub critic_grad_norm: Option<f32>,
}

/// Serializable AdamW first/second moments (`exp_avg`, `exp_avg_sq`) and per-parameter step counters
/// (`param_steps`) stored losslessly in native `.safetensors` + `.json` for `--resume` checkpoints.
#[derive(Clone, Debug)]
pub struct OptimizerState {
    pub exp_avg: JanriWeights,
    pub exp_avg_sq: JanriWeights,
    pub param_steps: Vec<i64>,
}

/// Pure-Rust CPU analytical output-bias / output-head trainer used ONLY for zero-`libtorch.so`
/// unit & CI smoke tests when compiled without `--features libtorch`.
/// Production training always runs through `TorchEngine` (`--features libtorch`).
pub struct PureCpuSmokeTrainer {
    inner: Mutex<PureCpuSmokeState>,
    config: ModelConfig,
}

struct PureCpuSmokeState {
    engine: PureCpuEngine,
    ema_weights: JanriWeights,
    step: u64,
    v2_g_tile20: [f32; 20],
    v2_g_glob4: [f32; 4],
    v2_g_pubv5: [f32; 5],
    v2_g_qv5: [f32; 5],
    v2_g_tbl5: [f32; 5],
}

impl PureCpuSmokeTrainer {
    pub fn new(weights: JanriWeights) -> Self {
        let config = weights.config.clone();
        let ema_weights = weights.clone();
        Self {
            inner: Mutex::new(PureCpuSmokeState {
                engine: PureCpuEngine::new(weights),
                ema_weights,
                step: 0,
                v2_g_tile20: [0.0; 20],
                v2_g_glob4: [0.0; 4],
                v2_g_pubv5: [0.0; 5],
                v2_g_qv5: [0.0; 5],
                v2_g_tbl5: [0.0; 5],
            }),
            config,
        }
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn export_weights(&self) -> JanriWeights {
        self.inner.lock().engine.weights.clone()
    }

    pub fn import_weights(&self, weights: &JanriWeights) -> Result<()> {
        let mut guard = self.inner.lock();
        if guard.engine.weights.tensors.len() != weights.tensors.len() {
            bail!("PureCpuSmokeTrainer weight tensor count mismatch");
        }
        guard.engine = PureCpuEngine::new(weights.clone());
        Ok(())
    }

    pub fn export_ema_weights(&self) -> JanriWeights {
        self.inner.lock().ema_weights.clone()
    }

    pub fn import_ema_weights(&self, weights: &JanriWeights) -> Result<()> {
        let mut guard = self.inner.lock();
        if guard.ema_weights.tensors.len() != weights.tensors.len() {
            bail!("PureCpuSmokeTrainer EMA weight tensor count mismatch");
        }
        guard.ema_weights = weights.clone();
        Ok(())
    }

    pub fn export_optimizer_state(&self) -> OptimizerState {
        let guard = self.inner.lock();
        let mut exp_avg = guard.engine.weights.clone();
        for pt in &mut exp_avg.tensors {
            pt.data.fill(0.0);
        }
        let exp_avg_sq = exp_avg.clone();
        let param_steps = vec![guard.step as i64; exp_avg.tensors.len()];
        OptimizerState {
            exp_avg,
            exp_avg_sq,
            param_steps,
        }
    }

    pub fn import_optimizer_state(&self, state: &OptimizerState) -> Result<()> {
        let mut guard = self.inner.lock();
        let n = guard.engine.weights.tensors.len();
        if state.exp_avg.tensors.len() != n
            || state.exp_avg_sq.tensors.len() != n
            || state.param_steps.len() != n
        {
            bail!("PureCpuSmokeTrainer optimizer state tensor count mismatch");
        }
        guard.step = state.param_steps.iter().copied().max().unwrap_or(0).max(0) as u64;
        Ok(())
    }

    fn update_smoke_ema_filtered(state: &mut PureCpuSmokeState, ema_decay: f32, skip_actor: bool) {
        let is_critic_tensor = |name: &str| -> bool {
            name.starts_with("ftt.critic_cond.")
                || name.starts_with("ftt.q_oracle.")
                || name.starts_with("ftt.pub_value.")
                || name.starts_with("ftt.table_value.")
                || name.starts_with("ftt.aux.")
        };
        if !skip_actor {
            if ema_decay > 0.0 && ema_decay < 1.0 {
                let _ = state
                    .ema_weights
                    .update_ema_from(&state.engine.weights, ema_decay);
            } else if ema_decay <= 0.0 {
                state.ema_weights = state.engine.weights.clone();
            }
            return;
        }
        let one_minus = (1.0 - ema_decay).clamp(0.0, 1.0);
        for (ema_t, src_t) in state
            .ema_weights
            .tensors
            .iter_mut()
            .zip(state.engine.weights.tensors.iter())
        {
            if !is_critic_tensor(&ema_t.name) {
                continue;
            }
            if ema_decay > 0.0 && ema_decay < 1.0 {
                for (d, &s) in ema_t.data.iter_mut().zip(src_t.data.iter()) {
                    *d = ema_decay * (*d) + one_minus * s;
                }
            } else if ema_decay <= 0.0 {
                ema_t.data.copy_from_slice(&src_t.data);
            }
        }
    }

    fn update_smoke_ema(state: &mut PureCpuSmokeState, ema_decay: f32) {
        Self::update_smoke_ema_filtered(state, ema_decay, false);
    }

    fn unpack_item_obs(
        pub_sp: &[f32],
        pub_gl: &[f32],
        delta_w: &[f32],
        idx: usize,
    ) -> (PublicObs, RankWeights) {
        let mut spatial = [0.0f32; PUBLIC_SPATIAL_FLOATS];
        let mut global = [0.0f32; PUBLIC_GLOBAL_DIM];
        spatial.copy_from_slice(
            &pub_sp[idx * PUBLIC_SPATIAL_FLOATS..(idx + 1) * PUBLIC_SPATIAL_FLOATS],
        );
        global.copy_from_slice(&pub_gl[idx * PUBLIC_GLOBAL_DIM..(idx + 1) * PUBLIC_GLOBAL_DIM]);
        let dw = &delta_w[idx * 4..(idx + 1) * 4];
        let ten = RankWeights::TENHOU.0;
        let rw = RankWeights([
            ten[0] + dw[0],
            ten[1] + dw[1],
            ten[2] + dw[2],
            ten[3] + dw[3],
        ]);
        (PublicObs::from_v1_tensors(spatial, global), rw)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_sl_step(
        &self,
        batch: &SlBatch,
        _value_loss_coef: f32,
        _wait_loss_coef: f32,
        base_lr: f32,
        _max_grad_norm: f32,
        ema_decay: f32,
    ) -> SlStepMetrics {
        let mut guard = self.inner.lock();
        guard.step += 1;
        let b = batch.batch_size.max(1);
        let inv_b = 1.0 / (b as f32);

        let mut pol_loss = 0.0f32;
        let mut val_loss = 0.0f32;
        let mut wait_loss = 0.0f32;
        let mut top1_matches = 0.0f32;
        let mut g_pol = [0.0f32; NUM_ACTIONS];
        let mut g_val = [0.0f32; 4];
        let mut g_aux = [0.0f32; 6];

        for i in 0..batch.batch_size {
            let (obs, rw) = Self::unpack_item_obs(&batch.pub_sp, &batch.pub_gl, &batch.delta_w, i);
            let mask = LegalActionMask(batch.legal_masks[i]);
            let out =
                guard
                    .engine
                    .forward_single(&obs, None, mask, rw, InferenceGatingConfig::default());

            let tp_slice = &batch.target_policy[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mut t_prob = [0.0f32; NUM_ACTIONS];
            for act in mask.iter() {
                let a = act.index();
                t_prob[a] = tp_slice[a];
                pol_loss -= t_prob[a] * out.masked_log_probs[a] * inv_b;
                g_pol[a] += (out.probs[a] - t_prob[a]) * inv_b;
            }

            let mut best_t_act = 0usize;
            let mut best_t_val = f32::NEG_INFINITY;
            for act in mask.iter() {
                let a = act.index();
                if t_prob[a] > best_t_val {
                    best_t_val = t_prob[a];
                    best_t_act = a;
                }
            }
            if out.greedy_action(mask).index() == best_t_act {
                top1_matches += inv_b;
            }

            let tv = &batch.target_v_dp[i * 4..(i + 1) * 4];
            for r in 0..4 {
                let diff = out.v_dp[r] - tv[r];
                val_loss += 0.25 * diff * diff * inv_b;
                g_val[r] += 0.5 * diff * inv_b;
            }

            let tw = &batch.target_wait[i * 102..(i + 1) * 102];
            for opp in 0..3 {
                for t in 0..NUM_TILE_TOKENS {
                    let p = out.opp_wait_probs[opp][t].clamp(1e-6, 1.0 - 1e-6);
                    let y = tw[opp * 34 + t].clamp(0.0, 1.0);
                    let _ = LN_WAIT_POS_WEIGHT;
                    wait_loss += -(y * p.ln() + (1.0 - y) * (1.0 - p).ln()) * inv_b / 102.0;
                    g_aux[opp] += (p - y) * inv_b / 102.0;
                }
            }
            if let Some(owns) = &batch.target_owns {
                let to = &owns[i * 102..(i + 1) * 102];
                for opp in 0..3 {
                    for t in 0..NUM_TILE_TOKENS {
                        let p = out.opp_owns_probs[opp][t].clamp(1e-6, 1.0 - 1e-6);
                        let y = to[opp * 34 + t].clamp(0.0, 1.0);
                        wait_loss +=
                            0.5 * (-(y * p.ln() + (1.0 - y) * (1.0 - p).ln())) * inv_b / 102.0;
                        g_aux[3 + opp] += 0.5 * (p - y) * inv_b / 102.0;
                    }
                }
            }
        }

        let gnorm = apply_smoke_bias_step(
            &mut guard.engine,
            base_lr,
            &g_pol,
            &g_val,
            None,
            Some(&g_aux),
        );
        Self::update_smoke_ema(&mut guard, ema_decay);
        SlStepMetrics {
            policy_loss: pol_loss,
            value_loss: val_loss,
            wait_loss,
            grad_norm: gnorm,
            top1_acc: top1_matches,
        }
    }

    pub fn train_mpo_step(
        &self,
        batch: &MpoBatch,
        beta_mpo: f32,
        base_lr: f32,
        _max_grad_norm: f32,
        ema_decay: f32,
    ) -> MpoStepMetrics {
        let mut guard = self.inner.lock();
        guard.step += 1;
        let b = batch.batch_size.max(1);
        let inv_b = 1.0 / (b as f32);

        let mut mpo_pol_loss = 0.0f32;
        let mut adv_loss = 0.0f32;
        let mut val_loss = 0.0f32;
        let mut top1_matches = 0.0f32;
        let mut g_pol = [0.0f32; NUM_ACTIONS];
        let mut g_val = [0.0f32; 4];
        let mut g_adv = [0.0f32; NUM_ACTIONS];

        for i in 0..batch.batch_size {
            let (obs, rw) = Self::unpack_item_obs(&batch.pub_sp, &batch.pub_gl, &batch.delta_w, i);
            let mask = LegalActionMask(batch.legal_masks[i]);
            let out =
                guard
                    .engine
                    .forward_single(&obs, None, mask, rw, InferenceGatingConfig::default());

            let act = batch.actions[i] as usize;
            let diff_a = out.advantages[act] - batch.target_adv[i];
            adv_loss += diff_a * diff_a * inv_b;
            g_adv[act] += 2.0 * diff_a * inv_b;

            let tv = &batch.target_v_dp[i * 4..(i + 1) * 4];
            for r in 0..4 {
                let diff = out.v_dp[r] - tv[r];
                val_loss += 0.25 * diff * diff * inv_b;
                g_val[r] += 0.5 * diff * inv_b;
            }

            let prior = &batch.prior_log_probs[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
            let mut q_logits = [f32::NEG_INFINITY; NUM_ACTIONS];
            let mut max_q = f32::NEG_INFINITY;
            for a_obj in mask.iter() {
                let a = a_obj.index();
                let ql = prior[a] + beta_mpo * out.advantages[a];
                q_logits[a] = ql;
                if ql > max_q {
                    max_q = ql;
                }
            }
            let mut sum_q = 0.0f32;
            let mut q_probs = [0.0f32; NUM_ACTIONS];
            for a_obj in mask.iter() {
                let a = a_obj.index();
                let e = (q_logits[a] - max_q).exp();
                q_probs[a] = e;
                sum_q += e;
            }
            let mut best_q_act = 0usize;
            let mut best_q_val = f32::NEG_INFINITY;
            for a_obj in mask.iter() {
                let a = a_obj.index();
                q_probs[a] /= sum_q.max(1e-12);
                if q_probs[a] > best_q_val {
                    best_q_val = q_probs[a];
                    best_q_act = a;
                }
                mpo_pol_loss -= q_probs[a] * out.masked_log_probs[a] * inv_b;
                g_pol[a] += (out.probs[a] - q_probs[a]) * inv_b;
            }
            if out.greedy_action(mask).index() == best_q_act {
                top1_matches += inv_b;
            }
        }

        let gnorm = apply_smoke_bias_step(
            &mut guard.engine,
            base_lr,
            &g_pol,
            &g_val,
            Some(&g_adv),
            None,
        );
        Self::update_smoke_ema(&mut guard, ema_decay);
        MpoStepMetrics {
            mpo_policy_loss: mpo_pol_loss,
            adv_loss,
            value_loss: val_loss,
            grad_norm: gnorm,
            top1_acc: top1_matches,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_rl_step(
        &self,
        batch: &RlBatch,
        clip_eps: f32,
        beta_kl: f32,
        _oracle_critic_weight: f32,
        base_lr: f32,
        _max_grad_norm: f32,
        ema_decay: f32,
    ) -> RlStepMetrics {
        let mut guard = self.inner.lock();
        guard.step += 1;
        let real_b = batch
            .actor_active_mask
            .iter()
            .filter(|&&v| v >= -0.25)
            .count()
            .max(1);
        let inv_b = 1.0 / (real_b as f32);
        let active_sum: f32 = batch
            .actor_active_mask
            .iter()
            .copied()
            .filter(|&v| v > 0.5)
            .sum::<f32>()
            .max(1.0);
        let kl_active_sum: f32 = batch
            .kl_active_mask
            .iter()
            .zip(batch.actor_active_mask.iter())
            .filter(|&(_, &am)| am >= -0.25)
            .map(|(&km, _)| km)
            .sum::<f32>()
            .max(1.0);

        let mut pol_loss = 0.0f32;
        let mut val_loss = 0.0f32;
        let mut kl_loss = 0.0f32;
        let mut ora_val_loss = 0.0f32;
        let mut pol_entropy = 0.0f32;
        let mut clip_frac = 0.0f32;
        let mut tbl_val_loss = 0.0f32;
        let mut g_pol = [0.0f32; NUM_ACTIONS];
        let mut g_val = [0.0f32; 4];

        for i in 0..batch.batch_size {
            if batch.actor_active_mask[i] < -0.25 {
                continue;
            }
            let (mut obs, rw) =
                Self::unpack_item_obs(&batch.pub_sp, &batch.pub_gl, &batch.delta_w, i);
            if batch.v2_sp.len() >= (i + 1) * V2_EXTRA_SPATIAL_FLOATS {
                obs.v2_spatial.copy_from_slice(
                    &batch.v2_sp[i * V2_EXTRA_SPATIAL_FLOATS..(i + 1) * V2_EXTRA_SPATIAL_FLOATS],
                );
            }
            if batch.v2_gl.len() >= (i + 1) * V2_EXTRA_GLOBAL_DIM {
                obs.v2_global.copy_from_slice(
                    &batch.v2_gl[i * V2_EXTRA_GLOBAL_DIM..(i + 1) * V2_EXTRA_GLOBAL_DIM],
                );
            }
            if batch.events_u32.len() >= (i + 1) * MAX_PUBLIC_EVENTS && i < batch.event_lens.len() {
                obs.events.copy_from_slice(
                    &batch.events_u32[i * MAX_PUBLIC_EVENTS..(i + 1) * MAX_PUBLIC_EVENTS],
                );
                obs.event_len = batch.event_lens[i];
            }
            if batch.table_obs.len() >= (i + 1) * TABLE_OBS_DIM {
                obs.table_obs
                    .copy_from_slice(&batch.table_obs[i * TABLE_OBS_DIM..(i + 1) * TABLE_OBS_DIM]);
            }
            let ora = match (&batch.ora_sp, &batch.ora_gl) {
                (Some(osp), Some(ogl)) => {
                    let mut spatial = [0.0f32; ORACLE_SPATIAL_FLOATS];
                    let mut global = [0.0f32; ORACLE_GLOBAL_DIM];
                    spatial.copy_from_slice(
                        &osp[i * ORACLE_SPATIAL_FLOATS..(i + 1) * ORACLE_SPATIAL_FLOATS],
                    );
                    global
                        .copy_from_slice(&ogl[i * ORACLE_GLOBAL_DIM..(i + 1) * ORACLE_GLOBAL_DIM]);
                    Some(HandsOnlyOracleObs { spatial, global })
                }
                _ => None,
            };
            let mask = LegalActionMask(batch.legal_masks[i]);
            let out = guard.engine.forward_single(
                &obs,
                ora.as_ref(),
                mask,
                rw,
                InferenceGatingConfig::default(),
            );

            let act = batch.actions[i] as usize;
            let active = batch.actor_active_mask[i];
            if active > 0.5 {
                let ratio = (out.masked_log_probs[act] - batch.old_log_probs[i])
                    .clamp(-10.0, 10.0)
                    .exp();
                if (ratio - 1.0).abs() > clip_eps {
                    clip_frac += 1.0 / active_sum;
                }
                for a_obj in mask.iter() {
                    let a = a_obj.index();
                    let p = out.probs[a];
                    if p > 1e-12 {
                        pol_entropy -= p * out.masked_log_probs[a] / active_sum;
                    }
                }
                let adv = batch.advantages[i];
                let s1 = ratio * adv;
                let s2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv;
                pol_loss -= s1.min(s2) / active_sum;

                if s1 <= s2 {
                    for a_obj in mask.iter() {
                        let a = a_obj.index();
                        let ind = if a == act { 1.0 } else { 0.0 };
                        g_pol[a] -= (ratio * adv * (ind - out.probs[a])) / active_sum;
                    }
                }

                if batch.kl_active_mask[i] > 0.5 {
                    let ref_lp = &batch.ref_log_probs[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS];
                    for a_obj in mask.iter() {
                        let a = a_obj.index();
                        let p = out.probs[a];
                        if p > 1e-12 {
                            let diff_lp = out.masked_log_probs[a] - ref_lp[a];
                            kl_loss += p * diff_lp / kl_active_sum;
                            g_pol[a] += beta_kl * p * diff_lp / kl_active_sum;
                        }
                    }
                }
            }

            let tv = &batch.target_v_dp[i * 4..(i + 1) * 4];
            let vw = if active > 0.5 { 1.0 } else { 0.25 };
            for r in 0..4 {
                let diff = out.v_dp[r] - tv[r];
                val_loss += 0.25 * vw * diff * diff * inv_b;
                g_val[r] += 0.5 * vw * diff * inv_b;
            }
            if let Some(ov) = out.oracle_v_dp {
                for r in 0..4 {
                    let diff = ov[r] - tv[r];
                    ora_val_loss += 0.25 * vw * diff * diff * inv_b;
                }
            }
            if batch.terminal_v_dp.len() >= (i + 1) * 4 {
                let kw = batch
                    .kyoku_step_weights
                    .get(i)
                    .copied()
                    .unwrap_or(1.0)
                    .max(0.0);
                let term_v = &batch.terminal_v_dp[i * 4..(i + 1) * 4];
                for (&pred, &target) in out.table_v_dp.iter().zip(term_v.iter()) {
                    let diff = pred - target;
                    tbl_val_loss += 0.25 * vw * kw * diff * diff * inv_b;
                }
            }
        }

        let gnorm = apply_smoke_bias_step(&mut guard.engine, base_lr, &g_pol, &g_val, None, None);
        Self::update_smoke_ema(&mut guard, ema_decay);
        RlStepMetrics {
            policy_loss: pol_loss,
            value_loss: val_loss,
            kl_div: kl_loss,
            oracle_value_loss: ora_val_loss,
            grad_norm: gnorm,
            policy_entropy: pol_entropy,
            clip_fraction: clip_frac,
            table_value_loss: tbl_val_loss,
            hl_gauss_loss: 0.0,
            aux_loss: None,
            critic_grad_norm: None,
        }
    }
}

fn apply_smoke_bias_step(
    engine: &mut PureCpuEngine,
    lr: f32,
    g_pol: &[f32; NUM_ACTIONS],
    g_val: &[f32; 4],
    g_adv: Option<&[f32; NUM_ACTIONS]>,
    g_aux: Option<&[f32; 6]>,
) -> f32 {
    let mut sq_norm = 0.0f32;
    for &g in g_pol {
        sq_norm += g * g;
    }
    for &g in g_val {
        sq_norm += g * g;
    }

    let step_scale = lr.max(1e-4) * 10.0;
    if let Some(sb) = engine.weights.get_mut("policy.special_fc2.bias") {
        for k in 0..9 {
            sb.data[k] -= step_scale * g_pol[37 + k];
        }
    }
    if let Some(db) = engine.weights.get_mut("policy.discard_fc2.bias") {
        let g_disc: f32 = g_pol[0..34].iter().sum();
        db.data[0] -= step_scale * g_disc * 0.1;
    }
    if let Some(vb) = engine.weights.get_mut("value.fc2.bias") {
        for (dst, &gv) in vb.data.iter_mut().zip(g_val.iter()) {
            *dst -= step_scale * gv;
        }
    }
    if let (Some(ga), Some(ab)) = (g_adv, engine.weights.get_mut("adv.special_fc2.bias")) {
        for k in 0..9 {
            sq_norm += ga[37 + k] * ga[37 + k];
            ab.data[k] -= step_scale * ga[37 + k];
        }
    }
    if let (Some(gw), Some(auxb)) = (g_aux, engine.weights.get_mut("aux.fc2.bias")) {
        for (dst, &g) in auxb.data.iter_mut().zip(gw.iter()) {
            sq_norm += g * g;
            *dst -= step_scale * g;
        }
    }
    sq_norm.sqrt().max(1e-6)
}

// ============================================================================
// Janri v2: Whole-Kyoku Sequence Evaluation, 4-Mode Global-Denominator Training
// Microbatches, Decoupled `TableValueHead`, and Hybrid `FP32 Muon + AdamW`
// ============================================================================

/// Execution mode for `v2_accum_seq_microbatch`.
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum V2TrainMode {
    /// Stage 1 Offline Sequence SL: jointly updates 6-layer Actor, 6-layer `Q_oracle`, `TableValueHead`, `pub_value`, and `AuxHidden`.
    JointSl = 0,
    /// Stage 2 Step 1 Actor VRPO update: forwards & backprops ONLY 6-layer Actor + `ftt.readout.*`.
    ActorOnly = 1,
    /// Stage 2 Step 2 Pass 1 (fresh rollout): updates `Q_oracle` + `TableValueHead`, plus `no_grad` Actor forward for detached `pub_value` & `AuxHidden`.
    CriticWithPubAux = 2,
    /// Stage 2 Step 2 Pass 2 (replay buffer): skips 6-layer Actor forward completely; updates ONLY `Q_oracle` (centered under `old_probs = pi_new`) + `TableValueHead`.
    CriticOnlyNoAux = 3,
}

/// Precomputed macro-step global denominators for equal-weighted gradient accumulation across variable-length microbatches.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct V2GlobalDenoms {
    /// Global sum of `actor_active_mask * valid_frame_mask` (`W_active`) across the macro-step.
    pub w_active: f32,
    /// Global sum of `valid_frame_mask` across Critic updates (`N_valid_critic`).
    pub n_valid_critic: f32,
    /// Global sum of `valid_frame_mask` across fresh `pub_value`/`AuxHidden` updates (`N_valid_pub_aux`).
    pub n_valid_pub_aux: f32,
    /// Global count of scoreboard `TableValueHead` samples (`B_table_samples`) across the macro-step.
    pub b_table_samples: f32,
}

impl V2GlobalDenoms {
    pub fn from_single_microbatch(batch: &V2SeqTrainMicroBatch) -> Self {
        let mut w_active = 0.0f32;
        let mut n_valid = 0.0f32;
        for (&a, &v) in batch
            .actor_active_mask
            .iter()
            .zip(batch.valid_frame_mask.iter())
        {
            if v > 0.5 {
                n_valid += v;
                if a > 0.0 {
                    w_active += a * v;
                }
            }
        }
        Self {
            w_active: w_active.max(1e-6),
            n_valid_critic: n_valid.max(1.0),
            n_valid_pub_aux: n_valid.max(1.0),
            b_table_samples: (batch.table_batch_size as f32).max(1.0),
        }
    }
}

/// Independent pre-clipping L2 gradient norms returned by `v2_step_muon_adamw`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct V2StepGradNorms {
    pub actor_grad_norm: f32,
    pub critic_grad_norm: f32,
}

impl V2StepGradNorms {
    #[inline]
    pub fn total_l2(self) -> f32 {
        self.actor_grad_norm.hypot(self.critic_grad_norm)
    }

    #[inline]
    pub const fn is_finite(self) -> bool {
        self.actor_grad_norm.is_finite() && self.critic_grad_norm.is_finite()
    }
}

/// Hybrid `FP32 Muon(match_rms_adamw)` (strictly on internal 2D FTT & `Q_oracle` block matrices, `wd = 0.01`)
/// + `AdamW(wd = 0.0)` (embeddings, norms/biases, conditioning/stem projections, and ALL readout heads including `ftt.readout.*`).
///
/// Note: EMA updates are invoked explicitly via `v2_update_ema(decay, include_actor)`, never implicitly inside `v2_step_muon_adamw`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct V2MuonAdamwConfig {
    /// `Muon` learning rate for Actor FTT internal 2D matrices (`ftt.blocks.*`).
    pub muon_lr: f32,
    /// `Muon` learning rate for 6-layer `Q_oracle` Critic internal 2D matrices (`ftt.q_oracle.blocks.*`).
    #[serde(default)]
    pub muon_critic_lr: f32,
    pub muon_momentum: f32,
    pub adamw_actor_lr: f32,
    pub adamw_critic_lr: f32,
    /// Weight decay applied ONLY to Actor `Muon` matrices (`0.01` default; `AdamW` is strictly `0.0`).
    pub actor_weight_decay: f32,
    /// Weight decay applied ONLY to Critic `Muon` matrices (`0.01` default; `AdamW` is strictly `0.0`).
    pub critic_weight_decay: f32,
    /// Per-group L2 gradient clip threshold (`1.0` default; Actor and Non-Actor are ALWAYS clipped independently).
    pub max_grad_norm: f32,
}

impl V2MuonAdamwConfig {
    /// Stage 1 Offline Sequence SL schedule (`peak_lr = 1.5e-3`, `muon_wd = 0.01`, `adamw_wd = 0.0`).
    pub const fn stage1_sl(lr: f32) -> Self {
        Self {
            muon_lr: lr,
            muon_critic_lr: lr,
            muon_momentum: 0.95,
            adamw_actor_lr: lr,
            adamw_critic_lr: lr,
            actor_weight_decay: 1.0e-2,
            critic_weight_decay: 1.0e-2,
            max_grad_norm: 1.0,
        }
    }

    /// Stage 2 Step 1 Actor-only VRPO step (`actor_lr = 1.5e-4`, `critic_lr = 0.0`, `muon_wd = 0.01`).
    pub const fn vrpo_actor_only(actor_lr: f32) -> Self {
        Self {
            muon_lr: actor_lr,
            muon_critic_lr: 0.0,
            muon_momentum: 0.95,
            adamw_actor_lr: actor_lr,
            adamw_critic_lr: 0.0,
            actor_weight_decay: 1.0e-2,
            critic_weight_decay: 0.0,
            max_grad_norm: 1.0,
        }
    }

    /// Stage 2 Step 2 Critic-only VRPO step (`actor_lr = 0.0`, `critic_lr = 2.5e-4`, `muon_wd = 0.01`).
    pub const fn vrpo_critic_only(critic_lr: f32) -> Self {
        Self {
            muon_lr: 0.0,
            muon_critic_lr: critic_lr,
            muon_momentum: 0.95,
            adamw_actor_lr: 0.0,
            adamw_critic_lr: critic_lr,
            actor_weight_decay: 0.0,
            critic_weight_decay: 1.0e-2,
            max_grad_norm: 1.0,
        }
    }
}

/// Padded whole-kyoku sequence batch `[B_seq, T_pad]` for `no_grad` target & baseline evaluation.
#[derive(Clone, Debug, Default)]
pub struct V2SeqEvalMicroBatch {
    pub batch_seqs: usize,
    pub max_seq_len: usize,
    pub seq_lens: Vec<i32>,
    pub cells_i16: Vec<i16>,
    pub cont_f32: Vec<f32>,
    pub alphas_f32: Vec<f32>,
    /// Conditioning vector `[B * 6]`.
    pub cond6_f32: Vec<f32>,
    /// Optional hero reward projection `[B * 5]` for computing all-action `hero_q_adv684`.
    pub reward_proj5_f32: Vec<f32>,
    pub legal_masks_u64: Vec<u64>,
    pub executed_actions: Vec<i64>,
    /// Optional 72-channel `V2OracleObs` spatial `[B * T * 2448]` (empty when evaluating Actor policy only).
    pub ora_sp: Vec<f32>,
    /// Optional 72-dim `V2OracleObs` global `[B * T * 72]` (empty when evaluating Actor policy only).
    pub ora_gl: Vec<f32>,
}

/// Output of `no_grad` whole-kyoku sequence evaluation `[B_seq, T_pad]`.
#[derive(Clone, Debug, Default)]
pub struct V2SeqEvalOutput {
    /// Full masked legal policy probabilities `\pi(\cdot | I_t)` (`[B * T * 684]`).
    pub old_probs: Vec<f32>,
    /// Log-probability of executed action `\ln \pi(a_t | I_t)` (`[B * T]`).
    pub exec_log_probs: Vec<f32>,
    /// Exact policy Shannon entropy `H_t` (`[B * T]`).
    pub entropies: Vec<f32>,
    /// Policy-expected whole-table `[4_rel, 5]` `\bar{V}_\pi(s_t)` (`[B * T * 20]`).
    pub v_base: Vec<f32>,
    /// Uniform-legal-mean Dueling `Q_oracle(s_t, a_t)` on the executed action (`[B * T * 20]`).
    pub q_exec: Vec<f32>,
    /// Public zero-sum `v_dp(I_t)` (`[B * T * 5]`).
    pub pub_v_dp: Vec<f32>,
    /// Optional hero all-action policy-centered scalar Q advantage (`[B * T * 684]`).
    pub hero_q_adv684: Vec<f32>,
}

/// Padded whole-kyoku training microbatch `[B_seq, T_pad]` + decoupled `[B_tbl]` `TableValueHead` samples.
#[derive(Clone, Debug, Default)]
pub struct V2SeqTrainMicroBatch {
    pub batch_seqs: usize,
    pub max_seq_len: usize,
    pub seq_lens: Vec<i32>,
    pub cells_i16: Vec<i16>,
    pub cont_f32: Vec<f32>,
    pub alphas_f32: Vec<f32>,
    /// Conditioning vector `[B * 6]`.
    pub cond6_f32: Vec<f32>,
    pub legal_masks_u64: Vec<u64>,
    pub executed_actions: Vec<i64>,
    pub valid_frame_mask: Vec<f32>,
    pub actor_active_mask: Vec<f32>,
    /// Whole-table `[4_rel, 5]` target `Y_{20, t}` (`[B * T * 20]`).
    pub target_g20: Vec<f32>,
    /// 72-channel `V2OracleObs` spatial (`[B * T * 2448]`; empty in `ActorOnly`).
    pub ora_sp: Vec<f32>,
    /// 72-dim `V2OracleObs` global (`[B * T * 72]`; empty in `ActorOnly`).
    pub ora_gl: Vec<f32>,
    pub aux_wait_targets: Vec<f32>,
    pub aux_own_targets: Vec<f32>,
    pub aux_danger_targets: Vec<f32>,
    pub ending_targets: Vec<i64>,
    /// Optional soft policy target distribution (`[B * T * 684]`) for `JointSl`.
    pub target_policy_probs: Option<Vec<f32>>,
    /// Old policy `\pi_{old}` (`[B * T * 684]`) for Pearson `\chi^2` gate & fallback CE.
    pub old_probs: Vec<f32>,
    /// Old policy log-probability `\ln \pi_{old}(a_t | I_t)` (`[B * T]`, used in `ActorOnly`).
    pub old_log_probs: Vec<f32>,
    /// All-action policy-centered scalar Q advantage normalized by `sigma_epoch` (`[B * T * 684]`).
    pub tilde_q_adv684: Vec<f32>,
    /// Sampled Monte-Carlo residual normalized by `sigma_epoch` (`[B * T]`).
    pub tilde_residuals: Vec<f32>,
    /// Behavior correction factor (`[B * T]`, `1.0` when `worker_sync_every == 1`).
    pub beh_corrs: Vec<f32>,
    /// Decoupled `TableValueHead` scoreboard sample count `B_tbl`.
    pub table_batch_size: usize,
    /// Decoupled `TableValueHead` scoreboard features (`[B_tbl * 48]`).
    pub table_obs_f32: Vec<f32>,
    /// Decoupled `TableValueHead` ruleset conditioning (`[B_tbl * 6]`).
    pub table_cond6_f32: Vec<f32>,
    /// Decoupled `TableValueHead` terminal targets (`[B_tbl * 5]`).
    pub terminal_v5: Vec<f32>,
}

/// Metrics returned by `Janri v2` sequence microbatch accumulation + `Muon/AdamW` step.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub struct V2TrainMetrics {
    pub policy_loss: f32,
    pub q_oracle_loss: f32,
    pub pub_value_loss: f32,
    pub table_value_loss: f32,
    pub aux_loss: f32,
    pub policy_entropy: f32,
    pub clip_fraction: f32,
    pub top1_acc: f32,
    pub grad_norm: f32,
    #[serde(default)]
    pub critic_grad_norm: f32,
}

impl V2TrainMetrics {
    pub fn add_assign_micro(&mut self, rhs: &Self) {
        self.policy_loss += rhs.policy_loss;
        self.q_oracle_loss += rhs.q_oracle_loss;
        self.pub_value_loss += rhs.pub_value_loss;
        self.table_value_loss += rhs.table_value_loss;
        self.aux_loss += rhs.aux_loss;
        self.policy_entropy += rhs.policy_entropy;
        self.clip_fraction += rhs.clip_fraction;
        self.top1_acc += rhs.top1_acc;
    }
}

#[inline]
fn bce_with_logits_pos_weight(logit: f32, target: f32, pos_weight: f32) -> f32 {
    let max_val = (-logit).max(0.0);
    let log_weight = (pos_weight - 1.0) * target + 1.0;
    (1.0 - target) * logit + log_weight * (max_val + (-logit.abs()).exp().ln_1p())
}

#[inline]
fn cross_entropy_logits(logits: &[f32; V2_ENDING_CLASSES], target: usize) -> f32 {
    let mut max_l = f32::NEG_INFINITY;
    for &l in logits {
        if l > max_l {
            max_l = l;
        }
    }
    let mut sum_e = 0.0f32;
    for &l in logits {
        sum_e += (l - max_l).exp();
    }
    let lse = max_l + sum_e.max(1e-30).ln();
    lse - logits[target]
}

impl PureCpuSmokeTrainer {
    #[allow(clippy::needless_range_loop)]
    pub fn v2_eval_sequences_no_grad(&self, batch: &V2SeqEvalMicroBatch) -> V2SeqEvalOutput {
        let guard = self.inner.lock();
        let b = batch.batch_seqs;
        let t_max = batch.max_seq_len;
        let bt = b * t_max;
        let want_hero_q = b > 0 && batch.reward_proj5_f32.len() == b * 5;
        let mut out = V2SeqEvalOutput {
            old_probs: vec![0.0; bt * NUM_V2_ACTIONS],
            exec_log_probs: vec![0.0; bt],
            entropies: vec![0.0; bt],
            v_base: vec![0.0; bt * 20],
            q_exec: vec![0.0; bt * 20],
            pub_v_dp: vec![0.0; bt * 5],
            hero_q_adv684: if want_hero_q {
                vec![0.0; bt * NUM_V2_ACTIONS]
            } else {
                Vec::new()
            },
        };
        let mut ring = V2RingHistory::new(&guard.engine.weights.config);
        let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
        let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

        for bi in 0..b {
            ring.reset();
            let mut c6 = [0.0f32; 6];
            c6.copy_from_slice(&batch.cond6_f32[bi * 6..(bi + 1) * 6]);
            let p5 = if want_hero_q {
                let mut arr = [0.0f32; 5];
                arr.copy_from_slice(&batch.reward_proj5_f32[bi * 5..(bi + 1) * 5]);
                Some(arr)
            } else {
                None
            };
            let slen = (batch.seq_lens[bi].max(0) as usize).min(t_max);
            for ti in 0..slen {
                let idx = bi * t_max + ti;
                let mut obs = V2EntityObs {
                    cells: [[-1; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
                    cont: [[0.0; V2_CONT_DIM]; V2_NUM_ENTITIES],
                    alpha: batch.alphas_f32[idx],
                };
                for ent in 0..V2_NUM_ENTITIES {
                    let c_src = &batch.cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                        ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                    obs.cells[ent].copy_from_slice(c_src);
                    let f_src = &batch.cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                        ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                    obs.cont[ent].copy_from_slice(f_src);
                }
                let mut mask_words = [0u64; 11];
                mask_words.copy_from_slice(&batch.legal_masks_u64[idx * 11..(idx + 1) * 11]);
                let mask = V2LegalMask(mask_words);

                let ora = if batch.ora_sp.len() >= (idx + 1) * V2_ORACLE_SPATIAL_FLOATS
                    && batch.ora_gl.len() >= (idx + 1) * V2_ORACLE_GLOBAL_DIM
                {
                    let mut spatial = [0.0f32; V2_ORACLE_SPATIAL_FLOATS];
                    let mut global = [0.0f32; V2_ORACLE_GLOBAL_DIM];
                    spatial.copy_from_slice(
                        &batch.ora_sp
                            [idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS],
                    );
                    global.copy_from_slice(
                        &batch.ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM],
                    );
                    Some(V2OracleObs { spatial, global })
                } else {
                    None
                };

                let (inf, _) = guard.engine.v2_forward_with_ring_cond6_ext(
                    &mut ring,
                    &obs,
                    ora.as_ref(),
                    mask,
                    &c6,
                    None,
                    true,
                );
                out.old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS]
                    .copy_from_slice(&inf.probs);
                let act = (batch.executed_actions[idx] as usize).min(NUM_V2_ACTIONS - 1);
                out.exec_log_probs[idx] = inf.masked_log_probs[act];
                out.entropies[idx] = inf.policy_entropy(mask);
                out.pub_v_dp[idx * 5..(idx + 1) * 5].copy_from_slice(&inf.v_dp);
                if let Some(oq) = &inf.oracle_q {
                    // Policy-expected `\bar{V}_\pi` = `v_base + sum_a pi(a) * (q[a] - v_base)`
                    let mut v_pi = oq.v_base;
                    for la in mask.iter() {
                        let a = la.index();
                        let p = inf.probs[a];
                        for rel in 0..4 {
                            for c in 0..5 {
                                v_pi[rel][c] += p * (oq.q_actions[a][rel][c] - oq.v_base[rel][c]);
                            }
                        }
                    }
                    for rel in 0..4 {
                        out.v_base[idx * 20 + rel * 5..idx * 20 + (rel + 1) * 5]
                            .copy_from_slice(&v_pi[rel]);
                        out.q_exec[idx * 20 + rel * 5..idx * 20 + (rel + 1) * 5]
                            .copy_from_slice(&oq.q_actions[act][rel]);
                    }
                    if let Some(proj5) = p5 {
                        for la in mask.iter() {
                            let a = la.index();
                            let mut adv = 0.0f32;
                            for c in 0..5 {
                                adv += (oq.q_actions[a][0][c] - v_pi[0][c]) * proj5[c];
                            }
                            out.hero_q_adv684[idx * NUM_V2_ACTIONS + a] = adv;
                        }
                    }
                }
            }
        }
        out
    }

    pub fn v2_zero_grad(&self) {
        let mut guard = self.inner.lock();
        guard.v2_g_tile20 = [0.0; 20];
        guard.v2_g_glob4 = [0.0; 4];
        guard.v2_g_pubv5 = [0.0; 5];
        guard.v2_g_qv5 = [0.0; 5];
        guard.v2_g_tbl5 = [0.0; 5];
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    pub fn v2_accum_seq_microbatch(
        &self,
        batch: &V2SeqTrainMicroBatch,
        mode: V2TrainMode,
        denoms: V2GlobalDenoms,
        reg_alpha: f32,
        q_loss_coef: f32,
        aux_loss_coef: f32,
    ) -> V2TrainMetrics {
        let mut guard = self.inner.lock();
        let b = batch.batch_seqs;
        let t_max = batch.max_seq_len;
        let p_cnt = guard.engine.weights.config.active_players();
        let wait_pw = if guard.engine.weights.config.wait_pos_weight > 1e-6 {
            guard.engine.weights.config.wait_pos_weight
        } else {
            6.0
        };
        let mut ring = V2RingHistory::new(&guard.engine.weights.config);
        let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
        let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

        let valid_pub_aux_denom = denoms.n_valid_pub_aux.max(1.0);
        let active_denom = denoms.w_active.max(1e-6);
        let tbl_denom = denoms.b_table_samples.max(1.0);
        let active_tiles_per_opp = if p_cnt == 3 { 27 } else { NUM_TILE_TOKENS };
        let aux_tile_denom = valid_pub_aux_denom * (((p_cnt - 1) * active_tiles_per_opp) as f32);

        let mut pol_loss = 0.0f32;
        let mut q_loss = 0.0f32;
        let mut pv_loss = 0.0f32;
        let mut tbl_loss = 0.0f32;
        let mut aux_loss = 0.0f32;
        let mut entropy_sum = 0.0f32;
        let mut clip_sum = 0.0f32;
        let mut top1_sum = 0.0f32;

        if mode != V2TrainMode::ActorOnly && batch.table_batch_size > 0 {
            for ti in 0..batch.table_batch_size {
                let mut tbl_arr = [0.0f32; TABLE_OBS_DIM];
                tbl_arr.copy_from_slice(
                    &batch.table_obs_f32[ti * TABLE_OBS_DIM..(ti + 1) * TABLE_OBS_DIM],
                );
                let mut c6 = [0.0f32; 6];
                c6.copy_from_slice(&batch.table_cond6_f32[ti * 6..(ti + 1) * 6]);
                let tv = guard
                    .engine
                    .v2_forward_table_values_cond6(&[tbl_arr], &[c6])[0];
                let term = &batch.terminal_v5[ti * 5..(ti + 1) * 5];
                let mut sq = 0.0f32;
                for r in 0..p_cnt {
                    let diff = tv[r] - term[r];
                    sq += diff * diff;
                    guard.v2_g_tbl5[r] += diff / tbl_denom;
                }
                let diff_s = tv[4] - term[4];
                sq += 0.25 * diff_s * diff_s;
                guard.v2_g_tbl5[4] += 0.25 * diff_s / tbl_denom;
                tbl_loss += 0.5 * sq / tbl_denom;
            }
        }

        let has_aux_targets = matches!(mode, V2TrainMode::JointSl | V2TrainMode::CriticWithPubAux)
            && batch.aux_wait_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.aux_own_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.aux_danger_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.ending_targets.len() >= b;

        for bi in 0..b {
            ring.reset();
            let mut c6 = [0.0f32; 6];
            c6.copy_from_slice(&batch.cond6_f32[bi * 6..(bi + 1) * 6]);

            let slen = (batch.seq_lens[bi].max(0) as usize).min(t_max);
            for ti in 0..slen {
                let idx = bi * t_max + ti;
                if batch.valid_frame_mask[idx] <= 0.5 {
                    continue;
                }
                let mut obs = V2EntityObs {
                    cells: [[-1; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
                    cont: [[0.0; V2_CONT_DIM]; V2_NUM_ENTITIES],
                    alpha: batch.alphas_f32[idx],
                };
                for ent in 0..V2_NUM_ENTITIES {
                    obs.cells[ent].copy_from_slice(
                        &batch.cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                            ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS],
                    );
                    obs.cont[ent].copy_from_slice(
                        &batch.cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                            ..idx * cont_stride + (ent + 1) * V2_CONT_DIM],
                    );
                }
                let mut mask_words = [0u64; 11];
                mask_words.copy_from_slice(&batch.legal_masks_u64[idx * 11..(idx + 1) * 11]);
                let mask = V2LegalMask(mask_words);

                let ora = if mode != V2TrainMode::ActorOnly
                    && batch.ora_sp.len() >= (idx + 1) * V2_ORACLE_SPATIAL_FLOATS
                    && batch.ora_gl.len() >= (idx + 1) * V2_ORACLE_GLOBAL_DIM
                {
                    let mut spatial = [0.0f32; V2_ORACLE_SPATIAL_FLOATS];
                    let mut global = [0.0f32; V2_ORACLE_GLOBAL_DIM];
                    spatial.copy_from_slice(
                        &batch.ora_sp
                            [idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS],
                    );
                    global.copy_from_slice(
                        &batch.ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM],
                    );
                    Some(V2OracleObs { spatial, global })
                } else {
                    None
                };

                let (inf, ext) = guard.engine.v2_forward_with_ring_cond6_ext(
                    &mut ring,
                    &obs,
                    ora.as_ref(),
                    mask,
                    &c6,
                    None,
                    true,
                );
                let act = (batch.executed_actions[idx] as usize).min(NUM_V2_ACTIONS - 1);
                let w_act = batch.actor_active_mask[idx] * batch.valid_frame_mask[idx];

                if w_act > 0.0 && matches!(mode, V2TrainMode::JointSl | V2TrainMode::ActorOnly) {
                    let ent_f = inf.policy_entropy(mask);
                    entropy_sum += w_act * ent_f / active_denom;
                    if mode == V2TrainMode::JointSl {
                        if let Some(tp_all) = &batch.target_policy_probs {
                            let tp = &tp_all[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                            let mut best_a = 0usize;
                            let mut best_p = -1.0f32;
                            for la in mask.iter() {
                                let a = la.index();
                                pol_loss -= w_act * tp[a] * inf.masked_log_probs[a] / active_denom;
                                let g = w_act * (inf.probs[a] - tp[a]) / active_denom;
                                if a < 680 {
                                    guard.v2_g_tile20[a % 20] += g;
                                } else {
                                    guard.v2_g_glob4[a - 680] += g;
                                }
                                if tp[a] > best_p {
                                    best_p = tp[a];
                                    best_a = a;
                                }
                            }
                            if inf.greedy_action(mask).index() == best_a {
                                top1_sum += w_act / active_denom;
                            }
                        } else {
                            pol_loss -= w_act * inf.masked_log_probs[act] / active_denom;
                            for la in mask.iter() {
                                let a = la.index();
                                let ind = if a == act { 1.0 } else { 0.0 };
                                let g = w_act * (inf.probs[a] - ind) / active_denom;
                                if a < 680 {
                                    guard.v2_g_tile20[a % 20] += g;
                                } else {
                                    guard.v2_g_glob4[a - 680] += g;
                                }
                            }
                            if inf.greedy_action(mask).index() == act {
                                top1_sum += w_act / active_denom;
                            }
                        }
                    } else {
                        let old_p = &batch.old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                        let old_lp = batch.old_log_probs[idx];
                        let tq = &batch.tilde_q_adv684[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                        let t_res = batch.tilde_residuals[idx];
                        let b_corr = batch.beh_corrs[idx];

                        let mut chi2 = 0.0f32;
                        let mut o_best_a = 0usize;
                        let mut o_best_p = -1.0f32;
                        let mut s_best_a = 0usize;
                        let mut s_best_lp = f32::NEG_INFINITY;
                        let mut legal_cnt = 0usize;
                        for la in mask.iter() {
                            let a = la.index();
                            let dp = inf.probs[a] - old_p[a];
                            chi2 += (dp * dp) / old_p[a].max(1e-8);
                            legal_cnt += 1;
                            if old_p[a] > o_best_p {
                                o_best_p = old_p[a];
                                o_best_a = a;
                            }
                            if inf.masked_log_probs[a] > s_best_lp {
                                s_best_lp = inf.masked_log_probs[a];
                                s_best_a = a;
                            }
                        }
                        let g_tr = chi2 <= 0.015;
                        if !g_tr {
                            clip_sum += w_act / active_denom;
                        }
                        if s_best_a == o_best_a {
                            top1_sum += w_act / active_denom;
                        }
                        if g_tr {
                            let mut dense_q = 0.0f32;
                            for la in mask.iter() {
                                let a = la.index();
                                dense_q -= inf.probs[a] * tq[a];
                            }
                            let log_ratio = (inf.masked_log_probs[act] - old_lp).clamp(-20.0, 8.0);
                            let ratio = log_ratio.exp();
                            let res_term = -ratio * b_corr * t_res;
                            let kl_unif = (legal_cnt.max(1) as f32).ln() - ent_f;
                            pol_loss += w_act * (dense_q + res_term + reg_alpha * kl_unif) / active_denom;
                            let q_bar = -dense_q;
                            for la in mask.iter() {
                                let a = la.index();
                                let ind = if a == act { 1.0 } else { 0.0 };
                                let mut g = -inf.probs[a] * (tq[a] - q_bar);
                                g -= ratio * b_corr * t_res * (ind - inf.probs[a]);
                                g += reg_alpha * inf.probs[a] * (inf.masked_log_probs[a] + ent_f);
                                let g_scaled = w_act * g / active_denom;
                                if a < 680 {
                                    guard.v2_g_tile20[a % 20] += g_scaled;
                                } else {
                                    guard.v2_g_glob4[a - 680] += g_scaled;
                                }
                            }
                        } else {
                            let mut ce_old = 0.0f32;
                            for la in mask.iter() {
                                let a = la.index();
                                ce_old -= old_p[a] * inf.masked_log_probs[a];
                                let g_scaled = w_act * 0.25 * (inf.probs[a] - old_p[a]) / active_denom;
                                if a < 680 {
                                    guard.v2_g_tile20[a % 20] += g_scaled;
                                } else {
                                    guard.v2_g_glob4[a - 680] += g_scaled;
                                }
                            }
                            pol_loss += w_act * (0.25 * ce_old) / active_denom;
                        }
                    }
                }

                if matches!(mode, V2TrainMode::JointSl | V2TrainMode::CriticWithPubAux)
                    && batch.target_g20.len() >= (idx + 1) * 20
                {
                    let g20 = &batch.target_g20[idx * 20..(idx + 1) * 20];
                    let mut rank_sq = 0.0f32;
                    for r in 0..p_cnt {
                        let diff_p = inf.v_dp[r] - g20[r];
                        rank_sq += diff_p * diff_p;
                        guard.v2_g_pubv5[r] += diff_p / valid_pub_aux_denom;
                    }
                    let mut score_sq = 0.0f32;
                    let w_s_pv = 0.25 / (p_cnt as f32);
                    for rel in 0..p_cnt {
                        let diff_s = ext.pub_s_centered4[rel] - g20[rel * 5 + 4];
                        score_sq += diff_s * diff_s;
                        if rel == 0 {
                            guard.v2_g_pubv5[4] += w_s_pv * diff_s / valid_pub_aux_denom;
                        }
                    }
                    pv_loss += 0.5 * (rank_sq + w_s_pv * score_sq) / valid_pub_aux_denom;
                }

                if has_aux_targets {
                    let mut wait_bce = 0.0f32;
                    let mut own_bce = 0.0f32;
                    let mut danger_bce = 0.0f32;
                    let t_base = idx * 3 * NUM_TILE_TOKENS;
                    for opp in 0..(p_cnt - 1) {
                        for t in 0..NUM_TILE_TOKENS {
                            if p_cnt == 3 && (1..=7).contains(&t) {
                                continue;
                            }
                            let ti_off = t_base + opp * NUM_TILE_TOKENS + t;
                            wait_bce += bce_with_logits_pos_weight(
                                ext.wait_logits[opp][t],
                                batch.aux_wait_targets[ti_off],
                                wait_pw,
                            );
                            own_bce += bce_with_logits_pos_weight(
                                ext.own_logits[opp][t],
                                batch.aux_own_targets[ti_off],
                                1.0,
                            );
                            danger_bce += bce_with_logits_pos_weight(
                                ext.danger_logits[opp][t],
                                batch.aux_danger_targets[ti_off],
                                wait_pw,
                            );
                        }
                    }
                    let end_cls = (batch.ending_targets[bi] as usize).min(V2_ENDING_CLASSES - 1);
                    let end_ce = cross_entropy_logits(&ext.ending_logits, end_cls);
                    aux_loss += (wait_bce + 0.5 * own_bce + 0.5 * danger_bce) / aux_tile_denom
                        + 0.25 * end_ce / valid_pub_aux_denom;
                }

                if mode != V2TrainMode::ActorOnly
                    && batch.target_g20.len() >= (idx + 1) * 20
                    && let Some(oq) = &inf.oracle_q
                {
                    let g20 = &batch.target_g20[idx * 20..(idx + 1) * 20];
                    if w_act > 0.0 {
                        let inv_2p = 0.5 / (p_cnt as f32);
                        let mut q_sq = 0.0f32;
                        for rel in 0..p_cnt {
                            for r in 0..p_cnt {
                                let diff_q = oq.q_actions[act][rel][r] - g20[rel * 5 + r];
                                q_sq += diff_q * diff_q;
                                if rel == 0 {
                                    guard.v2_g_qv5[r] +=
                                        q_loss_coef * w_act * (diff_q / (p_cnt as f32))
                                            / active_denom;
                                }
                            }
                            let diff_s = oq.q_actions[act][rel][4] - g20[rel * 5 + 4];
                            q_sq += 0.25 * diff_s * diff_s;
                            if rel == 0 {
                                guard.v2_g_qv5[4] +=
                                    q_loss_coef * w_act * (0.25 * diff_s / (p_cnt as f32))
                                        / active_denom;
                            }
                        }
                        q_loss += w_act * inv_2p * q_sq / active_denom;
                    }
                }
            }
        }
        let _ = aux_loss_coef;

        V2TrainMetrics {
            policy_loss: pol_loss,
            q_oracle_loss: q_loss,
            pub_value_loss: pv_loss,
            table_value_loss: tbl_loss,
            aux_loss,
            policy_entropy: entropy_sum,
            clip_fraction: clip_sum,
            top1_acc: top1_sum,
            grad_norm: 0.0,
            critic_grad_norm: 0.0,
        }
    }

    pub fn v2_step_muon_adamw(&self, cfg: &V2MuonAdamwConfig) -> V2StepGradNorms {
        let mut guard = self.inner.lock();
        guard.step += 1;
        let mut sq_actor = 0.0f32;
        for &g in &guard.v2_g_tile20 {
            sq_actor += g * g;
        }
        for &g in &guard.v2_g_glob4 {
            sq_actor += g * g;
        }
        let mut sq_critic = 0.0f32;
        for &g in &guard.v2_g_pubv5 {
            sq_critic += g * g;
        }
        for &g in &guard.v2_g_qv5 {
            sq_critic += g * g;
        }
        for &g in &guard.v2_g_tbl5 {
            sq_critic += g * g;
        }
        let actor_gn = sq_actor.sqrt();
        let critic_gn = sq_critic.sqrt();

        if cfg.adamw_actor_lr > 0.0 {
            let clip_a = if cfg.max_grad_norm > 0.0 && actor_gn > cfg.max_grad_norm {
                cfg.max_grad_norm / (actor_gn + 1e-6)
            } else {
                1.0
            };
            let s = cfg.adamw_actor_lr * 10.0 * clip_a;
            let gt = guard.v2_g_tile20;
            let gg = guard.v2_g_glob4;
            if let Some(tb) = guard.engine.weights.get_mut("ftt.readout.tile.bias") {
                for (d, &g) in tb.data.iter_mut().zip(gt.iter()) {
                    *d -= s * g;
                }
            }
            if let Some(gb) = guard.engine.weights.get_mut("ftt.readout.global.bias") {
                for (d, &g) in gb.data.iter_mut().zip(gg.iter()) {
                    *d -= s * g;
                }
            }
        }
        if cfg.adamw_critic_lr > 0.0 {
            let clip_c = if cfg.max_grad_norm > 0.0 && critic_gn > cfg.max_grad_norm {
                cfg.max_grad_norm / (critic_gn + 1e-6)
            } else {
                1.0
            };
            let s = cfg.adamw_critic_lr * 10.0 * clip_c;
            let gpv = guard.v2_g_pubv5;
            let gqv = guard.v2_g_qv5;
            let gtb = guard.v2_g_tbl5;
            if let Some(pvb) = guard.engine.weights.get_mut("ftt.pub_value.fc2.bias") {
                for (d, &g) in pvb.data.iter_mut().zip(gpv.iter()) {
                    *d -= s * g;
                }
            }
            if let Some(qvb) = guard.engine.weights.get_mut("ftt.q_oracle.v_fc2.bias") {
                for (d, &g) in qvb.data.iter_mut().zip(gqv.iter()) {
                    *d -= s * g;
                }
            }
            if let Some(tvb) = guard.engine.weights.get_mut("ftt.table_value.fc3.bias") {
                for (d, &g) in tvb.data.iter_mut().zip(gtb.iter()) {
                    *d -= s * g;
                }
            }
        }
        let prev = guard.engine.weights.clone();
        guard.engine = PureCpuEngine::new(prev);
        guard.v2_g_tile20 = [0.0; 20];
        guard.v2_g_glob4 = [0.0; 4];
        guard.v2_g_pubv5 = [0.0; 5];
        guard.v2_g_qv5 = [0.0; 5];
        guard.v2_g_tbl5 = [0.0; 5];
        V2StepGradNorms {
            actor_grad_norm: actor_gn,
            critic_grad_norm: critic_gn,
        }
    }

    pub fn v2_update_ema(&self, decay: f32, include_actor: bool) {
        let mut guard = self.inner.lock();
        Self::update_smoke_ema_filtered(&mut guard, decay, !include_actor);
    }

    pub fn v2_export_grads(&self) -> JanriWeights {
        let guard = self.inner.lock();
        let mut g = guard.engine.weights.clone();
        for pt in &mut g.tensors {
            pt.data.fill(0.0);
        }
        if let Some(tb) = g.get_mut("ftt.readout.tile.bias") {
            tb.data.copy_from_slice(&guard.v2_g_tile20);
        }
        if let Some(gb) = g.get_mut("ftt.readout.global.bias") {
            gb.data.copy_from_slice(&guard.v2_g_glob4);
        }
        if let Some(pvb) = g.get_mut("ftt.pub_value.fc2.bias") {
            pvb.data.copy_from_slice(&guard.v2_g_pubv5);
        }
        if let Some(qvb) = g.get_mut("ftt.q_oracle.v_fc2.bias") {
            qvb.data.copy_from_slice(&guard.v2_g_qv5);
        }
        if let Some(tvb) = g.get_mut("ftt.table_value.fc3.bias") {
            tvb.data.copy_from_slice(&guard.v2_g_tbl5);
        }
        g
    }

    pub fn v2_import_grads(&self, grads: &JanriWeights) {
        let mut guard = self.inner.lock();
        if let Some(tb) = grads.get("ftt.readout.tile.bias") {
            guard.v2_g_tile20.copy_from_slice(&tb.data);
        }
        if let Some(gb) = grads.get("ftt.readout.global.bias") {
            guard.v2_g_glob4.copy_from_slice(&gb.data);
        }
        if let Some(pvb) = grads.get("ftt.pub_value.fc2.bias") {
            guard.v2_g_pubv5.copy_from_slice(&pvb.data);
        }
        if let Some(qvb) = grads.get("ftt.q_oracle.v_fc2.bias") {
            guard.v2_g_qv5.copy_from_slice(&qvb.data);
        }
        if let Some(tvb) = grads.get("ftt.table_value.fc3.bias") {
            guard.v2_g_tbl5.copy_from_slice(&tvb.data);
        }
    }

    #[allow(clippy::needless_range_loop)]
    pub fn v2_eval_seq_sl_no_grad(
        &self,
        batch: &V2SeqTrainMicroBatch,
        denoms: V2GlobalDenoms,
        use_ema: bool,
    ) -> V2TrainMetrics {
        let eval_eng = {
            let guard = self.inner.lock();
            if use_ema {
                PureCpuEngine::new(guard.ema_weights.clone())
            } else {
                PureCpuEngine::new(guard.engine.weights.clone())
            }
        };
        let b = batch.batch_seqs;
        let t_max = batch.max_seq_len;
        if b * t_max == 0 && batch.table_batch_size == 0 {
            return V2TrainMetrics::default();
        }
        let p_cnt = eval_eng.weights.config.active_players();
        let wait_pw = if eval_eng.weights.config.wait_pos_weight > 1e-6 {
            eval_eng.weights.config.wait_pos_weight
        } else {
            6.0
        };
        let mut ring = V2RingHistory::new(&eval_eng.weights.config);
        let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
        let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
        let valid_denom = denoms.n_valid_pub_aux.max(1.0);
        let active_denom = denoms.w_active.max(1e-6);
        let tbl_denom = denoms.b_table_samples.max(1.0);
        let aux_tile_denom = valid_denom * (((p_cnt - 1) * NUM_TILE_TOKENS) as f32);

        let mut pol_loss = 0.0f32;
        let mut q_loss = 0.0f32;
        let mut pv_loss = 0.0f32;
        let mut tbl_loss = 0.0f32;
        let mut aux_loss = 0.0f32;
        let mut entropy_sum = 0.0f32;
        let mut top1_sum = 0.0f32;

        for ti in 0..batch.table_batch_size {
            let mut tbl_arr = [0.0f32; TABLE_OBS_DIM];
            tbl_arr.copy_from_slice(
                &batch.table_obs_f32[ti * TABLE_OBS_DIM..(ti + 1) * TABLE_OBS_DIM],
            );
            let mut c6 = [0.0f32; 6];
            c6.copy_from_slice(&batch.table_cond6_f32[ti * 6..(ti + 1) * 6]);
            let tv = eval_eng.v2_forward_table_values_cond6(&[tbl_arr], &[c6])[0];
            let term = &batch.terminal_v5[ti * 5..(ti + 1) * 5];
            let mut sq = 0.0f32;
            for r in 0..p_cnt {
                let diff = tv[r] - term[r];
                sq += diff * diff;
            }
            let diff_s = tv[4] - term[4];
            sq += 0.25 * diff_s * diff_s;
            tbl_loss += 0.5 * sq / tbl_denom;
        }

        let has_aux_targets = batch.aux_wait_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.aux_own_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.aux_danger_targets.len() >= b * t_max * 3 * NUM_TILE_TOKENS
            && batch.ending_targets.len() >= b;

        for bi in 0..b {
            ring.reset();
            let mut c6 = [0.0f32; 6];
            c6.copy_from_slice(&batch.cond6_f32[bi * 6..(bi + 1) * 6]);
            let slen = (batch.seq_lens[bi].max(0) as usize).min(t_max);
            for ti in 0..slen {
                let idx = bi * t_max + ti;
                if batch.valid_frame_mask[idx] <= 0.5 {
                    continue;
                }
                let mut obs = V2EntityObs {
                    cells: [[-1; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
                    cont: [[0.0; V2_CONT_DIM]; V2_NUM_ENTITIES],
                    alpha: batch.alphas_f32[idx],
                };
                for ent in 0..V2_NUM_ENTITIES {
                    obs.cells[ent].copy_from_slice(
                        &batch.cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                            ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS],
                    );
                    obs.cont[ent].copy_from_slice(
                        &batch.cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                            ..idx * cont_stride + (ent + 1) * V2_CONT_DIM],
                    );
                }
                let mut mask_words = [0u64; 11];
                mask_words.copy_from_slice(&batch.legal_masks_u64[idx * 11..(idx + 1) * 11]);
                let mask = V2LegalMask(mask_words);
                let ora = if batch.ora_sp.len() >= (idx + 1) * V2_ORACLE_SPATIAL_FLOATS
                    && batch.ora_gl.len() >= (idx + 1) * V2_ORACLE_GLOBAL_DIM
                {
                    let mut spatial = [0.0f32; V2_ORACLE_SPATIAL_FLOATS];
                    let mut global = [0.0f32; V2_ORACLE_GLOBAL_DIM];
                    spatial.copy_from_slice(
                        &batch.ora_sp
                            [idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS],
                    );
                    global.copy_from_slice(
                        &batch.ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM],
                    );
                    Some(V2OracleObs { spatial, global })
                } else {
                    None
                };
                let (inf, ext) = eval_eng.v2_forward_with_ring_cond6_ext(
                    &mut ring,
                    &obs,
                    ora.as_ref(),
                    mask,
                    &c6,
                    None,
                    true,
                );
                let act = (batch.executed_actions[idx] as usize).min(NUM_V2_ACTIONS - 1);
                let w_act = batch.actor_active_mask[idx] * batch.valid_frame_mask[idx];
                if w_act > 0.0 {
                    entropy_sum += w_act * inf.policy_entropy(mask) / active_denom;
                    if let Some(ref tp) = batch.target_policy_probs
                        && tp.len() >= (idx + 1) * NUM_V2_ACTIONS
                    {
                        let tp_row = &tp[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                        let mut ce = 0.0f32;
                        let mut best_t_act = act;
                        let mut best_t_p = f32::NEG_INFINITY;
                        for la in mask.iter() {
                            let ai = la.index();
                            let p_t = tp_row[ai];
                            if p_t > 0.0 && inf.masked_log_probs[ai].is_finite() {
                                ce -= p_t * inf.masked_log_probs[ai];
                            }
                            if p_t > best_t_p {
                                best_t_p = p_t;
                                best_t_act = ai;
                            }
                        }
                        pol_loss += w_act * ce / active_denom;
                        if inf.greedy_action(mask).index() == best_t_act {
                            top1_sum += w_act / active_denom;
                        }
                    } else {
                        pol_loss -= w_act * inf.masked_log_probs[act] / active_denom;
                        if inf.greedy_action(mask).index() == act {
                            top1_sum += w_act / active_denom;
                        }
                    }
                }
                if batch.target_g20.len() >= (idx + 1) * 20 {
                    let g20 = &batch.target_g20[idx * 20..(idx + 1) * 20];
                    let mut rank_sq = 0.0f32;
                    for r in 0..p_cnt {
                        let diff_p = inf.v_dp[r] - g20[r];
                        rank_sq += diff_p * diff_p;
                    }
                    let mut score_sq = 0.0f32;
                    let w_s_pv = 0.25 / (p_cnt as f32);
                    for rel in 0..p_cnt {
                        let diff_s = ext.pub_s_centered4[rel] - g20[rel * 5 + 4];
                        score_sq += diff_s * diff_s;
                    }
                    pv_loss += 0.5 * (rank_sq + w_s_pv * score_sq) / valid_denom;
                    if w_act > 0.0
                        && let Some(oq) = &inf.oracle_q
                    {
                        let inv_2p = 0.5 / (p_cnt as f32);
                        let mut q_sq = 0.0f32;
                        for rel in 0..p_cnt {
                            for r in 0..p_cnt {
                                let diff_q = oq.q_actions[act][rel][r] - g20[rel * 5 + r];
                                q_sq += diff_q * diff_q;
                            }
                            let diff_s = oq.q_actions[act][rel][4] - g20[rel * 5 + 4];
                            q_sq += 0.25 * diff_s * diff_s;
                        }
                        q_loss += w_act * inv_2p * q_sq / active_denom;
                    }
                }
                if has_aux_targets {
                    let mut wait_bce = 0.0f32;
                    let mut own_bce = 0.0f32;
                    let mut danger_bce = 0.0f32;
                    let t_base = idx * 3 * NUM_TILE_TOKENS;
                    for opp in 0..(p_cnt - 1) {
                        for t in 0..NUM_TILE_TOKENS {
                            if p_cnt == 3 && (1..=7).contains(&t) {
                                continue;
                            }
                            let ti_off = t_base + opp * NUM_TILE_TOKENS + t;
                            wait_bce += bce_with_logits_pos_weight(
                                ext.wait_logits[opp][t],
                                batch.aux_wait_targets[ti_off],
                                wait_pw,
                            );
                            own_bce += bce_with_logits_pos_weight(
                                ext.own_logits[opp][t],
                                batch.aux_own_targets[ti_off],
                                1.0,
                            );
                            danger_bce += bce_with_logits_pos_weight(
                                ext.danger_logits[opp][t],
                                batch.aux_danger_targets[ti_off],
                                wait_pw,
                            );
                        }
                    }
                    let end_cls = (batch.ending_targets[bi] as usize).min(V2_ENDING_CLASSES - 1);
                    let end_ce = cross_entropy_logits(&ext.ending_logits, end_cls);
                    aux_loss += (wait_bce + 0.5 * own_bce + 0.5 * danger_bce) / aux_tile_denom
                        + 0.25 * end_ce / valid_denom;
                }
            }
        }
        V2TrainMetrics {
            policy_loss: pol_loss,
            q_oracle_loss: q_loss,
            pub_value_loss: pv_loss,
            table_value_loss: tbl_loss,
            aux_loss,
            policy_entropy: entropy_sum,
            clip_fraction: 0.0,
            top1_acc: top1_sum,
            grad_norm: 0.0,
            critic_grad_norm: 0.0,
        }
    }

    pub fn v2_sync_weights_from(&self, src: &Self) {
        if std::ptr::eq(self, src) {
            return;
        }
        let w = src.export_weights();
        let _ = self.import_weights(&w);
    }

    pub fn v2_add_grads_from(&self, src: &Self) {
        if std::ptr::eq(self, src) {
            return;
        }
        let src_g = {
            let sg = src.inner.lock();
            (
                sg.v2_g_tile20,
                sg.v2_g_glob4,
                sg.v2_g_pubv5,
                sg.v2_g_qv5,
                sg.v2_g_tbl5,
            )
        };
        let mut dg = self.inner.lock();
        for i in 0..20 {
            dg.v2_g_tile20[i] += src_g.0[i];
        }
        for i in 0..5 {
            dg.v2_g_pubv5[i] += src_g.2[i];
            dg.v2_g_qv5[i] += src_g.3[i];
            dg.v2_g_tbl5[i] += src_g.4[i];
        }
        for i in 0..4 {
            dg.v2_g_glob4[i] += src_g.1[i];
        }
    }
}
