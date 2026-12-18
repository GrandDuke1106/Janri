//! `Janri v2` Unified Training Pipeline (`run_v2_vrpo`):
//! 1. **Stage A (Optional Hot-Start)**: Pure-Rust Online `Teacher (models/janri_v1_ppo.safetensors) -> FTT-Student`
//!    whole-kyoku sequence distillation warmup (with `$S_3$` suit permutation augmentation and symmetric
//!    `50% / 50%` `Tedashi / Tsumogiri` priors) or optional `.mjson` sequence BC, before immediately
//!    cutting to **0% Teacher anchor**!
//! 2. **Stage B (`warmup_critic_epochs`, `freeze_actor = true`)**: On-policy FTT `RingHistory` self-play
//!    calibrating the 2-layer `$S_3$`-equivariant Dueling `Q_oracle`, 4-seat doubly-zero-sum `TableValueHead`,
//!    `pub_value`, and stop-gradient `AuxHidden` heads without perturbing the Actor backbone.
//! 3. **Stage C (Main Loop)**: 0%-Anchor Closed-Loop **`Soft-VRPO` (`NeurIPS 2026` Multi-Step Unbiased
//!    Action-Dependent Control Variates + Closed-Loop `log(alpha)` QRE Entropy Regularization)** ×
//!    **Cross-Kyoku `TableValueHead` Soft Bootstrap** + **Hybrid `Muon + AdamW` Optimizer** +
//!    **`~20%` PFSP Historical `OpponentLeague`** + **Per-Block Gradient Checkpointing & `BF16`**.

use crate::checkpoint::{
    fallback_t0_weights_from_checkpoint, restore_league_from_checkpoint_on_device,
    save_rl_checkpoint, try_load_rl_checkpoint,
};
use crate::optim::RlCooldownSchedule;
use crate::shard::{S3_PERMUTATIONS, collect_mjson_candidates, save_safetensors_atomic};
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use crate::trim_process_heap;
use anyhow::{Context, Result, bail};
use janri_arena::{
    BatchClient, DuplicateConfig, OpponentLeague, RulesetMixConfig, SeatAssignmentConfig,
    V2FrameRecord, V2KyokuRecord, V2PlayerEpisode, V2SelfPlayConfig, WorkerCoordinator,
    WorkerCoordinatorConfig, classify_v2_kyoku_ending, compute_terminal_v_dp,
    evaluate_duplicate_4seat_distributed, extract_v2_aux_targets,
    generate_v1_teacher_distill_episodes, run_v2_self_play_games_distributed,
};
use janri_core::{
    DecisionPhase, KyokuState, MjaiEvent, NUM_V2_ACTIONS, PlayerState, RankWeights, RulesetConfig,
    V2Action, V2LegalMask, V2MjaiFrameDisposition, V2TileFamily, classify_v2_mjai_frame_emission,
    open_mjai_reader,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    OptimGroupConfig, RlStepMetrics, SafetensorsDtype, TrainEngine, V2_DEFAULT_EVAL_ALPHA,
    V2MuonAdamwConfig, V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMetrics,
};
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_FLOATS, OracleHandsView,
    TABLE_OBS_DIM, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES, V2EntityObs, encode_table_obs,
};
use janri_shanten::{HandCounts, MeldInfo, MeldKind, MjaiTile, Tile34};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::BufRead;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Minimum clamp on `\ln \pi_{old}(a_t | I_t)` inside closed-loop `Soft-VRPO` advantages (`>= -12.0`).
pub const SOFT_VRPO_MIN_LOG_PROB: f32 = -12.0;

/// Compute multi-step unbiased **`Soft-VRPO`** (`NeurIPS 2026`) 4-rank control-variate return targets
/// $G_{4,t}^{\text{VRPO},\lambda}$ and closed-loop temperature-coupled scalar advantages
/// $\tilde{A}(s_t, a_t; \alpha)$ across a single kyoku's frame sequence (`T >= 1`).
///
/// ### Mathematical Invariants (Verified in Gate 3 Unit Tests)
/// 1. **Zero Strategy-Fusion Bias**: $Q_{\text{oracle}}(s_{t+k}, a_{t+k}) - V_{\text{base}}(s_{t+k})$
///    enters ONLY at strictly future steps $t + k \ge t + 1$, where conditional independence of
///    $\pi_{\text{old}}(\cdot \mid I_{t+k})$ from hidden opponent hands + $\pi_{\text{old}}$-weighted
///    Dueling centering guarantees $\mathbb{E}_{a \sim \pi_{\text{old}}}[Q_{\text{oracle}} - V_{\text{base}} \mid s_{t+k}] \equiv \mathbf{0}$.
/// 2. **Exact Passive-Frame Telescoping**: Whenever frame $t + 1$ has `is_forced[t + 1] == true`
///    (`legal_count == 1`, e.g. passive `NOOP` or forced Riichi `TSUMOGIRI`), $\gamma_t = 1.0$ and
///    $\lambda_t = 1.0$ are enforced so $V_{\text{base}}(s_{t+1}) + 1.0 \cdot (G_{t+1} - V_{\text{base}}(s_{t+1})) \equiv G_{t+1}$
///    cancels $V_{\text{base}}(s_{t+1})$ to zero floating-point drift with zero spurious decay.
/// 3. **Exact GAE($\gamma, \lambda$) Degeneration**: When $A_{\text{raw}} \equiv 0$
///    ($Q_{\text{oracle}}(s, a) \equiv V_{\text{base}}(s)$), $G_{4,t}^{\text{VRPO},\lambda} - V_{\text{base}}(s_t)$
///    equals standard multi-step GAE($\gamma, \lambda$) identically.
#[allow(clippy::too_many_arguments)]
pub fn compute_soft_vrpo_kyoku_targets(
    rank_weights: RankWeights,
    alpha: f32,
    is_forced: &[bool],
    v_base: &[[f32; 4]],
    q_exec: &[[f32; 4]],
    exec_log_probs: &[f32],
    entropies: &[f32],
    terminal_v_dp: [f32; 4],
    post_kyoku_table_v_dp: Option<[f32; 4]>,
    kyoku_bootstrap_mix: f32,
    gamma: f32,
    gae_lambda: f32,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let n = is_forced.len();
    assert_eq!(n, v_base.len());
    assert_eq!(n, q_exec.len());
    assert_eq!(n, exec_log_probs.len());
    assert_eq!(n, entropies.len());
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    let mix = kyoku_bootstrap_mix.clamp(0.0, 1.0);
    let v_end = match post_kyoku_table_v_dp {
        Some(vt) => [
            mix * vt[0] + (1.0 - mix) * terminal_v_dp[0],
            mix * vt[1] + (1.0 - mix) * terminal_v_dp[1],
            mix * vt[2] + (1.0 - mix) * terminal_v_dp[2],
            mix * vt[3] + (1.0 - mix) * terminal_v_dp[3],
        ],
        None => terminal_v_dp,
    };

    let mut target_g4 = vec![[0.0f32; 4]; n];
    target_g4[n - 1] = v_end;

    for t in (0..n - 1).rev() {
        let (gt, lt) = if is_forced[t + 1] {
            (1.0f32, 1.0f32)
        } else {
            (gamma, gae_lambda)
        };
        let next_v = v_base[t + 1];
        let next_g = target_g4[t + 1];
        let next_q = if is_forced[t + 1] {
            next_v
        } else {
            q_exec[t + 1]
        };
        let mut g_cur = [0.0f32; 4];
        for r in 0..4 {
            g_cur[r] = gt * (next_v[r] + lt * (next_g[r] - next_q[r]));
        }
        target_g4[t] = g_cur;
    }

    let w = rank_weights.0;
    let rms_w = rank_weights.rms().max(1e-4);
    let mut soft_advantages = vec![0.0f32; n];

    for t in 0..n {
        if is_forced[t] {
            soft_advantages[t] = 0.0;
            continue;
        }
        let g = target_g4[t];
        let vb = v_base[t];
        let raw_u = w[0] * (g[0] - vb[0])
            + w[1] * (g[1] - vb[1])
            + w[2] * (g[2] - vb[2])
            + w[3] * (g[3] - vb[3]);
        let lp_clamped = exec_log_probs[t].max(SOFT_VRPO_MIN_LOG_PROB);
        let ent = entropies[t];
        soft_advantages[t] = (raw_u / rms_w) - alpha * (lp_clamped + ent);
    }

    (target_g4, soft_advantages)
}

/// Full configuration for `Janri v2` (`FTT + RingHistory + Soft-VRPO + TableValueHead + Muon/AdamW`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoConfig {
    /// Optional `Janri v2` `.safetensors` checkpoint to initialize weights directly.
    pub init_weights_path: Option<PathBuf>,
    /// Optional `Janri v1` Teacher `.safetensors` (e.g. `models/janri_v1_ppo.safetensors`) for
    /// Stage A Online `Teacher -> FTT-Student` Sequence Distillation Warmup.
    pub distill_teacher_path: Option<PathBuf>,
    /// Optional `.mjson` / `.mjson.gz` files or directories for Stage A offline sequence BC warmup.
    pub mjson_bc_paths: Vec<PathBuf>,
    /// Number of Stage A Online Sequence Distillation / `.mjson` BC warmup epochs (`0` = skip Stage A;
    /// immediately enters 0%-Teacher-anchor training after `epoch > distill_epochs`).
    pub distill_epochs: usize,
    /// Number of Stage B frozen-Actor Critic warmup epochs (`freeze_actor = true`, calibrating
    /// `Q_oracle`, `TableValueHead`, `pub_value`, and `AuxHidden` on pure FTT self-play).
    pub warmup_critic_epochs: usize,
    /// Total training epochs (`Stage A + Stage B + Stage C <= epochs`).
    pub epochs: usize,
    /// Self-play (or Teacher distillation) 4-player Hanchan games generated per epoch.
    pub games_per_epoch: usize,
    /// Number of whole-kyoku sequences packed per forward/backward micro-batch (`8` default on 24GB/32GB GPUs).
    pub microbatch_kyokus: usize,
    /// Number of micro-batches accumulated per `Muon + AdamW` optimizer step (`4` default => `32` kyokus/step).
    pub grad_accum_steps: usize,
    /// Number of PPO/VRPO optimization passes over each epoch's collected rollout sequences (`2` default).
    pub ppo_epochs_per_rollout: usize,
    /// Apply random `$S_3$` suit permutation augmentation to whole-kyoku sequences during Stage A distillation/BC.
    pub distill_suit_augment: bool,
    /// Minimum QRE exploration temperature `\alpha` sampled log-uniformly per `(kyoku, seat)` (`0.002` default).
    pub alpha_min: f32,
    /// Maximum QRE exploration temperature `\alpha` sampled log-uniformly per `(kyoku, seat)` (`0.040` default).
    pub alpha_max: f32,
    /// Soft cross-kyoku `TableValueHead` bootstrap mix during Stage C RL (`0.70` default; `0.0` during Stages A & B).
    pub kyoku_bootstrap_mix: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub q_loss_coef: f32,
    pub aux_loss_coef: f32,
    /// Stage A (`distill_warmup`) optimizer config.
    pub distill_optim: V2MuonAdamwConfig,
    /// Stage B (`critic_warmup`, `freeze_actor = true`) optimizer config.
    pub critic_optim: V2MuonAdamwConfig,
    /// Stage C (`soft_vrpo_rl`) optimizer config.
    pub rl_optim: V2MuonAdamwConfig,
    pub cooldown: RlCooldownSchedule,
    pub ruleset_mix: RulesetMixConfig,
    /// `OpponentLeague` PFSP seat assignment (`self_play_seat_prob = 0.80` -> `~20%` PFSP historical snapshots).
    pub seat_assignment: SeatAssignmentConfig,
    pub league_snapshot_interval: usize,
    pub max_league_snapshots: usize,
    /// Optional baseline examiner `.safetensors` (e.g. `models/janri_v1_ppo.safetensors`) placed in `OpponentLeague`.
    pub examiner_weights_path: Option<PathBuf>,
    pub examiner_retire_epochs: Option<usize>,
    pub model_config: ModelConfig,
    pub use_cuda: bool,
    pub cuda_device: usize,
    pub use_bf16: bool,
    pub worker_listen: Option<String>,
    pub worker_token: Option<String>,
    pub worker_sync_every: usize,
    pub allow_pure_cpu_smoke: bool,
    pub seed: u64,
    /// Optional fixed `.safetensors` anchor (e.g. `models/janri_v1_ppo.safetensors`) for periodic cross-gen `eval-duplicate`.
    pub eval_anchor_path: Option<PathBuf>,
    pub eval_interval: usize,
    pub eval_wall_sets: usize,
    pub eval_rulesets: Vec<(String, RulesetConfig)>,
    pub checkpoint_interval: usize,
    pub resume: bool,
    pub resume_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub tail_fraction: f32,
    pub output_dtype: SafetensorsDtype,
    pub strip_oracle_critic_on_output: bool,
    pub output_path: PathBuf,
}

impl Default for V2VrpoConfig {
    fn default() -> Self {
        Self {
            init_weights_path: None,
            distill_teacher_path: None,
            mjson_bc_paths: Vec::new(),
            distill_epochs: 0,
            warmup_critic_epochs: 1,
            epochs: 100,
            games_per_epoch: 32,
            microbatch_kyokus: 8,
            grad_accum_steps: 4,
            ppo_epochs_per_rollout: 2,
            distill_suit_augment: true,
            alpha_min: 0.002,
            alpha_max: 0.040,
            kyoku_bootstrap_mix: 0.70,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_eps: 0.18,
            q_loss_coef: 1.0,
            aux_loss_coef: 0.25,
            distill_optim: V2MuonAdamwConfig::distill_warmup(),
            critic_optim: V2MuonAdamwConfig::critic_warmup(),
            rl_optim: V2MuonAdamwConfig::soft_vrpo_rl(),
            cooldown: RlCooldownSchedule::default(),
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            seat_assignment: SeatAssignmentConfig::v2_vrpo(),
            league_snapshot_interval: 10,
            max_league_snapshots: 24,
            examiner_weights_path: None,
            examiner_retire_epochs: Some(80),
            model_config: ModelConfig::v2_default(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: true,
            worker_listen: None,
            worker_token: None,
            worker_sync_every: 1,
            allow_pure_cpu_smoke: false,
            seed: 20261218,
            eval_anchor_path: None,
            eval_interval: 25,
            eval_wall_sets: 32,
            eval_rulesets: vec![
                (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
                ("m-league".to_string(), RulesetConfig::m_league()),
            ],
            checkpoint_interval: 5,
            resume: false,
            resume_dir: None,
            save_dir: None,
            tail_fraction: 0.15,
            output_dtype: SafetensorsDtype::BF16,
            strip_oracle_critic_on_output: true,
            output_path: PathBuf::from("models/janri_v2_ftt.safetensors"),
        }
    }
}

/// Summary report returned by [`run_v2_vrpo`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoReport {
    pub epochs_completed: usize,
    pub distill_epochs_run: usize,
    pub critic_warmup_epochs_run: usize,
    pub vrpo_rl_epochs_run: usize,
    pub total_games: usize,
    pub total_kyokus: usize,
    pub total_optim_steps: usize,
    pub initial_metrics: V2TrainMetrics,
    pub final_metrics: V2TrainMetrics,
    /// Mean policy entropy on low-`\alpha` kyokus (`\alpha < \sqrt{\alpha_{min}\alpha_{max}}`) in the latest RL epoch.
    pub low_alpha_entropy: f32,
    /// Mean policy entropy on high-`\alpha` kyokus (`\alpha >= \sqrt{\alpha_{min}\alpha_{max}}`) in the latest RL epoch.
    pub high_alpha_entropy: f32,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub output_path: PathBuf,
}

fn to_legacy_rl_metrics(m: V2TrainMetrics) -> RlStepMetrics {
    RlStepMetrics {
        policy_loss: m.policy_loss,
        value_loss: m.pub_value_loss,
        kl_div: 0.0,
        oracle_value_loss: m.q_oracle_loss,
        grad_norm: m.grad_norm,
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        table_value_loss: m.table_value_loss,
        hl_gauss_loss: m.aux_loss,
    }
}

fn from_legacy_rl_metrics(m: RlStepMetrics) -> V2TrainMetrics {
    V2TrainMetrics {
        policy_loss: m.policy_loss,
        q_oracle_loss: m.oracle_value_loss,
        pub_value_loss: m.value_loss,
        table_value_loss: m.table_value_loss,
        aux_loss: m.hl_gauss_loss,
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        top1_acc: 0.0,
        grad_norm: m.grad_norm,
    }
}

/// Evaluate 4-seat doubly-zero-sum centered `TableValueHead` predictions across a batch of
/// `[[f32; TABLE_OBS_DIM]; 4]` inter-kyoku scoreboard boundaries.
fn eval_centered_4seat_table_boundaries(
    engine: &InferenceEngine,
    quads: &[[[f32; TABLE_OBS_DIM]; 4]],
    rws: &[RankWeights],
) -> Vec<[[f32; 4]; 4]> {
    if quads.is_empty() {
        return Vec::new();
    }
    let mut flat_obs = Vec::with_capacity(quads.len() * 4);
    let mut flat_rws = Vec::with_capacity(quads.len() * 4);
    for (q, &rw) in quads.iter().zip(rws.iter()) {
        flat_obs.extend_from_slice(q);
        flat_rws.extend([rw; 4]);
    }
    let raw = engine.forward_table_values(&flat_obs, &flat_rws);
    let mut out = Vec::with_capacity(quads.len());
    for chunk in raw.as_chunks::<4>().0 {
        let mut col_mean = [0.0f32; 4];
        for row in chunk {
            for r in 0..4 {
                col_mean[r] += 0.25 * row[r];
            }
        }
        let mut centered = [[0.0f32; 4]; 4];
        for s in 0..4 {
            for r in 0..4 {
                centered[s][r] = chunk[s][r] - col_mean[r];
            }
            let row_mean =
                0.25 * (centered[s][0] + centered[s][1] + centered[s][2] + centered[s][3]);
            for cell in &mut centered[s] {
                *cell -= row_mean;
            }
        }
        out.push(centered);
    }
    out
}

/// Pack a slice of `[&V2KyokuRecord]` into a padded `[B_seq, T_pad]` [`V2SeqEvalMicroBatch`].
fn pack_v2_seq_eval_microbatch(kyokus: &[&V2KyokuRecord]) -> V2SeqEvalMicroBatch {
    let b = kyokus.len();
    let t_max = kyokus
        .iter()
        .map(|k| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![-1i16; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut delta_w_f32 = Vec::with_capacity(b * 4);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut ora_sp = vec![0.0f32; bt * ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * ORACLE_GLOBAL_DIM];

    for (bi, ky) in kyokus.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        delta_w_f32.extend_from_slice(&ky.rank_weights.delta_from_tenhou());
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * ORACLE_SPATIAL_FLOATS..(idx + 1) * ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * ORACLE_GLOBAL_DIM..(idx + 1) * ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
        }
    }

    V2SeqEvalMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        delta_w_f32,
        legal_masks_u64,
        executed_actions,
        ora_sp,
        ora_gl,
    }
}

struct PreparedKyokuTargets {
    old_probs: Vec<[f32; NUM_V2_ACTIONS]>,
    old_log_probs: Vec<f32>,
    target_g4: Vec<[f32; 4]>,
    soft_advantages: Vec<f32>,
}

/// Pack a slice of `(kyoku, Option<&PreparedKyokuTargets>)` into a [`V2SeqTrainMicroBatch`].
/// When `is_distill_mode == true`, populates `target_policy_probs` from `frame.teacher_policy_probs`;
/// otherwise populates `old_probs`, `old_log_probs`, `target_g4`, and `soft_advantages` for `Soft-VRPO`.
fn pack_v2_seq_train_microbatch(
    items: &[(&V2KyokuRecord, Option<&PreparedKyokuTargets>)],
    is_distill_mode: bool,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = items
        .iter()
        .map(|(k, _)| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let aux_stride = 3 * NUM_TILE_TOKENS;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![-1i16; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut delta_w_f32 = Vec::with_capacity(b * 4);
    let mut table_obs_f32 = Vec::with_capacity(b * TABLE_OBS_DIM);
    let mut terminal_v_dp = Vec::with_capacity(b * 4);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g4 = vec![0.0f32; bt * 4];
    let mut ora_sp = vec![0.0f32; bt * ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * ORACLE_GLOBAL_DIM];
    let mut aux_wait_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_own_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_danger_targets = vec![0.0f32; bt * aux_stride];
    let mut ending_targets = Vec::with_capacity(b);

    let mut target_policy_probs = is_distill_mode.then(|| vec![0.0f32; bt * NUM_V2_ACTIONS]);
    let mut old_probs = if is_distill_mode {
        Vec::new()
    } else {
        vec![0.0f32; bt * NUM_V2_ACTIONS]
    };
    let mut old_log_probs = if is_distill_mode {
        Vec::new()
    } else {
        vec![0.0f32; bt]
    };
    let mut soft_advantages = if is_distill_mode {
        Vec::new()
    } else {
        vec![0.0f32; bt]
    };

    for (bi, &(ky, prep_opt)) in items.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        delta_w_f32.extend_from_slice(&ky.rank_weights.delta_from_tenhou());
        table_obs_f32.extend_from_slice(&ky.start_table_obs);
        terminal_v_dp.extend_from_slice(&ky.terminal_v_dp);
        ending_targets.push(ky.ending_class as i64);

        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_forced {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * ORACLE_SPATIAL_FLOATS..(idx + 1) * ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * ORACLE_GLOBAL_DIM..(idx + 1) * ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
            for opp in 0..3 {
                let dst_base = idx * aux_stride + opp * NUM_TILE_TOKENS;
                aux_wait_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_wait[opp]);
                aux_own_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_own[opp]);
                aux_danger_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_danger[opp]);
            }

            if let Some(ref mut t_pol) = target_policy_probs {
                target_g4[idx * 4..(idx + 1) * 4].copy_from_slice(&ky.terminal_v_dp);
                let dst = &mut t_pol[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                if let Some(ref tp) = fr.teacher_policy_probs {
                    dst.copy_from_slice(tp.as_slice());
                } else {
                    dst[fr.executed_action.index()] = 1.0;
                }
            } else if let Some(prep) = prep_opt {
                target_g4[idx * 4..(idx + 1) * 4].copy_from_slice(&prep.target_g4[ti]);
                old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS]
                    .copy_from_slice(&prep.old_probs[ti]);
                old_log_probs[idx] = prep.old_log_probs[ti];
                soft_advantages[idx] = prep.soft_advantages[ti];
            }
        }
    }

    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        delta_w_f32,
        table_obs_f32,
        terminal_v_dp,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g4,
        ora_sp,
        ora_gl,
        aux_wait_targets,
        aux_own_targets,
        aux_danger_targets,
        ending_targets,
        target_policy_probs,
        old_probs,
        old_log_probs,
        soft_advantages,
    }
}

/// Optional offline `.mjson` / `.mjson.gz` whole-kyoku V2 sequence BC extractor.
pub fn extract_v2_mjson_kyoku_sequences(
    paths: &[PathBuf],
    max_games: usize,
    rules: RulesetConfig,
) -> Result<Vec<V2KyokuRecord>> {
    let files = collect_mjson_candidates(paths)?;
    if files.is_empty() {
        bail!("no .mjson / .mjson.gz files found in {paths:?}");
    }
    let mut out_kyokus = Vec::new();
    let mut games_parsed = 0usize;

    for p in files {
        if max_games > 0 && games_parsed >= max_games {
            break;
        }
        let reader = open_mjai_reader(&p)?;
        let mut events = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let tr = line.trim();
            if !tr.is_empty()
                && let Ok(ev) = serde_json::from_str::<MjaiEvent>(tr)
            {
                events.push(ev);
            }
        }
        if !events.iter().any(|e| matches!(e, MjaiEvent::EndGame)) {
            continue;
        }
        if let Some(mut game_kyokus) =
            replay_mjai_events_into_v2_kyokus(&events, rules, games_parsed as u64 + 1)
        {
            out_kyokus.append(&mut game_kyokus);
            games_parsed += 1;
        }
    }
    Ok(out_kyokus)
}

#[inline]
fn parse_known_mjai(s: &str) -> Option<(Tile34, bool)> {
    match Tile34::parse_mjai(s)? {
        MjaiTile::Known { tile, is_aka } => Some((tile, is_aka)),
        MjaiTile::Unknown => None,
    }
}

fn parse_bakaze_idx(s: &str) -> u8 {
    match s {
        "E" => 0,
        "S" => 1,
        "W" => 2,
        _ => 3,
    }
}

/// Replay a verified omniscient `MjaiEvent` game stream into 4-seat `V2KyokuRecord` BC sequences.
fn replay_mjai_events_into_v2_kyokus(
    events: &[MjaiEvent],
    rules: RulesetConfig,
    game_id: u64,
) -> Option<Vec<V2KyokuRecord>> {
    let mut kyokus_by_seat: [Vec<V2KyokuRecord>; 4] = Default::default();
    let mut cur_ks: Option<KyokuState> = None;
    let mut cur_frames: [Vec<V2FrameRecord>; 4] = Default::default();
    let mut cur_start_tbl: [[f32; TABLE_OBS_DIM]; 4] = [[0.0; TABLE_OBS_DIM]; 4];
    let mut latest_scores = [rules.start_score; 4];
    let mut latest_kyotaku = 0u8;
    let mut kyoku_seq = 0u16;

    let mut idx = 0usize;
    while idx < events.len() {
        match &events[idx] {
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
                let rw_wind = parse_bakaze_idx(bakaze);
                let k_idx = kyoku.saturating_sub(1);
                let sc = scores.unwrap_or(latest_scores);
                latest_scores = sc;
                latest_kyotaku = *kyotaku;
                let (dora_t, dora_aka) = parse_known_mjai(dora_marker)?;
                let mut players: [PlayerState; 4] = Default::default();
                for s in 0..4 {
                    let mut hc = HandCounts::new();
                    for tile_str in &tehais[s] {
                        let (t, is_aka) = parse_known_mjai(tile_str)?;
                        hc.add(t, is_aka);
                    }
                    players[s].hand = hc;
                }
                let mut ks = KyokuState::new_from_stream(
                    rules, rw_wind, k_idx, *honba, *kyotaku, *oya, sc, dora_t, players,
                );
                if dora_aka && let Some(slot) = dora_t.aka_slot() {
                    ks.dora_indicator_aka_mask |= 1u8 << slot;
                }
                ks.live_remaining = 70;
                cur_start_tbl = std::array::from_fn(|s| {
                    encode_table_obs(&rules, rw_wind, k_idx, *honba, *kyotaku, sc, s as u8)
                });
                cur_frames = Default::default();
                cur_ks = Some(ks);
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if let Some(ref mut ks) = cur_ks {
                    let (t, is_aka) = parse_known_mjai(pai)?;
                    let a = (*actor as usize) & 3;
                    ks.players[a].hand.add(t, is_aka);
                    ks.players[a].last_drawn = Some((t, is_aka));
                    ks.live_remaining = ks.live_remaining.saturating_sub(1);
                    ks.phase = DecisionPhase::SelfTurn { actor: *actor };

                    // Look ahead to `actor`'s turn action event (`Reach + Dahai`, `Dahai`, `Ankan`, `Kakan`, `Hora`, `Ryukyoku`)
                    if let Some((v2_act, skip_extra)) =
                        match_next_self_turn_v2_action(&events[idx + 1..], *actor)
                    {
                        let mask = ks.legal_v2_actions(*actor);
                        if mask.contains(v2_act) {
                            let is_forced = mask.is_forced();
                            let obs = V2EntityObs::encode(
                                ks,
                                *actor,
                                rules.rank_weights,
                                V2_DEFAULT_EVAL_ALPHA,
                                false,
                            );
                            let ora =
                                HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, *actor));
                            let (aw, ao, ad) = extract_v2_aux_targets(ks, *actor);
                            let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
                            dist[v2_act.index()] = 1.0;
                            cur_frames[a].push(V2FrameRecord {
                                obs,
                                ora_obs: Some(ora),
                                legal_mask: mask,
                                executed_action: v2_act,
                                is_forced,
                                worker_old_log_prob: 0.0,
                                aux_wait: aw,
                                aux_own: ao,
                                aux_danger: ad,
                                teacher_policy_probs: (!is_forced).then_some(dist),
                            });
                        }
                        let _ = skip_extra;
                    }
                }
            }
            MjaiEvent::Reach { actor } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.players[(*actor as usize) & 3].reach_declared = true;
                }
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let (t, is_aka) = parse_known_mjai(pai)?;
                    let is_r = ks.players[(*actor as usize) & 3].reach_declared
                        && !ks.players[(*actor as usize) & 3].is_riichi;
                    ks.execute_discard_without_auto_resolve(
                        *actor,
                        t,
                        is_aka,
                        is_r,
                        Some(*tsumogiri),
                    );
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let (ct, c_aka) = parse_known_mjai(pai)?;
                    let (p1, a1) = parse_known_mjai(&consumed[0])?;
                    let (p2, a2) = parse_known_mjai(&consumed[1])?;
                    let min_t = ct.0.min(p1.0).min(p2.0);
                    let pl = &mut ks.players[(*actor as usize) & 3];
                    pl.hand.remove(p1, a1);
                    pl.hand.remove(p2, a2);
                    pl.last_drawn = None;
                    if let Some(last_d) = ks.players[(*target as usize) & 3].discards.last_mut() {
                        last_d.was_called = true;
                    }
                    let aka_cnt = u8::from(c_aka) + u8::from(a1) + u8::from(a2);
                    ks.players[(*actor as usize) & 3].melds.push(MeldInfo {
                        kind: MeldKind::Chi,
                        base_tile: Tile34(min_t),
                        aka_count: aka_cnt,
                        from_who: Some(*target),
                        called_tile: Some(ct),
                        called_is_aka: c_aka,
                    });
                    ks.any_call_or_kan = true;
                    ks.phase = DecisionPhase::MeldDiscard { actor: *actor };
                    record_mjai_meld_discard_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let (ct, c_aka) = parse_known_mjai(pai)?;
                    let (_, a1) = parse_known_mjai(&consumed[0])?;
                    let (_, a2) = parse_known_mjai(&consumed[1])?;
                    let pl = &mut ks.players[(*actor as usize) & 3];
                    pl.hand.remove(ct, a1);
                    pl.hand.remove(ct, a2);
                    pl.last_drawn = None;
                    if let Some(last_d) = ks.players[(*target as usize) & 3].discards.last_mut() {
                        last_d.was_called = true;
                    }
                    let aka_cnt = u8::from(c_aka) + u8::from(a1) + u8::from(a2);
                    ks.players[(*actor as usize) & 3].melds.push(MeldInfo {
                        kind: MeldKind::Pon,
                        base_tile: ct,
                        aka_count: aka_cnt,
                        from_who: Some(*target),
                        called_tile: Some(ct),
                        called_is_aka: c_aka,
                    });
                    ks.any_call_or_kan = true;
                    ks.phase = DecisionPhase::MeldDiscard { actor: *actor };
                    record_mjai_meld_discard_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let (ct, c_aka) = parse_known_mjai(pai)?;
                    let mut aka_cnt = u8::from(c_aka);
                    let pl = &mut ks.players[(*actor as usize) & 3];
                    for c_str in consumed {
                        let (_, ca) = parse_known_mjai(c_str)?;
                        pl.hand.remove(ct, ca);
                        aka_cnt += u8::from(ca);
                    }
                    pl.last_drawn = None;
                    if let Some(last_d) = ks.players[(*target as usize) & 3].discards.last_mut() {
                        last_d.was_called = true;
                    }
                    ks.players[(*actor as usize) & 3].melds.push(MeldInfo {
                        kind: MeldKind::Daiminkan,
                        base_tile: ct,
                        aka_count: aka_cnt,
                        from_who: Some(*target),
                        called_tile: Some(ct),
                        called_is_aka: c_aka,
                    });
                    ks.any_call_or_kan = true;
                    ks.total_kans = ks.total_kans.saturating_add(1);
                    for seat in 0..4u8 {
                        if seat != *actor {
                            let obs = V2EntityObs::encode(
                                ks,
                                seat,
                                rules.rank_weights,
                                V2_DEFAULT_EVAL_ALPHA,
                                true,
                            );
                            let ora =
                                HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, seat));
                            let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
                            cur_frames[seat as usize].push(V2FrameRecord {
                                obs,
                                ora_obs: Some(ora),
                                legal_mask: V2LegalMask::NOOP_ONLY,
                                executed_action: V2Action::NOOP,
                                is_forced: true,
                                worker_old_log_prob: 0.0,
                                aux_wait: aw,
                                aux_own: ao,
                                aux_danger: ad,
                                teacher_policy_probs: None,
                            });
                        }
                    }
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ref mut ks) = cur_ks {
                    let (kt, _) = parse_known_mjai(&consumed[0])?;
                    let mut aka_cnt = 0u8;
                    let pl = &mut ks.players[(*actor as usize) & 3];
                    for c_str in consumed {
                        let (_, ca) = parse_known_mjai(c_str)?;
                        pl.hand.remove(kt, ca);
                        aka_cnt += u8::from(ca);
                    }
                    pl.last_drawn = None;
                    ks.players[(*actor as usize) & 3].melds.push(MeldInfo {
                        kind: MeldKind::Ankan,
                        base_tile: kt,
                        aka_count: aka_cnt,
                        from_who: None,
                        called_tile: None,
                        called_is_aka: false,
                    });
                    ks.any_call_or_kan = true;
                    ks.total_kans = ks.total_kans.saturating_add(1);
                    ks.phase = DecisionPhase::Claim {
                        discarder: *actor,
                        tile: kt,
                        is_aka: false,
                        is_kakan: false,
                        is_ankan: true,
                    };
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    let (kt, k_aka) = parse_known_mjai(pai)?;
                    let pl = &mut ks.players[(*actor as usize) & 3];
                    pl.hand.remove(kt, k_aka);
                    pl.last_drawn = None;
                    for m in &mut pl.melds {
                        if m.kind == MeldKind::Pon && m.base_tile == kt {
                            m.kind = MeldKind::Kakan;
                            m.aka_count += u8::from(k_aka);
                            break;
                        }
                    }
                    ks.any_call_or_kan = true;
                    ks.total_kans = ks.total_kans.saturating_add(1);
                    ks.phase = DecisionPhase::Claim {
                        discarder: *actor,
                        tile: kt,
                        is_aka: k_aka,
                        is_kakan: true,
                        is_ankan: false,
                    };
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::ReachAccepted {
                actor,
                scores,
                deltas,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let a = (*actor as usize) & 3;
                    ks.players[a].is_riichi = true;
                    ks.kyotaku = ks.kyotaku.saturating_add(1);
                    if let Some(sc) = scores {
                        ks.scores = *sc;
                    } else if let Some(d) = deltas {
                        for s in 0..4 {
                            ks.scores[s] += d[s];
                        }
                    } else {
                        ks.scores[a] -= 1000;
                    }
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                if let Some(ref mut ks) = cur_ks
                    && let Some((dt, is_aka)) = parse_known_mjai(dora_marker)
                {
                    ks.dora_indicators.push(dt);
                    if is_aka && let Some(slot) = dt.aka_slot() {
                        ks.dora_indicator_aka_mask |= 1u8 << slot;
                    }
                }
            }
            MjaiEvent::Hora { deltas, scores, .. } => {
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..4 {
                        latest_scores[s] += d[s];
                    }
                }
                latest_kyotaku = 0;
            }
            MjaiEvent::Ryukyoku { deltas, scores, .. } => {
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..4 {
                        latest_scores[s] += d[s];
                    }
                }
            }
            MjaiEvent::EndKyoku => {
                let _ = cur_ks.take();
                for s in 0..4 {
                    let frames = std::mem::take(&mut cur_frames[s]);
                    if !frames.is_empty() {
                        kyokus_by_seat[s].push(V2KyokuRecord {
                            game_id,
                            seat: s as u8,
                            kyoku_seq,
                            alpha: V2_DEFAULT_EVAL_ALPHA,
                            rank_weights: rules.rank_weights,
                            start_table_obs: cur_start_tbl[s],
                            post_kyoku_table_obs_4seat: None,
                            terminal_v_dp: [0.0; 4],
                            ending_class: 6,
                            frames,
                        });
                    }
                }
                kyoku_seq = kyoku_seq.saturating_add(1);
            }
            _ => {
                let _ = classify_v2_mjai_frame_emission;
                let _ = V2MjaiFrameDisposition::EmitNone;
                let _ = classify_v2_kyoku_ending;
            }
        }
        idx += 1;
    }

    let term_v = compute_terminal_v_dp(&rules, latest_scores, latest_kyotaku);
    let mut flat = Vec::new();
    for s in 0..4 {
        for mut ky in kyokus_by_seat[s].drain(..) {
            ky.terminal_v_dp = term_v[s];
            flat.push(ky);
        }
    }
    (!flat.is_empty()).then_some(flat)
}

fn match_next_self_turn_v2_action(tail: &[MjaiEvent], actor: u8) -> Option<(V2Action, usize)> {
    let first = tail.first()?;
    match first {
        MjaiEvent::Reach { actor: a } if *a == actor => {
            if let Some(MjaiEvent::Dahai {
                actor: a2,
                pai,
                tsumogiri,
            }) = tail.get(1)
                && *a2 == actor
            {
                let (t, is_aka) = parse_known_mjai(pai)?;
                let fam = match (*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::RiichiTedashi,
                    (false, true) => V2TileFamily::RiichiTedashiRed,
                    (true, false) => V2TileFamily::RiichiTsumogiri,
                    (true, true) => V2TileFamily::RiichiTsumogiriRed,
                };
                return Some((V2Action::from_tile_family(t, fam), 1));
            }
            None
        }
        MjaiEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_mjai(pai)?;
            let fam = match (*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            Some((V2Action::from_tile_family(t, fam), 0))
        }
        MjaiEvent::Ankan {
            actor: a, consumed, ..
        } if *a == actor => {
            let (t, _) = parse_known_mjai(&consumed[0])?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), 0))
        }
        MjaiEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_mjai(pai)?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), 0))
        }
        MjaiEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = pai.as_deref().and_then(parse_known_mjai).map(|(x, _)| x)?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Tsumo), 0))
        }
        MjaiEvent::Ryukyoku { reason, .. } if reason.as_deref() == Some("kyushukyuhai") => {
            Some((V2Action::KYUUSHU, 0))
        }
        _ => None,
    }
}

fn record_mjai_claim_window_frames(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    discarder: u8,
    rw: RankWeights,
    cur_frames: &mut [Vec<V2FrameRecord>; 4],
) {
    let DecisionPhase::Claim { tile: ct, .. } = ks.phase else {
        return;
    };
    let next_action_ev = tail
        .iter()
        .find(|e| !matches!(e, MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. }));

    for seat in 0..4u8 {
        if seat == discarder {
            continue;
        }
        let mask = ks.legal_v2_actions(seat);
        let is_forced = mask.is_forced();
        let chosen = if is_forced {
            mask.first_action().unwrap_or(V2Action::NOOP)
        } else {
            let picked = match next_action_ev {
                Some(MjaiEvent::Hora { actor, target, .. })
                    if *actor == seat && *target == discarder =>
                {
                    V2Action::from_tile_family(ct, V2TileFamily::Ron)
                }
                Some(MjaiEvent::Pon {
                    actor, consumed, ..
                }) if *actor == seat => {
                    let own_red = consumed
                        .iter()
                        .any(|s| parse_known_mjai(s).is_some_and(|(_, aka)| aka));
                    V2Action::from_tile_family(
                        ct,
                        if own_red {
                            V2TileFamily::PonRed
                        } else {
                            V2TileFamily::Pon
                        },
                    )
                }
                Some(MjaiEvent::Daiminkan { actor, .. }) if *actor == seat => {
                    V2Action::from_tile_family(ct, V2TileFamily::OpenKan)
                }
                Some(MjaiEvent::Chi {
                    actor, consumed, ..
                }) if *actor == seat => {
                    let (p1, a1) = parse_known_mjai(&consumed[0]).unwrap_or((ct, false));
                    let (p2, a2) = parse_known_mjai(&consumed[1]).unwrap_or((ct, false));
                    let own_red = a1 || a2;
                    let min_p = p1.0.min(p2.0);
                    let max_p = p1.0.max(p2.0);
                    let fam = if ct.0 < min_p {
                        if own_red {
                            V2TileFamily::ChiLowRed
                        } else {
                            V2TileFamily::ChiLow
                        }
                    } else if ct.0 > max_p {
                        if own_red {
                            V2TileFamily::ChiHighRed
                        } else {
                            V2TileFamily::ChiHigh
                        }
                    } else if own_red {
                        V2TileFamily::ChiMidRed
                    } else {
                        V2TileFamily::ChiMid
                    };
                    V2Action::from_tile_family(ct, fam)
                }
                _ => V2Action::PASS,
            };
            if mask.contains(picked) {
                picked
            } else {
                V2Action::PASS
            }
        };

        let obs = V2EntityObs::encode(ks, seat, rw, V2_DEFAULT_EVAL_ALPHA, false);
        let ora = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, seat));
        let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
        let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
        dist[chosen.index()] = 1.0;
        cur_frames[seat as usize].push(V2FrameRecord {
            obs,
            ora_obs: Some(ora),
            legal_mask: mask,
            executed_action: chosen,
            is_forced,
            worker_old_log_prob: 0.0,
            aux_wait: aw,
            aux_own: ao,
            aux_danger: ad,
            teacher_policy_probs: (!is_forced).then_some(dist),
        });
    }
}

fn record_mjai_meld_discard_frames(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    caller: u8,
    rw: RankWeights,
    cur_frames: &mut [Vec<V2FrameRecord>; 4],
) {
    for seat in 0..4u8 {
        if seat != caller {
            let obs = V2EntityObs::encode(ks, seat, rw, V2_DEFAULT_EVAL_ALPHA, false);
            let ora = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, seat));
            let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
            cur_frames[seat as usize].push(V2FrameRecord {
                obs,
                ora_obs: Some(ora),
                legal_mask: V2LegalMask::NOOP_ONLY,
                executed_action: V2Action::NOOP,
                is_forced: true,
                worker_old_log_prob: 0.0,
                aux_wait: aw,
                aux_own: ao,
                aux_danger: ad,
                teacher_policy_probs: None,
            });
        } else if let Some((v2_act, _)) = match_next_self_turn_v2_action(tail, caller) {
            let mask = ks.legal_v2_actions(caller);
            if mask.contains(v2_act) {
                let is_forced = mask.is_forced();
                let obs = V2EntityObs::encode(ks, caller, rw, V2_DEFAULT_EVAL_ALPHA, false);
                let ora = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, caller));
                let (aw, ao, ad) = extract_v2_aux_targets(ks, caller);
                let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
                dist[v2_act.index()] = 1.0;
                cur_frames[caller as usize].push(V2FrameRecord {
                    obs,
                    ora_obs: Some(ora),
                    legal_mask: mask,
                    executed_action: v2_act,
                    is_forced,
                    worker_old_log_prob: 0.0,
                    aux_wait: aw,
                    aux_own: ao,
                    aux_danger: ad,
                    teacher_policy_probs: (!is_forced).then_some(dist),
                });
            }
        }
    }
}

/// Run the full `Janri v2` (`FTT + W=128 RingHistory + 684 Actions + Soft-VRPO + TableValueHead + Muon/AdamW`)
/// training pipeline (`Online Sequence Distillation -> Critic Warmup -> 0%-Anchor Soft-VRPO RL`).
pub fn run_v2_vrpo(cfg: &V2VrpoConfig) -> Result<V2VrpoReport> {
    if cfg.epochs == 0 {
        bail!("epochs must be >= 1");
    }
    if cfg.games_per_epoch == 0 {
        bail!("games_per_epoch must be >= 1");
    }

    let resume_root = cfg.resume_dir.as_deref().or(cfg.save_dir.as_deref());
    let loaded_resume = if cfg.resume {
        match resume_root {
            Some(dir) => try_load_rl_checkpoint(dir)?,
            None => bail!("--resume requires --save-dir or --resume-dir"),
        }
    } else {
        None
    };

    let init_weights = if let Some(ref ckpt) = loaded_resume {
        if ckpt.master_weights.config.generation != ModelGeneration::V2 {
            bail!("resume checkpoint is not ModelGeneration::V2");
        }
        ckpt.master_weights.clone()
    } else if let Some(ref init_p) = cfg.init_weights_path {
        let mut w = JanriWeights::load_safetensors(init_p)?;
        if w.config.generation != ModelGeneration::V2 {
            bail!(
                "--init-weights '{}' has generation {:?}; pass V1 weights via --distill-teacher instead",
                init_p.display(),
                w.config.generation
            );
        }
        if !w.config.has_oracle_critic {
            let full_init = JanriWeights::init(
                ModelConfig {
                    has_oracle_critic: true,
                    ..w.config.clone()
                },
                cfg.seed,
            );
            for pt in &full_init.tensors {
                if pt.name.starts_with("v2.oracle_critic.") {
                    w.tensors.push(pt.clone());
                }
            }
            w.config.has_oracle_critic = true;
        }
        w
    } else {
        let mut mc = cfg.model_config.clone();
        mc.generation = ModelGeneration::V2;
        mc.is_ftt_v2 = true;
        mc.has_oracle_critic = true;
        JanriWeights::init(mc, cfg.seed)
    };

    let trainer = TrainEngine::new_on_device(
        &init_weights,
        OptimGroupConfig::online_rl(),
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref ckpt) = loaded_resume {
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
    }

    // Live rollout engine on Master (keeps weights synced with `trainer` every epoch)
    let rollout_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_weights.clone(),
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);

    // Optional Stage A V1 Teacher engine (loaded only when `distill_epochs > start_epoch`)
    let teacher_eng: Option<Arc<InferenceEngine>> = if let Some(ref tp) = cfg.distill_teacher_path {
        let tw = JanriWeights::load_safetensors(tp)
            .with_context(|| format!("failed loading --distill-teacher {}", tp.display()))?;
        if tw.config.generation != ModelGeneration::V1 {
            bail!(
                "--distill-teacher '{}' must be a ModelGeneration::V1 checkpoint (e.g. models/janri_v1_ppo.safetensors)",
                tp.display()
            );
        }
        Some(Arc::new(InferenceEngine::from_weights_on_device(
            tw,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?))
    } else {
        None
    };

    // Fixed evaluation anchor engine (`--eval-anchor` > `--distill-teacher` > `t=0` initial stripped weights)
    let eval_anchor_weights = if let Some(ref ep) = cfg.eval_anchor_path {
        JanriWeights::load_safetensors(ep)?.strip_oracle_critic()
    } else if let Some(ref te) = teacher_eng {
        te.export_weights()
    } else if let Some(ref ckpt) = loaded_resume {
        fallback_t0_weights_from_checkpoint(ckpt).strip_oracle_critic()
    } else {
        init_weights.strip_oracle_critic()
    };
    let eval_anchor_eng = Arc::new(InferenceEngine::from_weights_on_device(
        eval_anchor_weights,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let eval_anchor_client = BatchClient::direct(Arc::clone(&eval_anchor_eng));

    // Optional distributed WebSocket WorkerCoordinator (`--worker-listen 0.0.0.0:10100`)
    let coordinator = match &cfg.worker_listen {
        Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: addr.clone(),
            auth_token: cfg.worker_token.clone(),
            wire_bf16: cfg.use_bf16,
            worker_sync_every: cfg.worker_sync_every.max(1),
            ..WorkerCoordinatorConfig::default()
        })?),
        None => None,
    };

    // Historical PFSP OpponentLeague (~20% PFSP historical seats)
    let mut league = OpponentLeague::new(cfg.max_league_snapshots.max(2), cfg.seat_assignment);
    if let Some(ref ckpt) = loaded_resume {
        restore_league_from_checkpoint_on_device(
            &mut league,
            ckpt,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?;
    } else if let Some(ref ex_p) = cfg.examiner_weights_path {
        let ex_w = JanriWeights::load_safetensors(ex_p)?.strip_oracle_critic();
        let ex_eng = Arc::new(InferenceEngine::from_weights_on_device(
            ex_w,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?);
        league.add_examiner_snapshot("baseline_examiner", ex_eng);
    } else if let Some(ref te) = teacher_eng {
        league.add_examiner_snapshot("v1_ppo_examiner", Arc::clone(te));
    }

    // Optional preloaded `.mjson` BC sequences for Stage A if `mjson_bc_paths` was supplied
    let offline_bc_kyokus = if !cfg.mjson_bc_paths.is_empty() && cfg.distill_epochs > 0 {
        extract_v2_mjson_kyoku_sequences(
            &cfg.mjson_bc_paths,
            cfg.games_per_epoch * cfg.distill_epochs.max(1),
            RulesetConfig::tenhou_hanchan(),
        )?
    } else {
        Vec::new()
    };

    let start_epoch_done = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.completed_epochs);
    let mut total_games = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.total_games);
    let mut total_optim_steps = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.total_rl_steps);
    let mut total_kyokus = 0usize;
    let elapsed_offset = loaded_resume
        .as_ref()
        .map_or(0.0f64, |c| c.meta.elapsed_sec_offset);
    let mut warmup_unfreeze_logged = loaded_resume
        .as_ref()
        .is_some_and(|c| c.meta.warmup_unfreeze_logged);
    let mut entered_tail_logged = loaded_resume
        .as_ref()
        .is_some_and(|c| c.meta.entered_tail_logged);
    let mut tail_checkpoints_saved = loaded_resume
        .as_ref()
        .map_or_else(Vec::new, |c| c.meta.tail_checkpoints_saved.clone());

    let tail_start_epoch = if cfg.tail_fraction <= 0.0 {
        usize::MAX
    } else {
        let tail_n = ((cfg.epochs as f32) * cfg.tail_fraction.clamp(0.0, 1.0))
            .ceil()
            .max(1.0) as usize;
        cfg.epochs.saturating_sub(tail_n) + 1
    };
    let parse_tail_ep = |p: &std::path::Path| -> Option<usize> {
        p.file_stem()
            .and_then(|s| s.to_str())
            .and_then(|s| s.strip_prefix("tail_epoch_"))
            .and_then(|n| n.parse::<usize>().ok())
    };
    if !tail_checkpoints_saved.is_empty() {
        tail_checkpoints_saved.retain(|p| {
            let keep = parse_tail_ep(p).is_some_and(|ep| ep >= tail_start_epoch);
            if !keep {
                let _ = std::fs::remove_file(p);
            }
            keep
        });
        if let Some(ref sdir) = cfg.save_dir
            && let Ok(rd) = std::fs::read_dir(sdir)
        {
            for item in rd.flatten() {
                let path = item.path();
                if let Some(ep) = parse_tail_ep(&path)
                    && ep < tail_start_epoch
                {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }
        if tail_checkpoints_saved.is_empty() {
            entered_tail_logged = false;
        }
    }

    if let Some(ref sdir) = cfg.save_dir {
        std::fs::create_dir_all(sdir)?;
    }
    let telem_dir = resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path);
    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("janri_v2_vrpo")
        .to_string();
    let mut telemetry = TelemetryLogger::open_or_resume(
        &telem_dir,
        run_name,
        "v2-ftt-soft-vrpo",
        cfg.epochs,
        loaded_resume.as_ref().map(|c| c.meta.completed_epochs),
    )?;

    let mut initial_metrics: Option<V2TrainMetrics> = loaded_resume
        .as_ref()
        .map(|c| from_legacy_rl_metrics(c.meta.initial_metrics));
    let mut final_metrics = loaded_resume
        .as_ref()
        .map_or_else(V2TrainMetrics::default, |c| {
            from_legacy_rl_metrics(c.meta.final_metrics)
        });

    let mut distill_epochs_run = 0usize;
    let mut critic_warmup_epochs_run = 0usize;
    let mut vrpo_rl_epochs_run = 0usize;
    let mut latest_low_alpha_ent = 0.0f32;
    let mut latest_high_alpha_ent = 0.0f32;
    let alpha_split = (cfg.alpha_min.max(1e-5) * cfg.alpha_max.max(cfg.alpha_min.max(1e-5))).sqrt();

    let wall_start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ ((start_epoch_done as u64) * 0x9E37_79B9));

    for epoch in (start_epoch_done + 1)..=cfg.epochs {
        let ep_t0 = Instant::now();
        let is_distill =
            epoch <= cfg.distill_epochs && (teacher_eng.is_some() || !offline_bc_kyokus.is_empty());
        let is_critic_warmup =
            !is_distill && epoch <= cfg.distill_epochs + cfg.warmup_critic_epochs;
        let stage_gen_id: u64 = if is_distill {
            1
        } else if is_critic_warmup {
            2
        } else {
            3
        };

        if is_distill {
            distill_epochs_run += 1;
        } else if is_critic_warmup {
            critic_warmup_epochs_run += 1;
        } else {
            vrpo_rl_epochs_run += 1;
        }

        // Retire initial V1 examiner cleanly once `examiner_retire_epochs` is reached and >= 2 V2 snapshots exist
        if let Some(retire_ep) = cfg.examiner_retire_epochs
            && retire_ep > 0
            && epoch > cfg.distill_epochs + retire_ep
            && league.has_retirable_examiner()
            && league.non_pinned_count() >= 2
        {
            let retired = league.retire_examiners();
            if retired > 0 {
                let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
                let _ = telemetry.log(
                    TelemetryRecord::Event {
                        step: total_optim_steps,
                        epoch: Some(epoch),
                        elapsed_sec: elapsed_now,
                        event_type: "examiner_retired".to_string(),
                        label: format!("Retired {retired} baseline examiner(s)"),
                        value: None,
                    },
                    1,
                );
            }
        }

        if !is_distill && !is_critic_warmup && !warmup_unfreeze_logged {
            warmup_unfreeze_logged = true;
            let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
            let _ = telemetry.log(
                TelemetryRecord::Event {
                    step: total_optim_steps,
                    epoch: Some(epoch),
                    elapsed_sec: elapsed_now,
                    event_type: "warmup_unfreeze".to_string(),
                    label: "Entered 0%-Anchor Soft-VRPO + Muon Self-Play".to_string(),
                    value: None,
                },
                1,
            );
        }

        // 1. Collect whole-kyoku sequences (Stage A: Teacher distillation / BC; Stage B & C: FTT self-play)
        let sp_t0 = Instant::now();
        let v2_sp_cfg = V2SelfPlayConfig {
            num_games: cfg.games_per_epoch,
            alpha_min: cfg.alpha_min,
            alpha_max: cfg.alpha_max,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: cfg.ruleset_mix,
            base_seed: cfg
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(1_000_003)),
        };

        let mut epoch_kyokus: Vec<V2KyokuRecord> = if is_distill {
            if let Some(ref te) = teacher_eng {
                let (eps, stats) = generate_v1_teacher_distill_episodes(te, &v2_sp_cfg)?;
                total_games += stats.games_completed;
                let mut ks = Vec::new();
                for ep in eps {
                    for ky in ep.kyokus {
                        if cfg.distill_suit_augment {
                            let perm = S3_PERMUTATIONS[rng.random_range(0..6)];
                            ks.push(ky.permute_s3(&perm));
                        } else {
                            ks.push(ky);
                        }
                    }
                }
                ks
            } else {
                let take_n = (cfg.games_per_epoch * 16)
                    .min(offline_bc_kyokus.len())
                    .max(1);
                let mut ks = Vec::with_capacity(take_n);
                for _ in 0..take_n {
                    let src = &offline_bc_kyokus[rng.random_range(0..offline_bc_kyokus.len())];
                    let perm = if cfg.distill_suit_augment {
                        S3_PERMUTATIONS[rng.random_range(0..6)]
                    } else {
                        [0, 1, 2]
                    };
                    ks.push(src.permute_s3(&perm));
                }
                total_games += cfg.games_per_epoch;
                ks
            }
        } else {
            league.refresh_epoch_cohort(&mut rng);
            let (eps, stats) = run_v2_self_play_games_distributed(
                &rollout_eng,
                Some(&mut league),
                &v2_sp_cfg,
                epoch as u64,
                stage_gen_id,
                coordinator.as_ref(),
            )?;
            total_games += stats.games_completed;
            let mut ks = Vec::new();
            for ep in eps {
                let _ = V2PlayerEpisode::total_frames(&ep);
                ks.extend(ep.kyokus);
            }
            ks
        };
        let sp_secs = sp_t0.elapsed().as_secs_f64();

        if epoch_kyokus.is_empty() {
            continue;
        }
        total_kyokus += epoch_kyokus.len();

        // Pause remote Workers during GPU backward/Muon if no rollover needed, or let rollover continue!
        let grad_t0 = Instant::now();
        let mb_size = cfg.microbatch_kyokus.max(1);
        let accum_k = cfg.grad_accum_steps.max(1);

        // 2. For Stage B (Critic Warmup) & Stage C (Soft-VRPO RL):
        //    Run ONE `no_grad` epoch-start forward pass over all collected kyoku sequences + 4-seat
        //    doubly-zero-sum `TableValueHead` boundaries to compute unbiased multi-step `Soft-VRPO` targets!
        let mut prepared_targets: Vec<Option<PreparedKyokuTargets>> =
            (0..epoch_kyokus.len()).map(|_| None).collect();

        if !is_distill {
            // 2a) Evaluate 4-seat doubly-zero-sum `TableValueHead` across unique `(game_id, kyoku_seq)` boundaries
            let mut boundary_keys: Vec<(u64, u16)> = Vec::new();
            let mut boundary_map: HashMap<(u64, u16), usize> = HashMap::new();
            let mut boundary_quads: Vec<[[f32; TABLE_OBS_DIM]; 4]> = Vec::new();
            let mut boundary_rws: Vec<RankWeights> = Vec::new();

            for ky in &epoch_kyokus {
                if let Some(quad) = ky.post_kyoku_table_obs_4seat {
                    let key = (ky.game_id, ky.kyoku_seq);
                    if let std::collections::hash_map::Entry::Vacant(e) = boundary_map.entry(key) {
                        let b_idx = boundary_quads.len();
                        e.insert(b_idx);
                        boundary_keys.push(key);
                        boundary_quads.push(quad);
                        boundary_rws.push(ky.rank_weights);
                    }
                }
            }
            let centered_boundaries =
                eval_centered_4seat_table_boundaries(&rollout_eng, &boundary_quads, &boundary_rws);
            let _ = boundary_keys;

            // 2b) Sort indices by `frames.len()` to minimize `T_pad` waste during `no_grad` evaluation
            let mut eval_order: Vec<usize> = (0..epoch_kyokus.len()).collect();
            eval_order.sort_by_key(|&i| epoch_kyokus[i].frames.len());

            let mut lo_ent_sum = 0.0f64;
            let mut lo_ent_cnt = 0usize;
            let mut hi_ent_sum = 0.0f64;
            let mut hi_ent_cnt = 0usize;

            let bootstrap_mix = if is_critic_warmup {
                0.0
            } else {
                cfg.kyoku_bootstrap_mix
            };

            for chunk_idxs in eval_order.chunks(mb_size) {
                let ky_refs: Vec<&V2KyokuRecord> =
                    chunk_idxs.iter().map(|&i| &epoch_kyokus[i]).collect();
                let eval_mb = pack_v2_seq_eval_microbatch(&ky_refs);
                let eval_out = trainer.v2_eval_sequences_no_grad(&eval_mb);
                let t_max = eval_mb.max_seq_len;

                for (bi, &orig_idx) in chunk_idxs.iter().enumerate() {
                    let ky = &epoch_kyokus[orig_idx];
                    let slen = ky.frames.len();
                    let mut is_forced = Vec::with_capacity(slen);
                    let mut old_probs = Vec::with_capacity(slen);
                    let mut old_log_probs = Vec::with_capacity(slen);
                    let mut entropies = Vec::with_capacity(slen);
                    let mut v_base = Vec::with_capacity(slen);
                    let mut q_exec = Vec::with_capacity(slen);

                    for (ti, fr) in ky.frames.iter().enumerate() {
                        let flat_i = bi * t_max + ti;
                        is_forced.push(fr.is_forced);
                        let mut pi = [0.0f32; NUM_V2_ACTIONS];
                        pi.copy_from_slice(
                            &eval_out.old_probs
                                [flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS],
                        );
                        old_probs.push(pi);
                        old_log_probs.push(eval_out.exec_log_probs[flat_i]);
                        let ent = eval_out.entropies[flat_i];
                        entropies.push(ent);
                        if !fr.is_forced {
                            if ky.alpha < alpha_split {
                                lo_ent_sum += ent as f64;
                                lo_ent_cnt += 1;
                            } else {
                                hi_ent_sum += ent as f64;
                                hi_ent_cnt += 1;
                            }
                        }
                        let mut vb = [0.0f32; 4];
                        vb.copy_from_slice(&eval_out.v_base[flat_i * 4..(flat_i + 1) * 4]);
                        v_base.push(vb);
                        let mut qe = [0.0f32; 4];
                        qe.copy_from_slice(&eval_out.q_exec[flat_i * 4..(flat_i + 1) * 4]);
                        q_exec.push(qe);
                    }

                    let post_tv = ky.post_kyoku_table_obs_4seat.and_then(|_| {
                        boundary_map
                            .get(&(ky.game_id, ky.kyoku_seq))
                            .map(|&b_idx| centered_boundaries[b_idx][(ky.seat as usize) & 3])
                    });

                    let (target_g4, soft_advantages) = compute_soft_vrpo_kyoku_targets(
                        ky.rank_weights,
                        ky.alpha,
                        &is_forced,
                        &v_base,
                        &q_exec,
                        &old_log_probs,
                        &entropies,
                        ky.terminal_v_dp,
                        post_tv,
                        bootstrap_mix,
                        cfg.gamma,
                        cfg.gae_lambda,
                    );

                    prepared_targets[orig_idx] = Some(PreparedKyokuTargets {
                        old_probs,
                        old_log_probs,
                        target_g4,
                        soft_advantages,
                    });
                }
            }

            if lo_ent_cnt > 0 {
                latest_low_alpha_ent = (lo_ent_sum / (lo_ent_cnt as f64)) as f32;
            }
            if hi_ent_cnt > 0 {
                latest_high_alpha_ent = (hi_ent_sum / (hi_ent_cnt as f64)) as f32;
            }
        }

        // 3. Select stage optimizer schedule (applying tail cooldown scaling in Stage C!)
        let progress = (epoch.saturating_sub(1) as f32) / (cfg.epochs.max(1) as f32);
        let lr_scale = if is_distill || is_critic_warmup {
            1.0
        } else {
            cfg.cooldown.lr_scale_at(progress)
        };
        let mut opt_cfg = if is_distill {
            cfg.distill_optim
        } else if is_critic_warmup {
            cfg.critic_optim
        } else {
            let mut rl_o = cfg.rl_optim;
            rl_o.muon_lr *= lr_scale;
            rl_o.adamw_actor_lr *= lr_scale;
            rl_o.adamw_critic_lr *= lr_scale;
            rl_o.ema_decay = cfg.cooldown.ema_decay_at(progress);
            rl_o
        };
        if is_critic_warmup {
            opt_cfg.freeze_actor = true;
        }

        let passes = if is_distill {
            1
        } else {
            cfg.ppo_epochs_per_rollout.max(1)
        };

        let mut ep_pol_loss = 0.0f64;
        let mut ep_q_loss = 0.0f64;
        let mut ep_pv_loss = 0.0f64;
        let mut ep_tbl_loss = 0.0f64;
        let mut ep_aux_loss = 0.0f64;
        let mut ep_ent = 0.0f64;
        let mut ep_clip = 0.0f64;
        let mut ep_top1 = 0.0f64;
        let mut ep_gnorm = 0.0f64;
        let mut mb_executed = 0usize;
        let mut step_executed = 0usize;

        let mut perm_indices: Vec<usize> = (0..epoch_kyokus.len()).collect();
        for _pass in 0..passes {
            perm_indices.shuffle(&mut rng);
            // Sort within each macro-step window (`mb_size * accum_k`) by `frames.len()` so
            // microbatches pack tight `T_pad` sequences while preserving stochastic mini-batch diversity!
            for macro_window in perm_indices.chunks_mut(mb_size * accum_k) {
                macro_window.sort_by_key(|&i| epoch_kyokus[i].frames.len());
            }

            let all_mbs: Vec<&[usize]> = perm_indices.chunks(mb_size).collect();
            for step_group in all_mbs.chunks(accum_k) {
                trainer.v2_zero_grad();
                let micro_scale = 1.0f32 / (step_group.len() as f32);
                for mb_idxs in step_group {
                    let items: Vec<(&V2KyokuRecord, Option<&PreparedKyokuTargets>)> = mb_idxs
                        .iter()
                        .map(|&i| (&epoch_kyokus[i], prepared_targets[i].as_ref()))
                        .collect();
                    let train_mb = pack_v2_seq_train_microbatch(&items, is_distill);
                    let m = trainer.v2_accum_seq_microbatch(
                        &train_mb,
                        cfg.clip_eps,
                        cfg.q_loss_coef,
                        cfg.aux_loss_coef,
                        micro_scale,
                        opt_cfg.freeze_actor,
                    );
                    ep_pol_loss += m.policy_loss as f64;
                    ep_q_loss += m.q_oracle_loss as f64;
                    ep_pv_loss += m.pub_value_loss as f64;
                    ep_tbl_loss += m.table_value_loss as f64;
                    ep_aux_loss += m.aux_loss as f64;
                    ep_ent += m.policy_entropy as f64;
                    ep_clip += m.clip_fraction as f64;
                    ep_top1 += m.top1_acc as f64;
                    mb_executed += 1;
                }
                let gn = trainer.v2_step_muon_adamw(&opt_cfg);
                ep_gnorm += gn as f64;
                step_executed += 1;
                total_optim_steps += 1;
            }
        }

        // Sync updated live weights back to `rollout_eng` and release rollout sequence heap immediately
        let updated_live_w = trainer.export_weights();
        rollout_eng.import_weights(&updated_live_w)?;
        drop(prepared_targets);
        epoch_kyokus.clear();
        drop(epoch_kyokus);
        trim_process_heap();

        let grad_secs = grad_t0.elapsed().as_secs_f64();
        let inv_mb = 1.0 / (mb_executed.max(1) as f64);
        let inv_st = 1.0 / (step_executed.max(1) as f64);
        let cur_metrics = V2TrainMetrics {
            policy_loss: (ep_pol_loss * inv_mb) as f32,
            q_oracle_loss: (ep_q_loss * inv_mb) as f32,
            pub_value_loss: (ep_pv_loss * inv_mb) as f32,
            table_value_loss: (ep_tbl_loss * inv_mb) as f32,
            aux_loss: (ep_aux_loss * inv_mb) as f32,
            policy_entropy: (ep_ent * inv_mb) as f32,
            clip_fraction: (ep_clip * inv_mb) as f32,
            top1_acc: (ep_top1 * inv_mb) as f32,
            grad_norm: (ep_gnorm * inv_st) as f32,
        };
        if initial_metrics.is_none() {
            initial_metrics = Some(cur_metrics);
        }
        final_metrics = cur_metrics;

        // 4. Push historical EMA snapshot into `OpponentLeague` on schedule during Stage C
        if !is_distill
            && !is_critic_warmup
            && cfg.league_snapshot_interval > 0
            && (epoch - cfg.distill_epochs - cfg.warmup_critic_epochs)
                .is_multiple_of(cfg.league_snapshot_interval)
        {
            let ema_stripped = trainer.export_ema_weights().strip_oracle_critic();
            let snap_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_stripped,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            league.add_snapshot(format!("v2_ema_ep{epoch:04}"), snap_eng);
        }

        // 5. Tail checkpoint export for Greedy Model Soup
        if epoch >= tail_start_epoch
            && let Some(ref sdir) = cfg.save_dir
        {
            if !entered_tail_logged {
                entered_tail_logged = true;
                let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
                let _ = telemetry.log(
                    TelemetryRecord::Event {
                        step: total_optim_steps,
                        epoch: Some(epoch),
                        elapsed_sec: elapsed_now,
                        event_type: "tail_cooldown_start".to_string(),
                        label: format!("Entered EMA(0.9999) Soup Tail at epoch {epoch}"),
                        value: None,
                    },
                    1,
                );
            }
            let tail_p = sdir.join(format!("tail_epoch_{epoch:04}.safetensors"));
            let ema_w = trainer.export_ema_weights();
            save_safetensors_atomic(&ema_w, &tail_p, SafetensorsDtype::F32, false)?;
            if !tail_checkpoints_saved.contains(&tail_p) {
                tail_checkpoints_saved.push(tail_p);
            }
        }

        let ep_secs = ep_t0.elapsed().as_secs_f64().max(1e-6);
        let elapsed_total = elapsed_offset + wall_start.elapsed().as_secs_f64();
        let rem_epochs = cfg.epochs.saturating_sub(epoch);
        let eta_sec = (rem_epochs > 0).then_some(ep_secs * (rem_epochs as f64));
        let stage_tag = if is_distill {
            "DISTILL"
        } else if is_critic_warmup {
            "CRITIC_WARMUP"
        } else {
            "SOFT_VRPO"
        };

        eprintln!(
            "[v2-vrpo] ep {epoch}/{} ({stage_tag}) | sp={sp_secs:.2}s grad={grad_secs:.2}s | pol={:.4} q_ora={:.4} pub_v={:.4} tbl_v={:.4} aux={:.4} | ent={:.3} (lo_a={:.3} hi_a={:.3}) clip={:.2}% top1={:.1}% gnorm={:.3} | elo={:.0}",
            cfg.epochs,
            cur_metrics.policy_loss,
            cur_metrics.q_oracle_loss,
            cur_metrics.pub_value_loss,
            cur_metrics.table_value_loss,
            cur_metrics.aux_loss,
            cur_metrics.policy_entropy,
            latest_low_alpha_ent,
            latest_high_alpha_ent,
            cur_metrics.clip_fraction * 100.0,
            cur_metrics.top1_acc * 100.0,
            cur_metrics.grad_norm,
            league.learner_elo(),
        );

        let effective_lr = if is_critic_warmup {
            opt_cfg.adamw_critic_lr
        } else {
            opt_cfg.muon_lr.max(opt_cfg.adamw_actor_lr)
        };
        telemetry.log(
            TelemetryRecord::Train {
                step: total_optim_steps,
                epoch: Some(epoch),
                total_target: Some(cfg.epochs),
                elapsed_sec: elapsed_total,
                eta_sec,
                lr: effective_lr,
                throughput: (cfg.games_per_epoch as f64) / ep_secs,
                total_games: Some(total_games),
                policy_loss: cur_metrics.policy_loss,
                value_loss: cur_metrics.pub_value_loss,
                oracle_value_loss: Some(cur_metrics.q_oracle_loss),
                table_value_loss: Some(cur_metrics.table_value_loss),
                hl_gauss_loss: None,
                aux_or_adv_loss: Some(cur_metrics.aux_loss),
                kl_div: Some(0.0),
                policy_entropy: Some(cur_metrics.policy_entropy),
                clip_fraction: Some(cur_metrics.clip_fraction),
                grad_norm: cur_metrics.grad_norm,
                top1_acc: Some(cur_metrics.top1_acc),
                val_policy_loss: None,
                learner_elo: Some(league.learner_elo()),
                in_warmup: is_distill || is_critic_warmup,
            },
            1,
        )?;

        // 6. Periodic 4-seat symmetric cross-gen / same-gen duplicate AIVAT evaluation
        if cfg.eval_interval > 0 && epoch.is_multiple_of(cfg.eval_interval) {
            let ema_eval_w = trainer.export_ema_weights().strip_oracle_critic();
            let ema_eval_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_eval_w,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            let cand_cli = BatchClient::direct(ema_eval_eng);
            for (r_idx, (r_name, ruleset)) in cfg.eval_rulesets.iter().enumerate() {
                let dup_cfg = DuplicateConfig {
                    num_wall_sets: cfg.eval_wall_sets.max(1),
                    ruleset: *ruleset,
                    base_seed: cfg
                        .seed
                        .wrapping_add((epoch as u64) * 100_003 + (r_idx as u64) * 7_919),
                    gating: InferenceGatingConfig::default(),
                    ..DuplicateConfig::default()
                };
                let rep = evaluate_duplicate_4seat_distributed(
                    &cand_cli,
                    &eval_anchor_client,
                    &dup_cfg,
                    coordinator.as_ref(),
                );
                eprintln!(
                    "[v2-vrpo-eval] ep {epoch} ({r_name}, {} games) | AIVAT_u={:+.4} (±{:.4}) raw_u={:+.4} | 7dan_AIVAT={:+.1}pt rank={:.3}",
                    rep.total_games,
                    rep.aivat_utility,
                    1.96 * rep.paired_se_aivat_utility,
                    rep.mean_utility,
                    rep.aivat_tenhou_7dan_pt_ev,
                    rep.mean_rank,
                );
                let elapsed_eval = elapsed_offset + wall_start.elapsed().as_secs_f64();
                telemetry.log(
                    TelemetryRecord::from_duplicate_report(
                        total_optim_steps,
                        epoch,
                        elapsed_eval,
                        r_name.clone(),
                        &rep,
                    ),
                    1,
                )?;
            }
        }

        // 7. Atomic checkpoint save (`latest_ema.safetensors`, `latest_deploy_bf16.safetensors`, + full `resume/`)
        if let Some(ref sdir) = cfg.save_dir
            && ((cfg.checkpoint_interval > 0 && epoch.is_multiple_of(cfg.checkpoint_interval))
                || epoch == cfg.epochs)
        {
            let ema_w = trainer.export_ema_weights();
            save_safetensors_atomic(
                &ema_w,
                &sdir.join("latest_ema.safetensors"),
                SafetensorsDtype::F32,
                false,
            )?;
            save_safetensors_atomic(
                &ema_w,
                &sdir.join("latest_deploy_bf16.safetensors"),
                SafetensorsDtype::BF16,
                true,
            )?;
            let elapsed_ckpt = elapsed_offset + wall_start.elapsed().as_secs_f64();
            save_rl_checkpoint(
                sdir,
                "v2-ftt-soft-vrpo",
                &trainer,
                Some(&ema_w),
                &eval_anchor_eng,
                Some(&eval_anchor_eng),
                &league,
                epoch,
                total_games,
                total_optim_steps,
                0,
                0,
                warmup_unfreeze_logged,
                entered_tail_logged,
                elapsed_ckpt,
                &tail_checkpoints_saved,
                to_legacy_rl_metrics(initial_metrics.unwrap_or(cur_metrics)),
                to_legacy_rl_metrics(final_metrics),
            )?;
        }
    }

    if let Some(ref coord) = coordinator {
        coord.set_idle();
    }

    let final_ema = trainer.export_ema_weights();
    save_safetensors_atomic(
        &final_ema,
        &cfg.output_path,
        cfg.output_dtype,
        cfg.strip_oracle_critic_on_output,
    )?;
    telemetry.flush_html()?;

    Ok(V2VrpoReport {
        epochs_completed: cfg.epochs,
        distill_epochs_run,
        critic_warmup_epochs_run,
        vrpo_rl_epochs_run,
        total_games,
        total_kyokus,
        total_optim_steps,
        initial_metrics: initial_metrics.unwrap_or(final_metrics),
        final_metrics,
        low_alpha_entropy: latest_low_alpha_ent,
        high_alpha_entropy: latest_high_alpha_ent,
        tail_checkpoints_saved,
        output_path: cfg.output_path.clone(),
    })
}
