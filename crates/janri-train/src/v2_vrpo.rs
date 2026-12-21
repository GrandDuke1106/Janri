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
use crate::shard::{collect_mjson_candidates, save_safetensors_atomic};
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use crate::trim_process_heap;
use anyhow::{Context, Result, bail};
use janri_arena::{
    BatchClient, DuplicateConfig, OpponentLeague, RulesetMixConfig, SeatAssignmentConfig,
    V2CompactSeatKyoku, V2FrameRecord, V2KyokuRecord, V2SelfPlayConfig, WorkerCoordinator,
    WorkerCoordinatorConfig, classify_v2_kyoku_ending, compute_terminal_v_dp,
    evaluate_duplicate_4seat_distributed, extract_v2_aux_targets,
    generate_v1_teacher_distill_episodes, run_v2_self_play_compact_kyokus_distributed,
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
    suit_permutations_for_players,
};
use janri_shanten::{HandCounts, MjaiTile, Tile34};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::{HashMap, VecDeque};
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
    compute_soft_vrpo_kyoku_targets_qboost(
        rank_weights,
        alpha,
        is_forced,
        v_base,
        q_exec,
        exec_log_probs,
        entropies,
        terminal_v_dp,
        post_kyoku_table_v_dp,
        kyoku_bootstrap_mix,
        gamma,
        gae_lambda,
        0.0,
        None,
    )
}

/// Compute step-$t$ **`Q-boosting` `Soft-VRPO`** (`arXiv:2611.35759` FTT + `NeurIPS 2026` VRPO)
/// multi-step 4-rank return targets $G_{4,t}^{\text{VRPO},\lambda}$ (with optional off-policy
/// Retrace($\lambda$) truncation $\rho_{t+1} = \min(1, \pi_{\text{now}}(a_{t+1}) / \pi_{\text{beh}}(a_{t+1}))$
/// when `beh_log_probs` is supplied) and convex `Q-boosted` closed-loop QRE scalar advantages:
/// $$\hat{A}_{4,t}^{\text{Q-boost}} = \beta_q \bigl(Q_{\text{oracle}}(s_t, a_t) - V_{\text{base}}(s_t)\bigr) + (1 - \beta_q)\bigl(G_{4,t}^{\text{VRPO},\lambda} - V_{\text{base}}(s_t)\bigr)$$
/// $$\tilde{A}(s_t, a_t; \alpha) = \frac{\langle w, \hat{A}_{4,t}^{\text{Q-boost}}\rangle}{\text{rms}(w)} - \alpha\bigl(\max(\ln \pi_{\text{old}}(a_t \mid I_t), -12.0) + \mathcal{H}_t\bigr)$$
#[allow(clippy::too_many_arguments)]
pub fn compute_soft_vrpo_kyoku_targets_qboost(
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
    q_boost_mix: f32,
    beh_log_probs: Option<&[f32]>,
) -> (Vec<[f32; 4]>, Vec<f32>) {
    let n = is_forced.len();
    assert_eq!(n, v_base.len());
    assert_eq!(n, q_exec.len());
    assert_eq!(n, exec_log_probs.len());
    assert_eq!(n, entropies.len());
    if let Some(blp) = beh_log_probs {
        assert_eq!(n, blp.len());
    }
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
            let rho_next = match beh_log_probs {
                Some(blp) => (exec_log_probs[t + 1] - blp[t + 1]).clamp(-20.0, 0.0).exp(),
                None => 1.0f32,
            };
            (gamma, gae_lambda * rho_next)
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
    let qb = q_boost_mix.clamp(0.0, 1.0);
    let mut soft_advantages = vec![0.0f32; n];

    for t in 0..n {
        if is_forced[t] {
            soft_advantages[t] = 0.0;
            continue;
        }
        let g = target_g4[t];
        let q = q_exec[t];
        let vb = v_base[t];
        let mut adv4 = [0.0f32; 4];
        for r in 0..4 {
            adv4[r] = qb * (q[r] - vb[r]) + (1.0 - qb) * (g[r] - vb[r]);
        }
        let raw_u = w[0] * adv4[0] + w[1] * adv4[1] + w[2] * adv4[2] + w[3] * adv4[3];
        let lp_clamped = exec_log_probs[t].max(SOFT_VRPO_MIN_LOG_PROB);
        let ent = entropies[t];
        soft_advantages[t] = (raw_u / rms_w) - alpha * (lp_clamped + ent);
    }

    (target_g4, soft_advantages)
}

const fn default_q_boost_mix() -> f32 {
    0.50
}

const fn default_critic_replay_kyokus() -> usize {
    4096
}

const fn default_critic_epochs_per_rollout() -> usize {
    2
}

const fn default_raw_score_bonus_per_10k() -> f32 {
    0.25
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
    /// Convex `Q-boosting` blend weight `\beta_q \in [0, 1]` between 0-step Temporal `Q_oracle - V_base`
    /// and multi-step `G_4^{VRPO,\lambda} - V_base` (`0.50` default).
    #[serde(default = "default_q_boost_mix")]
    pub q_boost_mix: f32,
    /// Host-RAM Cross-Epoch Critic Experience Replay Buffer capacity in whole kyokus (`4096` default, `0 MB` GPU VRAM).
    #[serde(default = "default_critic_replay_kyokus")]
    pub critic_replay_kyokus: usize,
    /// Frozen-Actor Critic Replay passes executed per Stage C epoch before refreshing on-policy `Q-boosting` advantages (`2` default).
    #[serde(default = "default_critic_epochs_per_rollout")]
    pub critic_epochs_per_rollout: usize,
    /// Continuous zero-sum raw-score terminal reward shaping per `10,000` points above table mean (`0.25` default).
    #[serde(default = "default_raw_score_bonus_per_10k")]
    pub raw_score_bonus_per_10k: f32,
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
    /// Optional multi-GPU device list (e.g. `[0, 1]`) for synchronous data-parallel `no_grad`
    /// VRPO target evaluation and `v2_accum_seq_microbatch` gradient accumulation.
    #[serde(default)]
    pub cuda_devices: Vec<usize>,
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

impl V2VrpoConfig {
    /// Damped 3-player Sanma `Soft-VRPO` default configuration designed for `4P -> 3P` cross-mode
    /// transfer (`muon_lr = 4.0e-5`, `adamw_actor_lr = 2.2e-5`, `45%` PFSP historical league cohort `4`,
    /// `ema_decay = 0.9998`, `worker_sync_every = 2`, and `warmup_critic_epochs = 5`).
    pub fn sanma_damped_default() -> Self {
        let mut rl_optim = V2MuonAdamwConfig::soft_vrpo_rl();
        rl_optim.muon_lr = 4.0e-5;
        rl_optim.muon_critic_lr = 1.2e-4;
        rl_optim.adamw_actor_lr = 2.2e-5;
        rl_optim.ema_decay = 0.9998;

        let cooldown = RlCooldownSchedule {
            ema_decay: 0.9998,
            ..RlCooldownSchedule::default()
        };

        let mut seat_assignment = SeatAssignmentConfig::v2_vrpo();
        seat_assignment.self_play_seat_prob = 0.55; // 45% PFSP historical snapshots
        seat_assignment.active_cohort_size = 4;

        Self {
            warmup_critic_epochs: 5,
            rl_optim,
            cooldown,
            ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
            seat_assignment,
            max_league_snapshots: 24,
            worker_sync_every: 2,
            model_config: ModelConfig::v2_sanma_default(),
            eval_rulesets: vec![
                (
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ),
                (
                    "sanma-openskill".to_string(),
                    RulesetConfig::sanma_openskill(),
                ),
                (
                    "majsoul-sanma".to_string(),
                    RulesetConfig::mahjong_soul_sanma_hanchan(),
                ),
            ],
            output_path: PathBuf::from("models/janri_v2_sanma_ftt.safetensors"),
            ..Self::default()
        }
    }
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
            q_boost_mix: 0.50,
            critic_replay_kyokus: 4096,
            critic_epochs_per_rollout: 2,
            raw_score_bonus_per_10k: 0.25,
            distill_optim: V2MuonAdamwConfig::distill_warmup(),
            critic_optim: V2MuonAdamwConfig::critic_warmup(),
            rl_optim: V2MuonAdamwConfig::soft_vrpo_rl(),
            cooldown: RlCooldownSchedule::default(),
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            seat_assignment: SeatAssignmentConfig::v2_vrpo(),
            league_snapshot_interval: 10,
            max_league_snapshots: 10,
            examiner_weights_path: None,
            examiner_retire_epochs: Some(80),
            model_config: ModelConfig::v2_default(),
            use_cuda: false,
            cuda_device: 0,
            cuda_devices: Vec::new(),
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

/// Evaluate `P`-seat (`4`-seat × `4`-rank in 4P; `3`-seat × `3`-rank with `r=3` locked `0.0` in 3P Sanma)
/// doubly-zero-sum centered `TableValueHead` predictions across inter-kyoku scoreboard boundaries.
fn eval_centered_4seat_table_boundaries(
    engine: &InferenceEngine,
    quads: &[[[f32; TABLE_OBS_DIM]; 4]],
    rws: &[RankWeights],
    num_players: u8,
) -> Vec<[[f32; 4]; 4]> {
    if quads.is_empty() {
        return Vec::new();
    }
    if num_players == 3 {
        let mut flat_obs = Vec::with_capacity(quads.len() * 3);
        let mut flat_rws = Vec::with_capacity(quads.len() * 3);
        for (q, &rw) in quads.iter().zip(rws.iter()) {
            flat_obs.extend_from_slice(&q[..3]);
            flat_rws.extend([rw; 3]);
        }
        let raw = engine.forward_table_values(&flat_obs, &flat_rws);
        let mut out = Vec::with_capacity(quads.len());
        for chunk in raw.as_chunks::<3>().0 {
            let mut centered = [[0.0f32; 4]; 4];
            let inv3 = 1.0f32 / 3.0f32;
            // 1) Zero-sum each active seat's first 3 ranks and lock 4th rank `r=3` to `0.0`.
            for s in 0..3 {
                let row_mean = (chunk[s][0] + chunk[s][1] + chunk[s][2]) * inv3;
                centered[s][0] = chunk[s][0] - row_mean;
                centered[s][1] = chunk[s][1] - row_mean;
                centered[s][2] = chunk[s][2] - row_mean;
                centered[s][3] = 0.0;
            }
            // 2) Zero-sum each of the 3 active ranks across the 3 active seats (`0..3`).
            for r in 0..3 {
                let col_mean = (centered[0][r] + centered[1][r] + centered[2][r]) * inv3;
                for row in &mut centered[..3] {
                    row[r] -= col_mean;
                }
            }
            out.push(centered);
        }
        return out;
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

/// Unified kyoku trajectory handle stored in `epoch_kyokus` and `critic_replay_buf`:
/// - `Compact`: `264 B` action-stream handle ([`V2CompactSeatKyoku`]) materialized on the fly
///   across multi-core Rayon threads per micro-batch sub-window (`> 900x` RAM reduction).
/// - `CachedCompact`: transient intra-epoch materialized record paired with its `264 B` compact
///   handle so multi-pass Step ①/②/③ optimization reuses the 16-yaku shanten DP features with zero
///   redundant CPU work, then strips `record` in O(1) before entering `critic_replay_buf`.
/// - `Expanded`: pre-materialized [`V2KyokuRecord`] used only for Stage A teacher distillation / `.mjson` BC.
#[allow(clippy::large_enum_variant)]
enum V2ReplayableKyoku {
    Compact(V2CompactSeatKyoku),
    CachedCompact {
        compact: V2CompactSeatKyoku,
        record: Box<V2KyokuRecord>,
    },
    Expanded(Box<V2KyokuRecord>),
}

impl V2ReplayableKyoku {
    #[inline]
    fn frame_len(&self) -> usize {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => c.frame_count as usize,
            Self::Expanded(e) => e.frames.len(),
        }
    }

    #[inline]
    fn game_id(&self) -> u64 {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => c.game_id,
            Self::Expanded(e) => e.game_id,
        }
    }

    #[inline]
    fn seat(&self) -> u8 {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => c.seat,
            Self::Expanded(e) => e.seat,
        }
    }

    #[inline]
    fn kyoku_seq(&self) -> u16 {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => c.kyoku_seq,
            Self::Expanded(e) => e.kyoku_seq,
        }
    }

    #[inline]
    fn rank_weights(&self) -> RankWeights {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => c.rank_weights,
            Self::Expanded(e) => e.rank_weights,
        }
    }

    #[inline]
    fn post_kyoku_table_obs_4seat(&self) -> Option<[[f32; TABLE_OBS_DIM]; 4]> {
        match self {
            Self::Compact(c) | Self::CachedCompact { compact: c, .. } => {
                c.post_kyoku_table_obs_4seat.as_deref().copied()
            }
            Self::Expanded(e) => e.post_kyoku_table_obs_4seat,
        }
    }

    #[inline]
    fn materialize_cow(&self) -> Cow<'_, V2KyokuRecord> {
        match self {
            Self::Compact(c) => Cow::Owned(c.materialize()),
            Self::CachedCompact { record, .. } => Cow::Borrowed(record.as_ref()),
            Self::Expanded(e) => Cow::Borrowed(e.as_ref()),
        }
    }

    fn populate_transient_cache(&mut self) {
        if let Self::Compact(c) = self {
            let rec = Box::new(c.materialize());
            let compact = c.clone();
            *self = Self::CachedCompact {
                compact,
                record: rec,
            };
        }
    }

    fn clone_with_transient_cache(&self) -> Self {
        match self {
            Self::Compact(c) => Self::CachedCompact {
                compact: c.clone(),
                record: Box::new(c.materialize()),
            },
            Self::CachedCompact { compact, record } => Self::CachedCompact {
                compact: compact.clone(),
                record: record.clone(),
            },
            Self::Expanded(e) => Self::Expanded(e.clone()),
        }
    }

    #[inline]
    fn into_compact_storage(self) -> Self {
        match self {
            Self::CachedCompact { compact, .. } => Self::Compact(compact),
            other => other,
        }
    }
}

/// Bound the transient intra-epoch materialized-kyoku cache to `<= 25%` of currently available
/// physical host RAM (`/proc/meminfo` `MemAvailable`, `~450 KB/kyoku`, clamped to `[2_048, 24_576]`):
/// eliminates redundant CPU 16-yaku shanten DP replays across Step ①/②/③ while ensuring large
/// paper-scale `2,500`-Hanchan epochs (`85,500` kyokus) never exceed `~6–7 GiB` transient RAM.
fn intra_epoch_materialization_budget_kyokus() -> usize {
    if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
        for line in meminfo.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:")
                && let Some(kb_str) = rest.split_whitespace().next()
                && let Ok(avail_kb) = kb_str.parse::<u64>()
            {
                let budget_kb = avail_kb / 4;
                let max_kyokus = (budget_kb / 450) as usize;
                return max_kyokus.clamp(2_048, 24_576);
            }
        }
    }
    8_192
}

struct EvalKyokuMeta {
    alpha: f32,
    terminal_v_dp: [f32; 4],
    is_forced: Vec<bool>,
    legal_masks: Vec<V2LegalMask>,
    worker_old_lps: Vec<f32>,
}

/// Sparse per-kyoku VRPO target bundle (`~2.8 KB/kyoku` instead of `150.5 KB/kyoku`):
/// stores `old_probs` strictly for legal actions (`fr.legal_mask.iter()`) since illegal entries are exact `0.0`.
struct PreparedKyokuTargets {
    legal_old_probs: Vec<f32>,
    old_log_probs: Vec<f32>,
    target_g4: Vec<[f32; 4]>,
    soft_advantages: Vec<f32>,
}

/// Pack a slice of `(kyoku, Option<&PreparedKyokuTargets>)` into a [`V2SeqTrainMicroBatch`].
/// When `is_distill_mode == true`, populates `target_policy_probs` from `frame.teacher_policy_probs`;
/// otherwise scatters sparse `legal_old_probs` and populates `old_log_probs`, `target_g4`, and `soft_advantages` for `Soft-VRPO`.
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
        let mut legal_prob_cursor = 0usize;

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
                let dst_probs = &mut old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                for a in fr.legal_mask.iter() {
                    dst_probs[a.index()] = prep.legal_old_probs[legal_prob_cursor];
                    legal_prob_cursor += 1;
                }
                old_log_probs[idx] = prep.old_log_probs[ti];
                soft_advantages[idx] = prep.soft_advantages[ti];
            }
        }
        if !is_distill_mode && let Some(prep) = prep_opt {
            debug_assert_eq!(legal_prob_cursor, prep.legal_old_probs.len());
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

/// Evaluate `no_grad` whole-kyoku sequences + `P`-seat doubly-zero-sum `TableValueHead` boundaries
/// across `kyokus` in bounded streaming micro-batch windows (`16 * num_gpus`), computing multi-step
/// VRPO / Retrace(`\lambda`) return targets `target_g4` and convex `Q-boosted` closed-loop QRE
/// scalar advantages `soft_advantages` without ever pre-expanding all kyokus in host RAM.
#[allow(clippy::too_many_arguments)]
fn evaluate_vrpo_targets_for_kyokus(
    kyokus: &[&V2ReplayableKyoku],
    rollout_eng: &InferenceEngine,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    num_players: u8,
    mb_size: usize,
    bootstrap_mix: f32,
    gamma: f32,
    gae_lambda: f32,
    q_boost_mix: f32,
    use_off_policy_retrace: bool,
    alpha_split: f32,
) -> (Vec<Option<PreparedKyokuTargets>>, Option<f32>, Option<f32>) {
    let n_seq = kyokus.len();
    let mut prepared_targets: Vec<Option<PreparedKyokuTargets>> =
        (0..n_seq).map(|_| None).collect();
    if n_seq == 0 {
        return (prepared_targets, None, None);
    }

    let mut boundary_map: HashMap<(u64, u16, u32, u32), usize> = HashMap::new();
    let mut boundary_quads: Vec<[[f32; TABLE_OBS_DIM]; 4]> = Vec::new();
    let mut boundary_rws: Vec<RankWeights> = Vec::new();

    for ky in kyokus {
        if let Some(quad) = ky.post_kyoku_table_obs_4seat() {
            let key = (
                ky.game_id(),
                ky.kyoku_seq(),
                quad[0][0].to_bits(),
                quad[0][1].to_bits(),
            );
            if let std::collections::hash_map::Entry::Vacant(e) = boundary_map.entry(key) {
                let b_idx = boundary_quads.len();
                e.insert(b_idx);
                boundary_quads.push(quad);
                boundary_rws.push(ky.rank_weights());
            }
        }
    }
    let centered_boundaries = eval_centered_4seat_table_boundaries(
        rollout_eng,
        &boundary_quads,
        &boundary_rws,
        num_players,
    );

    let mut eval_order: Vec<usize> = (0..n_seq).collect();
    eval_order.sort_by_key(|&i| kyokus[i].frame_len());

    let mut lo_ent_sum = 0.0f64;
    let mut lo_ent_cnt = 0usize;
    let mut hi_ent_sum = 0.0f64;
    let mut hi_ent_cnt = 0usize;

    for rep in replicas {
        rep.v2_sync_weights_from(trainer);
    }

    let num_gpus = all_train_engines.len().max(1);
    let window_mbs = 16 * num_gpus;
    let eval_chunks: Vec<&[usize]> = eval_order.chunks(mb_size).collect();

    for sub_chunks in eval_chunks.chunks(window_mbs) {
        let packed_sub: Vec<(V2SeqEvalMicroBatch, Vec<EvalKyokuMeta>)> = sub_chunks
            .par_iter()
            .map(|chunk_idxs| {
                let ky_cows: Vec<Cow<'_, V2KyokuRecord>> = chunk_idxs
                    .iter()
                    .map(|&i| kyokus[i].materialize_cow())
                    .collect();
                let ky_refs: Vec<&V2KyokuRecord> = ky_cows.iter().map(|c| c.as_ref()).collect();
                let eval_mb = pack_v2_seq_eval_microbatch(&ky_refs);
                let metas: Vec<EvalKyokuMeta> = ky_refs
                    .iter()
                    .map(|ky| EvalKyokuMeta {
                        alpha: ky.alpha,
                        terminal_v_dp: ky.terminal_v_dp,
                        is_forced: ky.frames.iter().map(|f| f.is_forced).collect(),
                        legal_masks: ky.frames.iter().map(|f| f.legal_mask).collect(),
                        worker_old_lps: if use_off_policy_retrace {
                            ky.frames.iter().map(|f| f.worker_old_log_prob).collect()
                        } else {
                            Vec::new()
                        },
                    })
                    .collect();
                (eval_mb, metas)
            })
            .collect();

        let eval_outputs: Vec<_> = if num_gpus == 1 || packed_sub.len() <= 1 {
            packed_sub
                .iter()
                .map(|(mb, _)| trainer.v2_eval_sequences_no_grad(mb))
                .collect()
        } else {
            let per_gpu_outs: Vec<Vec<(usize, _)>> = std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_gpus);
                for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                    let mbs_ref = &packed_sub;
                    handles.push(s.spawn(move || {
                        let mut local = Vec::new();
                        for (mb_i, (mb, _)) in mbs_ref.iter().enumerate() {
                            if mb_i % num_gpus == g_idx {
                                local.push((mb_i, eng.v2_eval_sequences_no_grad(mb)));
                            }
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut ordered: Vec<Option<_>> = (0..packed_sub.len()).map(|_| None).collect();
            for gpu_list in per_gpu_outs {
                for (mb_i, out) in gpu_list {
                    ordered[mb_i] = Some(out);
                }
            }
            ordered.into_iter().map(|x| x.unwrap()).collect()
        };

        for ((chunk_idxs, (eval_mb, metas)), eval_out) in sub_chunks
            .iter()
            .zip(packed_sub.iter())
            .zip(eval_outputs.iter())
        {
            let t_max = eval_mb.max_seq_len;

            for (bi, (&orig_idx, meta)) in chunk_idxs.iter().zip(metas.iter()).enumerate() {
                let ky_handle = kyokus[orig_idx];
                let slen = meta.is_forced.len();
                let mut legal_old_probs = Vec::with_capacity(slen * 10);
                let mut old_log_probs = Vec::with_capacity(slen);
                let mut entropies = Vec::with_capacity(slen);
                let mut v_base = Vec::with_capacity(slen);
                let mut q_exec = Vec::with_capacity(slen);

                for (ti, &mask) in meta.legal_masks.iter().enumerate() {
                    let flat_i = bi * t_max + ti;
                    let pi_slice =
                        &eval_out.old_probs[flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS];
                    for a in mask.iter() {
                        legal_old_probs.push(pi_slice[a.index()]);
                    }
                    old_log_probs.push(eval_out.exec_log_probs[flat_i]);
                    let ent = eval_out.entropies[flat_i];
                    entropies.push(ent);
                    if !meta.is_forced[ti] {
                        if meta.alpha < alpha_split {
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

                let post_tv = ky_handle.post_kyoku_table_obs_4seat().and_then(|quad| {
                    let key = (
                        ky_handle.game_id(),
                        ky_handle.kyoku_seq(),
                        quad[0][0].to_bits(),
                        quad[0][1].to_bits(),
                    );
                    boundary_map
                        .get(&key)
                        .map(|&b_idx| centered_boundaries[b_idx][(ky_handle.seat() as usize) & 3])
                });

                let (target_g4, soft_advantages) = compute_soft_vrpo_kyoku_targets_qboost(
                    ky_handle.rank_weights(),
                    meta.alpha,
                    &meta.is_forced,
                    &v_base,
                    &q_exec,
                    &old_log_probs,
                    &entropies,
                    meta.terminal_v_dp,
                    post_tv,
                    bootstrap_mix,
                    gamma,
                    gae_lambda,
                    q_boost_mix,
                    use_off_policy_retrace.then_some(meta.worker_old_lps.as_slice()),
                );

                prepared_targets[orig_idx] = Some(PreparedKyokuTargets {
                    legal_old_probs,
                    old_log_probs,
                    target_g4,
                    soft_advantages,
                });
            }
        }
    }

    let lo_ent = (lo_ent_cnt > 0).then(|| (lo_ent_sum / (lo_ent_cnt as f64)) as f32);
    let hi_ent = (hi_ent_cnt > 0).then(|| (hi_ent_sum / (hi_ent_cnt as f64)) as f32);
    (prepared_targets, lo_ent, hi_ent)
}

/// Execute `passes` large-batch (`mb_size * accum_k`) sequence optimization passes over `kyokus`,
/// streaming on-the-fly Rayon kyoku materialization in bounded `16 * num_gpus` micro-batch windows.
#[allow(clippy::too_many_arguments)]
fn run_v2_optimization_passes(
    kyokus: &[&V2ReplayableKyoku],
    prepared_targets: &[Option<PreparedKyokuTargets>],
    is_distill: bool,
    passes: usize,
    mb_size: usize,
    accum_k: usize,
    opt_cfg: &V2MuonAdamwConfig,
    cfg: &V2VrpoConfig,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    rng: &mut ChaCha8Rng,
) -> (V2TrainMetrics, usize) {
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

    let num_gpus = all_train_engines.len().max(1);
    let window_mbs = 16 * num_gpus;
    let mut perm_indices: Vec<usize> = (0..kyokus.len()).collect();
    for _pass in 0..passes {
        perm_indices.shuffle(rng);
        for macro_window in perm_indices.chunks_mut(mb_size * accum_k) {
            macro_window.sort_by_key(|&i| kyokus[i].frame_len());
        }

        let all_mbs: Vec<&[usize]> = perm_indices.chunks(mb_size).collect();
        for step_group in all_mbs.chunks(accum_k) {
            let total_step_mbs = step_group.len();
            if total_step_mbs == 0 {
                continue;
            }
            let micro_scale = 1.0f32 / (total_step_mbs as f32);
            let use_multi_gpu = num_gpus > 1 && total_step_mbs > 1;

            trainer.v2_zero_grad();
            if use_multi_gpu {
                for (r_idx, rep) in replicas.iter().enumerate() {
                    if r_idx + 1 < total_step_mbs {
                        rep.v2_sync_weights_from(trainer);
                        rep.v2_zero_grad();
                    }
                }
            }

            for (sub_idx, sub_group) in step_group.chunks(window_mbs).enumerate() {
                let global_mb_base = sub_idx * window_mbs;
                let packed_train_mbs: Vec<V2SeqTrainMicroBatch> = sub_group
                    .par_iter()
                    .map(|mb_idxs| {
                        let ky_cows: Vec<Cow<'_, V2KyokuRecord>> = mb_idxs
                            .iter()
                            .map(|&i| kyokus[i].materialize_cow())
                            .collect();
                        let items: Vec<(&V2KyokuRecord, Option<&PreparedKyokuTargets>)> = ky_cows
                            .iter()
                            .zip(mb_idxs.iter())
                            .map(|(c, &i)| (c.as_ref(), prepared_targets[i].as_ref()))
                            .collect();
                        pack_v2_seq_train_microbatch(&items, is_distill)
                    })
                    .collect();

                let sub_metrics: Vec<V2TrainMetrics> = if !use_multi_gpu {
                    packed_train_mbs
                        .iter()
                        .map(|train_mb| {
                            trainer.v2_accum_seq_microbatch(
                                train_mb,
                                cfg.clip_eps,
                                cfg.q_loss_coef,
                                cfg.aux_loss_coef,
                                micro_scale,
                                opt_cfg.freeze_actor,
                            )
                        })
                        .collect()
                } else {
                    let clip_eps = cfg.clip_eps;
                    let q_coef = cfg.q_loss_coef;
                    let a_coef = cfg.aux_loss_coef;
                    let freeze = opt_cfg.freeze_actor;
                    let per_gpu_m: Vec<Vec<V2TrainMetrics>> = std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(num_gpus);
                        for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                            let mbs_ref = &packed_train_mbs;
                            handles.push(s.spawn(move || {
                                let mut local = Vec::new();
                                for (local_i, train_mb) in mbs_ref.iter().enumerate() {
                                    let mb_i = global_mb_base + local_i;
                                    let owner = if (mb_i / num_gpus).is_multiple_of(2) {
                                        mb_i % num_gpus
                                    } else {
                                        num_gpus - 1 - (mb_i % num_gpus)
                                    };
                                    if owner == g_idx {
                                        local.push(eng.v2_accum_seq_microbatch(
                                            train_mb,
                                            clip_eps,
                                            q_coef,
                                            a_coef,
                                            micro_scale,
                                            freeze,
                                        ));
                                    }
                                }
                                local
                            }));
                        }
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    per_gpu_m.into_iter().flatten().collect()
                };

                for m in sub_metrics {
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
            }

            if use_multi_gpu {
                for (r_idx, rep) in replicas.iter().enumerate() {
                    if r_idx + 1 < total_step_mbs {
                        trainer.v2_add_grads_from(rep);
                    }
                }
            }
            let gn = trainer.v2_step_muon_adamw(opt_cfg);
            ep_gnorm += gn as f64;
            step_executed += 1;
        }
    }

    let inv_mb = 1.0 / (mb_executed.max(1) as f64);
    let inv_st = 1.0 / (step_executed.max(1) as f64);
    let metrics = V2TrainMetrics {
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
    (metrics, step_executed)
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

/// Replay a verified omniscient `MjaiEvent` game stream into active-seat (`0..P`) `V2KyokuRecord` BC sequences.
fn replay_mjai_events_into_v2_kyokus(
    events: &[MjaiEvent],
    rules: RulesetConfig,
    game_id: u64,
) -> Option<Vec<V2KyokuRecord>> {
    let is_sanma = rules.is_sanma();
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let mut kyokus_by_seat: [Vec<V2KyokuRecord>; 4] = Default::default();
    let mut cur_ks: Option<KyokuState> = None;
    let mut cur_frames: [Vec<V2FrameRecord>; 4] = Default::default();
    let mut cur_start_tbl: [[f32; TABLE_OBS_DIM]; 4] = [[0.0; TABLE_OBS_DIM]; 4];
    let mut latest_scores = [rules.start_score; 4];
    if is_sanma {
        latest_scores[3] = 0;
    }
    let mut latest_kyotaku = 0u8;
    let mut kyoku_seq = 0u16;
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];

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
                let mut sc = scores.unwrap_or(latest_scores);
                if is_sanma {
                    sc[3] = 0;
                }
                latest_scores = sc;
                latest_kyotaku = *kyotaku;
                let (dora_t, dora_aka) = parse_known_mjai(dora_marker)?;
                let mut players: [PlayerState; 4] = Default::default();
                for s in 0..p_cnt {
                    let mut hc = HandCounts::new();
                    for tile_str in &tehais[s] {
                        let (t, is_aka) = parse_known_mjai(tile_str)?;
                        hc.add(t, is_aka);
                    }
                    players[s].hand = hc;
                }
                if let Some(mut prev_ks) = cur_ks.take() {
                    prev_ks.record_completed_into_history(&mut table_history);
                }
                let mut ks = KyokuState::new_from_stream(
                    rules, rw_wind, k_idx, *honba, *kyotaku, *oya, sc, dora_t, players,
                );
                ks.record_dora_indicator_aka(dora_t, dora_aka);
                ks.table_history = table_history;
                ks.live_remaining = if is_sanma { 55 } else { 70 };
                cur_start_tbl = std::array::from_fn(|s| {
                    if s < p_cnt {
                        encode_table_obs(&rules, rw_wind, k_idx, *honba, *kyotaku, sc, s as u8)
                    } else {
                        [0.0; TABLE_OBS_DIM]
                    }
                });
                cur_frames = Default::default();
                cur_ks = Some(ks);
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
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
                    ks.is_rinshan_turn = false;
                }
            }
            MjaiEvent::Reach { actor } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    ks.players[(*actor as usize) & 3].reach_declared = true;
                    ks.phase = DecisionPhase::ReachDiscard { actor: *actor };
                }
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (t, is_aka) = parse_known_mjai(pai)?;
                    let is_r = matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                        || (ks.players[(*actor as usize) & 3].reach_declared
                            && !ks.players[(*actor as usize) & 3].is_riichi);
                    ks.kuikae_forbidden = 0;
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
            MjaiEvent::Chi { actor, .. } | MjaiEvent::Pon { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.apply_live_mjai_event(&events[idx]).ok()?;
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    record_mjai_meld_discard_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.apply_live_mjai_event(&events[idx]).ok()?;
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    for seat in 0..p_u8 {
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
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (kt, _) = parse_known_mjai(&consumed[0])?;
                    let mut has_aka = false;
                    for c_str in consumed {
                        let (_, ca) = parse_known_mjai(c_str)?;
                        has_aka |= ca;
                    }
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((true, has_aka)));
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (kt, k_aka) = parse_known_mjai(pai)?;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((false, k_aka)));
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::Kita { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    ks.execute_kita_without_auto_resolve(*actor);
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        rules.rank_weights,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::ReachAccepted {
                actor,
                scores,
                deltas,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let a = (*actor as usize) & 3;
                    ks.pending_reach_actor = None;
                    ks.players[a].is_riichi = true;
                    ks.players[a].is_ippatsu = true;
                    ks.kyotaku = ks.kyotaku.saturating_add(1);
                    if let Some(sc) = scores {
                        ks.scores = *sc;
                    } else if let Some(d) = deltas {
                        for s in 0..p_cnt {
                            ks.scores[s] += d[s];
                        }
                    } else {
                        ks.scores[a] -= 1000;
                    }
                    if is_sanma {
                        ks.scores[3] = 0;
                    }
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                if let Some(ref mut ks) = cur_ks
                    && let Some((dt, is_aka)) = parse_known_mjai(dora_marker)
                {
                    ks.push_revealed_dora(dt, is_aka);
                    ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
                }
            }
            MjaiEvent::Hora { deltas, scores, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    let _ = ks.apply_live_mjai_event(&events[idx]);
                }
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..p_cnt {
                        latest_scores[s] += d[s];
                    }
                }
                if is_sanma {
                    latest_scores[3] = 0;
                }
                latest_kyotaku = 0;
            }
            MjaiEvent::Ryukyoku { deltas, scores, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    let _ = ks.apply_live_mjai_event(&events[idx]);
                }
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..p_cnt {
                        latest_scores[s] += d[s];
                    }
                }
                if is_sanma {
                    latest_scores[3] = 0;
                }
            }
            MjaiEvent::EndKyoku => {
                if let Some(mut finished_ks) = cur_ks.take() {
                    finished_ks.record_completed_into_history(&mut table_history);
                }
                for s in 0..p_cnt {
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
    for s in 0..p_cnt {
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
        MjaiEvent::Kita { actor: a, .. } if *a == actor => Some((V2Action::KITA, 0)),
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

    let p_u8 = ks.rules.active_players() as u8;
    for seat in 0..p_u8 {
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
    let p_u8 = ks.rules.active_players() as u8;
    for seat in 0..p_u8 {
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

    let is_sanma = cfg.model_config.is_sanma()
        || cfg.ruleset_mix.is_sanma
        || loaded_resume
            .as_ref()
            .is_some_and(|c| c.master_weights.config.is_sanma());
    let num_players: u8 = if is_sanma { 3 } else { 4 };
    let mut effective_ruleset_mix = cfg.ruleset_mix;
    effective_ruleset_mix.is_sanma = is_sanma;

    let init_weights = if let Some(ref ckpt) = loaded_resume {
        if ckpt.master_weights.config.generation != ModelGeneration::V2 {
            bail!("resume checkpoint is not ModelGeneration::V2");
        }
        if ckpt.master_weights.config.is_sanma() != is_sanma {
            bail!(
                "resume checkpoint num_players ({}) mismatches requested train-v2-vrpo mode (is_sanma={is_sanma})",
                ckpt.master_weights.config.num_players
            );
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
        w.ensure_oracle_critic(cfg.seed);
        if is_sanma {
            w.adapt_4p_to_3p_sanma()?;
        } else if w.config.is_sanma() {
            bail!(
                "--init-weights '{}' is a 3-player Sanma checkpoint; pass --sanma to train 3P Sanma",
                init_p.display()
            );
        }
        w
    } else {
        let mut mc = cfg.model_config.clone();
        mc.generation = ModelGeneration::V2;
        mc.is_ftt_v2 = true;
        mc.has_oracle_critic = true;
        mc.num_players = num_players;
        JanriWeights::init(mc, cfg.seed)
    };

    let gpu_ids: Vec<usize> = if !cfg.use_cuda {
        vec![0]
    } else if cfg.cuda_devices.is_empty() {
        vec![cfg.cuda_device]
    } else {
        let mut v = Vec::new();
        for &d in &cfg.cuda_devices {
            if !v.contains(&d) {
                v.push(d);
            }
        }
        if v.is_empty() {
            vec![cfg.cuda_device]
        } else {
            v
        }
    };
    let primary_gpu = gpu_ids[0];

    let trainer = TrainEngine::new_on_device(
        &init_weights,
        OptimGroupConfig::online_rl(),
        cfg.use_cuda,
        primary_gpu,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref ckpt) = loaded_resume {
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
    }
    let mut replicas: Vec<TrainEngine> = Vec::new();
    for &dev_id in &gpu_ids[1..] {
        let rep = TrainEngine::new_on_device(
            &init_weights,
            OptimGroupConfig::online_rl(),
            cfg.use_cuda,
            dev_id,
            cfg.use_bf16,
            cfg.allow_pure_cpu_smoke,
        )?;
        rep.v2_sync_weights_from(&trainer);
        replicas.push(rep);
    }
    let mut all_train_engines: Vec<&TrainEngine> = Vec::with_capacity(1 + replicas.len());
    all_train_engines.push(&trainer);
    for rep in &replicas {
        all_train_engines.push(rep);
    }
    let num_gpus = all_train_engines.len();

    // Live rollout engine on Master (keeps weights synced with `trainer` every epoch)
    let rollout_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_weights.clone(),
        cfg.use_cuda,
        primary_gpu,
        cfg.use_bf16,
    )?);

    // Optional Stage A V1 Teacher engine (loaded only when `distill_epochs > start_epoch`)
    let teacher_eng: Option<Arc<InferenceEngine>> = if let Some(ref tp) = cfg.distill_teacher_path {
        if is_sanma {
            bail!(
                "--distill-teacher (4-player V1) cannot be used in 3-player Sanma; use --init-weights <4p_v2.safetensors> cross-mode transfer instead"
            );
        }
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
            primary_gpu,
            cfg.use_bf16,
        )?))
    } else {
        None
    };

    // Fixed evaluation anchor engine (`--eval-anchor` > `--distill-teacher` > `t=0` initial stripped weights)
    let eval_anchor_weights = if let Some(ref ep) = cfg.eval_anchor_path {
        let mut aw = JanriWeights::load_safetensors(ep)?.strip_oracle_critic();
        if is_sanma && !aw.config.is_sanma() {
            if aw.config.generation == ModelGeneration::V2 {
                aw.adapt_4p_to_3p_sanma()?;
            } else {
                bail!("3-player Sanma --eval-anchor must be ModelGeneration::V2");
            }
        }
        aw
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
        primary_gpu,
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
            primary_gpu,
            cfg.use_bf16,
        )?;
    } else if let Some(ref ex_p) = cfg.examiner_weights_path {
        let mut ex_w = JanriWeights::load_safetensors(ex_p)?.strip_oracle_critic();
        if is_sanma && !ex_w.config.is_sanma() {
            if ex_w.config.generation == ModelGeneration::V2 {
                ex_w.adapt_4p_to_3p_sanma()?;
            } else {
                bail!("3-player Sanma --examiner-weights must be ModelGeneration::V2");
            }
        }
        let ex_eng = Arc::new(InferenceEngine::from_weights_on_device(
            ex_w,
            cfg.use_cuda,
            primary_gpu,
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
            if is_sanma {
                RulesetConfig::tenhou_sanma_hanchan()
            } else {
                RulesetConfig::tenhou_hanchan()
            },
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
    let _ = num_gpus;

    // Host-RAM Cross-Epoch Critic Experience Replay Buffer (`~0.5 KB/kyoku`, `0 MB` GPU VRAM)
    let mut critic_replay_buf: VecDeque<V2ReplayableKyoku> =
        VecDeque::with_capacity(cfg.critic_replay_kyokus.min(32_768));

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
            ruleset_mix: effective_ruleset_mix,
            base_seed: cfg
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(1_000_003)),
            raw_score_bonus_per_10k: if is_distill {
                0.0
            } else {
                cfg.raw_score_bonus_per_10k
            },
        };

        let suit_perms = suit_permutations_for_players(num_players);
        let mut epoch_kyokus: Vec<V2ReplayableKyoku> = if is_distill {
            if let Some(ref te) = teacher_eng {
                let (eps, stats) = generate_v1_teacher_distill_episodes(te, &v2_sp_cfg)?;
                total_games += stats.games_completed;
                let mut ks = Vec::new();
                for ep in eps {
                    for ky in ep.kyokus {
                        let rec = if cfg.distill_suit_augment {
                            let perm = suit_perms[rng.random_range(0..suit_perms.len())];
                            ky.permute_s3(&perm)
                        } else {
                            ky
                        };
                        ks.push(V2ReplayableKyoku::Expanded(Box::new(rec)));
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
                        suit_perms[rng.random_range(0..suit_perms.len())]
                    } else {
                        [0, 1, 2]
                    };
                    ks.push(V2ReplayableKyoku::Expanded(Box::new(src.permute_s3(&perm))));
                }
                total_games += cfg.games_per_epoch;
                ks
            }
        } else {
            league.refresh_epoch_cohort(&mut rng);
            let (compact_kyokus, stats) = run_v2_self_play_compact_kyokus_distributed(
                &rollout_eng,
                Some(&mut league),
                &v2_sp_cfg,
                epoch as u64,
                stage_gen_id,
                coordinator.as_ref(),
            )?;
            total_games += stats.games_completed;
            compact_kyokus
                .into_iter()
                .map(V2ReplayableKyoku::Compact)
                .collect()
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

        // 2. Select stage optimizer schedule (applying tail cooldown scaling in Stage C!)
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
            rl_o.muon_critic_lr *= lr_scale;
            rl_o.adamw_actor_lr *= lr_scale;
            rl_o.adamw_critic_lr *= lr_scale;
            rl_o.ema_decay = cfg.cooldown.ema_decay_at(progress);
            rl_o
        };
        if is_critic_warmup {
            opt_cfg.freeze_actor = true;
        }

        // 3. Execute Stage Optimization:
        //    - Stage A (`is_distill`): 1 sequence distillation / BC pass.
        //    - Stage B (`is_critic_warmup`): frozen-Actor Critic calibration + pre-warm `critic_replay_buf`.
        //    - Stage C (`Soft-VRPO` RL): 3-Step VRPO Update Loop:
        //        Step ① Cross-Epoch Critic Replay (`freeze_actor = true`, off-policy Retrace(`\lambda`), Critic `Muon + AdamW`),
        //        Step ② Refresh On-Policy `Q-boosting` Advantages under the freshly updated Temporal `Q_oracle`,
        //        Step ③ Large-Batch On-Policy Actor + Critic Update (`freeze_actor = false`).
        let mut rem_cache_budget = if is_distill {
            0
        } else {
            let b = intra_epoch_materialization_budget_kyokus();
            let cache_on_policy = epoch_kyokus.len().min(b);
            epoch_kyokus[..cache_on_policy]
                .par_iter_mut()
                .for_each(V2ReplayableKyoku::populate_transient_cache);
            b.saturating_sub(cache_on_policy)
        };

        let cur_metrics = if is_distill {
            let _ = rem_cache_budget;
            let ky_refs: Vec<&V2ReplayableKyoku> = epoch_kyokus.iter().collect();
            let empty_targets: Vec<Option<PreparedKyokuTargets>> =
                (0..ky_refs.len()).map(|_| None).collect();
            let (m, st) = run_v2_optimization_passes(
                &ky_refs,
                &empty_targets,
                true,
                1,
                mb_size,
                accum_k,
                &opt_cfg,
                cfg,
                &trainer,
                &replicas,
                &all_train_engines,
                &mut rng,
            );
            total_optim_steps += st;
            m
        } else if is_critic_warmup {
            let _ = rem_cache_budget;
            let ky_refs: Vec<&V2ReplayableKyoku> = epoch_kyokus.iter().collect();
            let (prep, lo_e, hi_e) = evaluate_vrpo_targets_for_kyokus(
                &ky_refs,
                &rollout_eng,
                &trainer,
                &replicas,
                &all_train_engines,
                num_players,
                mb_size,
                0.0,
                cfg.gamma,
                cfg.gae_lambda,
                0.0,
                false,
                alpha_split,
            );
            if let Some(le) = lo_e {
                latest_low_alpha_ent = le;
            }
            if let Some(he) = hi_e {
                latest_high_alpha_ent = he;
            }
            let (m, st) = run_v2_optimization_passes(
                &ky_refs,
                &prep,
                false,
                cfg.ppo_epochs_per_rollout.max(1),
                mb_size,
                accum_k,
                &opt_cfg,
                cfg,
                &trainer,
                &replicas,
                &all_train_engines,
                &mut rng,
            );
            total_optim_steps += st;
            m
        } else {
            // Step ①: Cross-Epoch Critic Replay (`freeze_actor = true`)
            if cfg.critic_epochs_per_rollout > 0 {
                let mut replay_idxs: Vec<usize> = (0..critic_replay_buf.len()).collect();
                replay_idxs.shuffle(&mut rng);
                replay_idxs.truncate(epoch_kyokus.len());

                let cache_replay_n = replay_idxs.len().min(rem_cache_budget);
                rem_cache_budget = 0;
                let _ = rem_cache_budget;
                let transient_replay_cached: Vec<V2ReplayableKyoku> = replay_idxs[..cache_replay_n]
                    .par_iter()
                    .map(|&ri| critic_replay_buf[ri].clone_with_transient_cache())
                    .collect();

                let mut critic_refs: Vec<&V2ReplayableKyoku> =
                    Vec::with_capacity(epoch_kyokus.len() + replay_idxs.len());
                critic_refs.extend(epoch_kyokus.iter());
                critic_refs.extend(transient_replay_cached.iter());
                for &ri in &replay_idxs[cache_replay_n..] {
                    critic_refs.push(&critic_replay_buf[ri]);
                }

                let critic_replay_opt = V2MuonAdamwConfig {
                    muon_lr: 0.0,
                    muon_critic_lr: if opt_cfg.muon_critic_lr > 0.0 {
                        opt_cfg.muon_critic_lr
                    } else {
                        opt_cfg.adamw_critic_lr
                    },
                    muon_momentum: opt_cfg.muon_momentum,
                    adamw_actor_lr: 0.0,
                    adamw_critic_lr: opt_cfg.adamw_critic_lr,
                    actor_weight_decay: 0.0,
                    critic_weight_decay: opt_cfg.critic_weight_decay,
                    max_grad_norm: opt_cfg.max_grad_norm,
                    ema_decay: opt_cfg.ema_decay,
                    freeze_actor: true,
                };

                for c_pass in 0..cfg.critic_epochs_per_rollout {
                    if c_pass > 0 {
                        let cw = trainer.export_weights();
                        rollout_eng.import_weights(&cw)?;
                    }
                    let (c_prep, _, _) = evaluate_vrpo_targets_for_kyokus(
                        &critic_refs,
                        &rollout_eng,
                        &trainer,
                        &replicas,
                        &all_train_engines,
                        num_players,
                        mb_size,
                        cfg.kyoku_bootstrap_mix,
                        cfg.gamma,
                        cfg.gae_lambda,
                        cfg.q_boost_mix,
                        true,
                        alpha_split,
                    );
                    let (_cm, c_st) = run_v2_optimization_passes(
                        &critic_refs,
                        &c_prep,
                        false,
                        1,
                        mb_size,
                        accum_k,
                        &critic_replay_opt,
                        cfg,
                        &trainer,
                        &replicas,
                        &all_train_engines,
                        &mut rng,
                    );
                    total_optim_steps += c_st;
                }
                let post_critic_w = trainer.export_weights();
                rollout_eng.import_weights(&post_critic_w)?;
            }

            // Step ②: Refresh On-Policy `Q-boosting` Advantages under freshly updated Temporal `Q_oracle`
            let ky_refs: Vec<&V2ReplayableKyoku> = epoch_kyokus.iter().collect();
            let (prep, lo_e, hi_e) = evaluate_vrpo_targets_for_kyokus(
                &ky_refs,
                &rollout_eng,
                &trainer,
                &replicas,
                &all_train_engines,
                num_players,
                mb_size,
                cfg.kyoku_bootstrap_mix,
                cfg.gamma,
                cfg.gae_lambda,
                cfg.q_boost_mix,
                false,
                alpha_split,
            );
            if let Some(le) = lo_e {
                latest_low_alpha_ent = le;
            }
            if let Some(he) = hi_e {
                latest_high_alpha_ent = he;
            }

            // Step ③: Large-Batch On-Policy Actor + Critic Update (`freeze_actor = false`)
            let (m, st) = run_v2_optimization_passes(
                &ky_refs,
                &prep,
                false,
                cfg.ppo_epochs_per_rollout.max(1),
                mb_size,
                accum_k,
                &opt_cfg,
                cfg,
                &trainer,
                &replicas,
                &all_train_engines,
                &mut rng,
            );
            total_optim_steps += st;
            m
        };

        // Strip transient intra-epoch `Box<V2KyokuRecord>` caches and store strictly `264 B` compact
        // handles in the cross-epoch Host-RAM Critic Replay Buffer (`0 MB` GPU VRAM)
        if !is_distill && cfg.critic_replay_kyokus > 0 {
            for ky in epoch_kyokus.drain(..) {
                if critic_replay_buf.len() >= cfg.critic_replay_kyokus {
                    critic_replay_buf.pop_front();
                }
                critic_replay_buf.push_back(ky.into_compact_storage());
            }
        }

        // Sync updated live weights back to `rollout_eng` and release rollout sequence heap immediately
        let updated_live_w = trainer.export_weights();
        rollout_eng.import_weights(&updated_live_w)?;
        epoch_kyokus.clear();
        drop(epoch_kyokus);
        trim_process_heap();

        let grad_secs = grad_t0.elapsed().as_secs_f64();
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
                primary_gpu,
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

        // 6. Periodic N-seat symmetric cross-gen / same-gen duplicate AIVAT evaluation
        if cfg.eval_interval > 0 && epoch.is_multiple_of(cfg.eval_interval) {
            let ema_eval_w = trainer.export_ema_weights().strip_oracle_critic();
            let ema_eval_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_eval_w,
                cfg.use_cuda,
                primary_gpu,
                cfg.use_bf16,
            )?);
            let cand_cli = BatchClient::direct(ema_eval_eng);
            let fallback_sanma_eval = [(
                "tenhou-sanma-hanchan".to_string(),
                RulesetConfig::tenhou_sanma_hanchan(),
            )];
            let active_eval_rulesets: &[(String, RulesetConfig)] =
                if is_sanma && cfg.eval_rulesets.iter().any(|(_, rs)| !rs.is_sanma()) {
                    &fallback_sanma_eval
                } else {
                    &cfg.eval_rulesets
                };
            for (r_idx, (r_name, ruleset)) in active_eval_rulesets.iter().enumerate() {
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
