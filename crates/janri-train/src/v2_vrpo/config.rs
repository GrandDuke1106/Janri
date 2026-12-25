use janri_arena::{RulesetMixConfig, SeatAssignmentConfig, sha256_hex};
use janri_core::RulesetConfig;
use janri_nn::{JanriWeights, ModelConfig, RlStepMetrics, SafetensorsDtype, V2TrainMetrics};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

const fn default_t_stable() -> usize {
    600
}
const fn default_actor_macro_steps() -> usize {
    4
}
const fn default_critic_macro_steps() -> usize {
    16
}
const fn default_max_concurrent_tables() -> usize {
    128
}
const fn default_critic_passes() -> usize {
    2
}
const fn default_critic_replay_games() -> usize {
    1_024
}
const fn default_lambda_kyoku() -> f32 {
    1.0
}
const fn default_sim_claim_rho_max() -> f32 {
    4.0
}
const fn default_actor_lr() -> f32 {
    1.5e-4
}
const fn default_critic_lr() -> f32 {
    2.5e-4
}
const fn default_muon_momentum() -> f32 {
    0.95
}
const fn default_muon_wd() -> f32 {
    0.01
}
const fn default_max_grad_norm() -> f32 {
    1.0
}
const fn default_ema_decay() -> f32 {
    0.996
}
const fn default_tail_ema_decay() -> f32 {
    0.9985
}
const fn default_tail_save_interval() -> usize {
    20
}
const fn default_materialize_cache_max_games() -> usize {
    256
}
const fn default_max_uncheckpointed_bt() -> usize {
    480
}

/// Full configuration for `Janri v2` Stage 2 Whole-Table Pure Self-Play `VRPO` (`train-v2-vrpo`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoConfig {
    pub init_weights_path: Option<PathBuf>,
    /// Stage B frozen-Actor Critic warmup epochs (`48` default).
    pub warmup_critic_epochs: usize,
    /// `FTT` Eq. (C.3) plateau length $T_{\text{stable}}$ (`500` default; $f(i) = \min(1, T_{\text{stable}} / i)$).
    #[serde(default = "default_t_stable")]
    pub t_stable: usize,
    /// Total training epochs (`1000` default).
    pub epochs: usize,
    /// Self-play Hanchan games generated per epoch (`128` default).
    pub games_per_epoch: usize,
    /// Max concurrent self-play tables in Step 0 (`128` default).
    #[serde(default = "default_max_concurrent_tables")]
    pub max_concurrent_tables: usize,
    /// Number of globally shuffled Actor macro-steps per epoch (`4` default in v3).
    #[serde(default = "default_actor_macro_steps")]
    pub actor_macro_steps: usize,
    /// Number of globally shuffled Critic macro-steps per pass (`16` default in v3).
    #[serde(default = "default_critic_macro_steps")]
    pub critic_macro_steps: usize,
    /// Number of seat-kyoku sequences packed per GPU micro-batch (`16` default on 24GB 3090 Ti).
    pub microbatch_kyokus: usize,
    /// Actor optimization passes over Step 1 on-policy advantages (`1` default per `FTT` Appendix C).
    pub ppo_epochs_per_rollout: usize,
    /// Critic optimization passes in Step 2 (`2` default: Pass 1 `CriticWithPubAux`, Pass 2 `CriticOnlyNoAux`).
    #[serde(default = "default_critic_passes")]
    pub critic_passes: usize,
    /// Host-RAM `V2CompactHanchanReplay` buffer capacity in full Hanchans (`8192` default, `< 100 MB` RAM).
    #[serde(default = "default_critic_replay_games")]
    pub critic_replay_games: usize,
    /// Minimum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0024` default).
    pub alpha_min: f32,
    /// Maximum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0038` default).
    pub alpha_max: f32,
    /// Fixed cross-kyoku scoreboard bootstrap parameter $\lambda_{\text{kyoku}}$ (`0.25` default, never annealed to `1.0`).
    #[serde(default = "default_lambda_kyoku")]
    pub lambda_kyoku: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    /// Simultaneous-claim counterfactual importance ratio cap $\bar{\rho}$ (`4.0` default).
    #[serde(default = "default_sim_claim_rho_max")]
    pub sim_claim_rho_max: f32,
    pub q_loss_coef: f32,
    pub aux_loss_coef: f32,
    /// Base Actor learning rate $\eta_{\text{actor}, 0}$ (`1.5e-4` default for both Actor `Muon` & `AdamW`).
    #[serde(default = "default_actor_lr")]
    pub actor_lr: f32,
    /// Base Critic learning rate $\eta_{\text{critic}, 0}$ (`2.5e-4` default for both Critic `Muon` & `AdamW`).
    #[serde(default = "default_critic_lr")]
    pub critic_lr: f32,
    #[serde(default = "default_muon_momentum")]
    pub muon_momentum: f32,
    /// Weight decay applied strictly to `Muon` internal block 2D matrices (`0.01` default; `AdamW` forced `0.0`).
    #[serde(default = "default_muon_wd")]
    pub muon_wd: f32,
    #[serde(default = "default_max_grad_norm")]
    pub max_grad_norm: f32,
    /// Per-epoch fixed EMA decay during $i \le T_{\text{stable}}$ (`0.990` default).
    #[serde(default = "default_ema_decay")]
    pub ema_decay: f32,
    /// Per-epoch fixed EMA decay during $i > T_{\text{stable}}$ annealing tail (`0.997` default).
    #[serde(default = "default_tail_ema_decay")]
    pub tail_ema_decay: f32,
    /// Epoch interval for exporting `tail_epoch_*.safetensors` when $i > T_{\text{stable}}$ (`10` default).
    #[serde(default = "default_tail_save_interval")]
    pub tail_save_interval: usize,
    pub ruleset_mix: RulesetMixConfig,
    pub seat_assignment: SeatAssignmentConfig,
    pub league_snapshot_interval: usize,
    pub max_league_snapshots: usize,
    pub examiner_weights_path: Option<PathBuf>,
    pub examiner_retire_epochs: Option<usize>,
    pub model_config: ModelConfig,
    pub use_cuda: bool,
    pub cuda_device: usize,
    #[serde(default)]
    pub cuda_devices: Vec<usize>,
    pub use_bf16: bool,
    pub worker_listen: Option<String>,
    pub worker_token: Option<String>,
    pub worker_sync_every: usize,
    pub allow_pure_cpu_smoke: bool,
    pub seed: u64,
    pub eval_anchor_path: Option<PathBuf>,
    pub eval_interval: usize,
    pub eval_wall_sets: usize,
    pub eval_rulesets: Vec<(String, RulesetConfig)>,
    /// Optional per-ruleset `num_wall_sets` overrides aligned with `eval_rulesets` (`None` uses `eval_wall_sets`).
    #[serde(default)]
    pub eval_ruleset_wall_sets: Vec<Option<usize>>,
    pub checkpoint_interval: usize,
    pub resume: bool,
    pub resume_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub output_dtype: SafetensorsDtype,
    pub strip_oracle_critic_on_output: bool,
    pub output_path: PathBuf,
    /// Optional Gate 4 state-lock verification toggle recording `Q_oracle` SHA-256 hashes before/after Step 1.
    #[serde(default)]
    pub verify_epoch_state_locks: bool,
    /// Max Hanchans per pass eligible for in-RAM learner-seat materialization cache (`0` = always stream).
    #[serde(default = "default_materialize_cache_max_games")]
    pub materialize_cache_max_games: usize,
    /// Skip gradient checkpointing for microbatches with `B * T <= max_uncheckpointed_bt` (`0` = always checkpoint).
    #[serde(default = "default_max_uncheckpointed_bt")]
    pub max_uncheckpointed_bt: usize,
}

impl V2VrpoConfig {
    /// 3-player Sanma Whole-Table `VRPO` default configuration.
    pub fn sanma_damped_default() -> Self {
        Self {
            ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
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
        let pure_self_play_seats = SeatAssignmentConfig {
            self_play_seat_prob: 1.0,
            pfsp_power: 2.0,
            min_learner_seats: 4,
            examiner_floor_prob: 0.0,
            active_cohort_size: 2,
        };
        Self {
            init_weights_path: None,
            warmup_critic_epochs: 48,
            t_stable: 600,
            epochs: 1_000,
            games_per_epoch: 128,
            max_concurrent_tables: 128,
            actor_macro_steps: 4,
            critic_macro_steps: 16,
            microbatch_kyokus: 16,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            critic_replay_games: 1_024,
            alpha_min: 0.003,
            alpha_max: 0.003,
            lambda_kyoku: 1.0,
            gamma: 1.0,
            gae_lambda: 0.99,
            sim_claim_rho_max: 4.0,
            q_loss_coef: 1.0,
            aux_loss_coef: 0.25,
            actor_lr: 1.5e-4,
            critic_lr: 2.5e-4,
            muon_momentum: 0.95,
            muon_wd: 0.01,
            max_grad_norm: 1.0,
            ema_decay: 0.996,
            tail_ema_decay: 0.9985,
            tail_save_interval: 20,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            seat_assignment: pure_self_play_seats,
            league_snapshot_interval: 0,
            max_league_snapshots: 8,
            examiner_weights_path: None,
            examiner_retire_epochs: None,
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
            eval_interval: 100,
            eval_wall_sets: 125,
            eval_rulesets: vec![
                (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
                (
                    "riichi-dev-openskill".to_string(),
                    RulesetConfig::riichi_dev_openskill(),
                ),
                (
                    "mahjong-soul".to_string(),
                    RulesetConfig::mahjong_soul_hanchan(),
                ),
                ("m-league".to_string(), RulesetConfig::m_league()),
            ],
            eval_ruleset_wall_sets: Vec::new(),
            checkpoint_interval: 10,
            resume: false,
            resume_dir: None,
            save_dir: None,
            output_dtype: SafetensorsDtype::F32,
            strip_oracle_critic_on_output: true,
            output_path: PathBuf::from("models/janri_v2_ftt.safetensors"),
            verify_epoch_state_locks: false,
            materialize_cache_max_games: default_materialize_cache_max_games(),
            max_uncheckpointed_bt: default_max_uncheckpointed_bt(),
        }
    }
}

/// Summary report returned by [`run_v2_vrpo`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoReport {
    pub epochs_completed: usize,
    pub critic_warmup_epochs_run: usize,
    pub vrpo_rl_epochs_run: usize,
    pub total_games: usize,
    pub total_kyokus: usize,
    pub total_optim_steps: usize,
    pub initial_metrics: V2TrainMetrics,
    pub final_metrics: V2TrainMetrics,
    pub last_adv_std_raw: f32,
    pub last_adv_std_norm: f32,
    pub last_macro_step1_clip_frac: f32,
    pub last_macro_steps_2_to_m_clip_frac: f32,
    pub low_alpha_entropy: f32,
    pub high_alpha_entropy: f32,
    pub last_pre_step1_q_oracle_hash: Option<String>,
    pub last_post_step1_q_oracle_hash: Option<String>,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub output_path: PathBuf,
}

pub(super) fn to_legacy_rl_metrics(m: V2TrainMetrics) -> RlStepMetrics {
    RlStepMetrics {
        policy_loss: m.policy_loss,
        value_loss: m.pub_value_loss,
        kl_div: 0.0,
        oracle_value_loss: m.q_oracle_loss,
        grad_norm: m.grad_norm,
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        table_value_loss: m.table_value_loss,
        hl_gauss_loss: 0.0,
        aux_loss: Some(m.aux_loss),
        critic_grad_norm: Some(m.critic_grad_norm),
    }
}

pub(super) fn from_legacy_rl_metrics(m: RlStepMetrics) -> V2TrainMetrics {
    V2TrainMetrics {
        policy_loss: m.policy_loss,
        q_oracle_loss: m.oracle_value_loss,
        pub_value_loss: m.value_loss,
        table_value_loss: m.table_value_loss,
        aux_loss: m.aux_loss.unwrap_or(m.hl_gauss_loss),
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        top1_acc: 0.0,
        grad_norm: m.grad_norm,
        critic_grad_norm: m.critic_grad_norm.unwrap_or(0.0),
    }
}

/// Compute a deterministic SHA-256 digest over all non-Actor (`!is_v2_actor_param`, incl.
/// `ftt.critic_cond.fc1.weight` and `ftt.q_oracle.*`) tensor names, shapes, and raw IEEE-754 bytes.
pub fn hash_v2_non_actor_tensors(weights: &JanriWeights) -> String {
    let mut raw_bytes: Vec<u8> = Vec::with_capacity(1024 * 1024);
    for pt in &weights.tensors {
        if !JanriWeights::is_v2_actor_param(&pt.name) {
            raw_bytes.extend_from_slice(pt.name.as_bytes());
            for &d in &pt.shape {
                raw_bytes.extend_from_slice(&(d as u64).to_le_bytes());
            }
            for &v in &pt.data {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    sha256_hex(&raw_bytes)
}
