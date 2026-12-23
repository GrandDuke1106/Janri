//! `Janri v1` Stage 5 Online KL-Anchored PFSP PPO (`v1_ppo`) on pure Tenhou Phoenix Hanchan rules.

use crate::checkpoint::{
    fallback_t0_weights_from_checkpoint, prune_premature_tail_checkpoints,
    restore_league_from_checkpoint_on_device, save_rl_checkpoint, try_load_rl_checkpoint,
};
use crate::optim::RlCooldownSchedule;
use crate::shard::{recenter_zero_sum_v_dp, save_safetensors_atomic};
use crate::telemetry::{
    TelemetryLogger, TelemetryRecord, estimate_tenhou_phoenix_stable_dan, resolve_telemetry_dir,
};
use anyhow::{Result, bail};
use crossbeam_channel::bounded;
use janri_arena::{
    BatchClient, BatchInferenceQueue, DuplicateConfig, OpponentLeague, PlayerEpisode,
    RulesetMixConfig, SeatAssignmentConfig, SelfPlayConfig, WorkerCoordinator,
    WorkerCoordinatorConfig, evaluate_duplicate_4seat_distributed, run_self_play_games_distributed,
};
use janri_core::RulesetConfig;
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, OptimGroupConfig, RlBatch,
    RlSampleView, RlStepMetrics, SafetensorsDtype, TrainEngine,
};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const fn default_f32_dtype() -> SafetensorsDtype {
    SafetensorsDtype::F32
}

const fn default_eval_wall_sets() -> usize {
    64
}

const fn default_v1_magnet_update_interval() -> usize {
    50
}

#[inline]
fn dot4(w: [f32; 4], v: [f32; 4]) -> f32 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
}

/// Zero-copy per-decision GAE metadata indexing directly into `episodes[ep_idx].steps[step_idx]`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepGaeMeta {
    pub ep_idx: u32,
    pub step_idx: u32,
    pub is_forced: bool,
    pub advantage: f32,
    pub raw_advantage: f32,
    pub target_v_dp: [f32; 4],
}

/// Normalize advantages (`mean = 0, std = 1`) strictly across active (`!is_forced`) decisions,
/// zeroing forced-step advantages (`is_forced == true`) while preserving physical `raw_advantage`
/// for `AdvHead` (`Janri v1` single-ruleset KL-PPO).
pub(crate) fn normalize_active_advantages(metas: &mut [StepGaeMeta]) {
    let mut count = 0usize;
    let mut sum = 0.0f64;
    for m in metas.iter() {
        if !m.is_forced {
            sum += m.advantage as f64;
            count += 1;
        }
    }
    if count < 2 {
        for m in metas.iter_mut() {
            if m.is_forced {
                m.advantage = 0.0;
                m.raw_advantage = 0.0;
            }
        }
        return;
    }
    let mean = sum / (count as f64);
    let mut var_sum = 0.0f64;
    for m in metas.iter() {
        if !m.is_forced {
            let d = (m.advantage as f64) - mean;
            var_sum += d * d;
        }
    }
    let std = (var_sum / (count as f64)).sqrt();
    let inv_std = if std > 1e-6 { 1.0 / (std + 1e-8) } else { 1.0 };

    for m in metas.iter_mut() {
        if m.is_forced {
            m.advantage = 0.0;
            m.raw_advantage = 0.0;
        } else {
            m.advantage = (((m.advantage as f64) - mean) * inv_std) as f32;
        }
    }
}

/// Exact Unbiased Micro-Step-Invariant Critic GAE estimator for `Janri v1` KL-PPO:
/// sets `\gamma_t = 1.0, \lambda_t = 1.0` whenever `step[t + 1].is_micro_followup || step[t + 1].is_forced`,
/// so intra-turn two-step `Chi/Pon/Reach` micro-states and forced post-Riichi tsumogiri steps
/// telescope cleanly without artificial decay.
pub fn compute_rnad_gae_episode(
    ep: &PlayerEpisode,
    gamma: f32,
    gae_lambda: f32,
    oracle_alpha: f32,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    let t_len = ep.steps.len();
    if t_len == 0 {
        return (Vec::new(), Vec::new());
    }

    let w = ep.rank_weights.0;
    let alpha = oracle_alpha.clamp(0.0, 1.0);
    let one_minus_alpha = 1.0 - alpha;

    let mut v_mix = Vec::with_capacity(t_len);
    let mut v4_mix = Vec::with_capacity(t_len);

    for step in &ep.steps {
        let v_pub = dot4(w, step.v_public_pred);
        let ora_vec = step.v_oracle_pred.unwrap_or(step.v_public_pred);
        let v_ora = dot4(w, ora_vec);
        v_mix.push(one_minus_alpha * v_pub + alpha * v_ora);
        v4_mix.push([
            one_minus_alpha * step.v_public_pred[0] + alpha * ora_vec[0],
            one_minus_alpha * step.v_public_pred[1] + alpha * ora_vec[1],
            one_minus_alpha * step.v_public_pred[2] + alpha * ora_vec[2],
            one_minus_alpha * step.v_public_pred[3] + alpha * ora_vec[3],
        ]);
    }

    let mut advantages = vec![0.0f32; t_len];
    let mut target_v_dps = vec![[0.0f32; 4]; t_len];
    let mut gae = 0.0f32;
    let mut gae4 = [0.0f32; 4];

    for t in (0..t_len).rev() {
        if t == t_len - 1 {
            gae = ep.final_utility - v_mix[t];
            for r in 0..4 {
                gae4[r] = ep.steps[t].terminal_v_dp[r] - v4_mix[t][r];
            }
        } else {
            let no_discount = ep.steps[t + 1].is_micro_followup || ep.steps[t + 1].is_forced;
            let gamma_t = if no_discount { 1.0 } else { gamma };
            let lambda_t = if no_discount { 1.0 } else { gae_lambda };
            let delta_t = gamma_t * v_mix[t + 1] - v_mix[t];
            gae = delta_t + gamma_t * lambda_t * gae;
            for r in 0..4 {
                let d4 = gamma_t * v4_mix[t + 1][r] - v4_mix[t][r];
                gae4[r] = d4 + gamma_t * lambda_t * gae4[r];
            }
        }
        advantages[t] = gae;
        let raw_tv = [
            v4_mix[t][0] + gae4[0],
            v4_mix[t][1] + gae4[1],
            v4_mix[t][2] + gae4[2],
            v4_mix[t][3] + gae4[3],
        ];
        target_v_dps[t] = recenter_zero_sum_v_dp(raw_tv);
    }

    (advantages, target_v_dps)
}

fn parse_tail_epoch_number(path: &std::path::Path, fallback: usize) -> usize {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return fallback;
    };
    stem.rsplit('_')
        .next()
        .and_then(|tok| tok.parse::<usize>().ok())
        .unwrap_or(fallback)
}

pub(crate) fn cap_saved_tail_checkpoints(saved: &mut Vec<PathBuf>, max_keep: usize) {
    if max_keep == 0 || saved.len() <= max_keep {
        return;
    }
    if max_keep == 1 {
        while saved.len() > 1 {
            let removed = saved.remove(0);
            let _ = std::fs::remove_file(removed);
        }
        return;
    }
    while saved.len() > max_keep {
        let mut best_idx = 1usize;
        let mut best_span = usize::MAX;
        for i in 1..(saved.len() - 1) {
            let prev_ep = parse_tail_epoch_number(&saved[i - 1], i - 1);
            let next_ep = parse_tail_epoch_number(&saved[i + 1], i + 1);
            let span = next_ep.saturating_sub(prev_ep);
            if span < best_span {
                best_span = span;
                best_idx = i;
            }
        }
        let evicted = saved.remove(best_idx);
        let _ = std::fs::remove_file(evicted);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_magnet_non_regression_on_ruleset(
    cand_weights: &JanriWeights,
    magnet_client: &BatchClient,
    ruleset: RulesetConfig,
    num_wall_sets: usize,
    seed: u64,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(bool, f64)> {
    if num_wall_sets == 0 {
        return Ok((true, 0.0));
    }
    let stripped = if cand_weights.config.has_oracle_critic {
        cand_weights.strip_oracle_critic()
    } else {
        cand_weights.clone()
    };
    let cand_eng = Arc::new(InferenceEngine::from_weights_on_device(
        stripped,
        use_cuda,
        cuda_device,
        use_bf16,
    )?);
    let max_b = (num_wall_sets * 4).clamp(4, if use_cuda { 256 } else { 128 });
    let _cand_q = (use_cuda || num_wall_sets > 2)
        .then(|| BatchInferenceQueue::new(Arc::clone(&cand_eng), max_b, 250));
    let cand_client = match &_cand_q {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&cand_eng)),
    };

    let dup_cfg = DuplicateConfig {
        num_wall_sets,
        ruleset,
        base_seed: seed,
        gating: InferenceGatingConfig::default(),
        ..DuplicateConfig::default()
    };
    let rep =
        evaluate_duplicate_4seat_distributed(&cand_client, magnet_client, &dup_cfg, coordinator);
    let u_est = if num_wall_sets >= 8 {
        rep.aivat_utility
    } else {
        rep.mean_utility
    };
    Ok((u_est >= -1e-4, u_est))
}

const fn default_v1_magnet_eval_wall_sets() -> usize {
    128
}

const fn default_checkpoint_interval() -> usize {
    10
}

const fn default_tail_save_interval() -> usize {
    25
}

const fn default_max_tail_checkpoints() -> usize {
    24
}

const fn default_worker_sync_every() -> usize {
    1
}

/// Configuration for `Janri v1` Online KL-Anchored PFSP PPO (`run_v1_ppo`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1PpoConfig {
    pub init_weights_path: Option<PathBuf>,
    pub model_config: ModelConfig,
    pub epochs: usize,
    pub games_per_epoch: usize,
    pub batch_size: usize,
    pub ppo_epochs_per_rollout: usize,
    pub lr_top_backbone: f32,
    pub lr_policy: f32,
    pub lr_critic: f32,
    pub llrd_decay: f64,
    pub wd_backbone: f64,
    pub wd_critic: f64,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub beta_kl: f32,
    pub ema_decay: f32,
    pub tail_fraction: f32,
    pub tail_lr_scale: f32,
    pub tail_ema_decay: f32,
    /// Save `tail_epoch_XXXX.safetensors` every N epochs inside the tail cooldown phase (plus first & final tail epoch; default `25`, `0` = disabled).
    #[serde(default = "default_tail_save_interval")]
    pub tail_save_interval: usize,
    /// Maximum number of `tail_epoch_XXXX.safetensors` files retained on disk (`24` default; `0` = unlimited).
    #[serde(default = "default_max_tail_checkpoints")]
    pub max_tail_checkpoints: usize,
    pub temperature: f32,
    pub max_grad_norm: f32,
    pub seat_assignment: SeatAssignmentConfig,
    /// Optional separate baseline examiner `.safetensors` (defaults to the `t=0` offline anchor).
    #[serde(default)]
    pub examiner_weights_path: Option<PathBuf>,
    /// Optional final-epoch examiner floor probability (`0.0..=1.0`) for linear annealing across epochs.
    #[serde(default)]
    pub examiner_floor_end_prob: Option<f64>,
    pub ruleset_mix: RulesetMixConfig,
    /// Rolling KL anchor promotion interval in epochs (`50` default prevents static-KL ceiling; `0` locks static `t=0` anchor).
    #[serde(default = "default_v1_magnet_update_interval")]
    pub magnet_update_interval: usize,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) gating rolling KL anchor promotion (`0` disables gate).
    #[serde(default = "default_v1_magnet_eval_wall_sets")]
    pub magnet_eval_wall_sets: usize,
    pub league_snapshot_interval: usize,
    pub max_league_snapshots: usize,
    pub use_cuda: bool,
    #[serde(default)]
    pub cuda_device: usize,
    pub use_bf16: bool,
    pub allow_pure_cpu_smoke: bool,
    #[serde(default)]
    pub worker_listen: Option<String>,
    #[serde(default)]
    pub worker_token: Option<String>,
    /// Period (in self-play epochs) between publishing refreshed learner weights & league cohorts
    /// to remote Workers (`1` default; `> 1` skips intermediate uploads while immediately syncing on `generation_id` changes).
    #[serde(default = "default_worker_sync_every")]
    pub worker_sync_every: usize,
    pub seed: u64,
    #[serde(default = "default_f32_dtype")]
    pub save_dtype: SafetensorsDtype,
    /// Optional fixed `.safetensors` anchor for periodic 4-seat duplicate evaluation (defaults to `t=0` initial weights).
    #[serde(default)]
    pub eval_anchor_path: Option<PathBuf>,
    /// Run periodic 4-seat duplicate evaluation every `eval_interval` epochs (`0` = disabled).
    #[serde(default)]
    pub eval_interval: usize,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) per periodic evaluation.
    #[serde(default = "default_eval_wall_sets")]
    pub eval_wall_sets: usize,
    /// Save full resume bundle (`master + ema + magnet + AdamW moments + league`) every N epochs when `save_dir` is set (`0` = disabled).
    #[serde(default = "default_checkpoint_interval")]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<resume_dir_or_save_dir>/resume/resume_state.json` if present.
    #[serde(default)]
    pub resume: bool,
    /// Optional explicit resume directory (defaults to `save_dir` when `resume == true`).
    #[serde(default)]
    pub resume_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub output_path: PathBuf,
}

impl Default for V1PpoConfig {
    fn default() -> Self {
        Self {
            init_weights_path: None,
            model_config: ModelConfig::v1_default(),
            epochs: 100,
            games_per_epoch: 64,
            batch_size: 1024,
            ppo_epochs_per_rollout: 2,
            lr_top_backbone: 1.5e-5,
            lr_policy: 1.5e-5,
            lr_critic: 1.2e-4,
            llrd_decay: 0.88,
            wd_backbone: 0.0,
            wd_critic: 1e-4,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_eps: 0.18,
            beta_kl: 0.015,
            ema_decay: 0.999,
            tail_fraction: 0.15,
            tail_lr_scale: 0.20,
            tail_ema_decay: 0.9999,
            tail_save_interval: 25,
            max_tail_checkpoints: 24,
            temperature: 1.0,
            max_grad_norm: 1.0,
            seat_assignment: SeatAssignmentConfig::v1_ppo(),
            examiner_weights_path: None,
            examiner_floor_end_prob: None,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            magnet_update_interval: 50,
            magnet_eval_wall_sets: 128,
            league_snapshot_interval: 10,
            max_league_snapshots: 24,
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            allow_pure_cpu_smoke: false,
            worker_listen: None,
            worker_token: None,
            worker_sync_every: 1,
            seed: 2026,
            save_dtype: SafetensorsDtype::F32,
            eval_anchor_path: None,
            eval_interval: 0,
            eval_wall_sets: 64,
            checkpoint_interval: 10,
            resume: false,
            resume_dir: None,
            save_dir: None,
            output_path: PathBuf::from("janri_v1_ppo.safetensors"),
        }
    }
}

/// Summary report emitted by [`run_v1_ppo`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1PpoReport {
    pub epochs_completed: usize,
    pub total_games: usize,
    pub total_rl_steps: usize,
    #[serde(default)]
    pub magnet_updates: usize,
    #[serde(default)]
    pub magnet_updates_rejected: usize,
    pub final_learner_elo: f64,
    pub initial_metrics: RlStepMetrics,
    pub final_metrics: RlStepMetrics,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub output_path: PathBuf,
}

/// Run `Janri v1` Online KL-Anchored PFSP PPO against fixed offline anchor `ref_anchor` + `OpponentLeague`,
/// computing micro-step-aware GAE (`γ=1, λ=1` across `is_micro_followup`), normalizing active-step advantages,
/// annealing the final 15% tail (`EMA 0.9999`, `0.20x` LR), and saving EMA `.safetensors`.
pub fn run_v1_ppo(cfg: &V1PpoConfig) -> Result<V1PpoReport> {
    if cfg.epochs == 0 || cfg.games_per_epoch == 0 {
        bail!("V1PpoConfig::epochs and games_per_epoch must be >= 1");
    }
    crate::configure_process_allocator();

    let loaded_resume = if let Some(explicit_dir) = &cfg.resume_dir {
        let Some(ckpt) = try_load_rl_checkpoint(explicit_dir)? else {
            bail!(
                "explicit --resume-dir {} does not contain resume/resume_state.json",
                explicit_dir.display()
            );
        };
        Some(ckpt)
    } else if cfg.resume {
        let Some(dir) = &cfg.save_dir else {
            bail!("--resume requires --save-dir (or --resume-dir) to locate resume checkpoints");
        };
        try_load_rl_checkpoint(dir)?
    } else {
        None
    };

    let (init_w, frozen_t0_w) = if let Some(ckpt) = &loaded_resume {
        let t0_w = if let Some(ref ew) = ckpt.eval_anchor_weights {
            ew.clone()
        } else if let Some(ref path) = cfg.init_weights_path {
            JanriWeights::load_safetensors(path)?
        } else {
            fallback_t0_weights_from_checkpoint(ckpt)
        };
        (ckpt.master_weights.clone(), t0_w)
    } else {
        let w = match &cfg.init_weights_path {
            Some(path) => JanriWeights::load_safetensors(path)?,
            None => JanriWeights::init(cfg.model_config.clone(), cfg.seed),
        };
        let t0 = w.clone();
        (w, t0)
    };

    let base_lr = cfg.lr_top_backbone.max(1e-12);
    let optim_cfg = OptimGroupConfig {
        llrd_decay: cfg.llrd_decay,
        policy_lr_mult: (cfg.lr_policy as f64) / (base_lr as f64),
        critic_lr_mult: (cfg.lr_critic as f64) / (base_lr as f64),
        v2_side_lr_mult: 1.0,
        backbone_policy_wd_2d: cfg.wd_backbone,
        critic_wd_2d: cfg.wd_critic,
    };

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

    let trainer = TrainEngine::new_on_device(
        &init_w,
        optim_cfg,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;

    let use_queues = cfg.use_cuda || cfg.games_per_epoch > 4;
    let queue_max_b = if cfg.use_cuda { 256 } else { 128 };

    // Rolling or fixed offline checkpoint KL anchor `ref_anchor` (micro-batched across 32 Rayon threads!)
    let ref_anchor_init = loaded_resume
        .as_ref()
        .map(|c| c.magnet_weights.clone())
        .unwrap_or_else(|| frozen_t0_w.clone());
    let ref_anchor_eng = Arc::new(InferenceEngine::from_weights_on_device(
        ref_anchor_init,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let _ref_queue_guard =
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(&ref_anchor_eng), queue_max_b, 250));
    let ref_anchor_client = match &_ref_queue_guard {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&ref_anchor_eng)),
    };

    // Live learner rollout engine & micro-batch client
    let learner_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_w,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let _learner_queue_guard =
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(&learner_eng), queue_max_b, 250));
    let learner_client = match &_learner_queue_guard {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&learner_eng)),
    };

    // Frozen `t=0` baseline engine for periodic duplicate evaluation (unaffected by rolling `ref_anchor_eng` updates!)
    let fixed_eval_anchor_eng = if cfg.eval_interval > 0 && cfg.eval_wall_sets > 0 {
        match &cfg.eval_anchor_path {
            Some(p) => Some(Arc::new(InferenceEngine::load_safetensors_on_device(
                p,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?)),
            None => Some(Arc::new(InferenceEngine::from_weights_on_device(
                frozen_t0_w.clone(),
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?)),
        }
    } else {
        None
    };
    let fixed_eval_queue = fixed_eval_anchor_eng.as_ref().and_then(|e| {
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(e), queue_max_b, 150))
    });

    // PFSP OpponentLeague with shared multi-model GPU micro-batching & configurable examiner floor
    let mut league = OpponentLeague::new(cfg.max_league_snapshots, cfg.seat_assignment);
    if use_queues {
        league.enable_batch_queue(queue_max_b, 250);
    }

    let cooldown = RlCooldownSchedule {
        tail_fraction: cfg.tail_fraction,
        tail_lr_scale: cfg.tail_lr_scale,
        ema_decay: cfg.ema_decay,
        tail_ema_decay: cfg.tail_ema_decay,
        oracle_alpha_start: 0.0,
        oracle_alpha_end: 0.0,
    };

    let mut start_epoch = 0usize;
    let mut total_games = 0usize;
    let mut total_rl_steps = 0usize;
    let mut magnet_updates = 0usize;
    let mut magnet_updates_rejected = 0usize;
    let mut initial_metrics = RlStepMetrics::default();
    let mut final_metrics = RlStepMetrics::default();
    let mut tail_checkpoints_saved = Vec::new();
    let mut entered_tail_logged = false;
    let mut elapsed_sec_offset = 0.0_f64;

    if let Some(ckpt) = &loaded_resume {
        trainer.import_weights(&ckpt.master_weights)?;
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
        learner_eng.import_weights(&ckpt.master_weights)?;
        ref_anchor_eng.import_weights(&ckpt.magnet_weights)?;
        restore_league_from_checkpoint_on_device(
            &mut league,
            ckpt,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?;

        start_epoch = ckpt.meta.completed_epochs;
        total_games = ckpt.meta.total_games;
        total_rl_steps = ckpt.meta.total_rl_steps;
        magnet_updates = ckpt.meta.magnet_updates;
        magnet_updates_rejected = ckpt.meta.magnet_updates_rejected;
        entered_tail_logged = ckpt.meta.entered_tail_logged;
        elapsed_sec_offset = ckpt.meta.elapsed_sec_offset;
        tail_checkpoints_saved = ckpt.meta.tail_checkpoints_saved.clone();
        initial_metrics = ckpt.meta.initial_metrics;
        final_metrics = ckpt.meta.final_metrics;
        eprintln!(
            "[train-v1-ppo] resumed from epoch {}/{} ({} games, {} steps, learner Elo {:.1})",
            start_epoch, cfg.epochs, total_games, total_rl_steps, ckpt.meta.learner_elo
        );
        if start_epoch < cfg.epochs
            && !cooldown.is_in_tail(RlCooldownSchedule::progress_of(start_epoch, cfg.epochs))
        {
            entered_tail_logged = false;
            if !tail_checkpoints_saved.is_empty() {
                let removed = prune_premature_tail_checkpoints(
                    cfg.save_dir.as_deref(),
                    &mut tail_checkpoints_saved,
                );
                if removed > 0 {
                    eprintln!(
                        "[train-v1-ppo] --epochs extended out of tail cooldown; cleared {removed} premature tail_epoch_*.safetensors snapshot(s)"
                    );
                }
            }
        }
    } else {
        let init_anchor_snap = Arc::new(InferenceEngine::from_weights_on_device(
            frozen_t0_w,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?);
        if let Some(exam_path) = &cfg.examiner_weights_path {
            let exam_eng = Arc::new(InferenceEngine::load_safetensors_on_device(
                exam_path,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            league.add_examiner_snapshot("offline_examiner", exam_eng);
            league.add_pinned_snapshot("offline_anchor", init_anchor_snap);
        } else {
            league.add_examiner_snapshot("offline_anchor", init_anchor_snap);
        }
    }

    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("v1_ppo");
    let mut telemetry = TelemetryLogger::open_or_resume(
        resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path),
        run_name,
        "train-v1-ppo",
        cfg.epochs,
        loaded_resume.as_ref().map(|c| c.meta.completed_epochs),
    )?;

    let t_start = Instant::now();
    let base_examiner_floor = cfg.seat_assignment.examiner_floor_prob;
    let gate_ruleset = cfg.ruleset_mix.primary_ruleset();

    for epoch_idx in start_epoch..cfg.epochs {
        let ep_t0 = Instant::now();
        let mut rng = ChaCha8Rng::seed_from_u64(
            cfg.seed ^ 0x5050_4F31 ^ (epoch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let progress = RlCooldownSchedule::progress_of(epoch_idx, cfg.epochs);
        let cur_examiner_floor = match cfg.examiner_floor_end_prob {
            Some(end_p) => {
                base_examiner_floor
                    + (progress as f64) * (end_p.clamp(0.0, 1.0) - base_examiner_floor)
            }
            None => base_examiner_floor,
        };
        let epoch_rev = (epoch_idx + 1) as u64;
        let generation_id = 1u64 + (magnet_updates as u64);
        league.set_examiner_floor_prob(cur_examiner_floor);
        let should_refresh_cohort = coordinator
            .as_ref()
            .is_none_or(|c| c.will_sync_on_epoch(epoch_rev, generation_id));
        if should_refresh_cohort {
            league.refresh_epoch_cohort(&mut rng);
        }
        let cur_lr = cooldown.lr_at(base_lr, progress);
        let cur_ema_decay = cooldown.ema_decay_at(progress);

        let sp_cfg = SelfPlayConfig {
            num_games: cfg.games_per_epoch,
            temperature: cfg.temperature,
            collect_oracle_obs: true,
            ruleset_mix: cfg.ruleset_mix,
            exploiter_cond_prob: 0.0,
            base_seed: cfg
                .seed
                .wrapping_add((epoch_idx as u64).wrapping_mul(100_003)),
        };

        let (episodes, stats) = run_self_play_games_distributed(
            &learner_client,
            Some(&ref_anchor_client),
            Some(&mut league),
            &sp_cfg,
            epoch_rev,
            generation_id,
            coordinator.as_ref(),
        )?;
        crate::trim_process_heap();
        total_games += stats.games_completed;

        let gamma_val = cfg.gamma;
        let gae_lam = cfg.gae_lambda;
        let per_ep_metas: Vec<(Vec<StepGaeMeta>, bool)> = episodes
            .par_iter()
            .enumerate()
            .map(|(ep_idx, ep)| {
                let (advs, target_v_dps) = compute_rnad_gae_episode(ep, gamma_val, gae_lam, 0.0);
                let ep_u32 = ep_idx as u32;
                let mut all_ora = true;
                let mut ep_vec = Vec::with_capacity(ep.steps.len());
                for (step_idx, ((step, adv), tv)) in
                    ep.steps.iter().zip(advs).zip(target_v_dps).enumerate()
                {
                    if step.ora_obs.is_none() {
                        all_ora = false;
                    }
                    ep_vec.push(StepGaeMeta {
                        ep_idx: ep_u32,
                        step_idx: step_idx as u32,
                        is_forced: step.is_forced,
                        advantage: adv,
                        raw_advantage: adv,
                        target_v_dp: tv,
                    });
                }
                (ep_vec, all_ora)
            })
            .collect();
        let total_meta_len: usize = per_ep_metas.iter().map(|(v, _)| v.len()).sum();
        let mut include_ora = true;
        let mut metas = Vec::with_capacity(total_meta_len);
        for (ep_vec, ep_ora) in per_ep_metas {
            include_ora &= ep_ora;
            metas.extend(ep_vec);
        }
        normalize_active_advantages(&mut metas);

        if !metas.is_empty() {
            let eff_batch = cfg.batch_size.max(1).min(metas.len());
            let min_chunk = if metas.len() >= eff_batch {
                (eff_batch / 4).max(2)
            } else {
                1
            };
            let mut indices: Vec<usize> = (0..metas.len()).collect();
            let mut scheduled_chunks: Vec<Vec<usize>> = Vec::new();
            for _ in 0..cfg.ppo_epochs_per_rollout.max(1) {
                indices.shuffle(&mut rng);
                for chunk in indices.chunks(eff_batch) {
                    if chunk.len() < min_chunk || chunk.iter().all(|&idx| metas[idx].is_forced) {
                        continue;
                    }
                    scheduled_chunks.push(chunk.to_vec());
                }
            }
            drop(indices);

            if !scheduled_chunks.is_empty() {
                let episodes_ref: &[PlayerEpisode] = &episodes;
                let metas_ref: &[StepGaeMeta] = &metas;
                let chunks_ref: &[Vec<usize>] = &scheduled_chunks;
                let n_bufs = scheduled_chunks.len().min(3);
                let (free_tx, free_rx) = bounded::<RlBatch>(3);
                let (ready_tx, ready_rx) = bounded::<RlBatch>(2);
                for _ in 0..n_bufs {
                    let _ = free_tx.send(RlBatch::with_capacity(eff_batch, include_ora));
                }

                std::thread::scope(|scope| {
                    let prod_free_rx = free_rx;
                    let prod_ready_tx = ready_tx;
                    scope.spawn(move || {
                        for chunk in chunks_ref {
                            let Ok(mut batch) = prod_free_rx.recv() else {
                                break;
                            };
                            batch.pack_v2_parallel(eff_batch, chunk.len(), include_ora, |row_i| {
                                let meta = &metas_ref[chunk[row_i]];
                                let step = &episodes_ref[meta.ep_idx as usize].steps
                                    [meta.step_idx as usize];
                                let active = !meta.is_forced;
                                RlSampleView {
                                    pub_obs: &step.pub_obs,
                                    ora_obs: step.ora_obs.as_ref(),
                                    rank_weights: step.rank_weights,
                                    legal_mask: step.legal_mask,
                                    action: step.action.index(),
                                    old_log_prob: step.behavior_log_prob,
                                    ref_log_probs: &step.ref_log_probs,
                                    advantage: meta.advantage,
                                    raw_advantage: meta.raw_advantage,
                                    target_v_dp: &meta.target_v_dp,
                                    terminal_v_dp: &meta.target_v_dp,
                                    kyoku_net_delta: 0.0,
                                    kyoku_step_weight: 1.0,
                                    is_actor_active: active,
                                    is_kl_active: active,
                                }
                            });
                            if prod_ready_tx.send(batch).is_err() {
                                break;
                            }
                        }
                    });

                    while let Ok(rl_batch) = ready_rx.recv() {
                        let m = trainer.train_rl_step(
                            &rl_batch,
                            cfg.clip_eps,
                            cfg.beta_kl,
                            0.0,
                            cur_lr,
                            cfg.max_grad_norm,
                            cur_ema_decay,
                        );
                        let _ = free_tx.send(rl_batch);
                        if total_rl_steps == 0 {
                            initial_metrics = m;
                        }
                        final_metrics = m;
                        total_rl_steps += 1;
                    }
                });
            }
            drop(scheduled_chunks);

            let updated_live = trainer.export_weights();
            learner_eng.import_weights(&updated_live)?;
        }
        drop(metas);
        drop(episodes);
        crate::trim_process_heap();

        let need_magnet =
            cfg.magnet_update_interval > 0 && (epoch_idx + 1) % cfg.magnet_update_interval == 0;
        let need_snap =
            cfg.league_snapshot_interval > 0 && (epoch_idx + 1) % cfg.league_snapshot_interval == 0;
        let in_tail = cooldown.is_in_tail(progress);
        let is_first_tail_epoch = in_tail && !entered_tail_logged;
        let need_tail = cfg.save_dir.is_some()
            && in_tail
            && cfg.tail_save_interval > 0
            && (is_first_tail_epoch
                || epoch_idx + 1 == cfg.epochs
                || (epoch_idx + 1) % cfg.tail_save_interval == 0);
        let need_latest = cfg.save_dir.is_some();
        let need_eval = cfg.eval_interval > 0
            && cfg.eval_wall_sets > 0
            && ((epoch_idx + 1) % cfg.eval_interval == 0 || epoch_idx + 1 == cfg.epochs);
        let epoch_ema = (need_magnet || need_snap || need_tail || need_latest || need_eval)
            .then(|| trainer.export_ema_weights());

        if in_tail && !entered_tail_logged {
            entered_tail_logged = true;
            telemetry.log(
                TelemetryRecord::Event {
                    step: total_rl_steps,
                    epoch: Some(epoch_idx + 1),
                    elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                    event_type: "tail_cooldown_start".to_string(),
                    label: "Tail Cooldown (0.20x LR, EMA 0.9999)".to_string(),
                    value: None,
                },
                1,
            )?;
        }

        let mut magnet_status = String::new();
        if need_magnet {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let gate_seed = cfg
                .seed
                .wrapping_add(0x4D41_4731)
                .wrapping_add((epoch_idx as u64).wrapping_mul(7_919));
            let (passed, gate_u) = check_magnet_non_regression_on_ruleset(
                ema_w,
                &ref_anchor_client,
                gate_ruleset,
                cfg.magnet_eval_wall_sets,
                gate_seed,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
                coordinator.as_ref(),
            )?;
            if passed {
                ref_anchor_eng.import_weights(ema_w)?;
                if let Some(ref coord) = coordinator {
                    coord.invalidate_engine_cache(&ref_anchor_eng);
                }
                magnet_updates += 1;
                magnet_status = format!(" | magnet ACCEPT({gate_u:+.4})");
                telemetry.log(
                    TelemetryRecord::Event {
                        step: total_rl_steps,
                        epoch: Some(epoch_idx + 1),
                        elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        event_type: "magnet_accept".to_string(),
                        label: format!("Anchor Promoted #{magnet_updates} ({gate_u:+.4})"),
                        value: Some(gate_u),
                    },
                    1,
                )?;
            } else {
                magnet_updates_rejected += 1;
                magnet_status = format!(" | magnet REJECT({gate_u:+.4})");
                telemetry.log(
                    TelemetryRecord::Event {
                        step: total_rl_steps,
                        epoch: Some(epoch_idx + 1),
                        elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        event_type: "magnet_reject".to_string(),
                        label: format!("Anchor Rejected ({gate_u:+.4})"),
                        value: Some(gate_u),
                    },
                    1,
                )?;
            }
        }

        if need_snap {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let snap_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_w.clone(),
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            league.add_snapshot(format!("ema_ep_{}", epoch_idx + 1), snap_eng);
        }

        let ep_secs = ep_t0.elapsed().as_secs_f64().max(1e-6);
        let session_secs = t_start.elapsed().as_secs_f64().max(1e-6);
        let tot_secs = elapsed_sec_offset + session_secs;
        let session_done = (epoch_idx + 1 - start_epoch).max(1) as f64;
        let eta_sec = session_secs * ((cfg.epochs - (epoch_idx + 1)) as f64) / session_done;

        if let Some(dir) = &cfg.save_dir {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            std::fs::create_dir_all(dir)?;
            let latest_path = dir.join("latest_ema.safetensors");
            save_safetensors_atomic(ema_w, &latest_path, cfg.save_dtype, false)?;
            if need_tail {
                let tail_path = dir.join(format!("tail_epoch_{:04}.safetensors", epoch_idx + 1));
                save_safetensors_atomic(ema_w, &tail_path, cfg.save_dtype, false)?;
                if !tail_checkpoints_saved.contains(&tail_path) {
                    tail_checkpoints_saved.push(tail_path);
                }
                cap_saved_tail_checkpoints(&mut tail_checkpoints_saved, cfg.max_tail_checkpoints);
            }
            let need_ckpt = cfg.checkpoint_interval > 0
                && ((epoch_idx + 1) % cfg.checkpoint_interval == 0
                    || need_magnet
                    || epoch_idx + 1 == cfg.epochs);
            if need_ckpt {
                save_rl_checkpoint(
                    dir,
                    "train-v1-ppo",
                    &trainer,
                    Some(ema_w),
                    &ref_anchor_eng,
                    fixed_eval_anchor_eng.as_deref(),
                    &league,
                    epoch_idx + 1,
                    total_games,
                    total_rl_steps,
                    magnet_updates,
                    magnet_updates_rejected,
                    false,
                    entered_tail_logged,
                    tot_secs,
                    &tail_checkpoints_saved,
                    initial_metrics,
                    final_metrics,
                )?;
            }
        }

        let gps = (stats.games_completed as f64) / ep_secs;
        eprintln!(
            "[train-v1-ppo] ep {}/{} | {:.1} games/s | lr {:.2e} | pol {:.4} | val {:.4} | kl {:.4} | ent {:.3} | clip {:.1}% | elo {:.1}{} | {:.1}s (ETA {:.0}s)",
            epoch_idx + 1,
            cfg.epochs,
            gps,
            cur_lr,
            final_metrics.policy_loss,
            final_metrics.value_loss,
            final_metrics.kl_div,
            final_metrics.policy_entropy,
            final_metrics.clip_fraction * 100.0,
            league.learner_elo(),
            magnet_status,
            ep_secs,
            eta_sec
        );
        telemetry.log(
            TelemetryRecord::Train {
                step: total_rl_steps,
                epoch: Some(epoch_idx + 1),
                total_target: Some(cfg.epochs),
                elapsed_sec: tot_secs,
                eta_sec: Some(eta_sec),
                lr: cur_lr,
                throughput: gps,
                total_games: Some(total_games),
                policy_loss: final_metrics.policy_loss,
                value_loss: final_metrics.value_loss,
                oracle_value_loss: None,
                table_value_loss: None,
                hl_gauss_loss: None,
                aux_or_adv_loss: None,
                kl_div: Some(final_metrics.kl_div),
                policy_entropy: Some(final_metrics.policy_entropy),
                clip_fraction: Some(final_metrics.clip_fraction),
                grad_norm: final_metrics.grad_norm,
                critic_grad_norm: None,
                top1_acc: None,
                val_policy_loss: None,
                learner_elo: Some(league.learner_elo()),
                in_warmup: false,
            },
            1,
        )?;

        if need_eval && let Some(ref anchor_eng) = fixed_eval_anchor_eng {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let cand_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_w.clone(),
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            let cand_q = use_queues
                .then(|| BatchInferenceQueue::new(Arc::clone(&cand_eng), queue_max_b, 150));
            let cand_cli = match &cand_q {
                Some(q) => q.client(),
                None => BatchClient::direct(Arc::clone(&cand_eng)),
            };
            let base_cli = match &fixed_eval_queue {
                Some(q) => q.client(),
                None => BatchClient::direct(Arc::clone(anchor_eng)),
            };
            let dup_cfg = DuplicateConfig {
                num_wall_sets: cfg.eval_wall_sets,
                ruleset: RulesetConfig::tenhou_hanchan(),
                base_seed: cfg.seed ^ 0xE7A1_2026_5EED,
                gating: InferenceGatingConfig::default(),
                ..DuplicateConfig::default()
            };
            let rep = evaluate_duplicate_4seat_distributed(
                &cand_cli,
                &base_cli,
                &dup_cfg,
                coordinator.as_ref(),
            );
            let dan = estimate_tenhou_phoenix_stable_dan(rep.rank_rates);
            eprintln!(
                "[train-v1-ppo-eval] ep {}/{} | Tenhou 7d = {:+.2} ± {:.2} pt ({:.2} dan) | rank {:.4} | win/deal/call/riichi = {:.1}%/{:.1}%/{:.1}%/{:.1}%",
                epoch_idx + 1,
                cfg.epochs,
                rep.tenhou_7dan_pt_ev,
                1.96 * rep.paired_se_tenhou_7dan_pt,
                dan,
                rep.mean_rank,
                rep.challenger_stats.win_rate * 100.0,
                rep.challenger_stats.deal_in_rate * 100.0,
                rep.challenger_stats.call_rate * 100.0,
                rep.challenger_stats.riichi_rate * 100.0,
            );
            telemetry.log(
                TelemetryRecord::from_duplicate_report(
                    total_rl_steps,
                    epoch_idx + 1,
                    elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                    "tenhou-hanchan",
                    &rep,
                ),
                1,
            )?;
        }
    }

    telemetry.flush_html()?;

    let final_ema = trainer.export_ema_weights();
    save_safetensors_atomic(&final_ema, &cfg.output_path, cfg.save_dtype, false)?;

    Ok(V1PpoReport {
        epochs_completed: start_epoch.max(cfg.epochs),
        total_games,
        total_rl_steps,
        magnet_updates,
        magnet_updates_rejected,
        final_learner_elo: league.learner_elo(),
        initial_metrics,
        final_metrics,
        tail_checkpoints_saved,
        output_path: cfg.output_path.clone(),
    })
}
