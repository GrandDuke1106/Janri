//! `Janri v1` Stage 4 Offline MPO (`beta_mpo = 4.0`) & Empirical-Bayes `AdvHead` Calibration (`lambda_shrink = 4e-4`).

use crate::checkpoint::{save_step_checkpoint, try_load_step_checkpoint};
use crate::optim::CosineLrSchedule;
use crate::shard::{
    DEFAULT_STREAM_BUFFER_RECORDS, S3_PERMUTATIONS, ShardRecord, StreamingShardSampler,
    apply_suit_augmentation_to_record, save_safetensors_atomic,
};
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use anyhow::{Result, bail};
use janri_core::{LegalActionMask, RankWeights};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, MpoBatch, MpoStepMetrics,
    OptimGroupConfig, SafetensorsDtype, TrainEngine,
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

const fn default_stream_buffer_records() -> usize {
    DEFAULT_STREAM_BUFFER_RECORDS
}

const fn default_mpo_llrd_decay() -> f64 {
    0.88
}

const fn default_mpo_wd_critic() -> f64 {
    1e-4
}

const fn default_step_checkpoint_interval() -> usize {
    2_000
}

fn default_cuda_devices() -> Vec<usize> {
    vec![0]
}

/// Configuration for `Janri v1` Offline MPO & Empirical-Bayes `AdvHead` calibration (`run_v1_mpo`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1MpoConfig {
    pub shard_paths: Vec<PathBuf>,
    pub sl_anchor_path: PathBuf,
    pub beta_mpo: f32,
    pub lambda_shrink: f32,
    pub batch_size: usize,
    #[serde(default = "default_stream_buffer_records")]
    pub stream_buffer_records: usize,
    pub peak_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub max_steps: usize,
    #[serde(default = "default_mpo_llrd_decay")]
    pub llrd_decay: f64,
    #[serde(default)]
    pub wd_backbone: f64,
    #[serde(default = "default_mpo_wd_critic")]
    pub wd_critic: f64,
    pub ema_decay: f32,
    pub max_grad_norm: f32,
    pub suit_augment: bool,
    pub use_cuda: bool,
    /// Target CUDA device indices (`[0]` single-GPU default; `[0, 1, ...]` single-node multi-GPU data-parallel).
    #[serde(default = "default_cuda_devices")]
    pub cuda_devices: Vec<usize>,
    pub use_bf16: bool,
    pub allow_pure_cpu_smoke: bool,
    pub seed: u64,
    #[serde(default = "default_f32_dtype")]
    pub save_dtype: SafetensorsDtype,
    /// Save full `--resume` bundle (`master + ema + AdamW moments`) every N steps when `save_dir` is set (`2000` default; `0` = disabled).
    #[serde(default = "default_step_checkpoint_interval")]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<save_dir>/resume/step_resume.json` if present.
    #[serde(default)]
    pub resume: bool,
    #[serde(default)]
    pub save_dir: Option<PathBuf>,
    pub output_path: PathBuf,
}

impl Default for V1MpoConfig {
    fn default() -> Self {
        Self {
            shard_paths: Vec::new(),
            sl_anchor_path: PathBuf::from("janri_v1_sl.safetensors"),
            beta_mpo: 4.0,
            lambda_shrink: 4e-4,
            batch_size: 1024,
            stream_buffer_records: DEFAULT_STREAM_BUFFER_RECORDS,
            peak_lr: 1.5e-4,
            min_lr: 3e-5,
            warmup_steps: 250,
            max_steps: 10_000,
            llrd_decay: 0.88,
            wd_backbone: 0.0,
            wd_critic: 1e-4,
            ema_decay: 0.9995,
            max_grad_norm: 1.0,
            suit_augment: true,
            use_cuda: false,
            cuda_devices: vec![0],
            use_bf16: false,
            allow_pure_cpu_smoke: false,
            seed: 1042,
            save_dtype: SafetensorsDtype::F32,
            checkpoint_interval: 2_000,
            resume: false,
            save_dir: None,
            output_path: PathBuf::from("janri_v1_offline.safetensors"),
        }
    }
}

/// Summary report emitted by [`run_v1_mpo`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1MpoReport {
    pub records_loaded: usize,
    pub steps_completed: usize,
    pub initial_metrics: MpoStepMetrics,
    pub final_metrics: MpoStepMetrics,
    pub output_path: PathBuf,
}

#[inline]
fn dot4(w: [f32; 4], v: [f32; 4]) -> f32 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
}

/// Run `Janri v1` Offline MPO against frozen SL anchor `sl_anchor_path` over bounded-RAM streaming `.jshard`
/// chunks, updating EMA in-device and saving `janri_v1_offline.safetensors`.
pub fn run_v1_mpo(cfg: &V1MpoConfig) -> Result<V1MpoReport> {
    if cfg.max_steps == 0 {
        bail!("V1MpoConfig::max_steps must be >= 1");
    }

    let loaded_resume = if cfg.resume {
        let Some(dir) = &cfg.save_dir else {
            bail!("--resume requires --save-dir to locate resume checkpoints");
        };
        try_load_step_checkpoint::<MpoStepMetrics>(dir)?
    } else {
        None
    };

    let mut start_step = 0usize;
    let mut elapsed_offset = 0.0f64;
    let mut initial_metrics = MpoStepMetrics::default();
    let mut final_metrics = MpoStepMetrics::default();

    let mut sl_anchor_w = JanriWeights::load_safetensors(&cfg.sl_anchor_path)?;
    sl_anchor_w.config.eb_lambda_shrink = cfg.lambda_shrink;

    let eff_devs: &[usize] = if cfg.cuda_devices.is_empty() {
        &[0]
    } else {
        &cfg.cuda_devices
    };

    // Frozen SL anchor `InferenceEngine` evaluating batched `prior_log_probs` and `v_dp` baseline (sharded across `eff_devs`).
    let sl_anchor = InferenceEngine::from_weights_on_devices(
        sl_anchor_w.clone(),
        cfg.use_cuda,
        eff_devs,
        cfg.use_bf16,
    )?;

    let mut init_w = if let Some(ref ckpt) = loaded_resume {
        start_step = ckpt.meta.completed_steps;
        elapsed_offset = ckpt.meta.elapsed_sec_offset;
        initial_metrics = ckpt.meta.initial_metrics;
        final_metrics = ckpt.meta.final_metrics;
        eprintln!(
            "[train-v1-mpo] resumed from step {}/{} ({:.1}s prior elapsed)",
            start_step, cfg.max_steps, elapsed_offset
        );
        ckpt.master_weights.clone()
    } else {
        sl_anchor_w
    };
    init_w.config.eb_lambda_shrink = cfg.lambda_shrink;

    let eff_stream_buf =
        if cfg.use_cuda && cfg.stream_buffer_records == DEFAULT_STREAM_BUFFER_RECORDS {
            131_072
        } else {
            cfg.stream_buffer_records
        };
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x4D50_4F34 ^ (start_step as u64));
    let mut sampler = StreamingShardSampler::new(&cfg.shard_paths, eff_stream_buf, &mut rng)?;
    let total_records = sampler.total_records();

    let mut optim_cfg = OptimGroupConfig::offline_mpo();
    optim_cfg.llrd_decay = cfg.llrd_decay;
    optim_cfg.backbone_policy_wd_2d = cfg.wd_backbone;
    optim_cfg.critic_wd_2d = cfg.wd_critic;

    let trainer = TrainEngine::new_on_devices(
        &init_w,
        optim_cfg,
        cfg.use_cuda,
        eff_devs,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref ckpt) = loaded_resume {
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
    }

    let eff_warmup = cfg.warmup_steps.min(cfg.max_steps / 4);
    let lr_sched = CosineLrSchedule::new(cfg.peak_lr, cfg.min_lr, eff_warmup, cfg.max_steps);
    let eff_batch = cfg.batch_size.max(1).min(total_records);
    let mut batch = MpoBatch::with_capacity(eff_batch);

    let mut obs_buf = Vec::with_capacity(eff_batch);
    let mut mask_buf = Vec::with_capacity(eff_batch);
    let rw_buf = vec![RankWeights::TENHOU; eff_batch];
    type MpoSampleRef = (Arc<Vec<ShardRecord>>, usize, Option<[usize; 3]>);
    let mut specs: Vec<MpoSampleRef> = Vec::with_capacity(eff_batch);

    let t_start = Instant::now();
    let log_every = (cfg.max_steps / 200).clamp(1, 50);
    let ckpt_every = 500usize;
    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("v1_mpo");
    let mut telemetry = TelemetryLogger::open_or_resume(
        resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path),
        run_name,
        "train-v1-mpo",
        cfg.max_steps,
        (start_step > 0).then_some(start_step),
    )?;

    for step in start_step..cfg.max_steps {
        batch.clear();
        obs_buf.clear();
        mask_buf.clear();
        specs.clear();

        for _ in 0..eff_batch {
            let perm_opt = cfg
                .suit_augment
                .then(|| S3_PERMUTATIONS[rng.random_range(0..6)]);
            let (buf_arc, idx) = sampler.next_record_handle(&mut rng)?;
            specs.push((buf_arc, idx, perm_opt));
        }

        let sampled_recs: Vec<ShardRecord> = specs
            .par_iter()
            .map(|(buf_arc, idx, perm_opt)| {
                let base_rec = &buf_arc[*idx];
                match perm_opt {
                    Some(perm) if *perm != [0, 1, 2] => {
                        apply_suit_augmentation_to_record(base_rec, *perm)
                    }
                    _ => base_rec.clone(),
                }
            })
            .collect();

        for rec in &sampled_recs {
            obs_buf.push(rec.pub_obs.clone());
            mask_buf.push(LegalActionMask(rec.legal_mask));
        }

        let prior_outs = sl_anchor.forward_batch(
            &obs_buf,
            None,
            &mask_buf,
            &rw_buf[..eff_batch],
            InferenceGatingConfig::default(),
        );

        for (rec, prior_out) in sampled_recs.iter().zip(prior_outs.iter()) {
            let target_adv = dot4(RankWeights::TENHOU.0, rec.grp_v_dp)
                - dot4(RankWeights::TENHOU.0, prior_out.v_dp);
            batch.push(
                &rec.pub_obs,
                RankWeights::TENHOU,
                LegalActionMask(rec.legal_mask),
                rec.chosen_action as usize,
                target_adv,
                &rec.grp_v_dp,
                &prior_out.masked_log_probs,
            );
        }

        let lr = lr_sched.lr_at(step);
        let metrics =
            trainer.train_mpo_step(&batch, cfg.beta_mpo, lr, cfg.max_grad_norm, cfg.ema_decay);
        if step == 0 {
            initial_metrics = metrics;
        }
        final_metrics = metrics;

        let session_elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
        let total_elapsed = elapsed_offset + session_elapsed;
        let session_steps = (step + 1) - start_step;

        if step == start_step || (step + 1) % log_every == 0 || step + 1 == cfg.max_steps {
            let sps = ((session_steps * eff_batch) as f64) / session_elapsed;
            let eta_sec =
                session_elapsed * ((cfg.max_steps - (step + 1)) as f64) / (session_steps as f64);
            eprintln!(
                "[train-v1-mpo] step {}/{} | {:.0} samples/s | lr {:.2e} | mpo_pol {:.4} | adv {:.4} | val {:.4} | top1 {:.1}% | gnorm {:.3} | {:.1}s (ETA {:.0}s)",
                step + 1,
                cfg.max_steps,
                sps,
                lr,
                metrics.mpo_policy_loss,
                metrics.adv_loss,
                metrics.value_loss,
                metrics.top1_acc * 100.0,
                metrics.grad_norm,
                total_elapsed,
                eta_sec
            );
            telemetry.log(
                TelemetryRecord::Train {
                    step: step + 1,
                    epoch: None,
                    total_target: Some(cfg.max_steps),
                    elapsed_sec: total_elapsed,
                    eta_sec: Some(eta_sec),
                    lr,
                    throughput: sps,
                    total_games: None,
                    policy_loss: metrics.mpo_policy_loss,
                    value_loss: metrics.value_loss,
                    oracle_value_loss: None,
                    table_value_loss: None,
                    hl_gauss_loss: None,
                    aux_or_adv_loss: Some(metrics.adv_loss),
                    kl_div: None,
                    policy_entropy: None,
                    clip_fraction: None,
                    grad_norm: metrics.grad_norm,
                    critic_grad_norm: None,
                    top1_acc: Some(metrics.top1_acc),
                    val_policy_loss: None,
                    learner_elo: None,
                    in_warmup: false,
                },
                4,
            )?;
        }

        let need_latest_ckpt =
            cfg.save_dir.is_some() && ((step + 1) % ckpt_every == 0 || step + 1 == cfg.max_steps);
        let need_resume_ckpt = cfg.save_dir.is_some()
            && cfg.checkpoint_interval > 0
            && ((step + 1) % cfg.checkpoint_interval == 0 || step + 1 == cfg.max_steps);

        if let Some(dir) = &cfg.save_dir
            && (need_latest_ckpt || need_resume_ckpt)
        {
            let snap_ema = trainer.export_ema_weights();
            if need_latest_ckpt {
                let latest_path = dir.join("latest_ema.safetensors");
                save_safetensors_atomic(&snap_ema, &latest_path, cfg.save_dtype, false)?;
            }
            if need_resume_ckpt {
                save_step_checkpoint(
                    dir,
                    "train-v1-mpo",
                    &trainer,
                    Some(&snap_ema),
                    step + 1,
                    total_elapsed,
                    initial_metrics,
                    final_metrics,
                )?;
            }
        }
    }

    telemetry.flush_html()?;
    let ema_weights = trainer.export_ema_weights();
    save_safetensors_atomic(&ema_weights, &cfg.output_path, cfg.save_dtype, false)?;

    Ok(V1MpoReport {
        records_loaded: total_records,
        steps_completed: cfg.max_steps,
        initial_metrics,
        final_metrics,
        output_path: cfg.output_path.clone(),
    })
}
