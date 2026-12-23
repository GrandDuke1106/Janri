//! `Janri v1` Stage 2/3 Foundation Supervised Learning (`v1_sl`) on `.jshard` GRP records.

use crate::checkpoint::{save_step_checkpoint, try_load_step_checkpoint};
use crate::optim::CosineLrSchedule;
use crate::shard::{
    DEFAULT_STREAM_BUFFER_RECORDS, S3_PERMUTATIONS, ShardReader, ShardRecord,
    StreamingShardSampler, apply_suit_augmentation_to_record, discover_jshard_files,
    save_safetensors_atomic,
};
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use anyhow::{Context, Result, bail};
use janri_core::{LegalActionMask, NUM_ACTIONS, RankWeights};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, OptimGroupConfig,
    SafetensorsDtype, SlBatch, SlStepMetrics, TrainEngine,
};
use janri_obs::{NUM_TILE_TOKENS, PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_FLOATS};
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

const fn default_sl_val_interval() -> usize {
    2_500
}

const fn default_sl_val_max_records() -> usize {
    32_768
}

const fn default_step_checkpoint_interval() -> usize {
    2_000
}

fn default_cuda_devices() -> Vec<usize> {
    vec![0]
}

/// Configuration for `Janri v1` Foundation Supervised Learning (`run_v1_sl`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1SlConfig {
    pub shard_paths: Vec<PathBuf>,
    pub val_shard_paths: Vec<PathBuf>,
    pub model_config: ModelConfig,
    pub batch_size: usize,
    #[serde(default = "default_stream_buffer_records")]
    pub stream_buffer_records: usize,
    pub peak_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub max_steps: usize,
    pub weight_decay: f32,
    pub ema_decay: f32,
    pub wait_pos_weight: f32,
    pub value_loss_coef: f32,
    pub wait_loss_coef: f32,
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
    pub init_weights: Option<PathBuf>,
    /// Periodic holdout validation interval in steps during training (`2500` default; `0` = evaluate only at end).
    #[serde(default = "default_sl_val_interval")]
    pub val_interval: usize,
    /// Maximum validation records evaluated during periodic mid-training checks (`32768` default; `0` = full validation set).
    #[serde(default = "default_sl_val_max_records")]
    pub val_max_records: usize,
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

impl Default for V1SlConfig {
    fn default() -> Self {
        Self {
            shard_paths: Vec::new(),
            val_shard_paths: Vec::new(),
            model_config: ModelConfig::v1_default(),
            batch_size: 1024,
            stream_buffer_records: DEFAULT_STREAM_BUFFER_RECORDS,
            peak_lr: 6e-4,
            min_lr: 6e-5,
            warmup_steps: 500,
            max_steps: 20_000,
            weight_decay: 0.05,
            ema_decay: 0.9998,
            wait_pos_weight: 6.0,
            value_loss_coef: 1.0,
            wait_loss_coef: 0.5,
            max_grad_norm: 1.0,
            suit_augment: true,
            use_cuda: false,
            cuda_devices: vec![0],
            use_bf16: false,
            allow_pure_cpu_smoke: false,
            seed: 42,
            save_dtype: SafetensorsDtype::F32,
            init_weights: None,
            val_interval: 2_500,
            val_max_records: 32_768,
            checkpoint_interval: 2_000,
            resume: false,
            save_dir: None,
            output_path: PathBuf::from("janri_v1_sl.safetensors"),
        }
    }
}

/// Summary report emitted by [`run_v1_sl`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V1SlReport {
    pub records_loaded: usize,
    pub val_records_loaded: usize,
    pub steps_completed: usize,
    pub initial_metrics: SlStepMetrics,
    pub final_metrics: SlStepMetrics,
    pub val_policy_nll: Option<f32>,
    pub val_value_mse: Option<f32>,
    pub output_path: PathBuf,
}

/// Stream-evaluate holdout `.jshard` validation policy NLL and 4-rank zero-sum value MSE on EMA weights
/// in 256-record chunks without loading all validation shards into RAM.
fn evaluate_sl_validation_streaming(
    weights: &JanriWeights,
    val_shard_paths: &[PathBuf],
    use_cuda: bool,
    cuda_devices: &[usize],
    use_bf16: bool,
    max_records: usize,
) -> Result<(usize, Option<f32>, Option<f32>)> {
    if val_shard_paths.is_empty() {
        return Ok((0, None, None));
    }
    let val_files = discover_jshard_files(val_shard_paths)?;
    if val_files.is_empty() {
        return Ok((0, None, None));
    }

    let eng = InferenceEngine::from_weights_on_devices(
        weights.clone(),
        use_cuda,
        cuda_devices,
        use_bf16,
    )?;
    let mut sum_nll = 0.0f64;
    let mut sum_mse = 0.0f64;
    let mut total_val = 0usize;
    let chunk_sz = 256usize;
    let mut chunk: Vec<ShardRecord> = Vec::with_capacity(chunk_sz);

    let eval_chunk =
        |eng: &InferenceEngine, chunk: &[ShardRecord], sum_nll: &mut f64, sum_mse: &mut f64| {
            let pubs: Vec<_> = chunk.iter().map(|r| r.pub_obs.clone()).collect();
            let masks: Vec<_> = chunk
                .iter()
                .map(|r| LegalActionMask(r.legal_mask))
                .collect();
            let rws = vec![RankWeights::TENHOU; chunk.len()];
            let outs =
                eng.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
            for (rec, out) in chunk.iter().zip(outs.iter()) {
                let act = (rec.chosen_action as usize).min(NUM_ACTIONS - 1);
                let lp = out.masked_log_probs[act];
                *sum_nll += if lp.is_finite() { -(lp as f64) } else { 20.0 };
                let mut mse = 0.0f64;
                for r in 0..4 {
                    let d = (out.v_dp[r] - rec.grp_v_dp[r]) as f64;
                    mse += 0.25 * d * d;
                }
                *sum_mse += mse;
            }
        };

    'file_loop: for vf in &val_files {
        let mut rdr = ShardReader::open(vf)?;
        while let Some(rec) = rdr.read_next()? {
            total_val += 1;
            chunk.push(rec);
            if chunk.len() >= chunk_sz {
                eval_chunk(&eng, &chunk, &mut sum_nll, &mut sum_mse);
                chunk.clear();
            }
            if max_records > 0 && total_val >= max_records {
                break 'file_loop;
            }
        }
    }
    if !chunk.is_empty() {
        eval_chunk(&eng, &chunk, &mut sum_nll, &mut sum_mse);
    }
    if total_val == 0 {
        return Ok((0, None, None));
    }
    let inv_n = 1.0 / (total_val as f64);
    Ok((
        total_val,
        Some((sum_nll * inv_n) as f32),
        Some((sum_mse * inv_n) as f32),
    ))
}

type SlRecordRef = (Arc<Vec<ShardRecord>>, usize, Option<[usize; 3]>);

fn pack_sl_batch_parallel(specs: &[SlRecordRef]) -> SlBatch {
    let b = specs.len();
    let dw = RankWeights::TENHOU.delta_from_tenhou();
    let mut pub_sp = vec![0.0f32; b * PUBLIC_SPATIAL_FLOATS];
    let mut pub_gl = vec![0.0f32; b * PUBLIC_GLOBAL_DIM];
    let mut delta_w = vec![0.0f32; b * 4];
    let mut legal_masks = vec![0u64; b];
    let mut target_policy = vec![0.0f32; b * NUM_ACTIONS];
    let mut target_v_dp = vec![0.0f32; b * 4];
    let mut target_wait = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];
    let mut target_owns = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];

    pub_sp
        .par_chunks_mut(PUBLIC_SPATIAL_FLOATS)
        .zip(pub_gl.par_chunks_mut(PUBLIC_GLOBAL_DIM))
        .zip(delta_w.par_chunks_mut(4))
        .zip(legal_masks.par_iter_mut())
        .zip(target_policy.par_chunks_mut(NUM_ACTIONS))
        .zip(target_v_dp.par_chunks_mut(4))
        .zip(target_wait.par_chunks_mut(3 * NUM_TILE_TOKENS))
        .zip(target_owns.par_chunks_mut(3 * NUM_TILE_TOKENS))
        .zip(specs.par_iter())
        .for_each(
            |(
                (
                    ((((((dst_sp, dst_gl), dst_dw), dst_mask), dst_pol), dst_vdp), dst_wait),
                    dst_owns,
                ),
                (chunk_arc, idx, perm_opt),
            )| {
                let base_rec = &chunk_arc[*idx];
                let rec = match perm_opt {
                    Some(perm) if *perm != [0, 1, 2] => {
                        std::borrow::Cow::Owned(apply_suit_augmentation_to_record(base_rec, *perm))
                    }
                    _ => std::borrow::Cow::Borrowed(base_rec),
                };
                let t_pi = rec.one_hot_target_policy();
                let t_wait = rec.decode_opp_active_wait();
                let t_owns = rec.decode_opp_owns_tile();
                dst_sp.copy_from_slice(&rec.pub_obs.spatial);
                dst_gl.copy_from_slice(&rec.pub_obs.global);
                dst_dw.copy_from_slice(&dw);
                *dst_mask = rec.legal_mask;
                dst_pol.copy_from_slice(&t_pi);
                dst_vdp.copy_from_slice(&rec.grp_v_dp);
                for (r, row) in t_wait.iter().enumerate() {
                    dst_wait[r * NUM_TILE_TOKENS..(r + 1) * NUM_TILE_TOKENS].copy_from_slice(row);
                }
                for (r, row) in t_owns.iter().enumerate() {
                    dst_owns[r * NUM_TILE_TOKENS..(r + 1) * NUM_TILE_TOKENS].copy_from_slice(row);
                }
            },
        );

    SlBatch {
        batch_size: b,
        pub_sp,
        pub_gl,
        delta_w,
        legal_masks,
        target_policy,
        target_v_dp,
        target_wait,
        target_owns: Some(target_owns),
    }
}

fn zero_adv_head_outputs(weights: &mut JanriWeights) {
    for name in [
        "adv.tile_fc2.weight",
        "adv.tile_fc2.bias",
        "adv.aka_bias",
        "adv.special_fc2.weight",
        "adv.special_fc2.bias",
    ] {
        if let Some(pt) = weights.get_mut(name) {
            pt.data.fill(0.0);
        }
    }
}

/// Run `Janri v1` Foundation Supervised Learning over bounded-RAM streaming `.jshard` chunks,
/// updating EMA (`0.9998`) in-device without per-step GPU->CPU weight copies and saving the EMA checkpoint.
pub fn run_v1_sl(cfg: &V1SlConfig) -> Result<V1SlReport> {
    if cfg.max_steps == 0 {
        bail!("V1SlConfig::max_steps must be >= 1");
    }

    let loaded_resume = if cfg.resume {
        let Some(dir) = &cfg.save_dir else {
            bail!("--resume requires --save-dir to locate resume checkpoints");
        };
        try_load_step_checkpoint::<SlStepMetrics>(dir)?
    } else {
        None
    };

    let mut start_step = 0usize;
    let mut elapsed_offset = 0.0f64;
    let mut initial_metrics = SlStepMetrics::default();
    let mut final_metrics = SlStepMetrics::default();

    let mut init_w = if let Some(ref ckpt) = loaded_resume {
        start_step = ckpt.meta.completed_steps;
        elapsed_offset = ckpt.meta.elapsed_sec_offset;
        initial_metrics = ckpt.meta.initial_metrics;
        final_metrics = ckpt.meta.final_metrics;
        eprintln!(
            "[train-v1-sl] resumed from step {}/{} ({:.1}s prior elapsed)",
            start_step, cfg.max_steps, elapsed_offset
        );
        ckpt.master_weights.clone()
    } else {
        match &cfg.init_weights {
            Some(path) => JanriWeights::load_safetensors(path)?,
            None => {
                let mut mc = cfg.model_config.clone();
                mc.wait_pos_weight = cfg.wait_pos_weight;
                let mut w = JanriWeights::init(mc, cfg.seed);
                zero_adv_head_outputs(&mut w);
                w
            }
        }
    };
    init_w.config.wait_pos_weight = cfg.wait_pos_weight;

    let eff_stream_buf =
        if cfg.use_cuda && cfg.stream_buffer_records == DEFAULT_STREAM_BUFFER_RECORDS {
            131_072
        } else {
            cfg.stream_buffer_records
        };
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ 0x5151_2026 ^ (start_step as u64));
    let mut sampler = StreamingShardSampler::new(&cfg.shard_paths, eff_stream_buf, &mut rng)?;
    let total_records = sampler.total_records();

    let mut optim_cfg = OptimGroupConfig::foundation_sl();
    optim_cfg.backbone_policy_wd_2d = cfg.weight_decay as f64;
    optim_cfg.critic_wd_2d = cfg.weight_decay as f64;

    let eff_devs: &[usize] = if cfg.cuda_devices.is_empty() {
        &[0]
    } else {
        &cfg.cuda_devices
    };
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

    let t_start = Instant::now();
    let log_every = (cfg.max_steps / 200).clamp(1, 50);
    let ckpt_every = 500usize;
    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("v1_sl");
    let mut telemetry = TelemetryLogger::open_or_resume(
        resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path),
        run_name,
        "train-v1-sl",
        cfg.max_steps,
        (start_step > 0).then_some(start_step),
    )?;

    let rem_steps = cfg.max_steps.saturating_sub(start_step);
    let suit_augment = cfg.suit_augment;
    let (batch_tx, batch_rx) = crossbeam_channel::bounded::<Result<SlBatch>>(2);
    let batcher_handle = std::thread::Builder::new()
        .name("janri-sl-batcher".to_string())
        .stack_size(16 * 1024 * 1024)
        .spawn(move || {
            let mut specs: Vec<SlRecordRef> = Vec::with_capacity(eff_batch);
            for _ in 0..rem_steps {
                specs.clear();
                let mut step_err: Option<anyhow::Error> = None;
                for _ in 0..eff_batch {
                    let perm_opt = suit_augment.then(|| S3_PERMUTATIONS[rng.random_range(0..6)]);
                    match sampler.next_record_handle(&mut rng) {
                        Ok((buf_arc, idx)) => specs.push((buf_arc, idx, perm_opt)),
                        Err(e) => {
                            step_err = Some(e);
                            break;
                        }
                    }
                }
                if let Some(e) = step_err {
                    let _ = batch_tx.send(Err(e));
                    break;
                }
                let batch = pack_sl_batch_parallel(&specs);
                if batch_tx.send(Ok(batch)).is_err() {
                    break;
                }
            }
        })
        .expect("failed to spawn janri-sl-batcher thread");

    let mut latest_val_nll: Option<f32> = None;
    let mut best_val_nll: f32 = f32::INFINITY;

    for step in start_step..cfg.max_steps {
        let batch = batch_rx
            .recv()
            .context("SL minibatch producer disconnected unexpectedly")??;

        let lr = lr_sched.lr_at(step);
        let eff_ema = if cfg.init_weights.is_none() {
            cfg.ema_decay
                .min((1.0 + step as f32) / (10.0 + step as f32))
        } else {
            cfg.ema_decay
        };
        let metrics = trainer.train_sl_step(
            &batch,
            cfg.value_loss_coef,
            cfg.wait_loss_coef,
            lr,
            cfg.max_grad_norm,
            eff_ema,
        );
        if step == 0 {
            initial_metrics = metrics;
        }
        final_metrics = metrics;

        let need_periodic_val = !cfg.val_shard_paths.is_empty()
            && cfg.val_interval > 0
            && (step + 1) % cfg.val_interval == 0
            && step + 1 < cfg.max_steps;
        let need_latest_ckpt =
            cfg.save_dir.is_some() && ((step + 1) % ckpt_every == 0 || step + 1 == cfg.max_steps);
        let need_resume_ckpt = cfg.save_dir.is_some()
            && cfg.checkpoint_interval > 0
            && ((step + 1) % cfg.checkpoint_interval == 0 || step + 1 == cfg.max_steps);

        let snap_ema = (need_periodic_val || need_latest_ckpt || need_resume_ckpt)
            .then(|| trainer.export_ema_weights());

        if need_periodic_val && let Some(ref ema_w) = snap_ema {
            let (v_cnt, v_nll, v_mse) = evaluate_sl_validation_streaming(
                ema_w,
                &cfg.val_shard_paths,
                cfg.use_cuda,
                eff_devs,
                cfg.use_bf16,
                cfg.val_max_records,
            )?;
            if v_cnt > 0 {
                latest_val_nll = v_nll;
                if let Some(vn) = v_nll
                    && vn < best_val_nll
                {
                    best_val_nll = vn;
                    if let Some(dir) = &cfg.save_dir {
                        let best_path = dir.join("best_val_ema.safetensors");
                        save_safetensors_atomic(ema_w, &best_path, cfg.save_dtype, false)?;
                    }
                }
                eprintln!(
                    "[train-v1-sl val] step {}/{} | val_records {} | val_pol_nll {:.4} (best {:.4}) | val_val_mse {:.4}",
                    step + 1,
                    cfg.max_steps,
                    v_cnt,
                    v_nll.unwrap_or(0.0),
                    best_val_nll,
                    v_mse.unwrap_or(0.0)
                );
            }
        }

        let session_elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
        let total_elapsed = elapsed_offset + session_elapsed;
        let session_steps = (step + 1) - start_step;

        if step == start_step
            || (step + 1) % log_every == 0
            || need_periodic_val
            || step + 1 == cfg.max_steps
        {
            let sps = ((session_steps * eff_batch) as f64) / session_elapsed;
            let eta_sec =
                session_elapsed * ((cfg.max_steps - (step + 1)) as f64) / (session_steps as f64);
            eprintln!(
                "[train-v1-sl] step {}/{} | {:.0} samples/s | lr {:.2e} | pol {:.4} | val {:.4} | wait {:.4} | top1 {:.1}% | gnorm {:.3} | {:.1}s (ETA {:.0}s)",
                step + 1,
                cfg.max_steps,
                sps,
                lr,
                metrics.policy_loss,
                metrics.value_loss,
                metrics.wait_loss,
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
                    policy_loss: metrics.policy_loss,
                    value_loss: metrics.value_loss,
                    oracle_value_loss: None,
                    table_value_loss: None,
                    hl_gauss_loss: None,
                    aux_or_adv_loss: Some(metrics.wait_loss),
                    kl_div: None,
                    policy_entropy: None,
                    clip_fraction: None,
                    grad_norm: metrics.grad_norm,
                    critic_grad_norm: None,
                    top1_acc: Some(metrics.top1_acc),
                    val_policy_loss: latest_val_nll,
                    learner_elo: None,
                    in_warmup: false,
                },
                4,
            )?;
        }

        if let Some(dir) = &cfg.save_dir
            && let Some(ref ema_w) = snap_ema
        {
            if need_latest_ckpt {
                let latest_path = dir.join("latest_ema.safetensors");
                save_safetensors_atomic(ema_w, &latest_path, cfg.save_dtype, false)?;
            }
            if need_resume_ckpt {
                save_step_checkpoint(
                    dir,
                    "train-v1-sl",
                    &trainer,
                    Some(ema_w),
                    step + 1,
                    total_elapsed,
                    initial_metrics,
                    final_metrics,
                )?;
            }
        }
    }

    drop(batch_rx);
    let _ = batcher_handle.join();

    let ema_weights = trainer.export_ema_weights();
    save_safetensors_atomic(&ema_weights, &cfg.output_path, cfg.save_dtype, false)?;

    let (val_records_loaded, val_policy_nll, val_value_mse) = evaluate_sl_validation_streaming(
        &ema_weights,
        &cfg.val_shard_paths,
        cfg.use_cuda,
        eff_devs,
        cfg.use_bf16,
        0,
    )?;
    if val_records_loaded > 0 {
        if let Some(vn) = val_policy_nll
            && vn < best_val_nll
            && let Some(dir) = &cfg.save_dir
        {
            std::fs::create_dir_all(dir)?;
            let best_path = dir.join("best_val_ema.safetensors");
            save_safetensors_atomic(&ema_weights, &best_path, cfg.save_dtype, false)?;
        }
        let session_elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
        let total_elapsed = elapsed_offset + session_elapsed;
        let session_steps = cfg.max_steps.saturating_sub(start_step).max(1);
        let sps = ((session_steps * eff_batch) as f64) / session_elapsed;
        telemetry.log(
            TelemetryRecord::Train {
                step: cfg.max_steps,
                epoch: None,
                total_target: Some(cfg.max_steps),
                elapsed_sec: total_elapsed,
                eta_sec: Some(0.0),
                lr: lr_sched.lr_at(cfg.max_steps.saturating_sub(1)),
                throughput: sps,
                total_games: None,
                policy_loss: final_metrics.policy_loss,
                value_loss: final_metrics.value_loss,
                oracle_value_loss: None,
                table_value_loss: None,
                hl_gauss_loss: None,
                aux_or_adv_loss: Some(final_metrics.wait_loss),
                kl_div: None,
                policy_entropy: None,
                clip_fraction: None,
                grad_norm: final_metrics.grad_norm,
                critic_grad_norm: None,
                top1_acc: Some(final_metrics.top1_acc),
                val_policy_loss: val_policy_nll,
                learner_elo: None,
                in_warmup: false,
            },
            1,
        )?;
    }
    telemetry.flush_html()?;

    Ok(V1SlReport {
        records_loaded: total_records,
        val_records_loaded,
        steps_completed: cfg.max_steps,
        initial_metrics,
        final_metrics,
        val_policy_nll,
        val_value_mse,
        output_path: cfg.output_path.clone(),
    })
}
