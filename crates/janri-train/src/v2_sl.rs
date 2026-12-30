//! `Janri v2` Multi-GPU Streaming Sequence Foundation Supervised Learning (`run_v2_sl`):
//! - Streams compact `.jv2shard` verified Tenhou Phoenix Hanchan replays (`< 1.5 GB` peak RAM)
//!   with 1-seat-per-kyoku Horvitz-Thompson sampling (`0%` scoreboard memorization), `$S_3$` `6×`
//!   suit permutation augmentation, and Empirical-Bayes player skill × era recency weighting;
//! - Trains the full 6-layer `$S_3$`-equivariant `FTT` (`W = 128`), `684`-action policy readout,
//!   `pub_value`, `TableValueHead`, `AuxHidden`, and live-policy-centered Dueling `Q_oracle`
//!   simultaneously via `Muon + AdamW` + Per-Block Gradient Checkpointing + `BF16`;
//! - Supports native multi-GPU data-parallel execution (`--cuda-devices 0,1`) and a two-phase
//!   curriculum (`Phase 1` broad weighted Phoenix foundation, then `Phase 2` `70%` modern high-EV
//!   `2019+` `eb_pt >= +1.0` + `30%` broad cosine annealing), selecting the lowest `2026` held-out
//!   validation CE `EMA` checkpoint for `train-v2-vrpo --init-weights`.

use crate::checkpoint::{save_step_checkpoint, try_load_step_checkpoint};
use crate::optim::CosineLrSchedule;
use crate::shard::save_safetensors_atomic;
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use crate::v2_shard::{SampledV2SlKyoku, StreamingV2KyokuSampler, load_fixed_v2_validation_kyokus};
use anyhow::{Result, bail};
use janri_arena::{BatchClient, DuplicateConfig, evaluate_duplicate_4seat};
use janri_core::{NUM_V2_ACTIONS, RulesetConfig};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    OptimGroupConfig, SafetensorsDtype, TrainEngine, V2GlobalDenoms, V2MuonAdamwConfig,
    V2SeqTrainMicroBatch, V2TrainMetrics, V2TrainMode,
};
use janri_obs::{
    NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Precompute exact global denominators `(W_active, N_valid_critic, N_valid_pub_aux, B_table_samples)`
/// across a slice of [`V2SeqTrainMicroBatch`]es on CPU so micro-batch splitting of arbitrary lengths
/// produces equivalent gradients and unbiased metrics regardless of micro-batch boundaries.
pub fn compute_v2_microbatches_global_denoms(mbs: &[V2SeqTrainMicroBatch]) -> V2GlobalDenoms {
    let mut w_active = 0.0f64;
    let mut n_valid = 0.0f64;
    let mut b_table = 0usize;
    for mb in mbs {
        b_table += mb.table_batch_size;
        for (&vf, &af) in mb.valid_frame_mask.iter().zip(mb.actor_active_mask.iter()) {
            if vf > 0.0 {
                n_valid += vf as f64;
                w_active += (vf * af) as f64;
            }
        }
    }
    V2GlobalDenoms {
        w_active: (w_active as f32).max(1e-6),
        n_valid_critic: (n_valid as f32).max(1.0),
        n_valid_pub_aux: (n_valid as f32).max(1.0),
        b_table_samples: (b_table.max(1)) as f32,
    }
}

/// Pack a slice of [`SampledV2SlKyoku`] sequences into a zero-`[BT, 684]`-allocation Sparse Human
/// Sequence SL [`V2SeqTrainMicroBatch`] (`actor_active_mask[i] = w_sl`, whole-table `[4_rel, 5]`
/// `target_g20` rotated via `% P`, and `72`-channel capacity-aware `V2OracleObs`).
pub fn pack_v2_sparse_sl_microbatch(items: &[&SampledV2SlKyoku]) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = items
        .iter()
        .map(|it| it.record.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let aux_stride = 3 * NUM_TILE_TOKENS;

    let mut seq_lens = vec![0i32; b];
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![0.003f32; bt];
    let mut cond6_f32 = vec![0.0f32; b * 6];
    let mut table_obs_f32 = vec![0.0f32; b * TABLE_OBS_DIM];
    let mut terminal_v5 = vec![0.0f32; b * 5];
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640); // NOOP fallback on padded frames
    }
    let mut executed_actions = vec![(NUM_V2_ACTIONS - 1) as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g20 = vec![0.0f32; bt * 20];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];
    let mut aux_wait_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_own_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_danger_targets = vec![0.0f32; bt * aux_stride];
    let mut ending_targets = vec![6i64; b];

    for (bi, item) in items.iter().enumerate() {
        let ky = &item.record;
        let w_sl = item.w_sl.max(0.0);
        let slen = ky.frames.len().min(t_max);
        let p_u8 = if ky
            .frames
            .first()
            .is_some_and(|fr| fr.obs.cont[37][1] == 0.0 && fr.obs.cont[37][0] == 0.0)
            && ky.rank_weights.0[3] == 0.0
            && ky.terminal_g20_rel[3] == [0.0; 5]
        {
            3u8
        } else {
            4u8
        };
        let c6 = ky.cond.cond_in6(p_u8);
        seq_lens[bi] = slen as i32;
        cond6_f32[bi * 6..(bi + 1) * 6].copy_from_slice(&c6);
        table_obs_f32[bi * TABLE_OBS_DIM..(bi + 1) * TABLE_OBS_DIM]
            .copy_from_slice(&ky.start_table_obs);
        terminal_v5[bi * 5..(bi + 1) * 5].copy_from_slice(&ky.terminal_v5);
        ending_targets[bi] = ky.ending_class as i64;

        let mut flat_g20 = [0.0f32; 20];
        for rel in 0..4 {
            flat_g20[rel * 5..(rel + 1) * 5].copy_from_slice(&ky.terminal_g20_rel[rel]);
        }

        for ti in 0..slen {
            let fr = &ky.frames[ti];
            let idx = bi * t_max + ti;
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = idx * cells_stride + ent * V2_MAX_SLOTS;
                cells_i16[c_dst..c_dst + V2_MAX_SLOTS].copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = idx * cont_stride + ent * V2_CONT_DIM;
                cont_f32[f_dst..f_dst + V2_CONT_DIM].copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = ky.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.index() as i64;
            valid_frame_mask[idx] = 1.0;
            actor_active_mask[idx] = if fr.is_actor_inactive() { 0.0 } else { w_sl };
            target_g20[idx * 20..(idx + 1) * 20].copy_from_slice(&flat_g20);

            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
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
        }
    }

    let table_cond6_f32 = cond6_f32.clone();
    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20,
        ora_sp,
        ora_gl,
        aux_wait_targets,
        aux_own_targets,
        aux_danger_targets,
        ending_targets,
        old_probs: Vec::new(),
        old_log_probs: Vec::new(),
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        table_batch_size: b,
        table_obs_f32,
        table_cond6_f32,
        terminal_v5,
    }
}

/// Configuration for `Janri v2` Multi-GPU Sequence Foundation SL (`train-v2-sl`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2SlConfig {
    pub train_shard_paths: Vec<PathBuf>,
    pub val_shard_paths: Vec<PathBuf>,
    pub init_weights_path: Option<PathBuf>,
    pub model_config: ModelConfig,
    /// Number of kyoku sequences per GPU micro-batch forward/backward (`16` default on 24GB/32GB GPUs).
    pub microbatch_kyokus: usize,
    /// Number of micro-batches accumulated per GPU per optimizer step (`2` default; across `2` GPUs => `64` kyokus/step).
    pub grad_accum_per_gpu: usize,
    pub max_steps: usize,
    pub warmup_steps: usize,
    pub peak_muon_lr: f32,
    pub min_muon_lr: f32,
    pub peak_adamw_actor_lr: f32,
    pub peak_adamw_critic_lr: f32,
    pub muon_momentum: f32,
    pub actor_weight_decay: f32,
    pub critic_weight_decay: f32,
    pub q_loss_coef: f32,
    pub aux_loss_coef: f32,
    pub max_grad_norm: f32,
    pub ema_decay: f32,
    pub tail_ema_decay: f32,
    /// Final fraction of `max_steps` (`0.25` default) switching to Phase 2 Modern-Elite `70/30` annealing.
    pub elite_tail_fraction: f32,
    pub elite_mix_prob: f32,
    pub elite_min_year: u16,
    pub elite_min_eb_pt: f32,
    pub suit_augment: bool,
    pub alpha_min: f32,
    pub alpha_max: f32,
    pub val_interval: usize,
    pub max_val_kyokus: usize,
    pub eval_anchor_path: Option<PathBuf>,
    pub eval_interval: usize,
    pub eval_wall_sets: usize,
    pub log_interval: usize,
    pub checkpoint_interval: usize,
    pub resume: bool,
    pub save_dir: Option<PathBuf>,
    pub use_cuda: bool,
    /// CUDA device indices (e.g. `vec![0, 1]` for 2-GPU data-parallel execution).
    pub cuda_devices: Vec<usize>,
    pub use_bf16: bool,
    pub allow_pure_cpu_smoke: bool,
    pub rules: RulesetConfig,
    pub seed: u64,
    pub output_dtype: SafetensorsDtype,
    /// Keep `has_oracle_critic = true` (`false` strip default) so `Q_oracle` transfers into `train-v2-vrpo`.
    pub strip_oracle_critic_on_output: bool,
    pub output_path: PathBuf,
}

impl V2SlConfig {
    /// Default `Janri v2` 3-player Sanma Sequence Foundation SL configuration (`$S_2$` Pin/Sou augmentation).
    pub fn sanma_default() -> Self {
        Self {
            model_config: ModelConfig::v2_sanma_default(),
            rules: RulesetConfig::tenhou_sanma_hanchan(),
            output_path: PathBuf::from("models/janri_v2_sanma_sl.safetensors"),
            ..Self::default()
        }
    }
}

impl Default for V2SlConfig {
    fn default() -> Self {
        Self {
            train_shard_paths: Vec::new(),
            val_shard_paths: Vec::new(),
            init_weights_path: None,
            model_config: ModelConfig::v2_default(),
            microbatch_kyokus: 16,
            grad_accum_per_gpu: 3,
            max_steps: 36_000,
            warmup_steps: 1_000,
            peak_muon_lr: 1.5e-3,
            min_muon_lr: 5.0e-5,
            peak_adamw_actor_lr: 1.5e-3,
            peak_adamw_critic_lr: 1.5e-3,
            muon_momentum: 0.95,
            actor_weight_decay: 0.01,
            critic_weight_decay: 0.01,
            q_loss_coef: 1.0,
            aux_loss_coef: 0.35,
            max_grad_norm: 1.0,
            ema_decay: 0.9992,
            tail_ema_decay: 0.9998,
            elite_tail_fraction: 0.25,
            elite_mix_prob: 0.70,
            elite_min_year: 2019,
            elite_min_eb_pt: 1.0,
            suit_augment: true,
            alpha_min: 0.0010,
            alpha_max: 0.0030,
            val_interval: 1_500,
            max_val_kyokus: 2_048,
            eval_anchor_path: None,
            eval_interval: 9_000,
            eval_wall_sets: 125,
            log_interval: 50,
            checkpoint_interval: 1_500,
            resume: false,
            save_dir: None,
            use_cuda: false,
            cuda_devices: vec![0],
            use_bf16: true,
            allow_pure_cpu_smoke: false,
            rules: RulesetConfig::tenhou_hanchan(),
            seed: 20261219,
            output_dtype: SafetensorsDtype::F32,
            strip_oracle_critic_on_output: false,
            output_path: PathBuf::from("models/janri_v2_sl.safetensors"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2SlReport {
    pub steps_run: usize,
    pub total_kyokus_seen: usize,
    pub num_gpus_used: usize,
    pub initial_metrics: V2TrainMetrics,
    pub final_metrics: V2TrainMetrics,
    pub best_val_policy_loss: Option<f32>,
    pub best_val_top1_acc: Option<f32>,
    pub final_val_policy_loss: Option<f32>,
    pub output_path: PathBuf,
}

/// Compute Stage 1 (`train-v2-sl`) effective EMA decay at 1-based `step`:
/// - When `has_init_weights == true` (warm-starting from an existing V2 checkpoint, e.g. 4P -> 3P Sanma),
///   preserves `cur_ema` immediately from `step = 1` without wiping out 90.9% of pretrained EMA weights;
/// - From random initialization (`has_init_weights == false`), ramps via `(1 + 9*step) / (10 + 9*step)`,
///   reaching `0.9992` by `step = 1,388` and unlocking Phase 2 `tail_ema_decay = 0.9998` by `step = 5,555`.
#[inline]
pub fn compute_v2_sl_effective_ema_decay(cur_ema: f32, step: usize, has_init_weights: bool) -> f32 {
    if has_init_weights {
        cur_ema
    } else {
        let s = step as f32;
        cur_ema.min((1.0 + 9.0 * s) / (10.0 + 9.0 * s))
    }
}

fn evaluate_v2_sl_validation(
    trainer: &TrainEngine,
    val_mbs: &[V2SeqTrainMicroBatch],
    val_denoms: V2GlobalDenoms,
    use_ema: bool,
) -> V2TrainMetrics {
    if val_mbs.is_empty() {
        return V2TrainMetrics::default();
    }
    let mut pol = 0.0f64;
    let mut qo = 0.0f64;
    let mut pv = 0.0f64;
    let mut tv = 0.0f64;
    let mut ax = 0.0f64;
    let mut ent = 0.0f64;
    let mut t1 = 0.0f64;

    for mb in val_mbs {
        let m = trainer.v2_eval_seq_sl_no_grad(mb, val_denoms, use_ema);
        pol += m.policy_loss as f64;
        qo += m.q_oracle_loss as f64;
        pv += m.pub_value_loss as f64;
        tv += m.table_value_loss as f64;
        ax += m.aux_loss as f64;
        ent += m.policy_entropy as f64;
        t1 += m.top1_acc as f64;
    }
    V2TrainMetrics {
        policy_loss: pol as f32,
        q_oracle_loss: qo as f32,
        pub_value_loss: pv as f32,
        table_value_loss: tv as f32,
        aux_loss: ax as f32,
        policy_entropy: ent as f32,
        clip_fraction: 0.0,
        top1_acc: t1 as f32,
        grad_norm: 0.0,
        critic_grad_norm: 0.0,
    }
}

/// Run `Janri v2` Multi-GPU Streaming Sequence Foundation Supervised Learning (`train-v2-sl`).
pub fn run_v2_sl(cfg: &V2SlConfig) -> Result<V2SlReport> {
    if cfg.max_steps == 0 {
        bail!("max_steps must be >= 1");
    }
    if cfg.train_shard_paths.is_empty() {
        bail!("train_shard_paths must not be empty");
    }

    let mut loaded_resume = if cfg.resume {
        match cfg.save_dir.as_deref() {
            Some(dir) => try_load_step_checkpoint::<V2TrainMetrics>(dir)?,
            None => bail!("--resume requires --save-dir"),
        }
    } else {
        None
    };

    let is_sanma = cfg.rules.is_sanma() || cfg.model_config.is_sanma();
    let effective_rules = if is_sanma && !cfg.rules.is_sanma() {
        RulesetConfig::tenhou_sanma_hanchan()
    } else {
        cfg.rules
    };

    let mut init_weights = if let Some(ref ckpt) = loaded_resume {
        if ckpt.master_weights.config.generation != ModelGeneration::V2 {
            bail!("resume checkpoint is not ModelGeneration::V2");
        }
        if ckpt.master_weights.config.is_sanma() != is_sanma {
            bail!(
                "resume checkpoint num_players ({}) mismatches requested train-v2-sl mode (is_sanma={is_sanma})",
                ckpt.master_weights.config.num_players
            );
        }
        ckpt.master_weights.clone()
    } else if let Some(ref p) = cfg.init_weights_path {
        let mut w = JanriWeights::load_safetensors(p)?;
        if w.config.generation != ModelGeneration::V2 {
            bail!(
                "--init-weights '{}' is not ModelGeneration::V2",
                p.display()
            );
        }
        w.ensure_oracle_critic(cfg.seed)?;
        if is_sanma {
            w.adapt_4p_to_3p_sanma()?;
        } else if w.config.is_sanma() {
            bail!(
                "--init-weights '{}' is a 3-player Sanma checkpoint; pass --sanma to train 3P Sanma",
                p.display()
            );
        }
        w
    } else {
        let mut mc = cfg.model_config.clone();
        mc.generation = ModelGeneration::V2;
        mc.is_ftt_v2 = true;
        mc.has_oracle_critic = true;
        mc.num_players = if is_sanma { 3 } else { 4 };
        JanriWeights::init(mc, cfg.seed)
    };

    let gpu_list: Vec<usize> = if cfg.use_cuda {
        if cfg.cuda_devices.is_empty() {
            vec![0]
        } else {
            cfg.cuda_devices.clone()
        }
    } else {
        vec![0]
    };
    let num_gpus = gpu_list.len().max(1);
    let primary_dev = gpu_list[0];

    let a_lo = cfg.alpha_min.clamp(1e-5, 1.0);
    let a_hi = cfg.alpha_max.clamp(a_lo, 1.0);
    // SL has no entropy regularizer; store the geometric center of the training temperature range.
    let sl_eval_alpha = (a_lo * a_hi).sqrt();
    init_weights.config.v2_eval_alpha = sl_eval_alpha;

    let master = TrainEngine::new_on_device(
        &init_weights,
        OptimGroupConfig::foundation_sl(),
        cfg.use_cuda,
        primary_dev,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref mut ckpt) = loaded_resume {
        ckpt.ema_weights.config.v2_eval_alpha = sl_eval_alpha;
        master.import_ema_weights(&ckpt.ema_weights)?;
        master.import_optimizer_state(&ckpt.optim_state)?;
    }

    let mut replicas: Vec<TrainEngine> = Vec::new();
    if cfg.use_cuda && num_gpus > 1 {
        for &dev_id in &gpu_list[1..] {
            let rep = TrainEngine::new_on_device(
                &init_weights,
                OptimGroupConfig::foundation_sl(),
                true,
                dev_id,
                cfg.use_bf16,
                false,
            )?;
            replicas.push(rep);
        }
    }

    let mb_kyokus = cfg.microbatch_kyokus.max(1);
    let accum_per_gpu = cfg.grad_accum_per_gpu.max(1);
    let total_mbs_per_step = num_gpus * accum_per_gpu;
    let macro_batch_kyokus = total_mbs_per_step * mb_kyokus;

    let start_step = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.completed_steps);
    let elite_start_step = if cfg.elite_tail_fraction <= 0.0 {
        usize::MAX
    } else {
        let tail_steps = ((cfg.max_steps as f32) * cfg.elite_tail_fraction.clamp(0.0, 1.0))
            .round()
            .max(1.0) as usize;
        cfg.max_steps.saturating_sub(tail_steps) + 1
    };
    let init_elite_mix = if start_step + 1 >= elite_start_step {
        cfg.elite_mix_prob
    } else {
        0.0
    };

    let sampler = StreamingV2KyokuSampler::spawn(
        &cfg.train_shard_paths,
        macro_batch_kyokus,
        effective_rules,
        cfg.suit_augment,
        cfg.alpha_min,
        cfg.alpha_max,
        cfg.elite_min_year,
        cfg.elite_min_eb_pt,
        init_elite_mix,
        cfg.seed ^ ((start_step as u64) * 0x9E37_79B9),
    )?;

    // Pre-pack deterministic `2026` validation micro-batches once (`< 150 MB` RAM) for instant low-variance CE checks.
    let val_mbs: Vec<V2SeqTrainMicroBatch> =
        if !cfg.val_shard_paths.is_empty() && cfg.max_val_kyokus > 0 {
            let val_samples = load_fixed_v2_validation_kyokus(
                &cfg.val_shard_paths,
                cfg.max_val_kyokus,
                effective_rules,
                cfg.seed,
            )?;
            let refs: Vec<&SampledV2SlKyoku> = val_samples.iter().collect();
            let val_ranges = crate::v2_vrpo::bounded_seq_microbatch_ranges(
                refs.len(),
                |i| refs[i].record.frames.len(),
                mb_kyokus,
            );
            eprintln!(
                "[v2-sl] preloaded {} fixed validation kyokus ({} micro-batches) from {:?}",
                val_samples.len(),
                val_ranges.len(),
                cfg.val_shard_paths
            );
            val_ranges
                .par_iter()
                .map(|&(st, en)| pack_v2_sparse_sl_microbatch(&refs[st..en]))
                .collect()
        } else {
            Vec::new()
        };

    let val_denoms = compute_v2_microbatches_global_denoms(&val_mbs);

    let eval_anchor_client: Option<BatchClient> = if let Some(ref ap) = cfg.eval_anchor_path {
        let mut aw = JanriWeights::load_safetensors(ap)?.strip_oracle_critic();
        if is_sanma && !aw.config.is_sanma() {
            if aw.config.generation == ModelGeneration::V2 {
                aw.adapt_4p_to_3p_sanma()?;
            } else {
                bail!("3-player Sanma --eval-anchor must be ModelGeneration::V2");
            }
        } else if !is_sanma && aw.config.is_sanma() {
            bail!(
                "--eval-anchor '{}' is a 3-player Sanma checkpoint (num_players=3); pass --sanma or a 4-player anchor",
                ap.display()
            );
        }
        let ae = Arc::new(InferenceEngine::from_weights_on_device(
            aw,
            cfg.use_cuda,
            primary_dev,
            cfg.use_bf16,
        )?);
        Some(BatchClient::direct(ae))
    } else {
        None
    };

    if let Some(ref sdir) = cfg.save_dir {
        std::fs::create_dir_all(sdir)?;
    }
    let telem_dir = resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path);
    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("janri_v2_sl")
        .to_string();
    let mut telemetry = TelemetryLogger::open_or_resume(
        &telem_dir,
        run_name,
        "v2-ftt-foundation-sl",
        cfg.max_steps,
        loaded_resume.as_ref().map(|c| c.meta.completed_steps),
    )?;

    let muon_sched = CosineLrSchedule::new(
        cfg.peak_muon_lr,
        cfg.min_muon_lr,
        cfg.warmup_steps,
        cfg.max_steps,
    );
    let actor_lr_ratio = if cfg.peak_muon_lr > 1e-12 {
        cfg.peak_adamw_actor_lr / cfg.peak_muon_lr
    } else {
        1.0
    };
    let critic_lr_ratio = if cfg.peak_muon_lr > 1e-12 {
        cfg.peak_adamw_critic_lr / cfg.peak_muon_lr
    } else {
        1.0
    };

    let mut initial_metrics: Option<V2TrainMetrics> =
        loaded_resume.as_ref().map(|c| c.meta.initial_metrics);
    let mut final_metrics = loaded_resume
        .as_ref()
        .map_or_else(V2TrainMetrics::default, |c| c.meta.final_metrics);
    let elapsed_offset = loaded_resume
        .as_ref()
        .map_or(0.0f64, |c| c.meta.elapsed_sec_offset);

    let best_val_path = cfg
        .save_dir
        .as_ref()
        .map(|d| d.join("best_val.safetensors"));
    let best_val_meta_path = cfg.save_dir.as_ref().map(|d| d.join("best_val_meta.json"));

    let mut best_val_policy_loss: Option<f32> = best_val_meta_path
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("best_val_policy_loss")?.as_f64().map(|x| x as f32));
    let mut best_val_top1_acc: Option<f32> = best_val_meta_path
        .as_ref()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("best_val_top1_acc")?.as_f64().map(|x| x as f32));
    let mut latest_val_policy_loss: Option<f32> = best_val_policy_loss;
    let mut best_val_ema_mem: Option<JanriWeights> = None;

    let mut entered_elite_phase = start_step + 1 >= elite_start_step;
    let wall_start = Instant::now();
    let log_every = cfg.log_interval.max(1);

    eprintln!(
        "[v2-sl] starting from step {}/{} | GPUs={:?} ({} kyokus/step = {} GPUs x {} accum x {} mb) | shards={}",
        start_step,
        cfg.max_steps,
        gpu_list,
        macro_batch_kyokus,
        num_gpus,
        accum_per_gpu,
        mb_kyokus,
        sampler.num_shards()
    );

    let mut all_engines: Vec<&TrainEngine> = Vec::with_capacity(num_gpus);
    all_engines.push(&master);
    for r in &replicas {
        all_engines.push(r);
    }

    for step in (start_step + 1)..=cfg.max_steps {
        if !entered_elite_phase && step >= elite_start_step {
            entered_elite_phase = true;
            sampler.control().set_elite_mix(cfg.elite_mix_prob);
            eprintln!(
                "[v2-sl] === step {step}/{}: entering Phase 2 Modern-Elite Annealing (elite_mix={:.0}%, year>={}, eb_pt>={:+.2}) ===",
                cfg.max_steps,
                cfg.elite_mix_prob * 100.0,
                cfg.elite_min_year,
                cfg.elite_min_eb_pt
            );
        }

        let mut macro_items = sampler.next_macro_batch()?;
        // Sort by `frames.len()` so each micro-batch packs tight `T_pad` sequences, then stripe
        // round-robin across GPUs so every GPU gets an equal mix of short & long kyokus
        macro_items.sort_by_key(|it| it.record.frames.len());
        let item_refs: Vec<&SampledV2SlKyoku> = macro_items.iter().collect();
        let mb_ranges = crate::v2_vrpo::bounded_seq_microbatch_ranges(
            item_refs.len(),
            |i| item_refs[i].record.frames.len(),
            mb_kyokus,
        );
        let packed_mbs: Vec<V2SeqTrainMicroBatch> = mb_ranges
            .par_iter()
            .map(|&(st, en)| pack_v2_sparse_sl_microbatch(&item_refs[st..en]))
            .collect();

        let step_denoms = compute_v2_microbatches_global_denoms(&packed_mbs);

        master.v2_zero_grad();
        for rep in &replicas {
            rep.v2_sync_weights_from(&master);
            rep.v2_zero_grad();
        }

        let per_gpu_metrics: Vec<Vec<V2TrainMetrics>> = if num_gpus == 1 {
            let mut v = Vec::with_capacity(packed_mbs.len());
            for mb in &packed_mbs {
                v.push(master.v2_accum_seq_microbatch(
                    mb,
                    V2TrainMode::JointSl,
                    step_denoms,
                    0.0,
                    cfg.q_loss_coef,
                    cfg.aux_loss_coef,
                ));
            }
            vec![v]
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_gpus);
                for (g_idx, &eng) in all_engines.iter().enumerate() {
                    let mbs_ref = &packed_mbs;
                    let q_coef = cfg.q_loss_coef;
                    let a_coef = cfg.aux_loss_coef;
                    handles.push(s.spawn(move || {
                        let mut local_m = Vec::new();
                        for (mb_i, mb) in mbs_ref.iter().enumerate() {
                            if mb_i % num_gpus == g_idx {
                                local_m.push(eng.v2_accum_seq_microbatch(
                                    mb,
                                    V2TrainMode::JointSl,
                                    step_denoms,
                                    0.0,
                                    q_coef,
                                    a_coef,
                                ));
                            }
                        }
                        local_m
                    }));
                }
                handles
                    .into_iter()
                    .map(|h| h.join().expect("GPU worker thread panicked"))
                    .collect()
            })
        };

        for rep in &replicas {
            master.v2_add_grads_from(rep);
        }

        let cur_muon_lr = muon_sched.lr_at(step - 1);
        let cur_ema = if step >= elite_start_step {
            cfg.tail_ema_decay
        } else {
            cfg.ema_decay
        };
        let opt_cfg = V2MuonAdamwConfig {
            muon_lr: cur_muon_lr,
            muon_critic_lr: cur_muon_lr * critic_lr_ratio,
            muon_momentum: cfg.muon_momentum,
            adamw_actor_lr: cur_muon_lr * actor_lr_ratio,
            adamw_critic_lr: cur_muon_lr * critic_lr_ratio,
            actor_weight_decay: cfg.actor_weight_decay,
            critic_weight_decay: cfg.critic_weight_decay,
            max_grad_norm: cfg.max_grad_norm,
        };
        let gnorms = master.v2_step_muon_adamw(&opt_cfg);
        let eff_ema_decay =
            compute_v2_sl_effective_ema_decay(cur_ema, step, cfg.init_weights_path.is_some());
        master.v2_update_ema(eff_ema_decay, true);

        let mut pol = 0.0f32;
        let mut qo = 0.0f32;
        let mut pv = 0.0f32;
        let mut tv = 0.0f32;
        let mut ax = 0.0f32;
        let mut ent = 0.0f32;
        let mut t1 = 0.0f32;
        for gm in &per_gpu_metrics {
            for m in gm {
                pol += m.policy_loss;
                qo += m.q_oracle_loss;
                pv += m.pub_value_loss;
                tv += m.table_value_loss;
                ax += m.aux_loss;
                ent += m.policy_entropy;
                t1 += m.top1_acc;
            }
        }
        let step_m = V2TrainMetrics {
            policy_loss: pol,
            q_oracle_loss: qo,
            pub_value_loss: pv,
            table_value_loss: tv,
            aux_loss: ax,
            policy_entropy: ent,
            clip_fraction: 0.0,
            top1_acc: t1,
            grad_norm: gnorms.actor_grad_norm,
            critic_grad_norm: gnorms.critic_grad_norm,
        };
        if initial_metrics.is_none() {
            initial_metrics = Some(step_m);
        }
        final_metrics = step_m;

        // Periodic held-out `2026` validation evaluation on EMA weights.
        let should_val = !val_mbs.is_empty()
            && (step == 1
                || (cfg.val_interval > 0 && step.is_multiple_of(cfg.val_interval))
                || step == cfg.max_steps);
        if should_val {
            let val_t0 = Instant::now();
            let vm = evaluate_v2_sl_validation(&master, &val_mbs, val_denoms, true);
            latest_val_policy_loss = Some(vm.policy_loss);
            let is_new_best = best_val_policy_loss.is_none_or(|prev| vm.policy_loss < prev);
            if is_new_best {
                best_val_policy_loss = Some(vm.policy_loss);
                best_val_top1_acc = Some(vm.top1_acc);
                let ema_w = master.export_ema_weights();
                if let Some(ref bp) = best_val_path {
                    save_safetensors_atomic(
                        &ema_w,
                        bp,
                        SafetensorsDtype::F32,
                        cfg.strip_oracle_critic_on_output,
                    )?;
                } else {
                    best_val_ema_mem = Some(ema_w);
                }
                if let Some(ref bmp) = best_val_meta_path {
                    let j = serde_json::json!({
                        "step": step,
                        "best_val_policy_loss": vm.policy_loss,
                        "best_val_top1_acc": vm.top1_acc,
                        "val_pub_value_loss": vm.pub_value_loss,
                        "val_q_oracle_loss": vm.q_oracle_loss,
                        "val_aux_loss": vm.aux_loss,
                    });
                    let _ = std::fs::write(bmp, serde_json::to_string_pretty(&j)?);
                }
            }
            eprintln!(
                "[v2-sl-val] step {step}/{} ({:.1}s){} | val_ce={:.4} val_top1={:.2}% val_pv={:.4} val_q={:.4} val_aux={:.4}",
                cfg.max_steps,
                val_t0.elapsed().as_secs_f64(),
                if is_new_best { " [NEW BEST]" } else { "" },
                vm.policy_loss,
                vm.top1_acc * 100.0,
                vm.pub_value_loss,
                vm.q_oracle_loss,
                vm.aux_loss
            );
        }

        let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
        let steps_done_session = (step - start_step).max(1) as f64;
        let secs_per_step = wall_start.elapsed().as_secs_f64().max(1e-6) / steps_done_session;
        let eta_sec = Some(((cfg.max_steps - step) as f64) * secs_per_step);
        let kyokus_per_sec = (macro_batch_kyokus as f64) / secs_per_step.max(1e-6);

        if step == 1 || step.is_multiple_of(log_every) || step == cfg.max_steps {
            eprintln!(
                "[v2-sl] step {step}/{} ({:.1} ky/s, lr={:.2e}, ema={:.5}, elite={:.0}%) | ce={:.4} top1={:.1}% q={:.4} pv={:.4} tv={:.4} aux={:.4} ent={:.3} gn_a={:.2} gn_c={:.2} val_ce={}",
                cfg.max_steps,
                kyokus_per_sec,
                cur_muon_lr,
                eff_ema_decay,
                sampler.control().elite_mix() * 100.0,
                step_m.policy_loss,
                step_m.top1_acc * 100.0,
                step_m.q_oracle_loss,
                step_m.pub_value_loss,
                step_m.table_value_loss,
                step_m.aux_loss,
                step_m.policy_entropy,
                step_m.grad_norm,
                step_m.critic_grad_norm,
                latest_val_policy_loss.map_or_else(|| "-".to_string(), |v| format!("{v:.4}"))
            );
        }

        telemetry.log(
            TelemetryRecord::Train {
                step,
                epoch: Some(step),
                total_target: Some(cfg.max_steps),
                elapsed_sec: elapsed_now,
                eta_sec,
                lr: cur_muon_lr,
                throughput: kyokus_per_sec,
                total_games: Some(step * macro_batch_kyokus),
                policy_loss: step_m.policy_loss,
                value_loss: step_m.pub_value_loss,
                oracle_value_loss: Some(step_m.q_oracle_loss),
                table_value_loss: Some(step_m.table_value_loss),
                hl_gauss_loss: None,
                aux_or_adv_loss: Some(step_m.aux_loss),
                kl_div: Some(0.0),
                policy_entropy: Some(step_m.policy_entropy),
                clip_fraction: Some(0.0),
                grad_norm: step_m.grad_norm,
                critic_grad_norm: Some(step_m.critic_grad_norm),
                top1_acc: Some(step_m.top1_acc),
                val_policy_loss: latest_val_policy_loss,
                learner_elo: None,
                in_warmup: false,
            },
            log_every,
        )?;

        if let Some(ref anchor_cli) = eval_anchor_client
            && cfg.eval_interval > 0
            && (step.is_multiple_of(cfg.eval_interval) || step == cfg.max_steps)
        {
            let ema_eval_w = master.export_ema_weights().strip_oracle_critic();
            let ema_eval_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_eval_w,
                cfg.use_cuda,
                primary_dev,
                cfg.use_bf16,
            )?);
            let cand_cli = BatchClient::direct(ema_eval_eng);
            let eval_rs_name = if is_sanma {
                "tenhou-sanma-hanchan"
            } else {
                "tenhou-hanchan"
            };
            let dup_cfg = DuplicateConfig {
                num_wall_sets: cfg.eval_wall_sets.max(1),
                ruleset: effective_rules,
                base_seed: cfg.seed.wrapping_add((step as u64) * 100_003),
                gating: InferenceGatingConfig::default(),
                ..DuplicateConfig::default()
            };
            let rep = evaluate_duplicate_4seat(&cand_cli, anchor_cli, &dup_cfg);
            eprintln!(
                "[v2-sl-eval] step {step} ({eval_rs_name}, {} games) | AIVAT_u={:+.4} (±{:.4}) | 7dan_AIVAT={:+.1}pt rank={:.3} | win={:.1}% dealin={:.1}% call={:.1}% riichi={:.1}%",
                rep.total_games,
                rep.aivat_utility,
                1.96 * rep.paired_se_aivat_utility,
                rep.aivat_tenhou_7dan_pt_ev,
                rep.mean_rank,
                rep.challenger_stats.win_rate * 100.0,
                rep.challenger_stats.deal_in_rate * 100.0,
                rep.challenger_stats.call_rate * 100.0,
                rep.challenger_stats.riichi_rate * 100.0,
            );
            let elapsed_ev = elapsed_offset + wall_start.elapsed().as_secs_f64();
            telemetry.log(
                TelemetryRecord::from_duplicate_report(
                    step,
                    step,
                    elapsed_ev,
                    eval_rs_name.to_string(),
                    &rep,
                ),
                1,
            )?;
        }

        if let Some(ref sdir) = cfg.save_dir
            && cfg.checkpoint_interval > 0
            && (step.is_multiple_of(cfg.checkpoint_interval) || step == cfg.max_steps)
        {
            let elapsed_ck = elapsed_offset + wall_start.elapsed().as_secs_f64();
            save_step_checkpoint(
                sdir,
                "v2_sl",
                &master,
                None,
                step,
                elapsed_ck,
                initial_metrics.unwrap_or(step_m),
                final_metrics,
            )?;
        }
    }

    // Export best-validation EMA checkpoint (from disk or in-memory cache) or final EMA weights to `output_path`.
    let final_export = if let Some(ref bp) = best_val_path
        && bp.is_file()
    {
        JanriWeights::load_safetensors(bp)?
    } else if let Some(best_mem) = best_val_ema_mem {
        best_mem
    } else {
        master.export_ema_weights()
    };
    let effective_output_dtype = if !cfg.strip_oracle_critic_on_output
        && final_export.config.has_oracle_critic
        && cfg.output_dtype == SafetensorsDtype::BF16
    {
        eprintln!(
            "[v2-sl] Notice: preserving SafetensorsDtype::F32 for unstripped warm-start checkpoint {} so ftt.q_oracle.* stays lossless (pass --strip-oracle-critic for BF16 deploy export)",
            cfg.output_path.display()
        );
        SafetensorsDtype::F32
    } else {
        cfg.output_dtype
    };
    save_safetensors_atomic(
        &final_export,
        &cfg.output_path,
        effective_output_dtype,
        cfg.strip_oracle_critic_on_output,
    )?;

    Ok(V2SlReport {
        steps_run: cfg.max_steps,
        total_kyokus_seen: cfg.max_steps * macro_batch_kyokus,
        num_gpus_used: num_gpus,
        initial_metrics: initial_metrics.unwrap_or_default(),
        final_metrics,
        best_val_policy_loss,
        best_val_top1_acc,
        final_val_policy_loss: latest_val_policy_loss,
        output_path: cfg.output_path.clone(),
    })
}
