//! `Janri v2` Paper-Aligned Whole-Table `VRPO` Pure Self-Play Pipeline (`run_v2_vrpo`):
//! - **Compact Whole-Hanchan Storage (`V2CompactHanchanReplay`, `~6-12 KB/game`)**: Retains every
//!   occurred table kyoku `0..M` (including `0`-frame idle seats on Turn-1 Tenhou / Kyuushu / Ron)
//!   with zero full-epoch `Vec<V2KyokuRecord>` residency (`8,192` replay games `< 100 MB` RAM).
//! - **Fixed Low-Variance Cross-Kyoku Bootstrap ($\lambda_{\text{kyoku}} = 0.25$) & Synchronous
//!   `table_tick` Doubly-Robust Counterfactual Whole-Table `Q-boosting`**:
//!   - Single-actor tick ($|M_k| = 1$): log-safe `Retrace(\lambda)` truncation $c_k = \exp(\mathrm{clamp}(\delta\ell_{k,j}, -20.0, 0.0))$;
//!   - Simultaneous-claim tick ($|M_k| \ge 2$): log-sum doubly-robust counterfactual correction
//!     with cap $\bar{\rho} = 4.0$;
//!   - Exact `Mikiri` physical reward projection ($C_{\text{mikiri,4P}} = \frac{9\sqrt{14}}{16}$,
//!     $C_{\text{mikiri,3P}} = \frac{12\sqrt{14}}{19}$, `1 unit = 40.0 pt_7d` in 4P).
//! - **`FTT` Appendix C Closed Loop**:
//!   - **Step 0**: 100% pure current-policy zero-lag self-play (`allow_rollover_overshoot = false`),
//!     immediately draining Master & Worker `RingHistory` KV pools upon completion;
//!   - **Step 1 (Actor FIRST)**: Pre-update old `Q_oracle` + $\pi_{\text{old}}$ unbiased targets,
//!     whole-epoch unbiased `N - 1` $\sigma_{\text{epoch}}$, global cross-Hanchan shuffle into `16`
//!     macro-steps (`1` Actor pass, `V2TrainMode::ActorOnly`, no `[-4, 4]` advantage clamp);
//!   - **Step 2 (Critic + Aux SECOND, `2` passes)**: Pass 1 on fresh `224` Hanchans
//!     (`V2TrainMode::CriticWithPubAux`) and Pass 2 on `224` replay-buffer Hanchans
//!     (`V2TrainMode::CriticOnlyNoAux`, skipping 6-layer Actor forward), both re-evaluating targets
//!     and Dueling-centering under latest $\pi_{\text{new}}$ with full $P$-seat `TableValueHead` supervision;
//!   - **Step 3**: Single per-epoch fixed EMA update (`0.990` normal / `0.997` tail, `include_actor = false`
//!     in Stage B warmup) and `FTT` Eq. (C.3) annealing ($f(i) = \min(1, T_{\text{stable}}/i)$).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::checkpoint::{
    fallback_t0_weights_from_checkpoint, restore_league_from_checkpoint_on_device,
    save_rl_checkpoint, save_v2_critic_replay_atomic, try_load_rl_checkpoint,
    try_load_v2_critic_replay,
};
use crate::shard::save_safetensors_atomic;
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use crate::trim_process_heap;
use anyhow::{Result, bail};
use janri_arena::{
    BatchClient, DuplicateConfig, OpponentLeague, V2CompactHanchanReplay, V2RolloutDeviceShard,
    V2SelfPlayConfig, WorkerCoordinator, WorkerCoordinatorConfig,
    evaluate_duplicate_4seat_distributed_sharded,
    run_v2_self_play_compact_hanchans_distributed_sharded,
};
use janri_core::RulesetConfig;
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelGeneration, OptimGroupConfig,
    SafetensorsDtype, TrainEngine, V2MuonAdamwConfig, V2TrainMetrics, V2TrainMode,
};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Instant;

mod config;
mod eval;
mod steps;
mod targets;

pub use config::{V2VrpoConfig, V2VrpoReport, hash_v2_non_actor_tensors};
pub use eval::eval_centered_4seat_table_boundaries;
pub(crate) use steps::bounded_seq_microbatch_ranges;
pub use targets::{
    V2SeatKyokuEval, V2TableKyokuEval, V2TableKyokuTargets, compute_unbiased_epoch_mean_std,
    compute_whole_table_vrpo_hanchan_targets, mikiri_reward_scale, project_mikiri_scalar_advantage,
};

use config::{from_legacy_rl_metrics, to_legacy_rl_metrics};
use eval::{
    EvaluatedPassTargets, evaluate_hanchans_vrpo_streaming, materialize_hanchans_for_learner_seats,
};
use steps::{run_step1_actor_macro_steps, run_step2_critic_macro_steps};

/// Run the paper-aligned `Janri v2` Stage 2 Whole-Table Pure Self-Play `VRPO` training pipeline.
pub fn run_v2_vrpo(cfg: &V2VrpoConfig) -> Result<V2VrpoReport> {
    if cfg.epochs == 0 {
        bail!("epochs must be >= 1");
    }
    if cfg.games_per_epoch == 0 {
        bail!("games_per_epoch must be >= 1");
    }

    let resume_root = cfg.resume_dir.as_deref().or(cfg.save_dir.as_deref());
    let mut loaded_resume = if cfg.resume {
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

    let mut init_weights = if let Some(ref ckpt) = loaded_resume {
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
                "--init-weights '{}' has generation {:?}; train-v2-vrpo requires ModelGeneration::V2",
                init_p.display(),
                w.config.generation
            );
        }
        w.ensure_oracle_critic(cfg.seed)?;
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

    let gpu_ids: Vec<usize> = if !cfg.cuda_devices.is_empty() {
        let mut v = Vec::new();
        for &d in &cfg.cuda_devices {
            if !v.contains(&d) {
                v.push(d);
            }
        }
        if v.is_empty() {
            vec![if cfg.use_cuda { cfg.cuda_device } else { 0 }]
        } else {
            v
        }
    } else if !cfg.use_cuda {
        vec![0]
    } else {
        vec![cfg.cuda_device]
    };
    let primary_gpu = gpu_ids[0];

    let a_lo = cfg.alpha_min.clamp(1e-5, 1.0);
    let a_hi = cfg.alpha_max.clamp(a_lo, 1.0);
    // Evaluate at an interior low-temperature point (1.2 * alpha_min, clamped to alpha_max)
    // to stay strictly inside the trained log-uniform support.
    let rl_eval_alpha = (1.2 * a_lo).min(a_hi);
    let orig_init_eval_alpha = init_weights.config.v2_eval_alpha;
    init_weights.config.v2_eval_alpha = rl_eval_alpha;

    let trainer = TrainEngine::new_on_device(
        &init_weights,
        OptimGroupConfig::online_rl(),
        cfg.use_cuda,
        primary_gpu,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref mut ckpt) = loaded_resume {
        ckpt.ema_weights.config.v2_eval_alpha = rl_eval_alpha;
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

    // `rollout_engines` load `Q_oracle`-stripped weights across every local GPU shard
    // to save Critic parameters on rollout/workers while keeping `TableValueHead`.
    let stripped_init = init_weights.strip_oracle_critic();
    let mut rollout_engines: Vec<Arc<InferenceEngine>> = Vec::with_capacity(gpu_ids.len());
    for &dev_id in &gpu_ids {
        rollout_engines.push(Arc::new(InferenceEngine::from_weights_on_device(
            stripped_init.clone(),
            cfg.use_cuda,
            dev_id,
            cfg.use_bf16,
        )?));
    }
    drop(stripped_init);
    let mut secondary_league_caches: Vec<HashMap<String, Arc<InferenceEngine>>> =
        (0..gpu_ids.len().saturating_sub(1))
            .map(|_| HashMap::new())
            .collect();

    let eval_anchor_weights = if let Some(ref ep) = cfg.eval_anchor_path {
        let mut aw = JanriWeights::load_safetensors(ep)?.strip_oracle_critic();
        if is_sanma && !aw.config.is_sanma() {
            if aw.config.generation == ModelGeneration::V2 {
                aw.adapt_4p_to_3p_sanma()?;
            } else {
                bail!("3-player Sanma --eval-anchor must be ModelGeneration::V2");
            }
        } else if !is_sanma && aw.config.is_sanma() {
            bail!(
                "--eval-anchor '{}' is a 3-player Sanma checkpoint (num_players=3); pass --sanma or a 4-player anchor",
                ep.display()
            );
        }
        aw
    } else if let Some(ref ckpt) = loaded_resume {
        fallback_t0_weights_from_checkpoint(ckpt).strip_oracle_critic()
    } else {
        let mut aw = init_weights.strip_oracle_critic();
        aw.config.v2_eval_alpha = orig_init_eval_alpha;
        aw
    };
    let eval_on_gpu = cfg.use_cuda && cfg.eval_interval > 0;
    let eval_device_ids: &[usize] = if eval_on_gpu || (!cfg.use_cuda && gpu_ids.len() > 1) {
        &gpu_ids
    } else {
        &gpu_ids[..1]
    };
    let mut eval_anchor_clients: Vec<BatchClient> = Vec::with_capacity(eval_device_ids.len());
    for &dev_id in eval_device_ids {
        let eng = Arc::new(InferenceEngine::from_weights_on_device(
            eval_anchor_weights.clone(),
            eval_on_gpu,
            dev_id,
            cfg.use_bf16 && eval_on_gpu,
        )?);
        eval_anchor_clients.push(BatchClient::direct(eng));
    }
    drop(eval_anchor_weights);
    drop(init_weights);

    // Distributed WebSocket coordinator with zero-lag rollover (`allow_rollover_overshoot = false`).
    let coordinator = match &cfg.worker_listen {
        Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: addr.clone(),
            auth_token: cfg.worker_token.clone(),
            wire_bf16: cfg.use_bf16,
            allow_rollover_overshoot: false,
            worker_sync_every: cfg.worker_sync_every.max(1),
            ..WorkerCoordinatorConfig::default()
        })?),
        None => None,
    };

    let use_league = cfg.seat_assignment.self_play_seat_prob < 0.999_999;
    let mut league = OpponentLeague::new(cfg.max_league_snapshots.max(2), cfg.seat_assignment);
    if let Some(ref ckpt) = loaded_resume {
        restore_league_from_checkpoint_on_device(
            &mut league,
            ckpt,
            cfg.use_cuda,
            primary_gpu,
            cfg.use_bf16,
        )?;
        if use_league {
            for entry in league.entries() {
                let entry_gen = entry.client.engine().config().generation;
                if entry_gen != ModelGeneration::V2 {
                    bail!(
                        "Stage 2 whole-table VRPO OpponentLeague requires ModelGeneration::V2 snapshots (found '{}' with {:?})",
                        entry.id,
                        entry_gen
                    );
                }
            }
        }
    } else if use_league && let Some(ref ex_p) = cfg.examiner_weights_path {
        let mut ex_w = JanriWeights::load_safetensors(ex_p)?.strip_oracle_critic();
        if ex_w.config.generation != ModelGeneration::V2 {
            bail!(
                "Stage 2 whole-table VRPO --examiner-weights must be ModelGeneration::V2 (found {:?} at {})",
                ex_w.config.generation,
                ex_p.display()
            );
        }
        if is_sanma && !ex_w.config.is_sanma() {
            ex_w.adapt_4p_to_3p_sanma()?;
        } else if !is_sanma && ex_w.config.is_sanma() {
            bail!(
                "--examiner-weights '{}' is a 3-player Sanma checkpoint (num_players=3); pass --sanma or a 4-player examiner",
                ex_p.display()
            );
        }
        let ex_eng = Arc::new(InferenceEngine::from_weights_on_device(
            ex_w,
            cfg.use_cuda,
            primary_gpu,
            cfg.use_bf16,
        )?);
        league.add_examiner_snapshot("baseline_examiner", ex_eng);
    }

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
    if loaded_resume.is_some() {
        if resume_root != cfg.save_dir.as_deref() {
            tail_checkpoints_saved.retain(|p| {
                cfg.save_dir
                    .as_deref()
                    .is_some_and(|dir| p.parent() == Some(dir))
            });
        }
        let min_tail_epoch = cfg.warmup_critic_epochs + cfg.t_stable.max(1) + 1;
        if start_epoch_done < min_tail_epoch {
            entered_tail_logged = false;
        }
        crate::checkpoint::prune_tail_checkpoints_outside_window(
            cfg.save_dir.as_deref(),
            min_tail_epoch,
            start_epoch_done,
            &mut tail_checkpoints_saved,
        );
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
        "v2-ftt-whole-table-vrpo",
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

    let mut critic_warmup_epochs_run = 0usize;
    let mut vrpo_rl_epochs_run = 0usize;
    let mut latest_low_alpha_ent = 0.0f32;
    let mut latest_high_alpha_ent = 0.0f32;
    let mut last_adv_std_raw = 0.0f32;
    let mut last_adv_std_norm = 0.0f32;
    let mut last_macro_step1_clip_frac = 0.0f32;
    let mut last_macro_steps_2_to_m_clip_frac = 0.0f32;
    let mut last_pre_step1_q_oracle_hash: Option<String> = None;
    let mut last_post_step1_q_oracle_hash: Option<String> = None;
    let alpha_split = (cfg.alpha_min.max(1e-5) * cfg.alpha_max.max(cfg.alpha_min.max(1e-5))).sqrt();

    let wall_start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ ((start_epoch_done as u64) * 0x9E37_79B9));

    let mut stage_c_actor_steps_done = start_epoch_done
        .saturating_sub(cfg.warmup_critic_epochs)
        .saturating_mul(
            cfg.actor_macro_steps
                .max(1)
                .saturating_mul(cfg.ppo_epochs_per_rollout.max(1)),
        );
    let mut critic_replay_buf: VecDeque<Arc<V2CompactHanchanReplay>> = if loaded_resume.is_some()
        && let Some(rdir) = resume_root
    {
        try_load_v2_critic_replay(rdir, cfg.critic_replay_games)?
    } else {
        VecDeque::with_capacity(cfg.critic_replay_games.min(32_768))
    };
    drop(loaded_resume);
    trim_process_heap();

    for epoch in (start_epoch_done + 1)..=cfg.epochs {
        let ep_t0 = Instant::now();
        let is_critic_warmup = epoch <= cfg.warmup_critic_epochs;
        let stage_gen_id: u64 = if is_critic_warmup { 2 } else { 3 };

        if is_critic_warmup {
            critic_warmup_epochs_run += 1;
        } else {
            vrpo_rl_epochs_run += 1;
        }

        if use_league
            && let Some(retire_ep) = cfg.examiner_retire_epochs
            && retire_ep > 0
            && epoch > retire_ep
            && league.has_retirable_examiner()
            && league.non_pinned_count() >= 2
        {
            let _ = league.retire_examiners();
        }

        if !is_critic_warmup && !warmup_unfreeze_logged {
            warmup_unfreeze_logged = true;
            let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
            let _ = telemetry.log(
                TelemetryRecord::Event {
                    step: total_optim_steps,
                    epoch: Some(epoch),
                    elapsed_sec: elapsed_now,
                    event_type: "warmup_unfreeze".to_string(),
                    label: "Entered Paper-Aligned Whole-Table VRPO + Muon Self-Play".to_string(),
                    value: None,
                },
                1,
            );
        }

        let sp_t0 = Instant::now();
        let v2_sp_cfg = V2SelfPlayConfig {
            num_games: cfg.games_per_epoch,
            alpha_min: cfg.alpha_min,
            alpha_max: cfg.alpha_max,
            fixed_alpha: None,
            temperature: 1.0,
            ruleset_mix: effective_ruleset_mix,
            base_seed: cfg
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(1_000_003)),
            max_concurrent_tables: cfg.max_concurrent_tables.max(1),
        };

        let mb_size = cfg.microbatch_kyokus.max(1);
        let stage_c_idx = epoch.saturating_sub(cfg.warmup_critic_epochs).max(1);
        let t_stable_n = cfg.t_stable.max(1);
        let f_anneal = if is_critic_warmup {
            1.0f32
        } else {
            ((t_stable_n as f32) / (stage_c_idx as f32)).min(1.0)
        };
        let cur_actor_lr = cfg.actor_lr * f_anneal;
        let cur_critic_lr = cfg.critic_lr * f_anneal.sqrt();

        let sp_secs: f64;
        let grad_t0: Instant;

        let cur_metrics: V2TrainMetrics = {
            // =========================================================================
            // Step 0: Pure 4v0 in Stage B; 80/20 V2 League Mix in Stage C (auto-seeded)
            // =========================================================================
            let use_active_league = use_league && !is_critic_warmup;
            let mut rollout_shards: Vec<V2RolloutDeviceShard> =
                Vec::with_capacity(rollout_engines.len());
            if use_active_league {
                if league.entries().is_empty() {
                    let seed_w = trainer.export_ema_weights().strip_oracle_critic();
                    let seed_eng = Arc::new(InferenceEngine::from_weights_on_device(
                        seed_w,
                        cfg.use_cuda,
                        primary_gpu,
                        cfg.use_bf16,
                    )?);
                    league.add_snapshot("v2_stage_b_seed".to_string(), seed_eng);
                }
                league.refresh_epoch_cohort(&mut rng);
                let probs = league.sampling_probabilities();
                let entries = league.entries();
                rollout_shards.push(V2RolloutDeviceShard {
                    learner_eng: Arc::clone(&rollout_engines[0]),
                    opp_engines: entries
                        .iter()
                        .map(|e| Some(Arc::clone(e.client.engine())))
                        .collect(),
                });
                for (sec_i, &dev_id) in gpu_ids[1..].iter().enumerate() {
                    let cache = &mut secondary_league_caches[sec_i];
                    cache.retain(|k, _| entries.iter().any(|e| &e.id == k));
                    let mut opp_engines = Vec::with_capacity(entries.len());
                    for (e_idx, entry) in entries.iter().enumerate() {
                        if probs.get(e_idx).copied().unwrap_or(0.0) > 0.0 {
                            let eng = if let Some(existing) = cache.get(&entry.id) {
                                Arc::clone(existing)
                            } else {
                                let w = entry.client.engine().export_weights();
                                let rep_eng = Arc::new(InferenceEngine::from_weights_on_device(
                                    w,
                                    cfg.use_cuda,
                                    dev_id,
                                    cfg.use_bf16,
                                )?);
                                cache.insert(entry.id.clone(), Arc::clone(&rep_eng));
                                rep_eng
                            };
                            opp_engines.push(Some(eng));
                        } else {
                            opp_engines.push(cache.get(&entry.id).cloned());
                        }
                    }
                    rollout_shards.push(V2RolloutDeviceShard {
                        learner_eng: Arc::clone(&rollout_engines[sec_i + 1]),
                        opp_engines,
                    });
                }
            } else {
                for cache in &mut secondary_league_caches {
                    cache.clear();
                }
                for eng in &rollout_engines {
                    rollout_shards.push(V2RolloutDeviceShard {
                        learner_eng: Arc::clone(eng),
                        opp_engines: Vec::new(),
                    });
                }
            }
            let active_league_opt = if use_active_league {
                Some(&mut league)
            } else {
                None
            };
            let (epoch_hanchans, stats) = run_v2_self_play_compact_hanchans_distributed_sharded(
                &rollout_shards,
                active_league_opt,
                &v2_sp_cfg,
                epoch as u64,
                stage_gen_id,
                coordinator.as_ref(),
            )?;
            if let Some(ref coord) = coordinator {
                coord.clear_v2_rollout_pool_and_set_idle();
            }
            for eng in &rollout_engines {
                eng.v2_pool_clear();
            }
            for entry in league.entries() {
                entry.client.engine().v2_pool_clear();
            }
            for cache in &secondary_league_caches {
                for eng in cache.values() {
                    eng.v2_pool_clear();
                }
            }

            sp_secs = sp_t0.elapsed().as_secs_f64();
            grad_t0 = Instant::now();
            if epoch_hanchans.is_empty() {
                continue;
            }
            total_games += stats.games_completed;
            total_kyokus += stats.kyokus_completed;

            let mut fresh_mat = (epoch_hanchans.len() <= cfg.materialize_cache_max_games)
                .then(|| materialize_hanchans_for_learner_seats(&epoch_hanchans, true, true));

            let pre_step1_hash = cfg
                .verify_epoch_state_locks
                .then(|| hash_v2_non_actor_tensors(&trainer.export_weights()));

            // =========================================================================
            // Step 1: Update Actor FIRST (skipped in Stage B `is_critic_warmup`)
            // =========================================================================
            let mut actor_m = V2TrainMetrics::default();
            if !is_critic_warmup {
                let EvaluatedPassTargets::Actor {
                    per_hanchan: actor_targets,
                    sigma_epoch,
                    raw_adv_std,
                    norm_adv_std,
                    low_alpha_ent,
                    high_alpha_ent,
                } = evaluate_hanchans_vrpo_streaming(
                    &epoch_hanchans,
                    fresh_mat.as_ref(),
                    &rollout_engines[0],
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    num_players,
                    mb_size,
                    cfg.lambda_kyoku,
                    cfg.gamma,
                    cfg.gae_lambda,
                    cfg.sim_claim_rho_max,
                    /*for_critic_pass=*/ false,
                    /*force_off_policy=*/ cfg.worker_sync_every > 1,
                    alpha_split,
                )
                else {
                    unreachable!();
                };
                for eng in &rollout_engines {
                    eng.v2_pool_clear();
                }

                last_adv_std_raw = raw_adv_std;
                last_adv_std_norm = norm_adv_std;
                if let Some(le) = low_alpha_ent {
                    latest_low_alpha_ent = le;
                }
                if let Some(he) = high_alpha_ent {
                    latest_high_alpha_ent = he;
                }

                let actor_opt_cfg = V2MuonAdamwConfig {
                    muon_lr: cur_actor_lr,
                    adamw_actor_lr: cur_actor_lr,
                    muon_momentum: cfg.muon_momentum,
                    actor_weight_decay: cfg.muon_wd,
                    max_grad_norm: cfg.max_grad_norm,
                    ..V2MuonAdamwConfig::vrpo_actor_only(cur_actor_lr)
                };
                let inv_sigma = 1.0 / sigma_epoch.max(1e-4);
                let (am, a_steps, clip1, clip_rest) = run_step1_actor_macro_steps(
                    &epoch_hanchans,
                    fresh_mat.as_ref(),
                    &actor_targets,
                    inv_sigma,
                    &actor_opt_cfg,
                    &mut stage_c_actor_steps_done,
                    cfg,
                    num_players,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    &mut rng,
                );
                total_optim_steps += a_steps;
                last_macro_step1_clip_frac = clip1;
                last_macro_steps_2_to_m_clip_frac = clip_rest;
                actor_m = am;
                for eng in &rollout_engines {
                    eng.v2_pool_clear();
                }
            }

            if cfg.verify_epoch_state_locks {
                let post_step1_hash = hash_v2_non_actor_tensors(&trainer.export_weights());
                if let Some(ref pre_h) = pre_step1_hash
                    && pre_h != &post_step1_hash
                {
                    bail!(
                        "Gate 4 state-lock violation: non-Actor tensor mutated during Step 1 Actor update ({pre_h} != {post_step1_hash})"
                    );
                }
                last_pre_step1_q_oracle_hash = pre_step1_hash;
                last_post_step1_q_oracle_hash = Some(post_step1_hash);
            }

            // =========================================================================
            // Step 2: Update Critic + Aux SECOND (SAMPLE replay before pushing fresh games)
            // =========================================================================
            let n_c_passes = cfg.critic_passes;
            let replay_hanchans: Vec<Arc<V2CompactHanchanReplay>> =
                if n_c_passes > 1 && !critic_replay_buf.is_empty() {
                    let take_n = epoch_hanchans.len().min(critic_replay_buf.len());
                    let mut idxs: Vec<usize> = (0..critic_replay_buf.len()).collect();
                    idxs.shuffle(&mut rng);
                    idxs.truncate(take_n);
                    idxs.into_iter()
                        .map(|i| Arc::clone(&critic_replay_buf[i]))
                        .collect()
                } else {
                    Vec::new()
                };

            let critic_opt_cfg = V2MuonAdamwConfig {
                muon_critic_lr: cur_critic_lr,
                adamw_critic_lr: cur_critic_lr,
                muon_momentum: cfg.muon_momentum,
                critic_weight_decay: cfg.muon_wd,
                max_grad_norm: cfg.max_grad_norm,
                ..V2MuonAdamwConfig::vrpo_critic_only(cur_critic_lr)
            };
            let mut critic_m = V2TrainMetrics::default();
            let mut total_c_steps = 0usize;

            for c_pass in 0..n_c_passes {
                let pass_hanchans: &[Arc<V2CompactHanchanReplay>] = if c_pass == 0 {
                    &epoch_hanchans
                } else if !replay_hanchans.is_empty() {
                    &replay_hanchans
                } else {
                    break;
                };

                if c_pass > 0 || !is_critic_warmup {
                    let stripped_now = trainer.export_weights().strip_oracle_critic();
                    for eng in &rollout_engines {
                        eng.import_weights(&stripped_now)?;
                    }
                }

                let replay_mat =
                    if c_pass > 0 && pass_hanchans.len() <= cfg.materialize_cache_max_games {
                        Some(materialize_hanchans_for_learner_seats(
                            pass_hanchans,
                            true,
                            false,
                        ))
                    } else {
                        None
                    };
                let pass_cache = if c_pass == 0 {
                    fresh_mat.as_ref()
                } else {
                    replay_mat.as_ref()
                };

                let EvaluatedPassTargets::Critic {
                    per_hanchan: critic_targets,
                } = evaluate_hanchans_vrpo_streaming(
                    pass_hanchans,
                    pass_cache,
                    &rollout_engines[0],
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    num_players,
                    mb_size,
                    cfg.lambda_kyoku,
                    cfg.gamma,
                    cfg.gae_lambda,
                    cfg.sim_claim_rho_max,
                    /*for_critic_pass=*/ true,
                    /*force_off_policy=*/ true,
                    alpha_split,
                )
                else {
                    unreachable!();
                };
                for eng in &rollout_engines {
                    eng.v2_pool_clear();
                }

                let pass_mode = if c_pass == 0 {
                    V2TrainMode::CriticWithPubAux
                } else {
                    V2TrainMode::CriticOnlyNoAux
                };
                let (cm, c_steps) = run_step2_critic_macro_steps(
                    pass_hanchans,
                    pass_cache,
                    &critic_targets,
                    pass_mode,
                    &critic_opt_cfg,
                    cfg,
                    num_players,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    &mut rng,
                );
                drop(critic_targets);
                total_optim_steps += c_steps;
                if c_pass == 0 {
                    critic_m.pub_value_loss = cm.pub_value_loss;
                    critic_m.aux_loss = cm.aux_loss;
                    if fresh_mat.take().is_some() {
                        trim_process_heap();
                    }
                } else if replay_mat.is_some() {
                    drop(replay_mat);
                    trim_process_heap();
                }
                let w_s = c_steps as f32;
                critic_m.q_oracle_loss += cm.q_oracle_loss * w_s;
                critic_m.table_value_loss += cm.table_value_loss * w_s;
                critic_m.critic_grad_norm += cm.critic_grad_norm * w_s;
                total_c_steps += c_steps;
            }
            if total_c_steps > 0 {
                let inv_cs = 1.0f32 / (total_c_steps as f32);
                critic_m.q_oracle_loss *= inv_cs;
                critic_m.table_value_loss *= inv_cs;
                critic_m.critic_grad_norm *= inv_cs;
            }
            for eng in &rollout_engines {
                eng.v2_pool_clear();
            }

            // Push fresh epoch Hanchans after sampling replay so `c_pass == 1` Only draws historical games.
            if cfg.critic_replay_games > 0 {
                for hc in &epoch_hanchans {
                    if critic_replay_buf.len() >= cfg.critic_replay_games {
                        critic_replay_buf.pop_front();
                    }
                    critic_replay_buf.push_back(Arc::clone(hc));
                }
            }

            // =========================================================================
            // Step 3: Per-Epoch Fixed EMA Update + Stage B End Hard-Sync Export
            // =========================================================================
            if is_critic_warmup {
                if epoch == cfg.warmup_critic_epochs {
                    trainer.v2_update_ema(0.0, /*include_actor=*/ false);
                    if let Some(ref sdir) = cfg.save_dir {
                        let warmed_ema = trainer.export_ema_weights();
                        save_safetensors_atomic(
                            &warmed_ema,
                            &sdir.join("stage_b_warmed_v3.safetensors"),
                            SafetensorsDtype::F32,
                            false,
                        )?;
                    }
                } else {
                    trainer.v2_update_ema(cfg.ema_decay, /*include_actor=*/ false);
                }
            } else {
                let cur_ema = if stage_c_idx <= t_stable_n {
                    cfg.ema_decay
                } else {
                    cfg.tail_ema_decay
                };
                trainer.v2_update_ema(cur_ema, /*include_actor=*/ true);
            }

            V2TrainMetrics {
                policy_loss: actor_m.policy_loss,
                q_oracle_loss: critic_m.q_oracle_loss,
                pub_value_loss: critic_m.pub_value_loss,
                table_value_loss: critic_m.table_value_loss,
                aux_loss: critic_m.aux_loss,
                policy_entropy: actor_m.policy_entropy,
                clip_fraction: actor_m.clip_fraction,
                top1_acc: actor_m.top1_acc,
                grad_norm: actor_m.grad_norm,
                critic_grad_norm: critic_m.critic_grad_norm,
            }
        };

        // Sync stripped live weights back to all `rollout_engines` for next epoch and return freed pages to OS
        let stripped_live = trainer.export_weights().strip_oracle_critic();
        for eng in &rollout_engines {
            eng.import_weights(&stripped_live)?;
        }
        trim_process_heap();

        let grad_secs = grad_t0.elapsed().as_secs_f64();
        if initial_metrics.is_none() {
            initial_metrics = Some(cur_metrics);
        }
        final_metrics = cur_metrics;

        // Optional historical EMA snapshot into `OpponentLeague` Only if PFSP league is enabled
        if use_league
            && !is_critic_warmup
            && cfg.league_snapshot_interval > 0
            && stage_c_idx.is_multiple_of(cfg.league_snapshot_interval)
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

        // Export tail checkpoints during `FTT` Eq. (C.3) annealing tail (`i > T_stable`)
        if !is_critic_warmup
            && stage_c_idx > t_stable_n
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
                        label: format!(
                            "Entered FTT Eq.(C.3) Annealing Tail (EMA={}) at epoch {epoch}",
                            cfg.tail_ema_decay
                        ),
                        value: None,
                    },
                    1,
                );
            }
            let interval = cfg.tail_save_interval.max(1);
            if (stage_c_idx - t_stable_n - 1).is_multiple_of(interval) || epoch == cfg.epochs {
                let tail_p = sdir.join(format!("tail_epoch_{epoch:04}.safetensors"));
                let ema_w = trainer.export_ema_weights();
                save_safetensors_atomic(&ema_w, &tail_p, SafetensorsDtype::F32, false)?;
                if !tail_checkpoints_saved.contains(&tail_p) {
                    tail_checkpoints_saved.push(tail_p);
                }
            }
        }

        let ep_secs = ep_t0.elapsed().as_secs_f64().max(1e-6);
        let elapsed_total = elapsed_offset + wall_start.elapsed().as_secs_f64();
        let rem_epochs = cfg.epochs.saturating_sub(epoch);
        let eta_sec = (rem_epochs > 0).then_some(ep_secs * (rem_epochs as f64));
        let stage_tag = if is_critic_warmup {
            "CRITIC_WARMUP"
        } else {
            "VRPO"
        };

        let ent_range_str = if !is_critic_warmup && cfg.alpha_min + 1e-7 < cfg.alpha_max {
            format!(" ent_lo={latest_low_alpha_ent:.3} ent_hi={latest_high_alpha_ent:.3}")
        } else {
            String::new()
        };
        eprintln!(
            "[v2-vrpo] ep {epoch}/{} ({stage_tag}, f={f_anneal:.3}) | sp={sp_secs:.2}s grad={grad_secs:.2}s | pol={:.4} q_ora={:.4} pub_v={:.4} tbl_v={:.4} aux={:.4} | ent={:.3}{ent_range_str} adv_std={:.4} (raw={:.4}) clip1={:.2}% clip2+={:.2}% gn_a={:.3} gn_c={:.3}",
            cfg.epochs,
            cur_metrics.policy_loss,
            cur_metrics.q_oracle_loss,
            cur_metrics.pub_value_loss,
            cur_metrics.table_value_loss,
            cur_metrics.aux_loss,
            cur_metrics.policy_entropy,
            last_adv_std_norm,
            last_adv_std_raw,
            last_macro_step1_clip_frac * 100.0,
            last_macro_steps_2_to_m_clip_frac * 100.0,
            cur_metrics.grad_norm,
            cur_metrics.critic_grad_norm,
        );

        let effective_lr = if is_critic_warmup {
            cur_critic_lr
        } else {
            cur_actor_lr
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
                critic_grad_norm: Some(cur_metrics.critic_grad_norm),
                top1_acc: Some(cur_metrics.top1_acc),
                val_policy_loss: None,
                learner_elo: use_league.then(|| league.learner_elo()),
                in_warmup: is_critic_warmup,
            },
            1,
        )?;

        // Periodic N-seat symmetric cross-gen / same-gen duplicate AIVAT evaluation
        if !is_critic_warmup && cfg.eval_interval > 0 && epoch.is_multiple_of(cfg.eval_interval) {
            let ema_eval_w = trainer.export_ema_weights().strip_oracle_critic();
            let mut cand_clients: Vec<BatchClient> = Vec::with_capacity(eval_device_ids.len());
            for &dev_id in eval_device_ids {
                let ema_eval_eng = Arc::new(InferenceEngine::from_weights_on_device(
                    ema_eval_w.clone(),
                    cfg.use_cuda,
                    dev_id,
                    cfg.use_bf16,
                )?);
                cand_clients.push(BatchClient::direct(ema_eval_eng));
            }
            drop(ema_eval_w);
            let eval_shards: Vec<(&BatchClient, &BatchClient)> = cand_clients
                .iter()
                .zip(eval_anchor_clients.iter())
                .collect();
            let fallback_sanma_eval = [(
                "tenhou-sanma-hanchan".to_string(),
                RulesetConfig::tenhou_sanma_hanchan(),
            )];
            let using_fallback_sanma =
                is_sanma && cfg.eval_rulesets.iter().any(|(_, rs)| !rs.is_sanma());
            let active_eval_rulesets: &[(String, RulesetConfig)] = if using_fallback_sanma {
                &fallback_sanma_eval
            } else {
                &cfg.eval_rulesets
            };
            for (r_idx, (r_name, ruleset)) in active_eval_rulesets.iter().enumerate() {
                let r_wall_sets = if !using_fallback_sanma {
                    cfg.eval_ruleset_wall_sets
                        .get(r_idx)
                        .copied()
                        .flatten()
                        .unwrap_or(cfg.eval_wall_sets)
                } else {
                    cfg.eval_wall_sets
                }
                .max(1);
                let dup_cfg = DuplicateConfig {
                    num_wall_sets: r_wall_sets,
                    ruleset: *ruleset,
                    base_seed: cfg
                        .seed
                        .wrapping_add((epoch as u64) * 100_003 + (r_idx as u64) * 7_919),
                    gating: InferenceGatingConfig::default(),
                    ..DuplicateConfig::default()
                };
                let rep = evaluate_duplicate_4seat_distributed_sharded(
                    &eval_shards,
                    &dup_cfg,
                    coordinator.as_ref(),
                );
                eprintln!(
                    "[v2-vrpo-eval] ep {epoch} ({r_name}, {} games) | AIVAT_u={:+.4} (±{:.4}) raw_u={:+.4} | 7dan_AIVAT={:+.1}pt rank={:.3} | dealin={:.1}%",
                    rep.total_games,
                    rep.aivat_utility,
                    1.96 * rep.paired_se_aivat_utility,
                    rep.mean_utility,
                    rep.aivat_tenhou_7dan_pt_ev,
                    rep.mean_rank,
                    rep.challenger_stats.deal_in_rate * 100.0,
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
            if let Some(ref coord) = coordinator {
                coord.clear_v2_rollout_pool_and_set_idle();
            }
            drop(cand_clients);
            for ac in &eval_anchor_clients {
                ac.engine().v2_pool_clear();
            }
            for eng in &rollout_engines {
                eng.v2_pool_clear();
            }
        }

        // Atomic checkpoint save (`latest_ema.safetensors`, `latest_deploy_bf16.safetensors`, + full `resume/`)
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
            if cfg.critic_replay_games > 0 {
                save_v2_critic_replay_atomic(sdir, &critic_replay_buf)?;
            }
            save_rl_checkpoint(
                sdir,
                "v2-ftt-whole-table-vrpo",
                &trainer,
                Some(&ema_w),
                eval_anchor_clients[0].engine(),
                Some(eval_anchor_clients[0].engine()),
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
        coord.clear_v2_rollout_pool_and_set_idle();
    }
    for eng in &rollout_engines {
        eng.v2_pool_clear();
    }

    let final_ema = trainer.export_ema_weights();
    let effective_output_dtype = if !cfg.strip_oracle_critic_on_output
        && final_ema.config.has_oracle_critic
        && cfg.output_dtype == SafetensorsDtype::BF16
    {
        eprintln!(
            "[v2-vrpo] Notice: preserving SafetensorsDtype::F32 for unstripped checkpoint {} so ftt.q_oracle.* stays lossless (pass --strip-oracle-critic for BF16 deploy export)",
            cfg.output_path.display()
        );
        SafetensorsDtype::F32
    } else {
        cfg.output_dtype
    };
    save_safetensors_atomic(
        &final_ema,
        &cfg.output_path,
        effective_output_dtype,
        cfg.strip_oracle_critic_on_output,
    )?;
    telemetry.flush_html()?;

    Ok(V2VrpoReport {
        epochs_completed: cfg.epochs,
        critic_warmup_epochs_run,
        vrpo_rl_epochs_run,
        total_games,
        total_kyokus,
        total_optim_steps,
        initial_metrics: initial_metrics.unwrap_or(final_metrics),
        final_metrics,
        last_adv_std_raw,
        last_adv_std_norm,
        last_macro_step1_clip_frac,
        last_macro_steps_2_to_m_clip_frac,
        low_alpha_entropy: latest_low_alpha_ent,
        high_alpha_entropy: latest_high_alpha_ent,
        last_pre_step1_q_oracle_hash,
        last_post_step1_q_oracle_hash,
        tail_checkpoints_saved,
        output_path: cfg.output_path.clone(),
    })
}
