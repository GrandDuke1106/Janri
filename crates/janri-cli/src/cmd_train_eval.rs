use crate::bot::build_optional_search_config_with_tuning;
use crate::cli_args::*;
use anyhow::{Context, Result, bail};
use janri_arena::{
    BatchClient, BatchInferenceQueue, DuplicateConfig, DuplicateParticipant, ExternalMjaiPool,
    RulesetMixConfig, SeatAssignmentConfig, WorkerCoordinator, WorkerCoordinatorConfig,
    evaluate_duplicate_4seat_distributed_sharded, evaluate_duplicate_mixed,
};
use janri_core::RulesetConfig;
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    SafetensorsDtype,
};
use janri_train::{
    ShardPackConfig, SoupConfig, V1MpoConfig, V1PpoConfig, V1SlConfig, V2ShardPackConfig,
    V2SlConfig, V2VrpoConfig, discover_soup_candidates, pack_mjson_to_jshards,
    pack_tenhou_to_v2_shards, run_greedy_model_soup, run_v1_mpo, run_v1_ppo, run_v1_sl, run_v2_sl,
    run_v2_vrpo,
};
use std::fs;
use std::sync::Arc;
use std::time::Instant;

pub(crate) fn run_eval_duplicate(args: EvalDuplicateArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            if !matches!(args.mode.as_str(), "1v3" | "4seat" | "1v2" | "3seat") {
                bail!(
                    "unsupported --mode '{}': expected `1v3`/`4seat` (4P) or `1v2`/`3seat` (3P Sanma)",
                    args.mode
                );
            }
            if args.challenger.is_some() == args.challenger_mjai_cmd.is_some() {
                bail!(
                    "specify exactly one of `--challenger <PATH>` or `--challenger-mjai-cmd <CMD>`"
                );
            }
            if args.anchor.is_some() == args.anchor_mjai_cmd.is_some() {
                bail!("specify exactly one of `--anchor <PATH>` or `--anchor-mjai-cmd <CMD>`");
            }
            let has_external_mjai =
                args.challenger_mjai_cmd.is_some() || args.anchor_mjai_cmd.is_some();
            if has_external_mjai && args.worker_listen.is_some() {
                bail!(
                    "`--worker-listen` distributed GPU workers cannot be combined with local external `*-mjai-cmd` subprocesses"
                );
            }

            let use_cuda = effective_use_cuda(args.cuda);
            let mut cand_w_opt = match &args.challenger {
                Some(p) => Some(JanriWeights::load_safetensors(p)?.strip_oracle_critic()),
                None => None,
            };
            let mut base_w_opt = match &args.anchor {
                Some(p) if args.challenger.as_ref() != Some(p) => {
                    Some(JanriWeights::load_safetensors(p)?.strip_oracle_critic())
                }
                _ => None,
            };

            let auto_sanma = args.sanma
                || cand_w_opt.as_ref().is_some_and(|w| w.config.is_sanma())
                || base_w_opt.as_ref().is_some_and(|w| w.config.is_sanma())
                || matches!(args.mode.as_str(), "1v2" | "3seat");
            let (ruleset_label, ruleset) = match args.ruleset.as_deref() {
                Some(rs) => (rs.to_string(), parse_ruleset_name(rs)?),
                None if auto_sanma => (
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ),
                None => (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
            };

            if let Some(ref mut cand_w) = cand_w_opt {
                if ruleset.is_sanma() {
                    if cand_w.config.generation != ModelGeneration::V2 {
                        bail!(
                            "3-player Sanma eval-duplicate Challenger must be ModelGeneration::V2"
                        );
                    }
                    cand_w.adapt_4p_to_3p_sanma()?;
                } else if cand_w.config.is_sanma() {
                    bail!(
                        "Challenger '{}' is a 3-player Sanma model (num_players=3), cannot evaluate on 4-player ruleset '{}'",
                        args.challenger.as_ref().unwrap().display(),
                        ruleset_label
                    );
                }
            }
            if let Some(ref mut base_w) = base_w_opt {
                if ruleset.is_sanma() {
                    if base_w.config.generation != ModelGeneration::V2 {
                        bail!("3-player Sanma eval-duplicate Anchor must be ModelGeneration::V2");
                    }
                    base_w.adapt_4p_to_3p_sanma()?;
                } else if base_w.config.is_sanma() {
                    bail!(
                        "Anchor '{}' is a 3-player Sanma model (num_players=3), cannot evaluate on 4-player ruleset '{}'",
                        args.anchor.as_ref().unwrap().display(),
                        ruleset_label
                    );
                }
            }

            let gpu_ids = parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?;
            let eval_device_ids: &[usize] = if has_external_mjai {
                &gpu_ids[..1]
            } else {
                &gpu_ids
            };
            let cand_engines: Vec<Arc<InferenceEngine>> = match cand_w_opt {
                Some(w) => {
                    let mut v = Vec::with_capacity(eval_device_ids.len());
                    for &dev_id in eval_device_ids {
                        v.push(Arc::new(InferenceEngine::from_weights_on_device(
                            w.clone(),
                            use_cuda,
                            dev_id,
                            args.bf16,
                        )?));
                    }
                    v
                }
                None => Vec::new(),
            };
            let base_engines: Vec<Arc<InferenceEngine>> =
                if args.challenger.is_some() && args.challenger == args.anchor {
                    cand_engines.clone()
                } else {
                    match base_w_opt {
                        Some(w) => {
                            let mut v = Vec::with_capacity(eval_device_ids.len());
                            for &dev_id in eval_device_ids {
                                v.push(Arc::new(InferenceEngine::from_weights_on_device(
                                    w.clone(),
                                    use_cuda,
                                    dev_id,
                                    args.bf16,
                                )?));
                            }
                            v
                        }
                        None => Vec::new(),
                    }
                };
            let cand_eng_opt: Option<Arc<InferenceEngine>> = cand_engines.first().cloned();
            let base_eng_opt: Option<Arc<InferenceEngine>> = base_engines.first().cloned();
            let explicit_aivat_eng: Option<Arc<InferenceEngine>> = match &args.aivat_weights {
                Some(p) => {
                    let mut aw = JanriWeights::load_safetensors(p)?.strip_oracle_critic();
                    if ruleset.is_sanma() {
                        if aw.config.generation != ModelGeneration::V2 {
                            bail!("3-player Sanma --aivat-weights must be ModelGeneration::V2");
                        }
                        aw.adapt_4p_to_3p_sanma()?;
                    }
                    Some(Arc::new(InferenceEngine::from_weights_on_device(
                        aw,
                        use_cuda,
                        gpu_ids[0],
                        args.bf16,
                    )?))
                }
                None => None,
            };

            let challenger_search = build_optional_search_config_with_tuning(
                args.challenger_search_worlds,
                args.challenger_search_depth,
                args.challenger_search_budget_ms,
                args.search_tuning,
            );
            let cfg = DuplicateConfig {
                num_wall_sets: args.duplicate_seeds,
                ruleset,
                base_seed: args.base_seed,
                gating: InferenceGatingConfig {
                    deal_in_risk_penalty: args.deal_in_penalty,
                    enable_all_last_minogashi_gate: args.minogashi_gate,
                },
                anchor_gating: InferenceGatingConfig {
                    deal_in_risk_penalty: args.anchor_deal_in_penalty,
                    enable_all_last_minogashi_gate: args.anchor_minogashi_gate,
                },
                challenger_search,
                anchor_zero_cond: args.anchor_zero_cond,
            };

            let t0 = Instant::now();
            let report = if has_external_mjai {
                let cand_part = match (&cand_eng_opt, &args.challenger_mjai_cmd) {
                    (Some(eng), _) => DuplicateParticipant::Native(Arc::clone(eng)),
                    (None, Some(cmd)) => {
                        DuplicateParticipant::ExternalMjai(Arc::new(ExternalMjaiPool::new(cmd)?))
                    }
                    _ => unreachable!(),
                };
                let base_part = if args.challenger_mjai_cmd.is_some()
                    && args.challenger_mjai_cmd == args.anchor_mjai_cmd
                {
                    cand_part.clone()
                } else {
                    match (&base_eng_opt, &args.anchor_mjai_cmd) {
                        (Some(eng), _) => DuplicateParticipant::Native(Arc::clone(eng)),
                        (None, Some(cmd)) => DuplicateParticipant::ExternalMjai(Arc::new(
                            ExternalMjaiPool::new(cmd)?,
                        )),
                        _ => unreachable!(),
                    }
                };
                evaluate_duplicate_mixed(
                    &cand_part,
                    &base_part,
                    &cfg,
                    args.num_envs,
                    explicit_aivat_eng.as_ref(),
                )?
            } else {
                let coordinator = match &args.worker_listen {
                    Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
                        listen_addr: addr.clone(),
                        auth_token: args.worker_token.clone(),
                        wire_bf16: args.bf16,
                        ..WorkerCoordinatorConfig::default()
                    })?),
                    None => None,
                };
                let mut _cand_queues: Vec<BatchInferenceQueue> = Vec::new();
                let mut _base_queues: Vec<BatchInferenceQueue> = Vec::new();
                let (cand_clients, base_clients): (Vec<BatchClient>, Vec<BatchClient>) =
                    if challenger_search.is_some() {
                        let n_shards = cand_engines.len().max(1);
                        let active_games = args
                            .duplicate_seeds
                            .max(1)
                            .saturating_mul(ruleset.active_players());
                        let worker_threads = rayon::current_num_threads().max(1);
                        let max_in_flight = (args
                            .num_envs
                            .min(active_games)
                            .min(worker_threads)
                            .clamp(1, 512)
                            / n_shards)
                            .max(1);
                        let cand_cap = (max_in_flight / 2).max(1);
                        let mut ccs = Vec::with_capacity(cand_engines.len());
                        let mut bcs = Vec::with_capacity(base_engines.len());
                        for (c_eng, b_eng) in cand_engines.into_iter().zip(base_engines) {
                            let cq = BatchInferenceQueue::new(c_eng, cand_cap, 120);
                            let bq = BatchInferenceQueue::new(b_eng, max_in_flight, 120);
                            ccs.push(cq.client());
                            bcs.push(bq.client());
                            _cand_queues.push(cq);
                            _base_queues.push(bq);
                        }
                        (ccs, bcs)
                    } else {
                        (
                            cand_engines.into_iter().map(BatchClient::direct).collect(),
                            base_engines.into_iter().map(BatchClient::direct).collect(),
                        )
                    };
                let shard_refs: Vec<(&BatchClient, &BatchClient)> = cand_clients
                    .iter()
                    .zip(base_clients.iter())
                    .collect();
                evaluate_duplicate_4seat_distributed_sharded(
                    &shard_refs,
                    &cfg,
                    coordinator.as_ref(),
                )
            };
            let elapsed = t0.elapsed().as_secs_f64();

            let json_out = serde_json::to_string_pretty(&report)?;
            println!("{json_out}");
            eprintln!(
                "[janri-eval] completed {} games ({} duplicate wall clusters) in {:.2}s | Δu = {:+.4} ± {:.4} (AIVAT {:+.4} ± {:.4}) | Tenhou 7d = {:+.2} ± {:.2} pt (AIVAT {:+.2} ± {:.2} pt) | mean rank = {:.4} | win/deal/call/riichi = {:.1}%/{:.1}%/{:.1}%/{:.1}%{}",
                report.total_games,
                report.num_wall_sets,
                elapsed,
                report.mean_utility,
                1.96 * report.paired_se_utility,
                report.aivat_utility,
                1.96 * report.paired_se_aivat_utility,
                report.tenhou_7dan_pt_ev,
                1.96 * report.paired_se_tenhou_7dan_pt,
                report.aivat_tenhou_7dan_pt_ev,
                1.96 * report.paired_se_aivat_tenhou_7dan_pt,
                report.mean_rank,
                report.challenger_stats.win_rate * 100.0,
                report.challenger_stats.deal_in_rate * 100.0,
                report.challenger_stats.call_rate * 100.0,
                report.challenger_stats.riichi_rate * 100.0,
                if report.challenger_search_triggered_decisions > 0 {
                    format!(
                        " | search_trig = {:.2}%",
                        report.search_trigger_rate * 100.0
                    )
                } else {
                    String::new()
                },
            );
            if let Some(out_path) = args.output {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, json_out)?;
            }
            if let Some(md_path) = args.markdown_out {
                if let Some(parent) = md_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                let default_cand_lbl = args
                    .challenger
                    .as_ref()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
                    .or_else(|| args.challenger_mjai_cmd.clone())
                    .unwrap_or_else(|| "challenger".to_string());
                let raw_base_lbl = args
                    .anchor
                    .as_ref()
                    .and_then(|p| p.file_stem())
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
                    .or_else(|| args.anchor_mjai_cmd.clone())
                    .unwrap_or_else(|| "anchor".to_string());
                let default_base_lbl = if args.anchor_zero_cond {
                    format!("{raw_base_lbl} (Δw=0)")
                } else {
                    raw_base_lbl
                };
                let cand_lbl = args.challenger_label.unwrap_or(default_cand_lbl);
                let base_lbl = args.anchor_label.unwrap_or(default_base_lbl);
                let md_text = report.render_markdown_details(&cand_lbl, &base_lbl, &ruleset_label);
                fs::write(&md_path, md_text)?;
            }
            Ok(())

}

pub(crate) fn run_train_pack_jshards(args: TrainPackJshardsArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let rules = parse_ruleset_name(&args.ruleset)?;
            let (train_out_dir, val_out_dir) = match args.val_out_dir {
                Some(vdir) => (args.out_dir.clone(), Some(vdir)),
                None if args.val_split_ratio > 0.0 => {
                    (args.out_dir.join("train"), Some(args.out_dir.join("val")))
                }
                None => (args.out_dir.clone(), None),
            };
            let cfg = ShardPackConfig {
                input_paths: args.mjson_dir,
                train_out_dir,
                val_out_dir,
                records_per_shard: args.records_per_shard,
                require_tenhou_phoenix: args.require_phoenix,
                min_year: args.min_year,
                max_year: args.max_year,
                val_split_ratio: args.val_split_ratio,
                chronological: args.chronological,
                rules,
            };
            let report = pack_mjson_to_jshards(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_train_v1_sl(args: TrainV1SlArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let model_config = if args.tiny_smoke {
                ModelConfig::tiny_smoke(ModelGeneration::V1)
            } else {
                ModelConfig::v1_default()
            };
            let cfg = V1SlConfig {
                shard_paths: args.jshard_dir,
                val_shard_paths: args.val_jshard_dir,
                model_config,
                batch_size: args.batch_size,
                stream_buffer_records: args.stream_buffer_records,
                peak_lr: args.peak_lr,
                min_lr: args.min_lr,
                warmup_steps: args.warmup_steps,
                max_steps: args.max_steps,
                weight_decay: args.weight_decay,
                ema_decay: args.ema_decay,
                wait_pos_weight: args.wait_pos_weight,
                value_loss_coef: args.value_loss_coef,
                wait_loss_coef: args.wait_loss_coef,
                max_grad_norm: args.max_grad_norm,
                suit_augment: args.suit_augment,
                use_cuda: effective_use_cuda(args.cuda),
                cuda_devices: parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?,
                use_bf16: args.bf16,
                allow_pure_cpu_smoke: args.allow_pure_cpu_smoke || args.tiny_smoke,
                seed: args.seed,
                save_dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                init_weights: args.init_weights,
                val_interval: args.val_interval,
                val_max_records: args.val_max_records,
                checkpoint_interval: args.checkpoint_interval,
                resume: args.resume,
                save_dir: args.save_dir,
                output_path: args.output,
            };
            let report = run_v1_sl(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_train_v1_mpo(args: TrainV1MpoArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let cfg = V1MpoConfig {
                shard_paths: args.jshard_dir,
                sl_anchor_path: args.init_weights,
                beta_mpo: args.beta_mpo,
                lambda_shrink: args.lambda_shrink,
                batch_size: args.batch_size,
                stream_buffer_records: args.stream_buffer_records,
                peak_lr: args.peak_lr,
                min_lr: args.min_lr,
                warmup_steps: args.warmup_steps,
                max_steps: args.max_steps,
                llrd_decay: args.llrd_decay,
                wd_backbone: args.wd_backbone,
                wd_critic: args.wd_critic,
                ema_decay: args.ema_decay,
                max_grad_norm: args.max_grad_norm,
                suit_augment: args.suit_augment,
                use_cuda: effective_use_cuda(args.cuda),
                cuda_devices: parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?,
                use_bf16: args.bf16,
                allow_pure_cpu_smoke: args.allow_pure_cpu_smoke || args.tiny_smoke,
                seed: args.seed,
                save_dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                checkpoint_interval: args.checkpoint_interval,
                resume: args.resume,
                save_dir: args.save_dir,
                output_path: args.output,
            };
            let report = run_v1_mpo(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_train_v1_ppo(args: TrainV1PpoArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let model_config = if args.tiny_smoke {
                ModelConfig::tiny_smoke(ModelGeneration::V1)
            } else {
                ModelConfig::v1_default()
            };
            let seat_assignment = SeatAssignmentConfig {
                self_play_seat_prob: (1.0 - args.pfsp_ratio).clamp(0.0, 1.0),
                pfsp_power: args.pfsp_power,
                min_learner_seats: args.min_learner_seats.clamp(1, 4),
                examiner_floor_prob: args.examiner_floor_prob.clamp(0.0, 1.0),
                active_cohort_size: args.active_league_cohort,
            };
            let cfg = V1PpoConfig {
                init_weights_path: args.init_weights,
                model_config,
                epochs: args.epochs,
                games_per_epoch: args.num_envs,
                batch_size: args.batch_size,
                ppo_epochs_per_rollout: args.ppo_epochs.max(1),
                lr_top_backbone: args.lr_top_backbone,
                lr_policy: args.lr_policy,
                lr_critic: args.lr_critic,
                llrd_decay: args.llrd_decay,
                wd_backbone: args.wd_backbone,
                wd_critic: args.wd_critic,
                gamma: args.gamma,
                gae_lambda: args.gae_lambda,
                clip_eps: args.clip_eps,
                beta_kl: args.beta_kl,
                ema_decay: args.ema_decay,
                tail_fraction: args.tail_fraction,
                tail_lr_scale: args.tail_lr_scale,
                tail_ema_decay: args.tail_ema_decay,
                tail_save_interval: args.tail_save_interval,
                max_tail_checkpoints: args.max_tail_checkpoints,
                temperature: args.temperature,
                max_grad_norm: args.max_grad_norm,
                seat_assignment,
                examiner_weights_path: args.examiner_weights,
                examiner_floor_end_prob: args.examiner_floor_end_prob,
                ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                magnet_update_interval: args.magnet_update_interval,
                magnet_eval_wall_sets: args.magnet_eval_wall_sets.unwrap_or(if args.tiny_smoke {
                    1
                } else {
                    128
                }),
                league_snapshot_interval: args.league_snapshot_interval,
                max_league_snapshots: args.max_league_snapshots,
                use_cuda: effective_use_cuda(args.cuda),
                cuda_device: args.cuda_device,
                use_bf16: args.bf16,
                allow_pure_cpu_smoke: args.allow_pure_cpu_smoke || args.tiny_smoke,
                worker_listen: args.worker_listen,
                worker_token: args.worker_token,
                worker_sync_every: args.worker_sync_every.max(1),
                seed: args.seed,
                save_dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                eval_anchor_path: args.eval_anchor,
                eval_interval: args
                    .eval_interval
                    .unwrap_or(if args.tiny_smoke { 0 } else { 25 }),
                eval_wall_sets: args.eval_wall_sets,
                checkpoint_interval: args.checkpoint_interval,
                resume: args.resume,
                resume_dir: args.resume_dir,
                save_dir: args.save_dir,
                output_path: args.output,
            };
            let report = run_v1_ppo(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_train_pack_v2_shards(args: TrainPackV2ShardsArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma => RulesetConfig::tenhou_sanma_hanchan(),
                None => RulesetConfig::tenhou_hanchan(),
            };
            let train_out_dir = args.out_dir.join("train");
            let val_out_dir = args.val_out_dir.unwrap_or_else(|| args.out_dir.join("val"));
            let cfg = V2ShardPackConfig {
                input_paths: args.mjson_dir,
                train_out_dir,
                val_out_dir,
                games_per_shard: args.games_per_shard,
                require_tenhou_phoenix: args.require_phoenix,
                min_year: args.min_year,
                max_train_year: Some(args.max_train_year),
                fallback_val_ratio: args.fallback_val_ratio,
                max_games: args.max_games,
                rules,
                seed: args.seed,
            };
            let report = pack_tenhou_to_v2_shards(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_train_v2_sl(args: TrainV2SlArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma => RulesetConfig::tenhou_sanma_hanchan(),
                None => RulesetConfig::tenhou_hanchan(),
            };
            let is_sanma = args.sanma || rules.is_sanma();
            let model_config = match (is_sanma, args.tiny_smoke) {
                (true, true) => ModelConfig::tiny_sanma_smoke(),
                (true, false) => ModelConfig::v2_sanma_default(),
                (false, true) => ModelConfig::tiny_smoke(ModelGeneration::V2),
                (false, false) => ModelConfig::v2_default(),
            };
            let cfg = V2SlConfig {
                train_shard_paths: args.shard_dir,
                val_shard_paths: args.val_shard_dir,
                init_weights_path: args.init_weights,
                model_config,
                microbatch_kyokus: args.microbatch_kyokus,
                grad_accum_per_gpu: args.grad_accum_per_gpu,
                max_steps: args.max_steps,
                warmup_steps: args.warmup_steps,
                peak_muon_lr: args.peak_muon_lr,
                min_muon_lr: args.min_muon_lr,
                peak_adamw_actor_lr: args.peak_lr_actor,
                peak_adamw_critic_lr: args.peak_lr_critic,
                muon_momentum: args.muon_momentum,
                actor_weight_decay: args.wd_actor,
                critic_weight_decay: args.wd_critic,
                q_loss_coef: args.q_loss_coef,
                aux_loss_coef: args.aux_loss_coef,
                max_grad_norm: args.max_grad_norm,
                ema_decay: args.ema_decay,
                tail_ema_decay: args.tail_ema_decay,
                elite_tail_fraction: args.elite_tail_fraction,
                elite_mix_prob: args.elite_mix_prob,
                elite_min_year: args.elite_min_year,
                elite_min_eb_pt: args.elite_min_eb_pt,
                suit_augment: !args.no_suit_augment,
                alpha_min: args.alpha_min,
                alpha_max: args.alpha_max,
                val_interval: args.val_interval,
                max_val_kyokus: args.max_val_kyokus,
                eval_anchor_path: args.eval_anchor,
                eval_interval: args.eval_interval,
                eval_wall_sets: args.eval_wall_sets,
                log_interval: args.log_interval,
                checkpoint_interval: args.checkpoint_interval,
                resume: args.resume,
                save_dir: args.save_dir,
                use_cuda: effective_use_cuda(args.cuda),
                cuda_devices: parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?,
                use_bf16: args.bf16,
                allow_pure_cpu_smoke: args.allow_pure_cpu_smoke || args.tiny_smoke,
                rules,
                seed: args.seed,
                output_dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                strip_oracle_critic_on_output: args.strip_oracle_critic,
                output_path: args.output,
            };
            let report = run_v2_sl(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn parse_eval_rulesets_with_wall_sets(
    rs_list: &str,
    is_sanma: bool,
) -> Result<(Vec<(String, RulesetConfig)>, Vec<Option<usize>>)> {
    let mut eval_rulesets = Vec::new();
    let mut eval_ruleset_wall_sets = Vec::new();
    for item in rs_list.split(',') {
        let t = item.trim();
        if t.is_empty() {
            continue;
        }
        let (name_part, opt_ws) = if let Some((n, ws_str)) = t.split_once(':') {
            let ws_trimmed = ws_str.trim();
            let ws = ws_trimmed.parse::<usize>().with_context(|| {
                format!("invalid wall-set count '{ws_trimmed}' in --eval-rulesets item '{t}'")
            })?;
            if ws == 0 {
                bail!("--eval-rulesets item '{t}' wall-set count must be >= 1");
            }
            (n.trim(), Some(ws))
        } else {
            (t, None)
        };
        let rs = parse_ruleset_name(name_part)?;
        if rs.is_sanma() != is_sanma {
            bail!(
                "--eval-rulesets '{}' num_players ({}) mismatches train-v2-vrpo mode (is_sanma={is_sanma})",
                name_part,
                rs.num_players
            );
        }
        eval_rulesets.push((name_part.to_string(), rs));
        eval_ruleset_wall_sets.push(opt_ws);
    }
    if eval_rulesets.is_empty() {
        bail!("--eval-rulesets must specify at least 1 ruleset");
    }
    Ok((eval_rulesets, eval_ruleset_wall_sets))
}

pub(crate) fn run_train_v2_vrpo(args: TrainV2VrpoArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let ruleset_mix = parse_ruleset_mix(
                args.rulesets.as_deref(),
                args.ruleset_probs.as_deref(),
                args.sanma,
            )?;
            let is_sanma = args.sanma || ruleset_mix.is_sanma;
            let model_config = match (is_sanma, args.tiny_smoke) {
                (true, true) => ModelConfig::tiny_sanma_smoke(),
                (true, false) => ModelConfig::v2_sanma_default(),
                (false, true) => ModelConfig::tiny_smoke(ModelGeneration::V2),
                (false, false) => ModelConfig::v2_default(),
            };
            let warmup_critic_epochs = match args.warmup_critic_epochs {
                Some(n) => n,
                None if args.tiny_smoke => 0,
                None => 48,
            };
            let (eval_rulesets, eval_ruleset_wall_sets) = if let Some(ref rs_list) =
                args.eval_rulesets
            {
                parse_eval_rulesets_with_wall_sets(rs_list, is_sanma)?
            } else if is_sanma {
                (
                    vec![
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
                    Vec::new(),
                )
            } else {
                (
                    vec![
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
                    Vec::new(),
                )
            };
            let pfsp_ratio = args.pfsp_ratio.clamp(0.0, 1.0);
            let worker_sync_every = args.worker_sync_every.unwrap_or(1).max(1);
            let critic_passes = args
                .critic_passes
                .unwrap_or(if args.tiny_smoke { 1 } else { 2 });

            let max_table_seats = if is_sanma { 3 } else { 4 };
            let seat_assignment = SeatAssignmentConfig {
                self_play_seat_prob: (1.0 - pfsp_ratio).clamp(0.0, 1.0),
                pfsp_power: args.pfsp_power,
                min_learner_seats: if pfsp_ratio <= 0.0 {
                    max_table_seats
                } else {
                    args.min_learner_seats.clamp(1, max_table_seats)
                },
                examiner_floor_prob: if pfsp_ratio <= 0.0 {
                    0.0
                } else {
                    args.examiner_floor_prob.clamp(0.0, 1.0)
                },
                active_cohort_size: args.active_league_cohort,
            };
            let cfg = V2VrpoConfig {
                init_weights_path: args.init_weights,
                warmup_critic_epochs,
                t_stable: args.t_stable.max(1),
                epochs: args.epochs,
                games_per_epoch: args.games_per_epoch.max(1),
                max_concurrent_tables: args.max_concurrent_tables.max(1),
                actor_macro_steps: args.actor_macro_steps.max(1),
                critic_macro_steps: args.critic_macro_steps.max(1),
                microbatch_kyokus: args.microbatch_kyokus.max(1),
                ppo_epochs_per_rollout: args.ppo_epochs.max(1),
                critic_passes,
                critic_replay_games: args.critic_replay_games,
                alpha_min: args.alpha_min,
                alpha_max: args.alpha_max,
                lambda_kyoku: args.lambda_kyoku.clamp(0.0, 1.0),
                gamma: args.gamma,
                gae_lambda: args.gae_lambda,
                sim_claim_rho_max: args.sim_claim_rho_max.max(1.0),
                q_loss_coef: args.q_loss_coef,
                aux_loss_coef: args.aux_loss_coef,
                actor_lr: args.actor_lr,
                critic_lr: args.critic_lr,
                muon_momentum: 0.95,
                muon_wd: args.muon_wd,
                max_grad_norm: args.max_grad_norm,
                ema_decay: args.ema_decay,
                tail_ema_decay: args.tail_ema_decay,
                tail_save_interval: args.tail_save_interval.max(1),
                ruleset_mix,
                seat_assignment,
                league_snapshot_interval: if pfsp_ratio <= 0.0 {
                    0
                } else {
                    args.league_snapshot_interval
                },
                max_league_snapshots: args.max_league_snapshots,
                examiner_weights_path: args.examiner_weights,
                examiner_retire_epochs: if args.no_examiner_retire {
                    None
                } else {
                    Some(args.examiner_retire_epochs)
                },
                model_config,
                use_cuda: effective_use_cuda(args.cuda),
                cuda_device: args.cuda_device,
                cuda_devices: parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?,
                use_bf16: args.bf16,
                worker_listen: args.worker_listen,
                worker_token: args.worker_token,
                worker_sync_every,
                allow_pure_cpu_smoke: args.allow_pure_cpu_smoke || args.tiny_smoke,
                seed: args.seed,
                eval_anchor_path: args.eval_anchor,
                eval_interval: args
                    .eval_interval
                    .unwrap_or(if args.tiny_smoke { 0 } else { 100 }),
                eval_wall_sets: args.eval_wall_sets,
                eval_rulesets,
                eval_ruleset_wall_sets,
                checkpoint_interval: args.checkpoint_interval,
                resume: args.resume,
                resume_dir: args.resume_dir,
                save_dir: args.save_dir,
                output_dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                strip_oracle_critic_on_output: !args.keep_oracle_critic,
                output_path: args.output,
                verify_epoch_state_locks: args.verify_epoch_state_locks,
                materialize_cache_max_games: args.materialize_cache_max_games,
                max_uncheckpointed_bt: if args.force_grad_checkpoint {
                    0
                } else {
                    args.max_uncheckpointed_bt
                },
            };
            let report = run_v2_vrpo(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}

pub(crate) fn run_soup(args: SoupArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let detected_sanma = if args.sanma {
                true
            } else if let Some(ref ap) = args.anchor {
                JanriWeights::load_safetensors(ap)
                    .map(|w| w.config.is_sanma())
                    .unwrap_or(false)
            } else if let Ok(cands) = discover_soup_candidates(&args.candidates_dir, &args.pattern)
                && let Some(first) = cands.first()
            {
                JanriWeights::load_safetensors(first)
                    .map(|w| w.config.is_sanma())
                    .unwrap_or(false)
            } else {
                false
            };

            let mut eval_rulesets = Vec::new();
            if let Some(ref rs_csv) = args.eval_rulesets {
                for item in rs_csv.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        eval_rulesets.push(parse_ruleset_name(t)?);
                    }
                }
                if eval_rulesets.is_empty() {
                    bail!("--eval-rulesets must specify at least 1 ruleset");
                }
            } else if detected_sanma {
                eval_rulesets = vec![
                    RulesetConfig::tenhou_sanma_hanchan(),
                    RulesetConfig::sanma_openskill(),
                    RulesetConfig::mahjong_soul_sanma_hanchan(),
                    RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(false),
                ];
            } else {
                eval_rulesets = vec![
                    RulesetConfig::tenhou_hanchan(),
                    RulesetConfig::riichi_dev_openskill(),
                    RulesetConfig::mahjong_soul_hanchan(),
                    RulesetConfig::m_league(),
                ];
            }
            let cfg = SoupConfig {
                candidates_dir: args.candidates_dir,
                pattern: args.pattern,
                max_candidates: args.max_candidates,
                min_improvement: args.min_improvement,
                anchor_path: args.anchor,
                eval_rulesets,
                num_wall_sets_per_ruleset: args.duplicate_seeds,
                base_seed: args.base_seed,
                gating: InferenceGatingConfig {
                    deal_in_risk_penalty: args.deal_in_penalty,
                    enable_all_last_minogashi_gate: args.minogashi_gate,
                },
                use_cuda: effective_use_cuda(args.cuda),
                cuda_device: args.cuda_device,
                cuda_devices: parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?,
                use_bf16: args.bf16,
                worker_listen: args.worker_listen,
                worker_token: args.worker_token,
                dtype: if args.save_bf16 {
                    SafetensorsDtype::BF16
                } else {
                    SafetensorsDtype::F32
                },
                strip_oracle_critic: !args.keep_oracle_critic,
                output_path: args.output,
            };
            let report = run_greedy_model_soup(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())

}
