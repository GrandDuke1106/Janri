//! `janri`: Single-binary CLI for Japanese Riichi Mahjong AI (`mjai` Bot, `riichi.dev` 24/7
//! WebSocket ranked daemon, Tenhou/Majsoul/`mjai` game Reviewer, 100k log verifier, 4-seat
//! symmetric duplicate arena evaluator, and `Janri v1`/`v2` training & Model Soup runner).

pub mod board;
pub mod bot;
pub mod review;
pub mod riichi_dev;

use crate::board::{export_multi_run_static_html, run_board_server};
use crate::bot::{BotRunOptions, BotTransport, build_optional_search_config_with_tuning, run_bot};
use crate::review::{
    ReviewFormat, convert_log_to_mjai_events, evaluate_game_review,
    evaluate_game_review_with_oracle, read_log_file_text, render_review_report,
};
use crate::riichi_dev::{RiichiDevConfig, run_riichi_dev_daemon};
use anyhow::{Context, Result, bail};
use clap::Parser;
use janri_arena::{WorkerClientConfig, run_worker};
use janri_core::{RulesetConfig, verify_tenhou_directory_with_rules};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    SafetensorsDtype,
};
use std::fs;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod bench;
mod cli_args;
mod cmd_train_eval;

pub use cli_args::{
    BenchArgs, BoardArgs, BotArgs, Cli, Commands, EvalDuplicateArgs, InitWeightsArgs, ReviewArgs,
    RiichiDevArgs, SoupArgs, TrainPackJshardsArgs, TrainPackV2ShardsArgs, TrainV1MpoArgs,
    TrainV1PpoArgs, TrainV1SlArgs, TrainV2SlArgs, TrainV2VrpoArgs, VerifyLogsArgs,
    WORKER_STACK_SIZE_BYTES, WorkerArgs, parse_cuda_devices, parse_ruleset_name,
};
use cli_args::{
    configure_rayon_threads, effective_use_cuda, parse_generation_name,
    verify_flat_directory_fallback,
};

pub fn execute_cli(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Bot(args) => {
            let use_cuda = effective_use_cuda(args.cuda);
            let engine = Arc::new(InferenceEngine::load_safetensors_on_device(
                &args.weights,
                use_cuda,
                args.cuda_device,
                args.bf16,
            )?);
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma || engine.config().is_sanma() => {
                    RulesetConfig::tenhou_sanma_hanchan()
                }
                None => RulesetConfig::tenhou_hanchan(),
            };
            if rules.is_sanma() && engine.generation() == ModelGeneration::V1 {
                bail!(
                    "Janri v1 supports 4-player Riichi only; pass a Janri v2 checkpoint for 3-player Sanma"
                );
            }
            if rules.is_sanma() && !engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 4-player model (num_players=4), cannot run on 3-player Sanma ruleset; pass a 3-player Sanma checkpoint",
                    args.weights.display()
                );
            }
            if !rules.is_sanma() && engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 3-player Sanma model (num_players=3), cannot run on 4-player ruleset",
                    args.weights.display()
                );
            }
            let max_seats = rules.active_players() as u8;
            if args.seat >= max_seats {
                bail!("--seat must be in 0..={}, got {}", max_seats - 1, args.seat);
            }
            let transport = if let Some(listen_addr) = args.tcp_listen {
                BotTransport::TcpListen(listen_addr)
            } else if let Some(connect_addr) = args.tcp {
                BotTransport::TcpConnect(connect_addr)
            } else {
                let _ = args.stdio;
                BotTransport::Stdio
            };
            let opts = BotRunOptions {
                initial_seat: args.seat,
                rules,
                gating: InferenceGatingConfig {
                    deal_in_risk_penalty: args.deal_in_penalty,
                    enable_all_last_minogashi_gate: args.minogashi_gate,
                },
                search_cfg: build_optional_search_config_with_tuning(
                    args.search_worlds,
                    args.search_depth,
                    args.search_budget_ms,
                    args.search_tuning,
                ),
                bot_name: args.name,
                room: args.room,
                transport,
            };
            run_bot(engine, opts)
        }
        Commands::RiichiDev(args) => {
            let use_cuda = effective_use_cuda(args.cuda);
            let engine = Arc::new(InferenceEngine::load_safetensors_on_device(
                &args.weights,
                use_cuda,
                args.cuda_device,
                args.bf16,
            )?);
            let explicit_ruleset_override = args.ruleset.is_some();
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma || engine.config().is_sanma() => {
                    RulesetConfig::sanma_openskill()
                }
                None => RulesetConfig::riichi_dev_openskill(),
            };
            if rules.is_sanma() && engine.generation() == ModelGeneration::V1 {
                bail!(
                    "Janri v1 supports 4-player Riichi only; pass a Janri v2 checkpoint for 3-player Sanma"
                );
            }
            if rules.is_sanma() && !engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 4-player model (num_players=4), cannot run on 3-player Sanma ruleset; pass a 3-player Sanma checkpoint",
                    args.weights.display()
                );
            }
            if !rules.is_sanma() && engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 3-player Sanma model (num_players=3), cannot run on 4-player ruleset",
                    args.weights.display()
                );
            }
            let token = if args.token.trim().is_empty() {
                std::env::var("JANRI_RIICHI_TOKEN").unwrap_or_default()
            } else {
                args.token
            };
            let cfg = RiichiDevConfig {
                token,
                rules,
                explicit_ruleset_override,
                endpoint_override: args.endpoint,
                validate_first: args.validate_first,
                validate_only: args.validate_only,
                auto_reconnect: args.auto_reconnect,
                state_dir: args.state_dir,
                matches_log: args.matches_log,
                gating: InferenceGatingConfig {
                    deal_in_risk_penalty: args.deal_in_penalty,
                    enable_all_last_minogashi_gate: args.minogashi_gate,
                },
                search_cfg: build_optional_search_config_with_tuning(
                    args.search_worlds,
                    args.search_depth,
                    args.search_budget_ms,
                    args.search_tuning,
                ),
                max_ranked_matches: args.max_matches,
                ping_interval: Duration::from_secs(20),
                pong_timeout: Duration::from_secs(30),
                socket_read_timeout: Duration::from_secs(5),
            };
            run_riichi_dev_daemon(engine, cfg)
        }
        Commands::Review(args) => {
            let use_cuda = effective_use_cuda(args.cuda);
            let engine = InferenceEngine::load_safetensors_on_device(
                &args.weights,
                use_cuda,
                args.cuda_device,
                args.bf16,
            )?;
            let search_cfg = build_optional_search_config_with_tuning(
                args.search_worlds,
                args.search_depth,
                args.search_budget_ms,
                args.search_tuning,
            );
            let gating = InferenceGatingConfig {
                deal_in_risk_penalty: args.deal_in_penalty,
                enable_all_last_minogashi_gate: args.minogashi_gate,
            };

            let raw_text = read_log_file_text(&args.input)?;
            let (source_format, events) = convert_log_to_mjai_events(&raw_text)?;
            let log_looks_sanma = events.iter().any(|e| match e {
                janri_core::MjaiEvent::Kita { .. } => true,
                janri_core::MjaiEvent::StartGame { names, .. } => names.len() == 3,
                janri_core::MjaiEvent::StartKyoku { tehais, .. } => {
                    !tehais[0][0].is_empty() && tehais[3][0].is_empty()
                }
                _ => false,
            });
            // Infer the replay's player count strictly from CLI flags or log contents (never from the loaded model).
            let (ruleset_label, rules) = match args.ruleset.as_deref() {
                Some(rs) => (rs.to_string(), parse_ruleset_name(rs)?),
                None if args.sanma || log_looks_sanma => (
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ),
                None => (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
            };
            if rules.is_sanma() && !engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 4-player model (num_players=4), cannot review a 3-player Sanma game; pass a 3-player Sanma checkpoint via --weights",
                    args.weights.display()
                );
            }
            if !rules.is_sanma() && engine.config().is_sanma() {
                bail!(
                    "checkpoint '{}' is a 3-player Sanma model (num_players=3), cannot review a 4-player ruleset",
                    args.weights.display()
                );
            }
            let _ = evaluate_game_review;
            let report = evaluate_game_review_with_oracle(
                source_format,
                &events,
                rules,
                &ruleset_label,
                args.seat,
                &engine,
                gating,
                search_cfg.as_ref(),
                args.omniscient_oracle,
            )?;
            let rendered = render_review_report(&report, args.format)?;

            if let Some(out_path) = args.output {
                if let Some(parent) = out_path.parent()
                    && !parent.as_os_str().is_empty()
                {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&out_path, rendered).with_context(|| {
                    format!("failed writing review output to {}", out_path.display())
                })?;
                eprintln!(
                    "[janri-review] wrote {} report ({} decisions, rating {:.1}/100) to {}",
                    match args.format {
                        ReviewFormat::Text => "text",
                        ReviewFormat::Json => "JSON",
                        ReviewFormat::Html => "HTML",
                    },
                    report.summary.total_decisions,
                    report.summary.rating_score,
                    out_path.display()
                );
            } else {
                println!("{rendered}");
            }
            Ok(())
        }
        Commands::VerifyLogs(args) => {
            configure_rayon_threads(args.threads);
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma => RulesetConfig::tenhou_sanma_hanchan(),
                None => RulesetConfig::tenhou_hanchan(),
            };
            let t0 = Instant::now();
            let mut report = verify_tenhou_directory_with_rules(&args.dir, args.limit, rules)?;
            if report.games_verified == 0
                && report.games_skipped_incomplete == 0
                && report.errors.is_empty()
            {
                let (gv, tk, td, mk, errs) =
                    verify_flat_directory_fallback(&args.dir, rules, args.limit)?;
                report.games_verified = gv;
                report.total_kyokus = tk;
                report.total_decisions = td;
                report.multi_kan_selects = mk;
                report.errors = errs;
            }
            let elapsed = t0.elapsed().as_secs_f64().max(1e-6);
            let err_cnt = report.errors.len();
            println!("games_verified: {}", report.games_verified);
            println!(
                "games_skipped_incomplete: {}",
                report.games_skipped_incomplete
            );
            println!("total_kyokus: {}", report.total_kyokus);
            println!("total_decisions: {}", report.total_decisions);
            println!("multi_kan_selects: {}", report.multi_kan_selects);
            println!("illegal_mask_errors: {err_cnt}");
            println!("score_discrepancies: {err_cnt}");
            println!(
                "throughput_games_per_sec: {:.1} ({:.2}s)",
                (report.games_verified as f64) / elapsed,
                elapsed
            );
            if !report.errors.is_empty() {
                for e in report.errors.iter().take(10) {
                    eprintln!("  ERROR: {e}");
                }
                bail!(
                    "verify-logs detected {} replay error(s)",
                    report.errors.len()
                );
            }
            Ok(())
        }
        Commands::EvalDuplicate(args) => cmd_train_eval::run_eval_duplicate(args),
        Commands::TrainPackJshards(args) => cmd_train_eval::run_train_pack_jshards(args),
        Commands::TrainV1Sl(args) => cmd_train_eval::run_train_v1_sl(args),
        Commands::TrainV1Mpo(args) => cmd_train_eval::run_train_v1_mpo(args),
        Commands::TrainV1Ppo(args) => cmd_train_eval::run_train_v1_ppo(args),
        Commands::TrainPackV2Shards(args) => cmd_train_eval::run_train_pack_v2_shards(args),
        Commands::TrainV2Sl(args) => cmd_train_eval::run_train_v2_sl(args),
        Commands::TrainV2Vrpo(args) => cmd_train_eval::run_train_v2_vrpo(args),
        Commands::Soup(args) => cmd_train_eval::run_soup(args),
        Commands::InitWeights(args) => {
            let generation = parse_generation_name(&args.generation)?;
            if args.sanma && generation == ModelGeneration::V1 {
                bail!(
                    "Janri v1 supports 4-player Riichi only; use --generation v2 --sanma for 3-player Sanma"
                );
            }
            let cfg = match (generation, args.sanma, args.tiny_smoke) {
                (ModelGeneration::V1, _, true) => ModelConfig::tiny_smoke(ModelGeneration::V1),
                (ModelGeneration::V1, _, false) => ModelConfig::v1_default(),
                (ModelGeneration::V2, true, true) => ModelConfig::tiny_sanma_smoke(),
                (ModelGeneration::V2, true, false) => ModelConfig::v2_sanma_default(),
                (ModelGeneration::V2, false, true) => ModelConfig::tiny_smoke(ModelGeneration::V2),
                (ModelGeneration::V2, false, false) => ModelConfig::v2_default(),
            };
            let weights = JanriWeights::init(cfg, args.seed);
            let total_params = if args.strip_oracle_critic && weights.config.has_oracle_critic {
                weights.strip_oracle_critic().total_parameters()
            } else {
                weights.total_parameters()
            };
            let dtype = if args.bf16 {
                SafetensorsDtype::BF16
            } else {
                SafetensorsDtype::F32
            };
            if let Some(parent) = args.output.parent()
                && !parent.as_os_str().is_empty()
            {
                fs::create_dir_all(parent)?;
            }
            weights.save_safetensors(&args.output, dtype, args.strip_oracle_critic)?;
            println!(
                "Initialized Janri {} weights ({} parameters, dtype={:?}, strip_oracle={}) -> {}",
                generation.as_str(),
                total_params,
                dtype,
                args.strip_oracle_critic,
                args.output.display()
            );
            Ok(())
        }
        Commands::Bench(args) => bench::run_bench(args),
        Commands::Board(args) => {
            if let Some(ref out_html) = args.export_static {
                let count = export_multi_run_static_html(&args.logdir, out_html)?;
                println!(
                    "Exported static multi-run dashboard ({count} run(s)) -> {}",
                    out_html.display()
                );
                return Ok(());
            }
            run_board_server(&args.logdir, &args.host, args.port)
        }
        Commands::Worker(args) => {
            configure_rayon_threads(args.threads);
            let use_cuda = effective_use_cuda(args.cuda);
            let worker_name = args.name.unwrap_or_else(|| {
                let host = std::env::var("HOSTNAME")
                    .or_else(|_| std::env::var("COMPUTERNAME"))
                    .unwrap_or_else(|_| "node".to_string());
                if use_cuda {
                    format!("{host}-cuda{}", args.cuda_device)
                } else {
                    format!("{host}-cpu")
                }
            });
            let cfg = WorkerClientConfig {
                connect_url: args.connect,
                auth_token: args.worker_token,
                worker_name,
                use_cuda,
                cuda_device: args.cuda_device,
                use_bf16: args.bf16,
                num_envs: args.num_envs.max(1),
                cache_dir: args.cache_dir,
                max_sessions: args.once.then_some(1),
                stop_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            };
            run_worker(cfg)
        }
    }
}

fn main() -> Result<()> {
    janri_train::configure_process_allocator();
    let cli = Cli::parse();
    let handle = std::thread::Builder::new()
        .name("janri-main".to_string())
        .stack_size(WORKER_STACK_SIZE_BYTES)
        .spawn(move || execute_cli(cli))
        .context("failed to spawn 16 MiB janri-main driver thread")?;
    match handle.join() {
        Ok(res) => res,
        Err(panic_payload) => std::panic::resume_unwind(panic_payload),
    }
}

#[cfg(test)]
mod tests;
