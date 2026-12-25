//! `janri`: Single-binary CLI for Japanese Riichi Mahjong AI (`mjai` Bot, `riichi.dev` 24/7
//! WebSocket ranked daemon, Tenhou/Majsoul/`mjai` game Reviewer, 100k log verifier, 4-seat
//! symmetric duplicate arena evaluator, and `Janri v1`/`v2` training & Model Soup runner).

pub mod board;
pub mod bot;
pub mod review;
pub mod riichi_dev;

use crate::board::{export_multi_run_static_html, run_board_server};
use crate::bot::{
    BotRunOptions, BotTransport, CliSearchTuningArgs, build_optional_search_config_with_tuning,
    run_bot,
};
use crate::review::{
    ReviewFormat, convert_log_to_mjai_events, evaluate_game_review,
    evaluate_game_review_with_oracle, read_log_file_text, render_review_report,
};
use crate::riichi_dev::{RiichiDevConfig, run_riichi_dev_daemon};
use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use janri_arena::{
    BatchClient, BatchInferenceQueue, DuplicateConfig, DuplicateParticipant, ExternalMjaiPool,
    RulesetMixConfig, SeatAssignmentConfig, WorkerClientConfig, WorkerCoordinator,
    WorkerCoordinatorConfig, evaluate_duplicate_4seat_distributed, evaluate_duplicate_mixed,
    run_worker,
};
use janri_core::{
    DecisionPhase, GameState, GameVerifyStatus, RulesetConfig, open_mjai_reader,
    verify_mjai_stream, verify_tenhou_directory_with_rules,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    SafetensorsDtype, V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::{
    ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_FLOATS, OracleHandsView, PUBLIC_GLOBAL_DIM,
    PUBLIC_SPATIAL_FLOATS, PublicObs, V2EntityObs, encode_oracle_obs_into, encode_public_obs_into,
};
use janri_shanten::{
    AgariContext, HandCounts, MeldInfo, MeldKind, ScoringRules, Tile34,
    compute_shanten_and_ukeire_for_players, compute_shanten_for_players, score_agari,
};
use janri_train::{
    ShardPackConfig, SoupConfig, V1MpoConfig, V1PpoConfig, V1SlConfig, V2ShardPackConfig,
    V2SlConfig, V2VrpoConfig, discover_soup_candidates, pack_mjson_to_jshards,
    pack_tenhou_to_v2_shards, run_greedy_model_soup, run_v1_mpo, run_v1_ppo, run_v1_sl, run_v2_sl,
    run_v2_vrpo,
};
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Top-level `janri` command-line interface.
#[derive(Debug, Parser)]
#[command(
    name = "janri",
    version,
    about = "Janri: Pure-Rust Japanese Riichi Mahjong AI Engine, riichi.dev Daemon, Game Reviewer & Training CLI"
)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    /// Run a standard `mjai` (`mjsonp` JSONL) live match bot over `stdio` or `TCP`.
    Bot(BotArgs),
    /// Run the native `rustls` 24/7 WebSocket validation & OpenSkill ranked daemon for `riichi.dev`.
    RiichiDev(RiichiDevArgs),
    /// Convert & quantitatively review Tenhou XML/JSON, Mahjong Soul JSON, or `mjai` game logs.
    Review(ReviewArgs),
    /// Replay-audit a directory of Tenhou / `mjai` game logs for zero mask or point discrepancies.
    VerifyLogs(VerifyLogsArgs),
    /// Run 4-seat symmetric duplicate wall evaluation between challenger and anchor checkpoints.
    EvalDuplicate(EvalDuplicateArgs),
    /// Clean, chronologically split, and pack `.mjson` logs into binary `.jshard` GRP training shards.
    #[command(visible_aliases = ["shard", "make-shards"])]
    TrainPackJshards(TrainPackJshardsArgs),
    /// Run `Janri v1` Foundation Supervised Learning on `.jshard` GRP records.
    TrainV1Sl(TrainV1SlArgs),
    /// Run `Janri v1` Offline MPO & Empirical-Bayes `AdvHead` calibration on `.jshard` records.
    TrainV1Mpo(TrainV1MpoArgs),
    /// Run `Janri v1` Online Self-Play KL-Anchored PFSP PPO.
    TrainV1Ppo(TrainV1PpoArgs),
    /// Clean, replay-verify, compute Empirical-Bayes player skill & era weights, and pack Tenhou `.zip`/`.mjson` logs into `.jv2shard` sequence shards.
    #[command(name = "make-v2-shards", visible_aliases = ["shard-v2", "train-pack-v2-shards"])]
    TrainPackV2Shards(TrainPackV2ShardsArgs),
    /// Run `Janri v2` Multi-GPU Streaming `$S_3$` Sequence Foundation Supervised Learning (`FTT + Muon/AdamW`) on `.jv2shard` shards.
    #[command(name = "train-v2-sl")]
    TrainV2Sl(TrainV2SlArgs),
    /// Run `Janri v2` `$S_3$`-Equivariant `FTT + W=128 RingHistory` Online Sequence Distillation & Closed-Loop `Soft-VRPO + Muon` RL.
    #[command(name = "train-v2-vrpo", visible_aliases = ["train-v2", "train-v2-rnad"])]
    TrainV2Vrpo(TrainV2VrpoArgs),
    /// Run 4-seat symmetric duplicate Greedy Model Soup across tail `EMA(0.9999)` checkpoints.
    Soup(SoupArgs),
    /// Initialize and export a fresh `Janri v1` or `Janri v2` `.safetensors` checkpoint.
    InitWeights(InitWeightsArgs),
    /// Benchmark pure state-machine self-play (`games/sec`) and neural inference (`steps/sec`).
    Bench(BenchArgs),
    /// Launch the native pure-Rust interactive web telemetry dashboard (`http://localhost:6006`).
    Board(BoardArgs),
    /// Connect as a hot-pluggable local, LAN, or WAN (`ws://` / `wss://`) GPU Worker for online training & duplicate evaluation.
    Worker(WorkerArgs),
}

/// 16 MiB default thread stack size applied uniformly across the CLI driver and all Rayon / batcher worker threads.
pub const WORKER_STACK_SIZE_BYTES: usize = 16 * 1024 * 1024;

impl Commands {
    /// Return any explicit `--threads` count requested by the subcommand.
    pub const fn requested_threads(&self) -> Option<usize> {
        match self {
            Self::VerifyLogs(a) => a.threads,
            Self::EvalDuplicate(a) => a.threads,
            Self::TrainPackJshards(a) => a.threads,
            Self::TrainV1Sl(a) => a.threads,
            Self::TrainV1Mpo(a) => a.threads,
            Self::TrainV1Ppo(a) => a.threads,
            Self::TrainPackV2Shards(a) => a.threads,
            Self::TrainV2Sl(a) => a.threads,
            Self::TrainV2Vrpo(a) => a.threads,
            Self::Soup(a) => a.threads,
            Self::Bench(a) => a.threads,
            Self::Worker(a) => a.threads,
            Self::Bot(_)
            | Self::RiichiDev(_)
            | Self::Review(_)
            | Self::InitWeights(_)
            | Self::Board(_) => None,
        }
    }
}

#[derive(Clone, Debug, Args)]
pub struct BotArgs {
    /// Path to `.safetensors` model weights.
    #[arg(
        long,
        env = "JANRI_WEIGHTS",
        default_value = "models/janri_v2_soup.safetensors"
    )]
    pub weights: PathBuf,
    /// Active ruleset (auto-detects `tenhou-sanma-hanchan` vs `tenhou-hanchan` from checkpoint `num_players` when omitted).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Explicitly run in 3-player Sanma mode (`tenhou-sanma-hanchan` default when `--ruleset` is omitted).
    #[arg(long)]
    pub sanma: bool,
    /// Initial player seat (`0..=3`, dynamically overridden if `start_game.id` is provided).
    #[arg(long, default_value_t = 0)]
    pub seat: u8,
    /// Bot display name sent during `mjsonp` `hello -> join` handshake.
    #[arg(long, default_value = "Janri")]
    pub name: String,
    /// Room name sent during `mjsonp` `hello -> join` handshake.
    #[arg(long, default_value = "default")]
    pub room: String,
    /// Communicate over newline-delimited `stdin` / `stdout` (default when no TCP flag is given).
    #[arg(long)]
    pub stdio: bool,
    /// Connect as a TCP client to `<HOST:PORT>` reading/writing newline-delimited `mjai` JSON.
    #[arg(long, visible_alias = "connect")]
    pub tcp: Option<String>,
    /// Listen as a TCP server on `<HOST:PORT>` accepting concurrent `mjai` JSON connections.
    #[arg(long, visible_alias = "listen")]
    pub tcp_listen: Option<String>,
    /// Number of 136-tile posterior worlds sampled on critical turns (`0` = fast greedy inference).
    #[arg(long, default_value_t = 0)]
    pub search_worlds: usize,
    /// Blind rollout depth in table turns when posterior search triggers.
    #[arg(long, default_value_t = 2)]
    pub search_depth: usize,
    /// Soft per-decision time budget in milliseconds for selective posterior search.
    #[arg(long, default_value_t = 350)]
    pub search_budget_ms: u64,
    #[command(flatten)]
    pub search_tuning: CliSearchTuningArgs,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale.
    #[arg(long, default_value_t = 0.0)]
    pub deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate in single-pass inference.
    #[arg(long)]
    pub minogashi_gate: bool,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
}

#[derive(Clone, Debug, Args)]
pub struct RiichiDevArgs {
    /// Path to `.safetensors` model weights.
    #[arg(
        long,
        env = "JANRI_WEIGHTS",
        default_value = "models/janri_v2_soup.safetensors"
    )]
    pub weights: PathBuf,
    /// Bearer JWT token from `riichi.dev` (prefer setting `RIICHI_DEV_TOKEN` in environment).
    #[arg(long, env = "RIICHI_DEV_TOKEN", default_value = "")]
    pub token: String,
    /// Target ruleset (defaults to `riichi-dev-openskill` for 4P or `sanma-openskill` for 3P Sanma).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Explicitly run in 3-player Sanma mode (`sanma-openskill` default).
    #[arg(long)]
    pub sanma: bool,
    /// Optional explicit WebSocket endpoint override (defaults to `wss://game.riichi.dev/ws/{validate,ranked}`).
    #[arg(long)]
    pub endpoint: Option<String>,
    /// Run 1 sandbox validation match on `ws/validate` if `<state_dir>/<bot_id>.validated` is absent.
    #[arg(long)]
    pub validate_first: bool,
    /// Run 1 sandbox validation match on `ws/validate` and exit immediately.
    #[arg(long)]
    pub validate_only: bool,
    /// Continuously queue and reconnect with exponential backoff (`1s -> 30s`) for 24/7 ranked play.
    #[arg(long)]
    pub auto_reconnect: bool,
    /// Directory storing `<bot_id>.validated` state markers.
    #[arg(long, default_value = ".janri_state")]
    pub state_dir: PathBuf,
    /// Path to append structured match result JSONL records upon `"end_game"`.
    #[arg(long, default_value = "matches.jsonl")]
    pub matches_log: PathBuf,
    /// Number of 136-tile posterior worlds sampled on critical turns (`0` = fast greedy inference).
    #[arg(long, default_value_t = 0)]
    pub search_worlds: usize,
    /// Blind rollout depth in table turns when posterior search triggers.
    #[arg(long, default_value_t = 2)]
    pub search_depth: usize,
    /// Soft per-decision time budget in milliseconds for selective posterior search.
    #[arg(long, default_value_t = 400)]
    pub search_budget_ms: u64,
    #[command(flatten)]
    pub search_tuning: CliSearchTuningArgs,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale.
    #[arg(long, default_value_t = 0.0)]
    pub deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate in single-pass inference.
    #[arg(long)]
    pub minogashi_gate: bool,
    /// Optional cap on completed ranked matches before clean shutdown.
    #[arg(long)]
    pub max_matches: Option<usize>,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
}

#[derive(Clone, Debug, Args)]
pub struct ReviewArgs {
    /// Path to `.safetensors` model weights.
    #[arg(
        long,
        env = "JANRI_WEIGHTS",
        default_value = "models/janri_v2_soup.safetensors"
    )]
    pub weights: PathBuf,
    /// Input replay file (`.mjson`, `.mjson.gz`, `.jsonl`, Tenhou `.xml`/`.mjlog`, Tenhou/Majsoul `.json`).
    #[arg(long, visible_alias = "log")]
    pub input: PathBuf,
    /// Player seat (`0..=3`) to review; omit to review all seats with known hands.
    #[arg(long)]
    pub seat: Option<u8>,
    /// Ruleset used for `AdaRMSNorm` rank-weight conditioning and legal-action replay (auto-detected from checkpoint/log when omitted).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Explicitly review under 3-player Sanma (`tenhou-sanma-hanchan` default).
    #[arg(long)]
    pub sanma: bool,
    /// Output report format (`text`, `json`, or `html`).
    #[arg(long, value_enum, default_value_t = ReviewFormat::Text)]
    pub format: ReviewFormat,
    /// Optional output file path (prints to `stdout` when omitted).
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Number of 136-tile posterior worlds sampled on critical turns (`0` = fast single-pass review).
    #[arg(long, default_value_t = 0)]
    pub search_worlds: usize,
    /// Blind rollout depth in table turns when posterior search triggers.
    #[arg(long, default_value_t = 2)]
    pub search_depth: usize,
    /// Soft per-decision time budget in milliseconds for selective posterior search.
    #[arg(long, default_value_t = 400)]
    pub search_budget_ms: u64,
    #[command(flatten)]
    pub search_tuning: CliSearchTuningArgs,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale.
    #[arg(long, default_value_t = 0.0)]
    pub deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate in single-pass inference.
    #[arg(long)]
    pub minogashi_gate: bool,
    /// Explicitly feed opponents' hidden hands into `Q_oracle` during single-pass V2 review (off by default to prevent hindsight leakage).
    #[arg(long)]
    pub omniscient_oracle: bool,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
}

#[derive(Clone, Debug, Args)]
pub struct VerifyLogsArgs {
    /// Root directory containing Tenhou / `mjai` game logs.
    #[arg(long)]
    pub dir: PathBuf,
    /// Ruleset against which every legal mask, point settlement, and kyoku transition is audited.
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Audit 3-player Sanma logs (`tenhou-sanma-hanchan` default when `--ruleset` is omitted).
    #[arg(long)]
    pub sanma: bool,
    /// Maximum number of complete games to verify.
    #[arg(long, default_value_t = 100_000)]
    pub limit: usize,
    /// Number of Rayon worker threads.
    #[arg(long)]
    pub threads: Option<usize>,
}

#[derive(Clone, Debug, Args)]
pub struct EvalDuplicateArgs {
    /// Challenger `.safetensors` checkpoint path (required unless `--challenger-mjai-cmd` is set).
    #[arg(long, visible_alias = "candidate")]
    pub challenger: Option<PathBuf>,
    /// External `mjai` (`stdio` JSONL) command template for Challenger (supports `{seat}` placeholder, e.g. `"./bot --seat {seat}"`).
    #[arg(long)]
    pub challenger_mjai_cmd: Option<String>,
    /// Baseline anchor `.safetensors` checkpoint path (required unless `--anchor-mjai-cmd` is set).
    #[arg(long, visible_alias = "baseline")]
    pub anchor: Option<PathBuf>,
    /// External `mjai` (`stdio` JSONL) command template for Anchor (supports `{seat}` placeholder).
    #[arg(long)]
    pub anchor_mjai_cmd: Option<String>,
    /// Optional `.safetensors` checkpoint used solely for 13-tile `AIVAT` variance reduction when both sides use `*-mjai-cmd`.
    #[arg(long)]
    pub aivat_weights: Option<PathBuf>,
    /// Evaluation ruleset (auto-detects `tenhou-sanma-hanchan` vs `tenhou-hanchan` from Challenger checkpoint when omitted).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Explicitly evaluate in 3-player Sanma mode (`3` cyclic games per wall seed).
    #[arg(long)]
    pub sanma: bool,
    /// Number of 4-seat symmetric duplicate wall seeds (`total_games = 4 * duplicate_seeds`).
    #[arg(long, visible_alias = "wall-sets", default_value_t = 64)]
    pub duplicate_seeds: usize,
    /// Deterministic base 64-bit PRNG seed for reproducible wall clusters.
    #[arg(long, default_value_t = 20261211)]
    pub base_seed: u64,
    /// Evaluation seating mode (`1v3` 4-seat rotation).
    #[arg(long, default_value = "1v3")]
    pub mode: String,
    /// Micro-batch inference queue capacity across parallel environments.
    #[arg(long, default_value_t = 64)]
    pub num_envs: usize,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Optional WebSocket listener (`<HOST:PORT>`, e.g. `127.0.0.1:7878` or `0.0.0.0:7878`) accepting hot-pluggable `janri worker` GPUs.
    #[arg(long)]
    pub worker_listen: Option<String>,
    /// Optional shared authentication token required from connecting `janri worker` nodes (`JANRI_WORKER_TOKEN`).
    #[arg(long, env = "JANRI_WORKER_TOKEN")]
    pub worker_token: Option<String>,
    /// Enable selective blind posterior search (`M` worlds; `0` = single-pass greedy) strictly on Challenger.
    #[arg(long, visible_alias = "search-worlds", default_value_t = 0)]
    pub challenger_search_worlds: usize,
    /// Blind rollout depth in table turns when Challenger posterior search triggers.
    #[arg(long, visible_alias = "search-depth", default_value_t = 2)]
    pub challenger_search_depth: usize,
    /// Optional per-decision wall-clock budget in milliseconds for Challenger posterior search (`0` = unlimited).
    #[arg(long, visible_alias = "search-budget-ms", default_value_t = 0)]
    pub challenger_search_budget_ms: u64,
    #[command(flatten)]
    pub search_tuning: CliSearchTuningArgs,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale applied to Challenger.
    #[arg(long, default_value_t = 0.0)]
    pub deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate on Challenger.
    #[arg(long)]
    pub minogashi_gate: bool,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale applied to Anchor (`0.0` default for A/B gating benchmarks).
    #[arg(long, default_value_t = 0.0)]
    pub anchor_deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate on Anchor (`false` default for A/B gating benchmarks).
    #[arg(long)]
    pub anchor_minogashi_gate: bool,
    /// Force Anchor inference to use Tenhou `Δw = 0` conditioning while playing & settling under `--ruleset`
    /// (zero-retraining evaluation of `AdaRMSNorm(Δw)` multi-ruleset conditioning).
    #[arg(long)]
    pub anchor_zero_cond: bool,
    /// Optional JSON output report path (`DuplicateReport`).
    #[arg(long)]
    pub output: Option<PathBuf>,
    /// Optional GitHub Markdown output path containing headline 95% CIs and a `<details>` 2-column tactical table.
    #[arg(long)]
    pub markdown_out: Option<PathBuf>,
    /// Optional display label for Challenger in `--markdown-out` (defaults to Challenger file stem).
    #[arg(long)]
    pub challenger_label: Option<String>,
    /// Optional display label for Anchor in `--markdown-out` (defaults to Anchor file stem).
    #[arg(long)]
    pub anchor_label: Option<String>,
}

#[derive(Clone, Debug, Args)]
pub struct TrainPackJshardsArgs {
    /// Input `.mjson` / `.mjson.gz` / `.jsonl` file or directory paths.
    #[arg(long, visible_alias = "input", required = true, num_args = 1..)]
    pub mjson_dir: Vec<PathBuf>,
    /// Output directory for packed training `.jshard` files.
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Optional explicit output directory for holdout validation `.jshard` files.
    #[arg(long)]
    pub val_out_dir: Option<PathBuf>,
    /// Maximum non-forced decision records per `.jshard` file.
    #[arg(long, default_value_t = 16_384)]
    pub records_per_shard: usize,
    /// Fraction of tail games routed to validation shards (`0.0` disables validation split).
    #[arg(long, default_value_t = 0.05)]
    pub val_split_ratio: f32,
    /// Sort logs strictly chronologically by Tenhou filename timestamp before splitting.
    #[arg(long)]
    pub chronological: bool,
    /// Filter strictly to 4-player Tenhou Phoenix Hanchan (`00a9`) filenames.
    #[arg(long)]
    pub require_phoenix: bool,
    /// Optional minimum Tenhou log year filter.
    #[arg(long)]
    pub min_year: Option<u16>,
    /// Optional maximum Tenhou log year filter.
    #[arg(long)]
    pub max_year: Option<u16>,
    /// Ruleset used during replay extraction.
    #[arg(long, default_value = "tenhou-hanchan")]
    pub ruleset: String,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
}

#[derive(Clone, Debug, Args)]
pub struct TrainV1SlArgs {
    /// Training `.jshard` directory or file paths.
    #[arg(long, required = true, num_args = 1..)]
    pub jshard_dir: Vec<PathBuf>,
    /// Optional validation `.jshard` directory or file paths.
    #[arg(long, num_args = 0..)]
    pub val_jshard_dir: Vec<PathBuf>,
    /// Optional initial `.safetensors` weights.
    #[arg(long)]
    pub init_weights: Option<PathBuf>,
    #[arg(long, default_value_t = 1024)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 6e-4)]
    pub peak_lr: f32,
    #[arg(long, default_value_t = 6e-5)]
    pub min_lr: f32,
    #[arg(long, default_value_t = 500)]
    pub warmup_steps: usize,
    #[arg(long, default_value_t = 20_000)]
    pub max_steps: usize,
    #[arg(long, default_value_t = 0.05)]
    pub weight_decay: f32,
    #[arg(long, default_value_t = 0.9998)]
    pub ema_decay: f32,
    #[arg(long, default_value_t = 6.0)]
    pub wait_pos_weight: f32,
    #[arg(long, default_value_t = 1.0)]
    pub value_loss_coef: f32,
    #[arg(long, default_value_t = 0.5)]
    pub wait_loss_coef: f32,
    #[arg(long, default_value_t = 1.0)]
    pub max_grad_norm: f32,
    /// Streaming `.jshard` shuffle buffer capacity in records.
    #[arg(long, default_value_t = 65_536)]
    pub stream_buffer_records: usize,
    /// Periodic holdout validation interval in steps (`0` = evaluate only at end).
    #[arg(long, default_value_t = 2_500)]
    pub val_interval: usize,
    /// Maximum validation records evaluated during periodic mid-training checks (`0` = full validation set).
    #[arg(long, default_value_t = 32_768)]
    pub val_max_records: usize,
    /// Save full `--resume` bundle (`master + ema + AdamW moments`) every N steps when `--save-dir` is set (`0` = disabled).
    #[arg(long, default_value_t = 2_000)]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<save_dir>/resume/step_resume.json` if present.
    #[arg(long)]
    pub resume: bool,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long)]
    pub suit_augment: bool,
    #[arg(long)]
    pub bf16: bool,
    /// Save exported `.safetensors` in half-size `BF16` instead of lossless `FP32` (default).
    #[arg(long)]
    pub save_bf16: bool,
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Comma-separated CUDA device IDs (e.g. `0,1` or `0,1,2,3`) for single-node multi-GPU data-parallel training.
    #[arg(long)]
    pub cuda_devices: Option<String>,
    #[arg(long)]
    pub save_dir: Option<PathBuf>,
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long)]
    pub allow_pure_cpu_smoke: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct TrainV1MpoArgs {
    /// Training `.jshard` directory or file paths.
    #[arg(long, required = true, num_args = 1..)]
    pub jshard_dir: Vec<PathBuf>,
    /// Frozen Foundation SL anchor `.safetensors` checkpoint.
    #[arg(long, visible_alias = "sl-anchor")]
    pub init_weights: PathBuf,
    #[arg(long, default_value_t = 4.0)]
    pub beta_mpo: f32,
    #[arg(long, default_value_t = 4e-4)]
    pub lambda_shrink: f32,
    #[arg(long, default_value_t = 1024)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 1.5e-4)]
    pub peak_lr: f32,
    #[arg(long, default_value_t = 3e-5)]
    pub min_lr: f32,
    #[arg(long, default_value_t = 250)]
    pub warmup_steps: usize,
    #[arg(long, default_value_t = 10_000)]
    pub max_steps: usize,
    #[arg(long, default_value_t = 0.9995)]
    pub ema_decay: f32,
    #[arg(long, default_value_t = 0.88)]
    pub llrd_decay: f64,
    #[arg(long, default_value_t = 0.0)]
    pub wd_backbone: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub wd_critic: f64,
    #[arg(long, default_value_t = 1.0)]
    pub max_grad_norm: f32,
    /// Streaming `.jshard` shuffle buffer capacity in records.
    #[arg(long, default_value_t = 65_536)]
    pub stream_buffer_records: usize,
    /// Save full `--resume` bundle (`master + ema + AdamW moments`) every N steps when `--save-dir` is set (`0` = disabled).
    #[arg(long, default_value_t = 2_000)]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<save_dir>/resume/step_resume.json` if present.
    #[arg(long)]
    pub resume: bool,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long)]
    pub suit_augment: bool,
    #[arg(long)]
    pub bf16: bool,
    /// Save exported `.safetensors` in half-size `BF16` instead of lossless `FP32` (default).
    #[arg(long)]
    pub save_bf16: bool,
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Comma-separated CUDA device IDs (e.g. `0,1` or `0,1,2,3`) for single-node multi-GPU data-parallel training.
    #[arg(long)]
    pub cuda_devices: Option<String>,
    #[arg(long)]
    pub save_dir: Option<PathBuf>,
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long)]
    pub allow_pure_cpu_smoke: bool,
    #[arg(long, default_value_t = 1042)]
    pub seed: u64,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct TrainV1PpoArgs {
    /// Optional offline `Janri v1` anchor `.safetensors` checkpoint.
    #[arg(long)]
    pub init_weights: Option<PathBuf>,
    /// Self-play games generated per PPO epoch.
    #[arg(long, default_value_t = 64)]
    pub num_envs: usize,
    #[arg(long, default_value_t = 100)]
    pub epochs: usize,
    #[arg(long, default_value_t = 1024)]
    pub batch_size: usize,
    /// Number of PPO optimization passes over each collected rollout buffer.
    #[arg(long, default_value_t = 2)]
    pub ppo_epochs: usize,
    #[arg(long, default_value_t = 1.5e-5)]
    pub lr_top_backbone: f32,
    #[arg(long, default_value_t = 1.5e-5)]
    pub lr_policy: f32,
    #[arg(long, default_value_t = 1.2e-4)]
    pub lr_critic: f32,
    /// Decoupled LR multiplier applied to newly zero-initialized `v2.*` side-branches (`3.5` default).
    #[arg(long, default_value_t = 3.5)]
    pub v2_side_lr_mult: f64,
    #[arg(long, default_value_t = 0.88)]
    pub llrd_decay: f64,
    #[arg(long, default_value_t = 0.0)]
    pub wd_backbone: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub wd_critic: f64,
    #[arg(long, default_value_t = 1.0)]
    pub gamma: f32,
    #[arg(long, default_value_t = 0.95)]
    pub gae_lambda: f32,
    #[arg(long, default_value_t = 0.18)]
    pub clip_eps: f32,
    #[arg(long, default_value_t = 0.015)]
    pub beta_kl: f32,
    #[arg(long, default_value_t = 0.999)]
    pub ema_decay: f32,
    #[arg(long, default_value_t = 0.15)]
    pub tail_fraction: f32,
    #[arg(long, default_value_t = 0.20)]
    pub tail_lr_scale: f32,
    #[arg(long, default_value_t = 0.9999)]
    pub tail_ema_decay: f32,
    /// Save `tail_epoch_XXXX.safetensors` every N epochs inside the tail cooldown phase (`25` default; `0` = disabled).
    #[arg(long, default_value_t = 25)]
    pub tail_save_interval: usize,
    /// Maximum number of `tail_epoch_XXXX.safetensors` snapshots retained on disk (`24` default; `0` = unlimited).
    #[arg(long, default_value_t = 24)]
    pub max_tail_checkpoints: usize,
    /// Action sampling temperature during self-play trajectory collection.
    #[arg(long, default_value_t = 1.0)]
    pub temperature: f32,
    #[arg(long, default_value_t = 1.0)]
    pub max_grad_norm: f32,
    /// Fraction of opponent seats assigned to historical PFSP league snapshots (`0.45` -> `55%` learner seat probability).
    #[arg(long, default_value_t = 0.45)]
    pub pfsp_ratio: f32,
    /// PFSP opponent difficulty weighting exponent.
    #[arg(long, default_value_t = 2.0)]
    pub pfsp_power: f64,
    /// Minimum number of table seats guaranteed to run the active learner per self-play game (`1..=4`).
    #[arg(long, default_value_t = 1)]
    pub min_learner_seats: usize,
    /// Optional separate baseline examiner `.safetensors` pinned into `OpponentLeague` (defaults to `--init-weights`).
    #[arg(long)]
    pub examiner_weights: Option<PathBuf>,
    /// Minimum share (`0.0..=1.0`) of non-learner opponent draws guaranteed for the pinned baseline examiner (`0.0` disables floor).
    #[arg(long, default_value_t = 0.35)]
    pub examiner_floor_prob: f64,
    /// Optional final-epoch examiner floor probability (`0.0..=1.0`) for linear annealing across epochs.
    #[arg(long)]
    pub examiner_floor_end_prob: Option<f64>,
    /// Maximum number of non-pinned historical PFSP snapshots active per epoch cohort (`0` = all active).
    #[arg(long, default_value_t = 4)]
    pub active_league_cohort: usize,
    /// Rolling KL anchor promotion interval in epochs (`50` default prevents static-KL ceiling; `0` = static `t=0` anchor).
    #[arg(long, default_value_t = 50)]
    pub magnet_update_interval: usize,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) gating rolling KL anchor promotion (defaults to `1` if `--tiny-smoke`, else `128`).
    #[arg(long)]
    pub magnet_eval_wall_sets: Option<usize>,
    /// Epoch interval for pushing a new EMA snapshot into the PFSP historical league (`0` = disabled).
    #[arg(long, default_value_t = 10)]
    pub league_snapshot_interval: usize,
    /// Maximum historical snapshots retained in the PFSP opponent league.
    #[arg(long, default_value_t = 24)]
    pub max_league_snapshots: usize,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long)]
    pub bf16: bool,
    /// Save exported `.safetensors` in half-size `BF16` instead of lossless `FP32` (default).
    #[arg(long)]
    pub save_bf16: bool,
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Optional WebSocket listener (`<HOST:PORT>`) accepting hot-pluggable `janri worker` GPUs.
    #[arg(long)]
    pub worker_listen: Option<String>,
    /// Optional shared authentication token required from connecting `janri worker` nodes (`JANRI_WORKER_TOKEN`).
    #[arg(long, env = "JANRI_WORKER_TOKEN")]
    pub worker_token: Option<String>,
    /// Refresh the transient learner model & league cohort published to remote Workers every N epochs (`1` default).
    #[arg(long, default_value_t = 1)]
    pub worker_sync_every: usize,
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long)]
    pub allow_pure_cpu_smoke: bool,
    /// Optional fixed `.safetensors` anchor for periodic 4-seat duplicate evaluation (defaults to `t=0` initial weights).
    #[arg(long)]
    pub eval_anchor: Option<PathBuf>,
    /// Run periodic 4-seat duplicate evaluation every N epochs (`0` = disabled; defaults to `0` if `--tiny-smoke`, else `25`).
    #[arg(long)]
    pub eval_interval: Option<usize>,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) per periodic evaluation.
    #[arg(long, default_value_t = 64)]
    pub eval_wall_sets: usize,
    /// Save full `--resume` bundle (`master + ema + magnet + AdamW moments + league`) every N epochs when `--save-dir` is set (`0` = disabled).
    #[arg(long, default_value_t = 10)]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<save_dir>/resume/resume_state.json` if present.
    #[arg(long)]
    pub resume: bool,
    /// Optional explicit resume directory (defaults to `--save-dir` when `--resume` is set).
    #[arg(long)]
    pub resume_dir: Option<PathBuf>,
    #[arg(long)]
    pub save_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 2026)]
    pub seed: u64,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct TrainPackV2ShardsArgs {
    /// Input `.zip` archives, `.mjson(.gz)` files, or directories (e.g. `/mnt/d/develop/project/majsoul/tenhou`).
    #[arg(long, visible_alias = "input", required = true, num_args = 1..)]
    pub mjson_dir: Vec<PathBuf>,
    /// Root output directory (writes `<out_dir>/train/*.jv2shard`, `<out_dir>/val/*.jv2shard`, and `v2_cleaning_report.json`).
    #[arg(long)]
    pub out_dir: PathBuf,
    /// Optional explicit validation output directory (defaults to `<out_dir>/val`).
    #[arg(long)]
    pub val_out_dir: Option<PathBuf>,
    /// Verified 4-player Hanchan games packed per `.jv2shard` file.
    #[arg(long, default_value_t = 16_384)]
    pub games_per_shard: usize,
    /// Filter strictly to 4-player Tenhou Phoenix Hanchan (`00a9`) filenames (`true` default).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub require_phoenix: bool,
    /// Optional minimum Tenhou log year filter.
    #[arg(long)]
    pub min_year: Option<u16>,
    /// Maximum training log year; games strictly newer than this (e.g. `2026` when `2025`) form the chronological validation set.
    #[arg(long, default_value_t = 2025)]
    pub max_train_year: u16,
    /// Fallback validation split ratio if `0` games are newer than `--max-train-year`.
    #[arg(long, default_value_t = 0.02)]
    pub fallback_val_ratio: f32,
    /// Optional cap on total verified games (`0` = pack all valid games).
    #[arg(long, default_value_t = 0)]
    pub max_games: usize,
    /// Ruleset used during replay verification (`tenhou-hanchan` 4P default, or `tenhou-sanma-hanchan` with `--sanma`).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Pack 3-player Sanma (`gm-00b9` `108`-tile) `.mjson` logs into `.jv2shard` shards.
    #[arg(long)]
    pub sanma: bool,
    /// Deterministic RNG seed for global cross-year shuffling.
    #[arg(long, default_value_t = 20261219)]
    pub seed: u64,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
}

#[derive(Clone, Debug, Args)]
pub struct TrainV2SlArgs {
    /// Training `.jv2shard` directory or file paths.
    #[arg(long, visible_alias = "train-shards", required = true, num_args = 1..)]
    pub shard_dir: Vec<PathBuf>,
    /// Optional validation `.jv2shard` directory or file paths (e.g. `2026` held-out validation set).
    #[arg(long, visible_alias = "val-shards", num_args = 0..)]
    pub val_shard_dir: Vec<PathBuf>,
    /// Optional existing `Janri v2` `.safetensors` weights to initialize from.
    #[arg(long)]
    pub init_weights: Option<PathBuf>,
    /// Whole-kyoku sequences per GPU micro-batch forward/backward (`16` default on Dual 5090; use `8` on 24GB 3090 Ti).
    #[arg(long, default_value_t = 16)]
    pub microbatch_kyokus: usize,
    /// Micro-batches accumulated per GPU per optimizer step (`3` default => `96` kyokus/step across 2 GPUs; use `12` with `--microbatch-kyokus 8` on 1 GPU).
    #[arg(long, default_value_t = 3)]
    pub grad_accum_per_gpu: usize,
    #[arg(long, default_value_t = 36_000)]
    pub max_steps: usize,
    #[arg(long, default_value_t = 1_000)]
    pub warmup_steps: usize,
    #[arg(long, visible_alias = "peak-lr", default_value_t = 1.5e-3)]
    pub peak_muon_lr: f32,
    #[arg(long, visible_alias = "min-lr", default_value_t = 5.0e-5)]
    pub min_muon_lr: f32,
    #[arg(long, default_value_t = 1.5e-3)]
    pub peak_lr_actor: f32,
    #[arg(long, default_value_t = 1.5e-3)]
    pub peak_lr_critic: f32,
    #[arg(long, default_value_t = 0.95)]
    pub muon_momentum: f32,
    #[arg(long, visible_alias = "muon-wd", default_value_t = 0.01)]
    pub wd_actor: f32,
    #[arg(long, default_value_t = 0.01)]
    pub wd_critic: f32,
    #[arg(long, default_value_t = 1.0)]
    pub q_loss_coef: f32,
    #[arg(long, default_value_t = 0.35)]
    pub aux_loss_coef: f32,
    #[arg(long, default_value_t = 1.0)]
    pub max_grad_norm: f32,
    #[arg(long, default_value_t = 0.9992)]
    pub ema_decay: f32,
    #[arg(long, default_value_t = 0.9998)]
    pub tail_ema_decay: f32,
    /// Final fraction of `--max-steps` running Phase 2 Modern-Elite `70/30` annealing (`0.25` default).
    #[arg(long, default_value_t = 0.25)]
    pub elite_tail_fraction: f32,
    #[arg(long, default_value_t = 0.70)]
    pub elite_mix_prob: f32,
    #[arg(long, default_value_t = 2019)]
    pub elite_min_year: u16,
    #[arg(long, default_value_t = 1.0)]
    pub elite_min_eb_pt: f32,
    /// Disable `$S_3$` suit permutation augmentation.
    #[arg(long)]
    pub no_suit_augment: bool,
    #[arg(long, default_value_t = 0.003)]
    pub alpha_min: f32,
    #[arg(long, default_value_t = 0.003)]
    pub alpha_max: f32,
    #[arg(long, default_value_t = 1_500)]
    pub val_interval: usize,
    #[arg(long, default_value_t = 2_048)]
    pub max_val_kyokus: usize,
    /// Optional fixed `.safetensors` anchor (e.g. `models/janri_v1_ppo.safetensors`) for periodic duplicate evaluation.
    #[arg(long)]
    pub eval_anchor: Option<PathBuf>,
    #[arg(long, default_value_t = 9_000)]
    pub eval_interval: usize,
    #[arg(long, default_value_t = 125)]
    pub eval_wall_sets: usize,
    #[arg(long, default_value_t = 50)]
    pub log_interval: usize,
    #[arg(long, default_value_t = 1_500)]
    pub checkpoint_interval: usize,
    #[arg(long)]
    pub resume: bool,
    #[arg(long)]
    pub save_dir: Option<PathBuf>,
    #[arg(long)]
    pub cuda: bool,
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Comma-separated CUDA device IDs (e.g. `0,1` for Dual `RTX 5090` data-parallel sequence SL).
    #[arg(long)]
    pub cuda_devices: Option<String>,
    #[arg(long)]
    pub bf16: bool,
    #[arg(long)]
    pub save_bf16: bool,
    /// Strip `v2.oracle_critic.*` on exported output (leave false so `Q_oracle` transfers into `train-v2-vrpo`).
    #[arg(long)]
    pub strip_oracle_critic: bool,
    /// Train 3-player Sanma `Janri v2` (`$S_2$` Pin/Sou augmentation, `num_players = 3`).
    #[arg(long)]
    pub sanma: bool,
    /// Optional explicit ruleset override for sequence SL replay reconstruction.
    #[arg(long)]
    pub ruleset: Option<String>,
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long)]
    pub allow_pure_cpu_smoke: bool,
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long, default_value_t = 20261219)]
    pub seed: u64,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct TrainV2VrpoArgs {
    /// Optional existing `Janri v2` `.safetensors` checkpoint to initialize FTT weights directly.
    #[arg(long)]
    pub init_weights: Option<PathBuf>,
    /// Optional `Janri v1` Teacher `.safetensors` (e.g. `models/janri_v1_ppo.safetensors`) for
    /// Stage A Online `Teacher -> FTT-Student` Sequence Distillation Warmup (`0%` anchor afterward).
    #[arg(long, visible_alias = "warm-start")]
    pub distill_teacher: Option<PathBuf>,
    /// Optional `.mjson` / `.mjson.gz` files or directories for Stage A offline sequence BC warmup.
    #[arg(long, num_args = 0..)]
    pub mjson_bc: Vec<PathBuf>,
    /// Number of Stage A Online Sequence Distillation / `.mjson` BC warmup epochs (`0` = skip Stage A).
    #[arg(long)]
    pub distill_epochs: Option<usize>,
    /// Disable `$S_3$` suit permutation augmentation during Stage A sequence distillation / BC.
    #[arg(long)]
    pub no_distill_suit_augment: bool,
    /// Number of Stage B frozen-Actor Critic warmup epochs (`12` default; `0` when `--tiny-smoke`).
    #[arg(long)]
    pub warmup_critic_epochs: Option<usize>,
    /// `FTT` Eq. (C.3) plateau epochs `T_stable` (`600` default).
    #[arg(long, default_value_t = 600)]
    pub t_stable: usize,
    /// Total training epochs (`1000` default).
    #[arg(long, default_value_t = 1_000)]
    pub epochs: usize,
    /// Self-play Hanchan games generated per epoch (`128` default).
    #[arg(long, visible_alias = "num-envs", default_value_t = 128)]
    pub games_per_epoch: usize,
    /// Max concurrent self-play tables per GPU worker (`128` default).
    #[arg(long, default_value_t = 128)]
    pub max_concurrent_tables: usize,
    /// Number of globally shuffled macro-steps (legacy fallback / Critic default, `16` default).
    #[arg(long, default_value_t = 16)]
    pub macro_steps: usize,
    /// Number of globally shuffled Actor macro-steps per epoch (`4` default in v3).
    #[arg(long)]
    pub actor_macro_steps: Option<usize>,
    /// Number of globally shuffled Critic macro-steps per pass (`16` default in v3).
    #[arg(long)]
    pub critic_macro_steps: Option<usize>,
    /// Number of whole-kyoku sequences packed per GPU micro-batch (`16` default on 3090 Ti).
    #[arg(long, default_value_t = 16)]
    pub microbatch_kyokus: usize,
    /// Actor optimization passes over Step 1 on-policy advantages (`1` default per `FTT` Appendix C).
    #[arg(long, default_value_t = 1)]
    pub ppo_epochs: usize,
    /// Minimum observation QRE temperature `\alpha` (`0.003` default).
    #[arg(long, default_value_t = 0.003)]
    pub alpha_min: f32,
    /// Maximum observation QRE temperature `\alpha` (`0.003` default).
    #[arg(long, default_value_t = 0.003)]
    pub alpha_max: f32,
    /// Fixed cross-kyoku scoreboard bootstrap parameter `\lambda_{kyoku}` (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    pub lambda_kyoku: f32,
    #[arg(long, default_value_t = 1.0)]
    pub gamma: f32,
    #[arg(long, default_value_t = 0.99)]
    pub gae_lambda: f32,
    #[arg(long, default_value_t = 0.10)]
    pub clip_eps: f32,
    /// Reverse-KL penalty `\kappa` (`0.02` legacy field).
    #[arg(long, default_value_t = 0.02)]
    pub reverse_kl_kappa: f32,
    /// Simultaneous-claim counterfactual importance ratio cap `\bar{\rho}` (`4.0` default).
    #[arg(long, default_value_t = 4.0)]
    pub sim_claim_rho_max: f32,
    #[arg(long, default_value_t = 1.0)]
    pub q_loss_coef: f32,
    #[arg(long, default_value_t = 0.25)]
    pub aux_loss_coef: f32,
    /// Host-RAM Cross-Epoch Critic Replay Buffer capacity in whole Hanchans (`1024` default).
    #[arg(long, default_value_t = 1_024)]
    pub critic_replay_games: usize,
    /// Step 2 Critic optimization passes per epoch (`2` default: Pass 1 fresh + Pass 2 replay).
    #[arg(long, visible_alias = "critic-epochs")]
    pub critic_passes: Option<usize>,
    /// Optional raw-score terminal reward shaping per `10,000` points (`0.0` default).
    #[arg(long, default_value_t = 0.0)]
    pub raw_score_bonus: f32,
    /// Train 3-player Sanma `Janri v2` (`$S_2$` symmetry, `682: KITA` `+2.5` cross-mode transfer from 4P `--init-weights`).
    #[arg(long)]
    pub sanma: bool,
    /// Base Actor learning rate (`1.5e-4` default for both Actor `Muon` & `AdamW`).
    #[arg(long, visible_aliases = ["muon-lr", "lr-actor", "lr-policy"], default_value_t = 1.5e-4)]
    pub actor_lr: f32,
    /// Base Critic learning rate (`2.5e-4` default for both Critic `Muon` & `AdamW`).
    #[arg(long, visible_aliases = ["muon-critic-lr", "lr-critic"], default_value_t = 2.5e-4)]
    pub critic_lr: f32,
    /// Optional Stage A Sequence Distillation learning rate (`1.2e-3` default).
    #[arg(long, default_value_t = 1.2e-3)]
    pub distill_muon_lr: f32,
    #[arg(long, visible_aliases = ["wd-actor", "wd-backbone"], default_value_t = 0.01)]
    pub muon_wd: f32,
    #[arg(long, default_value_t = 1.0)]
    pub max_grad_norm: f32,
    /// Base per-epoch fixed `EMA` decay (`0.996` default).
    #[arg(long, default_value_t = 0.996)]
    pub ema_decay: f32,
    /// Tail per-epoch fixed `EMA` decay when `i > t_stable` (`0.9985` default).
    #[arg(long, default_value_t = 0.9985)]
    pub tail_ema_decay: f32,
    /// Epoch interval for saving `tail_epoch_*.safetensors` when `i > t_stable` (`20` default).
    #[arg(long, default_value_t = 20)]
    pub tail_save_interval: usize,
    /// Comma-separated curriculum rulesets (`tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet`).
    #[arg(long)]
    pub rulesets: Option<String>,
    /// Comma-separated sampling probabilities matching `--rulesets`.
    #[arg(long)]
    pub ruleset_probs: Option<String>,
    /// Fraction of opponent seats assigned to historical PFSP league snapshots (`0.0` pure self-play default).
    #[arg(long, default_value_t = 0.0)]
    pub pfsp_ratio: f32,
    #[arg(long, default_value_t = 2.0)]
    pub pfsp_power: f64,
    #[arg(long, default_value_t = 1)]
    pub min_learner_seats: usize,
    /// Optional fixed baseline examiner `.safetensors` placed in `OpponentLeague` (defaults to `--distill-teacher` if provided).
    #[arg(long)]
    pub examiner_weights: Option<PathBuf>,
    #[arg(long, default_value_t = 0.20)]
    pub examiner_floor_prob: f64,
    #[arg(long, default_value_t = 80)]
    pub examiner_retire_epochs: usize,
    #[arg(long)]
    pub no_examiner_retire: bool,
    #[arg(long, default_value_t = 2)]
    pub active_league_cohort: usize,
    #[arg(long, default_value_t = 10)]
    pub league_snapshot_interval: usize,
    #[arg(long, default_value_t = 8)]
    pub max_league_snapshots: usize,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    #[arg(long)]
    pub bf16: bool,
    /// Save exported `--output` `.safetensors` in half-size `BF16` instead of lossless `FP32` (default).
    #[arg(long)]
    pub save_bf16: bool,
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Comma-separated CUDA device IDs (e.g. `0,1` for Dual `RTX 5090` data-parallel VRPO Learner).
    #[arg(long)]
    pub cuda_devices: Option<String>,
    /// Optional WebSocket listener (`<HOST:PORT>`) accepting hot-pluggable `janri worker` GPUs (compact `< 12 KB/game` wire protocol).
    #[arg(long)]
    pub worker_listen: Option<String>,
    /// Optional shared authentication token required from connecting `janri worker` nodes (`JANRI_WORKER_TOKEN`).
    #[arg(long, env = "JANRI_WORKER_TOKEN")]
    pub worker_token: Option<String>,
    #[arg(long)]
    pub worker_sync_every: Option<usize>,
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long)]
    pub allow_pure_cpu_smoke: bool,
    /// Strip training-only `v2.oracle_critic.*` tensors when exporting `--output` (enabled by default unless `--keep-oracle-critic` is passed).
    #[arg(long, conflicts_with = "keep_oracle_critic")]
    pub strip_oracle_critic: bool,
    /// Retain training-only `v2.oracle_critic.*` tensors in the final `--output` checkpoint.
    #[arg(long, conflicts_with = "strip_oracle_critic")]
    pub keep_oracle_critic: bool,
    /// Optional fixed `.safetensors` anchor (e.g. `models/janri_v1_ppo.safetensors`) for periodic cross-gen 4-seat duplicate AIVAT.
    #[arg(long)]
    pub eval_anchor: Option<PathBuf>,
    /// Run periodic 4-seat duplicate evaluation every N epochs (`0` = disabled; defaults to `0` if `--tiny-smoke`, else `100`).
    #[arg(long)]
    pub eval_interval: Option<usize>,
    #[arg(long, default_value_t = 125)]
    pub eval_wall_sets: usize,
    /// Optional comma-separated rulesets for periodic duplicate evaluation (defaults to `tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league`).
    #[arg(long)]
    pub eval_rulesets: Option<String>,
    #[arg(long, default_value_t = 10)]
    pub checkpoint_interval: usize,
    #[arg(long)]
    pub resume: bool,
    #[arg(long)]
    pub resume_dir: Option<PathBuf>,
    #[arg(long)]
    pub save_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 2027)]
    pub seed: u64,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct SoupArgs {
    /// Directory containing candidate `.safetensors` checkpoints.
    #[arg(long)]
    pub candidates_dir: PathBuf,
    /// Glob pattern matching candidate filenames inside `--candidates-dir`.
    #[arg(long, default_value = "tail_*.safetensors")]
    pub pattern: String,
    /// Maximum number of candidate checkpoints evaluated (uniformly subsampling across epochs when exceeded; `0` = all).
    #[arg(long, default_value_t = 16)]
    pub max_candidates: usize,
    /// Minimum utility improvement required to accept an additional candidate into the greedy soup.
    #[arg(long, default_value_t = 0.0)]
    pub min_improvement: f64,
    /// Optional explicit baseline anchor `.safetensors` path.
    #[arg(long)]
    pub anchor: Option<PathBuf>,
    /// Comma-separated evaluation rulesets (auto-detects 4P vs 3P Sanma from candidate checkpoints when omitted).
    #[arg(long)]
    pub eval_rulesets: Option<String>,
    /// Explicitly run 3-seat symmetric duplicate Greedy Model Soup for 3-player Sanma checkpoints.
    #[arg(long)]
    pub sanma: bool,
    /// Number of 4-seat duplicate wall sets evaluated per ruleset.
    #[arg(long, visible_alias = "wall-sets", default_value_t = 16)]
    pub duplicate_seeds: usize,
    #[arg(long, default_value_t = 7777)]
    pub base_seed: u64,
    /// Optional `AuxHiddenHead` deal-in risk penalty scale during duplicate soup evaluation.
    #[arg(long, default_value_t = 0.0)]
    pub deal_in_penalty: f32,
    /// Enable All-Last `Minogashi` tactical gate during duplicate soup evaluation.
    #[arg(long)]
    pub minogashi_gate: bool,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    /// Physically strip training-only `v2.oracle_critic.*` tensors from `--output` (enabled by default unless `--keep-oracle-critic` is passed).
    #[arg(long, conflicts_with = "keep_oracle_critic")]
    pub strip_oracle_critic: bool,
    /// Retain training-only `v2.oracle_critic.*` tensors in `--output` instead of stripping them by default.
    #[arg(long, conflicts_with = "strip_oracle_critic")]
    pub keep_oracle_critic: bool,
    #[arg(long)]
    pub bf16: bool,
    /// Save exported `.safetensors` in half-size `BF16` instead of lossless `FP32` (default).
    #[arg(long)]
    pub save_bf16: bool,
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Optional WebSocket listener (`<HOST:PORT>`) accepting hot-pluggable `janri worker` GPUs.
    #[arg(long)]
    pub worker_listen: Option<String>,
    /// Optional shared authentication token required from connecting `janri worker` nodes (`JANRI_WORKER_TOKEN`).
    #[arg(long, env = "JANRI_WORKER_TOKEN")]
    pub worker_token: Option<String>,
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct InitWeightsArgs {
    /// Architecture generation (`v1` or `v2`).
    #[arg(long, default_value = "v2")]
    pub generation: String,
    /// Initialize compact `tiny_smoke` architecture (`d_model=64, layers=2`) instead of full 12-layer production size.
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Export tensors in `BF16` dtype instead of `F32`.
    #[arg(long)]
    pub bf16: bool,
    /// Strip `V_oracle` critic tensors on export (`Janri v2` pure inference checkpoint).
    #[arg(long)]
    pub strip_oracle_critic: bool,
    /// Initialize 3-player Sanma `Janri v2` metadata (`num_players = 3`).
    #[arg(long)]
    pub sanma: bool,
    /// Destination `.safetensors` file path.
    #[arg(long)]
    pub output: PathBuf,
}

#[derive(Clone, Debug, Args)]
pub struct BenchArgs {
    /// Number of full Hanchan self-play state-machine games to benchmark.
    #[arg(long, default_value_t = 200)]
    pub games: usize,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    /// Optional `.safetensors` weights to benchmark neural forward throughput (uses `tiny_smoke(V2)` if omitted).
    #[arg(long)]
    pub weights: Option<PathBuf>,
    /// Ruleset for state-machine benchmark (auto-detects `tenhou-sanma-hanchan` when `--sanma` or 3P `--weights` is given).
    #[arg(long)]
    pub ruleset: Option<String>,
    /// Benchmark 3-player Sanma (`108`-tile wall + `Kita`).
    #[arg(long)]
    pub sanma: bool,
    /// Number of forward steps (each of size `--batch-size`) to time.
    #[arg(long, default_value_t = 256)]
    pub infer_steps: usize,
    /// Batch size per neural forward pass (`1` = single-step latency; `256` = batched self-play throughput).
    #[arg(long, default_value_t = 1)]
    pub batch_size: usize,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
    /// Optional comma-separated CUDA device IDs (`0,1,...`) for multi-GPU batched forward benchmark.
    #[arg(long)]
    pub cuda_devices: Option<String>,
}

#[derive(Clone, Debug, Args)]
pub struct BoardArgs {
    /// Root directory (or run directory) scanned recursively for `metrics.jsonl` runs.
    #[arg(long, default_value = "checkpoints")]
    pub logdir: PathBuf,
    /// Bind address for the local HTTP dashboard server.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// TCP port for the local HTTP dashboard server (`http://127.0.0.1:6006`).
    #[arg(long, default_value_t = 6006)]
    pub port: u16,
    /// Instead of starting a live HTTP server, bundle all discovered runs under `--logdir` into a single offline `.html` file and exit.
    #[arg(long)]
    pub export_static: Option<PathBuf>,
}

#[derive(Clone, Debug, Args)]
pub struct WorkerArgs {
    /// Coordinator WebSocket URL (`ws://<HOST:PORT>` or `wss://<DOMAIN>/ws`).
    #[arg(long, visible_alias = "url")]
    pub connect: String,
    /// Optional authentication token matching `--worker-token` on the Coordinator (`JANRI_WORKER_TOKEN`).
    #[arg(long, env = "JANRI_WORKER_TOKEN")]
    pub worker_token: Option<String>,
    /// Optional human-readable Worker name displayed in Coordinator logs.
    #[arg(long)]
    pub name: Option<String>,
    /// Rolling concurrent self-play / duplicate table pool size on this Worker (`256` default).
    #[arg(long, default_value_t = 256)]
    pub num_envs: usize,
    /// Local directory caching immutable league & anchor checkpoints by `SHA-256` content hash.
    #[arg(long, default_value = ".janri_worker_cache")]
    pub cache_dir: PathBuf,
    /// Exit after a single Coordinator session instead of auto-reconnecting indefinitely.
    #[arg(long)]
    pub once: bool,
    /// Optional Rayon worker thread count.
    #[arg(long)]
    pub threads: Option<usize>,
    /// Request `BF16` execution when compiled with `libtorch`.
    #[arg(long)]
    pub bf16: bool,
    /// Request CUDA execution when compiled with `libtorch` and GPU is visible.
    #[arg(long)]
    pub cuda: bool,
    /// Target CUDA device index (`0` default; e.g. `--cuda-device 1` for a second local GPU).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: usize,
}

/// Parse a human-friendly ruleset identifier into its canonical [`RulesetConfig`].
pub fn parse_ruleset_name(s: &str) -> Result<RulesetConfig> {
    let normalized = s.trim().to_ascii_lowercase().replace('_', "-");
    match normalized.as_str() {
        "tenhou-hanchan" | "tenhou" | "00a9" => Ok(RulesetConfig::tenhou_hanchan()),
        "tenhou-tonpu" | "tonpu" | "00a1" => Ok(RulesetConfig::tenhou_tonpu()),
        "mahjong-soul" | "majsoul" | "mahjong-soul-hanchan" => {
            Ok(RulesetConfig::mahjong_soul_hanchan())
        }
        "mahjong-soul-tournament" | "majsoul-tournament" => {
            Ok(RulesetConfig::mahjong_soul_tournament())
        }
        "riichi-dev-openskill" | "riichi-dev" | "openskill" => {
            Ok(RulesetConfig::riichi_dev_openskill())
        }
        "m-league" | "mleague" => Ok(RulesetConfig::m_league()),
        "tenhou-sanma-hanchan" | "tenhou-sanma" | "sanma" | "sanma-hanchan" | "00b9" => {
            Ok(RulesetConfig::tenhou_sanma_hanchan())
        }
        "tenhou-sanma-tonpu" | "sanma-tonpu" | "00b1" => Ok(RulesetConfig::tenhou_sanma_tonpu()),
        "mahjong-soul-sanma" | "majsoul-sanma" | "mahjong-soul-sanma-hanchan" => {
            Ok(RulesetConfig::mahjong_soul_sanma_hanchan())
        }
        "sanma-openskill" | "riichi-dev-sanma" => Ok(RulesetConfig::sanma_openskill()),
        "sanma-marudori" | "tenhou-sanma-marudori" => {
            Ok(RulesetConfig::tenhou_sanma_hanchan().with_tsumo_loss(false))
        }
        _ => bail!(
            "unknown ruleset '{s}': expected 4P (`tenhou-hanchan`, `tenhou-tonpu`, `mahjong-soul`, `mahjong-soul-tournament`, `riichi-dev-openskill`, `m-league`) or 3P Sanma (`tenhou-sanma-hanchan`, `tenhou-sanma-tonpu`, `majsoul-sanma`, `sanma-openskill`, `sanma-marudori`)"
        ),
    }
}

fn parse_generation_name(s: &str) -> Result<ModelGeneration> {
    match s.trim().to_ascii_lowercase().as_str() {
        "v1" | "1" | "janri-v1" => Ok(ModelGeneration::V1),
        "v2" | "2" | "janri-v2" => Ok(ModelGeneration::V2),
        _ => bail!("unknown model generation '{s}': expected `v1` or `v2`"),
    }
}

fn effective_use_cuda(requested_cuda: bool) -> bool {
    if !requested_cuda {
        return false;
    }
    !matches!(
        std::env::var("CUDA_VISIBLE_DEVICES"),
        Ok(v) if v.trim().is_empty() || v.trim() == "-1"
    )
}

pub fn parse_cuda_devices(
    cuda_device: usize,
    cuda_devices_csv: Option<&str>,
) -> Result<Vec<usize>> {
    let Some(csv) = cuda_devices_csv else {
        return Ok(vec![cuda_device]);
    };
    let mut out = Vec::new();
    for part in csv.split(',') {
        let t = part.trim();
        if t.is_empty() {
            continue;
        }
        let id = t
            .parse::<usize>()
            .with_context(|| format!("invalid CUDA device index '{t}' in --cuda-devices"))?;
        if !out.contains(&id) {
            out.push(id);
        }
    }
    if out.is_empty() {
        bail!("--cuda-devices must specify at least one valid GPU device index (e.g. `0,1`)");
    }
    Ok(out)
}

fn configure_rayon_threads(threads: Option<usize>) {
    let mut builder = rayon::ThreadPoolBuilder::new().stack_size(WORKER_STACK_SIZE_BYTES);
    if let Some(n) = threads
        && n > 0
    {
        builder = builder.num_threads(n);
    }
    let _ = builder.build_global();
}

fn parse_ruleset_mix(
    rulesets_csv: Option<&str>,
    probs_csv: Option<&str>,
    default_sanma: bool,
) -> Result<RulesetMixConfig> {
    let Some(r_str) = rulesets_csv else {
        return Ok(if default_sanma {
            RulesetMixConfig::v2_sanma_multi_ruleset()
        } else {
            RulesetMixConfig::v2_multi_ruleset()
        });
    };
    let names: Vec<&str> = r_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        bail!("--rulesets cannot be empty");
    }

    let weights: Vec<f32> = if let Some(p_str) = probs_csv {
        let parsed: Vec<f32> = p_str
            .split(',')
            .map(|x| {
                x.trim()
                    .parse::<f32>()
                    .with_context(|| format!("invalid probability '{x}' in --ruleset-probs"))
            })
            .collect::<Result<Vec<_>>>()?;
        if parsed.len() != names.len() {
            bail!(
                "--ruleset-probs length ({}) must match --rulesets length ({})",
                parsed.len(),
                names.len()
            );
        }
        parsed
    } else {
        vec![1.0 / (names.len() as f32); names.len()]
    };

    let mut saw_4p = false;
    let mut saw_3p = default_sanma;
    let mut mix = RulesetMixConfig {
        is_sanma: default_sanma,
        tenhou_prob: 0.0,
        tonpu_prob: 0.0,
        openskill_prob: 0.0,
        majsoul_prob: 0.0,
        m_league_prob: 0.0,
        dirichlet_prob: 0.0,
    };
    for (name, w) in names.into_iter().zip(weights) {
        if w < 0.0 {
            bail!("negative ruleset probability {w} for '{name}'");
        }
        let norm = name.to_ascii_lowercase().replace('_', "-");
        if norm == "dirichlet" || norm == "sanma-dirichlet" {
            if norm == "sanma-dirichlet" {
                saw_3p = true;
            }
            mix.dirichlet_prob += w;
        } else {
            let rs = parse_ruleset_name(&norm)?;
            if rs.is_sanma() {
                saw_3p = true;
            } else {
                saw_4p = true;
            }
            match norm.as_str() {
                "tenhou-hanchan"
                | "tenhou"
                | "00a9"
                | "tenhou-sanma-hanchan"
                | "tenhou-sanma"
                | "sanma"
                | "sanma-hanchan"
                | "00b9" => {
                    mix.tenhou_prob += w;
                }
                "tenhou-tonpu" | "tonpu" | "00a1" | "tenhou-sanma-tonpu" | "sanma-tonpu"
                | "00b1" => {
                    mix.tonpu_prob += w;
                }
                "riichi-dev-openskill"
                | "riichi-dev"
                | "openskill"
                | "sanma-openskill"
                | "riichi-dev-sanma" => {
                    mix.openskill_prob += w;
                }
                "mahjong-soul"
                | "majsoul"
                | "mahjong-soul-hanchan"
                | "mahjong-soul-tournament"
                | "majsoul-tournament"
                | "mahjong-soul-sanma"
                | "majsoul-sanma"
                | "mahjong-soul-sanma-hanchan" => {
                    mix.majsoul_prob += w;
                }
                "m-league" | "mleague" | "sanma-marudori" | "tenhou-sanma-marudori" => {
                    mix.m_league_prob += w;
                }
                _ => unreachable!(),
            }
        }
    }
    if saw_3p && saw_4p {
        bail!("cannot mix 3-player Sanma and 4-player rulesets in --rulesets");
    }
    mix.is_sanma = saw_3p;
    Ok(mix)
}

fn verify_flat_directory_fallback(
    dir: &Path,
    rules: RulesetConfig,
    limit: usize,
) -> Result<(usize, usize, usize, usize, Vec<String>)> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("failed to list {}", dir.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| {
            p.is_file()
                && p.extension()
                    .is_some_and(|ext| matches!(ext.to_str(), Some("mjson" | "jsonl" | "gz")))
        })
        .collect();
    files.sort();
    files.truncate(limit);

    let results: Vec<Result<GameVerifyStatus, String>> = files
        .par_iter()
        .map(|path| {
            open_mjai_reader(path)
                .and_then(|rdr| verify_mjai_stream(rdr, rules))
                .map_err(|e| format!("{}: {e:#}", path.display()))
        })
        .collect();

    let mut games_verified = 0usize;
    let mut total_kyokus = 0usize;
    let mut total_decisions = 0usize;
    let mut multi_kan = 0usize;
    let mut errors = Vec::new();

    for res in results {
        match res {
            Ok(GameVerifyStatus::Verified {
                kyokus,
                decisions_checked,
                multi_kan_selects,
            }) => {
                games_verified += 1;
                total_kyokus += kyokus;
                total_decisions += decisions_checked;
                multi_kan += multi_kan_selects;
            }
            Ok(GameVerifyStatus::SkippedIncomplete) => {}
            Err(err_msg) => errors.push(err_msg),
        }
    }
    Ok((
        games_verified,
        total_kyokus,
        total_decisions,
        multi_kan,
        errors,
    ))
}

pub fn execute_cli(cli: Cli) -> Result<()> {
    configure_rayon_threads(cli.command.requested_threads());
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
            let (ruleset_label, rules) = match args.ruleset.as_deref() {
                Some(rs) => (rs.to_string(), parse_ruleset_name(rs)?),
                None if args.sanma || engine.config().is_sanma() || log_looks_sanma => (
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ),
                None => (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
            };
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
        Commands::EvalDuplicate(args) => {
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

            let cand_eng_opt: Option<Arc<InferenceEngine>> = match cand_w_opt {
                Some(w) => Some(Arc::new(InferenceEngine::from_weights_on_device(
                    w,
                    use_cuda,
                    args.cuda_device,
                    args.bf16,
                )?)),
                None => None,
            };
            let base_eng_opt: Option<Arc<InferenceEngine>> =
                if args.challenger.is_some() && args.challenger == args.anchor {
                    cand_eng_opt.clone()
                } else {
                    match base_w_opt {
                        Some(w) => Some(Arc::new(InferenceEngine::from_weights_on_device(
                            w,
                            use_cuda,
                            args.cuda_device,
                            args.bf16,
                        )?)),
                        None => None,
                    }
                };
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
                        args.cuda_device,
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
                let cand_eng = cand_eng_opt.expect("native Challenger loaded");
                let base_eng = base_eng_opt.expect("native Anchor loaded");
                let _cand_queue;
                let _base_queue;
                let (cand_client, base_client): (BatchClient, BatchClient) =
                    if challenger_search.is_some() {
                        let active_games = args
                            .duplicate_seeds
                            .max(1)
                            .saturating_mul(ruleset.active_players());
                        let worker_threads = rayon::current_num_threads().max(1);
                        let max_in_flight = args
                            .num_envs
                            .min(active_games)
                            .min(worker_threads)
                            .clamp(1, 512);
                        let cand_cap = (max_in_flight / 2).max(1);
                        let cq = BatchInferenceQueue::new(cand_eng, cand_cap, 120);
                        let bq = BatchInferenceQueue::new(base_eng, max_in_flight, 120);
                        let cc = cq.client();
                        let bc = bq.client();
                        _cand_queue = Some(cq);
                        _base_queue = Some(bq);
                        (cc, bc)
                    } else {
                        _cand_queue = None;
                        _base_queue = None;
                        (BatchClient::direct(cand_eng), BatchClient::direct(base_eng))
                    };
                evaluate_duplicate_4seat_distributed(
                    &cand_client,
                    &base_client,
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
        Commands::TrainPackJshards(args) => {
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
        Commands::TrainV1Sl(args) => {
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
        Commands::TrainV1Mpo(args) => {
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
        Commands::TrainV1Ppo(args) => {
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
        Commands::TrainPackV2Shards(args) => {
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
        Commands::TrainV2Sl(args) => {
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
        Commands::TrainV2Vrpo(args) => {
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
            let has_stage_a_source = args.distill_teacher.is_some() || !args.mjson_bc.is_empty();
            let distill_epochs = match args.distill_epochs {
                Some(n) => n,
                None if !has_stage_a_source => 0,
                None if args.tiny_smoke => 1,
                None => 4,
            };
            let warmup_critic_epochs = match args.warmup_critic_epochs {
                Some(n) => n,
                None if args.tiny_smoke => 0,
                None => 48,
            };
            let mut eval_rulesets = Vec::new();
            if let Some(ref rs_list) = args.eval_rulesets {
                for item in rs_list.split(',') {
                    let t = item.trim();
                    if !t.is_empty() {
                        let rs = parse_ruleset_name(t)?;
                        if rs.is_sanma() != is_sanma {
                            bail!(
                                "--eval-rulesets '{}' num_players ({}) mismatches train-v2-vrpo mode (is_sanma={is_sanma})",
                                t,
                                rs.num_players
                            );
                        }
                        eval_rulesets.push((t.to_string(), rs));
                    }
                }
            } else if is_sanma {
                eval_rulesets.push((
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ));
                eval_rulesets.push((
                    "sanma-openskill".to_string(),
                    RulesetConfig::sanma_openskill(),
                ));
                eval_rulesets.push((
                    "majsoul-sanma".to_string(),
                    RulesetConfig::mahjong_soul_sanma_hanchan(),
                ));
            } else {
                eval_rulesets.push((
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ));
                eval_rulesets.push((
                    "riichi-dev-openskill".to_string(),
                    RulesetConfig::riichi_dev_openskill(),
                ));
                eval_rulesets.push((
                    "mahjong-soul".to_string(),
                    RulesetConfig::mahjong_soul_hanchan(),
                ));
                eval_rulesets.push(("m-league".to_string(), RulesetConfig::m_league()));
            }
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
                distill_teacher_path: args.distill_teacher,
                mjson_bc_paths: args.mjson_bc,
                distill_epochs,
                distill_suit_augment: !args.no_distill_suit_augment,
                warmup_critic_epochs,
                t_stable: args.t_stable.max(1),
                epochs: args.epochs,
                games_per_epoch: args.games_per_epoch.max(1),
                max_concurrent_tables: args.max_concurrent_tables.max(1),
                macro_steps: args.macro_steps.max(1),
                actor_macro_steps: args.actor_macro_steps.unwrap_or(4).max(1),
                critic_macro_steps: args.critic_macro_steps.unwrap_or(args.macro_steps).max(1),
                microbatch_kyokus: args.microbatch_kyokus.max(1),
                ppo_epochs_per_rollout: args.ppo_epochs.max(1),
                critic_passes,
                critic_replay_games: args.critic_replay_games,
                alpha_min: args.alpha_min,
                alpha_max: args.alpha_max,
                lambda_kyoku: args.lambda_kyoku.clamp(0.0, 1.0),
                gamma: args.gamma,
                gae_lambda: args.gae_lambda,
                clip_eps: args.clip_eps,
                reverse_kl_kappa: args.reverse_kl_kappa,
                sim_claim_rho_max: args.sim_claim_rho_max.max(1.0),
                q_loss_coef: args.q_loss_coef,
                aux_loss_coef: args.aux_loss_coef,
                raw_score_bonus_per_10k: args.raw_score_bonus,
                actor_lr: args.actor_lr,
                critic_lr: args.critic_lr,
                distill_lr: args.distill_muon_lr,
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
                verify_epoch_state_locks: false,
            };
            let report = run_v2_vrpo(&cfg)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Commands::Soup(args) => {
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
        Commands::Bench(args) => {
            configure_rayon_threads(args.threads);
            let use_cuda = effective_use_cuda(args.cuda);
            let devices = parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?;
            let bsz = args.batch_size.max(1);
            let loaded_weights = match args.weights {
                Some(ref p) => Some(JanriWeights::load_safetensors(p)?),
                None => None,
            };
            let weights_is_sanma = loaded_weights.as_ref().is_some_and(|w| w.config.is_sanma());
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma || weights_is_sanma => RulesetConfig::tenhou_sanma_hanchan(),
                None => RulesetConfig::tenhou_hanchan(),
            };
            let p_u8 = rules.active_players() as u8;

            // 1. Single-core primitive microbenchmarks (`ns/call` & `µs/call`).
            run_primitive_microbenchmarks(rules);

            // 2. State-machine parallel self-play throughput benchmark (`games/sec`).
            let t_sm = Instant::now();
            let (total_kyokus, total_decisions): (usize, usize) = (0..args.games)
                .into_par_iter()
                .map(|g_idx| {
                    use rand::prelude::*;
                    use rand_chacha::ChaCha8Rng;
                    let seed = 0xBEEF_0000 + (g_idx as u64);
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let mut game = GameState::new(rules, seed);
                    let mut kyokus = 0usize;
                    let mut decisions = 0usize;
                    while !game.is_game_over {
                        kyokus += 1;
                        while game.kyoku.phase != DecisionPhase::Finished {
                            for seat in 0..p_u8 {
                                let m = game.kyoku.legal_actions(seat);
                                if !m.is_empty() {
                                    decisions += 1;
                                    let chosen = if m.is_forced() {
                                        m.first_action().unwrap()
                                    } else {
                                        let count = m.count() as usize;
                                        let pick = rng.random_range(0..count);
                                        m.iter().nth(pick).unwrap()
                                    };
                                    game.kyoku.apply_action(seat, chosen);
                                    break;
                                }
                            }
                        }
                        game.advance_after_kyoku();
                    }
                    (kyokus, decisions)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let sm_secs = t_sm.elapsed().as_secs_f64().max(1e-6);

            // 3. Neural inference benchmark (`steps/sec` & `decisions/sec`).
            let engine = match loaded_weights {
                Some(loaded) => {
                    InferenceEngine::from_weights_on_devices(loaded, use_cuda, &devices, args.bf16)?
                }
                None => {
                    let init_mc = if rules.is_sanma() {
                        ModelConfig::tiny_sanma_smoke()
                    } else {
                        ModelConfig::tiny_smoke(ModelGeneration::V2)
                    };
                    let init_w = JanriWeights::init(init_mc, 2026);
                    InferenceEngine::from_weights_on_devices(init_w, use_cuda, &devices, args.bf16)?
                }
            };
            let sample_gs = GameState::new(rules, 777);
            let t_nn = Instant::now();
            if engine.generation() == ModelGeneration::V2 {
                let cond = janri_core::V2RewardCond::from_rules(&rules);
                let v2_obs = V2EntityObs::encode(
                    &sample_gs.kyoku,
                    sample_gs.kyoku.oya,
                    cond,
                    V2_DEFAULT_EVAL_ALPHA,
                    false,
                );
                let v2_mask = sample_gs.kyoku.legal_v2_actions(sample_gs.kyoku.oya);
                if bsz == 1 {
                    let mut ring = engine.v2_new_ring();
                    for step in 0..args.infer_steps {
                        if step > 0 && step.is_multiple_of(64) {
                            ring.reset();
                        }
                        let out = engine.v2_forward_with_ring(
                            &mut ring,
                            &v2_obs,
                            None,
                            v2_mask,
                            cond,
                            true,
                        );
                        std::hint::black_box(out.expected_utility);
                    }
                } else {
                    engine.v2_pool_init(bsz);
                    let slot_ids: Vec<u32> = (0..bsz as u32).collect();
                    engine.v2_pool_reset_slots(&slot_ids);
                    let obs_batch = vec![v2_obs; bsz];
                    let mask_batch = vec![v2_mask; bsz];
                    let cond_batch = vec![cond; bsz];
                    for step in 0..args.infer_steps {
                        if step > 0 && step.is_multiple_of(64) {
                            engine.v2_pool_reset_slots(&slot_ids);
                        }
                        let outs = engine.v2_pool_forward_batch(
                            &slot_ids,
                            true,
                            &obs_batch,
                            None,
                            &mask_batch,
                            &cond_batch,
                        );
                        std::hint::black_box(outs[0].expected_utility);
                    }
                }
            } else {
                let pub_obs = PublicObs::encode(&sample_gs.kyoku, sample_gs.kyoku.oya);
                let legal_mask = sample_gs.kyoku.legal_actions(sample_gs.kyoku.oya);
                if bsz == 1 {
                    for _ in 0..args.infer_steps {
                        let out = engine.forward_single(
                            &pub_obs,
                            None,
                            legal_mask,
                            rules.rank_weights,
                            InferenceGatingConfig::default(),
                        );
                        std::hint::black_box(out.expected_utility);
                    }
                } else {
                    let pub_batch = vec![pub_obs; bsz];
                    let mask_batch = vec![legal_mask; bsz];
                    let rw_batch = vec![rules.rank_weights; bsz];
                    for _ in 0..args.infer_steps {
                        let outs = engine.forward_batch(
                            &pub_batch,
                            None,
                            &mask_batch,
                            &rw_batch,
                            InferenceGatingConfig::default(),
                        );
                        std::hint::black_box(outs[0].expected_utility);
                    }
                }
            }
            let nn_secs = t_nn.elapsed().as_secs_f64().max(1e-6);
            let total_nn_items = args.infer_steps.saturating_mul(bsz);

            println!(
                "State Machine : {} games ({} kyokus, {} decisions) in {:.3}s -> {:.1} games/sec ({:.0} decisions/sec)",
                args.games,
                total_kyokus,
                total_decisions,
                sm_secs,
                (args.games as f64) / sm_secs,
                (total_decisions as f64) / sm_secs,
            );
            println!(
                "Neural Engine : {} batches x B={} ({} decisions) in {:.3}s -> {:.1} decisions/sec ({:.3} ms/batch)",
                args.infer_steps,
                bsz,
                total_nn_items,
                nn_secs,
                (total_nn_items as f64) / nn_secs,
                (nn_secs * 1_000.0) / (args.infer_steps.max(1) as f64),
            );
            Ok(())
        }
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

fn run_primitive_microbenchmarks(rules: RulesetConfig) {
    // 0. Cold-start Base-5 table initialization (`OnceLock`, measured before any shanten/game call).
    let t_tbl = Instant::now();
    let tbl_ref = std::hint::black_box(janri_shanten::tables::tables());
    let tbl_ms = t_tbl.elapsed().as_secs_f64() * 1_000.0;
    std::hint::black_box(tbl_ref.suit.len());

    // Collect 512 realistic mid-game `(KyokuState, active_seat)` snapshots + `(counts, num_melds)` hands
    // while simultaneously measuring single-core `legal_actions + apply_action` across 400 Hanchan games.
    let mut snapshots = Vec::with_capacity(512);
    let mut hand_samples: Vec<([u8; 34], usize)> = Vec::with_capacity(512);
    let mut xorshift = 0x9E37_79B9_7F4A_7C15_u64;
    let next_u64 = |st: &mut u64| -> u64 {
        let mut x = *st;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *st = x;
        x
    };

    let p_u8 = rules.active_players() as u8;
    for g_idx in 0..24_u64 {
        let mut game = GameState::new(rules, 0xCAFE_0000 + g_idx);
        let mut step_idx = 0usize;
        while !game.is_game_over && snapshots.len() < 512 {
            while game.kyoku.phase != DecisionPhase::Finished && snapshots.len() < 512 {
                for seat in 0..p_u8 {
                    let m = game.kyoku.legal_actions(seat);
                    if !m.is_empty() {
                        step_idx += 1;
                        if step_idx.is_multiple_of(23) {
                            let p = &game.kyoku.players[seat as usize];
                            hand_samples.push((p.hand.counts, p.melds.len()));
                            snapshots.push((game.kyoku.clone(), seat));
                        }
                        let chosen = if m.is_forced() {
                            m.first_action().unwrap()
                        } else {
                            let pick = (next_u64(&mut xorshift) as usize) % (m.count() as usize);
                            m.iter().nth(pick).unwrap()
                        };
                        game.kyoku.apply_action(seat, chosen);
                        break;
                    }
                }
            }
            game.advance_after_kyoku();
        }
    }

    // 1. `compute_shanten_for_players(&counts, num_melds, num_players)`
    let shanten_iters = 2_000_000usize;
    let mut shanten_sink = 0i64;
    let t_sh = Instant::now();
    for i in 0..shanten_iters {
        let sample = &hand_samples[i % hand_samples.len()];
        let s = compute_shanten_for_players(
            std::hint::black_box(&sample.0),
            std::hint::black_box(sample.1),
            rules.num_players,
        );
        shanten_sink += i64::from(std::hint::black_box(s));
    }
    let shanten_ns = t_sh.elapsed().as_secs_f64() * 1e9 / (shanten_iters as f64);
    std::hint::black_box(shanten_sink);

    // 2. `compute_shanten_and_ukeire_for_players(&counts, num_melds, num_players)`
    let ukeire_iters = 1_000_000usize;
    let mut ukeire_sink = 0u64;
    let t_uk = Instant::now();
    for i in 0..ukeire_iters {
        let sample = &hand_samples[i % hand_samples.len()];
        let res = compute_shanten_and_ukeire_for_players(
            std::hint::black_box(&sample.0),
            std::hint::black_box(sample.1),
            rules.num_players,
        );
        ukeire_sink ^= std::hint::black_box(res.ukeire_mask) ^ (res.shanten as u64);
    }
    let ukeire_ns = t_uk.elapsed().as_secs_f64() * 1e9 / (ukeire_iters as f64);
    std::hint::black_box(ukeire_sink);

    // 3. `score_agari` across 8 diverse winning hands (including multi-interpretation Takane-dori,
    //    open melds, Chinitsu, Ryanpeikou vs Chiitoitsu, and Kokushi Musou).
    let h_pinfu = HandCounts::from_tenhou_str("233445m345p678s55p").unwrap();
    let h_ryanpeikou = HandCounts::from_tenhou_str("223344m556677p88s").unwrap();
    let h_toitoi = HandCounts::from_tenhou_str("222m444s77p").unwrap();
    let m_toitoi = [
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(14),
            aka_count: 0,
            from_who: Some(1),
            called_tile: Some(Tile34(14)),
            called_is_aka: false,
        },
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(16),
            aka_count: 0,
            from_who: Some(2),
            called_tile: Some(Tile34(16)),
            called_is_aka: false,
        },
    ];
    let h_chinitsu = HandCounts::from_tenhou_str("11123455678999m").unwrap();
    let h_honitsu = HandCounts::from_tenhou_str("234678s55z").unwrap();
    let m_honitsu = [
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(33),
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(33)),
            called_is_aka: false,
        },
        MeldInfo {
            kind: MeldKind::Chi,
            base_tile: Tile34(24),
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(24)),
            called_is_aka: false,
        },
    ];
    let h_chiitoi = HandCounts::from_tenhou_str("1199m2288p3377s66z").unwrap();
    let h_kokushi = HandCounts::from_tenhou_str("19m19p19s12345677z").unwrap();
    let h_sanshoku = HandCounts::from_tenhou_str("234m234p234s777p33z").unwrap();
    let dora_ind = [Tile34(1)];
    let ura_ind = [Tile34(13)];
    let empty_melds: [MeldInfo; 0] = [];
    let scoring_rules = ScoringRules::tenhou();

    let agari_cases = [
        AgariContext {
            closed_counts: &h_pinfu.counts,
            melds: &empty_melds,
            win_tile: Tile34(2),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: true,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 1,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_ryanpeikou.counts,
            melds: &empty_melds,
            win_tile: Tile34(25),
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 2,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_toitoi.counts,
            melds: &m_toitoi,
            win_tile: Tile34(1),
            is_tsumo: false,
            seat_wind: 2,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_chinitsu.counts,
            melds: &empty_melds,
            win_tile: Tile34(4),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 1,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 1,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_honitsu.counts,
            melds: &m_honitsu,
            win_tile: Tile34(31),
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 1,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_chiitoi.counts,
            melds: &empty_melds,
            win_tile: Tile34(32),
            is_tsumo: true,
            seat_wind: 3,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_kokushi.counts,
            melds: &empty_melds,
            win_tile: Tile34(0),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_sanshoku.counts,
            melds: &empty_melds,
            win_tile: Tile34(29),
            is_tsumo: false,
            seat_wind: 2,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
    ];
    for (idx, ctx) in agari_cases.iter().enumerate() {
        assert!(
            score_agari(ctx).is_some(),
            "benchmark agari fixture {idx} must be a valid winning hand"
        );
    }

    let agari_iters = 500_000usize;
    let mut agari_sink = 0i64;
    let t_ag = Instant::now();
    for i in 0..agari_iters {
        let ctx = std::hint::black_box(&agari_cases[i & 7]);
        if let Some(sc) = score_agari(ctx) {
            agari_sink += i64::from(std::hint::black_box(sc.hand_points));
        }
    }
    let agari_ns = t_ag.elapsed().as_secs_f64() * 1e9 / (agari_iters as f64);
    std::hint::black_box(agari_sink);

    // 4. Single-core `KyokuState::legal_actions + apply_action` across 400 sequential Hanchan games.
    let single_core_games = 400u64;
    let mut single_core_decisions = 0usize;
    let t_step = Instant::now();
    for g_idx in 0..single_core_games {
        let mut game = GameState::new(rules, 0xABCD_0000 + g_idx);
        while !game.is_game_over {
            while game.kyoku.phase != DecisionPhase::Finished {
                for seat in 0..p_u8 {
                    let m = game.kyoku.legal_actions(seat);
                    if !m.is_empty() {
                        single_core_decisions += 1;
                        let chosen = if m.is_forced() {
                            m.first_action().unwrap()
                        } else {
                            let pick = (next_u64(&mut xorshift) as usize) % (m.count() as usize);
                            m.iter().nth(pick).unwrap()
                        };
                        game.kyoku.apply_action(seat, chosen);
                        break;
                    }
                }
            }
            game.advance_after_kyoku();
        }
    }
    let step_ns = t_step.elapsed().as_secs_f64() * 1e9 / (single_core_decisions.max(1) as f64);

    // 5. `encode_public_obs_into` (`[96, 34] + [64]`)
    let pub_iters = 200_000usize;
    let mut pub_sp = [0.0f32; PUBLIC_SPATIAL_FLOATS];
    let mut pub_gl = [0.0f32; PUBLIC_GLOBAL_DIM];
    let mut obs_sink = 0.0f32;
    let t_pub = Instant::now();
    for i in 0..pub_iters {
        let snap = &snapshots[i % snapshots.len()];
        encode_public_obs_into(
            std::hint::black_box(&snap.0),
            std::hint::black_box(snap.1),
            &mut pub_sp,
            &mut pub_gl,
        );
        obs_sink += std::hint::black_box(pub_sp[0] + pub_gl[0]);
    }
    let pub_us = t_pub.elapsed().as_secs_f64() * 1e6 / (pub_iters as f64);

    // 6. `encode_oracle_obs_into` (`[24, 34] + [24]`)
    let ora_iters = 400_000usize;
    let mut ora_sp = [0.0f32; ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = [0.0f32; ORACLE_GLOBAL_DIM];
    let t_ora = Instant::now();
    for i in 0..ora_iters {
        let snap = &snapshots[i % snapshots.len()];
        let view = OracleHandsView::from_kyoku(
            std::hint::black_box(&snap.0),
            std::hint::black_box(snap.1),
        );
        encode_oracle_obs_into(view, &mut ora_sp, &mut ora_gl);
        obs_sink += std::hint::black_box(ora_sp[0] + ora_gl[0]);
    }
    let ora_us = t_ora.elapsed().as_secs_f64() * 1e6 / (ora_iters as f64);
    std::hint::black_box(obs_sink);

    println!("=== Single-Core Primitive Microbenchmarks ===");
    println!("init_tables (OnceLock)      : {tbl_ms:.2} ms (one-time startup)");
    println!("compute_shanten             : {shanten_ns:.1} ns/call");
    println!("compute_shanten_and_ukeire  : {ukeire_ns:.1} ns/call");
    println!("score_agari (Takane-dori)   : {agari_ns:.1} ns/call");
    println!(
        "legal_actions + apply_action: {step_ns:.1} ns/decision ({single_core_decisions} decisions)"
    );
    println!("encode_public_obs_into      : {pub_us:.3} us/call");
    println!("encode_oracle_obs_into      : {ora_us:.3} us/call");
    println!("=== System Throughput Benchmarks ===");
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
mod tests {
    use super::*;
    use crate::bot::{LiveMjaiSession, handle_mjai_json_line, serve_mjai_stream};
    use crate::review::{
        BlunderSeverity, DetectedLogFormat, ReviewFormat, convert_log_to_mjai_events,
        decode_tenhou_16bit_meld, evaluate_game_review, read_log_file_text, render_review_report,
    };
    use crate::riichi_dev::{
        MatchLogRecord, RiichiDevConfig, build_riichi_dev_response_json, compute_hero_final_rank,
        decode_jwt_identity, decode_observation_events, run_riichi_dev_daemon,
    };
    use base64::Engine as _;
    use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
    use clap::CommandFactory;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use janri_core::{DecisionPhase, MjaiEvent, RankWeights};
    use serde_json::{Value, json};
    use std::io::{BufReader, BufWriter, Write};
    use std::net::TcpListener;
    use std::thread;
    use tungstenite::Message;
    use tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};

    fn unique_cli_test_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("janri_cli_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_tiny_test_weights(seed: u64) -> JanriWeights {
        JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed)
    }

    fn make_tiny_v2_ftt_weights(seed: u64) -> JanriWeights {
        JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed)
    }

    #[test]
    fn test_clap_cli_debug_assert_and_all_subcommands() {
        // 1. Structural clap verification across all 14 subcommands & aliases.
        Cli::command().debug_assert();

        // 2. Ruleset name parser coverage.
        assert_eq!(
            parse_ruleset_name("tenhou-hanchan").unwrap(),
            RulesetConfig::tenhou_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("tenhou").unwrap(),
            RulesetConfig::tenhou_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("tenhou-tonpu").unwrap(),
            RulesetConfig::tenhou_tonpu()
        );
        assert_eq!(
            parse_ruleset_name("mahjong-soul").unwrap(),
            RulesetConfig::mahjong_soul_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("mahjong-soul").unwrap().rank_weights,
            RankWeights::MAHJONG_SOUL
        );
        assert_eq!(
            parse_ruleset_name("mahjong-soul-tournament").unwrap(),
            RulesetConfig::mahjong_soul_tournament()
        );
        assert_eq!(
            parse_ruleset_name("majsoul").unwrap(),
            RulesetConfig::mahjong_soul_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("riichi-dev-openskill").unwrap(),
            RulesetConfig::riichi_dev_openskill()
        );
        assert_eq!(
            parse_ruleset_name("riichi-dev").unwrap(),
            RulesetConfig::riichi_dev_openskill()
        );
        assert_eq!(
            parse_ruleset_name("openskill").unwrap(),
            RulesetConfig::riichi_dev_openskill()
        );
        assert_eq!(
            parse_ruleset_name("m-league").unwrap(),
            RulesetConfig::m_league()
        );
        assert_eq!(
            parse_ruleset_name("mleague").unwrap(),
            RulesetConfig::m_league()
        );
        assert!(parse_ruleset_name("unknown-rule").is_err());

        // 3. Parse every documented subcommand invocation from README.md & reproduction-guide.md!
        let cases: &[&[&str]] = &[
            &[
                "janri",
                "bot",
                "--weights",
                "models/janri_v2_soup.safetensors",
                "--ruleset",
                "m-league",
                "--search-worlds",
                "48",
                "--tcp",
                "127.0.0.1:11600",
            ],
            &[
                "janri",
                "bot",
                "--weights",
                "models/janri_v2_soup.safetensors",
                "--tcp-listen",
                "127.0.0.1:11601",
            ],
            &[
                "janri",
                "riichi-dev",
                "--weights",
                "models/janri_v2_soup.safetensors",
                "--token",
                "jwt_sample",
                "--ruleset",
                "riichi-dev-openskill",
                "--validate-first",
                "--auto-reconnect",
                "--search-worlds",
                "32",
                "--search-budget-ms",
                "300",
            ],
            &[
                "janri",
                "review",
                "--weights",
                "models/janri_v2_soup.safetensors",
                "--input",
                "sample_game.mjson.gz",
                "--seat",
                "0",
                "--format",
                "html",
                "--output",
                "review_report.html",
            ],
            &[
                "janri",
                "verify-logs",
                "--dir",
                "/data/tenhou/phoenix_00a9",
                "--ruleset",
                "tenhou-hanchan",
                "--limit",
                "100000",
                "--threads",
                "4",
            ],
            &[
                "janri",
                "eval-duplicate",
                "--challenger",
                "models/janri_v2_soup.safetensors",
                "--anchor",
                "models/janri_v1_offline.safetensors",
                "--ruleset",
                "tenhou-hanchan",
                "--duplicate-seeds",
                "2500",
                "--base-seed",
                "20261211",
                "--mode",
                "1v3",
                "--num-envs",
                "256",
                "--output",
                "eval.json",
            ],
            &[
                "janri",
                "train-pack-jshards",
                "--mjson-dir",
                "/data/tenhou/phoenix_00a9",
                "--out-dir",
                "/data/tenhou/jshards",
                "--val-split-ratio",
                "0.05",
                "--chronological",
            ],
            &[
                "janri",
                "shard",
                "--mjson-dir",
                "/data/tenhou/phoenix_00a9",
                "--out-dir",
                "/data/tenhou/jshards",
            ],
            &[
                "janri",
                "train-v1-sl",
                "--jshard-dir",
                "/data/tenhou/jshards",
                "--batch-size",
                "1024",
                "--peak-lr",
                "6e-4",
                "--min-lr",
                "6e-5",
                "--weight-decay",
                "0.05",
                "--ema-decay",
                "0.9998",
                "--wait-pos-weight",
                "6.0",
                "--suit-augment",
                "--bf16",
                "--output",
                "checkpoints/v1/v1_sl.safetensors",
            ],
            &[
                "janri",
                "train-v1-mpo",
                "--jshard-dir",
                "/data/tenhou/jshards",
                "--init-weights",
                "checkpoints/v1/v1_sl.safetensors",
                "--beta-mpo",
                "4.0",
                "--lambda-shrink",
                "4e-4",
                "--output",
                "models/janri_v1_offline.safetensors",
            ],
            &[
                "janri",
                "train-v1-ppo",
                "--init-weights",
                "models/janri_v1_offline.safetensors",
                "--num-envs",
                "256",
                "--batch-size",
                "1024",
                "--lr-top-backbone",
                "1.5e-5",
                "--lr-policy",
                "1.5e-5",
                "--lr-critic",
                "1.2e-4",
                "--llrd-decay",
                "0.88",
                "--gae-lambda",
                "0.95",
                "--clip-eps",
                "0.18",
                "--beta-kl",
                "0.015",
                "--ema-decay",
                "0.999",
                "--bf16",
                "--output",
                "models/janri_v1_ppo.safetensors",
            ],
            &[
                "janri",
                "train-v2-sl",
                "--shard-dir",
                "/root/tenhou_v2_shards/train",
                "--val-shard-dir",
                "/root/tenhou_v2_shards/val",
                "--cuda",
                "--cuda-devices",
                "0,1",
                "--bf16",
                "--microbatch-kyokus",
                "16",
                "--grad-accum-per-gpu",
                "3",
                "--max-steps",
                "36000",
                "--warmup-steps",
                "1000",
                "--output",
                "/root/janri_v2_sl_ckpt/janri_v2_sl.safetensors",
            ],
            &[
                "janri",
                "train-v2-vrpo",
                "--init-weights",
                "/root/janri_v2_sl_ckpt/janri_v2_sl.safetensors",
                "--warmup-critic-epochs",
                "12",
                "--t-stable",
                "500",
                "--epochs",
                "1000",
                "--rulesets",
                "tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet",
                "--ruleset-probs",
                "0.30,0.25,0.25,0.10,0.10",
                "--games-per-epoch",
                "224",
                "--macro-steps",
                "16",
                "--microbatch-kyokus",
                "14",
                "--actor-lr",
                "1.5e-4",
                "--critic-lr",
                "2.5e-4",
                "--muon-wd",
                "0.01",
                "--lambda-kyoku",
                "0.25",
                "--gae-lambda",
                "0.95",
                "--clip-eps",
                "0.10",
                "--reverse-kl-kappa",
                "0.02",
                "--sim-claim-rho-max",
                "4.0",
                "--critic-passes",
                "2",
                "--critic-replay-games",
                "8192",
                "--alpha-min",
                "0.0024",
                "--alpha-max",
                "0.0038",
                "--pfsp-ratio",
                "0.0",
                "--ema-decay",
                "0.990",
                "--tail-ema-decay",
                "0.997",
                "--worker-listen",
                "127.0.0.1:10100",
                "--worker-sync-every",
                "1",
                "--bf16",
                "--save-dir",
                "checkpoints/v2_vrpo",
                "--output",
                "models/janri_v2_ftt.safetensors",
            ],
            &[
                "janri",
                "soup",
                "--candidates-dir",
                "checkpoints/v2_rnad",
                "--pattern",
                "tail_*.safetensors",
                "--eval-rulesets",
                "tenhou-hanchan,riichi-dev-openskill,m-league",
                "--duplicate-seeds",
                "500",
                "--strip-oracle-critic",
                "--worker-listen",
                "127.0.0.1:7879",
                "--output",
                "models/janri_v2_soup.safetensors",
            ],
            &[
                "janri",
                "train-v1-sl",
                "--jshard-dir",
                "/data/tenhou/jshards",
                "--cuda",
                "--cuda-devices",
                "0,1",
                "--bf16",
                "--output",
                "checkpoints/v1/v1_sl.safetensors",
            ],
            &[
                "janri",
                "worker",
                "--connect",
                "wss://worker-coord.example.com/ws",
                "--worker-token",
                "tok_123",
                "--cuda",
                "--cuda-device",
                "1",
                "--bf16",
                "--num-envs",
                "256",
                "--cache-dir",
                ".janri_worker_cache",
            ],
            &[
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--tiny-smoke",
                "--seed",
                "42",
                "--bf16",
                "--output",
                "tmp.safetensors",
            ],
            &["janri", "bench", "--games", "10", "--threads", "2"],
        ];

        for argv in cases {
            Cli::try_parse_from(*argv)
                .unwrap_or_else(|e| panic!("failed parsing CLI case {argv:?}: {e}"));
        }
    }

    #[test]
    fn test_live_mjai_session_partial_info_two_step_reach_and_multi_kan_select() {
        // Part A: Partial-information `"?"` live stream + two-step `Reach -> ReachDiscard`!
        let mut w_reach = make_tiny_test_weights(101);
        if let Some(sp) = w_reach.get_mut("policy.special_fc2.bias") {
            sp.data[0] = 25.0; // Strongly prefer `37: Action::REACH` when legal!
        }
        let eng_reach = InferenceEngine::new_pure_cpu(w_reach);

        let mut session = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );

        // `start_game` dynamically sets `hero_seat = 1`!
        session
            .ingest_event(&MjaiEvent::StartGame {
                names: vec!["Opp0".into(), "Hero1".into(), "Opp2".into(), "Opp3".into()],
                id: Some(1),
                kyoku_first: None,
                aka_flag: Some(true),
            })
            .unwrap();
        assert_eq!(session.hero_seat, 1);
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // `start_kyoku`: Opponents 0, 2, 3 have all `"?"` hidden hands; Hero (seat 1) holds a tenpai
        // hand `123m 456p 789s 23p 11z` (waiting on `1p/4p` once any extra drawn tile is cut).
        let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
        let hero_reach_hand = [
            "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "2p", "3p", "E", "E",
        ]
        .map(str::to_string);
        session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "9m".into(),
                scores: Some([25_000, 25_000, 25_000, 25_000]),
                tehais: [
                    unknown_hand.clone(),
                    hero_reach_hand,
                    unknown_hand.clone(),
                    unknown_hand.clone(),
                ],
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Opponent 0 draws `"?"` and discards `"N"` (Hero cannot claim `"N"` -> must emit `None`, NOT premature discard!).
        session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 0,
                pai: "?".into(),
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );
        session
            .ingest_event(&MjaiEvent::Dahai {
                actor: 0,
                pai: "N".into(),
                tsumogiri: true,
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Hero (seat 1) draws `"9p"` (non-winning tile; discarding `"9p"` preserves `1p/4p` tenpai!).
        session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 1,
                pai: "9p".into(),
            })
            .unwrap();
        let step1_ev = session.decide_response(&eng_reach).unwrap();
        assert_eq!(
            step1_ev,
            MjaiEvent::Reach { actor: 1 },
            "Step 1 of Riichi must emit {{\"type\":\"reach\",\"actor\":1}}"
        );

        // Server echoes `{"type":"reach","actor":1}` back to request the Reach declaration discard!
        session
            .ingest_event(&MjaiEvent::Reach { actor: 1 })
            .unwrap();
        assert_eq!(
            session.kyoku.as_ref().unwrap().phase,
            DecisionPhase::ReachDiscard { actor: 1 }
        );
        let step2_ev = session.decide_response(&eng_reach).unwrap();
        match step2_ev {
            MjaiEvent::Dahai {
                actor: 1,
                ref pai,
                tsumogiri,
            } => {
                assert_eq!(
                    pai, "9p",
                    "only discarding 9p preserves 1p/4p tenpai on 123m 456p 789s 23p EE + 9p!"
                );
                assert!(tsumogiri);
            }
            other => panic!("expected ReachDiscard Dahai from seat 1, got {other:?}"),
        }

        // Server echoes `Dahai` + `ReachAccepted`, and Opponent 2 `"?"` Chis from Opponent 1!
        session.ingest_event(&step2_ev).unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );
        session
            .ingest_event(&MjaiEvent::ReachAccepted {
                actor: 1,
                deltas: Some([0, -1000, 0, 0]),
                scores: Some([25_000, 24_000, 25_000, 25_000]),
            })
            .unwrap();
        assert_eq!(session.tracked_scores, [25_000, 24_000, 25_000, 25_000]);
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        session
            .ingest_event(&MjaiEvent::Chi {
                actor: 2,
                target: 1,
                pai: "9p".into(),
                consumed: ["7p".into(), "8p".into()],
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Part B: Two-Step `Kan -> KanSelect` internal micro-state resolution (`>= 2` Ankan quads)!
        let mut w_kan = make_tiny_test_weights(202);
        if let Some(sp) = w_kan.get_mut("policy.special_fc2.bias") {
            sp.data[5] = 30.0; // `37 + 5 = 42` (`Action::KAN`) strongly preferred!
        }
        let eng_kan = InferenceEngine::new_pure_cpu(w_kan);

        let mut kan_session = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        let hero_multi_kan_hand = [
            "2m", "2m", "2m", "2m", "7p", "7p", "7p", "7p", "4s", "5s", "6s", "E", "E",
        ]
        .map(str::to_string);
        kan_session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "1s".into(),
                scores: Some([25_000; 4]),
                tehais: [
                    hero_multi_kan_hand,
                    unknown_hand.clone(),
                    unknown_hand.clone(),
                    unknown_hand,
                ],
            })
            .unwrap();
        kan_session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 0,
                pai: "3s".into(),
            })
            .unwrap();
        assert_eq!(
            kan_session
                .kyoku
                .as_ref()
                .unwrap()
                .kan_candidates_mask(0)
                .count_ones(),
            2
        );

        // A single `decide_response` call MUST chain `SelfTurn (Action::KAN)` -> `KanSelect`
        // and emit a single `MjaiEvent::Ankan`!
        let kan_resp = kan_session.decide_response(&eng_kan).unwrap();
        match &kan_resp {
            MjaiEvent::Ankan { actor: 0, consumed } => {
                assert!(
                    consumed == &["2m", "2m", "2m", "2m"] || consumed == &["7p", "7p", "7p", "7p"],
                    "unexpected Ankan consumed quad: {consumed:?}"
                );
            }
            other => panic!("expected single resolved MjaiEvent::Ankan, got {other:?}"),
        }

        // Echoed `Ankan` + `Dora` MUST yield `MjaiEvent::None` until Rinshan `Tsumo` arrives!
        kan_session.ingest_event(&kan_resp).unwrap();
        assert_eq!(
            kan_session.decide_response(&eng_kan).unwrap(),
            MjaiEvent::None
        );
        kan_session
            .ingest_event(&MjaiEvent::Dora {
                dora_marker: "2s".into(),
            })
            .unwrap();
        assert_eq!(
            kan_session.decide_response(&eng_kan).unwrap(),
            MjaiEvent::None
        );

        // Also test `mjsonp` `hello -> join` + `serve_mjai_stream` over a local TCP socket!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_thread = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);
            writeln!(
                writer,
                r#"{{"type":"hello","protocol":"mjsonp","protocol_version":3}}"#
            )
            .unwrap();
            writer.flush().unwrap();
            let mut line = String::new();
            std::io::BufRead::read_line(&mut reader, &mut line).unwrap();
            let v: Value = serde_json::from_str(line.trim()).unwrap();
            assert_eq!(v["type"], "join");
            assert_eq!(v["name"], "JanriUnit");
        });

        let client_stream = std::net::TcpStream::connect(addr).unwrap();
        let reader = BufReader::new(client_stream.try_clone().unwrap());
        let writer = BufWriter::new(client_stream);
        let mut tcp_sess = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        let lines = serve_mjai_stream(
            reader,
            writer,
            &mut tcp_sess,
            &eng_reach,
            "JanriUnit",
            "default",
        )
        .unwrap();
        assert_eq!(lines, 1);
        server_thread.join().unwrap();

        let hello_plain = handle_mjai_json_line(
            &mut tcp_sess,
            &eng_reach,
            r#"{"type":"hello"}"#,
            "Janri",
            "default",
        )
        .unwrap()
        .unwrap();
        assert_eq!(hello_plain, r#"{"type":"none"}"#);
    }

    #[test]
    fn test_riichi_dev_jwt_observation_alignment_and_zero_forfeit() {
        // 1. JWT Base64Url identity decoding
        let header_b64 = URL_SAFE_NO_PAD.encode(r#"{"alg":"HS256","typ":"JWT"}"#);
        let payload1_b64 =
            URL_SAFE_NO_PAD.encode(r#"{"bot_id":"janri-alpha-01","bot_name":"JanriV2"}"#);
        let jwt1 = format!("{header_b64}.{payload1_b64}.sig_bytes");
        let id1 = decode_jwt_identity(&jwt1);
        assert_eq!(id1.bot_id, "janri-alpha-01");
        assert_eq!(id1.name, "JanriV2");

        let payload2_b64 = URL_SAFE_NO_PAD.encode(r#"{"sub":"uuid_9988","name":"MyJanri"}"#);
        let id2 = decode_jwt_identity(&format!("Bearer {header_b64}.{payload2_b64}.sig"));
        assert_eq!(id2.bot_id, "uuid_9988");
        assert_eq!(id2.name, "MyJanri");

        let fallback_id = decode_jwt_identity("opaque_api_token_without_dots");
        assert!(fallback_id.bot_id.starts_with("bot_"));
        assert_eq!(fallback_id.name, "janri");

        // 2. Base64 `observation` decoding (`{"player_id": 1, "events": [...]}` with mixed string & object items)
        let obs_payload = json!({
            "player_id": 1,
            "events": [
                r#"{"type":"start_game","id":1,"names":["A","B","C","D"]}"#,
                {
                    "type": "tsumo",
                    "actor": 1,
                    "pai": "5mr"
                }
            ]
        });
        let obs_b64 = STANDARD.encode(serde_json::to_string(&obs_payload).unwrap());
        let (pid, evs) = decode_observation_events(&obs_b64).unwrap();
        assert_eq!(pid, Some(1));
        assert_eq!(evs.len(), 2);
        assert!(matches!(evs[0], MjaiEvent::StartGame { id: Some(1), .. }));
        assert!(matches!(evs[1], MjaiEvent::Tsumo { actor: 1, .. }));

        // 3. Single-layer `"request_id"` injection & `possible_actions` zero-forfeit alignment
        let eng = InferenceEngine::new_pure_cpu(make_tiny_test_weights(303));
        let mut session = LiveMjaiSession::new(
            1,
            RulesetConfig::riichi_dev_openskill(),
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );
        let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
        let hero_hand = [
            "1m", "2m", "3m", "5p", "5pr", "6p", "7p", "2s", "3s", "4s", "E", "E", "S",
        ]
        .map(str::to_string);
        session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "1s".into(),
                scores: Some([25_000; 4]),
                tehais: [
                    unknown_hand.clone(),
                    hero_hand,
                    unknown_hand.clone(),
                    unknown_hand,
                ],
            })
            .unwrap();

        // 3a. `tsumogiri` boolean auto-alignment on `"dahai"` + single-layer top-level `"request_id"` check!
        let cand_dahai = MjaiEvent::Dahai {
            actor: 1,
            pai: "S".into(),
            tsumogiri: false, // Local candidate says false, server's `possible_actions` requires true!
        };
        let allowed_dahai = vec![json!({
            "type": "dahai",
            "actor": 1,
            "pai": "S",
            "tsumogiri": true
        })];
        let aligned_dahai = build_riichi_dev_response_json(
            &cand_dahai,
            "req_tsumo_align_01",
            Some(&allowed_dahai),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(aligned_dahai["type"], "dahai");
        assert_eq!(aligned_dahai["pai"], "S");
        assert_eq!(aligned_dahai["tsumogiri"], true);
        assert_eq!(aligned_dahai["request_id"], "req_tsumo_align_01");
        assert!(aligned_dahai.get("action").is_none());
        assert!(aligned_dahai.get("data").is_none());

        // 3b. `consumed` aka & ordering alignment on `"pon"`!
        let cand_pon = MjaiEvent::Pon {
            actor: 1,
            target: 0,
            pai: "5p".into(),
            consumed: ["5pr".into(), "5p".into()],
        };
        let allowed_pon = vec![
            json!({"type": "none"}),
            json!({
                "type": "pon",
                "actor": 1,
                "target": 0,
                "pai": "5p",
                "consumed": ["5p", "5pr"]
            }),
        ];
        let aligned_pon = build_riichi_dev_response_json(
            &cand_pon,
            "req_pon_aka_02",
            Some(&allowed_pon),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(aligned_pon["type"], "pon");
        assert_eq!(aligned_pon["consumed"], json!(["5p", "5pr"]));
        assert_eq!(aligned_pon["request_id"], "req_pon_aka_02");

        // 3c. Zero-forfeit neural fallback when primary candidate (`Cut 1m`) is absent from `possible_actions`!
        let cand_missing = MjaiEvent::Dahai {
            actor: 1,
            pai: "1m".into(),
            tsumogiri: false,
        };
        let allowed_subset = vec![
            json!({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": false}),
            json!({"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": true}),
        ];
        let fallback_resp = build_riichi_dev_response_json(
            &cand_missing,
            "req_fallback_03",
            Some(&allowed_subset),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(fallback_resp["request_id"], "req_fallback_03");
        assert_eq!(fallback_resp["type"], "dahai");
        assert!(
            fallback_resp["pai"] == "E" || fallback_resp["pai"] == "S",
            "fallback MUST select strictly from possible_actions: {fallback_resp}"
        );

        // 4. Tie-breaking rank helper check (`0 < 1 < 2 < 3`)
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 0),
            1
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 1),
            2
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 2),
            3
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 3),
            4
        );
    }

    #[test]
    fn test_riichi_dev_mock_websocket_validate_to_ranked_end_to_end() {
        let tmp = unique_cli_test_dir("riichi_dev_ws");
        let state_dir = tmp.join("state");
        let matches_log = tmp.join("matches.jsonl");

        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"HS256","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(r#"{"bot_id":"bot_e2e_77","name":"JanriDaemon"}"#);
        let jwt = format!("{header}.{payload}.signature");
        let expected_auth = format!("Bearer {jwt}");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server_handle = thread::spawn(move || {
            let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
            let hero_hand = [
                "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "1s", "2s", "E", "S",
            ];

            // --- Connection 1: `/ws/validate` ---
            let (stream1, _) = listener.accept().unwrap();
            let mut path1 = String::new();
            let mut auth1 = String::new();
            let mut ws1 = tungstenite::accept_hdr(stream1, |req: &HsRequest, resp: HsResponse| {
                path1 = req.uri().path().to_string();
                auth1 = req
                    .headers()
                    .get("Authorization")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                Ok(resp)
            })
            .unwrap();
            assert_eq!(path1, "/ws/validate");
            assert_eq!(auth1, expected_auth);

            ws1.send(Message::Text(
                json!({
                    "type": "start_game",
                    "id": 2,
                    "names": ["Bot0", "Bot1", "JanriDaemon", "Bot3"]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let val_obs = json!({
                "player_id": 2,
                "events": [
                    json!({
                        "type": "start_kyoku",
                        "bakaze": "E",
                        "kyoku": 1,
                        "honba": 0,
                        "kyotaku": 0,
                        "oya": 2,
                        "dora_marker": "1m",
                        "scores": [25000, 25000, 25000, 25000],
                        "tehais": [unknown_hand, unknown_hand, hero_hand, unknown_hand]
                    }).to_string(),
                    {
                        "type": "tsumo",
                        "actor": 2,
                        "pai": "W"
                    }
                ]
            });
            let val_possible = vec![
                json!({"type": "dahai", "actor": 2, "pai": "E", "tsumogiri": false}),
                json!({"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": true}),
            ];
            ws1.send(Message::Text(
                json!({
                    "type": "request_action",
                    "request_id": "val_req_001",
                    "observation": STANDARD.encode(val_obs.to_string()),
                    "possible_actions": val_possible,
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let msg1 = ws1.read().unwrap();
            let Message::Text(txt1) = msg1 else {
                panic!("expected Text response in ws/validate, got {msg1:?}");
            };
            let parsed1: Value = serde_json::from_str(txt1.as_ref()).unwrap();
            assert_eq!(parsed1["request_id"], "val_req_001");
            assert_eq!(parsed1["type"], "dahai");
            assert_eq!(parsed1["actor"], 2);
            assert!(parsed1["pai"] == "E" || parsed1["pai"] == "W");

            ws1.send(Message::Text(
                json!({"type": "action_ack", "request_id": "val_req_001", "status": "accepted"})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            ws1.send(Message::Text(
                json!({"type": "validation_result", "passed": true})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            let _ = ws1.read();

            // --- Connection 2: `/ws/ranked` ---
            let (stream2, _) = listener.accept().unwrap();
            let mut path2 = String::new();
            let mut auth2 = String::new();
            let mut ws2 = tungstenite::accept_hdr(stream2, |req: &HsRequest, resp: HsResponse| {
                path2 = req.uri().path().to_string();
                auth2 = req
                    .headers()
                    .get("Authorization")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                Ok(resp)
            })
            .unwrap();
            assert_eq!(path2, "/ws/ranked");
            assert_eq!(auth2, expected_auth);

            ws2.send(Message::Text(
                json!({
                    "type": "start_game",
                    "id": 1,
                    "names": ["Alpha", "JanriDaemon", "Gamma", "Delta"]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let rank_obs = json!({
                "player_id": 1,
                "events": [
                    {
                        "type": "start_kyoku",
                        "bakaze": "E",
                        "kyoku": 2,
                        "honba": 0,
                        "kyotaku": 0,
                        "oya": 1,
                        "dora_marker": "5mr",
                        "scores": [25000, 25000, 25000, 25000],
                        "tehais": [unknown_hand, hero_hand, unknown_hand, unknown_hand]
                    },
                    {
                        "type": "tsumo",
                        "actor": 1,
                        "pai": "C"
                    }
                ]
            });
            ws2.send(Message::Text(
                json!({
                    "type": "request_action",
                    "request_id": "rank_req_101",
                    "observation": STANDARD.encode(rank_obs.to_string()),
                    "possible_actions": [
                        {"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": true},
                        {"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": false}
                    ]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let msg2 = ws2.read().unwrap();
            let Message::Text(txt2) = msg2 else {
                panic!("expected Text response in ws/ranked, got {msg2:?}");
            };
            let parsed2: Value = serde_json::from_str(txt2.as_ref()).unwrap();
            assert_eq!(parsed2["request_id"], "rank_req_101");
            assert_eq!(parsed2["type"], "dahai");
            assert_eq!(parsed2["actor"], 1);

            ws2.send(Message::Text(
                json!({"type": "action_ack", "request_id": "rank_req_101", "status": "accepted"})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            // Tied top score `[31400, 31400, 19600, 17600]`: Seat 0 gets Rank 1, Seat 1 (Hero) MUST get Rank 2!
            ws2.send(Message::Text(
                json!({
                    "type": "end_game",
                    "scores": [31400, 31400, 19600, 17600],
                    "deltas": [15.2, 5.1, -6.3, -14.0]
                })
                .to_string()
                .into(),
            ))
            .unwrap();
            let _ = ws2.read();
        });

        let eng = Arc::new(InferenceEngine::new_pure_cpu(make_tiny_test_weights(404)));
        let cfg = RiichiDevConfig {
            token: jwt,
            rules: RulesetConfig::riichi_dev_openskill(),
            explicit_ruleset_override: false,
            endpoint_override: Some(format!("ws://127.0.0.1:{port}")),
            validate_first: true,
            validate_only: false,
            auto_reconnect: true,
            state_dir: state_dir.clone(),
            matches_log: matches_log.clone(),
            gating: InferenceGatingConfig::default(),
            search_cfg: None,
            max_ranked_matches: Some(1),
            ping_interval: Duration::from_secs(20),
            pong_timeout: Duration::from_secs(30),
            socket_read_timeout: Duration::from_secs(2),
        };

        run_riichi_dev_daemon(eng, cfg).unwrap();
        server_handle.join().unwrap();

        // Verify `<state_dir>/bot_e2e_77.validated` marker exists!
        let marker_file = state_dir.join("bot_e2e_77.validated");
        assert!(marker_file.is_file(), "validation marker was not written");

        // Verify `matches.jsonl` record!
        let log_content = fs::read_to_string(&matches_log).unwrap();
        let lines: Vec<&str> = log_content.lines().collect();
        assert_eq!(lines.len(), 1);
        let rec: MatchLogRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(rec.bot_id, "bot_e2e_77");
        assert_eq!(rec.hero_seat, 1);
        assert_eq!(rec.rank, 2);
        assert_eq!(rec.scores, [31_400, 31_400, 19_600, 17_600]);
        assert_eq!(rec.deltas, Some(vec![15.2, 5.1, -6.3, -14.0]));
        assert_eq!(rec.names, vec!["Alpha", "JanriDaemon", "Gamma", "Delta"]);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_review_tenhou_xml_16bit_melds_and_text_json_html_reports() {
        // 1. Unit-test Tenhou 16-bit `<N m="..."/>` bitfield decoder across Chi, Pon, Kakan, Ankan, Daiminkan!
        // 1a) Chi by Seat 0 from Seat 3 (`from_rel = 3`): calling `5mr` (`id=16`, pos `r=1`) with `4m` (`id=13`, c0=1) and `6m` (`id=22`, c2=2):
        //     `suit=0, base_rank0=3 -> t_seq=3 -> t = 3*3 + 1 = 10`.
        let m_chi: u16 = 3 | (1 << 2) | (1 << 3) | (2 << 7) | (10 << 10);
        let (ev_chi, _) = decode_tenhou_16bit_meld(0, m_chi, true).unwrap();
        assert_eq!(
            ev_chi,
            MjaiEvent::Chi {
                actor: 0,
                target: 3,
                pai: "5mr".into(),
                consumed: ["4m".into(), "6m".into()],
            }
        );

        // 1b) Pon by Seat 2 from Seat 0 (`from_rel = 2`): calling `5p` (`tile34=13`, `unused_copy=3`, active `[52(5pr), 53(5p), 54(5p)]`, `r=1` -> `called=53("5p")`, consumed `["5pr", "5p"]`):
        let t_pon: u16 = 13 * 3 + 1;
        let m_pon: u16 = 2 | (1 << 3) | (3 << 5) | (t_pon << 9);
        let (ev_pon, _) = decode_tenhou_16bit_meld(2, m_pon, true).unwrap();
        assert_eq!(
            ev_pon,
            MjaiEvent::Pon {
                actor: 2,
                target: 0,
                pai: "5p".into(),
                consumed: ["5pr".into(), "5p".into()],
            }
        );

        // 1c) Kakan upgrading that Pon with the 4th copy (`added_copy = 3` -> `55 = "5p"`):
        let m_kakan: u16 = 2 | (1 << 4) | (3 << 5) | (t_pon << 9);
        let (ev_kakan, _) = decode_tenhou_16bit_meld(2, m_kakan, true).unwrap();
        assert_eq!(
            ev_kakan,
            MjaiEvent::Kakan {
                actor: 2,
                pai: "5p".into(),
                consumed: ["5pr".into(), "5p".into(), "5p".into()],
            }
        );

        // 1d) Ankan by Seat 1 on `5s` (`tile34 = 22`, `id136 = 88`):
        let m_ankan: u16 = 88 << 8;
        let (ev_ankan, _) = decode_tenhou_16bit_meld(1, m_ankan, true).unwrap();
        assert_eq!(
            ev_ankan,
            MjaiEvent::Ankan {
                actor: 1,
                consumed: ["5sr".into(), "5s".into(), "5s".into(), "5s".into()],
            }
        );

        // 1e) Daiminkan by Seat 3 from Seat 1 (`from_rel = 2`) on `E` (`tile34 = 27`, `called_id = 109`):
        let m_minkan: u16 = 2 | (109 << 8);
        let (ev_minkan, _) = decode_tenhou_16bit_meld(3, m_minkan, true).unwrap();
        assert_eq!(
            ev_minkan,
            MjaiEvent::Daiminkan {
                actor: 3,
                target: 1,
                pai: "E".into(),
                consumed: ["E".into(), "E".into(), "E".into()],
            }
        );

        // 2. Full Tenhou `<mjloggm>` XML game with `<INIT>`, `<T../>`, `<D../>`, `<N m="..."/>`,
        //    `<REACH step="1|2"/>`, `<DORA/>`, and `<AGARI/>` -> gzipped `.xml.gz` -> `evaluate_game_review`!
        //
        // Seat 0 haipai: `1m(0),2m(4),3m(8), 4p(48),5pr(52),6p(56), 7s(96),8s(100),9s(104), 2p(40),3p(44), E(108),E(109)`
        // Seat 1 haipai: `1m(1),9m(32), 1p(36),9p(68), 1s(72),9s(105), E(110),S(112),W(116),N(120),P(124),F(128),C(132)`
        // Seat 2 haipai: `5p(53),5p(54), 2m(5),3m(9),4m(12), 2s(76),3s(80),4s(84), 6s(92),7s(97),8s(101), S(113),S(114)`
        // Seat 3 haipai: `4m(13),6m(22), 2p(41),3p(45),4p(49), 2s(77),3s(81),4s(85), 6p(57),7p(60),8p(64), W(117),W(118)`
        //
        // Turn sequence:
        // - Seat 0 draws `5p(55)` (`<T55/>`), discards `5p(55)` (`<D55/>`, tsumogiri=true)
        // - Seat 2 Pons `5p(55)` from Seat 0 (`from_rel=2`, `tile34=13`, `unused_copy=0 (52=5pr)`, active `[53,54,55]`, `r=2` -> `t = 13*3+2 = 41`, `m = 2 | 8 | (0<<5) | (41<<9) = 21002`)
        //   and discards `2m(5)` (`<F5/>`)
        // - Seat 3 draws `5mr(16)` (`<W16/>`), discards `5mr(16)` (`<G16/>`)
        // - Seat 0 draws `C(133)` (`<T133/>`), declares Reach (`<REACH who="0" step="1"/>`), discards `C(133)` (`<D133/>`), `<REACH who="0" step="2" ten="240,250,250,250"/>`
        // - Seat 1 draws `N(121)` (`<U121/>`), discards `1p(36)` (`<E36/>`) -> Seat 0 Rons `1p(36)` (`<AGARI .../>`)!
        let m_seat2_pon: u16 = 2 | (1 << 3) | (41 << 9);
        let sample_xml = format!(
            r#"<mjloggm ver="2.3">
<GO type="169" lobby="0"/>
<UN n0="HeroZero" n1="Player%20One" n2="PonMaster" n3="WestPlayer"/>
<INIT seed="0,0,0,3,4,0" ten="250,250,250,250" oya="0" hai0="0,4,8,48,52,56,96,100,104,40,44,108,109" hai1="1,32,36,68,72,105,110,112,116,120,124,128,132" hai2="53,54,5,9,12,76,80,84,92,97,101,113,114" hai3="13,22,41,45,49,77,81,85,57,60,64,117,118"/>
<T55/><D55/>
<N who="2" m="{m_seat2_pon}"/><F5/>
<W16/><G16/>
<T133/><REACH who="0" step="1"/><D133/><REACH who="0" step="2" ten="240,250,250,250"/>
<U121/><E36/>
<DORA hai="4"/>
<AGARI who="0" fromWho="1" machi="36" doraHai="0" doraHaiUra="8" sc="240,87,250,-77,250,0,250,0" owari="327,7.7,173,-27.7,250,0.0,250,0.0"/>
</mjloggm>"#
        );

        let tmp = unique_cli_test_dir("review_xml");
        let xml_gz_path = tmp.join("sample_tenhou.mjlog.gz");
        {
            let f = fs::File::create(&xml_gz_path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::fast());
            gz.write_all(sample_xml.as_bytes()).unwrap();
            gz.finish().unwrap();
        }

        let decompressed = read_log_file_text(&xml_gz_path).unwrap();
        let (detected_fmt, mjai_events) = convert_log_to_mjai_events(&decompressed).unwrap();
        assert_eq!(detected_fmt, DetectedLogFormat::TenhouXml);
        assert!(mjai_events.iter().any(|e| matches!(
            e,
            MjaiEvent::Pon {
                actor: 2,
                target: 0,
                ..
            }
        )));
        assert!(
            mjai_events
                .iter()
                .any(|e| matches!(e, MjaiEvent::Reach { actor: 0 }))
        );
        assert!(mjai_events.iter().any(|e| matches!(
            e,
            MjaiEvent::Hora {
                actor: 0,
                target: 1,
                ..
            }
        )));

        let eng = InferenceEngine::new_pure_cpu(make_tiny_test_weights(505));
        let report_seat0 = evaluate_game_review(
            detected_fmt,
            &mjai_events,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();

        assert_eq!(report_seat0.player_names[1], "Player One");
        assert_eq!(report_seat0.total_kyokus, 1);
        assert!(
            report_seat0.summary.total_decisions >= 3,
            "expected Seat 0 non-forced decisions (Turn 1, Chi claim on 5mr, Reach, Ron claim on 1p), got {}",
            report_seat0.summary.total_decisions
        );
        assert!((0.0..=100.0).contains(&report_seat0.summary.rating_score));
        for d in &report_seat0.decisions {
            assert!(d.ev_loss >= 0.0);
            assert_eq!(d.severity, BlunderSeverity::from_ev_loss(d.ev_loss));
            assert_eq!(d.opp_wait_probs.len(), 3);
            for row in &d.opp_wait_probs {
                assert_eq!(row.len(), 34);
                for &p in row {
                    assert!((0.0..=1.0).contains(&p));
                }
            }
        }

        // Verify all 3 report formats (`Text`, `Json`, `Html`)!
        let txt_out = render_review_report(&report_seat0, ReviewFormat::Text).unwrap();
        assert!(txt_out.contains("Janri Game Review Report"));
        assert!(txt_out.contains("tenhou-xml"));

        let json_out = render_review_report(&report_seat0, ReviewFormat::Json).unwrap();
        let roundtrip: review::ReviewReport = serde_json::from_str(&json_out).unwrap();
        assert_eq!(
            roundtrip.summary.total_decisions,
            report_seat0.summary.total_decisions
        );

        let html_out = render_review_report(&report_seat0, ReviewFormat::Html).unwrap();
        assert!(html_out.contains("<!DOCTYPE html>"));
        assert!(html_out.contains("Opponent Wait %"));
        assert!(html_out.contains("filterKyoku"));

        // Also test `tenhou.net/6` / Mahjong Soul simplified `{"title":..., "log": [...]}` JSON auto-detection!
        let majsoul_json = json!({
            "title": ["Mahjong Soul Jade Room", "2026-12-11"],
            "name": ["Soul0", "Soul1", "Soul2", "Soul3"],
            "rule": {"disp": "玉の間南喰赤", "aka": 1},
            "log": [[
                [0, 0, 0],
                [25000, 25000, 25000, 25000],
                [11],
                [],
                [11,12,13,24,52,26,37,38,39,22,23,41,41],
                [47],
                ["r60"],
                [12,19,21,29,31,39,41,42,43,44,45,46,47],
                [44],
                [21],
                [25,25,12,13,14,32,33,34,36,37,38,42,42],
                [],
                [],
                [14,16,22,23,24,32,33,34,26,27,28,43,43],
                [],
                [],
                ["和了", [8700, -7700, 0, 0], [0, 1, 0, "40符3飜"]]
            ]]
        });
        let (ms_fmt, ms_events) =
            convert_log_to_mjai_events(&serde_json::to_string(&majsoul_json).unwrap()).unwrap();
        assert_eq!(ms_fmt, DetectedLogFormat::MajsoulJson);
        let ms_rep = evaluate_game_review(
            ms_fmt,
            &ms_events,
            RulesetConfig::mahjong_soul_hanchan(),
            "mahjong-soul",
            None, // Omitted `--seat` reviews all 4 seats!
            &eng,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert!(ms_rep.summary.total_decisions >= 2);

        // 3. End-to-end `execute_cli` subcommands (`init-weights`, `bench`, `eval-duplicate`, `review --output`)!
        let weights_path = tmp.join("smoke_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                weights_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(weights_path.is_file());

        execute_cli(
            Cli::try_parse_from([
                "janri",
                "bench",
                "--games",
                "4",
                "--infer-steps",
                "8",
                "--weights",
                weights_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        let dup_json_path = tmp.join("dup_report.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "eval-duplicate",
                "--challenger",
                weights_path.to_str().unwrap(),
                "--anchor",
                weights_path.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                dup_json_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(dup_json_path.is_file());

        let html_report_path = tmp.join("review_out.html");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                weights_path.to_str().unwrap(),
                "--input",
                xml_gz_path.to_str().unwrap(),
                "--seat",
                "0",
                "--search-worlds",
                "4",
                "--format",
                "html",
                "--output",
                html_report_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(html_report_path.is_file());

        // Verify `train-v2-rnad` and `soup` CLI strip `v2.oracle_critic.*` by default unless `--keep-oracle-critic` is passed!
        let parsed_soup_default = Cli::try_parse_from([
            "janri",
            "soup",
            "--candidates-dir",
            tmp.to_str().unwrap(),
            "--output",
            tmp.join("soup_default.safetensors").to_str().unwrap(),
        ])
        .unwrap();
        match parsed_soup_default.command {
            Commands::Soup(sa) => assert!(!sa.keep_oracle_critic),
            _ => panic!("expected Soup command"),
        }
        let parsed_soup_keep = Cli::try_parse_from([
            "janri",
            "soup",
            "--candidates-dir",
            tmp.to_str().unwrap(),
            "--keep-oracle-critic",
            "--output",
            tmp.join("soup_keep.safetensors").to_str().unwrap(),
        ])
        .unwrap();
        match parsed_soup_keep.command {
            Commands::Soup(sa) => assert!(sa.keep_oracle_critic),
            _ => panic!("expected Soup command"),
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_riichi_dev_protocol_hardening_and_lossless_fp32_default() {
        use crate::riichi_dev::decode_observation_bundle;

        // 1. `"hora"` (without `"pai"` on server) and `"ryukyoku"` (with custom server `"reason"`)
        //    MUST match directly by `"type"` / `"actor"` and NEVER fall back to raw policy probs!
        let mut w_pass_biased = make_tiny_test_weights(909);
        if let Some(sp) = w_pass_biased.get_mut("policy.special_fc2.bias") {
            sp.data[8] = 50.0; // Raw policy strongly prefers `PASS` over `HORA`, simulating a search override to `HORA`!
        }
        let eng = InferenceEngine::new_pure_cpu(w_pass_biased);
        let session = LiveMjaiSession::new(
            1,
            RulesetConfig::riichi_dev_openskill(),
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );

        // Local search picked `Hora` (with `pai: Some("5p")`), server `possible_actions` has `{"type":"hora","actor":1,"target":0}` (no `pai`!)
        let chosen_hora = MjaiEvent::Hora {
            actor: 1,
            target: 0,
            pai: Some("5p".into()),
            ura_markers: Vec::new(),
            deltas: None,
            scores: None,
        };
        let server_allowed = vec![
            json!({"type": "none"}),
            json!({"type": "hora", "actor": 1, "target": 0}),
        ];
        let resp_hora = build_riichi_dev_response_json(
            &chosen_hora,
            "req_search_hora",
            Some(&server_allowed),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(
            resp_hora["type"], "hora",
            "match_chosen_against_allowed must preserve search Hora decision even when server omits pai!"
        );
        assert_eq!(resp_hora["request_id"], "req_search_hora");

        let chosen_ryu = MjaiEvent::Ryukyoku {
            reason: Some("kyushukyuhai".into()),
            deltas: None,
            scores: None,
        };
        let server_ryu = vec![
            json!({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": false}),
            json!({"type": "ryukyoku", "reason": "nine_terminals"}),
        ];
        let resp_ryu = build_riichi_dev_response_json(
            &chosen_ryu,
            "req_ryu",
            Some(&server_ryu),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(resp_ryu["type"], "ryukyoku");
        assert_eq!(resp_ryu["reason"], "nine_terminals");

        // 2. Tolerant unknown extension event skipping + `riichienv` Tile136 (`16/52/88` red-five) embedded legal_actions!
        let obs_with_ext = json!({
            "player_id": 3,
            "events": [
                {"type": "server_telemetry_ext", "ping_ms": 12},
                {"type": "tsumo", "actor": 3, "pai": "5mr"}
            ],
            "legal_actions": [
                {"action_type": "discard", "tile": 16, "tsumogiri": true},
                {"action_type": "discard", "tile": 52, "tsumogiri": false},
                {"action_type": "discard", "tile": 88, "tsumogiri": false}
            ]
        });
        let b64_ok = STANDARD.encode(obs_with_ext.to_string());
        let (pid, evs, embedded) = decode_observation_bundle(&b64_ok, 0).unwrap();
        assert_eq!(pid, Some(3));
        assert_eq!(evs.len(), 1);
        let emb = embedded.expect("complete riichienv legal_actions must decode");
        assert_eq!(emb.len(), 3);
        assert_eq!(emb[0]["pai"], "5mr");
        assert_eq!(emb[1]["pai"], "5pr");
        assert_eq!(emb[2]["pai"], "5sr");

        // Incomplete/unrecognized embedded `legal_actions` MUST be rejected (`None`), never treated as complete!
        let obs_partial = json!({
            "player_id": 3,
            "events": [],
            "legal_actions": [
                {"action_type": "discard", "tile": 16},
                {"action_type": "mystery_action_99", "foo": 1}
            ]
        });
        let (_, _, emb_partial) =
            decode_observation_bundle(&STANDARD.encode(obs_partial.to_string()), 0).unwrap();
        assert!(
            emb_partial.is_none(),
            "partially unrecognized embedded legal_actions must never be treated as complete"
        );

        // 3. Verify `--bf16` keeps `--save-bf16 = false` (lossless FP32 default), `train-v2` / `train-v2-rnad` aliases parse, and `make-shards` alias parses!
        let parsed_vrpo = Cli::try_parse_from([
            "janri",
            "train-v2-rnad",
            "--cuda",
            "--bf16",
            "--distill-teacher",
            "/tmp/v1_ppo.safetensors",
            "--distill-epochs",
            "6",
            "--warmup-critic-epochs",
            "3",
            "--examiner-weights",
            "/tmp/exam.safetensors",
            "--examiner-floor-prob",
            "0.40",
            "--active-league-cohort",
            "4",
            "--checkpoint-interval",
            "10",
            "--resume",
            "--save-dir",
            "/tmp/save",
            "--output",
            "/tmp/out.safetensors",
        ])
        .unwrap();
        match parsed_vrpo.command {
            Commands::TrainV2Vrpo(a) => {
                assert!(a.cuda && a.bf16 && !a.save_bf16);
                assert_eq!(a.distill_epochs, Some(6));
                assert_eq!(a.warmup_critic_epochs, Some(3));
                assert_eq!(a.examiner_floor_prob, 0.40);
                assert_eq!(a.active_league_cohort, 4);
                assert_eq!(a.checkpoint_interval, 10);
                assert!(a.resume);
            }
            _ => panic!("expected TrainV2Vrpo"),
        }
        assert!(
            Cli::try_parse_from([
                "janri",
                "make-shards",
                "--mjson-dir",
                "/tmp/in",
                "--out-dir",
                "/tmp/out"
            ])
            .is_ok()
        );

        let parsed_eval = Cli::try_parse_from([
            "janri",
            "eval-duplicate",
            "--challenger",
            "/tmp/c.safetensors",
            "--anchor",
            "/tmp/a.safetensors",
            "--ruleset",
            "m-league",
            "--challenger-search-worlds",
            "48",
            "--challenger-search-depth",
            "2",
            "--challenger-search-budget-ms",
            "350",
            "--anchor-zero-cond",
            "--markdown-out",
            "/tmp/eval_details.md",
        ])
        .unwrap();
        match parsed_eval.command {
            Commands::EvalDuplicate(ea) => {
                assert_eq!(ea.challenger_search_worlds, 48);
                assert_eq!(ea.challenger_search_depth, 2);
                assert_eq!(ea.challenger_search_budget_ms, 350);
                assert!(ea.anchor_zero_cond);
                assert_eq!(
                    ea.markdown_out.as_deref(),
                    Some(std::path::Path::new("/tmp/eval_details.md"))
                );
            }
            _ => panic!("expected EvalDuplicate"),
        }

        // 4. Verify `--strip-oracle-critic` conflicts with `--keep-oracle-critic`, and new `train-v1-ppo` / `soup` / search tuning flags parse!
        assert!(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--strip-oracle-critic",
                "--keep-oracle-critic",
                "--output",
                "/tmp/conflict.safetensors",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "janri",
                "soup",
                "--candidates-dir",
                "/tmp/cands",
                "--strip-oracle-critic",
                "--keep-oracle-critic",
                "--output",
                "/tmp/conflict.safetensors",
            ])
            .is_err()
        );
        let parsed_v1_ppo = Cli::try_parse_from([
            "janri",
            "train-v1-ppo",
            "--tail-fraction",
            "0.15",
            "--tail-lr-scale",
            "0.20",
            "--tail-ema-decay",
            "0.9999",
            "--tail-save-interval",
            "25",
            "--wd-backbone",
            "0.0",
            "--wd-critic",
            "1e-4",
            "--ppo-epochs",
            "2",
            "--temperature",
            "1.0",
            "--league-snapshot-interval",
            "10",
            "--max-league-snapshots",
            "24",
            "--output",
            "/tmp/v1_ppo.safetensors",
        ])
        .unwrap();
        match parsed_v1_ppo.command {
            Commands::TrainV1Ppo(pa) => {
                assert_eq!(pa.tail_save_interval, 25);
                assert_eq!(pa.ppo_epochs, 2);
                assert_eq!(pa.league_snapshot_interval, 10);
                assert_eq!(pa.max_league_snapshots, 24);
            }
            _ => panic!("expected TrainV1Ppo"),
        }
        assert!(
            Cli::try_parse_from([
                "janri",
                "bot",
                "--search-worlds",
                "48",
                "--search-min-entropy",
                "0.75",
                "--search-max-gap",
                "0.12",
                "--search-close-points",
                "6000",
                "--search-top-k",
                "4",
            ])
            .is_ok()
        );
    }

    #[test]
    fn test_janri_board_http_incremental_streaming_and_static_export() {
        use crate::board::{
            DiscoveredRunInfo, IncrementalMetricsPayload, export_multi_run_static_html,
            serve_board_on_listener,
        };
        use janri_train::{TelemetryLogger, TelemetryRecord};
        use std::io::{Read, Write};
        use std::net::{TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, Ordering};

        let tmp = std::env::temp_dir().join(format!("janri_board_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let run_dir = tmp.join("v2_rnad");
        let mut logger = TelemetryLogger::new(&run_dir, "v2_rnad", "train-v2-rnad", 10).unwrap();
        logger
            .log(
                TelemetryRecord::Train {
                    step: 10,
                    epoch: Some(1),
                    total_target: Some(10),
                    elapsed_sec: 1.5,
                    eta_sec: Some(13.5),
                    lr: 1.5e-5,
                    throughput: 42.0,
                    total_games: Some(64),
                    policy_loss: 0.42,
                    value_loss: 0.08,
                    oracle_value_loss: Some(0.05),
                    table_value_loss: Some(0.07),
                    hl_gauss_loss: Some(3.10),
                    aux_or_adv_loss: None,
                    kl_div: Some(0.011),
                    policy_entropy: Some(0.75),
                    clip_fraction: Some(0.06),
                    grad_norm: 0.31,
                    critic_grad_norm: None,
                    top1_acc: None,
                    val_policy_loss: None,
                    learner_elo: Some(1512.0),
                    in_warmup: false,
                },
                1,
            )
            .unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let tmp_bg = tmp.clone();
        let server_th = std::thread::spawn(move || {
            serve_board_on_listener(listener, &tmp_bg, Some(stop_bg)).unwrap();
        });

        let http_get = |target: &str| -> String {
            let mut s = TcpStream::connect(addr).unwrap();
            write!(
                s,
                "GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            let (_, body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
            body.to_string()
        };

        // 1. Index HTML
        let index_body = http_get("/");
        assert!(index_body.contains("Janri Board"));
        assert!(index_body.contains("__JANRI_LIVE_SERVER__ = true"));

        // 2. `/api/runs` discovery
        let runs_body = http_get("/api/runs");
        let runs: Vec<DiscoveredRunInfo> = serde_json::from_str(&runs_body).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].id, "v2_rnad");

        // 3. `/api/metrics` initial fetch (`Meta` + `Train` = 2 complete JSONL lines)
        let m1_body = http_get("/api/metrics?run=v2_rnad&offset=0");
        let m1: IncrementalMetricsPayload = serde_json::from_str(&m1_body).unwrap();
        assert_eq!(m1.lines.len(), 2);
        assert!(m1.next_offset > 0);

        // 4. Simulate a concurrent mid-flush partial line (no trailing `\n` yet) — MUST NOT be returned!
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(run_dir.join("metrics.jsonl"))
                .unwrap();
            f.write_all(b"{\"kind\":\"event\",\"step\":20").unwrap();
            f.flush().unwrap();
        }
        let m_partial: IncrementalMetricsPayload = serde_json::from_str(&http_get(&format!(
            "/api/metrics?run=v2_rnad&offset={}",
            m1.next_offset
        )))
        .unwrap();
        assert!(m_partial.lines.is_empty());
        assert_eq!(m_partial.next_offset, m1.next_offset);

        // Complete the trailing line and verify exact incremental pickup!
        {
            let mut f = fs::OpenOptions::new()
                .append(true)
                .open(run_dir.join("metrics.jsonl"))
                .unwrap();
            f.write_all(
                b",\"epoch\":2,\"elapsed_sec\":3.0,\"event_type\":\"magnet_accept\",\"label\":\"ok\"}\n",
            )
            .unwrap();
            f.flush().unwrap();
        }
        let m2: IncrementalMetricsPayload = serde_json::from_str(&http_get(&format!(
            "/api/metrics?run=v2_rnad&offset={}",
            m1.next_offset
        )))
        .unwrap();
        assert_eq!(m2.lines.len(), 1);
        assert!(m2.lines[0].contains("magnet_accept"));

        // 5. Static multi-run bundle export
        let static_out = tmp.join("all_runs_bundle.html");
        let bundled = export_multi_run_static_html(&tmp, &static_out).unwrap();
        assert_eq!(bundled, 1);
        assert!(static_out.is_file());

        stop.store(true, Ordering::Relaxed);
        server_th.join().unwrap();
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_worker_stack_size_and_requested_threads_wiring() {
        assert_eq!(WORKER_STACK_SIZE_BYTES, 16 * 1024 * 1024);

        let cli_default = Cli::try_parse_from([
            "janri",
            "eval-duplicate",
            "--challenger",
            "c.safetensors",
            "--anchor",
            "a.safetensors",
        ])
        .unwrap();
        assert_eq!(cli_default.command.requested_threads(), None);

        let cli_explicit = Cli::try_parse_from([
            "janri",
            "eval-duplicate",
            "--challenger",
            "c.safetensors",
            "--anchor",
            "a.safetensors",
            "--threads",
            "12",
        ])
        .unwrap();
        assert_eq!(cli_explicit.command.requested_threads(), Some(12));
    }

    #[test]
    fn test_v2_ftt_auto_routing_across_bot_riichi_dev_review_bench_and_crossgen_eval() {
        let tmp = unique_cli_test_dir("v2_ftt_autoroute");
        let v1_path = tmp.join("v1_smoke.safetensors");
        let v2_path = tmp.join("v2_ftt_smoke.safetensors");
        make_tiny_test_weights(71)
            .save_safetensors(&v1_path, SafetensorsDtype::F32, false)
            .unwrap();

        // 1) `LiveMjaiSession` (`janri bot`) driving a `ModelGeneration::V2` (`684`-action FTT + `RingHistory`) engine:
        //    Verify atomic V2 `Riichi*` (`families 4..=7`) -> two-step `mjai` `Reach` + echoed `Reach` -> cached `Dahai`!
        let mut w_v2_reach = make_tiny_v2_ftt_weights(88).strip_oracle_critic();
        let tb = w_v2_reach
            .get_mut("ftt.readout.tile.bias")
            .expect("ftt.readout.tile.bias exists");
        // Bias families 4..=7 (`RiichiTedashi..RiichiTsumogiriRed`) high so V2 selects atomic Riichi when legal!
        for slot in &mut tb.data[4..=7] {
            *slot = 25.0;
        }
        w_v2_reach
            .save_safetensors(&v2_path, SafetensorsDtype::F32, true)
            .unwrap();
        let eng_v2 = InferenceEngine::load_safetensors(&v2_path, false, false).unwrap();
        assert_eq!(eng_v2.generation(), ModelGeneration::V2);

        let mut sess = LiveMjaiSession::new(
            1,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
        let hero_reach_hand = [
            "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "2p", "3p", "E", "E",
        ]
        .map(str::to_string);
        sess.ingest_event(&MjaiEvent::StartKyoku {
            bakaze: "E".into(),
            kyoku: 1,
            honba: 0,
            kyotaku: 0,
            oya: 0,
            dora_marker: "9m".into(),
            scores: Some([25_000; 4]),
            tehais: [
                unknown_hand.clone(),
                hero_reach_hand,
                unknown_hand.clone(),
                unknown_hand.clone(),
            ],
        })
        .unwrap();
        sess.ingest_event(&MjaiEvent::Tsumo {
            actor: 0,
            pai: "?".into(),
        })
        .unwrap();
        assert_eq!(sess.decide_response(&eng_v2).unwrap(), MjaiEvent::None);
        sess.ingest_event(&MjaiEvent::Dahai {
            actor: 0,
            pai: "N".into(),
            tsumogiri: true,
        })
        .unwrap();
        assert_eq!(sess.decide_response(&eng_v2).unwrap(), MjaiEvent::None);

        sess.ingest_event(&MjaiEvent::Tsumo {
            actor: 1,
            pai: "9p".into(),
        })
        .unwrap();
        let r1 = sess.decide_response(&eng_v2).unwrap();
        assert_eq!(r1, MjaiEvent::Reach { actor: 1 });

        sess.ingest_event(&MjaiEvent::Reach { actor: 1 }).unwrap();
        let r2 = sess.decide_response(&eng_v2).unwrap();
        match r2 {
            MjaiEvent::Dahai {
                actor: 1,
                ref pai,
                tsumogiri,
            } => {
                assert_eq!(pai, "9p");
                assert!(tsumogiri);
            }
            other => panic!("expected cached V2 atomic Riichi Dahai('9p'), got {other:?}"),
        }

        // 2) `riichi.dev` zero-forfeit fallback on `ModelGeneration::V2` (`V2RingHistory::probe` custom mask)!
        let allowed_subset = vec![
            json!({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": false}),
            json!({"type": "dahai", "actor": 1, "pai": "2p", "tsumogiri": false}),
        ];
        let cand_missing = MjaiEvent::Dahai {
            actor: 1,
            pai: "1m".into(),
            tsumogiri: false,
        };
        let fb = build_riichi_dev_response_json(
            &cand_missing,
            "req_v2_fb",
            Some(&allowed_subset),
            None,
            &sess,
            &eng_v2,
        )
        .unwrap();
        assert_eq!(fb["request_id"], "req_v2_fb");
        assert!(fb["pai"] == "E" || fb["pai"] == "2p");

        // 3) Cross-generation `eval-duplicate` CLI (`V2` challenger vs `V1` anchor)!
        let dup_out = tmp.join("crossgen_dup.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "eval-duplicate",
                "--challenger",
                v2_path.to_str().unwrap(),
                "--anchor",
                v1_path.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                dup_out.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(dup_out.is_file());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_sanma_v2_cli_auto_routing_bot_kita_riichi_dev_review_and_train() {
        use crate::riichi_dev::compute_hero_final_rank_for_players;

        // 1) Sanma ruleset parser & 3P/4P mix guard
        assert_eq!(
            parse_ruleset_name("tenhou-sanma-hanchan").unwrap(),
            RulesetConfig::tenhou_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("00b9").unwrap(),
            RulesetConfig::tenhou_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("tenhou-sanma-tonpu").unwrap(),
            RulesetConfig::tenhou_sanma_tonpu()
        );
        assert_eq!(
            parse_ruleset_name("majsoul-sanma").unwrap(),
            RulesetConfig::mahjong_soul_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("sanma-openskill").unwrap(),
            RulesetConfig::sanma_openskill()
        );
        assert!(!parse_ruleset_name("sanma-marudori").unwrap().tsumo_loss);
        assert!(
            parse_ruleset_mix(Some("tenhou-hanchan,tenhou-sanma-hanchan"), None, false).is_err(),
            "mixing 4P and 3P rulesets must be rejected"
        );
        assert_eq!(
            compute_hero_final_rank_for_players([-3_000, 72_000, 36_000, 0], 0, 3),
            3
        );

        let tmp = unique_cli_test_dir("sanma_v2_cli_e2e");

        // 2) `init-weights --generation v1 --sanma` MUST fail (V1 is 4P-only); V2 4P & V2 3P succeed!
        let bad_v1_sanma = execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v1",
                "--sanma",
                "--tiny-smoke",
                "--output",
                tmp.join("bad_v1.safetensors").to_str().unwrap(),
            ])
            .unwrap(),
        );
        assert!(bad_v1_sanma.is_err());

        let four_p_v2 = tmp.join("four_p_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                four_p_v2.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&four_p_v2)
                .unwrap()
                .config
                .num_players,
            4
        );

        let sanma_init_v2 = tmp.join("sanma_init_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--sanma",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                sanma_init_v2.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let mut w_sanma_kita = JanriWeights::load_safetensors(&sanma_init_v2).unwrap();
        assert_eq!(w_sanma_kita.config.num_players, 3);
        // Bias global slot 2 (`682: KITA`) strongly positive to verify live bot `{"type":"kita"}` emission!
        w_sanma_kita
            .get_mut("ftt.readout.global.bias")
            .expect("ftt.readout.global.bias")
            .data[2] = 30.0;
        w_sanma_kita
            .save_safetensors(&sanma_init_v2, SafetensorsDtype::F32, true)
            .unwrap();

        // 3) Live 3-player Sanma `mjai` bot session (`"nuki"` ingestion + `"kita"` emission + `riichi.dev` alignment)!
        let eng_sanma = InferenceEngine::load_safetensors(&sanma_init_v2, false, false).unwrap();
        let mut sanma_sess = LiveMjaiSession::new(
            1,
            RulesetConfig::tenhou_sanma_hanchan(),
            RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","id":1,"names":["East0","HeroSouth1","West2"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],["1m","9m","1p","2p","3p","4p","5pr","6p","2s","3s","4s","E","E"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"?"}"#,
            r#"{"type":"nuki","actor":0}"#,
            r#"{"type":"tsumo","actor":0,"pai":"?"}"#,
            r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":true}"#,
        ] {
            let resp =
                handle_mjai_json_line(&mut sanma_sess, &eng_sanma, line, "JanriSanma", "default")
                    .unwrap()
                    .unwrap();
            assert_eq!(resp, r#"{"type":"none"}"#);
        }
        assert_eq!(
            sanma_sess.kyoku.as_ref().unwrap().players[0].kita_count,
            1,
            "opponent nuki without pai field must increment kita_count"
        );

        let hero_kita_resp = handle_mjai_json_line(
            &mut sanma_sess,
            &eng_sanma,
            r#"{"type":"tsumo","actor":1,"pai":"N"}"#,
            "JanriSanma",
            "default",
        )
        .unwrap()
        .unwrap();
        let kita_json: Value = serde_json::from_str(&hero_kita_resp).unwrap();
        assert_eq!(kita_json["type"], "kita");
        assert_eq!(kita_json["actor"], 1);
        assert_eq!(kita_json["pai"], "N");

        // Verify `riichi.dev` zero-forfeit alignment between `"kita"` and server `"nuki"` + `V2RingHistory::probe` fallback!
        let allowed_nuki = vec![
            json!({"type": "nuki", "actor": 1}),
            json!({"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": true}),
        ];
        let aligned_nuki = build_riichi_dev_response_json(
            &MjaiEvent::Kita {
                actor: 1,
                pai: "N".into(),
            },
            "req_sanma_kita",
            Some(&allowed_nuki),
            None,
            &sanma_sess,
            &eng_sanma,
        )
        .unwrap();
        assert_eq!(aligned_nuki["type"], "nuki");
        assert_eq!(aligned_nuki["request_id"], "req_sanma_kita");

        let fb_kita = build_riichi_dev_response_json(
            &MjaiEvent::Dahai {
                actor: 1,
                pai: "9p".into(),
                tsumogiri: false,
            },
            "req_sanma_fb",
            Some(&[
                json!({"type": "kita", "actor": 1, "pai": "N"}),
                json!({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": false}),
            ]),
            None,
            &sanma_sess,
            &eng_sanma,
        )
        .unwrap();
        assert_eq!(fb_kita["type"], "kita");
        assert_eq!(fb_kita["request_id"], "req_sanma_fb");

        // 4) Full CLI `train-v2-vrpo --sanma --init-weights <4p_v2>` -> auto-detected `eval-duplicate` -> `soup` -> `review` -> `bench`!
        let ckpt_dir = tmp.join("vrpo_sanma_ckpt");
        let vrpo_3p_out = tmp.join("vrpo_sanma_out.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--sanma",
                "--tiny-smoke",
                "--init-weights",
                four_p_v2.to_str().unwrap(),
                "--t-stable",
                "1",
                "--epochs",
                "2",
                "--games-per-epoch",
                "1",
                "--microbatch-kyokus",
                "2",
                "--macro-steps",
                "1",
                "--ppo-epochs",
                "1",
                "--critic-passes",
                "1",
                "--save-dir",
                ckpt_dir.to_str().unwrap(),
                "--output",
                vrpo_3p_out.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&vrpo_3p_out)
                .unwrap()
                .config
                .num_players,
            3
        );

        // Evaluating a 3P Challenger on an explicit 4P `--ruleset` MUST be rejected!
        assert!(
            execute_cli(
                Cli::try_parse_from([
                    "janri",
                    "eval-duplicate",
                    "--challenger",
                    vrpo_3p_out.to_str().unwrap(),
                    "--anchor",
                    vrpo_3p_out.to_str().unwrap(),
                    "--ruleset",
                    "tenhou-hanchan",
                    "--duplicate-seeds",
                    "1",
                ])
                .unwrap(),
            )
            .is_err()
        );

        // Omitting `--ruleset` and `--sanma` auto-detects 3-seat cyclic duplicate (`1 seed * 3 seats = 3 games`)!
        let dup_json = tmp.join("sanma_dup.json");
        let dup_md = tmp.join("sanma_dup.md");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "eval-duplicate",
                "--challenger",
                vrpo_3p_out.to_str().unwrap(),
                "--anchor",
                four_p_v2.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                dup_json.to_str().unwrap(),
                "--markdown-out",
                dup_md.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let dup_val: Value = serde_json::from_str(&fs::read_to_string(&dup_json).unwrap()).unwrap();
        assert_eq!(dup_val["total_games"], 3);
        let dup_md_text = fs::read_to_string(&dup_md).unwrap();
        assert!(dup_md_text.contains("三顺位分布") && dup_md_text.contains("x2"));

        // `soup` auto-detects 3P Sanma from `ckpt_dir` tail checkpoints without `--sanma`!
        let soup_3p = tmp.join("soup_sanma.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "soup",
                "--candidates-dir",
                ckpt_dir.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                soup_3p.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&soup_3p)
                .unwrap()
                .config
                .num_players,
            3
        );

        // `review` auto-detects 3P Sanma `.mjson` with `"kita"` + `--search-worlds 2`!
        let sanma_mjson = tmp.join("sample_sanma_review.mjson");
        let sample_sanma_lines = [
            r#"{"type":"start_game","names":["Alice","Bob","Carol"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1m","9m","1p","2p","3p","4p","5pr","6p","2s","3s","4s","E","N"],["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","S","S"],["1m","9m","1p","9p","1s","9s","E","S","W","P","F","C","C"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            r#"{"type":"kita","actor":0,"pai":"N"}"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            r#"{"type":"hora","actor":0,"target":0,"pai":"E","deltas":[8000,-4000,-4000]}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"end_game"}"#,
        ]
        .join("\n");
        fs::write(&sanma_mjson, sample_sanma_lines).unwrap();
        let review_html = tmp.join("sanma_review.html");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_mjson.to_str().unwrap(),
                "--seat",
                "0",
                "--search-worlds",
                "2",
                "--format",
                "html",
                "--output",
                review_html.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let html_str = fs::read_to_string(&review_html).unwrap();
        assert!(html_str.contains("Kita(N)"));

        // `bench --weights <soup_3p>` auto-detects 3P Sanma!
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "bench",
                "--games",
                "4",
                "--infer-steps",
                "4",
                "--weights",
                soup_3p.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        // 1. Tenhou 3-player Sanma XML (`<GO type="185"/>`) with `who=0` Pon from Kamicha `seat 2` (`from_rel = 3`)
        //    AND `who=2` Pon from Shimocha `seat 0` (`from_rel = 1`) + Kita (`bit 5 = 1`): must never produce `target = 3`!
        let make_pon_m = |tile34: u16, called_pos: u16, unused_copy: u16, from_rel: u16| -> u16 {
            ((tile34 * 3 + called_pos) << 9) | (unused_copy << 5) | (1 << 3) | (from_rel & 3)
        };
        let m_kita_120: u16 = (120u16 << 8) | (1 << 5); // Tile136(120) = 4z (`N`)
        let m_pon_0_from_2 = make_pon_m(27, 0, 3, 3); // East (`27`), who=0 calling from Kamicha (`from_rel=3` -> seat 2!)
        let m_pon_2_from_0 = make_pon_m(28, 0, 3, 1); // South (`28`), who=2 calling from Shimocha (`from_rel=1` -> seat 0!)
        let sanma_xml = format!(
            concat!(
                r#"<mjloggm ver="2.3"><GO type="185"/><UN n0="A" n1="B" n2="C" n3=""/>"#,
                r#"<INIT seed="0,0,0,0,0,0" ten="350,350,350" oya="0" "#,
                r#"hai0="0,32,36,40,44,48,72,76,80,108,109,112,120" "#,
                r#"hai1="1,33,37,41,45,49,73,77,81,116,117,124,128" "#,
                r#"hai2="2,34,38,42,46,50,74,78,82,110,113,114,132"/>"#,
                r#"<T121/><N who="0" m="{kita}"/><T84/><D112/>"#,
                r#"<N who="2" m="{pon20}"/><F110/>"#,
                r#"<N who="0" m="{pon02}"/><D84/>"#,
                r#"<U85/><E85/><V86/><RYUUKYOKU sc="350,0,350,0,350,0"/></mjloggm>"#,
            ),
            kita = m_kita_120,
            pon20 = m_pon_2_from_0,
            pon02 = m_pon_0_from_2,
        );
        let sanma_xml_path = tmp.join("sanma_pon_kita.xml");
        fs::write(&sanma_xml_path, sanma_xml).unwrap();
        let xml_review_json = tmp.join("sanma_xml_review.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_xml_path.to_str().unwrap(),
                "--seat",
                "0",
                "--format",
                "json",
                "--output",
                xml_review_json.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        // 2. 3-player Sanma `tenhou.net/6` JSON (`14`-element round array with `"n44"` Kita + cross-seat Pon)
        //    AND 3-player Majsoul `RecordNewRound` JSON (`3` accounts -> 3-player `StartGame`)!
        let sanma_net6 = serde_json::json!({
            "name": ["Alice", "Bob", "Carol"],
            "log": [[
                [0, 0, 0],
                [35000, 35000, 35000],
                [11],
                [],
                [11, 19, 21, 22, 23, 24, 52, 26, 32, 33, 34, 41, 41],
                [44, 41],
                ["n44", 0],
                [11, 19, 22, 23, 24, 26, 27, 28, 31, 32, 33, 42, 42],
                [],
                [],
                [11, 19, 21, 29, 31, 39, 41, 42, 43, 45, 46, 47, 47],
                [],
                [],
                ["和了", [8000, -4000, -4000], [0, 0, "満貫"]]
            ]]
        });
        let sanma_net6_path = tmp.join("sanma_net6.json");
        fs::write(
            &sanma_net6_path,
            serde_json::to_string(&sanma_net6).unwrap(),
        )
        .unwrap();
        let net6_out = tmp.join("sanma_net6_review.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_net6_path.to_str().unwrap(),
                "--seat",
                "0",
                "--format",
                "json",
                "--output",
                net6_out.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        let sanma_ms_json = serde_json::json!({
            "accounts": [
                {"seat": 0, "nickname": "A"},
                {"seat": 1, "nickname": "B"},
                {"seat": 2, "nickname": "C"}
            ],
            "records": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0, "ju": 0, "ben": 0, "liqibang": 0, "dora": "1m",
                        "scores": [35000, 35000, 35000],
                        "tiles0": ["1m","9m","1p","2p","3p","4p","0p","6p","2s","3s","4s","1z","1z","4z"],
                        "tiles1": ["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","2z","2z"],
                        "tiles2": ["1m","9m","1p","9p","1s","9s","1z","2z","3z","5z","6z","7z","7z"]
                    }
                },
                {"name": "RecordBaBei", "data": {"seat": 0}},
                {"name": "RecordDealTile", "data": {"seat": 0, "tile": "1z"}},
                {
                    "name": "RecordHule",
                    "data": {
                        "delta_scores": [8000, -4000, -4000],
                        "scores": [43000, 31000, 31000],
                        "hules": [{"seat": 0, "zimo": true, "hu_tile": "1z"}]
                    }
                }
            ]
        });
        let (_, ms_evs) =
            review::convert_log_to_mjai_events(&serde_json::to_string(&sanma_ms_json).unwrap())
                .unwrap();
        assert!(matches!(
            &ms_evs[0],
            MjaiEvent::StartGame { names, .. } if names.len() == 3
        ));

        // 3. Omniscient `LiveMjaiSession` V2 frame timing: Seat 0 in Riichi (`is_ippatsu = true`),
        //    Seat 1 declares un-robbed `Kita` -> Seat 0's captured `Claim/NOOP` frame MUST preserve `is_ippatsu == 1`,
        //    and `is_ippatsu` clears to `false` immediately after `ingest_event` resolves!
        let mut omni_sess = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_sanma_hanchan(),
            janri_core::RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","names":["A","B","C"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1p","2p","3p","4p","5pr","6p","2s","3s","4s","6s","7s","1z","1z"],["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","2z","4z"],["1m","1m","1p","9p","1s","9s","1z","2z","3z","5z","6z","7z","7z"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"9m"}"#,
            r#"{"type":"reach","actor":0}"#,
            r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#,
            r#"{"type":"reach_accepted","actor":0,"scores":[34000,35000,35000]}"#,
            r#"{"type":"tsumo","actor":1,"pai":"9p"}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(line).unwrap();
            omni_sess.ingest_event(&ev).unwrap();
        }
        assert!(omni_sess.kyoku.as_ref().unwrap().players[0].is_ippatsu);
        let kita_ev: MjaiEvent =
            serde_json::from_str(r#"{"type":"kita","actor":1,"pai":"N"}"#).unwrap();
        omni_sess.ingest_event(&kita_ev).unwrap();
        let captured = omni_sess.debug_v2_pending_frames();
        let (last_obs, last_mask) = captured.last().unwrap();
        assert_eq!(*last_mask, janri_core::V2LegalMask::NOOP_ONLY);
        // Seat 0 (`entity 34`), slot 6 (`is_ippatsu`) must be `1` during the Kita claim frame!
        assert_eq!(last_obs.cells[34][6], janri_obs::V2_SEAT_OFFSETS[6] + 1);
        // And after `ingest_event` resolved the unclaimable Kita, `is_ippatsu` is cleared immediately!
        assert!(!omni_sess.kyoku.as_ref().unwrap().players[0].is_ippatsu);

        // 4. `select_v2_greedy_with_gating` All-Last `--minogashi-gate`:
        //    - Last-place Dealer (`oya == hero_seat`) winning a cheap Ron triggers Renchan -> MUST NOT suppress Ron!
        //    - Last-place Non-Dealer winning a cheap Ron that terminates game in 3rd -> MUST suppress Ron to `PASS`!
        let build_south3_claim_ks =
            |oya: u8, scores: [i32; 4], hero: u8| -> janri_core::KyokuState {
                let mut pls: [janri_core::PlayerState; 4] = Default::default();
                // Hero holds `234p 567p 234s 67s 11z` (Tanyao if `67s` wins on `5s`, wait: `11z` blocks Tanyao! Use `22s` pair -> Tanyao 1-han 30-fu = 1000/1500!)
                pls[hero as usize].hand =
                    janri_shanten::HandCounts::from_tenhou_str("234567p2223467s").unwrap();
                for (s, pl) in pls.iter_mut().enumerate().take(3) {
                    if s != hero as usize {
                        pl.hand = janri_shanten::HandCounts::from_tenhou_str("19m19p19s1234567z")
                            .unwrap();
                    }
                }
                let mut ks = janri_core::KyokuState::new_from_stream(
                    RulesetConfig::tenhou_sanma_hanchan(),
                    1, // South
                    2, // South-3 (All-Last in Sanma, `base_rounds = 6`)
                    0,
                    0,
                    oya,
                    scores,
                    janri_shanten::Tile34(0),
                    pls,
                );
                let discarder = (hero + 1) % 3;
                ks.players[discarder as usize]
                    .hand
                    .add(janri_shanten::Tile34(22), false);
                ks.execute_discard_without_auto_resolve(
                    discarder,
                    janri_shanten::Tile34(22), // 5s (ordinary) -> 1-han Tanyao 1000/1500 pts!
                    false,
                    false,
                    Some(false),
                );
                ks
            };
        let ron_5s = janri_core::V2Action::from_tile_family(
            janri_shanten::Tile34(22),
            janri_core::V2TileFamily::Ron,
        );
        let mut fake_out = Box::new(janri_nn::V2InferenceOutput {
            policy_logits: [-10.0; janri_core::NUM_V2_ACTIONS],
            masked_log_probs: [f32::NEG_INFINITY; janri_core::NUM_V2_ACTIONS],
            probs: [0.0; janri_core::NUM_V2_ACTIONS],
            v_dp: [0.0; 5],
            expected_utility: 0.0,
            opp_wait_probs: [[0.0; 34]; 3],
            opp_owns_probs: [[0.0; 34]; 3],
            opp_danger_probs: [[0.0; 34]; 3],
            ending_probs: [0.0; 8],
            oracle_q: None,
        });
        fake_out.masked_log_probs[ron_5s.index()] = -0.1;
        fake_out.masked_log_probs[janri_core::V2Action::PASS.index()] = -2.0;
        let minogashi_gating = InferenceGatingConfig {
            deal_in_risk_penalty: 0.0,
            enable_all_last_minogashi_gate: true,
        };
        // Case A: Hero is `seat 2` = `oya` (last-place dealer with `20,000` vs `45,000 / 40,000`) -> Renchan, keep Ron!
        let ks_dealer_last = build_south3_claim_ks(2, [45_000, 40_000, 20_000, 0], 2);
        let mask_dl = ks_dealer_last.legal_v2_actions(2);
        assert!(mask_dl.contains(ron_5s) && mask_dl.contains(janri_core::V2Action::PASS));
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_dealer_last,
                2,
                mask_dl,
                &fake_out,
                minogashi_gating
            ),
            ron_5s
        );
        // Case B: Hero is `seat 1` != `oya` (`oya = 2`), scores `[45_000, 20_000, 40_000, 0]` (game terminates & locks 3rd!) -> PASS!
        let ks_nondealer_lock3 = build_south3_claim_ks(2, [45_000, 20_000, 40_000, 0], 1);
        let mask_nd = ks_nondealer_lock3.legal_v2_actions(1);
        assert!(mask_nd.contains(ron_5s) && mask_nd.contains(janri_core::V2Action::PASS));
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_nondealer_lock3,
                1,
                mask_nd,
                &fake_out,
                minogashi_gating
            ),
            janri_core::V2Action::PASS
        );
        // Case C: Hero is `seat 1` != `oya` (`oya = 2`), scores `[36_000, 33_000, 36_000, 0]` (`max < 40,000` -> enters West-1!) -> keep Ron!
        let ks_west_ext = build_south3_claim_ks(2, [36_000, 33_000, 36_000, 0], 1);
        let mask_we = ks_west_ext.legal_v2_actions(1);
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_west_ext,
                1,
                mask_we,
                &fake_out,
                minogashi_gating
            ),
            ron_5s
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_hotfix_e3_e4_e5_sanma_review_oracle_kv_continuity_and_live_bot_ankan_ippatsu() {
        use janri_core::MjaiEvent;

        // 1. `[E-4]` Live non-omniscient `LiveMjaiSession`:
        //    - Seat 1 (hidden hand `"?"`) declares `Reach` -> `Dahai` -> `ReachAccepted` (`is_ippatsu == true`).
        //    - Seat 2 (hidden hand `"?"`) declares red-five `Ankan` (`["5mr", "5m", "5m", "5m"]`).
        //    - Verify the `V2EntityObs` frame captured for `hero_seat = 0` preserves Seat 1's `is_ippatsu == 1`,
        //      pre-resolution `total_kans == 0`, AND Seat 2's red-five `Ankan` identically to `V2TableStepper`!
        let mut session = bot::LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            janri_core::RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        for ev_json in [
            r#"{"type":"start_game","names":["H","S1","S2","S3"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","2z","2z","3z","4z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"6z"}"#,
            r#"{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}"#,
            r#"{"type":"tsumo","actor":1,"pai":"?"}"#,
            r#"{"type":"reach","actor":1}"#,
            r#"{"type":"dahai","actor":1,"pai":"9p","tsumogiri":false}"#,
            r#"{"type":"reach_accepted","actor":1,"scores":[25000,24000,25000,25000]}"#,
            r#"{"type":"tsumo","actor":2,"pai":"?"}"#,
            r#"{"type":"ankan","actor":2,"consumed":["5mr","5m","5m","5m"]}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(ev_json).unwrap();
            session.ingest_event(&ev).unwrap();
        }
        let frames = session.debug_v2_pending_frames();
        let (ankan_obs, ankan_mask) = frames.last().expect("Ankan must emit a V2 frame for hero");
        assert_eq!(*ankan_mask, janri_core::V2LegalMask::NOOP_ONLY);
        // Entity `35` (`rel = 1` = Seat 1), slot `6` (`is_ippatsu`) MUST be `1` (`V2_SEAT_OFFSETS[6] + 1`)!
        assert_eq!(ankan_obs.cells[35][6], janri_obs::V2_SEAT_OFFSETS[6] + 1);
        let mut ref_ks = session.kyoku.as_ref().unwrap().clone();
        assert!(
            ref_ks.players[1].is_ippatsu,
            "LiveMjaiSession prematurely cleared Seat 1's is_ippatsu on Seat 2's Ankan!"
        );
        assert_eq!(
            ref_ks.total_kans, 0,
            "LiveMjaiSession prematurely incremented total_kans before Chankan window resolved!"
        );
        assert_eq!(
            ref_ks.players[2].melds[0].aka_count, 1,
            "LiveMjaiSession lost red-five aka_count on opponent Ankan!"
        );
        let ref_obs = janri_obs::V2EntityObs::encode(
            &ref_ks,
            0,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            janri_nn::V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        assert_eq!(ankan_obs.cells, ref_obs.cells);
        assert_eq!(ankan_obs.cont, ref_obs.cont);

        // Once `Dora` arrives, the un-robbed Ankan resolves (`is_ippatsu` clears and `total_kans` becomes `1`)!
        let dora_ev: MjaiEvent =
            serde_json::from_str(r#"{"type":"dora","dora_marker":"2z"}"#).unwrap();
        session.ingest_event(&dora_ev).unwrap();
        ref_ks.apply_live_mjai_event(&dora_ev).unwrap();
        assert!(!session.kyoku.as_ref().unwrap().players[1].is_ippatsu);
        assert_eq!(session.kyoku.as_ref().unwrap().total_kans, 1);

        // 2. `[E-3 & E-5]` 3P Sanma `evaluate_game_review` with `Q_oracle` + `MjaiEvent::None` + post-Pon `tsumogiri: true`:
        let mut cfg3 = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg3.num_players = 3;
        cfg3.has_oracle_critic = true;
        let w3 = JanriWeights::init(cfg3, 2_026_122_306);
        let eng3 = InferenceEngine::new_pure_cpu(w3);

        let sanma_log = [
            r#"{"type":"start_game","id":0,"names":["A","B","C"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1m","9m","1p","2p","3p","4p","5p","6p","1s","2s","3s","1z","1z"],["9m","9m","2p","3p","4p","5p","6p","7p","2s","3s","4s","2z","3z"],["1m","1m","3p","4p","5p","6p","7p","8p","3s","4s","5s","5z","6z"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"7z"}"#,
            r#"{"type":"none"}"#,
            r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":false}"#,
            r#"{"type":"pon","actor":1,"target":0,"pai":"9m","consumed":["9m","9m"]}"#,
            r#"{"type":"none"}"#,
            r#"{"type":"dahai","actor":1,"pai":"3z","tsumogiri":true}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"end_game"}"#,
        ]
        .join("\n");
        let (fmt, events) = review::convert_log_to_mjai_events(&sanma_log).unwrap();
        let rep = review::evaluate_game_review(
            fmt,
            &events,
            RulesetConfig::tenhou_sanma_hanchan(),
            "tenhou_sanma",
            Some(1),
            &eng3,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert!(
            !rep.decisions.is_empty(),
            "Post-Pon discard with leading MjaiEvent::None and tsumogiri:true must be matched & reviewed!"
        );
        for d in &rep.decisions {
            assert_eq!(
                d.rank_probs[3], 0.0,
                "3P Sanma review rank_probs[3] must be strictly 0.0, got {:?}",
                d.rank_probs
            );
            assert!(
                (d.rank_probs[0] + d.rank_probs[1] + d.rank_probs[2] - 1.0).abs() < 1e-5,
                "3P Sanma review rank_probs[0..3] must sum to 1.0, got {:?}",
                d.rank_probs
            );
        }

        // 3. Anti-spoiler `janri review --search` hard invariant (even when checkpoint has `has_oracle_critic = true`!):
        //    Two `.mjson` logs identical in ALL public events and Hero (`seat = 0`) draws/discards,
        //    differing ONLY in opponents' hidden `tehais`, MUST produce 0-ULP identical review decisions!
        let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg4_ora.num_players = 4;
        cfg4_ora.has_oracle_critic = true;
        let eng4_ora =
            InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_407), true, false)
                .unwrap();

        let make_log_with_opp_hands = |opp1: &str, opp2: &str, opp3: &str| -> String {
            [
                r#"{"type":"start_game","id":0,"names":["Hero","Opp1","Opp2","Opp3"]}"#.to_string(),
                format!(
                    r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","2s","3s","4s","6s","7s","5z","5z"],{opp1},{opp2},{opp3}]}}"#
                ),
                r#"{"type":"tsumo","actor":0,"pai":"9m"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":1,"pai":"1z"}"#.to_string(),
                r#"{"type":"dahai","actor":1,"pai":"1z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":2,"pai":"2z"}"#.to_string(),
                r#"{"type":"dahai","actor":2,"pai":"2z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":3,"pai":"3z"}"#.to_string(),
                r#"{"type":"dahai","actor":3,"pai":"3z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":0,"pai":"8s"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"6s","tsumogiri":false}"#.to_string(),
                r#"{"type":"end_kyoku"}"#.to_string(),
                r#"{"type":"end_game"}"#.to_string(),
            ]
            .join("\n")
        };

        let log_a = make_log_with_opp_hands(
            r#"["4m","5m","6m","1p","2p","3p","7p","8p","9p","1s","1s","7z","7z"]"#,
            r#"["7m","8m","9m","2p","3p","4p","5s","5s","9s","9s","4z","4z","6z"]"#,
            r#"["1m","1m","5m","5m","8p","8p","1s","9s","2z","3z","4z","6z","7z"]"#,
        );
        let log_b = make_log_with_opp_hands(
            r#"["1m","1m","9m","1p","1p","9p","9p","1s","1s","9s","9s","6z","7z"]"#,
            r#"["4m","5m","6m","7m","8m","2p","3p","4p","7p","8p","2z","3z","4z"]"#,
            r#"["5m","5m","8m","2p","8p","8p","1s","5s","5s","4z","4z","6z","7z"]"#,
        );

        let scfg = janri_search::SearchConfig {
            force_trigger: true,
            horizon_decisions: 3,
            top_k_candidates: 3,
            sampler: janri_search::BeliefSamplerConfig {
                num_worlds: 3,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 4,
            },
            seed: 2_026_777,
            ..Default::default()
        };
        let (fmt_a, evs_a) = review::convert_log_to_mjai_events(&log_a).unwrap();
        let (fmt_b, evs_b) = review::convert_log_to_mjai_events(&log_b).unwrap();
        let rep_a = review::evaluate_game_review(
            fmt_a,
            &evs_a,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            Some(&scfg),
        )
        .unwrap();
        let rep_b = review::evaluate_game_review(
            fmt_b,
            &evs_b,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            Some(&scfg),
        )
        .unwrap();

        assert_eq!(rep_a.decisions.len(), 2);
        assert_eq!(rep_b.decisions.len(), 2);
        for (da, db) in rep_a.decisions.iter().zip(rep_b.decisions.iter()) {
            assert_eq!(da.search_worlds_evaluated, 3);
            assert_eq!(
                da.top_ai_action_id, db.top_ai_action_id,
                "Opponent hidden tehais leaked into review --search top_ai_action_id!"
            );
            assert_eq!(
                da.ev_loss.to_bits(),
                db.ev_loss.to_bits(),
                "Opponent hidden tehais leaked into review --search ev_loss!"
            );
            assert_eq!(da.candidates.len(), db.candidates.len());
            for (ca, cb) in da.candidates.iter().zip(db.candidates.iter()) {
                assert_eq!(ca.action_id, cb.action_id);
                assert_eq!(
                    ca.advantage.to_bits(),
                    cb.advantage.to_bits(),
                    "Opponent hidden tehais leaked into review --search candidate advantage!"
                );
                assert_eq!(ca.q_value.to_bits(), cb.q_value.to_bits());
            }
        }
    }

    #[test]
    fn test_audit_majsoul_dora_dedup_blind_single_pass_review_cli_aliases_and_riichi_fallback() {
        use crate::bot::LiveMjaiSession;
        use janri_core::{MjaiEvent, V2Action, V2TileFamily};
        use serde_json::json;

        // 1. `[HIGH-07]` Dangerous legacy CLI aliases `--kyoku-bootstrap-mix` & `--critic-replay-kyokus`
        //    MUST be rejected, while documented production `train-v2-sl` & `train-v2-vrpo` commands parse cleanly!
        assert!(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--kyoku-bootstrap-mix",
                "0.70",
                "--output",
                "out.safetensors",
            ])
            .is_err(),
            "--kyoku-bootstrap-mix alias must be removed to prevent semantic inversion!"
        );
        assert!(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--critic-replay-kyokus",
                "16384",
                "--output",
                "out.safetensors",
            ])
            .is_err(),
            "--critic-replay-kyokus alias must be removed to prevent 2x unit confusion!"
        );
        let parsed_vrpo = Cli::try_parse_from([
            "janri",
            "train-v2-vrpo",
            "--init-weights",
            "models/janri_v2_sl.safetensors",
            "--cuda",
            "--cuda-devices",
            "0,1",
            "--bf16",
            "--warmup-critic-epochs",
            "12",
            "--epochs",
            "1000",
            "--t-stable",
            "500",
            "--games-per-epoch",
            "224",
            "--macro-steps",
            "16",
            "--microbatch-kyokus",
            "14",
            "--ppo-epochs",
            "1",
            "--actor-lr",
            "1.5e-4",
            "--critic-lr",
            "2.5e-4",
            "--muon-wd",
            "0.01",
            "--alpha-min",
            "0.0024",
            "--alpha-max",
            "0.0038",
            "--lambda-kyoku",
            "0.25",
            "--gae-lambda",
            "0.95",
            "--clip-eps",
            "0.10",
            "--reverse-kl-kappa",
            "0.02",
            "--critic-replay-games",
            "8192",
            "--ema-decay",
            "0.990",
            "--tail-ema-decay",
            "0.997",
            "--output",
            "models/janri_v2_rl_raw.safetensors",
        ])
        .expect("documented reproduction-guide train-v2-vrpo command must parse cleanly");
        if let Commands::TrainV2Vrpo(a) = parsed_vrpo.command {
            assert_eq!(a.ppo_epochs, 1);
            assert_eq!(a.lambda_kyoku, 0.25);
            assert_eq!(a.critic_replay_games, 8_192);
        } else {
            panic!("expected Commands::TrainV2Vrpo");
        }

        // 2. `[HIGH-08.1]` Majsoul JSON converter deduplicates cumulative `doras` across post-Kan
        //    `RecordDealTile` events AND tracks actual non-red `5p` in `RecordAnGangAddGang`:
        let majsoul_json = json!({
            "head": { "uuid": "audit-ms-1" },
            "accounts": [
                { "seat": 0, "nickname": "Hero" },
                { "seat": 1, "nickname": "Opp1" },
                { "seat": 2, "nickname": "Opp2" },
                { "seat": 3, "nickname": "Opp3" }
            ],
            "actions": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0,
                        "ju": 0,
                        "ben": 0,
                        "liqibang": 0,
                        "doras": ["1z"],
                        "scores": [25000, 25000, 25000, 25000],
                        "tiles0": ["5p", "5p", "5p", "5p", "1m", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s"],
                        "tiles1": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "1s", "2s", "3s", "5z", "5z", "6z"],
                        "tiles2": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "6s", "7s", "8s", "6z", "7z", "7z"],
                        "tiles3": ["1m", "9m", "1p", "9p", "1s", "9s", "2z", "3z", "4z", "5z", "6z", "7z", "9m"]
                    }
                },
                {
                    "name": "RecordAnGangAddGang",
                    "data": { "seat": 0, "type": 3, "tiles": "5p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 0, "tile": "9s", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 0, "tile": "9s", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 1, "tile": "9p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 1, "tile": "9p", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 2, "tile": "9s", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordNoTile",
                    "data": {}
                }
            ]
        })
        .to_string();
        let (_, ms_events) = review::convert_log_to_mjai_events(&majsoul_json).unwrap();
        let dora_events: Vec<&str> = ms_events
            .iter()
            .filter_map(|e| match e {
                MjaiEvent::Dora { dora_marker } => Some(dora_marker.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            dora_events,
            vec!["S"],
            "Post-Kan cumulative Majsoul doras=['1z','2z'] across 3 RecordDealTile events MUST emit 'S' (2z) ONCE!"
        );

        // `[NEW-LOW-03]` `--omniscient-oracle` exists ONLY on `janri review` (rejected on `bot` / `riichi-dev`),
        // and raw `liqi.proto` Majsoul JSON omitting `RecordDealTile.doras` still emits `Ankan` (`RecordAnGangAddGang.doras`)
        // and delayed `Daiminkan` (`RecordDiscardTile.doras`) Kan-dora indicators accurately!
        assert!(Cli::try_parse_from(["janri", "bot", "--omniscient-oracle"]).is_err());
        assert!(Cli::try_parse_from(["janri", "riichi-dev", "--omniscient-oracle"]).is_err());
        assert!(
            Cli::try_parse_from([
                "janri",
                "review",
                "--input",
                "demo.mjson",
                "--omniscient-oracle"
            ])
            .is_ok()
        );
        let raw_proto_ms_json = json!({
            "head": { "uuid": "audit-ms-proto" },
            "accounts": [
                { "seat": 0, "nickname": "Hero" },
                { "seat": 1, "nickname": "Opp1" },
                { "seat": 2, "nickname": "Opp2" },
                { "seat": 3, "nickname": "Opp3" }
            ],
            "actions": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0, "ju": 0, "ben": 0, "liqibang": 0,
                        "doras": ["1z"],
                        "scores": [25000, 25000, 25000, 25000],
                        "tiles0": ["5p", "5p", "5p", "5p", "1m", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s"],
                        "tiles1": ["9m", "9m", "9m", "1p", "2p", "3p", "4p", "6p", "7p", "8p", "5z", "5z", "6z"],
                        "tiles2": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "6s", "7s", "8s", "6z", "7z", "7z"],
                        "tiles3": ["1m", "9m", "1p", "9p", "1s", "9s", "2z", "3z", "4z", "5z", "6z", "7z", "8s"]
                    }
                },
                {
                    "name": "RecordAnGangAddGang",
                    "data": { "seat": 0, "type": 3, "tiles": "5p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 0, "tile": "9m", "doras": [] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 0, "tile": "9m", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordChiPengGang",
                    "data": { "seat": 1, "type": 2, "tiles": ["9m", "9m", "9m", "9m"], "froms": [1, 1, 1, 0] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 1, "tile": "9p", "doras": [] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 1, "tile": "9p", "moqie": true, "is_liqi": false, "doras": ["1z", "2z", "3z"] }
                },
                {
                    "name": "RecordNoTile",
                    "data": {}
                }
            ]
        })
        .to_string();
        let (_, proto_evs) = review::convert_log_to_mjai_events(&raw_proto_ms_json).unwrap();
        let proto_doras: Vec<&str> = proto_evs
            .iter()
            .filter_map(|e| match e {
                MjaiEvent::Dora { dora_marker } => Some(dora_marker.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(proto_doras, vec!["S", "W"]);
        let ankan_consumed = ms_events
            .iter()
            .find_map(|e| match e {
                MjaiEvent::Ankan { consumed, .. } => Some(consumed.clone()),
                _ => None,
            })
            .unwrap();
        assert!(
            ankan_consumed.iter().all(|t| t == "5p"),
            "Ankan on 4 non-red '5p' tiles must NOT fabricate '5pr', got {ankan_consumed:?}"
        );

        // 3. `[HIGH-08.2]` Single-pass `evaluate_game_review` (`search_cfg = None`) on an unstripped
        //    `has_oracle_critic = true` V2 model MUST be 100% blind by default (0-ULP invariant to opponents' hidden hands)!
        let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg4_ora.num_players = 4;
        cfg4_ora.has_oracle_critic = true;
        let eng4_ora =
            InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_555), true, false)
                .unwrap();
        let mk_log = |opp1: &str| {
            [
                r#"{"type":"start_game","id":0,"names":["Hero","Opp1","Opp2","Opp3"]}"#.to_string(),
                format!(
                    r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","2s","3s","4s","6s","7s","5z","5z"],{opp1},["7m","8m","9m","2p","3p","4p","5s","5s","9s","9s","4z","4z","6z"],["1m","1m","5m","5m","8p","8p","1s","9s","2z","3z","4z","6z","7z"]]}}"#
                ),
                r#"{"type":"tsumo","actor":0,"pai":"9m"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"6s","tsumogiri":false}"#.to_string(),
                r#"{"type":"end_kyoku"}"#.to_string(),
                r#"{"type":"end_game"}"#.to_string(),
            ]
            .join("\n")
        };
        let (fa, ea) = review::convert_log_to_mjai_events(&mk_log(
            r#"["4m","5m","6m","1p","2p","3p","7p","8p","9p","1s","1s","7z","7z"]"#,
        ))
        .unwrap();
        let (fb, eb) = review::convert_log_to_mjai_events(&mk_log(
            r#"["1m","1m","9m","1p","1p","9p","9p","1s","1s","9s","9s","6z","7z"]"#,
        ))
        .unwrap();
        let ra = review::evaluate_game_review(
            fa,
            &ea,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        let rb = review::evaluate_game_review(
            fb,
            &eb,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert_eq!(ra.decisions.len(), 1);
        assert_eq!(
            ra.decisions[0].top_ai_action_id,
            rb.decisions[0].top_ai_action_id
        );
        assert_eq!(
            ra.decisions[0].ev_loss.to_bits(),
            rb.decisions[0].ev_loss.to_bits(),
            "Single-pass review leaked opponents' hidden hands into Q_oracle ev_loss!"
        );

        // 4. `[MED-06]` `riichi.dev` `"reach"` action mapping includes red-five Riichi families (5 & 7),
        //    `evaluate_v2_custom_mask` reuses `v2_last_output` without re-probing `v2_ring`, and
        //    fallback away from `"reach"` clears `v2_pending_riichi_dahai`!
        let reach_acts = riichi_dev::mjai_value_to_v2_actions(&json!({"type": "reach"}), None, 0);
        assert!(reach_acts.contains(&V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::RiichiTedashiRed
        )));
        assert!(reach_acts.contains(&V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::RiichiTsumogiriRed
        )));

        let mut sess = LiveMjaiSession::new(
            0,
            RulesetConfig::riichi_dev_openskill(),
            janri_core::RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","id":0,"names":["Hero","B","C","D"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5mr","6p","2s","3s","4s","6s","7s","5z","5z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(line).unwrap();
            sess.ingest_event(&ev).unwrap();
        }
        let _ = sess.decide_response(&eng4_ora).unwrap();
        // Force a simulated pending Riichi discard, then trigger `build_riichi_dev_response_json_value`
        // fallback where `possible_actions` only permits `"dahai"` (no `"reach"`):
        let ring_steps_before = sess.debug_v2_ring_steps();
        *sess.v2_pending_riichi_dahai.borrow_mut() = Some(MjaiEvent::Dahai {
            actor: 0,
            pai: "5mr".to_string(),
            tsumogiri: false,
        });
        assert!(sess.debug_has_v2_pending_riichi_dahai());
        let allowed = vec![
            json!({"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": false}),
            json!({"type": "dahai", "actor": 0, "pai": "8s", "tsumogiri": true}),
        ];
        let resp = riichi_dev::build_riichi_dev_response_json_value(
            &MjaiEvent::Reach { actor: 0 },
            &json!("req-1"),
            Some(&allowed),
            None,
            &sess,
            &eng4_ora,
        )
        .unwrap();
        assert_eq!(resp.get("type").and_then(|v| v.as_str()), Some("dahai"));
        assert!(
            !sess.debug_has_v2_pending_riichi_dahai(),
            "Fallback away from 'reach' MUST clear v2_pending_riichi_dahai!"
        );
        assert_eq!(
            sess.debug_v2_ring_steps(),
            ring_steps_before,
            "evaluate_v2_custom_mask must reuse cached v2_last_output without advancing v2_ring!"
        );
    }
}
