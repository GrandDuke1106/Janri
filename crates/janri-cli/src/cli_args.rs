use crate::bot::CliSearchTuningArgs;
use crate::review::ReviewFormat;
use anyhow::{Context, Result, bail};
use clap::{Args, Parser, Subcommand};
use janri_arena::RulesetMixConfig;
use janri_core::{GameVerifyStatus, RulesetConfig, open_mjai_reader, verify_mjai_stream};
use janri_nn::ModelGeneration;
use rayon::prelude::*;
use std::fs;
use std::path::{Path, PathBuf};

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
    /// Comma-separated CUDA device IDs (e.g. `0,1` or `0,1,2,3`) for local multi-GPU sharded evaluation.
    #[arg(long)]
    pub cuda_devices: Option<String>,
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
    /// Input `.zip` archives, `.mjson(.gz)` files, or directories (e.g. `data/tenhou_logs`).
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
    /// Whole-kyoku sequences per GPU micro-batch forward/backward (`16` default; lower if VRAM is tight).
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
    /// Minimum QRE temperature `\alpha` sampled log-uniformly per kyoku (`0.0010` default).
    #[arg(long, default_value_t = 0.0010)]
    pub alpha_min: f32,
    /// Maximum QRE temperature `\alpha` sampled log-uniformly per kyoku (`0.0030` default).
    #[arg(long, default_value_t = 0.0030)]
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
    /// Comma-separated CUDA device IDs (e.g. `0,1` for local multi-GPU data-parallel sequence SL).
    #[arg(long)]
    pub cuda_devices: Option<String>,
    #[arg(long)]
    pub bf16: bool,
    #[arg(long)]
    pub save_bf16: bool,
    /// Strip `ftt.q_oracle.*` on exported output (leave false so `Q_oracle` transfers into `train-v2-vrpo`).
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
    /// Number of frozen-Actor Critic warmup epochs (`48` default; `0` when `--tiny-smoke`).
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
    /// Number of globally shuffled Actor macro-steps per epoch (`4` default in v3).
    #[arg(long, default_value_t = 4)]
    pub actor_macro_steps: usize,
    /// Number of globally shuffled Critic macro-steps per pass (`16` default in v3).
    #[arg(long, default_value_t = 16)]
    pub critic_macro_steps: usize,
    /// Number of whole-kyoku sequences packed per GPU micro-batch (`16` default).
    #[arg(long, default_value_t = 16)]
    pub microbatch_kyokus: usize,
    /// Actor optimization passes over Step 1 on-policy advantages (`1` default per `FTT` Appendix C).
    #[arg(long, default_value_t = 1)]
    pub ppo_epochs: usize,
    /// Minimum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0010` default).
    #[arg(long, default_value_t = 0.0010)]
    pub alpha_min: f32,
    /// Maximum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0030` default).
    #[arg(long, default_value_t = 0.0030)]
    pub alpha_max: f32,
    /// Fixed cross-kyoku scoreboard bootstrap parameter `\lambda_{kyoku}` (`1.0` default).
    #[arg(long, default_value_t = 1.0)]
    pub lambda_kyoku: f32,
    #[arg(long, default_value_t = 1.0)]
    pub gamma: f32,
    #[arg(long, default_value_t = 0.99)]
    pub gae_lambda: f32,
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
    /// Train 3-player Sanma `Janri v2` (`$S_2$` symmetry, `682: KITA` `+2.5` cross-mode transfer from 4P `--init-weights`).
    #[arg(long)]
    pub sanma: bool,
    /// Base Actor learning rate (`1.5e-4` default for both Actor `Muon` & `AdamW`).
    #[arg(long, visible_aliases = ["muon-lr", "lr-actor", "lr-policy"], default_value_t = 1.5e-4)]
    pub actor_lr: f32,
    /// Base Critic learning rate (`2.5e-4` default for both Critic `Muon` & `AdamW`).
    #[arg(long, visible_aliases = ["muon-critic-lr", "lr-critic"], default_value_t = 2.5e-4)]
    pub critic_lr: f32,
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
    /// Optional fixed baseline V2 examiner `.safetensors` placed in `OpponentLeague`.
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
    /// Comma-separated CUDA device IDs (e.g. `0,1` for local multi-GPU data-parallel VRPO).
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
    /// Strip training-only `ftt.q_oracle.*` tensors when exporting `--output` (enabled by default unless `--keep-oracle-critic` is passed).
    #[arg(long, conflicts_with = "keep_oracle_critic")]
    pub strip_oracle_critic: bool,
    /// Retain training-only `ftt.q_oracle.*` tensors in the final `--output` checkpoint.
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
    /// Optional comma-separated rulesets for periodic duplicate evaluation, with optional `:WALL_SETS` per item (e.g. `tenhou-hanchan:2500,riichi-dev-openskill:1000,m-league:500,mahjong-soul:500`).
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
    /// Max Hanchans per pass cached in RAM as materialized learner-seat kyokus (`0` = streaming).
    #[arg(long, default_value_t = 256)]
    pub materialize_cache_max_games: usize,
    /// Skip gradient checkpointing when `B * T <= max_uncheckpointed_bt` (`0` = always checkpoint).
    #[arg(long, default_value_t = 480)]
    pub max_uncheckpointed_bt: usize,
    /// Force gradient checkpointing on every V2 microbatch (sets `max_uncheckpointed_bt = 0`).
    #[arg(long)]
    pub force_grad_checkpoint: bool,
    /// Verify non-Actor tensor SHA-256 invariance across Step 1 Actor updates each epoch.
    #[arg(long)]
    pub verify_epoch_state_locks: bool,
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
    /// Physically strip training-only `ftt.q_oracle.*` tensors from `--output` (enabled by default unless `--keep-oracle-critic` is passed).
    #[arg(long, conflicts_with = "keep_oracle_critic")]
    pub strip_oracle_critic: bool,
    /// Retain training-only `ftt.q_oracle.*` tensors in `--output` instead of stripping them by default.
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
    /// Comma-separated CUDA device IDs (e.g. `0,1` or `0,1,2,3`) for local multi-GPU sharded soup evaluation.
    #[arg(long)]
    pub cuda_devices: Option<String>,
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
    /// Initialize compact `tiny_smoke` architecture (`d_model=64, layers=2`) instead of full production size.
    #[arg(long)]
    pub tiny_smoke: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Export tensors in `BF16` dtype instead of `F32`.
    #[arg(long)]
    pub bf16: bool,
    /// Strip `Q_oracle` critic tensors on export (`Janri v2` pure inference checkpoint).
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
        "mahjong-soul-sanma-marudori" | "majsoul-sanma-marudori" => {
            Ok(RulesetConfig::mahjong_soul_sanma_marudori())
        }
        _ => bail!(
            "unknown ruleset '{s}': expected 4P (`tenhou-hanchan`, `tenhou-tonpu`, `mahjong-soul`, `mahjong-soul-tournament`, `riichi-dev-openskill`, `m-league`) or 3P Sanma (`tenhou-sanma-hanchan`, `tenhou-sanma-tonpu`, `majsoul-sanma`, `majsoul-sanma-marudori`, `sanma-openskill`, `sanma-marudori`)"
        ),
    }
}

pub(crate) fn parse_generation_name(s: &str) -> Result<ModelGeneration> {
    match s.trim().to_ascii_lowercase().as_str() {
        "v1" | "1" | "janri-v1" => Ok(ModelGeneration::V1),
        "v2" | "2" | "janri-v2" => Ok(ModelGeneration::V2),
        _ => bail!("unknown model generation '{s}': expected `v1` or `v2`"),
    }
}

pub(crate) fn effective_use_cuda(requested_cuda: bool) -> bool {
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

pub(crate) fn configure_rayon_threads(threads: Option<usize>) {
    let mut builder = rayon::ThreadPoolBuilder::new().stack_size(WORKER_STACK_SIZE_BYTES);
    if let Some(n) = threads
        && n > 0
    {
        builder = builder.num_threads(n);
    }
    let _ = builder.build_global();
}

pub(crate) fn parse_ruleset_mix(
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

pub(crate) fn verify_flat_directory_fallback(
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
