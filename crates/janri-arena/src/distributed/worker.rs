//! True hot-pluggable WebSocket (`ws://` & `wss://`) distributed multi-GPU Worker pool
//! for online self-play (`train-v2-rnad`, `train-v1-ppo`) and 4-seat symmetric duplicate
//! evaluation (`eval-duplicate`, `soup`, periodic evaluation, and `R-NaD` Magnet gates).
//!
//! Key architectural guarantees:
//! - **Zero external dependencies beyond workspace crates**: Built directly on `tungstenite`
//!   (`ws://` + `rustls` `wss://` for TLS reverse-proxy WAN workers) and `flate2`.
//! - **2 MiB chunked weight streaming + 16-bit byte-plane `XOR` delta + local disk/RAM cache**:
//!   Streams `.safetensors` in `2 MiB` binary WebSocket frames (bypassing single-frame proxy limits),
//!   encodes transient updates as lossless `BF16` High/Low Byte-Plane `XOR` deltas, and caches
//!   immutable league / anchor checkpoints by `SHA-256` content hash in `.janri_worker_cache` so each
//!   historical snapshot is downloaded at most once.
//! - **Compact lossless `FP32` replay packets (`0` Master GPU forward passes)**: Self-play workers
//!   transmit `flate2`-compressed action sequences (`~6-8 KB/game`) plus lossless `FP32` learner
//!   step scalars (`behavior_log_prob`, `v_public_pred`, `v_oracle_pred`, `post_kyoku_table_v_dp`,
//!   and legal-mask `ref_log_probs`). Master multi-core CPU replays the state machine in milliseconds
//!   to reconstruct bit-exact [`StepRecord`]s without touching Master GPU inference.
//! - **Rolling concurrency + `max_lag <= worker_sync_every` zero tail latency + hot-unplug recovery**:
//!   Workers maintain a `--num-envs` rolling table pool with asynchronous low-watermark lease
//!   prefetching. In-flight self-play tables roll seamlessly across up to `worker_sync_every` epochs
//!   (invalidated strictly at Warmup-Unfreeze and Magnet-Promotion generation boundaries), while
//!   disconnected or timed-out workers automatically return uncompleted deterministic seeds back to
//!   the Coordinator queue.

use crate::batcher::BatchClient;
use crate::duplicate::{
    ActiveDuplicateTable, DuplicateConfig, PendingDupDecision, SingleDuplicateGameResult,
    advance_duplicate_table_to_neural, forward_dup_chunked, init_duplicate_table,
    play_duplicate_game, play_duplicate_v2_or_crossgen_indices,
};
use crate::league::LeagueSamplingSpec;
use crate::runner::{
    ActiveSelfPlayTable, CompactLearnerStep, CompactSelfPlayGame, SelfPlayConfig,
    eval_centered_table_values_4seat, forward_engine_chunked, init_self_play_table_from_spec,
    sample_policy_action,
};
use crate::v2_runner::{
    ActiveV2RolloutSlot, CompactV2SelfPlayGame, MAX_CONCURRENT_V2_SELF_PLAY_TABLES,
    V2MultiEngineRingPool, V2SelfPlayConfig, step_active_v2_rollout_slots,
};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Receiver, Sender, unbounded};
use janri_core::{Action, DecisionPhase, LegalActionMask, NUM_ACTIONS, RankWeights};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, JanriWeights, ModelGeneration,
    SafetensorsDtype,
};
use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs, TABLE_OBS_DIM, encode_table_obs};
use parking_lot::RwLock;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs;
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tungstenite::client::IntoClientRequest;
use tungstenite::http::{HeaderValue, StatusCode};
use tungstenite::stream::MaybeTlsStream;
use tungstenite::{Error as WsError, Message, WebSocket};

use super::coord_dup::flush_dist_dup_aivat;
use super::crypto_delta::*;
use super::wire::*;
use super::{
    DISTRIBUTED_PROTOCOL_VERSION, FatalWorkerAuthError, GOLDEN_GAMMA, WORKER_THREAD_STACK_BYTES,
};

/// Configuration for [`run_worker`] (`janri worker`).
#[derive(Clone, Debug)]
pub struct WorkerClientConfig {
    pub connect_url: String,
    pub auth_token: Option<String>,
    pub worker_name: String,
    pub use_cuda: bool,
    pub cuda_device: usize,
    pub use_bf16: bool,
    /// Rolling concurrent self-play / duplicate tables maintained locally (`256` default).
    pub num_envs: usize,
    /// Directory caching immutable league / anchor checkpoints (`SHA-256` keyed).
    pub cache_dir: PathBuf,
    /// Optional cap on reconnect sessions (`None` = auto-reconnect indefinitely).
    pub max_sessions: Option<usize>,
    /// External cancellation flag (allows clean shutdown or simulated hot-unplug in tests).
    pub stop_flag: Arc<AtomicBool>,
}

impl Default for WorkerClientConfig {
    fn default() -> Self {
        Self {
            connect_url: "ws://127.0.0.1:7878".to_string(),
            auth_token: None,
            worker_name: "janri-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 256,
            cache_dir: PathBuf::from(".janri_worker_cache"),
            max_sessions: None,
            stop_flag: Arc::new(AtomicBool::new(false)),
        }
    }
}

struct WorkerModelCache {
    cache_dir: PathBuf,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
    wire_dtype: SafetensorsDtype,
    /// In-RAM / in-VRAM loaded engines (`model_key -> (Arc<InferenceEngine>, is_disk_cached)`).
    engines: HashMap<String, (Arc<InferenceEngine>, bool)>,
    /// Most recently received transient primary model (`cache_on_disk == false`) `(model_key, raw_safetensors_bytes)`.
    transient_base: Option<(String, Arc<Vec<u8>>)>,
    /// Latest raw `.safetensors` bytes indexed by `tensor_data_section.len()` (`<= 2` entries:
    /// `has_oracle_critic = true` and `has_oracle_critic = false`, ~100 MiB total RAM).
    bases_by_data_len: HashMap<usize, (String, Arc<Vec<u8>>)>,
}

impl WorkerModelCache {
    fn new(cache_dir: PathBuf, use_cuda: bool, cuda_device: usize, use_bf16: bool) -> Self {
        Self {
            cache_dir,
            use_cuda,
            cuda_device,
            use_bf16,
            wire_dtype: if use_bf16 {
                SafetensorsDtype::BF16
            } else {
                SafetensorsDtype::F32
            },
            engines: HashMap::new(),
            transient_base: None,
            bases_by_data_len: HashMap::new(),
        }
    }

    fn set_wire_bf16(&mut self, wire_bf16: bool) {
        let dt = if wire_bf16 {
            SafetensorsDtype::BF16
        } else {
            SafetensorsDtype::F32
        };
        if self.wire_dtype != dt {
            self.wire_dtype = dt;
            self.transient_base = None;
            self.bases_by_data_len.clear();
        }
    }

    fn clear_xor_bases(&mut self) {
        self.transient_base = None;
        self.bases_by_data_len.clear();
    }

    fn candidate_base_keys(&self) -> (Option<String>, Vec<String>) {
        let primary = self.transient_base.as_ref().map(|(k, _)| k.clone());
        let mut all = Vec::with_capacity(self.bases_by_data_len.len() + 1);
        if let Some(ref pk) = primary {
            all.push(pk.clone());
        }
        for (k, _) in self.bases_by_data_len.values() {
            if !all.contains(k) {
                all.push(k.clone());
            }
        }
        (primary, all)
    }

    fn lookup_base_bytes(&self, base_key: &str) -> Option<&[u8]> {
        if let Some((ref k, ref b)) = self.transient_base
            && k == base_key
        {
            return Some(b.as_slice());
        }
        for (k, b) in self.bases_by_data_len.values() {
            if k == base_key {
                return Some(b.as_slice());
            }
        }
        None
    }

    fn disk_path(&self, model_key: &str) -> PathBuf {
        let safe: String = model_key
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        self.cache_dir.join(format!("{safe}.safetensors.gz"))
    }

    fn get_or_try_load_disk(&mut self, model_key: &str) -> Option<Arc<InferenceEngine>> {
        if let Some((eng, _)) = self.engines.get(model_key) {
            return Some(Arc::clone(eng));
        }
        let path = self.disk_path(model_key);
        if path.is_file()
            && let Ok(gz_bytes) = fs::read(&path)
            && let Ok(st_bytes) = gzip_decompress(&gz_bytes)
            && let Ok(weights) = JanriWeights::load_safetensors_from_bytes(&st_bytes)
            && let Ok(eng) = InferenceEngine::from_weights_on_device(
                weights,
                self.use_cuda,
                self.cuda_device,
                self.use_bf16,
            )
        {
            if let Ok((_, data_sec)) = split_safetensors_header_and_data(&st_bytes) {
                let dlen = data_sec.len();
                self.bases_by_data_len
                    .entry(dlen)
                    .or_insert_with(|| (model_key.to_string(), Arc::new(st_bytes)));
            }
            let arc = Arc::new(eng);
            self.engines
                .insert(model_key.to_string(), (Arc::clone(&arc), true));
            return Some(arc);
        }
        None
    }

    fn insert_downloaded(
        &mut self,
        model_key: String,
        cache_on_disk: bool,
        is_xor_delta: bool,
        payload_gz: &[u8],
    ) -> Result<Arc<InferenceEngine>> {
        let st_bytes = if is_xor_delta {
            decode_safetensors_xor_delta_gz(payload_gz, |bk| self.lookup_base_bytes(bk))?
        } else {
            gzip_decompress(payload_gz)?
        };
        let weights = JanriWeights::load_safetensors_from_bytes(&st_bytes)?;
        let actual_key = hash_janri_weights(&weights, self.wire_dtype);
        if actual_key != model_key {
            bail!(
                "downloaded model canonical hash mismatch (is_xor_delta={is_xor_delta}): got {actual_key}, expected {model_key}"
            );
        }

        let (_, data_sec) = split_safetensors_header_and_data(&st_bytes)?;
        let data_len = data_sec.len();
        let st_arc = Arc::new(st_bytes);
        if !cache_on_disk {
            self.transient_base = Some((model_key.clone(), Arc::clone(&st_arc)));
        }
        self.bases_by_data_len
            .insert(data_len, (model_key.clone(), Arc::clone(&st_arc)));

        if self.use_cuda {
            eprintln!(
                "[janri-worker] synced model {}.. ({}, {:.2} MiB wire -> {:.2} MiB safetensors)",
                &model_key[..model_key.len().min(12)],
                if is_xor_delta { "XOR-delta" } else { "full" },
                (payload_gz.len() as f64) / (1024.0 * 1024.0),
                (st_arc.len() as f64) / (1024.0 * 1024.0),
            );
        }

        if cache_on_disk {
            let _ = fs::create_dir_all(&self.cache_dir);
            let dst = self.disk_path(&model_key);
            let tmp = self.cache_dir.join(format!(
                ".tmp_{}_{}.gz",
                std::process::id(),
                &model_key[..model_key.len().min(16)]
            ));
            let disk_gz_cow: std::borrow::Cow<'_, [u8]> = if is_xor_delta {
                std::borrow::Cow::Owned(gzip_compress_fast(&st_arc)?)
            } else {
                std::borrow::Cow::Borrowed(payload_gz)
            };
            if fs::write(&tmp, &*disk_gz_cow).is_ok() {
                let _ = fs::rename(&tmp, &dst);
            }
            self.cap_disk_cache_files(48);
        }
        let eng = Arc::new(InferenceEngine::from_weights_on_device(
            weights,
            self.use_cuda,
            self.cuda_device,
            self.use_bf16,
        )?);
        self.engines
            .insert(model_key, (Arc::clone(&eng), cache_on_disk));
        Ok(eng)
    }

    /// Promote an already-resident RAM/VRAM model (such as a `challenger` just evaluated in `DuplicateEval`
    /// that subsequently entered `OpponentLeague` or became `Magnet`) to disk-backed immutable status
    /// so `retain_active_and_cap_ram` Never evicts it without a `.safetensors.gz` disk backup.
    fn promote_immutable_to_disk(&mut self, model_key: &str) {
        let needs_disk_write = match self.engines.get_mut(model_key) {
            Some((_, disk_cached)) if !*disk_cached => {
                *disk_cached = true;
                !self.disk_path(model_key).is_file()
            }
            _ => false,
        };
        if needs_disk_write {
            let raw_opt: Option<Vec<u8>> = self
                .lookup_base_bytes(model_key)
                .map(|b| b.to_vec())
                .or_else(|| {
                    self.engines.get(model_key).and_then(|(eng, _)| {
                        eng.export_weights()
                            .to_safetensors_bytes(self.wire_dtype, false)
                            .ok()
                    })
                });
            if let Some(raw_st) = raw_opt
                && let Ok(gz) = gzip_compress_fast(&raw_st)
            {
                let _ = fs::create_dir_all(&self.cache_dir);
                let dst = self.disk_path(model_key);
                let tmp = self.cache_dir.join(format!(
                    ".tmp_prom_{}_{}.gz",
                    std::process::id(),
                    &model_key[..model_key.len().min(16)]
                ));
                if fs::write(&tmp, &gz).is_ok() {
                    let _ = fs::rename(&tmp, &dst);
                }
                self.cap_disk_cache_files(48);
            }
        }
    }

    /// Prune transient (`!cache_on_disk`) models not referenced by `retain_keys`, and cap total in-VRAM
    /// cached models so Worker VRAM remains strictly bounded (`< 2.5 GiB`) across multi-thousand-epoch runs.
    fn retain_active_and_cap_ram(&mut self, retain_keys: &HashSet<String>) {
        for (k, (eng, _)) in &self.engines {
            if !retain_keys.contains(k) {
                eng.v2_pool_clear();
            }
        }
        self.engines
            .retain(|k, (_, disk_cached)| *disk_cached || retain_keys.contains(k));
        while self.engines.len() > 6 {
            let Some(evict_key) = self
                .engines
                .keys()
                .find(|k| !retain_keys.contains(*k))
                .cloned()
            else {
                break;
            };
            if let Some((ev_eng, _)) = self.engines.remove(&evict_key) {
                ev_eng.v2_pool_clear();
            }
        }
    }

    fn cap_disk_cache_files(&self, max_files: usize) {
        let Ok(rd) = fs::read_dir(&self.cache_dir) else {
            return;
        };
        let mut files: Vec<(PathBuf, std::time::SystemTime)> = rd
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.extension().and_then(|s| s.to_str()) == Some("gz") {
                    let mtime = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    Some((p, mtime))
                } else {
                    None
                }
            })
            .collect();
        if files.len() > max_files {
            files.sort_by_key(|(_, t)| *t);
            let remove_n = files.len() - max_files;
            for (p, _) in files.into_iter().take(remove_n) {
                let _ = fs::remove_file(p);
            }
        }
    }
}

#[derive(Clone)]
struct ReadySelfPlaySpec {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    max_epoch_lag: u64,
    sp_cfg: SelfPlayConfig,
    learner_eng: Arc<InferenceEngine>,
    ref_anchor_eng: Option<Arc<InferenceEngine>>,
    league_spec: Option<LeagueSamplingSpec>,
    opp_engines: Vec<Option<Arc<InferenceEngine>>>,
}

#[derive(Clone)]
struct ReadyV2SelfPlaySpec {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    max_epoch_lag: u64,
    v2_sp_cfg: V2SelfPlayConfig,
    learner_eng: Arc<InferenceEngine>,
    league_spec: Option<LeagueSamplingSpec>,
    opp_engines: Vec<Option<Arc<InferenceEngine>>>,
}

#[derive(Clone)]
struct ReadyDuplicateSpec {
    job_id: u64,
    dup_cfg: DuplicateConfig,
    challenger_eng: Arc<InferenceEngine>,
    anchor_eng: Arc<InferenceEngine>,
}

enum ComputeJobCmd {
    Idle,
    ActivateSelfPlay(ReadySelfPlaySpec),
    ActivateV2SelfPlay(ReadyV2SelfPlaySpec),
    ActivateDuplicate(ReadyDuplicateSpec),
    GrantSelfPlay {
        job_id: u64,
        epoch_rev: u64,
        generation_id: u64,
        lease_id: u64,
        seeds: Vec<u32>,
    },
    GrantDuplicate {
        job_id: u64,
        lease_id: u64,
        wall_sets: Vec<u32>,
    },
    RevokeLeases(Vec<u64>),
    Shutdown,
}

enum ComputeResultMsg {
    NeedMoreLeases {
        job_id: u64,
        max_items: usize,
    },
    SelfPlayGames(Vec<CompactSelfPlayGame>),
    V2SelfPlayGames(Vec<CompactV2SelfPlayGame>),
    DuplicateWallSets {
        job_id: u64,
        lease_id: u64,
        items: Vec<(u32, Vec<SingleDuplicateGameResult>)>,
    },
    Status {
        active_tables: usize,
        completed_games: u64,
    },
}

struct PartialWeightDownload {
    cache_on_disk: bool,
    is_xor_delta: bool,
    total_chunks: u32,
    received_chunks: u32,
    chunks: Vec<Option<Vec<u8>>>,
}

fn set_maybe_tls_read_timeout(
    ws: &WebSocket<MaybeTlsStream<TcpStream>>,
    timeout: Option<Duration>,
) {
    match ws.get_ref() {
        MaybeTlsStream::Plain(s) => {
            let _ = s.set_nodelay(true);
            let _ = s.set_read_timeout(timeout);
        }
        MaybeTlsStream::Rustls(tls) => {
            let _ = tls.sock.set_nodelay(true);
            let _ = tls.sock.set_read_timeout(timeout);
        }
        _ => {}
    }
}

/// Reliable outbound WebSocket send over `ws://` & `rustls` `wss://`:
/// Temporarily widens the underlying `TcpStream` read timeout (preventing the 15ms poll timeout
/// from aborting `rustls::StreamOwned::complete_io` during TLS write backpressure) and flushes
/// `tungstenite`'s queued frame buffer across transient `WouldBlock / TimedOut` conditions.
fn ws_send_worker(ws: &mut WebSocket<MaybeTlsStream<TcpStream>>, msg: Message) -> Result<()> {
    set_maybe_tls_read_timeout(ws, Some(Duration::from_secs(45)));
    let mut res = ws.send(msg);
    let deadline = Instant::now() + Duration::from_secs(45);
    while let Err(WsError::Io(ref io_err)) = res {
        if matches!(
            io_err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        ) && Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(2));
            res = ws.flush();
        } else {
            break;
        }
    }
    set_maybe_tls_read_timeout(ws, Some(Duration::from_millis(15)));
    res.map_err(Into::into)
}

fn required_model_keys_for_job(job: &ActiveJobSpec) -> Vec<String> {
    let mut keys = Vec::new();
    match job {
        ActiveJobSpec::Idle => {}
        ActiveJobSpec::SelfPlay {
            learner_key,
            ref_anchor_key,
            league_spec,
            ..
        } => {
            keys.push(learner_key.clone());
            if let Some(rk) = ref_anchor_key
                && !keys.contains(rk)
            {
                keys.push(rk.clone());
            }
            if let Some(spec) = league_spec {
                for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter()) {
                    if prob > 0.0 && !keys.contains(hk) {
                        keys.push(hk.clone());
                    }
                }
            }
        }
        ActiveJobSpec::V2SelfPlay {
            learner_key,
            league_spec,
            ..
        } => {
            keys.push(learner_key.clone());
            if let Some(spec) = league_spec {
                for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter()) {
                    if prob > 0.0 && !keys.contains(hk) {
                        keys.push(hk.clone());
                    }
                }
            }
        }
        ActiveJobSpec::DuplicateEval {
            challenger_key,
            anchor_key,
            ..
        } => {
            keys.push(challenger_key.clone());
            if anchor_key != challenger_key {
                keys.push(anchor_key.clone());
            }
        }
    }
    keys
}

/// Connect to a `WorkerCoordinator` over `ws://` or `wss://` (with automatic exponential-backoff
/// reconnect unless `max_sessions` or `stop_flag` terminates execution) and execute GPU/CPU rollouts.
pub fn run_worker(cfg: WorkerClientConfig) -> Result<()> {
    let model_cache = Arc::new(RwLock::new(WorkerModelCache::new(
        cfg.cache_dir.clone(),
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )));

    let device_info = if cfg.use_cuda {
        format!(
            "CUDA:{} ({})",
            cfg.cuda_device,
            if cfg.use_bf16 { "BF16" } else { "FP32" }
        )
    } else {
        "CPU (FP32)".to_string()
    };

    let (cmd_tx, cmd_rx) = unbounded::<ComputeJobCmd>();
    let (res_tx, res_rx) = unbounded::<ComputeResultMsg>();
    let compute_stop = Arc::clone(&cfg.stop_flag);
    let worker_num_envs = cfg.num_envs.max(1);

    // Persistent GPU/CPU rollout thread survives transient WebSocket / tunnel reconnects so
    // in-flight Hanchan tables keep advancing on GPU with 0 lost compute
    let compute_thread = thread::Builder::new()
        .name("janri-worker-compute".to_string())
        .stack_size(WORKER_THREAD_STACK_BYTES)
        .spawn(move || {
            run_worker_compute_loop(worker_num_envs, cmd_rx, res_tx, compute_stop);
        })
        .context("failed to spawn janri-worker-compute thread")?;

    let worker_instance_id = rand::random::<u64>() | 1;
    let mut pending_outbound_frames: VecDeque<Vec<u8>> = VecDeque::new();
    let mut sessions_run = 0usize;
    let mut backoff_ms = 250u64;
    let mut fatal_err: Option<anyhow::Error> = None;

    while !cfg.stop_flag.load(Ordering::Relaxed) {
        if let Some(max_s) = cfg.max_sessions
            && sessions_run >= max_s
        {
            break;
        }
        sessions_run += 1;

        match run_single_worker_session(
            &cfg,
            &device_info,
            worker_instance_id,
            &model_cache,
            &cmd_tx,
            &res_rx,
            &mut pending_outbound_frames,
        ) {
            Ok(()) => {
                backoff_ms = 250;
            }
            Err(err) => {
                if cfg.stop_flag.load(Ordering::Relaxed) {
                    break;
                }
                if err.downcast_ref::<FatalWorkerAuthError>().is_some() {
                    fatal_err = Some(err);
                    break;
                }
                if cfg.max_sessions.is_some_and(|m| sessions_run >= m) {
                    fatal_err = Some(err);
                    break;
                }
                eprintln!(
                    "[janri-worker] session disconnected ({err:#}); reconnecting in {backoff_ms}ms (GPU tables still running)..."
                );
            }
        }

        if cfg.stop_flag.load(Ordering::Relaxed)
            || cfg.max_sessions.is_some_and(|m| sessions_run >= m)
        {
            break;
        }
        let sleep_until = Instant::now() + Duration::from_millis(backoff_ms);
        while Instant::now() < sleep_until && !cfg.stop_flag.load(Ordering::Relaxed) {
            thread::sleep(Duration::from_millis(25));
        }
        backoff_ms = (backoff_ms * 2).min(10_000);
    }

    let _ = cmd_tx.send(ComputeJobCmd::Shutdown);
    let _ = compute_thread.join();
    if let Some(err) = fatal_err {
        return Err(err);
    }
    Ok(())
}

fn flush_pending_worker_frames(
    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>,
    pending_outbound_frames: &mut VecDeque<Vec<u8>>,
) -> Result<()> {
    while let Some(front) = pending_outbound_frames.front() {
        let msg = Message::Binary(front.clone().into());
        ws_send_worker(ws, msg)?;
        pending_outbound_frames.pop_front();
    }
    Ok(())
}

fn enqueue_pending_worker_frame(pending_outbound_frames: &mut VecDeque<Vec<u8>>, frame: Vec<u8>) {
    const MAX_PENDING_OUTBOUND_FRAMES: usize = 1024;
    if pending_outbound_frames.len() >= MAX_PENDING_OUTBOUND_FRAMES {
        pending_outbound_frames.pop_front();
    }
    pending_outbound_frames.push_back(frame);
}

fn run_single_worker_session(
    cfg: &WorkerClientConfig,
    device_info: &str,
    worker_instance_id: u64,
    model_cache: &Arc<RwLock<WorkerModelCache>>,
    cmd_tx: &Sender<ComputeJobCmd>,
    res_rx: &Receiver<ComputeResultMsg>,
    pending_outbound_frames: &mut VecDeque<Vec<u8>>,
) -> Result<()> {
    let mut req = cfg
        .connect_url
        .as_str()
        .into_client_request()
        .with_context(|| format!("invalid WebSocket URL '{}'", cfg.connect_url))?;
    if let Some(ref tok) = cfg.auth_token
        && !tok.trim().is_empty()
    {
        let clean = tok
            .trim()
            .strip_prefix("Bearer ")
            .unwrap_or(tok.trim())
            .trim();
        if let Ok(hv) = HeaderValue::from_str(&format!("Bearer {clean}")) {
            req.headers_mut().insert("Authorization", hv);
        }
    }

    let (mut ws, _resp) = match tungstenite::connect(req) {
        Ok(pair) => pair,
        Err(WsError::Http(resp)) if resp.status() == StatusCode::UNAUTHORIZED => {
            return Err(anyhow::Error::new(FatalWorkerAuthError(
                "authentication rejected (HTTP 401 Unauthorized)".to_string(),
            )));
        }
        Err(e) => {
            return Err(e).with_context(|| format!("failed connecting to {}", cfg.connect_url));
        }
    };
    set_maybe_tls_read_timeout(&ws, Some(Duration::from_secs(10)));

    let hello = WorkerToCoordMsg::Hello {
        protocol_version: DISTRIBUTED_PROTOCOL_VERSION,
        token: cfg.auth_token.clone().unwrap_or_default(),
        worker_name: cfg.worker_name.clone(),
        device_info: device_info.to_string(),
        num_envs: cfg.num_envs.max(1),
        instance_id: worker_instance_id,
    };
    ws.send(Message::Text(serde_json::to_string(&hello)?.into()))?;

    let welcome = ws.read().context("failed reading Coordinator Welcome")?;
    match welcome {
        Message::Text(txt) => match serde_json::from_str::<CoordToWorkerMsg>(txt.as_ref())? {
            CoordToWorkerMsg::Welcome {
                worker_id,
                wire_bf16,
                revoked_lease_ids,
            } => {
                model_cache.write().set_wire_bf16(wire_bf16);
                if !revoked_lease_ids.is_empty() {
                    let _ = cmd_tx.send(ComputeJobCmd::RevokeLeases(revoked_lease_ids));
                }
                eprintln!(
                    "[janri-worker] connected to {} as worker #{worker_id} ({device_info}, num_envs={}, wire_bf16={wire_bf16})",
                    cfg.connect_url,
                    cfg.num_envs.max(1)
                );
            }
            CoordToWorkerMsg::Reject { reason } => {
                return Err(anyhow::Error::new(FatalWorkerAuthError(format!(
                    "coordinator rejected worker: {reason}"
                ))));
            }
            other => bail!("unexpected handshake message from coordinator: {other:?}"),
        },
        other => bail!("unexpected non-text handshake frame: {other:?}"),
    }

    set_maybe_tls_read_timeout(&ws, Some(Duration::from_millis(15)));

    // Immediately retransmit any completed result frames whose `ws_send_worker` failed on the
    // previous dropped WebSocket connection (`sp_completed_keys` & `dup_completed` deduplicate).
    flush_pending_worker_frames(&mut ws, pending_outbound_frames)?;

    let mut pending_job: Option<ActiveJobSpec> = None;
    let mut prev_epoch_retain_keys: Vec<String> = Vec::new();
    let mut last_sp_retain_keys: Vec<String> = Vec::new();
    let mut active_job_id: u64 = 0;
    let mut lease_in_flight = false;
    let mut lease_retry_after: Option<Instant> = None;
    let mut downloads: HashMap<String, PartialWeightDownload> = HashMap::new();
    let mut requested_models: HashSet<String> = HashSet::new();

    let mut last_heartbeat = Instant::now();
    let mut latest_active_tables = 0usize;
    let mut latest_completed_games = 0u64;

    let try_activate_pending_job = |pending_job: &mut Option<ActiveJobSpec>,
                                    prev_retain: &mut Vec<String>,
                                    last_sp_retain: &mut Vec<String>,
                                    active_job_id: &mut u64,
                                    lease_in_flight: &mut bool,
                                    lease_retry_after: &mut Option<Instant>,
                                    requested_models: &mut HashSet<String>,
                                    ws: &mut WebSocket<MaybeTlsStream<TcpStream>>|
     -> Result<()> {
        let Some(job) = pending_job.as_ref() else {
            return Ok(());
        };
        let req_keys = required_model_keys_for_job(job);
        let mut missing = Vec::new();
        let (base_model_key, base_model_keys) = {
            let mut cache = model_cache.write();
            for k in &req_keys {
                if cache.get_or_try_load_disk(k).is_none() {
                    missing.push(k.clone());
                }
            }
            cache.candidate_base_keys()
        };
        if !missing.is_empty() {
            if requested_models.is_empty() {
                let next_k = missing.into_iter().next().unwrap();
                requested_models.insert(next_k.clone());
                let fetch = WorkerToCoordMsg::FetchModel {
                    model_key: next_k,
                    base_model_key,
                    base_model_keys,
                };
                ws_send_worker(ws, Message::Text(serde_json::to_string(&fetch)?.into()))?;
            }
            return Ok(());
        }

        // All required models for `job` are loaded in RAM/VRAM. Activate immediately on compute thread.
        let job_owned = pending_job.take().unwrap();
        let mut keep_set: HashSet<String> = prev_retain
            .iter()
            .chain(last_sp_retain.iter())
            .cloned()
            .collect();
        for k in &req_keys {
            keep_set.insert(k.clone());
        }
        if matches!(
            job_owned,
            ActiveJobSpec::SelfPlay { .. } | ActiveJobSpec::V2SelfPlay { .. }
        ) {
            *last_sp_retain = req_keys.clone();
        }
        *prev_retain = req_keys;

        match job_owned {
            ActiveJobSpec::Idle => {
                *active_job_id = 0;
                *lease_in_flight = false;
                *lease_retry_after = Some(Instant::now() + Duration::from_secs(3600));
                let _ = cmd_tx.send(ComputeJobCmd::Idle);
            }
            ActiveJobSpec::SelfPlay {
                job_id,
                epoch_rev,
                generation_id,
                max_epoch_lag,
                sp_cfg,
                learner_key,
                ref_anchor_key,
                league_spec,
            } => {
                let mut cache = model_cache.write();
                let learner_eng = cache
                    .get_or_try_load_disk(&learner_key)
                    .expect("verified learner_key loaded");
                let ref_anchor_eng = ref_anchor_key.as_ref().map(|rk| {
                    cache.promote_immutable_to_disk(rk);
                    cache
                        .get_or_try_load_disk(rk)
                        .expect("verified anchor loaded")
                });
                let mut opp_engines = Vec::new();
                if let Some(ref spec) = league_spec {
                    opp_engines.reserve(spec.entry_models.len());
                    for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter())
                    {
                        if prob > 0.0 {
                            cache.promote_immutable_to_disk(hk);
                            opp_engines.push(cache.get_or_try_load_disk(hk));
                        } else {
                            opp_engines.push(None);
                        }
                    }
                }
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateSelfPlay(ReadySelfPlaySpec {
                    job_id,
                    epoch_rev,
                    generation_id,
                    max_epoch_lag: max_epoch_lag.max(1),
                    sp_cfg,
                    learner_eng,
                    ref_anchor_eng,
                    league_spec,
                    opp_engines,
                }));
            }
            ActiveJobSpec::V2SelfPlay {
                job_id,
                epoch_rev,
                generation_id,
                max_epoch_lag,
                v2_sp_cfg,
                learner_key,
                league_spec,
            } => {
                let mut cache = model_cache.write();
                let learner_eng = cache
                    .get_or_try_load_disk(&learner_key)
                    .expect("verified V2 learner_key loaded");
                let mut opp_engines = Vec::new();
                if let Some(ref spec) = league_spec {
                    opp_engines.reserve(spec.entry_models.len());
                    for ((_, hk), &prob) in spec.entry_models.iter().zip(spec.sampling_probs.iter())
                    {
                        if prob > 0.0 {
                            cache.promote_immutable_to_disk(hk);
                            opp_engines.push(cache.get_or_try_load_disk(hk));
                        } else {
                            opp_engines.push(None);
                        }
                    }
                }
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateV2SelfPlay(ReadyV2SelfPlaySpec {
                    job_id,
                    epoch_rev,
                    generation_id,
                    max_epoch_lag: max_epoch_lag.max(1),
                    v2_sp_cfg,
                    learner_eng,
                    league_spec,
                    opp_engines,
                }));
            }
            ActiveJobSpec::DuplicateEval {
                job_id,
                dup_cfg,
                challenger_key,
                anchor_key,
            } => {
                let mut cache = model_cache.write();
                if anchor_key != challenger_key {
                    cache.promote_immutable_to_disk(&anchor_key);
                }
                let challenger_eng = cache
                    .get_or_try_load_disk(&challenger_key)
                    .expect("verified challenger_key loaded");
                let anchor_eng = cache
                    .get_or_try_load_disk(&anchor_key)
                    .expect("verified anchor_key loaded");
                cache.retain_active_and_cap_ram(&keep_set);
                drop(cache);

                *active_job_id = job_id;
                *lease_in_flight = false;
                *lease_retry_after = None;
                let _ = cmd_tx.send(ComputeJobCmd::ActivateDuplicate(ReadyDuplicateSpec {
                    job_id,
                    dup_cfg,
                    challenger_eng,
                    anchor_eng,
                }));
            }
        }
        Ok(())
    };

    let mut session_err: Option<anyhow::Error> = None;

    while !cfg.stop_flag.load(Ordering::Relaxed) {
        // 1. Drain completed trajectories / lease prefetch requests from compute thread
        while let Ok(rmsg) = res_rx.try_recv() {
            match rmsg {
                ComputeResultMsg::NeedMoreLeases { job_id, max_items } => {
                    let retry_ready = lease_retry_after.is_none_or(|t| Instant::now() >= t);
                    if job_id == active_job_id && !lease_in_flight && retry_ready {
                        lease_in_flight = true;
                        let req_msg = WorkerToCoordMsg::RequestLease { job_id, max_items };
                        if let Err(e) = ws_send_worker(
                            &mut ws,
                            Message::Text(serde_json::to_string(&req_msg)?.into()),
                        ) {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::SelfPlayGames(games) => {
                    if !games.is_empty() {
                        let frame = encode_self_play_batch_frame(&games)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::V2SelfPlayGames(games) => {
                    if !games.is_empty() {
                        let frame = encode_v2_self_play_batch_frame(&games)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::DuplicateWallSets {
                    job_id,
                    lease_id,
                    items,
                } => {
                    if !items.is_empty() {
                        let frame = encode_duplicate_batch_frame(job_id, lease_id, &items)?;
                        enqueue_pending_worker_frame(pending_outbound_frames, frame);
                        if let Err(e) =
                            flush_pending_worker_frames(&mut ws, pending_outbound_frames)
                        {
                            session_err = Some(e);
                            break;
                        }
                    }
                }
                ComputeResultMsg::Status {
                    active_tables,
                    completed_games,
                } => {
                    latest_active_tables = active_tables;
                    latest_completed_games = completed_games;
                }
            }
        }
        if session_err.is_some() {
            break;
        }

        // 2. Periodic heartbeat
        if last_heartbeat.elapsed() >= Duration::from_secs(8) {
            last_heartbeat = Instant::now();
            let hb = WorkerToCoordMsg::Heartbeat {
                active_tables: latest_active_tables,
                completed_games: latest_completed_games,
            };
            if let Err(e) =
                ws_send_worker(&mut ws, Message::Text(serde_json::to_string(&hb)?.into()))
            {
                session_err = Some(e);
                break;
            }
        }

        // 3. Read incoming Coordinator messages / WeightChunk binary frames
        match ws.read() {
            Ok(msg) => match msg {
                Message::Text(txt) => {
                    let cmsg: CoordToWorkerMsg = serde_json::from_str(txt.as_ref())?;
                    match cmsg {
                        CoordToWorkerMsg::JobUpdate { job } => {
                            requested_models.clear();
                            pending_job = Some(job);
                            try_activate_pending_job(
                                &mut pending_job,
                                &mut prev_epoch_retain_keys,
                                &mut last_sp_retain_keys,
                                &mut active_job_id,
                                &mut lease_in_flight,
                                &mut lease_retry_after,
                                &mut requested_models,
                                &mut ws,
                            )?;
                        }
                        CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev,
                            generation_id,
                            lease_id,
                            game_indices,
                        } => {
                            if job_id == active_job_id {
                                lease_in_flight = false;
                                if game_indices.is_empty() {
                                    lease_retry_after =
                                        Some(Instant::now() + Duration::from_millis(80));
                                } else {
                                    lease_retry_after = None;
                                    let _ = cmd_tx.send(ComputeJobCmd::GrantSelfPlay {
                                        job_id,
                                        epoch_rev,
                                        generation_id,
                                        lease_id,
                                        seeds: game_indices,
                                    });
                                }
                            }
                        }
                        CoordToWorkerMsg::LeaseGrantDuplicate {
                            job_id,
                            lease_id,
                            wall_set_indices,
                        } => {
                            if job_id == active_job_id {
                                lease_in_flight = false;
                                if wall_set_indices.is_empty() {
                                    lease_retry_after =
                                        Some(Instant::now() + Duration::from_millis(80));
                                } else {
                                    lease_retry_after = None;
                                    let _ = cmd_tx.send(ComputeJobCmd::GrantDuplicate {
                                        job_id,
                                        lease_id,
                                        wall_sets: wall_set_indices,
                                    });
                                }
                            }
                        }
                        CoordToWorkerMsg::ModelNotFound { model_key } => {
                            requested_models.remove(&model_key);
                            downloads.remove(&model_key);
                        }
                        CoordToWorkerMsg::Reject { reason } => {
                            return Err(anyhow::Error::new(FatalWorkerAuthError(format!(
                                "coordinator rejected worker: {reason}"
                            ))));
                        }
                        CoordToWorkerMsg::Welcome { .. } => {}
                    }
                }
                Message::Binary(bin) => {
                    if bin.first().copied() == Some(BIN_TAG_WEIGHT_CHUNK) {
                        let (
                            model_key,
                            cache_on_disk,
                            is_xor_delta,
                            chunk_idx,
                            total_chunks,
                            total_compressed_len,
                            payload,
                        ) = decode_weight_chunk_frame(&bin)?;
                        let entry = downloads.entry(model_key.clone()).or_insert_with(|| {
                            PartialWeightDownload {
                                cache_on_disk,
                                is_xor_delta,
                                total_chunks,
                                received_chunks: 0,
                                chunks: vec![None; total_chunks as usize],
                            }
                        });
                        let c_i = chunk_idx as usize;
                        if c_i < entry.chunks.len() && entry.chunks[c_i].is_none() {
                            entry.chunks[c_i] = Some(payload.to_vec());
                            entry.received_chunks += 1;
                        }
                        if entry.received_chunks >= entry.total_chunks {
                            let completed = downloads.remove(&model_key).unwrap();
                            let mut full_gz = Vec::with_capacity(total_compressed_len as usize);
                            for part in completed.chunks.into_iter().flatten() {
                                full_gz.extend_from_slice(&part);
                            }
                            let insert_res = model_cache.write().insert_downloaded(
                                model_key.clone(),
                                completed.cache_on_disk,
                                completed.is_xor_delta,
                                &full_gz,
                            );
                            if let Err(err) = insert_res {
                                if completed.is_xor_delta {
                                    eprintln!(
                                        "[janri-worker] delta fallback to full fetch for {}: {err:#}",
                                        &model_key[..model_key.len().min(12)]
                                    );
                                    model_cache.write().clear_xor_bases();
                                    let retry_fetch = WorkerToCoordMsg::FetchModel {
                                        model_key: model_key.clone(),
                                        base_model_key: None,
                                        base_model_keys: Vec::new(),
                                    };
                                    ws_send_worker(
                                        &mut ws,
                                        Message::Text(serde_json::to_string(&retry_fetch)?.into()),
                                    )?;
                                    continue;
                                }
                                return Err(err);
                            }
                            requested_models.remove(&model_key);
                            try_activate_pending_job(
                                &mut pending_job,
                                &mut prev_epoch_retain_keys,
                                &mut last_sp_retain_keys,
                                &mut active_job_id,
                                &mut lease_in_flight,
                                &mut lease_retry_after,
                                &mut requested_models,
                                &mut ws,
                            )?;
                        }
                    }
                }
                Message::Ping(p) => {
                    if let Err(e) = ws_send_worker(&mut ws, Message::Pong(p)) {
                        session_err = Some(e);
                        break;
                    }
                }
                Message::Pong(_) => {}
                Message::Close(_) => break,
                Message::Frame(_) => {}
            },
            Err(WsError::Io(ref io_err))
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(e) => {
                session_err = Some(e.into());
                break;
            }
        }
    }

    if let Some(e) = session_err {
        return Err(e);
    }
    let _ = ws.close(None);
    Ok(())
}

// ============================================================================
// Worker High-Saturation Rolling GPU/CPU Compute Loop
// ============================================================================

struct WorkerSpTableSlot {
    job_id: u64,
    epoch_rev: u64,
    generation_id: u64,
    lease_id: u64,
    game_idx: u32,
    temperature: f32,
    collect_oracle_obs: bool,
    learner_eng: Arc<InferenceEngine>,
    ref_anchor_eng: Option<Arc<InferenceEngine>>,
    opp_engines: [Option<Arc<InferenceEngine>>; 4],
    tbl: ActiveSelfPlayTable,
    seat_step_counts: [usize; 4],
    non_forced_actions: Vec<u8>,
    compact_learner_steps: Vec<CompactLearnerStep>,
    post_kyoku_boundaries: Vec<(u8, [[f32; TABLE_OBS_DIM]; 4])>,
}

struct WorkerPendingSpDecision {
    slot: usize,
    seat: u8,
    legal_mask: LegalActionMask,
    rank_weights: RankWeights,
    is_learner_seat: bool,
    pub_obs: PublicObs,
    ora_obs: Option<HandsOnlyOracleObs>,
}

fn advance_worker_sp_slot(
    slot_idx: usize,
    s: &mut WorkerSpTableSlot,
) -> Option<WorkerPendingSpDecision> {
    loop {
        while !s.tbl.game.is_game_over && s.tbl.game.kyoku.phase == DecisionPhase::Finished {
            s.tbl.kyokus_completed += 1;
            s.tbl.game.advance_after_kyoku();
            if !s.tbl.game.is_game_over {
                let nr = s.tbl.game.round_number;
                let nh = s.tbl.game.honba;
                let nk = s.tbl.game.kyotaku;
                let next_sc = s.tbl.game.scores;
                let mut active_seat_mask = 0u8;
                for seat in 0..4usize {
                    if !s.tbl.is_learner[seat] {
                        continue;
                    }
                    let start_i = s.tbl.kyoku_step_start_idx[seat];
                    let end_i = s.seat_step_counts[seat];
                    if end_i > start_i {
                        active_seat_mask |= 1u8 << seat;
                    }
                    s.tbl.kyoku_step_start_idx[seat] = end_i;
                }
                if active_seat_mask != 0 {
                    let table_obs_4seat: [[f32; TABLE_OBS_DIM]; 4] = std::array::from_fn(|seat| {
                        encode_table_obs(
                            &s.tbl.game.rules,
                            nr / 4,
                            nr % 4,
                            nh,
                            nk,
                            next_sc,
                            seat as u8,
                        )
                    });
                    s.post_kyoku_boundaries
                        .push((active_seat_mask, table_obs_4seat));
                }
                s.tbl.cur_kyoku_seq = s.tbl.cur_kyoku_seq.saturating_add(1);
                s.tbl.kyoku_start_scores = s.tbl.game.kyoku.scores;
            }
        }

        if s.tbl.game.is_game_over {
            return None;
        }
        s.tbl.safety_steps += 1;
        if s.tbl.safety_steps > 50_000 {
            return None;
        }

        let mut next_seat_mask: Option<(u8, LegalActionMask)> = None;
        for seat in 0..4u8 {
            let mask = s.tbl.game.kyoku.legal_actions(seat);
            if !mask.is_empty() {
                next_seat_mask = Some((seat, mask));
                break;
            }
        }
        let (seat, legal_mask) = next_seat_mask?;
        if legal_mask.is_forced() {
            let forced_act = legal_mask.first_action().unwrap();
            let _ = s.tbl.game.kyoku.apply_action(seat, forced_act);
            continue;
        }

        let s_idx = seat as usize;
        let is_learner_seat = s.tbl.is_learner[s_idx];
        let pub_obs = PublicObs::encode(&s.tbl.game.kyoku, seat);
        let ora_obs = if is_learner_seat && s.collect_oracle_obs {
            Some(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &s.tbl.game.kyoku,
                seat,
            )))
        } else {
            None
        };

        return Some(WorkerPendingSpDecision {
            slot: slot_idx,
            seat,
            legal_mask,
            rank_weights: s.tbl.seat_cond_weights[s_idx],
            is_learner_seat,
            pub_obs,
            ora_obs,
        });
    }
}

fn finalize_worker_sp_slot(s: WorkerSpTableSlot) -> CompactSelfPlayGame {
    let post_kyoku_table_v_dps = if s.learner_eng.config().generation == ModelGeneration::V2
        && !s.post_kyoku_boundaries.is_empty()
    {
        let quad_obs: Vec<[[f32; TABLE_OBS_DIM]; 4]> =
            s.post_kyoku_boundaries.iter().map(|(_, q)| *q).collect();
        let rws = vec![s.tbl.rank_weights; quad_obs.len()];
        let centered_quads = eval_centered_table_values_4seat(&s.learner_eng, &quad_obs, &rws);
        let mut flat = Vec::with_capacity(centered_quads.len() * 4);
        for ((mask, _), centered_4) in s.post_kyoku_boundaries.iter().zip(centered_quads) {
            for (seat, tv) in centered_4.into_iter().enumerate() {
                if (mask & (1u8 << seat)) != 0 {
                    flat.push(tv);
                }
            }
        }
        flat
    } else {
        Vec::new()
    };

    CompactSelfPlayGame {
        job_id: s.job_id,
        epoch_rev: s.epoch_rev,
        generation_id: s.generation_id,
        lease_id: s.lease_id,
        game_idx: s.game_idx,
        non_forced_actions: s.non_forced_actions,
        learner_steps: s.compact_learner_steps,
        post_kyoku_table_v_dps,
    }
}

struct WorkerDupSlotMeta {
    lease_id: u64,
    wall_set_idx: u32,
    tbl: ActiveDuplicateTable,
}

fn run_worker_compute_loop(
    num_envs: usize,
    cmd_rx: Receiver<ComputeJobCmd>,
    res_tx: Sender<ComputeResultMsg>,
    stop_flag: Arc<AtomicBool>,
) {
    let max_slots = num_envs.clamp(1, 1024);
    let max_v2_slots = num_envs.clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
    let mut cur_sp_spec: Option<ReadySelfPlaySpec> = None;
    let mut cur_v2_sp_spec: Option<ReadyV2SelfPlaySpec> = None;
    let mut cur_dup_spec: Option<ReadyDuplicateSpec> = None;

    let mut sp_seed_queue: VecDeque<(u64 /*lease_id*/, u32 /*game_idx*/)> = VecDeque::new();
    let mut sp_slots: Vec<Option<WorkerSpTableSlot>> = (0..max_slots).map(|_| None).collect();
    let mut active_sp_count = 0usize;
    let mut out_sp_buffer: Vec<CompactSelfPlayGame> = Vec::with_capacity(16);

    let mut v2_ring_pool = V2MultiEngineRingPool::new();
    let mut v2_sp_seed_queue: VecDeque<(u64 /*lease_id*/, u32 /*game_idx*/)> = VecDeque::new();
    let mut v2_sp_slots: Vec<Option<ActiveV2RolloutSlot>> =
        (0..max_v2_slots).map(|_| None).collect();
    let mut active_v2_sp_count = 0usize;
    let mut out_v2_sp_buffer: Vec<CompactV2SelfPlayGame> = Vec::with_capacity(16);

    let mut dup_ws_queue: VecDeque<(u64 /*lease_id*/, u32 /*ws_idx*/)> = VecDeque::new();
    let mut dup_flat_queue: VecDeque<(
        u64, /*lease_id*/
        u32, /*ws_idx*/
        u8,  /*cand_seat*/
    )> = VecDeque::new();
    let mut dup_slots: Vec<Option<WorkerDupSlotMeta>> = (0..max_slots).map(|_| None).collect();
    let mut active_dup_count = 0usize;
    let mut dup_partials: HashMap<(u64, u32), Vec<Option<SingleDuplicateGameResult>>> =
        HashMap::new();

    let mut completed_games_total = 0u64;
    let mut last_flush = Instant::now();
    let mut last_status = Instant::now();

    while !stop_flag.load(Ordering::Relaxed) {
        // 1. Process all pending job activations & lease grants
        let mut shutdown = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                ComputeJobCmd::Shutdown => {
                    shutdown = true;
                    break;
                }
                ComputeJobCmd::Idle => {
                    cur_sp_spec = None;
                    cur_v2_sp_spec = None;
                    cur_dup_spec = None;
                    sp_seed_queue.clear();
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;
                }
                ComputeJobCmd::ActivateSelfPlay(new_spec) => {
                    // Flush any buffered completed self-play games before switching epoch
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    cur_v2_sp_spec = None;
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);
                    cur_dup_spec = None;
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;

                    let same_sp_job = cur_sp_spec.as_ref().is_some_and(|prev| {
                        prev.job_id == new_spec.job_id
                            && prev.epoch_rev == new_spec.epoch_rev
                            && prev.generation_id == new_spec.generation_id
                    });
                    if !same_sp_job {
                        sp_seed_queue.clear();
                    }
                    // Enforce `max_lag <= new_spec.max_epoch_lag` AND generation boundary (`Warmup Unfreeze` / `Magnet Promotion`).
                    let allowed_lag = new_spec.max_epoch_lag.max(1);
                    for slot_opt in &mut sp_slots {
                        let keep = slot_opt.as_ref().is_some_and(|sl| {
                            sl.generation_id == new_spec.generation_id
                                && sl.epoch_rev <= new_spec.epoch_rev
                                && sl.epoch_rev.saturating_add(allowed_lag) >= new_spec.epoch_rev
                        });
                        if !keep && slot_opt.take().is_some() {
                            active_sp_count -= 1;
                        }
                    }
                    cur_sp_spec = Some(new_spec);
                }
                ComputeJobCmd::ActivateV2SelfPlay(new_v2_spec) => {
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    cur_sp_spec = None;
                    sp_seed_queue.clear();
                    for s in &mut sp_slots {
                        *s = None;
                    }
                    active_sp_count = 0;

                    cur_dup_spec = None;
                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;

                    let same_v2_job = cur_v2_sp_spec.as_ref().is_some_and(|prev| {
                        prev.job_id == new_v2_spec.job_id
                            && prev.epoch_rev == new_v2_spec.epoch_rev
                            && prev.generation_id == new_v2_spec.generation_id
                    });
                    if !same_v2_job {
                        v2_sp_seed_queue.clear();
                    }
                    let allowed_lag = new_v2_spec.max_epoch_lag;
                    for slot_opt in &mut v2_sp_slots {
                        let keep = slot_opt.as_ref().is_some_and(|sl| {
                            sl.generation_id == new_v2_spec.generation_id
                                && sl.epoch_rev <= new_v2_spec.epoch_rev
                                && sl.epoch_rev.saturating_add(allowed_lag) >= new_v2_spec.epoch_rev
                        });
                        if !keep && let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    let mut active_ptrs: Vec<usize> =
                        vec![Arc::as_ptr(&new_v2_spec.learner_eng) as usize];
                    for oe in new_v2_spec.opp_engines.iter().flatten() {
                        active_ptrs.push(Arc::as_ptr(oe) as usize);
                    }
                    v2_ring_pool.set_active_engines(&active_ptrs);
                    cur_v2_sp_spec = Some(new_v2_spec);
                }
                ComputeJobCmd::ActivateDuplicate(new_dup) => {
                    if !out_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                            &mut out_sp_buffer,
                        )));
                    }
                    if !out_v2_sp_buffer.is_empty() {
                        let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                            &mut out_v2_sp_buffer,
                        )));
                    }
                    // Pause `sp_slots`; release `v2_sp_slots` KV-caches so `DuplicateEval` has full VRAM headroom
                    cur_sp_spec = None;
                    cur_v2_sp_spec = None;
                    sp_seed_queue.clear();
                    v2_sp_seed_queue.clear();
                    for slot_opt in &mut v2_sp_slots {
                        if let Some(ev) = slot_opt.take() {
                            let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            active_v2_sp_count -= 1;
                        }
                    }
                    v2_ring_pool.set_active_engines(&[]);

                    dup_ws_queue.clear();
                    dup_flat_queue.clear();
                    dup_partials.clear();
                    for s in &mut dup_slots {
                        *s = None;
                    }
                    active_dup_count = 0;
                    cur_dup_spec = Some(new_dup);
                }
                ComputeJobCmd::GrantSelfPlay {
                    job_id,
                    epoch_rev,
                    generation_id,
                    lease_id,
                    seeds,
                } => {
                    if cur_sp_spec.as_ref().is_some_and(|sp| {
                        sp.job_id == job_id
                            && sp.epoch_rev == epoch_rev
                            && sp.generation_id == generation_id
                    }) {
                        for g_idx in seeds {
                            sp_seed_queue.push_back((lease_id, g_idx));
                        }
                    } else if cur_v2_sp_spec.as_ref().is_some_and(|sp| {
                        sp.job_id == job_id
                            && sp.epoch_rev == epoch_rev
                            && sp.generation_id == generation_id
                    }) {
                        for g_idx in seeds {
                            v2_sp_seed_queue.push_back((lease_id, g_idx));
                        }
                    }
                }
                ComputeJobCmd::GrantDuplicate {
                    job_id,
                    lease_id,
                    wall_sets,
                } => {
                    if let Some(ref dp) = cur_dup_spec
                        && dp.job_id == job_id
                    {
                        let p_u8 = dp.dup_cfg.ruleset.num_players;
                        for ws_idx in wall_sets {
                            dup_ws_queue.push_back((lease_id, ws_idx));
                            for seat in 0..p_u8 {
                                dup_flat_queue.push_back((lease_id, ws_idx, seat));
                            }
                        }
                    }
                }
                ComputeJobCmd::RevokeLeases(revoked) => {
                    if !revoked.is_empty() {
                        let rev_set: HashSet<u64> = revoked.into_iter().collect();
                        sp_seed_queue.retain(|(lid, _)| !rev_set.contains(lid));
                        v2_sp_seed_queue.retain(|(lid, _)| !rev_set.contains(lid));
                        for slot_opt in &mut sp_slots {
                            if slot_opt
                                .as_ref()
                                .is_some_and(|sl| rev_set.contains(&sl.lease_id))
                                && slot_opt.take().is_some()
                            {
                                active_sp_count -= 1;
                            }
                        }
                        for slot_opt in &mut v2_sp_slots {
                            if slot_opt
                                .as_ref()
                                .is_some_and(|sl| rev_set.contains(&sl.lease_id))
                                && let Some(ev) = slot_opt.take()
                            {
                                let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                                active_v2_sp_count -= 1;
                            }
                        }
                    }
                }
            }
        }
        if shutdown {
            break;
        }

        // 2. Drive Self-Play mode if active
        if let Some(ref spec) = cur_sp_spec {
            // Asynchronous low-watermark prefetch (`32` deterministic `game_idx` leases per request on full pools)
            let batch_req = max_slots.clamp(1, 32);
            let low_watermark = (max_slots / 2).clamp(1, 32);
            if sp_seed_queue.len() < low_watermark {
                let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                    job_id: spec.job_id,
                    max_items: batch_req,
                });
            }

            if !sp_seed_queue.is_empty() && active_sp_count < max_slots {
                let mut to_spawn = Vec::new();
                for (slot_idx, slot_opt) in sp_slots.iter().enumerate() {
                    if slot_opt.is_none() {
                        if let Some((lid, g_idx)) = sp_seed_queue.pop_front() {
                            to_spawn.push((slot_idx, lid, g_idx));
                        } else {
                            break;
                        }
                    }
                }
                let spawned: Vec<(usize, WorkerSpTableSlot)> = to_spawn
                    .into_par_iter()
                    .map(|(slot_idx, lid, g_idx)| {
                        let tbl = init_self_play_table_from_spec(
                            g_idx as usize,
                            spec.league_spec.as_ref(),
                            &spec.sp_cfg,
                        );
                        let opp_engines: [Option<Arc<InferenceEngine>>; 4] =
                            std::array::from_fn(|s| {
                                tbl.opp_indices[s].and_then(|e_idx| {
                                    spec.opp_engines.get(e_idx).and_then(|o| o.clone())
                                })
                            });
                        (
                            slot_idx,
                            WorkerSpTableSlot {
                                job_id: spec.job_id,
                                epoch_rev: spec.epoch_rev,
                                generation_id: spec.generation_id,
                                lease_id: lid,
                                game_idx: g_idx,
                                temperature: spec.sp_cfg.temperature,
                                collect_oracle_obs: spec.sp_cfg.collect_oracle_obs,
                                learner_eng: Arc::clone(&spec.learner_eng),
                                ref_anchor_eng: spec.ref_anchor_eng.clone(),
                                opp_engines,
                                tbl,
                                seat_step_counts: [0; 4],
                                non_forced_actions: Vec::with_capacity(280),
                                compact_learner_steps: Vec::with_capacity(180),
                                post_kyoku_boundaries: Vec::with_capacity(12),
                            },
                        )
                    })
                    .collect();
                for (slot_idx, sl) in spawned {
                    sp_slots[slot_idx] = Some(sl);
                    active_sp_count += 1;
                }
            }

            if active_sp_count > 0 {
                let step_decs: Vec<(usize, Option<WorkerPendingSpDecision>)> = sp_slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(s_idx, s_opt)| {
                        s_opt
                            .as_mut()
                            .map(|sl| (s_idx, advance_worker_sp_slot(s_idx, sl)))
                    })
                    .collect();

                let mut pending = Vec::with_capacity(active_sp_count);
                let mut finished_slots = Vec::new();
                for (s_idx, dec_opt) in step_decs {
                    if let Some(dec) = dec_opt {
                        pending.push(dec);
                    } else {
                        let done = sp_slots[s_idx].take().unwrap();
                        active_sp_count -= 1;
                        finished_slots.push(done);
                    }
                }

                if !finished_slots.is_empty() {
                    completed_games_total += finished_slots.len() as u64;
                    let pkts: Vec<CompactSelfPlayGame> = finished_slots
                        .into_par_iter()
                        .map(finalize_worker_sp_slot)
                        .collect();
                    out_sp_buffer.extend(pkts);
                }

                if !out_sp_buffer.is_empty()
                    && (out_sp_buffer.len() >= 8
                        || active_sp_count == 0
                        || last_flush.elapsed() >= Duration::from_millis(120))
                {
                    last_flush = Instant::now();
                    let _ = res_tx.send(ComputeResultMsg::SelfPlayGames(std::mem::take(
                        &mut out_sp_buffer,
                    )));
                }

                if !pending.is_empty() {
                    let gating = InferenceGatingConfig::default();
                    let p_len = pending.len();
                    let mut resolved_out: Vec<
                        Option<(InferenceOutput, Option<[f32; NUM_ACTIONS]>)>,
                    > = (0..p_len).map(|_| None).collect();

                    // Group pending decisions by `(Arc::as_ptr(model_eng), has_ora, Option<Arc::as_ptr(ref_eng)>)`
                    // so draining `lag=1` tables and current-epoch tables each coalesce into single large GPU batches
                    #[allow(clippy::type_complexity)]
                    let mut groups: HashMap<
                        (usize, bool, usize),
                        (
                            Arc<InferenceEngine>,
                            Option<Arc<InferenceEngine>>,
                            Vec<usize>,
                        ),
                    > = HashMap::new();

                    for (p_idx, req) in pending.iter().enumerate() {
                        let sl = sp_slots[req.slot].as_ref().unwrap();
                        let (eng, ref_eng) = if req.is_learner_seat {
                            (Arc::clone(&sl.learner_eng), sl.ref_anchor_eng.clone())
                        } else {
                            let oe = sl.opp_engines[req.seat as usize]
                                .clone()
                                .unwrap_or_else(|| Arc::clone(&sl.learner_eng));
                            (oe, None)
                        };
                        let key = (
                            Arc::as_ptr(&eng) as usize,
                            req.ora_obs.is_some(),
                            ref_eng.as_ref().map_or(0, |r| Arc::as_ptr(r) as usize),
                        );
                        groups
                            .entry(key)
                            .or_insert_with(|| (eng, ref_eng, Vec::new()))
                            .2
                            .push(p_idx);
                    }

                    for ((_, has_ora, _), (eng, ref_eng, idxs)) in groups {
                        let mut pubs = Vec::with_capacity(idxs.len());
                        let mut oras = has_ora.then(|| Vec::with_capacity(idxs.len()));
                        let mut masks = Vec::with_capacity(idxs.len());
                        let mut rws = Vec::with_capacity(idxs.len());
                        for &i in &idxs {
                            let r = &pending[i];
                            pubs.push(r.pub_obs.clone());
                            if let Some(ref mut ov) = oras {
                                ov.push(r.ora_obs.clone().unwrap());
                            }
                            masks.push(r.legal_mask);
                            rws.push(r.rank_weights);
                        }
                        let outs = forward_engine_chunked(
                            &eng,
                            &pubs,
                            oras.as_deref(),
                            &masks,
                            &rws,
                            gating,
                        );
                        if let Some(re) = ref_eng {
                            let ref_outs =
                                forward_engine_chunked(&re, &pubs, None, &masks, &rws, gating);
                            for ((&i, out), ro) in idxs.iter().zip(outs).zip(ref_outs) {
                                resolved_out[i] = Some((out, Some(ro.masked_log_probs)));
                            }
                        } else {
                            for (&i, out) in idxs.iter().zip(outs) {
                                resolved_out[i] = Some((out, None));
                            }
                        }
                    }

                    type ResolvedWorkerSpSlot = (
                        WorkerPendingSpDecision,
                        InferenceOutput,
                        Option<[f32; NUM_ACTIONS]>,
                    );
                    let mut by_slot: Vec<Option<ResolvedWorkerSpSlot>> =
                        (0..max_slots).map(|_| None).collect();
                    for (req, res_opt) in pending.into_iter().zip(resolved_out) {
                        let slot = req.slot;
                        let (out, ref_lp) = res_opt.unwrap();
                        by_slot[slot] = Some((req, out, ref_lp));
                    }

                    sp_slots
                        .par_iter_mut()
                        .zip(by_slot.into_par_iter())
                        .for_each(|(slot_opt, item_opt)| {
                            let (Some(sl), Some((req, out, ref_lp_opt))) =
                                (slot_opt.as_mut(), item_opt)
                            else {
                                return;
                            };
                            let (action, behavior_log_prob) = sample_policy_action(
                                &out,
                                req.legal_mask,
                                sl.temperature,
                                &mut sl.tbl.rng,
                            );
                            sl.non_forced_actions.push(action.0);
                            if req.is_learner_seat {
                                let full_ref = ref_lp_opt.unwrap_or(out.masked_log_probs);
                                let legal_ref_log_probs: Vec<f32> =
                                    req.legal_mask.iter().map(|a| full_ref[a.index()]).collect();
                                sl.compact_learner_steps.push(CompactLearnerStep {
                                    action_u8: action.0,
                                    legal_mask_u64: req.legal_mask.0,
                                    behavior_log_prob,
                                    v_public_pred: out.v_dp,
                                    v_oracle_pred: out.oracle_v_dp,
                                    legal_ref_log_probs,
                                });
                                sl.seat_step_counts[req.seat as usize] += 1;
                            }
                            let _ = sl.tbl.game.kyoku.apply_action(req.seat, action);
                        });
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        // 2b. Drive V2 Stateful `RingHistory` Self-Play mode if active
        else if let Some(ref v2_spec) = cur_v2_sp_spec {
            let batch_req = max_v2_slots.clamp(1, 32);
            let low_watermark = (max_v2_slots / 2).clamp(1, 32);
            if v2_sp_seed_queue.len() < low_watermark {
                let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                    job_id: v2_spec.job_id,
                    max_items: batch_req,
                });
            }

            if !v2_sp_seed_queue.is_empty() && active_v2_sp_count < max_v2_slots {
                for slot_opt in &mut v2_sp_slots {
                    if slot_opt.is_none() {
                        let Some((lid, g_idx)) = v2_sp_seed_queue.pop_front() else {
                            break;
                        };
                        let num_p = v2_spec.v2_sp_cfg.ruleset_mix.num_players();
                        let def_lrn = if num_p == 3 {
                            [true, true, true, false]
                        } else {
                            [true; 4]
                        };
                        *slot_opt = Some(ActiveV2RolloutSlot::new(
                            v2_spec.job_id,
                            v2_spec.epoch_rev,
                            v2_spec.generation_id,
                            lid,
                            g_idx,
                            &v2_spec.v2_sp_cfg,
                            &v2_spec.learner_eng,
                            |e_idx| v2_spec.opp_engines.get(e_idx).and_then(|o| o.clone()),
                            |rng| match v2_spec.league_spec.as_ref() {
                                Some(spec) => spec.sample_table_opponents_for_players(num_p, rng),
                                None => ([None; 4], def_lrn),
                            },
                            &mut v2_ring_pool,
                        ));
                        active_v2_sp_count += 1;
                    }
                }
            }

            if active_v2_sp_count > 0 {
                match step_active_v2_rollout_slots(&mut v2_sp_slots) {
                    Ok(done_slots) => {
                        if !done_slots.is_empty() {
                            completed_games_total += done_slots.len() as u64;
                            for done in done_slots {
                                active_v2_sp_count -= 1;
                                out_v2_sp_buffer
                                    .push(done.release_rings_and_into_compact(&mut v2_ring_pool));
                            }
                        }
                        if !out_v2_sp_buffer.is_empty()
                            && (out_v2_sp_buffer.len() >= 4
                                || active_v2_sp_count == 0
                                || last_flush.elapsed() >= Duration::from_millis(120))
                        {
                            last_flush = Instant::now();
                            let _ = res_tx.send(ComputeResultMsg::V2SelfPlayGames(std::mem::take(
                                &mut out_v2_sp_buffer,
                            )));
                        }
                    }
                    Err(err) => {
                        eprintln!(
                            "[janri-worker] ERROR in step_active_v2_rollout_slots: {err:#}; resetting V2 slots"
                        );
                        for slot_opt in &mut v2_sp_slots {
                            if let Some(ev) = slot_opt.take() {
                                let _ = ev.release_rings_and_into_compact(&mut v2_ring_pool);
                            }
                        }
                        active_v2_sp_count = 0;
                    }
                }
            } else {
                thread::sleep(Duration::from_millis(5));
            }
        }
        // 3. Drive Duplicate Evaluation mode if active
        else if let Some(ref dspec) = cur_dup_spec {
            let p_cnt = dspec.dup_cfg.ruleset.active_players();
            let p_u8 = dspec.dup_cfg.ruleset.num_players;
            let use_search = dspec
                .dup_cfg
                .challenger_search
                .as_ref()
                .is_some_and(|s| s.sampler.num_worlds > 0);
            let any_v2_dup = dspec.challenger_eng.generation() == ModelGeneration::V2
                || dspec.anchor_eng.generation() == ModelGeneration::V2;
            if any_v2_dup {
                let batch_ws_cap = (max_v2_slots / p_cnt).clamp(1, 16);
                if dup_ws_queue.len() < batch_ws_cap {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: batch_ws_cap.max(4),
                    });
                }
                if !dup_ws_queue.is_empty() {
                    let mut batch_ws = Vec::with_capacity(batch_ws_cap);
                    while batch_ws.len() < batch_ws_cap {
                        if let Some(pair) = dup_ws_queue.pop_front() {
                            batch_ws.push(pair);
                        } else {
                            break;
                        }
                    }
                    let mut flat_indices = Vec::with_capacity(batch_ws.len() * p_cnt);
                    let mut lid_by_ws: HashMap<u32, u64> = HashMap::with_capacity(batch_ws.len());
                    for &(lid, ws_idx) in &batch_ws {
                        lid_by_ws.insert(ws_idx, lid);
                        let base_f = (ws_idx as usize) * p_cnt;
                        for s in 0..p_cnt {
                            flat_indices.push(base_f + s);
                        }
                    }
                    let flat_res = play_duplicate_v2_or_crossgen_indices(
                        &flat_indices,
                        &dspec.challenger_eng,
                        &dspec.anchor_eng,
                        &dspec.dup_cfg,
                    );
                    let mut clusters_by_ws: HashMap<u32, Vec<Option<SingleDuplicateGameResult>>> =
                        HashMap::new();
                    for (f_idx, res) in flat_res {
                        let ws_idx = (f_idx / p_cnt) as u32;
                        let seat = f_idx % p_cnt;
                        clusters_by_ws
                            .entry(ws_idx)
                            .or_insert_with(|| vec![None; p_cnt])[seat] = Some(res);
                    }
                    let mut by_lease: HashMap<u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>> =
                        HashMap::new();
                    for (ws_idx, arr) in clusters_by_ws {
                        if arr.iter().all(Option::is_some)
                            && let Some(&lid) = lid_by_ws.get(&ws_idx)
                        {
                            completed_games_total += p_cnt as u64;
                            by_lease
                                .entry(lid)
                                .or_default()
                                .push((ws_idx, arr.into_iter().map(Option::unwrap).collect()));
                        }
                    }
                    for (lid, items) in by_lease {
                        let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                            job_id: dspec.job_id,
                            lease_id: lid,
                            items,
                        });
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            } else if use_search {
                if dup_ws_queue.len() < 4 {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: 4,
                    });
                }
                if let Some((lid, ws_idx)) = dup_ws_queue.pop_front() {
                    let cand_cli = BatchClient::direct(Arc::clone(&dspec.challenger_eng));
                    let base_cli = BatchClient::direct(Arc::clone(&dspec.anchor_eng));
                    let wall_seed = dspec
                        .dup_cfg
                        .base_seed
                        .wrapping_add((ws_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                    let cluster_vec: Vec<SingleDuplicateGameResult> = (0..p_u8)
                        .into_par_iter()
                        .map(|seat| {
                            play_duplicate_game(
                                wall_seed,
                                seat,
                                &cand_cli,
                                &base_cli,
                                &dspec.dup_cfg,
                            )
                        })
                        .collect();
                    completed_games_total += p_cnt as u64;
                    let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                        job_id: dspec.job_id,
                        lease_id: lid,
                        items: vec![(ws_idx, cluster_vec)],
                    });
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            } else {
                let low_flat = (max_slots / 2).max(32);
                if dup_flat_queue.len() < low_flat {
                    let _ = res_tx.send(ComputeResultMsg::NeedMoreLeases {
                        job_id: dspec.job_id,
                        max_items: 8,
                    });
                }
                if !dup_flat_queue.is_empty() && active_dup_count < max_slots {
                    let mut to_init = Vec::new();
                    for (slot_idx, slot_opt) in dup_slots.iter().enumerate() {
                        if slot_opt.is_none() {
                            if let Some((lid, ws_idx, seat)) = dup_flat_queue.pop_front() {
                                to_init.push((slot_idx, lid, ws_idx, seat));
                            } else {
                                break;
                            }
                        }
                    }
                    let inited: Vec<(usize, WorkerDupSlotMeta)> = to_init
                        .into_par_iter()
                        .map(|(s_idx, lid, ws_idx, seat)| {
                            let flat_idx = (ws_idx as usize) * p_cnt + (seat as usize);
                            (
                                s_idx,
                                WorkerDupSlotMeta {
                                    lease_id: lid,
                                    wall_set_idx: ws_idx,
                                    tbl: init_duplicate_table(flat_idx, &dspec.dup_cfg),
                                },
                            )
                        })
                        .collect();
                    for (s_idx, meta) in inited {
                        dup_slots[s_idx] = Some(meta);
                        active_dup_count += 1;
                    }
                }

                if active_dup_count > 0 {
                    let first_pass: Vec<(usize, Option<PendingDupDecision>)> = dup_slots
                        .par_iter_mut()
                        .enumerate()
                        .filter_map(|(s_idx, s_opt)| {
                            s_opt.as_mut().map(|m| {
                                (s_idx, advance_duplicate_table_to_neural(s_idx, &mut m.tbl))
                            })
                        })
                        .collect();

                    let mut pending = Vec::with_capacity(active_dup_count);
                    let mut done_metas = Vec::new();
                    for (s_idx, dec_opt) in first_pass {
                        if let Some(dec) = dec_opt {
                            pending.push(dec);
                        } else {
                            let done_m = dup_slots[s_idx].take().unwrap();
                            active_dup_count -= 1;
                            done_metas.push(done_m);
                        }
                    }

                    if !done_metas.is_empty() {
                        completed_games_total += done_metas.len() as u64;
                        let cand_rw = dspec.dup_cfg.ruleset.rank_weights;
                        let mut tables_only: Vec<ActiveDuplicateTable> =
                            Vec::with_capacity(done_metas.len());
                        let mut meta_tags: Vec<(u64, u32, u8)> =
                            Vec::with_capacity(done_metas.len());
                        for mut dm in done_metas {
                            let seat = dm.tbl.cand_seat;
                            // Encode `(lease_id, wall_set_idx)` index via temporary `orig_flat_idx`
                            dm.tbl.orig_flat_idx = meta_tags.len();
                            meta_tags.push((dm.lease_id, dm.wall_set_idx, seat));
                            tables_only.push(dm.tbl);
                        }
                        let flushed = flush_dist_dup_aivat(
                            &mut tables_only,
                            &dspec.anchor_eng,
                            cand_rw,
                            dspec.dup_cfg.anchor_gating,
                        );
                        let mut by_lease: HashMap<u64, Vec<(u32, Vec<SingleDuplicateGameResult>)>> =
                            HashMap::new();
                        for (tag_idx, res) in flushed {
                            let (lid, ws_idx, seat) = meta_tags[tag_idx];
                            let entry = dup_partials
                                .entry((lid, ws_idx))
                                .or_insert_with(|| vec![None; p_cnt]);
                            entry[seat as usize] = Some(res);
                            if entry.iter().all(Option::is_some) {
                                let full = dup_partials.remove(&(lid, ws_idx)).unwrap();
                                by_lease
                                    .entry(lid)
                                    .or_default()
                                    .push((ws_idx, full.into_iter().map(Option::unwrap).collect()));
                            }
                        }
                        for (lid, items) in by_lease {
                            let _ = res_tx.send(ComputeResultMsg::DuplicateWallSets {
                                job_id: dspec.job_id,
                                lease_id: lid,
                                items,
                            });
                        }
                    }

                    if !pending.is_empty() {
                        let cand_rw = dspec.dup_cfg.ruleset.rank_weights;
                        let base_rw = if dspec.dup_cfg.anchor_zero_cond {
                            if dspec.dup_cfg.ruleset.is_sanma() {
                                RankWeights::TENHOU_SANMA
                            } else {
                                RankWeights::TENHOU
                            }
                        } else {
                            dspec.dup_cfg.ruleset.rank_weights
                        };
                        let same_eng = Arc::ptr_eq(&dspec.challenger_eng, &dspec.anchor_eng)
                            && !dspec.dup_cfg.anchor_zero_cond
                            && dspec.dup_cfg.gating == dspec.dup_cfg.anchor_gating;
                        let p_len = pending.len();
                        let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; max_slots];

                        if same_eng {
                            let mut pubs = Vec::with_capacity(p_len);
                            let mut masks = Vec::with_capacity(p_len);
                            for req in &pending {
                                pubs.push(req.pub_obs.clone());
                                masks.push(req.legal_mask);
                            }
                            let outs = forward_dup_chunked(
                                &dspec.challenger_eng,
                                &pubs,
                                &masks,
                                cand_rw,
                                dspec.dup_cfg.gating,
                            );
                            for (req, out) in pending.into_iter().zip(outs) {
                                chosen_by_slot[req.slot] =
                                    Some((req.seat, out.greedy_action(req.legal_mask)));
                            }
                        } else {
                            let mut c_reqs = Vec::with_capacity(p_len / 3 + 4);
                            let mut c_pubs = Vec::with_capacity(p_len / 3 + 4);
                            let mut c_masks = Vec::with_capacity(p_len / 3 + 4);
                            let mut b_reqs = Vec::with_capacity(p_len);
                            let mut b_pubs = Vec::with_capacity(p_len);
                            let mut b_masks = Vec::with_capacity(p_len);
                            for req in pending {
                                if req.is_cand {
                                    c_pubs.push(req.pub_obs);
                                    c_masks.push(req.legal_mask);
                                    c_reqs.push((req.slot, req.seat, req.legal_mask));
                                } else {
                                    b_pubs.push(req.pub_obs);
                                    b_masks.push(req.legal_mask);
                                    b_reqs.push((req.slot, req.seat, req.legal_mask));
                                }
                            }
                            if !c_reqs.is_empty() {
                                let c_outs = forward_dup_chunked(
                                    &dspec.challenger_eng,
                                    &c_pubs,
                                    &c_masks,
                                    cand_rw,
                                    dspec.dup_cfg.gating,
                                );
                                for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                                }
                            }
                            if !b_reqs.is_empty() {
                                let b_outs = forward_dup_chunked(
                                    &dspec.anchor_eng,
                                    &b_pubs,
                                    &b_masks,
                                    base_rw,
                                    dspec.dup_cfg.anchor_gating,
                                );
                                for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                                }
                            }
                        }

                        dup_slots
                            .par_iter_mut()
                            .zip(chosen_by_slot.into_par_iter())
                            .for_each(|(slot_opt, act_opt)| {
                                if let (Some(m), Some((seat, chosen))) =
                                    (slot_opt.as_mut(), act_opt)
                                {
                                    let _ = m.tbl.game.kyoku.apply_action(seat, chosen);
                                }
                            });
                    }
                } else {
                    thread::sleep(Duration::from_millis(5));
                }
            }
        } else {
            thread::sleep(Duration::from_millis(10));
        }

        if last_status.elapsed() >= Duration::from_secs(2) {
            last_status = Instant::now();
            let _ = res_tx.send(ComputeResultMsg::Status {
                active_tables: if cur_dup_spec.is_some() {
                    active_dup_count
                } else if cur_v2_sp_spec.is_some() {
                    active_v2_sp_count
                } else {
                    active_sp_count
                },
                completed_games: completed_games_total,
            });
        }
    }
}
