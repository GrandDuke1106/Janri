//! Thread-safe dynamic micro-batch inference queues (`BatchInferenceQueue`, `MultiModelBatchQueue`)
//! and unified client (`BatchClient`).
//!
//! Coalesces concurrent `infer(...)` calls across Rayon self-play / duplicate worker threads up to
//! `max_batch_size` or `max_wait_micros` and executes batched `InferenceEngine::forward_batch` passes.
//! `MultiModelBatchQueue` multiplexes an entire `OpponentLeague` onto a single background batching thread,
//! eliminating `Batch = 1` CUDA mutex contention without spawning dozens of worker threads.

use anyhow::{Result, anyhow};
use crossbeam_channel::{Receiver, Sender, bounded, unbounded};
use janri_core::{LegalActionMask, RankWeights};
use janri_nn::{InferenceEngine, InferenceGatingConfig, InferenceOutput};
use janri_obs::{HandsOnlyOracleObs, PublicObs};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub const DEFAULT_MAX_BATCH_SIZE: usize = 128;
pub const DEFAULT_MAX_WAIT_MICROS: u64 = 250;

struct InferPayload {
    pub_obs: PublicObs,
    ora_obs: Option<HandsOnlyOracleObs>,
    legal_mask: LegalActionMask,
    rank_weights: RankWeights,
    gating: InferenceGatingConfig,
    reply_tx: Sender<InferenceOutput>,
}

type InferRequest = Box<InferPayload>;

#[derive(Default)]
struct BatcherStats {
    batches_executed: AtomicU64,
    items_processed: AtomicU64,
}

struct QueuedWorkerInner {
    engine: Arc<InferenceEngine>,
    tx: Option<Sender<InferRequest>>,
    join_handle: Option<JoinHandle<()>>,
    stats: Arc<BatcherStats>,
    max_batch_size: usize,
    max_wait_micros: u64,
}

const BATCH_WORKER_STACK_SIZE_BYTES: usize = 16 * 1024 * 1024;

impl QueuedWorkerInner {
    fn spawn(
        engine: Arc<InferenceEngine>,
        max_batch_size: usize,
        max_wait_micros: u64,
    ) -> Arc<Self> {
        let max_batch_size = max_batch_size.max(1);
        let (tx, rx) = unbounded::<InferRequest>();
        let stats = Arc::new(BatcherStats::default());
        let worker_engine = Arc::clone(&engine);
        let worker_stats = Arc::clone(&stats);

        let join_handle = thread::Builder::new()
            .name("janri-batch-infer".to_string())
            .stack_size(BATCH_WORKER_STACK_SIZE_BYTES)
            .spawn(move || {
                run_batch_worker(
                    rx,
                    worker_engine,
                    worker_stats,
                    max_batch_size,
                    max_wait_micros,
                );
            })
            .expect("failed to spawn janri-batch-infer worker thread");

        Arc::new(Self {
            engine,
            tx: Some(tx),
            join_handle: Some(join_handle),
            stats,
            max_batch_size,
            max_wait_micros,
        })
    }
}

impl Drop for QueuedWorkerInner {
    fn drop(&mut self) {
        // Drop the sole channel Sender first so `rx.recv()` drains remaining items and disconnects.
        drop(self.tx.take());
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_batch_worker(
    rx: Receiver<InferRequest>,
    engine: Arc<InferenceEngine>,
    stats: Arc<BatcherStats>,
    max_batch_size: usize,
    max_wait_micros: u64,
) {
    // Isolate `engine.forward_batch(...)` inside a private Rayon pool so `PureCpuEngine::forward_batch`
    // never dispatches `.into_par_iter()` jobs back onto the global Rayon pool while global Rayon
    // self-play/duplicate threads are blocked waiting on `reply_rx.recv()`.
    let infer_threads = if matches!(*engine, InferenceEngine::PureCpu(_)) {
        std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or(2)
            .clamp(1, 4)
    } else {
        1
    };
    let infer_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(infer_threads)
        .stack_size(BATCH_WORKER_STACK_SIZE_BYTES)
        .thread_name(|idx| format!("janri-batch-cpu-{idx}"))
        .build()
        .expect("failed to build private Rayon pool for BatchInferenceQueue");

    let wait_dur = Duration::from_micros(max_wait_micros);
    let mut pending: Vec<Option<InferRequest>> = Vec::with_capacity(max_batch_size);
    let mut batch_pubs: Vec<PublicObs> = Vec::with_capacity(max_batch_size);
    let mut batch_oras: Vec<HandsOnlyOracleObs> = Vec::with_capacity(max_batch_size);
    let mut batch_masks: Vec<LegalActionMask> = Vec::with_capacity(max_batch_size);
    let mut batch_rws: Vec<RankWeights> = Vec::with_capacity(max_batch_size);
    let mut batch_replies: Vec<Sender<InferenceOutput>> = Vec::with_capacity(max_batch_size);

    while let Ok(first) = rx.recv() {
        pending.clear();
        pending.push(Some(first));

        // Immediately drain any requests already queued without syscall timer overhead.
        while pending.len() < max_batch_size {
            match rx.try_recv() {
                Ok(req) => pending.push(Some(req)),
                Err(_) => break,
            }
        }

        // Wait up to `max_wait_micros` from first item arrival to coalesce concurrent callers.
        if pending.len() < max_batch_size && max_wait_micros > 0 {
            let deadline = Instant::now() + wait_dur;
            while pending.len() < max_batch_size {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                match rx.recv_timeout(deadline - now) {
                    Ok(req) => {
                        pending.push(Some(req));
                        while pending.len() < max_batch_size {
                            match rx.try_recv() {
                                Ok(r2) => pending.push(Some(r2)),
                                Err(_) => break,
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        // Process homogeneous `(has_oracle_obs, gating)` groups (almost always 1 single group).
        let mut cursor = 0usize;
        while cursor < pending.len() {
            let Some(seed_req) = pending[cursor].take() else {
                cursor += 1;
                continue;
            };

            let target_has_ora = seed_req.ora_obs.is_some();
            let target_gating = seed_req.gating;

            batch_pubs.clear();
            batch_oras.clear();
            batch_masks.clear();
            batch_rws.clear();
            batch_replies.clear();

            push_req_into_buffers(
                seed_req,
                &mut batch_pubs,
                &mut batch_oras,
                &mut batch_masks,
                &mut batch_rws,
                &mut batch_replies,
            );

            for slot in &mut pending[(cursor + 1)..] {
                let matches = slot.as_ref().is_some_and(|r| {
                    r.ora_obs.is_some() == target_has_ora && r.gating == target_gating
                });
                if matches && let Some(req) = slot.take() {
                    push_req_into_buffers(
                        req,
                        &mut batch_pubs,
                        &mut batch_oras,
                        &mut batch_masks,
                        &mut batch_rws,
                        &mut batch_replies,
                    );
                }
            }

            let ora_slice = if target_has_ora {
                Some(batch_oras.as_slice())
            } else {
                None
            };
            let outputs = infer_pool.install(|| {
                engine.forward_batch(
                    &batch_pubs,
                    ora_slice,
                    &batch_masks,
                    &batch_rws,
                    target_gating,
                )
            });

            let count = outputs.len() as u64;
            stats.batches_executed.fetch_add(1, Ordering::Relaxed);
            stats.items_processed.fetch_add(count, Ordering::Relaxed);

            for (reply_tx, out) in batch_replies.drain(..).zip(outputs) {
                let _ = reply_tx.send(out);
            }

            cursor += 1;
        }
    }
}

struct MultiModelInferPayload {
    engine: Arc<InferenceEngine>,
    stats: Arc<BatcherStats>,
    payload: InferPayload,
}

type MultiModelInferRequest = Box<MultiModelInferPayload>;

struct MultiQueuedWorkerInner {
    tx: Option<Sender<MultiModelInferRequest>>,
    join_handle: Option<JoinHandle<()>>,
    total_stats: Arc<BatcherStats>,
    max_batch_size: usize,
    max_wait_micros: u64,
}

impl MultiQueuedWorkerInner {
    fn spawn(max_batch_size: usize, max_wait_micros: u64) -> Arc<Self> {
        let max_batch_size = max_batch_size.max(1);
        let (tx, rx) = unbounded::<MultiModelInferRequest>();
        let total_stats = Arc::new(BatcherStats::default());
        let worker_stats = Arc::clone(&total_stats);

        let join_handle = thread::Builder::new()
            .name("janri-league-batch-infer".to_string())
            .stack_size(BATCH_WORKER_STACK_SIZE_BYTES)
            .spawn(move || {
                run_multi_model_batch_worker(rx, worker_stats, max_batch_size, max_wait_micros);
            })
            .expect("failed to spawn janri-league-batch-infer worker thread");

        Arc::new(Self {
            tx: Some(tx),
            join_handle: Some(join_handle),
            total_stats,
            max_batch_size,
            max_wait_micros,
        })
    }
}

impl Drop for MultiQueuedWorkerInner {
    fn drop(&mut self) {
        drop(self.tx.take());
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

fn run_multi_model_batch_worker(
    rx: Receiver<MultiModelInferRequest>,
    total_stats: Arc<BatcherStats>,
    max_batch_size: usize,
    max_wait_micros: u64,
) {
    let infer_threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(2)
        .clamp(1, 2);
    let cpu_infer_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(infer_threads)
        .stack_size(BATCH_WORKER_STACK_SIZE_BYTES)
        .thread_name(|idx| format!("janri-league-cpu-{idx}"))
        .build()
        .expect("failed to build private Rayon pool for MultiModelBatchQueue");

    let wait_dur = Duration::from_micros(max_wait_micros);
    let mut pending: Vec<Option<MultiModelInferRequest>> = Vec::with_capacity(max_batch_size);
    let mut batch_pubs: Vec<PublicObs> = Vec::with_capacity(max_batch_size);
    let mut batch_oras: Vec<HandsOnlyOracleObs> = Vec::with_capacity(max_batch_size);
    let mut batch_masks: Vec<LegalActionMask> = Vec::with_capacity(max_batch_size);
    let mut batch_rws: Vec<RankWeights> = Vec::with_capacity(max_batch_size);
    let mut batch_replies: Vec<Sender<InferenceOutput>> = Vec::with_capacity(max_batch_size);

    while let Ok(first) = rx.recv() {
        pending.clear();
        pending.push(Some(first));

        while pending.len() < max_batch_size {
            match rx.try_recv() {
                Ok(req) => pending.push(Some(req)),
                Err(_) => break,
            }
        }

        if pending.len() < max_batch_size && max_wait_micros > 0 {
            let deadline = Instant::now() + wait_dur;
            while pending.len() < max_batch_size {
                let now = Instant::now();
                if now >= deadline {
                    break;
                }
                match rx.recv_timeout(deadline - now) {
                    Ok(req) => {
                        pending.push(Some(req));
                        while pending.len() < max_batch_size {
                            match rx.try_recv() {
                                Ok(r2) => pending.push(Some(r2)),
                                Err(_) => break,
                            }
                        }
                    }
                    Err(_) => break,
                }
            }
        }

        // Group pending items by `(Arc::as_ptr(&engine), has_oracle_obs, gating)`.
        let mut cursor = 0usize;
        while cursor < pending.len() {
            let Some(seed_box) = pending[cursor].take() else {
                cursor += 1;
                continue;
            };
            let seed = *seed_box;
            let target_engine = seed.engine;
            let target_ptr = Arc::as_ptr(&target_engine) as usize;
            let target_stats = seed.stats;
            let target_has_ora = seed.payload.ora_obs.is_some();
            let target_gating = seed.payload.gating;

            batch_pubs.clear();
            batch_oras.clear();
            batch_masks.clear();
            batch_rws.clear();
            batch_replies.clear();

            push_payload_into_buffers(
                seed.payload,
                &mut batch_pubs,
                &mut batch_oras,
                &mut batch_masks,
                &mut batch_rws,
                &mut batch_replies,
            );

            for slot in &mut pending[(cursor + 1)..] {
                let matches = slot.as_ref().is_some_and(|r| {
                    (Arc::as_ptr(&r.engine) as usize) == target_ptr
                        && r.payload.ora_obs.is_some() == target_has_ora
                        && r.payload.gating == target_gating
                });
                if matches && let Some(req) = slot.take() {
                    push_payload_into_buffers(
                        req.payload,
                        &mut batch_pubs,
                        &mut batch_oras,
                        &mut batch_masks,
                        &mut batch_rws,
                        &mut batch_replies,
                    );
                }
            }

            let ora_slice = if target_has_ora {
                Some(batch_oras.as_slice())
            } else {
                None
            };
            let outputs = if matches!(*target_engine, InferenceEngine::PureCpu(_)) {
                cpu_infer_pool.install(|| {
                    target_engine.forward_batch(
                        &batch_pubs,
                        ora_slice,
                        &batch_masks,
                        &batch_rws,
                        target_gating,
                    )
                })
            } else {
                target_engine.forward_batch(
                    &batch_pubs,
                    ora_slice,
                    &batch_masks,
                    &batch_rws,
                    target_gating,
                )
            };

            let count = outputs.len() as u64;
            target_stats
                .batches_executed
                .fetch_add(1, Ordering::Relaxed);
            target_stats
                .items_processed
                .fetch_add(count, Ordering::Relaxed);
            total_stats.batches_executed.fetch_add(1, Ordering::Relaxed);
            total_stats
                .items_processed
                .fetch_add(count, Ordering::Relaxed);

            for (reply_tx, out) in batch_replies.drain(..).zip(outputs) {
                let _ = reply_tx.send(out);
            }

            cursor += 1;
        }
    }
}

#[inline]
fn push_payload_into_buffers(
    payload: InferPayload,
    batch_pubs: &mut Vec<PublicObs>,
    batch_oras: &mut Vec<HandsOnlyOracleObs>,
    batch_masks: &mut Vec<LegalActionMask>,
    batch_rws: &mut Vec<RankWeights>,
    batch_replies: &mut Vec<Sender<InferenceOutput>>,
) {
    batch_pubs.push(payload.pub_obs);
    if let Some(ora) = payload.ora_obs {
        batch_oras.push(ora);
    }
    batch_masks.push(payload.legal_mask);
    batch_rws.push(payload.rank_weights);
    batch_replies.push(payload.reply_tx);
}

#[inline]
fn push_req_into_buffers(
    req: InferRequest,
    batch_pubs: &mut Vec<PublicObs>,
    batch_oras: &mut Vec<HandsOnlyOracleObs>,
    batch_masks: &mut Vec<LegalActionMask>,
    batch_rws: &mut Vec<RankWeights>,
    batch_replies: &mut Vec<Sender<InferenceOutput>>,
) {
    push_payload_into_buffers(
        *req,
        batch_pubs,
        batch_oras,
        batch_masks,
        batch_rws,
        batch_replies,
    );
}

/// Shared single-thread multi-model dynamic micro-batch queue multiplexing multiple
/// [`InferenceEngine`] snapshots (e.g. an entire [`crate::OpponentLeague`]).
#[derive(Clone)]
pub struct MultiModelBatchQueue {
    inner: Arc<MultiQueuedWorkerInner>,
}

impl MultiModelBatchQueue {
    /// Spawn a shared multi-model batching worker thread.
    pub fn new(max_batch_size: usize, max_wait_micros: u64) -> Self {
        Self {
            inner: MultiQueuedWorkerInner::spawn(max_batch_size, max_wait_micros),
        }
    }

    /// Create a micro-batched [`BatchClient`] bound to `engine` on this shared worker.
    pub fn client_for(&self, engine: Arc<InferenceEngine>) -> BatchClient {
        BatchClient {
            mode: BatchClientMode::MultiQueued {
                engine,
                worker: Arc::clone(&self.inner),
                stats: Arc::new(BatcherStats::default()),
            },
        }
    }

    #[inline]
    pub fn batches_executed(&self) -> u64 {
        self.inner
            .total_stats
            .batches_executed
            .load(Ordering::Relaxed)
    }

    #[inline]
    pub fn items_processed(&self) -> u64 {
        self.inner
            .total_stats
            .items_processed
            .load(Ordering::Relaxed)
    }
}

impl fmt::Debug for MultiModelBatchQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiModelBatchQueue")
            .field("max_batch_size", &self.inner.max_batch_size)
            .field("max_wait_micros", &self.inner.max_wait_micros)
            .field("batches_executed", &self.batches_executed())
            .field("items_processed", &self.items_processed())
            .finish()
    }
}

/// Dynamic micro-batch inference queue owning a dedicated background batching worker thread.
pub struct BatchInferenceQueue {
    inner: Arc<QueuedWorkerInner>,
}

impl BatchInferenceQueue {
    /// Spawn a background micro-batching worker around `engine`.
    pub fn new(engine: Arc<InferenceEngine>, max_batch_size: usize, max_wait_micros: u64) -> Self {
        Self {
            inner: QueuedWorkerInner::spawn(engine, max_batch_size, max_wait_micros),
        }
    }

    /// Spawn a queue with default batching parameters (`max_batch_size = 128`, `max_wait_micros = 250`).
    pub fn with_defaults(engine: Arc<InferenceEngine>) -> Self {
        Self::new(engine, DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_WAIT_MICROS)
    }

    /// Obtain a cloneable `Send + Sync` client handle backed by this queue.
    #[inline]
    pub fn client(&self) -> BatchClient {
        BatchClient {
            mode: BatchClientMode::Queued(Arc::clone(&self.inner)),
        }
    }

    #[inline]
    pub fn engine(&self) -> &Arc<InferenceEngine> {
        &self.inner.engine
    }

    #[inline]
    pub fn max_batch_size(&self) -> usize {
        self.inner.max_batch_size
    }

    #[inline]
    pub fn max_wait_micros(&self) -> u64 {
        self.inner.max_wait_micros
    }

    /// Total batched `forward_batch` invocations executed so far.
    #[inline]
    pub fn batches_executed(&self) -> u64 {
        self.inner.stats.batches_executed.load(Ordering::Relaxed)
    }

    /// Total individual inference items processed across all batches so far.
    #[inline]
    pub fn items_processed(&self) -> u64 {
        self.inner.stats.items_processed.load(Ordering::Relaxed)
    }
}

impl fmt::Debug for BatchInferenceQueue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchInferenceQueue")
            .field("max_batch_size", &self.max_batch_size())
            .field("max_wait_micros", &self.max_wait_micros())
            .field("batches_executed", &self.batches_executed())
            .field("items_processed", &self.items_processed())
            .finish()
    }
}

#[derive(Clone)]
enum BatchClientMode {
    Direct {
        engine: Arc<InferenceEngine>,
        stats: Arc<BatcherStats>,
    },
    Queued(Arc<QueuedWorkerInner>),
    MultiQueued {
        engine: Arc<InferenceEngine>,
        worker: Arc<MultiQueuedWorkerInner>,
        stats: Arc<BatcherStats>,
    },
}

/// Thread-safe (`Clone + Send + Sync`) inference client supporting both queued dynamic
/// micro-batching and zero-thread direct execution.
#[derive(Clone)]
pub struct BatchClient {
    mode: BatchClientMode,
}

impl BatchClient {
    /// Construct a zero-thread direct inference client calling `engine.forward_single(...)` inline.
    pub fn direct(engine: Arc<InferenceEngine>) -> Self {
        Self {
            mode: BatchClientMode::Direct {
                engine,
                stats: Arc::new(BatcherStats::default()),
            },
        }
    }

    /// Construct a queued micro-batching client (spawning a background worker that shuts down cleanly when all handles drop).
    pub fn queued(
        engine: Arc<InferenceEngine>,
        max_batch_size: usize,
        max_wait_micros: u64,
    ) -> Self {
        BatchInferenceQueue::new(engine, max_batch_size, max_wait_micros).client()
    }

    #[inline]
    pub fn is_queued(&self) -> bool {
        matches!(
            self.mode,
            BatchClientMode::Queued(_) | BatchClientMode::MultiQueued { .. }
        )
    }

    #[inline]
    pub fn engine(&self) -> &Arc<InferenceEngine> {
        match &self.mode {
            BatchClientMode::Direct { engine, .. } => engine,
            BatchClientMode::Queued(inner) => &inner.engine,
            BatchClientMode::MultiQueued { engine, .. } => engine,
        }
    }

    /// Execute a single decision inference request (either inline or via dynamic micro-batch queue).
    pub fn try_infer(
        &self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
    ) -> Result<InferenceOutput> {
        match &self.mode {
            BatchClientMode::Direct { engine, stats } => {
                let out = engine.forward_single(pub_obs, ora_obs, legal_mask, rank_weights, gating);
                stats.batches_executed.fetch_add(1, Ordering::Relaxed);
                stats.items_processed.fetch_add(1, Ordering::Relaxed);
                Ok(out)
            }
            BatchClientMode::Queued(inner) => {
                let tx = inner
                    .tx
                    .as_ref()
                    .ok_or_else(|| anyhow!("BatchInferenceQueue worker channel closed"))?;
                let (reply_tx, reply_rx) = bounded::<InferenceOutput>(1);
                let req = Box::new(InferPayload {
                    pub_obs: pub_obs.clone(),
                    ora_obs: ora_obs.cloned(),
                    legal_mask,
                    rank_weights,
                    gating,
                    reply_tx,
                });
                tx.send(req)
                    .map_err(|_| anyhow!("BatchInferenceQueue worker disconnected on send"))?;
                reply_rx
                    .recv()
                    .map_err(|_| anyhow!("BatchInferenceQueue worker disconnected before reply"))
            }
            BatchClientMode::MultiQueued {
                engine,
                worker,
                stats,
            } => {
                let tx = worker
                    .tx
                    .as_ref()
                    .ok_or_else(|| anyhow!("MultiModelBatchQueue worker channel closed"))?;
                let (reply_tx, reply_rx) = bounded::<InferenceOutput>(1);
                let req = Box::new(MultiModelInferPayload {
                    engine: Arc::clone(engine),
                    stats: Arc::clone(stats),
                    payload: InferPayload {
                        pub_obs: pub_obs.clone(),
                        ora_obs: ora_obs.cloned(),
                        legal_mask,
                        rank_weights,
                        gating,
                        reply_tx,
                    },
                });
                tx.send(req)
                    .map_err(|_| anyhow!("MultiModelBatchQueue worker disconnected on send"))?;
                reply_rx
                    .recv()
                    .map_err(|_| anyhow!("MultiModelBatchQueue worker disconnected before reply"))
            }
        }
    }

    /// Execute a single decision inference request, falling back seamlessly to direct inference
    /// if the worker channel was unexpectedly disconnected.
    pub fn infer(
        &self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
    ) -> InferenceOutput {
        match self.try_infer(pub_obs, ora_obs, legal_mask, rank_weights, gating) {
            Ok(out) => out,
            Err(_) => {
                self.engine()
                    .forward_single(pub_obs, ora_obs, legal_mask, rank_weights, gating)
            }
        }
    }

    #[inline]
    pub fn batches_executed(&self) -> u64 {
        match &self.mode {
            BatchClientMode::Direct { stats, .. } => stats.batches_executed.load(Ordering::Relaxed),
            BatchClientMode::Queued(inner) => inner.stats.batches_executed.load(Ordering::Relaxed),
            BatchClientMode::MultiQueued { stats, .. } => {
                stats.batches_executed.load(Ordering::Relaxed)
            }
        }
    }

    #[inline]
    pub fn items_processed(&self) -> u64 {
        match &self.mode {
            BatchClientMode::Direct { stats, .. } => stats.items_processed.load(Ordering::Relaxed),
            BatchClientMode::Queued(inner) => inner.stats.items_processed.load(Ordering::Relaxed),
            BatchClientMode::MultiQueued { stats, .. } => {
                stats.items_processed.load(Ordering::Relaxed)
            }
        }
    }
}

impl fmt::Debug for BatchClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BatchClient")
            .field("is_queued", &self.is_queued())
            .field("batches_executed", &self.batches_executed())
            .field("items_processed", &self.items_processed())
            .finish()
    }
}
