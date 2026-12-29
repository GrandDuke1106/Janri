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
use crate::buffer::PlayerEpisode;
use crate::duplicate::{
    AIVAT_FLUSH_THRESHOLD_TABLES, ActiveDuplicateTable, DuplicateConfig, DuplicateReport,
    MAX_CONCURRENT_DUPLICATE_GAMES, PendingDupDecision, SingleDuplicateGameResult,
    advance_duplicate_table_to_neural, aggregate_duplicate_outcomes, evaluate_duplicate_4seat_sharded,
    finalize_duplicate_table, forward_dup_chunked, init_duplicate_table, play_duplicate_game,
    play_duplicate_v2_or_crossgen_indices, score_aivat_tuple_outputs,
};
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::{
    ActiveSelfPlayTable, CompactSelfPlayGame, CompletedGameOutcome,
    MAX_CONCURRENT_SELF_PLAY_TABLES, SelfPlayConfig, SelfPlayStats,
    advance_table_to_next_neural_decision, aggregate_self_play_outcomes,
    eval_centered_table_values_4seat, finalize_table_outcome, forward_engine_chunked,
    init_self_play_table, replay_compact_self_play_game, sample_policy_action,
};
use crate::v2_runner::{
    ActiveV2RolloutSlot, CompactV2SelfPlayGame, MAX_CONCURRENT_V2_SELF_PLAY_TABLES,
    V2CompactHanchanReplay, V2MultiEngineRingPool, V2RolloutDeviceShard, V2SelfPlayConfig,
    aggregate_v2_compact_hanchans_stats, replay_compact_v2_self_play_game_hanchan,
    run_v2_self_play_compact_hanchans_sharded, step_active_v2_rollout_slots,
};
use anyhow::{Context, Result, bail};
use crossbeam_channel::{Sender, unbounded};
use janri_core::{Action, LegalActionMask, RankWeights};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelGeneration, SafetensorsDtype,
};
use parking_lot::{Condvar, Mutex};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};
use tungstenite::{Error as WsError, Message, WebSocket};


use super::crypto_delta::*;
use super::wire::*;
use super::{DISTRIBUTED_PROTOCOL_VERSION, GOLDEN_GAMMA, WORKER_THREAD_STACK_BYTES};

/// Configuration for [`WorkerCoordinator`].
#[derive(Clone, Debug)]
pub struct WorkerCoordinatorConfig {
    pub listen_addr: String,
    pub auth_token: Option<String>,
    /// Transmit model weights in `BF16` over the wire (`true` for GPU BF16 runs, cutting WAN traffic 2x;
    /// `false` for lossless `FP32` CPU parity tests).
    pub wire_bf16: bool,
    /// Period (in self-play epochs) between publishing refreshed transient learner weights to remote
    /// Workers (`1` default = every epoch; `> 1` reuses the published learner for `N - 1` intermediate
    /// epochs with `0 MB` traffic while immediately forcing sync on `generation_id` changes).
    pub worker_sync_every: usize,
    /// Dead-worker watchdog timeout (`120s` default so multi-worker WAN weight uploads over home uplinks never false-timeout; uncompleted leases are requeued automatically on expiry).
    pub heartbeat_timeout: Duration,
    /// Whether the Master process also runs local tables alongside connected Workers (`true` default;
    /// can be set to `false` in pure-loopback tests to force 100% execution through remote Workers).
    pub master_participates: bool,
    /// Allow leasing extra `game_idx >= num_games` headroom so rolling Worker pools never stall at epoch
    /// boundaries and roll unfinished games (`lag <= worker_sync_every`) into subsequent epochs (`true` default).
    pub allow_rollover_overshoot: bool,
}

impl Default for WorkerCoordinatorConfig {
    fn default() -> Self {
        Self {
            listen_addr: "127.0.0.1:7878".to_string(),
            auth_token: None,
            wire_bf16: true,
            worker_sync_every: 1,
            heartbeat_timeout: Duration::from_secs(120),
            master_participates: true,
            allow_rollover_overshoot: true,
        }
    }
}

struct LazyModelBlob {
    weights: JanriWeights,
    wire_dtype: SafetensorsDtype,
    cache_on_disk: AtomicBool,
    created_epoch_rev: u64,
    last_used_epoch_rev: AtomicU64,
    raw_st: OnceLock<Arc<Vec<u8>>>,
    compressed_gz: OnceLock<Arc<Vec<u8>>>,
    delta_gz_by_base: Mutex<HashMap<String, Arc<Vec<u8>>>>,
}

impl LazyModelBlob {
    #[inline]
    fn touch(&self, epoch_rev: u64) {
        self.last_used_epoch_rev
            .fetch_max(epoch_rev, Ordering::Relaxed);
    }

    fn raw_safetensors_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.raw_st.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = Arc::new(self.weights.to_safetensors_bytes(self.wire_dtype, false)?);
        let _ = self.raw_st.set(Arc::clone(&st_bytes));
        Ok(st_bytes)
    }

    fn compressed_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.compressed_gz.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = self.raw_safetensors_bytes()?;
        let gz = Arc::new(gzip_compress_fast(&st_bytes)?);
        let _ = self.compressed_gz.set(Arc::clone(&gz));
        Ok(gz)
    }

    fn delta_compressed_bytes(
        &self,
        base_key: &str,
        base_blob: &LazyModelBlob,
    ) -> Result<Option<Arc<Vec<u8>>>> {
        {
            let guard = self.delta_gz_by_base.lock();
            if let Some(existing) = guard.get(base_key) {
                return Ok(Some(Arc::clone(existing)));
            }
        }
        let base_bytes = base_blob.raw_safetensors_bytes()?;
        let new_bytes = self.raw_safetensors_bytes()?;
        let (_bh, base_data) = split_safetensors_header_and_data(&base_bytes)?;
        let (_nh, new_data) = split_safetensors_header_and_data(&new_bytes)?;
        if base_data.len() != new_data.len() || !new_data.len().is_multiple_of(2) {
            return Ok(None);
        }
        let delta_gz = Arc::new(encode_safetensors_xor_delta_gz(
            base_key,
            &base_bytes,
            &new_bytes,
        )?);
        let mut guard = self.delta_gz_by_base.lock();
        if guard.len() >= 8 {
            guard.clear();
        }
        let entry = guard
            .entry(base_key.to_string())
            .or_insert_with(|| Arc::clone(&delta_gz));
        Ok(Some(Arc::clone(entry)))
    }
}

#[derive(Clone)]
struct SelfPlayEpochContext {
    epoch_rev: u64,
    generation_id: u64,
    sp_cfg: SelfPlayConfig,
    league_spec: Option<LeagueSamplingSpec>,
}

#[derive(Clone)]
struct V2SelfPlayEpochContext {
    epoch_rev: u64,
    generation_id: u64,
    v2_sp_cfg: V2SelfPlayConfig,
    league_spec: Option<LeagueSamplingSpec>,
    opp_is_v2: Vec<bool>,
}

struct SpLeaseRecord {
    worker_id: u64,
    owner_instance_id: u64,
    job_id: u64,
    epoch_rev: u64,
    remaining_seeds: Vec<u32>,
    leased_at: Instant,
    disconnected_at: Option<Instant>,
}

struct DupLeaseRecord {
    worker_id: u64,
    job_id: u64,
    remaining_wall_sets: Vec<u32>,
    leased_at: Instant,
}

struct ConnectedWorkerHandle {
    worker_id: u64,
    instance_id: u64,
    worker_name: String,
    num_envs: usize,
    outbound_tx: Sender<CoordToWorkerMsg>,
}

struct CoordSharedState {
    wire_dtype: SafetensorsDtype,
    active_job: ActiveJobSpec,
    next_job_id: u64,
    next_lease_id: u64,
    sp_reconnect_grace: Duration,

    // Lazy-compressed model registry + immutable league/anchor hash memoization + XOR delta baselines
    models: HashMap<String, Arc<LazyModelBlob>>,
    league_hash_memo: HashMap<(String, u64), String>,
    cached_ptr_hashes: HashMap<usize, String>,
    published_learner_key: Option<String>,
    published_learner_prev_key: Option<String>,
    published_learner_sync_rev: u64,
    published_learner_gen_id: u64,
    protected_bases_by_oracle: [(Option<String>, Option<String>); 2],
    delta_transfers_served: u64,
    full_transfers_served: u64,
    delta_bytes_served: u64,
    full_bytes_served: u64,

    // Connected workers
    workers: HashMap<u64, ConnectedWorkerHandle>,

    // Self-play job state & decoupled `max_sp_epoch_lag` rollover buffer
    max_sp_epoch_lag: u64,
    current_epoch_rev: u64,
    current_generation_id: u64,
    sp_target_games: usize,
    sp_next_game_idx: u32,
    sp_backup_cursor: usize,
    sp_requeued_seeds: VecDeque<u32>,
    sp_leases: HashMap<u64, SpLeaseRecord>,
    revoked_lease_ids: VecDeque<u64>,
    revoked_lease_set: HashSet<u64>,
    sp_contexts: HashMap<u64, Arc<SelfPlayEpochContext>>,
    sp_inbox: VecDeque<CompactSelfPlayGame>,
    v2_sp_contexts: HashMap<u64, Arc<V2SelfPlayEpochContext>>,
    v2_sp_inbox: VecDeque<CompactV2SelfPlayGame>,
    sp_completed_keys: HashSet<(u64, u32)>,

    // Duplicate evaluation job state
    dup_job_id: u64,
    dup_total_wall_sets: usize,
    dup_pending_wall_sets: VecDeque<u32>,
    dup_leases: HashMap<u64, DupLeaseRecord>,
    dup_completed: Vec<Option<Vec<SingleDuplicateGameResult>>>,
    dup_completed_count: usize,
}

impl CoordSharedState {
    fn new(
        wire_dtype: SafetensorsDtype,
        max_sp_epoch_lag: u64,
        sp_reconnect_grace: Duration,
    ) -> Self {
        Self {
            wire_dtype,
            active_job: ActiveJobSpec::Idle,
            next_job_id: 1,
            next_lease_id: 1,
            sp_reconnect_grace,
            models: HashMap::new(),
            league_hash_memo: HashMap::new(),
            cached_ptr_hashes: HashMap::new(),
            published_learner_key: None,
            published_learner_prev_key: None,
            published_learner_sync_rev: 0,
            published_learner_gen_id: 0,
            protected_bases_by_oracle: [(None, None), (None, None)],
            delta_transfers_served: 0,
            full_transfers_served: 0,
            delta_bytes_served: 0,
            full_bytes_served: 0,
            workers: HashMap::new(),
            max_sp_epoch_lag: max_sp_epoch_lag.max(1),
            current_epoch_rev: 0,
            current_generation_id: 0,
            sp_target_games: 0,
            sp_next_game_idx: 0,
            sp_backup_cursor: 0,
            sp_requeued_seeds: VecDeque::new(),
            sp_leases: HashMap::new(),
            revoked_lease_ids: VecDeque::new(),
            revoked_lease_set: HashSet::new(),
            sp_contexts: HashMap::new(),
            sp_inbox: VecDeque::new(),
            v2_sp_contexts: HashMap::new(),
            v2_sp_inbox: VecDeque::new(),
            sp_completed_keys: HashSet::new(),
            dup_job_id: 0,
            dup_total_wall_sets: 0,
            dup_pending_wall_sets: VecDeque::new(),
            dup_leases: HashMap::new(),
            dup_completed: Vec::new(),
            dup_completed_count: 0,
        }
    }

    fn register_model(
        &mut self,
        weights: JanriWeights,
        cache_on_disk: bool,
        epoch_rev: u64,
    ) -> String {
        let has_oracle = weights.config.has_oracle_critic;
        let key = hash_janri_weights(&weights, self.wire_dtype);
        let blob = self.models.entry(key.clone()).or_insert_with(|| {
            Arc::new(LazyModelBlob {
                weights,
                wire_dtype: self.wire_dtype,
                cache_on_disk: AtomicBool::new(cache_on_disk),
                created_epoch_rev: epoch_rev,
                last_used_epoch_rev: AtomicU64::new(epoch_rev),
                raw_st: OnceLock::new(),
                compressed_gz: OnceLock::new(),
                delta_gz_by_base: Mutex::new(HashMap::new()),
            })
        });
        if cache_on_disk {
            blob.cache_on_disk.store(true, Ordering::Relaxed);
        }
        blob.touch(epoch_rev);

        let slot = &mut self.protected_bases_by_oracle[usize::from(has_oracle)];
        if slot.0.as_deref() != Some(key.as_str()) {
            slot.1 = slot.0.take();
            slot.0 = Some(key.clone());
        }
        key
    }

    fn prune_stale_transient_models(&mut self, min_keep_epoch_rev: u64) {
        let ptr_pinned: HashSet<String> = self.cached_ptr_hashes.values().cloned().collect();
        let disk_evict_before = min_keep_epoch_rev.saturating_sub(16);
        let protected: HashSet<String> = [
            self.published_learner_key.clone(),
            self.published_learner_prev_key.clone(),
            self.protected_bases_by_oracle[0].0.clone(),
            self.protected_bases_by_oracle[0].1.clone(),
            self.protected_bases_by_oracle[1].0.clone(),
            self.protected_bases_by_oracle[1].1.clone(),
        ]
        .into_iter()
        .flatten()
        .collect();

        self.models.retain(|k, blob| {
            if protected.contains(k) || ptr_pinned.contains(k) {
                return true;
            }
            if blob.cache_on_disk.load(Ordering::Relaxed) {
                blob.last_used_epoch_rev.load(Ordering::Relaxed) >= disk_evict_before
            } else {
                blob.created_epoch_rev >= min_keep_epoch_rev
            }
        });
    }

    fn broadcast_active_job(&self) {
        let msg = CoordToWorkerMsg::JobUpdate {
            job: self.active_job.clone(),
        };
        for w in self.workers.values() {
            let _ = w.outbound_tx.send(msg.clone());
        }
    }

    fn total_worker_envs(&self) -> usize {
        self.workers.values().map(|w| w.num_envs.max(1)).sum()
    }

    fn record_revoked_lease(&mut self, lease_id: u64) {
        if self.revoked_lease_set.insert(lease_id) {
            self.revoked_lease_ids.push_back(lease_id);
            while self.revoked_lease_ids.len() > 4096 {
                if let Some(old) = self.revoked_lease_ids.pop_front() {
                    self.revoked_lease_set.remove(&old);
                }
            }
        }
    }

    fn reap_expired_sp_leases_locked(&mut self, grace: Duration) -> usize {
        let mut sp_requeued = 0usize;
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        let mut expired_lids = Vec::new();
        for (&lid, rec) in &self.sp_leases {
            if rec.disconnected_at.is_some_and(|t| t.elapsed() >= grace) {
                expired_lids.push(lid);
            }
        }
        for lid in expired_lids {
            if let Some(rec) = self.sp_leases.remove(&lid) {
                self.record_revoked_lease(lid);
                if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                    for seed in rec.remaining_seeds.into_iter().rev() {
                        if !self.sp_completed_keys.contains(&(cur_rev, seed)) {
                            self.sp_requeued_seeds.push_front(seed);
                            sp_requeued += 1;
                        }
                    }
                }
            }
        }
        sp_requeued
    }

    fn resume_worker_instance_leases(&mut self, new_worker_id: u64, instance_id: u64) -> usize {
        if instance_id == 0 {
            return 0;
        }
        let _ = self.reap_expired_sp_leases_locked(self.sp_reconnect_grace);
        let mut resumed_seeds = 0usize;
        for rec in self.sp_leases.values_mut() {
            if rec.owner_instance_id == instance_id && rec.disconnected_at.is_some() {
                rec.worker_id = new_worker_id;
                rec.disconnected_at = None;
                resumed_seeds += rec.remaining_seeds.len();
            }
        }
        resumed_seeds
    }

    fn reap_idle_worker_orphan_sp_leases_locked(&mut self, worker_id: u64) -> usize {
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        let mut orphan_lids = Vec::new();
        for (&lid, rec) in &self.sp_leases {
            if rec.worker_id == worker_id
                && rec.disconnected_at.is_none()
                && rec.leased_at.elapsed() >= Duration::from_secs(3)
            {
                orphan_lids.push(lid);
            }
        }
        let mut sp_requeued = 0usize;
        for lid in orphan_lids {
            if let Some(rec) = self.sp_leases.remove(&lid) {
                self.record_revoked_lease(lid);
                if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                    for seed in rec.remaining_seeds.into_iter().rev() {
                        if !self.sp_completed_keys.contains(&(cur_rev, seed))
                            && !self.sp_requeued_seeds.contains(&seed)
                        {
                            self.sp_requeued_seeds.push_front(seed);
                            sp_requeued += 1;
                        }
                    }
                }
            }
        }
        sp_requeued
    }

    fn claim_sp_seeds_locked(&mut self, max_items: usize, cap_total: u32) -> Vec<u32> {
        let base_grace = self.sp_reconnect_grace;
        let _ = self.reap_expired_sp_leases_locked(base_grace);
        let cur_rev = self.current_epoch_rev;
        let mut out = Vec::with_capacity(max_items);
        while out.len() < max_items {
            if let Some(requeued) = self.sp_requeued_seeds.pop_front() {
                if !self.sp_completed_keys.contains(&(cur_rev, requeued))
                    && !out.contains(&requeued)
                {
                    out.push(requeued);
                }
            } else if self.sp_next_game_idx < cap_total {
                let candidate = self.sp_next_game_idx;
                self.sp_next_game_idx += 1;
                if !self.sp_completed_keys.contains(&(cur_rev, candidate))
                    && !out.contains(&candidate)
                {
                    out.push(candidate);
                }
            } else {
                // Epoch seed ceiling reached:
                // 1) Accelerate grace expiry for disconnected workers so a dead VM never blocks epoch end.
                let tail_grace = (base_grace / 3).min(Duration::from_secs(5));
                if self.reap_expired_sp_leases_locked(tail_grace) > 0 {
                    continue;
                }
                // 2) Speculative straggler tail backup (analogous to `DuplicateEval` tail backup):
                //    when `allow_rollover_overshoot == false` caps primary seeds at `cap_total`,
                //    allow fast idle GPUs to redundantly race up to 4 in-flight seeds held >3s by
                //    slower WAN workers (`sp_completed_keys` guarantees exact `{0..cap_total}` 1:1
                //    deduplication with zero short-game bias and zero tail stall).
                let mut straggler_pool = Vec::new();
                for rec in self.sp_leases.values() {
                    if rec.epoch_rev == cur_rev && rec.leased_at.elapsed() >= Duration::from_secs(3)
                    {
                        for &seed in &rec.remaining_seeds {
                            if !self.sp_completed_keys.contains(&(cur_rev, seed))
                                && !out.contains(&seed)
                                && !straggler_pool.contains(&seed)
                            {
                                straggler_pool.push(seed);
                            }
                        }
                    }
                }
                if !straggler_pool.is_empty() {
                    straggler_pool.sort_unstable();
                    let take_backup = (max_items - out.len()).min(4).min(straggler_pool.len());
                    let pool_len = straggler_pool.len();
                    let start_c = self.sp_backup_cursor % pool_len;
                    for offset in 0..take_backup {
                        out.push(straggler_pool[(start_c + offset) % pool_len]);
                    }
                    self.sp_backup_cursor = start_c.wrapping_add(take_backup);
                }
                break;
            }
        }
        out
    }

    fn claim_dup_wall_sets_locked(&mut self, max_items: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_items);
        while out.len() < max_items {
            let Some(ws) = self.dup_pending_wall_sets.pop_front() else {
                break;
            };
            if (ws as usize) < self.dup_completed.len() && self.dup_completed[ws as usize].is_none()
            {
                out.push(ws);
            }
        }
        out
    }

    fn disconnect_worker_leases(
        &mut self,
        worker_id: u64,
        hold_sp_in_grace: bool,
    ) -> (usize, usize, usize) {
        let mut sp_requeued = 0usize;
        let mut sp_held_grace = 0usize;
        let cur_rev = self.current_epoch_rev;
        let cur_job_id = match &self.active_job {
            ActiveJobSpec::SelfPlay { job_id, .. } | ActiveJobSpec::V2SelfPlay { job_id, .. } => {
                Some(*job_id)
            }
            _ => None,
        };
        if hold_sp_in_grace {
            let now = Instant::now();
            for rec in self.sp_leases.values_mut() {
                if rec.worker_id == worker_id {
                    rec.disconnected_at = Some(now);
                    sp_held_grace += rec.remaining_seeds.len();
                }
            }
        } else {
            let mut dead_sp_leases = Vec::new();
            for (&lid, rec) in &self.sp_leases {
                if rec.worker_id == worker_id {
                    dead_sp_leases.push(lid);
                }
            }
            for lid in dead_sp_leases {
                if let Some(rec) = self.sp_leases.remove(&lid) {
                    self.record_revoked_lease(lid);
                    if Some(rec.job_id) == cur_job_id && rec.epoch_rev == cur_rev {
                        for seed in rec.remaining_seeds.into_iter().rev() {
                            if !self.sp_completed_keys.contains(&(cur_rev, seed)) {
                                self.sp_requeued_seeds.push_front(seed);
                                sp_requeued += 1;
                            }
                        }
                    }
                }
            }
        }

        let mut dup_requeued = 0usize;
        let active_dup_job = self.dup_job_id;
        let mut dead_dup_leases = Vec::new();
        for (&lid, rec) in &self.dup_leases {
            if rec.worker_id == worker_id {
                dead_dup_leases.push(lid);
            }
        }
        for lid in dead_dup_leases {
            if let Some(rec) = self.dup_leases.remove(&lid)
                && rec.job_id == active_dup_job
            {
                for ws in rec.remaining_wall_sets.into_iter().rev() {
                    if (ws as usize) < self.dup_completed.len()
                        && self.dup_completed[ws as usize].is_none()
                    {
                        self.dup_pending_wall_sets.push_front(ws);
                        dup_requeued += 1;
                    }
                }
            }
        }
        (sp_requeued, sp_held_grace, dup_requeued)
    }
}

struct LocalSpTableSlot {
    epoch_rev: u64,
    generation_id: u64,
    game_idx: u32,
    opp_engines: [Option<Arc<InferenceEngine>>; 4],
    opp_ids: [Option<String>; 4],
    tbl: ActiveSelfPlayTable,
}

type LocalFinalizedSpOutcome = (CompletedGameOutcome, u64, u64, u32, [Option<String>; 4]);

#[derive(Default)]
struct LocalMasterSpPool {
    slots: Vec<Option<LocalSpTableSlot>>,
    overflow_outcomes: VecDeque<LocalFinalizedSpOutcome>,
}

struct LocalMasterV2SpPool {
    ring_pool: V2MultiEngineRingPool,
    slots: Vec<Option<ActiveV2RolloutSlot>>,
    overflow_packets: VecDeque<CompactV2SelfPlayGame>,
}

impl Default for LocalMasterV2SpPool {
    fn default() -> Self {
        Self {
            ring_pool: V2MultiEngineRingPool::new(),
            slots: Vec::new(),
            overflow_packets: VecDeque::new(),
        }
    }
}

enum OutcomeAttribution {
    Remote(Arc<SelfPlayEpochContext>),
    Local([Option<String>; 4]),
}

/// Persistent WebSocket Coordinator managing hot-pluggable local, LAN, and WAN GPU Workers.
pub struct WorkerCoordinator {
    cfg: WorkerCoordinatorConfig,
    local_addr: SocketAddr,
    shared: Arc<(Mutex<CoordSharedState>, Condvar)>,
    local_sp_pool: Mutex<LocalMasterSpPool>,
    local_v2_sp_pools: Mutex<Vec<LocalMasterV2SpPool>>,
    connected_count: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
}

impl WorkerCoordinator {
    /// Bind the WebSocket listener on `cfg.listen_addr` (pass `"127.0.0.1:0"` for an OS-assigned ephemeral port).
    pub fn bind(cfg: WorkerCoordinatorConfig) -> Result<Self> {
        let listener = TcpListener::bind(&cfg.listen_addr)
            .with_context(|| format!("failed to bind --worker-listen on {}", cfg.listen_addr))?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let wire_dtype = if cfg.wire_bf16 {
            SafetensorsDtype::BF16
        } else {
            SafetensorsDtype::F32
        };
        let sync_every_u64 = cfg.worker_sync_every.max(1) as u64;
        let max_sp_epoch_lag = (sync_every_u64 + 2).max(4);
        let sp_reconnect_grace =
            (cfg.heartbeat_timeout / 2).clamp(Duration::from_millis(200), Duration::from_secs(18));
        let shared = Arc::new((
            Mutex::new(CoordSharedState::new(
                wire_dtype,
                max_sp_epoch_lag,
                sp_reconnect_grace,
            )),
            Condvar::new(),
        ));
        let connected_count = Arc::new(AtomicUsize::new(0));
        let shutdown = Arc::new(AtomicBool::new(false));

        let accept_shared = Arc::clone(&shared);
        let accept_cnt = Arc::clone(&connected_count);
        let accept_shutdown = Arc::clone(&shutdown);
        let accept_cfg = cfg.clone();

        let accept_thread = thread::Builder::new()
            .name("janri-coord-accept".to_string())
            .stack_size(WORKER_THREAD_STACK_BYTES)
            .spawn(move || {
                let next_worker_id = AtomicU64::new(1);
                while !accept_shutdown.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, peer_addr)) => {
                            let wid = next_worker_id.fetch_add(1, Ordering::Relaxed);
                            let s_shared = Arc::clone(&accept_shared);
                            let s_cnt = Arc::clone(&accept_cnt);
                            let s_stop = Arc::clone(&accept_shutdown);
                            let s_cfg = accept_cfg.clone();
                            let _ = thread::Builder::new()
                                .name(format!("janri-coord-ws-{wid}"))
                                .stack_size(WORKER_THREAD_STACK_BYTES)
                                .spawn(move || {
                                    handle_worker_connection(
                                        wid, stream, peer_addr, s_cfg, s_shared, s_cnt, s_stop,
                                    );
                                });
                        }
                        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(25));
                        }
                        Err(_) => {
                            thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            })
            .context("failed to spawn janri-coord-accept thread")?;

        eprintln!(
            "[worker-pool] listening for hot-plug GPU workers on ws://{local_addr} (wire_dtype={:?}, sync_every={}, auth={})",
            wire_dtype,
            cfg.worker_sync_every.max(1),
            if cfg.auth_token.as_ref().is_some_and(|t| !t.is_empty()) {
                "token"
            } else {
                "open"
            }
        );

        Ok(Self {
            cfg,
            local_addr,
            shared,
            local_sp_pool: Mutex::new(LocalMasterSpPool::default()),
            local_v2_sp_pools: Mutex::new(Vec::new()),
            connected_count,
            shutdown,
            accept_thread: Some(accept_thread),
        })
    }

    /// Bound local socket address (`127.0.0.1:<PORT>`).
    #[inline]
    pub const fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Number of currently authenticated & active remote Workers.
    #[inline]
    pub fn connected_workers(&self) -> usize {
        self.connected_count.load(Ordering::Relaxed)
    }

    /// Snapshot `(worker_id, worker_name, num_envs)` of all currently connected remote Workers.
    pub fn connected_worker_summaries(&self) -> Vec<(u64, String, usize)> {
        let st = self.shared.0.lock();
        let mut list: Vec<(u64, String, usize)> = st
            .workers
            .values()
            .map(|w| (w.worker_id, w.worker_name.clone(), w.num_envs))
            .collect();
        list.sort_by_key(|x| x.0);
        list
    }

    /// Switch connected Workers into `Idle` mode (e.g. during Coordinator gradient updates if needed).
    pub fn set_idle(&self) {
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        cvar.notify_all();
    }

    /// Strictly drain all Master-side V2 rollout slots & overflow packets, free all Master V2
    /// `RingHistory` KV pools, clear coordinator V2 inbox/leases, and switch all remote Workers to
    /// `Idle` (which immediately clears Worker V2 slots & `RingHistory` KV pools as well).
    pub fn clear_v2_rollout_pool_and_set_idle(&self) {
        {
            let mut local_pools = self.local_v2_sp_pools.lock();
            for local_pool in local_pools.iter_mut() {
                let drained: Vec<_> = local_pool.slots.drain(..).flatten().collect();
                for sl in drained {
                    let _ = sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                }
                local_pool.overflow_packets.clear();
                local_pool.ring_pool.clear_all();
            }
        }
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        st.v2_sp_inbox.clear();
        st.v2_sp_contexts.clear();
        st.sp_leases.clear();
        st.sp_requeued_seeds.clear();
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        cvar.notify_all();
    }

    /// Whether [`run_self_play_games_distributed`] will publish a refreshed transient learner model
    /// on `(epoch_rev, generation_id)` under `cfg.worker_sync_every`.
    pub fn will_sync_on_epoch(&self, epoch_rev: u64, generation_id: u64) -> bool {
        let sync_every = self.cfg.worker_sync_every.max(1) as u64;
        if sync_every <= 1 {
            return true;
        }
        let st = self.shared.0.lock();
        match &st.published_learner_key {
            Some(k) if st.models.contains_key(k) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        }
    }

    /// Cumulative `(delta_transfers_served, full_transfers_served, delta_bytes_served, full_bytes_served)`.
    pub fn transfer_stats(&self) -> (u64, u64, u64, u64) {
        let st = self.shared.0.lock();
        (
            st.delta_transfers_served,
            st.full_transfers_served,
            st.delta_bytes_served,
            st.full_bytes_served,
        )
    }

    /// Register an immutable [`InferenceEngine`] (such as a frozen `eval_anchor` or `magnet`) by `Arc` pointer
    /// so repeated evaluations reuse its memoized content hash without re-exporting from GPU.
    fn register_engine_memoized(
        st: &mut CoordSharedState,
        eng: &Arc<InferenceEngine>,
        force_refresh: bool,
        cache_on_disk: bool,
        epoch_rev: u64,
    ) -> String {
        let ptr_key = Arc::as_ptr(eng) as usize;
        if !force_refresh
            && let Some(existing) = st.cached_ptr_hashes.get(&ptr_key).cloned()
            && let Some(blob) = st.models.get(&existing)
        {
            if cache_on_disk {
                blob.cache_on_disk.store(true, Ordering::Relaxed);
            }
            blob.touch(epoch_rev);
            return existing;
        }
        let w = eng.export_weights();
        let hash = st.register_model(w, cache_on_disk, epoch_rev);
        st.cached_ptr_hashes.insert(ptr_key, hash.clone());
        hash
    }

    /// Invalidate a memoized `Arc<InferenceEngine>` hash after `import_weights` mutates its in-device weights
    /// (e.g. when `magnet_eng` promotes to a new EMA checkpoint).
    pub fn invalidate_engine_cache(&self, eng: &Arc<InferenceEngine>) {
        let ptr_key = Arc::as_ptr(eng) as usize;
        let (lock, _) = &*self.shared;
        lock.lock().cached_ptr_hashes.remove(&ptr_key);
    }
}

impl Drop for WorkerCoordinator {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.shared.1.notify_all();
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
    }
}

fn ws_send_coord(ws: &mut WebSocket<TcpStream>, msg: Message) -> Result<()> {
    let _ = ws.get_ref().set_read_timeout(Some(Duration::from_secs(60)));
    let mut res = ws.send(msg);
    let deadline = Instant::now() + Duration::from_secs(60);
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
    let _ = ws
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(20)));
    res.map_err(Into::into)
}

fn verify_bearer_or_raw_token(expected: &str, provided: &str) -> bool {
    let exp = expected.trim();
    if exp.is_empty() {
        return true;
    }
    let clean = provided
        .trim()
        .strip_prefix("Bearer ")
        .or_else(|| provided.trim().strip_prefix("bearer "))
        .unwrap_or(provided.trim())
        .trim();
    clean == exp
}

fn handle_worker_connection(
    worker_id: u64,
    stream: TcpStream,
    peer_addr: SocketAddr,
    cfg: WorkerCoordinatorConfig,
    shared: Arc<(Mutex<CoordSharedState>, Condvar)>,
    connected_count: Arc<AtomicUsize>,
    shutdown: Arc<AtomicBool>,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));

    let mut header_token_ok = cfg.auth_token.as_ref().is_none_or(|t| t.trim().is_empty());
    let expected_tok = cfg.auth_token.clone().unwrap_or_default();

    let ws_res = tungstenite::accept_hdr(stream, |req: &HsRequest, resp: HsResponse| {
        if !header_token_ok {
            for hdr_name in ["Authorization", "X-Janri-Token"] {
                if let Some(val) = req.headers().get(hdr_name)
                    && let Ok(s) = val.to_str()
                    && verify_bearer_or_raw_token(&expected_tok, s)
                {
                    header_token_ok = true;
                }
            }
        }
        Ok(resp)
    });

    let mut ws = match ws_res {
        Ok(ws) => ws,
        Err(_) => return,
    };

    // Wait for `Hello` frame
    let hello = match ws.read() {
        Ok(Message::Text(txt)) => serde_json::from_str::<WorkerToCoordMsg>(txt.as_ref()).ok(),
        _ => None,
    };
    let Some(WorkerToCoordMsg::Hello {
        protocol_version,
        token,
        worker_name,
        device_info,
        num_envs,
        instance_id,
    }) = hello
    else {
        let _ = ws.close(None);
        return;
    };

    if protocol_version != DISTRIBUTED_PROTOCOL_VERSION {
        let msg = CoordToWorkerMsg::Reject {
            reason: format!(
                "protocol version mismatch: worker={protocol_version}, coordinator={DISTRIBUTED_PROTOCOL_VERSION}"
            ),
        };
        if let Ok(j) = serde_json::to_string(&msg) {
            let _ = ws.send(Message::Text(j.into()));
        }
        let _ = ws.close(None);
        return;
    }

    if !header_token_ok && !verify_bearer_or_raw_token(&expected_tok, &token) {
        let msg = CoordToWorkerMsg::Reject {
            reason: "invalid --worker-token".to_string(),
        };
        if let Ok(j) = serde_json::to_string(&msg) {
            let _ = ws.send(Message::Text(j.into()));
        }
        let _ = ws.close(None);
        return;
    }

    let (outbound_tx, outbound_rx) = unbounded::<CoordToWorkerMsg>();
    let (resumed_sp_seeds, revoked_lease_ids) = {
        let mut st = shared.0.lock();
        let resumed = st.resume_worker_instance_leases(worker_id, instance_id);
        let revoked: Vec<u64> = st.revoked_lease_ids.iter().copied().collect();
        (resumed, revoked)
    };

    let welcome = CoordToWorkerMsg::Welcome {
        worker_id,
        wire_bf16: cfg.wire_bf16,
        revoked_lease_ids,
    };
    if ws
        .send(Message::Text(
            serde_json::to_string(&welcome).unwrap().into(),
        ))
        .is_err()
    {
        if resumed_sp_seeds > 0 {
            let mut st = shared.0.lock();
            let _ = st.disconnect_worker_leases(worker_id, /*hold_sp_in_grace=*/ true);
        }
        return;
    }

    let _ = ws
        .get_ref()
        .set_read_timeout(Some(Duration::from_millis(20)));

    {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock();
        let initial_job = CoordToWorkerMsg::JobUpdate {
            job: st.active_job.clone(),
        };
        let _ = outbound_tx.send(initial_job);
        st.workers.insert(
            worker_id,
            ConnectedWorkerHandle {
                worker_id,
                instance_id,
                worker_name: worker_name.clone(),
                num_envs: num_envs.max(1),
                outbound_tx,
            },
        );
        connected_count.store(st.workers.len(), Ordering::SeqCst);
        cvar.notify_all();
    }

    if resumed_sp_seeds > 0 {
        eprintln!(
            "[worker-pool] + worker #{worker_id} '{}' ({device_info}, num_envs={num_envs}, peer={peer_addr}) rejoined (resumed {resumed_sp_seeds} in-flight self-play seed(s); {} connected)",
            worker_name,
            connected_count.load(Ordering::Relaxed)
        );
    } else {
        eprintln!(
            "[worker-pool] + worker #{worker_id} '{}' ({device_info}, num_envs={num_envs}, peer={peer_addr}) joined ({} connected)",
            worker_name,
            connected_count.load(Ordering::Relaxed)
        );
    }

    let mut last_seen = Instant::now();
    let mut last_ping_sent = Instant::now();
    let mut clean_close = false;
    let ping_interval =
        (cfg.heartbeat_timeout / 3).clamp(Duration::from_millis(80), Duration::from_secs(15));

    while !shutdown.load(Ordering::Relaxed) {
        // 1. Flush any queued outbound control messages (`JobUpdate`, etc.)
        let mut send_failed = false;
        while let Ok(out_msg) = outbound_rx.try_recv() {
            if let Ok(txt) = serde_json::to_string(&out_msg)
                && ws_send_coord(&mut ws, Message::Text(txt.into())).is_err()
            {
                send_failed = true;
                break;
            }
        }
        if send_failed {
            break;
        }

        // 2. Periodic WebSocket Ping keepalive
        if last_ping_sent.elapsed() >= ping_interval {
            last_ping_sent = Instant::now();
            if ws_send_coord(&mut ws, Message::Ping(Vec::new().into())).is_err() {
                break;
            }
        }

        // 3. Dead-worker watchdog
        if last_seen.elapsed() > cfg.heartbeat_timeout {
            eprintln!(
                "[worker-pool] ! worker #{worker_id} ('{worker_name}') heartbeat timed out after {:.1}s",
                last_seen.elapsed().as_secs_f64()
            );
            break;
        }

        // 4. Non-blocking / 20ms-timeout read from Worker socket
        match ws.read() {
            Ok(msg) => {
                last_seen = Instant::now();
                match msg {
                    Message::Text(txt) => {
                        let Ok(wmsg) = serde_json::from_str::<WorkerToCoordMsg>(txt.as_ref())
                        else {
                            continue;
                        };
                        if handle_worker_control_msg(
                            worker_id,
                            wmsg,
                            &mut ws,
                            &shared,
                            cfg.allow_rollover_overshoot,
                        )
                        .is_err()
                        {
                            break;
                        }
                        // Refresh `last_seen` after serving control requests (especially multi-chunk
                        // `FetchModel` weight uploads that may take >30-60s over residential uplinks)
                        // so the next loop iteration never misclassifies upload time as worker silence.
                        last_seen = Instant::now();
                    }
                    Message::Binary(bin) => {
                        if handle_worker_binary_frame(worker_id, &bin, &shared).is_err() {
                            break;
                        }
                        last_seen = Instant::now();
                    }
                    Message::Ping(payload) => {
                        if ws_send_coord(&mut ws, Message::Pong(payload)).is_err() {
                            break;
                        }
                    }
                    Message::Pong(_) => {}
                    Message::Close(_) => {
                        clean_close = true;
                        break;
                    }
                    Message::Frame(_) => {}
                }
            }
            Err(WsError::Io(ref io_err))
                if matches!(
                    io_err.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) => {}
            Err(_) => break,
        }
    }

    let _ = ws.close(None);
    let hold_sp_in_grace = !clean_close && instance_id != 0 && !shutdown.load(Ordering::Relaxed);
    let (sp_req, sp_held, dup_req, rem_workers) = {
        let (lock, cvar) = &*shared;
        let mut st = lock.lock();
        let _ = st.workers.remove(&worker_id);
        let rem = st.workers.len();
        connected_count.store(rem, Ordering::SeqCst);
        let (sp_r, sp_h, dup_r) = st.disconnect_worker_leases(worker_id, hold_sp_in_grace);
        cvar.notify_all();
        (sp_r, sp_h, dup_r, rem)
    };
    if sp_held > 0 {
        eprintln!(
            "[worker-pool] ~ worker #{worker_id} ('{worker_name}') socket dropped (holding {sp_held} self-play seed(s) in reconnect grace + requeued {dup_req} duplicate seed(s); {rem_workers} connected)"
        );
    } else {
        eprintln!(
            "[worker-pool] - worker #{worker_id} ('{worker_name}') disconnected (requeued {sp_req} self-play + {dup_req} duplicate seed(s); {rem_workers} connected)"
        );
    }
}

fn handle_worker_control_msg(
    worker_id: u64,
    msg: WorkerToCoordMsg,
    ws: &mut WebSocket<TcpStream>,
    shared: &Arc<(Mutex<CoordSharedState>, Condvar)>,
    allow_rollover_overshoot: bool,
) -> Result<()> {
    match msg {
        WorkerToCoordMsg::Hello { .. } => Ok(()),
        WorkerToCoordMsg::Heartbeat { active_tables, .. } => {
            if active_tables == 0 {
                let (lock, cvar) = &**shared;
                let mut st = lock.lock();
                if st.reap_idle_worker_orphan_sp_leases_locked(worker_id) > 0 {
                    cvar.notify_all();
                }
            }
            Ok(())
        }
        WorkerToCoordMsg::FetchModel {
            model_key,
            base_model_key,
            base_model_keys,
        } => {
            let (blob_opt, candidate_bases) = {
                let st = shared.0.lock();
                let target = st.models.get(&model_key).cloned();
                let mut bases = Vec::new();
                let mut seen = HashSet::new();
                for bk in base_model_key.into_iter().chain(base_model_keys) {
                    if bk != model_key
                        && seen.insert(bk.clone())
                        && let Some(b_blob) = st.models.get(&bk).cloned()
                    {
                        bases.push((bk, b_blob));
                    }
                }
                (target, bases)
            };
            let Some(blob) = blob_opt else {
                let not_found = CoordToWorkerMsg::ModelNotFound { model_key };
                ws_send_coord(
                    &mut *ws,
                    Message::Text(serde_json::to_string(&not_found)?.into()),
                )?;
                return Ok(());
            };
            let mut chosen_payload: Option<(Arc<Vec<u8>>, bool)> = None;
            for (bk, b_blob) in &candidate_bases {
                if let Ok(Some(delta_gz)) = blob.delta_compressed_bytes(bk, b_blob) {
                    chosen_payload = Some((delta_gz, true));
                    break;
                }
            }
            let (payload_bytes, is_xor_delta) = match chosen_payload {
                Some(pair) => pair,
                None => (blob.compressed_bytes()?, false),
            };
            {
                let mut st = shared.0.lock();
                if is_xor_delta {
                    st.delta_transfers_served += 1;
                    st.delta_bytes_served += payload_bytes.len() as u64;
                } else {
                    st.full_transfers_served += 1;
                    st.full_bytes_served += payload_bytes.len() as u64;
                }
            }
            let cache_disk_flag = blob.cache_on_disk.load(Ordering::Relaxed);
            let total_len = payload_bytes.len() as u64;
            let total_chunks = payload_bytes.len().div_ceil(WEIGHT_CHUNK_BYTES).max(1) as u32;
            for chunk_idx in 0..total_chunks {
                let start = (chunk_idx as usize) * WEIGHT_CHUNK_BYTES;
                let end = (start + WEIGHT_CHUNK_BYTES).min(payload_bytes.len());
                let frame = encode_weight_chunk_frame(
                    &model_key,
                    cache_disk_flag,
                    is_xor_delta,
                    chunk_idx,
                    total_chunks,
                    total_len,
                    &payload_bytes[start..end],
                )?;
                ws_send_coord(&mut *ws, Message::Binary(frame.into()))?;
            }
            Ok(())
        }
        WorkerToCoordMsg::RequestLease { job_id, max_items } => {
            let req_n = max_items.clamp(1, 128);
            let grant_opt = {
                let mut st = shared.0.lock();
                match &st.active_job {
                    ActiveJobSpec::SelfPlay {
                        job_id: active_jid,
                        epoch_rev,
                        generation_id,
                        ..
                    } if *active_jid == job_id => {
                        let ep_rev = *epoch_rev;
                        let gen_id = *generation_id;
                        let owner_inst = st.workers.get(&worker_id).map_or(0, |w| w.instance_id);
                        let inbox_cap_limit = st.sp_target_games.saturating_mul(3) / 2;
                        let seeds = if allow_rollover_overshoot
                            && st.sp_inbox.len() >= inbox_cap_limit.max(st.sp_target_games)
                        {
                            Vec::new()
                        } else {
                            let cap_total = if allow_rollover_overshoot {
                                (st.sp_target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2))
                                .min(u32::MAX as usize) as u32
                            } else {
                                st.sp_target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(req_n, cap_total)
                        };
                        let lease_id = if seeds.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.sp_leases.insert(
                                lid,
                                SpLeaseRecord {
                                    worker_id,
                                    owner_instance_id: owner_inst,
                                    job_id,
                                    epoch_rev: ep_rev,
                                    remaining_seeds: seeds.clone(),
                                    leased_at: Instant::now(),
                                    disconnected_at: None,
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev: ep_rev,
                            generation_id: gen_id,
                            lease_id,
                            game_indices: seeds,
                        })
                    }
                    ActiveJobSpec::V2SelfPlay {
                        job_id: active_jid,
                        epoch_rev,
                        generation_id,
                        ..
                    } if *active_jid == job_id => {
                        let ep_rev = *epoch_rev;
                        let gen_id = *generation_id;
                        let owner_inst = st.workers.get(&worker_id).map_or(0, |w| w.instance_id);
                        let inbox_cap_limit = st.sp_target_games.saturating_mul(3) / 2;
                        let seeds = if allow_rollover_overshoot
                            && st.v2_sp_inbox.len() >= inbox_cap_limit.max(st.sp_target_games)
                        {
                            Vec::new()
                        } else {
                            let cap_total = if allow_rollover_overshoot {
                                (st.sp_target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2))
                                .min(u32::MAX as usize) as u32
                            } else {
                                st.sp_target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(req_n, cap_total)
                        };
                        let lease_id = if seeds.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.sp_leases.insert(
                                lid,
                                SpLeaseRecord {
                                    worker_id,
                                    owner_instance_id: owner_inst,
                                    job_id,
                                    epoch_rev: ep_rev,
                                    remaining_seeds: seeds.clone(),
                                    leased_at: Instant::now(),
                                    disconnected_at: None,
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantSelfPlay {
                            job_id,
                            epoch_rev: ep_rev,
                            generation_id: gen_id,
                            lease_id,
                            game_indices: seeds,
                        })
                    }
                    ActiveJobSpec::DuplicateEval {
                        job_id: active_jid, ..
                    } if *active_jid == job_id => {
                        let wall_sets = st.claim_dup_wall_sets_locked(req_n);
                        let lease_id = if wall_sets.is_empty() {
                            0
                        } else {
                            let lid = st.next_lease_id;
                            st.next_lease_id += 1;
                            st.dup_leases.insert(
                                lid,
                                DupLeaseRecord {
                                    worker_id,
                                    job_id,
                                    remaining_wall_sets: wall_sets.clone(),
                                    leased_at: Instant::now(),
                                },
                            );
                            lid
                        };
                        Some(CoordToWorkerMsg::LeaseGrantDuplicate {
                            job_id,
                            lease_id,
                            wall_set_indices: wall_sets,
                        })
                    }
                    _ => None,
                }
            };

            if let Some(grant) = grant_opt {
                ws_send_coord(
                    &mut *ws,
                    Message::Text(serde_json::to_string(&grant)?.into()),
                )?;
            }
            Ok(())
        }
    }
}

fn handle_worker_binary_frame(
    _worker_id: u64,
    bin: &[u8],
    shared: &Arc<(Mutex<CoordSharedState>, Condvar)>,
) -> Result<()> {
    let Some(&tag) = bin.first() else {
        return Ok(());
    };
    match tag {
        BIN_TAG_SELF_PLAY_BATCH => {
            let games = decode_self_play_batch_frame(bin)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            let cur_gen = st.current_generation_id;
            let cur_rev = st.current_epoch_rev;
            let max_lag = st.max_sp_epoch_lag;
            let mut accepted_any = false;
            for g in games {
                if let Some(lease) = st.sp_leases.get_mut(&g.lease_id) {
                    lease.remaining_seeds.retain(|&s| s != g.game_idx);
                    if lease.remaining_seeds.is_empty() {
                        st.sp_leases.remove(&g.lease_id);
                    }
                }
                if g.epoch_rev == cur_rev {
                    st.sp_requeued_seeds.retain(|&s| s != g.game_idx);
                }
                // Enforce strict `max_lag <= worker_sync_every`, generation boundary validity,
                // AND `(epoch_rev, game_idx)` deduplication across persistent-compute reconnects!
                if g.generation_id == cur_gen
                    && g.epoch_rev <= cur_rev
                    && g.epoch_rev.saturating_add(max_lag) >= cur_rev
                    && st.sp_contexts.contains_key(&g.epoch_rev)
                    && st.sp_completed_keys.insert((g.epoch_rev, g.game_idx))
                {
                    st.sp_inbox.push_back(g);
                    accepted_any = true;
                }
            }
            if accepted_any {
                cvar.notify_all();
            }
            Ok(())
        }
        BIN_TAG_V2_SELF_PLAY_BATCH => {
            let games = decode_v2_self_play_batch_frame(bin)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            let cur_gen = st.current_generation_id;
            let cur_rev = st.current_epoch_rev;
            let max_lag = st.max_sp_epoch_lag;
            let mut accepted_any = false;
            for g in games {
                if let Some(lease) = st.sp_leases.get_mut(&g.lease_id) {
                    lease.remaining_seeds.retain(|&s| s != g.game_idx);
                    if lease.remaining_seeds.is_empty() {
                        st.sp_leases.remove(&g.lease_id);
                    }
                }
                if g.epoch_rev == cur_rev {
                    st.sp_requeued_seeds.retain(|&s| s != g.game_idx);
                }
                if g.generation_id == cur_gen
                    && g.epoch_rev <= cur_rev
                    && g.epoch_rev.saturating_add(max_lag) >= cur_rev
                    && st.v2_sp_contexts.contains_key(&g.epoch_rev)
                    && st.sp_completed_keys.insert((g.epoch_rev, g.game_idx))
                {
                    st.v2_sp_inbox.push_back(g);
                    accepted_any = true;
                }
            }
            if accepted_any {
                cvar.notify_all();
            }
            Ok(())
        }
        BIN_TAG_DUPLICATE_BATCH => {
            let games_per_ws = {
                let st = shared.0.lock();
                match &st.active_job {
                    ActiveJobSpec::DuplicateEval { dup_cfg, .. } => {
                        dup_cfg.ruleset.active_players()
                    }
                    _ => 4,
                }
            };
            let (job_id, lease_id, items) = decode_duplicate_batch_frame(bin, games_per_ws)?;
            let (lock, cvar) = &**shared;
            let mut st = lock.lock();
            if job_id != st.dup_job_id {
                return Ok(());
            }
            if let Some(lease) = st.dup_leases.get_mut(&lease_id) {
                for (ws_idx, _) in &items {
                    lease.remaining_wall_sets.retain(|&w| w != *ws_idx);
                }
                if lease.remaining_wall_sets.is_empty() {
                    st.dup_leases.remove(&lease_id);
                }
            }
            let mut newly_completed = false;
            for (ws_idx, cluster) in items {
                let idx = ws_idx as usize;
                if cluster.len() == games_per_ws
                    && idx < st.dup_completed.len()
                    && st.dup_completed[idx].is_none()
                {
                    st.dup_completed[idx] = Some(cluster);
                    st.dup_completed_count += 1;
                    newly_completed = true;
                }
            }
            if newly_completed {
                cvar.notify_all();
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

// ============================================================================
// Coordinator-Backed Distributed Self-Play (`train-v2-rnad` & `train-v1-ppo`)
// ============================================================================

/// Run `cfg.num_games` self-play games across Master + any connected hot-plug WebSocket Workers,
/// enforcing `max_lag <= 1` rollover (with automatic invalidation across `generation_id` boundaries
/// such as Critic Warmup Unfreeze or Magnet Promotion) and updating `league` ratings.
#[allow(clippy::too_many_arguments)]
pub fn run_self_play_games_distributed(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<PlayerEpisode>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return crate::runner::run_self_play_games_updating_league(
            learner, ref_anchor, league, cfg,
        );
    };

    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok((Vec::new(), SelfPlayStats::default()));
    }

    let learner_eng = learner.engine();
    let anchor_eng = ref_anchor.map(|c| c.engine());
    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let max_lag = sync_every.max(1);

    let mut completed_outcomes: Vec<(CompletedGameOutcome, OutcomeAttribution)> =
        Vec::with_capacity(target_games + 16);
    let master_participates = coord.cfg.master_participates;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;

    // 0. Drain valid Master-side `overflow_outcomes` FIRST so already-finalized host GPU games
    //    never starve in RAM when remote Workers continuously saturate `sp_inbox`!
    {
        let mut local_pool = coord.local_sp_pool.lock();
        let mut kept_local_overflow = VecDeque::new();
        while let Some((out, o_rev, o_gen, o_gidx, o_ids)) =
            local_pool.overflow_outcomes.pop_front()
        {
            if master_participates
                && allow_rollover
                && o_gen == generation_id
                && o_rev <= epoch_rev
                && o_rev.saturating_add(max_lag) >= epoch_rev
            {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(o_ids)));
                } else {
                    kept_local_overflow.push_back((out, o_rev, o_gen, o_gidx, o_ids));
                }
            }
        }
        local_pool.overflow_outcomes = kept_local_overflow;
    }
    let prefilled_local_overflow = completed_outcomes.len();

    // 1. Register models & publish `SelfPlay` job for `epoch_rev`, and drain valid `lag <= max_lag` rollover games!
    let mut initial_rollover_packets: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
        Vec::new();
    let cur_ctx: Arc<SelfPlayEpochContext>;
    {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let job_id = st.next_job_id;
        st.next_job_id += 1;
        st.max_sp_epoch_lag = max_lag;
        st.current_epoch_rev = epoch_rev;
        if st.current_generation_id != generation_id {
            st.revoked_lease_ids.clear();
            st.revoked_lease_set.clear();
        }
        st.current_generation_id = generation_id;
        st.sp_target_games = target_games;
        st.sp_next_game_idx = 0;
        st.sp_backup_cursor = 0;
        st.sp_requeued_seeds.clear();
        st.sp_leases.clear();

        // Determine whether remote Workers should sync a fresh transient learner model this epoch
        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng.export_weights();
            let fresh_key = st.register_model(learner_w, /*cache_on_disk=*/ false, epoch_rev);
            if st.published_learner_key.as_deref() != Some(fresh_key.as_str()) {
                st.published_learner_prev_key = st.published_learner_key.take();
            }
            st.published_learner_key = Some(fresh_key.clone());
            st.published_learner_sync_rev = epoch_rev;
            st.published_learner_gen_id = generation_id;
            fresh_key
        } else {
            let k = st
                .published_learner_key
                .clone()
                .expect("verified published_learner_key present");
            if let Some(blob) = st.models.get(&k) {
                blob.touch(epoch_rev);
            }
            k
        };

        // Prune stale contexts (`lag > max_lag` or old `generation_id`) and transient learner blobs
        // AFTER updating `published_learner_key` / `published_learner_prev_key` so active XOR baselines survive!
        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        // Drain up to remaining `target_games - prefilled_local_overflow` valid `lag <= max_lag` rollover packets
        let max_remote_take = target_games.saturating_sub(prefilled_local_overflow);
        let mut kept_overflow = VecDeque::new();
        while let Some(pkt) = st.sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if initial_rollover_packets.len() < max_remote_take {
                    initial_rollover_packets.push((pkt, ctx));
                } else {
                    kept_overflow.push_back(pkt);
                }
            }
        }
        st.sp_inbox = kept_overflow;

        let ref_anchor_key = anchor_eng.map(|ae| {
            WorkerCoordinator::register_engine_memoized(&mut st, ae, false, true, epoch_rev)
        });

        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                let memo_key = (entry.id.clone(), entry.snapshot_seq);
                let active_prob = probs.get(idx).copied().unwrap_or(0.0);
                let hash = if let Some(existing) = st.league_hash_memo.get(&memo_key).cloned()
                    && let Some(blob) = st.models.get(&existing)
                {
                    blob.cache_on_disk.store(true, Ordering::Relaxed);
                    blob.touch(epoch_rev);
                    existing
                } else if active_prob > 0.0 {
                    let w = entry.client.engine().export_weights();
                    let h = st.register_model(w, /*cache_on_disk=*/ true, epoch_rev);
                    st.league_hash_memo.insert(memo_key, h.clone());
                    h
                } else {
                    // Inactive cohort snapshot: placeholder key (sampling probability is 0.0!)
                    format!("inactive_{}_{}", entry.id, entry.snapshot_seq)
                };
                entry_models.push((entry.id.clone(), hash));
            }
            Some(LeagueSamplingSpec {
                min_learner_seats: lg.config().min_learner_seats,
                self_play_seat_prob: lg.config().self_play_seat_prob,
                entry_models,
                sampling_probs: probs,
            })
        });

        cur_ctx = Arc::new(SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            sp_cfg: *cfg,
            league_spec: league_spec.clone(),
        });
        st.sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        st.active_job = ActiveJobSpec::SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            sp_cfg: *cfg,
            learner_key,
            ref_anchor_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    // Helper closure to replay remote Worker packets on Rayon CPU without silently dropping failures:
    // on any `Err(e)`, logs an explicit warning, removes `(epoch_rev, game_idx)` from `sp_completed_keys`,
    // and requeues `game_idx` into `sp_requeued_seeds` when it belongs to `st.current_epoch_rev`.
    let replay_remote_batch =
        |pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)>|
         -> Vec<(CompletedGameOutcome, OutcomeAttribution)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_self_play_game(&pkt, ctx.league_spec.as_ref(), &ctx.sp_cfg)
                    {
                        Ok(out) => Ok((out, OutcomeAttribution::Remote(ctx))),
                        Err(e) => Err((pkt.epoch_rev, pkt.game_idx, e)),
                    }
                })
                .collect();

            let mut ok_outcomes = Vec::with_capacity(results.len());
            let mut failed_keys = Vec::new();
            for res in results {
                match res {
                    Ok(pair) => ok_outcomes.push(pair),
                    Err((f_rev, f_gidx, err)) => {
                        eprintln!(
                            "[worker-pool] WARN: replay_compact_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
                        );
                        failed_keys.push((f_rev, f_gidx));
                    }
                }
            }
            if !failed_keys.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                let cur_rev_now = st.current_epoch_rev;
                let mut requeued_cur = false;
                for (f_rev, f_gidx) in failed_keys {
                    st.sp_completed_keys.remove(&(f_rev, f_gidx));
                    if f_rev == cur_rev_now && !st.sp_requeued_seeds.contains(&f_gidx) {
                        st.sp_requeued_seeds.push_back(f_gidx);
                        requeued_cur = true;
                    }
                }
                if requeued_cur {
                    cvar.notify_all();
                }
            }
            ok_outcomes
        };

    if !initial_rollover_packets.is_empty() {
        completed_outcomes.extend(replay_remote_batch(initial_rollover_packets));
    }

    // 2. Hybrid Master + Remote Worker persistent rolling vectorized self-play loop:
    //    - Master checks `sp_completed_keys` so requeued seeds never produce duplicate samples.
    //    - When remote Workers are online, Master only spawns tables up to the actual unfulfilled
    //      deficit (`<= 128` tables, zero blind `256`-table overshoot), and smoothly drains any
    //      leftover in-flight Master tables across 1-2 short bursts (`<= 64` steps) even when
    //      remote rollover already filled `target_games`, completely eliminating Master table starvation!
    let max_local_slots = if !master_participates {
        0
    } else if coord.connected_workers() > 0 {
        target_games.min(256)
    } else if allow_rollover {
        MAX_CONCURRENT_SELF_PLAY_TABLES
    } else {
        target_games.min(MAX_CONCURRENT_SELF_PLAY_TABLES)
    };

    let gating = InferenceGatingConfig::default();
    let league_ref: Option<&OpponentLeague> = league.as_deref();

    {
        let mut local_pool = coord.local_sp_pool.lock();

        // Prune stale, generation-crossed, or already-remotely-completed Master in-flight tables
        {
            let st = coord.shared.0.lock();
            for slot_opt in &mut local_pool.slots {
                let keep = slot_opt.as_ref().is_some_and(|sl| {
                    master_participates
                        && allow_rollover
                        && sl.generation_id == generation_id
                        && sl.epoch_rev <= epoch_rev
                        && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                        && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                });
                if !keep {
                    *slot_opt = None;
                }
            }
        }
        if max_local_slots == 0 {
            local_pool.slots.clear();
        } else if local_pool.slots.len() < max_local_slots {
            local_pool.slots.resize_with(max_local_slots, || None);
        }

        let mut active_local_count = local_pool.slots.iter().filter(|s| s.is_some()).count();
        let mut finished_local_slots: Vec<LocalSpTableSlot> = Vec::new();
        let mut leftover_drain_steps = 0usize;
        const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

        // Helper closure to drain newly arrived remote Worker packets and replay them on Rayon CPU
        let drain_remote_into =
            |completed: &mut Vec<(CompletedGameOutcome, OutcomeAttribution)>| {
                let mut batch_pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
                    Vec::new();
                {
                    let mut st = coord.shared.0.lock();
                    while completed.len() + batch_pkts.len() < target_games {
                        let Some(pkt) = st.sp_inbox.pop_front() else {
                            break;
                        };
                        if pkt.generation_id == generation_id
                            && pkt.epoch_rev <= epoch_rev
                            && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
                        {
                            batch_pkts.push((pkt, ctx));
                        }
                    }
                }
                if !batch_pkts.is_empty() {
                    completed.extend(replay_remote_batch(batch_pkts));
                }
            };

        loop {
            let need_more_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if need_more_for_epoch {
                drain_remote_into(&mut completed_outcomes);
            }
            let still_need_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if !still_need_for_epoch {
                // Epoch target is already satisfied! If Master still holds leftover in-flight tables
                // from an earlier shortfall, advance them up to `MAX_LEFTOVER_DRAIN_STEPS` batched
                // neural steps (`< 0.35s` on GPU) without spawning new tables so they finish cleanly
                // into `overflow_outcomes` instead of starving across epochs.
                if !allow_rollover
                    || active_local_count == 0
                    || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                {
                    break;
                }
                leftover_drain_steps += 1;
            }

            if still_need_for_epoch && max_local_slots > 0 {
                let n_remote = coord.connected_workers();
                let desired_cap = if n_remote > 0 {
                    max_local_slots.min(256)
                } else {
                    max_local_slots
                };
                if local_pool.slots.len() < desired_cap {
                    local_pool.slots.resize_with(desired_cap, || None);
                }
                let done_so_far = completed_outcomes.len() + finished_local_slots.len();
                let deficit = target_games.saturating_sub(done_so_far + active_local_count);
                let can_spawn = if n_remote > 0 || !allow_rollover {
                    deficit.min(desired_cap.saturating_sub(active_local_count))
                } else {
                    desired_cap.saturating_sub(active_local_count)
                };

                if can_spawn > 0 {
                    let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                    for (s_idx, s_opt) in local_pool.slots.iter().take(desired_cap).enumerate() {
                        if s_opt.is_none() {
                            empty_slot_indices.push(s_idx);
                            if empty_slot_indices.len() == can_spawn {
                                break;
                            }
                        }
                    }
                    if !empty_slot_indices.is_empty() {
                        let claimed_seeds = {
                            let mut st = coord.shared.0.lock();
                            let cap_total = if allow_rollover {
                                (target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2)
                                    + desired_cap
                                    + 64)
                                    .min(u32::MAX as usize) as u32
                            } else {
                                target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                        };
                        if !claimed_seeds.is_empty() {
                            empty_slot_indices.truncate(claimed_seeds.len());
                            let new_tables: Vec<(usize, u32, ActiveSelfPlayTable)> =
                                empty_slot_indices
                                    .into_par_iter()
                                    .zip(claimed_seeds.into_par_iter())
                                    .map(|(slot_idx, g_idx)| {
                                        (
                                            slot_idx,
                                            g_idx,
                                            init_self_play_table(g_idx as usize, league_ref, cfg),
                                        )
                                    })
                                    .collect();
                            for (slot_idx, g_idx, tbl) in new_tables {
                                let opp_engines: [Option<Arc<InferenceEngine>>; 4] =
                                    std::array::from_fn(|seat| {
                                        if tbl.is_learner[seat] {
                                            None
                                        } else {
                                            tbl.opp_indices[seat].and_then(|idx| {
                                                league_ref
                                                    .and_then(|lg| lg.entries().get(idx))
                                                    .map(|e| Arc::clone(e.client.engine()))
                                            })
                                        }
                                    });
                                let opp_ids: [Option<String>; 4] = std::array::from_fn(|seat| {
                                    if tbl.is_learner[seat] {
                                        None
                                    } else {
                                        tbl.opp_indices[seat].and_then(|idx| {
                                            league_ref
                                                .and_then(|lg| lg.entries().get(idx))
                                                .map(|e| e.id.clone())
                                        })
                                    }
                                });
                                local_pool.slots[slot_idx] = Some(LocalSpTableSlot {
                                    epoch_rev,
                                    generation_id,
                                    game_idx: g_idx,
                                    opp_engines,
                                    opp_ids,
                                    tbl,
                                });
                                active_local_count += 1;
                            }
                        }
                    }
                }
            }

            if active_local_count == 0 {
                if !still_need_for_epoch {
                    break;
                }
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.sp_inbox.is_empty() {
                    cvar.wait_for(&mut st, Duration::from_millis(20));
                }
                continue;
            }

            let pool_len = local_pool.slots.len();
            let first_pass: Vec<(usize, Option<crate::runner::PendingTableDecision>)> = local_pool
                .slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(slot_idx, slot_opt)| {
                    slot_opt.as_mut().map(|sl| {
                        advance_table_to_next_neural_decision(
                            slot_idx,
                            &mut sl.tbl,
                            cfg.collect_oracle_obs,
                        )
                        .map(|dec| (slot_idx, dec))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            let mut pending = Vec::with_capacity(active_local_count);
            let mut newly_done = Vec::new();
            for (slot_idx, dec_opt) in first_pass {
                if let Some(dec) = dec_opt {
                    pending.push(dec);
                } else {
                    let done_sl = local_pool.slots[slot_idx]
                        .take()
                        .expect("finished slot occupied");
                    active_local_count -= 1;
                    newly_done.push(done_sl);
                }
            }
            if !newly_done.is_empty() {
                let mut st = coord.shared.0.lock();
                let cur_rev_now = st.current_epoch_rev;
                for done_sl in newly_done {
                    if done_sl.epoch_rev == cur_rev_now {
                        st.sp_requeued_seeds.retain(|&s| s != done_sl.game_idx);
                    }
                    // Deduplicate immediately before counting toward `target_games` so a requeue
                    // race never causes the epoch loop to exit short of `target_games`!
                    if st
                        .sp_completed_keys
                        .insert((done_sl.epoch_rev, done_sl.game_idx))
                    {
                        finished_local_slots.push(done_sl);
                    }
                }
            }

            if pending.is_empty()
                || (still_need_for_epoch
                    && completed_outcomes.len() + finished_local_slots.len() >= target_games
                    && active_local_count == 0)
            {
                continue;
            }

            let p_len = pending.len();
            let mut resolved: Vec<Option<crate::runner::ResolvedTableDecision>> =
                (0..p_len).map(|_| None).collect();

            let mut lrn_indices = Vec::with_capacity(p_len);
            let mut lrn_pubs = Vec::with_capacity(p_len);
            let mut lrn_oras = cfg.collect_oracle_obs.then(|| Vec::with_capacity(p_len));
            let mut lrn_masks = Vec::with_capacity(p_len);
            let mut lrn_rws = Vec::with_capacity(p_len);
            let mut opp_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<usize>)> = HashMap::new();

            for (p_idx, req) in pending.iter().enumerate() {
                if req.is_learner_seat {
                    lrn_indices.push(p_idx);
                    lrn_pubs.push(req.pub_obs.clone());
                    if let Some(ref mut oras_vec) = lrn_oras {
                        oras_vec.push(
                            req.ora_obs
                                .clone()
                                .expect("learner decision collected ora_obs"),
                        );
                    }
                    lrn_masks.push(req.legal_mask);
                    lrn_rws.push(req.rank_weights);
                } else {
                    let opp_eng = local_pool.slots[req.table_slot]
                        .as_ref()
                        .and_then(|sl| sl.opp_engines[req.seat as usize].as_ref())
                        .cloned()
                        .unwrap_or_else(|| Arc::clone(learner_eng));
                    let ptr_key = Arc::as_ptr(&opp_eng) as usize;
                    opp_groups
                        .entry(ptr_key)
                        .or_insert_with(|| (opp_eng, Vec::new()))
                        .1
                        .push(p_idx);
                }
            }

            if !lrn_indices.is_empty() {
                let lrn_outs = forward_engine_chunked(
                    learner_eng,
                    &lrn_pubs,
                    lrn_oras.as_deref(),
                    &lrn_masks,
                    &lrn_rws,
                    gating,
                );
                if let Some(a_eng) = anchor_eng {
                    let anc_outs = forward_engine_chunked(
                        a_eng, &lrn_pubs, None, &lrn_masks, &lrn_rws, gating,
                    );
                    for ((&p_idx, out), a_out) in lrn_indices.iter().zip(lrn_outs).zip(anc_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: Some(a_out.masked_log_probs),
                        });
                    }
                } else {
                    for (&p_idx, out) in lrn_indices.iter().zip(lrn_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: None,
                        });
                    }
                }
            }

            for (_ptr_key, (opp_eng, bucket)) in opp_groups {
                let mut b_pubs = Vec::with_capacity(bucket.len());
                let mut b_masks = Vec::with_capacity(bucket.len());
                let mut b_rws = Vec::with_capacity(bucket.len());
                for &p_idx in &bucket {
                    let req = &pending[p_idx];
                    b_pubs.push(req.pub_obs.clone());
                    b_masks.push(req.legal_mask);
                    b_rws.push(req.rank_weights);
                }
                let b_outs =
                    forward_engine_chunked(&opp_eng, &b_pubs, None, &b_masks, &b_rws, gating);
                for (p_idx, out) in bucket.into_iter().zip(b_outs) {
                    resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                        out,
                        ref_log_probs: None,
                    });
                }
            }

            let mut by_slot: Vec<
                Option<(
                    crate::runner::PendingTableDecision,
                    crate::runner::ResolvedTableDecision,
                )>,
            > = (0..pool_len).map(|_| None).collect();
            for (req, res_opt) in pending.into_iter().zip(resolved) {
                let slot = req.table_slot;
                by_slot[slot] = Some((req, res_opt.expect("every pending decision resolved")));
            }

            local_pool
                .slots
                .par_iter_mut()
                .zip(by_slot.into_par_iter())
                .try_for_each(|(slot_opt, item_opt)| -> Result<()> {
                    let (Some(sl), Some((req, res))) = (slot_opt.as_mut(), item_opt) else {
                        return Ok(());
                    };
                    let tbl = &mut sl.tbl;
                    let (action, behavior_log_prob) = sample_policy_action(
                        &res.out,
                        req.legal_mask,
                        cfg.temperature,
                        &mut tbl.rng,
                    );
                    if req.is_learner_seat {
                        let ref_lp = res.ref_log_probs.unwrap_or(res.out.masked_log_probs);
                        tbl.seat_steps[req.seat as usize].push(crate::buffer::StepRecord {
                            game_id: tbl.game_id,
                            seat: req.seat,
                            kyoku_seq: req.kyoku_seq,
                            is_micro_followup: req.is_micro_followup,
                            is_forced: req.is_forced,
                            pub_obs: req.pub_obs,
                            ora_obs: req.ora_obs,
                            rank_weights: req.rank_weights,
                            legal_mask: req.legal_mask,
                            action,
                            behavior_log_prob,
                            ref_log_probs: ref_lp,
                            v_public_pred: res.out.v_dp,
                            v_oracle_pred: res.out.oracle_v_dp,
                            kyoku_net_delta: 0.0,
                            post_kyoku_table_v_dp: None,
                            terminal_v_dp: [0.0; 4],
                            terminal_utility: 0.0,
                        });
                    }
                    if !tbl.game.kyoku.apply_action(req.seat, action) {
                        bail!(
                            "Failed to apply legal action {:?} for seat {} in phase {:?}",
                            action,
                            req.seat,
                            tbl.game.kyoku.phase
                        );
                    }
                    Ok(())
                })?;
        }

        // 3. Batch-evaluate `TableValueHead` across ALL locally finished Master tables (zero truncation:
        //    any surplus outcomes beyond `target_games` roll cleanly into `local_pool.overflow_outcomes`!).
        if !finished_local_slots.is_empty() {
            if learner_eng.config().generation == ModelGeneration::V2 {
                let total_boundaries: usize = finished_local_slots
                    .iter()
                    .map(|sl| sl.tbl.pending_table_queries.len())
                    .sum();
                if total_boundaries > 0 {
                    let mut tv_meta = Vec::with_capacity(total_boundaries);
                    let mut quad_obs = Vec::with_capacity(total_boundaries);
                    let mut quad_rws = Vec::with_capacity(total_boundaries);
                    for (g_idx, sl) in finished_local_slots.iter().enumerate() {
                        for q in &sl.tbl.pending_table_queries {
                            tv_meta.push((g_idx, q.seat_ranges));
                            quad_obs.push(q.table_obs_4seat);
                            quad_rws.push(sl.tbl.rank_weights);
                        }
                    }
                    let centered_quads =
                        eval_centered_table_values_4seat(learner_eng, &quad_obs, &quad_rws);
                    for ((g_idx, seat_ranges), centered_4) in
                        tv_meta.into_iter().zip(centered_quads)
                    {
                        for (s_idx, range_opt) in seat_ranges.into_iter().enumerate() {
                            if let Some((step_start, step_end)) = range_opt {
                                let tv = centered_4[s_idx];
                                for step in &mut finished_local_slots[g_idx].tbl.seat_steps[s_idx]
                                    [step_start..step_end]
                                {
                                    step.post_kyoku_table_v_dp = Some(tv);
                                }
                            }
                        }
                    }
                }
            }

            let finalized_local: Vec<LocalFinalizedSpOutcome> = finished_local_slots
                .into_par_iter()
                .map(|sl| {
                    finalize_table_outcome(sl.tbl)
                        .map(|out| (out, sl.epoch_rev, sl.generation_id, sl.game_idx, sl.opp_ids))
                })
                .collect::<Result<Vec<_>>>()?;
            for (out, f_rev, f_gen, f_gidx, f_ids) in finalized_local {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(f_ids)));
                } else if allow_rollover {
                    local_pool
                        .overflow_outcomes
                        .push_back((out, f_rev, f_gen, f_gidx, f_ids));
                }
            }
        }
    }

    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(o, _)| o.episodes.first().map_or(u64::MAX, |e| e.game_id));

    // 4. Update `OpponentLeague` Elo & winrates resolving opponent IDs safely across epoch & eviction boundaries
    if let Some(lg) = league.as_mut() {
        for (out, attr) in &completed_outcomes {
            match attr {
                OutcomeAttribution::Remote(ctx) => {
                    if ctx.epoch_rev != epoch_rev {
                        let mut opp_ids: [Option<&str>; 4] = [None; 4];
                        if let Some(ref spec) = ctx.league_spec {
                            for (s, opp_slot) in opp_ids.iter_mut().enumerate() {
                                if !out.is_learner[s]
                                    && let Some(idx) = out.opp_indices[s]
                                    && let Some((id_str, _)) = spec.entry_models.get(idx)
                                {
                                    *opp_slot = Some(id_str.as_str());
                                }
                            }
                        }
                        lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                    } else {
                        lg.record_game_outcome(&out.opp_indices, &out.is_learner, out.final_ranks);
                    }
                }
                OutcomeAttribution::Local(local_ids) => {
                    let opp_ids: [Option<&str>; 4] =
                        std::array::from_fn(|s| local_ids[s].as_deref());
                    lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                }
            }
        }
    }

    let raw_outcomes: Vec<CompletedGameOutcome> =
        completed_outcomes.into_iter().map(|(o, _)| o).collect();
    Ok(aggregate_self_play_outcomes(raw_outcomes))
}

/// Run `cfg.num_games` `Janri v2` (`684`-action stateful `RingHistory` FTT) self-play games across
/// Master + any connected hot-plug WebSocket Workers.
///
/// Remote Workers transmit ONLY ultra-compact `< 2 KB/game` [`CompactV2SelfPlayGame`] replay packets
/// (zero expanded observation tensors), which Master's multi-core Rayon CPU deterministically
/// reconstructs into full whole-kyoku [`V2KyokuRecord`] sequences!
fn collect_v2_compact_self_play_outcomes_distributed_sharded(
    shards: &[V2RolloutDeviceShard],
    mut league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coord: &WorkerCoordinator,
) -> Result<Vec<Arc<V2CompactHanchanReplay>>> {
    if shards.is_empty() {
        bail!("collect_v2_compact_self_play_outcomes_distributed_sharded requires >= 1 shard");
    }
    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok(Vec::new());
    }

    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;
    let max_lag = if allow_rollover { sync_every.max(1) } else { 0 };
    let master_participates = coord.cfg.master_participates;
    let learner_eng_0 = &shards[0].learner_eng;

    let mut ready_packets: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);

    // 1. Register V2 learner & active PFSP league models, publish `ActiveJobSpec::V2SelfPlay`,
    //    and drain valid `lag <= max_lag` rollover packets from all Master pools + remote `v2_sp_inbox`!
    let cur_ctx: Arc<V2SelfPlayEpochContext>;
    {
        let mut local_pools = coord.local_v2_sp_pools.lock();
        if local_pools.len() > shards.len() {
            for mut extra in local_pools.drain(shards.len()..) {
                let drained: Vec<_> = extra.slots.drain(..).flatten().collect();
                for sl in drained {
                    let _ = sl.release_rings_and_into_compact(&mut extra.ring_pool);
                }
                extra.overflow_packets.clear();
                extra.ring_pool.clear_all();
            }
        }
        while local_pools.len() < shards.len() {
            local_pools.push(LocalMasterV2SpPool::default());
        }

        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();

        let job_id = st.next_job_id;
        st.next_job_id += 1;
        st.max_sp_epoch_lag = max_lag;
        st.current_epoch_rev = epoch_rev;
        if st.current_generation_id != generation_id {
            st.revoked_lease_ids.clear();
            st.revoked_lease_set.clear();
        }
        st.current_generation_id = generation_id;
        st.sp_target_games = target_games;
        st.sp_next_game_idx = 0;
        st.sp_backup_cursor = 0;
        st.sp_requeued_seeds.clear();
        st.sp_leases.clear();

        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng_0.export_weights();
            let fresh_key = st.register_model(learner_w, /*cache_on_disk=*/ false, epoch_rev);
            if st.published_learner_key.as_deref() != Some(fresh_key.as_str()) {
                st.published_learner_prev_key = st.published_learner_key.take();
            }
            st.published_learner_key = Some(fresh_key.clone());
            st.published_learner_sync_rev = epoch_rev;
            st.published_learner_gen_id = generation_id;
            fresh_key
        } else {
            let k = st
                .published_learner_key
                .clone()
                .expect("verified published_learner_key present");
            if let Some(blob) = st.models.get(&k) {
                blob.touch(epoch_rev);
            }
            k
        };

        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.v2_sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        let mut opp_is_v2 = Vec::new();
        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            opp_is_v2.reserve(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                opp_is_v2.push(entry.client.engine().generation() == ModelGeneration::V2);
                let memo_key = (entry.id.clone(), entry.snapshot_seq);
                let active_prob = probs.get(idx).copied().unwrap_or(0.0);
                let hash = if let Some(existing) = st.league_hash_memo.get(&memo_key).cloned()
                    && let Some(blob) = st.models.get(&existing)
                {
                    blob.cache_on_disk.store(true, Ordering::Relaxed);
                    blob.touch(epoch_rev);
                    existing
                } else if active_prob > 0.0 {
                    let w = entry.client.engine().export_weights();
                    let h = st.register_model(w, /*cache_on_disk=*/ true, epoch_rev);
                    st.league_hash_memo.insert(memo_key, h.clone());
                    h
                } else {
                    format!("inactive_{}_{}", entry.id, entry.snapshot_seq)
                };
                entry_models.push((entry.id.clone(), hash));
            }
            Some(LeagueSamplingSpec {
                min_learner_seats: lg.config().min_learner_seats,
                self_play_seat_prob: lg.config().self_play_seat_prob,
                entry_models,
                sampling_probs: probs,
            })
        });

        cur_ctx = Arc::new(V2SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            v2_sp_cfg: *cfg,
            league_spec: league_spec.clone(),
            opp_is_v2,
        });
        st.v2_sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        // Drain valid Master-side overflow packets across all local shards first
        for local_pool in local_pools.iter_mut() {
            let mut kept_local = VecDeque::new();
            while let Some(pkt) = local_pool.overflow_packets.pop_front() {
                if master_participates
                    && allow_rollover
                    && pkt.generation_id == generation_id
                    && pkt.epoch_rev <= epoch_rev
                    && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                    && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
                {
                    if ready_packets.len() < target_games {
                        ready_packets.push((pkt, ctx));
                    } else {
                        kept_local.push_back(pkt);
                    }
                }
            }
            local_pool.overflow_packets = kept_local;
        }

        // Drain valid remote Worker rollover packets up to remaining `target_games`
        let mut kept_remote = VecDeque::new();
        while let Some(pkt) = st.v2_sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if ready_packets.len() < target_games {
                    ready_packets.push((pkt, ctx));
                } else {
                    kept_remote.push_back(pkt);
                }
            }
        }
        st.v2_sp_inbox = kept_remote;

        st.active_job = ActiveJobSpec::V2SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            v2_sp_cfg: *cfg,
            learner_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    let replay_v2_batch =
        |pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)>|
         -> Vec<(Arc<V2CompactHanchanReplay>, Arc<V2SelfPlayEpochContext>)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_v2_self_play_game_hanchan(
                        &pkt,
                        ctx.league_spec.as_ref(),
                        Some(&ctx.opp_is_v2),
                        &ctx.v2_sp_cfg,
                    ) {
                        Ok(out) => Ok((out, ctx)),
                        Err(e) => Err((pkt.epoch_rev, pkt.game_idx, e)),
                    }
                })
                .collect();

            let mut ok_outcomes = Vec::with_capacity(results.len());
            let mut failed_keys = Vec::new();
            for res in results {
                match res {
                    Ok(pair) => ok_outcomes.push(pair),
                    Err((f_rev, f_gidx, err)) => {
                        eprintln!(
                            "[worker-pool] WARN: replay_compact_v2_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
                        );
                        failed_keys.push((f_rev, f_gidx));
                    }
                }
            }
            if !failed_keys.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                let cur_rev_now = st.current_epoch_rev;
                let mut requeued_cur = false;
                for (f_rev, f_gidx) in failed_keys {
                    st.sp_completed_keys.remove(&(f_rev, f_gidx));
                    if f_rev == cur_rev_now && !st.sp_requeued_seeds.contains(&f_gidx) {
                        st.sp_requeued_seeds.push_back(f_gidx);
                        requeued_cur = true;
                    }
                }
                if requeued_cur {
                    cvar.notify_all();
                }
            }
            ok_outcomes
        };

    let mut initial_completed: Vec<(Arc<V2CompactHanchanReplay>, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);
    if !ready_packets.is_empty() {
        initial_completed.extend(replay_v2_batch(ready_packets));
    }

    // 2. Hybrid Multi-Shard Master + Remote Worker rolling V2 `RingHistory` self-play loop
    let n_local = shards.len().max(1);
    let per_gpu_cap = cfg
        .max_concurrent_tables
        .clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
    let n_remote = coord.connected_workers();
    let max_local_slots = if !master_participates {
        0
    } else if n_remote > 0 {
        if target_games <= 32 {
            target_games.div_ceil(n_local).clamp(1, 16).min(per_gpu_cap)
        } else {
            (target_games / (n_local + n_remote))
                .clamp(16, per_gpu_cap)
                .min(target_games)
        }
    } else if allow_rollover {
        per_gpu_cap
    } else {
        target_games.div_ceil(n_local).max(1).min(per_gpu_cap)
    };

    let completed_len = AtomicUsize::new(initial_completed.len());
    let completed_mutex = Mutex::new(initial_completed);
    let active_local_total = AtomicUsize::new(0);

    {
        let mut local_pools = coord.local_v2_sp_pools.lock();
        // Prepare each shard's local ring pool and count retained rollover slots before launching threads.
        for (shard, local_pool) in shards.iter().zip(local_pools.iter_mut()) {
            let mut active_master_ptrs: Vec<usize> =
                vec![Arc::as_ptr(&shard.learner_eng) as usize];
            if let Some(ref spec) = cur_ctx.league_spec {
                for (e_opt, &p) in shard.opp_engines.iter().zip(spec.sampling_probs.iter()) {
                    if p > 0.0
                        && let Some(eng) = e_opt.as_ref()
                    {
                        active_master_ptrs.push(Arc::as_ptr(eng) as usize);
                    }
                }
            }
            local_pool.ring_pool.set_active_engines(&active_master_ptrs);
            {
                let st = coord.shared.0.lock();
                let mut to_release = Vec::new();
                for slot_opt in &mut local_pool.slots {
                    let keep = slot_opt.as_ref().is_some_and(|sl| {
                        master_participates
                            && allow_rollover
                            && sl.generation_id == generation_id
                            && sl.epoch_rev <= epoch_rev
                            && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                    });
                    if !keep && let Some(evicted) = slot_opt.take() {
                        to_release.push(evicted);
                    }
                }
                drop(st);
                for evicted in to_release {
                    let _ = evicted.release_rings_and_into_compact(&mut local_pool.ring_pool);
                }
            }
            if max_local_slots == 0 {
                let drained: Vec<_> = local_pool.slots.drain(..).flatten().collect();
                for sl in drained {
                    let _ = sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                }
            } else if local_pool.slots.len() < max_local_slots {
                local_pool.slots.resize_with(max_local_slots, || None);
            }
            let retained = local_pool.slots.iter().filter(|s| s.is_some()).count();
            active_local_total.fetch_add(retained, Ordering::Relaxed);
        }

        let run_shard_loop =
            |shard: &V2RolloutDeviceShard, local_pool: &mut LocalMasterV2SpPool| -> Result<()> {
                let mut active_local_count =
                    local_pool.slots.iter().filter(|s| s.is_some()).count();
                let mut leftover_drain_steps = 0usize;
                const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

                let drain_remote = || {
                    let mut batch_pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
                        Vec::new();
                    let cur_done = completed_len.load(Ordering::Acquire);
                    if cur_done >= target_games {
                        return;
                    }
                    let room = target_games.saturating_sub(cur_done);
                    {
                        let mut st = coord.shared.0.lock();
                        while batch_pkts.len() < room {
                            let Some(pkt) = st.v2_sp_inbox.pop_front() else {
                                break;
                            };
                            if pkt.generation_id == generation_id
                                && pkt.epoch_rev <= epoch_rev
                                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
                            {
                                batch_pkts.push((pkt, ctx));
                            }
                        }
                    }
                    if !batch_pkts.is_empty() {
                        let replayed = replay_v2_batch(batch_pkts);
                        if !replayed.is_empty() {
                            let mut comp = completed_mutex.lock();
                            let new_len = {
                                comp.extend(replayed);
                                comp.len()
                            };
                            completed_len.store(new_len, Ordering::Release);
                            drop(comp);
                            if new_len >= target_games {
                                coord.shared.1.notify_all();
                            }
                        }
                    }
                };

                loop {
                    if completed_len.load(Ordering::Acquire) < target_games {
                        drain_remote();
                    }
                    let still_need_for_epoch =
                        completed_len.load(Ordering::Acquire) < target_games;
                    if !still_need_for_epoch {
                        if !allow_rollover
                            || active_local_count == 0
                            || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                        {
                            break;
                        }
                        leftover_drain_steps += 1;
                    }

                    if still_need_for_epoch && max_local_slots > 0 {
                        let n_rem_now = coord.connected_workers();
                        let desired_cap = max_local_slots;
                        if local_pool.slots.len() < desired_cap {
                            local_pool.slots.resize_with(desired_cap, || None);
                        }
                        let done_now = completed_len.load(Ordering::Acquire);
                        let active_all = active_local_total.load(Ordering::Acquire);
                        let deficit = target_games.saturating_sub(done_now + active_all);
                        let can_spawn = if n_rem_now > 0 || !allow_rollover {
                            deficit.min(desired_cap.saturating_sub(active_local_count))
                        } else {
                            desired_cap.saturating_sub(active_local_count)
                        };

                        if can_spawn > 0 {
                            let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                            for (s_idx, s_opt) in
                                local_pool.slots.iter().take(desired_cap).enumerate()
                            {
                                if s_opt.is_none() {
                                    empty_slot_indices.push(s_idx);
                                    if empty_slot_indices.len() == can_spawn {
                                        break;
                                    }
                                }
                            }
                            if !empty_slot_indices.is_empty() {
                                let claimed_seeds = {
                                    let mut st = coord.shared.0.lock();
                                    let cap_total = if allow_rollover {
                                        (target_games.saturating_mul(2)
                                            + st.total_worker_envs().saturating_mul(2)
                                            + desired_cap.saturating_mul(n_local)
                                            + 32)
                                            .min(u32::MAX as usize)
                                            as u32
                                    } else {
                                        target_games.min(u32::MAX as usize) as u32
                                    };
                                    st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                                };
                                for (slot_idx, g_idx) in
                                    empty_slot_indices.into_iter().zip(claimed_seeds)
                                {
                                    let num_p = cfg.ruleset_mix.num_players();
                                    let def_lrn = if num_p == 3 {
                                        [true, true, true, false]
                                    } else {
                                        [true; 4]
                                    };
                                    let sl = ActiveV2RolloutSlot::new(
                                        0,
                                        epoch_rev,
                                        generation_id,
                                        0,
                                        g_idx,
                                        cfg,
                                        &shard.learner_eng,
                                        |idx| {
                                            shard
                                                .opp_engines
                                                .get(idx)
                                                .and_then(|o| o.as_ref())
                                                .cloned()
                                        },
                                        |rng| match cur_ctx.league_spec.as_ref() {
                                            Some(spec) => {
                                                spec.sample_table_opponents_for_players(num_p, rng)
                                            }
                                            None => ([None; 4], def_lrn),
                                        },
                                        &mut local_pool.ring_pool,
                                    );
                                    local_pool.slots[slot_idx] = Some(sl);
                                    active_local_count += 1;
                                    active_local_total.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }

                    if active_local_count == 0 {
                        if completed_len.load(Ordering::Acquire) >= target_games {
                            break;
                        }
                        let (lock, cvar) = &*coord.shared;
                        let mut st = lock.lock();
                        if st.v2_sp_inbox.is_empty()
                            && completed_len.load(Ordering::Acquire) < target_games
                        {
                            cvar.wait_for(&mut st, Duration::from_millis(20));
                        }
                        continue;
                    }

                    let done_slots = step_active_v2_rollout_slots(&mut local_pool.slots)?;
                    if !done_slots.is_empty() {
                        let mut to_replay_now: Vec<(
                            CompactV2SelfPlayGame,
                            Arc<V2SelfPlayEpochContext>,
                        )> = Vec::new();
                        for done_sl in done_slots {
                            active_local_count -= 1;
                            active_local_total.fetch_sub(1, Ordering::Relaxed);
                            let pkt =
                                done_sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                            let (accepted, ctx_opt) = {
                                let mut st = coord.shared.0.lock();
                                if pkt.epoch_rev == st.current_epoch_rev {
                                    st.sp_requeued_seeds.retain(|&s| s != pkt.game_idx);
                                }
                                let ins = st.sp_completed_keys.insert((pkt.epoch_rev, pkt.game_idx));
                                let ctx = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned();
                                (ins, ctx)
                            };
                            if accepted && let Some(ctx) = ctx_opt {
                                if completed_len.load(Ordering::Acquire) + to_replay_now.len()
                                    < target_games
                                {
                                    to_replay_now.push((pkt, ctx));
                                } else if allow_rollover {
                                    local_pool.overflow_packets.push_back(pkt);
                                }
                            }
                        }
                        if !to_replay_now.is_empty() {
                            let replayed = replay_v2_batch(to_replay_now);
                            if !replayed.is_empty() {
                                let mut comp = completed_mutex.lock();
                                let new_len = {
                                    comp.extend(replayed);
                                    comp.len()
                                };
                                completed_len.store(new_len, Ordering::Release);
                                drop(comp);
                                if new_len >= target_games {
                                    coord.shared.1.notify_all();
                                }
                            }
                        }
                    }
                }
                Ok(())
            };

        if shards.len() == 1 {
            run_shard_loop(&shards[0], &mut local_pools[0])?;
        } else {
            let results: Vec<Result<()>> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for (shard, pool) in shards.iter().zip(local_pools.iter_mut()) {
                    handles.push(sc.spawn(move || run_shard_loop(shard, pool)));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| bail!("V2 distributed rollout shard panicked"))
                    })
                    .collect()
            });
            for r in results {
                r?;
            }
        }
    }

    let mut completed_outcomes = completed_mutex.into_inner();
    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(hc, _)| hc.game_id);

    if let Some(lg) = league.as_mut() {
        for (out, ctx) in &completed_outcomes {
            let ctx_np = ctx.v2_sp_cfg.ruleset_mix.num_players();
            if ctx.epoch_rev != epoch_rev {
                let mut opp_ids: [Option<&str>; 4] = [None; 4];
                if let Some(ref spec) = ctx.league_spec {
                    for (s, opp_slot) in opp_ids.iter_mut().enumerate() {
                        if !out.is_learner[s]
                            && let Some(idx) = out.opp_indices[s]
                            && let Some((id_str, _)) = spec.entry_models.get(idx)
                        {
                            *opp_slot = Some(id_str.as_str());
                        }
                    }
                }
                lg.record_game_outcome_by_ids_for_players(
                    ctx_np,
                    &opp_ids,
                    &out.is_learner,
                    out.final_ranks,
                );
            } else {
                lg.record_game_outcome_for_players(
                    ctx_np,
                    &out.opp_indices,
                    &out.is_learner,
                    out.final_ranks,
                );
            }
        }
    }

    Ok(completed_outcomes.into_iter().map(|(hc, _)| hc).collect())
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games across one or more local
/// [`V2RolloutDeviceShard`] GPUs plus any connected remote WebSocket Workers.
pub fn run_v2_self_play_compact_hanchans_distributed_sharded(
    shards: &[V2RolloutDeviceShard],
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    if shards.is_empty() {
        bail!("run_v2_self_play_compact_hanchans_distributed_sharded requires >= 1 device shard");
    }
    let Some(coord) = coordinator else {
        return run_v2_self_play_compact_hanchans_sharded(shards, league, cfg);
    };
    let hanchans = collect_v2_compact_self_play_outcomes_distributed_sharded(
        shards,
        league,
        cfg,
        epoch_rev,
        generation_id,
        coord,
    )?;
    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games returning compact whole-Hanchan
/// [`Arc<V2CompactHanchanReplay>`] trajectories (`~6-12 KB/game`, retaining every occurred table kyoku).
pub fn run_v2_self_play_compact_hanchans_distributed(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    let opp_engines: Vec<Option<Arc<InferenceEngine>>> = league
        .as_ref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| Some(Arc::clone(e.client.engine())))
                .collect()
        })
        .unwrap_or_default();
    let shard = V2RolloutDeviceShard {
        learner_eng: Arc::clone(learner_eng),
        opp_engines,
    };
    run_v2_self_play_compact_hanchans_distributed_sharded(
        std::slice::from_ref(&shard),
        league,
        cfg,
        epoch_rev,
        generation_id,
        coordinator,
    )
}

// ============================================================================
// Coordinator-Backed Distributed 4-Seat Symmetric Duplicate Evaluation
// ============================================================================

pub(super) fn flush_dist_dup_aivat(
    awaiting: &mut Vec<ActiveDuplicateTable>,
    base_eng: &InferenceEngine,
    cand_rw: RankWeights,
    anchor_gating: InferenceGatingConfig,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if awaiting.is_empty() {
        return Vec::new();
    }
    awaiting.sort_unstable_by_key(|t| t.orig_flat_idx);
    let is_sanma = awaiting[0].game.rules.is_sanma();
    let p_cnt = awaiting[0].game.rules.active_players();
    let total_obs: usize = awaiting.iter().map(|t| t.aivat_obs.len()).sum();
    if total_obs > 0 {
        let total_tuples = total_obs / p_cnt;
        let mut tuple_slots = Vec::with_capacity(total_tuples);
        let mut flat_obs = Vec::with_capacity(total_obs);
        for (idx, tbl) in awaiting.iter().enumerate() {
            let tbl_tuples = tbl.aivat_obs.len() / p_cnt;
            for _ in 0..tbl_tuples {
                tuple_slots.push((idx, tbl.cand_seat));
            }
            flat_obs.extend_from_slice(&tbl.aivat_obs);
        }
        const AIVAT_CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; AIVAT_CHUNK];
        let rws = [cand_rw; AIVAT_CHUNK];
        let mut start = 0usize;
        let mut q_cursor = 0usize;
        while start < flat_obs.len() {
            let end = (start + AIVAT_CHUNK).min(flat_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_slots[q_cursor];
                q_cursor += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                awaiting[idx].cand_aivat_u_corr += du;
                awaiting[idx].cand_aivat_th_corr += dth;
            }
            start = end;
        }
    }

    std::mem::take(awaiting)
        .into_par_iter()
        .map(|tbl| {
            let orig_idx = tbl.orig_flat_idx;
            (orig_idx, finalize_duplicate_table(tbl))
        })
        .collect()
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets, dynamically distributing wall-set leases across one or more local Master
/// GPU shards plus any connected hot-pluggable WebSocket Workers.
pub fn evaluate_duplicate_4seat_distributed_sharded(
    shards: &[(&BatchClient, &BatchClient)],
    cfg: &DuplicateConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> DuplicateReport {
    assert!(
        !shards.is_empty(),
        "evaluate_duplicate_4seat_distributed_sharded requires >= 1 shard"
    );
    let Some(coord) = coordinator else {
        return evaluate_duplicate_4seat_sharded(shards, cfg);
    };
    let n = cfg.num_wall_sets;
    if n == 0 {
        return evaluate_duplicate_4seat_sharded(shards, cfg);
    }

    let cand_eng_0 = shards[0].0.engine();
    let base_eng_0 = shards[0].1.engine();
    let same_ptr_0 = Arc::ptr_eq(cand_eng_0, base_eng_0);

    // Publish DuplicateEval job to Coordinator
    let job_id = {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let jid = st.next_job_id;
        st.next_job_id += 1;

        let cur_rev = st.current_epoch_rev;
        let cand_w = cand_eng_0.export_weights();
        let challenger_key = st.register_model(cand_w, /*cache_on_disk=*/ false, cur_rev);
        let anchor_key = if same_ptr_0 {
            challenger_key.clone()
        } else {
            WorkerCoordinator::register_engine_memoized(&mut st, base_eng_0, false, true, cur_rev)
        };

        st.dup_job_id = jid;
        st.dup_total_wall_sets = n;
        st.dup_pending_wall_sets = (0..n as u32).collect();
        st.dup_leases.clear();
        st.dup_completed = (0..n).map(|_| None).collect();
        st.dup_completed_count = 0;

        st.active_job = ActiveJobSpec::DuplicateEval {
            job_id: jid,
            dup_cfg: *cfg,
            challenger_key,
            anchor_key,
        };
        st.broadcast_active_job();
        jid
    };

    let p_cnt = cfg.ruleset.active_players();
    let use_search = cfg
        .challenger_search
        .as_ref()
        .is_some_and(|s| s.sampler.num_worlds > 0);
    let any_v2_dup = shards.iter().any(|(c, b)| {
        c.engine().generation() == ModelGeneration::V2
            || b.engine().generation() == ModelGeneration::V2
    });
    let master_participates = coord.cfg.master_participates;
    let per_shard_cap = n.div_ceil(shards.len()).max(1);

    if any_v2_dup || use_search {
        let run_claimed_dup_shard = |candidate: &BatchClient, baseline: &BatchClient| {
            loop {
                let (done_cnt, batch_ws) = {
                    let mut st = coord.shared.0.lock();
                    if st.dup_completed_count >= n {
                        break;
                    }
                    let claim_n = if master_participates {
                        let base_c = if st.workers.is_empty() { 32 } else { 8 };
                        base_c.min(per_shard_cap)
                    } else {
                        0
                    };
                    let mut claimed = st.claim_dup_wall_sets_locked(claim_n);
                    if claimed.is_empty() && master_participates && st.dup_completed_count < n {
                        for rec in st.dup_leases.values() {
                            if rec.leased_at.elapsed() >= Duration::from_secs(5) {
                                for &ws in &rec.remaining_wall_sets {
                                    if st.dup_completed[ws as usize].is_none() && claimed.len() < 4
                                    {
                                        claimed.push(ws);
                                    }
                                }
                            }
                        }
                    }
                    (st.dup_completed_count, claimed)
                };
                if done_cnt >= n {
                    break;
                }
                if batch_ws.is_empty() {
                    let (lock, cvar) = &*coord.shared;
                    let mut st = lock.lock();
                    if st.dup_completed_count < n {
                        cvar.wait_for(&mut st, Duration::from_millis(25));
                    }
                    continue;
                }
                let computed: Vec<(u32, Vec<SingleDuplicateGameResult>)> = if any_v2_dup {
                    let mut flat_indices = Vec::with_capacity(batch_ws.len() * p_cnt);
                    for &ws_idx in &batch_ws {
                        let base_f = (ws_idx as usize) * p_cnt;
                        for s in 0..p_cnt {
                            flat_indices.push(base_f + s);
                        }
                    }
                    let flat_results = play_duplicate_v2_or_crossgen_indices(
                        &flat_indices,
                        candidate.engine(),
                        baseline.engine(),
                        cfg,
                    );
                    let mut by_ws: HashMap<u32, Vec<Option<SingleDuplicateGameResult>>> =
                        HashMap::new();
                    for (f_idx, res) in flat_results {
                        let ws_idx = (f_idx / p_cnt) as u32;
                        let seat = f_idx % p_cnt;
                        by_ws.entry(ws_idx).or_insert_with(|| vec![None; p_cnt])[seat] = Some(res);
                    }
                    by_ws
                        .into_iter()
                        .filter_map(|(ws_idx, arr)| {
                            arr.iter()
                                .all(Option::is_some)
                                .then(|| (ws_idx, arr.into_iter().map(Option::unwrap).collect()))
                        })
                        .collect()
                } else {
                    batch_ws
                        .into_par_iter()
                        .map(|ws_idx| {
                            let wall_seed = cfg
                                .base_seed
                                .wrapping_add((ws_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                            let mut cluster = Vec::with_capacity(p_cnt);
                            for s in 0..(p_cnt as u8) {
                                cluster.push(play_duplicate_game(
                                    wall_seed, s, candidate, baseline, cfg,
                                ));
                            }
                            (ws_idx, cluster)
                        })
                        .collect()
                };
                let mut notify_done = false;
                {
                    let mut st = coord.shared.0.lock();
                    if st.dup_job_id == job_id {
                        for (ws_idx, cluster) in computed {
                            let idx = ws_idx as usize;
                            if idx < st.dup_completed.len() && st.dup_completed[idx].is_none() {
                                st.dup_completed[idx] = Some(cluster);
                                st.dup_completed_count += 1;
                            }
                        }
                        if st.dup_completed_count >= n {
                            notify_done = true;
                        }
                    }
                }
                if notify_done {
                    coord.shared.1.notify_all();
                }
            }
        };
        if shards.len() == 1 {
            run_claimed_dup_shard(shards[0].0, shards[0].1);
        } else {
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for &(c_cli, b_cli) in shards {
                    handles.push(sc.spawn(move || run_claimed_dup_shard(c_cli, b_cli)));
                }
                for h in handles {
                    h.join()
                        .expect("distributed duplicate shard thread panicked");
                }
            });
        }
    } else {
        // Vectorized rolling lockstep path on Master shard(s) alongside remote Workers
        let cand_rw = cfg.ruleset.rank_weights;
        let base_rw = if cfg.anchor_zero_cond {
            if cfg.ruleset.is_sanma() {
                RankWeights::TENHOU_SANMA
            } else {
                RankWeights::TENHOU
            }
        } else {
            cfg.ruleset.rank_weights
        };
        let max_slots = if !master_participates {
            0
        } else {
            (p_cnt * per_shard_cap).min(MAX_CONCURRENT_DUPLICATE_GAMES)
        };

        let store_flushed_local = |flushed: Vec<(usize, SingleDuplicateGameResult)>,
                                   partials: &mut HashMap<
            usize,
            Vec<Option<SingleDuplicateGameResult>>,
        >| {
            if flushed.is_empty() {
                return;
            }
            let mut completed_clusters = Vec::new();
            for (flat_idx, res) in flushed {
                let set_idx = flat_idx / p_cnt;
                let seat = flat_idx % p_cnt;
                let entry = partials.entry(set_idx).or_insert_with(|| vec![None; p_cnt]);
                entry[seat] = Some(res);
                if entry.iter().all(Option::is_some) {
                    let full = partials.remove(&set_idx).unwrap();
                    completed_clusters.push((
                        set_idx,
                        full.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
                    ));
                }
            }
            if !completed_clusters.is_empty() {
                let mut notify_done = false;
                {
                    let mut st = coord.shared.0.lock();
                    if st.dup_job_id == job_id {
                        for (set_idx, cluster) in completed_clusters {
                            if set_idx < st.dup_completed.len()
                                && st.dup_completed[set_idx].is_none()
                            {
                                st.dup_completed[set_idx] = Some(cluster);
                                st.dup_completed_count += 1;
                            }
                        }
                        if st.dup_completed_count >= n {
                            notify_done = true;
                        }
                    }
                }
                if notify_done {
                    coord.shared.1.notify_all();
                }
            }
        };

        let run_v1_rolling_shard = |candidate: &BatchClient, baseline: &BatchClient| {
            let cand_eng = candidate.engine();
            let base_eng = baseline.engine();
            let same_engine =
                Arc::ptr_eq(cand_eng, base_eng) && !cfg.anchor_zero_cond && cfg.gating == cfg.anchor_gating;
            let mut slots: Vec<Option<ActiveDuplicateTable>> =
                (0..max_slots).map(|_| None).collect();
            let mut active_slots = 0usize;
            let mut local_flat_queue: VecDeque<usize> = VecDeque::new();
            let mut local_partial_quads: HashMap<usize, Vec<Option<SingleDuplicateGameResult>>> =
                HashMap::new();
            let mut awaiting_aivat: Vec<ActiveDuplicateTable> =
                Vec::with_capacity(AIVAT_FLUSH_THRESHOLD_TABLES + 32);
            let mut backup_dispatched: HashSet<u32> = HashSet::new();

            loop {
                let all_done = {
                    let st = coord.shared.0.lock();
                    st.dup_completed_count >= n
                };
                if all_done {
                    break;
                }

                if max_slots > 0 {
                    let target_active = if coord.connected_workers() > 0 {
                        max_slots.min(256)
                    } else {
                        max_slots
                    };
                    if active_slots + local_flat_queue.len() < target_active {
                        let need_ws = ((target_active - (active_slots + local_flat_queue.len()))
                            / p_cnt)
                            .clamp(1, 32);
                        let claimed_ws = {
                            let mut st = coord.shared.0.lock();
                            let mut c = st.claim_dup_wall_sets_locked(need_ws);
                            if c.is_empty()
                                && active_slots == 0
                                && local_flat_queue.is_empty()
                                && awaiting_aivat.is_empty()
                                && st.dup_completed_count < n
                            {
                                for rec in st.dup_leases.values() {
                                    if rec.leased_at.elapsed() >= Duration::from_secs(3) {
                                        for &ws in &rec.remaining_wall_sets {
                                            if st.dup_completed[ws as usize].is_none()
                                                && !backup_dispatched.contains(&ws)
                                                && c.len() < 16
                                            {
                                                backup_dispatched.insert(ws);
                                                c.push(ws);
                                            }
                                        }
                                    }
                                }
                            }
                            c
                        };
                        for ws in claimed_ws {
                            let base_flat = (ws as usize) * p_cnt;
                            for s in 0..p_cnt {
                                local_flat_queue.push_back(base_flat + s);
                            }
                        }
                    }

                    if !local_flat_queue.is_empty() && active_slots < max_slots {
                        let mut to_init = Vec::new();
                        for (slot_idx, slot_opt) in slots.iter().enumerate() {
                            if slot_opt.is_none() {
                                if let Some(flat_idx) = local_flat_queue.pop_front() {
                                    to_init.push((slot_idx, flat_idx));
                                } else {
                                    break;
                                }
                            }
                        }
                        let inited: Vec<(usize, ActiveDuplicateTable)> = to_init
                            .into_par_iter()
                            .map(|(s_idx, f_idx)| (s_idx, init_duplicate_table(f_idx, cfg)))
                            .collect();
                        for (s_idx, tbl) in inited {
                            slots[s_idx] = Some(tbl);
                            active_slots += 1;
                        }
                    }
                }

                if active_slots == 0 {
                    if !awaiting_aivat.is_empty() {
                        let flushed = flush_dist_dup_aivat(
                            &mut awaiting_aivat,
                            base_eng,
                            cand_rw,
                            cfg.anchor_gating,
                        );
                        store_flushed_local(flushed, &mut local_partial_quads);
                        continue;
                    }
                    let (lock, cvar) = &*coord.shared;
                    let mut st = lock.lock();
                    if st.dup_completed_count < n {
                        cvar.wait_for(&mut st, Duration::from_millis(20));
                    }
                    continue;
                }

                let first_pass: Vec<(usize, Option<PendingDupDecision>)> = slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(slot_idx, slot_opt)| {
                        slot_opt
                            .as_mut()
                            .map(|tbl| (slot_idx, advance_duplicate_table_to_neural(slot_idx, tbl)))
                    })
                    .collect();

                let mut pending = Vec::with_capacity(active_slots);
                for (slot_idx, dec_opt) in first_pass {
                    if let Some(dec) = dec_opt {
                        pending.push(dec);
                    } else {
                        let done_tbl = slots[slot_idx].take().expect("finished dup slot occupied");
                        active_slots -= 1;
                        awaiting_aivat.push(done_tbl);
                    }
                }

                if awaiting_aivat.len() >= AIVAT_FLUSH_THRESHOLD_TABLES
                    || (active_slots == 0 && !awaiting_aivat.is_empty())
                {
                    let flushed = flush_dist_dup_aivat(
                        &mut awaiting_aivat,
                        base_eng,
                        cand_rw,
                        cfg.anchor_gating,
                    );
                    store_flushed_local(flushed, &mut local_partial_quads);
                }

                if pending.is_empty() {
                    continue;
                }

                let p_len = pending.len();
                let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; max_slots];

                if same_engine {
                    let mut pubs = Vec::with_capacity(p_len);
                    let mut masks = Vec::with_capacity(p_len);
                    for req in &pending {
                        pubs.push(req.pub_obs.clone());
                        masks.push(req.legal_mask);
                    }
                    let outs = forward_dup_chunked(cand_eng, &pubs, &masks, cand_rw, cfg.gating);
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
                        let c_outs =
                            forward_dup_chunked(cand_eng, &c_pubs, &c_masks, cand_rw, cfg.gating);
                        for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                            chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                        }
                    }
                    if !b_reqs.is_empty() {
                        let b_outs = forward_dup_chunked(
                            base_eng,
                            &b_pubs,
                            &b_masks,
                            base_rw,
                            cfg.anchor_gating,
                        );
                        for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                            chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                        }
                    }
                }

                slots
                    .par_iter_mut()
                    .zip(chosen_by_slot.into_par_iter())
                    .for_each(|(slot_opt, act_opt)| {
                        if let (Some(tbl), Some((seat, chosen))) = (slot_opt.as_mut(), act_opt) {
                            let ok = tbl.game.kyoku.apply_action(seat, chosen);
                            debug_assert!(ok, "greedy legal action must always succeed");
                        }
                    });
            }
        };
        if shards.len() == 1 {
            run_v1_rolling_shard(shards[0].0, shards[0].1);
        } else {
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for &(c_cli, b_cli) in shards {
                    handles.push(sc.spawn(move || run_v1_rolling_shard(c_cli, b_cli)));
                }
                for h in handles {
                    h.join()
                        .expect("V1 rolling distributed duplicate shard thread panicked");
                }
            });
        }
    }

    // Collect `0..n` completed wall-set clusters in exact deterministic order
    let raw_outcomes: Vec<SingleDuplicateGameResult> = {
        let mut st = coord.shared.0.lock();
        let mut flat = Vec::with_capacity(p_cnt * n);
        for (ws_idx, slot) in st.dup_completed.iter_mut().enumerate().take(n) {
            let cluster = slot
                .take()
                .unwrap_or_else(|| panic!("duplicate wall_set {ws_idx} missing at finalize"));
            flat.extend(cluster);
        }
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        flat
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets, dynamically distributing wall-set leases across Master + any connected
/// hot-pluggable WebSocket Workers with automatic disconnect requeueing and speculative tail backup.
pub fn evaluate_duplicate_4seat_distributed(
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> DuplicateReport {
    let shards = [(candidate, baseline)];
    evaluate_duplicate_4seat_distributed_sharded(&shards, cfg, coordinator)
}
