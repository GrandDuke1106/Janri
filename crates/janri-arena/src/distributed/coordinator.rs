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

use crate::duplicate::SingleDuplicateGameResult;
use crate::league::LeagueSamplingSpec;
use crate::runner::{
    ActiveSelfPlayTable, CompactSelfPlayGame, CompletedGameOutcome, SelfPlayConfig,
};
use crate::v2_runner::{
    ActiveV2RolloutSlot, CompactV2SelfPlayGame, V2MultiEngineRingPool, V2SelfPlayConfig,
};
use anyhow::{Context, Result};
use crossbeam_channel::{Sender, unbounded};
use janri_nn::{InferenceEngine, JanriWeights, SafetensorsDtype};
use parking_lot::{Condvar, Mutex};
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
use super::{DISTRIBUTED_PROTOCOL_VERSION, WORKER_THREAD_STACK_BYTES};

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

pub(super) struct LazyModelBlob {
    pub(super) weights: JanriWeights,
    pub(super) wire_dtype: SafetensorsDtype,
    pub(super) cache_on_disk: AtomicBool,
    pub(super) created_epoch_rev: u64,
    pub(super) last_used_epoch_rev: AtomicU64,
    pub(super) raw_st: OnceLock<Arc<Vec<u8>>>,
    pub(super) compressed_gz: OnceLock<Arc<Vec<u8>>>,
    pub(super) delta_gz_by_base: Mutex<HashMap<String, Arc<Vec<u8>>>>,
}

impl LazyModelBlob {
    #[inline]
    pub(super) fn touch(&self, epoch_rev: u64) {
        self.last_used_epoch_rev
            .fetch_max(epoch_rev, Ordering::Relaxed);
    }

    pub(super) fn raw_safetensors_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.raw_st.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = Arc::new(self.weights.to_safetensors_bytes(self.wire_dtype, false)?);
        let _ = self.raw_st.set(Arc::clone(&st_bytes));
        Ok(st_bytes)
    }

    pub(super) fn compressed_bytes(&self) -> Result<Arc<Vec<u8>>> {
        if let Some(existing) = self.compressed_gz.get() {
            return Ok(Arc::clone(existing));
        }
        let st_bytes = self.raw_safetensors_bytes()?;
        let gz = Arc::new(gzip_compress_fast(&st_bytes)?);
        let _ = self.compressed_gz.set(Arc::clone(&gz));
        Ok(gz)
    }

    pub(super) fn delta_compressed_bytes(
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
pub(super) struct SelfPlayEpochContext {
    pub(super) epoch_rev: u64,
    pub(super) generation_id: u64,
    pub(super) sp_cfg: SelfPlayConfig,
    pub(super) league_spec: Option<LeagueSamplingSpec>,
}

#[derive(Clone)]
pub(super) struct V2SelfPlayEpochContext {
    pub(super) epoch_rev: u64,
    pub(super) generation_id: u64,
    pub(super) v2_sp_cfg: V2SelfPlayConfig,
    pub(super) league_spec: Option<LeagueSamplingSpec>,
    pub(super) opp_is_v2: Vec<bool>,
}

pub(super) struct SpLeaseRecord {
    pub(super) worker_id: u64,
    pub(super) owner_instance_id: u64,
    pub(super) job_id: u64,
    pub(super) epoch_rev: u64,
    pub(super) remaining_seeds: Vec<u32>,
    pub(super) leased_at: Instant,
    pub(super) disconnected_at: Option<Instant>,
}

pub(super) struct DupLeaseRecord {
    pub(super) worker_id: u64,
    pub(super) job_id: u64,
    pub(super) remaining_wall_sets: Vec<u32>,
    pub(super) leased_at: Instant,
}

pub(super) struct ConnectedWorkerHandle {
    pub(super) worker_id: u64,
    pub(super) instance_id: u64,
    pub(super) worker_name: String,
    pub(super) num_envs: usize,
    pub(super) outbound_tx: Sender<CoordToWorkerMsg>,
}

pub(super) struct CoordSharedState {
    pub(super) wire_dtype: SafetensorsDtype,
    pub(super) active_job: ActiveJobSpec,
    pub(super) next_job_id: u64,
    pub(super) next_lease_id: u64,
    pub(super) sp_reconnect_grace: Duration,

    // Lazy-compressed model registry + immutable league/anchor hash memoization + XOR delta baselines
    pub(super) models: HashMap<String, Arc<LazyModelBlob>>,
    pub(super) league_hash_memo: HashMap<(String, u64), String>,
    pub(super) cached_ptr_hashes: HashMap<usize, String>,
    pub(super) published_learner_key: Option<String>,
    pub(super) published_learner_prev_key: Option<String>,
    pub(super) published_learner_sync_rev: u64,
    pub(super) published_learner_gen_id: u64,
    pub(super) protected_bases_by_oracle: [(Option<String>, Option<String>); 2],
    pub(super) delta_transfers_served: u64,
    pub(super) full_transfers_served: u64,
    pub(super) delta_bytes_served: u64,
    pub(super) full_bytes_served: u64,

    // Connected workers
    pub(super) workers: HashMap<u64, ConnectedWorkerHandle>,

    // Self-play job state & decoupled `max_sp_epoch_lag` rollover buffer
    pub(super) max_sp_epoch_lag: u64,
    pub(super) current_epoch_rev: u64,
    pub(super) current_generation_id: u64,
    pub(super) sp_target_games: usize,
    pub(super) sp_next_game_idx: u32,
    pub(super) sp_backup_cursor: usize,
    pub(super) sp_requeued_seeds: VecDeque<u32>,
    pub(super) sp_leases: HashMap<u64, SpLeaseRecord>,
    pub(super) revoked_lease_ids: VecDeque<u64>,
    pub(super) revoked_lease_set: HashSet<u64>,
    pub(super) sp_contexts: HashMap<u64, Arc<SelfPlayEpochContext>>,
    pub(super) sp_inbox: VecDeque<CompactSelfPlayGame>,
    pub(super) v2_sp_contexts: HashMap<u64, Arc<V2SelfPlayEpochContext>>,
    pub(super) v2_sp_inbox: VecDeque<CompactV2SelfPlayGame>,
    pub(super) sp_completed_keys: HashSet<(u64, u32)>,

    // Duplicate evaluation job state
    pub(super) dup_job_id: u64,
    pub(super) dup_total_wall_sets: usize,
    pub(super) dup_pending_wall_sets: VecDeque<u32>,
    pub(super) dup_leases: HashMap<u64, DupLeaseRecord>,
    pub(super) dup_completed: Vec<Option<Vec<SingleDuplicateGameResult>>>,
    pub(super) dup_completed_count: usize,
}

impl CoordSharedState {
    pub(super) fn new(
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

    pub(super) fn register_model(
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

    pub(super) fn prune_stale_transient_models(&mut self, min_keep_epoch_rev: u64) {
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

    pub(super) fn broadcast_active_job(&self) {
        let msg = CoordToWorkerMsg::JobUpdate {
            job: self.active_job.clone(),
        };
        for w in self.workers.values() {
            let _ = w.outbound_tx.send(msg.clone());
        }
    }

    pub(super) fn total_worker_envs(&self) -> usize {
        self.workers.values().map(|w| w.num_envs.max(1)).sum()
    }

    pub(super) fn record_revoked_lease(&mut self, lease_id: u64) {
        if self.revoked_lease_set.insert(lease_id) {
            self.revoked_lease_ids.push_back(lease_id);
            while self.revoked_lease_ids.len() > 4096 {
                if let Some(old) = self.revoked_lease_ids.pop_front() {
                    self.revoked_lease_set.remove(&old);
                }
            }
        }
    }

    pub(super) fn reap_expired_sp_leases_locked(&mut self, grace: Duration) -> usize {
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

    pub(super) fn resume_worker_instance_leases(
        &mut self,
        new_worker_id: u64,
        instance_id: u64,
    ) -> usize {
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

    pub(super) fn reap_idle_worker_orphan_sp_leases_locked(&mut self, worker_id: u64) -> usize {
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

    pub(super) fn claim_sp_seeds_locked(&mut self, max_items: usize, cap_total: u32) -> Vec<u32> {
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

    pub(super) fn claim_dup_wall_sets_locked(&mut self, max_items: usize) -> Vec<u32> {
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

    pub(super) fn disconnect_worker_leases(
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

pub(super) struct LocalSpTableSlot {
    pub(super) epoch_rev: u64,
    pub(super) generation_id: u64,
    pub(super) game_idx: u32,
    pub(super) opp_engines: [Option<Arc<InferenceEngine>>; 4],
    pub(super) opp_ids: [Option<String>; 4],
    pub(super) tbl: ActiveSelfPlayTable,
}

pub(super) type LocalFinalizedSpOutcome =
    (CompletedGameOutcome, u64, u64, u32, [Option<String>; 4]);

#[derive(Default)]
pub(super) struct LocalMasterSpPool {
    pub(super) slots: Vec<Option<LocalSpTableSlot>>,
    pub(super) overflow_outcomes: VecDeque<LocalFinalizedSpOutcome>,
}

pub(super) struct LocalMasterV2SpPool {
    pub(super) ring_pool: V2MultiEngineRingPool,
    pub(super) slots: Vec<Option<ActiveV2RolloutSlot>>,
    pub(super) overflow_packets: VecDeque<CompactV2SelfPlayGame>,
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

pub(super) enum OutcomeAttribution {
    Remote(Arc<SelfPlayEpochContext>),
    Local([Option<String>; 4]),
}

/// Persistent WebSocket Coordinator managing hot-pluggable local, LAN, and WAN GPU Workers.
pub struct WorkerCoordinator {
    pub(super) cfg: WorkerCoordinatorConfig,
    pub(super) local_addr: SocketAddr,
    pub(super) shared: Arc<(Mutex<CoordSharedState>, Condvar)>,
    pub(super) local_sp_pool: Mutex<LocalMasterSpPool>,
    pub(super) local_v2_sp_pools: Mutex<Vec<LocalMasterV2SpPool>>,
    pub(super) connected_count: Arc<AtomicUsize>,
    pub(super) shutdown: Arc<AtomicBool>,
    pub(super) accept_thread: Option<JoinHandle<()>>,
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
    pub(super) fn register_engine_memoized(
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
                // AND `(epoch_rev, game_idx)` deduplication across persistent-compute reconnects.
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
            let (expected_job_id, games_per_ws) = {
                let st = shared.0.lock();
                match &st.active_job {
                    ActiveJobSpec::DuplicateEval { dup_cfg, .. } if st.dup_job_id != 0 => {
                        (st.dup_job_id, dup_cfg.ruleset.active_players())
                    }
                    // No active duplicate eval (e.g. `Idle`): silently drop stale tail frames.
                    _ => return Ok(()),
                }
            };
            let Some((job_id, lease_id, items)) =
                decode_duplicate_batch_frame(bin, games_per_ws, expected_job_id)?
            else {
                return Ok(());
            };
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
