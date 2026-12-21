//! Prioritized Fictitious Self-Play (PFSP) historical snapshot league (`OpponentLeague`)
//! with 4-player pairwise Elo tracking and non-pinned FIFO eviction.

use crate::batcher::{BatchClient, MultiModelBatchQueue};
use janri_nn::InferenceEngine;
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

const INITIAL_ELO: f64 = 1500.0;
const PAIRWISE_ELO_K: f64 = 8.0; // 24.0 / 3 pairwise matchups per 4-player Hanchan
const WIN_SCORE_EMA_ALPHA: f64 = 0.10;

/// Historical opponent snapshot stored inside [`OpponentLeague`].
#[derive(Clone, Debug)]
pub struct LeagueEntry {
    pub id: String,
    pub client: BatchClient,
    pub games_played: u64,
    /// Learner's normalized `[0, 1]` pairwise win-rate EMA against this snapshot (initialized `0.5`).
    /// Lower values mean the learner struggles against this snapshot, increasing its PFSP sampling weight.
    pub win_score_ema: f64,
    pub elo: f64,
    pub pinned: bool,
    /// Whether this pinned snapshot acts as a fixed baseline examiner guaranteed at least
    /// `SeatAssignmentConfig::examiner_floor_prob` share of non-learner opponent draws.
    pub is_examiner: bool,
    /// Monotonic insertion sequence number used for stratified historical era milestone retention.
    pub snapshot_seq: u64,
}

impl LeagueEntry {
    /// Raw unnormalized PFSP weight `((1.0 - win_score_ema).clamp(0.05, 0.98)).powf(pfsp_power)`.
    #[inline]
    pub fn pfsp_weight(&self, pfsp_power: f64) -> f64 {
        (1.0 - self.win_score_ema)
            .clamp(0.05, 0.98)
            .powf(pfsp_power)
    }
}

const fn default_active_cohort_size() -> usize {
    4
}

/// Table seat assignment, PFSP opponent sampling, examiner floor, and active cohort hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SeatAssignmentConfig {
    /// Per-seat probability of assigning the active learner (`0.75` for v2 R-NaD, `0.55` for v1 PPO).
    pub self_play_seat_prob: f32,
    /// PFSP exponent (`2.0` default) applied to `(1.0 - win_score_ema).clamp(0.05, 0.98)`.
    pub pfsp_power: f64,
    /// Minimum number of learner seats guaranteed per table (`1..=4`, default `1`).
    pub min_learner_seats: usize,
    /// Minimum probability (`0.0..=1.0`) among non-learner opponent draws reserved for baseline examiner
    /// (or pinned) snapshots. Prevents cyclic self-play drift when `win_score_ema` rises above `0.80`.
    /// Dynamically adjustable across epochs via [`OpponentLeague::set_examiner_floor_prob`].
    #[serde(default)]
    pub examiner_floor_prob: f64,
    /// Maximum number of non-pinned historical PFSP snapshots activated per epoch cohort (`0` = all active).
    /// Concentrating each epoch onto `pinned + K` active models coalesces GPU micro-batches across 32 Rayon threads.
    #[serde(default = "default_active_cohort_size")]
    pub active_cohort_size: usize,
}

impl SeatAssignmentConfig {
    /// Default `Janri v2` Soft-VRPO self-play / PFSP balance (`85%` current QRE self-play seat probability, `~15%` recent PFSP historical snapshots, `2` active cohort).
    pub const fn v2_vrpo() -> Self {
        Self {
            self_play_seat_prob: 0.85,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.20,
            active_cohort_size: 2,
        }
    }

    /// Legacy `Janri v2` R-NaD self-play / PFSP balance (`75%` learner seat probability, `25%` examiner floor, `4` active cohort).
    pub const fn v2_rnad() -> Self {
        Self {
            self_play_seat_prob: 0.75,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.25,
            active_cohort_size: 4,
        }
    }

    /// Default `Janri v1` PPO self-play / PFSP balance (`55%` learner seat probability, `35%` examiner floor, `4` active cohort).
    pub const fn v1_ppo() -> Self {
        Self {
            self_play_seat_prob: 0.55,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.35,
            active_cohort_size: 4,
        }
    }
}

impl Default for SeatAssignmentConfig {
    fn default() -> Self {
        Self::v2_rnad()
    }
}

/// Lightweight serializable PFSP opponent sampling specification sent to distributed self-play Workers.
///
/// Guarantees bit-for-bit identical per-table `(opp_indices, is_learner)` `ChaCha8Rng` draws on Workers
/// and Coordinator CPU replay without shipping inactive historical snapshots over the network.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LeagueSamplingSpec {
    pub min_learner_seats: usize,
    pub self_play_seat_prob: f32,
    /// `(snapshot_id, model_content_hash)` for each entry `0..N` in `OpponentLeague::entries()`.
    /// Entries with `sampling_probs[i] == 0.0` are inactive in this epoch's cohort and never need downloading.
    pub entry_models: Vec<(String, String)>,
    pub sampling_probs: Vec<f64>,
}

impl LeagueSamplingSpec {
    /// Sample `(opp_indices, is_learner)` identically to [`OpponentLeague::sample_table_opponents`].
    pub fn sample_table_opponents(&self, rng: &mut impl Rng) -> ([Option<usize>; 4], [bool; 4]) {
        self.sample_table_opponents_for_players(4, rng)
    }

    /// Sample `(opp_indices, is_learner)` for `num_players` active seats (`3` in Sanma, `4` in 4P),
    /// keeping dummy seat `3` fixed to `(None, false)` when `num_players == 3`.
    pub fn sample_table_opponents_for_players(
        &self,
        num_players: u8,
        rng: &mut impl Rng,
    ) -> ([Option<usize>; 4], [bool; 4]) {
        sample_table_opponents_from_probs(
            num_players,
            self.min_learner_seats,
            self.self_play_seat_prob,
            self.entry_models.len(),
            &self.sampling_probs,
            rng,
        )
    }
}

fn sample_table_opponents_from_probs(
    num_players: u8,
    min_learner_seats: usize,
    self_play_seat_prob: f32,
    num_entries: usize,
    weights: &[f64],
    rng: &mut impl Rng,
) -> ([Option<usize>; 4], [bool; 4]) {
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };
    let min_learners = min_learner_seats.min(p_cnt);
    if num_entries == 0 || min_learners >= p_cnt || self_play_seat_prob >= 1.0 {
        let mut all_learners = [false; 4];
        for flag in &mut all_learners[..p_cnt] {
            *flag = true;
        }
        return ([None; 4], all_learners);
    }

    let p_self = self_play_seat_prob.clamp(0.0, 1.0);
    let mut is_learner = [false; 4];
    let mut learner_count = 0usize;
    for flag in &mut is_learner[..p_cnt] {
        if rng.random::<f32>() < p_self {
            *flag = true;
            learner_count += 1;
        }
    }

    if learner_count < min_learners {
        let mut non_learners = [0usize; 4];
        let mut n_non = 0usize;
        for (s, &flag) in is_learner[..p_cnt].iter().enumerate() {
            if !flag {
                non_learners[n_non] = s;
                n_non += 1;
            }
        }
        let needed = min_learners - learner_count;
        for i in 0..needed.min(n_non) {
            let swap_idx = rng.random_range(i..n_non);
            non_learners.swap(i, swap_idx);
            is_learner[non_learners[i]] = true;
        }
    }

    if is_learner[..p_cnt].iter().all(|&b| b) {
        return ([None; 4], is_learner);
    }

    let total_w: f64 = weights.iter().sum();
    let mut opp_indices = [None; 4];
    for seat in 0..p_cnt {
        if !is_learner[seat] {
            let chosen = if total_w > 0.0 {
                let target = rng.random::<f64>() * total_w;
                let mut cum = 0.0;
                let mut pick = num_entries - 1;
                for (idx, &w) in weights.iter().enumerate() {
                    cum += w;
                    if target < cum {
                        pick = idx;
                        break;
                    }
                }
                pick
            } else {
                rng.random_range(0..num_entries)
            };
            opp_indices[seat] = Some(chosen);
        }
    }

    (opp_indices, is_learner)
}

/// Historical opponent pool supporting PFSP matchup sampling, configurable examiner floor,
/// single-thread multi-model GPU micro-batching, and 4-player pairwise Elo tracking.
#[derive(Clone, Debug)]
pub struct OpponentLeague {
    max_snapshots: usize,
    cfg: SeatAssignmentConfig,
    entries: Vec<LeagueEntry>,
    active_mask: Vec<bool>,
    batch_queue: Option<MultiModelBatchQueue>,
    learner_elo: f64,
    next_snapshot_seq: u64,
}

impl OpponentLeague {
    pub fn new(max_snapshots: usize, cfg: SeatAssignmentConfig) -> Self {
        Self {
            max_snapshots,
            cfg,
            entries: Vec::with_capacity(max_snapshots),
            active_mask: Vec::with_capacity(max_snapshots),
            batch_queue: None,
            learner_elo: INITIAL_ELO,
            next_snapshot_seq: 0,
        }
    }

    /// Attach a shared single-thread [`MultiModelBatchQueue`] so all current and future historical
    /// league snapshots execute coalesced `forward_batch` passes on GPU instead of `Batch = 1` mutex calls.
    pub fn enable_batch_queue(&mut self, max_batch_size: usize, max_wait_micros: u64) {
        let mq = MultiModelBatchQueue::new(max_batch_size, max_wait_micros);
        for entry in &mut self.entries {
            let eng = Arc::clone(entry.client.engine());
            entry.client = mq.client_for(eng);
        }
        self.batch_queue = Some(mq);
    }

    #[inline]
    pub fn batch_queue(&self) -> Option<&MultiModelBatchQueue> {
        self.batch_queue.as_ref()
    }

    /// Dynamically adjust `examiner_floor_prob` (`0.0..=1.0`), e.g. for per-epoch linear/cosine annealing.
    #[inline]
    pub fn set_examiner_floor_prob(&mut self, floor_prob: f64) {
        self.cfg.examiner_floor_prob = floor_prob.clamp(0.0, 1.0);
    }

    #[inline]
    pub fn examiner_floor_prob(&self) -> f64 {
        self.cfg.examiner_floor_prob
    }

    #[inline]
    pub fn set_learner_elo(&mut self, elo: f64) {
        self.learner_elo = elo;
    }

    /// Restore persisted `games_played`, `win_score_ema`, and `elo` for an entry by `id` (used by `--resume`).
    pub fn restore_entry_stats(
        &mut self,
        id: &str,
        games_played: u64,
        win_score_ema: f64,
        elo: f64,
    ) -> bool {
        for entry in &mut self.entries {
            if entry.id == id {
                entry.games_played = games_played;
                entry.win_score_ema = win_score_ema.clamp(0.0, 1.0);
                entry.elo = elo;
                return true;
            }
        }
        false
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of non-pinned, non-examiner historical snapshots currently in the league.
    pub fn non_pinned_count(&self) -> usize {
        self.entries
            .iter()
            .filter(|e| !e.pinned && !e.is_examiner)
            .count()
    }

    /// Whether the league currently holds any baseline examiner or pinned initial `t=0` seed entry.
    pub fn has_retirable_examiner(&self) -> bool {
        self.entries
            .iter()
            .any(|e| e.is_examiner || (e.pinned && e.snapshot_seq == 0))
    }

    /// Retire and physically remove all baseline examiners (and any pinned `t=0` warm-start seed)
    /// once the historical `v2` snapshot pool has matured, freeing GPU VRAM and returning `100%`
    /// of opponent seats to pure post-warm-start snapshots.
    pub fn retire_examiners(&mut self) -> usize {
        let before = self.entries.len();
        let mut new_entries = Vec::with_capacity(before);
        let mut new_active = Vec::with_capacity(before);
        for (idx, entry) in self.entries.drain(..).enumerate() {
            let should_retire = entry.is_examiner || (entry.pinned && entry.snapshot_seq == 0);
            if !should_retire {
                let act = self.active_mask.get(idx).copied().unwrap_or(true);
                new_entries.push(entry);
                new_active.push(act);
            }
        }
        self.entries = new_entries;
        self.active_mask = new_active;
        self.cfg.examiner_floor_prob = 0.0;
        before.saturating_sub(self.entries.len())
    }

    #[inline]
    pub fn max_snapshots(&self) -> usize {
        self.max_snapshots
    }

    #[inline]
    pub fn config(&self) -> &SeatAssignmentConfig {
        &self.cfg
    }

    #[inline]
    pub fn learner_elo(&self) -> f64 {
        self.learner_elo
    }

    #[inline]
    pub fn entries(&self) -> &[LeagueEntry] {
        &self.entries
    }

    #[inline]
    pub fn entries_mut(&mut self) -> &mut [LeagueEntry] {
        &mut self.entries
    }

    /// Normalized PFSP sampling probabilities across current league entries (sums to `1.0` when non-empty).
    pub fn pfsp_weights(&self) -> Vec<f64> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let mut weights: Vec<f64> = self
            .entries
            .iter()
            .map(|e| e.pfsp_weight(self.cfg.pfsp_power))
            .collect();
        let sum: f64 = weights.iter().sum();
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        } else {
            let unif = 1.0 / (weights.len() as f64);
            weights.fill(unif);
        }
        weights
    }

    /// Effective opponent sampling probabilities across `entries` honoring both the current epoch's
    /// `active_mask` cohort AND `cfg.examiner_floor_prob` (sums to `1.0` when non-empty).
    pub fn sampling_probabilities(&self) -> Vec<f64> {
        let n = self.entries.len();
        if n == 0 {
            return Vec::new();
        }
        let any_masked_active = (0..n).any(|i| self.active_mask.get(i).copied().unwrap_or(true));
        let is_active = |i: usize| -> bool {
            if any_masked_active {
                self.active_mask.get(i).copied().unwrap_or(true)
            } else {
                true
            }
        };

        let mut probs = vec![0.0_f64; n];
        let mut sum = 0.0_f64;
        let mut active_count = 0usize;
        for (i, entry) in self.entries.iter().enumerate() {
            if is_active(i) {
                let w = entry.pfsp_weight(self.cfg.pfsp_power);
                probs[i] = w;
                sum += w;
                active_count += 1;
            }
        }
        if sum > 0.0 {
            for p in &mut probs {
                *p /= sum;
            }
        } else {
            let unif = 1.0 / (active_count.max(1) as f64);
            for (i, p) in probs.iter_mut().enumerate() {
                if is_active(i) {
                    *p = unif;
                }
            }
        }

        let floor = self.cfg.examiner_floor_prob.clamp(0.0, 1.0);
        if floor > 0.0 {
            let has_explicit_examiner = (0..n).any(|i| is_active(i) && self.entries[i].is_examiner);
            let is_floor_group = |i: usize| -> bool {
                is_active(i)
                    && if has_explicit_examiner {
                        self.entries[i].is_examiner
                    } else {
                        self.entries[i].pinned
                    }
            };

            let mut examiner_count = 0usize;
            let mut rest_count = 0usize;
            let mut p_examiner = 0.0_f64;
            let mut p_rest = 0.0_f64;
            for (i, &p) in probs.iter().enumerate() {
                if !is_active(i) {
                    continue;
                }
                if is_floor_group(i) {
                    examiner_count += 1;
                    p_examiner += p;
                } else {
                    rest_count += 1;
                    p_rest += p;
                }
            }

            if examiner_count > 0 && rest_count > 0 && p_examiner < floor {
                for (i, p) in probs.iter_mut().enumerate() {
                    if !is_active(i) {
                        continue;
                    }
                    if is_floor_group(i) {
                        *p = if p_examiner > 0.0 {
                            floor * (*p / p_examiner)
                        } else {
                            floor / (examiner_count as f64)
                        };
                    } else {
                        *p = if p_rest > 0.0 {
                            (1.0 - floor) * (*p / p_rest)
                        } else {
                            (1.0 - floor) / (rest_count as f64)
                        };
                    }
                }
            }
        }

        probs
    }

    /// Build a serializable [`LeagueSamplingSpec`] from the current league state using `hash_fn`
    /// to resolve each entry's model key.
    pub fn build_sampling_spec(
        &self,
        mut hash_fn: impl FnMut(&LeagueEntry) -> String,
    ) -> LeagueSamplingSpec {
        let sampling_probs = self.sampling_probabilities();
        let entry_models = self
            .entries
            .iter()
            .map(|e| (e.id.clone(), hash_fn(e)))
            .collect();
        LeagueSamplingSpec {
            min_learner_seats: self.cfg.min_learner_seats,
            self_play_seat_prob: self.cfg.self_play_seat_prob,
            entry_models,
            sampling_probs,
        }
    }

    /// Refresh the active non-pinned PFSP cohort for the upcoming sync cycle:
    /// - All `pinned` / `is_examiner` entries remain active every epoch.
    /// - Up to `cfg.active_cohort_size` non-pinned snapshots are kept active (`0` = keep all snapshots active).
    /// - When a valid `k`-sized non-pinned cohort is already active and inactive historical snapshots exist,
    ///   smoothly rotates **1** slot (preferentially retiring the most thoroughly beaten active snapshot and
    ///   drawing 1 PFSP-weighted replacement from inactive snapshots) so `k - 1` models remain resident in
    ///   GPU VRAM / Worker RAM with 75% less cohort churn while preserving full PFSP coverage over time.
    pub fn refresh_epoch_cohort(&mut self, rng: &mut impl Rng) {
        let n = self.entries.len();
        self.active_mask.resize(n, true);
        let k = self.cfg.active_cohort_size;
        if k == 0 || n == 0 {
            self.active_mask.fill(true);
            return;
        }

        let mut cur_active_np = Vec::new();
        let mut cur_inactive_np = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            if e.pinned || e.is_examiner {
                self.active_mask[i] = true;
            } else if self.active_mask[i] {
                cur_active_np.push(i);
            } else {
                cur_inactive_np.push(i);
            }
        }

        let total_np = cur_active_np.len() + cur_inactive_np.len();
        if total_np <= k {
            for idx in cur_active_np.into_iter().chain(cur_inactive_np) {
                self.active_mask[idx] = true;
            }
            return;
        }

        fn sample_pfsp_into<R: Rng + ?Sized>(
            pool: &mut Vec<(usize, f64)>,
            count: usize,
            mask: &mut [bool],
            rng: &mut R,
        ) {
            for _ in 0..count {
                if pool.is_empty() {
                    break;
                }
                let total_w: f64 = pool.iter().map(|&(_, w)| w).sum();
                let pick_pos = if total_w > 0.0 {
                    let target = rng.random::<f64>() * total_w;
                    let mut cum = 0.0;
                    let mut chosen_pos = pool.len() - 1;
                    for (pos, &(_, w)) in pool.iter().enumerate() {
                        cum += w;
                        if target < cum {
                            chosen_pos = pos;
                            break;
                        }
                    }
                    chosen_pos
                } else {
                    rng.random_range(0..pool.len())
                };
                let (picked_idx, _) = pool.swap_remove(pick_pos);
                mask[picked_idx] = true;
            }
        }

        if !cur_active_np.is_empty() && cur_active_np.len() <= k {
            // Smooth 1-slot rotation: if already at capacity `k`, rotate out 1 active non-pinned model
            // (weighted by `win_score_ema` so easier/already-beaten snapshots rotate out faster)
            // and fill open slot(s) from previously inactive historical snapshots via PFSP weighting.
            if cur_active_np.len() == k && !cur_inactive_np.is_empty() {
                let retire_weights: Vec<f64> = cur_active_np
                    .iter()
                    .map(|&idx| self.entries[idx].win_score_ema.clamp(0.05, 1.0))
                    .collect();
                let sum_rw: f64 = retire_weights.iter().sum();
                let drop_pos = if sum_rw > 0.0 {
                    let target = rng.random::<f64>() * sum_rw;
                    let mut cum = 0.0;
                    let mut chosen = cur_active_np.len() - 1;
                    for (pos, &rw) in retire_weights.iter().enumerate() {
                        cum += rw;
                        if target < cum {
                            chosen = pos;
                            break;
                        }
                    }
                    chosen
                } else {
                    rng.random_range(0..cur_active_np.len())
                };
                let dropped_idx = cur_active_np.swap_remove(drop_pos);
                self.active_mask[dropped_idx] = false;
            }

            let need = k.saturating_sub(cur_active_np.len());
            if need > 0 {
                let mut candidates: Vec<(usize, f64)> = cur_inactive_np
                    .into_iter()
                    .map(|idx| (idx, self.entries[idx].pfsp_weight(self.cfg.pfsp_power)))
                    .collect();
                sample_pfsp_into(&mut candidates, need, &mut self.active_mask, rng);
            }
            return;
        }

        // Initial / oversized cohort reset: sample `k` non-pinned snapshots without replacement by PFSP weight.
        let mut all_np = Vec::with_capacity(total_np);
        for idx in cur_active_np.into_iter().chain(cur_inactive_np) {
            self.active_mask[idx] = false;
            all_np.push((idx, self.entries[idx].pfsp_weight(self.cfg.pfsp_power)));
        }
        sample_pfsp_into(&mut all_np, k, &mut self.active_mask, rng);
    }

    fn wrap_engine_client(&self, engine: Arc<InferenceEngine>) -> BatchClient {
        match &self.batch_queue {
            Some(mq) => mq.client_for(engine),
            None => BatchClient::direct(engine),
        }
    }

    /// Add a historical snapshot (automatically micro-batched if [`Self::enable_batch_queue`] is active),
    /// evicting the oldest non-pinned snapshot if capacity `max_snapshots` is exceeded.
    pub fn add_snapshot(&mut self, id: impl Into<String>, engine: Arc<InferenceEngine>) {
        let client = self.wrap_engine_client(engine);
        self.add_client_snapshot_ext(id, client, false, false);
    }

    /// Add a pinned milestone snapshot protected from FIFO eviction.
    pub fn add_pinned_snapshot(&mut self, id: impl Into<String>, engine: Arc<InferenceEngine>) {
        let client = self.wrap_engine_client(engine);
        self.add_client_snapshot_ext(id, client, true, false);
    }

    /// Add a pinned baseline examiner snapshot protected from FIFO eviction AND guaranteed at least
    /// `cfg.examiner_floor_prob` share of non-learner opponent draws.
    pub fn add_examiner_snapshot(&mut self, id: impl Into<String>, engine: Arc<InferenceEngine>) {
        let client = self.wrap_engine_client(engine);
        self.add_client_snapshot_ext(id, client, true, true);
    }

    /// Add a snapshot with an explicit [`BatchClient`] and `pinned` flag.
    pub fn add_client_snapshot(
        &mut self,
        id: impl Into<String>,
        client: BatchClient,
        pinned: bool,
    ) {
        self.add_client_snapshot_ext(id, client, pinned, false);
    }

    /// Add a snapshot with explicit [`BatchClient`], `pinned`, and `is_examiner` flags.
    pub fn add_client_snapshot_ext(
        &mut self,
        id: impl Into<String>,
        client: BatchClient,
        pinned: bool,
        is_examiner: bool,
    ) {
        if self.max_snapshots == 0 {
            return;
        }
        let seq = self.next_snapshot_seq;
        self.next_snapshot_seq += 1;
        let active_non_pinned = self
            .entries
            .iter()
            .zip(self.active_mask.iter())
            .filter(|(e, act)| !e.pinned && !e.is_examiner && **act)
            .count();
        let initial_active = pinned
            || is_examiner
            || self.cfg.active_cohort_size == 0
            || active_non_pinned < self.cfg.active_cohort_size;
        self.entries.push(LeagueEntry {
            id: id.into(),
            client,
            games_played: 0,
            win_score_ema: 0.5,
            elo: INITIAL_ELO,
            pinned: pinned || is_examiner,
            is_examiner,
            snapshot_seq: seq,
        });
        self.active_mask.push(initial_active);
        while self.entries.len() > self.max_snapshots {
            let evict_idx = self.select_eviction_index();
            self.entries.remove(evict_idx);
            if evict_idx < self.active_mask.len() {
                self.active_mask.remove(evict_idx);
            }
        }
    }

    /// Stratified era-preserving & redundancy-based eviction selector:
    /// - Never evicts `pinned` / `is_examiner` entries (unless every single slot is pinned).
    /// - Always protects the newest pushed snapshot (`len - 1`), and when sufficient non-pinned slots exist,
    ///   protects the 2 newest snapshots, fresh snapshots with `games_played < 32` (`32`-game evaluation window),
    ///   and up to `4` stratified historical era milestones (preventing catastrophic forgetting across multi-million-game runs).
    /// - Among remaining eligible candidates, evicts the snapshot with the **highest `win_score_ema`**
    ///   (most thoroughly beaten/redundant opponent), tie-breaking by oldest `snapshot_seq`.
    fn select_eviction_index(&self) -> usize {
        let non_pinned: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(i, e)| (!e.pinned && !e.is_examiner).then_some(i))
            .collect();
        if non_pinned.is_empty() {
            return 0;
        }
        if non_pinned.len() == 1 {
            return non_pinned[0];
        }

        let mut protected = vec![false; self.entries.len()];
        // Always protect the newly added snapshot (last non-pinned entry).
        let &newest_np = non_pinned.last().unwrap();
        protected[newest_np] = true;
        if non_pinned.len() > 3 {
            protected[non_pinned[non_pinned.len() - 2]] = true;
        }

        // Protect up to 4 evenly spaced historical era milestones when pool has >= 8 non-pinned snapshots.
        if non_pinned.len() >= 8 {
            let min_seq = self.entries[non_pinned[0]].snapshot_seq;
            let max_seq = self.entries[newest_np].snapshot_seq.max(min_seq + 1);
            for q in 0..4u64 {
                let target_seq = min_seq + (max_seq - min_seq) * q / 4;
                if let Some(&anchor_idx) = non_pinned
                    .iter()
                    .min_by_key(|&&idx| self.entries[idx].snapshot_seq.abs_diff(target_seq))
                {
                    protected[anchor_idx] = true;
                }
            }
        }

        // Apply 32-game fresh snapshot protection if at least one mature unprotected candidate remains.
        let mature_unprotected: Vec<usize> = non_pinned
            .iter()
            .copied()
            .filter(|&idx| !protected[idx] && self.entries[idx].games_played >= 32)
            .collect();
        let pool: Vec<usize> = if !mature_unprotected.is_empty() {
            mature_unprotected
        } else {
            let any_unprotected: Vec<usize> = non_pinned
                .iter()
                .copied()
                .filter(|&idx| !protected[idx])
                .collect();
            if !any_unprotected.is_empty() {
                any_unprotected
            } else {
                // Fallback: evict oldest non-pinned except newest_np
                vec![non_pinned[0]]
            }
        };

        pool.into_iter()
            .max_by(|&a, &b| {
                self.entries[a]
                    .win_score_ema
                    .total_cmp(&self.entries[b].win_score_ema)
                    .then_with(|| {
                        // Prefer evicting older `snapshot_seq` when `win_score_ema` ties!
                        self.entries[b]
                            .snapshot_seq
                            .cmp(&self.entries[a].snapshot_seq)
                    })
            })
            .unwrap_or(non_pinned[0])
    }

    /// Pin or unpin an existing snapshot by `id`. Returns `true` if found.
    pub fn set_pinned(&mut self, id: &str, pinned: bool) -> bool {
        for entry in &mut self.entries {
            if entry.id == id {
                entry.pinned = pinned;
                return true;
            }
        }
        false
    }

    /// Sample 4-seat table assignment `(opp_indices, is_learner)`.
    pub fn sample_table_opponents(&self, rng: &mut impl Rng) -> ([Option<usize>; 4], [bool; 4]) {
        self.sample_table_opponents_for_players(4, rng)
    }

    /// Sample table assignment `(opp_indices, is_learner)` for `num_players` active seats (`3` or `4`),
    /// leaving dummy seat `3` as `(None, false)` when `num_players == 3`.
    pub fn sample_table_opponents_for_players(
        &self,
        num_players: u8,
        rng: &mut impl Rng,
    ) -> ([Option<usize>; 4], [bool; 4]) {
        let p_cnt = if num_players == 3 { 3usize } else { 4usize };
        let min_learners = self.cfg.min_learner_seats.min(p_cnt);
        if self.entries.is_empty() || min_learners >= p_cnt || self.cfg.self_play_seat_prob >= 1.0 {
            let mut all_learners = [false; 4];
            for flag in &mut all_learners[..p_cnt] {
                *flag = true;
            }
            return ([None; 4], all_learners);
        }
        let weights = self.sampling_probabilities();
        sample_table_opponents_from_probs(
            num_players,
            self.cfg.min_learner_seats,
            self.cfg.self_play_seat_prob,
            self.entries.len(),
            &weights,
            rng,
        )
    }

    /// Record final 4-player game rankings resolving opponent seats by snapshot `id` (safe across `lag <= 1`
    /// epoch boundaries where FIFO eviction or examiner retirement may have shifted entry indices).
    pub fn record_game_outcome_by_ids(
        &mut self,
        opp_ids: &[Option<&str>; 4],
        is_learner: &[bool; 4],
        final_ranks: [u8; 4],
    ) {
        self.record_game_outcome_by_ids_for_players(4, opp_ids, is_learner, final_ranks);
    }

    /// Record final `num_players`-seat game rankings resolving opponent seats by snapshot `id`.
    pub fn record_game_outcome_by_ids_for_players(
        &mut self,
        num_players: u8,
        opp_ids: &[Option<&str>; 4],
        is_learner: &[bool; 4],
        final_ranks: [u8; 4],
    ) {
        let p_cnt = if num_players == 3 { 3usize } else { 4usize };
        let mut resolved = [None; 4];
        let mut any_missing_retired = false;
        for s in 0..p_cnt {
            if !is_learner[s]
                && let Some(target_id) = opp_ids[s]
            {
                if let Some(pos) = self.entries.iter().position(|e| e.id == target_id) {
                    resolved[s] = Some(pos);
                } else {
                    any_missing_retired = true;
                }
            }
        }
        if !any_missing_retired {
            self.record_game_outcome_for_players(num_players, &resolved, is_learner, final_ranks);
        }
    }

    /// Record final 4-player game rankings (`0` = 1st place .. `3` = 4th place).
    pub fn record_game_outcome(
        &mut self,
        opp_indices: &[Option<usize>; 4],
        is_learner: &[bool; 4],
        final_ranks: [u8; 4],
    ) {
        self.record_game_outcome_for_players(4, opp_indices, is_learner, final_ranks);
    }

    /// Record final `num_players`-seat game rankings (`3` in Sanma, `4` in 4P), strictly excluding
    /// dummy `seat 3` when `num_players == 3`.
    pub fn record_game_outcome_for_players(
        &mut self,
        num_players: u8,
        opp_indices: &[Option<usize>; 4],
        is_learner: &[bool; 4],
        final_ranks: [u8; 4],
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Participant {
            Learner,
            Snapshot(usize),
        }

        let p_cnt = if num_players == 3 { 3usize } else { 4usize };
        let elo_k = if p_cnt == 3 { 12.0 } else { PAIRWISE_ELO_K };

        let mut seats = [Participant::Learner; 4];
        for s in 0..p_cnt {
            if !is_learner[s]
                && let Some(idx) = opp_indices[s]
                && idx < self.entries.len()
            {
                seats[s] = Participant::Snapshot(idx);
            }
        }

        let rating_of = |p: Participant, learner_elo: f64, entries: &[LeagueEntry]| -> f64 {
            match p {
                Participant::Learner => learner_elo,
                Participant::Snapshot(idx) => entries[idx].elo,
            }
        };
        let mut seat_elos = [0.0_f64; 4];
        for s in 0..p_cnt {
            seat_elos[s] = rating_of(seats[s], self.learner_elo, &self.entries);
        }

        let mut seat_elo_deltas = [0.0_f64; 4];
        for i in 0..p_cnt {
            for j in (i + 1)..p_cnt {
                if seats[i] == seats[j] {
                    continue;
                }
                let expected_i = 1.0 / (1.0 + 10.0_f64.powf((seat_elos[j] - seat_elos[i]) / 400.0));
                let actual_i = pairwise_rank_score(final_ranks[i], final_ranks[j]);
                let delta = elo_k * (actual_i - expected_i);
                seat_elo_deltas[i] += delta;
                seat_elo_deltas[j] -= delta;
            }
        }

        for s in 0..p_cnt {
            match seats[s] {
                Participant::Learner => {
                    self.learner_elo += seat_elo_deltas[s];
                }
                Participant::Snapshot(idx) => {
                    self.entries[idx].elo += seat_elo_deltas[s];
                }
            }
        }

        let mut learner_seats = [0usize; 4];
        let mut n_learners = 0usize;
        for (s, &p) in seats[..p_cnt].iter().enumerate() {
            if p == Participant::Learner {
                learner_seats[n_learners] = s;
                n_learners += 1;
            }
        }

        let mut seen_snapshots = [usize::MAX; 4];
        let mut n_seen = 0usize;
        for s in 0..p_cnt {
            let Participant::Snapshot(idx) = seats[s] else {
                continue;
            };
            if seen_snapshots[..n_seen].contains(&idx) {
                continue;
            }
            seen_snapshots[n_seen] = idx;
            n_seen += 1;

            self.entries[idx].games_played += 1;

            if n_learners > 0 {
                let mut sum_learner_score = 0.0_f64;
                let mut pair_cnt = 0usize;
                for (opp_s, &opp_p) in seats[..p_cnt].iter().enumerate() {
                    if opp_p == Participant::Snapshot(idx) {
                        for &lrn_s in &learner_seats[..n_learners] {
                            sum_learner_score +=
                                pairwise_rank_score(final_ranks[lrn_s], final_ranks[opp_s]);
                            pair_cnt += 1;
                        }
                    }
                }
                if pair_cnt > 0 {
                    let game_win_score = sum_learner_score / (pair_cnt as f64);
                    let prev = self.entries[idx].win_score_ema;
                    self.entries[idx].win_score_ema = ((1.0 - WIN_SCORE_EMA_ALPHA) * prev
                        + WIN_SCORE_EMA_ALPHA * game_win_score)
                        .clamp(0.0, 1.0);
                }
            }
        }
    }
}

/// Pairwise score of player A (`rank_a`) vs player B (`rank_b`), where rank `0` is 1st place (best).
#[inline]
fn pairwise_rank_score(rank_a: u8, rank_b: u8) -> f64 {
    use std::cmp::Ordering;
    match rank_a.cmp(&rank_b) {
        Ordering::Less => 1.0,
        Ordering::Equal => 0.5,
        Ordering::Greater => 0.0,
    }
}
