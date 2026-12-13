//! Zero-disk in-memory trajectory records (`StepRecord`, `PlayerEpisode`) and thread-safe
//! ring buffer (`TrajectoryRingBuffer`) for online PPO / R-NaD + Dual-Head Critic training.

use janri_core::{
    Action, LegalActionMask, NUM_ACTIONS, RankWeights, RulesetConfig, TieBreakPolicy,
};
use janri_obs::{HandsOnlyOracleObs, PublicObs};
use parking_lot::Mutex;
use std::collections::VecDeque;

/// Compute the zero-sum terminal 4-rank probability offset `terminal_v_dp[seat][0..4]` for all 4 seats:
/// - Under [`TieBreakPolicy::InitialSeatOrder`], a seat finishing at `rank in 0..4` receives `+0.75`
///   at `rank` and `-0.25` elsewhere (`sum == 0.0`).
/// - Under [`TieBreakPolicy::SplitRankWeights`] (official M-League), `k` seats tied across ranks
///   `r_start..r_end` each receive `(1.0 / k) - 0.25` on `r_start..r_end` and `-0.25` elsewhere,
///   with exact mean subtraction so `sum == 0.0` to machine precision even for 3-way ties.
pub fn compute_terminal_v_dp(
    rules: &RulesetConfig,
    raw_scores: [i32; 4],
    leftover_kyotaku: u8,
) -> [[f32; 4]; 4] {
    let _ = leftover_kyotaku;
    let mut order: [usize; 4] = [0, 1, 2, 3];
    order.sort_by(|&a, &b| raw_scores[b].cmp(&raw_scores[a]).then_with(|| a.cmp(&b)));

    let mut out = [[-0.25_f32; 4]; 4];
    match rules.tie_break {
        TieBreakPolicy::InitialSeatOrder => {
            for (rank, &seat) in order.iter().enumerate() {
                out[seat][rank] = 0.75;
            }
        }
        TieBreakPolicy::SplitRankWeights => {
            // Group ties strictly by pre-remainder `raw_scores` so 3-way 1st-place ties with
            // `leftover_kyotaku % 3 != 0` split 1st/2nd/3rd rank probability offsets identically!
            let mut i = 0usize;
            while i < 4 {
                let mut j = i + 1;
                while j < 4 && raw_scores[order[j]] == raw_scores[order[i]] {
                    j += 1;
                }
                let k = (j - i) as f32;
                let tied_val = (1.0 / k) - 0.25;
                let mut v = [-0.25_f32; 4];
                for slot in &mut v[i..j] {
                    *slot = tied_val;
                }
                // Enforce exact machine-precision zero-sum even for k = 3 (`1.0 / 3.0`).
                let mean = (v[0] + v[1] + v[2] + v[3]) * 0.25;
                for slot in &mut v {
                    *slot -= mean;
                }
                for &seat in &order[i..j] {
                    out[seat] = v;
                }
                i = j;
            }
        }
    }

    out
}

/// Single decision record along a learner player's Hanchan trajectory.
#[derive(Clone, Debug)]
pub struct StepRecord {
    pub game_id: u64,
    pub seat: u8,
    /// 0-based kyoku index within this game (`0, 1, 2, ...`), identifying shuffle boundaries for `V_table` GAE truncation.
    pub kyoku_seq: u16,
    /// True on two-step intra-turn followups (`MeldDiscard`, `ReachDiscard`, `KanSelect`),
    /// instructing GAE to set `γ = 1.0, λ = 1.0` with zero cross-step backward `r_reg` double-penalty.
    pub is_micro_followup: bool,
    /// True iff `legal_mask.count() == 1` (forced move: skipped from policy gradient and R-NaD KL penalty).
    pub is_forced: bool,
    pub pub_obs: PublicObs,
    pub ora_obs: Option<HandsOnlyOracleObs>,
    pub rank_weights: RankWeights,
    pub legal_mask: LegalActionMask,
    pub action: Action,
    pub behavior_log_prob: f32,
    /// Reference/anchor policy `masked_log_probs` on this state (or copy of rollout `masked_log_probs` if no separate anchor engine was provided).
    pub ref_log_probs: [f32; NUM_ACTIONS],
    /// Zero-sum `v_dp` predicted by the public value head during rollout.
    pub v_public_pred: [f32; 4],
    /// Optional zero-sum `oracle_v_dp` predicted by the non-spoiler Oracle Critic during rollout.
    pub v_oracle_pred: Option<[f32; 4]>,
    /// Single-kyoku net point delta `(post_kyoku_scores[seat] - kyoku_start_scores[seat])` for `51`-bin `HL-Gauss` Critic.
    pub kyoku_net_delta: f32,
    /// Hand-free `TableValueHead` prediction `V_table(s_{table, j+1}, Δw)` if this step's kyoku transitioned to a next kyoku `j+1` (`None` if terminal kyoku).
    pub post_kyoku_table_v_dp: Option<[f32; 4]>,
    /// Zero-sum terminal 4-rank offset populated at `end_game` (`sum == 0.0`).
    pub terminal_v_dp: [f32; 4],
    /// Final ruleset utility `final_utilities[seat]` populated at `end_game`.
    pub terminal_utility: f32,
}

/// Complete trajectory of a single learner seat across one finished game.
#[derive(Clone, Debug)]
pub struct PlayerEpisode {
    pub game_id: u64,
    pub seat: u8,
    pub rank_weights: RankWeights,
    pub final_rank: u8,
    pub final_utility: f32,
    pub steps: Vec<StepRecord>,
}

impl PlayerEpisode {
    /// Count of non-forced decision steps (`!step.is_forced`, i.e., `legal_mask.count() > 1`).
    #[inline]
    pub fn active_steps(&self) -> usize {
        self.steps.iter().filter(|s| !s.is_forced).count()
    }

    /// Count of intra-turn micro-followup steps (`MeldDiscard`, `ReachDiscard`, `KanSelect`).
    #[inline]
    pub fn micro_followup_steps(&self) -> usize {
        self.steps.iter().filter(|s| s.is_micro_followup).count()
    }
}

struct RingBufferInner {
    episodes: VecDeque<PlayerEpisode>,
    total_steps: usize,
    active_steps: usize,
}

/// Thread-safe zero-disk in-memory FIFO episode ring buffer with `O(1)` step accounting.
pub struct TrajectoryRingBuffer {
    max_episodes: usize,
    inner: Mutex<RingBufferInner>,
}

impl TrajectoryRingBuffer {
    /// Pre-allocate a thread-safe ring buffer holding up to `max_episodes` episodes.
    pub fn with_capacity(max_episodes: usize) -> Self {
        Self {
            max_episodes,
            inner: Mutex::new(RingBufferInner {
                episodes: VecDeque::with_capacity(max_episodes),
                total_steps: 0,
                active_steps: 0,
            }),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.max_episodes
    }

    /// Push a single completed [`PlayerEpisode`], evicting the oldest episode if at capacity.
    pub fn push_episode(&self, episode: PlayerEpisode) {
        if self.max_episodes == 0 {
            return;
        }
        let mut guard = self.inner.lock();
        Self::push_locked(&mut guard, self.max_episodes, episode);
    }

    /// Push a batch of completed [`PlayerEpisode`]s under a single lock acquisition.
    pub fn push_episodes(&self, episodes: impl IntoIterator<Item = PlayerEpisode>) {
        if self.max_episodes == 0 {
            return;
        }
        let mut guard = self.inner.lock();
        for ep in episodes {
            Self::push_locked(&mut guard, self.max_episodes, ep);
        }
    }

    #[inline]
    fn push_locked(guard: &mut RingBufferInner, max_episodes: usize, episode: PlayerEpisode) {
        while guard.episodes.len() >= max_episodes {
            if let Some(evicted) = guard.episodes.pop_front() {
                let ev_total = evicted.steps.len();
                let ev_active = evicted.active_steps();
                guard.total_steps = guard.total_steps.saturating_sub(ev_total);
                guard.active_steps = guard.active_steps.saturating_sub(ev_active);
            } else {
                break;
            }
        }
        guard.total_steps += episode.steps.len();
        guard.active_steps += episode.active_steps();
        guard.episodes.push_back(episode);
    }

    #[inline]
    pub fn len_episodes(&self) -> usize {
        self.inner.lock().episodes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.lock().episodes.is_empty()
    }

    #[inline]
    pub fn total_steps(&self) -> usize {
        self.inner.lock().total_steps
    }

    /// Total non-forced (`!is_forced`) decision steps currently stored in the buffer.
    #[inline]
    pub fn active_steps(&self) -> usize {
        self.inner.lock().active_steps
    }

    /// Atomically drain all buffered episodes in FIFO order and reset step counters to zero.
    pub fn drain_all(&self) -> Vec<PlayerEpisode> {
        let mut guard = self.inner.lock();
        guard.total_steps = 0;
        guard.active_steps = 0;
        guard.episodes.drain(..).collect()
    }

    /// Clone all currently buffered episodes without draining the buffer.
    pub fn snapshot_episodes(&self) -> Vec<PlayerEpisode> {
        let guard = self.inner.lock();
        guard.episodes.iter().cloned().collect()
    }

    /// Clear all buffered episodes and reset step counters to zero.
    pub fn clear(&self) {
        let mut guard = self.inner.lock();
        guard.episodes.clear();
        guard.total_steps = 0;
        guard.active_steps = 0;
    }
}
