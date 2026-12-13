//! Cosine warmup/annealing schedules, online RL tail cooldown (`EMA 0.999 -> 0.9999`, `1.0x -> 0.20x` LR,
//! Dual-Head Critic $\alpha: 0.5 \to 0.2$), and shadow [`EmaTracker`].

use anyhow::Result;
use janri_nn::JanriWeights;
use serde::{Deserialize, Serialize};

/// Linear-warmup + cosine-annealing learning rate schedule (`peak_lr -> min_lr`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CosineLrSchedule {
    pub peak_lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl CosineLrSchedule {
    pub const fn new(peak_lr: f32, min_lr: f32, warmup_steps: usize, total_steps: usize) -> Self {
        Self {
            peak_lr,
            min_lr,
            warmup_steps,
            total_steps,
        }
    }

    /// Evaluate learning rate at 0-indexed optimizer `step`.
    pub fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps > 0 && step < self.warmup_steps {
            let frac = ((step + 1) as f32) / (self.warmup_steps as f32);
            return (self.peak_lr * frac).min(self.peak_lr);
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let decay_steps = self.total_steps.saturating_sub(self.warmup_steps);
        if decay_steps == 0 {
            return self.min_lr;
        }
        let progress = ((step - self.warmup_steps) as f32 / (decay_steps as f32)).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        self.min_lr + (self.peak_lr - self.min_lr) * cosine
    }
}

/// Online RL (`v1` KL-PPO & `v2` Multi-Ruleset `R-NaD`) tail cooldown and Dual-Head Critic $\alpha$ schedule:
/// - First `1.0 - tail_fraction` (default `0.85`): full LR (`1.0x`), `ema_decay` (`0.999`).
/// - Final `tail_fraction` (default `0.15`): cosine decay to `tail_lr_scale` (`0.20x`) and `tail_ema_decay` (`0.9999`).
/// - Linear `oracle_alpha_at(progress)` annealing `oracle_alpha_start (0.5) -> oracle_alpha_end (0.2)`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RlCooldownSchedule {
    pub tail_fraction: f32,
    pub tail_lr_scale: f32,
    pub ema_decay: f32,
    pub tail_ema_decay: f32,
    pub oracle_alpha_start: f32,
    pub oracle_alpha_end: f32,
}

impl Default for RlCooldownSchedule {
    fn default() -> Self {
        Self {
            tail_fraction: 0.15,
            tail_lr_scale: 0.20,
            ema_decay: 0.999,
            tail_ema_decay: 0.9999,
            oracle_alpha_start: 0.5,
            oracle_alpha_end: 0.2,
        }
    }
}

impl RlCooldownSchedule {
    /// Normalize `[0, total - 1]` index into `[0.0, 1.0]` progress (`1.0` when `total <= 1` or at final epoch).
    #[inline]
    pub fn progress_of(idx: usize, total: usize) -> f32 {
        if total <= 1 {
            1.0
        } else {
            ((idx as f32) / ((total - 1) as f32)).clamp(0.0, 1.0)
        }
    }

    /// True iff `progress` (`[0.0, 1.0]`) lies within the final `tail_fraction` cooldown window.
    #[inline]
    pub fn is_in_tail(&self, progress: f32) -> bool {
        let tf = self.tail_fraction.clamp(0.0, 1.0);
        if tf <= 0.0 {
            return false;
        }
        let tail_start = 1.0 - tf;
        progress.clamp(0.0, 1.0) + 1e-6 >= tail_start
    }

    /// Multiplicative LR scale at `progress` in `[0.0, 1.0]` (`1.0` during main phase, cosine decay to `tail_lr_scale`).
    pub fn lr_scale_at(&self, progress: f32) -> f32 {
        let p = progress.clamp(0.0, 1.0);
        let tf = self.tail_fraction.clamp(0.0, 1.0);
        let tail_start = 1.0 - tf;
        if tf <= 1e-8 || p <= tail_start {
            return 1.0;
        }
        let tail_p = ((p - tail_start) / tf).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * tail_p).cos());
        self.tail_lr_scale + (1.0 - self.tail_lr_scale) * cosine
    }

    /// Scaled learning rate `base_lr * lr_scale_at(progress)`.
    #[inline]
    pub fn lr_at(&self, base_lr: f32, progress: f32) -> f32 {
        base_lr * self.lr_scale_at(progress)
    }

    /// EMA decay rate at `progress` in `[0.0, 1.0]` (`ema_decay` in first `1 - tail_fraction`,
    /// cosine transition to `tail_ema_decay` across the final `tail_fraction`).
    pub fn ema_decay_at(&self, progress: f32) -> f32 {
        let p = progress.clamp(0.0, 1.0);
        let tf = self.tail_fraction.clamp(0.0, 1.0);
        let tail_start = 1.0 - tf;
        if tf <= 1e-8 || p <= tail_start {
            return self.ema_decay;
        }
        let tail_p = ((p - tail_start) / tf).clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * tail_p).cos());
        self.tail_ema_decay - (self.tail_ema_decay - self.ema_decay) * cosine
    }

    /// Linearly annealed Dual-Head Oracle Critic mixing weight $\alpha \in [\alpha_{\text{end}}, \alpha_{\text{start}}]$.
    #[inline]
    pub fn oracle_alpha_at(&self, progress: f32) -> f32 {
        let p = progress.clamp(0.0, 1.0);
        self.oracle_alpha_start + (self.oracle_alpha_end - self.oracle_alpha_start) * p
    }
}

/// Exponential Moving Average (`shadow <- decay * shadow + (1 - decay) * live`) tracker over [`JanriWeights`].
#[derive(Clone, Debug)]
pub struct EmaTracker {
    shadow: JanriWeights,
    decay: f32,
    updates: u64,
}

impl EmaTracker {
    pub fn new(initial: JanriWeights, decay: f32) -> Self {
        Self {
            shadow: initial,
            decay,
            updates: 0,
        }
    }

    #[inline]
    pub fn weights(&self) -> &JanriWeights {
        &self.shadow
    }

    #[inline]
    pub fn into_weights(self) -> JanriWeights {
        self.shadow
    }

    #[inline]
    pub const fn decay(&self) -> f32 {
        self.decay
    }

    #[inline]
    pub fn set_decay(&mut self, decay: f32) {
        self.decay = decay;
    }

    #[inline]
    pub const fn updates(&self) -> u64 {
        self.updates
    }

    /// Update shadow weights using `self.decay`.
    pub fn update(&mut self, live: &JanriWeights) -> Result<()> {
        self.shadow.update_ema_from(live, self.decay)?;
        self.updates += 1;
        Ok(())
    }

    /// Update `self.decay` and fold `live` into shadow weights in a single step.
    pub fn update_with_decay(&mut self, live: &JanriWeights, decay: f32) -> Result<()> {
        self.decay = decay;
        self.shadow.update_ema_from(live, decay)?;
        self.updates += 1;
        Ok(())
    }
}
