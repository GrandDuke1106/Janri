//! `Janri v2` Paper-Aligned Whole-Table `VRPO` Pure Self-Play Pipeline (`run_v2_vrpo`):
//! - **Compact Whole-Hanchan Storage (`V2CompactHanchanReplay`, `~6-12 KB/game`)**: Retains every
//!   occurred table kyoku `0..M` (including `0`-frame idle seats on Turn-1 Tenhou / Kyuushu / Ron)
//!   with zero full-epoch `Vec<V2KyokuRecord>` residency (`8,192` replay games `< 100 MB` RAM).
//! - **Fixed Low-Variance Cross-Kyoku Bootstrap ($\lambda_{\text{kyoku}} = 0.25$) & Synchronous
//!   `table_tick` Doubly-Robust Counterfactual Whole-Table `Q-boosting`**:
//!   - Single-actor tick ($|M_k| = 1$): log-safe `Retrace(\lambda)` truncation $c_k = \exp(\mathrm{clamp}(\delta\ell_{k,j}, -20.0, 0.0))$;
//!   - Simultaneous-claim tick ($|M_k| \ge 2$): log-sum doubly-robust counterfactual correction
//!     with cap $\bar{\rho} = 4.0$;
//!   - Exact `Mikiri` physical reward projection ($C_{\text{mikiri,4P}} = \frac{9\sqrt{14}}{16}$,
//!     $C_{\text{mikiri,3P}} = \frac{12\sqrt{14}}{19}$, `1 unit = 40.0 pt_7d` in 4P).
//! - **`FTT` Appendix C Closed Loop**:
//!   - **Step 0**: 100% pure current-policy zero-lag self-play (`allow_rollover_overshoot = false`),
//!     immediately draining Master & Worker `RingHistory` KV pools upon completion;
//!   - **Step 1 (Actor FIRST)**: Pre-update old `Q_oracle` + $\pi_{\text{old}}$ unbiased targets,
//!     whole-epoch unbiased `N - 1` $\sigma_{\text{epoch}}$, global cross-Hanchan shuffle into `16`
//!     macro-steps (`1` Actor pass, `V2TrainMode::ActorOnly`, no `[-4, 4]` advantage clamp);
//!   - **Step 2 (Critic + Aux SECOND, `2` passes)**: Pass 1 on fresh `224` Hanchans
//!     (`V2TrainMode::CriticWithPubAux`) and Pass 2 on `224` replay-buffer Hanchans
//!     (`V2TrainMode::CriticOnlyNoAux`, skipping 6-layer Actor forward), both re-evaluating targets
//!     and Dueling-centering under latest $\pi_{\text{new}}$ with full $P$-seat `TableValueHead` supervision;
//!   - **Step 3**: Single per-epoch fixed EMA update (`0.990` normal / `0.997` tail, `include_actor = false`
//!     in Stage B warmup) and `FTT` Eq. (C.3) annealing ($f(i) = \min(1, T_{\text{stable}}/i)$).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::checkpoint::{
    fallback_t0_weights_from_checkpoint, restore_league_from_checkpoint_on_device,
    save_rl_checkpoint, save_v2_critic_replay_atomic, try_load_rl_checkpoint,
    try_load_v2_critic_replay,
};
use crate::shard::{collect_mjson_candidates, save_safetensors_atomic};
use crate::telemetry::{TelemetryLogger, TelemetryRecord, resolve_telemetry_dir};
use crate::trim_process_heap;
use crate::v2_sl::compute_v2_microbatches_global_denoms;
use anyhow::{Context, Result, bail};
use janri_arena::{
    BatchClient, DuplicateConfig, OpponentLeague, RulesetMixConfig, SeatAssignmentConfig,
    V2CompactHanchanReplay, V2FrameRecord, V2KyokuRecord, V2SelfPlayConfig, V2TableTickRecord,
    WorkerCoordinator, WorkerCoordinatorConfig, classify_v2_kyoku_ending, compute_terminal_v5,
    evaluate_duplicate_4seat_distributed, extract_v2_aux_targets,
    generate_v1_teacher_distill_episodes, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
    run_v2_self_play_compact_hanchans_distributed, sha256_hex,
};
use janri_core::{
    DecisionPhase, KyokuState, MjaiEvent, NUM_V2_ACTIONS, PlayerState, RulesetConfig, V2Action,
    V2LegalMask, V2RewardCond, V2TileFamily, open_mjai_reader,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    OptimGroupConfig, RlStepMetrics, SafetensorsDtype, TrainEngine, V2_DEFAULT_EVAL_ALPHA,
    V2GlobalDenoms, V2MuonAdamwConfig, V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMetrics,
    V2TrainMode,
};
use janri_obs::{
    NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs, V2OracleHandsView, V2OracleObs,
    encode_table_obs, suit_permutations_for_players,
};
use janri_shanten::{HandCounts, MjaiTile, Tile34};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::io::BufRead;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Exact `Mikiri` physical reward projection scale $C_{\text{mikiri}}(P)$:
/// - 4-player Riichi (`P = 4`): $\frac{9\sqrt{14}}{16} \approx 2.1046827$ (`1 unit = 40.0 pt_7d`,
///   so `alpha = 0.003` equals `0.120 pt_7d / nat`).
/// - 3-player Sanma (`P = 3`): $\frac{12\sqrt{14}}{19} \approx 2.3627524$.
#[inline]
pub fn mikiri_reward_scale(num_players: u8) -> f32 {
    let s14 = 14.0_f32.sqrt();
    if num_players == 3 {
        12.0 * s14 / 19.0
    } else {
        9.0 * s14 / 16.0
    }
}

/// Project a 5-column zero-sum rank + score advantage vector $\hat{A}_{5} \in \mathbb{R}^5$ into
/// `Mikiri` physical scalar reward units normalized by covariance-aware `rms_total(w, κ, P)`:
/// $$\hat{A} = C_{\text{mikiri}}(P) \cdot \frac{\sum_{r<P} w_r \hat{A}_5[r] + \kappa_+ \hat{A}_5[4]}{\mathrm{rms}_{\text{total}}(w, \kappa, P)}$$
#[inline]
pub fn project_mikiri_scalar_advantage(
    cond: V2RewardCond,
    num_players: u8,
    adv5: &[f32; 5],
) -> f32 {
    let rms = cond.rms_total(num_players).max(1e-6);
    mikiri_reward_scale(num_players) * (cond.utility_of_v5(adv5, num_players) / rms)
}

/// Per-seat neural evaluation outputs across one kyoku (`T_s` frames) in seat-relative `[4_rel, 5]` order.
#[derive(Clone, Copy, Debug)]
pub struct V2SeatKyokuEval<'a> {
    pub v_base_rel: &'a [[[f32; 5]; 4]],
    pub q_exec_rel: &'a [[[f32; 5]; 4]],
    pub eval_log_probs: &'a [f32],
    pub beh_log_probs: &'a [f32],
}

/// Whole-table neural evaluation inputs for one occurred kyoku `m` (`0..M`).
#[derive(Clone, Copy, Debug)]
pub struct V2TableKyokuEval<'a> {
    /// Centered $V_{\text{table}}(S_{m+1}) \in \mathbb{R}^{4\times 5}$ for `m < M - 1` (`None` on final kyoku `m = M - 1`).
    pub next_kyoku_table_v_all: Option<[[f32; 5]; 4]>,
    pub ticks: &'a [V2TableTickRecord],
    pub seat_evals: [V2SeatKyokuEval<'a>; 4],
}

/// Computed whole-table `Q-boosting` targets (`target_g20` in seat-relative `[4_rel, 5]` coordinates)
/// and projected `Mikiri`-unit raw scalar advantages (`seat_raw_advantages`) for one kyoku `m`.
#[derive(Clone, Debug)]
pub struct V2TableKyokuTargets {
    pub seat_target_g20: [Vec<[[f32; 5]; 4]>; 4],
    pub seat_raw_advantages: [Vec<f32>; 4],
    pub g_before_tick0_abs: [[f32; 5]; 4],
}

/// Compute whole-Hanchan (`m = M - 1, ..., 0`) synchronous `table_tick` (`k = K_m - 1, ..., 0`)
/// doubly-robust counterfactual `Q-boosting` targets (`Section 5.1`, Sanma mask `[1, 1, 1, 0, 1]`).
pub fn compute_whole_table_vrpo_hanchan_targets(
    num_players: u8,
    cond: V2RewardCond,
    terminal_v5_all: [[f32; 5]; 4],
    is_learner: [bool; 4],
    kyokus: &[V2TableKyokuEval<'_>],
    lambda_kyoku: f32,
    gamma: f32,
    gae_lambda: f32,
    sim_claim_rho_max: f32,
    is_off_policy: bool,
) -> Vec<V2TableKyokuTargets> {
    let m_total = kyokus.len();
    if m_total == 0 {
        return Vec::new();
    }
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };
    let lam_ky = lambda_kyoku.clamp(0.0, 1.0);
    let ln_rho_max = sim_claim_rho_max.max(1.0).ln();

    let mut out_rev: Vec<V2TableKyokuTargets> = Vec::with_capacity(m_total);
    let mut g_before_next_kyoku_tick0 = terminal_v5_all;

    for (m_idx, ky) in kyokus.iter().enumerate().rev() {
        // 1. Kyoku-end boundary (active mask `[1,1,1,0,1]` in Sanma, `[1,1,1,1,1]` in 4P):
        let mut g_after = [[0.0f32; 5]; 4];
        if m_idx + 1 == m_total {
            for s in 0..p_cnt {
                for c in 0..5 {
                    if p_cnt == 3 && c == 3 {
                        continue;
                    }
                    g_after[s][c] = terminal_v5_all[s][c];
                }
            }
        } else if let Some(v_tbl_next) = ky.next_kyoku_table_v_all {
            let one_minus = 1.0 - lam_ky;
            for s in 0..p_cnt {
                for c in 0..5 {
                    if p_cnt == 3 && c == 3 {
                        continue;
                    }
                    g_after[s][c] =
                        one_minus * v_tbl_next[s][c] + lam_ky * g_before_next_kyoku_tick0[s][c];
                }
            }
        } else {
            for s in 0..p_cnt {
                for c in 0..5 {
                    if p_cnt == 3 && c == 3 {
                        continue;
                    }
                    g_after[s][c] = g_before_next_kyoku_tick0[s][c];
                }
            }
        }

        let mut seat_target_g20: [Vec<[[f32; 5]; 4]>; 4] = std::array::from_fn(|s| {
            let n_f = ky.seat_evals[s].v_base_rel.len();
            vec![[[0.0f32; 5]; 4]; n_f]
        });
        let mut seat_raw_advantages: [Vec<f32>; 4] = std::array::from_fn(|s| {
            let n_f = ky.seat_evals[s].v_base_rel.len();
            vec![0.0f32; n_f]
        });

        // 2. Synchronous `table_tick` reverse trace (`k = K_m - 1 .. 0`):
        for tick in ky.ticks.iter().rev() {
            let mut active_seats = [0usize; 4];
            let mut m_cnt = 0usize;
            for s in 0..p_cnt {
                if let Some(fref) = tick.seat_frames[s]
                    && is_learner[s]
                    && !fref.is_forced
                    && !fref.actor_overridden
                {
                    active_seats[m_cnt] = s;
                    m_cnt += 1;
                }
            }

            if m_cnt == 0 {
                // M_k == \varnothing: passive / forced learner frames take rotated G_after, adv = 0.0, G_before = gamma * G_after.
                for i in 0..p_cnt {
                    if !is_learner[i] {
                        continue;
                    }
                    if let Some(fref) = tick.seat_frames[i] {
                        seat_target_g20[i][fref.frame_idx] =
                            rotate_abs_g20_to_rel(&g_after, i as u8, p_cnt);
                        seat_raw_advantages[i][fref.frame_idx] = 0.0;
                    }
                }
                for s in 0..p_cnt {
                    for c in 0..5 {
                        if p_cnt == 3 && c == 3 {
                            continue;
                        }
                        g_after[s][c] *= gamma;
                    }
                }
                continue;
            }

            let mut v_bar_abs = [[[0.0f32; 5]; 4]; 4];
            let mut q_exec_abs = [[[0.0f32; 5]; 4]; 4];
            let mut delta_abs = [[[0.0f32; 5]; 4]; 4];
            let mut delta_ll = [0.0f32; 4];

            for &j in &active_seats[..m_cnt] {
                let fi = tick.seat_frames[j].expect("active seat frame").frame_idx;
                v_bar_abs[j] =
                    rotate_rel_g20_to_abs(&ky.seat_evals[j].v_base_rel[fi], j as u8, p_cnt);
                q_exec_abs[j] =
                    rotate_rel_g20_to_abs(&ky.seat_evals[j].q_exec_rel[fi], j as u8, p_cnt);
                for s in 0..p_cnt {
                    for c in 0..5 {
                        if p_cnt == 3 && c == 3 {
                            continue;
                        }
                        delta_abs[j][s][c] = q_exec_abs[j][s][c] - v_bar_abs[j][s][c];
                    }
                }
                delta_ll[j] = if is_off_policy {
                    ky.seat_evals[j].eval_log_probs[fi] - ky.seat_evals[j].beh_log_probs[fi]
                } else {
                    0.0
                };
            }

            let mut y_abs_per_seat = [[[0.0f32; 5]; 4]; 4];
            let mut g_before = [[0.0f32; 5]; 4];

            if m_cnt == 1 {
                // Branch A: Single-player decision frame `|M_k| == 1` (`M_k = {j}`)
                let j = active_seats[0];
                let c_k = if is_off_policy {
                    delta_ll[j].clamp(-20.0, 0.0).exp()
                } else {
                    1.0
                };
                y_abs_per_seat[j] = g_after;
                for s in 0..p_cnt {
                    for c in 0..5 {
                        if p_cnt == 3 && c == 3 {
                            continue;
                        }
                        g_before[s][c] = gamma
                            * (v_bar_abs[j][s][c]
                                + gae_lambda * c_k * (g_after[s][c] - q_exec_abs[j][s][c]));
                    }
                }
            } else {
                // Branch B: Simultaneous claim frame `|M_k| >= 2` (log-sum doubly-robust counterfactual correction)
                let mut sum_dll = 0.0f32;
                let mut sum_delta = [[0.0f32; 5]; 4];
                let mut v_avg = [[0.0f32; 5]; 4];
                let inv_m = 1.0f32 / (m_cnt as f32);

                for &j in &active_seats[..m_cnt] {
                    sum_dll += delta_ll[j];
                    for s in 0..p_cnt {
                        for c in 0..5 {
                            if p_cnt == 3 && c == 3 {
                                continue;
                            }
                            sum_delta[s][c] += delta_abs[j][s][c];
                            v_avg[s][c] += inv_m * v_bar_abs[j][s][c];
                        }
                    }
                }

                for &j in &active_seats[..m_cnt] {
                    let rho_minus_j = if is_off_policy {
                        (sum_dll - delta_ll[j]).clamp(-20.0, ln_rho_max).exp()
                    } else {
                        1.0
                    };
                    for s in 0..p_cnt {
                        for c in 0..5 {
                            if p_cnt == 3 && c == 3 {
                                continue;
                            }
                            let other_deltas = sum_delta[s][c] - delta_abs[j][s][c];
                            y_abs_per_seat[j][s][c] = q_exec_abs[j][s][c]
                                + rho_minus_j
                                    * (g_after[s][c] - q_exec_abs[j][s][c] - other_deltas);
                        }
                    }
                }

                let rho_trace = if is_off_policy {
                    sum_dll.clamp(-20.0, 0.0).exp()
                } else {
                    1.0
                };
                for s in 0..p_cnt {
                    for c in 0..5 {
                        if p_cnt == 3 && c == 3 {
                            continue;
                        }
                        g_before[s][c] = gamma
                            * (v_avg[s][c]
                                + gae_lambda
                                    * rho_trace
                                    * (g_after[s][c] - v_avg[s][c] - sum_delta[s][c]));
                    }
                }
            }

            let mut is_in_mk = [false; 4];
            for &j in &active_seats[..m_cnt] {
                is_in_mk[j] = true;
                let fi = tick.seat_frames[j].expect("active seat frame").frame_idx;
                seat_target_g20[j][fi] = rotate_abs_g20_to_rel(&y_abs_per_seat[j], j as u8, p_cnt);
                let mut adv5 = [0.0f32; 5];
                for c in 0..5 {
                    if p_cnt == 3 && c == 3 {
                        continue;
                    }
                    adv5[c] = y_abs_per_seat[j][j][c] - v_bar_abs[j][j][c];
                }
                seat_raw_advantages[j][fi] =
                    project_mikiri_scalar_advantage(cond, num_players, &adv5);
            }

            for i in 0..p_cnt {
                if !is_learner[i] {
                    continue;
                }
                if !is_in_mk[i]
                    && let Some(fref) = tick.seat_frames[i]
                {
                    seat_target_g20[i][fref.frame_idx] =
                        rotate_abs_g20_to_rel(&g_before, i as u8, p_cnt);
                    seat_raw_advantages[i][fref.frame_idx] = 0.0;
                }
            }

            g_after = g_before;
        }

        g_before_next_kyoku_tick0 = g_after;
        out_rev.push(V2TableKyokuTargets {
            seat_target_g20,
            seat_raw_advantages,
            g_before_tick0_abs: g_after,
        });
    }

    out_rev.reverse();
    out_rev
}

/// Compute whole-epoch unbiased sample mean & standard deviation (`N - 1` denominator, matching
/// PyTorch `Tensor.std(unbiased=True)`), returning `(mu_epoch, sigma_epoch, raw_std_n1)`.
pub fn compute_unbiased_epoch_mean_std(values: &[f32]) -> (f32, f32, f32) {
    let n = values.len();
    if n == 0 {
        return (0.0, 1.0, 0.0);
    }
    let mut mean = 0.0f64;
    let mut m2 = 0.0f64;
    for (idx, &v) in values.iter().enumerate() {
        let x = v as f64;
        let delta = x - mean;
        mean += delta / ((idx + 1) as f64);
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    let var_n1 = if n > 1 { m2 / ((n - 1) as f64) } else { 0.0 };
    let raw_std = var_n1.max(0.0).sqrt() as f32;
    let sigma = raw_std.max(1e-6) + 1e-8;
    (mean as f32, sigma, raw_std)
}

const fn default_t_stable() -> usize {
    600
}
const fn default_macro_steps() -> usize {
    16
}
const fn default_actor_macro_steps() -> usize {
    4
}
const fn default_critic_macro_steps() -> usize {
    16
}
const fn default_max_concurrent_tables() -> usize {
    128
}
const fn default_critic_passes() -> usize {
    2
}
const fn default_critic_replay_games() -> usize {
    1_024
}
const fn default_lambda_kyoku() -> f32 {
    1.0
}
const fn default_reverse_kl_kappa() -> f32 {
    0.02
}
const fn default_sim_claim_rho_max() -> f32 {
    4.0
}
const fn default_actor_lr() -> f32 {
    1.5e-4
}
const fn default_critic_lr() -> f32 {
    2.5e-4
}
const fn default_distill_lr() -> f32 {
    1.2e-3
}
const fn default_muon_momentum() -> f32 {
    0.95
}
const fn default_muon_wd() -> f32 {
    0.01
}
const fn default_max_grad_norm() -> f32 {
    1.0
}
const fn default_ema_decay() -> f32 {
    0.996
}
const fn default_tail_ema_decay() -> f32 {
    0.9985
}
const fn default_tail_save_interval() -> usize {
    20
}

/// Full configuration for `Janri v2` Stage 2 Whole-Table Pure Self-Play `VRPO` (`train-v2-vrpo`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoConfig {
    pub init_weights_path: Option<PathBuf>,
    pub distill_teacher_path: Option<PathBuf>,
    pub mjson_bc_paths: Vec<PathBuf>,
    pub distill_epochs: usize,
    pub distill_suit_augment: bool,
    /// Stage B frozen-Actor Critic warmup epochs (`12` default).
    pub warmup_critic_epochs: usize,
    /// `FTT` Eq. (C.3) plateau length $T_{\text{stable}}$ (`500` default; $f(i) = \min(1, T_{\text{stable}} / i)$).
    #[serde(default = "default_t_stable")]
    pub t_stable: usize,
    /// Total training epochs (`1000` default).
    pub epochs: usize,
    /// Self-play Hanchan games generated per epoch (`128` default).
    pub games_per_epoch: usize,
    /// Max concurrent self-play tables in Step 0 (`128` default).
    #[serde(default = "default_max_concurrent_tables")]
    pub max_concurrent_tables: usize,
    /// Number of globally shuffled macro-steps (legacy fallback / distill pass, `16` default).
    #[serde(default = "default_macro_steps")]
    pub macro_steps: usize,
    /// Number of globally shuffled Actor macro-steps per epoch (`4` default in v3).
    #[serde(default = "default_actor_macro_steps")]
    pub actor_macro_steps: usize,
    /// Number of globally shuffled Critic macro-steps per pass (`16` default in v3).
    #[serde(default = "default_critic_macro_steps")]
    pub critic_macro_steps: usize,
    /// Number of seat-kyoku sequences packed per GPU micro-batch (`16` default on 24GB 3090 Ti).
    pub microbatch_kyokus: usize,
    /// Actor optimization passes over Step 1 on-policy advantages (`1` default per `FTT` Appendix C).
    pub ppo_epochs_per_rollout: usize,
    /// Critic optimization passes in Step 2 (`2` default: Pass 1 `CriticWithPubAux`, Pass 2 `CriticOnlyNoAux`).
    #[serde(default = "default_critic_passes")]
    pub critic_passes: usize,
    /// Host-RAM `V2CompactHanchanReplay` buffer capacity in full Hanchans (`8192` default, `< 100 MB` RAM).
    #[serde(default = "default_critic_replay_games")]
    pub critic_replay_games: usize,
    /// Minimum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0024` default).
    pub alpha_min: f32,
    /// Maximum QRE temperature `\alpha` sampled log-uniformly once per Hanchan (`0.0038` default).
    pub alpha_max: f32,
    /// Fixed cross-kyoku scoreboard bootstrap parameter $\lambda_{\text{kyoku}}$ (`0.25` default, never annealed to `1.0`).
    #[serde(default = "default_lambda_kyoku")]
    pub lambda_kyoku: f32,
    pub gamma: f32,
    pub gae_lambda: f32,
    /// Base PPO clipping epsilon $\varepsilon_0$ (`0.10` default, annealed as $\varepsilon_0 f(i)$).
    pub clip_eps: f32,
    /// Reverse-KL trust-region penalty $\kappa$ inside $c_t = \mathrm{detach}(\widetilde{A}_t - \kappa \log \rho_t)$ (`0.02` default).
    #[serde(default = "default_reverse_kl_kappa")]
    pub reverse_kl_kappa: f32,
    /// Simultaneous-claim counterfactual importance ratio cap $\bar{\rho}$ (`4.0` default).
    #[serde(default = "default_sim_claim_rho_max")]
    pub sim_claim_rho_max: f32,
    pub q_loss_coef: f32,
    pub aux_loss_coef: f32,
    #[serde(default)]
    pub raw_score_bonus_per_10k: f32,
    /// Base Actor learning rate $\eta_{\text{actor}, 0}$ (`1.5e-4` default for both Actor `Muon` & `AdamW`).
    #[serde(default = "default_actor_lr")]
    pub actor_lr: f32,
    /// Base Critic learning rate $\eta_{\text{critic}, 0}$ (`2.5e-4` default for both Critic `Muon` & `AdamW`).
    #[serde(default = "default_critic_lr")]
    pub critic_lr: f32,
    #[serde(default = "default_distill_lr")]
    pub distill_lr: f32,
    #[serde(default = "default_muon_momentum")]
    pub muon_momentum: f32,
    /// Weight decay applied strictly to `Muon` internal block 2D matrices (`0.01` default; `AdamW` forced `0.0`).
    #[serde(default = "default_muon_wd")]
    pub muon_wd: f32,
    #[serde(default = "default_max_grad_norm")]
    pub max_grad_norm: f32,
    /// Per-epoch fixed EMA decay during $i \le T_{\text{stable}}$ (`0.990` default).
    #[serde(default = "default_ema_decay")]
    pub ema_decay: f32,
    /// Per-epoch fixed EMA decay during $i > T_{\text{stable}}$ annealing tail (`0.997` default).
    #[serde(default = "default_tail_ema_decay")]
    pub tail_ema_decay: f32,
    /// Epoch interval for exporting `tail_epoch_*.safetensors` when $i > T_{\text{stable}}$ (`10` default).
    #[serde(default = "default_tail_save_interval")]
    pub tail_save_interval: usize,
    pub ruleset_mix: RulesetMixConfig,
    pub seat_assignment: SeatAssignmentConfig,
    pub league_snapshot_interval: usize,
    pub max_league_snapshots: usize,
    pub examiner_weights_path: Option<PathBuf>,
    pub examiner_retire_epochs: Option<usize>,
    pub model_config: ModelConfig,
    pub use_cuda: bool,
    pub cuda_device: usize,
    #[serde(default)]
    pub cuda_devices: Vec<usize>,
    pub use_bf16: bool,
    pub worker_listen: Option<String>,
    pub worker_token: Option<String>,
    pub worker_sync_every: usize,
    pub allow_pure_cpu_smoke: bool,
    pub seed: u64,
    pub eval_anchor_path: Option<PathBuf>,
    pub eval_interval: usize,
    pub eval_wall_sets: usize,
    pub eval_rulesets: Vec<(String, RulesetConfig)>,
    pub checkpoint_interval: usize,
    pub resume: bool,
    pub resume_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub output_dtype: SafetensorsDtype,
    pub strip_oracle_critic_on_output: bool,
    pub output_path: PathBuf,
    /// Optional Gate 4 state-lock verification toggle recording `Q_oracle` SHA-256 hashes before/after Step 1.
    #[serde(default)]
    pub verify_epoch_state_locks: bool,
}

impl V2VrpoConfig {
    /// 3-player Sanma Whole-Table `VRPO` default configuration.
    pub fn sanma_damped_default() -> Self {
        Self {
            ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
            model_config: ModelConfig::v2_sanma_default(),
            eval_rulesets: vec![
                (
                    "tenhou-sanma-hanchan".to_string(),
                    RulesetConfig::tenhou_sanma_hanchan(),
                ),
                (
                    "sanma-openskill".to_string(),
                    RulesetConfig::sanma_openskill(),
                ),
                (
                    "majsoul-sanma".to_string(),
                    RulesetConfig::mahjong_soul_sanma_hanchan(),
                ),
            ],
            output_path: PathBuf::from("models/janri_v2_sanma_ftt.safetensors"),
            ..Self::default()
        }
    }
}

impl Default for V2VrpoConfig {
    fn default() -> Self {
        let pure_self_play_seats = SeatAssignmentConfig {
            self_play_seat_prob: 1.0,
            pfsp_power: 2.0,
            min_learner_seats: 4,
            examiner_floor_prob: 0.0,
            active_cohort_size: 2,
        };
        Self {
            init_weights_path: None,
            distill_teacher_path: None,
            mjson_bc_paths: Vec::new(),
            distill_epochs: 0,
            distill_suit_augment: true,
            warmup_critic_epochs: 48,
            t_stable: 600,
            epochs: 1_000,
            games_per_epoch: 128,
            max_concurrent_tables: 128,
            macro_steps: 16,
            actor_macro_steps: 4,
            critic_macro_steps: 16,
            microbatch_kyokus: 16,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            critic_replay_games: 1_024,
            alpha_min: 0.003,
            alpha_max: 0.003,
            lambda_kyoku: 1.0,
            gamma: 1.0,
            gae_lambda: 0.99,
            clip_eps: 0.10,
            reverse_kl_kappa: 0.02,
            sim_claim_rho_max: 4.0,
            q_loss_coef: 1.0,
            aux_loss_coef: 0.25,
            raw_score_bonus_per_10k: 0.0,
            actor_lr: 1.5e-4,
            critic_lr: 2.5e-4,
            distill_lr: 1.2e-3,
            muon_momentum: 0.95,
            muon_wd: 0.01,
            max_grad_norm: 1.0,
            ema_decay: 0.996,
            tail_ema_decay: 0.9985,
            tail_save_interval: 20,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            seat_assignment: pure_self_play_seats,
            league_snapshot_interval: 0,
            max_league_snapshots: 8,
            examiner_weights_path: None,
            examiner_retire_epochs: None,
            model_config: ModelConfig::v2_default(),
            use_cuda: false,
            cuda_device: 0,
            cuda_devices: Vec::new(),
            use_bf16: true,
            worker_listen: None,
            worker_token: None,
            worker_sync_every: 1,
            allow_pure_cpu_smoke: false,
            seed: 20261218,
            eval_anchor_path: None,
            eval_interval: 100,
            eval_wall_sets: 125,
            eval_rulesets: vec![
                (
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                ),
                (
                    "riichi-dev-openskill".to_string(),
                    RulesetConfig::riichi_dev_openskill(),
                ),
                (
                    "mahjong-soul".to_string(),
                    RulesetConfig::mahjong_soul_hanchan(),
                ),
                ("m-league".to_string(), RulesetConfig::m_league()),
            ],
            checkpoint_interval: 10,
            resume: false,
            resume_dir: None,
            save_dir: None,
            output_dtype: SafetensorsDtype::F32,
            strip_oracle_critic_on_output: true,
            output_path: PathBuf::from("models/janri_v2_ftt.safetensors"),
            verify_epoch_state_locks: false,
        }
    }
}

/// Summary report returned by [`run_v2_vrpo`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2VrpoReport {
    pub epochs_completed: usize,
    pub distill_epochs_run: usize,
    pub critic_warmup_epochs_run: usize,
    pub vrpo_rl_epochs_run: usize,
    pub total_games: usize,
    pub total_kyokus: usize,
    pub total_optim_steps: usize,
    pub initial_metrics: V2TrainMetrics,
    pub final_metrics: V2TrainMetrics,
    pub last_adv_std_raw: f32,
    pub last_adv_std_norm: f32,
    pub last_macro_step1_clip_frac: f32,
    pub last_macro_steps_2_to_m_clip_frac: f32,
    pub low_alpha_entropy: f32,
    pub high_alpha_entropy: f32,
    pub last_pre_step1_q_oracle_hash: Option<String>,
    pub last_post_step1_q_oracle_hash: Option<String>,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub output_path: PathBuf,
}

fn to_legacy_rl_metrics(m: V2TrainMetrics) -> RlStepMetrics {
    RlStepMetrics {
        policy_loss: m.policy_loss,
        value_loss: m.pub_value_loss,
        kl_div: 0.0,
        oracle_value_loss: m.q_oracle_loss,
        grad_norm: m.grad_norm,
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        table_value_loss: m.table_value_loss,
        hl_gauss_loss: 0.0,
        aux_loss: Some(m.aux_loss),
        critic_grad_norm: Some(m.critic_grad_norm),
    }
}

fn from_legacy_rl_metrics(m: RlStepMetrics) -> V2TrainMetrics {
    V2TrainMetrics {
        policy_loss: m.policy_loss,
        q_oracle_loss: m.oracle_value_loss,
        pub_value_loss: m.value_loss,
        table_value_loss: m.table_value_loss,
        aux_loss: m.aux_loss.unwrap_or(m.hl_gauss_loss),
        policy_entropy: m.policy_entropy,
        clip_fraction: m.clip_fraction,
        top1_acc: 0.0,
        grad_norm: m.grad_norm,
        critic_grad_norm: m.critic_grad_norm.unwrap_or(0.0),
    }
}

/// Compute a deterministic SHA-256 digest over all non-Actor (`!is_v2_actor_param`, incl.
/// `ftt.critic_cond.fc1.weight` and `ftt.q_oracle.*`) tensor names, shapes, and raw IEEE-754 bytes.
pub fn hash_v2_non_actor_tensors(weights: &JanriWeights) -> String {
    let mut raw_bytes: Vec<u8> = Vec::with_capacity(1024 * 1024);
    for pt in &weights.tensors {
        if !JanriWeights::is_v2_actor_param(&pt.name) {
            raw_bytes.extend_from_slice(pt.name.as_bytes());
            for &d in &pt.shape {
                raw_bytes.extend_from_slice(&(d as u64).to_le_bytes());
            }
            for &v in &pt.data {
                raw_bytes.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    sha256_hex(&raw_bytes)
}

/// Alias retained for compatibility; hashes all `!is_v2_actor_param` tensors (incl. `ftt.critic_cond.*`).
#[inline]
pub fn hash_v2_q_oracle_tensors(weights: &JanriWeights) -> String {
    hash_v2_non_actor_tensors(weights)
}

/// Evaluate `P`-seat (`4`-seat × `5` in 4P; `3`-seat × `5` with `abs=3` & `col=3` locked `0.0` in 3P Sanma)
/// centered `TableValueHead` predictions across inter-kyoku scoreboard boundaries:
/// cols `0..P` doubly zero-sum centered; col `4` (score delta) 1D seat-mean centered across `0..P`.
pub fn eval_centered_4seat_table_boundaries(
    engine: &InferenceEngine,
    quads: &[[[f32; TABLE_OBS_DIM]; 4]],
    conds: &[V2RewardCond],
    num_players: u8,
) -> Vec<[[f32; 5]; 4]> {
    if quads.is_empty() {
        return Vec::new();
    }
    if num_players == 3 {
        let mut flat_obs = Vec::with_capacity(quads.len() * 3);
        let mut flat_conds = Vec::with_capacity(quads.len() * 3);
        for (q, &c) in quads.iter().zip(conds.iter()) {
            flat_obs.extend_from_slice(&q[..3]);
            flat_conds.extend([c; 3]);
        }
        let raw = engine.forward_table_values(&flat_obs, &flat_conds);
        let mut out = Vec::with_capacity(quads.len());
        for chunk in raw.as_chunks::<3>().0 {
            let mut centered = [[0.0f32; 5]; 4];
            let inv3 = 1.0f32 / 3.0f32;
            for s in 0..3 {
                let row_mean = (chunk[s][0] + chunk[s][1] + chunk[s][2]) * inv3;
                centered[s][0] = chunk[s][0] - row_mean;
                centered[s][1] = chunk[s][1] - row_mean;
                centered[s][2] = chunk[s][2] - row_mean;
                centered[s][3] = 0.0;
            }
            for r in 0..3 {
                let col_mean = (centered[0][r] + centered[1][r] + centered[2][r]) * inv3;
                for row in &mut centered[..3] {
                    row[r] -= col_mean;
                }
            }
            let s_mean = (chunk[0][4] + chunk[1][4] + chunk[2][4]) * inv3;
            for s in 0..3 {
                centered[s][4] = chunk[s][4] - s_mean;
            }
            out.push(centered);
        }
        return out;
    }

    let mut flat_obs = Vec::with_capacity(quads.len() * 4);
    let mut flat_conds = Vec::with_capacity(quads.len() * 4);
    for (q, &c) in quads.iter().zip(conds.iter()) {
        flat_obs.extend_from_slice(q);
        flat_conds.extend([c; 4]);
    }
    let raw = engine.forward_table_values(&flat_obs, &flat_conds);
    let mut out = Vec::with_capacity(quads.len());
    for chunk in raw.as_chunks::<4>().0 {
        let mut centered = [[0.0f32; 5]; 4];
        for s in 0..4 {
            let row_mean = 0.25 * (chunk[s][0] + chunk[s][1] + chunk[s][2] + chunk[s][3]);
            for r in 0..4 {
                centered[s][r] = chunk[s][r] - row_mean;
            }
        }
        for r in 0..4 {
            let col_mean =
                0.25 * (centered[0][r] + centered[1][r] + centered[2][r] + centered[3][r]);
            for s in 0..4 {
                centered[s][r] -= col_mean;
            }
        }
        let s_mean = 0.25 * (chunk[0][4] + chunk[1][4] + chunk[2][4] + chunk[3][4]);
        for s in 0..4 {
            centered[s][4] = chunk[s][4] - s_mean;
        }
        out.push(centered);
    }
    out
}

/// Partition a length-sorted sequence slice (`0..total`) into `(start, end)` microbatch ranges
/// bounded by BOTH `max_seqs` (`mb_size`) AND `max_padded_frames` (`mb_size * 96`) so ultra-long
/// `140+`-frame multi-claim kyokus never blow up GPU VRAM while `V2GlobalDenoms` keeps gradients exact.
pub(crate) fn bounded_seq_microbatch_ranges<F: Fn(usize) -> usize>(
    total: usize,
    frame_len_at: F,
    max_seqs: usize,
) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let cap_seqs = max_seqs.max(1);
    let cap_frames = cap_seqs.saturating_mul(96).max(96);
    let mut ranges = Vec::with_capacity(total.div_ceil(cap_seqs));
    let mut start = 0usize;
    while start < total {
        let mut end = start + 1;
        let mut max_t = frame_len_at(start).max(1);
        while end < total && (end - start) < cap_seqs {
            let cand_max_t = max_t.max(frame_len_at(end).max(1));
            if (end - start + 1).saturating_mul(cand_max_t) > cap_frames {
                break;
            }
            max_t = cand_max_t;
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Pack a slice of non-empty `[&V2KyokuRecord]` into a padded `[B_seq, T_pad]` [`V2SeqEvalMicroBatch`].
fn pack_v2_seq_eval_microbatch(
    kyokus: &[&V2KyokuRecord],
    include_reward_proj: bool,
    num_players: u8,
) -> V2SeqEvalMicroBatch {
    let b = kyokus.len();
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };
    let t_max = kyokus
        .iter()
        .map(|k| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = Vec::with_capacity(b * 6);
    let mut reward_proj5_f32 = if include_reward_proj {
        Vec::with_capacity(b * 5)
    } else {
        Vec::new()
    };
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];

    for (bi, ky) in kyokus.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        if include_reward_proj {
            let scale = mikiri_reward_scale(num_players) / ky.cond.rms_total(num_players).max(1e-6);
            let mut p5 = [0.0f32; 5];
            for r in 0..p_cnt {
                p5[r] = scale * ky.cond.rank_weights.0[r];
            }
            p5[4] = scale * ky.cond.point_bonus_per_10k.max(0.0);
            reward_proj5_f32.extend_from_slice(&p5);
        }
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
        }
    }

    V2SeqEvalMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        reward_proj5_f32,
        legal_masks_u64,
        executed_actions,
        ora_sp,
        ora_gl,
    }
}

/// Flat sparse targets for Step 1 (`ActorOnly` Pearson `χ²` DR-VRPO): stores legal-only
/// `old_probs` and `q_adv` (compact in Host RAM, scattered into `[BT, 684]` per micro-batch!).
struct FlatActorSeatTargets {
    is_forced: Box<[bool]>,
    legal_old_probs: Box<[f32]>,
    legal_q_adv: Box<[f32]>,
    old_log_probs: Box<[f32]>,
    tilde_residuals: Box<[f32]>,
    beh_corrs: Box<[f32]>,
    frame_legal_offsets: Box<[u32]>,
}

/// Flat scalar targets for Step 2 (`CriticWithPubAux` / `CriticOnlyNoAux`): stores `target_g20`
/// (uniform-legal-mean Dueling needs no `old_probs` in Step 2!).
struct FlatCriticSeatTargets {
    target_g20: Box<[[[f32; 5]; 4]]>,
}

#[derive(Clone, Copy, Debug)]
struct SeatKyokuRef {
    h_idx: usize,
    k_idx: usize,
    seat: u8,
    frame_count: u16,
}

#[derive(Clone, Copy, Debug)]
struct TableScoreboardSample {
    table_obs: [f32; TABLE_OBS_DIM],
    cond6: [f32; 6],
    terminal_v5: [f32; 5],
}

enum EvaluatedPassTargets {
    Actor {
        per_hanchan: Vec<Vec<[Option<FlatActorSeatTargets>; 4]>>,
        sigma_epoch: f32,
        raw_adv_std: f32,
        norm_adv_std: f32,
        low_alpha_ent: Option<f32>,
        high_alpha_ent: Option<f32>,
    },
    Critic {
        per_hanchan: Vec<Vec<[Option<FlatCriticSeatTargets>; 4]>>,
    },
}

/// Stream-evaluate `hanchans` in bounded `16`-Hanchan chunks using `materialize_selected_seats_kyoku`
/// on `learner_mask` (P0-2: zero wasted DP/eval or OOB indexing on historical league seats!).
fn evaluate_hanchans_vrpo_streaming(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    table_value_eng: &InferenceEngine,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    num_players: u8,
    mb_size: usize,
    lambda_kyoku: f32,
    gamma: f32,
    gae_lambda: f32,
    sim_claim_rho_max: f32,
    for_critic_pass: bool,
    force_off_policy: bool,
    alpha_split: f32,
) -> EvaluatedPassTargets {
    let n_games = hanchans.len();
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };

    // 1. Batch-evaluate all inter-kyoku scoreboard boundaries `S_{m+1}` (`m + 1 in 1..M`) in one fast call!
    let mut boundary_quads: Vec<[[f32; TABLE_OBS_DIM]; 4]> = Vec::with_capacity(n_games * 11);
    let mut boundary_conds: Vec<V2RewardCond> = Vec::with_capacity(n_games * 11);
    let mut game_boundary_offsets: Vec<usize> = Vec::with_capacity(n_games);

    for hc in hanchans {
        game_boundary_offsets.push(boundary_quads.len());
        let cond = V2RewardCond::from_rules(&hc.rules);
        for nk in hc.kyokus.iter().skip(1) {
            boundary_quads.push(nk.start_table_obs_4seat);
            boundary_conds.push(cond);
        }
    }
    let centered_boundaries = eval_centered_4seat_table_boundaries(
        table_value_eng,
        &boundary_quads,
        &boundary_conds,
        num_players,
    );

    for rep in replicas {
        rep.v2_sync_weights_from(trainer);
    }
    let num_gpus = all_train_engines.len().max(1);

    let mut actor_storage: Vec<Vec<[Option<FlatActorSeatTargets>; 4]>> = if !for_critic_pass {
        hanchans
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut critic_storage: Vec<Vec<[Option<FlatCriticSeatTargets>; 4]>> = if for_critic_pass {
        hanchans
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut all_active_raw_advs: Vec<f32> = Vec::new();
    let mut lo_ent_sum = 0.0f64;
    let mut lo_ent_cnt = 0usize;
    let mut hi_ent_sum = 0.0f64;
    let mut hi_ent_cnt = 0usize;

    // 2. Process Hanchans in bounded 16-game chunks so expanded materialized kyokus are freed immediately!
    const HANCHAN_EVAL_CHUNK: usize = 16;
    for chunk_start in (0..n_games).step_by(HANCHAN_EVAL_CHUNK) {
        let chunk_end = (chunk_start + HANCHAN_EVAL_CHUNK).min(n_games);
        let chunk_slice = &hanchans[chunk_start..chunk_end];

        let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(chunk_slice.len() * 12);
        for (local_h, hc) in chunk_slice.iter().enumerate() {
            for m in 0..hc.kyokus.len() {
                jobs.push((local_h, m));
            }
        }
        let materialized_flat: Vec<(usize, usize, Vec<V2TableTickRecord>, [Option<V2KyokuRecord>; 4])> = jobs
            .into_par_iter()
            .map(|(lh, m)| {
                let hc = &chunk_slice[lh];
                let p_h = hc.rules.active_players();
                let mut learner_mask = 0u8;
                for s in 0..p_h {
                    if hc.is_learner[s] && hc.is_v2_seat[s] {
                        learner_mask |= 1u8 << s;
                    }
                }
                let (ticks_opt, seat_kyokus) =
                    hc.materialize_selected_seats_kyoku(m, learner_mask, true, true, false);
                (lh, m, ticks_opt.unwrap_or_default(), seat_kyokus)
            })
            .collect();

        let mut chunk_mats: Vec<Vec<Option<(Vec<V2TableTickRecord>, [Option<V2KyokuRecord>; 4])>>> =
            chunk_slice
                .iter()
                .map(|hc| (0..hc.kyokus.len()).map(|_| None).collect())
                .collect();
        for (lh, m, ticks, sk) in materialized_flat {
            chunk_mats[lh][m] = Some((ticks, sk));
        }

        // Collect all non-empty learner V2 seat sequences `(lh, m, s)` sorted by frame length for tight GPU eval
        let mut seq_keys: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (lh, hc) in chunk_slice.iter().enumerate() {
            let p_h = hc.rules.active_players();
            for m in 0..hc.kyokus.len() {
                let (_, sk) = chunk_mats[lh][m].as_ref().unwrap();
                for s in 0..p_h {
                    if hc.is_learner[s]
                        && hc.is_v2_seat[s]
                        && let Some(ref rec) = sk[s]
                        && !rec.frames.is_empty()
                    {
                        seq_keys.push((lh, m, s, rec.frames.len()));
                    }
                }
            }
        }
        seq_keys.sort_by_key(|&(_, _, _, flen)| flen);

        let eval_mb_ranges =
            bounded_seq_microbatch_ranges(seq_keys.len(), |i| seq_keys[i].3, mb_size.max(1));
        let key_chunks: Vec<&[(usize, usize, usize, usize)]> = eval_mb_ranges
            .into_iter()
            .map(|(a, b)| &seq_keys[a..b])
            .collect();
        let eval_mbs: Vec<V2SeqEvalMicroBatch> = key_chunks
            .par_iter()
            .map(|kc| {
                let refs: Vec<&V2KyokuRecord> = kc
                    .iter()
                    .map(|&(lh, m, s, _)| {
                        chunk_mats[lh][m].as_ref().unwrap().1[s]
                            .as_ref()
                            .unwrap()
                    })
                    .collect();
                pack_v2_seq_eval_microbatch(&refs, !for_critic_pass, num_players)
            })
            .collect();

        let eval_outs: Vec<_> = if num_gpus == 1 || eval_mbs.len() <= 1 {
            eval_mbs
                .iter()
                .map(|mb| trainer.v2_eval_sequences_no_grad(mb))
                .collect()
        } else {
            let per_gpu: Vec<Vec<(usize, _)>> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(num_gpus);
                for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                    let mbs_ref = &eval_mbs;
                    handles.push(sc.spawn(move || {
                        let mut local = Vec::new();
                        for (mb_i, mb) in mbs_ref.iter().enumerate() {
                            if mb_i % num_gpus == g_idx {
                                local.push((mb_i, eng.v2_eval_sequences_no_grad(mb)));
                            }
                        }
                        local
                    }));
                }
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let mut ordered: Vec<Option<_>> = (0..eval_mbs.len()).map(|_| None).collect();
            for glist in per_gpu {
                for (mb_i, out) in glist {
                    ordered[mb_i] = Some(out);
                }
            }
            ordered.into_iter().map(|x| x.unwrap()).collect()
        };

        struct UnpackedSeatEval {
            v_base_rel: Vec<[[f32; 5]; 4]>,
            q_exec_rel: Vec<[[f32; 5]; 4]>,
            eval_log_probs: Vec<f32>,
            beh_log_probs: Vec<f32>,
            legal_old_probs: Vec<f32>,
            legal_q_adv: Vec<f32>,
            exec_q_adv: Vec<f32>,
            frame_legal_offsets: Vec<u32>,
        }
        let mut unpacked: Vec<Vec<[Option<UnpackedSeatEval>; 4]>> = chunk_slice
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect();

        for ((kc, mb), out) in key_chunks.iter().zip(eval_mbs.iter()).zip(eval_outs.iter()) {
            let t_max = mb.max_seq_len;
            for (bi, &(lh, m, s, flen)) in kc.iter().enumerate() {
                let ky_rec = chunk_mats[lh][m].as_ref().unwrap().1[s].as_ref().unwrap();
                let mut v_base_rel = Vec::with_capacity(flen);
                let mut q_exec_rel = Vec::with_capacity(flen);
                let mut eval_log_probs = Vec::with_capacity(flen);
                let mut beh_log_probs = Vec::with_capacity(flen);
                let mut legal_old_probs = if !for_critic_pass {
                    Vec::with_capacity(flen * 12)
                } else {
                    Vec::new()
                };
                let mut legal_q_adv = if !for_critic_pass {
                    Vec::with_capacity(flen * 12)
                } else {
                    Vec::new()
                };
                let mut exec_q_adv = if !for_critic_pass {
                    Vec::with_capacity(flen)
                } else {
                    Vec::new()
                };
                let mut frame_legal_offsets = if !for_critic_pass {
                    Vec::with_capacity(flen + 1)
                } else {
                    Vec::new()
                };
                if !for_critic_pass {
                    frame_legal_offsets.push(0);
                }

                for (ti, fr) in ky_rec.frames.iter().enumerate() {
                    let flat_i = bi * t_max + ti;
                    let mut vb = [[0.0f32; 5]; 4];
                    let mut qe = [[0.0f32; 5]; 4];
                    let vb_src = &out.v_base[flat_i * 20..(flat_i + 1) * 20];
                    let qe_src = &out.q_exec[flat_i * 20..(flat_i + 1) * 20];
                    for rel in 0..4 {
                        vb[rel].copy_from_slice(&vb_src[rel * 5..(rel + 1) * 5]);
                        qe[rel].copy_from_slice(&qe_src[rel * 5..(rel + 1) * 5]);
                    }
                    v_base_rel.push(vb);
                    q_exec_rel.push(qe);
                    eval_log_probs.push(out.exec_log_probs[flat_i]);
                    beh_log_probs.push(fr.worker_old_log_prob);

                    if !for_critic_pass {
                        let pi_slice =
                            &out.old_probs[flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS];
                        let qa_slice = &out.hero_q_adv684
                            [flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS];
                        for a in fr.legal_mask.iter() {
                            legal_old_probs.push(pi_slice[a.index()]);
                            legal_q_adv.push(qa_slice[a.index()]);
                        }
                        frame_legal_offsets.push(legal_old_probs.len() as u32);
                        exec_q_adv.push(qa_slice[fr.executed_action.index()]);
                        if !fr.is_actor_inactive() {
                            let ent = out.entropies[flat_i];
                            if ky_rec.alpha < alpha_split {
                                lo_ent_sum += ent as f64;
                                lo_ent_cnt += 1;
                            } else {
                                hi_ent_sum += ent as f64;
                                hi_ent_cnt += 1;
                            }
                        }
                    }
                }

                unpacked[lh][m][s] = Some(UnpackedSeatEval {
                    v_base_rel,
                    q_exec_rel,
                    eval_log_probs,
                    beh_log_probs,
                    legal_old_probs,
                    legal_q_adv,
                    exec_q_adv,
                    frame_legal_offsets,
                });
            }
        }

        // Run synchronous whole-table backward trace per Hanchan in this chunk!
        let empty_g20: &[[[f32; 5]; 4]] = &[];
        let empty_f32: &[f32] = &[];
        for (lh, hc) in chunk_slice.iter().enumerate() {
            let global_h = chunk_start + lh;
            let b_off = game_boundary_offsets[global_h];
            let m_len = hc.kyokus.len();
            let cond = V2RewardCond::from_rules(&hc.rules);
            let learner_arr: [bool; 4] =
                std::array::from_fn(|s| s < p_cnt && hc.is_learner[s] && hc.is_v2_seat[s]);

            let mut ky_evals: Vec<V2TableKyokuEval<'_>> = Vec::with_capacity(m_len);
            for m in 0..m_len {
                let next_v = if m + 1 < m_len {
                    Some(centered_boundaries[b_off + m])
                } else {
                    None
                };
                let ticks = chunk_mats[lh][m].as_ref().unwrap().0.as_slice();
                let seat_evals: [V2SeatKyokuEval<'_>; 4] = std::array::from_fn(|s| {
                    if let Some(ref u) = unpacked[lh][m][s] {
                        V2SeatKyokuEval {
                            v_base_rel: u.v_base_rel.as_slice(),
                            q_exec_rel: u.q_exec_rel.as_slice(),
                            eval_log_probs: u.eval_log_probs.as_slice(),
                            beh_log_probs: u.beh_log_probs.as_slice(),
                        }
                    } else {
                        V2SeatKyokuEval {
                            v_base_rel: empty_g20,
                            q_exec_rel: empty_g20,
                            eval_log_probs: empty_f32,
                            beh_log_probs: empty_f32,
                        }
                    }
                });
                ky_evals.push(V2TableKyokuEval {
                    next_kyoku_table_v_all: next_v,
                    ticks,
                    seat_evals,
                });
            }

            let is_off_policy = for_critic_pass || force_off_policy;
            let ky_targets = compute_whole_table_vrpo_hanchan_targets(
                hc.rules.num_players,
                cond,
                hc.terminal_v5_all,
                learner_arr,
                &ky_evals,
                lambda_kyoku,
                gamma,
                gae_lambda,
                sim_claim_rho_max,
                is_off_policy,
            );

            for (m, kt) in ky_targets.into_iter().enumerate() {
                let (_, sk) = chunk_mats[lh][m].as_ref().unwrap();
                let mut tg_arr = kt.seat_target_g20;
                if for_critic_pass {
                    for s in 0..p_cnt {
                        if !learner_arr[s] {
                            continue;
                        }
                        if unpacked[lh][m][s].take().is_some() {
                            critic_storage[global_h][m][s] = Some(FlatCriticSeatTargets {
                                target_g20: std::mem::take(&mut tg_arr[s]).into_boxed_slice(),
                            });
                        }
                    }
                } else {
                    for s in 0..p_cnt {
                        if !learner_arr[s] {
                            continue;
                        }
                        if let Some(u) = unpacked[lh][m][s].take() {
                            let ky_rec = sk[s].as_ref().unwrap();
                            let flen = ky_rec.frames.len();
                            let is_forced: Vec<bool> =
                                ky_rec.frames.iter().map(|f| f.is_actor_inactive()).collect();
                            let y_seat = &tg_arr[s];
                            let mut raw_residuals = Vec::with_capacity(flen);
                            let mut beh_corrs = Vec::with_capacity(flen);
                            for ti in 0..flen {
                                if is_forced[ti] {
                                    raw_residuals.push(0.0);
                                    beh_corrs.push(1.0);
                                } else {
                                    let mut diff5 = [0.0f32; 5];
                                    for c in 0..5 {
                                        if p_cnt == 3 && c == 3 {
                                            continue;
                                        }
                                        diff5[c] = y_seat[ti][0][c] - u.q_exec_rel[ti][0][c];
                                    }
                                    let r_t =
                                        project_mikiri_scalar_advantage(cond, num_players, &diff5);
                                    let a_total = u.exec_q_adv[ti] + r_t;
                                    all_active_raw_advs.push(a_total);
                                    raw_residuals.push(r_t);
                                    let bc = if force_off_policy {
                                        (u.eval_log_probs[ti] - u.beh_log_probs[ti])
                                            .clamp(-2.0, 2.0)
                                            .exp()
                                    } else {
                                        1.0
                                    };
                                    beh_corrs.push(bc);
                                }
                            }
                            // Store Step 1 `eval_log_probs` (same evaluation as `old_probs`!) to avoid BF16 Ring-vs-Seq mismatch.
                            actor_storage[global_h][m][s] = Some(FlatActorSeatTargets {
                                is_forced: is_forced.into_boxed_slice(),
                                legal_old_probs: u.legal_old_probs.into_boxed_slice(),
                                legal_q_adv: u.legal_q_adv.into_boxed_slice(),
                                old_log_probs: u.eval_log_probs.into_boxed_slice(),
                                tilde_residuals: raw_residuals.into_boxed_slice(),
                                beh_corrs: beh_corrs.into_boxed_slice(),
                                frame_legal_offsets: u.frame_legal_offsets.into_boxed_slice(),
                            });
                        }
                    }
                }
            }
        }
    }

    if for_critic_pass {
        EvaluatedPassTargets::Critic {
            per_hanchan: critic_storage,
        }
    } else {
        // Spec §5.2: divide strictly by `sigma_epoch = max(Std(A_t^total), 1e-4)` — NO `mu_epoch` subtraction!
        let (_, _, raw_adv_std) = compute_unbiased_epoch_mean_std(&all_active_raw_advs);
        let sigma_epoch = raw_adv_std.max(1e-4);
        let inv_sigma = 1.0f32 / sigma_epoch;
        let norm_active_vals: Vec<f32> =
            all_active_raw_advs.iter().map(|&x| x * inv_sigma).collect();
        let (_, _, norm_adv_std) = compute_unbiased_epoch_mean_std(&norm_active_vals);

        for game_vec in &mut actor_storage {
            for ky_seats in game_vec {
                for slot in ky_seats.iter_mut().flatten() {
                    for ti in 0..slot.is_forced.len() {
                        let st = slot.frame_legal_offsets[ti] as usize;
                        let en = slot.frame_legal_offsets[ti + 1] as usize;
                        if slot.is_forced[ti] {
                            slot.tilde_residuals[ti] = 0.0;
                            for v in &mut slot.legal_q_adv[st..en] {
                                *v = 0.0;
                            }
                        } else {
                            slot.tilde_residuals[ti] *= inv_sigma;
                            for v in &mut slot.legal_q_adv[st..en] {
                                *v *= inv_sigma;
                            }
                        }
                    }
                }
            }
        }
        let low_alpha_ent = (lo_ent_cnt > 0).then(|| (lo_ent_sum / (lo_ent_cnt as f64)) as f32);
        let high_alpha_ent = (hi_ent_cnt > 0).then(|| (hi_ent_sum / (hi_ent_cnt as f64)) as f32);

        EvaluatedPassTargets::Actor {
            per_hanchan: actor_storage,
            sigma_epoch,
            raw_adv_std,
            norm_adv_std,
            low_alpha_ent,
            high_alpha_ent,
        }
    }
}

/// Pack a Step 1 `ActorOnly` DR-VRPO micro-batch (zero `ora_sp`/`ora_gl`/`table_*` allocation).
fn pack_v2_actor_only_microbatch(
    items: &[(&V2KyokuRecord, &FlatActorSeatTargets)],
    num_players: u8,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = items
        .iter()
        .map(|(k, _)| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = Vec::with_capacity(b * 6);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
    let mut old_log_probs = vec![0.0f32; bt];
    let mut tilde_q_adv684 = vec![0.0f32; bt * NUM_V2_ACTIONS];
    let mut tilde_residuals = vec![0.0f32; bt];
    let mut beh_corrs = vec![1.0f32; bt];

    for (bi, &(ky, tgt)) in items.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_actor_inactive() {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            old_log_probs[idx] = tgt.old_log_probs[ti];
            tilde_residuals[idx] = tgt.tilde_residuals[ti];
            beh_corrs[idx] = tgt.beh_corrs[ti];

            let mut cur = tgt.frame_legal_offsets[ti] as usize;
            let dst_p = &mut old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
            let dst_q = &mut tilde_q_adv684[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
            for a in fr.legal_mask.iter() {
                dst_p[a.index()] = tgt.legal_old_probs[cur];
                dst_q[a.index()] = tgt.legal_q_adv[cur];
                cur += 1;
            }
            debug_assert_eq!(cur, tgt.frame_legal_offsets[ti + 1] as usize);
        }
    }

    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20: Vec::new(),
        ora_sp: Vec::new(),
        ora_gl: Vec::new(),
        aux_wait_targets: Vec::new(),
        aux_own_targets: Vec::new(),
        aux_danger_targets: Vec::new(),
        ending_targets: Vec::new(),
        target_policy_probs: None,
        old_probs,
        old_log_probs,
        tilde_q_adv684,
        tilde_residuals,
        beh_corrs,
        table_batch_size: 0,
        table_obs_f32: Vec::new(),
        table_cond6_f32: Vec::new(),
        terminal_v5: Vec::new(),
    }
}

/// Pack a Step 2 Critic micro-batch (`CriticWithPubAux` or `CriticOnlyNoAux`) with decoupled
/// `table_samples` and zero `old_probs` allocation (uniform-legal-mean Dueling!).
fn pack_v2_critic_microbatch(
    items: &[(&V2KyokuRecord, &FlatCriticSeatTargets)],
    table_samples: &[TableScoreboardSample],
    include_aux: bool,
    num_players: u8,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = if b == 0 {
        0
    } else {
        items
            .iter()
            .map(|(k, _)| k.frames.len())
            .max()
            .unwrap_or(1)
            .max(1)
    };
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let aux_stride = 3 * NUM_TILE_TOKENS;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = Vec::with_capacity(b * 6);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g20 = vec![0.0f32; bt * 20];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];

    let mut aux_wait_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut aux_own_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut aux_danger_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut ending_targets = if include_aux {
        Vec::with_capacity(b)
    } else {
        Vec::new()
    };

    for (bi, &(ky, tgt)) in items.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        if include_aux {
            ending_targets.push(ky.ending_class as i64);
        }
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_actor_inactive() {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
            let g20_src = &tgt.target_g20[ti];
            for rel in 0..4 {
                target_g20[idx * 20 + rel * 5..idx * 20 + (rel + 1) * 5]
                    .copy_from_slice(&g20_src[rel]);
            }
            if include_aux {
                for opp in 0..3 {
                    let dst_base = idx * aux_stride + opp * NUM_TILE_TOKENS;
                    aux_wait_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_wait[opp]);
                    aux_own_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_own[opp]);
                    aux_danger_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_danger[opp]);
                }
            }
        }
    }

    let b_tbl = table_samples.len();
    let mut table_obs_f32 = Vec::with_capacity(b_tbl * TABLE_OBS_DIM);
    let mut table_cond6_f32 = Vec::with_capacity(b_tbl * 6);
    let mut terminal_v5 = Vec::with_capacity(b_tbl * 5);
    for ts in table_samples {
        table_obs_f32.extend_from_slice(&ts.table_obs);
        table_cond6_f32.extend_from_slice(&ts.cond6);
        terminal_v5.extend_from_slice(&ts.terminal_v5);
    }

    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20,
        ora_sp,
        ora_gl,
        aux_wait_targets,
        aux_own_targets,
        aux_danger_targets,
        ending_targets,
        target_policy_probs: None,
        old_probs: Vec::new(),
        old_log_probs: Vec::new(),
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        table_batch_size: b_tbl,
        table_obs_f32,
        table_cond6_f32,
        terminal_v5,
    }
}

/// Pack an optional Stage A sequence distillation / `.mjson` BC micro-batch (`V2TrainMode::JointSl`).
fn pack_v2_distill_joint_microbatch(
    items: &[&V2KyokuRecord],
    num_players: u8,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = items
        .iter()
        .map(|k| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let aux_stride = 3 * NUM_TILE_TOKENS;

    let mut seq_lens = vec![0i32; b];
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = vec![0.0f32; b * 6];
    let mut table_obs_f32 = vec![0.0f32; b * TABLE_OBS_DIM];
    let mut terminal_v5 = vec![0.0f32; b * 5];
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g20 = vec![0.0f32; bt * 20];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];
    let mut aux_wait_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_own_targets = vec![0.0f32; bt * aux_stride];
    let mut aux_danger_targets = vec![0.0f32; bt * aux_stride];
    let mut ending_targets = vec![6i64; b];

    let has_soft_teacher = items.iter().any(|ky| {
        ky.frames
            .iter()
            .take(t_max)
            .any(|fr| !fr.is_actor_inactive() && fr.teacher_policy_probs.is_some())
    });
    let mut soft_teacher_probs = has_soft_teacher.then(|| vec![0.0f32; bt * NUM_V2_ACTIONS]);

    for (bi, ky) in items.iter().enumerate() {
        let slen = ky.frames.len().min(t_max);
        seq_lens[bi] = slen as i32;
        cond6_f32[bi * 6..(bi + 1) * 6].copy_from_slice(&ky.cond.cond_in6(num_players));
        table_obs_f32[bi * TABLE_OBS_DIM..(bi + 1) * TABLE_OBS_DIM]
            .copy_from_slice(&ky.start_table_obs);
        terminal_v5[bi * 5..(bi + 1) * 5].copy_from_slice(&ky.terminal_v5);
        ending_targets[bi] = ky.ending_class as i64;
        let mut flat_g20 = [0.0f32; 20];
        for rel in 0..4 {
            flat_g20[rel * 5..(rel + 1) * 5].copy_from_slice(&ky.terminal_g20_rel[rel]);
        }
        for (ti, fr) in ky.frames.iter().take(slen).enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_actor_inactive() {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = idx * cells_stride + ent * V2_MAX_SLOTS;
                cells_i16[c_dst..c_dst + V2_MAX_SLOTS].copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = idx * cont_stride + ent * V2_CONT_DIM;
                cont_f32[f_dst..f_dst + V2_CONT_DIM].copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            target_g20[idx * 20..(idx + 1) * 20].copy_from_slice(&flat_g20);
            if let Some(ref mut tp_buf) = soft_teacher_probs {
                let dst_tp = &mut tp_buf[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
                if let Some(ref tp) = fr.teacher_policy_probs {
                    dst_tp.copy_from_slice(tp.as_slice());
                } else {
                    dst_tp[fr.executed_action.index()] = 1.0;
                }
            }
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
            for opp in 0..3 {
                let dst_base = idx * aux_stride + opp * NUM_TILE_TOKENS;
                aux_wait_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_wait[opp]);
                aux_own_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_own[opp]);
                aux_danger_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                    .copy_from_slice(&fr.aux_danger[opp]);
            }
        }
    }

    let table_cond6_f32 = cond6_f32.clone();
    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20,
        ora_sp,
        ora_gl,
        aux_wait_targets,
        aux_own_targets,
        aux_danger_targets,
        ending_targets,
        target_policy_probs: soft_teacher_probs,
        old_probs: Vec::new(),
        old_log_probs: Vec::new(),
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        table_batch_size: b,
        table_obs_f32,
        table_cond6_f32,
        terminal_v5,
    }
}

/// Run one pre-packed macro-step (`Vec<V2SeqTrainMicroBatch>`) across `all_train_engines`,
/// dividing by the exact macro-step `V2GlobalDenoms` and executing one `v2_step_muon_adamw`.
fn execute_v2_macro_step(
    mbs: &[V2SeqTrainMicroBatch],
    mode: V2TrainMode,
    denoms: V2GlobalDenoms,
    reg_alpha_eff: f32,
    q_loss_coef: f32,
    aux_loss_coef: f32,
    opt_cfg: &V2MuonAdamwConfig,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
) -> V2TrainMetrics {
    if mbs.is_empty() {
        return V2TrainMetrics::default();
    }
    let num_gpus = all_train_engines.len().max(1);
    let use_multi_gpu = num_gpus > 1 && mbs.len() > 1;

    trainer.v2_zero_grad();
    if use_multi_gpu {
        for (r_idx, rep) in replicas.iter().enumerate() {
            if r_idx + 1 < mbs.len() {
                rep.v2_sync_weights_from(trainer);
                rep.v2_zero_grad();
            }
        }
    }

    let mb_metrics: Vec<V2TrainMetrics> = if !use_multi_gpu {
        mbs.iter()
            .map(|mb| {
                trainer.v2_accum_seq_microbatch(
                    mb,
                    mode,
                    denoms,
                    reg_alpha_eff,
                    q_loss_coef,
                    aux_loss_coef,
                )
            })
            .collect()
    } else {
        let per_gpu: Vec<Vec<V2TrainMetrics>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_gpus);
            for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    for (mb_i, mb) in mbs.iter().enumerate() {
                        let owner = if (mb_i / num_gpus).is_multiple_of(2) {
                            mb_i % num_gpus
                        } else {
                            num_gpus - 1 - (mb_i % num_gpus)
                        };
                        if owner == g_idx {
                            local.push(eng.v2_accum_seq_microbatch(
                                mb,
                                mode,
                                denoms,
                                reg_alpha_eff,
                                q_loss_coef,
                                aux_loss_coef,
                            ));
                        }
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        per_gpu.into_iter().flatten().collect()
    };

    if use_multi_gpu {
        for (r_idx, rep) in replicas.iter().enumerate() {
            if r_idx + 1 < mbs.len() {
                trainer.v2_add_grads_from(rep);
            }
        }
    }

    let gnorms = trainer.v2_step_muon_adamw(opt_cfg);

    let mut sum_m = V2TrainMetrics {
        grad_norm: gnorms.actor_grad_norm,
        critic_grad_norm: gnorms.critic_grad_norm,
        ..V2TrainMetrics::default()
    };
    for m in mb_metrics {
        sum_m.policy_loss += m.policy_loss;
        sum_m.q_oracle_loss += m.q_oracle_loss;
        sum_m.pub_value_loss += m.pub_value_loss;
        sum_m.table_value_loss += m.table_value_loss;
        sum_m.aux_loss += m.aux_loss;
        sum_m.policy_entropy += m.policy_entropy;
        sum_m.clip_fraction += m.clip_fraction;
        sum_m.top1_acc += m.top1_acc;
    }
    sum_m
}

/// Partition `n` items evenly into `m` non-empty macro-step ranges `(start, end)`.
fn even_macro_step_ranges(n: usize, requested_m: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let m = requested_m.max(1).min(n);
    let base = n / m;
    let rem = n % m;
    let mut out = Vec::with_capacity(m);
    let mut cur = 0usize;
    for k in 0..m {
        let len = base + usize::from(k < rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

/// Run Step 1 (`ActorOnly`, globally shuffled across all Hanchans into `cfg.actor_macro_steps` macro-steps).
/// Returns `(mean_actor_metrics, steps_run, step1_clip_frac, steps_2_to_m_clip_frac)`.
fn run_step1_actor_macro_steps(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    actor_targets: &[Vec<[Option<FlatActorSeatTargets>; 4]>],
    reg_alpha_eff: f32,
    actor_opt_cfg: &V2MuonAdamwConfig,
    stage_c_actor_steps_done: &mut usize,
    cfg: &V2VrpoConfig,
    num_players: u8,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    rng: &mut ChaCha8Rng,
) -> (V2TrainMetrics, usize, f32, f32) {
    let mut seq_refs: Vec<SeatKyokuRef> = Vec::with_capacity(hanchans.len() * 40);
    for (h_idx, hc) in hanchans.iter().enumerate() {
        let p_cnt = hc.rules.active_players();
        for (k_idx, tk) in hc.kyokus.iter().enumerate() {
            for s in 0..p_cnt {
                if tk.seat_frame_counts[s] > 0 && actor_targets[h_idx][k_idx][s].is_some() {
                    seq_refs.push(SeatKyokuRef {
                        h_idx,
                        k_idx,
                        seat: s as u8,
                        frame_count: tk.seat_frame_counts[s],
                    });
                }
            }
        }
    }
    if seq_refs.is_empty() {
        return (V2TrainMetrics::default(), 0, 0.0, 0.0);
    }

    let mb_size = cfg.microbatch_kyokus.max(1);
    let passes = cfg.ppo_epochs_per_rollout.max(1);
    let actor_m_steps = cfg.actor_macro_steps.max(1);
    let soft_start_total = 12usize.saturating_mul(actor_m_steps);
    let soft_start_denom = soft_start_total.saturating_sub(1).max(1) as f32;
    let mut agg = V2TrainMetrics::default();
    let mut steps_executed = 0usize;
    let mut first_step_clip = 0.0f32;
    let mut later_clip_sum = 0.0f64;
    let mut later_clip_cnt = 0usize;

    for pass_i in 0..passes {
        seq_refs.shuffle(rng);
        let ranges = even_macro_step_ranges(seq_refs.len(), actor_m_steps);

        for (ms_idx, (st, en)) in ranges.into_iter().enumerate() {
            let mut ms_seqs = seq_refs[st..en].to_vec();
            ms_seqs.sort_by_key(|r| r.frame_count);

            let mut w_act_sum = 0.0f64;
            let mut n_val_sum = 0.0f64;
            for sr in &ms_seqs {
                let tgt = actor_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                    .as_ref()
                    .unwrap();
                n_val_sum += tgt.is_forced.len() as f64;
                w_act_sum += tgt.is_forced.iter().filter(|&&f| !f).count() as f64;
            }
            let denoms = V2GlobalDenoms {
                w_active: (w_act_sum as f32).max(1e-6),
                n_valid_critic: (n_val_sum as f32).max(1.0),
                n_valid_pub_aux: (n_val_sum as f32).max(1.0),
                b_table_samples: 1.0,
            };

            let materialized: Vec<V2KyokuRecord> = ms_seqs
                .par_iter()
                .map(|sr| {
                    hanchans[sr.h_idx]
                        .materialize_single_seat_kyoku(sr.k_idx, sr.seat, false, false)
                })
                .collect();

            let paired: Vec<(&V2KyokuRecord, &FlatActorSeatTargets)> = materialized
                .iter()
                .zip(ms_seqs.iter())
                .map(|(rec, sr)| {
                    let tgt = actor_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                        .as_ref()
                        .unwrap();
                    (rec, tgt)
                })
                .collect();
            let mb_ranges =
                bounded_seq_microbatch_ranges(paired.len(), |i| paired[i].0.frames.len(), mb_size);
            let mb_slices: Vec<&[(&V2KyokuRecord, &FlatActorSeatTargets)]> =
                mb_ranges.into_iter().map(|(a, b)| &paired[a..b]).collect();
            let packed_mbs: Vec<V2SeqTrainMicroBatch> = mb_slices
                .par_iter()
                .map(|c| pack_v2_actor_only_microbatch(c, num_players))
                .collect();

            // Stage C 12-epoch (48-macro-step) linear Actor LR soft-start: 0.1 -> 1.0
            let soft_mult = (0.1 + 0.9 * (*stage_c_actor_steps_done as f32 / soft_start_denom))
                .min(1.0);
            let mut step_opt_cfg = actor_opt_cfg.clone();
            step_opt_cfg.muon_lr *= soft_mult;
            step_opt_cfg.adamw_actor_lr *= soft_mult;

            let m = execute_v2_macro_step(
                &packed_mbs,
                V2TrainMode::ActorOnly,
                denoms,
                reg_alpha_eff,
                cfg.q_loss_coef,
                cfg.aux_loss_coef,
                &step_opt_cfg,
                trainer,
                replicas,
                all_train_engines,
            );
            *stage_c_actor_steps_done = stage_c_actor_steps_done.saturating_add(1);
            if pass_i == 0 && ms_idx == 0 {
                first_step_clip = m.clip_fraction;
            } else {
                later_clip_sum += m.clip_fraction as f64;
                later_clip_cnt += 1;
            }

            agg.policy_loss += m.policy_loss;
            agg.policy_entropy += m.policy_entropy;
            agg.clip_fraction += m.clip_fraction;
            agg.top1_acc += m.top1_acc;
            agg.grad_norm += m.grad_norm;
            steps_executed += 1;
        }
    }

    let inv = 1.0f32 / (steps_executed.max(1) as f32);
    agg.policy_loss *= inv;
    agg.policy_entropy *= inv;
    agg.clip_fraction *= inv;
    agg.top1_acc *= inv;
    agg.grad_norm *= inv;
    let later_clip = if later_clip_cnt > 0 {
        (later_clip_sum / (later_clip_cnt as f64)) as f32
    } else {
        first_step_clip
    };

    (agg, steps_executed, first_step_clip, later_clip)
}

/// Run one Step 2 Critic pass (`CriticWithPubAux` on Pass 0, `CriticOnlyNoAux` on Pass 1),
/// globally shuffling sequences AND $P$-seat scoreboard samples into `cfg.critic_macro_steps` macro-steps!
fn run_step2_critic_macro_steps(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    critic_targets: &[Vec<[Option<FlatCriticSeatTargets>; 4]>],
    mode: V2TrainMode,
    critic_opt_cfg: &V2MuonAdamwConfig,
    cfg: &V2VrpoConfig,
    num_players: u8,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    rng: &mut ChaCha8Rng,
) -> (V2TrainMetrics, usize) {
    let include_aux = mode == V2TrainMode::CriticWithPubAux;
    let mut seq_refs: Vec<SeatKyokuRef> = Vec::with_capacity(hanchans.len() * 40);
    let mut tbl_samples: Vec<TableScoreboardSample> = Vec::with_capacity(hanchans.len() * 44);

    for (h_idx, hc) in hanchans.iter().enumerate() {
        let p_cnt = hc.rules.active_players();
        let cond6 = V2RewardCond::from_rules(&hc.rules).cond_in6(hc.rules.num_players);
        for (k_idx, tk) in hc.kyokus.iter().enumerate() {
            for s in 0..p_cnt {
                if !hc.is_learner[s] || !hc.is_v2_seat[s] {
                    continue;
                }
                tbl_samples.push(TableScoreboardSample {
                    table_obs: tk.start_table_obs_4seat[s],
                    cond6,
                    terminal_v5: hc.terminal_v5_all[s],
                });
                if tk.seat_frame_counts[s] > 0 && critic_targets[h_idx][k_idx][s].is_some() {
                    seq_refs.push(SeatKyokuRef {
                        h_idx,
                        k_idx,
                        seat: s as u8,
                        frame_count: tk.seat_frame_counts[s],
                    });
                }
            }
        }
    }

    if seq_refs.is_empty() {
        return (V2TrainMetrics::default(), 0);
    }

    seq_refs.shuffle(rng);
    tbl_samples.shuffle(rng);

    let steps_per_pass = if cfg.critic_passes > 1 {
        cfg.critic_macro_steps.div_ceil(cfg.critic_passes).max(1)
    } else {
        cfg.critic_macro_steps.max(1)
    };
    let seq_ranges = even_macro_step_ranges(seq_refs.len(), steps_per_pass);
    let tbl_ranges = even_macro_step_ranges(tbl_samples.len(), seq_ranges.len());
    let mb_size = cfg.microbatch_kyokus.max(1);

    let mut agg = V2TrainMetrics::default();
    let mut steps_executed = 0usize;

    for (ms_i, (s_st, s_en)) in seq_ranges.into_iter().enumerate() {
        let mut ms_seqs = seq_refs[s_st..s_en].to_vec();
        ms_seqs.sort_by_key(|r| r.frame_count);
        let ms_tbl: &[TableScoreboardSample] = tbl_ranges
            .get(ms_i)
            .map(|&(t_st, t_en)| &tbl_samples[t_st..t_en])
            .unwrap_or(&[]);

        let materialized: Vec<V2KyokuRecord> = ms_seqs
            .par_iter()
            .map(|sr| {
                hanchans[sr.h_idx].materialize_single_seat_kyoku(
                    sr.k_idx,
                    sr.seat,
                    true,
                    include_aux,
                )
            })
            .collect();

        let paired: Vec<(&V2KyokuRecord, &FlatCriticSeatTargets)> = materialized
            .iter()
            .zip(ms_seqs.iter())
            .map(|(rec, sr)| {
                let tgt = critic_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                    .as_ref()
                    .unwrap();
                (rec, tgt)
            })
            .collect();
        let mb_ranges =
            bounded_seq_microbatch_ranges(paired.len(), |i| paired[i].0.frames.len(), mb_size);
        let mb_slices: Vec<&[(&V2KyokuRecord, &FlatCriticSeatTargets)]> =
            mb_ranges.into_iter().map(|(a, b)| &paired[a..b]).collect();
        let n_mbs = mb_slices.len().max(1);
        let tbl_sub_ranges = even_macro_step_ranges(ms_tbl.len(), n_mbs);

        let packed_mbs: Vec<V2SeqTrainMicroBatch> = mb_slices
            .par_iter()
            .enumerate()
            .map(|(mb_i, c)| {
                let t_sub = tbl_sub_ranges
                    .get(mb_i)
                    .map(|&(a, b)| &ms_tbl[a..b])
                    .unwrap_or(&[]);
                pack_v2_critic_microbatch(c, t_sub, include_aux, num_players)
            })
            .collect();

        let mut denoms = compute_v2_microbatches_global_denoms(&packed_mbs);
        if !include_aux {
            denoms.n_valid_pub_aux = 0.0;
        }
        let m = execute_v2_macro_step(
            &packed_mbs,
            mode,
            denoms,
            0.003,
            cfg.q_loss_coef,
            cfg.aux_loss_coef,
            critic_opt_cfg,
            trainer,
            replicas,
            all_train_engines,
        );

        agg.q_oracle_loss += m.q_oracle_loss;
        agg.pub_value_loss += m.pub_value_loss;
        agg.table_value_loss += m.table_value_loss;
        agg.aux_loss += m.aux_loss;
        agg.critic_grad_norm += m.critic_grad_norm;
        steps_executed += 1;
    }

    let inv = 1.0f32 / (steps_executed.max(1) as f32);
    agg.q_oracle_loss *= inv;
    agg.pub_value_loss *= inv;
    agg.table_value_loss *= inv;
    agg.aux_loss *= inv;
    agg.critic_grad_norm *= inv;
    (agg, steps_executed)
}

/// Optional offline `.mjson` / `.mjson.gz` whole-kyoku V2 sequence BC extractor.
pub fn extract_v2_mjson_kyoku_sequences(
    paths: &[PathBuf],
    max_games: usize,
    rules: RulesetConfig,
) -> Result<Vec<V2KyokuRecord>> {
    let files = collect_mjson_candidates(paths)?;
    if files.is_empty() {
        bail!("no .mjson / .mjson.gz files found in {paths:?}");
    }
    let mut out_kyokus = Vec::new();
    let mut games_parsed = 0usize;

    for p in files {
        if max_games > 0 && games_parsed >= max_games {
            break;
        }
        let reader = open_mjai_reader(&p)?;
        let mut events = Vec::new();
        for line in reader.lines() {
            let line = line?;
            let tr = line.trim();
            if !tr.is_empty()
                && let Ok(ev) = serde_json::from_str::<MjaiEvent>(tr)
            {
                events.push(ev);
            }
        }
        if !events.iter().any(|e| matches!(e, MjaiEvent::EndGame)) {
            continue;
        }
        if let Some(mut game_kyokus) =
            replay_mjai_events_into_v2_kyokus(&events, rules, games_parsed as u64 + 1)
        {
            out_kyokus.append(&mut game_kyokus);
            games_parsed += 1;
        }
    }
    Ok(out_kyokus)
}

#[inline]
fn parse_known_mjai(s: &str) -> Option<(Tile34, bool)> {
    match Tile34::parse_mjai(s)? {
        MjaiTile::Known { tile, is_aka } => Some((tile, is_aka)),
        MjaiTile::Unknown => None,
    }
}

fn parse_bakaze_idx(s: &str) -> u8 {
    match s {
        "E" => 0,
        "S" => 1,
        "W" => 2,
        _ => 3,
    }
}

pub(crate) fn replay_mjai_events_into_v2_kyokus(
    events: &[MjaiEvent],
    rules: RulesetConfig,
    game_id: u64,
) -> Option<Vec<V2KyokuRecord>> {
    let is_sanma = rules.is_sanma();
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let cond = V2RewardCond::from_rules(&rules);
    let mut kyokus_by_seat: [Vec<V2KyokuRecord>; 4] = Default::default();
    let mut cur_ks: Option<KyokuState> = None;
    let mut cur_frames: [Vec<V2FrameRecord>; 4] = Default::default();
    let mut cur_start_tbl: [[f32; TABLE_OBS_DIM]; 4] = [[0.0; TABLE_OBS_DIM]; 4];
    let mut latest_scores = [rules.start_score; 4];
    if is_sanma {
        latest_scores[3] = 0;
    }
    let mut latest_kyotaku = 0u8;
    let mut kyoku_seq = 0u16;
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];

    let mut idx = 0usize;
    while idx < events.len() {
        match &events[idx] {
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                let rw_wind = parse_bakaze_idx(bakaze);
                let k_idx = kyoku.saturating_sub(1);
                let mut sc = scores.unwrap_or(latest_scores);
                if is_sanma {
                    sc[3] = 0;
                }
                latest_scores = sc;
                latest_kyotaku = *kyotaku;
                let (dora_t, dora_aka) = parse_known_mjai(dora_marker)?;
                let mut players: [PlayerState; 4] = Default::default();
                for s in 0..p_cnt {
                    let mut hc = HandCounts::new();
                    for tile_str in &tehais[s] {
                        let (t, is_aka) = parse_known_mjai(tile_str)?;
                        hc.add(t, is_aka);
                    }
                    players[s].hand = hc;
                }
                if let Some(mut prev_ks) = cur_ks.take() {
                    prev_ks.record_completed_into_history(&mut table_history);
                }
                let mut ks = KyokuState::new_from_stream(
                    rules, rw_wind, k_idx, *honba, *kyotaku, *oya, sc, dora_t, players,
                );
                ks.record_dora_indicator_aka(dora_t, dora_aka);
                ks.table_history = table_history;
                ks.live_remaining = if is_sanma { 55 } else { 70 };
                cur_start_tbl = std::array::from_fn(|s| {
                    if s < p_cnt {
                        encode_table_obs(&rules, rw_wind, k_idx, *honba, *kyotaku, sc, s as u8)
                    } else {
                        [0.0; TABLE_OBS_DIM]
                    }
                });
                cur_frames = Default::default();
                cur_ks = Some(ks);
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (t, is_aka) = parse_known_mjai(pai)?;
                    let a = (*actor as usize) & 3;
                    ks.players[a].hand.add(t, is_aka);
                    ks.players[a].last_drawn = Some((t, is_aka));
                    ks.live_remaining = ks.live_remaining.saturating_sub(1);
                    ks.phase = DecisionPhase::SelfTurn { actor: *actor };

                    let mask = ks.legal_v2_actions(*actor);
                    if let Some((v2_act, _)) =
                        match_next_self_turn_v2_action(ks, &events[idx + 1..], *actor, mask)
                        && mask.contains(v2_act)
                    {
                        let is_forced = mask.is_forced();
                        let obs = V2EntityObs::encode(
                            ks,
                            *actor,
                            cond,
                            V2_DEFAULT_EVAL_ALPHA,
                            false,
                        );
                        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, *actor));
                        let (aw, ao, ad) = extract_v2_aux_targets(ks, *actor);
                        let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
                        dist[v2_act.index()] = 1.0;
                        cur_frames[a].push(V2FrameRecord {
                            obs,
                            ora_obs: Some(Box::new(ora)),
                            legal_mask: mask,
                            executed_action: v2_act,
                            is_forced,
                            actor_overridden: false,
                            worker_old_log_prob: 0.0,
                            aux_wait: aw,
                            aux_own: ao,
                            aux_danger: ad,
                            teacher_policy_probs: (!is_forced).then_some(dist),
                        });
                    }
                }
            }
            MjaiEvent::Reach { actor } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    ks.players[(*actor as usize) & 3].reach_declared = true;
                    ks.phase = DecisionPhase::ReachDiscard { actor: *actor };
                }
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (t, is_aka) = parse_known_mjai(pai)?;
                    let is_r = matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                        || (ks.players[(*actor as usize) & 3].reach_declared
                            && !ks.players[(*actor as usize) & 3].is_riichi);
                    ks.kuikae_forbidden = 0;
                    ks.execute_discard_without_auto_resolve(
                        *actor,
                        t,
                        is_aka,
                        is_r,
                        Some(*tsumogiri),
                    );
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        cond,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Chi { actor, .. } | MjaiEvent::Pon { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.apply_live_mjai_event(&events[idx]).ok()?;
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    record_mjai_meld_discard_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        cond,
                        &mut cur_frames,
                    );
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.apply_live_mjai_event(&events[idx]).ok()?;
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    for seat in 0..p_u8 {
                        if seat != *actor {
                            let obs = V2EntityObs::encode(
                                ks,
                                seat,
                                cond,
                                V2_DEFAULT_EVAL_ALPHA,
                                true,
                            );
                            let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, seat));
                            let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
                            cur_frames[seat as usize].push(V2FrameRecord {
                                obs,
                                ora_obs: Some(Box::new(ora)),
                                legal_mask: V2LegalMask::NOOP_ONLY,
                                executed_action: V2Action::NOOP,
                                is_forced: true,
                                actor_overridden: false,
                                worker_old_log_prob: 0.0,
                                aux_wait: aw,
                                aux_own: ao,
                                aux_danger: ad,
                                teacher_policy_probs: None,
                            });
                        }
                    }
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (kt, _) = parse_known_mjai(&consumed[0])?;
                    let mut has_aka = false;
                    for c_str in consumed {
                        let (_, ca) = parse_known_mjai(c_str)?;
                        has_aka |= ca;
                    }
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((true, has_aka)));
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        cond,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    let (kt, k_aka) = parse_known_mjai(pai)?;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((false, k_aka)));
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        cond,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::Kita { actor, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    ks.resolve_pending_claims_as_all_pass();
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                    ks.execute_kita_without_auto_resolve(*actor);
                    record_mjai_claim_window_frames(
                        ks,
                        &events[idx + 1..],
                        *actor,
                        cond,
                        &mut cur_frames,
                    );
                    let next_real = events[idx + 1..]
                        .iter()
                        .find(|e| !matches!(e, MjaiEvent::None));
                    if !matches!(next_real, Some(MjaiEvent::Hora { .. })) {
                        ks.resolve_pending_claims_as_all_pass();
                    }
                }
            }
            MjaiEvent::ReachAccepted {
                actor,
                scores,
                deltas,
            } => {
                if let Some(ref mut ks) = cur_ks {
                    let a = (*actor as usize) & 3;
                    ks.pending_reach_actor = None;
                    ks.players[a].is_riichi = true;
                    ks.players[a].is_ippatsu = true;
                    ks.kyotaku = ks.kyotaku.saturating_add(1);
                    if let Some(sc) = scores {
                        ks.scores = *sc;
                    } else if let Some(d) = deltas {
                        for s in 0..p_cnt {
                            ks.scores[s] += d[s];
                        }
                    } else {
                        ks.scores[a] -= 1000;
                    }
                    if is_sanma {
                        ks.scores[3] = 0;
                    }
                    latest_scores = ks.scores;
                    latest_kyotaku = ks.kyotaku;
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                if let Some(ref mut ks) = cur_ks
                    && let Some((dt, is_aka)) = parse_known_mjai(dora_marker)
                {
                    ks.push_revealed_dora(dt, is_aka);
                    ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
                }
            }
            MjaiEvent::Hora { deltas, scores, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    let _ = ks.apply_live_mjai_event(&events[idx]);
                }
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..p_cnt {
                        latest_scores[s] += d[s];
                    }
                }
                if is_sanma {
                    latest_scores[3] = 0;
                }
                latest_kyotaku = 0;
            }
            MjaiEvent::Ryukyoku { deltas, scores, .. } => {
                if let Some(ref mut ks) = cur_ks {
                    let _ = ks.apply_live_mjai_event(&events[idx]);
                }
                if let Some(sc) = scores {
                    latest_scores = *sc;
                } else if let Some(d) = deltas {
                    for s in 0..p_cnt {
                        latest_scores[s] += d[s];
                    }
                }
                if is_sanma {
                    latest_scores[3] = 0;
                }
            }
            MjaiEvent::EndKyoku => {
                let mut ending_classes = [6u8; 4];
                if let Some(mut finished_ks) = cur_ks.take() {
                    if let Some(ref out) = finished_ks.outcome {
                        for s in 0..p_cnt {
                            ending_classes[s] = classify_v2_kyoku_ending(out, s as u8);
                        }
                    }
                    finished_ks.record_completed_into_history(&mut table_history);
                }
                for s in 0..p_cnt {
                    let frames = std::mem::take(&mut cur_frames[s]);
                    if !frames.is_empty() {
                        kyokus_by_seat[s].push(V2KyokuRecord {
                            game_id,
                            seat: s as u8,
                            kyoku_seq,
                            alpha: V2_DEFAULT_EVAL_ALPHA,
                            rank_weights: rules.rank_weights,
                            cond,
                            start_table_obs: cur_start_tbl[s],
                            post_kyoku_table_obs_4seat: None,
                            terminal_v5: [0.0; 5],
                            terminal_g20_rel: [[0.0; 5]; 4],
                            ending_class: ending_classes[s],
                            frames,
                        });
                    }
                }
                kyoku_seq = kyoku_seq.saturating_add(1);
            }
            _ => {}
        }
        idx += 1;
    }

    let term_v5 = compute_terminal_v5(&rules, latest_scores, latest_kyotaku);
    let mut flat = Vec::new();
    for s in 0..p_cnt {
        let rel_g20 = rotate_abs_g20_to_rel(&term_v5, s as u8, p_cnt);
        for mut ky in kyokus_by_seat[s].drain(..) {
            ky.terminal_v5 = rel_g20[0];
            ky.terminal_g20_rel = rel_g20;
            flat.push(ky);
        }
    }
    (!flat.is_empty()).then_some(flat)
}

fn match_next_self_turn_v2_action(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    actor: u8,
    mask: V2LegalMask,
) -> Option<(V2Action, usize)> {
    let mut non_none = tail
        .iter()
        .enumerate()
        .filter(|(_, e)| !matches!(e, MjaiEvent::None | MjaiEvent::Dora { .. }));
    let (first_off, first) = non_none.next()?;
    match first {
        MjaiEvent::Reach { actor: a } if *a == actor => {
            if let Some((
                dahai_off,
                MjaiEvent::Dahai {
                    actor: a2,
                    pai,
                    tsumogiri,
                },
            )) = non_none.next()
                && *a2 == actor
            {
                let (t, is_aka) = parse_known_mjai(pai)?;
                let primary = V2Action::from_tile_family(
                    t,
                    match (*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    },
                );
                if mask.contains(primary) {
                    return Some((primary, dahai_off));
                }
                let alt = V2Action::from_tile_family(
                    t,
                    match (!*tsumogiri, is_aka) {
                        (false, false) => V2TileFamily::RiichiTedashi,
                        (false, true) => V2TileFamily::RiichiTedashiRed,
                        (true, false) => V2TileFamily::RiichiTsumogiri,
                        (true, true) => V2TileFamily::RiichiTsumogiriRed,
                    },
                );
                return Some((if mask.contains(alt) { alt } else { primary }, dahai_off));
            }
            None
        }
        MjaiEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_mjai(pai)?;
            let primary = V2Action::from_tile_family(
                t,
                match (*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::Tedashi,
                    (false, true) => V2TileFamily::TedashiRed,
                    (true, false) => V2TileFamily::Tsumogiri,
                    (true, true) => V2TileFamily::TsumogiriRed,
                },
            );
            if mask.contains(primary) {
                return Some((primary, first_off));
            }
            let alt = V2Action::from_tile_family(
                t,
                match (!*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::Tedashi,
                    (false, true) => V2TileFamily::TedashiRed,
                    (true, false) => V2TileFamily::Tsumogiri,
                    (true, true) => V2TileFamily::TsumogiriRed,
                },
            );
            Some((if mask.contains(alt) { alt } else { primary }, first_off))
        }
        MjaiEvent::Ankan {
            actor: a, consumed, ..
        } if *a == actor => {
            let (t, _) = parse_known_mjai(&consumed[0])?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), first_off))
        }
        MjaiEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_mjai(pai)?;
            Some((V2Action::from_tile_family(t, V2TileFamily::Kan), first_off))
        }
        MjaiEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = if let Some(p_str) = pai.as_deref() {
                parse_known_mjai(p_str)?.0
            } else {
                ks.players[(actor as usize) & 3].last_drawn?.0
            };
            Some((
                V2Action::from_tile_family(t, V2TileFamily::Tsumo),
                first_off,
            ))
        }
        MjaiEvent::Kita { actor: a, .. } if *a == actor => Some((V2Action::KITA, first_off)),
        MjaiEvent::Ryukyoku { reason, .. }
            if reason.as_deref() == Some("kyushukyuhai") || mask.contains(V2Action::KYUUSHU) =>
        {
            Some((V2Action::KYUUSHU, first_off))
        }
        _ => None,
    }
}

fn record_mjai_claim_window_frames(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    discarder: u8,
    cond: V2RewardCond,
    cur_frames: &mut [Vec<V2FrameRecord>; 4],
) {
    let DecisionPhase::Claim { tile: ct, .. } = ks.phase else {
        return;
    };
    let mut cur = 0usize;
    while cur < tail.len()
        && matches!(
            tail[cur],
            MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. } | MjaiEvent::None
        )
    {
        cur += 1;
    }

    let p_u8 = ks.rules.active_players() as u8;
    let mut choices = [V2Action::PASS; 4];
    let mut post_discard_abort = false;
    if let Some(first_ev) = tail.get(cur) {
        match first_ev {
            MjaiEvent::Hora { target, .. } if *target == discarder => {
                // Collect ALL consecutive Ron `Hora` events in this claim window (Double / Triple Ron)!
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        MjaiEvent::Hora { actor, target, .. } if *target == discarder => {
                            choices[(*actor as usize) & 3] =
                                V2Action::from_tile_family(ct, V2TileFamily::Ron);
                            scan += 1;
                        }
                        MjaiEvent::ReachAccepted { .. }
                        | MjaiEvent::Dora { .. }
                        | MjaiEvent::None => {
                            scan += 1;
                        }
                        _ => break,
                    }
                }
            }
            MjaiEvent::Ryukyoku { reason, .. } => {
                let ron_act = V2Action::from_tile_family(ct, V2TileFamily::Ron);
                let ron_capable: Vec<u8> = (0..p_u8)
                    .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_act))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        choices[s as usize] = ron_act;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            MjaiEvent::Pon {
                actor, consumed, ..
            } => {
                let own_red = consumed
                    .iter()
                    .any(|s| parse_known_mjai(s).is_some_and(|(_, aka)| aka));
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(
                    ct,
                    if own_red {
                        V2TileFamily::PonRed
                    } else {
                        V2TileFamily::Pon
                    },
                );
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                choices[(*actor as usize) & 3] =
                    V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            }
            MjaiEvent::Chi {
                actor, consumed, ..
            } => {
                let (p1, a1) = parse_known_mjai(&consumed[0]).unwrap_or((ct, false));
                let (p2, a2) = parse_known_mjai(&consumed[1]).unwrap_or((ct, false));
                let own_red = a1 || a2;
                let min_p = p1.0.min(p2.0);
                let max_p = p1.0.max(p2.0);
                let fam = if ct.0 < min_p {
                    if own_red {
                        V2TileFamily::ChiLowRed
                    } else {
                        V2TileFamily::ChiLow
                    }
                } else if ct.0 > max_p {
                    if own_red {
                        V2TileFamily::ChiHighRed
                    } else {
                        V2TileFamily::ChiHigh
                    }
                } else if own_red {
                    V2TileFamily::ChiMidRed
                } else {
                    V2TileFamily::ChiMid
                };
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(ct, fam);
            }
            _ => {}
        }
    }

    let mut seat_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_all = [V2Action::NOOP; 4];
    let mut chosen_prios = [0u8; 4];
    for seat in 0..p_u8 {
        if seat == discarder {
            continue;
        }
        let mask = ks.legal_v2_actions(seat);
        seat_masks[seat as usize] = Some(mask);
        let chosen = if mask.is_forced() {
            mask.first_action().unwrap_or(V2Action::NOOP)
        } else {
            let picked = choices[seat as usize];
            if mask.contains(picked) {
                picked
            } else {
                V2Action::PASS
            }
        };
        chosen_all[seat as usize] = chosen;
        chosen_prios[seat as usize] = janri_core::v2_action_claim_priority(chosen);
    }
    let overridden = janri_core::compute_v2_claim_overridden_seats(
        ks,
        &seat_masks,
        &chosen_prios,
        post_discard_abort,
    );

    for seat in 0..p_u8 {
        if seat == discarder {
            continue;
        }
        let mask = seat_masks[seat as usize].expect("claim seat mask");
        let is_forced = mask.is_forced();
        let actor_overridden = !is_forced && overridden[seat as usize];
        let chosen = chosen_all[seat as usize];

        let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, seat));
        let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
        let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
        dist[chosen.index()] = 1.0;
        cur_frames[seat as usize].push(V2FrameRecord {
            obs,
            ora_obs: Some(Box::new(ora)),
            legal_mask: mask,
            executed_action: chosen,
            is_forced,
            actor_overridden,
            worker_old_log_prob: 0.0,
            aux_wait: aw,
            aux_own: ao,
            aux_danger: ad,
            teacher_policy_probs: (!is_forced && !actor_overridden).then_some(dist),
        });
    }
}

fn record_mjai_meld_discard_frames(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    caller: u8,
    cond: V2RewardCond,
    cur_frames: &mut [Vec<V2FrameRecord>; 4],
) {
    let p_u8 = ks.rules.active_players() as u8;
    for seat in 0..p_u8 {
        if seat != caller {
            let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
            let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, seat));
            let (aw, ao, ad) = extract_v2_aux_targets(ks, seat);
            cur_frames[seat as usize].push(V2FrameRecord {
                obs,
                ora_obs: Some(Box::new(ora)),
                legal_mask: V2LegalMask::NOOP_ONLY,
                executed_action: V2Action::NOOP,
                is_forced: true,
                actor_overridden: false,
                worker_old_log_prob: 0.0,
                aux_wait: aw,
                aux_own: ao,
                aux_danger: ad,
                teacher_policy_probs: None,
            });
        } else {
            let mask = ks.legal_v2_actions(caller);
            if let Some((v2_act, _)) = match_next_self_turn_v2_action(ks, tail, caller, mask)
                && mask.contains(v2_act)
            {
                let is_forced = mask.is_forced();
                let obs = V2EntityObs::encode(ks, caller, cond, V2_DEFAULT_EVAL_ALPHA, false);
                let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, caller));
                let (aw, ao, ad) = extract_v2_aux_targets(ks, caller);
                let mut dist = Box::new([0.0f32; NUM_V2_ACTIONS]);
                dist[v2_act.index()] = 1.0;
                cur_frames[caller as usize].push(V2FrameRecord {
                    obs,
                    ora_obs: Some(Box::new(ora)),
                    legal_mask: mask,
                    executed_action: v2_act,
                    is_forced,
                    actor_overridden: false,
                    worker_old_log_prob: 0.0,
                    aux_wait: aw,
                    aux_own: ao,
                    aux_danger: ad,
                    teacher_policy_probs: (!is_forced).then_some(dist),
                });
            }
        }
    }
}

/// Run the paper-aligned `Janri v2` Stage 2 Whole-Table Pure Self-Play `VRPO` training pipeline.
pub fn run_v2_vrpo(cfg: &V2VrpoConfig) -> Result<V2VrpoReport> {
    if cfg.epochs == 0 {
        bail!("epochs must be >= 1");
    }
    if cfg.games_per_epoch == 0 {
        bail!("games_per_epoch must be >= 1");
    }

    let resume_root = cfg.resume_dir.as_deref().or(cfg.save_dir.as_deref());
    let loaded_resume = if cfg.resume {
        match resume_root {
            Some(dir) => try_load_rl_checkpoint(dir)?,
            None => bail!("--resume requires --save-dir or --resume-dir"),
        }
    } else {
        None
    };

    let is_sanma = cfg.model_config.is_sanma()
        || cfg.ruleset_mix.is_sanma
        || loaded_resume
            .as_ref()
            .is_some_and(|c| c.master_weights.config.is_sanma());
    let num_players: u8 = if is_sanma { 3 } else { 4 };
    let mut effective_ruleset_mix = cfg.ruleset_mix;
    effective_ruleset_mix.is_sanma = is_sanma;

    let init_weights = if let Some(ref ckpt) = loaded_resume {
        if ckpt.master_weights.config.generation != ModelGeneration::V2 {
            bail!("resume checkpoint is not ModelGeneration::V2");
        }
        if ckpt.master_weights.config.is_sanma() != is_sanma {
            bail!(
                "resume checkpoint num_players ({}) mismatches requested train-v2-vrpo mode (is_sanma={is_sanma})",
                ckpt.master_weights.config.num_players
            );
        }
        ckpt.master_weights.clone()
    } else if let Some(ref init_p) = cfg.init_weights_path {
        let mut w = JanriWeights::load_safetensors(init_p)?;
        if w.config.generation != ModelGeneration::V2 {
            bail!(
                "--init-weights '{}' has generation {:?}; pass V1 weights via --distill-teacher instead",
                init_p.display(),
                w.config.generation
            );
        }
        w.ensure_oracle_critic(cfg.seed)?;
        if is_sanma {
            w.adapt_4p_to_3p_sanma()?;
        } else if w.config.is_sanma() {
            bail!(
                "--init-weights '{}' is a 3-player Sanma checkpoint; pass --sanma to train 3P Sanma",
                init_p.display()
            );
        }
        w
    } else {
        let mut mc = cfg.model_config.clone();
        mc.generation = ModelGeneration::V2;
        mc.is_ftt_v2 = true;
        mc.has_oracle_critic = true;
        mc.num_players = num_players;
        JanriWeights::init(mc, cfg.seed)
    };

    let gpu_ids: Vec<usize> = if !cfg.use_cuda {
        vec![0]
    } else if cfg.cuda_devices.is_empty() {
        vec![cfg.cuda_device]
    } else {
        let mut v = Vec::new();
        for &d in &cfg.cuda_devices {
            if !v.contains(&d) {
                v.push(d);
            }
        }
        if v.is_empty() {
            vec![cfg.cuda_device]
        } else {
            v
        }
    };
    let primary_gpu = gpu_ids[0];

    let trainer = TrainEngine::new_on_device(
        &init_weights,
        OptimGroupConfig::online_rl(),
        cfg.use_cuda,
        primary_gpu,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;
    if let Some(ref ckpt) = loaded_resume {
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
    }
    let mut replicas: Vec<TrainEngine> = Vec::new();
    for &dev_id in &gpu_ids[1..] {
        let rep = TrainEngine::new_on_device(
            &init_weights,
            OptimGroupConfig::online_rl(),
            cfg.use_cuda,
            dev_id,
            cfg.use_bf16,
            cfg.allow_pure_cpu_smoke,
        )?;
        rep.v2_sync_weights_from(&trainer);
        replicas.push(rep);
    }
    let mut all_train_engines: Vec<&TrainEngine> = Vec::with_capacity(1 + replicas.len());
    all_train_engines.push(&trainer);
    for rep in &replicas {
        all_train_engines.push(rep);
    }

    // `rollout_eng` loads strictly `Q_oracle`-stripped weights (`Section 4.1.3`: saves ~22M Critic params on rollout/workers while keeping `TableValueHead`)!
    let rollout_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_weights.strip_oracle_critic(),
        cfg.use_cuda,
        primary_gpu,
        cfg.use_bf16,
    )?);

    let teacher_eng: Option<Arc<InferenceEngine>> = if let Some(ref tp) = cfg.distill_teacher_path {
        if is_sanma {
            bail!(
                "--distill-teacher (4-player V1) cannot be used in 3-player Sanma; use --init-weights <4p_v2.safetensors> cross-mode transfer instead"
            );
        }
        let tw = JanriWeights::load_safetensors(tp)
            .with_context(|| format!("failed loading --distill-teacher {}", tp.display()))?;
        if tw.config.generation != ModelGeneration::V1 {
            bail!(
                "--distill-teacher '{}' must be a ModelGeneration::V1 checkpoint",
                tp.display()
            );
        }
        Some(Arc::new(InferenceEngine::from_weights_on_device(
            tw,
            cfg.use_cuda,
            primary_gpu,
            cfg.use_bf16,
        )?))
    } else {
        None
    };

    let eval_anchor_weights = if let Some(ref ep) = cfg.eval_anchor_path {
        let mut aw = JanriWeights::load_safetensors(ep)?.strip_oracle_critic();
        if is_sanma && !aw.config.is_sanma() {
            if aw.config.generation == ModelGeneration::V2 {
                aw.adapt_4p_to_3p_sanma()?;
            } else {
                bail!("3-player Sanma --eval-anchor must be ModelGeneration::V2");
            }
        } else if !is_sanma && aw.config.is_sanma() {
            bail!(
                "--eval-anchor '{}' is a 3-player Sanma checkpoint (num_players=3); pass --sanma or a 4-player anchor",
                ep.display()
            );
        }
        aw
    } else if let Some(ref te) = teacher_eng {
        te.export_weights()
    } else if let Some(ref ckpt) = loaded_resume {
        fallback_t0_weights_from_checkpoint(ckpt).strip_oracle_critic()
    } else {
        init_weights.strip_oracle_critic()
    };
    let eval_on_gpu = cfg.use_cuda && cfg.eval_interval > 0;
    let eval_anchor_eng = Arc::new(InferenceEngine::from_weights_on_device(
        eval_anchor_weights,
        eval_on_gpu,
        primary_gpu,
        cfg.use_bf16 && eval_on_gpu,
    )?);
    let eval_anchor_client = BatchClient::direct(Arc::clone(&eval_anchor_eng));

    // Distributed WebSocket Coordinator with STRICT zero-lag (`allow_rollover_overshoot = false`, `Section 4.1.3`)!
    let coordinator = match &cfg.worker_listen {
        Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: addr.clone(),
            auth_token: cfg.worker_token.clone(),
            wire_bf16: cfg.use_bf16,
            allow_rollover_overshoot: false,
            worker_sync_every: cfg.worker_sync_every.max(1),
            ..WorkerCoordinatorConfig::default()
        })?),
        None => None,
    };

    let use_league = cfg.seat_assignment.self_play_seat_prob < 0.999_999;
    let mut league = OpponentLeague::new(cfg.max_league_snapshots.max(2), cfg.seat_assignment);
    if let Some(ref ckpt) = loaded_resume {
        restore_league_from_checkpoint_on_device(
            &mut league,
            ckpt,
            cfg.use_cuda,
            primary_gpu,
            cfg.use_bf16,
        )?;
        if use_league {
            for entry in league.entries() {
                let entry_gen = entry.client.engine().config().generation;
                if entry_gen != ModelGeneration::V2 {
                    bail!(
                        "Stage 2 whole-table VRPO OpponentLeague requires ModelGeneration::V2 snapshots (found '{}' with {:?})",
                        entry.id,
                        entry_gen
                    );
                }
            }
        }
    } else if use_league {
        if let Some(ref ex_p) = cfg.examiner_weights_path {
            let mut ex_w = JanriWeights::load_safetensors(ex_p)?.strip_oracle_critic();
            if ex_w.config.generation != ModelGeneration::V2 {
                bail!(
                    "Stage 2 whole-table VRPO --examiner-weights must be ModelGeneration::V2 (found {:?} at {})",
                    ex_w.config.generation,
                    ex_p.display()
                );
            }
            if is_sanma && !ex_w.config.is_sanma() {
                ex_w.adapt_4p_to_3p_sanma()?;
            } else if !is_sanma && ex_w.config.is_sanma() {
                bail!(
                    "--examiner-weights '{}' is a 3-player Sanma checkpoint (num_players=3); pass --sanma or a 4-player examiner",
                    ex_p.display()
                );
            }
            let ex_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ex_w,
                cfg.use_cuda,
                primary_gpu,
                cfg.use_bf16,
            )?);
            league.add_examiner_snapshot("baseline_examiner", ex_eng);
        } else if let Some(ref te) = teacher_eng {
            if te.config().generation != ModelGeneration::V2 {
                bail!(
                    "Stage 2 whole-table VRPO league cannot seat {:?} teacher as table examiner; provide a V2 --examiner-weights or keep pure self-play (--pfsp-ratio 0.0)",
                    te.config().generation
                );
            }
            league.add_examiner_snapshot("v2_teacher_examiner", Arc::clone(te));
        }
    }

    let offline_bc_kyokus = if !cfg.mjson_bc_paths.is_empty() && cfg.distill_epochs > 0 {
        extract_v2_mjson_kyoku_sequences(
            &cfg.mjson_bc_paths,
            cfg.games_per_epoch * cfg.distill_epochs.max(1),
            if is_sanma {
                RulesetConfig::tenhou_sanma_hanchan()
            } else {
                RulesetConfig::tenhou_hanchan()
            },
        )?
    } else {
        Vec::new()
    };

    let start_epoch_done = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.completed_epochs);
    let mut total_games = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.total_games);
    let mut total_optim_steps = loaded_resume
        .as_ref()
        .map_or(0usize, |c| c.meta.total_rl_steps);
    let mut total_kyokus = 0usize;
    let elapsed_offset = loaded_resume
        .as_ref()
        .map_or(0.0f64, |c| c.meta.elapsed_sec_offset);
    let mut warmup_unfreeze_logged = loaded_resume
        .as_ref()
        .is_some_and(|c| c.meta.warmup_unfreeze_logged);
    let mut entered_tail_logged = loaded_resume
        .as_ref()
        .is_some_and(|c| c.meta.entered_tail_logged);
    let mut tail_checkpoints_saved = loaded_resume
        .as_ref()
        .map_or_else(Vec::new, |c| c.meta.tail_checkpoints_saved.clone());
    if loaded_resume.is_some() {
        if resume_root != cfg.save_dir.as_deref() {
            tail_checkpoints_saved.retain(|p| {
                cfg.save_dir
                    .as_deref()
                    .is_some_and(|dir| p.parent() == Some(dir))
            });
        }
        let min_tail_epoch =
            cfg.distill_epochs + cfg.warmup_critic_epochs + cfg.t_stable.max(1) + 1;
        if start_epoch_done < min_tail_epoch {
            entered_tail_logged = false;
        }
        crate::checkpoint::prune_tail_checkpoints_outside_window(
            cfg.save_dir.as_deref(),
            min_tail_epoch,
            start_epoch_done,
            &mut tail_checkpoints_saved,
        );
    }

    if let Some(ref sdir) = cfg.save_dir {
        std::fs::create_dir_all(sdir)?;
    }
    let telem_dir = resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path);
    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("janri_v2_vrpo")
        .to_string();
    let mut telemetry = TelemetryLogger::open_or_resume(
        &telem_dir,
        run_name,
        "v2-ftt-whole-table-vrpo",
        cfg.epochs,
        loaded_resume.as_ref().map(|c| c.meta.completed_epochs),
    )?;

    let mut initial_metrics: Option<V2TrainMetrics> = loaded_resume
        .as_ref()
        .map(|c| from_legacy_rl_metrics(c.meta.initial_metrics));
    let mut final_metrics = loaded_resume
        .as_ref()
        .map_or_else(V2TrainMetrics::default, |c| {
            from_legacy_rl_metrics(c.meta.final_metrics)
        });

    let mut distill_epochs_run = 0usize;
    let mut critic_warmup_epochs_run = 0usize;
    let mut vrpo_rl_epochs_run = 0usize;
    let mut latest_low_alpha_ent = 0.0f32;
    let mut latest_high_alpha_ent = 0.0f32;
    let mut last_adv_std_raw = 0.0f32;
    let mut last_adv_std_norm = 0.0f32;
    let mut last_macro_step1_clip_frac = 0.0f32;
    let mut last_macro_steps_2_to_m_clip_frac = 0.0f32;
    let mut last_pre_step1_q_oracle_hash: Option<String> = None;
    let mut last_post_step1_q_oracle_hash: Option<String> = None;
    let alpha_split = (cfg.alpha_min.max(1e-5) * cfg.alpha_max.max(cfg.alpha_min.max(1e-5))).sqrt();

    let wall_start = Instant::now();
    let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed ^ ((start_epoch_done as u64) * 0x9E37_79B9));

    let mut stage_c_actor_steps_done = start_epoch_done
        .saturating_sub(cfg.distill_epochs + cfg.warmup_critic_epochs)
        .saturating_mul(cfg.actor_macro_steps.max(1).saturating_mul(cfg.ppo_epochs_per_rollout.max(1)));
    let mut critic_replay_buf: VecDeque<Arc<V2CompactHanchanReplay>> = if loaded_resume.is_some()
        && let Some(rdir) = resume_root
    {
        try_load_v2_critic_replay(rdir, cfg.critic_replay_games)?
    } else {
        VecDeque::with_capacity(cfg.critic_replay_games.min(32_768))
    };

    for epoch in (start_epoch_done + 1)..=cfg.epochs {
        let ep_t0 = Instant::now();
        let is_distill =
            epoch <= cfg.distill_epochs && (teacher_eng.is_some() || !offline_bc_kyokus.is_empty());
        let is_critic_warmup =
            !is_distill && epoch <= cfg.distill_epochs + cfg.warmup_critic_epochs;
        let stage_gen_id: u64 = if is_distill {
            1
        } else if is_critic_warmup {
            2
        } else {
            3
        };

        if is_distill {
            distill_epochs_run += 1;
        } else if is_critic_warmup {
            critic_warmup_epochs_run += 1;
        } else {
            vrpo_rl_epochs_run += 1;
        }

        if use_league
            && let Some(retire_ep) = cfg.examiner_retire_epochs
            && retire_ep > 0
            && epoch > cfg.distill_epochs + retire_ep
            && league.has_retirable_examiner()
            && league.non_pinned_count() >= 2
        {
            let _ = league.retire_examiners();
        }

        if !is_distill && !is_critic_warmup && !warmup_unfreeze_logged {
            warmup_unfreeze_logged = true;
            let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
            let _ = telemetry.log(
                TelemetryRecord::Event {
                    step: total_optim_steps,
                    epoch: Some(epoch),
                    elapsed_sec: elapsed_now,
                    event_type: "warmup_unfreeze".to_string(),
                    label: "Entered Paper-Aligned Whole-Table VRPO + Muon Self-Play".to_string(),
                    value: None,
                },
                1,
            );
        }

        let sp_t0 = Instant::now();
        let v2_sp_cfg = V2SelfPlayConfig {
            num_games: cfg.games_per_epoch,
            alpha_min: cfg.alpha_min,
            alpha_max: cfg.alpha_max,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: effective_ruleset_mix,
            base_seed: cfg
                .seed
                .wrapping_add((epoch as u64).wrapping_mul(1_000_003)),
            raw_score_bonus_per_10k: if is_distill {
                0.0
            } else {
                cfg.raw_score_bonus_per_10k
            },
            max_concurrent_tables: cfg.max_concurrent_tables.max(1),
        };

        let mb_size = cfg.microbatch_kyokus.max(1);
        let stage_c_idx = epoch
            .saturating_sub(cfg.distill_epochs + cfg.warmup_critic_epochs)
            .max(1);
        let t_stable_n = cfg.t_stable.max(1);
        let f_anneal = if is_distill || is_critic_warmup {
            1.0f32
        } else {
            ((t_stable_n as f32) / (stage_c_idx as f32)).min(1.0)
        };
        let cur_actor_lr = cfg.actor_lr * f_anneal;
        let cur_critic_lr = cfg.critic_lr * f_anneal.sqrt();
        // Spec §6.3: fixed `alpha_obs ≡ 0.003`; anneal `reg_alpha` only after `stage_c_idx > T_stable`.
        let cur_reg_alpha = if is_distill || is_critic_warmup || stage_c_idx <= t_stable_n {
            0.003f32
        } else {
            (0.003f32 * ((t_stable_n as f32) / (stage_c_idx as f32)).sqrt()).max(0.0012f32)
        };

        let sp_secs: f64;
        let grad_t0: Instant;

        let cur_metrics: V2TrainMetrics = if is_distill {
            // Optional Stage A sequence distillation / `.mjson` BC (`JointSl`)
            let suit_perms = suit_permutations_for_players(num_players);
            let mut distill_kyokus: Vec<V2KyokuRecord> = if let Some(ref te) = teacher_eng {
                let (eps, stats) = generate_v1_teacher_distill_episodes(te, &v2_sp_cfg)?;
                total_games += stats.games_completed;
                let mut ks = Vec::new();
                for ep in eps {
                    for ky in ep.kyokus {
                        let rec = if cfg.distill_suit_augment {
                            let perm = suit_perms[rng.random_range(0..suit_perms.len())];
                            ky.permute_s3(&perm)
                        } else {
                            ky
                        };
                        ks.push(rec);
                    }
                }
                ks
            } else {
                let take_n = (cfg.games_per_epoch * 16)
                    .min(offline_bc_kyokus.len())
                    .max(1);
                let mut ks = Vec::with_capacity(take_n);
                for _ in 0..take_n {
                    let src = &offline_bc_kyokus[rng.random_range(0..offline_bc_kyokus.len())];
                    let perm = if cfg.distill_suit_augment {
                        suit_perms[rng.random_range(0..suit_perms.len())]
                    } else {
                        [0, 1, 2]
                    };
                    ks.push(src.permute_s3(&perm));
                }
                total_games += cfg.games_per_epoch;
                ks
            };
            sp_secs = sp_t0.elapsed().as_secs_f64();
            grad_t0 = Instant::now();
            total_kyokus += distill_kyokus.len();

            distill_kyokus.shuffle(&mut rng);
            let ranges = even_macro_step_ranges(distill_kyokus.len(), cfg.macro_steps);
            let distill_opt = V2MuonAdamwConfig {
                muon_lr: cfg.distill_lr,
                muon_critic_lr: cfg.distill_lr,
                muon_momentum: cfg.muon_momentum,
                adamw_actor_lr: cfg.distill_lr,
                adamw_critic_lr: cfg.distill_lr,
                actor_weight_decay: cfg.muon_wd,
                critic_weight_decay: cfg.muon_wd,
                max_grad_norm: cfg.max_grad_norm,
            };
            let mut d_agg = V2TrainMetrics::default();
            let mut d_steps = 0usize;
            for (st, en) in ranges {
                let mut sub: Vec<&V2KyokuRecord> = distill_kyokus[st..en].iter().collect();
                sub.sort_by_key(|k| k.frames.len());
                let mb_ranges =
                    bounded_seq_microbatch_ranges(sub.len(), |i| sub[i].frames.len(), mb_size);
                let mbs: Vec<V2SeqTrainMicroBatch> = mb_ranges
                    .par_iter()
                    .map(|&(ms, me)| pack_v2_distill_joint_microbatch(&sub[ms..me], num_players))
                    .collect();
                let denoms = compute_v2_microbatches_global_denoms(&mbs);
                let m = execute_v2_macro_step(
                    &mbs,
                    V2TrainMode::JointSl,
                    denoms,
                    0.003,
                    cfg.q_loss_coef,
                    cfg.aux_loss_coef,
                    &distill_opt,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                );
                d_agg.policy_loss += m.policy_loss;
                d_agg.q_oracle_loss += m.q_oracle_loss;
                d_agg.pub_value_loss += m.pub_value_loss;
                d_agg.table_value_loss += m.table_value_loss;
                d_agg.aux_loss += m.aux_loss;
                d_agg.policy_entropy += m.policy_entropy;
                d_agg.top1_acc += m.top1_acc;
                d_agg.grad_norm += m.grad_norm;
                d_agg.critic_grad_norm += m.critic_grad_norm;
                d_steps += 1;
            }
            total_optim_steps += d_steps;
            let inv = 1.0f32 / (d_steps.max(1) as f32);
            d_agg.policy_loss *= inv;
            d_agg.q_oracle_loss *= inv;
            d_agg.pub_value_loss *= inv;
            d_agg.table_value_loss *= inv;
            d_agg.aux_loss *= inv;
            d_agg.policy_entropy *= inv;
            d_agg.top1_acc *= inv;
            d_agg.grad_norm *= inv;
            d_agg.critic_grad_norm *= inv;
            trainer.v2_update_ema(cfg.ema_decay, true);
            d_agg
        } else {
            // =========================================================================
            // Step 0: Pure 4v0 in Stage B; 80/20 V2 League Mix in Stage C (auto-seeded!)
            // =========================================================================
            let active_league_opt = if use_league && !is_critic_warmup {
                if league.entries().is_empty() {
                    let seed_w = trainer.export_ema_weights().strip_oracle_critic();
                    let seed_eng = Arc::new(InferenceEngine::from_weights_on_device(
                        seed_w,
                        cfg.use_cuda,
                        primary_gpu,
                        cfg.use_bf16,
                    )?);
                    league.add_snapshot("v2_stage_b_seed".to_string(), seed_eng);
                }
                league.refresh_epoch_cohort(&mut rng);
                Some(&mut league)
            } else {
                None
            };
            let (epoch_hanchans, stats) = run_v2_self_play_compact_hanchans_distributed(
                &rollout_eng,
                active_league_opt,
                &v2_sp_cfg,
                epoch as u64,
                stage_gen_id,
                coordinator.as_ref(),
            )?;
            if let Some(ref coord) = coordinator {
                coord.clear_v2_rollout_pool_and_set_idle();
            }
            rollout_eng.v2_pool_clear();

            sp_secs = sp_t0.elapsed().as_secs_f64();
            grad_t0 = Instant::now();
            if epoch_hanchans.is_empty() {
                continue;
            }
            total_games += stats.games_completed;
            total_kyokus += stats.kyokus_completed;

            let pre_step1_hash = cfg
                .verify_epoch_state_locks
                .then(|| hash_v2_non_actor_tensors(&trainer.export_weights()));

            // =========================================================================
            // Step 1: Update Actor FIRST (skipped in Stage B `is_critic_warmup`)
            // =========================================================================
            let mut actor_m = V2TrainMetrics::default();
            if !is_critic_warmup {
                let EvaluatedPassTargets::Actor {
                    per_hanchan: actor_targets,
                    sigma_epoch,
                    raw_adv_std,
                    norm_adv_std,
                    low_alpha_ent,
                    high_alpha_ent,
                } = evaluate_hanchans_vrpo_streaming(
                    &epoch_hanchans,
                    &rollout_eng,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    num_players,
                    mb_size,
                    cfg.lambda_kyoku,
                    cfg.gamma,
                    cfg.gae_lambda,
                    cfg.sim_claim_rho_max,
                    /*for_critic_pass=*/ false,
                    /*force_off_policy=*/ cfg.worker_sync_every > 1,
                    alpha_split,
                )
                else {
                    unreachable!();
                };
                rollout_eng.v2_pool_clear();

                last_adv_std_raw = raw_adv_std;
                last_adv_std_norm = norm_adv_std;
                if let Some(le) = low_alpha_ent {
                    latest_low_alpha_ent = le;
                }
                if let Some(he) = high_alpha_ent {
                    latest_high_alpha_ent = he;
                }

                let actor_opt_cfg = V2MuonAdamwConfig {
                    muon_lr: cur_actor_lr,
                    adamw_actor_lr: cur_actor_lr,
                    muon_momentum: cfg.muon_momentum,
                    actor_weight_decay: cfg.muon_wd,
                    max_grad_norm: cfg.max_grad_norm,
                    ..V2MuonAdamwConfig::vrpo_actor_only(cur_actor_lr)
                };
                let reg_alpha_eff = cur_reg_alpha / sigma_epoch.max(1e-4);
                let (am, a_steps, clip1, clip_rest) = run_step1_actor_macro_steps(
                    &epoch_hanchans,
                    &actor_targets,
                    reg_alpha_eff,
                    &actor_opt_cfg,
                    &mut stage_c_actor_steps_done,
                    cfg,
                    num_players,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    &mut rng,
                );
                total_optim_steps += a_steps;
                last_macro_step1_clip_frac = clip1;
                last_macro_steps_2_to_m_clip_frac = clip_rest;
                actor_m = am;
                rollout_eng.v2_pool_clear();
            }

            if cfg.verify_epoch_state_locks {
                let post_step1_hash = hash_v2_non_actor_tensors(&trainer.export_weights());
                if let Some(ref pre_h) = pre_step1_hash
                    && pre_h != &post_step1_hash
                {
                    bail!(
                        "Gate 4 state-lock violation: non-Actor tensor mutated during Step 1 Actor update ({pre_h} != {post_step1_hash})"
                    );
                }
                last_pre_step1_q_oracle_hash = pre_step1_hash;
                last_post_step1_q_oracle_hash = Some(post_step1_hash);
            }

            // =========================================================================
            // Step 2: Update Critic + Aux SECOND (SAMPLE replay BEFORE pushing fresh games!)
            // =========================================================================
            let n_c_passes = cfg.critic_passes;
            let replay_hanchans: Vec<Arc<V2CompactHanchanReplay>> =
                if n_c_passes > 1 && !critic_replay_buf.is_empty() {
                    let take_n = epoch_hanchans.len().min(critic_replay_buf.len());
                    let mut idxs: Vec<usize> = (0..critic_replay_buf.len()).collect();
                    idxs.shuffle(&mut rng);
                    idxs.truncate(take_n);
                    idxs.into_iter()
                        .map(|i| Arc::clone(&critic_replay_buf[i]))
                        .collect()
                } else {
                    Vec::new()
                };

            let critic_opt_cfg = V2MuonAdamwConfig {
                muon_critic_lr: cur_critic_lr,
                adamw_critic_lr: cur_critic_lr,
                muon_momentum: cfg.muon_momentum,
                critic_weight_decay: cfg.muon_wd,
                max_grad_norm: cfg.max_grad_norm,
                ..V2MuonAdamwConfig::vrpo_critic_only(cur_critic_lr)
            };
            let mut critic_m = V2TrainMetrics::default();
            let mut total_c_steps = 0usize;

            for c_pass in 0..n_c_passes {
                let pass_hanchans: &[Arc<V2CompactHanchanReplay>] = if c_pass == 0 {
                    &epoch_hanchans
                } else if !replay_hanchans.is_empty() {
                    &replay_hanchans
                } else {
                    break;
                };

                if c_pass > 0 || !is_critic_warmup {
                    let stripped_now = trainer.export_weights().strip_oracle_critic();
                    rollout_eng.import_weights(&stripped_now)?;
                }

                let EvaluatedPassTargets::Critic {
                    per_hanchan: critic_targets,
                } = evaluate_hanchans_vrpo_streaming(
                    pass_hanchans,
                    &rollout_eng,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    num_players,
                    mb_size,
                    cfg.lambda_kyoku,
                    cfg.gamma,
                    cfg.gae_lambda,
                    cfg.sim_claim_rho_max,
                    /*for_critic_pass=*/ true,
                    /*force_off_policy=*/ true,
                    alpha_split,
                )
                else {
                    unreachable!();
                };
                rollout_eng.v2_pool_clear();

                let pass_mode = if c_pass == 0 {
                    V2TrainMode::CriticWithPubAux
                } else {
                    V2TrainMode::CriticOnlyNoAux
                };
                let (cm, c_steps) = run_step2_critic_macro_steps(
                    pass_hanchans,
                    &critic_targets,
                    pass_mode,
                    &critic_opt_cfg,
                    cfg,
                    num_players,
                    &trainer,
                    &replicas,
                    &all_train_engines,
                    &mut rng,
                );
                total_optim_steps += c_steps;
                if c_pass == 0 {
                    critic_m.pub_value_loss = cm.pub_value_loss;
                    critic_m.aux_loss = cm.aux_loss;
                }
                let w_s = c_steps as f32;
                critic_m.q_oracle_loss += cm.q_oracle_loss * w_s;
                critic_m.table_value_loss += cm.table_value_loss * w_s;
                critic_m.critic_grad_norm += cm.critic_grad_norm * w_s;
                total_c_steps += c_steps;
            }
            if total_c_steps > 0 {
                let inv_cs = 1.0f32 / (total_c_steps as f32);
                critic_m.q_oracle_loss *= inv_cs;
                critic_m.table_value_loss *= inv_cs;
                critic_m.critic_grad_norm *= inv_cs;
            }

            // Push fresh epoch Hanchans AFTER sampling replay so `c_pass == 1` only draws historical games!
            if cfg.critic_replay_games > 0 {
                for hc in &epoch_hanchans {
                    if critic_replay_buf.len() >= cfg.critic_replay_games {
                        critic_replay_buf.pop_front();
                    }
                    critic_replay_buf.push_back(Arc::clone(hc));
                }
            }

            // =========================================================================
            // Step 3: Per-Epoch Fixed EMA Update + Stage B End Hard-Sync Export
            // =========================================================================
            if is_critic_warmup {
                if epoch == cfg.distill_epochs + cfg.warmup_critic_epochs {
                    trainer.v2_update_ema(0.0, /*include_actor=*/ false);
                    if let Some(ref sdir) = cfg.save_dir {
                        let warmed_ema = trainer.export_ema_weights();
                        save_safetensors_atomic(
                            &warmed_ema,
                            &sdir.join("stage_b_warmed_v3.safetensors"),
                            SafetensorsDtype::F32,
                            false,
                        )?;
                    }
                } else {
                    trainer.v2_update_ema(cfg.ema_decay, /*include_actor=*/ false);
                }
            } else {
                let cur_ema = if stage_c_idx <= t_stable_n {
                    cfg.ema_decay
                } else {
                    cfg.tail_ema_decay
                };
                trainer.v2_update_ema(cur_ema, /*include_actor=*/ true);
            }

            V2TrainMetrics {
                policy_loss: actor_m.policy_loss,
                q_oracle_loss: critic_m.q_oracle_loss,
                pub_value_loss: critic_m.pub_value_loss,
                table_value_loss: critic_m.table_value_loss,
                aux_loss: critic_m.aux_loss,
                policy_entropy: actor_m.policy_entropy,
                clip_fraction: actor_m.clip_fraction,
                top1_acc: actor_m.top1_acc,
                grad_norm: actor_m.grad_norm,
                critic_grad_norm: critic_m.critic_grad_norm,
            }
        };

        // Sync stripped live weights back to `rollout_eng` for next epoch and return freed pages to OS
        let stripped_live = trainer.export_weights().strip_oracle_critic();
        rollout_eng.import_weights(&stripped_live)?;
        trim_process_heap();

        let grad_secs = grad_t0.elapsed().as_secs_f64();
        if initial_metrics.is_none() {
            initial_metrics = Some(cur_metrics);
        }
        final_metrics = cur_metrics;

        // Optional historical EMA snapshot into `OpponentLeague` only if PFSP league is enabled
        if use_league
            && !is_distill
            && !is_critic_warmup
            && cfg.league_snapshot_interval > 0
            && stage_c_idx.is_multiple_of(cfg.league_snapshot_interval)
        {
            let ema_stripped = trainer.export_ema_weights().strip_oracle_critic();
            let snap_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_stripped,
                cfg.use_cuda,
                primary_gpu,
                cfg.use_bf16,
            )?);
            league.add_snapshot(format!("v2_ema_ep{epoch:04}"), snap_eng);
        }

        // Export tail checkpoints during `FTT` Eq. (C.3) annealing tail (`i > T_stable`)
        if !is_distill
            && !is_critic_warmup
            && stage_c_idx > t_stable_n
            && let Some(ref sdir) = cfg.save_dir
        {
            if !entered_tail_logged {
                entered_tail_logged = true;
                let elapsed_now = elapsed_offset + wall_start.elapsed().as_secs_f64();
                let _ = telemetry.log(
                    TelemetryRecord::Event {
                        step: total_optim_steps,
                        epoch: Some(epoch),
                        elapsed_sec: elapsed_now,
                        event_type: "tail_cooldown_start".to_string(),
                        label: format!(
                            "Entered FTT Eq.(C.3) Annealing Tail (EMA={}) at epoch {epoch}",
                            cfg.tail_ema_decay
                        ),
                        value: None,
                    },
                    1,
                );
            }
            let interval = cfg.tail_save_interval.max(1);
            if (stage_c_idx - t_stable_n - 1).is_multiple_of(interval) || epoch == cfg.epochs {
                let tail_p = sdir.join(format!("tail_epoch_{epoch:04}.safetensors"));
                let ema_w = trainer.export_ema_weights();
                save_safetensors_atomic(&ema_w, &tail_p, SafetensorsDtype::F32, false)?;
                if !tail_checkpoints_saved.contains(&tail_p) {
                    tail_checkpoints_saved.push(tail_p);
                }
            }
        }

        let ep_secs = ep_t0.elapsed().as_secs_f64().max(1e-6);
        let elapsed_total = elapsed_offset + wall_start.elapsed().as_secs_f64();
        let rem_epochs = cfg.epochs.saturating_sub(epoch);
        let eta_sec = (rem_epochs > 0).then_some(ep_secs * (rem_epochs as f64));
        let stage_tag = if is_distill {
            "DISTILL"
        } else if is_critic_warmup {
            "CRITIC_WARMUP"
        } else {
            "VRPO"
        };

        eprintln!(
            "[v2-vrpo] ep {epoch}/{} ({stage_tag}, f={f_anneal:.3}) | sp={sp_secs:.2}s grad={grad_secs:.2}s | pol={:.4} q_ora={:.4} pub_v={:.4} tbl_v={:.4} aux={:.4} | ent={:.3} adv_std={:.4} (raw={:.4}) clip1={:.2}% clip2+={:.2}% gn_a={:.3} gn_c={:.3}",
            cfg.epochs,
            cur_metrics.policy_loss,
            cur_metrics.q_oracle_loss,
            cur_metrics.pub_value_loss,
            cur_metrics.table_value_loss,
            cur_metrics.aux_loss,
            cur_metrics.policy_entropy,
            last_adv_std_norm,
            last_adv_std_raw,
            last_macro_step1_clip_frac * 100.0,
            last_macro_steps_2_to_m_clip_frac * 100.0,
            cur_metrics.grad_norm,
            cur_metrics.critic_grad_norm,
        );

        let effective_lr = if is_distill {
            cfg.distill_lr
        } else if is_critic_warmup {
            cur_critic_lr
        } else {
            cur_actor_lr
        };
        telemetry.log(
            TelemetryRecord::Train {
                step: total_optim_steps,
                epoch: Some(epoch),
                total_target: Some(cfg.epochs),
                elapsed_sec: elapsed_total,
                eta_sec,
                lr: effective_lr,
                throughput: (cfg.games_per_epoch as f64) / ep_secs,
                total_games: Some(total_games),
                policy_loss: cur_metrics.policy_loss,
                value_loss: cur_metrics.pub_value_loss,
                oracle_value_loss: Some(cur_metrics.q_oracle_loss),
                table_value_loss: Some(cur_metrics.table_value_loss),
                hl_gauss_loss: None,
                aux_or_adv_loss: Some(cur_metrics.aux_loss),
                kl_div: Some(0.0),
                policy_entropy: Some(cur_metrics.policy_entropy),
                clip_fraction: Some(cur_metrics.clip_fraction),
                grad_norm: cur_metrics.grad_norm,
                critic_grad_norm: Some(cur_metrics.critic_grad_norm),
                top1_acc: Some(cur_metrics.top1_acc),
                val_policy_loss: None,
                learner_elo: use_league.then(|| league.learner_elo()),
                in_warmup: is_distill || is_critic_warmup,
            },
            1,
        )?;

        // Periodic N-seat symmetric cross-gen / same-gen duplicate AIVAT evaluation
        if cfg.eval_interval > 0 && epoch.is_multiple_of(cfg.eval_interval) {
            let ema_eval_w = trainer.export_ema_weights().strip_oracle_critic();
            let ema_eval_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_eval_w,
                cfg.use_cuda,
                primary_gpu,
                cfg.use_bf16,
            )?);
            let cand_cli = BatchClient::direct(ema_eval_eng);
            let fallback_sanma_eval = [(
                "tenhou-sanma-hanchan".to_string(),
                RulesetConfig::tenhou_sanma_hanchan(),
            )];
            let active_eval_rulesets: &[(String, RulesetConfig)] =
                if is_sanma && cfg.eval_rulesets.iter().any(|(_, rs)| !rs.is_sanma()) {
                    &fallback_sanma_eval
                } else {
                    &cfg.eval_rulesets
                };
            for (r_idx, (r_name, ruleset)) in active_eval_rulesets.iter().enumerate() {
                let dup_cfg = DuplicateConfig {
                    num_wall_sets: cfg.eval_wall_sets.max(1),
                    ruleset: *ruleset,
                    base_seed: cfg
                        .seed
                        .wrapping_add((epoch as u64) * 100_003 + (r_idx as u64) * 7_919),
                    gating: InferenceGatingConfig::default(),
                    ..DuplicateConfig::default()
                };
                let rep = evaluate_duplicate_4seat_distributed(
                    &cand_cli,
                    &eval_anchor_client,
                    &dup_cfg,
                    coordinator.as_ref(),
                );
                eprintln!(
                    "[v2-vrpo-eval] ep {epoch} ({r_name}, {} games) | AIVAT_u={:+.4} (±{:.4}) raw_u={:+.4} | 7dan_AIVAT={:+.1}pt rank={:.3} | dealin={:.1}%",
                    rep.total_games,
                    rep.aivat_utility,
                    1.96 * rep.paired_se_aivat_utility,
                    rep.mean_utility,
                    rep.aivat_tenhou_7dan_pt_ev,
                    rep.mean_rank,
                    rep.challenger_stats.deal_in_rate * 100.0,
                );
                let elapsed_eval = elapsed_offset + wall_start.elapsed().as_secs_f64();
                telemetry.log(
                    TelemetryRecord::from_duplicate_report(
                        total_optim_steps,
                        epoch,
                        elapsed_eval,
                        r_name.clone(),
                        &rep,
                    ),
                    1,
                )?;
            }
            if let Some(ref coord) = coordinator {
                coord.clear_v2_rollout_pool_and_set_idle();
            }
        }

        // Atomic checkpoint save (`latest_ema.safetensors`, `latest_deploy_bf16.safetensors`, + full `resume/`)
        if let Some(ref sdir) = cfg.save_dir
            && ((cfg.checkpoint_interval > 0 && epoch.is_multiple_of(cfg.checkpoint_interval))
                || epoch == cfg.epochs)
        {
            let ema_w = trainer.export_ema_weights();
            save_safetensors_atomic(
                &ema_w,
                &sdir.join("latest_ema.safetensors"),
                SafetensorsDtype::F32,
                false,
            )?;
            save_safetensors_atomic(
                &ema_w,
                &sdir.join("latest_deploy_bf16.safetensors"),
                SafetensorsDtype::BF16,
                true,
            )?;
            let elapsed_ckpt = elapsed_offset + wall_start.elapsed().as_secs_f64();
            if cfg.critic_replay_games > 0 {
                save_v2_critic_replay_atomic(sdir, &critic_replay_buf)?;
            }
            save_rl_checkpoint(
                sdir,
                "v2-ftt-whole-table-vrpo",
                &trainer,
                Some(&ema_w),
                &eval_anchor_eng,
                Some(&eval_anchor_eng),
                &league,
                epoch,
                total_games,
                total_optim_steps,
                0,
                0,
                warmup_unfreeze_logged,
                entered_tail_logged,
                elapsed_ckpt,
                &tail_checkpoints_saved,
                to_legacy_rl_metrics(initial_metrics.unwrap_or(cur_metrics)),
                to_legacy_rl_metrics(final_metrics),
            )?;
        }
    }

    if let Some(ref coord) = coordinator {
        coord.clear_v2_rollout_pool_and_set_idle();
    }
    rollout_eng.v2_pool_clear();

    let final_ema = trainer.export_ema_weights();
    let effective_output_dtype = if !cfg.strip_oracle_critic_on_output
        && final_ema.config.has_oracle_critic
        && cfg.output_dtype == SafetensorsDtype::BF16
    {
        eprintln!(
            "[v2-vrpo] Notice: preserving SafetensorsDtype::F32 for unstripped checkpoint {} so ftt.q_oracle.* stays lossless (pass --strip-oracle-critic for BF16 deploy export)",
            cfg.output_path.display()
        );
        SafetensorsDtype::F32
    } else {
        cfg.output_dtype
    };
    save_safetensors_atomic(
        &final_ema,
        &cfg.output_path,
        effective_output_dtype,
        cfg.strip_oracle_critic_on_output,
    )?;
    telemetry.flush_html()?;

    Ok(V2VrpoReport {
        epochs_completed: cfg.epochs,
        distill_epochs_run,
        critic_warmup_epochs_run,
        vrpo_rl_epochs_run,
        total_games,
        total_kyokus,
        total_optim_steps,
        initial_metrics: initial_metrics.unwrap_or(final_metrics),
        final_metrics,
        last_adv_std_raw,
        last_adv_std_norm,
        last_macro_step1_clip_frac,
        last_macro_steps_2_to_m_clip_frac,
        low_alpha_entropy: latest_low_alpha_ent,
        high_alpha_entropy: latest_high_alpha_ent,
        last_pre_step1_q_oracle_hash,
        last_post_step1_q_oracle_hash,
        tail_checkpoints_saved,
        output_path: cfg.output_path.clone(),
    })
}
