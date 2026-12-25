use janri_arena::{V2TableTickRecord, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs};
use janri_core::V2RewardCond;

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

