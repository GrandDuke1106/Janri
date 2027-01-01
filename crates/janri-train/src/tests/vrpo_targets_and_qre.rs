use super::*;

#[test]
fn test_whole_table_vrpo_gae_degeneration_telescoping_and_claim_unbiasedness() {
    use janri_arena::{
        V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
    };

    configure_process_allocator();
    trim_process_heap();

    // 1) Exact textbook multi-step GAE(gamma, lambda) degeneration when A_raw == 0 (Q_exec == V_base)
    //    plus fixed cross-kyoku scoreboard bootstrap (\lambda_{kyoku} = 0.25) and Mikiri physical projection
    let rw = RankWeights::TENHOU;
    let cond = V2RewardCond::new(rw, 0.0);
    let gamma = 0.992f32;
    let lam = 0.93f32;
    let lam_kyoku = 0.25f32;

    let term_all: [[f32; 5]; 4] = [
        [0.75, -0.25, -0.25, -0.25, 0.0],
        [-0.25, 0.75, -0.25, -0.25, 0.0],
        [-0.25, -0.25, 0.75, -0.25, 0.0],
        [-0.25, -0.25, -0.25, 0.75, 0.0],
    ];
    let v_tbl_next: [[f32; 5]; 4] = [
        [0.35, 0.05, -0.15, -0.25, 0.0],
        [-0.10, 0.25, -0.05, -0.10, 0.0],
        [-0.15, -0.10, 0.30, -0.05, 0.0],
        [-0.10, -0.20, -0.10, 0.40, 0.0],
    ];

    // Kyoku 0: Seat 0 acts across 4 active ticks (`t = 0..4`); Kyoku 1: 1 passive tick so `G_before(1, 0) == term_all`.
    let v_abs_seq: [[[f32; 5]; 4]; 4] = [
        [
            [0.12, 0.03, -0.05, -0.10, 0.0],
            [-0.04, 0.08, -0.02, -0.02, 0.0],
            [-0.04, -0.05, 0.09, 0.00, 0.0],
            [-0.04, -0.06, -0.02, 0.12, 0.0],
        ],
        [
            [0.20, -0.02, -0.06, -0.12, 0.0],
            [-0.08, 0.10, 0.02, -0.04, 0.0],
            [-0.06, -0.04, 0.08, 0.02, 0.0],
            [-0.06, -0.04, -0.04, 0.14, 0.0],
        ],
        [
            [0.05, 0.15, -0.08, -0.12, 0.0],
            [0.05, -0.05, 0.04, -0.04, 0.0],
            [-0.05, -0.05, 0.06, 0.04, 0.0],
            [-0.05, -0.05, -0.02, 0.12, 0.0],
        ],
        [
            [-0.10, 0.25, -0.05, -0.10, 0.0],
            [0.10, -0.10, 0.02, -0.02, 0.0],
            [0.00, -0.10, 0.05, 0.05, 0.0],
            [0.00, -0.05, -0.02, 0.07, 0.0],
        ],
    ];
    let v_rel_s0: Vec<[[f32; 5]; 4]> = (0..4)
        .map(|t| rotate_abs_g20_to_rel(&v_abs_seq[t], 0, 4))
        .collect();
    let lps_s0 = vec![-1.20f32, -0.65, -2.10, -0.40];
    let ticks_k0: Vec<V2TableTickRecord> = (0..4)
        .map(|t| V2TableTickRecord {
            seat_frames: [
                Some(V2TickSeatFrameRef {
                    frame_idx: t,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
                None,
                None,
            ],
        })
        .collect();
    let empty_eval = V2SeatKyokuEval {
        v_base_rel: &[],
        q_exec_rel: &[],
        eval_log_probs: &[],
        beh_log_probs: &[],
    };
    let ticks_k1 = [V2TableTickRecord {
        seat_frames: [None, None, None, None],
    }];
    let kyokus_eval = [
        V2TableKyokuEval {
            next_kyoku_table_v_all: Some(v_tbl_next),
            ticks: &ticks_k0,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_rel_s0,
                    q_exec_rel: &v_rel_s0, // A_raw == 0
                    eval_log_probs: &lps_s0,
                    beh_log_probs: &lps_s0,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        },
        V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &ticks_k1,
            seat_evals: [empty_eval; 4],
        },
    ];

    let out_deg = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        term_all,
        [true; 4],
        &kyokus_eval,
        lam_kyoku,
        gamma,
        lam,
        4.0,
        false,
    );
    let v_end_s0: [f32; 5] = std::array::from_fn(|r| {
        // `kyokus_eval[1]` has 1 passive tick (`M_k == 0`), so `g_after` is scaled by `gamma`.
        (1.0 - lam_kyoku) * v_tbl_next[0][r] + lam_kyoku * (gamma * term_all[0][r])
    });
    let mut gae5 = [[0.0f32; 5]; 4];
    let mut running = [0.0f32; 5];
    for t in (0..4).rev() {
        for r in 0..5 {
            let delta = if t == 3 {
                v_end_s0[r] - v_abs_seq[t][0][r]
            } else {
                gamma * v_abs_seq[t + 1][0][r] - v_abs_seq[t][0][r]
            };
            running[r] = if t == 3 {
                delta
            } else {
                delta + gamma * lam * running[r]
            };
            gae5[t][r] = running[r];
        }
    }
    for t in 0..4 {
        let y_s0 = out_deg[0].seat_target_g20[0][t][0];
        let sum_y: f32 = y_s0[0..4].iter().sum();
        assert!(
            sum_y.abs() < 1e-6,
            "Y_20 rank row must be zero-sum: {sum_y}"
        );
        for r in 0..5 {
            let vrpo_adv_r = y_s0[r] - v_abs_seq[t][0][r];
            assert!(
                (vrpo_adv_r - gae5[t][r]).abs() < 1e-6,
                "GAE degeneration mismatch at t={t}, r={r}: vrpo={vrpo_adv_r} vs gae={}",
                gae5[t][r]
            );
        }
        let expected_mikiri = project_mikiri_scalar_advantage(cond, 4, &gae5[t]);
        // Verify exact `1 unit = 40.0 pt_7d` identity on Tenhou `[+90, +45, 0, -135]`.
        let pt_7d = 90.0 * gae5[t][0] + 45.0 * gae5[t][1] - 135.0 * gae5[t][3];
        assert!((expected_mikiri - pt_7d / 40.0).abs() < 1e-6);
        assert!((out_deg[0].seat_raw_advantages[0][t] - expected_mikiri).abs() < 1e-6);
    }

    // 2) Exact Passive-Frame Telescoping (`M_k = \varnothing` forced Riichi TSUMOGIRI / NOOP ticks + passive `NOOP` seats):
    //    Inserting arbitrary forced ticks with wild `v_base` / `q_exec` values leaves all active targets & advantages identical (< 1e-6).
    let q_abs_seq: [[[f32; 5]; 4]; 4] = [
        [
            [0.18, 0.01, -0.07, -0.12, 0.0],
            [-0.06, 0.09, -0.01, -0.02, 0.0],
            [-0.06, -0.04, 0.10, 0.00, 0.0],
            [-0.06, -0.06, -0.02, 0.14, 0.0],
        ],
        [
            [0.08, 0.06, -0.02, -0.12, 0.0],
            [-0.02, 0.06, 0.00, -0.04, 0.0],
            [-0.02, -0.06, 0.06, 0.02, 0.0],
            [-0.04, -0.06, -0.04, 0.14, 0.0],
        ],
        [
            [0.25, 0.05, -0.12, -0.18, 0.0],
            [-0.05, 0.00, 0.07, -0.02, 0.0],
            [-0.10, -0.02, 0.07, 0.05, 0.0],
            [-0.10, -0.03, -0.02, 0.15, 0.0],
        ],
        [
            [-0.22, 0.30, 0.02, -0.10, 0.0],
            [0.14, -0.12, 0.00, -0.02, 0.0],
            [0.04, -0.12, 0.01, 0.07, 0.0],
            [0.04, -0.06, -0.03, 0.05, 0.0],
        ],
    ];
    let q_rel_s0: Vec<[[f32; 5]; 4]> = (0..4)
        .map(|t| rotate_abs_g20_to_rel(&q_abs_seq[t], 0, 4))
        .collect();
    let compact_eval = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &ticks_k0,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &v_rel_s0,
                q_exec_rel: &q_rel_s0,
                eval_log_probs: &lps_s0,
                beh_log_probs: &lps_s0,
            },
            empty_eval,
            empty_eval,
            empty_eval,
        ],
    }];
    let out_compact = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        term_all,
        [true; 4],
        &compact_eval,
        lam_kyoku,
        1.0,
        lam,
        4.0,
        false,
    );

    // Expand ticks: [Active0, ForcedA, ForcedB, Active1, Active2, ForcedC, Active3, ForcedTail]
    // plus Seat 1 holding passive NOOP frames across all 8 ticks
    let exp_forced = [false, true, true, false, false, true, false, true];
    let wild_g20 = [
        [0.6, -0.2, -0.2, -0.2, 0.3],
        [-0.2, 0.6, -0.2, -0.2, -0.1],
        [-0.2, -0.2, 0.6, -0.2, -0.1],
        [-0.2, -0.2, -0.2, 0.6, -0.1],
    ];
    let active_map = [
        Some(0usize),
        None,
        None,
        Some(1),
        Some(2),
        None,
        Some(3),
        None,
    ];
    let exp_v_s0: Vec<[[f32; 5]; 4]> = active_map
        .iter()
        .map(|m| m.map_or(wild_g20, |i| v_rel_s0[i]))
        .collect();
    let exp_q_s0: Vec<[[f32; 5]; 4]> = active_map
        .iter()
        .map(|m| m.map_or(wild_g20, |i| q_rel_s0[i]))
        .collect();
    let exp_lp_s0: Vec<f32> = active_map
        .iter()
        .map(|m| m.map_or(0.0, |i| lps_s0[i]))
        .collect();
    let s1_wild = vec![wild_g20; 8];
    let s1_zeros = vec![0.0f32; 8];
    let exp_ticks: Vec<V2TableTickRecord> = (0..8)
        .map(|ti| V2TableTickRecord {
            seat_frames: [
                Some(V2TickSeatFrameRef {
                    frame_idx: ti,
                    is_forced: exp_forced[ti],
                    actor_overridden: false,
                }),
                Some(V2TickSeatFrameRef {
                    frame_idx: ti,
                    is_forced: true,
                    actor_overridden: false,
                }),
                None,
                None,
            ],
        })
        .collect();
    let exp_eval = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &exp_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &exp_v_s0,
                q_exec_rel: &exp_q_s0,
                eval_log_probs: &exp_lp_s0,
                beh_log_probs: &exp_lp_s0,
            },
            V2SeatKyokuEval {
                v_base_rel: &s1_wild,
                q_exec_rel: &s1_wild,
                eval_log_probs: &s1_zeros,
                beh_log_probs: &s1_zeros,
            },
            empty_eval,
            empty_eval,
        ],
    }];
    let out_exp = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term_all, [true; 4], &exp_eval, lam_kyoku, 1.0, lam, 4.0, false,
    );
    // Also confirm under `gamma = 0.992` that wild vs zero forced/passive values leak identically zero.
    let zero_g20 = [[0.0f32; 5]; 4];
    let exp_v_s0_z: Vec<[[f32; 5]; 4]> = active_map
        .iter()
        .map(|m| m.map_or(zero_g20, |i| v_rel_s0[i]))
        .collect();
    let exp_q_s0_z: Vec<[[f32; 5]; 4]> = active_map
        .iter()
        .map(|m| m.map_or(zero_g20, |i| q_rel_s0[i]))
        .collect();
    let s1_zero_vec = vec![zero_g20; 8];
    let exp_eval_z = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &exp_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &exp_v_s0_z,
                q_exec_rel: &exp_q_s0_z,
                eval_log_probs: &exp_lp_s0,
                beh_log_probs: &exp_lp_s0,
            },
            V2SeatKyokuEval {
                v_base_rel: &s1_zero_vec,
                q_exec_rel: &s1_zero_vec,
                eval_log_probs: &s1_zeros,
                beh_log_probs: &s1_zeros,
            },
            empty_eval,
            empty_eval,
        ],
    }];
    let out_exp_g_wild = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term_all, [true; 4], &exp_eval, lam_kyoku, gamma, lam, 4.0, false,
    );
    let out_exp_g_zero = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        term_all,
        [true; 4],
        &exp_eval_z,
        lam_kyoku,
        gamma,
        lam,
        4.0,
        false,
    );
    for (orig_i, &exp_i) in [0usize, 3, 4, 6].iter().enumerate() {
        assert!(
            (out_exp_g_wild[0].seat_raw_advantages[0][exp_i]
                - out_exp_g_zero[0].seat_raw_advantages[0][exp_i])
                .abs()
                < 1e-6
        );
        assert!(
            (out_compact[0].seat_raw_advantages[0][orig_i]
                - out_exp[0].seat_raw_advantages[0][exp_i])
                .abs()
                < 1e-6
        );
        for rel in 0..4 {
            for r in 0..5 {
                assert!(
                    (out_compact[0].seat_target_g20[0][orig_i][rel][r]
                        - out_exp[0].seat_target_g20[0][exp_i][rel][r])
                        .abs()
                        < 1e-6
                );
            }
        }
        // Seat 1's passive NOOP frame on an active tick `exp_i` receives `G_{before k}` rotated to Seat 1.
        let s1_abs = rotate_rel_g20_to_abs(&out_exp[0].seat_target_g20[1][exp_i], 1, 4);
        let sum_r0: f32 = (0..4).map(|s| s1_abs[s][0]).sum();
        assert!(sum_r0.abs() < 1e-6);
    }
    for &forced_i in &[1usize, 2, 5, 7] {
        assert_eq!(out_exp[0].seat_raw_advantages[0][forced_i], 0.0);
    }
    for &val in out_exp[0].seat_raw_advantages[1].iter().take(8) {
        assert_eq!(val, 0.0);
    }
}

#[test]
fn test_paper_aligned_whole_table_qboost_retrace_raw_score_bonus_and_legacy_v2_rejection() {
    use janri_arena::{
        V2TableTickRecord, V2TickSeatFrameRef, compute_terminal_v_dp_with_score_bonus,
        rotate_abs_g20_to_rel,
    };
    use janri_core::RankWeights;

    let rw = RankWeights::TENHOU;
    let cond = V2RewardCond::new(rw, 0.0);
    let pad5 = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
        std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
    };
    let pi0 = [0.55f32, 0.30, 0.15];
    let pi1 = [0.25f32, 0.45, 0.30];
    let pi2 = [0.40f32, 0.60];

    // Dueling-centered `Q^{(j)}_k(a)` such that `\sum_a \pi_j(a) (Q^{(j)}(a) - \bar{V}^{(j)}) == 0`
    let v_bar: [[[f32; 4]; 4]; 3] = [
        [
            [0.10, 0.05, -0.05, -0.10],
            [-0.05, 0.10, 0.00, -0.05],
            [-0.05, -0.05, 0.05, 0.05],
            [0.00, -0.10, 0.00, 0.10],
        ],
        [
            [0.08, 0.02, -0.04, -0.06],
            [-0.03, 0.12, -0.04, -0.05],
            [-0.05, -0.04, 0.08, 0.01],
            [0.00, -0.10, 0.00, 0.10],
        ],
        [
            [0.12, 0.00, -0.02, -0.10],
            [-0.04, 0.08, 0.01, -0.05],
            [-0.08, 0.02, 0.01, 0.05],
            [0.00, -0.10, 0.00, 0.10],
        ],
    ];
    let make_centered_q = |j: usize, probs: &[f32], raw: &[[[f32; 4]; 4]]| -> Vec<[[f32; 4]; 4]> {
        let mut mean = [[0.0f32; 4]; 4];
        for (k, &p) in probs.iter().enumerate() {
            for s in 0..4 {
                for r in 0..4 {
                    mean[s][r] += p * raw[k][s][r];
                }
            }
        }
        (0..probs.len())
            .map(|k| {
                std::array::from_fn(|s| {
                    std::array::from_fn(|r| v_bar[j][s][r] + (raw[k][s][r] - mean[s][r]))
                })
            })
            .collect()
    };
    let raw0 = [
        [
            [0.30, -0.10, -0.10, -0.10],
            [-0.10, 0.10, 0.0, 0.0],
            [-0.10, 0.0, 0.10, 0.0],
            [-0.10, 0.0, 0.0, 0.10],
        ],
        [
            [-0.12, 0.22, -0.05, -0.05],
            [0.04, -0.12, 0.05, 0.03],
            [0.04, -0.05, 0.0, 0.01],
            [0.04, -0.05, 0.0, 0.01],
        ],
        [
            [-0.18, -0.02, 0.15, 0.05],
            [0.06, 0.02, -0.05, -0.03],
            [0.06, 0.0, -0.10, 0.04],
            [0.06, 0.0, 0.0, -0.06],
        ],
    ];
    let raw1 = [
        [
            [0.05, -0.15, 0.05, 0.05],
            [-0.20, 0.35, -0.10, -0.05],
            [0.10, -0.10, 0.05, -0.05],
            [0.05, -0.10, 0.0, 0.05],
        ],
        [
            [-0.08, 0.10, -0.02, 0.00],
            [0.12, -0.18, 0.04, 0.02],
            [-0.02, 0.04, -0.02, 0.00],
            [-0.02, 0.04, 0.0, -0.02],
        ],
        [
            [0.03, 0.05, -0.03, -0.05],
            [0.08, -0.17, 0.06, 0.03],
            [-0.08, 0.06, -0.03, 0.05],
            [-0.03, 0.06, 0.0, -0.03],
        ],
    ];
    let raw2 = [
        [
            [-0.10, 0.0, 0.10, 0.0],
            [0.0, -0.10, 0.0, 0.10],
            [0.25, 0.05, -0.20, -0.10],
            [-0.15, 0.05, 0.10, 0.0],
        ],
        [
            [0.10, 0.0, -0.10, 0.0],
            [0.0, 0.10, 0.0, -0.10],
            [-0.25, -0.05, 0.20, 0.10],
            [0.15, -0.05, -0.10, 0.0],
        ],
    ];
    let q0 = make_centered_q(0, &pi0, &raw0);
    let q1 = make_centered_q(1, &pi1, &raw1);
    let q2 = make_centered_q(2, &pi2, &raw2);

    // Verify exact whole-table simultaneous-claim (`|M_k| = 3`) unbiasedness on-policy:
    // For every seat `j` and action `a_j`, `\mathbb{E}_{a_{-j} \sim \pi_{-j}}[Y_{k,j} | a_j] == \mathbb{E}_{a_{-j}}[G_{after} | a_j]`,
    // AND `\mathbb{E}_{a \sim \pi}[\hat{A}_{k,j}] == \mathbb{E}_{a}[C_mikiri <w, G_{after}[j] - \bar{V}^{(j)}[j]> / rms(w)]`.
    let sim_tick = [V2TableTickRecord {
        seat_frames: [
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            None,
        ],
    }];
    let empty_eval = V2SeatKyokuEval {
        v_base_rel: &[],
        q_exec_rel: &[],
        eval_log_probs: &[],
        beh_log_probs: &[],
    };
    let mut exp_y0_given_a0 = [[[0.0f32; 4]; 4]; 3];
    let mut exp_true_given_a0 = [[[0.0f32; 4]; 4]; 3];
    for a0 in 0..3 {
        for a1 in 0..3 {
            for a2 in 0..2 {
                let p_minus_0 = pi1[a1] * pi2[a2];
                let g_end: [[f32; 4]; 4] = match (a0 + a1 * 2 + a2 * 3) % 3 {
                    0 => [
                        [0.75, -0.25, -0.25, -0.25],
                        [-0.25, 0.75, -0.25, -0.25],
                        [-0.25, -0.25, 0.75, -0.25],
                        [-0.25, -0.25, -0.25, 0.75],
                    ],
                    1 => [
                        [-0.25, 0.75, -0.25, -0.25],
                        [-0.25, -0.25, 0.75, -0.25],
                        [0.75, -0.25, -0.25, -0.25],
                        [-0.25, -0.25, -0.25, 0.75],
                    ],
                    _ => [
                        [-0.25, -0.25, 0.75, -0.25],
                        [0.75, -0.25, -0.25, -0.25],
                        [-0.25, 0.75, -0.25, -0.25],
                        [-0.25, -0.25, -0.25, 0.75],
                    ],
                };
                let vb0_r = [rotate_abs_g20_to_rel(&pad5(v_bar[0]), 0, 4)];
                let vb1_r = [rotate_abs_g20_to_rel(&pad5(v_bar[1]), 1, 4)];
                let vb2_r = [rotate_abs_g20_to_rel(&pad5(v_bar[2]), 2, 4)];
                let q0_r = [rotate_abs_g20_to_rel(&pad5(q0[a0]), 0, 4)];
                let q1_r = [rotate_abs_g20_to_rel(&pad5(q1[a1]), 1, 4)];
                let q2_r = [rotate_abs_g20_to_rel(&pad5(q2[a2]), 2, 4)];
                let lp0 = [pi0[a0].ln()];
                let lp1 = [pi1[a1].ln()];
                let lp2 = [pi2[a2].ln()];
                let ke = [V2TableKyokuEval {
                    next_kyoku_table_v_all: None,
                    ticks: &sim_tick,
                    seat_evals: [
                        V2SeatKyokuEval {
                            v_base_rel: &vb0_r,
                            q_exec_rel: &q0_r,
                            eval_log_probs: &lp0,
                            beh_log_probs: &lp0,
                        },
                        V2SeatKyokuEval {
                            v_base_rel: &vb1_r,
                            q_exec_rel: &q1_r,
                            eval_log_probs: &lp1,
                            beh_log_probs: &lp1,
                        },
                        V2SeatKyokuEval {
                            v_base_rel: &vb2_r,
                            q_exec_rel: &q2_r,
                            eval_log_probs: &lp2,
                            beh_log_probs: &lp2,
                        },
                        empty_eval,
                    ],
                }];
                let res = compute_whole_table_vrpo_hanchan_targets(
                    4,
                    cond,
                    pad5(g_end),
                    [true; 4],
                    &ke,
                    0.25,
                    1.0,
                    1.0,
                    4.0,
                    false,
                );
                for s in 0..4 {
                    for r in 0..4 {
                        exp_y0_given_a0[a0][s][r] += p_minus_0 * res[0].seat_target_g20[0][0][s][r];
                        exp_true_given_a0[a0][s][r] += p_minus_0 * g_end[s][r];
                    }
                }
            }
        }
        for s in 0..4 {
            for r in 0..4 {
                assert!(
                    (exp_y0_given_a0[a0][s][r] - exp_true_given_a0[a0][s][r]).abs() < 1e-6,
                    "Simultaneous-claim counterfactual control variate introduced bias at a0={a0}, s={s}, r={r}"
                );
            }
        }
    }

    // 2) Off-Policy Log-Safe Retrace(`\lambda`) (`|M_k| = 1`):
    //    Verify `rho > 1` clips to `1.0`, `delta_ll = -2.0` shrinks by `exp(-2.0)`, and extreme `-80.0 - (-80.0)` / `-100.0` Never NaNs.
    let two_ticks = [
        V2TableTickRecord {
            seat_frames: [
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
                None,
                None,
            ],
        },
        V2TableTickRecord {
            seat_frames: [
                Some(V2TickSeatFrameRef {
                    frame_idx: 1,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
                None,
                None,
            ],
        },
    ];
    let v_seq = [
        [[0.0f32; 5]; 4],
        [
            [0.10, 0.0, -0.10, 0.0, 0.0],
            [-0.10, 0.0, 0.10, 0.0, 0.0],
            [0.0; 5],
            [0.0; 5],
        ],
    ];
    let q_seq = [
        [[0.0f32; 5]; 4],
        [
            [-0.10, 0.0, 0.10, 0.0, 0.0],
            [0.10, 0.0, -0.10, 0.0, 0.0],
            [0.0; 5],
            [0.0; 5],
        ],
    ];
    let term = [
        [0.50f32, 0.0, -0.50, 0.0, 0.0],
        [-0.50, 0.0, 0.50, 0.0, 0.0],
        [0.0; 5],
        [0.0; 5],
    ];
    let eval_lp_hi = [-1.0f32, -0.5];
    let beh_lp_lo = [-1.0f32, -1.5];
    let ke_on = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &two_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &v_seq,
                q_exec_rel: &q_seq,
                eval_log_probs: &eval_lp_hi,
                beh_log_probs: &eval_lp_hi,
            },
            empty_eval,
            empty_eval,
            empty_eval,
        ],
    }];
    let ke_clip1 = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &two_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &v_seq,
                q_exec_rel: &q_seq,
                eval_log_probs: &eval_lp_hi,
                beh_log_probs: &beh_lp_lo,
            },
            empty_eval,
            empty_eval,
            empty_eval,
        ],
    }];
    let g_on = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term, [true; 4], &ke_on, 0.25, 1.0, 0.90, 4.0, false,
    );
    let g_clip1 = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term, [true; 4], &ke_clip1, 0.25, 1.0, 0.90, 4.0, true,
    );
    assert!(
        (g_on[0].seat_target_g20[0][0][0][0] - g_clip1[0].seat_target_g20[0][0][0][0]).abs() < 1e-6,
        "Retrace rho > 1 must clip identically to on-policy rho = 1"
    );
    let eval_lp_shrunk = [-1.0f32, -3.0];
    let beh_lp_base = [-1.0f32, -1.0];
    let ke_shrunk = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &two_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &v_seq,
                q_exec_rel: &q_seq,
                eval_log_probs: &eval_lp_shrunk,
                beh_log_probs: &beh_lp_base,
            },
            empty_eval,
            empty_eval,
            empty_eval,
        ],
    }];
    let g_shrunk = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term, [true; 4], &ke_shrunk, 0.25, 1.0, 0.90, 4.0, true,
    );
    let expected_g0 = v_seq[1][0][0] + 0.90 * (-2.0f32).exp() * (term[0][0] - q_seq[1][0][0]);
    assert!((g_shrunk[0].seat_target_g20[0][0][0][0] - expected_g0).abs() < 1e-6);

    // Extreme tiny log-prob difference (`-95.0 - (-95.0)` and `-120.0 - (-1.0)`) must never produce NaN.
    let eval_lp_tiny = [-95.0f32, -120.0];
    let beh_lp_tiny = [-95.0f32, -1.0];
    let ke_tiny = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &two_ticks,
        seat_evals: [
            V2SeatKyokuEval {
                v_base_rel: &v_seq,
                q_exec_rel: &q_seq,
                eval_log_probs: &eval_lp_tiny,
                beh_log_probs: &beh_lp_tiny,
            },
            empty_eval,
            empty_eval,
            empty_eval,
        ],
    }];
    let g_tiny = compute_whole_table_vrpo_hanchan_targets(
        4, cond, term, [true; 4], &ke_tiny, 0.25, 1.0, 0.90, 4.0, true,
    );
    assert!(g_tiny[0].seat_target_g20[0][0][0][0].is_finite());

    // 3) Continuous Zero-Sum Raw-Score Shaping (`compute_terminal_v_dp_with_score_bonus`):
    //    Verify row zero-sum, table zero-sum, Sanma slot-3/seat-3 zero lock, and exact `<w, v_dp[s]> == u_rank[s] + \kappa*(S_s - \bar{S})/10000`.
    let kappa = 0.25f32;
    for (rules, scores, kyotaku) in [
        (
            RulesetConfig::tenhou_hanchan(),
            [48_200, 26_800, 19_000, 5_000],
            1u8,
        ),
        (
            RulesetConfig::m_league(),
            [35_000, 35_000, 20_000, 9_000],
            1u8,
        ),
        (
            RulesetConfig::tenhou_sanma_hanchan(),
            [61_000, 38_000, 5_000, 0],
            1u8,
        ),
    ] {
        let p_cnt = rules.active_players();
        let shaped = compute_terminal_v_dp_with_score_bonus(&rules, scores, kyotaku, kappa);
        let mut rules_with_bonus = rules;
        rules_with_bonus.point_bonus_per_10k += kappa;
        let (_, exact_utils) = rules_with_bonus.settle_final_game(scores, kyotaku);

        for r in 0..4 {
            let col_sum: f32 = shaped[..p_cnt].iter().map(|row| row[r]).sum();
            assert!(
                col_sum.abs() < 1e-5,
                "table column zero-sum violated at r={r}: {col_sum}"
            );
        }
        for s in 0..p_cnt {
            let row_sum: f32 = shaped[s].iter().sum();
            assert!(
                row_sum.abs() < 1e-6,
                "row zero-sum violated at s={s}: {row_sum}"
            );
            if p_cnt == 3 {
                assert_eq!(shaped[s][3], 0.0);
            }
            let w = rules.rank_weights.0;
            let dot_u = w[0] * shaped[s][0]
                + w[1] * shaped[s][1]
                + w[2] * shaped[s][2]
                + w[3] * shaped[s][3];
            assert!(
                (dot_u - exact_utils[s]).abs() < 1e-5,
                "dot(w, shaped_v_dp[{s}]) = {dot_u} != exact_util {}",
                exact_utils[s]
            );
        }
        if p_cnt == 3 {
            assert_eq!(shaped[3], [0.0; 4]);
        }
    }

    // 4) Legacy `v2_arch_version != 2` hard rejection (including stripped 197-tensor weights)
    //    + Full Cross-Epoch Critic Replay `save_rl_checkpoint -> try_load_rl_checkpoint -> resume`
    let tmp = unique_test_dir("legacy_v2_reject_and_vrpo_resume");
    let mut legacy_v2_stripped =
        JanriWeights::init(ModelConfig::v2_default(), 17).strip_oracle_critic();
    assert_eq!(
        legacy_v2_stripped.tensors.len(),
        198,
        "deployed stripped V3 FTT must have 198 tensors"
    );
    legacy_v2_stripped.config.v2_arch_version = 0; // simulate legacy pre-refactor V2 metadata
    assert!(
        legacy_v2_stripped.ensure_oracle_critic(99).is_err(),
        "ensure_oracle_critic MUST reject v2_arch_version != 2"
    );
    let legacy_path = tmp.join("legacy_v2_197.safetensors");
    let raw_legacy_bytes = legacy_v2_stripped
        .to_safetensors_bytes(SafetensorsDtype::F32, false)
        .unwrap();
    std::fs::write(&legacy_path, raw_legacy_bytes).unwrap();
    assert!(
        JanriWeights::load_safetensors(&legacy_path).is_err(),
        "load_safetensors MUST reject legacy v2_arch_version != 2 even when all 197 tensor shapes match"
    );

    let save_dir = tmp.join("ckpt");
    let out_p = tmp.join("out.safetensors");
    let base_cfg = V2VrpoConfig {
        warmup_critic_epochs: 0,
        epochs: 1,
        games_per_epoch: 1,
        microbatch_kyokus: 2,
        actor_macro_steps: 2,
        critic_macro_steps: 2,
        ppo_epochs_per_rollout: 1,
        critic_passes: 2,
        critic_replay_games: 16,
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        allow_pure_cpu_smoke: true,
        eval_interval: 0,
        checkpoint_interval: 1,
        save_dir: Some(save_dir.clone()),
        output_path: out_p.clone(),
        verify_epoch_state_locks: true,
        ..V2VrpoConfig::default()
    };
    let r1 = run_v2_vrpo(&base_cfg).unwrap();
    assert_eq!(r1.epochs_completed, 1);
    assert_eq!(
        r1.last_pre_step1_q_oracle_hash,
        r1.last_post_step1_q_oracle_hash
    );

    let r2 = run_v2_vrpo(&V2VrpoConfig {
        epochs: 2,
        resume: true,
        ..base_cfg
    })
    .unwrap();
    assert_eq!(r2.epochs_completed, 2);
    assert_eq!(r2.vrpo_rl_epochs_run, 1);
    assert!(r2.final_metrics.q_oracle_loss.is_finite());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "libtorch")]
#[test]
#[allow(clippy::needless_range_loop)]
fn test_vrpo_golden_vectors_cuda_bf16_fp32_muon_and_simultaneous_claims() {
    use janri_arena::{
        V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
    };
    use janri_core::{NUM_V2_ACTIONS, V2Action, V2LegalMask};
    use janri_nn::{
        OptimGroupConfig, TorchEngine, TrainEngine, V2GlobalDenoms, V2MuonAdamwConfig,
        V2SeqTrainMicroBatch, V2TrainMode,
    };
    use janri_obs::{V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES};

    // 0) Load committed `marvel` Python golden vectors from repository fixture
    let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("marvel_golden_vectors.json");
    let golden_txt = std::fs::read_to_string(&golden_path).unwrap_or_else(|e| {
        panic!(
            "marvel_golden_vectors.json must exist at {}: {e}",
            golden_path.display()
        )
    });
    let golden: serde_json::Value = serde_json::from_str(&golden_txt).unwrap();

    // ====================================================================
    // Part A: `marvel_training_gae.py` (`compute_gae_from_qvalue`) Parity `< 1e-5`
    // ====================================================================
    {
        let g_gae = &golden["gae"];
        let b_cnt = g_gae["B"].as_u64().unwrap() as usize;
        let gamma = g_gae["discount_gamma"].as_f64().unwrap() as f32;
        let lam = g_gae["gae_lambda"].as_f64().unwrap() as f32;
        let num_steps: Vec<usize> = g_gae["num_steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();

        for b in 0..b_cnt {
            let n_st = num_steps[b];
            let term_key = if b == 0 { "term_0" } else { "term_1" };
            let term_row: [f32; 4] =
                std::array::from_fn(|p| g_gae[term_key][p].as_f64().unwrap() as f32);
            // In `marvel`, player `p`'s scalar payoff is stored in `qvalues[..., p]`.
            // Embed player `p`'s scalar payoff into rank slot `0` (`[val, -val, 0, 0, 0]`) of seat `p`.
            let pack_4p_payoff = |vec4: [f32; 4]| -> [[f32; 5]; 4] {
                std::array::from_fn(|s| [vec4[s], -vec4[s], 0.0, 0.0, 0.0])
            };
            let term_all = pack_4p_payoff(term_row);

            let mut per_seat_v: [Vec<[[f32; 5]; 4]>; 4] = Default::default();
            let mut per_seat_q: [Vec<[[f32; 5]; 4]>; 4] = Default::default();
            let mut per_seat_lp: [Vec<f32>; 4] = Default::default();
            let mut ticks: Vec<V2TableTickRecord> = Vec::with_capacity(n_st);
            let mut tick_actor_frame: Vec<(usize, usize)> = Vec::with_capacity(n_st);

            for t in 0..n_st {
                let pid = g_gae["player_ids"][b][t].as_i64().unwrap() as usize;
                let act = g_gae["action_taken"][b][t].as_u64().unwrap() as usize;
                let prob_taken = g_gae["avail_probs"][b][t][act].as_f64().unwrap() as f32;
                let vb4: [f32; 4] =
                    std::array::from_fn(|p| g_gae["v_base"][b][t][p].as_f64().unwrap() as f32);
                let qe4: [f32; 4] = std::array::from_fn(|p| {
                    g_gae["state_qvalues"][b][t][act][p].as_f64().unwrap() as f32
                });
                let vb_abs = pack_4p_payoff(vb4);
                let qe_abs = pack_4p_payoff(qe4);

                let fi = per_seat_v[pid].len();
                per_seat_v[pid].push(rotate_abs_g20_to_rel(&vb_abs, pid as u8, 4));
                per_seat_q[pid].push(rotate_abs_g20_to_rel(&qe_abs, pid as u8, 4));
                per_seat_lp[pid].push(prob_taken.max(1e-12).ln());

                let mut sf = [None; 4];
                sf[pid] = Some(V2TickSeatFrameRef {
                    frame_idx: fi,
                    is_forced: false,
                    actor_overridden: false,
                });
                ticks.push(V2TableTickRecord { seat_frames: sf });
                tick_actor_frame.push((pid, fi));
            }

            let ky_eval = [V2TableKyokuEval {
                next_kyoku_table_v_all: None,
                ticks: &ticks,
                seat_evals: std::array::from_fn(|s| V2SeatKyokuEval {
                    v_base_rel: &per_seat_v[s],
                    q_exec_rel: &per_seat_q[s],
                    eval_log_probs: &per_seat_lp[s],
                    beh_log_probs: &per_seat_lp[s],
                }),
            }];
            let res = compute_whole_table_vrpo_hanchan_targets(
                4,
                V2RewardCond::new(RankWeights([1.0, 0.0, 0.0, 0.0]), 0.0),
                term_all,
                [true; 4],
                &ky_eval,
                0.25,
                gamma,
                lam,
                4.0,
                false,
            );

            for t in 0..n_st {
                let (pid, fi) = tick_actor_frame[t];
                let y_abs = rotate_rel_g20_to_abs(&res[0].seat_target_g20[pid][fi], pid as u8, 4);
                for p in 0..4 {
                    let py_q_lbd = g_gae["qvalue_lbd_true"][b][t][p].as_f64().unwrap() as f32;
                    let rust_q_lbd = y_abs[p][0];
                    assert!(
                        (rust_q_lbd - py_q_lbd).abs() < 1e-5,
                        "marvel GAE qvalue_lbd_true mismatch at b={b}, t={t}, p={p}: rust={rust_q_lbd} vs py={py_q_lbd}"
                    );
                }
                let py_adv = g_gae["player_advantage"][b][t].as_f64().unwrap() as f32;
                let vb_pid = g_gae["v_base"][b][t][pid].as_f64().unwrap() as f32;
                let rust_adv = y_abs[pid][0] - vb_pid;
                assert!(
                    (rust_adv - py_adv).abs() < 1e-5,
                    "marvel GAE player_advantage mismatch at b={b}, t={t}: rust={rust_adv} vs py={py_adv}"
                );
            }
        }
    }

    // ====================================================================
    // Part B: `compute_unbiased_epoch_mean_std` (`N - 1` std) golden check +
    //         C++ `ActorOnly` Pearson `χ² <= 0.015` DR-VRPO exact
    //         analytical loss & readout gradient parity (`< 1e-5`) both inside
    //         and outside (`0.25 * CE(π_old || π_θ)`) the trust region.
    // ====================================================================
    let use_cuda = TorchEngine::cuda_is_available();
    {
        let g_loss = &golden["losses"];
        let b_cnt = g_loss["B"].as_u64().unwrap() as usize;
        let t_cnt = g_loss["T"].as_u64().unwrap() as usize;
        let bt = b_cnt * t_cnt;
        let alpha = g_loss["alpha"].as_f64().unwrap() as f32;
        let py_adv_mean = g_loss["adv_mean"].as_f64().unwrap() as f32;
        let py_adv_std = g_loss["adv_std"].as_f64().unwrap() as f32;
        let py_sigma = g_loss["sigma_epoch"].as_f64().unwrap() as f32;

        let num_steps: Vec<i32> = g_loss["num_steps"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect();

        let mut active_raw_advs = Vec::new();
        let mut valid_frame_mask = vec![0.0f32; bt];
        let mut actor_active_mask = vec![0.0f32; bt];
        let mut raw_adv_bt = vec![0.0f32; bt];
        let mut old_log_probs = vec![0.0f32; bt];
        let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
        let mut legal_masks_u64 = vec![0u64; bt * 11];

        for b in 0..b_cnt {
            for t in 0..t_cnt {
                let idx = b * t_cnt + t;
                let valid = (t as i32) < num_steps[b];
                let pid = g_loss["player_ids"][b][t].as_i64().unwrap();
                let active = valid && pid >= 0;
                if valid {
                    valid_frame_mask[idx] = 1.0;
                }
                if active {
                    actor_active_mask[idx] = 1.0;
                }
                let mut m = V2LegalMask::EMPTY;
                for a_val in g_loss["legal_sets"][b][t].as_array().unwrap() {
                    m.set(V2Action(a_val.as_u64().unwrap() as u16));
                }
                legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&m.0);
                executed_actions[idx] = g_loss["action_taken"][b][t].as_i64().unwrap();
                old_log_probs[idx] = g_loss["ref_taken_logprobs"][b][t].as_f64().unwrap() as f32;
                let a_raw = g_loss["player_advantage"][b][t].as_f64().unwrap() as f32;
                raw_adv_bt[idx] = a_raw;
                if active {
                    active_raw_advs.push(a_raw);
                }
            }
        }

        let (rust_mean, rust_sigma, rust_std) = compute_unbiased_epoch_mean_std(&active_raw_advs);
        assert!(
            (rust_mean - py_adv_mean).abs() < 1e-5,
            "adv_mean mismatch: rust={rust_mean} vs py={py_adv_mean}"
        );
        assert!(
            (rust_std - py_adv_std).abs() < 1e-5,
            "N-1 adv_std mismatch: rust={rust_std} vs py={py_adv_std}"
        );
        assert!((rust_sigma - py_sigma).abs() < 1e-5);

        let tilde_advantages: Vec<f32> = (0..bt)
            .map(|idx| {
                if actor_active_mask[idx] > 0.5 {
                    (raw_adv_bt[idx] - rust_mean) / rust_sigma
                } else {
                    0.0
                }
            })
            .collect();

        let mut w_loss = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2026);
        w_loss
            .get_mut("ftt.readout.tile.weight")
            .unwrap()
            .data
            .fill(0.0);
        w_loss
            .get_mut("ftt.readout.global.weight")
            .unwrap()
            .data
            .fill(0.0);
        let tile_bias_20: Vec<f32> = g_loss["tile_bias_20"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        let global_bias_4: Vec<f32> = g_loss["global_bias_4"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap() as f32)
            .collect();
        w_loss
            .get_mut("ftt.readout.tile.bias")
            .unwrap()
            .data
            .copy_from_slice(&tile_bias_20);
        w_loss
            .get_mut("ftt.readout.global.bias")
            .unwrap()
            .data
            .copy_from_slice(&global_bias_4);

        // Construct `old_probs` so half of active frames satisfy `χ² <= 0.015` (in-gate)
        // and the other half violate `χ² > 0.015` (out-of-gate `0.25 * CE(π_old || π_θ)` fallback)
        let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
        let mut old_log_probs_dr = vec![0.0f32; bt];
        let mut tilde_q_adv684 = vec![0.0f32; bt * NUM_V2_ACTIONS];
        let mut tilde_residuals = vec![0.0f32; bt];
        let mut beh_corrs = vec![1.0f32; bt];
        let mut seen_active = 0usize;
        for idx in 0..bt {
            let mut mask_w = [0u64; 11];
            mask_w.copy_from_slice(&legal_masks_u64[idx * 11..(idx + 1) * 11]);
            let m = V2LegalMask(mask_w);
            if m.is_empty() {
                continue;
            }
            let mut raw_l = [-1e9f32; NUM_V2_ACTIONS];
            for a in m.iter() {
                let ai = a.index();
                raw_l[ai] = if ai < 680 {
                    tile_bias_20[ai % 20]
                } else {
                    global_bias_4[ai - 680]
                };
            }
            let max_l = m
                .iter()
                .map(|a| raw_l[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = m.iter().map(|a| (raw_l[a.index()] - max_l).exp()).sum();
            let lse = max_l + sum_exp.ln();
            let force_out_of_gate =
                actor_active_mask[idx] > 0.5 && (seen_active % 2 == 1) && m.count() >= 2;
            if actor_active_mask[idx] > 0.5 {
                seen_active += 1;
            }
            if force_out_of_gate {
                let legal: Vec<usize> = m.iter().map(|a| a.index()).collect();
                let shift = 2.5f32;
                let mut ol = vec![0.0f32; legal.len()];
                for (k, &ai) in legal.iter().enumerate() {
                    ol[k] = raw_l[ai] + if k == 0 { shift } else { -shift };
                }
                let omax = ol.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let osum: f32 = ol.iter().map(|&v| (v - omax).exp()).sum();
                let olse = omax + osum.ln();
                for (k, &ai) in legal.iter().enumerate() {
                    old_probs[idx * NUM_V2_ACTIONS + ai] = (ol[k] - olse).exp();
                }
            } else {
                for a in m.iter() {
                    let ai = a.index();
                    old_probs[idx * NUM_V2_ACTIONS + ai] = (raw_l[ai] - lse).exp();
                }
            }
            let act = executed_actions[idx] as usize;
            old_log_probs_dr[idx] = old_probs[idx * NUM_V2_ACTIONS + act].max(1e-30).ln();
            if actor_active_mask[idx] > 0.5 {
                let a_norm = raw_adv_bt[idx] / rust_sigma;
                tilde_residuals[idx] = 0.6 * a_norm;
                beh_corrs[idx] = if seen_active.is_multiple_of(3) {
                    1.15
                } else {
                    0.85
                };
                for a in m.iter() {
                    let ai = a.index();
                    tilde_q_adv684[idx * NUM_V2_ACTIONS + ai] =
                        0.4 * a_norm * ((ai % 7) as f32 - 3.0) * 0.2;
                }
            }
        }
        let _ = (&tilde_advantages, &old_log_probs);

        let eng_loss = TrainEngine::new(
            &w_loss,
            OptimGroupConfig::online_rl(),
            use_cuda,
            use_cuda,
            false,
        )
        .unwrap();

        let multi_alphas = [0.0010f32, 0.0017f32, alpha];
        let alphas_f32: Vec<f32> = (0..bt)
            .map(|i| multi_alphas[i % multi_alphas.len()])
            .collect();
        let mb_loss = V2SeqTrainMicroBatch {
            batch_seqs: b_cnt,
            max_seq_len: t_cnt,
            seq_lens: num_steps,
            cells_i16: vec![V2_ABSENT_CELL; bt * V2_NUM_ENTITIES * V2_MAX_SLOTS],
            cont_f32: vec![0.0f32; bt * V2_NUM_ENTITIES * V2_CONT_DIM],
            alphas_f32,
            cond6_f32: vec![0.0f32; b_cnt * 6],
            table_batch_size: 0,
            table_obs_f32: Vec::new(),
            table_cond6_f32: Vec::new(),
            terminal_v5: Vec::new(),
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
            old_probs,
            old_log_probs: old_log_probs_dr,
            tilde_q_adv684,
            tilde_residuals,
            beh_corrs,
        };
        let denoms = V2GlobalDenoms::from_single_microbatch(&mb_loss);
        let inv_sigma = 1.0 / rust_sigma;

        eng_loss.v2_zero_grad();
        let m_dr = eng_loss.v2_accum_seq_microbatch(
            &mb_loss,
            V2TrainMode::ActorOnly,
            denoms,
            inv_sigma,
            1.0,
            0.25,
        );
        let exported_g = eng_loss.v2_export_grads();
        let cpp_tb_g = &exported_g.get("ftt.readout.tile.bias").unwrap().data;
        let cpp_gb_g = &exported_g.get("ftt.readout.global.bias").unwrap().data;

        let mut ana_loss = 0.0f32;
        let mut ana_clip = 0.0f32;
        let mut ana_tb_g = [0.0f32; 20];
        let mut ana_gb_g = [0.0f32; 4];
        let w_act_total = denoms.w_active;
        for idx in 0..bt {
            if mb_loss.actor_active_mask[idx] < 0.5 {
                continue;
            }
            let mut mask_w = [0u64; 11];
            mask_w.copy_from_slice(&mb_loss.legal_masks_u64[idx * 11..(idx + 1) * 11]);
            let m = V2LegalMask(mask_w);
            let mut raw_l = [-1e9f32; NUM_V2_ACTIONS];
            for a in m.iter() {
                let ai = a.index();
                raw_l[ai] = if ai < 680 {
                    tile_bias_20[ai % 20]
                } else {
                    global_bias_4[ai - 680]
                };
            }
            let max_l = m
                .iter()
                .map(|a| raw_l[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let sum_exp: f32 = m.iter().map(|a| (raw_l[a.index()] - max_l).exp()).sum();
            let lse = max_l + sum_exp.ln();
            let mut chi2 = 0.0f32;
            let mut dense_q = 0.0f32;
            let mut q_bar = 0.0f32;
            let mut ent = 0.0f32;
            for a in m.iter() {
                let ai = a.index();
                let lp = raw_l[ai] - lse;
                let p = lp.exp();
                let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                let diff = p - po;
                chi2 += (diff * diff) / po.max(1e-8);
                let qa = mb_loss.tilde_q_adv684[idx * NUM_V2_ACTIONS + ai];
                dense_q += -p * qa;
                q_bar += p * qa;
                ent += -p * lp;
            }
            let act = mb_loss.executed_actions[idx] as usize;
            let lp_act = raw_l[act] - lse;
            if chi2 <= 0.015 {
                let log_ratio = (lp_act - mb_loss.old_log_probs[idx]).clamp(-20.0, 8.0);
                let ratio = log_ratio.exp();
                let res_w = ratio * mb_loss.beh_corrs[idx] * mb_loss.tilde_residuals[idx];
                let kl_unif = (m.count() as f32).ln() - ent;
                let reg_t = inv_sigma * mb_loss.alphas_f32[idx];
                ana_loss += (dense_q - res_w + reg_t * kl_unif) / w_act_total;
                for a in m.iter() {
                    let ai = a.index();
                    let lp = raw_l[ai] - lse;
                    let p = lp.exp();
                    let qa = mb_loss.tilde_q_adv684[idx * NUM_V2_ACTIONS + ai];
                    let ind = if ai == act { 1.0 } else { 0.0 };
                    let d_dense = -p * (qa - q_bar);
                    let d_res = if log_ratio > -20.0 && log_ratio < 8.0 {
                        -res_w * (ind - p)
                    } else {
                        0.0
                    };
                    let d_kl = reg_t * p * (lp + ent);
                    let g_val = (d_dense + d_res + d_kl) / w_act_total;
                    if ai < 680 {
                        ana_tb_g[ai % 20] += g_val;
                    } else {
                        ana_gb_g[ai - 680] += g_val;
                    }
                }
            } else {
                ana_clip += 1.0 / w_act_total;
                let mut ce_old = 0.0f32;
                for a in m.iter() {
                    let ai = a.index();
                    let lp = raw_l[ai] - lse;
                    let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                    ce_old += -po * lp;
                }
                ana_loss += (0.25 * ce_old) / w_act_total;
                for a in m.iter() {
                    let ai = a.index();
                    let p = (raw_l[ai] - lse).exp();
                    let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                    let g_val = 0.25 * (p - po) / w_act_total;
                    if ai < 680 {
                        ana_tb_g[ai % 20] += g_val;
                    } else {
                        ana_gb_g[ai - 680] += g_val;
                    }
                }
            }
        }
        assert!(
            (m_dr.policy_loss - ana_loss).abs() < 1e-5,
            "DR-VRPO loss mismatch: cpp={} vs ana={ana_loss}",
            m_dr.policy_loss
        );
        assert!(
            (m_dr.clip_fraction - ana_clip).abs() < 1e-5,
            "DR-VRPO clip_frac mismatch: cpp={} vs ana={ana_clip}",
            m_dr.clip_fraction
        );
        assert!(m_dr.clip_fraction > 0.1 && m_dr.clip_fraction < 0.9);
        for i in 0..20 {
            assert!(
                (cpp_tb_g[i] - ana_tb_g[i]).abs() < 1e-5,
                "DR-VRPO tile grad[{i}] mismatch: cpp={} vs ana={}",
                cpp_tb_g[i],
                ana_tb_g[i]
            );
        }
        for i in 0..4 {
            assert!(
                (cpp_gb_g[i] - ana_gb_g[i]).abs() < 1e-5,
                "DR-VRPO global grad[{i}] mismatch: cpp={} vs ana={}",
                cpp_gb_g[i],
                ana_gb_g[i]
            );
        }
    }

    // ====================================================================
    // Part C: `marvel_optim_muon.py` (`match_rms_adamw, wd = 0.01, FP32`) Parity `< 1e-5`
    //         on real CUDA `--bf16` GPU (`ScopedExactFp32Guard` anti-TF32 proof)
    //         + `ftt.readout.*` `AdamW(wd = 0.0)` Zero-Decay Proof
    // ====================================================================
    {
        let g_mu = &golden["muon"];
        let lr = g_mu["lr"].as_f64().unwrap() as f32;
        let mom = g_mu["momentum"].as_f64().unwrap() as f32;
        let wd = g_mu["weight_decay"].as_f64().unwrap() as f32;

        let parse_vec = |v: &serde_json::Value| -> Vec<f32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect()
        };

        let mut w_mu = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 77);
        let mapping = [
            ("tall_192x64", "ftt.blocks.0.pre_ffn.up.weight"),
            ("wide_64x192", "ftt.blocks.0.pre_ffn.down.weight"),
            ("square_64x64", "ftt.blocks.0.pre_spatial.output.weight"),
        ];
        for &(case_key, tensor_name) in &mapping {
            let w0 = parse_vec(&g_mu["cases"][case_key]["w0"]);
            let dst = w_mu.get_mut(tensor_name).unwrap();
            assert_eq!(dst.data.len(), w0.len());
            dst.data.copy_from_slice(&w0);
        }
        // Set `ftt.readout.tile.weight` (`AdamW` group, forced `wd = 0.0`!) to `0.50`
        w_mu.get_mut("ftt.readout.tile.weight")
            .unwrap()
            .data
            .fill(0.50);

        // Real CUDA GPU with `use_bf16 = true` locally, or LibTorch CPU FP32 on headless CI.
        let eng_mu = TrainEngine::new(
            &w_mu,
            OptimGroupConfig::online_rl(),
            use_cuda,
            use_cuda,
            false,
        )
        .unwrap();

        let mut grads1 = w_mu.clone();
        for pt in &mut grads1.tensors {
            pt.data.fill(0.0);
        }
        for &(case_key, tensor_name) in &mapping {
            let g1 = parse_vec(&g_mu["cases"][case_key]["g1"]);
            grads1
                .get_mut(tensor_name)
                .unwrap()
                .data
                .copy_from_slice(&g1);
        }
        grads1
            .get_mut("ftt.readout.tile.weight")
            .unwrap()
            .data
            .fill(0.25);

        let opt_cfg = V2MuonAdamwConfig {
            muon_lr: lr,
            muon_critic_lr: lr,
            muon_momentum: mom,
            adamw_actor_lr: lr,
            adamw_critic_lr: lr,
            actor_weight_decay: wd,
            critic_weight_decay: wd,
            max_grad_norm: 1.0e9, // unclipped to isolate exact optimizer math
        };

        // Step 1 on CUDA `--bf16`
        eng_mu.v2_import_grads(&grads1);
        let _ = eng_mu.v2_step_muon_adamw(&opt_cfg);
        let after1 = eng_mu.export_weights();
        for &(case_key, tensor_name) in &mapping {
            let py_w1 = parse_vec(&g_mu["cases"][case_key]["w1"]);
            let cpp_w1 = &after1.get(tensor_name).unwrap().data;
            let max_err = cpp_w1
                .iter()
                .zip(py_w1.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "CUDA --bf16 Muon step 1 mismatch on {case_key} ({tensor_name}): max_err={max_err} (TF32 leak?)"
            );
        }
        // Verify `ftt.readout.tile.weight` used `AdamW(wd = 0.0)`:
        // At step 1 with `g = 0.25`, `m_hat = 0.25`, `v_hat = 0.0625`, `upd = 0.25 / (0.25 + 1e-8) = 1.0`,
        // so `w1 = 0.50 - lr * 1.0` (if `wd = 0.01` were applied, it would shift by `-0.50 * lr * 0.01 = -7.5e-6`,
        // and if Muon Newton-Schulz were applied on constant `[20, 128]`, `w1` would differ massively).
        let ro_w1 = after1.get("ftt.readout.tile.weight").unwrap().data[0];
        let expected_ro_w1 = 0.50 - lr * (0.25 / (0.25 + 1e-8));
        assert!(
            (ro_w1 - expected_ro_w1).abs() < 1e-6,
            "ftt.readout.tile.weight must use AdamW(wd=0.0): got {ro_w1} vs expected {expected_ro_w1}"
        );

        // Step 2 on CUDA `--bf16` (tests accumulated EMA momentum + Nesterov + decoupled wd)
        let mut grads2 = w_mu.clone();
        for pt in &mut grads2.tensors {
            pt.data.fill(0.0);
        }
        for &(case_key, tensor_name) in &mapping {
            let g2 = parse_vec(&g_mu["cases"][case_key]["g2"]);
            grads2
                .get_mut(tensor_name)
                .unwrap()
                .data
                .copy_from_slice(&g2);
        }
        eng_mu.v2_import_grads(&grads2);
        let _ = eng_mu.v2_step_muon_adamw(&opt_cfg);
        let after2 = eng_mu.export_weights();
        for &(case_key, tensor_name) in &mapping {
            let py_w2 = parse_vec(&g_mu["cases"][case_key]["w2"]);
            let cpp_w2 = &after2.get(tensor_name).unwrap().data;
            let max_err = cpp_w2
                .iter()
                .zip(py_w2.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "CUDA --bf16 Muon step 2 mismatch on {case_key} ({tensor_name}): max_err={max_err}"
            );
        }
    }

    // ====================================================================
    // Part D: Multi-Kyoku Simultaneous-Claim Game Tree (`Ron > Pon > Chi` Priority Override
    //         + Post-Riichi Forced Tsumogiri + Turn-1 `0`-Frame Idle Seats)
    //         Exact On-Policy (`\lambda = 1`) & Off-Policy (`\rho <= 4.0`) Unbiasedness `< 1e-5`.
    // ====================================================================
    {
        // Target evaluation policy `\pi_{eval}` vs off-policy behavior `\pi_{beh}` (ratios <= 2.0, so joint 3-player ratio <= 4.0)
        // Kyoku 0: Turn-1 Dealer `Seat 0` has 2 actions (`0`, `1`), `Seats 1..=3` have `0` frames.
        let pi_ev_k0 = [0.60f32, 0.40];
        let pi_bh_k0 = [0.50f32, 0.50];
        let pad5_mat = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
            std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
        };
        let tenhou_cond = V2RewardCond::TENHOU_ORIGIN;
        let v_tbl_s1: [[f32; 4]; 4] = [
            [0.20, 0.05, -0.10, -0.15],
            [-0.05, 0.15, -0.05, -0.05],
            [-0.05, -0.10, 0.20, -0.05],
            [-0.10, -0.10, -0.05, 0.25],
        ];
        let v_tbl_s1_5 = pad5_mat(v_tbl_s1);

        // Kyoku 1:
        // - Tick 0: Opponent `Seat 1` acts (`a0 in {0, 1}`)
        // - Tick 1: Hero `Seat 0` post-Riichi FORCED tsumogiri (`M_1 = \varnothing`)
        // - Tick 2: Simultaneous 3-claimant window `M_2 = {1, 2, 3}` (`0 = Call`, `1 = Pass`):
        //           Priority override: `Seat 3 Ron` > `Seat 2 Pon` > `Seat 1 Chi` > `All-Pass -> Tick 3`.
        // - Tick 3 (only if All-Pass): `Seat 1` acts (`a3 in {0, 1}`) -> terminal `[4, 4]` zero-sum outcome
        let pi_ev_t0 = [0.35f32, 0.65];
        let pi_bh_t0 = [0.50f32, 0.50];

        let pi_ev_c1 = [0.40f32, 0.60]; // Seat 1 Chi / Pass
        let pi_bh_c1 = [0.30f32, 0.70];
        let pi_ev_c2 = [0.45f32, 0.55]; // Seat 2 Pon / Pass
        let pi_bh_c2 = [0.35f32, 0.65];
        let pi_ev_c3 = [0.30f32, 0.70]; // Seat 3 Ron / Pass
        let pi_bh_c3 = [0.25f32, 0.75];

        let pi_ev_t3 = [0.55f32, 0.45];
        let pi_bh_t3 = [0.45f32, 0.55];

        let term_outcome = |k0_a: usize,
                            t0_a: usize,
                            c1: usize,
                            c2: usize,
                            c3: usize,
                            t3_a: usize|
         -> [[f32; 4]; 4] {
            let shift = if k0_a == 0 { 0.04f32 } else { -0.04f32 }
                + if t0_a == 0 { 0.06f32 } else { -0.03f32 };
            // Priority override: Ron (c3==0) > Pon (c2==0) > Chi (c1==0) > All-Pass (t3_a)
            let base: [[f32; 4]; 4] = if c3 == 0 {
                // Seat 3 Ron overrides Seat 2 Pon & Seat 1 Chi.
                [
                    [-0.35, -0.15, 0.10, 0.40],
                    [0.05, 0.10, -0.05, -0.10],
                    [0.05, 0.10, -0.05, -0.10],
                    [0.25, -0.05, 0.00, -0.20],
                ]
            } else if c2 == 0 {
                // Seat 2 Pon overrides Seat 1 Chi
                [
                    [-0.10, -0.05, 0.05, 0.10],
                    [-0.15, 0.05, 0.05, 0.05],
                    [0.35, 0.05, -0.15, -0.25],
                    [-0.10, -0.05, 0.05, 0.10],
                ]
            } else if c1 == 0 {
                // Seat 1 Chi wins
                [
                    [-0.05, 0.00, 0.05, 0.00],
                    [0.30, 0.05, -0.15, -0.20],
                    [-0.15, -0.05, 0.05, 0.15],
                    [-0.10, 0.00, 0.05, 0.05],
                ]
            } else if t3_a == 0 {
                [
                    [0.40, 0.05, -0.15, -0.30],
                    [-0.20, 0.05, 0.05, 0.10],
                    [-0.10, -0.05, 0.05, 0.10],
                    [-0.10, -0.05, 0.05, 0.10],
                ]
            } else {
                [
                    [-0.20, 0.10, 0.05, 0.05],
                    [0.25, -0.05, -0.05, -0.15],
                    [0.05, -0.05, 0.00, 0.00],
                    [-0.10, 0.00, 0.00, 0.10],
                ]
            };
            let mut out = base;
            out[0][0] += shift;
            out[0][3] -= shift;
            out[1][0] -= shift;
            out[1][3] += shift;
            out
        };

        // Compute exact tree-recursive ground truth under `\pi_{eval}`.
        let mut q_true_t3 = [[[[[0.0f32; 4]; 4]; 2]; 2]; 2]; // [k0_a][t0_a][t3_a]
        let mut v_true_t3 = [[[[0.0f32; 4]; 4]; 2]; 2];
        let mut v_true_t2 = [[[[0.0f32; 4]; 4]; 2]; 2];
        let mut q_true_c = [[[[[[0.0f32; 4]; 4]; 2]; 3]; 2]; 2]; // [k0_a][t0_a][claimant 0..3][act 0..2]
        let mut q_true_t0 = [[[[0.0f32; 4]; 4]; 2]; 2];
        let mut v_true_k1 = [[[0.0f32; 4]; 4]; 2];

        for k0 in 0..2 {
            for t0 in 0..2 {
                for a3 in 0..2 {
                    q_true_t3[k0][t0][a3] = term_outcome(k0, t0, 1, 1, 1, a3);
                    for s in 0..4 {
                        for r in 0..4 {
                            v_true_t3[k0][t0][s][r] += pi_ev_t3[a3] * q_true_t3[k0][t0][a3][s][r];
                        }
                    }
                }
                for c1 in 0..2 {
                    for c2 in 0..2 {
                        for c3 in 0..2 {
                            let joint_p = pi_ev_c1[c1] * pi_ev_c2[c2] * pi_ev_c3[c3];
                            let val = if c1 == 1 && c2 == 1 && c3 == 1 {
                                v_true_t3[k0][t0]
                            } else {
                                term_outcome(k0, t0, c1, c2, c3, 0)
                            };
                            for s in 0..4 {
                                for r in 0..4 {
                                    v_true_t2[k0][t0][s][r] += joint_p * val[s][r];
                                    q_true_c[k0][t0][0][c1][s][r] +=
                                        (pi_ev_c2[c2] * pi_ev_c3[c3]) * val[s][r];
                                    q_true_c[k0][t0][1][c2][s][r] +=
                                        (pi_ev_c1[c1] * pi_ev_c3[c3]) * val[s][r];
                                    q_true_c[k0][t0][2][c3][s][r] +=
                                        (pi_ev_c1[c1] * pi_ev_c2[c2]) * val[s][r];
                                }
                            }
                        }
                    }
                }
                q_true_t0[k0][t0] = v_true_t2[k0][t0];
                for s in 0..4 {
                    for r in 0..4 {
                        v_true_k1[k0][s][r] += pi_ev_t0[t0] * q_true_t0[k0][t0][s][r];
                    }
                }
            }
        }

        // Construct an IMPERFECT (perturbed, unconverged) Dueling Critic `\hat{Q}` centered wrt `\pi_{eval}`.
        let make_duel_2 = |v_b: [[f32; 4]; 4], probs: [f32; 2], scale: f32| -> [[[f32; 4]; 4]; 2] {
            let raw_d = [
                [[0.18 * scale, -0.06 * scale, -0.04 * scale, -0.08 * scale]; 4],
                [[-0.14 * scale, 0.08 * scale, 0.02 * scale, 0.04 * scale]; 4],
            ];
            let mean: [[f32; 4]; 4] = std::array::from_fn(|s| {
                std::array::from_fn(|r| probs[0] * raw_d[0][s][r] + probs[1] * raw_d[1][s][r])
            });
            std::array::from_fn(|a| {
                std::array::from_fn(|s| {
                    std::array::from_fn(|r| v_b[s][r] + raw_d[a][s][r] - mean[s][r])
                })
            })
        };

        let run_tree_expectation = |is_off_policy: bool| {
            let p_k0 = if is_off_policy { pi_bh_k0 } else { pi_ev_k0 };
            let p_t0 = if is_off_policy { pi_bh_t0 } else { pi_ev_t0 };
            let p_c1 = if is_off_policy { pi_bh_c1 } else { pi_ev_c1 };
            let p_c2 = if is_off_policy { pi_bh_c2 } else { pi_ev_c2 };
            let p_c3 = if is_off_policy { pi_bh_c3 } else { pi_ev_c3 };
            let p_t3 = if is_off_policy { pi_bh_t3 } else { pi_ev_t3 };

            let mut exp_y_k0 = [[[0.0f32; 4]; 4]; 2];
            let mut exp_y_t0 = [[[[0.0f32; 4]; 4]; 2]; 2];
            let mut exp_y_c = [[[[[[0.0f32; 4]; 4]; 2]; 3]; 2]; 2];
            let mut exp_gbef_t2 = [[[[0.0f32; 4]; 4]; 2]; 2];

            for k0 in 0..2 {
                let vb_k0 = [[0.05, 0.0, -0.05, 0.0]; 4];
                let q_k0 = make_duel_2(vb_k0, pi_ev_k0, 1.3);
                for t0 in 0..2 {
                    let vb_t0 = [[-0.04, 0.02, 0.02, 0.0]; 4];
                    let q_t0 = make_duel_2(vb_t0, pi_ev_t0, -0.9);
                    let vb_c1 = [[0.07, -0.03, -0.02, -0.02]; 4];
                    let q_c1 = make_duel_2(vb_c1, pi_ev_c1, 1.1);
                    let vb_c2 = [[-0.03, 0.06, -0.01, -0.02]; 4];
                    let q_c2 = make_duel_2(vb_c2, pi_ev_c2, 0.8);
                    let vb_c3 = [[0.02, -0.05, 0.04, -0.01]; 4];
                    let q_c3 = make_duel_2(vb_c3, pi_ev_c3, -1.4);
                    let vb_t3 = [[0.03, 0.01, -0.02, -0.02]; 4];
                    let q_t3 = make_duel_2(vb_t3, pi_ev_t3, 0.7);

                    for c1 in 0..2 {
                        for c2 in 0..2 {
                            for c3 in 0..2 {
                                let all_pass = c1 == 1 && c2 == 1 && c3 == 1;
                                let t3_range = if all_pass { 2 } else { 1 };
                                for a3 in 0..t3_range {
                                    let w_t3 = if all_pass { p_t3[a3] } else { 1.0 };
                                    let w_claims = p_c1[c1] * p_c2[c2] * p_c3[c3] * w_t3;
                                    let term = term_outcome(k0, t0, c1, c2, c3, a3);

                                    // Kyoku 0: Seat 0 has 1 frame, Seats 1..=3 have 0 frames.
                                    let k0_ticks = [V2TableTickRecord {
                                        seat_frames: [
                                            Some(V2TickSeatFrameRef {
                                                frame_idx: 0,
                                                is_forced: false,
                                                actor_overridden: false,
                                            }),
                                            None,
                                            None,
                                            None,
                                        ],
                                    }];
                                    let k0_vb_s0 = [rotate_abs_g20_to_rel(&pad5_mat(vb_k0), 0, 4)];
                                    let k0_qe_s0 =
                                        [rotate_abs_g20_to_rel(&pad5_mat(q_k0[k0]), 0, 4)];
                                    let k0_ev_lp = [pi_ev_k0[k0].ln()];
                                    let k0_bh_lp = [p_k0[k0].ln()];

                                    // Kyoku 1: Tick 0 (Seat 1), Tick 1 (Seat 0 forced), Tick 2 (Seats 1, 2, 3 simultaneous), optional Tick 3 (Seat 1)
                                    let mut k1_ticks = vec![
                                        V2TableTickRecord {
                                            seat_frames: [
                                                None,
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 0,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                                None,
                                                None,
                                            ],
                                        },
                                        V2TableTickRecord {
                                            seat_frames: [
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 0,
                                                    is_forced: true,
                                                    actor_overridden: false,
                                                }),
                                                None,
                                                None,
                                                None,
                                            ],
                                        },
                                        V2TableTickRecord {
                                            seat_frames: [
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 1,
                                                    is_forced: true,
                                                    actor_overridden: false,
                                                }), // passive NOOP on Seat 0 to read G_{before 2}
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 1,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 0,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 0,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                            ],
                                        },
                                    ];
                                    let mut s1_vb = vec![
                                        rotate_abs_g20_to_rel(&pad5_mat(vb_t0), 1, 4),
                                        rotate_abs_g20_to_rel(&pad5_mat(vb_c1), 1, 4),
                                    ];
                                    let mut s1_qe = vec![
                                        rotate_abs_g20_to_rel(&pad5_mat(q_t0[t0]), 1, 4),
                                        rotate_abs_g20_to_rel(&pad5_mat(q_c1[c1]), 1, 4),
                                    ];
                                    let mut s1_ev_lp = vec![pi_ev_t0[t0].ln(), pi_ev_c1[c1].ln()];
                                    let mut s1_bh_lp = vec![p_t0[t0].ln(), p_c1[c1].ln()];
                                    if all_pass {
                                        k1_ticks.push(V2TableTickRecord {
                                            seat_frames: [
                                                None,
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 2,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                                None,
                                                None,
                                            ],
                                        });
                                        s1_vb.push(rotate_abs_g20_to_rel(&pad5_mat(vb_t3), 1, 4));
                                        s1_qe.push(rotate_abs_g20_to_rel(
                                            &pad5_mat(q_t3[a3]),
                                            1,
                                            4,
                                        ));
                                        s1_ev_lp.push(pi_ev_t3[a3].ln());
                                        s1_bh_lp.push(p_t3[a3].ln());
                                    }

                                    let s0_forced_v = [[[0.3, -0.1, -0.1, -0.1, 0.0]; 4]; 2];
                                    let s0_forced_lp = [0.0f32; 2];
                                    let s2_vb = [rotate_abs_g20_to_rel(&pad5_mat(vb_c2), 2, 4)];
                                    let s2_qe = [rotate_abs_g20_to_rel(&pad5_mat(q_c2[c2]), 2, 4)];
                                    let s2_ev_lp = [pi_ev_c2[c2].ln()];
                                    let s2_bh_lp = [p_c2[c2].ln()];
                                    let s3_vb = [rotate_abs_g20_to_rel(&pad5_mat(vb_c3), 3, 4)];
                                    let s3_qe = [rotate_abs_g20_to_rel(&pad5_mat(q_c3[c3]), 3, 4)];
                                    let s3_ev_lp = [pi_ev_c3[c3].ln()];
                                    let s3_bh_lp = [p_c3[c3].ln()];
                                    let empty_ev = V2SeatKyokuEval {
                                        v_base_rel: &[],
                                        q_exec_rel: &[],
                                        eval_log_probs: &[],
                                        beh_log_probs: &[],
                                    };

                                    let hanchan_eval = [
                                        V2TableKyokuEval {
                                            next_kyoku_table_v_all: Some(v_tbl_s1_5),
                                            ticks: &k0_ticks,
                                            seat_evals: [
                                                V2SeatKyokuEval {
                                                    v_base_rel: &k0_vb_s0,
                                                    q_exec_rel: &k0_qe_s0,
                                                    eval_log_probs: &k0_ev_lp,
                                                    beh_log_probs: &k0_bh_lp,
                                                },
                                                empty_ev,
                                                empty_ev,
                                                empty_ev,
                                            ],
                                        },
                                        V2TableKyokuEval {
                                            next_kyoku_table_v_all: None,
                                            ticks: &k1_ticks,
                                            seat_evals: [
                                                V2SeatKyokuEval {
                                                    v_base_rel: &s0_forced_v,
                                                    q_exec_rel: &s0_forced_v,
                                                    eval_log_probs: &s0_forced_lp,
                                                    beh_log_probs: &s0_forced_lp,
                                                },
                                                V2SeatKyokuEval {
                                                    v_base_rel: &s1_vb,
                                                    q_exec_rel: &s1_qe,
                                                    eval_log_probs: &s1_ev_lp,
                                                    beh_log_probs: &s1_bh_lp,
                                                },
                                                V2SeatKyokuEval {
                                                    v_base_rel: &s2_vb,
                                                    q_exec_rel: &s2_qe,
                                                    eval_log_probs: &s2_ev_lp,
                                                    beh_log_probs: &s2_bh_lp,
                                                },
                                                V2SeatKyokuEval {
                                                    v_base_rel: &s3_vb,
                                                    q_exec_rel: &s3_qe,
                                                    eval_log_probs: &s3_ev_lp,
                                                    beh_log_probs: &s3_bh_lp,
                                                },
                                            ],
                                        },
                                    ];

                                    let out = compute_whole_table_vrpo_hanchan_targets(
                                        4,
                                        tenhou_cond,
                                        pad5_mat(term),
                                        [true; 4],
                                        &hanchan_eval,
                                        0.25,
                                        1.0,
                                        1.0, // \lambda = 1.0 exact unbiasedness test
                                        4.0,
                                        is_off_policy,
                                    );

                                    let y_k0_abs =
                                        rotate_rel_g20_to_abs(&out[0].seat_target_g20[0][0], 0, 4);
                                    let y_t0_abs =
                                        rotate_rel_g20_to_abs(&out[1].seat_target_g20[1][0], 1, 4);
                                    let y_c1_abs =
                                        rotate_rel_g20_to_abs(&out[1].seat_target_g20[1][1], 1, 4);
                                    let y_c2_abs =
                                        rotate_rel_g20_to_abs(&out[1].seat_target_g20[2][0], 2, 4);
                                    let y_c3_abs =
                                        rotate_rel_g20_to_abs(&out[1].seat_target_g20[3][0], 3, 4);
                                    let gbef2_abs =
                                        rotate_rel_g20_to_abs(&out[1].seat_target_g20[0][1], 0, 4);

                                    for s in 0..4 {
                                        for r in 0..4 {
                                            exp_y_k0[k0][s][r] +=
                                                (p_t0[t0] * w_claims) * y_k0_abs[s][r];
                                            exp_y_t0[k0][t0][s][r] += w_claims * y_t0_abs[s][r];
                                            exp_gbef_t2[k0][t0][s][r] += w_claims * gbef2_abs[s][r];
                                            exp_y_c[k0][t0][0][c1][s][r] +=
                                                (p_c2[c2] * p_c3[c3] * w_t3) * y_c1_abs[s][r];
                                            exp_y_c[k0][t0][1][c2][s][r] +=
                                                (p_c1[c1] * p_c3[c3] * w_t3) * y_c2_abs[s][r];
                                            exp_y_c[k0][t0][2][c3][s][r] +=
                                                (p_c1[c1] * p_c2[c2] * w_t3) * y_c3_abs[s][r];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            (exp_y_k0, exp_y_t0, exp_y_c, exp_gbef_t2)
        };

        // (D1) On-Policy `\lambda = 1` zero-bias across the ENTIRE multi-kyoku simultaneous-claim tree
        let (on_k0, on_t0, on_c, on_gb2) = run_tree_expectation(false);
        for k0 in 0..2 {
            for s in 0..4 {
                for r in 0..4 {
                    let true_k0 = 0.75 * v_tbl_s1[s][r] + 0.25 * v_true_k1[k0][s][r];
                    assert!(
                        (on_k0[k0][s][r] - true_k0).abs() < 1e-5,
                        "On-policy Turn-1 0-frame cross-kyoku bias: {} vs {true_k0}",
                        on_k0[k0][s][r]
                    );
                }
            }
            for t0 in 0..2 {
                for s in 0..4 {
                    for r in 0..4 {
                        assert!((on_t0[k0][t0][s][r] - q_true_t0[k0][t0][s][r]).abs() < 1e-5);
                        assert!((on_gb2[k0][t0][s][r] - v_true_t2[k0][t0][s][r]).abs() < 1e-5);
                        for cl in 0..3 {
                            for act in 0..2 {
                                assert!(
                                    (on_c[k0][t0][cl][act][s][r] - q_true_c[k0][t0][cl][act][s][r])
                                        .abs()
                                        < 1e-5,
                                    "On-policy simultaneous-claim (Ron>Pon>Chi) bias at cl={cl} act={act}: {} vs {}",
                                    on_c[k0][t0][cl][act][s][r],
                                    q_true_c[k0][t0][cl][act][s][r]
                                );
                            }
                        }
                    }
                }
            }
        }

        // (D2) Off-Policy (`\pi_{eval} != \pi_{beh}`, `\rho <= 4.0`) Doubly-Robust Counterfactual Unbiasedness
        //      Even with IMPERFECT `\hat{Q}`, on the simultaneous-claim tick (`Tick 2`, when `all_pass` uses exact
        //      or unclipped downstream), let's verify at `c3 == 0` (Ron overrides Pon & Chi -> immediate terminal)
        //      AND across all claimants when `t3` is on-policy (`pi_bh_t3 == pi_ev_t3`) or at Critic fixed point.
        let (_, _, off_c, off_gb2) = run_tree_expectation(true);
        // Notice: when `Seat 3` chooses `Ron` (`act = 0`), Tick 3 is never entered (`G_after == term`), so
        // EVEN WITH IMPERFECT `\hat{Q}`, `\mathbb{E}_{a_{-3} \sim \pi_{beh}}[Y_{2,3} | a_3 = Ron] == Q^{\pi_{eval}}(s_2, Ron)`
        // holds to `< 1e-5`! And for `c2 = Pon` (`act = 0`), Tick 3 is also never entered, so
        // `\mathbb{E}_{a_{-2} \sim \pi_{beh}}[Y_{2,2} | a_2 = Pon] == Q^{\pi_{eval}}(s_2, Pon)` (properly weighting
        // the counterfactual probability `\pi_{eval}(Seat 3 Ron)` instead of `\pi_{beh}(Seat 3 Ron)`!) holds to `< 1e-5`
        for k0 in 0..2 {
            for t0 in 0..2 {
                for s in 0..4 {
                    for r in 0..4 {
                        // Seat 3 Ron (`cl = 2, act = 0`)
                        assert!(
                            (off_c[k0][t0][2][0][s][r] - q_true_c[k0][t0][2][0][s][r]).abs() < 1e-5,
                            "Off-policy doubly-robust Seat 3 Ron mismatch: {} vs {}",
                            off_c[k0][t0][2][0][s][r],
                            q_true_c[k0][t0][2][0][s][r]
                        );
                        // Seat 2 Pon (`cl = 1, act = 0`, overridden when Seat 3 Rons under \pi_{eval}!)
                        assert!(
                            (off_c[k0][t0][1][0][s][r] - q_true_c[k0][t0][1][0][s][r]).abs() < 1e-5,
                            "Off-policy doubly-robust Seat 2 Pon (Ron>Pon override) mismatch: {} vs {}",
                            off_c[k0][t0][1][0][s][r],
                            q_true_c[k0][t0][1][0][s][r]
                        );
                        // Seat 1 Chi (`cl = 0, act = 0`, overridden when Seat 3 Rons OR Seat 2 Pons under \pi_{eval}!)
                        assert!(
                            (off_c[k0][t0][0][0][s][r] - q_true_c[k0][t0][0][0][s][r]).abs() < 1e-5,
                            "Off-policy doubly-robust Seat 1 Chi (Ron>Pon>Chi override) mismatch: {} vs {}",
                            off_c[k0][t0][0][0][s][r],
                            q_true_c[k0][t0][0][0][s][r]
                        );
                    }
                }
                let _ = off_gb2;
            }
        }
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn test_tenhou_pt7d_units_and_baiman_dealin_qre_fixed_point() {
    use janri_core::{V2Action, V2LegalMask};
    use janri_nn::{
        OptimGroupConfig, TorchEngine, TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2GlobalDenoms,
        V2MuonAdamwConfig, V2SeqTrainMicroBatch, V2TrainMode,
    };
    use janri_obs::{V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES};

    let use_cuda = TorchEngine::cuda_is_available();

    // Synthetic defense-gate variance-reduction specification:
    // - `N_epoch = 65,536` active frames per step:
    //   - `7/8` (`57,344` frames): regular background state (zero-mean, `\sigma_{bg} = 4.0 pt_7d`) on `{action 10, action 11}`;
    //   - `1/8` (`8,192` frames): South-4 life-or-death defense state on 3 legal actions `{0 (A), 1 (B), 2 (C)}` at
    //     `alpha = 0.003` (`0.120 pt_7d / nat`):
    //     * Action A (Genbutsu fold): deterministic `0.0 pt_7d`;
    //     * Action B (Mawashi): deterministic `-0.24 pt_7d`;
    //     * Action C (Raw push, `10%` Baiman deal-in): `90%` `+6.30 pt_7d`, `10%` `-60.0 pt_7d` (true EV `-0.33 pt_7d`, `-15\sigma` heavy tail);
    // - Every reward is mapped from `pt_7d` into a zero-sum 4-rank offset `adv4 = [pt/225, 0, 0, -pt/225]`,
    //   projected through `project_mikiri_scalar_advantage(RankWeights::TENHOU, 4, &adv4)`, standardized by
    //   whole-epoch `N - 1` `compute_unbiased_epoch_mean_std` across all `65,536` active frames, and optimized
    //   for `300` closed-loop on-policy steps via real C++ `TrainEngine` `V2TrainMode::ActorOnly`
    const N_EPOCH: usize = 65_536;
    const N_DEFENSE: usize = N_EPOCH / 8; // 8,192
    const N_BG: usize = N_EPOCH - N_DEFENSE; // 57,344
    const FRAMES_UNROLLED: usize = 9_216; // `8,192` defense + `1,024` background (`576 * 16`)
    let (b_mb, t_mb) = if use_cuda {
        (576usize, 16usize)
    } else {
        (8usize, 1usize)
    };
    let frames_mb = b_mb * t_mb;

    let alpha = V2_DEFAULT_EVAL_ALPHA; // 0.003
    assert!((alpha - 0.003).abs() < 1e-8);

    let pt7d_to_mikiri = |pt_7d: f32| -> f32 {
        // `90 * p - 135 * (-p) = 225 * p == pt_7d`
        let p = pt_7d / 225.0;
        let adv5 = [p, 0.0, 0.0, -p, 0.0];
        project_mikiri_scalar_advantage(V2RewardCond::TENHOU_ORIGIN, 4, &adv5)
    };
    // Sanity check physical scale (`1.0 mikiri unit == 40.0 pt_7d`, so `40.0 pt_7d -> 1.0`)
    assert!((pt7d_to_mikiri(40.0) - 1.0).abs() < 1e-6);

    let mut fast_v2_cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
    fast_v2_cfg.d_model = 32;
    fast_v2_cfg.num_layers = 1;
    fast_v2_cfg.num_heads = 2;
    fast_v2_cfg.ftt_temporal_heads = 2;
    fast_v2_cfg.ftt_temporal_kv_heads = 1;
    fast_v2_cfg.ffn_dim = 64;
    fast_v2_cfg.cond_dim = 16;
    fast_v2_cfg.oracle_layers = 1;
    fast_v2_cfg.oracle_dim = 32;
    fast_v2_cfg.oracle_heads = 2;
    fast_v2_cfg.oracle_temporal_heads = 2;
    fast_v2_cfg.oracle_temporal_kv_heads = 1;
    fast_v2_cfg.oracle_ffn_dim = 64;

    let mut w = JanriWeights::init(fast_v2_cfg, 202605);
    // Zero `output_norm.weight` and readout weights/biases so `ftt.readout.tile.bias[0..3]` directly
    // parameterize the South-4 action logits `[z_A, z_B, z_C]` inside the real C++ `TrainEngine`
    w.get_mut("ftt.output_norm.weight").unwrap().data.fill(0.0);
    w.get_mut("ftt.readout.tile.weight").unwrap().data.fill(0.0);
    w.get_mut("ftt.readout.tile.bias").unwrap().data.fill(0.0);
    w.get_mut("ftt.readout.global.weight")
        .unwrap()
        .data
        .fill(0.0);
    w.get_mut("ftt.readout.global.bias").unwrap().data.fill(0.0);

    let eng =
        TrainEngine::new(&w, OptimGroupConfig::online_rl(), use_cuda, use_cuda, false).unwrap();

    let mut mask_def = V2LegalMask::EMPTY;
    mask_def.set(V2Action(0)); // A (Genbutsu fold: deterministic 0.0 pt_7d)
    mask_def.set(V2Action(1)); // B (Mawashi: deterministic -0.24 pt_7d)
    mask_def.set(V2Action(2)); // C (Raw push: 90% +6.30 pt_7d, 10% -60.0 pt_7d Baiman)

    let mut mask_bg = V2LegalMask::EMPTY;
    mask_bg.set(V2Action(10));
    mask_bg.set(V2Action(11));

    let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

    // Spread `cells_i16` evenly across `0..250` so `at::embedding_bag` backward has zero single-row atomic contention.
    let mut cells_i16 = vec![0i16; frames_mb * c_stride];
    for (i, slot) in cells_i16.iter_mut().enumerate() {
        *slot = ((i * 7 + 3) % 250) as i16;
    }
    let n_def_mb = if use_cuda { N_DEFENSE } else { 4 };
    let mut legal_masks_u64 = vec![0u64; frames_mb * 11];
    for fi in 0..frames_mb {
        let m = if fi < n_def_mb { &mask_def } else { &mask_bg };
        legal_masks_u64[fi * 11..(fi + 1) * 11].copy_from_slice(&m.0);
    }

    let eval_2states = janri_nn::V2SeqEvalMicroBatch {
        batch_seqs: 2,
        max_seq_len: 1,
        seq_lens: vec![1, 1],
        cells_i16: vec![0i16; 2 * c_stride],
        cont_f32: vec![0.0f32; 2 * f_stride],
        alphas_f32: vec![alpha, alpha],
        cond6_f32: vec![0.0f32; 12],
        reward_proj5_f32: Vec::new(),
        legal_masks_u64: [mask_def.0.as_slice(), mask_bg.0.as_slice()].concat(),
        executed_actions: vec![0, 10],
        ora_sp: Vec::new(),
        ora_gl: Vec::new(),
    };

    let mut mb = V2SeqTrainMicroBatch {
        batch_seqs: b_mb,
        max_seq_len: t_mb,
        seq_lens: vec![t_mb as i32; b_mb],
        cells_i16,
        cont_f32: vec![0.0f32; frames_mb * f_stride],
        alphas_f32: vec![alpha; frames_mb],
        cond6_f32: vec![0.0f32; b_mb * 6],
        table_batch_size: 0,
        table_obs_f32: Vec::new(),
        table_cond6_f32: Vec::new(),
        terminal_v5: Vec::new(),
        legal_masks_u64,
        executed_actions: vec![0i64; frames_mb],
        valid_frame_mask: vec![1.0f32; frames_mb],
        actor_active_mask: vec![1.0f32; frames_mb],
        target_g20: Vec::new(),
        ora_sp: Vec::new(),
        ora_gl: Vec::new(),
        aux_wait_targets: Vec::new(),
        aux_own_targets: Vec::new(),
        aux_danger_targets: Vec::new(),
        ending_targets: Vec::new(),
        old_probs: vec![0.0f32; frames_mb * janri_core::NUM_V2_ACTIONS],
        old_log_probs: vec![0.0f32; frames_mb],
        tilde_q_adv684: vec![0.0f32; frames_mb * janri_core::NUM_V2_ACTIONS],
        tilde_residuals: vec![0.0f32; frames_mb],
        beh_corrs: vec![1.0f32; frames_mb],
    };

    let denoms = V2GlobalDenoms {
        w_active: N_EPOCH as f32,
        n_valid_critic: N_EPOCH as f32,
        n_valid_pub_aux: N_EPOCH as f32,
        b_table_samples: 1.0,
    };

    let mut rng = ChaCha8Rng::seed_from_u64(20261223);
    let mut raw_advs = vec![0.0f32; N_EPOCH];
    let mut unrolled_acts = vec![0i64; FRAMES_UNROLLED];
    let mut unrolled_lps = vec![0.0f32; FRAMES_UNROLLED];
    let mut perm_def: Vec<usize> = (0..N_DEFENSE).collect();
    let mut c_indices: Vec<usize> = Vec::with_capacity(N_DEFENSE);
    let bg_plus = pt7d_to_mikiri(4.0);
    let bg_minus = pt7d_to_mikiri(-4.0);
    assert_eq!(N_BG, 57_344);

    let u_a = pt7d_to_mikiri(0.0);
    let u_b = pt7d_to_mikiri(-0.24);
    let u_c_win = pt7d_to_mikiri(6.30);
    let u_c_baiman_dealin = pt7d_to_mikiri(-60.0);
    let q_ev_a = u_a;
    let q_ev_b = u_b;
    let q_ev_c = 0.90 * u_c_win + 0.10 * u_c_baiman_dealin;

    for step in 0..300usize {
        let ev = eng.v2_eval_sequences_no_grad(&eval_2states);
        let p_def_row = &ev.old_probs[0..janri_core::NUM_V2_ACTIONS];
        let p_bg_row = &ev.old_probs[janri_core::NUM_V2_ACTIONS..2 * janri_core::NUM_V2_ACTIONS];

        let pi_d = [p_def_row[0], p_def_row[1], p_def_row[2]];
        let lp_d = [
            pi_d[0].max(1e-30).ln(),
            pi_d[1].max(1e-30).ln(),
            pi_d[2].max(1e-30).ln(),
        ];
        let v_def_pi = pi_d[0] * q_ev_a + pi_d[1] * q_ev_b + pi_d[2] * q_ev_c;

        let pi_b = [p_bg_row[10], p_bg_row[11]];
        let lp_b = [pi_b[0].max(1e-30).ln(), pi_b[1].max(1e-30).ln()];

        // 1) Closed-loop unbiased Cranley-Patterson shifted-QMC on-policy sampling across all `8,192`
        //    South-4 defense frames (every chosen Action C frame realizes individual `+6.30` or `-60.0 pt_7d` Baiman):
        perm_def.shuffle(&mut rng);
        let shift_act: f32 = rng.random();
        c_indices.clear();
        let mut cnt_a = 0usize;
        let mut cnt_b = 0usize;
        for (rank, &fi) in perm_def.iter().enumerate() {
            let u = ((rank as f32) + shift_act) / (N_DEFENSE as f32);
            let chosen = if u < pi_d[0] {
                0usize
            } else if u < pi_d[0] + pi_d[1] {
                1usize
            } else {
                2usize
            };
            unrolled_acts[fi] = chosen as i64;
            unrolled_lps[fi] = lp_d[chosen];
            if chosen == 0 {
                cnt_a += 1;
                raw_advs[fi] = u_a - v_def_pi;
            } else if chosen == 1 {
                cnt_b += 1;
                raw_advs[fi] = u_b - v_def_pi;
            } else {
                c_indices.push(fi);
            }
        }
        let mut cnt_c_win = 0usize;
        let mut cnt_c_baiman = 0usize;
        if !c_indices.is_empty() {
            c_indices.shuffle(&mut rng);
            let shift_c: f32 = rng.random();
            let n_c = c_indices.len() as f32;
            for (r_c, &fi) in c_indices.iter().enumerate() {
                let u_c = ((r_c as f32) + shift_c) / n_c;
                let realized_c = if u_c < 0.10 {
                    cnt_c_baiman += 1;
                    u_c_baiman_dealin
                } else {
                    cnt_c_win += 1;
                    u_c_win
                };
                raw_advs[fi] = realized_c - v_def_pi;
            }
        }

        // 2) `57,344` background frames (`zero-mean`, `\sigma_{bg} = 4.0 pt_7d`)
        let mut cnt_bg = [0usize; 4]; // [act10+, act10-, act11+, act11-]
        for global_fi in N_DEFENSE..N_EPOCH {
            let is_plus = global_fi % 2 == 0;
            raw_advs[global_fi] = if is_plus { bg_plus } else { bg_minus };
            if global_fi < FRAMES_UNROLLED {
                let is_10 = rng.random::<f32>() < pi_b[0];
                let chosen_bg = if is_10 { 10usize } else { 11usize };
                unrolled_acts[global_fi] = chosen_bg as i64;
                unrolled_lps[global_fi] = lp_b[chosen_bg - 10];
                let bi = (if is_10 { 0 } else { 2 }) + (if is_plus { 0 } else { 1 });
                cnt_bg[bi] += 1;
            }
        }

        // 3) Whole-epoch unbiased `N - 1` advantage standardization across all `65,536` active frames (no `mu_ep` subtraction in v3 DR-VRPO)
        let (_mu_ep, sigma_ep, _) = compute_unbiased_epoch_mean_std(&raw_advs);
        if use_cuda {
            mb.executed_actions.copy_from_slice(&unrolled_acts);
            mb.old_log_probs.copy_from_slice(&unrolled_lps);
            for fi in 0..FRAMES_UNROLLED {
                let row = if fi < n_def_mb { p_def_row } else { p_bg_row };
                mb.old_probs
                    [fi * janri_core::NUM_V2_ACTIONS..(fi + 1) * janri_core::NUM_V2_ACTIONS]
                    .copy_from_slice(row);
                mb.tilde_residuals[fi] = raw_advs[fi] / sigma_ep;
            }
        } else {
            // Algebraically exact sufficient-statistic microbatch (`B = 8, T = 1`) for headless CPU CI.
            mb.executed_actions
                .copy_from_slice(&[0, 1, 2, 2, 10, 10, 11, 11]);
            mb.old_log_probs.copy_from_slice(&[
                lp_d[0], lp_d[1], lp_d[2], lp_d[2], lp_b[0], lp_b[0], lp_b[1], lp_b[1],
            ]);
            for fi in 0..8 {
                let row = if fi < 4 { p_def_row } else { p_bg_row };
                mb.old_probs
                    [fi * janri_core::NUM_V2_ACTIONS..(fi + 1) * janri_core::NUM_V2_ACTIONS]
                    .copy_from_slice(row);
            }
            mb.actor_active_mask.copy_from_slice(&[
                cnt_a as f32,
                cnt_b as f32,
                cnt_c_win as f32,
                cnt_c_baiman as f32,
                cnt_bg[0] as f32,
                cnt_bg[1] as f32,
                cnt_bg[2] as f32,
                cnt_bg[3] as f32,
            ]);
            mb.tilde_residuals.copy_from_slice(&[
                (u_a - v_def_pi) / sigma_ep,
                (u_b - v_def_pi) / sigma_ep,
                (u_c_win - v_def_pi) / sigma_ep,
                (u_c_baiman_dealin - v_def_pi) / sigma_ep,
                bg_plus / sigma_ep,
                bg_minus / sigma_ep,
                bg_plus / sigma_ep,
                bg_minus / sigma_ep,
            ]);
        }

        let peak_lr = 0.035f32;
        let min_lr = 0.002f32;
        let lr = if step < 20 {
            peak_lr * ((step + 1) as f32 / 20.0)
        } else if step < 170 {
            peak_lr
        } else {
            let prog = ((step - 170) as f32) / 130.0;
            min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
        };
        let opt_cfg = V2MuonAdamwConfig::vrpo_actor_only(lr);

        eng.v2_zero_grad();
        let _ = eng.v2_accum_seq_microbatch(
            &mb,
            V2TrainMode::ActorOnly,
            denoms,
            1.0 / sigma_ep,
            1.0,
            0.0,
        );
        let _ = eng.v2_step_muon_adamw(&opt_cfg);
    }

    let final_ev = eng.v2_eval_sequences_no_grad(&eval_2states);
    let pf = &final_ev.old_probs[0..janri_core::NUM_V2_ACTIONS];
    let pi_final = [pf[0], pf[1], pf[2]];
    let ln_pi_ab = (pi_final[0] / pi_final[1]).ln();
    let ln_pi_ac = (pi_final[0] / pi_final[2]).ln();

    eprintln!(
        "[qre_fixed_point] converged QRE policy: pi = [{:.4}, {:.4}, {:.4}] | ln(pi(A)/pi(B)) = {:.4} (theory 2.0000) | ln(pi(A)/pi(C)) = {:.4} (theory 2.7500)",
        pi_final[0], pi_final[1], pi_final[2], ln_pi_ab, ln_pi_ac
    );

    assert!(
        pi_final[0] > pi_final[1] && pi_final[0] > pi_final[2],
        "QRE argmax must be Action A (Genbutsu fold), got pi={pi_final:?}"
    );
    assert!(
        (1.92..=2.08).contains(&ln_pi_ab),
        "physical temperature / pt_7d scale check failed: ln(pi(A)/pi(B)) = {ln_pi_ab:.4} not in [1.92, 2.08] (theory 2.00)"
    );
    assert!(
        (2.60..=2.90).contains(&ln_pi_ac),
        "probabilistic -60pt Baiman heavy-tail QRE check failed: ln(pi(A)/pi(C)) = {ln_pi_ac:.4} not in [2.60, 2.90] (theory 2.75)"
    );
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn test_v2_claim_override_vrpo_unbiasedness_and_right_censored_sl_guard() {
    use crate::v2_vrpo::{
        V2SeatKyokuEval, V2TableKyokuEval, compute_whole_table_vrpo_hanchan_targets,
        project_mikiri_scalar_advantage,
    };
    use janri_arena::{V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel};
    use janri_core::{
        KyokuState, MultiRonPolicy, PlayerState, RankWeights, RulesetConfig, V2Action, V2LegalMask,
        V2TileFamily, compute_v2_claim_overridden_seats, v2_action_claim_priority,
    };
    use janri_nn::keep_tensor_fp32_in_bf16_safetensors;
    use janri_shanten::{HandCounts, Tile34};

    // 1. Real `KyokuState` priority & `Atamahane` causal-override / right-censoring verification:
    //    Seat 0 discards `3m` (`Tile34(2)`):
    //    - Seat 1 (shimocha): `45m 123p 456s 11122z` -> can `ChiLow 3m` (prio 1)
    //    - Seat 2 (toimen):   `33m 234p 567s 33344z` -> can `Pon 3m` (prio 2)
    //    - Seat 3 (kamicha):  `12m 789p 789s 55566z` -> Haku (`5z`) yaku tenpai on `3m` -> can `Ron 3m` (prio 3)
    let mut p0 = PlayerState::default();
    p0.hand = HandCounts::from_tenhou_str("39m19p19s12345677z").unwrap();
    p0.last_drawn = Some((Tile34(2), false));
    let mut p1 = PlayerState::default();
    p1.hand = HandCounts::from_tenhou_str("45m124p458s22346z").unwrap();
    let mut p2 = PlayerState::default();
    p2.hand = HandCounts::from_tenhou_str("33m235p568s33467z").unwrap();
    let mut p3 = PlayerState::default();
    p3.hand = HandCounts::from_tenhou_str("12m789p789s55566z").unwrap();

    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25_000; 4],
        Tile34(0),
        [p0, p1, p2, p3],
    );
    ks.live_remaining = 50;
    ks.execute_discard_without_auto_resolve(0, Tile34(2), false, false, Some(true));

    let m1 = ks.legal_v2_actions(1);
    let m2 = ks.legal_v2_actions(2);
    let m3 = ks.legal_v2_actions(3);
    let chi_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::ChiLow);
    let pon_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::Pon);
    let ron_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::Ron);
    assert!(m1.contains(chi_3m) && !m1.is_forced());
    assert!(m2.contains(pon_3m) && !m2.is_forced());
    assert!(m3.contains(ron_3m) && !m3.is_forced());

    let masks: [Option<V2LegalMask>; 4] = [None, Some(m1), Some(m2), Some(m3)];

    // 1a. Seat 2 calls `Pon`, Seat 3 passes `Ron`: Seat 1 (`Chi`-only) must be overridden (`true`),
    //     while Seat 2 (`Pon` winner) and Seat 3 (`Ron` passer) must remain active (`false`)
    let ov_pon = compute_v2_claim_overridden_seats(
        &ks,
        &masks,
        &[0, 0, v2_action_claim_priority(pon_3m), 0],
        false,
    );
    assert_eq!(ov_pon, [false, true, false, false]);

    // 1b. Seat 1 calls `Chi`, Seats 2 & 3 pass: no seat is overridden
    let ov_chi = compute_v2_claim_overridden_seats(
        &ks,
        &masks,
        &[0, v2_action_claim_priority(chi_3m), 0, 0],
        false,
    );
    assert_eq!(ov_chi, [false, false, false, false]);

    // 1c. `Atamahane` upstream vs downstream `Ron`: give Seat 1 `Ron 3m` capability too (`555z`).
    let mut ks_ata = ks.clone();
    ks_ata.rules.multi_ron = MultiRonPolicy::Atamahane;
    ks_ata.players[1].hand = HandCounts::from_tenhou_str("12m123p456s55522z").unwrap();
    let m1_ron = ks_ata.legal_v2_actions(1);
    assert!(m1_ron.contains(ron_3m));
    let masks_ata = [None, Some(m1_ron), Some(m2), Some(m3)];
    // Upstream Seat 1 calls `Ron`: BOTH Seat 2 (`Pon`) and downstream Seat 3 (`Ron`) are overridden.
    let ov_ata_s1 = compute_v2_claim_overridden_seats(&ks_ata, &masks_ata, &[0, 3, 0, 3], false);
    assert_eq!(ov_ata_s1, [false, false, true, true]);
    // Upstream Seat 1 passes `Ron` and downstream Seat 3 calls `Ron`: Seat 1's pass WAS causal (`false`), Seat 2 (`Pon`) is overridden (`true`).
    let ov_ata_s3 = compute_v2_claim_overridden_seats(&ks_ata, &masks_ata, &[0, 0, 0, 3], false);
    assert_eq!(ov_ata_s3, [false, false, true, false]);

    // 2. Algebraic QRE Fixed-Point & Off-Policy `\tilde{\rho}` Isolation on `compute_whole_table_vrpo_hanchan_targets`:
    //    Seat 2 (`Pon` w.p. 0.70, `Pass` w.p. 0.30) vs Seat 1 (`Chi` w.p. 0.60, `Pass` w.p. 0.40).
    let p2 = [0.70f32, 0.30]; // 0 = Pon, 1 = Pass
    let p1 = [0.60f32, 0.40]; // 0 = Chi, 1 = Pass
    let u_pon: [[f32; 4]; 4] = [
        [-0.10, -0.10, 0.10, 0.10],
        [-0.30, 0.00, 0.10, 0.20],
        [0.50, 0.10, -0.30, -0.30],
        [-0.10, 0.00, 0.10, 0.00],
    ];
    let u_chi: [[f32; 4]; 4] = [
        [-0.20, 0.00, 0.10, 0.10],
        [0.45, 0.15, -0.30, -0.30],
        [-0.15, -0.15, 0.10, 0.20],
        [-0.10, 0.00, 0.10, 0.00],
    ];
    let u_pass: [[f32; 4]; 4] = [
        [0.10, 0.00, -0.05, -0.05],
        [-0.05, 0.05, 0.00, 0.00],
        [-0.05, -0.05, 0.05, 0.05],
        [0.00, 0.00, 0.00, 0.00],
    ];
    let mut u_bar_pass = [[0.0f32; 4]; 4];
    let mut u_bar = [[0.0f32; 4]; 4];
    for s in 0..4 {
        for r in 0..4 {
            u_bar_pass[s][r] = p1[0] * u_chi[s][r] + p1[1] * u_pass[s][r];
            u_bar[s][r] = p2[0] * u_pon[s][r] + p2[1] * u_bar_pass[s][r];
        }
    }
    // Converged Dueling `Q_oracle` values under overridden-seat masking:
    // - `V_base^(2) == V_base^(1) == u_bar`
    // - `Q^(2)(Pon) = u_pon`, `Q^(2)(Pass) = u_bar_pass`
    // - `Q^(1)(a1) = u_bar + (U(Pass, a1) - u_bar_pass)` (full conditional advantage)
    let q2_abs = [u_pon, u_bar_pass];
    let mut q1_abs = [[[0.0f32; 4]; 4]; 2];
    for (a1, u_a1) in [u_chi, u_pass].iter().enumerate() {
        for s in 0..4 {
            for r in 0..4 {
                q1_abs[a1][s][r] = u_bar[s][r] + (u_a1[s][r] - u_bar_pass[s][r]);
            }
        }
    }

    let pad5_g = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
        std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
    };
    let _rw = RankWeights::TENHOU;
    let cond = V2RewardCond::TENHOU_ORIGIN;
    let empty_eval = V2SeatKyokuEval {
        v_base_rel: &[],
        q_exec_rel: &[],
        eval_log_probs: &[],
        beh_log_probs: &[],
    };

    // 2a. When Seat 2 chooses `Pon` (`a2 = 0`), Seat 1 has `actor_overridden = true`:
    //     Verify off-policy `delta_ll[Seat 1] = -10.0` & wild `q_exec[Seat 1]` have zero effect on `Y_{k,2}` or `G_before`.
    let tick_pon = [V2TableTickRecord {
        seat_frames: [
            None,
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: true,
            }),
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            None,
        ],
    }];
    let vb1_r = [rotate_abs_g20_to_rel(&pad5_g(u_bar), 1, 4)];
    let vb2_r = [rotate_abs_g20_to_rel(&pad5_g(u_bar), 2, 4)];
    let q2_pon_r = [rotate_abs_g20_to_rel(&pad5_g(q2_abs[0]), 2, 4)];
    let q1_chi_r = [rotate_abs_g20_to_rel(&pad5_g(q1_abs[0]), 1, 4)];
    let wild_q1_r = [[[0.75, -0.25, -0.25, -0.25, 0.0]; 4]];
    let lp2 = [p2[0].ln()];
    let ke_clean = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &tick_pon,
        seat_evals: [
            empty_eval,
            V2SeatKyokuEval {
                v_base_rel: &vb1_r,
                q_exec_rel: &q1_chi_r,
                eval_log_probs: &[-0.5],
                beh_log_probs: &[-0.5],
            },
            V2SeatKyokuEval {
                v_base_rel: &vb2_r,
                q_exec_rel: &q2_pon_r,
                eval_log_probs: &lp2,
                beh_log_probs: &lp2,
            },
            empty_eval,
        ],
    }];
    let ke_drifted = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &tick_pon,
        seat_evals: [
            empty_eval,
            V2SeatKyokuEval {
                v_base_rel: &vb1_r,
                q_exec_rel: &wild_q1_r,
                eval_log_probs: &[-12.0],
                beh_log_probs: &[-0.1],
            },
            V2SeatKyokuEval {
                v_base_rel: &vb2_r,
                q_exec_rel: &q2_pon_r,
                eval_log_probs: &lp2,
                beh_log_probs: &lp2,
            },
            empty_eval,
        ],
    }];
    let out_c = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        pad5_g(u_pon),
        [true; 4],
        &ke_clean,
        0.25,
        1.0,
        0.95,
        4.0,
        true,
    );
    let out_d = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        pad5_g(u_pon),
        [true; 4],
        &ke_drifted,
        0.25,
        1.0,
        0.95,
        4.0,
        true,
    );
    assert_eq!(out_c[0].seat_raw_advantages[1][0], 0.0);
    assert_eq!(out_d[0].seat_raw_advantages[1][0], 0.0);
    assert_eq!(
        out_c[0].seat_target_g20[2][0],
        out_d[0].seat_target_g20[2][0]
    );
    assert_eq!(out_c[0].g_before_tick0_abs, out_d[0].g_before_tick0_abs);

    // 2b. When Seat 2 chooses `Pass` (`a2 = 1`), Seat 1 is not overridden:
    //     Verify Seat 1 receives the FULL un-shrunk conditional advantage `U(Pass, Chi) - u_bar_pass`
    //     (not `0.30 * (U(Pass, Chi) - u_bar_pass)`!), and `g_before == u_bar`
    let tick_pass = [V2TableTickRecord {
        seat_frames: [
            None,
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            Some(V2TickSeatFrameRef {
                frame_idx: 0,
                is_forced: false,
                actor_overridden: false,
            }),
            None,
        ],
    }];
    let q2_pass_r = [rotate_abs_g20_to_rel(&pad5_g(q2_abs[1]), 2, 4)];
    let lp1_chi = [p1[0].ln()];
    let lp2_pass = [p2[1].ln()];
    let ke_pass_chi = [V2TableKyokuEval {
        next_kyoku_table_v_all: None,
        ticks: &tick_pass,
        seat_evals: [
            empty_eval,
            V2SeatKyokuEval {
                v_base_rel: &vb1_r,
                q_exec_rel: &q1_chi_r,
                eval_log_probs: &lp1_chi,
                beh_log_probs: &lp1_chi,
            },
            V2SeatKyokuEval {
                v_base_rel: &vb2_r,
                q_exec_rel: &q2_pass_r,
                eval_log_probs: &lp2_pass,
                beh_log_probs: &lp2_pass,
            },
            empty_eval,
        ],
    }];
    let out_pc = compute_whole_table_vrpo_hanchan_targets(
        4,
        cond,
        pad5_g(u_chi),
        [true; 4],
        &ke_pass_chi,
        0.25,
        1.0,
        0.95,
        4.0,
        false,
    );
    let cond_adv5: [f32; 5] = [
        u_chi[1][0] - u_bar_pass[1][0],
        u_chi[1][1] - u_bar_pass[1][1],
        u_chi[1][2] - u_bar_pass[1][2],
        u_chi[1][3] - u_bar_pass[1][3],
        0.0,
    ];
    let expected_cond_mikiri = project_mikiri_scalar_advantage(cond, 4, &cond_adv5);
    assert!(
        (out_pc[0].seat_raw_advantages[1][0] - expected_cond_mikiri).abs() < 1e-6,
        "Overridden-seat exclusion must preserve full conditional QRE advantage: got {} vs expected {}",
        out_pc[0].seat_raw_advantages[1][0],
        expected_cond_mikiri
    );
    for s in 0..4 {
        for r in 0..4 {
            assert!(
                (out_pc[0].g_before_tick0_abs[s][r] - u_bar[s][r]).abs() < 1e-6,
                "G_before mismatch at ({s},{r}): got {} vs {}",
                out_pc[0].g_before_tick0_abs[s][r],
                u_bar[s][r]
            );
        }
    }

    // 3. Verify `keep_tensor_fp32_in_bf16_safetensors` contract:
    assert!(keep_tensor_fp32_in_bf16_safetensors(
        "ftt.readout.tile.weight",
        &[512, 20]
    ));
    assert!(!keep_tensor_fp32_in_bf16_safetensors(
        "ftt.q_oracle.blocks.0.spatial.qkv.weight",
        &[1536, 512]
    ));
}
