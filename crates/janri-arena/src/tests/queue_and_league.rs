use super::*;

#[test]
fn test_batch_inference_queue_coalescing_and_direct_parity() {
    let engine = make_tiny_v2_engine(101);
    // Generous 15ms micro-batch window so barrier-synchronized threads reliably coalesce.
    let queue = BatchInferenceQueue::new(Arc::clone(&engine), 16, 15_000);
    let direct = BatchClient::direct(Arc::clone(&engine));

    let num_threads = 6usize;
    let barrier = Arc::new(Barrier::new(num_threads));
    let mut handles = Vec::with_capacity(num_threads);

    for t_idx in 0..num_threads {
        let q_client = queue.client();
        let d_client = direct.clone();
        let bar = Arc::clone(&barrier);

        handles.push(thread::spawn(move || {
            let rules = if t_idx % 2 == 0 {
                RulesetConfig::tenhou_hanchan()
            } else {
                RulesetConfig::m_league()
            };
            let gs = GameState::new(rules, 5000 + (t_idx as u64));
            let pub_obs = PublicObs::encode(&gs.kyoku, 0);
            let ora_obs = if t_idx % 3 != 0 {
                Some(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                    &gs.kyoku, 0,
                )))
            } else {
                None
            };
            let mask = gs.kyoku.legal_actions(0);
            let rw = rules.rank_weights;
            let gating = InferenceGatingConfig::default();

            bar.wait();
            let q_out = q_client.infer(&pub_obs, ora_obs.as_ref(), mask, rw, gating);
            let d_out = d_client.infer(&pub_obs, ora_obs.as_ref(), mask, rw, gating);

            for a in 0..NUM_ACTIONS {
                let diff = (q_out.policy_logits[a] - d_out.policy_logits[a]).abs();
                assert!(
                    diff < 1e-6,
                    "thread {t_idx} logit mismatch at action {a}: {diff}"
                );
                if mask.contains(janri_core::Action(a as u8)) {
                    assert!((q_out.masked_log_probs[a] - d_out.masked_log_probs[a]).abs() < 1e-6);
                }
            }
            for r in 0..4 {
                assert!((q_out.v_dp[r] - d_out.v_dp[r]).abs() < 1e-6);
            }
            assert_eq!(q_out.oracle_v_dp.is_some(), d_out.oracle_v_dp.is_some());
            if let (Some(qo), Some(do_)) = (q_out.oracle_v_dp, d_out.oracle_v_dp) {
                for r in 0..4 {
                    assert!((qo[r] - do_[r]).abs() < 1e-6);
                }
            }
        }));
    }

    for h in handles {
        h.join().expect("worker thread panicked");
    }

    assert_eq!(queue.items_processed(), num_threads as u64);
    assert!(
        queue.batches_executed() < (num_threads as u64),
        "expected micro-batch coalescing (< {num_threads} batches), got {}",
        queue.batches_executed()
    );
}

#[test]
fn test_multi_model_batch_queue_and_dynamic_examiner_floor() {
    let e_exam = make_tiny_v2_engine(101);
    let e_init = make_tiny_v2_engine(202);
    let mut league = OpponentLeague::new(
        12,
        SeatAssignmentConfig {
            self_play_seat_prob: 0.50,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.40,
            active_cohort_size: 3,
        },
    );
    league.enable_batch_queue(32, 3_000);
    league.add_examiner_snapshot("offline_examiner", Arc::clone(&e_exam));
    league.add_pinned_snapshot("rnad_init_0", Arc::clone(&e_init));
    for k in 0..8 {
        league.add_snapshot(format!("snap_{k}"), make_tiny_v2_engine(300 + k as u64));
    }
    assert!(league.entries().iter().all(|e| e.client.is_queued()));

    // Push learner's win rate against `offline_examiner` to 0.98 (natural PFSP weight = 0.0025).
    league.restore_entry_stats("offline_examiner", 500, 0.98, 1380.0);

    let mut rng = ChaCha8Rng::seed_from_u64(999);
    league.refresh_epoch_cohort(&mut rng);
    let probs = league.sampling_probabilities();
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    // Examiner (`idx 0`) must receive >= 0.40 floor despite `win_score_ema = 0.98`.
    assert!(
        probs[0] >= 0.40 - 1e-9,
        "examiner_floor_prob=0.40 violated: got {}",
        probs[0]
    );
    // Pinned `rnad_init_0` (`idx 1`) + exactly `active_cohort_size = 3` non-pinned snapshots must be active.
    let active_non_pinned = probs[2..].iter().filter(|&&p| p > 0.0).count();
    assert_eq!(active_non_pinned, 3);

    // Dynamically adjust `examiner_floor_prob` to `0.15` -> floor updates immediately.
    league.set_examiner_floor_prob(0.15);
    let probs_15 = league.sampling_probabilities();
    assert!((probs_15[0] - 0.15).abs() < 1e-9);

    // Concurrent requests across multiple models on the single `MultiModelBatchQueue` coalesce.
    let c0 = league.entries()[0].client.clone();
    let c1 = league.entries()[1].client.clone();
    let game = GameState::new(RulesetConfig::tenhou_hanchan(), 555);
    let obs = PublicObs::encode(&game.kyoku, game.kyoku.oya);
    let mask = game.kyoku.legal_actions(game.kyoku.oya);
    let rw = game.rules.rank_weights;
    let gating = InferenceGatingConfig::default();

    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8 {
        let cli = if tid % 2 == 0 { c0.clone() } else { c1.clone() };
        let b = Arc::clone(&barrier);
        let o = obs.clone();
        handles.push(thread::spawn(move || {
            b.wait();
            cli.infer(&o, None, mask, rw, gating)
        }));
    }
    for h in handles {
        let out = h.join().unwrap();
        assert!((out.v_dp.iter().sum::<f32>()).abs() < 1e-5);
    }
    let mq = league.batch_queue().unwrap();
    assert_eq!(mq.items_processed(), 8);
    assert!(
        mq.batches_executed() < 8,
        "MultiModelBatchQueue should coalesce concurrent multi-model calls, got {} batches for 8 items",
        mq.batches_executed()
    );
}

#[test]
fn test_terminal_v_dp_zero_sum_and_split_tie_rules() {
    // 1. Tenhou InitialSeatOrder: tied scores broken strictly by initial seat 0 > 1 > 2 > 3
    let tenhou = RulesetConfig::tenhou_hanchan();
    let v_ten = compute_terminal_v_dp(&tenhou, [25_000, 25_000, 25_000, 25_000], 0);
    assert_eq!(v_ten[0], [0.75, -0.25, -0.25, -0.25]);
    assert_eq!(v_ten[1], [-0.25, 0.75, -0.25, -0.25]);
    assert_eq!(v_ten[2], [-0.25, -0.25, 0.75, -0.25]);
    assert_eq!(v_ten[3], [-0.25, -0.25, -0.25, 0.75]);

    // 2. M-League SplitRankWeights: 3-way tie for 2nd..4th (`k = 3`, ranks `1..4`)
    let mut ml_no_pt = RulesetConfig::m_league();
    ml_no_pt.point_bonus_per_10k = 0.0;
    let scores_3tie = [40_000, 20_000, 20_000, 20_000];
    let v_ml = compute_terminal_v_dp(&ml_no_pt, scores_3tie, 0);
    let (_, utils) = ml_no_pt.settle_final_game(scores_3tie, 0);

    for seat in 0..4 {
        let sum: f32 = v_ml[seat].iter().sum();
        assert!(
            sum.abs() < 1e-6,
            "terminal_v_dp for seat {seat} must be zero-sum, got {sum}"
        );
        let dot_w: f32 = v_ml[seat]
            .iter()
            .zip(ml_no_pt.rank_weights.0.iter())
            .map(|(&v, &w)| v * w)
            .sum();
        assert!(
            (dot_w - utils[seat]).abs() < 1e-5,
            "dot(w, terminal_v_dp) mismatch for seat {seat}: {dot_w} vs {}",
            utils[seat]
        );
    }

    // 3. 4-way exact tie under SplitRankWeights -> `[0.0; 4]`
    let v_4tie = compute_terminal_v_dp(&ml_no_pt, [25_000; 4], 0);
    for row in &v_4tie {
        for &val in row {
            assert!(val.abs() < 1e-7);
        }
    }
}

#[test]
fn test_self_play_table_coherence_flags_anchor_and_ring_buffer() {
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    for _ in 0..500 {
        let rw = RulesetMixConfig::sample_dirichlet_rank_weights(&mut rng);
        assert!(rw.0[0] >= rw.0[1] && rw.0[1] >= rw.0[2] && rw.0[2] >= rw.0[3]);
        let sum: f32 = rw.0.iter().sum();
        assert!(
            sum.abs() < 1e-5,
            "Dirichlet RankWeights not zero-sum: {sum}"
        );
        let spread = rw.0[0] - rw.0[3];
        assert!(
            (2.5..=6.0).contains(&spread),
            "Dirichlet spread out of [2.5, 6.0]: {spread}"
        );
    }

    let learner_eng = make_tiny_v2_engine(303);
    let anchor_eng = make_tiny_v2_engine(404);
    let learner_queue = BatchInferenceQueue::new(learner_eng, 32, 250);
    let learner_client = learner_queue.client();
    let anchor_client = BatchClient::direct(anchor_eng);

    let sp_cfg = SelfPlayConfig {
        num_games: 6,
        temperature: 1.0,
        collect_oracle_obs: true,
        ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
        exploiter_cond_prob: 0.0,
        base_seed: 9000,
    };

    let (episodes, stats) =
        run_self_play_games(&learner_client, Some(&anchor_client), None, &sp_cfg)
            .expect("self-play execution failed");

    assert_eq!(stats.games_completed, 6);
    assert_eq!(episodes.len(), 24); // 4 learner seats x 6 games when league is None
    assert!(stats.kyokus_completed >= 6);
    assert!(
        stats.micro_followup_steps > 0,
        "expected intra-turn micro-followup steps (MeldDiscard/ReachDiscard/KanSelect) across 6 Hanchans"
    );
    assert!(
        stats.forced_steps > 0,
        "expected forced single-action steps across 6 Hanchans"
    );
    assert_eq!(stats.total_steps, stats.active_steps + stats.forced_steps);
    assert_eq!(stats.learner_rank_counts.iter().sum::<usize>(), 24);

    // Group episodes by `game_id` and assert table-coherent `RankWeights` across all 4 seats.
    let mut by_game: HashMap<u64, Vec<&PlayerEpisode>> = HashMap::new();
    let mut saw_anchor_divergence = false;
    let mut anchor_spot_checks = 0usize;

    for ep in &episodes {
        by_game.entry(ep.game_id).or_default().push(ep);
        assert!(!ep.steps.is_empty());

        for step in &ep.steps {
            assert_eq!(step.game_id, ep.game_id);
            assert_eq!(step.seat, ep.seat);
            assert_eq!(step.rank_weights, ep.rank_weights);
            assert!(step.legal_mask.contains(step.action));
            assert_eq!(step.is_forced, step.legal_mask.is_forced());
            assert!(step.ora_obs.is_some());

            let v_pub_sum: f32 = step.v_public_pred.iter().sum();
            let v_term_sum: f32 = step.terminal_v_dp.iter().sum();
            assert!(v_pub_sum.abs() < 1e-5);
            if let Some(v_ora) = step.v_oracle_pred {
                let v_ora_sum: f32 = v_ora.iter().sum();
                assert!(v_ora_sum.abs() < 1e-5);
            }
            assert!(v_term_sum.abs() < 1e-5);
            assert!((step.terminal_utility - ep.final_utility).abs() < 1e-6);

            if step.is_forced {
                assert_eq!(step.behavior_log_prob, 0.0);
                assert_eq!(step.ref_log_probs[step.action.index()], 0.0);
            } else {
                assert!(step.behavior_log_prob <= 1e-5 && step.behavior_log_prob.is_finite());
                if anchor_spot_checks < 32 {
                    anchor_spot_checks += 1;
                    // Verify `ref_log_probs` matches `anchor_client` rather than `learner_client`.
                    let anchor_out = anchor_client.infer(
                        &step.pub_obs,
                        None,
                        step.legal_mask,
                        step.rank_weights,
                        InferenceGatingConfig::default(),
                    );
                    for act in step.legal_mask.iter() {
                        let i = act.index();
                        assert!(
                            (step.ref_log_probs[i] - anchor_out.masked_log_probs[i]).abs() < 1e-6
                        );
                    }
                }
                if !saw_anchor_divergence
                    && (step.ref_log_probs[step.action.index()] - step.behavior_log_prob).abs()
                        > 1e-3
                {
                    saw_anchor_divergence = true;
                }
            }
        }
    }

    assert!(
        saw_anchor_divergence,
        "ref_log_probs from distinct anchor engine must differ from learner behavior_log_prob"
    );
    assert_eq!(by_game.len(), 6);
    for game_eps in by_game.values() {
        assert_eq!(game_eps.len(), 4);
        let table_rw = game_eps[0].rank_weights;
        let mut util_sum = 0.0_f32;
        for ep in game_eps {
            assert_eq!(
                ep.rank_weights, table_rw,
                "all 4 seats at the same table MUST share identical RankWeights!"
            );
            util_sum += ep.final_utility;
        }
        assert!(
            util_sum.abs() < 1e-4,
            "4-player table utilities must be zero-sum, got {util_sum}"
        );
    }

    // Exercise `TrajectoryRingBuffer` FIFO eviction and exact O(1) step accounting.
    let ring = TrajectoryRingBuffer::with_capacity(10);
    ring.push_episodes(episodes.clone());
    assert_eq!(ring.len_episodes(), 10);
    let expected_kept = &episodes[14..24];
    let expected_total: usize = expected_kept.iter().map(|e| e.steps.len()).sum();
    let expected_active: usize = expected_kept.iter().map(|e| e.active_steps()).sum();
    assert_eq!(ring.total_steps(), expected_total);
    assert_eq!(ring.active_steps(), expected_active);

    let drained = ring.drain_all();
    assert_eq!(drained.len(), 10);
    assert_eq!(drained[0].game_id, expected_kept[0].game_id);
    assert_eq!(drained[0].seat, expected_kept[0].seat);
    assert_eq!(ring.len_episodes(), 0);
    assert_eq!(ring.total_steps(), 0);
    assert_eq!(ring.active_steps(), 0);
}

#[test]
fn test_opponent_league_pfsp_eviction_and_elo_updates() {
    let e0 = make_tiny_v2_engine(10);
    let e1 = make_tiny_v2_engine(20);
    let e2 = make_tiny_v2_engine(30);
    let e3 = make_tiny_v2_engine(40);

    let mut league = OpponentLeague::new(
        2,
        SeatAssignmentConfig {
            self_play_seat_prob: 0.25,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.0,
            active_cohort_size: 0,
        },
    );

    // Empty league -> all 4 seats must be learner.
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let (empty_opps, empty_lrn) = league.sample_table_opponents(&mut rng);
    assert_eq!(empty_opps, [None; 4]);
    assert_eq!(empty_lrn, [true; 4]);

    // Pin `snap_0`, add `snap_1`, then `snap_2` -> `snap_1` evicted while pinned `snap_0` survives.
    league.add_pinned_snapshot("snap_0", Arc::clone(&e0));
    league.add_snapshot("snap_1", Arc::clone(&e1));
    league.add_snapshot("snap_2", Arc::clone(&e2));
    assert_eq!(league.len(), 2);
    assert_eq!(league.entries()[0].id, "snap_0");
    assert_eq!(league.entries()[1].id, "snap_2");

    // Record outcomes where `snap_0` beats learner (tough opponent) and learner beats `snap_2` (easy opponent).
    // Seat 0 = Learner, Seat 1 = snap_0 (idx 0), Seat 2 = snap_2 (idx 1), Seat 3 = Learner
    let opps = [None, Some(0), Some(1), None];
    let is_lrn = [true, false, false, true];
    for _ in 0..8 {
        // snap_0 finishes 1st (rank 0), Learners finish 2nd & 3rd (ranks 1, 2), snap_2 finishes 4th (rank 3)
        league.record_game_outcome(&opps, &is_lrn, [1, 0, 3, 2]);
    }

    let tough = &league.entries()[0];
    let easy = &league.entries()[1];
    assert_eq!(tough.games_played, 8);
    assert_eq!(easy.games_played, 8);
    assert!(
        tough.win_score_ema < 0.5 && easy.win_score_ema > 0.5,
        "tough win_score_ema={} should be < 0.5 < easy win_score_ema={}",
        tough.win_score_ema,
        easy.win_score_ema
    );
    assert!(
        tough.elo > 1500.0 && easy.elo < 1500.0,
        "tough elo={} should exceed 1500 > easy elo={}",
        tough.elo,
        easy.elo
    );
    // Zero-sum Elo conservation across all participants (`learner_elo + tough_elo + easy_elo == 4500.0`).
    let total_elo = league.learner_elo() + tough.elo + easy.elo;
    assert!(
        (total_elo - 4500.0).abs() < 1e-9,
        "4-player pairwise Elo must conserve total rating: {total_elo}"
    );

    // Verify PFSP samples `tough` (`idx 0`) strictly more often than `easy` (`idx 1`).
    let mut counts = [0usize; 2];
    for _ in 0..400 {
        let (sampled_opps, sampled_lrn) = league.sample_table_opponents(&mut rng);
        let lrn_cnt = sampled_lrn.iter().filter(|&&b| b).count();
        assert!(lrn_cnt >= 1, "min_learner_seats=1 violated");
        for s in 0..4 {
            if !sampled_lrn[s] {
                counts[sampled_opps[s].unwrap()] += 1;
            }
        }
    }
    assert!(
        counts[0] > counts[1] * 2,
        "PFSP must prioritize tougher snapshot: tough={} vs easy={}",
        counts[0],
        counts[1]
    );

    // Run end-to-end self-play against the league updating Elo & games_played.
    let learner_client = BatchClient::direct(e3);
    let sp_cfg = SelfPlayConfig {
        num_games: 4,
        temperature: 1.0,
        collect_oracle_obs: false,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        exploiter_cond_prob: 0.25,
        base_seed: 4242,
    };
    let (eps, stats) =
        run_self_play_games_updating_league(&learner_client, None, Some(&mut league), &sp_cfg)
            .unwrap();
    assert_eq!(stats.games_completed, 4);
    assert!(eps.len() >= 4 && eps.len() <= 16);
    assert!(
        league.entries()[0].games_played + league.entries()[1].games_played > 16,
        "league snapshots should record additional games played"
    );
}

#[test]
fn test_table_obs_pre_kyoku_invariance_and_4seat_doubly_zero_sum() {
    use crate::runner::eval_centered_table_values_4seat;
    use janri_core::GameState;
    use janri_obs::{PublicObs, encode_table_obs};

    // 1. Verify `PublicObs.table_obs` remains strictly invariant across mid-kyoku `-1000` Riichi stick deductions
    let rules = RulesetConfig::tenhou_hanchan();
    let mut game = GameState::new(rules, 77_777);
    let pre_obs_0 = PublicObs::encode(&game.kyoku, 0);
    let pre_obs_1 = PublicObs::encode(&game.kyoku, 1);

    // Simulate a mid-kyoku accepted Riichi (`-1000` points, `kyotaku += 1`) while `start_scores` & `start_kyotaku` stay pinned
    game.kyoku.scores[0] -= 1_000;
    game.kyoku.kyotaku += 1;
    game.kyoku.players[0].is_riichi = true;

    let post_obs_0 = PublicObs::encode(&game.kyoku, 0);
    let post_obs_1 = PublicObs::encode(&game.kyoku, 1);

    assert_eq!(
        pre_obs_0.table_obs, post_obs_0.table_obs,
        "table_obs must encode immutable kyoku-entry (start_kyotaku, start_scores) without mid-kyoku -1000 Riichi pollution"
    );
    assert_eq!(pre_obs_1.table_obs, post_obs_1.table_obs);
    // Meanwhile, live mid-kyoku `global` features DO reflect the updated `-1000` score & `+1` kyotaku
    assert_ne!(pre_obs_0.global, post_obs_0.global);

    // 2. Verify `eval_centered_table_values_4seat` enforces exact row AND column zero-sum (`sum_r == 0` AND `sum_s == 0`)
    //    plus exact 4-seat scalar utility zero-sum across all 4 supported rulesets
    let mut v2_w = make_tiny_ftt_v2_engine(8801).export_weights();
    for t_name in ["v2.table_value.fc3.bias", "v2.table_value.fc2.bias"] {
        if let Some(b) = v2_w.get_mut(t_name) {
            for (i, slot) in b.data.iter_mut().enumerate() {
                *slot += ((i as f32) * 0.37).sin() * 0.5;
            }
        }
    }
    let eng = InferenceEngine::new_pure_cpu(v2_w);

    let test_scores = [
        [25_000, 25_000, 25_000, 25_000],
        [38_400, 24_100, 21_500, 15_000],
    ];
    let test_rulesets = [
        RulesetConfig::tenhou_hanchan(),
        RulesetConfig::mahjong_soul_hanchan(),
        RulesetConfig::m_league(),
        RulesetConfig::riichi_dev_openskill(),
    ];

    for rs in test_rulesets {
        let mut quads = Vec::new();
        let mut rws = Vec::new();
        for (idx, sc) in test_scores.into_iter().enumerate() {
            let q: [[f32; janri_obs::TABLE_OBS_DIM]; 4] = std::array::from_fn(|s| {
                encode_table_obs(&rs, (idx as u8) % 2, 2, 1, 1, sc, s as u8)
            });
            quads.push(q);
            rws.push(rs.rank_weights);
        }
        let centered_quads = eval_centered_table_values_4seat(&eng, &quads, &rws);
        let w = rs.rank_weights.0;
        for cq in centered_quads {
            let mut total_table_u = 0.0f32;
            for row in &cq {
                let row_sum: f32 = row.iter().sum();
                assert!(
                    row_sum.abs() < 1e-6,
                    "per-seat rank offset sum must be 0, got {row_sum}"
                );
                total_table_u += w[0] * row[0] + w[1] * row[1] + w[2] * row[2] + w[3] * row[3];
            }
            for r in 0..4 {
                let col_sum = cq[0][r] + cq[1][r] + cq[2][r] + cq[3][r];
                assert!(
                    col_sum.abs() < 1e-6,
                    "4-seat rank-{r} column sum must be 0, got {col_sum}"
                );
            }
            assert!(
                total_table_u.abs() < 1e-6,
                "4-seat total table utility must be strictly zero-sum, got {total_table_u}"
            );
        }
    }
}

#[test]
fn test_v2_multi_engine_ring_pool_presize_and_league_determinism() {
    let learner_eng = make_tiny_ftt_v2_engine(9601);
    let snap_a = make_tiny_ftt_v2_engine(9602);
    let snap_b = make_tiny_ftt_v2_engine(9603);

    let seat_cfg = SeatAssignmentConfig {
        self_play_seat_prob: 0.60,
        pfsp_power: 2.0,
        min_learner_seats: 1,
        examiner_floor_prob: 0.0,
        active_cohort_size: 2,
    };
    let sp_cfg = V2SelfPlayConfig {
        num_games: 8,
        alpha_min: 0.003,
        alpha_max: 0.003,
        fixed_alpha: None,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
        base_seed: 20261226,
        max_concurrent_tables: 4,
    };

    let run_once = || {
        let mut league = OpponentLeague::new(4, seat_cfg);
        league.add_snapshot("snap_a", Arc::clone(&snap_a));
        league.add_snapshot("snap_b", Arc::clone(&snap_b));
        run_v2_self_play_compact_hanchans_updating_league(&learner_eng, Some(&mut league), &sp_cfg)
            .expect("presized league self-play failed")
    };

    let (h1, s1) = run_once();
    let (h2, s2) = run_once();
    assert_eq!(s1.games_completed, 8);
    assert_eq!(s2.games_completed, 8);
    assert_eq!(s1.kyokus_completed, s2.kyokus_completed);
    assert_eq!(s1.total_steps, s2.total_steps);
    assert_eq!(s1.learner_rank_counts, s2.learner_rank_counts);
    assert_eq!(h1.len(), h2.len());
    for (a, b) in h1.iter().zip(h2.iter()) {
        assert_eq!(a.game_id, b.game_id);
        assert_eq!(a.wall_seed, b.wall_seed);
        assert_eq!(a.seat_alphas, b.seat_alphas);
        assert_eq!(a.opp_indices, b.opp_indices);
        assert_eq!(a.is_learner, b.is_learner);
        assert_eq!(a.final_ranks, b.final_ranks);
        assert_eq!(a.final_utilities, b.final_utilities);
        assert_eq!(a.kyokus.len(), b.kyokus.len());
    }
}

#[test]
fn test_v2_sharded_self_play_exact_parity_with_single_shard() {
    let learner_w = make_tiny_ftt_v2_engine(8101)
        .export_weights()
        .strip_oracle_critic();
    let snap_a_w = make_tiny_ftt_v2_engine(8102)
        .export_weights()
        .strip_oracle_critic();
    let snap_b_w = make_tiny_ftt_v2_engine(8103)
        .export_weights()
        .strip_oracle_critic();

    let seat_cfg = SeatAssignmentConfig {
        self_play_seat_prob: 0.55,
        pfsp_power: 2.0,
        min_learner_seats: 1,
        examiner_floor_prob: 0.0,
        active_cohort_size: 2,
    };
    let sp_cfg = V2SelfPlayConfig {
        num_games: 7,
        alpha_min: 0.003,
        alpha_max: 0.003,
        fixed_alpha: None,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
        base_seed: 20261229,
        max_concurrent_tables: 2,
    };

    // 1) Single-shard baseline
    let learner_1 = Arc::new(InferenceEngine::new_pure_cpu(learner_w.clone()));
    let snap_a_1 = Arc::new(InferenceEngine::new_pure_cpu(snap_a_w.clone()));
    let snap_b_1 = Arc::new(InferenceEngine::new_pure_cpu(snap_b_w.clone()));
    let mut league_1 = OpponentLeague::new(4, seat_cfg);
    league_1.add_snapshot("snap_a", Arc::clone(&snap_a_1));
    league_1.add_snapshot("snap_b", Arc::clone(&snap_b_1));
    let shard_1 = [V2RolloutDeviceShard {
        learner_eng: Arc::clone(&learner_1),
        opp_engines: vec![Some(Arc::clone(&snap_a_1)), Some(Arc::clone(&snap_b_1))],
    }];
    let (h1, s1) =
        run_v2_self_play_compact_hanchans_sharded(&shard_1, Some(&mut league_1), &sp_cfg)
            .expect("single-shard V2 self-play failed");

    // 2) 3-shard isolated CPU replicas (mirrors 3 GPUs owning separate RingPools)
    let learner_lg3 = Arc::new(InferenceEngine::new_pure_cpu(learner_w.clone()));
    let snap_a_lg3 = Arc::new(InferenceEngine::new_pure_cpu(snap_a_w.clone()));
    let snap_b_lg3 = Arc::new(InferenceEngine::new_pure_cpu(snap_b_w.clone()));
    let mut league_3 = OpponentLeague::new(4, seat_cfg);
    league_3.add_snapshot("snap_a", Arc::clone(&snap_a_lg3));
    league_3.add_snapshot("snap_b", Arc::clone(&snap_b_lg3));
    let shards_3: Vec<V2RolloutDeviceShard> = (0..3)
        .map(|i| {
            let l = if i == 0 {
                Arc::clone(&learner_lg3)
            } else {
                Arc::new(InferenceEngine::new_pure_cpu(learner_w.clone()))
            };
            let sa = if i == 0 {
                Arc::clone(&snap_a_lg3)
            } else {
                Arc::new(InferenceEngine::new_pure_cpu(snap_a_w.clone()))
            };
            let sb = if i == 0 {
                Arc::clone(&snap_b_lg3)
            } else {
                Arc::new(InferenceEngine::new_pure_cpu(snap_b_w.clone()))
            };
            V2RolloutDeviceShard {
                learner_eng: l,
                opp_engines: vec![Some(sa), Some(sb)],
            }
        })
        .collect();
    let (h3, s3) =
        run_v2_self_play_compact_hanchans_sharded(&shards_3, Some(&mut league_3), &sp_cfg)
            .expect("3-shard V2 self-play failed");

    assert_eq!(s1.games_completed, 7);
    assert_eq!(s3.games_completed, 7);
    assert_eq!(s1.kyokus_completed, s3.kyokus_completed);
    assert_eq!(s1.total_steps, s3.total_steps);
    assert_eq!(s1.learner_rank_counts, s3.learner_rank_counts);
    assert_eq!(h1.len(), h3.len());
    for (a, b) in h1.iter().zip(h3.iter()) {
        assert_eq!(a.game_id, b.game_id);
        assert_eq!(a.wall_seed, b.wall_seed);
        assert_eq!(a.non_forced_actions, b.non_forced_actions);
        assert_eq!(a.beh_log_probs.len(), b.beh_log_probs.len());
        for (&la, &lb) in a.beh_log_probs.iter().zip(b.beh_log_probs.iter()) {
            assert_eq!(la.to_bits(), lb.to_bits());
        }
        assert_eq!(a.final_ranks, b.final_ranks);
        for (&ua, &ub) in a.final_utilities.iter().zip(b.final_utilities.iter()) {
            assert_eq!(ua.to_bits(), ub.to_bits());
        }
    }
    assert_eq!(
        league_1.learner_elo().to_bits(),
        league_3.learner_elo().to_bits()
    );
    for (e1, e3) in league_1.entries().iter().zip(league_3.entries().iter()) {
        assert_eq!(e1.games_played, e3.games_played);
        assert_eq!(e1.win_score_ema.to_bits(), e3.win_score_ema.to_bits());
        assert_eq!(e1.elo.to_bits(), e3.elo.to_bits());
    }

    // 3) 3-shard distributed coordinator + connected loopback WorkerClient
    let cache_dir = unique_arena_test_dir("sharded_dist_v2");
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("sharded_v2_tok".to_string()),
        wire_bf16: true,
        worker_sync_every: 1,
        master_participates: true,
        allow_rollover_overshoot: false,
        ..WorkerCoordinatorConfig::default()
    })
    .expect("bind coordinator");
    let ws_url = format!("ws://{}", coord.local_addr());
    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_cl = Arc::clone(&stop_flag);
    let w_cache = cache_dir.join("w0");
    let w_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: ws_url,
            auth_token: Some("sharded_v2_tok".to_string()),
            worker_name: "sharded-v2-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 2,
            cache_dir: w_cache,
            max_sessions: Some(1),
            stop_flag: stop_cl,
        });
    });

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while coord.connected_workers() < 1 && std::time::Instant::now() < deadline {
        thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(coord.connected_workers(), 1);

    let (hd, sd) = run_v2_self_play_compact_hanchans_distributed_sharded(
        &shards_3,
        Some(&mut league_3),
        &V2SelfPlayConfig {
            base_seed: 20261299,
            ..sp_cfg
        },
        1,
        1,
        Some(&coord),
    )
    .expect("3-shard distributed V2 self-play failed");
    coord.clear_v2_rollout_pool_and_set_idle();
    stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    let _ = w_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);

    assert_eq!(sd.games_completed, 7);
    assert_eq!(hd.len(), 7);
}

#[test]
fn test_v2_mixed_alpha_pfsp_preserves_seat_alphas() {
    use crate::league::OpponentLeague;
    use crate::v2_runner::{V2SelfPlayConfig, run_v2_self_play_compact_hanchans_updating_league};

    let mut learner_w = make_tiny_ftt_v2_engine(9101)
        .export_weights()
        .strip_oracle_critic();
    learner_w.config.v2_eval_alpha = 0.0012;
    let learner_eng = Arc::new(InferenceEngine::new_pure_cpu(learner_w));

    let mut opp_w = make_tiny_ftt_v2_engine(9102)
        .export_weights()
        .strip_oracle_critic();
    opp_w.config.v2_eval_alpha = 0.0024;
    let opp_eng = Arc::new(InferenceEngine::new_pure_cpu(opp_w));

    let mut league = OpponentLeague::new(
        2,
        SeatAssignmentConfig {
            self_play_seat_prob: 0.0,
            pfsp_power: 1.0,
            min_learner_seats: 1,
            examiner_floor_prob: 1.0,
            active_cohort_size: 2,
        },
    );
    league.add_examiner_snapshot("older_alpha_snap", opp_eng);

    let sp_cfg = V2SelfPlayConfig {
        num_games: 4,
        alpha_min: 0.0010,
        alpha_max: 0.0030,
        fixed_alpha: None,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        base_seed: 42_4242,
        max_concurrent_tables: 4,
    };
    let (hanchans, _) =
        run_v2_self_play_compact_hanchans_updating_league(&learner_eng, Some(&mut league), &sp_cfg)
            .expect("mixed-alpha PFSP self-play should succeed");

    let mut saw_learner = false;
    let mut saw_opp = false;
    for hc in &hanchans {
        let mut expected_learner_alpha = None;
        for s in 0..4 {
            if hc.is_learner[s] {
                saw_learner = true;
                let a = hc.seat_alpha(s);
                assert!(
                    (0.0010 - 1e-6..=0.0030 + 1e-6).contains(&a),
                    "learner alpha {a} out of [0.0010, 0.0030]"
                );
                if let Some(prev) = expected_learner_alpha {
                    assert_eq!(prev, a, "all learner seats must share one table alpha");
                }
                expected_learner_alpha = Some(a);
            } else {
                saw_opp = true;
                assert!(
                    (hc.seat_alpha(s) - 0.0024).abs() < 1e-6,
                    "PFSP opponent seat must keep its snapshot v2_eval_alpha=0.0024, got {}",
                    hc.seat_alpha(s)
                );
            }
        }
        let mat = hc.materialize_table_kyoku(0, false, false);
        for (s, seat_ky) in mat.seat_kyokus.iter().enumerate() {
            for fr in &seat_ky.frames {
                assert!(
                    (fr.obs.alpha - hc.seat_alpha(s)).abs() < 1e-6,
                    "materialized frame alpha {} != seat_alpha {}",
                    fr.obs.alpha,
                    hc.seat_alpha(s)
                );
            }
        }
    }
    assert!(
        saw_learner && saw_opp,
        "expected both learner and PFSP seats"
    );
}
