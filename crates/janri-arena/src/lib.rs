//! `janri-arena`: Pure-Rust parallel Rayon self-play arena, dynamic micro-batch
//! inference queue, trajectory ring buffer, PFSP historical opponent league, and
//! 4-seat symmetric duplicate wall evaluator.

pub mod batcher;
pub mod buffer;
pub mod distributed;
pub mod duplicate;
pub mod league;
pub mod mjai_external;
pub mod runner;
pub mod v2_runner;

pub use batcher::{
    BatchClient, BatchInferenceQueue, DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_WAIT_MICROS,
    MultiModelBatchQueue,
};
pub use buffer::{
    PlayerEpisode, StepRecord, TrajectoryRingBuffer, compute_terminal_v_dp,
    compute_terminal_v_dp_with_score_bonus, compute_terminal_v5,
};
pub use distributed::{
    ActiveJobSpec, DISTRIBUTED_PROTOCOL_VERSION, WEIGHT_CHUNK_BYTES, WorkerClientConfig,
    WorkerCoordinator, WorkerCoordinatorConfig, decode_safetensors_xor_delta_gz,
    encode_safetensors_xor_delta_gz, evaluate_duplicate_4seat_distributed, hash_janri_weights,
    run_self_play_games_distributed, run_v2_self_play_compact_hanchans_distributed,
    run_v2_self_play_compact_kyokus_distributed, run_v2_self_play_games_distributed, run_worker,
    sha256_hex, split_safetensors_header_and_data,
};
pub use duplicate::{DuplicateConfig, DuplicateReport, TacticalStats, evaluate_duplicate_4seat};
pub use league::{LeagueEntry, LeagueSamplingSpec, OpponentLeague, SeatAssignmentConfig};
pub use mjai_external::{DuplicateParticipant, ExternalMjaiPool, evaluate_duplicate_mixed};
pub use runner::{
    CompactLearnerStep, CompactSelfPlayGame, RulesetMixConfig, SelfPlayConfig, SelfPlayStats,
    replay_compact_self_play_episodes, run_self_play_games, run_self_play_games_updating_league,
    sample_policy_action,
};
pub use v2_runner::{
    CompactV2SelfPlayGame, MAX_CONCURRENT_V2_SELF_PLAY_TABLES, MaterializedV2TableKyoku,
    V2_CRITIC_REPLAY_MAGIC, V2CompactHanchanReplay, V2CompactSeatKyoku, V2CompactTableKyoku,
    V2FrameRecord, V2KyokuRecord, V2PlayerEpisode, V2SelfPlayConfig, V2TableTickRecord,
    V2TickSeatFrameRef, aggregate_v2_compact_hanchans_stats, apply_stepper_tick_actions,
    classify_v2_kyoku_ending, extract_v2_aux_targets, generate_v1_teacher_distill_episodes,
    map_v1_teacher_probs_to_v2_684, permute_aux_tile3_s3, permute_oracle_obs_s3,
    permute_v2_entity_obs_s3, read_v2_critic_replay_stream, rotate_abs_g20_to_rel,
    rotate_rel_g20_to_abs, run_v2_self_play_compact_hanchans_updating_league,
    run_v2_self_play_compact_kyokus_updating_league, run_v2_self_play_games_updating_league,
    sample_v2_policy_action, write_v2_critic_replay_stream,
};

#[cfg(test)]
mod tests {
    use super::*;
    use janri_core::{GameState, NUM_ACTIONS, RulesetConfig};
    use janri_nn::{
        InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    };
    use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use std::collections::HashMap;
    use std::sync::{Arc, Barrier};
    use std::thread;

    fn make_tiny_v2_engine(seed: u64) -> Arc<InferenceEngine> {
        let d = ModelConfig::tiny_smoke(ModelGeneration::V1).d_model;
        let mut weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed);
        for name in ["policy.discard_fc2.weight", "policy.special_fc2.weight"] {
            if let Some(pt) = weights.get_mut(name) {
                for (k, v) in pt.data.iter_mut().enumerate() {
                    *v = (((k as f32) + (seed as f32)) * 0.071).sin() * 0.25;
                }
            }
        }
        // Wire neuron 0 along the residual path to avoid breaking pairs/triplets (`spatial` ch 1)
        // so closed hands rapidly reach tenpai (`Reach` -> forced tsumogiri) in tiny smoke games!
        if let Some(sp_proj) = weights.get_mut("stem.spatial_proj.weight") {
            sp_proj.data[1] = -4.0;
            sp_proj.data[89] = 2.0;
        }
        if let Some(dfc1) = weights.get_mut("policy.discard_fc1.weight") {
            dfc1.data[0] = 2.5;
            let _ = d;
        }
        if let Some(dfc2) = weights.get_mut("policy.discard_fc2.weight") {
            dfc2.data[0] = 2.5;
        }
        if let Some(sp_bias) = weights.get_mut("policy.special_fc2.bias") {
            sp_bias.data[0] = 6.0; // 37: Reach
            sp_bias.data[6] = 6.0; // 43: Hora
            sp_bias.data[8] = 2.2; // 45: Pass
        }
        Arc::new(InferenceEngine::new_pure_cpu(weights))
    }

    fn make_tiny_ftt_v2_engine(seed: u64) -> Arc<InferenceEngine> {
        let mut weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed);
        if let Some(tb) = weights.get_mut("v2.head.tile_bias") {
            // Boost Ron/Tsumo & Riichi priors slightly so tiny smoke games settle briskly with rich action coverage
            for f in [4usize, 5, 6, 7] {
                tb.data[f] = 1.2;
            }
            for f in [18usize, 19] {
                tb.data[f] = 3.5;
            }
        }
        Arc::new(InferenceEngine::new_pure_cpu(weights))
    }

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
                        assert!(
                            (q_out.masked_log_probs[a] - d_out.masked_log_probs[a]).abs() < 1e-6
                        );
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
                        // Verify `ref_log_probs` matches `anchor_client` rather than `learner_client`!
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
                                (step.ref_log_probs[i] - anchor_out.masked_log_probs[i]).abs()
                                    < 1e-6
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

        // Empty league -> all 4 seats MUST be learner.
        let mut rng = ChaCha8Rng::seed_from_u64(123);
        let (empty_opps, empty_lrn) = league.sample_table_opponents(&mut rng);
        assert_eq!(empty_opps, [None; 4]);
        assert_eq!(empty_lrn, [true; 4]);

        // Pin `snap_0`, add `snap_1`, then `snap_2` -> `snap_1` evicted while pinned `snap_0` survives!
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
    fn test_duplicate_4seat_exact_zero_bias_self_symmetry() {
        let engine = make_tiny_v2_engine(777);
        let cand_queue = BatchInferenceQueue::new(Arc::clone(&engine), 32, 250);
        let candidate = cand_queue.client();
        let baseline = BatchClient::direct(Arc::clone(&engine));

        for ruleset in [RulesetConfig::tenhou_hanchan(), RulesetConfig::m_league()] {
            let cfg = DuplicateConfig {
                num_wall_sets: 2, // 8 full Hanchan games per ruleset
                ruleset,
                base_seed: 123_456,
                gating: InferenceGatingConfig::default(),
                ..DuplicateConfig::default()
            };
            let report = evaluate_duplicate_4seat(&candidate, &baseline, &cfg);

            assert_eq!(report.num_wall_sets, 2);
            assert_eq!(report.total_games, 8);
            assert!(
                report.mean_utility.abs() < 1e-6,
                "self-play duplicate mean_utility must be 0.0, got {}",
                report.mean_utility
            );
            assert!(
                (report.mean_rank - 2.5).abs() < 1e-6,
                "self-play duplicate mean_rank must be 2.50, got {}",
                report.mean_rank
            );
            assert!(
                report.paired_se_utility < 1e-6,
                "self-play duplicate paired_se_utility must be 0.0, got {}",
                report.paired_se_utility
            );
            assert!(
                report.paired_se_rank < 1e-6,
                "self-play duplicate paired_se_rank must be 0.0, got {}",
                report.paired_se_rank
            );
            for &rate in &report.rank_rates {
                assert!((rate - 0.25).abs() < 1e-9);
            }
            assert!(report.tenhou_7dan_pt_ev.abs() < 1e-9);
            assert!(report.aivat_utility.is_finite());
            assert!(report.aivat_tenhou_7dan_pt_ev.is_finite());
            assert!(report.majsoul_pt_ev.abs() < 1e-9);
            assert!(report.paired_se_majsoul_pt < 1e-9);
            assert!(report.m_league_pt_ev.abs() < 1e-9);
            let ms_sum: f32 = janri_core::RankWeights::MAHJONG_SOUL.0.iter().sum();
            assert!(ms_sum.abs() < 1e-6, "MAHJONG_SOUL weights must be zero-sum");

            // In exact 4-seat self-symmetry (`candidate == baseline`), Anchor (`x3` seats = 24 seat-games)
            // sees every single seat trajectory identically 3 times as Challenger (`x1` seat = 8 seat-games),
            // so all tactical rates and averages MUST match to floating-point precision!
            let cs = &report.challenger_stats;
            let as_ = &report.anchor_stats;
            assert_eq!(cs.games, 8);
            assert_eq!(as_.games, 24);
            assert_eq!(cs.rounds * 3, as_.rounds);
            assert_eq!(cs.dealer_rounds * 3, as_.dealer_rounds);
            assert!((cs.win_rate - as_.win_rate).abs() < 1e-12);
            assert!((cs.deal_in_rate - as_.deal_in_rate).abs() < 1e-12);
            assert!((cs.call_rate - as_.call_rate).abs() < 1e-12);
            assert!((cs.riichi_rate - as_.riichi_rate).abs() < 1e-12);
            assert!((cs.ryukyoku_rate - as_.ryukyoku_rate).abs() < 1e-12);
            assert!((cs.avg_win_score - as_.avg_win_score).abs() < 1e-9);
            assert!((cs.avg_deal_in_score - as_.avg_deal_in_score).abs() < 1e-9);
            assert!((cs.avg_game_delta_score).abs() < 1e-9);
            assert!((as_.avg_game_delta_score).abs() < 1e-9);

            let md = report.render_markdown_details("challenger", "anchor", "test-ruleset");
            assert!(md.contains("<details>") && md.contains("</details>"));
            assert!(md.contains("Win rate") && md.contains("South-4 1st dealer call"));
        }

        // Distinct candidate vs baseline must be 100% deterministic across repeated evaluations.
        let other_client = BatchClient::direct(make_tiny_v2_engine(888));
        let diff_cfg = DuplicateConfig {
            num_wall_sets: 2,
            ruleset: RulesetConfig::tenhou_hanchan(),
            base_seed: 999,
            gating: InferenceGatingConfig::default(),
            ..DuplicateConfig::default()
        };
        let rep1 = evaluate_duplicate_4seat(&candidate, &other_client, &diff_cfg);
        let rep2 = evaluate_duplicate_4seat(&candidate, &other_client, &diff_cfg);
        assert_eq!(rep1, rep2);
        assert!(
            rep1.ci95_utility.0 <= rep1.mean_utility && rep1.mean_utility <= rep1.ci95_utility.1
        );
        assert!((rep1.rank_rates.iter().sum::<f64>() - 1.0).abs() < 1e-9);

        // Verify `challenger_search` (`search_trigger_rate > 0`) and `anchor_zero_cond = true` modes!
        let search_cfg = janri_search::SearchConfig {
            sampler: janri_search::BeliefSamplerConfig {
                num_worlds: 4,
                gibbs_sweeps: 1,
                ..janri_search::BeliefSamplerConfig::default()
            },
            horizon_decisions: 4,
            top_k_candidates: 2,
            ..janri_search::SearchConfig::default()
        };
        let search_dup_cfg = DuplicateConfig {
            num_wall_sets: 1,
            ruleset: RulesetConfig::m_league(),
            base_seed: 2026_1212,
            gating: InferenceGatingConfig::default(),
            challenger_search: Some(search_cfg),
            anchor_zero_cond: true,
            ..DuplicateConfig::default()
        };
        let rep_search = evaluate_duplicate_4seat(&candidate, &baseline, &search_dup_cfg);
        assert!(rep_search.anchor_zero_cond);
        assert!(rep_search.challenger_non_forced_decisions > 0);
        assert!(
            rep_search.challenger_search_triggered_decisions > 0
                && rep_search.search_trigger_rate > 0.0
                && rep_search.search_trigger_rate <= 1.0,
            "selective search must record empirical trigger rate in (0, 1], got {}",
            rep_search.search_trigger_rate
        );
        let md_search =
            rep_search.render_markdown_details("v2_soup+search", "v2_soup(Δw=0)", "m-league");
        assert!(md_search.contains("Search Trigger Rate"));
        assert!(md_search.contains("anchor_zero_cond = true"));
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

        // Push learner's win rate against `offline_examiner` to 0.98 (natural PFSP weight = 0.0025!).
        league.restore_entry_stats("offline_examiner", 500, 0.98, 1380.0);

        let mut rng = ChaCha8Rng::seed_from_u64(999);
        league.refresh_epoch_cohort(&mut rng);
        let probs = league.sampling_probabilities();
        assert!((probs.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // Examiner (`idx 0`) MUST receive >= 0.40 floor despite `win_score_ema = 0.98`!
        assert!(
            probs[0] >= 0.40 - 1e-9,
            "examiner_floor_prob=0.40 violated: got {}",
            probs[0]
        );
        // Pinned `rnad_init_0` (`idx 1`) + exactly `active_cohort_size = 3` non-pinned snapshots must be active!
        let active_non_pinned = probs[2..].iter().filter(|&&p| p > 0.0).count();
        assert_eq!(active_non_pinned, 3);

        // Dynamically adjust `examiner_floor_prob` to `0.15` -> floor updates immediately!
        league.set_examiner_floor_prob(0.15);
        let probs_15 = league.sampling_probabilities();
        assert!((probs_15[0] - 0.15).abs() < 1e-9);

        // Concurrent requests across multiple models on the single `MultiModelBatchQueue` coalesce!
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

    fn unique_arena_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janri_arena_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_sha256_nist_vectors_and_compact_self_play_worker_bit_parity() {
        // 1. Verify pure-Rust FIPS 180-4 SHA-256 against official NIST test vectors.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        let cache_dir = unique_arena_test_dir("worker_parity_cache");

        // 2. Bind pure-Worker Coordinator (`master_participates: false`, lossless `FP32` wire dtype)
        //    so 100% of games execute on the remote WebSocket Worker and reconstruct via `CompactSelfPlayGame`!
        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: Some("parity_secret_token".to_string()),
            wire_bf16: false,
            master_participates: false,
            allow_rollover_overshoot: false,
            ..WorkerCoordinatorConfig::default()
        })
        .expect("failed to bind loopback WorkerCoordinator");
        let ws_url = format!("ws://{}", coord.local_addr());

        // Verify unauthorized Worker token is rejected immediately.
        let bad_res = run_worker(WorkerClientConfig {
            connect_url: ws_url.clone(),
            auth_token: Some("wrong_token".to_string()),
            worker_name: "bad-worker".to_string(),
            num_envs: 2,
            cache_dir: cache_dir.join("bad"),
            max_sessions: Some(1),
            ..WorkerClientConfig::default()
        });
        assert!(
            bad_res.is_err(),
            "expected wrong worker token to be rejected"
        );

        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop_flag);
        let worker_cache = cache_dir.join("good");
        let worker_url = ws_url.clone();
        let worker_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: worker_url,
                auth_token: Some("parity_secret_token".to_string()),
                worker_name: "loopback-cpu-worker".to_string(),
                use_cuda: false,
                cuda_device: 0,
                use_bf16: false,
                num_envs: 4,
                cache_dir: worker_cache,
                max_sessions: Some(1),
                stop_flag: worker_stop,
            });
        });

        let learner_eng = make_tiny_v2_engine(8101);
        let magnet_eng = make_tiny_v2_engine(8102);
        let snap_a = make_tiny_v2_engine(8103);
        let snap_b = make_tiny_v2_engine(8104);

        let seat_cfg = SeatAssignmentConfig {
            self_play_seat_prob: 0.50,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.25,
            active_cohort_size: 2,
        };

        let mut dist_league = OpponentLeague::new(8, seat_cfg);
        dist_league.add_examiner_snapshot("init_exam", Arc::clone(&snap_a));
        dist_league.add_snapshot("hist_1", Arc::clone(&snap_b));

        let mut local_league = OpponentLeague::new(8, seat_cfg);
        local_league.add_examiner_snapshot("init_exam", Arc::clone(&snap_a));
        local_league.add_snapshot("hist_1", Arc::clone(&snap_b));

        let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
        let magnet_cli = BatchClient::direct(Arc::clone(&magnet_eng));

        let sp_cfg = SelfPlayConfig {
            num_games: 4,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            exploiter_cond_prob: 0.25,
            base_seed: 77_000,
        };

        let (mut dist_eps, dist_stats) = run_self_play_games_distributed(
            &learner_cli,
            Some(&magnet_cli),
            Some(&mut dist_league),
            &sp_cfg,
            1,
            1,
            Some(&coord),
        )
        .expect("distributed self-play failed");

        let (mut local_eps, local_stats) = run_self_play_games_updating_league(
            &learner_cli,
            Some(&magnet_cli),
            Some(&mut local_league),
            &sp_cfg,
        )
        .expect("local self-play failed");

        stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = worker_handle.join();

        // Verify disk cache populated immutable snapshots (`magnet`, `init_exam`, `hist_1` = 3 files)
        // and did NOT persist transient `learner` weights to disk!
        let cached_files: Vec<_> = std::fs::read_dir(cache_dir.join("good"))
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("gz"))
            .collect();
        assert_eq!(
            cached_files.len(),
            3,
            "expected exactly 3 immutable models cached on Worker disk (magnet + 2 league snapshots)"
        );

        assert_eq!(dist_stats.games_completed, local_stats.games_completed);
        assert_eq!(dist_stats.kyokus_completed, local_stats.kyokus_completed);
        assert_eq!(dist_stats.total_steps, local_stats.total_steps);
        assert_eq!(dist_stats.active_steps, local_stats.active_steps);
        assert_eq!(dist_stats.forced_steps, local_stats.forced_steps);
        assert_eq!(
            dist_stats.micro_followup_steps,
            local_stats.micro_followup_steps
        );
        assert_eq!(
            dist_stats.learner_rank_counts,
            local_stats.learner_rank_counts
        );
        assert!((dist_league.learner_elo() - local_league.learner_elo()).abs() < 1e-9);

        dist_eps.sort_by_key(|e| (e.game_id, e.seat));
        local_eps.sort_by_key(|e| (e.game_id, e.seat));
        assert_eq!(dist_eps.len(), local_eps.len());

        for (de, le) in dist_eps.iter().zip(local_eps.iter()) {
            assert_eq!(de.game_id, le.game_id);
            assert_eq!(de.seat, le.seat);
            assert_eq!(de.rank_weights, le.rank_weights);
            assert_eq!(de.final_rank, le.final_rank);
            assert_eq!(de.final_utility.to_bits(), le.final_utility.to_bits());
            assert_eq!(de.steps.len(), le.steps.len());

            for (ds, ls) in de.steps.iter().zip(le.steps.iter()) {
                assert_eq!(ds.kyoku_seq, ls.kyoku_seq);
                assert_eq!(ds.is_micro_followup, ls.is_micro_followup);
                assert_eq!(ds.is_forced, ls.is_forced);
                assert_eq!(ds.legal_mask, ls.legal_mask);
                assert_eq!(ds.action, ls.action);
                assert_eq!(ds.pub_obs.event_len, ls.pub_obs.event_len);
                assert_eq!(ds.pub_obs.events, ls.pub_obs.events);
                for (&x, &y) in ds.pub_obs.spatial.iter().zip(ls.pub_obs.spatial.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for (&x, &y) in ds.pub_obs.global.iter().zip(ls.pub_obs.global.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for (&x, &y) in ds
                    .pub_obs
                    .v2_spatial
                    .iter()
                    .zip(ls.pub_obs.v2_spatial.iter())
                {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for (&x, &y) in ds.pub_obs.v2_global.iter().zip(ls.pub_obs.v2_global.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for (&x, &y) in ds.pub_obs.table_obs.iter().zip(ls.pub_obs.table_obs.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                assert_eq!(ds.ora_obs.is_some(), ls.ora_obs.is_some());
                if let (Some(do_obs), Some(lo_obs)) = (&ds.ora_obs, &ls.ora_obs) {
                    for (&x, &y) in do_obs.spatial.iter().zip(lo_obs.spatial.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                    for (&x, &y) in do_obs.global.iter().zip(lo_obs.global.iter()) {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
                #[inline]
                fn assert_nn_f32_parity(a: f32, b: f32, label: &str) {
                    #[cfg(not(feature = "libtorch"))]
                    assert_eq!(a.to_bits(), b.to_bits(), "{label} bit mismatch");
                    #[cfg(feature = "libtorch")]
                    assert!(
                        a.to_bits() == b.to_bits() || (a - b).abs() < 1e-4,
                        "{label} MKL batch-tile tolerance exceeded: left={a}, right={b}"
                    );
                }

                assert_nn_f32_parity(
                    ds.behavior_log_prob,
                    ls.behavior_log_prob,
                    "behavior_log_prob",
                );
                for a in 0..NUM_ACTIONS {
                    assert_nn_f32_parity(ds.ref_log_probs[a], ls.ref_log_probs[a], "ref_log_probs");
                }
                for r in 0..4 {
                    assert_nn_f32_parity(ds.v_public_pred[r], ls.v_public_pred[r], "v_public_pred");
                    assert_eq!(ds.terminal_v_dp[r].to_bits(), ls.terminal_v_dp[r].to_bits());
                }
                assert_eq!(ds.v_oracle_pred.is_some(), ls.v_oracle_pred.is_some());
                if let (Some(dv), Some(lv)) = (ds.v_oracle_pred, ls.v_oracle_pred) {
                    for r in 0..4 {
                        assert_nn_f32_parity(dv[r], lv[r], "v_oracle_pred");
                    }
                }
                assert_eq!(
                    ds.post_kyoku_table_v_dp.is_some(),
                    ls.post_kyoku_table_v_dp.is_some()
                );
                if let (Some(dt), Some(lt)) = (ds.post_kyoku_table_v_dp, ls.post_kyoku_table_v_dp) {
                    for r in 0..4 {
                        assert_nn_f32_parity(dt[r], lt[r], "post_kyoku_table_v_dp");
                    }
                }
                assert_eq!(ds.kyoku_net_delta.to_bits(), ls.kyoku_net_delta.to_bits());
                assert_eq!(ds.terminal_utility.to_bits(), ls.terminal_utility.to_bits());
            }
        }

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_distributed_hot_plug_mid_run_unplug_and_duplicate_parity() {
        let cache_dir = unique_arena_test_dir("hotplug_unplug");
        let coord = Arc::new(
            WorkerCoordinator::bind(WorkerCoordinatorConfig {
                listen_addr: "127.0.0.1:0".to_string(),
                auth_token: None,
                wire_bf16: false,
                master_participates: false,
                ..WorkerCoordinatorConfig::default()
            })
            .expect("failed to bind coordinator"),
        );
        let ws_url = format!("ws://{}", coord.local_addr());

        let cand_eng = make_tiny_v2_engine(9101);
        let base_eng = make_tiny_v2_engine(9102);
        let cand_cli = BatchClient::direct(Arc::clone(&cand_eng));
        let base_cli = BatchClient::direct(Arc::clone(&base_eng));

        let dup_cfg = DuplicateConfig {
            num_wall_sets: 6,
            ruleset: RulesetConfig::mahjong_soul_hanchan(),
            base_seed: 2026_9999,
            gating: InferenceGatingConfig::default(),
            ..DuplicateConfig::default()
        };

        // Spawn a background orchestrator that hot-plugs Worker A mid-run, abruptly unplugs Worker A
        // mid-flight so its active leases must be requeued, and hot-plugs Worker B to finish all 6 wall sets!
        let coord_for_orch = Arc::clone(&coord);
        let url_a = ws_url.clone();
        let url_b = ws_url.clone();
        let cache_a = cache_dir.join("worker_a");
        let cache_b = cache_dir.join("worker_b");

        let orch = thread::spawn(move || {
            // Delay 35ms so `evaluate_duplicate_4seat_distributed` starts with 0 connected Workers (hot-plug!)
            thread::sleep(std::time::Duration::from_millis(35));
            let stop_a = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_a_cl = Arc::clone(&stop_a);
            let h_a = thread::spawn(move || {
                let _ = run_worker(WorkerClientConfig {
                    connect_url: url_a,
                    worker_name: "worker-A-transient".to_string(),
                    num_envs: 2,
                    cache_dir: cache_a,
                    max_sessions: Some(1),
                    stop_flag: stop_a_cl,
                    ..WorkerClientConfig::default()
                });
            });

            // Wait until Worker A connects, then abruptly hot-unplug it mid-job!
            let t0 = std::time::Instant::now();
            while coord_for_orch.connected_workers() == 0
                && t0.elapsed() < std::time::Duration::from_secs(5)
            {
                thread::sleep(std::time::Duration::from_millis(10));
            }
            thread::sleep(std::time::Duration::from_millis(45));
            stop_a.store(true, std::sync::atomic::Ordering::SeqCst);
            let _ = h_a.join();

            // Hot-plug Worker B to pick up all remaining & requeued wall-set leases!
            let stop_b = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let stop_b_cl = Arc::clone(&stop_b);
            let h_b = thread::spawn(move || {
                let _ = run_worker(WorkerClientConfig {
                    connect_url: url_b,
                    worker_name: "worker-B-survivor".to_string(),
                    num_envs: 8,
                    cache_dir: cache_b,
                    max_sessions: Some(1),
                    stop_flag: stop_b_cl,
                    ..WorkerClientConfig::default()
                });
            });
            (stop_b, h_b)
        });

        let dist_rep =
            evaluate_duplicate_4seat_distributed(&cand_cli, &base_cli, &dup_cfg, Some(&coord));
        let (stop_b, h_b) = orch.join().unwrap();

        // Also test multi-epoch self-play across a generation bump (`generation_id = 1 -> 2`) on live Worker B!
        let sp_cfg = SelfPlayConfig {
            num_games: 3,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            exploiter_cond_prob: 0.0,
            base_seed: 88_100,
        };
        let (_, sp_ep1) = run_self_play_games_distributed(
            &cand_cli,
            Some(&base_cli),
            None,
            &sp_cfg,
            1,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(sp_ep1.games_completed, 3);

        let sp_cfg2 = SelfPlayConfig {
            base_seed: 88_200,
            ..sp_cfg
        };
        // Normal `lag <= 1` epoch advance (`epoch_rev = 2, generation_id = 1`)
        let (_, sp_ep2) = run_self_play_games_distributed(
            &cand_cli,
            Some(&base_cli),
            None,
            &sp_cfg2,
            2,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(sp_ep2.games_completed, 3);

        let sp_cfg3 = SelfPlayConfig {
            base_seed: 88_300,
            ..sp_cfg
        };
        // Magnet / Warmup generation boundary bump (`epoch_rev = 3, generation_id = 2`)
        let (eps3, sp_ep3) = run_self_play_games_distributed(
            &cand_cli,
            Some(&base_cli),
            None,
            &sp_cfg3,
            3,
            2,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(sp_ep3.games_completed, 3);
        // Every episode returned after `generation_id = 2` bump MUST originate strictly from `epoch_rev == 3` (`88_300..88_400`, zero `88_1xx` or `88_2xx` leaks)!
        for ep in &eps3 {
            assert!(
                (88_300..88_400).contains(&ep.game_id),
                "stale generation rollover game_id={} leaked across generation_id bump!",
                ep.game_id
            );
        }

        stop_b.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = h_b.join();

        // Compare `dist_rep` against single-node `evaluate_duplicate_4seat` -> MUST be 100% identical!
        let local_rep = evaluate_duplicate_4seat(&cand_cli, &base_cli, &dup_cfg);
        assert_eq!(dist_rep.total_games, 24);
        assert_eq!(
            dist_rep.challenger_stats.rank_counts,
            local_rep.challenger_stats.rank_counts
        );
        let aivat_tol = if cfg!(feature = "libtorch") {
            1e-5
        } else {
            1e-12
        };
        assert!((dist_rep.mean_utility - local_rep.mean_utility).abs() < 1e-12);
        assert!((dist_rep.aivat_utility - local_rep.aivat_utility).abs() < aivat_tol);
        assert!(
            (dist_rep.paired_se_aivat_utility - local_rep.paired_se_aivat_utility).abs()
                < aivat_tol
        );
        assert_eq!(
            dist_rep.challenger_stats.rounds,
            local_rep.challenger_stats.rounds
        );
        assert!(
            (dist_rep.challenger_stats.win_rate - local_rep.challenger_stats.win_rate).abs()
                < 1e-12
        );
        assert!(
            (dist_rep.challenger_stats.deal_in_rate - local_rep.challenger_stats.deal_in_rate)
                .abs()
                < 1e-12
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_bf16_xor_byte_plane_delta_lossless_with_shuffled_header_and_compression() {
        use janri_nn::SafetensorsDtype;

        let base_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 4242);
        let mut next_w = base_w.clone();
        // Apply realistic small RL parameter updates (~5e-4) so BF16 exponents mostly match.
        for (t_idx, pt) in next_w.tensors.iter_mut().enumerate() {
            for (i, val) in pt.data.iter_mut().enumerate() {
                let delta = (((t_idx * 31 + i) as f32) * 0.137).sin() * 5e-4;
                *val += delta;
            }
        }

        let base_bytes = base_w
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .expect("serialize base BF16");
        let next_bytes = next_w
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .expect("serialize next BF16");

        // Construct a synthetic `.safetensors` buffer for `base_w` with a deliberately altered
        // JSON header length and reordered metadata keys (simulating arbitrary `HashMap` key order)
        // while keeping the exact same 16-bit tensor data section.
        let (orig_base_hdr, base_data) =
            split_safetensors_header_and_data(&base_bytes).expect("split base");
        let (next_hdr, next_data) =
            split_safetensors_header_and_data(&next_bytes).expect("split next");
        assert_eq!(base_data.len(), next_data.len());

        let orig_json = std::str::from_utf8(&orig_base_hdr[8..]).unwrap();
        // Pad valid JSON header with extra trailing spaces (changing header byte length & bytes!)
        let padded_json = format!("{orig_json}        ");
        let mut shuffled_hdr_base_bytes =
            Vec::with_capacity(8 + padded_json.len() + base_data.len());
        shuffled_hdr_base_bytes.extend_from_slice(&(padded_json.len() as u64).to_le_bytes());
        shuffled_hdr_base_bytes.extend_from_slice(padded_json.as_bytes());
        shuffled_hdr_base_bytes.extend_from_slice(base_data);
        assert_ne!(
            shuffled_hdr_base_bytes.len(),
            next_bytes.len(),
            "header lengths must differ to verify header-order independence"
        );
        assert_ne!(&shuffled_hdr_base_bytes[..8], &next_hdr[..8]);

        let delta_gz =
            encode_safetensors_xor_delta_gz("base_v2_ep261", &shuffled_hdr_base_bytes, &next_bytes)
                .expect("encode XOR delta failed");

        // Compare compressed XOR byte-plane delta size against full compressed `.safetensors`
        let full_gz = {
            use flate2::Compression;
            use flate2::write::GzEncoder;
            use std::io::Write;
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            enc.write_all(&next_bytes).unwrap();
            enc.finish().unwrap()
        };
        assert!(
            delta_gz.len() * 2 < full_gz.len(),
            "expected BF16 High/Low Byte-Plane XOR delta ({} B) to be < 50% of full gzip ({} B)",
            delta_gz.len(),
            full_gz.len()
        );

        let reconstructed = decode_safetensors_xor_delta_gz(&delta_gz, |bk| {
            (bk == "base_v2_ep261").then_some(shuffled_hdr_base_bytes.as_slice())
        })
        .expect("decode XOR delta failed");

        assert_eq!(reconstructed, next_bytes);
        assert_eq!(sha256_hex(&reconstructed), sha256_hex(&next_bytes));

        // Missing base key MUST return a clean error rather than corrupt bytes.
        assert!(decode_safetensors_xor_delta_gz(&delta_gz, |_| None).is_err());

        // Verify `rustls 0.23` (`ring` CryptoProvider) builds outbound `wss://` TLS ClientConfig out of the box!
        let _tls_cfg = rustls::ClientConfig::builder()
            .with_root_certificates(rustls::RootCertStore::empty())
            .with_no_client_auth();
    }

    #[test]
    fn test_distributed_worker_sync_every_3_xor_delta_and_generation_force_sync() {
        use janri_nn::SafetensorsDtype;

        let cache_dir = unique_arena_test_dir("sync_every_3_xor");
        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: Some("xor_sync_token".to_string()),
            wire_bf16: true,
            worker_sync_every: 3,
            master_participates: false,
            allow_rollover_overshoot: true,
            ..WorkerCoordinatorConfig::default()
        })
        .expect("bind coordinator");
        let ws_url = format!("ws://{}", coord.local_addr());

        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_cl = Arc::clone(&stop_flag);
        let worker_cache = cache_dir.join("w0");
        let worker_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: ws_url,
                auth_token: Some("xor_sync_token".to_string()),
                worker_name: "xor-delta-worker".to_string(),
                use_cuda: false,
                cuda_device: 0,
                use_bf16: false,
                num_envs: 4,
                cache_dir: worker_cache,
                max_sessions: Some(1),
                stop_flag: stop_cl,
            });
        });

        let perturb_engine = |eng: &Arc<InferenceEngine>, step_tag: f32| {
            let mut w = eng.export_weights();
            for pt in &mut w.tensors {
                for (i, v) in pt.data.iter_mut().enumerate() {
                    if i % 7 == 0 {
                        *v += 0.002 * step_tag;
                    }
                }
            }
            eng.import_weights(&w).expect("import perturbed weights");
        };

        let learner_eng = make_tiny_ftt_v2_engine(5101);
        let snap1 = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_ftt_v2_engine(5103)
                .export_weights()
                .strip_oracle_critic(),
        ));
        let snap2 = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_ftt_v2_engine(5104)
                .export_weights()
                .strip_oracle_critic(),
        ));

        let mut league = OpponentLeague::new(
            8,
            SeatAssignmentConfig {
                self_play_seat_prob: 0.50,
                pfsp_power: 2.0,
                min_learner_seats: 1,
                examiner_floor_prob: 0.25,
                active_cohort_size: 2,
            },
        );
        league.add_examiner_snapshot("exam_0", snap1);
        league.add_snapshot("hist_1", snap2);

        let mut rng = ChaCha8Rng::seed_from_u64(2026);

        let base_sp_cfg = V2SelfPlayConfig {
            num_games: 2,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            base_seed: 91_000,
            ..V2SelfPlayConfig::default()
        };

        // Epoch 1 (`gen = 1`): initial cold connect -> `will_sync_on_epoch(1, 1) == true`.
        // Sequential model fetch streams 1 full `has_oracle=true` learner + 1 full `has_oracle=false`
        // stripped league snapshot (`exam_0`), and ALREADY uses XOR-delta for `hist_1`!
        assert!(coord.will_sync_on_epoch(1, 1));
        league.refresh_epoch_cohort(&mut rng);
        let (_, st1) = run_v2_self_play_games_distributed(
            &learner_eng,
            Some(&mut league),
            &base_sp_cfg,
            1,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st1.games_completed, 2);
        let (delta_after_ep1, full_after_ep1, _, _) = coord.transfer_stats();
        assert_eq!(
            full_after_ep1, 2,
            "cold start should need only 2 full downloads (1 oracle + 1 stripped), got {full_after_ep1}"
        );
        assert_eq!(
            delta_after_ep1, 1,
            "second stripped league model on cold start should already hit XOR delta, got {delta_after_ep1}"
        );

        // Epochs 2 & 3 (`gen = 1`): learner mutates on Master, but `worker_sync_every = 3`
        // skips publishing to remote Workers -> 0 full and 0 delta transfers!
        for ep_rev in [2u64, 3u64] {
            perturb_engine(&learner_eng, ep_rev as f32);
            assert!(
                !coord.will_sync_on_epoch(ep_rev, 1),
                "epoch {ep_rev} must skip remote sync under worker_sync_every=3"
            );
            let sp_cfg = V2SelfPlayConfig {
                base_seed: 91_000 + ep_rev * 1_000,
                ..base_sp_cfg
            };
            let (_, st_mid) = run_v2_self_play_games_distributed(
                &learner_eng,
                Some(&mut league),
                &sp_cfg,
                ep_rev,
                1,
                Some(&coord),
            )
            .unwrap();
            assert_eq!(st_mid.games_completed, 2);
        }
        let (delta_after_ep3, full_after_ep3, _, _) = coord.transfer_stats();
        assert_eq!(full_after_ep3, full_after_ep1);
        assert_eq!(
            delta_after_ep3, delta_after_ep1,
            "intermediate epochs 2 & 3 must incur 0 model transfers"
        );

        // Epoch 4 (`gen = 1`, `1 + 3 == 4`): scheduled sync epoch!
        perturb_engine(&learner_eng, 4.0);
        assert!(coord.will_sync_on_epoch(4, 1));
        league.refresh_epoch_cohort(&mut rng);
        let (_, st4) = run_v2_self_play_games_distributed(
            &learner_eng,
            Some(&mut league),
            &V2SelfPlayConfig {
                base_seed: 94_000,
                ..base_sp_cfg
            },
            4,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st4.games_completed, 2);
        let (delta_after_ep4, full_after_ep4, _, _) = coord.transfer_stats();
        assert_eq!(
            full_after_ep4, full_after_ep3,
            "epoch 4 scheduled sync must NOT fall back to full transfer"
        );
        assert_eq!(
            delta_after_ep4,
            delta_after_ep3 + 1,
            "epoch 4 learner sync must hit BF16 XOR delta against retained epoch 1 baseline"
        );

        // Epoch 5 (`gen = 2`, Warmup Unfreeze 1 epoch after sync):
        // `generation_id` bump MUST immediately force sync via XOR delta AND drop stale gen=1 rollovers!
        perturb_engine(&learner_eng, 5.0);
        let new_learner_key =
            hash_janri_weights(&learner_eng.export_weights(), SafetensorsDtype::BF16);
        assert!(!new_learner_key.is_empty());
        assert!(
            coord.will_sync_on_epoch(5, 2),
            "generation_id bump must force immediate sync even mid-cycle"
        );
        let (eps5, st5) = run_v2_self_play_games_distributed(
            &learner_eng,
            Some(&mut league),
            &V2SelfPlayConfig {
                base_seed: 95_000,
                ..base_sp_cfg
            },
            5,
            2,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st5.games_completed, 2);
        for ep in &eps5 {
            assert!(
                (95_000..95_100).contains(&ep.game_id),
                "stale generation rollover game_id={} leaked across generation_id=2 bump!",
                ep.game_id
            );
        }
        let (delta_after_ep5, full_after_ep5, _, _) = coord.transfer_stats();
        assert_eq!(full_after_ep5, full_after_ep4);
        assert_eq!(delta_after_ep5, delta_after_ep4 + 1);

        stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = worker_handle.join();
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_table_obs_pre_kyoku_invariance_and_4seat_doubly_zero_sum() {
        use crate::runner::eval_centered_table_values_4seat;
        use janri_core::GameState;
        use janri_obs::{PublicObs, encode_table_obs};

        // 1. Verify `PublicObs.table_obs` remains strictly invariant across mid-kyoku `-1000` Riichi stick deductions!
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
        //    plus exact 4-seat scalar utility zero-sum across all 4 supported rulesets!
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
    fn test_hybrid_master_rollover_cache_upgrade_zigzag_carry_and_smooth_cohort() {
        use janri_nn::SafetensorsDtype;

        // 1. Verify `ZigZag-u16` delta eliminates BF16 power-of-2 mantissa carry avalanches (`0x3F3F <-> 0x3F40`).
        let mut base_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9901);
        for pt in &mut base_w.tensors {
            for v in &mut pt.data {
                *v = f32::from_bits(0x3F3F_0000); // exact BF16 `0x3F3F` (`0b0_01111100_0111111`)
            }
        }
        let mut next_w = base_w.clone();
        for pt in &mut next_w.tensors {
            for (i, v) in pt.data.iter_mut().enumerate() {
                // Alternate `+1 ULP` (`0x3F40`, crosses 6-bit carry!) and `-1 ULP` (`0x3F3E`)
                *v = if i % 2 == 0 {
                    f32::from_bits(0x3F40_0000)
                } else {
                    f32::from_bits(0x3F3E_0000)
                };
            }
        }
        let b_st = base_w
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let n_st = next_w
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let zz_gz = encode_safetensors_xor_delta_gz("carry_base", &b_st, &n_st).unwrap();
        // Because every parameter changed by identically +1 or -1 ULP (`zz = 2` or `1`, `hi = 0`),
        // `ZigZag-u16` compresses the entire carry-crossing tensor update down to < 10% of raw size!
        assert!(
            zz_gz.len() * 5 < n_st.len(),
            "ZigZag-u16 carry delta ({} B) should be < 20% of raw safetensors ({} B)",
            zz_gz.len(),
            n_st.len()
        );
        let rec_st = decode_safetensors_xor_delta_gz(&zz_gz, |k| {
            (k == "carry_base").then_some(b_st.as_slice())
        })
        .unwrap();
        assert_eq!(rec_st, n_st);

        // 2. Verify smooth 1-slot cohort rotation preserves `k - 1` active snapshots per cycle.
        let mut lg = OpponentLeague::new(
            12,
            SeatAssignmentConfig {
                self_play_seat_prob: 0.5,
                pfsp_power: 2.0,
                min_learner_seats: 1,
                examiner_floor_prob: 0.0,
                active_cohort_size: 4,
            },
        );
        for i in 0..8 {
            lg.add_snapshot(format!("s_{i}"), make_tiny_v2_engine(7000 + i as u64));
        }
        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        lg.refresh_epoch_cohort(&mut rng);
        let p1: Vec<bool> = lg
            .sampling_probabilities()
            .into_iter()
            .map(|p| p > 0.0)
            .collect();
        assert_eq!(p1.iter().filter(|&&b| b).count(), 4);
        lg.refresh_epoch_cohort(&mut rng);
        let p2: Vec<bool> = lg
            .sampling_probabilities()
            .into_iter()
            .map(|p| p > 0.0)
            .collect();
        assert_eq!(p2.iter().filter(|&&b| b).count(), 4);
        let kept_overlap = p1.iter().zip(p2.iter()).filter(|&(&a, &b)| a && b).count();
        assert_eq!(
            kept_overlap, 3,
            "smooth 1-slot cohort rotation must retain k-1=3 active snapshots, got {kept_overlap}"
        );

        // 3. Verify Hybrid Master (`master_participates: true`, `allow_rollover_overshoot: true`) + Worker
        //    AND `cache_on_disk` upgrade when an evaluated `challenger` joins `OpponentLeague`!
        let cache_dir = unique_arena_test_dir("hybrid_rollover_cache_upgrade");
        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: None,
            wire_bf16: true,
            worker_sync_every: 3,
            master_participates: true,
            allow_rollover_overshoot: true,
            ..WorkerCoordinatorConfig::default()
        })
        .unwrap();
        let ws_url = format!("ws://{}", coord.local_addr());
        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_cl = Arc::clone(&stop_flag);
        let w_cache = cache_dir.join("w0");
        let w_cache_check = w_cache.clone();
        let w_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: ws_url,
                worker_name: "hybrid-worker".to_string(),
                num_envs: 3,
                cache_dir: w_cache,
                max_sessions: None,
                stop_flag: stop_cl,
                ..WorkerClientConfig::default()
            });
        });

        let t0 = std::time::Instant::now();
        while coord.connected_workers() == 0 && t0.elapsed() < std::time::Duration::from_secs(5) {
            thread::sleep(std::time::Duration::from_millis(10));
        }

        let learner_eng = make_tiny_v2_engine(6201);
        let cand_stripped = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_v2_engine(6202)
                .export_weights()
                .strip_oracle_critic(),
        ));
        let base_stripped = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_v2_engine(6203)
                .export_weights()
                .strip_oracle_critic(),
        ));
        let cand_hash = hash_janri_weights(&cand_stripped.export_weights(), SafetensorsDtype::BF16);

        let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
        let cand_cli = BatchClient::direct(Arc::clone(&cand_stripped));
        let base_cli = BatchClient::direct(Arc::clone(&base_stripped));

        // Step A: Evaluate `cand_stripped` via `evaluate_duplicate_4seat_distributed` (registers `cache_on_disk = false`!)
        let dup_rep = evaluate_duplicate_4seat_distributed(
            &cand_cli,
            &base_cli,
            &DuplicateConfig {
                num_wall_sets: 2,
                ruleset: RulesetConfig::tenhou_hanchan(),
                base_seed: 333_000,
                ..DuplicateConfig::default()
            },
            Some(&coord),
        );
        assert_eq!(dup_rep.total_games, 8);

        // Step B: Promote that exact `cand_stripped` into `OpponentLeague` (`cache_on_disk` MUST upgrade to `true`
        // AND Worker MUST promote its in-RAM copy to `.safetensors.gz` on disk with 0 re-download!).
        let mut hybrid_lg = OpponentLeague::new(4, SeatAssignmentConfig::default());
        hybrid_lg.add_snapshot("ep_600_promoted", Arc::clone(&cand_stripped));

        for ep_rev in [1u64, 2u64] {
            let (eps, st) = run_self_play_games_distributed(
                &learner_cli,
                Some(&base_cli),
                Some(&mut hybrid_lg),
                &SelfPlayConfig {
                    num_games: 4,
                    temperature: 1.0,
                    collect_oracle_obs: true,
                    ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                    exploiter_cond_prob: 0.0,
                    base_seed: 400_000 + ep_rev * 1_000,
                },
                ep_rev,
                1,
                Some(&coord),
            )
            .unwrap();
            assert_eq!(st.games_completed, 4);
            assert!(!eps.is_empty());
        }

        // Verify `cand_hash` was promoted onto Worker disk cache `.janri_worker_cache/<hash>.safetensors.gz`!
        let promoted_path = w_cache_check.join(format!("{cand_hash}.safetensors.gz"));
        assert!(
            promoted_path.is_file(),
            "cand_stripped evaluated before joining league must be promoted to Worker disk cache: {:?}",
            promoted_path
        );

        stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = w_handle.join();
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_distributed_hybrid_master_rollover_drain_and_unique_games() {
        use std::collections::HashSet;
        use std::sync::atomic::AtomicBool;
        use std::thread;

        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: None,
            wire_bf16: true,
            heartbeat_timeout: std::time::Duration::from_secs(10),
            master_participates: true, // Hybrid Master + Remote Worker active together!
            allow_rollover_overshoot: true,
            worker_sync_every: 3,
        })
        .unwrap();
        let ws_url = format!("ws://{}", coord.local_addr());

        let cache_dir = std::env::temp_dir().join(format!(
            "janri_hybrid_rollover_test_{}_{}",
            std::process::id(),
            coord.local_addr().port()
        ));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_cl = Arc::clone(&stop_flag);
        let w_cache = cache_dir.clone();
        let w_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: ws_url,
                worker_name: "fast-rollover-worker".to_string(),
                num_envs: 6,
                cache_dir: w_cache,
                max_sessions: None,
                stop_flag: stop_cl,
                ..WorkerClientConfig::default()
            });
        });

        let t0 = std::time::Instant::now();
        while coord.connected_workers() == 0 && t0.elapsed() < std::time::Duration::from_secs(5) {
            thread::sleep(std::time::Duration::from_millis(10));
        }

        let learner_eng = make_tiny_v2_engine(7101);
        let anchor_eng = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_v2_engine(7102)
                .export_weights()
                .strip_oracle_critic(),
        ));
        let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
        let anchor_cli = BatchClient::direct(Arc::clone(&anchor_eng));

        for ep_rev in 1..=6u64 {
            // Pause briefly on ep 2..6 to let remote worker pre-fill rollover inbox while Master
            // still drains any leftover local slots cleanly without duplicate `game_id`s!
            if ep_rev >= 2 {
                thread::sleep(std::time::Duration::from_millis(40));
            }
            let (eps, st) = run_self_play_games_distributed(
                &learner_cli,
                Some(&anchor_cli),
                None,
                &SelfPlayConfig {
                    num_games: 4,
                    temperature: 1.0,
                    collect_oracle_obs: true,
                    ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                    exploiter_cond_prob: 0.0,
                    base_seed: 900_000 + ep_rev * 10_000,
                },
                ep_rev,
                1,
                Some(&coord),
            )
            .unwrap();
            assert_eq!(st.games_completed, 4);
            let unique_game_ids: HashSet<u64> = eps.iter().map(|e| e.game_id).collect();
            assert_eq!(
                unique_game_ids.len(),
                4,
                "every epoch must consume 4 distinct games with zero duplicates (ep {ep_rev})"
            );
        }

        stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = w_handle.join();
        let _ = std::fs::remove_dir_all(&cache_dir);
    }

    #[test]
    fn test_v2_compact_distributed_self_play_distillation_and_crossgen_duplicate_aivat() {
        // 1. Verify CompactV2SelfPlayGame wire packet size (< 12 KB/game) & lossless binary round-trip,
        //    plus 100% bit-exact Remote WebSocket Worker vs Local Master trajectory replay parity
        //    across a mixed V2 + V1 PFSP OpponentLeague!
        let cache_dir = unique_arena_test_dir("v2_ftt_worker_parity");
        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: Some("v2_ftt_secret".to_string()),
            wire_bf16: false,
            master_participates: false,
            allow_rollover_overshoot: false,
            ..WorkerCoordinatorConfig::default()
        })
        .expect("bind V2 WorkerCoordinator");
        let ws_url = format!("ws://{}", coord.local_addr());

        let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let w_stop = Arc::clone(&stop_flag);
        let w_cache = cache_dir.join("w0");
        let w_url = ws_url.clone();
        let w_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: w_url,
                auth_token: Some("v2_ftt_secret".to_string()),
                worker_name: "v2-ftt-cpu-worker".to_string(),
                use_cuda: false,
                cuda_device: 0,
                use_bf16: false,
                num_envs: 4,
                cache_dir: w_cache,
                max_sessions: Some(1),
                stop_flag: w_stop,
            });
        });

        let v2_learner = make_tiny_ftt_v2_engine(20261);
        let v2_snap = Arc::new(InferenceEngine::new_pure_cpu(
            make_tiny_ftt_v2_engine(20262)
                .export_weights()
                .strip_oracle_critic(),
        ));
        let v1_snap = make_tiny_v2_engine(20263);

        let seat_cfg = SeatAssignmentConfig {
            self_play_seat_prob: 0.60,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.30,
            active_cohort_size: 2,
        };
        let mut dist_lg = OpponentLeague::new(6, seat_cfg);
        dist_lg.add_examiner_snapshot("v1_examiner", Arc::clone(&v1_snap));
        dist_lg.add_snapshot("v2_hist_1", Arc::clone(&v2_snap));

        let mut local_lg = OpponentLeague::new(6, seat_cfg);
        local_lg.add_examiner_snapshot("v1_examiner", Arc::clone(&v1_snap));
        local_lg.add_snapshot("v2_hist_1", Arc::clone(&v2_snap));

        let v2_sp_cfg = V2SelfPlayConfig {
            num_games: 3,
            alpha_min: 0.002,
            alpha_max: 0.040,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            base_seed: 555_000,
            raw_score_bonus_per_10k: 0.0,
            max_concurrent_tables: 64,
        };

        let (mut dist_eps, dist_stats) = run_v2_self_play_games_distributed(
            &v2_learner,
            Some(&mut dist_lg),
            &v2_sp_cfg,
            1,
            1,
            Some(&coord),
        )
        .expect("distributed V2 self-play failed");

        let (mut local_eps, local_stats) =
            run_v2_self_play_games_updating_league(&v2_learner, Some(&mut local_lg), &v2_sp_cfg)
                .expect("local V2 self-play failed");

        assert_eq!(dist_stats.games_completed, 3);
        assert_eq!(dist_stats.kyokus_completed, local_stats.kyokus_completed);
        assert_eq!(dist_stats.total_steps, local_stats.total_steps);
        assert_eq!(dist_stats.active_steps, local_stats.active_steps);
        assert!((dist_lg.learner_elo() - local_lg.learner_elo()).abs() < 1e-9);

        dist_eps.sort_by_key(|e| (e.game_id, e.seat));
        local_eps.sort_by_key(|e| (e.game_id, e.seat));
        assert_eq!(dist_eps.len(), local_eps.len());

        for (de, le) in dist_eps.iter().zip(local_eps.iter()) {
            assert_eq!(de.game_id, le.game_id);
            assert_eq!(de.seat, le.seat);
            assert_eq!(de.final_rank, le.final_rank);
            assert_eq!(de.final_utility.to_bits(), le.final_utility.to_bits());
            assert_eq!(de.kyokus.len(), le.kyokus.len());
            for (dk, lk) in de.kyokus.iter().zip(le.kyokus.iter()) {
                assert!(
                    !dk.frames.is_empty() && dk.frames.len() <= 96,
                    "Frame Emission Contract violated: frames.len() = {}",
                    dk.frames.len()
                );
                assert_eq!(dk.alpha.to_bits(), lk.alpha.to_bits());
                assert_eq!(dk.ending_class, lk.ending_class);
                assert_eq!(dk.frames.len(), lk.frames.len());
                for (df, lf) in dk.frames.iter().zip(lk.frames.iter()) {
                    assert_eq!(df.legal_mask, lf.legal_mask);
                    assert_eq!(df.executed_action, lf.executed_action);
                    assert_eq!(df.obs.cells, lf.obs.cells);
                    assert_eq!(df.obs.cont, lf.obs.cont);
                    assert!(df.ora_obs.is_some());
                    assert_eq!(
                        df.ora_obs.as_ref().unwrap().spatial,
                        lf.ora_obs.as_ref().unwrap().spatial
                    );
                }
            }
        }

        assert_eq!(DISTRIBUTED_PROTOCOL_VERSION, 3);
        // Verify legacy protocol_version = 1 Worker handshake is deterministically rejected!
        {
            let (mut legacy_ws, _) = tungstenite::connect(&ws_url).expect("connect legacy ws");
            legacy_ws
                .send(tungstenite::Message::Text(
                    r#"{"Hello":{"protocol_version":1,"token":"v2_ftt_secret","worker_name":"old-v1-worker","device_info":"CPU","num_envs":2,"instance_id":999}}"#
                        .into(),
                ))
                .expect("send legacy hello");
            let reply = legacy_ws.read().expect("read reject reply");
            let txt = reply.into_text().expect("text reject reply");
            assert!(
                txt.contains("protocol version mismatch") && txt.contains("coordinator=3"),
                "expected protocol version mismatch rejection, got: {txt}"
            );
        }

        // Verify CompactV2SelfPlayGame wire packet size is strictly < 12 KB even on long Hanchans!
        let sample_pkt = CompactV2SelfPlayGame {
            job_id: 1,
            epoch_rev: 1,
            generation_id: 1,
            lease_id: 1,
            game_idx: 0,
            wall_seed: 42,
            rank_weights: [2.0, 1.0, 0.0, -3.0],
            point_bonus_per_10k: 0.0,
            learner_mask: 0x0F,
            table_alpha: 0.003,
            non_forced_actions: vec![123u16; 900],
            beh_log_probs: vec![-1.2f32; 700],
        };
        let wire_bytes = sample_pkt.encoded_byte_len();
        assert!(
            wire_bytes < 12 * 1024,
            "CompactV2SelfPlayGame wire size {wire_bytes} B must be < 12 KB!"
        );

        // 2. Verify V2 vs V2 exact zero-bias self-symmetry AND Cross-Generation V2 vs V1 AIVAT
        //    (both local and distributed over WebSocket Worker)!
        let v2_cli = BatchClient::direct(Arc::clone(&v2_snap));
        let v1_cli = BatchClient::direct(Arc::clone(&v1_snap));
        let sym_cfg = DuplicateConfig {
            num_wall_sets: 1,
            ruleset: RulesetConfig::tenhou_hanchan(),
            base_seed: 707_707,
            ..DuplicateConfig::default()
        };
        let v2_self_rep = evaluate_duplicate_4seat(&v2_cli, &v2_cli, &sym_cfg);
        assert!(
            v2_self_rep.mean_utility.abs() < 1e-6 && (v2_self_rep.mean_rank - 2.5).abs() < 1e-6,
            "V2 vs V2 duplicate self-symmetry failed: mean_u={}, mean_rank={}",
            v2_self_rep.mean_utility,
            v2_self_rep.mean_rank
        );
        assert!(v2_self_rep.aivat_utility.is_finite());

        let cross_dist_rep =
            evaluate_duplicate_4seat_distributed(&v2_cli, &v1_cli, &sym_cfg, Some(&coord));
        let cross_local_rep = evaluate_duplicate_4seat(&v2_cli, &v1_cli, &sym_cfg);
        assert_eq!(cross_dist_rep.total_games, 4);
        assert!((cross_dist_rep.mean_utility - cross_local_rep.mean_utility).abs() < 1e-12);
        let aivat_tol = if cfg!(feature = "libtorch") {
            1e-4
        } else {
            1e-9
        };
        assert!((cross_dist_rep.aivat_utility - cross_local_rep.aivat_utility).abs() < aivat_tol);

        stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
        drop(coord);
        let _ = w_handle.join();
        let _ = std::fs::remove_dir_all(&cache_dir);

        // 3. Verify Online V1 Teacher -> V2 684-action Sequence Distillation & S3 augmentation!
        let (distill_eps, distill_stats) = generate_v1_teacher_distill_episodes(
            &v1_snap,
            &V2SelfPlayConfig {
                num_games: 2,
                ..v2_sp_cfg
            },
        )
        .expect("V1 Teacher -> V2 Student distillation generation failed");
        assert_eq!(distill_stats.games_completed, 2);
        assert_eq!(distill_eps.len(), 8);
        let mut checked_symmetric_tedashi_tsumogiri = false;
        for ep in &distill_eps {
            for ky in &ep.kyokus {
                assert!(!ky.frames.is_empty() && ky.frames.len() <= 96);
                let perm = [1, 2, 0];
                let ky_p = ky.permute_s3(&perm);
                for (f, fp) in ky.frames.iter().zip(ky_p.frames.iter()) {
                    assert!(fp.legal_mask.contains(fp.executed_action));
                    if !f.is_forced {
                        let pi = f
                            .teacher_policy_probs
                            .as_ref()
                            .expect("active frame has teacher pi");
                        let sum_p: f32 = f.legal_mask.iter().map(|a| pi[a.index()]).sum();
                        assert!((sum_p - 1.0).abs() < 1e-4, "Teacher 684 dist sum = {sum_p}");
                        let pip = fp.teacher_policy_probs.as_ref().unwrap();
                        let sum_pp: f32 = fp.legal_mask.iter().map(|a| pip[a.index()]).sum();
                        assert!((sum_pp - 1.0).abs() < 1e-4);

                        for t in 0..34u8 {
                            let ted = janri_core::V2Action::from_tile_family(
                                janri_shanten::Tile34(t),
                                janri_core::V2TileFamily::Tedashi,
                            );
                            let tsu = janri_core::V2Action::from_tile_family(
                                janri_shanten::Tile34(t),
                                janri_core::V2TileFamily::Tsumogiri,
                            );
                            if f.legal_mask.contains(ted)
                                && f.legal_mask.contains(tsu)
                                && pi[ted.index()] > 1e-4
                            {
                                assert!(
                                    (pi[ted.index()] - pi[tsu.index()]).abs() < 1e-6,
                                    "Tedashi & Tsumogiri must share symmetric prior when both legal: {} vs {}",
                                    pi[ted.index()],
                                    pi[tsu.index()]
                                );
                                checked_symmetric_tedashi_tsumogiri = true;
                            }
                        }
                    }
                }
            }
        }
        assert!(
            checked_symmetric_tedashi_tsumogiri,
            "expected at least one turn with simultaneous legal Tedashi & Tsumogiri of the same tile"
        );
    }

    #[test]
    fn test_sanma_3seat_duplicate_zero_bias_aivat_and_v2_self_play_league() {
        // 1. Verify `compute_terminal_v_dp` never ranks dummy `abs_seat = 3` (`0` score) even when an active seat busts negative!
        let sanma_rules = RulesetConfig::tenhou_sanma_hanchan();
        let term_v = compute_terminal_v_dp(&sanma_rules, [-4_200, 44_200, 65_000, 0], 1);
        assert_eq!(term_v[3], [0.0; 4]);
        for (s, row) in term_v.iter().enumerate().take(3) {
            assert_eq!(row[3], 0.0);
            let sum4: f32 = row.iter().sum();
            assert!(
                sum4.abs() < 1e-6,
                "Sanma terminal_v_dp[{s}] must be 4D zero-sum, got {sum4}"
            );
        }
        // Seat 2 (65k) = 1st (`+2/3`), Seat 1 (44.2k) = 2nd, Seat 0 (-4.2k) = 3rd (NOT 4th!)
        assert!((term_v[2][0] - 2.0 / 3.0).abs() < 1e-6);
        assert!((term_v[1][1] - 2.0 / 3.0).abs() < 1e-6);
        assert!((term_v[0][2] - 2.0 / 3.0).abs() < 1e-6);

        // 2. Build two 3P Sanma V2 engines (via `adapt_4p_to_3p_sanma()` from 4P tiny weights!)
        let mut w_a = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 301);
        assert!(w_a.adapt_4p_to_3p_sanma().unwrap());
        let eng_a = Arc::new(InferenceEngine::new_pure_cpu(w_a));

        let mut w_b = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 302);
        assert!(w_b.adapt_4p_to_3p_sanma().unwrap());
        let eng_b = Arc::new(InferenceEngine::new_pure_cpu(w_b));

        // 3. Run 3P Sanma V2 self-play with historical `OpponentLeague`
        let mut league = OpponentLeague::new(
            8,
            SeatAssignmentConfig {
                self_play_seat_prob: 0.60,
                pfsp_power: 2.0,
                min_learner_seats: 1,
                examiner_floor_prob: 0.0,
                active_cohort_size: 4,
            },
        );
        league.add_snapshot("sanma_snap_0", Arc::clone(&eng_b));

        let sp_cfg = V2SelfPlayConfig {
            num_games: 6,
            alpha_min: 0.002,
            alpha_max: 0.030,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
            base_seed: 20261221,
            raw_score_bonus_per_10k: 0.0,
            max_concurrent_tables: 64,
        };
        let (eps, stats) =
            run_v2_self_play_games_updating_league(&eng_a, Some(&mut league), &sp_cfg)
                .expect("3P Sanma V2 self-play failed");
        assert_eq!(stats.games_completed, 6);
        assert_eq!(
            stats.learner_rank_counts[3], 0,
            "Sanma learner must never finish in 4th place"
        );
        assert!(!eps.is_empty());
        for ep in &eps {
            assert!(
                ep.seat < 3,
                "dummy seat 3 must never produce V2PlayerEpisode"
            );
            assert!(ep.final_rank < 3);
            for ky in &ep.kyokus {
                assert_eq!(ky.terminal_v5[3], 0.0);
                // Verify S2 Pin<->Sou permutation `[0, 2, 1]` preserves action legality & dummy opp slot 2 stays all 0.0!
                let ky_s2 = ky.permute_s3(&[0, 2, 1]);
                for (f, fs2) in ky.frames.iter().zip(ky_s2.frames.iter()) {
                    assert!(fs2.legal_mask.contains(fs2.executed_action));
                    assert_eq!(f.aux_wait[2], [0.0; 34]);
                    assert_eq!(f.aux_own[2], [0.0; 34]);
                    assert_eq!(f.aux_danger[2], [0.0; 34]);
                }
            }
        }

        // 4. Verify 3-seat cyclic symmetric `evaluate_duplicate_4seat` (`candidate == baseline` exact zero-bias AIVAT!)
        let cli_a = BatchClient::direct(Arc::clone(&eng_a));
        let cli_b = BatchClient::direct(Arc::clone(&eng_b));
        let dup_cfg = DuplicateConfig {
            num_wall_sets: 4, // 4 wall clusters × 3 cyclic seats = 12 Sanma Hanchans
            ruleset: sanma_rules,
            base_seed: 9090,
            ..Default::default()
        };
        let self_rep = evaluate_duplicate_4seat(&cli_a, &cli_a, &dup_cfg);
        assert_eq!(self_rep.num_wall_sets, 4);
        assert_eq!(self_rep.total_games, 12);
        assert_eq!(self_rep.challenger_stats.games, 12);
        assert_eq!(self_rep.anchor_stats.games, 24);
        assert!(
            self_rep.mean_utility.abs() < 1e-5,
            "mean_utility={}",
            self_rep.mean_utility
        );
        assert!(
            self_rep.aivat_utility.abs() < 1e-5,
            "aivat_utility={}",
            self_rep.aivat_utility
        );
        assert!(
            (self_rep.mean_rank - 2.0).abs() < 1e-5,
            "mean_rank={}",
            self_rep.mean_rank
        );
        assert!((self_rep.rank_rates[0] - 1.0 / 3.0).abs() < 1e-5);
        assert!((self_rep.rank_rates[1] - 1.0 / 3.0).abs() < 1e-5);
        assert!((self_rep.rank_rates[2] - 1.0 / 3.0).abs() < 1e-5);
        assert_eq!(self_rep.rank_rates[3], 0.0);
        assert!(self_rep.tenhou_7dan_pt_ev.abs() < 1e-4);
        assert!(self_rep.aivat_tenhou_7dan_pt_ev.abs() < 1e-4);
        let md =
            self_rep.render_markdown_details("sanma_v2_a", "sanma_v2_a", "tenhou-sanma-hanchan");
        assert!(md.contains("三顺位分布"));
        assert!(md.contains("x2"));

        // Also run cross-checkpoint `eng_a` vs `eng_b` to verify finite AIVAT & stats
        let cross_rep = evaluate_duplicate_4seat(
            &cli_a,
            &cli_b,
            &DuplicateConfig {
                num_wall_sets: 2,
                ..dup_cfg
            },
        );
        assert_eq!(cross_rep.total_games, 6);
        assert!(cross_rep.aivat_utility.is_finite());
        assert_eq!(cross_rep.rank_rates[3], 0.0);
    }

    #[test]
    fn test_v2_duplicate_gpu_resident_challenger_search_parallel_determinism() {
        use janri_search::{BeliefSamplerConfig, SearchConfig, SearchTriggerConfig};

        let mut cfg_v2 = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg_v2.has_oracle_critic = false;
        let w_cand = JanriWeights::init(cfg_v2.clone(), 2_026_122_401);
        let w_base = JanriWeights::init(cfg_v2, 2_026_122_402);
        let cand_eng = Arc::new(InferenceEngine::from_weights(w_cand, true, false).unwrap());
        let base_eng = Arc::new(InferenceEngine::from_weights(w_base, true, false).unwrap());
        let cli_cand = BatchClient::direct(Arc::clone(&cand_eng));
        let cli_base = BatchClient::direct(Arc::clone(&base_eng));

        // Trigger selectively on high-entropy / close-race decisions across 8 concurrent Hanchans
        // (`2` wall sets × `4` seats) sharing the exact same GPU-resident `RingPool`!
        let dup_cfg = DuplicateConfig {
            num_wall_sets: 2,
            ruleset: RulesetConfig::tenhou_tonpu(),
            base_seed: 20_261_223,
            challenger_search: Some(SearchConfig {
                trigger: SearchTriggerConfig {
                    min_entropy_nats: 0.10,
                    max_skip_top1_prob: 0.99,
                    ..Default::default()
                },
                sampler: BeliefSamplerConfig {
                    num_worlds: 2,
                    gibbs_sweeps: 0,
                    prior_temperature: 1.0,
                    riichi_resample_tries: 4,
                },
                force_trigger: false,
                horizon_decisions: 2,
                top_k_candidates: 2,
                prior_utility_blend: 1.0,
                budget_ms: 0,
                seed: 4242,
            }),
            ..Default::default()
        };

        let rep1 = evaluate_duplicate_4seat(&cli_cand, &cli_base, &dup_cfg);
        let rep2 = evaluate_duplicate_4seat(&cli_cand, &cli_base, &dup_cfg);

        assert_eq!(rep1.total_games, 8);
        assert!(
            rep1.challenger_search_triggered_decisions > 0,
            "expected selective V2 challenger search to activate during duplicate games"
        );
        assert!(rep1.aivat_utility.is_finite());
        assert_eq!(
            rep1.mean_utility.to_bits(),
            rep2.mean_utility.to_bits(),
            "Parallel multi-table GPU-resident V2 duplicate search must be 0-ULP deterministic"
        );
        assert_eq!(
            rep1.challenger_search_triggered_decisions,
            rep2.challenger_search_triggered_decisions
        );
    }

    #[test]
    fn test_audit_compact_replay_mixed_gen_read_and_1d_fp32_bf16_xor_delta_hash() {
        use crate::v2_runner::V2CompactHanchanReplay;
        use janri_nn::SafetensorsDtype;

        // 1. `[MED-07.1]` `V2CompactHanchanReplay::read_binary` accepts `beh_log_probs.len() < actions.len()`
        //    (mixed V1/V2 cross-gen tables) while still rejecting `beh_log_probs.len() > actions.len()`:
        let learner_eng = make_tiny_ftt_v2_engine(9301);
        let (games, _) = run_v2_self_play_compact_hanchans_updating_league(
            &learner_eng,
            None,
            &V2SelfPlayConfig {
                num_games: 1,
                ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                base_seed: 44_444,
                ..V2SelfPlayConfig::default()
            },
        )
        .unwrap();
        let mut mixed_game = (*games[0]).clone();
        assert!(mixed_game.non_forced_actions.len() > 2);
        mixed_game.beh_log_probs = vec![mixed_game.beh_log_probs[0]].into_boxed_slice();
        for ky in &mut mixed_game.kyokus {
            ky.lp_start = ky.lp_start.min(1);
            ky.lp_end = ky.lp_end.min(1);
        }
        mixed_game.is_v2_seat = [true, false, false, false];
        mixed_game.is_learner = [true, false, false, false];

        let mut buf = Vec::new();
        mixed_game.write_binary(&mut buf).unwrap();
        let mut slice = buf.as_slice();
        let decoded = V2CompactHanchanReplay::read_binary(&mut slice).unwrap();
        assert_eq!(decoded, mixed_game);

        // And `beh_log_probs.len() > non_forced_actions.len()` MUST still be rejected:
        let mut corrupt_game = (*games[0]).clone();
        corrupt_game.beh_log_probs =
            vec![-0.5f32; corrupt_game.non_forced_actions.len() + 2].into_boxed_slice();
        let mut bad_buf = Vec::new();
        corrupt_game.write_binary(&mut bad_buf).unwrap();
        let mut bad_slice = bad_buf.as_slice();
        assert!(V2CompactHanchanReplay::read_binary(&mut bad_slice).is_err());

        // 2. `[MED-09.1]` `hash_janri_weights(..., BF16)` and `encode_safetensors_xor_delta_gz`
        //    distinguish and losslessly reconstruct sub-BF16 (`1e-5`) updates on 1D `RMSNorm` weights:
        let w_a = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9302);
        let mut w_b = w_a.clone();
        w_b.get_mut("ftt.blocks.0.temporal.q_norm.weight")
            .unwrap()
            .data[0] += 1.0e-5;
        let ha = hash_janri_weights(&w_a, SafetensorsDtype::BF16);
        let hb = hash_janri_weights(&w_b, SafetensorsDtype::BF16);
        assert_ne!(
            ha, hb,
            "hash_janri_weights(BF16) must hash 1D tensors in lossless FP32!"
        );
        let bytes_a = w_a
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let bytes_b = w_b
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let delta = encode_safetensors_xor_delta_gz(&ha, &bytes_a, &bytes_b).unwrap();
        let rec_b =
            decode_safetensors_xor_delta_gz(&delta, |k| (k == ha).then_some(bytes_a.as_slice()))
                .unwrap();
        assert_eq!(rec_b, bytes_b);
    }

    #[test]
    fn test_v2_zero_overshoot_ws_reconnect_no_deadlock_and_bf16_pf_readout_parity() {
        use janri_nn::SafetensorsDtype;
        use std::io::{Read, Write};
        use std::net::{Shutdown, TcpListener, TcpStream};
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        // 1. Sub-BF16 (`1e-5`) updates to V2 `pf(...)` 2D readout/embed/cond_gb matrices MUST
        //    alter `hash_janri_weights(..., BF16)` and round-trip losslessly via `ZZ16` XOR delta:
        let w0 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9411);
        for pf_name in [
            "ftt.readout.tile.weight",
            "ftt.embed.cell",
            "ftt.blocks.0.cond_gb.weight",
            "ftt.blocks.0.pre_spatial.rel_bias",
        ] {
            let mut w1 = w0.clone();
            w1.get_mut(pf_name).unwrap().data[0] += 1.0e-5;
            let h0 = hash_janri_weights(&w0, SafetensorsDtype::BF16);
            let h1 = hash_janri_weights(&w1, SafetensorsDtype::BF16);
            assert_ne!(
                h0, h1,
                "hash_janri_weights(BF16) must track sub-BF16 updates on V2 pf(...) tensor '{pf_name}'"
            );
            let b0 = w0
                .to_safetensors_bytes(SafetensorsDtype::BF16, false)
                .unwrap();
            let b1 = w1
                .to_safetensors_bytes(SafetensorsDtype::BF16, false)
                .unwrap();
            let delta = encode_safetensors_xor_delta_gz(&h0, &b0, &b1).unwrap();
            let rec =
                decode_safetensors_xor_delta_gz(&delta, |k| (k == h0).then_some(b0.as_slice()))
                    .unwrap();
            assert_eq!(rec, b1);
        }

        // 2. Zero-overshoot (`allow_rollover_overshoot: false`, `master_participates: false`)
        //    same-instance Worker WebSocket drop mid-epoch (after prefetching all `num_games = 6`
        //    seeds into `v2_sp_seed_queue` with `num_envs = 2`) MUST NOT deadlock on reconnect!
        let cache_dir = unique_arena_test_dir("v2_zero_overshoot_reconnect");
        let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: Some("reconnect_v2_tok".to_string()),
            wire_bf16: true,
            master_participates: false,
            allow_rollover_overshoot: false,
            worker_sync_every: 1,
            ..WorkerCoordinatorConfig::default()
        })
        .expect("bind zero-overshoot coordinator");
        let coord_addr = coord.local_addr();

        // Spawn a local TCP proxy that forcibly severs the FIRST WebSocket connection 80ms after
        // handshake (right after initial `RequestLease` prefetches all 4-6 seeds into `v2_sp_seed_queue`!),
        // then cleanly forwards the reconnected session (`conn_idx >= 1`).
        let proxy_listener = TcpListener::bind("127.0.0.1:0").expect("bind proxy");
        let proxy_addr = proxy_listener.local_addr().unwrap();
        proxy_listener.set_nonblocking(true).unwrap();
        let proxy_stop = Arc::new(AtomicBool::new(false));
        let proxy_stop_cl = Arc::clone(&proxy_stop);
        let accepted_conns = Arc::new(AtomicUsize::new(0));
        let accepted_conns_cl = Arc::clone(&accepted_conns);

        let proxy_handle = thread::spawn(move || {
            while !proxy_stop_cl.load(Ordering::Relaxed) {
                match proxy_listener.accept() {
                    Ok((cli, _)) => {
                        let conn_idx = accepted_conns_cl.fetch_add(1, Ordering::SeqCst);
                        let srv = match TcpStream::connect(coord_addr) {
                            Ok(s) => s,
                            Err(_) => continue,
                        };
                        let _ = cli.set_nodelay(true);
                        let _ = srv.set_nodelay(true);
                        let kill_first = conn_idx == 0;
                        let drop_flag = Arc::new(AtomicBool::new(false));
                        if kill_first {
                            let cli_kill = cli.try_clone().unwrap();
                            let srv_kill = srv.try_clone().unwrap();
                            let df = Arc::clone(&drop_flag);
                            thread::spawn(move || {
                                // Wait until initial weight upload + lease grant finishes, then cut TCP!
                                thread::sleep(std::time::Duration::from_millis(120));
                                df.store(true, Ordering::SeqCst);
                                let _ = cli_kill.shutdown(Shutdown::Both);
                                let _ = srv_kill.shutdown(Shutdown::Both);
                            });
                        }
                        let mut c_r = cli.try_clone().unwrap();
                        let mut s_w = srv.try_clone().unwrap();
                        let df1 = Arc::clone(&drop_flag);
                        thread::spawn(move || {
                            let mut buf = [0u8; 16384];
                            while !df1.load(Ordering::Relaxed) {
                                match c_r.read(&mut buf) {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        if s_w.write_all(&buf[..n]).is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            let _ = s_w.shutdown(Shutdown::Both);
                        });
                        let mut s_r = srv;
                        let mut c_w = cli;
                        let df2 = Arc::clone(&drop_flag);
                        thread::spawn(move || {
                            let mut buf = [0u8; 16384];
                            while !df2.load(Ordering::Relaxed) {
                                match s_r.read(&mut buf) {
                                    Ok(0) | Err(_) => break,
                                    Ok(n) => {
                                        if c_w.write_all(&buf[..n]).is_err() {
                                            break;
                                        }
                                    }
                                }
                            }
                            let _ = c_w.shutdown(Shutdown::Both);
                        });
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let w_stop = Arc::new(AtomicBool::new(false));
        let w_stop_cl = Arc::clone(&w_stop);
        let w_url = format!("ws://{proxy_addr}");
        let w_cache = cache_dir.join("w_reconnect");
        let w_handle = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: w_url,
                auth_token: Some("reconnect_v2_tok".to_string()),
                worker_name: "v2-reconnect-worker".to_string(),
                use_cuda: false,
                cuda_device: 0,
                use_bf16: true,
                num_envs: 2, // prefetches `2 * 2 = 4` seeds -> 2 in slots, 2 queued in `v2_sp_seed_queue`!
                cache_dir: w_cache,
                max_sessions: None, // Persistent multi-session worker with fixed `worker_instance_id`!
                stop_flag: w_stop_cl,
            });
        });

        let v2_learner = make_tiny_ftt_v2_engine(9412);
        let sp_cfg = V2SelfPlayConfig {
            num_games: 5,
            alpha_min: 0.003,
            alpha_max: 0.003,
            fixed_alpha: None,
            temperature: 1.0,
            collect_oracle_obs: true,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            base_seed: 777_100,
            raw_score_bonus_per_10k: 0.0,
            max_concurrent_tables: 64,
        };

        let (hanchans, stats) = run_v2_self_play_compact_hanchans_distributed(
            &v2_learner,
            None,
            &sp_cfg,
            1,
            1,
            Some(&coord),
        )
        .expect("zero-overshoot distributed V2 self-play across mid-epoch TCP drop");

        assert_eq!(hanchans.len(), 5);
        assert_eq!(stats.games_completed, 5);
        assert!(
            accepted_conns.load(Ordering::SeqCst) >= 2,
            "proxy must have severed conn 0 and reconnected conn >= 1"
        );
        let mut game_ids: Vec<u64> = hanchans.iter().map(|h| h.game_id).collect();
        game_ids.sort_unstable();
        assert_eq!(game_ids, vec![777_100, 777_101, 777_102, 777_103, 777_104]);

        w_stop.store(true, Ordering::SeqCst);
        proxy_stop.store(true, Ordering::SeqCst);
        drop(coord);
        let _ = w_handle.join();
        let _ = proxy_handle.join();
        let _ = std::fs::remove_dir_all(&cache_dir);
    }
}
