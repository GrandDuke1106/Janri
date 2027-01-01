use super::*;

#[test]
fn test_sanma_3seat_duplicate_zero_bias_aivat_and_v2_self_play_league() {
    // 1. Verify `compute_terminal_v_dp` Never ranks dummy `abs_seat = 3` (`0` score) even when an active seat busts negative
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
    // Seat 2 (65k) = 1st (`+2/3`), Seat 1 (44.2k) = 2nd, Seat 0 (-4.2k) = 3rd (not 4th)
    assert!((term_v[2][0] - 2.0 / 3.0).abs() < 1e-6);
    assert!((term_v[1][1] - 2.0 / 3.0).abs() < 1e-6);
    assert!((term_v[0][2] - 2.0 / 3.0).abs() < 1e-6);

    // 2. Build two 3P Sanma V2 engines (via `adapt_4p_to_3p_sanma()` from 4P tiny weights)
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
        ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
        base_seed: 20261221,
        max_concurrent_tables: 64,
    };
    let (hanchans, stats) =
        run_v2_self_play_compact_hanchans_updating_league(&eng_a, Some(&mut league), &sp_cfg)
            .expect("3P Sanma V2 self-play failed");
    assert_eq!(stats.games_completed, 6);
    assert_eq!(
        stats.learner_rank_counts[3], 0,
        "Sanma learner must never finish in 4th place"
    );
    assert!(!hanchans.is_empty());
    for hc in &hanchans {
        assert_eq!(hc.rules.active_players(), 3);
        assert_eq!(hc.terminal_v5_all[3], [0.0; 5]);
        for s in 0..3 {
            if !hc.is_learner[s] || !hc.is_v2_seat[s] {
                continue;
            }
            assert!(hc.final_ranks[s] < 3);
        }
        for k_idx in 0..hc.kyokus.len() {
            let mat = hc.materialize_table_kyoku(k_idx, true, true);
            for s in 0..3 {
                if !hc.is_learner[s] || !hc.is_v2_seat[s] {
                    continue;
                }
                let ky = &mat.seat_kyokus[s];
                if ky.frames.is_empty() {
                    continue;
                }
                assert_eq!(ky.terminal_v5[3], 0.0);
                // Verify S2 Pin<->Sou permutation `[0, 2, 1]` preserves action legality & dummy opp slot 2 stays all 0.0.
                let ky_s2 = ky.permute_s3(&[0, 2, 1]);
                for (f, fs2) in ky.frames.iter().zip(ky_s2.frames.iter()) {
                    assert!(fs2.legal_mask.contains(fs2.executed_action));
                    assert_eq!(f.aux_wait[2], [0.0; 34]);
                    assert_eq!(f.aux_own[2], [0.0; 34]);
                    assert_eq!(f.aux_danger[2], [0.0; 34]);
                }
            }
        }
    }

    // 4. Verify 3-seat cyclic symmetric `evaluate_duplicate_4seat` (`candidate == baseline` exact zero-bias AIVAT)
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
    let md = self_rep.render_markdown_details("sanma_v2_a", "sanma_v2_a", "tenhou-sanma-hanchan");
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
fn test_sanma_mix_kappa_marudori_majsoul_ev_and_stale_dup_batch() {
    use crate::distributed::wire::{decode_duplicate_batch_frame, encode_duplicate_batch_frame};
    use crate::duplicate::{SideStatsAccum, SingleDuplicateGameResult};
    use janri_core::RankWeights;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mix = RulesetMixConfig::v2_sanma_multi_ruleset();
    let mut rng = ChaCha8Rng::seed_from_u64(20270003);
    let mut saw_majsoul = false;
    let mut saw_marudori = false;
    let mut saw_dirichlet_kappa = false;
    for _ in 0..400 {
        let r = mix.sample_ruleset(&mut rng);
        assert!(r.is_sanma());
        if !r.tsumo_loss && r.rank_weights == RankWeights::TENHOU_SANMA {
            saw_marudori = true;
        }
        if r.rank_weights == RankWeights::MAHJONG_SOUL_SANMA {
            assert!((r.point_bonus_per_10k - 0.08).abs() < 1e-6);
            saw_majsoul = true;
        }
        if r.rank_weights != RankWeights::TENHOU_SANMA
            && r.rank_weights != RankWeights::MAHJONG_SOUL_SANMA
            && r.rank_weights != RankWeights::SANMA_OPENSKILL
        {
            assert!(
                (0.04..=0.50).contains(&r.point_bonus_per_10k),
                "unexpected 3P Dirichlet kappa {}",
                r.point_bonus_per_10k
            );
            saw_dirichlet_kappa = true;
        }
    }
    assert!(saw_majsoul && saw_marudori && saw_dirichlet_kappa);

    // Equal rank counts `[1, 1, 1, 0]` across 3 games with 0 score delta must yield `majsoul_pt_ev == 0.0`.
    let mut acc = SideStatsAccum::default();
    acc.record_finished_seat_game([1.0, 0.0, 0.0, 0.0], false, 0.0);
    acc.record_finished_seat_game([0.0, 1.0, 0.0, 0.0], false, 0.0);
    acc.record_finished_seat_game([0.0, 0.0, 1.0, 0.0], false, 0.0);
    let tac = acc.finalize_for_players(true);
    assert!(
        tac.majsoul_pt_ev.abs() < 1e-9,
        "expected Sanma Majsoul EV == 0.0 at uniform rank probs, got {}",
        tac.majsoul_pt_ev
    );

    // Stale 3-game Sanma duplicate frame arriving during a 4-player job must return `Ok(None)`.
    let dummy_g = SingleDuplicateGameResult {
        cand_rank_1based: 2.0,
        cand_rank_probs: [0.0, 1.0, 0.0, 0.0],
        cand_final_utility: 0.0,
        cand_aivat_u_corr: 0.0,
        cand_aivat_th_corr: 0.0,
        cand_non_forced_decisions: 1,
        cand_search_triggered_decisions: 0,
        cand_accum: SideStatsAccum::default(),
        anchor_accum: SideStatsAccum::default(),
    };
    let frame_3p = encode_duplicate_batch_frame(7, 1, &[(0, vec![dummy_g; 3])]).unwrap();
    assert!(
        decode_duplicate_batch_frame(&frame_3p, 4, 8)
            .unwrap()
            .is_none()
    );
}
