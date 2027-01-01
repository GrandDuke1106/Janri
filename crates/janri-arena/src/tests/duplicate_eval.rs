use super::*;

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
        // so all tactical rates and averages must match to floating-point precision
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
    assert!(rep1.ci95_utility.0 <= rep1.mean_utility && rep1.mean_utility <= rep1.ci95_utility.1);
    assert!((rep1.rank_rates.iter().sum::<f64>() - 1.0).abs() < 1e-9);

    // Verify `challenger_search` (`search_trigger_rate > 0`) and `anchor_zero_cond = true` modes.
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
fn test_v2_duplicate_gpu_resident_challenger_search_parallel_determinism() {
    use janri_search::{BeliefSamplerConfig, SearchConfig, SearchTriggerConfig};

    let mut cfg_v2 = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg_v2.has_oracle_critic = false;
    let w_cand = JanriWeights::init(cfg_v2.clone(), 2_026_122_401);
    let w_base = JanriWeights::init(cfg_v2, 2_026_122_402);
    let use_cuda = InferenceEngine::cuda_is_available();
    let cand_eng = Arc::new(InferenceEngine::from_weights(w_cand, use_cuda, false).unwrap());
    let base_eng = Arc::new(InferenceEngine::from_weights(w_base, use_cuda, false).unwrap());
    let cli_cand = BatchClient::direct(Arc::clone(&cand_eng));
    let cli_base = BatchClient::direct(Arc::clone(&base_eng));

    // Trigger selectively on high-entropy / close-race decisions across 8 concurrent Hanchans
    // (`2` wall sets × `4` seats) sharing the exact same GPU-resident `RingPool`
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
fn test_v2_sharded_duplicate_eval_exact_parity_with_single_shard() {
    let cand_v2_w = make_tiny_ftt_v2_engine(8201)
        .export_weights()
        .strip_oracle_critic();
    let base_v1_w = make_tiny_v2_engine(8202).export_weights();
    let base_v2_w = make_tiny_ftt_v2_engine(8203)
        .export_weights()
        .strip_oracle_critic();
    let dup_cfg = DuplicateConfig {
        num_wall_sets: 5,
        ruleset: RulesetConfig::tenhou_hanchan(),
        base_seed: 424242,
        gating: InferenceGatingConfig::default(),
        ..DuplicateConfig::default()
    };

    for (label, base_w) in [("v2_vs_v1", base_v1_w), ("v2_vs_v2", base_v2_w)] {
        let c1 = BatchClient::direct(Arc::new(InferenceEngine::new_pure_cpu(cand_v2_w.clone())));
        let b1 = BatchClient::direct(Arc::new(InferenceEngine::new_pure_cpu(base_w.clone())));
        let rep1 = evaluate_duplicate_4seat_sharded(&[(&c1, &b1)], &dup_cfg);

        let pairs: Vec<(BatchClient, BatchClient)> = (0..3)
            .map(|_| {
                (
                    BatchClient::direct(Arc::new(InferenceEngine::new_pure_cpu(cand_v2_w.clone()))),
                    BatchClient::direct(Arc::new(InferenceEngine::new_pure_cpu(base_w.clone()))),
                )
            })
            .collect();
        let shard_refs: Vec<(&BatchClient, &BatchClient)> =
            pairs.iter().map(|(c, b)| (c, b)).collect();
        let rep3 = evaluate_duplicate_4seat_sharded(&shard_refs, &dup_cfg);

        assert_eq!(rep1.total_games, 20, "{label}");
        assert_eq!(rep3.total_games, 20, "{label}");
        assert_eq!(
            rep1.mean_utility.to_bits(),
            rep3.mean_utility.to_bits(),
            "{label} mean_utility mismatch"
        );
        assert_eq!(
            rep1.aivat_utility.to_bits(),
            rep3.aivat_utility.to_bits(),
            "{label} aivat_utility mismatch"
        );
        assert_eq!(
            rep1.aivat_tenhou_7dan_pt_ev.to_bits(),
            rep3.aivat_tenhou_7dan_pt_ev.to_bits(),
            "{label} aivat_tenhou_7dan_pt_ev mismatch"
        );
        assert_eq!(
            rep1.challenger_stats, rep3.challenger_stats,
            "{label} challenger_stats mismatch"
        );
    }
}
