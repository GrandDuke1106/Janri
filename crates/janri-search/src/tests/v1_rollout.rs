use super::*;

#[test]
fn test_strict_non_cheating_blind_rollout_invariance() {
    // Construct THREE KyokuStates (`ks_a`, `ks_b`, `ks_partial`) with identical public state and
    // `observer_seat = 0` hand, but completely DIFFERENT opponent hidden hands, walls, furiten flags,
    // and pre-populated `claim_responses`. Both `sample_consistent_worlds` and `search_or_greedy`
    // Must produce 100% BIT-identical outputs.
    let engine = make_smoke_engine(777);
    let rules = RulesetConfig::tenhou_hanchan();

    // Hero (Seat 0) holds `34m 234p 567s 234s 11z` in a Claim window on Seat 3's discarded `5m`
    // (Hero can ChiHigh `[3m,4m,5m]` or Pass; in a second test, Hero is in SelfTurn).
    let hero_hand = HandCounts::from_tenhou_str("34m234p234567s11z").unwrap();

    let mk_common_state = |opp_hands: Option<[HandCounts; 3]>,
                           wall_seed: u64,
                           hidden_furiten: bool,
                           hidden_claim: Option<Action>|
     -> KyokuState {
        let mut p0 = PlayerState {
            hand: hero_hand,
            has_discarded: true,
            ..Default::default()
        };
        p0.discards
            .push(mk_discard(Tile34(8), false, false, false, 0));
        p0.furiten.record_own_discard(Tile34(8));

        let mut p1 = PlayerState::default();
        let mut p2 = PlayerState::default();
        let mut p3 = PlayerState::default();

        match opp_hands {
            Some([h1, h2, h3]) => {
                p1.hand = h1;
                p2.hand = h2;
                p3.hand = h3;
            }
            None => {
                p1.unknown_tiles = 13;
                p2.unknown_tiles = 13;
                p3.unknown_tiles = 13;
            }
        }

        p1.has_discarded = true;
        p1.discards
            .push(mk_discard(Tile34(17), false, false, false, 1));
        p1.furiten.record_own_discard(Tile34(17));
        p1.furiten.temp_furiten = hidden_furiten;

        p2.has_discarded = true;
        p2.discards
            .push(mk_discard(Tile34(26), false, false, false, 2));
        p2.furiten.record_own_discard(Tile34(26));

        p3.has_discarded = true;
        p3.discards
            .push(mk_discard(Tile34(4), false, false, false, 3)); // 5m active claim discard
        p3.furiten.record_own_discard(Tile34(4));

        let mut ks = KyokuState::new_from_stream(
            rules,
            0,
            1,
            0,
            0,
            1,
            [25_000; 4],
            Tile34(27), // E dora marker
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 66;
        ks.global_turn_counter = 4;
        ks.phase = DecisionPhase::Claim {
            discarder: 3,
            tile: Tile34(4),
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        ks.claim_responses = [None, hidden_claim, Some(Action::PASS), Some(Action::PASS)];
        ks.attach_search_wall(Wall::from_seed(wall_seed, 99));
        ks
    };

    let ks_a = mk_common_state(
        Some([
            HandCounts::from_tenhou_str("55m123p456s22334z").unwrap(), // Seat 1 could Pon 5m in true world A.
            HandCounts::from_tenhou_str("112233m4455p667z").unwrap(),
            HandCounts::from_tenhou_str("667788m1122s335z").unwrap(),
        ]),
        1001,
        true,
        None, // Seat 1 has pending claim in omniscient world A
    );
    let ks_b = mk_common_state(
        Some([
            HandCounts::from_tenhou_str("123789m789p4455z").unwrap(), // Completely different hidden hands in world B.
            HandCounts::from_tenhou_str("456m123s5566777z").unwrap(),
            HandCounts::from_tenhou_str("147m258p369s2346z").unwrap(),
        ]),
        9_999_999,
        false,
        Some(Action::PASS),
    );
    let ks_partial = mk_common_state(None, 555_555, false, Some(Action::PASS));

    let search_cfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 8,
        top_k_candidates: 4,
        sampler: BeliefSamplerConfig {
            num_worlds: 16,
            gibbs_sweeps: 2,
            prior_temperature: 1.0,
            riichi_resample_tries: 12,
        },
        seed: 20261211,
        ..Default::default()
    };

    let res_a = PosteriorSearchEngine::search_or_greedy(
        &engine,
        &ks_a,
        0,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        &search_cfg,
    );
    let res_b = PosteriorSearchEngine::search_or_greedy(
        &engine,
        &ks_b,
        0,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        &search_cfg,
    );
    let res_partial = PosteriorSearchEngine::search_or_greedy(
        &engine,
        &ks_partial,
        0,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        &search_cfg,
    );

    assert_eq!(res_a.num_worlds_evaluated, 16);
    for other in [&res_b, &res_partial] {
        assert_eq!(res_a.chosen_action, other.chosen_action);
        assert_eq!(res_a.trigger_reason, other.trigger_reason);
        assert_eq!(res_a.num_worlds_evaluated, other.num_worlds_evaluated);
        assert_eq!(res_a.candidates.len(), other.candidates.len());
        for (ca, cb) in res_a.candidates.iter().zip(other.candidates.iter()) {
            assert_eq!(ca.action, cb.action);
            assert_eq!(ca.prior_prob.to_bits(), cb.prior_prob.to_bits());
            assert_eq!(
                ca.mean_rollout_utility.to_bits(),
                cb.mean_rollout_utility.to_bits()
            );
            assert_eq!(ca.score.to_bits(), cb.score.to_bits());
        }
        for a in 0..NUM_ACTIONS {
            assert_eq!(
                res_a.base_output.policy_logits[a].to_bits(),
                other.base_output.policy_logits[a].to_bits()
            );
        }
    }
}

#[test]
fn test_all_last_exact_terminal_minogashi_and_point_threshold() {
    // South 4 (All-Last, `round_wind = 1, kyoku_idx = 3, oya = 3`) under Tenhou Hanchan rules (`[2, 1, 0, -3]`):
    // Seat 1 (`observer_seat = 1`, non-dealer) holds an open Tanyao tenpai (`Chi 234m` + `23p 678p 345s 66s`)
    // worth exactly 1,000 points (1 han 30 fu) on Seat 2's discarded `4p` (`Tile34(12)`).
    let engine = make_smoke_engine(31415);

    let build_all_last_claim = |scores: [i32; 4]| -> KyokuState {
        let mut p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("23678p34566s").unwrap(), // 10 tiles, tenpai on 1p/4p (only 4p has Tanyao)
            has_discarded: true,
            ..Default::default()
        };
        p1.melds.push(MeldInfo {
            kind: MeldKind::Chi,
            base_tile: Tile34(1), // 234m
            aka_count: 0,
            from_who: Some(0),
            called_tile: Some(Tile34(1)),
            called_is_aka: false,
        });

        let mut p0 = PlayerState {
            unknown_tiles: 13,
            has_discarded: true,
            any_discard_called: true,
            ..Default::default()
        };
        p0.discards
            .push(mk_discard(Tile34(1), false, true, false, 0)); // 2m called by p1

        let mut p2 = PlayerState {
            unknown_tiles: 13,
            has_discarded: true,
            ..Default::default()
        };
        p2.discards
            .push(mk_discard(Tile34(12), false, false, false, 1)); // 4p discarded by Toimen (Seat 2)

        let p3 = PlayerState {
            unknown_tiles: 13,
            ..Default::default()
        };

        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            1, // South
            3, // South 4 (`oya = 3`)
            0,
            0,
            3,
            scores,
            Tile34::E, // Dora = S (0 dora in Seat 1's Tanyao hand)
            [p0, p1, p2, p3],
        );
        ks.any_call_or_kan = true;
        ks.live_remaining = 68;
        ks.global_turn_counter = 2;
        ks.phase = DecisionPhase::Claim {
            discarder: 2,
            tile: Tile34(12), // 4p
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        ks
    };

    let cfg = SearchConfig {
        horizon_decisions: 6,
        sampler: BeliefSamplerConfig {
            num_worlds: 16,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 8,
        },
        seed: 8888,
        ..Default::default()
    };

    // Case A (Minogashi must reject locked-4th-place 1,000-pt Ron):
    // Scores `[36_000, 17_000, 23_000, 24_000]`:
    // Winning 1,000 pts off Seat 2 yields `[36_000, 18_000, 22_000, 24_000]` -> Game Over (`36,000 >= 30,000`, non-oya win),
    // locking Seat 1 in 4th place (`-3.0` exact Tenhou utility)
    let ks_locked_4th = build_all_last_claim([36_000, 17_000, 23_000, 24_000]);
    let mask_4th = ks_locked_4th.legal_actions(1);
    assert!(mask_4th.contains(Action::HORA));
    assert!(mask_4th.contains(Action::PASS));

    let res_minogashi = PosteriorSearchEngine::search_or_greedy(
        &engine,
        &ks_locked_4th,
        1,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        &cfg,
    );
    assert_eq!(
        res_minogashi.trigger_reason,
        Some(TriggerReason::MinogashiCheck)
    );
    assert_eq!(res_minogashi.num_worlds_evaluated, 16);

    let hora_4th = res_minogashi
        .candidates
        .iter()
        .find(|c| c.action == Action::HORA)
        .expect("HORA must be evaluated");
    let pass_4th = res_minogashi
        .candidates
        .iter()
        .find(|c| c.action == Action::PASS)
        .expect("PASS must be evaluated");

    assert!(
        (hora_4th.mean_rollout_utility - (-3.0)).abs() < 1e-6,
        "1,000-pt Ron locking 4th place must settle exact -3.0 utility, got {}",
        hora_4th.mean_rollout_utility
    );
    assert!(
        pass_4th.mean_rollout_utility > hora_4th.mean_rollout_utility + 0.5,
        "PASS keeping hand alive must beat locked -3.0, got {} vs {}",
        pass_4th.mean_rollout_utility,
        hora_4th.mean_rollout_utility
    );
    assert_eq!(
        res_minogashi.chosen_action,
        Action::PASS,
        "Search must pass (Minogashi) a cheap Ron that locks 4th place!"
    );

    // Case B (Contrast: 1,000-pt Ron overtakes 1st place and clears 30,000 return_score):
    // Scores `[30_500, 29_800, 20_000, 19_700]`:
    // Winning 1,000 pts off Seat 2 yields `[30_500, 30_800, 19_000, 19_700]` -> Game Over in 1st place (`+2.0` utility).
    let ks_clinch_1st = build_all_last_claim([30_500, 29_800, 20_000, 19_700]);
    let res_clinch = PosteriorSearchEngine::search_or_greedy(
        &engine,
        &ks_clinch_1st,
        1,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        &cfg,
    );
    assert_eq!(
        res_clinch.trigger_reason,
        Some(TriggerReason::MinogashiCheck)
    );
    let hora_1st = res_clinch
        .candidates
        .iter()
        .find(|c| c.action == Action::HORA)
        .expect("HORA must be evaluated");
    assert!(
        (hora_1st.mean_rollout_utility - 2.0).abs() < 1e-6,
        "1,000-pt Ron clinching 1st place must settle exact +2.0 utility, got {}",
        hora_1st.mean_rollout_utility
    );
    assert_eq!(
        res_clinch.chosen_action,
        Action::HORA,
        "Search must take HORA when 1,000-pt Ron clinches 1st place!"
    );
}

#[test]
fn test_trigger_reasons_and_posterior_ownership_shift() {
    // 1. Verify all 4 `TriggerReason` branches and forced/finished non-trigger guards.
    let p0 = PlayerState {
        hand: HandCounts::from_tenhou_str("123456m23456p112z").unwrap(),
        last_drawn: Some((Tile34(28), false)),
        ..Default::default()
    };
    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0, // East 1
        0,
        0,
        0,
        0,
        [25_000; 4],
        Tile34(0),
        [
            p0,
            PlayerState {
                unknown_tiles: 13,
                ..Default::default()
            },
            PlayerState {
                unknown_tiles: 13,
                ..Default::default()
            },
            PlayerState {
                unknown_tiles: 13,
                ..Default::default()
            },
        ],
    );

    let mut mask = LegalActionMask::EMPTY;
    mask.set(Action(0));
    mask.set(Action(1));

    let mut sharp_out = InferenceOutput {
        policy_logits: [0.0; NUM_ACTIONS],
        masked_log_probs: [f32::NEG_INFINITY; NUM_ACTIONS],
        probs: [0.0; NUM_ACTIONS],
        v_dp: [0.0; 4],
        table_v_dp: [0.0; 4],
        table_expected_utility: 0.0,
        kyoku_delta_ev: 0.0,
        expected_utility: 0.0,
        advantages: [0.0; NUM_ACTIONS],
        opp_wait_probs: [[0.05; 34]; 3],
        opp_owns_probs: [[0.25; 34]; 3],
        oracle_v_dp: None,
    };
    sharp_out.probs[0] = 0.96;
    sharp_out.probs[1] = 0.04;
    sharp_out.masked_log_probs[0] = 0.96f32.ln();
    sharp_out.masked_log_probs[1] = 0.04f32.ln();

    let trig_cfg = SearchTriggerConfig::default();

    // Low entropy (0.168 nats < 0.55) and wide gap (0.92 > 0.22) in East 1 -> does not trigger.
    assert_eq!(
        should_trigger_search(&ks, 0, mask, &sharp_out, &trig_cfg),
        None
    );

    // Single forced action never triggers
    let mut single_mask = LegalActionMask::EMPTY;
    single_mask.set(Action(0));
    assert_eq!(
        should_trigger_search(&ks, 0, single_mask, &sharp_out, &trig_cfg),
        None
    );

    // Close top-2 margin with 2 actions where entropy (0.68 nats) < default min_entropy_nats (0.85):
    let mut margin_out = sharp_out.clone();
    margin_out.probs[0] = 0.58;
    margin_out.probs[1] = 0.42;
    margin_out.masked_log_probs[0] = 0.58f32.ln();
    margin_out.masked_log_probs[1] = 0.42f32.ln();
    assert_eq!(
        should_trigger_search(&ks, 0, mask, &margin_out, &trig_cfg),
        Some(TriggerReason::CloseTop2Margin)
    );
    // With lowered min_entropy_nats (0.55), 0.68 nats triggers HighPolicyEntropy.
    let low_ent_cfg = SearchTriggerConfig {
        min_entropy_nats: 0.55,
        ..trig_cfg
    };
    assert_eq!(
        should_trigger_search(&ks, 0, mask, &margin_out, &low_ent_cfg),
        Some(TriggerReason::HighPolicyEntropy)
    );

    // In South 4 close race (`[28_000, 26_000, 24_000, 22_000]`):
    // - Ultra-sharp policy (`top1 = 0.96 >= 0.85`) is skipped by `max_skip_top1_prob = 0.85` fast-path
    // - Moderately confident policy (`top1 = 0.78 < 0.85`, gap `0.56 > 0.22`, ent `0.53 < 0.85`) triggers `AllLastRankBoundary`
    ks.round_wind = 1;
    ks.kyoku_idx = 3;
    ks.scores = [28_000, 26_000, 24_000, 22_000];
    assert_eq!(
        should_trigger_search(&ks, 0, mask, &sharp_out, &trig_cfg),
        None
    );
    let mut mod_out = sharp_out.clone();
    mod_out.probs[0] = 0.78;
    mod_out.probs[1] = 0.22;
    mod_out.masked_log_probs[0] = 0.78f32.ln();
    mod_out.masked_log_probs[1] = 0.22f32.ln();
    assert_eq!(
        should_trigger_search(&ks, 0, mask, &mod_out, &trig_cfg),
        Some(TriggerReason::AllLastRankBoundary)
    );

    // 2. Verify AuxHiddenHead ownership posterior strongly shifts opponent tile sampling toward high-prob tiles
    let mut biased_out = sharp_out;
    biased_out.opp_owns_probs = [[0.02; 34]; 3];
    biased_out.opp_owns_probs[0][Tile34::P.index()] = 0.98; // Shimocha (Seat 1) strongly predicted to hold Haku (P).

    let mut rng = ChaCha8Rng::seed_from_u64(12345);
    let worlds = sample_consistent_worlds(
        &ks,
        0,
        &biased_out,
        &BeliefSamplerConfig {
            num_worlds: 64,
            gibbs_sweeps: 2,
            prior_temperature: 0.5,
            riichi_resample_tries: 8,
        },
        &mut rng,
    );
    let shimocha_p_copies: usize = worlds
        .iter()
        .map(|w| w.sampled_hands[1].counts[Tile34::P.index()] as usize)
        .sum();
    let baseline_f_copies: usize = worlds
        .iter()
        .map(|w| w.sampled_hands[1].counts[Tile34::F.index()] as usize)
        .sum();
    assert!(
        shimocha_p_copies > baseline_f_copies * 3,
        "High AuxHiddenHead ownership prior must shift sampled hands: P={shimocha_p_copies} vs F={baseline_f_copies}"
    );
}
