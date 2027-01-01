use super::*;

#[test]
fn test_v2_ring_probe_search_non_cheating_parent_invariance_and_minogashi() {
    use janri_core::{NUM_V2_ACTIONS, V2Action, V2LegalMask, V2TileFamily};
    use janri_nn::V2_DEFAULT_EVAL_ALPHA;
    use janri_obs::V2EntityObs;

    let engine = make_v2_smoke_engine(20261218);
    let rules = RulesetConfig::tenhou_hanchan();

    // 1. Pre-warm a parent V2RingHistory with 2 historical frames, then verify:
    //    (a) `search_v2_with_ring` commits exactly 1 frame (+1 step) to `parent_ring` without
    //        corrupting `parent_ring`'s historical KV slots from speculative `V2RingProbe` branches;
    //    (b) `search_v2_with_ring` produces 100% BIT-identical outputs across worlds with different
    //        hidden opponent hands / walls / furiten flags;
    //    (c) All-Last Minogashi rejects a locked-4th-place 1,000-pt Ron (`-3.0`) in favor of `PASS`,
    //        and clinches 1st place (`+2.0`) when 1,000-pt Ron overtakes the leader
    let build_all_last_claim = |scores: [i32; 4], hidden_wall_seed: u64| -> KyokuState {
        let mut p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("23678p34566s").unwrap(),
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
            .push(mk_discard(Tile34(1), false, true, false, 0));
        let mut p2 = PlayerState {
            unknown_tiles: 13,
            has_discarded: true,
            ..Default::default()
        };
        p2.discards
            .push(mk_discard(Tile34(12), false, false, false, 1)); // 4p discarded by Seat 2
        let p3 = PlayerState {
            unknown_tiles: 13,
            ..Default::default()
        };

        let mut ks =
            KyokuState::new_from_stream(rules, 1, 3, 0, 0, 3, scores, Tile34::E, [p0, p1, p2, p3]);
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
        ks.attach_search_wall(Wall::from_seed(hidden_wall_seed, 77));
        ks
    };

    let ks_4th_a = build_all_last_claim([36_000, 17_000, 23_000, 24_000], 111);
    let ks_4th_b = build_all_last_claim([36_000, 17_000, 23_000, 24_000], 999_999);
    let mask_v2 = ks_4th_a.legal_v2_actions(1);
    let ron_4p = V2Action::from_tile_family(Tile34(12), V2TileFamily::Ron);
    assert!(mask_v2.contains(ron_4p));
    assert!(mask_v2.contains(V2Action::PASS));

    let prep_ring = || -> janri_nn::V2RingHistory {
        let mut r = engine.v2_new_ring();
        let pre_obs = V2EntityObs::encode(
            &ks_4th_a,
            1,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let _ = engine.v2_forward_with_ring(
            &mut r,
            &pre_obs,
            None,
            V2LegalMask::NOOP_ONLY,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        assert_eq!(r.total_steps(), 1);
        r
    };

    let cfg = SearchConfig {
        horizon_decisions: 5,
        top_k_candidates: 3,
        sampler: BeliefSamplerConfig {
            num_worlds: 8,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 6,
        },
        seed: 2026_1218,
        ..Default::default()
    };

    let mut ring_a = prep_ring();
    let mut ring_b = prep_ring();
    let mut ring_ref = prep_ring();

    let res_a = PosteriorSearchEngine::search_v2_with_ring(
        &engine,
        &mut ring_a,
        &ks_4th_a,
        1,
        mask_v2,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        &cfg,
    );
    let res_b = PosteriorSearchEngine::search_v2_with_ring(
        &engine,
        &mut ring_b,
        &ks_4th_b,
        1,
        mask_v2,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        &cfg,
    );

    assert_eq!(ring_a.total_steps(), 2);
    assert_eq!(res_a.trigger_reason, Some(TriggerReason::MinogashiCheck));
    assert_eq!(res_a.num_worlds_evaluated, 8);
    assert_eq!(res_a.chosen_action, V2Action::PASS);
    assert_eq!(res_a.chosen_action, res_b.chosen_action);
    for i in 0..NUM_V2_ACTIONS {
        assert_eq!(
            res_a.base_output.policy_logits[i].to_bits(),
            res_b.base_output.policy_logits[i].to_bits()
        );
    }

    // Verify `ring_a` after 8x2 speculative `V2RingProbe` branches matches `ring_ref` with 0 probes.
    let root_obs = V2EntityObs::encode(
        &ks_4th_a,
        1,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        false,
    );
    let _ = engine.v2_forward_with_ring(
        &mut ring_ref,
        &root_obs,
        None,
        mask_v2,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        true,
    );
    let next_after_a = engine.v2_forward_with_ring(
        &mut ring_a,
        &root_obs,
        None,
        mask_v2,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        false,
    );
    let next_after_ref = engine.v2_forward_with_ring(
        &mut ring_ref,
        &root_obs,
        None,
        mask_v2,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        false,
    );
    for i in 0..NUM_V2_ACTIONS {
        assert_eq!(
            next_after_a.policy_logits[i].to_bits(),
            next_after_ref.policy_logits[i].to_bits(),
            "V2RingProbe rollout mutated parent_ring at action {i}"
        );
    }

    // Contrast: 1,000-pt Ron clinching 1st place (`+2.0` utility) must select `ron_4p`.
    let ks_clinch = build_all_last_claim([30_500, 29_800, 20_000, 19_700], 222);
    let mut ring_clinch = prep_ring();
    let res_clinch = PosteriorSearchEngine::search_v2_with_ring(
        &engine,
        &mut ring_clinch,
        &ks_clinch,
        1,
        ks_clinch.legal_v2_actions(1),
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        &cfg,
    );
    assert_eq!(res_clinch.chosen_action, ron_4p);
}

#[test]
fn test_v2_search_batched_ring_pool_riichi_candidate_and_slot_isolation() {
    use janri_core::{GameState, V2DecodedAction, V2LegalMask};
    use janri_nn::V2_DEFAULT_EVAL_ALPHA;
    use janri_obs::V2EntityObs;

    let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2_026_122_305);
    let use_cuda = InferenceEngine::cuda_is_available();
    let engine = InferenceEngine::from_weights(weights, use_cuda, use_cuda).unwrap();

    // Pre-allocate and populate user pool slot `0` (simulating `eval-duplicate` active table slots)
    // to prove `search_v2_with_context`'s ephemeral lease never overwrites user slots
    engine.v2_pool_init(4);
    let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 31415);
    let mut ks = gs.kyoku.clone();
    // Give seat 0 a 14-tile tenpai hand (`123m 456p 789s 23p 55z` + `9m` drawn) so `Riichi*` is legal.
    ks.players[0].hand = HandCounts::from_tenhou_str("1239m23456p789s55z").unwrap();
    ks.players[0].last_drawn = Some((Tile34(8), false));
    ks.phase = DecisionPhase::SelfTurn { actor: 0 };
    let legal = ks.legal_v2_actions(0);
    assert!(
        legal.iter().any(|a| matches!(
            a.decode(),
            Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
        )),
        "expected at least one legal atomic Riichi candidate"
    );

    let user_obs = V2EntityObs::encode(
        &ks,
        0,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        false,
    );
    let _ = engine.v2_pool_forward_batch(
        &[0],
        true,
        &[user_obs],
        None,
        &[legal],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let before_peek = engine.v2_pool_forward_batch(
        &[0],
        false,
        &[user_obs],
        None,
        &[legal],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );

    let scfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 6,
        top_k_candidates: 2,
        sampler: BeliefSamplerConfig {
            num_worlds: 4,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 8,
        },
        seed: 2026,
        ..Default::default()
    };

    let mut hero_ring = engine.v2_new_ring();
    let gating = InferenceGatingConfig {
        deal_in_risk_penalty: 0.25,
        enable_all_last_minogashi_gate: true,
    };

    let t0 = std::time::Instant::now();
    let res = PosteriorSearchEngine::search_v2_with_gating(
        &engine,
        &mut hero_ring,
        &ks,
        0,
        legal,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        gating,
        &scfg,
    );
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(res.num_worlds_evaluated, 4);
    assert_eq!(hero_ring.total_steps, 1);
    assert!(legal.contains(res.chosen_action));
    assert!(
        res.candidates.iter().any(|c| matches!(
            c.action.decode(),
            Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
        )),
        "select_v2_root_candidates must always preserve at least one legal Riichi* action (got {:?}, {:.1}ms)",
        res.candidates,
        elapsed_ms
    );

    // Verify 0-ULP parity between `search_v2_with_gating` (host `V2RingHistory`) and
    // `search_v2_from_committed_pool_slot` (on-GPU committed user pool slot `0`, zero PCIe KV copy)
    let mut slot0_ring = engine.v2_new_ring();
    let slot0_base_out = engine.v2_forward_with_ring(
        &mut slot0_ring,
        &user_obs,
        None,
        legal,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        true,
    );
    engine.v2_pool_reset_slots(&[0]);
    let pool_base_outs = engine.v2_pool_forward_batch(
        &[0],
        true,
        &[user_obs],
        None,
        &[legal],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let res_pool = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
        &engine,
        0,
        pool_base_outs.into_iter().next().unwrap(),
        &ks,
        0,
        legal,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        gating,
        &scfg,
    );
    assert_eq!(res_pool.chosen_action, res.chosen_action);
    assert_eq!(res_pool.candidates.len(), res.candidates.len());
    for (ca, cb) in res_pool.candidates.iter().zip(res.candidates.iter()) {
        assert_eq!(ca.action, cb.action);
        assert_eq!(ca.score.to_bits(), cb.score.to_bits());
        assert_eq!(
            ca.mean_rollout_utility.to_bits(),
            cb.mean_rollout_utility.to_bits()
        );
    }
    assert_eq!(
        slot0_base_out.expected_utility.to_bits(),
        res.base_output.expected_utility.to_bits()
    );

    // Verify user slot `0` was 100% untouched by ephemeral search slots.
    let after_peek = engine.v2_pool_forward_batch(
        &[0],
        false,
        &[user_obs],
        None,
        &[V2LegalMask::NOOP_ONLY],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let before_noop = engine.v2_pool_forward_batch(
        &[0],
        false,
        &[user_obs],
        None,
        &[V2LegalMask::NOOP_ONLY],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    assert_eq!(after_peek[0].v_dp, before_peek[0].v_dp);
    assert_eq!(after_peek[0].v_dp, before_noop[0].v_dp);
}

#[test]
fn test_v2_search_hard_invariants_concurrency_bit_parity_and_anti_spoiler_blindness() {
    use janri_core::{GameState, V2Action, V2LegalMask, V2TileFamily};
    use janri_nn::{V2_DEFAULT_EVAL_ALPHA, v2_gated_action_score};
    use janri_obs::V2EntityObs;
    use std::sync::{Arc, Barrier};

    let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2_026_122_399);
    let use_cuda = InferenceEngine::cuda_is_available();
    let engine = Arc::new(InferenceEngine::from_weights(weights, use_cuda, false).unwrap());

    // ---- Invariant A: Anti-spoiler blindness invariance ----
    // Two `KyokuState`s with 100% identical public state & hero hand (`seat = 0`), but completely
    // different hidden opponent closed hands & unseen wall order, must produce 0-ULP identical
    // `chosen_action`, `base_output`, and per-candidate rollout scores
    let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 77_889);
    let mut ks_a = gs.kyoku.clone();
    ks_a.players[0].hand = HandCounts::from_tenhou_str("1237m23456p678s55z").unwrap();
    ks_a.players[0].last_drawn = Some((Tile34(6), false));
    ks_a.phase = DecisionPhase::SelfTurn { actor: 0 };

    let mut ks_b = ks_a.clone();
    // Replace opponent closed hands (`seats 1..=3`) with completely different hidden tiles
    // (tenpai pinfu hands vs honor/terminal hands) without altering any public discard or meld
    ks_a.players[1].hand = HandCounts::from_tenhou_str("234m345p234s2234z").unwrap();
    ks_a.players[2].hand = HandCounts::from_tenhou_str("567m678p345s6677z").unwrap();
    ks_a.players[3].hand = HandCounts::from_tenhou_str("789m112p789s1144z").unwrap();

    ks_b.players[1].hand = HandCounts::from_tenhou_str("1199m1199p1199s1z").unwrap();
    ks_b.players[2].hand = HandCounts::from_tenhou_str("2288m2288p2288s2z").unwrap();
    ks_b.players[3].hand = HandCounts::from_tenhou_str("3344m4477p3344s3z").unwrap();

    let legal0 = ks_a.legal_v2_actions(0);
    assert_eq!(legal0, ks_b.legal_v2_actions(0));
    let scfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 6,
        top_k_candidates: 3,
        sampler: BeliefSamplerConfig {
            num_worlds: 4,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 8,
        },
        seed: 99_101,
        ..Default::default()
    };
    let gating = InferenceGatingConfig {
        deal_in_risk_penalty: 1.5,
        enable_all_last_minogashi_gate: true,
    };

    let mut ring_a = engine.v2_new_ring();
    let mut ring_b = engine.v2_new_ring();
    let res_a = PosteriorSearchEngine::search_v2_with_gating(
        &engine,
        &mut ring_a,
        &ks_a,
        0,
        legal0,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        gating,
        &scfg,
    );
    let res_b = PosteriorSearchEngine::search_v2_with_gating(
        &engine,
        &mut ring_b,
        &ks_b,
        0,
        legal0,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        gating,
        &scfg,
    );
    assert_eq!(res_a.num_worlds_evaluated, 4);
    assert_eq!(res_a.chosen_action, res_b.chosen_action);
    assert_eq!(res_a.candidates.len(), res_b.candidates.len());
    for (ca, cb) in res_a.candidates.iter().zip(res_b.candidates.iter()) {
        assert_eq!(ca.action, cb.action);
        assert_eq!(
            ca.score.to_bits(),
            cb.score.to_bits(),
            "Hidden opponent hand spoiler leaked into blind V2 search candidate {:?}!",
            ca.action
        );
        assert_eq!(
            ca.mean_rollout_utility.to_bits(),
            cb.mean_rollout_utility.to_bits()
        );
    }

    // Verify `v2_gated_action_score` explicitly penalizes dangerous tiles at root candidate selection.
    let mut synth_out = *res_a.base_output.clone();
    let act_7m = V2Action::from_tile_family(Tile34(6), V2TileFamily::Tsumogiri);
    let act_1m = V2Action::from_tile_family(Tile34(0), V2TileFamily::Tedashi);
    assert!(legal0.contains(act_7m) && legal0.contains(act_1m));
    synth_out.masked_log_probs[act_7m.index()] = -0.50;
    synth_out.masked_log_probs[act_1m.index()] = -0.80;
    synth_out.opp_danger_probs = [[0.0; 34]; 3];
    synth_out.opp_danger_probs[0][6] = 0.90; // `7m` has 90% deal-in danger
    let g_7m = v2_gated_action_score(
        &ks_a,
        0,
        legal0,
        &synth_out,
        act_7m,
        InferenceGatingConfig {
            deal_in_risk_penalty: 1.0,
            enable_all_last_minogashi_gate: false,
        },
    );
    let g_1m = v2_gated_action_score(
        &ks_a,
        0,
        legal0,
        &synth_out,
        act_1m,
        InferenceGatingConfig {
            deal_in_risk_penalty: 1.0,
            enable_all_last_minogashi_gate: false,
        },
    );
    assert!(
        g_1m > g_7m,
        "deal_in_risk_penalty must demote 90%-danger 7m ({g_7m}) below safe 1m ({g_1m})"
    );

    // ---- Invariant B: 8-thread concurrent scratch-slot (`0` & `1`) + `search_v2_with_gating` 0-ULP parity ----
    let num_jobs = 8usize;
    let mut job_states = Vec::with_capacity(num_jobs);
    let mut expected_rings = Vec::with_capacity(num_jobs);
    let mut expected_probes = Vec::with_capacity(num_jobs);
    let mut expected_searches = Vec::with_capacity(num_jobs);

    for j in 0..num_jobs {
        let gsj = GameState::new(RulesetConfig::tenhou_hanchan(), 50_000 + (j as u64) * 137);
        let ksj = gsj.kyoku;
        let seat = match ksj.phase {
            DecisionPhase::SelfTurn { actor } => actor,
            _ => 0,
        };
        let mask = ksj.legal_v2_actions(seat);
        let obs = V2EntityObs::encode(
            &ksj,
            seat,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );

        // Sequential ground truth: 2 committed ring steps + 1 probe step + 1 full rollout search
        let mut ref_ring = engine.v2_new_ring();
        let _ = engine.v2_forward_with_ring(
            &mut ref_ring,
            &obs,
            None,
            V2LegalMask::NOOP_ONLY,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let probe_out = {
            let mut probe = ref_ring.probe();
            engine.v2_probe_with_ring(
                &mut probe,
                &obs,
                None,
                mask,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
            )
        };
        let s_res = PosteriorSearchEngine::search_v2_with_gating(
            &engine,
            &mut ref_ring,
            &ksj,
            seat,
            mask,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            InferenceGatingConfig::default(),
            &SearchConfig {
                force_trigger: true,
                horizon_decisions: 3,
                top_k_candidates: 2,
                sampler: BeliefSamplerConfig {
                    num_worlds: 2,
                    gibbs_sweeps: 0,
                    prior_temperature: 1.0,
                    riichi_resample_tries: 4,
                },
                seed: 7_000 + (j as u64),
                ..Default::default()
            },
        );
        job_states.push((ksj, seat, mask, obs));
        expected_rings.push(ref_ring);
        expected_probes.push(probe_out.v_dp);
        expected_searches.push((
            s_res.chosen_action,
            s_res
                .candidates
                .iter()
                .map(|c| c.score.to_bits())
                .collect::<Vec<u32>>(),
        ));
    }

    let barrier = Barrier::new(num_jobs);
    let par_results: Vec<_> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(num_jobs);
        for (j, (ksj, seat, mask, obs)) in job_states.iter().enumerate() {
            let eng = Arc::clone(&engine);
            let bar = &barrier;
            handles.push(scope.spawn(move || {
                let mut ring = eng.v2_new_ring();
                bar.wait();
                let _ = eng.v2_forward_with_ring(
                    &mut ring,
                    obs,
                    None,
                    V2LegalMask::NOOP_ONLY,
                    janri_core::V2RewardCond::TENHOU_ORIGIN,
                    true,
                );
                let probe_out = {
                    let mut probe = ring.probe();
                    eng.v2_probe_with_ring(
                        &mut probe,
                        obs,
                        None,
                        *mask,
                        janri_core::V2RewardCond::TENHOU_ORIGIN,
                    )
                };
                let s_res = PosteriorSearchEngine::search_v2_with_gating(
                    &eng,
                    &mut ring,
                    ksj,
                    *seat,
                    *mask,
                    false,
                    janri_core::V2RewardCond::TENHOU_ORIGIN,
                    V2_DEFAULT_EVAL_ALPHA,
                    InferenceGatingConfig::default(),
                    &SearchConfig {
                        force_trigger: true,
                        horizon_decisions: 3,
                        top_k_candidates: 2,
                        sampler: BeliefSamplerConfig {
                            num_worlds: 2,
                            gibbs_sweeps: 0,
                            prior_temperature: 1.0,
                            riichi_resample_tries: 4,
                        },
                        seed: 7_000 + (j as u64),
                        ..Default::default()
                    },
                );
                (
                    ring,
                    probe_out.v_dp,
                    s_res.chosen_action,
                    s_res
                        .candidates
                        .iter()
                        .map(|c| c.score.to_bits())
                        .collect::<Vec<u32>>(),
                )
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for j in 0..num_jobs {
        let (ref ring, probe_v, chosen, ref scores) = par_results[j];
        assert_eq!(ring.total_steps, expected_rings[j].total_steps);
        for (a, b) in ring.k_cache.iter().zip(expected_rings[j].k_cache.iter()) {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "Concurrent v2_forward_with_ring corrupted KV cache on job {j}"
            );
        }
        for r in 0..4 {
            assert_eq!(
                probe_v[r].to_bits(),
                expected_probes[j][r].to_bits(),
                "Concurrent v2_probe_with_ring race on job {j}"
            );
        }
        assert_eq!(
            chosen, expected_searches[j].0,
            "Concurrent search action race on job {j}"
        );
        assert_eq!(
            *scores, expected_searches[j].1,
            "Concurrent search score race on job {j}"
        );
    }

    // External caller invoking `search_v2_from_committed_pool_slot` on slot `5`
    // without calling `v2_pool_init` beforehand must have slot `5` auto-protected from ephemeral slots
    let (ref ks, seat, mask, ref root_obs) = job_states[0];
    let w_clone = engine.export_weights();
    let fresh_eng = InferenceEngine::from_weights(w_clone.clone(), use_cuda, false).unwrap();
    let ref_eng = InferenceEngine::from_weights(w_clone, use_cuda, false).unwrap();
    ref_eng.v2_pool_init(8);
    let scfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 3,
        top_k_candidates: 2,
        sampler: BeliefSamplerConfig {
            num_worlds: 2,
            gibbs_sweeps: 0,
            prior_temperature: 1.0,
            riichi_resample_tries: 4,
        },
        seed: 7_999,
        ..Default::default()
    };
    let base_fresh = fresh_eng.v2_pool_forward_batch(
        &[5],
        true,
        std::slice::from_ref(root_obs),
        None,
        &[mask],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let base_ref = ref_eng.v2_pool_forward_batch(
        &[5],
        true,
        std::slice::from_ref(root_obs),
        None,
        &[mask],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let s_fresh = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
        &fresh_eng,
        5,
        base_fresh[0].clone(),
        ks,
        seat,
        mask,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        0.003,
        InferenceGatingConfig::default(),
        &scfg,
    );
    let s_ref = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
        &ref_eng,
        5,
        base_ref[0].clone(),
        ks,
        seat,
        mask,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        0.003,
        InferenceGatingConfig::default(),
        &scfg,
    );
    assert_eq!(s_fresh.chosen_action, s_ref.chosen_action);
    let post_fresh = fresh_eng.v2_pool_forward_batch(
        &[5],
        false,
        std::slice::from_ref(root_obs),
        None,
        &[mask],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    let post_ref = ref_eng.v2_pool_forward_batch(
        &[5],
        false,
        std::slice::from_ref(root_obs),
        None,
        &[mask],
        &[janri_core::V2RewardCond::TENHOU_ORIGIN],
    );
    assert_eq!(
        post_fresh[0].v_dp[0].to_bits(),
        post_ref[0].v_dp[0].to_bits(),
        "search_v2_from_committed_pool_slot without prior v2_pool_init clobbered user slot 5!"
    );
}
