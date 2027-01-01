use super::*;

#[test]
fn test_sanma_108_tile_and_kita_physical_conservation_plus_v2_probe_search() {
    use crate::sampler::sample_consistent_worlds_v2_with_audit;
    use janri_core::{NUM_V2_ACTIONS, V2Action};
    use janri_nn::V2_DEFAULT_EVAL_ALPHA;
    use janri_obs::V2EntityObs;
    use janri_shanten::{compute_shanten_for_players, tenpai_waits_mask_for_players};

    let engine = make_sanma_v2_smoke_engine(20261221);
    assert_eq!(engine.config().num_players, 3);

    let mut p0 = PlayerState {
        hand: HandCounts::from_tenhou_str("19m234p2340s34z").unwrap(),
        last_drawn: Some((Tile34::N, false)),
        kita_count: 1,
        kita_turns: smallvec![1],
        ..Default::default()
    };
    p0.melds.push(MeldInfo {
        kind: MeldKind::Pon,
        base_tile: Tile34::E,
        aka_count: 0,
        from_who: Some(2),
        called_tile: Some(Tile34::E),
        called_is_aka: false,
    });

    let mut p1 = PlayerState {
        unknown_tiles: 13,
        is_riichi: true,
        has_discarded: true,
        kita_count: 1,
        kita_turns: smallvec![2],
        ..Default::default()
    };
    p1.discards = smallvec![
        mk_discard(Tile34(8), false, false, false, 2), // 9m
        mk_discard(Tile34(13), true, false, true, 5),  // 5pr (Riichi declare at turn 5)
    ];
    for d in &p1.discards {
        p1.furiten.record_own_discard(d.tile);
    }

    let mut p2 = PlayerState {
        unknown_tiles: 7,
        has_discarded: true,
        any_discard_called: true,
        kita_count: 1,
        kita_turns: smallvec![7],
        ..Default::default()
    };
    p2.melds.push(MeldInfo {
        kind: MeldKind::Ankan,
        base_tile: Tile34::F,
        aka_count: 0,
        from_who: None,
        called_tile: None,
        called_is_aka: false,
    });
    p2.melds.push(MeldInfo {
        kind: MeldKind::Ankan,
        base_tile: Tile34::C,
        aka_count: 0,
        from_who: None,
        called_tile: None,
        called_is_aka: false,
    });
    p2.discards = smallvec![
        mk_discard(Tile34::E, false, true, false, 3), // E (called by Seat 0 Pon)
        mk_discard(Tile34::W, false, false, false, 6), // W (uncalled, post-Riichi)
    ];

    let p3 = PlayerState::default();

    let rules = RulesetConfig::tenhou_sanma_hanchan();
    let mut ks = KyokuState::new_from_stream(
        rules,
        0,
        0,
        1,
        1,
        0,
        [36_000, 34_000, 35_000, 0],
        Tile34(0),
        [p0, p1, p2, p3],
    );
    ks.dora_indicators.push(Tile34(9));
    ks.dora_indicators.push(Tile34(18));
    ks.total_kans = 2;
    ks.kan_owners_mask = 1 << 2;
    ks.any_call_or_kan = true;
    ks.live_remaining = 46;
    ks.global_turn_counter = 8;
    ks.phase = DecisionPhase::SelfTurn { actor: 0 };

    let mask = ks.legal_v2_actions(0);
    assert!(mask.contains(V2Action::KITA));

    let mut parent_ring = engine.v2_new_ring();
    let root_obs = V2EntityObs::encode(
        &ks,
        0,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        false,
    );
    let base_out = engine.v2_forward_with_ring(
        &mut parent_ring,
        &root_obs,
        None,
        mask,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        false,
    );

    let sampler_cfg = BeliefSamplerConfig {
        num_worlds: 24,
        gibbs_sweeps: 3,
        prior_temperature: 1.0,
        riichi_resample_tries: 24,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(20261221);
    let (worlds, audits) =
        sample_consistent_worlds_v2_with_audit(&ks, 0, &base_out, &sampler_cfg, &mut rng);
    assert_eq!(worlds.len(), 24);
    assert_eq!(audits.len(), 24);

    for (w_idx, (world, audit)) in worlds.iter().zip(audits.iter()).enumerate() {
        assert_eq!(world.sampled_hands[0], ks.players[0].hand);
        assert_eq!(world.sampled_hands[0].total_tiles(), 11);
        assert_eq!(world.sampled_hands[1].total_tiles(), 13);
        assert_eq!(world.sampled_hands[2].total_tiles(), 7);
        assert_eq!(world.sampled_hands[3].total_tiles(), 0);

        for opp_hand in &world.sampled_hands[1..=2] {
            assert_eq!(&opp_hand.counts[1..=7], &[0u8; 7]);
            assert_eq!(opp_hand.counts[Tile34::N.index()], 0);
        }

        assert!(
            world.riichi_constraints_satisfied,
            "Sanma world {w_idx} failed Riichi tenpai/non-furiten constraint"
        );
        assert_eq!(
            compute_shanten_for_players(&world.sampled_hands[1].counts, 0, 3),
            0
        );
        let s1_waits = tenpai_waits_mask_for_players(&world.sampled_hands[1].counts, 0, 3);
        assert_ne!(s1_waits, 0);
        assert_eq!(s1_waits & ((1u64 << 8) | (1u64 << 13)), 0);

        assert_eq!(audit.rinshan_drawn, 5);
        assert_eq!(audit.dora_revealed, 3);
        assert_eq!(audit.live_end, 89);
        assert_eq!(audit.live_cursor, 43);
        assert_eq!(world.sampled_wall.num_players(), 3);
        assert_eq!(world.sampled_wall.live_remaining(), 46);
        assert_eq!(
            world.sampled_wall.dora_indicators().as_slice(),
            &[Tile34(0), Tile34(9), Tile34(18)]
        );

        let mut seen_136 = [0u8; 136];
        for &c in &audit.tiles[..108] {
            assert!(c.tile34().is_sanma_tile());
            seen_136[c.0 as usize] += 1;
        }
        for (id, &cnt) in seen_136.iter().enumerate() {
            let expected = u8::from(!(4..32).contains(&id));
            assert_eq!(
                cnt, expected,
                "Sanma 108-card permutation broken at Tile136({id}) in world {w_idx}"
            );
        }
    }

    let search_cfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 4,
        top_k_candidates: 3,
        sampler: BeliefSamplerConfig {
            num_worlds: 4,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 8,
        },
        seed: 777,
        ..Default::default()
    };
    let mut ring_search = engine.v2_new_ring();
    let mut ring_ref = engine.v2_new_ring();
    let res = PosteriorSearchEngine::search_v2_with_ring(
        &engine,
        &mut ring_search,
        &ks,
        0,
        mask,
        false,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        &search_cfg,
    );
    assert_eq!(res.num_worlds_evaluated, 4);
    assert!(mask.contains(res.chosen_action));
    assert!(
        res.candidates.iter().any(|c| c.action == V2Action::KITA),
        "KITA must always be evaluated among Sanma root search candidates when legal"
    );

    let _ = engine.v2_forward_with_ring(
        &mut ring_ref,
        &root_obs,
        None,
        mask,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        true,
    );
    let probe_a = engine.v2_forward_with_ring(
        &mut ring_search,
        &root_obs,
        None,
        mask,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        false,
    );
    let probe_b = engine.v2_forward_with_ring(
        &mut ring_ref,
        &root_obs,
        None,
        mask,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        false,
    );
    for i in 0..NUM_V2_ACTIONS {
        assert_eq!(
            probe_a.policy_logits[i].to_bits(),
            probe_b.policy_logits[i].to_bits(),
            "Sanma V2RingProbe search mutated parent_ring at action {i}"
        );
    }
}

#[test]
#[allow(clippy::field_reassign_with_default)]
fn test_sanma_kyoku_transition_and_v2_quiet_horizon_hero_sync() {
    use janri_core::{Action, KyokuState, PlayerState, RankWeights, RulesetConfig, V2TableStepper};
    use janri_nn::{
        InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    };
    use janri_obs::PublicObs;
    use janri_shanten::{HandCounts, Tile34};

    // 1. 3-player Sanma South-2 (`round_wind = 1, kyoku_idx = 1` -> `round_num = 4`, not `5`!):
    //    Seat 2 (`observer_seat = 2`, West / non-dealer) holds a 1,000-pt Tsumo (`HORA`) vs discard.
    //    Under Sanma Hanchan (`last_round = 5`), winning South-2 advances to `nr = 5` (South-3, `1, 2`),
    //    Not Game Over. Test both V1 (`build_next_kyoku_public_obs`) and V2 (`encode_table_obs`) leaf paths.
    let rules_3p = RulesetConfig::tenhou_sanma_hanchan();
    let mut s0 = PlayerState::default();
    s0.unknown_tiles = 13;
    let mut s1 = PlayerState::default();
    s1.unknown_tiles = 13;
    let mut s2 = PlayerState::default();
    s2.hand = HandCounts::from_tenhou_str("234p234567s33344z").unwrap(); // West (`3z`) triplet -> Tsumo legal
    s2.last_drawn = Some((Tile34(30), false)); // 4z
    let mut ks_3p = KyokuState::new_from_stream(
        rules_3p,
        1, // South
        1, // South-2 (`oya = 1`)
        0,
        0,
        1,
        [35_000, 35_000, 35_000, 0],
        Tile34(9), // 1p dora ind
        [s0, s1, s2, PlayerState::default()],
    );
    ks_3p.phase = janri_core::DecisionPhase::SelfTurn { actor: 2 };
    ks_3p.live_remaining = 40;
    assert!(ks_3p.legal_actions(2).contains(Action::HORA));

    let mut cfg_v1_3p = ModelConfig::tiny_smoke(ModelGeneration::V1);
    cfg_v1_3p.num_players = 3;
    let mut w_v1_3p = JanriWeights::init(cfg_v1_3p, 301);
    // Zero V1 value head so `build_next_kyoku_public_obs` gives ~`0.0`, whereas false Game Over at `[35000, 34000, 36000]`
    // would return Seat 2's 1st-place Tenhou Sanma utility (`> +1.0`!).
    for t in &mut w_v1_3p.tensors {
        if t.name.starts_with("value.") {
            t.data.fill(0.0);
        }
    }
    let eng_v1_3p = InferenceEngine::from_weights(w_v1_3p, false, false).unwrap();
    let scfg_3p = SearchConfig {
        force_trigger: true,
        horizon_decisions: 1,
        top_k_candidates: 2,
        sampler: BeliefSamplerConfig {
            num_worlds: 2,
            gibbs_sweeps: 0,
            prior_temperature: 1.0,
            riichi_resample_tries: 4,
        },
        seed: 20261223,
        ..Default::default()
    };
    let pub_3p = PublicObs::encode(&ks_3p, 2);
    let base_3p = eng_v1_3p.forward_single(
        &pub_3p,
        None,
        ks_3p.legal_actions(2),
        RankWeights::TENHOU_SANMA,
        InferenceGatingConfig::default(),
    );
    let res_3p = PosteriorSearchEngine::search_with_base_output(
        &eng_v1_3p,
        base_3p,
        &ks_3p,
        2,
        RankWeights::TENHOU_SANMA,
        InferenceGatingConfig::default(),
        &scfg_3p,
    );
    let hora_cand = res_3p
        .candidates
        .iter()
        .find(|c| c.action == Action::HORA)
        .expect("HORA candidate evaluated");
    assert!(
        hora_cand.mean_rollout_utility.abs() < 0.5,
        "Sanma South-2 Tsumo falsely settled as Hanchan Game Over (mean_rollout_utility={}) instead of continuing to South-3!",
        hora_cand.mean_rollout_utility
    );

    // 2. 4-player V2 Search with `horizon_decisions = 2` on a quiet no-claim hand:
    //    Verify post-horizon hero leaf synchronization advances until `observer_seat` receives a
    //    genuine post-root pending frame rather than collapsing all quiet discards onto `base_out.expected_utility`
    let mut cfg_v2 = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg_v2.has_oracle_critic = false;
    let w_v2 = JanriWeights::init(cfg_v2, 202607);
    let eng_v2 = InferenceEngine::from_weights(w_v2, false, false).unwrap();

    let mut p0 = PlayerState::default();
    p0.hand = HandCounts::from_tenhou_str("19m19p19s12345677z").unwrap();
    p0.last_drawn = Some((Tile34(33), false));
    let mut opp_unknown = PlayerState::default();
    opp_unknown.unknown_tiles = 13;
    let mut ks_v2 = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25_000; 4],
        Tile34(0),
        [p0, opp_unknown.clone(), opp_unknown.clone(), opp_unknown],
    );
    ks_v2.live_remaining = 69;
    let stepper_check = V2TableStepper::new(&ks_v2, [true; 4]);
    let legal_v2 = stepper_check.pending_v2_legal_mask(&ks_v2, 0);
    let mut ring0 = eng_v2.v2_new_ring();
    let scfg_v2 = SearchConfig {
        force_trigger: true,
        horizon_decisions: 2,
        top_k_candidates: 3,
        sampler: BeliefSamplerConfig {
            num_worlds: 2,
            gibbs_sweeps: 0,
            prior_temperature: 1.0,
            riichi_resample_tries: 4,
        },
        seed: 99_881,
        ..Default::default()
    };
    let s_v2 = PosteriorSearchEngine::search_v2_with_gating(
        &eng_v2,
        &mut ring0,
        &ks_v2,
        0,
        legal_v2,
        false,
        janri_core::V2RewardCond::TENHOU_ORIGIN,
        0.003,
        InferenceGatingConfig::default(),
        &scfg_v2,
    );
    assert!(s_v2.candidates.len() >= 2);
    let base_u = s_v2.base_output.expected_utility;
    let any_refreshed = s_v2
        .candidates
        .iter()
        .any(|c| (c.mean_rollout_utility - base_u).abs() > 1e-6);
    assert!(
        any_refreshed,
        "V2 search with horizon_decisions=2 fell back to stale pre-root base_out.expected_utility ({base_u}) across all candidates!"
    );
}

#[test]
fn test_sanma_rob_kita_8th_rinshan_conservation_and_self_kita_furiten() {
    use janri_core::{
        DecisionPhase, PlayerState, RulesetConfig, V2Action, V2DecodedAction, V2TileFamily, Wall,
    };
    use janri_shanten::{HandCounts, MeldInfo, MeldKind, Tile34};
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let open_kan = |t: Tile34, from: u8| MeldInfo {
        kind: MeldKind::Daiminkan,
        base_tile: t,
        aka_count: 0,
        from_who: Some(from),
        called_tile: Some(t),
        called_is_aka: false,
    };

    let rules = RulesetConfig::tenhou_sanma_hanchan();
    let mut wall = Wall::from_seed_for_players(20270101, 0, 3);
    for _ in 0..7 {
        assert!(wall.draw_rinshan().is_some());
    }
    assert_eq!(wall.live_remaining(), 48);

    // 4 open Kans (`2p, 3p, 2s, 3s`) + 3 completed Kitas (`2` by seat 1, `1` by seat 2) = `7`
    // actual rinshan draws. Seat 1 draws the 4th `4z` and declares Kita (pending Rob-Kita),
    // while Seat 0 holds Kokushi `19m19p19s1123567z` waiting on `4z` (0 `4z` in closed hand).
    let players = [
        PlayerState {
            hand: HandCounts::from_tenhou_str("19m19p19s1123567z").unwrap(),
            is_riichi: true,
            discards: [mk_discard(Tile34(12), false, false, true, 0)]
                .into_iter()
                .collect(),
            ..Default::default()
        },
        PlayerState {
            hand: HandCounts::from_tenhou_str("456p456s4z").unwrap(),
            last_drawn: Some((Tile34::N, false)),
            kita_count: 2,
            kita_turns: [1u8, 2].into_iter().collect(),
            melds: [open_kan(Tile34(10), 0), open_kan(Tile34(11), 2)]
                .into_iter()
                .collect(),
            ..Default::default()
        },
        PlayerState {
            hand: HandCounts::from_tenhou_str("567p567s8p").unwrap(),
            kita_count: 1,
            kita_turns: [3u8].into_iter().collect(),
            melds: [open_kan(Tile34(19), 0), open_kan(Tile34(20), 1)]
                .into_iter()
                .collect(),
            ..Default::default()
        },
        PlayerState::default(),
    ];

    let mut ks = KyokuState::new_from_stream(
        rules,
        0,
        0,
        0,
        0,
        0, // oya
        [35_000, 35_000, 35_000, 0],
        Tile34(21), // 4s dora indicator
        players,
    );
    // Total visible cards = 14 (seat 0) + 17 (seat 1) + 16 (seat 2) + 1 (dora) = 48;
    // with 13 unrevealed dead-wall slots, exact conserved live wall = 108 - 48 - 13 = 47.
    ks.live_remaining = 47;
    ks.attach_search_wall(wall);
    ks.total_kans = 4;
    ks.execute_kita_without_auto_resolve(1);
    assert!(matches!(
        ks.phase,
        DecisionPhase::Claim {
            discarder: 1,
            tile: Tile34::N,
            is_kita: true,
            ..
        }
    ));
    assert_eq!(ks.total_kita(), 4);

    let legal_claim = ks.legal_v2_actions(0);
    assert!(legal_claim.contains(V2Action::PASS));
    assert!(legal_claim.iter().any(|a| a.decode()
        == Some(V2DecodedAction::Tile {
            tile: Tile34::N,
            family: V2TileFamily::Ron,
        })));

    let mut rng = ChaCha8Rng::seed_from_u64(4242);
    let engine = make_sanma_v2_smoke_engine(20270101);
    let mut ring0 = janri_nn::V2RingHistory::new(&engine.config());
    let obs0 = janri_obs::V2EntityObs::encode(
        &ks,
        0,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        0.003,
        false,
    );
    let base_out = engine.v2_forward_with_ring(
        &mut ring0,
        &obs0,
        None,
        legal_claim,
        janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
        false,
    );
    let worlds = crate::sampler::sample_consistent_worlds_v2(
        &ks,
        0,
        &base_out,
        &BeliefSamplerConfig {
            num_worlds: 4,
            gibbs_sweeps: 0,
            prior_temperature: 1.0,
            riichi_resample_tries: 2,
        },
        &mut rng,
    );
    assert_eq!(worlds.len(), 4);
    for (wi, w) in worlds.iter().enumerate() {
        // Exactly 1 rinshan slot must remain available (7 drawn, NOT 8).
        let mut check_wall = w.sampled_wall.clone();
        assert!(
            check_wall.draw_rinshan().is_some(),
            "world {wi} exhausted all 8 rinshan draws prematurely on pending Rob-Kita!"
        );
        assert!(
            check_wall.draw_rinshan().is_none(),
            "world {wi} had > 1 rinshan slot remaining (expected 7 drawn of 8)!"
        );
        // Rolling out PASS must consume the 8th rinshan draw cleanly without panicking.
        let mut sim = crate::rollout::build_sanitized_world_sim(&ks, 0, w);
        assert_eq!(sim.live_remaining, 47);
        sim.apply_action(0, janri_core::Action::PASS);
        assert_eq!(sim.live_remaining, 46);
    }

    // Verify `public_opponent_furiten_masks` & `recompute_sampled_opponent_furiten` handle
    // post-riichi self-`Kita` and non-riichi same-turn `Kita` temp furiten.
    let mut ks_fur = KyokuState::new_from_stream(
        rules,
        0,
        0,
        0,
        0,
        0, // oya
        [35_000, 35_000, 35_000, 0],
        Tile34(0),
        [
            PlayerState {
                hand: HandCounts::from_tenhou_str("222333444p555s4z").unwrap(),
                is_riichi: true,
                discards: [mk_discard(Tile34(17), false, false, true, 0)]
                    .into_iter()
                    .collect(),
                kita_count: 1,
                kita_turns: [2u8].into_iter().collect(),
                ..Default::default()
            },
            PlayerState {
                hand: HandCounts::from_tenhou_str("222333444p666s4z").unwrap(),
                discards: [mk_discard(Tile34(17), false, false, false, 1)]
                    .into_iter()
                    .collect(),
                ..Default::default()
            },
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks_fur.live_remaining = 40;
    ks_fur.phase = DecisionPhase::SelfTurn { actor: 0 };
    let (_own0, full0) = crate::sampler::public_opponent_furiten_masks(&ks_fur, 0);
    assert_ne!(
        full0 & (1u64 << Tile34::N.0),
        0,
        "post-riichi self-Kita must mark 4z safe in opponent furiten mask"
    );
    let f0 = crate::rollout::recompute_sampled_opponent_furiten(&ks_fur, 0);
    assert!(
        f0.riichi_furiten,
        "post-riichi self-Kita waiting on 4z must set riichi_furiten"
    );
    let f1 = crate::rollout::recompute_sampled_opponent_furiten(&ks_fur, 1);
    assert!(
        f1.temp_furiten,
        "non-riichi opponent waiting on 4z after another seat's Kita must set temp_furiten"
    );
}
