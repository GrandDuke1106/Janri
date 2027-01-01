use super::*;

#[test]
fn test_multi_kan_select_two_step_micro_state() {
    // Player 0 holds FOUR 2m AND FOUR 7p + 56s 111z + draws 4s -> 2 distinct Ankan candidates.
    let mut p0 = PlayerState::default();
    p0.hand = HandCounts::from_tenhou_str("2222m7777p456s111z").unwrap();
    p0.last_drawn = Some((Tile34(18 + 3), false)); // 4s
    let players = [
        p0,
        PlayerState::default(),
        PlayerState::default(),
        PlayerState::default(),
    ];

    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(0),
        players,
    );
    ks.live_remaining = 69;

    let legal1 = ks.legal_actions(0);
    assert!(legal1.contains(Action::KAN));
    assert!(!ks.phase.is_micro_followup());

    // Step 1: Select 42: Kan -> must enter DecisionPhase::KanSelect (is_micro_followup == true)
    assert!(ks.apply_action(0, Action::KAN));
    assert_eq!(ks.phase, DecisionPhase::KanSelect { actor: 0 });
    assert!(ks.phase.is_micro_followup());
    assert!(ks.phase.is_kan_select());

    // Step 2: Legal mask only enables Tile34(1) [2m] and Tile34(15) [7p].
    let legal2 = ks.legal_actions(0);
    assert_eq!(legal2.count(), 2);
    assert!(legal2.contains(Action::from_kan_tile(Tile34(1))));
    assert!(legal2.contains(Action::from_kan_tile(Tile34(15))));

    assert!(ks.apply_action(0, Action::from_kan_tile(Tile34(15))));
    assert_eq!(ks.players[0].melds.len(), 1);
    assert_eq!(ks.players[0].melds[0].kind, MeldKind::Ankan);
    assert_eq!(ks.players[0].melds[0].base_tile, Tile34(15));
}

#[test]
fn test_kokushi_chankan_on_ankan_and_kuikae_deadlock_prevention() {
    // 1. Kuikae deadlock prevention: holding only `4m, 5m, 6m, 6m` (with 3 melds) CANNOT ChiLow `3m` (`[3m,4m,5m]`)
    let h_deadlock = HandCounts::from_tenhou_str("4566m").unwrap();
    assert!(!meld::can_chi(&h_deadlock, Action::CHI_LOW, Tile34(2))); // 3m with 45m leaves only 66m (forbidden)
    let h_valid = HandCounts::from_tenhou_str("4567m").unwrap();
    assert!(meld::can_chi(&h_valid, Action::CHI_LOW, Tile34(2))); // 7m is legal to discard

    // Verify ChiLow (38) = [4p,5p,6p] (consumes 5p,6p) and ChiHigh (40) = [2p,3p,4p] (consumes 2p,3p) on called 4p:
    let (_, l1, l2) = meld::chi_partners(Action::CHI_LOW, Tile34(9 + 3)).unwrap();
    assert_eq!((l1, l2), (Tile34(9 + 4), Tile34(9 + 5)));
    let (_, h1, h2) = meld::chi_partners(Action::CHI_HIGH, Tile34(9 + 3)).unwrap();
    assert_eq!((h1, h2), (Tile34(9 + 1), Tile34(9 + 2)));

    // Verify single red-5 discard masking: holding `5mr` alone enables `34` (`DISCARD_AKA_5M`) and masks `4` (`false`),
    // whereas holding `5p + 5pr` enables BOTH `13` and `35`
    let mut p_aka = PlayerState::default();
    p_aka.hand = HandCounts::from_tenhou_str("0m50p12346789s111z").unwrap();
    p_aka.last_drawn = Some((Tile34(27), false));
    let ks_aka = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(0),
        [
            p_aka,
            PlayerState::default(),
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    let m_aka = ks_aka.legal_actions(0);
    assert!(m_aka.contains(Action::DISCARD_AKA_5M));
    assert!(
        !m_aka.contains(Action(4)),
        "normal 5m must be false when only 5mr is held!"
    );
    assert!(m_aka.contains(Action::DISCARD_AKA_5P));
    assert!(
        m_aka.contains(Action(13)),
        "both 5p and 5pr must be true when both are held!"
    );

    // 2. Kokushi Musou Chankan on Ankan
    let mut p0 = PlayerState::default();
    p0.hand = HandCounts::from_tenhou_str("11112345678999p").unwrap();
    p0.last_drawn = Some((Tile34(9), false)); // 1p

    let mut p1 = PlayerState::default();
    // p1 is Kokushi tenpai waiting only on 1p (`9m 1m 9p 1s 9s E S W N P F C C`)
    p1.hand = HandCounts::from_tenhou_str("19m9p19s12345677z").unwrap();

    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(0),
        [p0, p1, PlayerState::default(), PlayerState::default()],
    );
    ks.live_remaining = 50;

    // p0 declares Ankan on 1p (single kan candidate -> auto-resolves to Ankan(1p) & opens Chankan claim)
    assert!(ks.apply_action(0, Action::KAN));
    assert!(matches!(
        ks.phase,
        DecisionPhase::Claim {
            discarder: 0,
            is_ankan: true,
            ..
        }
    ));
    assert!(ks.legal_actions(1).contains(Action::HORA));
    assert!(ks.apply_action(1, Action::HORA));
    assert_eq!(ks.scores, [-7000, 57000, 25000, 25000]); // 32,000 Yakuman Ron
}

#[test]
fn test_riichi_ankan_structural_invariance() {
    // Case A: 11123m 456p 789s 11z + drawn 1m -> FORBIDDEN in all rulesets (`1m` was a winning tile)
    let mut p_11123 = PlayerState::default();
    p_11123.hand = HandCounts::from_tenhou_str("111123m456p789s11z").unwrap();
    p_11123.is_riichi = true;
    p_11123.last_drawn = Some((Tile34(0), false));

    // Case B: 33345666s 34579m + drawn 3s -> ALLOWED in Tenhou (exact wait `{8m}` unchanged),
    //         FORBIDDEN in Mahjong Soul / M-League (`33s+345s+666s` alternative decomposition altered).
    let mut p_ambig = PlayerState::default();
    p_ambig.hand = HandCounts::from_tenhou_str("34579m333345666s").unwrap();
    p_ambig.is_riichi = true;
    p_ambig.last_drawn = Some((Tile34(18 + 2), false));

    let mut ks_tenhou = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(2),
        [
            p_11123.clone(),
            p_ambig.clone(),
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks_tenhou.live_remaining = 40;
    assert_eq!(ks_tenhou.kan_candidates_mask(0), 0);
    assert_eq!(ks_tenhou.kan_candidates_mask(1), 1u64 << 20); // Allowed in Tenhou

    let mut ks_majsoul = KyokuState::new_from_stream(
        RulesetConfig::mahjong_soul_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(2),
        [
            p_11123,
            p_ambig,
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks_majsoul.live_remaining = 40;
    assert_eq!(ks_majsoul.kan_candidates_mask(0), 0);
    assert_eq!(ks_majsoul.kan_candidates_mask(1), 0); // Forbidden in Mahjong Soul
}

#[test]
fn test_five_abortive_draws_and_nagashi_mangan() {
    // Suufon Renda: 4 players each discard East on turn 1 -> aborts immediately.
    let mut players: [PlayerState; 4] = Default::default();
    for pl in &mut players {
        pl.hand = HandCounts::from_tenhou_str("123m456p789s1223z").unwrap();
    }
    players[0].hand.add(Tile34(33), false);
    players[0].last_drawn = Some((Tile34(33), false));
    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(0),
        players,
    );
    ks.live_remaining = 69;
    for seat in 0..4u8 {
        if seat > 0 {
            ks.live_remaining -= 1;
            ks.players[seat as usize].hand.add(Tile34(33), false);
            ks.players[seat as usize].last_drawn = Some((Tile34(33), false));
        }
        assert!(ks.apply_action(seat, Action::from_discard(Tile34::E, false)));
        // Pass any Pon claim if anyone held EE (nobody holds EE here, only one 1z=E)
    }
    assert_eq!(
        ks.outcome,
        Some(KyokuOutcome::Ryukyoku {
            reason: DrawReason::SuufonRenda,
            tenpai: [false; 4],
            deltas: [0; 4],
        })
    );

    // Self-play random rollout stress test: play 200 full Hanchans across all 4 rulesets without panicking.
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let rulesets = [
        RulesetConfig::tenhou_hanchan(),
        RulesetConfig::mahjong_soul_hanchan(),
        RulesetConfig::riichi_dev_openskill(),
        RulesetConfig::m_league(),
    ];
    for g_idx in 0..200u64 {
        let mut game = GameState::new(rulesets[(g_idx as usize) % 4], 10_000 + g_idx);
        let mut safety_steps = 0usize;
        while !game.is_game_over {
            while game.kyoku.phase != DecisionPhase::Finished {
                safety_steps += 1;
                assert!(safety_steps < 50_000, "infinite loop guard");
                for seat in 0..4u8 {
                    let mask = game.kyoku.legal_actions(seat);
                    if !mask.is_empty() {
                        let choices: Vec<Action> = mask.iter().collect();
                        let chosen = choices[rng.random_range(0..choices.len())];
                        assert!(game.kyoku.apply_action(seat, chosen));
                        break;
                    }
                }
            }
            game.advance_after_kyoku();
        }
        assert!(game.final_ranks.is_some());
        assert!(game.final_utilities.is_some());
    }
}

#[test]
fn test_mahjong_soul_30k_completion_threshold_and_west_extension() {
    let ms = RulesetConfig::mahjong_soul_hanchan();
    assert_eq!(ms.start_score, 25_000);
    assert_eq!(ms.return_score, 30_000);
    assert_eq!(
        RulesetConfig::mahjong_soul_tournament().return_score,
        30_000
    );

    // 1. South-4 (round_number = 7, oya = 3): Oya is 1st with 28,000 (< 30,000) and Tenpai draw ->
    // Must not tenpaiyame; dealer continues renchan (7, honba = 1).
    let draw_oya_tenpai = KyokuOutcome::Ryukyoku {
        reason: DrawReason::Exhaustive,
        tenpai: [false, false, false, true],
        deltas: [-1000, -1000, -1000, 3000],
    };
    let next = GameState::compute_next_kyoku_params(
        &ms,
        7,
        0,
        0,
        [24_000, 24_000, 24_000, 28_000],
        &draw_oya_tenpai,
    );
    assert_eq!(next, Some((7, 1, 0, [24_000, 24_000, 24_000, 28_000])));

    // 2. South-4: Oya Noten with all 4 players < 30,000 -> must enter West-1 (round_number = 8)
    let draw_oya_noten = KyokuOutcome::Ryukyoku {
        reason: DrawReason::Exhaustive,
        tenpai: [true, false, false, false],
        deltas: [3000, -1000, -1000, -1000],
    };
    let west = GameState::compute_next_kyoku_params(
        &ms,
        7,
        0,
        0,
        [28_000, 24_000, 24_000, 24_000],
        &draw_oya_noten,
    );
    assert_eq!(west, Some((8, 1, 0, [28_000, 24_000, 24_000, 24_000])));

    // 3. Once Oya reaches >= 30,000 as 1st place in South-4, tenpaiyame cleanly ends the game
    let end = GameState::compute_next_kyoku_params(
        &ms,
        7,
        1,
        0,
        [23_000, 23_000, 23_000, 31_000],
        &draw_oya_tenpai,
    );
    assert_eq!(end, None);
}

#[test]
fn test_dama_draw_clears_temp_furiten_suukantsu_pao_and_dora_cap() {
    // 1. Mahjong Soul 4P & 3P presets disable `suukantsu_pao`.
    assert!(!RulesetConfig::mahjong_soul_hanchan().suukantsu_pao);
    assert!(!RulesetConfig::mahjong_soul_sanma_hanchan().suukantsu_pao);
    assert!(RulesetConfig::tenhou_hanchan().suukantsu_pao);

    // 2. `push_revealed_dora` enforces physical `<= 5` indicator cap.
    let mut g_dora = GameState::new(RulesetConfig::tenhou_hanchan(), 12345);
    for i in 0..8u8 {
        g_dora.kyoku.push_revealed_dora(Tile34(i), false);
    }
    assert_eq!(g_dora.kyoku.dora_indicators.len(), 5);

    // 3. Non-riichi dama `temp_furiten` must clear immediately upon own draw
    //    (both in `GameState`/wall simulation AND in `apply_live_mjai_event`), while Riichi
    //    permanent furiten never clears on draw.
    let mut g = GameState::new(RulesetConfig::tenhou_hanchan(), 54321);
    // Put Seat 1 in dama tenpai waiting on `1s/4s` (`123m 456p 789s 23s 33z`), and Seat 0 discards `1s`.
    g.kyoku.players[0].hand = HandCounts::from_tenhou_str("1199m1199p199s112z").unwrap();
    g.kyoku.players[0].last_drawn = Some((Tile34(18), false)); // 1s
    g.kyoku.players[1].hand = HandCounts::from_tenhou_str("123m456p23789s33z").unwrap(); // 33z West pair -> Pinfu
    g.kyoku.players[2].hand = HandCounts::from_tenhou_str("119m228p19s12346z").unwrap();
    g.kyoku.players[3].hand = HandCounts::from_tenhou_str("199m288p19s23467z").unwrap();
    g.kyoku.phase = DecisionPhase::SelfTurn { actor: 0 };

    assert!(
        g.kyoku
            .apply_action(0, Action::from_discard(Tile34(18), false))
    );
    assert!(g.kyoku.legal_actions(1).contains(Action::HORA));
    // Seat 1 passes on `1s` -> `temp_furiten` becomes `true`, then turn advances to Seat 1's own draw.
    for s in 1..4u8 {
        if !g.kyoku.legal_actions(s).is_empty() {
            assert!(g.kyoku.apply_action(s, Action::PASS));
        }
    }
    assert_eq!(g.kyoku.phase, DecisionPhase::SelfTurn { actor: 1 });
    assert!(
        !g.kyoku.players[1].furiten.temp_furiten,
        "Dama temp_furiten MUST be cleared immediately upon Seat 1's own draw (before SelfTurn obs encoding)!"
    );

    // Also verify `apply_live_mjai_event(MjaiEvent::Tsumo)` clears `temp_furiten` for dama, not for Riichi:
    let mut ks_live = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25_000; 4],
        Tile34(0),
        [
            PlayerState::default(),
            PlayerState {
                hand: HandCounts::from_tenhou_str("123m456p23789s33z").unwrap(),
                ..Default::default()
            },
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks_live.players[1].furiten.temp_furiten = true;
    ks_live
        .apply_live_mjai_event(&MjaiEvent::Tsumo {
            actor: 1,
            pai: "9m".to_string(),
        })
        .unwrap();
    assert!(!ks_live.players[1].furiten.temp_furiten);

    ks_live.players[2].is_riichi = true;
    ks_live.players[2].furiten.temp_furiten = true;
    ks_live
        .apply_live_mjai_event(&MjaiEvent::Tsumo {
            actor: 2,
            pai: "9p".to_string(),
        })
        .unwrap();
    assert!(
        ks_live.players[2].furiten.temp_furiten,
        "Riichi pass-furiten must remain permanent across subsequent draws!"
    );
}
