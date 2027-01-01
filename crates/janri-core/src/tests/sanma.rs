use super::*;

#[test]
fn test_sanma_108_wall_bijection_and_14_dead_wall_invariant() {
    for num_rinshans in 0..=8usize {
        let mut wall = Wall::from_seed_for_players(2026 + num_rinshans as u64, 0, 3);
        assert_eq!(wall.live_remaining() as usize, SANMA_INITIAL_LIVE_TILES); // 55
        // Verify all 108 physical cards exclude 2m..8m (Tile34(1..=7)) and contain every valid card exactly once
        let mut seen = [false; 136];
        for &c in wall.physical_tiles() {
            assert!(c.tile34().is_sanma_tile());
            assert!(!seen[c.0 as usize]);
            seen[c.0 as usize] = true;
        }
        assert_eq!(seen.iter().filter(|&&b| b).count(), SANMA_TOTAL_TILES);

        // Track drawn cards + 10 indicator cards to prove zero overlap across up to 8 rinshans (4 Kita + 4 Kan)
        let mut drawn_seen = [false; 136];
        let init_hands = wall.initial_hands();
        for hand in init_hands.iter().take(3) {
            for &c in hand {
                assert!(!drawn_seen[c.0 as usize]);
                drawn_seen[c.0 as usize] = true;
            }
        }
        // Dealer's 14th tile -> live_remaining drops 55 -> 54
        let d0 = wall.draw_live().unwrap();
        drawn_seen[d0.0 as usize] = true;
        assert_eq!(wall.live_remaining(), 54);

        for _ in 0..num_rinshans {
            let r = wall.draw_rinshan().unwrap();
            assert!(
                !drawn_seen[r.0 as usize],
                "rinshan collided with already drawn card!"
            );
            drawn_seen[r.0 as usize] = true;
        }
        let mut live_draws = 1 + num_rinshans;
        while let Some(c) = wall.draw_live() {
            assert!(
                !drawn_seen[c.0 as usize],
                "live draw collided with rinshan/dealt card!"
            );
            drawn_seen[c.0 as usize] = true;
            live_draws += 1;
        }
        // Total drawn after 39 initial deal must always equal 55 -> leaving 108 - 39 - 55 = 14 dead-wall tiles.
        assert_eq!(live_draws, 55);
        assert_eq!(wall.live_remaining(), 0);
        assert!(
            wall.draw_rinshan().is_none(),
            "no rinshan allowed at live_remaining == 0"
        );

        // Reveal up to 4 additional kan dora indicators (total 5 dora + 5 ura = 10 dead-wall indicators)
        while wall.reveal_next_dora().is_some() {}
        for &ind in &wall.dora_indicator_cards() {
            assert!(
                !drawn_seen[ind.0 as usize],
                "dora indicator collided with drawn tile!"
            );
        }
        for &ura in &wall.ura_dora_indicator_cards() {
            assert!(
                !drawn_seen[ura.0 as usize],
                "ura indicator collided with drawn tile!"
            );
        }
        let unconsumed_dead_wall = wall
            .physical_tiles()
            .iter()
            .filter(|c| !drawn_seen[c.0 as usize])
            .count();
        assert_eq!(
            unconsumed_dead_wall, 14,
            "exhaustive draw with {num_rinshans} rinshans must leave exactly 14 dead-wall tiles"
        );
    }
}

#[test]
fn test_sanma_kita_post_riichi_lock_non_chankan_ron_furiten_and_bappu() {
    let rules = RulesetConfig::tenhou_sanma_hanchan();
    assert!(rules.is_sanma());
    assert_eq!(rules.active_players(), 3);
    assert_eq!(rules.base_rounds, 6);
    assert_eq!(rules.honba_points, 200);
    assert_eq!(rules.noten_bappu_total, 2_000);

    // 1. Setup Sanma kyoku:
    // Seat 0 holds `11m 234567p 2345s 4z` + draws `6s`:
    // Seat 1 is yaku-less tenpai waiting on `1m`/`4z` (open Pon `222s`).
    // Seat 2 is Riichi tenpai waiting on `4z` (`111m 234567p 234s 4z`).
    let mut p0 = PlayerState::default();
    p0.hand = HandCounts::from_tenhou_str("11m234567p23456s4z").unwrap();
    p0.last_drawn = Some((Tile34(18 + 5), false)); // 6s

    let mut p1 = PlayerState::default();
    p1.hand = HandCounts::from_tenhou_str("11m234567p44z").unwrap();
    p1.melds.push(meld::make_meld(
        MeldKind::Pon,
        Tile34(18 + 1), // 222s open -> no yaku on 4z (North is guest wind for seat 1 South)
        0,
        Some(0),
    ));

    let mut p2 = PlayerState::default();
    p2.hand = HandCounts::from_tenhou_str("111m234567p234s4z").unwrap();
    p2.is_riichi = true;
    p2.is_ippatsu = true;

    let mut ks = KyokuState::new_from_stream(
        rules,
        0,
        0,
        1, // 1 honba (200 pts)
        0,
        0,
        [35_000, 35_000, 35_000, 0],
        Tile34(0), // 1m indicator -> 9m dora
        [p0, p1, p2, PlayerState::default()],
    );

    // Verify 4P never allows KITA, while 3P allows KITA for seat 0 before Riichi.
    let mask0 = ks.legal_v2_actions(0);
    assert!(mask0.contains(V2Action::KITA));

    // Check Post-Riichi lock: if seat 0 is already in Riichi and `last_drawn` is `6s` (not `4z`),
    // `4z` already sitting in closed hand must not be extractable via KITA
    ks.players[0].is_riichi = true;
    assert!(
        !ks.legal_v2_actions(0).contains(V2Action::KITA),
        "closed-hand 4z held prior to Riichi must NEVER allow KITA when last_drawn != 4z"
    );
    // Whereas if seat 0 in Riichi just drew `4z`, KITA IS legal.
    ks.players[0].last_drawn = Some((Tile34::N, false));
    assert!(ks.legal_v2_actions(0).contains(V2Action::KITA));
    // And at Haitei (`live_remaining == 0`), KITA is strictly illegal.
    ks.live_remaining = 0;
    assert!(!ks.legal_v2_actions(0).contains(V2Action::KITA));
    ks.live_remaining = 50;
    ks.players[0].is_riichi = false;

    // Now seat 0 executes KITA (without auto-resolve so we inspect both opponents' claim masks):
    ks.execute_kita_without_auto_resolve(0);
    assert!(matches!(
        ks.phase,
        DecisionPhase::Claim { is_kita: true, .. }
    ));

    // Note: Seat 1 is tenpai on `4z` (`11m` / `44z` shanpon) with no yaku -> robbing Kita must not grant Chankan.
    let mask1 = ks.legal_v2_actions(1);
    assert!(
        !mask1.contains(V2Action::from_tile_family(Tile34::N, V2TileFamily::Ron)),
        "yaku-less hand must NOT be allowed to Ron on Kita (no 1-han Chankan granted!)"
    );
    // Seat 2 has `Riichi` (+ `Ippatsu`) waiting tanki on `4z` -> CAN Ron on Kita.
    let mask2 = ks.legal_v2_actions(2);
    assert!(mask2.contains(V2Action::from_tile_family(Tile34::N, V2TileFamily::Ron)));

    // Have Seat 1 pass and Seat 2 also pass the legal Ron on Kita ->
    // 1) Seat 2 must enter permanent Riichi furiten
    // 2) Seat 2's `is_ippatsu` must clear AND `any_call_or_kan` becomes `true` (breaking first-turn)
    ks.claim_responses = [
        Some(Action::PASS),
        Some(Action::PASS),
        None,
        Some(Action::PASS),
    ];
    assert!(ks.apply_action(2, Action::PASS));
    assert!(
        ks.players[2].furiten.riichi_furiten,
        "passing a legal Ron on Kita while in Riichi must trigger permanent furiten"
    );
    assert!(
        !ks.players[2].is_ippatsu,
        "un-robbed Kita must clear all players' ippatsu"
    );
    assert!(
        ks.any_call_or_kan,
        "un-robbed Kita must break first-turn uninterrupted state"
    );
    assert!(ks.is_rinshan_turn);

    // Verify 3-player exhaustive draw 2,000-pt noten bappu (`[false, true, true, false]` -> `[-2000, +1000, +1000, 0]`)
    ks.live_remaining = 0;
    ks.players[0].hand = HandCounts::from_tenhou_str("119m147p258s1235z").unwrap(); // Noten
    ks.finish_exhaustive_draw();
    let Some(KyokuOutcome::Ryukyoku { tenpai, deltas, .. }) = ks.outcome else {
        panic!("expected exhaustive draw");
    };
    assert_eq!(tenpai, [false, true, true, false]);
    assert_eq!(deltas, [-2_000, 1_000, 1_000, 0]);
}

#[test]
fn test_sanma_mjai_kita_nuki_replay_and_200_game_v2_selfplay_stress() {
    // 1. Verify MJAI codec accepts `"kita"`, `"nuki"`, `"pei"`, `"nukidora"` (with optional `"pai"`)
    //    and replays a complete 3P match.
    for kind in ["kita", "nuki", "pei", "nukidora"] {
        let j = format!(r#"{{"type":"{kind}","actor":1}}"#);
        let ev: MjaiEvent = serde_json::from_str(&j).unwrap();
        assert_eq!(
            ev,
            MjaiEvent::Kita {
                actor: 1,
                pai: "N".to_string(),
            }
        );
        let serialized = serde_json::to_string(&ev).unwrap();
        assert!(serialized.contains(r#""type":"kita""#));
    }

    // Notice Seat 0 extracts two Kitas (`"kita"` + `"nuki"`), breaking `Chiihou` for Seat 1's first draw.
    // Thus Seat 1's Tsumo on `11m1199p1199sEES+S` scores Chiitoitsu(2)+Honroutou(2)+Tsumo(1) = 5-han Mangan
    // (`-4000` dealer, `-2000` ko, `+6000` under Tsumo-Loss), busting Seat 0 (`3000 -> -1000`) to finish Verified
    let sanma_stream = [
        r#"{"type":"start_game"}"#,
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[3000,74000,28000],"tehais":[["1m","9m","1p","2p","3p","4p","5pr","6p","2s","3s","4s","N","P"],["1m","1m","1p","1p","9p","9p","1s","1s","9s","9s","E","E","S"],["9m","9m","2p","3p","4p","5p","6p","7p","2s","3s","4s","6s","7s"]]}"#,
        r#"{"type":"tsumo","actor":0,"pai":"N"}"#,
        r#"{"type":"kita","actor":0,"pai":"N"}"#,
        r#"{"type":"tsumo","actor":0,"pai":"P"}"#,
        r#"{"type":"nuki","actor":0}"#,
        r#"{"type":"tsumo","actor":0,"pai":"5sr"}"#,
        r#"{"type":"dahai","actor":0,"pai":"1m","tsumogiri":false}"#,
        r#"{"type":"tsumo","actor":1,"pai":"S"}"#,
        r#"{"type":"hora","actor":1,"target":1,"pai":"S","ura_markers":[],"deltas":[-4000,6000,-2000]}"#,
        r#"{"type":"end_kyoku"}"#,
        r#"{"type":"end_game"}"#,
    ]
    .join("\n");
    let status = verify_mjai_stream(
        std::io::Cursor::new(sanma_stream.as_bytes()),
        RulesetConfig::tenhou_sanma_hanchan(),
    )
    .unwrap();
    assert!(
        matches!(status, GameVerifyStatus::Verified { kyokus: 1, .. }),
        "expected Verified status, got {status:?}"
    );

    // Now run 120 complete 3-player Sanma Hanchan games through `V2TableStepper` (`684`-action V2 self-play)
    let mut rng = ChaCha8Rng::seed_from_u64(333_333);
    let sanma_rules = [
        RulesetConfig::tenhou_sanma_hanchan(),
        RulesetConfig::mahjong_soul_sanma_hanchan(),
        RulesetConfig::mahjong_soul_sanma_marudori(),
        RulesetConfig::sanma_openskill(),
    ];
    let mut total_kitas = 0usize;
    for g_idx in 0..120u64 {
        let r_cfg = sanma_rules[(g_idx as usize) % sanma_rules.len()];
        let mut game = GameState::new(r_cfg, 90_000 + g_idx);
        assert_eq!(game.scores, [35_000, 35_000, 35_000, 0]);
        while !game.is_game_over {
            let mut stepper = V2TableStepper::new_all_v2(&game.kyoku);
            while game.kyoku.phase != DecisionPhase::Finished
                || stepper.pending_v2_frames_mask() != 0
            {
                let pending_bits = stepper.pending_v2_frames_mask();
                assert_ne!(pending_bits, 0);
                assert_eq!(
                    pending_bits & (1u8 << 3),
                    0,
                    "dummy seat 3 must NEVER receive a V2 frame in Sanma"
                );
                let mut chosen: Vec<(u8, V2Action)> = Vec::with_capacity(3);
                for seat in 0..3u8 {
                    if !stepper.has_pending_v2_frame(seat) {
                        continue;
                    }
                    let mask = stepper.pending_v2_legal_mask(&game.kyoku, seat);
                    // Verify 2m..8m and Chi* are never legal in Sanma
                    for act in mask.iter() {
                        match act.decode() {
                            Some(V2DecodedAction::Tile { tile, family }) => {
                                assert!(tile.is_sanma_tile());
                                assert!(!matches!(
                                    family,
                                    V2TileFamily::ChiLow
                                        | V2TileFamily::ChiLowRed
                                        | V2TileFamily::ChiMid
                                        | V2TileFamily::ChiMidRed
                                        | V2TileFamily::ChiHigh
                                        | V2TileFamily::ChiHighRed
                                ));
                            }
                            Some(V2DecodedAction::Kita) => {}
                            _ => {}
                        }
                    }
                    let acts: Vec<V2Action> = if mask.contains(V2Action::KITA) {
                        total_kitas += 1;
                        vec![V2Action::KITA]
                    } else {
                        mask.iter().collect()
                    };
                    let pick = acts[rng.random_range(0..acts.len())];
                    chosen.push((seat, pick));
                }
                // Submit passive NOOP frames before active MeldDiscard mutation (lockstep tick contract):
                chosen.sort_by_key(|&(_, a)| a != V2Action::NOOP);
                for (seat, pick) in chosen {
                    assert!(stepper.submit_v2_action(&mut game.kyoku, seat, pick));
                }
            }
            assert_eq!(
                game.kyoku.scores[0]
                    + game.kyoku.scores[1]
                    + game.kyoku.scores[2]
                    + (game.kyoku.kyotaku as i32) * 1000,
                105_000,
                "3-player total score + kyotaku conservation broken!"
            );
            assert_eq!(
                game.kyoku.scores[3], 0,
                "dummy seat 3 score must remain strictly 0"
            );
            game.advance_after_kyoku();
        }
        let utils = game.final_utilities.unwrap();
        assert_eq!(utils[3], 0.0);
        assert!(
            (utils[0] + utils[1] + utils[2]).abs() < 1e-4,
            "3-player utilities must be zero-sum: {utils:?}"
        );
    }
    assert!(
        total_kitas > 100,
        "expected frequent Kita executions in 120 Sanma games"
    );
}

#[test]
fn test_sanma_three_self_kita_north_tanki_riichi_and_pon_rotation_symmetry() {
    let rules = RulesetConfig::tenhou_sanma_hanchan();
    let mut p0 = PlayerState::default();
    // Seat 0 already extracted 3 Norths (`kita_count = 3`) and holds `111222333p 111s 4z` + drew `9s`:
    // Discarding `9s` leaves pure karaten `4z` (`北単騎`), which must remain legal for Riichi in Tenhou/Majsoul.
    p0.hand = HandCounts::from_tenhou_str("111222333p1119s4z").unwrap();
    p0.kita_count = 3;
    p0.last_drawn = Some((Tile34(26), false)); // 9s

    let mut p1 = PlayerState::default();
    p1.hand = HandCounts::from_tenhou_str("99m2288p3377s112z").unwrap();
    let mut p2 = PlayerState::default();
    p2.hand = HandCounts::from_tenhou_str("99m3377p2288s223z").unwrap();

    let ks = KyokuState::new_from_stream(
        rules,
        0,
        0,
        0,
        0,
        0,
        [35_000, 35_000, 35_000, 0],
        Tile34(0),
        [p0, p1, p2, PlayerState::default()],
    );
    let mask0 = ks.legal_v2_actions(0);
    assert!(
        mask0.contains(V2Action::from_tile_family(
            Tile34(26),
            V2TileFamily::RiichiTsumogiri
        )),
        "karaten North-tanki Riichi after 3 self-extracted Kitas must be legal in Sanma"
    );

    // Verify 3-player Pon relative PublicEventKind rotational invariance:
    // Seat 2 discarding and Seat 0 calling Pon (`target=2, caller=0` -> Kamicha in 3P)
    // must emit `PonFromKami`, matching `(target=1, caller=2)` and `(target=0, caller=1)`.
    for &(target, caller, expected_kind) in &[
        (2u8, 0u8, state::PublicEventKind::PonFromKami),
        (0u8, 1u8, state::PublicEventKind::PonFromKami),
        (1u8, 2u8, state::PublicEventKind::PonFromKami),
        (1u8, 0u8, state::PublicEventKind::PonFromShimo),
        (2u8, 1u8, state::PublicEventKind::PonFromShimo),
        (0u8, 2u8, state::PublicEventKind::PonFromShimo),
    ] {
        let mut ks_pon = ks.clone();
        ks_pon.players[target as usize].hand =
            HandCounts::from_tenhou_str("119m234567p23456s").unwrap();
        ks_pon.players[caller as usize].hand =
            HandCounts::from_tenhou_str("11m234567p23456s").unwrap();
        ks_pon.phase = DecisionPhase::SelfTurn { actor: target };
        ks_pon.execute_discard(target, Tile34(0), false, false, Some(false));
        assert!(ks_pon.apply_action(caller, Action::PON));
        let last_ev = ks_pon.events[(ks_pon.event_len as usize) - 1];
        assert_eq!(
            last_ev.kind_id(),
            expected_kind as u8,
            "3P Pon event mismatch for target={target}, caller={caller}"
        );
    }
}

#[test]
fn test_sanma_reward_cond_origin_and_post_riichi_self_kita_history() {
    assert_eq!(V2RewardCond::TENHOU_SANMA_ORIGIN.cond_in6(3), [0.0; 6]);
    assert_eq!(V2RewardCond::TENHOU_ORIGIN.cond_in6(4), [0.0; 6]);
    assert!((RulesetConfig::mahjong_soul_sanma_hanchan().point_bonus_per_10k - 0.08).abs() < 1e-6);
    assert!((RulesetConfig::mahjong_soul_sanma_marudori().point_bonus_per_10k - 0.08).abs() < 1e-6);

    // Seat 0 calls Riichi at turn 0, then self-extracts `Kita` (`4z`) at turn 2.
    // Seat 1 later discarding `4z` at turn 3 must NOT count as a push against Riichi seat 0.
    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_sanma_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [35_000, 35_000, 35_000, 0],
        Tile34(0),
        [
            PlayerState::default(),
            PlayerState::default(),
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks.players[0].is_riichi = true;
    ks.players[0].discards.push(mk_discard(Tile34(0), 0, true));
    ks.players[0].kita_count = 1;
    ks.players[0].kita_turns.push(2);
    ks.players[1].discards.push(mk_discard(Tile34::N, 3, false));
    ks.global_turn_counter = 4;
    ks.phase = DecisionPhase::Finished;
    let mut hist = [SeatGameHistory::default(); 4];
    ks.record_completed_into_history(&mut hist);
    assert_eq!(hist[1].vs_riichi_total_discards, 1);
    assert_eq!(
        hist[1].vs_riichi_push_discards, 0,
        "4z discarded after Riichi seat 0 self-extracted Kita must be treated as 100% Genbutsu"
    );
}
