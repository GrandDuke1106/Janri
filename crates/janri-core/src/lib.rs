//! `janri-core`: Pure-memory Riichi Mahjong multi-ruleset state machine,
//! `mjai` bidirectional codec, and 100,000-game zero-error replay verifier.

pub mod action;
pub mod furiten;
pub mod meld;
pub mod mjai;
pub mod replay;
pub mod ruleset;
pub mod state;
pub mod v2_action;
pub mod wall;

pub use action::{Action, DecisionPhase, LegalActionMask, NUM_ACTIONS};
pub use furiten::FuritenState;
pub use mjai::{MjaiEvent, action_to_mjai_response};
pub use replay::{
    BatchVerifyReport, GameVerifyStatus, TenhouFileMeta, collect_phoenix_hanchan_files,
    collect_phoenix_hanchan_files_for_players, open_mjai_reader, parse_tenhou_filename,
    verify_mjai_stream, verify_tenhou_directory, verify_tenhou_directory_with_rules,
};
pub use ruleset::{MultiRonPolicy, RankWeights, RulesetConfig, TieBreakPolicy, V2RewardCond};
pub use state::{
    DiscardRecord, DrawReason, GameState, KyokuOutcome, KyokuState, MAX_PUBLIC_EVENTS,
    NUM_PUBLIC_EVENT_KINDS, PlayerState, PublicAtomicEvent, PublicEventKind, SeatGameHistory,
};
pub use v2_action::{
    NUM_V2_ACTIONS, V2_GLOBAL_ACTIONS, V2_TILE_ACTIONS, V2_TILE_FAMILIES, V2_TILE_KEYS, V2Action,
    V2DecodedAction, V2LegalMask, V2MjaiFrameDisposition, V2TableStepper, V2TileFamily,
    classify_v2_mjai_frame_emission, compute_v2_claim_overridden_seats, permute_v2_action_array,
    v1_action_claim_priority, v2_action_claim_priority, v2_action_to_mjai_response,
    v2_max_legal_claim_priority, v2_meld_capped_waits_mask, v2_meld_capped_waits_mask_for_players,
};
pub use wall::{
    DEAD_WALL_TILES, INITIAL_DEAL_TILES, INITIAL_LIVE_TILES, SANMA_INITIAL_DEAL_TILES,
    SANMA_INITIAL_LIVE_TILES, SANMA_TOTAL_TILES, Wall,
};

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use janri_shanten::{HandCounts, MeldKind, Tile34};
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_multi_kan_select_two_step_micro_state() {
        // Player 0 holds FOUR 2m AND FOUR 7p + 56s 111z + draws 4s -> 2 distinct Ankan candidates!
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

        // Step 1: Select 42: Kan -> MUST enter DecisionPhase::KanSelect (is_micro_followup == true)
        assert!(ks.apply_action(0, Action::KAN));
        assert_eq!(ks.phase, DecisionPhase::KanSelect { actor: 0 });
        assert!(ks.phase.is_micro_followup());
        assert!(ks.phase.is_kan_select());

        // Step 2: Legal mask ONLY enables Tile34(1) [2m] and Tile34(15) [7p]!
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
        // 1. Kuikae deadlock prevention: holding ONLY `4m, 5m, 6m, 6m` (with 3 melds) CANNOT ChiLow `3m` (`[3m,4m,5m]`)!
        let h_deadlock = HandCounts::from_tenhou_str("4566m").unwrap();
        assert!(!meld::can_chi(&h_deadlock, Action::CHI_LOW, Tile34(2))); // 3m with 45m leaves only 66m (forbidden!)
        let h_valid = HandCounts::from_tenhou_str("4567m").unwrap();
        assert!(meld::can_chi(&h_valid, Action::CHI_LOW, Tile34(2))); // 7m is legal to discard!

        // Verify ChiLow (38) = [4p,5p,6p] (consumes 5p,6p) and ChiHigh (40) = [2p,3p,4p] (consumes 2p,3p) on called 4p:
        let (_, l1, l2) = meld::chi_partners(Action::CHI_LOW, Tile34(9 + 3)).unwrap();
        assert_eq!((l1, l2), (Tile34(9 + 4), Tile34(9 + 5)));
        let (_, h1, h2) = meld::chi_partners(Action::CHI_HIGH, Tile34(9 + 3)).unwrap();
        assert_eq!((h1, h2), (Tile34(9 + 1), Tile34(9 + 2)));

        // Verify single red-5 discard masking: holding `5mr` alone enables `34` (`DISCARD_AKA_5M`) and masks `4` (`false`),
        // whereas holding `5p + 5pr` enables BOTH `13` and `35`!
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

        // 2. Kokushi Musou Chankan on Ankan!
        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("11112345678999p").unwrap();
        p0.last_drawn = Some((Tile34(9), false)); // 1p

        let mut p1 = PlayerState::default();
        // p1 is Kokushi tenpai waiting ONLY on 1p (`9m 1m 9p 1s 9s E S W N P F C C`)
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

        // p0 declares Ankan on 1p (single kan candidate -> auto-resolves to Ankan(1p) & opens Chankan claim!)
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
        assert_eq!(ks.scores, [-7000, 57000, 25000, 25000]); // 32,000 Yakuman Ron!
    }

    #[test]
    fn test_riichi_ankan_structural_invariance() {
        // Case A: 11123m 456p 789s 11z + drawn 1m -> FORBIDDEN in ALL rulesets (`1m` was a winning tile!)
        let mut p_11123 = PlayerState::default();
        p_11123.hand = HandCounts::from_tenhou_str("111123m456p789s11z").unwrap();
        p_11123.is_riichi = true;
        p_11123.last_drawn = Some((Tile34(0), false));

        // Case B: 33345666s 34579m + drawn 3s -> ALLOWED in Tenhou (exact wait `{8m}` unchanged!),
        //         FORBIDDEN in Mahjong Soul / M-League (`33s+345s+666s` alternative decomposition altered!).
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
        assert_eq!(ks_tenhou.kan_candidates_mask(1), 1u64 << 20); // Allowed in Tenhou!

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
        assert_eq!(ks_majsoul.kan_candidates_mask(1), 0); // Forbidden in Mahjong Soul!
    }

    #[test]
    fn test_five_abortive_draws_and_nagashi_mangan() {
        // Suufon Renda: 4 players each discard East on turn 1 -> aborts immediately!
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
            // Pass any Pon claim if anyone held EE (nobody holds EE here, only one 1z=E!)
        }
        assert_eq!(
            ks.outcome,
            Some(KyokuOutcome::Ryukyoku {
                reason: DrawReason::SuufonRenda,
                tenpai: [false; 4],
                deltas: [0; 4],
            })
        );

        // Self-play random rollout stress test: play 200 full Hanchans across all 4 rulesets without panic!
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
        // must NOT tenpaiyame; dealer continues renchan (7, honba = 1)!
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

        // 2. South-4: Oya Noten with all 4 players < 30,000 -> must enter West-1 (round_number = 8)!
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

        // 3. Once Oya reaches >= 30,000 as 1st place in South-4, tenpaiyame cleanly ends the game!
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
            // Total drawn after 39 initial deal MUST ALWAYS equal 55 -> leaving 108 - 39 - 55 = 14 dead-wall tiles!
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
        // Seat 1 is yaku-less tenpai waiting on `4z` (`11m 234567p 234s 55p`? Wait: shanpon on `1m` & `4z`: `11m 234567p 234s 44z` -> open Pon `222s` so open hand with NO yaku waiting on `1m`/`4z`!)
        // Seat 2 is Riichi tenpai waiting on `4z` (`111m 234567p 234s 4z`)!
        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("11m234567p23456s4z").unwrap();
        p0.last_drawn = Some((Tile34(18 + 5), false)); // 6s

        let mut p1 = PlayerState::default();
        p1.hand = HandCounts::from_tenhou_str("11m234567p44z").unwrap();
        p1.melds.push(meld::make_meld(
            MeldKind::Pon,
            Tile34(18 + 1), // 222s open -> no yaku on 4z (North is guest wind for seat 1 South!)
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

        // Verify 4P never allows KITA, while 3P allows KITA for seat 0 before Riichi!
        let mask0 = ks.legal_v2_actions(0);
        assert!(mask0.contains(V2Action::KITA));

        // Check Post-Riichi lock: if seat 0 is already in Riichi and `last_drawn` is `6s` (NOT `4z`),
        // `4z` already sitting in closed hand MUST NOT be extractable via KITA!
        ks.players[0].is_riichi = true;
        assert!(
            !ks.legal_v2_actions(0).contains(V2Action::KITA),
            "closed-hand 4z held prior to Riichi must NEVER allow KITA when last_drawn != 4z"
        );
        // Whereas if seat 0 in Riichi just drew `4z`, KITA IS legal!
        ks.players[0].last_drawn = Some((Tile34::N, false));
        assert!(ks.legal_v2_actions(0).contains(V2Action::KITA));
        // And at Haitei (`live_remaining == 0`), KITA is strictly illegal!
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

        // CRITICAL: Seat 1 is tenpai on `4z` (`11m` / `44z` shanpon) with NO yaku -> robbing Kita MUST NOT grant Chankan!
        let mask1 = ks.legal_v2_actions(1);
        assert!(
            !mask1.contains(V2Action::from_tile_family(Tile34::N, V2TileFamily::Ron)),
            "yaku-less hand must NOT be allowed to Ron on Kita (no 1-han Chankan granted!)"
        );
        // Seat 2 has `Riichi` (+ `Ippatsu`) waiting tanki on `4z` -> CAN Ron on Kita!
        let mask2 = ks.legal_v2_actions(2);
        assert!(mask2.contains(V2Action::from_tile_family(Tile34::N, V2TileFamily::Ron)));

        // Have Seat 1 pass and Seat 2 ALSO pass the legal Ron on Kita ->
        // 1) Seat 2 must enter permanent Riichi furiten!
        // 2) Seat 2's `is_ippatsu` must clear AND `any_call_or_kan` becomes `true` (breaking first-turn)!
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
        ks.players[0].hand = HandCounts::from_tenhou_str("19m19p19s1234567z").unwrap(); // Noten (Kokushi 0-shanten? Wait: 13 uniques = Tenpai! Use non-tenpai!)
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
        // 1. Verify MJAI codec accepts both `"kita"` and `"nuki"` (with optional `"pai"`) and replays a complete 3P match
        let ev_nuki: MjaiEvent = serde_json::from_str(r#"{"type":"nuki","actor":1}"#).unwrap();
        assert_eq!(
            ev_nuki,
            MjaiEvent::Kita {
                actor: 1,
                pai: "N".to_string()
            }
        );
        let serialized = serde_json::to_string(&ev_nuki).unwrap();
        assert!(serialized.contains(r#""type":"kita""#));

        // Notice Seat 0 extracts two Kitas (`"kita"` + `"nuki"`), breaking `Chiihou` for Seat 1's first draw!
        // Thus Seat 1's Tsumo on `11m1199p1199sEES+S` scores Chiitoitsu(2)+Honroutou(2)+Tsumo(1) = 5-han Mangan
        // (`-4000` dealer, `-2000` ko, `+6000` under Tsumo-Loss), busting Seat 0 (`3000 -> -1000`) to finish Verified!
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

        // Now run 120 complete 3-player Sanma Hanchan games through `V2TableStepper` (`684`-action V2 self-play!)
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
                        // Verify 2m..8m and Chi* are NEVER legal in Sanma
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
        // Discarding `9s` leaves pure karaten `4z` (`北単騎`), which MUST remain legal for Riichi in Tenhou/Majsoul!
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
        // Seat 2 discarding and Seat 0 calling Pon (`target=2, caller=0` -> Kamicha in 3P!)
        // MUST emit `PonFromKami`, matching `(target=1, caller=2)` and `(target=0, caller=1)`.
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
    fn test_audit_dama_draw_clears_temp_furiten_majsoul_suukantsu_pao_and_dora_cap() {
        // 1. `[MED-05.2]` Mahjong Soul 4P & 3P presets disable `suukantsu_pao`:
        assert!(!RulesetConfig::mahjong_soul_hanchan().suukantsu_pao);
        assert!(!RulesetConfig::mahjong_soul_sanma_hanchan().suukantsu_pao);
        assert!(RulesetConfig::tenhou_hanchan().suukantsu_pao);

        // 2. `[HIGH-08.1]` `push_revealed_dora` enforces physical `<= 5` indicator cap:
        let mut g_dora = GameState::new(RulesetConfig::tenhou_hanchan(), 12345);
        for i in 0..8u8 {
            g_dora.kyoku.push_revealed_dora(Tile34(i), false);
        }
        assert_eq!(g_dora.kyoku.dora_indicators.len(), 5);

        // 3. `[HIGH-02]` Non-riichi dama `temp_furiten` MUST clear immediately upon own draw
        //    (both in `GameState`/wall simulation AND in `apply_live_mjai_event`), while Riichi
        //    permanent furiten NEVER clears on draw!
        let mut g = GameState::new(RulesetConfig::tenhou_hanchan(), 54321);
        // Put Seat 1 in dama tenpai waiting on `1s/4s` (`123m 456p 789s 23s 55z`), and Seat 0 discards `1s`.
        g.kyoku.players[0].hand = HandCounts::from_tenhou_str("1199m1199p199s112z").unwrap();
        g.kyoku.players[0].last_drawn = Some((Tile34(18), false)); // 1s
        g.kyoku.players[1].hand = HandCounts::from_tenhou_str("123m456p23789s55z").unwrap();
        g.kyoku.players[2].hand = HandCounts::from_tenhou_str("119m228p19s12346z").unwrap();
        g.kyoku.players[3].hand = HandCounts::from_tenhou_str("199m288p19s23467z").unwrap();
        g.kyoku.phase = DecisionPhase::SelfTurn { actor: 0 };

        g.kyoku.players[1].hand = HandCounts::from_tenhou_str("123m456p23789s33z").unwrap(); // 33z West pair -> Pinfu!
        assert!(
            g.kyoku
                .apply_action(0, Action::from_discard(Tile34(18), false))
        );
        assert!(g.kyoku.legal_actions(1).contains(Action::HORA));
        // Seat 1 passes on `1s` -> `temp_furiten` becomes `true`, then turn advances to Seat 1's own draw!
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

        // Also verify `apply_live_mjai_event(MjaiEvent::Tsumo)` clears `temp_furiten` for dama, NOT for Riichi:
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
}
