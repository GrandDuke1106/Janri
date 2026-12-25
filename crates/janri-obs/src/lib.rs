//! `janri-obs`: Native feature encoders (`PublicObs` & `HandsOnlyOracleObs`).

pub mod defense;
pub mod oracle_obs;
pub mod public_obs;
pub mod spec;
pub mod symmetry;
pub mod v2_obs;
pub mod v2_oracle_obs;

pub use oracle_obs::{
    AuxHiddenTargets, HandsOnlyOracleObs, OpponentHandRef, OracleHandsView, encode_oracle_obs_into,
};
pub use public_obs::{
    PublicObs, encode_public_obs_into, encode_table_obs, encode_table_obs_into,
    encode_v2_extensions_into,
};
pub use spec::{
    HL_GAUSS_BINS, LEGACY_OBS_SPEC_V1_V2, MAX_PUBLIC_EVENTS, NUM_PUBLIC_EVENT_KINDS,
    NUM_SEQ_TOKENS, NUM_TILE_TOKENS, OBS_SPEC_VERSION, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS, ORACLE_SPATIAL_FLOATS,
    PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_CHANNELS, PUBLIC_SPATIAL_FLOATS, TABLE_OBS_DIM,
    V2_DEFAULT_ALPHA_OBS, V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_CHANNELS, V2_EXTRA_SPATIAL_FLOATS,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_CHANNELS, V2_ORACLE_SPATIAL_FLOATS,
};
pub use symmetry::{
    S2_SANMA_PERMUTATIONS, S3_SUIT_PERMUTATIONS, permute_action_logits, permute_packed_event,
    permute_public_obs, permute_spatial_tensor, permute_tile34, suit_permutations_for_players,
};
pub use v2_obs::{
    REVERSAL_BASE_POINTS, V2_ABSENT_CELL, V2_CELL_VOCAB, V2_CONT_DIM, V2_MAX_SLOTS,
    V2_NUM_ENTITIES, V2_REG_ENTITY, V2_REG_OFFSETS, V2_REG_SLOT_SIZES, V2_REG_SLOTS,
    V2_SEAT_ENTITIES, V2_SEAT_OFFSETS, V2_SEAT_SLOT_SIZES, V2_SEAT_SLOTS, V2_TILE_ENTITIES,
    V2_TILE_OFFSETS, V2_TILE_SLOT_SIZES, V2_TILE_SLOTS, V2EntityObs, compute_public_dead_counts,
    compute_reversal_classes, compute_reversal_classes_for_rules, encode_v2_entity_obs_into,
    encode_v2_entity_obs_with_dp_into, permute_v2_entity_obs,
};
pub use v2_oracle_obs::{
    V2OracleHandsView, V2OracleObs, V2OracleOpponentRef, decode_dp_prox, encode_v2_oracle_obs_into,
    encode_v2_oracle_obs_with_dp_into, permute_v2_oracle_obs_s3,
};

#[cfg(test)]
mod tests {
    use super::*;
    use janri_core::{Action, DecisionPhase, GameState, KyokuState, PlayerState, RulesetConfig};
    use janri_shanten::{HandCounts, Tile34};

    #[test]
    fn test_suit_permutation_equivariance_of_public_and_oracle_obs() {
        // Construct a kyoku and permute Manzu <-> Pinzu (`[1, 0, 2]`) across all hands, dora, and discards,
        // asserting that `encode_public_obs` and `encode_oracle_obs` commute 100% with `permute_spatial_tensor`!
        let perm = [1usize, 0, 2]; // Swap Man (0) and Pin (1), keep Sou (2)

        let h0_a = HandCounts::from_tenhou_str("12340m67p234s1122z").unwrap();
        let h1_a = HandCounts::from_tenhou_str("234m1234p567s334z").unwrap();
        let h2_a = HandCounts::from_tenhou_str("789m567p1238s556z").unwrap();
        let h3_a = HandCounts::from_tenhou_str("119m229p19s12347z").unwrap();

        let h0_b = HandCounts::from_tenhou_str("67m12340p234s1122z").unwrap();
        let h1_b = HandCounts::from_tenhou_str("1234m234p567s334z").unwrap();
        let h2_b = HandCounts::from_tenhou_str("567m789p1238s556z").unwrap();
        let h3_b = HandCounts::from_tenhou_str("229m119p19s12347z").unwrap();

        let mk_player = |hand: HandCounts, drawn: Option<(Tile34, bool)>| PlayerState {
            hand,
            last_drawn: drawn,
            ..Default::default()
        };

        let ks_a = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            1,
            2,
            0,
            [28000, 28000, 22000, 20000],
            Tile34(2), // 3m dora marker
            [
                mk_player(h0_a, Some((Tile34(4), true))), // 5mr
                mk_player(h1_a, None),
                mk_player(h2_a, None),
                mk_player(h3_a, None),
            ],
        );

        let ks_b = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            1,
            2,
            0,
            [28000, 28000, 22000, 20000],
            Tile34(9 + 2), // 3p dora marker
            [
                mk_player(h0_b, Some((Tile34(13), true))), // 5pr
                mk_player(h1_b, None),
                mk_player(h2_b, None),
                mk_player(h3_b, None),
            ],
        );

        let pub_a = PublicObs::encode(&ks_a, 0);
        let pub_b = PublicObs::encode(&ks_b, 0);
        let permuted_pub_a = permute_spatial_tensor(&pub_a.spatial, PUBLIC_SPATIAL_CHANNELS, perm);

        assert_eq!(
            pub_a.global, pub_b.global,
            "Global scalars must be suit-invariant!"
        );
        assert_eq!(
            permuted_pub_a.as_slice(),
            pub_b.spatial.as_slice(),
            "PublicObs spatial channels must be strictly suit-equivariant!"
        );

        let full_perm_a = permute_public_obs(&pub_a, perm);
        assert_eq!(
            full_perm_a.v2_global, pub_b.v2_global,
            "V2ExtraStem global scalars must be strictly suit-invariant!"
        );
        assert_eq!(
            full_perm_a.v2_spatial.as_slice(),
            pub_b.v2_spatial.as_slice(),
            "V2ExtraStem spatial channels must be strictly suit-equivariant!"
        );
        assert_eq!(
            full_perm_a.table_obs, pub_b.table_obs,
            "TableObs scoreboard vector must be strictly suit-invariant!"
        );
        assert_eq!(full_perm_a.event_len, pub_b.event_len);
        assert_eq!(
            &full_perm_a.events[..full_perm_a.event_len as usize],
            &pub_b.events[..pub_b.event_len as usize],
            "128-step atomic EventHistory must commute strictly with S_3 suit permutation!"
        );

        // Check tie-break scalar `self_wins_tie[3]` at index 43..46:
        // Seat 0 beats Seat 1, 2, 3 on ties in Tenhou (`[1.0, 1.0, 1.0]`);
        // Seat 2 beats Seat 3 (`1.0`), loses tie to Seat 3? No, for Seat 2: rel1=Seat3 (`2<3 -> 1.0`), rel2=Seat0 (`2>0 -> 0.0`), rel3=Seat1 (`2>1 -> 0.0`)!
        assert_eq!(&pub_a.global[43..46], &[1.0, 1.0, 1.0]);
        let pub_seat2 = PublicObs::encode(&ks_a, 2);
        assert_eq!(&pub_seat2.global[43..46], &[1.0, 0.0, 0.0]);

        // Also check OracleHandsView suit equivariance & wall-independence!
        let ora_a = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_a, 0));
        let ora_b = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_b, 0));
        let permuted_ora_a = permute_spatial_tensor(&ora_a.spatial, ORACLE_SPATIAL_CHANNELS, perm);
        assert_eq!(ora_a.global, ora_b.global);
        assert_eq!(permuted_ora_a.as_slice(), ora_b.spatial.as_slice());
    }

    #[test]
    fn test_oracle_wall_non_spoiler_invariance_and_kan_select_flag() {
        // Two GameStates with IDENTICAL 4-player hands/rivers/dora, yet DIFFERENT future walls (`seed 1` vs `seed 2`
        // after overwriting initial hands to match) MUST produce 100% bit-identical `HandsOnlyOracleObs`!
        let g1 = GameState::new(RulesetConfig::m_league(), 101);
        let mut g2 = GameState::new(RulesetConfig::m_league(), 999_999);
        g2.kyoku.players = g1.kyoku.players.clone();
        g2.kyoku.dora_indicators = g1.kyoku.dora_indicators.clone();

        let o1 = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&g1.kyoku, 0));
        let o2 = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&g2.kyoku, 0));
        assert_eq!(o1.spatial, o2.spatial);
        assert_eq!(o1.global, o2.global);

        // Verify M-League split-tie flags (`self_wins_tie = [0.5, 0.5, 0.5]`, `is_split_tie_rule = 1.0`)
        let p_ml = PublicObs::encode(&g1.kyoku, 1);
        assert_eq!(&p_ml.global[43..47], &[0.5, 0.5, 0.5, 1.0]);

        // Verify `at_kan_select` micro-state flag (`global[62] == 1.0`)
        let p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("2222m7777p456s111z").unwrap(),
            last_drawn: Some((Tile34(21), false)),
            ..Default::default()
        };
        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(0),
            [
                p0,
                PlayerState::default(),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks.apply_action(0, Action::KAN);
        assert_eq!(ks.phase, DecisionPhase::KanSelect { actor: 0 });
        let obs_ks = PublicObs::encode(&ks, 0);
        assert_eq!(obs_ks.global[62], 1.0); // at_kan_select!
        assert_eq!(obs_ks.spatial[94 * 34 + 1], 1.0); // 2m kan candidate highlighted
        assert_eq!(obs_ks.spatial[94 * 34 + 15], 1.0); // 7p kan candidate highlighted
    }

    #[test]
    fn test_sanma_v2_obs_isomorphism_s2_equivariance_oracle_table_and_defense() {
        use janri_core::{DiscardRecord, RankWeights, meld};
        use janri_shanten::MeldKind;

        // 1. Strict tensor-shape isomorphism assertions (zero vocab/slot/cont expansion!)
        assert_eq!(V2_NUM_ENTITIES, 39);
        assert_eq!(V2_MAX_SLOTS, 76);
        assert_eq!(V2_CONT_DIM, 24);
        assert_eq!(TABLE_OBS_DIM, 48);
        assert_eq!(S2_SANMA_PERMUTATIONS, [[0, 1, 2], [0, 2, 1]]);
        assert_eq!(suit_permutations_for_players(3).len(), 2);
        assert_eq!(suit_permutations_for_players(4).len(), 6);

        // 2. Construct a rich 3-player Sanma kyoku (`S3` All-Last, `round_wind = 1, kyoku_idx = 2, oya = 2`,
        //    Seat 1 in Riichi at turn 1, Seat 2 extracted 2 Kitas at turns 0 & 2 -> turn 2 > riichi_turn 1 makes `4z` Genbutsu against Seat 1!,
        //    `dora_indicator = 3z` West -> `4z` is Dora so Seat 2's 2 Kitas yield `2 * (1 + 1) = 4` public dora han!,
        //    negative score `-1500` on Seat 1 while dummy `scores[3] == 0` must NEVER distort `min_score` or `places`!)
        let mk_sanma_state = |swap_pin_sou: bool| -> KyokuState {
            let perm = if swap_pin_sou { [0, 2, 1] } else { [0, 1, 2] };
            let pt = |t: Tile34| Tile34(permute_tile34(t.index(), perm) as u8);
            let ph = |s: &str| {
                let h = HandCounts::from_tenhou_str(s).unwrap();
                let mut out = HandCounts::default();
                for t in 0..34 {
                    out.counts[permute_tile34(t, perm)] = h.counts[t];
                }
                for su in 0..3 {
                    out.aka[perm[su]] = h.aka[su];
                }
                out
            };

            let mut p0 = PlayerState {
                hand: ph("19m23406p4567s114z"),
                last_drawn: Some((pt(Tile34(13)), true)), // 5pr (or 5sr when swapped)
                kita_count: 1,
                ..Default::default()
            };
            p0.kita_turns.push(0);
            p0.discards.push(DiscardRecord {
                tile: pt(Tile34(9 + 3)), // 4p (or 4s)
                is_aka: false,
                tsumogiri: false,
                is_riichi_declare: false,
                was_called: false,
                turn_idx: 0,
                meld_count_at_discard: 0,
            });

            // Seat 1: in Riichi at `turn_idx = 1`, tenpai on `11m 234567p 23456s`
            let mut p1 = PlayerState {
                hand: ph("11m234567p23456s"),
                is_riichi: true,
                ..Default::default()
            };
            p1.discards.push(DiscardRecord {
                tile: pt(Tile34(18 + 3)), // 4s (or 4p) Riichi declaration discard
                is_aka: false,
                tsumogiri: true,
                is_riichi_declare: true,
                was_called: false,
                turn_idx: 1,
                meld_count_at_discard: 0,
            });
            p1.furiten.record_own_discard(pt(Tile34(18 + 3)));

            // Seat 2: open flush Pon in Pinzu (or Souzu), 2 Kitas (`turn_idx = 0, 2`, where `2 > 1` is after Seat 1's Riichi!)
            let mut p2 = PlayerState {
                hand: ph("1199p223355z"),
                kita_count: 2,
                ..Default::default()
            };
            p2.kita_turns.push(0);
            p2.kita_turns.push(2);
            p2.melds.push(meld::make_meld(
                MeldKind::Pon,
                pt(Tile34(9 + 7)), // 888p (or 888s)
                0,
                Some(0),
            ));

            let mut ks = KyokuState::new_from_stream(
                RulesetConfig::tenhou_sanma_hanchan(),
                1, // South
                2, // South-3 (All-Last in 6-round Sanma!)
                2, // 2 honba (400 pts Ron / 200 each Tsumo)
                1, // 1 kyotaku
                2, // Oya = Seat 2
                [48_500, -1_500, 57_000, 0],
                Tile34::W, // 3z indicator -> 4z (North) is Dora!
                [p0, p1, p2, PlayerState::default()],
            );
            ks.global_turn_counter = 3;
            ks.live_remaining = 38;
            ks
        };

        let ks_a = mk_sanma_state(false);
        let ks_b = mk_sanma_state(true);

        // Verify Defense: Seat 2's un-Ron'd Kita at turn 2 (> Seat 1's riichi_turn 1) makes `4z` (`Tile34(30)`) Genbutsu against Seat 1!
        let gm1 = defense::compute_genbutsu_mask(&ks_a, 1);
        assert_ne!(
            gm1 & (1u64 << 30),
            0,
            "un-Ron'd Kita after Riichi must mark 4z as Genbutsu"
        );
        assert_eq!(defense::compute_genbutsu_mask(&ks_a, 3), 0);

        // Verify `V2EntityObs` from all 3 active perspectives (`viewer = 0, 1, 2`) under `$S_2$` (`perm = [0, 2, 1]`):
        for viewer in 0..3u8 {
            let cond_s = janri_core::V2RewardCond::new(RankWeights::TENHOU_SANMA, 0.0);
            let obs_a = V2EntityObs::encode(&ks_a, viewer, cond_s, 0.01, false);
            let obs_b = V2EntityObs::encode(&ks_b, viewer, cond_s, 0.01, false);
            let perm_a = permute_v2_entity_obs(&obs_a, [0, 2, 1]);
            assert_eq!(
                perm_a.cells, obs_b.cells,
                "Sanma V2EntityObs discrete cells must commute 100% strictly with S_2 [0,2,1] (viewer={viewer})"
            );
            for row in 0..V2_NUM_ENTITIES {
                for c in 0..V2_CONT_DIM {
                    assert!(
                        (perm_a.cont[row][c] - obs_b.cont[row][c]).abs() < 1e-6,
                        "Sanma V2EntityObs cont[{row}][{c}] mismatch under S_2 (viewer={viewer})"
                    );
                }
            }

            // Dummy 4th relative seat (`entity 37`) MUST be 100% absent `-1` and `0.0`!
            assert_eq!(obs_a.cells[37], [V2_ABSENT_CELL; V2_MAX_SLOTS]);
            assert_eq!(obs_a.cont[37], [0.0; V2_CONT_DIM]);

            // Check `4z` (`row 30`) `slots 53..57` (`revealed_at_end`) encode relative `[k0, k1, k2, -1]`:
            let exp_kitas = [
                ks_a.players[viewer as usize].kita_count as i16,
                ks_a.players[((viewer + 1) % 3) as usize].kita_count as i16,
                ks_a.players[((viewer + 2) % 3) as usize].kita_count as i16,
            ];
            for r in 0..3 {
                assert_eq!(
                    obs_a.cells[30][53 + r],
                    V2_TILE_OFFSETS[53 + r] + exp_kitas[r]
                );
            }
            assert_eq!(obs_a.cells[30][56], V2_ABSENT_CELL);

            // Global register `rc[15]`: `-1.0` for `tsumo_loss = true`
            assert_eq!(obs_a.cont[V2_REG_ENTITY][15], -1.0);
            // Global register `rc[12]` (`min_score`): must reflect `-1_500` (`(-1500 - 35000)/25000 = -1.46`), NOT `0`!
            assert!((obs_a.cont[V2_REG_ENTITY][12] - (-36_500.0 / 25_000.0)).abs() < 1e-6);

            // Check `OracleHandsView` & `AuxHiddenTargets`: dummy `opp_idx = 2` (`ora_sp[16..24]`, `ora_gl[16..24]`, `aux[2]`) strictly `0.0`!
            let view_a = OracleHandsView::from_kyoku(&ks_a, viewer);
            let ora_a = HandsOnlyOracleObs::encode(view_a);
            let aux_a = AuxHiddenTargets::extract(view_a);
            assert!(ora_a.spatial[16 * 34..24 * 34].iter().all(|&x| x == 0.0));
            assert_eq!(&ora_a.global[16..24], &[0.0; 8]);
            assert_eq!(aux_a.opp_owns_tile[2], [0.0; 34]);
            assert_eq!(aux_a.opp_active_wait[2], [0.0; 34]);

            // Check `encode_table_obs` for `TableValueHead`: All-Last (`table_obs[42] == 1.0`), `min_sc` reflects `-1_500` (`-0.15`), 4th seat slots `0.0`!
            let tbl = encode_table_obs(
                &ks_a.rules,
                ks_a.round_wind,
                ks_a.kyoku_idx,
                ks_a.honba,
                ks_a.kyotaku,
                ks_a.scores,
                viewer,
            );
            assert_eq!(tbl[17 + 3], 0.0);
            assert_eq!(tbl[21 + 3], 0.0);
            assert_eq!(&tbl[31..34], &[0.0, 0.0, 0.0]);
            assert_eq!(tbl[37], 0.0);
            assert_eq!(tbl[40], 0.0);
            assert_eq!(tbl[42], 1.0); // South-3 is All-Last (`round_num = 5`, `base_rounds = 6`)
            assert!((tbl[47] - (-0.15)).abs() < 1e-6);
        }

        // Check `rc[15] == 0.0` for Marudori (`tsumo_loss = false`) and `rc[15] == 1.0` for 4P!
        let mut ks_marudori = ks_a.clone();
        ks_marudori.rules = RulesetConfig::mahjong_soul_sanma_marudori();
        let obs_maru = V2EntityObs::encode(
            &ks_marudori,
            0,
            janri_core::V2RewardCond::new(RankWeights::MAHJONG_SOUL_SANMA, 0.0),
            0.01,
            false,
        );
        assert_eq!(obs_maru.cont[V2_REG_ENTITY][15], 0.0);

        let g4 = GameState::new(RulesetConfig::tenhou_hanchan(), 42);
        let obs_4p = V2EntityObs::encode(&g4.kyoku, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.01, false);
        assert_eq!(obs_4p.cont[V2_REG_ENTITY][15], 1.0);

        // Check 0-aka Sanma (`with_red_fives(0)`): an Ankan on `5p` (`aka_count = 0`) adds 0 phantom red dora!
        let rules_0aka = RulesetConfig::tenhou_sanma_hanchan().with_red_fives(0);
        let mut p_0aka: [PlayerState; 4] = Default::default();
        p_0aka[0].hand = HandCounts::from_tenhou_str("19m123p234s11z").unwrap();
        p_0aka[0].melds.push(janri_shanten::MeldInfo {
            kind: janri_shanten::MeldKind::Ankan,
            base_tile: Tile34(13), // 5p
            aka_count: 0,
            from_who: None,
            called_tile: None,
            called_is_aka: false,
        });
        p_0aka[1].hand = HandCounts::from_tenhou_str("19m1234678p1234s").unwrap();
        p_0aka[2].hand = HandCounts::from_tenhou_str("19m2346789p6789s").unwrap();
        let ks_0aka = KyokuState::new_from_stream(
            rules_0aka,
            0,
            0,
            0,
            0,
            0,
            [35_000, 35_000, 35_000, 0],
            Tile34(0), // 1m indicator -> 9m dora (so 5p is NOT dora)
            p_0aka,
        );
        let obs_0aka = V2EntityObs::encode(&ks_0aka, 0, janri_core::V2RewardCond::new(RankWeights::TENHOU_SANMA, 0.0), 0.01, false);
        // Seat 0 (`entity 34`), slot 16 (`seat_m_dora`) must be strictly `0` (not `1`!)
        assert_eq!(obs_0aka.cells[34][16], janri_obs_seat_offset_16());
        // Tile `5p` (`entity 13`), slot 60 (`not_public`) must be `0` (`V2_TILE_OFFSETS[60] + 0`)
        assert_eq!(obs_0aka.cells[13][60], V2_TILE_OFFSETS[60]);
    }

    fn janri_obs_seat_offset_16() -> i16 {
        crate::v2_obs::V2_SEAT_OFFSETS[16]
    }

    #[test]
    fn test_audit_exhausted_wait_discard_furiten_dama_post_discard_furiten_and_4p_zero_aka() {
        use janri_core::DiscardRecord;

        // 1. `[HIGH-01]` Exhausted 4th-copy wait in own river MUST still trigger discard furiten!
        //    Viewer (Seat 0) holds `11123m 456p 789s 11z` (structural waits `1m` & `4m`), and previously
        //    discarded the 4th copy of `1m` (`0` remaining unseen copies of `1m`, so public-capped
        //    `dist.waits_current` has bit `0` cleared, while `dist.raw_waits_current` retains bit `0`!).
        let mut p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("11123m456p789s11z").unwrap(),
            ..Default::default()
        };
        p0.discards.push(DiscardRecord {
            tile: Tile34(0), // 4th copy of `1m` in viewer's own river!
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });
        p0.furiten.record_own_discard(Tile34(0));

        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(27), // 1z dora indicator (does not consume 1m)
            [
                p0,
                PlayerState::default(),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks.phase = DecisionPhase::Claim {
            discarder: 1,
            tile: Tile34(3), // 4m (viewer's live wait, Ron illegal due to 1m discard furiten!)
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        let obs_claim = V2EntityObs::encode(&ks, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
        let fur_slot = V2_SEAT_SLOTS - 1;
        let fur_kind = obs_claim.cells[34][fur_slot] - V2_SEAT_OFFSETS[fur_slot];
        assert_eq!(
            fur_kind, 1,
            "Exhausted 4th-copy wait 1m in own river MUST encode fur_kind == 1 (discard furiten), got {fur_kind}"
        );
        let vf_4m = obs_claim.cells[3][18] - V2_TILE_OFFSETS[18];
        assert_eq!(
            vf_4m, 1,
            "13-tile v_kind==0 viewer_furiten on live wait 4m MUST be 1 (furiten), got {vf_4m}"
        );

        // Now give viewer a 14th tile `9p` (`SelfTurn`, `v_kind == 1`): discarding `9p` keeps hand
        // `11123m 456p 789s 11z` which is STILL discard-furiten on `1m` -> `viewer_furiten[9p] == 3`!
        ks.players[0].hand.add(Tile34(17), false); // 9p
        ks.players[0].last_drawn = Some((Tile34(17), false));
        ks.phase = DecisionPhase::SelfTurn { actor: 0 };
        let obs_turn = V2EntityObs::encode(&ks, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
        let vf_after_9p = obs_turn.cells[17][18] - V2_TILE_OFFSETS[18];
        assert_eq!(
            vf_after_9p, 3,
            "14-tile post-discard viewer_furiten after discarding 9p MUST be 3 (furiten) due to exhausted 1m in river, got {vf_after_9p}"
        );

        // 2. `[HIGH-02]` On `v_kind == 1` (`14` tiles), non-riichi `temp_furiten` MUST NOT poison
        //    post-discard `viewer_furiten[t]` (`2` = non-furiten), whereas Riichi permanent furiten
        //    encodes `3` (furiten)!
        let mut p0_dama = PlayerState {
            hand: HandCounts::from_tenhou_str("123m4569p23789s33z").unwrap(), // 14 tiles, discarding 9p waits on 1s/4s (clean river!)
            last_drawn: Some((Tile34(17), false)),
            ..Default::default()
        };
        p0_dama.furiten.temp_furiten = true;
        let mut ks_dama = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(27),
            [
                p0_dama,
                PlayerState::default(),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks_dama.phase = DecisionPhase::SelfTurn { actor: 0 };
        let obs_dama = V2EntityObs::encode(&ks_dama, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
        assert_eq!(
            obs_dama.cells[17][18] - V2_TILE_OFFSETS[18],
            2,
            "Own discard in non-riichi dama clears temp_furiten -> post-discard viewer_furiten[9p] must be 2"
        );
        ks_dama.players[0].is_riichi = true;
        let obs_riichi = V2EntityObs::encode(&ks_dama, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
        assert_eq!(
            obs_riichi.cells[17][18] - V2_TILE_OFFSETS[18],
            3,
            "Riichi pass-furiten is permanent -> post-discard viewer_furiten[9p] must be 3"
        );

        // 3. `[LOW-02]` 4P `with_red_fives(0)` encodes `not_public[5p] == 4` (4 normal copies, 0 red copies)
        //    instead of `9` (`4 + 5*1`):
        let ks_4p_no_aka = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan().with_red_fives(0),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            Default::default(),
        );
        let obs_4p_no_aka =
            V2EntityObs::encode(&ks_4p_no_aka, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
        assert_eq!(
            obs_4p_no_aka.cells[13][60] - V2_TILE_OFFSETS[60],
            4,
            "4P zero-aka ruleset must encode 4 unseen non-red 5p copies (class 4), not 9 (3 normal + 1 red)"
        );
    }
}
