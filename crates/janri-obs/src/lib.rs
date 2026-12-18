//! `janri-obs`: Native feature encoders (`PublicObs` & `HandsOnlyOracleObs`).

pub mod defense;
pub mod oracle_obs;
pub mod public_obs;
pub mod spec;
pub mod symmetry;
pub mod v2_obs;

pub use oracle_obs::{
    AuxHiddenTargets, HandsOnlyOracleObs, OpponentHandRef, OracleHandsView, encode_oracle_obs_into,
};
pub use public_obs::{
    PublicObs, encode_public_obs_into, encode_table_obs, encode_table_obs_into,
    encode_v2_extensions_into,
};
pub use spec::{
    HL_GAUSS_BINS, MAX_PUBLIC_EVENTS, NUM_PUBLIC_EVENT_KINDS, NUM_SEQ_TOKENS, NUM_TILE_TOKENS,
    OBS_SPEC_VERSION, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS, ORACLE_SPATIAL_FLOATS,
    PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_CHANNELS, PUBLIC_SPATIAL_FLOATS, TABLE_OBS_DIM,
    V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_CHANNELS, V2_EXTRA_SPATIAL_FLOATS,
};
pub use symmetry::{
    permute_action_logits, permute_packed_event, permute_public_obs, permute_spatial_tensor,
    permute_tile34,
};
pub use v2_obs::{
    REVERSAL_BASE_POINTS, V2_ABSENT_CELL, V2_CELL_VOCAB, V2_CONT_DIM, V2_MAX_SLOTS,
    V2_NUM_ENTITIES, V2_REG_ENTITY, V2_REG_OFFSETS, V2_REG_SLOT_SIZES, V2_REG_SLOTS,
    V2_SEAT_ENTITIES, V2_SEAT_OFFSETS, V2_SEAT_SLOT_SIZES, V2_SEAT_SLOTS, V2_TILE_ENTITIES,
    V2_TILE_OFFSETS, V2_TILE_SLOT_SIZES, V2_TILE_SLOTS, V2EntityObs, compute_reversal_classes,
    encode_v2_entity_obs_into, permute_v2_entity_obs,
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
}
