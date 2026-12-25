//! Compile-time non-spoiler, public-dead-capacity-aware symmetric 16-family DP `V2OracleObs`
//! (`[72, 34]` spatial + `[72]` global) encoder for `Janri v2` centralized `Q_oracle` Critic.
//!
//! **Anti-Spoiler Type Invariant**: [`V2OracleHandsView`] borrows ONLY the active opponents'
//! `(&HandCounts, &[MeldInfo], FuritenState, seat_wind)`, hero's held tile bitmask, round wind,
//! and viewer-independent `public_dead_counts: [u8; 34]`. It physically cannot access `Wall`,
//! `yama`, `rinshan`, or unflipped `dora` / `uradora` at compile time.

use crate::spec::{
    NUM_TILE_TOKENS, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_CHANNELS, V2_ORACLE_SPATIAL_FLOATS,
};
use crate::symmetry::permute_spatial_tensor;
use crate::v2_obs::compute_public_dead_counts;
use janri_core::{FuritenState, KyokuState};
use janri_shanten::{
    DISTANCE_UNREACHABLE, HandCounts, MeldInfo, NUM_DISTANCE_FAMILIES, PrivateDistanceResult,
    compute_private_distances_public_capped, compute_shanten_and_ukeire_for_players,
};

/// Decode a `PrivateDistanceResult` bucket `d = kind * 9 + v.min(8)` (`-1` absent, `18` unreachable)
/// into normalized remaining-draw proximity `(9 - (d % 9)) / 9.0` in `{0.0, 1/9, ..., 1.0}`.
#[inline]
pub fn decode_dp_prox(d: i8) -> f32 {
    if !(0..DISTANCE_UNREACHABLE).contains(&d) {
        0.0
    } else {
        (9 - ((d as i32) % 9)) as f32 / 9.0
    }
}

/// Restricted borrow of a single opponent's current private hand & exposed melds (zero `Wall` access).
#[derive(Clone, Copy, Debug)]
pub struct V2OracleOpponentRef<'a> {
    pub hand: &'a HandCounts,
    pub melds: &'a [MeldInfo],
    pub furiten: FuritenState,
    pub seat_wind: u8,
}

/// Compile-time wall-free view of the opponents (`0..3`: in 4P `Shimocha=0, Toimen=1, Kamicha=2`;
/// in 3P Sanma `Shimocha=0, Kamicha=1, Dummy=2`) plus public dead tile counts and hero's held mask.
#[derive(Clone, Copy, Debug)]
pub struct V2OracleHandsView<'a> {
    pub num_players: u8,
    pub round_wind: u8,
    pub hero_held_mask: u64,
    pub public_dead_counts: [u8; 34],
    pub opponents: [V2OracleOpponentRef<'a>; 3],
}

impl<'a> V2OracleHandsView<'a> {
    /// Extract a strictly non-spoiler view of the opponents' hands from `KyokuState`.
    #[inline]
    pub fn from_kyoku(kyoku: &'a KyokuState, hero_seat: u8) -> Self {
        let public_dead_counts = compute_public_dead_counts(kyoku);
        Self::from_kyoku_with_dead_counts(kyoku, hero_seat, public_dead_counts)
    }

    /// Extract a strictly non-spoiler view reusing precomputed table-wide `public_dead_counts`.
    #[inline]
    pub fn from_kyoku_with_dead_counts(
        kyoku: &'a KyokuState,
        hero_seat: u8,
        public_dead_counts: [u8; 34],
    ) -> Self {
        let p_cnt = kyoku.rules.active_players();
        let h = (hero_seat as usize) % p_cnt;
        let mut hero_held_mask = 0u64;
        for (t, &c) in kyoku.players[h].hand.counts.iter().enumerate() {
            if c > 0 {
                hero_held_mask |= 1u64 << t;
            }
        }
        let seat_ref = |s: usize| -> V2OracleOpponentRef<'a> {
            let p = &kyoku.players[s];
            V2OracleOpponentRef {
                hand: &p.hand,
                melds: &p.melds,
                furiten: p.furiten,
                seat_wind: if s < p_cnt {
                    kyoku.seat_wind(s as u8)
                } else {
                    3
                },
            }
        };
        let opponents = if p_cnt == 3 {
            [
                seat_ref((h + 1) % 3),
                seat_ref((h + 2) % 3),
                seat_ref(3), // permanent dummy seat 3
            ]
        } else {
            [
                seat_ref((h + 1) % 4),
                seat_ref((h + 2) % 4),
                seat_ref((h + 3) % 4),
            ]
        };
        Self {
            num_players: kyoku.rules.num_players,
            round_wind: kyoku.round_wind,
            hero_held_mask,
            public_dead_counts,
            opponents,
        }
    }
}

/// Stack-allocated `Janri v2` `V2OracleObs` (`[72, 34]` spatial + `[72]` global) tensor pair.
#[derive(Clone, Debug, PartialEq)]
pub struct V2OracleObs {
    /// Row-major `[72, 34]` spatial tensor (`spatial[ch * 34 + tile]`).
    pub spatial: [f32; V2_ORACLE_SPATIAL_FLOATS],
    /// `[72]` scalar vector (`3` opponents × `24` scalars).
    pub global: [f32; V2_ORACLE_GLOBAL_DIM],
}

impl Default for V2OracleObs {
    fn default() -> Self {
        Self {
            spatial: [0.0; V2_ORACLE_SPATIAL_FLOATS],
            global: [0.0; V2_ORACLE_GLOBAL_DIM],
        }
    }
}

impl V2OracleObs {
    #[inline]
    pub fn encode(view: V2OracleHandsView<'_>) -> Self {
        let mut obs = Self::default();
        encode_v2_oracle_obs_into(view, &mut obs.spatial, &mut obs.global);
        obs
    }

    #[inline]
    pub fn encode_with_dp(
        view: V2OracleHandsView<'_>,
        opp_dists: &[&PrivateDistanceResult],
    ) -> Self {
        let mut obs = Self::default();
        encode_v2_oracle_obs_with_dp_into(view, opp_dists, &mut obs.spatial, &mut obs.global);
        obs
    }
}

/// Zero-allocation encoder writing `V2OracleObs` into `[72 * 34]` and `[72]` buffers.
pub fn encode_v2_oracle_obs_into(
    view: V2OracleHandsView<'_>,
    spatial: &mut [f32; V2_ORACLE_SPATIAL_FLOATS],
    global: &mut [f32; V2_ORACLE_GLOBAL_DIM],
) {
    let active_opps = if view.num_players == 3 { 2 } else { 3 };
    let d0 = compute_private_distances_public_capped(
        &view.opponents[0].hand.counts,
        view.opponents[0].melds,
        &view.public_dead_counts,
        view.opponents[0].seat_wind,
        view.round_wind,
    );
    let d1 = compute_private_distances_public_capped(
        &view.opponents[1].hand.counts,
        view.opponents[1].melds,
        &view.public_dead_counts,
        view.opponents[1].seat_wind,
        view.round_wind,
    );
    if active_opps == 2 {
        encode_v2_oracle_obs_with_dp_into(view, &[&d0, &d1], spatial, global);
    } else {
        let d2 = compute_private_distances_public_capped(
            &view.opponents[2].hand.counts,
            view.opponents[2].melds,
            &view.public_dead_counts,
            view.opponents[2].seat_wind,
            view.round_wind,
        );
        encode_v2_oracle_obs_with_dp_into(view, &[&d0, &d1, &d2], spatial, global);
    }
}

/// Zero-allocation encoder writing `V2OracleObs` reusing precomputed opponent `PrivateDistanceResult`s
/// (`opp_dists` has length `>= 2` in 3P Sanma and `>= 3` in 4P).
#[allow(clippy::needless_range_loop)]
pub fn encode_v2_oracle_obs_with_dp_into(
    view: V2OracleHandsView<'_>,
    opp_dists: &[&PrivateDistanceResult],
    spatial: &mut [f32; V2_ORACLE_SPATIAL_FLOATS],
    global: &mut [f32; V2_ORACLE_GLOBAL_DIM],
) {
    spatial.fill(0.0);
    global.fill(0.0);

    #[inline(always)]
    fn set_ora(buf: &mut [f32; V2_ORACLE_SPATIAL_FLOATS], ch: usize, tile: usize, val: f32) {
        buf[ch * NUM_TILE_TOKENS + tile] = val;
    }

    let is_sanma = view.num_players == 3;
    let active_opps = if is_sanma { 2 } else { 3 };
    debug_assert!(opp_dists.len() >= active_opps);

    for opp_idx in 0..active_opps {
        let opp = &view.opponents[opp_idx];
        let dist = opp_dists[opp_idx];
        let base_ch = 24 * opp_idx;
        let base_g = 24 * opp_idx;

        let hand_total = opp.hand.total_tiles() as usize;
        let opp_is_3k2 = hand_total % 3 == 2;

        // 1. Thermometer closed hand counts (`ch + 0..4`) & red-five flag (`ch + 4`)
        for (t, &c) in opp.hand.counts.iter().enumerate() {
            if is_sanma && (1..=7).contains(&t) {
                continue;
            }
            for k in 0..4usize {
                if c > (k as u8) {
                    set_ora(spatial, base_ch + k, t, 1.0);
                }
            }
        }
        if !is_sanma && opp.hand.aka[0] {
            set_ora(spatial, base_ch + 4, 4, 1.0);
        }
        if opp.hand.aka[1] {
            set_ora(spatial, base_ch + 4, 13, 1.0);
        }
        if opp.hand.aka[2] {
            set_ora(spatial, base_ch + 4, 22, 1.0);
        }

        // 2. Uncapped structural shanten/waits for official furiten rules (including 0-copy karaten furiten!),
        //    paired with public-dead-capped live capacity for true wait & direct Ron danger channels.
        let su = compute_shanten_and_ukeire_for_players(
            &opp.hand.counts,
            opp.melds.len(),
            view.num_players,
        );
        let raw_waits_mask = if su.shanten == 0 { su.ukeire_mask } else { 0 };
        let is_furiten = opp.furiten.is_any_furiten(raw_waits_mask);

        let capped_tenpai_waits = if opp_is_3k2 {
            let mut w14 = 0u64;
            for u in 0..34usize {
                if opp.hand.counts[u] > 0 {
                    w14 |= dist.waits_after_discard[u];
                }
            }
            w14
        } else if su.shanten == 0 {
            dist.waits_current
        } else {
            0
        };

        for t in 0..34usize {
            if is_sanma && (1..=7).contains(&t) {
                continue;
            }
            let used = opp.hand.counts[t].saturating_add(view.public_dead_counts[t]);
            let c_rem = 4u8.saturating_sub(used);
            let rem_norm = (c_rem as f32) * 0.25;

            if (su.ukeire_mask & (1u64 << t)) != 0 && c_rem > 0 {
                set_ora(spatial, base_ch + 5, t, rem_norm);
            }
            if (capped_tenpai_waits & (1u64 << t)) != 0 && c_rem > 0 {
                set_ora(spatial, base_ch + 6, t, rem_norm);
                if !opp_is_3k2 && !is_furiten && (view.hero_held_mask & (1u64 << t)) != 0 {
                    set_ora(spatial, base_ch + 7, t, 1.0);
                }
            }

            // 3. 16 `$S_3$`-equivariant `tile_struct` DP channels (`ch + 8..24`)
            for f in 0..NUM_DISTANCE_FAMILIES {
                let p = decode_dp_prox(dist.tile_struct[t][f]);
                if p > 0.0 {
                    set_ora(spatial, base_ch + 8 + f, t, p);
                }
            }
        }

        // 4. Global scalars (`base_g + 0..24`): 5 shanten one-hot + 3 furiten flags + 16 `seat_yaku` DP
        let bucket = su.shanten.clamp(0, 4) as usize;
        global[base_g + bucket] = 1.0;
        if opp.furiten.is_discard_furiten(raw_waits_mask) {
            global[base_g + 5] = 1.0;
        }
        if opp.furiten.temp_furiten {
            global[base_g + 6] = 1.0;
        }
        if opp.furiten.riichi_furiten {
            global[base_g + 7] = 1.0;
        }
        for f in 0..NUM_DISTANCE_FAMILIES {
            global[base_g + 8 + f] = decode_dp_prox(dist.seat_yaku[f]);
        }
    }
}

/// Permute a [`V2OracleObs`] under an `$S_3$` (or `$S_2$` Sanma) suit permutation `suit_perm`.
pub fn permute_v2_oracle_obs_s3(obs: &V2OracleObs, suit_perm: [usize; 3]) -> V2OracleObs {
    if suit_perm == [0, 1, 2] {
        return obs.clone();
    }
    let sp_vec = permute_spatial_tensor(&obs.spatial, V2_ORACLE_SPATIAL_CHANNELS, suit_perm);
    let mut spatial = [0.0f32; V2_ORACLE_SPATIAL_FLOATS];
    spatial.copy_from_slice(&sp_vec);
    V2OracleObs {
        spatial,
        global: obs.global,
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use crate::symmetry::{S2_SANMA_PERMUTATIONS, S3_SUIT_PERMUTATIONS, permute_tile34};
    use crate::v2_obs::V2EntityObs;
    use janri_core::{DiscardRecord, GameState, PlayerState, RulesetConfig, meld};
    use janri_shanten::{DISTANCE_ABSENT, MeldKind, Tile34};

    #[test]
    fn test_v2_oracle_dp_monotonicity_karaten_filter_wall_non_spoiler_and_shared_dp() {
        // 1. Direct bucket boundary & monotonicity checks on real hands:
        assert_eq!(decode_dp_prox(DISTANCE_ABSENT), 0.0);
        assert_eq!(decode_dp_prox(DISTANCE_UNREACHABLE), 0.0);

        // Seat 0 (hero): holds `1m` and `4m` (`14m 123p 456s 11122z`)
        let p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("14m123p456s11122z").unwrap(),
            last_drawn: Some((Tile34(3), false)),
            ..Default::default()
        };

        // Seat 1 (`opp_idx = 0`): 14-tile `MeldDiscard` hand after Chi `123m` (`11` closed + 1 Chi = `3k+2`!):
        // `23p 456s 789s 55z 6z` -> discarding `6z` (`Tile34(32)`) reaches Tenpai (`d = 10`, `prox = 8/9`),
        // AND Chiitoitsu (`family 1`) after open Chi is physically unreachable (`d = 18`, `prox = 0.0`)!
        let mut p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("23p456789s556z").unwrap(),
            ..Default::default()
        };
        p1.melds
            .push(meld::make_meld(MeldKind::Chi, Tile34(0), 0, Some(0)));

        // Seat 2 (`opp_idx = 1`): 13-tile Tenpai hand `23m 234p 345s 22233z` waiting on `1m` & `4m`!
        // We will put ALL 4 copies of `1m` dead on the table (`1` in p1's Chi + `3` uncalled discards by p3),
        // making `1m` a 0-copy karaten wait while `4m` is live!
        let p2 = PlayerState {
            hand: HandCounts::from_tenhou_str("23m234p345s22233z").unwrap(),
            ..Default::default()
        };

        // Seat 3 (`opp_idx = 2`): 13-tile 1-shanten hand `123m 45p 78s 44467z` (Wait: `45p 78s 67z` has no pair & 2 incomplete -> 2-shanten!
        // Let's check: `123m 444z` = 2 sets; `45p 78s 66z` = 2 taatsu + 1 pair = 1-shanten!; `45p 79s 6z 7z` = 2-shanten!).
        let p3_1sh = PlayerState {
            hand: HandCounts::from_tenhou_str("567m45p78s444667z").unwrap(),
            ..Default::default()
        };
        let mut p3_with_dead_1m = p3_1sh;
        for turn in 0..3u8 {
            p3_with_dead_1m.discards.push(DiscardRecord {
                tile: Tile34(0), // 3 dead `1m`s + 1 `1m` in p1's Chi = 4 public dead `1m`s!
                is_aka: false,
                tsumogiri: false,
                is_riichi_declare: false,
                was_called: false,
                turn_idx: turn,
                meld_count_at_discard: 0,
            });
        }

        let ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(8), // 9m dora marker
            [p0, p1, p2, p3_with_dead_1m],
        );

        let dead = compute_public_dead_counts(&ks);
        assert_eq!(dead[0], 4, "all 4 copies of 1m must be publicly dead");

        // Verify shared-DP whole-table deduplication is 100% bit-identical to standalone encoders!
        let dists: [PrivateDistanceResult; 4] = std::array::from_fn(|s| {
            compute_private_distances_public_capped(
                &ks.players[s].hand.counts,
                &ks.players[s].melds,
                &dead,
                ks.seat_wind(s as u8),
                ks.round_wind,
            )
        });
        for s in 0..4u8 {
            let e_standalone = V2EntityObs::encode(&ks, s, janri_core::V2RewardCond::TENHOU_ORIGIN, 0.003, false);
            let e_shared = V2EntityObs::encode_with_dp(
                &ks,
                s,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                0.003,
                false,
                Some(&dists[s as usize]),
            );
            assert_eq!(e_standalone.cells, e_shared.cells);
            assert_eq!(e_standalone.cont, e_shared.cont);
            assert_eq!(
                e_standalone.cont[38][14], 0.0,
                "rc[14] must be 0.0 at alpha=0.003"
            );

            let view_a = V2OracleHandsView::from_kyoku(&ks, s);
            let view_b = V2OracleHandsView::from_kyoku_with_dead_counts(&ks, s, dead);
            let o_standalone = V2OracleObs::encode(view_a);
            let h = s as usize;
            let o_shared = V2OracleObs::encode_with_dp(
                view_b,
                &[
                    &dists[(h + 1) % 4],
                    &dists[(h + 2) % 4],
                    &dists[(h + 3) % 4],
                ],
            );
            assert_eq!(
                o_standalone, o_shared,
                "shared-DP V2OracleObs must be bit-identical"
            );
        }

        // Check DP raw codes & monotonic proximity chain from Hero = Seat 0's perspective:
        // - `opp_idx = 0` is Seat 1 (14-tile `MeldDiscard` after Chi):
        //   Chiitoitsu (`family 1`) MUST have `d == 18` (`prox == 0.0`)!
        //   Discarding `6z` (`t = 32`) into Tenpai MUST have `d == 10` (`prox == 8/9`), `seat_yaku[0]` has `d == 10` (`prox == 8/9`).
        assert_eq!(dists[1].seat_yaku[1], DISTANCE_UNREACHABLE);
        assert_eq!(dists[1].tile_struct[32][0], 10);
        assert_eq!(dists[1].seat_yaku[0], 10);

        // - `opp_idx = 1` is Seat 2 (13-tile Tenpai waiting on `4m` live, `1m` 4-dead karaten):
        //   `4m` (`t = 3`) has `d == 0` (`prox == 1.0`), `seat_yaku[0]` has `d == 1` (`prox == 8/9`).
        assert_eq!(dists[2].tile_struct[3][0], 0);
        assert_eq!(dists[2].seat_yaku[0], 1);

        // - `opp_idx = 2` is Seat 3 (13-tile 1-shanten):
        //   `3p` (`t = 9 + 2 = 11`) advances 1-shanten -> Tenpai (`d == 1`, `prox == 8/9`), `seat_yaku[0]` has `d == 2` (`prox == 7/9`).
        assert_eq!(dists[3].tile_struct[11][0], 1);
        assert_eq!(dists[3].seat_yaku[0], 2);

        // Also check 2-shanten & completed 14-tile Agari hand for full chain:
        let h_2sh = HandCounts::from_tenhou_str("567m45p79s444567z").unwrap(); // 678z not a sequence! 444z + 567m = 2 sets, 45p + 79s = 2 taatsu, no pair -> 2-shanten (`seat_yaku = 3`, drawing `3p` -> `d = 2`, `7/9`)
        let d_2sh = compute_private_distances_public_capped(&h_2sh.counts, &[], &[0; 34], 0, 0);
        assert_eq!(d_2sh.seat_yaku[0], 3);
        assert_eq!(d_2sh.tile_struct[11][0], 2);

        let h_agari14 = HandCounts::from_tenhou_str("123456m234p345s22z").unwrap();
        let d_agari14 =
            compute_private_distances_public_capped(&h_agari14.counts, &[], &[0; 34], 0, 0);
        assert_eq!(d_agari14.seat_yaku[0], 9);

        let ora0 = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks, 0));
        let get_sp = |o: &V2OracleObs, opp_i: usize, ch_off: usize, t: usize| -> f32 {
            o.spatial[(24 * opp_i + ch_off) * 34 + t]
        };

        // Chain 1 (`tile_struct` family 0):
        // 13-tile Tenpai live wait (1.0) > 14-tile MeldDiscard Tenpai discard (8/9) == 13-tile 1-shanten ukeire (8/9)
        // > 13-tile 2-shanten ukeire (7/9) > open-Chi Chiitoitsu (0.0)
        let p_tenpai_wait = get_sp(&ora0, 1, 8, 3); // 1.0
        let p_meld14_tenpai_disc = get_sp(&ora0, 0, 8, 32); // 8/9
        let p_1sh_ukeire = get_sp(&ora0, 2, 8, 11); // 8/9
        let p_2sh_ukeire = decode_dp_prox(d_2sh.tile_struct[11][0]); // 7/9
        let p_chi_chiitoi = get_sp(&ora0, 0, 8 + 1, 32); // 0.0
        assert!((p_tenpai_wait - 1.0).abs() < 1e-6);
        assert!((p_meld14_tenpai_disc - 8.0 / 9.0).abs() < 1e-6);
        assert!((p_1sh_ukeire - 8.0 / 9.0).abs() < 1e-6);
        assert!((p_2sh_ukeire - 7.0 / 9.0).abs() < 1e-6);
        assert_eq!(p_chi_chiitoi, 0.0);
        assert!(p_tenpai_wait > p_meld14_tenpai_disc);
        assert!((p_meld14_tenpai_disc - p_1sh_ukeire).abs() < 1e-6);
        assert!(p_1sh_ukeire > p_2sh_ukeire);
        assert!(p_2sh_ukeire > p_chi_chiitoi);

        // Chain 2 (`seat_yaku` family 0):
        // 14-tile Agari (1.0) > 14-tile MeldDiscard Tenpai (8/9) == 13-tile Tenpai (8/9) > 13-tile 1-shanten (7/9) > open-Chi Chiitoitsu (0.0)
        let sy_agari14 = decode_dp_prox(d_agari14.seat_yaku[0]);
        let sy_meld14 = ora0.global[8];
        let sy_tenpai13 = ora0.global[24 + 8];
        let sy_1sh = ora0.global[48 + 8];
        let sy_chi_chiitoi = ora0.global[8 + 1];
        assert!((sy_agari14 - 1.0).abs() < 1e-6);
        assert!(sy_agari14 > sy_meld14);
        assert!((sy_meld14 - sy_tenpai13).abs() < 1e-6);
        assert!(sy_tenpai13 > sy_1sh);
        assert!(sy_1sh > sy_chi_chiitoi);
        assert_eq!(sy_chi_chiitoi, 0.0);

        // Karaten filter check on Seat 2 (`opp_idx = 1`):
        // `1m` (`t = 0`, 4 copies publicly dead!) must have `0.0` live wait and `0.0` deal-in danger even though Hero holds `1m` (hypothetical) & `4m`;
        // `4m` (`t = 3`, live!) has `> 0.0` live wait and `1.0` direct deal-in danger!
        assert_eq!(
            get_sp(&ora0, 1, 6, 0),
            0.0,
            "4-dead karaten wait must be 0.0"
        );
        assert_eq!(
            get_sp(&ora0, 1, 7, 0),
            0.0,
            "4-dead karaten deal-in danger must be 0.0"
        );
        assert!(get_sp(&ora0, 1, 6, 3) > 0.0);
        assert_eq!(
            get_sp(&ora0, 1, 7, 3),
            1.0,
            "live 4m held by hero must be 1.0 danger"
        );

        // Now mark Seat 2 as having previously discarded `1m` (karaten discard-furiten!):
        // Even though `1m` is 4-dead, official rules make Seat 2 furiten, locking out Ron danger on live `4m`!
        let mut ks_karaten_fur = ks.clone();
        ks_karaten_fur.players[2]
            .furiten
            .record_own_discard(Tile34(0));
        let ora0_fur = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_karaten_fur, 0));
        assert_eq!(
            ora0_fur.global[24 + 5],
            1.0,
            "discarding 4-dead karaten 1m must still trigger discard furiten"
        );
        assert_eq!(
            get_sp(&ora0_fur, 1, 7, 3),
            0.0,
            "karaten furiten must zero out direct Ron danger on live 4m"
        );

        // 2. Non-spoiler `Wall` invariance: scrambling future unseen wall tiles produces 100% bit-identical `V2OracleObs`!
        let g1 = GameState::new(RulesetConfig::tenhou_hanchan(), 20261222);
        let mut g2 = GameState::new(RulesetConfig::tenhou_hanchan(), 987654321);
        g2.kyoku.players = g1.kyoku.players.clone();
        g2.kyoku.dora_indicators = g1.kyoku.dora_indicators.clone();
        g2.kyoku.dora_indicator_aka_mask = g1.kyoku.dora_indicator_aka_mask;
        for hero in 0..4u8 {
            let o1 = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&g1.kyoku, hero));
            let o2 = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&g2.kyoku, hero));
            assert_eq!(o1, o2);
        }
    }

    #[test]
    fn test_v2_oracle_obs_s3_4p_and_s2_3p_sanma_equivariance() {
        let permute_kyoku = |ks: &KyokuState, perm: [usize; 3]| -> KyokuState {
            let pt = |t: Tile34| Tile34(permute_tile34(t.index(), perm) as u8);
            let mut out = ks.clone();
            for pl in &mut out.players {
                let mut nh = HandCounts::default();
                for t in 0..34 {
                    nh.counts[permute_tile34(t, perm)] = pl.hand.counts[t];
                }
                for su in 0..3 {
                    nh.aka[perm[su]] = pl.hand.aka[su];
                }
                pl.hand = nh;
                pl.last_drawn = pl.last_drawn.map(|(t, a)| (pt(t), a));
                for m in &mut pl.melds {
                    m.base_tile = pt(m.base_tile);
                    m.called_tile = m.called_tile.map(pt);
                }
                for d in &mut pl.discards {
                    d.tile = pt(d.tile);
                }
                let mut new_fur_mask = 0u64;
                for t in 0..34 {
                    if (pl.furiten.discarded_mask & (1u64 << t)) != 0 {
                        new_fur_mask |= 1u64 << permute_tile34(t, perm);
                    }
                }
                pl.furiten.discarded_mask = new_fur_mask;
            }
            for ind in &mut out.dora_indicators {
                *ind = pt(*ind);
            }
            let mut new_aka_mask = 0u8;
            for su in 0..3 {
                if (out.dora_indicator_aka_mask & (1u8 << su)) != 0 {
                    new_aka_mask |= 1u8 << perm[su];
                }
            }
            out.dora_indicator_aka_mask = new_aka_mask;
            out
        };

        // 4P: all 6 `$S_3$` permutations on a rich mid-game state with melds, red fives, and furiten
        let mut p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("2233446688s66z0m").unwrap(),
            ..Default::default()
        };
        p0.furiten.record_own_discard(Tile34(0));
        let mut p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("406789m2234z").unwrap(),
            ..Default::default()
        };
        p1.melds
            .push(meld::make_meld(MeldKind::Chi, Tile34(0), 0, Some(0)));
        let mut p2 = PlayerState {
            hand: HandCounts::from_tenhou_str("23m234067p345s33z").unwrap(),
            ..Default::default()
        };
        p2.furiten.temp_furiten = true;
        let p3 = PlayerState {
            hand: HandCounts::from_tenhou_str("19m19p19s1234567z").unwrap(),
            ..Default::default()
        };
        let ks4 = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            1,
            2,
            1,
            1,
            2,
            [31_000, 19_000, 28_000, 22_000],
            Tile34(4),
            [p0, p1, p2, p3],
        );

        for &perm in &S3_SUIT_PERMUTATIONS {
            let ks4_p = permute_kyoku(&ks4, perm);
            for hero in 0..4u8 {
                let oa = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks4, hero));
                let ob = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks4_p, hero));
                let oa_p = permute_v2_oracle_obs_s3(&oa, perm);
                assert_eq!(
                    oa_p, ob,
                    "4P V2OracleObs failed S_3 equivariance for perm={perm:?} hero={hero}"
                );
            }
        }

        // 3P Sanma: `$S_2$` equivariance + dummy `opp_idx = 2` (`48..72`) & `2m..8m` (`1..=7`) strictly `0.0`!
        let mut sp0 = PlayerState {
            hand: HandCounts::from_tenhou_str("19m23406p4567s11z").unwrap(),
            kita_count: 1,
            ..Default::default()
        };
        sp0.furiten.record_own_discard(Tile34(9 + 1));
        let sp1 = PlayerState {
            hand: HandCounts::from_tenhou_str("11m234567p23456s").unwrap(),
            is_riichi: true,
            ..Default::default()
        };
        let mut sp2 = PlayerState {
            hand: HandCounts::from_tenhou_str("1199p223355z").unwrap(),
            kita_count: 2,
            ..Default::default()
        };
        sp2.melds
            .push(meld::make_meld(MeldKind::Pon, Tile34(9 + 7), 0, Some(0)));
        let ks3 = KyokuState::new_from_stream(
            RulesetConfig::tenhou_sanma_hanchan(),
            1,
            1,
            0,
            1,
            1,
            [42_000, 21_000, 42_000, 0],
            Tile34::W,
            [sp0, sp1, sp2, PlayerState::default()],
        );

        for &perm in &S2_SANMA_PERMUTATIONS {
            let ks3_p = permute_kyoku(&ks3, perm);
            for hero in 0..3u8 {
                let oa = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3, hero));
                let ob = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3_p, hero));
                let oa_p = permute_v2_oracle_obs_s3(&oa, perm);
                assert_eq!(
                    oa_p, ob,
                    "3P Sanma V2OracleObs failed S_2 equivariance for perm={perm:?} hero={hero}"
                );

                // Dummy 3rd opponent (`opp_idx = 2`, channels `48..72` and globals `48..72`) strictly `0.0`!
                assert!(oa.spatial[48 * 34..72 * 34].iter().all(|&v| v == 0.0));
                assert!(oa.global[48..72].iter().all(|&v| v == 0.0));
                // Sanma absent tiles `2m..8m` (`1..=7`) strictly `0.0` across all 72 channels!
                for ch in 0..V2_ORACLE_SPATIAL_CHANNELS {
                    for t in 1..=7 {
                        assert_eq!(oa.spatial[ch * 34 + t], 0.0);
                    }
                }
            }
        }
    }
}
