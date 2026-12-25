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
#[path = "v2_oracle_obs_tests.rs"]
mod tests;
