//! Compile-time non-spoiler `HandsOnlyOracleObs` (`[24, 34]` spatial + `[24]` global) encoder.
//!
//! **Anti-Spoiler Type Invariant**: [`OracleHandsView`] borrows ONLY the 3 opponents' [`HandCounts`],
//! meld counts, and [`FuritenState`]. It physically cannot access `Wall`, `yama`, `rinshan`, or unflipped
//! `dora` / `uradora`, eliminating future-draw leakage and mod-4 call-shift Critic noise at compile time!

use crate::spec::{
    NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS, ORACLE_SPATIAL_FLOATS,
};
use janri_core::{FuritenState, KyokuState};
use janri_shanten::{HandCounts, compute_shanten_and_ukeire_for_players};

/// Restricted borrow of a single opponent's current private hand state (zero `Wall` access).
#[derive(Clone, Copy, Debug)]
pub struct OpponentHandRef<'a> {
    pub hand: &'a HandCounts,
    pub num_melds: usize,
    pub furiten: FuritenState,
}

/// Compile-time wall-free view of the opponents (`0..3`: in 4P `Shimocha=0, Toimen=1, Kamicha=2`;
/// in 3P Sanma `Shimocha=0, Kamicha=1, Dummy=2`) plus hero's held tile bitmask.
#[derive(Clone, Copy, Debug)]
pub struct OracleHandsView<'a> {
    pub num_players: u8,
    pub hero_held_mask: u64,
    pub opponents: [OpponentHandRef<'a>; 3],
}

impl<'a> OracleHandsView<'a> {
    /// Extract a strictly non-spoiler view of the opponents' hands from `KyokuState`.
    #[inline]
    pub fn from_kyoku(kyoku: &'a KyokuState, hero_seat: u8) -> Self {
        let p_cnt = kyoku.rules.active_players();
        let h = (hero_seat as usize) % p_cnt;
        let mut hero_held_mask = 0u64;
        for (t, &c) in kyoku.players[h].hand.counts.iter().enumerate() {
            if c > 0 {
                hero_held_mask |= 1u64 << t;
            }
        }
        let seat_ref = |s: usize| -> OpponentHandRef<'a> {
            let p = &kyoku.players[s];
            OpponentHandRef {
                hand: &p.hand,
                num_melds: p.melds.len(),
                furiten: p.furiten,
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
            hero_held_mask,
            opponents,
        }
    }
}

/// Stack-allocated `HandsOnlyOracleObs` tensor pair for training-time Dual-Head Critic (`V_oracle`).
#[derive(Clone, Debug)]
pub struct HandsOnlyOracleObs {
    /// Row-major `[24, 34]` spatial tensor (`spatial[ch * 34 + tile]`).
    pub spatial: [f32; ORACLE_SPATIAL_FLOATS],
    /// `[24]` scalar vector.
    pub global: [f32; ORACLE_GLOBAL_DIM],
}

impl Default for HandsOnlyOracleObs {
    fn default() -> Self {
        Self {
            spatial: [0.0; ORACLE_SPATIAL_FLOATS],
            global: [0.0; ORACLE_GLOBAL_DIM],
        }
    }
}

impl HandsOnlyOracleObs {
    #[inline]
    pub fn encode(view: OracleHandsView<'_>) -> Self {
        let mut obs = Self::default();
        encode_oracle_obs_into(view, &mut obs.spatial, &mut obs.global);
        obs
    }
}

/// Ground-truth auxiliary target labels for `AuxHiddenHead` (`opp_has_tile[3][34]` & `opp_tenpai_wait[3][34]`).
#[derive(Clone, Debug)]
pub struct AuxHiddenTargets {
    /// `1.0` iff opponent `opp_idx` (`0..3`) currently holds `>= 1` closed copy of `tile` (`0..34`).
    pub opp_owns_tile: [[f32; 34]; 3],
    /// `1.0` iff opponent `opp_idx` (`0..3`) is `0`-shanten tenpai (and non-furiten) waiting on `tile` (`0..34`).
    pub opp_active_wait: [[f32; 34]; 3],
}

impl AuxHiddenTargets {
    #[allow(clippy::needless_range_loop)]
    pub fn extract(view: OracleHandsView<'_>) -> Self {
        let mut opp_owns_tile = [[0.0f32; 34]; 3];
        let mut opp_active_wait = [[0.0f32; 34]; 3];
        let active_opps = if view.num_players == 3 { 2 } else { 3 };
        for (i, opp) in view.opponents.iter().take(active_opps).enumerate() {
            for t in 0..34usize {
                if view.num_players == 3 && (1..=7).contains(&t) {
                    continue;
                }
                if opp.hand.counts[t] > 0 {
                    opp_owns_tile[i][t] = 1.0;
                }
            }
            let su = compute_shanten_and_ukeire_for_players(
                &opp.hand.counts,
                opp.num_melds,
                view.num_players,
            );
            if su.shanten == 0 && !opp.furiten.is_any_furiten(su.ukeire_mask) {
                for t in 0..34usize {
                    if (su.ukeire_mask & (1u64 << t)) != 0 {
                        opp_active_wait[i][t] = 1.0;
                    }
                }
            }
        }
        Self {
            opp_owns_tile,
            opp_active_wait,
        }
    }
}

/// Zero-allocation encoder writing `HandsOnlyOracleObs` directly into `[24 * 34]` and `[24]` buffers.
pub fn encode_oracle_obs_into(
    view: OracleHandsView<'_>,
    spatial: &mut [f32; ORACLE_SPATIAL_FLOATS],
    global: &mut [f32; ORACLE_GLOBAL_DIM],
) {
    spatial.fill(0.0);
    global.fill(0.0);

    #[inline(always)]
    fn set_ora(buf: &mut [f32; ORACLE_SPATIAL_FLOATS], ch: usize, tile: usize, val: f32) {
        buf[ch * NUM_TILE_TOKENS + tile] = val;
    }

    let active_opps = if view.num_players == 3 { 2 } else { 3 };
    for (opp_idx, opp) in view.opponents.iter().take(active_opps).enumerate() {
        let base_ch = 8 * opp_idx;
        let base_g = 8 * opp_idx;

        for (t, &c) in opp.hand.counts.iter().enumerate() {
            if view.num_players == 3 && (1..=7).contains(&t) {
                continue;
            }
            for k in 0..4usize {
                if c > (k as u8) {
                    set_ora(spatial, base_ch + k, t, 1.0);
                }
            }
        }
        if view.num_players != 3 && opp.hand.aka[0] {
            set_ora(spatial, base_ch + 4, 4, 1.0);
        }
        if opp.hand.aka[1] {
            set_ora(spatial, base_ch + 4, 13, 1.0);
        }
        if opp.hand.aka[2] {
            set_ora(spatial, base_ch + 4, 22, 1.0);
        }

        let su = compute_shanten_and_ukeire_for_players(
            &opp.hand.counts,
            opp.num_melds,
            view.num_players,
        );
        let waits_mask = if su.shanten == 0 { su.ukeire_mask } else { 0 };
        let is_furiten = opp.furiten.is_any_furiten(waits_mask);

        for t in 0..34usize {
            if (su.ukeire_mask & (1u64 << t)) != 0 {
                set_ora(spatial, base_ch + 5, t, 1.0);
                if su.shanten == 0 {
                    set_ora(spatial, base_ch + 6, t, 1.0);
                    if !is_furiten && (view.hero_held_mask & (1u64 << t)) != 0 {
                        set_ora(spatial, base_ch + 7, t, 1.0);
                    }
                }
            }
        }

        // Scalar shanten bucket (`0, 1, 2, 3, >=4`)
        let bucket = su.shanten.clamp(0, 4) as usize;
        global[base_g + bucket] = 1.0;
        if opp.furiten.is_discard_furiten(waits_mask) {
            global[base_g + 5] = 1.0;
        }
        if opp.furiten.temp_furiten {
            global[base_g + 6] = 1.0;
        }
        if opp.furiten.riichi_furiten {
            global[base_g + 7] = 1.0;
        }
    }

    let _ = ORACLE_SPATIAL_CHANNELS;
}
