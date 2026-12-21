//! Deterministic 136-tile (4P) and 108-tile (3P Sanma) shuffled wall (`yama` + 14-tile `wanpai` dead wall)
//! for self-play & duplicate evaluation.
//!
//! Strictly encapsulated so `HandsOnlyOracleObs` never holds a reference to [`Wall`].

use janri_shanten::{Tile34, Tile136};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

pub const DEAD_WALL_TILES: usize = 14;
pub const INITIAL_DEAL_TILES: usize = 52; // 13 * 4
pub const INITIAL_LIVE_TILES: usize = 136 - DEAD_WALL_TILES - INITIAL_DEAL_TILES; // 70

pub const SANMA_TOTAL_TILES: usize = 108; // 27 * 4 (no 2m..8m)
pub const SANMA_INITIAL_DEAL_TILES: usize = 39; // 13 * 3
pub const SANMA_INITIAL_LIVE_TILES: usize =
    SANMA_TOTAL_TILES - DEAD_WALL_TILES - SANMA_INITIAL_DEAL_TILES; // 55

/// Complete physical wall for one kyoku (`136` cards in 4-player Riichi; `108` cards in 3-player Sanma).
///
/// **3-Player Sanma (`num_players == 3`) Bijective 108-Card Dead-Wall Contract**:
/// - `tiles[0..39]`: initial `3 × 13 = 39` dealt tiles for seats `0, 1, 2`.
/// - `live_cursor` starts at `39`; `live_end` starts at `94` (`108 - 14`), giving **`55` initial live draws**
///   (`54` after the dealer's initial 14th tile).
/// - `tiles[94..104]`: `5` omote/kan dora indicators (`94 + 2*k`) + `5` ura-dora indicators (`95 + 2*k`).
/// - Up to **`8` Rinshan replacement slots** (`4` Kita + `4` Kan):
///   - Draws `0..4` come from `tiles[104..108]`, each shifting `live_end -= 1` (`94 -> 90`), absorbing
///     `tiles[93], tiles[92], tiles[91], tiles[90]` into the dead wall before `draw_live()` can ever reach them;
///   - Draws `4..8` come from those absorbed dead-wall slots `tiles[93 - (k - 4)]` (`93, 92, 91, 90`), each
///     shifting `live_end -= 1` (`90 -> 86`).
/// - At exhaustive draw (`live_cursor == live_end`), **exactly `14` un-drawn dead-wall tiles remain** for every
///   possible `rinshan_drawn in 0..=8`, with zero card overlap across dealt, live, rinshan, and indicators!
#[derive(Clone, Debug)]
pub struct Wall {
    tiles: [Tile136; 136],
    num_players: u8,
    /// Index of next live draw (`52..live_end` in 4P; `39..live_end` in 3P).
    live_cursor: usize,
    /// End boundary of live wall (`122 - rinshan_drawn` in 4P; `94 - rinshan_drawn` in 3P, preserving 14 dead-wall tiles!).
    live_end: usize,
    /// Number of rinshan tiles drawn so far (`0..=4` in 4P; `0..=8` in 3P).
    rinshan_drawn: usize,
    /// Number of flipped dora indicators (`1..=5`).
    dora_revealed: usize,
}

impl Wall {
    /// Generate a shuffled 136-tile 4-player wall from a deterministic 64-bit seed and kyoku salt.
    pub fn from_seed(seed: u64, kyoku_salt: u64) -> Self {
        Self::from_seed_for_players(seed, kyoku_salt, 4)
    }

    /// Generate a shuffled wall for `num_players` (`4` -> 136 tiles; `3` -> 108 Sanma tiles excluding `2m..8m`).
    pub fn from_seed_for_players(seed: u64, kyoku_salt: u64, num_players: u8) -> Self {
        let mut rng =
            ChaCha8Rng::seed_from_u64(seed ^ kyoku_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self::from_rng_for_players(&mut rng, num_players)
    }

    pub fn from_rng<R: Rng + ?Sized>(rng: &mut R) -> Self {
        Self::from_rng_for_players(rng, 4)
    }

    pub fn from_rng_for_players<R: Rng + ?Sized>(rng: &mut R, num_players: u8) -> Self {
        if num_players == 3 {
            let mut tiles = [Tile136(0); 136];
            let mut n = 0usize;
            for id in 0..136u8 {
                let c = Tile136(id);
                if c.tile34().is_sanma_tile() {
                    tiles[n] = c;
                    n += 1;
                }
            }
            debug_assert_eq!(n, SANMA_TOTAL_TILES);
            tiles[..SANMA_TOTAL_TILES].shuffle(rng);
            Self {
                tiles,
                num_players: 3,
                live_cursor: SANMA_INITIAL_DEAL_TILES,
                live_end: SANMA_TOTAL_TILES - DEAD_WALL_TILES, // 94
                rinshan_drawn: 0,
                dora_revealed: 1,
            }
        } else {
            let mut tiles = [Tile136(0); 136];
            for (i, slot) in tiles.iter_mut().enumerate() {
                *slot = Tile136(i as u8);
            }
            tiles.shuffle(rng);
            Self {
                tiles,
                num_players: 4,
                live_cursor: INITIAL_DEAL_TILES,
                live_end: 136 - DEAD_WALL_TILES, // 122
                rinshan_drawn: 0,
                dora_revealed: 1,
            }
        }
    }

    /// Construct directly from an explicit 136-tile array (4-player).
    pub fn from_tiles(tiles: [Tile136; 136]) -> Self {
        Self::from_tiles_for_players(tiles, 4)
    }

    /// Construct directly from an explicit tile array (`0..136` used in 4P; `0..108` used in 3P Sanma).
    pub fn from_tiles_for_players(tiles: [Tile136; 136], num_players: u8) -> Self {
        if num_players == 3 {
            Self {
                tiles,
                num_players: 3,
                live_cursor: SANMA_INITIAL_DEAL_TILES,
                live_end: SANMA_TOTAL_TILES - DEAD_WALL_TILES,
                rinshan_drawn: 0,
                dora_revealed: 1,
            }
        } else {
            Self {
                tiles,
                num_players: 4,
                live_cursor: INITIAL_DEAL_TILES,
                live_end: 136 - DEAD_WALL_TILES,
                rinshan_drawn: 0,
                dora_revealed: 1,
            }
        }
    }

    /// Construct a mid-game 4-player `Wall` state for posterior search world simulation (`janri-search`).
    pub fn from_raw_state(
        tiles: [Tile136; 136],
        live_cursor: usize,
        live_end: usize,
        rinshan_drawn: usize,
        dora_revealed: usize,
    ) -> Self {
        Self::from_raw_state_for_players(
            tiles,
            4,
            live_cursor,
            live_end,
            rinshan_drawn,
            dora_revealed,
        )
    }

    /// Construct a mid-game `Wall` state for `num_players` (`4` or `3`) posterior search world simulation.
    pub fn from_raw_state_for_players(
        tiles: [Tile136; 136],
        num_players: u8,
        live_cursor: usize,
        live_end: usize,
        rinshan_drawn: usize,
        dora_revealed: usize,
    ) -> Self {
        Self {
            tiles,
            num_players: if num_players == 3 { 3 } else { 4 },
            live_cursor,
            live_end,
            rinshan_drawn,
            dora_revealed,
        }
    }

    #[inline]
    pub const fn num_players(&self) -> u8 {
        self.num_players
    }

    #[inline]
    pub const fn total_physical_tiles(&self) -> usize {
        if self.num_players == 3 {
            SANMA_TOTAL_TILES
        } else {
            136
        }
    }

    #[inline]
    const fn dora_base_index(&self) -> usize {
        if self.num_players == 3 {
            SANMA_TOTAL_TILES - DEAD_WALL_TILES // 94
        } else {
            136 - DEAD_WALL_TILES // 122
        }
    }

    #[inline]
    pub const fn rinshan_slot_index(num_players: u8, draw_idx: usize) -> usize {
        if num_players == 3 {
            if draw_idx < 4 {
                104 + draw_idx
            } else {
                93 - (draw_idx - 4)
            }
        } else {
            132 + draw_idx
        }
    }

    /// Initial 13-tile hands for the active seats (`0..4` in 4P; `0..3` in 3P, with slot `3` zeroed).
    pub fn initial_hands(&self) -> [[Tile136; 13]; 4] {
        let mut hands = [[Tile136(0); 13]; 4];
        let p_cnt = if self.num_players == 3 { 3 } else { 4 };
        for (seat, hand) in hands.iter_mut().take(p_cnt).enumerate() {
            hand.copy_from_slice(&self.tiles[seat * 13..seat * 13 + 13]);
        }
        hands
    }

    #[inline]
    pub const fn live_remaining(&self) -> u8 {
        self.live_end.saturating_sub(self.live_cursor) as u8
    }

    /// Draw next tile from the live wall.
    #[inline]
    pub fn draw_live(&mut self) -> Option<Tile136> {
        if self.live_cursor >= self.live_end {
            return None;
        }
        let t = self.tiles[self.live_cursor];
        self.live_cursor += 1;
        Some(t)
    }

    /// Draw replacement (`rinshan`) tile from dead wall (`0..4` in 4P; `0..8` in 3P for 4 Kita + 4 Kan)
    /// and shift `live_end -= 1` so exhaustive draw always leaves 14 dead-wall tiles.
    #[inline]
    pub fn draw_rinshan(&mut self) -> Option<Tile136> {
        let max_rinshan = if self.num_players == 3 { 8 } else { 4 };
        if self.rinshan_drawn >= max_rinshan || self.live_cursor >= self.live_end {
            return None;
        }
        let idx = Self::rinshan_slot_index(self.num_players, self.rinshan_drawn);
        let t = self.tiles[idx];
        self.rinshan_drawn += 1;
        self.live_end -= 1;
        Some(t)
    }

    /// Reveal one additional Kan-Dora indicator (`dora_base + 2*k`).
    #[inline]
    pub fn reveal_next_dora(&mut self) -> Option<Tile136> {
        if self.dora_revealed >= 5 {
            return None;
        }
        let ind = self.tiles[self.dora_base_index() + 2 * self.dora_revealed];
        self.dora_revealed += 1;
        Some(ind)
    }

    #[inline]
    pub fn initial_dora_indicator(&self) -> Tile136 {
        self.tiles[self.dora_base_index()]
    }

    #[inline]
    pub fn physical_tiles(&self) -> &[Tile136] {
        &self.tiles[..self.total_physical_tiles()]
    }

    #[inline]
    pub const fn raw_tiles(&self) -> &[Tile136; 136] {
        &self.tiles
    }

    /// Currently revealed omote/kan dora indicator `Tile136` cards (`1..=5`).
    pub fn dora_indicator_cards(&self) -> SmallVec<[Tile136; 5]> {
        let base = self.dora_base_index();
        (0..self.dora_revealed)
            .map(|k| self.tiles[base + 2 * k])
            .collect()
    }

    /// Corresponding ura-dora indicator `Tile136` cards (`1..=5`, matching `dora_revealed`).
    pub fn ura_dora_indicator_cards(&self) -> SmallVec<[Tile136; 5]> {
        let base = self.dora_base_index();
        (0..self.dora_revealed)
            .map(|k| self.tiles[base + 1 + 2 * k])
            .collect()
    }

    /// Currently revealed omote/kan dora indicators (`1..=5`).
    pub fn dora_indicators(&self) -> SmallVec<[Tile34; 5]> {
        let base = self.dora_base_index();
        (0..self.dora_revealed)
            .map(|k| self.tiles[base + 2 * k].tile34())
            .collect()
    }

    /// Corresponding ura-dora indicators (`1..=5`, matching `dora_revealed`).
    pub fn ura_dora_indicators(&self) -> SmallVec<[Tile34; 5]> {
        let base = self.dora_base_index();
        (0..self.dora_revealed)
            .map(|k| self.tiles[base + 1 + 2 * k].tile34())
            .collect()
    }
}
