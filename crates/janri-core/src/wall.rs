//! Deterministic 136-tile shuffled wall (`yama` + 14-tile `wanpai` dead wall) for self-play & duplicate evaluation.
//!
//! Strictly encapsulated so `HandsOnlyOracleObs` never holds a reference to [`Wall`].

use janri_shanten::{Tile34, Tile136};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

pub const DEAD_WALL_TILES: usize = 14;
pub const INITIAL_DEAL_TILES: usize = 52; // 13 * 4
pub const INITIAL_LIVE_TILES: usize = 136 - DEAD_WALL_TILES - INITIAL_DEAL_TILES; // 70

/// Complete 136-tile physical wall for one kyoku.
#[derive(Clone, Debug)]
pub struct Wall {
    tiles: [Tile136; 136],
    /// Index of next live draw (`52..live_end`).
    live_cursor: usize,
    /// End boundary of live wall (`122 - kans_drawn`, preserving 14 dead-wall tiles!).
    live_end: usize,
    /// Number of rinshan tiles drawn so far (`0..=4`).
    rinshan_drawn: usize,
    /// Number of flipped dora indicators (`1..=5`).
    dora_revealed: usize,
}

impl Wall {
    /// Generate a shuffled 136-tile wall from a deterministic 64-bit seed and kyoku salt.
    pub fn from_seed(seed: u64, kyoku_salt: u64) -> Self {
        let mut rng =
            ChaCha8Rng::seed_from_u64(seed ^ kyoku_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        Self::from_rng(&mut rng)
    }

    pub fn from_rng<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let mut tiles = [Tile136(0); 136];
        for (i, slot) in tiles.iter_mut().enumerate() {
            *slot = Tile136(i as u8);
        }
        tiles.shuffle(rng);
        Self {
            tiles,
            live_cursor: INITIAL_DEAL_TILES,
            live_end: 136 - DEAD_WALL_TILES, // 122
            rinshan_drawn: 0,
            dora_revealed: 1,
        }
    }

    /// Construct directly from an explicit 136-tile array (used in duplicate wall tests).
    pub fn from_tiles(tiles: [Tile136; 136]) -> Self {
        Self {
            tiles,
            live_cursor: INITIAL_DEAL_TILES,
            live_end: 136 - DEAD_WALL_TILES,
            rinshan_drawn: 0,
            dora_revealed: 1,
        }
    }

    /// Construct a mid-game `Wall` state for posterior search world simulation (`janri-search`).
    pub fn from_raw_state(
        tiles: [Tile136; 136],
        live_cursor: usize,
        live_end: usize,
        rinshan_drawn: usize,
        dora_revealed: usize,
    ) -> Self {
        Self {
            tiles,
            live_cursor,
            live_end,
            rinshan_drawn,
            dora_revealed,
        }
    }

    /// Initial 13-tile hands for the 4 seats (`0..4`).
    pub fn initial_hands(&self) -> [[Tile136; 13]; 4] {
        let mut hands = [[Tile136(0); 13]; 4];
        for (seat, hand) in hands.iter_mut().enumerate() {
            hand.copy_from_slice(&self.tiles[seat * 13..seat * 13 + 13]);
        }
        hands
    }

    #[inline]
    pub const fn live_remaining(&self) -> u8 {
        (self.live_end - self.live_cursor) as u8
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

    /// Draw replacement (`rinshan`) tile from dead wall (`132..136`) and shift `live_end -= 1`
    /// so dead wall maintains 14 tiles.
    #[inline]
    pub fn draw_rinshan(&mut self) -> Option<Tile136> {
        if self.rinshan_drawn >= 4 || self.live_cursor >= self.live_end {
            return None;
        }
        let t = self.tiles[132 + self.rinshan_drawn];
        self.rinshan_drawn += 1;
        self.live_end -= 1;
        Some(t)
    }

    /// Reveal one additional Kan-Dora indicator (`122 + 2*k`).
    #[inline]
    pub fn reveal_next_dora(&mut self) -> Option<Tile136> {
        if self.dora_revealed >= 5 {
            return None;
        }
        let ind = self.tiles[122 + 2 * self.dora_revealed];
        self.dora_revealed += 1;
        Some(ind)
    }

    #[inline]
    pub fn initial_dora_indicator(&self) -> Tile136 {
        self.tiles[122]
    }

    /// Currently revealed omote/kan dora indicators (`1..=5`).
    pub fn dora_indicators(&self) -> SmallVec<[Tile34; 5]> {
        (0..self.dora_revealed)
            .map(|k| self.tiles[122 + 2 * k].tile34())
            .collect()
    }

    /// Corresponding ura-dora indicators (`1..=5`, matching `dora_revealed`).
    pub fn ura_dora_indicators(&self) -> SmallVec<[Tile34; 5]> {
        (0..self.dora_revealed)
            .map(|k| self.tiles[123 + 2 * k].tile34())
            .collect()
    }
}
