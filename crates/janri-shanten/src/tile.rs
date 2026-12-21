//! Tile encodings (`Tile34`, `Tile136`), red-five (`aka`) handling, and compact hand counts.

use core::fmt;
use serde::{Deserialize, Serialize};

/// Canonical 34-tile index (`0..34`):
/// - `0..9`: Manzu (`1m..9m`)
/// - `9..18`: Pinzu (`1p..9p`)
/// - `18..27`: Souzu (`1s..9s`)
/// - `27..34`: Honors (`E, S, W, N, P, F, C`)
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct Tile34(pub u8);

/// Canonical 136-tile physical card ID (`0..136`), 4 copies per [`Tile34`].
/// Copy index `0` of `5m` (`16`), `5p` (`52`), and `5s` (`88`) denote red fives (`5mr`, `5pr`, `5sr`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Serialize, Deserialize)]
pub struct Tile136(pub u8);

/// Parsed `mjai` tile token: either a concrete tile (with red-five flag) or `"?"` unknown hidden tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MjaiTile {
    Known { tile: Tile34, is_aka: bool },
    Unknown,
}

impl Tile34 {
    pub const COUNT: usize = 34;

    pub const E: Self = Self(27);
    pub const S: Self = Self(28);
    pub const W: Self = Self(29);
    pub const N: Self = Self(30);
    pub const P: Self = Self(31); // Haku (白)
    pub const F: Self = Self(32); // Hatsu (發)
    pub const C: Self = Self(33); // Chun (中)

    pub const YAOCHUU_INDICES: [u8; 13] = [0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33];

    #[inline]
    pub const fn new(idx: u8) -> Option<Self> {
        if idx < 34 { Some(Self(idx)) } else { None }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Suit index `0` (Man), `1` (Pin), `2` (Sou), or `None` for honors.
    #[inline]
    pub const fn suit(self) -> Option<u8> {
        if self.0 < 27 { Some(self.0 / 9) } else { None }
    }

    /// 0-based rank within suit (`0..9` for `1..=9`), or `None` for honors.
    #[inline]
    pub const fn rank0(self) -> Option<u8> {
        if self.0 < 27 { Some(self.0 % 9) } else { None }
    }

    #[inline]
    pub const fn is_suited(self) -> bool {
        self.0 < 27
    }

    #[inline]
    pub const fn is_honor(self) -> bool {
        self.0 >= 27
    }

    #[inline]
    pub const fn is_wind(self) -> bool {
        self.0 >= 27 && self.0 <= 30
    }

    #[inline]
    pub const fn is_dragon(self) -> bool {
        self.0 >= 31 && self.0 <= 33
    }

    #[inline]
    pub const fn is_terminal(self) -> bool {
        matches!(self.0, 0 | 8 | 9 | 17 | 18 | 26)
    }

    #[inline]
    pub const fn is_terminal_or_honor(self) -> bool {
        self.is_honor() || self.is_terminal()
    }

    #[inline]
    pub const fn is_simple(self) -> bool {
        !self.is_terminal_or_honor()
    }

    #[inline]
    pub const fn is_five(self) -> bool {
        matches!(self.0, 4 | 13 | 22)
    }

    /// `0` for `5m`, `1` for `5p`, `2` for `5s`, else `None`.
    #[inline]
    pub const fn aka_slot(self) -> Option<usize> {
        match self.0 {
            4 => Some(0),
            13 => Some(1),
            22 => Some(2),
            _ => None,
        }
    }

    /// Green tiles for `Ryuuiisou` (緑一色): `2s, 3s, 4s, 6s, 8s, F`.
    #[inline]
    pub const fn is_green(self) -> bool {
        matches!(self.0, 19 | 20 | 21 | 23 | 25 | 32)
    }

    /// True iff this tile exists in 108-tile 3-player Sanma (excludes `2m..8m`, i.e., `1..=7`).
    #[inline]
    pub const fn is_sanma_tile(self) -> bool {
        self.0 == 0 || self.0 >= 8
    }

    /// Maps a flipped dora indicator tile to the actual dora [`Tile34`] (4-player standard).
    #[inline]
    pub const fn dora_from_indicator(self) -> Self {
        self.dora_from_indicator_for_players(4)
    }

    /// Maps a flipped dora indicator tile to the actual dora [`Tile34`] for `num_players` (`4` or `3`).
    /// In 3-player Sanma (`num_players == 3`), `1m` (`Tile34(0)`) jumps directly to `9m` (`Tile34(8)`).
    #[inline]
    pub const fn dora_from_indicator_for_players(self, num_players: u8) -> Self {
        if num_players == 3 && self.0 == 0 {
            return Self(8);
        }
        if self.0 < 27 {
            let suit = self.0 / 9;
            let rank = self.0 % 9;
            Self(suit * 9 + (rank + 1) % 9)
        } else if self.0 <= 30 {
            Self(27 + (self.0 - 27 + 1) % 4)
        } else {
            Self(31 + (self.0 - 31 + 1) % 3)
        }
    }

    /// Format into standard `mjai` string (`"1m"`, `"5mr"`, `"E"`, `"P"`, etc.).
    pub const fn to_mjai_str(self, is_aka: bool) -> &'static str {
        if is_aka {
            match self.0 {
                4 => return "5mr",
                13 => return "5pr",
                22 => return "5sr",
                _ => {}
            }
        }
        const NAMES: [&str; 34] = [
            "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "2p", "3p", "4p", "5p",
            "6p", "7p", "8p", "9p", "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s", "E", "S",
            "W", "N", "P", "F", "C",
        ];
        NAMES[self.0 as usize]
    }

    /// Parse standard `mjai` tile representation.
    pub fn parse_mjai(s: &str) -> Option<MjaiTile> {
        if s == "?" {
            return Some(MjaiTile::Unknown);
        }
        let (tile, is_aka) = match s {
            "5mr" => (Self(4), true),
            "5pr" => (Self(13), true),
            "5sr" => (Self(22), true),
            "E" => (Self::E, false),
            "S" => (Self::S, false),
            "W" => (Self::W, false),
            "N" => (Self::N, false),
            "P" => (Self::P, false),
            "F" => (Self::F, false),
            "C" => (Self::C, false),
            _ if s.len() == 2 => {
                let bytes = s.as_bytes();
                let digit = bytes[0];
                let suit_ch = bytes[1];
                let (suit_offset, allow_zero_aka) = match suit_ch {
                    b'm' => (0u8, true),
                    b'p' => (9u8, true),
                    b's' => (18u8, true),
                    b'z' => (27u8, false),
                    _ => return None,
                };
                if digit == b'0' && allow_zero_aka {
                    (Self(suit_offset + 4), true)
                } else if (b'1'..=b'9').contains(&digit) {
                    let r = digit - b'1';
                    if suit_ch == b'z' && r >= 7 {
                        return None;
                    }
                    (Self(suit_offset + r), false)
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        Some(MjaiTile::Known { tile, is_aka })
    }
}

impl fmt::Debug for Tile34 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_mjai_str(false))
    }
}

impl fmt::Display for Tile34 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.to_mjai_str(false))
    }
}

impl Tile136 {
    pub const AKA_5M: Self = Self(16);
    pub const AKA_5P: Self = Self(52);
    pub const AKA_5S: Self = Self(88);

    #[inline]
    pub const fn new(id: u8) -> Option<Self> {
        if id < 136 { Some(Self(id)) } else { None }
    }

    #[inline]
    pub const fn tile34(self) -> Tile34 {
        Tile34(self.0 / 4)
    }

    #[inline]
    pub const fn is_aka(self) -> bool {
        matches!(self.0, 16 | 52 | 88)
    }

    #[inline]
    pub const fn to_mjai_str(self) -> &'static str {
        self.tile34().to_mjai_str(self.is_aka())
    }
}

impl fmt::Debug for Tile136 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}#{}", self.to_mjai_str(), self.0 % 4)
    }
}

/// Compact closed-hand representation storing counts per `Tile34` plus red-five flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandCounts {
    pub counts: [u8; 34],
    pub aka: [bool; 3],
}

impl Default for HandCounts {
    fn default() -> Self {
        Self {
            counts: [0; 34],
            aka: [false; 3],
        }
    }
}

impl HandCounts {
    #[inline]
    pub const fn new() -> Self {
        Self {
            counts: [0; 34],
            aka: [false; 3],
        }
    }

    #[inline]
    pub fn total_tiles(&self) -> u8 {
        self.counts.iter().sum()
    }

    #[inline]
    pub fn aka_count(&self) -> u8 {
        (self.aka[0] as u8) + (self.aka[1] as u8) + (self.aka[2] as u8)
    }

    #[inline]
    pub fn add(&mut self, tile: Tile34, is_aka: bool) -> bool {
        let idx = tile.index();
        if self.counts[idx] >= 4 {
            return false;
        }
        self.counts[idx] += 1;
        if is_aka && let Some(slot) = tile.aka_slot() {
            self.aka[slot] = true;
        }
        true
    }

    #[inline]
    pub fn remove(&mut self, tile: Tile34, is_aka: bool) -> bool {
        let idx = tile.index();
        if self.counts[idx] == 0 {
            return false;
        }
        if let Some(slot) = tile.aka_slot() {
            if is_aka {
                if !self.aka[slot] {
                    return false;
                }
                self.aka[slot] = false;
            } else if self.aka[slot] && self.counts[idx] == 1 {
                // Cannot remove a non-aka 5 when the only remaining 5 is aka.
                return false;
            }
        }
        self.counts[idx] -= 1;
        true
    }

    /// Parse compact Tenhou notation such as `"123m406p789s1122z"` (`0` = red five).
    pub fn from_tenhou_str(s: &str) -> Option<Self> {
        let mut hand = Self::new();
        let mut pending: Vec<u8> = Vec::with_capacity(14);
        for ch in s.bytes() {
            match ch {
                b'0'..=b'9' => pending.push(ch - b'0'),
                b'm' | b'p' | b's' | b'z' => {
                    let offset = match ch {
                        b'm' => 0u8,
                        b'p' => 9u8,
                        b's' => 18u8,
                        b'z' => 27u8,
                        _ => unreachable!(),
                    };
                    for &d in &pending {
                        if d == 0 {
                            if ch == b'z' {
                                return None;
                            }
                            if !hand.add(Tile34(offset + 4), true) {
                                return None;
                            }
                        } else {
                            if ch == b'z' && d > 7 {
                                return None;
                            }
                            if !hand.add(Tile34(offset + d - 1), false) {
                                return None;
                            }
                        }
                    }
                    pending.clear();
                }
                b' ' | b'_' => {}
                _ => return None,
            }
        }
        if !pending.is_empty() {
            return None;
        }
        Some(hand)
    }
}
