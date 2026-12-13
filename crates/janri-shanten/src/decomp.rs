//! Complete structural hand decomposition for Takane-dori (高点法) scoring.

use crate::tile::Tile34;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Type of declared meld (`Chi`, `Pon`, `Daiminkan`, `Kakan`, `Ankan`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MeldKind {
    Chi,
    Pon,
    Daiminkan,
    Kakan,
    Ankan,
}

impl MeldKind {
    #[inline]
    pub const fn is_open(self) -> bool {
        !matches!(self, Self::Ankan)
    }

    #[inline]
    pub const fn is_kan(self) -> bool {
        matches!(self, Self::Daiminkan | Self::Kakan | Self::Ankan)
    }
}

/// Compact meld descriptor passed to the scorer and feature encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MeldInfo {
    pub kind: MeldKind,
    /// Base tile: lowest tile `t` of `[t, t+1, t+2]` for `Chi`, or the repeated tile `t` for `Pon`/`Kan`.
    pub base_tile: Tile34,
    /// Number of red fives (`0` or `1`) contained inside this meld.
    pub aka_count: u8,
    /// Optional seat that fed the meld (used for Pao / Kuikae / feeder geometry tracking).
    pub from_who: Option<u8>,
    /// Exact tile claimed from `from_who` (`Some(base_tile + 0/1/2)` for `ChiLow/Mid/High`, `Some(base_tile)` for open `Pon/Kan`, `None` for `Ankan`).
    #[serde(default)]
    pub called_tile: Option<Tile34>,
    /// Whether the tile claimed from `from_who` was physically a red five.
    #[serde(default)]
    pub called_is_aka: bool,
}

impl MeldInfo {
    /// Returns the 3 or 4 `Tile34` values belonging to this meld.
    pub fn tiles(&self) -> SmallVec<[Tile34; 4]> {
        let mut out = SmallVec::new();
        match self.kind {
            MeldKind::Chi => {
                out.push(self.base_tile);
                out.push(Tile34(self.base_tile.0 + 1));
                out.push(Tile34(self.base_tile.0 + 2));
            }
            MeldKind::Pon => {
                for _ in 0..3 {
                    out.push(self.base_tile);
                }
            }
            MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                for _ in 0..4 {
                    out.push(self.base_tile);
                }
            }
        }
        out
    }
}

/// Closed mentsu extracted during hand decomposition.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ClosedMentsu {
    Shuntsu(Tile34),
    Koutsu(Tile34),
}

/// Unified mentsu in a complete 4-mentsu decomposition, tracking open/closed & kan status.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedMentsu {
    /// Sequence `[t, t+1, t+2]`, `is_open == true` if from `Chi`.
    Shuntsu { base: Tile34, is_open: bool },
    /// Triplet `[t, t, t]`, `is_open == true` if from `Pon` OR completed by Ron on Shanpon!
    Koutsu { tile: Tile34, is_open: bool },
    /// Quad `[t, t, t, t]`, `is_open == false` iff `Ankan`.
    Kantsu { tile: Tile34, is_open: bool },
}

impl ResolvedMentsu {
    #[inline]
    pub const fn is_shuntsu(self) -> bool {
        matches!(self, Self::Shuntsu { .. })
    }

    #[inline]
    pub const fn is_ankou_or_ankan(self) -> bool {
        matches!(
            self,
            Self::Koutsu { is_open: false, .. } | Self::Kantsu { is_open: false, .. }
        )
    }

    #[inline]
    pub const fn koutsu_or_kantsu_tile(self) -> Option<Tile34> {
        match self {
            Self::Koutsu { tile, .. } | Self::Kantsu { tile, .. } => Some(tile),
            Self::Shuntsu { .. } => None,
        }
    }

    #[inline]
    pub fn has_yaochuu(self) -> bool {
        match self {
            Self::Shuntsu { base, .. } => {
                let r = base.0 % 9;
                r == 0 || r == 6
            }
            Self::Koutsu { tile, .. } | Self::Kantsu { tile, .. } => tile.is_terminal_or_honor(),
        }
    }
}

/// Winning wait geometry for fu and Pinfu / Suuankou-Tanki evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitKind {
    Ryanmen, // 両面 (0 fu)
    Shanpon, // 双碰 (0 fu)
    Kanchan, // 嵌張 (2 fu)
    Penchan, // 辺張 (2 fu)
    Tanki,   // 単騎 (2 fu)
}

impl WaitKind {
    #[inline]
    pub const fn fu(self) -> u8 {
        match self {
            Self::Ryanmen | Self::Shanpon => 0,
            Self::Kanchan | Self::Penchan | Self::Tanki => 2,
        }
    }
}

/// Complete resolved winning interpretation of a hand.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WinningInterpretation {
    Regular {
        jantou: Tile34,
        mentsu: [ResolvedMentsu; 4],
        wait: WaitKind,
    },
    Chiitoitsu {
        pairs: [Tile34; 7],
    },
    Kokushi {
        pair_tile: Tile34,
        /// `true` iff before gaining `win_tile`, all 13 yaochuuhai were singletons (`win_tile == pair_tile`).
        is_thirteen_wait: bool,
    },
}

/// Enumerate all valid winning interpretations of `closed_counts` (which ALREADY includes `win_tile`)
/// combined with declared `melds`.
pub fn enumerate_winning_interpretations(
    closed_counts: &[u8; 34],
    melds: &[MeldInfo],
    win_tile: Tile34,
    is_tsumo: bool,
) -> SmallVec<[WinningInterpretation; 8]> {
    let mut results = SmallVec::new();
    if melds.len() > 4 {
        return results;
    }
    let needed_closed = 4 - melds.len();
    let expected_closed_tiles = (needed_closed * 3 + 2) as u8;
    let total_closed: u8 = closed_counts.iter().sum();
    if total_closed != expected_closed_tiles || closed_counts[win_tile.index()] == 0 {
        return results;
    }

    // 1. Kokushi Musou (strictly 0 melds, not even Ankan)
    if melds.is_empty() {
        let mut pair_tile = None;
        let mut all_yaochuu = true;
        for &idx in &Tile34::YAOCHUU_INDICES {
            match closed_counts[idx as usize] {
                1 => {}
                2 => {
                    if pair_tile.is_some() {
                        all_yaochuu = false;
                        break;
                    }
                    pair_tile = Some(Tile34(idx));
                }
                _ => {
                    all_yaochuu = false;
                    break;
                }
            }
        }
        if all_yaochuu && let Some(pt) = pair_tile {
            results.push(WinningInterpretation::Kokushi {
                pair_tile: pt,
                is_thirteen_wait: pt == win_tile,
            });
        }

        // 2. Chiitoitsu (7 distinct pairs, strictly 0 melds)
        let mut pairs = [Tile34(0); 7];
        let mut p_idx = 0usize;
        let mut valid_chiitoi = true;
        for (t, &c) in closed_counts.iter().enumerate() {
            if c == 2 {
                if p_idx < 7 {
                    pairs[p_idx] = Tile34(t as u8);
                }
                p_idx += 1;
            } else if c != 0 {
                valid_chiitoi = false;
                break;
            }
        }
        if valid_chiitoi && p_idx == 7 {
            results.push(WinningInterpretation::Chiitoitsu { pairs });
        }
    }

    // 3. Regular (4 mentsu + 1 jantou)
    let mut work = *closed_counts;
    let mut raw_decomps: SmallVec<[(Tile34, SmallVec<[ClosedMentsu; 4]>); 4]> = SmallVec::new();
    for j in 0..34 {
        if work[j] >= 2 {
            work[j] -= 2;
            let mut current: SmallVec<[ClosedMentsu; 4]> = SmallVec::new();
            extract_closed_mentsu(&mut work, 0, needed_closed, &mut current, &mut |found| {
                raw_decomps.push((Tile34(j as u8), found.clone()));
            });
            work[j] += 2;
        }
    }

    // Convert declared melds once
    let mut fixed_melds: SmallVec<[ResolvedMentsu; 4]> = SmallVec::new();
    for m in melds {
        let rm = match m.kind {
            MeldKind::Chi => ResolvedMentsu::Shuntsu {
                base: m.base_tile,
                is_open: true,
            },
            MeldKind::Pon => ResolvedMentsu::Koutsu {
                tile: m.base_tile,
                is_open: true,
            },
            MeldKind::Daiminkan | MeldKind::Kakan => ResolvedMentsu::Kantsu {
                tile: m.base_tile,
                is_open: true,
            },
            MeldKind::Ankan => ResolvedMentsu::Kantsu {
                tile: m.base_tile,
                is_open: false,
            },
        };
        fixed_melds.push(rm);
    }

    // Expand wait-absorption branches for each structural decomposition
    for (jantou, closed_list) in raw_decomps {
        // Branch A: win_tile completed the jantou (Tanki wait)
        if jantou == win_tile {
            let mut all_m = [ResolvedMentsu::Koutsu {
                tile: Tile34(0),
                is_open: false,
            }; 4];
            let mut k = 0;
            for &cm in &closed_list {
                all_m[k] = match cm {
                    ClosedMentsu::Shuntsu(b) => ResolvedMentsu::Shuntsu {
                        base: b,
                        is_open: false,
                    },
                    ClosedMentsu::Koutsu(t) => ResolvedMentsu::Koutsu {
                        tile: t,
                        is_open: false,
                    },
                };
                k += 1;
            }
            for &fm in &fixed_melds {
                all_m[k] = fm;
                k += 1;
            }
            results.push(WinningInterpretation::Regular {
                jantou,
                mentsu: all_m,
                wait: WaitKind::Tanki,
            });
        }

        // Branch B: win_tile completed one of the closed_list mentsu
        for (idx, &target_cm) in closed_list.iter().enumerate() {
            if idx > 0 && closed_list[idx - 1] == target_cm {
                continue;
            }
            let maybe_wait = match target_cm {
                ClosedMentsu::Koutsu(t) if t == win_tile => Some((WaitKind::Shanpon, !is_tsumo)),
                ClosedMentsu::Shuntsu(s) if win_tile.0 >= s.0 && win_tile.0 <= s.0 + 2 => {
                    let wait = if win_tile.0 == s.0 + 1 {
                        WaitKind::Kanchan
                    } else if (win_tile.0 == s.0 && s.0 % 9 == 6)
                        || (win_tile.0 == s.0 + 2 && s.0 % 9 == 0)
                    {
                        WaitKind::Penchan
                    } else {
                        WaitKind::Ryanmen
                    };
                    Some((wait, false))
                }
                _ => None,
            };

            if let Some((wait, open_this_mentsu)) = maybe_wait {
                let mut all_m = [ResolvedMentsu::Koutsu {
                    tile: Tile34(0),
                    is_open: false,
                }; 4];
                let mut k = 0;
                for (i, &cm) in closed_list.iter().enumerate() {
                    let is_open = i == idx && open_this_mentsu;
                    all_m[k] = match cm {
                        ClosedMentsu::Shuntsu(b) => ResolvedMentsu::Shuntsu { base: b, is_open },
                        ClosedMentsu::Koutsu(t) => ResolvedMentsu::Koutsu { tile: t, is_open },
                    };
                    k += 1;
                }
                for &fm in &fixed_melds {
                    all_m[k] = fm;
                    k += 1;
                }
                results.push(WinningInterpretation::Regular {
                    jantou,
                    mentsu: all_m,
                    wait,
                });
            }
        }
    }

    results
}

fn extract_closed_mentsu<F>(
    counts: &mut [u8; 34],
    start_tile: usize,
    rem_mentsu: usize,
    current: &mut SmallVec<[ClosedMentsu; 4]>,
    on_found: &mut F,
) where
    F: FnMut(&SmallVec<[ClosedMentsu; 4]>),
{
    if rem_mentsu == 0 {
        on_found(current);
        return;
    }

    // Find the first tile with non-zero count
    let mut first = start_tile;
    while first < 34 && counts[first] == 0 {
        first += 1;
    }
    if first >= 34 {
        return;
    }

    // Option 1: Koutsu of `first`
    if counts[first] >= 3 {
        counts[first] -= 3;
        current.push(ClosedMentsu::Koutsu(Tile34(first as u8)));
        extract_closed_mentsu(counts, first, rem_mentsu - 1, current, on_found);
        current.pop();
        counts[first] += 3;
    }

    // Option 2: Shuntsu `[first, first+1, first+2]` within the same suit
    if first < 27 && (first % 9) <= 6 && counts[first + 1] >= 1 && counts[first + 2] >= 1 {
        counts[first] -= 1;
        counts[first + 1] -= 1;
        counts[first + 2] -= 1;
        current.push(ClosedMentsu::Shuntsu(Tile34(first as u8)));
        extract_closed_mentsu(counts, first, rem_mentsu - 1, current, on_found);
        current.pop();
        counts[first] += 1;
        counts[first + 1] += 1;
        counts[first + 2] += 1;
    }
}
