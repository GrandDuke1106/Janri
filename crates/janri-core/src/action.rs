//! Canonical 46-dimensional action space (`0..=45`), two-step micro-states (`DecisionPhase`),
//! and bitset `LegalActionMask`.

use janri_shanten::Tile34;
use serde::{Deserialize, Serialize};

pub const NUM_ACTIONS: usize = 46;

/// Canonical 46-action index (`0..=45`):
/// - `0..=33`: Normal tile `Tile34(0..=33)` (discard in normal/reach/meld-discard phase; select quad tile in `KanSelect` phase!)
/// - `34..=36`: Discard red five (`34: 5mr`, `35: 5pr`, `36: 5sr`)
/// - `37`: `Reach` (立直宣言)
/// - `38`: `ChiLow` (`t` is lowest tile of `[t, t+1, t+2]`, consuming `(t+1, t+2)` from hand)
/// - `39`: `ChiMid` (`t` is middle tile of `[t-1, t, t+1]`, consuming `(t-1, t+1)` from hand)
/// - `40`: `ChiHigh` (`t` is highest tile of `[t-2, t-1, t]`, consuming `(t-2, t-1)` from hand)
/// - `41`: `Pon`
/// - `42`: `Kan` (`Daiminkan` in claim phase; `Ankan` / `Kakan` trigger in self-turn phase)
/// - `43`: `Hora` (`Tsumo` or `Ron`)
/// - `44`: `Ryukyoku` (`Kyushu Kyuhai` / Nine Terminals abortive draw)
/// - `45`: `Pass` (`None` / skip claim)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Action(pub u8);

impl Action {
    pub const DISCARD_AKA_5M: Self = Self(34);
    pub const DISCARD_AKA_5P: Self = Self(35);
    pub const DISCARD_AKA_5S: Self = Self(36);
    pub const REACH: Self = Self(37);
    pub const CHI_LOW: Self = Self(38);
    pub const CHI_MID: Self = Self(39);
    pub const CHI_HIGH: Self = Self(40);
    pub const PON: Self = Self(41);
    pub const KAN: Self = Self(42);
    pub const HORA: Self = Self(43);
    pub const RYUKYOKU: Self = Self(44);
    pub const PASS: Self = Self(45);

    #[inline]
    pub const fn new(id: u8) -> Option<Self> {
        if (id as usize) < NUM_ACTIONS {
            Some(Self(id))
        } else {
            None
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Construct a discard action (`0..=36`) from `(Tile34, is_aka)`.
    #[inline]
    pub const fn from_discard(tile: Tile34, is_aka: bool) -> Self {
        if is_aka {
            match tile.0 {
                4 => return Self::DISCARD_AKA_5M,
                13 => return Self::DISCARD_AKA_5P,
                22 => return Self::DISCARD_AKA_5S,
                _ => {}
            }
        }
        Self(tile.0)
    }

    /// Construct a `KanSelect` tile choice (`0..=33`).
    #[inline]
    pub const fn from_kan_tile(tile: Tile34) -> Self {
        Self(tile.0)
    }

    /// Decode a discard action (`0..=36`) into `(Tile34, is_aka)`.
    #[inline]
    pub const fn as_discard(self) -> Option<(Tile34, bool)> {
        if self.0 < 34 {
            Some((Tile34(self.0), false))
        } else {
            match self.0 {
                34 => Some((Tile34(4), true)),
                35 => Some((Tile34(13), true)),
                36 => Some((Tile34(22), true)),
                _ => None,
            }
        }
    }

    /// Decode a `KanSelect` choice (`0..=33`) into `Tile34`.
    #[inline]
    pub const fn as_kan_tile(self) -> Option<Tile34> {
        if self.0 < 34 {
            Some(Tile34(self.0))
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_discard(self) -> bool {
        self.0 <= 36
    }
}

/// Active decision phase of `KyokuState`, explicitly distinguishing intra-turn two-step micro-states.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DecisionPhase {
    /// Normal self turn immediately after `tsumo` (14th tile in hand).
    SelfTurn { actor: u8 },
    /// Micro-followup (`is_micro_followup = true`) after `Chi` or `Pon`: actor must discard (subject to Kuikae).
    MeldDiscard { actor: u8 },
    /// Micro-followup (`is_micro_followup = true`) after `37: Reach`: actor must discard a tenpai-preserving tile.
    ReachDiscard { actor: u8 },
    /// Micro-followup (`is_micro_followup = true`) after `42: Kan` when `>= 2` Ankan/Kakan candidates exist.
    /// `PolicyHead` routes `0..=33` through dedicated `kan_select_head` when this phase is active!
    KanSelect { actor: u8 },
    /// Simultaneous reaction window after `discarder` discarded `(tile, is_aka)` or declared `Kakan`/`Ankan`/`Kita`.
    Claim {
        discarder: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        is_ankan: bool,
        #[serde(default)]
        is_kita: bool,
    },
    /// Kyoku has terminated (`Hora` or `Ryukyoku`).
    Finished,
}

impl DecisionPhase {
    /// True iff this decision is the second half of an intra-turn compound action (`γ = 1.0, λ = 1.0`,
    /// zero backward-propagated R-NaD KL penalty).
    #[inline]
    pub const fn is_micro_followup(self) -> bool {
        matches!(
            self,
            Self::MeldDiscard { .. } | Self::ReachDiscard { .. } | Self::KanSelect { .. }
        )
    }

    #[inline]
    pub const fn is_kan_select(self) -> bool {
        matches!(self, Self::KanSelect { .. })
    }

    #[inline]
    pub const fn is_reach_discard(self) -> bool {
        matches!(self, Self::ReachDiscard { .. })
    }
}

/// Compact 46-bit mask over `0..46` legal actions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegalActionMask(pub u64);

impl LegalActionMask {
    pub const EMPTY: Self = Self(0);

    #[inline]
    pub const fn set(&mut self, action: Action) {
        self.0 |= 1u64 << action.0;
    }

    #[inline]
    pub const fn contains(self, action: Action) -> bool {
        (self.0 & (1u64 << action.0)) != 0
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.0.count_ones()
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// True iff exactly one action is legal (forced move: skipped from policy gradient & R-NaD KL penalty).
    #[inline]
    pub const fn is_forced(self) -> bool {
        self.0.count_ones() == 1
    }

    #[inline]
    pub const fn first_action(self) -> Option<Action> {
        if self.0 == 0 {
            None
        } else {
            Some(Action(self.0.trailing_zeros() as u8))
        }
    }

    pub fn iter(self) -> impl Iterator<Item = Action> {
        let mut bits = self.0;
        core::iter::from_fn(move || {
            if bits == 0 {
                None
            } else {
                let tz = bits.trailing_zeros() as u8;
                bits &= bits - 1;
                Some(Action(tz))
            }
        })
    }
}
