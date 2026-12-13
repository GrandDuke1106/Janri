//! Three-tier Furiten (`捨牌振聴`, `同巡内振聴`, `リーチ後振聴`) tracker.

use janri_shanten::Tile34;
use serde::{Deserialize, Serialize};

/// Per-player furiten state across a single kyoku.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FuritenState {
    /// 34-bit mask of EVERY `Tile34` discarded by this player (including called discards).
    pub discarded_mask: u64,
    /// Temporary same-turn furiten (`同巡内振聴`), cleared upon player's next non-riichi turn/discard.
    pub temp_furiten: bool,
    /// Permanent riichi furiten (`リーチ後振聴`), set permanently if a winning tile passes while in Riichi.
    pub riichi_furiten: bool,
}

impl FuritenState {
    #[inline]
    pub const fn new() -> Self {
        Self {
            discarded_mask: 0,
            temp_furiten: false,
            riichi_furiten: false,
        }
    }

    #[inline]
    pub const fn record_own_discard(&mut self, tile: Tile34) {
        self.discarded_mask |= 1u64 << tile.0;
        // Own discard always clears same-turn `temp_furiten` (including on a Riichi declaration discard!);
        // permanent `riichi_furiten` remains untouched if already set during Riichi.
        self.temp_furiten = false;
    }

    /// Called when an opponent discards (or kakans/ankans) `tile` and this player passes Ron,
    /// or when this player in Riichi passes Tsumo on `tile`.
    #[inline]
    pub const fn record_passed_tile(&mut self, tile: Tile34, waits_mask: u64, in_riichi: bool) {
        if (waits_mask & (1u64 << tile.0)) != 0 {
            self.temp_furiten = true;
            if in_riichi {
                self.riichi_furiten = true;
            }
        }
    }

    #[inline]
    pub const fn is_discard_furiten(&self, waits_mask: u64) -> bool {
        waits_mask != 0 && (self.discarded_mask & waits_mask) != 0
    }

    /// True iff Ron is prohibited by ANY of the three furiten conditions.
    #[inline]
    pub const fn is_any_furiten(&self, waits_mask: u64) -> bool {
        self.temp_furiten || self.riichi_furiten || self.is_discard_furiten(waits_mask)
    }
}
