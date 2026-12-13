//! Meld construction, Kuikae (食替禁止) forbidden discard masks, and pre-call deadlock checks.

use crate::action::Action;
use janri_shanten::{HandCounts, MeldInfo, MeldKind, Tile34};

/// Compute the 34-bit mask of `Tile34` values forbidden by **Kuikae (食替禁止)**
/// immediately after calling `kind` (`Chi` or `Pon`) with `base_tile` on `called_tile`.
#[inline]
pub fn kuikae_forbidden_mask(kind: MeldKind, base_tile: Tile34, called_tile: Tile34) -> u64 {
    match kind {
        MeldKind::Pon => 1u64 << called_tile.0,
        MeldKind::Chi => {
            let mut mask = 1u64 << called_tile.0;
            let rank_base = base_tile.0 % 9;
            if called_tile == base_tile {
                // Sequence `[called, base+1, base+2]`: suji-opposite `base + 3` in same suit is also forbidden!
                if rank_base + 3 < 9 {
                    mask |= 1u64 << (base_tile.0 + 3);
                }
            } else if called_tile.0 == base_tile.0 + 2 {
                // Sequence `[base, base+1, called]`: suji-opposite `base - 1` in same suit is also forbidden!
                if rank_base >= 1 {
                    mask |= 1u64 << (base_tile.0 - 1);
                }
            }
            mask
        }
        _ => 0,
    }
}

/// Resolve the sequence `base_tile` and consumed partner tiles `(p1, p2)` for `ChiLow / ChiMid / ChiHigh`
/// on `called_tile`:
/// - `38 (ChiLow)`: `called_tile` is lowest in `[t, t+1, t+2]`, consuming `(t+1, t+2)`;
/// - `39 (ChiMid)`: `called_tile` is middle in `[t-1, t, t+1]`, consuming `(t-1, t+1)`;
/// - `40 (ChiHigh)`: `called_tile` is highest in `[t-2, t-1, t]`, consuming `(t-2, t-1)`.
#[inline]
pub fn chi_partners(chi_action: Action, called_tile: Tile34) -> Option<(Tile34, Tile34, Tile34)> {
    if !called_tile.is_suited() {
        return None;
    }
    let r = called_tile.0 % 9;
    let c = called_tile.0;
    match chi_action {
        Action::CHI_LOW if r <= 6 => Some((Tile34(c), Tile34(c + 1), Tile34(c + 2))),
        Action::CHI_MID if (1..=7).contains(&r) => {
            Some((Tile34(c - 1), Tile34(c - 1), Tile34(c + 1)))
        }
        Action::CHI_HIGH if r >= 2 => Some((Tile34(c - 2), Tile34(c - 2), Tile34(c - 1))),
        _ => None,
    }
}

/// Checks whether `hand` can legally perform `chi_action` (`CHI_LOW`, `CHI_MID`, `CHI_HIGH`) on `called_tile`,
/// INCLUDING verifying that at least one non-Kuikae discard remains in hand after consuming `(p1, p2)`!
#[inline]
pub fn can_chi(hand: &HandCounts, chi_action: Action, called_tile: Tile34) -> bool {
    let Some((base, p1, p2)) = chi_partners(chi_action, called_tile) else {
        return false;
    };
    if hand.counts[p1.index()] == 0 || hand.counts[p2.index()] == 0 {
        return false;
    }
    let forbidden = kuikae_forbidden_mask(MeldKind::Chi, base, called_tile);
    for (t, &cnt) in hand.counts.iter().enumerate() {
        let mut rem = cnt;
        if t == p1.index() {
            rem -= 1;
        }
        if t == p2.index() {
            rem -= 1;
        }
        if rem > 0 && (forbidden & (1u64 << t)) == 0 {
            return true;
        }
    }
    false
}

/// Checks whether `hand` can legally `Pon` `called_tile`, including post-Pon Kuikae discard availability.
#[inline]
pub fn can_pon(hand: &HandCounts, called_tile: Tile34) -> bool {
    let idx = called_tile.index();
    if hand.counts[idx] < 2 {
        return false;
    }
    // Since Pon forbids discarding `called_tile`, player must hold at least one tile != `called_tile`!
    for (t, &c) in hand.counts.iter().enumerate() {
        if t != idx && c > 0 {
            return true;
        }
    }
    false
}

/// Convert a declared `MeldInfo` back into its `Chi` action (`CHI_LOW/MID/HIGH`) given `called_tile`.
#[inline]
pub fn classify_chi_action(base_tile: Tile34, called_tile: Tile34) -> Option<Action> {
    if called_tile == base_tile {
        Some(Action::CHI_LOW)
    } else if called_tile.0 == base_tile.0 + 1 {
        Some(Action::CHI_MID)
    } else if called_tile.0 == base_tile.0 + 2 {
        Some(Action::CHI_HIGH)
    } else {
        None
    }
}

/// Helper to construct a `MeldInfo` with default called-tile inference.
#[inline]
pub const fn make_meld(
    kind: MeldKind,
    base_tile: Tile34,
    aka_count: u8,
    from_who: Option<u8>,
) -> MeldInfo {
    let called_tile = match kind {
        MeldKind::Ankan => None,
        _ => Some(base_tile),
    };
    MeldInfo {
        kind,
        base_tile,
        aka_count,
        from_who,
        called_tile,
        called_is_aka: false,
    }
}

/// Helper to construct an open `MeldInfo` preserving exact `called_tile` and `called_is_aka`.
#[inline]
pub const fn make_open_meld(
    kind: MeldKind,
    base_tile: Tile34,
    aka_count: u8,
    from_who: u8,
    called_tile: Tile34,
    called_is_aka: bool,
) -> MeldInfo {
    MeldInfo {
        kind,
        base_tile,
        aka_count,
        from_who: Some(from_who),
        called_tile: Some(called_tile),
        called_is_aka,
    }
}
