#![allow(clippy::field_reassign_with_default)]

pub(super) use super::*;
pub(super) use janri_shanten::{HandCounts, MeldKind, Tile34};
pub(super) use rand::prelude::*;
pub(super) use rand_chacha::ChaCha8Rng;

mod rules_4p;
mod sanma;

pub(super) fn mk_discard(tile: Tile34, turn_idx: u8, is_riichi_declare: bool) -> DiscardRecord {
    DiscardRecord {
        tile,
        is_aka: false,
        tsumogiri: !is_riichi_declare,
        is_riichi_declare,
        turn_idx,
        was_called: false,
        meld_count_at_discard: 0,
    }
}
