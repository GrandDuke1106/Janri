//! Suit permutation (`S_3` over Manzu/Pinzu/Souzu) utilities for verifying tile-equivariant encodings and networks.

use crate::public_obs::PublicObs;
use crate::spec::{
    NUM_TILE_TOKENS, PUBLIC_SPATIAL_CHANNELS, PUBLIC_SPATIAL_FLOATS, V2_EXTRA_SPATIAL_CHANNELS,
    V2_EXTRA_SPATIAL_FLOATS,
};
use janri_core::{MAX_PUBLIC_EVENTS, NUM_ACTIONS};

/// All 6 suit permutations (`$S_3$`: Manzu, Pinzu, Souzu) valid in 4-player Riichi Mahjong.
pub const S3_SUIT_PERMUTATIONS: [[usize; 3]; 6] = [
    [0, 1, 2],
    [0, 2, 1],
    [1, 0, 2],
    [1, 2, 0],
    [2, 0, 1],
    [2, 1, 0],
];

/// All 2 suit permutations (`$S_2$`: Manzu fixed at `0`, only Pinzu `1` `<->` Souzu `2`) valid in 3-player Sanma!
pub const S2_SANMA_PERMUTATIONS: [[usize; 3]; 2] = [[0, 1, 2], [0, 2, 1]];

/// Return the valid suit symmetry group (`$S_2$` for `num_players == 3`, `$S_3$` otherwise).
#[inline]
pub const fn suit_permutations_for_players(num_players: u8) -> &'static [[usize; 3]] {
    if num_players == 3 {
        &S2_SANMA_PERMUTATIONS
    } else {
        &S3_SUIT_PERMUTATIONS
    }
}

/// Permute the 3 numbered suits (`perm`: permutation of `[0, 1, 2]`, e.g., `[1, 2, 0]`) for a single `Tile34` index.
#[inline]
pub const fn permute_tile34(tile_idx: usize, suit_perm: [usize; 3]) -> usize {
    if tile_idx < 27 {
        let old_suit = tile_idx / 9;
        let rank = tile_idx % 9;
        suit_perm[old_suit] * 9 + rank
    } else {
        tile_idx
    }
}

/// Permute the `tile34` field (`bits 6..12`) of a packed 32-bit public atomic event under `suit_perm`.
#[inline]
pub const fn permute_packed_event(ev_u32: u32, suit_perm: [usize; 3]) -> u32 {
    let old_t = ((ev_u32 >> 6) & 0x3F) as usize;
    let new_t = permute_tile34(old_t, suit_perm) as u32;
    (ev_u32 & !(0x3F << 6)) | (new_t << 6)
}

/// Apply suit permutation `suit_perm` (`old_suit -> new_suit`) along the `34`-tile axis of a `[C, 34]` tensor.
pub fn permute_spatial_tensor(input: &[f32], channels: usize, suit_perm: [usize; 3]) -> Vec<f32> {
    debug_assert_eq!(input.len(), channels * NUM_TILE_TOKENS);
    let mut out = vec![0.0f32; input.len()];
    for ch in 0..channels {
        let row_in = &input[ch * NUM_TILE_TOKENS..(ch + 1) * NUM_TILE_TOKENS];
        let row_out = &mut out[ch * NUM_TILE_TOKENS..(ch + 1) * NUM_TILE_TOKENS];
        for (old_t, &val) in row_in.iter().enumerate() {
            let new_t = permute_tile34(old_t, suit_perm);
            row_out[new_t] = val;
        }
    }
    out
}

/// Permute a complete [`PublicObs`] (including `Janri v2` `v2_spatial` and `events`) under `suit_perm`.
pub fn permute_public_obs(obs: &PublicObs, suit_perm: [usize; 3]) -> PublicObs {
    let sp_vec = permute_spatial_tensor(&obs.spatial, PUBLIC_SPATIAL_CHANNELS, suit_perm);
    let v2_sp_vec = permute_spatial_tensor(&obs.v2_spatial, V2_EXTRA_SPATIAL_CHANNELS, suit_perm);
    let mut spatial = [0.0f32; PUBLIC_SPATIAL_FLOATS];
    spatial.copy_from_slice(&sp_vec);
    let mut v2_spatial = [0.0f32; V2_EXTRA_SPATIAL_FLOATS];
    v2_spatial.copy_from_slice(&v2_sp_vec);

    let mut events = [0u32; MAX_PUBLIC_EVENTS];
    let n = (obs.event_len as usize).min(MAX_PUBLIC_EVENTS);
    for (dst, &src) in events[..n].iter_mut().zip(obs.events[..n].iter()) {
        *dst = permute_packed_event(src, suit_perm);
    }

    PublicObs {
        spatial,
        global: obs.global,
        v2_spatial,
        v2_global: obs.v2_global,
        events,
        event_len: obs.event_len,
        table_obs: obs.table_obs,
    }
}

/// Apply suit permutation `suit_perm` (`old_suit -> new_suit`) to a 46-dimensional action vector (`0..46`).
/// Permutes `0..27` suited discards (or `KanSelect` choices) AND `34..37` red-five discards (`5mr, 5pr, 5sr`),
/// keeping honors `27..34` and action slots `37..46` in place!
#[allow(clippy::needless_range_loop)]
pub fn permute_action_logits(
    logits: &[f32; NUM_ACTIONS],
    suit_perm: [usize; 3],
) -> [f32; NUM_ACTIONS] {
    let mut out = *logits;
    for old_t in 0..27usize {
        let new_t = permute_tile34(old_t, suit_perm);
        out[new_t] = logits[old_t];
    }
    for (old_suit, &new_suit) in suit_perm.iter().enumerate() {
        out[34 + new_suit] = logits[34 + old_suit];
    }
    out
}
