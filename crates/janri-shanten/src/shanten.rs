//! Fast O(1) lookup-table shanten, ukeire (effective tiles), and tenpai wait computation.

use crate::tables::{INF_COST, POW5, encode_base5, tables};
use crate::tile::Tile34;

/// Detailed shanten breakdown across Normal (`4 - melds` mentsu + 1 head), Chiitoitsu, and Kokushi.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShantenBreakdown {
    pub normal: i8,
    pub chiitoitsu: Option<i8>,
    pub kokushi: Option<i8>,
    pub min_shanten: i8,
}

/// Shanten and 34-bit effective tile (ukeire / wait) mask for a `(3M + 1)`-tile hand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShantenAndUkeire {
    pub shanten: i8,
    /// Bit `t` (`0..34`) is `1` iff drawing `Tile34(t)` (when `counts[t] < 4`) strictly decreases shanten.
    pub ukeire_mask: u64,
}

#[inline(always)]
fn merge_cost(a: &[u8; 10], b: &[u8; 10], max_m: usize) -> [u8; 10] {
    let mut out = [INF_COST; 10];
    for ma in 0..=max_m {
        let a0 = a[ma * 2];
        let a1 = a[ma * 2 + 1];
        for mb in 0..=(max_m - ma) {
            let slot = (ma + mb) * 2;
            let b0 = b[mb * 2];
            let b1 = b[mb * 2 + 1];
            let c0 = a0 + b0;
            if c0 < out[slot] {
                out[slot] = c0;
            }
            let c1 = (a1 + b0).min(a0 + b1);
            if c1 < out[slot + 1] {
                out[slot + 1] = c1;
            }
        }
    }
    out
}

#[inline(always)]
fn combine_final_with_head(a: &[u8; 10], b: &[u8; 10], needed_mentsu: usize) -> u8 {
    let mut best = INF_COST;
    for ma in 0..=needed_mentsu {
        let mb = needed_mentsu - ma;
        let c = (a[ma * 2 + 1] + b[mb * 2]).min(a[ma * 2] + b[mb * 2 + 1]);
        if c < best {
            best = c;
        }
    }
    best
}

/// Exact normal-form (`(4 - num_melds)` mentsu + 1 pair) shanten (`-1..=8`).
#[inline]
pub fn normal_shanten(counts: &[u8; 34], num_melds: usize) -> i8 {
    debug_assert!(num_melds <= 4);
    let needed = 4 - num_melds;
    let tbl = tables();
    let d0 = &tbl.suit[encode_base5(&counts[0..9])];
    let d1 = &tbl.suit[encode_base5(&counts[9..18])];
    let d2 = &tbl.suit[encode_base5(&counts[18..27])];
    let d3 = &tbl.honor[encode_base5(&counts[27..34])];

    let m01 = merge_cost(d0, d1, needed);
    let m23 = merge_cost(d2, d3, needed);
    let best_dist = combine_final_with_head(&m01, &m23, needed);
    (best_dist as i8) - 1
}

/// Exact Chiitoitsu (7 distinct pairs) shanten (`-1..=6`), valid only when `num_melds == 0`.
/// Properly penalizes 4-of-a-kind (`1111m` counts as only 1 distinct pair and 1 distinct tile kind).
#[inline]
pub fn chiitoitsu_shanten(counts: &[u8; 34]) -> i8 {
    let mut pairs = 0i8;
    let mut kinds = 0i8;
    for &c in counts {
        if c >= 1 {
            kinds += 1;
            if c >= 2 {
                pairs += 1;
            }
        }
    }
    let eff_pairs = pairs.min(7);
    let missing_kinds = (7 - kinds).max(0);
    6 - eff_pairs + missing_kinds
}

/// Exact Kokushi Musou (Thirteen Orphans) shanten (`-1..=13`), valid only when `num_melds == 0`.
#[inline]
pub fn kokushi_shanten(counts: &[u8; 34]) -> i8 {
    let mut kinds = 0i8;
    let mut has_pair = 0i8;
    for &idx in &Tile34::YAOCHUU_INDICES {
        let c = counts[idx as usize];
        if c >= 1 {
            kinds += 1;
            if c >= 2 {
                has_pair = 1;
            }
        }
    }
    13 - kinds - has_pair
}

/// Full shanten breakdown across all legal hand structures (`num_melds` includes Ankan as well as open melds).
#[inline]
pub fn compute_shanten_breakdown(counts: &[u8; 34], num_melds: usize) -> ShantenBreakdown {
    let normal = normal_shanten(counts, num_melds);
    if num_melds == 0 {
        let chiitoi = chiitoitsu_shanten(counts);
        let kokushi = kokushi_shanten(counts);
        let min_shanten = normal.min(chiitoi).min(kokushi);
        ShantenBreakdown {
            normal,
            chiitoitsu: Some(chiitoi),
            kokushi: Some(kokushi),
            min_shanten,
        }
    } else {
        ShantenBreakdown {
            normal,
            chiitoitsu: None,
            kokushi: None,
            min_shanten: normal,
        }
    }
}

/// Overall minimum shanten (`-1` = winning 14-tile hand, `0` = tenpai, `1..=8`).
#[inline]
pub fn compute_shanten(counts: &[u8; 34], num_melds: usize) -> i8 {
    compute_shanten_breakdown(counts, num_melds).min_shanten
}

/// Fast simultaneous computation of current shanten and exact 34-tile advancing ukeire/wait bitmask.
/// When `shanten == 0` on a `(3M + 1)`-tile hand, `ukeire_mask` is the exact **Tenpai Winning Wait Mask**!
pub fn compute_shanten_and_ukeire(counts: &[u8; 34], num_melds: usize) -> ShantenAndUkeire {
    debug_assert!(num_melds <= 4);
    let needed = 4 - num_melds;
    let tbl = tables();

    let idx0 = encode_base5(&counts[0..9]);
    let idx1 = encode_base5(&counts[9..18]);
    let idx2 = encode_base5(&counts[18..27]);
    let idx3 = encode_base5(&counts[27..34]);

    let d0 = &tbl.suit[idx0];
    let d1 = &tbl.suit[idx1];
    let d2 = &tbl.suit[idx2];
    let d3 = &tbl.honor[idx3];

    let m01 = merge_cost(d0, d1, needed);
    let m23 = merge_cost(d2, d3, needed);
    let normal_dist = combine_final_with_head(&m01, &m23, needed);
    let normal_s = (normal_dist as i8) - 1;

    let (chiitoi_s, kokushi_s, min_s) = if num_melds == 0 {
        let cs = chiitoitsu_shanten(counts);
        let ks = kokushi_shanten(counts);
        (cs, ks, normal_s.min(cs).min(ks))
    } else {
        (99, 99, normal_s)
    };

    if min_s < 0 {
        return ShantenAndUkeire {
            shanten: min_s,
            ukeire_mask: 0,
        };
    }

    let mut mask = 0u64;

    // 1. Normal form ukeire (only evaluated if normal_s == min_s)
    if normal_s == min_s {
        let rem0 = merge_cost(d1, &m23, needed);
        let rem1 = merge_cost(d0, &m23, needed);
        let rem2 = merge_cost(&m01, d3, needed);
        let rem3 = merge_cost(&m01, d2, needed);

        for j in 0..9 {
            if counts[j] < 4 {
                let cand = &tbl.suit[idx0 + POW5[j]];
                if combine_final_with_head(cand, &rem0, needed) < normal_dist {
                    mask |= 1u64 << j;
                }
            }
            if counts[9 + j] < 4 {
                let cand = &tbl.suit[idx1 + POW5[j]];
                if combine_final_with_head(cand, &rem1, needed) < normal_dist {
                    mask |= 1u64 << (9 + j);
                }
            }
            if counts[18 + j] < 4 {
                let cand = &tbl.suit[idx2 + POW5[j]];
                if combine_final_with_head(cand, &rem2, needed) < normal_dist {
                    mask |= 1u64 << (18 + j);
                }
            }
        }
        for j in 0..7 {
            if counts[27 + j] < 4 {
                let cand = &tbl.honor[idx3 + POW5[j]];
                if combine_final_with_head(cand, &rem3, needed) < normal_dist {
                    mask |= 1u64 << (27 + j);
                }
            }
        }
    }

    // 2. Chiitoitsu ukeire
    if num_melds == 0 && chiitoi_s == min_s {
        let mut pairs = 0i8;
        let mut kinds = 0i8;
        for &c in counts {
            if c >= 1 {
                kinds += 1;
                if c >= 2 {
                    pairs += 1;
                }
            }
        }
        for (t, &c) in counts.iter().enumerate() {
            if c == 1 && pairs < 7 {
                // Pairing an existing singleton increases pairs by 1 (keeping kinds unchanged).
                mask |= 1u64 << t;
            } else if c == 0 && kinds < 7 {
                // Drawing a new distinct tile kind decreases missing_kinds by 1.
                mask |= 1u64 << t;
            }
        }
    }

    // 3. Kokushi ukeire
    if num_melds == 0 && kokushi_s == min_s {
        let mut has_pair = false;
        for &idx in &Tile34::YAOCHUU_INDICES {
            if counts[idx as usize] >= 2 {
                has_pair = true;
                break;
            }
        }
        for &idx in &Tile34::YAOCHUU_INDICES {
            let c = counts[idx as usize];
            if c == 0 || (!has_pair && c == 1) {
                mask |= 1u64 << idx;
            }
        }
    }

    ShantenAndUkeire {
        shanten: min_s,
        ukeire_mask: mask,
    }
}

/// For a `(3M + 1)`-tile hand, returns the 34-bit bitmask of winning tiles (`0` if not tenpai).
#[inline]
pub fn tenpai_waits_mask(counts: &[u8; 34], num_melds: usize) -> u64 {
    let res = compute_shanten_and_ukeire(counts, num_melds);
    if res.shanten == 0 { res.ukeire_mask } else { 0 }
}

/// For a `(3M + 2)`-tile hand (14 tiles when closed), returns a 34-bit bitmask of tiles `t`
/// present in `counts` such that discarding `t` leaves the hand in tenpai (`shanten == 0`).
pub fn tenpai_discards_mask(counts: &mut [u8; 34], num_melds: usize) -> u64 {
    let mut discard_mask = 0u64;
    for t in 0..34 {
        if counts[t] > 0 {
            counts[t] -= 1;
            if compute_shanten(counts, num_melds) == 0 {
                discard_mask |= 1u64 << t;
            }
            counts[t] += 1;
        }
    }
    discard_mask
}
