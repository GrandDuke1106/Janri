//! Zero-table (< 4 KiB stack RAM) capacity-aware 16-family structural/yaku/yakuman distance DP
//! and capacity-filtered wait masks for `Janri v2`.
//!
//! **Crucial `$S_3$` Suit Equivariance Contract**:
//! `janri-shanten::yaku` (`score_agari`) retains the full official `Ryuuiisou` (All Green) rule for
//! actual game settlement and legal `Hora` checking, whereas this 16-family observation distance DP
//! deliberately **omits the Souzu-asymmetric `Ryuuiisou` branch** from family `15 (yakuman)` so that
//! all 16 distance families commute 100% strictly with `$S_3$` Manzu/Pinzu/Souzu permutations.

#![allow(clippy::needless_range_loop)]

use crate::decomp::{MeldInfo, MeldKind};

pub const DIST_INF: i32 = 32;
pub const NUM_DISTANCE_FAMILIES: usize = 16;
pub const DISTANCE_UNREACHABLE: i8 = 18;
pub const DISTANCE_ABSENT: i8 = -1;

/// 16-family yaku/yakuman distance and wait-mask output:
/// `0: standard`, `1: chiitoi`, `2: tanyao`, `3: yakuhai`,
/// `4: pinfu`, `5: honitsu`, `6: chinitsu`, `7: toitoi`,
/// `8: outside`, `9: ittsu`, `10: sanshoku_doujun`, `11: sanshoku_doukou`,
/// `12: peikou`, `13: sanankou`, `14: shousangen`, `15: yakuman (S3-equivariant, no Ryuuiisou)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateDistanceResult {
    /// Size-kind-encoded categories in `0..=17`, `18` (`DISTANCE_UNREACHABLE`), or `-1` (`DISTANCE_ABSENT`).
    pub tile_struct: [[i8; NUM_DISTANCE_FAMILIES]; 34],
    /// Current-hand categories in `0..=17` or `18` (`DISTANCE_UNREACHABLE`).
    pub seat_yaku: [i8; NUM_DISTANCE_FAMILIES],
    /// 34-bit wait mask after discarding tile `t` (`0..34`), filtered by `(hand + blocked) < 4`.
    pub waits_after_discard: [u64; 34],
    /// 34-bit wait mask for current `3k+1` hand, filtered by `(hand + blocked) < 4`.
    pub waits_current: u64,
}

impl Default for PrivateDistanceResult {
    fn default() -> Self {
        Self {
            tile_struct: [[DISTANCE_ABSENT; NUM_DISTANCE_FAMILIES]; 34],
            seat_yaku: [DISTANCE_UNREACHABLE; NUM_DISTANCE_FAMILIES],
            waits_after_discard: [0u64; 34],
            waits_current: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct Rows {
    cost: [[i32; 2]; 5],
}

#[inline]
const fn inf_rows() -> Rows {
    Rows {
        cost: [[DIST_INF; 2]; 5],
    }
}

#[inline]
fn combine(a: &Rows, b: &Rows) -> Rows {
    let mut res = inf_rows();
    for k in 0..=4 {
        for i in 0..=k {
            let c0 = a.cost[i][0] + b.cost[k - i][0];
            if c0 < res.cost[k][0] {
                res.cost[k][0] = c0;
            }
            let c1 = (a.cost[i][0] + b.cost[k - i][1]).min(a.cost[i][1] + b.cost[k - i][0]);
            if c1 < res.cost[k][1] {
                res.cost[k][1] = c1;
            }
        }
    }
    res
}

#[inline]
fn complete(a: &Rows, b: &Rows, k: usize) -> i32 {
    let mut res = DIST_INF;
    for i in 0..=k {
        let c = (a.cost[i][0] + b.cost[k - i][1]).min(a.cost[i][1] + b.cost[k - i][0]);
        if c < res {
            res = c;
        }
    }
    res.min(DIST_INF)
}

#[inline]
fn complements(rows: &[Rows; 4]) -> [Rows; 4] {
    let left = combine(&rows[0], &rows[1]);
    let right = combine(&rows[2], &rows[3]);
    [
        combine(&rows[1], &right),
        combine(&rows[0], &right),
        combine(&left, &rows[3]),
        combine(&left, &rows[2]),
    ]
}

#[inline]
const fn is_orphan(tile: usize) -> bool {
    tile >= 27 || tile.is_multiple_of(9) || tile % 9 == 8
}

#[inline]
const fn is_terminal(tile: usize) -> bool {
    tile < 27 && (tile.is_multiple_of(9) || tile % 9 == 8)
}

#[inline]
const fn group_of(tile: usize) -> usize {
    if tile < 27 { tile / 9 } else { 3 }
}

fn pung_dp(hand: &[i32], cap: &[i32]) -> Rows {
    let mut n3 = 0i32;
    let mut n2_only = 0i32;
    let mut c1 = 0i32;
    let mut c2 = 0i32;
    let mut c3 = 0i32;
    let mut best_cap2 = -1i32;

    for (&hr, &cr) in hand.iter().zip(cap.iter()) {
        if cr >= 3 {
            n3 += 1;
            c1 += i32::from(hr >= 1);
            c2 += i32::from(hr >= 2);
            c3 += i32::from(hr >= 3);
        } else if cr == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(hr.min(2));
        }
    }

    let mut res = inf_rows();
    for k in 0..=4usize {
        let ki = k as i32;
        if n3 < ki {
            continue;
        }
        let pung_sav = c1.min(ki) + c2.min(ki) + c3.min(ki);
        res.cost[k][0] = (3 * ki - pung_sav).min(DIST_INF);
        let pair3 = if n3 > ki {
            i32::from(c1 > ki) + i32::from(c2 > ki)
        } else {
            -1
        };
        let pair2 = if n2_only > 0 { best_cap2 } else { -1 };
        let best_pair = pair3.max(pair2);
        if best_pair >= 0 {
            res.cost[k][1] = (3 * ki + 2 - pung_sav - best_pair).min(DIST_INF);
        }
    }
    res
}

fn pung_pair_cost(hand: &[i32], cap: &[i32], num_sets: usize) -> i32 {
    let ns = num_sets as i32;
    let mut n3 = 0i32;
    let mut n2_only = 0i32;
    let mut c1 = 0i32;
    let mut c2 = 0i32;
    let mut c3 = 0i32;
    let mut best_cap2 = -1i32;
    for (&hr, &cr) in hand.iter().zip(cap.iter()) {
        if cr >= 3 {
            n3 += 1;
            c1 += i32::from(hr >= 1);
            c2 += i32::from(hr >= 2);
            c3 += i32::from(hr >= 3);
        } else if cr == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(hr.min(2));
        }
    }
    if n3 < ns {
        return DIST_INF;
    }
    let pung_sav = c1.min(ns) + c2.min(ns) + c3.min(ns);
    let pair3 = if n3 > ns {
        i32::from(c1 > ns) + i32::from(c2 > ns)
    } else {
        -1
    };
    let pair2 = if n2_only > 0 { best_cap2 } else { -1 };
    let best_pair = pair3.max(pair2);
    if best_pair < 0 {
        return DIST_INF;
    }
    (3 * ns + 2 - pung_sav - best_pair).min(DIST_INF)
}

fn pung_pair_cost_masked(
    hand: &[i32; 34],
    cap: &[i32; 34],
    mask: &[bool; 34],
    num_sets: usize,
) -> i32 {
    let ns = num_sets as i32;
    let mut n3 = 0i32;
    let mut n2_only = 0i32;
    let mut c1 = 0i32;
    let mut c2 = 0i32;
    let mut c3 = 0i32;
    let mut best_cap2 = -1i32;
    for t in 0..34 {
        if !mask[t] {
            continue;
        }
        if cap[t] >= 3 {
            n3 += 1;
            c1 += i32::from(hand[t] >= 1);
            c2 += i32::from(hand[t] >= 2);
            c3 += i32::from(hand[t] >= 3);
        } else if cap[t] == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(hand[t].min(2));
        }
    }
    if n3 < ns {
        return DIST_INF;
    }
    let pung_sav = c1.min(ns) + c2.min(ns) + c3.min(ns);
    let pair3 = if n3 > ns {
        i32::from(c1 > ns) + i32::from(c2 > ns)
    } else {
        -1
    };
    let pair2 = if n2_only > 0 { best_cap2 } else { -1 };
    let best_pair = pair3.max(pair2);
    if best_pair < 0 {
        return DIST_INF;
    }
    (3 * ns + 2 - pung_sav - best_pair).min(DIST_INF)
}

fn capped_suit_01_triple(h: &[i32], c: &[i32]) -> [i32; 3] {
    let mut n3 = 0i32;
    let mut n2 = 0i32;
    let mut n2_only = 0i32;
    let mut c1 = 0i32;
    let mut c2 = 0i32;
    let mut c3 = 0i32;
    let mut best_pair0 = -1i32;
    let mut best_cap2 = -1i32;

    for r in 0..9 {
        if c[r] >= 2 {
            n2 += 1;
            best_pair0 = best_pair0.max(h[r].min(2));
        }
        if c[r] >= 3 {
            n3 += 1;
            c1 += i32::from(h[r] >= 1);
            c2 += i32::from(h[r] >= 2);
            c3 += i32::from(h[r] >= 3);
        } else if c[r] == 2 {
            n2_only += 1;
            best_cap2 = best_cap2.max(h[r].min(2));
        }
    }

    let pair_cost = if n2 > 0 { 2 - best_pair0 } else { DIST_INF };
    let pung_sav1 = c1.min(1) + c2.min(1) + c3.min(1);
    let pung_s1p0 = if n3 >= 1 { 3 - pung_sav1 } else { DIST_INF };
    let pair3_1 = if n3 > 1 {
        i32::from(c1 > 1) + i32::from(c2 > 1)
    } else {
        -1
    };
    let pair2_1 = if n2_only > 0 { best_cap2 } else { -1 };
    let best_pair1 = pair3_1.max(pair2_1);
    let pung_s1p1 = if n3 >= 1 && best_pair1 >= 0 {
        5 - pung_sav1 - best_pair1
    } else {
        DIST_INF
    };

    let mut run_s1p0 = DIST_INF;
    let mut run_s1p1 = DIST_INF;
    for start in 0..7 {
        if c[start] < 1 || c[start + 1] < 1 || c[start + 2] < 1 {
            continue;
        }
        let miss =
            i32::from(h[start] == 0) + i32::from(h[start + 1] == 0) + i32::from(h[start + 2] == 0);
        run_s1p0 = run_s1p0.min(miss);
        let mut rem_pair = -1i32;
        for r in 0..9 {
            let in_run = i32::from(r >= start && r < start + 3);
            let rc = c[r] - in_run;
            if rc >= 2 {
                let rh = (h[r] - in_run).max(0);
                rem_pair = rem_pair.max(rh.min(2));
            }
        }
        if rem_pair >= 0 {
            run_s1p1 = run_s1p1.min(miss + 2 - rem_pair);
        }
    }

    [
        pair_cost.min(DIST_INF),
        pung_s1p0.min(run_s1p0).min(DIST_INF),
        pung_s1p1.min(run_s1p1).min(DIST_INF),
    ]
}

#[inline]
fn pung_pair_01_triple(h: &[i32], c: &[i32]) -> [i32; 3] {
    let tbl = pung_dp(h, c);
    [tbl.cost[0][1], tbl.cost[1][0], tbl.cost[1][1]]
}

const ST_SIZE: usize = 5 * 5 * 5 * 2;

#[inline]
const fn st_idx(c1: usize, c2: usize, sets: usize, pair: usize) -> usize {
    ((c1 * 5 + c2) * 5 + sets) * 2 + pair
}

fn physical_suit_dp(hand: &[i32], cap: &[i32], allow_pung: bool, max_sets: usize) -> Rows {
    let mut cur = [DIST_INF as u8; ST_SIZE];
    let mut nxt = [DIST_INF as u8; ST_SIZE];
    cur[st_idx(0, 0, 0, 0)] = 0;

    for r in 0..9 {
        nxt.fill(DIST_INF as u8);
        let hr = hand[r] as usize;
        let cr = cap[r].max(0) as usize;
        let max_s = if r <= 6 { max_sets } else { 0 };
        for c1 in 0..=max_sets {
            for c2 in 0..=(max_sets - c1) {
                let carry = c1 + c2;
                if carry > cr {
                    continue;
                }
                for sets in carry..=max_sets {
                    for pair in 0..=1 {
                        let base = cur[st_idx(c1, c2, sets, pair)] as usize;
                        if base >= DIST_INF as usize {
                            continue;
                        }
                        let rem_sets = max_sets - sets;
                        let max_pung = if allow_pung { rem_sets.min(1) } else { 0 };
                        let max_pair = 1 - pair;
                        for pg in 0..=max_pung {
                            let s_lim = max_s.min(rem_sets - pg);
                            for pr in 0..=max_pair {
                                let base_need = carry + 3 * pg + 2 * pr;
                                if base_need > cr {
                                    continue;
                                }
                                let s_cap = s_lim.min(cr - base_need);
                                for s in 0..=s_cap {
                                    let need = base_need + s;
                                    let add = need.saturating_sub(hr);
                                    let nc = (base + add).min(DIST_INF as usize) as u8;
                                    let ni = st_idx(s, c1, sets + pg + s, pair + pr);
                                    if nc < nxt[ni] {
                                        nxt[ni] = nc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    for sets in 0..=max_sets {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)] as i32;
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)] as i32;
    }
    res
}

fn physical_duplicate_dp(hand: &[i32], cap: &[i32], max_sets: usize) -> Rows {
    let mut cur = [DIST_INF as u8; ST_SIZE * 2];
    let mut nxt = [DIST_INF as u8; ST_SIZE * 2];
    cur[st_idx(0, 0, 0, 0) * 2] = 0;

    for r in 0..9 {
        nxt.fill(DIST_INF as u8);
        let hr = hand[r] as usize;
        let cr = cap[r].max(0) as usize;
        let max_s = if r <= 6 { max_sets } else { 0 };
        for c1 in 0..=max_sets {
            for c2 in 0..=(max_sets - c1) {
                let carry = c1 + c2;
                if carry > cr {
                    continue;
                }
                for sets in carry..=max_sets {
                    for pair in 0..=1 {
                        for dup in 0..=1 {
                            let base = cur[st_idx(c1, c2, sets, pair) * 2 + dup] as usize;
                            if base >= DIST_INF as usize {
                                continue;
                            }
                            let rem_sets = max_sets - sets;
                            let max_pung = rem_sets.min(1);
                            let max_pair = 1 - pair;
                            for pg in 0..=max_pung {
                                let s_lim = max_s.min(rem_sets - pg);
                                for pr in 0..=max_pair {
                                    let base_need = carry + 3 * pg + 2 * pr;
                                    if base_need > cr {
                                        continue;
                                    }
                                    let s_cap = s_lim.min(cr - base_need);
                                    for s in 0..=s_cap {
                                        let need = base_need + s;
                                        let add = need.saturating_sub(hr);
                                        let ndup = dup | usize::from(s >= 2);
                                        let nc = (base + add).min(DIST_INF as usize) as u8;
                                        let ni = st_idx(s, c1, sets + pg + s, pair + pr) * 2 + ndup;
                                        if nc < nxt[ni] {
                                            nxt[ni] = nc;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    if max_sets >= 2 {
        for sets in 2..=max_sets {
            res.cost[sets][0] = cur[st_idx(0, 0, sets, 0) * 2 + 1] as i32;
            res.cost[sets][1] = cur[st_idx(0, 0, sets, 1) * 2 + 1] as i32;
        }
    }
    res
}

/// Unrestricted tanyao DP (matches Mikiri's exact `unrestricted_tanyao_suit_dp` when no tile in the suit has capacity < 4).
fn unrestricted_tanyao_suit_dp(hand: &[i32]) -> Rows {
    let mut cur = [DIST_INF as u8; ST_SIZE];
    let mut nxt = [DIST_INF as u8; ST_SIZE];
    cur[st_idx(0, 0, 0, 0)] = 0;

    for idx in 0..7 {
        nxt.fill(DIST_INF as u8);
        let hr = hand[idx + 1] as usize;
        let max_s = if idx <= 4 { 4 } else { 0 };
        for c1 in 0..=4 {
            for c2 in 0..=(4 - c1) {
                let carry = c1 + c2;
                for sets in carry..=4 {
                    for pair in 0..=1 {
                        let base = cur[st_idx(c1, c2, sets, pair)] as usize;
                        if base >= DIST_INF as usize {
                            continue;
                        }
                        let rem_sets = 4 - sets;
                        let max_pair = 1 - pair;
                        for pg in 0..=rem_sets {
                            let s_lim = max_s.min(rem_sets - pg);
                            for pr in 0..=max_pair {
                                for s in 0..=s_lim {
                                    let need = carry + 3 * pg + 2 * pr + s;
                                    let add = need.saturating_sub(hr);
                                    let nc = (base + add).min(DIST_INF as usize) as u8;
                                    let ni = st_idx(s, c1, sets + pg + s, pair + pr);
                                    if nc < nxt[ni] {
                                        nxt[ni] = nc;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        cur = nxt;
    }

    let mut res = inf_rows();
    for sets in 0..=4 {
        res.cost[sets][0] = cur[st_idx(0, 0, sets, 0)] as i32;
        res.cost[sets][1] = cur[st_idx(0, 0, sets, 1)] as i32;
    }
    res
}

fn capped_outside_wing_dp(h0: i32, h1: i32, h2: i32, c0: i32, c1: i32, c2: i32) -> Rows {
    let mut res = inf_rows();
    for a in 0..=4i32 {
        if a > c1 || a > c2 {
            continue;
        }
        let cost12 = (a - h1).max(0) + (a - h2).max(0);
        for t in 0..=1i32 {
            if a + t > 4 {
                continue;
            }
            for p in 0..=1usize {
                let u0 = a + 3 * t + 2 * (p as i32);
                if u0 > 4 || u0 > c0 {
                    continue;
                }
                let total = ((u0 - h0).max(0) + cost12).min(DIST_INF);
                let k = (a + t) as usize;
                if total < res.cost[k][p] {
                    res.cost[k][p] = total;
                }
            }
        }
    }
    res
}

#[inline]
fn capped_outside_suit_dp(hand: &[i32], cap: &[i32]) -> Rows {
    let left = capped_outside_wing_dp(hand[0], hand[1], hand[2], cap[0], cap[1], cap[2]);
    let right = capped_outside_wing_dp(hand[8], hand[7], hand[6], cap[8], cap[7], cap[6]);
    combine(&left, &right)
}

fn gates_cost_suit(hand: &[i32], cap: &[i32]) -> i32 {
    const BASE: [i32; 9] = [3, 1, 1, 1, 1, 1, 1, 1, 3];
    let mut best = DIST_INF;
    'outer: for extra in 0..9 {
        let mut cost = 0i32;
        for r in 0..9 {
            let need = BASE[r] + i32::from(r == extra);
            if need > cap[r] {
                continue 'outer;
            }
            cost += (need - hand[r]).max(0);
        }
        best = best.min(cost);
    }
    best
}

fn is_complete_sets(mut c: [i32; 9]) -> bool {
    for r in 0..9 {
        let rem = c[r] % 3;
        if rem == 0 {
            continue;
        }
        if r > 6 || c[r + 1] < rem || c[r + 2] < rem {
            return false;
        }
        c[r + 1] -= rem;
        c[r + 2] -= rem;
    }
    true
}

fn is_complete_suit(hand: &[i32]) -> bool {
    let mut sum = 0i32;
    let mut arr = [0i32; 9];
    for r in 0..9 {
        arr[r] = hand[r];
        sum += hand[r];
    }
    let rem = sum % 3;
    if rem == 1 {
        return false;
    }
    if rem == 0 {
        return is_complete_sets(arr);
    }
    for p in 0..9 {
        if arr[p] < 2 {
            continue;
        }
        let mut tmp = arr;
        tmp[p] -= 2;
        if is_complete_sets(tmp) {
            return true;
        }
    }
    false
}

/// Fast zero-table 34-bit tenpai wait mask for any `3k+1` closed hand before deducting dead/exposed tiles.
pub fn compute_zero_table_wait_mask(hand34: &[u8; 34]) -> u64 {
    let mut h = [0i32; 34];
    for t in 0..34 {
        h[t] = hand34[t] as i32;
    }
    compute_wait_mask_i32(&h)
}

fn compute_wait_mask_i32(hand34: &[i32; 34]) -> u64 {
    let mut sizes = [0i32; 3];
    let mut valid = [false; 3];
    for s in 0..3 {
        for r in 0..9 {
            sizes[s] += hand34[9 * s + r];
        }
        valid[s] = is_complete_suit(&hand34[9 * s..9 * s + 9]);
    }
    let mut honor_bad = 0i32;
    let mut honor_pairs = 0i32;
    let mut suit_heads = 0i32;
    let mut pairs = 0i32;
    let mut missing = 0i32;
    let mut orphan_tiles = 0i32;
    for s in 0..3 {
        suit_heads += i32::from(sizes[s] % 3 == 2);
    }
    for t in 0..34 {
        pairs += i32::from(hand34[t] == 2);
        if t >= 27 {
            honor_bad += i32::from(hand34[t] == 1 || hand34[t] == 4);
            honor_pairs += i32::from(hand34[t] == 2);
        }
        if is_orphan(t) {
            missing += i32::from(hand34[t] == 0);
            orphan_tiles += hand34[t];
        }
    }

    let mut result = 0u64;
    for t in 0..34 {
        if hand34[t] >= 4 {
            continue;
        }
        let normal = if t < 27 {
            let s = t / 9;
            let mut tmp = [0i32; 9];
            tmp.copy_from_slice(&hand34[9 * s..9 * s + 9]);
            tmp[t % 9] += 1;
            is_complete_suit(&tmp)
                && valid[(s + 1) % 3]
                && valid[(s + 2) % 3]
                && honor_bad == 0
                && (suit_heads - i32::from(sizes[s] % 3 == 2)
                    + i32::from((sizes[s] + 1) % 3 == 2)
                    + honor_pairs
                    == 1)
        } else {
            let next = hand34[t] + 1;
            valid[0]
                && valid[1]
                && valid[2]
                && next != 1
                && next != 4
                && (honor_bad - i32::from(hand34[t] == 1 || hand34[t] == 4) == 0)
                && (suit_heads + honor_pairs - i32::from(hand34[t] == 2) + i32::from(next == 2)
                    == 1)
        };
        let seven = (pairs - i32::from(hand34[t] == 2) + i32::from(hand34[t] == 1)) == 7;
        let orphan =
            is_orphan(t) && orphan_tiles + 1 == 14 && (missing - i32::from(hand34[t] == 0) == 0);
        if normal || seven || orphan {
            result |= 1u64 << t;
        }
    }
    result
}

#[inline]
fn compute_wait_mask_capped(hand34: &[i32; 34], blocked34: &[i32; 34]) -> u64 {
    let raw = compute_wait_mask_i32(hand34);
    let mut filtered = 0u64;
    for t in 0..34 {
        if ((raw >> t) & 1) != 0 && (hand34[t] + blocked34[t] < 4) {
            filtered |= 1u64 << t;
        }
    }
    filtered
}

/// Compute 16-family `$S_3$`-equivariant yaku/yakuman distances deducting **only the viewer's own melds**.
/// Matches `mikiri::riichi::compute_private_distances` 100% bit-for-bit on all non-Ryuuiisou hands.
pub fn compute_private_distances_meld_only(
    hand34: &[u8; 34],
    melds: &[MeldInfo],
    seat_wind: u8,
    round_wind: u8,
) -> PrivateDistanceResult {
    compute_private_distances_meld_only_for_players(hand34, melds, seat_wind, round_wind, 4, 0)
}

/// Compute 16-family yaku/yakuman distances deducting viewer's own melds, plus zeroing `2m..8m` capacity
/// and deducting `total_kita` from `4z` capacity when `num_players == 3` (Sanma).
pub fn compute_private_distances_meld_only_for_players(
    hand34: &[u8; 34],
    melds: &[MeldInfo],
    seat_wind: u8,
    round_wind: u8,
    num_players: u8,
    total_kita: u8,
) -> PrivateDistanceResult {
    let mut self_exposed = [0u8; 34];
    if num_players == 3 {
        for t in 1..=7 {
            self_exposed[t] = 4;
        }
        self_exposed[30] = self_exposed[30].saturating_add(total_kita).min(4);
    }
    for m in melds {
        match m.kind {
            MeldKind::Chi => {
                let b = m.base_tile.index();
                if b + 2 < 27 {
                    self_exposed[b] = self_exposed[b].saturating_add(1);
                    self_exposed[b + 1] = self_exposed[b + 1].saturating_add(1);
                    self_exposed[b + 2] = self_exposed[b + 2].saturating_add(1);
                }
            }
            MeldKind::Pon => {
                let idx = m.base_tile.index();
                self_exposed[idx] = self_exposed[idx].saturating_add(3);
            }
            MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                let idx = m.base_tile.index();
                self_exposed[idx] = self_exposed[idx].saturating_add(4);
            }
        }
    }
    compute_private_distances_public_capped(hand34, melds, &self_exposed, seat_wind, round_wind)
}

/// Compute 16-family `$S_3$`-equivariant yaku/yakuman distances with full public dead-tile capacity awareness!
///
/// `dead_outside_hand[t]` (`0..=4`) is the total count of tile `t` NOT in the viewer's closed hand and NOT
/// available in the unseen wall/opponent hands (i.e., `viewer_melds + opponent_melds + uncalled_rivers + revealed_dora_indicators`),
/// so `capacity[t] = 4 - dead_outside_hand[t]` is the exact maximum copies of `t` the viewer's closed hand can ever reach.
#[allow(clippy::too_many_lines)]
pub fn compute_private_distances_public_capped(
    hand34_u8: &[u8; 34],
    melds: &[MeldInfo],
    dead_outside_hand_u8: &[u8; 34],
    seat_wind_u8: u8,
    round_wind_u8: u8,
) -> PrivateDistanceResult {
    let meld_count = melds.len().min(4);
    let seat_wind = (seat_wind_u8 % 4) as usize;
    let round_wind = (round_wind_u8 % 4) as usize;

    let mut hand34 = [0i32; 34];
    let mut blocked = [0i32; 34];
    let mut size = 0i32;
    for t in 0..34 {
        hand34[t] = (hand34_u8[t] as i32).clamp(0, 4);
        size += hand34[t];
    }

    let num_sets = 4 - meld_count;
    let kind = i32::from(size % 3 == 2);
    let yakuhai_targets: [usize; 5] = [31, 32, 33, 27 + seat_wind, 27 + round_wind];

    let mut low = [-1i32; 4];
    let mut pung_target = [-1i32; 4];
    let mut pon_mask = [false; 4];
    let mut pon_target = [0usize; 4];
    let mut exposed = [0i32; 34];
    let mut pung_tiles = [false; 34];

    let mut outside_allowed = true;
    let mut tanyao_allowed = true;
    let mut toitoi_allowed = true;
    let mut yakuhai_held = false;
    let mut flush_allowed = [true; 3];
    let mut pure_flush_allowed = [true; 3];
    let mut closed = true;
    let mut chi_any = false;
    let mut closed_kan_count = 0usize;

    for (m, mi) in melds.iter().take(4).enumerate() {
        let target = mi.base_tile.index();
        match mi.kind {
            MeldKind::Chi => {
                let base = target;
                low[m] = base as i32;
                chi_any = true;
                if base + 2 < 27 {
                    for r in 0..3 {
                        exposed[base + r] += 1;
                    }
                }
                closed = false;
                let edge = base.is_multiple_of(9) || base % 9 == 6;
                outside_allowed &= edge;
                tanyao_allowed &= !edge;
                toitoi_allowed = false;
                for s in 0..3 {
                    flush_allowed[s] &= base / 9 == s;
                    pure_flush_allowed[s] &= base / 9 == s;
                }
            }
            MeldKind::Pon | MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                let is_kan = mi.kind.is_kan();
                let is_closed_kan = mi.kind == MeldKind::Ankan;
                let is_pon = mi.kind == MeldKind::Pon;
                pung_target[m] = target as i32;
                pung_tiles[target] = true;
                exposed[target] += 3 + i32::from(is_kan);
                if is_pon {
                    pon_mask[m] = true;
                    pon_target[m] = target;
                }
                closed &= is_closed_kan;
                if is_closed_kan {
                    closed_kan_count += 1;
                }
                let edge = is_orphan(target);
                outside_allowed &= edge;
                tanyao_allowed &= !edge;
                for s in 0..3 {
                    flush_allowed[s] &= target >= 27 || target / 9 == s;
                    pure_flush_allowed[s] &= target < 27 && target / 9 == s;
                }
                for &tv in &yakuhai_targets {
                    if target == tv {
                        yakuhai_held = true;
                    }
                }
            }
        }
    }

    for t in 0..34 {
        // Ensure `blocked[t]` is at least `exposed[t]` (own melds) and at most `4 - hand34[t]` for physical consistency.
        blocked[t] = (dead_outside_hand_u8[t] as i32)
            .max(exposed[t])
            .min((4 - hand34[t]).max(0));
    }

    let mut capacity = [0i32; 34];
    for t in 0..34 {
        capacity[t] = (4 - blocked[t]).max(0);
    }

    let mut suit_blocked = [false; 3];
    for s in 0..3 {
        for r in 0..9 {
            if capacity[9 * s + r] < 4 {
                suit_blocked[s] = true;
            }
        }
    }

    const CAP4: [i32; 9] = [4; 9];

    let suit_normal_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            physical_suit_dp(sh, &capacity[9 * s..9 * s + 9], true, num_sets)
        } else {
            physical_suit_dp(sh, &CAP4, true, 4)
        }
    };

    let suit_tanyao_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            let tcap = [
                0,
                capacity[9 * s + 1],
                capacity[9 * s + 2],
                capacity[9 * s + 3],
                capacity[9 * s + 4],
                capacity[9 * s + 5],
                capacity[9 * s + 6],
                capacity[9 * s + 7],
                0,
            ];
            physical_suit_dp(sh, &tcap, true, num_sets)
        } else {
            unrestricted_tanyao_suit_dp(sh)
        }
    };

    let suit_seq_only_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            physical_suit_dp(sh, &capacity[9 * s..9 * s + 9], false, 4)
        } else {
            physical_suit_dp(sh, &CAP4, false, 4)
        }
    };

    let suit_dup_dp = |sh: &[i32], s: usize| -> Rows {
        if suit_blocked[s] {
            physical_duplicate_dp(sh, &capacity[9 * s..9 * s + 9], num_sets)
        } else {
            physical_duplicate_dp(sh, &CAP4, 4)
        }
    };

    let mut base_norm = [inf_rows(); 4];
    let mut base_out = [inf_rows(); 4];
    let mut base_pinfu = [inf_rows(); 4];
    let mut base_tan = [inf_rows(); 3];
    let mut base_dup = [inf_rows(); 3];
    let mut base_gates = [DIST_INF; 3];

    for s in 0..3 {
        let sh = &hand34[9 * s..9 * s + 9];
        let sc = &capacity[9 * s..9 * s + 9];
        base_norm[s] = suit_normal_dp(sh, s);
        base_out[s] = capped_outside_suit_dp(sh, sc);
        base_tan[s] = suit_tanyao_dp(sh, s);
        if meld_count == 0 {
            base_pinfu[s] = suit_seq_only_dp(sh, s);
            base_gates[s] = gates_cost_suit(sh, sc);
        }
        if closed && num_sets >= 2 {
            base_dup[s] = suit_dup_dp(sh, s);
        }
    }
    base_norm[3] = pung_dp(&hand34[27..34], &capacity[27..34]);
    base_out[3] = base_norm[3];
    let base_winds = pung_dp(&hand34[27..31], &capacity[27..31]);
    let base_dragons = pung_dp(&hand34[31..34], &capacity[31..34]);

    let make_pinfu_honors = |h7: &[i32]| -> Rows {
        let mut r = inf_rows();
        r.cost[0][0] = 0;
        for w in 0..4 {
            if w != seat_wind && w != round_wind && capacity[27 + w] >= 2 {
                r.cost[0][1] = r.cost[0][1].min((2 - h7[w]).max(0));
            }
        }
        r
    };
    base_pinfu[3] = make_pinfu_honors(&hand34[27..34]);

    let norm_comps = complements(&base_norm);
    let out_comps = complements(&base_out);
    let pinfu_comps = complements(&base_pinfu);
    let suited_comp = [
        combine(&base_norm[1], &base_norm[2]),
        combine(&base_norm[0], &base_norm[2]),
        combine(&base_norm[0], &base_norm[1]),
    ];
    let suited_all_base = combine(&base_norm[0], &suited_comp[0]);
    let tan_comp = [
        combine(&base_tan[1], &base_tan[2]),
        combine(&base_tan[0], &base_tan[2]),
        combine(&base_tan[0], &base_tan[1]),
    ];
    let pinfu_suited_all = combine(&combine(&base_pinfu[0], &base_pinfu[1]), &base_pinfu[2]);
    let suited_wind_comp = [
        combine(&suited_comp[0], &base_winds),
        combine(&suited_comp[1], &base_winds),
        combine(&suited_comp[2], &base_winds),
    ];

    let mut dup_other_comp = [inf_rows(); 4];
    if closed && num_sets >= 2 {
        for g in 0..4 {
            for s in 0..3 {
                if s == g {
                    continue;
                }
                let mut r0 = 4usize;
                let mut r1 = 4usize;
                for q in 0..4 {
                    if q != g && q != s {
                        if r0 == 4 {
                            r0 = q;
                        } else {
                            r1 = q;
                        }
                    }
                }
                let cand = combine(&base_dup[s], &combine(&base_norm[r0], &base_norm[r1]));
                for n in 0..=4 {
                    dup_other_comp[g].cost[n][0] =
                        dup_other_comp[g].cost[n][0].min(cand.cost[n][0]);
                    dup_other_comp[g].cost[n][1] =
                        dup_other_comp[g].cost[n][1].min(cand.cost[n][1]);
                }
            }
        }
    }

    let compute_yakuhai_honors = |h7: &[i32]| -> (Rows, i32) {
        if yakuhai_held {
            return (pung_dp(h7, &capacity[27..34]), 0);
        }
        let mut best_t: Option<usize> = None;
        for &tv in &yakuhai_targets {
            if capacity[tv] < 3 {
                continue;
            }
            if let Some(bt) = best_t {
                if h7[tv - 27] > h7[bt - 27] {
                    best_t = Some(tv);
                }
            } else {
                best_t = Some(tv);
            }
        }
        let Some(bt) = best_t else {
            return (inf_rows(), DIST_INF);
        };
        let idx = bt - 27;
        let out_missing = (3 - h7[idx]).max(0);
        let mut rh = [0i32; 7];
        let mut rc = [0i32; 7];
        rh.copy_from_slice(&h7[..7]);
        rc.copy_from_slice(&capacity[27..34]);
        rh[idx] = (rh[idx] - 3).max(0);
        rc[idx] = (rc[idx] - 3).max(0);
        (pung_dp(&rh, &rc), out_missing)
    };
    let (base_yaku_honors, base_yaku_missing) = compute_yakuhai_honors(&hand34[27..34]);
    let yaku_comp = [
        combine(&suited_comp[0], &base_yaku_honors),
        combine(&suited_comp[1], &base_yaku_honors),
        combine(&suited_comp[2], &base_yaku_honors),
    ];
    let free_y = if yakuhai_held {
        num_sets
    } else {
        num_sets.saturating_sub(1)
    };

    #[derive(Clone, Copy)]
    struct Route {
        need: [i32; 34],
        rem_hand: [i32; 34],
        rem_cap: [i32; 34],
        base_triple: [[i32; 3]; 4],
        other: [[i32; 3]; 4],
        missing: i32,
        free_sets: i32,
        valid: bool,
    }
    impl Default for Route {
        fn default() -> Self {
            Self {
                need: [0; 34],
                rem_hand: [0; 34],
                rem_cap: [0; 34],
                base_triple: [[DIST_INF; 3]; 4],
                other: [[DIST_INF; 3]; 4],
                missing: 0,
                free_sets: 0,
                valid: true,
            }
        }
    }

    let mut routes = [Route::default(); 19];
    for (r, rt) in routes.iter_mut().enumerate() {
        let mut done = 0i32;
        let triple = (7..16).contains(&r);
        for block in 0..3 {
            let start = if r < 7 {
                9 * block + r
            } else if triple {
                9 * block + (r - 7)
            } else {
                9 * (r - 16) + 3 * block
            };
            let matched = if triple {
                pung_target.contains(&(start as i32))
            } else {
                low.contains(&(start as i32))
            };
            if matched {
                done += 1;
            } else if triple {
                rt.need[start] += 3;
            } else {
                for off in 0..3 {
                    rt.need[start + off] += 1;
                }
            }
        }
        rt.free_sets = (num_sets as i32) - (3 - done);
        if rt.free_sets < 0 || rt.free_sets > 1 {
            rt.valid = false;
            continue;
        }
        for t in 0..34 {
            if rt.need[t] > capacity[t] {
                rt.valid = false;
                break;
            }
            rt.missing += (rt.need[t] - hand34[t]).max(0);
            rt.rem_hand[t] = (hand34[t] - rt.need[t]).max(0);
            rt.rem_cap[t] = capacity[t] - rt.need[t];
        }
        if !rt.valid {
            continue;
        }
        for s in 0..3 {
            rt.base_triple[s] = capped_suit_01_triple(
                &rt.rem_hand[9 * s..9 * s + 9],
                &rt.rem_cap[9 * s..9 * s + 9],
            );
        }
        rt.base_triple[3] = pung_pair_01_triple(&rt.rem_hand[27..34], &rt.rem_cap[27..34]);
        for g in 0..4 {
            let mut oth = [DIST_INF; 3];
            for s in 0..4 {
                if s == g {
                    continue;
                }
                for j in 0..3 {
                    oth[j] = oth[j].min(rt.base_triple[s][j]);
                }
                for p in 0..4 {
                    if p != g && p != s {
                        oth[2] = oth[2].min(rt.base_triple[s][0] + rt.base_triple[p][1]);
                    }
                }
            }
            rt.other[g] = oth;
        }
    }

    let mask_all = [true; 34];
    let mut mask_term = [false; 34];
    let mut mask_non_drg = [false; 34];
    let mut mask_non_wind = [false; 34];
    for t in 0..34 {
        mask_term[t] = is_terminal(t);
        mask_non_drg[t] = t < 31;
        mask_non_wind[t] = !(27..31).contains(&t);
    }

    let mut dragon_pungs = 0usize;
    let mut wind_pungs = 0usize;
    for t in 27..34 {
        if pung_tiles[t] {
            if t < 31 {
                wind_pungs += 1;
            } else {
                dragon_pungs += 1;
            }
        }
    }

    let mut honors_only_melds = true;
    let mut term_melds_ok = !chi_any;
    for t in 0..34 {
        if exposed[t] > 0 {
            if t < 27 {
                honors_only_melds = false;
            }
            if !is_terminal(t) {
                term_melds_ok = false;
            }
        }
    }

    let pair_cost_over = |h: &[i32; 34], mask: &[bool; 34]| -> i32 {
        let mut best = -1i32;
        for t in 0..34 {
            if mask[t] && capacity[t] >= 2 {
                best = best.max(h[t].min(2));
            }
        }
        if best >= 0 { 2 - best } else { DIST_INF }
    };

    let eval_lane = |tile: usize, delta: i32| -> [i32; NUM_DISTANCE_FAMILIES] {
        let mut out = [DIST_INF; NUM_DISTANCE_FAMILIES];
        let mut h = hand34;
        if delta != 0 {
            h[tile] += delta;
        }
        let g = if delta == 0 { 3 } else { group_of(tile) };

        let local_norm = if delta == 0 {
            base_norm[3]
        } else if g < 3 {
            suit_normal_dp(&h[9 * g..9 * g + 9], g)
        } else {
            pung_dp(&h[27..34], &capacity[27..34])
        };
        let local_winds = if delta == 0 || g < 3 || tile >= 31 {
            base_winds
        } else {
            pung_dp(&h[27..31], &capacity[27..31])
        };
        let local_dragons = if delta == 0 || tile < 31 {
            base_dragons
        } else {
            pung_dp(&h[31..34], &capacity[31..34])
        };

        // 0. Standard
        out[0] = complete(&local_norm, &norm_comps[g], num_sets);

        // 1. Chiitoi (capacity-aware: only tiles with capacity >= 2 can form a pair)
        if meld_count == 0 {
            let mut n_cap2 = 0i32;
            let mut k1 = 0i32;
            let mut k2 = 0i32;
            for t in 0..34 {
                if capacity[t] >= 2 {
                    n_cap2 += 1;
                    k1 += i32::from(h[t] >= 1);
                    k2 += i32::from(h[t] >= 2);
                }
            }
            if n_cap2 >= 7 {
                out[1] = 7 - k2.min(7) + (7 - k1).max(0);
            }
        }

        // 2. Tanyao
        if tanyao_allowed {
            if g < 3 {
                let local_tan = suit_tanyao_dp(&h[9 * g..9 * g + 9], g);
                out[2] = complete(&local_tan, &tan_comp[g], num_sets);
            } else {
                out[2] = complete(&base_tan[0], &tan_comp[0], num_sets);
            }
        }

        // 3. Yakuhai
        if yakuhai_held || num_sets > 0 {
            if g < 3 {
                if base_yaku_missing < DIST_INF {
                    out[3] = (base_yaku_missing + complete(&local_norm, &yaku_comp[g], free_y))
                        .min(DIST_INF);
                }
            } else {
                let (y_hon, y_miss) = if delta == 0 {
                    (base_yaku_honors, base_yaku_missing)
                } else {
                    compute_yakuhai_honors(&h[27..34])
                };
                if y_miss < DIST_INF {
                    out[3] = (y_miss + complete(&suited_all_base, &y_hon, free_y)).min(DIST_INF);
                }
            }
        }

        // 4. Pinfu
        if meld_count == 0 {
            if g < 3 {
                let local_pf = suit_seq_only_dp(&h[9 * g..9 * g + 9], g);
                out[4] = complete(&local_pf, &pinfu_comps[g], 4);
            } else {
                let pf_h = if delta == 0 {
                    base_pinfu[3]
                } else {
                    make_pinfu_honors(&h[27..34])
                };
                out[4] =
                    pinfu_suited_all.cost[4][1].min(pinfu_suited_all.cost[4][0] + pf_h.cost[0][1]);
            }
        }

        // 5. Honitsu & 6. Chinitsu
        {
            let hon_r = if g == 3 { &local_norm } else { &base_norm[3] };
            for s in 0..3 {
                let sr = if g == s { &local_norm } else { &base_norm[s] };
                if flush_allowed[s] {
                    out[5] = out[5].min(complete(sr, hon_r, num_sets));
                }
                if pure_flush_allowed[s] {
                    out[6] = out[6].min(sr.cost[num_sets][1]);
                }
            }
        }

        let pure_cost = pung_pair_cost_masked(&h, &capacity, &mask_all, num_sets);

        // 7. Toitoi
        if toitoi_allowed {
            out[7] = pure_cost;
        }

        // 8. Outside (Chanta / Junchan / Honroutou)
        if outside_allowed {
            let local_out = if g < 3 {
                capped_outside_suit_dp(&h[9 * g..9 * g + 9], &capacity[9 * g..9 * g + 9])
            } else {
                local_norm
            };
            out[8] = complete(&local_out, &out_comps[g], num_sets);
        }

        // 9. Ittsu, 10. Sanshoku doujun, 11. Sanshoku doukou
        for (r, rt) in routes.iter().enumerate() {
            if !rt.valid {
                continue;
            }
            let mut missing = rt.missing;
            let mut loc = rt.base_triple[g];
            if delta != 0 {
                let need = rt.need[tile];
                missing += (need - h[tile]).max(0) - (need - hand34[tile]).max(0);
                if g < 3 {
                    let mut rh = [0i32; 9];
                    rh.copy_from_slice(&rt.rem_hand[9 * g..9 * g + 9]);
                    rh[tile - 9 * g] = (h[tile] - need).max(0);
                    loc = capped_suit_01_triple(&rh, &rt.rem_cap[9 * g..9 * g + 9]);
                } else {
                    let mut rh = [0i32; 7];
                    rh.copy_from_slice(&rt.rem_hand[27..34]);
                    rh[tile - 27] = (h[tile] - need).max(0);
                    loc = pung_pair_01_triple(&rh, &rt.rem_cap[27..34]);
                }
            }
            let oth = rt.other[g];
            let tail = if rt.free_sets == 0 {
                loc[0].min(oth[0])
            } else {
                loc[2].min(oth[2]).min(loc[0] + oth[1]).min(loc[1] + oth[0])
            };
            let cost = (missing + tail).min(DIST_INF);
            let fam = if r < 7 {
                10
            } else if r < 16 {
                11
            } else {
                9
            };
            out[fam] = out[fam].min(cost);
        }

        // 12. Peikou (Iipeikou / Ryanpeikou)
        if closed && num_sets >= 2 {
            let mut best_pk = complete(&local_norm, &dup_other_comp[g], num_sets);
            if g < 3 {
                let local_dup = suit_dup_dp(&h[9 * g..9 * g + 9], g);
                best_pk = best_pk.min(complete(&local_dup, &norm_comps[g], num_sets));
            }
            out[12] = best_pk;
        }

        // 13. Sanankou
        {
            let mut best_sa = DIST_INF;
            if num_sets + closed_kan_count >= 3 {
                best_sa = best_sa.min(pure_cost);
            }
            if closed && num_sets >= 1 && (num_sets - 1 + closed_kan_count) >= 3 {
                let k_rem = num_sets - 1;
                for s in 0..3 {
                    for start in 0..7 {
                        let t0 = 9 * s + start;
                        if capacity[t0] < 1 || capacity[t0 + 1] < 1 || capacity[t0 + 2] < 1 {
                            continue;
                        }
                        let miss = i32::from(h[t0] == 0)
                            + i32::from(h[t0 + 1] == 0)
                            + i32::from(h[t0 + 2] == 0);
                        let mut rem_h = h;
                        let mut rem_c = capacity;
                        for off in 0..3 {
                            rem_h[t0 + off] = (rem_h[t0 + off] - 1).max(0);
                            rem_c[t0 + off] -= 1;
                        }
                        let rem_cost = pung_pair_cost_masked(&rem_h, &rem_c, &mask_all, k_rem);
                        best_sa = best_sa.min((miss + rem_cost).min(DIST_INF));
                    }
                }
            }
            out[13] = best_sa;
        }

        // 14. Shousangen
        {
            let need_drg_pungs = 2isize - (dragon_pungs as isize);
            let free_s = (num_sets as isize) - need_drg_pungs;
            if dragon_pungs <= 2 && free_s >= 0 {
                let free_su = free_s as usize;
                let mut pn = [0i32; 3];
                let mut prn = [0i32; 3];
                let mut sum_pn = 0i32;
                for d in 0..3 {
                    let dt = 31 + d;
                    pn[d] = if pung_tiles[dt] {
                        0
                    } else if capacity[dt] >= 3 {
                        (3 - h[dt]).max(0)
                    } else {
                        DIST_INF
                    };
                    prn[d] = if pung_tiles[dt] || capacity[dt] < 2 {
                        DIST_INF
                    } else {
                        (2 - h[dt]).max(0)
                    };
                    sum_pn += pn[d];
                }
                let mut d_cost = DIST_INF;
                for d in 0..3 {
                    d_cost = d_cost.min(sum_pn - pn[d] + prn[d]);
                }
                if d_cost < DIST_INF {
                    let mut r_cost = DIST_INF;
                    for take in 0..=free_su {
                        let c = if g < 3 {
                            local_norm.cost[take][0] + suited_wind_comp[g].cost[free_su - take][0]
                        } else {
                            suited_all_base.cost[take][0] + local_winds.cost[free_su - take][0]
                        };
                        r_cost = r_cost.min(c);
                    }
                    out[14] = (d_cost + r_cost).min(DIST_INF);
                }
            }
        }

        // 15. Unified `$S_3$`-Equivariant Yakuman (8 structural yakuman; Ryuuiisou deliberately omitted!).
        {
            let mut yk = DIST_INF;

            // 15.1 Kokushi musou
            if meld_count == 0 {
                let mut cap_all_1 = true;
                let mut cap_any_2 = false;
                let mut ok = 0i32;
                let mut op = 0i32;
                for t in 0..34 {
                    if is_orphan(t) {
                        cap_all_1 &= capacity[t] >= 1;
                        cap_any_2 |= capacity[t] >= 2;
                        ok += i32::from(h[t] > 0);
                        if capacity[t] >= 2 {
                            op += i32::from(h[t] >= 2);
                        }
                    }
                }
                if cap_all_1 && cap_any_2 {
                    yk = yk.min(14 - ok - i32::from(op > 0));
                }
            }

            // 15.2 Suuankou
            if closed {
                yk = yk.min(pure_cost);
            }

            // 15.3 Daisangen
            {
                let free_d = (num_sets as isize) - (3 - dragon_pungs as isize);
                if free_d == 0 || free_d == 1 {
                    let mut drg_miss = 0i32;
                    let mut drg_ok = true;
                    for d in 0..3 {
                        let dt = 31 + d;
                        if !pung_tiles[dt] {
                            if capacity[dt] < 3 {
                                drg_ok = false;
                                break;
                            }
                            drg_miss += (3 - h[dt]).max(0);
                        }
                    }
                    if drg_ok {
                        if free_d == 0 {
                            yk = yk.min(drg_miss + pair_cost_over(&h, &mask_non_drg));
                        } else {
                            let rest1 = if g < 3 {
                                complete(&local_norm, &suited_wind_comp[g], 1)
                            } else {
                                complete(&suited_all_base, &local_winds, 1)
                            };
                            yk = yk.min(drg_miss + rest1);
                        }
                    }
                }
            }

            // 15.4 Suushiihou (Daisuushii & Shousuushii)
            {
                let mut wpn = [0i32; 4];
                let mut wprn = [0i32; 4];
                let mut sum_wpn = 0i32;
                for w in 0..4 {
                    let wt = 27 + w;
                    wpn[w] = if pung_tiles[wt] {
                        0
                    } else if capacity[wt] >= 3 {
                        (3 - h[wt]).max(0)
                    } else {
                        DIST_INF
                    };
                    wprn[w] = if pung_tiles[wt] || capacity[wt] < 2 {
                        DIST_INF
                    } else {
                        (2 - h[wt]).max(0)
                    };
                    sum_wpn += wpn[w];
                }
                if (num_sets as isize) - (4 - wind_pungs as isize) == 0 && sum_wpn < DIST_INF {
                    yk = yk.min(sum_wpn + pair_cost_over(&h, &mask_non_wind));
                }
                let free_sw = (num_sets as isize) - (3 - wind_pungs as isize);
                if wind_pungs <= 3 && (free_sw == 0 || free_sw == 1) {
                    let mut small_w = DIST_INF;
                    for w in 0..4 {
                        small_w = small_w.min(sum_wpn - wpn[w] + wprn[w]);
                    }
                    if small_w < DIST_INF {
                        if free_sw == 0 {
                            yk = yk.min(small_w);
                        } else {
                            let mut non_w_1 = local_dragons.cost[1][0];
                            for s in 0..3 {
                                let sr = if g == s { &local_norm } else { &base_norm[s] };
                                non_w_1 = non_w_1.min(sr.cost[1][0]);
                            }
                            yk = yk.min(small_w + non_w_1);
                        }
                    }
                }
            }

            // 15.5 Tsuuiisou (standard + 7 honor pairs)
            if honors_only_melds {
                yk = yk.min(pung_pair_cost(&h[27..34], &capacity[27..34], num_sets));
                if meld_count == 0 && (27..34).all(|t| capacity[t] >= 2) {
                    let mut h7p = 0i32;
                    for t in 27..34 {
                        h7p += (2 - h[t]).max(0);
                    }
                    yk = yk.min(h7p);
                }
            }

            // 15.6 Chinroutou
            if term_melds_ok {
                yk = yk.min(pung_pair_cost_masked(&h, &capacity, &mask_term, num_sets));
            }

            // (15.7 Ryuuiisou intentionally omitted for strict `$S_3$` suit equivariance!)

            // 15.8 Chuuren poutou
            if meld_count == 0 {
                for s in 0..3 {
                    let gc = if delta != 0 && g == s {
                        gates_cost_suit(&h[9 * s..9 * s + 9], &capacity[9 * s..9 * s + 9])
                    } else {
                        base_gates[s]
                    };
                    yk = yk.min(gc);
                }
            }

            // 15.9 Suukantsu (no chi)
            if !chi_any {
                let mut kakan_miss = 0i32;
                let mut kakan_ok = true;
                for m in 0..meld_count {
                    if pon_mask[m] {
                        if capacity[pon_target[m]] < 1 {
                            kakan_ok = false;
                            break;
                        }
                        kakan_miss += (1 - h[pon_target[m]]).max(0);
                    }
                }
                if kakan_ok {
                    let ns = num_sets as i32;
                    let mut n4 = 0i32;
                    let mut n2_non4 = 0i32;
                    let mut best_pair_non4 = -1i32;
                    let mut qc1 = 0i32;
                    let mut qc2 = 0i32;
                    let mut qc3 = 0i32;
                    let mut qc4 = 0i32;
                    for t in 0..34 {
                        if capacity[t] == 4 {
                            n4 += 1;
                            qc1 += i32::from(h[t] >= 1);
                            qc2 += i32::from(h[t] >= 2);
                            qc3 += i32::from(h[t] >= 3);
                            qc4 += i32::from(h[t] >= 4);
                        } else if capacity[t] >= 2 && !pung_tiles[t] {
                            n2_non4 += 1;
                            best_pair_non4 = best_pair_non4.max(h[t].min(2));
                        }
                    }
                    if n4 >= ns {
                        let quad_sav = qc1.min(ns) + qc2.min(ns) + qc3.min(ns) + qc4.min(ns);
                        let pair4 = if n4 > ns {
                            i32::from(qc1 > ns) + i32::from(qc2 > ns)
                        } else {
                            -1
                        };
                        let pair_other = if n2_non4 > 0 { best_pair_non4 } else { -1 };
                        let q_pair_sav = pair4.max(pair_other);
                        if q_pair_sav >= 0 {
                            yk = yk.min(kakan_miss + 4 * ns + 2 - quad_sav - q_pair_sav);
                        }
                    }
                }
            }

            out[15] = yk.min(DIST_INF);
        }

        for v in &mut out {
            *v = (*v).min(DIST_INF);
        }
        out
    };

    let encode_cat = |v: i32| -> i8 {
        if v >= DIST_INF {
            DISTANCE_UNREACHABLE
        } else {
            (kind * 9 + v.min(8)) as i8
        }
    };

    let mut out = PrivateDistanceResult::default();
    let seat_raw = eval_lane(0, 0);
    for f in 0..NUM_DISTANCE_FAMILIES {
        out.seat_yaku[f] = encode_cat(seat_raw[f]);
    }

    let delta = if kind != 0 { -1 } else { 1 };
    for t in 0..34 {
        let possible = if kind != 0 {
            hand34[t] > 0
        } else {
            hand34[t] + blocked[t] < 4
        };
        if !possible {
            out.tile_struct[t] = [DISTANCE_ABSENT; NUM_DISTANCE_FAMILIES];
            continue;
        }
        let tile_raw = eval_lane(t, delta);
        for f in 0..NUM_DISTANCE_FAMILIES {
            out.tile_struct[t][f] = encode_cat(tile_raw[f]);
        }
    }

    out.waits_current = compute_wait_mask_capped(&hand34, &blocked);
    for t in 0..34 {
        if hand34[t] > 0 {
            let mut cand = hand34;
            cand[t] -= 1;
            out.waits_after_discard[t] = compute_wait_mask_capped(&cand, &blocked);
        } else {
            out.waits_after_discard[t] = out.waits_current;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tile::{HandCounts, Tile34};

    #[test]
    fn test_16_family_dp_s3_equivariance_even_on_all_green_tiles() {
        // Construct a green-heavy hand `2233446688s + 66z + 2s` (1-away from Ryuuiisou in Souzu!)
        // and its Manzu-swapped counterpart `2233446688m + 66z + 2m`.
        // Because Ryuuiisou is omitted from the 16-family observation DP while retained in `yaku.rs`,
        // `seat_yaku` MUST be 100% identical and `tile_struct` MUST commute strictly with Manzu <-> Souzu!
        let h_sou = HandCounts::from_tenhou_str("22233446688s66z").unwrap();
        let h_man = HandCounts::from_tenhou_str("22233446688m66z").unwrap();

        let d_sou = compute_private_distances_meld_only(&h_sou.counts, &[], 0, 0);
        let d_man = compute_private_distances_meld_only(&h_man.counts, &[], 0, 0);

        assert_eq!(
            d_sou.seat_yaku, d_man.seat_yaku,
            "seat_yaku[0..16] must be 100% S_3 suit-invariant even on green hands!"
        );
        for r in 0..9 {
            assert_eq!(d_sou.tile_struct[18 + r], d_man.tile_struct[r]);
            assert_eq!(d_sou.tile_struct[r], d_man.tile_struct[18 + r]);
            assert_eq!(d_sou.tile_struct[9 + r], d_man.tile_struct[9 + r]);
        }
        for h in 27..34 {
            assert_eq!(d_sou.tile_struct[h], d_man.tile_struct[h]);
        }

        // Also verify public dead-tile capacity awareness:
        // If 2 copies of `7z` (Chun) are dead in rivers (`dead_outside_hand[33] = 2 -> capacity = 2 < 3`),
        // Daisangen (`15.3`) and Chun Yakuhai become impossible if Chun is needed as a triplet!
        let h_drg = HandCounts::from_tenhou_str("123m456p5556667z").unwrap();
        let mut dead = [0u8; 34];
        let d_alive = compute_private_distances_public_capped(&h_drg.counts, &[], &dead, 1, 0);
        dead[Tile34::C.index()] = 2; // only 1 Chun left in wall -> max Chun count is 1+1=2 < 3!
        let d_dead = compute_private_distances_public_capped(&h_drg.counts, &[], &dead, 1, 0);
        // With Chun alive, Daisangen needs 2 Chuns + 1 non-dragon pair tile = 3 missing (`kind=0 -> cat=3`);
        // with 2 Chuns dead, Daisangen is unreachable (only Suuankou = 5 missing remains)!
        assert_eq!(d_alive.seat_yaku[15], 3);
        assert!(d_dead.seat_yaku[15] > d_alive.seat_yaku[15]);
        // While Shousangen (123m + 456p + 555z + 666z + 77z pair!) only needs 2 Chuns (`capacity == 2`), so Shousangen stays 1 missing!
        assert_eq!(d_alive.seat_yaku[14], 1);
        assert_eq!(d_dead.seat_yaku[14], 1);
    }
}
