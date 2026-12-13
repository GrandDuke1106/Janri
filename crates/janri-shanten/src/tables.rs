//! Separable min-plus base-5 lookup tables for Riichi Mahjong shanten & waits.
//!
//! For any tile group (9-tile suit or 7-tile honor) and `(m, p)` (`m in 0..=4` mentsu, `p in 0..=1` pair),
//! stores the exact minimum missing tiles `min_{T in W_{m,p}} sum_j max(0, T_j - H_j)` subject to `T_j <= 4`.

use std::sync::OnceLock;

pub const SUIT_STATES: usize = 1_953_125; // 5^9
pub const HONOR_STATES: usize = 78_125; // 5^7
pub const INF_COST: u8 = 30;

pub const POW5: [usize; 10] = [
    1, 5, 25, 125, 625, 3_125, 15_625, 78_125, 390_625, 1_953_125,
];

/// Precomputed group distance tables.
pub struct ShantenTables {
    pub suit: Box<[[u8; 10]]>,
    pub honor: Box<[[u8; 10]]>,
}

static TABLES: OnceLock<ShantenTables> = OnceLock::new();

/// Access the global precomputed lookup tables (initialized once in ~15 ms).
#[inline]
pub fn tables() -> &'static ShantenTables {
    TABLES.get_or_init(build_tables)
}

#[inline]
pub fn encode_base5(counts: &[u8]) -> usize {
    let mut idx = 0usize;
    for (i, &c) in counts.iter().enumerate() {
        debug_assert!(c <= 4);
        idx += (c as usize) * POW5[i];
    }
    idx
}

fn build_tables() -> ShantenTables {
    let mut suit = vec![[INF_COST; 10]; SUIT_STATES].into_boxed_slice();
    let mut honor = vec![[INF_COST; 10]; HONOR_STATES].into_boxed_slice();

    // Seed all valid suit target configurations (9 koutsu + 7 shuntsu = 16 mentsu types).
    let mut counts9 = [0u8; 9];
    seed_suit_mentsu(&mut suit, &mut counts9, 0, 0);

    // Seed all valid honor target configurations (7 koutsu types only, no shuntsu).
    let mut counts7 = [0u8; 7];
    seed_honor_mentsu(&mut honor, &mut counts7, 0, 0);

    // Exact separable 1D min-plus transform across each coordinate:
    // psi(h) = min_t (phi(t) + max(0, t - h))
    separable_min_plus_transform(&mut suit, 9);
    separable_min_plus_transform(&mut honor, 7);

    ShantenTables { suit, honor }
}

fn seed_suit_mentsu(table: &mut [[u8; 10]], counts: &mut [u8; 9], start_kind: usize, m: usize) {
    // Record without pair
    let base_idx = encode_base5(counts);
    table[base_idx][m * 2] = 0;

    // Record with each valid pair
    for j in 0..9 {
        if counts[j] + 2 <= 4 {
            table[base_idx + 2 * POW5[j]][m * 2 + 1] = 0;
        }
    }

    if m == 4 {
        return;
    }

    // 16 mentsu types: 0..9 = koutsu(0..9), 9..16 = shuntsu(0..7)
    for kind in start_kind..16 {
        if kind < 9 {
            if counts[kind] + 3 <= 4 {
                counts[kind] += 3;
                seed_suit_mentsu(table, counts, kind, m + 1);
                counts[kind] -= 3;
            }
        } else {
            let s = kind - 9;
            if counts[s] < 4 && counts[s + 1] < 4 && counts[s + 2] < 4 {
                counts[s] += 1;
                counts[s + 1] += 1;
                counts[s + 2] += 1;
                seed_suit_mentsu(table, counts, kind, m + 1);
                counts[s] -= 1;
                counts[s + 1] -= 1;
                counts[s + 2] -= 1;
            }
        }
    }
}

fn seed_honor_mentsu(table: &mut [[u8; 10]], counts: &mut [u8; 7], start_tile: usize, m: usize) {
    let base_idx = encode_base5(counts);
    table[base_idx][m * 2] = 0;

    for j in 0..7 {
        if counts[j] + 2 <= 4 {
            table[base_idx + 2 * POW5[j]][m * 2 + 1] = 0;
        }
    }

    if m == 4 {
        return;
    }

    for t in start_tile..7 {
        if counts[t] + 3 <= 4 {
            counts[t] += 3;
            seed_honor_mentsu(table, counts, t, m + 1);
            counts[t] -= 3;
        }
    }
}

#[allow(clippy::needless_range_loop)]
fn separable_min_plus_transform(table: &mut [[u8; 10]], dims: usize) {
    let total = table.len();
    for &stride in POW5.iter().take(dims) {
        let block = stride * 5;
        let mut base = 0usize;
        while base < total {
            for rem in 0..stride {
                let i0 = base + rem;
                let i1 = i0 + stride;
                let i2 = i1 + stride;
                let i3 = i2 + stride;
                let i4 = i3 + stride;

                // Upward 0-cost sweep: P(h) = min_{t <= h} phi(t)
                for k in 0..10 {
                    if table[i0][k] < table[i1][k] {
                        table[i1][k] = table[i0][k];
                    }
                    if table[i1][k] < table[i2][k] {
                        table[i2][k] = table[i1][k];
                    }
                    if table[i2][k] < table[i3][k] {
                        table[i3][k] = table[i2][k];
                    }
                    if table[i3][k] < table[i4][k] {
                        table[i4][k] = table[i3][k];
                    }
                }

                // Downward +1-cost sweep: psi(h) = min_{u >= h} (P(u) + u - h)
                for k in 0..10 {
                    let c3 = table[i4][k].saturating_add(1);
                    if c3 < table[i3][k] {
                        table[i3][k] = c3;
                    }
                    let c2 = table[i3][k].saturating_add(1);
                    if c2 < table[i2][k] {
                        table[i2][k] = c2;
                    }
                    let c1 = table[i2][k].saturating_add(1);
                    if c1 < table[i1][k] {
                        table[i1][k] = c1;
                    }
                    let c0 = table[i1][k].saturating_add(1);
                    if c0 < table[i0][k] {
                        table[i0][k] = c0;
                    }
                }
            }
            base += block;
        }
    }
}
