//! Domain-specific `35×35` Mahjong structural graph relation matrix for `QK-RMSNorm` Tile-Graph Attention,
//! plus `Janri v2` $S_3$-invariant signed rank-difference (`Δr = r_a - r_b ∈ [-8..=+8]`) relation tables
//! for `EventHistory` Causal Self-Attention (`22` buckets) and Gated Cross-Attention (`24` buckets).
//!
//! Strictly invariant under any suit permutation `σ ∈ S_3` over `{Manzu, Pinzu, Souzu}`.

use janri_obs::{HL_GAUSS_BINS, NUM_SEQ_TOKENS, NUM_TILE_TOKENS};

pub const NUM_GRAPH_RELATIONS: usize = 11;

/// Number of $S_3$-invariant pairwise event-event relation buckets (`0..=16`: signed same-suit `Δr = r_i - r_j ∈ [-8, +8]`,
/// `17`: Sanshoku cross-suit same number, `18`: cross-suit diff number, `19`: same honor, `20`: peer honor, `21`: suited<->honor).
pub const NUM_EVENT_SELF_RELATIONS: usize = 22;

/// Number of $S_3$-invariant `(Query Token 0..35, Event Tile 0..34)` cross-attention relation buckets
/// (`0..=20`: same as self-relations, `21`: Global<-Suited, `22`: Global<-Honor, `23`: Suited<->Honor).
pub const NUM_EVENT_CROSS_RELATIONS: usize = 24;

/// HL-Gauss single-kyoku net score delta support bounds (`[-32_000, +32_000]`, 51 bins, step = `1280.0`, `σ = 960.0`).
pub const HL_GAUSS_MIN_PTS: f32 = -32_000.0;
pub const HL_GAUSS_MAX_PTS: f32 = 32_000.0;
pub const HL_GAUSS_STEP_PTS: f32 = 1_280.0;
pub const HL_GAUSS_SIGMA_PTS: f32 = 960.0;

/// Relation bucket IDs (`0..11`) for the `35×35` backbone tile-graph attention.
pub const GRAPH_REL_MATRIX: [[u8; NUM_SEQ_TOKENS]; NUM_SEQ_TOKENS] = build_graph_rel_matrix();

/// Precomputed `[34][34]` $S_3$-invariant directed relation table for `EventHistory` Causal Self-Attention.
pub const EVENT_SELF_REL_MATRIX: [[u8; NUM_TILE_TOKENS]; NUM_TILE_TOKENS] =
    build_event_self_rel_matrix();

/// Precomputed `[35][34]` $S_3$-invariant directed relation table for `35 <- L` Gated Cross-Attention.
pub const EVENT_CROSS_REL_MATRIX: [[u8; NUM_TILE_TOKENS]; NUM_SEQ_TOKENS] =
    build_event_cross_rel_matrix();

const fn build_graph_rel_matrix() -> [[u8; NUM_SEQ_TOKENS]; NUM_SEQ_TOKENS] {
    let mut m = [[10u8; NUM_SEQ_TOKENS]; NUM_SEQ_TOKENS];
    let mut i = 0usize;
    while i < NUM_SEQ_TOKENS {
        let mut j = 0usize;
        while j < NUM_SEQ_TOKENS {
            m[i][j] = if i == 34 && j == 34 {
                1
            } else if i < 34 && j == 34 {
                2
            } else if i == 34 && j < 34 {
                3
            } else if i == j {
                0
            } else if i < 27 && j < 27 {
                let si = i / 9;
                let sj = j / 9;
                let ri = i % 9;
                let rj = j % 9;
                if si == sj {
                    let diff = ri.abs_diff(rj);
                    match diff {
                        1 => 4,
                        2 => 5,
                        3 => 6,
                        _ => 7,
                    }
                } else if ri == rj {
                    8
                } else {
                    10
                }
            } else if i >= 27 && j >= 27 {
                9
            } else {
                10
            };
            j += 1;
        }
        i += 1;
    }
    m
}

#[inline]
pub const fn event_self_rel_id(ti: usize, tj: usize) -> u8 {
    if ti < 27 && tj < 27 {
        let si = ti / 9;
        let sj = tj / 9;
        let ri = ti % 9;
        let rj = tj % 9;
        if si == sj {
            // Signed rank difference `ri - rj` in `-8..=+8` mapped to `0..=16`!
            ((ri as i32) - (rj as i32) + 8) as u8
        } else if ri == rj {
            17
        } else {
            18
        }
    } else if ti >= 27 && ti < 34 && tj >= 27 && tj < 34 {
        if ti == tj { 19 } else { 20 }
    } else {
        21
    }
}

#[inline]
pub const fn event_cross_rel_id(q_tok: usize, t_ev: usize) -> u8 {
    if q_tok == 34 {
        if t_ev < 27 { 21 } else { 22 }
    } else if q_tok < 27 && t_ev < 27 {
        let sq = q_tok / 9;
        let se = t_ev / 9;
        let rq = q_tok % 9;
        let re = t_ev % 9;
        if sq == se {
            ((rq as i32) - (re as i32) + 8) as u8
        } else if rq == re {
            17
        } else {
            18
        }
    } else if q_tok >= 27 && q_tok < 34 && t_ev >= 27 && t_ev < 34 {
        if q_tok == t_ev { 19 } else { 20 }
    } else {
        23
    }
}

const fn build_event_self_rel_matrix() -> [[u8; NUM_TILE_TOKENS]; NUM_TILE_TOKENS] {
    let mut m = [[21u8; NUM_TILE_TOKENS]; NUM_TILE_TOKENS];
    let mut i = 0usize;
    while i < NUM_TILE_TOKENS {
        let mut j = 0usize;
        while j < NUM_TILE_TOKENS {
            m[i][j] = event_self_rel_id(i, j);
            j += 1;
        }
        i += 1;
    }
    m
}

const fn build_event_cross_rel_matrix() -> [[u8; NUM_TILE_TOKENS]; NUM_SEQ_TOKENS] {
    let mut m = [[23u8; NUM_TILE_TOKENS]; NUM_SEQ_TOKENS];
    let mut q = 0usize;
    while q < NUM_SEQ_TOKENS {
        let mut j = 0usize;
        while j < NUM_TILE_TOKENS {
            m[q][j] = event_cross_rel_id(q, j);
            j += 1;
        }
        q += 1;
    }
    m
}

/// Suit-equivariant tile role index (`0..16`):
/// - `0..9`: Numbered tile rank `0..9` (`1..=9`, shared identically across Manzu, Pinzu, Souzu!)
/// - `9..16`: Honors `E, S, W, N, P, F, C` (`27..34` -> `9..16`).
#[inline]
pub const fn tile_role_index(tile_idx: usize) -> usize {
    if tile_idx < 27 {
        tile_idx % 9
    } else if tile_idx < 34 {
        9 + (tile_idx - 27)
    } else {
        0
    }
}

/// Number of unique `$S_3$`-invariant entity identity embeddings in `Janri v2` FTT (`9` suited ranks + `7` honors + `4` relative seats + `1` global register = `21`).
pub const NUM_V2_KEY_ROLES: usize = 21;

/// Canonical mapping from `K = 39` FTT entity index (`0..39`) to shared `$S_3$`-invariant key role (`0..21`).
pub const V2_KEY_ROLE_INDEX: [usize; 39] = build_v2_key_role_index();

const fn build_v2_key_role_index() -> [usize; 39] {
    let mut m = [0usize; 39];
    let mut k = 0usize;
    while k < 39 {
        m[k] = if k < 27 {
            k % 9
        } else if k < 34 {
            9 + (k - 27)
        } else if k < 38 {
            16 + (k - 34)
        } else {
            20
        };
        k += 1;
    }
    m
}

/// Number of `$S_3$`-invariant directed spatial relation buckets across `39 × 39` FTT entities (`0..70`).
pub const NUM_V2_SPATIAL_RELATIONS: usize = 70;

/// Precomputed `[39][39]` `$S_3$`-invariant directed relation matrix for `Janri v2` FTT & `Q_oracle` spatial attention:
/// - `0..=16`: same-suit directed rank difference `(rj - ri + 8)` (`-8..=+8`, `8` = self)
/// - `17`: cross-suit same-rank (Sanshoku!)
/// - `18`: cross-suit different-rank
/// - `19`: same honor (`i == j` in `27..34`)
/// - `20`: distinct wind-to-wind (`27..31`)
/// - `21`: distinct dragon-to-dragon (`31..34`)
/// - `22`: wind <-> dragon
/// - `23`: suited -> honor, `24`: honor -> suited
/// - `25..29`: suited -> seat `0..4`, `29..33`: seat `0..4` -> suited
/// - `33..37`: honor -> seat `0..4`, `37..41`: seat `0..4` -> honor
/// - `41..57`: seat `0..4` -> seat `0..4` (`4 * s_i + s_j`)
/// - `57`: suited -> register, `58`: register -> suited
/// - `59`: honor -> register, `60`: register -> honor
/// - `61..65`: seat `0..4` -> register, `65..69`: register -> seat `0..4`
/// - `69`: register -> register (`38 == 38`).
pub const V2_SPATIAL_REL_MATRIX: [[u8; 39]; 39] = build_v2_spatial_rel_matrix();

#[inline]
pub const fn v2_spatial_rel_id(i: usize, j: usize) -> u8 {
    if i < 27 && j < 27 {
        let si = i / 9;
        let sj = j / 9;
        let ri = i % 9;
        let rj = j % 9;
        if si == sj {
            ((rj as i32) - (ri as i32) + 8) as u8
        } else if ri == rj {
            17
        } else {
            18
        }
    } else if i >= 27 && i < 34 && j >= 27 && j < 34 {
        if i == j {
            19
        } else if i < 31 && j < 31 {
            20
        } else if i >= 31 && j >= 31 {
            21
        } else {
            22
        }
    } else if i < 27 && j >= 27 && j < 34 {
        23
    } else if i >= 27 && i < 34 && j < 27 {
        24
    } else if i < 27 && j >= 34 && j < 38 {
        (25 + (j - 34)) as u8
    } else if i >= 34 && i < 38 && j < 27 {
        (29 + (i - 34)) as u8
    } else if i >= 27 && i < 34 && j >= 34 && j < 38 {
        (33 + (j - 34)) as u8
    } else if i >= 34 && i < 38 && j >= 27 && j < 34 {
        (37 + (i - 34)) as u8
    } else if i >= 34 && i < 38 && j >= 34 && j < 38 {
        (41 + (i - 34) * 4 + (j - 34)) as u8
    } else if i < 27 && j == 38 {
        57
    } else if i == 38 && j < 27 {
        58
    } else if i >= 27 && i < 34 && j == 38 {
        59
    } else if i == 38 && j >= 27 && j < 34 {
        60
    } else if i >= 34 && i < 38 && j == 38 {
        (61 + (i - 34)) as u8
    } else if i == 38 && j >= 34 && j < 38 {
        (65 + (j - 34)) as u8
    } else {
        69
    }
}

const fn build_v2_spatial_rel_matrix() -> [[u8; 39]; 39] {
    let mut m = [[69u8; 39]; 39];
    let mut i = 0usize;
    while i < 39 {
        let mut j = 0usize;
        while j < 39 {
            m[i][j] = v2_spatial_rel_id(i, j);
            j += 1;
        }
        i += 1;
    }
    m
}

/// Center value (in points) of `HL-Gauss` bin `k in 0..51`.
#[inline]
pub const fn hl_gauss_bin_center(k: usize) -> f32 {
    HL_GAUSS_MIN_PTS + (k as f32) * HL_GAUSS_STEP_PTS
}

/// Fast Abramowitz-Stegun `erf(x)` (`max error < 1.5e-7`) for pure-Rust `HL-Gauss` target probabilities.
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_72 + t * (1.421_413_8 + t * (-1.453_152_1 + t * 1.061_405_4))));
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Compute exact normalized 51-bin `HL-Gauss` smoothed target distribution over `[-32_000, +32_000]`.
pub fn compute_hl_gauss_target(delta_points: f32) -> [f32; HL_GAUSS_BINS] {
    let mu = delta_points.clamp(HL_GAUSS_MIN_PTS, HL_GAUSS_MAX_PTS);
    let inv_sqrt2_sigma = 1.0 / (std::f32::consts::SQRT_2 * HL_GAUSS_SIGMA_PTS);
    let mut probs = [0.0f32; HL_GAUSS_BINS];
    let mut prev_cdf = 0.0f32;
    for (k, slot) in probs.iter_mut().enumerate() {
        let next_cdf = if k + 1 == HL_GAUSS_BINS {
            1.0f32
        } else {
            let edge = HL_GAUSS_MIN_PTS + ((k as f32) + 0.5) * HL_GAUSS_STEP_PTS;
            0.5 * (1.0 + erf_approx((edge - mu) * inv_sqrt2_sigma))
        };
        *slot = (next_cdf - prev_cdf).max(0.0);
        prev_cdf = next_cdf;
    }
    probs
}
