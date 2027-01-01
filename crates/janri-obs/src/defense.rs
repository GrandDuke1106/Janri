//! Defensive geometry calculators: Genbutsu (100% safe tiles), Suji safety scores, and Kabe wall barriers.

use janri_core::{DecisionPhase, KyokuState};

/// Compute the 34-bit **100% Genbutsu (现物)** safety mask against `target_seat`.
/// Includes:
/// 1. Every tile ever discarded by `target_seat` (`furiten.discarded_mask`);
/// 2. If `target_seat` is in Riichi: every tile discarded by any player *after* `target_seat`'s
///    riichi declaration discard (excluding any currently open unresolved `DecisionPhase::Claim` tile).
pub fn compute_genbutsu_mask(kyoku: &KyokuState, target_seat: u8) -> u64 {
    let p_cnt = kyoku.rules.active_players();
    if (target_seat as usize) >= p_cnt {
        return 0;
    }
    let tp = &kyoku.players[target_seat as usize];
    let mut safe_mask = tp.furiten.discarded_mask;

    if (tp.is_riichi || tp.reach_declared)
        && let Some(riichi_d) = tp.discards.iter().find(|d| d.is_riichi_declare)
    {
        let pending_claim_discard = match kyoku.phase {
            DecisionPhase::Claim {
                discarder,
                is_kakan: false,
                is_ankan: false,
                is_kita: false,
                ..
            } => kyoku.players[discarder as usize]
                .discards
                .last()
                .map(|d| (discarder as usize, d.turn_idx)),
            _ => None,
        };
        let pending_claim_kita = match kyoku.phase {
            DecisionPhase::Claim {
                discarder,
                is_kita: true,
                ..
            } => kyoku.players[discarder as usize]
                .kita_turns
                .last()
                .map(|&kt| (discarder as usize, kt)),
            _ => None,
        };

        let riichi_turn = riichi_d.turn_idx;
        for (s, pl) in kyoku.players.iter().take(p_cnt).enumerate() {
            if s != target_seat as usize {
                for d in &pl.discards {
                    // Any un-Ron'd discard strictly after `riichi_turn` (excluding the active unresolved claim tile)
                    if d.turn_idx > riichi_turn && Some((s, d.turn_idx)) != pending_claim_discard {
                        safe_mask |= 1u64 << d.tile.0;
                    }
                }
            }
            // In 3-player Sanma, any un-Ron'd public `Kita` (`4z`, `Tile34(30)`) after `riichi_turn`
            // makes `4z` 100% Genbutsu against `target_seat` — including `s == target_seat`, because
            // `Kita` is not recorded in `furiten.discarded_mask` and post-riichi self-`Kita` either
            // misses the hand's waits or sets permanent `riichi_furiten`.
            for &kt in &pl.kita_turns {
                if kt > riichi_turn && Some((s, kt)) != pending_claim_kita {
                    safe_mask |= 1u64 << 30;
                }
            }
        }
    }
    safe_mask
}

/// Compute per-tile **Suji (筋牌)** ryanmen-safety scores (`[0.0, 0.5, 1.0]`) given an opponent's `genbutsu_mask`.
/// - Edge tiles `1, 2, 3` (`r = 0, 1, 2`): `1.0` safe against ryanmen if `r + 3` (`4, 5, 6`) is genbutsu;
/// - Edge tiles `7, 8, 9` (`r = 6, 7, 8`): `1.0` safe against ryanmen if `r - 3` (`4, 5, 6`) is genbutsu;
/// - Middle tiles `4, 5, 6` (`r = 3, 4, 5`): `0.5` (`kata-suji`) if one of `r - 3` or `r + 3` is genbutsu,
///   `1.0` (`nakasuji`) if BOTH `r - 3` and `r + 3` are genbutsu.
pub fn compute_suji_scores(genbutsu_mask: u64) -> [f32; 34] {
    let mut scores = [0.0f32; 34];
    for suit in 0..3usize {
        let base = suit * 9;
        let is_gen = |r: usize| -> bool { (genbutsu_mask & (1u64 << (base + r))) != 0 };

        for r in 0..3 {
            if is_gen(r + 3) {
                scores[base + r] = 1.0;
            }
        }
        for r in 3..6 {
            let low = is_gen(r - 3) as u8;
            let high = is_gen(r + 3) as u8;
            scores[base + r] = (low + high) as f32 * 0.5;
        }
        for r in 6..9 {
            if is_gen(r - 3) {
                scores[base + r] = 1.0;
            }
        }
    }
    scores
}

/// Compute **No-Chance (`0` unseen copies left)** and **One-Chance (`1` unseen copy left)** Kabe ryanmen-blockage
/// safety indicators (`([f32; 34], [f32; 34])`) from publicly `visible_counts: &[u8; 34]`.
///
/// A suited tile `r` (`0..9`) cannot be won via an outer ryanmen wait from the `1`-side or `9`-side if the
/// intervening bridge tiles are exhausted (`4` visible = No-Chance, `3` visible = One-Chance):
/// - `1` (`r=0`): blocked if `2` or `3` is walled;
/// - `2` (`r=1`): blocked if `3` or `4` is walled;
/// - `3` (`r=2`): ryanmen from low side nonexistent, blocked against `45` if `4` or `5`? No: `3` is won by `12` (blocked if `1` or `2` walled) and `45` (blocked if `4` or `5` walled) — full No-Chance requires EVERY possible ryanmen taatsu winning on `r` to have `0` unseen bridge copies.
pub fn compute_kabe_barriers(visible_counts: &[u8; 34]) -> ([f32; 34], [f32; 34]) {
    let mut no_chance = [0.0f32; 34];
    let mut one_chance = [0.0f32; 34];

    for suit in 0..3usize {
        let base = suit * 9;
        let unseen = |r: usize| -> u8 { 4u8.saturating_sub(visible_counts[base + r]) };

        for r in 0..9usize {
            // Maximum unseen ryanmen combinations across the (up to 2) ryanmen shapes waiting on `r`:
            // - Lower ryanmen `[r-2, r-1]` exists iff `r >= 2` and `r <= 8` (`r-2 >= 0` and `r-2 <= 6`, wait: `[7,8]` waiting on `9` is PENCHAN, not ryanmen? Still a sequence wait. Including both sequence waits `[r-2, r-1]` and `[r+1, r+2]` measures true sequence-wait availability).
            let low_cap = if r >= 2 {
                unseen(r - 2).min(unseen(r - 1))
            } else {
                0
            };
            let high_cap = if r <= 6 {
                unseen(r + 1).min(unseen(r + 2))
            } else {
                0
            };
            let max_seq_avail = low_cap.max(high_cap);
            if max_seq_avail == 0 {
                no_chance[base + r] = 1.0;
            } else if max_seq_avail == 1 {
                one_chance[base + r] = 1.0;
            }
        }
    }

    (no_chance, one_chance)
}

/// Compute capacity-weighted **Matagi-suji (跨筋) + Ura-suji (里筋)** compound danger in `[0.0, 1.0]`
/// against `target_seat` from pre-riichi (including riichi declaration) `tedashi` discards.
/// Honors (`27..34`) and `genbutsu_mask` tiles strictly return `0.0`. Strictly `$S_3$` suit-equivariant.
pub fn compute_matagi_ura_suji_danger(
    kyoku: &KyokuState,
    target_seat: u8,
    genbutsu_mask: u64,
    visible_counts: &[u8; 34],
) -> [f32; 34] {
    let mut out = [0.0f32; 34];
    let p_cnt = kyoku.rules.active_players();
    if (target_seat as usize) >= p_cnt {
        return out;
    }
    let tp = &kyoku.players[target_seat as usize];
    let riichi_turn = tp
        .discards
        .iter()
        .find(|d| d.is_riichi_declare)
        .map(|d| d.turn_idx);

    let mut tedashi_pre = [false; 27];
    for d in &tp.discards {
        if !d.tsumogiri && riichi_turn.is_none_or(|rt| d.turn_idx <= rt) {
            let tt = d.tile.index();
            if tt < 27 {
                tedashi_pre[tt] = true;
            }
        }
    }

    for suit in 0..3usize {
        let base = suit * 9;
        let unseen = |r: usize| -> f32 { 4u8.saturating_sub(visible_counts[base + r]) as f32 };
        let is_gen = |r: usize| -> bool { (genbutsu_mask & (1u64 << (base + r))) != 0 };
        for a in 1..=6usize {
            let w1 = a - 1;
            let w2 = a + 2;
            if is_gen(w1) || is_gen(w2) {
                continue;
            }
            let cap = (unseen(a) * unseen(a + 1)) * (1.0 / 16.0);
            if cap <= 0.0 {
                continue;
            }
            let has_matagi = tedashi_pre[base + a] || tedashi_pre[base + a + 1];
            let has_ura =
                (a >= 2 && tedashi_pre[base + a - 2]) || (a + 3 < 9 && tedashi_pre[base + a + 3]);
            let danger =
                (if has_matagi { 1.0f32 } else { 0.0 } + if has_ura { 0.7f32 } else { 0.0 }) * cap;
            if danger > 0.0 {
                out[base + w1] += danger;
                out[base + w2] += danger;
            }
        }
        for r in 0..9usize {
            if is_gen(r) {
                out[base + r] = 0.0;
            } else {
                out[base + r] = out[base + r].clamp(0.0, 1.0);
            }
        }
    }
    out
}

/// Compute same-suit normalized rank proximity `max(0, 1 - |r - r_last| / 4)` relative to
/// `target_seat`'s riichi declaration tile (or latest `tedashi` discard if not in riichi).
/// Honors (`27..34`), other suits, and `genbutsu_mask` tiles strictly return `0.0`.
pub fn compute_last_tedashi_proximity(
    kyoku: &KyokuState,
    target_seat: u8,
    genbutsu_mask: u64,
) -> [f32; 34] {
    let mut out = [0.0f32; 34];
    let p_cnt = kyoku.rules.active_players();
    if (target_seat as usize) >= p_cnt {
        return out;
    }
    let tp = &kyoku.players[target_seat as usize];
    let anchor_opt = if tp.is_riichi || tp.reach_declared {
        tp.discards
            .iter()
            .find(|d| d.is_riichi_declare)
            .map(|d| d.tile.index())
            .or_else(|| {
                tp.discards
                    .iter()
                    .rev()
                    .find(|d| !d.tsumogiri)
                    .map(|d| d.tile.index())
            })
    } else {
        tp.discards
            .iter()
            .rev()
            .find(|d| !d.tsumogiri)
            .map(|d| d.tile.index())
    };
    if let Some(ta) = anchor_opt
        && ta < 27
    {
        let base = (ta / 9) * 9;
        let r_last = (ta % 9) as i32;
        for rk in 0..9usize {
            let t = base + rk;
            if ((genbutsu_mask >> t) & 1) == 0 {
                out[t] = (1.0 - ((rk as i32 - r_last).abs() as f32) * 0.25).max(0.0);
            }
        }
    }
    out
}
