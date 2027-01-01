//! Tile-conserved `AuxHiddenHead` posterior belief sampler (`BeliefSamplerConfig`, `SampledWorld`, `sample_consistent_worlds`).
//!
//! Enforces strict 136-card physical conservation (including exact `5mr`, `5pr`, `5sr` red fives,
//! non-double-counted called discards, and revealed dora indicators) and conditional Gibbs sampling
//! for Riichi tenpai + non-furiten wait constraints.

use janri_core::{
    DecisionPhase, KyokuState, RulesetConfig, Wall,
    wall::{DEAD_WALL_TILES, SANMA_TOTAL_TILES},
};
use janri_nn::{InferenceOutput, V2InferenceOutput};
use janri_shanten::{
    HandCounts, MeldKind, Tile34, Tile136, compute_shanten_and_ukeire_for_players,
    compute_shanten_for_players,
};
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Configuration for `AuxHiddenHead`-guided posterior world sampling.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BeliefSamplerConfig {
    /// Number of consistent hidden-state worlds to sample at the search root.
    pub num_worlds: usize,
    /// Number of conditional Gibbs pairwise swap sweeps per sampled world.
    pub gibbs_sweeps: usize,
    /// Softening temperature applied to `AuxHiddenHead` ownership & wait probabilities (`1.0` = unscaled).
    pub prior_temperature: f32,
    /// Number of initial weighted hand resample attempts for opponents in Riichi before Gibbs sweeps.
    pub riichi_resample_tries: usize,
}

impl Default for BeliefSamplerConfig {
    fn default() -> Self {
        Self {
            num_worlds: 32,
            gibbs_sweeps: 2,
            prior_temperature: 1.0,
            riichi_resample_tries: 24,
        }
    }
}

/// One physically consistent 136-tile hidden-information hypothesis (`3` opponent closed hands + `Wall`).
#[derive(Clone, Debug)]
pub struct SampledWorld {
    /// Closed hands for all 4 seats (`sampled_hands[observer_seat]` equals `kyoku.players[observer_seat].hand`).
    pub sampled_hands: [HandCounts; 4],
    /// Mid-game physical `Wall` populated with remaining unseen live-wall and 14-tile dead-wall cards.
    pub sampled_wall: Wall,
    /// `true` iff every opponent in Riichi achieved a `<= 0`-shanten hand with non-furiten waits.
    pub riichi_constraints_satisfied: bool,
}

/// Raw wall metadata retained internally for unit-test physical 136-card permutation audits.
#[cfg(test)]
#[derive(Clone, Debug)]
pub(crate) struct RawWallAudit {
    pub tiles: [Tile136; 136],
    pub live_cursor: usize,
    pub live_end: usize,
    pub rinshan_drawn: usize,
    pub dora_revealed: usize,
}

/// Mark one physical `Tile136` copy of `tile` as `seen`.
///
/// - `want_aka == Some(true)`: prefers the red-five copy (`16`, `52`, or `88`), falling back to any unseen copy.
/// - `want_aka == Some(false)` or `None`: prefers an unseen non-red copy first, falling back to the red copy
///   (e.g., when a revealed dora indicator is a `5` whose 3 non-red copies are all visible elsewhere).
#[inline]
fn mark_seen_tile(
    seen: &mut [bool; 136],
    rules: &RulesetConfig,
    tile: Tile34,
    want_aka: Option<bool>,
) -> Option<Tile136> {
    if tile.0 >= 34 {
        return None;
    }
    let base = (tile.0 as usize) * 4;
    let prefer_aka = matches!(want_aka, Some(true));

    for offset in 0..4usize {
        let id = base + offset;
        if !seen[id] && rules.card_is_aka(Tile136(id as u8)) == prefer_aka {
            seen[id] = true;
            return Some(Tile136(id as u8));
        }
    }
    for offset in 0..4usize {
        let id = base + offset;
        if !seen[id] {
            seen[id] = true;
            return Some(Tile136(id as u8));
        }
    }
    None
}

/// Compute exact required closed-hand tile counts for the active relative opponents (`0..num_opps`).
/// In 3-player Sanma (`num_opps == 2`), `sizes[2]` is fixed to `0`.
///
/// Strictly blind: never inspects which tiles an opponent holds — reads only `unknown_tiles` and scalar `total_tiles()`.
fn compute_required_opponent_sizes(kyoku: &KyokuState, observer_seat: u8) -> [usize; 3] {
    let mut sizes = [0usize; 3];
    let p_cnt = kyoku.rules.active_players();
    let num_opps = p_cnt.saturating_sub(1);
    for (rel, dst) in sizes.iter_mut().take(num_opps).enumerate() {
        let opp = ((observer_seat as usize) + 1 + rel) % p_cnt;
        let p = &kyoku.players[opp];
        *dst = if p.unknown_tiles > 0 {
            (p.unknown_tiles as usize) + (p.hand.total_tiles() as usize)
        } else {
            let scalar_count = p.hand.total_tiles() as usize;
            if scalar_count > 0 {
                scalar_count
            } else {
                // Fallback for synthetic test stubs leaving `PlayerState::default()` on opponents.
                13usize.saturating_sub(3 * p.melds.len())
            }
        };
    }
    sizes
}

/// Publicly known furiten masks for `opp_seat`: `(own_discarded_mask, full_post_riichi_genbutsu_mask)`.
///
/// Excludes any currently pending unresolved `DecisionPhase::Claim` discard or Kita on the table.
pub(crate) fn public_opponent_furiten_masks(kyoku: &KyokuState, opp_seat: u8) -> (u64, u64) {
    let p_cnt = kyoku.rules.active_players();
    let pl = &kyoku.players[opp_seat as usize];
    let mut own_mask = 0u64;
    for d in &pl.discards {
        own_mask |= 1u64 << d.tile.0;
    }
    for m in &pl.melds {
        if m.kind.is_kan() {
            own_mask |= 1u64 << m.base_tile.0;
        }
    }

    let mut full_mask = own_mask;
    if (pl.is_riichi || pl.reach_declared)
        && let Some(riichi_d) = pl.discards.iter().find(|d| d.is_riichi_declare)
    {
        let riichi_turn = riichi_d.turn_idx;
        let pending_claim = match kyoku.phase {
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
        let pending_kita = match kyoku.phase {
            DecisionPhase::Claim {
                discarder,
                is_kita: true,
                ..
            } => kyoku.players[discarder as usize]
                .kita_turns
                .last()
                .copied()
                .map(|kt| (discarder as usize, kt)),
            _ => None,
        };

        for (s, other) in kyoku.players[..p_cnt].iter().enumerate() {
            if s != opp_seat as usize {
                for d in &other.discards {
                    if d.turn_idx > riichi_turn && Some((s, d.turn_idx)) != pending_claim {
                        full_mask |= 1u64 << d.tile.0;
                    }
                }
            }
            // Include `s == opp_seat`: post-riichi self-`Kita` is 100% Genbutsu against `opp_seat`
            // (not tracked in `own_mask` river discards).
            for &kt in &other.kita_turns {
                if kt > riichi_turn && Some((s, kt)) != pending_kita {
                    full_mask |= 1u64 << Tile34::N.0;
                }
            }
        }
    }

    (own_mask, full_mask)
}

/// Evaluate `(shanten, waits_mask)` for a candidate closed hand of `total_tiles` with `num_melds` melds.
#[inline]
fn eval_riichi_hand_status(
    counts: &[u8; 34],
    num_melds: usize,
    total_tiles: usize,
    num_players: u8,
) -> (i8, u64) {
    let std_wait_tiles = (4usize.saturating_sub(num_melds)) * 3 + 1;
    if total_tiles == std_wait_tiles {
        let su = compute_shanten_and_ukeire_for_players(counts, num_melds, num_players);
        let waits = if su.shanten == 0 { su.ukeire_mask } else { 0 };
        (su.shanten, waits)
    } else if total_tiles == std_wait_tiles + 1 {
        let sh = compute_shanten_for_players(counts, num_melds, num_players);
        if sh > 0 {
            return (sh, 0);
        }
        let mut c_copy = *counts;
        let mut best_waits = 0u64;
        for d in 0..34usize {
            if c_copy[d] > 0 {
                c_copy[d] -= 1;
                let su = compute_shanten_and_ukeire_for_players(&c_copy, num_melds, num_players);
                if su.shanten == 0 {
                    best_waits |= su.ukeire_mask;
                }
                c_copy[d] += 1;
            }
        }
        (sh, best_waits)
    } else {
        (
            compute_shanten_for_players(counts, num_melds, num_players),
            0,
        )
    }
}

/// Combine `AuxHiddenHead` per-tile wait weights across active waits in `waits_mask`.
#[inline]
fn wait_posterior_weight(waits_mask: u64, wait_w: &[f32; 34]) -> f32 {
    if waits_mask == 0 {
        return 1e-3;
    }
    let mut sum = 0.0f32;
    let mut cnt = 0u32;
    let mut bits = waits_mask;
    while bits != 0 {
        let t = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        sum += wait_w[t];
        cnt += 1;
    }
    // Slight preference for higher-probability & wider waits under AuxHiddenHead posterior.
    (sum / (cnt as f32).sqrt()).max(1e-4)
}

/// In-place weighted partial draw without replacement: moves `k` weighted-sampled elements into `pool[0..k]`.
fn partial_weighted_draw_in_place(
    pool: &mut [Tile136],
    k: usize,
    weights: &[f32; 34],
    rng: &mut impl Rng,
) {
    let n = pool.len();
    let take = k.min(n);
    for i in 0..take {
        let sub = &pool[i..n];
        let mut total_w = 0.0f32;
        for &c in sub {
            total_w += weights[c.tile34().index()];
        }
        let pick_offset = if total_w <= 1e-12 {
            rng.random_range(0..sub.len())
        } else {
            let mut thresh = rng.random::<f32>() * total_w;
            let mut chosen = sub.len() - 1;
            for (idx, &c) in sub.iter().enumerate() {
                thresh -= weights[c.tile34().index()];
                if thresh <= 0.0 {
                    chosen = idx;
                    break;
                }
            }
            chosen
        };
        pool.swap(i, i + pick_offset);
    }
}

/// Single-slot conditional Gibbs sweeps exchanging cards between a Riichi opponent's hand and `wall_pool`
/// to satisfy `shanten <= 0` and non-furiten waits weighted by `AuxHiddenHead` `opp_owns_probs` and `opp_wait_probs`.
#[allow(clippy::too_many_arguments)]
fn run_riichi_gibbs_sweeps(
    hand_cards: &mut [Tile136],
    wall_pool: &mut [Tile136],
    num_melds: usize,
    num_players: u8,
    own_disc_mask: u64,
    full_ban_mask: u64,
    own_w: &[f32; 34],
    wait_w: &[f32; 34],
    sweeps: usize,
    rng: &mut impl Rng,
) {
    if hand_cards.is_empty() || wall_pool.is_empty() || sweeps == 0 {
        return;
    }

    let need = hand_cards.len();
    let mut hand_counts = [0u8; 34];
    for &c in hand_cards.iter() {
        hand_counts[c.tile34().index()] += 1;
    }
    let mut wall_counts = [0u8; 34];
    for &c in wall_pool.iter() {
        wall_counts[c.tile34().index()] += 1;
    }

    for _sweep in 0..sweeps {
        for hand_slot in hand_cards.iter_mut().take(need) {
            let cur_card = *hand_slot;
            let cur_t = cur_card.tile34().index();
            hand_counts[cur_t] -= 1;

            let mut max_tier = 0u8;
            let mut cand_tiers = [0u8; 34];
            let mut cand_weights = [0.0f32; 34];

            for t in 0..34usize {
                let avail = (wall_counts[t] as usize) + usize::from(t == cur_t);
                if avail == 0 || hand_counts[t] >= 4 {
                    continue;
                }

                hand_counts[t] += 1;
                let (sh, waits) =
                    eval_riichi_hand_status(&hand_counts, num_melds, need, num_players);
                hand_counts[t] -= 1;

                let base_w = (avail as f32) * own_w[t];
                let (tier, w) = if sh <= 0 && waits != 0 && (waits & full_ban_mask) == 0 {
                    (20u8, base_w * wait_posterior_weight(waits, wait_w))
                } else if sh <= 0 && waits != 0 && (waits & own_disc_mask) == 0 {
                    (19u8, base_w * wait_posterior_weight(waits, wait_w))
                } else if sh <= 0 {
                    (10u8, base_w)
                } else {
                    let sh_tier = (9 - sh.clamp(1, 8)) as u8;
                    (sh_tier, base_w)
                };

                cand_tiers[t] = tier;
                cand_weights[t] = w;
                if tier > max_tier {
                    max_tier = tier;
                }
            }

            if max_tier == 0 {
                hand_counts[cur_t] += 1;
                continue;
            }

            let mut total_w = 0.0f32;
            let mut fallback_t = cur_t;
            for t in 0..34usize {
                if cand_tiers[t] == max_tier {
                    total_w += cand_weights[t];
                    fallback_t = t;
                }
            }

            let chosen_t = if total_w <= 1e-12 {
                fallback_t
            } else {
                let mut thresh = rng.random::<f32>() * total_w;
                let mut pick = fallback_t;
                for t in 0..34usize {
                    if cand_tiers[t] == max_tier {
                        thresh -= cand_weights[t];
                        if thresh <= 0.0 {
                            pick = t;
                            break;
                        }
                    }
                }
                pick
            };

            hand_counts[chosen_t] += 1;

            if chosen_t != cur_t {
                let copies_in_wall = wall_counts[chosen_t] as usize;
                let target_k = rng.random_range(0..copies_in_wall);
                let mut seen_k = 0usize;
                for w_slot in wall_pool.iter_mut() {
                    if w_slot.tile34().index() == chosen_t {
                        if seen_k == target_k {
                            core::mem::swap(hand_slot, w_slot);
                            break;
                        }
                        seen_k += 1;
                    }
                }
                wall_counts[chosen_t] -= 1;
                wall_counts[cur_t] += 1;
            } else if wall_counts[cur_t] > 0 {
                // Mix physical copy identity (e.g. red five `5mr` vs normal `5m`) uniformly across identical Tile34 copies.
                let total_copies = (wall_counts[cur_t] as usize) + 1;
                let pick_copy = rng.random_range(0..total_copies);
                if pick_copy > 0 {
                    let target_k = pick_copy - 1;
                    let mut seen_k = 0usize;
                    for w_slot in wall_pool.iter_mut() {
                        if w_slot.tile34().index() == cur_t {
                            if seen_k == target_k {
                                core::mem::swap(hand_slot, w_slot);
                                break;
                            }
                            seen_k += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Pairwise Metropolis-Hastings Gibbs sweeps refining non-Riichi opponents' ownership posteriors
/// against `wall_pool` without perturbing any Riichi opponent's constrained tenpai hand.
///
/// For non-Riichi opponents with `>= 2` open melds or an elevated `AuxHiddenHead` wait signal (`max_wait >= 0.25`),
/// applies a soft non-furiten tenpai & `opp_wait_probs` alignment bonus during swap acceptance.
#[allow(clippy::too_many_arguments)]
fn run_non_riichi_ownership_sweeps(
    opp_cards: &mut [Vec<Tile136>; 3],
    opp_is_riichi: &[bool; 3],
    opp_melds_len: &[usize; 3],
    opp_own_disc_mask: &[u64; 3],
    num_opps: usize,
    num_players: u8,
    wall_pool: &mut [Tile136],
    own_w: &[[f32; 34]; 3],
    wait_w: &[[f32; 34]; 3],
    sweeps: usize,
    rng: &mut impl Rng,
) {
    if wall_pool.is_empty() || sweeps == 0 {
        return;
    }

    let mut use_tenpai_prior = [false; 3];
    for rel in 0..num_opps {
        if !opp_is_riichi[rel] {
            let max_wait = wait_w[rel].iter().copied().fold(0.0_f32, f32::max);
            use_tenpai_prior[rel] = opp_melds_len[rel] >= 2 || max_wait >= 0.25;
        }
    }

    let soft_open_tenpai_factor =
        |counts: &[u8; 34], num_melds: usize, need: usize, disc_mask: u64, ww: &[f32; 34]| -> f32 {
            let (sh, waits) = eval_riichi_hand_status(counts, num_melds, need, num_players);
            if sh <= 0 && waits != 0 && (waits & disc_mask) == 0 {
                1.0 + 3.0 * wait_posterior_weight(waits, ww).sqrt()
            } else if sh <= 0 {
                1.25
            } else if sh == 1 {
                1.15
            } else {
                1.0
            }
        };

    for _sweep in 0..sweeps {
        for rel in 0..num_opps {
            if opp_is_riichi[rel] || opp_cards[rel].is_empty() {
                continue;
            }
            let need = opp_cards[rel].len();
            let mut hand_counts = [0u8; 34];
            if use_tenpai_prior[rel] {
                for &c in &opp_cards[rel] {
                    hand_counts[c.tile34().index()] += 1;
                }
            }
            for card_slot in opp_cards[rel].iter_mut().take(need) {
                let w_idx = rng.random_range(0..wall_pool.len());
                let cur_t = card_slot.tile34().index();
                let prop_t = wall_pool[w_idx].tile34().index();
                if cur_t == prop_t {
                    if rng.random::<bool>() {
                        core::mem::swap(card_slot, &mut wall_pool[w_idx]);
                    }
                    continue;
                }
                let mut w_cur = own_w[rel][cur_t].max(1e-4);
                let mut w_prop = own_w[rel][prop_t].max(1e-4);
                if use_tenpai_prior[rel] && hand_counts[prop_t] < 4 {
                    let f_cur = soft_open_tenpai_factor(
                        &hand_counts,
                        opp_melds_len[rel],
                        need,
                        opp_own_disc_mask[rel],
                        &wait_w[rel],
                    );
                    hand_counts[cur_t] -= 1;
                    hand_counts[prop_t] += 1;
                    let f_prop = soft_open_tenpai_factor(
                        &hand_counts,
                        opp_melds_len[rel],
                        need,
                        opp_own_disc_mask[rel],
                        &wait_w[rel],
                    );
                    hand_counts[prop_t] -= 1;
                    hand_counts[cur_t] += 1;
                    w_cur *= f_cur;
                    w_prop *= f_prop;
                }
                if w_prop >= w_cur || rng.random::<f32>() < (w_prop / w_cur) {
                    core::mem::swap(card_slot, &mut wall_pool[w_idx]);
                    if use_tenpai_prior[rel] {
                        hand_counts[cur_t] -= 1;
                        hand_counts[prop_t] += 1;
                    }
                }
            }
        }
    }
}

/// Internal core sampler returning both [`SampledWorld`]s and optional raw `[Tile136; 136]` buffers for tests.
fn sample_worlds_internal(
    kyoku: &KyokuState,
    observer_seat: u8,
    opp_owns_probs: &[[f32; 34]; 3],
    opp_wait_probs: &[[f32; 34]; 3],
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
    #[cfg(test)] mut raw_audit_out: Option<&mut Vec<RawWallAudit>>,
) -> Vec<SampledWorld> {
    if cfg.num_worlds == 0 {
        return Vec::new();
    }

    let is_sanma = kyoku.rules.is_sanma();
    let num_players = kyoku.rules.num_players;
    let p_cnt = kyoku.rules.active_players();
    let num_opps = p_cnt.saturating_sub(1);
    let obs_idx = (observer_seat as usize) % p_cnt;
    let observer_hand = kyoku.players[obs_idx].hand;

    // ---- 1. Exact Physical Card Seen Accounting (`136` in 4P; `108` in 3P Sanma + `Kita`) ----
    let mut seen = [false; 136];
    if is_sanma {
        // Pre-exclude `2m..8m` (`Tile34(1..=7)` -> `Tile136(4..32)`) from the physical universe.
        seen[4..32].fill(true);
    }
    let mut seen_non_dora_cards: Vec<Tile136> = Vec::with_capacity(96);

    // 1a) Observer's closed hand (exact aka + non-aka copies)
    for t in 0..34usize {
        let cnt = observer_hand.counts[t];
        if cnt == 0 {
            continue;
        }
        let tile = Tile34(t as u8);
        let has_aka = tile.aka_slot().is_some_and(|s| observer_hand.aka[s]);
        if has_aka {
            if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, tile, Some(true)) {
                seen_non_dora_cards.push(c);
            }
            for _ in 1..cnt {
                if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, tile, Some(false)) {
                    seen_non_dora_cards.push(c);
                }
            }
        } else {
            for _ in 0..cnt {
                if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, tile, Some(false)) {
                    seen_non_dora_cards.push(c);
                }
            }
        }
    }

    // 1b) Active players' declared melds (`Chi`, `Pon`, `Daiminkan`, `Kakan`, `Ankan`) + extracted `Kita` (`4z`)
    for pl in &kyoku.players[..p_cnt] {
        for m in &pl.melds {
            match m.kind {
                MeldKind::Chi => {
                    for off in 0..3u8 {
                        let t = Tile34(m.base_tile.0 + off);
                        let is_aka = m.aka_count > 0 && t.is_five();
                        if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, t, Some(is_aka)) {
                            seen_non_dora_cards.push(c);
                        }
                    }
                }
                MeldKind::Pon => {
                    for k in 0..3u8 {
                        let is_aka = k < m.aka_count;
                        if let Some(c) =
                            mark_seen_tile(&mut seen, &kyoku.rules, m.base_tile, Some(is_aka))
                        {
                            seen_non_dora_cards.push(c);
                        }
                    }
                }
                MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                    for k in 0..4u8 {
                        let is_aka = k < m.aka_count;
                        if let Some(c) =
                            mark_seen_tile(&mut seen, &kyoku.rules, m.base_tile, Some(is_aka))
                        {
                            seen_non_dora_cards.push(c);
                        }
                    }
                }
            }
        }
        for _ in 0..pl.kita_count {
            if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, Tile34::N, Some(false)) {
                seen_non_dora_cards.push(c);
            }
        }
    }

    // 1c) Active players' uncalled discards (`!d.was_called`; called discards are already inside `melds`!)
    for pl in &kyoku.players[..p_cnt] {
        for d in &pl.discards {
            if !d.was_called
                && let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, d.tile, Some(d.is_aka))
            {
                seen_non_dora_cards.push(c);
            }
        }
    }

    // 1d) Revealed omote/kan-dora indicators in the dead wall (respecting recorded red-five dora indicator flags)
    let mut revealed_dora_cards: SmallVec<[Tile136; 5]> = SmallVec::new();
    for &ind in kyoku.dora_indicators.iter().take(5) {
        let want_aka = ind
            .aka_slot()
            .map(|slot| (kyoku.dora_indicator_aka_mask & (1u8 << slot)) != 0);
        if let Some(c) = mark_seen_tile(&mut seen, &kyoku.rules, ind, want_aka) {
            revealed_dora_cards.push(c);
        }
    }

    let base_unseen_pool: Vec<Tile136> = (0..136u8)
        .filter(|&id| !seen[id as usize])
        .map(Tile136)
        .collect();

    // ---- 2. Opponent Sizes, Furiten Masks & AuxHiddenHead Posterior Weights ----
    let opp_sizes = compute_required_opponent_sizes(kyoku, observer_seat);
    let inv_temp = 1.0f32 / cfg.prior_temperature.max(1e-3);

    let mut opp_seats = [3u8; 3];
    let mut opp_is_riichi = [false; 3];
    let mut opp_melds_len = [0usize; 3];
    let mut opp_own_disc_mask = [0u64; 3];
    let mut opp_full_ban_mask = [0u64; 3];
    let mut own_w = [[1.0f32; 34]; 3];
    let mut wait_w = [[1.0f32; 34]; 3];
    if is_sanma {
        own_w[2] = [0.0f32; 34];
        wait_w[2] = [0.0f32; 34];
    }

    for rel in 0..num_opps {
        let opp = ((obs_idx + 1 + rel) % p_cnt) as u8;
        let pl = &kyoku.players[opp as usize];
        opp_seats[rel] = opp;
        opp_is_riichi[rel] = pl.is_riichi || pl.reach_declared;
        opp_melds_len[rel] = pl.melds.len();
        let (own_m, full_m) = public_opponent_furiten_masks(kyoku, opp);
        opp_own_disc_mask[rel] = own_m;
        opp_full_ban_mask[rel] = full_m;

        for t in 0..34usize {
            if is_sanma && (1..=7).contains(&t) {
                own_w[rel][t] = 0.0;
                wait_w[rel][t] = 0.0;
                continue;
            }
            let mut ow = opp_owns_probs[rel][t].clamp(0.01, 0.99).powf(inv_temp);
            if opp_is_riichi[rel] && (own_m & (1u64 << t)) != 0 {
                // Downweight already-discarded tiles in a Riichi player's closed hand prior.
                ow *= 0.25;
            }
            own_w[rel][t] = ow;
            wait_w[rel][t] = opp_wait_probs[rel][t].clamp(0.01, 0.99).powf(inv_temp);
        }
    }

    // Deal Riichi opponents first so they draw from the full unseen pool before unconstrained opponents.
    let mut deal_order = [0usize, 1, 2];
    deal_order.sort_by_key(|&rel| (rel >= num_opps, !opp_is_riichi[rel], rel));

    let total_kita: usize = if is_sanma {
        kyoku.players[..3]
            .iter()
            .map(|p| p.kita_count as usize)
            .sum()
    } else {
        0
    };
    let max_rinshan = if is_sanma { 8 } else { 4 };
    // `execute_kita_without_auto_resolve` increments `kita_count` before opening the Rob-Kita
    // claim window, whereas `wall.draw_rinshan()` runs only after opponents pass. Keep `seen`
    // inclusive of the exposed North tile above, but subtract 1 here to match actual wall draws.
    let pending_kita =
        usize::from(is_sanma && matches!(kyoku.phase, DecisionPhase::Claim { is_kita: true, .. }));
    let rinshan_drawn =
        ((kyoku.total_kans as usize) + total_kita.saturating_sub(pending_kita)).min(max_rinshan);
    let target_dora_revealed = kyoku.dora_indicators.len().clamp(1, 5);
    let total_phys_tiles = if is_sanma { SANMA_TOTAL_TILES } else { 136 };
    let dora_base = total_phys_tiles - DEAD_WALL_TILES;
    let live_end = dora_base - rinshan_drawn;

    let mut worlds = Vec::with_capacity(cfg.num_worlds);
    let mut work_pool: Vec<Tile136> = Vec::with_capacity(base_unseen_pool.len());

    for _w_idx in 0..cfg.num_worlds {
        work_pool.clear();
        work_pool.extend_from_slice(&base_unseen_pool);

        let mut opp_cards: [Vec<Tile136>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cursor = 0usize;

        for &rel in &deal_order {
            if rel >= num_opps {
                continue;
            }
            let rem_avail = work_pool.len().saturating_sub(cursor);
            let need = opp_sizes[rel].min(rem_avail);
            if need == 0 {
                continue;
            }

            if !opp_is_riichi[rel] {
                partial_weighted_draw_in_place(&mut work_pool[cursor..], need, &own_w[rel], rng);
                opp_cards[rel].extend_from_slice(&work_pool[cursor..cursor + need]);
                cursor += need;
            } else {
                let tries = cfg.riichi_resample_tries.max(1);
                let mut best_cards: SmallVec<[Tile136; 14]> = SmallVec::new();
                let mut best_rank: (u8, i8, f32) = (0, -100, f32::NEG_INFINITY);

                for _try_idx in 0..tries {
                    partial_weighted_draw_in_place(
                        &mut work_pool[cursor..],
                        need,
                        &own_w[rel],
                        rng,
                    );
                    let cand_slice = &work_pool[cursor..cursor + need];
                    let mut c_counts = [0u8; 34];
                    for &c in cand_slice {
                        c_counts[c.tile34().index()] += 1;
                    }
                    let (sh, waits) =
                        eval_riichi_hand_status(&c_counts, opp_melds_len[rel], need, num_players);
                    let (tier, wait_score) =
                        if sh <= 0 && waits != 0 && (waits & opp_full_ban_mask[rel]) == 0 {
                            (3u8, wait_posterior_weight(waits, &wait_w[rel]))
                        } else if sh <= 0 && waits != 0 && (waits & opp_own_disc_mask[rel]) == 0 {
                            (2u8, wait_posterior_weight(waits, &wait_w[rel]))
                        } else if sh <= 0 {
                            (1u8, 0.0)
                        } else {
                            (0u8, 0.0)
                        };

                    let rank = (tier, -sh, wait_score);
                    if best_cards.is_empty() || rank > best_rank {
                        best_rank = rank;
                        best_cards.clear();
                        best_cards.extend_from_slice(cand_slice);
                        if tier == 3 {
                            break;
                        }
                    }
                }

                // Partition `work_pool[cursor..]` so `best_cards` occupy `work_pool[cursor..cursor + need]`.
                for (i, &want_card) in best_cards.iter().enumerate() {
                    if let Some(pos) = work_pool[cursor + i..].iter().position(|&c| c == want_card)
                    {
                        work_pool.swap(cursor + i, cursor + i + pos);
                    }
                }
                opp_cards[rel].extend_from_slice(&work_pool[cursor..cursor + need]);
                cursor += need;
            }
        }

        let mut wall_pool: Vec<Tile136> = work_pool[cursor..].to_vec();

        // Run conditional Gibbs sweeps for Riichi opponents against `wall_pool`
        if cfg.gibbs_sweeps > 0 {
            for &rel in &deal_order {
                if rel < num_opps && opp_is_riichi[rel] {
                    run_riichi_gibbs_sweeps(
                        &mut opp_cards[rel],
                        &mut wall_pool,
                        opp_melds_len[rel],
                        num_players,
                        opp_own_disc_mask[rel],
                        opp_full_ban_mask[rel],
                        &own_w[rel],
                        &wait_w[rel],
                        cfg.gibbs_sweeps,
                        rng,
                    );

                    // If trapped in a local furiten-tenpai basin (e.g. a 2-tile ryanmen whose paired wait was discarded),
                    // apply bounded 2-card perturbations with `wall_pool` + 1 conditional sweep to escape into non-furiten tenpai.
                    let escape_tries = cfg.riichi_resample_tries.min(12);
                    for _kick in 0..escape_tries {
                        let mut c_counts = [0u8; 34];
                        for &c in &opp_cards[rel] {
                            c_counts[c.tile34().index()] += 1;
                        }
                        let (sh, waits) = eval_riichi_hand_status(
                            &c_counts,
                            opp_melds_len[rel],
                            opp_cards[rel].len(),
                            num_players,
                        );
                        if sh <= 0 && waits != 0 && (waits & opp_own_disc_mask[rel]) == 0 {
                            break;
                        }
                        if opp_cards[rel].len() >= 2 && wall_pool.len() >= 2 {
                            let saved_hand = opp_cards[rel].clone();
                            let saved_wall = wall_pool.clone();
                            for _ in 0..3 {
                                let h_i = rng.random_range(0..opp_cards[rel].len());
                                let w_i = rng.random_range(0..wall_pool.len());
                                core::mem::swap(&mut opp_cards[rel][h_i], &mut wall_pool[w_i]);
                            }
                            run_riichi_gibbs_sweeps(
                                &mut opp_cards[rel],
                                &mut wall_pool,
                                opp_melds_len[rel],
                                num_players,
                                opp_own_disc_mask[rel],
                                opp_full_ban_mask[rel],
                                &own_w[rel],
                                &wait_w[rel],
                                1,
                                rng,
                            );
                            let mut after_counts = [0u8; 34];
                            for &c in &opp_cards[rel] {
                                after_counts[c.tile34().index()] += 1;
                            }
                            let (sh2, waits2) = eval_riichi_hand_status(
                                &after_counts,
                                opp_melds_len[rel],
                                opp_cards[rel].len(),
                                num_players,
                            );
                            let improved =
                                (sh2 <= 0 && waits2 != 0 && (waits2 & opp_own_disc_mask[rel]) == 0)
                                    || sh2 < sh;
                            if !improved {
                                opp_cards[rel] = saved_hand;
                                wall_pool = saved_wall;
                            }
                        }
                    }
                }
            }
            // Refine non-Riichi opponents' ownership posteriors via pairwise swaps with `wall_pool`
            run_non_riichi_ownership_sweeps(
                &mut opp_cards,
                &opp_is_riichi,
                &opp_melds_len,
                &opp_own_disc_mask,
                num_opps,
                num_players,
                &mut wall_pool,
                &own_w,
                &wait_w,
                cfg.gibbs_sweeps,
                rng,
            );
        }

        // Convert `opp_cards` into `[HandCounts; 4]` and verify Riichi constraints
        let mut sampled_hands = [HandCounts::new(); 4];
        sampled_hands[obs_idx] = observer_hand;
        let mut all_riichi_ok = true;

        for rel in 0..num_opps {
            let mut hc = HandCounts::new();
            for &c in &opp_cards[rel] {
                hc.add(c.tile34(), kyoku.rules.card_is_aka(c));
            }
            if opp_is_riichi[rel] {
                let (sh, waits) = eval_riichi_hand_status(
                    &hc.counts,
                    opp_melds_len[rel],
                    opp_cards[rel].len(),
                    num_players,
                );
                let ok = sh <= 0 && waits != 0 && (waits & opp_own_disc_mask[rel]) == 0;
                if !ok {
                    all_riichi_ok = false;
                }
            }
            sampled_hands[opp_seats[rel] as usize] = hc;
        }

        // ---- 3. Construct Physical `sampled_wall` (`108` cards in 3P Sanma; `136` cards in 4P) ----
        wall_pool.shuffle(rng);

        let mut local_revealed_dora = revealed_dora_cards.clone();
        while local_revealed_dora.len() < target_dora_revealed {
            if let Some(c) = wall_pool.pop() {
                local_revealed_dora.push(c);
            } else {
                break;
            }
        }
        let dora_revealed = local_revealed_dora.len().clamp(1, 5);

        let mut tiles = [Tile136(0); 136];

        // 3a) Place revealed omote/kan-dora indicators at `dora_base + 2*k` (`k < dora_revealed`)
        for (k, &ind_card) in local_revealed_dora.iter().take(dora_revealed).enumerate() {
            tiles[dora_base + 2 * k] = ind_card;
        }

        // 3b) Fill remaining unrevealed dead-wall slots (`14 - dora_revealed` cards total):
        //     - unrevealed kan-dora (`dora_base + 2*k` for `k in dora_revealed..5`)
        //     - unrevealed ura-dora (`dora_base + 1 + 2*k` for `k in 0..5`)
        //     - remaining `4` non-indicator dead-wall slots in `(live_end..dora_base) ∪ (dora_base+10..total_phys_tiles)`
        //       Not already consumed by `Wall::rinshan_slot_index(num_players, 0..rinshan_drawn)`.
        for k in dora_revealed..5 {
            if let Some(c) = wall_pool.pop() {
                tiles[dora_base + 2 * k] = c;
            }
        }
        for k in 0..5 {
            if let Some(c) = wall_pool.pop() {
                tiles[dora_base + 1 + 2 * k] = c;
            }
        }
        let mut drawn_rinshan_slot_mask = [false; 136];
        for r in 0..rinshan_drawn {
            drawn_rinshan_slot_mask[Wall::rinshan_slot_index(num_players, r)] = true;
        }
        for idx in (dora_base + 10)..total_phys_tiles {
            if !drawn_rinshan_slot_mask[idx]
                && let Some(c) = wall_pool.pop()
            {
                tiles[idx] = c;
            }
        }
        for idx in live_end..dora_base {
            if !drawn_rinshan_slot_mask[idx]
                && let Some(c) = wall_pool.pop()
            {
                tiles[idx] = c;
            }
        }

        // 3c) Fill unseen live wall `tiles[live_cursor..live_end]`
        let requested_live = (kyoku.live_remaining as usize).min(live_end);
        let live_rem = requested_live.min(wall_pool.len());
        let live_cursor = live_end - live_rem;
        for slot in &mut tiles[live_cursor..live_end] {
            *slot = wall_pool
                .pop()
                .expect("live_rem bounded by wall_pool.len()");
        }

        // 3d) Fill historical already-consumed prefix (`0..live_cursor` and the `rinshan_drawn` consumed rinshan slots)
        //     with any leftover unseen cards + `seen_non_dora_cards` + `opp_cards` so `tiles[0..total_phys_tiles]`
        //     is an exact 136-card (4P) or 108-card (3P Sanma) permutation
        let mut hist_iter = wall_pool
            .into_iter()
            .chain(seen_non_dora_cards.iter().copied())
            .chain(opp_cards[0].iter().copied())
            .chain(opp_cards[1].iter().copied())
            .chain(opp_cards[2].iter().copied());

        for slot in &mut tiles[0..live_cursor] {
            if let Some(c) = hist_iter.next() {
                *slot = c;
            }
        }
        for r in 0..rinshan_drawn {
            let r_idx = Wall::rinshan_slot_index(num_players, r);
            if let Some(c) = hist_iter.next() {
                tiles[r_idx] = c;
            }
        }

        #[cfg(test)]
        if let Some(ref mut audits) = raw_audit_out {
            audits.push(RawWallAudit {
                tiles,
                live_cursor,
                live_end,
                rinshan_drawn,
                dora_revealed,
            });
        }

        let sampled_wall = Wall::from_raw_state_for_players(
            tiles,
            num_players,
            live_cursor,
            live_end,
            rinshan_drawn,
            dora_revealed,
        );

        worlds.push(SampledWorld {
            sampled_hands,
            sampled_wall,
            riichi_constraints_satisfied: all_riichi_ok,
        });
    }

    worlds
}

/// Sample `cfg.num_worlds` physically conserved hidden-information worlds directly from
/// `[3][34]` ownership & wait posteriors (`AuxHiddenHead` of either `Janri v1` or `Janri v2`).
pub fn sample_consistent_worlds_from_posteriors(
    kyoku: &KyokuState,
    observer_seat: u8,
    opp_owns_probs: &[[f32; 34]; 3],
    opp_wait_probs: &[[f32; 34]; 3],
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
) -> Vec<SampledWorld> {
    #[cfg(test)]
    {
        sample_worlds_internal(
            kyoku,
            observer_seat,
            opp_owns_probs,
            opp_wait_probs,
            cfg,
            rng,
            None,
        )
    }
    #[cfg(not(test))]
    {
        sample_worlds_internal(
            kyoku,
            observer_seat,
            opp_owns_probs,
            opp_wait_probs,
            cfg,
            rng,
        )
    }
}

/// Sample `cfg.num_worlds` physically conserved hidden-information worlds guided by `Janri v1` `AuxHiddenHead`
/// (`base_out.opp_owns_probs` and `base_out.opp_wait_probs`) and Riichi tenpai/non-furiten constraints.
pub fn sample_consistent_worlds(
    kyoku: &KyokuState,
    observer_seat: u8,
    base_out: &InferenceOutput,
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
) -> Vec<SampledWorld> {
    sample_consistent_worlds_from_posteriors(
        kyoku,
        observer_seat,
        &base_out.opp_owns_probs,
        &base_out.opp_wait_probs,
        cfg,
        rng,
    )
}

/// Sample `cfg.num_worlds` physically conserved hidden-information worlds guided by `Janri v2` `AuxHiddenHead`
/// (`base_out.opp_owns_probs` and `base_out.opp_wait_probs`) and Riichi tenpai/non-furiten constraints.
pub fn sample_consistent_worlds_v2(
    kyoku: &KyokuState,
    observer_seat: u8,
    base_out: &V2InferenceOutput,
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
) -> Vec<SampledWorld> {
    sample_consistent_worlds_from_posteriors(
        kyoku,
        observer_seat,
        &base_out.opp_owns_probs,
        &base_out.opp_wait_probs,
        cfg,
        rng,
    )
}

#[cfg(test)]
pub(crate) fn sample_consistent_worlds_with_audit(
    kyoku: &KyokuState,
    observer_seat: u8,
    base_out: &InferenceOutput,
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
) -> (Vec<SampledWorld>, Vec<RawWallAudit>) {
    let mut audits = Vec::with_capacity(cfg.num_worlds);
    let worlds = sample_worlds_internal(
        kyoku,
        observer_seat,
        &base_out.opp_owns_probs,
        &base_out.opp_wait_probs,
        cfg,
        rng,
        Some(&mut audits),
    );
    (worlds, audits)
}

#[cfg(test)]
pub(crate) fn sample_consistent_worlds_v2_with_audit(
    kyoku: &KyokuState,
    observer_seat: u8,
    base_out: &V2InferenceOutput,
    cfg: &BeliefSamplerConfig,
    rng: &mut impl Rng,
) -> (Vec<SampledWorld>, Vec<RawWallAudit>) {
    let mut audits = Vec::with_capacity(cfg.num_worlds);
    let worlds = sample_worlds_internal(
        kyoku,
        observer_seat,
        &base_out.opp_owns_probs,
        &base_out.opp_wait_probs,
        cfg,
        rng,
        Some(&mut audits),
    );
    (worlds, audits)
}
