//! `Janri v2` `K = 39` persistent entity observation encoder (`34` Tiles + `4` Relative Seats + `1` Global Register),
//! combining discrete tile-theory slots (capacity-aware `$S_3$`-equivariant 16-family DP + 15-tier signed reversal table)
//! with lossless continuous numerical features (exact negative `< 0` scores, cross-kyoku opponent style profiles,
//! and multi-ruleset continuous `RankWeights` / `Δw` conditioning).
//!
//! **Strict `$S_3$` Equivariance Contract**:
//! - Zero suit indices (`0/1/2`) are ever encoded in the 4 seat entities (`34..38`) or global register (`38`).
//! - Each seat's flush / suit-meld tendency is projected onto the `0..27` tile entity rows (`slots 72..76`).

use crate::defense::{
    compute_genbutsu_mask, compute_kabe_barriers, compute_last_tedashi_proximity,
    compute_matagi_ura_suji_danger, compute_suji_scores,
};
use crate::symmetry::permute_tile34;
use janri_core::{
    DecisionPhase, KyokuState, MultiRonPolicy, RulesetConfig, TieBreakPolicy, V2RewardCond,
};
use janri_shanten::{
    MeldKind, NUM_DISTANCE_FAMILIES, PrivateDistanceResult, Tile34,
    compute_private_distances_public_capped,
};

pub const V2_TILE_ENTITIES: usize = 34;
pub const V2_SEAT_ENTITIES: usize = 4;
pub const V2_REG_ENTITY: usize = 38;
pub const V2_NUM_ENTITIES: usize = 39;

pub const V2_TILE_SLOTS: usize = 76;
pub const V2_SEAT_SLOTS: usize = 45;
pub const V2_REG_SLOTS: usize = 18;
pub const V2_MAX_SLOTS: usize = 76;
pub const V2_CONT_DIM: usize = 24;

pub const V2_ABSENT_CELL: i16 = -1;

/// 15 canonical Riichi Mahjong base-point tiers (`30 fu 1 han` non-ron `240` up to `Yakuman 8000`).
pub const REVERSAL_BASE_POINTS: [i32; 15] = [
    240, 320, 400, 480, 640, 800, 960, 1280, 1600, 1920, 2000, 3000, 4000, 6000, 8000,
];

pub const V2_TILE_SLOT_SIZES: [usize; V2_TILE_SLOTS] = [
    9, 2, // 0: hand_cls, 1: viewer_passed_cue
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, // 2..18: 16-family DP
    4,  // 18: viewer_furiten
    3, 9, // 19: nagashi_after, 20: wait_copies
    11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, // 21..37: 4x4 meld_cls
    9, 9, 9, 9, // 37..41: tedashi[4]
    9, 9, 9, 9, // 41..45: tsumogiri[4]
    2, 2, 2, 2, // 45..49: after_riichi[4]
    2, 2, 2, 2, // 49..53: since_discard[4]
    9, 9, 9, 9, // 53..57: revealed_at_end[4]
    3, 3, 9, 9, 5, 3,
    2, // 57..64: drawn, claimable, unseen, not_public, dora_mult, won, breaks_nag
    3, 3, 3, 3, // 64..68: riichi_discard[4]
    9, 9, 9, 9, // 68..72: called_away[4]
    5, 5, 5, 5, // 72..76: per-seat S3-equivariant flush/suit-meld projection[4]
];

pub const V2_SEAT_SLOT_SIZES: [usize; V2_SEAT_SLOTS] = [
    4, 4, 2, // init_wind, seat_wind, is_dealer
    4, 3, 2, 2, 2, 5, 5, 9,
    2, // place, riichi, r_elig, ippatsu, concealed, melds, kans, river_bkt, active
    5, 2, 2, 6, 24, 2, // S3-invariant suit_pattern(5), simples, pungs, yakuhai, dora, nagashi
    16, 16, 16, 16, 16, 16, 16, 16, 16, // 3x3 reversal_classes
    2,  // pao_flag
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, // viewer 16-family seat_yaku
    4,  // viewer furiten_kind
];

pub const V2_REG_SLOT_SIZES: [usize; V2_REG_SLOTS] =
    [4, 4, 16, 16, 18, 4, 4, 4, 5, 2, 5, 2, 2, 2, 2, 2, 2, 14];

const fn build_vocab_offsets() -> (
    [i16; V2_TILE_SLOTS],
    [i16; V2_SEAT_SLOTS],
    [i16; V2_REG_SLOTS],
    usize,
) {
    let mut tile_off = [0i16; V2_TILE_SLOTS];
    let mut seat_off = [0i16; V2_SEAT_SLOTS];
    let mut reg_off = [0i16; V2_REG_SLOTS];
    let mut acc = 0usize;
    let mut i = 0;
    while i < V2_TILE_SLOTS {
        tile_off[i] = acc as i16;
        acc += V2_TILE_SLOT_SIZES[i];
        i += 1;
    }
    i = 0;
    while i < V2_SEAT_SLOTS {
        seat_off[i] = acc as i16;
        acc += V2_SEAT_SLOT_SIZES[i];
        i += 1;
    }
    i = 0;
    while i < V2_REG_SLOTS {
        reg_off[i] = acc as i16;
        acc += V2_REG_SLOT_SIZES[i];
        i += 1;
    }
    (tile_off, seat_off, reg_off, acc)
}

const VOCAB_META: (
    [i16; V2_TILE_SLOTS],
    [i16; V2_SEAT_SLOTS],
    [i16; V2_REG_SLOTS],
    usize,
) = build_vocab_offsets();

pub const V2_TILE_OFFSETS: [i16; V2_TILE_SLOTS] = VOCAB_META.0;
pub const V2_SEAT_OFFSETS: [i16; V2_SEAT_SLOTS] = VOCAB_META.1;
pub const V2_REG_OFFSETS: [i16; V2_REG_SLOTS] = VOCAB_META.2;
pub const V2_CELL_VOCAB: usize = VOCAB_META.3;

/// Exact 15-tier point-reversal table `[seat 0..4][rel_target 0..3][route 0..3]`:
/// - `rel_target`: `0` = Shimocha (`+1`), `1` = Toimen (`+2`), `2` = Kamicha (`+3`)
/// - `route`: `0` = Direct Ron off `target`, `1` = Side Ron off a third player, `2` = Tsumo
/// - Returns: `0` if `seat` is already ahead of `target`, `1..=15` for minimum base-point tier, or `-1` if impossible.
/// - Fully supports negative (`< 0`) raw point `scores` with zero clamping.
pub fn compute_reversal_classes(
    scores: &[i32; 4],
    oya: u8,
    kyoku_idx: u8,
    honba: u8,
    kyotaku: u8,
    tie_policy: TieBreakPolicy,
) -> [[[i8; 3]; 3]; 4] {
    let mut out = [[[-1i8; 3]; 3]; 4];
    let first_dealer = (oya + 4 - (kyoku_idx % 4)) % 4;
    let init_wind = |s: u8| -> u8 { (s + 4 - first_dealer) % 4 };
    let honba_i = honba as i32;
    let kyotaku_pts = (kyotaku as i32) * 1000;

    #[inline]
    const fn ceil100(pts: i32) -> i32 {
        ((pts + 99) / 100) * 100
    }

    for w in 0..4u8 {
        let w_dealer = w == oya;
        for rel in 1..4u8 {
            let tgt = (w + rel) % 4;
            let t_dealer = tgt == oya;
            let tie_win = match tie_policy {
                TieBreakPolicy::InitialSeatOrder => init_wind(w) < init_wind(tgt),
                TieBreakPolicy::SplitRankWeights => false,
            };
            let gap = scores[w as usize] - scores[tgt as usize];
            let ahead = (gap > 0) || (gap == 0 && tie_win);
            if ahead {
                out[w as usize][(rel - 1) as usize] = [0, 0, 0];
                continue;
            }
            let mut best = [-1i8; 3];
            for (idx, &base) in REVERSAL_BASE_POINTS.iter().enumerate() {
                let single = ceil100(base);
                let dbl = ceil100(2 * base);
                let ron = ceil100(base * if w_dealer { 6 } else { 4 }) + 300 * honba_i;
                let w_tsumo = (if w_dealer { 3 * dbl } else { dbl + 2 * single }) + 300 * honba_i;
                let t_tsumo = (if w_dealer || t_dealer { dbl } else { single }) + 100 * honba_i;
                let gains = [
                    2 * ron + kyotaku_pts,
                    ron + kyotaku_pts,
                    w_tsumo + t_tsumo + kyotaku_pts,
                ];
                for r in 0..3 {
                    if best[r] != -1 {
                        continue;
                    }
                    let fg = gap + gains[r];
                    if fg > 0 || (fg == 0 && tie_win) {
                        best[r] = (1 + idx) as i8;
                    }
                }
            }
            out[w as usize][(rel - 1) as usize] = best;
        }
    }
    out
}

/// Ruleset-aware 15-tier point-reversal table supporting both 4-player Riichi and 3-player Sanma
/// (`honba_points = 200`, `tsumo_loss` vs Marudori, active seats `0..3` with `rel = 2` dummy `-1`).
pub fn compute_reversal_classes_for_rules(
    scores: &[i32; 4],
    oya: u8,
    kyoku_idx: u8,
    honba: u8,
    kyotaku: u8,
    rules: &RulesetConfig,
) -> [[[i8; 3]; 3]; 4] {
    if !rules.is_sanma() && rules.honba_points == 300 {
        return compute_reversal_classes(scores, oya, kyoku_idx, honba, kyotaku, rules.tie_break);
    }

    let mut out = [[[-1i8; 3]; 3]; 4];
    let p_u8 = rules.active_players() as u8;
    let first_dealer = (oya + p_u8 - (kyoku_idx % p_u8)) % p_u8;
    let init_wind = |s: u8| -> u8 { (s + p_u8 - first_dealer) % p_u8 };
    let honba_pts = rules.honba_points * (honba as i32);
    let honba_each = honba_pts / ((p_u8 as i32) - 1).max(1);
    let kyotaku_pts = (kyotaku as i32) * 1000;

    #[inline]
    const fn ceil100(pts: i32) -> i32 {
        ((pts + 99) / 100) * 100
    }

    for w in 0..p_u8 {
        let w_dealer = w == oya;
        for rel in 1..p_u8 {
            let tgt = (w + rel) % p_u8;
            let t_dealer = tgt == oya;
            let tie_win = match rules.tie_break {
                TieBreakPolicy::InitialSeatOrder => init_wind(w) < init_wind(tgt),
                TieBreakPolicy::SplitRankWeights => false,
            };
            let gap = scores[w as usize] - scores[tgt as usize];
            let ahead = (gap > 0) || (gap == 0 && tie_win);
            if ahead {
                out[w as usize][(rel - 1) as usize] = [0, 0, 0];
                continue;
            }
            let mut best = [-1i8; 3];
            for (idx, &base) in REVERSAL_BASE_POINTS.iter().enumerate() {
                let single = ceil100(base);
                let dbl = ceil100(2 * base);
                let ron = ceil100(base * if w_dealer { 6 } else { 4 }) + honba_pts;
                let (w_tsumo, t_tsumo) = if p_u8 == 3 {
                    if rules.tsumo_loss {
                        let wt = (if w_dealer { 2 * dbl } else { dbl + single }) + 2 * honba_each;
                        let tt = (if w_dealer || t_dealer { dbl } else { single }) + honba_each;
                        (wt, tt)
                    } else if w_dealer {
                        let pay = dbl + ceil100(dbl / 2) + honba_each;
                        (2 * pay, pay)
                    } else {
                        let ko_extra = (single / 200) * 100;
                        let oya_extra = single - ko_extra;
                        let oya_pay = dbl + oya_extra + honba_each;
                        let ko_pay = single + ko_extra + honba_each;
                        (oya_pay + ko_pay, if t_dealer { oya_pay } else { ko_pay })
                    }
                } else {
                    let wt = (if w_dealer { 3 * dbl } else { dbl + 2 * single }) + 3 * honba_each;
                    let tt = (if w_dealer || t_dealer { dbl } else { single }) + honba_each;
                    (wt, tt)
                };
                let gains = [
                    2 * ron + kyotaku_pts,
                    ron + kyotaku_pts,
                    w_tsumo + t_tsumo + kyotaku_pts,
                ];
                for r in 0..3 {
                    if best[r] != -1 {
                        continue;
                    }
                    let fg = gap + gains[r];
                    if fg > 0 || (fg == 0 && tie_win) {
                        best[r] = (1 + idx) as i8;
                    }
                }
            }
            out[w as usize][(rel - 1) as usize] = best;
        }
    }
    out
}

/// Stack-allocated `K = 39` entity frame for `Janri v2` Field-Time Transformer (`FTT`).
#[derive(Clone, Copy, Debug)]
pub struct V2EntityObs {
    /// Discrete token IDs (`[39, 76]`, `i16` in `0..V2_CELL_VOCAB` or `-1` absent).
    pub cells: [[i16; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
    /// Lossless continuous numerical features (`[39, 16]`, `f32`).
    pub cont: [[f32; V2_CONT_DIM]; V2_NUM_ENTITIES],
    /// Exact QRE exploration temperature `alpha` coupled to this frame (`ln(alpha)` also stored in `cont[38][14]`).
    pub alpha: f32,
}

impl Default for V2EntityObs {
    fn default() -> Self {
        Self {
            cells: [[V2_ABSENT_CELL; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
            cont: [[0.0f32; V2_CONT_DIM]; V2_NUM_ENTITIES],
            alpha: 0.003,
        }
    }
}

impl V2EntityObs {
    /// Update both the raw temperature scalar `self.alpha` and the centered register feature
    /// `cont[38][14] = ln(alpha) - ln(V2_DEFAULT_ALPHA_OBS)`.
    #[inline]
    pub fn set_alpha(&mut self, alpha: f32) {
        let safe = alpha.clamp(1e-5, 1.0);
        self.alpha = safe;
        self.cont[38][14] = safe.ln() - crate::spec::V2_DEFAULT_ALPHA_OBS.ln();
    }

    #[inline]
    pub fn encode(
        kyoku: &KyokuState,
        viewer_seat: u8,
        cond: V2RewardCond,
        alpha: f32,
        awaiting_daiminkan_noop: bool,
    ) -> Self {
        Self::encode_with_dp(
            kyoku,
            viewer_seat,
            cond,
            alpha,
            awaiting_daiminkan_noop,
            None,
        )
    }

    #[inline]
    pub fn encode_with_dp(
        kyoku: &KyokuState,
        viewer_seat: u8,
        cond: V2RewardCond,
        alpha: f32,
        awaiting_daiminkan_noop: bool,
        precomputed_dist: Option<&PrivateDistanceResult>,
    ) -> Self {
        let mut obs = Self::default();
        encode_v2_entity_obs_with_dp_into(
            kyoku,
            viewer_seat,
            cond,
            alpha,
            awaiting_daiminkan_noop,
            precomputed_dist,
            &mut obs,
        );
        obs
    }
}

#[inline]
const fn is_five_type(t: usize) -> bool {
    t == 4 || t == 13 || t == 22
}

#[inline]
fn hand_class_for_type(hand: &janri_shanten::HandCounts, t: usize) -> i32 {
    let total = hand.counts[t] as i32;
    let red = match t {
        4 => i32::from(hand.aka[0]),
        13 => i32::from(hand.aka[1]),
        22 => i32::from(hand.aka[2]),
        _ => 0,
    };
    let ord = (total - red).max(0);
    ord + 5 * red
}

#[inline]
fn tile_flag_class(opt: Option<(Tile34, bool)>, t: usize, red_val: i32) -> i32 {
    match opt {
        Some((tile, is_aka)) if tile.index() == t => {
            if is_aka {
                red_val
            } else {
                1
            }
        }
        _ => 0,
    }
}

/// Compute viewer-independent public dead tile counts `[u8; 34]` across uncalled rivers,
/// exposed melds / closed kans, extracted Sanma Kitas (`4z`), Sanma `2m..8m`, and revealed Dora indicators.
pub fn compute_public_dead_counts(kyoku: &KyokuState) -> [u8; 34] {
    let is_sanma = kyoku.rules.is_sanma();
    let p_cnt = kyoku.rules.active_players();
    let mut dead = [0u8; 34];
    if is_sanma {
        dead[1..=7].fill(4);
    }
    for pl in &kyoku.players[..p_cnt] {
        for d in &pl.discards {
            if !d.was_called {
                let tt = d.tile.index();
                dead[tt] = dead[tt].saturating_add(1);
            }
        }
        if is_sanma && pl.kita_count > 0 {
            dead[30] = dead[30].saturating_add(pl.kita_count);
        }
        for mi in pl.melds.iter().take(4) {
            match mi.kind {
                MeldKind::Chi => {
                    let base = mi.base_tile.index();
                    for off in 0..3 {
                        let t = base + off;
                        if t < 27 {
                            dead[t] = dead[t].saturating_add(1);
                        }
                    }
                }
                MeldKind::Pon => {
                    let t = mi.base_tile.index();
                    dead[t] = dead[t].saturating_add(3);
                }
                MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                    let t = mi.base_tile.index();
                    dead[t] = dead[t].saturating_add(4);
                }
            }
        }
    }
    for &ind in kyoku.dora_indicators.iter().take(5) {
        let tt = ind.index();
        dead[tt] = dead[tt].saturating_add(1);
    }
    dead
}

/// Zero-allocation encoder writing a single `K = 39` FTT frame into `out`.
#[inline]
pub fn encode_v2_entity_obs_into(
    kyoku: &KyokuState,
    viewer_u8: u8,
    cond: V2RewardCond,
    alpha: f32,
    awaiting_daiminkan_noop: bool,
    out: &mut V2EntityObs,
) {
    encode_v2_entity_obs_with_dp_into(
        kyoku,
        viewer_u8,
        cond,
        alpha,
        awaiting_daiminkan_noop,
        None,
        out,
    );
}

/// Zero-allocation encoder writing a single `K = 39` FTT frame into `out`, optionally reusing
/// a precomputed `PrivateDistanceResult` for `viewer_u8` during whole-table tick expansion.
#[allow(clippy::too_many_lines, clippy::needless_range_loop)]
pub fn encode_v2_entity_obs_with_dp_into(
    kyoku: &KyokuState,
    viewer_u8: u8,
    cond: V2RewardCond,
    alpha: f32,
    awaiting_daiminkan_noop: bool,
    precomputed_dist: Option<&PrivateDistanceResult>,
    out: &mut V2EntityObs,
) {
    let rank_weights = cond.rank_weights;
    out.cells = [[V2_ABSENT_CELL; V2_MAX_SLOTS]; V2_NUM_ENTITIES];
    out.cont = [[0.0f32; V2_CONT_DIM]; V2_NUM_ENTITIES];
    let safe_alpha = alpha.clamp(1e-5, 1.0);
    out.alpha = safe_alpha;

    let is_sanma = kyoku.rules.is_sanma();
    let p_cnt = kyoku.rules.active_players();
    let p_u8 = p_cnt as u8;
    let viewer = (viewer_u8 % p_u8) as usize;
    let rel_seat = |rel: usize| -> usize { (viewer + rel) % p_cnt };
    let first_dealer = (kyoku.oya + p_u8 - (kyoku.kyoku_idx % p_u8)) % p_u8;
    let init_wind = |s: usize| -> i32 { ((s as u8 + p_u8 - first_dealer) % p_u8) as i32 };

    // 1. Precompute public river, meld, Kita, and dead-tile counts across active seats (`0..p_cnt`).
    let mut tedashi = [[0i32; 34]; 4];
    let mut tsumogiri = [[0i32; 34]; 4];
    let mut called_away = [[0i32; 34]; 4];
    let mut riichi_discard = [[0i32; 34]; 4];
    let mut discard_types = [[false; 34]; 4];
    let mut after_riichi = [[false; 34]; 4];
    let mut since_discard = [[false; 34]; 4];
    let mut short_rec = [[0.0f32; 34]; 4];
    let mut long_rec = [[0.0f32; 34]; 4];

    let mut meld_cls = [[[0i32; 34]; 4]; 4];
    let mut meld_hand = [[[0i32; 34]; 4]; 4];
    let mut dead_outside_viewer_hand = [0u8; 34];
    let mut visible_all = kyoku.players[viewer].hand.counts;
    if is_sanma {
        for t in 1..=7 {
            dead_outside_viewer_hand[t] = 4;
            visible_all[t] = 4;
        }
    }

    let cur_turn = kyoku.global_turn_counter;
    let mut riichi_turn = [None::<u8>; 4];
    let mut last_own_discard_turn = [None::<u8>; 4];
    for s in 0..p_cnt {
        for d in &kyoku.players[s].discards {
            if d.is_riichi_declare && riichi_turn[s].is_none() {
                riichi_turn[s] = Some(d.turn_idx);
            }
            last_own_discard_turn[s] = Some(d.turn_idx);
        }
    }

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

    for s in 0..p_cnt {
        let pl = &kyoku.players[s];
        for d in &pl.discards {
            let tt = d.tile.index();
            let red = d.is_aka && is_five_type(tt);
            let cls_add = 1 + if red { 4 } else { 0 };
            discard_types[s][tt] = true;
            if d.tsumogiri {
                tsumogiri[s][tt] += cls_add;
            } else {
                tedashi[s][tt] += cls_add;
            }
            if d.was_called {
                called_away[s][tt] += cls_add;
            } else {
                dead_outside_viewer_hand[tt] = dead_outside_viewer_hand[tt].saturating_add(1);
                visible_all[tt] = visible_all[tt].saturating_add(1);
            }
            if d.is_riichi_declare {
                riichi_discard[s][tt] |= if red { 2 } else { 1 };
            }

            let dt = cur_turn.saturating_sub(d.turn_idx.saturating_add(1)) as f32;
            let sr = (-dt / 6.0).exp();
            let lr = (-dt / 18.0).exp();
            if sr > short_rec[s][tt] {
                short_rec[s][tt] = sr;
            }
            if lr > long_rec[s][tt] {
                long_rec[s][tt] = lr;
            }

            for other in 0..p_cnt {
                if let Some(rt) = riichi_turn[other]
                    && d.turn_idx >= rt
                {
                    // Note: in `after_riichi`, the declaration tile itself (`d.turn_idx == rt && other == s`)
                    // and all subsequent discards by anyone are safe against `other`'s riichi
                    if other == s || d.turn_idx > rt {
                        after_riichi[other][tt] = true;
                    }
                }
                if other != s
                    && let Some(lt) = last_own_discard_turn[other]
                    && d.turn_idx > lt
                {
                    since_discard[other][tt] = true;
                }
            }
        }

        if is_sanma && pl.kita_count > 0 {
            dead_outside_viewer_hand[30] =
                dead_outside_viewer_hand[30].saturating_add(pl.kita_count);
            visible_all[30] = visible_all[30].saturating_add(pl.kita_count);
            for &kt in &pl.kita_turns {
                if Some((s, kt)) == pending_claim_kita {
                    continue;
                }
                for other in 0..p_cnt {
                    // Include `other == s` for `after_riichi`: post-riichi self-`Kita` is 100% Genbutsu
                    // against `s` (not covered by `discards`). Keep `since_discard` strictly `other != s`.
                    if let Some(rt) = riichi_turn[other]
                        && kt > rt
                    {
                        after_riichi[other][30] = true;
                    }
                    if other != s
                        && let Some(lt) = last_own_discard_turn[other]
                        && kt > lt
                    {
                        since_discard[other][30] = true;
                    }
                }
            }
        }

        for (m, mi) in pl.melds.iter().take(4).enumerate() {
            match mi.kind {
                MeldKind::Chi => {
                    let base = mi.base_tile.index();
                    let called_t = mi.called_tile.unwrap_or(mi.base_tile).index();
                    let contains_red = mi.aka_count > 0;
                    for off in 0..3 {
                        let t = base + off;
                        if t >= 27 {
                            continue;
                        }
                        dead_outside_viewer_hand[t] = dead_outside_viewer_hand[t].saturating_add(1);
                        visible_all[t] = visible_all[t].saturating_add(1);
                        let is_red = contains_red && is_five_type(t);
                        meld_cls[s][m][t] = 1 + if is_red { 5 } else { 0 };
                        let c_val = if t == called_t {
                            1 + if mi.called_is_aka && is_five_type(t) {
                                4
                            } else {
                                0
                            }
                        } else {
                            0
                        };
                        meld_hand[s][m][t] = 1 + if is_red { 4 } else { 0 } - c_val;
                    }
                }
                MeldKind::Pon => {
                    let t = mi.base_tile.index();
                    dead_outside_viewer_hand[t] = dead_outside_viewer_hand[t].saturating_add(3);
                    visible_all[t] = visible_all[t].saturating_add(3);
                    let is_red = mi.aka_count > 0 && is_five_type(t);
                    meld_cls[s][m][t] = 3 + if is_red { 5 } else { 0 };
                    let c_val = 1 + if mi.called_is_aka && is_five_type(t) {
                        4
                    } else {
                        0
                    };
                    meld_hand[s][m][t] = 3 + if is_red { 4 } else { 0 } - c_val;
                }
                MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                    let t = mi.base_tile.index();
                    dead_outside_viewer_hand[t] = dead_outside_viewer_hand[t].saturating_add(4);
                    visible_all[t] = visible_all[t].saturating_add(4);
                    let is_closed = mi.kind == MeldKind::Ankan;
                    let has_rule_aka = !(is_sanma && t < 9)
                        && mi
                            .base_tile
                            .aka_slot()
                            .is_some_and(|slot| kyoku.rules.aka_fives[slot]);
                    let is_red = is_five_type(t) && has_rule_aka; // All 4 copies of an aka-enabled 5-tile contain the red five
                    meld_cls[s][m][t] =
                        (if is_closed { 5 } else { 4 }) + if is_red { 5 } else { 0 };
                    if is_closed {
                        meld_hand[s][m][t] = 4 + if is_red { 4 } else { 0 };
                    } else if mi.kind == MeldKind::Kakan {
                        let hr = is_red && !mi.called_is_aka;
                        meld_hand[s][m][t] = 3 + if hr { 4 } else { 0 };
                    } else {
                        let c_val = 1 + if mi.called_is_aka && is_five_type(t) {
                            4
                        } else {
                            0
                        };
                        meld_hand[s][m][t] = 4 + if is_red { 4 } else { 0 } - c_val;
                    }
                }
            }
        }
    }

    // 2. Dora indicators & multipliers (respecting pending kan dora).
    let mut ind_counts = [0i32; 34];
    let mut dora_mult = [0i32; 34];
    for &ind in kyoku.dora_indicators.iter().take(5) {
        let tt = ind.index();
        let is_aka = ind
            .aka_slot()
            .is_some_and(|slot| (kyoku.dora_indicator_aka_mask & (1u8 << slot)) != 0);
        ind_counts[tt] += 1 + if is_aka { 4 } else { 0 };
        dead_outside_viewer_hand[tt] = dead_outside_viewer_hand[tt].saturating_add(1);
        visible_all[tt] = visible_all[tt].saturating_add(1);
        let dt = ind
            .dora_from_indicator_for_players(kyoku.rules.num_players)
            .index();
        dora_mult[dt] += 1;
    }

    // 3. Not-public & viewer unseen counts.
    let total_kita_i32 = if is_sanma {
        kyoku.total_kita() as i32
    } else {
        0
    };
    let mut not_public = [0i32; 34];
    for t in 0..34 {
        if is_sanma && (1..=7).contains(&t) {
            not_public[t] = 0;
            continue;
        }
        let has_red = !(is_sanma && t < 9)
            && Tile34(t as u8)
                .aka_slot()
                .is_some_and(|slot| kyoku.rules.aka_fives[slot]);
        let mut played = 0i32;
        for s in 0..p_cnt {
            played += tedashi[s][t] + tsumogiri[s][t];
            for m in 0..4 {
                played += meld_hand[s][m][t];
            }
        }
        let kita_sub = if is_sanma && t == 30 {
            total_kita_i32
        } else {
            0
        };
        let np = (4 + if has_red { 4 } else { 0 }) - played - ind_counts[t] - kita_sub;
        not_public[t] = np.max(0);
    }

    let vs = &kyoku.players[viewer];
    let local_dist;
    let dist: &PrivateDistanceResult = match precomputed_dist {
        Some(d) => d,
        None => {
            local_dist = compute_private_distances_public_capped(
                &vs.hand.counts,
                &vs.melds,
                &dead_outside_viewer_hand,
                kyoku.seat_wind(viewer_u8),
                kyoku.round_wind,
            );
            &local_dist
        }
    };

    let v_hand_size = vs.hand.total_tiles() as i32;
    let v_kind = i32::from(v_hand_size % 3 == 2);
    let mut viewer_hand_cls = [0i32; 34];
    let mut viewer_unseen_cls = [0i32; 34];
    let mut viewer_unseen_copies = [0i32; 34];
    let mut viewer_seen_bits = 0u64;
    let mut viewer_orphan_types = 0i32;

    for t in 0..34 {
        viewer_hand_cls[t] = hand_class_for_type(&vs.hand, t);
        if discard_types[viewer][t] {
            viewer_seen_bits |= 1u64 << t;
        }
        let ucls = (not_public[t] - viewer_hand_cls[t]).max(0);
        viewer_unseen_cls[t] = ucls;
        viewer_unseen_copies[t] = ((ucls % 5) + (ucls / 5)).max(0);
        if Tile34(t as u8).is_terminal_or_honor() && vs.hand.counts[t] > 0 {
            viewer_orphan_types += 1;
        }
    }

    const SANMA_VALID_WAIT_MASK: u64 = !0b1111_1110u64; // exclude non-existent 2m..=8m (bits 1..=7) in 3P Sanma
    let valid_wait_domain = if is_sanma {
        SANMA_VALID_WAIT_MASK
    } else {
        !0u64
    };
    let struct_waits_current = dist.raw_waits_current & valid_wait_domain;

    let pass_fur = vs.furiten.temp_furiten || vs.furiten.riichi_furiten;
    let perm_fur = vs.furiten.riichi_furiten
        || (vs.furiten.temp_furiten && (vs.is_riichi || vs.reach_declared));
    let pre_draw_furiten = (struct_waits_current & viewer_seen_bits) != 0;
    let mut viewer_furiten = [0i32; 34];
    for t in 0..34 {
        if dist.tile_struct[t][0] < 0 {
            viewer_furiten[t] = -1;
        } else {
            let struct_after = dist.raw_waits_after_discard[t] & valid_wait_domain;
            let df = (struct_after & (viewer_seen_bits | (1u64 << t))) != 0;
            // On `v_kind == 1` (`SelfTurn` / `MeldDiscard`), `viewer_furiten[t]` encodes post-discard
            // furiten after discarding `t`; own discard always clears non-riichi `temp_furiten`.
            let fur = if v_kind == 0 {
                pre_draw_furiten || pass_fur
            } else {
                df || perm_fur
            };
            viewer_furiten[t] = v_kind * 2 + i32::from(fur);
        }
    }

    // 4. Per-seat meld statistics & S3-equivariant flush cues (never storing suit 0/1/2 on seat rows).
    let mut seat_has_suit = [[false; 3]; 4];
    let mut seat_has_honors = [false; 4];
    let mut seat_all_simples = [true; 4];
    let mut seat_all_pungs = [true; 4];
    let mut seat_m_yakuhai = [0i32; 4];
    let mut seat_m_dora = [0i32; 4];
    let mut seat_suit_pattern = [0i32; 4];
    let mut seat_nagashi_possible = [true; 4];

    for s in 0..p_cnt {
        let pl = &kyoku.players[s];
        seat_nagashi_possible[s] = kyoku.rules.nagashi_mangan
            && !pl.any_discard_called
            && pl.discards.iter().all(|d| d.tile.is_terminal_or_honor());

        let mut m_counts = [0i32; 34];
        let mut m_red = 0i32;
        for m in 0..pl.melds.len().min(4) {
            for t in 0..34 {
                let mc = meld_cls[s][m][t];
                if mc <= 0 {
                    continue;
                }
                let red = i32::from(mc >= 6);
                let base = mc - 5 * red;
                m_counts[t] += if base == 5 { 4 } else { base };
                m_red += red;
            }
            let mi = &pl.melds[m];
            if mi.kind == MeldKind::Chi {
                seat_all_pungs[s] = false;
            } else {
                let tt = mi.base_tile.index();
                if tt >= 31 {
                    seat_m_yakuhai[s] += 1;
                }
                if tt == 27 + (kyoku.seat_wind(s as u8) as usize) {
                    seat_m_yakuhai[s] += 1;
                }
                if tt == 27 + (kyoku.round_wind as usize) {
                    seat_m_yakuhai[s] += 1;
                }
            }
        }
        let mut m_dora = m_red;
        for t in 0..34 {
            if m_counts[t] == 0 {
                continue;
            }
            if t < 27 {
                seat_has_suit[s][t / 9] = true;
                if t % 9 == 0 || t % 9 == 8 {
                    seat_all_simples[s] = false;
                }
            } else {
                seat_has_honors[s] = true;
                seat_all_simples[s] = false;
            }
            m_dora += m_counts[t] * dora_mult[t];
        }
        if is_sanma {
            m_dora += (pl.kita_count as i32) * (1 + dora_mult[30]);
        }
        seat_m_dora[s] = m_dora;

        let suit_sum = i32::from(seat_has_suit[s][0])
            + i32::from(seat_has_suit[s][1])
            + i32::from(seat_has_suit[s][2]);
        seat_suit_pattern[s] = if pl.melds.is_empty() {
            0
        } else if suit_sum >= 2 {
            1
        } else if suit_sum == 1 {
            if seat_has_honors[s] { 2 } else { 3 }
        } else {
            4
        };
    }

    // 5. Phase, focus, claimable tile, and tactical defense channels.
    let (phase_kind, focus_seat, turn_kind, claim_opt) = if awaiting_daiminkan_noop {
        let actor = match kyoku.phase {
            DecisionPhase::SelfTurn { actor } => actor as usize,
            _ => kyoku.oya as usize,
        };
        (0i32, actor, 0i32, None)
    } else {
        match kyoku.phase {
            DecisionPhase::SelfTurn { actor } => {
                let tk = if kyoku.is_rinshan_turn { 2 } else { 1 };
                (0, actor as usize, tk, None)
            }
            DecisionPhase::MeldDiscard { actor } => (0, actor as usize, 3, None),
            DecisionPhase::ReachDiscard { actor } => (0, actor as usize, 4, None),
            DecisionPhase::KanSelect { actor } => (0, actor as usize, 1, None),
            DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                is_kakan,
                is_ankan,
                is_kita,
            } => {
                let pk = if is_kakan || is_ankan || is_kita {
                    2
                } else {
                    1
                };
                (pk, discarder as usize, 0, Some((tile, is_aka)))
            }
            DecisionPhase::Finished => (3, kyoku.oya as usize, 0, None),
        }
    };

    let turn_phase = phase_kind == 0;
    let viewer_is_focus = focus_seat == viewer;
    let viewer_nag_alive = seat_nagashi_possible[viewer];
    let claim_nag_active =
        phase_kind == 1 && claim_opt.is_some() && seat_nagashi_possible[focus_seat];
    let claim_tt = claim_opt.map(|(t, _)| t.index());

    let mut opp_genbutsu = [0u64; 3];
    let mut opp_suji = [[0.0f32; 34]; 3];
    let mut opp_matagi_ura = [[0.0f32; 34]; 3];
    let mut opp_prox = [[0.0f32; 34]; 3];
    for r in 1..p_cnt {
        let s = rel_seat(r);
        let gm = compute_genbutsu_mask(kyoku, s as u8);
        opp_genbutsu[r - 1] = gm;
        opp_suji[r - 1] = compute_suji_scores(gm);
        opp_matagi_ura[r - 1] = compute_matagi_ura_suji_danger(kyoku, s as u8, gm, &visible_all);
        opp_prox[r - 1] = compute_last_tedashi_proximity(kyoku, s as u8, gm);
    }
    let (kabe_nc, kabe_oc) = compute_kabe_barriers(&visible_all);

    // Precompute places, tie-split weights, and reversal table before tile continuous features (`tc[22..24]`).
    let mut places = [0i32; 4];
    let mut tie_mean_w = [0.0f32; 4];
    match kyoku.rules.tie_break {
        TieBreakPolicy::InitialSeatOrder => {
            for s in 0..p_cnt {
                let mut p = 0i32;
                for o in 0..p_cnt {
                    if kyoku.scores[o] > kyoku.scores[s]
                        || (kyoku.scores[o] == kyoku.scores[s] && init_wind(o) < init_wind(s))
                    {
                        p += 1;
                    }
                }
                places[s] = p;
                tie_mean_w[s] = rank_weights.0[p as usize];
            }
        }
        TieBreakPolicy::SplitRankWeights => {
            for s in 0..p_cnt {
                let mut higher = 0usize;
                let mut equal = 0usize;
                for o in 0..p_cnt {
                    if kyoku.scores[o] > kyoku.scores[s] {
                        higher += 1;
                    } else if kyoku.scores[o] == kyoku.scores[s] {
                        equal += 1;
                    }
                }
                places[s] = higher as i32;
                let sum_w: f32 = (higher..(higher + equal)).map(|r| rank_weights.0[r]).sum();
                tie_mean_w[s] = sum_w / (equal.max(1) as f32);
            }
        }
    }
    let rev_cls = compute_reversal_classes_for_rules(
        &kyoku.scores,
        kyoku.oya,
        kyoku.kyoku_idx,
        kyoku.honba,
        kyoku.kyotaku,
        &kyoku.rules,
    );

    // Precompute viewer baseline dora/aka/kita and minimum required reversal tier for `tc[22..24]`.
    let viewer_can_riichi = (kyoku.rules.allow_riichi_below_1000 || kyoku.scores[viewer] >= 1000)
        && vs.is_menzen()
        && !vs.is_riichi
        && !vs.reach_declared
        && kyoku.live_remaining >= p_u8;
    let viewer_has_riichi = vs.is_riichi || vs.reach_declared;
    let viewer_menzen = vs.is_menzen();
    let mut viewer_total_dora = seat_m_dora[viewer];
    for tt in 0..34 {
        viewer_total_dora += (vs.hand.counts[tt] as i32) * dora_mult[tt];
    }
    for suit in 0..3 {
        if vs.hand.aka[suit] {
            viewer_total_dora += 1;
        }
    }

    let is_split_tie = kyoku.rules.tie_break == TieBreakPolicy::SplitRankWeights;
    let mut has_higher_or_tied_opp = false;
    let mut min_req_tier = i32::MAX;
    for o in 0..p_cnt {
        if o == viewer {
            continue;
        }
        let needs_pass = kyoku.scores[o] > kyoku.scores[viewer]
            || (is_split_tie && kyoku.scores[o] == kyoku.scores[viewer]);
        if needs_pass {
            has_higher_or_tied_opp = true;
            let rel_o = (o + p_cnt - viewer) % p_cnt;
            let routes = rev_cls[viewer][rel_o - 1];
            for &cls in &routes {
                if cls > 0 {
                    min_req_tier = min_req_tier.min(cls as i32);
                } else if cls == 0 {
                    min_req_tier = min_req_tier.min(1);
                }
            }
        }
    }

    let base_points_for_han = |han: i32, fu: i32| -> i32 {
        if han <= 0 {
            return 0;
        }
        if han >= 13 && kyoku.rules.scoring.kazoe_yakuman {
            8000
        } else if han >= 11 {
            6000
        } else if han >= 8 {
            4000
        } else if han >= 6 {
            3000
        } else if han >= 5 {
            2000
        } else {
            let bp = fu * (1 << (2 + han));
            if bp >= 2000
                || (kyoku.rules.scoring.kiriage_mangan
                    && ((han == 4 && fu == 30) || (han == 3 && fu == 60)))
            {
                2000
            } else {
                bp
            }
        }
    };
    let tier_1based_from_bp = |bp: i32| -> i32 {
        if bp <= 0 {
            return 0;
        }
        for (idx, &tbp) in REVERSAL_BASE_POINTS.iter().enumerate() {
            if bp <= tbp {
                return (1 + idx) as i32;
            }
        }
        15
    };

    #[inline(always)]
    fn write_cell(
        cells: &mut [[i16; V2_MAX_SLOTS]; V2_NUM_ENTITIES],
        row: usize,
        col: usize,
        cat: i32,
        off: i16,
        max_cat: usize,
    ) {
        if cat >= 0 {
            let c = (cat as usize).min(max_cat - 1) as i16;
            cells[row][col] = off + c;
        }
    }

    // 6. Populate Tile Entities `0..34` (`76` discrete slots + `16` continuous floats).
    for t in 0..34 {
        let mut col = 0usize;
        let mut w = |cat: i32| {
            write_cell(
                &mut out.cells,
                t,
                col,
                cat,
                V2_TILE_OFFSETS[col],
                V2_TILE_SLOT_SIZES[col],
            );
            col += 1;
        };

        w(viewer_hand_cls[t]);
        w(i32::from(
            pass_fur && ((struct_waits_current >> t) & 1) != 0,
        ));
        for f in 0..NUM_DISTANCE_FAMILIES {
            w(dist.tile_struct[t][f] as i32);
        }
        w(viewer_furiten[t]);

        let disc_ok = v_kind == 1 && vs.hand.counts[t] > 0;
        let nag_after = if disc_ok {
            if viewer_nag_alive {
                if Tile34(t as u8).is_terminal_or_honor() {
                    2
                } else {
                    1
                }
            } else {
                0
            }
        } else {
            -1
        };
        w(nag_after);

        let wc = if disc_ok {
            let mut live_sum = 0i32;
            let wm = dist.waits_after_discard[t];
            for wait_t in 0..34 {
                if ((wm >> wait_t) & 1) != 0 {
                    live_sum += viewer_unseen_copies[wait_t];
                }
            }
            live_sum.min(8)
        } else {
            -1
        };
        w(wc);

        for rel in 0..4 {
            if rel < p_cnt {
                let s = rel_seat(rel);
                for m in 0..4 {
                    w(meld_cls[s][m][t]);
                }
            } else {
                for _m in 0..4 {
                    w(-1);
                }
            }
        }
        for rel in 0..4 {
            w(if rel < p_cnt {
                tedashi[rel_seat(rel)][t]
            } else {
                -1
            });
        }
        for rel in 0..4 {
            w(if rel < p_cnt {
                tsumogiri[rel_seat(rel)][t]
            } else {
                -1
            });
        }
        for rel in 0..4 {
            w(if rel < p_cnt {
                i32::from(after_riichi[rel_seat(rel)][t])
            } else {
                -1
            });
        }
        for rel in 0..4 {
            w(if rel < p_cnt {
                i32::from(since_discard[rel_seat(rel)][t])
            } else {
                -1
            });
        }
        // Slots `53..57` (`revealed_at_end`, capacity 9 each):
        // - 4P: strictly `0` during active play (100% bit-identical);
        // - 3P Sanma: on `4z` (`t == 30`), stores per-relative-seat `kita_count` (`0..=4`) for `rel in 0..3` and `-1` for `rel == 3`.
        for rel in 0..4 {
            if is_sanma {
                if rel < 3 {
                    if t == 30 {
                        w((kyoku.players[rel_seat(rel)].kita_count as i32).min(8));
                    } else {
                        w(0);
                    }
                } else {
                    w(-1);
                }
            } else {
                w(0);
            }
        }
        let drawn_cls = if turn_phase && viewer_is_focus && !awaiting_daiminkan_noop {
            tile_flag_class(vs.last_drawn, t, 2)
        } else {
            0
        };
        w(drawn_cls);
        w(tile_flag_class(claim_opt, t, 2));
        w(viewer_unseen_cls[t]);
        w(not_public[t]);
        w(dora_mult[t].min(4));
        w(0); // won_tile (`0` during active play)
        w(i32::from(claim_nag_active && claim_tt == Some(t)));
        for rel in 0..4 {
            w(if rel < p_cnt {
                riichi_discard[rel_seat(rel)][t].min(2)
            } else {
                -1
            });
        }
        for rel in 0..4 {
            w(if rel < p_cnt {
                called_away[rel_seat(rel)][t]
            } else {
                -1
            });
        }
        // Slots `72..76`: per-relative-seat suit-equivariant flush/suit-meld projection.
        for rel in 0..4 {
            if rel < p_cnt {
                let s = rel_seat(rel);
                let cue = if kyoku.players[s].melds.is_empty() {
                    0
                } else if t < 27 {
                    let my_suit = t / 9;
                    let this_s = seat_has_suit[s][my_suit];
                    let other_s =
                        seat_has_suit[s][(my_suit + 1) % 3] || seat_has_suit[s][(my_suit + 2) % 3];
                    if other_s {
                        1
                    } else if this_s {
                        if seat_has_honors[s] { 2 } else { 3 }
                    } else {
                        4 // honors-only melds
                    }
                } else {
                    seat_suit_pattern[s]
                };
                w(cue);
            } else {
                w(-1);
            }
        }
        debug_assert_eq!(col, V2_TILE_SLOTS);

        // Tile continuous features `[0..24]`:
        let tc = &mut out.cont[t];
        for r in 0..3 {
            tc[r] = if ((opp_genbutsu[r] >> t) & 1) != 0 {
                1.0
            } else {
                0.0
            };
            tc[3 + r] = opp_suji[r][t];
        }
        tc[6] = kabe_nc[t];
        tc[7] = kabe_oc[t];
        for rel in 0..p_cnt {
            tc[8 + rel] = short_rec[rel_seat(rel)][t];
            tc[12 + rel] = long_rec[rel_seat(rel)][t];
        }
        for r in 0..3 {
            tc[16 + r] = opp_matagi_ura[r][t];
            tc[19 + r] = opp_prox[r][t];
        }
        if disc_ok {
            let aka_lost =
                i32::from(t < 27 && t % 9 == 4 && vs.hand.aka[t / 9] && vs.hand.counts[t] == 1);
            let rem_dora = (viewer_total_dora - dora_mult[t] - aka_lost).max(0);
            let mut best_dist = i32::MAX;
            let mut best_bp = 0i32;
            for f in 0..NUM_DISTANCE_FAMILIES {
                let cat = dist.tile_struct[t][f];
                if !(0..18).contains(&cat) {
                    continue;
                }
                let rem_draws = (cat % 9) as i32;
                let (family_yaku_han, family_fu, is_yakuman) = match f {
                    0 => {
                        if viewer_has_riichi || viewer_can_riichi {
                            (1, 30, false)
                        } else {
                            continue;
                        }
                    }
                    1 => {
                        if viewer_menzen {
                            (2, 25, false)
                        } else {
                            continue;
                        }
                    }
                    2 => {
                        if viewer_menzen || kyoku.rules.scoring.allow_kuitan {
                            (1, 30, false)
                        } else {
                            continue;
                        }
                    }
                    3 => (1, 30, false),
                    4 => {
                        if viewer_menzen {
                            (1, 20, false)
                        } else {
                            continue;
                        }
                    }
                    5 => (if viewer_menzen { 3 } else { 2 }, 30, false),
                    6 => (if viewer_menzen { 6 } else { 5 }, 30, false),
                    7 => (2, 30, false),
                    8 => (if viewer_menzen { 2 } else { 1 }, 30, false),
                    9 => (if viewer_menzen { 2 } else { 1 }, 30, false),
                    10 => (if viewer_menzen { 2 } else { 1 }, 30, false),
                    11 => (2, 30, false),
                    12 => {
                        if viewer_menzen {
                            (1, 30, false)
                        } else {
                            continue;
                        }
                    }
                    13 => (2, 30, false),
                    14 => (2, 30, false),
                    15 => (13, 30, true),
                    _ => continue,
                };
                let bp = if is_yakuman {
                    8000
                } else {
                    let riichi_bonus = if f != 0 && (viewer_has_riichi || viewer_can_riichi) {
                        1
                    } else {
                        0
                    };
                    base_points_for_han(family_yaku_han + riichi_bonus + rem_dora, family_fu)
                };
                if rem_draws < best_dist || (rem_draws == best_dist && bp > best_bp) {
                    best_dist = rem_draws;
                    best_bp = bp;
                }
            }
            let tier_1based = tier_1based_from_bp(best_bp);
            tc[22] = (tier_1based as f32) / 15.0;
            tc[23] = if tier_1based == 0 {
                0.0
            } else if !has_higher_or_tied_opp {
                1.0
            } else if min_req_tier == i32::MAX {
                0.0
            } else if tier_1based >= min_req_tier {
                1.0
            } else if tier_1based + 1 == min_req_tier {
                0.5
            } else {
                0.0
            };
        } else {
            tc[22] = 0.0;
            tc[23] = 0.0;
        }
    }

    // 7. Seat Entities `34..38` (in 3P, `entity 37` remains all `-1` / `0.0`).

    let fur_kind = if perm_fur {
        3
    } else if vs.furiten.temp_furiten {
        2
    } else if vs.furiten.is_discard_furiten(struct_waits_current) {
        1
    } else {
        0
    };

    let mut pao_feeder_mask = 0u8;
    for pl in &kyoku.players {
        for f in [
            pl.pao_daisangen,
            pl.pao_daisuushii,
            pl.pao_suukantsu,
            pl.pao_rinshan,
        ]
        .into_iter()
        .flatten()
        {
            if f < 4 {
                pao_feeder_mask |= 1u8 << f;
            }
        }
    }

    let rms_w = cond.rms_rank(kyoku.rules.num_players);
    let rms_total = cond.rms_total(kyoku.rules.num_players);
    let viewer_score = kyoku.scores[viewer] as f32;
    let ret_score = kyoku.rules.return_score as f32;
    let start_center = if is_sanma {
        kyoku.rules.start_score as f32
    } else {
        25_000.0
    };

    for rel in 0..p_cnt {
        let s = rel_seat(rel);
        let pl = &kyoku.players[s];
        let row = V2_TILE_ENTITIES + rel;
        let mut col = 0usize;
        let mut w = |cat: i32| {
            write_cell(
                &mut out.cells,
                row,
                col,
                cat,
                V2_SEAT_OFFSETS[col],
                V2_SEAT_SLOT_SIZES[col],
            );
            col += 1;
        };

        w(init_wind(s));
        w(kyoku.seat_wind(s as u8) as i32);
        w(i32::from(s == kyoku.oya as usize));
        w(places[s]);
        let r_state = if pl.is_riichi || pl.reach_declared {
            1 + i32::from(pl.is_double_riichi)
        } else {
            0
        };
        w(r_state);
        let r_elig = (kyoku.rules.allow_riichi_below_1000 || kyoku.scores[s] >= 1000)
            && pl.is_menzen()
            && !pl.is_riichi
            && !pl.reach_declared
            && kyoku.live_remaining >= p_u8;
        w(i32::from(r_elig));
        w(i32::from(pl.is_ippatsu));
        w(i32::from(pl.is_menzen()));
        w(pl.melds.len().min(4) as i32);
        let kan_cnt = pl.melds.iter().filter(|m| m.kind.is_kan()).count().min(4) as i32;
        w(kan_cnt);
        w((pl.discards.len() / 3).min(8) as i32);
        w(i32::from(turn_phase && s == focus_seat));

        // `$S_3$`-invariant meld summaries (zero suit ID 0/1/2)
        w(seat_suit_pattern[s]);
        w(i32::from(seat_all_simples[s]));
        w(i32::from(seat_all_pungs[s]));
        w(seat_m_yakuhai[s].min(5));
        w(seat_m_dora[s].min(23));
        w(i32::from(seat_nagashi_possible[s]));

        for o in 0..3 {
            for r in 0..3 {
                w(rev_cls[s][o][r] as i32);
            }
        }
        let has_pao = (pao_feeder_mask & (1u8 << s)) != 0
            || pl.pao_daisangen.is_some()
            || pl.pao_daisuushii.is_some()
            || pl.pao_suukantsu.is_some();
        w(i32::from(has_pao));

        if rel == 0 {
            for f in 0..NUM_DISTANCE_FAMILIES {
                w(dist.seat_yaku[f] as i32);
            }
            w(fur_kind);
        } else {
            col += NUM_DISTANCE_FAMILIES + 1;
        }
        debug_assert_eq!(col, V2_SEAT_SLOTS);

        // Lossless Continuous Seat Features `[0..16]` (full negative `< 0` score precision + cross-kyoku style profile):
        let sc = kyoku.scores[s] as f32;
        let diff = sc - viewer_score;
        let tie_val = if rel == 0 {
            1.0
        } else {
            match kyoku.rules.tie_break {
                TieBreakPolicy::InitialSeatOrder => {
                    if init_wind(s) < init_wind(viewer) {
                        1.0
                    } else {
                        0.0
                    }
                }
                TieBreakPolicy::SplitRankWeights => 0.5,
            }
        };
        let hist = &kyoku.table_history[s];
        let n_hist = hist.rounds_played as f32;
        let denom = n_hist + 4.0;
        let call_rate = ((hist.call_rounds as f32) + 4.0 * 0.32) / denom - 0.32;
        let riichi_rate = ((hist.riichi_rounds as f32) + 4.0 * 0.20) / denom - 0.20;
        let win_rate = ((hist.win_rounds as f32) + 4.0 * 0.22) / denom - 0.22;
        let deal_in_rate = ((hist.deal_in_rounds as f32) + 4.0 * 0.13) / denom - 0.13;

        let sc_out = &mut out.cont[row];
        sc_out[0] = (sc - start_center) / 25_000.0;
        sc_out[1] = (sc - ret_score) / 15_000.0;
        sc_out[2] = (sc / 10_000.0).clamp(-4.0, 4.0);
        sc_out[3] = if kyoku.scores[s] < 0 { 1.0 } else { 0.0 };
        sc_out[4] = (diff / 2_000.0).tanh();
        sc_out[5] = (diff / 8_000.0).tanh();
        sc_out[6] = (diff / 20_000.0).tanh();
        sc_out[7] = diff / 25_000.0;
        sc_out[8] = tie_val;
        sc_out[9] = (n_hist / 12.0).min(1.5);
        sc_out[10] = call_rate;
        sc_out[11] = riichi_rate;
        sc_out[12] = win_rate;
        sc_out[13] = deal_in_rate;
        sc_out[14] = tie_mean_w[s] / rms_w;
        sc_out[15] = if pl.is_riichi { 1.0 } else { 0.0 };
        sc_out[16] = tie_mean_w[s] / rms_total;
        sc_out[17] = cond.point_bonus_per_10k * (sc - start_center) / (10_000.0 * rms_total);
        sc_out[18] = ((hist.early_riichi_rounds as f32) + 4.0 * 0.09)
            / ((hist.v3_rounds as f32) + 4.0)
            - 0.09;
        sc_out[19] = ((hist.vs_riichi_push_discards as f32) + 16.0 * 0.25)
            / ((hist.vs_riichi_total_discards as f32) + 16.0)
            - 0.25;
        sc_out[20] = ((hist.tsumogiri_discards as f32) + 24.0 * 0.62)
            / ((hist.total_discards as f32) + 24.0)
            - 0.62;
        sc_out[21] = (((hist.win_points_div100_sum as f32) + 2.0 * 62.0)
            / ((hist.v3_win_rounds as f32) + 2.0)
            - 62.0)
            / 120.0;
        sc_out[22] = if is_split_tie { 1.0 } else { 0.0 };
        sc_out[23] = 0.0;
    }

    // 8. Global Register Entity `38` (`18` discrete slots + `16` continuous floats).
    let round_num = kyoku.round_wind * p_u8 + (kyoku.kyoku_idx % p_u8);
    let base_rounds = kyoku.rules.base_rounds;
    let max_score = *kyoku.scores[..p_cnt]
        .iter()
        .max()
        .unwrap_or(&kyoku.rules.start_score);
    let min_score = *kyoku.scores[..p_cnt]
        .iter()
        .min()
        .unwrap_or(&kyoku.rules.start_score);
    let is_all_last = round_num + 1 >= base_rounds;
    let west_possible =
        kyoku.rules.west_extension && is_all_last && max_score < kyoku.rules.return_score;
    let east_only = (base_rounds as usize) <= p_cnt;
    let oya_idx = (kyoku.oya as usize) % p_cnt;
    let oya_top = places[oya_idx] == 0 && kyoku.scores[oya_idx] >= kyoku.rules.return_score;
    let oya_yame_elig = is_all_last && (kyoku.rules.agariyame || kyoku.rules.tenpaiyame) && oya_top;
    let rel_focus = ((focus_seat + p_cnt - viewer) % p_cnt) as i32;
    let is_haitei = kyoku.live_remaining == 0 && !kyoku.is_rinshan_turn && phase_kind == 0;

    let reg_vals: [i32; V2_REG_SLOTS] = [
        (kyoku.round_wind as i32).min(3),
        (kyoku.kyoku_idx % p_u8) as i32,
        (kyoku.honba as i32).min(15),
        (kyoku.kyotaku as i32).min(15),
        ((kyoku.live_remaining / p_u8) as i32).clamp(0, 17),
        (kyoku.live_remaining % p_u8) as i32,
        phase_kind,
        rel_focus,
        turn_kind,
        i32::from(is_haitei),
        (kyoku.total_kans as i32).min(4),
        i32::from(west_possible),
        i32::from(east_only),
        i32::from(kyoku.rules.bust_ends_game),
        i32::from(kyoku.rules.tie_break == TieBreakPolicy::SplitRankWeights),
        i32::from(is_all_last),
        i32::from(oya_yame_elig),
        viewer_orphan_types.min(13),
    ];
    for i in 0..V2_REG_SLOTS {
        write_cell(
            &mut out.cells,
            V2_REG_ENTITY,
            i,
            reg_vals[i],
            V2_REG_OFFSETS[i],
            V2_REG_SLOT_SIZES[i],
        );
    }

    let dw = if is_sanma {
        rank_weights.delta_from_tenhou_sanma()
    } else {
        rank_weights.delta_from_tenhou()
    };
    let rc = &mut out.cont[V2_REG_ENTITY];
    for r in 0..4 {
        rc[r] = rank_weights.0[r] / rms_total;
    }
    rc[4] = dw[0];
    rc[5] = dw[1];
    rc[6] = dw[2];
    rc[7] = cond.tilde_kappa(kyoku.rules.num_players);
    // Center `rms_total` at Tenhou origin: 4P `sqrt(3.5)` vs 3P Sanma `sqrt(2.835)`.
    let origin_rms = if is_sanma {
        2.835_f32.sqrt()
    } else {
        3.5_f32.sqrt()
    };
    rc[8] = rms_total - origin_rms;
    rc[9] = (kyoku.live_remaining as f32) / if is_sanma { 55.0 } else { 70.0 };
    rc[10] = (kyoku.honba as f32) / 5.0;
    rc[11] = (kyoku.kyotaku as f32) / 4.0;
    rc[12] = ((min_score as f32) - start_center) / 25_000.0;
    rc[13] = ((max_score as f32) - ret_score) / 25_000.0;
    rc[14] = safe_alpha.ln() - crate::spec::V2_DEFAULT_ALPHA_OBS.ln();
    rc[15] = if is_sanma {
        if kyoku.rules.tsumo_loss { -1.0 } else { 0.0 }
    } else {
        1.0
    };
    rc[16] = f32::from(!kyoku.rules.west_extension);
    rc[17] = f32::from(!kyoku.rules.agariyame);
    rc[18] = f32::from(!kyoku.rules.tenpaiyame);
    rc[19] = f32::from(!kyoku.rules.nagashi_mangan);
    rc[20] = f32::from(!kyoku.rules.abortive_draws);
    rc[21] = f32::from(kyoku.rules.multi_ron == MultiRonPolicy::Atamahane);
    rc[22] = f32::from(kyoku.rules.scoring.kiriage_mangan);
    rc[23] = f32::from(!kyoku.rules.scoring.kazoe_yakuman);
}

/// Permute a [`V2EntityObs`] under an `$S_3$` suit permutation `suit_perm` (`new_suit = suit_perm[old_suit]`).
/// Tile rows `0..27` permute by `permute_tile34`; honor rows `27..34`, seat rows `34..38`, and register `38` are fixed points.
pub fn permute_v2_entity_obs(obs: &V2EntityObs, suit_perm: [usize; 3]) -> V2EntityObs {
    let mut out = *obs;
    for old_t in 0..27 {
        let new_t = permute_tile34(old_t, suit_perm);
        out.cells[new_t] = obs.cells[old_t];
        out.cont[new_t] = obs.cont[old_t];
    }
    out
}

#[cfg(test)]
#[path = "v2_obs_tests.rs"]
mod tests;
