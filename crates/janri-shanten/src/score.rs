//! Takane-dori (高点法) final point, honba, kyotaku, and Pao (包牌) settlement arithmetic.

use crate::decomp::enumerate_winning_interpretations;
use crate::yaku::{
    AgariContext, EvaluatedInterpretation, ScoringRules, Yaku, aggregate_all_counts,
    evaluate_interpretation,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Optimal Takane-dori scoring result for a winning hand.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgariScore {
    pub yaku: SmallVec<[(Yaku, u8); 8]>,
    pub yaku_han: u8,
    pub dora_han: u8,
    pub aka_han: u8,
    pub ura_han: u8,
    #[serde(default)]
    pub kita_han: u8,
    pub total_han: u8,
    pub fu: u8,
    pub yakuman_multiplier: u8,
    /// Unrounded base points (`2000` Mangan, `8000` Yakuman, etc.).
    pub base_points: i32,
    /// Pure hand value received by the winner (excluding honba & kyotaku sticks).
    pub hand_points: i32,
}

/// Optional liability (`包牌 / 責任払い`) specification for Yakuman / Daiminkan Rinshan Pao.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct PaoLiability {
    /// Liable player seat (`0..4`) and the Yakuman multiplier (or `0` for full non-yakuman Daiminkan Rinshan Pao).
    pub seat: u8,
    /// If `> 0`, number of Yakuman multiples covered by Pao (e.g. `1` for Daisangen even in composite `Daisangen + Tsuuiisou`).
    /// If `0`, applies full hand liability (used when optional Daiminkan Rinshan Pao rule is enabled).
    pub yakuman_mult: u8,
}

#[inline]
pub const fn ceil100(pts: i32) -> i32 {
    if pts <= 0 {
        0
    } else {
        ((pts + 99) / 100) * 100
    }
}

/// Compute base points from `(total_han, fu, yakuman_multiplier, rules)`.
pub fn compute_base_points(
    total_han: u8,
    fu: u8,
    yakuman_multiplier: u8,
    rules: ScoringRules,
) -> i32 {
    if yakuman_multiplier > 0 {
        return 8000 * (yakuman_multiplier as i32);
    }
    if total_han >= 13 {
        return if rules.kazoe_yakuman { 8000 } else { 6000 };
    }
    match total_han {
        11 | 12 => 6000,
        8..=10 => 4000,
        6 | 7 => 3000,
        5 => 2000,
        _ => {
            if rules.kiriage_mangan
                && ((total_han == 4 && fu == 30) || (total_han == 3 && fu == 60))
            {
                return 2000;
            }
            let raw = (fu as i32) << (total_han + 2);
            raw.min(2000)
        }
    }
}

/// Compute pure hand points won by `is_dealer` for given `base_points` and `is_tsumo` (4-player standard).
#[inline]
pub const fn compute_hand_points(base_points: i32, is_dealer: bool, is_tsumo: bool) -> i32 {
    if is_tsumo {
        if is_dealer {
            ceil100(base_points * 2) * 3
        } else {
            ceil100(base_points * 2) + ceil100(base_points) * 2
        }
    } else if is_dealer {
        ceil100(base_points * 6)
    } else {
        ceil100(base_points * 4)
    }
}

/// Compute pure hand points won by `is_dealer` under `ScoringRules` (supporting 4-player and 3-player Sanma
/// with either `tsumo_loss = true` ツモ損あり or `tsumo_loss = false` ツモ損なし / 丸取り).
#[inline]
pub const fn compute_hand_points_for_rules(
    base_points: i32,
    is_dealer: bool,
    is_tsumo: bool,
    rules: ScoringRules,
) -> i32 {
    if !rules.is_sanma || !is_tsumo {
        return compute_hand_points(base_points, is_dealer, is_tsumo);
    }
    if rules.tsumo_loss {
        if is_dealer {
            ceil100(base_points * 2) * 2
        } else {
            ceil100(base_points * 2) + ceil100(base_points)
        }
    } else if is_dealer {
        let ko_4p = ceil100(base_points * 2);
        (ko_4p + ceil100(ko_4p / 2)) * 2
    } else {
        ceil100(base_points * 2) + ceil100(base_points) * 2
    }
}

/// Evaluate a winning hand under **Takane-dori (高点法)**, returning `None` if not a valid win or `0` yaku.
pub fn score_agari(ctx: &AgariContext<'_>) -> Option<AgariScore> {
    let interps =
        enumerate_winning_interpretations(ctx.closed_counts, ctx.melds, ctx.win_tile, ctx.is_tsumo);
    if interps.is_empty() {
        return None;
    }

    let all_counts = aggregate_all_counts(ctx.closed_counts, ctx.melds);
    let is_dealer = ctx.seat_wind == 0;

    type AgariRankKey = (i32, i32, u8, u8, u8);
    let mut best: Option<(AgariScore, AgariRankKey)> = None;

    for interp in &interps {
        let ev: EvaluatedInterpretation = evaluate_interpretation(interp, ctx, &all_counts);
        if ev.yakuman_multiplier == 0 && ev.yaku_han == 0 {
            continue;
        }
        let total_han = ev
            .yaku_han
            .saturating_add(ev.dora_han)
            .saturating_add(ev.aka_han)
            .saturating_add(ev.ura_han)
            .saturating_add(ev.kita_han);
        let base_points = compute_base_points(total_han, ev.fu, ev.yakuman_multiplier, ctx.rules);
        let hand_points =
            compute_hand_points_for_rules(base_points, is_dealer, ctx.is_tsumo, ctx.rules);
        let key = (
            hand_points,
            base_points,
            ev.yakuman_multiplier,
            total_han,
            ev.fu,
        );

        if best.as_ref().is_none_or(|(_, best_key)| key > *best_key) {
            best = Some((
                AgariScore {
                    yaku: ev.yaku,
                    yaku_han: ev.yaku_han,
                    dora_han: ev.dora_han,
                    aka_han: ev.aka_han,
                    ura_han: ev.ura_han,
                    kita_han: ev.kita_han,
                    total_han,
                    fu: ev.fu,
                    yakuman_multiplier: ev.yakuman_multiplier,
                    base_points,
                    hand_points,
                },
                key,
            ));
        }
    }

    best.map(|(score, _)| score)
}

/// Compute exact 4-player point delta vector `[i32; 4]` for a single `Hora` settlement,
/// accounting for `dealer_seat`, `winner_seat`, `target_seat` (`== winner_seat` on Tsumo, else discarder),
/// `honba` (`300` total), `kyotaku_sticks` (`1000` each), and optional `PaoLiability`.
pub fn settle_hora_deltas(
    score: &AgariScore,
    dealer_seat: u8,
    winner_seat: u8,
    target_seat: u8,
    honba: u8,
    kyotaku_sticks: u8,
    pao: Option<PaoLiability>,
) -> [i32; 4] {
    settle_hora_deltas_for_table(
        score,
        dealer_seat,
        winner_seat,
        target_seat,
        honba,
        kyotaku_sticks,
        pao,
        4,
        300,
        false,
    )
}

/// Compute exact point delta vector `[i32; 4]` for a 4-player (`num_players == 4`) or 3-player Sanma
/// (`num_players == 3`, with `deltas[3] == 0` permanently frozen) `Hora` settlement.
#[allow(clippy::too_many_arguments)]
pub fn settle_hora_deltas_for_table(
    score: &AgariScore,
    dealer_seat: u8,
    winner_seat: u8,
    target_seat: u8,
    honba: u8,
    kyotaku_sticks: u8,
    pao: Option<PaoLiability>,
    num_players: u8,
    honba_points: i32,
    tsumo_loss: bool,
) -> [i32; 4] {
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };
    let mut deltas = [0i32; 4];
    let w = winner_seat as usize;
    let d = dealer_seat as usize;
    let is_dealer = w == d;
    let is_tsumo = winner_seat == target_seat;
    let honba_pts = (honba as i32) * honba_points;
    let honba_each = honba_pts / ((p_cnt as i32) - 1);
    let kyotaku_pts = (kyotaku_sticks as i32) * 1000;

    if let Some(pao_info) = pao.filter(|p| p.seat != winner_seat && (p.seat as usize) < p_cnt) {
        let p = pao_info.seat as usize;
        let pao_base = if pao_info.yakuman_mult > 0 && score.yakuman_multiplier > 0 {
            8000 * (pao_info.yakuman_mult.min(score.yakuman_multiplier) as i32)
        } else {
            score.base_points
        };
        let rem_base = (score.base_points - pao_base).max(0);

        if is_tsumo {
            // Pao seat pays 100% of the Tsumo hand total (respecting 3P Sanma `tsumo_loss`) + all honba!
            let pao_rules = ScoringRules {
                is_sanma: p_cnt == 3,
                tsumo_loss,
                ..ScoringRules::tenhou()
            };
            let pao_total =
                compute_hand_points_for_rules(pao_base, is_dealer, true, pao_rules) + honba_pts;
            deltas[p] -= pao_total;
            deltas[w] += pao_total;

            // Any non-Pao composite yakuman remainder is paid via normal Tsumo split (without honba)
            if rem_base > 0 {
                apply_table_tsumo_split(&mut deltas, rem_base, w, d, 0, p_cnt, tsumo_loss);
            }
        } else {
            let t = target_seat as usize;
            let pao_ron_pts = compute_hand_points(pao_base, is_dealer, false);
            if p == t {
                // Discarder IS the Pao player: pays 100% + honba
                let total =
                    pao_ron_pts + compute_hand_points(rem_base, is_dealer, false) + honba_pts;
                deltas[t] -= total;
                deltas[w] += total;
            } else {
                // Split Pao portion 50/50 between discarder and Pao player; Pao pays honba in Tenhou
                let half = pao_ron_pts / 2;
                let rem_ron_pts = compute_hand_points(rem_base, is_dealer, false);
                deltas[p] -= half + honba_pts;
                deltas[t] -= (pao_ron_pts - half) + rem_ron_pts;
                deltas[w] += pao_ron_pts + rem_ron_pts + honba_pts;
            }
        }
    } else if is_tsumo {
        apply_table_tsumo_split(
            &mut deltas,
            score.base_points,
            w,
            d,
            honba_each,
            p_cnt,
            tsumo_loss,
        );
    } else {
        let t = target_seat as usize;
        let ron_pts = compute_hand_points(score.base_points, is_dealer, false) + honba_pts;
        deltas[t] -= ron_pts;
        deltas[w] += ron_pts;
    }

    deltas[w] += kyotaku_pts;
    debug_assert_eq!(deltas.iter().sum::<i32>(), kyotaku_pts);
    if p_cnt == 3 {
        debug_assert_eq!(deltas[3], 0);
    }
    deltas
}

fn apply_table_tsumo_split(
    deltas: &mut [i32; 4],
    base_points: i32,
    w: usize,
    d: usize,
    honba_each: i32,
    p_cnt: usize,
    tsumo_loss: bool,
) {
    if p_cnt == 3 && !tsumo_loss {
        // 3-player Sanma Marudori (`ツモ損なし`): split phantom 4th seat's share across the 2 active opponents.
        if w == d {
            let ko_4p = ceil100(base_points * 2);
            let pay = ko_4p + ceil100(ko_4p / 2) + honba_each;
            for s in 0..3 {
                if s != w {
                    deltas[s] -= pay;
                    deltas[w] += pay;
                }
            }
        } else {
            let oya_4p = ceil100(base_points * 2);
            let ko_4p = ceil100(base_points);
            let ko_extra = (ko_4p / 200) * 100;
            let oya_extra = ko_4p - ko_extra;
            let oya_pay = oya_4p + oya_extra + honba_each;
            let ko_pay = ko_4p + ko_extra + honba_each;
            for s in 0..3 {
                if s == w {
                    continue;
                }
                let pay = if s == d { oya_pay } else { ko_pay };
                deltas[s] -= pay;
                deltas[w] += pay;
            }
        }
        return;
    }

    if w == d {
        let pay = ceil100(base_points * 2) + honba_each;
        for s in 0..p_cnt {
            if s != w {
                deltas[s] -= pay;
                deltas[w] += pay;
            }
        }
    } else {
        let oya_pay = ceil100(base_points * 2) + honba_each;
        let ko_pay = ceil100(base_points) + honba_each;
        for s in 0..p_cnt {
            if s == w {
                continue;
            }
            let pay = if s == d { oya_pay } else { ko_pay };
            deltas[s] -= pay;
            deltas[w] += pay;
        }
    }
}
