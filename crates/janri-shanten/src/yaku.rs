//! Complete Japanese Riichi Mahjong Yaku & Composite Yakuman detector.

use crate::decomp::{MeldInfo, ResolvedMentsu, WaitKind, WinningInterpretation};
use crate::tile::Tile34;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// Standard Riichi Mahjong Yaku & Yakuman identifiers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Yaku {
    // 1 Han
    MenzenTsumo,
    Riichi,
    Ippatsu,
    Pinfu,
    Iipeikou,
    HaiteiRaoyue,
    HouteiRaoyui,
    RinshanKaihou,
    Chankan,
    Tanyao,
    YakuhaiSeatWind,
    YakuhaiRoundWind,
    YakuhaiHaku,
    YakuhaiHatsu,
    YakuhaiChun,
    /// Optional 3-player Sanma rule when un-extracted North (`4z`) counts as a Yakuhai wind.
    YakuhaiNorth,
    // 2 Han (some kuisagari to 1 Han when open)
    DoubleRiichi,
    Chiitoitsu,
    Chanta,
    Ittsuu,
    SanshokuDoujun,
    SanshokuDoukou,
    Sankantsu,
    Toitoi,
    Sanankou,
    Honroutou,
    Shousangen,
    // 3 Han (kuisagari to 2 Han when open)
    Ryanpeikou,
    Junchan,
    Honitsu,
    // 6 Han (kuisagari to 5 Han when open)
    Chinitsu,
    // Yakuman
    Tenhou,
    Chiihou,
    KokushiMusou,
    KokushiMusou13,
    Suuankou,
    SuuankouTanki,
    Daisangen,
    Shousuushii,
    Daisuushii,
    Tsuuiisou,
    Chinroutou,
    Ryuuiisou,
    ChuurenPoutou,
    JunseiChuurenPoutou,
    Suukantsu,
}

/// Scoring rule switches matching Tenhou, Mahjong Soul, `riichi.dev`, M-League, and 3-player Sanma.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoringRules {
    /// Allow open Tanyao (喰断). True in Tenhou, Majsoul, M-League.
    pub allow_kuitan: bool,
    /// Allow 4-han 30-fu / 3-han 60-fu Kiriage Mangan (切上満貫). False in Tenhou, True in M-League.
    pub kiriage_mangan: bool,
    /// Allow 13+ han Kazoe Yakuman (数え役満). True in Tenhou & Majsoul, False in M-League (capped at Sanbaiman).
    pub kazoe_yakuman: bool,
    /// Count single-pattern variants (`SuuankouTanki`, `Kokushi13`, `JunseiChuuren`, `Daisuushii`) as 2x Yakuman.
    /// False in Tenhou & M-League; True in Mahjong Soul.
    pub single_pattern_double_yakuman: bool,
    /// Allow distinct yakuman patterns to stack additively (複合役満). True in Tenhou & Majsoul.
    pub composite_yakuman: bool,
    /// True iff 3-player Sanma (`1m -> 9m` dora jump, `kita_count` bonus & `3z` stacked Kita dora).
    #[serde(default)]
    pub is_sanma: bool,
    /// When `true` (optional Sanma variant), un-extracted North (`4z`) counts as a 1-han Yakuhai & 2-fu pair;
    /// when `false` (Tenhou / Mahjong Soul Sanma standard), un-extracted `4z` is a guest wind (`客風牌`).
    #[serde(default)]
    pub north_is_yakuhai: bool,
    /// In 3-player Sanma (`is_sanma == true`), when `true` (`ツモ損あり`), Tsumo only collects 2 shares;
    /// when `false` (`ツモ損なし / 丸取り`), the missing 4th seat's Tsumo share is split across the 2 opponents.
    #[serde(default)]
    pub tsumo_loss: bool,
}

impl ScoringRules {
    pub const fn tenhou() -> Self {
        Self {
            allow_kuitan: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            single_pattern_double_yakuman: false,
            composite_yakuman: true,
            is_sanma: false,
            north_is_yakuhai: false,
            tsumo_loss: false,
        }
    }

    pub const fn tenhou_sanma() -> Self {
        Self {
            allow_kuitan: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            single_pattern_double_yakuman: false,
            composite_yakuman: true,
            is_sanma: true,
            north_is_yakuhai: false,
            tsumo_loss: true,
        }
    }

    pub const fn mahjong_soul() -> Self {
        Self {
            allow_kuitan: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            single_pattern_double_yakuman: true,
            composite_yakuman: true,
            is_sanma: false,
            north_is_yakuhai: false,
            tsumo_loss: false,
        }
    }

    pub const fn mahjong_soul_sanma() -> Self {
        Self {
            allow_kuitan: true,
            kiriage_mangan: false,
            kazoe_yakuman: true,
            single_pattern_double_yakuman: true,
            composite_yakuman: true,
            is_sanma: true,
            north_is_yakuhai: false,
            tsumo_loss: true,
        }
    }

    pub const fn m_league() -> Self {
        Self {
            allow_kuitan: true,
            kiriage_mangan: true,
            kazoe_yakuman: false,
            single_pattern_double_yakuman: false,
            composite_yakuman: false,
            is_sanma: false,
            north_is_yakuhai: false,
            tsumo_loss: false,
        }
    }
}

impl Default for ScoringRules {
    fn default() -> Self {
        Self::tenhou()
    }
}

/// Full environmental context required to evaluate yaku, fu, dora, and payments for a win.
#[derive(Clone, Debug)]
pub struct AgariContext<'a> {
    /// Closed tile counts INCLUDING `win_tile` (`3*(4 - melds.len()) + 2` tiles).
    pub closed_counts: &'a [u8; 34],
    pub melds: &'a [MeldInfo],
    pub win_tile: Tile34,
    pub is_tsumo: bool,
    /// Winner's seat wind (`0=E, 1=S, 2=W, 3=N`).
    pub seat_wind: u8,
    /// Current round wind (`0=E, 1=S, 2=W, 3=N`).
    pub round_wind: u8,
    pub is_riichi: bool,
    pub is_double_riichi: bool,
    pub is_ippatsu: bool,
    pub is_rinshan: bool,
    pub is_chankan: bool,
    /// True iff `is_tsumo`, last live-wall draw, and NOT `is_rinshan`.
    pub is_haitei: bool,
    /// True iff `!is_tsumo`, last discard of kyoku, and NOT `is_chankan`.
    pub is_houtei: bool,
    pub is_tenhou: bool,
    pub is_chiihou: bool,
    /// Total red fives (`5mr/5pr/5sr`) across closed hand (incl. `win_tile`) + all melds.
    pub total_aka_count: u8,
    /// Number of extracted North (`4z` Kita) tiles owned by the winner (`0` in 4-player Riichi, `0..=4` in Sanma).
    pub kita_count: u8,
    pub dora_indicators: &'a [Tile34],
    pub ura_dora_indicators: &'a [Tile34],
    pub rules: ScoringRules,
}

/// Evaluated yaku result for a single [`WinningInterpretation`].
#[derive(Clone, Debug)]
pub struct EvaluatedInterpretation {
    pub yaku: SmallVec<[(Yaku, u8); 8]>,
    pub yaku_han: u8,
    pub dora_han: u8,
    pub aka_han: u8,
    pub ura_han: u8,
    pub kita_han: u8,
    /// `> 0` iff this hand qualifies for at least one Yakuman (`1` = single yakuman, `2` = double, etc.).
    pub yakuman_multiplier: u8,
    pub fu: u8,
    pub is_pinfu: bool,
}

/// Aggregates total counts of all 34 tile types across closed hand + all melds (can have `count == 4` for kans).
pub fn aggregate_all_counts(closed_counts: &[u8; 34], melds: &[MeldInfo]) -> [u8; 34] {
    let mut all = *closed_counts;
    for m in melds {
        for t in m.tiles() {
            all[t.index()] += 1;
        }
    }
    all
}

/// Evaluate all valid Yaku / Yakuman and exact Fu for one [`WinningInterpretation`].
pub fn evaluate_interpretation(
    interp: &WinningInterpretation,
    ctx: &AgariContext<'_>,
    all_counts: &[u8; 34],
) -> EvaluatedInterpretation {
    let is_menzen = ctx.melds.iter().all(|m| !m.kind.is_open());
    let seat_wind_tile = Tile34(27 + (ctx.seat_wind % 4));
    let round_wind_tile = Tile34(27 + (ctx.round_wind % 4));

    // ---- Step 1: Check Yakuman ----
    let mut yakuman_list: SmallVec<[(Yaku, u8); 4]> = SmallVec::new();
    let dbl = if ctx.rules.single_pattern_double_yakuman {
        2u8
    } else {
        1u8
    };

    if ctx.is_tenhou && is_menzen && ctx.melds.is_empty() && ctx.is_tsumo {
        yakuman_list.push((Yaku::Tenhou, 1));
    }
    if ctx.is_chiihou && is_menzen && ctx.melds.is_empty() && ctx.is_tsumo {
        yakuman_list.push((Yaku::Chiihou, 1));
    }

    match interp {
        WinningInterpretation::Kokushi {
            is_thirteen_wait, ..
        } => {
            if *is_thirteen_wait {
                yakuman_list.push((Yaku::KokushiMusou13, dbl));
            } else {
                yakuman_list.push((Yaku::KokushiMusou, 1));
            }
        }
        WinningInterpretation::Chiitoitsu { .. } => {
            // Tsuuiisou (大七星 / All-Honors 7 Pairs)
            if all_counts
                .iter()
                .enumerate()
                .all(|(i, &c)| c == 0 || Tile34(i as u8).is_honor())
            {
                yakuman_list.push((Yaku::Tsuuiisou, 1));
            }
        }
        WinningInterpretation::Regular {
            jantou,
            mentsu,
            wait,
        } => {
            // Suuankou
            let ankou_cnt = mentsu.iter().filter(|m| m.is_ankou_or_ankan()).count();
            if ankou_cnt == 4 {
                if *wait == WaitKind::Tanki {
                    yakuman_list.push((Yaku::SuuankouTanki, dbl));
                } else if ctx.is_tsumo {
                    yakuman_list.push((Yaku::Suuankou, 1));
                }
            }

            // Daisangen
            let dragon_sets = mentsu
                .iter()
                .filter(|m| m.koutsu_or_kantsu_tile().is_some_and(Tile34::is_dragon))
                .count();
            if dragon_sets == 3 {
                yakuman_list.push((Yaku::Daisangen, 1));
            }

            // Shousuushii / Daisuushii
            let wind_sets = mentsu
                .iter()
                .filter(|m| m.koutsu_or_kantsu_tile().is_some_and(Tile34::is_wind))
                .count();
            if wind_sets == 4 {
                yakuman_list.push((Yaku::Daisuushii, dbl));
            } else if wind_sets == 3 && jantou.is_wind() {
                yakuman_list.push((Yaku::Shousuushii, 1));
            }

            // Tsuuiisou
            if all_counts
                .iter()
                .enumerate()
                .all(|(i, &c)| c == 0 || Tile34(i as u8).is_honor())
            {
                yakuman_list.push((Yaku::Tsuuiisou, 1));
            }

            // Chinroutou (all terminals 1/9, zero honors, zero shuntsu)
            if all_counts
                .iter()
                .enumerate()
                .all(|(i, &c)| c == 0 || Tile34(i as u8).is_terminal())
            {
                yakuman_list.push((Yaku::Chinroutou, 1));
            }

            // Ryuuiisou (all green tiles: 2s, 3s, 4s, 6s, 8s, F)
            if all_counts
                .iter()
                .enumerate()
                .all(|(i, &c)| c == 0 || Tile34(i as u8).is_green())
            {
                yakuman_list.push((Yaku::Ryuuiisou, 1));
            }

            // Suukantsu
            let kan_cnt = ctx.melds.iter().filter(|m| m.kind.is_kan()).count();
            if kan_cnt == 4 {
                yakuman_list.push((Yaku::Suukantsu, 1));
            }

            // Chuuren Poutou (strictly 0 melds)
            if ctx.melds.is_empty() {
                for suit in 0..3usize {
                    let base = suit * 9;
                    let suit_sum: u8 = ctx.closed_counts[base..base + 9].iter().sum();
                    if suit_sum == 14
                        && ctx.closed_counts[base] >= 3
                        && ctx.closed_counts[base + 8] >= 3
                        && (1..8).all(|r| ctx.closed_counts[base + r] >= 1)
                    {
                        let wt = ctx.win_tile.index();
                        let is_nine_wait = if wt == base || wt == base + 8 {
                            ctx.closed_counts[wt] == 4
                        } else {
                            ctx.closed_counts[wt] == 2
                        };
                        if is_nine_wait {
                            yakuman_list.push((Yaku::JunseiChuurenPoutou, dbl));
                        } else {
                            yakuman_list.push((Yaku::ChuurenPoutou, 1));
                        }
                    }
                }
            }
        }
    }

    if !yakuman_list.is_empty() {
        let mult = if ctx.rules.composite_yakuman {
            yakuman_list.iter().map(|&(_, m)| m).sum()
        } else {
            yakuman_list.iter().map(|&(_, m)| m).max().unwrap_or(1)
        };
        if !ctx.rules.composite_yakuman && yakuman_list.len() > 1 {
            let best = *yakuman_list.iter().max_by_key(|&&(_, m)| m).unwrap();
            yakuman_list.clear();
            yakuman_list.push(best);
        }
        return EvaluatedInterpretation {
            yaku: yakuman_list.into_iter().collect(),
            yaku_han: 0,
            dora_han: 0,
            aka_han: 0,
            ura_han: 0,
            kita_han: 0,
            yakuman_multiplier: mult,
            fu: 20,
            is_pinfu: false,
        };
    }

    // ---- Step 2: Normal Yaku & Fu ----
    let mut yaku: SmallVec<[(Yaku, u8); 8]> = SmallVec::new();

    // Situational yaku
    if is_menzen {
        if ctx.is_double_riichi {
            yaku.push((Yaku::DoubleRiichi, 2));
        } else if ctx.is_riichi {
            yaku.push((Yaku::Riichi, 1));
        }
        if ctx.is_ippatsu && (ctx.is_riichi || ctx.is_double_riichi) {
            yaku.push((Yaku::Ippatsu, 1));
        }
        if ctx.is_tsumo {
            yaku.push((Yaku::MenzenTsumo, 1));
        }
    }
    if ctx.is_rinshan && ctx.is_tsumo {
        yaku.push((Yaku::RinshanKaihou, 1));
    }
    if ctx.is_chankan && !ctx.is_tsumo {
        yaku.push((Yaku::Chankan, 1));
    }
    if ctx.is_haitei && ctx.is_tsumo && !ctx.is_rinshan {
        yaku.push((Yaku::HaiteiRaoyue, 1));
    }
    if ctx.is_houtei && !ctx.is_tsumo && !ctx.is_chankan {
        yaku.push((Yaku::HouteiRaoyui, 1));
    }

    // Global tile-set yaku (apply to both Regular and Chiitoitsu)
    let has_yaochuu = all_counts
        .iter()
        .enumerate()
        .any(|(i, &c)| c > 0 && Tile34(i as u8).is_terminal_or_honor());
    if !has_yaochuu && (is_menzen || ctx.rules.allow_kuitan) {
        yaku.push((Yaku::Tanyao, 1));
    }

    // Flush (Honitsu / Chinitsu)
    let mut suit_mask = 0u8;
    let mut has_honor = false;
    for (i, &c) in all_counts.iter().enumerate() {
        if c > 0 {
            let t = Tile34(i as u8);
            if let Some(s) = t.suit() {
                suit_mask |= 1u8 << s;
            } else {
                has_honor = true;
            }
        }
    }
    if suit_mask.count_ones() == 1 {
        if has_honor {
            yaku.push((Yaku::Honitsu, if is_menzen { 3 } else { 2 }));
        } else {
            yaku.push((Yaku::Chinitsu, if is_menzen { 6 } else { 5 }));
        }
    }

    let (fu, is_pinfu) = match interp {
        WinningInterpretation::Kokushi { .. } => unreachable!("handled in yakuman"),
        WinningInterpretation::Chiitoitsu { pairs } => {
            yaku.push((Yaku::Chiitoitsu, 2));
            if pairs.iter().all(|t| t.is_terminal_or_honor()) {
                yaku.push((Yaku::Honroutou, 2));
            }
            (25u8, false)
        }
        WinningInterpretation::Regular {
            jantou,
            mentsu,
            wait,
        } => {
            let all_shuntsu = mentsu.iter().all(|m| m.is_shuntsu());
            let jantou_fu = compute_jantou_fu(
                *jantou,
                seat_wind_tile,
                round_wind_tile,
                ctx.rules.is_sanma && ctx.rules.north_is_yakuhai,
            );
            let is_pinfu_hand =
                ctx.melds.is_empty() && all_shuntsu && jantou_fu == 0 && *wait == WaitKind::Ryanmen;

            if is_pinfu_hand {
                yaku.push((Yaku::Pinfu, 1));
            }

            // Iipeikou / Ryanpeikou (strictly menzen)
            if is_menzen {
                let mut shuntsu_bases: SmallVec<[u8; 4]> = mentsu
                    .iter()
                    .filter_map(|m| match *m {
                        ResolvedMentsu::Shuntsu {
                            base,
                            is_open: false,
                        } => Some(base.0),
                        _ => None,
                    })
                    .collect();
                shuntsu_bases.sort_unstable();
                if shuntsu_bases.len() == 4
                    && shuntsu_bases[0] == shuntsu_bases[1]
                    && shuntsu_bases[2] == shuntsu_bases[3]
                {
                    yaku.push((Yaku::Ryanpeikou, 3));
                } else if shuntsu_bases.windows(2).any(|w| w[0] == w[1]) {
                    yaku.push((Yaku::Iipeikou, 1));
                }
            }

            // Yakuhai (Seat wind, Round wind, Dragons — note Double Wind pushes both!)
            for m in mentsu {
                if let Some(t) = m.koutsu_or_kantsu_tile() {
                    if t == seat_wind_tile {
                        yaku.push((Yaku::YakuhaiSeatWind, 1));
                    }
                    if t == round_wind_tile {
                        yaku.push((Yaku::YakuhaiRoundWind, 1));
                    }
                    if ctx.rules.is_sanma && ctx.rules.north_is_yakuhai && t == Tile34::N {
                        yaku.push((Yaku::YakuhaiNorth, 1));
                    }
                    match t {
                        Tile34::P => yaku.push((Yaku::YakuhaiHaku, 1)),
                        Tile34::F => yaku.push((Yaku::YakuhaiHatsu, 1)),
                        Tile34::C => yaku.push((Yaku::YakuhaiChun, 1)),
                        _ => {}
                    }
                }
            }

            // Sanshoku Doujun & Ittsuu
            let mut shuntsu_mask = [[false; 9]; 3];
            for m in mentsu {
                if let ResolvedMentsu::Shuntsu { base, .. } = *m {
                    let s = (base.0 / 9) as usize;
                    let r = (base.0 % 9) as usize;
                    shuntsu_mask[s][r] = true;
                }
            }
            if (0..7).any(|r| shuntsu_mask[0][r] && shuntsu_mask[1][r] && shuntsu_mask[2][r]) {
                yaku.push((Yaku::SanshokuDoujun, if is_menzen { 2 } else { 1 }));
            }
            if (0..3).any(|s| shuntsu_mask[s][0] && shuntsu_mask[s][3] && shuntsu_mask[s][6]) {
                yaku.push((Yaku::Ittsuu, if is_menzen { 2 } else { 1 }));
            }

            // Toitoi, Sanankou, Sankantsu, Sanshoku Doukou, Shousangen
            let koutsu_cnt = mentsu
                .iter()
                .filter(|m| m.koutsu_or_kantsu_tile().is_some())
                .count();
            if koutsu_cnt == 4 {
                yaku.push((Yaku::Toitoi, 2));
            }
            let ankou_cnt = mentsu.iter().filter(|m| m.is_ankou_or_ankan()).count();
            if ankou_cnt == 3 {
                yaku.push((Yaku::Sanankou, 2));
            }
            let kan_cnt = ctx.melds.iter().filter(|m| m.kind.is_kan()).count();
            if kan_cnt == 3 {
                yaku.push((Yaku::Sankantsu, 2));
            }

            let mut koutsu_mask = [[false; 9]; 3];
            let mut dragon_koutsu = 0u8;
            for m in mentsu {
                if let Some(t) = m.koutsu_or_kantsu_tile() {
                    if t.0 < 27 {
                        koutsu_mask[(t.0 / 9) as usize][(t.0 % 9) as usize] = true;
                    } else if t.is_dragon() {
                        dragon_koutsu += 1;
                    }
                }
            }
            if (0..9).any(|r| koutsu_mask[0][r] && koutsu_mask[1][r] && koutsu_mask[2][r]) {
                yaku.push((Yaku::SanshokuDoukou, 2));
            }
            if dragon_koutsu == 2 && jantou.is_dragon() {
                yaku.push((Yaku::Shousangen, 2));
            }

            // Honroutou vs Junchan vs Chanta
            if jantou.is_terminal_or_honor() && mentsu.iter().all(|m| m.has_yaochuu()) {
                let has_shuntsu = mentsu.iter().any(|m| m.is_shuntsu());
                if !has_shuntsu {
                    yaku.push((Yaku::Honroutou, 2));
                } else if has_honor {
                    yaku.push((Yaku::Chanta, if is_menzen { 2 } else { 1 }));
                } else {
                    yaku.push((Yaku::Junchan, if is_menzen { 3 } else { 2 }));
                }
            }

            // Fu calculation
            let fu_val = if is_pinfu_hand {
                if ctx.is_tsumo { 20 } else { 30 }
            } else {
                let mut raw_fu = 20u8;
                if is_menzen && !ctx.is_tsumo {
                    raw_fu += 10; // Menzen-kafu
                }
                if ctx.is_tsumo {
                    raw_fu += 2; // Tsumo fu (non-Pinfu)
                }
                raw_fu += jantou_fu;
                raw_fu += wait.fu();
                for m in mentsu {
                    raw_fu += match *m {
                        ResolvedMentsu::Shuntsu { .. } => 0,
                        ResolvedMentsu::Koutsu { tile, is_open } => {
                            let base = if tile.is_terminal_or_honor() { 4 } else { 2 };
                            if is_open { base } else { base * 2 }
                        }
                        ResolvedMentsu::Kantsu { tile, is_open } => {
                            let base = if tile.is_terminal_or_honor() { 16 } else { 8 };
                            if is_open { base } else { base * 2 }
                        }
                    };
                }
                // Open Pinfu-shape Ron minimum 30 fu rule (喰い平和形ロン30符)
                if raw_fu == 20 && !is_menzen && !ctx.is_tsumo {
                    30
                } else {
                    raw_fu.div_ceil(10) * 10
                }
            };
            (fu_val, is_pinfu_hand)
        }
    };

    let yaku_han: u8 = yaku.iter().map(|&(_, h)| h).sum();

    // Dora / Aka / Ura / Kita apply ONLY if yaku_han >= 1.
    // In 3-player Sanma:
    // - `1m` indicator jumps to `9m`;
    // - Each extracted North (`ctx.kita_count`) scores `1` han of `kita_han`, AND when `3z` (West)
    //   is an omote/kan dora indicator or (on Riichi wins) ura-dora indicator making `4z` (North) a dora,
    //   every extracted North ALSO stacks the corresponding `4z` dora / ura-dora han!
    let (dora_han, aka_han, ura_han, kita_han) = if yaku_han > 0 {
        let num_p = if ctx.rules.is_sanma { 3 } else { 4 };
        let kita_extra = if ctx.rules.is_sanma {
            ctx.kita_count
        } else {
            0
        };
        let mut dora = 0u8;
        for &ind in ctx.dora_indicators {
            let dt = ind.dora_from_indicator_for_players(num_p);
            let copies =
                all_counts[dt.index()].saturating_add(if dt == Tile34::N { kita_extra } else { 0 });
            dora = dora.saturating_add(copies);
        }
        let mut ura = 0u8;
        if ctx.is_riichi || ctx.is_double_riichi {
            for &ind in ctx.ura_dora_indicators {
                let dt = ind.dora_from_indicator_for_players(num_p);
                let copies = all_counts[dt.index()].saturating_add(if dt == Tile34::N {
                    kita_extra
                } else {
                    0
                });
                ura = ura.saturating_add(copies);
            }
        }
        (dora, ctx.total_aka_count, ura, kita_extra)
    } else {
        (0, 0, 0, 0)
    };

    EvaluatedInterpretation {
        yaku,
        yaku_han,
        dora_han,
        aka_han,
        ura_han,
        kita_han,
        yakuman_multiplier: 0,
        fu,
        is_pinfu,
    }
}

#[inline]
fn compute_jantou_fu(
    jantou: Tile34,
    seat_wind: Tile34,
    round_wind: Tile34,
    north_is_yakuhai: bool,
) -> u8 {
    if jantou.is_dragon() {
        return 2;
    }
    // Note: Double-wind pair (連風牌雀頭) scores 2 + 2 = 4 fu in Tenhou, Majsoul, and M-League!
    let mut fu = 0u8;
    if jantou == seat_wind {
        fu += 2;
    }
    if jantou == round_wind {
        fu += 2;
    }
    if north_is_yakuhai && jantou == Tile34::N {
        fu += 2;
    }
    fu
}
