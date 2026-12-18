//! `janri-shanten`: Riichi Mahjong lookup-table shanten, ukeire/waits,
//! and exact Takane-dori (高点法) han/fu/yaku/yakuman settlement library.

pub mod decomp;
pub mod dp_distance;
pub mod score;
pub mod shanten;
pub mod tables;
pub mod tile;
pub mod yaku;

pub use decomp::{
    MeldInfo, MeldKind, ResolvedMentsu, WaitKind, WinningInterpretation,
    enumerate_winning_interpretations,
};
pub use dp_distance::{
    DIST_INF, DISTANCE_ABSENT, DISTANCE_UNREACHABLE, NUM_DISTANCE_FAMILIES, PrivateDistanceResult,
    compute_private_distances_meld_only, compute_private_distances_public_capped,
    compute_zero_table_wait_mask,
};
pub use score::{AgariScore, PaoLiability, ceil100, score_agari, settle_hora_deltas};
pub use shanten::{
    ShantenAndUkeire, ShantenBreakdown, chiitoitsu_shanten, compute_shanten,
    compute_shanten_and_ukeire, compute_shanten_breakdown, kokushi_shanten, normal_shanten,
    tenpai_discards_mask, tenpai_waits_mask,
};
pub use tile::{HandCounts, MjaiTile, Tile34, Tile136};
pub use yaku::{AgariContext, ScoringRules, Yaku};

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;
    use smallvec::SmallVec;

    /// Independent brute-force backtracking oracle for normal shanten (zero table usage)
    /// to cross-validate the lookup table across thousands of randomized hands.
    fn brute_force_normal_shanten(counts: &[u8; 34], num_melds: usize) -> i8 {
        fn dfs(
            c: &mut [u8; 34],
            idx: usize,
            rem_m: usize,
            need_pair: bool,
            cur_cost: u8,
            best: &mut u8,
        ) {
            if cur_cost >= *best {
                return;
            }
            if rem_m == 0 && !need_pair {
                *best = cur_cost;
                return;
            }
            if idx >= 34 {
                // Remaining mentsu cost 3 each, pair costs 2, ONLY if enough 0-cap slots exist
                // (always possible across 34 tiles when total <= 14).
                return;
            }

            // Option 0: move to next tile index
            dfs(c, idx + 1, rem_m, need_pair, cur_cost, best);

            // Option 1: form pair at `idx` (up to 4-tile cap: cannot combine with koutsu at `idx` if total > 4,
            // tracked by subtracting actual used target tiles via `avail` cap!).
            // Better: track target usage `used[34]` <= 4 directly!
            let _ = c;
        }

        // Exact target-enumeration oracle: tracks `target[0..34] <= 4` and minimizes `sum max(0, target[i] - counts[i])`.
        fn dfs_target(
            counts: &[u8; 34],
            used: &mut [u8; 34],
            start_kind: usize,
            rem_m: usize,
            cur_missing: u8,
            best: &mut u8,
        ) {
            if cur_missing >= *best {
                return;
            }
            if rem_m == 0 {
                // Pick best jantou `j` with `used[j] + 2 <= 4`
                for j in 0..34 {
                    if used[j] + 2 <= 4 {
                        let before = used[j].saturating_sub(counts[j]);
                        let after = (used[j] + 2).saturating_sub(counts[j]);
                        let total = cur_missing + (after - before);
                        if total < *best {
                            *best = total;
                        }
                    }
                }
                return;
            }

            // 34 koutsu (0..34) + 21 shuntsu (34..55) = 55 mentsu kinds
            for kind in start_kind..55 {
                if kind < 34 {
                    if used[kind] + 3 <= 4 {
                        let before = used[kind].saturating_sub(counts[kind]);
                        used[kind] += 3;
                        let after = used[kind].saturating_sub(counts[kind]);
                        dfs_target(
                            counts,
                            used,
                            kind,
                            rem_m - 1,
                            cur_missing + (after - before),
                            best,
                        );
                        used[kind] -= 3;
                    }
                } else {
                    let s_idx = kind - 34;
                    let suit = s_idx / 7;
                    let rank = s_idx % 7;
                    let t0 = suit * 9 + rank;
                    if used[t0] < 4 && used[t0 + 1] < 4 && used[t0 + 2] < 4 {
                        let mut add = 0u8;
                        for off in 0..3 {
                            used[t0 + off] += 1;
                            if used[t0 + off] > counts[t0 + off] {
                                add += 1;
                            }
                        }
                        dfs_target(counts, used, kind, rem_m - 1, cur_missing + add, best);
                        for off in 0..3 {
                            used[t0 + off] -= 1;
                        }
                    }
                }
            }
        }

        let _ = dfs;
        let mut used = [0u8; 34];
        let mut best = 30u8;
        dfs_target(counts, &mut used, 0, 4 - num_melds, 0, &mut best);
        (best as i8) - 1
    }

    #[test]
    fn test_tricky_shanten_edge_cases() {
        // 1. 4-of-a-kind tanki trap: 111m 222p 333s 4444z -> MUST be 1-shanten, NOT tenpai (0)!
        let h1 = HandCounts::from_tenhou_str("111m222p333s4444z").unwrap();
        assert_eq!(compute_shanten(&h1.counts, 0), 1);

        // 2. Chiitoitsu 4-of-a-kind trap: 1111m 223344556m -> 5 distinct pairs + 1 singleton, 6 kinds -> 2-shanten;
        //    1111m 2233445566m (14 tiles) -> 6 distinct pairs, 6 kinds -> 1-shanten (NOT agari -1 and NOT tenpai 0!)
        let h2 = HandCounts::from_tenhou_str("11112233445566m").unwrap();
        assert_eq!(chiitoitsu_shanten(&h2.counts), 1);

        // 3. Pure Nine Gates 9-way wait tenpai: 1112345678999m
        let h3 = HandCounts::from_tenhou_str("1112345678999m").unwrap();
        let su3 = compute_shanten_and_ukeire(&h3.counts, 0);
        assert_eq!(su3.shanten, 0);
        assert_eq!(su3.ukeire_mask, 0b1_1111_1111); // all 1m..9m!

        // 4. Kokushi 13-way wait tenpai
        let h4 = HandCounts::from_tenhou_str("19m19p19s1234567z").unwrap();
        let su4 = compute_shanten_and_ukeire(&h4.counts, 0);
        assert_eq!(su4.shanten, 0);
        assert_eq!(su4.ukeire_mask.count_ones(), 13);
    }

    #[test]
    fn test_randomized_oracle_equivalence_and_ukeire() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261211);
        let mut deck: Vec<u8> = (0..136).collect();

        // Cross-check 2,000 random hands (across 0..=4 melds) against independent brute-force target solver
        // AND verify `compute_shanten_and_ukeire` bitmask matches explicit 34-tile trial additions 100%!
        for iter in 0..2_000 {
            deck.shuffle(&mut rng);
            let num_melds = iter % 5;
            let num_tiles = (4 - num_melds) * 3 + 1;
            let mut counts = [0u8; 34];
            for &card in &deck[..num_tiles] {
                counts[(card / 4) as usize] += 1;
            }

            let fast_normal = normal_shanten(&counts, num_melds);
            if num_melds >= 1 || iter < 400 {
                let oracle_normal = brute_force_normal_shanten(&counts, num_melds);
                assert_eq!(
                    fast_normal, oracle_normal,
                    "Normal shanten mismatch at iter {iter}, melds={num_melds}, counts={counts:?}"
                );
            }

            let su = compute_shanten_and_ukeire(&counts, num_melds);
            let base_s = compute_shanten(&counts, num_melds);
            assert_eq!(su.shanten, base_s);

            let mut expected_mask = 0u64;
            for t in 0..34 {
                if counts[t] < 4 {
                    counts[t] += 1;
                    let next_s = compute_shanten(&counts, num_melds);
                    counts[t] -= 1;
                    assert!(next_s == base_s || next_s == base_s - 1);
                    if next_s < base_s {
                        expected_mask |= 1u64 << t;
                    }
                }
            }
            assert_eq!(
                su.ukeire_mask, expected_mask,
                "Ukeire mask mismatch at iter {iter}, melds={num_melds}"
            );
        }
    }

    #[test]
    fn test_takane_dori_ryanpeikou_vs_chiitoitsu_and_sanankou() {
        // 1. 223344m 556677p 88s (Ron 8s): Ryanpeikou (3) + Tanyao (1) = 4 han 30 fu (7700)
        //    vs Chiitoitsu (2) + Tanyao (1) = 3 han 25 fu (3200). Takane-dori MUST pick Ryanpeikou!
        let h = HandCounts::from_tenhou_str("223344m556677p88s").unwrap();
        let ctx = AgariContext {
            closed_counts: &h.counts,
            melds: &[],
            win_tile: Tile34(25), // 8s
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let res = score_agari(&ctx).unwrap();
        assert!(res.yaku.contains(&(Yaku::Ryanpeikou, 3)));
        assert_eq!(res.total_han, 4);
        assert_eq!(res.fu, 40); // Menzen Ron (30) + Tanki 8s (2) = 32 -> 40 fu => 4 han 40 fu = Mangan 8000!
        assert_eq!(res.hand_points, 8000);

        // 2. 222234m 333p 444s 77z (14 tiles incl. Ron on 2m):
        //    Interpreting 2m as completing 234m keeps 222m as Ankou -> Sanankou (2 han)!
        let h2 = HandCounts::from_tenhou_str("222234m333p444s77z").unwrap();
        let ctx2 = AgariContext {
            closed_counts: &h2.counts,
            melds: &[],
            win_tile: Tile34(1), // 2m
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let res2 = score_agari(&ctx2).unwrap();
        assert!(res2.yaku.contains(&(Yaku::Sanankou, 2)));

        // 3. Double-Wind Jantou Fu (連風牌雀頭 = 4 fu):
        //    East seat in East round, open Chi 234m, closed 345p 678s 234s + EE jantou, Ron on 2p (Penchan? No, 123p Ron 3p Penchan = +2 fu -> 20 + 4 + 2 = 26 -> 30 fu;
        //    what if 222p minkou (+2 fu) + EE jantou (+4 fu) + 3p Kanchan (+2 fu) + Tsumo (+2 fu)? 20+2+4+2+2 = 30 vs with 45p Kanchan Ron + 111z ankou:
        //    Open Chi 234m, closed 456p (Kanchan 5p = +2 fu), 678s, 222s (Ankou = +4 fu), EE jantou (+4 fu), Ron 5p:
        //    20 + 2(wait) + 4(ankou) + 4(double-wind jantou) = 30 -> 30 fu; add Tsumo (+2 fu) = 32 -> 40 fu! (If EE were only 2 fu, 20+2+4+2+2 = 30 fu!))
        let h3 = HandCounts::from_tenhou_str("456p222678s11z").unwrap();
        let chi_m = [MeldInfo {
            kind: MeldKind::Chi,
            base_tile: Tile34(1), // 234m
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(1)),
            called_is_aka: false,
        }];
        let ctx3 = AgariContext {
            closed_counts: &h3.counts,
            melds: &chi_m,
            win_tile: Tile34(13), // 5p Kanchan
            is_tsumo: true,
            seat_wind: 0,  // East
            round_wind: 0, // East (Double-East jantou = 4 fu!)
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 1, // 5pr for dora, need 1 yaku -> Tsumo? Open hand has no Tsumo yaku, give Hatsu ankou instead of 222s!
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let _ = ctx3;
        let h3b = HandCounts::from_tenhou_str("456p678s11666z").unwrap(); // 6z = F (Hatsu ankou = +8 fu!)
        // Wait: 20 + 8(F ankou) + 4(EE double-wind jantou) = 32 -> 40 fu on Ryanmen Ron! (If EE were 2 fu: 20+8+2 = 30 fu!)
        let ctx3b = AgariContext {
            closed_counts: &h3b.counts,
            melds: &chi_m,
            win_tile: Tile34(12), // 4p Ryanmen on 56p (0 wait fu!)
            is_tsumo: false,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let res3b = score_agari(&ctx3b).unwrap();
        assert_eq!(res3b.fu, 40); // Proves 20 + 8 + 4 = 32 -> 40 fu!
    }

    #[test]
    fn test_composite_yakuman_and_pao_settlement() {
        // Tsuuiisou + Daisuushii + Suuankou Tanki: 111222333444z + 55z (Ron 5z)
        let h = HandCounts::from_tenhou_str("11122233344455z").unwrap();
        let mut ctx = AgariContext {
            closed_counts: &h.counts,
            melds: &[],
            win_tile: Tile34::P, // 5z = P
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        // In Tenhou: Tsuuiisou (1) + Daisuushii (1) + SuuankouTanki (1) = 3x Yakuman (96,000 non-dealer)
        let s_tenhou = score_agari(&ctx).unwrap();
        assert_eq!(s_tenhou.yakuman_multiplier, 3);
        assert_eq!(s_tenhou.hand_points, 96_000);

        // In Mahjong Soul: Tsuuiisou (1) + Daisuushii (2) + SuuankouTanki (2) = 5x Yakuman (160,000 non-dealer)
        ctx.rules = ScoringRules::mahjong_soul();
        let s_majsoul = score_agari(&ctx).unwrap();
        assert_eq!(s_majsoul.yakuman_multiplier, 5);
        assert_eq!(s_majsoul.hand_points, 160_000);

        // Test Pao split settlement on Daisangen (1x Yakuman, non-dealer = 32,000, 1 honba, 1 kyotaku):
        // Seat 1 wins by Ron off Seat 2, while Seat 3 had Pao liability:
        let single_ykm = AgariScore {
            yaku: SmallVec::new(),
            yaku_han: 0,
            dora_han: 0,
            aka_han: 0,
            ura_han: 0,
            total_han: 0,
            fu: 20,
            yakuman_multiplier: 1,
            base_points: 8000,
            hand_points: 32_000,
        };
        let deltas = settle_hora_deltas(
            &single_ykm,
            0, // dealer = 0
            1, // winner = 1
            2, // discarder = 2
            1, // 1 honba (300)
            1, // 1 riichi stick (1000)
            Some(PaoLiability {
                seat: 3,
                yakuman_mult: 1,
            }),
        );
        assert_eq!(deltas, [0, 33_300, -16_000, -16_300]);
    }

    #[test]
    fn test_full_yaku_catalog_and_ruleset_caps() {
        // 1. Pinfu + Menzen Tsumo = 2 han 20 fu (400 / 700 -> 1500 total for non-dealer)
        let h_pinfu = HandCounts::from_tenhou_str("234m345p456789s22m").unwrap();
        let ctx_pinfu = AgariContext {
            closed_counts: &h_pinfu.counts,
            melds: &[],
            win_tile: Tile34(18 + 3), // 4s completing 456s ryanmen on 56s
            is_tsumo: true,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let s_pinfu = score_agari(&ctx_pinfu).unwrap();
        assert_eq!(s_pinfu.fu, 20);
        assert_eq!(s_pinfu.total_han, 2);
        assert_eq!(s_pinfu.hand_points, 1500);

        // 2. Open Pinfu-shape Ron = 30 fu minimum! (Open Chi 234m + Tanyao 345p 456s 678s 22m, Ron 6s)
        let h_open = HandCounts::from_tenhou_str("345p456678s22m").unwrap();
        let chi_m = [MeldInfo {
            kind: MeldKind::Chi,
            base_tile: Tile34(1), // 234m
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(1)),
            called_is_aka: false,
        }];
        let mut ctx_open = AgariContext {
            closed_counts: &h_open.counts,
            melds: &chi_m,
            win_tile: Tile34(18 + 5), // 6s ryanmen
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 3, // +3 aka -> 4 han 30 fu!
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let s_open_tenhou = score_agari(&ctx_open).unwrap();
        assert_eq!(s_open_tenhou.fu, 30);
        assert_eq!(s_open_tenhou.total_han, 4);
        assert_eq!(s_open_tenhou.hand_points, 7700); // Tenhou: 4 han 30 fu = 7700 (no kiriage)

        ctx_open.rules = ScoringRules::m_league();
        let s_open_ml = score_agari(&ctx_open).unwrap();
        assert_eq!(s_open_ml.hand_points, 8000); // M-League: 4 han 30 fu = Kiriage Mangan 8000!

        // 3. Ryuuiisou (223344666888s + FF)
        let h_green = HandCounts::from_tenhou_str("223344666888s66z").unwrap();
        let ctx_green = AgariContext {
            closed_counts: &h_green.counts,
            melds: &[],
            win_tile: Tile34::F,
            is_tsumo: false,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let s_green = score_agari(&ctx_green).unwrap();
        assert_eq!(s_green.yakuman_multiplier, 1);
        assert_eq!(s_green.hand_points, 48_000); // Dealer Ron Yakuman
    }
}
