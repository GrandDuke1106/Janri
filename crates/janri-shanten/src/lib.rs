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
    compute_private_distances_meld_only, compute_private_distances_meld_only_for_players,
    compute_private_distances_public_capped, compute_zero_table_wait_mask,
};
pub use score::{
    AgariScore, PaoLiability, ceil100, compute_hand_points, compute_hand_points_for_rules,
    score_agari, settle_hora_deltas, settle_hora_deltas_for_table,
};
pub use shanten::{
    ShantenAndUkeire, ShantenBreakdown, chiitoitsu_shanten, compute_shanten,
    compute_shanten_and_ukeire, compute_shanten_and_ukeire_for_players, compute_shanten_breakdown,
    compute_shanten_breakdown_for_players, compute_shanten_for_players, kokushi_shanten,
    normal_shanten, normal_shanten_for_players, tenpai_discards_mask,
    tenpai_discards_mask_for_players, tenpai_waits_mask, tenpai_waits_mask_for_players,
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
            kita_count: 0,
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
            kita_count: 0,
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
            kita_count: 0,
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
            kita_count: 0,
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
            kita_count: 0,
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
            kita_han: 0,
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
            kita_count: 0,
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
            kita_count: 0,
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
            kita_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou(),
        };
        let s_green = score_agari(&ctx_green).unwrap();
        assert_eq!(s_green.yakuman_multiplier, 1);
        assert_eq!(s_green.hand_points, 48_000); // Dealer Ron Yakuman
    }

    #[test]
    fn test_sanma_shanten_dp_dora_jump_kita_stacking_and_tsumo_loss() {
        // 1. 1m -> 9m Sanma dora jump (vs 4P 1m -> 2m)
        assert_eq!(Tile34(0).dora_from_indicator_for_players(4), Tile34(1));
        assert_eq!(Tile34(0).dora_from_indicator_for_players(3), Tile34(8));
        assert_eq!(Tile34(8).dora_from_indicator_for_players(3), Tile34(0));
        assert_eq!(Tile34::W.dora_from_indicator_for_players(3), Tile34::N);

        // 2. Sanma Manzu shanten & ukeire: 2m..8m strictly excluded from ukeire/waits!
        let h_sanma = HandCounts::from_tenhou_str("19m234567p234s11z").unwrap();
        let res3 = compute_shanten_and_ukeire_for_players(&h_sanma.counts, 0, 3);
        assert_eq!(res3.shanten, 1);
        for forbidden_m in 1..=7 {
            assert_eq!(
                res3.ukeire_mask & (1u64 << forbidden_m),
                0,
                "Sanma ukeire must never include 2m..8m (tile {forbidden_m})"
            );
        }
        // Tenpai hand `11m 234p 567p 234s 56s` waiting on 3-way Sanmenchan `1s / 4s / 7s`:
        let h_tenpai = HandCounts::from_tenhou_str("11m234567p23456s").unwrap();
        let waits3 = tenpai_waits_mask_for_players(&h_tenpai.counts, 0, 3);
        assert_eq!(
            waits3,
            (1u64 << 18) | (1u64 << (18 + 3)) | (1u64 << (18 + 6))
        );

        // 3. 16-family DP capacity zeroing for 2m..8m + total_kita deduction + S_2 (Pinzu <-> Souzu) equivariance
        let d_a = compute_private_distances_meld_only_for_players(&h_sanma.counts, &[], 0, 0, 3, 2);
        // Permute Pinzu <-> Souzu (`[0, 2, 1]`)
        let mut h_swapped = [0u8; 34];
        h_swapped[..9].copy_from_slice(&h_sanma.counts[..9]);
        h_swapped[9..18].copy_from_slice(&h_sanma.counts[18..27]);
        h_swapped[18..27].copy_from_slice(&h_sanma.counts[9..18]);
        h_swapped[27..34].copy_from_slice(&h_sanma.counts[27..34]);
        let d_b = compute_private_distances_meld_only_for_players(&h_swapped, &[], 0, 0, 3, 2);
        assert_eq!(d_a.seat_yaku, d_b.seat_yaku);
        assert_eq!(d_a.tile_struct[..9], d_b.tile_struct[..9]);
        assert_eq!(d_a.tile_struct[9..18], d_b.tile_struct[18..27]);
        assert_eq!(d_a.tile_struct[18..27], d_b.tile_struct[9..18]);
        assert_eq!(d_a.tile_struct[27..34], d_b.tile_struct[27..34]);
        for m in 1..=7 {
            assert_eq!(d_a.tile_struct[m], [DISTANCE_ABSENT; NUM_DISTANCE_FAMILIES]);
            assert_eq!(d_a.waits_after_discard[m], 0);
            assert_eq!(d_a.waits_current & (1u64 << m), 0);
        }

        // 4. `3z` (West) dora & ura-dora indicator stacking on extracted `Kita` (`4z`)
        // Hand: Riichi + Menzen Tsumo on `11m 234567p 234567s` (win_tile = 7s, Pinfu + Tsumo + Riichi = 3 han)
        // With `kita_count = 3`, `dora_indicators = [3z]`, `ura_dora_indicators = [3z]`:
        // Each extracted North yields 1 (Kita) + 1 (Dora) + 1 (Ura) = 3 han -> 9 bonus han -> 12 han Sanbaiman!
        let h_win = HandCounts::from_tenhou_str("11m234567p234567s").unwrap();
        let dora_ind = [Tile34::W];
        let ura_ind = [Tile34::W];
        let mut ctx_kita = AgariContext {
            closed_counts: &h_win.counts,
            melds: &[],
            win_tile: Tile34(18 + 6), // 7s
            is_tsumo: true,
            seat_wind: 1, // South non-dealer
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 3,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: ScoringRules::tenhou_sanma(),
        };
        let s_tsumo_loss = score_agari(&ctx_kita).unwrap();
        assert_eq!(s_tsumo_loss.kita_han, 3);
        assert_eq!(s_tsumo_loss.dora_han, 3);
        assert_eq!(s_tsumo_loss.ura_han, 3);
        assert_eq!(s_tsumo_loss.total_han, 12); // 3 yaku + 9 dora/kita/ura = Sanbaiman (base 6000)
        // Non-dealer Sanbaiman Tsumo:
        // Under Tsumo-Loss (`tsumo_loss = true`): dealer pays 12,000 + other ko pays 6,000 = 18,000!
        assert_eq!(s_tsumo_loss.hand_points, 18_000);
        let deltas_loss = settle_hora_deltas_for_table(
            &s_tsumo_loss,
            0, // dealer = 0
            1, // winner = 1 (non-dealer)
            1, // tsumo
            2, // 2 honba (200 pts/honba -> +200 from each of 2 opponents = +400 total!)
            1, // 1 kyotaku (+1000)
            None,
            3,    // 3 players
            200,  // honba_points = 200
            true, // tsumo_loss = true
        );
        assert_eq!(deltas_loss, [-12_200, 19_400, -6_200, 0]);

        // Under Marudori (`tsumo_loss = false`): full 4P total 24,000 split evenly in non-dealer Tsumo?
        // Wait: in Marudori non-dealer Tsumo, missing ko's 6,000 is split 3,000 each -> dealer pays 15,000, ko pays 9,000 = 24,000!
        ctx_kita.rules.tsumo_loss = false;
        let s_marudori = score_agari(&ctx_kita).unwrap();
        assert_eq!(s_marudori.hand_points, 24_000);
        let deltas_marudori =
            settle_hora_deltas_for_table(&s_marudori, 0, 1, 1, 2, 1, None, 3, 200, false);
        assert_eq!(deltas_marudori, [-15_200, 25_400, -9_200, 0]);

        // Sanma Ron honba = +200 * honba paid entirely by discarder, seat 3 delta == 0:
        ctx_kita.is_tsumo = false;
        let s_ron = score_agari(&ctx_kita).unwrap();
        assert_eq!(s_ron.hand_points, 24_000);
        let deltas_ron = settle_hora_deltas_for_table(&s_ron, 0, 1, 2, 2, 0, None, 3, 200, true);
        assert_eq!(deltas_ron, [0, 24_400, -24_400, 0]);
    }

    #[test]
    fn test_audit_tanyao_physical_4copy_cap_monotonicity_and_sanma_pao_tsumo_loss() {
        // 1. `[MED-10.2]` Tanyao DP 4-copy physical cap monotonicity:
        //    Hand `22225m 456p 456s 68s` holds all 4 copies of `2m`. Revealing `1m` (`dead[0] = 1`)
        //    must NEVER cause Tanyao DP distance (`family = 2`) to jump upward (+1)!
        let h_tanyao = HandCounts::from_tenhou_str("22225m456p45668s").unwrap();
        let dead_before = [0u8; 34];
        let mut dead_after_1m = [0u8; 34];
        dead_after_1m[0] = 1; // 1m discarded publicly
        let d_before =
            compute_private_distances_public_capped(&h_tanyao.counts, &[], &dead_before, 0, 0);
        let d_after =
            compute_private_distances_public_capped(&h_tanyao.counts, &[], &dead_after_1m, 0, 0);
        assert_eq!(
            d_before.seat_yaku[2], d_after.seat_yaku[2],
            "Tanyao seat_yaku[2] must not jump when non-Tanyao terminal 1m is revealed ({} vs {})",
            d_before.seat_yaku[2], d_after.seat_yaku[2]
        );
        for t in 1..8 {
            assert_eq!(
                d_before.tile_struct[t][2], d_after.tile_struct[t][2],
                "Tanyao tile_struct[{t}][2] must remain invariant to 1m reveal"
            );
        }

        // 2. `[MED-05.1]` 3P Sanma (`tsumo_loss = true`) Daisangen Pao Tsumo:
        //    Under Tenhou `00b9` Tsumo-Loss, non-dealer Yakuman Tsumo is `24,000` (`16,000 + 8,000`)
        //    and dealer Yakuman Tsumo is `32,000` (`16,000 * 2`), paid 100% by the Pao-liable player
        //    (plus full table Tsumo honba `2 * 200 * honba`), NOT 4P Ron `32,000 / 48,000`!
        let closed_daisangen = HandCounts::from_tenhou_str("11m234p").unwrap();
        let melds_daisangen = [
            MeldInfo {
                kind: MeldKind::Pon,
                base_tile: Tile34(31), // 5z Haku
                aka_count: 0,
                from_who: Some(0),
                called_tile: Some(Tile34(31)),
                called_is_aka: false,
            },
            MeldInfo {
                kind: MeldKind::Pon,
                base_tile: Tile34(32), // 6z Hatsu
                aka_count: 0,
                from_who: Some(2),
                called_tile: Some(Tile34(32)),
                called_is_aka: false,
            },
            MeldInfo {
                kind: MeldKind::Pon,
                base_tile: Tile34(33), // 7z Chun (triggers Pao on seat 2)
                aka_count: 0,
                from_who: Some(2),
                called_tile: Some(Tile34(33)),
                called_is_aka: false,
            },
        ];
        // Non-dealer winner = 1, dealer = 0, pao = Some(2), 1 honba (+100 * 2 = +200), 1 kyotaku (+1000)
        let ctx_ko = AgariContext {
            closed_counts: &closed_daisangen.counts,
            melds: &melds_daisangen,
            win_tile: Tile34(10), // 2p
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
            kita_count: 0,
            dora_indicators: &[],
            ura_dora_indicators: &[],
            rules: ScoringRules::tenhou_sanma(),
        };
        let pao = Some(PaoLiability {
            seat: 2,
            yakuman_mult: 1,
        });
        let sc_ko = score_agari(&ctx_ko).unwrap();
        assert_eq!(sc_ko.hand_points, 24_000);
        let deltas_ko_pao = settle_hora_deltas_for_table(&sc_ko, 0, 1, 1, 1, 1, pao, 3, 200, true);
        assert_eq!(
            deltas_ko_pao,
            [0, 25_200, -24_200, 0],
            "3P Sanma Tsumo-Loss non-dealer Pao Tsumo must charge liable player 24,000 + 200 honba"
        );

        // Dealer winner = 0, dealer = 0, pao = Some(2), 1 honba (+200), 0 kyotaku
        let mut ctx_oya = ctx_ko;
        ctx_oya.seat_wind = 0;
        let sc_oya = score_agari(&ctx_oya).unwrap();
        assert_eq!(sc_oya.hand_points, 32_000);
        let deltas_oya_pao =
            settle_hora_deltas_for_table(&sc_oya, 0, 0, 0, 1, 0, pao, 3, 200, true);
        assert_eq!(
            deltas_oya_pao,
            [32_200, 0, -32_200, 0],
            "3P Sanma Tsumo-Loss dealer Pao Tsumo must charge liable player 32,000 + 200 honba"
        );
    }
}
