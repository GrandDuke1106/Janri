//! Variance-reduced 4-seat symmetric duplicate wall evaluator (`evaluate_duplicate_4seat`)
//! with full per-round tactical telemetry (`TacticalStats`), optional Challenger selective
//! blind posterior search (`challenger_search`), zero-retraining conditioning ablation
//! (`anchor_zero_cond`), and GitHub Markdown `<details>` table rendering.
//!
//! For each `wall_seed`, runs 4 paired Hanchan games rotating `candidate` across East-1 seats `0, 1, 2, 3`
//! against 3 `baseline` opponents while dealing the exact same deterministic 136-tile wall at every
//! `(round_number, honba)` coordinate. Eliminates initial deal luck and seat-wind/tie-break asymmetry,
//! achieving exact zero-bias symmetry (`mean_utility == 0.0`, `mean_rank == 2.50`, `paired_se == 0.0`,
//! and identical Challenger vs Anchor tactical rates) whenever `candidate == baseline`.

use crate::batcher::BatchClient;
use crate::buffer::compute_terminal_v_dp;
use crate::v2_runner::{
    DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES, V2MultiEngineRingPool, apply_stepper_tick_actions,
};
use anyhow::Result;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    Action, DecisionPhase, GameState, KyokuOutcome, KyokuState, LegalActionMask, RankWeights,
    RulesetConfig, TieBreakPolicy, V2Action, V2LegalMask, V2RewardCond, V2TableStepper, Wall,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, ModelGeneration, V2_DEFAULT_EVAL_ALPHA,
    V2InferenceOutput, select_v2_greedy_with_gating,
};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::sync::Arc;

pub(crate) const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const CI95_Z: f64 = 1.96;

/// Configuration for 4-seat symmetric duplicate wall evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateConfig {
    /// Number of 4-game symmetric wall clusters (`total_games = 4 * num_wall_sets`).
    pub num_wall_sets: usize,
    pub ruleset: RulesetConfig,
    pub base_seed: u64,
    /// Inference gating (`deal_in_risk_penalty`, `enable_all_last_minogashi_gate`) applied to Challenger (`x1`).
    pub gating: InferenceGatingConfig,
    /// Inference gating applied to Anchor (`x3`); defaults to ungated `InferenceGatingConfig::default()` for clean A/B testing.
    #[serde(default)]
    pub anchor_gating: InferenceGatingConfig,
    /// Optional selective blind posterior search enabled strictly for the Challenger seat (`1` seat/game).
    #[serde(default)]
    pub challenger_search: Option<SearchConfig>,
    /// When `true`, table rules and terminal settlement follow `ruleset`, while Anchor inference
    /// receives `RankWeights::TENHOU` (`Δw = 0`) to measure `AdaRMSNorm(Δw)` conditioning gain with zero retraining.
    #[serde(default)]
    pub anchor_zero_cond: bool,
}

impl Default for DuplicateConfig {
    fn default() -> Self {
        Self {
            num_wall_sets: 64,
            ruleset: RulesetConfig::tenhou_hanchan(),
            base_seed: 2026,
            gating: InferenceGatingConfig::default(),
            anchor_gating: InferenceGatingConfig::default(),
            challenger_search: None,
            anchor_zero_cond: false,
        }
    }
}

/// Comprehensive per-seat game & round tactical profile collected across all duplicate games.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct TacticalStats {
    /// Total seat-games played (`4 * num_wall_sets` for Challenger `x1`; `12 * num_wall_sets` for Anchor `x3`).
    pub games: usize,
    /// Total kyoku seat-participations.
    pub rounds: usize,
    /// Total kyokus played as dealer (`oya`).
    pub dealer_rounds: usize,
    /// Exact `[1st, 2nd, 3rd, 4th]` placement counts (supports fractional `0.5` splits under `SplitRankWeights`).
    pub rank_counts: [f64; 4],
    /// Empirical `[1st, 2nd, 3rd, 4th]` placement rates (`sum == 1.0`).
    pub rank_rates: [f64; 4],
    /// Average 1-indexed placement in `[1.0, 4.0]`.
    pub mean_rank: f64,
    /// Expected Tenhou Phoenix 7-dan pt/game (`+90 * r1 + 45 * r2 + 0 * r3 - 135 * r4`).
    pub tenhou_7dan_pt_ev: f64,
    /// Expected zero-sum Mahjong Soul Jade/Throne Saint net pt/game (`+144 * r1 + 76 * r2 + 12 * r3 - 232 * r4 + avg_game_delta_score / 1000`).
    #[serde(default)]
    pub majsoul_pt_ev: f64,
    /// Expected M-League zero-sum placement pt/game (`+50 * r1 + 10 * r2 - 10 * r3 - 50 * r4`).
    pub m_league_pt_ev: f64,
    /// Number of seat-games ending with raw points `< 0`.
    pub tobi_count: usize,
    /// Fraction of seat-games ending with raw points `< 0`.
    pub tobi_rate: f64,
    /// Mean end-of-game point delta from `start_score` (including final leftover kyotaku distribution).
    pub avg_game_delta_score: f64,
    /// Mean single-kyoku net point delta (`kyoku_end_score - kyoku_start_score`).
    pub avg_round_delta_score: f64,
    pub win_count: usize,
    pub win_rate: f64,
    pub tsumo_win_count: usize,
    pub tsumo_rate_among_wins: f64,
    pub deal_in_count: usize,
    pub deal_in_rate: f64,
    /// Kyokus where this seat made `>= 1` open call (`Chi`, `Pon`, `Daiminkan`, or `Kakan`; excludes closed `Ankan`).
    pub call_count: usize,
    pub call_rate: f64,
    /// Kyokus where this seat had an accepted Riichi (`is_riichi == true`).
    pub riichi_count: usize,
    pub riichi_rate: f64,
    /// Total draw kyokus (exhaustive + abortive).
    pub ryukyoku_count: usize,
    pub ryukyoku_rate: f64,
    pub exhaustive_draw_count: usize,
    pub exhaustive_draw_tenpai_rate: f64,
    /// All-Last kyokus where this seat started as 1st-place dealer (`oya`).
    pub south4_leading_dealer_rounds: usize,
    /// Open-call (`Furo`) rate when starting All-Last as 1st-place dealer.
    pub south4_leading_dealer_call_rate: f64,
    /// Mean pure hand value (`AgariScore::hand_points`) across all wins.
    pub avg_win_score: f64,
    pub avg_dealer_win_score: f64,
    pub avg_non_dealer_win_score: f64,
    pub avg_riichi_win_score: f64,
    pub avg_call_win_score: f64,
    pub avg_dama_win_score: f64,
    pub avg_win_turn: f64,
    /// Mean pure hand points paid on deal-in rounds.
    pub avg_deal_in_score: f64,
    pub avg_deal_in_turn: f64,
    pub avg_riichi_turn: f64,
    pub win_rate_after_riichi: f64,
    pub deal_in_rate_after_riichi: f64,
    /// Fraction of accepted riichis declared after `>= 1` opponent had already declared riichi earlier in the kyoku.
    pub chasing_riichi_rate: f64,
    pub win_rate_after_call: f64,
    pub deal_in_rate_after_call: f64,
}

impl Default for TacticalStats {
    fn default() -> Self {
        Self {
            games: 0,
            rounds: 0,
            dealer_rounds: 0,
            rank_counts: [0.0; 4],
            rank_rates: [0.25; 4],
            mean_rank: 2.5,
            tenhou_7dan_pt_ev: 0.0,
            majsoul_pt_ev: 0.0,
            m_league_pt_ev: 0.0,
            tobi_count: 0,
            tobi_rate: 0.0,
            avg_game_delta_score: 0.0,
            avg_round_delta_score: 0.0,
            win_count: 0,
            win_rate: 0.0,
            tsumo_win_count: 0,
            tsumo_rate_among_wins: 0.0,
            deal_in_count: 0,
            deal_in_rate: 0.0,
            call_count: 0,
            call_rate: 0.0,
            riichi_count: 0,
            riichi_rate: 0.0,
            ryukyoku_count: 0,
            ryukyoku_rate: 0.0,
            exhaustive_draw_count: 0,
            exhaustive_draw_tenpai_rate: 0.0,
            south4_leading_dealer_rounds: 0,
            south4_leading_dealer_call_rate: 0.0,
            avg_win_score: 0.0,
            avg_dealer_win_score: 0.0,
            avg_non_dealer_win_score: 0.0,
            avg_riichi_win_score: 0.0,
            avg_call_win_score: 0.0,
            avg_dama_win_score: 0.0,
            avg_win_turn: 0.0,
            avg_deal_in_score: 0.0,
            avg_deal_in_turn: 0.0,
            avg_riichi_turn: 0.0,
            win_rate_after_riichi: 0.0,
            deal_in_rate_after_riichi: 0.0,
            chasing_riichi_rate: 0.0,
            win_rate_after_call: 0.0,
            deal_in_rate_after_call: 0.0,
        }
    }
}

/// Paired cluster evaluation report produced by [`evaluate_duplicate_4seat`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DuplicateReport {
    pub num_wall_sets: usize,
    pub total_games: usize,
    pub mean_utility: f64,
    pub paired_se_utility: f64,
    pub ci95_utility: (f64, f64),
    /// Unbiased pre-first-draw 13-tile 4-hand rotation `AIVAT` variance-reduced utility estimate.
    #[serde(default)]
    pub aivat_utility: f64,
    /// Paired cluster standard error of `aivat_utility`.
    #[serde(default)]
    pub paired_se_aivat_utility: f64,
    /// 95% confidence interval `(low, high)` for `aivat_utility`.
    #[serde(default)]
    pub ci95_aivat_utility: (f64, f64),
    /// Mean 1-indexed finish rank in `[1.0, 4.0]` (neutral baseline `2.50`).
    pub mean_rank: f64,
    pub paired_se_rank: f64,
    pub ci95_rank: (f64, f64),
    /// Empirical `[1st, 2nd, 3rd, 4th]` finish rates across `total_games` (sums to `1.0`).
    pub rank_rates: [f64; 4],
    /// Tenhou Phoenix 7-dan expected ranking point EV per Hanchan (`+90 * r1 + 45 * r2 + 0 * r3 - 135 * r4`).
    pub tenhou_7dan_pt_ev: f64,
    /// Paired cluster standard error of `tenhou_7dan_pt_ev`.
    pub paired_se_tenhou_7dan_pt: f64,
    /// 95% confidence interval `(low, high)` for `tenhou_7dan_pt_ev`.
    pub ci95_tenhou_7dan_pt: (f64, f64),
    /// Unbiased 13-tile 4-hand rotation `AIVAT` Tenhou Phoenix 7-dan expected `pt/game`.
    #[serde(default)]
    pub aivat_tenhou_7dan_pt_ev: f64,
    /// Paired cluster standard error of `aivat_tenhou_7dan_pt_ev`.
    #[serde(default)]
    pub paired_se_aivat_tenhou_7dan_pt: f64,
    /// 95% confidence interval `(low, high)` for `aivat_tenhou_7dan_pt_ev`.
    #[serde(default)]
    pub ci95_aivat_tenhou_7dan_pt: (f64, f64),
    /// Zero-centered Mahjong Soul Jade/Throne Saint net ranking point EV per Hanchan (placement + `(score - start_score) / 1000`).
    #[serde(default)]
    pub majsoul_pt_ev: f64,
    /// Paired cluster standard error of `majsoul_pt_ev`.
    #[serde(default)]
    pub paired_se_majsoul_pt: f64,
    /// 95% confidence interval `(low, high)` for `majsoul_pt_ev`.
    #[serde(default)]
    pub ci95_majsoul_pt: (f64, f64),
    /// Zero-sum M-League placement EV (`+50 * r1 + 10 * r2 - 10 * r3 - 50 * r4`, equal to `20.0 * mean_utility` under M-League).
    pub m_league_pt_ev: f64,
    /// Paired cluster standard error of `m_league_pt_ev`.
    pub paired_se_m_league_pt: f64,
    /// 95% confidence interval `(low, high)` for `m_league_pt_ev`.
    pub ci95_m_league_pt: (f64, f64),
    /// Whether Anchor inference forced `RankWeights::TENHOU` (`Δw = 0`).
    pub anchor_zero_cond: bool,
    /// Total non-forced (`legal_mask.count() >= 2`) decisions made by Challenger across `total_games`.
    pub challenger_non_forced_decisions: usize,
    /// Subset of Challenger non-forced decisions where selective blind posterior search activated (`num_worlds_evaluated > 0`).
    pub challenger_search_triggered_decisions: usize,
    /// Empirical Challenger search activation rate (`challenger_search_triggered_decisions / challenger_non_forced_decisions`).
    pub search_trigger_rate: f64,
    /// Detailed tactical telemetry for `Challenger (x1)` (`4 * num_wall_sets` seat-games).
    pub challenger_stats: TacticalStats,
    /// Detailed tactical telemetry for `Anchor (x3)` (`12 * num_wall_sets` seat-games).
    pub anchor_stats: TacticalStats,
}

impl DuplicateReport {
    /// Render a publication-ready GitHub Markdown summary table plus a collapsible `<details>`
    /// two-column tactical comparison (`Challenger x1` vs `Anchor x3`).
    pub fn render_markdown_details(
        &self,
        challenger_label: &str,
        anchor_label: &str,
        ruleset_label: &str,
    ) -> String {
        let mut md = String::with_capacity(4096);
        let u_margin = CI95_Z * self.paired_se_utility;
        let au_margin = CI95_Z * self.paired_se_aivat_utility;
        let r_margin = CI95_Z * self.paired_se_rank;
        let th_margin = CI95_Z * self.paired_se_tenhou_7dan_pt;
        let ath_margin = CI95_Z * self.paired_se_aivat_tenhou_7dan_pt;
        let ms_margin = CI95_Z * self.paired_se_majsoul_pt;
        let ml_margin = CI95_Z * self.paired_se_m_league_pt;

        let _ = writeln!(
            md,
            "### `{challenger_label}` vs `{anchor_label}` (`{ruleset_label}`, {} 复式牌山簇 / {} 半庄)",
            self.num_wall_sets, self.total_games
        );
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "| 核心配对评测指标 | `Challenger (x1)` (`{challenger_label}`) | `95% CI` (`± 1.96 SE`) |"
        );
        let _ = writeln!(md, "| :--- | :---: | :---: |");
        let _ = writeln!(
            md,
            "| **净胜顺位效用 (`Mean Utility`)** | **`{:+.4}`** ± `{:.4}` | `[{:+.4}, {:+.4}]` |",
            self.mean_utility, u_margin, self.ci95_utility.0, self.ci95_utility.1
        );
        let _ = writeln!(
            md,
            "| **无偏配牌降方差效用 (`AIVAT Utility`)** | **`{:+.4}`** ± `{:.4}` | `[{:+.4}, {:+.4}]` |",
            self.aivat_utility, au_margin, self.ci95_aivat_utility.0, self.ci95_aivat_utility.1
        );
        let _ = writeln!(
            md,
            "| **天凤七段配点 (`Tenhou 7-dan pt/game`)** | **`{:+.2} pt`** ± `{:.2}` | `[{:+.2}, {:+.2}]` |",
            self.tenhou_7dan_pt_ev,
            th_margin,
            self.ci95_tenhou_7dan_pt.0,
            self.ci95_tenhou_7dan_pt.1
        );
        let _ = writeln!(
            md,
            "| **天凤七段无偏降方差 (`AIVAT Tenhou 7-dan pt/game`)** | **`{:+.2} pt`** ± `{:.2}` | `[{:+.2}, {:+.2}]` |",
            self.aivat_tenhou_7dan_pt_ev,
            ath_margin,
            self.ci95_aivat_tenhou_7dan_pt.0,
            self.ci95_aivat_tenhou_7dan_pt.1
        );
        let _ = writeln!(
            md,
            "| **雀魂玉/王座雀圣净胜 (`Majsoul Saint pt/game`)** | **`{:+.2} pt`** ± `{:.2}` | `[{:+.2}, {:+.2}]` |",
            self.majsoul_pt_ev, ms_margin, self.ci95_majsoul_pt.0, self.ci95_majsoul_pt.1
        );
        let _ = writeln!(
            md,
            "| **M-League 等价马点 (`ML pt/game`)** | **`{:+.2} pt`** ± `{:.2}` | `[{:+.2}, {:+.2}]` |",
            self.m_league_pt_ev, ml_margin, self.ci95_m_league_pt.0, self.ci95_m_league_pt.1
        );
        let _ = writeln!(
            md,
            "| **平均顺位 (`Avg Rank`)** | **`{:.4}`** ± `{:.4}` | `[{:.4}, {:.4}]` |",
            self.mean_rank, r_margin, self.ci95_rank.0, self.ci95_rank.1
        );
        let is_sanma = self.num_wall_sets > 0 && self.total_games == 3 * self.num_wall_sets;
        let anchor_mult = if is_sanma { "x2" } else { "x3" };
        if is_sanma {
            let _ = writeln!(
                md,
                "| **三顺位分布 (`1st / 2nd / 3rd`)** | `{:.2}% / {:.2}% / {:.2}%` | 对称零偏基准 `33.33% × 3` |",
                self.rank_rates[0] * 100.0,
                self.rank_rates[1] * 100.0,
                self.rank_rates[2] * 100.0,
            );
        } else {
            let _ = writeln!(
                md,
                "| **四顺位分布 (`1st / 2nd / 3rd / 4th`)** | `{:.2}% / {:.2}% / {:.2}% / {:.2}%` | 对称零偏基准 `25.00% × 4` |",
                self.rank_rates[0] * 100.0,
                self.rank_rates[1] * 100.0,
                self.rank_rates[2] * 100.0,
                self.rank_rates[3] * 100.0,
            );
        }
        if self.challenger_search_triggered_decisions > 0 {
            let _ = writeln!(
                md,
                "| **盲后验搜索实测激活率 (`Search Trigger Rate`)** | **`{:.2}%`** (`{} / {}` 非强制决策步) | 按需选择性触发 |",
                self.search_trigger_rate * 100.0,
                self.challenger_search_triggered_decisions,
                self.challenger_non_forced_decisions
            );
        }
        if self.anchor_zero_cond {
            let _ = writeln!(
                md,
                "| **Anchor 条件向量模式** | `anchor_zero_cond = true` (`Δw = 0`) | 零重训条件调制消融模式 |"
            );
        }

        let c = &self.challenger_stats;
        let a = &self.anchor_stats;
        let _ = writeln!(md);
        let _ = writeln!(md, "<details>");
        let _ = writeln!(
            md,
            "<summary>详细对局战术统计面板 (`{challenger_label}` x1 vs `{anchor_label}` {anchor_mult})</summary>"
        );
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "| 统计指标 (`Metric`) | `{challenger_label}` (`x1`) | `{anchor_label}` (`{anchor_mult}`) |"
        );
        let _ = writeln!(md, "| :--- | :---: | :---: |");
        let _ = writeln!(
            md,
            "| **对局座次数 (`Seat-Games`)** | `{}` | `{}` |",
            c.games, a.games
        );
        let _ = writeln!(
            md,
            "| **累计小局座次数 (`Rounds`)** | `{}` | `{}` |",
            c.rounds, a.rounds
        );
        let _ = writeln!(
            md,
            "| **亲家小局数 (`Dealer rounds`)** | `{}` | `{}` |",
            c.dealer_rounds, a.dealer_rounds
        );
        let _ = writeln!(
            md,
            "| **平均顺位 (`Avg rank`)** | `{:.4}` | `{:.4}` |",
            c.mean_rank, a.mean_rank
        );
        let _ = writeln!(
            md,
            "| **天凤七段配点 (`Tenhou 7d pt/game`)** | `{:+.2}` | `{:+.2}` |",
            c.tenhou_7dan_pt_ev, a.tenhou_7dan_pt_ev
        );
        let _ = writeln!(
            md,
            "| **M-League 马点 (`ML pt/game`)** | `{:+.2}` | `{:+.2}` |",
            c.m_league_pt_ev, a.m_league_pt_ev
        );
        let _ = writeln!(
            md,
            "| **一位率 (`1st rate`)** | `{:.2}%` (`{:.1}`) | `{:.2}%` (`{:.1}`) |",
            c.rank_rates[0] * 100.0,
            c.rank_counts[0],
            a.rank_rates[0] * 100.0,
            a.rank_counts[0]
        );
        let _ = writeln!(
            md,
            "| **二位率 (`2nd rate`)** | `{:.2}%` (`{:.1}`) | `{:.2}%` (`{:.1}`) |",
            c.rank_rates[1] * 100.0,
            c.rank_counts[1],
            a.rank_rates[1] * 100.0,
            a.rank_counts[1]
        );
        let _ = writeln!(
            md,
            "| **三位率 (`3rd rate`)** | `{:.2}%` (`{:.1}`) | `{:.2}%` (`{:.1}`) |",
            c.rank_rates[2] * 100.0,
            c.rank_counts[2],
            a.rank_rates[2] * 100.0,
            a.rank_counts[2]
        );
        let _ = writeln!(
            md,
            "| **四位率 (`4th rate`)** | `{:.2}%` (`{:.1}`) | `{:.2}%` (`{:.1}`) |",
            c.rank_rates[3] * 100.0,
            c.rank_counts[3],
            a.rank_rates[3] * 100.0,
            a.rank_counts[3]
        );
        let _ = writeln!(
            md,
            "| **击飞/负分终局率 (`Tobi rate`)** | `{:.2}%` | `{:.2}%` |",
            c.tobi_rate * 100.0,
            a.tobi_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **场均终局素点净增 (`Avg game delta`)** | `{:+.1}` | `{:+.1}` |",
            c.avg_game_delta_score, a.avg_game_delta_score
        );
        let _ = writeln!(
            md,
            "| **局均素点收支 (`Avg round delta`)** | `{:+.1}` | `{:+.1}` |",
            c.avg_round_delta_score, a.avg_round_delta_score
        );
        let _ = writeln!(
            md,
            "| **和牌率 (`Win rate`)** | `{:.2}%` | `{:.2}%` |",
            c.win_rate * 100.0,
            a.win_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **和牌自摸占比 (`Tsumo ratio`)** | `{:.2}%` | `{:.2}%` |",
            c.tsumo_rate_among_wins * 100.0,
            a.tsumo_rate_among_wins * 100.0
        );
        let _ = writeln!(
            md,
            "| **放铳率 (`Deal-in rate`)** | `{:.2}%` | `{:.2}%` |",
            c.deal_in_rate * 100.0,
            a.deal_in_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **副露率 (`Call / Furo rate`)** | `{:.2}%` | `{:.2}%` |",
            c.call_rate * 100.0,
            a.call_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **立直率 (`Riichi rate`)** | `{:.2}%` | `{:.2}%` |",
            c.riichi_rate * 100.0,
            a.riichi_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **流局率 (`Ryukyoku rate`)** | `{:.2}%` | `{:.2}%` |",
            c.ryukyoku_rate * 100.0,
            a.ryukyoku_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **荒牌流局听牌率 (`Exhaustive draw tenpai`)** | `{:.2}%` | `{:.2}%` |",
            c.exhaustive_draw_tenpai_rate * 100.0,
            a.exhaustive_draw_tenpai_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **All-Last 领先亲家副露率 (`South-4 1st dealer call`)** | `{:.2}%` (`n={}`) | `{:.2}%` (`n={}`) |",
            c.south4_leading_dealer_call_rate * 100.0,
            c.south4_leading_dealer_rounds,
            a.south4_leading_dealer_call_rate * 100.0,
            a.south4_leading_dealer_rounds
        );
        let _ = writeln!(
            md,
            "| **平均和牌素点 (`Avg win score`)** | `{:.0}` | `{:.0}` |",
            c.avg_win_score, a.avg_win_score
        );
        let _ = writeln!(
            md,
            "| **└ 亲家平均和牌素点 (`Avg dealer win`)** | `{:.0}` | `{:.0}` |",
            c.avg_dealer_win_score, a.avg_dealer_win_score
        );
        let _ = writeln!(
            md,
            "| **└ 子家平均和牌素点 (`Avg non-dealer win`)** | `{:.0}` | `{:.0}` |",
            c.avg_non_dealer_win_score, a.avg_non_dealer_win_score
        );
        let _ = writeln!(
            md,
            "| **└ 立直平均和牌素点 (`Avg riichi win`)** | `{:.0}` | `{:.0}` |",
            c.avg_riichi_win_score, a.avg_riichi_win_score
        );
        let _ = writeln!(
            md,
            "| **└ 副露平均和牌素点 (`Avg call win`)** | `{:.0}` | `{:.0}` |",
            c.avg_call_win_score, a.avg_call_win_score
        );
        let _ = writeln!(
            md,
            "| **└ 门清默听平均和牌素点 (`Avg dama win`)** | `{:.0}` | `{:.0}` |",
            c.avg_dama_win_score, a.avg_dama_win_score
        );
        let _ = writeln!(
            md,
            "| **平均和牌巡目 (`Avg win turn`)** | `{:.2}` | `{:.2}` |",
            c.avg_win_turn, a.avg_win_turn
        );
        let _ = writeln!(
            md,
            "| **平均放铳失点 (`Avg deal-in score`)** | `{:.0}` | `{:.0}` |",
            c.avg_deal_in_score, a.avg_deal_in_score
        );
        let _ = writeln!(
            md,
            "| **平均放铳巡目 (`Avg deal-in turn`)** | `{:.2}` | `{:.2}` |",
            c.avg_deal_in_turn, a.avg_deal_in_turn
        );
        let _ = writeln!(
            md,
            "| **平均立直巡目 (`Avg riichi turn`)** | `{:.2}` | `{:.2}` |",
            c.avg_riichi_turn, a.avg_riichi_turn
        );
        let _ = writeln!(
            md,
            "| **立直后和牌率 (`Win rate after riichi`)** | `{:.2}%` | `{:.2}%` |",
            c.win_rate_after_riichi * 100.0,
            a.win_rate_after_riichi * 100.0
        );
        let _ = writeln!(
            md,
            "| **立直后放铳率 (`Deal-in rate after riichi`)** | `{:.2}%` | `{:.2}%` |",
            c.deal_in_rate_after_riichi * 100.0,
            a.deal_in_rate_after_riichi * 100.0
        );
        let _ = writeln!(
            md,
            "| **追立率 (`Chasing riichi rate`)** | `{:.2}%` | `{:.2}%` |",
            c.chasing_riichi_rate * 100.0,
            a.chasing_riichi_rate * 100.0
        );
        let _ = writeln!(
            md,
            "| **副露后和牌率 (`Win rate after call`)** | `{:.2}%` | `{:.2}%` |",
            c.win_rate_after_call * 100.0,
            a.win_rate_after_call * 100.0
        );
        let _ = writeln!(
            md,
            "| **副露后放铳率 (`Deal-in rate after call`)** | `{:.2}%` | `{:.2}%` |",
            c.deal_in_rate_after_call * 100.0,
            a.deal_in_rate_after_call * 100.0
        );
        let _ = writeln!(md);
        let _ = writeln!(md, "</details>");
        md
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct SideStatsAccum {
    games: usize,
    rounds: usize,
    dealer_rounds: usize,
    rank_counts: [f64; 4],
    tobi_count: usize,
    game_delta_score_sum: f64,
    round_delta_score_sum: i64,
    win_count: usize,
    tsumo_win_count: usize,
    dealer_win_count: usize,
    non_dealer_win_count: usize,
    riichi_win_count: usize,
    call_win_count: usize,
    dama_win_count: usize,
    win_score_sum: i64,
    dealer_win_score_sum: i64,
    non_dealer_win_score_sum: i64,
    riichi_win_score_sum: i64,
    call_win_score_sum: i64,
    dama_win_score_sum: i64,
    win_turn_sum: usize,
    deal_in_count: usize,
    deal_in_score_sum: i64,
    deal_in_turn_sum: usize,
    deal_in_after_riichi_count: usize,
    deal_in_after_call_count: usize,
    call_count: usize,
    riichi_count: usize,
    riichi_turn_sum: usize,
    chasing_riichi_count: usize,
    ryukyoku_count: usize,
    exhaustive_draw_count: usize,
    exhaustive_draw_tenpai_count: usize,
    south4_leading_dealer_rounds: usize,
    south4_leading_dealer_call_count: usize,
}

impl SideStatsAccum {
    pub(crate) fn record_finished_seat_game(
        &mut self,
        probs: [f64; 4],
        is_tobi: bool,
        game_delta_score: f64,
    ) {
        self.games += 1;
        for (dst, &p) in self.rank_counts.iter_mut().zip(probs.iter()) {
            *dst += p;
        }
        if is_tobi {
            self.tobi_count += 1;
        }
        self.game_delta_score_sum += game_delta_score;
    }

    fn merge(&mut self, other: &Self) {
        self.games += other.games;
        self.rounds += other.rounds;
        self.dealer_rounds += other.dealer_rounds;
        for (dst, &src) in self.rank_counts.iter_mut().zip(other.rank_counts.iter()) {
            *dst += src;
        }
        self.tobi_count += other.tobi_count;
        self.game_delta_score_sum += other.game_delta_score_sum;
        self.round_delta_score_sum += other.round_delta_score_sum;
        self.win_count += other.win_count;
        self.tsumo_win_count += other.tsumo_win_count;
        self.dealer_win_count += other.dealer_win_count;
        self.non_dealer_win_count += other.non_dealer_win_count;
        self.riichi_win_count += other.riichi_win_count;
        self.call_win_count += other.call_win_count;
        self.dama_win_count += other.dama_win_count;
        self.win_score_sum += other.win_score_sum;
        self.dealer_win_score_sum += other.dealer_win_score_sum;
        self.non_dealer_win_score_sum += other.non_dealer_win_score_sum;
        self.riichi_win_score_sum += other.riichi_win_score_sum;
        self.call_win_score_sum += other.call_win_score_sum;
        self.dama_win_score_sum += other.dama_win_score_sum;
        self.win_turn_sum += other.win_turn_sum;
        self.deal_in_count += other.deal_in_count;
        self.deal_in_score_sum += other.deal_in_score_sum;
        self.deal_in_turn_sum += other.deal_in_turn_sum;
        self.deal_in_after_riichi_count += other.deal_in_after_riichi_count;
        self.deal_in_after_call_count += other.deal_in_after_call_count;
        self.call_count += other.call_count;
        self.riichi_count += other.riichi_count;
        self.riichi_turn_sum += other.riichi_turn_sum;
        self.chasing_riichi_count += other.chasing_riichi_count;
        self.ryukyoku_count += other.ryukyoku_count;
        self.exhaustive_draw_count += other.exhaustive_draw_count;
        self.exhaustive_draw_tenpai_count += other.exhaustive_draw_tenpai_count;
        self.south4_leading_dealer_rounds += other.south4_leading_dealer_rounds;
        self.south4_leading_dealer_call_count += other.south4_leading_dealer_call_count;
    }

    fn finalize_for_players(&self, is_sanma: bool) -> TacticalStats {
        let div = |num: f64, den: usize| -> f64 { if den > 0 { num / (den as f64) } else { 0.0 } };
        let avg_game_delta_score = div(self.game_delta_score_sum, self.games);
        let (rank_rates, mean_rank, tenhou_7dan_pt_ev, majsoul_pt_ev, m_league_pt_ev) = if is_sanma
        {
            let rr = if self.games > 0 {
                [
                    self.rank_counts[0] / (self.games as f64),
                    self.rank_counts[1] / (self.games as f64),
                    self.rank_counts[2] / (self.games as f64),
                    0.0,
                ]
            } else {
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
            };
            let mr = 1.0 * rr[0] + 2.0 * rr[1] + 3.0 * rr[2];
            let th = 90.0 * rr[0] + 22.5 * rr[1] - 112.5 * rr[2];
            let ms = 105.0 * rr[0] - 105.0 * rr[2] + avg_game_delta_score / 1_000.0;
            let ml = 75.0 * rr[0] - 75.0 * rr[2];
            (rr, mr, th, ms, ml)
        } else {
            let rr = if self.games > 0 {
                [
                    self.rank_counts[0] / (self.games as f64),
                    self.rank_counts[1] / (self.games as f64),
                    self.rank_counts[2] / (self.games as f64),
                    self.rank_counts[3] / (self.games as f64),
                ]
            } else {
                [0.25; 4]
            };
            let mr = 1.0 * rr[0] + 2.0 * rr[1] + 3.0 * rr[2] + 4.0 * rr[3];
            let th = 90.0 * rr[0] + 45.0 * rr[1] - 135.0 * rr[3];
            let ms = 144.0 * rr[0] + 76.0 * rr[1] + 12.0 * rr[2] - 232.0 * rr[3]
                + avg_game_delta_score / 1_000.0;
            let ml = 45.0 * rr[0] + 5.0 * rr[1] - 15.0 * rr[2] - 35.0 * rr[3]
                + avg_game_delta_score / 1_000.0;
            (rr, mr, th, ms, ml)
        };

        TacticalStats {
            games: self.games,
            rounds: self.rounds,
            dealer_rounds: self.dealer_rounds,
            rank_counts: self.rank_counts,
            rank_rates,
            mean_rank,
            tenhou_7dan_pt_ev,
            majsoul_pt_ev,
            m_league_pt_ev,
            tobi_count: self.tobi_count,
            tobi_rate: div(self.tobi_count as f64, self.games),
            avg_game_delta_score,
            avg_round_delta_score: div(self.round_delta_score_sum as f64, self.rounds),
            win_count: self.win_count,
            win_rate: div(self.win_count as f64, self.rounds),
            tsumo_win_count: self.tsumo_win_count,
            tsumo_rate_among_wins: div(self.tsumo_win_count as f64, self.win_count),
            deal_in_count: self.deal_in_count,
            deal_in_rate: div(self.deal_in_count as f64, self.rounds),
            call_count: self.call_count,
            call_rate: div(self.call_count as f64, self.rounds),
            riichi_count: self.riichi_count,
            riichi_rate: div(self.riichi_count as f64, self.rounds),
            ryukyoku_count: self.ryukyoku_count,
            ryukyoku_rate: div(self.ryukyoku_count as f64, self.rounds),
            exhaustive_draw_count: self.exhaustive_draw_count,
            exhaustive_draw_tenpai_rate: div(
                self.exhaustive_draw_tenpai_count as f64,
                self.exhaustive_draw_count,
            ),
            south4_leading_dealer_rounds: self.south4_leading_dealer_rounds,
            south4_leading_dealer_call_rate: div(
                self.south4_leading_dealer_call_count as f64,
                self.south4_leading_dealer_rounds,
            ),
            avg_win_score: div(self.win_score_sum as f64, self.win_count),
            avg_dealer_win_score: div(self.dealer_win_score_sum as f64, self.dealer_win_count),
            avg_non_dealer_win_score: div(
                self.non_dealer_win_score_sum as f64,
                self.non_dealer_win_count,
            ),
            avg_riichi_win_score: div(self.riichi_win_score_sum as f64, self.riichi_win_count),
            avg_call_win_score: div(self.call_win_score_sum as f64, self.call_win_count),
            avg_dama_win_score: div(self.dama_win_score_sum as f64, self.dama_win_count),
            avg_win_turn: div(self.win_turn_sum as f64, self.win_count),
            avg_deal_in_score: div(self.deal_in_score_sum as f64, self.deal_in_count),
            avg_deal_in_turn: div(self.deal_in_turn_sum as f64, self.deal_in_count),
            avg_riichi_turn: div(self.riichi_turn_sum as f64, self.riichi_count),
            win_rate_after_riichi: div(self.riichi_win_count as f64, self.riichi_count),
            deal_in_rate_after_riichi: div(
                self.deal_in_after_riichi_count as f64,
                self.riichi_count,
            ),
            chasing_riichi_rate: div(self.chasing_riichi_count as f64, self.riichi_count),
            win_rate_after_call: div(self.call_win_count as f64, self.call_count),
            deal_in_rate_after_call: div(self.deal_in_after_call_count as f64, self.call_count),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SingleDuplicateGameResult {
    pub(crate) cand_rank_1based: f64,
    pub(crate) cand_rank_probs: [f64; 4],
    pub(crate) cand_final_utility: f32,
    pub(crate) cand_aivat_u_corr: f64,
    pub(crate) cand_aivat_th_corr: f64,
    pub(crate) cand_non_forced_decisions: usize,
    pub(crate) cand_search_triggered_decisions: usize,
    pub(crate) cand_accum: SideStatsAccum,
    pub(crate) anchor_accum: SideStatsAccum,
}

impl SideStatsAccum {
    pub(crate) fn write_binary(&self, w: &mut impl Write) -> Result<()> {
        w.write_u64::<LittleEndian>(self.games as u64)?;
        w.write_u64::<LittleEndian>(self.rounds as u64)?;
        w.write_u64::<LittleEndian>(self.dealer_rounds as u64)?;
        for &rc in &self.rank_counts {
            w.write_f64::<LittleEndian>(rc)?;
        }
        w.write_u64::<LittleEndian>(self.tobi_count as u64)?;
        w.write_f64::<LittleEndian>(self.game_delta_score_sum)?;
        w.write_i64::<LittleEndian>(self.round_delta_score_sum)?;
        w.write_u64::<LittleEndian>(self.win_count as u64)?;
        w.write_u64::<LittleEndian>(self.tsumo_win_count as u64)?;
        w.write_u64::<LittleEndian>(self.dealer_win_count as u64)?;
        w.write_u64::<LittleEndian>(self.non_dealer_win_count as u64)?;
        w.write_u64::<LittleEndian>(self.riichi_win_count as u64)?;
        w.write_u64::<LittleEndian>(self.call_win_count as u64)?;
        w.write_u64::<LittleEndian>(self.dama_win_count as u64)?;
        w.write_i64::<LittleEndian>(self.win_score_sum)?;
        w.write_i64::<LittleEndian>(self.dealer_win_score_sum)?;
        w.write_i64::<LittleEndian>(self.non_dealer_win_score_sum)?;
        w.write_i64::<LittleEndian>(self.riichi_win_score_sum)?;
        w.write_i64::<LittleEndian>(self.call_win_score_sum)?;
        w.write_i64::<LittleEndian>(self.dama_win_score_sum)?;
        w.write_u64::<LittleEndian>(self.win_turn_sum as u64)?;
        w.write_u64::<LittleEndian>(self.deal_in_count as u64)?;
        w.write_i64::<LittleEndian>(self.deal_in_score_sum)?;
        w.write_u64::<LittleEndian>(self.deal_in_turn_sum as u64)?;
        w.write_u64::<LittleEndian>(self.deal_in_after_riichi_count as u64)?;
        w.write_u64::<LittleEndian>(self.deal_in_after_call_count as u64)?;
        w.write_u64::<LittleEndian>(self.call_count as u64)?;
        w.write_u64::<LittleEndian>(self.riichi_count as u64)?;
        w.write_u64::<LittleEndian>(self.riichi_turn_sum as u64)?;
        w.write_u64::<LittleEndian>(self.chasing_riichi_count as u64)?;
        w.write_u64::<LittleEndian>(self.ryukyoku_count as u64)?;
        w.write_u64::<LittleEndian>(self.exhaustive_draw_count as u64)?;
        w.write_u64::<LittleEndian>(self.exhaustive_draw_tenpai_count as u64)?;
        w.write_u64::<LittleEndian>(self.south4_leading_dealer_rounds as u64)?;
        w.write_u64::<LittleEndian>(self.south4_leading_dealer_call_count as u64)?;
        Ok(())
    }

    pub(crate) fn read_binary(r: &mut impl Read) -> Result<Self> {
        Ok(Self {
            games: r.read_u64::<LittleEndian>()? as usize,
            rounds: r.read_u64::<LittleEndian>()? as usize,
            dealer_rounds: r.read_u64::<LittleEndian>()? as usize,
            rank_counts: [
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
            ],
            tobi_count: r.read_u64::<LittleEndian>()? as usize,
            game_delta_score_sum: r.read_f64::<LittleEndian>()?,
            round_delta_score_sum: r.read_i64::<LittleEndian>()?,
            win_count: r.read_u64::<LittleEndian>()? as usize,
            tsumo_win_count: r.read_u64::<LittleEndian>()? as usize,
            dealer_win_count: r.read_u64::<LittleEndian>()? as usize,
            non_dealer_win_count: r.read_u64::<LittleEndian>()? as usize,
            riichi_win_count: r.read_u64::<LittleEndian>()? as usize,
            call_win_count: r.read_u64::<LittleEndian>()? as usize,
            dama_win_count: r.read_u64::<LittleEndian>()? as usize,
            win_score_sum: r.read_i64::<LittleEndian>()?,
            dealer_win_score_sum: r.read_i64::<LittleEndian>()?,
            non_dealer_win_score_sum: r.read_i64::<LittleEndian>()?,
            riichi_win_score_sum: r.read_i64::<LittleEndian>()?,
            call_win_score_sum: r.read_i64::<LittleEndian>()?,
            dama_win_score_sum: r.read_i64::<LittleEndian>()?,
            win_turn_sum: r.read_u64::<LittleEndian>()? as usize,
            deal_in_count: r.read_u64::<LittleEndian>()? as usize,
            deal_in_score_sum: r.read_i64::<LittleEndian>()?,
            deal_in_turn_sum: r.read_u64::<LittleEndian>()? as usize,
            deal_in_after_riichi_count: r.read_u64::<LittleEndian>()? as usize,
            deal_in_after_call_count: r.read_u64::<LittleEndian>()? as usize,
            call_count: r.read_u64::<LittleEndian>()? as usize,
            riichi_count: r.read_u64::<LittleEndian>()? as usize,
            riichi_turn_sum: r.read_u64::<LittleEndian>()? as usize,
            chasing_riichi_count: r.read_u64::<LittleEndian>()? as usize,
            ryukyoku_count: r.read_u64::<LittleEndian>()? as usize,
            exhaustive_draw_count: r.read_u64::<LittleEndian>()? as usize,
            exhaustive_draw_tenpai_count: r.read_u64::<LittleEndian>()? as usize,
            south4_leading_dealer_rounds: r.read_u64::<LittleEndian>()? as usize,
            south4_leading_dealer_call_count: r.read_u64::<LittleEndian>()? as usize,
        })
    }
}

impl SingleDuplicateGameResult {
    pub(crate) fn write_binary(&self, w: &mut impl Write) -> Result<()> {
        w.write_f64::<LittleEndian>(self.cand_rank_1based)?;
        for &rp in &self.cand_rank_probs {
            w.write_f64::<LittleEndian>(rp)?;
        }
        w.write_f32::<LittleEndian>(self.cand_final_utility)?;
        w.write_f64::<LittleEndian>(self.cand_aivat_u_corr)?;
        w.write_f64::<LittleEndian>(self.cand_aivat_th_corr)?;
        w.write_u64::<LittleEndian>(self.cand_non_forced_decisions as u64)?;
        w.write_u64::<LittleEndian>(self.cand_search_triggered_decisions as u64)?;
        self.cand_accum.write_binary(w)?;
        self.anchor_accum.write_binary(w)?;
        Ok(())
    }

    pub(crate) fn read_binary(r: &mut impl Read) -> Result<Self> {
        Ok(Self {
            cand_rank_1based: r.read_f64::<LittleEndian>()?,
            cand_rank_probs: [
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
                r.read_f64::<LittleEndian>()?,
            ],
            cand_final_utility: r.read_f32::<LittleEndian>()?,
            cand_aivat_u_corr: r.read_f64::<LittleEndian>()?,
            cand_aivat_th_corr: r.read_f64::<LittleEndian>()?,
            cand_non_forced_decisions: r.read_u64::<LittleEndian>()? as usize,
            cand_search_triggered_decisions: r.read_u64::<LittleEndian>()? as usize,
            cand_accum: SideStatsAccum::read_binary(r)?,
            anchor_accum: SideStatsAccum::read_binary(r)?,
        })
    }
}

/// Append 4 symmetric pre-first-draw 13-tile [`PublicObs`] snapshots for `cand_seat`
/// directly onto the heap `out` vector, rotating the 4 dealt 13-tile hands `wall.initial_hands()[0..4]`.
///
/// Because `oya` has NOT yet drawn the 14th card, all 4 hands are strictly exchangeable 13-card
/// samples conditional on pre-kyoku table history $\mathcal{F}_{k-}$, guaranteeing exact zero-bias
/// martingale differences $\mathbb{E}[c_k \mid \mathcal{F}_{k-}] \equiv 0$ even under variable dealer renchans.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_aivat_13tile_obs_quad(
    out: &mut Vec<PublicObs>,
    rules: RulesetConfig,
    round_number: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    table_history: [janri_core::SeatGameHistory; 4],
    wall: &Wall,
    cand_seat: u8,
) {
    let p_cnt = rules.active_players();
    let p_u8 = rules.num_players;
    let init_hands = wall.initial_hands();
    let dora_card = wall.initial_dora_indicator();
    let dora_tile = dora_card.tile34();
    let dora_aka_mask = if rules.card_is_aka(dora_card) {
        dora_tile.aka_slot().map_or(0u8, |slot| 1u8 << slot)
    } else {
        0u8
    };
    let oya = round_number % p_u8;
    let cand_idx = (cand_seat as usize) % p_cnt;
    let init_live_rem = if rules.is_sanma() { 55 } else { 70 };

    out.reserve(p_cnt);
    for hand_cards in &init_hands[..p_cnt] {
        let mut hc = janri_shanten::HandCounts::new();
        for &c in hand_cards {
            hc.add(c.tile34(), rules.card_is_aka(c));
        }
        let mut players: [janri_core::PlayerState; 4] = Default::default();
        for (s, pl) in players[..p_cnt].iter_mut().enumerate() {
            if s == cand_idx {
                pl.hand = hc;
                pl.unknown_tiles = 0;
            } else {
                pl.unknown_tiles = 13;
            }
        }
        let mut ks = KyokuState::new_from_stream(
            rules,
            round_number / p_u8,
            round_number % p_u8,
            honba,
            kyotaku,
            oya,
            scores,
            dora_tile,
            players,
        );
        ks.dora_indicator_aka_mask = dora_aka_mask;
        ks.live_remaining = init_live_rem;
        ks.table_history = table_history;
        ks.phase = DecisionPhase::SelfTurn { actor: oya };
        out.push(PublicObs::default());
        out.last_mut()
            .expect("just pushed PublicObs slot")
            .encode_into(&ks, cand_seat);
    }
}

#[inline]
pub(crate) fn score_aivat_tuple_outputs(
    outs: &[janri_nn::InferenceOutput],
    cand_seat: u8,
    is_sanma: bool,
) -> (f64, f64) {
    let p_cnt = if is_sanma { 3usize } else { 4usize };
    debug_assert_eq!(outs.len(), p_cnt);
    let c_idx = (cand_seat as usize) % p_cnt;
    let mut u_vals = [0.0_f64; 4];
    let mut th_vals = [0.0_f64; 4];
    let mut u_sum = 0.0_f64;
    let mut th_sum = 0.0_f64;
    for j in 0..p_cnt {
        u_vals[j] = outs[j].expected_utility as f64;
        let dp = outs[j].v_dp;
        th_vals[j] = if is_sanma {
            90.0 * (dp[0] as f64) + 22.5 * (dp[1] as f64) - 112.5 * (dp[2] as f64)
        } else {
            90.0 * (dp[0] as f64) + 45.0 * (dp[1] as f64) - 135.0 * (dp[3] as f64)
        };
        u_sum += u_vals[j];
        th_sum += th_vals[j];
    }
    let inv = 1.0 / (p_cnt as f64);
    (u_vals[c_idx] - u_sum * inv, th_vals[c_idx] - th_sum * inv)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn push_aivat_13tile_v2_obs_quad(
    out: &mut Vec<V2EntityObs>,
    rules: RulesetConfig,
    round_number: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    table_history: [janri_core::SeatGameHistory; 4],
    wall: &Wall,
    cand_seat: u8,
    cand_cond: V2RewardCond,
) {
    let p_cnt = rules.active_players();
    let p_u8 = rules.num_players;
    let init_hands = wall.initial_hands();
    let dora_card = wall.initial_dora_indicator();
    let dora_tile = dora_card.tile34();
    let dora_aka_mask = if rules.card_is_aka(dora_card) {
        dora_tile.aka_slot().map_or(0u8, |slot| 1u8 << slot)
    } else {
        0u8
    };
    let oya = round_number % p_u8;
    let cand_idx = (cand_seat as usize) % p_cnt;
    let init_live_rem = if rules.is_sanma() { 55 } else { 70 };

    out.reserve(p_cnt);
    for hand_cards in &init_hands[..p_cnt] {
        let mut hc = janri_shanten::HandCounts::new();
        for &c in hand_cards {
            hc.add(c.tile34(), rules.card_is_aka(c));
        }
        let mut players: [janri_core::PlayerState; 4] = Default::default();
        for (s, pl) in players[..p_cnt].iter_mut().enumerate() {
            if s == cand_idx {
                pl.hand = hc;
                pl.unknown_tiles = 0;
            } else {
                pl.unknown_tiles = 13;
            }
        }
        let mut ks = KyokuState::new_from_stream(
            rules,
            round_number / p_u8,
            round_number % p_u8,
            honba,
            kyotaku,
            oya,
            scores,
            dora_tile,
            players,
        );
        ks.dora_indicator_aka_mask = dora_aka_mask;
        ks.live_remaining = init_live_rem;
        ks.table_history = table_history;
        ks.phase = DecisionPhase::SelfTurn { actor: oya };
        out.push(V2EntityObs::encode(
            &ks,
            cand_seat,
            cand_cond,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        ));
    }
}

#[inline]
pub(crate) fn score_aivat_tuple_v2_outputs(
    outs: &[V2InferenceOutput],
    cand_seat: u8,
    is_sanma: bool,
    eval_cond: V2RewardCond,
) -> (f64, f64) {
    let p_cnt = if is_sanma { 3usize } else { 4usize };
    debug_assert_eq!(outs.len(), p_cnt);
    let c_idx = (cand_seat as usize) % p_cnt;
    let mut u_vals = [0.0_f64; 4];
    let mut th_vals = [0.0_f64; 4];
    let mut u_sum = 0.0_f64;
    let mut th_sum = 0.0_f64;
    for j in 0..p_cnt {
        let dp = outs[j].v_dp;
        u_vals[j] = eval_cond.utility_of_v5(&dp, p_cnt as u8) as f64;
        th_vals[j] = if is_sanma {
            90.0 * (dp[0] as f64) + 22.5 * (dp[1] as f64) - 112.5 * (dp[2] as f64)
        } else {
            90.0 * (dp[0] as f64) + 45.0 * (dp[1] as f64) - 135.0 * (dp[3] as f64)
        };
        u_sum += u_vals[j];
        th_sum += th_vals[j];
    }
    let inv = 1.0 / (p_cnt as f64);
    (u_vals[c_idx] - u_sum * inv, th_vals[c_idx] - th_sum * inv)
}

#[inline]
pub(crate) fn reconstruct_seat_rank_probs(v_dp: [f32; 4], is_sanma: bool) -> [f64; 4] {
    if is_sanma {
        let unif = 1.0_f64 / 3.0_f64;
        let mut probs = [
            (v_dp[0] as f64 + unif).clamp(0.0, 1.0),
            (v_dp[1] as f64 + unif).clamp(0.0, 1.0),
            (v_dp[2] as f64 + unif).clamp(0.0, 1.0),
            0.0,
        ];
        let p_sum = probs[0] + probs[1] + probs[2];
        if p_sum > 1e-9 {
            probs[0] /= p_sum;
            probs[1] /= p_sum;
            probs[2] /= p_sum;
        } else {
            probs = [unif, unif, unif, 0.0];
        }
        probs
    } else {
        let mut probs = [
            (v_dp[0] as f64 + 0.25).clamp(0.0, 1.0),
            (v_dp[1] as f64 + 0.25).clamp(0.0, 1.0),
            (v_dp[2] as f64 + 0.25).clamp(0.0, 1.0),
            (v_dp[3] as f64 + 0.25).clamp(0.0, 1.0),
        ];
        let p_sum: f64 = probs.iter().sum();
        if p_sum > 1e-9 {
            for p in &mut probs {
                *p /= p_sum;
            }
        } else {
            probs = [0.25; 4];
        }
        probs
    }
}

#[inline]
fn is_seat_sole_first_at_start(rules: &RulesetConfig, scores: [i32; 4], seat: usize) -> bool {
    let p_cnt = rules.active_players();
    if seat >= p_cnt {
        return false;
    }
    let my_score = scores[seat];
    for (other, &other_score) in scores[..p_cnt].iter().enumerate() {
        if other == seat {
            continue;
        }
        match rules.tie_break {
            TieBreakPolicy::InitialSeatOrder => {
                if other_score > my_score || (other_score == my_score && other < seat) {
                    return false;
                }
            }
            TieBreakPolicy::SplitRankWeights => {
                if other_score >= my_score {
                    return false;
                }
            }
        }
    }
    true
}

#[inline]
pub(crate) fn compute_final_exact_scores(
    rules: &RulesetConfig,
    raw_scores: [i32; 4],
    leftover_kyotaku: u8,
) -> [f64; 4] {
    let mut exact = [
        raw_scores[0] as f64,
        raw_scores[1] as f64,
        raw_scores[2] as f64,
        raw_scores[3] as f64,
    ];
    if leftover_kyotaku > 0 {
        let kyotaku_pts = (leftover_kyotaku as f64) * 1000.0;
        let p_cnt = rules.active_players();
        let mut order = [0usize, 1, 2, 3];
        order[..p_cnt].sort_by(|&a, &b| raw_scores[b].cmp(&raw_scores[a]).then_with(|| a.cmp(&b)));
        match rules.tie_break {
            TieBreakPolicy::InitialSeatOrder => {
                exact[order[0]] += kyotaku_pts;
            }
            TieBreakPolicy::SplitRankWeights => {
                let top_score = raw_scores[order[0]];
                let tied_cnt = raw_scores[..p_cnt]
                    .iter()
                    .filter(|&&s| s == top_score)
                    .count();
                let share = kyotaku_pts / (tied_cnt.max(1) as f64);
                for (s, &sc) in raw_scores[..p_cnt].iter().enumerate() {
                    if sc == top_score {
                        exact[s] += share;
                    }
                }
            }
        }
    }
    exact
}

pub(crate) fn record_kyoku_tactical_stats(
    kyoku: &KyokuState,
    round_number: u8,
    kyoku_start_scores: [i32; 4],
    outcome: &KyokuOutcome,
    cand_seat: u8,
    cand_accum: &mut SideStatsAccum,
    anchor_accum: &mut SideStatsAccum,
) {
    let p_cnt = kyoku.rules.active_players();
    let oya = kyoku.oya as usize;
    let is_all_last = (round_number + 1) >= kyoku.rules.base_rounds;
    let oya_started_first = is_seat_sole_first_at_start(&kyoku.rules, kyoku_start_scores, oya);

    // Pre-extract accepted riichi `(1-based_player_turn, global_turn_idx)` per seat for chasing-riichi detection.
    let mut riichi_meta: [Option<(usize, u8)>; 4] = [None; 4];
    for (s, slot) in riichi_meta[..p_cnt].iter_mut().enumerate() {
        let pl = &kyoku.players[s];
        if pl.is_riichi {
            let meta = pl
                .discards
                .iter()
                .enumerate()
                .find(|(_, d)| d.is_riichi_declare)
                .map(|(idx, d)| (idx + 1, d.turn_idx))
                .unwrap_or_else(|| {
                    (
                        pl.discards.len().max(1),
                        pl.discards.last().map_or(0, |d| d.turn_idx),
                    )
                });
            *slot = Some(meta);
        }
    }

    for s in 0..p_cnt {
        let acc = if s == cand_seat as usize {
            &mut *cand_accum
        } else {
            &mut *anchor_accum
        };
        let pl = &kyoku.players[s];
        let has_open_call = pl.melds.iter().any(|m| m.kind.is_open());

        acc.rounds += 1;
        if s == oya {
            acc.dealer_rounds += 1;
            if is_all_last && oya_started_first {
                acc.south4_leading_dealer_rounds += 1;
                if has_open_call {
                    acc.south4_leading_dealer_call_count += 1;
                }
            }
        }
        acc.round_delta_score_sum += i64::from(kyoku.scores[s] - kyoku_start_scores[s]);

        if has_open_call {
            acc.call_count += 1;
        }
        if let Some((r_turn, my_global_t)) = riichi_meta[s] {
            acc.riichi_count += 1;
            acc.riichi_turn_sum += r_turn;
            let is_chasing = (0..p_cnt).any(|other| {
                other != s && riichi_meta[other].is_some_and(|(_, other_t)| other_t < my_global_t)
            });
            if is_chasing {
                acc.chasing_riichi_count += 1;
            }
        }

        match outcome {
            KyokuOutcome::Hora { wins, .. } => {
                if let Some(&(w, target, ref agari, _)) =
                    wins.iter().find(|&&(w, _, _, _)| w as usize == s)
                {
                    let is_tsumo = w == target;
                    let win_pts = i64::from(agari.hand_points);
                    let win_turn = if is_tsumo {
                        pl.discards.len() + 1
                    } else {
                        kyoku.players[target as usize].discards.len().max(1)
                    };

                    acc.win_count += 1;
                    acc.win_score_sum += win_pts;
                    acc.win_turn_sum += win_turn;
                    if is_tsumo {
                        acc.tsumo_win_count += 1;
                    }
                    if s == oya {
                        acc.dealer_win_count += 1;
                        acc.dealer_win_score_sum += win_pts;
                    } else {
                        acc.non_dealer_win_count += 1;
                        acc.non_dealer_win_score_sum += win_pts;
                    }
                    if pl.is_riichi {
                        acc.riichi_win_count += 1;
                        acc.riichi_win_score_sum += win_pts;
                    } else if has_open_call {
                        acc.call_win_count += 1;
                        acc.call_win_score_sum += win_pts;
                    } else {
                        acc.dama_win_count += 1;
                        acc.dama_win_score_sum += win_pts;
                    }
                }

                let mut dealt_in_pts = 0i64;
                let mut dealt_in = false;
                for &(w, target, ref agari, _) in wins {
                    if w != target && target as usize == s {
                        dealt_in = true;
                        dealt_in_pts += i64::from(agari.hand_points);
                    }
                }
                if dealt_in {
                    acc.deal_in_count += 1;
                    acc.deal_in_score_sum += dealt_in_pts;
                    acc.deal_in_turn_sum += pl.discards.len().max(1);
                    if pl.is_riichi {
                        acc.deal_in_after_riichi_count += 1;
                    }
                    if has_open_call {
                        acc.deal_in_after_call_count += 1;
                    }
                }
            }
            KyokuOutcome::Ryukyoku { reason, tenpai, .. } => {
                acc.ryukyoku_count += 1;
                if !reason.is_abortive() {
                    acc.exhaustive_draw_count += 1;
                    if tenpai[s] {
                        acc.exhaustive_draw_tenpai_count += 1;
                    }
                }
            }
        }
    }
}

/// Play a single duplicate Hanchan with `(round_number, honba)`-synchronized walls.
pub(crate) fn play_duplicate_game(
    wall_seed: u64,
    cand_seat: u8,
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> SingleDuplicateGameResult {
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let is_sanma = cfg.ruleset.is_sanma();
    let mut game = GameState::new(cfg.ruleset, wall_seed);

    let cand_rank_weights = cfg.ruleset.rank_weights;
    let base_rank_weights = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };

    let mut safety_steps = 0usize;
    let mut cand_non_forced_decisions = 0usize;
    let mut cand_search_triggered_decisions = 0usize;
    let mut cand_accum = SideStatsAccum::default();
    let mut anchor_accum = SideStatsAccum::default();
    let mut aivat_obs: Vec<PublicObs> = Vec::with_capacity(48);
    {
        let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
        push_aivat_13tile_obs_quad(
            &mut aivat_obs,
            game.rules,
            0,
            0,
            0,
            game.scores,
            game.table_history,
            &wall0,
            cand_seat,
        );
    }

    while !game.is_game_over {
        let kyoku_start_scores = game.kyoku.scores;
        let cur_round_number = game.round_number;

        while game.kyoku.phase != DecisionPhase::Finished {
            safety_steps += 1;
            assert!(
                safety_steps <= 50_000,
                "Duplicate game (wall_seed={wall_seed}, cand_seat={cand_seat}) exceeded 50,000 steps"
            );

            for seat in 0..4u8 {
                let legal_mask = game.kyoku.legal_actions(seat);
                if legal_mask.is_empty() {
                    continue;
                }

                let chosen = if legal_mask.is_forced() {
                    legal_mask
                        .first_action()
                        .expect("forced legal_mask has 1 bit set")
                } else {
                    let pub_obs = PublicObs::encode(&game.kyoku, seat);
                    if seat == cand_seat {
                        cand_non_forced_decisions += 1;
                        let base_out = candidate.infer(
                            &pub_obs,
                            None,
                            legal_mask,
                            cand_rank_weights,
                            cfg.gating,
                        );
                        if let Some(ref search_cfg) = cfg.challenger_search
                            && search_cfg.sampler.num_worlds > 0
                        {
                            let res = PosteriorSearchEngine::search_with_base_output(
                                candidate.engine(),
                                base_out,
                                &game.kyoku,
                                seat,
                                cand_rank_weights,
                                cfg.gating,
                                search_cfg,
                            );
                            if res.num_worlds_evaluated > 0 {
                                cand_search_triggered_decisions += 1;
                            }
                            res.chosen_action
                        } else {
                            base_out.greedy_action(legal_mask)
                        }
                    } else {
                        let out = baseline.infer(
                            &pub_obs,
                            None,
                            legal_mask,
                            base_rank_weights,
                            cfg.anchor_gating,
                        );
                        out.greedy_action(legal_mask)
                    }
                };

                let ok = game.kyoku.apply_action(seat, chosen);
                debug_assert!(ok, "greedy legal action must always succeed");
                break;
            }
        }

        let outcome = game
            .kyoku
            .outcome
            .clone()
            .expect("finished kyoku has outcome");
        record_kyoku_tactical_stats(
            &game.kyoku,
            cur_round_number,
            kyoku_start_scores,
            &outcome,
            cand_seat,
            &mut cand_accum,
            &mut anchor_accum,
        );

        game.scores = game.kyoku.scores;
        game.kyotaku = game.kyoku.kyotaku;
        game.kyoku
            .record_completed_into_history(&mut game.table_history);
        if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
            &game.rules,
            game.round_number,
            game.honba,
            game.kyotaku,
            game.scores,
            &outcome,
        ) {
            game.round_number = nr;
            game.honba = nh;
            game.kyotaku = nk;
            game.kyoku_counter += 1;
            let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
            let synced_wall = Wall::from_seed_for_players(wall_seed, kyoku_salt, p_u8);
            push_aivat_13tile_obs_quad(
                &mut aivat_obs,
                game.rules,
                nr,
                nh,
                nk,
                sc,
                game.table_history,
                &synced_wall,
                cand_seat,
            );
            let mut next_k = KyokuState::new_with_wall(
                game.rules,
                nr / p_u8,
                nr % p_u8,
                nh,
                nk,
                sc,
                synced_wall,
            );
            next_k.table_history = game.table_history;
            game.kyoku = next_k;
        } else {
            game.is_game_over = true;
            let (ranks, utils) = game.rules.settle_final_game(game.scores, game.kyotaku);
            game.final_ranks = Some(ranks);
            game.final_utilities = Some(utils);
        }
    }

    let all_v_dp = compute_terminal_v_dp(&game.rules, game.scores, game.kyotaku);
    let exact_final_scores = compute_final_exact_scores(&game.rules, game.scores, game.kyotaku);
    let start_score_f = game.rules.start_score as f64;

    let mut cand_probs_out = [0.25_f64; 4];
    for s in 0..p_cnt {
        let probs = reconstruct_seat_rank_probs(all_v_dp[s], is_sanma);
        let acc = if s == cand_seat as usize {
            cand_probs_out = probs;
            &mut cand_accum
        } else {
            &mut anchor_accum
        };
        acc.games += 1;
        for (dst, &p) in acc.rank_counts.iter_mut().zip(probs.iter()) {
            *dst += p;
        }
        if game.scores[s] < 0 {
            acc.tobi_count += 1;
        }
        acc.game_delta_score_sum += exact_final_scores[s] - start_score_f;
    }

    let c_idx = cand_seat as usize;
    let util = game
        .final_utilities
        .expect("finished game has final_utilities")[c_idx];
    let rank_1based = 1.0 * cand_probs_out[0]
        + 2.0 * cand_probs_out[1]
        + 3.0 * cand_probs_out[2]
        + 4.0 * cand_probs_out[3];

    let mut cand_aivat_u_corr = 0.0_f64;
    let mut cand_aivat_th_corr = 0.0_f64;
    if !aivat_obs.is_empty() {
        let empty_masks = vec![LegalActionMask::EMPTY; aivat_obs.len()];
        let rws = vec![cand_rank_weights; aivat_obs.len()];
        let outs = baseline.engine().forward_batch(
            &aivat_obs,
            None,
            &empty_masks,
            &rws,
            cfg.anchor_gating,
        );
        for chunk in outs.chunks_exact(p_cnt) {
            let (du, dth) = score_aivat_tuple_outputs(chunk, cand_seat, is_sanma);
            cand_aivat_u_corr += du;
            cand_aivat_th_corr += dth;
        }
    }

    SingleDuplicateGameResult {
        cand_rank_1based: rank_1based,
        cand_rank_probs: cand_probs_out,
        cand_final_utility: util,
        cand_aivat_u_corr,
        cand_aivat_th_corr,
        cand_non_forced_decisions,
        cand_search_triggered_decisions,
        cand_accum,
        anchor_accum,
    }
}

pub(crate) const MAX_CONCURRENT_DUPLICATE_GAMES: usize = 1024;
pub(crate) const MAX_DUP_FORWARD_SUBBATCH: usize = 512;
pub(crate) const AIVAT_FLUSH_THRESHOLD_TABLES: usize = 128;

pub(crate) struct ActiveDuplicateTable {
    pub(crate) orig_flat_idx: usize,
    pub(crate) wall_seed: u64,
    pub(crate) cand_seat: u8,
    pub(crate) game: GameState,
    pub(crate) kyoku_start_scores: [i32; 4],
    pub(crate) cur_round_number: u8,
    pub(crate) safety_steps: usize,
    pub(crate) cand_non_forced_decisions: usize,
    pub(crate) aivat_obs: Vec<PublicObs>,
    pub(crate) cand_aivat_u_corr: f64,
    pub(crate) cand_aivat_th_corr: f64,
    pub(crate) cand_accum: SideStatsAccum,
    pub(crate) anchor_accum: SideStatsAccum,
}

pub(crate) struct PendingDupDecision {
    pub(crate) slot: usize,
    pub(crate) seat: u8,
    pub(crate) is_cand: bool,
    pub(crate) legal_mask: LegalActionMask,
    pub(crate) pub_obs: PublicObs,
}

fn settle_finished_duplicate_kyokus(tbl: &mut ActiveDuplicateTable) {
    while !tbl.game.is_game_over && tbl.game.kyoku.phase == DecisionPhase::Finished {
        let outcome = tbl
            .game
            .kyoku
            .outcome
            .clone()
            .expect("finished kyoku has outcome");
        record_kyoku_tactical_stats(
            &tbl.game.kyoku,
            tbl.cur_round_number,
            tbl.kyoku_start_scores,
            &outcome,
            tbl.cand_seat,
            &mut tbl.cand_accum,
            &mut tbl.anchor_accum,
        );

        tbl.game.scores = tbl.game.kyoku.scores;
        tbl.game.kyotaku = tbl.game.kyoku.kyotaku;
        tbl.game
            .kyoku
            .record_completed_into_history(&mut tbl.game.table_history);
        if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
            &tbl.game.rules,
            tbl.game.round_number,
            tbl.game.honba,
            tbl.game.kyotaku,
            tbl.game.scores,
            &outcome,
        ) {
            let p_u8 = tbl.game.rules.num_players;
            tbl.game.round_number = nr;
            tbl.game.honba = nh;
            tbl.game.kyotaku = nk;
            tbl.game.kyoku_counter += 1;
            let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
            let synced_wall = Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
            push_aivat_13tile_obs_quad(
                &mut tbl.aivat_obs,
                tbl.game.rules,
                nr,
                nh,
                nk,
                sc,
                tbl.game.table_history,
                &synced_wall,
                tbl.cand_seat,
            );
            let mut next_k = KyokuState::new_with_wall(
                tbl.game.rules,
                nr / p_u8,
                nr % p_u8,
                nh,
                nk,
                sc,
                synced_wall,
            );
            next_k.table_history = tbl.game.table_history;
            tbl.game.kyoku = next_k;
            tbl.kyoku_start_scores = tbl.game.kyoku.scores;
            tbl.cur_round_number = tbl.game.round_number;
        } else {
            tbl.game.is_game_over = true;
            let (ranks, utils) = tbl
                .game
                .rules
                .settle_final_game(tbl.game.scores, tbl.game.kyotaku);
            tbl.game.final_ranks = Some(ranks);
            tbl.game.final_utilities = Some(utils);
        }
    }
}

pub(crate) fn advance_duplicate_table_to_neural(
    slot: usize,
    tbl: &mut ActiveDuplicateTable,
) -> Option<PendingDupDecision> {
    loop {
        settle_finished_duplicate_kyokus(tbl);
        if tbl.game.is_game_over {
            return None;
        }
        tbl.safety_steps += 1;
        assert!(
            tbl.safety_steps <= 50_000,
            "Duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 steps",
            tbl.wall_seed,
            tbl.cand_seat
        );

        let mut next_seat_mask: Option<(u8, LegalActionMask)> = None;
        for seat in 0..4u8 {
            let mask = tbl.game.kyoku.legal_actions(seat);
            if !mask.is_empty() {
                next_seat_mask = Some((seat, mask));
                break;
            }
        }
        let (seat, legal_mask) = next_seat_mask.expect("non-terminal phase has legal seat");
        if legal_mask.is_forced() {
            let forced_act = legal_mask
                .first_action()
                .expect("forced legal_mask has 1 bit set");
            let ok = tbl.game.kyoku.apply_action(seat, forced_act);
            debug_assert!(ok, "forced legal action must succeed");
            continue;
        }

        let is_cand = seat == tbl.cand_seat;
        if is_cand {
            tbl.cand_non_forced_decisions += 1;
        }
        let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
        return Some(PendingDupDecision {
            slot,
            seat,
            is_cand,
            legal_mask,
            pub_obs,
        });
    }
}

pub(crate) fn finalize_duplicate_table(mut tbl: ActiveDuplicateTable) -> SingleDuplicateGameResult {
    let is_sanma = tbl.game.rules.is_sanma();
    let p_cnt = tbl.game.rules.active_players();
    let all_v_dp = compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
    let exact_final_scores =
        compute_final_exact_scores(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
    let start_score_f = tbl.game.rules.start_score as f64;

    let mut cand_probs_out = [0.25_f64; 4];
    for (s, &v_dp) in all_v_dp[..p_cnt].iter().enumerate() {
        let probs = reconstruct_seat_rank_probs(v_dp, is_sanma);
        let acc = if s == tbl.cand_seat as usize {
            cand_probs_out = probs;
            &mut tbl.cand_accum
        } else {
            &mut tbl.anchor_accum
        };
        acc.games += 1;
        for (dst, &p) in acc.rank_counts.iter_mut().zip(probs.iter()) {
            *dst += p;
        }
        if tbl.game.scores[s] < 0 {
            acc.tobi_count += 1;
        }
        acc.game_delta_score_sum += exact_final_scores[s] - start_score_f;
    }

    let c_idx = tbl.cand_seat as usize;
    let util = tbl
        .game
        .final_utilities
        .expect("finished game has final_utilities")[c_idx];
    let rank_1based = 1.0 * cand_probs_out[0]
        + 2.0 * cand_probs_out[1]
        + 3.0 * cand_probs_out[2]
        + 4.0 * cand_probs_out[3];

    SingleDuplicateGameResult {
        cand_rank_1based: rank_1based,
        cand_rank_probs: cand_probs_out,
        cand_final_utility: util,
        cand_aivat_u_corr: tbl.cand_aivat_u_corr,
        cand_aivat_th_corr: tbl.cand_aivat_th_corr,
        cand_non_forced_decisions: tbl.cand_non_forced_decisions,
        cand_search_triggered_decisions: 0,
        cand_accum: tbl.cand_accum,
        anchor_accum: tbl.anchor_accum,
    }
}

pub(crate) fn forward_dup_chunked(
    engine: &janri_nn::InferenceEngine,
    pubs: &[PublicObs],
    masks: &[LegalActionMask],
    rw: RankWeights,
    gating: InferenceGatingConfig,
) -> Vec<janri_nn::InferenceOutput> {
    let n = pubs.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= MAX_DUP_FORWARD_SUBBATCH {
        let rws = vec![rw; n];
        return engine.forward_batch(pubs, None, masks, &rws, gating);
    }
    let rws = [rw; MAX_DUP_FORWARD_SUBBATCH];
    let mut all = Vec::with_capacity(n);
    let mut start = 0usize;
    while start < n {
        let end = (start + MAX_DUP_FORWARD_SUBBATCH).min(n);
        let len = end - start;
        let mut sub = engine.forward_batch(
            &pubs[start..end],
            None,
            &masks[start..end],
            &rws[..len],
            gating,
        );
        all.append(&mut sub);
        start = end;
    }
    all
}

pub(crate) fn init_duplicate_table(flat_idx: usize, cfg: &DuplicateConfig) -> ActiveDuplicateTable {
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let set_idx = flat_idx / p_cnt;
    let cand_seat = (flat_idx % p_cnt) as u8;
    let wall_seed = cfg
        .base_seed
        .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
    let game = GameState::new(cfg.ruleset, wall_seed);
    let kyoku_start_scores = game.kyoku.scores;
    let cur_round_number = game.round_number;
    let mut aivat_obs = Vec::with_capacity(48);
    let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
    push_aivat_13tile_obs_quad(
        &mut aivat_obs,
        game.rules,
        0,
        0,
        0,
        game.scores,
        game.table_history,
        &wall0,
        cand_seat,
    );
    ActiveDuplicateTable {
        orig_flat_idx: flat_idx,
        wall_seed,
        cand_seat,
        game,
        kyoku_start_scores,
        cur_round_number,
        safety_steps: 0,
        cand_non_forced_decisions: 0,
        aivat_obs,
        cand_aivat_u_corr: 0.0,
        cand_aivat_th_corr: 0.0,
        cand_accum: SideStatsAccum::default(),
        anchor_accum: SideStatsAccum::default(),
    }
}

fn flush_completed_duplicate_tables_aivat(
    awaiting: &mut Vec<ActiveDuplicateTable>,
    finished_results: &mut [Option<SingleDuplicateGameResult>],
    base_eng: &janri_nn::InferenceEngine,
    cand_rw: RankWeights,
    anchor_gating: InferenceGatingConfig,
) {
    if awaiting.is_empty() {
        return;
    }
    awaiting.sort_unstable_by_key(|t| t.orig_flat_idx);
    let is_sanma = awaiting[0].game.rules.is_sanma();
    let p_cnt = awaiting[0].game.rules.active_players();
    let total_obs: usize = awaiting.iter().map(|t| t.aivat_obs.len()).sum();
    if total_obs > 0 {
        debug_assert_eq!(total_obs % p_cnt, 0);
        let total_tuples = total_obs / p_cnt;
        let mut tuple_slots = Vec::with_capacity(total_tuples);
        let mut flat_obs = Vec::with_capacity(total_obs);
        for (idx, tbl) in awaiting.iter().enumerate() {
            let tbl_tuples = tbl.aivat_obs.len() / p_cnt;
            for _ in 0..tbl_tuples {
                tuple_slots.push((idx, tbl.cand_seat));
            }
            flat_obs.extend_from_slice(&tbl.aivat_obs);
        }
        // `480 = 160 * 3 = 120 * 4`, divisible by both 3P and 4P tuple sizes!
        const AIVAT_CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; AIVAT_CHUNK];
        let rws = [cand_rw; AIVAT_CHUNK];
        let mut start = 0usize;
        let mut q_cursor = 0usize;
        while start < flat_obs.len() {
            let end = (start + AIVAT_CHUNK).min(flat_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_slots[q_cursor];
                q_cursor += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                awaiting[idx].cand_aivat_u_corr += du;
                awaiting[idx].cand_aivat_th_corr += dth;
            }
            start = end;
        }
    }

    let finalized: Vec<(usize, SingleDuplicateGameResult)> = std::mem::take(awaiting)
        .into_par_iter()
        .map(|tbl| {
            let orig_idx = tbl.orig_flat_idx;
            (orig_idx, finalize_duplicate_table(tbl))
        })
        .collect();
    for (orig_idx, res) in finalized {
        finished_results[orig_idx] = Some(res);
    }
}

fn evaluate_duplicate_rolling_vectorized(
    total_games: usize,
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> Vec<SingleDuplicateGameResult> {
    let cand_eng = candidate.engine();
    let base_eng = baseline.engine();
    let same_engine = std::sync::Arc::ptr_eq(cand_eng, base_eng)
        && !cfg.anchor_zero_cond
        && cfg.gating == cfg.anchor_gating;
    let cand_rw = cfg.ruleset.rank_weights;
    let base_rw = if cfg.anchor_zero_cond {
        if cfg.ruleset.is_sanma() {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };

    let num_slots = total_games.min(MAX_CONCURRENT_DUPLICATE_GAMES);
    let mut slots: Vec<Option<ActiveDuplicateTable>> = (0..num_slots)
        .into_par_iter()
        .map(|flat_idx| Some(init_duplicate_table(flat_idx, cfg)))
        .collect();
    let mut next_flat_idx = num_slots;
    let mut awaiting_aivat: Vec<ActiveDuplicateTable> =
        Vec::with_capacity(AIVAT_FLUSH_THRESHOLD_TABLES + 32);
    let mut finished_results: Vec<Option<SingleDuplicateGameResult>> =
        (0..total_games).map(|_| None).collect();

    loop {
        let mut slot_decisions: Vec<Option<PendingDupDecision>> =
            (0..num_slots).map(|_| None).collect();

        let first_pass: Vec<(usize, Option<PendingDupDecision>)> = slots
            .par_iter_mut()
            .enumerate()
            .filter_map(|(slot_idx, slot_opt)| {
                slot_opt
                    .as_mut()
                    .map(|tbl| (slot_idx, advance_duplicate_table_to_neural(slot_idx, tbl)))
            })
            .collect();

        let mut to_replenish = Vec::new();
        for (slot_idx, dec_opt) in first_pass {
            if let Some(dec) = dec_opt {
                slot_decisions[slot_idx] = Some(dec);
            } else {
                let done_tbl = slots[slot_idx].take().expect("finished slot was occupied");
                awaiting_aivat.push(done_tbl);
                if next_flat_idx < total_games {
                    to_replenish.push((slot_idx, next_flat_idx));
                    next_flat_idx += 1;
                }
            }
        }

        while !to_replenish.is_empty() {
            let batch_to_init = std::mem::take(&mut to_replenish);
            let newly_ready: Vec<(usize, ActiveDuplicateTable, Option<PendingDupDecision>)> =
                batch_to_init
                    .into_par_iter()
                    .map(|(slot_idx, flat_idx)| {
                        let mut tbl = init_duplicate_table(flat_idx, cfg);
                        let dec = advance_duplicate_table_to_neural(slot_idx, &mut tbl);
                        (slot_idx, tbl, dec)
                    })
                    .collect();
            for (slot_idx, tbl, dec_opt) in newly_ready {
                if let Some(dec) = dec_opt {
                    slots[slot_idx] = Some(tbl);
                    slot_decisions[slot_idx] = Some(dec);
                } else {
                    awaiting_aivat.push(tbl);
                    if next_flat_idx < total_games {
                        to_replenish.push((slot_idx, next_flat_idx));
                        next_flat_idx += 1;
                    }
                }
            }
        }

        if awaiting_aivat.len() >= AIVAT_FLUSH_THRESHOLD_TABLES {
            flush_completed_duplicate_tables_aivat(
                &mut awaiting_aivat,
                &mut finished_results,
                base_eng,
                cand_rw,
                cfg.anchor_gating,
            );
        }

        let pending: Vec<PendingDupDecision> = slot_decisions.into_iter().flatten().collect();
        if pending.is_empty() {
            break;
        }

        let p_len = pending.len();
        let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; num_slots];

        if same_engine {
            let mut pubs = Vec::with_capacity(p_len);
            let mut masks = Vec::with_capacity(p_len);
            for req in &pending {
                pubs.push(req.pub_obs.clone());
                masks.push(req.legal_mask);
            }
            let outs = forward_dup_chunked(cand_eng, &pubs, &masks, cand_rw, cfg.gating);
            for (req, out) in pending.into_iter().zip(outs) {
                chosen_by_slot[req.slot] = Some((req.seat, out.greedy_action(req.legal_mask)));
            }
        } else {
            let mut c_reqs = Vec::with_capacity(p_len / 3 + 4);
            let mut c_pubs = Vec::with_capacity(p_len / 3 + 4);
            let mut c_masks = Vec::with_capacity(p_len / 3 + 4);

            let mut b_reqs = Vec::with_capacity(p_len);
            let mut b_pubs = Vec::with_capacity(p_len);
            let mut b_masks = Vec::with_capacity(p_len);

            for req in pending {
                if req.is_cand {
                    c_pubs.push(req.pub_obs);
                    c_masks.push(req.legal_mask);
                    c_reqs.push((req.slot, req.seat, req.legal_mask));
                } else {
                    b_pubs.push(req.pub_obs);
                    b_masks.push(req.legal_mask);
                    b_reqs.push((req.slot, req.seat, req.legal_mask));
                }
            }

            if !c_reqs.is_empty() {
                let c_outs = forward_dup_chunked(cand_eng, &c_pubs, &c_masks, cand_rw, cfg.gating);
                for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                }
            }
            if !b_reqs.is_empty() {
                let b_outs =
                    forward_dup_chunked(base_eng, &b_pubs, &b_masks, base_rw, cfg.anchor_gating);
                for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                }
            }
        }

        slots
            .par_iter_mut()
            .zip(chosen_by_slot.into_par_iter())
            .for_each(|(slot_opt, act_opt)| {
                if let (Some(tbl), Some((seat, chosen))) = (slot_opt.as_mut(), act_opt) {
                    let ok = tbl.game.kyoku.apply_action(seat, chosen);
                    debug_assert!(ok, "greedy legal action must always succeed");
                }
            });
    }

    flush_completed_duplicate_tables_aivat(
        &mut awaiting_aivat,
        &mut finished_results,
        base_eng,
        cand_rw,
        cfg.anchor_gating,
    );

    finished_results
        .into_iter()
        .enumerate()
        .map(|(idx, res_opt)| {
            res_opt.unwrap_or_else(|| panic!("duplicate game {idx} did not reach completion"))
        })
        .collect()
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets (`4 * cfg.num_wall_sets` total Hanchan games) in vectorized multi-table lockstep.
pub fn evaluate_duplicate_4seat(
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> DuplicateReport {
    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let n = cfg.num_wall_sets;
    if n == 0 {
        let neutral_rank = if is_sanma { 2.0 } else { 2.5 };
        let neutral_rates = if is_sanma {
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
        } else {
            [0.25; 4]
        };
        return DuplicateReport {
            num_wall_sets: 0,
            total_games: 0,
            mean_utility: 0.0,
            paired_se_utility: 0.0,
            ci95_utility: (0.0, 0.0),
            aivat_utility: 0.0,
            paired_se_aivat_utility: 0.0,
            ci95_aivat_utility: (0.0, 0.0),
            mean_rank: neutral_rank,
            paired_se_rank: 0.0,
            ci95_rank: (neutral_rank, neutral_rank),
            rank_rates: neutral_rates,
            tenhou_7dan_pt_ev: 0.0,
            paired_se_tenhou_7dan_pt: 0.0,
            ci95_tenhou_7dan_pt: (0.0, 0.0),
            aivat_tenhou_7dan_pt_ev: 0.0,
            paired_se_aivat_tenhou_7dan_pt: 0.0,
            ci95_aivat_tenhou_7dan_pt: (0.0, 0.0),
            majsoul_pt_ev: 0.0,
            paired_se_majsoul_pt: 0.0,
            ci95_majsoul_pt: (0.0, 0.0),
            m_league_pt_ev: 0.0,
            paired_se_m_league_pt: 0.0,
            ci95_m_league_pt: (0.0, 0.0),
            anchor_zero_cond: cfg.anchor_zero_cond,
            challenger_non_forced_decisions: 0,
            challenger_search_triggered_decisions: 0,
            search_trigger_rate: 0.0,
            challenger_stats: SideStatsAccum::default().finalize_for_players(is_sanma),
            anchor_stats: SideStatsAccum::default().finalize_for_players(is_sanma),
        };
    }

    let total_games = p_cnt * n;
    let is_any_v2 = candidate.engine().generation() == ModelGeneration::V2
        || baseline.engine().generation() == ModelGeneration::V2;

    let raw_outcomes: Vec<SingleDuplicateGameResult> = if is_any_v2 {
        let indices: Vec<usize> = (0..total_games).collect();
        let pairs = play_duplicate_v2_or_crossgen_indices(
            &indices,
            candidate.engine(),
            baseline.engine(),
            cfg,
        );
        pairs.into_iter().map(|(_, r)| r).collect()
    } else {
        let use_search = cfg
            .challenger_search
            .as_ref()
            .is_some_and(|s| s.sampler.num_worlds > 0);
        if use_search {
            (0..total_games)
                .into_par_iter()
                .map(|flat_idx| {
                    let set_idx = flat_idx / p_cnt;
                    let cand_seat = (flat_idx % p_cnt) as u8;
                    let wall_seed = cfg
                        .base_seed
                        .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                    play_duplicate_game(wall_seed, cand_seat, candidate, baseline, cfg)
                })
                .collect()
        } else {
            evaluate_duplicate_rolling_vectorized(total_games, candidate, baseline, cfg)
        }
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets (`4 * cfg.num_wall_sets` total Hanchan games) sharded across one or more
/// independent `(cand_client, base_client)` device pairs.
pub fn evaluate_duplicate_4seat_sharded(
    shards: &[(&BatchClient, &BatchClient)],
    cfg: &DuplicateConfig,
) -> DuplicateReport {
    assert!(
        !shards.is_empty(),
        "evaluate_duplicate_4seat_sharded requires >= 1 shard"
    );
    let n = cfg.num_wall_sets;
    if shards.len() == 1 || n == 0 {
        return evaluate_duplicate_4seat(shards[0].0, shards[0].1, cfg);
    }

    let p_cnt = cfg.ruleset.active_players();
    let total_games = p_cnt * n;
    let is_any_v2 = shards.iter().any(|(c, b)| {
        c.engine().generation() == ModelGeneration::V2
            || b.engine().generation() == ModelGeneration::V2
    });
    let use_search = cfg
        .challenger_search
        .as_ref()
        .is_some_and(|s| s.sampler.num_worlds > 0);

    let raw_outcomes: Vec<SingleDuplicateGameResult> = if is_any_v2 {
        let next_flat = std::sync::atomic::AtomicUsize::new(0);
        let progress = SharedV2DupProgress::new(total_games);
        let est_per_shard = total_games.div_ceil(shards.len()).max(1);
        let mut pairs: Vec<(usize, SingleDuplicateGameResult)> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(shards.len());
            for &(cand_cli, base_cli) in shards {
                let next_ref = &next_flat;
                let prog_ref = &progress;
                handles.push(sc.spawn(move || {
                    play_duplicate_v2_or_crossgen_with_claim(
                        est_per_shard,
                        || {
                            let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            (idx < total_games).then_some(idx)
                        },
                        cand_cli.engine(),
                        base_cli.engine(),
                        cfg,
                        Some(prog_ref),
                    )
                }));
            }
            let mut all = Vec::with_capacity(total_games);
            for h in handles {
                all.extend(h.join().expect("V2 duplicate eval shard thread panicked"));
            }
            all
        });
        pairs.sort_unstable_by_key(|(f_idx, _)| *f_idx);
        pairs.into_iter().map(|(_, r)| r).collect()
    } else if use_search {
        (0..total_games)
            .into_par_iter()
            .map(|flat_idx| {
                let (cand_cli, base_cli) = shards[flat_idx % shards.len()];
                let set_idx = flat_idx / p_cnt;
                let cand_seat = (flat_idx % p_cnt) as u8;
                let wall_seed = cfg
                    .base_seed
                    .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                play_duplicate_game(wall_seed, cand_seat, cand_cli, base_cli, cfg)
            })
            .collect()
    } else {
        let num_shards = shards.len();
        let base_ws = n / num_shards;
        let rem_ws = n % num_shards;
        let mut ranges = Vec::with_capacity(num_shards);
        let mut cur = 0usize;
        for s_idx in 0..num_shards {
            let len = base_ws + usize::from(s_idx < rem_ws);
            ranges.push((cur, cur + len));
            cur += len;
        }
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(num_shards);
            for (&(cand_cli, base_cli), (ws_start, ws_end)) in shards.iter().zip(ranges) {
                if ws_start >= ws_end {
                    continue;
                }
                let sub_ws = ws_end - ws_start;
                let sub_cfg = DuplicateConfig {
                    num_wall_sets: sub_ws,
                    base_seed: cfg
                        .base_seed
                        .wrapping_add((ws_start as u64).wrapping_mul(GOLDEN_GAMMA)),
                    ..*cfg
                };
                handles.push(sc.spawn(move || {
                    evaluate_duplicate_rolling_vectorized(
                        p_cnt * sub_ws,
                        cand_cli,
                        base_cli,
                        &sub_cfg,
                    )
                }));
            }
            let mut all = Vec::with_capacity(total_games);
            for h in handles {
                all.extend(h.join().expect("V1 duplicate eval shard thread panicked"));
            }
            all
        })
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

struct SharedV2DupProgressState {
    last_report_t: std::time::Instant,
    last_reported_done: usize,
    done_n: usize,
    live_th7d_sum: f64,
    live_rank_sum: f64,
}

pub(crate) struct SharedV2DupProgress {
    eval_start_t: std::time::Instant,
    total_n: usize,
    state: parking_lot::Mutex<SharedV2DupProgressState>,
}

impl SharedV2DupProgress {
    pub(crate) fn new(total_n: usize) -> Self {
        let now = std::time::Instant::now();
        Self {
            eval_start_t: now,
            total_n,
            state: parking_lot::Mutex::new(SharedV2DupProgressState {
                last_report_t: now,
                last_reported_done: 0,
                done_n: 0,
                live_th7d_sum: 0.0,
                live_rank_sum: 0.0,
            }),
        }
    }

    pub(crate) fn record_and_maybe_report(&self, th7d: f64, rank: f64) {
        let mut st = self.state.lock();
        st.done_n += 1;
        st.live_th7d_sum += th7d;
        st.live_rank_sum += rank;
        if self.total_n >= 200
            && st.done_n > st.last_reported_done
            && st.last_report_t.elapsed().as_secs() >= 30
        {
            let done_n = st.done_n;
            let total_n = self.total_n;
            let elapsed_s = self.eval_start_t.elapsed().as_secs_f64().max(1e-6);
            let gps = done_n as f64 / elapsed_s;
            let rem_min = if gps > 1e-9 {
                (total_n.saturating_sub(done_n) as f64 / gps) / 60.0
            } else {
                0.0
            };
            eprintln!(
                "[janri-v2-eval] {done_n}/{total_n} games ({:.1}%) | {gps:.2} games/s | ETA {rem_min:.1}m | Tenhou 7d (raw) = {:+.2} pt | rank = {:.4}",
                100.0 * done_n as f64 / total_n as f64,
                st.live_th7d_sum / done_n as f64,
                st.live_rank_sum / done_n as f64,
            );
            st.last_reported_done = done_n;
            st.last_report_t = std::time::Instant::now();
        }
    }
}

/// Vectorized stateful `RingHistory` + Cross-Generation (`V2 vs V2`, `V2 vs V1`, `V1 vs V2`)
/// 4-seat symmetric duplicate evaluator over an arbitrary list of `flat_indices` (`flat_idx = 4 * wall_set_idx + cand_seat`),
/// shared seamlessly by single-node `evaluate_duplicate_4seat` and distributed `WorkerCoordinator / run_worker`!
#[allow(clippy::needless_range_loop)]
pub(crate) fn play_duplicate_v2_or_crossgen_indices(
    flat_indices: &[usize],
    cand_eng: &Arc<InferenceEngine>,
    base_eng: &Arc<InferenceEngine>,
    cfg: &DuplicateConfig,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if flat_indices.is_empty() {
        return Vec::new();
    }
    let mut iter = flat_indices.iter().copied();
    play_duplicate_v2_or_crossgen_with_claim(
        flat_indices.len(),
        || iter.next(),
        cand_eng,
        base_eng,
        cfg,
        None,
    )
}

#[allow(clippy::needless_range_loop)]
fn play_duplicate_v2_or_crossgen_with_claim(
    est_games: usize,
    mut claim_next_flat_idx: impl FnMut() -> Option<usize>,
    cand_eng: &Arc<InferenceEngine>,
    base_eng: &Arc<InferenceEngine>,
    cfg: &DuplicateConfig,
    shared_progress: Option<&SharedV2DupProgress>,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if est_games == 0 {
        return Vec::new();
    }

    struct ActiveV2DupTable {
        flat_idx: usize,
        wall_seed: u64,
        cand_seat: u8,
        seat_engines: [Arc<InferenceEngine>; 4],
        is_v2_seat: [bool; 4],
        ring_slots: [Option<u32>; 4],
        game: GameState,
        stepper: V2TableStepper,
        kyoku_start_scores: [i32; 4],
        cur_round_number: u8,
        safety_ticks: usize,
        cand_non_forced_decisions: usize,
        cand_search_triggered_decisions: usize,
        aivat_v1_obs: Vec<PublicObs>,
        aivat_v2_obs: Vec<V2EntityObs>,
        cand_accum: SideStatsAccum,
        anchor_accum: SideStatsAccum,
    }

    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let cand_rw = cfg.ruleset.rank_weights;
    let cand_cond = V2RewardCond::from_rules(&cfg.ruleset);
    let base_rw = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };
    let base_cond = if cfg.anchor_zero_cond {
        if is_sanma {
            V2RewardCond::TENHOU_SANMA_ORIGIN
        } else {
            V2RewardCond::TENHOU_ORIGIN
        }
    } else {
        cand_cond
    };
    let base_is_v2 = base_eng.generation() == ModelGeneration::V2;
    let v2_search_cfg = cfg
        .challenger_search
        .filter(|sc| sc.sampler.num_worlds > 0 && cand_eng.generation() == ModelGeneration::V2);

    let cand_is_v2 = cand_eng.generation() == ModelGeneration::V2;
    let v2_seats_cand = if cand_is_v2 {
        if base_is_v2 && Arc::ptr_eq(cand_eng, base_eng) {
            p_cnt
        } else {
            1
        }
    } else {
        0
    };
    let v2_seats_base = if base_is_v2 && !Arc::ptr_eq(cand_eng, base_eng) {
        p_cnt.saturating_sub(1)
    } else {
        0
    };
    let max_v2_seats_per_eng = v2_seats_cand.max(v2_seats_base).max(1);
    let table_cap = if v2_search_cfg.is_some() {
        DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES
    } else {
        (DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES * 4) / max_v2_seats_per_eng
    };
    let max_slots = est_games.max(1).min(table_cap.max(1));
    // Pre-reserve all user `RingPool` slots upfront so `v2_reserved_user_slots` sits strictly
    // above every concurrent duplicate table slot, allowing triggered Challenger searches to
    // clone directly on-GPU into ephemeral slots with zero PCIe KV traffic.
    if cand_is_v2 {
        let reserve_cand = (max_slots * v2_seats_cand + 8)
            .div_ceil(32)
            .saturating_mul(32)
            .max(32);
        cand_eng.v2_pool_init(reserve_cand);
    }
    if base_is_v2 && !Arc::ptr_eq(cand_eng, base_eng) {
        let reserve_base = (max_slots * v2_seats_base + 8)
            .div_ceil(32)
            .saturating_mul(32)
            .max(32);
        base_eng.v2_pool_init(reserve_base);
    }
    let mut ring_pool = V2MultiEngineRingPool::new();
    let aivat_v2_slot = if base_is_v2 {
        ring_pool.acquire_slot(base_eng)
    } else {
        None
    };

    let mut slots: Vec<Option<ActiveV2DupTable>> = (0..max_slots).map(|_| None).collect();
    let mut exhausted = false;
    let mut active_count = 0usize;
    let mut finished_tables: Vec<ActiveV2DupTable> = Vec::with_capacity(est_games);
    let local_prog = shared_progress
        .is_none()
        .then(|| SharedV2DupProgress::new(est_games));
    let prog = shared_progress.or(local_prog.as_ref()).unwrap();

    let spawn_dup_table =
        |flat_idx: usize, ring_pool: &mut V2MultiEngineRingPool| -> ActiveV2DupTable {
            let set_idx = flat_idx / p_cnt;
            let cand_seat = (flat_idx % p_cnt) as u8;
            let wall_seed = cfg
                .base_seed
                .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
            let game = GameState::new(cfg.ruleset, wall_seed);
            let seat_engines: [Arc<InferenceEngine>; 4] = std::array::from_fn(|s| {
                if s as u8 == cand_seat {
                    Arc::clone(cand_eng)
                } else {
                    Arc::clone(base_eng)
                }
            });
            let is_v2_seat: [bool; 4] = std::array::from_fn(|s| {
                s < p_cnt && seat_engines[s].generation() == ModelGeneration::V2
            });
            let ring_slots: [Option<u32>; 4] = std::array::from_fn(|s| {
                if s < p_cnt {
                    ring_pool.acquire_slot(&seat_engines[s])
                } else {
                    None
                }
            });
            let stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
            let kyoku_start_scores = game.kyoku.scores;
            let cur_round_number = game.round_number;

            let mut aivat_v1_obs = Vec::new();
            let mut aivat_v2_obs = Vec::new();
            let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
            if base_is_v2 {
                push_aivat_13tile_v2_obs_quad(
                    &mut aivat_v2_obs,
                    game.rules,
                    0,
                    0,
                    0,
                    game.scores,
                    game.table_history,
                    &wall0,
                    cand_seat,
                    base_cond,
                );
            } else {
                push_aivat_13tile_obs_quad(
                    &mut aivat_v1_obs,
                    game.rules,
                    0,
                    0,
                    0,
                    game.scores,
                    game.table_history,
                    &wall0,
                    cand_seat,
                );
            }

            ActiveV2DupTable {
                flat_idx,
                wall_seed,
                cand_seat,
                seat_engines,
                is_v2_seat,
                ring_slots,
                game,
                stepper,
                kyoku_start_scores,
                cur_round_number,
                safety_ticks: 0,
                cand_non_forced_decisions: 0,
                cand_search_triggered_decisions: 0,
                aivat_v1_obs,
                aivat_v2_obs,
                cand_accum: SideStatsAccum::default(),
                anchor_accum: SideStatsAccum::default(),
            }
        };

    loop {
        if !exhausted {
            for s_opt in &mut slots {
                if s_opt.is_none() {
                    if let Some(f_idx) = claim_next_flat_idx() {
                        *s_opt = Some(spawn_dup_table(f_idx, &mut ring_pool));
                        active_count += 1;
                    } else {
                        exhausted = true;
                        break;
                    }
                }
            }
        }
        if active_count == 0 {
            break;
        }

        // Settle completed kyokus (with synchronized `(round_number, honba)` walls!) & retire finished games
        for s_opt in &mut slots {
            let mut game_done = false;
            if let Some(tbl) = s_opt.as_mut() {
                while !tbl.game.is_game_over
                    && tbl.game.kyoku.phase == DecisionPhase::Finished
                    && tbl.stepper.pending_v2_frames_mask() == 0
                    && tbl.stepper.pending_v1_actions_mask() == 0
                {
                    let outcome = tbl
                        .game
                        .kyoku
                        .outcome
                        .clone()
                        .expect("finished kyoku has outcome");
                    record_kyoku_tactical_stats(
                        &tbl.game.kyoku,
                        tbl.cur_round_number,
                        tbl.kyoku_start_scores,
                        &outcome,
                        tbl.cand_seat,
                        &mut tbl.cand_accum,
                        &mut tbl.anchor_accum,
                    );

                    tbl.game.scores = tbl.game.kyoku.scores;
                    tbl.game.kyotaku = tbl.game.kyoku.kyotaku;
                    tbl.game
                        .kyoku
                        .record_completed_into_history(&mut tbl.game.table_history);
                    if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
                        &tbl.game.rules,
                        tbl.game.round_number,
                        tbl.game.honba,
                        tbl.game.kyotaku,
                        tbl.game.scores,
                        &outcome,
                    ) {
                        tbl.game.round_number = nr;
                        tbl.game.honba = nh;
                        tbl.game.kyotaku = nk;
                        tbl.game.kyoku_counter += 1;
                        let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
                        let synced_wall =
                            Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
                        if base_is_v2 {
                            push_aivat_13tile_v2_obs_quad(
                                &mut tbl.aivat_v2_obs,
                                tbl.game.rules,
                                nr,
                                nh,
                                nk,
                                sc,
                                tbl.game.table_history,
                                &synced_wall,
                                tbl.cand_seat,
                                base_cond,
                            );
                        } else {
                            push_aivat_13tile_obs_quad(
                                &mut tbl.aivat_v1_obs,
                                tbl.game.rules,
                                nr,
                                nh,
                                nk,
                                sc,
                                tbl.game.table_history,
                                &synced_wall,
                                tbl.cand_seat,
                            );
                        }
                        let mut next_k = KyokuState::new_with_wall(
                            tbl.game.rules,
                            nr / p_u8,
                            nr % p_u8,
                            nh,
                            nk,
                            sc,
                            synced_wall,
                        );
                        next_k.table_history = tbl.game.table_history;
                        tbl.game.kyoku = next_k;
                        tbl.kyoku_start_scores = tbl.game.kyoku.scores;
                        tbl.cur_round_number = tbl.game.round_number;
                        for s in 0..4 {
                            if let Some(rslot) = tbl.ring_slots[s] {
                                tbl.seat_engines[s].v2_pool_reset_slots(&[rslot]);
                            }
                        }
                        tbl.stepper = V2TableStepper::new(&tbl.game.kyoku, tbl.is_v2_seat);
                    } else {
                        tbl.game.is_game_over = true;
                        let (ranks, utils) = tbl
                            .game
                            .rules
                            .settle_final_game(tbl.game.scores, tbl.game.kyotaku);
                        tbl.game.final_ranks = Some(ranks);
                        tbl.game.final_utilities = Some(utils);
                    }
                }

                if tbl.game.is_game_over {
                    game_done = true;
                } else {
                    tbl.safety_ticks += 1;
                    assert!(
                        tbl.safety_ticks <= 50_000,
                        "Cross-gen duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 ticks",
                        tbl.wall_seed,
                        tbl.cand_seat
                    );
                }
            }
            if game_done {
                let done = s_opt.take().unwrap();
                for s in 0..4 {
                    ring_pool.release_slot(&done.seat_engines[s], done.ring_slots[s]);
                }
                let all_v_dp =
                    compute_terminal_v_dp(&done.game.rules, done.game.scores, done.game.kyotaku);
                let probs =
                    reconstruct_seat_rank_probs(all_v_dp[done.cand_seat as usize], is_sanma);
                let rank_i = probs[0] * 1.0 + probs[1] * 2.0 + probs[2] * 3.0 + probs[3] * 4.0;
                let th7d_i = if is_sanma {
                    90.0 * probs[0] - 90.0 * probs[2]
                } else {
                    90.0 * probs[0] + 45.0 * probs[1] - 135.0 * probs[3]
                };
                prog.record_and_maybe_report(th7d_i, rank_i);
                active_count -= 1;
                finished_tables.push(done);
            }
        }
        if active_count == 0 && exhausted {
            break;
        }
        if slots.iter().all(Option::is_none) {
            continue;
        }

        let mut chosen_v2_by_tbl: Vec<[Option<V2Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut chosen_v1_by_tbl: Vec<[Option<Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut cand_nf_inc: Vec<usize> = vec![0; slots.len()];
        let mut cand_st_inc: Vec<usize> = vec![0; slots.len()];

        // Encode all pending V2 frames (`alpha = 0.003`, Challenger & Anchor alike) & V1 actions in parallel
        struct DupV2Req {
            table_idx: usize,
            seat: u8,
            ring_slot: u32,
            awaiting_dmk: bool,
            mask: V2LegalMask,
            cond: V2RewardCond,
            obs: V2EntityObs,
        }
        struct DupV1Req {
            table_idx: usize,
            seat: u8,
            is_cand: bool,
            mask: LegalActionMask,
            rw: RankWeights,
            pub_obs: PublicObs,
        }

        #[allow(clippy::type_complexity)]
        let encoded: Vec<(
            Vec<(usize, Arc<InferenceEngine>, DupV2Req)>,
            Vec<(usize, Arc<InferenceEngine>, DupV1Req)>,
        )> = slots
            .par_iter()
            .enumerate()
            .filter_map(|(t_idx, s_opt)| {
                let tbl = s_opt.as_ref()?;
                let awaiting_dmk = tbl.stepper.is_awaiting_daiminkan_noop();
                let mut v2_reqs = Vec::with_capacity(4);
                let mut v1_reqs = Vec::with_capacity(2);
                for seat in 0..4u8 {
                    let s = seat as usize;
                    let is_cand = seat == tbl.cand_seat;
                    let rw = if is_cand { cand_rw } else { base_rw };
                    let cond = if is_cand { cand_cond } else { base_cond };
                    let eng = Arc::clone(&tbl.seat_engines[s]);
                    let ptr_k = Arc::as_ptr(&eng) as usize;
                    if tbl.stepper.has_pending_v2_frame(seat) {
                        let mask = tbl.stepper.pending_v2_legal_mask(&tbl.game.kyoku, seat);
                        let obs = V2EntityObs::encode(
                            &tbl.game.kyoku,
                            seat,
                            cond,
                            V2_DEFAULT_EVAL_ALPHA,
                            awaiting_dmk,
                        );
                        v2_reqs.push((
                            ptr_k,
                            eng,
                            DupV2Req {
                                table_idx: t_idx,
                                seat,
                                ring_slot: tbl.ring_slots[s].unwrap(),
                                awaiting_dmk,
                                mask,
                                cond,
                                obs,
                            },
                        ));
                    } else if tbl.stepper.has_pending_v1_action(seat) {
                        let mask = tbl.game.kyoku.legal_actions(seat);
                        if !mask.is_empty() {
                            let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
                            v1_reqs.push((
                                ptr_k,
                                eng,
                                DupV1Req {
                                    table_idx: t_idx,
                                    seat,
                                    is_cand,
                                    mask,
                                    rw,
                                    pub_obs,
                                },
                            ));
                        }
                    }
                }
                Some((v2_reqs, v1_reqs))
            })
            .collect();

        let mut v2_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<DupV2Req>)> = HashMap::new();
        let mut v1_groups: HashMap<(usize, bool), (Arc<InferenceEngine>, Vec<DupV1Req>)> =
            HashMap::new();
        for (v2s, v1s) in encoded {
            for (k, eng, r) in v2s {
                v2_groups
                    .entry(k)
                    .or_insert_with(|| (eng, Vec::new()))
                    .1
                    .push(r);
            }
            for (k, eng, r) in v1s {
                if r.mask.is_forced() {
                    // Skip V1 neural forward on single-action forced moves
                    v1_groups
                        .entry((0, false))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                } else {
                    v1_groups
                        .entry((k, r.is_cand))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                }
            }
        }

        let mut cand_search_jobs: Vec<(DupV2Req, V2InferenceOutput)> = Vec::new();
        for (_, (eng, reqs)) in v2_groups {
            let b = reqs.len();
            let mut rslots = Vec::with_capacity(b);
            let mut frames = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut conds = Vec::with_capacity(b);
            for r in &reqs {
                rslots.push(r.ring_slot);
                frames.push(r.obs);
                masks.push(r.mask);
                conds.push(r.cond);
            }
            let outs = eng.v2_pool_forward_batch(&rslots, true, &frames, None, &masks, &conds);
            for (r, out) in reqs.into_iter().zip(outs) {
                if let Some(tbl) = slots[r.table_idx].as_ref() {
                    let is_cand = tbl.cand_seat == r.seat;
                    if !r.mask.is_forced() && is_cand {
                        cand_nf_inc[r.table_idx] += 1;
                    }
                    if is_cand && v2_search_cfg.is_some() {
                        cand_search_jobs.push((r, out));
                        continue;
                    }
                    let seat_gating = if is_cand {
                        cfg.gating
                    } else {
                        cfg.anchor_gating
                    };
                    let act = select_v2_greedy_with_gating(
                        &tbl.game.kyoku,
                        r.seat,
                        r.mask,
                        &out,
                        seat_gating,
                    );
                    chosen_v2_by_tbl[r.table_idx][r.seat as usize] = Some(act);
                } else {
                    chosen_v2_by_tbl[r.table_idx][r.seat as usize] =
                        Some(out.greedy_action(r.mask));
                }
            }
        }

        if let (Some(scfg), false) = (v2_search_cfg.as_ref(), cand_search_jobs.is_empty()) {
            let searched: Vec<(usize, u8, V2Action, bool)> = cand_search_jobs
                .into_par_iter()
                .map(|(r, out)| {
                    let tbl = slots[r.table_idx].as_ref().expect("active duplicate table");
                    let res = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
                        cand_eng,
                        r.ring_slot,
                        out,
                        &tbl.game.kyoku,
                        r.seat,
                        r.mask,
                        r.awaiting_dmk,
                        r.cond,
                        V2_DEFAULT_EVAL_ALPHA,
                        cfg.gating,
                        scfg,
                    );
                    (
                        r.table_idx,
                        r.seat,
                        res.chosen_action,
                        res.num_worlds_evaluated > 0,
                    )
                })
                .collect();
            for (t_idx, c_seat, act, is_trig) in searched {
                chosen_v2_by_tbl[t_idx][c_seat as usize] = Some(act);
                if is_trig {
                    cand_st_inc[t_idx] += 1;
                }
            }
        }

        for ((ptr_k, is_cand), (eng, reqs)) in v1_groups {
            if ptr_k == 0 {
                for r in reqs {
                    chosen_v1_by_tbl[r.table_idx][r.seat as usize] = r.mask.first_action();
                }
                continue;
            }
            let b = reqs.len();
            let mut pubs = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut rws = Vec::with_capacity(b);
            for r in &reqs {
                pubs.push(r.pub_obs.clone());
                masks.push(r.mask);
                rws.push(r.rw);
            }
            let gating = if is_cand {
                cfg.gating
            } else {
                cfg.anchor_gating
            };
            let outs = eng.forward_batch(&pubs, None, &masks, &rws, gating);
            for (r, out) in reqs.into_iter().zip(outs) {
                if r.is_cand {
                    cand_nf_inc[r.table_idx] += 1;
                }
                chosen_v1_by_tbl[r.table_idx][r.seat as usize] = Some(out.greedy_action(r.mask));
            }
        }

        slots
            .par_iter_mut()
            .zip(
                chosen_v2_by_tbl
                    .into_par_iter()
                    .zip(chosen_v1_by_tbl.into_par_iter())
                    .zip(cand_nf_inc.into_par_iter().zip(cand_st_inc.into_par_iter())),
            )
            .for_each(|(s_opt, ((cv2, cv1), (nf, st)))| {
                if let Some(tbl) = s_opt.as_mut() {
                    tbl.cand_non_forced_decisions += nf;
                    tbl.cand_search_triggered_decisions += st;
                    apply_stepper_tick_actions(&mut tbl.stepper, &mut tbl.game.kyoku, &cv2, &cv1)
                        .expect("duplicate legal stepper tick must succeed");
                }
            });
    }

    finished_tables.sort_by_key(|t| t.flat_idx);

    // Batch-evaluate 13-tile N-hand rotation AIVAT across all finished duplicate games!
    let mut aivat_corrs: Vec<(f64, f64)> = vec![(0.0, 0.0); finished_tables.len()];
    if base_is_v2 {
        let a_slot = aivat_v2_slot.unwrap_or(0);
        base_eng.v2_pool_init((a_slot as usize) + 1);
        base_eng.v2_pool_reset_slots(&[a_slot]);
        let mut flat_v2_obs = Vec::new();
        let mut tuple_meta = Vec::new();
        for (idx, tbl) in finished_tables.iter().enumerate() {
            let n_q = tbl.aivat_v2_obs.len() / p_cnt;
            for _ in 0..n_q {
                tuple_meta.push((idx, tbl.cand_seat));
            }
            flat_v2_obs.extend_from_slice(&tbl.aivat_v2_obs);
        }
        // `384 = 128 * 3 = 96 * 4`, divisible by both 3P and 4P tuple sizes!
        const CHUNK: usize = 384;
        let mut start = 0usize;
        let mut q_cur = 0usize;
        while start < flat_v2_obs.len() {
            let end = (start + CHUNK).min(flat_v2_obs.len());
            let len = end - start;
            let slot_vec = vec![a_slot; len];
            let mask_vec = vec![V2LegalMask::NOOP_ONLY; len];
            let cond_vec = vec![base_cond; len];
            let outs = base_eng.v2_pool_forward_batch(
                &slot_vec,
                false, // commit = false keeps `a_slot` at `total_steps = 0` for every item!
                &flat_v2_obs[start..end],
                None,
                &mask_vec,
                &cond_vec,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_meta[q_cur];
                q_cur += 1;
                let (du, dth) = score_aivat_tuple_v2_outputs(chunk, c_seat, is_sanma, cand_cond);
                aivat_corrs[idx].0 += du;
                aivat_corrs[idx].1 += dth;
            }
            start = end;
        }
    } else {
        let mut flat_v1_obs = Vec::new();
        let mut tuple_meta = Vec::new();
        for (idx, tbl) in finished_tables.iter().enumerate() {
            let n_q = tbl.aivat_v1_obs.len() / p_cnt;
            for _ in 0..n_q {
                tuple_meta.push((idx, tbl.cand_seat));
            }
            flat_v1_obs.extend_from_slice(&tbl.aivat_v1_obs);
        }
        const CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; CHUNK];
        let rws = [cand_rw; CHUNK];
        let mut start = 0usize;
        let mut q_cur = 0usize;
        while start < flat_v1_obs.len() {
            let end = (start + CHUNK).min(flat_v1_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_v1_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                cfg.anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_meta[q_cur];
                q_cur += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                aivat_corrs[idx].0 += du;
                aivat_corrs[idx].1 += dth;
            }
            start = end;
        }
    }
    ring_pool.release_slot(base_eng, aivat_v2_slot);
    ring_pool.clear_all();
    cand_eng.v2_pool_clear();
    base_eng.v2_pool_clear();

    finished_tables
        .into_iter()
        .zip(aivat_corrs)
        .map(|(mut tbl, (au_corr, ath_corr))| {
            let all_v_dp =
                compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let exact_final_scores =
                compute_final_exact_scores(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let start_score_f = tbl.game.rules.start_score as f64;
            let mut cand_probs_out = [0.25_f64; 4];

            for (s, &v_dp) in all_v_dp[..p_cnt].iter().enumerate() {
                let probs = reconstruct_seat_rank_probs(v_dp, is_sanma);
                let acc = if s == tbl.cand_seat as usize {
                    cand_probs_out = probs;
                    &mut tbl.cand_accum
                } else {
                    &mut tbl.anchor_accum
                };
                acc.games += 1;
                for (dst, &p) in acc.rank_counts.iter_mut().zip(probs.iter()) {
                    *dst += p;
                }
                if tbl.game.scores[s] < 0 {
                    acc.tobi_count += 1;
                }
                acc.game_delta_score_sum += exact_final_scores[s] - start_score_f;
            }

            let c_idx = tbl.cand_seat as usize;
            let util = tbl.game.final_utilities.unwrap()[c_idx];
            let rank_1based = 1.0 * cand_probs_out[0]
                + 2.0 * cand_probs_out[1]
                + 3.0 * cand_probs_out[2]
                + 4.0 * cand_probs_out[3];

            (
                tbl.flat_idx,
                SingleDuplicateGameResult {
                    cand_rank_1based: rank_1based,
                    cand_rank_probs: cand_probs_out,
                    cand_final_utility: util,
                    cand_aivat_u_corr: au_corr,
                    cand_aivat_th_corr: ath_corr,
                    cand_non_forced_decisions: tbl.cand_non_forced_decisions,
                    cand_search_triggered_decisions: tbl.cand_search_triggered_decisions,
                    cand_accum: tbl.cand_accum,
                    anchor_accum: tbl.anchor_accum,
                },
            )
        })
        .collect()
}

pub(crate) fn aggregate_duplicate_outcomes(
    n: usize,
    raw_outcomes: &[SingleDuplicateGameResult],
    cfg: &DuplicateConfig,
) -> DuplicateReport {
    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let inv_p = 1.0_f64 / (p_cnt as f64);
    let total_games = p_cnt * n;

    let mut cluster_utils = Vec::with_capacity(n);
    let mut cluster_aivat_utils = Vec::with_capacity(n);
    let mut cluster_ranks = Vec::with_capacity(n);
    let mut cluster_th_pts = Vec::with_capacity(n);
    let mut cluster_aivat_th_pts = Vec::with_capacity(n);
    let mut cluster_ms_pts = Vec::with_capacity(n);
    let mut cluster_ml_pts = Vec::with_capacity(n);
    let mut rank_counts = [0.0_f64; 4];

    let mut total_cand_non_forced = 0usize;
    let mut total_cand_search_trig = 0usize;
    let mut total_cand_accum = SideStatsAccum::default();
    let mut total_anchor_accum = SideStatsAccum::default();

    for cluster in raw_outcomes.chunks_exact(p_cnt) {
        let mut sum_u = 0.0_f64;
        let mut sum_au = 0.0_f64;
        let mut sum_r = 0.0_f64;
        let mut sum_th = 0.0_f64;
        let mut sum_ath = 0.0_f64;
        let mut sum_ms = 0.0_f64;
        let mut sum_ml = 0.0_f64;
        for g in cluster {
            for (dst, &p) in rank_counts.iter_mut().zip(g.cand_rank_probs.iter()) {
                *dst += p;
            }
            let gu = g.cand_final_utility as f64;
            let (gth, gms, gml) = if is_sanma {
                (
                    90.0 * g.cand_rank_probs[0] + 22.5 * g.cand_rank_probs[1]
                        - 112.5 * g.cand_rank_probs[2],
                    105.0 * g.cand_rank_probs[0] - 105.0 * g.cand_rank_probs[2]
                        + g.cand_accum.game_delta_score_sum / 1_000.0,
                    75.0 * g.cand_rank_probs[0] - 75.0 * g.cand_rank_probs[2],
                )
            } else {
                (
                    90.0 * g.cand_rank_probs[0] + 45.0 * g.cand_rank_probs[1]
                        - 135.0 * g.cand_rank_probs[3],
                    144.0 * g.cand_rank_probs[0]
                        + 76.0 * g.cand_rank_probs[1]
                        + 12.0 * g.cand_rank_probs[2]
                        - 232.0 * g.cand_rank_probs[3]
                        + g.cand_accum.game_delta_score_sum / 1_000.0,
                    45.0 * g.cand_rank_probs[0] + 5.0 * g.cand_rank_probs[1]
                        - 15.0 * g.cand_rank_probs[2]
                        - 35.0 * g.cand_rank_probs[3]
                        + g.cand_accum.game_delta_score_sum / 1_000.0,
                )
            };
            sum_u += gu;
            sum_au += gu - g.cand_aivat_u_corr;
            sum_r += g.cand_rank_1based;
            sum_th += gth;
            sum_ath += gth - g.cand_aivat_th_corr;
            sum_ms += gms;
            sum_ml += gml;
            total_cand_non_forced += g.cand_non_forced_decisions;
            total_cand_search_trig += g.cand_search_triggered_decisions;
            total_cand_accum.merge(&g.cand_accum);
            total_anchor_accum.merge(&g.anchor_accum);
        }
        cluster_utils.push(sum_u * inv_p);
        cluster_aivat_utils.push(sum_au * inv_p);
        cluster_ranks.push(sum_r * inv_p);
        cluster_th_pts.push(sum_th * inv_p);
        cluster_aivat_th_pts.push(sum_ath * inv_p);
        cluster_ms_pts.push(sum_ms * inv_p);
        cluster_ml_pts.push(sum_ml * inv_p);
    }

    let n_f = n as f64;
    let mean_utility = cluster_utils.iter().sum::<f64>() / n_f;
    let aivat_utility = cluster_aivat_utils.iter().sum::<f64>() / n_f;
    let mean_rank = cluster_ranks.iter().sum::<f64>() / n_f;
    let tenhou_7dan_pt_ev = cluster_th_pts.iter().sum::<f64>() / n_f;
    let aivat_tenhou_7dan_pt_ev = cluster_aivat_th_pts.iter().sum::<f64>() / n_f;
    let majsoul_pt_ev = cluster_ms_pts.iter().sum::<f64>() / n_f;
    let m_league_pt_ev = cluster_ml_pts.iter().sum::<f64>() / n_f;

    let sample_se = |vals: &[f64], mean: f64| -> f64 {
        if vals.len() < 2 {
            return 0.0;
        }
        let denom = (vals.len() as f64) * ((vals.len() - 1) as f64);
        let var = vals
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f64>()
            / denom;
        var.sqrt()
    };

    let paired_se_utility = sample_se(&cluster_utils, mean_utility);
    let paired_se_aivat_utility = sample_se(&cluster_aivat_utils, aivat_utility);
    let paired_se_rank = sample_se(&cluster_ranks, mean_rank);
    let paired_se_tenhou_7dan_pt = sample_se(&cluster_th_pts, tenhou_7dan_pt_ev);
    let paired_se_aivat_tenhou_7dan_pt = sample_se(&cluster_aivat_th_pts, aivat_tenhou_7dan_pt_ev);
    let paired_se_majsoul_pt = sample_se(&cluster_ms_pts, majsoul_pt_ev);
    let paired_se_m_league_pt = sample_se(&cluster_ml_pts, m_league_pt_ev);

    let ci95_utility = (
        mean_utility - CI95_Z * paired_se_utility,
        mean_utility + CI95_Z * paired_se_utility,
    );
    let ci95_aivat_utility = (
        aivat_utility - CI95_Z * paired_se_aivat_utility,
        aivat_utility + CI95_Z * paired_se_aivat_utility,
    );
    let ci95_rank = (
        mean_rank - CI95_Z * paired_se_rank,
        mean_rank + CI95_Z * paired_se_rank,
    );
    let ci95_tenhou_7dan_pt = (
        tenhou_7dan_pt_ev - CI95_Z * paired_se_tenhou_7dan_pt,
        tenhou_7dan_pt_ev + CI95_Z * paired_se_tenhou_7dan_pt,
    );
    let ci95_aivat_tenhou_7dan_pt = (
        aivat_tenhou_7dan_pt_ev - CI95_Z * paired_se_aivat_tenhou_7dan_pt,
        aivat_tenhou_7dan_pt_ev + CI95_Z * paired_se_aivat_tenhou_7dan_pt,
    );
    let ci95_majsoul_pt = (
        majsoul_pt_ev - CI95_Z * paired_se_majsoul_pt,
        majsoul_pt_ev + CI95_Z * paired_se_majsoul_pt,
    );
    let ci95_m_league_pt = (
        m_league_pt_ev - CI95_Z * paired_se_m_league_pt,
        m_league_pt_ev + CI95_Z * paired_se_m_league_pt,
    );

    let total_f = total_games as f64;
    let rank_rates = [
        rank_counts[0] / total_f,
        rank_counts[1] / total_f,
        rank_counts[2] / total_f,
        rank_counts[3] / total_f,
    ];
    let search_trigger_rate = if total_cand_non_forced > 0 {
        (total_cand_search_trig as f64) / (total_cand_non_forced as f64)
    } else {
        0.0
    };

    DuplicateReport {
        num_wall_sets: n,
        total_games,
        mean_utility,
        paired_se_utility,
        ci95_utility,
        aivat_utility,
        paired_se_aivat_utility,
        ci95_aivat_utility,
        mean_rank,
        paired_se_rank,
        ci95_rank,
        rank_rates,
        tenhou_7dan_pt_ev,
        paired_se_tenhou_7dan_pt,
        ci95_tenhou_7dan_pt,
        aivat_tenhou_7dan_pt_ev,
        paired_se_aivat_tenhou_7dan_pt,
        ci95_aivat_tenhou_7dan_pt,
        majsoul_pt_ev,
        paired_se_majsoul_pt,
        ci95_majsoul_pt,
        m_league_pt_ev,
        paired_se_m_league_pt,
        ci95_m_league_pt,
        anchor_zero_cond: cfg.anchor_zero_cond,
        challenger_non_forced_decisions: total_cand_non_forced,
        challenger_search_triggered_decisions: total_cand_search_trig,
        search_trigger_rate,
        challenger_stats: total_cand_accum.finalize_for_players(is_sanma),
        anchor_stats: total_anchor_accum.finalize_for_players(is_sanma),
    }
}
