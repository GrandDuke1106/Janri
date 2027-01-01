use anyhow::Result;
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use janri_core::{
    DecisionPhase, KyokuOutcome, KyokuState, RulesetConfig, TieBreakPolicy, V2RewardCond, Wall,
};
use janri_nn::{InferenceGatingConfig, V2InferenceOutput};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::SearchConfig;
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::io::{Read, Write};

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
    pub(super) games: usize,
    pub(super) rounds: usize,
    pub(super) dealer_rounds: usize,
    pub(super) rank_counts: [f64; 4],
    pub(super) tobi_count: usize,
    pub(super) game_delta_score_sum: f64,
    pub(super) round_delta_score_sum: i64,
    pub(super) win_count: usize,
    pub(super) tsumo_win_count: usize,
    pub(super) dealer_win_count: usize,
    pub(super) non_dealer_win_count: usize,
    pub(super) riichi_win_count: usize,
    pub(super) call_win_count: usize,
    pub(super) dama_win_count: usize,
    pub(super) win_score_sum: i64,
    pub(super) dealer_win_score_sum: i64,
    pub(super) non_dealer_win_score_sum: i64,
    pub(super) riichi_win_score_sum: i64,
    pub(super) call_win_score_sum: i64,
    pub(super) dama_win_score_sum: i64,
    pub(super) win_turn_sum: usize,
    pub(super) deal_in_count: usize,
    pub(super) deal_in_score_sum: i64,
    pub(super) deal_in_turn_sum: usize,
    pub(super) deal_in_after_riichi_count: usize,
    pub(super) deal_in_after_call_count: usize,
    pub(super) call_count: usize,
    pub(super) riichi_count: usize,
    pub(super) riichi_turn_sum: usize,
    pub(super) chasing_riichi_count: usize,
    pub(super) ryukyoku_count: usize,
    pub(super) exhaustive_draw_count: usize,
    pub(super) exhaustive_draw_tenpai_count: usize,
    pub(super) south4_leading_dealer_rounds: usize,
    pub(super) south4_leading_dealer_call_count: usize,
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

    pub(crate) fn finalize_for_players(&self, is_sanma: bool) -> TacticalStats {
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
            // `125 * MAHJONG_SOUL_SANMA` + `(score - 35_000) / 1_000` (matches `point_bonus_per_10k = 0.08`).
            let ms =
                206.25 * rr[0] + 56.25 * rr[1] - 262.5 * rr[2] + avg_game_delta_score / 1_000.0;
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
/// Because `oya` has not yet drawn the 14th card, all 4 hands are strictly exchangeable 13-card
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
    aivat_eval_alpha: f32,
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
            aivat_eval_alpha,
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
pub(super) fn is_seat_sole_first_at_start(
    rules: &RulesetConfig,
    scores: [i32; 4],
    seat: usize,
) -> bool {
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
                    206.25 * g.cand_rank_probs[0] + 56.25 * g.cand_rank_probs[1]
                        - 262.5 * g.cand_rank_probs[2]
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
