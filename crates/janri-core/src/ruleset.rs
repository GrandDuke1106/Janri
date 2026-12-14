//! Multi-ruleset configuration (`Tenhou`, `MahjongSoul`, `RiichiDevOpenSkill`, `MLeague`)
//! and terminal rank/point utility settlement.

use janri_shanten::ScoringRules;
use serde::{Deserialize, Serialize};

/// Multi-winner Ron resolution policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultiRonPolicy {
    /// Only the single counter-clockwise closest claimant wins (M-League / optional `riichi.dev`).
    Atamahane,
    /// 1 or 2 claimants win; 3 simultaneous Rons trigger `Sanchahou` (三家和) abortive draw (Tenhou).
    DoubleRonTripleAbort,
    /// 1, 2, or 3 claimants all win simultaneously (Mahjong Soul).
    AllowTripleRon,
}

/// Tie-breaking rule for identical final scores at `end_game`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TieBreakPolicy {
    /// Ties broken strictly by initial East-1 seat priority (`0 > 1 > 2 > 3`: Tenhou, Majsoul, `riichi.dev`).
    InitialSeatOrder,
    /// Tied players split the combined rank-uma & oka weights equally (official M-League).
    SplitRankWeights,
}

/// Normalized 4-rank utility weights `w = (w_1, w_2, w_3, w_4)` (zero-sum, Tenhou baseline `(2, 1, 0, -3)`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RankWeights(pub [f32; 4]);

impl RankWeights {
    pub const TENHOU: Self = Self([2.0, 1.0, 0.0, -3.0]);
    /// Mahjong Soul Jade / Throne Room (`玉の間 / 王座の間` Saint-tier) zero-sum normalized placement weights:
    /// strongly avoids 4th (`-2.90`), rewards 3rd slightly above table average (`+0.15`, since 3rd is only `-5 pt`
    /// while 4th is `-255 ~ -300 pt`), and rewards 1st/2nd (`+1.80 / +0.95`). Exact sum `== 0.0`.
    pub const MAHJONG_SOUL: Self = Self([1.80, 0.95, 0.15, -2.90]);
    pub const OPENSKILL: Self = Self([1.5, 0.5, -0.5, -1.5]);
    pub const M_LEAGUE: Self = Self([2.5, 0.5, -0.5, -2.5]);

    /// Returns conditioning offset `Δw = w - w_tenhou` for `Janri v2` Zero-Init `AdaRMSNorm`.
    #[inline]
    pub fn delta_from_tenhou(self) -> [f32; 4] {
        [
            self.0[0] - Self::TENHOU.0[0],
            self.0[1] - Self::TENHOU.0[1],
            self.0[2] - Self::TENHOU.0[2],
            self.0[3] - Self::TENHOU.0[3],
        ]
    }

    /// Deterministic physical root-mean-square utility scale `rms(w) = sqrt(0.25 * sum_{r=0}^3 w_r^2)`
    /// (`1.8708` Tenhou, `1.7731` Mahjong Soul, `1.8028` M-League, `1.1180` OpenSkill),
    /// used by `Janri v2` `R-NaD` to align cross-ruleset physical advantages without dynamic residual `std` amplification.
    #[inline]
    pub fn rms(self) -> f32 {
        let [w0, w1, w2, w3] = self.0;
        ((w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3) * 0.25).sqrt()
    }
}

impl Default for RankWeights {
    fn default() -> Self {
        Self::TENHOU
    }
}

/// Complete game ruleset parameters.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RulesetConfig {
    pub start_score: i32,
    /// First-place game-completion threshold (`1位必要点数`, e.g. `30,000` in Tenhou / Mahjong Soul / M-League).
    pub return_score: i32,
    /// Number of base rounds (`8` for Hanchan East+South, `4` for Tonpu East-only).
    pub base_rounds: u8,
    pub west_extension: bool,
    pub bust_ends_game: bool,
    pub agariyame: bool,
    pub tenpaiyame: bool,
    pub abortive_draws: bool,
    pub nagashi_mangan: bool,
    pub multi_ron: MultiRonPolicy,
    /// When Double/Triple Ron occurs, if `true` only the head-bump closest winner receives `300*honba` (Tenhou).
    /// If `false`, every winner receives `300*honba` from the discarder (Mahjong Soul).
    pub double_ron_honba_atamahane: bool,
    pub allow_kokushi_ankan_chankan: bool,
    /// When `true` (Mahjong Soul / M-League), Riichi Ankan also forbids altering any alternative mentsu decomposition.
    /// When `false` (Tenhou), Riichi Ankan requires non-Okurikan + exact wait-set invariance.
    pub strict_riichi_ankan_mentsu: bool,
    /// Optional classic rule where feeding a Daiminkan creates Pao liability on an immediate Rinshan Kaihou.
    pub daiminkan_rinshan_pao: bool,
    /// Optional rule where feeding the 4th Kan of `Suukantsu` creates Pao liability (enabled in Tenhou).
    pub suukantsu_pao: bool,
    pub tie_break: TieBreakPolicy,
    pub rank_weights: RankWeights,
    /// Optional zero-sum linear raw-point reward weight per `10,000` points above table mean score (`0.0` by default so terminal utility equals `dot(w, terminal_v_dp)`).
    pub point_bonus_per_10k: f32,
    pub scoring: ScoringRules,
}

impl RulesetConfig {
    /// Tenhou 4-player Phoenix Hanchan (`四麻鳳凰卓東南戦喰アリ赤`, `00a9`).
    pub const fn tenhou_hanchan() -> Self {
        Self {
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::DoubleRonTripleAbort,
            double_ron_honba_atamahane: true,
            allow_kokushi_ankan_chankan: true,
            strict_riichi_ankan_mentsu: false,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: true,
            tie_break: TieBreakPolicy::InitialSeatOrder,
            rank_weights: RankWeights::TENHOU,
            point_bonus_per_10k: 0.0,
            scoring: ScoringRules::tenhou(),
        }
    }

    /// Tenhou 4-player Phoenix Tonpu (`四麻鳳凰卓東風戦`, `00a1`).
    pub const fn tenhou_tonpu() -> Self {
        let mut cfg = Self::tenhou_hanchan();
        cfg.base_rounds = 4;
        cfg
    }

    /// Mahjong Soul 4-player Ranked Hanchan (`雀魂玉/王座段位戦半荘`, strong 4th-avoidance `RankWeights::MAHJONG_SOUL`).
    /// Note: zero-oka settlement uses `start_score = 25_000`, while 1st-place game completion / West extension /
    /// South-4 Oya agariyame requires `return_score = 30_000`.
    pub const fn mahjong_soul_hanchan() -> Self {
        Self {
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::AllowTripleRon,
            double_ron_honba_atamahane: false,
            allow_kokushi_ankan_chankan: true,
            strict_riichi_ankan_mentsu: true,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: true,
            tie_break: TieBreakPolicy::InitialSeatOrder,
            rank_weights: RankWeights::MAHJONG_SOUL,
            point_bonus_per_10k: 0.0,
            scoring: ScoringRules::mahjong_soul(),
        }
    }

    /// Mahjong Soul 4-player Tournament / Friendly Hanchan (`雀魂大会戦/友人戦半荘`, symmetric `+15/+5/-5/-15` Uma).
    pub const fn mahjong_soul_tournament() -> Self {
        let mut cfg = Self::mahjong_soul_hanchan();
        cfg.rank_weights = RankWeights::OPENSKILL;
        cfg
    }

    /// `riichi.dev` OpenSkill symmetric tournament ruleset.
    pub const fn riichi_dev_openskill() -> Self {
        let mut cfg = Self::tenhou_hanchan();
        cfg.rank_weights = RankWeights::OPENSKILL;
        cfg
    }

    /// Official M-League ruleset (`25000/30000`, Atamahane, Kiriage Mangan, no abortive draws, no West, no bust, split ties).
    pub const fn m_league() -> Self {
        Self {
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            west_extension: false,
            bust_ends_game: false,
            agariyame: false,
            tenpaiyame: false,
            abortive_draws: false,
            nagashi_mangan: false,
            multi_ron: MultiRonPolicy::Atamahane,
            double_ron_honba_atamahane: true,
            allow_kokushi_ankan_chankan: true,
            strict_riichi_ankan_mentsu: true,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: true,
            tie_break: TieBreakPolicy::SplitRankWeights,
            rank_weights: RankWeights::M_LEAGUE,
            point_bonus_per_10k: 0.0,
            scoring: ScoringRules::m_league(),
        }
    }

    /// Settles final game rankings (`0..4` per seat) and 4-player normalized reward utilities `[f32; 4]`,
    /// including awarding any leftover `kyotaku` sticks on table to the 1st-place player.
    pub fn settle_final_game(
        &self,
        raw_scores: [i32; 4],
        leftover_kyotaku: u8,
    ) -> ([u8; 4], [f32; 4]) {
        let mut final_scores = raw_scores;

        // Sort seats by `(score DESC, initial_seat ASC)`
        let mut order: [usize; 4] = [0, 1, 2, 3];
        order.sort_by(|&a, &b| {
            final_scores[b]
                .cmp(&final_scores[a])
                .then_with(|| a.cmp(&b))
        });

        let mut exact_scores = [
            raw_scores[0] as f32,
            raw_scores[1] as f32,
            raw_scores[2] as f32,
            raw_scores[3] as f32,
        ];
        if leftover_kyotaku > 0 {
            let kyotaku_pts = (leftover_kyotaku as i32) * 1000;
            match self.tie_break {
                TieBreakPolicy::InitialSeatOrder => {
                    final_scores[order[0]] += kyotaku_pts;
                    exact_scores[order[0]] += kyotaku_pts as f32;
                }
                TieBreakPolicy::SplitRankWeights => {
                    let top_score = raw_scores[order[0]];
                    let tied_top: Vec<usize> = order
                        .iter()
                        .copied()
                        .filter(|&s| raw_scores[s] == top_score)
                        .collect();
                    let each_f = (kyotaku_pts as f32) / (tied_top.len() as f32);
                    let each = kyotaku_pts / (tied_top.len() as i32);
                    let rem = kyotaku_pts % (tied_top.len() as i32);
                    for (idx, &s) in tied_top.iter().enumerate() {
                        final_scores[s] += each + if idx == 0 { rem } else { 0 };
                        exact_scores[s] += each_f;
                    }
                }
            }
        }

        let mut ranks = [0u8; 4];
        let mut utilities = [0.0f32; 4];
        match self.tie_break {
            TieBreakPolicy::InitialSeatOrder => {
                order.sort_by(|&a, &b| {
                    final_scores[b]
                        .cmp(&final_scores[a])
                        .then_with(|| a.cmp(&b))
                });
                for (r, &seat) in order.iter().enumerate() {
                    ranks[seat] = r as u8;
                    utilities[seat] = self.rank_weights.0[r];
                }
            }
            TieBreakPolicy::SplitRankWeights => {
                // Group strictly by pre-remainder `raw_scores` so 3-way 1st-place ties with `1000 % 3 != 0`
                // leftover kyotaku remain 100% symmetric across all tied seats!
                let mut i = 0usize;
                while i < 4 {
                    let mut j = i + 1;
                    while j < 4 && raw_scores[order[j]] == raw_scores[order[i]] {
                        j += 1;
                    }
                    let sum_w: f32 = (i..j).map(|r| self.rank_weights.0[r]).sum();
                    let avg_w = sum_w / ((j - i) as f32);
                    for &seat in &order[i..j] {
                        ranks[seat] = i as u8;
                        utilities[seat] = avg_w;
                    }
                    i = j;
                }
            }
        }

        if self.point_bonus_per_10k != 0.0 {
            let mean_score =
                0.25 * (exact_scores[0] + exact_scores[1] + exact_scores[2] + exact_scores[3]);
            for seat in 0..4 {
                let pt_diff = (exact_scores[seat] - mean_score) / 10_000.0;
                utilities[seat] += self.point_bonus_per_10k * pt_diff;
            }
        }

        (ranks, utilities)
    }
}

impl Default for RulesetConfig {
    fn default() -> Self {
        Self::tenhou_hanchan()
    }
}
