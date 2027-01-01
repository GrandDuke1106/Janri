//! Multi-ruleset configuration (`Tenhou`, `MahjongSoul`, `RiichiDevOpenSkill`, `MLeague`)
//! and terminal rank/point utility settlement.

use janri_shanten::{ScoringRules, Tile136};
use serde::{Deserialize, Serialize};

const fn default_num_players_4() -> u8 {
    4
}
const fn default_honba_points_300() -> i32 {
    300
}
const fn default_noten_bappu_3000() -> i32 {
    3000
}
const fn default_aka_fives_all() -> [bool; 3] {
    [true, true, true]
}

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
    pub const M_LEAGUE: Self = Self([2.25, 0.25, -0.75, -1.75]);
    /// Tenhou 3-player Sanma 7-dan / Phoenix 3rd-place-avoidant (`ラス回避`) zero-sum placement weights (`sum == 0.0`, 4th slot `0.0`).
    pub const TENHOU_SANMA: Self = Self([1.80, 0.45, -2.25, 0.0]);
    /// Mahjong Soul 3-player Sanma Jade / Throne Room zero-sum placement weights (`sum == 0.0`, 4th slot `0.0`).
    pub const MAHJONG_SOUL_SANMA: Self = Self([1.65, 0.45, -2.10, 0.0]);
    /// Symmetric 3-player Sanma OpenSkill / Tournament placement weights (`[+1.50, 0.0, -1.50, 0.0]`).
    pub const SANMA_OPENSKILL: Self = Self([1.50, 0.0, -1.50, 0.0]);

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

    /// Returns conditioning offset `Δw = w - w_tenhou_sanma` for 3-player Sanma rulesets.
    #[inline]
    pub fn delta_from_tenhou_sanma(self) -> [f32; 4] {
        [
            self.0[0] - Self::TENHOU_SANMA.0[0],
            self.0[1] - Self::TENHOU_SANMA.0[1],
            self.0[2] - Self::TENHOU_SANMA.0[2],
            self.0[3] - Self::TENHOU_SANMA.0[3],
        ]
    }

    /// True iff this weight vector represents a 3-player Sanma zero-sum vector (`w_4 == 0`, `w_3 < 0`, `w_1 + w_2 + w_3 == 0`).
    #[inline]
    pub fn is_sanma_weights(self) -> bool {
        let [w0, w1, w2, w3] = self.0;
        w3.abs() <= 1e-6 && w2 < -1e-5 && (w0 + w1 + w2).abs() <= 1e-4
    }

    /// Deterministic physical root-mean-square utility scale for `num_players` (`4` divides by `4.0`; `3` divides by `3.0`).
    #[inline]
    pub fn rms_for_players(self, num_players: u8) -> f32 {
        let [w0, w1, w2, w3] = self.0;
        if num_players == 3 {
            ((w0 * w0 + w1 * w1 + w2 * w2) / 3.0).sqrt()
        } else {
            ((w0 * w0 + w1 * w1 + w2 * w2 + w3 * w3) * 0.25).sqrt()
        }
    }

    /// Deterministic physical root-mean-square utility scale (`sqrt(1/P * sum_{r=0}^{P-1} w_r^2)`),
    /// automatically dividing by `3.0` for 3-player Sanma zero-sum weights (`w_4 == 0`) and `4.0` for 4-player weights.
    #[inline]
    pub fn rms(self) -> f32 {
        self.rms_for_players(if self.is_sanma_weights() { 3 } else { 4 })
    }
}

impl Default for RankWeights {
    fn default() -> Self {
        Self::TENHOU
    }
}

/// Complete continuous reward conditioning pair `(rank_weights, point_bonus_per_10k)` for `Janri v2-Apex` (`v2_arch_version = 3`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct V2RewardCond {
    pub rank_weights: RankWeights,
    pub point_bonus_per_10k: f32,
}

impl Default for V2RewardCond {
    fn default() -> Self {
        Self::TENHOU_ORIGIN
    }
}

impl V2RewardCond {
    pub const TENHOU_ORIGIN: Self = Self {
        rank_weights: RankWeights::TENHOU,
        point_bonus_per_10k: 0.0,
    };
    pub const TENHOU_SANMA_ORIGIN: Self = Self {
        rank_weights: RankWeights::TENHOU_SANMA,
        point_bonus_per_10k: 0.0,
    };

    #[inline]
    pub const fn new(rank_weights: RankWeights, point_bonus_per_10k: f32) -> Self {
        Self {
            rank_weights,
            point_bonus_per_10k,
        }
    }

    #[inline]
    pub const fn from_rules(rules: &RulesetConfig) -> Self {
        Self {
            rank_weights: rules.rank_weights,
            point_bonus_per_10k: rules.point_bonus_per_10k,
        }
    }

    #[inline]
    pub fn rms_rank(&self, num_players: u8) -> f32 {
        self.rank_weights.rms_for_players(num_players).max(0.5)
    }

    #[inline]
    pub const fn sigma_score(num_players: u8) -> f32 {
        if num_players == 3 { 1.65 } else { 1.20 }
    }

    /// Covariance-aware total utility scale `rms_total(w, κ, P)` with `ρ_P = 0.90`.
    #[inline]
    pub fn rms_total(&self, num_players: u8) -> f32 {
        let rw = self.rms_rank(num_players);
        let sig = Self::sigma_score(num_players);
        let kp = self.point_bonus_per_10k.max(0.0);
        let rho = 0.90_f32;
        (rw * rw + 2.0 * rho * sig * rw * kp + (sig * kp) * (sig * kp))
            .sqrt()
            .max(0.5)
    }

    /// Normalized score-bonus share `tilde_kappa ∈ [0, 1)`.
    #[inline]
    pub fn tilde_kappa(&self, num_players: u8) -> f32 {
        let sig = Self::sigma_score(num_players);
        let kp = self.point_bonus_per_10k.max(0.0);
        (sig * kp) / self.rms_total(num_players)
    }

    /// 6-dimensional conditioning vector `[dw0, dw1, dw2, dw3, |dw|_1, tilde_kappa]`.
    /// Origins: 4P Tenhou `(2, 1, 0, -3)` and 3P Tenhou Sanma `(1.80, 0.45, -2.25, 0.0)`
    /// both map exactly to `[0.0; 6]`.
    #[inline]
    pub fn cond_in6(&self, num_players: u8) -> [f32; 6] {
        let dw = if num_players == 3 {
            self.rank_weights.delta_from_tenhou_sanma()
        } else {
            self.rank_weights.delta_from_tenhou()
        };
        let l1 = dw[0].abs() + dw[1].abs() + dw[2].abs() + dw[3].abs();
        [
            dw[0],
            dw[1],
            dw[2],
            dw[3],
            l1,
            self.tilde_kappa(num_players),
        ]
    }

    /// Exact physical utility `U_{w,κ}(v5) = sum_{r<P} w_r * v5[r] + κ * v5[4]`.
    #[inline]
    pub fn utility_of_v5(&self, v5: &[f32; 5], num_players: u8) -> f32 {
        let p_cnt = if num_players == 3 { 3 } else { 4 };
        let mut u = 0.0f32;
        for r in 0..p_cnt {
            u += self.rank_weights.0[r] * v5[r];
        }
        u + self.point_bonus_per_10k * v5[4]
    }
}

/// Complete game ruleset parameters (4-player Riichi and 3-player Sanma).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RulesetConfig {
    /// Active player count: `4` (standard 4-player Riichi) or `3` (3-player Sanma, active seats `0..3`, dummy `3`).
    #[serde(default = "default_num_players_4")]
    pub num_players: u8,
    pub start_score: i32,
    /// First-place game-completion threshold (`1位必要点数`, e.g. `30,000` in 4P, `40,000` in 3P Sanma).
    pub return_score: i32,
    /// Number of base rounds (`8`/`4` in 4P Hanchan/Tonpu; `6`/`3` in 3P Sanma Hanchan/Tonpu).
    pub base_rounds: u8,
    /// Total points per `honba` stick on Ron (`300` in 4P -> `100` each Tsumo; `200` in 3P Sanma -> `100` each Tsumo).
    #[serde(default = "default_honba_points_300")]
    pub honba_points: i32,
    /// Total exhaustive-draw Noten Bappu pool (`3,000` in 4P; `2,000` in 3P Sanma).
    #[serde(default = "default_noten_bappu_3000")]
    pub noten_bappu_total: i32,
    /// In 3-player Sanma, `true` (`ツモ損あり`) vs `false` (`ツモ損なし / 丸取り`).
    #[serde(default)]
    pub tsumo_loss: bool,
    /// Enabled red-five suits `[5mr, 5pr, 5sr]` (`[true; 3]` in 4P; `[false, true, true]` 2-red default in 3P Sanma).
    #[serde(default = "default_aka_fives_all")]
    pub aka_fives: [bool; 3],
    pub west_extension: bool,
    pub bust_ends_game: bool,
    pub agariyame: bool,
    pub tenpaiyame: bool,
    pub abortive_draws: bool,
    pub nagashi_mangan: bool,
    pub multi_ron: MultiRonPolicy,
    /// When Double/Triple Ron occurs, if `true` Only the head-bump closest winner receives `honba_points*honba` (Tenhou).
    /// If `false`, every winner receives `honba_points*honba` from the discarder (Mahjong Soul).
    pub double_ron_honba_atamahane: bool,
    pub allow_kokushi_ankan_chankan: bool,
    /// When `true` (official M-League), players may declare Riichi even with `< 1,000` points (including `< 0` box-under).
    #[serde(default)]
    pub allow_riichi_below_1000: bool,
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
    #[inline]
    pub const fn is_sanma(&self) -> bool {
        self.num_players == 3
    }

    #[inline]
    pub const fn active_players(&self) -> usize {
        if self.num_players == 3 { 3 } else { 4 }
    }

    #[inline]
    pub const fn card_is_aka(&self, card: Tile136) -> bool {
        if !card.is_aka() {
            return false;
        }
        match card.tile34().aka_slot() {
            Some(slot) => self.aka_fives[slot],
            None => false,
        }
    }

    /// Configure `tsumo_loss` (`true` = ツモ損あり, `false` = ツモ損なし / 丸取り), keeping `scoring.tsumo_loss` in sync.
    #[inline]
    pub const fn with_tsumo_loss(mut self, tsumo_loss: bool) -> Self {
        self.tsumo_loss = tsumo_loss;
        self.scoring.tsumo_loss = tsumo_loss;
        self
    }

    /// Configure red-five count (`0` -> none, `2` -> `5pr + 5sr`, `3` -> `5mr + 5pr + 5sr`).
    #[inline]
    pub const fn with_red_fives(mut self, count: u8) -> Self {
        self.aka_fives = match count {
            0 => [false, false, false],
            1 => [false, true, false],
            2 => [false, true, true],
            _ => [true, true, true],
        };
        self
    }

    /// Tenhou 4-player Phoenix Hanchan (`四麻鳳凰卓東南戦喰アリ赤`, `00a9`).
    pub const fn tenhou_hanchan() -> Self {
        Self {
            num_players: 4,
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            honba_points: 300,
            noten_bappu_total: 3000,
            tsumo_loss: false,
            aka_fives: [true, true, true],
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::DoubleRonTripleAbort,
            double_ron_honba_atamahane: true,
            allow_kokushi_ankan_chankan: true,
            allow_riichi_below_1000: false,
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
            num_players: 4,
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            honba_points: 300,
            noten_bappu_total: 3000,
            tsumo_loss: false,
            aka_fives: [true, true, true],
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::AllowTripleRon,
            double_ron_honba_atamahane: false,
            allow_kokushi_ankan_chankan: true,
            allow_riichi_below_1000: false,
            strict_riichi_ankan_mentsu: true,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: false,
            tie_break: TieBreakPolicy::InitialSeatOrder,
            rank_weights: RankWeights::MAHJONG_SOUL,
            point_bonus_per_10k: 0.12,
            scoring: ScoringRules::mahjong_soul(),
        }
    }

    /// Mahjong Soul 4-player Tournament / Friendly Hanchan (`雀魂大会戦/友人戦半荘`, symmetric `+15/+5/-5/-15` Uma).
    pub const fn mahjong_soul_tournament() -> Self {
        let mut cfg = Self::mahjong_soul_hanchan();
        cfg.rank_weights = RankWeights::OPENSKILL;
        cfg.point_bonus_per_10k = 1.0;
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
            num_players: 4,
            start_score: 25_000,
            return_score: 30_000,
            base_rounds: 8,
            honba_points: 300,
            noten_bappu_total: 3000,
            tsumo_loss: false,
            aka_fives: [true, true, true],
            west_extension: false,
            bust_ends_game: false,
            agariyame: false,
            tenpaiyame: false,
            abortive_draws: false,
            nagashi_mangan: false,
            multi_ron: MultiRonPolicy::Atamahane,
            double_ron_honba_atamahane: true,
            allow_kokushi_ankan_chankan: false,
            allow_riichi_below_1000: true,
            strict_riichi_ankan_mentsu: true,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: true,
            tie_break: TieBreakPolicy::SplitRankWeights,
            rank_weights: RankWeights::M_LEAGUE,
            point_bonus_per_10k: 0.50,
            scoring: ScoringRules::m_league(),
        }
    }

    /// Tenhou 3-player Sanma Phoenix Hanchan (`三麻鳳凰卓東南戦喰アリ赤`, `00b9`: `35,000` start / `40,000` return,
    /// `6` base rounds, `200`-pt honba, `2,000`-pt noten bappu, `5pr + 5sr` 2 reds, `tsumo_loss = true`, 3rd-avoidance weights).
    pub const fn tenhou_sanma_hanchan() -> Self {
        Self {
            num_players: 3,
            start_score: 35_000,
            return_score: 40_000,
            base_rounds: 6,
            honba_points: 200,
            noten_bappu_total: 2000,
            tsumo_loss: true,
            aka_fives: [false, true, true],
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::AllowTripleRon,
            double_ron_honba_atamahane: true,
            allow_kokushi_ankan_chankan: true,
            allow_riichi_below_1000: false,
            strict_riichi_ankan_mentsu: false,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: true,
            tie_break: TieBreakPolicy::InitialSeatOrder,
            rank_weights: RankWeights::TENHOU_SANMA,
            point_bonus_per_10k: 0.0,
            scoring: ScoringRules::tenhou_sanma(),
        }
    }

    /// Tenhou 3-player Sanma Phoenix Tonpu (`三麻鳳凰卓東風戦`, `00b1`).
    pub const fn tenhou_sanma_tonpu() -> Self {
        let mut cfg = Self::tenhou_sanma_hanchan();
        cfg.base_rounds = 3;
        cfg
    }

    /// Mahjong Soul 3-player Sanma Ranked Hanchan (`雀魂三麻玉/王座段位戦半荘`).
    pub const fn mahjong_soul_sanma_hanchan() -> Self {
        Self {
            num_players: 3,
            start_score: 35_000,
            return_score: 40_000,
            base_rounds: 6,
            honba_points: 200,
            noten_bappu_total: 2000,
            tsumo_loss: true,
            aka_fives: [false, true, true],
            west_extension: true,
            bust_ends_game: true,
            agariyame: true,
            tenpaiyame: true,
            abortive_draws: true,
            nagashi_mangan: true,
            multi_ron: MultiRonPolicy::AllowTripleRon,
            double_ron_honba_atamahane: false,
            allow_kokushi_ankan_chankan: true,
            allow_riichi_below_1000: false,
            strict_riichi_ankan_mentsu: true,
            daiminkan_rinshan_pao: false,
            suukantsu_pao: false,
            tie_break: TieBreakPolicy::InitialSeatOrder,
            rank_weights: RankWeights::MAHJONG_SOUL_SANMA,
            // `(score - 35_000) / 1_000` pt scaled by `1 / 125` to match `MAHJONG_SOUL_SANMA`
            // (`tilde_kappa(3) ≈ 0.0777`, aligned with 4P Mahjong Soul `tilde_kappa(4) ≈ 0.0756`).
            point_bonus_per_10k: 0.08,
            scoring: ScoringRules::mahjong_soul_sanma(),
        }
    }

    /// Mahjong Soul / Kansai 3-player Sanma Marudori (`ツモ損なし / 丸取り`) Hanchan.
    pub const fn mahjong_soul_sanma_marudori() -> Self {
        Self::mahjong_soul_sanma_hanchan().with_tsumo_loss(false)
    }

    /// Symmetric 3-player Sanma OpenSkill tournament ruleset (`[+1.50, 0.0, -1.50, 0.0]`).
    pub const fn sanma_openskill() -> Self {
        let mut cfg = Self::tenhou_sanma_hanchan();
        cfg.rank_weights = RankWeights::SANMA_OPENSKILL;
        cfg
    }

    /// Settles final game rankings (`0..P` per active seat; dummy seat `3` in 3P receives rank `3` and utility `0.0`)
    /// and normalized reward utilities `[f32; 4]`, awarding any leftover `kyotaku` sticks to 1st place.
    pub fn settle_final_game(
        &self,
        raw_scores: [i32; 4],
        leftover_kyotaku: u8,
    ) -> ([u8; 4], [f32; 4]) {
        let p_cnt = self.active_players();
        let mut final_scores = raw_scores;

        // Sort only active seats `0..p_cnt` by `(score DESC, initial_seat ASC)`.
        let mut order: [usize; 4] = [0, 1, 2, 3];
        order[..p_cnt].sort_by(|&a, &b| {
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
                    let tied_top: Vec<usize> = order[..p_cnt]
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

        let mut ranks = [3u8; 4];
        let mut utilities = [0.0f32; 4];
        match self.tie_break {
            TieBreakPolicy::InitialSeatOrder => {
                order[..p_cnt].sort_by(|&a, &b| {
                    final_scores[b]
                        .cmp(&final_scores[a])
                        .then_with(|| a.cmp(&b))
                });
                for (r, &seat) in order[..p_cnt].iter().enumerate() {
                    ranks[seat] = r as u8;
                    utilities[seat] = self.rank_weights.0[r];
                }
            }
            TieBreakPolicy::SplitRankWeights => {
                // Group strictly by pre-remainder `raw_scores` over `0..p_cnt`.
                let mut i = 0usize;
                while i < p_cnt {
                    let mut j = i + 1;
                    while j < p_cnt && raw_scores[order[j]] == raw_scores[order[i]] {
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
            let sum_sc: f32 = exact_scores[..p_cnt].iter().sum();
            let mean_score = sum_sc / (p_cnt as f32);
            for seat in 0..p_cnt {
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
