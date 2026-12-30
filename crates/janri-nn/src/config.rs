//! Neural network hyperparameters, generation tags (`V1` and `V2` FTT),
//! and inference output contracts.

use janri_core::{
    Action, GameState, KyokuState, LegalActionMask, NUM_ACTIONS, NUM_V2_ACTIONS, V2Action,
    V2DecodedAction, V2LegalMask, V2TileFamily,
};
use janri_obs::{
    NUM_SEQ_TOKENS, NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS, PUBLIC_GLOBAL_DIM,
    PUBLIC_SPATIAL_CHANNELS,
};
use serde::{Deserialize, Serialize};

/// `ln(6.0)` positive-class prior offset subtracted from `AuxHiddenHead` wait logits at inference.
pub const LN_WAIT_POS_WEIGHT: f32 = 1.791_759_5;

/// Default low-temperature QRE evaluation / live-play conditioning (`alpha = 0.003`).
pub const V2_DEFAULT_EVAL_ALPHA: f32 = 0.003;

/// Number of kyoku ending classes predicted by `Janri v2` detached `AuxHidden` decoder.
pub const V2_ENDING_CLASSES: usize = 8;

/// Model generation selector (`Janri v1` 46-action stateless and `Janri v2` 684-action stateful `FTT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelGeneration {
    V1,
    /// Full-blooded `Janri v2`: `$S_3$`-equivariant `6`-layer `FTT` + `W = 128` `RingHistory` + `684` atomic actions + `Q_oracle`.
    V2,
}

impl ModelGeneration {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::V1 => "v1",
            Self::V2 => "v2",
        }
    }

    /// True iff this model uses the stateless 46-action `PublicObs` interface (`V1`).
    #[inline]
    pub const fn is_46_action(self) -> bool {
        matches!(self, Self::V1)
    }

    /// True iff this model uses the stateful 684-action `RingHistory` FTT interface (`V2`).
    #[inline]
    pub const fn is_v2_ftt(self) -> bool {
        matches!(self, Self::V2)
    }
}

const fn default_event_dim() -> usize {
    192
}
const fn default_num_event_layers() -> usize {
    2
}
const fn default_num_event_heads() -> usize {
    3
}
const fn default_event_ffn_dim() -> usize {
    384
}
const fn default_ftt_temporal_heads() -> usize {
    6
}
const fn default_ftt_temporal_kv_heads() -> usize {
    2
}
const fn default_ftt_window() -> usize {
    128
}
const fn default_rope_base() -> f32 {
    10_000.0
}
const fn default_oracle_layers() -> usize {
    6
}
const fn default_oracle_heads() -> usize {
    8
}
const fn default_oracle_temporal_heads() -> usize {
    6
}
const fn default_oracle_temporal_kv_heads() -> usize {
    2
}
const fn default_oracle_ffn_dim() -> usize {
    1536
}
const fn default_num_players_4() -> u8 {
    4
}
const fn default_v2_eval_alpha() -> f32 {
    V2_DEFAULT_EVAL_ALPHA
}

/// Architectural configuration of `Janri v1` and `Janri v2` (`FTT`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub generation: ModelGeneration,
    #[serde(default)]
    pub is_ftt_v2: bool,
    /// Architecture schema version for `ModelGeneration::V2` (`2` for paper-aligned dual-6-layer FTT + centralized `Q_oracle`; `0` on legacy checkpoints).
    #[serde(default)]
    pub v2_arch_version: u32,
    /// Active table player count (`4` for 4-player Riichi default; `3` for 3-player Sanma `Janri v2`).
    #[serde(default = "default_num_players_4")]
    pub num_players: u8,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    #[serde(default)]
    pub num_pool_queries: usize,
    #[serde(default)]
    pub pool_value_dim: usize,
    #[serde(default)]
    pub pool_dim: usize,
    pub cond_dim: usize,
    pub oracle_dim: usize,
    #[serde(default = "default_event_dim")]
    pub event_dim: usize,
    #[serde(default = "default_num_event_layers")]
    pub num_event_layers: usize,
    #[serde(default = "default_num_event_heads")]
    pub num_event_heads: usize,
    #[serde(default = "default_event_ffn_dim")]
    pub event_ffn_dim: usize,
    #[serde(default = "default_ftt_temporal_heads")]
    pub ftt_temporal_heads: usize,
    #[serde(default = "default_ftt_temporal_kv_heads")]
    pub ftt_temporal_kv_heads: usize,
    #[serde(default = "default_ftt_window")]
    pub ftt_window: usize,
    #[serde(default = "default_rope_base")]
    pub rope_base: f32,
    #[serde(default = "default_oracle_layers")]
    pub oracle_layers: usize,
    #[serde(default = "default_oracle_heads")]
    pub oracle_heads: usize,
    #[serde(default = "default_oracle_temporal_heads")]
    pub oracle_temporal_heads: usize,
    #[serde(default = "default_oracle_temporal_kv_heads")]
    pub oracle_temporal_kv_heads: usize,
    #[serde(default = "default_oracle_ffn_dim")]
    pub oracle_ffn_dim: usize,
    pub rms_eps: f32,
    #[serde(default)]
    pub layer_scale_init: f32,
    pub wait_pos_weight: f32,
    #[serde(default)]
    pub eb_lambda_shrink: f32,
    /// Persisted QRE evaluation and live-play conditioning temperature `\alpha` for `Janri v2`
    /// (`0.003` fallback when loading checkpoints without this metadata field).
    #[serde(default = "default_v2_eval_alpha")]
    pub v2_eval_alpha: f32,
    pub has_oracle_critic: bool,
}

impl ModelConfig {
    /// Production `Janri v1` specification (`d_model=320, layers=12, heads=5, ffn=896, pool=1024`, 21.71M params).
    pub const fn v1_default() -> Self {
        Self {
            generation: ModelGeneration::V1,
            is_ftt_v2: false,
            v2_arch_version: 0,
            num_players: 4,
            d_model: 320,
            num_layers: 12,
            num_heads: 5,
            ffn_dim: 896,
            num_pool_queries: 4,
            pool_value_dim: 256,
            pool_dim: 1024,
            cond_dim: 64,
            oracle_dim: 160,
            event_dim: 192,
            num_event_layers: 2,
            num_event_heads: 3,
            event_ffn_dim: 384,
            ftt_temporal_heads: 6,
            ftt_temporal_kv_heads: 2,
            ftt_window: 128,
            rope_base: 10_000.0,
            oracle_layers: 2,
            oracle_heads: 4,
            oracle_temporal_heads: 4,
            oracle_temporal_kv_heads: 2,
            oracle_ffn_dim: 768,
            rms_eps: 1e-6,
            layer_scale_init: 0.1,
            wait_pos_weight: 6.0,
            eb_lambda_shrink: 4e-4,
            v2_eval_alpha: V2_DEFAULT_EVAL_ALPHA,
            has_oracle_critic: false,
        }
    }

    /// Production `Janri v2-Apex` FTT specification (`v2_arch_version = 3`):
    /// `L = 6` symmetric 6-sublayer FTT Actor blocks (`D = 512, FFN = 1536 ReLU²`),
    /// Spatial MHA `8 × 64`, Temporal GQA `Q = 6 × 64, KV = 2 × 64`, `W = 128` full-kyoku window,
    /// `684` `$S_3$`-equivariant actions + decoupled `ftt.critic_cond` + `[4_rel, 5]` rank+score value heads.
    pub const fn v2_default() -> Self {
        Self {
            generation: ModelGeneration::V2,
            is_ftt_v2: true,
            v2_arch_version: 3,
            num_players: 4,
            d_model: 512,
            num_layers: 6,
            num_heads: 8,
            ffn_dim: 1536,
            num_pool_queries: 0,
            pool_value_dim: 0,
            pool_dim: 512,
            cond_dim: 64,
            oracle_dim: 512,
            event_dim: 0,
            num_event_layers: 0,
            num_event_heads: 1,
            event_ffn_dim: 0,
            ftt_temporal_heads: 6,
            ftt_temporal_kv_heads: 2,
            ftt_window: 128,
            rope_base: 10_000.0,
            oracle_layers: 6,
            oracle_heads: 8,
            oracle_temporal_heads: 6,
            oracle_temporal_kv_heads: 2,
            oracle_ffn_dim: 1536,
            rms_eps: 1e-6,
            layer_scale_init: 0.1,
            wait_pos_weight: 6.0,
            eb_lambda_shrink: 4e-4,
            v2_eval_alpha: V2_DEFAULT_EVAL_ALPHA,
            has_oracle_critic: true,
        }
    }

    /// Production 3-player Sanma `Janri v2` FTT specification (100% tensor-shape isomorphic to `v2_default()`, `num_players = 3`).
    pub const fn v2_sanma_default() -> Self {
        let mut cfg = Self::v2_default();
        cfg.num_players = 3;
        cfg
    }

    #[inline]
    pub const fn is_sanma(&self) -> bool {
        self.num_players == 3
    }

    #[inline]
    pub const fn active_players(&self) -> usize {
        if self.num_players == 3 { 3 } else { 4 }
    }

    /// Compact smoke-test configuration for fast CPU & GPU unit tests.
    pub const fn tiny_smoke(generation: ModelGeneration) -> Self {
        match generation {
            ModelGeneration::V1 => Self {
                generation: ModelGeneration::V1,
                is_ftt_v2: false,
                v2_arch_version: 0,
                num_players: 4,
                d_model: 64,
                num_layers: 2,
                num_heads: 4,
                ffn_dim: 128,
                num_pool_queries: 4,
                pool_value_dim: 32,
                pool_dim: 128,
                cond_dim: 16,
                oracle_dim: 32,
                event_dim: 48,
                num_event_layers: 2,
                num_event_heads: 3,
                event_ffn_dim: 96,
                ftt_temporal_heads: 4,
                ftt_temporal_kv_heads: 2,
                ftt_window: 128,
                rope_base: 10_000.0,
                oracle_layers: 2,
                oracle_heads: 4,
                oracle_temporal_heads: 4,
                oracle_temporal_kv_heads: 2,
                oracle_ffn_dim: 96,
                rms_eps: 1e-6,
                layer_scale_init: 0.1,
                wait_pos_weight: 6.0,
                eb_lambda_shrink: 4e-4,
                v2_eval_alpha: V2_DEFAULT_EVAL_ALPHA,
                has_oracle_critic: false,
            },
            ModelGeneration::V2 => Self {
                generation: ModelGeneration::V2,
                is_ftt_v2: true,
                v2_arch_version: 3,
                num_players: 4,
                d_model: 64,
                num_layers: 2,
                num_heads: 4,
                ffn_dim: 192,
                num_pool_queries: 0,
                pool_value_dim: 0,
                pool_dim: 64,
                cond_dim: 16,
                oracle_dim: 64,
                event_dim: 0,
                num_event_layers: 0,
                num_event_heads: 1,
                event_ffn_dim: 0,
                ftt_temporal_heads: 4,
                ftt_temporal_kv_heads: 2,
                ftt_window: 128,
                rope_base: 10_000.0,
                oracle_layers: 2,
                oracle_heads: 8,
                oracle_temporal_heads: 6,
                oracle_temporal_kv_heads: 2,
                oracle_ffn_dim: 192,
                rms_eps: 1e-6,
                layer_scale_init: 0.1,
                wait_pos_weight: 6.0,
                eb_lambda_shrink: 4e-4,
                v2_eval_alpha: V2_DEFAULT_EVAL_ALPHA,
                has_oracle_critic: true,
            },
        }
    }

    /// Compact 3-player Sanma `Janri v2` smoke-test configuration (`num_players = 3`).
    pub const fn tiny_sanma_smoke() -> Self {
        let mut cfg = Self::tiny_smoke(ModelGeneration::V2);
        cfg.num_players = 3;
        cfg
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    #[inline]
    pub const fn temporal_head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    #[inline]
    pub const fn temporal_q_dim(&self) -> usize {
        self.ftt_temporal_heads * self.temporal_head_dim()
    }

    #[inline]
    pub const fn temporal_kv_dim(&self) -> usize {
        self.ftt_temporal_kv_heads * self.temporal_head_dim()
    }

    #[inline]
    pub const fn oracle_head_dim(&self) -> usize {
        self.oracle_dim / self.oracle_heads
    }

    #[inline]
    pub const fn oracle_temporal_q_dim(&self) -> usize {
        self.oracle_temporal_heads * self.oracle_head_dim()
    }

    #[inline]
    pub const fn oracle_temporal_kv_dim(&self) -> usize {
        self.oracle_temporal_kv_heads * self.oracle_head_dim()
    }

    #[inline]
    pub const fn event_head_dim(&self) -> usize {
        match self.event_dim.checked_div(self.num_event_heads) {
            Some(d) => d,
            None => 64,
        }
    }

    #[inline]
    pub const fn c_pub(&self) -> usize {
        PUBLIC_SPATIAL_CHANNELS
    }

    #[inline]
    pub const fn d_glob(&self) -> usize {
        PUBLIC_GLOBAL_DIM
    }

    #[inline]
    pub const fn c_ora(&self) -> usize {
        ORACLE_SPATIAL_CHANNELS
    }

    #[inline]
    pub const fn d_ora(&self) -> usize {
        ORACLE_GLOBAL_DIM
    }

    #[inline]
    pub const fn seq_len(&self) -> usize {
        NUM_SEQ_TOKENS
    }
}

/// Optional inference-time tactical modifiers (`Janri v1` & `v2`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct InferenceGatingConfig {
    /// Penalty scale applied to discards with high `AuxHiddenHead` opponent deal-in probability when defending.
    pub deal_in_risk_penalty: f32,
    /// Enable All-Last `Minogashi` (見逃し) gate when winning immediately has lower expected rank utility than passing.
    pub enable_all_last_minogashi_gate: bool,
}

impl Default for InferenceGatingConfig {
    fn default() -> Self {
        Self {
            deal_in_risk_penalty: 0.0,
            enable_all_last_minogashi_gate: false,
        }
    }
}

/// Complete single-decision output produced by 46-action `Janri v1`.
#[derive(Clone, Debug)]
pub struct InferenceOutput {
    pub policy_logits: [f32; NUM_ACTIONS],
    pub masked_log_probs: [f32; NUM_ACTIONS],
    pub probs: [f32; NUM_ACTIONS],
    pub v_dp: [f32; 4],
    pub expected_utility: f32,
    pub advantages: [f32; NUM_ACTIONS],
    pub opp_wait_probs: [[f32; NUM_TILE_TOKENS]; 3],
    pub opp_owns_probs: [[f32; NUM_TILE_TOKENS]; 3],
    pub table_v_dp: [f32; 4],
    pub table_expected_utility: f32,
    pub kyoku_delta_ev: f32,
    pub oracle_v_dp: Option<[f32; 4]>,
}

impl InferenceOutput {
    pub fn greedy_action(&self, legal_mask: LegalActionMask) -> Action {
        let mut best_act = legal_mask.first_action().unwrap_or(Action::PASS);
        let mut best_lp = f32::NEG_INFINITY;
        for act in legal_mask.iter() {
            let lp = self.masked_log_probs[act.index()];
            if lp > best_lp {
                best_lp = lp;
                best_act = act;
            }
        }
        best_act
    }

    pub fn policy_entropy(&self, legal_mask: LegalActionMask) -> f32 {
        let mut h = 0.0f32;
        for act in legal_mask.iter() {
            let i = act.index();
            let p = self.probs[i];
            if p > 1e-12 {
                h -= p * self.masked_log_probs[i];
            }
        }
        h
    }

    pub fn rank_probabilities(&self) -> [f32; 4] {
        self.rank_probabilities_for_players(4)
    }

    /// Reconstruct normalized final-rank probabilities `[p_1st, p_2nd, p_3rd, p_4th]` from
    /// zero-sum mean-centered `v_dp`:
    /// - 4-player Mahjong (`num_players != 3`): uniform baseline `1/4` across `0..4`;
    /// - 3-player Sanma (`num_players == 3`): uniform baseline `1/3` across active ranks `0..3`,
    ///   with dummy 4th rank `p[3]` Strictly `0.0`.
    pub fn rank_probabilities_for_players(&self, num_players: u8) -> [f32; 4] {
        if num_players == 3 {
            let base = 1.0f32 / 3.0f32;
            let mut p = [0.0f32; 4];
            let mut sum = 0.0f32;
            for i in 0..3 {
                p[i] = (base + self.v_dp[i]).clamp(0.0, 1.0);
                sum += p[i];
            }
            if sum > 1e-8 {
                for val in &mut p[..3] {
                    *val /= sum;
                }
            } else {
                p = [base, base, base, 0.0];
            }
            return p;
        }
        let mut p = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (dst, &dv) in p.iter_mut().zip(self.v_dp[..4].iter()) {
            *dst = (0.25 + dv).clamp(0.0, 1.0);
            sum += *dst;
        }
        if sum > 1e-8 {
            for val in &mut p {
                *val /= sum;
            }
        } else {
            p = [0.25; 4];
        }
        p
    }
}

/// Complete single-frame output produced by 684-action `Janri v2` (`FTT` + `RingHistory`).
#[derive(Clone, Debug)]
pub struct V2InferenceOutput {
    /// Unmasked 684-action logits (`34 * 20` tile actions + `4` global actions).
    pub policy_logits: [f32; NUM_V2_ACTIONS],
    /// `FP32` `SafeLogSoftmax` over `V2LegalMask` (`f32::NEG_INFINITY` on illegal actions).
    pub masked_log_probs: [f32; NUM_V2_ACTIONS],
    /// Masked 684-action probabilities (`0.0` on illegal actions, sums to `1.0`).
    pub probs: [f32; NUM_V2_ACTIONS],
    /// Detached public zero-sum 4-rank offset + hero raw-score delta `v_dp[5]`
    /// (`cols 0..4` sum to `0.0`; `col 4` is seat-centered `(S_hero - S_bar)/10_000`).
    pub v_dp: [f32; 5],
    /// Expected game utility `U_{w,κ}(v_dp)` under active ruleset conditioning `(w, κ)`.
    pub expected_utility: f32,
    /// Detached `AuxHidden` debiased opponent active tenpai wait probabilities `[Shimocha, Toimen, Kamicha] x 34`.
    pub opp_wait_probs: [[f32; NUM_TILE_TOKENS]; 3],
    /// Detached `AuxHidden` opponent closed tile ownership probabilities `[Shimocha, Toimen, Kamicha] x 34`.
    pub opp_owns_probs: [[f32; NUM_TILE_TOKENS]; 3],
    /// Detached `AuxHidden` opponent active deal-in danger probabilities `[Shimocha, Toimen, Kamicha] x 34`.
    pub opp_danger_probs: [[f32; NUM_TILE_TOKENS]; 3],
    /// Detached `AuxHidden` 8-class kyoku ending probability distribution.
    pub ending_probs: [f32; V2_ENDING_CLASSES],
    /// Training-only whole-table non-spoiler `V_base(s_t)` (`[4_rel][5]`) and uniform-legal Dueling `Q_oracle(s_t, a)` (`[684][4_rel][5]`).
    pub oracle_q: Option<Box<V2OracleQOutput>>,
}

#[derive(Clone, Debug)]
pub struct V2OracleQOutput {
    pub v_base: [[f32; 5]; 4],
    pub q_actions: [[[f32; 5]; 4]; NUM_V2_ACTIONS],
}

impl V2InferenceOutput {
    pub fn greedy_action(&self, legal_mask: V2LegalMask) -> V2Action {
        let mut best_act = legal_mask.first_action().unwrap_or(V2Action::NOOP);
        let mut best_lp = f32::NEG_INFINITY;
        for act in legal_mask.iter() {
            let lp = self.masked_log_probs[act.index()];
            if lp > best_lp {
                best_lp = lp;
                best_act = act;
            }
        }
        best_act
    }

    pub fn policy_entropy(&self, legal_mask: V2LegalMask) -> f32 {
        let mut h = 0.0f32;
        for act in legal_mask.iter() {
            let i = act.index();
            let p = self.probs[i];
            if p > 1e-12 {
                h -= p * self.masked_log_probs[i];
            }
        }
        h
    }

    pub fn rank_probabilities(&self) -> [f32; 4] {
        self.rank_probabilities_for_players(4)
    }

    /// Reconstruct normalized final-rank probabilities `[p_1st, p_2nd, p_3rd, p_4th]` from
    /// zero-sum mean-centered `v_dp`:
    /// - 4-player Mahjong (`num_players != 3`): uniform baseline `1/4` across `0..4`;
    /// - 3-player Sanma (`num_players == 3`): uniform baseline `1/3` across active ranks `0..3`,
    ///   with dummy 4th rank `p[3]` Strictly `0.0`.
    pub fn rank_probabilities_for_players(&self, num_players: u8) -> [f32; 4] {
        if num_players == 3 {
            let base = 1.0f32 / 3.0f32;
            let mut p = [0.0f32; 4];
            let mut sum = 0.0f32;
            for i in 0..3 {
                p[i] = (base + self.v_dp[i]).clamp(0.0, 1.0);
                sum += p[i];
            }
            if sum > 1e-8 {
                for val in &mut p[..3] {
                    *val /= sum;
                }
            } else {
                p = [base, base, base, 0.0];
            }
            return p;
        }
        let mut p = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (dst, &dv) in p.iter_mut().zip(self.v_dp[..4].iter()) {
            *dst = (0.25 + dv).clamp(0.0, 1.0);
            sum += *dst;
        }
        if sum > 1e-8 {
            for val in &mut p {
                *val /= sum;
            }
        } else {
            p = [0.25; 4];
        }
        p
    }
}

/// Compute the inference-gated log-probability score of a single legal 684-dim `V2Action`
/// (`out.masked_log_probs[act.index()]` minus optional `deal_in_risk_penalty * combined_risk`
/// on discard / riichi-discard actions, minus `100.0` on game-terminating last-place All-Last `Ron`
/// when `enable_all_last_minogashi_gate` is enabled).
///
/// When `gating` is `InferenceGatingConfig::default()`, returns `out.masked_log_probs[act.index()]` unchanged.
pub fn v2_gated_action_score(
    ks: &KyokuState,
    hero_seat: u8,
    legal: V2LegalMask,
    out: &V2InferenceOutput,
    act: V2Action,
    gating: InferenceGatingConfig,
) -> f32 {
    let mut score = out.masked_log_probs[act.index()];
    if (gating.deal_in_risk_penalty <= 0.0 && !gating.enable_all_last_minogashi_gate)
        || !score.is_finite()
    {
        return score;
    }
    if let Some(V2DecodedAction::Tile { tile, family }) = act.decode() {
        let p_cnt = ks.rules.active_players();
        if matches!(
            family,
            V2TileFamily::Tedashi
                | V2TileFamily::TedashiRed
                | V2TileFamily::Tsumogiri
                | V2TileFamily::TsumogiriRed
                | V2TileFamily::RiichiTedashi
                | V2TileFamily::RiichiTedashiRed
                | V2TileFamily::RiichiTsumogiri
                | V2TileFamily::RiichiTsumogiriRed
        ) && gating.deal_in_risk_penalty > 0.0
        {
            let mut p_safe = 1.0f32;
            for opp_d in &out.opp_danger_probs[..p_cnt - 1] {
                p_safe *= 1.0 - opp_d[tile.index()].clamp(0.0, 1.0);
            }
            let risk = (1.0 - p_safe).clamp(0.0, 1.0);
            score -= gating.deal_in_risk_penalty * risk;
        } else if family == V2TileFamily::Ron
            && gating.enable_all_last_minogashi_gate
            && legal.contains(V2Action::PASS)
        {
            let p_u8 = p_cnt as u8;
            let round_num = ks.round_wind * p_u8 + ks.kyoku_idx;
            let is_all_last = round_num >= ks.rules.base_rounds.saturating_sub(1);
            if is_all_last && (hero_seat as usize) < p_cnt {
                let (cur_ranks, _) = ks.rules.settle_final_game(ks.scores, ks.kyotaku);
                if cur_ranks[hero_seat as usize] == p_u8 - 1 {
                    // All-Last last-place Minogashi safety gate: only suppress Ron if winning actually
                    // terminates the game (non-renchan & no West extension) AND locks `hero_seat` in last place
                    let mut sim = ks.clone();
                    for opp in 0..p_u8 {
                        if opp != hero_seat && sim.claim_responses[opp as usize].is_none() {
                            sim.claim_responses[opp as usize] = Some(Action::PASS);
                        }
                    }
                    if sim.apply_action(hero_seat, Action::HORA)
                        && let Some(ref outcome) = sim.outcome
                    {
                        let terminates_game = GameState::compute_next_kyoku_params(
                            &ks.rules,
                            round_num,
                            ks.honba,
                            sim.kyotaku,
                            sim.scores,
                            outcome,
                        )
                        .is_none();
                        if terminates_game {
                            let (post_ranks, _) =
                                ks.rules.settle_final_game(sim.scores, sim.kyotaku);
                            if post_ranks[hero_seat as usize] == p_u8 - 1 {
                                score -= 100.0;
                            }
                        }
                    }
                }
            }
        }
    }
    score
}

/// Select the highest-scoring legal 684-dim `V2Action` after applying optional inference-time
/// [`InferenceGatingConfig`] tactical guards (`deal_in_risk_penalty` using `AuxHiddenHead`
/// `opp_danger_probs` and All-Last last-place `Minogashi` safety suppression).
///
/// When `gating` is `InferenceGatingConfig::default()`, this reduces identically to
/// [`V2InferenceOutput::greedy_action`].
pub fn select_v2_greedy_with_gating(
    ks: &KyokuState,
    hero_seat: u8,
    legal: V2LegalMask,
    out: &V2InferenceOutput,
    gating: InferenceGatingConfig,
) -> V2Action {
    if gating.deal_in_risk_penalty <= 0.0 && !gating.enable_all_last_minogashi_gate {
        return out.greedy_action(legal);
    }
    let mut best_act = legal.first_action().unwrap_or(V2Action::NOOP);
    let mut best_score = f32::NEG_INFINITY;
    for act in legal.iter() {
        let score = v2_gated_action_score(ks, hero_seat, legal, out, act, gating);
        if score > best_score {
            best_score = score;
            best_act = act;
        }
    }
    best_act
}
