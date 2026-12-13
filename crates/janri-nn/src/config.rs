//! Neural network hyperparameters, generation tags (`V1` vs `V2`), and inference output contracts.

use janri_core::{Action, LegalActionMask, NUM_ACTIONS};
use janri_obs::{
    NUM_SEQ_TOKENS, NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS, PUBLIC_GLOBAL_DIM,
    PUBLIC_SPATIAL_CHANNELS,
};
use serde::{Deserialize, Serialize};

/// `ln(6.0)` positive-class prior offset subtracted from `AuxHiddenHead` wait logits at inference.
pub const LN_WAIT_POS_WEIGHT: f32 = 1.791_759_5;

/// Model generation selector (`Janri v1` vs `Janri v2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelGeneration {
    V1,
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

/// Architectural configuration of the 12-layer hybrid Mahjong backbone and heads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    pub generation: ModelGeneration,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub ffn_dim: usize,
    pub num_pool_queries: usize,
    pub pool_value_dim: usize,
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
    pub rms_eps: f32,
    pub layer_scale_init: f32,
    pub wait_pos_weight: f32,
    pub eb_lambda_shrink: f32,
    pub has_oracle_critic: bool,
}

impl ModelConfig {
    /// Production `Janri v1` specification (`d_model=320, layers=12, heads=5, ffn=896, pool=1024`, 21.71M params).
    pub const fn v1_default() -> Self {
        Self {
            generation: ModelGeneration::V1,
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
            rms_eps: 1e-6,
            layer_scale_init: 0.1,
            wait_pos_weight: 6.0,
            eb_lambda_shrink: 4e-4,
            has_oracle_critic: false,
        }
    }

    /// Production `Janri v2` specification (`v1` + `V2ExtraStem` + `128`-step `EventHistory` + `0..=45` equivariant head + `AdaRMSNorm` + `TableValueHead` + `HL-Gauss` + Dual-Head Critic).
    pub const fn v2_default() -> Self {
        let mut cfg = Self::v1_default();
        cfg.generation = ModelGeneration::V2;
        cfg.has_oracle_critic = true;
        cfg
    }

    /// Compact smoke-test configuration (`d_model=64, layers=2, heads=4, ffn=128, pool=128`) for sub-second CPU gradient tests.
    pub const fn tiny_smoke(generation: ModelGeneration) -> Self {
        Self {
            generation,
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
            rms_eps: 1e-6,
            layer_scale_init: 0.1,
            wait_pos_weight: 6.0,
            eb_lambda_shrink: 4e-4,
            has_oracle_critic: matches!(generation, ModelGeneration::V2),
        }
    }

    #[inline]
    pub const fn head_dim(&self) -> usize {
        self.d_model / self.num_heads
    }

    #[inline]
    pub const fn event_head_dim(&self) -> usize {
        self.event_dim / self.num_event_heads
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

/// Complete single-decision output produced by `Janri v1` or `Janri v2`.
#[derive(Clone, Debug)]
pub struct InferenceOutput {
    /// Unmasked 46-action logits (`0..=33` already routed through `kan_select_head` if `at_kan_select == true`).
    pub policy_logits: [f32; NUM_ACTIONS],
    /// `FP32` `SafeLogSoftmax` over `legal_mask` (`f32::NEG_INFINITY` on illegal actions).
    pub masked_log_probs: [f32; NUM_ACTIONS],
    /// Masked action probabilities (`0.0` on illegal actions, sums to `1.0`).
    pub probs: [f32; NUM_ACTIONS],
    /// Zero-sum 4-rank probability offset `v_dp = raw - mean(raw)` (`sum(v_dp) == 0`).
    pub v_dp: [f32; 4],
    /// Expected game rank utility `sum_r w_r * v_dp[r]` under active ruleset weights `w`.
    pub expected_utility: f32,
    /// Policy-centered & Empirical-Bayes shrunk action advantages (`sum_a pi(a) * A(a) == 0`).
    pub advantages: [f32; NUM_ACTIONS],
    /// Debiased opponent active tenpai wait probabilities `[Shimocha, Toimen, Kamicha] x 34` in `[0, 1]`.
    pub opp_wait_probs: [[f32; NUM_TILE_TOKENS]; 3],
    /// Opponent closed tile ownership probabilities `[Shimocha, Toimen, Kamicha] x 34` in `[0, 1]`.
    pub opp_owns_probs: [[f32; NUM_TILE_TOKENS]; 3],
    /// `Janri v2` hand-free scoreboard potential `v_dp_table[4]` (`[0.0; 4]` on `v1`).
    pub table_v_dp: [f32; 4],
    /// Expected scoreboard rank utility `sum_r w_r * table_v_dp[r]` (`0.0` on `v1`).
    pub table_expected_utility: f32,
    /// `Janri v2` `HL-Gauss` expected single-kyoku net point delta in `[-32000, +32000]` (`0.0` on `v1`).
    pub kyoku_delta_ev: f32,
    /// Training-only non-spoiler Oracle Critic `v_dp_oracle[4]` (when `HandsOnlyOracleObs` is evaluated).
    pub oracle_v_dp: Option<[f32; 4]>,
}

impl InferenceOutput {
    /// Greedy legal action (`argmax` over `masked_log_probs`).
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

    /// Shannon entropy `H(π) = -sum_a π(a) log π(a)` over legal actions (in nats).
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

    /// Reconstruct normalized 4-rank finish probabilities `[p_1, p_2, p_3, p_4]` from zero-sum `v_dp`.
    pub fn rank_probabilities(&self) -> [f32; 4] {
        let mut p = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (dst, &dv) in p.iter_mut().zip(self.v_dp.iter()) {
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
