//! Canonical flat-parameter registry (`ParamStore`) shared identically by `PureCpuEngine`,
//! `TorchEngine` (C++20 `libtorch`), `.safetensors` serialization, EMA, and Greedy Model Soup.

use crate::config::{ModelConfig, ModelGeneration};
use crate::graph_bias::{NUM_EVENT_CROSS_RELATIONS, NUM_EVENT_SELF_RELATIONS, NUM_GRAPH_RELATIONS};
use anyhow::{Result, bail};
use janri_obs::{
    HL_GAUSS_BINS, NUM_PUBLIC_EVENT_KINDS, TABLE_OBS_DIM, V2_EXTRA_GLOBAL_DIM,
    V2_EXTRA_SPATIAL_CHANNELS,
};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeMap;

/// Named contiguous `FP32` parameter tensor (`shape` + row-major `data`).
#[derive(Clone, Debug, PartialEq)]
pub struct ParamTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl ParamTensor {
    pub fn zeros(name: impl Into<String>, shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self {
            name: name.into(),
            shape,
            data: vec![0.0; numel],
        }
    }

    pub fn ones(name: impl Into<String>, shape: Vec<usize>) -> Self {
        let numel: usize = shape.iter().product();
        Self {
            name: name.into(),
            shape,
            data: vec![1.0; numel],
        }
    }

    pub fn constant(name: impl Into<String>, shape: Vec<usize>, val: f32) -> Self {
        let numel: usize = shape.iter().product();
        Self {
            name: name.into(),
            shape,
            data: vec![val; numel],
        }
    }

    pub fn xavier(name: impl Into<String>, shape: Vec<usize>, rng: &mut ChaCha8Rng) -> Self {
        let numel: usize = shape.iter().product();
        let fan_in = if shape.len() >= 2 { shape[1] } else { shape[0] } as f32;
        let fan_out = shape[0] as f32;
        let bound = (6.0 / (fan_in + fan_out)).sqrt();
        let mut data = Vec::with_capacity(numel);
        for _ in 0..numel {
            data.push(rng.random_range(-bound..bound));
        }
        Self {
            name: name.into(),
            shape,
            data,
        }
    }
}

/// Complete ordered parameter store for `Janri v1` or `Janri v2`.
#[derive(Clone, Debug)]
pub struct JanriWeights {
    pub config: ModelConfig,
    /// Ordered list of parameters (deterministic canonical order for C++ FFI & optimizer groups).
    pub tensors: Vec<ParamTensor>,
    name_to_idx: BTreeMap<String, usize>,
}

/// Optimizer parameter group classification for LLRD (`0.88^d`), `v2` side-branch wakeup, and selective weight decay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamGroupKind {
    /// InputStem (`depth_from_top = num_layers + 1`).
    Stem,
    /// Backbone layer `l in 0..num_layers` (`depth_from_top = num_layers - l`).
    BackboneBlock { layer_idx: usize },
    /// Final backbone norm & `MultiQueryPool(1024D)` (`depth_from_top = 0`).
    Pool,
    /// PolicyHead (`discard`, `kan_select`, `aka`, `special`).
    PolicyHead,
    /// Newly initialized `Janri v2` side-branches (`v2.extra_stem`, `v2.event_enc`, `v2.cond`, `v2.act_eq`)
    /// receiving decoupled higher learning rate (`3.5x` `lr_top_backbone`, exempted from `0.88^13` LLRD suppression).
    V2SideBranch,
    /// Critic / Auxiliary heads (`ValueHead`, `AdvHead`, `AuxHiddenHead`, `v2.table_value`, `v2.hl_gauss`, `v2.oracle_critic`).
    CriticOrAuxHead,
}

impl JanriWeights {
    /// Initialize a fresh `Janri v1` or `Janri v2` parameter set deterministically from `seed`.
    /// Note: For `ModelGeneration::V2`, all `v2.*` residual outputs and `AdaRMSNorm` projections are
    /// **strictly zero-initialized**, guaranteeing zero-loss equivalence to `v1` at step 0!
    pub fn init(config: ModelConfig, seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut tensors = Vec::with_capacity(320);

        let d = config.d_model;
        let h = config.num_heads;
        let hd = config.head_dim();
        let ffn = config.ffn_dim;
        let q_cnt = config.num_pool_queries;
        let pv = config.pool_value_dim;
        let p_dim = config.pool_dim;
        let ls = config.layer_scale_init;

        // ---- 1. InputStem ----
        tensors.push(ParamTensor::xavier(
            "stem.tile_proj.weight",
            vec![d, config.c_pub()],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("stem.tile_proj.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "stem.tile_role_emb",
            vec![16, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::ones("stem.tile_norm.weight", vec![d]));
        tensors.push(ParamTensor::xavier(
            "stem.global_fc1.weight",
            vec![d, config.d_glob()],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("stem.global_fc1.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "stem.global_fc2.weight",
            vec![d, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("stem.global_fc2.bias", vec![d]));
        tensors.push(ParamTensor::ones("stem.global_norm.weight", vec![d]));

        // ---- 2. 12 Backbone Blocks ----
        for l in 0..config.num_layers {
            let pfx = format!("blocks.{l}");
            // Sublayer A: SuitCleanConv(k=5) + HonorMixer + GlobalGate
            tensors.push(ParamTensor::ones(
                format!("{pfx}.conv_norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.conv.dw_weight"),
                vec![d, 5],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.conv.honor_weight"),
                vec![7, 7],
                &mut rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.conv.honor_scale"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.conv.global_gate.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.conv.global_gate.bias"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.conv.pw_proj.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::constant(format!("{pfx}.ls_conv"), vec![d], ls));

            // Sublayer B: 35x35 QK-RMSNorm Tile-Graph Attention
            tensors.push(ParamTensor::ones(
                format!("{pfx}.attn_norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.attn.q_proj.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.attn.k_proj.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.attn.v_proj.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.attn.o_proj.weight"),
                vec![d, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.attn.q_norm.weight"),
                vec![hd],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.attn.k_norm.weight"),
                vec![hd],
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.attn.rel_bias"),
                vec![h, NUM_GRAPH_RELATIONS],
            ));
            tensors.push(ParamTensor::constant(format!("{pfx}.ls_attn"), vec![d], ls));

            // Sublayer C: SwiGLU FFN
            tensors.push(ParamTensor::ones(format!("{pfx}.ffn_norm.weight"), vec![d]));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.ffn.w_gate.weight"),
                vec![ffn, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.ffn.w_up.weight"),
                vec![ffn, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.ffn.w_down.weight"),
                vec![d, ffn],
                &mut rng,
            ));
            tensors.push(ParamTensor::constant(format!("{pfx}.ls_ffn"), vec![d], ls));
        }

        // ---- 3. Final Norm & MultiQueryPool (1024D) ----
        tensors.push(ParamTensor::ones("final_norm.weight", vec![d]));
        tensors.push(ParamTensor::xavier(
            "pool.queries",
            vec![q_cnt, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::xavier(
            "pool.k_proj.weight",
            vec![d, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::xavier(
            "pool.v_proj.weight",
            vec![pv, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::xavier(
            "pool.out_proj.weight",
            vec![p_dim, q_cnt * pv + d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("pool.out_proj.bias", vec![p_dim]));
        tensors.push(ParamTensor::ones("pool.out_norm.weight", vec![p_dim]));

        // ---- 4. Janri v1 Four Heads (incl. dedicated `kan_select_head`) ----
        let mid_p = (d / 2).max(32);
        let mid_aka = (d / 4).max(16);
        let mid_sp = (p_dim / 4).max(64);

        // 4a. PolicyHead
        tensors.push(ParamTensor::xavier(
            "policy.ctx_proj.weight",
            vec![d, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.ctx_proj.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "policy.discard_fc1.weight",
            vec![mid_p, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.discard_fc1.bias", vec![mid_p]));
        tensors.push(ParamTensor::xavier(
            "policy.discard_fc2.weight",
            vec![1, mid_p],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.discard_fc2.bias", vec![1]));

        // Dedicated `KanSelect` projection branch (`0..=33` when `at_kan_select == true`)
        tensors.push(ParamTensor::xavier(
            "policy.kan_select_fc1.weight",
            vec![mid_p, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros(
            "policy.kan_select_fc1.bias",
            vec![mid_p],
        ));
        tensors.push(ParamTensor::xavier(
            "policy.kan_select_fc2.weight",
            vec![1, mid_p],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.kan_select_fc2.bias", vec![1]));

        // Red-five aka residual (`34..=36`)
        tensors.push(ParamTensor::xavier(
            "policy.aka_fc1.weight",
            vec![mid_aka, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.aka_fc1.bias", vec![mid_aka]));
        tensors.push(ParamTensor::zeros(
            "policy.aka_fc2.weight",
            vec![1, mid_aka],
        ));
        tensors.push(ParamTensor::zeros("policy.aka_fc2.bias", vec![1]));

        // Non-discard actions (`37..=45`, 9 slots)
        tensors.push(ParamTensor::xavier(
            "policy.special_fc1.weight",
            vec![mid_sp, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.special_fc1.bias", vec![mid_sp]));
        tensors.push(ParamTensor::xavier(
            "policy.special_fc2.weight",
            vec![9, mid_sp],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("policy.special_fc2.bias", vec![9]));

        // 4b. Zero-sum Mean-Centered ValueHead (`v_dp[4] = raw - mean(raw)`)
        tensors.push(ParamTensor::xavier(
            "value.fc1.weight",
            vec![mid_sp, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("value.fc1.bias", vec![mid_sp]));
        tensors.push(ParamTensor::xavier(
            "value.fc2.weight",
            vec![4, mid_sp],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("value.fc2.bias", vec![4]));

        // 4c. Policy-Centered & Empirical-Bayes Shrunk AdvHead
        tensors.push(ParamTensor::xavier(
            "adv.ctx_proj.weight",
            vec![d, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("adv.ctx_proj.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "adv.tile_fc1.weight",
            vec![mid_p, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("adv.tile_fc1.bias", vec![mid_p]));
        tensors.push(ParamTensor::zeros("adv.tile_fc2.weight", vec![1, mid_p]));
        tensors.push(ParamTensor::zeros("adv.tile_fc2.bias", vec![1]));
        tensors.push(ParamTensor::zeros("adv.aka_bias", vec![3]));
        tensors.push(ParamTensor::xavier(
            "adv.special_fc1.weight",
            vec![mid_sp, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("adv.special_fc1.bias", vec![mid_sp]));
        tensors.push(ParamTensor::zeros(
            "adv.special_fc2.weight",
            vec![9, mid_sp],
        ));
        tensors.push(ParamTensor::zeros("adv.special_fc2.bias", vec![9]));

        // 4d. Debiased AuxHiddenHead (`[3, 34]` wait logits + `[3, 34]` own logits = 6 channels per tile)
        tensors.push(ParamTensor::xavier(
            "aux.ctx_proj.weight",
            vec![d, p_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("aux.ctx_proj.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "aux.fc1.weight",
            vec![mid_p, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("aux.fc1.bias", vec![mid_p]));
        tensors.push(ParamTensor::xavier(
            "aux.fc2.weight",
            vec![6, mid_p],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("aux.fc2.bias", vec![6]));

        // ---- 5. Janri v2 Zero-Init Extensions ----
        if config.generation == ModelGeneration::V2 {
            Self::append_v2_extensions(&config, &mut tensors, &mut rng);
        }

        Self::from_tensors(config, tensors).expect("canonical init tensors are unique")
    }

    fn append_v2_extensions(
        config: &ModelConfig,
        tensors: &mut Vec<ParamTensor>,
        rng: &mut ChaCha8Rng,
    ) {
        let d = config.d_model;
        let h = config.num_heads;
        let hd = config.head_dim();
        let p_dim = config.pool_dim;
        let cd = config.cond_dim;
        let mid_eq = (d / 2).max(32);
        let mid_sp = (p_dim / 4).max(64);
        let ed = config.event_dim;
        let eh = config.num_event_heads;
        let ehd = config.event_head_dim();
        let effn = config.event_ffn_dim;
        let ls = config.layer_scale_init;

        // 5a. Zero-Init AdaRMSNorm Δw Conditioning (`[Δw(4), ||Δw||_1(1)] = 5D -> cond_dim`)
        tensors.push(ParamTensor::xavier("v2.cond.fc1.weight", vec![cd, 5], rng));
        // Zero bias + zero output weights => exact 0 modulation at step 0 AND whenever Δw == 0!
        for l in 0..config.num_layers {
            // 3 norms per block (conv_norm, attn_norm, ffn_norm): each `[gamma(d), beta(d)] = 2*d`
            tensors.push(ParamTensor::zeros(
                format!("v2.cond.blocks.{l}.gamma_beta.weight"),
                vec![6 * d, cd],
            ));
        }
        tensors.push(ParamTensor::zeros(
            "v2.cond.final_and_pool.weight",
            vec![2 * d + 2 * p_dim, cd],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.cond.value_residual.weight",
            vec![4, cd],
        ));

        // 5b. Full Action-Space (`0..=45`) Equivariant Residual Scorer for `37..=45`
        tensors.push(ParamTensor::xavier(
            "v2.act_eq.chi_fc1.weight",
            vec![mid_eq, 3 * d],
            rng,
        ));
        tensors.push(ParamTensor::zeros("v2.act_eq.chi_fc1.bias", vec![mid_eq]));
        tensors.push(ParamTensor::zeros(
            "v2.act_eq.chi_fc2.weight",
            vec![1, mid_eq],
        ));
        tensors.push(ParamTensor::zeros("v2.act_eq.chi_fc2.bias", vec![1]));

        tensors.push(ParamTensor::xavier(
            "v2.act_eq.other_fc1.weight",
            vec![mid_eq, 2 * d],
            rng,
        ));
        tensors.push(ParamTensor::zeros("v2.act_eq.other_fc1.bias", vec![mid_eq]));
        tensors.push(ParamTensor::zeros(
            "v2.act_eq.other_fc2.weight",
            vec![6, mid_eq],
        ));
        tensors.push(ParamTensor::zeros("v2.act_eq.other_fc2.bias", vec![6]));

        // 5c. Zero-Init Extended Tactical Stem `V2ExtraStem` (`[24, 34]` spatial + `[32]` global + `12D` opponent profile)
        tensors.push(ParamTensor::xavier(
            "v2.extra_stem.tile_fc1.weight",
            vec![mid_eq, V2_EXTRA_SPATIAL_CHANNELS],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.extra_stem.tile_fc1.bias",
            vec![mid_eq],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.extra_stem.tile_fc2.weight",
            vec![d, mid_eq],
        ));
        tensors.push(ParamTensor::xavier(
            "v2.extra_stem.glob_fc1.weight",
            vec![mid_eq, V2_EXTRA_GLOBAL_DIM],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.extra_stem.glob_fc1.bias",
            vec![mid_eq],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.extra_stem.glob_fc2.weight",
            vec![d, mid_eq],
        ));

        // 5d. `128`-Step Causal Public Event Stream Encoder (`d_event = 192`, 2 layers) + Zero-Init Gated Cross-Attention
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.actor_kind_emb",
            vec![4 * NUM_PUBLIC_EVENT_KINDS, ed],
            rng,
        ));
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.role_emb",
            vec![16, ed],
            rng,
        ));
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.aka_turn_emb",
            vec![32, ed],
            rng,
        ));
        tensors.push(ParamTensor::ones("v2.event_enc.in_norm.weight", vec![ed]));

        for el in 0..config.num_event_layers {
            let pfx = format!("v2.event_enc.layers.{el}");
            tensors.push(ParamTensor::ones(
                format!("{pfx}.attn_norm.weight"),
                vec![ed],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.q_proj.weight"),
                vec![ed, ed],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.k_proj.weight"),
                vec![ed, ed],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.v_proj.weight"),
                vec![ed, ed],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.o_proj.weight"),
                vec![ed, ed],
                rng,
            ));
            tensors.push(ParamTensor::ones(format!("{pfx}.q_norm.weight"), vec![ehd]));
            tensors.push(ParamTensor::ones(format!("{pfx}.k_norm.weight"), vec![ehd]));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.rel_bias"),
                vec![eh, NUM_EVENT_SELF_RELATIONS],
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.same_actor_bias"),
                vec![eh],
            ));
            tensors.push(ParamTensor::constant(
                format!("{pfx}.ls_attn"),
                vec![ed],
                ls,
            ));

            tensors.push(ParamTensor::ones(
                format!("{pfx}.ffn_norm.weight"),
                vec![ed],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.w_gate.weight"),
                vec![effn, ed],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.w_up.weight"),
                vec![effn, ed],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.w_down.weight"),
                vec![ed, effn],
                rng,
            ));
            tensors.push(ParamTensor::constant(format!("{pfx}.ls_ffn"), vec![ed], ls));
        }

        tensors.push(ParamTensor::ones(
            "v2.event_enc.final_norm.weight",
            vec![ed],
        ));
        tensors.push(ParamTensor::ones(
            "v2.event_enc.cross_q_norm_in.weight",
            vec![d],
        ));
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.cross_q_proj.weight",
            vec![d, d],
            rng,
        ));
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.cross_k_proj.weight",
            vec![d, ed],
            rng,
        ));
        tensors.push(ParamTensor::xavier(
            "v2.event_enc.cross_v_proj.weight",
            vec![d, ed],
            rng,
        ));
        tensors.push(ParamTensor::ones("v2.event_enc.cross_qn.weight", vec![hd]));
        tensors.push(ParamTensor::ones("v2.event_enc.cross_kn.weight", vec![hd]));
        tensors.push(ParamTensor::zeros(
            "v2.event_enc.cross_rel_bias",
            vec![h, NUM_EVENT_CROSS_RELATIONS],
        ));
        // Zero-initialized cross-attention output projection guarantees exact step-0 identity with `v1`!
        tensors.push(ParamTensor::zeros(
            "v2.event_enc.cross_out.weight",
            vec![d, d],
        ));

        // 5e. Hand-Free Scoreboard Potential `TableValueHead` (`V_table(table_obs[48], e_cond) -> table_v_dp[4]`)
        tensors.push(ParamTensor::xavier(
            "v2.table_value.fc1.weight",
            vec![mid_eq, TABLE_OBS_DIM + cd],
            rng,
        ));
        tensors.push(ParamTensor::zeros("v2.table_value.fc1.bias", vec![mid_eq]));
        tensors.push(ParamTensor::ones(
            "v2.table_value.norm1.weight",
            vec![mid_eq],
        ));
        tensors.push(ParamTensor::xavier(
            "v2.table_value.fc2.weight",
            vec![mid_eq, mid_eq],
            rng,
        ));
        tensors.push(ParamTensor::zeros("v2.table_value.fc2.bias", vec![mid_eq]));
        tensors.push(ParamTensor::zeros(
            "v2.table_value.fc3.weight",
            vec![4, mid_eq],
        ));
        tensors.push(ParamTensor::zeros("v2.table_value.fc3.bias", vec![4]));

        // 5f. `HL-Gauss` 51-Bin Single-Kyoku Net Point Delta Categorical Auxiliary Head (`[-32000, +32000]`)
        tensors.push(ParamTensor::xavier(
            "v2.hl_gauss.fc1.weight",
            vec![mid_sp, p_dim],
            rng,
        ));
        tensors.push(ParamTensor::zeros("v2.hl_gauss.fc1.bias", vec![mid_sp]));
        tensors.push(ParamTensor::zeros(
            "v2.hl_gauss.fc2.weight",
            vec![HL_GAUSS_BINS, mid_sp],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.hl_gauss.fc2.bias",
            vec![HL_GAUSS_BINS],
        ));

        // 5g. Independent Wall-Free Residual Oracle Critic (`HandsOnlyOracleObs` -> `v_dp_oracle[4]` + `ora_hl_gauss[51]`)
        if config.has_oracle_critic {
            Self::append_v2_oracle_critic(config, tensors, rng);
        }
    }

    fn append_v2_oracle_critic(
        config: &ModelConfig,
        tensors: &mut Vec<ParamTensor>,
        rng: &mut ChaCha8Rng,
    ) {
        let d = config.d_model;
        let cd = config.cond_dim;
        let od = config.oracle_dim;
        tensors.push(ParamTensor::xavier(
            "v2.oracle_critic.tile_proj.weight",
            vec![od, config.c_ora()],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.tile_proj.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "v2.oracle_critic.glob_proj.weight",
            vec![od, config.d_ora()],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.glob_proj.bias",
            vec![od],
        ));
        // Fuse detached public token representation `[35, d]` with oracle `[35, od]` + `cond_dim`
        tensors.push(ParamTensor::xavier(
            "v2.oracle_critic.fuse_fc1.weight",
            vec![od, d + od],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.fuse_fc1.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::ones(
            "v2.oracle_critic.fuse_norm.weight",
            vec![od],
        ));
        // Lightweight pooling across 35 fused tokens + global + cond -> zero-init residual `v_dp_oracle`
        tensors.push(ParamTensor::xavier(
            "v2.oracle_critic.head_fc1.weight",
            vec![od, 2 * od + cd],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.head_fc1.bias",
            vec![od],
        ));
        // Zero-initialized output projection so step-0 `V_oracle == V_public` with zero cold-start shock!
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.head_fc2.weight",
            vec![4, od],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.head_fc2.bias",
            vec![4],
        ));
        // Oracle-side `HL-Gauss` 51-bin single-kyoku net point delta head (stripped automatically on deployment!)
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.hlg_fc2.weight",
            vec![HL_GAUSS_BINS, od],
        ));
        tensors.push(ParamTensor::zeros(
            "v2.oracle_critic.hlg_fc2.bias",
            vec![HL_GAUSS_BINS],
        ));
    }

    pub fn from_tensors(config: ModelConfig, tensors: Vec<ParamTensor>) -> Result<Self> {
        let mut name_to_idx = BTreeMap::new();
        for (idx, t) in tensors.iter().enumerate() {
            if name_to_idx.insert(t.name.clone(), idx).is_some() {
                bail!("duplicate parameter tensor '{}'", t.name);
            }
        }
        Ok(Self {
            config,
            tensors,
            name_to_idx,
        })
    }

    /// Upgrade a trained `Janri v1` weight set into a `Janri v2` weight set with **zero-loss warm-start**!
    pub fn upgrade_v1_to_v2(v1: &Self, seed: u64, with_oracle_critic: bool) -> Result<Self> {
        if v1.config.generation != ModelGeneration::V1 {
            bail!("source weights are already {:?}", v1.config.generation);
        }
        let mut v2_cfg = v1.config.clone();
        v2_cfg.generation = ModelGeneration::V2;
        v2_cfg.has_oracle_critic = with_oracle_critic;

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut tensors = v1.tensors.clone();
        Self::append_v2_extensions(&v2_cfg, &mut tensors, &mut rng);
        Self::from_tensors(v2_cfg, tensors)
    }

    /// Return a cloned weight set with `v2.oracle_critic.*` stripped for zero-overhead deployment export.
    pub fn strip_oracle_critic(&self) -> Self {
        let mut cfg = self.config.clone();
        cfg.has_oracle_critic = false;
        let tensors: Vec<ParamTensor> = self
            .tensors
            .iter()
            .filter(|t| !t.name.starts_with("v2.oracle_critic."))
            .cloned()
            .collect();
        Self::from_tensors(cfg, tensors).expect("filtered unique tensors")
    }

    /// Ensure a `Janri v2` checkpoint carries its zero-initialized residual `v2.oracle_critic.*` head
    /// (allowing seamless training resumption even from a deployment-stripped `v2` `.safetensors` file).
    /// Returns `true` if the `OracleCritic` head was newly attached.
    pub fn ensure_oracle_critic(&mut self, seed: u64) -> bool {
        if self.config.generation != ModelGeneration::V2 || self.config.has_oracle_critic {
            return false;
        }
        self.config.has_oracle_critic = true;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let base_idx = self.tensors.len();
        Self::append_v2_oracle_critic(&self.config, &mut self.tensors, &mut rng);
        for (offset, pt) in self.tensors[base_idx..].iter().enumerate() {
            self.name_to_idx.insert(pt.name.clone(), base_idx + offset);
        }
        true
    }

    #[inline]
    pub fn get(&self, name: &str) -> Option<&ParamTensor> {
        self.name_to_idx.get(name).map(|&i| &self.tensors[i])
    }

    #[inline]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut ParamTensor> {
        self.name_to_idx
            .get(name)
            .copied()
            .map(|i| &mut self.tensors[i])
    }

    #[inline]
    pub fn total_parameters(&self) -> usize {
        self.tensors.iter().map(|t| t.data.len()).sum()
    }

    /// Exponential Moving Average (`shadow <- decay * shadow + (1 - decay) * live`).
    pub fn update_ema_from(&mut self, live: &Self, decay: f32) -> Result<()> {
        if self.tensors.len() != live.tensors.len() {
            bail!("EMA parameter count mismatch");
        }
        let one_minus = 1.0 - decay;
        for (dst, src) in self.tensors.iter_mut().zip(live.tensors.iter()) {
            if dst.data.len() != src.data.len() {
                bail!("EMA tensor shape mismatch on '{}'", dst.name);
            }
            for (d, &s) in dst.data.iter_mut().zip(src.data.iter()) {
                *d = *d * decay + s * one_minus;
            }
        }
        Ok(())
    }

    /// Uniform average across `K` isomorphic checkpoints (used by Greedy Model Soup!).
    /// Automatically strips `v2.oracle_critic.*` if any input checkpoint was saved in deployment-stripped form.
    pub fn average_soup(candidates: &[&Self]) -> Result<Self> {
        if candidates.is_empty() {
            bail!("cannot average empty checkpoint list");
        }
        let strip_any = candidates.iter().any(|c| !c.config.has_oracle_critic)
            && candidates.iter().any(|c| c.config.has_oracle_critic);
        let normalized: Vec<std::borrow::Cow<'_, Self>> = candidates
            .iter()
            .map(|&c| {
                if strip_any && c.config.has_oracle_critic {
                    std::borrow::Cow::Owned(c.strip_oracle_critic())
                } else {
                    std::borrow::Cow::Borrowed(c)
                }
            })
            .collect();

        let mut out = normalized[0].as_ref().clone();
        let n = normalized.len() as f32;
        for t in &mut out.tensors {
            t.data.fill(0.0);
        }
        for cand in &normalized {
            if cand.tensors.len() != out.tensors.len() {
                bail!("Model Soup checkpoint tensor count mismatch");
            }
            for (dst, src) in out.tensors.iter_mut().zip(cand.tensors.iter()) {
                if dst.data.len() != src.data.len() {
                    bail!("Model Soup tensor shape mismatch on '{}'", dst.name);
                }
                for (d, &s) in dst.data.iter_mut().zip(src.data.iter()) {
                    *d += s;
                }
            }
        }
        for t in &mut out.tensors {
            for d in &mut t.data {
                *d /= n;
            }
        }
        Ok(out)
    }

    /// Classify a parameter tensor for LLRD (`0.88^d`), `v2` side-branch `3.5x` wakeup, and selective 2D weight decay.
    pub fn classify_param(name: &str, shape: &[usize]) -> (ParamGroupKind, bool) {
        let is_zero_init_gate = (name.starts_with("v2.cond.") && name != "v2.cond.fc1.weight")
            || name == "v2.extra_stem.tile_fc2.weight"
            || name == "v2.extra_stem.glob_fc2.weight"
            || name == "v2.event_enc.cross_out.weight"
            || name == "v2.act_eq.chi_fc2.weight"
            || name == "v2.act_eq.other_fc2.weight";
        let is_2d_matrix = shape.len() >= 2
            && !name.contains("norm")
            && !name.ends_with("rel_bias")
            && !name.ends_with("_emb")
            && !name.ends_with("queries")
            && !is_zero_init_gate;

        let kind = if name.starts_with("stem.") {
            ParamGroupKind::Stem
        } else if let Some(rest) = name.strip_prefix("blocks.") {
            let layer_idx = rest
                .split('.')
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            ParamGroupKind::BackboneBlock { layer_idx }
        } else if name.starts_with("final_norm.") || name.starts_with("pool.") {
            ParamGroupKind::Pool
        } else if name == "v2.cond.value_residual.weight"
            || name.starts_with("v2.table_value.")
            || name.starts_with("v2.hl_gauss.")
            || name.starts_with("v2.oracle_critic.")
        {
            ParamGroupKind::CriticOrAuxHead
        } else if name.starts_with("v2.extra_stem.")
            || name.starts_with("v2.event_enc.")
            || name.starts_with("v2.act_eq.")
            || name.starts_with("v2.cond.")
        {
            ParamGroupKind::V2SideBranch
        } else if name.starts_with("policy.") {
            ParamGroupKind::PolicyHead
        } else {
            ParamGroupKind::CriticOrAuxHead
        };

        (kind, is_2d_matrix)
    }
}
