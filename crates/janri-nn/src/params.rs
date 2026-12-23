//! Canonical flat-parameter registry (`ParamStore`) shared identically by `PureCpuEngine`,
//! `TorchEngine` (C++20 `libtorch`), `.safetensors` serialization, EMA, and Greedy Model Soup.

use crate::config::{ModelConfig, ModelGeneration, V2_ENDING_CLASSES};
use crate::graph_bias::{NUM_GRAPH_RELATIONS, NUM_V2_KEY_ROLES, NUM_V2_SPATIAL_RELATIONS};
use anyhow::{Result, bail};
use janri_core::{V2_GLOBAL_ACTIONS, V2_TILE_FAMILIES};
use janri_obs::{TABLE_OBS_DIM, V2_CELL_VOCAB, V2_CONT_DIM, V2_ORACLE_SPATIAL_CHANNELS};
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

    /// Variance-`1 / d_model` uniform discrete token embedding initialization (`U[-sqrt(3 / d), +sqrt(3 / d)]`),
    /// independent of `vocab_size` so discrete entity embeddings match `1 / sqrt(d_model)` scale before `in_norm`.
    pub fn embed_uniform(name: impl Into<String>, shape: Vec<usize>, rng: &mut ChaCha8Rng) -> Self {
        let numel: usize = shape.iter().product();
        let d = shape
            .get(1)
            .copied()
            .unwrap_or_else(|| shape.first().copied().unwrap_or(1))
            .max(1) as f32;
        let bound = (3.0 / d).sqrt();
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

/// Optimizer parameter group classification for LLRD (`0.88^d`), Actor freezing, and selective weight decay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamGroupKind {
    /// InputStem (`depth_from_top = num_layers + 1`).
    Stem,
    /// Backbone layer `l in 0..num_layers` (`depth_from_top = num_layers - l`).
    BackboneBlock { layer_idx: usize },
    /// Final backbone norm & `MultiQueryPool(1024D)` (`depth_from_top = 0`).
    Pool,
    /// PolicyHead (`policy.*` on `v1`, `ftt.readout.*` on `v2`).
    PolicyHead,
    /// Critic / Auxiliary heads (`ValueHead`, `AdvHead`, `AuxHiddenHead`, `ftt.pub_value`, `ftt.aux`, `ftt.table_value`, `ftt.q_oracle`).
    CriticOrAuxHead,
}

/// Specification for a parameter updated by the `Muon` orthogonalized momentum optimizer
/// (**strictly restricted** to internal 2D matrices inside FTT backbone blocks!).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuonParamKind {
    /// Single 2D matrix `[d_out, d_in]` orthogonalized as a whole (`output`, `up`, `down`).
    SingleMatrix,
    /// Fused `QKV` projection `[q_dim + k_dim + v_dim, d_in]` whose `Q`, `K`, and `V` slices
    /// MUST be orthogonalized independently via 5-step Newton-Schulz!
    QkvChunks {
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
    },
}

impl JanriWeights {
    /// Initialize a fresh `Janri v1` or `Janri v2` (`FTT`) parameter set deterministically from `seed`.
    pub fn init(config: ModelConfig, seed: u64) -> Self {
        if config.generation == ModelGeneration::V2 {
            return Self::init_ftt_v2(config, seed);
        }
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

        Self::from_tensors(config, tensors).expect("canonical init tensors are unique")
    }

    /// Initialize full-blooded `Janri v2` (`v2_arch_version = 2`): `$S_3$`-equivariant `L`-layer 6-sublayer
    /// Field-Time Transformer (`FTT`), `684` atomic action readout, detached `AuxHidden` & `pub_value`,
    /// scoreboard `TableValueHead`, and optional strippable independent 6-layer whole-table Dueling `Q_oracle`.
    fn init_ftt_v2(mut config: ModelConfig, seed: u64) -> Self {
        config.generation = ModelGeneration::V2;
        config.is_ftt_v2 = true;
        config.v2_arch_version = 2;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut tensors = Vec::with_capacity(320);

        let d = config.d_model;
        let h_s = config.num_heads;
        let hd_s = config.head_dim();
        let s_dim = h_s * hd_s;
        let ffn = config.ffn_dim;
        let t_hd = config.temporal_head_dim();
        let t_q = config.temporal_q_dim();
        let t_kv = config.temporal_kv_dim();
        let cd = config.cond_dim;
        let mid_d = (d / 2).max(32);

        // ---- 1. $S_3$-Equivariant Entity Stem & AdaRMSNorm(Δw) Conditioning ----
        tensors.push(ParamTensor::embed_uniform(
            "ftt.embed.cell",
            vec![V2_CELL_VOCAB, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::embed_uniform(
            "ftt.embed.key",
            vec![NUM_V2_KEY_ROLES, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.embed.cont_tile.weight",
            vec![d, V2_CONT_DIM],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_tile.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "ftt.embed.cont_seat.weight",
            vec![d, V2_CONT_DIM],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_seat.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "ftt.embed.cont_reg.weight",
            vec![d, V2_CONT_DIM],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_reg.bias", vec![d]));
        tensors.push(ParamTensor::ones("ftt.embed.in_norm.weight", vec![d]));

        // Multi-ruleset Δw conditioning (`[Δw(4), ||Δw||_1(1)] = 5D -> cond_dim`)
        tensors.push(ParamTensor::xavier(
            "ftt.cond.fc1.weight",
            vec![cd, 5],
            &mut rng,
        ));

        // ---- 2. L Symmetric 6-Sublayer FTT Blocks ----
        for l in 0..config.num_layers {
            let pfx = format!("ftt.blocks.{l}");
            // Zero-init AdaRMSNorm(Δw) modulation for all 6 sublayers (`6 * 2 * D = 12 * D`)
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.cond_gb.weight"),
                vec![12 * d, cd],
            ));

            // 2a. pre_spatial MHA (`8 x 64`, QK-RMSNorm + 70-bucket $S_3$-invariant 39x39 rel_bias)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.pre_spatial.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.pre_spatial.qkv.weight"),
                vec![3 * s_dim, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.pre_spatial.q_norm.weight"),
                vec![hd_s],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.pre_spatial.k_norm.weight"),
                vec![hd_s],
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.pre_spatial.rel_bias"),
                vec![h_s, NUM_V2_SPATIAL_RELATIONS],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.pre_spatial.output.weight"),
                vec![d, s_dim],
                &mut rng,
            ));

            // 2b. pre_ffn (`ReLU^2`)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.pre_ffn.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.pre_ffn.up.weight"),
                vec![ffn, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.pre_ffn.down.weight"),
                vec![d, ffn],
                &mut rng,
            ));

            // 2c. temporal GQA (`Q = 6 x 64, KV = 2 x 64`, QK-RMSNorm + RoPE, W = 128)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.temporal.qkv.weight"),
                vec![t_q + 2 * t_kv, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.q_norm.weight"),
                vec![t_hd],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.k_norm.weight"),
                vec![t_hd],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.temporal.output.weight"),
                vec![d, t_q],
                &mut rng,
            ));

            // 2d. mid_ffn (`ReLU^2`)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.mid_ffn.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.mid_ffn.up.weight"),
                vec![ffn, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.mid_ffn.down.weight"),
                vec![d, ffn],
                &mut rng,
            ));

            // 2e. post_spatial MHA (`8 x 64`, QK-RMSNorm + 70-bucket $S_3$-invariant 39x39 rel_bias)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.post_spatial.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.post_spatial.qkv.weight"),
                vec![3 * s_dim, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.post_spatial.q_norm.weight"),
                vec![hd_s],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.post_spatial.k_norm.weight"),
                vec![hd_s],
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.post_spatial.rel_bias"),
                vec![h_s, NUM_V2_SPATIAL_RELATIONS],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.post_spatial.output.weight"),
                vec![d, s_dim],
                &mut rng,
            ));

            // 2f. post_ffn (`ReLU^2`)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.post_ffn.norm.weight"),
                vec![d],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.post_ffn.up.weight"),
                vec![ffn, d],
                &mut rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.post_ffn.down.weight"),
                vec![d, ffn],
                &mut rng,
            ));
        }

        // ---- 3. Final Output Norm & $S_3$-Equivariant 684-Action Actor Readout (AdamW group) ----
        tensors.push(ParamTensor::ones("ftt.output_norm.weight", vec![d]));
        tensors.push(ParamTensor::zeros(
            "ftt.output_cond_gb.weight",
            vec![2 * d, cd],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.readout.tile.weight",
            vec![V2_TILE_FAMILIES, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.readout.tile.bias",
            vec![V2_TILE_FAMILIES],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.readout.global.weight",
            vec![V2_GLOBAL_ACTIONS, d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.readout.global.bias",
            vec![V2_GLOBAL_ACTIONS],
        ));

        // ---- 4. Detached (`stop_gradient`) Public Value & AuxHidden Heads (AdamW group) ----
        tensors.push(ParamTensor::xavier(
            "ftt.pub_value.fc1.weight",
            vec![mid_d, 2 * d + cd],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.pub_value.fc1.bias", vec![mid_d]));
        tensors.push(ParamTensor::zeros(
            "ftt.pub_value.fc2.weight",
            vec![4, mid_d],
        ));
        tensors.push(ParamTensor::zeros("ftt.pub_value.fc2.bias", vec![4]));

        tensors.push(ParamTensor::xavier(
            "ftt.aux.tile_fc1.weight",
            vec![mid_d, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.aux.tile_fc1.bias", vec![mid_d]));
        tensors.push(ParamTensor::xavier(
            "ftt.aux.tile_fc2.weight",
            vec![9, mid_d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.aux.tile_fc2.bias", vec![9]));

        tensors.push(ParamTensor::xavier(
            "ftt.aux.ending_fc1.weight",
            vec![mid_d, 2 * d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.aux.ending_fc1.bias", vec![mid_d]));
        tensors.push(ParamTensor::xavier(
            "ftt.aux.ending_fc2.weight",
            vec![V2_ENDING_CLASSES, mid_d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.aux.ending_fc2.bias",
            vec![V2_ENDING_CLASSES],
        ));

        // ---- 5. Scoreboard Potential `TableValueHead` (AdamW group) ----
        tensors.push(ParamTensor::xavier(
            "ftt.table_value.fc1.weight",
            vec![mid_d, TABLE_OBS_DIM + cd],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.table_value.fc1.bias", vec![mid_d]));
        tensors.push(ParamTensor::ones(
            "ftt.table_value.norm1.weight",
            vec![mid_d],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.table_value.fc2.weight",
            vec![mid_d, mid_d],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.table_value.fc2.bias", vec![mid_d]));
        tensors.push(ParamTensor::zeros(
            "ftt.table_value.fc3.weight",
            vec![4, mid_d],
        ));
        tensors.push(ParamTensor::zeros("ftt.table_value.fc3.bias", vec![4]));

        // ---- 6. Strippable Non-Spoiler 2-Layer $S_3$-Equivariant Dueling `Q_oracle` (AdamW group) ----
        if config.has_oracle_critic {
            Self::append_ftt_q_oracle(&config, &mut tensors, &mut rng);
        }

        Self::from_tensors(config, tensors).expect("canonical FTT v2 init tensors are unique")
    }

    fn append_ftt_q_oracle(
        config: &ModelConfig,
        tensors: &mut Vec<ParamTensor>,
        rng: &mut ChaCha8Rng,
    ) {
        let cd = config.cond_dim;
        let od = config.oracle_dim;
        let oh = config.oracle_heads;
        let ohd = config.oracle_head_dim();
        let os_dim = oh * ohd;
        let ot_q = config.oracle_temporal_q_dim();
        let ot_kv = config.oracle_temporal_kv_dim();
        let offn = config.oracle_ffn_dim;

        // 1. Independent `Q_oracle` Entity Stem + Non-Spoiler 72-ch / 24-dim Fusion (before `in_norm` & `log(alpha)` rotation)
        tensors.push(ParamTensor::embed_uniform(
            "ftt.q_oracle.embed.cell",
            vec![V2_CELL_VOCAB, od],
            rng,
        ));
        tensors.push(ParamTensor::embed_uniform(
            "ftt.q_oracle.embed.key",
            vec![NUM_V2_KEY_ROLES, od],
            rng,
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.cont_tile.weight",
            vec![od, V2_CONT_DIM],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.cont_tile.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.cont_seat.weight",
            vec![od, V2_CONT_DIM],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.cont_seat.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.cont_reg.weight",
            vec![od, V2_CONT_DIM],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.cont_reg.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.ora_tile_proj.weight",
            vec![od, V2_ORACLE_SPATIAL_CHANNELS],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.ora_tile_proj.bias",
            vec![od],
        ));
        // Bias-free opponent seat projection (`24 -> OD`, masked to 0 on hero `rel = 0` and Sanma dummy `rel >= P`)
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.ora_seat_proj.weight",
            vec![od, 24],
            rng,
        ));
        tensors.push(ParamTensor::ones(
            "ftt.q_oracle.embed.in_norm.weight",
            vec![od],
        ));

        // 2. Multi-ruleset `AdaRMSNorm(Δw)` conditioning (`5 -> cd`, bias = false)
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.cond.fc1.weight",
            vec![cd, 5],
            rng,
        ));

        // 3. `oracle_layers` (6) 3-Sublayer Spatio-Temporal FTT Critic Blocks
        for ol in 0..config.oracle_layers {
            let pfx = format!("ftt.q_oracle.blocks.{ol}");
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.cond_gb.weight"),
                vec![6 * od, cd],
            ));

            tensors.push(ParamTensor::ones(
                format!("{pfx}.spatial.norm.weight"),
                vec![od],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.spatial.qkv.weight"),
                vec![3 * os_dim, od],
                rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.spatial.q_norm.weight"),
                vec![ohd],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.spatial.k_norm.weight"),
                vec![ohd],
            ));
            tensors.push(ParamTensor::zeros(
                format!("{pfx}.spatial.rel_bias"),
                vec![oh, NUM_V2_SPATIAL_RELATIONS],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.spatial.output.weight"),
                vec![od, os_dim],
                rng,
            ));

            // Causal Sliding-Window Temporal GQA (`Q = oracle_temporal_heads * ohd`, `KV = oracle_temporal_kv_heads * ohd`)
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.norm.weight"),
                vec![od],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.temporal.qkv.weight"),
                vec![ot_q + 2 * ot_kv, od],
                rng,
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.q_norm.weight"),
                vec![ohd],
            ));
            tensors.push(ParamTensor::ones(
                format!("{pfx}.temporal.k_norm.weight"),
                vec![ohd],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.temporal.output.weight"),
                vec![od, ot_q],
                rng,
            ));

            tensors.push(ParamTensor::ones(
                format!("{pfx}.ffn.norm.weight"),
                vec![od],
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.ffn.up.weight"),
                vec![offn, od],
                rng,
            ));
            tensors.push(ParamTensor::xavier(
                format!("{pfx}.ffn.down.weight"),
                vec![od, offn],
                rng,
            ));
        }

        // 4. Output Norm + Whole-Table `[4_rel, 4_rank]` State Value & `[684, 4_rel, 4_rank]` Dueling Advantage Readouts
        tensors.push(ParamTensor::ones("ftt.q_oracle.out_norm.weight", vec![od]));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.out_cond_gb.weight",
            vec![2 * od, cd],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.v_fc1.weight",
            vec![od, 2 * od + cd],
            rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.q_oracle.v_fc1.bias", vec![od]));
        tensors.push(ParamTensor::zeros("ftt.q_oracle.v_fc2.weight", vec![4, od]));
        tensors.push(ParamTensor::zeros("ftt.q_oracle.v_fc2.bias", vec![4]));

        // Zero-init raw advantage readouts (`A_raw == 0` at step 0 => exact GAE equivalence!)
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_tile.weight",
            vec![V2_TILE_FAMILIES * 16, od],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_tile.bias",
            vec![V2_TILE_FAMILIES * 16],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_global.weight",
            vec![V2_GLOBAL_ACTIONS * 16, od],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_global.bias",
            vec![V2_GLOBAL_ACTIONS * 16],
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

    /// Return a cloned weight set with training-only Oracle Critic (`ftt.q_oracle.*`)
    /// stripped for zero-overhead deployment export.
    pub fn strip_oracle_critic(&self) -> Self {
        let mut cfg = self.config.clone();
        cfg.has_oracle_critic = false;
        let tensors: Vec<ParamTensor> = self
            .tensors
            .iter()
            .filter(|t| !t.name.starts_with("ftt.q_oracle."))
            .cloned()
            .collect();
        Self::from_tensors(cfg, tensors).expect("filtered unique tensors")
    }

    /// Re-initialize the independent 6-layer `ftt.q_oracle.*` Critic onto a `v2_arch_version == 2`
    /// deployment-stripped checkpoint (`has_oracle_critic == false`).
    /// Rejects any legacy `Janri v2` checkpoint (`v2_arch_version != 2`) or corrupted partial Critic tensors.
    pub fn ensure_oracle_critic(&mut self, seed: u64) -> Result<bool> {
        if self.config.generation != ModelGeneration::V2 {
            return Ok(false);
        }
        if !self.config.is_ftt_v2 || self.config.v2_arch_version != 2 {
            bail!(
                "legacy Janri v2 weights rejected by ensure_oracle_critic (is_ftt_v2={}, v2_arch_version={}; expected v2_arch_version == 2)",
                self.config.is_ftt_v2,
                self.config.v2_arch_version
            );
        }
        let od = self.config.oracle_dim;
        if self.config.has_oracle_critic {
            let has_valid_v2_oracle = self
                .get("ftt.q_oracle.embed.ora_tile_proj.weight")
                .is_some_and(|t| t.shape == vec![od, V2_ORACLE_SPATIAL_CHANNELS])
                && self
                    .get("ftt.q_oracle.a_global.weight")
                    .is_some_and(|t| t.shape == vec![V2_GLOBAL_ACTIONS * 16, od])
                && (0..self.config.oracle_layers).all(|ol| {
                    self.name_to_idx
                        .contains_key(&format!("ftt.q_oracle.blocks.{ol}.temporal.qkv.weight"))
                });
            if !has_valid_v2_oracle {
                bail!(
                    "corrupted or legacy ftt.q_oracle.* tensors found on v2 checkpoint despite has_oracle_critic == true"
                );
            }
            return Ok(false);
        }

        if self
            .tensors
            .iter()
            .any(|pt| pt.name.starts_with("ftt.q_oracle."))
        {
            bail!(
                "unexpected residual ftt.q_oracle.* tensors on stripped checkpoint (has_oracle_critic == false)"
            );
        }

        self.config.has_oracle_critic = true;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let base_idx = self.tensors.len();
        Self::append_ftt_q_oracle(&self.config, &mut self.tensors, &mut rng);
        for (offset, pt) in self.tensors[base_idx..].iter().enumerate() {
            self.name_to_idx.insert(pt.name.clone(), base_idx + offset);
        }
        Ok(true)
    }

    /// Adapt an isomorphic 4-player `Janri v2` FTT checkpoint (`num_players == 4`, `v2_arch_version == 2`)
    /// for 3-player Sanma warm-start training (`num_players -> 3`):
    /// - Zeroes row `2` (`682: KITA`, previously unused `DUMMY`) of `ftt.readout.global.weight` (`[4, d_model]`);
    /// - Sets `ftt.readout.global.bias[2] = +2.5` so `KITA` starts with an active positive logit;
    /// - If `ftt.q_oracle.*` is present, strictly validates `ftt.q_oracle.a_global.weight` length == `64 * od`
    ///   and zeroes the `16` `[4_rel, 4_rank]` channels (`rows 32..48`) for `682: KITA`.
    ///
    /// Returns `Ok(true)` if `4P -> 3P` adaptation was performed, or `Ok(false)` if `self` is already a 3P Sanma checkpoint.
    pub fn adapt_4p_to_3p_sanma(&mut self) -> Result<bool> {
        if self.config.generation != ModelGeneration::V2 {
            bail!("3-player Sanma is only supported on Janri v2 (FTT) checkpoints");
        }
        if !self.config.is_ftt_v2 || self.config.v2_arch_version != 2 {
            bail!(
                "legacy Janri v2 checkpoint (v2_arch_version={}) rejected by adapt_4p_to_3p_sanma; expected v2_arch_version == 2",
                self.config.v2_arch_version
            );
        }
        if self.config.num_players == 3 {
            return Ok(false);
        }
        let d = self.config.d_model;
        let od = self.config.oracle_dim;

        {
            let gw = self
                .get_mut("ftt.readout.global.weight")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.readout.global.weight"))?;
            if gw.data.len() != 4 * d {
                bail!(
                    "unexpected ftt.readout.global.weight length {} (expected {})",
                    gw.data.len(),
                    4 * d
                );
            }
            gw.data[2 * d..3 * d].fill(0.0);
        }
        {
            let gb = self
                .get_mut("ftt.readout.global.bias")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.readout.global.bias"))?;
            if gb.data.len() != 4 {
                bail!(
                    "unexpected ftt.readout.global.bias length {} (expected 4)",
                    gb.data.len()
                );
            }
            gb.data[2] = 2.5;
        }
        if self.config.has_oracle_critic || self.get("ftt.q_oracle.a_global.weight").is_some() {
            let q_gw = self
                .get_mut("ftt.q_oracle.a_global.weight")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.q_oracle.a_global.weight"))?;
            if q_gw.data.len() != 64 * od {
                bail!(
                    "unexpected ftt.q_oracle.a_global.weight length {} (expected {})",
                    q_gw.data.len(),
                    64 * od
                );
            }
            q_gw.data[32 * od..48 * od].fill(0.0);

            let q_gb = self
                .get_mut("ftt.q_oracle.a_global.bias")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.q_oracle.a_global.bias"))?;
            if q_gb.data.len() != 64 {
                bail!(
                    "unexpected ftt.q_oracle.a_global.bias length {} (expected 64)",
                    q_gb.data.len()
                );
            }
            q_gb.data[32..48].fill(0.0);
        }

        // Zero `AdaRMSNorm(\Delta w)` conditioning projections across Actor & `Q_oracle` so
        // cross-mode transfer from multi-ruleset 4P VRPO starts cleanly at `\Delta w` neutrality.
        for pt in &mut self.tensors {
            if pt.name.contains(".cond_gb.")
                || pt.name.contains(".output_cond_gb.")
                || pt.name.contains(".out_cond_gb.")
            {
                pt.data.fill(0.0);
            }
        }

        self.config.num_players = 3;
        Ok(true)
    }

    /// Identify whether a parameter belongs to the `Muon` group (strictly internal 2D FTT block matrices
    /// inside `ftt.blocks.*` for Actor or `ftt.q_oracle.blocks.*` for Temporal Mini-FTT Critic)
    /// or `AdamW` (`None`: all embeddings, 1D norms/biases, conditioning/stem projections, and ALL output readout heads).
    pub fn muon_param_kind(name: &str, config: &ModelConfig) -> Option<MuonParamKind> {
        if config.generation != ModelGeneration::V2 {
            return None;
        }
        if let Some(rest) = name.strip_prefix("ftt.blocks.") {
            let (_, sub) = rest.split_once('.')?;
            return if sub == "pre_spatial.qkv.weight" || sub == "post_spatial.qkv.weight" {
                let s_dim = config.num_heads * config.head_dim();
                Some(MuonParamKind::QkvChunks {
                    q_rows: s_dim,
                    k_rows: s_dim,
                    v_rows: s_dim,
                })
            } else if sub == "temporal.qkv.weight" {
                let t_q = config.temporal_q_dim();
                let t_kv = config.temporal_kv_dim();
                Some(MuonParamKind::QkvChunks {
                    q_rows: t_q,
                    k_rows: t_kv,
                    v_rows: t_kv,
                })
            } else if matches!(
                sub,
                "pre_spatial.output.weight"
                    | "post_spatial.output.weight"
                    | "temporal.output.weight"
                    | "pre_ffn.up.weight"
                    | "pre_ffn.down.weight"
                    | "mid_ffn.up.weight"
                    | "mid_ffn.down.weight"
                    | "post_ffn.up.weight"
                    | "post_ffn.down.weight"
            ) {
                Some(MuonParamKind::SingleMatrix)
            } else {
                None
            };
        }
        if let Some(rest) = name.strip_prefix("ftt.q_oracle.blocks.") {
            let (_, sub) = rest.split_once('.')?;
            return if sub == "spatial.qkv.weight" {
                let os_dim = config.oracle_heads * config.oracle_head_dim();
                Some(MuonParamKind::QkvChunks {
                    q_rows: os_dim,
                    k_rows: os_dim,
                    v_rows: os_dim,
                })
            } else if sub == "temporal.qkv.weight" {
                let ot_q = config.oracle_temporal_q_dim();
                let ot_kv = config.oracle_temporal_kv_dim();
                Some(MuonParamKind::QkvChunks {
                    q_rows: ot_q,
                    k_rows: ot_kv,
                    v_rows: ot_kv,
                })
            } else if matches!(
                sub,
                "spatial.output.weight"
                    | "temporal.output.weight"
                    | "ffn.up.weight"
                    | "ffn.down.weight"
            ) {
                Some(MuonParamKind::SingleMatrix)
            } else {
                None
            };
        }
        None
    }

    #[inline]
    pub fn is_v2_actor_param(name: &str) -> bool {
        !name.starts_with("ftt.q_oracle.")
            && !name.starts_with("ftt.table_value.")
            && !name.starts_with("ftt.pub_value.")
            && !name.starts_with("ftt.aux.")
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
            if cand.config.num_players != out.config.num_players {
                bail!(
                    "Model Soup player-count mismatch ({}-player vs {}-player)",
                    cand.config.num_players,
                    out.config.num_players
                );
            }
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

    /// Classify a parameter tensor for LLRD (`0.88^d`), Actor freezing, and selective 2D weight decay.
    pub fn classify_param(name: &str, shape: &[usize]) -> (ParamGroupKind, bool) {
        let is_zero_init_gate = name.ends_with("cond_gb.weight");
        let is_2d_matrix = shape.len() >= 2
            && !name.contains("norm")
            && !name.ends_with("rel_bias")
            && !name.ends_with("_emb")
            && name != "ftt.embed.cell"
            && name != "ftt.embed.key"
            && name != "ftt.q_oracle.embed.cell"
            && name != "ftt.q_oracle.embed.key"
            && !name.ends_with("queries")
            && !is_zero_init_gate;

        let kind = if name.starts_with("stem.")
            || name.starts_with("ftt.embed.")
            || name.starts_with("ftt.cond.")
        {
            ParamGroupKind::Stem
        } else if let Some(rest) = name
            .strip_prefix("blocks.")
            .or_else(|| name.strip_prefix("ftt.blocks."))
        {
            let layer_idx = rest
                .split('.')
                .next()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            ParamGroupKind::BackboneBlock { layer_idx }
        } else if name.starts_with("final_norm.")
            || name.starts_with("pool.")
            || name.starts_with("ftt.output_")
        {
            ParamGroupKind::Pool
        } else if name.starts_with("ftt.pub_value.")
            || name.starts_with("ftt.aux.")
            || name.starts_with("ftt.table_value.")
            || name.starts_with("ftt.q_oracle.")
        {
            ParamGroupKind::CriticOrAuxHead
        } else if name.starts_with("policy.") || name.starts_with("ftt.readout.") {
            ParamGroupKind::PolicyHead
        } else {
            ParamGroupKind::CriticOrAuxHead
        };

        (kind, is_2d_matrix)
    }
}
