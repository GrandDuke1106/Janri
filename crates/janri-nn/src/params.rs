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

/// Legacy `v2_arch_version = 2` continuous feature width (auto-upgraded to `V2_CONT_DIM = 24`).
pub const V2_LEGACY_CONT_DIM: usize = 16;

/// Static closed table of `87` `(dst, src)` cell-embedding clone pairs for `v2 -> v3` upgrade.
/// Strictly disjoint from `V3_CELL_ZERO_IDS`, no `src` in `dst`, and strictly excludes 4P active
/// `cat 0` kita tokens `595, 604, 613, 622`.
pub const V3_CELL_CLONE_PAIRS: &[(usize, usize)] = &[
    // 1. Rule & phase switches (5)
    (1275, 1274), // REG slot 0: North round wind <- West
    (1346, 1342), // REG slot 8: ReachDiscard <- Turn
    (1357, 1356), // REG slot 12: east_only=1 <- east_only=0
    (1358, 1359), // REG slot 13: bust_ends_game=0 <- bust_ends_game=1
    (1361, 1360), // REG slot 14: is_split_tie=1 <- is_split_tie=0
    // 2. Extreme count tails (25)
    (1293, 1292),
    (1294, 1292),
    (1295, 1292),
    (1305, 1304),
    (1306, 1304),
    (1307, 1304),
    (1308, 1304),
    (1309, 1304),
    (1310, 1304),
    (1311, 1304),
    (765, 764),
    (774, 773),
    (791, 790),
    (805, 804),
    (806, 804),
    (807, 804),
    (808, 804),
    (809, 804),
    (810, 804),
    (811, 804),
    (812, 804),
    (813, 804),
    (814, 804),
    (815, 804),
    (659, 658),
    // 3. Rare 4th-meld red-kan & tedashi[0] cat 8 (9)
    (373, 368),
    (374, 369),
    (417, 412),
    (418, 413),
    (461, 456),
    (462, 457),
    (505, 500),
    (506, 501),
    (515, 514),
    // 4. Rare called_away combinations in TILE slots 68..71 (16)
    (680, 679),
    (681, 679),
    (684, 683),
    (685, 683),
    (689, 688),
    (690, 688),
    (693, 692),
    (694, 692),
    (698, 697),
    (699, 697),
    (702, 701),
    (703, 701),
    (707, 706),
    (708, 706),
    (711, 710),
    (712, 710),
    // 5. Sanma kita_count slots 53..56 (32; strictly excludes 4P active cat 0 IDs 595, 604, 613, 622)
    (596, 595),
    (597, 595),
    (598, 595),
    (599, 595),
    (600, 595),
    (601, 595),
    (602, 595),
    (603, 595),
    (605, 604),
    (606, 604),
    (607, 604),
    (608, 604),
    (609, 604),
    (610, 604),
    (611, 604),
    (612, 604),
    (614, 613),
    (615, 613),
    (616, 613),
    (617, 613),
    (618, 613),
    (619, 613),
    (620, 613),
    (621, 613),
    (623, 622),
    (624, 622),
    (625, 622),
    (626, 622),
    (627, 622),
    (628, 622),
    (629, 622),
    (630, 622),
];

/// Static closed table of `69` structurally unreachable / post-game dead cell-embedding IDs zeroed in `v2 -> v3`.
pub const V3_CELL_ZERO_IDS: &[usize] = &[
    // TILE slots 2..17 cat 9: 11 + 19*f + 9 for f in 0..16 (16)
    20,
    39,
    58,
    77,
    96,
    115,
    134,
    153,
    172,
    191,
    210,
    229,
    248,
    267,
    286,
    305,
    // TILE slot 2 cat 18 (1)
    29,
    // SEAT slots 28..43 cat 0: 964 + 19*f for f in 0..16 (16)
    964,
    983,
    1002,
    1021,
    1040,
    1059,
    1078,
    1097,
    1116,
    1135,
    1154,
    1173,
    1192,
    1211,
    1230,
    1249,
    // SEAT slot 28 cat 18 (1)
    982,
    // TILE slots 21..36 cats 2 & 7: 331 + 11*s + {2, 7} for s in 0..16 (32)
    333,
    338,
    344,
    349,
    355,
    360,
    366,
    371,
    377,
    382,
    388,
    393,
    399,
    404,
    410,
    415,
    331 + 11 * 8 + 2,
    331 + 11 * 8 + 7,
    331 + 11 * 9 + 2,
    331 + 11 * 9 + 7,
    331 + 11 * 10 + 2,
    331 + 11 * 10 + 7,
    331 + 11 * 11 + 2,
    331 + 11 * 11 + 7,
    331 + 11 * 12 + 2,
    331 + 11 * 12 + 7,
    331 + 11 * 13 + 2,
    331 + 11 * 13 + 7,
    331 + 11 * 14 + 2,
    331 + 11 * 14 + 7,
    331 + 11 * 15 + 2,
    331 + 11 * 15 + 7,
    // won_tile cats 1, 2 & Phase::Finished (3)
    661,
    662,
    1337,
];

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
/// (**strictly restricted** to internal 2D matrices inside FTT backbone blocks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuonParamKind {
    /// Single 2D matrix `[d_out, d_in]` orthogonalized as a whole (`output`, `up`, `down`).
    SingleMatrix,
    /// Fused `QKV` projection `[q_dim + k_dim + v_dim, d_in]` whose `Q`, `K`, and `V` slices
    /// Must be orthogonalized independently via 5-step Newton-Schulz.
    QkvChunks {
        q_rows: usize,
        k_rows: usize,
        v_rows: usize,
    },
}

/// Only the 33 cell-embedding `(dst, src)` clone pairs that remain untrained in 4-player
/// multi-ruleset `v3` VRPO checkpoints yet become active in 3-player Sanma:
/// - `(1357, 1356)`: `REG` slot 12 `east_only=1 <- east_only=0` (`5%` Sanma Tonpu);
/// - 32 Sanma `kita_count` slots `53..56` (`596..=630` <- active 4P `cat 0` IDs `595, 604, 613, 622`).
///
/// Other entries in `V3_CELL_CLONE_PAIRS` (e.g. `bust_ends_game=0`, `is_split_tie=1`) are already
/// trained in 4P VRPO and must NOT be overwritten during 4P -> 3P transfer.
const SANMA_TRANSFER_CELL_CLONE_PAIRS: &[(usize, usize)] = &[
    (1357, 1356),
    (596, 595),
    (597, 595),
    (598, 595),
    (599, 595),
    (600, 595),
    (601, 595),
    (602, 595),
    (603, 595),
    (605, 604),
    (606, 604),
    (607, 604),
    (608, 604),
    (609, 604),
    (610, 604),
    (611, 604),
    (612, 604),
    (614, 613),
    (615, 613),
    (616, 613),
    (617, 613),
    (618, 613),
    (619, 613),
    (620, 613),
    (621, 613),
    (623, 622),
    (624, 622),
    (625, 622),
    (626, 622),
    (627, 622),
    (628, 622),
    (629, 622),
    (630, 622),
];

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

    /// Initialize raw legacy `v2_arch_version = 2` tensor skeleton strictly for loading
    /// old `.safetensors` checkpoints prior to `upgrade_v2_arch_v2_to_v3()`.
    pub(crate) fn init_v2_arch2_skeleton(config: ModelConfig) -> Self {
        Self::init_ftt_v2_versioned(config, 0, 2)
    }

    /// Initialize full-blooded `Janri v2-Apex` (`v2_arch_version = 3`): `$S_3$`-equivariant `L`-layer 6-sublayer
    /// Field-Time Transformer (`FTT`), `684` atomic action readout, decoupled `ftt.critic_cond`,
    /// detached `[4_rel, 5]` rank+score `pub_value`, `AuxHidden`, scoreboard `TableValueHead`,
    /// and optional strippable independent 6-layer whole-table Dueling `Q_oracle`.
    fn init_ftt_v2(config: ModelConfig, seed: u64) -> Self {
        Self::init_ftt_v2_versioned(config, seed, 3)
    }

    fn init_ftt_v2_versioned(mut config: ModelConfig, seed: u64, arch_ver: u32) -> Self {
        config.generation = ModelGeneration::V2;
        config.is_ftt_v2 = true;
        config.v2_arch_version = arch_ver;
        let is_v3 = arch_ver >= 3;
        let cont_dim = if is_v3 {
            V2_CONT_DIM
        } else {
            V2_LEGACY_CONT_DIM
        };
        let cond_in_dim = if is_v3 { 6 } else { 5 };
        let val_dim = if is_v3 { 5 } else { 4 };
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

        // ---- 1. $S_3$-Equivariant Entity Stem & AdaRMSNorm(cond_in) Conditioning ----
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
            vec![d, cont_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_tile.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "ftt.embed.cont_seat.weight",
            vec![d, cont_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_seat.bias", vec![d]));
        tensors.push(ParamTensor::xavier(
            "ftt.embed.cont_reg.weight",
            vec![d, cont_dim],
            &mut rng,
        ));
        tensors.push(ParamTensor::zeros("ftt.embed.cont_reg.bias", vec![d]));
        tensors.push(ParamTensor::ones("ftt.embed.in_norm.weight", vec![d]));

        // Multi-ruleset conditioning (`6D` in v3: `[Δw(4), ||Δw||_1, tilde_kappa]`)
        tensors.push(ParamTensor::xavier(
            "ftt.cond.fc1.weight",
            vec![cd, cond_in_dim],
            &mut rng,
        ));
        if is_v3 {
            tensors.push(ParamTensor::xavier(
                "ftt.critic_cond.fc1.weight",
                vec![cd, cond_in_dim],
                &mut rng,
            ));
        }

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
            vec![val_dim, mid_d],
        ));
        tensors.push(ParamTensor::zeros("ftt.pub_value.fc2.bias", vec![val_dim]));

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
            vec![val_dim, mid_d],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.table_value.fc3.bias",
            vec![val_dim],
        ));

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
        let is_v3 = config.v2_arch_version >= 3;
        let cont_dim = if is_v3 {
            V2_CONT_DIM
        } else {
            V2_LEGACY_CONT_DIM
        };
        let cond_in_dim = if is_v3 { 6 } else { 5 };
        let val_dim = if is_v3 { 5 } else { 4 };
        let per_action_q = 4 * val_dim; // 20 in v3, 16 in v2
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
            vec![od, cont_dim],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.cont_tile.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.cont_seat.weight",
            vec![od, cont_dim],
            rng,
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.embed.cont_seat.bias",
            vec![od],
        ));
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.embed.cont_reg.weight",
            vec![od, cont_dim],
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

        // 2. Multi-ruleset `AdaRMSNorm(cond_in)` conditioning (`6 -> cd` in v3, bias = false)
        tensors.push(ParamTensor::xavier(
            "ftt.q_oracle.cond.fc1.weight",
            vec![cd, cond_in_dim],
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
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.v_fc2.weight",
            vec![val_dim, od],
        ));
        tensors.push(ParamTensor::zeros("ftt.q_oracle.v_fc2.bias", vec![val_dim]));

        // Zero-init raw advantage readouts (`A_raw == 0` at step 0 => exact GAE equivalence)
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_tile.weight",
            vec![V2_TILE_FAMILIES * per_action_q, od],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_tile.bias",
            vec![V2_TILE_FAMILIES * per_action_q],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_global.weight",
            vec![V2_GLOBAL_ACTIONS * per_action_q, od],
        ));
        tensors.push(ParamTensor::zeros(
            "ftt.q_oracle.a_global.bias",
            vec![V2_GLOBAL_ACTIONS * per_action_q],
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

    /// Deterministically and losslessly upgrade a `v2_arch_version == 2` checkpoint (full 310T or stripped 197T)
    /// into `Janri v2-Apex` (`v2_arch_version == 3`, full 311T or stripped 198T).
    pub fn upgrade_v2_arch_v2_to_v3(&mut self) -> Result<()> {
        if self.config.generation != ModelGeneration::V2 || !self.config.is_ftt_v2 {
            bail!("upgrade_v2_arch_v2_to_v3 requires a Janri v2 FTT checkpoint");
        }
        if self.config.v2_arch_version == 3 {
            return Ok(());
        }
        if self.config.v2_arch_version != 2 {
            bail!(
                "upgrade_v2_arch_v2_to_v3 rejects v2_arch_version={}; expected 2",
                self.config.v2_arch_version
            );
        }

        let d = self.config.d_model;
        let cd = self.config.cond_dim;
        let mid_d = (d / 2).max(32);
        let od = self.config.oracle_dim;
        let s = 3.5_f32.sqrt();

        // Fold cont_reg bias into weights, clear legacy conditioning columns {0..=8, 14}, and pad to 24.
        for pfx in ["ftt.embed", "ftt.q_oracle.embed"] {
            let wn = format!("{pfx}.cont_reg.weight");
            let bn = format!("{pfx}.cont_reg.bias");
            let Some(w_old) = self.get(&wn).cloned() else {
                continue;
            };
            let rows = w_old.shape[0];
            if w_old.shape != vec![rows, V2_LEGACY_CONT_DIM] {
                bail!("unexpected shape {:?} on {}", w_old.shape, wn);
            }
            let mut b_data = self
                .get(&bn)
                .ok_or_else(|| anyhow::anyhow!("missing {bn}"))?
                .data
                .clone();
            let mut new_w = vec![0.0f32; rows * V2_CONT_DIM];
            for r in 0..rows {
                let src = &w_old.data[r * V2_LEGACY_CONT_DIM..(r + 1) * V2_LEGACY_CONT_DIM];
                b_data[r] +=
                    src[0] * (2.0 / s) + src[1] * (1.0 / s) + src[3] * (-3.0 / s) + src[8] * s;
                let dst = &mut new_w[r * V2_CONT_DIM..(r + 1) * V2_CONT_DIM];
                for c in [9usize, 10, 11, 12, 13, 15] {
                    dst[c] = src[c];
                }
            }
            let w_mut = self.get_mut(&wn).unwrap();
            w_mut.shape = vec![rows, V2_CONT_DIM];
            w_mut.data = new_w;
            self.get_mut(&bn).unwrap().data = b_data;

            // cont_seat: zero col 3, pad 8 zero cols -> [rows, 24]
            let sn = format!("{pfx}.cont_seat.weight");
            if let Some(sw) = self.get_mut(&sn) {
                if sw.shape != vec![rows, V2_LEGACY_CONT_DIM] {
                    bail!("unexpected shape {:?} on {}", sw.shape, sn);
                }
                let mut new_s = vec![0.0f32; rows * V2_CONT_DIM];
                for r in 0..rows {
                    let src = &sw.data[r * V2_LEGACY_CONT_DIM..(r + 1) * V2_LEGACY_CONT_DIM];
                    let dst = &mut new_s[r * V2_CONT_DIM..(r + 1) * V2_CONT_DIM];
                    dst[..V2_LEGACY_CONT_DIM].copy_from_slice(src);
                    dst[3] = 0.0;
                }
                sw.shape = vec![rows, V2_CONT_DIM];
                sw.data = new_s;
            }

            // cont_tile: keep 0..16, pad 8 zero cols -> [rows, 24]
            let tn = format!("{pfx}.cont_tile.weight");
            if let Some(tw) = self.get_mut(&tn) {
                if tw.shape != vec![rows, V2_LEGACY_CONT_DIM] {
                    bail!("unexpected shape {:?} on {}", tw.shape, tn);
                }
                let mut new_t = vec![0.0f32; rows * V2_CONT_DIM];
                for r in 0..rows {
                    let src = &tw.data[r * V2_LEGACY_CONT_DIM..(r + 1) * V2_LEGACY_CONT_DIM];
                    let dst = &mut new_t[r * V2_CONT_DIM..(r + 1) * V2_CONT_DIM];
                    dst[..V2_LEGACY_CONT_DIM].copy_from_slice(src);
                }
                tw.shape = vec![rows, V2_CONT_DIM];
                tw.data = new_t;
            }
        }

        // table_value.fc1: absorb col 46 (bust_ends_game==1.0) into bias, clear cols {41, 45, 46}
        {
            let tv_cols = TABLE_OBS_DIM + cd;
            let mut tv_b = self
                .get("ftt.table_value.fc1.bias")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.table_value.fc1.bias"))?
                .data
                .clone();
            let tv_w = self
                .get_mut("ftt.table_value.fc1.weight")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.table_value.fc1.weight"))?;
            if tv_w.shape != vec![mid_d, tv_cols] {
                bail!(
                    "unexpected shape {:?} on ftt.table_value.fc1.weight",
                    tv_w.shape
                );
            }
            for r in 0..mid_d {
                let row = &mut tv_w.data[r * tv_cols..(r + 1) * tv_cols];
                tv_b[r] += row[46];
                row[41] = 0.0;
                row[45] = 0.0;
                row[46] = 0.0;
            }
            self.get_mut("ftt.table_value.fc1.bias").unwrap().data = tv_b;
        }

        // Expand value readout heads by appending zero 5th channel
        let expand_rows_4_to_5 =
            |w: &mut JanriWeights, wn: &str, bn: &str, cols: usize| -> Result<()> {
                let wt = w
                    .get_mut(wn)
                    .ok_or_else(|| anyhow::anyhow!("missing {wn}"))?;
                if wt.shape != vec![4, cols] {
                    bail!("unexpected shape {:?} on {wn}", wt.shape);
                }
                let mut nw = vec![0.0f32; 5 * cols];
                nw[..4 * cols].copy_from_slice(&wt.data);
                wt.shape = vec![5, cols];
                wt.data = nw;

                let bt = w
                    .get_mut(bn)
                    .ok_or_else(|| anyhow::anyhow!("missing {bn}"))?;
                if bt.shape != vec![4] {
                    bail!("unexpected shape {:?} on {bn}", bt.shape);
                }
                let mut nb = vec![0.0f32; 5];
                nb[..4].copy_from_slice(&bt.data);
                bt.shape = vec![5];
                bt.data = nb;
                Ok(())
            };
        expand_rows_4_to_5(
            self,
            "ftt.pub_value.fc2.weight",
            "ftt.pub_value.fc2.bias",
            mid_d,
        )?;
        expand_rows_4_to_5(
            self,
            "ftt.table_value.fc3.weight",
            "ftt.table_value.fc3.bias",
            mid_d,
        )?;

        if self.config.has_oracle_critic {
            expand_rows_4_to_5(
                self,
                "ftt.q_oracle.v_fc2.weight",
                "ftt.q_oracle.v_fc2.bias",
                od,
            )?;
            let expand_interleaved_q =
                |w: &mut JanriWeights, wn: &str, bn: &str, n_acts: usize| -> Result<()> {
                    let wt = w
                        .get_mut(wn)
                        .ok_or_else(|| anyhow::anyhow!("missing {wn}"))?;
                    if wt.shape != vec![n_acts * 16, od] {
                        bail!("unexpected shape {:?} on {wn}", wt.shape);
                    }
                    let mut nw = vec![0.0f32; n_acts * 20 * od];
                    for a in 0..n_acts {
                        for rel in 0..4 {
                            let src_off = (a * 16 + rel * 4) * od;
                            let dst_off = (a * 20 + rel * 5) * od;
                            nw[dst_off..dst_off + 4 * od]
                                .copy_from_slice(&wt.data[src_off..src_off + 4 * od]);
                        }
                    }
                    wt.shape = vec![n_acts * 20, od];
                    wt.data = nw;

                    let bt = w
                        .get_mut(bn)
                        .ok_or_else(|| anyhow::anyhow!("missing {bn}"))?;
                    if bt.shape != vec![n_acts * 16] {
                        bail!("unexpected shape {:?} on {bn}", bt.shape);
                    }
                    let mut nb = vec![0.0f32; n_acts * 20];
                    for a in 0..n_acts {
                        for rel in 0..4 {
                            let src_off = a * 16 + rel * 4;
                            let dst_off = a * 20 + rel * 5;
                            nb[dst_off..dst_off + 4]
                                .copy_from_slice(&bt.data[src_off..src_off + 4]);
                        }
                    }
                    bt.shape = vec![n_acts * 20];
                    bt.data = nb;
                    Ok(())
                };
            expand_interleaved_q(
                self,
                "ftt.q_oracle.a_tile.weight",
                "ftt.q_oracle.a_tile.bias",
                V2_TILE_FAMILIES,
            )?;
            expand_interleaved_q(
                self,
                "ftt.q_oracle.a_global.weight",
                "ftt.q_oracle.a_global.bias",
                V2_GLOBAL_ACTIONS,
            )?;
        }

        // Apply static cell-embedding clone and zero tables to both actor and q_oracle.
        for cell_name in ["ftt.embed.cell", "ftt.q_oracle.embed.cell"] {
            let Some(cell_t) = self.get_mut(cell_name) else {
                continue;
            };
            let cols = cell_t.shape[1];
            if cell_t.shape != vec![V2_CELL_VOCAB, cols] {
                bail!("unexpected shape {:?} on {cell_name}", cell_t.shape);
            }
            for &(dst, src) in V3_CELL_CLONE_PAIRS {
                let (src_off, dst_off) = (src * cols, dst * cols);
                let tmp = cell_t.data[src_off..src_off + cols].to_vec();
                cell_t.data[dst_off..dst_off + cols].copy_from_slice(&tmp);
            }
            for &zid in V3_CELL_ZERO_IDS {
                let off = zid * cols;
                cell_t.data[off..off + cols].fill(0.0);
            }
        }

        // Deterministic fixed-seed re-init of conditioning layers and 192-col value slices.
        let mut rng = ChaCha8Rng::seed_from_u64(0x4A41_4E52_4956_3300);
        let draw_xavier = |len: usize,
                           fan_in: usize,
                           fan_out: usize,
                           scale: f32,
                           r: &mut ChaCha8Rng|
         -> Vec<f32> {
            use rand::Rng;
            let bound = scale * (6.0f32 / ((fan_in + fan_out) as f32)).sqrt();
            (0..len).map(|_| r.random_range(-bound..bound)).collect()
        };

        let actor_cond_data = draw_xavier(cd * 6, 6, cd, 1.0, &mut rng);
        let critic_cond_data = draw_xavier(cd * 6, 6, cd, 1.0, &mut rng);
        let ora_cond_data = draw_xavier(cd * 6, 6, cd, 1.0, &mut rng);
        let pv_slice_data = draw_xavier(mid_d * cd, 2 * d + cd, mid_d, 0.01, &mut rng);
        let tv_slice_data = draw_xavier(mid_d * cd, TABLE_OBS_DIM + cd, mid_d, 0.01, &mut rng);
        let qo_slice_data = draw_xavier(od * cd, 2 * od + cd, od, 0.01, &mut rng);

        {
            let ac = self.get_mut("ftt.cond.fc1.weight").unwrap();
            ac.shape = vec![cd, 6];
            ac.data = actor_cond_data;
        }
        {
            let pv_cols = 2 * d + cd;
            let pv = self.get_mut("ftt.pub_value.fc1.weight").unwrap();
            for r in 0..mid_d {
                pv.data[r * pv_cols + 2 * d..r * pv_cols + pv_cols]
                    .copy_from_slice(&pv_slice_data[r * cd..(r + 1) * cd]);
            }
        }
        {
            let tv_cols = TABLE_OBS_DIM + cd;
            let tv = self.get_mut("ftt.table_value.fc1.weight").unwrap();
            for r in 0..mid_d {
                tv.data[r * tv_cols + TABLE_OBS_DIM..r * tv_cols + tv_cols]
                    .copy_from_slice(&tv_slice_data[r * cd..(r + 1) * cd]);
            }
        }
        if self.config.has_oracle_critic {
            let oc = self.get_mut("ftt.q_oracle.cond.fc1.weight").unwrap();
            oc.shape = vec![cd, 6];
            oc.data = ora_cond_data;

            let qo_cols = 2 * od + cd;
            let qv = self.get_mut("ftt.q_oracle.v_fc1.weight").unwrap();
            for r in 0..od {
                qv.data[r * qo_cols + 2 * od..r * qo_cols + qo_cols]
                    .copy_from_slice(&qo_slice_data[r * cd..(r + 1) * cd]);
            }
        }

        // Insert `ftt.critic_cond.fc1.weight` immediately after `ftt.cond.fc1.weight`
        let insert_pos = self
            .name_to_idx
            .get("ftt.cond.fc1.weight")
            .copied()
            .ok_or_else(|| anyhow::anyhow!("missing ftt.cond.fc1.weight"))?
            + 1;
        self.tensors.insert(
            insert_pos,
            ParamTensor {
                name: "ftt.critic_cond.fc1.weight".to_string(),
                shape: vec![cd, 6],
                data: critic_cond_data,
            },
        );
        self.name_to_idx.clear();
        for (idx, pt) in self.tensors.iter().enumerate() {
            self.name_to_idx.insert(pt.name.clone(), idx);
        }
        self.config.v2_arch_version = 3;

        // Verify 1:1 ordering and shape identity against canonical v3 skeleton
        let canon = Self::init(self.config.clone(), 0);
        if self.tensors.len() != canon.tensors.len() {
            bail!(
                "upgraded v3 tensor count mismatch: got {}, expected {}",
                self.tensors.len(),
                canon.tensors.len()
            );
        }
        for (a, b) in self.tensors.iter().zip(canon.tensors.iter()) {
            if a.name != b.name || a.shape != b.shape {
                bail!(
                    "upgraded v3 mismatch: got ({}, {:?}), expected ({}, {:?})",
                    a.name,
                    a.shape,
                    b.name,
                    b.shape
                );
            }
        }
        Ok(())
    }

    /// Re-initialize the independent 6-layer `ftt.q_oracle.*` Critic onto a `v2_arch_version == 3`
    /// deployment-stripped checkpoint (`has_oracle_critic == false`).
    /// Rejects any legacy `Janri v2` checkpoint (`v2_arch_version != 3`) or corrupted partial Critic tensors.
    pub fn ensure_oracle_critic(&mut self, seed: u64) -> Result<bool> {
        if self.config.generation != ModelGeneration::V2 {
            return Ok(false);
        }
        if !self.config.is_ftt_v2 || self.config.v2_arch_version != 3 {
            bail!(
                "legacy Janri v2 weights rejected by ensure_oracle_critic (is_ftt_v2={}, v2_arch_version={}; expected v2_arch_version == 3)",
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
                    .is_some_and(|t| t.shape == vec![V2_GLOBAL_ACTIONS * 20, od])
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

    /// Adapt an isomorphic 4-player `Janri v2-Apex` FTT checkpoint (`num_players == 4`, `v2_arch_version == 3`)
    /// for 3-player Sanma warm-start training (`num_players -> 3`).
    pub fn adapt_4p_to_3p_sanma(&mut self) -> Result<bool> {
        if self.config.generation != ModelGeneration::V2 {
            bail!("3-player Sanma is only supported on Janri v2 (FTT) checkpoints");
        }
        if !self.config.is_ftt_v2 || self.config.v2_arch_version != 3 {
            bail!(
                "legacy Janri v2 checkpoint (v2_arch_version={}) rejected by adapt_4p_to_3p_sanma; expected v2_arch_version == 3",
                self.config.v2_arch_version
            );
        }
        if self.config.num_players == 3 {
            return Ok(false);
        }
        let d = self.config.d_model;
        let cd = self.config.cond_dim;
        let mid_d = (d / 2).max(32);
        let od = self.config.oracle_dim;

        // Clone only the 33 Sanma-active cell tokens that are never visited in 4P VRPO
        // (`kita_count = 1..=8` and `east_only = 1`), preserving all trained 4P embeddings.
        for cell_name in ["ftt.embed.cell", "ftt.q_oracle.embed.cell"] {
            let Some(cell_t) = self.get_mut(cell_name) else {
                continue;
            };
            let cols = cell_t.shape[1];
            if cell_t.shape != vec![V2_CELL_VOCAB, cols] {
                bail!("unexpected shape {:?} on {cell_name}", cell_t.shape);
            }
            for &(dst, src) in SANMA_TRANSFER_CELL_CLONE_PAIRS {
                let (src_off, dst_off) = (src * cols, dst * cols);
                let tmp = cell_t.data[src_off..src_off + cols].to_vec();
                cell_t.data[dst_off..dst_off + cols].copy_from_slice(&tmp);
            }
        }

        // Anchor `682: KITA` relative to the trained discard-family bias mean so transfer does
        // not depend on the arbitrary softmax translation gauge of the source 4P checkpoint.
        let b_disc = {
            let tb = self
                .get("ftt.readout.tile.bias")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.readout.tile.bias"))?;
            if tb.data.len() < 4 {
                bail!(
                    "unexpected ftt.readout.tile.bias length {} (expected >= 4)",
                    tb.data.len()
                );
            }
            0.25 * (tb.data[0] + tb.data[1] + tb.data[2] + tb.data[3])
        };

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
            gb.data[2] = b_disc + 2.5;
        }
        if self.config.has_oracle_critic || self.get("ftt.q_oracle.a_global.weight").is_some() {
            let q_gw = self
                .get_mut("ftt.q_oracle.a_global.weight")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.q_oracle.a_global.weight"))?;
            if q_gw.data.len() != 80 * od {
                bail!(
                    "unexpected ftt.q_oracle.a_global.weight length {} (expected {})",
                    q_gw.data.len(),
                    80 * od
                );
            }
            q_gw.data[40 * od..60 * od].fill(0.0);

            let q_gb = self
                .get_mut("ftt.q_oracle.a_global.bias")
                .ok_or_else(|| anyhow::anyhow!("missing ftt.q_oracle.a_global.bias"))?;
            if q_gb.data.len() != 80 {
                bail!(
                    "unexpected ftt.q_oracle.a_global.bias length {} (expected 80)",
                    q_gb.data.len()
                );
            }
            q_gb.data[40..60].fill(0.0);
        }

        // Fold the 4P Tenhou baseline (`w = [2, 1, 0, -3] / sqrt(3.5)` and `cont_reg[15] = 1.0`)
        // into `cont_reg.bias` and zero only `cols 0..9` (4P reward coordinates) and `col 15`
        // (4P vs Sanma tsumo_loss/marudori mode). Preserve `cols 9..15` (including `col 14`
        // Multi-alpha `ln(alpha / 0.003)`) and `cols 16..24` (8 trained ruleset switches).
        let s4 = 3.5_f32.sqrt();
        for pfx in ["ftt.embed", "ftt.q_oracle.embed"] {
            let wn = format!("{pfx}.cont_reg.weight");
            let bn = format!("{pfx}.cont_reg.bias");
            let Some(w_old) = self.get_mut(&wn) else {
                continue;
            };
            let rows = w_old.shape[0];
            if w_old.shape != vec![rows, V2_CONT_DIM] {
                bail!("unexpected shape {:?} on {}", w_old.shape, wn);
            }
            let mut fold = vec![0.0f32; rows];
            for (r, f_dst) in fold.iter_mut().enumerate().take(rows) {
                let row = &mut w_old.data[r * V2_CONT_DIM..(r + 1) * V2_CONT_DIM];
                *f_dst = row[0] * (2.0 / s4) + row[1] * (1.0 / s4) + row[3] * (-3.0 / s4) + row[15];
                row[0..9].fill(0.0);
                row[15] = 0.0;
            }
            if let Some(b) = self.get_mut(&bn) {
                for (dst, &v) in b.data.iter_mut().zip(fold.iter()) {
                    *dst += v;
                }
            }
        }

        // Zero trailing `cond_dim` conditioning slices on all 3 Critic value heads so Sanma starts
        // at reward-conditioning neutrality. Leave `ftt.critic_cond.fc1.weight` and
        // `ftt.q_oracle.cond.fc1.weight` (bias-free) non-zero so step-1 gradients flow immediately.
        let zero_trailing_cond_cols =
            |w: &mut JanriWeights, name: &str, rows: usize, feat_cols: usize| -> Result<()> {
                let t = w
                    .get_mut(name)
                    .ok_or_else(|| anyhow::anyhow!("missing {name}"))?;
                let total_cols = feat_cols + cd;
                if t.shape != vec![rows, total_cols] {
                    bail!(
                        "unexpected shape {:?} on {name} (expected [{rows}, {total_cols}])",
                        t.shape
                    );
                }
                for r in 0..rows {
                    let row_start = r * total_cols + feat_cols;
                    t.data[row_start..row_start + cd].fill(0.0);
                }
                Ok(())
            };
        zero_trailing_cond_cols(self, "ftt.pub_value.fc1.weight", mid_d, 2 * d)?;
        zero_trailing_cond_cols(self, "ftt.table_value.fc1.weight", mid_d, TABLE_OBS_DIM)?;
        if self.config.has_oracle_critic || self.get("ftt.q_oracle.v_fc1.weight").is_some() {
            zero_trailing_cond_cols(self, "ftt.q_oracle.v_fc1.weight", od, 2 * od)?;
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
    /// or `AdamW` (`None`: all embeddings, 1D norms/biases, conditioning/stem projections, and all output readout heads).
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
            && !name.starts_with("ftt.critic_cond.")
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

    /// Uniform average across `K` isomorphic checkpoints (used by Greedy Model Soup).
    /// Strips `ftt.q_oracle.*` if any input checkpoint was saved in deployment-stripped form.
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
        let first_alpha = normalized[0].config.v2_eval_alpha.clamp(1e-5, 1.0);
        if normalized
            .iter()
            .all(|c| (c.config.v2_eval_alpha.clamp(1e-5, 1.0) - first_alpha).abs() <= 1e-9)
        {
            out.config.v2_eval_alpha = first_alpha;
        } else {
            let mean_ln = normalized
                .iter()
                .map(|c| (c.config.v2_eval_alpha.clamp(1e-5, 1.0) as f64).ln())
                .sum::<f64>()
                / (normalized.len() as f64);
            out.config.v2_eval_alpha = mean_ln.exp() as f32;
        }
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
            || name.starts_with("ftt.critic_cond.")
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
