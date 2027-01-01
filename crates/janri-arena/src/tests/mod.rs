pub(super) use super::*;
pub(super) use janri_core::{GameState, NUM_ACTIONS, RulesetConfig};
pub(super) use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
};
pub(super) use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs};
pub(super) use rand::SeedableRng;
pub(super) use rand_chacha::ChaCha8Rng;
pub(super) use std::collections::HashMap;
pub(super) use std::sync::{Arc, Barrier};
pub(super) use std::thread;

pub(super) fn make_tiny_v2_engine(seed: u64) -> Arc<InferenceEngine> {
    let d = ModelConfig::tiny_smoke(ModelGeneration::V1).d_model;
    let mut weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed);
    for name in ["policy.discard_fc2.weight", "policy.special_fc2.weight"] {
        if let Some(pt) = weights.get_mut(name) {
            for (k, v) in pt.data.iter_mut().enumerate() {
                *v = (((k as f32) + (seed as f32)) * 0.071).sin() * 0.25;
            }
        }
    }
    // Wire neuron 0 along the residual path to avoid breaking pairs/triplets (`spatial` ch 1)
    // so closed hands rapidly reach tenpai (`Reach` -> forced tsumogiri) in tiny smoke games
    if let Some(sp_proj) = weights.get_mut("stem.spatial_proj.weight") {
        sp_proj.data[1] = -4.0;
        sp_proj.data[89] = 2.0;
    }
    if let Some(dfc1) = weights.get_mut("policy.discard_fc1.weight") {
        dfc1.data[0] = 2.5;
        let _ = d;
    }
    if let Some(dfc2) = weights.get_mut("policy.discard_fc2.weight") {
        dfc2.data[0] = 2.5;
    }
    if let Some(sp_bias) = weights.get_mut("policy.special_fc2.bias") {
        sp_bias.data[0] = 6.0; // 37: Reach
        sp_bias.data[6] = 6.0; // 43: Hora
        sp_bias.data[8] = 2.2; // 45: Pass
    }
    Arc::new(InferenceEngine::new_pure_cpu(weights))
}

pub(super) fn make_tiny_ftt_v2_engine(seed: u64) -> Arc<InferenceEngine> {
    let mut weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed);
    if let Some(tb) = weights.get_mut("v2.head.tile_bias") {
        // Boost Ron/Tsumo & Riichi priors slightly so tiny smoke games settle briskly with rich action coverage
        for f in [4usize, 5, 6, 7] {
            tb.data[f] = 1.2;
        }
        for f in [18usize, 19] {
            tb.data[f] = 3.5;
        }
    }
    Arc::new(InferenceEngine::new_pure_cpu(weights))
}

pub(super) fn unique_arena_test_dir(tag: &str) -> std::path::PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "janri_arena_{tag}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

mod distributed;
mod duplicate_eval;
mod queue_and_league;
mod sanma;
