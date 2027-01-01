pub(super) use super::*;
pub(super) use crate::sampler::sample_consistent_worlds_with_audit;
pub(super) use janri_core::{
    Action, DecisionPhase, DiscardRecord, KyokuState, LegalActionMask, NUM_ACTIONS, PlayerState,
    RankWeights, RulesetConfig, Wall,
};
pub(super) use janri_nn::{
    InferenceEngine, InferenceGatingConfig, InferenceOutput, JanriWeights, ModelConfig,
    ModelGeneration,
};
pub(super) use janri_obs::PublicObs;
pub(super) use janri_shanten::{
    HandCounts, MeldInfo, MeldKind, Tile34, Tile136, compute_shanten, tenpai_waits_mask,
};
pub(super) use rand::SeedableRng;
pub(super) use rand_chacha::ChaCha8Rng;
pub(super) use smallvec::smallvec;

pub(super) fn make_smoke_engine(seed: u64) -> InferenceEngine {
    let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed);
    InferenceEngine::new_pure_cpu(weights)
}

pub(super) fn make_v2_smoke_engine(seed: u64) -> InferenceEngine {
    let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed);
    InferenceEngine::new_pure_cpu(weights)
}

pub(super) fn mk_discard(
    tile: Tile34,
    is_aka: bool,
    was_called: bool,
    is_riichi_declare: bool,
    turn_idx: u8,
) -> DiscardRecord {
    DiscardRecord {
        tile,
        is_aka,
        tsumogiri: false,
        is_riichi_declare,
        was_called,
        turn_idx,
        meld_count_at_discard: 0,
    }
}

pub(super) fn make_sanma_v2_smoke_engine(seed: u64) -> InferenceEngine {
    let weights = JanriWeights::init(ModelConfig::tiny_sanma_smoke(), seed);
    InferenceEngine::new_pure_cpu(weights)
}

mod conservation_and_sampler;
mod sanma;
mod v1_rollout;
mod v2_ring_search;
