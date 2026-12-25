//! `janri-search`: Inference-time tile-conserved `AuxHiddenHead` posterior belief sampler
//! and strictly blind `PublicObs`-only 1~2 turn rollout search plugin.

pub mod rollout;
pub mod sampler;
pub mod trigger;

pub use rollout::{
    CandidateEval, PosteriorSearchEngine, SearchConfig, SearchResult, V2CandidateEval,
    V2SearchResult,
};
pub use sampler::{
    BeliefSamplerConfig, SampledWorld, sample_consistent_worlds,
    sample_consistent_worlds_from_posteriors, sample_consistent_worlds_v2,
};
pub use trigger::{
    SearchTriggerConfig, TriggerReason, should_trigger_search, should_trigger_v2_search,
};

#[cfg(test)]
mod tests;
