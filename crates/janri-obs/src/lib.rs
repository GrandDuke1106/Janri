//! `janri-obs`: Native feature encoders (`PublicObs` & `HandsOnlyOracleObs`).

pub mod defense;
pub mod oracle_obs;
pub mod public_obs;
pub mod spec;
pub mod symmetry;
pub mod v2_obs;
pub mod v2_oracle_obs;

pub use oracle_obs::{
    AuxHiddenTargets, HandsOnlyOracleObs, OpponentHandRef, OracleHandsView, encode_oracle_obs_into,
};
pub use public_obs::{
    PublicObs, encode_public_obs_into, encode_table_obs, encode_table_obs_into,
    encode_v2_extensions_into,
};
pub use spec::{
    HL_GAUSS_BINS, LEGACY_OBS_SPEC_V1_V2, MAX_PUBLIC_EVENTS, NUM_PUBLIC_EVENT_KINDS,
    NUM_SEQ_TOKENS, NUM_TILE_TOKENS, OBS_SPEC_VERSION, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_CHANNELS,
    ORACLE_SPATIAL_FLOATS, PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_CHANNELS, PUBLIC_SPATIAL_FLOATS,
    TABLE_OBS_DIM, V2_DEFAULT_ALPHA_OBS, V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_CHANNELS,
    V2_EXTRA_SPATIAL_FLOATS, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_CHANNELS,
    V2_ORACLE_SPATIAL_FLOATS,
};
pub use symmetry::{
    S2_SANMA_PERMUTATIONS, S3_SUIT_PERMUTATIONS, permute_action_logits, permute_packed_event,
    permute_public_obs, permute_spatial_tensor, permute_tile34, suit_permutations_for_players,
};
pub use v2_obs::{
    REVERSAL_BASE_POINTS, V2_ABSENT_CELL, V2_CELL_VOCAB, V2_CONT_DIM, V2_MAX_SLOTS,
    V2_NUM_ENTITIES, V2_REG_ENTITY, V2_REG_OFFSETS, V2_REG_SLOT_SIZES, V2_REG_SLOTS,
    V2_SEAT_ENTITIES, V2_SEAT_OFFSETS, V2_SEAT_SLOT_SIZES, V2_SEAT_SLOTS, V2_TILE_ENTITIES,
    V2_TILE_OFFSETS, V2_TILE_SLOT_SIZES, V2_TILE_SLOTS, V2EntityObs, compute_public_dead_counts,
    compute_reversal_classes, compute_reversal_classes_for_rules, encode_v2_entity_obs_into,
    encode_v2_entity_obs_with_dp_into, permute_v2_entity_obs,
};
pub use v2_oracle_obs::{
    V2OracleHandsView, V2OracleObs, V2OracleOpponentRef, decode_dp_prox, encode_v2_oracle_obs_into,
    encode_v2_oracle_obs_with_dp_into, permute_v2_oracle_obs_s3,
};

#[cfg(test)]
mod tests;
