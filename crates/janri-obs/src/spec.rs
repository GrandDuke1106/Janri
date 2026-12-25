//! Canonical tensor dimensions and feature channel layout constants for `Janri v1` and `Janri v2`.

pub use janri_core::{MAX_PUBLIC_EVENTS, NUM_PUBLIC_EVENT_KINDS};

/// Number of unique Mahjong tile classes (`1m..9m, 1p..9p, 1s..9s, E..C`).
pub const NUM_TILE_TOKENS: usize = 34;

/// Total sequence tokens in the backbone (`34` tile tokens `0..34` + `1` Global Context Token at index `34`).
pub const NUM_SEQ_TOKENS: usize = 35;

/// Number of per-tile spatial channels in `PublicObs` (`[C_PUB, 34]`), 8-aligned for TensorCore `BF16`.
pub const PUBLIC_SPATIAL_CHANNELS: usize = 96;

/// Flat float count of `PublicObs` spatial tensor (`96 * 34 = 3,264`).
pub const PUBLIC_SPATIAL_FLOATS: usize = PUBLIC_SPATIAL_CHANNELS * NUM_TILE_TOKENS;

/// Number of global context scalars in `PublicObs` (`64D`).
pub const PUBLIC_GLOBAL_DIM: usize = 64;

/// Number of per-tile spatial channels in `Janri v2` `V2ExtraStem` (`[24, 34]`), 8-aligned.
pub const V2_EXTRA_SPATIAL_CHANNELS: usize = 24;

/// Flat float count of `V2ExtraStem` spatial tensor (`24 * 34 = 816`).
pub const V2_EXTRA_SPATIAL_FLOATS: usize = V2_EXTRA_SPATIAL_CHANNELS * NUM_TILE_TOKENS;

/// Number of global tactical & cross-kyoku opponent profile scalars in `Janri v2` `V2ExtraStem` (`32D`).
pub const V2_EXTRA_GLOBAL_DIM: usize = 32;

/// Dimension of wall-free, hand-free, dora-free pure scoreboard features for `Janri v2` `TableValueHead` (`48D`).
pub const TABLE_OBS_DIM: usize = 48;

/// Number of categorical bins in `Janri v2` `HL-Gauss` single-kyoku net score delta head (`[-32000, +32000]`).
pub const HL_GAUSS_BINS: usize = 51;

/// Number of per-tile spatial channels in `HandsOnlyOracleObs` (`[C_ORA, 34] = [24, 34]`).
pub const ORACLE_SPATIAL_CHANNELS: usize = 24;

/// Flat float count of `HandsOnlyOracleObs` spatial tensor (`24 * 34 = 816`).
pub const ORACLE_SPATIAL_FLOATS: usize = ORACLE_SPATIAL_CHANNELS * NUM_TILE_TOKENS;

/// Number of global scalars in `HandsOnlyOracleObs` (`24D`).
pub const ORACLE_GLOBAL_DIM: usize = 24;

/// Number of per-tile spatial channels in `Janri v2` `V2OracleObs` (`3 * 24 = 72`).
pub const V2_ORACLE_SPATIAL_CHANNELS: usize = 72;

/// Flat float count of `Janri v2` `V2OracleObs` spatial tensor (`72 * 34 = 2,448`).
pub const V2_ORACLE_SPATIAL_FLOATS: usize = V2_ORACLE_SPATIAL_CHANNELS * NUM_TILE_TOKENS;

/// Number of global scalars in `Janri v2` `V2OracleObs` (`3 * 24 = 72D`).
pub const V2_ORACLE_GLOBAL_DIM: usize = 72;

/// Default evaluation QRE temperature `\alpha` (`0.003`, `cont[38][14] == 0.0` center).
pub const V2_DEFAULT_ALPHA_OBS: f32 = 0.003;

/// Legacy semantic version tag accepted when loading `v1` checkpoints or auto-upgrading `v2_arch_version = 2` checkpoints.
pub const LEGACY_OBS_SPEC_V1_V2: &str = "janri-obs-v1.0-96x34-64g-24x34-24o";

/// Semantic version tag embedded in `.safetensors` metadata headers to guard input stem compatibility.
pub const OBS_SPEC_VERSION: &str = "janri-obs-v3.0-96x34-64g-39x24-24o";
