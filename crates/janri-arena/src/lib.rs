//! `janri-arena`: Pure-Rust parallel Rayon self-play arena, dynamic micro-batch
//! inference queue, trajectory ring buffer, PFSP historical opponent league, and
//! 4-seat symmetric duplicate wall evaluator.

pub mod batcher;
pub mod buffer;
pub mod distributed;
pub mod duplicate;
pub mod league;
pub mod mjai_external;
pub mod runner;
pub mod v2_runner;

pub use batcher::{
    BatchClient, BatchInferenceQueue, DEFAULT_MAX_BATCH_SIZE, DEFAULT_MAX_WAIT_MICROS,
    MultiModelBatchQueue,
};
pub use buffer::{
    PlayerEpisode, StepRecord, TrajectoryRingBuffer, compute_terminal_v_dp,
    compute_terminal_v_dp_with_score_bonus, compute_terminal_v5,
};
pub use distributed::{
    ActiveJobSpec, DISTRIBUTED_PROTOCOL_VERSION, WEIGHT_CHUNK_BYTES, WorkerClientConfig,
    WorkerCoordinator, WorkerCoordinatorConfig, decode_safetensors_xor_delta_gz,
    encode_safetensors_xor_delta_gz, evaluate_duplicate_4seat_distributed,
    evaluate_duplicate_4seat_distributed_sharded, hash_janri_weights,
    run_self_play_games_distributed, run_v2_self_play_compact_hanchans_distributed,
    run_v2_self_play_compact_hanchans_distributed_sharded, run_worker, sha256_hex,
    split_safetensors_header_and_data,
};
pub use duplicate::{
    DuplicateConfig, DuplicateReport, TacticalStats, evaluate_duplicate_4seat,
    evaluate_duplicate_4seat_sharded,
};
pub use league::{LeagueEntry, LeagueSamplingSpec, OpponentLeague, SeatAssignmentConfig};
pub use mjai_external::{DuplicateParticipant, ExternalMjaiPool, evaluate_duplicate_mixed};
pub use runner::{
    CompactLearnerStep, CompactSelfPlayGame, RulesetMixConfig, SelfPlayConfig, SelfPlayStats,
    replay_compact_self_play_episodes, run_self_play_games, run_self_play_games_updating_league,
    sample_policy_action,
};
pub use v2_runner::{
    CompactV2SelfPlayGame, DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES,
    MAX_CONCURRENT_V2_SELF_PLAY_TABLES, MaterializedV2TableKyoku,
    V2_CRITIC_REPLAY_MAGIC, V2CompactHanchanReplay, V2CompactTableKyoku, V2FrameRecord,
    V2KyokuRecord, V2RolloutDeviceShard, V2SelfPlayConfig, V2TableTickRecord, V2TickSeatFrameRef,
    aggregate_v2_compact_hanchans_stats, apply_stepper_tick_actions, classify_v2_kyoku_ending,
    extract_v2_aux_targets, permute_aux_tile3_s3, permute_oracle_obs_s3, permute_v2_entity_obs_s3,
    read_v2_critic_replay_stream, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
    run_v2_self_play_compact_hanchans_sharded, run_v2_self_play_compact_hanchans_updating_league,
    sample_v2_policy_action, write_v2_critic_replay_stream,
};

#[cfg(test)]
mod tests;
