//! `janri-train`: Native training pipelines for `Janri v1` (`.jshard` GRP -> Foundation SL ->
//! Offline MPO -> Online KL-PPO), `Janri v2` (`$S_3$` Suit-Equivariant `FTT` + `W = 128`
//! `RingHistory` + `684` Actions + `Soft-VRPO` + `TableValueHead` + `Muon/AdamW`), and
//! `EMA(0.9999)` 4-Seat Symmetric Duplicate Greedy Model Soup library.

pub mod checkpoint;
#[cfg(test)]
mod gate_a_v3_tests;
pub mod optim;
pub mod shard;
pub mod soup;
pub mod telemetry;
pub mod v1_mpo;
pub mod v1_ppo;
pub mod v1_sl;
pub mod v2_shard;
pub mod v2_sl;
pub mod v2_vrpo;

pub use checkpoint::{
    LoadedRlCheckpoint, LoadedStepCheckpoint, RlCheckpointMeta, SavedLeagueEntryMeta,
    StepCheckpointMeta, fallback_t0_weights_from_checkpoint, prune_premature_tail_checkpoints,
    prune_tail_checkpoints_outside_window, restore_league_from_checkpoint, rl_resume_meta_path,
    save_rl_checkpoint, save_step_checkpoint, save_v2_critic_replay_atomic, try_load_rl_checkpoint,
    try_load_step_checkpoint, try_load_v2_critic_replay, v2_critic_replay_path,
};
pub use optim::{CosineLrSchedule, EmaTracker, RlCooldownSchedule};
pub use shard::{
    DEFAULT_STREAM_BUFFER_RECORDS, JSHARD_MAGIC, S3_PERMUTATIONS, ShardPackConfig, ShardPackReport,
    ShardReader, ShardRecord, StreamingShardSampler, apply_suit_augmentation_to_record,
    collect_mjson_candidates, compute_grp_v_dp, decode_tile34_bitmasks, discover_jshard_files,
    extract_game_shard_records, load_all_shard_records, pack_mjson_to_jshards,
    permute_action_index, permute_action_mask, permute_tile34_bitmask, recenter_zero_sum_v_dp,
    save_safetensors_atomic, write_jshard_file,
};
pub use soup::{
    SoupCandidateResult, SoupConfig, SoupReport, discover_soup_candidates, matches_glob_pattern,
    run_greedy_model_soup, subsample_soup_candidates,
};
pub use telemetry::{
    EmbeddedRunPayload, TelemetryLogger, TelemetryRecord, estimate_tenhou_phoenix_stable_dan,
    estimate_tenhou_sanma_phoenix_stable_dan, render_dashboard_html, resolve_telemetry_dir,
};
pub use v1_mpo::{V1MpoConfig, V1MpoReport, run_v1_mpo};
pub use v1_ppo::{V1PpoConfig, V1PpoReport, compute_rnad_gae_episode, run_v1_ppo};
pub use v1_sl::{V1SlConfig, V1SlReport, run_v1_sl};
pub use v2_shard::{
    EB_PRIOR_GAMES, JV2SHARD_MAGIC, PlayerEbSummary, SampledV2SlKyoku, StreamingV2KyokuSampler,
    V2CompactGame, V2CompactKyoku, V2ShardPackConfig, V2ShardPackReport, V2SlStreamControl,
    compute_tenhou_final_ranks, compute_tenhou_final_ranks_for_players, discover_v2_shard_files,
    era_recency_weight, load_fixed_v2_validation_kyokus, pack_tenhou_to_v2_shards,
    parse_and_verify_mjson_for_v2, permute_v2_action_s3, permute_v2_legal_mask_s3,
    player_eb_skill_weight, read_v2_shard_file, replay_v2_compact_kyoku_for_seat,
    write_v2_shard_file,
};
pub use v2_sl::{
    V2SlConfig, V2SlReport, compute_v2_microbatches_global_denoms,
    compute_v2_sl_effective_ema_decay, pack_v2_sparse_sl_microbatch, run_v2_sl,
};
pub use v2_vrpo::{
    V2SeatKyokuEval, V2TableKyokuEval, V2TableKyokuTargets, V2VrpoConfig, V2VrpoReport,
    compute_unbiased_epoch_mean_std, compute_whole_table_vrpo_hanchan_targets,
    eval_centered_4seat_table_boundaries, hash_v2_non_actor_tensors, mikiri_reward_scale,
    project_mikiri_scalar_advantage, run_v2_vrpo,
};

/// Cap `glibc` per-thread `malloc` arenas (`M_ARENA_MAX = -8`) to `2` so 32-thread Rayon
/// self-play replays and parallel tensor packers do not retain `10+ GiB` of fragmented per-thread
/// heap arenas under WSL2 / Linux.
pub fn configure_process_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            unsafe extern "C" {
                fn mallopt(param: i32, value: i32) -> i32;
            }
            const M_ARENA_MAX: i32 = -8;
            // SAFETY: `mallopt(M_ARENA_MAX, 2)` is a standard glibc tuning call guarded by `Once`.
            unsafe {
                let _ = mallopt(M_ARENA_MAX, 2);
            }
        });
    }
}

/// Return freed `glibc` heap pages back to the OS kernel immediately (`malloc_trim(0)`),
/// eliminating multi-gigabyte WSL2 swap thrashing after dropping rollout episode buffers.
pub fn trim_process_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and only releases unused free pages.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

#[cfg(test)]
mod tests;
