//! Native multi-node distributed self-play and duplicate evaluation protocol.

mod coord_dup;
mod coord_v1_sp;
mod coord_v2_sp;
mod coordinator;
mod crypto_delta;
pub(crate) mod wire;
mod worker;

pub use coord_dup::{
    evaluate_duplicate_4seat_distributed, evaluate_duplicate_4seat_distributed_sharded,
};
pub use coord_v1_sp::run_self_play_games_distributed;
pub use coord_v2_sp::{
    run_v2_self_play_compact_hanchans_distributed,
    run_v2_self_play_compact_hanchans_distributed_sharded,
};
pub use coordinator::{WorkerCoordinator, WorkerCoordinatorConfig};
pub use crypto_delta::{
    decode_safetensors_xor_delta_gz, encode_safetensors_xor_delta_gz, hash_janri_weights,
    sha256_hex, split_safetensors_header_and_data,
};
pub use wire::{ActiveJobSpec, WEIGHT_CHUNK_BYTES};
pub use worker::{WorkerClientConfig, run_worker};

pub const DISTRIBUTED_PROTOCOL_VERSION: u32 = 4;
pub(super) const WORKER_THREAD_STACK_BYTES: usize = 16 * 1024 * 1024;
pub(super) const GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

#[derive(Debug)]
pub(super) struct FatalWorkerAuthError(pub(super) String);

impl std::fmt::Display for FatalWorkerAuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for FatalWorkerAuthError {}
