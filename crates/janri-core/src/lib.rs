//! `janri-core`: Pure-memory Riichi Mahjong multi-ruleset state machine,
//! `mjai` bidirectional codec, and 100,000-game zero-error replay verifier.

pub mod action;
pub mod furiten;
pub mod meld;
pub mod mjai;
pub mod replay;
pub mod ruleset;
pub mod state;
pub mod v2_action;
pub mod wall;

pub use action::{Action, DecisionPhase, LegalActionMask, NUM_ACTIONS};
pub use furiten::FuritenState;
pub use mjai::{MjaiEvent, action_to_mjai_response};
pub use replay::{
    BatchVerifyReport, GameVerifyStatus, TenhouFileMeta, collect_phoenix_hanchan_files,
    collect_phoenix_hanchan_files_for_players, open_mjai_reader, parse_tenhou_filename,
    verify_mjai_stream, verify_tenhou_directory, verify_tenhou_directory_with_rules,
};
pub use ruleset::{MultiRonPolicy, RankWeights, RulesetConfig, TieBreakPolicy, V2RewardCond};
pub use state::{
    DiscardRecord, DrawReason, GameState, KyokuOutcome, KyokuState, MAX_PUBLIC_EVENTS,
    NUM_PUBLIC_EVENT_KINDS, PlayerState, PublicAtomicEvent, PublicEventKind, SeatGameHistory,
};
pub use v2_action::{
    NUM_V2_ACTIONS, V2_GLOBAL_ACTIONS, V2_TILE_ACTIONS, V2_TILE_FAMILIES, V2_TILE_KEYS, V2Action,
    V2DecodedAction, V2LegalMask, V2MjaiFrameDisposition, V2TableStepper, V2TileFamily,
    classify_v2_mjai_frame_emission, compute_v2_claim_overridden_seats, permute_v2_action_array,
    v1_action_claim_priority, v2_action_claim_priority, v2_action_to_mjai_response,
    v2_max_legal_claim_priority, v2_meld_capped_waits_mask, v2_meld_capped_waits_mask_for_players,
};
pub use wall::{
    DEAD_WALL_TILES, INITIAL_DEAL_TILES, INITIAL_LIVE_TILES, SANMA_INITIAL_DEAL_TILES,
    SANMA_INITIAL_LIVE_TILES, SANMA_TOTAL_TILES, Wall,
};

#[cfg(test)]
mod tests;
