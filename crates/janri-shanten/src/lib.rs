//! `janri-shanten`: Riichi Mahjong lookup-table shanten, ukeire/waits,
//! and exact Takane-dori (高点法) han/fu/yaku/yakuman settlement library.

pub mod decomp;
pub mod dp_distance;
pub mod score;
pub mod shanten;
pub mod tables;
pub mod tile;
pub mod yaku;

pub use decomp::{
    MeldInfo, MeldKind, ResolvedMentsu, WaitKind, WinningInterpretation,
    enumerate_winning_interpretations,
};
pub use dp_distance::{
    DIST_INF, DISTANCE_ABSENT, DISTANCE_UNREACHABLE, NUM_DISTANCE_FAMILIES, PrivateDistanceResult,
    compute_private_distances_meld_only, compute_private_distances_meld_only_for_players,
    compute_private_distances_public_capped, compute_zero_table_wait_mask,
};
pub use score::{
    AgariScore, PaoLiability, ceil100, compute_hand_points, compute_hand_points_for_rules,
    score_agari, settle_hora_deltas, settle_hora_deltas_for_table,
};
pub use shanten::{
    ShantenAndUkeire, ShantenBreakdown, chiitoitsu_shanten, compute_shanten,
    compute_shanten_and_ukeire, compute_shanten_and_ukeire_for_players, compute_shanten_breakdown,
    compute_shanten_breakdown_for_players, compute_shanten_for_players, kokushi_shanten,
    normal_shanten, normal_shanten_for_players, tenpai_discards_mask,
    tenpai_discards_mask_for_players, tenpai_waits_mask, tenpai_waits_mask_for_players,
};
pub use tile::{HandCounts, MjaiTile, Tile34, Tile136};
pub use yaku::{AgariContext, ScoringRules, Yaku};

#[cfg(test)]
mod tests;
