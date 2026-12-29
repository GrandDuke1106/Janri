//! Variance-reduced 4-seat symmetric duplicate wall evaluator (`evaluate_duplicate_4seat`)
//! with full per-round tactical telemetry (`TacticalStats`), optional Challenger selective
//! blind posterior search (`challenger_search`), zero-retraining conditioning ablation
//! (`anchor_zero_cond`), and GitHub Markdown `<details>` table rendering.
//!
//! For each `wall_seed`, runs 4 paired Hanchan games rotating `candidate` across East-1 seats `0, 1, 2, 3`
//! against 3 `baseline` opponents while dealing the exact same deterministic 136-tile wall at every
//! `(round_number, honba)` coordinate. Eliminates initial deal luck and seat-wind/tie-break asymmetry,
//! achieving exact zero-bias symmetry (`mean_utility == 0.0`, `mean_rank == 2.50`, `paired_se == 0.0`,
//! and identical Challenger vs Anchor tactical rates) whenever `candidate == baseline`.


mod stats;
mod v1_eval;
mod v2_eval;

pub use stats::{DuplicateConfig, DuplicateReport, TacticalStats};
pub(crate) use stats::{
    GOLDEN_GAMMA, SideStatsAccum, SingleDuplicateGameResult, aggregate_duplicate_outcomes,
    compute_final_exact_scores, push_aivat_13tile_obs_quad, push_aivat_13tile_v2_obs_quad,
    reconstruct_seat_rank_probs, record_kyoku_tactical_stats, score_aivat_tuple_outputs,
    score_aivat_tuple_v2_outputs,
};
pub(crate) use v1_eval::{
    AIVAT_FLUSH_THRESHOLD_TABLES, ActiveDuplicateTable, MAX_CONCURRENT_DUPLICATE_GAMES,
    PendingDupDecision, advance_duplicate_table_to_neural,
    finalize_duplicate_table, forward_dup_chunked, init_duplicate_table, play_duplicate_game,
};
pub(crate) use v2_eval::{SharedV2DupProgress, play_duplicate_v2_or_crossgen_indices};

use crate::batcher::BatchClient;
use janri_nn::ModelGeneration;
use rayon::prelude::*;
use v1_eval::evaluate_duplicate_rolling_vectorized;
use v2_eval::play_duplicate_v2_or_crossgen_with_claim;

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets (`4 * cfg.num_wall_sets` total Hanchan games) in vectorized multi-table lockstep.
pub fn evaluate_duplicate_4seat(
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> DuplicateReport {
    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let n = cfg.num_wall_sets;
    if n == 0 {
        let neutral_rank = if is_sanma { 2.0 } else { 2.5 };
        let neutral_rates = if is_sanma {
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]
        } else {
            [0.25; 4]
        };
        return DuplicateReport {
            num_wall_sets: 0,
            total_games: 0,
            mean_utility: 0.0,
            paired_se_utility: 0.0,
            ci95_utility: (0.0, 0.0),
            aivat_utility: 0.0,
            paired_se_aivat_utility: 0.0,
            ci95_aivat_utility: (0.0, 0.0),
            mean_rank: neutral_rank,
            paired_se_rank: 0.0,
            ci95_rank: (neutral_rank, neutral_rank),
            rank_rates: neutral_rates,
            tenhou_7dan_pt_ev: 0.0,
            paired_se_tenhou_7dan_pt: 0.0,
            ci95_tenhou_7dan_pt: (0.0, 0.0),
            aivat_tenhou_7dan_pt_ev: 0.0,
            paired_se_aivat_tenhou_7dan_pt: 0.0,
            ci95_aivat_tenhou_7dan_pt: (0.0, 0.0),
            majsoul_pt_ev: 0.0,
            paired_se_majsoul_pt: 0.0,
            ci95_majsoul_pt: (0.0, 0.0),
            m_league_pt_ev: 0.0,
            paired_se_m_league_pt: 0.0,
            ci95_m_league_pt: (0.0, 0.0),
            anchor_zero_cond: cfg.anchor_zero_cond,
            challenger_non_forced_decisions: 0,
            challenger_search_triggered_decisions: 0,
            search_trigger_rate: 0.0,
            challenger_stats: SideStatsAccum::default().finalize_for_players(is_sanma),
            anchor_stats: SideStatsAccum::default().finalize_for_players(is_sanma),
        };
    }

    let total_games = p_cnt * n;
    let is_any_v2 = candidate.engine().generation() == ModelGeneration::V2
        || baseline.engine().generation() == ModelGeneration::V2;

    let raw_outcomes: Vec<SingleDuplicateGameResult> = if is_any_v2 {
        let indices: Vec<usize> = (0..total_games).collect();
        let pairs = play_duplicate_v2_or_crossgen_indices(
            &indices,
            candidate.engine(),
            baseline.engine(),
            cfg,
        );
        pairs.into_iter().map(|(_, r)| r).collect()
    } else {
        let use_search = cfg
            .challenger_search
            .as_ref()
            .is_some_and(|s| s.sampler.num_worlds > 0);
        if use_search {
            (0..total_games)
                .into_par_iter()
                .map(|flat_idx| {
                    let set_idx = flat_idx / p_cnt;
                    let cand_seat = (flat_idx % p_cnt) as u8;
                    let wall_seed = cfg
                        .base_seed
                        .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                    play_duplicate_game(wall_seed, cand_seat, candidate, baseline, cfg)
                })
                .collect()
        } else {
            evaluate_duplicate_rolling_vectorized(total_games, candidate, baseline, cfg)
        }
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets (`4 * cfg.num_wall_sets` total Hanchan games) sharded across one or more
/// independent `(cand_client, base_client)` device pairs.
pub fn evaluate_duplicate_4seat_sharded(
    shards: &[(&BatchClient, &BatchClient)],
    cfg: &DuplicateConfig,
) -> DuplicateReport {
    assert!(
        !shards.is_empty(),
        "evaluate_duplicate_4seat_sharded requires >= 1 shard"
    );
    let n = cfg.num_wall_sets;
    if shards.len() == 1 || n == 0 {
        return evaluate_duplicate_4seat(shards[0].0, shards[0].1, cfg);
    }

    let p_cnt = cfg.ruleset.active_players();
    let total_games = p_cnt * n;
    let is_any_v2 = shards.iter().any(|(c, b)| {
        c.engine().generation() == ModelGeneration::V2
            || b.engine().generation() == ModelGeneration::V2
    });
    let use_search = cfg
        .challenger_search
        .as_ref()
        .is_some_and(|s| s.sampler.num_worlds > 0);

    let raw_outcomes: Vec<SingleDuplicateGameResult> = if is_any_v2 {
        let next_flat = std::sync::atomic::AtomicUsize::new(0);
        let progress = SharedV2DupProgress::new(total_games);
        let est_per_shard = total_games.div_ceil(shards.len()).max(1);
        let mut pairs: Vec<(usize, SingleDuplicateGameResult)> = std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(shards.len());
            for &(cand_cli, base_cli) in shards {
                let next_ref = &next_flat;
                let prog_ref = &progress;
                handles.push(sc.spawn(move || {
                    play_duplicate_v2_or_crossgen_with_claim(
                        est_per_shard,
                        || {
                            let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            (idx < total_games).then_some(idx)
                        },
                        cand_cli.engine(),
                        base_cli.engine(),
                        cfg,
                        Some(prog_ref),
                    )
                }));
            }
            let mut all = Vec::with_capacity(total_games);
            for h in handles {
                all.extend(h.join().expect("V2 duplicate eval shard thread panicked"));
            }
            all
        });
        pairs.sort_unstable_by_key(|(f_idx, _)| *f_idx);
        pairs.into_iter().map(|(_, r)| r).collect()
    } else if use_search {
        (0..total_games)
            .into_par_iter()
            .map(|flat_idx| {
                let (cand_cli, base_cli) = shards[flat_idx % shards.len()];
                let set_idx = flat_idx / p_cnt;
                let cand_seat = (flat_idx % p_cnt) as u8;
                let wall_seed = cfg
                    .base_seed
                    .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                play_duplicate_game(wall_seed, cand_seat, cand_cli, base_cli, cfg)
            })
            .collect()
    } else {
        let num_shards = shards.len();
        let base_ws = n / num_shards;
        let rem_ws = n % num_shards;
        let mut ranges = Vec::with_capacity(num_shards);
        let mut cur = 0usize;
        for s_idx in 0..num_shards {
            let len = base_ws + usize::from(s_idx < rem_ws);
            ranges.push((cur, cur + len));
            cur += len;
        }
        std::thread::scope(|sc| {
            let mut handles = Vec::with_capacity(num_shards);
            for (&(cand_cli, base_cli), (ws_start, ws_end)) in shards.iter().zip(ranges) {
                if ws_start >= ws_end {
                    continue;
                }
                let sub_ws = ws_end - ws_start;
                let sub_cfg = DuplicateConfig {
                    num_wall_sets: sub_ws,
                    base_seed: cfg
                        .base_seed
                        .wrapping_add((ws_start as u64).wrapping_mul(GOLDEN_GAMMA)),
                    ..*cfg
                };
                handles.push(sc.spawn(move || {
                    evaluate_duplicate_rolling_vectorized(
                        p_cnt * sub_ws,
                        cand_cli,
                        base_cli,
                        &sub_cfg,
                    )
                }));
            }
            let mut all = Vec::with_capacity(total_games);
            for h in handles {
                all.extend(h.join().expect("V1 duplicate eval shard thread panicked"));
            }
            all
        })
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}
