use super::stats::{
    DuplicateConfig, GOLDEN_GAMMA, SideStatsAccum, SingleDuplicateGameResult,
    compute_final_exact_scores, push_aivat_13tile_obs_quad, push_aivat_13tile_v2_obs_quad,
    reconstruct_seat_rank_probs, record_kyoku_tactical_stats, score_aivat_tuple_outputs,
    score_aivat_tuple_v2_outputs,
};
use crate::buffer::compute_terminal_v_dp;
use crate::v2_runner::{
    DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES, V2MultiEngineRingPool, apply_stepper_tick_actions,
};
use janri_core::{
    Action, DecisionPhase, GameState, KyokuState, LegalActionMask, RankWeights, V2Action,
    V2LegalMask, V2RewardCond, V2TableStepper, Wall,
};
use janri_nn::{InferenceEngine, ModelGeneration, V2InferenceOutput, select_v2_greedy_with_gating};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::PosteriorSearchEngine;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

struct SharedV2DupProgressState {
    last_report_t: std::time::Instant,
    last_reported_done: usize,
    done_n: usize,
    live_th7d_sum: f64,
    live_rank_sum: f64,
}

pub(crate) struct SharedV2DupProgress {
    eval_start_t: std::time::Instant,
    total_n: usize,
    state: parking_lot::Mutex<SharedV2DupProgressState>,
}

impl SharedV2DupProgress {
    pub(crate) fn new(total_n: usize) -> Self {
        let now = std::time::Instant::now();
        Self {
            eval_start_t: now,
            total_n,
            state: parking_lot::Mutex::new(SharedV2DupProgressState {
                last_report_t: now,
                last_reported_done: 0,
                done_n: 0,
                live_th7d_sum: 0.0,
                live_rank_sum: 0.0,
            }),
        }
    }

    pub(crate) fn record_and_maybe_report(&self, th7d: f64, rank: f64) {
        let mut st = self.state.lock();
        st.done_n += 1;
        st.live_th7d_sum += th7d;
        st.live_rank_sum += rank;
        if self.total_n >= 200
            && st.done_n > st.last_reported_done
            && st.last_report_t.elapsed().as_secs() >= 30
        {
            let done_n = st.done_n;
            let total_n = self.total_n;
            let elapsed_s = self.eval_start_t.elapsed().as_secs_f64().max(1e-6);
            let gps = done_n as f64 / elapsed_s;
            let rem_min = if gps > 1e-9 {
                (total_n.saturating_sub(done_n) as f64 / gps) / 60.0
            } else {
                0.0
            };
            eprintln!(
                "[janri-v2-eval] {done_n}/{total_n} games ({:.1}%) | {gps:.2} games/s | ETA {rem_min:.1}m | Tenhou 7d (raw) = {:+.2} pt | rank = {:.4}",
                100.0 * done_n as f64 / total_n as f64,
                st.live_th7d_sum / done_n as f64,
                st.live_rank_sum / done_n as f64,
            );
            st.last_reported_done = done_n;
            st.last_report_t = std::time::Instant::now();
        }
    }
}

/// Vectorized stateful `RingHistory` + Cross-Generation (`V2 vs V2`, `V2 vs V1`, `V1 vs V2`)
/// 4-seat symmetric duplicate evaluator over an arbitrary list of `flat_indices` (`flat_idx = 4 * wall_set_idx + cand_seat`),
/// shared seamlessly by single-node `evaluate_duplicate_4seat` and distributed `WorkerCoordinator / run_worker`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn play_duplicate_v2_or_crossgen_indices(
    flat_indices: &[usize],
    cand_eng: &Arc<InferenceEngine>,
    base_eng: &Arc<InferenceEngine>,
    cfg: &DuplicateConfig,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if flat_indices.is_empty() {
        return Vec::new();
    }
    let mut iter = flat_indices.iter().copied();
    play_duplicate_v2_or_crossgen_with_claim(
        flat_indices.len(),
        || iter.next(),
        cand_eng,
        base_eng,
        cfg,
        None,
    )
}

#[allow(clippy::needless_range_loop)]
pub(super) fn play_duplicate_v2_or_crossgen_with_claim(
    est_games: usize,
    mut claim_next_flat_idx: impl FnMut() -> Option<usize>,
    cand_eng: &Arc<InferenceEngine>,
    base_eng: &Arc<InferenceEngine>,
    cfg: &DuplicateConfig,
    shared_progress: Option<&SharedV2DupProgress>,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if est_games == 0 {
        return Vec::new();
    }

    struct ActiveV2DupTable {
        flat_idx: usize,
        wall_seed: u64,
        cand_seat: u8,
        seat_engines: [Arc<InferenceEngine>; 4],
        is_v2_seat: [bool; 4],
        ring_slots: [Option<u32>; 4],
        game: GameState,
        stepper: V2TableStepper,
        kyoku_start_scores: [i32; 4],
        cur_round_number: u8,
        safety_ticks: usize,
        cand_non_forced_decisions: usize,
        cand_search_triggered_decisions: usize,
        aivat_v1_obs: Vec<PublicObs>,
        aivat_v2_obs: Vec<V2EntityObs>,
        cand_accum: SideStatsAccum,
        anchor_accum: SideStatsAccum,
    }

    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let cand_rw = cfg.ruleset.rank_weights;
    let cand_cond = V2RewardCond::from_rules(&cfg.ruleset);
    let base_rw = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };
    let base_cond = if cfg.anchor_zero_cond {
        if is_sanma {
            V2RewardCond::TENHOU_SANMA_ORIGIN
        } else {
            V2RewardCond::TENHOU_ORIGIN
        }
    } else {
        cand_cond
    };
    let base_is_v2 = base_eng.generation() == ModelGeneration::V2;
    let v2_search_cfg = cfg
        .challenger_search
        .filter(|sc| sc.sampler.num_worlds > 0 && cand_eng.generation() == ModelGeneration::V2);

    let cand_is_v2 = cand_eng.generation() == ModelGeneration::V2;
    let v2_seats_cand = if cand_is_v2 {
        if base_is_v2 && Arc::ptr_eq(cand_eng, base_eng) {
            p_cnt
        } else {
            1
        }
    } else {
        0
    };
    let v2_seats_base = if base_is_v2 && !Arc::ptr_eq(cand_eng, base_eng) {
        p_cnt.saturating_sub(1)
    } else {
        0
    };
    let max_v2_seats_per_eng = v2_seats_cand.max(v2_seats_base).max(1);
    let table_cap = if v2_search_cfg.is_some() {
        DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES
    } else {
        (DEFAULT_CONCURRENT_V2_SELF_PLAY_TABLES * 4) / max_v2_seats_per_eng
    };
    let max_slots = est_games.max(1).min(table_cap.max(1));
    // Pre-reserve all user `RingPool` slots upfront so `v2_reserved_user_slots` sits strictly
    // above every concurrent duplicate table slot, allowing triggered Challenger searches to
    // clone directly on-GPU into ephemeral slots with zero PCIe KV traffic.
    if cand_is_v2 {
        let reserve_cand = (max_slots * v2_seats_cand + 8)
            .div_ceil(32)
            .saturating_mul(32)
            .max(32);
        cand_eng.v2_pool_init(reserve_cand);
    }
    if base_is_v2 && !Arc::ptr_eq(cand_eng, base_eng) {
        let reserve_base = (max_slots * v2_seats_base + 8)
            .div_ceil(32)
            .saturating_mul(32)
            .max(32);
        base_eng.v2_pool_init(reserve_base);
    }
    let mut ring_pool = V2MultiEngineRingPool::new();
    let aivat_v2_slot = if base_is_v2 {
        ring_pool.acquire_slot(base_eng)
    } else {
        None
    };

    let mut slots: Vec<Option<ActiveV2DupTable>> = (0..max_slots).map(|_| None).collect();
    let mut exhausted = false;
    let mut active_count = 0usize;
    let mut finished_tables: Vec<ActiveV2DupTable> = Vec::with_capacity(est_games);
    let local_prog = shared_progress
        .is_none()
        .then(|| SharedV2DupProgress::new(est_games));
    let prog = shared_progress.or(local_prog.as_ref()).unwrap();

    let cand_eval_alpha = cand_eng.config().v2_eval_alpha.clamp(1e-5, 1.0);
    let base_eval_alpha = base_eng.config().v2_eval_alpha.clamp(1e-5, 1.0);
    let spawn_dup_table =
        |flat_idx: usize, ring_pool: &mut V2MultiEngineRingPool| -> ActiveV2DupTable {
            let set_idx = flat_idx / p_cnt;
            let cand_seat = (flat_idx % p_cnt) as u8;
            let wall_seed = cfg
                .base_seed
                .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
            let game = GameState::new(cfg.ruleset, wall_seed);
            let seat_engines: [Arc<InferenceEngine>; 4] = std::array::from_fn(|s| {
                if s as u8 == cand_seat {
                    Arc::clone(cand_eng)
                } else {
                    Arc::clone(base_eng)
                }
            });
            let is_v2_seat: [bool; 4] = std::array::from_fn(|s| {
                s < p_cnt && seat_engines[s].generation() == ModelGeneration::V2
            });
            let ring_slots: [Option<u32>; 4] = std::array::from_fn(|s| {
                if s < p_cnt {
                    ring_pool.acquire_slot(&seat_engines[s])
                } else {
                    None
                }
            });
            let stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
            let kyoku_start_scores = game.kyoku.scores;
            let cur_round_number = game.round_number;

            let mut aivat_v1_obs = Vec::new();
            let mut aivat_v2_obs = Vec::new();
            let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
            if base_is_v2 {
                push_aivat_13tile_v2_obs_quad(
                    &mut aivat_v2_obs,
                    game.rules,
                    0,
                    0,
                    0,
                    game.scores,
                    game.table_history,
                    &wall0,
                    cand_seat,
                    base_cond,
                    base_eval_alpha,
                );
            } else {
                push_aivat_13tile_obs_quad(
                    &mut aivat_v1_obs,
                    game.rules,
                    0,
                    0,
                    0,
                    game.scores,
                    game.table_history,
                    &wall0,
                    cand_seat,
                );
            }

            ActiveV2DupTable {
                flat_idx,
                wall_seed,
                cand_seat,
                seat_engines,
                is_v2_seat,
                ring_slots,
                game,
                stepper,
                kyoku_start_scores,
                cur_round_number,
                safety_ticks: 0,
                cand_non_forced_decisions: 0,
                cand_search_triggered_decisions: 0,
                aivat_v1_obs,
                aivat_v2_obs,
                cand_accum: SideStatsAccum::default(),
                anchor_accum: SideStatsAccum::default(),
            }
        };

    loop {
        if !exhausted {
            for s_opt in &mut slots {
                if s_opt.is_none() {
                    if let Some(f_idx) = claim_next_flat_idx() {
                        *s_opt = Some(spawn_dup_table(f_idx, &mut ring_pool));
                        active_count += 1;
                    } else {
                        exhausted = true;
                        break;
                    }
                }
            }
        }
        if active_count == 0 {
            break;
        }

        // Settle completed kyokus (with synchronized `(round_number, honba)` walls) & retire finished games
        for s_opt in &mut slots {
            let mut game_done = false;
            if let Some(tbl) = s_opt.as_mut() {
                while !tbl.game.is_game_over
                    && tbl.game.kyoku.phase == DecisionPhase::Finished
                    && tbl.stepper.pending_v2_frames_mask() == 0
                    && tbl.stepper.pending_v1_actions_mask() == 0
                {
                    let outcome = tbl
                        .game
                        .kyoku
                        .outcome
                        .clone()
                        .expect("finished kyoku has outcome");
                    record_kyoku_tactical_stats(
                        &tbl.game.kyoku,
                        tbl.cur_round_number,
                        tbl.kyoku_start_scores,
                        &outcome,
                        tbl.cand_seat,
                        &mut tbl.cand_accum,
                        &mut tbl.anchor_accum,
                    );

                    tbl.game.scores = tbl.game.kyoku.scores;
                    tbl.game.kyotaku = tbl.game.kyoku.kyotaku;
                    tbl.game
                        .kyoku
                        .record_completed_into_history(&mut tbl.game.table_history);
                    if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
                        &tbl.game.rules,
                        tbl.game.round_number,
                        tbl.game.honba,
                        tbl.game.kyotaku,
                        tbl.game.scores,
                        &outcome,
                    ) {
                        tbl.game.round_number = nr;
                        tbl.game.honba = nh;
                        tbl.game.kyotaku = nk;
                        tbl.game.kyoku_counter += 1;
                        let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
                        let synced_wall =
                            Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
                        if base_is_v2 {
                            push_aivat_13tile_v2_obs_quad(
                                &mut tbl.aivat_v2_obs,
                                tbl.game.rules,
                                nr,
                                nh,
                                nk,
                                sc,
                                tbl.game.table_history,
                                &synced_wall,
                                tbl.cand_seat,
                                base_cond,
                                base_eval_alpha,
                            );
                        } else {
                            push_aivat_13tile_obs_quad(
                                &mut tbl.aivat_v1_obs,
                                tbl.game.rules,
                                nr,
                                nh,
                                nk,
                                sc,
                                tbl.game.table_history,
                                &synced_wall,
                                tbl.cand_seat,
                            );
                        }
                        let mut next_k = KyokuState::new_with_wall(
                            tbl.game.rules,
                            nr / p_u8,
                            nr % p_u8,
                            nh,
                            nk,
                            sc,
                            synced_wall,
                        );
                        next_k.table_history = tbl.game.table_history;
                        tbl.game.kyoku = next_k;
                        tbl.kyoku_start_scores = tbl.game.kyoku.scores;
                        tbl.cur_round_number = tbl.game.round_number;
                        for s in 0..4 {
                            if let Some(rslot) = tbl.ring_slots[s] {
                                tbl.seat_engines[s].v2_pool_reset_slots(&[rslot]);
                            }
                        }
                        tbl.stepper = V2TableStepper::new(&tbl.game.kyoku, tbl.is_v2_seat);
                    } else {
                        tbl.game.is_game_over = true;
                        let (ranks, utils) = tbl
                            .game
                            .rules
                            .settle_final_game(tbl.game.scores, tbl.game.kyotaku);
                        tbl.game.final_ranks = Some(ranks);
                        tbl.game.final_utilities = Some(utils);
                    }
                }

                if tbl.game.is_game_over {
                    game_done = true;
                } else {
                    tbl.safety_ticks += 1;
                    assert!(
                        tbl.safety_ticks <= 50_000,
                        "Cross-gen duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 ticks",
                        tbl.wall_seed,
                        tbl.cand_seat
                    );
                }
            }
            if game_done {
                let done = s_opt.take().unwrap();
                for s in 0..4 {
                    ring_pool.release_slot(&done.seat_engines[s], done.ring_slots[s]);
                }
                let all_v_dp =
                    compute_terminal_v_dp(&done.game.rules, done.game.scores, done.game.kyotaku);
                let probs =
                    reconstruct_seat_rank_probs(all_v_dp[done.cand_seat as usize], is_sanma);
                let rank_i = probs[0] * 1.0 + probs[1] * 2.0 + probs[2] * 3.0 + probs[3] * 4.0;
                let th7d_i = if is_sanma {
                    90.0 * probs[0] + 22.5 * probs[1] - 112.5 * probs[2]
                } else {
                    90.0 * probs[0] + 45.0 * probs[1] - 135.0 * probs[3]
                };
                prog.record_and_maybe_report(th7d_i, rank_i);
                active_count -= 1;
                finished_tables.push(done);
            }
        }
        if active_count == 0 && exhausted {
            break;
        }
        if slots.iter().all(Option::is_none) {
            continue;
        }

        let mut chosen_v2_by_tbl: Vec<[Option<V2Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut chosen_v1_by_tbl: Vec<[Option<Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut cand_nf_inc: Vec<usize> = vec![0; slots.len()];
        let mut cand_st_inc: Vec<usize> = vec![0; slots.len()];

        // Encode all pending V2 frames using each engine's persisted `v2_eval_alpha` & V1 actions in parallel
        struct DupV2Req {
            table_idx: usize,
            seat: u8,
            ring_slot: u32,
            awaiting_dmk: bool,
            mask: V2LegalMask,
            cond: V2RewardCond,
            obs: V2EntityObs,
        }
        struct DupV1Req {
            table_idx: usize,
            seat: u8,
            is_cand: bool,
            mask: LegalActionMask,
            rw: RankWeights,
            pub_obs: PublicObs,
        }

        #[allow(clippy::type_complexity)]
        let encoded: Vec<(
            Vec<(usize, Arc<InferenceEngine>, DupV2Req)>,
            Vec<(usize, Arc<InferenceEngine>, DupV1Req)>,
        )> = slots
            .par_iter()
            .enumerate()
            .filter_map(|(t_idx, s_opt)| {
                let tbl = s_opt.as_ref()?;
                let awaiting_dmk = tbl.stepper.is_awaiting_daiminkan_noop();
                let mut v2_reqs = Vec::with_capacity(4);
                let mut v1_reqs = Vec::with_capacity(2);
                for seat in 0..4u8 {
                    let s = seat as usize;
                    let is_cand = seat == tbl.cand_seat;
                    let rw = if is_cand { cand_rw } else { base_rw };
                    let cond = if is_cand { cand_cond } else { base_cond };
                    let eng = Arc::clone(&tbl.seat_engines[s]);
                    let ptr_k = Arc::as_ptr(&eng) as usize;
                    if tbl.stepper.has_pending_v2_frame(seat) {
                        let mask = tbl.stepper.pending_v2_legal_mask(&tbl.game.kyoku, seat);
                        let obs = V2EntityObs::encode(
                            &tbl.game.kyoku,
                            seat,
                            cond,
                            if is_cand {
                                cand_eval_alpha
                            } else {
                                base_eval_alpha
                            },
                            awaiting_dmk,
                        );
                        v2_reqs.push((
                            ptr_k,
                            eng,
                            DupV2Req {
                                table_idx: t_idx,
                                seat,
                                ring_slot: tbl.ring_slots[s].unwrap(),
                                awaiting_dmk,
                                mask,
                                cond,
                                obs,
                            },
                        ));
                    } else if tbl.stepper.has_pending_v1_action(seat) {
                        let mask = tbl.game.kyoku.legal_actions(seat);
                        if !mask.is_empty() {
                            let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
                            v1_reqs.push((
                                ptr_k,
                                eng,
                                DupV1Req {
                                    table_idx: t_idx,
                                    seat,
                                    is_cand,
                                    mask,
                                    rw,
                                    pub_obs,
                                },
                            ));
                        }
                    }
                }
                Some((v2_reqs, v1_reqs))
            })
            .collect();

        let mut v2_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<DupV2Req>)> = HashMap::new();
        let mut v1_groups: HashMap<(usize, bool), (Arc<InferenceEngine>, Vec<DupV1Req>)> =
            HashMap::new();
        for (v2s, v1s) in encoded {
            for (k, eng, r) in v2s {
                v2_groups
                    .entry(k)
                    .or_insert_with(|| (eng, Vec::new()))
                    .1
                    .push(r);
            }
            for (k, eng, r) in v1s {
                if r.mask.is_forced() {
                    // Skip V1 neural forward on single-action forced moves
                    v1_groups
                        .entry((0, false))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                } else {
                    v1_groups
                        .entry((k, r.is_cand))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                }
            }
        }

        let mut cand_search_jobs: Vec<(DupV2Req, V2InferenceOutput)> = Vec::new();
        for (_, (eng, reqs)) in v2_groups {
            let b = reqs.len();
            let mut rslots = Vec::with_capacity(b);
            let mut frames = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut conds = Vec::with_capacity(b);
            for r in &reqs {
                rslots.push(r.ring_slot);
                frames.push(r.obs);
                masks.push(r.mask);
                conds.push(r.cond);
            }
            let outs = eng.v2_pool_forward_batch(&rslots, true, &frames, None, &masks, &conds);
            for (r, out) in reqs.into_iter().zip(outs) {
                if let Some(tbl) = slots[r.table_idx].as_ref() {
                    let is_cand = tbl.cand_seat == r.seat;
                    if !r.mask.is_forced() && is_cand {
                        cand_nf_inc[r.table_idx] += 1;
                    }
                    if is_cand && v2_search_cfg.is_some() {
                        cand_search_jobs.push((r, out));
                        continue;
                    }
                    let seat_gating = if is_cand {
                        cfg.gating
                    } else {
                        cfg.anchor_gating
                    };
                    let act = select_v2_greedy_with_gating(
                        &tbl.game.kyoku,
                        r.seat,
                        r.mask,
                        &out,
                        seat_gating,
                    );
                    chosen_v2_by_tbl[r.table_idx][r.seat as usize] = Some(act);
                } else {
                    chosen_v2_by_tbl[r.table_idx][r.seat as usize] =
                        Some(out.greedy_action(r.mask));
                }
            }
        }

        if let (Some(scfg), false) = (v2_search_cfg.as_ref(), cand_search_jobs.is_empty()) {
            let searched: Vec<(usize, u8, V2Action, bool)> = cand_search_jobs
                .into_par_iter()
                .map(|(r, out)| {
                    let tbl = slots[r.table_idx].as_ref().expect("active duplicate table");
                    let res = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
                        cand_eng,
                        r.ring_slot,
                        out,
                        &tbl.game.kyoku,
                        r.seat,
                        r.mask,
                        r.awaiting_dmk,
                        r.cond,
                        cand_eval_alpha,
                        cfg.gating,
                        scfg,
                    );
                    (
                        r.table_idx,
                        r.seat,
                        res.chosen_action,
                        res.num_worlds_evaluated > 0,
                    )
                })
                .collect();
            for (t_idx, c_seat, act, is_trig) in searched {
                chosen_v2_by_tbl[t_idx][c_seat as usize] = Some(act);
                if is_trig {
                    cand_st_inc[t_idx] += 1;
                }
            }
        }

        for ((ptr_k, is_cand), (eng, reqs)) in v1_groups {
            if ptr_k == 0 {
                for r in reqs {
                    chosen_v1_by_tbl[r.table_idx][r.seat as usize] = r.mask.first_action();
                }
                continue;
            }
            let b = reqs.len();
            let mut pubs = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut rws = Vec::with_capacity(b);
            for r in &reqs {
                pubs.push(r.pub_obs.clone());
                masks.push(r.mask);
                rws.push(r.rw);
            }
            let gating = if is_cand {
                cfg.gating
            } else {
                cfg.anchor_gating
            };
            let outs = eng.forward_batch(&pubs, None, &masks, &rws, gating);
            for (r, out) in reqs.into_iter().zip(outs) {
                if r.is_cand {
                    cand_nf_inc[r.table_idx] += 1;
                }
                chosen_v1_by_tbl[r.table_idx][r.seat as usize] = Some(out.greedy_action(r.mask));
            }
        }

        slots
            .par_iter_mut()
            .zip(
                chosen_v2_by_tbl
                    .into_par_iter()
                    .zip(chosen_v1_by_tbl.into_par_iter())
                    .zip(cand_nf_inc.into_par_iter().zip(cand_st_inc.into_par_iter())),
            )
            .for_each(|(s_opt, ((cv2, cv1), (nf, st)))| {
                if let Some(tbl) = s_opt.as_mut() {
                    tbl.cand_non_forced_decisions += nf;
                    tbl.cand_search_triggered_decisions += st;
                    apply_stepper_tick_actions(&mut tbl.stepper, &mut tbl.game.kyoku, &cv2, &cv1)
                        .expect("duplicate legal stepper tick must succeed");
                }
            });
    }

    finished_tables.sort_by_key(|t| t.flat_idx);

    // Batch-evaluate 13-tile N-hand rotation AIVAT across all finished duplicate games.
    let mut aivat_corrs: Vec<(f64, f64)> = vec![(0.0, 0.0); finished_tables.len()];
    if base_is_v2 {
        let a_slot = aivat_v2_slot.unwrap_or(0);
        base_eng.v2_pool_init((a_slot as usize) + 1);
        base_eng.v2_pool_reset_slots(&[a_slot]);
        let mut flat_v2_obs = Vec::new();
        let mut tuple_meta = Vec::new();
        for (idx, tbl) in finished_tables.iter().enumerate() {
            let n_q = tbl.aivat_v2_obs.len() / p_cnt;
            for _ in 0..n_q {
                tuple_meta.push((idx, tbl.cand_seat));
            }
            flat_v2_obs.extend_from_slice(&tbl.aivat_v2_obs);
        }
        // `384 = 128 * 3 = 96 * 4`, divisible by both 3P and 4P tuple sizes
        const CHUNK: usize = 384;
        let mut start = 0usize;
        let mut q_cur = 0usize;
        while start < flat_v2_obs.len() {
            let end = (start + CHUNK).min(flat_v2_obs.len());
            let len = end - start;
            let slot_vec = vec![a_slot; len];
            let mask_vec = vec![V2LegalMask::NOOP_ONLY; len];
            let cond_vec = vec![base_cond; len];
            let outs = base_eng.v2_pool_forward_batch(
                &slot_vec,
                false, // commit = false keeps `a_slot` at `total_steps = 0` for every item
                &flat_v2_obs[start..end],
                None,
                &mask_vec,
                &cond_vec,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_meta[q_cur];
                q_cur += 1;
                let (du, dth) = score_aivat_tuple_v2_outputs(chunk, c_seat, is_sanma, cand_cond);
                aivat_corrs[idx].0 += du;
                aivat_corrs[idx].1 += dth;
            }
            start = end;
        }
    } else {
        let mut flat_v1_obs = Vec::new();
        let mut tuple_meta = Vec::new();
        for (idx, tbl) in finished_tables.iter().enumerate() {
            let n_q = tbl.aivat_v1_obs.len() / p_cnt;
            for _ in 0..n_q {
                tuple_meta.push((idx, tbl.cand_seat));
            }
            flat_v1_obs.extend_from_slice(&tbl.aivat_v1_obs);
        }
        const CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; CHUNK];
        let rws = [cand_rw; CHUNK];
        let mut start = 0usize;
        let mut q_cur = 0usize;
        while start < flat_v1_obs.len() {
            let end = (start + CHUNK).min(flat_v1_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_v1_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                cfg.anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_meta[q_cur];
                q_cur += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                aivat_corrs[idx].0 += du;
                aivat_corrs[idx].1 += dth;
            }
            start = end;
        }
    }
    ring_pool.release_slot(base_eng, aivat_v2_slot);
    ring_pool.clear_all();
    cand_eng.v2_pool_clear();
    base_eng.v2_pool_clear();

    finished_tables
        .into_iter()
        .zip(aivat_corrs)
        .map(|(mut tbl, (au_corr, ath_corr))| {
            let all_v_dp =
                compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let exact_final_scores =
                compute_final_exact_scores(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let start_score_f = tbl.game.rules.start_score as f64;
            let mut cand_probs_out = [0.25_f64; 4];

            for (s, &v_dp) in all_v_dp[..p_cnt].iter().enumerate() {
                let probs = reconstruct_seat_rank_probs(v_dp, is_sanma);
                let acc = if s == tbl.cand_seat as usize {
                    cand_probs_out = probs;
                    &mut tbl.cand_accum
                } else {
                    &mut tbl.anchor_accum
                };
                acc.games += 1;
                for (dst, &p) in acc.rank_counts.iter_mut().zip(probs.iter()) {
                    *dst += p;
                }
                if tbl.game.scores[s] < 0 {
                    acc.tobi_count += 1;
                }
                acc.game_delta_score_sum += exact_final_scores[s] - start_score_f;
            }

            let c_idx = tbl.cand_seat as usize;
            let util = tbl.game.final_utilities.unwrap()[c_idx];
            let rank_1based = 1.0 * cand_probs_out[0]
                + 2.0 * cand_probs_out[1]
                + 3.0 * cand_probs_out[2]
                + 4.0 * cand_probs_out[3];

            (
                tbl.flat_idx,
                SingleDuplicateGameResult {
                    cand_rank_1based: rank_1based,
                    cand_rank_probs: cand_probs_out,
                    cand_final_utility: util,
                    cand_aivat_u_corr: au_corr,
                    cand_aivat_th_corr: ath_corr,
                    cand_non_forced_decisions: tbl.cand_non_forced_decisions,
                    cand_search_triggered_decisions: tbl.cand_search_triggered_decisions,
                    cand_accum: tbl.cand_accum,
                    anchor_accum: tbl.anchor_accum,
                },
            )
        })
        .collect()
}
