use super::stats::{
    DuplicateConfig, GOLDEN_GAMMA, SideStatsAccum, SingleDuplicateGameResult,
    compute_final_exact_scores, push_aivat_13tile_obs_quad,
    reconstruct_seat_rank_probs, record_kyoku_tactical_stats, score_aivat_tuple_outputs,
};
use crate::batcher::BatchClient;
use crate::buffer::compute_terminal_v_dp;
use janri_core::{
    Action, DecisionPhase, GameState, KyokuState, LegalActionMask, RankWeights,
    Wall,
};
use janri_nn::InferenceGatingConfig;
use janri_obs::PublicObs;
use janri_search::PosteriorSearchEngine;
use rayon::prelude::*;

pub(crate) fn play_duplicate_game(
    wall_seed: u64,
    cand_seat: u8,
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> SingleDuplicateGameResult {
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let is_sanma = cfg.ruleset.is_sanma();
    let mut game = GameState::new(cfg.ruleset, wall_seed);

    let cand_rank_weights = cfg.ruleset.rank_weights;
    let base_rank_weights = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };

    let mut safety_steps = 0usize;
    let mut cand_non_forced_decisions = 0usize;
    let mut cand_search_triggered_decisions = 0usize;
    let mut cand_accum = SideStatsAccum::default();
    let mut anchor_accum = SideStatsAccum::default();
    let mut aivat_obs: Vec<PublicObs> = Vec::with_capacity(48);
    {
        let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
        push_aivat_13tile_obs_quad(
            &mut aivat_obs,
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

    while !game.is_game_over {
        let kyoku_start_scores = game.kyoku.scores;
        let cur_round_number = game.round_number;

        while game.kyoku.phase != DecisionPhase::Finished {
            safety_steps += 1;
            assert!(
                safety_steps <= 50_000,
                "Duplicate game (wall_seed={wall_seed}, cand_seat={cand_seat}) exceeded 50,000 steps"
            );

            for seat in 0..4u8 {
                let legal_mask = game.kyoku.legal_actions(seat);
                if legal_mask.is_empty() {
                    continue;
                }

                let chosen = if legal_mask.is_forced() {
                    legal_mask
                        .first_action()
                        .expect("forced legal_mask has 1 bit set")
                } else {
                    let pub_obs = PublicObs::encode(&game.kyoku, seat);
                    if seat == cand_seat {
                        cand_non_forced_decisions += 1;
                        let base_out = candidate.infer(
                            &pub_obs,
                            None,
                            legal_mask,
                            cand_rank_weights,
                            cfg.gating,
                        );
                        if let Some(ref search_cfg) = cfg.challenger_search
                            && search_cfg.sampler.num_worlds > 0
                        {
                            let res = PosteriorSearchEngine::search_with_base_output(
                                candidate.engine(),
                                base_out,
                                &game.kyoku,
                                seat,
                                cand_rank_weights,
                                cfg.gating,
                                search_cfg,
                            );
                            if res.num_worlds_evaluated > 0 {
                                cand_search_triggered_decisions += 1;
                            }
                            res.chosen_action
                        } else {
                            base_out.greedy_action(legal_mask)
                        }
                    } else {
                        let out = baseline.infer(
                            &pub_obs,
                            None,
                            legal_mask,
                            base_rank_weights,
                            cfg.anchor_gating,
                        );
                        out.greedy_action(legal_mask)
                    }
                };

                let ok = game.kyoku.apply_action(seat, chosen);
                debug_assert!(ok, "greedy legal action must always succeed");
                break;
            }
        }

        let outcome = game
            .kyoku
            .outcome
            .clone()
            .expect("finished kyoku has outcome");
        record_kyoku_tactical_stats(
            &game.kyoku,
            cur_round_number,
            kyoku_start_scores,
            &outcome,
            cand_seat,
            &mut cand_accum,
            &mut anchor_accum,
        );

        game.scores = game.kyoku.scores;
        game.kyotaku = game.kyoku.kyotaku;
        game.kyoku
            .record_completed_into_history(&mut game.table_history);
        if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
            &game.rules,
            game.round_number,
            game.honba,
            game.kyotaku,
            game.scores,
            &outcome,
        ) {
            game.round_number = nr;
            game.honba = nh;
            game.kyotaku = nk;
            game.kyoku_counter += 1;
            let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
            let synced_wall = Wall::from_seed_for_players(wall_seed, kyoku_salt, p_u8);
            push_aivat_13tile_obs_quad(
                &mut aivat_obs,
                game.rules,
                nr,
                nh,
                nk,
                sc,
                game.table_history,
                &synced_wall,
                cand_seat,
            );
            let mut next_k = KyokuState::new_with_wall(
                game.rules,
                nr / p_u8,
                nr % p_u8,
                nh,
                nk,
                sc,
                synced_wall,
            );
            next_k.table_history = game.table_history;
            game.kyoku = next_k;
        } else {
            game.is_game_over = true;
            let (ranks, utils) = game.rules.settle_final_game(game.scores, game.kyotaku);
            game.final_ranks = Some(ranks);
            game.final_utilities = Some(utils);
        }
    }

    let all_v_dp = compute_terminal_v_dp(&game.rules, game.scores, game.kyotaku);
    let exact_final_scores = compute_final_exact_scores(&game.rules, game.scores, game.kyotaku);
    let start_score_f = game.rules.start_score as f64;

    let mut cand_probs_out = [0.25_f64; 4];
    for s in 0..p_cnt {
        let probs = reconstruct_seat_rank_probs(all_v_dp[s], is_sanma);
        let acc = if s == cand_seat as usize {
            cand_probs_out = probs;
            &mut cand_accum
        } else {
            &mut anchor_accum
        };
        acc.games += 1;
        for (dst, &p) in acc.rank_counts.iter_mut().zip(probs.iter()) {
            *dst += p;
        }
        if game.scores[s] < 0 {
            acc.tobi_count += 1;
        }
        acc.game_delta_score_sum += exact_final_scores[s] - start_score_f;
    }

    let c_idx = cand_seat as usize;
    let util = game
        .final_utilities
        .expect("finished game has final_utilities")[c_idx];
    let rank_1based = 1.0 * cand_probs_out[0]
        + 2.0 * cand_probs_out[1]
        + 3.0 * cand_probs_out[2]
        + 4.0 * cand_probs_out[3];

    let mut cand_aivat_u_corr = 0.0_f64;
    let mut cand_aivat_th_corr = 0.0_f64;
    if !aivat_obs.is_empty() {
        let empty_masks = vec![LegalActionMask::EMPTY; aivat_obs.len()];
        let rws = vec![cand_rank_weights; aivat_obs.len()];
        let outs = baseline.engine().forward_batch(
            &aivat_obs,
            None,
            &empty_masks,
            &rws,
            cfg.anchor_gating,
        );
        for chunk in outs.chunks_exact(p_cnt) {
            let (du, dth) = score_aivat_tuple_outputs(chunk, cand_seat, is_sanma);
            cand_aivat_u_corr += du;
            cand_aivat_th_corr += dth;
        }
    }

    SingleDuplicateGameResult {
        cand_rank_1based: rank_1based,
        cand_rank_probs: cand_probs_out,
        cand_final_utility: util,
        cand_aivat_u_corr,
        cand_aivat_th_corr,
        cand_non_forced_decisions,
        cand_search_triggered_decisions,
        cand_accum,
        anchor_accum,
    }
}

pub(crate) const MAX_CONCURRENT_DUPLICATE_GAMES: usize = 1024;
pub(crate) const MAX_DUP_FORWARD_SUBBATCH: usize = 512;
pub(crate) const AIVAT_FLUSH_THRESHOLD_TABLES: usize = 128;

pub(crate) struct ActiveDuplicateTable {
    pub(crate) orig_flat_idx: usize,
    pub(crate) wall_seed: u64,
    pub(crate) cand_seat: u8,
    pub(crate) game: GameState,
    pub(crate) kyoku_start_scores: [i32; 4],
    pub(crate) cur_round_number: u8,
    pub(crate) safety_steps: usize,
    pub(crate) cand_non_forced_decisions: usize,
    pub(crate) aivat_obs: Vec<PublicObs>,
    pub(crate) cand_aivat_u_corr: f64,
    pub(crate) cand_aivat_th_corr: f64,
    pub(crate) cand_accum: SideStatsAccum,
    pub(crate) anchor_accum: SideStatsAccum,
}

pub(crate) struct PendingDupDecision {
    pub(crate) slot: usize,
    pub(crate) seat: u8,
    pub(crate) is_cand: bool,
    pub(crate) legal_mask: LegalActionMask,
    pub(crate) pub_obs: PublicObs,
}

fn settle_finished_duplicate_kyokus(tbl: &mut ActiveDuplicateTable) {
    while !tbl.game.is_game_over && tbl.game.kyoku.phase == DecisionPhase::Finished {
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
            let p_u8 = tbl.game.rules.num_players;
            tbl.game.round_number = nr;
            tbl.game.honba = nh;
            tbl.game.kyotaku = nk;
            tbl.game.kyoku_counter += 1;
            let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
            let synced_wall = Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
            push_aivat_13tile_obs_quad(
                &mut tbl.aivat_obs,
                tbl.game.rules,
                nr,
                nh,
                nk,
                sc,
                tbl.game.table_history,
                &synced_wall,
                tbl.cand_seat,
            );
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
}

pub(crate) fn advance_duplicate_table_to_neural(
    slot: usize,
    tbl: &mut ActiveDuplicateTable,
) -> Option<PendingDupDecision> {
    loop {
        settle_finished_duplicate_kyokus(tbl);
        if tbl.game.is_game_over {
            return None;
        }
        tbl.safety_steps += 1;
        assert!(
            tbl.safety_steps <= 50_000,
            "Duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 steps",
            tbl.wall_seed,
            tbl.cand_seat
        );

        let mut next_seat_mask: Option<(u8, LegalActionMask)> = None;
        for seat in 0..4u8 {
            let mask = tbl.game.kyoku.legal_actions(seat);
            if !mask.is_empty() {
                next_seat_mask = Some((seat, mask));
                break;
            }
        }
        let (seat, legal_mask) = next_seat_mask.expect("non-terminal phase has legal seat");
        if legal_mask.is_forced() {
            let forced_act = legal_mask
                .first_action()
                .expect("forced legal_mask has 1 bit set");
            let ok = tbl.game.kyoku.apply_action(seat, forced_act);
            debug_assert!(ok, "forced legal action must succeed");
            continue;
        }

        let is_cand = seat == tbl.cand_seat;
        if is_cand {
            tbl.cand_non_forced_decisions += 1;
        }
        let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
        return Some(PendingDupDecision {
            slot,
            seat,
            is_cand,
            legal_mask,
            pub_obs,
        });
    }
}

pub(crate) fn finalize_duplicate_table(mut tbl: ActiveDuplicateTable) -> SingleDuplicateGameResult {
    let is_sanma = tbl.game.rules.is_sanma();
    let p_cnt = tbl.game.rules.active_players();
    let all_v_dp = compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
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
    let util = tbl
        .game
        .final_utilities
        .expect("finished game has final_utilities")[c_idx];
    let rank_1based = 1.0 * cand_probs_out[0]
        + 2.0 * cand_probs_out[1]
        + 3.0 * cand_probs_out[2]
        + 4.0 * cand_probs_out[3];

    SingleDuplicateGameResult {
        cand_rank_1based: rank_1based,
        cand_rank_probs: cand_probs_out,
        cand_final_utility: util,
        cand_aivat_u_corr: tbl.cand_aivat_u_corr,
        cand_aivat_th_corr: tbl.cand_aivat_th_corr,
        cand_non_forced_decisions: tbl.cand_non_forced_decisions,
        cand_search_triggered_decisions: 0,
        cand_accum: tbl.cand_accum,
        anchor_accum: tbl.anchor_accum,
    }
}

pub(crate) fn forward_dup_chunked(
    engine: &janri_nn::InferenceEngine,
    pubs: &[PublicObs],
    masks: &[LegalActionMask],
    rw: RankWeights,
    gating: InferenceGatingConfig,
) -> Vec<janri_nn::InferenceOutput> {
    let n = pubs.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= MAX_DUP_FORWARD_SUBBATCH {
        let rws = vec![rw; n];
        return engine.forward_batch(pubs, None, masks, &rws, gating);
    }
    let rws = [rw; MAX_DUP_FORWARD_SUBBATCH];
    let mut all = Vec::with_capacity(n);
    let mut start = 0usize;
    while start < n {
        let end = (start + MAX_DUP_FORWARD_SUBBATCH).min(n);
        let len = end - start;
        let mut sub = engine.forward_batch(
            &pubs[start..end],
            None,
            &masks[start..end],
            &rws[..len],
            gating,
        );
        all.append(&mut sub);
        start = end;
    }
    all
}

pub(crate) fn init_duplicate_table(flat_idx: usize, cfg: &DuplicateConfig) -> ActiveDuplicateTable {
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let set_idx = flat_idx / p_cnt;
    let cand_seat = (flat_idx % p_cnt) as u8;
    let wall_seed = cfg
        .base_seed
        .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
    let game = GameState::new(cfg.ruleset, wall_seed);
    let kyoku_start_scores = game.kyoku.scores;
    let cur_round_number = game.round_number;
    let mut aivat_obs = Vec::with_capacity(48);
    let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
    push_aivat_13tile_obs_quad(
        &mut aivat_obs,
        game.rules,
        0,
        0,
        0,
        game.scores,
        game.table_history,
        &wall0,
        cand_seat,
    );
    ActiveDuplicateTable {
        orig_flat_idx: flat_idx,
        wall_seed,
        cand_seat,
        game,
        kyoku_start_scores,
        cur_round_number,
        safety_steps: 0,
        cand_non_forced_decisions: 0,
        aivat_obs,
        cand_aivat_u_corr: 0.0,
        cand_aivat_th_corr: 0.0,
        cand_accum: SideStatsAccum::default(),
        anchor_accum: SideStatsAccum::default(),
    }
}

fn flush_completed_duplicate_tables_aivat(
    awaiting: &mut Vec<ActiveDuplicateTable>,
    finished_results: &mut [Option<SingleDuplicateGameResult>],
    base_eng: &janri_nn::InferenceEngine,
    cand_rw: RankWeights,
    anchor_gating: InferenceGatingConfig,
) {
    if awaiting.is_empty() {
        return;
    }
    awaiting.sort_unstable_by_key(|t| t.orig_flat_idx);
    let is_sanma = awaiting[0].game.rules.is_sanma();
    let p_cnt = awaiting[0].game.rules.active_players();
    let total_obs: usize = awaiting.iter().map(|t| t.aivat_obs.len()).sum();
    if total_obs > 0 {
        debug_assert_eq!(total_obs % p_cnt, 0);
        let total_tuples = total_obs / p_cnt;
        let mut tuple_slots = Vec::with_capacity(total_tuples);
        let mut flat_obs = Vec::with_capacity(total_obs);
        for (idx, tbl) in awaiting.iter().enumerate() {
            let tbl_tuples = tbl.aivat_obs.len() / p_cnt;
            for _ in 0..tbl_tuples {
                tuple_slots.push((idx, tbl.cand_seat));
            }
            flat_obs.extend_from_slice(&tbl.aivat_obs);
        }
        // `480 = 160 * 3 = 120 * 4`, divisible by both 3P and 4P tuple sizes
        const AIVAT_CHUNK: usize = 480;
        let empty_masks = [LegalActionMask::EMPTY; AIVAT_CHUNK];
        let rws = [cand_rw; AIVAT_CHUNK];
        let mut start = 0usize;
        let mut q_cursor = 0usize;
        while start < flat_obs.len() {
            let end = (start + AIVAT_CHUNK).min(flat_obs.len());
            let len = end - start;
            let outs = base_eng.forward_batch(
                &flat_obs[start..end],
                None,
                &empty_masks[..len],
                &rws[..len],
                anchor_gating,
            );
            for chunk in outs.chunks_exact(p_cnt) {
                let (idx, c_seat) = tuple_slots[q_cursor];
                q_cursor += 1;
                let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                awaiting[idx].cand_aivat_u_corr += du;
                awaiting[idx].cand_aivat_th_corr += dth;
            }
            start = end;
        }
    }

    let finalized: Vec<(usize, SingleDuplicateGameResult)> = std::mem::take(awaiting)
        .into_par_iter()
        .map(|tbl| {
            let orig_idx = tbl.orig_flat_idx;
            (orig_idx, finalize_duplicate_table(tbl))
        })
        .collect();
    for (orig_idx, res) in finalized {
        finished_results[orig_idx] = Some(res);
    }
}

pub(super) fn evaluate_duplicate_rolling_vectorized(
    total_games: usize,
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
) -> Vec<SingleDuplicateGameResult> {
    let cand_eng = candidate.engine();
    let base_eng = baseline.engine();
    let same_engine = std::sync::Arc::ptr_eq(cand_eng, base_eng)
        && !cfg.anchor_zero_cond
        && cfg.gating == cfg.anchor_gating;
    let cand_rw = cfg.ruleset.rank_weights;
    let base_rw = if cfg.anchor_zero_cond {
        if cfg.ruleset.is_sanma() {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };

    let num_slots = total_games.min(MAX_CONCURRENT_DUPLICATE_GAMES);
    let mut slots: Vec<Option<ActiveDuplicateTable>> = (0..num_slots)
        .into_par_iter()
        .map(|flat_idx| Some(init_duplicate_table(flat_idx, cfg)))
        .collect();
    let mut next_flat_idx = num_slots;
    let mut awaiting_aivat: Vec<ActiveDuplicateTable> =
        Vec::with_capacity(AIVAT_FLUSH_THRESHOLD_TABLES + 32);
    let mut finished_results: Vec<Option<SingleDuplicateGameResult>> =
        (0..total_games).map(|_| None).collect();

    loop {
        let mut slot_decisions: Vec<Option<PendingDupDecision>> =
            (0..num_slots).map(|_| None).collect();

        let first_pass: Vec<(usize, Option<PendingDupDecision>)> = slots
            .par_iter_mut()
            .enumerate()
            .filter_map(|(slot_idx, slot_opt)| {
                slot_opt
                    .as_mut()
                    .map(|tbl| (slot_idx, advance_duplicate_table_to_neural(slot_idx, tbl)))
            })
            .collect();

        let mut to_replenish = Vec::new();
        for (slot_idx, dec_opt) in first_pass {
            if let Some(dec) = dec_opt {
                slot_decisions[slot_idx] = Some(dec);
            } else {
                let done_tbl = slots[slot_idx].take().expect("finished slot was occupied");
                awaiting_aivat.push(done_tbl);
                if next_flat_idx < total_games {
                    to_replenish.push((slot_idx, next_flat_idx));
                    next_flat_idx += 1;
                }
            }
        }

        while !to_replenish.is_empty() {
            let batch_to_init = std::mem::take(&mut to_replenish);
            let newly_ready: Vec<(usize, ActiveDuplicateTable, Option<PendingDupDecision>)> =
                batch_to_init
                    .into_par_iter()
                    .map(|(slot_idx, flat_idx)| {
                        let mut tbl = init_duplicate_table(flat_idx, cfg);
                        let dec = advance_duplicate_table_to_neural(slot_idx, &mut tbl);
                        (slot_idx, tbl, dec)
                    })
                    .collect();
            for (slot_idx, tbl, dec_opt) in newly_ready {
                if let Some(dec) = dec_opt {
                    slots[slot_idx] = Some(tbl);
                    slot_decisions[slot_idx] = Some(dec);
                } else {
                    awaiting_aivat.push(tbl);
                    if next_flat_idx < total_games {
                        to_replenish.push((slot_idx, next_flat_idx));
                        next_flat_idx += 1;
                    }
                }
            }
        }

        if awaiting_aivat.len() >= AIVAT_FLUSH_THRESHOLD_TABLES {
            flush_completed_duplicate_tables_aivat(
                &mut awaiting_aivat,
                &mut finished_results,
                base_eng,
                cand_rw,
                cfg.anchor_gating,
            );
        }

        let pending: Vec<PendingDupDecision> = slot_decisions.into_iter().flatten().collect();
        if pending.is_empty() {
            break;
        }

        let p_len = pending.len();
        let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; num_slots];

        if same_engine {
            let mut pubs = Vec::with_capacity(p_len);
            let mut masks = Vec::with_capacity(p_len);
            for req in &pending {
                pubs.push(req.pub_obs.clone());
                masks.push(req.legal_mask);
            }
            let outs = forward_dup_chunked(cand_eng, &pubs, &masks, cand_rw, cfg.gating);
            for (req, out) in pending.into_iter().zip(outs) {
                chosen_by_slot[req.slot] = Some((req.seat, out.greedy_action(req.legal_mask)));
            }
        } else {
            let mut c_reqs = Vec::with_capacity(p_len / 3 + 4);
            let mut c_pubs = Vec::with_capacity(p_len / 3 + 4);
            let mut c_masks = Vec::with_capacity(p_len / 3 + 4);

            let mut b_reqs = Vec::with_capacity(p_len);
            let mut b_pubs = Vec::with_capacity(p_len);
            let mut b_masks = Vec::with_capacity(p_len);

            for req in pending {
                if req.is_cand {
                    c_pubs.push(req.pub_obs);
                    c_masks.push(req.legal_mask);
                    c_reqs.push((req.slot, req.seat, req.legal_mask));
                } else {
                    b_pubs.push(req.pub_obs);
                    b_masks.push(req.legal_mask);
                    b_reqs.push((req.slot, req.seat, req.legal_mask));
                }
            }

            if !c_reqs.is_empty() {
                let c_outs = forward_dup_chunked(cand_eng, &c_pubs, &c_masks, cand_rw, cfg.gating);
                for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                }
            }
            if !b_reqs.is_empty() {
                let b_outs =
                    forward_dup_chunked(base_eng, &b_pubs, &b_masks, base_rw, cfg.anchor_gating);
                for ((slot, seat, mask), out) in b_reqs.into_iter().zip(b_outs) {
                    chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                }
            }
        }

        slots
            .par_iter_mut()
            .zip(chosen_by_slot.into_par_iter())
            .for_each(|(slot_opt, act_opt)| {
                if let (Some(tbl), Some((seat, chosen))) = (slot_opt.as_mut(), act_opt) {
                    let ok = tbl.game.kyoku.apply_action(seat, chosen);
                    debug_assert!(ok, "greedy legal action must always succeed");
                }
            });
    }

    flush_completed_duplicate_tables_aivat(
        &mut awaiting_aivat,
        &mut finished_results,
        base_eng,
        cand_rw,
        cfg.anchor_gating,
    );

    finished_results
        .into_iter()
        .enumerate()
        .map(|(idx, res_opt)| {
            res_opt.unwrap_or_else(|| panic!("duplicate game {idx} did not reach completion"))
        })
        .collect()
}

