use super::GOLDEN_GAMMA;
use super::coordinator::*;
use super::wire::*;
use crate::batcher::BatchClient;
use crate::duplicate::{
    AIVAT_FLUSH_THRESHOLD_TABLES, ActiveDuplicateTable, DuplicateConfig, DuplicateReport,
    MAX_CONCURRENT_DUPLICATE_GAMES, PendingDupDecision, SingleDuplicateGameResult,
    advance_duplicate_table_to_neural, aggregate_duplicate_outcomes,
    evaluate_duplicate_4seat_sharded, finalize_duplicate_table, forward_dup_chunked,
    init_duplicate_table, play_duplicate_game, play_duplicate_v2_or_crossgen_indices,
    score_aivat_tuple_outputs,
};
use janri_core::{Action, LegalActionMask, RankWeights};
use janri_nn::{InferenceEngine, InferenceGatingConfig, ModelGeneration};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::time::Duration;

// ============================================================================
// Coordinator-Backed Distributed 4-Seat Symmetric Duplicate Evaluation
// ============================================================================

pub(super) fn flush_dist_dup_aivat(
    awaiting: &mut Vec<ActiveDuplicateTable>,
    base_eng: &InferenceEngine,
    cand_rw: RankWeights,
    anchor_gating: InferenceGatingConfig,
) -> Vec<(usize, SingleDuplicateGameResult)> {
    if awaiting.is_empty() {
        return Vec::new();
    }
    awaiting.sort_unstable_by_key(|t| t.orig_flat_idx);
    let is_sanma = awaiting[0].game.rules.is_sanma();
    let p_cnt = awaiting[0].game.rules.active_players();
    let total_obs: usize = awaiting.iter().map(|t| t.aivat_obs.len()).sum();
    if total_obs > 0 {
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

    std::mem::take(awaiting)
        .into_par_iter()
        .map(|tbl| {
            let orig_idx = tbl.orig_flat_idx;
            (orig_idx, finalize_duplicate_table(tbl))
        })
        .collect()
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets, dynamically distributing wall-set leases across one or more local Master
/// GPU shards plus any connected hot-pluggable WebSocket Workers.
pub fn evaluate_duplicate_4seat_distributed_sharded(
    shards: &[(&BatchClient, &BatchClient)],
    cfg: &DuplicateConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> DuplicateReport {
    assert!(
        !shards.is_empty(),
        "evaluate_duplicate_4seat_distributed_sharded requires >= 1 shard"
    );
    let Some(coord) = coordinator else {
        return evaluate_duplicate_4seat_sharded(shards, cfg);
    };
    let n = cfg.num_wall_sets;
    if n == 0 {
        return evaluate_duplicate_4seat_sharded(shards, cfg);
    }

    let cand_eng_0 = shards[0].0.engine();
    let base_eng_0 = shards[0].1.engine();
    let same_ptr_0 = Arc::ptr_eq(cand_eng_0, base_eng_0);

    // Publish DuplicateEval job to Coordinator
    let job_id = {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let jid = st.next_job_id;
        st.next_job_id += 1;

        let cur_rev = st.current_epoch_rev;
        let cand_w = cand_eng_0.export_weights();
        let challenger_key = st.register_model(cand_w, /*cache_on_disk=*/ false, cur_rev);
        let anchor_key = if same_ptr_0 {
            challenger_key.clone()
        } else {
            WorkerCoordinator::register_engine_memoized(&mut st, base_eng_0, false, true, cur_rev)
        };

        st.dup_job_id = jid;
        st.dup_total_wall_sets = n;
        st.dup_pending_wall_sets = (0..n as u32).collect();
        st.dup_leases.clear();
        st.dup_completed = (0..n).map(|_| None).collect();
        st.dup_completed_count = 0;

        st.active_job = ActiveJobSpec::DuplicateEval {
            job_id: jid,
            dup_cfg: *cfg,
            challenger_key,
            anchor_key,
        };
        st.broadcast_active_job();
        jid
    };

    let p_cnt = cfg.ruleset.active_players();
    let use_search = cfg
        .challenger_search
        .as_ref()
        .is_some_and(|s| s.sampler.num_worlds > 0);
    let any_v2_dup = shards.iter().any(|(c, b)| {
        c.engine().generation() == ModelGeneration::V2
            || b.engine().generation() == ModelGeneration::V2
    });
    let master_participates = coord.cfg.master_participates;
    let per_shard_cap = n.div_ceil(shards.len()).max(1);

    if any_v2_dup || use_search {
        let run_claimed_dup_shard = |candidate: &BatchClient, baseline: &BatchClient| {
            loop {
                let (done_cnt, batch_ws) = {
                    let mut st = coord.shared.0.lock();
                    if st.dup_completed_count >= n {
                        break;
                    }
                    let claim_n = if master_participates {
                        let base_c = if st.workers.is_empty() { 32 } else { 8 };
                        base_c.min(per_shard_cap)
                    } else {
                        0
                    };
                    let mut claimed = st.claim_dup_wall_sets_locked(claim_n);
                    if claimed.is_empty() && master_participates && st.dup_completed_count < n {
                        for rec in st.dup_leases.values() {
                            if rec.leased_at.elapsed() >= Duration::from_secs(5) {
                                for &ws in &rec.remaining_wall_sets {
                                    if st.dup_completed[ws as usize].is_none() && claimed.len() < 4
                                    {
                                        claimed.push(ws);
                                    }
                                }
                            }
                        }
                    }
                    (st.dup_completed_count, claimed)
                };
                if done_cnt >= n {
                    break;
                }
                if batch_ws.is_empty() {
                    let (lock, cvar) = &*coord.shared;
                    let mut st = lock.lock();
                    if st.dup_completed_count < n {
                        cvar.wait_for(&mut st, Duration::from_millis(25));
                    }
                    continue;
                }
                let computed: Vec<(u32, Vec<SingleDuplicateGameResult>)> = if any_v2_dup {
                    let mut flat_indices = Vec::with_capacity(batch_ws.len() * p_cnt);
                    for &ws_idx in &batch_ws {
                        let base_f = (ws_idx as usize) * p_cnt;
                        for s in 0..p_cnt {
                            flat_indices.push(base_f + s);
                        }
                    }
                    let flat_results = play_duplicate_v2_or_crossgen_indices(
                        &flat_indices,
                        candidate.engine(),
                        baseline.engine(),
                        cfg,
                    );
                    let mut by_ws: HashMap<u32, Vec<Option<SingleDuplicateGameResult>>> =
                        HashMap::new();
                    for (f_idx, res) in flat_results {
                        let ws_idx = (f_idx / p_cnt) as u32;
                        let seat = f_idx % p_cnt;
                        by_ws.entry(ws_idx).or_insert_with(|| vec![None; p_cnt])[seat] = Some(res);
                    }
                    by_ws
                        .into_iter()
                        .filter_map(|(ws_idx, arr)| {
                            arr.iter()
                                .all(Option::is_some)
                                .then(|| (ws_idx, arr.into_iter().map(Option::unwrap).collect()))
                        })
                        .collect()
                } else {
                    batch_ws
                        .into_par_iter()
                        .map(|ws_idx| {
                            let wall_seed = cfg
                                .base_seed
                                .wrapping_add((ws_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                            let mut cluster = Vec::with_capacity(p_cnt);
                            for s in 0..(p_cnt as u8) {
                                cluster.push(play_duplicate_game(
                                    wall_seed, s, candidate, baseline, cfg,
                                ));
                            }
                            (ws_idx, cluster)
                        })
                        .collect()
                };
                let mut notify_done = false;
                {
                    let mut st = coord.shared.0.lock();
                    if st.dup_job_id == job_id {
                        for (ws_idx, cluster) in computed {
                            let idx = ws_idx as usize;
                            if idx < st.dup_completed.len() && st.dup_completed[idx].is_none() {
                                st.dup_completed[idx] = Some(cluster);
                                st.dup_completed_count += 1;
                            }
                        }
                        if st.dup_completed_count >= n {
                            notify_done = true;
                        }
                    }
                }
                if notify_done {
                    coord.shared.1.notify_all();
                }
            }
        };
        if shards.len() == 1 {
            run_claimed_dup_shard(shards[0].0, shards[0].1);
        } else {
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for &(c_cli, b_cli) in shards {
                    handles.push(sc.spawn(move || run_claimed_dup_shard(c_cli, b_cli)));
                }
                for h in handles {
                    h.join()
                        .expect("distributed duplicate shard thread panicked");
                }
            });
        }
    } else {
        // Vectorized rolling lockstep path on Master shard(s) alongside remote Workers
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
        let max_slots = if !master_participates {
            0
        } else {
            (p_cnt * per_shard_cap).min(MAX_CONCURRENT_DUPLICATE_GAMES)
        };

        let store_flushed_local =
            |flushed: Vec<(usize, SingleDuplicateGameResult)>,
             partials: &mut HashMap<usize, Vec<Option<SingleDuplicateGameResult>>>| {
                if flushed.is_empty() {
                    return;
                }
                let mut completed_clusters = Vec::new();
                for (flat_idx, res) in flushed {
                    let set_idx = flat_idx / p_cnt;
                    let seat = flat_idx % p_cnt;
                    let entry = partials.entry(set_idx).or_insert_with(|| vec![None; p_cnt]);
                    entry[seat] = Some(res);
                    if entry.iter().all(Option::is_some) {
                        let full = partials.remove(&set_idx).unwrap();
                        completed_clusters.push((
                            set_idx,
                            full.into_iter().map(Option::unwrap).collect::<Vec<_>>(),
                        ));
                    }
                }
                if !completed_clusters.is_empty() {
                    let mut notify_done = false;
                    {
                        let mut st = coord.shared.0.lock();
                        if st.dup_job_id == job_id {
                            for (set_idx, cluster) in completed_clusters {
                                if set_idx < st.dup_completed.len()
                                    && st.dup_completed[set_idx].is_none()
                                {
                                    st.dup_completed[set_idx] = Some(cluster);
                                    st.dup_completed_count += 1;
                                }
                            }
                            if st.dup_completed_count >= n {
                                notify_done = true;
                            }
                        }
                    }
                    if notify_done {
                        coord.shared.1.notify_all();
                    }
                }
            };

        let run_v1_rolling_shard = |candidate: &BatchClient, baseline: &BatchClient| {
            let cand_eng = candidate.engine();
            let base_eng = baseline.engine();
            let same_engine = Arc::ptr_eq(cand_eng, base_eng)
                && !cfg.anchor_zero_cond
                && cfg.gating == cfg.anchor_gating;
            let mut slots: Vec<Option<ActiveDuplicateTable>> =
                (0..max_slots).map(|_| None).collect();
            let mut active_slots = 0usize;
            let mut local_flat_queue: VecDeque<usize> = VecDeque::new();
            let mut local_partial_quads: HashMap<usize, Vec<Option<SingleDuplicateGameResult>>> =
                HashMap::new();
            let mut awaiting_aivat: Vec<ActiveDuplicateTable> =
                Vec::with_capacity(AIVAT_FLUSH_THRESHOLD_TABLES + 32);
            let mut backup_dispatched: HashSet<u32> = HashSet::new();

            loop {
                let all_done = {
                    let st = coord.shared.0.lock();
                    st.dup_completed_count >= n
                };
                if all_done {
                    break;
                }

                if max_slots > 0 {
                    let target_active = if coord.connected_workers() > 0 {
                        max_slots.min(256)
                    } else {
                        max_slots
                    };
                    if active_slots + local_flat_queue.len() < target_active {
                        let need_ws = ((target_active - (active_slots + local_flat_queue.len()))
                            / p_cnt)
                            .clamp(1, 32);
                        let claimed_ws = {
                            let mut st = coord.shared.0.lock();
                            let mut c = st.claim_dup_wall_sets_locked(need_ws);
                            if c.is_empty()
                                && active_slots == 0
                                && local_flat_queue.is_empty()
                                && awaiting_aivat.is_empty()
                                && st.dup_completed_count < n
                            {
                                for rec in st.dup_leases.values() {
                                    if rec.leased_at.elapsed() >= Duration::from_secs(3) {
                                        for &ws in &rec.remaining_wall_sets {
                                            if st.dup_completed[ws as usize].is_none()
                                                && !backup_dispatched.contains(&ws)
                                                && c.len() < 16
                                            {
                                                backup_dispatched.insert(ws);
                                                c.push(ws);
                                            }
                                        }
                                    }
                                }
                            }
                            c
                        };
                        for ws in claimed_ws {
                            let base_flat = (ws as usize) * p_cnt;
                            for s in 0..p_cnt {
                                local_flat_queue.push_back(base_flat + s);
                            }
                        }
                    }

                    if !local_flat_queue.is_empty() && active_slots < max_slots {
                        let mut to_init = Vec::new();
                        for (slot_idx, slot_opt) in slots.iter().enumerate() {
                            if slot_opt.is_none() {
                                if let Some(flat_idx) = local_flat_queue.pop_front() {
                                    to_init.push((slot_idx, flat_idx));
                                } else {
                                    break;
                                }
                            }
                        }
                        let inited: Vec<(usize, ActiveDuplicateTable)> = to_init
                            .into_par_iter()
                            .map(|(s_idx, f_idx)| (s_idx, init_duplicate_table(f_idx, cfg)))
                            .collect();
                        for (s_idx, tbl) in inited {
                            slots[s_idx] = Some(tbl);
                            active_slots += 1;
                        }
                    }
                }

                if active_slots == 0 {
                    if !awaiting_aivat.is_empty() {
                        let flushed = flush_dist_dup_aivat(
                            &mut awaiting_aivat,
                            base_eng,
                            cand_rw,
                            cfg.anchor_gating,
                        );
                        store_flushed_local(flushed, &mut local_partial_quads);
                        continue;
                    }
                    let (lock, cvar) = &*coord.shared;
                    let mut st = lock.lock();
                    if st.dup_completed_count < n {
                        cvar.wait_for(&mut st, Duration::from_millis(20));
                    }
                    continue;
                }

                let first_pass: Vec<(usize, Option<PendingDupDecision>)> = slots
                    .par_iter_mut()
                    .enumerate()
                    .filter_map(|(slot_idx, slot_opt)| {
                        slot_opt
                            .as_mut()
                            .map(|tbl| (slot_idx, advance_duplicate_table_to_neural(slot_idx, tbl)))
                    })
                    .collect();

                let mut pending = Vec::with_capacity(active_slots);
                for (slot_idx, dec_opt) in first_pass {
                    if let Some(dec) = dec_opt {
                        pending.push(dec);
                    } else {
                        let done_tbl = slots[slot_idx].take().expect("finished dup slot occupied");
                        active_slots -= 1;
                        awaiting_aivat.push(done_tbl);
                    }
                }

                if awaiting_aivat.len() >= AIVAT_FLUSH_THRESHOLD_TABLES
                    || (active_slots == 0 && !awaiting_aivat.is_empty())
                {
                    let flushed = flush_dist_dup_aivat(
                        &mut awaiting_aivat,
                        base_eng,
                        cand_rw,
                        cfg.anchor_gating,
                    );
                    store_flushed_local(flushed, &mut local_partial_quads);
                }

                if pending.is_empty() {
                    continue;
                }

                let p_len = pending.len();
                let mut chosen_by_slot: Vec<Option<(u8, Action)>> = vec![None; max_slots];

                if same_engine {
                    let mut pubs = Vec::with_capacity(p_len);
                    let mut masks = Vec::with_capacity(p_len);
                    for req in &pending {
                        pubs.push(req.pub_obs.clone());
                        masks.push(req.legal_mask);
                    }
                    let outs = forward_dup_chunked(cand_eng, &pubs, &masks, cand_rw, cfg.gating);
                    for (req, out) in pending.into_iter().zip(outs) {
                        chosen_by_slot[req.slot] =
                            Some((req.seat, out.greedy_action(req.legal_mask)));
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
                        let c_outs =
                            forward_dup_chunked(cand_eng, &c_pubs, &c_masks, cand_rw, cfg.gating);
                        for ((slot, seat, mask), out) in c_reqs.into_iter().zip(c_outs) {
                            chosen_by_slot[slot] = Some((seat, out.greedy_action(mask)));
                        }
                    }
                    if !b_reqs.is_empty() {
                        let b_outs = forward_dup_chunked(
                            base_eng,
                            &b_pubs,
                            &b_masks,
                            base_rw,
                            cfg.anchor_gating,
                        );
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
        };
        if shards.len() == 1 {
            run_v1_rolling_shard(shards[0].0, shards[0].1);
        } else {
            std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for &(c_cli, b_cli) in shards {
                    handles.push(sc.spawn(move || run_v1_rolling_shard(c_cli, b_cli)));
                }
                for h in handles {
                    h.join()
                        .expect("V1 rolling distributed duplicate shard thread panicked");
                }
            });
        }
    }

    // Collect `0..n` completed wall-set clusters in exact deterministic order
    let raw_outcomes: Vec<SingleDuplicateGameResult> = {
        let mut st = coord.shared.0.lock();
        let mut flat = Vec::with_capacity(p_cnt * n);
        for (ws_idx, slot) in st.dup_completed.iter_mut().enumerate().take(n) {
            let cluster = slot
                .take()
                .unwrap_or_else(|| panic!("duplicate wall_set {ws_idx} missing at finalize"));
            flat.extend(cluster);
        }
        st.active_job = ActiveJobSpec::Idle;
        st.broadcast_active_job();
        flat
    };

    aggregate_duplicate_outcomes(n, &raw_outcomes, cfg)
}

/// Evaluate `candidate` against 3 `baseline` copies across `cfg.num_wall_sets` 4-seat symmetric
/// duplicate wall sets, dynamically distributing wall-set leases across Master + any connected
/// hot-pluggable WebSocket Workers with automatic disconnect requeueing and speculative tail backup.
pub fn evaluate_duplicate_4seat_distributed(
    candidate: &BatchClient,
    baseline: &BatchClient,
    cfg: &DuplicateConfig,
    coordinator: Option<&WorkerCoordinator>,
) -> DuplicateReport {
    let shards = [(candidate, baseline)];
    evaluate_duplicate_4seat_distributed_sharded(&shards, cfg, coordinator)
}
