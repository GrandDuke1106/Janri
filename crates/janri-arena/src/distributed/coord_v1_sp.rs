use super::coordinator::*;
use super::wire::*;
use crate::batcher::BatchClient;
use crate::buffer::PlayerEpisode;
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::{
    ActiveSelfPlayTable, CompactSelfPlayGame, CompletedGameOutcome,
    MAX_CONCURRENT_SELF_PLAY_TABLES, SelfPlayConfig, SelfPlayStats,
    advance_table_to_next_neural_decision, aggregate_self_play_outcomes,
    eval_centered_table_values_4seat, finalize_table_outcome, forward_engine_chunked,
    init_self_play_table, replay_compact_self_play_game, sample_policy_action,
};
use anyhow::{Result, bail};
use janri_nn::{InferenceEngine, InferenceGatingConfig, ModelGeneration};
use rayon::prelude::*;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

// ============================================================================
// Coordinator-Backed Distributed Self-Play (`train-v2-rnad` & `train-v1-ppo`)
// ============================================================================

/// Run `cfg.num_games` self-play games across Master + any connected hot-plug WebSocket Workers,
/// enforcing `max_lag <= 1` rollover (with automatic invalidation across `generation_id` boundaries
/// such as Critic Warmup Unfreeze or Magnet Promotion) and updating `league` ratings.
#[allow(clippy::too_many_arguments)]
pub fn run_self_play_games_distributed(
    learner: &BatchClient,
    ref_anchor: Option<&BatchClient>,
    mut league: Option<&mut OpponentLeague>,
    cfg: &SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<PlayerEpisode>, SelfPlayStats)> {
    let Some(coord) = coordinator else {
        return crate::runner::run_self_play_games_updating_league(
            learner, ref_anchor, league, cfg,
        );
    };

    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok((Vec::new(), SelfPlayStats::default()));
    }

    let learner_eng = learner.engine();
    let anchor_eng = ref_anchor.map(|c| c.engine());
    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let max_lag = sync_every.max(1);

    let mut completed_outcomes: Vec<(CompletedGameOutcome, OutcomeAttribution)> =
        Vec::with_capacity(target_games + 16);
    let master_participates = coord.cfg.master_participates;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;

    // 0. Drain valid Master-side `overflow_outcomes` FIRST so already-finalized host GPU games
    //    Never starve in RAM when remote Workers continuously saturate `sp_inbox`.
    {
        let mut local_pool = coord.local_sp_pool.lock();
        let mut kept_local_overflow = VecDeque::new();
        while let Some((out, o_rev, o_gen, o_gidx, o_ids)) =
            local_pool.overflow_outcomes.pop_front()
        {
            if master_participates
                && allow_rollover
                && o_gen == generation_id
                && o_rev <= epoch_rev
                && o_rev.saturating_add(max_lag) >= epoch_rev
            {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(o_ids)));
                } else {
                    kept_local_overflow.push_back((out, o_rev, o_gen, o_gidx, o_ids));
                }
            }
        }
        local_pool.overflow_outcomes = kept_local_overflow;
    }
    let prefilled_local_overflow = completed_outcomes.len();

    // 1. Register models & publish `SelfPlay` job for `epoch_rev`, and drain valid `lag <= max_lag` rollover games
    let mut initial_rollover_packets: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
        Vec::new();
    let cur_ctx: Arc<SelfPlayEpochContext>;
    {
        let (lock, _) = &*coord.shared;
        let mut st = lock.lock();
        let job_id = st.next_job_id;
        st.next_job_id += 1;
        st.max_sp_epoch_lag = max_lag;
        st.current_epoch_rev = epoch_rev;
        if st.current_generation_id != generation_id {
            st.revoked_lease_ids.clear();
            st.revoked_lease_set.clear();
        }
        st.current_generation_id = generation_id;
        st.sp_target_games = target_games;
        st.sp_next_game_idx = 0;
        st.sp_backup_cursor = 0;
        st.sp_requeued_seeds.clear();
        st.sp_leases.clear();

        // Determine whether remote Workers should sync a fresh transient learner model this epoch
        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng.export_weights();
            let fresh_key = st.register_model(learner_w, /*cache_on_disk=*/ false, epoch_rev);
            if st.published_learner_key.as_deref() != Some(fresh_key.as_str()) {
                st.published_learner_prev_key = st.published_learner_key.take();
            }
            st.published_learner_key = Some(fresh_key.clone());
            st.published_learner_sync_rev = epoch_rev;
            st.published_learner_gen_id = generation_id;
            fresh_key
        } else {
            let k = st
                .published_learner_key
                .clone()
                .expect("verified published_learner_key present");
            if let Some(blob) = st.models.get(&k) {
                blob.touch(epoch_rev);
            }
            k
        };

        // Prune stale contexts (`lag > max_lag` or old `generation_id`) and transient learner blobs
        // after updating `published_learner_key` / `published_learner_prev_key` so active XOR baselines survive
        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        // Drain up to remaining `target_games - prefilled_local_overflow` valid `lag <= max_lag` rollover packets
        let max_remote_take = target_games.saturating_sub(prefilled_local_overflow);
        let mut kept_overflow = VecDeque::new();
        while let Some(pkt) = st.sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if initial_rollover_packets.len() < max_remote_take {
                    initial_rollover_packets.push((pkt, ctx));
                } else {
                    kept_overflow.push_back(pkt);
                }
            }
        }
        st.sp_inbox = kept_overflow;

        let ref_anchor_key = anchor_eng.map(|ae| {
            WorkerCoordinator::register_engine_memoized(&mut st, ae, false, true, epoch_rev)
        });

        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                let memo_key = (entry.id.clone(), entry.snapshot_seq);
                let active_prob = probs.get(idx).copied().unwrap_or(0.0);
                let hash = if let Some(existing) = st.league_hash_memo.get(&memo_key).cloned()
                    && let Some(blob) = st.models.get(&existing)
                {
                    blob.cache_on_disk.store(true, Ordering::Relaxed);
                    blob.touch(epoch_rev);
                    existing
                } else if active_prob > 0.0 {
                    let w = entry.client.engine().export_weights();
                    let h = st.register_model(w, /*cache_on_disk=*/ true, epoch_rev);
                    st.league_hash_memo.insert(memo_key, h.clone());
                    h
                } else {
                    // Inactive cohort snapshot: placeholder key (sampling probability is 0.0)
                    format!("inactive_{}_{}", entry.id, entry.snapshot_seq)
                };
                entry_models.push((entry.id.clone(), hash));
            }
            Some(LeagueSamplingSpec {
                min_learner_seats: lg.config().min_learner_seats,
                self_play_seat_prob: lg.config().self_play_seat_prob,
                entry_models,
                sampling_probs: probs,
            })
        });

        cur_ctx = Arc::new(SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            sp_cfg: *cfg,
            league_spec: league_spec.clone(),
        });
        st.sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        st.active_job = ActiveJobSpec::SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            sp_cfg: *cfg,
            learner_key,
            ref_anchor_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    // Helper closure to replay remote Worker packets on Rayon CPU without silently dropping failures:
    // on any `Err(e)`, logs an explicit warning, removes `(epoch_rev, game_idx)` from `sp_completed_keys`,
    // and requeues `game_idx` into `sp_requeued_seeds` when it belongs to `st.current_epoch_rev`.
    let replay_remote_batch =
        |pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)>|
         -> Vec<(CompletedGameOutcome, OutcomeAttribution)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_self_play_game(&pkt, ctx.league_spec.as_ref(), &ctx.sp_cfg)
                    {
                        Ok(out) => Ok((out, OutcomeAttribution::Remote(ctx))),
                        Err(e) => Err((pkt.epoch_rev, pkt.game_idx, e)),
                    }
                })
                .collect();

            let mut ok_outcomes = Vec::with_capacity(results.len());
            let mut failed_keys = Vec::new();
            for res in results {
                match res {
                    Ok(pair) => ok_outcomes.push(pair),
                    Err((f_rev, f_gidx, err)) => {
                        eprintln!(
                            "[worker-pool] WARN: replay_compact_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
                        );
                        failed_keys.push((f_rev, f_gidx));
                    }
                }
            }
            if !failed_keys.is_empty() {
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                let cur_rev_now = st.current_epoch_rev;
                let mut requeued_cur = false;
                for (f_rev, f_gidx) in failed_keys {
                    st.sp_completed_keys.remove(&(f_rev, f_gidx));
                    if f_rev == cur_rev_now && !st.sp_requeued_seeds.contains(&f_gidx) {
                        st.sp_requeued_seeds.push_back(f_gidx);
                        requeued_cur = true;
                    }
                }
                if requeued_cur {
                    cvar.notify_all();
                }
            }
            ok_outcomes
        };

    if !initial_rollover_packets.is_empty() {
        completed_outcomes.extend(replay_remote_batch(initial_rollover_packets));
    }

    // 2. Hybrid Master + Remote Worker persistent rolling vectorized self-play loop:
    //    - Master checks `sp_completed_keys` so requeued seeds never produce duplicate samples.
    //    - When remote Workers are online, Master only spawns tables up to the actual unfulfilled
    //      deficit (`<= 128` tables, zero blind `256`-table overshoot), and smoothly drains any
    //      leftover in-flight Master tables across 1-2 short bursts (`<= 64` steps) even when
    //      remote rollover already filled `target_games`, completely eliminating Master table starvation
    let max_local_slots = if !master_participates {
        0
    } else if coord.connected_workers() > 0 {
        target_games.min(256)
    } else if allow_rollover {
        MAX_CONCURRENT_SELF_PLAY_TABLES
    } else {
        target_games.min(MAX_CONCURRENT_SELF_PLAY_TABLES)
    };

    let gating = InferenceGatingConfig::default();
    let league_ref: Option<&OpponentLeague> = league.as_deref();

    {
        let mut local_pool = coord.local_sp_pool.lock();

        // Prune stale, generation-crossed, or already-remotely-completed Master in-flight tables
        {
            let st = coord.shared.0.lock();
            for slot_opt in &mut local_pool.slots {
                let keep = slot_opt.as_ref().is_some_and(|sl| {
                    master_participates
                        && allow_rollover
                        && sl.generation_id == generation_id
                        && sl.epoch_rev <= epoch_rev
                        && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                        && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                });
                if !keep {
                    *slot_opt = None;
                }
            }
        }
        if max_local_slots == 0 {
            local_pool.slots.clear();
        } else if local_pool.slots.len() < max_local_slots {
            local_pool.slots.resize_with(max_local_slots, || None);
        }

        let mut active_local_count = local_pool.slots.iter().filter(|s| s.is_some()).count();
        let mut finished_local_slots: Vec<LocalSpTableSlot> = Vec::new();
        let mut leftover_drain_steps = 0usize;
        const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

        // Helper closure to drain newly arrived remote Worker packets and replay them on Rayon CPU
        let drain_remote_into =
            |completed: &mut Vec<(CompletedGameOutcome, OutcomeAttribution)>| {
                let mut batch_pkts: Vec<(CompactSelfPlayGame, Arc<SelfPlayEpochContext>)> =
                    Vec::new();
                {
                    let mut st = coord.shared.0.lock();
                    while completed.len() + batch_pkts.len() < target_games {
                        let Some(pkt) = st.sp_inbox.pop_front() else {
                            break;
                        };
                        if pkt.generation_id == generation_id
                            && pkt.epoch_rev <= epoch_rev
                            && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && let Some(ctx) = st.sp_contexts.get(&pkt.epoch_rev).cloned()
                        {
                            batch_pkts.push((pkt, ctx));
                        }
                    }
                }
                if !batch_pkts.is_empty() {
                    completed.extend(replay_remote_batch(batch_pkts));
                }
            };

        loop {
            let need_more_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if need_more_for_epoch {
                drain_remote_into(&mut completed_outcomes);
            }
            let still_need_for_epoch =
                completed_outcomes.len() + finished_local_slots.len() < target_games;
            if !still_need_for_epoch {
                // Epoch target is already satisfied. If Master still holds leftover in-flight tables
                // from an earlier shortfall, advance them up to `MAX_LEFTOVER_DRAIN_STEPS` batched
                // neural steps (`< 0.35s` on GPU) without spawning new tables so they finish cleanly
                // into `overflow_outcomes` instead of starving across epochs.
                if !allow_rollover
                    || active_local_count == 0
                    || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                {
                    break;
                }
                leftover_drain_steps += 1;
            }

            if still_need_for_epoch && max_local_slots > 0 {
                let n_remote = coord.connected_workers();
                let desired_cap = if n_remote > 0 {
                    max_local_slots.min(256)
                } else {
                    max_local_slots
                };
                if local_pool.slots.len() < desired_cap {
                    local_pool.slots.resize_with(desired_cap, || None);
                }
                let done_so_far = completed_outcomes.len() + finished_local_slots.len();
                let deficit = target_games.saturating_sub(done_so_far + active_local_count);
                let can_spawn = if n_remote > 0 || !allow_rollover {
                    deficit.min(desired_cap.saturating_sub(active_local_count))
                } else {
                    desired_cap.saturating_sub(active_local_count)
                };

                if can_spawn > 0 {
                    let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                    for (s_idx, s_opt) in local_pool.slots.iter().take(desired_cap).enumerate() {
                        if s_opt.is_none() {
                            empty_slot_indices.push(s_idx);
                            if empty_slot_indices.len() == can_spawn {
                                break;
                            }
                        }
                    }
                    if !empty_slot_indices.is_empty() {
                        let claimed_seeds = {
                            let mut st = coord.shared.0.lock();
                            let cap_total = if allow_rollover {
                                (target_games.saturating_mul(2)
                                    + st.total_worker_envs().saturating_mul(2)
                                    + desired_cap
                                    + 64)
                                    .min(u32::MAX as usize) as u32
                            } else {
                                target_games.min(u32::MAX as usize) as u32
                            };
                            st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                        };
                        if !claimed_seeds.is_empty() {
                            empty_slot_indices.truncate(claimed_seeds.len());
                            let new_tables: Vec<(usize, u32, ActiveSelfPlayTable)> =
                                empty_slot_indices
                                    .into_par_iter()
                                    .zip(claimed_seeds.into_par_iter())
                                    .map(|(slot_idx, g_idx)| {
                                        (
                                            slot_idx,
                                            g_idx,
                                            init_self_play_table(g_idx as usize, league_ref, cfg),
                                        )
                                    })
                                    .collect();
                            for (slot_idx, g_idx, tbl) in new_tables {
                                let opp_engines: [Option<Arc<InferenceEngine>>; 4] =
                                    std::array::from_fn(|seat| {
                                        if tbl.is_learner[seat] {
                                            None
                                        } else {
                                            tbl.opp_indices[seat].and_then(|idx| {
                                                league_ref
                                                    .and_then(|lg| lg.entries().get(idx))
                                                    .map(|e| Arc::clone(e.client.engine()))
                                            })
                                        }
                                    });
                                let opp_ids: [Option<String>; 4] = std::array::from_fn(|seat| {
                                    if tbl.is_learner[seat] {
                                        None
                                    } else {
                                        tbl.opp_indices[seat].and_then(|idx| {
                                            league_ref
                                                .and_then(|lg| lg.entries().get(idx))
                                                .map(|e| e.id.clone())
                                        })
                                    }
                                });
                                local_pool.slots[slot_idx] = Some(LocalSpTableSlot {
                                    epoch_rev,
                                    generation_id,
                                    game_idx: g_idx,
                                    opp_engines,
                                    opp_ids,
                                    tbl,
                                });
                                active_local_count += 1;
                            }
                        }
                    }
                }
            }

            if active_local_count == 0 {
                if !still_need_for_epoch {
                    break;
                }
                let (lock, cvar) = &*coord.shared;
                let mut st = lock.lock();
                if st.sp_inbox.is_empty() {
                    cvar.wait_for(&mut st, Duration::from_millis(20));
                }
                continue;
            }

            let pool_len = local_pool.slots.len();
            let first_pass: Vec<(usize, Option<crate::runner::PendingTableDecision>)> = local_pool
                .slots
                .par_iter_mut()
                .enumerate()
                .filter_map(|(slot_idx, slot_opt)| {
                    slot_opt.as_mut().map(|sl| {
                        advance_table_to_next_neural_decision(
                            slot_idx,
                            &mut sl.tbl,
                            cfg.collect_oracle_obs,
                        )
                        .map(|dec| (slot_idx, dec))
                    })
                })
                .collect::<Result<Vec<_>>>()?;

            let mut pending = Vec::with_capacity(active_local_count);
            let mut newly_done = Vec::new();
            for (slot_idx, dec_opt) in first_pass {
                if let Some(dec) = dec_opt {
                    pending.push(dec);
                } else {
                    let done_sl = local_pool.slots[slot_idx]
                        .take()
                        .expect("finished slot occupied");
                    active_local_count -= 1;
                    newly_done.push(done_sl);
                }
            }
            if !newly_done.is_empty() {
                let mut st = coord.shared.0.lock();
                let cur_rev_now = st.current_epoch_rev;
                for done_sl in newly_done {
                    if done_sl.epoch_rev == cur_rev_now {
                        st.sp_requeued_seeds.retain(|&s| s != done_sl.game_idx);
                    }
                    // Deduplicate immediately before counting toward `target_games` so a requeue
                    // race never causes the epoch loop to exit short of `target_games`
                    if st
                        .sp_completed_keys
                        .insert((done_sl.epoch_rev, done_sl.game_idx))
                    {
                        finished_local_slots.push(done_sl);
                    }
                }
            }

            if pending.is_empty()
                || (still_need_for_epoch
                    && completed_outcomes.len() + finished_local_slots.len() >= target_games
                    && active_local_count == 0)
            {
                continue;
            }

            let p_len = pending.len();
            let mut resolved: Vec<Option<crate::runner::ResolvedTableDecision>> =
                (0..p_len).map(|_| None).collect();

            let mut lrn_indices = Vec::with_capacity(p_len);
            let mut lrn_pubs = Vec::with_capacity(p_len);
            let mut lrn_oras = cfg.collect_oracle_obs.then(|| Vec::with_capacity(p_len));
            let mut lrn_masks = Vec::with_capacity(p_len);
            let mut lrn_rws = Vec::with_capacity(p_len);
            let mut opp_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<usize>)> = HashMap::new();

            for (p_idx, req) in pending.iter().enumerate() {
                if req.is_learner_seat {
                    lrn_indices.push(p_idx);
                    lrn_pubs.push(req.pub_obs.clone());
                    if let Some(ref mut oras_vec) = lrn_oras {
                        oras_vec.push(
                            req.ora_obs
                                .clone()
                                .expect("learner decision collected ora_obs"),
                        );
                    }
                    lrn_masks.push(req.legal_mask);
                    lrn_rws.push(req.rank_weights);
                } else {
                    let opp_eng = local_pool.slots[req.table_slot]
                        .as_ref()
                        .and_then(|sl| sl.opp_engines[req.seat as usize].as_ref())
                        .cloned()
                        .unwrap_or_else(|| Arc::clone(learner_eng));
                    let ptr_key = Arc::as_ptr(&opp_eng) as usize;
                    opp_groups
                        .entry(ptr_key)
                        .or_insert_with(|| (opp_eng, Vec::new()))
                        .1
                        .push(p_idx);
                }
            }

            if !lrn_indices.is_empty() {
                let lrn_outs = forward_engine_chunked(
                    learner_eng,
                    &lrn_pubs,
                    lrn_oras.as_deref(),
                    &lrn_masks,
                    &lrn_rws,
                    gating,
                );
                if let Some(a_eng) = anchor_eng {
                    let anc_outs = forward_engine_chunked(
                        a_eng, &lrn_pubs, None, &lrn_masks, &lrn_rws, gating,
                    );
                    for ((&p_idx, out), a_out) in lrn_indices.iter().zip(lrn_outs).zip(anc_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: Some(a_out.masked_log_probs),
                        });
                    }
                } else {
                    for (&p_idx, out) in lrn_indices.iter().zip(lrn_outs) {
                        resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                            out,
                            ref_log_probs: None,
                        });
                    }
                }
            }

            for (_ptr_key, (opp_eng, bucket)) in opp_groups {
                let mut b_pubs = Vec::with_capacity(bucket.len());
                let mut b_masks = Vec::with_capacity(bucket.len());
                let mut b_rws = Vec::with_capacity(bucket.len());
                for &p_idx in &bucket {
                    let req = &pending[p_idx];
                    b_pubs.push(req.pub_obs.clone());
                    b_masks.push(req.legal_mask);
                    b_rws.push(req.rank_weights);
                }
                let b_outs =
                    forward_engine_chunked(&opp_eng, &b_pubs, None, &b_masks, &b_rws, gating);
                for (p_idx, out) in bucket.into_iter().zip(b_outs) {
                    resolved[p_idx] = Some(crate::runner::ResolvedTableDecision {
                        out,
                        ref_log_probs: None,
                    });
                }
            }

            let mut by_slot: Vec<
                Option<(
                    crate::runner::PendingTableDecision,
                    crate::runner::ResolvedTableDecision,
                )>,
            > = (0..pool_len).map(|_| None).collect();
            for (req, res_opt) in pending.into_iter().zip(resolved) {
                let slot = req.table_slot;
                by_slot[slot] = Some((req, res_opt.expect("every pending decision resolved")));
            }

            local_pool
                .slots
                .par_iter_mut()
                .zip(by_slot.into_par_iter())
                .try_for_each(|(slot_opt, item_opt)| -> Result<()> {
                    let (Some(sl), Some((req, res))) = (slot_opt.as_mut(), item_opt) else {
                        return Ok(());
                    };
                    let tbl = &mut sl.tbl;
                    let (action, behavior_log_prob) = sample_policy_action(
                        &res.out,
                        req.legal_mask,
                        cfg.temperature,
                        &mut tbl.rng,
                    );
                    if req.is_learner_seat {
                        let ref_lp = res.ref_log_probs.unwrap_or(res.out.masked_log_probs);
                        tbl.seat_steps[req.seat as usize].push(crate::buffer::StepRecord {
                            game_id: tbl.game_id,
                            seat: req.seat,
                            kyoku_seq: req.kyoku_seq,
                            is_micro_followup: req.is_micro_followup,
                            is_forced: req.is_forced,
                            pub_obs: req.pub_obs,
                            ora_obs: req.ora_obs,
                            rank_weights: req.rank_weights,
                            legal_mask: req.legal_mask,
                            action,
                            behavior_log_prob,
                            ref_log_probs: ref_lp,
                            v_public_pred: res.out.v_dp,
                            v_oracle_pred: res.out.oracle_v_dp,
                            kyoku_net_delta: 0.0,
                            post_kyoku_table_v_dp: None,
                            terminal_v_dp: [0.0; 4],
                            terminal_utility: 0.0,
                        });
                    }
                    if !tbl.game.kyoku.apply_action(req.seat, action) {
                        bail!(
                            "Failed to apply legal action {:?} for seat {} in phase {:?}",
                            action,
                            req.seat,
                            tbl.game.kyoku.phase
                        );
                    }
                    Ok(())
                })?;
        }

        // 3. Batch-evaluate `TableValueHead` across all locally finished Master tables (zero truncation:
        //    any surplus outcomes beyond `target_games` roll cleanly into `local_pool.overflow_outcomes`!).
        if !finished_local_slots.is_empty() {
            if learner_eng.config().generation == ModelGeneration::V2 {
                let total_boundaries: usize = finished_local_slots
                    .iter()
                    .map(|sl| sl.tbl.pending_table_queries.len())
                    .sum();
                if total_boundaries > 0 {
                    let mut tv_meta = Vec::with_capacity(total_boundaries);
                    let mut quad_obs = Vec::with_capacity(total_boundaries);
                    let mut quad_rws = Vec::with_capacity(total_boundaries);
                    for (g_idx, sl) in finished_local_slots.iter().enumerate() {
                        for q in &sl.tbl.pending_table_queries {
                            tv_meta.push((g_idx, q.seat_ranges));
                            quad_obs.push(q.table_obs_4seat);
                            quad_rws.push(sl.tbl.rank_weights);
                        }
                    }
                    let centered_quads =
                        eval_centered_table_values_4seat(learner_eng, &quad_obs, &quad_rws);
                    for ((g_idx, seat_ranges), centered_4) in
                        tv_meta.into_iter().zip(centered_quads)
                    {
                        for (s_idx, range_opt) in seat_ranges.into_iter().enumerate() {
                            if let Some((step_start, step_end)) = range_opt {
                                let tv = centered_4[s_idx];
                                for step in &mut finished_local_slots[g_idx].tbl.seat_steps[s_idx]
                                    [step_start..step_end]
                                {
                                    step.post_kyoku_table_v_dp = Some(tv);
                                }
                            }
                        }
                    }
                }
            }

            let finalized_local: Vec<LocalFinalizedSpOutcome> = finished_local_slots
                .into_par_iter()
                .map(|sl| {
                    finalize_table_outcome(sl.tbl)
                        .map(|out| (out, sl.epoch_rev, sl.generation_id, sl.game_idx, sl.opp_ids))
                })
                .collect::<Result<Vec<_>>>()?;
            for (out, f_rev, f_gen, f_gidx, f_ids) in finalized_local {
                if completed_outcomes.len() < target_games {
                    completed_outcomes.push((out, OutcomeAttribution::Local(f_ids)));
                } else if allow_rollover {
                    local_pool
                        .overflow_outcomes
                        .push_back((out, f_rev, f_gen, f_gidx, f_ids));
                }
            }
        }
    }

    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(o, _)| o.episodes.first().map_or(u64::MAX, |e| e.game_id));

    // 4. Update `OpponentLeague` Elo & winrates resolving opponent IDs safely across epoch & eviction boundaries
    if let Some(lg) = league.as_mut() {
        for (out, attr) in &completed_outcomes {
            match attr {
                OutcomeAttribution::Remote(ctx) => {
                    if ctx.epoch_rev != epoch_rev {
                        let mut opp_ids: [Option<&str>; 4] = [None; 4];
                        if let Some(ref spec) = ctx.league_spec {
                            for (s, opp_slot) in opp_ids.iter_mut().enumerate() {
                                if !out.is_learner[s]
                                    && let Some(idx) = out.opp_indices[s]
                                    && let Some((id_str, _)) = spec.entry_models.get(idx)
                                {
                                    *opp_slot = Some(id_str.as_str());
                                }
                            }
                        }
                        lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                    } else {
                        lg.record_game_outcome(&out.opp_indices, &out.is_learner, out.final_ranks);
                    }
                }
                OutcomeAttribution::Local(local_ids) => {
                    let opp_ids: [Option<&str>; 4] =
                        std::array::from_fn(|s| local_ids[s].as_deref());
                    lg.record_game_outcome_by_ids(&opp_ids, &out.is_learner, out.final_ranks);
                }
            }
        }
    }

    let raw_outcomes: Vec<CompletedGameOutcome> =
        completed_outcomes.into_iter().map(|(o, _)| o).collect();
    Ok(aggregate_self_play_outcomes(raw_outcomes))
}
