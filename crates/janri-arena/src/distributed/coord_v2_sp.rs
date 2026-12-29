use super::coordinator::*;
use super::wire::*;
use crate::league::{LeagueSamplingSpec, OpponentLeague};
use crate::runner::SelfPlayStats;
use crate::v2_runner::{
    ActiveV2RolloutSlot, CompactV2SelfPlayGame, MAX_CONCURRENT_V2_SELF_PLAY_TABLES,
    V2CompactHanchanReplay, V2RolloutDeviceShard, V2SelfPlayConfig,
    aggregate_v2_compact_hanchans_stats, replay_compact_v2_self_play_game_hanchan,
    run_v2_self_play_compact_hanchans_sharded, step_active_v2_rollout_slots,
};
use anyhow::{Result, bail};
use janri_nn::{InferenceEngine, ModelGeneration};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

/// Run `cfg.num_games` `Janri v2` (`684`-action stateful `RingHistory` FTT) self-play games across
/// Master + any connected hot-plug WebSocket Workers.
///
/// Remote Workers transmit only ultra-compact `< 2 KB/game` [`CompactV2SelfPlayGame`] replay packets
/// (zero expanded observation tensors), which Master's multi-core Rayon CPU deterministically
/// reconstructs into full whole-kyoku [`V2KyokuRecord`] sequences.
fn collect_v2_compact_self_play_outcomes_distributed_sharded(
    shards: &[V2RolloutDeviceShard],
    mut league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coord: &WorkerCoordinator,
) -> Result<Vec<Arc<V2CompactHanchanReplay>>> {
    if shards.is_empty() {
        bail!("collect_v2_compact_self_play_outcomes_distributed_sharded requires >= 1 shard");
    }
    let target_games = cfg.num_games;
    if target_games == 0 {
        return Ok(Vec::new());
    }

    let sync_every = coord.cfg.worker_sync_every.max(1) as u64;
    let allow_rollover = coord.cfg.allow_rollover_overshoot;
    let max_lag = if allow_rollover { sync_every.max(1) } else { 0 };
    let master_participates = coord.cfg.master_participates;
    let learner_eng_0 = &shards[0].learner_eng;

    let mut ready_packets: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);

    // 1. Register V2 learner & active PFSP league models, publish `ActiveJobSpec::V2SelfPlay`,
    //    and drain valid `lag <= max_lag` rollover packets from all Master pools + remote `v2_sp_inbox`
    let cur_ctx: Arc<V2SelfPlayEpochContext>;
    {
        let mut local_pools = coord.local_v2_sp_pools.lock();
        if local_pools.len() > shards.len() {
            for mut extra in local_pools.drain(shards.len()..) {
                let drained: Vec<_> = extra.slots.drain(..).flatten().collect();
                for sl in drained {
                    let _ = sl.release_rings_and_into_compact(&mut extra.ring_pool);
                }
                extra.overflow_packets.clear();
                extra.ring_pool.clear_all();
            }
        }
        while local_pools.len() < shards.len() {
            local_pools.push(LocalMasterV2SpPool::default());
        }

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

        let need_learner_sync = match &st.published_learner_key {
            Some(existing_key) if st.models.contains_key(existing_key) => {
                st.published_learner_gen_id != generation_id
                    || epoch_rev >= st.published_learner_sync_rev.saturating_add(sync_every)
            }
            _ => true,
        };
        let learner_key = if need_learner_sync {
            let learner_w = learner_eng_0.export_weights();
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

        let min_valid_rev = epoch_rev.saturating_sub(max_lag);
        st.v2_sp_contexts
            .retain(|&rev, ctx| rev >= min_valid_rev && ctx.generation_id == generation_id);
        st.sp_completed_keys
            .retain(|&(rev, _)| rev >= min_valid_rev);
        st.prune_stale_transient_models(min_valid_rev);

        let mut opp_is_v2 = Vec::new();
        let league_spec = league.as_deref().and_then(|lg| {
            if lg.is_empty() {
                return None;
            }
            let probs = lg.sampling_probabilities();
            let mut entry_models = Vec::with_capacity(lg.len());
            opp_is_v2.reserve(lg.len());
            for (idx, entry) in lg.entries().iter().enumerate() {
                opp_is_v2.push(entry.client.engine().generation() == ModelGeneration::V2);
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

        cur_ctx = Arc::new(V2SelfPlayEpochContext {
            epoch_rev,
            generation_id,
            v2_sp_cfg: *cfg,
            league_spec: league_spec.clone(),
            opp_is_v2,
        });
        st.v2_sp_contexts.insert(epoch_rev, Arc::clone(&cur_ctx));

        // Drain valid Master-side overflow packets across all local shards first
        for local_pool in local_pools.iter_mut() {
            let mut kept_local = VecDeque::new();
            while let Some(pkt) = local_pool.overflow_packets.pop_front() {
                if master_participates
                    && allow_rollover
                    && pkt.generation_id == generation_id
                    && pkt.epoch_rev <= epoch_rev
                    && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                    && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
                {
                    if ready_packets.len() < target_games {
                        ready_packets.push((pkt, ctx));
                    } else {
                        kept_local.push_back(pkt);
                    }
                }
            }
            local_pool.overflow_packets = kept_local;
        }

        // Drain valid remote Worker rollover packets up to remaining `target_games`
        let mut kept_remote = VecDeque::new();
        while let Some(pkt) = st.v2_sp_inbox.pop_front() {
            if pkt.generation_id == generation_id
                && pkt.epoch_rev <= epoch_rev
                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
            {
                if ready_packets.len() < target_games {
                    ready_packets.push((pkt, ctx));
                } else {
                    kept_remote.push_back(pkt);
                }
            }
        }
        st.v2_sp_inbox = kept_remote;

        st.active_job = ActiveJobSpec::V2SelfPlay {
            job_id,
            epoch_rev,
            generation_id,
            max_epoch_lag: max_lag,
            v2_sp_cfg: *cfg,
            learner_key,
            league_spec,
        };
        st.broadcast_active_job();
    }

    let replay_v2_batch =
        |pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)>|
         -> Vec<(Arc<V2CompactHanchanReplay>, Arc<V2SelfPlayEpochContext>)> {
            if pkts.is_empty() {
                return Vec::new();
            }
            let results: Vec<_> = pkts
                .into_par_iter()
                .map(|(pkt, ctx)| {
                    match replay_compact_v2_self_play_game_hanchan(
                        &pkt,
                        ctx.league_spec.as_ref(),
                        Some(&ctx.opp_is_v2),
                        &ctx.v2_sp_cfg,
                    ) {
                        Ok(out) => Ok((out, ctx)),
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
                            "[worker-pool] WARN: replay_compact_v2_self_play_game failed for (epoch_rev={f_rev}, game_idx={f_gidx}): {err:#}; requeuing seed"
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

    let mut initial_completed: Vec<(Arc<V2CompactHanchanReplay>, Arc<V2SelfPlayEpochContext>)> =
        Vec::with_capacity(target_games + 16);
    if !ready_packets.is_empty() {
        initial_completed.extend(replay_v2_batch(ready_packets));
    }

    // 2. Hybrid Multi-Shard Master + Remote Worker rolling V2 `RingHistory` self-play loop
    let n_local = shards.len().max(1);
    let per_gpu_cap = cfg
        .max_concurrent_tables
        .clamp(1, MAX_CONCURRENT_V2_SELF_PLAY_TABLES);
    let n_remote = coord.connected_workers();
    let max_local_slots = if !master_participates {
        0
    } else if n_remote > 0 {
        if target_games <= 32 {
            target_games.div_ceil(n_local).clamp(1, 16).min(per_gpu_cap)
        } else {
            (target_games / (n_local + n_remote))
                .clamp(16, per_gpu_cap)
                .min(target_games)
        }
    } else if allow_rollover {
        per_gpu_cap
    } else {
        target_games.div_ceil(n_local).max(1).min(per_gpu_cap)
    };

    let completed_len = AtomicUsize::new(initial_completed.len());
    let completed_mutex = Mutex::new(initial_completed);
    let active_local_total = AtomicUsize::new(0);

    {
        let mut local_pools = coord.local_v2_sp_pools.lock();
        // Prepare each shard's local ring pool and count retained rollover slots before launching threads.
        for (shard, local_pool) in shards.iter().zip(local_pools.iter_mut()) {
            let mut active_master_ptrs: Vec<usize> =
                vec![Arc::as_ptr(&shard.learner_eng) as usize];
            if let Some(ref spec) = cur_ctx.league_spec {
                for (e_opt, &p) in shard.opp_engines.iter().zip(spec.sampling_probs.iter()) {
                    if p > 0.0
                        && let Some(eng) = e_opt.as_ref()
                    {
                        active_master_ptrs.push(Arc::as_ptr(eng) as usize);
                    }
                }
            }
            local_pool.ring_pool.set_active_engines(&active_master_ptrs);
            {
                let st = coord.shared.0.lock();
                let mut to_release = Vec::new();
                for slot_opt in &mut local_pool.slots {
                    let keep = slot_opt.as_ref().is_some_and(|sl| {
                        master_participates
                            && allow_rollover
                            && sl.generation_id == generation_id
                            && sl.epoch_rev <= epoch_rev
                            && sl.epoch_rev.saturating_add(max_lag) >= epoch_rev
                            && !st.sp_completed_keys.contains(&(sl.epoch_rev, sl.game_idx))
                    });
                    if !keep && let Some(evicted) = slot_opt.take() {
                        to_release.push(evicted);
                    }
                }
                drop(st);
                for evicted in to_release {
                    let _ = evicted.release_rings_and_into_compact(&mut local_pool.ring_pool);
                }
            }
            if max_local_slots == 0 {
                let drained: Vec<_> = local_pool.slots.drain(..).flatten().collect();
                for sl in drained {
                    let _ = sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                }
            } else if local_pool.slots.len() < max_local_slots {
                local_pool.slots.resize_with(max_local_slots, || None);
            }
            let retained = local_pool.slots.iter().filter(|s| s.is_some()).count();
            active_local_total.fetch_add(retained, Ordering::Relaxed);
        }

        let run_shard_loop =
            |shard: &V2RolloutDeviceShard, local_pool: &mut LocalMasterV2SpPool| -> Result<()> {
                let mut active_local_count =
                    local_pool.slots.iter().filter(|s| s.is_some()).count();
                let mut leftover_drain_steps = 0usize;
                const MAX_LEFTOVER_DRAIN_STEPS: usize = 64;

                let drain_remote = || {
                    let mut batch_pkts: Vec<(CompactV2SelfPlayGame, Arc<V2SelfPlayEpochContext>)> =
                        Vec::new();
                    let cur_done = completed_len.load(Ordering::Acquire);
                    if cur_done >= target_games {
                        return;
                    }
                    let room = target_games.saturating_sub(cur_done);
                    {
                        let mut st = coord.shared.0.lock();
                        while batch_pkts.len() < room {
                            let Some(pkt) = st.v2_sp_inbox.pop_front() else {
                                break;
                            };
                            if pkt.generation_id == generation_id
                                && pkt.epoch_rev <= epoch_rev
                                && pkt.epoch_rev.saturating_add(max_lag) >= epoch_rev
                                && let Some(ctx) = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned()
                            {
                                batch_pkts.push((pkt, ctx));
                            }
                        }
                    }
                    if !batch_pkts.is_empty() {
                        let replayed = replay_v2_batch(batch_pkts);
                        if !replayed.is_empty() {
                            let mut comp = completed_mutex.lock();
                            let new_len = {
                                comp.extend(replayed);
                                comp.len()
                            };
                            completed_len.store(new_len, Ordering::Release);
                            drop(comp);
                            if new_len >= target_games {
                                coord.shared.1.notify_all();
                            }
                        }
                    }
                };

                loop {
                    if completed_len.load(Ordering::Acquire) < target_games {
                        drain_remote();
                    }
                    let still_need_for_epoch =
                        completed_len.load(Ordering::Acquire) < target_games;
                    if !still_need_for_epoch {
                        if !allow_rollover
                            || active_local_count == 0
                            || leftover_drain_steps >= MAX_LEFTOVER_DRAIN_STEPS
                        {
                            break;
                        }
                        leftover_drain_steps += 1;
                    }

                    if still_need_for_epoch && max_local_slots > 0 {
                        let n_rem_now = coord.connected_workers();
                        let desired_cap = max_local_slots;
                        if local_pool.slots.len() < desired_cap {
                            local_pool.slots.resize_with(desired_cap, || None);
                        }
                        let done_now = completed_len.load(Ordering::Acquire);
                        let active_all = active_local_total.load(Ordering::Acquire);
                        let deficit = target_games.saturating_sub(done_now + active_all);
                        let can_spawn = if n_rem_now > 0 || !allow_rollover {
                            deficit.min(desired_cap.saturating_sub(active_local_count))
                        } else {
                            desired_cap.saturating_sub(active_local_count)
                        };

                        if can_spawn > 0 {
                            let mut empty_slot_indices = Vec::with_capacity(can_spawn);
                            for (s_idx, s_opt) in
                                local_pool.slots.iter().take(desired_cap).enumerate()
                            {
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
                                            + desired_cap.saturating_mul(n_local)
                                            + 32)
                                            .min(u32::MAX as usize)
                                            as u32
                                    } else {
                                        target_games.min(u32::MAX as usize) as u32
                                    };
                                    st.claim_sp_seeds_locked(empty_slot_indices.len(), cap_total)
                                };
                                for (slot_idx, g_idx) in
                                    empty_slot_indices.into_iter().zip(claimed_seeds)
                                {
                                    let num_p = cfg.ruleset_mix.num_players();
                                    let def_lrn = if num_p == 3 {
                                        [true, true, true, false]
                                    } else {
                                        [true; 4]
                                    };
                                    let sl = ActiveV2RolloutSlot::new(
                                        0,
                                        epoch_rev,
                                        generation_id,
                                        0,
                                        g_idx,
                                        cfg,
                                        &shard.learner_eng,
                                        |idx| {
                                            shard
                                                .opp_engines
                                                .get(idx)
                                                .and_then(|o| o.as_ref())
                                                .cloned()
                                        },
                                        |rng| match cur_ctx.league_spec.as_ref() {
                                            Some(spec) => {
                                                spec.sample_table_opponents_for_players(num_p, rng)
                                            }
                                            None => ([None; 4], def_lrn),
                                        },
                                        &mut local_pool.ring_pool,
                                    );
                                    local_pool.slots[slot_idx] = Some(sl);
                                    active_local_count += 1;
                                    active_local_total.fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    }

                    if active_local_count == 0 {
                        if completed_len.load(Ordering::Acquire) >= target_games {
                            break;
                        }
                        let (lock, cvar) = &*coord.shared;
                        let mut st = lock.lock();
                        if st.v2_sp_inbox.is_empty()
                            && completed_len.load(Ordering::Acquire) < target_games
                        {
                            cvar.wait_for(&mut st, Duration::from_millis(20));
                        }
                        continue;
                    }

                    let done_slots = step_active_v2_rollout_slots(&mut local_pool.slots)?;
                    if !done_slots.is_empty() {
                        let mut to_replay_now: Vec<(
                            CompactV2SelfPlayGame,
                            Arc<V2SelfPlayEpochContext>,
                        )> = Vec::new();
                        for done_sl in done_slots {
                            active_local_count -= 1;
                            active_local_total.fetch_sub(1, Ordering::Relaxed);
                            let pkt =
                                done_sl.release_rings_and_into_compact(&mut local_pool.ring_pool);
                            let (accepted, ctx_opt) = {
                                let mut st = coord.shared.0.lock();
                                if pkt.epoch_rev == st.current_epoch_rev {
                                    st.sp_requeued_seeds.retain(|&s| s != pkt.game_idx);
                                }
                                let ins = st.sp_completed_keys.insert((pkt.epoch_rev, pkt.game_idx));
                                let ctx = st.v2_sp_contexts.get(&pkt.epoch_rev).cloned();
                                (ins, ctx)
                            };
                            if accepted && let Some(ctx) = ctx_opt {
                                if completed_len.load(Ordering::Acquire) + to_replay_now.len()
                                    < target_games
                                {
                                    to_replay_now.push((pkt, ctx));
                                } else if allow_rollover {
                                    local_pool.overflow_packets.push_back(pkt);
                                }
                            }
                        }
                        if !to_replay_now.is_empty() {
                            let replayed = replay_v2_batch(to_replay_now);
                            if !replayed.is_empty() {
                                let mut comp = completed_mutex.lock();
                                let new_len = {
                                    comp.extend(replayed);
                                    comp.len()
                                };
                                completed_len.store(new_len, Ordering::Release);
                                drop(comp);
                                if new_len >= target_games {
                                    coord.shared.1.notify_all();
                                }
                            }
                        }
                    }
                }
                Ok(())
            };

        if shards.len() == 1 {
            run_shard_loop(&shards[0], &mut local_pools[0])?;
        } else {
            let results: Vec<Result<()>> = std::thread::scope(|sc| {
                let mut handles = Vec::with_capacity(shards.len());
                for (shard, pool) in shards.iter().zip(local_pools.iter_mut()) {
                    handles.push(sc.spawn(move || run_shard_loop(shard, pool)));
                }
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| bail!("V2 distributed rollout shard panicked"))
                    })
                    .collect()
            });
            for r in results {
                r?;
            }
        }
    }

    let mut completed_outcomes = completed_mutex.into_inner();
    completed_outcomes.truncate(target_games);
    completed_outcomes.sort_by_key(|(hc, _)| hc.game_id);

    if let Some(lg) = league.as_mut() {
        for (out, ctx) in &completed_outcomes {
            let ctx_np = ctx.v2_sp_cfg.ruleset_mix.num_players();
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
                lg.record_game_outcome_by_ids_for_players(
                    ctx_np,
                    &opp_ids,
                    &out.is_learner,
                    out.final_ranks,
                );
            } else {
                lg.record_game_outcome_for_players(
                    ctx_np,
                    &out.opp_indices,
                    &out.is_learner,
                    out.final_ranks,
                );
            }
        }
    }

    Ok(completed_outcomes.into_iter().map(|(hc, _)| hc).collect())
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games across one or more local
/// [`V2RolloutDeviceShard`] GPUs plus any connected remote WebSocket Workers.
pub fn run_v2_self_play_compact_hanchans_distributed_sharded(
    shards: &[V2RolloutDeviceShard],
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    if shards.is_empty() {
        bail!("run_v2_self_play_compact_hanchans_distributed_sharded requires >= 1 device shard");
    }
    let Some(coord) = coordinator else {
        return run_v2_self_play_compact_hanchans_sharded(shards, league, cfg);
    };
    let hanchans = collect_v2_compact_self_play_outcomes_distributed_sharded(
        shards,
        league,
        cfg,
        epoch_rev,
        generation_id,
        coord,
    )?;
    let stats = aggregate_v2_compact_hanchans_stats(&hanchans);
    Ok((hanchans, stats))
}

/// Run `cfg.num_games` `Janri v2` distributed self-play games returning compact whole-Hanchan
/// [`Arc<V2CompactHanchanReplay>`] trajectories (`~6-12 KB/game`, retaining every occurred table kyoku).
pub fn run_v2_self_play_compact_hanchans_distributed(
    learner_eng: &Arc<InferenceEngine>,
    league: Option<&mut OpponentLeague>,
    cfg: &V2SelfPlayConfig,
    epoch_rev: u64,
    generation_id: u64,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(Vec<Arc<V2CompactHanchanReplay>>, SelfPlayStats)> {
    let opp_engines: Vec<Option<Arc<InferenceEngine>>> = league
        .as_ref()
        .map(|lg| {
            lg.entries()
                .iter()
                .map(|e| Some(Arc::clone(e.client.engine())))
                .collect()
        })
        .unwrap_or_default();
    let shard = V2RolloutDeviceShard {
        learner_eng: Arc::clone(learner_eng),
        opp_engines,
    };
    run_v2_self_play_compact_hanchans_distributed_sharded(
        std::slice::from_ref(&shard),
        league,
        cfg,
        epoch_rev,
        generation_id,
        coordinator,
    )
}
