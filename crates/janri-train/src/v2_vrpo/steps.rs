use super::config::V2VrpoConfig;
use super::eval::{
    FlatActorSeatTargets, FlatCriticSeatTargets, MaterializedHanchanCache, SeatKyokuRef,
    TableScoreboardSample,
};
use janri_arena::{V2CompactHanchanReplay, V2KyokuRecord};
use janri_core::{NUM_V2_ACTIONS, V2Action, V2RewardCond};
use janri_nn::{
    TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2GlobalDenoms, V2MuonAdamwConfig,
    V2SeqTrainMicroBatch, V2TrainMetrics, V2TrainMode,
};
use janri_obs::{
    NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS,
    V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS,
};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use std::sync::Arc;

pub(crate) fn bounded_seq_microbatch_ranges<F: Fn(usize) -> usize>(
    total: usize,
    frame_len_at: F,
    max_seqs: usize,
) -> Vec<(usize, usize)> {
    if total == 0 {
        return Vec::new();
    }
    let cap_seqs = max_seqs.max(1);
    let cap_frames = cap_seqs.saturating_mul(96).max(96);
    let mut ranges = Vec::with_capacity(total.div_ceil(cap_seqs));
    let mut start = 0usize;
    while start < total {
        let mut end = start + 1;
        let mut max_t = frame_len_at(start).max(1);
        while end < total && (end - start) < cap_seqs {
            let cand_max_t = max_t.max(frame_len_at(end).max(1));
            if (end - start + 1).saturating_mul(cand_max_t) > cap_frames {
                break;
            }
            max_t = cand_max_t;
            end += 1;
        }
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Pack a Step 1 `ActorOnly` DR-VRPO micro-batch (zero `ora_sp`/`ora_gl`/`table_*` allocation).
fn pack_v2_actor_only_microbatch(
    items: &[(&V2KyokuRecord, &FlatActorSeatTargets)],
    num_players: u8,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = items
        .iter()
        .map(|(k, _)| k.frames.len())
        .max()
        .unwrap_or(1)
        .max(1);
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = Vec::with_capacity(b * 6);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
    let mut old_log_probs = vec![0.0f32; bt];
    let mut tilde_q_adv684 = vec![0.0f32; bt * NUM_V2_ACTIONS];
    let mut tilde_residuals = vec![0.0f32; bt];
    let mut beh_corrs = vec![1.0f32; bt];

    for (bi, &(ky, tgt)) in items.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_actor_inactive() {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            old_log_probs[idx] = tgt.old_log_probs[ti];
            tilde_residuals[idx] = tgt.tilde_residuals[ti];
            beh_corrs[idx] = tgt.beh_corrs[ti];

            let mut cur = tgt.frame_legal_offsets[ti] as usize;
            let dst_p = &mut old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
            let dst_q = &mut tilde_q_adv684[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS];
            for a in fr.legal_mask.iter() {
                dst_p[a.index()] = tgt.legal_old_probs[cur];
                dst_q[a.index()] = tgt.legal_q_adv[cur];
                cur += 1;
            }
            debug_assert_eq!(cur, tgt.frame_legal_offsets[ti + 1] as usize);
        }
    }

    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20: Vec::new(),
        ora_sp: Vec::new(),
        ora_gl: Vec::new(),
        aux_wait_targets: Vec::new(),
        aux_own_targets: Vec::new(),
        aux_danger_targets: Vec::new(),
        ending_targets: Vec::new(),
        old_probs,
        old_log_probs,
        tilde_q_adv684,
        tilde_residuals,
        beh_corrs,
        table_batch_size: 0,
        table_obs_f32: Vec::new(),
        table_cond6_f32: Vec::new(),
        terminal_v5: Vec::new(),
    }
}

/// Pack a Step 2 Critic micro-batch (`CriticWithPubAux` or `CriticOnlyNoAux`) with decoupled
/// `table_samples` and zero `old_probs` allocation (uniform-legal-mean Dueling!).
fn pack_v2_critic_microbatch(
    items: &[(&V2KyokuRecord, &FlatCriticSeatTargets)],
    table_samples: &[TableScoreboardSample],
    include_aux: bool,
    num_players: u8,
) -> V2SeqTrainMicroBatch {
    let b = items.len();
    let t_max = if b == 0 {
        0
    } else {
        items
            .iter()
            .map(|(k, _)| k.frames.len())
            .max()
            .unwrap_or(1)
            .max(1)
    };
    let bt = b * t_max;
    let cells_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let cont_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let aux_stride = 3 * NUM_TILE_TOKENS;

    let mut seq_lens = Vec::with_capacity(b);
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * cells_stride];
    let mut cont_f32 = vec![0.0f32; bt * cont_stride];
    let mut alphas_f32 = vec![V2_DEFAULT_EVAL_ALPHA; bt];
    let mut cond6_f32 = Vec::with_capacity(b * 6);
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut valid_frame_mask = vec![0.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g20 = vec![0.0f32; bt * 20];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];

    let mut aux_wait_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut aux_own_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut aux_danger_targets = if include_aux {
        vec![0.0f32; bt * aux_stride]
    } else {
        Vec::new()
    };
    let mut ending_targets = if include_aux {
        Vec::with_capacity(b)
    } else {
        Vec::new()
    };

    for (bi, &(ky, tgt)) in items.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        if include_aux {
            ending_targets.push(ky.ending_class as i64);
        }
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
            valid_frame_mask[idx] = 1.0;
            if !fr.is_actor_inactive() {
                actor_active_mask[idx] = 1.0;
            }
            for ent in 0..V2_NUM_ENTITIES {
                let c_dst = &mut cells_i16[idx * cells_stride + ent * V2_MAX_SLOTS
                    ..idx * cells_stride + (ent + 1) * V2_MAX_SLOTS];
                c_dst.copy_from_slice(&fr.obs.cells[ent]);
                let f_dst = &mut cont_f32[idx * cont_stride + ent * V2_CONT_DIM
                    ..idx * cont_stride + (ent + 1) * V2_CONT_DIM];
                f_dst.copy_from_slice(&fr.obs.cont[ent]);
            }
            alphas_f32[idx] = fr.obs.alpha;
            legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&fr.legal_mask.0);
            executed_actions[idx] = fr.executed_action.0 as i64;
            if let Some(ref ora) = fr.ora_obs {
                ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                    .copy_from_slice(&ora.spatial);
                ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
                    .copy_from_slice(&ora.global);
            }
            let g20_src = &tgt.target_g20[ti];
            for rel in 0..4 {
                target_g20[idx * 20 + rel * 5..idx * 20 + (rel + 1) * 5]
                    .copy_from_slice(&g20_src[rel]);
            }
            if include_aux {
                for opp in 0..3 {
                    let dst_base = idx * aux_stride + opp * NUM_TILE_TOKENS;
                    aux_wait_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_wait[opp]);
                    aux_own_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_own[opp]);
                    aux_danger_targets[dst_base..dst_base + NUM_TILE_TOKENS]
                        .copy_from_slice(&fr.aux_danger[opp]);
                }
            }
        }
    }

    let b_tbl = table_samples.len();
    let mut table_obs_f32 = Vec::with_capacity(b_tbl * TABLE_OBS_DIM);
    let mut table_cond6_f32 = Vec::with_capacity(b_tbl * 6);
    let mut terminal_v5 = Vec::with_capacity(b_tbl * 5);
    for ts in table_samples {
        table_obs_f32.extend_from_slice(&ts.table_obs);
        table_cond6_f32.extend_from_slice(&ts.cond6);
        terminal_v5.extend_from_slice(&ts.terminal_v5);
    }

    V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20,
        ora_sp,
        ora_gl,
        aux_wait_targets,
        aux_own_targets,
        aux_danger_targets,
        ending_targets,
        old_probs: Vec::new(),
        old_log_probs: Vec::new(),
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        table_batch_size: b_tbl,
        table_obs_f32,
        table_cond6_f32,
        terminal_v5,
    }
}

#[inline]
fn effective_uncheckpointed_bt_cap(mode: V2TrainMode, max_uncheckpointed_bt: usize) -> usize {
    match mode {
        V2TrainMode::CriticWithPubAux | V2TrainMode::CriticOnlyNoAux => {
            max_uncheckpointed_bt.saturating_mul(2)
        }
        V2TrainMode::JointSl | V2TrainMode::ActorOnly => max_uncheckpointed_bt,
    }
}

/// Run one pre-packed macro-step (`Vec<V2SeqTrainMicroBatch>`) across `all_train_engines`,
/// dividing by the exact macro-step `V2GlobalDenoms` and executing one `v2_step_muon_adamw`.
fn execute_v2_macro_step(
    mbs: &[V2SeqTrainMicroBatch],
    mode: V2TrainMode,
    denoms: V2GlobalDenoms,
    reg_alpha_eff: f32,
    q_loss_coef: f32,
    aux_loss_coef: f32,
    opt_cfg: &V2MuonAdamwConfig,
    max_uncheckpointed_bt: usize,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
) -> V2TrainMetrics {
    if mbs.is_empty() {
        return V2TrainMetrics::default();
    }
    let num_gpus = all_train_engines.len().max(1);
    let use_multi_gpu = num_gpus > 1 && mbs.len() > 1;

    trainer.v2_zero_grad();
    if use_multi_gpu {
        for (r_idx, rep) in replicas.iter().enumerate() {
            if r_idx + 1 < mbs.len() {
                rep.v2_sync_weights_from(trainer);
                rep.v2_zero_grad();
            }
        }
    }

    let bt_cap = effective_uncheckpointed_bt_cap(mode, max_uncheckpointed_bt);
    let mb_metrics: Vec<V2TrainMetrics> = if !use_multi_gpu {
        mbs.iter()
            .map(|mb| {
                let use_ckpt = mb.batch_seqs.saturating_mul(mb.max_seq_len) > bt_cap;
                trainer.v2_accum_seq_microbatch_with_ckpt(
                    mb,
                    mode,
                    denoms,
                    reg_alpha_eff,
                    q_loss_coef,
                    aux_loss_coef,
                    use_ckpt,
                )
            })
            .collect()
    } else {
        let per_gpu: Vec<Vec<V2TrainMetrics>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_gpus);
            for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                handles.push(s.spawn(move || {
                    let mut local = Vec::new();
                    for (mb_i, mb) in mbs.iter().enumerate() {
                        let owner = if (mb_i / num_gpus).is_multiple_of(2) {
                            mb_i % num_gpus
                        } else {
                            num_gpus - 1 - (mb_i % num_gpus)
                        };
                        if owner == g_idx {
                            let use_ckpt = mb.batch_seqs.saturating_mul(mb.max_seq_len) > bt_cap;
                            local.push(eng.v2_accum_seq_microbatch_with_ckpt(
                                mb,
                                mode,
                                denoms,
                                reg_alpha_eff,
                                q_loss_coef,
                                aux_loss_coef,
                                use_ckpt,
                            ));
                        }
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        per_gpu.into_iter().flatten().collect()
    };

    if use_multi_gpu {
        for (r_idx, rep) in replicas.iter().enumerate() {
            if r_idx + 1 < mbs.len() {
                trainer.v2_add_grads_from(rep);
            }
        }
    }

    let gnorms = trainer.v2_step_muon_adamw(opt_cfg);

    let mut sum_m = V2TrainMetrics {
        grad_norm: gnorms.actor_grad_norm,
        critic_grad_norm: gnorms.critic_grad_norm,
        ..V2TrainMetrics::default()
    };
    for m in mb_metrics {
        sum_m.policy_loss += m.policy_loss;
        sum_m.q_oracle_loss += m.q_oracle_loss;
        sum_m.pub_value_loss += m.pub_value_loss;
        sum_m.table_value_loss += m.table_value_loss;
        sum_m.aux_loss += m.aux_loss;
        sum_m.policy_entropy += m.policy_entropy;
        sum_m.clip_fraction += m.clip_fraction;
        sum_m.top1_acc += m.top1_acc;
    }
    sum_m
}

/// Stream microbatches one-by-one from a bounded channel (`~27 MB` host peak) into a single GPU
/// trainer, dropping each packed microbatch immediately after gradient accumulation.
#[allow(clippy::too_many_arguments)]
fn execute_v2_macro_step_channel(
    rx: std::sync::mpsc::Receiver<V2SeqTrainMicroBatch>,
    mode: V2TrainMode,
    denoms: V2GlobalDenoms,
    reg_alpha_eff: f32,
    q_loss_coef: f32,
    aux_loss_coef: f32,
    opt_cfg: &V2MuonAdamwConfig,
    max_uncheckpointed_bt: usize,
    trainer: &TrainEngine,
) -> V2TrainMetrics {
    trainer.v2_zero_grad();
    let bt_cap = effective_uncheckpointed_bt_cap(mode, max_uncheckpointed_bt);
    let mut sum_m = V2TrainMetrics::default();
    let mut count = 0usize;
    for mb in rx {
        count += 1;
        let use_ckpt = mb.batch_seqs.saturating_mul(mb.max_seq_len) > bt_cap;
        let m = trainer.v2_accum_seq_microbatch_with_ckpt(
            &mb,
            mode,
            denoms,
            reg_alpha_eff,
            q_loss_coef,
            aux_loss_coef,
            use_ckpt,
        );
        sum_m.policy_loss += m.policy_loss;
        sum_m.q_oracle_loss += m.q_oracle_loss;
        sum_m.pub_value_loss += m.pub_value_loss;
        sum_m.table_value_loss += m.table_value_loss;
        sum_m.aux_loss += m.aux_loss;
        sum_m.policy_entropy += m.policy_entropy;
        sum_m.clip_fraction += m.clip_fraction;
        sum_m.top1_acc += m.top1_acc;
    }
    if count == 0 {
        return V2TrainMetrics::default();
    }
    let gnorms = trainer.v2_step_muon_adamw(opt_cfg);
    sum_m.grad_norm = gnorms.actor_grad_norm;
    sum_m.critic_grad_norm = gnorms.critic_grad_norm;
    sum_m
}

/// Partition `n` items evenly into `m` non-empty macro-step ranges `(start, end)`.
fn even_macro_step_ranges(n: usize, requested_m: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let m = requested_m.max(1).min(n);
    let base = n / m;
    let rem = n % m;
    let mut out = Vec::with_capacity(m);
    let mut cur = 0usize;
    for k in 0..m {
        let len = base + usize::from(k < rem);
        out.push((cur, cur + len));
        cur += len;
    }
    out
}

/// Run Step 1 (`ActorOnly`, globally shuffled across all Hanchans into `cfg.actor_macro_steps` macro-steps).
/// Shuffles all passes on the main thread before spawning CPU/GPU double-buffered packing threads.
/// Returns `(mean_actor_metrics, steps_run, step1_clip_frac, steps_2_to_m_clip_frac)`.
pub(super) fn run_step1_actor_macro_steps(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    opt_cache: Option<&MaterializedHanchanCache>,
    actor_targets: &[Vec<[Option<FlatActorSeatTargets>; 4]>],
    reg_alpha_eff: f32,
    actor_opt_cfg: &V2MuonAdamwConfig,
    stage_c_actor_steps_done: &mut usize,
    cfg: &V2VrpoConfig,
    num_players: u8,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    rng: &mut ChaCha8Rng,
) -> (V2TrainMetrics, usize, f32, f32) {
    let mut seq_refs: Vec<SeatKyokuRef> = Vec::with_capacity(hanchans.len() * 40);
    for (h_idx, hc) in hanchans.iter().enumerate() {
        let p_cnt = hc.rules.active_players();
        for (k_idx, tk) in hc.kyokus.iter().enumerate() {
            for s in 0..p_cnt {
                if tk.seat_frame_counts[s] > 0 && actor_targets[h_idx][k_idx][s].is_some() {
                    seq_refs.push(SeatKyokuRef {
                        h_idx,
                        k_idx,
                        seat: s as u8,
                        frame_count: tk.seat_frame_counts[s],
                    });
                }
            }
        }
    }
    if seq_refs.is_empty() {
        return (V2TrainMetrics::default(), 0, 0.0, 0.0);
    }

    let mb_size = cfg.microbatch_kyokus.max(1);
    let passes = cfg.ppo_epochs_per_rollout.max(1);
    let actor_m_steps = cfg.actor_macro_steps.max(1);
    let soft_start_total = 12usize.saturating_mul(actor_m_steps);
    let soft_start_denom = soft_start_total.saturating_sub(1).max(1) as f32;
    let mut agg = V2TrainMetrics::default();
    let mut steps_executed = 0usize;
    let mut first_step_clip = 0.0f32;
    let mut later_clip_sum = 0.0f64;
    let mut later_clip_cnt = 0usize;

    let use_single_gpu_stream = all_train_engines.len() <= 1;

    for pass_i in 0..passes {
        seq_refs.shuffle(rng);
        let ranges = even_macro_step_ranges(seq_refs.len(), actor_m_steps);

        for (ms_idx, (st, en)) in ranges.into_iter().enumerate() {
            let mut ms_seqs = seq_refs[st..en].to_vec();
            ms_seqs.sort_by_key(|r| r.frame_count);

            let mut w_act_sum = 0.0f64;
            let mut n_val_sum = 0.0f64;
            for sr in &ms_seqs {
                let tgt = actor_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                    .as_ref()
                    .unwrap();
                n_val_sum += tgt.is_forced.len() as f64;
                w_act_sum += tgt.is_forced.iter().filter(|&&f| !f).count() as f64;
            }
            let denoms = V2GlobalDenoms {
                w_active: (w_act_sum as f32).max(1e-6),
                n_valid_critic: (n_val_sum as f32).max(1.0),
                n_valid_pub_aux: (n_val_sum as f32).max(1.0),
                b_table_samples: 1.0,
            };

            let owned_mats: Vec<V2KyokuRecord> = if opt_cache.is_none() {
                ms_seqs
                    .par_iter()
                    .map(|sr| {
                        hanchans[sr.h_idx]
                            .materialize_single_seat_kyoku(sr.k_idx, sr.seat, false, false)
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let paired: Vec<(&V2KyokuRecord, &FlatActorSeatTargets)> =
                if let Some(cache) = opt_cache {
                    ms_seqs
                        .iter()
                        .map(|sr| {
                            let rec = cache[sr.h_idx][sr.k_idx].1[sr.seat as usize]
                                .as_ref()
                                .unwrap();
                            let tgt = actor_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                                .as_ref()
                                .unwrap();
                            (rec, tgt)
                        })
                        .collect()
                } else {
                    owned_mats
                        .iter()
                        .zip(ms_seqs.iter())
                        .map(|(rec, sr)| {
                            let tgt = actor_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                                .as_ref()
                                .unwrap();
                            (rec, tgt)
                        })
                        .collect()
                };
            let mb_ranges =
                bounded_seq_microbatch_ranges(paired.len(), |i| paired[i].0.frames.len(), mb_size);

            // Stage C 12-epoch (48-macro-step) linear Actor LR soft-start: 0.1 -> 1.0
            let soft_mult = (0.1 + 0.9 * (*stage_c_actor_steps_done as f32 / soft_start_denom))
                .min(1.0);
            let mut step_opt_cfg = actor_opt_cfg.clone();
            step_opt_cfg.muon_lr *= soft_mult;
            step_opt_cfg.adamw_actor_lr *= soft_mult;

            let m = if use_single_gpu_stream {
                std::thread::scope(|sc| {
                    let (tx, rx) = std::sync::mpsc::sync_channel::<V2SeqTrainMicroBatch>(2);
                    let paired_ref = paired.as_slice();
                    let ranges_ref = mb_ranges.as_slice();
                    let prod = sc.spawn(move || {
                        for &(a, b) in ranges_ref {
                            if tx
                                .send(pack_v2_actor_only_microbatch(&paired_ref[a..b], num_players))
                                .is_err()
                            {
                                break;
                            }
                        }
                    });
                    let m = execute_v2_macro_step_channel(
                        rx,
                        V2TrainMode::ActorOnly,
                        denoms,
                        reg_alpha_eff,
                        cfg.q_loss_coef,
                        cfg.aux_loss_coef,
                        &step_opt_cfg,
                        cfg.max_uncheckpointed_bt,
                        trainer,
                    );
                    prod.join().unwrap();
                    m
                })
            } else {
                let mb_slices: Vec<&[(&V2KyokuRecord, &FlatActorSeatTargets)]> =
                    mb_ranges.into_iter().map(|(a, b)| &paired[a..b]).collect();
                let packed_mbs: Vec<V2SeqTrainMicroBatch> = mb_slices
                    .par_iter()
                    .map(|c| pack_v2_actor_only_microbatch(c, num_players))
                    .collect();
                execute_v2_macro_step(
                    &packed_mbs,
                    V2TrainMode::ActorOnly,
                    denoms,
                    reg_alpha_eff,
                    cfg.q_loss_coef,
                    cfg.aux_loss_coef,
                    &step_opt_cfg,
                    cfg.max_uncheckpointed_bt,
                    trainer,
                    replicas,
                    all_train_engines,
                )
            };
            *stage_c_actor_steps_done = stage_c_actor_steps_done.saturating_add(1);
            if pass_i == 0 && ms_idx == 0 {
                first_step_clip = m.clip_fraction;
            } else {
                later_clip_sum += m.clip_fraction as f64;
                later_clip_cnt += 1;
            }

            agg.policy_loss += m.policy_loss;
            agg.policy_entropy += m.policy_entropy;
            agg.clip_fraction += m.clip_fraction;
            agg.top1_acc += m.top1_acc;
            agg.grad_norm += m.grad_norm;
            steps_executed += 1;
        }
    }

    let inv = 1.0f32 / (steps_executed.max(1) as f32);
    agg.policy_loss *= inv;
    agg.policy_entropy *= inv;
    agg.clip_fraction *= inv;
    agg.top1_acc *= inv;
    agg.grad_norm *= inv;
    let later_clip = if later_clip_cnt > 0 {
        (later_clip_sum / (later_clip_cnt as f64)) as f32
    } else {
        first_step_clip
    };

    (agg, steps_executed, first_step_clip, later_clip)
}

/// Run one Step 2 Critic pass (`CriticWithPubAux` on Pass 0, `CriticOnlyNoAux` on Pass 1),
/// globally shuffling sequences AND $P$-seat scoreboard samples upfront on the main thread
/// before double-buffered CPU packing / GPU backward overlap!
pub(super) fn run_step2_critic_macro_steps(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    opt_cache: Option<&MaterializedHanchanCache>,
    critic_targets: &[Vec<[Option<FlatCriticSeatTargets>; 4]>],
    mode: V2TrainMode,
    critic_opt_cfg: &V2MuonAdamwConfig,
    cfg: &V2VrpoConfig,
    num_players: u8,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    rng: &mut ChaCha8Rng,
) -> (V2TrainMetrics, usize) {
    let include_aux = mode == V2TrainMode::CriticWithPubAux;
    let mut seq_refs: Vec<SeatKyokuRef> = Vec::with_capacity(hanchans.len() * 40);
    let mut tbl_samples: Vec<TableScoreboardSample> = Vec::with_capacity(hanchans.len() * 44);

    for (h_idx, hc) in hanchans.iter().enumerate() {
        let p_cnt = hc.rules.active_players();
        let cond6 = V2RewardCond::from_rules(&hc.rules).cond_in6(hc.rules.num_players);
        for (k_idx, tk) in hc.kyokus.iter().enumerate() {
            for s in 0..p_cnt {
                if !hc.is_learner[s] || !hc.is_v2_seat[s] {
                    continue;
                }
                tbl_samples.push(TableScoreboardSample {
                    table_obs: tk.start_table_obs_4seat[s],
                    cond6,
                    terminal_v5: hc.terminal_v5_all[s],
                });
                if tk.seat_frame_counts[s] > 0 && critic_targets[h_idx][k_idx][s].is_some() {
                    seq_refs.push(SeatKyokuRef {
                        h_idx,
                        k_idx,
                        seat: s as u8,
                        frame_count: tk.seat_frame_counts[s],
                    });
                }
            }
        }
    }

    if seq_refs.is_empty() {
        return (V2TrainMetrics::default(), 0);
    }

    seq_refs.shuffle(rng);
    tbl_samples.shuffle(rng);

    let steps_per_pass = if cfg.critic_passes > 1 {
        cfg.critic_macro_steps.div_ceil(cfg.critic_passes).max(1)
    } else {
        cfg.critic_macro_steps.max(1)
    };
    let seq_ranges = even_macro_step_ranges(seq_refs.len(), steps_per_pass);
    let tbl_ranges = even_macro_step_ranges(tbl_samples.len(), seq_ranges.len());
    let mb_size = cfg.microbatch_kyokus.max(1);
    let use_single_gpu_stream = all_train_engines.len() <= 1;

    let mut agg = V2TrainMetrics::default();
    let mut steps_executed = 0usize;

    for (ms_i, (s_st, s_en)) in seq_ranges.into_iter().enumerate() {
        let mut ms_seqs = seq_refs[s_st..s_en].to_vec();
        ms_seqs.sort_by_key(|r| r.frame_count);
        let ms_tbl: &[TableScoreboardSample] = tbl_ranges
            .get(ms_i)
            .map(|&(t_st, t_en)| &tbl_samples[t_st..t_en])
            .unwrap_or(&[]);

        let owned_mats: Vec<V2KyokuRecord> = if opt_cache.is_none() {
            ms_seqs
                .par_iter()
                .map(|sr| {
                    hanchans[sr.h_idx].materialize_single_seat_kyoku(
                        sr.k_idx,
                        sr.seat,
                        true,
                        include_aux,
                    )
                })
                .collect()
        } else {
            Vec::new()
        };

        let paired: Vec<(&V2KyokuRecord, &FlatCriticSeatTargets)> = if let Some(cache) = opt_cache {
            ms_seqs
                .iter()
                .map(|sr| {
                    let rec = cache[sr.h_idx][sr.k_idx].1[sr.seat as usize]
                        .as_ref()
                        .unwrap();
                    let tgt = critic_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                        .as_ref()
                        .unwrap();
                    (rec, tgt)
                })
                .collect()
        } else {
            owned_mats
                .iter()
                .zip(ms_seqs.iter())
                .map(|(rec, sr)| {
                    let tgt = critic_targets[sr.h_idx][sr.k_idx][sr.seat as usize]
                        .as_ref()
                        .unwrap();
                    (rec, tgt)
                })
                .collect()
        };
        let mb_ranges =
            bounded_seq_microbatch_ranges(paired.len(), |i| paired[i].0.frames.len(), mb_size);
        let n_mbs = mb_ranges.len().max(1);
        let tbl_sub_ranges = even_macro_step_ranges(ms_tbl.len(), n_mbs);

        let mut w_act_sum = 0.0f64;
        let mut n_val_sum = 0.0f64;
        for &(ky, _) in &paired {
            n_val_sum += ky.frames.len() as f64;
            w_act_sum += ky.frames.iter().filter(|fr| !fr.is_actor_inactive()).count() as f64;
        }
        let denoms = V2GlobalDenoms {
            w_active: (w_act_sum as f32).max(1e-6),
            n_valid_critic: (n_val_sum as f32).max(1.0),
            n_valid_pub_aux: if include_aux {
                (n_val_sum as f32).max(1.0)
            } else {
                0.0
            },
            b_table_samples: (ms_tbl.len().max(1)) as f32,
        };

        let m = if use_single_gpu_stream {
            std::thread::scope(|sc| {
                let (tx, rx) = std::sync::mpsc::sync_channel::<V2SeqTrainMicroBatch>(2);
                let paired_ref = paired.as_slice();
                let ranges_ref = mb_ranges.as_slice();
                let tbl_sub_ref = tbl_sub_ranges.as_slice();
                let prod = sc.spawn(move || {
                    for (mb_i, &(a, b)) in ranges_ref.iter().enumerate() {
                        let t_sub = tbl_sub_ref
                            .get(mb_i)
                            .map(|&(ta, tb)| &ms_tbl[ta..tb])
                            .unwrap_or(&[]);
                        if tx
                            .send(pack_v2_critic_microbatch(
                                &paired_ref[a..b],
                                t_sub,
                                include_aux,
                                num_players,
                            ))
                            .is_err()
                        {
                            break;
                        }
                    }
                });
                let m = execute_v2_macro_step_channel(
                    rx,
                    mode,
                    denoms,
                    0.003,
                    cfg.q_loss_coef,
                    cfg.aux_loss_coef,
                    critic_opt_cfg,
                    cfg.max_uncheckpointed_bt,
                    trainer,
                );
                prod.join().unwrap();
                m
            })
        } else {
            let mb_slices: Vec<&[(&V2KyokuRecord, &FlatCriticSeatTargets)]> =
                mb_ranges.into_iter().map(|(a, b)| &paired[a..b]).collect();
            let packed_mbs: Vec<V2SeqTrainMicroBatch> = mb_slices
                .par_iter()
                .enumerate()
                .map(|(mb_i, c)| {
                    let t_sub = tbl_sub_ranges
                        .get(mb_i)
                        .map(|&(a, b)| &ms_tbl[a..b])
                        .unwrap_or(&[]);
                    pack_v2_critic_microbatch(c, t_sub, include_aux, num_players)
                })
                .collect();
            execute_v2_macro_step(
                &packed_mbs,
                mode,
                denoms,
                0.003,
                cfg.q_loss_coef,
                cfg.aux_loss_coef,
                critic_opt_cfg,
                cfg.max_uncheckpointed_bt,
                trainer,
                replicas,
                all_train_engines,
            )
        };

        agg.q_oracle_loss += m.q_oracle_loss;
        agg.pub_value_loss += m.pub_value_loss;
        agg.table_value_loss += m.table_value_loss;
        agg.aux_loss += m.aux_loss;
        agg.critic_grad_norm += m.critic_grad_norm;
        steps_executed += 1;
    }

    let inv = 1.0f32 / (steps_executed.max(1) as f32);
    agg.q_oracle_loss *= inv;
    agg.pub_value_loss *= inv;
    agg.table_value_loss *= inv;
    agg.aux_loss *= inv;
    agg.critic_grad_norm *= inv;
    (agg, steps_executed)
}
