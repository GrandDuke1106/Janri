use super::steps::bounded_seq_microbatch_ranges;
use super::targets::{
    V2SeatKyokuEval, V2TableKyokuEval, compute_unbiased_epoch_mean_std,
    compute_whole_table_vrpo_hanchan_targets, mikiri_reward_scale, project_mikiri_scalar_advantage,
};
use janri_arena::{V2CompactHanchanReplay, V2KyokuRecord, V2TableTickRecord};
use janri_core::{NUM_V2_ACTIONS, V2Action, V2RewardCond};
use janri_nn::{InferenceEngine, TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2SeqEvalMicroBatch};
use janri_obs::{
    TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS,
};
use rayon::prelude::*;
use std::sync::Arc;

/// Evaluate `P`-seat (`4`-seat × `5` in 4P; `3`-seat × `5` with `abs=3` & `col=3` locked `0.0` in 3P Sanma)
/// centered `TableValueHead` predictions across inter-kyoku scoreboard boundaries:
/// cols `0..P` doubly zero-sum centered; col `4` (score delta) 1D seat-mean centered across `0..P`.
pub fn eval_centered_4seat_table_boundaries(
    engine: &InferenceEngine,
    quads: &[[[f32; TABLE_OBS_DIM]; 4]],
    conds: &[V2RewardCond],
    num_players: u8,
) -> Vec<[[f32; 5]; 4]> {
    if quads.is_empty() {
        return Vec::new();
    }
    if num_players == 3 {
        let mut flat_obs = Vec::with_capacity(quads.len() * 3);
        let mut flat_conds = Vec::with_capacity(quads.len() * 3);
        for (q, &c) in quads.iter().zip(conds.iter()) {
            flat_obs.extend_from_slice(&q[..3]);
            flat_conds.extend([c; 3]);
        }
        let raw = engine.forward_table_values(&flat_obs, &flat_conds);
        let mut out = Vec::with_capacity(quads.len());
        for chunk in raw.as_chunks::<3>().0 {
            let mut centered = [[0.0f32; 5]; 4];
            let inv3 = 1.0f32 / 3.0f32;
            for s in 0..3 {
                let row_mean = (chunk[s][0] + chunk[s][1] + chunk[s][2]) * inv3;
                centered[s][0] = chunk[s][0] - row_mean;
                centered[s][1] = chunk[s][1] - row_mean;
                centered[s][2] = chunk[s][2] - row_mean;
                centered[s][3] = 0.0;
            }
            for r in 0..3 {
                let col_mean = (centered[0][r] + centered[1][r] + centered[2][r]) * inv3;
                for row in &mut centered[..3] {
                    row[r] -= col_mean;
                }
            }
            let s_mean = (chunk[0][4] + chunk[1][4] + chunk[2][4]) * inv3;
            for s in 0..3 {
                centered[s][4] = chunk[s][4] - s_mean;
            }
            out.push(centered);
        }
        return out;
    }

    let mut flat_obs = Vec::with_capacity(quads.len() * 4);
    let mut flat_conds = Vec::with_capacity(quads.len() * 4);
    for (q, &c) in quads.iter().zip(conds.iter()) {
        flat_obs.extend_from_slice(q);
        flat_conds.extend([c; 4]);
    }
    let raw = engine.forward_table_values(&flat_obs, &flat_conds);
    let mut out = Vec::with_capacity(quads.len());
    for chunk in raw.as_chunks::<4>().0 {
        let mut centered = [[0.0f32; 5]; 4];
        for s in 0..4 {
            let row_mean = 0.25 * (chunk[s][0] + chunk[s][1] + chunk[s][2] + chunk[s][3]);
            for r in 0..4 {
                centered[s][r] = chunk[s][r] - row_mean;
            }
        }
        for r in 0..4 {
            let col_mean =
                0.25 * (centered[0][r] + centered[1][r] + centered[2][r] + centered[3][r]);
            for s in 0..4 {
                centered[s][r] -= col_mean;
            }
        }
        let s_mean = 0.25 * (chunk[0][4] + chunk[1][4] + chunk[2][4] + chunk[3][4]);
        for s in 0..4 {
            centered[s][4] = chunk[s][4] - s_mean;
        }
        out.push(centered);
    }
    out
}

/// Partition a length-sorted sequence slice (`0..total`) into `(start, end)` microbatch ranges
/// bounded by BOTH `max_seqs` (`mb_size`) AND `max_padded_frames` (`mb_size * 96`) so ultra-long
/// `140+`-frame multi-claim kyokus never blow up GPU VRAM while `V2GlobalDenoms` keeps gradients exact.
fn pack_v2_seq_eval_microbatch(
    kyokus: &[&V2KyokuRecord],
    include_reward_proj: bool,
    num_players: u8,
) -> V2SeqEvalMicroBatch {
    let b = kyokus.len();
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };
    let t_max = kyokus
        .iter()
        .map(|k| k.frames.len())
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
    let mut reward_proj5_f32 = if include_reward_proj {
        Vec::with_capacity(b * 5)
    } else {
        Vec::new()
    };
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    for i in 0..bt {
        legal_masks_u64[i * 11 + 10] = 1u64 << (683 - 640);
    }
    let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
    let mut ora_sp = vec![0.0f32; bt * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];

    for (bi, ky) in kyokus.iter().enumerate() {
        seq_lens.push(ky.frames.len() as i32);
        cond6_f32.extend_from_slice(&ky.cond.cond_in6(num_players));
        if include_reward_proj {
            let scale = mikiri_reward_scale(num_players) / ky.cond.rms_total(num_players).max(1e-6);
            let mut p5 = [0.0f32; 5];
            for r in 0..p_cnt {
                p5[r] = scale * ky.cond.rank_weights.0[r];
            }
            p5[4] = scale * ky.cond.point_bonus_per_10k.max(0.0);
            reward_proj5_f32.extend_from_slice(&p5);
        }
        for (ti, fr) in ky.frames.iter().enumerate() {
            let idx = bi * t_max + ti;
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
        }
    }

    V2SeqEvalMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens,
        cells_i16,
        cont_f32,
        alphas_f32,
        cond6_f32,
        reward_proj5_f32,
        legal_masks_u64,
        executed_actions,
        ora_sp,
        ora_gl,
    }
}

/// Flat sparse targets for Step 1 (`ActorOnly` Pearson `χ²` DR-VRPO): stores legal-only
/// `old_probs` and `q_adv` (compact in Host RAM, scattered into `[BT, 684]` per micro-batch).
pub(super) struct FlatActorSeatTargets {
    pub(super) is_forced: Box<[bool]>,
    pub(super) legal_old_probs: Box<[f32]>,
    pub(super) legal_q_adv: Box<[f32]>,
    pub(super) old_log_probs: Box<[f32]>,
    pub(super) tilde_residuals: Box<[f32]>,
    pub(super) beh_corrs: Box<[f32]>,
    pub(super) frame_legal_offsets: Box<[u32]>,
}

/// Flat scalar targets for Step 2 (`CriticWithPubAux` / `CriticOnlyNoAux`): stores `target_g20`
/// (uniform-legal-mean Dueling needs no `old_probs` in Step 2).
pub(super) struct FlatCriticSeatTargets {
    pub(super) target_g20: Box<[[[f32; 5]; 4]]>,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SeatKyokuRef {
    pub(super) h_idx: usize,
    pub(super) k_idx: usize,
    pub(super) seat: u8,
    pub(super) frame_count: u16,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct TableScoreboardSample {
    pub(super) table_obs: [f32; TABLE_OBS_DIM],
    pub(super) cond6: [f32; 6],
    pub(super) terminal_v5: [f32; 5],
}

pub(super) enum EvaluatedPassTargets {
    Actor {
        per_hanchan: Vec<Vec<[Option<FlatActorSeatTargets>; 4]>>,
        sigma_epoch: f32,
        raw_adv_std: f32,
        norm_adv_std: f32,
        low_alpha_ent: Option<f32>,
        high_alpha_ent: Option<f32>,
    },
    Critic {
        per_hanchan: Vec<Vec<[Option<FlatCriticSeatTargets>; 4]>>,
    },
}

pub(super) type MaterializedKyokuSlot = (Vec<V2TableTickRecord>, [Option<V2KyokuRecord>; 4]);
pub(super) type MaterializedHanchanCache = Vec<Vec<MaterializedKyokuSlot>>;

/// Materialize all learner V2 seats across `hanchans` in a single Rayon pass so Step 1 / Step 2
/// eval and backward share the exact same observations, oracle views, and table ticks.
pub(super) fn materialize_hanchans_for_learner_seats(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    include_oracle: bool,
    include_aux: bool,
) -> MaterializedHanchanCache {
    let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(hanchans.len() * 12);
    for (h_idx, hc) in hanchans.iter().enumerate() {
        for m in 0..hc.kyokus.len() {
            jobs.push((h_idx, m));
        }
    }
    let flat: Vec<(usize, usize, MaterializedKyokuSlot)> = jobs
        .into_par_iter()
        .map(|(h_idx, m)| {
            let hc = &hanchans[h_idx];
            let p_h = hc.rules.active_players();
            let mut learner_mask = 0u8;
            for s in 0..p_h {
                if hc.is_learner[s] && hc.is_v2_seat[s] {
                    learner_mask |= 1u8 << s;
                }
            }
            let (ticks_opt, seat_kyokus) = hc.materialize_selected_seats_kyoku(
                m,
                learner_mask,
                true,
                include_oracle,
                include_aux,
            );
            (h_idx, m, (ticks_opt.unwrap_or_default(), seat_kyokus))
        })
        .collect();

    let mut tmp: Vec<Vec<Option<MaterializedKyokuSlot>>> = hanchans
        .iter()
        .map(|hc| (0..hc.kyokus.len()).map(|_| None).collect())
        .collect();
    for (h_idx, m, slot) in flat {
        tmp[h_idx][m] = Some(slot);
    }
    tmp.into_iter()
        .map(|v| {
            v.into_iter()
                .map(|s| s.expect("materialized kyoku"))
                .collect()
        })
        .collect()
}

/// Stream-evaluate `hanchans` in bounded `16`-Hanchan chunks using `materialize_selected_seats_kyoku`
/// on `learner_mask` (or borrowing `opt_cache` inside the exact same 16-game chunk order for `0.0` ULP invariance).
pub(super) fn evaluate_hanchans_vrpo_streaming(
    hanchans: &[Arc<V2CompactHanchanReplay>],
    opt_cache: Option<&MaterializedHanchanCache>,
    table_value_eng: &InferenceEngine,
    trainer: &TrainEngine,
    replicas: &[TrainEngine],
    all_train_engines: &[&TrainEngine],
    num_players: u8,
    mb_size: usize,
    lambda_kyoku: f32,
    gamma: f32,
    gae_lambda: f32,
    sim_claim_rho_max: f32,
    for_critic_pass: bool,
    force_off_policy: bool,
    alpha_split: f32,
) -> EvaluatedPassTargets {
    let n_games = hanchans.len();
    let p_cnt = if num_players == 3 { 3usize } else { 4usize };

    // 1. Batch-evaluate all inter-kyoku scoreboard boundaries `S_{m+1}` (`m + 1 in 1..M`) in one fast call
    let mut boundary_quads: Vec<[[f32; TABLE_OBS_DIM]; 4]> = Vec::with_capacity(n_games * 11);
    let mut boundary_conds: Vec<V2RewardCond> = Vec::with_capacity(n_games * 11);
    let mut game_boundary_offsets: Vec<usize> = Vec::with_capacity(n_games);

    for hc in hanchans {
        game_boundary_offsets.push(boundary_quads.len());
        let cond = V2RewardCond::from_rules(&hc.rules);
        for nk in hc.kyokus.iter().skip(1) {
            boundary_quads.push(nk.start_table_obs_4seat);
            boundary_conds.push(cond);
        }
    }
    let centered_boundaries = eval_centered_4seat_table_boundaries(
        table_value_eng,
        &boundary_quads,
        &boundary_conds,
        num_players,
    );

    for rep in replicas {
        rep.v2_sync_weights_from(trainer);
    }
    let num_gpus = all_train_engines.len().max(1);

    let mut actor_storage: Vec<Vec<[Option<FlatActorSeatTargets>; 4]>> = if !for_critic_pass {
        hanchans
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut critic_storage: Vec<Vec<[Option<FlatCriticSeatTargets>; 4]>> = if for_critic_pass {
        hanchans
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect()
    } else {
        Vec::new()
    };

    let mut all_active_raw_advs: Vec<f32> = Vec::new();
    let mut lo_ent_sum = 0.0f64;
    let mut lo_ent_cnt = 0usize;
    let mut hi_ent_sum = 0.0f64;
    let mut hi_ent_cnt = 0usize;

    // 2. Process Hanchans in bounded 16-game chunks so expanded materialized kyokus are freed immediately
    // When `opt_cache` is `Some`, keep the exact same 16-game chunking and length-sorting order for `0.0` ULP parity.
    const HANCHAN_EVAL_CHUNK: usize = 16;
    for chunk_start in (0..n_games).step_by(HANCHAN_EVAL_CHUNK) {
        let chunk_end = (chunk_start + HANCHAN_EVAL_CHUNK).min(n_games);
        let chunk_slice = &hanchans[chunk_start..chunk_end];

        let owned_chunk_mats: Vec<Vec<Option<MaterializedKyokuSlot>>> = if opt_cache.is_none() {
            let mut jobs: Vec<(usize, usize)> = Vec::with_capacity(chunk_slice.len() * 12);
            for (local_h, hc) in chunk_slice.iter().enumerate() {
                for m in 0..hc.kyokus.len() {
                    jobs.push((local_h, m));
                }
            }
            let materialized_flat: Vec<(usize, usize, MaterializedKyokuSlot)> = jobs
                .into_par_iter()
                .map(|(lh, m)| {
                    let hc = &chunk_slice[lh];
                    let p_h = hc.rules.active_players();
                    let mut learner_mask = 0u8;
                    for s in 0..p_h {
                        if hc.is_learner[s] && hc.is_v2_seat[s] {
                            learner_mask |= 1u8 << s;
                        }
                    }
                    let (ticks_opt, seat_kyokus) =
                        hc.materialize_selected_seats_kyoku(m, learner_mask, true, true, false);
                    (lh, m, (ticks_opt.unwrap_or_default(), seat_kyokus))
                })
                .collect();

            let mut mats: Vec<Vec<Option<MaterializedKyokuSlot>>> = chunk_slice
                .iter()
                .map(|hc| (0..hc.kyokus.len()).map(|_| None).collect())
                .collect();
            for (lh, m, slot) in materialized_flat {
                mats[lh][m] = Some(slot);
            }
            mats
        } else {
            Vec::new()
        };

        let get_slot = |lh: usize, m: usize| -> &MaterializedKyokuSlot {
            if let Some(cache) = opt_cache {
                &cache[chunk_start + lh][m]
            } else {
                owned_chunk_mats[lh][m].as_ref().unwrap()
            }
        };

        // Collect all non-empty learner V2 seat sequences `(lh, m, s)` sorted by frame length for tight GPU eval
        let mut seq_keys: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (lh, hc) in chunk_slice.iter().enumerate() {
            let p_h = hc.rules.active_players();
            for m in 0..hc.kyokus.len() {
                let (_, sk) = get_slot(lh, m);
                for s in 0..p_h {
                    if hc.is_learner[s]
                        && hc.is_v2_seat[s]
                        && let Some(ref rec) = sk[s]
                        && !rec.frames.is_empty()
                    {
                        seq_keys.push((lh, m, s, rec.frames.len()));
                    }
                }
            }
        }
        seq_keys.sort_by_key(|&(_, _, _, flen)| flen);

        let eval_mb_ranges =
            bounded_seq_microbatch_ranges(seq_keys.len(), |i| seq_keys[i].3, mb_size.max(1));
        let key_chunks: Vec<&[(usize, usize, usize, usize)]> = eval_mb_ranges
            .into_iter()
            .map(|(a, b)| &seq_keys[a..b])
            .collect();
        // Pack, evaluate, and unpack at most 8 eval microbatches at a time (`~80 MB` live peak),
        // keeping the exact same 16-game chunk order and length-sorting for `0.0` ULP parity.
        struct UnpackedSeatEval {
            v_base_rel: Vec<[[f32; 5]; 4]>,
            q_exec_rel: Vec<[[f32; 5]; 4]>,
            eval_log_probs: Vec<f32>,
            beh_log_probs: Vec<f32>,
            pub(super) legal_old_probs: Vec<f32>,
            pub(super) legal_q_adv: Vec<f32>,
            exec_q_adv: Vec<f32>,
            pub(super) frame_legal_offsets: Vec<u32>,
        }
        let mut unpacked: Vec<Vec<[Option<UnpackedSeatEval>; 4]>> = chunk_slice
            .iter()
            .map(|hc| {
                (0..hc.kyokus.len())
                    .map(|_| [None, None, None, None])
                    .collect()
            })
            .collect();

        for kc_sub in key_chunks.chunks(8) {
            let eval_mbs: Vec<V2SeqEvalMicroBatch> = kc_sub
                .par_iter()
                .map(|kc| {
                    let refs: Vec<&V2KyokuRecord> = kc
                        .iter()
                        .map(|&(lh, m, s, _)| get_slot(lh, m).1[s].as_ref().unwrap())
                        .collect();
                    pack_v2_seq_eval_microbatch(&refs, !for_critic_pass, num_players)
                })
                .collect();

            let eval_outs: Vec<_> = if num_gpus == 1 || eval_mbs.len() <= 1 {
                eval_mbs
                    .iter()
                    .map(|mb| trainer.v2_eval_sequences_no_grad(mb))
                    .collect()
            } else {
                let per_gpu: Vec<Vec<(usize, _)>> = std::thread::scope(|sc| {
                    let mut handles = Vec::with_capacity(num_gpus);
                    for (g_idx, &eng) in all_train_engines.iter().enumerate() {
                        let mbs_ref = &eval_mbs;
                        handles.push(sc.spawn(move || {
                            let mut local = Vec::new();
                            for (mb_i, mb) in mbs_ref.iter().enumerate() {
                                if mb_i % num_gpus == g_idx {
                                    local.push((mb_i, eng.v2_eval_sequences_no_grad(mb)));
                                }
                            }
                            local
                        }));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let mut ordered: Vec<Option<_>> = (0..eval_mbs.len()).map(|_| None).collect();
                for glist in per_gpu {
                    for (mb_i, out) in glist {
                        ordered[mb_i] = Some(out);
                    }
                }
                ordered.into_iter().map(|x| x.unwrap()).collect()
            };

            for ((kc, mb), out) in kc_sub.iter().zip(eval_mbs.iter()).zip(eval_outs.iter()) {
                let t_max = mb.max_seq_len;
                for (bi, &(lh, m, s, flen)) in kc.iter().enumerate() {
                    let ky_rec = get_slot(lh, m).1[s].as_ref().unwrap();
                    let mut v_base_rel = Vec::with_capacity(flen);
                    let mut q_exec_rel = Vec::with_capacity(flen);
                    let mut eval_log_probs = Vec::with_capacity(flen);
                    let mut beh_log_probs = Vec::with_capacity(flen);
                    let mut legal_old_probs = if !for_critic_pass {
                        Vec::with_capacity(flen * 12)
                    } else {
                        Vec::new()
                    };
                    let mut legal_q_adv = if !for_critic_pass {
                        Vec::with_capacity(flen * 12)
                    } else {
                        Vec::new()
                    };
                    let mut exec_q_adv = if !for_critic_pass {
                        Vec::with_capacity(flen)
                    } else {
                        Vec::new()
                    };
                    let mut frame_legal_offsets = if !for_critic_pass {
                        Vec::with_capacity(flen + 1)
                    } else {
                        Vec::new()
                    };
                    if !for_critic_pass {
                        frame_legal_offsets.push(0);
                    }

                    for (ti, fr) in ky_rec.frames.iter().enumerate() {
                        let flat_i = bi * t_max + ti;
                        let mut vb = [[0.0f32; 5]; 4];
                        let mut qe = [[0.0f32; 5]; 4];
                        let vb_src = &out.v_base[flat_i * 20..(flat_i + 1) * 20];
                        let qe_src = &out.q_exec[flat_i * 20..(flat_i + 1) * 20];
                        for rel in 0..4 {
                            vb[rel].copy_from_slice(&vb_src[rel * 5..(rel + 1) * 5]);
                            qe[rel].copy_from_slice(&qe_src[rel * 5..(rel + 1) * 5]);
                        }
                        v_base_rel.push(vb);
                        q_exec_rel.push(qe);
                        eval_log_probs.push(out.exec_log_probs[flat_i]);
                        beh_log_probs.push(fr.worker_old_log_prob);

                        if !for_critic_pass {
                            let pi_slice = &out.old_probs
                                [flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS];
                            let qa_slice = &out.hero_q_adv684
                                [flat_i * NUM_V2_ACTIONS..(flat_i + 1) * NUM_V2_ACTIONS];
                            for a in fr.legal_mask.iter() {
                                legal_old_probs.push(pi_slice[a.index()]);
                                legal_q_adv.push(qa_slice[a.index()]);
                            }
                            frame_legal_offsets.push(legal_old_probs.len() as u32);
                            exec_q_adv.push(qa_slice[fr.executed_action.index()]);
                            if !fr.is_actor_inactive() {
                                let ent = out.entropies[flat_i];
                                if ky_rec.alpha < alpha_split {
                                    lo_ent_sum += ent as f64;
                                    lo_ent_cnt += 1;
                                } else {
                                    hi_ent_sum += ent as f64;
                                    hi_ent_cnt += 1;
                                }
                            }
                        }
                    }

                    unpacked[lh][m][s] = Some(UnpackedSeatEval {
                        v_base_rel,
                        q_exec_rel,
                        eval_log_probs,
                        beh_log_probs,
                        legal_old_probs,
                        legal_q_adv,
                        exec_q_adv,
                        frame_legal_offsets,
                    });
                }
            }
        }

        // Run synchronous whole-table backward trace per Hanchan in this chunk.
        let empty_g20: &[[[f32; 5]; 4]] = &[];
        let empty_f32: &[f32] = &[];
        for (lh, hc) in chunk_slice.iter().enumerate() {
            let global_h = chunk_start + lh;
            let b_off = game_boundary_offsets[global_h];
            let m_len = hc.kyokus.len();
            let cond = V2RewardCond::from_rules(&hc.rules);
            let learner_arr: [bool; 4] =
                std::array::from_fn(|s| s < p_cnt && hc.is_learner[s] && hc.is_v2_seat[s]);

            let mut ky_evals: Vec<V2TableKyokuEval<'_>> = Vec::with_capacity(m_len);
            for m in 0..m_len {
                let next_v = if m + 1 < m_len {
                    Some(centered_boundaries[b_off + m])
                } else {
                    None
                };
                let ticks = get_slot(lh, m).0.as_slice();
                let seat_evals: [V2SeatKyokuEval<'_>; 4] = std::array::from_fn(|s| {
                    if let Some(ref u) = unpacked[lh][m][s] {
                        V2SeatKyokuEval {
                            v_base_rel: u.v_base_rel.as_slice(),
                            q_exec_rel: u.q_exec_rel.as_slice(),
                            eval_log_probs: u.eval_log_probs.as_slice(),
                            beh_log_probs: u.beh_log_probs.as_slice(),
                        }
                    } else {
                        V2SeatKyokuEval {
                            v_base_rel: empty_g20,
                            q_exec_rel: empty_g20,
                            eval_log_probs: empty_f32,
                            beh_log_probs: empty_f32,
                        }
                    }
                });
                ky_evals.push(V2TableKyokuEval {
                    next_kyoku_table_v_all: next_v,
                    ticks,
                    seat_evals,
                });
            }

            let is_off_policy = for_critic_pass || force_off_policy;
            let ky_targets = compute_whole_table_vrpo_hanchan_targets(
                hc.rules.num_players,
                cond,
                hc.terminal_v5_all,
                learner_arr,
                &ky_evals,
                lambda_kyoku,
                gamma,
                gae_lambda,
                sim_claim_rho_max,
                is_off_policy,
            );

            for (m, kt) in ky_targets.into_iter().enumerate() {
                let (_, sk) = get_slot(lh, m);
                let mut tg_arr = kt.seat_target_g20;
                if for_critic_pass {
                    for s in 0..p_cnt {
                        if !learner_arr[s] {
                            continue;
                        }
                        if unpacked[lh][m][s].take().is_some() {
                            critic_storage[global_h][m][s] = Some(FlatCriticSeatTargets {
                                target_g20: std::mem::take(&mut tg_arr[s]).into_boxed_slice(),
                            });
                        }
                    }
                } else {
                    for s in 0..p_cnt {
                        if !learner_arr[s] {
                            continue;
                        }
                        if let Some(u) = unpacked[lh][m][s].take() {
                            let ky_rec = sk[s].as_ref().unwrap();
                            let flen = ky_rec.frames.len();
                            let is_forced: Vec<bool> = ky_rec
                                .frames
                                .iter()
                                .map(|f| f.is_actor_inactive())
                                .collect();
                            let y_seat = &tg_arr[s];
                            let mut raw_residuals = Vec::with_capacity(flen);
                            let mut beh_corrs = Vec::with_capacity(flen);
                            for ti in 0..flen {
                                if is_forced[ti] {
                                    raw_residuals.push(0.0);
                                    beh_corrs.push(1.0);
                                } else {
                                    let mut diff5 = [0.0f32; 5];
                                    for c in 0..5 {
                                        if p_cnt == 3 && c == 3 {
                                            continue;
                                        }
                                        diff5[c] = y_seat[ti][0][c] - u.q_exec_rel[ti][0][c];
                                    }
                                    let r_t =
                                        project_mikiri_scalar_advantage(cond, num_players, &diff5);
                                    let a_total = u.exec_q_adv[ti] + r_t;
                                    all_active_raw_advs.push(a_total);
                                    raw_residuals.push(r_t);
                                    let bc = if force_off_policy {
                                        (u.eval_log_probs[ti] - u.beh_log_probs[ti])
                                            .clamp(-2.0, 2.0)
                                            .exp()
                                    } else {
                                        1.0
                                    };
                                    beh_corrs.push(bc);
                                }
                            }
                            // Store Step 1 `eval_log_probs` (same evaluation as `old_probs`!) to avoid BF16 Ring-vs-Seq mismatch.
                            actor_storage[global_h][m][s] = Some(FlatActorSeatTargets {
                                is_forced: is_forced.into_boxed_slice(),
                                legal_old_probs: u.legal_old_probs.into_boxed_slice(),
                                legal_q_adv: u.legal_q_adv.into_boxed_slice(),
                                old_log_probs: u.eval_log_probs.into_boxed_slice(),
                                tilde_residuals: raw_residuals.into_boxed_slice(),
                                beh_corrs: beh_corrs.into_boxed_slice(),
                                frame_legal_offsets: u.frame_legal_offsets.into_boxed_slice(),
                            });
                        }
                    }
                }
            }
        }
    }

    if for_critic_pass {
        EvaluatedPassTargets::Critic {
            per_hanchan: critic_storage,
        }
    } else {
        // Scale by `sigma_epoch = max(Std(A_t^total), 1e-4)` without subtracting `mu_epoch`.
        let (_, _, raw_adv_std) = compute_unbiased_epoch_mean_std(&all_active_raw_advs);
        let sigma_epoch = raw_adv_std.max(1e-4);
        let inv_sigma = 1.0f32 / sigma_epoch;
        let norm_active_vals: Vec<f32> =
            all_active_raw_advs.iter().map(|&x| x * inv_sigma).collect();
        let (_, _, norm_adv_std) = compute_unbiased_epoch_mean_std(&norm_active_vals);

        for game_vec in &mut actor_storage {
            for ky_seats in game_vec {
                for slot in ky_seats.iter_mut().flatten() {
                    for ti in 0..slot.is_forced.len() {
                        let st = slot.frame_legal_offsets[ti] as usize;
                        let en = slot.frame_legal_offsets[ti + 1] as usize;
                        if slot.is_forced[ti] {
                            slot.tilde_residuals[ti] = 0.0;
                            for v in &mut slot.legal_q_adv[st..en] {
                                *v = 0.0;
                            }
                        } else {
                            slot.tilde_residuals[ti] *= inv_sigma;
                            for v in &mut slot.legal_q_adv[st..en] {
                                *v *= inv_sigma;
                            }
                        }
                    }
                }
            }
        }
        let low_alpha_ent = if lo_ent_cnt > 0 {
            Some((lo_ent_sum / (lo_ent_cnt as f64)) as f32)
        } else {
            None
        };
        let high_alpha_ent = if hi_ent_cnt > 0 {
            Some((hi_ent_sum / (hi_ent_cnt as f64)) as f32)
        } else {
            None
        };

        EvaluatedPassTargets::Actor {
            per_hanchan: actor_storage,
            sigma_epoch,
            raw_adv_std,
            norm_adv_std,
            low_alpha_ent,
            high_alpha_ent,
        }
    }
}
