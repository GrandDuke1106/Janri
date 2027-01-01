#[cfg(feature = "libtorch")]
use super::*;

#[cfg(feature = "libtorch")]
#[test]
fn test_v2_ring_pool_mixed_lengths_wraparound_and_non_commit_isolation() {
    let mut cfg = ModelConfig::v2_default();
    cfg.num_layers = 6;
    cfg.d_model = 192;
    cfg.num_heads = 6; // head_dim = 32
    cfg.ffn_dim = 384;
    cfg.ftt_temporal_heads = 6;
    cfg.ftt_temporal_kv_heads = 2; // GQA 3:1
    cfg.ftt_window = 128;
    cfg.has_oracle_critic = true;
    cfg.oracle_layers = 6;
    cfg.oracle_dim = 128;
    cfg.oracle_heads = 4; // ohd = 32
    cfg.oracle_temporal_heads = 4;
    cfg.oracle_temporal_kv_heads = 2; // GQA 2:1
    cfg.oracle_ffn_dim = 256;

    let mut weights = JanriWeights::init(cfg.clone(), 20261225);
    for wn in [
        "ftt.readout.tile.weight",
        "ftt.readout.global.weight",
        "ftt.pub_value.fc2.weight",
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_global.weight",
    ] {
        let t = weights.get_mut(wn).expect("v3 readout weight");
        for (i, v) in t.data.iter_mut().enumerate() {
            *v = 0.02 * ((i as f32) * 0.37).sin();
        }
    }

    let cond = V2RewardCond::TENHOU_ORIGIN;
    let total_lens: [usize; 5] = [1, 7, 47, 128, 135]; // prefixes: [0, 6, 46, 127, 134]

    struct FrameSample {
        obs: V2EntityObs,
        ora: V2OracleObs,
        mask: V2LegalMask,
    }

    let collect_frames = |seed: u64, count: usize| -> Vec<FrameSample> {
        let mut out = Vec::with_capacity(count);
        let mut cur_seed = seed;
        while out.len() < count {
            let mut gs = GameState::new(RulesetConfig::tenhou_hanchan(), cur_seed);
            cur_seed = cur_seed.wrapping_add(1_000_003);
            let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
            let mut guard = 0usize;
            while out.len() < count && guard < 2000 {
                guard += 1;
                let pending = stepper.pending_v2_frames_mask();
                if pending == 0 {
                    break;
                }
                let dmk = stepper.is_awaiting_daiminkan_noop();
                let mut acts = [None; 4];
                for s in 0..4u8 {
                    if (pending & (1u8 << s)) == 0 {
                        continue;
                    }
                    let mask = stepper.pending_v2_legal_mask(&gs.kyoku, s);
                    if s == 0 && out.len() < count {
                        let obs =
                            V2EntityObs::encode(&gs.kyoku, 0, cond, V2_DEFAULT_EVAL_ALPHA, dmk);
                        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
                        out.push(FrameSample { obs, ora, mask });
                    }
                    acts[s as usize] = Some(mask.first_action().expect("non-empty legal mask"));
                }
                let mut progressed = false;
                let meld_caller = match gs.kyoku.phase {
                    DecisionPhase::MeldDiscard { actor } => Some(actor),
                    _ => None,
                };
                for s in 0..4u8 {
                    if (dmk || (meld_caller.is_some() && meld_caller != Some(s)))
                        && let Some(a) = acts[s as usize].take()
                        && stepper.submit_v2_action(&mut gs.kyoku, s, a)
                    {
                        progressed = true;
                    }
                }
                for s in 0..4u8 {
                    if let Some(a) = acts[s as usize].take()
                        && stepper.submit_v2_action(&mut gs.kyoku, s, a)
                    {
                        progressed = true;
                    }
                }
                if !progressed || gs.kyoku.phase == DecisionPhase::Finished {
                    break;
                }
            }
        }
        out
    };

    let trajs: Vec<Vec<FrameSample>> = total_lens
        .iter()
        .enumerate()
        .map(|(idx, &len)| collect_frames(71_000 + (idx as u64) * 97, len))
        .collect();
    let probe_frames: Vec<FrameSample> = (0..5)
        .map(|idx| {
            collect_frames(93_000 + (idx as u64) * 131, 1)
                .pop()
                .unwrap()
        })
        .collect();

    let assert_ring_eq_exact = |label: &str, a: &V2RingHistory, b: &V2RingHistory| {
        assert_eq!(
            a.total_steps, b.total_steps,
            "{label}: total_steps mismatch"
        );
        assert_eq!(
            a.ora_total_steps, b.ora_total_steps,
            "{label}: ora_total_steps mismatch"
        );
        let max_slice = |xs: &[f32], ys: &[f32]| -> f32 {
            assert_eq!(xs.len(), ys.len());
            xs.iter()
                .zip(ys.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let dk = max_slice(&a.k_cache, &b.k_cache);
        let dv = max_slice(&a.v_cache, &b.v_cache);
        let dok = max_slice(&a.ora_k_cache, &b.ora_k_cache);
        let dov = max_slice(&a.ora_v_cache, &b.ora_v_cache);
        assert_eq!(
            dk.max(dv).max(dok).max(dov),
            0.0,
            "{label}: KV cache mismatch (k={dk}, v={dv}, ok={dok}, ov={dov})"
        );
    };

    let assert_out_eq_exact =
        |label: &str, a: &V2InferenceOutput, b: &V2InferenceOutput, mask: V2LegalMask| {
            let mut mx = 0.0f32;
            for i in 0..NUM_V2_ACTIONS {
                mx = mx.max((a.policy_logits[i] - b.policy_logits[i]).abs());
            }
            for act in mask.iter() {
                let ai = act.index();
                mx = mx.max((a.masked_log_probs[ai] - b.masked_log_probs[ai]).abs());
                mx = mx.max((a.probs[ai] - b.probs[ai]).abs());
            }
            for c in 0..5 {
                mx = mx.max((a.v_dp[c] - b.v_dp[c]).abs());
            }
            let qa = a.oracle_q.as_ref().expect("oracle_q a");
            let qb = b.oracle_q.as_ref().expect("oracle_q b");
            for rel in 0..4 {
                for c in 0..5 {
                    mx = mx.max((qa.v_base[rel][c] - qb.v_base[rel][c]).abs());
                }
                for act in mask.iter() {
                    let ai = act.index();
                    for c in 0..5 {
                        mx = mx.max((qa.q_actions[ai][rel][c] - qb.q_actions[ai][rel][c]).abs());
                    }
                }
            }
            assert_eq!(mx, 0.0, "{label}: output max_abs_diff={mx}");
        };

    let assert_policy_eq_exact =
        |label: &str, a: &V2InferenceOutput, b: &V2InferenceOutput, mask: V2LegalMask| {
            let mut mx = 0.0f32;
            for i in 0..NUM_V2_ACTIONS {
                mx = mx.max((a.policy_logits[i] - b.policy_logits[i]).abs());
            }
            for act in mask.iter() {
                let ai = act.index();
                mx = mx.max((a.masked_log_probs[ai] - b.masked_log_probs[ai]).abs());
                mx = mx.max((a.probs[ai] - b.probs[ai]).abs());
            }
            assert_eq!(mx, 0.0, "{label}: policy-only max_abs_diff={mx}");
        };

    let mut modes = vec![("cpu_fp32", false, false, 3e-6f32)];
    if TorchEngine::cuda_is_available() {
        modes.push(("cuda_fp32", true, false, 3e-6f32));
        modes.push(("cuda_bf16", true, true, 2.5e-3f32));
    }
    for (mode_name, use_cuda, use_bf16, tol) in modes {
        let eng = InferenceEngine::from_weights(weights.clone(), use_cuda, use_bf16).unwrap();
        let tr = TrainEngine::new_on_device(
            &weights,
            OptimGroupConfig::online_rl(),
            use_cuda,
            0,
            use_bf16,
            false,
        )
        .unwrap();
        eng.v2_pool_init(80);
        eng.v2_pool_reset_slots(&[0, 1, 2, 3, 4, 5, 6, 7]);

        let mut step_cursors = [0usize; 5];
        // Advance slots 0..5 up to [0, 6, 46, 46, 46] first to exercise `max_len = 47` directly.
        for t in 0..46 {
            let mut sids = Vec::new();
            let mut obs_b = Vec::new();
            let mut ora_b = Vec::new();
            let mut m_b = Vec::new();
            let mut c_b = Vec::new();
            for s in 0..5 {
                let target_prefix = total_lens[s] - 1;
                if t < target_prefix {
                    sids.push(s as u32);
                    obs_b.push(trajs[s][t].obs);
                    ora_b.push(trajs[s][t].ora.clone());
                    m_b.push(trajs[s][t].mask);
                    c_b.push(cond);
                    step_cursors[s] += 1;
                }
            }
            if !sids.is_empty() {
                let _ = eng.v2_pool_forward_batch(&sids, true, &obs_b, Some(&ora_b), &m_b, &c_b);
            }
        }
        assert_eq!(&step_cursors[..3], &[0, 6, 46]);

        // Test `max_len = 47` (non-multiple-of-8) mixed-length sub-batch `[0, 1, 2]`:
        // `policy_only` (`commit = false`) vs full `pool` (`commit = false`).
        {
            let f012: Vec<V2EntityObs> = (0..3).map(|s| trajs[s][step_cursors[s]].obs).collect();
            let o012: Vec<V2OracleObs> = (0..3)
                .map(|s| trajs[s][step_cursors[s]].ora.clone())
                .collect();
            let m012: Vec<V2LegalMask> = (0..3).map(|s| trajs[s][step_cursors[s]].mask).collect();
            let c012 = [cond; 3];
            let p_only_47 =
                eng.v2_pool_forward_policy_only_batch(&[0, 1, 2], false, &f012, &m012, &c012);
            let full_47 =
                eng.v2_pool_forward_batch(&[0, 1, 2], false, &f012, Some(&o012), &m012, &c012);
            for i in 0..3 {
                assert_policy_eq_exact(
                    &format!("{mode_name} max_len=47 slot {i}"),
                    &p_only_47[i],
                    &full_47[i],
                    m012[i],
                );
            }
        }

        // Finish advancing slots 3 & 4 to prefixes [127, 134].
        for t in 46..134 {
            let mut sids = Vec::new();
            let mut obs_b = Vec::new();
            let mut ora_b = Vec::new();
            let mut m_b = Vec::new();
            let mut c_b = Vec::new();
            for s in 3..5 {
                let target_prefix = total_lens[s] - 1;
                if t < target_prefix {
                    sids.push(s as u32);
                    obs_b.push(trajs[s][t].obs);
                    ora_b.push(trajs[s][t].ora.clone());
                    m_b.push(trajs[s][t].mask);
                    c_b.push(cond);
                    step_cursors[s] += 1;
                }
            }
            if !sids.is_empty() {
                let _ = eng.v2_pool_forward_batch(&sids, true, &obs_b, Some(&ora_b), &m_b, &c_b);
            }
        }
        assert_eq!(step_cursors, [0, 6, 46, 127, 134]);

        // 1. Mixed-length final step `[0, 6, 46, 127, 134]` vs policy-only (`commit=false`) and full-sequence forward.
        let final_obs: Vec<V2EntityObs> = (0..5).map(|s| trajs[s][step_cursors[s]].obs).collect();
        let final_ora: Vec<V2OracleObs> = (0..5)
            .map(|s| trajs[s][step_cursors[s]].ora.clone())
            .collect();
        let final_masks: Vec<V2LegalMask> =
            (0..5).map(|s| trajs[s][step_cursors[s]].mask).collect();
        let final_conds = [cond; 5];

        let b70_final_slots: Vec<u32> = (0..70).map(|i| (i % 5) as u32).collect();
        let b70_final_obs: Vec<V2EntityObs> = (0..70).map(|i| final_obs[i % 5]).collect();
        let b70_final_ora: Vec<V2OracleObs> = (0..70).map(|i| final_ora[i % 5].clone()).collect();
        let b70_final_masks: Vec<V2LegalMask> = (0..70).map(|i| final_masks[i % 5]).collect();
        let b70_final_conds = vec![cond; 70];
        let b70_final_outs = eng.v2_pool_forward_batch(
            &b70_final_slots,
            false,
            &b70_final_obs,
            Some(&b70_final_ora),
            &b70_final_masks,
            &b70_final_conds,
        );

        let policy_only_outs = eng.v2_pool_forward_policy_only_batch(
            &[0, 1, 2, 3, 4],
            false,
            &final_obs,
            &final_masks,
            &final_conds,
        );
        let pool_outs = eng.v2_pool_forward_batch(
            &[0, 1, 2, 3, 4],
            true,
            &final_obs,
            Some(&final_ora),
            &final_masks,
            &final_conds,
        );
        for s in 0..5 {
            assert_policy_eq_exact(
                &format!("{mode_name} policy_only vs full slot {s}"),
                &policy_only_outs[s],
                &pool_outs[s],
                final_masks[s],
            );
        }

        let mut max_seq_vs_ring = 0.0f32;
        let mut max_prob_err = 0.0f32;
        let mut max_lp_err = 0.0f32;
        let mut max_vdp_err = 0.0f32;
        let mut max_q_err = 0.0f32;
        let mut max_vb_err = 0.0f32;
        let mut max_b70_seq_vs_ring = 0.0f32;
        for s in 0..5 {
            let len = total_lens[s];
            let mut cells = Vec::with_capacity(len * V2_NUM_ENTITIES * V2_MAX_SLOTS);
            let mut cont = Vec::with_capacity(len * V2_NUM_ENTITIES * V2_CONT_DIM);
            let mut alphas = Vec::with_capacity(len);
            let mut masks_u64 = Vec::with_capacity(len * 11);
            let mut exec_acts = Vec::with_capacity(len);
            let mut ora_sp = Vec::with_capacity(len * V2_ORACLE_SPATIAL_FLOATS);
            let mut ora_gl = Vec::with_capacity(len * V2_ORACLE_GLOBAL_DIM);
            for fr in &trajs[s] {
                for ent in 0..V2_NUM_ENTITIES {
                    cells.extend_from_slice(&fr.obs.cells[ent]);
                    cont.extend_from_slice(&fr.obs.cont[ent]);
                }
                alphas.push(fr.obs.alpha);
                masks_u64.extend_from_slice(&fr.mask.0);
                exec_acts.push(fr.mask.first_action().unwrap().index() as i64);
                ora_sp.extend_from_slice(&fr.ora.spatial);
                ora_gl.extend_from_slice(&fr.ora.global);
            }
            let ev_mb = V2SeqEvalMicroBatch {
                batch_seqs: 1,
                max_seq_len: len,
                seq_lens: vec![len as i32],
                cells_i16: cells,
                cont_f32: cont,
                alphas_f32: alphas,
                cond6_f32: cond.cond_in6(4).to_vec(),
                reward_proj5_f32: Vec::new(),
                legal_masks_u64: masks_u64,
                executed_actions: exec_acts,
                ora_sp,
                ora_gl,
            };
            let ev = tr.v2_eval_sequences_no_grad(&ev_mb);
            let last_t = len - 1;
            let mask = final_masks[s];
            let exec_ai = mask.first_action().unwrap().index();
            let po = &pool_outs[s];
            let pq = po.oracle_q.as_ref().unwrap();

            for act in mask.iter() {
                let ai = act.index();
                max_prob_err = max_prob_err
                    .max((po.probs[ai] - ev.old_probs[last_t * NUM_V2_ACTIONS + ai]).abs());
            }
            max_lp_err =
                max_lp_err.max((po.masked_log_probs[exec_ai] - ev.exec_log_probs[last_t]).abs());
            for c in 0..5 {
                max_vdp_err = max_vdp_err.max((po.v_dp[c] - ev.pub_v_dp[last_t * 5 + c]).abs());
            }
            for rel in 0..4 {
                for c in 0..5 {
                    max_q_err = max_q_err.max(
                        (pq.q_actions[exec_ai][rel][c] - ev.q_exec[last_t * 20 + rel * 5 + c])
                            .abs(),
                    );
                    let mut vb_calc = 0.0f32;
                    for act in mask.iter() {
                        let ai = act.index();
                        vb_calc += po.probs[ai] * pq.q_actions[ai][rel][c];
                    }
                    max_vb_err =
                        max_vb_err.max((vb_calc - ev.v_base[last_t * 20 + rel * 5 + c]).abs());
                }
            }
            for i in (0..70).filter(|i| i % 5 == s) {
                let bo = &b70_final_outs[i];
                let bq = bo.oracle_q.as_ref().unwrap();
                for act in mask.iter() {
                    let ai = act.index();
                    max_b70_seq_vs_ring = max_b70_seq_vs_ring
                        .max((bo.probs[ai] - ev.old_probs[last_t * NUM_V2_ACTIONS + ai]).abs());
                }
                max_b70_seq_vs_ring = max_b70_seq_vs_ring
                    .max((bo.masked_log_probs[exec_ai] - ev.exec_log_probs[last_t]).abs());
                for c in 0..5 {
                    max_b70_seq_vs_ring =
                        max_b70_seq_vs_ring.max((bo.v_dp[c] - ev.pub_v_dp[last_t * 5 + c]).abs());
                }
                for rel in 0..4 {
                    for c in 0..5 {
                        max_b70_seq_vs_ring = max_b70_seq_vs_ring.max(
                            (bq.q_actions[exec_ai][rel][c] - ev.q_exec[last_t * 20 + rel * 5 + c])
                                .abs(),
                        );
                        let mut vb_calc = 0.0f32;
                        for act in mask.iter() {
                            let ai = act.index();
                            vb_calc += bo.probs[ai] * bq.q_actions[ai][rel][c];
                        }
                        max_b70_seq_vs_ring = max_b70_seq_vs_ring
                            .max((vb_calc - ev.v_base[last_t * 20 + rel * 5 + c]).abs());
                    }
                }
            }
        }
        max_seq_vs_ring = max_seq_vs_ring
            .max(max_prob_err)
            .max(max_lp_err)
            .max(max_vdp_err)
            .max(max_q_err)
            .max(max_vb_err);
        eprintln!(
            "[Gate R3] {mode_name}: seq_vs_ring max_abs_diff={max_seq_vs_ring:.3e}, b70_seq_vs_ring={max_b70_seq_vs_ring:.3e} (tol={tol:.3e}; prob={max_prob_err:.3e}, lp={max_lp_err:.3e}, v_dp={max_vdp_err:.3e}, q={max_q_err:.3e}, vb={max_vb_err:.3e})"
        );
        assert!(
            max_seq_vs_ring <= tol,
            "[Gate R3] {mode_name} seq vs ring exceeded tol: {max_seq_vs_ring:.3e} > {tol:.3e}"
        );
        assert!(
            max_b70_seq_vs_ring <= tol,
            "[Gate R3] {mode_name} b70 seq vs ring exceeded tol: {max_b70_seq_vs_ring:.3e} > {tol:.3e}"
        );

        // 2. Duplicate `slot_id` `commit = false` zero-pollution lock.
        let pre_snaps: Vec<V2RingHistory> = (0..5)
            .map(|s| eng.v2_pool_export_slot(s as u32, true))
            .collect();
        for s in 0..5 {
            assert_eq!(pre_snaps[s].total_steps, total_lens[s]);
            assert_eq!(pre_snaps[s].ora_total_steps, total_lens[s]);
        }
        eng.v2_pool_clone_slots(&[2, 2], &[5, 6]);

        let p_obs: Vec<V2EntityObs> = probe_frames.iter().map(|f| f.obs).collect();
        let p_ora: Vec<V2OracleObs> = probe_frames.iter().map(|f| f.ora.clone()).collect();
        let p_masks: Vec<V2LegalMask> = probe_frames.iter().map(|f| f.mask).collect();

        let dup_outs = eng.v2_pool_forward_batch(
            &[2, 1, 2, 4, 2],
            false,
            &p_obs,
            Some(&p_ora),
            &p_masks,
            &final_conds,
        );
        let indep_outs = eng.v2_pool_forward_batch(
            &[2, 1, 5, 4, 6],
            false,
            &p_obs,
            Some(&p_ora),
            &p_masks,
            &final_conds,
        );
        for i in 0..5 {
            assert_out_eq_exact(
                &format!("{mode_name} dup_slot vs indep row {i}"),
                &dup_outs[i],
                &indep_outs[i],
                p_masks[i],
            );
        }
        for s in 0..5 {
            let post = eng.v2_pool_export_slot(s as u32, true);
            assert_ring_eq_exact(
                &format!("{mode_name} commit=false zero-pollution slot {s}"),
                &pre_snaps[s],
                &post,
            );
        }

        // 3. Cross-chunk (`B = 70 > kRingTemporalChunk = 64`) mixed-length duplicate `slot_id`
        //    `commit = false` lock: clone slots 0..5 into 70 independent slots 10..80 and verify 0.0 ULP.
        let clone_srcs: Vec<u32> = (0..70).map(|i| (i % 5) as u32).collect();
        let clone_dsts: Vec<u32> = (10..80).collect();
        eng.v2_pool_clone_slots(&clone_srcs, &clone_dsts);
        let b70_obs: Vec<V2EntityObs> = (0..70).map(|i| p_obs[i % 5]).collect();
        let b70_ora: Vec<V2OracleObs> = (0..70).map(|i| p_ora[i % 5].clone()).collect();
        let b70_masks: Vec<V2LegalMask> = (0..70).map(|i| p_masks[i % 5]).collect();
        let b70_conds = vec![cond; 70];
        let b70_p_outs = eng.v2_pool_forward_policy_only_batch(
            &clone_srcs,
            false,
            &b70_obs,
            &b70_masks,
            &b70_conds,
        );
        let b70_dup_outs = eng.v2_pool_forward_batch(
            &clone_srcs,
            false,
            &b70_obs,
            Some(&b70_ora),
            &b70_masks,
            &b70_conds,
        );
        let b70_indep_outs = eng.v2_pool_forward_batch(
            &clone_dsts,
            false,
            &b70_obs,
            Some(&b70_ora),
            &b70_masks,
            &b70_conds,
        );
        for i in 0..70 {
            assert_policy_eq_exact(
                &format!("{mode_name} b70 policy_only vs full row {i}"),
                &b70_p_outs[i],
                &b70_dup_outs[i],
                b70_masks[i],
            );
            assert_out_eq_exact(
                &format!("{mode_name} b70 dup vs indep row {i}"),
                &b70_dup_outs[i],
                &b70_indep_outs[i],
                b70_masks[i],
            );
        }
        for s in 0..5 {
            let post = eng.v2_pool_export_slot(s as u32, true);
            assert_ring_eq_exact(
                &format!("{mode_name} b70 commit=false zero-pollution slot {s}"),
                &pre_snaps[s],
                &post,
            );
        }

        // 4. `export_slot -> import_slot` round-trip lock on wrapped slot 4 (`steps = 135`).
        eng.v2_pool_import_slot(7, &pre_snaps[4]);
        let rt_snap = eng.v2_pool_export_slot(7, true);
        assert_ring_eq_exact(
            &format!("{mode_name} round-trip export->import slot 4->7"),
            &pre_snaps[4],
            &rt_snap,
        );
        let rt_step = eng.v2_pool_forward_batch(
            &[4, 7],
            true,
            &[probe_frames[0].obs, probe_frames[0].obs],
            Some(&[probe_frames[0].ora.clone(), probe_frames[0].ora.clone()]),
            &[probe_frames[0].mask, probe_frames[0].mask],
            &[cond, cond],
        );
        assert_out_eq_exact(
            &format!("{mode_name} round-trip step 136 slot 4 vs 7"),
            &rt_step[0],
            &rt_step[1],
            probe_frames[0].mask,
        );
        eprintln!(
            "[Gate R3] {mode_name}: policy_only=0.0, dup_commit_false=0.0, b70_dup_vs_indep=0.0 (zero_pollution=0.0), export_import_roundtrip=0.0"
        );
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn test_ring_pool_idle_and_live_grow_preserves_history() {
    let mut cfg = ModelConfig::v2_default();
    cfg.num_layers = 6;
    cfg.d_model = 192;
    cfg.num_heads = 6;
    cfg.ffn_dim = 384;
    cfg.ftt_temporal_heads = 6;
    cfg.ftt_temporal_kv_heads = 2;
    cfg.ftt_window = 128;
    cfg.has_oracle_critic = true;
    cfg.oracle_layers = 6;
    cfg.oracle_dim = 128;
    cfg.oracle_heads = 4;
    cfg.oracle_temporal_heads = 4;
    cfg.oracle_temporal_kv_heads = 2;
    cfg.oracle_ffn_dim = 256;

    let mut weights = JanriWeights::init(cfg, 20261226);
    for wn in [
        "ftt.readout.tile.weight",
        "ftt.readout.global.weight",
        "ftt.pub_value.fc2.weight",
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_global.weight",
    ] {
        let t = weights.get_mut(wn).expect("v3 readout weight");
        for (i, v) in t.data.iter_mut().enumerate() {
            *v = 0.02 * ((i as f32) * 0.37).sin();
        }
    }

    let cond = V2RewardCond::TENHOU_ORIGIN;
    let mut frames = Vec::with_capacity(4);
    let mut gs = GameState::new(RulesetConfig::tenhou_hanchan(), 99_123);
    let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
    let mut guard = 0usize;
    while frames.len() < 4 && guard < 500 {
        guard += 1;
        let pending = stepper.pending_v2_frames_mask();
        if pending == 0 {
            break;
        }
        let dmk = stepper.is_awaiting_daiminkan_noop();
        let mut acts = [None; 4];
        for s in 0..4u8 {
            if (pending & (1u8 << s)) == 0 {
                continue;
            }
            let mask = stepper.pending_v2_legal_mask(&gs.kyoku, s);
            if s == 0 && frames.len() < 4 {
                let obs = V2EntityObs::encode(&gs.kyoku, 0, cond, V2_DEFAULT_EVAL_ALPHA, dmk);
                let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
                frames.push((obs, ora, mask));
            }
            acts[s as usize] = Some(mask.first_action().expect("non-empty legal mask"));
        }
        let meld_caller = match gs.kyoku.phase {
            DecisionPhase::MeldDiscard { actor } => Some(actor),
            _ => None,
        };
        let mut progressed = false;
        for s in 0..4u8 {
            if (dmk || (meld_caller.is_some() && meld_caller != Some(s)))
                && let Some(a) = acts[s as usize].take()
                && stepper.submit_v2_action(&mut gs.kyoku, s, a)
            {
                progressed = true;
            }
        }
        for s in 0..4u8 {
            if let Some(a) = acts[s as usize].take()
                && stepper.submit_v2_action(&mut gs.kyoku, s, a)
            {
                progressed = true;
            }
        }
        if !progressed || gs.kyoku.phase == DecisionPhase::Finished {
            break;
        }
    }
    assert_eq!(frames.len(), 4);

    let mut modes = vec![("cpu_fp32", false)];
    if TorchEngine::cuda_is_available() {
        modes.push(("cuda_fp32", true));
    }
    for (mode_name, use_cuda) in modes {
        let eng_grow = InferenceEngine::from_weights(weights.clone(), use_cuda, false).unwrap();
        let eng_ref = InferenceEngine::from_weights(weights.clone(), use_cuda, false).unwrap();

        // Idle grow: 32 -> 96 while no slot has stepped yet (`any_active == false`).
        eng_grow.v2_pool_init(32);
        eng_grow.v2_pool_init(96);
        eng_grow.v2_pool_reset_slots(&[0]);

        eng_ref.v2_pool_init(160);
        eng_ref.v2_pool_reset_slots(&[0]);

        // Step slot 0 for 3 frames with both Actor and Q_oracle KV history active.
        for (obs, ora, mask) in &frames[..3] {
            let _ = eng_grow.v2_pool_forward_batch(
                &[0],
                true,
                &[*obs],
                Some(std::slice::from_ref(ora)),
                &[*mask],
                &[cond],
            );
            let _ = eng_ref.v2_pool_forward_batch(
                &[0],
                true,
                &[*obs],
                Some(std::slice::from_ref(ora)),
                &[*mask],
                &[cond],
            );
        }

        // Live grow: 96 -> 160 while slot 0 holds live Actor + Q_oracle KV history (`any_active == true`).
        eng_grow.v2_pool_init(160);

        let (obs_last, ora_last, mask_last) = &frames[3];
        let out_grow = eng_grow.v2_pool_forward_batch(
            &[0],
            true,
            &[*obs_last],
            Some(std::slice::from_ref(ora_last)),
            &[*mask_last],
            &[cond],
        );
        let out_ref = eng_ref.v2_pool_forward_batch(
            &[0],
            true,
            &[*obs_last],
            Some(std::slice::from_ref(ora_last)),
            &[*mask_last],
            &[cond],
        );

        let mut max_diff = 0.0f32;
        for i in 0..NUM_V2_ACTIONS {
            max_diff =
                max_diff.max((out_grow[0].policy_logits[i] - out_ref[0].policy_logits[i]).abs());
        }
        for i in 0..out_grow[0].v_dp.len() {
            max_diff = max_diff.max((out_grow[0].v_dp[i] - out_ref[0].v_dp[i]).abs());
        }
        for act in mask_last.iter() {
            let ai = act.index();
            max_diff = max_diff
                .max((out_grow[0].masked_log_probs[ai] - out_ref[0].masked_log_probs[ai]).abs());
            max_diff = max_diff.max((out_grow[0].probs[ai] - out_ref[0].probs[ai]).abs());
        }
        assert!(
            max_diff < 1e-6,
            "{mode_name}: idle+live RingPool grow drift={max_diff} (>= 1e-6)"
        );
        eng_grow.v2_pool_clear();
        eng_ref.v2_pool_clear();
    }
}
