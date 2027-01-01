#[cfg(feature = "libtorch")]
use super::*;

#[cfg(feature = "libtorch")]
#[test]
fn test_v2_ftt_libtorch_cpu_cuda_parity_checkpointed_autograd_and_muon() {
    let v2_w = make_nonzero_v2_test_weights(90210);
    let cpu_eng = InferenceEngine::new_pure_cpu(v2_w.clone());

    let mut test_backends: Vec<(&str, InferenceEngine)> = vec![(
        "libtorch-cpu-fp32",
        InferenceEngine::Torch(TorchEngine::new_infer(&v2_w, false, false).unwrap()),
    )];
    if TorchEngine::cuda_is_available() {
        test_backends.push((
            "libtorch-cuda-fp32",
            InferenceEngine::Torch(TorchEngine::new_infer(&v2_w, true, false).unwrap()),
        ));
    }

    // Build two 3-step trajectories for batched RingPool, external RingHistory/Probe, and whole-kyoku sequence eval
    let gs_a = GameState::new(RulesetConfig::tenhou_hanchan(), 11111);
    let gs_b = GameState::new(RulesetConfig::riichi_dev_openskill(), 22222);

    let mut frames_a = Vec::new();
    let mut oras_a = Vec::new();
    let mut masks_a = Vec::new();
    let mut frames_b = Vec::new();
    let mut oras_b = Vec::new();
    let mut masks_b = Vec::new();

    for step in 0..3usize {
        let mut ksa = gs_a.kyoku.clone();
        if step >= 1 {
            ksa.push_public_event(1, PublicEventKind::Tedashi, Tile34(step as u8), false);
        }
        let ma = ksa.legal_v2_actions(ksa.oya);
        frames_a.push(V2EntityObs::encode(
            &ksa,
            ksa.oya,
            V2RewardCond::TENHOU_ORIGIN,
            0.003 * (step as f32 + 1.0),
            false,
        ));
        oras_a.push(V2OracleObs::encode(V2OracleHandsView::from_kyoku(
            &ksa, ksa.oya,
        )));
        masks_a.push(ma);

        let mut ksb = gs_b.kyoku.clone();
        if step >= 1 {
            ksb.push_public_event(2, PublicEventKind::Tsumogiri, Tile34(9 + step as u8), false);
        }
        let mb = ksb.legal_v2_actions(ksb.oya);
        frames_b.push(V2EntityObs::encode(
            &ksb,
            ksb.oya,
            V2RewardCond::new(RankWeights::OPENSKILL, 0.0),
            0.012 * (step as f32 + 1.0),
            false,
        ));
        oras_b.push(V2OracleObs::encode(V2OracleHandsView::from_kyoku(
            &ksb, ksb.oya,
        )));
        masks_b.push(mb);
    }

    // Reference Pure-CPU RingPool outputs across 3 steps + clone + probe
    cpu_eng.v2_pool_init(4);
    cpu_eng.v2_pool_reset_slots(&[0, 1, 2, 3]);
    let rws = [
        V2RewardCond::TENHOU_ORIGIN,
        V2RewardCond::new(RankWeights::OPENSKILL, 0.0),
    ];
    let mut ref_pool_outs = Vec::new();
    for step in 0..3 {
        let f_batch = [frames_a[step], frames_b[step]];
        let o_batch = [oras_a[step].clone(), oras_b[step].clone()];
        let m_batch = [masks_a[step], masks_b[step]];
        ref_pool_outs.push(cpu_eng.v2_pool_forward_batch(
            &[0, 1],
            true,
            &f_batch,
            Some(&o_batch),
            &m_batch,
            &rws,
        ));
    }

    // Reference external `V2RingHistory` + 2-step `V2RingProbe`
    let mut ref_ring = V2RingHistory::new(&v2_w.config);
    let _ = cpu_eng.v2_forward_with_ring(
        &mut ref_ring,
        &frames_a[0],
        Some(&oras_a[0]),
        masks_a[0],
        V2RewardCond::TENHOU_ORIGIN,
        true,
    );
    let mut ref_probe = ref_ring.probe();
    let ref_p1 = cpu_eng.v2_probe_with_ring(
        &mut ref_probe,
        &frames_a[1],
        Some(&oras_a[1]),
        masks_a[1],
        V2RewardCond::TENHOU_ORIGIN,
    );
    let ref_p2 = cpu_eng.v2_probe_with_ring(
        &mut ref_probe,
        &frames_a[2],
        Some(&oras_a[2]),
        masks_a[2],
        V2RewardCond::TENHOU_ORIGIN,
    );

    let tbl_batch = [
        table_obs_of(&gs_a.kyoku, gs_a.kyoku.oya),
        table_obs_of(&gs_b.kyoku, gs_b.kyoku.oya),
    ];
    let ref_tbl = cpu_eng.forward_table_values(&tbl_batch, &rws);

    for (bname, t_eng) in &test_backends {
        t_eng.v2_pool_init(4);
        t_eng.v2_pool_reset_slots(&[0, 1, 2, 3]);
        for step in 0..3 {
            let f_batch = [frames_a[step], frames_b[step]];
            let o_batch = [oras_a[step].clone(), oras_b[step].clone()];
            let m_batch = [masks_a[step], masks_b[step]];

            // Verify `commit = false` peek matches `commit = true` and leaves state unmutated.
            let peek_out = t_eng.v2_pool_forward_batch(
                &[0, 1],
                false,
                &f_batch,
                Some(&o_batch),
                &m_batch,
                &rws,
            );
            let commit_out = t_eng.v2_pool_forward_batch(
                &[0, 1],
                true,
                &f_batch,
                Some(&o_batch),
                &m_batch,
                &rws,
            );
            for bi in 0..2 {
                for a in 0..NUM_V2_ACTIONS {
                    assert!(
                        (peek_out[bi].policy_logits[a] - commit_out[bi].policy_logits[a]).abs()
                            < 1e-5
                    );
                    let diff = (ref_pool_outs[step][bi].policy_logits[a]
                        - commit_out[bi].policy_logits[a])
                        .abs();
                    assert!(
                        diff < 1e-5,
                        "{bname} step={step} bi={bi} action={a} logit parity error: {diff}"
                    );
                    for rel in 0..4 {
                        for r in 0..4 {
                            let d_q =
                                (ref_pool_outs[step][bi].oracle_q.as_ref().unwrap().q_actions[a]
                                    [rel][r]
                                    - commit_out[bi].oracle_q.as_ref().unwrap().q_actions[a][rel]
                                        [r])
                                    .abs();
                            assert!(
                                d_q < 1e-5,
                                "{bname} step={step} bi={bi} action={a} rel={rel} r={r} Q_oracle parity error: {d_q}"
                            );
                        }
                    }
                }
                for r in 0..4 {
                    assert!(
                        (ref_pool_outs[step][bi].v_dp[r] - commit_out[bi].v_dp[r]).abs() < 1e-5
                    );
                }
                for opp in 0..3 {
                    for t in 0..34 {
                        assert!(
                            (ref_pool_outs[step][bi].opp_wait_probs[opp][t]
                                - commit_out[bi].opp_wait_probs[opp][t])
                                .abs()
                                < 1e-5
                        );
                    }
                }
            }
        }

        // Verify `v2_forward_with_ring` + 2-step `v2_probe_with_ring` parity `< 1e-4`
        let mut tr_ring = V2RingHistory::new(&v2_w.config);
        let _ = t_eng.v2_forward_with_ring(
            &mut tr_ring,
            &frames_a[0],
            Some(&oras_a[0]),
            masks_a[0],
            V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let mut tr_probe = tr_ring.probe();
        let tp1 = t_eng.v2_probe_with_ring(
            &mut tr_probe,
            &frames_a[1],
            Some(&oras_a[1]),
            masks_a[1],
            V2RewardCond::TENHOU_ORIGIN,
        );
        let tp2 = t_eng.v2_probe_with_ring(
            &mut tr_probe,
            &frames_a[2],
            Some(&oras_a[2]),
            masks_a[2],
            V2RewardCond::TENHOU_ORIGIN,
        );
        for a in 0..NUM_V2_ACTIONS {
            assert!((ref_p1.policy_logits[a] - tp1.policy_logits[a]).abs() < 1e-4);
            assert!((ref_p2.policy_logits[a] - tp2.policy_logits[a]).abs() < 1e-4);
        }

        let t_tbl = t_eng.forward_table_values(&tbl_batch, &rws);
        for bi in 0..2 {
            for r in 0..5 {
                assert!((ref_tbl[bi][r] - t_tbl[bi][r]).abs() < 1e-5);
            }
        }
    }

    // Whole-kyoku causal sequence `[B=2, T_pad=3]` `v2_eval_sequences_no_grad`
    // (with seq 0 length 3 and seq 1 length 2 padded) must match incremental `RingHistory` `< 1e-4`
    let use_cuda = TorchEngine::cuda_is_available();
    let train_eng = TrainEngine::new(
        &v2_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false, // exact FP32 first for `< 1e-4` parity & Muon exactness
        false,
    )
    .unwrap();

    let b_seq = 2usize;
    let t_pad = 3usize;
    let mut eval_mb = V2SeqEvalMicroBatch {
        batch_seqs: b_seq,
        max_seq_len: t_pad,
        seq_lens: vec![3, 2],
        ..Default::default()
    };
    for bi in 0..b_seq {
        let rw = rws[bi];
        eval_mb.cond6_f32.extend_from_slice(&rw.cond_in6(4));
        let (frs, ors, mks) = if bi == 0 {
            (&frames_a, &oras_a, &masks_a)
        } else {
            (&frames_b, &oras_b, &masks_b)
        };
        for ti in 0..t_pad {
            for ent in 0..V2_NUM_ENTITIES {
                eval_mb.cells_i16.extend_from_slice(&frs[ti].cells[ent]);
                eval_mb.cont_f32.extend_from_slice(&frs[ti].cont[ent]);
            }
            eval_mb.alphas_f32.push(frs[ti].alpha);
            eval_mb.legal_masks_u64.extend_from_slice(&mks[ti].0);
            let act = mks[ti].first_action().unwrap().index() as i64;
            eval_mb.executed_actions.push(act);
            eval_mb.ora_sp.extend_from_slice(&ors[ti].spatial);
            eval_mb.ora_gl.extend_from_slice(&ors[ti].global);
        }
    }

    let seq_eval = train_eng.v2_eval_sequences_no_grad(&eval_mb);
    for bi in 0..b_seq {
        let slen = eval_mb.seq_lens[bi] as usize;
        for ti in 0..slen {
            let idx = bi * t_pad + ti;
            let ref_o = &ref_pool_outs[ti][bi];
            let act = eval_mb.executed_actions[idx] as usize;
            assert!((seq_eval.exec_log_probs[idx] - ref_o.masked_log_probs[act]).abs() < 1e-4);
            for a in 0..NUM_V2_ACTIONS {
                assert!(
                    (seq_eval.old_probs[idx * NUM_V2_ACTIONS + a] - ref_o.probs[a]).abs() < 1e-4
                );
            }
            for r in 0..5 {
                assert!((seq_eval.pub_v_dp[idx * 5 + r] - ref_o.v_dp[r]).abs() < 1e-5);
                for rel in 0..4 {
                    let flat_20 = idx * 20 + rel * 5 + r;
                    assert!(
                        (seq_eval.q_exec[flat_20]
                            - ref_o.oracle_q.as_ref().unwrap().q_actions[act][rel][r])
                            .abs()
                            < 1e-5
                    );
                }
            }
        }
    }

    // Super-window `ftt_window = 16, T = 40` causal band-mask parity `< 1e-5`
    // between incremental `V2RingHistory` and C++ `v2_eval_sequences_no_grad` (covering both Actor & 6-layer `Q_oracle`)
    {
        let mut sw_cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        sw_cfg.ftt_window = 16;
        let mut sw_w = make_nonzero_v2_test_weights(4016);
        sw_w.config.ftt_window = 16;
        let _ = sw_cfg;
        let sw_cpu = InferenceEngine::new_pure_cpu(sw_w.clone());
        let sw_tr =
            TrainEngine::new(&sw_w, OptimGroupConfig::online_rl(), use_cuda, false, false).unwrap();

        let mut sw_ring = V2RingHistory::new(&sw_w.config);
        let t_long = 40usize;
        let ml_cond = V2RewardCond::new(RankWeights::M_LEAGUE, 0.50);
        let mut sw_eval_mb = V2SeqEvalMicroBatch {
            batch_seqs: 1,
            max_seq_len: t_long,
            seq_lens: vec![t_long as i32],
            cond6_f32: ml_cond.cond_in6(4).to_vec(),
            ..Default::default()
        };
        let mut ring_lps = Vec::with_capacity(t_long);
        let mut ring_q20 = Vec::with_capacity(t_long);
        let mut ksw = gs_b.kyoku.clone();
        for ti in 0..t_long {
            if ti >= 1 {
                ksw.push_public_event(
                    (ti % 4) as u8,
                    PublicEventKind::Tedashi,
                    Tile34((ti % 34) as u8),
                    false,
                );
            }
            let m = ksw.legal_v2_actions(ksw.oya);
            let act = m.first_action().unwrap().index();
            let a_cur = 0.0024 + (ti as f32 * 0.00003);
            let fr = V2EntityObs::encode(&ksw, ksw.oya, ml_cond, a_cur, false);
            let or_obs = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ksw, ksw.oya));
            let ro_ring =
                sw_cpu.v2_forward_with_ring(&mut sw_ring, &fr, Some(&or_obs), m, ml_cond, true);
            ring_lps.push(ro_ring.masked_log_probs[act]);
            ring_q20.push(ro_ring.oracle_q.unwrap().q_actions[act]);

            for ent in 0..V2_NUM_ENTITIES {
                sw_eval_mb.cells_i16.extend_from_slice(&fr.cells[ent]);
                sw_eval_mb.cont_f32.extend_from_slice(&fr.cont[ent]);
            }
            sw_eval_mb.alphas_f32.push(fr.alpha);
            sw_eval_mb.legal_masks_u64.extend_from_slice(&m.0);
            sw_eval_mb.executed_actions.push(act as i64);
            sw_eval_mb.ora_sp.extend_from_slice(&or_obs.spatial);
            sw_eval_mb.ora_gl.extend_from_slice(&or_obs.global);
        }
        let sw_seq = sw_tr.v2_eval_sequences_no_grad(&sw_eval_mb);
        for ti in 0..t_long {
            let dlp = (sw_seq.exec_log_probs[ti] - ring_lps[ti]).abs();
            assert!(
                dlp < 1e-5,
                "T > ftt_window Actor parity failed at t={ti}: diff={dlp}"
            );
            for rel in 0..4 {
                for r in 0..5 {
                    let dq = (sw_seq.q_exec[ti * 20 + rel * 5 + r] - ring_q20[ti][rel][r]).abs();
                    assert!(
                        dq < 1e-5,
                        "T > ftt_window Q_oracle parity failed at t={ti} [{rel}][{r}]: diff={dq}"
                    );
                }
            }
        }
    }

    // Sequence training forward/backward & Muon/AdamW checks on `V2SeqTrainMicroBatch`:
    let bt = b_seq * t_pad;
    let train_mb = V2SeqTrainMicroBatch {
        batch_seqs: b_seq,
        max_seq_len: t_pad,
        seq_lens: eval_mb.seq_lens.clone(),
        cells_i16: eval_mb.cells_i16.clone(),
        cont_f32: eval_mb.cont_f32.clone(),
        alphas_f32: eval_mb.alphas_f32.clone(),
        cond6_f32: eval_mb.cond6_f32.clone(),
        table_batch_size: 2,
        table_obs_f32: {
            let mut v = Vec::new();
            v.extend_from_slice(&tbl_batch[0]);
            v.extend_from_slice(&tbl_batch[1]);
            v
        },
        table_cond6_f32: eval_mb.cond6_f32.clone(),
        terminal_v5: vec![
            0.45, 0.05, -0.15, -0.35, 0.5, -0.30, -0.10, 0.15, 0.25, -0.5,
        ],
        legal_masks_u64: eval_mb.legal_masks_u64.clone(),
        executed_actions: eval_mb.executed_actions.clone(),
        valid_frame_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        actor_active_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
        target_g20: [
            0.40f32, 0.10, -0.20, -0.30, 0.3, -0.15, 0.25, 0.05, -0.15, -0.1, -0.10, -0.20, 0.25,
            0.05, -0.1, -0.15, -0.15, -0.10, 0.40, -0.1,
        ]
        .repeat(bt),
        ora_sp: eval_mb.ora_sp.clone(),
        ora_gl: eval_mb.ora_gl.clone(),
        aux_wait_targets: vec![0.0; bt * 3 * 34],
        aux_own_targets: vec![0.0; bt * 3 * 34],
        aux_danger_targets: vec![0.0; bt * 3 * 34],
        ending_targets: vec![2, 5],
        old_probs: seq_eval.old_probs.clone(),
        old_log_probs: seq_eval.exec_log_probs.clone(),
        tilde_q_adv684: vec![0.0; bt * NUM_V2_ACTIONS],
        tilde_residuals: vec![1.2, -0.8, 0.9, 1.1, -0.7, 0.0],
        beh_corrs: vec![1.0; bt],
    };
    let denoms = V2GlobalDenoms::from_single_microbatch(&train_mb);

    // (3A) Critic Warmup (`CriticWithPubAux` + `v2_update_ema(0.990, false)`):
    // Actor Master + Actor EMA frozen 100% bit-identically, Critic Muon + Critic AdamW update.
    let pre_critic_w = train_eng.export_weights();
    let pre_critic_ema = train_eng.export_ema_weights();
    train_eng.v2_zero_grad();
    let cw0 = train_eng.v2_accum_seq_microbatch(
        &train_mb,
        V2TrainMode::CriticWithPubAux,
        denoms,
        0.0,
        1.0,
        0.2,
    );
    let cw_gn = train_eng.v2_step_muon_adamw(&V2MuonAdamwConfig::vrpo_critic_only(2.5e-4));
    train_eng.v2_update_ema(0.990, false);
    assert_eq!(cw_gn.actor_grad_norm, 0.0);
    assert!(cw_gn.critic_grad_norm.is_finite() && cw_gn.critic_grad_norm > 0.0);
    let post_critic_w = train_eng.export_weights();
    let post_critic_ema = train_eng.export_ema_weights();
    assert_eq!(
        pre_critic_w
            .get("ftt.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        post_critic_w
            .get("ftt.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        "FTT backbone must remain 100% frozen in CriticWithPubAux"
    );
    assert_eq!(
        pre_critic_ema
            .get("ftt.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        post_critic_ema
            .get("ftt.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        "Actor EMA must remain 100% frozen when include_actor = false"
    );
    assert_eq!(
        pre_critic_w.get("ftt.readout.tile.weight").unwrap().data,
        post_critic_w.get("ftt.readout.tile.weight").unwrap().data,
        "Actor readout must remain 100% frozen in CriticWithPubAux"
    );
    assert_ne!(
        pre_critic_w
            .get("ftt.q_oracle.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        post_critic_w
            .get("ftt.q_oracle.blocks.0.temporal.qkv.weight")
            .unwrap()
            .data,
        "Independent 6-layer Q_oracle Muon matrices must actively update!"
    );
    assert_ne!(
        pre_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
        post_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
        "Q_oracle must update during CriticWithPubAux"
    );
    assert_ne!(
        pre_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
        post_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
        "TableValueHead must update during CriticWithPubAux"
    );
    assert!(cw0.q_oracle_loss.is_finite());

    // (3B) Exact `Muon` Q/K/V Chunked FP32 (`match_rms_adamw`) Newton-Schulz Verification
    // Per-block gradient checkpointing (`use_checkpointing = true` vs `false`) full tensor parity
    {
        let ckpt_eng =
            TrainEngine::new(&v2_w, OptimGroupConfig::online_rl(), use_cuda, false, false).unwrap();
        let ref_autograd_eng =
            TrainEngine::new(&v2_w, OptimGroupConfig::online_rl(), use_cuda, false, false).unwrap();

        ckpt_eng.v2_zero_grad();
        let m_ckpt = ckpt_eng.v2_accum_seq_microbatch_with_ckpt(
            &train_mb,
            V2TrainMode::JointSl,
            denoms,
            0.0,
            1.0,
            0.2,
            true,
        );
        ref_autograd_eng.v2_zero_grad();
        let m_ref = ref_autograd_eng.v2_accum_seq_microbatch_with_ckpt(
            &train_mb,
            V2TrainMode::JointSl,
            denoms,
            0.0,
            1.0,
            0.2,
            false,
        );
        assert!((m_ckpt.policy_loss - m_ref.policy_loss).abs() < 1e-5);
        assert!((m_ckpt.q_oracle_loss - m_ref.q_oracle_loss).abs() < 1e-5);

        let g_ckpt = ckpt_eng.v2_export_grads();
        let g_ref = ref_autograd_eng.v2_export_grads();
        assert!(
            g_ckpt
                .get("ftt.cond.fc1.weight")
                .unwrap()
                .data
                .iter()
                .any(|&x| x.abs() > 1e-6),
            "ftt.cond.fc1.weight gradient must be strictly non-zero under non-Tenhou delta_w!"
        );
        assert!(
            g_ckpt
                .get("ftt.q_oracle.cond.fc1.weight")
                .unwrap()
                .data
                .iter()
                .any(|&x| x.abs() > 1e-6),
            "ftt.q_oracle.cond.fc1.weight gradient must be strictly non-zero under non-Tenhou delta_w!"
        );
        for (tc, tr) in g_ckpt.tensors.iter().zip(g_ref.tensors.iter()) {
            assert_eq!(tc.name, tr.name);
            let max_err = tc
                .data
                .iter()
                .zip(tr.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-5,
                "checkpointed vs uncheckpointed gradient mismatch on {}: max_err={max_err}",
                tc.name
            );
        }

        let w_before = ckpt_eng.export_weights();
        let lr_mu = 1.0e-3f32;
        let cfg_mu = V2MuonAdamwConfig {
            muon_lr: lr_mu,
            muon_critic_lr: lr_mu,
            muon_momentum: 0.95,
            adamw_actor_lr: 1.0e-4,
            adamw_critic_lr: 1.0e-4,
            actor_weight_decay: 0.01,
            critic_weight_decay: 0.01,
            max_grad_norm: 1.0e9,
        };
        let gn = ckpt_eng.v2_step_muon_adamw(&cfg_mu);
        assert!(gn.actor_grad_norm > 0.0 && gn.critic_grad_norm > 0.0);
        let w_after = ckpt_eng.export_weights();
        let optim_st = ckpt_eng.export_optimizer_state();

        let pt_name = "ftt.blocks.0.temporal.qkv.weight";
        let idx_p = w_before
            .tensors
            .iter()
            .position(|t| t.name == pt_name)
            .unwrap();
        let wb = &w_before.tensors[idx_p];
        let wa = &w_after.tensors[idx_p];
        // Step 1 momentum `exp_avg` equals `0.95 * 0 + (1 - 0.95) * g = 0.05 * g`,
        // and Nesterov `g.lerp(mom, 0.95) = 0.0975 * g`
        let mom_recorded = &optim_st.exp_avg.tensors[idx_p].data;
        let d_in = v2_w.config.d_model;
        let t_q = v2_w.config.temporal_q_dim();
        let t_kv = v2_w.config.temporal_kv_dim();
        let chunks = [(0usize, t_q), (t_q, t_kv), (t_q + t_kv, t_kv)];

        for (row_off, rows) in chunks {
            let m_slice = &mom_recorded[row_off * d_in..(row_off + rows) * d_in];
            let nesterov_in: Vec<f32> = m_slice.iter().map(|&m| (0.0975 / 0.05) * m).collect();
            let ref_ortho = muon_newton_schulz_orthogonalize_f32(&nesterov_in, rows, d_in);
            for k in 0..(rows * d_in) {
                let expected_after =
                    wb.data[row_off * d_in + k] * (1.0 - lr_mu * 0.01) - lr_mu * ref_ortho[k];
                let actual_after = wa.data[row_off * d_in + k];
                assert!(
                    (actual_after - expected_after).abs() < 1e-5,
                    "Muon Q/K/V chunk ({row_off}..{}) mismatch at {k}: actual={actual_after} vs expected={expected_after}",
                    row_off + rows
                );
            }
        }
    }

    // (3C) `JointSl` + `+200.0` illegal logit NaN-immunity + `100x` Critic loss Actor step invariance + Optimizer State Resume Parity
    {
        let mut spike_w = train_eng.export_weights();
        spike_w.get_mut("ftt.readout.global.bias").unwrap().data[2] = 200.0; // KITA (682) is illegal in 4P
        train_eng.import_weights(&spike_w).unwrap();

        let sl_cfg = V2MuonAdamwConfig::stage1_sl(1.5e-3);

        // Verify scaling Critic loss by `100x` in `JointSl` leaves Actor weights 100% bit-identical.
        {
            let eng_1x = TrainEngine::new(
                &spike_w,
                OptimGroupConfig::online_rl(),
                use_cuda,
                false,
                false,
            )
            .unwrap();
            let eng_100x = TrainEngine::new(
                &spike_w,
                OptimGroupConfig::online_rl(),
                use_cuda,
                false,
                false,
            )
            .unwrap();
            eng_1x.v2_zero_grad();
            let _ = eng_1x.v2_accum_seq_microbatch(
                &train_mb,
                V2TrainMode::JointSl,
                denoms,
                0.0,
                1.0,
                0.2,
            );
            let gn_1x = eng_1x.v2_step_muon_adamw(&sl_cfg);

            eng_100x.v2_zero_grad();
            let _ = eng_100x.v2_accum_seq_microbatch(
                &train_mb,
                V2TrainMode::JointSl,
                denoms,
                0.0,
                100.0,
                0.2,
            );
            let gn_100x = eng_100x.v2_step_muon_adamw(&sl_cfg);
            assert!((gn_1x.actor_grad_norm - gn_100x.actor_grad_norm).abs() < 1e-6);
            let w_1x = eng_1x.export_weights();
            let w_100x = eng_100x.export_weights();
            for (t1, t100) in w_1x.tensors.iter().zip(w_100x.tensors.iter()) {
                if JanriWeights::is_v2_actor_param(&t1.name) {
                    assert_eq!(
                        t1.data, t100.data,
                        "100x Critic loss altered Actor parameter {}!",
                        t1.name
                    );
                }
            }
        }

        let dist_mb = train_mb.clone();
        train_eng.v2_zero_grad();
        let dm0 = train_eng.v2_accum_seq_microbatch(
            &dist_mb,
            V2TrainMode::JointSl,
            denoms,
            0.0,
            1.0,
            0.2,
        );
        let gn0 = train_eng.v2_step_muon_adamw(&sl_cfg);
        assert!(
            gn0.actor_grad_norm.is_finite()
                && gn0.actor_grad_norm > 0.0
                && gn0.critic_grad_norm.is_finite()
                && gn0.critic_grad_norm > 0.0,
            "NaN immunity failed: gn0={gn0:?}"
        );

        let mut dm_last = dm0;
        for _ in 0..4 {
            train_eng.v2_zero_grad();
            dm_last = train_eng.v2_accum_seq_microbatch(
                &dist_mb,
                V2TrainMode::JointSl,
                denoms,
                0.0,
                1.0,
                0.2,
            );
            let gn = train_eng.v2_step_muon_adamw(&sl_cfg);
            assert!(gn.actor_grad_norm.is_finite() && gn.critic_grad_norm.is_finite());
        }
        assert!(
            dm_last.policy_loss < dm0.policy_loss,
            "JointSl policy_loss did not decrease: {} -> {}",
            dm0.policy_loss,
            dm_last.policy_loss
        );
        assert!(dm_last.q_oracle_loss < dm0.q_oracle_loss);
        assert!(dm_last.table_value_loss < dm0.table_value_loss);

        // Verify `export_optimizer_state` + `import_optimizer_state` bit-identical resume for Muon + AdamW.
        let live_snap = train_eng.export_weights();
        let ema_snap = train_eng.export_ema_weights();
        let opt_snap = train_eng.export_optimizer_state();

        let resumed_eng = TrainEngine::new(
            &live_snap,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        resumed_eng.import_ema_weights(&ema_snap).unwrap();
        resumed_eng.import_optimizer_state(&opt_snap).unwrap();

        train_eng.v2_zero_grad();
        let _ = train_eng.v2_accum_seq_microbatch(
            &dist_mb,
            V2TrainMode::JointSl,
            denoms,
            0.0,
            1.0,
            0.2,
        );
        let _ = train_eng.v2_step_muon_adamw(&sl_cfg);
        train_eng.v2_update_ema(0.9992, true);

        resumed_eng.v2_zero_grad();
        let _ = resumed_eng.v2_accum_seq_microbatch(
            &dist_mb,
            V2TrainMode::JointSl,
            denoms,
            0.0,
            1.0,
            0.2,
        );
        let _ = resumed_eng.v2_step_muon_adamw(&sl_cfg);
        resumed_eng.v2_update_ema(0.9992, true);

        let w_cont = train_eng.export_weights();
        let w_res = resumed_eng.export_weights();
        let ema_cont = train_eng.export_ema_weights();
        let ema_res = resumed_eng.export_ema_weights();
        for ((ta, tb), (ea, eb)) in w_cont
            .tensors
            .iter()
            .zip(w_res.tensors.iter())
            .zip(ema_cont.tensors.iter().zip(ema_res.tensors.iter()))
        {
            assert_eq!(
                ta.data, tb.data,
                "resumed Muon+AdamW drifted from continuous run on {}",
                ta.name
            );
            assert_eq!(
                ea.data, eb.data,
                "resumed EMA drifted from continuous run on {}",
                ea.name
            );
        }
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn test_v2_dueling_q_oracle_off_policy_unbiased_fixed_point() {
    use janri_core::NUM_V2_ACTIONS;
    use janri_obs::{
        V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM,
        V2_ORACLE_SPATIAL_CHANNELS,
    };

    let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg.has_oracle_critic = true;
    let weights = JanriWeights::init(cfg, 2_026_122_301);
    let use_cuda = TorchEngine::cuda_is_available();
    let eng = TrainEngine::new(
        &weights,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();

    // Sequence of `B = 2` trajectories, `T = 2` frames:
    // - `t = 0`: ACTIVE 2-action state (`A_legal = {0, 1}`).
    //   Behavior policy took action `0` (reward `+0.30`) on sample `b = 0` and blunder action `1`
    //   (reward `-0.30`) on sample `b = 1` (`50% / 50%` behavior mix, empirical mean `0.0`),
    //   while current evaluation policy `pi_eval` puts `100%` mass (`[1.0, 0.0]`) on action `0`
    // - `t = 1`: PASSIVE forced single-action state (`A_legal = {NOOP}`, `actor_active_mask = 0.0`)
    //   with deterministic target `+0.15`.
    let b = 2usize;
    let t_max = 2usize;
    let bt = b * t_max;
    let mut cells_i16 = vec![V2_ABSENT_CELL; bt * V2_NUM_ENTITIES * V2_MAX_SLOTS];
    let mut cont_f32 = vec![0.0f32; bt * V2_NUM_ENTITIES * V2_CONT_DIM];
    let ora_sp = vec![0.1f32; bt * V2_ORACLE_SPATIAL_CHANNELS * 34];
    let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];
    for bi in 0..b {
        let f0 = bi * t_max;
        let f1 = bi * t_max + 1;
        cells_i16[f0 * V2_NUM_ENTITIES * V2_MAX_SLOTS] = 0;
        cont_f32[f0 * V2_NUM_ENTITIES * V2_CONT_DIM] = 1.0;
        ora_gl[f0 * V2_ORACLE_GLOBAL_DIM] = 0.5;

        cells_i16[f1 * V2_NUM_ENTITIES * V2_MAX_SLOTS] = 1;
        cont_f32[f1 * V2_NUM_ENTITIES * V2_CONT_DIM + 1] = -1.0;
        ora_gl[f1 * V2_ORACLE_GLOBAL_DIM + 1] = -0.5;
    }

    let mut legal_masks_u64 = vec![0u64; bt * 11];
    let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
    let mut executed_actions = vec![0i64; bt];
    let valid_frame_mask = vec![1.0f32; bt];
    let mut actor_active_mask = vec![0.0f32; bt];
    let mut target_g20 = vec![0.0f32; bt * 20];

    let set_zero_sum_g20 = |dst: &mut [f32], val: f32| {
        dst[0] = val;
        dst[1] = -val;
        dst[5] = -val;
        dst[6] = val;
    };

    for bi in 0..b {
        let f0 = bi * t_max;
        legal_masks_u64[f0 * 11] = 0b11;
        old_probs[f0 * NUM_V2_ACTIONS] = 1.0;
        actor_active_mask[f0] = 1.0;
        if bi == 0 {
            executed_actions[f0] = 0;
            set_zero_sum_g20(&mut target_g20[f0 * 20..(f0 + 1) * 20], 0.30);
        } else {
            executed_actions[f0] = 1;
            set_zero_sum_g20(&mut target_g20[f0 * 20..(f0 + 1) * 20], -0.30);
        }

        let f1 = bi * t_max + 1;
        let noop = janri_core::V2Action::NOOP.index();
        legal_masks_u64[f1 * 11 + (noop >> 6)] = 1u64 << (noop & 63);
        old_probs[f1 * NUM_V2_ACTIONS + noop] = 1.0;
        executed_actions[f1] = noop as i64;
        actor_active_mask[f1] = 0.0;
        set_zero_sum_g20(&mut target_g20[f1 * 20..(f1 + 1) * 20], 0.15);
    }

    let mb = V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens: vec![t_max as i32; b],
        cells_i16,
        cont_f32,
        alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA; bt],
        cond6_f32: vec![0.0f32; b * 6],
        legal_masks_u64,
        executed_actions,
        valid_frame_mask,
        actor_active_mask,
        target_g20,
        ora_sp: ora_sp.clone(),
        ora_gl: ora_gl.clone(),
        aux_wait_targets: vec![0.0f32; bt * 3 * 34],
        aux_own_targets: vec![0.0f32; bt * 3 * 34],
        aux_danger_targets: vec![0.0f32; bt * 3 * 34],
        ending_targets: vec![0i64; b],
        old_probs,
        old_log_probs: vec![0.0f32; bt],
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        table_batch_size: 1,
        table_obs_f32: vec![0.0f32; TABLE_OBS_DIM],
        table_cond6_f32: vec![0.0f32; 6],
        terminal_v5: vec![0.0f32; 5],
    };
    let denoms = V2GlobalDenoms::from_single_microbatch(&mb);
    let mut critic_cfg = V2MuonAdamwConfig::vrpo_critic_only(4e-3);
    critic_cfg.critic_weight_decay = 0.0;

    for _ in 0..160 {
        eng.v2_zero_grad();
        let _ =
            eng.v2_accum_seq_microbatch(&mb, V2TrainMode::CriticOnlyNoAux, denoms, 0.0, 1.0, 0.0);
        let _ = eng.v2_step_muon_adamw(&critic_cfg);
    }

    let mut trained_w = eng.export_weights();
    for pt in &mut trained_w.tensors {
        if pt.name == "ftt.readout.tile.weight" || pt.name == "ftt.readout.global.weight" {
            pt.data.fill(0.0);
        } else if pt.name == "ftt.readout.tile.bias" {
            pt.data.fill(-20.0);
            pt.data[0] = 20.0;
        }
    }
    let check_eng = TrainEngine::new(
        &trained_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();
    let eval_mb = V2SeqEvalMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens: vec![t_max as i32; b],
        cells_i16: mb.cells_i16.clone(),
        cont_f32: mb.cont_f32.clone(),
        alphas_f32: mb.alphas_f32.clone(),
        cond6_f32: mb.cond6_f32.clone(),
        reward_proj5_f32: Vec::new(),
        legal_masks_u64: mb.legal_masks_u64.clone(),
        executed_actions: mb.executed_actions.clone(),
        ora_sp,
        ora_gl,
    };
    let ev = check_eng.v2_eval_sequences_no_grad(&eval_mb);
    let v_base_active = ev.v_base[0];
    let q_opt_a0 = ev.q_exec[0];
    let q_blunder_a1 = ev.q_exec[2 * 20];
    let v_base_passive = ev.v_base[20];

    assert!(
        (q_opt_a0 - 0.30).abs() < 0.015 && (v_base_active - 0.30).abs() < 0.015,
        "v3 policy-expected out_v_base / Q(s,a0) mismatch! Expected +0.30 under pi=[1,0], got V_base={v_base_active:.4}, Q(s,a0)={q_opt_a0:.4}"
    );
    assert!(
        (q_blunder_a1 - (-0.30)).abs() < 0.015,
        "Expected Q(s, blunder a1)=-0.30, got {q_blunder_a1:.4}"
    );
    assert!(
        (v_base_passive - 0.15).abs() < 0.015,
        "Passive forced-frame V_base anchor failed! Expected +0.15, got {v_base_passive:.4}"
    );
}

#[cfg(feature = "libtorch")]
#[test]
fn test_v2_cuda_bf16_fp32_6layer_forward_backward_and_ring_pool_parity() {
    use janri_core::{GameState, NUM_V2_ACTIONS, RulesetConfig, V2Action, V2TableStepper};
    use janri_obs::{V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_CHANNELS};

    if !TorchEngine::cuda_is_available() {
        return;
    }

    // Full 6-layer depth (`36` sublayers across Actor + 6-layer `Q_oracle`) with `d = 128` for fast CI execution.
    let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg.num_layers = 6;
    cfg.oracle_layers = 6;
    cfg.d_model = 128;
    cfg.num_heads = 4;
    cfg.ffn_dim = 384;
    cfg.ftt_temporal_heads = 4;
    cfg.ftt_temporal_kv_heads = 2;
    cfg.oracle_dim = 128;
    cfg.oracle_heads = 4;
    cfg.oracle_temporal_heads = 4;
    cfg.oracle_temporal_kv_heads = 2;
    cfg.oracle_ffn_dim = 384;
    cfg.has_oracle_critic = true;

    let weights = JanriWeights::init(cfg, 2_026_122_303);

    // 1. Incremental `RingHistory` vs `RingPool` (`import_slot` + `clone_slots` + `forward_batch`) under CUDA BF16 & FP32
    let eng_fp32 = InferenceEngine::from_weights(weights.clone(), true, false).unwrap();
    let eng_bf16 = InferenceEngine::from_weights(weights.clone(), true, true).unwrap();

    let mut gs = GameState::new(RulesetConfig::tenhou_hanchan(), 9901);
    let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
    let mut ring_fp32 = eng_fp32.v2_new_ring();
    let mut ring_bf16 = eng_bf16.v2_new_ring();

    for step_idx in 0..8 {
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
            if s == 0 {
                let obs = V2EntityObs::encode(
                    &gs.kyoku,
                    0,
                    V2RewardCond::TENHOU_ORIGIN,
                    V2_DEFAULT_EVAL_ALPHA,
                    dmk,
                );
                let ora =
                    V2OracleObs::encode(janri_obs::V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
                if step_idx == 4 {
                    eng_bf16.v2_pool_import_slot(0, &ring_bf16);
                    eng_bf16.v2_pool_clone_slots(&[0], &[3]);
                    let pool_outs = eng_bf16.v2_pool_forward_batch(
                        &[0, 3],
                        true,
                        &[obs, obs],
                        Some(&[ora.clone(), ora.clone()]),
                        &[mask, mask],
                        &[V2RewardCond::TENHOU_ORIGIN, V2RewardCond::TENHOU_ORIGIN],
                    );
                    let out_b = eng_bf16.v2_forward_with_ring(
                        &mut ring_bf16,
                        &obs,
                        Some(&ora),
                        mask,
                        V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                    let out_f = eng_fp32.v2_forward_with_ring(
                        &mut ring_fp32,
                        &obs,
                        Some(&ora),
                        mask,
                        V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                    for act in mask.iter() {
                        let ai = act.index();
                        assert!(
                            (pool_outs[0].policy_logits[ai] - out_b.policy_logits[ai]).abs() < 1e-4
                                && (pool_outs[1].policy_logits[ai] - out_b.policy_logits[ai]).abs()
                                    < 1e-4,
                            "BF16 RingPool clone/import diverged from v2_forward_with_ring"
                        );
                        assert!(
                            (out_b.probs[ai] - out_f.probs[ai]).abs() < 0.02,
                            "6-layer BF16 vs FP32 probability drift too large at action {ai}: {} vs {}",
                            out_b.probs[ai],
                            out_f.probs[ai]
                        );
                    }
                    acts[0] = Some(out_b.greedy_action(mask));
                } else {
                    let out_f = eng_fp32.v2_forward_with_ring(
                        &mut ring_fp32,
                        &obs,
                        Some(&ora),
                        mask,
                        V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                    let out_b = eng_bf16.v2_forward_with_ring(
                        &mut ring_bf16,
                        &obs,
                        Some(&ora),
                        mask,
                        V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                    for act in mask.iter() {
                        let ai = act.index();
                        assert!(
                            out_b.policy_logits[ai].is_finite()
                                && (out_b.probs[ai] - out_f.probs[ai]).abs() < 0.02
                        );
                    }
                    acts[0] = Some(out_b.greedy_action(mask));
                }
            } else {
                acts[s as usize] = mask.first_action();
            }
        }
        for s in 0..4u8 {
            if let Some(a) = acts[s as usize]
                && a == V2Action::NOOP
                && (dmk
                    || matches!(gs.kyoku.phase, janri_core::DecisionPhase::MeldDiscard { actor } if actor != s))
            {
                let _ = stepper.submit_v2_action(&mut gs.kyoku, s, a);
                acts[s as usize] = None;
            }
        }
        for s in 0..4u8 {
            if let Some(a) = acts[s as usize] {
                let _ = stepper.submit_v2_action(&mut gs.kyoku, s, a);
            }
        }
    }

    // 2. Sequence Forward + Checkpointed Backward under CUDA BF16 vs CUDA FP32 across all 3 V2TrainModes
    let tr_fp32 =
        TrainEngine::new(&weights, OptimGroupConfig::online_rl(), true, false, false).unwrap();
    let tr_bf16 =
        TrainEngine::new(&weights, OptimGroupConfig::online_rl(), true, true, false).unwrap();

    let b = 2usize;
    let t_max = 4usize;
    let bt = b * t_max;
    let mut legal_masks_u64 = vec![0u64; bt * 11];
    let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
    for fi in 0..bt {
        legal_masks_u64[fi * 11] = 0b111;
        old_probs[fi * NUM_V2_ACTIONS] = 0.4;
        old_probs[fi * NUM_V2_ACTIONS + 1] = 0.35;
        old_probs[fi * NUM_V2_ACTIONS + 2] = 0.25;
    }

    let mb = V2SeqTrainMicroBatch {
        batch_seqs: b,
        max_seq_len: t_max,
        seq_lens: vec![t_max as i32; b],
        cells_i16: vec![0i16; bt * janri_obs::V2_NUM_ENTITIES * janri_obs::V2_MAX_SLOTS],
        cont_f32: vec![0.25f32; bt * janri_obs::V2_NUM_ENTITIES * janri_obs::V2_CONT_DIM],
        alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA; bt],
        cond6_f32: vec![0.0f32; b * 6],
        legal_masks_u64,
        executed_actions: vec![0i64; bt],
        valid_frame_mask: vec![1.0f32; bt],
        actor_active_mask: vec![1.0f32; bt],
        target_g20: vec![0.0f32; bt * 20],
        ora_sp: vec![0.15f32; bt * V2_ORACLE_SPATIAL_CHANNELS * 34],
        ora_gl: vec![0.1f32; bt * V2_ORACLE_GLOBAL_DIM],
        aux_wait_targets: vec![0.0f32; bt * 3 * 34],
        aux_own_targets: vec![0.0f32; bt * 3 * 34],
        aux_danger_targets: vec![0.0f32; bt * 3 * 34],
        ending_targets: vec![0i64; b],
        old_probs,
        old_log_probs: vec![-0.916_290_7f32; bt],
        tilde_q_adv684: vec![0.0f32; bt * NUM_V2_ACTIONS],
        tilde_residuals: vec![0.75f32; bt],
        beh_corrs: vec![1.0f32; bt],
        table_batch_size: b,
        table_obs_f32: vec![0.05f32; b * TABLE_OBS_DIM],
        table_cond6_f32: vec![0.0f32; b * 6],
        terminal_v5: vec![0.0f32; b * 5],
    };
    let denoms = V2GlobalDenoms::from_single_microbatch(&mb);

    for mode in [
        V2TrainMode::JointSl,
        V2TrainMode::ActorOnly,
        V2TrainMode::CriticWithPubAux,
    ] {
        tr_fp32.v2_zero_grad();
        tr_bf16.v2_zero_grad();
        let mf = tr_fp32.v2_accum_seq_microbatch(&mb, mode, denoms, 1.0, 1.0, 0.05);
        let mb16 = tr_bf16.v2_accum_seq_microbatch(&mb, mode, denoms, 1.0, 1.0, 0.05);
        assert!(
            (mf.policy_loss - mb16.policy_loss).abs() < 1e-2
                && (mf.q_oracle_loss - mb16.q_oracle_loss).abs() < 1e-2,
            "6-layer BF16 vs FP32 loss mismatch in {mode:?}: {mf:?} vs {mb16:?}"
        );
        let opt = V2MuonAdamwConfig::stage1_sl(0.0);
        let gnf = tr_fp32.v2_step_muon_adamw(&opt);
        let gnb = tr_bf16.v2_step_muon_adamw(&opt);
        assert!(
            gnf.is_finite() && gnb.is_finite(),
            "Non-finite grad norms in {mode:?}: fp32={gnf:?}, bf16={gnb:?}"
        );
        if mode != V2TrainMode::CriticWithPubAux {
            let rel_a =
                (gnf.actor_grad_norm - gnb.actor_grad_norm).abs() / gnf.actor_grad_norm.max(1e-4);
            assert!(
                rel_a < 0.05,
                "6-layer BF16 Actor grad_norm drifted from FP32 in {mode:?}: {} vs {}",
                gnf.actor_grad_norm,
                gnb.actor_grad_norm
            );
        }
    }
}
