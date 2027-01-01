use super::*;

#[cfg(feature = "libtorch")]
#[test]
#[allow(clippy::needless_range_loop)]
fn test_v2_vrpo_mixed_length_decoupled_table_batch_multi_gpu_and_resume_locks() {
    use janri_core::{NUM_V2_ACTIONS, PublicEventKind, V2Action};
    use janri_nn::{
        OptimGroupConfig, TorchEngine, TrainEngine, V2GlobalDenoms, V2MuonAdamwConfig,
        V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMetrics, V2TrainMode,
    };
    use janri_obs::{
        NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES,
        V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs, V2OracleHandsView,
        V2OracleObs, encode_table_obs,
    };
    use janri_shanten::Tile34;

    let use_cuda = TorchEngine::cuda_is_available();

    let mut init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 202604);
    // Populate all zero-init `cond_gb` & readout layers with non-zero weights so every single one of
    // the 200+ parameter tensors (including `ftt.cond.fc1` & `ftt.q_oracle.cond.fc1`) receives rich gradients
    for pt in &mut init_w.tensors {
        if pt.name.contains("cond_gb")
            || pt.name.contains("rel_bias")
            || pt.name.contains("v_fc2")
            || pt.name.contains("a_tile")
            || pt.name.contains("a_global")
            || pt.name.contains("pub_value.fc2")
            || pt.name.contains("table_value.fc3")
        {
            for (k, v) in pt.data.iter_mut().enumerate() {
                *v = ((k as f32 + 1.0) * 0.113).sin() * 0.12;
            }
        }
    }

    // Build `16` synthetic seat-kyoku sequences mixing short `8`-frame kyokus and full `96`-frame kyokus
    // under `M-League` (`\Delta w != 0`) & `OpenSkill` (`\Delta w != 0`), PLUS `20` scoreboard samples
    // (`B_tbl = 20 > B = 16`, simulating a Turn-1 Tenhou/Kyuushu kyoku with `0`-frame idle seats)
    let seq_lengths: [usize; 16] = [8, 96, 8, 96, 12, 8, 96, 16, 8, 96, 8, 24, 96, 8, 12, 96];
    struct RawSeqItem {
        frames: Vec<V2EntityObs>,
        oras: Vec<V2OracleObs>,
        masks: Vec<janri_core::V2LegalMask>,
        acts: Vec<i64>,
        active: Vec<f32>,
        _dw: [f32; 4],
        g16: [f32; 16],
        ending: i64,
        old_probs: Vec<f32>,
        old_lps: Vec<f32>,
        tilde_advs: Vec<f32>,
    }

    let eval_eng = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();

    let mut items: Vec<RawSeqItem> = Vec::with_capacity(16);
    for (si, &slen) in seq_lengths.iter().enumerate() {
        let rules = if si % 2 == 0 {
            RulesetConfig::m_league()
        } else {
            RulesetConfig::riichi_dev_openskill()
        };
        let rw = rules.rank_weights;
        let dw = rw.delta_from_tenhou();
        let gs = GameState::new(rules, 80_000 + si as u64);
        let mut ks = gs.kyoku.clone();

        let mut frames = Vec::with_capacity(slen);
        let mut oras = Vec::with_capacity(slen);
        let mut masks = Vec::with_capacity(slen);
        let mut acts = Vec::with_capacity(slen);
        let mut active = Vec::with_capacity(slen);
        let mut tilde_advs = Vec::with_capacity(slen);

        let c_mleague = V2RewardCond::from_rules(&rules);
        let c6_mleague = c_mleague.cond_in6(4);
        let mut eval_mb = V2SeqEvalMicroBatch {
            batch_seqs: 1,
            max_seq_len: slen,
            seq_lens: vec![slen as i32],
            cond6_f32: c6_mleague.to_vec(),
            ..Default::default()
        };

        for ti in 0..slen {
            if ti >= 1 {
                ks.push_public_event(
                    ((ti + si) % 4) as u8,
                    PublicEventKind::Tedashi,
                    Tile34(((ti * 3 + si) % 34) as u8),
                    false,
                );
            }
            let m = ks.legal_v2_actions(ks.oya);
            let act = m.first_action().unwrap().index() as i64;
            let alpha = 0.0024 + ((ti % 10) as f32) * 0.00014;
            let fr = V2EntityObs::encode(&ks, ks.oya, c_mleague, alpha, false);
            let or = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks, ks.oya));

            for ent in 0..V2_NUM_ENTITIES {
                eval_mb.cells_i16.extend_from_slice(&fr.cells[ent]);
                eval_mb.cont_f32.extend_from_slice(&fr.cont[ent]);
            }
            eval_mb.alphas_f32.push(alpha);
            eval_mb.legal_masks_u64.extend_from_slice(&m.0);
            eval_mb.executed_actions.push(act);
            eval_mb.ora_sp.extend_from_slice(&or.spatial);
            eval_mb.ora_gl.extend_from_slice(&or.global);

            frames.push(fr);
            oras.push(or);
            masks.push(m);
            acts.push(act);
            let is_act = if ti % 5 == 2 { 0.0 } else { 1.0 };
            active.push(is_act);
            tilde_advs.push(if is_act > 0.5 {
                ((si * 17 + ti * 7) as f32 * 0.37).sin() * 2.5
            } else {
                0.0
            });
        }
        let ev_out = eval_eng.v2_eval_sequences_no_grad(&eval_mb);
        let g16 = [
            0.35f32, 0.10, -0.15, -0.30, -0.15, 0.25, 0.05, -0.15, -0.10, -0.20, 0.20, 0.10, -0.10,
            -0.15, -0.10, 0.35,
        ];
        items.push(RawSeqItem {
            frames,
            oras,
            masks,
            acts,
            active,
            _dw: dw,
            g16,
            ending: (si % 8) as i64,
            old_probs: ev_out.old_probs,
            old_lps: ev_out.exec_log_probs,
            tilde_advs,
        });
    }

    // `20` decoupled scoreboard samples (`B_tbl = 20 > B = 16`, strictly `M-League` `Δw != 0`!)
    let mut all_tbl_obs: Vec<[f32; TABLE_OBS_DIM]> = Vec::with_capacity(20);
    let mut all_tbl_dw: Vec<[f32; 4]> = Vec::with_capacity(20);
    let mut all_tbl_term: Vec<[f32; 4]> = Vec::with_capacity(20);
    for ti in 0..20usize {
        let rs = RulesetConfig::m_league();
        let obs_t = encode_table_obs(
            &rs,
            (ti / 4) as u8 % 2,
            (ti % 4) as u8,
            1,
            1,
            [31_000, 27_000, 23_000, 19_000],
            (ti % 4) as u8,
        );
        all_tbl_obs.push(obs_t);
        all_tbl_dw.push(rs.rank_weights.delta_from_tenhou());
        all_tbl_term.push([0.40, 0.10, -0.20, -0.30]);
    }

    let pack_subset =
        |sub: &[&RawSeqItem], tbl_range: std::ops::Range<usize>| -> V2SeqTrainMicroBatch {
            let b = sub.len();
            let t_max = sub.iter().map(|s| s.frames.len()).max().unwrap_or(1);
            let bt = b * t_max;
            let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
            let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
            let a_stride = 3 * NUM_TILE_TOKENS;

            let mut seq_lens = Vec::with_capacity(b);
            let mut cells_i16 = vec![V2_ABSENT_CELL; bt * c_stride];
            let mut cont_f32 = vec![0.0f32; bt * f_stride];
            let mut alphas_f32 = vec![0.003f32; bt];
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
            let aux_wait_targets = vec![0.1f32; bt * a_stride];
            let aux_own_targets = vec![0.2f32; bt * a_stride];
            let aux_danger_targets = vec![0.05f32; bt * a_stride];
            let mut ending_targets = Vec::with_capacity(b);
            let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
            let mut old_log_probs = vec![0.0f32; bt];
            let mut tilde_q_adv684 = vec![0.0f32; bt * NUM_V2_ACTIONS];
            let mut tilde_residuals = vec![0.0f32; bt];
            let beh_corrs = vec![1.0f32; bt];

            for (bi, item) in sub.iter().enumerate() {
                let slen = item.frames.len();
                seq_lens.push(slen as i32);
                let c6 = V2RewardCond::from_rules(&RulesetConfig::m_league()).cond_in6(4);
                cond6_f32.extend_from_slice(&c6);
                ending_targets.push(item.ending);
                for ti in 0..slen {
                    let idx = bi * t_max + ti;
                    valid_frame_mask[idx] = 1.0;
                    actor_active_mask[idx] = item.active[ti];
                    for ent in 0..V2_NUM_ENTITIES {
                        cells_i16[idx * c_stride + ent * V2_MAX_SLOTS
                            ..idx * c_stride + (ent + 1) * V2_MAX_SLOTS]
                            .copy_from_slice(&item.frames[ti].cells[ent]);
                        cont_f32[idx * f_stride + ent * V2_CONT_DIM
                            ..idx * f_stride + (ent + 1) * V2_CONT_DIM]
                            .copy_from_slice(&item.frames[ti].cont[ent]);
                    }
                    alphas_f32[idx] = item.frames[ti].alpha;
                    legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&item.masks[ti].0);
                    executed_actions[idx] = item.acts[ti];
                    for rel in 0..4 {
                        target_g20[idx * 20 + rel * 5..idx * 20 + rel * 5 + 4]
                            .copy_from_slice(&item.g16[rel * 4..(rel + 1) * 4]);
                        target_g20[idx * 20 + rel * 5 + 4] = if rel == 0 { 0.3 } else { -0.1 };
                    }
                    ora_sp[idx * V2_ORACLE_SPATIAL_FLOATS..(idx + 1) * V2_ORACLE_SPATIAL_FLOATS]
                        .copy_from_slice(&item.oras[ti].spatial);
                    ora_gl[idx * V2_ORACLE_GLOBAL_DIM..(idx + 1) * V2_ORACLE_GLOBAL_DIM]
                        .copy_from_slice(&item.oras[ti].global);
                    old_probs[idx * NUM_V2_ACTIONS..(idx + 1) * NUM_V2_ACTIONS].copy_from_slice(
                        &item.old_probs[ti * NUM_V2_ACTIONS..(ti + 1) * NUM_V2_ACTIONS],
                    );
                    old_log_probs[idx] = item.old_lps[ti];
                    tilde_residuals[idx] = item.tilde_advs[ti];
                    tilde_q_adv684[idx * NUM_V2_ACTIONS + item.acts[ti] as usize] =
                        0.25 * item.tilde_advs[ti];
                }
            }

            let b_tbl = tbl_range.len();
            let mut table_obs_f32 = Vec::with_capacity(b_tbl * TABLE_OBS_DIM);
            let mut table_cond6_f32 = Vec::with_capacity(b_tbl * 6);
            let mut terminal_v5 = Vec::with_capacity(b_tbl * 5);
            let ml_c6 = V2RewardCond::from_rules(&RulesetConfig::m_league()).cond_in6(4);
            for ti in tbl_range {
                table_obs_f32.extend_from_slice(&all_tbl_obs[ti]);
                table_cond6_f32.extend_from_slice(&ml_c6);
                terminal_v5.extend_from_slice(&all_tbl_term[ti]);
                terminal_v5.push(0.25 * ((ti % 3) as f32 - 1.0));
            }

            V2SeqTrainMicroBatch {
                batch_seqs: b,
                max_seq_len: t_max,
                seq_lens,
                cells_i16,
                cont_f32,
                alphas_f32,
                cond6_f32,
                table_batch_size: b_tbl,
                table_obs_f32,
                table_cond6_f32,
                terminal_v5,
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
                old_probs,
                old_log_probs,
                tilde_q_adv684,
                tilde_residuals,
                beh_corrs,
            }
        };

    let all_refs: Vec<&RawSeqItem> = items.iter().collect();
    let mut sorted_refs = all_refs.clone();
    sorted_refs.sort_by_key(|r| r.frames.len());

    let mb_single = pack_subset(&all_refs, 0..20);
    // `mb = 8`: MB0 gets all 20 table samples (`B_tbl = 20 > B = 8`), MB1 gets `B_tbl = 0` (empty table guard)
    let mbs_8 = vec![
        pack_subset(&sorted_refs[0..8], 0..20),
        pack_subset(&sorted_refs[8..16], 20..20),
    ];
    // `mb = 14`: MB0 gets `14` seqs & `17` table samples, MB1 gets `2` seqs & `3` table samples
    let mbs_14 = vec![
        pack_subset(&sorted_refs[0..14], 0..17),
        pack_subset(&sorted_refs[14..16], 17..20),
    ];
    let denoms = compute_v2_microbatches_global_denoms(std::slice::from_ref(&mb_single));
    assert_eq!(denoms.b_table_samples, 20.0);

    // Part A: Checkpointed vs Uncheckpointed all-200+-tensor autograd parity under `M-League` (`\Delta w != 0`)
    {
        let e_ckpt = TrainEngine::new(
            &init_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        let e_nockpt = TrainEngine::new(
            &init_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        e_ckpt.v2_zero_grad();
        let _ = e_ckpt.v2_accum_seq_microbatch_with_ckpt(
            &mbs_8[0],
            V2TrainMode::JointSl,
            V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
            0.0,
            1.0,
            0.35,
            true,
        );
        e_nockpt.v2_zero_grad();
        let _ = e_nockpt.v2_accum_seq_microbatch_with_ckpt(
            &mbs_8[0],
            V2TrainMode::JointSl,
            V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
            0.0,
            1.0,
            0.35,
            false,
        );
        let gc = e_ckpt.v2_export_grads();
        let gn = e_nockpt.v2_export_grads();
        assert!(
            gc.get("ftt.cond.fc1.weight")
                .unwrap()
                .data
                .iter()
                .any(|&v| v.abs() > 1e-6)
        );
        assert!(
            gc.get("ftt.q_oracle.cond.fc1.weight")
                .unwrap()
                .data
                .iter()
                .any(|&v| v.abs() > 1e-6)
        );
        for (tc, tn) in gc.tensors.iter().zip(gn.tensors.iter()) {
            let err = tc
                .data
                .iter()
                .zip(tn.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                err < 1e-5,
                "M-League checkpointed vs uncheckpointed grad mismatch on {}: {err}",
                tc.name
            );
        }
    }

    // Part B: Cross-microbatch (`mb=8`, `mb=14`, 2-engine `v2_add_grads_from`, single unsplit) parity `< 1e-5`
    // across all 4 `V2TrainMode`s (`JointSl`, `ActorOnly`, `CriticWithPubAux`, `CriticOnlyNoAux`)
    let eng_single = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();
    let eng_mb8 = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();
    let eng_mb14 = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();
    let eng_dp0 = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();
    let eng_dp1 = TrainEngine::new(
        &init_w,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        false,
    )
    .unwrap();

    for mode in [
        V2TrainMode::JointSl,
        V2TrainMode::ActorOnly,
        V2TrainMode::CriticWithPubAux,
        V2TrainMode::CriticOnlyNoAux,
    ] {
        eng_single.v2_zero_grad();
        let m_single = eng_single.v2_accum_seq_microbatch(&mb_single, mode, denoms, 1.0, 1.0, 0.25);

        eng_mb8.v2_zero_grad();
        let mut m_8 = V2TrainMetrics::default();
        for mb in &mbs_8 {
            m_8.add_assign_micro(
                &eng_mb8.v2_accum_seq_microbatch(mb, mode, denoms, 1.0, 1.0, 0.25),
            );
        }

        eng_mb14.v2_zero_grad();
        let mut m_14 = V2TrainMetrics::default();
        for mb in &mbs_14 {
            m_14.add_assign_micro(
                &eng_mb14.v2_accum_seq_microbatch(mb, mode, denoms, 1.0, 1.0, 0.25),
            );
        }

        eng_dp0.v2_zero_grad();
        eng_dp1.v2_sync_weights_from(&eng_dp0);
        eng_dp1.v2_zero_grad();
        let mut m_dp = eng_dp0.v2_accum_seq_microbatch(&mbs_8[0], mode, denoms, 1.0, 1.0, 0.25);
        m_dp.add_assign_micro(
            &eng_dp1.v2_accum_seq_microbatch(&mbs_8[1], mode, denoms, 1.0, 1.0, 0.25),
        );
        eng_dp0.v2_add_grads_from(&eng_dp1);

        for (lbl, m_other) in [("mb=8", m_8), ("mb=14", m_14), ("2-engine-dp", m_dp)] {
            assert!(
                (m_single.policy_loss - m_other.policy_loss).abs() < 1e-5,
                "{mode:?} {lbl} policy_loss mismatch: {} vs {}",
                m_single.policy_loss,
                m_other.policy_loss
            );
            assert!(
                (m_single.q_oracle_loss - m_other.q_oracle_loss).abs() < 1e-5,
                "{mode:?} {lbl} q_oracle_loss mismatch: {} vs {}",
                m_single.q_oracle_loss,
                m_other.q_oracle_loss
            );
            assert!(
                (m_single.pub_value_loss - m_other.pub_value_loss).abs() < 1e-5,
                "{mode:?} {lbl} pub_value_loss mismatch"
            );
            assert!(
                (m_single.table_value_loss - m_other.table_value_loss).abs() < 1e-5,
                "{mode:?} {lbl} table_value_loss mismatch: {} vs {}",
                m_single.table_value_loss,
                m_other.table_value_loss
            );
            assert!(
                (m_single.aux_loss - m_other.aux_loss).abs() < 1e-5,
                "{mode:?} {lbl} aux_loss mismatch"
            );
        }

        if mode == V2TrainMode::CriticOnlyNoAux {
            assert_eq!(m_single.policy_loss, 0.0);
            assert_eq!(m_single.pub_value_loss, 0.0);
            assert_eq!(m_single.aux_loss, 0.0);
        }

        let g_ref = eng_single.v2_export_grads();
        for (lbl, g_other) in [
            ("mb=8", eng_mb8.v2_export_grads()),
            ("mb=14", eng_mb14.v2_export_grads()),
            ("2-engine-dp", eng_dp0.v2_export_grads()),
        ] {
            for (tr, to) in g_ref.tensors.iter().zip(g_other.tensors.iter()) {
                if mode == V2TrainMode::CriticOnlyNoAux && JanriWeights::is_v2_actor_param(&tr.name)
                {
                    assert!(
                        to.data.iter().all(|&v| v == 0.0),
                        "CriticOnlyNoAux must completely skip 6-layer Actor forward/backward on {}",
                        tr.name
                    );
                }
                let err = tr
                    .data
                    .iter()
                    .zip(to.data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    err < 1e-5,
                    "{mode:?} {lbl} gradient mismatch on {}: {err}",
                    tr.name
                );
            }
        }
    }

    // Part B2: `JointSl` `100x` Critic Loss Scaling Decoupling Proof (`q_loss_coef = 100.0` vs `1.0`).
    // Because `Q_oracle` is independent and `step_v2_muon_adamw` Always clips `is_actor == true` and
    // `is_actor == false` independently (`max_grad_norm = 1.0`), amplifying Critic loss `100x` Must not
    // change any Actor weight update by even 1 ULP
    {
        let opt_dec = V2MuonAdamwConfig {
            max_grad_norm: 0.05, // force active gradient clipping on both groups
            ..V2MuonAdamwConfig::stage1_sl(1.5e-3)
        };
        let e_q1 = TrainEngine::new(
            &init_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        let e_q100 = TrainEngine::new(
            &init_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        e_q1.v2_zero_grad();
        let m_q1 = e_q1.v2_accum_seq_microbatch(
            &mbs_8[0],
            V2TrainMode::JointSl,
            V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
            0.0,
            1.0,
            0.25,
        );
        let s_q1 = e_q1.v2_step_muon_adamw(&opt_dec);

        e_q100.v2_zero_grad();
        let _ = e_q100.v2_accum_seq_microbatch(
            &mbs_8[0],
            V2TrainMode::JointSl,
            V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
            0.0,
            100.0, // 100x Critic loss
            0.25,
        );
        let s_q100 = e_q100.v2_step_muon_adamw(&opt_dec);
        let _ = m_q1;
        assert!(
            s_q100.critic_grad_norm > s_q1.critic_grad_norm * 8.0,
            "100x Critic loss must strongly amplify critic_grad_norm: {} vs {}",
            s_q100.critic_grad_norm,
            s_q1.critic_grad_norm
        );
        assert!(
            (s_q100.actor_grad_norm - s_q1.actor_grad_norm).abs() < 1e-6,
            "actor_grad_norm must be completely invariant to 100x Critic loss!"
        );
        let w_q1 = e_q1.export_weights();
        let w_q100 = e_q100.export_weights();
        for (t1, t100) in w_q1.tensors.iter().zip(w_q100.tensors.iter()) {
            if JanriWeights::is_v2_actor_param(&t1.name) {
                assert_eq!(
                    t1.data, t100.data,
                    "100x Critic loss altered Actor parameter {}!",
                    t1.name
                );
            }
        }
    }

    // Part C: Disk `save_step_checkpoint -> try_load_step_checkpoint -> step` &
    //         `save_rl_checkpoint -> try_load_rl_checkpoint -> step` bit-exact resume on CUDA
    let tmp = unique_test_dir("gate4_cuda_ckpt_and_16step_locks");
    {
        let sl_opt = V2MuonAdamwConfig::stage1_sl(1.5e-3);
        let e_cont = TrainEngine::new(
            &init_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            true,
            false,
        )
        .unwrap();
        e_cont.v2_zero_grad();
        let m1 = e_cont.v2_accum_seq_microbatch(
            &mbs_8[0],
            V2TrainMode::JointSl,
            V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
            0.0,
            1.0,
            0.35,
        );
        let _ = e_cont.v2_step_muon_adamw(&sl_opt);
        e_cont.v2_update_ema(1.0 / 11.0, true);

        let step_dir = tmp.join("step_ckpt");
        save_step_checkpoint(&step_dir, "v2-sl", &e_cont, None, 1, 1.0, m1, m1).unwrap();
        let loaded_step = try_load_step_checkpoint::<V2TrainMetrics>(&step_dir)
            .unwrap()
            .unwrap();
        let e_res_sl = TrainEngine::new(
            &loaded_step.master_weights,
            OptimGroupConfig::online_rl(),
            use_cuda,
            true,
            false,
        )
        .unwrap();
        e_res_sl
            .import_ema_weights(&loaded_step.ema_weights)
            .unwrap();
        e_res_sl
            .import_optimizer_state(&loaded_step.optim_state)
            .unwrap();

        let rl_dir = tmp.join("rl_ckpt");
        let dummy_anchor = std::sync::Arc::new(
            janri_nn::InferenceEngine::from_weights(init_w.strip_oracle_critic(), use_cuda, true)
                .unwrap(),
        );
        let dummy_league =
            janri_arena::OpponentLeague::new(2, janri_arena::SeatAssignmentConfig::default());
        let ema_now = e_cont.export_ema_weights();
        save_rl_checkpoint(
            &rl_dir,
            "v2-ftt-whole-table-vrpo",
            &e_cont,
            Some(&ema_now),
            &dummy_anchor,
            Some(&dummy_anchor),
            &dummy_league,
            1,
            16,
            16,
            0,
            0,
            true,
            false,
            1.0,
            &[],
            janri_nn::RlStepMetrics::default(),
            janri_nn::RlStepMetrics::default(),
        )
        .unwrap();
        let loaded_rl = try_load_rl_checkpoint(&rl_dir).unwrap().unwrap();
        let e_res_rl = TrainEngine::new(
            &loaded_rl.master_weights,
            OptimGroupConfig::online_rl(),
            use_cuda,
            true,
            false,
        )
        .unwrap();
        e_res_rl.import_ema_weights(&loaded_rl.ema_weights).unwrap();
        e_res_rl
            .import_optimizer_state(&loaded_rl.optim_state)
            .unwrap();

        for e in [&e_cont, &e_res_sl, &e_res_rl] {
            e.v2_zero_grad();
            let _ = e.v2_accum_seq_microbatch(
                &mbs_8[1],
                V2TrainMode::JointSl,
                V2GlobalDenoms::from_single_microbatch(&mbs_8[1]),
                0.0,
                1.0,
                0.35,
            );
            let _ = e.v2_step_muon_adamw(&sl_opt);
            e.v2_update_ema(0.990, true);
        }
        let w_c = e_cont.export_weights();
        let w_sl = e_res_sl.export_weights();
        let w_rl = e_res_rl.export_weights();
        let ema_c = e_cont.export_ema_weights();
        let ema_sl = e_res_sl.export_ema_weights();
        let ema_rl = e_res_rl.export_ema_weights();
        for i in 0..w_c.tensors.len() {
            assert_eq!(w_c.tensors[i].data, w_sl.tensors[i].data);
            assert_eq!(w_c.tensors[i].data, w_rl.tensors[i].data);
            assert_eq!(ema_c.tensors[i].data, ema_sl.tensors[i].data);
            assert_eq!(ema_c.tensors[i].data, ema_rl.tensors[i].data);
        }
    }

    // Part D: Outer `run_v2_vrpo` (`macro_steps = 16`) State-Lock Assertions.
    //   1) Stage B (`warmup_critic_epochs = 1, epochs = 1`): `new_ema_actor == old_ema_actor` (bit-identical);
    //   2) Stage C (`warmup_critic_epochs = 0, epochs = 1, macro_steps = 16`):
    //      - `last_pre_step1_q_oracle_hash == last_post_step1_q_oracle_hash` (100% bit-identical across 16 Actor macro-steps);
    //      - `last_macro_step1_clip_frac == 0.0` (exact zero-lag on-policy `\rho_t \equiv 1` on Macro-Step 1);
    //      - `(last_adv_std_norm - 1.0).abs() < 1e-5`;
    //      - `new_ema_actor == 0.990 * old_ema_actor + 0.010 * new_master_actor` (`< 1e-6`, proving single per-epoch EMA).
    {
        let init_p = tmp.join("init_v2.safetensors");
        init_w
            .save_safetensors(&init_p, SafetensorsDtype::F32, false)
            .unwrap();

        // Stage B check
        let sb_dir = tmp.join("stage_b");
        let sb_out = tmp.join("stage_b_out.safetensors");
        let rep_sb = run_v2_vrpo(&V2VrpoConfig {
            init_weights_path: Some(init_p.clone()),
            warmup_critic_epochs: 1,
            epochs: 1,
            games_per_epoch: 2,
            actor_macro_steps: 16,
            critic_macro_steps: 16,
            microbatch_kyokus: 4,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            ema_decay: 0.990,
            use_cuda,
            use_bf16: use_cuda,
            eval_interval: 0,
            checkpoint_interval: 1,
            save_dir: Some(sb_dir.clone()),
            output_path: sb_out,
            verify_epoch_state_locks: true,
            ..V2VrpoConfig::default()
        })
        .unwrap();
        assert_eq!(rep_sb.critic_warmup_epochs_run, 1);
        let sb_ema =
            JanriWeights::load_safetensors(&sb_dir.join("resume/ema.safetensors")).unwrap();
        for (t_old, t_new) in init_w.tensors.iter().zip(sb_ema.tensors.iter()) {
            if JanriWeights::is_v2_actor_param(&t_old.name) {
                assert_eq!(
                    t_old.data, t_new.data,
                    "Stage B warmup mutated Actor EMA parameter {}!",
                    t_old.name
                );
            }
        }

        // Stage C check (`macro_steps = 16`, `use_bf16 = false` so `old_log_probs == eval_log_probs` to FP32 precision -> `clip1 == 0.0`!)
        let sc_dir = tmp.join("stage_c");
        let sc_out = tmp.join("stage_c_out.safetensors");
        let decay = 0.990f32;
        let rep_sc = run_v2_vrpo(&V2VrpoConfig {
            init_weights_path: Some(init_p),
            warmup_critic_epochs: 0,
            epochs: 1,
            games_per_epoch: 2,
            actor_macro_steps: 16,
            critic_macro_steps: 16,
            microbatch_kyokus: 4,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            ema_decay: decay,
            use_cuda,
            use_bf16: false,
            eval_interval: 0,
            checkpoint_interval: 1,
            save_dir: Some(sc_dir.clone()),
            output_path: sc_out,
            verify_epoch_state_locks: true,
            ..V2VrpoConfig::default()
        })
        .unwrap();
        assert_eq!(rep_sc.vrpo_rl_epochs_run, 1);
        assert!(rep_sc.last_pre_step1_q_oracle_hash.is_some());
        assert_eq!(
            rep_sc.last_pre_step1_q_oracle_hash, rep_sc.last_post_step1_q_oracle_hash,
            "state lock failed: Q_oracle mutated during Step 1 Actor update!"
        );
        assert!(
            (rep_sc.last_adv_std_norm - 1.0).abs() < 1e-5,
            "standardized epoch advantage std must be 1.0, got {}",
            rep_sc.last_adv_std_norm
        );
        assert_eq!(
            rep_sc.last_macro_step1_clip_frac, 0.0,
            "Macro-Step 1 clip_frac must be strictly 0.00% under zero-lag on-policy sampling!"
        );

        let sc_master =
            JanriWeights::load_safetensors(&sc_dir.join("resume/master.safetensors")).unwrap();
        let sc_ema =
            JanriWeights::load_safetensors(&sc_dir.join("resume/ema.safetensors")).unwrap();
        let mut max_actor_move = 0.0f32;
        for ((t_old, t_mast), t_ema) in init_w
            .tensors
            .iter()
            .zip(sc_master.tensors.iter())
            .zip(sc_ema.tensors.iter())
        {
            if JanriWeights::is_v2_actor_param(&t_old.name) {
                for ((&v_old, &v_mast), &v_ema) in t_old
                    .data
                    .iter()
                    .zip(t_mast.data.iter())
                    .zip(t_ema.data.iter())
                {
                    max_actor_move = max_actor_move.max((v_mast - v_old).abs());
                    let expected_ema = decay * v_old + (1.0 - decay) * v_mast;
                    assert!(
                        (v_ema - expected_ema).abs() < 1e-6,
                        "per-epoch EMA lock violated on {} (step-compounded EMA?): got {v_ema} vs expected {expected_ema}",
                        t_old.name
                    );
                }
            }
        }
        assert!(
            max_actor_move > 1e-5,
            "Actor master weights must have moved during Stage C epoch 1 soft-start (got {max_actor_move})"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_critic_replay_disk_persistence_and_pfsp_v1_rejection() {
    use janri_arena::{
        OpponentLeague, RulesetMixConfig, SeatAssignmentConfig, V2SelfPlayConfig,
        run_v2_self_play_compact_hanchans_updating_league,
    };
    use janri_nn::InferenceEngine;
    use std::collections::VecDeque;
    use std::sync::Arc;

    let tmp = unique_test_dir("v2_critic_replay");

    // 1. Round-trip both 4-player and 3-player `V2CompactHanchanReplay` games through `critic_replay.bin`
    let mut cfg4 = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg4.has_oracle_critic = true;
    let w4 = JanriWeights::init(cfg4, 7070);
    let eng4 = Arc::new(InferenceEngine::new_pure_cpu(
        w4.clone().strip_oracle_critic(),
    ));
    let mut league4 = OpponentLeague::new(2, SeatAssignmentConfig::v2_vrpo());
    let (games4, _) = run_v2_self_play_compact_hanchans_updating_league(
        &eng4,
        Some(&mut league4),
        &V2SelfPlayConfig {
            num_games: 2,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            base_seed: 12345,
            ..V2SelfPlayConfig::default()
        },
    )
    .unwrap();

    let mut cfg3 = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg3.num_players = 3;
    cfg3.has_oracle_critic = true;
    let w3 = JanriWeights::init(cfg3, 8080);
    let eng3 = Arc::new(InferenceEngine::new_pure_cpu(w3.strip_oracle_critic()));
    let mut league3 = OpponentLeague::new(2, SeatAssignmentConfig::v2_vrpo());
    let (games3, _) = run_v2_self_play_compact_hanchans_updating_league(
        &eng3,
        Some(&mut league3),
        &V2SelfPlayConfig {
            num_games: 1,
            ruleset_mix: RulesetMixConfig::v2_sanma_multi_ruleset(),
            base_seed: 67890,
            ..V2SelfPlayConfig::default()
        },
    )
    .unwrap();

    let mut dq = VecDeque::new();
    for g in games4.into_iter().chain(games3) {
        dq.push_back(g);
    }
    assert_eq!(dq.len(), 3);

    // Missing file smoothly returns empty VecDeque
    let empty_loaded = try_load_v2_critic_replay(&tmp, 16).unwrap();
    assert!(empty_loaded.is_empty());

    save_v2_critic_replay_atomic(&tmp, &dq).unwrap();
    assert!(v2_critic_replay_path(&tmp).is_file());

    let loaded = try_load_v2_critic_replay(&tmp, 16).unwrap();
    assert_eq!(loaded.len(), dq.len());
    for (orig, rest) in dq.iter().zip(loaded.iter()) {
        assert_eq!(orig.as_ref(), rest.as_ref());
        let m0 = orig.materialize_table_kyoku(0, false, false);
        let m1 = rest.materialize_table_kyoku(0, false, false);
        assert_eq!(m0.ticks, m1.ticks);
        assert_eq!(
            m0.seat_kyokus[0].frames.len(),
            m1.seat_kyokus[0].frames.len()
        );
    }

    // Verify `max_games` truncation keeps the newest trajectories
    let truncated = try_load_v2_critic_replay(&tmp, 2).unwrap();
    assert_eq!(truncated.len(), 2);
    assert_eq!(truncated[0].as_ref(), dq[1].as_ref());
    assert_eq!(truncated[1].as_ref(), dq[2].as_ref());

    // 2. Reject `ModelGeneration::V1` `--examiner-weights` when PFSP league is active.
    let v1_path = tmp.join("v1_examiner.safetensors");
    let w_v1 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 99);
    w_v1.save_safetensors(&v1_path, janri_nn::SafetensorsDtype::F32, false)
        .unwrap();
    let v2_init_path = tmp.join("v2_init.safetensors");
    w4.save_safetensors(&v2_init_path, janri_nn::SafetensorsDtype::F32, false)
        .unwrap();

    let bad_cfg = V2VrpoConfig {
        init_weights_path: Some(v2_init_path),
        examiner_weights_path: Some(v1_path),
        output_path: tmp.join("out.safetensors"),
        save_dir: Some(tmp.join("ckpt")),
        epochs: 1,
        games_per_epoch: 1,
        seat_assignment: SeatAssignmentConfig::v2_rnad(),
        use_cuda: false,
        use_bf16: false,
        allow_pure_cpu_smoke: true,
        ..V2VrpoConfig::default()
    };
    let err = v2_vrpo::run_v2_vrpo(&bad_cfg).unwrap_err();
    assert!(
        err.to_string().contains("ModelGeneration::V2"),
        "expected explicit V2 generation rejection error, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_vrpo_multi_device_sharded_pipeline_cpu_parity() {
    let tmp = unique_test_dir("v2_vrpo_multi_device_parity");
    let dir_1 = tmp.join("run_1dev");
    let dir_2 = tmp.join("run_2dev");
    let out_1 = tmp.join("out_1dev.safetensors");
    let out_2 = tmp.join("out_2dev.safetensors");

    let base_cfg =
        |save_dir: PathBuf, out_p: PathBuf, devs: Vec<usize>, epochs: usize, resume: bool| {
            V2VrpoConfig {
                init_weights_path: None,
                warmup_critic_epochs: 1,
                t_stable: 1,
                tail_save_interval: 1,
                epochs,
                games_per_epoch: 2,
                max_concurrent_tables: 2,
                actor_macro_steps: 2,
                critic_macro_steps: 2,
                microbatch_kyokus: 1,
                ppo_epochs_per_rollout: 1,
                critic_passes: 1,
                critic_replay_games: 0,
                seat_assignment: janri_arena::SeatAssignmentConfig {
                    self_play_seat_prob: 0.5,
                    pfsp_power: 2.0,
                    min_learner_seats: 1,
                    examiner_floor_prob: 0.0,
                    active_cohort_size: 2,
                },
                league_snapshot_interval: 1,
                model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
                use_cuda: false,
                cuda_device: 0,
                cuda_devices: devs,
                use_bf16: false,
                allow_pure_cpu_smoke: true,
                seed: 909,
                eval_anchor_path: None,
                eval_interval: 3,
                eval_wall_sets: 1,
                eval_rulesets: vec![(
                    "tenhou-hanchan".to_string(),
                    RulesetConfig::tenhou_hanchan(),
                )],
                checkpoint_interval: 1,
                resume,
                save_dir: Some(save_dir),
                output_path: out_p,
                verify_epoch_state_locks: true,
                ..Default::default()
            }
        };

    let rep1 = run_v2_vrpo(&base_cfg(dir_1.clone(), out_1.clone(), vec![0], 3, false))
        .expect("1-device VRPO run failed");
    let rep2 = run_v2_vrpo(&base_cfg(
        dir_2.clone(),
        out_2.clone(),
        vec![0, 1],
        3,
        false,
    ))
    .expect("2-device sharded VRPO run failed");

    assert_eq!(rep1.total_games, rep2.total_games);
    assert_eq!(rep1.total_kyokus, rep2.total_kyokus);
    assert_eq!(rep1.total_optim_steps, rep2.total_optim_steps);
    let check_close = |name: &str, a: f32, b: f32| {
        assert!(
            a.is_finite() && b.is_finite() && (a - b).abs() < 1e-5,
            "{name} mismatch: 1-dev={a} vs 2-dev={b} (diff={})",
            (a - b).abs()
        );
    };
    check_close(
        "policy_loss",
        rep1.final_metrics.policy_loss,
        rep2.final_metrics.policy_loss,
    );
    check_close(
        "q_oracle_loss",
        rep1.final_metrics.q_oracle_loss,
        rep2.final_metrics.q_oracle_loss,
    );
    check_close(
        "pub_value_loss",
        rep1.final_metrics.pub_value_loss,
        rep2.final_metrics.pub_value_loss,
    );
    check_close(
        "table_value_loss",
        rep1.final_metrics.table_value_loss,
        rep2.final_metrics.table_value_loss,
    );
    check_close(
        "aux_loss",
        rep1.final_metrics.aux_loss,
        rep2.final_metrics.aux_loss,
    );
    check_close(
        "policy_entropy",
        rep1.final_metrics.policy_entropy,
        rep2.final_metrics.policy_entropy,
    );
    check_close(
        "grad_norm",
        rep1.final_metrics.grad_norm,
        rep2.final_metrics.grad_norm,
    );
    check_close(
        "critic_grad_norm",
        rep1.final_metrics.critic_grad_norm,
        rep2.final_metrics.critic_grad_norm,
    );

    let w1 = JanriWeights::load_safetensors(&out_1).unwrap();
    let w2 = JanriWeights::load_safetensors(&out_2).unwrap();
    let mut max_w_diff = 0.0f32;
    for (t1, t2) in w1.tensors.iter().zip(w2.tensors.iter()) {
        assert_eq!(t1.name, t2.name);
        for (&a, &b) in t1.data.iter().zip(t2.data.iter()) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }
    assert!(
        max_w_diff < 1e-5,
        "1-dev vs 2-dev final EMA weight max diff {max_w_diff} >= 1e-5"
    );

    // Resume 2-device run through epoch 4 to verify multi-device resume + secondary league cache
    let rep2_res = run_v2_vrpo(&base_cfg(dir_2, out_2, vec![0, 1], 4, true))
        .expect("2-device VRPO resume to epoch 4 failed");
    assert_eq!(rep2_res.epochs_completed, 4);
    assert_eq!(rep2_res.total_games, 8);
    assert!(rep2_res.final_metrics.policy_loss.is_finite());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(feature = "libtorch")]
#[test]
fn test_v2_vrpo_materialize_cache_and_double_buffer_bit_identity() {
    use crate::checkpoint::try_load_rl_checkpoint;
    use crate::shard::save_safetensors_atomic;
    use crate::v2_vrpo::{V2VrpoConfig, run_v2_vrpo};
    use janri_nn::SafetensorsDtype;

    let mut cfg = ModelConfig::v2_default();
    cfg.num_layers = 6;
    cfg.d_model = 64;
    cfg.cond_dim = 64;
    cfg.num_heads = 4;
    cfg.ftt_temporal_heads = 4;
    cfg.ftt_temporal_kv_heads = 2;
    cfg.ffn_dim = 128;
    cfg.oracle_layers = 6;
    cfg.oracle_dim = 64;
    cfg.oracle_heads = 4;
    cfg.oracle_temporal_heads = 4;
    cfg.oracle_temporal_kv_heads = 2;
    cfg.oracle_ffn_dim = 128;
    cfg.has_oracle_critic = true;

    let mut init_w = JanriWeights::init(cfg.clone(), 20261225);
    seed_nonzero_v5_readouts(&mut init_w, 20261226);
    assert_eq!(
        init_w.tensors.len(),
        311,
        "miniature 6+6 v3 model must have exactly 311 tensors"
    );

    let tmp_root = unique_test_dir("materialize_cache_parity");
    let init_path = tmp_root.join("init_311.safetensors");
    save_safetensors_atomic(&init_w, &init_path, SafetensorsDtype::F32, false).unwrap();

    let run_pair = |tag: &str, cache_max_games: usize| {
        let dir = tmp_root.join(tag);
        let save_dir = dir.join("ckpt");
        let out_path = dir.join("final.safetensors");
        let mut vrpo = V2VrpoConfig {
            init_weights_path: Some(init_path.clone()),
            warmup_critic_epochs: 1,
            epochs: 2,
            games_per_epoch: 2,
            max_concurrent_tables: 2,
            actor_macro_steps: 4,
            critic_macro_steps: 8,
            critic_passes: 2,
            critic_replay_games: 64,
            microbatch_kyokus: 2,
            model_config: cfg.clone(),
            use_cuda: false,
            use_bf16: false,
            allow_pure_cpu_smoke: false,
            seed: 20261225,
            eval_interval: 0,
            checkpoint_interval: 1,
            resume: false,
            save_dir: Some(save_dir.clone()),
            output_dtype: SafetensorsDtype::F32,
            strip_oracle_critic_on_output: false,
            output_path: out_path.clone(),
            verify_epoch_state_locks: true,
            materialize_cache_max_games: cache_max_games,
            max_uncheckpointed_bt: 480,
            ..V2VrpoConfig::default()
        };
        let rep2 = run_v2_vrpo(&vrpo).expect("Gate R4 epochs 1..=2");
        vrpo.resume = true;
        vrpo.epochs = 3;
        let rep3 = run_v2_vrpo(&vrpo).expect("Gate R4 resumed epoch 3");
        let ckpt = try_load_rl_checkpoint(&save_dir)
            .expect("load ckpt")
            .expect("ckpt exists");
        let final_w = JanriWeights::load_safetensors(&out_path).expect("load final weights");
        (rep2, rep3, ckpt, final_w)
    };

    let (rep2_a, rep3_a, ckpt_a, final_a) = run_pair("stream_0", 0);
    let (rep2_b, rep3_b, ckpt_b, final_b) = run_pair("cache_256", 256);

    let assert_metrics_eq =
        |tag: &str, a: &janri_nn::V2TrainMetrics, b: &janri_nn::V2TrainMetrics| {
            let pairs = [
                ("policy_loss", a.policy_loss, b.policy_loss),
                ("q_oracle_loss", a.q_oracle_loss, b.q_oracle_loss),
                ("pub_value_loss", a.pub_value_loss, b.pub_value_loss),
                ("table_value_loss", a.table_value_loss, b.table_value_loss),
                ("aux_loss", a.aux_loss, b.aux_loss),
                ("policy_entropy", a.policy_entropy, b.policy_entropy),
                ("clip_fraction", a.clip_fraction, b.clip_fraction),
                ("top1_acc", a.top1_acc, b.top1_acc),
                ("grad_norm", a.grad_norm, b.grad_norm),
                ("critic_grad_norm", a.critic_grad_norm, b.critic_grad_norm),
            ];
            for (name, va, vb) in pairs {
                assert_eq!(
                    va.to_bits(),
                    vb.to_bits(),
                    "[Gate R4] {tag} metric {name} mismatch: {va:.9e} vs {vb:.9e}"
                );
            }
        };

    let assert_reports_eq =
        |tag: &str, a: &crate::v2_vrpo::V2VrpoReport, b: &crate::v2_vrpo::V2VrpoReport| {
            assert_metrics_eq(
                &format!("{tag}.initial"),
                &a.initial_metrics,
                &b.initial_metrics,
            );
            assert_metrics_eq(&format!("{tag}.final"), &a.final_metrics, &b.final_metrics);
            assert_eq!(a.last_adv_std_raw.to_bits(), b.last_adv_std_raw.to_bits());
            assert_eq!(a.last_adv_std_norm.to_bits(), b.last_adv_std_norm.to_bits());
            assert_eq!(
                a.last_macro_step1_clip_frac.to_bits(),
                b.last_macro_step1_clip_frac.to_bits()
            );
            assert_eq!(
                a.last_macro_steps_2_to_m_clip_frac.to_bits(),
                b.last_macro_steps_2_to_m_clip_frac.to_bits()
            );
            assert_eq!(a.low_alpha_entropy.to_bits(), b.low_alpha_entropy.to_bits());
            assert_eq!(
                a.high_alpha_entropy.to_bits(),
                b.high_alpha_entropy.to_bits()
            );
            assert_eq!(
                a.last_pre_step1_q_oracle_hash,
                b.last_pre_step1_q_oracle_hash
            );
            assert_eq!(
                a.last_post_step1_q_oracle_hash,
                b.last_post_step1_q_oracle_hash
            );
        };

    assert_reports_eq("ep2", &rep2_a, &rep2_b);
    assert_reports_eq("ep3_resume", &rep3_a, &rep3_b);

    let max_weights_diff = |label: &str, a: &JanriWeights, b: &JanriWeights| -> f32 {
        assert_eq!(a.tensors.len(), 311, "{label}: expected 311 tensors (a)");
        assert_eq!(b.tensors.len(), 311, "{label}: expected 311 tensors (b)");
        let mut mx = 0.0f32;
        for (ta, tb) in a.tensors.iter().zip(b.tensors.iter()) {
            assert_eq!(ta.name, tb.name);
            assert_eq!(ta.shape, tb.shape);
            for (i, (&va, &vb)) in ta.data.iter().zip(tb.data.iter()).enumerate() {
                let d = (va - vb).abs();
                if d != 0.0 || va.to_bits() != vb.to_bits() {
                    panic!(
                        "[Gate R4] {label} tensor {}[{i}] bit mismatch: {va:.9e} vs {vb:.9e} (diff={d:.3e})",
                        ta.name
                    );
                }
                mx = mx.max(d);
            }
        }
        mx
    };

    let d_master = max_weights_diff(
        "master_weights",
        &ckpt_a.master_weights,
        &ckpt_b.master_weights,
    );
    let d_ema = max_weights_diff("ema_weights", &ckpt_a.ema_weights, &ckpt_b.ema_weights);
    let d_final = max_weights_diff("output_safetensors", &final_a, &final_b);
    let _ = std::fs::remove_dir_all(&tmp_root);

    eprintln!(
        "[Gate R4] 311 tensors (ep2 + resumed ep3): master_max_diff={d_master:.3e}, ema_max_diff={d_ema:.3e}, output_max_diff={d_final:.3e}, metrics_bit_exact=true"
    );
}

#[test]
fn test_v2_eval_alpha_persistence_anchor_isolation_soup_and_legacy_replay() {
    use crate::checkpoint::{
        try_load_rl_checkpoint, try_load_v2_critic_replay, v2_critic_replay_path,
    };
    use crate::v2_vrpo::{V2VrpoConfig, run_v2_vrpo};
    use janri_arena::RulesetMixConfig;

    // 1. Legacy ModelConfig JSON without `v2_eval_alpha` deserializes to 0.003.
    let mut cfg_val = serde_json::to_value(ModelConfig::v2_default()).unwrap();
    cfg_val.as_object_mut().unwrap().remove("v2_eval_alpha");
    let decoded_cfg: ModelConfig = serde_json::from_value(cfg_val).unwrap();
    assert!((decoded_cfg.v2_eval_alpha - V2_DEFAULT_EVAL_ALPHA).abs() < 1e-9);

    // 2. `average_soup` keeps bit-exact same-alpha values and uses geometric mean on mixed alphas.
    let mut w_a = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9201);
    let mut w_b = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9202);
    w_a.config.v2_eval_alpha = 0.0012;
    w_b.config.v2_eval_alpha = 0.0012;
    let soup_same = JanriWeights::average_soup(&[&w_a, &w_b]).unwrap();
    assert_eq!(
        soup_same.config.v2_eval_alpha.to_bits(),
        0.0012f32.to_bits()
    );

    w_a.config.v2_eval_alpha = 0.0010;
    w_b.config.v2_eval_alpha = 0.0040;
    let soup_mixed = JanriWeights::average_soup(&[&w_a, &w_b]).unwrap();
    assert!(
        (soup_mixed.config.v2_eval_alpha - 0.0020).abs() < 1e-6,
        "expected geometric mean 0.0020, got {}",
        soup_mixed.config.v2_eval_alpha
    );

    // 3. `run_v2_vrpo` sets interior `v2_eval_alpha = min(1.2 * alpha_min, alpha_max)` (`0.0012`)
    //    on live/EMA outputs while keeping fallback `t = 0` `eval_anchor` at `init_weights`'s `0.003`.
    let tmp_root = unique_test_dir("multi_alpha_eval_anchor_and_replay");
    let save_dir = tmp_root.join("run");
    let out_path = tmp_root.join("out.safetensors");
    let init_path = tmp_root.join("init.safetensors");
    let mut init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9203);
    init_w.config.v2_eval_alpha = 0.0030;
    init_w
        .save_safetensors(&init_path, janri_nn::SafetensorsDtype::F32, false)
        .unwrap();

    let cfg = V2VrpoConfig {
        init_weights_path: Some(init_path),
        warmup_critic_epochs: 0,
        t_stable: 4,
        epochs: 1,
        games_per_epoch: 1,
        max_concurrent_tables: 1,
        actor_macro_steps: 1,
        critic_macro_steps: 1,
        microbatch_kyokus: 4,
        critic_passes: 1,
        critic_replay_games: 0,
        alpha_min: 0.0010,
        alpha_max: 0.0030,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        use_cuda: false,
        use_bf16: false,
        allow_pure_cpu_smoke: true,
        eval_interval: 0,
        checkpoint_interval: 1,
        save_dir: Some(save_dir.clone()),
        output_path: out_path.clone(),
        ..V2VrpoConfig::default()
    };
    let _ = run_v2_vrpo(&cfg).expect("tiny multi-alpha run_v2_vrpo should succeed");
    let loaded_out = JanriWeights::load_safetensors(&out_path).unwrap();
    assert!(
        (loaded_out.config.v2_eval_alpha - 0.0012).abs() < 1e-7,
        "expected trained v2_eval_alpha=0.0012, got {}",
        loaded_out.config.v2_eval_alpha
    );
    let ckpt = try_load_rl_checkpoint(&save_dir).unwrap().unwrap();
    assert!((ckpt.master_weights.config.v2_eval_alpha - 0.0012).abs() < 1e-7);
    assert!((ckpt.ema_weights.config.v2_eval_alpha - 0.0012).abs() < 1e-7);
    let anchor = ckpt
        .eval_anchor_weights
        .expect("fallback eval_anchor must be persisted");
    assert!(
        (anchor.config.v2_eval_alpha - 0.0030).abs() < 1e-7,
        "fallback t=0 eval_anchor must retain original v2_eval_alpha=0.0030, got {}",
        anchor.config.v2_eval_alpha
    );

    // 4. `try_load_v2_critic_replay` smoothly ignores legacy `JV2CRPL2` and rejects garbage bytes.
    let replay_path = v2_critic_replay_path(&save_dir);
    std::fs::write(&replay_path, b"JV2CRPL2\x00\x00\x00\x00").unwrap();
    let empty = try_load_v2_critic_replay(&save_dir, 16).unwrap();
    assert!(empty.is_empty());

    std::fs::write(&replay_path, b"BADMAGIC\x00\x00\x00\x00").unwrap();
    assert!(try_load_v2_critic_replay(&save_dir, 16).is_err());

    let _ = std::fs::remove_dir_all(&tmp_root);
}
