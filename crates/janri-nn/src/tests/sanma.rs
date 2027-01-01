use super::*;

#[test]
fn test_sanma_v2_ftt_s2_hard_equivariance_under_1e_5_and_4p_to_3p_transfer() {
    use janri_core::{V2Action, meld};
    use janri_obs::S2_SANMA_PERMUTATIONS;
    use janri_shanten::MeldKind;

    // 1. Legacy 4P ModelConfig JSON (without `"num_players"`) must default to `num_players == 4`
    let legacy_json = r#"{
        "generation":"V2","is_ftt_v2":true,"d_model":64,"num_layers":2,"num_heads":4,"ffn_dim":192,
        "cond_dim":16,"oracle_dim":32,"rms_eps":1e-6,"wait_pos_weight":6.0,"has_oracle_critic":true
    }"#;
    let parsed_legacy: ModelConfig = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed_legacy.num_players, 4);
    assert!(!parsed_legacy.is_sanma());

    // 2. Cross-mode `4P -> 3P` weight transfer (`adapt_4p_to_3p_sanma`):
    //    - Every tensor except `ftt.readout.global.{weight,bias}` and `ftt.q_oracle.a_global.{weight,bias}` is 100% bit-identical;
    //    - Row 2 (`682: KITA`) of `ftt.readout.global.weight` is zeroed and `bias[2] == +2.5`;
    //    - Rows `8..12` of `ftt.q_oracle.a_global.{weight,bias}` are zeroed;
    //    - Re-running `adapt_4p_to_3p_sanma()` on an already-3P checkpoint returns `Ok(false)` without clobbering trained weights
    let w_4p = make_nonzero_v2_test_weights(2026333);
    assert_eq!(w_4p.config.num_players, 4);
    let mut w_3p = w_4p.clone();
    assert!(w_3p.adapt_4p_to_3p_sanma().unwrap());
    assert_eq!(w_3p.config.num_players, 3);
    assert!(w_3p.config.is_sanma());

    let d = w_3p.config.d_model;
    let cd = w_3p.config.cond_dim;
    let mid_d = (d / 2).max(32);
    let od = w_3p.config.oracle_dim;
    let s4 = 3.5_f32.sqrt();
    let expected_b_disc = {
        let tb = w_4p.get("ftt.readout.tile.bias").unwrap();
        0.25 * (tb.data[0] + tb.data[1] + tb.data[2] + tb.data[3])
    };
    let expected_kita_bias = expected_b_disc + 2.5;
    for (t4, t3) in w_4p.tensors.iter().zip(w_3p.tensors.iter()) {
        assert_eq!(t4.name, t3.name);
        assert_eq!(
            t4.shape, t3.shape,
            "4P and 3P tensor shapes must be 100% isomorphic!"
        );
        match t3.name.as_str() {
            "ftt.embed.cell" | "ftt.q_oracle.embed.cell" => {
                let cols = t3.shape[1];
                let mut clones = std::collections::BTreeMap::new();
                clones.insert(1357usize, 1356usize);
                for src in [595usize, 604, 613, 622] {
                    for off in 1..=8 {
                        clones.insert(src + off, src);
                    }
                }
                assert_eq!(clones.len(), 33);
                for row in 0..t3.shape[0] {
                    let src_row = clones.get(&row).copied().unwrap_or(row);
                    assert_eq!(
                        &t3.data[row * cols..(row + 1) * cols],
                        &t4.data[src_row * cols..(src_row + 1) * cols],
                        "unexpected cell embedding row {row} in {}",
                        t3.name
                    );
                }
            }
            "ftt.readout.global.weight" => {
                assert_eq!(&t3.data[0..2 * d], &t4.data[0..2 * d]);
                assert!(t3.data[2 * d..3 * d].iter().all(|&v| v == 0.0));
                assert_eq!(&t3.data[3 * d..4 * d], &t4.data[3 * d..4 * d]);
            }
            "ftt.readout.global.bias" => {
                assert_eq!(t3.data[0], t4.data[0]);
                assert_eq!(t3.data[1], t4.data[1]);
                assert!((t3.data[2] - expected_kita_bias).abs() < 1e-6);
                assert_eq!(t3.data[3], t4.data[3]);
            }
            "ftt.q_oracle.a_global.weight" => {
                assert_eq!(&t3.data[0..40 * od], &t4.data[0..40 * od]);
                assert!(t3.data[40 * od..60 * od].iter().all(|&v| v == 0.0));
                assert_eq!(&t3.data[60 * od..80 * od], &t4.data[60 * od..80 * od]);
            }
            "ftt.q_oracle.a_global.bias" => {
                assert_eq!(&t3.data[0..40], &t4.data[0..40]);
                assert_eq!(&t3.data[40..60], &[0.0; 20]);
                assert_eq!(&t3.data[60..80], &t4.data[60..80]);
            }
            "ftt.embed.cont_reg.weight" | "ftt.q_oracle.embed.cont_reg.weight" => {
                let cols = t3.shape[1];
                for r in 0..t3.shape[0] {
                    for c in 0..cols {
                        if c < 9 || c == 15 {
                            assert_eq!(t3.data[r * cols + c], 0.0);
                        } else {
                            // `cols 9..15` (incl. `col 14` Multi-alpha) and `cols 16..24` (8 ruleset switches) preserved!
                            assert_eq!(t3.data[r * cols + c], t4.data[r * cols + c]);
                        }
                    }
                }
            }
            "ftt.embed.cont_reg.bias" | "ftt.q_oracle.embed.cont_reg.bias" => {
                let w_name = t3.name.replace(".bias", ".weight");
                let w4 = w_4p.get(&w_name).unwrap();
                let cols = w4.shape[1];
                for r in 0..t3.data.len() {
                    let row = &w4.data[r * cols..(r + 1) * cols];
                    let expected = t4.data[r]
                        + row[0] * (2.0 / s4)
                        + row[1] * (1.0 / s4)
                        + row[3] * (-3.0 / s4)
                        + row[15];
                    assert!((t3.data[r] - expected).abs() < 1e-5);
                }
            }
            "ftt.pub_value.fc1.weight" => {
                let feat_cols = 2 * d;
                let total_cols = feat_cols + cd;
                assert_eq!(t3.shape, vec![mid_d, total_cols]);
                for r in 0..mid_d {
                    let off = r * total_cols;
                    assert_eq!(
                        &t3.data[off..off + feat_cols],
                        &t4.data[off..off + feat_cols]
                    );
                    assert!(
                        t3.data[off + feat_cols..off + total_cols]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                }
            }
            "ftt.table_value.fc1.weight" => {
                let feat_cols = janri_obs::TABLE_OBS_DIM;
                let total_cols = feat_cols + cd;
                assert_eq!(t3.shape, vec![mid_d, total_cols]);
                for r in 0..mid_d {
                    let off = r * total_cols;
                    assert_eq!(
                        &t3.data[off..off + feat_cols],
                        &t4.data[off..off + feat_cols]
                    );
                    assert!(
                        t3.data[off + feat_cols..off + total_cols]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                }
            }
            "ftt.q_oracle.v_fc1.weight" => {
                let feat_cols = 2 * od;
                let total_cols = feat_cols + cd;
                assert_eq!(t3.shape, vec![od, total_cols]);
                for r in 0..od {
                    let off = r * total_cols;
                    assert_eq!(
                        &t3.data[off..off + feat_cols],
                        &t4.data[off..off + feat_cols]
                    );
                    assert!(
                        t3.data[off + feat_cols..off + total_cols]
                            .iter()
                            .all(|&v| v == 0.0)
                    );
                }
            }
            name if name.contains(".cond_gb.")
                || name.contains(".output_cond_gb.")
                || name.contains(".out_cond_gb.") =>
            {
                assert!(
                    t3.data.iter().all(|&v| v == 0.0),
                    "AdaRMSNorm(Δw) gate {} must be reset to zero on 4P->3P transfer",
                    t3.name
                );
            }
            _ => assert_eq!(
                t3.data, t4.data,
                "non-KITA tensor {} must be bit-identical",
                t3.name
            ),
        }
    }
    // Mutate KITA bias to 3.25 and verify second call is a no-op (`Ok(false)`).
    w_3p.get_mut("ftt.readout.global.bias").unwrap().data[2] = 3.25;
    assert!(!w_3p.adapt_4p_to_3p_sanma().unwrap());
    assert_eq!(w_3p.get("ftt.readout.global.bias").unwrap().data[2], 3.25);
    w_3p.get_mut("ftt.readout.global.bias").unwrap().data[2] = expected_kita_bias;
    // Re-populate non-zero `cond_gb` weights on the 3P model to exercise `AdaRMSNorm(Δw)` S_2 equivariance.
    for (t4, t3) in w_4p.tensors.iter().zip(w_3p.tensors.iter_mut()) {
        if t3.name.contains("cond_gb.") {
            t3.data.copy_from_slice(&t4.data);
        }
    }

    // 3. End-to-end `$S_2$` (`perm = [0, 2, 1]`, Manzu fixed, Pinzu <-> Souzu) hard equivariance (`< 1e-5`)
    //    across multi-step `V2RingHistory`, `V2RingProbe`, `684` actions (including `682: KITA` and Robbing Kita),
    //    `Q_oracle[684][4]`, `TableValueHead[4]`, and `AuxHidden`
    let engine = PureCpuEngine::new(w_3p);
    let mut p0 = PlayerState {
        hand: HandCounts::from_tenhou_str("19m23406p4567s114z").unwrap(),
        last_drawn: Some((Tile34(13), true)), // 5pr
        kita_count: 1,
        ..Default::default()
    };
    p0.kita_turns.push(0);
    let mut p1 = PlayerState {
        hand: HandCounts::from_tenhou_str("11m234567p23456s").unwrap(),
        is_riichi: true,
        ..Default::default()
    };
    p1.discards.push(DiscardRecord {
        tile: Tile34(18 + 3),
        is_aka: false,
        tsumogiri: true,
        is_riichi_declare: true,
        was_called: false,
        turn_idx: 1,
        meld_count_at_discard: 0,
    });
    p1.furiten.record_own_discard(Tile34(18 + 3));

    let mut p2 = PlayerState {
        hand: HandCounts::from_tenhou_str("1199p223355z").unwrap(),
        kita_count: 2,
        ..Default::default()
    };
    p2.kita_turns.push(0);
    p2.kita_turns.push(2);
    p2.melds
        .push(meld::make_meld(MeldKind::Pon, Tile34(9 + 7), 0, Some(0)));

    let mut ks0 = KyokuState::new_from_stream(
        RulesetConfig::tenhou_sanma_hanchan(),
        1, // South
        2, // South-3 All-Last
        2, // 2 honba
        1, // 1 kyotaku
        2, // oya = seat 2
        [48_500, -1_500, 57_000, 0],
        Tile34::W, // 3z indicator -> 4z is Dora
        [p0, p1, p2, PlayerState::default()],
    );
    ks0.global_turn_counter = 3;
    ks0.live_remaining = 38;
    ks0.phase = DecisionPhase::SelfTurn { actor: 0 };

    // Step 1: opponent 2 declares `Kita` (`is_kita: true` claim window for seat 0)
    let mut ks1 = ks0.clone();
    ks1.players[0].hand.remove(Tile34(0), false);
    ks1.players[0].last_drawn = None;
    ks1.phase = DecisionPhase::Claim {
        discarder: 2,
        tile: Tile34::N,
        is_aka: false,
        is_kakan: false,
        is_ankan: false,
        is_kita: true,
    };

    // Step 2 (via `V2RingHistory::probe`): seat 0 draws `8p`
    let mut ks2 = ks1.clone();
    ks2.players[0].hand.add(Tile34(9 + 7), false);
    ks2.players[0].last_drawn = Some((Tile34(9 + 7), false));
    ks2.phase = DecisionPhase::SelfTurn { actor: 0 };

    let rw = V2RewardCond::TENHOU_SANMA_ORIGIN;
    let alpha = 0.01f32;
    let mut ring_ref = V2RingHistory::new(engine.config());
    let mut ref_outs = Vec::new();
    for ks in [&ks0, &ks1] {
        let mask = ks.legal_v2_actions(0);
        let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, 0));
        let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);

        // Sanma active-[0..3] zero-sum and `rank = 3` / `rel = 3` strict 0.0 assertions (col 4 active)
        assert_eq!(
            out.v_dp[3], 0.0,
            "Sanma pub_value rank=3 must be strictly 0.0"
        );
        assert!(out.v_dp[0..3].iter().sum::<f32>().abs() < 1e-5);
        let oq = out.oracle_q.as_ref().unwrap();
        for rel in 0..3 {
            assert_eq!(oq.v_base[rel][3], 0.0);
            assert!(oq.v_base[rel][0..3].iter().sum::<f32>().abs() < 1e-5);
        }
        assert_eq!(
            oq.v_base[3], [0.0; 5],
            "Sanma dummy seat rel=3 must be strictly 0.0"
        );
        for r in [0usize, 1, 2, 4] {
            let col_sum: f32 = (0..3).map(|rel| oq.v_base[rel][r]).sum();
            assert!(col_sum.abs() < 1e-5);
        }
        for a in 0..NUM_V2_ACTIONS {
            assert_eq!(oq.q_actions[a][3], [0.0; 5]);
            for rel in 0..3 {
                assert_eq!(oq.q_actions[a][rel][3], 0.0);
            }
        }
        ref_outs.push((mask, out));
    }

    // Verify `ora_seat_proj(bias=false)` dummy seat `rel = 3` (`ora.global[48..72]`) strict zero leak.
    {
        let mask0 = ks0.legal_v2_actions(0);
        let obs0 = V2EntityObs::encode(&ks0, 0, rw, alpha, false);
        let mut ora_poison = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks0, 0));
        for g in &mut ora_poison.global[48..72] {
            *g = 999.0;
        }
        let mut ring_poison = V2RingHistory::new(engine.config());
        let out_poison = engine.v2_forward_with_ring(
            &mut ring_poison,
            &obs0,
            Some(&ora_poison),
            mask0,
            rw,
            true,
        );
        assert_eq!(
            out_poison.oracle_q.as_ref().unwrap().v_base,
            ref_outs[0].1.oracle_q.as_ref().unwrap().v_base,
            "Sanma dummy seat rel=3 leaked into Q_oracle!"
        );
    }

    // Verify `682: KITA` raw policy logit on Step 0 equals `mean(tile.bias[0..4]) + 2.5`.
    assert!(ref_outs[0].0.contains(V2Action::KITA));
    assert!(
        (ref_outs[0].1.policy_logits[V2Action::KITA.index()] - expected_kita_bias).abs() < 1e-5,
        "expected KITA initial logit == {expected_kita_bias} after 4P->3P transfer, got {}",
        ref_outs[0].1.policy_logits[V2Action::KITA.index()]
    );

    let mut probe_ref = ring_ref.probe();
    let mask2_ref = ks2.legal_v2_actions(0);
    let obs2_ref = V2EntityObs::encode(&ks2, 0, rw, alpha, false);
    let ora2_ref = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks2, 0));
    let out2_ref =
        engine.v2_probe_with_ring(&mut probe_ref, &obs2_ref, Some(&ora2_ref), mask2_ref, rw);
    let tbl_ref = engine.v2_forward_table_values(&[table_obs_of(&ks2, 0)], &[rw])[0];
    assert_eq!(
        tbl_ref[3], 0.0,
        "Sanma TableValueHead rank=3 must be strictly 0.0"
    );
    assert!(tbl_ref[0..3].iter().sum::<f32>().abs() < 1e-5);

    for perm in S2_SANMA_PERMUTATIONS {
        let mut ring_p = V2RingHistory::new(engine.config());
        for (step_idx, ks) in [&ks0, &ks1].iter().enumerate() {
            let ks_p = permute_kyoku_state_s3(ks, perm);
            let mask_p = ks_p.legal_v2_actions(0);
            assert_eq!(mask_p, ref_outs[step_idx].0.permute_suit(&perm));
            let obs_p = V2EntityObs::encode(&ks_p, 0, rw, alpha, false);
            let ora_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_p, 0));
            let out_p =
                engine.v2_forward_with_ring(&mut ring_p, &obs_p, Some(&ora_p), mask_p, rw, true);

            let (_, ref_out) = &ref_outs[step_idx];
            let perm_logits = permute_v2_action_array(&ref_out.policy_logits, &perm);
            let perm_probs = permute_v2_action_array(&ref_out.probs, &perm);
            let perm_q =
                permute_v2_action_array(&ref_out.oracle_q.as_ref().unwrap().q_actions, &perm);
            let oq_p = out_p.oracle_q.as_ref().unwrap();

            for a in 0..NUM_V2_ACTIONS {
                let dl = (perm_logits[a] - out_p.policy_logits[a]).abs();
                assert!(
                    dl < 1e-5,
                    "Sanma S_2 violation on policy_logits[{a}] step={step_idx} perm={perm:?}: diff={dl}"
                );
                assert!((perm_probs[a] - out_p.probs[a]).abs() < 1e-5);
                for rel in 0..4 {
                    for r in 0..4 {
                        let dq = (perm_q[a][rel][r] - oq_p.q_actions[a][rel][r]).abs();
                        assert!(
                            dq < 1e-5,
                            "Sanma S_2 violation on Q_oracle[{a}][{rel}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
                        );
                    }
                }
            }
            for r in 0..4 {
                assert!((ref_out.v_dp[r] - out_p.v_dp[r]).abs() < 1e-5);
                for rel in 0..4 {
                    assert!(
                        (ref_out.oracle_q.as_ref().unwrap().v_base[rel][r] - oq_p.v_base[rel][r])
                            .abs()
                            < 1e-5
                    );
                }
            }
            for opp in 0..3 {
                for t in 0..34 {
                    let pt = permute_tile34(t, perm);
                    assert!(
                        (ref_out.opp_wait_probs[opp][t] - out_p.opp_wait_probs[opp][pt]).abs()
                            < 1e-5
                    );
                }
            }
        }

        let ks2_p = permute_kyoku_state_s3(&ks2, perm);
        let mask2_p = ks2_p.legal_v2_actions(0);
        let obs2_p = V2EntityObs::encode(&ks2_p, 0, rw, alpha, false);
        let ora2_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks2_p, 0));
        let mut probe_p = ring_p.probe();
        let out2_p = engine.v2_probe_with_ring(&mut probe_p, &obs2_p, Some(&ora2_p), mask2_p, rw);
        let perm_logits2 = permute_v2_action_array(&out2_ref.policy_logits, &perm);
        for a in 0..NUM_V2_ACTIONS {
            assert!((perm_logits2[a] - out2_p.policy_logits[a]).abs() < 1e-5);
        }
        let tbl_p = engine.v2_forward_table_values(&[table_obs_of(&ks2_p, 0)], &[rw])[0];
        for r in 0..4 {
            assert!((tbl_ref[r] - tbl_p[r]).abs() < 1e-6);
        }
    }

    // Verify `adapt_4p_to_3p_sanma` zeroes all trained `AdaRMSNorm(Δw)` gates
    // (`*.cond_gb.*`, `*.output_cond_gb.*`, `*.out_cond_gb.*`) to prevent 2x OOD extrapolation.
    let mut w_4p_gates = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 777);
    let mut touched_gates = 0usize;
    for pt in &mut w_4p_gates.tensors {
        if pt.name.contains("cond_gb.") {
            pt.data.fill(0.42);
            touched_gates += 1;
        }
    }
    assert_eq!(touched_gates, 6);
    w_4p_gates.adapt_4p_to_3p_sanma().unwrap();
    for pt in &w_4p_gates.tensors {
        if pt.name.contains("cond_gb.") {
            assert!(
                pt.data.iter().all(|&x| x == 0.0),
                "adapt_4p_to_3p_sanma left non-zero AdaRMSNorm gate in '{}'",
                pt.name
            );
        }
    }
}

#[test]
fn test_sanma_spatial_ghost_isolation_s2_equivariance_and_aux_dead_slot_zeroing() {
    use janri_core::{GameState, RulesetConfig, V2Action, V2DecodedAction};
    use janri_obs::{
        V2_ORACLE_SPATIAL_CHANNELS, V2OracleHandsView, permute_tile34, permute_v2_oracle_obs_s3,
    };

    let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg.num_players = 3;
    cfg.has_oracle_critic = true;
    let weights = JanriWeights::init(cfg, 2_026_122_304);

    let gs = GameState::new(RulesetConfig::tenhou_sanma_hanchan(), 4242);
    let mask = gs.kyoku.legal_v2_actions(0);
    let clean_obs = V2EntityObs::encode(
        &gs.kyoku,
        0,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        false,
    );
    let clean_ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));

    // Poison all 8 dead ghost entities in 3P Sanma: `1..=7` (`2m..8m`) AND `37` (dummy 4th seat).
    let mut poisoned_obs = clean_obs;
    for dead_ent in [1usize, 2, 3, 4, 5, 6, 7, 37] {
        poisoned_obs.cont[dead_ent] = [999.0f32; 24];
        poisoned_obs.cells[dead_ent][0] = 0;
    }
    let mut poisoned_ora = clean_ora.clone();
    for dead_tile in 1..=7usize {
        for ch in 0..V2_ORACLE_SPATIAL_CHANNELS {
            poisoned_ora.spatial[ch * 34 + dead_tile] = 777.0;
        }
    }

    // 1. PureCpuEngine: exact 0-ULP ghost-column isolation + `< 1e-5` `$S_2$` equivariance
    let cpu_eng = InferenceEngine::new_pure_cpu(weights.clone());
    let mut r_clean = cpu_eng.v2_new_ring();
    let mut r_poison = cpu_eng.v2_new_ring();
    let out_clean = cpu_eng.v2_forward_with_ring(
        &mut r_clean,
        &clean_obs,
        Some(&clean_ora),
        mask,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        true,
    );
    let out_poison = cpu_eng.v2_forward_with_ring(
        &mut r_poison,
        &poisoned_obs,
        Some(&poisoned_ora),
        mask,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        true,
    );
    for act in mask.iter() {
        let ai = act.index();
        assert_eq!(
            out_clean.policy_logits[ai].to_bits(),
            out_poison.policy_logits[ai].to_bits(),
            "Sanma ghost entities leaked into PureCpu Actor logit at legal action {ai}"
        );
        let qa_c = out_clean.oracle_q.as_ref().unwrap().q_actions[ai];
        let qa_p = out_poison.oracle_q.as_ref().unwrap().q_actions[ai];
        for (row_c, row_p) in qa_c.iter().take(3).zip(qa_p.iter().take(3)) {
            for (&vc, &vp) in row_c.iter().take(3).zip(row_p.iter().take(3)) {
                assert_eq!(
                    vc.to_bits(),
                    vp.to_bits(),
                    "Sanma ghost entities leaked into PureCpu Q_oracle at action {ai}"
                );
            }
        }
    }
    assert_eq!(out_clean.v_dp, out_poison.v_dp);
    let rp = out_clean.rank_probabilities_for_players(3);
    assert_eq!(rp[3], 0.0);
    assert!((rp[0] + rp[1] + rp[2] - 1.0).abs() < 1e-6);

    // Verify `$S_2$` Pinzu <-> Souzu (`[0, 2, 1]`) equivariance under the new Sanma spatial mask.
    let perm = [0usize, 2, 1];
    let mut perm_obs = clean_obs;
    for t in 0..27 {
        let dst = permute_tile34(t, perm);
        perm_obs.cells[dst] = clean_obs.cells[t];
        perm_obs.cont[dst] = clean_obs.cont[t];
    }
    let perm_ora = permute_v2_oracle_obs_s3(&clean_ora, perm);
    let mut perm_mask = janri_core::V2LegalMask::EMPTY;
    for act in mask.iter() {
        let mapped = match act.decode().unwrap() {
            V2DecodedAction::Tile { tile, family } => {
                let t_idx = tile.index();
                let nt = if t_idx < 27 {
                    janri_shanten::Tile34(permute_tile34(t_idx, perm) as u8)
                } else {
                    tile
                };
                V2Action::from_tile_family(nt, family)
            }
            _ => act,
        };
        perm_mask.set(mapped);
    }
    let mut r_perm = cpu_eng.v2_new_ring();
    let out_perm = cpu_eng.v2_forward_with_ring(
        &mut r_perm,
        &perm_obs,
        Some(&perm_ora),
        perm_mask,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        true,
    );
    for act in mask.iter() {
        let mapped = match act.decode().unwrap() {
            V2DecodedAction::Tile { tile, family } => {
                let t_idx = tile.index();
                let nt = if t_idx < 27 {
                    janri_shanten::Tile34(permute_tile34(t_idx, perm) as u8)
                } else {
                    tile
                };
                V2Action::from_tile_family(nt, family)
            }
            _ => act,
        };
        assert!(
            (out_clean.policy_logits[act.index()] - out_perm.policy_logits[mapped.index()]).abs()
                < 1e-5,
            "Sanma S2 equivariance broken at {act:?}"
        );
    }

    // 2. TorchEngine (CUDA FP32 if available, else CPU): verify both `RingHistory` AND sequence `v2_eval_sequences_no_grad`
    #[cfg(feature = "libtorch")]
    {
        let use_cuda = TorchEngine::cuda_is_available();
        let torch_infer = InferenceEngine::from_weights(weights.clone(), use_cuda, false).unwrap();
        let mut tr_c = torch_infer.v2_new_ring();
        let mut tr_p = torch_infer.v2_new_ring();
        let to_c = torch_infer.v2_forward_with_ring(
            &mut tr_c,
            &clean_obs,
            Some(&clean_ora),
            mask,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        let to_p = torch_infer.v2_forward_with_ring(
            &mut tr_p,
            &poisoned_obs,
            Some(&poisoned_ora),
            mask,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        for act in mask.iter() {
            let ai = act.index();
            assert!(
                (to_c.policy_logits[ai] - to_p.policy_logits[ai]).abs() < 1e-5
                    && (to_c.policy_logits[ai] - out_clean.policy_logits[ai]).abs() < 1e-4,
                "Sanma ghost entities leaked into LibTorch RingHistory at action {ai}"
            );
        }

        let tr_seq = TrainEngine::new(
            &weights,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        let seq_c = tr_seq.v2_eval_sequences_no_grad(&pack_single_frame_eval_mb(
            &clean_obs,
            &clean_ora,
            mask,
            V2_DEFAULT_EVAL_ALPHA,
        ));
        let seq_p = tr_seq.v2_eval_sequences_no_grad(&pack_single_frame_eval_mb(
            &poisoned_obs,
            &poisoned_ora,
            mask,
            V2_DEFAULT_EVAL_ALPHA,
        ));
        assert!(
            (seq_c.exec_log_probs[0] - seq_p.exec_log_probs[0]).abs() < 1e-5,
            "Sanma ghost entities leaked into LibTorch sequence path"
        );
        for (&qc, &qp) in seq_c.q_exec.iter().zip(seq_p.q_exec.iter()).take(16) {
            assert!(
                (qc - qp).abs() < 1e-5,
                "Sanma ghost entities leaked into LibTorch Q_oracle sequence path"
            );
        }
    }

    // 3. `AuxHidden` probabilities on dead slots (`opp == 2` and `2m..8m`) must be strictly `0.0`
    //    on both `PureCpuEngine` and `InferenceEngine` (`libtorch`).
    let mut w_aux = make_nonzero_v2_test_weights(20270001);
    assert!(w_aux.adapt_4p_to_3p_sanma().unwrap());
    let gs_aux = GameState::new(RulesetConfig::tenhou_sanma_hanchan(), 123);
    let obs_aux = V2EntityObs::encode(
        &gs_aux.kyoku,
        0,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        0.003,
        false,
    );
    let ora_aux = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs_aux.kyoku, 0));
    let mask_aux = gs_aux.kyoku.legal_v2_actions(0);

    let aux_cpu = PureCpuEngine::new(w_aux.clone());
    let mut aux_ring = V2RingHistory::new(&w_aux.config);
    let aux_out = aux_cpu.v2_forward_with_ring(
        &mut aux_ring,
        &obs_aux,
        Some(&ora_aux),
        mask_aux,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        true,
    );
    for opp in 0..3 {
        for t in 0..34 {
            if opp == 2 || (1..=7).contains(&t) {
                assert_eq!(aux_out.opp_wait_probs[opp][t], 0.0);
                assert_eq!(aux_out.opp_owns_probs[opp][t], 0.0);
                assert_eq!(aux_out.opp_danger_probs[opp][t], 0.0);
            }
        }
    }

    #[cfg(feature = "libtorch")]
    {
        let torch_eng =
            InferenceEngine::from_weights_on_device(w_aux.clone(), false, 0, false).unwrap();
        let tout = torch_eng.v2_pool_forward_batch(
            &[0],
            true,
            &[obs_aux],
            Some(&[ora_aux]),
            &[mask_aux],
            &[V2RewardCond::TENHOU_SANMA_ORIGIN],
        );
        for opp in 0..3 {
            for t in 0..34 {
                if opp == 2 || (1..=7).contains(&t) {
                    assert_eq!(tout[0].opp_wait_probs[opp][t], 0.0);
                    assert_eq!(tout[0].opp_owns_probs[opp][t], 0.0);
                    assert_eq!(tout[0].opp_danger_probs[opp][t], 0.0);
                }
            }
        }
        torch_eng.v2_pool_clear();
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn test_sanma_aux_and_q_oracle_a_l2_zero_grad_on_inactive_slots() {
    use janri_core::{GameState, RulesetConfig, V2RewardCond};
    use janri_obs::{V2EntityObs, V2OracleHandsView, V2OracleObs};

    let use_cuda = TorchEngine::cuda_is_available();

    // 1. 3-player Sanma `AuxHidden` loss & gradients must strictly mask out
    //    dummy `opp == 2` (`rel = 3`) and absent `2m..8m` (`tiles 1..=7`).
    let mut cfg_3p = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg_3p.num_players = 3;
    let w_aux = JanriWeights::init(cfg_3p, 95_301);
    let tr_clean =
        TrainEngine::new(&w_aux, OptimGroupConfig::online_rl(), use_cuda, false, true).unwrap();
    let tr_poisoned =
        TrainEngine::new(&w_aux, OptimGroupConfig::online_rl(), use_cuda, false, true).unwrap();

    let mut rules_3p = RulesetConfig::tenhou_sanma_hanchan();
    rules_3p.num_players = 3;
    let g_aux = GameState::new(rules_3p, 3_333);
    let obs_aux = V2EntityObs::encode(
        &g_aux.kyoku,
        0,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        V2_DEFAULT_EVAL_ALPHA,
        false,
    );
    let ora_aux = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&g_aux.kyoku, 0));
    let mask_aux = g_aux.kyoku.legal_v2_actions(0);
    let act_aux = mask_aux.first_action().unwrap();
    let c6_aux = V2RewardCond::TENHOU_SANMA_ORIGIN.cond_in6(3).to_vec();

    let make_aux_mb = |poison_sanma_dead: bool| -> V2SeqTrainMicroBatch {
        let mut mb = pack_single_frame_train_mb(
            &obs_aux,
            &ora_aux,
            mask_aux,
            act_aux,
            c6_aux.clone(),
            vec![0.5, 0.0, -0.5, 0.0, 0.25],
            V2_DEFAULT_EVAL_ALPHA,
        );
        mb.target_g20 = vec![
            0.5, 0.0, -0.5, 0.0, 0.25, -0.25, 0.25, 0.0, 0.0, -0.1, -0.25, -0.25, 0.5, 0.0, -0.15,
            0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        mb.aux_wait_targets[0] = 1.0; // 1m on opp 0 (valid)
        mb.aux_own_targets[34 + 8] = 1.0; // 9m on opp 1 (valid)
        if poison_sanma_dead {
            for opp in 0..3 {
                for t in 0..34 {
                    if opp == 2 || (1..=7).contains(&t) {
                        mb.aux_wait_targets[opp * 34 + t] = 1.0;
                        mb.aux_own_targets[opp * 34 + t] = 1.0;
                        mb.aux_danger_targets[opp * 34 + t] = 1.0;
                    }
                }
            }
        }
        mb
    };

    let den = V2GlobalDenoms {
        w_active: 1.0,
        n_valid_critic: 1.0,
        n_valid_pub_aux: 1.0,
        b_table_samples: 1.0,
    };
    let mb_clean = make_aux_mb(false);
    let mb_poison = make_aux_mb(true);

    let ev_c = tr_clean.v2_eval_seq_sl_no_grad(&mb_clean, den, false);
    let ev_p = tr_poisoned.v2_eval_seq_sl_no_grad(&mb_poison, den, false);
    assert!(
        (ev_c.aux_loss - ev_p.aux_loss).abs() < 1e-6,
        "Sanma dead tiles / opp2 leaked into eval aux_loss: clean={} vs poisoned={}",
        ev_c.aux_loss,
        ev_p.aux_loss
    );

    tr_clean.v2_zero_grad();
    tr_poisoned.v2_zero_grad();
    let ac_c =
        tr_clean.v2_accum_seq_microbatch(&mb_clean, V2TrainMode::JointSl, den, 0.0, 1.0, 1.0);
    let ac_p =
        tr_poisoned.v2_accum_seq_microbatch(&mb_poison, V2TrainMode::JointSl, den, 0.0, 1.0, 1.0);
    assert!((ac_c.aux_loss - ac_p.aux_loss).abs() < 1e-6);

    let aux_opt_cfg = V2MuonAdamwConfig::vrpo_critic_only(4e-3);
    let _ = tr_clean.v2_step_muon_adamw(&aux_opt_cfg);
    let _ = tr_poisoned.v2_step_muon_adamw(&aux_opt_cfg);
    let wc_after = tr_clean.export_weights();
    let wp_after = tr_poisoned.export_weights();
    for (tc, tp) in wc_after.tensors.iter().zip(wp_after.tensors.iter()) {
        for (&vc, &vp) in tc.data.iter().zip(tp.data.iter()) {
            assert!(
                (vc - vp).abs() < 1e-7,
                "Sanma dead tiles / opp2 leaked into backward gradients of tensor {}",
                tc.name
            );
        }
    }

    // 2. 3-player Sanma `Q_oracle` `a_l2` mask must strictly block gradients on `Chi` families
    //    (`14..20`) and prevent inactive `2m..8m` query rows from leaking into `ftt.q_oracle.*`.
    let mut w_3p = JanriWeights::init(ModelConfig::tiny_sanma_smoke(), 20270002);
    let od = w_3p.config.oracle_dim;
    w_3p.get_mut("ftt.q_oracle.a_tile.weight")
        .unwrap()
        .data
        .fill(0.1);
    w_3p.get_mut("ftt.q_oracle.a_tile.bias")
        .unwrap()
        .data
        .fill(0.1);
    let before_aw = w_3p.get("ftt.q_oracle.a_tile.weight").unwrap().data.clone();
    let before_ab = w_3p.get("ftt.q_oracle.a_tile.bias").unwrap().data.clone();

    let trainer =
        TrainEngine::new_on_device(&w_3p, OptimGroupConfig::online_rl(), false, 0, false, false)
            .unwrap();
    let gs = GameState::new(RulesetConfig::tenhou_sanma_hanchan(), 456);
    let obs = V2EntityObs::encode(
        &gs.kyoku,
        0,
        V2RewardCond::TENHOU_SANMA_ORIGIN,
        0.003,
        false,
    );
    let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
    let mask = gs.kyoku.legal_v2_actions(0);
    let act = mask.first_action().unwrap();
    let c6 = V2RewardCond::TENHOU_SANMA_ORIGIN.cond_in6(3).to_vec();
    let mut mb = pack_single_frame_train_mb(
        &obs,
        &ora,
        mask,
        act,
        c6,
        vec![0.5, 0.0, -0.5, 0.0, 0.0],
        0.003,
    );
    mb.old_log_probs = vec![-1.0];
    mb.old_probs = vec![0.0; NUM_V2_ACTIONS];
    mb.tilde_q_adv684 = vec![0.0; NUM_V2_ACTIONS];
    mb.tilde_residuals = vec![0.0];
    mb.beh_corrs = vec![0.0];
    let denoms = V2GlobalDenoms::from_single_microbatch(&mb);
    let step_cfg = V2MuonAdamwConfig {
        muon_lr: 0.0,
        muon_critic_lr: 1e-2,
        muon_momentum: 0.95,
        adamw_actor_lr: 0.0,
        adamw_critic_lr: 1e-2,
        actor_weight_decay: 0.0,
        critic_weight_decay: 0.0,
        max_grad_norm: 10.0,
    };
    trainer.v2_zero_grad();
    let _ =
        trainer.v2_accum_seq_microbatch(&mb, V2TrainMode::CriticWithPubAux, denoms, 1.0, 1.0, 0.0);
    let _ = trainer.v2_step_muon_adamw(&step_cfg);
    let after = trainer.export_weights();
    let after_aw = &after.get("ftt.q_oracle.a_tile.weight").unwrap().data;
    let after_ab = &after.get("ftt.q_oracle.a_tile.bias").unwrap().data;
    for fam in 14..20usize {
        let r0 = fam * 20;
        let r1 = (fam + 1) * 20;
        assert_eq!(
            &after_aw[r0 * od..r1 * od],
            &before_aw[r0 * od..r1 * od],
            "Sanma Chi family {fam} received unexpected a_l2 gradient in Q_oracle!"
        );
        assert_eq!(
            &after_ab[r0..r1],
            &before_ab[r0..r1],
            "Sanma Chi family {fam} bias received unexpected a_l2 gradient in Q_oracle!"
        );
    }

    // Also poison `obs.cont[1..=7]` (`2m..8m` inactive query rows) with `50.0` and verify
    // every `ftt.q_oracle.*` tensor after 1 step matches `after` (`< 1e-7`).
    let mut obs_poison = obs;
    for t in 1..=7 {
        obs_poison.cont[t] = [50.0; 24];
    }
    let mut mb_poison_q = mb;
    let (_pc, pcont) = flatten_v2_obs(&obs_poison);
    mb_poison_q.cont_f32 = pcont;
    let trainer_poison =
        TrainEngine::new_on_device(&w_3p, OptimGroupConfig::online_rl(), false, 0, false, false)
            .unwrap();
    trainer_poison.v2_zero_grad();
    let _ = trainer_poison.v2_accum_seq_microbatch(
        &mb_poison_q,
        V2TrainMode::CriticWithPubAux,
        denoms,
        1.0,
        1.0,
        0.0,
    );
    let _ = trainer_poison.v2_step_muon_adamw(&step_cfg);
    let after_poison = trainer_poison.export_weights();
    for (ta, tp) in after.tensors.iter().zip(after_poison.tensors.iter()) {
        if ta.name.starts_with("ftt.q_oracle.") {
            let max_d = ta
                .data
                .iter()
                .zip(tp.data.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_d < 1e-7,
                "poisoned 2m..8m query rows leaked into {} (max_diff={max_d})",
                ta.name
            );
        }
    }
}
