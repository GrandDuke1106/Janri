use super::*;

#[test]
fn test_v2_ftt_s3_hard_equivariance_multi_step_ring_and_anti_spoiler() {
    let v2_w = make_nonzero_v2_test_weights(20261218);
    let engine = PureCpuEngine::new(v2_w);

    let h0 = HandCounts::from_tenhou_str("23450m67p234s112z").unwrap();
    let h1 = HandCounts::from_tenhou_str("123m2345p567s334z").unwrap();
    let h2 = HandCounts::from_tenhou_str("789m111p3456s556z").unwrap();
    let h3 = HandCounts::from_tenhou_str("456m789p789s2277z").unwrap();
    let mk_p = |hand: HandCounts| PlayerState {
        hand,
        ..Default::default()
    };

    // Construct a 4-frame multi-step kyoku sequence with negative scores, flush discards,
    // opponent history profiles, red-five claim decision, and non-default `alpha` + `RankWeights`
    let mut base_ks = KyokuState::new_from_stream(
        RulesetConfig::riichi_dev_openskill(),
        1, // South wind
        1, // South 2 (`kyoku_idx = 1`)
        2, // 2 honba
        1, // 1 kyotaku
        1, // oya = seat 1
        [-4200, 38500, 29100, 36600],
        Tile34(1), // 2m dora indicator
        [mk_p(h0), mk_p(h1), mk_p(h2), mk_p(h3)],
    );
    base_ks.live_remaining = 38;
    for s in 0..4 {
        base_ks.table_history[s] = janri_core::SeatGameHistory {
            rounds_played: 6,
            call_rounds: (s as u16) + 1,
            riichi_rounds: (3 - s as u16),
            win_rounds: (s as u16) % 3,
            deal_in_rounds: 1,
            ..Default::default()
        };
    }

    // Build 3 sequential states + 1 speculative probe frame
    let mut seq_states = Vec::new();
    // Frame 0: seat 0 SelfTurn with drawn 6p
    base_ks.players[0].hand.add(Tile34(9 + 5), false);
    base_ks.players[0].last_drawn = Some((Tile34(9 + 5), false));
    base_ks.phase = DecisionPhase::SelfTurn { actor: 0 };
    seq_states.push(base_ks.clone());

    // Frame 1: opponent 1 discards non-Manzu tiles (creating an S_3-equivariant Manzu flush cue)
    let mut ks1 = base_ks.clone();
    ks1.players[0].hand.remove(Tile34(29), false); // seat 0 discarded 3z
    ks1.players[0].last_drawn = None;
    for (turn_i, &d_t) in [9usize, 10, 18, 19, 27, 28].iter().enumerate() {
        ks1.players[1].discards.push(DiscardRecord {
            tile: Tile34(d_t as u8),
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: turn_i as u8,
            meld_count_at_discard: 0,
        });
        ks1.players[1].furiten.record_own_discard(Tile34(d_t as u8));
    }
    ks1.phase = DecisionPhase::Claim {
        discarder: 1,
        tile: Tile34(28),
        is_aka: false,
        is_kakan: false,
        is_ankan: false,
        is_kita: false,
    };
    seq_states.push(ks1.clone());

    // Frame 2: Kamicha (seat 3) discards red 5m (`Tile34(4)`), giving seat 0 rich Chi/Pass/Noop options.
    let mut ks2 = ks1.clone();
    ks2.players[3].discards.push(DiscardRecord {
        tile: Tile34(4),
        is_aka: true,
        tsumogiri: false,
        is_riichi_declare: true,
        was_called: false,
        turn_idx: 6,
        meld_count_at_discard: 0,
    });
    ks2.players[3].furiten.record_own_discard(Tile34(4));
    ks2.players[3].is_riichi = true;
    ks2.players[3].is_ippatsu = true;
    ks2.phase = DecisionPhase::Claim {
        discarder: 3,
        tile: Tile34(4),
        is_aka: true,
        is_kakan: false,
        is_ankan: false,
        is_kita: false,
    };
    seq_states.push(ks2.clone());

    // Frame 3 (via zero-copy `V2RingHistory::probe`!): seat 0 draws 8p (`Tile34(9 + 7)`)
    let mut ks3 = ks2.clone();
    ks3.players[0].hand.add(Tile34(9 + 7), false);
    ks3.players[0].last_drawn = Some((Tile34(9 + 7), false));
    ks3.phase = DecisionPhase::SelfTurn { actor: 0 };

    // Evaluate reference (identity permutation `[0, 1, 2]`)
    let alpha = 0.015f32;
    let rw = V2RewardCond::new(RankWeights::OPENSKILL, 0.0);
    let mut ring_ref = V2RingHistory::new(engine.config());
    let mut ref_outs = Vec::new();
    let mut ref_oras = Vec::new();
    for ks in &seq_states {
        let mask = ks.legal_v2_actions(0);
        let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, 0));
        let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);

        // Zero-sum & anti-spoiler invariant check on every step:
        // 1) `sum(v_dp[0..4]) == 0` & `[4_rel, 4_rank]` doubly-zero-sum + `col 4` seat-mean zero-sum
        assert!(out.v_dp[0..4].iter().sum::<f32>().abs() < 1e-5);
        let oq = out.oracle_q.as_ref().unwrap();
        for rel in 0..4 {
            assert!(oq.v_base[rel][0..4].iter().sum::<f32>().abs() < 1e-5);
        }
        for r in 0..5 {
            let col_sum: f32 = (0..4).map(|rel| oq.v_base[rel][r]).sum();
            assert!(col_sum.abs() < 1e-5);
        }
        for a in mask.iter() {
            let qa = &oq.q_actions[a.index()];
            for rel in 0..4 {
                assert!(qa[rel][0..4].iter().sum::<f32>().abs() < 1e-5);
            }
            for r in 0..5 {
                let col_sum: f32 = (0..4).map(|rel| qa[rel][r]).sum();
                assert!(col_sum.abs() < 1e-5);
            }
        }
        // 2) Exact uniform-legal-mean Dueling centering: `mean_{a in legal} Q(s, a)[rel][c] == V_base(s)[rel][c]`
        let legal_cnt = mask.count().max(1) as f32;
        for rel in 0..4 {
            for r in 0..5 {
                let expected_q: f32 = mask
                    .iter()
                    .map(|a| oq.q_actions[a.index()][rel][r])
                    .sum::<f32>()
                    / legal_cnt;
                assert!(
                    (expected_q - oq.v_base[rel][r]).abs() < 1e-5,
                    "Dueling Q_oracle uniform-mean expectation drift on [rel={rel}][c={r}]: {expected_q} vs {}",
                    oq.v_base[rel][r]
                );
            }
        }
        ref_oras.push(ora);
        ref_outs.push((mask, out));
    }
    let mask3_ref = ks3.legal_v2_actions(0);
    let obs3_ref = V2EntityObs::encode(&ks3, 0, rw, alpha, false);
    let ora3_ref = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3, 0));
    let mut probe_ref = ring_ref.probe();
    let out3_ref =
        engine.v2_probe_with_ring(&mut probe_ref, &obs3_ref, Some(&ora3_ref), mask3_ref, rw);
    assert_eq!(
        ring_ref.total_steps(),
        3,
        "probe must not mutate parent ring"
    );

    // Anti-wall-spoiler check: two `KyokuState`s with identical 4-seat hands/discards/dora
    // but completely different hidden `Wall`s (live draws, dead wall, unseen ura indicators)
    // Must produce 100% bit-identical `V2OracleObs` and `Q_oracle`.
    {
        let mut ks_wall_a = KyokuState::new_with_wall(
            RulesetConfig::riichi_dev_openskill(),
            1,
            1,
            2,
            1,
            ks3.scores,
            Wall::from_seed(10101, 0),
        );
        let mut ks_wall_b = KyokuState::new_with_wall(
            RulesetConfig::riichi_dev_openskill(),
            1,
            1,
            2,
            1,
            ks3.scores,
            Wall::from_seed(90909, 777),
        );
        for dst_ks in [&mut ks_wall_a, &mut ks_wall_b] {
            dst_ks.players = ks3.players.clone();
            dst_ks.dora_indicators = ks3.dora_indicators.clone();
            dst_ks.dora_indicator_aka_mask = ks3.dora_indicator_aka_mask;
            dst_ks.live_remaining = ks3.live_remaining;
            dst_ks.phase = ks3.phase;
        }
        let ora_wa = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_wall_a, 0));
        let ora_wb = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_wall_b, 0));
        assert_eq!(ora_wa.spatial, ora_wb.spatial);
        assert_eq!(ora_wa.global, ora_wb.global);
    }

    let tbl_ref = engine.forward_table_values(&[table_obs_of(&ks3, 0)], &[rw])[0];

    // Test all 6 permutations `\sigma \in S_3`.
    let all_s3_perms: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for perm in all_s3_perms {
        let mut ring_p = V2RingHistory::new(engine.config());
        for (step_idx, ks) in seq_states.iter().enumerate() {
            let ks_p = permute_kyoku_state_s3(ks, perm);
            let mask_p = ks_p.legal_v2_actions(0);
            assert_eq!(
                mask_p,
                ref_outs[step_idx].0.permute_suit(&perm),
                "V2LegalMask S_3 mismatch at step {step_idx} perm {perm:?}"
            );
            let obs_p = V2EntityObs::encode(&ks_p, 0, rw, alpha, false);
            let ora_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_p, 0));
            // Encoding-level exact S_3 equivariance check.
            assert_eq!(
                ora_p,
                permute_v2_oracle_obs_s3(&ref_oras[step_idx], perm),
                "V2OracleObs encoding S_3 mismatch at step {step_idx} perm {perm:?}"
            );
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
                    "S_3 violation on V2 policy_logits[{a}] step={step_idx} perm={perm:?}: diff={dl}"
                );
                assert!((perm_probs[a] - out_p.probs[a]).abs() < 1e-5);
                for rel in 0..4 {
                    for r in 0..4 {
                        let dq = (perm_q[a][rel][r] - oq_p.q_actions[a][rel][r]).abs();
                        assert!(
                            dq < 1e-5,
                            "S_3 violation on Q_oracle[{a}][{rel}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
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
            for c in 0..V2_ENDING_CLASSES {
                assert!((ref_out.ending_probs[c] - out_p.ending_probs[c]).abs() < 1e-5);
            }
            for opp in 0..3 {
                for t in 0..34 {
                    let pt = permute_tile34(t, perm);
                    assert!(
                        (ref_out.opp_wait_probs[opp][t] - out_p.opp_wait_probs[opp][pt]).abs()
                            < 1e-5
                    );
                    assert!(
                        (ref_out.opp_owns_probs[opp][t] - out_p.opp_owns_probs[opp][pt]).abs()
                            < 1e-5
                    );
                    assert!(
                        (ref_out.opp_danger_probs[opp][t] - out_p.opp_danger_probs[opp][pt]).abs()
                            < 1e-5
                    );
                }
            }
        }

        // Also verify S_3 equivariance on step 3 via `V2RingHistory::probe` AND `TableValueHead`.
        let ks3_p = permute_kyoku_state_s3(&ks3, perm);
        let mask3_p = ks3_p.legal_v2_actions(0);
        let obs3_p = V2EntityObs::encode(&ks3_p, 0, rw, alpha, false);
        let ora3_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3_p, 0));
        let mut probe_p = ring_p.probe();
        let out3_p = engine.v2_probe_with_ring(&mut probe_p, &obs3_p, Some(&ora3_p), mask3_p, rw);
        let perm_logits3 = permute_v2_action_array(&out3_ref.policy_logits, &perm);
        for a in 0..NUM_V2_ACTIONS {
            assert!((perm_logits3[a] - out3_p.policy_logits[a]).abs() < 1e-5);
        }
        let tbl_p = engine.forward_table_values(&[table_obs_of(&ks3_p, 0)], &[rw])[0];
        for r in 0..4 {
            assert!((tbl_ref[r] - tbl_p[r]).abs() < 1e-6);
        }
    }
}
