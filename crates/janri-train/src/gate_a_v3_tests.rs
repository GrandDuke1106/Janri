//! Mathematical invariant and zero-OOD verification tests for `Janri v2-Apex` (`v2_arch_version = 3`).
//!
//! No tolerances are relaxed anywhere in this module. Every test prints its exact
//! measured error / calibration numbers to stderr when run with `--nocapture`.

#![allow(
    clippy::field_reassign_with_default,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

use crate::v2_shard::{permute_v2_action_s3, permute_v2_legal_mask_s3};
#[cfg(feature = "libtorch")]
use crate::v2_vrpo::hash_v2_non_actor_tensors;
use janri_arena::compute_terminal_v5;
#[cfg(feature = "libtorch")]
use janri_arena::sha256_hex;
use janri_core::{
    GameState, KyokuState, NUM_V2_ACTIONS, PlayerState, RulesetConfig, V2Action, V2LegalMask,
    V2RewardCond, V2TableStepper,
};
#[cfg(feature = "libtorch")]
use janri_nn::V2MuonAdamwConfig;
use janri_nn::{
    InferenceEngine, JanriWeights, ModelConfig, ModelGeneration, OptimGroupConfig, ParamTensor,
    PureCpuEngine, PureCpuSmokeTrainer, TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2_LEGACY_CONT_DIM,
    V2GlobalDenoms, V2RingHistory, V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMode,
    V3_CELL_CLONE_PAIRS, V3_CELL_ZERO_IDS,
};
use janri_obs::{
    NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs, V2OracleHandsView, V2OracleObs,
    encode_table_obs, permute_v2_entity_obs, permute_v2_oracle_obs_s3,
    suit_permutations_for_players,
};
use janri_shanten::{HandCounts, Tile34};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use std::collections::BTreeSet;
use std::path::PathBuf;

const REAL_V2_SL_CKPT_REL: &str =
    "../../checkpoints/openbayes_v2_backup/janri_v2_sl_ckpt/v2_sl_best.safetensors";

fn real_v2_sl_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(REAL_V2_SL_CKPT_REL)
}

#[cfg(feature = "libtorch")]
fn hash_v2_actor_tensors(weights: &JanriWeights) -> String {
    let mut raw_bytes: Vec<u8> = Vec::with_capacity(1024 * 1024);
    for pt in &weights.tensors {
        if !JanriWeights::is_v2_actor_param(&pt.name) {
            continue;
        }
        raw_bytes.extend_from_slice(pt.name.as_bytes());
        raw_bytes.push(0);
        for &d in &pt.shape {
            raw_bytes.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &v in &pt.data {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    sha256_hex(&raw_bytes)
}

/// Build an exact un-upgraded zero-padded shape bridge around a raw `v2_arch_version = 2`
/// checkpoint (`310` tensors -> `311` tensors) with zero bias absorption, zero cell cloning,
/// zero column clearing, and zero random re-init.
/// At `cond_in = [0; 6]` and `obs_v2.cont[38][8] = sqrt(3.5)`, every output of `PureCpuEngine`
/// on this bridge equals the original pre-upgrade `v2` forward pass bit-for-bit.
fn raw_v2_to_shape_bridge(raw: &JanriWeights) -> JanriWeights {
    assert_eq!(raw.config.v2_arch_version, 2);
    let mut out = raw.clone();
    out.config.v2_arch_version = 3;

    let d = out.config.d_model;
    let cd = out.config.cond_dim;
    let od = out.config.oracle_dim;
    let mid_d = (d / 2).max(32);

    // 1. Zero-pad `cont_{tile,seat,reg}.weight` from [rows, 16] -> [rows, 24] without modifying 0..16.
    for pfx in ["ftt.embed", "ftt.q_oracle.embed"] {
        for sub in ["cont_tile", "cont_seat", "cont_reg"] {
            let wn = format!("{pfx}.{sub}.weight");
            let wt = out.get_mut(&wn).unwrap();
            let rows = wt.shape[0];
            assert_eq!(wt.shape, vec![rows, V2_LEGACY_CONT_DIM]);
            let mut nw = vec![0.0f32; rows * V2_CONT_DIM];
            for r in 0..rows {
                nw[r * V2_CONT_DIM..r * V2_CONT_DIM + V2_LEGACY_CONT_DIM].copy_from_slice(
                    &wt.data[r * V2_LEGACY_CONT_DIM..(r + 1) * V2_LEGACY_CONT_DIM],
                );
            }
            wt.shape = vec![rows, V2_CONT_DIM];
            wt.data = nw;
        }
    }

    // 2. Zero-pad `cond.fc1.weight` [cd, 5] -> [cd, 6] and clone padded Actor cond into `critic_cond`.
    let mut actor_cond_padded = Vec::new();
    for wn in ["ftt.cond.fc1.weight", "ftt.q_oracle.cond.fc1.weight"] {
        let wt = out.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![cd, 5]);
        let mut nw = vec![0.0f32; cd * 6];
        for r in 0..cd {
            nw[r * 6..r * 6 + 5].copy_from_slice(&wt.data[r * 5..(r + 1) * 5]);
        }
        wt.shape = vec![cd, 6];
        wt.data = nw.clone();
        if wn == "ftt.cond.fc1.weight" {
            actor_cond_padded = nw;
        }
    }
    let pos = out
        .tensors
        .iter()
        .position(|t| t.name == "ftt.cond.fc1.weight")
        .unwrap();
    out.tensors.insert(
        pos + 1,
        ParamTensor {
            name: "ftt.critic_cond.fc1.weight".to_string(),
            shape: vec![cd, 6],
            data: actor_cond_padded,
        },
    );
    let mut out = JanriWeights::from_tensors(out.config, out.tensors).unwrap();

    // 3. Zero-pad readout heads' 5th value channel (row 4).
    let pad_4_to_5 = |w: &mut JanriWeights, wn: &str, bn: &str, cols: usize| {
        let wt = w.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![4, cols]);
        let mut nw = vec![0.0f32; 5 * cols];
        nw[..4 * cols].copy_from_slice(&wt.data);
        wt.shape = vec![5, cols];
        wt.data = nw;

        let bt = w.get_mut(bn).unwrap();
        assert_eq!(bt.shape, vec![4]);
        bt.shape = vec![5];
        bt.data.push(0.0);
    };
    pad_4_to_5(
        &mut out,
        "ftt.pub_value.fc2.weight",
        "ftt.pub_value.fc2.bias",
        mid_d,
    );
    pad_4_to_5(
        &mut out,
        "ftt.table_value.fc3.weight",
        "ftt.table_value.fc3.bias",
        mid_d,
    );
    pad_4_to_5(
        &mut out,
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.v_fc2.bias",
        od,
    );

    let pad_a_4_to_5 = |w: &mut JanriWeights, wn: &str, bn: &str, actions: usize| {
        let wt = w.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![actions * 16, od]);
        let mut nw = vec![0.0f32; actions * 20 * od];
        for a in 0..actions {
            for rel in 0..4 {
                for r in 0..4 {
                    let src_row = a * 16 + rel * 4 + r;
                    let dst_row = a * 20 + rel * 5 + r;
                    nw[dst_row * od..(dst_row + 1) * od]
                        .copy_from_slice(&wt.data[src_row * od..(src_row + 1) * od]);
                }
            }
        }
        wt.shape = vec![actions * 20, od];
        wt.data = nw;

        let bt = w.get_mut(bn).unwrap();
        assert_eq!(bt.shape, vec![actions * 16]);
        let mut nb = vec![0.0f32; actions * 20];
        for a in 0..actions {
            for rel in 0..4 {
                for r in 0..4 {
                    nb[a * 20 + rel * 5 + r] = bt.data[a * 16 + rel * 4 + r];
                }
            }
        }
        bt.shape = vec![actions * 20];
        bt.data = nb;
    };
    pad_a_4_to_5(
        &mut out,
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_tile.bias",
        20,
    );
    pad_a_4_to_5(
        &mut out,
        "ftt.q_oracle.a_global.weight",
        "ftt.q_oracle.a_global.bias",
        4,
    );

    out
}

/// Generate `count` valid random frames (mix of 14-tile discard & 13-tile claim/passive frames).
fn sample_frames(
    rules: RulesetConfig,
    cond: V2RewardCond,
    count: usize,
    seed: u64,
) -> Vec<(V2EntityObs, V2OracleObs, V2LegalMask, [f32; TABLE_OBS_DIM])> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let p_cnt = rules.active_players();
    let mut out = Vec::with_capacity(count);
    let mut game_idx = 0u64;
    while out.len() < count {
        let mut gs = GameState::new(rules, seed.wrapping_add(game_idx * 997));
        game_idx += 1;
        let tbl_obs = encode_table_obs(
            &rules,
            gs.kyoku.round_wind,
            gs.kyoku.kyoku_idx,
            gs.kyoku.honba,
            gs.kyoku.kyotaku,
            gs.kyoku.scores,
            gs.kyoku.oya,
        );
        let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
        for _step in 0..48 {
            if out.len() >= count || gs.kyoku.outcome.is_some() {
                break;
            }
            let mut pending: Vec<(u8, V2LegalMask)> = Vec::new();
            for s in 0..p_cnt {
                if stepper.has_pending_v2_frame(s as u8) {
                    let mask = stepper.pending_v2_legal_mask(&gs.kyoku, s as u8);
                    if !mask.is_empty() {
                        pending.push((s as u8, mask));
                    }
                }
            }
            if pending.is_empty() {
                break;
            }
            // Submit passive `NOOP_ONLY` seats before the acting seat (required by `V2TableStepper`).
            pending.sort_by_key(|(_, m)| if m.is_noop_only() { 0u8 } else { 1u8 });
            let mut progressed = false;
            for (s, mask) in pending {
                let acts: Vec<V2Action> = mask.iter().collect();
                if out.len() < count {
                    let obs = V2EntityObs::encode(&gs.kyoku, s, cond, V2_DEFAULT_EVAL_ALPHA, false);
                    let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, s));
                    out.push((obs, ora, mask, tbl_obs));
                }
                let chosen = acts[rng.random_range(0..acts.len())];
                stepper.submit_v2_action(&mut gs.kyoku, s, chosen);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
    }
    out
}

/// Build one 14-tile discard frame & one 13-tile claim frame with non-zero Matagi/Ura-suji (`tc[16..19]`),
/// tedashi proximity (`tc[19..22]`), and reversal tiers (`tc[22..24]`).
fn build_rich_s3_frames(
    rules: RulesetConfig,
    suit_perm: [usize; 3],
) -> (
    (V2EntityObs, V2OracleObs, V2LegalMask),
    (V2EntityObs, V2OracleObs, V2LegalMask),
) {
    let pt = |t: Tile34| Tile34(janri_obs::permute_tile34(t.index(), suit_perm) as u8);
    let ph = |h: &HandCounts| -> HandCounts {
        let mut out = HandCounts::default();
        for t in 0..34 {
            out.counts[janri_obs::permute_tile34(t, suit_perm)] = h.counts[t];
        }
        for s in 0..3 {
            out.aka[suit_perm[s]] = h.aka[s];
        }
        out
    };
    let make_discard_frame = |is_14: bool| -> (V2EntityObs, V2OracleObs, V2LegalMask) {
        let mut p0 = PlayerState::default();
        let h0 = if is_14 {
            HandCounts::from_tenhou_str("23456m234p234s11z0m").unwrap()
        } else {
            HandCounts::from_tenhou_str("23456m234p234s11z").unwrap()
        };
        p0.hand = ph(&h0);
        if is_14 {
            p0.last_drawn = Some((pt(Tile34(4)), true));
        }

        let mut p1 = PlayerState::default();
        p1.hand = ph(&HandCounts::from_tenhou_str("123456789m1234p").unwrap());
        p1.is_riichi = true;
        p1.reach_declared = true;
        p1.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(3)), // 4m tedashi before riichi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });
        p1.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(5)), // 6m riichi declaration tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: true,
            was_called: false,
            turn_idx: 1,
            meld_count_at_discard: 0,
        });

        let mut p2 = PlayerState::default();
        p2.hand = ph(&HandCounts::from_tenhou_str("123456789p1234s").unwrap());
        p2.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(13)), // 5p tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });

        let mut p3 = PlayerState::default();
        p3.hand = ph(&HandCounts::from_tenhou_str("1m123456789s123z").unwrap());
        p3.last_drawn = Some((pt(Tile34(0)), false));
        p3.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(21)), // 4s tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });

        let mut ks = KyokuState::new_from_stream(
            rules,
            1, // South
            3, // South 4
            0,
            1,
            0,
            [18_000, 32_000, 26_000, 23_000],
            pt(Tile34(27)),
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 36;
        ks.dora_indicators = vec![pt(Tile34(1))].into();
        if !is_14 {
            ks.execute_discard_without_auto_resolve(3, pt(Tile34(0)), false, false, Some(true));
        }
        let cond = V2RewardCond::from_rules(&rules);
        let obs = V2EntityObs::encode(&ks, 0, cond, V2_DEFAULT_EVAL_ALPHA, false);
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks, 0));
        let mut mask = ks.legal_v2_actions(0);
        if mask.is_empty() {
            // Ensure a valid 13-tile claim mask even if no yaku call exists on 1m
            mask.set(V2Action::PASS);
            mask.set(V2Action::from_tile_family(
                pt(Tile34(1)),
                janri_core::V2TileFamily::ChiLow,
            ));
        }
        (obs, ora, mask)
    };
    (make_discard_frame(true), make_discard_frame(false))
}

/// Perturb newly-added `row 4` value weights to non-zero values so col-4 equivariance,
/// Sanma masking, and `PureCpu` vs `LibTorch` parity are all exercised non-trivially.
fn seed_nonzero_v5_readouts(w: &mut JanriWeights, seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let od = w.config.oracle_dim;
    let mid_d = (w.config.d_model / 2).max(32);
    for (wn, cols) in [
        ("ftt.pub_value.fc2.weight", mid_d),
        ("ftt.table_value.fc3.weight", mid_d),
        ("ftt.q_oracle.v_fc2.weight", od),
    ] {
        if let Some(t) = w.get_mut(wn) {
            for c in 0..cols {
                t.data[4 * cols + c] = rng.random_range(-0.08..0.08);
            }
        }
    }
    for (bn, len) in [
        ("ftt.pub_value.fc2.bias", 5usize),
        ("ftt.table_value.fc3.bias", 5usize),
        ("ftt.q_oracle.v_fc2.bias", 5usize),
    ] {
        if let Some(t) = w.get_mut(bn)
            && len == 5
        {
            t.data[4] = rng.random_range(-0.15..0.15);
        }
    }
    for (wn, actions) in [
        ("ftt.q_oracle.a_tile.weight", 20usize),
        ("ftt.q_oracle.a_global.weight", 4usize),
    ] {
        if let Some(t) = w.get_mut(wn) {
            for a in 0..actions {
                for rel in 0..4 {
                    let row = a * 20 + rel * 5 + 4;
                    for c in 0..od {
                        t.data[row * od + c] = rng.random_range(-0.05..0.05);
                    }
                }
            }
        }
    }
    for (bn, actions) in [
        ("ftt.q_oracle.a_tile.bias", 20usize),
        ("ftt.q_oracle.a_global.bias", 4usize),
    ] {
        if let Some(t) = w.get_mut(bn) {
            for a in 0..actions {
                for rel in 0..4 {
                    t.data[a * 20 + rel * 5 + 4] = rng.random_range(-0.10..0.10);
                }
            }
        }
    }
}

#[test]
fn gate_a_1_tenhou_ep0_identity_lock() {
    let path = real_v2_sl_path();
    if !path.is_file() {
        eprintln!(
            "[gate_a_1] skipping real SL checkpoint upgrade lock (file absent in checkout: {})",
            path.display()
        );
        return;
    }

    let raw_v2 = JanriWeights::load_safetensors_raw_no_upgrade(&path).unwrap();
    assert_eq!(raw_v2.config.v2_arch_version, 2);
    assert_eq!(raw_v2.tensors.len(), 310);

    let upgraded_v3 = JanriWeights::load_safetensors(&path).unwrap();
    assert_eq!(upgraded_v3.config.v2_arch_version, 3);
    assert_eq!(upgraded_v3.tensors.len(), 311);
    let total_params: usize = upgraded_v3.tensors.iter().map(|t| t.data.len()).sum();
    assert_eq!(total_params, 69_914_616);

    let stripped_v3 = upgraded_v3.strip_oracle_critic();
    assert_eq!(stripped_v3.tensors.len(), 198);
    let stripped_params: usize = stripped_v3.tensors.iter().map(|t| t.data.len()).sum();
    assert_eq!(stripped_params, 48_167_795);

    let bridge_v2 = raw_v2_to_shape_bridge(&raw_v2);
    let eng_v2 = PureCpuEngine::new(bridge_v2);
    let eng_v3 = PureCpuEngine::new(upgraded_v3);

    let cond = V2RewardCond::TENHOU_ORIGIN;
    let frames = sample_frames(RulesetConfig::tenhou_hanchan(), cond, 64, 20261225);

    let mut max_logit_err = 0.0f32;
    let mut max_pub_v_err = 0.0f32;
    let mut max_tbl_v_err = 0.0f32;
    let mut max_q_v_err = 0.0f32;
    let mut max_q_a_err = 0.0f32;
    let mut max_q_pair_err = 0.0f32;
    let mut max_col4_abs = 0.0f32;

    let mut ring_v2 = V2RingHistory::new(&eng_v2.weights.config);
    let mut ring_v3 = V2RingHistory::new(&eng_v3.weights.config);

    for (fi, (obs, ora, mask, tbl_obs)) in frames.iter().enumerate() {
        // Restore legacy v2 `rc[8] = sqrt(3.5)` for the un-upgraded bridge; v3 sees `rc[8] = 0.0`.
        let mut obs_v2 = *obs;
        obs_v2.cont[38][8] = 3.5_f32.sqrt();
        // Reset ring periodically so both discard & opening frames are covered cleanly
        if fi % 8 == 0 {
            ring_v2.reset();
            ring_v3.reset();
        }
        let o2 = eng_v2.v2_forward_with_ring(&mut ring_v2, &obs_v2, Some(ora), *mask, cond, true);
        let o3 = eng_v3.v2_forward_with_ring(&mut ring_v3, obs, Some(ora), *mask, cond, true);

        let legal: Vec<usize> = mask.iter().map(|a| a.index()).collect();
        for &ai in &legal {
            max_logit_err = max_logit_err.max((o2.policy_logits[ai] - o3.policy_logits[ai]).abs());
        }
        for r in 0..4 {
            max_pub_v_err = max_pub_v_err.max((o2.v_dp[r] - o3.v_dp[r]).abs());
        }
        max_col4_abs = max_col4_abs.max(o3.v_dp[4].abs());

        let t2 = eng_v2.v2_forward_table_values(&[*tbl_obs], &[cond])[0];
        let t3 = eng_v3.v2_forward_table_values(&[*tbl_obs], &[cond])[0];
        for r in 0..4 {
            max_tbl_v_err = max_tbl_v_err.max((t2[r] - t3[r]).abs());
        }
        max_col4_abs = max_col4_abs.max(t3[4].abs());

        let q2 = o2.oracle_q.as_ref().unwrap();
        let q3 = o3.oracle_q.as_ref().unwrap();
        for rel in 0..4 {
            for r in 0..4 {
                max_q_v_err = max_q_v_err.max((q2.v_base[rel][r] - q3.v_base[rel][r]).abs());
            }
            max_col4_abs = max_col4_abs.max(q3.v_base[rel][4].abs());
            for &ai in &legal {
                for r in 0..4 {
                    let a2 = q2.q_actions[ai][rel][r] - q2.v_base[rel][r];
                    let a3 = q3.q_actions[ai][rel][r] - q3.v_base[rel][r];
                    max_q_a_err = max_q_a_err.max((a2 - a3).abs());
                }
                max_col4_abs = max_col4_abs.max(q3.q_actions[ai][rel][4].abs());
            }
            if legal.len() >= 2 {
                let a1 = legal[0];
                let a2 = legal[legal.len() - 1];
                for r in 0..4 {
                    let d2 = q2.q_actions[a1][rel][r] - q2.q_actions[a2][rel][r];
                    let d3 = q3.q_actions[a1][rel][r] - q3.q_actions[a2][rel][r];
                    max_q_pair_err = max_q_pair_err.max((d2 - d3).abs());
                }
            }
        }
    }

    eprintln!(
        "[Gate A ①] Tenhou ep0 identity (64 frames): max_logit={max_logit_err:.3e}, max_pub_v={max_pub_v_err:.3e}, max_tbl_v={max_tbl_v_err:.3e}, max_q_v={max_q_v_err:.3e}, max_q_a={max_q_a_err:.3e}, max_q_pair={max_q_pair_err:.3e}, max_col4={max_col4_abs:.3e}"
    );
    assert!(max_logit_err < 1e-5, "logit err {max_logit_err}");
    assert!(max_pub_v_err < 1e-5, "pub_v err {max_pub_v_err}");
    assert!(max_tbl_v_err < 1e-5, "tbl_v err {max_tbl_v_err}");
    assert!(max_q_v_err < 1e-5, "q_v err {max_q_v_err}");
    assert!(max_q_a_err < 1e-5, "q_a err {max_q_a_err}");
    assert!(max_q_pair_err < 1e-5, "q_pair err {max_q_pair_err}");
    assert_eq!(max_col4_abs, 0.0, "col 4 must be exact 0.0 on upgrade");
}

#[test]
fn gate_a_2_plus_100_untouched_slice_poisoning_zero_sensitivity_lock() {
    // Structural sanity check on static closed tables.
    assert_eq!(V3_CELL_CLONE_PAIRS.len(), 87);
    assert_eq!(V3_CELL_ZERO_IDS.len(), 69);
    let dst_set: BTreeSet<usize> = V3_CELL_CLONE_PAIRS.iter().map(|&(d, _)| d).collect();
    let src_set: BTreeSet<usize> = V3_CELL_CLONE_PAIRS.iter().map(|&(_, s)| s).collect();
    let zero_set: BTreeSet<usize> = V3_CELL_ZERO_IDS.iter().copied().collect();
    assert_eq!(dst_set.len(), 87, "duplicate dst in V3_CELL_CLONE_PAIRS");
    assert_eq!(zero_set.len(), 69, "duplicate id in V3_CELL_ZERO_IDS");
    assert!(dst_set.is_disjoint(&zero_set), "dst and zero sets overlap");
    assert!(dst_set.is_disjoint(&src_set), "chain override: src in dst");
    for forbidden in [595usize, 604, 613, 622] {
        assert!(
            !dst_set.contains(&forbidden) && !zero_set.contains(&forbidden),
            "4P active cat-0 token {forbidden} must NEVER be overwritten!"
        );
    }

    let path = real_v2_sl_path();
    if !path.is_file() {
        eprintln!(
            "[gate_a_2] static closed tables verified; skipping real SL checkpoint poisoning check (file absent in checkout: {})",
            path.display()
        );
        return;
    }
    let mut clean = JanriWeights::load_safetensors_raw_no_upgrade(&path).unwrap();
    let mut poison = clean.clone();

    // Inject `+100.0` into every untouched slice to verify zero sensitivity on upgrade.
    for pfx in ["ftt.embed", "ftt.q_oracle.embed"] {
        {
            let cr = poison.get_mut(&format!("{pfx}.cont_reg.weight")).unwrap();
            let rows = cr.shape[0];
            for r in 0..rows {
                for col in [2usize, 4, 5, 6, 7, 14] {
                    cr.data[r * V2_LEGACY_CONT_DIM + col] += 100.0;
                }
            }
        }
        {
            let cs = poison.get_mut(&format!("{pfx}.cont_seat.weight")).unwrap();
            let rows = cs.shape[0];
            for r in 0..rows {
                cs.data[r * V2_LEGACY_CONT_DIM + 3] += 100.0;
            }
        }
        {
            let cell = poison.get_mut(&format!("{pfx}.cell")).unwrap();
            let cols = cell.shape[1];
            for &id in dst_set.iter().chain(zero_set.iter()) {
                for c in 0..cols {
                    cell.data[id * cols + c] += 100.0;
                }
            }
        }
    }
    let cd = poison.config.cond_dim;
    let d_model = poison.config.d_model;
    let oracle_dim = poison.config.oracle_dim;
    {
        let tv = poison.get_mut("ftt.table_value.fc1.weight").unwrap();
        let rows = tv.shape[0];
        let cols = tv.shape[1];
        for r in 0..rows {
            tv.data[r * cols + 41] += 100.0;
            tv.data[r * cols + 45] += 100.0;
        }
        // 192 cond columns across the 3 value heads
        for c in TABLE_OBS_DIM..TABLE_OBS_DIM + cd {
            for r in 0..rows {
                tv.data[r * cols + c] += 100.0;
            }
        }
    }
    for (wn, start_col) in [
        ("ftt.pub_value.fc1.weight", 2 * d_model),
        ("ftt.q_oracle.v_fc1.weight", 2 * oracle_dim),
    ] {
        let wt = poison.get_mut(wn).unwrap();
        let rows = wt.shape[0];
        let cols = wt.shape[1];
        for r in 0..rows {
            for c in start_col..start_col + cd {
                wt.data[r * cols + c] += 100.0;
            }
        }
    }
    for wn in ["ftt.cond.fc1.weight", "ftt.q_oracle.cond.fc1.weight"] {
        let wt = poison.get_mut(wn).unwrap();
        for v in &mut wt.data {
            *v += 100.0;
        }
    }

    clean.upgrade_v2_arch_v2_to_v3().unwrap();
    poison.upgrade_v2_arch_v2_to_v3().unwrap();

    // First verify max weight diff is strictly 0.0 (deterministic overwrite)
    let mut max_w_diff = 0.0f32;
    for (tc, tp) in clean.tensors.iter().zip(poison.tensors.iter()) {
        assert_eq!(tc.name, tp.name);
        for (&a, &b) in tc.data.iter().zip(tp.data.iter()) {
            max_w_diff = max_w_diff.max((a - b).abs());
        }
    }

    // Now test across all 5 ruleset scenarios, including M-League negative-score (< 0) riichi.
    let eng_c = PureCpuEngine::new(clean);
    let eng_p = PureCpuEngine::new(poison);
    let mut ml_neg = GameState::new(RulesetConfig::m_league(), 777);
    ml_neg.kyoku.scores = [-1_200, 38_000, 34_000, 29_200];
    ml_neg.kyoku.players[0].hand = HandCounts::from_tenhou_str("123m456p789s11122z").unwrap();
    assert!(
        ml_neg.kyoku.rules.allow_riichi_below_1000,
        "M-League must allow riichi below 1000"
    );
    let ml_cond = V2RewardCond::from_rules(&ml_neg.kyoku.rules);
    let ml_obs = V2EntityObs::encode(&ml_neg.kyoku, 0, ml_cond, V2_DEFAULT_EVAL_ALPHA, false);
    let ml_ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ml_neg.kyoku, 0));
    let ml_mask = ml_neg.kyoku.legal_v2_actions(0);
    let ml_tbl = encode_table_obs(
        &ml_neg.kyoku.rules,
        ml_neg.kyoku.round_wind,
        ml_neg.kyoku.kyoku_idx,
        ml_neg.kyoku.honba,
        ml_neg.kyoku.kyotaku,
        ml_neg.kyoku.scores,
        ml_neg.kyoku.oya,
    );

    let mut east_only = RulesetConfig::tenhou_hanchan();
    east_only.base_rounds = 4;
    let mut cases: Vec<(
        &str,
        RulesetConfig,
        V2EntityObs,
        V2OracleObs,
        V2LegalMask,
        [f32; TABLE_OBS_DIM],
    )> = vec![(
        "m_league_neg_riichi",
        ml_neg.kyoku.rules,
        ml_obs,
        ml_ora,
        ml_mask,
        ml_tbl,
    )];
    for (lbl, rs, sd) in [
        ("tenhou", RulesetConfig::tenhou_hanchan(), 101u64),
        ("majsoul", RulesetConfig::mahjong_soul_hanchan(), 202),
        ("openskill", RulesetConfig::riichi_dev_openskill(), 303),
        ("east_only", east_only, 404),
    ] {
        let f = sample_frames(rs, V2RewardCond::from_rules(&rs), 1, sd)
            .pop()
            .unwrap();
        cases.push((lbl, rs, f.0, f.1, f.2, f.3));
    }

    let mut max_out_diff = 0.0f32;
    for (lbl, rs, obs, ora, mask, tbl) in cases {
        let cond = V2RewardCond::from_rules(&rs);
        let mut rc = V2RingHistory::new(&eng_c.weights.config);
        let mut rp = V2RingHistory::new(&eng_p.weights.config);
        let oc = eng_c.v2_forward_with_ring(&mut rc, &obs, Some(&ora), mask, cond, true);
        let op = eng_p.v2_forward_with_ring(&mut rp, &obs, Some(&ora), mask, cond, true);
        for a in mask.iter() {
            let ai = a.index();
            max_out_diff = max_out_diff.max((oc.policy_logits[ai] - op.policy_logits[ai]).abs());
        }
        for r in 0..5 {
            max_out_diff = max_out_diff.max((oc.v_dp[r] - op.v_dp[r]).abs());
        }
        let tc = eng_c.v2_forward_table_values(&[tbl], &[cond])[0];
        let tp = eng_p.v2_forward_table_values(&[tbl], &[cond])[0];
        for r in 0..5 {
            max_out_diff = max_out_diff.max((tc[r] - tp[r]).abs());
        }
        let qc = oc.oracle_q.as_ref().unwrap();
        let qp = op.oracle_q.as_ref().unwrap();
        for rel in 0..4 {
            for r in 0..5 {
                max_out_diff = max_out_diff.max((qc.v_base[rel][r] - qp.v_base[rel][r]).abs());
                for a in mask.iter() {
                    let ai = a.index();
                    max_out_diff = max_out_diff
                        .max((qc.q_actions[ai][rel][r] - qp.q_actions[ai][rel][r]).abs());
                }
            }
        }
        assert!(
            max_out_diff < 1e-6,
            "Gate A ② failed on {lbl}: {max_out_diff}"
        );
    }
    eprintln!(
        "[Gate A ②] +100.0 poison (156 IDs + 192 cond + cont/table/cond): max_w_diff={max_w_diff:.3e}, max_out_diff={max_out_diff:.3e} across 5 rulesets"
    );
}

#[test]
fn gate_a_3_s3_all6_permutations_equivariance_and_pub_col4_zero_bias() {
    let rules = RulesetConfig::m_league();
    let cond = V2RewardCond::from_rules(&rules);
    let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 314159);
    // Ensure non-zero output readout weights & col-4 score head (plus large bias `+7.5` on pub_value[4])
    w.get_mut("ftt.readout.tile.weight")
        .unwrap()
        .data
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = ((i * 13) as f32 * 0.07).sin() * 0.15);
    w.get_mut("ftt.readout.global.weight")
        .unwrap()
        .data
        .iter_mut()
        .enumerate()
        .for_each(|(i, v)| *v = ((i * 17) as f32 * 0.11).cos() * 0.15);
    seed_nonzero_v5_readouts(&mut w, 271828);
    w.get_mut("ftt.pub_value.fc2.bias").unwrap().data[4] = 7.5; // large bias must cancel identically

    let eng = PureCpuEngine::new(w);
    let (base_d14, base_c13) = build_rich_s3_frames(rules, [0, 1, 2]);

    // Sanity check that our 14-tile discard frame actually activates tc[16..24] features.
    let has_tc16_21 = (0..27).any(|t| (16..22).any(|c| base_d14.0.cont[t][c].abs() > 1e-6));
    let has_tc22_23 = (0..27).any(|t| (22..24).any(|c| base_d14.0.cont[t][c].abs() > 1e-6));
    let c13_tc22_23_zero =
        (0..34).all(|t| base_c13.0.cont[t][22] == 0.0 && base_c13.0.cont[t][23] == 0.0);
    assert!(
        has_tc16_21,
        "test frame must activate Matagi/Ura-suji/tedashi proximity"
    );
    assert!(
        has_tc22_23,
        "14-tile discard frame must activate reversal tiers tc[22..24]"
    );
    assert!(
        c13_tc22_23_zero,
        "13-tile claim frame must keep tc[22..24] == 0.0"
    );

    let mut max_actor_err = 0.0f32;
    let mut max_q_err = 0.0f32;
    let mut max_s_sum_err = 0.0f32;
    let mut max_zero_bias_err = 0.0f32;

    for (tag, (b_obs, b_ora, b_mask)) in [("d14", base_d14), ("c13", base_c13)] {
        let mut r0 = V2RingHistory::new(&eng.weights.config);
        let (out0, pub_s0) =
            eng.v2_forward_with_ring_and_pub_s4(&mut r0, &b_obs, Some(&b_ora), b_mask, cond, true);
        let s_sum: f32 = pub_s0.iter().sum();
        max_s_sum_err = max_s_sum_err.max(s_sum.abs());

        for perm in suit_permutations_for_players(4) {
            let p_obs = permute_v2_entity_obs(&b_obs, *perm);
            let p_ora = permute_v2_oracle_obs_s3(&b_ora, *perm);
            let p_mask = permute_v2_legal_mask_s3(b_mask, perm);
            let mut rp = V2RingHistory::new(&eng.weights.config);
            let (outp, pub_sp) = eng.v2_forward_with_ring_and_pub_s4(
                &mut rp,
                &p_obs,
                Some(&p_ora),
                p_mask,
                cond,
                true,
            );
            let sp_sum: f32 = pub_sp.iter().sum();
            max_s_sum_err = max_s_sum_err.max(sp_sum.abs());

            for a in b_mask.iter() {
                let pa = permute_v2_action_s3(a, perm);
                max_actor_err = max_actor_err
                    .max((out0.policy_logits[a.index()] - outp.policy_logits[pa.index()]).abs());
            }
            for r in 0..5 {
                max_actor_err = max_actor_err.max((out0.v_dp[r] - outp.v_dp[r]).abs());
            }
            let q0 = out0.oracle_q.as_ref().unwrap();
            let qp = outp.oracle_q.as_ref().unwrap();
            for rel in 0..4 {
                for r in 0..5 {
                    max_q_err = max_q_err.max((q0.v_base[rel][r] - qp.v_base[rel][r]).abs());
                }
                for a in b_mask.iter() {
                    let pa = permute_v2_action_s3(a, perm);
                    for r in 0..5 {
                        max_q_err = max_q_err.max(
                            (q0.q_actions[a.index()][rel][r] - qp.q_actions[pa.index()][rel][r])
                                .abs(),
                        );
                    }
                }
            }
        }
        assert!(max_actor_err < 1e-5, "{tag} S_3 actor err {max_actor_err}");
        assert!(max_q_err < 1e-5, "{tag} S_3 Q_oracle err {max_q_err}");
    }

    // Zero-bias check: construct symmetric identical seat entities (34..38 identical) even with fc2.bias[4] = 7.5
    let mut sym_obs = V2EntityObs::default();
    for k in 0..V2_NUM_ENTITIES {
        for s in 0..V2_MAX_SLOTS {
            sym_obs.cells[k][s] = V2_ABSENT_CELL;
        }
    }
    sym_obs.alpha = V2_DEFAULT_EVAL_ALPHA;
    let mut sym_mask = V2LegalMask::EMPTY;
    sym_mask.set(V2Action::PASS);
    // Use an engine whose seat key embeddings are identical? Actually `pub_value` shares `fc1/fc2` bias across all 4 seats;
    // compare `bias[4] = +7.5` vs `bias[4] = -12.3` on arbitrary frames: output must be invariant (< 1e-5)
    let mut w_b2 = eng.weights.clone();
    w_b2.get_mut("ftt.pub_value.fc2.bias").unwrap().data[4] = -12.3;
    let eng_b2 = PureCpuEngine::new(w_b2);
    let mut r1 = V2RingHistory::new(&eng.weights.config);
    let mut r2 = V2RingHistory::new(&eng_b2.weights.config);
    let (_, s1) =
        eng.v2_forward_with_ring_and_pub_s4(&mut r1, &sym_obs, None, sym_mask, cond, true);
    let (_, s2) =
        eng_b2.v2_forward_with_ring_and_pub_s4(&mut r2, &sym_obs, None, sym_mask, cond, true);
    for rel in 0..4 {
        max_zero_bias_err = max_zero_bias_err.max((s1[rel] - s2[rel]).abs());
    }

    eprintln!(
        "[Gate A ③] S_3 all-6 perms (d14+c13): max_actor={max_actor_err:.3e}, max_q={max_q_err:.3e}, pub_s_sum={max_s_sum_err:.3e}, bias_invariance={max_zero_bias_err:.3e}"
    );
    assert!(max_s_sum_err < 1e-6);
    assert!(max_zero_bias_err < 1e-5);
}

#[test]
fn gate_a_4_uniform_dueling_policy_invariance_and_all_false_padding_nan_lock() {
    let rules = RulesetConfig::m_league();
    let cond = V2RewardCond::from_rules(&rules);
    let mut w1 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 40404);
    seed_nonzero_v5_readouts(&mut w1, 50505);
    let mut w2 = w1.clone();
    // Strongly mutate Actor readout weights (`π_1 != π_2`) while keeping `Q_oracle` 100% identical.
    for wn in [
        "ftt.readout.tile.weight",
        "ftt.readout.tile.bias",
        "ftt.readout.global.weight",
        "ftt.readout.global.bias",
    ] {
        for (i, v) in w2.get_mut(wn).unwrap().data.iter_mut().enumerate() {
            *v += ((i as f32) * 0.73).sin() * 2.5;
        }
    }

    let (obs, ora, mask, _) = sample_frames(rules, cond, 1, 909).pop().unwrap();
    let act = mask.first_action().unwrap();
    let eval_mb = V2SeqEvalMicroBatch {
        batch_seqs: 1,
        max_seq_len: 1,
        seq_lens: vec![1],
        cells_i16: obs.cells.iter().flat_map(|r| r.iter().copied()).collect(),
        cont_f32: obs.cont.iter().flat_map(|r| r.iter().copied()).collect(),
        alphas_f32: vec![obs.alpha],
        cond6_f32: cond.cond_in6(4).to_vec(),
        reward_proj5_f32: vec![2.25, 0.25, -0.75, -1.75, 0.50],
        legal_masks_u64: mask.0.to_vec(),
        executed_actions: vec![act.index() as i64],
        ora_sp: ora.spatial.to_vec(),
        ora_gl: ora.global.to_vec(),
    };

    let cpu1 = PureCpuEngine::new(w1.clone());
    let cpu2 = PureCpuEngine::new(w2.clone());
    let mut r1 = V2RingHistory::new(&cpu1.weights.config);
    let mut r2 = V2RingHistory::new(&cpu2.weights.config);
    let o1 = cpu1.v2_forward_with_ring(&mut r1, &obs, Some(&ora), mask, cond, true);
    let o2 = cpu2.v2_forward_with_ring(&mut r2, &obs, Some(&ora), mask, cond, true);
    let q1 = o1.oracle_q.as_ref().unwrap();
    let q2 = o2.oracle_q.as_ref().unwrap();

    // Verify π_1 != π_2
    let max_pi_diff = mask
        .iter()
        .map(|a| (o1.probs[a.index()] - o2.probs[a.index()]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_pi_diff > 0.05,
        "policies must differ materially: {max_pi_diff}"
    );

    let mut max_q_diff = 0.0f32;
    for a in mask.iter() {
        for rel in 0..4 {
            for c in 0..5 {
                max_q_diff = max_q_diff
                    .max((q1.q_actions[a.index()][rel][c] - q2.q_actions[a.index()][rel][c]).abs());
            }
        }
    }
    assert!(
        max_q_diff < 1e-6,
        "uniform Dueling Q changed with π: {max_q_diff}"
    );

    // Check `out_v_base == sum_a π(a) Q(s, a)` on TrainEngine (LibTorch if enabled, else PureCpu)
    let use_cuda = cfg!(feature = "libtorch") && {
        #[cfg(feature = "libtorch")]
        {
            janri_nn::TorchEngine::cuda_is_available()
        }
        #[cfg(not(feature = "libtorch"))]
        {
            false
        }
    };
    let allow_cpu = cfg!(not(feature = "libtorch"));
    let tr1 = TrainEngine::new(
        &w1,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        allow_cpu,
    )
    .unwrap();
    let tr2 = TrainEngine::new(
        &w2,
        OptimGroupConfig::online_rl(),
        use_cuda,
        false,
        allow_cpu,
    )
    .unwrap();
    let ev1 = tr1.v2_eval_sequences_no_grad(&eval_mb);
    let ev2 = tr2.v2_eval_sequences_no_grad(&eval_mb);

    let mut max_q_exec_diff = 0.0f32;
    for i in 0..20 {
        max_q_exec_diff = max_q_exec_diff.max((ev1.q_exec[i] - ev2.q_exec[i]).abs());
    }
    let mut max_v_base_id_err = 0.0f32;
    for (o, ev) in [(&o1, &ev1), (&o2, &ev2)] {
        let q = o.oracle_q.as_ref().unwrap();
        for rel in 0..4 {
            for c in 0..5 {
                let mut exp_v = 0.0f32;
                for a in mask.iter() {
                    let ai = a.index();
                    exp_v += ev.old_probs[ai] * q.q_actions[ai][rel][c];
                }
                max_v_base_id_err = max_v_base_id_err.max((ev.v_base[rel * 5 + c] - exp_v).abs());
            }
        }
    }

    // All-`false` padded frame (`mask == 0`, `valid_frame_mask == 0`, `actor_active_mask == 0`) NaN lock.
    let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let a_stride = 3 * NUM_TILE_TOKENS;
    let mut cells_i16 = vec![V2_ABSENT_CELL; 2 * c_stride];
    let mut cont_f32 = vec![0.0f32; 2 * f_stride];
    cells_i16[0..c_stride].copy_from_slice(&eval_mb.cells_i16);
    cont_f32[0..f_stride].copy_from_slice(&eval_mb.cont_f32);
    let mut legal_masks_u64 = vec![0u64; 2 * 11];
    legal_masks_u64[0..11].copy_from_slice(&mask.0); // frame 1 stays all zero (`mask == 0`)
    let mut ora_sp = vec![0.0f32; 2 * V2_ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = vec![0.0f32; 2 * V2_ORACLE_GLOBAL_DIM];
    ora_sp[0..V2_ORACLE_SPATIAL_FLOATS].copy_from_slice(&eval_mb.ora_sp);
    ora_gl[0..V2_ORACLE_GLOBAL_DIM].copy_from_slice(&eval_mb.ora_gl);
    let mut old_probs = vec![0.0f32; 2 * NUM_V2_ACTIONS];
    old_probs[0..NUM_V2_ACTIONS].copy_from_slice(&ev1.old_probs);

    let mb_pad = V2SeqTrainMicroBatch {
        batch_seqs: 1,
        max_seq_len: 2,
        seq_lens: vec![1],
        cells_i16,
        cont_f32,
        alphas_f32: vec![obs.alpha, obs.alpha],
        cond6_f32: cond.cond_in6(4).to_vec(),
        legal_masks_u64,
        executed_actions: vec![act.index() as i64, 0],
        valid_frame_mask: vec![1.0, 0.0],
        actor_active_mask: vec![1.0, 0.0],
        target_g20: vec![0.1; 2 * 20],
        ora_sp,
        ora_gl,
        aux_wait_targets: vec![0.0; 2 * a_stride],
        aux_own_targets: vec![0.0; 2 * a_stride],
        aux_danger_targets: vec![0.0; 2 * a_stride],
        ending_targets: vec![0],
        old_probs,
        old_log_probs: vec![ev1.exec_log_probs[0], 0.0],
        tilde_q_adv684: vec![0.0; 2 * NUM_V2_ACTIONS],
        tilde_residuals: vec![0.25, 0.0],
        beh_corrs: vec![1.0, 1.0],
        table_batch_size: 0,
        table_obs_f32: Vec::new(),
        table_cond6_f32: Vec::new(),
        terminal_v5: Vec::new(),
    };
    let denoms = V2GlobalDenoms::from_single_microbatch(&mb_pad);
    for mode in [
        V2TrainMode::JointSl,
        V2TrainMode::ActorOnly,
        V2TrainMode::CriticWithPubAux,
    ] {
        tr1.v2_zero_grad();
        let m = tr1.v2_accum_seq_microbatch(&mb_pad, mode, denoms, 1.0, 1.0, 0.25);
        assert!(
            m.policy_loss.is_finite()
                && m.q_oracle_loss.is_finite()
                && m.pub_value_loss.is_finite()
                && m.table_value_loss.is_finite()
                && m.aux_loss.is_finite(),
            "NaN/Inf in mode {mode:?}: {m:?}"
        );
        #[cfg(feature = "libtorch")]
        {
            let grads = tr1.v2_export_grads();
            assert_eq!(grads.tensors.len(), w1.tensors.len());
            for pt in &grads.tensors {
                assert!(
                    pt.data.iter().all(|v| v.is_finite()),
                    "non-finite grad on {} in {mode:?}",
                    pt.name
                );
            }
        }
    }

    eprintln!(
        "[Gate A ④] uniform Dueling & pad-NaN: max_pi_diff={max_pi_diff:.4}, max_q_diff={max_q_diff:.3e}, max_q_exec_diff={max_q_exec_diff:.3e}, max_v_base_id={max_v_base_id_err:.3e}, all {} grads finite",
        w1.tensors.len()
    );
    assert!(max_q_exec_diff < 1e-6);
    assert!(max_v_base_id_err < 1e-5);
}

#[test]
fn gate_a_5_pearson_chi2_dr_zero_oracle_leakage_lock() {
    const K: usize = 6;
    const N_MC: usize = 50_000;
    let softmax = |z: &[f64; K]| -> [f64; K] {
        let m = z.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut p = [0.0f64; K];
        let mut s = 0.0f64;
        for i in 0..K {
            p[i] = (z[i] - m).exp();
            s += p[i];
        }
        for i in 0..K {
            p[i] /= s;
        }
        p
    };
    let chi2 = |p: &[f64; K], po: &[f64; K]| -> f64 {
        (0..K)
            .map(|i| {
                let d = p[i] - po[i];
                (d * d) / po[i].max(1e-8)
            })
            .sum()
    };

    let z_old = [1.2, 0.7, 0.2, -0.3, -0.8, -1.3];
    let z_in = [1.24, 0.68, 0.18, -0.31, -0.78, -1.31]; // small move -> χ² <= 0.015
    let z_out = [0.1, 1.5, -0.4, 0.5, -0.8, -0.9]; // large move -> χ² > 0.015
    let p_old = softmax(&z_old);
    let p_in = softmax(&z_in);
    let p_out = softmax(&z_out);
    let c_in = chi2(&p_in, &p_old);
    let c_out = chi2(&p_out, &p_old);
    assert!(c_in <= 0.015 && c_in > 0.0, "c_in={c_in}");
    assert!(c_out > 0.015, "c_out={c_out}");

    // True public Q(o, a) and hidden-hand oracle cheat term Δ_cheat(o, z, a) (0.0 vs +5.0)
    let q_true = [1.1, 0.4, -0.2, 0.8, -0.6, -1.0];
    let delta_cheat = [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],    // z = 0
        [5.0, -5.0, 5.0, -5.0, 5.0, -5.0], // z = 1 (huge hidden-hand bias)
    ];
    let v_true = |p: &[f64; K]| -> f64 { (0..K).map(|i| p[i] * q_true[i]).sum() };
    let v_in = v_true(&p_in);
    let a_q_in: [f64; K] = std::array::from_fn(|i| q_true[i] - v_in);
    // Exact analytical gradient of `-sum_a π(a) A_Q(a)` wrt logits z (for `dL/dz`)
    let exact_pg_in: [f64; K] = std::array::from_fn(|j| -p_in[j] * a_q_in[j]);

    // DR gradient wrt logits for sample (z, a_sampled ~ p_old) given cheat amplitude `amp`:
    let dr_grad = |p: &[f64; K], z_idx: usize, a: usize, amp: f64| -> [f64; K] {
        if chi2(p, &p_old) > 0.015 {
            // Out of gate: `0.25 * CE(p_old || p)` -> strictly independent of Q/z/amp.
            return std::array::from_fn(|j| 0.25 * (p[j] - p_old[j]));
        }
        let rho = (p[a].ln() - p_old[a].ln()).clamp(-20.0, 8.0).exp();
        let q_hat_z: [f64; K] = std::array::from_fn(|i| q_true[i] + amp * delta_cheat[z_idx][i]);
        let r_t = q_true[a] - q_hat_z[a]; // residual against realized return `q_true[a]`
        let v_bar_z: f64 = (0..K).map(|i| p[i] * q_hat_z[i]).sum();
        let mut g = [0.0f64; K];
        for j in 0..K {
            let ind = if j == a { 1.0 } else { 0.0 };
            let d_dense = -p[j] * (q_hat_z[j] - v_bar_z);
            let d_res = -rho * r_t * (ind - p[j]);
            g[j] = d_dense + d_res;
        }
        g
    };

    // 1. Exact analytical expectation difference between `amp = 0.0` and `amp = 1.0` (`±5.0` cheat)
    let mut max_ana_leak = 0.0f64;
    for (p, z_idx) in [(p_in, 1usize), (p_out, 1usize)] {
        let mut e0 = [0.0f64; K];
        let mut e1 = [0.0f64; K];
        for a in 0..K {
            let g0 = dr_grad(&p, z_idx, a, 0.0);
            let g1 = dr_grad(&p, z_idx, a, 1.0);
            for j in 0..K {
                e0[j] += p_old[a] * g0[j];
                e1[j] += p_old[a] * g1[j];
            }
        }
        for j in 0..K {
            max_ana_leak = max_ana_leak.max((e0[j] - e1[j]).abs());
        }
    }
    assert!(
        max_ana_leak < 1e-6,
        "analytical Δ_cheat leakage: {max_ana_leak}"
    );

    // 2. 50,000 Monte Carlo samples (with z=1 having +5.0 cheat, empirical noise σ=0.25 on outcome)
    let mut rng = ChaCha8Rng::seed_from_u64(20260505);
    let mut sum_dr_cheat = [0.0f64; K];
    let mut sum_dr_sq = 0.0f64;
    let mut sum_rf = [0.0f64; K];
    let mut sum_rf_sq = 0.0f64;
    let mut sum_cheat_dir = [0.0f64; K];
    let mut sum_leak_proj = 0.0f64;
    let mut sum_leak_proj_sq = 0.0f64;

    for _ in 0..N_MC {
        let u: f64 = rng.random();
        let mut acc = 0.0;
        let mut a = K - 1;
        for i in 0..K {
            acc += p_old[i];
            if u < acc {
                a = i;
                break;
            }
        }
        let g_dr = dr_grad(&p_in, 1, a, 1.0);
        // Leak vector = gradient difference induced solely by `amp=1.0` vs `amp=0.0`.
        let g_dr0 = dr_grad(&p_in, 1, a, 0.0);
        let d_vec: [f64; K] = std::array::from_fn(|j| g_dr[j] - g_dr0[j]);
        let cheat_ref: [f64; K] = std::array::from_fn(|j| -p_in[j] * delta_cheat[1][j]);
        let proj: f64 = (0..K).map(|j| d_vec[j] * cheat_ref[j]).sum();
        sum_leak_proj += proj;
        sum_leak_proj_sq += proj * proj;

        let rho = (p_in[a].ln() - p_old[a].ln()).clamp(-20.0, 8.0).exp();
        let mut g_rf = [0.0f64; K];
        for j in 0..K {
            let ind = if j == a { 1.0 } else { 0.0 };
            g_rf[j] = -rho * q_true[a] * (ind - p_in[j]);
            sum_dr_cheat[j] += g_dr[j];
            sum_rf[j] += g_rf[j];
            sum_cheat_dir[j] += d_vec[j];
            sum_dr_sq += g_dr[j] * g_dr[j];
            sum_rf_sq += g_rf[j] * g_rf[j];
        }
    }
    let mean_dr: [f64; K] = std::array::from_fn(|j| sum_dr_cheat[j] / (N_MC as f64));
    let mean_rf: [f64; K] = std::array::from_fn(|j| sum_rf[j] / (N_MC as f64));
    let var_dr = (sum_dr_sq / (N_MC as f64)) - mean_dr.iter().map(|x| x * x).sum::<f64>();
    let var_rf = (sum_rf_sq / (N_MC as f64)) - mean_rf.iter().map(|x| x * x).sum::<f64>();
    let var_ratio = var_rf / var_dr.max(1e-12);

    // For a clean variance-reduction comparison without the ±5.0 adversarial cheat shock,
    // also evaluate DR with a realistic imperfect critic (noise std = 0.15):
    let mut sum_dr_clean = [0.0f64; K];
    let mut sum_dr_clean_sq = 0.0f64;
    let q_hat_real: [f64; K] =
        std::array::from_fn(|i| q_true[i] + if i % 2 == 0 { 0.10 } else { -0.10 });
    let v_bar_real: f64 = (0..K).map(|i| p_in[i] * q_hat_real[i]).sum();
    for _ in 0..N_MC {
        let u: f64 = rng.random();
        let mut acc = 0.0;
        let mut a = K - 1;
        for i in 0..K {
            acc += p_old[i];
            if u < acc {
                a = i;
                break;
            }
        }
        let rho = (p_in[a].ln() - p_old[a].ln()).clamp(-20.0, 8.0).exp();
        let r_t = q_true[a] - q_hat_real[a];
        for j in 0..K {
            let ind = if j == a { 1.0 } else { 0.0 };
            let gj = -p_in[j] * (q_hat_real[j] - v_bar_real) - rho * r_t * (ind - p_in[j]);
            sum_dr_clean[j] += gj;
            sum_dr_clean_sq += gj * gj;
        }
    }
    let mean_dr_c: [f64; K] = std::array::from_fn(|j| sum_dr_clean[j] / (N_MC as f64));
    let var_dr_c = (sum_dr_clean_sq / (N_MC as f64)) - mean_dr_c.iter().map(|x| x * x).sum::<f64>();
    let var_reduction = var_rf / var_dr_c.max(1e-12);

    let dot = |u: &[f64; K], v: &[f64; K]| -> f64 { (0..K).map(|i| u[i] * v[i]).sum() };
    let cos_in = dot(&mean_dr_c, &exact_pg_in)
        / (dot(&mean_dr_c, &mean_dr_c).sqrt() * dot(&exact_pg_in, &exact_pg_in).sqrt());
    let mean_proj = sum_leak_proj / (N_MC as f64);
    let se_proj = ((sum_leak_proj_sq / (N_MC as f64)) - mean_proj * mean_proj)
        .max(0.0)
        .sqrt()
        / (N_MC as f64).sqrt();

    eprintln!(
        "[Gate A ⑤] Pearson χ² DR (50k MC): c_in={c_in:.5}, c_out={c_out:.4}, max_ana_leak={max_ana_leak:.3e}, mc_proj={mean_proj:.4e} ± {:.4e}, cos_in={cos_in:.6}, var_red={var_reduction:.2}x (adv_var_ratio={var_ratio:.2}x)",
        se_proj
    );
    assert!(
        mean_proj.abs() < 3.5 * se_proj.max(1e-6),
        "empirical Δ_cheat projection nonzero: {mean_proj} vs SE={se_proj}"
    );
    assert!(cos_in > 0.999, "in-gate cosine {cos_in} <= 0.999");
    assert!(
        var_reduction > 5.0,
        "variance reduction {var_reduction}x <= 5x"
    );
}

#[test]
fn gate_a_6_torch_cpp_vs_pure_cpu_and_sanma_mask_lock() {
    let configs = [
        ("m_league_4p", RulesetConfig::m_league(), false),
        (
            "sanma_3p",
            {
                let mut r = RulesetConfig::tenhou_sanma_hanchan();
                r.point_bonus_per_10k = 0.25;
                r
            },
            true,
        ),
    ];

    for (label, rules, is_sanma) in configs {
        let p_cnt = rules.active_players();
        let cond = V2RewardCond::from_rules(&rules);
        let mut mc = ModelConfig::tiny_smoke(ModelGeneration::V2);
        mc.num_players = p_cnt as u8;
        let mut w = JanriWeights::init(mc, if is_sanma { 6060 } else { 6061 });
        // Randomize readout & row-4 weights so every single output channel is nonzero.
        w.get_mut("ftt.readout.tile.weight")
            .unwrap()
            .data
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = ((i * 11) as f32 * 0.05).sin() * 0.12);
        w.get_mut("ftt.readout.global.weight")
            .unwrap()
            .data
            .iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = ((i * 19) as f32 * 0.07).cos() * 0.12);
        seed_nonzero_v5_readouts(&mut w, if is_sanma { 7070 } else { 7071 });

        let mut seq_frames = sample_frames(rules, cond, 3, if is_sanma { 8080 } else { 8081 });
        let multi_alphas = [0.0010f32, 0.0015f32, 0.0030f32];
        for (t, (obs, _, _, _)) in seq_frames.iter_mut().enumerate() {
            obs.set_alpha(multi_alphas[t % multi_alphas.len()]);
        }
        let t_len = seq_frames.len();
        let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
        let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
        let a_stride = 3 * NUM_TILE_TOKENS;

        let mut cells_i16 = Vec::with_capacity(t_len * c_stride);
        let mut cont_f32 = Vec::with_capacity(t_len * f_stride);
        let mut alphas_f32 = Vec::with_capacity(t_len);
        let mut legal_masks_u64 = Vec::with_capacity(t_len * 11);
        let mut executed_actions = Vec::with_capacity(t_len);
        let mut ora_sp = Vec::with_capacity(t_len * V2_ORACLE_SPATIAL_FLOATS);
        let mut ora_gl = Vec::with_capacity(t_len * V2_ORACLE_GLOBAL_DIM);
        for (obs, ora, mask, _) in &seq_frames {
            for ent in 0..V2_NUM_ENTITIES {
                cells_i16.extend_from_slice(&obs.cells[ent]);
                cont_f32.extend_from_slice(&obs.cont[ent]);
            }
            alphas_f32.push(obs.alpha);
            legal_masks_u64.extend_from_slice(&mask.0);
            executed_actions.push(mask.first_action().unwrap().index() as i64);
            ora_sp.extend_from_slice(&ora.spatial);
            ora_gl.extend_from_slice(&ora.global);
        }

        let eval_mb = V2SeqEvalMicroBatch {
            batch_seqs: 1,
            max_seq_len: t_len,
            seq_lens: vec![t_len as i32],
            cells_i16: cells_i16.clone(),
            cont_f32: cont_f32.clone(),
            alphas_f32: alphas_f32.clone(),
            cond6_f32: cond.cond_in6(p_cnt as u8).to_vec(),
            reward_proj5_f32: [
                cond.rank_weights.0[0],
                cond.rank_weights.0[1],
                cond.rank_weights.0[2],
                cond.rank_weights.0[3],
                cond.point_bonus_per_10k,
            ]
            .to_vec(),
            legal_masks_u64: legal_masks_u64.clone(),
            executed_actions: executed_actions.clone(),
            ora_sp: ora_sp.clone(),
            ora_gl: ora_gl.clone(),
        };

        // PureCpu baseline
        let cpu_eng = PureCpuEngine::new(w.clone());
        let cpu_inf = InferenceEngine::from_weights(w.clone(), false, false).unwrap();
        let cpu_tr = PureCpuSmokeTrainer::new(w.clone());
        let cpu_ev = cpu_tr.v2_eval_sequences_no_grad(&eval_mb);
        let tbl0 = seq_frames[0].3;
        let cpu_tbl = cpu_eng.v2_forward_table_values(&[tbl0], &[cond])[0];

        if is_sanma {
            assert_eq!(cpu_tbl[3], 0.0, "Sanma TableValueHead rank 3 must be 0.0");
            assert!(
                cpu_tbl[4].abs() > 1e-5,
                "Sanma TableValueHead col 4 must be active"
            );
        }

        // Compare Ring vs full-Seq inside PureCpu + Sanma dummy masks
        let mut ring_cpu = V2RingHistory::new(&cpu_eng.weights.config);
        let mut cpu_ring_outs = Vec::new();
        for (obs, ora, mask, _) in &seq_frames {
            let o = cpu_eng.v2_forward_with_ring(&mut ring_cpu, obs, Some(ora), *mask, cond, true);
            if is_sanma {
                assert_eq!(o.v_dp[3], 0.0, "Sanma pub_value rank 3 must be 0.0");
                let q = o.oracle_q.as_ref().unwrap();
                assert_eq!(
                    q.v_base[3], [0.0; 5],
                    "Sanma dummy seat 3 must be exact 0.0"
                );
                for rel in 0..3 {
                    assert_eq!(q.v_base[rel][3], 0.0, "Sanma rank 3 must be exact 0.0");
                }
                let s_sum: f32 = (0..3).map(|rel| q.v_base[rel][4]).sum();
                assert!(s_sum.abs() < 1e-6, "Sanma col-4 sum {s_sum}");
            }
            cpu_ring_outs.push(o);
        }

        // Prepare training microbatch with non-zero 4-term aux targets & heterogeneous frame alphas
        let mut target_g20 = vec![0.0f32; t_len * 20];
        let mut aux_wait = vec![0.0f32; t_len * a_stride];
        let mut aux_own = vec![0.0f32; t_len * a_stride];
        let mut aux_danger = vec![0.0f32; t_len * a_stride];
        for t in 0..t_len {
            for rel in 0..p_cnt {
                target_g20[t * 20 + rel * 5] = if rel == 0 {
                    0.5
                } else {
                    -0.5 / ((p_cnt - 1) as f32)
                };
                target_g20[t * 20 + rel * 5 + 4] = if rel == 0 {
                    0.4
                } else {
                    -0.4 / ((p_cnt - 1) as f32)
                };
            }
            aux_wait[t * a_stride + 2] = 1.0;
            aux_own[t * a_stride + 5] = 1.0;
            aux_danger[t * a_stride + 9] = 1.0;
        }
        let mut term_v5 = compute_terminal_v5(&rules, [38_000, 29_000, 21_000, 12_000], 0)[0];
        if is_sanma {
            term_v5 = compute_terminal_v5(&rules, [52_000, 35_000, 18_000, 0], 0)[0];
            assert_eq!(term_v5[3], 0.0);
        }
        let train_mb = V2SeqTrainMicroBatch {
            batch_seqs: 1,
            max_seq_len: t_len,
            seq_lens: vec![t_len as i32],
            cells_i16,
            cont_f32,
            alphas_f32,
            cond6_f32: cond.cond_in6(p_cnt as u8).to_vec(),
            legal_masks_u64,
            executed_actions,
            valid_frame_mask: vec![1.0; t_len],
            actor_active_mask: vec![1.0; t_len],
            target_g20,
            ora_sp,
            ora_gl,
            aux_wait_targets: aux_wait,
            aux_own_targets: aux_own,
            aux_danger_targets: aux_danger,
            ending_targets: vec![2],
            old_probs: cpu_ev.old_probs.clone(),
            old_log_probs: cpu_ev.exec_log_probs.clone(),
            tilde_q_adv684: cpu_ev.hero_q_adv684.clone(),
            tilde_residuals: vec![0.35; t_len],
            beh_corrs: vec![1.0; t_len],
            table_batch_size: 1,
            table_obs_f32: tbl0.to_vec(),
            table_cond6_f32: cond.cond_in6(p_cnt as u8).to_vec(),
            terminal_v5: term_v5.to_vec(),
        };
        let denoms = V2GlobalDenoms::from_single_microbatch(&train_mb);
        let inv_sigma_test = 1.25f32;
        let mut cpu_losses = Vec::new();
        for mode in [
            V2TrainMode::JointSl,
            V2TrainMode::ActorOnly,
            V2TrainMode::CriticWithPubAux,
            V2TrainMode::CriticOnlyNoAux,
        ] {
            cpu_tr.v2_zero_grad();
            cpu_losses.push((
                mode,
                cpu_tr.v2_accum_seq_microbatch(&train_mb, mode, denoms, inv_sigma_test, 1.0, 0.25),
            ));
        }

        #[cfg(feature = "libtorch")]
        {
            let mut devices = vec![("cpu_fp32", false, false)];
            if janri_nn::TorchEngine::cuda_is_available() {
                devices.push(("cuda_fp32", true, false));
                devices.push(("cuda_bf16", true, true));
            }
            for (dev_name, use_cuda, use_bf16) in devices {
                let tol = if use_bf16 { 5e-2f32 } else { 1e-4f32 };
                let tr =
                    TrainEngine::new(&w, OptimGroupConfig::online_rl(), use_cuda, use_bf16, false)
                        .unwrap();
                let ev = tr.v2_eval_sequences_no_grad(&eval_mb);
                let tbl = tr.forward_table_values(&[tbl0], &[cond])[0];

                let mut max_prob_err = 0.0f32;
                let mut max_pv_err = 0.0f32;
                let mut max_tv_err = 0.0f32;
                let mut max_vb_err = 0.0f32;
                let mut max_qe_err = 0.0f32;
                let mut max_hq_err = 0.0f32;
                for i in 0..ev.old_probs.len() {
                    max_prob_err = max_prob_err.max((ev.old_probs[i] - cpu_ev.old_probs[i]).abs());
                }
                for i in 0..ev.pub_v_dp.len() {
                    max_pv_err = max_pv_err.max((ev.pub_v_dp[i] - cpu_ev.pub_v_dp[i]).abs());
                }
                for r in 0..5 {
                    max_tv_err = max_tv_err.max((tbl[r] - cpu_tbl[r]).abs());
                }
                for i in 0..ev.v_base.len() {
                    max_vb_err = max_vb_err.max((ev.v_base[i] - cpu_ev.v_base[i]).abs());
                    max_qe_err = max_qe_err.max((ev.q_exec[i] - cpu_ev.q_exec[i]).abs());
                }
                for i in 0..ev.hero_q_adv684.len() {
                    max_hq_err =
                        max_hq_err.max((ev.hero_q_adv684[i] - cpu_ev.hero_q_adv684[i]).abs());
                }

                // Ring vs Seq check on InferenceEngine (`< 1e-5` FP32)
                let inf = InferenceEngine::from_weights(w.clone(), use_cuda, use_bf16).unwrap();
                let mut ring = V2RingHistory::new(&w.config);
                let mut max_ring_seq_err = 0.0f32;
                for (t, (obs, ora, mask, _)) in seq_frames.iter().enumerate() {
                    let o = inf.v2_forward_with_ring(&mut ring, obs, Some(ora), *mask, cond, true);
                    for a in mask.iter() {
                        max_ring_seq_err = max_ring_seq_err.max(
                            (o.probs[a.index()] - ev.old_probs[t * NUM_V2_ACTIONS + a.index()])
                                .abs(),
                        );
                    }
                    if is_sanma {
                        assert_eq!(o.v_dp[3], 0.0);
                        let q = o.oracle_q.as_ref().unwrap();
                        assert_eq!(q.v_base[3], [0.0; 5]);
                        for rel in 0..3 {
                            assert_eq!(q.v_base[rel][3], 0.0);
                        }
                        let s_sum: f32 = (0..3).map(|rel| q.v_base[rel][4]).sum();
                        assert!(s_sum.abs() < if use_bf16 { 1e-2 } else { 1e-6 });
                    }
                }

                // Check all 4 V2TrainMode losses vs PureCpu + checkpointed vs uncheckpointed parity
                let mut max_loss_err = 0.0f32;
                let mut max_ckpt_err = 0.0f32;
                for &(mode, ref cm) in &cpu_losses {
                    tr.v2_zero_grad();
                    let lm = tr.v2_accum_seq_microbatch_with_ckpt(
                        &train_mb,
                        mode,
                        denoms,
                        inv_sigma_test,
                        1.0,
                        0.25,
                        true,
                    );
                    assert!(
                        lm.policy_loss.is_finite()
                            && lm.q_oracle_loss.is_finite()
                            && lm.pub_value_loss.is_finite()
                            && lm.table_value_loss.is_finite()
                            && lm.aux_loss.is_finite()
                    );
                    max_loss_err = max_loss_err
                        .max((lm.policy_loss - cm.policy_loss).abs())
                        .max((lm.q_oracle_loss - cm.q_oracle_loss).abs())
                        .max((lm.pub_value_loss - cm.pub_value_loss).abs())
                        .max((lm.table_value_loss - cm.table_value_loss).abs())
                        .max((lm.aux_loss - cm.aux_loss).abs());

                    if !use_bf16 && mode == V2TrainMode::JointSl {
                        let gc = tr.v2_export_grads();
                        tr.v2_zero_grad();
                        let _ = tr.v2_accum_seq_microbatch_with_ckpt(
                            &train_mb,
                            mode,
                            denoms,
                            inv_sigma_test,
                            1.0,
                            0.25,
                            false,
                        );
                        let gn = tr.v2_export_grads();
                        for (tc, tn) in gc.tensors.iter().zip(gn.tensors.iter()) {
                            for (&a, &b) in tc.data.iter().zip(tn.data.iter()) {
                                max_ckpt_err = max_ckpt_err.max((a - b).abs());
                            }
                        }
                    }
                }
                eprintln!(
                    "[Gate A ⑥] {label} / {dev_name}: prob={max_prob_err:.3e}, pv={max_pv_err:.3e}, tv={max_tv_err:.3e}, vb={max_vb_err:.3e}, qe={max_qe_err:.3e}, hq={max_hq_err:.3e}, loss={max_loss_err:.3e}, ring_seq={max_ring_seq_err:.3e}, ckpt={max_ckpt_err:.3e}"
                );
                assert!(max_prob_err < tol, "{label}/{dev_name} prob {max_prob_err}");
                assert!(max_pv_err < tol, "{label}/{dev_name} pv {max_pv_err}");
                assert!(max_tv_err < tol, "{label}/{dev_name} tv {max_tv_err}");
                assert!(max_vb_err < tol, "{label}/{dev_name} vb {max_vb_err}");
                assert!(max_qe_err < tol, "{label}/{dev_name} qe {max_qe_err}");
                assert!(max_hq_err < tol, "{label}/{dev_name} hq {max_hq_err}");
                assert!(max_loss_err < tol, "{label}/{dev_name} loss {max_loss_err}");
                if !use_bf16 {
                    assert!(
                        max_ring_seq_err < 1e-5,
                        "{label}/{dev_name} ring_seq {max_ring_seq_err}"
                    );
                    assert!(
                        max_ckpt_err < 1e-5,
                        "{label}/{dev_name} ckpt {max_ckpt_err}"
                    );
                }
            }
        }
        let _ = (cpu_inf, cpu_ring_outs);
        #[cfg(not(feature = "libtorch"))]
        {
            eprintln!("[Gate A ⑥] {label} / pure_cpu_only verified (libtorch disabled)");
        }
    }
}

#[cfg(feature = "libtorch")]
fn run_gate_a_7_on_weights(w: &JanriWeights, label: &str) {
    let rules = RulesetConfig::m_league(); // tilde_kappa = 0.29471 > 0
    let cond = V2RewardCond::from_rules(&rules);
    let c6 = cond.cond_in6(4);
    assert!(c6[5] > 0.2, "cond_in6[5] must be nonzero on M-League");

    let (d14, mut c13) = build_rich_s3_frames(rules, [0, 1, 2]);
    // Guarantee PASS (680) is legal on frame 1.
    c13.2.set(V2Action::PASS);
    let frames = [d14, c13];
    let t_len = frames.len();
    let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
    let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;
    let a_stride = 3 * NUM_TILE_TOKENS;

    let mut cells_i16 = Vec::with_capacity(t_len * c_stride);
    let mut cont_f32 = Vec::with_capacity(t_len * f_stride);
    let mut legal_masks_u64 = Vec::with_capacity(t_len * 11);
    let mut ora_sp = Vec::with_capacity(t_len * V2_ORACLE_SPATIAL_FLOATS);
    let mut ora_gl = Vec::with_capacity(t_len * V2_ORACLE_GLOBAL_DIM);
    for (obs, ora, mask) in &frames {
        for ent in 0..V2_NUM_ENTITIES {
            cells_i16.extend_from_slice(&obs.cells[ent]);
            cont_f32.extend_from_slice(&obs.cont[ent]);
        }
        legal_masks_u64.extend_from_slice(&mask.0);
        ora_sp.extend_from_slice(&ora.spatial);
        ora_gl.extend_from_slice(&ora.global);
    }
    let tbl_obs = encode_table_obs(&rules, 1, 3, 0, 1, [18_000, 32_000, 26_000, 23_000], 0);
    let term_v5 = compute_terminal_v5(&rules, [38_000, 29_000, 21_000, 12_000], 0)[0];

    let mut old_probs = vec![0.0f32; t_len * NUM_V2_ACTIONS];
    let mut old_log_probs = vec![0.0f32; t_len];
    let mut tilde_q = vec![0.0f32; t_len * NUM_V2_ACTIONS];
    for t in 0..t_len {
        let cnt = frames[t].2.count() as f32;
        for (k, a) in frames[t].2.iter().enumerate() {
            old_probs[t * NUM_V2_ACTIONS + a.index()] = 1.0 / cnt;
            tilde_q[t * NUM_V2_ACTIONS + a.index()] = if k % 2 == 0 { 0.4 } else { -0.4 };
        }
        old_log_probs[t] = (1.0 / cnt).ln();
    }

    let mb = V2SeqTrainMicroBatch {
        batch_seqs: 1,
        max_seq_len: t_len,
        seq_lens: vec![t_len as i32],
        cells_i16,
        cont_f32,
        alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA; t_len],
        cond6_f32: c6.to_vec(),
        legal_masks_u64,
        executed_actions: vec![
            frames[0].2.first_action().unwrap().index() as i64,
            V2Action::PASS.index() as i64,
        ],
        valid_frame_mask: vec![1.0; t_len],
        actor_active_mask: vec![1.0; t_len],
        target_g20: {
            let mut g = vec![0.0f32; t_len * 20];
            for t in 0..t_len {
                for rel in 0..4 {
                    g[t * 20 + rel * 5] = if rel == 0 { 0.6 } else { -0.2 };
                    g[t * 20 + rel * 5 + 4] = if rel == 0 { 0.9 } else { -0.3 };
                }
            }
            g
        },
        ora_sp,
        ora_gl,
        aux_wait_targets: vec![0.1; t_len * a_stride],
        aux_own_targets: vec![0.1; t_len * a_stride],
        aux_danger_targets: vec![0.1; t_len * a_stride],
        ending_targets: vec![0],
        old_probs,
        old_log_probs,
        tilde_q_adv684: tilde_q,
        tilde_residuals: vec![0.5, -0.5],
        beh_corrs: vec![1.0; t_len],
        table_batch_size: 1,
        table_obs_f32: tbl_obs.to_vec(),
        table_cond6_f32: c6.to_vec(),
        terminal_v5: term_v5.to_vec(),
    };
    let denoms = V2GlobalDenoms::from_single_microbatch(&mb);
    let col_norm = |g: &JanriWeights, name: &str, col_start: usize, col_end: usize| -> f32 {
        let t = g.get(name).unwrap();
        let rows = t.shape[0];
        let cols = t.shape[1];
        let mut s = 0.0f32;
        for r in 0..rows {
            for c in col_start..col_end {
                let v = t.data[r * cols + c];
                s += v * v;
            }
        }
        s.sqrt()
    };
    let row_norm = |g: &JanriWeights, name: &str, rows_idx: &[usize]| -> f32 {
        let t = g.get(name).unwrap();
        let cols = t.shape[1];
        let mut s = 0.0f32;
        for &r in rows_idx {
            for c in 0..cols {
                let v = t.data[r * cols + c];
                s += v * v;
            }
        }
        s.sqrt()
    };

    let use_cuda = janri_nn::TorchEngine::cuda_is_available();
    // 1. CriticWithPubAux Step 1
    let eng_c = TrainEngine::new(w, OptimGroupConfig::online_rl(), use_cuda, false, false).unwrap();
    let actor_h0 = hash_v2_actor_tensors(&eng_c.export_weights());
    eng_c.v2_zero_grad();
    let _ =
        eng_c.v2_accum_seq_microbatch(&mb, V2TrainMode::CriticWithPubAux, denoms, 0.0, 1.0, 0.25);
    let gc = eng_c.v2_export_grads();
    let _ = eng_c.v2_step_muon_adamw(&V2MuonAdamwConfig::vrpo_critic_only(2.5e-4));
    let actor_h1 = hash_v2_actor_tensors(&eng_c.export_weights());
    assert_eq!(
        actor_h0, actor_h1,
        "CriticWithPubAux mutated Actor weights!"
    );

    let cc_c5 = col_norm(&gc, "ftt.critic_cond.fc1.weight", 5, 6);
    let oc_c5 = col_norm(&gc, "ftt.q_oracle.cond.fc1.weight", 5, 6);
    let pv_r4 = row_norm(&gc, "ftt.pub_value.fc2.weight", &[4]);
    let tv_r4 = row_norm(&gc, "ftt.table_value.fc3.weight", &[4]);
    let qv_r4 = row_norm(&gc, "ftt.q_oracle.v_fc2.weight", &[4]);
    let qa_t4 = row_norm(&gc, "ftt.q_oracle.a_tile.weight", &[4, 9, 14, 19]);
    let qa_g4 = row_norm(&gc, "ftt.q_oracle.a_global.weight", &[4, 9, 14, 19]);
    let q_ct = col_norm(&gc, "ftt.q_oracle.embed.cont_tile.weight", 16, 24);
    let q_cs = col_norm(&gc, "ftt.q_oracle.embed.cont_seat.weight", 16, 24);
    let q_cr = col_norm(&gc, "ftt.q_oracle.embed.cont_reg.weight", 16, 24);
    assert!(cc_c5 > 0.0, "critic_cond.fc1[:, 5] zero grad!");
    assert!(oc_c5 > 0.0, "q_oracle.cond.fc1[:, 5] zero grad!");
    assert!(
        pv_r4 > 0.0 && tv_r4 > 0.0 && qv_r4 > 0.0 && qa_t4 > 0.0 && qa_g4 > 0.0,
        "value row-4 zero grad: pv={pv_r4}, tv={tv_r4}, qv={qv_r4}, qa_t={qa_t4}, qa_g={qa_g4}"
    );
    assert!(
        q_ct > 0.0 && q_cs > 0.0 && q_cr > 0.0,
        "q_oracle cont[16..24] zero grad: ct={q_ct}, cs={q_cs}, cr={q_cr}"
    );

    // 2. ActorOnly Two-Step (Step 1: cond_gb + cont[16..24] > 0, non-Actor SHA-256 unchanged; Step 2: ftt.cond.fc1[:, 5] > 0)
    let eng_a = TrainEngine::new(w, OptimGroupConfig::online_rl(), use_cuda, false, false).unwrap();
    let non_actor_h0 = hash_v2_non_actor_tensors(&eng_a.export_weights());
    eng_a.v2_zero_grad();
    let _ = eng_a.v2_accum_seq_microbatch(&mb, V2TrainMode::ActorOnly, denoms, 1.0, 1.0, 0.25);
    let ga1 = eng_a.v2_export_grads();
    let _ = eng_a.v2_step_muon_adamw(&V2MuonAdamwConfig::vrpo_actor_only(1.5e-4));
    let non_actor_h1 = hash_v2_non_actor_tensors(&eng_a.export_weights());
    assert_eq!(
        non_actor_h0, non_actor_h1,
        "ActorOnly mutated non-Actor weights (incl. critic_cond)!"
    );

    let a_ct = col_norm(&ga1, "ftt.embed.cont_tile.weight", 16, 24);
    let a_cs = col_norm(&ga1, "ftt.embed.cont_seat.weight", 16, 24);
    let a_cr = col_norm(&ga1, "ftt.embed.cont_reg.weight", 16, 24);
    let out_gb_n = ga1
        .get("ftt.output_cond_gb.weight")
        .unwrap()
        .data
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    let blk0_gb_n = ga1
        .get("ftt.blocks.0.cond_gb.weight")
        .unwrap()
        .data
        .iter()
        .map(|v| v * v)
        .sum::<f32>()
        .sqrt();
    assert!(
        a_ct > 0.0 && a_cs > 0.0 && a_cr > 0.0,
        "Actor cont[16..24] zero grad!"
    );
    assert!(
        out_gb_n > 0.0 && blk0_gb_n > 0.0,
        "Actor cond_gb zero grad at Step 1!"
    );

    // Step 2 backward: `ftt.cond.fc1.weight[:, 5]` Must wake up.
    eng_a.v2_zero_grad();
    let _ = eng_a.v2_accum_seq_microbatch(&mb, V2TrainMode::ActorOnly, denoms, 1.0, 1.0, 0.25);
    let ga2 = eng_a.v2_export_grads();
    let a_c5_step2 = col_norm(&ga2, "ftt.cond.fc1.weight", 5, 6);
    assert!(
        a_c5_step2 > 0.0,
        "Actor cond.fc1[:, 5] stayed zero at Step 2!"
    );

    eprintln!(
        "[Gate A ⑦] {label} freeze+2-step: cc_c5={cc_c5:.3e}, oc_c5={oc_c5:.3e}, r4=({pv_r4:.2e},{tv_r4:.2e},{qv_r4:.2e},{qa_t4:.2e},{qa_g4:.2e}), q_cont=({q_ct:.2e},{q_cs:.2e},{q_cr:.2e}), a_cont=({a_ct:.2e},{a_cs:.2e},{a_cr:.2e}), gb=({out_gb_n:.2e},{blk0_gb_n:.2e}), a_c5_step2={a_c5_step2:.3e}"
    );
}

#[cfg(feature = "libtorch")]
#[test]
fn gate_a_7_freeze_isolation_sha256_and_two_step_grad_connectivity_on_real_v2_sl_best() {
    let mut syn = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 20261225);
    assert_eq!(syn.config.v2_arch_version, 3);
    assert_eq!(syn.tensors.len(), 143);
    for wn in [
        "ftt.readout.tile.weight",
        "ftt.readout.global.weight",
        "ftt.pub_value.fc2.weight",
        "ftt.table_value.fc3.weight",
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_global.weight",
    ] {
        let t = syn.get_mut(wn).expect("v3 readout weight");
        for (i, v) in t.data.iter_mut().enumerate() {
            *v = 0.02 * ((i as f32) * 0.37).sin();
        }
    }
    run_gate_a_7_on_weights(&syn, "synthetic tiny_smoke v3");

    let path = real_v2_sl_path();
    if path.is_file() {
        let loaded = JanriWeights::load_safetensors(&path).unwrap();
        assert_eq!(loaded.config.v2_arch_version, 3);
        assert_eq!(loaded.tensors.len(), 311);
        run_gate_a_7_on_weights(&loaded, "real v2_sl_best");
    } else {
        eprintln!("[gate_a_7] real SL checkpoint absent; verified synthetic tiny_smoke v3");
    }
}

#[test]
fn gate_a_8_four_ruleset_settlement_identity_and_rms_total_std_calibration() {
    let rulesets = [
        ("tenhou_hanchan", RulesetConfig::tenhou_hanchan()),
        (
            "mahjong_soul_hanchan",
            RulesetConfig::mahjong_soul_hanchan(),
        ),
        ("m_league", RulesetConfig::m_league()),
        (
            "riichi_dev_openskill",
            RulesetConfig::riichi_dev_openskill(),
        ),
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(20260808);
    let n_games = 2_000usize;

    // Sample realistic zero-sum final scores (emp std ~ 12,000 pts per player => 1.20 in 10k units)
    let normal_approx = |r: &mut ChaCha8Rng| -> f64 {
        let mut s = 0.0f64;
        for _ in 0..12 {
            s += r.random::<f64>();
        }
        s - 6.0
    };

    for (name, rules) in rulesets {
        let cond = V2RewardCond::from_rules(&rules);
        let rms_total = cond.rms_total(4) as f64;
        let mut max_id_err = 0.0f32;
        let mut u_norm_all = Vec::with_capacity(n_games * 4);

        for g in 0..n_games {
            let kyotaku = if g % 7 == 0 { 1u8 } else { 0u8 };
            let target_sum = 4 * rules.start_score - (kyotaku as i32) * 1000;
            let raw_scores: [i32; 4] = if g % 10 == 0 {
                // Deliberate ties (2-way / 3-way) to test both InitialSeatOrder and SplitRankWeights.
                let base = (target_sum / 400) * 100;
                let rem = target_sum - base * 4;
                if g % 20 == 0 {
                    [base + rem, base, base, base]
                } else {
                    [
                        base + 12_000 + rem,
                        base + 12_000,
                        base - 12_000,
                        base - 12_000,
                    ]
                }
            } else {
                // Zero-sum Gaussian with std = 12,000 / sqrt(3/4) => per-player std = 12,000.
                let z: [f64; 4] = std::array::from_fn(|_| normal_approx(&mut rng));
                let zm = z.iter().sum::<f64>() * 0.25;
                let scale = 12_000.0 / (0.75_f64).sqrt();
                let mut sc: [i32; 4] = std::array::from_fn(|s| {
                    let v =
                        (rules.start_score as f64 - (kyotaku as f64) * 250.0) + (z[s] - zm) * scale;
                    ((v / 100.0).round() as i32) * 100
                });
                let diff = target_sum - sc.iter().sum::<i32>();
                sc[0] += diff;
                sc
            };
            assert_eq!(
                raw_scores.iter().sum::<i32>() + (kyotaku as i32) * 1000,
                4 * rules.start_score
            );

            let v5 = compute_terminal_v5(&rules, raw_scores, kyotaku);
            let (_, exact_utils) = rules.settle_final_game(raw_scores, kyotaku);
            for s in 0..4 {
                let u_v5 = cond.utility_of_v5(&v5[s], 4);
                max_id_err = max_id_err.max((u_v5 - exact_utils[s]).abs());
                u_norm_all.push((u_v5 as f64) / rms_total);
            }
        }
        let n = u_norm_all.len() as f64;
        let mean = u_norm_all.iter().sum::<f64>() / n;
        let var = u_norm_all
            .iter()
            .map(|x| (x - mean) * (x - mean))
            .sum::<f64>()
            / (n - 1.0);
        let std = var.sqrt();
        eprintln!(
            "[Gate A ⑧] {name}: rms_total={rms_total:.5}, max_id_err={max_id_err:.3e}, mean_norm={mean:.4e}, std_norm={std:.4}"
        );
        assert!(
            max_id_err < 1e-6,
            "{name} utility identity error {max_id_err} (2x score double-count?)"
        );
        assert!(
            (0.90..=1.10).contains(&std),
            "{name} Std(U / rms_total) = {std:.4} outside [0.90, 1.10]"
        );
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn gate_r4_materialize_cache_and_double_buffer_zero_ulp_bit_identity_lock() {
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
        "Gate R4 miniature 6+6 v3 model must have exactly 311 tensors"
    );

    let tmp_root = PathBuf::from(format!(
        "/tmp/janri_gate_r4_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::remove_dir_all(&tmp_root);
    let init_path = tmp_root.join("init_311.safetensors");
    std::fs::create_dir_all(&tmp_root).unwrap();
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
    let tmp_root = std::env::temp_dir().join(format!(
        "janri_multi_alpha_eval_anchor_and_replay_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(&tmp_root).unwrap();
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
