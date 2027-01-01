use super::*;

#[test]
fn test_v2_ftt_param_count_muon_partition_and_safetensors_strip() {
    let full_v2 = JanriWeights::init(ModelConfig::v2_default(), 2026);
    assert_eq!(full_v2.config.v2_arch_version, 3);
    let total_p = full_v2.total_parameters();
    assert_eq!(
        total_p, 69_914_616,
        "unexpected production V3 FTT + 6-layer OD=512 Q_oracle param count: {total_p}"
    );

    // Verify strict `Muon` vs `AdamW` parameter partition.
    // Stripped deployment checkpoint retains exact `198` tensors and `48,167,795` parameters.
    let stripped_v2 = full_v2.strip_oracle_critic();
    assert_eq!(stripped_v2.tensors.len(), 198);
    assert_eq!(
        stripped_v2.total_parameters(),
        48_167_795,
        "deployment-stripped V3 FTT param count must match spec (48,167,795)"
    );
    let mut actor_muon_count = 0usize;
    let mut critic_muon_count = 0usize;
    let mut qkv_chunk_count = 0usize;
    for pt in &full_v2.tensors {
        let mkind = JanriWeights::muon_param_kind(&pt.name, &full_v2.config);
        if let Some(mk) = mkind {
            let in_actor_blk =
                pt.name.starts_with("ftt.blocks.") && !pt.name.ends_with(".cond_gb.weight");
            let in_oracle_blk = pt.name.starts_with("ftt.q_oracle.blocks.")
                && !pt.name.ends_with(".cond_gb.weight");
            assert!(
                in_actor_blk || in_oracle_blk,
                "Muon must ONLY touch internal FTT / Q_oracle block 2D matrices, got {}",
                pt.name
            );
            if in_actor_blk {
                actor_muon_count += 1;
            } else {
                critic_muon_count += 1;
            }
            assert_eq!(pt.shape.len(), 2);
            if let MuonParamKind::QkvChunks {
                q_rows,
                k_rows,
                v_rows,
            } = mk
            {
                qkv_chunk_count += 1;
                assert_eq!(q_rows + k_rows + v_rows, pt.shape[0]);
                if pt.name.contains(".temporal.qkv.") {
                    assert_eq!((q_rows, k_rows, v_rows), (384, 128, 128));
                } else {
                    assert_eq!((q_rows, k_rows, v_rows), (512, 512, 512));
                }
            }
        } else {
            // Embeddings, 1D norms/biases, conditioning/stems, and all readout/value/aux heads must be in AdamW.
            if pt.name.starts_with("ftt.embed.")
                || pt.name.starts_with("ftt.readout.")
                || pt.name.starts_with("ftt.q_oracle.embed.")
                || pt.name.starts_with("ftt.q_oracle.cond.")
                || pt.name.starts_with("ftt.q_oracle.v_")
                || pt.name.starts_with("ftt.q_oracle.a_")
                || pt.name.starts_with("ftt.table_value.")
                || pt.name.starts_with("ftt.pub_value.")
                || pt.name.starts_with("ftt.aux.")
            {
                assert!(mkind.is_none());
            }
        }
    }
    assert_eq!(actor_muon_count, 6 * 12);
    assert_eq!(critic_muon_count, 6 * 6);
    assert_eq!(qkv_chunk_count, 6 * 3 + 6 * 2);

    // Verify `.safetensors` F32 & BF16 save/load + `strip_oracle_critic` (`ftt.q_oracle.*` stripped)
    let tiny_v2 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 777);
    assert_eq!(tiny_v2.config.v2_arch_version, 3);
    assert!(tiny_v2.config.has_oracle_critic);
    assert!(tiny_v2.get("ftt.q_oracle.a_tile.weight").is_some());

    let tmp_dir = std::env::temp_dir().join("janri_nn_v2_ftt_st");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let f32_path = tmp_dir.join("ftt_v2_f32.safetensors");
    let bf16_deploy_path = tmp_dir.join("ftt_v2_deploy_bf16.safetensors");

    tiny_v2
        .save_safetensors(&f32_path, SafetensorsDtype::F32, false)
        .unwrap();
    let reloaded_f32 = JanriWeights::load_safetensors(&f32_path).unwrap();
    assert!(reloaded_f32.config.has_oracle_critic);
    assert_eq!(reloaded_f32.tensors, tiny_v2.tensors);

    tiny_v2
        .save_safetensors(&bf16_deploy_path, SafetensorsDtype::BF16, true)
        .unwrap();
    let mut reloaded_deploy = JanriWeights::load_safetensors(&bf16_deploy_path).unwrap();
    assert!(!reloaded_deploy.config.has_oracle_critic);
    assert!(reloaded_deploy.get("ftt.q_oracle.a_tile.weight").is_none());
    assert!(reloaded_deploy.ensure_oracle_critic(999).unwrap());
    assert!(reloaded_deploy.config.has_oracle_critic);
    assert_eq!(reloaded_deploy.tensors.len(), tiny_v2.tensors.len());

    // Hard-reject legacy V2 `.safetensors` (`v2_arch_version == 0`), including 198-tensor
    // stripped deployment weights that share identical Actor tensor shapes
    {
        let mut legacy_full = tiny_v2.clone();
        legacy_full.config.v2_arch_version = 0;
        let legacy_full_bytes = legacy_full
            .to_safetensors_bytes(SafetensorsDtype::F32, false)
            .unwrap();
        assert!(
            JanriWeights::load_safetensors_from_bytes(&legacy_full_bytes).is_err(),
            "legacy v2_arch_version=0 full checkpoint must be hard-rejected"
        );

        let mut legacy_stripped = full_v2.strip_oracle_critic();
        assert_eq!(legacy_stripped.tensors.len(), 198);
        legacy_stripped.config.v2_arch_version = 0;
        let legacy_stripped_bytes = legacy_stripped
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        assert!(
            JanriWeights::load_safetensors_from_bytes(&legacy_stripped_bytes).is_err(),
            "legacy v2_arch_version=0 198-tensor stripped checkpoint must be hard-rejected"
        );
        assert!(
            legacy_stripped.ensure_oracle_critic(123).is_err(),
            "ensure_oracle_critic must hard-reject v2_arch_version != 3"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_v2_param_locks_bf16_fp32_preservation_ring_ora_guard_and_ffi_safety() {
    // 1. Lock exact production `ModelConfig::v2_default()` parameter counts to `hyperparameters.md`:
    let w_full = JanriWeights::init(ModelConfig::v2_default(), 42);
    let w_stripped = w_full.strip_oracle_critic();
    assert_eq!(w_full.total_parameters(), 69_914_616);
    assert_eq!(w_stripped.total_parameters(), 48_167_795);

    // 2. `SafetensorsDtype::BF16` preserves 1D norm/bias vectors AND V2 `pf(...)` 2D
    //    readout/embed/cond_gb/rel_bias matrices in lossless `FP32` while compressing
    //    backbone `pc(...)` FFN/QKV matrices to `BF16`:
    let mut w_1d = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 888);
    let exact_sub_bf16_val = 1.000_123_4_f32; // differs from 1.0 by 1.2e-4 << BF16 step 7.8e-3
    for exact_name in [
        "ftt.blocks.0.pre_spatial.q_norm.weight",
        "ftt.readout.tile.weight",
        "ftt.readout.global.weight",
        "ftt.embed.cell",
        "ftt.cond.fc1.weight",
        "ftt.blocks.0.cond_gb.weight",
        "ftt.blocks.0.pre_spatial.rel_bias",
        "ftt.output_cond_gb.weight",
    ] {
        w_1d.get_mut(exact_name).unwrap().data[0] = exact_sub_bf16_val;
    }
    w_1d.get_mut("ftt.blocks.0.post_ffn.up.weight")
        .unwrap()
        .data[0] = exact_sub_bf16_val;
    let bf16_bytes = w_1d
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .unwrap();
    let w_1d_loaded = JanriWeights::load_safetensors_from_bytes(&bf16_bytes).unwrap();
    for exact_name in [
        "ftt.blocks.0.pre_spatial.q_norm.weight",
        "ftt.readout.tile.weight",
        "ftt.readout.global.weight",
        "ftt.embed.cell",
        "ftt.cond.fc1.weight",
        "ftt.blocks.0.cond_gb.weight",
        "ftt.blocks.0.pre_spatial.rel_bias",
        "ftt.output_cond_gb.weight",
    ] {
        assert_eq!(
            w_1d_loaded.get(exact_name).unwrap().data[0].to_bits(),
            exact_sub_bf16_val.to_bits(),
            "V2 pf(...) tensor '{exact_name}' must remain lossless FP32 inside SafetensorsDtype::BF16!"
        );
    }
    assert_ne!(
        w_1d_loaded
            .get("ftt.blocks.0.post_ffn.up.weight")
            .unwrap()
            .data[0]
            .to_bits(),
        exact_sub_bf16_val.to_bits(),
        "Backbone pc(...) FFN matrix must still compress to BF16 inside SafetensorsDtype::BF16!"
    );

    // 2b. `V2RingHistory` independent `ora_total_steps` guard:
    //     Advancing 1 committed step with `ora_obs = None` and then passing `ora_obs = Some`
    //     mid-kyoku must fail with explicit desynchronization assertion on BOTH PureCpu & LibTorch
    {
        use janri_core::{GameState, RulesetConfig, V2Action, V2LegalMask};
        use janri_obs::V2OracleHandsView;

        let mut cfg_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg_ora.has_oracle_critic = true;
        let w_ora = JanriWeights::init(cfg_ora, 912);
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 31415);
        let obs = V2EntityObs::encode(
            &gs.kyoku,
            0,
            V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
        let mut m = V2LegalMask::EMPTY;
        m.set(V2Action(0));

        let cpu_e = InferenceEngine::new_pure_cpu(w_ora.clone());
        let mut cpu_r = cpu_e.v2_new_ring();
        let _ = cpu_e.v2_forward_with_ring(
            &mut cpu_r,
            &obs,
            None,
            m,
            V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        assert_eq!(cpu_r.total_steps(), 1);
        assert_eq!(cpu_r.ora_total_steps(), 0);
        let cpu_desync = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut r2 = cpu_r.clone();
            let _ = cpu_e.v2_forward_with_ring(
                &mut r2,
                &obs,
                Some(&ora),
                m,
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
        }));
        assert!(
            cpu_desync.is_err(),
            "PureCpuEngine must reject mid-kyoku None->Some ora_obs desync"
        );

        #[cfg(feature = "libtorch")]
        {
            let use_cuda = TorchEngine::cuda_is_available();
            let th_e = InferenceEngine::from_weights(w_ora, use_cuda, false).unwrap();
            let mut th_r = th_e.v2_new_ring();
            let _ = th_e.v2_forward_with_ring(
                &mut th_r,
                &obs,
                None,
                m,
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            assert_eq!(th_r.total_steps(), 1);
            assert_eq!(th_r.ora_total_steps(), 0);
            let th_desync = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut r2 = th_r.clone();
                let _ = th_e.v2_forward_with_ring(
                    &mut r2,
                    &obs,
                    Some(&ora),
                    m,
                    V2RewardCond::TENHOU_ORIGIN,
                    true,
                );
            }));
            assert!(
                th_desync.is_err(),
                "TorchEngine must reject mid-kyoku None->Some ora_obs desync"
            );
        }
    }

    // 3. LibTorch C++ FFI regression checks:
    #[cfg(feature = "libtorch")]
    {
        use janri_core::{GameState, RulesetConfig, V2Action, V2LegalMask};

        let use_cuda = TorchEngine::cuda_is_available();
        let game = GameState::new(RulesetConfig::tenhou_hanchan(), 2026);
        let obs = V2EntityObs::encode(
            &game.kyoku,
            0,
            V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let mut mask = V2LegalMask::EMPTY;
        mask.set(V2Action(0));
        mask.set(V2Action(20));

        // 3a. Sub-BF16 perturbation (`+0.002`) in `q_norm.weight` must change BF16 forward logits.
        let w_base = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 901)
            .strip_oracle_critic();
        let mut w_pert = w_base.clone();
        for v in &mut w_pert
            .get_mut("ftt.blocks.0.pre_spatial.q_norm.weight")
            .unwrap()
            .data
        {
            *v += 0.002; // 1.000 vs 1.002 both round to 1.0 in BF16 if weight_fp32 were cast to BF16 first
        }
        let eng_a = InferenceEngine::from_weights(w_base.clone(), use_cuda, true).unwrap();
        let eng_b = InferenceEngine::from_weights(w_pert.clone(), use_cuda, true).unwrap();
        let mut ra = eng_a.v2_new_ring();
        let mut rb = eng_b.v2_new_ring();
        let oa = eng_a.v2_forward_with_ring(
            &mut ra,
            &obs,
            None,
            mask,
            V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let ob = eng_b.v2_forward_with_ring(
            &mut rb,
            &obs,
            None,
            mask,
            V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let max_diff = (oa.policy_logits[0] - ob.policy_logits[0])
            .abs()
            .max((oa.policy_logits[20] - ob.policy_logits[20]).abs());
        assert!(
            max_diff > 1e-6,
            "rmsnorm_fp32 in BF16 mode quantized weight_fp32 before multiplication (max_diff={max_diff})"
        );

        // 3b. `TorchEngine::v2_sync_weights_from` must refresh `bf16_infer_params`.
        let dst_te = TorchEngine::new_infer(&w_base, use_cuda, true).unwrap();
        let mut w_big = w_base.clone();
        for v in &mut w_big
            .get_mut("ftt.blocks.0.post_ffn.up.weight")
            .unwrap()
            .data
        {
            *v *= -2.5;
        }
        let src_te = TorchEngine::new_infer(&w_big, use_cuda, true).unwrap();
        dst_te.v2_pool_reset_slots(&[0]);
        let before_sync = dst_te.v2_pool_forward_batch(
            &[0],
            false,
            std::slice::from_ref(&obs),
            None,
            &[mask],
            &[V2RewardCond::TENHOU_ORIGIN],
        );
        dst_te.v2_sync_weights_from(&src_te);
        let after_sync = dst_te.v2_pool_forward_batch(
            &[0],
            false,
            std::slice::from_ref(&obs),
            None,
            &[mask],
            &[V2RewardCond::TENHOU_ORIGIN],
        );
        assert!(
            (before_sync[0].policy_logits[0] - after_sync[0].policy_logits[0]).abs() > 1e-4,
            "v2_sync_weights_from failed to refresh bf16_infer_params!"
        );

        // 3c. C++ `TORCH_CHECK` on duplicate `slot_ids` with `commit = true`
        //     Must be caught at the `extern "C"` boundary and converted into a catchable Rust panic.
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = dst_te.v2_pool_forward_batch(
                &[0, 0],
                true,
                &[obs, obs],
                None,
                &[mask, mask],
                &[V2RewardCond::TENHOU_ORIGIN, V2RewardCond::TENHOU_ORIGIN],
            );
        }));
        let err_payload =
            caught.expect_err("duplicate slot_ids with commit=true must panic cleanly");
        let msg = if let Some(s) = err_payload.downcast_ref::<String>() {
            s.as_str()
        } else if let Some(s) = err_payload.downcast_ref::<&str>() {
            s
        } else {
            ""
        };
        assert!(
            msg.contains("duplicate slot_id"),
            "expected caught C++ FFI error mentioning 'duplicate slot_id', got: {msg}"
        );
    }
}
