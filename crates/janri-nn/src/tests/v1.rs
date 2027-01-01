use super::*;

#[test]
fn test_v1_param_count_and_real_v1_ppo_checkpoint_compat() {
    let full_v1 = JanriWeights::init(ModelConfig::v1_default(), 42);
    let total_p = full_v1.total_parameters();
    assert!(
        (18_000_000..35_000_000).contains(&total_p),
        "unexpected production V1 param count: {total_p}"
    );
    assert_eq!(full_v1.tensors.len(), 319);

    let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 777);
    let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 12345);
    let actor = match gs.kyoku.phase {
        DecisionPhase::SelfTurn { actor } => actor,
        _ => 0,
    };
    let pub_obs = PublicObs::encode(&gs.kyoku, actor);
    let mask = gs.kyoku.legal_actions(actor);

    let cpu_v1 = PureCpuEngine::new(v1_w.clone());
    let out1 = cpu_v1.forward_single(
        &pub_obs,
        None,
        mask,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );

    let v_sum: f32 = out1.v_dp.iter().sum();
    assert!(v_sum.abs() < 1e-6, "v_dp must be zero-sum, got {v_sum}");

    let adv_expect: f32 = (0..NUM_ACTIONS)
        .map(|a| out1.probs[a] * out1.advantages[a])
        .sum();
    assert!(
        adv_expect.abs() < 1e-6,
        "AdvHead must be policy-centered, got {adv_expect}"
    );

    let mut pub_ks = pub_obs.clone();
    pub_ks.global[62] = 1.0;
    let out_ks = cpu_v1.forward_single(
        &pub_ks,
        None,
        mask,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let max_ks_diff = (0..34)
        .map(|t| (out1.policy_logits[t] - out_ks.policy_logits[t]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_ks_diff > 1e-3,
        "kan_select_head must route 0..=33 independently when at_kan_select == true"
    );

    // Verify real `models/janri_v1_ppo.safetensors` & `models/janri_v1_offline.safetensors` load cleanly.
    for rel in [
        "../../models/janri_v1_ppo.safetensors",
        "../../models/janri_v1_offline.safetensors",
    ] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        if path.exists() {
            let real_v1 = JanriWeights::load_safetensors(&path).unwrap();
            assert_eq!(real_v1.config.generation, ModelGeneration::V1);
            assert_eq!(real_v1.tensors.len(), 319);
            let eng = PureCpuEngine::new(real_v1);
            let out = eng.forward_single(
                &pub_obs,
                None,
                mask,
                RankWeights::TENHOU,
                InferenceGatingConfig::default(),
            );
            let p_sum: f32 = mask.iter().map(|a| out.probs[a.index()]).sum();
            assert!((p_sum - 1.0).abs() < 1e-5);
        }
    }
}

#[test]
fn test_v1_s3_suit_equivariance_end_to_end() {
    let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2026);
    let engine = PureCpuEngine::new(v1_w);

    let perm = [1usize, 0, 2]; // Swap Manzu <-> Pinzu
    let h0_a = HandCounts::from_tenhou_str("23450m67p234s112z").unwrap();
    let h1_a = HandCounts::from_tenhou_str("123m2345p567s334z").unwrap();
    let mk_p = |hand: HandCounts| PlayerState {
        hand,
        is_ippatsu: true,
        ..Default::default()
    };

    let mut ks_a = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        0,
        0,
        0,
        [25000; 4],
        Tile34(1),
        [
            mk_p(h0_a),
            mk_p(h1_a),
            PlayerState::default(),
            PlayerState::default(),
        ],
    );
    ks_a.push_public_event(3, PublicEventKind::Tedashi, Tile34(0), false);
    ks_a.phase = DecisionPhase::Claim {
        discarder: 3,
        tile: Tile34(4),
        is_aka: true,
        is_kakan: false,
        is_ankan: false,
        is_kita: false,
    };
    let ks_b = permute_kyoku_state_s3(&ks_a, perm);

    let pub_a = PublicObs::encode(&ks_a, 0);
    let pub_b = PublicObs::encode(&ks_b, 0);
    let out_a = engine.forward_single(
        &pub_a,
        None,
        ks_a.legal_actions(0),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let out_b = engine.forward_single(
        &pub_b,
        None,
        ks_b.legal_actions(0),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );

    let permuted_logits_a = permute_action_logits(&out_a.policy_logits, perm);
    for a in 0..NUM_ACTIONS {
        assert!((permuted_logits_a[a] - out_b.policy_logits[a]).abs() < 1e-5);
    }
    for r in 0..4 {
        assert!((out_a.v_dp[r] - out_b.v_dp[r]).abs() < 1e-5);
    }
}

#[test]
fn test_v1_optim_schedules_and_pure_cpu_smoke_trainer() {
    let w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 99);
    let (lrs, wds) = OptimGroupConfig::online_rl().build_param_schedules(&w);
    assert_eq!(lrs.len(), w.tensors.len());
    assert_eq!(wds.len(), w.tensors.len());

    for (i, pt) in w.tensors.iter().enumerate() {
        if pt.name == "stem.tile_proj.weight" {
            let expected = 0.88_f64.powi(3);
            assert!((lrs[i] - expected).abs() < 1e-9);
            assert_eq!(wds[i], 0.0);
        } else if pt.name == "value.fc1.weight" {
            assert!((lrs[i] - 8.0).abs() < 1e-9);
            assert!((wds[i] - 1e-4).abs() < 1e-12);
        } else if pt.name.contains("norm") {
            assert_eq!(wds[i], 0.0);
        }
    }

    let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 555);
    let pub_obs = PublicObs::encode(&gs.kyoku, 0);
    let mask = LegalActionMask((1u64 << Action::HORA.0) | (1u64 << Action::PASS.0));

    let smoke = PureCpuSmokeTrainer::new(w);
    let mut batch = SlBatch::with_capacity(2, false);
    let mut target_pi = [0.0f32; NUM_ACTIONS];
    target_pi[Action::HORA.index()] = 1.0;
    batch.push(
        &pub_obs,
        RankWeights::TENHOU,
        mask,
        &target_pi,
        &[0.45, 0.05, -0.15, -0.35],
        &[[0.0; 34]; 3],
        None,
    );
    let m0 = smoke.train_sl_step(&batch, 1.0, 0.5, 1e-2, 1.0, 0.9);
    let m1 = smoke.train_sl_step(&batch, 1.0, 0.5, 1e-2, 1.0, 0.9);
    assert!(m1.policy_loss < m0.policy_loss);
    assert!(m1.value_loss < m0.value_loss);
    let ema_w = smoke.export_ema_weights();
    assert_ne!(
        ema_w.get("policy.special_fc2.bias").unwrap().data,
        smoke
            .export_weights()
            .get("policy.special_fc2.bias")
            .unwrap()
            .data
    );
}

#[test]
fn test_v1_minogashi_gate_and_genbutsu_reach_risk_gating() {
    let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 4242);
    {
        let ab = w.get_mut("adv.special_fc2.bias").unwrap();
        ab.data[Action::PASS.index() - 37] = 2.0;
        ab.data[Action::HORA.index() - 37] = -2.0;
    }
    let cpu = PureCpuEngine::new(w.clone());

    let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 999);
    let mut obs = PublicObs::encode(&gs.kyoku, 0);
    obs.global[47] = 1.0;

    let mut mino_mask = LegalActionMask::EMPTY;
    mino_mask.set(Action::HORA);
    mino_mask.set(Action::PASS);

    let out_no_gate = cpu.forward_single(
        &obs,
        None,
        mino_mask,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let out_with_gate = cpu.forward_single(
        &obs,
        None,
        mino_mask,
        RankWeights::TENHOU,
        InferenceGatingConfig {
            deal_in_risk_penalty: 0.0,
            enable_all_last_minogashi_gate: true,
        },
    );
    assert!(
        out_with_gate.probs[Action::PASS.index()] > out_no_gate.probs[Action::PASS.index()] + 0.05
    );

    let mut risk_obs = obs.clone();
    for opp in 0..3 {
        risk_obs.spatial[(76 + opp) * 34] = 1.0;
        risk_obs.spatial[(76 + opp) * 34 + 1] = 0.0;
    }
    risk_obs.spatial[95 * 34 + 1] = 1.0;

    let mut risk_mask = LegalActionMask::EMPTY;
    risk_mask.set(Action(0));
    risk_mask.set(Action(1));
    risk_mask.set(Action::REACH);

    let base_out = cpu.forward_single(
        &risk_obs,
        None,
        risk_mask,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let gated_out = cpu.forward_single(
        &risk_obs,
        None,
        risk_mask,
        RankWeights::TENHOU,
        InferenceGatingConfig {
            deal_in_risk_penalty: 2.0,
            enable_all_last_minogashi_gate: false,
        },
    );
    assert!((gated_out.policy_logits[0] - base_out.policy_logits[0]).abs() < 1e-6);
    assert!(gated_out.policy_logits[1] < base_out.policy_logits[1] - 1e-3);
    assert!(
        (gated_out.policy_logits[Action::REACH.index()]
            - base_out.policy_logits[Action::REACH.index()]
            - (gated_out.policy_logits[1] - base_out.policy_logits[1]))
            .abs()
            < 1e-6
    );

    #[cfg(feature = "libtorch")]
    {
        let torch_eng = TorchEngine::new(&w, OptimGroupConfig::online_rl(), false, false).unwrap();
        let t_mino = torch_eng.forward_batch(
            std::slice::from_ref(&obs),
            None,
            std::slice::from_ref(&mino_mask),
            &[RankWeights::TENHOU],
            InferenceGatingConfig {
                deal_in_risk_penalty: 1.5,
                enable_all_last_minogashi_gate: true,
            },
        );
        let c_mino = cpu.forward_single(
            &obs,
            None,
            mino_mask,
            RankWeights::TENHOU,
            InferenceGatingConfig {
                deal_in_risk_penalty: 1.5,
                enable_all_last_minogashi_gate: true,
            },
        );
        for a in 0..NUM_ACTIONS {
            assert!((t_mino[0].probs[a] - c_mino.probs[a]).abs() < 1e-5);
        }
    }
}

#[cfg(feature = "libtorch")]
#[test]
fn test_v1_libtorch_vs_pure_cpu_parity_and_sl_mpo_ppo_steps() {
    if matches!(
        std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
        Ok("") | Ok("-1")
    ) {
        assert!(!TorchEngine::cuda_is_available());
    }

    let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 31415);
    let cpu_eng = PureCpuEngine::new(v1_w.clone());
    let torch_eng = TorchEngine::new(&v1_w, OptimGroupConfig::online_rl(), false, false).unwrap();

    let gs1 = GameState::new(RulesetConfig::tenhou_hanchan(), 1001);
    let gs2 = GameState::new(RulesetConfig::m_league(), 2002);
    let pub1 = PublicObs::encode(&gs1.kyoku, 0);
    let mask1 = gs1.kyoku.legal_actions(0);
    let mut pub2 = PublicObs::encode(&gs2.kyoku, 0);
    pub2.global[62] = 1.0;
    let mut mask2 = LegalActionMask::EMPTY;
    mask2.set(Action(2));
    mask2.set(Action(15));

    let pubs = [pub1, pub2];
    let masks = [mask1, mask2];
    let rws = [RankWeights::TENHOU, RankWeights::M_LEAGUE];

    let cpu_outs =
        cpu_eng.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
    let torch_outs =
        torch_eng.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
    for b in 0..2 {
        for a in 0..NUM_ACTIONS {
            assert!((cpu_outs[b].policy_logits[a] - torch_outs[b].policy_logits[a]).abs() < 1e-5);
            assert!((cpu_outs[b].probs[a] - torch_outs[b].probs[a]).abs() < 1e-5);
            assert!((cpu_outs[b].advantages[a] - torch_outs[b].advantages[a]).abs() < 1e-5);
        }
        for r in 0..4 {
            assert!((cpu_outs[b].v_dp[r] - torch_outs[b].v_dp[r]).abs() < 1e-5);
        }
    }

    // V1 SL, MPO, and PPO steps
    let mut sl_batch = SlBatch::with_capacity(1, false);
    let target_act = masks[0].first_action().unwrap().index();
    let mut target_pi = [0.0f32; NUM_ACTIONS];
    target_pi[target_act] = 1.0;
    sl_batch.push(
        &pubs[0],
        RankWeights::TENHOU,
        masks[0],
        &target_pi,
        &[0.30, 0.10, -0.10, -0.30],
        &[[0.0; 34]; 3],
        None,
    );
    let sm0 = torch_eng.train_sl_step(&sl_batch, 1.0, 0.5, 5e-4, 1.0, 0.9);
    let sm1 = torch_eng.train_sl_step(&sl_batch, 1.0, 0.5, 5e-4, 1.0, 0.9);
    assert!(sm1.policy_loss < sm0.policy_loss);

    let mut mpo_batch = MpoBatch::with_capacity(1);
    mpo_batch.push(
        &pubs[0],
        RankWeights::TENHOU,
        masks[0],
        target_act,
        0.75,
        &[0.30, 0.10, -0.10, -0.30],
        &torch_outs[0].masked_log_probs,
    );
    let mm0 = torch_eng.train_mpo_step(&mpo_batch, 4.0, 3e-4, 1.0, 0.9);
    let mm1 = torch_eng.train_mpo_step(&mpo_batch, 4.0, 3e-4, 1.0, 0.9);
    assert!(mm1.adv_loss < mm0.adv_loss);

    let post_out = torch_eng.forward_batch(
        &pubs[..1],
        None,
        &masks[..1],
        &rws[..1],
        InferenceGatingConfig::default(),
    );
    let mut rl_batch = RlBatch::with_capacity(1, false);
    rl_batch.push(
        &pubs[0],
        None,
        RankWeights::TENHOU,
        masks[0],
        target_act,
        post_out[0].masked_log_probs[target_act],
        &post_out[0].masked_log_probs,
        1.25,
        0.12,
        &[0.40, 0.10, -0.15, -0.35],
        true,
        true,
    );
    let rm0 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.0, 5e-5, 1.0, 0.9);
    let rm1 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.0, 5e-5, 1.0, 0.9);
    assert!(rm0.grad_norm.is_finite() && rm1.value_loss < rm0.value_loss);
}

#[cfg(feature = "libtorch")]
#[test]
fn test_v1_multi_device_data_parallel_sl_and_mpo_parity() {
    let init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2026);
    let mut pubs = Vec::new();
    let mut masks = Vec::new();
    for seed in 0..5u64 {
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 50_000 + seed);
        let actor = gs.kyoku.oya;
        pubs.push(PublicObs::encode(&gs.kyoku, actor));
        masks.push(gs.kyoku.legal_actions(actor));
    }

    let mut sl_batch = SlBatch::with_capacity(5, true);
    for i in 0..5 {
        let act = masks[i].first_action().unwrap().index();
        let mut t_pol = [0.0f32; NUM_ACTIONS];
        t_pol[act] = 1.0;
        sl_batch.push(
            &pubs[i],
            RankWeights::TENHOU,
            masks[i],
            &t_pol,
            &[0.25, 0.05, -0.10, -0.20],
            &[[0.0; 34]; 3],
            Some(&[[0.0; 34]; 3]),
        );
    }

    let eng_1 = TorchEngine::new_on_devices(
        &init_w,
        OptimGroupConfig::foundation_sl(),
        false,
        &[0],
        false,
    )
    .unwrap();
    let eng_2 = TorchEngine::new_on_devices(
        &init_w,
        OptimGroupConfig::foundation_sl(),
        false,
        &[0, 1],
        false,
    )
    .unwrap();
    for _ in 0..2 {
        let m1 = eng_1.train_sl_step(&sl_batch, 1.0, 0.5, 3e-4, 1.0, 0.99);
        let m2 = eng_2.train_sl_step(&sl_batch, 1.0, 0.5, 3e-4, 1.0, 0.99);
        assert!((m1.policy_loss - m2.policy_loss).abs() < 1e-5);
        assert!((m1.grad_norm - m2.grad_norm).abs() < 1e-4);
    }
}

#[test]
fn test_v1_rl_batch_parallel_padded_parity() {
    let init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2027);
    let mut pubs = Vec::new();
    let mut masks = Vec::new();
    for seed in 0..3u64 {
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 77_000 + seed);
        let actor = gs.kyoku.oya;
        pubs.push(PublicObs::encode(&gs.kyoku, actor));
        masks.push(gs.kyoku.legal_actions(actor));
    }

    let ref_lp = [-3.0f32; NUM_ACTIONS];
    let target_v = [0.30f32, 0.05, -0.10, -0.25];
    let term_v = [0.40f32, -0.05, -0.15, -0.20];

    let mut unpadded = RlBatch::with_capacity(3, false);
    for i in 0..3 {
        let act = masks[i].first_action().unwrap().index();
        let is_active = i != 1;
        unpadded.push_v2_weighted(
            &pubs[i],
            None,
            RankWeights::TENHOU,
            masks[i],
            act,
            -1.2,
            &ref_lp,
            0.25 * (i as f32 + 1.0),
            0.15 * (i as f32 + 1.0),
            &target_v,
            &term_v,
            0.0,
            0.5,
            is_active,
            is_active,
        );
    }

    let mut padded = RlBatch::with_capacity(64, false);
    padded.pack_v2_parallel(64, 3, false, |i| {
        let act = masks[i].first_action().unwrap().index();
        let is_active = i != 1;
        RlSampleView {
            pub_obs: &pubs[i],
            ora_obs: None,
            rank_weights: RankWeights::TENHOU,
            legal_mask: masks[i],
            action: act,
            old_log_prob: -1.2,
            ref_log_probs: &ref_lp,
            advantage: 0.25 * (i as f32 + 1.0),
            raw_advantage: 0.15 * (i as f32 + 1.0),
            target_v_dp: &target_v,
            terminal_v_dp: &term_v,
            kyoku_net_delta: 0.0,
            kyoku_step_weight: 0.5,
            is_actor_active: is_active,
            is_kl_active: is_active,
        }
    });

    let cpu_a = PureCpuSmokeTrainer::new(init_w.clone());
    let cpu_b = PureCpuSmokeTrainer::new(init_w);
    let cm_a = cpu_a.train_rl_step(&unpadded, 0.18, 0.02, 0.0, 1.5e-5, 1.0, 0.99);
    let cm_b = cpu_b.train_rl_step(&padded, 0.18, 0.02, 0.0, 1.5e-5, 1.0, 0.99);
    assert!((cm_a.policy_loss - cm_b.policy_loss).abs() < 1e-6);
    assert!((cm_a.value_loss - cm_b.value_loss).abs() < 1e-6);
}
