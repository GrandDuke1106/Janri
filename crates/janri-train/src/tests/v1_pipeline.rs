use super::*;

#[test]
fn test_v1_jshard_pack_s3_augmentation_sl_and_mpo() {
    let tmp = unique_test_dir("jshard_sl_mpo");
    let raw_dir = tmp.join("raw_logs");
    let train_shards_dir = tmp.join("shards_train");
    let val_shards_dir = tmp.join("shards_val");
    std::fs::create_dir_all(&raw_dir).unwrap();

    let rules = RulesetConfig::tenhou_hanchan();
    let game1_jsonl = generate_verified_complete_mjson_game(101, rules);
    let game2_jsonl = generate_verified_complete_mjson_game(202, rules);

    // Game 1: plain `.mjson` with valid 2023 Tenhou Phoenix Hanchan (`00a9`) filename
    let p1 = raw_dir.join("2023061512gm-00a9-0000-11111111.mjson");
    std::fs::write(&p1, &game1_jsonl).unwrap();

    // Game 2: gzipped `.mjson.gz` (testing magic-byte `0x1f 0x8b` auto-detection & chronological 2024 val split)
    let p2 = raw_dir.join("2024082018gm-00a9-0000-22222222.mjson.gz");
    {
        let f = std::fs::File::create(&p2).unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(game2_jsonl.as_bytes()).unwrap();
        gz.finish().unwrap();
    }

    // Game 3: non-Phoenix (`0029`) should be filtered when `require_tenhou_phoenix == true`
    let p_non_phx = raw_dir.join("2024010100gm-0029-0000-33333333.mjson");
    std::fs::write(&p_non_phx, &game1_jsonl).unwrap();

    // Game 4: truncated incomplete game (`EndGame` missing) should be rejected cleanly
    let p_incomplete = raw_dir.join("2023090100gm-00a9-0000-44444444.mjson");
    let truncated: String = game1_jsonl.lines().take(25).collect::<Vec<_>>().join("\n");
    std::fs::write(&p_incomplete, truncated).unwrap();

    let pack_cfg = ShardPackConfig {
        input_paths: vec![raw_dir.clone()],
        train_out_dir: train_shards_dir.clone(),
        val_out_dir: Some(val_shards_dir.clone()),
        records_per_shard: 128,
        require_tenhou_phoenix: true,
        min_year: Some(2023),
        max_year: Some(2024),
        val_split_ratio: 0.34, // 3 accepted Phoenix files (2023 valid, 2023 incomplete, 2024 valid) -> tail 1 (2024) in val
        chronological: true,
        rules,
    };
    let pack_rep = pack_mjson_to_jshards(&pack_cfg).unwrap();
    assert_eq!(pack_rep.files_scanned, 4);
    assert_eq!(pack_rep.files_filtered_meta, 1);
    assert_eq!(pack_rep.files_skipped_incomplete, 1);
    assert_eq!(pack_rep.train_games, 1);
    assert_eq!(pack_rep.val_games, 1);
    assert!(pack_rep.train_records > 50);
    assert!(pack_rep.val_records > 50);

    // Verify `ShardReader` round-trip bit-identity & GRP zero-sum invariant (`sum(grp_v_dp) == 0.0`)
    let expected_g1 = extract_game_shard_records(&p1, rules).unwrap().unwrap();
    let loaded_train = load_all_shard_records(std::slice::from_ref(&train_shards_dir)).unwrap();
    assert_eq!(loaded_train.len(), expected_g1.len());
    assert_eq!(loaded_train, expected_g1);

    for rec in &loaded_train {
        assert!(rec.legal_mask.count_ones() >= 2);
        assert_ne!(rec.legal_mask & (1u64 << rec.chosen_action), 0);
        let sum_grp: f32 = rec.grp_v_dp.iter().sum();
        assert!(
            sum_grp.abs() < 1e-6,
            "grp_v_dp must be zero-sum, got {sum_grp}"
        );
    }

    // Verify $S_3$ `apply_suit_augmentation_to_record` commutes 100% with `Janri v1` forward pass.
    let v1_test_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 77);
    let cpu_v1 = PureCpuEngine::new(v1_test_w);
    let sample_rec = &loaded_train[0];
    let perm = [2, 0, 1];
    let aug_rec = apply_suit_augmentation_to_record(sample_rec, perm);
    assert_ne!(aug_rec.legal_mask & (1u64 << aug_rec.chosen_action), 0);

    let out_orig = cpu_v1.forward_single(
        &sample_rec.pub_obs,
        None,
        sample_rec.legal_action_mask(),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let out_aug = cpu_v1.forward_single(
        &aug_rec.pub_obs,
        None,
        aug_rec.legal_action_mask(),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );
    let perm_probs = permute_action_logits(&out_orig.probs, perm);
    for (a, (&pp, &ap)) in perm_probs.iter().zip(out_aug.probs.iter()).enumerate() {
        assert!(
            (pp - ap).abs() < 1e-5,
            "S_3 augmented ShardRecord policy mismatch at action {a}"
        );
    }
    let w_orig = sample_rec.decode_opp_active_wait();
    let w_aug = aug_rec.decode_opp_active_wait();
    for (row_orig, row_aug) in w_orig.iter().zip(w_aug.iter()) {
        for (t, &orig_val) in row_orig.iter().enumerate() {
            assert_eq!(orig_val, row_aug[permute_tile34(t, perm)]);
        }
    }

    // Run Stage 2/3 Foundation SL (`run_v1_sl`) with small `stream_buffer_records = 16` (< total_records)
    // to exercise multi-chunk streaming wrap-around & streaming validation
    let sl_out_path = tmp.join("janri_v1_sl.safetensors");
    let sl_cfg = V1SlConfig {
        shard_paths: vec![train_shards_dir.clone()],
        val_shard_paths: vec![val_shards_dir.clone()],
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V1),
        batch_size: 32,
        stream_buffer_records: 16,
        peak_lr: 1e-3,
        min_lr: 3e-4,
        warmup_steps: 1,
        max_steps: 6,
        suit_augment: true,
        allow_pure_cpu_smoke: true,
        output_path: sl_out_path.clone(),
        ..Default::default()
    };
    let sl_rep = run_v1_sl(&sl_cfg).unwrap();
    assert_eq!(sl_rep.records_loaded, loaded_train.len());
    assert_eq!(sl_rep.steps_completed, 6);
    assert!(sl_rep.val_policy_nll.unwrap().is_finite());
    assert!(sl_out_path.is_file());

    // Run Stage 4 Offline MPO (`run_v1_mpo`) anchored on `v1_sl.safetensors` with `stream_buffer_records = 16`
    let mpo_out_path = tmp.join("janri_v1_offline.safetensors");
    let mpo_cfg = V1MpoConfig {
        shard_paths: vec![train_shards_dir],
        sl_anchor_path: sl_out_path,
        batch_size: 32,
        stream_buffer_records: 16,
        peak_lr: 5e-4,
        min_lr: 2e-4,
        warmup_steps: 1,
        max_steps: 6,
        suit_augment: true,
        allow_pure_cpu_smoke: true,
        output_path: mpo_out_path.clone(),
        ..Default::default()
    };
    let mpo_rep = run_v1_mpo(&mpo_cfg).unwrap();
    assert_eq!(mpo_rep.steps_completed, 6);
    assert!(mpo_rep.final_metrics.mpo_policy_loss.is_finite());
    assert!(mpo_rep.final_metrics.adv_loss.is_finite());
    let loaded_mpo = JanriWeights::load_safetensors(&mpo_out_path).unwrap();
    assert_eq!(loaded_mpo.config.generation, ModelGeneration::V1);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v1_rnad_gae_micro_step_invariance() {
    let rw = RankWeights::OPENSKILL;
    let term_v_dp = [0.75, -0.25, -0.25, -0.25];
    let final_u = rw.0[0] * 0.75 - rw.0[1] * 0.25 - rw.0[2] * 0.25 - rw.0[3] * 0.25;

    let mk_step = |action: Action,
                   is_micro_followup: bool,
                   beh_lp: f32,
                   ref_lp_on_act: f32,
                   v_pub: [f32; 4],
                   v_ora: [f32; 4]|
     -> StepRecord {
        let mut mask = LegalActionMask::EMPTY;
        mask.set(action);
        mask.set(Action::PASS);
        let mut ref_log_probs = [f32::NEG_INFINITY; NUM_ACTIONS];
        ref_log_probs[action.index()] = ref_lp_on_act;
        ref_log_probs[Action::PASS.index()] = -1.0;
        StepRecord {
            game_id: 1,
            seat: 0,
            kyoku_seq: 0,
            is_micro_followup,
            is_forced: false,
            pub_obs: PublicObs::default(),
            ora_obs: None,
            rank_weights: rw,
            legal_mask: mask,
            action,
            behavior_log_prob: beh_lp,
            ref_log_probs,
            v_public_pred: v_pub,
            v_oracle_pred: Some(v_ora),
            kyoku_net_delta: 0.0,
            post_kyoku_table_v_dp: None,
            terminal_v_dp: term_v_dp,
            terminal_utility: final_u,
        }
    };

    let s_turn0 = mk_step(
        Action(3),
        false,
        -0.50,
        -1.20,
        [0.10, 0.05, -0.05, -0.10],
        [0.20, 0.00, -0.05, -0.15],
    );
    let s_turn1_chi = mk_step(
        Action::CHI_LOW,
        false,
        -0.30,
        -1.80, // Non-zero KL on Chi trigger
        [0.15, 0.05, -0.10, -0.10],
        [0.25, 0.05, -0.10, -0.20],
    );
    // Second half of Turn 1 (`MeldDiscard`): `is_micro_followup = true` with LARGE non-zero KL (`-0.1` vs `-4.5`)
    // and distinct intermediate value estimates (`v_pub`, `v_ora`)
    let s_turn1_meld_discard = mk_step(
        Action(12),
        true,
        -0.10,
        -4.50,
        [0.40, -0.10, -0.10, -0.20],
        [0.50, -0.10, -0.15, -0.25],
    );
    let s_turn2 = mk_step(
        Action(20),
        false,
        -0.40,
        -0.90,
        [0.30, 0.00, -0.10, -0.20],
        [0.35, 0.05, -0.15, -0.25],
    );

    let ep_two_step = PlayerEpisode {
        game_id: 1,
        seat: 0,
        rank_weights: rw,
        final_rank: 0,
        final_utility: final_u,
        steps: vec![
            s_turn0.clone(),
            s_turn1_chi.clone(),
            s_turn1_meld_discard.clone(),
            s_turn2.clone(),
        ],
    };

    let ep_single_step = PlayerEpisode {
        game_id: 1,
        seat: 0,
        rank_weights: rw,
        final_rank: 0,
        final_utility: final_u,
        steps: vec![s_turn0, s_turn1_chi, s_turn2],
    };

    let gamma = 0.99;
    let gae_lambda = 0.95;
    let oracle_alpha = 0.4;

    let (adv_two, tv_two) = compute_rnad_gae_episode(&ep_two_step, gamma, gae_lambda, oracle_alpha);
    let (adv_one, tv_one) =
        compute_rnad_gae_episode(&ep_single_step, gamma, gae_lambda, oracle_alpha);

    // Turn 0 (`idx 0`) and Turn 1 entry (`idx 1`) must telescope intermediate micro-state value estimates
    // with 0.0 extra GAE discounting across the `is_micro_followup` `MeldDiscard` step
    assert!(
        (adv_two[0] - adv_one[0]).abs() < 1e-6,
        "Turn 0 R-NaD GAE violated micro-step invariance: two_step={} vs single_step={}",
        adv_two[0],
        adv_one[0]
    );
    assert!(
        (adv_two[1] - adv_one[1]).abs() < 1e-6,
        "Turn 1 entry R-NaD GAE violated micro-step invariance: two_step={} vs single_step={}",
        adv_two[1],
        adv_one[1]
    );
    assert!((adv_two[3] - adv_one[2]).abs() < 1e-6);

    // Also verify 4-rank Critic targets `target_v_dps` are micro-step invariant AND strictly zero-sum.
    for r in 0..4 {
        assert!((tv_two[0][r] - tv_one[0][r]).abs() < 1e-6);
        assert!((tv_two[1][r] - tv_one[1][r]).abs() < 1e-6);
    }
    for tv in &tv_two {
        let s: f32 = tv.iter().sum();
        assert!(s.abs() < 1e-6, "target_v_dp must be zero-sum, got {s}");
    }

    // Counterfactual sanity check: if `is_micro_followup` were `false`, intermediate `v_mix` & discounting WOULD alter Turn 0.
    let mut ep_unmasked = ep_two_step.clone();
    ep_unmasked.steps[2].is_micro_followup = false;
    let (adv_unmasked, _) = compute_rnad_gae_episode(&ep_unmasked, gamma, gae_lambda, oracle_alpha);
    assert!(
        (adv_unmasked[0] - adv_two[0]).abs() > 1e-4,
        "non-micro step must alter upstream GAE when gamma < 1 or lambda < 1"
    );

    // Also verify V1 local analytical magnet KL protection: every non-forced state (including `is_micro_followup`)
    // receives local analytical KL (`is_kl_active = !st.is_forced`), while forced steps (`is_forced = true`) incur 0.0 KL
    let test_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 31337);
    let tr_a = janri_nn::TrainEngine::new(
        &test_w,
        janri_nn::OptimGroupConfig::online_rl(),
        false,
        false,
        true,
    )
    .unwrap();

    let mut forced_step = ep_two_step.steps[0].clone();
    forced_step.is_forced = true;
    let mut b_forced = janri_nn::RlBatch::with_capacity(1, false);
    b_forced.push(
        &forced_step.pub_obs,
        None,
        forced_step.rank_weights,
        forced_step.legal_mask,
        forced_step.action.index(),
        forced_step.behavior_log_prob,
        &forced_step.ref_log_probs,
        0.0,
        0.0,
        &term_v_dp,
        !forced_step.is_forced,
        !forced_step.is_forced,
    );
    let m_forced = tr_a.train_rl_step(&b_forced, 0.18, 0.014, 0.0, 0.0, 1.0, 1.0);
    assert_eq!(m_forced.kl_div, 0.0, "forced step must incur zero KL");

    let mut b_micro = janri_nn::RlBatch::with_capacity(1, false);
    let micro_st = &ep_two_step.steps[2];
    b_micro.push(
        &micro_st.pub_obs,
        None,
        micro_st.rank_weights,
        micro_st.legal_mask,
        micro_st.action.index(),
        micro_st.behavior_log_prob,
        &micro_st.ref_log_probs,
        adv_two[2],
        adv_two[2],
        &term_v_dp,
        !micro_st.is_forced,
        !micro_st.is_forced,
    );
    let m_micro = tr_a.train_rl_step(&b_micro, 0.18, 0.014, 0.0, 0.0, 1.0, 1.0);
    assert!(
        m_micro.kl_div > 0.0,
        "non-forced micro-followup state must receive local analytical KL anchor protection"
    );
}

#[test]
fn test_end_to_end_v1_to_v2_vrpo_distill_resume_and_model_soup() {
    // Verify optimizer schedules & glob matcher first
    let cos = CosineLrSchedule::new(6e-4, 6e-5, 10, 100);
    assert!((cos.lr_at(0) - 6e-5).abs() < 1e-7);
    assert!((cos.lr_at(9) - 6e-4).abs() < 1e-7);
    assert!((cos.lr_at(10) - 6e-4).abs() < 1e-7);
    assert!((cos.lr_at(100) - 6e-5).abs() < 1e-7);

    let cool = RlCooldownSchedule::default();
    assert!((cool.lr_scale_at(0.0) - 1.0).abs() < 1e-6);
    assert!((cool.lr_scale_at(0.85) - 1.0).abs() < 1e-6);
    assert!((cool.lr_scale_at(1.0) - 0.20).abs() < 1e-6);
    assert!((cool.ema_decay_at(0.50) - 0.999).abs() < 1e-7);
    assert!((cool.ema_decay_at(1.0) - 0.9999).abs() < 1e-7);
    assert!(matches_glob_pattern(
        "tail_epoch_0003.safetensors",
        "tail_*.safetensors"
    ));
    assert!(!matches_glob_pattern(
        "head_epoch_0003.safetensors",
        "tail_*.safetensors"
    ));

    let tmp = unique_test_dir("e2e_ppo_vrpo_soup");
    let v1_ppo_path = tmp.join("janri_v1_ppo.safetensors");
    let v2_ckpt_dir = tmp.join("v2_ckpt");
    let v2_vrpo_path = tmp.join("janri_v2_vrpo.safetensors");
    let v2_deploy_path = tmp.join("janri_v2_deploy.safetensors");

    // 1) Run `Janri v1` Online KL-PPO (`tiny_smoke(V1)`) -> exports `janri_v1_ppo.safetensors`
    let ppo_cfg = V1PpoConfig {
        init_weights_path: None,
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V1),
        epochs: 2,
        games_per_epoch: 1,
        batch_size: 64,
        ppo_epochs_per_rollout: 1,
        league_snapshot_interval: 1,
        allow_pure_cpu_smoke: true,
        seed: 404,
        output_path: v1_ppo_path.clone(),
        ..Default::default()
    };
    let ppo_rep = run_v1_ppo(&ppo_cfg).unwrap();
    assert_eq!(ppo_rep.epochs_completed, 2);
    assert_eq!(ppo_rep.total_games, 2);
    assert!(ppo_rep.total_rl_steps >= 2);
    assert!(v1_ppo_path.is_file());

    // 2) Run `Janri v2` (`tiny_smoke(V2)`) across Stage B -> Stage C:
    //    - Epoch 1: Stage B Frozen-Actor Critic Warmup (`Q_oracle` + `TableValueHead` + `AuxHidden`)
    //    - Epochs 2..=3: Stage C Pure Self-Play Whole-Table `VRPO` (`t_stable = 1` -> Epoch 3 saves 1st tail ckpt)
    let vrpo_part1 = V2VrpoConfig {
        init_weights_path: None,
        warmup_critic_epochs: 1,
        t_stable: 1,
        tail_save_interval: 1,
        epochs: 3,
        games_per_epoch: 1,
        microbatch_kyokus: 4,
        actor_macro_steps: 2,
        critic_macro_steps: 2,
        ppo_epochs_per_rollout: 1,
        critic_passes: 2,
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        allow_pure_cpu_smoke: true,
        seed: 505,
        eval_anchor_path: Some(v1_ppo_path.clone()),
        eval_interval: 3,
        eval_wall_sets: 1,
        eval_rulesets: vec![(
            "tenhou-hanchan".to_string(),
            RulesetConfig::tenhou_hanchan(),
        )],
        checkpoint_interval: 1,
        save_dir: Some(v2_ckpt_dir.clone()),
        output_path: v2_vrpo_path.clone(),
        verify_epoch_state_locks: true,
        ..Default::default()
    };
    let rep1 = run_v2_vrpo(&vrpo_part1).unwrap();
    assert_eq!(rep1.epochs_completed, 3);
    assert_eq!(rep1.critic_warmup_epochs_run, 1);
    assert_eq!(rep1.vrpo_rl_epochs_run, 2);
    assert_eq!(
        rep1.last_pre_step1_q_oracle_hash,
        rep1.last_post_step1_q_oracle_hash
    );
    assert!(rep1.last_pre_step1_q_oracle_hash.is_some());
    assert!(rep1.final_metrics.policy_loss.is_finite());
    assert!(rep1.final_metrics.q_oracle_loss.is_finite());
    assert!(rep1.final_metrics.table_value_loss.is_finite());
    assert!(rep1.final_metrics.policy_entropy > 0.0);
    assert!(rl_resume_meta_path(&v2_ckpt_dir).is_file());
    assert!(v2_ckpt_dir.join("latest_deploy_bf16.safetensors").is_file());

    // 3) Resume from `<v2_ckpt_dir>/resume` extending `epochs = 4` (adding a second tail checkpoint)
    let vrpo_part2 = V2VrpoConfig {
        epochs: 4,
        resume: true,
        ..vrpo_part1
    };
    let rep2 = run_v2_vrpo(&vrpo_part2).unwrap();
    assert_eq!(rep2.epochs_completed, 4);
    assert_eq!(rep2.vrpo_rl_epochs_run, 1);
    assert_eq!(rep2.tail_checkpoints_saved.len(), 2);

    // Verify `metrics.jsonl` preserved epochs 1..=3 and appended epoch 4 + cross-gen eval + events.
    let jsonl_path = v2_ckpt_dir.join("metrics.jsonl");
    let html_path = v2_ckpt_dir.join("dashboard.html");
    assert!(jsonl_path.is_file());
    assert!(html_path.is_file());
    let jsonl_text = std::fs::read_to_string(&jsonl_path).unwrap();
    let parsed_recs: Vec<TelemetryRecord> = jsonl_text
        .lines()
        .map(|l| serde_json::from_str::<TelemetryRecord>(l).unwrap())
        .collect();
    let train_epochs: Vec<usize> = parsed_recs
        .iter()
        .filter_map(|r| match r {
            TelemetryRecord::Train { epoch, .. } => *epoch,
            _ => None,
        })
        .collect();
    assert_eq!(train_epochs, vec![1, 2, 3, 4]);
    assert!(parsed_recs.iter().any(
        |r| matches!(r, TelemetryRecord::Eval { ruleset, .. } if ruleset == "tenhou-hanchan")
    ));
    assert!(parsed_recs.iter().any(
        |r| matches!(r, TelemetryRecord::Event { event_type, .. } if event_type == "warmup_unfreeze")
    ));

    // Verify `output_path` stripped `ftt.q_oracle.*` while intermediate `tail_epoch_*` kept it
    let vrpo_out_w = JanriWeights::load_safetensors(&v2_vrpo_path).unwrap();
    assert_eq!(vrpo_out_w.config.generation, ModelGeneration::V2);
    assert_eq!(vrpo_out_w.config.v2_arch_version, 3);
    assert!(vrpo_out_w.config.is_ftt_v2);
    assert!(!vrpo_out_w.config.has_oracle_critic);
    let tail_w0 = JanriWeights::load_safetensors(&rep2.tail_checkpoints_saved[0]).unwrap();
    assert!(tail_w0.config.has_oracle_critic);

    // 4) Run Greedy Model Soup across V2 FTT tail checkpoints anchored against V1 PPO
    let soup_cfg = SoupConfig {
        candidates_dir: v2_ckpt_dir,
        pattern: "tail_*.safetensors".to_string(),
        max_candidates: 16,
        min_improvement: 0.0,
        anchor_path: Some(v1_ppo_path),
        eval_rulesets: vec![RulesetConfig::tenhou_hanchan()],
        num_wall_sets_per_ruleset: 1,
        base_seed: 909,
        gating: InferenceGatingConfig::default(),
        use_cuda: false,
        use_bf16: false,
        dtype: SafetensorsDtype::F32,
        strip_oracle_critic: true,
        output_path: v2_deploy_path.clone(),
        ..SoupConfig::default()
    };
    let soup_rep = run_greedy_model_soup(&soup_cfg).unwrap();
    assert_eq!(soup_rep.candidates.len(), 2);
    assert!(!soup_rep.selected_paths.is_empty());
    assert!(soup_rep.stripped_oracle_critic);

    let deploy_w = JanriWeights::load_safetensors(&v2_deploy_path).unwrap();
    assert_eq!(deploy_w.config.generation, ModelGeneration::V2);
    assert_eq!(deploy_w.config.v2_arch_version, 3);
    assert!(deploy_w.config.is_ftt_v2);
    assert!(!deploy_w.config.has_oracle_critic);
    assert!(deploy_w.get("ftt.q_oracle.v_fc2.weight").is_none());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_obs_spec_version_and_real_v1_ppo_duplicate_eval() {
    assert_eq!(
        janri_obs::OBS_SPEC_VERSION,
        "janri-obs-v3.0-96x34-64g-39x24-24o"
    );
    assert_eq!(janri_obs::PUBLIC_SPATIAL_CHANNELS, 96);
    assert_eq!(janri_obs::PUBLIC_GLOBAL_DIM, 64);
    assert_eq!(janri_obs::ORACLE_SPATIAL_CHANNELS, 24);
    assert_eq!(janri_obs::ORACLE_GLOBAL_DIM, 24);
    assert_eq!(janri_obs::V2_ORACLE_SPATIAL_CHANNELS, 72);
    assert_eq!(janri_obs::V2_ORACLE_GLOBAL_DIM, 72);
    assert_eq!(NUM_ACTIONS, 46);
    assert_eq!(janri_core::NUM_V2_ACTIONS, 684);

    let v1_ppo = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../models/janri_v1_ppo.safetensors");
    if v1_ppo.is_file() {
        let eng = std::sync::Arc::new(
            janri_nn::InferenceEngine::load_safetensors(&v1_ppo, false, false).unwrap(),
        );
        assert_eq!(eng.generation(), ModelGeneration::V1);
        let cli = janri_arena::BatchClient::direct(eng);
        let dup_rep = janri_arena::evaluate_duplicate_4seat(
            &cli,
            &cli,
            &janri_arena::DuplicateConfig {
                num_wall_sets: 1,
                ruleset: RulesetConfig::tenhou_hanchan(),
                base_seed: 20261223,
                ..Default::default()
            },
        );
        assert_eq!(dup_rep.total_games, 4);
        assert!(
            dup_rep.mean_utility.abs() < 1e-6,
            "4-seat self-duplicate on real janri_v1_ppo.safetensors must have exact 0.0 utility: {}",
            dup_rep.mean_utility
        );
        assert!(dup_rep.tenhou_7dan_pt_ev.abs() < 1e-4);
        assert!(dup_rep.aivat_utility.is_finite());
    }
}
