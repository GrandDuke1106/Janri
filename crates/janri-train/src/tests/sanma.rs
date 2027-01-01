use super::*;

#[test]
fn test_sanma_v2_shard_s2_sl_4p_to_3p_transfer_vrpo_and_soup() {
    use janri_core::{V2Action, V2DecodedAction};

    // 1) Negative-score 3P ranking must exclude dummy seat 3 (`0` pts)
    let ranks_neg = compute_tenhou_final_ranks_for_players([-5_000, 75_000, 35_000, 0], 0, 3);
    assert_eq!(ranks_neg, [2, 0, 1, 3]);
    assert!(
        (estimate_tenhou_sanma_phoenix_stable_dan([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0]) - 7.0)
            .abs()
            < 1e-9
    );

    let tmp = unique_test_dir("sanma_v2_full_pipeline");
    let raw_dir = tmp.join("raw_sanma");
    std::fs::create_dir_all(&raw_dir).unwrap();

    let sanma_rules = RulesetConfig::tenhou_sanma_hanchan();
    let sg1 = generate_verified_complete_sanma_mjson_game(701, sanma_rules);
    let sg2 = generate_verified_complete_sanma_mjson_game(802, sanma_rules);
    let fg_4p = generate_verified_complete_mjson_game(903, RulesetConfig::tenhou_hanchan());

    // Authentic `00b9` (Sanma Phoenix Hanchan) plain & `.mjson.gz`, plus a `00a9` 4P file that must be filtered out.
    std::fs::write(
        raw_dir.join("2025050101gm-00b9-0000-11111111.mjson"),
        sg1.as_bytes(),
    )
    .unwrap();
    {
        let f = std::fs::File::create(raw_dir.join("2026020101gm-00b9-0000-22222222.mjson.gz"))
            .unwrap();
        let mut gz = GzEncoder::new(f, Compression::fast());
        gz.write_all(sg2.as_bytes()).unwrap();
        gz.finish().unwrap();
    }
    std::fs::write(
        raw_dir.join("2025050101gm-00a9-0000-99999999.mjson"),
        fg_4p.as_bytes(),
    )
    .unwrap();

    // 2) Pack `.jv2shard` in 3P Sanma mode and verify 108-card bijective conservation + dummy seat 3 masking
    let train_dir = tmp.join("shards_sanma/train");
    let val_dir = tmp.join("shards_sanma/val");
    let pack_rep = pack_tenhou_to_v2_shards(&V2ShardPackConfig {
        input_paths: vec![raw_dir.clone()],
        train_out_dir: train_dir.clone(),
        val_out_dir: val_dir.clone(),
        games_per_shard: 4,
        require_tenhou_phoenix: true,
        min_year: None,
        max_train_year: Some(2025),
        fallback_val_ratio: 0.0,
        max_games: 0,
        rules: sanma_rules,
        seed: 2026,
    })
    .unwrap();
    assert_eq!(pack_rep.filtered_by_meta, 1, "4P 00a9 log must be filtered");
    assert_eq!(pack_rep.train_games, 1);
    assert_eq!(pack_rep.val_games, 1);
    assert_eq!(pack_rep.unique_named_players, 3);

    let shard_files = discover_v2_shard_files(std::slice::from_ref(&train_dir)).unwrap();
    let packed_games = read_v2_shard_file(&shard_files[0]).unwrap();
    assert_eq!(packed_games.len(), 1);
    let pg = &packed_games[0];
    assert_eq!(pg.seat_w_sl_milli[3], 0);
    assert_eq!(pg.seat_valid_kyoku_mask[3], 0);
    for ky in &pg.kyokus {
        let mut seen136 = [false; 136];
        for &b in &ky.wall_tiles[..108] {
            let idx = b as usize;
            assert!(
                !(4..32).contains(&idx),
                "2m..8m card {idx} forbidden in Sanma .jv2shard"
            );
            assert!(!seen136[idx], "duplicate card {idx} in Sanma 108-card wall");
            seen136[idx] = true;
        }
        assert!(ky.wall_tiles[108..].iter().all(|&b| b == 0));
    }

    // 3) Verify `StreamingV2KyokuSampler` samples strictly `$S_2$` (zero `2m..8m` leakage, seats `0..3`, 4-dim zero-sum `terminal_v_dp`)
    let sampler = StreamingV2KyokuSampler::spawn(
        std::slice::from_ref(&train_dir),
        6,
        sanma_rules,
        true,
        0.002,
        0.010,
        2019,
        1.0,
        0.0,
        1234,
    )
    .unwrap();
    for _ in 0..4 {
        let batch = sampler.next_macro_batch().unwrap();
        for item in &batch {
            assert!(item.record.seat < 3);
            assert_eq!(item.record.terminal_v5[3], 0.0);
            let sum_tv: f32 = item.record.terminal_v5[0..4].iter().sum();
            assert!(sum_tv.abs() < 1e-6);
            for fr in &item.record.frames {
                for act in fr.legal_mask.iter() {
                    if let Some(V2DecodedAction::Tile { tile, .. }) = act.decode() {
                        assert!(
                            tile.is_sanma_tile(),
                            "S_2 augmentation leaked 2m..8m tile {tile:?}!"
                        );
                    }
                }
            }
        }
    }
    drop(sampler);

    // 4) Run `train-v2-sl --sanma` pure-CPU smoke on the packed 3P shards
    let sl_out = tmp.join("sanma_v2_sl.safetensors");
    let sl_rep = run_v2_sl(&V2SlConfig {
        train_shard_paths: vec![train_dir],
        val_shard_paths: vec![val_dir],
        model_config: ModelConfig::tiny_sanma_smoke(),
        microbatch_kyokus: 2,
        grad_accum_per_gpu: 1,
        max_steps: 2,
        warmup_steps: 1,
        val_interval: 2,
        max_val_kyokus: 3,
        checkpoint_interval: 0,
        allow_pure_cpu_smoke: true,
        output_path: sl_out.clone(),
        ..V2SlConfig::sanma_default()
    })
    .unwrap();
    assert_eq!(sl_rep.steps_run, 2);
    let sl_loaded = JanriWeights::load_safetensors(&sl_out).unwrap();
    assert_eq!(sl_loaded.config.num_players, 3);

    // 5) Cross-Mode `4麻 -> 3麻` Weight Transfer (`--sanma --init-weights <4p_v2_stripped.safetensors>`)
    //    into `run_v2_vrpo` (Stage B Critic + KITA Warmup -> Stage C Damped Soft-VRPO + 3-Seat Duplicate Eval + Tail Soup)
    let four_p_v2_path = tmp.join("four_p_v2_stripped.safetensors");
    let mut four_p_w =
        JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 99).strip_oracle_critic();
    assert_eq!(four_p_w.config.num_players, 4);
    assert!(!four_p_w.config.has_oracle_critic);
    // Set negative dummy bias on global slot 2 (`682`) before saving 4P weights to verify `+2.5` KITA reset.
    if let Some(gb) = four_p_w
        .tensors
        .iter_mut()
        .find(|t| t.name == "ftt.readout.global.bias")
    {
        gb.data[2] = -7.0;
    }
    save_safetensors_atomic(&four_p_w, &four_p_v2_path, SafetensorsDtype::F32, true).unwrap();

    let vrpo_save_dir = tmp.join("sanma_vrpo_ckpt");
    let vrpo_out = tmp.join("sanma_v2_vrpo.safetensors");
    let vrpo_rep = run_v2_vrpo(&V2VrpoConfig {
        init_weights_path: Some(four_p_v2_path.clone()),
        warmup_critic_epochs: 1,
        t_stable: 1,
        tail_save_interval: 1,
        epochs: 4,
        games_per_epoch: 1,
        microbatch_kyokus: 2,
        actor_macro_steps: 1,
        critic_macro_steps: 1,
        ppo_epochs_per_rollout: 1,
        critic_passes: 1,
        eval_interval: 4,
        eval_wall_sets: 1, // 1 wall set * 3 cyclic seats = 3 duplicate games
        eval_rulesets: vec![("tenhou-sanma-hanchan".to_string(), sanma_rules)],
        checkpoint_interval: 2,
        save_dir: Some(vrpo_save_dir.clone()),
        allow_pure_cpu_smoke: true,
        output_dtype: SafetensorsDtype::F32,
        strip_oracle_critic_on_output: true,
        output_path: vrpo_out.clone(),
        ..V2VrpoConfig::sanma_damped_default()
    })
    .unwrap();
    assert_eq!(vrpo_rep.epochs_completed, 4);
    assert_eq!(vrpo_rep.critic_warmup_epochs_run, 1);
    assert_eq!(vrpo_rep.vrpo_rl_epochs_run, 3);
    assert_eq!(vrpo_rep.tail_checkpoints_saved.len(), 2);
    assert!(vrpo_rep.final_metrics.policy_loss.is_finite());
    assert!(vrpo_rep.final_metrics.q_oracle_loss.is_finite());
    assert!(vrpo_rep.final_metrics.table_value_loss.is_finite());

    let vrpo_loaded = JanriWeights::load_safetensors(&vrpo_out).unwrap();
    assert_eq!(vrpo_loaded.config.num_players, 3);
    let kita_bias = vrpo_loaded
        .tensors
        .iter()
        .find(|t| t.name == "ftt.readout.global.bias")
        .unwrap()
        .data[2];
    assert!(
        kita_bias > 2.0,
        "4P -> 3P transfer must initialize KITA (682) bias near +2.5, got {kita_bias}"
    );
    let _ = V2Action::KITA;

    // 6) Run 3-seat Greedy Model Soup on the exported Sanma tail checkpoints & verify 4P/3P mix rejection
    let soup_out = tmp.join("sanma_soup.safetensors");
    let soup_rep = run_greedy_model_soup(&SoupConfig {
        candidates_dir: vrpo_save_dir.clone(),
        pattern: "tail_*.safetensors".to_string(),
        eval_rulesets: vec![sanma_rules],
        num_wall_sets_per_ruleset: 1,
        output_path: soup_out.clone(),
        ..SoupConfig::sanma_default()
    })
    .unwrap();
    assert!(!soup_rep.selected_paths.is_empty());
    let soup_loaded = JanriWeights::load_safetensors(&soup_out).unwrap();
    assert_eq!(soup_loaded.config.num_players, 3);

    // Mixing a 4P candidate into a 3P soup directory must error cleanly.
    std::fs::copy(
        &four_p_v2_path,
        vrpo_save_dir.join("tail_epoch_9999.safetensors"),
    )
    .unwrap();
    let bad_soup = run_greedy_model_soup(&SoupConfig {
        candidates_dir: vrpo_save_dir,
        pattern: "tail_*.safetensors".to_string(),
        eval_rulesets: vec![sanma_rules],
        num_wall_sets_per_ruleset: 1,
        output_path: tmp.join("bad_soup.safetensors"),
        ..SoupConfig::sanma_default()
    });
    assert!(
        bad_soup.is_err(),
        "mixing 3P and 4P checkpoints in soup must fail"
    );

    // Single 4P candidate with `anchor_path: None` evaluated against 3P Sanma ruleset must fail
    // (must not bypass player-count validation via the `idx == 0` self-symmetry shortcut).
    let single_4p_dir = tmp.join("single_4p_cand");
    std::fs::create_dir_all(&single_4p_dir).unwrap();
    std::fs::copy(
        &four_p_v2_path,
        single_4p_dir.join("tail_epoch_0001.safetensors"),
    )
    .unwrap();
    let single_bad = run_greedy_model_soup(&SoupConfig {
        candidates_dir: single_4p_dir,
        pattern: "tail_*.safetensors".to_string(),
        eval_rulesets: vec![sanma_rules],
        num_wall_sets_per_ruleset: 1,
        output_path: tmp.join("bad_single_soup.safetensors"),
        ..SoupConfig::sanma_default()
    });
    assert!(
        single_bad.is_err(),
        "single 4P candidate evaluated on 3P Sanma soup ruleset must fail"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
