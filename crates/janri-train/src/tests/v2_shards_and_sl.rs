use super::*;

#[test]
fn test_step_resume_shard_leakage_guard_and_soup_subsampling() {
    let tmp = unique_test_dir("audit_guards");

    // 1) `discover_jshard_files` Must reject parent directories containing both `train/` and `val/`
    let root_shards = tmp.join("shards_root");
    let tr_dir = root_shards.join("train");
    let va_dir = root_shards.join("val");
    std::fs::create_dir_all(&tr_dir).unwrap();
    std::fs::create_dir_all(&va_dir).unwrap();
    let rules = RulesetConfig::tenhou_hanchan();
    let game_jsonl = generate_verified_complete_mjson_game(707, rules);
    let mjson_file = tmp.join("g.mjson");
    std::fs::write(&mjson_file, &game_jsonl).unwrap();
    let recs = extract_game_shard_records(&mjson_file, rules)
        .unwrap()
        .unwrap();
    write_jshard_file(&tr_dir.join("shard_00000.jshard"), &recs).unwrap();
    write_jshard_file(&va_dir.join("shard_00000.jshard"), &recs).unwrap();
    assert!(
        discover_jshard_files(std::slice::from_ref(&root_shards)).is_err(),
        "discover_jshard_files must block accidental train+val root directory leakage!"
    );
    assert_eq!(
        discover_jshard_files(std::slice::from_ref(&tr_dir))
            .unwrap()
            .len(),
        1
    );

    // 2) `run_v1_sl` and `run_v1_mpo` full step-level `--resume` + periodic validation `best_val_ema.safetensors`
    let sl_ckpt_dir = tmp.join("sl_ckpt");
    let sl_out = tmp.join("sl_out.safetensors");
    let sl_part1 = V1SlConfig {
        shard_paths: vec![tr_dir.clone()],
        val_shard_paths: vec![va_dir.clone()],
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V1),
        batch_size: 16,
        stream_buffer_records: 16,
        max_steps: 2,
        warmup_steps: 1,
        checkpoint_interval: 1,
        val_interval: 2,
        val_max_records: 32,
        allow_pure_cpu_smoke: true,
        save_dir: Some(sl_ckpt_dir.clone()),
        output_path: sl_out.clone(),
        ..Default::default()
    };
    let r_sl1 = run_v1_sl(&sl_part1).unwrap();
    assert_eq!(r_sl1.steps_completed, 2);
    assert!(sl_ckpt_dir.join("best_val_ema.safetensors").is_file());

    let sl_part2 = V1SlConfig {
        max_steps: 4,
        resume: true,
        ..sl_part1
    };
    let r_sl2 = run_v1_sl(&sl_part2).unwrap();
    assert_eq!(r_sl2.steps_completed, 4);

    let mpo_ckpt_dir = tmp.join("mpo_ckpt");
    let mpo_out = tmp.join("mpo_out.safetensors");
    let mpo_part1 = V1MpoConfig {
        shard_paths: vec![tr_dir.clone()],
        sl_anchor_path: sl_out.clone(),
        batch_size: 16,
        stream_buffer_records: 16,
        max_steps: 2,
        warmup_steps: 1,
        checkpoint_interval: 1,
        allow_pure_cpu_smoke: true,
        save_dir: Some(mpo_ckpt_dir.clone()),
        output_path: mpo_out.clone(),
        ..Default::default()
    };
    let r_mpo1 = run_v1_mpo(&mpo_part1).unwrap();
    assert_eq!(r_mpo1.steps_completed, 2);
    let mpo_part2 = V1MpoConfig {
        max_steps: 4,
        resume: true,
        ..mpo_part1
    };
    let r_mpo2 = run_v1_mpo(&mpo_part2).unwrap();
    assert_eq!(r_mpo2.steps_completed, 4);

    // 3) Natural numeric sorting + `subsample_soup_candidates` bounds 300 candidates to 16 evenly spaced files
    let soup_dir = tmp.join("many_tails");
    std::fs::create_dir_all(&soup_dir).unwrap();
    for ep in [9975usize, 10000, 1701, 1725, 1750, 1800, 1900, 2000] {
        std::fs::write(
            soup_dir.join(format!("tail_epoch_{ep:04}.safetensors")),
            b"stub",
        )
        .unwrap();
    }
    let ordered = discover_soup_candidates(&soup_dir, "tail_*.safetensors").unwrap();
    assert!(
        ordered
            .first()
            .unwrap()
            .ends_with("tail_epoch_1701.safetensors")
    );
    assert!(
        ordered
            .last()
            .unwrap()
            .ends_with("tail_epoch_10000.safetensors")
    );

    let many: Vec<PathBuf> = (1..=300)
        .map(|i| PathBuf::from(format!("tail_epoch_{:04}.safetensors", 1700 + i)))
        .collect();
    let sub = subsample_soup_candidates(many, 16);
    assert_eq!(sub.len(), 16);
    assert_eq!(
        sub.first().unwrap(),
        &PathBuf::from("tail_epoch_1701.safetensors")
    );
    assert_eq!(
        sub.last().unwrap(),
        &PathBuf::from("tail_epoch_2000.safetensors")
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_shard_pack_eb_ranking_and_sl_to_vrpo_handoff() {
    use byteorder::{LittleEndian, WriteBytesExt};
    use std::path::Path;

    // Write a real PKZIP archive (Store method 0) containing 3 Phoenix `00a9` games (`2024`, `2025`, `2026`)
    fn write_store_zip(zip_path: &Path, files: &[(&str, &[u8])]) {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in files {
            let local_off = out.len() as u32;
            let nb = name.as_bytes();
            // Local file header (`0x04034b50`)
            out.write_u32::<LittleEndian>(0x0403_4b50).unwrap();
            out.write_u16::<LittleEndian>(20).unwrap();
            out.write_u16::<LittleEndian>(0).unwrap();
            out.write_u16::<LittleEndian>(0).unwrap(); // method 0 = Store
            out.write_u16::<LittleEndian>(0).unwrap();
            out.write_u16::<LittleEndian>(0).unwrap();
            out.write_u32::<LittleEndian>(0).unwrap();
            out.write_u32::<LittleEndian>(data.len() as u32).unwrap();
            out.write_u32::<LittleEndian>(data.len() as u32).unwrap();
            out.write_u16::<LittleEndian>(nb.len() as u16).unwrap();
            out.write_u16::<LittleEndian>(0).unwrap();
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            // Central directory header (`0x02014b50`)
            cd.write_u32::<LittleEndian>(0x0201_4b50).unwrap();
            cd.write_u16::<LittleEndian>(20).unwrap();
            cd.write_u16::<LittleEndian>(20).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u32::<LittleEndian>(0).unwrap();
            cd.write_u32::<LittleEndian>(data.len() as u32).unwrap();
            cd.write_u32::<LittleEndian>(data.len() as u32).unwrap();
            cd.write_u16::<LittleEndian>(nb.len() as u16).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u16::<LittleEndian>(0).unwrap();
            cd.write_u32::<LittleEndian>(0).unwrap();
            cd.write_u32::<LittleEndian>(local_off).unwrap();
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD (`0x06054b50`)
        out.write_u32::<LittleEndian>(0x0605_4b50).unwrap();
        out.write_u16::<LittleEndian>(0).unwrap();
        out.write_u16::<LittleEndian>(0).unwrap();
        out.write_u16::<LittleEndian>(files.len() as u16).unwrap();
        out.write_u16::<LittleEndian>(files.len() as u16).unwrap();
        out.write_u32::<LittleEndian>(cd_sz).unwrap();
        out.write_u32::<LittleEndian>(cd_off).unwrap();
        out.write_u16::<LittleEndian>(0).unwrap();
        std::fs::write(zip_path, out).unwrap();
    }

    let tmp = unique_test_dir("v2_shard_sl");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let g1 = generate_verified_complete_mjson_game(101, RulesetConfig::tenhou_hanchan());
    let g2 = generate_verified_complete_mjson_game(202, RulesetConfig::tenhou_hanchan());
    let g3 = generate_verified_complete_mjson_game(303, RulesetConfig::tenhou_hanchan());
    let zip_p = tmp.join("tenhou_sample.zip");
    write_store_zip(
        &zip_p,
        &[
            ("2024050101gm-00a9-0000-11111111.mjson", g1.as_bytes()),
            ("2025060101gm-00a9-0000-22222222.mjson", g2.as_bytes()),
            ("2026010101gm-00a9-0000-33333333.mjson", g3.as_bytes()),
        ],
    );

    let train_dir = tmp.join("shards/train");
    let val_dir = tmp.join("shards/val");
    let pack_rep = pack_tenhou_to_v2_shards(&V2ShardPackConfig {
        input_paths: vec![zip_p],
        train_out_dir: train_dir.clone(),
        val_out_dir: val_dir.clone(),
        games_per_shard: 2,
        require_tenhou_phoenix: true,
        min_year: None,
        max_train_year: Some(2025),
        fallback_val_ratio: 0.0,
        max_games: 0,
        rules: RulesetConfig::tenhou_hanchan(),
        seed: 77,
    })
    .unwrap();

    assert_eq!(pack_rep.train_games, 2);
    assert_eq!(pack_rep.val_games, 1);
    assert_eq!(pack_rep.unique_named_players, 4);

    // Run 2 steps -> resume to 4 steps of `run_v2_sl` on tiny V2 smoke model.
    let sl_save = tmp.join("v2_sl_ckpt");
    let sl_out = tmp.join("v2_sl_out.safetensors");
    let sl_cfg_1 = V2SlConfig {
        train_shard_paths: vec![train_dir.clone()],
        val_shard_paths: vec![val_dir.clone()],
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        microbatch_kyokus: 2,
        grad_accum_per_gpu: 1,
        max_steps: 2,
        warmup_steps: 1,
        val_interval: 2,
        max_val_kyokus: 4,
        checkpoint_interval: 2,
        resume: true,
        save_dir: Some(sl_save.clone()),
        allow_pure_cpu_smoke: true,
        output_path: sl_out.clone(),
        ..V2SlConfig::default()
    };
    let rep1 = run_v2_sl(&sl_cfg_1).unwrap();
    assert_eq!(rep1.steps_run, 2);
    assert!(rep1.best_val_policy_loss.unwrap().is_finite());

    let sl_cfg_2 = V2SlConfig {
        max_steps: 4,
        ..sl_cfg_1
    };
    let rep2 = run_v2_sl(&sl_cfg_2).unwrap();
    assert_eq!(rep2.steps_run, 4);
    assert!(sl_out.is_file());

    // Verify `v2_sl_out.safetensors` retains `has_oracle_critic == true` and seamlessly seeds
    // 0%-anchor pure self-play `run_v2_vrpo` (no human model pinned in league)
    let loaded_sl = JanriWeights::load_safetensors(&sl_out).unwrap();
    assert_eq!(loaded_sl.config.generation, ModelGeneration::V2);
    assert!(loaded_sl.config.has_oracle_critic);

    let vrpo_out = tmp.join("v2_vrpo_from_sl.safetensors");
    let vrpo_rep = run_v2_vrpo(&V2VrpoConfig {
        init_weights_path: Some(sl_out),
        warmup_critic_epochs: 1,
        epochs: 2,
        games_per_epoch: 2,
        microbatch_kyokus: 2,
        actor_macro_steps: 1,
        critic_macro_steps: 1,
        ppo_epochs_per_rollout: 1,
        eval_interval: 0,
        checkpoint_interval: 0,
        allow_pure_cpu_smoke: true,
        output_path: vrpo_out.clone(),
        ..V2VrpoConfig::default()
    })
    .unwrap();
    assert_eq!(vrpo_rep.epochs_completed, 2);
    assert_eq!(vrpo_rep.critic_warmup_epochs_run, 1);
    assert_eq!(vrpo_rep.vrpo_rl_epochs_run, 1);
    assert!(vrpo_out.is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_compact_kyoku_streaming_replay_bit_exact_4p_and_sanma() {
    for is_sanma in [false, true] {
        let mut mc = ModelConfig::tiny_smoke(ModelGeneration::V2);
        mc.num_players = if is_sanma { 3 } else { 4 };
        let weights = JanriWeights::init(mc.clone(), 4242);
        let eng = std::sync::Arc::new(
            janri_nn::InferenceEngine::from_weights(weights, false, false).unwrap(),
        );
        let sp_cfg = janri_arena::V2SelfPlayConfig {
            num_games: 2,
            ruleset_mix: janri_arena::RulesetMixConfig {
                is_sanma,
                ..janri_arena::RulesetMixConfig::default()
            },
            base_seed: 98_765,
            ..janri_arena::V2SelfPlayConfig::default()
        };

        let (compact_hcs, hc_stats) =
            janri_arena::run_v2_self_play_compact_hanchans_updating_league(&eng, None, &sp_cfg)
                .unwrap();

        assert_eq!(hc_stats.games_completed, 2);
        assert!(hc_stats.kyokus_completed > 0);
        assert!(hc_stats.total_steps > 0);

        // Verify `V2CompactHanchanReplay` preserves every occurred table kyoku AND single-seat / whole-table
        // shared-DP materialization is 100% bit-exact
        for hc in &compact_hcs {
            let p_cnt = hc.rules.active_players();
            for k_idx in 0..hc.kyokus.len() {
                let mat_tbl = hc.materialize_table_kyoku(k_idx, true, true);
                for s in 0..p_cnt {
                    let mat_single = hc.materialize_single_seat_kyoku(k_idx, s as u8, true, true);
                    assert_eq!(
                        mat_single.frames.len(),
                        hc.kyokus[k_idx].seat_frame_counts[s] as usize
                    );
                    let tbl_s = &mat_tbl.seat_kyokus[s];
                    assert_eq!(mat_single.frames.len(), tbl_s.frames.len());
                    for (fa, fb) in mat_single.frames.iter().zip(tbl_s.frames.iter()) {
                        assert_eq!(fa.obs.cells, fb.obs.cells);
                        assert_eq!(fa.obs.cont, fb.obs.cont);
                        assert_eq!(fa.obs.alpha.to_bits(), fb.obs.alpha.to_bits());
                        assert_eq!(fa.legal_mask, fb.legal_mask);
                        assert_eq!(fa.executed_action, fb.executed_action);
                        assert_eq!(fa.is_forced, fb.is_forced);
                        assert_eq!(
                            fa.worker_old_log_prob.to_bits(),
                            fb.worker_old_log_prob.to_bits()
                        );
                        assert_eq!(fa.aux_wait, fb.aux_wait);
                        assert_eq!(fa.aux_own, fb.aux_own);
                        assert_eq!(fa.aux_danger, fb.aux_danger);
                        assert_eq!(fa.ora_obs, fb.ora_obs);
                    }
                }
            }
        }
    }

    // Exercise multi-macro-step streaming replay + 2-pass Critic Replay (`CriticWithPubAux` + `CriticOnlyNoAux`)
    let tmp = unique_test_dir("compact_streaming_window_vrpo");
    let rep = run_v2_vrpo(&V2VrpoConfig {
        warmup_critic_epochs: 0,
        epochs: 2,
        games_per_epoch: 1,
        microbatch_kyokus: 1,
        actor_macro_steps: 4,
        critic_macro_steps: 4,
        ppo_epochs_per_rollout: 1,
        critic_passes: 2,
        critic_replay_games: 16,
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        allow_pure_cpu_smoke: true,
        eval_interval: 0,
        checkpoint_interval: 0,
        save_dir: None,
        output_path: tmp.join("out.safetensors"),
        ..V2VrpoConfig::default()
    })
    .unwrap();
    assert_eq!(rep.epochs_completed, 2);
    assert!(rep.final_metrics.policy_loss.is_finite());
    assert!(rep.final_metrics.q_oracle_loss.is_finite());
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_sl_ema_ramp_disjoint_elite_sampler_and_forked_tail_pruning() {
    use crate::checkpoint::prune_tail_checkpoints_outside_window;
    use crate::v2_shard::{StreamingV2KyokuSampler, V2CompactGame, write_v2_shard_file};

    // 1. SL EMA cold-start ramp formula:
    //    - `--init-weights` warm-start: no cold-start wipeout (`step 1` keeps exact `0.9992`)
    assert_eq!(compute_v2_sl_effective_ema_decay(0.9992, 1, true), 0.9992);
    //    - From scratch (`has_init_weights = false`): `step 1` retains `10/19 > 52%`,
    //      reaches `0.9992` before `step 1,500`, and hits full `0.9998` well before Phase 2 (`step 27,001`)
    let d_step1 = compute_v2_sl_effective_ema_decay(0.9992, 1, false);
    assert!((d_step1 - 10.0 / 19.0).abs() < 1e-6);
    assert_eq!(
        compute_v2_sl_effective_ema_decay(0.9992, 1_500, false),
        0.9992
    );
    assert_eq!(
        compute_v2_sl_effective_ema_decay(0.9998, 27_001, false),
        0.9998
    );

    // 2. Frame-budget micro-batch chunking bounds ultra-long 144-frame multi-claim kyoku VRAM spikes:
    let long_lens = [144usize; 16]; // 16 * 144 = 2,304 frames > 16 * 96 = 1,536 budget
    let ranges = v2_vrpo::bounded_seq_microbatch_ranges(long_lens.len(), |i| long_lens[i], 16);
    assert_eq!(ranges, vec![(0, 10), (10, 16)]);
    for &(s, e) in &ranges {
        let max_t = long_lens[s..e].iter().copied().max().unwrap();
        assert!((e - s) * max_t <= 16 * 96);
    }

    // 3. Disjoint `elite_pool` vs `broad_pool` in `StreamingV2KyokuSampler`:
    //    Build a 50% elite (`year=2024, eb_pt=+2.50, w_sl=2.0`) / 50% non-elite (`year=2015, eb_pt=-1.00, w_sl=0.5`)
    //    `.jv2shard`. With disjoint pools, every 20-kyoku macro-batch draws exact `round(20 * 0.70) == 14` elite + `6` non-elite.
    let tmp = unique_test_dir("disjoint_elite_sampler");

    let rules = RulesetConfig::tenhou_hanchan();
    let ck_a = make_fast_compact_kyoku(rules, 10_001);
    let ck_b = make_fast_compact_kyoku(rules, 10_002);
    let mut shard_games = Vec::with_capacity(64);
    for i in 0..32 {
        shard_games.push(V2CompactGame {
            year: 2024,
            seat_w_sl_milli: [2000; 4], // marker w_sl = 2.0 for elite
            seat_eb_pt_centi: [250; 4], // +2.50 pt >= +1.00 pt
            seat_valid_kyoku_mask: [1; 4],
            final_scores: [40_000, 30_000, 20_000, 10_000],
            final_kyotaku: 0,
            kyokus: vec![ck_a.clone()],
        });
        shard_games.push(V2CompactGame {
            year: 2015,
            seat_w_sl_milli: [500; 4],   // marker w_sl = 0.5 for non-elite
            seat_eb_pt_centi: [-100; 4], // -1.00 pt
            seat_valid_kyoku_mask: [1; 4],
            final_scores: [40_000, 30_000, 20_000, 10_000],
            final_kyotaku: 0,
            kyokus: vec![ck_b.clone()],
        });
        let _ = i;
    }
    let shard_path = tmp.join("disjoint_pool_test.jv2shard");
    write_v2_shard_file(&shard_path, &shard_games).unwrap();
    let sampler = StreamingV2KyokuSampler::spawn(
        std::slice::from_ref(&shard_path),
        20,
        rules,
        false,
        0.003,
        0.003,
        2019,
        1.0,
        0.70,
        20261223,
    )
    .unwrap();
    for _ in 0..4 {
        let batch = sampler.next_macro_batch().unwrap();
        assert_eq!(batch.len(), 20);
        let elite_cnt = batch.iter().filter(|k| (k.w_sl - 2.0).abs() < 1e-4).count();
        assert_eq!(
            elite_cnt, 14,
            "Disjoint Phase 2 sampler must draw exact 14/20 (70%) elite kyokus, got {elite_cnt}/20"
        );
    }
    drop(sampler);

    // 4. Premature `tail_epoch_*.safetensors` pruning & 3P `--eval-anchor` rejection in 4P:
    let tail_dir = tmp.join("tail_prune");
    std::fs::create_dir_all(&tail_dir).unwrap();
    let p40 = tail_dir.join("tail_epoch_0040.safetensors");
    let p60 = tail_dir.join("tail_epoch_0060.safetensors");
    std::fs::write(&p40, b"old").unwrap();
    std::fs::write(&p60, b"keep").unwrap();
    let mut tracked = vec![p40.clone(), p60.clone()];
    let pruned = prune_tail_checkpoints_outside_window(Some(&tail_dir), 51, 1_000, &mut tracked);
    assert_eq!(pruned, 1);
    assert_eq!(tracked, vec![p60.clone()]);
    assert!(!p40.exists());
    assert!(p60.exists());

    // 4b. Forked cross-directory resume (`--resume-dir A --save-dir B`) must never
    //     delete `tail_epoch_*.safetensors` files residing inside read-only source directory `A`:
    let src_dir_a = tmp.join("fork_src_a");
    let dst_dir_b = tmp.join("fork_dst_b");
    std::fs::create_dir_all(&src_dir_a).unwrap();
    std::fs::create_dir_all(&dst_dir_b).unwrap();
    let src_p40 = src_dir_a.join("tail_epoch_0040.safetensors");
    let dst_p45 = dst_dir_b.join("tail_epoch_0045.safetensors");
    std::fs::write(&src_p40, b"source_a_must_survive").unwrap();
    std::fs::write(&dst_p45, b"dest_b_premature").unwrap();
    let mut forked_tracked = vec![src_p40.clone(), dst_p45.clone()];
    let _ = prune_tail_checkpoints_outside_window(Some(&dst_dir_b), 51, 1_000, &mut forked_tracked);
    assert!(
        src_p40.is_file(),
        "Cross-directory prune MUST NOT delete source directory A's tail_epoch_0040.safetensors!"
    );
    assert!(!dst_p45.exists());
    assert!(forked_tracked.is_empty());

    // 4c. Zero-elite corpus in Phase 2 (`elite_mix = 0.70`) must not rescan all shards every step
    let no_elite_dir = tmp.join("no_elite_shards");
    std::fs::create_dir_all(&no_elite_dir).unwrap();
    let mut non_elite_games = Vec::with_capacity(48);
    for _ in 0..48 {
        non_elite_games.push(V2CompactGame {
            year: 2015,
            seat_w_sl_milli: [1000; 4],
            seat_eb_pt_centi: [-50; 4],
            seat_valid_kyoku_mask: [1; 4],
            final_scores: [40_000, 30_000, 20_000, 10_000],
            final_kyotaku: 0,
            kyokus: vec![ck_b.clone()],
        });
    }
    for s_idx in 0..8usize {
        write_v2_shard_file(
            &no_elite_dir.join(format!("train_{s_idx:04}.jv2shard")),
            &non_elite_games,
        )
        .unwrap();
    }
    let no_el_sampler = StreamingV2KyokuSampler::spawn(
        std::slice::from_ref(&no_elite_dir),
        8,
        rules,
        false,
        0.003,
        0.003,
        2019,
        1.0,
        0.70,
        20261224,
    )
    .unwrap();
    let no_el_ctrl = std::sync::Arc::clone(no_el_sampler.control());
    for _ in 0..10 {
        let b = no_el_sampler.next_macro_batch().unwrap();
        assert_eq!(b.len(), 8);
    }
    drop(no_el_sampler);
    let reads_delta = no_el_ctrl.shard_reads();
    assert!(
        reads_delta <= 16,
        "Zero-elite Phase 2 sampler rescanned shards excessively: {reads_delta} shard reads across 10 steps (old bug >= 80)"
    );

    let mut cfg3 = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg3.num_players = 3;
    let anchor_3p_path = tmp.join("anchor_3p.safetensors");
    JanriWeights::init(cfg3, 123)
        .save_safetensors(&anchor_3p_path, janri_nn::SafetensorsDtype::F32, false)
        .unwrap();
    let bad_4p_vrpo = V2VrpoConfig {
        model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
        eval_anchor_path: Some(anchor_3p_path),
        output_path: tmp.join("out_bad.safetensors"),
        epochs: 1,
        games_per_epoch: 1,
        use_cuda: false,
        use_bf16: false,
        allow_pure_cpu_smoke: true,
        ..V2VrpoConfig::default()
    };
    let anchor_err = v2_vrpo::run_v2_vrpo(&bad_4p_vrpo).unwrap_err();
    assert!(
        anchor_err.to_string().contains("Sanma"),
        "4P VRPO must reject 3P Sanma --eval-anchor, got: {anchor_err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
