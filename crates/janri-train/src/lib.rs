//! `janri-train`: Native training pipelines for `Janri v1` (`.jshard` GRP -> Foundation SL ->
//! Offline MPO -> Online KL-PPO), `Janri v2` (`$S_3$` Suit-Equivariant `FTT` + `W = 128`
//! `RingHistory` + `684` Actions + `Soft-VRPO` + `TableValueHead` + `Muon/AdamW`), and
//! `EMA(0.9999)` 4-Seat Symmetric Duplicate Greedy Model Soup library.

pub mod checkpoint;
pub mod optim;
pub mod shard;
pub mod soup;
pub mod telemetry;
pub mod v1_mpo;
pub mod v1_ppo;
pub mod v1_sl;
pub mod v2_shard;
pub mod v2_sl;
pub mod v2_vrpo;
#[cfg(test)]
mod gate_a_v3_tests;

pub use checkpoint::{
    LoadedRlCheckpoint, LoadedStepCheckpoint, RlCheckpointMeta, SavedLeagueEntryMeta,
    StepCheckpointMeta, fallback_t0_weights_from_checkpoint, prune_premature_tail_checkpoints,
    prune_tail_checkpoints_outside_window, restore_league_from_checkpoint, rl_resume_meta_path,
    save_rl_checkpoint, save_step_checkpoint, save_v2_critic_replay_atomic, try_load_rl_checkpoint,
    try_load_step_checkpoint, try_load_v2_critic_replay, v2_critic_replay_path,
};
pub use optim::{CosineLrSchedule, EmaTracker, RlCooldownSchedule};
pub use shard::{
    DEFAULT_STREAM_BUFFER_RECORDS, JSHARD_MAGIC, S3_PERMUTATIONS, ShardPackConfig, ShardPackReport,
    ShardReader, ShardRecord, StreamingShardSampler, apply_suit_augmentation_to_record,
    collect_mjson_candidates, compute_grp_v_dp, decode_tile34_bitmasks, discover_jshard_files,
    extract_game_shard_records, load_all_shard_records, pack_mjson_to_jshards,
    permute_action_index, permute_action_mask, permute_tile34_bitmask, recenter_zero_sum_v_dp,
    save_safetensors_atomic, write_jshard_file,
};
pub use soup::{
    SoupCandidateResult, SoupConfig, SoupReport, discover_soup_candidates, matches_glob_pattern,
    run_greedy_model_soup, subsample_soup_candidates,
};
pub use telemetry::{
    EmbeddedRunPayload, TelemetryLogger, TelemetryRecord, estimate_tenhou_phoenix_stable_dan,
    estimate_tenhou_sanma_phoenix_stable_dan, render_dashboard_html, resolve_telemetry_dir,
};
pub use v1_mpo::{V1MpoConfig, V1MpoReport, run_v1_mpo};
pub use v1_ppo::{V1PpoConfig, V1PpoReport, compute_rnad_gae_episode, run_v1_ppo};
pub use v1_sl::{V1SlConfig, V1SlReport, run_v1_sl};
pub use v2_shard::{
    EB_PRIOR_GAMES, JV2SHARD_MAGIC, PlayerEbSummary, SampledV2SlKyoku, StreamingV2KyokuSampler,
    V2CompactGame, V2CompactKyoku, V2ShardPackConfig, V2ShardPackReport, V2SlStreamControl,
    compute_tenhou_final_ranks, compute_tenhou_final_ranks_for_players, discover_v2_shard_files,
    era_recency_weight, load_fixed_v2_validation_kyokus, pack_tenhou_to_v2_shards,
    parse_and_verify_mjson_for_v2, permute_v2_action_s3, permute_v2_legal_mask_s3,
    player_eb_skill_weight, read_v2_shard_file, replay_v2_compact_kyoku_for_seat,
    write_v2_shard_file,
};
pub use v2_sl::{
    V2SlConfig, V2SlReport, compute_v2_microbatches_global_denoms,
    compute_v2_sl_effective_ema_decay, pack_v2_sparse_sl_microbatch, run_v2_sl,
};
pub use v2_vrpo::{
    V2SeatKyokuEval, V2TableKyokuEval, V2TableKyokuTargets, V2VrpoConfig, V2VrpoReport,
    compute_unbiased_epoch_mean_std, compute_whole_table_vrpo_hanchan_targets,
    eval_centered_4seat_table_boundaries, extract_v2_mjson_kyoku_sequences,
    hash_v2_non_actor_tensors, hash_v2_q_oracle_tensors, mikiri_reward_scale,
    project_mikiri_scalar_advantage, run_v2_vrpo,
};

/// Cap `glibc` per-thread `malloc` arenas (`M_ARENA_MAX = -8`) to `2` so 32-thread Rayon
/// self-play replays and parallel tensor packers do not retain `10+ GiB` of fragmented per-thread
/// heap arenas under WSL2 / Linux.
pub fn configure_process_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            unsafe extern "C" {
                fn mallopt(param: i32, value: i32) -> i32;
            }
            const M_ARENA_MAX: i32 = -8;
            // SAFETY: `mallopt(M_ARENA_MAX, 2)` is a standard glibc tuning call guarded by `Once`.
            unsafe {
                let _ = mallopt(M_ARENA_MAX, 2);
            }
        });
    }
}

/// Return freed `glibc` heap pages back to the OS kernel immediately (`malloc_trim(0)`),
/// eliminating multi-gigabyte WSL2 swap thrashing after dropping rollout episode buffers.
pub fn trim_process_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: `malloc_trim(0)` is thread-safe in glibc and only releases unused free pages.
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use janri_arena::{PlayerEpisode, StepRecord};
    use janri_core::{
        Action, DecisionPhase, DrawReason, GameState, GameVerifyStatus, KyokuOutcome,
        LegalActionMask, MjaiEvent, NUM_ACTIONS, RankWeights, RulesetConfig, V2RewardCond, Wall,
        action_to_mjai_response, verify_mjai_stream,
    };
    use janri_nn::{
        InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration, PureCpuEngine,
        SafetensorsDtype,
    };
    use janri_obs::{PublicObs, permute_action_logits, permute_tile34};
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;
    use std::io::Write;
    use std::path::PathBuf;

    fn unique_test_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "janri_train_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn bakaze_str(round_wind: u8) -> String {
        match round_wind {
            0 => "E",
            1 => "S",
            2 => "W",
            _ => "N",
        }
        .to_string()
    }

    fn draw_reason_mjai(reason: DrawReason) -> Option<String> {
        match reason {
            DrawReason::Exhaustive => None,
            DrawReason::NagashiMangan => Some("nagashimangan".to_string()),
            DrawReason::KyushuKyuhai => Some("kyushukyuhai".to_string()),
            DrawReason::SuufonRenda => Some("suufonrenda".to_string()),
            DrawReason::SuuchaRiichi => Some("suuchariichi".to_string()),
            DrawReason::Suukantsu => Some("suukantsu".to_string()),
            DrawReason::Sanchahou => Some("sanchahou".to_string()),
        }
    }

    /// Simulate a complete, rule-verified multi-kyoku Hanchan game and serialize every event into
    /// a 0-error `mjai` JSONL string verified against `janri_core::verify_mjai_stream`.
    fn generate_verified_complete_mjson_game(seed: u64, rules: RulesetConfig) -> String {
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA5A5_5A5A);
        let mut game = GameState::new(rules, seed);
        let mut events: Vec<MjaiEvent> = Vec::with_capacity(512);

        events.push(MjaiEvent::StartGame {
            names: vec![
                "P0".to_string(),
                "P1".to_string(),
                "P2".to_string(),
                "P3".to_string(),
            ],
            id: None,
            kyoku_first: None,
            aka_flag: Some(true),
        });

        while !game.is_game_over {
            let wall_ref = Wall::from_seed(game.seed, game.kyoku_counter);
            let init_hands = wall_ref.initial_hands();
            let tehais: [[String; 13]; 4] = std::array::from_fn(|s| {
                std::array::from_fn(|i| {
                    let c = init_hands[s][i];
                    c.tile34().to_mjai_str(c.is_aka()).to_string()
                })
            });
            let oya = game.kyoku.oya;
            let init_dora = wall_ref.initial_dora_indicator();
            events.push(MjaiEvent::StartKyoku {
                bakaze: bakaze_str(game.kyoku.round_wind),
                kyoku: game.kyoku.kyoku_idx + 1,
                honba: game.kyoku.honba,
                kyotaku: game.kyoku.kyotaku,
                oya,
                dora_marker: init_dora
                    .tile34()
                    .to_mjai_str(init_dora.is_aka())
                    .to_string(),
                scores: Some(game.kyoku.scores),
                tehais,
            });

            // Dealer's initial 14th draw already performed by `KyokuState::new_with_wall`
            let (first_t, first_aka) = game.kyoku.players[oya as usize]
                .last_drawn
                .expect("dealer has initial draw");
            events.push(MjaiEvent::Tsumo {
                actor: oya,
                pai: first_t.to_mjai_str(first_aka).to_string(),
            });

            while game.kyoku.phase != DecisionPhase::Finished {
                let prev_dora_len = game.kyoku.dora_indicators.len();
                let prev_riichi: [bool; 4] =
                    std::array::from_fn(|s| game.kyoku.players[s].is_riichi);
                let prev_melds: [usize; 4] =
                    std::array::from_fn(|s| game.kyoku.players[s].melds.len());

                match game.kyoku.phase {
                    DecisionPhase::SelfTurn { actor }
                    | DecisionPhase::ReachDiscard { actor }
                    | DecisionPhase::MeldDiscard { actor }
                    | DecisionPhase::KanSelect { actor } => {
                        let mask = game.kyoku.legal_actions(actor);
                        // Prefer Hora > Reach > Kan > random legal action so rich two-step states occur!
                        let chosen = if mask.contains(Action::HORA) {
                            Action::HORA
                        } else if mask.contains(Action::REACH) && rng.random_bool(0.5) {
                            Action::REACH
                        } else if mask.contains(Action::KAN) && rng.random_bool(0.5) {
                            Action::KAN
                        } else {
                            let choices: Vec<Action> = mask.iter().collect();
                            choices[rng.random_range(0..choices.len())]
                        };

                        let pre_ev = match chosen {
                            Action::HORA | Action::RYUKYOKU => None,
                            Action::KAN
                                if matches!(game.kyoku.phase, DecisionPhase::SelfTurn { .. })
                                    && game.kyoku.kan_candidates_mask(actor).count_ones() >= 2 =>
                            {
                                // Defer MjaiEvent::Ankan/Kakan until second-step KanSelect picks the tile!
                                None
                            }
                            _ => Some(action_to_mjai_response(&game.kyoku, actor, chosen, None)),
                        };
                        if let Some(ev) = pre_ev
                            && ev != MjaiEvent::None
                        {
                            events.push(ev);
                        }

                        assert!(game.kyoku.apply_action(actor, chosen));
                    }
                    DecisionPhase::Claim { .. } => {
                        // Collect all open claimants simultaneously before resolving
                        let mut claim_ev_for_seat: [Option<MjaiEvent>; 4] =
                            [None, None, None, None];
                        let mut submissions = Vec::new();
                        for seat in 0..4u8 {
                            let mask = game.kyoku.legal_actions(seat);
                            if mask.is_empty() {
                                continue;
                            }
                            let chosen = if mask.contains(Action::HORA) {
                                Action::HORA
                            } else {
                                let non_pass: Vec<Action> =
                                    mask.iter().filter(|&a| a != Action::PASS).collect();
                                if !non_pass.is_empty() && rng.random_bool(0.35) {
                                    non_pass[rng.random_range(0..non_pass.len())]
                                } else {
                                    Action::PASS
                                }
                            };
                            if !matches!(chosen, Action::PASS | Action::HORA) {
                                claim_ev_for_seat[seat as usize] =
                                    Some(action_to_mjai_response(&game.kyoku, seat, chosen, None));
                            }
                            submissions.push((seat, chosen));
                        }
                        for (seat, chosen) in submissions {
                            assert!(game.kyoku.apply_action(seat, chosen));
                        }

                        // Check if Pon / Chi / Daiminkan won the claim priority
                        for s in 0..4 {
                            if game.kyoku.players[s].melds.len() > prev_melds[s]
                                && let Some(ev) = claim_ev_for_seat[s].take()
                            {
                                // Note: if ReachAccepted & Dora also triggered before meld, emit ReachAccepted & Dora first!
                                for r in 0..4 {
                                    if !prev_riichi[r] && game.kyoku.players[r].is_riichi {
                                        let mut d = [0i32; 4];
                                        d[r] = -1000;
                                        events.push(MjaiEvent::ReachAccepted {
                                            actor: r as u8,
                                            deltas: Some(d),
                                            scores: Some(game.kyoku.scores),
                                        });
                                    }
                                }
                                for di in prev_dora_len..game.kyoku.dora_indicators.len() {
                                    let ind_c = wall_ref_dora_card(&wall_ref, di);
                                    events.push(MjaiEvent::Dora { dora_marker: ind_c });
                                }
                                events.push(ev);
                                // If Daiminkan immediately drew a rinshan tile into `SelfTurn`, emit `Tsumo`!
                                if game.kyoku.phase == (DecisionPhase::SelfTurn { actor: s as u8 })
                                    && let Some((dt, d_aka)) = game.kyoku.players[s].last_drawn
                                {
                                    events.push(MjaiEvent::Tsumo {
                                        actor: s as u8,
                                        pai: dt.to_mjai_str(d_aka).to_string(),
                                    });
                                }
                            }
                        }
                        // Handled meld branch if melds grew; skip duplicate post-transition emission below
                        if (0..4).any(|s| game.kyoku.players[s].melds.len() > prev_melds[s]) {
                            continue;
                        }
                    }
                    DecisionPhase::Finished => unreachable!(),
                }

                // Emit any ReachAccepted that finalized upon auto-resolved / all-passed Claim
                for r in 0..4 {
                    if !prev_riichi[r] && game.kyoku.players[r].is_riichi {
                        let mut d = [0i32; 4];
                        d[r] = -1000;
                        events.push(MjaiEvent::ReachAccepted {
                            actor: r as u8,
                            deltas: Some(d),
                            scores: Some(game.kyoku.scores),
                        });
                    }
                }

                // Emit any newly revealed Kan-Dora indicators
                for di in prev_dora_len..game.kyoku.dora_indicators.len() {
                    let ind_c = wall_ref_dora_card(&wall_ref, di);
                    events.push(MjaiEvent::Dora { dora_marker: ind_c });
                }

                // If phase transitioned into a new `SelfTurn` (either normal live draw or rinshan draw), emit `Tsumo`!
                if let DecisionPhase::SelfTurn { actor } = game.kyoku.phase
                    && let Some((dt, d_aka)) = game.kyoku.players[actor as usize].last_drawn
                {
                    events.push(MjaiEvent::Tsumo {
                        actor,
                        pai: dt.to_mjai_str(d_aka).to_string(),
                    });
                }
            }

            // Emit terminal Hora(s) or Ryukyoku + EndKyoku
            let cur_dora_cnt = game.kyoku.dora_indicators.len();
            match game
                .kyoku
                .outcome
                .as_ref()
                .expect("finished kyoku has outcome")
            {
                KyokuOutcome::Hora { wins, .. } => {
                    let uras = extract_ura_strings(&wall_ref, cur_dora_cnt);
                    for &(winner, target, _, deltas) in wins {
                        let winner_ura = if game.kyoku.players[winner as usize].is_riichi {
                            uras.clone()
                        } else {
                            Vec::new()
                        };
                        events.push(MjaiEvent::Hora {
                            actor: winner,
                            target,
                            pai: None,
                            ura_markers: winner_ura,
                            deltas: Some(deltas),
                            scores: None,
                        });
                    }
                }
                KyokuOutcome::Ryukyoku { reason, deltas, .. } => {
                    events.push(MjaiEvent::Ryukyoku {
                        reason: draw_reason_mjai(*reason),
                        deltas: Some(*deltas),
                        scores: None,
                    });
                }
            }
            events.push(MjaiEvent::EndKyoku);
            game.advance_after_kyoku();
        }

        events.push(MjaiEvent::EndGame);

        let mut out = String::with_capacity(events.len() * 96);
        for ev in &events {
            out.push_str(&serde_json::to_string(ev).unwrap());
            out.push('\n');
        }

        // Prove 100% protocol conformance against `janri_core::verify_mjai_stream`!
        let status = verify_mjai_stream(out.as_bytes(), rules)
            .expect("synthetic complete .mjson game must pass verify_mjai_stream with 0 errors");
        assert!(
            matches!(status, GameVerifyStatus::Verified { .. }),
            "expected Verified status, got {status:?}"
        );
        out
    }

    fn wall_ref_dora_card(base_wall: &Wall, dora_idx: usize) -> String {
        let mut w = base_wall.clone();
        while w.dora_indicators().len() <= dora_idx {
            let card = w.reveal_next_dora().unwrap();
            if w.dora_indicators().len() == dora_idx + 1 {
                return card.tile34().to_mjai_str(card.is_aka()).to_string();
            }
        }
        let c = w.initial_dora_indicator();
        c.tile34().to_mjai_str(c.is_aka()).to_string()
    }

    fn extract_ura_strings(base_wall: &Wall, revealed_dora_count: usize) -> Vec<String> {
        let mut w = base_wall.clone();
        while w.dora_indicators().len() < revealed_dora_count {
            let _ = w.reveal_next_dora();
        }
        w.ura_dora_indicators()
            .into_iter()
            .map(|t| t.to_mjai_str(false).to_string())
            .collect()
    }

    #[test]
    fn test_1_jshard_pack_roundtrip_s3_augmentation_v1_sl_and_v1_mpo() {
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

        // Game 2: gzipped `.mjson.gz` (testing magic-byte `0x1f 0x8b` auto-detection & chronological 2024 val split!)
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
            val_split_ratio: 0.34, // 3 accepted Phoenix files (2023 valid, 2023 incomplete, 2024 valid) -> tail 1 (2024) in val!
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

        // Verify $S_3$ `apply_suit_augmentation_to_record` commutes 100% with `Janri v1` forward pass!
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
        // to exercise multi-chunk streaming wrap-around & streaming validation!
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
    fn test_3_rnad_gae_micro_step_invariance_proof() {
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
        // and distinct intermediate value estimates (`v_pub`, `v_ora`)!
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

        let (adv_two, tv_two) =
            compute_rnad_gae_episode(&ep_two_step, gamma, gae_lambda, oracle_alpha);
        let (adv_one, tv_one) =
            compute_rnad_gae_episode(&ep_single_step, gamma, gae_lambda, oracle_alpha);

        // Turn 0 (`idx 0`) and Turn 1 entry (`idx 1`) MUST telescope intermediate micro-state value estimates
        // with 0.0 extra GAE discounting across the `is_micro_followup` `MeldDiscard` step!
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

        // Also verify 4-rank Critic targets `target_v_dps` are micro-step invariant AND strictly zero-sum!
        for r in 0..4 {
            assert!((tv_two[0][r] - tv_one[0][r]).abs() < 1e-6);
            assert!((tv_two[1][r] - tv_one[1][r]).abs() < 1e-6);
        }
        for tv in &tv_two {
            let s: f32 = tv.iter().sum();
            assert!(s.abs() < 1e-6, "target_v_dp must be zero-sum, got {s}");
        }

        // Counterfactual sanity check: if `is_micro_followup` were `false`, intermediate `v_mix` & discounting WOULD alter Turn 0!
        let mut ep_unmasked = ep_two_step.clone();
        ep_unmasked.steps[2].is_micro_followup = false;
        let (adv_unmasked, _) =
            compute_rnad_gae_episode(&ep_unmasked, gamma, gae_lambda, oracle_alpha);
        assert!(
            (adv_unmasked[0] - adv_two[0]).abs() > 1e-4,
            "non-micro step must alter upstream GAE when gamma < 1 or lambda < 1"
        );

        // Also verify V1 local analytical magnet KL protection: every non-forced state (including `is_micro_followup`)
        // receives local analytical KL (`is_kl_active = !st.is_forced`), while forced steps (`is_forced = true`) incur 0.0 KL!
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
    fn test_gate3_whole_table_vrpo_exact_gae_degeneration_passive_telescoping_and_simultaneous_claim_unbiasedness()
     {
        use janri_arena::{
            V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
        };

        configure_process_allocator();
        trim_process_heap();

        // 1) Exact textbook multi-step GAE(gamma, lambda) degeneration when A_raw == 0 (Q_exec == V_base)
        //    plus fixed cross-kyoku scoreboard bootstrap (\lambda_{kyoku} = 0.25) and Mikiri physical projection!
        let rw = RankWeights::TENHOU;
        let cond = V2RewardCond::new(rw, 0.0);
        let gamma = 0.992f32;
        let lam = 0.93f32;
        let lam_kyoku = 0.25f32;

        let term_all: [[f32; 5]; 4] = [
            [0.75, -0.25, -0.25, -0.25, 0.0],
            [-0.25, 0.75, -0.25, -0.25, 0.0],
            [-0.25, -0.25, 0.75, -0.25, 0.0],
            [-0.25, -0.25, -0.25, 0.75, 0.0],
        ];
        let v_tbl_next: [[f32; 5]; 4] = [
            [0.35, 0.05, -0.15, -0.25, 0.0],
            [-0.10, 0.25, -0.05, -0.10, 0.0],
            [-0.15, -0.10, 0.30, -0.05, 0.0],
            [-0.10, -0.20, -0.10, 0.40, 0.0],
        ];

        // Kyoku 0: Seat 0 acts across 4 active ticks (`t = 0..4`); Kyoku 1: 1 passive tick so `G_before(1, 0) == term_all`.
        let v_abs_seq: [[[f32; 5]; 4]; 4] = [
            [
                [0.12, 0.03, -0.05, -0.10, 0.0],
                [-0.04, 0.08, -0.02, -0.02, 0.0],
                [-0.04, -0.05, 0.09, 0.00, 0.0],
                [-0.04, -0.06, -0.02, 0.12, 0.0],
            ],
            [
                [0.20, -0.02, -0.06, -0.12, 0.0],
                [-0.08, 0.10, 0.02, -0.04, 0.0],
                [-0.06, -0.04, 0.08, 0.02, 0.0],
                [-0.06, -0.04, -0.04, 0.14, 0.0],
            ],
            [
                [0.05, 0.15, -0.08, -0.12, 0.0],
                [0.05, -0.05, 0.04, -0.04, 0.0],
                [-0.05, -0.05, 0.06, 0.04, 0.0],
                [-0.05, -0.05, -0.02, 0.12, 0.0],
            ],
            [
                [-0.10, 0.25, -0.05, -0.10, 0.0],
                [0.10, -0.10, 0.02, -0.02, 0.0],
                [0.00, -0.10, 0.05, 0.05, 0.0],
                [0.00, -0.05, -0.02, 0.07, 0.0],
            ],
        ];
        let v_rel_s0: Vec<[[f32; 5]; 4]> = (0..4)
            .map(|t| rotate_abs_g20_to_rel(&v_abs_seq[t], 0, 4))
            .collect();
        let lps_s0 = vec![-1.20f32, -0.65, -2.10, -0.40];
        let ticks_k0: Vec<V2TableTickRecord> = (0..4)
            .map(|t| V2TableTickRecord {
                seat_frames: [
                    Some(V2TickSeatFrameRef {
                        frame_idx: t,
                        is_forced: false,
                        actor_overridden: false,
                    }),
                    None,
                    None,
                    None,
                ],
            })
            .collect();
        let empty_eval = V2SeatKyokuEval {
            v_base_rel: &[],
            q_exec_rel: &[],
            eval_log_probs: &[],
            beh_log_probs: &[],
        };
        let ticks_k1 = [V2TableTickRecord {
            seat_frames: [None, None, None, None],
        }];
        let kyokus_eval = [
            V2TableKyokuEval {
                next_kyoku_table_v_all: Some(v_tbl_next),
                ticks: &ticks_k0,
                seat_evals: [
                    V2SeatKyokuEval {
                        v_base_rel: &v_rel_s0,
                        q_exec_rel: &v_rel_s0, // A_raw == 0
                        eval_log_probs: &lps_s0,
                        beh_log_probs: &lps_s0,
                    },
                    empty_eval,
                    empty_eval,
                    empty_eval,
                ],
            },
            V2TableKyokuEval {
                next_kyoku_table_v_all: None,
                ticks: &ticks_k1,
                seat_evals: [empty_eval; 4],
            },
        ];

        let out_deg = compute_whole_table_vrpo_hanchan_targets(
            4,
            cond,
            term_all,
            [true; 4],
            &kyokus_eval,
            lam_kyoku,
            gamma,
            lam,
            4.0,
            false,
        );
        let v_end_s0: [f32; 5] = std::array::from_fn(|r| {
            // `kyokus_eval[1]` has 1 passive tick (`M_k == 0`), so Spec §5.1 scales `g_after` by `gamma`.
            (1.0 - lam_kyoku) * v_tbl_next[0][r] + lam_kyoku * (gamma * term_all[0][r])
        });
        let mut gae5 = [[0.0f32; 5]; 4];
        let mut running = [0.0f32; 5];
        for t in (0..4).rev() {
            for r in 0..5 {
                let delta = if t == 3 {
                    v_end_s0[r] - v_abs_seq[t][0][r]
                } else {
                    gamma * v_abs_seq[t + 1][0][r] - v_abs_seq[t][0][r]
                };
                running[r] = if t == 3 {
                    delta
                } else {
                    delta + gamma * lam * running[r]
                };
                gae5[t][r] = running[r];
            }
        }
        for t in 0..4 {
            let y_s0 = out_deg[0].seat_target_g20[0][t][0];
            let sum_y: f32 = y_s0[0..4].iter().sum();
            assert!(sum_y.abs() < 1e-6, "Y_20 rank row must be zero-sum: {sum_y}");
            for r in 0..5 {
                let vrpo_adv_r = y_s0[r] - v_abs_seq[t][0][r];
                assert!(
                    (vrpo_adv_r - gae5[t][r]).abs() < 1e-6,
                    "GAE degeneration mismatch at t={t}, r={r}: vrpo={vrpo_adv_r} vs gae={}",
                    gae5[t][r]
                );
            }
            let expected_mikiri = project_mikiri_scalar_advantage(cond, 4, &gae5[t]);
            // Verify exact `1 unit = 40.0 pt_7d` identity on Tenhou `[+90, +45, 0, -135]`!
            let pt_7d = 90.0 * gae5[t][0] + 45.0 * gae5[t][1] - 135.0 * gae5[t][3];
            assert!((expected_mikiri - pt_7d / 40.0).abs() < 1e-6);
            assert!((out_deg[0].seat_raw_advantages[0][t] - expected_mikiri).abs() < 1e-6);
        }

        // 2) Exact Passive-Frame Telescoping (`M_k = \varnothing` forced Riichi TSUMOGIRI / NOOP ticks + passive `NOOP` seats):
        //    Inserting arbitrary forced ticks with wild `v_base` / `q_exec` values leaves all active targets & advantages identical (< 1e-6)!
        let q_abs_seq: [[[f32; 5]; 4]; 4] = [
            [
                [0.18, 0.01, -0.07, -0.12, 0.0],
                [-0.06, 0.09, -0.01, -0.02, 0.0],
                [-0.06, -0.04, 0.10, 0.00, 0.0],
                [-0.06, -0.06, -0.02, 0.14, 0.0],
            ],
            [
                [0.08, 0.06, -0.02, -0.12, 0.0],
                [-0.02, 0.06, 0.00, -0.04, 0.0],
                [-0.02, -0.06, 0.06, 0.02, 0.0],
                [-0.04, -0.06, -0.04, 0.14, 0.0],
            ],
            [
                [0.25, 0.05, -0.12, -0.18, 0.0],
                [-0.05, 0.00, 0.07, -0.02, 0.0],
                [-0.10, -0.02, 0.07, 0.05, 0.0],
                [-0.10, -0.03, -0.02, 0.15, 0.0],
            ],
            [
                [-0.22, 0.30, 0.02, -0.10, 0.0],
                [0.14, -0.12, 0.00, -0.02, 0.0],
                [0.04, -0.12, 0.01, 0.07, 0.0],
                [0.04, -0.06, -0.03, 0.05, 0.0],
            ],
        ];
        let q_rel_s0: Vec<[[f32; 5]; 4]> = (0..4)
            .map(|t| rotate_abs_g20_to_rel(&q_abs_seq[t], 0, 4))
            .collect();
        let compact_eval = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &ticks_k0,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_rel_s0,
                    q_exec_rel: &q_rel_s0,
                    eval_log_probs: &lps_s0,
                    beh_log_probs: &lps_s0,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        }];
        let out_compact = compute_whole_table_vrpo_hanchan_targets(
            4,
            cond,
            term_all,
            [true; 4],
            &compact_eval,
            lam_kyoku,
            1.0,
            lam,
            4.0,
            false,
        );

        // Expand ticks: [Active0, ForcedA, ForcedB, Active1, Active2, ForcedC, Active3, ForcedTail]
        // plus Seat 1 holding passive NOOP frames across all 8 ticks!
        let exp_forced = [false, true, true, false, false, true, false, true];
        let wild_g20 = [
            [0.6, -0.2, -0.2, -0.2, 0.3],
            [-0.2, 0.6, -0.2, -0.2, -0.1],
            [-0.2, -0.2, 0.6, -0.2, -0.1],
            [-0.2, -0.2, -0.2, 0.6, -0.1],
        ];
        let active_map = [
            Some(0usize),
            None,
            None,
            Some(1),
            Some(2),
            None,
            Some(3),
            None,
        ];
        let exp_v_s0: Vec<[[f32; 5]; 4]> = active_map
            .iter()
            .map(|m| m.map_or(wild_g20, |i| v_rel_s0[i]))
            .collect();
        let exp_q_s0: Vec<[[f32; 5]; 4]> = active_map
            .iter()
            .map(|m| m.map_or(wild_g20, |i| q_rel_s0[i]))
            .collect();
        let exp_lp_s0: Vec<f32> = active_map
            .iter()
            .map(|m| m.map_or(0.0, |i| lps_s0[i]))
            .collect();
        let s1_wild = vec![wild_g20; 8];
        let s1_zeros = vec![0.0f32; 8];
        let exp_ticks: Vec<V2TableTickRecord> = (0..8)
            .map(|ti| V2TableTickRecord {
                seat_frames: [
                    Some(V2TickSeatFrameRef {
                        frame_idx: ti,
                        is_forced: exp_forced[ti],
                        actor_overridden: false,
                    }),
                    Some(V2TickSeatFrameRef {
                        frame_idx: ti,
                        is_forced: true,
                        actor_overridden: false,
                    }),
                    None,
                    None,
                ],
            })
            .collect();
        let exp_eval = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &exp_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &exp_v_s0,
                    q_exec_rel: &exp_q_s0,
                    eval_log_probs: &exp_lp_s0,
                    beh_log_probs: &exp_lp_s0,
                },
                V2SeatKyokuEval {
                    v_base_rel: &s1_wild,
                    q_exec_rel: &s1_wild,
                    eval_log_probs: &s1_zeros,
                    beh_log_probs: &s1_zeros,
                },
                empty_eval,
                empty_eval,
            ],
        }];
        let out_exp = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term_all, [true; 4], &exp_eval, lam_kyoku, 1.0, lam, 4.0, false,
        );
        // Also confirm under `gamma = 0.992` that wild vs zero forced/passive values leak identically zero!
        let zero_g20 = [[0.0f32; 5]; 4];
        let exp_v_s0_z: Vec<[[f32; 5]; 4]> = active_map
            .iter()
            .map(|m| m.map_or(zero_g20, |i| v_rel_s0[i]))
            .collect();
        let exp_q_s0_z: Vec<[[f32; 5]; 4]> = active_map
            .iter()
            .map(|m| m.map_or(zero_g20, |i| q_rel_s0[i]))
            .collect();
        let s1_zero_vec = vec![zero_g20; 8];
        let exp_eval_z = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &exp_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &exp_v_s0_z,
                    q_exec_rel: &exp_q_s0_z,
                    eval_log_probs: &exp_lp_s0,
                    beh_log_probs: &exp_lp_s0,
                },
                V2SeatKyokuEval {
                    v_base_rel: &s1_zero_vec,
                    q_exec_rel: &s1_zero_vec,
                    eval_log_probs: &s1_zeros,
                    beh_log_probs: &s1_zeros,
                },
                empty_eval,
                empty_eval,
            ],
        }];
        let out_exp_g_wild = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term_all, [true; 4], &exp_eval, lam_kyoku, gamma, lam, 4.0, false,
        );
        let out_exp_g_zero = compute_whole_table_vrpo_hanchan_targets(
            4,
            cond,
            term_all,
            [true; 4],
            &exp_eval_z,
            lam_kyoku,
            gamma,
            lam,
            4.0,
            false,
        );
        for (orig_i, &exp_i) in [0usize, 3, 4, 6].iter().enumerate() {
            assert!(
                (out_exp_g_wild[0].seat_raw_advantages[0][exp_i]
                    - out_exp_g_zero[0].seat_raw_advantages[0][exp_i])
                    .abs()
                    < 1e-6
            );
            assert!(
                (out_compact[0].seat_raw_advantages[0][orig_i]
                    - out_exp[0].seat_raw_advantages[0][exp_i])
                    .abs()
                    < 1e-6
            );
            for rel in 0..4 {
                for r in 0..5 {
                    assert!(
                        (out_compact[0].seat_target_g20[0][orig_i][rel][r]
                            - out_exp[0].seat_target_g20[0][exp_i][rel][r])
                            .abs()
                            < 1e-6
                    );
                }
            }
            // Seat 1's passive NOOP frame on an active tick `exp_i` receives `G_{before k}` rotated to Seat 1!
            let s1_abs = rotate_rel_g20_to_abs(&out_exp[0].seat_target_g20[1][exp_i], 1, 4);
            let sum_r0: f32 = (0..4).map(|s| s1_abs[s][0]).sum();
            assert!(sum_r0.abs() < 1e-6);
        }
        for &forced_i in &[1usize, 2, 5, 7] {
            assert_eq!(out_exp[0].seat_raw_advantages[0][forced_i], 0.0);
        }
        for &val in out_exp[0].seat_raw_advantages[1].iter().take(8) {
            assert_eq!(val, 0.0);
        }
    }

    #[test]
    fn test_4_end_to_end_v1_ppo_to_v2_vrpo_distill_resume_and_greedy_model_soup_deploy() {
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

        // 2) Run `Janri v2` (`tiny_smoke(V2)`) across all 3 stages:
        //    - Epoch 1: Stage A Online V1 Teacher -> FTT-Student Sequence Distillation (`$S_3$` augment)
        //    - Epoch 2: Stage B Frozen-Actor Critic Warmup (`Q_oracle` + `TableValueHead` + `AuxHidden`)
        //    - Epochs 3..=4: Stage C Pure Self-Play Whole-Table `VRPO` (`t_stable = 1` -> Epoch 4 saves 1st tail ckpt)
        let vrpo_part1 = V2VrpoConfig {
            init_weights_path: None,
            distill_teacher_path: Some(v1_ppo_path.clone()),
            distill_epochs: 1,
            warmup_critic_epochs: 1,
            t_stable: 1,
            tail_save_interval: 1,
            epochs: 4,
            games_per_epoch: 1,
            microbatch_kyokus: 4,
            macro_steps: 2,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
            allow_pure_cpu_smoke: true,
            seed: 505,
            eval_anchor_path: Some(v1_ppo_path.clone()),
            eval_interval: 4,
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
        assert_eq!(rep1.epochs_completed, 4);
        assert_eq!(rep1.distill_epochs_run, 1);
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

        // 3) Resume from `<v2_ckpt_dir>/resume` extending `epochs = 5` (adding a second tail checkpoint!)
        let vrpo_part2 = V2VrpoConfig {
            epochs: 5,
            resume: true,
            ..vrpo_part1
        };
        let rep2 = run_v2_vrpo(&vrpo_part2).unwrap();
        assert_eq!(rep2.epochs_completed, 5);
        assert_eq!(rep2.vrpo_rl_epochs_run, 1);
        assert_eq!(rep2.tail_checkpoints_saved.len(), 2);

        // Verify `metrics.jsonl` preserved epochs 1..=4 and appended epoch 5 + cross-gen eval + events!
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
        assert_eq!(train_epochs, vec![1, 2, 3, 4, 5]);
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

        // 4) Run Greedy Model Soup across V2 FTT tail checkpoints anchored against V1 PPO!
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
    fn test_v2_mjson_sequence_bc_and_tabula_rasa_vrpo() {
        let tmp = unique_test_dir("v2_mjson_bc_tabula");
        let rules = RulesetConfig::tenhou_hanchan();
        let game_jsonl = generate_verified_complete_mjson_game(303, rules);
        let mjson_path = tmp.join("2024060112gm-00a9-0000-12345678.mjson");
        std::fs::write(&mjson_path, &game_jsonl).unwrap();

        let extracted =
            extract_v2_mjson_kyoku_sequences(std::slice::from_ref(&mjson_path), 4, rules).unwrap();
        assert!(!extracted.is_empty());
        for ky in &extracted {
            assert!(!ky.frames.is_empty());
            assert!(
                ky.frames.len() <= 96,
                "extracted .mjson V2 kyoku exceeded 96 frames: {}",
                ky.frames.len()
            );
            let sum_tv: f32 = ky.terminal_v5[0..4].iter().sum();
            assert!(sum_tv.abs() < 1e-6);
            for fr in &ky.frames {
                assert!(fr.legal_mask.contains(fr.executed_action));
                if fr.actor_overridden {
                    assert!(
                        fr.teacher_policy_probs.is_none(),
                        "right-censored BC claim frame must not carry fake PASS supervision"
                    );
                } else if !fr.is_forced {
                    let tp = fr
                        .teacher_policy_probs
                        .as_ref()
                        .expect("active BC frame has one-hot target");
                    assert!((tp[fr.executed_action.index()] - 1.0).abs() < 1e-6);
                }
            }
        }

        // Run `.mjson` BC Stage A (`distill_epochs = 1`) -> Stage C Whole-Table VRPO (`epochs = 2`)
        let out_path = tmp.join("v2_bc_vrpo.safetensors");
        let cfg = V2VrpoConfig {
            mjson_bc_paths: vec![mjson_path],
            distill_epochs: 1,
            warmup_critic_epochs: 0,
            epochs: 2,
            games_per_epoch: 1,
            microbatch_kyokus: 4,
            macro_steps: 1,
            ppo_epochs_per_rollout: 1,
            league_snapshot_interval: 0,
            model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
            allow_pure_cpu_smoke: true,
            seed: 4242,
            output_path: out_path.clone(),
            ..Default::default()
        };
        let rep = run_v2_vrpo(&cfg).unwrap();
        assert_eq!(rep.epochs_completed, 2);
        assert_eq!(rep.distill_epochs_run, 1);
        assert_eq!(rep.vrpo_rl_epochs_run, 1);
        assert!(out_path.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_step_resume_shard_leakage_guard_and_soup_subsampling() {
        let tmp = unique_test_dir("audit_guards");

        // 1) `discover_jshard_files` MUST reject parent directories containing both `train/` and `val/`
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

        let tmp = std::env::temp_dir().join("janri_v2_shard_sl_test");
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

        // Run 2 steps -> resume to 4 steps of `run_v2_sl` on tiny V2 smoke model!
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
        // 0%-anchor pure self-play `run_v2_vrpo` (`distill_epochs = 0`, no human model pinned in league)!
        let loaded_sl = JanriWeights::load_safetensors(&sl_out).unwrap();
        assert_eq!(loaded_sl.config.generation, ModelGeneration::V2);
        assert!(loaded_sl.config.has_oracle_critic);

        let vrpo_out = tmp.join("v2_vrpo_from_sl.safetensors");
        let vrpo_rep = run_v2_vrpo(&V2VrpoConfig {
            init_weights_path: Some(sl_out),
            distill_epochs: 0,
            warmup_critic_epochs: 1,
            epochs: 2,
            games_per_epoch: 2,
            microbatch_kyokus: 2,
            macro_steps: 1,
            ppo_epochs_per_rollout: 1,
            eval_interval: 0,
            checkpoint_interval: 0,
            allow_pure_cpu_smoke: true,
            output_path: vrpo_out.clone(),
            ..V2VrpoConfig::default()
        })
        .unwrap();
        assert_eq!(vrpo_rep.epochs_completed, 2);
        assert_eq!(vrpo_rep.distill_epochs_run, 0);
        assert_eq!(vrpo_rep.critic_warmup_epochs_run, 1);
        assert_eq!(vrpo_rep.vrpo_rl_epochs_run, 1);
        assert!(vrpo_out.is_file());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    /// Simulate a complete 3-player Sanma Hanchan via `GameState` + `V2TableStepper`,
    /// serializing authentic 3-seat `"scores"`, 3-seat `"tehais"`, and alternating `"kita"`/`"nuki"`
    /// MJAI JSONL lines verified 100% against `janri_core::verify_mjai_stream`.
    fn generate_verified_complete_sanma_mjson_game(seed: u64, rules: RulesetConfig) -> String {
        use janri_core::{
            V2Action, V2DecodedAction, V2TableStepper, V2TileFamily, v2_action_to_mjai_response,
        };

        assert!(rules.is_sanma());
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5A3A_3A00_u64.wrapping_add(17));
        let mut game = GameState::new(rules, seed);
        let mut lines: Vec<String> = Vec::with_capacity(512);
        let mut kita_emit_count = 0usize;

        lines.push(
            serde_json::json!({
                "type": "start_game",
                "names": ["SanmaA", "SanmaB", "SanmaC"],
            })
            .to_string(),
        );

        while !game.is_game_over {
            let wall_ref = Wall::from_seed_for_players(game.seed, game.kyoku_counter, 3);
            let init_hands = wall_ref.initial_hands();
            let tehais_3: Vec<Vec<String>> = (0..3)
                .map(|s| {
                    (0..13)
                        .map(|i| {
                            let c = init_hands[s][i];
                            c.tile34().to_mjai_str(rules.card_is_aka(c)).to_string()
                        })
                        .collect()
                })
                .collect();
            let oya = game.kyoku.oya;
            let init_dora = wall_ref.initial_dora_indicator();
            let sc3 = [
                game.kyoku.scores[0],
                game.kyoku.scores[1],
                game.kyoku.scores[2],
            ];
            lines.push(
                serde_json::json!({
                    "type": "start_kyoku",
                    "bakaze": bakaze_str(game.kyoku.round_wind),
                    "kyoku": game.kyoku.kyoku_idx + 1,
                    "honba": game.kyoku.honba,
                    "kyotaku": game.kyoku.kyotaku,
                    "oya": oya,
                    "dora_marker": init_dora.tile34().to_mjai_str(rules.card_is_aka(init_dora)),
                    "scores": sc3,
                    "tehais": tehais_3,
                })
                .to_string(),
            );

            let (first_t, first_aka) = game.kyoku.players[oya as usize]
                .last_drawn
                .expect("dealer has initial draw");
            lines.push(
                serde_json::to_string(&MjaiEvent::Tsumo {
                    actor: oya,
                    pai: first_t.to_mjai_str(first_aka).to_string(),
                })
                .unwrap(),
            );

            let mut stepper = V2TableStepper::new_all_v2(&game.kyoku);
            while game.kyoku.phase != DecisionPhase::Finished {
                let prev_dora_len = game.kyoku.dora_indicators.len();
                let prev_riichi: [bool; 3] =
                    std::array::from_fn(|s| game.kyoku.players[s].is_riichi);
                let prev_melds: [usize; 3] =
                    std::array::from_fn(|s| game.kyoku.players[s].melds.len());
                let prev_daiminkan_wait = stepper.is_awaiting_daiminkan_noop();

                let v2_pend = stepper.pending_v2_frames_mask();
                assert_ne!(v2_pend, 0);

                if prev_daiminkan_wait {
                    for s in 0..3u8 {
                        if (v2_pend & (1u8 << s)) != 0 {
                            assert!(stepper.submit_v2_action(&mut game.kyoku, s, V2Action::NOOP));
                        }
                    }
                    for di in prev_dora_len..game.kyoku.dora_indicators.len() {
                        let ind_c = wall_ref_sanma_dora_card(&wall_ref, rules, di);
                        lines.push(
                            serde_json::to_string(&MjaiEvent::Dora { dora_marker: ind_c }).unwrap(),
                        );
                    }
                    if let DecisionPhase::SelfTurn { actor } = game.kyoku.phase
                        && let Some((dt, d_aka)) = game.kyoku.players[actor as usize].last_drawn
                    {
                        lines.push(
                            serde_json::to_string(&MjaiEvent::Tsumo {
                                actor,
                                pai: dt.to_mjai_str(d_aka).to_string(),
                            })
                            .unwrap(),
                        );
                    }
                    continue;
                }

                match game.kyoku.phase {
                    DecisionPhase::SelfTurn { actor } | DecisionPhase::MeldDiscard { actor } => {
                        for s in 0..3u8 {
                            if s != actor && (v2_pend & (1u8 << s)) != 0 {
                                assert!(stepper.submit_v2_action(
                                    &mut game.kyoku,
                                    s,
                                    V2Action::NOOP
                                ));
                            }
                        }
                        let mask = stepper.pending_v2_legal_mask(&game.kyoku, actor);
                        let all_legal: Vec<V2Action> = mask.iter().collect();
                        let is_v2_riichi = |a: V2Action| {
                            matches!(
                                a.decode(),
                                Some(V2DecodedAction::Tile {
                                    family: V2TileFamily::RiichiTedashi
                                        | V2TileFamily::RiichiTedashiRed
                                        | V2TileFamily::RiichiTsumogiri
                                        | V2TileFamily::RiichiTsumogiriRed,
                                    ..
                                })
                            )
                        };
                        let chosen = all_legal
                            .iter()
                            .copied()
                            .find(|a| {
                                matches!(
                                    a.decode(),
                                    Some(V2DecodedAction::Tile {
                                        family: V2TileFamily::Tsumo,
                                        ..
                                    })
                                )
                            })
                            .or_else(|| mask.contains(V2Action::KITA).then_some(V2Action::KITA))
                            .or_else(|| {
                                all_legal
                                    .iter()
                                    .copied()
                                    .find(|&a| is_v2_riichi(a) && rng.random_bool(0.5))
                            })
                            .unwrap_or_else(|| all_legal[rng.random_range(0..all_legal.len())]);

                        if chosen == V2Action::KITA {
                            let kind = if kita_emit_count.is_multiple_of(2) {
                                "kita"
                            } else {
                                "nuki"
                            };
                            kita_emit_count += 1;
                            lines.push(
                                serde_json::json!({
                                    "type": kind,
                                    "actor": actor,
                                    "pai": "N",
                                })
                                .to_string(),
                            );
                        } else if is_v2_riichi(chosen) {
                            lines.push(serde_json::to_string(&MjaiEvent::Reach { actor }).unwrap());
                            let ev = v2_action_to_mjai_response(&game.kyoku, actor, chosen, false);
                            lines.push(serde_json::to_string(&ev).unwrap());
                        } else if !matches!(
                            chosen.decode(),
                            Some(
                                V2DecodedAction::Kyuushu
                                    | V2DecodedAction::Tile {
                                        family: V2TileFamily::Tsumo,
                                        ..
                                    }
                            )
                        ) {
                            let ev = v2_action_to_mjai_response(&game.kyoku, actor, chosen, false);
                            if ev != MjaiEvent::None {
                                lines.push(serde_json::to_string(&ev).unwrap());
                            }
                        }

                        assert!(stepper.submit_v2_action(&mut game.kyoku, actor, chosen));
                    }
                    DecisionPhase::Claim { .. } => {
                        let mut claim_ev_for_seat: [Option<MjaiEvent>; 3] = [None, None, None];
                        let mut choices = [V2Action::NOOP; 3];
                        for s in 0..3u8 {
                            if (v2_pend & (1u8 << s)) == 0 {
                                continue;
                            }
                            let mask = stepper.pending_v2_legal_mask(&game.kyoku, s);
                            let chosen = if mask.is_forced() {
                                mask.first_action().unwrap()
                            } else {
                                let all_c: Vec<V2Action> = mask.iter().collect();
                                if let Some(ron_a) = all_c.iter().copied().find(|a| {
                                    matches!(
                                        a.decode(),
                                        Some(V2DecodedAction::Tile {
                                            family: V2TileFamily::Ron,
                                            ..
                                        })
                                    )
                                }) {
                                    ron_a
                                } else {
                                    let calls: Vec<V2Action> = all_c
                                        .into_iter()
                                        .filter(|&a| a != V2Action::PASS)
                                        .collect();
                                    if !calls.is_empty() && rng.random_bool(0.35) {
                                        calls[rng.random_range(0..calls.len())]
                                    } else {
                                        V2Action::PASS
                                    }
                                }
                            };
                            if !matches!(chosen, V2Action::PASS | V2Action::NOOP)
                                && !matches!(
                                    chosen.decode(),
                                    Some(V2DecodedAction::Tile {
                                        family: V2TileFamily::Ron,
                                        ..
                                    })
                                )
                            {
                                claim_ev_for_seat[s as usize] =
                                    Some(v2_action_to_mjai_response(&game.kyoku, s, chosen, false));
                            }
                            choices[s as usize] = chosen;
                        }
                        for (s, &chosen) in choices.iter().enumerate() {
                            if (v2_pend & (1u8 << s)) != 0 {
                                assert!(stepper.submit_v2_action(&mut game.kyoku, s as u8, chosen));
                            }
                        }

                        let mut meld_happened = false;
                        for s in 0..3 {
                            if game.kyoku.players[s].melds.len() > prev_melds[s]
                                && let Some(ev) = claim_ev_for_seat[s].take()
                            {
                                meld_happened = true;
                                for (r, &was_r) in prev_riichi.iter().enumerate() {
                                    if !was_r && game.kyoku.players[r].is_riichi {
                                        let mut d = [0i32; 3];
                                        d[r] = -1000;
                                        lines.push(
                                            serde_json::json!({
                                                "type": "reach_accepted",
                                                "actor": r,
                                                "deltas": d,
                                                "scores": [
                                                    game.kyoku.scores[0],
                                                    game.kyoku.scores[1],
                                                    game.kyoku.scores[2],
                                                ],
                                            })
                                            .to_string(),
                                        );
                                    }
                                }
                                for di in prev_dora_len..game.kyoku.dora_indicators.len() {
                                    let ind_c = wall_ref_sanma_dora_card(&wall_ref, rules, di);
                                    lines.push(
                                        serde_json::to_string(&MjaiEvent::Dora {
                                            dora_marker: ind_c,
                                        })
                                        .unwrap(),
                                    );
                                }
                                lines.push(serde_json::to_string(&ev).unwrap());
                            }
                        }
                        if meld_happened {
                            continue;
                        }
                    }
                    _ => unreachable!(),
                }

                for (r, &was_r) in prev_riichi.iter().enumerate() {
                    if !was_r && game.kyoku.players[r].is_riichi {
                        let mut d = [0i32; 3];
                        d[r] = -1000;
                        lines.push(
                            serde_json::json!({
                                "type": "reach_accepted",
                                "actor": r,
                                "deltas": d,
                                "scores": [
                                    game.kyoku.scores[0],
                                    game.kyoku.scores[1],
                                    game.kyoku.scores[2],
                                ],
                            })
                            .to_string(),
                        );
                    }
                }
                for di in prev_dora_len..game.kyoku.dora_indicators.len() {
                    let ind_c = wall_ref_sanma_dora_card(&wall_ref, rules, di);
                    lines.push(
                        serde_json::to_string(&MjaiEvent::Dora { dora_marker: ind_c }).unwrap(),
                    );
                }
                if let DecisionPhase::SelfTurn { actor } = game.kyoku.phase
                    && let Some((dt, d_aka)) = game.kyoku.players[actor as usize].last_drawn
                {
                    lines.push(
                        serde_json::to_string(&MjaiEvent::Tsumo {
                            actor,
                            pai: dt.to_mjai_str(d_aka).to_string(),
                        })
                        .unwrap(),
                    );
                }
            }

            let cur_dora_cnt = game.kyoku.dora_indicators.len();
            match game
                .kyoku
                .outcome
                .as_ref()
                .expect("finished Sanma kyoku has outcome")
            {
                KyokuOutcome::Hora { wins, .. } => {
                    let uras = extract_sanma_ura_strings(&wall_ref, rules, cur_dora_cnt);
                    for &(winner, target, _, deltas) in wins {
                        let winner_ura = if game.kyoku.players[winner as usize].is_riichi {
                            uras.clone()
                        } else {
                            Vec::new()
                        };
                        lines.push(
                            serde_json::json!({
                                "type": "hora",
                                "actor": winner,
                                "target": target,
                                "ura_markers": winner_ura,
                                "deltas": [deltas[0], deltas[1], deltas[2]],
                            })
                            .to_string(),
                        );
                    }
                }
                KyokuOutcome::Ryukyoku { reason, deltas, .. } => {
                    lines.push(
                        serde_json::json!({
                            "type": "ryukyoku",
                            "reason": draw_reason_mjai(*reason),
                            "deltas": [deltas[0], deltas[1], deltas[2]],
                        })
                        .to_string(),
                    );
                }
            }
            lines.push(serde_json::to_string(&MjaiEvent::EndKyoku).unwrap());
            game.advance_after_kyoku();
        }
        lines.push(serde_json::to_string(&MjaiEvent::EndGame).unwrap());

        let mut out = String::with_capacity(lines.len() * 96);
        for l in &lines {
            out.push_str(l);
            out.push('\n');
        }
        let status = verify_mjai_stream(out.as_bytes(), rules)
            .expect("synthetic 3P Sanma .mjson game must pass verify_mjai_stream with 0 errors");
        assert!(
            matches!(status, GameVerifyStatus::Verified { .. }),
            "expected Verified Sanma status, got {status:?}"
        );
        out
    }

    fn wall_ref_sanma_dora_card(base_wall: &Wall, rules: RulesetConfig, dora_idx: usize) -> String {
        let mut w = base_wall.clone();
        while w.dora_indicators().len() <= dora_idx {
            let card = w.reveal_next_dora().unwrap();
            if w.dora_indicators().len() == dora_idx + 1 {
                return card
                    .tile34()
                    .to_mjai_str(rules.card_is_aka(card))
                    .to_string();
            }
        }
        let c = w.initial_dora_indicator();
        c.tile34().to_mjai_str(rules.card_is_aka(c)).to_string()
    }

    fn extract_sanma_ura_strings(
        base_wall: &Wall,
        rules: RulesetConfig,
        revealed_dora_count: usize,
    ) -> Vec<String> {
        let mut w = base_wall.clone();
        while w.dora_indicators().len() < revealed_dora_count {
            let _ = w.reveal_next_dora();
        }
        w.ura_dora_indicator_cards()
            .into_iter()
            .map(|c| c.tile34().to_mjai_str(rules.card_is_aka(c)).to_string())
            .collect()
    }

    #[test]
    fn test_sanma_v2_shard_s2_sl_4p_to_3p_transfer_vrpo_and_soup() {
        use janri_core::{V2Action, V2DecodedAction};

        // 1) Negative-score 3P ranking MUST exclude dummy seat 3 (`0` pts)!
        let ranks_neg = compute_tenhou_final_ranks_for_players([-5_000, 75_000, 35_000, 0], 0, 3);
        assert_eq!(ranks_neg, [2, 0, 1, 3]);
        assert!(
            (estimate_tenhou_sanma_phoenix_stable_dan([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0])
                - 7.0)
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

        // Authentic `00b9` (Sanma Phoenix Hanchan) plain & `.mjson.gz`, plus a `00a9` 4P file that MUST be filtered out!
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

        // 2) Pack `.jv2shard` in 3P Sanma mode and verify 108-card bijective conservation + dummy seat 3 masking!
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

        // 3) Verify `StreamingV2KyokuSampler` samples strictly `$S_2$` (zero `2m..8m` leakage, seats `0..3`, 4-dim zero-sum `terminal_v_dp`)!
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

        // 4) Run `train-v2-sl --sanma` pure-CPU smoke on the packed 3P shards!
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
        //    into `run_v2_vrpo` (Stage B Critic + KITA Warmup -> Stage C Damped Soft-VRPO + 3-Seat Duplicate Eval + Tail Soup)!
        let four_p_v2_path = tmp.join("four_p_v2_stripped.safetensors");
        let mut four_p_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 99)
            .strip_oracle_critic();
        assert_eq!(four_p_w.config.num_players, 4);
        assert!(!four_p_w.config.has_oracle_critic);
        // Set negative dummy bias on global slot 2 (`682`) before saving 4P weights to verify `+2.5` KITA reset!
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
            distill_epochs: 0,
            warmup_critic_epochs: 1,
            t_stable: 1,
            tail_save_interval: 1,
            epochs: 4,
            games_per_epoch: 1,
            microbatch_kyokus: 2,
            macro_steps: 1,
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

        // 6) Run 3-seat Greedy Model Soup on the exported Sanma tail checkpoints & verify 4P/3P mix rejection!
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

        // Mixing a 4P candidate into a 3P soup directory MUST error cleanly!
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

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_paper_aligned_whole_table_qboost_retrace_raw_score_bonus_and_legacy_v2_rejection() {
        use janri_arena::{
            V2TableTickRecord, V2TickSeatFrameRef, compute_terminal_v_dp_with_score_bonus,
            rotate_abs_g20_to_rel,
        };
        use janri_core::RankWeights;

        let rw = RankWeights::TENHOU;
        let cond = V2RewardCond::new(rw, 0.0);
        let pad5 = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
            std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
        };
        let pi0 = [0.55f32, 0.30, 0.15];
        let pi1 = [0.25f32, 0.45, 0.30];
        let pi2 = [0.40f32, 0.60];

        // Dueling-centered `Q^{(j)}_k(a)` such that `\sum_a \pi_j(a) (Q^{(j)}(a) - \bar{V}^{(j)}) == 0`
        let v_bar: [[[f32; 4]; 4]; 3] = [
            [
                [0.10, 0.05, -0.05, -0.10],
                [-0.05, 0.10, 0.00, -0.05],
                [-0.05, -0.05, 0.05, 0.05],
                [0.00, -0.10, 0.00, 0.10],
            ],
            [
                [0.08, 0.02, -0.04, -0.06],
                [-0.03, 0.12, -0.04, -0.05],
                [-0.05, -0.04, 0.08, 0.01],
                [0.00, -0.10, 0.00, 0.10],
            ],
            [
                [0.12, 0.00, -0.02, -0.10],
                [-0.04, 0.08, 0.01, -0.05],
                [-0.08, 0.02, 0.01, 0.05],
                [0.00, -0.10, 0.00, 0.10],
            ],
        ];
        let make_centered_q =
            |j: usize, probs: &[f32], raw: &[[[f32; 4]; 4]]| -> Vec<[[f32; 4]; 4]> {
                let mut mean = [[0.0f32; 4]; 4];
                for (k, &p) in probs.iter().enumerate() {
                    for s in 0..4 {
                        for r in 0..4 {
                            mean[s][r] += p * raw[k][s][r];
                        }
                    }
                }
                (0..probs.len())
                    .map(|k| {
                        std::array::from_fn(|s| {
                            std::array::from_fn(|r| v_bar[j][s][r] + (raw[k][s][r] - mean[s][r]))
                        })
                    })
                    .collect()
            };
        let raw0 = [
            [
                [0.30, -0.10, -0.10, -0.10],
                [-0.10, 0.10, 0.0, 0.0],
                [-0.10, 0.0, 0.10, 0.0],
                [-0.10, 0.0, 0.0, 0.10],
            ],
            [
                [-0.12, 0.22, -0.05, -0.05],
                [0.04, -0.12, 0.05, 0.03],
                [0.04, -0.05, 0.0, 0.01],
                [0.04, -0.05, 0.0, 0.01],
            ],
            [
                [-0.18, -0.02, 0.15, 0.05],
                [0.06, 0.02, -0.05, -0.03],
                [0.06, 0.0, -0.10, 0.04],
                [0.06, 0.0, 0.0, -0.06],
            ],
        ];
        let raw1 = [
            [
                [0.05, -0.15, 0.05, 0.05],
                [-0.20, 0.35, -0.10, -0.05],
                [0.10, -0.10, 0.05, -0.05],
                [0.05, -0.10, 0.0, 0.05],
            ],
            [
                [-0.08, 0.10, -0.02, 0.00],
                [0.12, -0.18, 0.04, 0.02],
                [-0.02, 0.04, -0.02, 0.00],
                [-0.02, 0.04, 0.0, -0.02],
            ],
            [
                [0.03, 0.05, -0.03, -0.05],
                [0.08, -0.17, 0.06, 0.03],
                [-0.08, 0.06, -0.03, 0.05],
                [-0.03, 0.06, 0.0, -0.03],
            ],
        ];
        let raw2 = [
            [
                [-0.10, 0.0, 0.10, 0.0],
                [0.0, -0.10, 0.0, 0.10],
                [0.25, 0.05, -0.20, -0.10],
                [-0.15, 0.05, 0.10, 0.0],
            ],
            [
                [0.10, 0.0, -0.10, 0.0],
                [0.0, 0.10, 0.0, -0.10],
                [-0.25, -0.05, 0.20, 0.10],
                [0.15, -0.05, -0.10, 0.0],
            ],
        ];
        let q0 = make_centered_q(0, &pi0, &raw0);
        let q1 = make_centered_q(1, &pi1, &raw1);
        let q2 = make_centered_q(2, &pi2, &raw2);

        // Verify exact whole-table simultaneous-claim (`|M_k| = 3`) unbiasedness on-policy:
        // For every seat `j` and action `a_j`, `\mathbb{E}_{a_{-j} \sim \pi_{-j}}[Y_{k,j} | a_j] == \mathbb{E}_{a_{-j}}[G_{after} | a_j]`,
        // AND `\mathbb{E}_{a \sim \pi}[\hat{A}_{k,j}] == \mathbb{E}_{a}[C_mikiri <w, G_{after}[j] - \bar{V}^{(j)}[j]> / rms(w)]`!
        let sim_tick = [V2TableTickRecord {
            seat_frames: [
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
            ],
        }];
        let empty_eval = V2SeatKyokuEval {
            v_base_rel: &[],
            q_exec_rel: &[],
            eval_log_probs: &[],
            beh_log_probs: &[],
        };
        let mut exp_y0_given_a0 = [[[0.0f32; 4]; 4]; 3];
        let mut exp_true_given_a0 = [[[0.0f32; 4]; 4]; 3];
        for a0 in 0..3 {
            for a1 in 0..3 {
                for a2 in 0..2 {
                    let p_minus_0 = pi1[a1] * pi2[a2];
                    let g_end: [[f32; 4]; 4] = match (a0 + a1 * 2 + a2 * 3) % 3 {
                        0 => [
                            [0.75, -0.25, -0.25, -0.25],
                            [-0.25, 0.75, -0.25, -0.25],
                            [-0.25, -0.25, 0.75, -0.25],
                            [-0.25, -0.25, -0.25, 0.75],
                        ],
                        1 => [
                            [-0.25, 0.75, -0.25, -0.25],
                            [-0.25, -0.25, 0.75, -0.25],
                            [0.75, -0.25, -0.25, -0.25],
                            [-0.25, -0.25, -0.25, 0.75],
                        ],
                        _ => [
                            [-0.25, -0.25, 0.75, -0.25],
                            [0.75, -0.25, -0.25, -0.25],
                            [-0.25, 0.75, -0.25, -0.25],
                            [-0.25, -0.25, -0.25, 0.75],
                        ],
                    };
                    let vb0_r = [rotate_abs_g20_to_rel(&pad5(v_bar[0]), 0, 4)];
                    let vb1_r = [rotate_abs_g20_to_rel(&pad5(v_bar[1]), 1, 4)];
                    let vb2_r = [rotate_abs_g20_to_rel(&pad5(v_bar[2]), 2, 4)];
                    let q0_r = [rotate_abs_g20_to_rel(&pad5(q0[a0]), 0, 4)];
                    let q1_r = [rotate_abs_g20_to_rel(&pad5(q1[a1]), 1, 4)];
                    let q2_r = [rotate_abs_g20_to_rel(&pad5(q2[a2]), 2, 4)];
                    let lp0 = [pi0[a0].ln()];
                    let lp1 = [pi1[a1].ln()];
                    let lp2 = [pi2[a2].ln()];
                    let ke = [V2TableKyokuEval {
                        next_kyoku_table_v_all: None,
                        ticks: &sim_tick,
                        seat_evals: [
                            V2SeatKyokuEval {
                                v_base_rel: &vb0_r,
                                q_exec_rel: &q0_r,
                                eval_log_probs: &lp0,
                                beh_log_probs: &lp0,
                            },
                            V2SeatKyokuEval {
                                v_base_rel: &vb1_r,
                                q_exec_rel: &q1_r,
                                eval_log_probs: &lp1,
                                beh_log_probs: &lp1,
                            },
                            V2SeatKyokuEval {
                                v_base_rel: &vb2_r,
                                q_exec_rel: &q2_r,
                                eval_log_probs: &lp2,
                                beh_log_probs: &lp2,
                            },
                            empty_eval,
                        ],
                    }];
                    let res = compute_whole_table_vrpo_hanchan_targets(
                        4, cond, pad5(g_end), [true; 4], &ke, 0.25, 1.0, 1.0, 4.0, false,
                    );
                    for s in 0..4 {
                        for r in 0..4 {
                            exp_y0_given_a0[a0][s][r] +=
                                p_minus_0 * res[0].seat_target_g20[0][0][s][r];
                            exp_true_given_a0[a0][s][r] += p_minus_0 * g_end[s][r];
                        }
                    }
                }
            }
            for s in 0..4 {
                for r in 0..4 {
                    assert!(
                        (exp_y0_given_a0[a0][s][r] - exp_true_given_a0[a0][s][r]).abs() < 1e-6,
                        "Simultaneous-claim counterfactual control variate introduced bias at a0={a0}, s={s}, r={r}"
                    );
                }
            }
        }

        // 2) Off-Policy Log-Safe Retrace(`\lambda`) (`|M_k| = 1`):
        //    Verify `rho > 1` clips to `1.0`, `delta_ll = -2.0` shrinks by `exp(-2.0)`, and extreme `-80.0 - (-80.0)` / `-100.0` never NaNs!
        let two_ticks = [
            V2TableTickRecord {
                seat_frames: [
                    Some(V2TickSeatFrameRef {
                        frame_idx: 0,
                        is_forced: false,
                        actor_overridden: false,
                    }),
                    None,
                    None,
                    None,
                ],
            },
            V2TableTickRecord {
                seat_frames: [
                    Some(V2TickSeatFrameRef {
                        frame_idx: 1,
                        is_forced: false,
                        actor_overridden: false,
                    }),
                    None,
                    None,
                    None,
                ],
            },
        ];
        let v_seq = [
            [[0.0f32; 5]; 4],
            [
                [0.10, 0.0, -0.10, 0.0, 0.0],
                [-0.10, 0.0, 0.10, 0.0, 0.0],
                [0.0; 5],
                [0.0; 5],
            ],
        ];
        let q_seq = [
            [[0.0f32; 5]; 4],
            [
                [-0.10, 0.0, 0.10, 0.0, 0.0],
                [0.10, 0.0, -0.10, 0.0, 0.0],
                [0.0; 5],
                [0.0; 5],
            ],
        ];
        let term = [
            [0.50f32, 0.0, -0.50, 0.0, 0.0],
            [-0.50, 0.0, 0.50, 0.0, 0.0],
            [0.0; 5],
            [0.0; 5],
        ];
        let eval_lp_hi = [-1.0f32, -0.5];
        let beh_lp_lo = [-1.0f32, -1.5];
        let ke_on = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &two_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_seq,
                    q_exec_rel: &q_seq,
                    eval_log_probs: &eval_lp_hi,
                    beh_log_probs: &eval_lp_hi,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        }];
        let ke_clip1 = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &two_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_seq,
                    q_exec_rel: &q_seq,
                    eval_log_probs: &eval_lp_hi,
                    beh_log_probs: &beh_lp_lo,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        }];
        let g_on = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term, [true; 4], &ke_on, 0.25, 1.0, 0.90, 4.0, false,
        );
        let g_clip1 = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term, [true; 4], &ke_clip1, 0.25, 1.0, 0.90, 4.0, true,
        );
        assert!(
            (g_on[0].seat_target_g20[0][0][0][0] - g_clip1[0].seat_target_g20[0][0][0][0]).abs()
                < 1e-6,
            "Retrace rho > 1 must clip identically to on-policy rho = 1"
        );
        let eval_lp_shrunk = [-1.0f32, -3.0];
        let beh_lp_base = [-1.0f32, -1.0];
        let ke_shrunk = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &two_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_seq,
                    q_exec_rel: &q_seq,
                    eval_log_probs: &eval_lp_shrunk,
                    beh_log_probs: &beh_lp_base,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        }];
        let g_shrunk = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term, [true; 4], &ke_shrunk, 0.25, 1.0, 0.90, 4.0, true,
        );
        let expected_g0 = v_seq[1][0][0] + 0.90 * (-2.0f32).exp() * (term[0][0] - q_seq[1][0][0]);
        assert!((g_shrunk[0].seat_target_g20[0][0][0][0] - expected_g0).abs() < 1e-6);

        // Extreme tiny log-prob difference (`-95.0 - (-95.0)` and `-120.0 - (-1.0)`) must never produce NaN!
        let eval_lp_tiny = [-95.0f32, -120.0];
        let beh_lp_tiny = [-95.0f32, -1.0];
        let ke_tiny = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &two_ticks,
            seat_evals: [
                V2SeatKyokuEval {
                    v_base_rel: &v_seq,
                    q_exec_rel: &q_seq,
                    eval_log_probs: &eval_lp_tiny,
                    beh_log_probs: &beh_lp_tiny,
                },
                empty_eval,
                empty_eval,
                empty_eval,
            ],
        }];
        let g_tiny = compute_whole_table_vrpo_hanchan_targets(
            4, cond, term, [true; 4], &ke_tiny, 0.25, 1.0, 0.90, 4.0, true,
        );
        assert!(g_tiny[0].seat_target_g20[0][0][0][0].is_finite());

        // 3) Continuous Zero-Sum Raw-Score Shaping (`compute_terminal_v_dp_with_score_bonus`):
        //    Verify row zero-sum, table zero-sum, Sanma slot-3/seat-3 zero lock, and exact `<w, v_dp[s]> == u_rank[s] + \kappa*(S_s - \bar{S})/10000`!
        let kappa = 0.25f32;
        for (rules, scores, kyotaku) in [
            (
                RulesetConfig::tenhou_hanchan(),
                [48_200, 26_800, 19_000, 5_000],
                1u8,
            ),
            (
                RulesetConfig::m_league(),
                [35_000, 35_000, 20_000, 9_000],
                1u8,
            ),
            (
                RulesetConfig::tenhou_sanma_hanchan(),
                [61_000, 38_000, 5_000, 0],
                1u8,
            ),
        ] {
            let p_cnt = rules.active_players();
            let shaped = compute_terminal_v_dp_with_score_bonus(&rules, scores, kyotaku, kappa);
            let mut rules_with_bonus = rules;
            rules_with_bonus.point_bonus_per_10k += kappa;
            let (_, exact_utils) = rules_with_bonus.settle_final_game(scores, kyotaku);

            for r in 0..4 {
                let col_sum: f32 = shaped[..p_cnt].iter().map(|row| row[r]).sum();
                assert!(
                    col_sum.abs() < 1e-5,
                    "table column zero-sum violated at r={r}: {col_sum}"
                );
            }
            for s in 0..p_cnt {
                let row_sum: f32 = shaped[s].iter().sum();
                assert!(
                    row_sum.abs() < 1e-6,
                    "row zero-sum violated at s={s}: {row_sum}"
                );
                if p_cnt == 3 {
                    assert_eq!(shaped[s][3], 0.0);
                }
                let w = rules.rank_weights.0;
                let dot_u = w[0] * shaped[s][0]
                    + w[1] * shaped[s][1]
                    + w[2] * shaped[s][2]
                    + w[3] * shaped[s][3];
                assert!(
                    (dot_u - exact_utils[s]).abs() < 1e-5,
                    "dot(w, shaped_v_dp[{s}]) = {dot_u} != exact_util {}",
                    exact_utils[s]
                );
            }
            if p_cnt == 3 {
                assert_eq!(shaped[3], [0.0; 4]);
            }
        }

        // 4) Gate 1 Legacy `v2_arch_version != 2` Hard Rejection (including stripped 197-tensor weights)
        //    + Full Cross-Epoch Critic Replay `save_rl_checkpoint -> try_load_rl_checkpoint -> resume`!
        let tmp = unique_test_dir("legacy_v2_reject_and_vrpo_resume");
        let mut legacy_v2_stripped =
            JanriWeights::init(ModelConfig::v2_default(), 17).strip_oracle_critic();
        assert_eq!(
            legacy_v2_stripped.tensors.len(),
            198,
            "deployed stripped V3 FTT must have 198 tensors"
        );
        legacy_v2_stripped.config.v2_arch_version = 0; // simulate legacy pre-refactor V2 metadata
        assert!(
            legacy_v2_stripped.ensure_oracle_critic(99).is_err(),
            "ensure_oracle_critic MUST reject v2_arch_version != 2"
        );
        let legacy_path = tmp.join("legacy_v2_197.safetensors");
        let raw_legacy_bytes = legacy_v2_stripped
            .to_safetensors_bytes(SafetensorsDtype::F32, false)
            .unwrap();
        std::fs::write(&legacy_path, raw_legacy_bytes).unwrap();
        assert!(
            JanriWeights::load_safetensors(&legacy_path).is_err(),
            "load_safetensors MUST reject legacy v2_arch_version != 2 even when all 197 tensor shapes match"
        );

        let save_dir = tmp.join("ckpt");
        let out_p = tmp.join("out.safetensors");
        let base_cfg = V2VrpoConfig {
            distill_epochs: 0,
            warmup_critic_epochs: 0,
            epochs: 1,
            games_per_epoch: 1,
            microbatch_kyokus: 2,
            macro_steps: 2,
            ppo_epochs_per_rollout: 1,
            critic_passes: 2,
            critic_replay_games: 16,
            raw_score_bonus_per_10k: 0.25,
            model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
            allow_pure_cpu_smoke: true,
            eval_interval: 0,
            checkpoint_interval: 1,
            save_dir: Some(save_dir.clone()),
            output_path: out_p.clone(),
            verify_epoch_state_locks: true,
            ..V2VrpoConfig::default()
        };
        let r1 = run_v2_vrpo(&base_cfg).unwrap();
        assert_eq!(r1.epochs_completed, 1);
        assert_eq!(
            r1.last_pre_step1_q_oracle_hash,
            r1.last_post_step1_q_oracle_hash
        );

        let r2 = run_v2_vrpo(&V2VrpoConfig {
            epochs: 2,
            resume: true,
            ..base_cfg
        })
        .unwrap();
        assert_eq!(r2.epochs_completed, 2);
        assert_eq!(r2.vrpo_rl_epochs_run, 1);
        assert!(r2.final_metrics.q_oracle_loss.is_finite());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_v2_compact_kyoku_streaming_replay_bit_exact_4p_and_sanma() {
        assert!(
            std::mem::size_of::<janri_arena::V2CompactSeatKyoku>() <= 512,
            "V2CompactSeatKyoku struct size {} exceeds 512B budget",
            std::mem::size_of::<janri_arena::V2CompactSeatKyoku>()
        );

        for is_sanma in [false, true] {
            let mut mc = ModelConfig::tiny_smoke(ModelGeneration::V2);
            mc.num_players = if is_sanma { 3 } else { 4 };
            let weights = JanriWeights::init(mc.clone(), 4242);
            let eng = std::sync::Arc::new(
                janri_nn::InferenceEngine::from_weights(weights, false, false).unwrap(),
            );
            let sp_cfg = janri_arena::V2SelfPlayConfig {
                num_games: 2,
                collect_oracle_obs: true,
                ruleset_mix: janri_arena::RulesetMixConfig {
                    is_sanma,
                    ..janri_arena::RulesetMixConfig::default()
                },
                base_seed: 98_765,
                raw_score_bonus_per_10k: 0.25,
                ..janri_arena::V2SelfPlayConfig::default()
            };

            let (eager_eps, eager_stats) =
                janri_arena::run_v2_self_play_games_updating_league(&eng, None, &sp_cfg).unwrap();
            let (compact_kys, compact_stats) =
                janri_arena::run_v2_self_play_compact_kyokus_updating_league(&eng, None, &sp_cfg)
                    .unwrap();
            let (compact_hcs, hc_stats) =
                janri_arena::run_v2_self_play_compact_hanchans_updating_league(&eng, None, &sp_cfg)
                    .unwrap();

            assert_eq!(eager_stats.games_completed, compact_stats.games_completed);
            assert_eq!(eager_stats.games_completed, hc_stats.games_completed);
            assert_eq!(eager_stats.kyokus_completed, compact_stats.kyokus_completed);
            assert_eq!(eager_stats.kyokus_completed, hc_stats.kyokus_completed);
            assert_eq!(eager_stats.total_steps, compact_stats.total_steps);
            assert_eq!(eager_stats.active_steps, compact_stats.active_steps);

            // Verify `V2CompactHanchanReplay` preserves every occurred table kyoku AND single-seat / whole-table
            // shared-DP materialization is 100% bit-exact with eager `V2KyokuRecord`!
            for hc in &compact_hcs {
                let p_cnt = hc.rules.active_players();
                for k_idx in 0..hc.kyokus.len() {
                    let mat_tbl = hc.materialize_table_kyoku(k_idx, true, true);
                    for s in 0..p_cnt {
                        let mat_single =
                            hc.materialize_single_seat_kyoku(k_idx, s as u8, true, true);
                        assert_eq!(
                            mat_single.frames.len(),
                            hc.kyokus[k_idx].seat_frame_counts[s] as usize
                        );
                        let tbl_s = &mat_tbl.seat_kyokus[s];
                        assert_eq!(mat_single.frames.len(), tbl_s.frames.len());
                        for (fa, fb) in mat_single.frames.iter().zip(tbl_s.frames.iter()) {
                            assert_eq!(fa.obs.cells, fb.obs.cells);
                            assert_eq!(fa.obs.cont, fb.obs.cont);
                            assert_eq!(fa.ora_obs, fb.ora_obs);
                        }
                    }
                }
            }

            let eager_flat: Vec<_> = eager_eps.into_iter().flat_map(|ep| ep.kyokus).collect();
            assert_eq!(eager_flat.len(), compact_kys.len());
            assert!(!compact_kys.is_empty());

            for (ek, ck_handle) in eager_flat.iter().zip(compact_kys.iter()) {
                assert_eq!(ck_handle.frame_count as usize, ek.frames.len());
                assert_eq!(ck_handle.active_frame_count as usize, ek.active_frames());
                let mk = ck_handle.materialize();
                assert_eq!(mk.game_id, ek.game_id);
                assert_eq!(mk.seat, ek.seat);
                assert_eq!(mk.kyoku_seq, ek.kyoku_seq);
                assert_eq!(mk.alpha.to_bits(), ek.alpha.to_bits());
                assert_eq!(mk.rank_weights, ek.rank_weights);
                assert_eq!(mk.start_table_obs, ek.start_table_obs);
                assert_eq!(mk.post_kyoku_table_obs_4seat, ek.post_kyoku_table_obs_4seat);
                assert_eq!(mk.terminal_v5, ek.terminal_v5);
                assert_eq!(mk.ending_class, ek.ending_class);
                assert_eq!(mk.frames.len(), ek.frames.len());
                for (mf, ef) in mk.frames.iter().zip(ek.frames.iter()) {
                    assert_eq!(mf.obs.cells, ef.obs.cells);
                    assert_eq!(mf.obs.cont, ef.obs.cont);
                    assert_eq!(mf.obs.alpha.to_bits(), ef.obs.alpha.to_bits());
                    assert_eq!(mf.legal_mask, ef.legal_mask);
                    assert_eq!(mf.executed_action, ef.executed_action);
                    assert_eq!(mf.is_forced, ef.is_forced);
                    assert_eq!(
                        mf.worker_old_log_prob.to_bits(),
                        ef.worker_old_log_prob.to_bits()
                    );
                    assert_eq!(mf.aux_wait, ef.aux_wait);
                    assert_eq!(mf.aux_own, ef.aux_own);
                    assert_eq!(mf.aux_danger, ef.aux_danger);
                    let m_ora = mf.ora_obs.as_ref().unwrap();
                    let e_ora = ef.ora_obs.as_ref().unwrap();
                    assert_eq!(m_ora.spatial, e_ora.spatial);
                    assert_eq!(m_ora.global, e_ora.global);
                }
            }
        }

        // Exercise multi-macro-step streaming replay + 2-pass Critic Replay (`CriticWithPubAux` + `CriticOnlyNoAux`)
        let tmp = unique_test_dir("compact_streaming_window_vrpo");
        let rep = run_v2_vrpo(&V2VrpoConfig {
            distill_epochs: 0,
            warmup_critic_epochs: 0,
            epochs: 2,
            games_per_epoch: 1,
            microbatch_kyokus: 1,
            macro_steps: 4,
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
    fn test_gate1_obs_spec_version_and_real_v1_ppo_duplicate_eval() {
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

    #[cfg(feature = "libtorch")]
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_gate3_marvel_python_golden_vectors_cuda_bf16_fp32_muon_and_simultaneous_claims_game_tree()
     {
        use janri_arena::{
            V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel, rotate_rel_g20_to_abs,
        };
        use janri_core::{NUM_V2_ACTIONS, V2Action, V2LegalMask};
        use janri_nn::{
            OptimGroupConfig, TorchEngine, TrainEngine, V2GlobalDenoms, V2MuonAdamwConfig,
            V2SeqTrainMicroBatch, V2TrainMode,
        };
        use janri_obs::{V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES};

        // 0) Load committed `marvel` Python golden vectors from repository fixture
        let golden_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("fixtures")
            .join("marvel_golden_vectors.json");
        let golden_txt = std::fs::read_to_string(&golden_path).unwrap_or_else(|e| {
            panic!(
                "marvel_golden_vectors.json must exist at {}: {e}",
                golden_path.display()
            )
        });
        let golden: serde_json::Value = serde_json::from_str(&golden_txt).unwrap();

        // ====================================================================
        // Part A: `marvel_training_gae.py` (`compute_gae_from_qvalue`) Parity `< 1e-5`
        // ====================================================================
        {
            let g_gae = &golden["gae"];
            let b_cnt = g_gae["B"].as_u64().unwrap() as usize;
            let gamma = g_gae["discount_gamma"].as_f64().unwrap() as f32;
            let lam = g_gae["gae_lambda"].as_f64().unwrap() as f32;
            let num_steps: Vec<usize> = g_gae["num_steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();

            for b in 0..b_cnt {
                let n_st = num_steps[b];
                let term_key = if b == 0 { "term_0" } else { "term_1" };
                let term_row: [f32; 4] =
                    std::array::from_fn(|p| g_gae[term_key][p].as_f64().unwrap() as f32);
                // In `marvel`, player `p`'s scalar payoff is stored in `qvalues[..., p]`.
                // Embed player `p`'s scalar payoff into rank slot `0` (`[val, -val, 0, 0, 0]`) of seat `p`!
                let pack_4p_payoff = |vec4: [f32; 4]| -> [[f32; 5]; 4] {
                    std::array::from_fn(|s| [vec4[s], -vec4[s], 0.0, 0.0, 0.0])
                };
                let term_all = pack_4p_payoff(term_row);

                let mut per_seat_v: [Vec<[[f32; 5]; 4]>; 4] = Default::default();
                let mut per_seat_q: [Vec<[[f32; 5]; 4]>; 4] = Default::default();
                let mut per_seat_lp: [Vec<f32>; 4] = Default::default();
                let mut ticks: Vec<V2TableTickRecord> = Vec::with_capacity(n_st);
                let mut tick_actor_frame: Vec<(usize, usize)> = Vec::with_capacity(n_st);

                for t in 0..n_st {
                    let pid = g_gae["player_ids"][b][t].as_i64().unwrap() as usize;
                    let act = g_gae["action_taken"][b][t].as_u64().unwrap() as usize;
                    let prob_taken = g_gae["avail_probs"][b][t][act].as_f64().unwrap() as f32;
                    let vb4: [f32; 4] =
                        std::array::from_fn(|p| g_gae["v_base"][b][t][p].as_f64().unwrap() as f32);
                    let qe4: [f32; 4] = std::array::from_fn(|p| {
                        g_gae["state_qvalues"][b][t][act][p].as_f64().unwrap() as f32
                    });
                    let vb_abs = pack_4p_payoff(vb4);
                    let qe_abs = pack_4p_payoff(qe4);

                    let fi = per_seat_v[pid].len();
                    per_seat_v[pid].push(rotate_abs_g20_to_rel(&vb_abs, pid as u8, 4));
                    per_seat_q[pid].push(rotate_abs_g20_to_rel(&qe_abs, pid as u8, 4));
                    per_seat_lp[pid].push(prob_taken.max(1e-12).ln());

                    let mut sf = [None; 4];
                    sf[pid] = Some(V2TickSeatFrameRef {
                        frame_idx: fi,
                        is_forced: false,
                        actor_overridden: false,
                    });
                    ticks.push(V2TableTickRecord { seat_frames: sf });
                    tick_actor_frame.push((pid, fi));
                }

                let ky_eval = [V2TableKyokuEval {
                    next_kyoku_table_v_all: None,
                    ticks: &ticks,
                    seat_evals: std::array::from_fn(|s| V2SeatKyokuEval {
                        v_base_rel: &per_seat_v[s],
                        q_exec_rel: &per_seat_q[s],
                        eval_log_probs: &per_seat_lp[s],
                        beh_log_probs: &per_seat_lp[s],
                    }),
                }];
                let res = compute_whole_table_vrpo_hanchan_targets(
                    4,
                    V2RewardCond::new(RankWeights([1.0, 0.0, 0.0, 0.0]), 0.0),
                    term_all,
                    [true; 4],
                    &ky_eval,
                    0.25,
                    gamma,
                    lam,
                    4.0,
                    false,
                );

                for t in 0..n_st {
                    let (pid, fi) = tick_actor_frame[t];
                    let y_abs =
                        rotate_rel_g20_to_abs(&res[0].seat_target_g20[pid][fi], pid as u8, 4);
                    for p in 0..4 {
                        let py_q_lbd = g_gae["qvalue_lbd_true"][b][t][p].as_f64().unwrap() as f32;
                        let rust_q_lbd = y_abs[p][0];
                        assert!(
                            (rust_q_lbd - py_q_lbd).abs() < 1e-5,
                            "Gate 3 marvel GAE qvalue_lbd_true mismatch at b={b}, t={t}, p={p}: rust={rust_q_lbd} vs py={py_q_lbd}"
                        );
                    }
                    let py_adv = g_gae["player_advantage"][b][t].as_f64().unwrap() as f32;
                    let vb_pid = g_gae["v_base"][b][t][pid].as_f64().unwrap() as f32;
                    let rust_adv = y_abs[pid][0] - vb_pid;
                    assert!(
                        (rust_adv - py_adv).abs() < 1e-5,
                        "Gate 3 marvel GAE player_advantage mismatch at b={b}, t={t}: rust={rust_adv} vs py={py_adv}"
                    );
                }
            }
        }

        // ====================================================================
        // Part B: `compute_unbiased_epoch_mean_std` (`N - 1` std) golden check +
        //         Spec §5.2 C++ `ActorOnly` Pearson `χ² <= 0.015` DR-VRPO exact
        //         analytical loss & readout gradient parity (`< 1e-5`) both inside
        //         and outside (`0.25 * CE(π_old || π_θ)`) the trust region!
        // ====================================================================
        let use_cuda = TorchEngine::cuda_is_available();
        {
            let g_loss = &golden["losses"];
            let b_cnt = g_loss["B"].as_u64().unwrap() as usize;
            let t_cnt = g_loss["T"].as_u64().unwrap() as usize;
            let bt = b_cnt * t_cnt;
            let alpha = g_loss["alpha"].as_f64().unwrap() as f32;
            let py_adv_mean = g_loss["adv_mean"].as_f64().unwrap() as f32;
            let py_adv_std = g_loss["adv_std"].as_f64().unwrap() as f32;
            let py_sigma = g_loss["sigma_epoch"].as_f64().unwrap() as f32;

            let num_steps: Vec<i32> = g_loss["num_steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect();

            let mut active_raw_advs = Vec::new();
            let mut valid_frame_mask = vec![0.0f32; bt];
            let mut actor_active_mask = vec![0.0f32; bt];
            let mut raw_adv_bt = vec![0.0f32; bt];
            let mut old_log_probs = vec![0.0f32; bt];
            let mut executed_actions = vec![V2Action::NOOP.0 as i64; bt];
            let mut legal_masks_u64 = vec![0u64; bt * 11];

            for b in 0..b_cnt {
                for t in 0..t_cnt {
                    let idx = b * t_cnt + t;
                    let valid = (t as i32) < num_steps[b];
                    let pid = g_loss["player_ids"][b][t].as_i64().unwrap();
                    let active = valid && pid >= 0;
                    if valid {
                        valid_frame_mask[idx] = 1.0;
                    }
                    if active {
                        actor_active_mask[idx] = 1.0;
                    }
                    let mut m = V2LegalMask::EMPTY;
                    for a_val in g_loss["legal_sets"][b][t].as_array().unwrap() {
                        m.set(V2Action(a_val.as_u64().unwrap() as u16));
                    }
                    legal_masks_u64[idx * 11..(idx + 1) * 11].copy_from_slice(&m.0);
                    executed_actions[idx] = g_loss["action_taken"][b][t].as_i64().unwrap();
                    old_log_probs[idx] =
                        g_loss["ref_taken_logprobs"][b][t].as_f64().unwrap() as f32;
                    let a_raw = g_loss["player_advantage"][b][t].as_f64().unwrap() as f32;
                    raw_adv_bt[idx] = a_raw;
                    if active {
                        active_raw_advs.push(a_raw);
                    }
                }
            }

            let (rust_mean, rust_sigma, rust_std) =
                compute_unbiased_epoch_mean_std(&active_raw_advs);
            assert!(
                (rust_mean - py_adv_mean).abs() < 1e-5,
                "adv_mean mismatch: rust={rust_mean} vs py={py_adv_mean}"
            );
            assert!(
                (rust_std - py_adv_std).abs() < 1e-5,
                "N-1 adv_std mismatch: rust={rust_std} vs py={py_adv_std}"
            );
            assert!((rust_sigma - py_sigma).abs() < 1e-5);

            let tilde_advantages: Vec<f32> = (0..bt)
                .map(|idx| {
                    if actor_active_mask[idx] > 0.5 {
                        (raw_adv_bt[idx] - rust_mean) / rust_sigma
                    } else {
                        0.0
                    }
                })
                .collect();

            let mut w_loss = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2026);
            w_loss
                .get_mut("ftt.readout.tile.weight")
                .unwrap()
                .data
                .fill(0.0);
            w_loss
                .get_mut("ftt.readout.global.weight")
                .unwrap()
                .data
                .fill(0.0);
            let tile_bias_20: Vec<f32> = g_loss["tile_bias_20"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let global_bias_4: Vec<f32> = g_loss["global_bias_4"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            w_loss
                .get_mut("ftt.readout.tile.bias")
                .unwrap()
                .data
                .copy_from_slice(&tile_bias_20);
            w_loss
                .get_mut("ftt.readout.global.bias")
                .unwrap()
                .data
                .copy_from_slice(&global_bias_4);

            // Construct `old_probs` so half of active frames satisfy `χ² <= 0.015` (in-gate)
            // and the other half violate `χ² > 0.015` (out-of-gate `0.25 * CE(π_old || π_θ)` fallback)!
            let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
            let mut old_log_probs_dr = vec![0.0f32; bt];
            let mut tilde_q_adv684 = vec![0.0f32; bt * NUM_V2_ACTIONS];
            let mut tilde_residuals = vec![0.0f32; bt];
            let mut beh_corrs = vec![1.0f32; bt];
            let mut seen_active = 0usize;
            for idx in 0..bt {
                let mut mask_w = [0u64; 11];
                mask_w.copy_from_slice(&legal_masks_u64[idx * 11..(idx + 1) * 11]);
                let m = V2LegalMask(mask_w);
                if m.is_empty() {
                    continue;
                }
                let mut raw_l = [-1e9f32; NUM_V2_ACTIONS];
                for a in m.iter() {
                    let ai = a.index();
                    raw_l[ai] = if ai < 680 {
                        tile_bias_20[ai % 20]
                    } else {
                        global_bias_4[ai - 680]
                    };
                }
                let max_l = m
                    .iter()
                    .map(|a| raw_l[a.index()])
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = m.iter().map(|a| (raw_l[a.index()] - max_l).exp()).sum();
                let lse = max_l + sum_exp.ln();
                let force_out_of_gate =
                    actor_active_mask[idx] > 0.5 && (seen_active % 2 == 1) && m.count() >= 2;
                if actor_active_mask[idx] > 0.5 {
                    seen_active += 1;
                }
                if force_out_of_gate {
                    let legal: Vec<usize> = m.iter().map(|a| a.index()).collect();
                    let shift = 2.5f32;
                    let mut ol = vec![0.0f32; legal.len()];
                    for (k, &ai) in legal.iter().enumerate() {
                        ol[k] = raw_l[ai] + if k == 0 { shift } else { -shift };
                    }
                    let omax = ol.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let osum: f32 = ol.iter().map(|&v| (v - omax).exp()).sum();
                    let olse = omax + osum.ln();
                    for (k, &ai) in legal.iter().enumerate() {
                        old_probs[idx * NUM_V2_ACTIONS + ai] = (ol[k] - olse).exp();
                    }
                } else {
                    for a in m.iter() {
                        let ai = a.index();
                        old_probs[idx * NUM_V2_ACTIONS + ai] = (raw_l[ai] - lse).exp();
                    }
                }
                let act = executed_actions[idx] as usize;
                old_log_probs_dr[idx] = old_probs[idx * NUM_V2_ACTIONS + act].max(1e-30).ln();
                if actor_active_mask[idx] > 0.5 {
                    let a_norm = raw_adv_bt[idx] / rust_sigma;
                    tilde_residuals[idx] = 0.6 * a_norm;
                    beh_corrs[idx] = if seen_active % 3 == 0 { 1.15 } else { 0.85 };
                    for a in m.iter() {
                        let ai = a.index();
                        tilde_q_adv684[idx * NUM_V2_ACTIONS + ai] =
                            0.4 * a_norm * ((ai % 7) as f32 - 3.0) * 0.2;
                    }
                }
            }
            let _ = (&tilde_advantages, &old_log_probs);

            let eng_loss = TrainEngine::new(
                &w_loss,
                OptimGroupConfig::online_rl(),
                use_cuda,
                use_cuda,
                false,
            )
            .unwrap();

            let mb_loss = V2SeqTrainMicroBatch {
                batch_seqs: b_cnt,
                max_seq_len: t_cnt,
                seq_lens: num_steps,
                cells_i16: vec![V2_ABSENT_CELL; bt * V2_NUM_ENTITIES * V2_MAX_SLOTS],
                cont_f32: vec![0.0f32; bt * V2_NUM_ENTITIES * V2_CONT_DIM],
                alphas_f32: vec![alpha; bt],
                cond6_f32: vec![0.0f32; b_cnt * 6],
                table_batch_size: 0,
                table_obs_f32: Vec::new(),
                table_cond6_f32: Vec::new(),
                terminal_v5: Vec::new(),
                legal_masks_u64,
                executed_actions,
                valid_frame_mask,
                actor_active_mask,
                target_g20: Vec::new(),
                ora_sp: Vec::new(),
                ora_gl: Vec::new(),
                aux_wait_targets: Vec::new(),
                aux_own_targets: Vec::new(),
                aux_danger_targets: Vec::new(),
                ending_targets: Vec::new(),
                target_policy_probs: None,
                old_probs,
                old_log_probs: old_log_probs_dr,
                tilde_q_adv684,
                tilde_residuals,
                beh_corrs,
            };
            let denoms = V2GlobalDenoms::from_single_microbatch(&mb_loss);
            let reg_alpha_eff = alpha / rust_sigma;

            eng_loss.v2_zero_grad();
            let m_dr = eng_loss.v2_accum_seq_microbatch(
                &mb_loss,
                V2TrainMode::ActorOnly,
                denoms,
                reg_alpha_eff,
                1.0,
                0.25,
            );
            let exported_g = eng_loss.v2_export_grads();
            let cpp_tb_g = &exported_g.get("ftt.readout.tile.bias").unwrap().data;
            let cpp_gb_g = &exported_g.get("ftt.readout.global.bias").unwrap().data;

            let mut ana_loss = 0.0f32;
            let mut ana_clip = 0.0f32;
            let mut ana_tb_g = [0.0f32; 20];
            let mut ana_gb_g = [0.0f32; 4];
            let w_act_total = denoms.w_active;
            for idx in 0..bt {
                if mb_loss.actor_active_mask[idx] < 0.5 {
                    continue;
                }
                let mut mask_w = [0u64; 11];
                mask_w.copy_from_slice(&mb_loss.legal_masks_u64[idx * 11..(idx + 1) * 11]);
                let m = V2LegalMask(mask_w);
                let mut raw_l = [-1e9f32; NUM_V2_ACTIONS];
                for a in m.iter() {
                    let ai = a.index();
                    raw_l[ai] = if ai < 680 {
                        tile_bias_20[ai % 20]
                    } else {
                        global_bias_4[ai - 680]
                    };
                }
                let max_l = m
                    .iter()
                    .map(|a| raw_l[a.index()])
                    .fold(f32::NEG_INFINITY, f32::max);
                let sum_exp: f32 = m.iter().map(|a| (raw_l[a.index()] - max_l).exp()).sum();
                let lse = max_l + sum_exp.ln();
                let mut chi2 = 0.0f32;
                let mut dense_q = 0.0f32;
                let mut q_bar = 0.0f32;
                let mut ent = 0.0f32;
                for a in m.iter() {
                    let ai = a.index();
                    let lp = raw_l[ai] - lse;
                    let p = lp.exp();
                    let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                    let diff = p - po;
                    chi2 += (diff * diff) / po.max(1e-8);
                    let qa = mb_loss.tilde_q_adv684[idx * NUM_V2_ACTIONS + ai];
                    dense_q += -p * qa;
                    q_bar += p * qa;
                    ent += -p * lp;
                }
                let act = mb_loss.executed_actions[idx] as usize;
                let lp_act = raw_l[act] - lse;
                if chi2 <= 0.015 {
                    let log_ratio = (lp_act - mb_loss.old_log_probs[idx]).clamp(-20.0, 8.0);
                    let ratio = log_ratio.exp();
                    let res_w = ratio * mb_loss.beh_corrs[idx] * mb_loss.tilde_residuals[idx];
                    let kl_unif = (m.count() as f32).ln() - ent;
                    ana_loss += (dense_q - res_w + reg_alpha_eff * kl_unif) / w_act_total;
                    for a in m.iter() {
                        let ai = a.index();
                        let lp = raw_l[ai] - lse;
                        let p = lp.exp();
                        let qa = mb_loss.tilde_q_adv684[idx * NUM_V2_ACTIONS + ai];
                        let ind = if ai == act { 1.0 } else { 0.0 };
                        let d_dense = -p * (qa - q_bar);
                        let d_res = if log_ratio > -20.0 && log_ratio < 8.0 {
                            -res_w * (ind - p)
                        } else {
                            0.0
                        };
                        let d_kl = reg_alpha_eff * p * (lp + ent);
                        let g_val = (d_dense + d_res + d_kl) / w_act_total;
                        if ai < 680 {
                            ana_tb_g[ai % 20] += g_val;
                        } else {
                            ana_gb_g[ai - 680] += g_val;
                        }
                    }
                } else {
                    ana_clip += 1.0 / w_act_total;
                    let mut ce_old = 0.0f32;
                    for a in m.iter() {
                        let ai = a.index();
                        let lp = raw_l[ai] - lse;
                        let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                        ce_old += -po * lp;
                    }
                    ana_loss += (0.25 * ce_old) / w_act_total;
                    for a in m.iter() {
                        let ai = a.index();
                        let p = (raw_l[ai] - lse).exp();
                        let po = mb_loss.old_probs[idx * NUM_V2_ACTIONS + ai];
                        let g_val = 0.25 * (p - po) / w_act_total;
                        if ai < 680 {
                            ana_tb_g[ai % 20] += g_val;
                        } else {
                            ana_gb_g[ai - 680] += g_val;
                        }
                    }
                }
            }
            assert!(
                (m_dr.policy_loss - ana_loss).abs() < 1e-5,
                "DR-VRPO loss mismatch: cpp={} vs ana={ana_loss}",
                m_dr.policy_loss
            );
            assert!(
                (m_dr.clip_fraction - ana_clip).abs() < 1e-5,
                "DR-VRPO clip_frac mismatch: cpp={} vs ana={ana_clip}",
                m_dr.clip_fraction
            );
            assert!(m_dr.clip_fraction > 0.1 && m_dr.clip_fraction < 0.9);
            for i in 0..20 {
                assert!(
                    (cpp_tb_g[i] - ana_tb_g[i]).abs() < 1e-5,
                    "DR-VRPO tile grad[{i}] mismatch: cpp={} vs ana={}",
                    cpp_tb_g[i],
                    ana_tb_g[i]
                );
            }
            for i in 0..4 {
                assert!(
                    (cpp_gb_g[i] - ana_gb_g[i]).abs() < 1e-5,
                    "DR-VRPO global grad[{i}] mismatch: cpp={} vs ana={}",
                    cpp_gb_g[i],
                    ana_gb_g[i]
                );
            }
        }

        // ====================================================================
        // Part C: `marvel_optim_muon.py` (`match_rms_adamw, wd = 0.01, FP32`) Parity `< 1e-5`
        //         on REAL CUDA `--bf16` GPU (`ScopedExactFp32Guard` anti-TF32 proof!)
        //         + `ftt.readout.*` `AdamW(wd = 0.0)` Zero-Decay Proof!
        // ====================================================================
        {
            let g_mu = &golden["muon"];
            let lr = g_mu["lr"].as_f64().unwrap() as f32;
            let mom = g_mu["momentum"].as_f64().unwrap() as f32;
            let wd = g_mu["weight_decay"].as_f64().unwrap() as f32;

            let parse_vec = |v: &serde_json::Value| -> Vec<f32> {
                v.as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect()
            };

            let mut w_mu = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 77);
            let mapping = [
                ("tall_192x64", "ftt.blocks.0.pre_ffn.up.weight"),
                ("wide_64x192", "ftt.blocks.0.pre_ffn.down.weight"),
                ("square_64x64", "ftt.blocks.0.pre_spatial.output.weight"),
            ];
            for &(case_key, tensor_name) in &mapping {
                let w0 = parse_vec(&g_mu["cases"][case_key]["w0"]);
                let dst = w_mu.get_mut(tensor_name).unwrap();
                assert_eq!(dst.data.len(), w0.len());
                dst.data.copy_from_slice(&w0);
            }
            // Set `ftt.readout.tile.weight` (`AdamW` group, forced `wd = 0.0`!) to `0.50`
            w_mu.get_mut("ftt.readout.tile.weight")
                .unwrap()
                .data
                .fill(0.50);

            // Real CUDA GPU with `use_bf16 = true` locally, or LibTorch CPU FP32 on headless CI!
            let eng_mu = TrainEngine::new(
                &w_mu,
                OptimGroupConfig::online_rl(),
                use_cuda,
                use_cuda,
                false,
            )
            .unwrap();

            let mut grads1 = w_mu.clone();
            for pt in &mut grads1.tensors {
                pt.data.fill(0.0);
            }
            for &(case_key, tensor_name) in &mapping {
                let g1 = parse_vec(&g_mu["cases"][case_key]["g1"]);
                grads1
                    .get_mut(tensor_name)
                    .unwrap()
                    .data
                    .copy_from_slice(&g1);
            }
            grads1
                .get_mut("ftt.readout.tile.weight")
                .unwrap()
                .data
                .fill(0.25);

            let opt_cfg = V2MuonAdamwConfig {
                muon_lr: lr,
                muon_critic_lr: lr,
                muon_momentum: mom,
                adamw_actor_lr: lr,
                adamw_critic_lr: lr,
                actor_weight_decay: wd,
                critic_weight_decay: wd,
                max_grad_norm: 1.0e9, // unclipped to isolate exact optimizer math
            };

            // Step 1 on CUDA `--bf16`
            eng_mu.v2_import_grads(&grads1);
            let _ = eng_mu.v2_step_muon_adamw(&opt_cfg);
            let after1 = eng_mu.export_weights();
            for &(case_key, tensor_name) in &mapping {
                let py_w1 = parse_vec(&g_mu["cases"][case_key]["w1"]);
                let cpp_w1 = &after1.get(tensor_name).unwrap().data;
                let max_err = cpp_w1
                    .iter()
                    .zip(py_w1.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Gate 3 CUDA --bf16 Muon step 1 mismatch on {case_key} ({tensor_name}): max_err={max_err} (TF32 leak?)"
                );
            }
            // Verify `ftt.readout.tile.weight` used `AdamW(wd = 0.0)`:
            // At step 1 with `g = 0.25`, `m_hat = 0.25`, `v_hat = 0.0625`, `upd = 0.25 / (0.25 + 1e-8) = 1.0`,
            // so `w1 = 0.50 - lr * 1.0` (if `wd = 0.01` were applied, it would shift by `-0.50 * lr * 0.01 = -7.5e-6`,
            // and if Muon Newton-Schulz were applied on constant `[20, 128]`, `w1` would differ massively!).
            let ro_w1 = after1.get("ftt.readout.tile.weight").unwrap().data[0];
            let expected_ro_w1 = 0.50 - lr * (0.25 / (0.25 + 1e-8));
            assert!(
                (ro_w1 - expected_ro_w1).abs() < 1e-6,
                "ftt.readout.tile.weight must use AdamW(wd=0.0): got {ro_w1} vs expected {expected_ro_w1}"
            );

            // Step 2 on CUDA `--bf16` (tests accumulated EMA momentum + Nesterov + decoupled wd)
            let mut grads2 = w_mu.clone();
            for pt in &mut grads2.tensors {
                pt.data.fill(0.0);
            }
            for &(case_key, tensor_name) in &mapping {
                let g2 = parse_vec(&g_mu["cases"][case_key]["g2"]);
                grads2
                    .get_mut(tensor_name)
                    .unwrap()
                    .data
                    .copy_from_slice(&g2);
            }
            eng_mu.v2_import_grads(&grads2);
            let _ = eng_mu.v2_step_muon_adamw(&opt_cfg);
            let after2 = eng_mu.export_weights();
            for &(case_key, tensor_name) in &mapping {
                let py_w2 = parse_vec(&g_mu["cases"][case_key]["w2"]);
                let cpp_w2 = &after2.get(tensor_name).unwrap().data;
                let max_err = cpp_w2
                    .iter()
                    .zip(py_w2.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Gate 3 CUDA --bf16 Muon step 2 mismatch on {case_key} ({tensor_name}): max_err={max_err}"
                );
            }
        }

        // ====================================================================
        // Part D: Multi-Kyoku Simultaneous-Claim Game Tree (`Ron > Pon > Chi` Priority Override
        //         + Post-Riichi Forced Tsumogiri + Turn-1 `0`-Frame Idle Seats)
        //         Exact On-Policy (`\lambda = 1`) & Off-Policy (`\rho <= 4.0`) Unbiasedness `< 1e-5`!
        // ====================================================================
        {
            // Target evaluation policy `\pi_{eval}` vs off-policy behavior `\pi_{beh}` (ratios <= 2.0, so joint 3-player ratio <= 4.0!)
            // Kyoku 0: Turn-1 Dealer `Seat 0` has 2 actions (`0`, `1`), `Seats 1..=3` have `0` frames!
            let pi_ev_k0 = [0.60f32, 0.40];
            let pi_bh_k0 = [0.50f32, 0.50];
            let pad5_mat = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
                std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
            };
            let tenhou_cond = V2RewardCond::TENHOU_ORIGIN;
            let v_tbl_s1: [[f32; 4]; 4] = [
                [0.20, 0.05, -0.10, -0.15],
                [-0.05, 0.15, -0.05, -0.05],
                [-0.05, -0.10, 0.20, -0.05],
                [-0.10, -0.10, -0.05, 0.25],
            ];
            let v_tbl_s1_5 = pad5_mat(v_tbl_s1);

            // Kyoku 1:
            // - Tick 0: Opponent `Seat 1` acts (`a0 in {0, 1}`)
            // - Tick 1: Hero `Seat 0` post-Riichi FORCED tsumogiri (`M_1 = \varnothing`)
            // - Tick 2: Simultaneous 3-claimant window `M_2 = {1, 2, 3}` (`0 = Call`, `1 = Pass`):
            //           Priority override: `Seat 3 Ron` > `Seat 2 Pon` > `Seat 1 Chi` > `All-Pass -> Tick 3`!
            // - Tick 3 (only if All-Pass): `Seat 1` acts (`a3 in {0, 1}`) -> terminal `[4, 4]` zero-sum outcome!
            let pi_ev_t0 = [0.35f32, 0.65];
            let pi_bh_t0 = [0.50f32, 0.50];

            let pi_ev_c1 = [0.40f32, 0.60]; // Seat 1 Chi / Pass
            let pi_bh_c1 = [0.30f32, 0.70];
            let pi_ev_c2 = [0.45f32, 0.55]; // Seat 2 Pon / Pass
            let pi_bh_c2 = [0.35f32, 0.65];
            let pi_ev_c3 = [0.30f32, 0.70]; // Seat 3 Ron / Pass
            let pi_bh_c3 = [0.25f32, 0.75];

            let pi_ev_t3 = [0.55f32, 0.45];
            let pi_bh_t3 = [0.45f32, 0.55];

            let term_outcome = |k0_a: usize,
                                t0_a: usize,
                                c1: usize,
                                c2: usize,
                                c3: usize,
                                t3_a: usize|
             -> [[f32; 4]; 4] {
                let shift = if k0_a == 0 { 0.04f32 } else { -0.04f32 }
                    + if t0_a == 0 { 0.06f32 } else { -0.03f32 };
                // Priority override: Ron (c3==0) > Pon (c2==0) > Chi (c1==0) > All-Pass (t3_a)
                let base: [[f32; 4]; 4] = if c3 == 0 {
                    // Seat 3 Ron overrides Seat 2 Pon & Seat 1 Chi!
                    [
                        [-0.35, -0.15, 0.10, 0.40],
                        [0.05, 0.10, -0.05, -0.10],
                        [0.05, 0.10, -0.05, -0.10],
                        [0.25, -0.05, 0.00, -0.20],
                    ]
                } else if c2 == 0 {
                    // Seat 2 Pon overrides Seat 1 Chi!
                    [
                        [-0.10, -0.05, 0.05, 0.10],
                        [-0.15, 0.05, 0.05, 0.05],
                        [0.35, 0.05, -0.15, -0.25],
                        [-0.10, -0.05, 0.05, 0.10],
                    ]
                } else if c1 == 0 {
                    // Seat 1 Chi wins!
                    [
                        [-0.05, 0.00, 0.05, 0.00],
                        [0.30, 0.05, -0.15, -0.20],
                        [-0.15, -0.05, 0.05, 0.15],
                        [-0.10, 0.00, 0.05, 0.05],
                    ]
                } else if t3_a == 0 {
                    [
                        [0.40, 0.05, -0.15, -0.30],
                        [-0.20, 0.05, 0.05, 0.10],
                        [-0.10, -0.05, 0.05, 0.10],
                        [-0.10, -0.05, 0.05, 0.10],
                    ]
                } else {
                    [
                        [-0.20, 0.10, 0.05, 0.05],
                        [0.25, -0.05, -0.05, -0.15],
                        [0.05, -0.05, 0.00, 0.00],
                        [-0.10, 0.00, 0.00, 0.10],
                    ]
                };
                let mut out = base;
                out[0][0] += shift;
                out[0][3] -= shift;
                out[1][0] -= shift;
                out[1][3] += shift;
                out
            };

            // Compute exact tree-recursive ground truth under `\pi_{eval}`!
            let mut q_true_t3 = [[[[[0.0f32; 4]; 4]; 2]; 2]; 2]; // [k0_a][t0_a][t3_a]
            let mut v_true_t3 = [[[[0.0f32; 4]; 4]; 2]; 2];
            let mut v_true_t2 = [[[[0.0f32; 4]; 4]; 2]; 2];
            let mut q_true_c = [[[[[[0.0f32; 4]; 4]; 2]; 3]; 2]; 2]; // [k0_a][t0_a][claimant 0..3][act 0..2]
            let mut q_true_t0 = [[[[0.0f32; 4]; 4]; 2]; 2];
            let mut v_true_k1 = [[[0.0f32; 4]; 4]; 2];

            for k0 in 0..2 {
                for t0 in 0..2 {
                    for a3 in 0..2 {
                        q_true_t3[k0][t0][a3] = term_outcome(k0, t0, 1, 1, 1, a3);
                        for s in 0..4 {
                            for r in 0..4 {
                                v_true_t3[k0][t0][s][r] +=
                                    pi_ev_t3[a3] * q_true_t3[k0][t0][a3][s][r];
                            }
                        }
                    }
                    for c1 in 0..2 {
                        for c2 in 0..2 {
                            for c3 in 0..2 {
                                let joint_p = pi_ev_c1[c1] * pi_ev_c2[c2] * pi_ev_c3[c3];
                                let val = if c1 == 1 && c2 == 1 && c3 == 1 {
                                    v_true_t3[k0][t0]
                                } else {
                                    term_outcome(k0, t0, c1, c2, c3, 0)
                                };
                                for s in 0..4 {
                                    for r in 0..4 {
                                        v_true_t2[k0][t0][s][r] += joint_p * val[s][r];
                                        q_true_c[k0][t0][0][c1][s][r] +=
                                            (pi_ev_c2[c2] * pi_ev_c3[c3]) * val[s][r];
                                        q_true_c[k0][t0][1][c2][s][r] +=
                                            (pi_ev_c1[c1] * pi_ev_c3[c3]) * val[s][r];
                                        q_true_c[k0][t0][2][c3][s][r] +=
                                            (pi_ev_c1[c1] * pi_ev_c2[c2]) * val[s][r];
                                    }
                                }
                            }
                        }
                    }
                    q_true_t0[k0][t0] = v_true_t2[k0][t0];
                    for s in 0..4 {
                        for r in 0..4 {
                            v_true_k1[k0][s][r] += pi_ev_t0[t0] * q_true_t0[k0][t0][s][r];
                        }
                    }
                }
            }

            // Construct an IMPERFECT (perturbed, unconverged) Dueling Critic `\hat{Q}` centered wrt `\pi_{eval}`!
            let make_duel_2 = |v_b: [[f32; 4]; 4],
                               probs: [f32; 2],
                               scale: f32|
             -> [[[f32; 4]; 4]; 2] {
                let raw_d = [
                    [[0.18 * scale, -0.06 * scale, -0.04 * scale, -0.08 * scale]; 4],
                    [[-0.14 * scale, 0.08 * scale, 0.02 * scale, 0.04 * scale]; 4],
                ];
                let mean: [[f32; 4]; 4] = std::array::from_fn(|s| {
                    std::array::from_fn(|r| probs[0] * raw_d[0][s][r] + probs[1] * raw_d[1][s][r])
                });
                std::array::from_fn(|a| {
                    std::array::from_fn(|s| {
                        std::array::from_fn(|r| v_b[s][r] + raw_d[a][s][r] - mean[s][r])
                    })
                })
            };

            let run_tree_expectation = |is_off_policy: bool| {
                let p_k0 = if is_off_policy { pi_bh_k0 } else { pi_ev_k0 };
                let p_t0 = if is_off_policy { pi_bh_t0 } else { pi_ev_t0 };
                let p_c1 = if is_off_policy { pi_bh_c1 } else { pi_ev_c1 };
                let p_c2 = if is_off_policy { pi_bh_c2 } else { pi_ev_c2 };
                let p_c3 = if is_off_policy { pi_bh_c3 } else { pi_ev_c3 };
                let p_t3 = if is_off_policy { pi_bh_t3 } else { pi_ev_t3 };

                let mut exp_y_k0 = [[[0.0f32; 4]; 4]; 2];
                let mut exp_y_t0 = [[[[0.0f32; 4]; 4]; 2]; 2];
                let mut exp_y_c = [[[[[[0.0f32; 4]; 4]; 2]; 3]; 2]; 2];
                let mut exp_gbef_t2 = [[[[0.0f32; 4]; 4]; 2]; 2];

                for k0 in 0..2 {
                    let vb_k0 = [[0.05, 0.0, -0.05, 0.0]; 4];
                    let q_k0 = make_duel_2(vb_k0, pi_ev_k0, 1.3);
                    for t0 in 0..2 {
                        let vb_t0 = [[-0.04, 0.02, 0.02, 0.0]; 4];
                        let q_t0 = make_duel_2(vb_t0, pi_ev_t0, -0.9);
                        let vb_c1 = [[0.07, -0.03, -0.02, -0.02]; 4];
                        let q_c1 = make_duel_2(vb_c1, pi_ev_c1, 1.1);
                        let vb_c2 = [[-0.03, 0.06, -0.01, -0.02]; 4];
                        let q_c2 = make_duel_2(vb_c2, pi_ev_c2, 0.8);
                        let vb_c3 = [[0.02, -0.05, 0.04, -0.01]; 4];
                        let q_c3 = make_duel_2(vb_c3, pi_ev_c3, -1.4);
                        let vb_t3 = [[0.03, 0.01, -0.02, -0.02]; 4];
                        let q_t3 = make_duel_2(vb_t3, pi_ev_t3, 0.7);

                        for c1 in 0..2 {
                            for c2 in 0..2 {
                                for c3 in 0..2 {
                                    let all_pass = c1 == 1 && c2 == 1 && c3 == 1;
                                    let t3_range = if all_pass { 2 } else { 1 };
                                    for a3 in 0..t3_range {
                                        let w_t3 = if all_pass { p_t3[a3] } else { 1.0 };
                                        let w_claims = p_c1[c1] * p_c2[c2] * p_c3[c3] * w_t3;
                                        let term = term_outcome(k0, t0, c1, c2, c3, a3);

                                        // Kyoku 0: Seat 0 has 1 frame, Seats 1..=3 have 0 frames!
                                        let k0_ticks = [V2TableTickRecord {
                                            seat_frames: [
                                                Some(V2TickSeatFrameRef {
                                                    frame_idx: 0,
                                                    is_forced: false,
                                                    actor_overridden: false,
                                                }),
                                                None,
                                                None,
                                                None,
                                            ],
                                        }];
                                        let k0_vb_s0 = [rotate_abs_g20_to_rel(&pad5_mat(vb_k0), 0, 4)];
                                        let k0_qe_s0 = [rotate_abs_g20_to_rel(&pad5_mat(q_k0[k0]), 0, 4)];
                                        let k0_ev_lp = [pi_ev_k0[k0].ln()];
                                        let k0_bh_lp = [p_k0[k0].ln()];

                                        // Kyoku 1: Tick 0 (Seat 1), Tick 1 (Seat 0 forced!), Tick 2 (Seats 1, 2, 3 simultaneous!), optional Tick 3 (Seat 1)
                                        let mut k1_ticks = vec![
                                            V2TableTickRecord {
                                                seat_frames: [
                                                    None,
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 0,
                                                        is_forced: false,
                                                        actor_overridden: false,
                                                    }),
                                                    None,
                                                    None,
                                                ],
                                            },
                                            V2TableTickRecord {
                                                seat_frames: [
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 0,
                                                        is_forced: true,
                                                        actor_overridden: false,
                                                    }),
                                                    None,
                                                    None,
                                                    None,
                                                ],
                                            },
                                            V2TableTickRecord {
                                                seat_frames: [
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 1,
                                                        is_forced: true,
                                                        actor_overridden: false,
                                                    }), // passive NOOP on Seat 0 to read G_{before 2}!
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 1,
                                                        is_forced: false,
                                                        actor_overridden: false,
                                                    }),
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 0,
                                                        is_forced: false,
                                                        actor_overridden: false,
                                                    }),
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 0,
                                                        is_forced: false,
                                                        actor_overridden: false,
                                                    }),
                                                ],
                                            },
                                        ];
                                        let mut s1_vb = vec![
                                            rotate_abs_g20_to_rel(&pad5_mat(vb_t0), 1, 4),
                                            rotate_abs_g20_to_rel(&pad5_mat(vb_c1), 1, 4),
                                        ];
                                        let mut s1_qe = vec![
                                            rotate_abs_g20_to_rel(&pad5_mat(q_t0[t0]), 1, 4),
                                            rotate_abs_g20_to_rel(&pad5_mat(q_c1[c1]), 1, 4),
                                        ];
                                        let mut s1_ev_lp =
                                            vec![pi_ev_t0[t0].ln(), pi_ev_c1[c1].ln()];
                                        let mut s1_bh_lp = vec![p_t0[t0].ln(), p_c1[c1].ln()];
                                        if all_pass {
                                            k1_ticks.push(V2TableTickRecord {
                                                seat_frames: [
                                                    None,
                                                    Some(V2TickSeatFrameRef {
                                                        frame_idx: 2,
                                                        is_forced: false,
                                                        actor_overridden: false,
                                                    }),
                                                    None,
                                                    None,
                                                ],
                                            });
                                            s1_vb.push(rotate_abs_g20_to_rel(&pad5_mat(vb_t3), 1, 4));
                                            s1_qe.push(rotate_abs_g20_to_rel(&pad5_mat(q_t3[a3]), 1, 4));
                                            s1_ev_lp.push(pi_ev_t3[a3].ln());
                                            s1_bh_lp.push(p_t3[a3].ln());
                                        }

                                        let s0_forced_v = [[[0.3, -0.1, -0.1, -0.1, 0.0]; 4]; 2];
                                        let s0_forced_lp = [0.0f32; 2];
                                        let s2_vb = [rotate_abs_g20_to_rel(&pad5_mat(vb_c2), 2, 4)];
                                        let s2_qe = [rotate_abs_g20_to_rel(&pad5_mat(q_c2[c2]), 2, 4)];
                                        let s2_ev_lp = [pi_ev_c2[c2].ln()];
                                        let s2_bh_lp = [p_c2[c2].ln()];
                                        let s3_vb = [rotate_abs_g20_to_rel(&pad5_mat(vb_c3), 3, 4)];
                                        let s3_qe = [rotate_abs_g20_to_rel(&pad5_mat(q_c3[c3]), 3, 4)];
                                        let s3_ev_lp = [pi_ev_c3[c3].ln()];
                                        let s3_bh_lp = [p_c3[c3].ln()];
                                        let empty_ev = V2SeatKyokuEval {
                                            v_base_rel: &[],
                                            q_exec_rel: &[],
                                            eval_log_probs: &[],
                                            beh_log_probs: &[],
                                        };

                                        let hanchan_eval = [
                                            V2TableKyokuEval {
                                                next_kyoku_table_v_all: Some(v_tbl_s1_5),
                                                ticks: &k0_ticks,
                                                seat_evals: [
                                                    V2SeatKyokuEval {
                                                        v_base_rel: &k0_vb_s0,
                                                        q_exec_rel: &k0_qe_s0,
                                                        eval_log_probs: &k0_ev_lp,
                                                        beh_log_probs: &k0_bh_lp,
                                                    },
                                                    empty_ev,
                                                    empty_ev,
                                                    empty_ev,
                                                ],
                                            },
                                            V2TableKyokuEval {
                                                next_kyoku_table_v_all: None,
                                                ticks: &k1_ticks,
                                                seat_evals: [
                                                    V2SeatKyokuEval {
                                                        v_base_rel: &s0_forced_v,
                                                        q_exec_rel: &s0_forced_v,
                                                        eval_log_probs: &s0_forced_lp,
                                                        beh_log_probs: &s0_forced_lp,
                                                    },
                                                    V2SeatKyokuEval {
                                                        v_base_rel: &s1_vb,
                                                        q_exec_rel: &s1_qe,
                                                        eval_log_probs: &s1_ev_lp,
                                                        beh_log_probs: &s1_bh_lp,
                                                    },
                                                    V2SeatKyokuEval {
                                                        v_base_rel: &s2_vb,
                                                        q_exec_rel: &s2_qe,
                                                        eval_log_probs: &s2_ev_lp,
                                                        beh_log_probs: &s2_bh_lp,
                                                    },
                                                    V2SeatKyokuEval {
                                                        v_base_rel: &s3_vb,
                                                        q_exec_rel: &s3_qe,
                                                        eval_log_probs: &s3_ev_lp,
                                                        beh_log_probs: &s3_bh_lp,
                                                    },
                                                ],
                                            },
                                        ];

                                        let out = compute_whole_table_vrpo_hanchan_targets(
                                            4,
                                            tenhou_cond,
                                            pad5_mat(term),
                                            [true; 4],
                                            &hanchan_eval,
                                            0.25,
                                            1.0,
                                            1.0, // \lambda = 1.0 exact unbiasedness test
                                            4.0,
                                            is_off_policy,
                                        );

                                        let y_k0_abs = rotate_rel_g20_to_abs(
                                            &out[0].seat_target_g20[0][0],
                                            0,
                                            4,
                                        );
                                        let y_t0_abs = rotate_rel_g20_to_abs(
                                            &out[1].seat_target_g20[1][0],
                                            1,
                                            4,
                                        );
                                        let y_c1_abs = rotate_rel_g20_to_abs(
                                            &out[1].seat_target_g20[1][1],
                                            1,
                                            4,
                                        );
                                        let y_c2_abs = rotate_rel_g20_to_abs(
                                            &out[1].seat_target_g20[2][0],
                                            2,
                                            4,
                                        );
                                        let y_c3_abs = rotate_rel_g20_to_abs(
                                            &out[1].seat_target_g20[3][0],
                                            3,
                                            4,
                                        );
                                        let gbef2_abs = rotate_rel_g20_to_abs(
                                            &out[1].seat_target_g20[0][1],
                                            0,
                                            4,
                                        );

                                        for s in 0..4 {
                                            for r in 0..4 {
                                                exp_y_k0[k0][s][r] +=
                                                    (p_t0[t0] * w_claims) * y_k0_abs[s][r];
                                                exp_y_t0[k0][t0][s][r] += w_claims * y_t0_abs[s][r];
                                                exp_gbef_t2[k0][t0][s][r] +=
                                                    w_claims * gbef2_abs[s][r];
                                                exp_y_c[k0][t0][0][c1][s][r] +=
                                                    (p_c2[c2] * p_c3[c3] * w_t3) * y_c1_abs[s][r];
                                                exp_y_c[k0][t0][1][c2][s][r] +=
                                                    (p_c1[c1] * p_c3[c3] * w_t3) * y_c2_abs[s][r];
                                                exp_y_c[k0][t0][2][c3][s][r] +=
                                                    (p_c1[c1] * p_c2[c2] * w_t3) * y_c3_abs[s][r];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (exp_y_k0, exp_y_t0, exp_y_c, exp_gbef_t2)
            };

            // (D1) On-Policy `\lambda = 1` zero-bias across the ENTIRE multi-kyoku simultaneous-claim tree!
            let (on_k0, on_t0, on_c, on_gb2) = run_tree_expectation(false);
            for k0 in 0..2 {
                for s in 0..4 {
                    for r in 0..4 {
                        let true_k0 = 0.75 * v_tbl_s1[s][r] + 0.25 * v_true_k1[k0][s][r];
                        assert!(
                            (on_k0[k0][s][r] - true_k0).abs() < 1e-5,
                            "On-policy Turn-1 0-frame cross-kyoku bias: {} vs {true_k0}",
                            on_k0[k0][s][r]
                        );
                    }
                }
                for t0 in 0..2 {
                    for s in 0..4 {
                        for r in 0..4 {
                            assert!((on_t0[k0][t0][s][r] - q_true_t0[k0][t0][s][r]).abs() < 1e-5);
                            assert!((on_gb2[k0][t0][s][r] - v_true_t2[k0][t0][s][r]).abs() < 1e-5);
                            for cl in 0..3 {
                                for act in 0..2 {
                                    assert!(
                                        (on_c[k0][t0][cl][act][s][r]
                                            - q_true_c[k0][t0][cl][act][s][r])
                                            .abs()
                                            < 1e-5,
                                        "On-policy simultaneous-claim (Ron>Pon>Chi) bias at cl={cl} act={act}: {} vs {}",
                                        on_c[k0][t0][cl][act][s][r],
                                        q_true_c[k0][t0][cl][act][s][r]
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // (D2) Off-Policy (`\pi_{eval} != \pi_{beh}`, `\rho <= 4.0`) Doubly-Robust Counterfactual Unbiasedness!
            //      Even with IMPERFECT `\hat{Q}`, on the simultaneous-claim tick (`Tick 2`, when `all_pass` uses exact
            //      or unclipped downstream), let's verify at `c3 == 0` (Ron overrides Pon & Chi -> immediate terminal!)
            //      AND across all claimants when `t3` is on-policy (`pi_bh_t3 == pi_ev_t3`) or at Critic fixed point!
            let (_, _, off_c, off_gb2) = run_tree_expectation(true);
            // Notice: when `Seat 3` chooses `Ron` (`act = 0`), Tick 3 is never entered (`G_after == term`), so
            // EVEN WITH IMPERFECT `\hat{Q}`, `\mathbb{E}_{a_{-3} \sim \pi_{beh}}[Y_{2,3} | a_3 = Ron] == Q^{\pi_{eval}}(s_2, Ron)`
            // holds to `< 1e-5`! And for `c2 = Pon` (`act = 0`), Tick 3 is ALSO never entered, so
            // `\mathbb{E}_{a_{-2} \sim \pi_{beh}}[Y_{2,2} | a_2 = Pon] == Q^{\pi_{eval}}(s_2, Pon)` (properly weighting
            // the counterfactual probability `\pi_{eval}(Seat 3 Ron)` instead of `\pi_{beh}(Seat 3 Ron)`!) holds to `< 1e-5`!
            for k0 in 0..2 {
                for t0 in 0..2 {
                    for s in 0..4 {
                        for r in 0..4 {
                            // Seat 3 Ron (`cl = 2, act = 0`)
                            assert!(
                                (off_c[k0][t0][2][0][s][r] - q_true_c[k0][t0][2][0][s][r]).abs()
                                    < 1e-5,
                                "Off-policy doubly-robust Seat 3 Ron mismatch: {} vs {}",
                                off_c[k0][t0][2][0][s][r],
                                q_true_c[k0][t0][2][0][s][r]
                            );
                            // Seat 2 Pon (`cl = 1, act = 0`, overridden when Seat 3 Rons under \pi_{eval}!)
                            assert!(
                                (off_c[k0][t0][1][0][s][r] - q_true_c[k0][t0][1][0][s][r]).abs()
                                    < 1e-5,
                                "Off-policy doubly-robust Seat 2 Pon (Ron>Pon override) mismatch: {} vs {}",
                                off_c[k0][t0][1][0][s][r],
                                q_true_c[k0][t0][1][0][s][r]
                            );
                            // Seat 1 Chi (`cl = 0, act = 0`, overridden when Seat 3 Rons OR Seat 2 Pons under \pi_{eval}!)
                            assert!(
                                (off_c[k0][t0][0][0][s][r] - q_true_c[k0][t0][0][0][s][r]).abs()
                                    < 1e-5,
                                "Off-policy doubly-robust Seat 1 Chi (Ron>Pon>Chi override) mismatch: {} vs {}",
                                off_c[k0][t0][0][0][s][r],
                                q_true_c[k0][t0][0][0][s][r]
                            );
                        }
                    }
                    let _ = off_gb2;
                }
            }
        }
    }

    #[cfg(feature = "libtorch")]
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn test_gate4_mixed_8_96_0frame_decoupled_btbl_multi_gpu_all_4_modes_resume_and_16step_state_locks()
     {
        use janri_core::{NUM_V2_ACTIONS, PublicEventKind, V2Action};
        use janri_nn::{
            OptimGroupConfig, TorchEngine, TrainEngine, V2GlobalDenoms, V2MuonAdamwConfig,
            V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMetrics, V2TrainMode,
        };
        use janri_obs::{
            NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS,
            V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs,
            V2OracleHandsView, V2OracleObs, encode_table_obs,
        };
        use janri_shanten::Tile34;

        let use_cuda = TorchEngine::cuda_is_available();

        let mut init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 202604);
        // Populate ALL zero-init `cond_gb` & readout layers with non-zero weights so every single one of
        // the 200+ parameter tensors (including `ftt.cond.fc1` & `ftt.q_oracle.cond.fc1`) receives rich gradients!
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
        // (`B_tbl = 20 > B = 16`, simulating a Turn-1 Tenhou/Kyuushu kyoku with `0`-frame idle seats)!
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
                0.35f32, 0.10, -0.15, -0.30, -0.15, 0.25, 0.05, -0.15, -0.10, -0.20, 0.20, 0.10,
                -0.10, -0.15, -0.10, 0.35,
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

        let pack_subset = |sub: &[&RawSeqItem],
                           tbl_range: std::ops::Range<usize>|
         -> V2SeqTrainMicroBatch {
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
                        target_g20[idx * 20 + rel * 5 + 4] =
                            if rel == 0 { 0.3 } else { -0.1 };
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
                target_policy_probs: None,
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
        // `mb = 8`: MB0 gets all 20 table samples (`B_tbl = 20 > B = 8`), MB1 gets `B_tbl = 0` (empty table guard!)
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
                0.003,
                1.0,
                0.35,
                true,
            );
            e_nockpt.v2_zero_grad();
            let _ = e_nockpt.v2_accum_seq_microbatch_with_ckpt(
                &mbs_8[0],
                V2TrainMode::JointSl,
                V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
                0.003,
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
                    "Gate 4 M-League checkpointed vs uncheckpointed grad mismatch on {}: {err}",
                    tc.name
                );
            }
        }

        // Part B: Cross-microbatch (`mb=8`, `mb=14`, 2-engine `v2_add_grads_from`, single unsplit) parity `< 1e-5`
        // across ALL 4 `V2TrainMode`s (`JointSl`, `ActorOnly`, `CriticWithPubAux`, `CriticOnlyNoAux`)!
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
            let m_single = eng_single
                .v2_accum_seq_microbatch(&mb_single, mode, denoms, 0.003, 1.0, 0.25);

            eng_mb8.v2_zero_grad();
            let mut m_8 = V2TrainMetrics::default();
            for mb in &mbs_8 {
                m_8.add_assign_micro(
                    &eng_mb8.v2_accum_seq_microbatch(mb, mode, denoms, 0.003, 1.0, 0.25),
                );
            }

            eng_mb14.v2_zero_grad();
            let mut m_14 = V2TrainMetrics::default();
            for mb in &mbs_14 {
                m_14.add_assign_micro(
                    &eng_mb14.v2_accum_seq_microbatch(mb, mode, denoms, 0.003, 1.0, 0.25),
                );
            }

            eng_dp0.v2_zero_grad();
            eng_dp1.v2_sync_weights_from(&eng_dp0);
            eng_dp1.v2_zero_grad();
            let mut m_dp = eng_dp0
                .v2_accum_seq_microbatch(&mbs_8[0], mode, denoms, 0.003, 1.0, 0.25);
            m_dp.add_assign_micro(
                &eng_dp1.v2_accum_seq_microbatch(&mbs_8[1], mode, denoms, 0.003, 1.0, 0.25),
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
                    if mode == V2TrainMode::CriticOnlyNoAux
                        && JanriWeights::is_v2_actor_param(&tr.name)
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
                        "Gate 4 {mode:?} {lbl} gradient mismatch on {}: {err}",
                        tr.name
                    );
                }
            }
        }

        // Part B2: `JointSl` `100x` Critic Loss Scaling Decoupling Proof (`q_loss_coef = 100.0` vs `1.0`)!
        // Because `Q_oracle` is independent and `step_v2_muon_adamw` ALWAYS clips `is_actor == true` and
        // `is_actor == false` independently (`max_grad_norm = 1.0`), amplifying Critic loss `100x` MUST NOT
        // change any Actor weight update by even 1 ULP!
        {
            let opt_dec = V2MuonAdamwConfig {
                max_grad_norm: 0.05, // force active gradient clipping on both groups!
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
                0.003,
                1.0,
                0.25,
            );
            let s_q1 = e_q1.v2_step_muon_adamw(&opt_dec);

            e_q100.v2_zero_grad();
            let _ = e_q100.v2_accum_seq_microbatch(
                &mbs_8[0],
                V2TrainMode::JointSl,
                V2GlobalDenoms::from_single_microbatch(&mbs_8[0]),
                0.003,
                100.0, // 100x Critic loss!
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
                        "Gate 4 failed: 100x Critic loss altered Actor parameter {}!",
                        t1.name
                    );
                }
            }
        }

        // Part C: Disk `save_step_checkpoint -> try_load_step_checkpoint -> step` &
        //         `save_rl_checkpoint -> try_load_rl_checkpoint -> step` bit-exact resume on CUDA!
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
                0.003,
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
                janri_nn::InferenceEngine::from_weights(
                    init_w.strip_oracle_critic(),
                    use_cuda,
                    true,
                )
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
                    0.003,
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

        // Part D: Outer `run_v2_vrpo` (`macro_steps = 16`) State-Lock Assertions!
        //   1) Stage B (`warmup_critic_epochs = 1, epochs = 1`): `new_ema_actor == old_ema_actor` (bit-identical);
        //   2) Stage C (`warmup_critic_epochs = 0, epochs = 1, macro_steps = 16`):
        //      - `last_pre_step1_q_oracle_hash == last_post_step1_q_oracle_hash` (100% bit-identical across 16 Actor macro-steps!);
        //      - `last_macro_step1_clip_frac == 0.0` (exact zero-lag on-policy `\rho_t \equiv 1` on Macro-Step 1!);
        //      - `(last_adv_std_norm - 1.0).abs() < 1e-5`;
        //      - `new_ema_actor == 0.990 * old_ema_actor + 0.010 * new_master_actor` (`< 1e-6`, proving single per-epoch EMA!).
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
                distill_epochs: 0,
                warmup_critic_epochs: 1,
                epochs: 1,
                games_per_epoch: 2,
                macro_steps: 16,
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
                        "Gate 4 Stage B warmup mutated Actor EMA parameter {}!",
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
                distill_epochs: 0,
                warmup_critic_epochs: 0,
                epochs: 1,
                games_per_epoch: 2,
                macro_steps: 16,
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
                "Gate 4 state lock failed: Q_oracle mutated during Step 1 Actor update!"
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
                            "Gate 4 per-epoch EMA lock violated on {} (step-compounded EMA?): got {v_ema} vs expected {expected_ema}",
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

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_gate5_tenhou_pt7d_physical_units_and_probabilistic_baiman_dealin_qre_fixed_point() {
        use janri_core::{V2Action, V2LegalMask};
        use janri_nn::{
            OptimGroupConfig, TorchEngine, TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2GlobalDenoms,
            V2MuonAdamwConfig, V2SeqTrainMicroBatch, V2TrainMode,
        };
        use janri_obs::{V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES};

        let use_cuda = TorchEngine::cuda_is_available();

        // Exact Section 5 Gate 5 physical specification:
        // - `N_epoch = 65,536` active frames per step:
        //   - `7/8` (`57,344` frames): regular background state (zero-mean, `\sigma_{bg} = 4.0 pt_7d`) on `{action 10, action 11}`;
        //   - `1/8` (`8,192` frames): South-4 life-or-death defense state on 3 legal actions `{0 (A), 1 (B), 2 (C)}` at
        //     `alpha = 0.003` (`0.120 pt_7d / nat`):
        //     * Action A (Genbutsu fold): deterministic `0.0 pt_7d`;
        //     * Action B (Mawashi): deterministic `-0.24 pt_7d`;
        //     * Action C (Raw push, `10%` Baiman deal-in): `90%` `+6.30 pt_7d`, `10%` `-60.0 pt_7d` (true EV `-0.33 pt_7d`, `-15\sigma` heavy tail!);
        // - Every reward is mapped from `pt_7d` into a zero-sum 4-rank offset `adv4 = [pt/225, 0, 0, -pt/225]`,
        //   projected through `project_mikiri_scalar_advantage(RankWeights::TENHOU, 4, &adv4)`, standardized by
        //   whole-epoch `N - 1` `compute_unbiased_epoch_mean_std` across all `65,536` active frames, and optimized
        //   for `300` closed-loop on-policy steps via real C++ `TrainEngine` `V2TrainMode::ActorOnly`!
        const N_EPOCH: usize = 65_536;
        const N_DEFENSE: usize = N_EPOCH / 8; // 8,192
        const N_BG: usize = N_EPOCH - N_DEFENSE; // 57,344
        const FRAMES_UNROLLED: usize = 9_216; // `8,192` defense + `1,024` background (`576 * 16`)
        let (b_mb, t_mb) = if use_cuda {
            (576usize, 16usize)
        } else {
            (8usize, 1usize)
        };
        let frames_mb = b_mb * t_mb;

        let alpha = V2_DEFAULT_EVAL_ALPHA; // 0.003
        assert!((alpha - 0.003).abs() < 1e-8);

        let pt7d_to_mikiri = |pt_7d: f32| -> f32 {
            // `90 * p - 135 * (-p) = 225 * p == pt_7d`
            let p = pt_7d / 225.0;
            let adv5 = [p, 0.0, 0.0, -p, 0.0];
            project_mikiri_scalar_advantage(V2RewardCond::TENHOU_ORIGIN, 4, &adv5)
        };
        // Sanity check physical scale (`1.0 mikiri unit == 40.0 pt_7d`, so `40.0 pt_7d -> 1.0`)
        assert!((pt7d_to_mikiri(40.0) - 1.0).abs() < 1e-6);

        let mut fast_v2_cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        fast_v2_cfg.d_model = 32;
        fast_v2_cfg.num_layers = 1;
        fast_v2_cfg.num_heads = 2;
        fast_v2_cfg.ftt_temporal_heads = 2;
        fast_v2_cfg.ftt_temporal_kv_heads = 1;
        fast_v2_cfg.ffn_dim = 64;
        fast_v2_cfg.cond_dim = 16;
        fast_v2_cfg.oracle_layers = 1;
        fast_v2_cfg.oracle_dim = 32;
        fast_v2_cfg.oracle_heads = 2;
        fast_v2_cfg.oracle_temporal_heads = 2;
        fast_v2_cfg.oracle_temporal_kv_heads = 1;
        fast_v2_cfg.oracle_ffn_dim = 64;

        let mut w = JanriWeights::init(fast_v2_cfg, 202605);
        // Zero `output_norm.weight` and readout weights/biases so `ftt.readout.tile.bias[0..3]` directly
        // parameterize the South-4 action logits `[z_A, z_B, z_C]` inside the real C++ `TrainEngine`!
        w.get_mut("ftt.output_norm.weight").unwrap().data.fill(0.0);
        w.get_mut("ftt.readout.tile.weight").unwrap().data.fill(0.0);
        w.get_mut("ftt.readout.tile.bias").unwrap().data.fill(0.0);
        w.get_mut("ftt.readout.global.weight")
            .unwrap()
            .data
            .fill(0.0);
        w.get_mut("ftt.readout.global.bias").unwrap().data.fill(0.0);

        let eng =
            TrainEngine::new(&w, OptimGroupConfig::online_rl(), use_cuda, use_cuda, false).unwrap();

        let mut mask_def = V2LegalMask::EMPTY;
        mask_def.set(V2Action(0)); // A (Genbutsu fold: deterministic 0.0 pt_7d)
        mask_def.set(V2Action(1)); // B (Mawashi: deterministic -0.24 pt_7d)
        mask_def.set(V2Action(2)); // C (Raw push: 90% +6.30 pt_7d, 10% -60.0 pt_7d Baiman!)

        let mut mask_bg = V2LegalMask::EMPTY;
        mask_bg.set(V2Action(10));
        mask_bg.set(V2Action(11));

        let c_stride = V2_NUM_ENTITIES * V2_MAX_SLOTS;
        let f_stride = V2_NUM_ENTITIES * V2_CONT_DIM;

        // Spread `cells_i16` evenly across `0..250` so `at::embedding_bag` backward has zero single-row atomic contention!
        let mut cells_i16 = vec![0i16; frames_mb * c_stride];
        for (i, slot) in cells_i16.iter_mut().enumerate() {
            *slot = ((i * 7 + 3) % 250) as i16;
        }
        let n_def_mb = if use_cuda { N_DEFENSE } else { 4 };
        let mut legal_masks_u64 = vec![0u64; frames_mb * 11];
        for fi in 0..frames_mb {
            let m = if fi < n_def_mb { &mask_def } else { &mask_bg };
            legal_masks_u64[fi * 11..(fi + 1) * 11].copy_from_slice(&m.0);
        }

        let eval_2states = janri_nn::V2SeqEvalMicroBatch {
            batch_seqs: 2,
            max_seq_len: 1,
            seq_lens: vec![1, 1],
            cells_i16: vec![0i16; 2 * c_stride],
            cont_f32: vec![0.0f32; 2 * f_stride],
            alphas_f32: vec![alpha, alpha],
            cond6_f32: vec![0.0f32; 12],
            reward_proj5_f32: Vec::new(),
            legal_masks_u64: [mask_def.0.as_slice(), mask_bg.0.as_slice()].concat(),
            executed_actions: vec![0, 10],
            ora_sp: Vec::new(),
            ora_gl: Vec::new(),
        };

        let mut mb = V2SeqTrainMicroBatch {
            batch_seqs: b_mb,
            max_seq_len: t_mb,
            seq_lens: vec![t_mb as i32; b_mb],
            cells_i16,
            cont_f32: vec![0.0f32; frames_mb * f_stride],
            alphas_f32: vec![alpha; frames_mb],
            cond6_f32: vec![0.0f32; b_mb * 6],
            table_batch_size: 0,
            table_obs_f32: Vec::new(),
            table_cond6_f32: Vec::new(),
            terminal_v5: Vec::new(),
            legal_masks_u64,
            executed_actions: vec![0i64; frames_mb],
            valid_frame_mask: vec![1.0f32; frames_mb],
            actor_active_mask: vec![1.0f32; frames_mb],
            target_g20: Vec::new(),
            ora_sp: Vec::new(),
            ora_gl: Vec::new(),
            aux_wait_targets: Vec::new(),
            aux_own_targets: Vec::new(),
            aux_danger_targets: Vec::new(),
            ending_targets: Vec::new(),
            target_policy_probs: None,
            old_probs: vec![0.0f32; frames_mb * janri_core::NUM_V2_ACTIONS],
            old_log_probs: vec![0.0f32; frames_mb],
            tilde_q_adv684: vec![0.0f32; frames_mb * janri_core::NUM_V2_ACTIONS],
            tilde_residuals: vec![0.0f32; frames_mb],
            beh_corrs: vec![1.0f32; frames_mb],
        };

        let denoms = V2GlobalDenoms {
            w_active: N_EPOCH as f32,
            n_valid_critic: N_EPOCH as f32,
            n_valid_pub_aux: N_EPOCH as f32,
            b_table_samples: 1.0,
        };

        let mut rng = ChaCha8Rng::seed_from_u64(20261223);
        let mut raw_advs = vec![0.0f32; N_EPOCH];
        let mut unrolled_acts = vec![0i64; FRAMES_UNROLLED];
        let mut unrolled_lps = vec![0.0f32; FRAMES_UNROLLED];
        let mut perm_def: Vec<usize> = (0..N_DEFENSE).collect();
        let mut c_indices: Vec<usize> = Vec::with_capacity(N_DEFENSE);
        let bg_plus = pt7d_to_mikiri(4.0);
        let bg_minus = pt7d_to_mikiri(-4.0);
        assert_eq!(N_BG, 57_344);

        let u_a = pt7d_to_mikiri(0.0);
        let u_b = pt7d_to_mikiri(-0.24);
        let u_c_win = pt7d_to_mikiri(6.30);
        let u_c_baiman_dealin = pt7d_to_mikiri(-60.0);
        let q_ev_a = u_a;
        let q_ev_b = u_b;
        let q_ev_c = 0.90 * u_c_win + 0.10 * u_c_baiman_dealin;

        for step in 0..300usize {
            let ev = eng.v2_eval_sequences_no_grad(&eval_2states);
            let p_def_row = &ev.old_probs[0..janri_core::NUM_V2_ACTIONS];
            let p_bg_row =
                &ev.old_probs[janri_core::NUM_V2_ACTIONS..2 * janri_core::NUM_V2_ACTIONS];

            let pi_d = [p_def_row[0], p_def_row[1], p_def_row[2]];
            let lp_d = [
                pi_d[0].max(1e-30).ln(),
                pi_d[1].max(1e-30).ln(),
                pi_d[2].max(1e-30).ln(),
            ];
            let v_def_pi = pi_d[0] * q_ev_a + pi_d[1] * q_ev_b + pi_d[2] * q_ev_c;

            let pi_b = [p_bg_row[10], p_bg_row[11]];
            let lp_b = [pi_b[0].max(1e-30).ln(), pi_b[1].max(1e-30).ln()];

            // 1) Closed-loop unbiased Cranley-Patterson shifted-QMC on-policy sampling across all `8,192`
            //    South-4 defense frames (every chosen Action C frame realizes individual `+6.30` or `-60.0 pt_7d` Baiman!):
            perm_def.shuffle(&mut rng);
            let shift_act: f32 = rng.random();
            c_indices.clear();
            let mut cnt_a = 0usize;
            let mut cnt_b = 0usize;
            for (rank, &fi) in perm_def.iter().enumerate() {
                let u = ((rank as f32) + shift_act) / (N_DEFENSE as f32);
                let chosen = if u < pi_d[0] {
                    0usize
                } else if u < pi_d[0] + pi_d[1] {
                    1usize
                } else {
                    2usize
                };
                unrolled_acts[fi] = chosen as i64;
                unrolled_lps[fi] = lp_d[chosen];
                if chosen == 0 {
                    cnt_a += 1;
                    raw_advs[fi] = u_a - v_def_pi;
                } else if chosen == 1 {
                    cnt_b += 1;
                    raw_advs[fi] = u_b - v_def_pi;
                } else {
                    c_indices.push(fi);
                }
            }
            let mut cnt_c_win = 0usize;
            let mut cnt_c_baiman = 0usize;
            if !c_indices.is_empty() {
                c_indices.shuffle(&mut rng);
                let shift_c: f32 = rng.random();
                let n_c = c_indices.len() as f32;
                for (r_c, &fi) in c_indices.iter().enumerate() {
                    let u_c = ((r_c as f32) + shift_c) / n_c;
                    let realized_c = if u_c < 0.10 {
                        cnt_c_baiman += 1;
                        u_c_baiman_dealin
                    } else {
                        cnt_c_win += 1;
                        u_c_win
                    };
                    raw_advs[fi] = realized_c - v_def_pi;
                }
            }

            // 2) `57,344` background frames (`zero-mean`, `\sigma_{bg} = 4.0 pt_7d`)
            let mut cnt_bg = [0usize; 4]; // [act10+, act10-, act11+, act11-]
            for global_fi in N_DEFENSE..N_EPOCH {
                let is_plus = global_fi % 2 == 0;
                raw_advs[global_fi] = if is_plus { bg_plus } else { bg_minus };
                if global_fi < FRAMES_UNROLLED {
                    let is_10 = rng.random::<f32>() < pi_b[0];
                    let chosen_bg = if is_10 { 10usize } else { 11usize };
                    unrolled_acts[global_fi] = chosen_bg as i64;
                    unrolled_lps[global_fi] = lp_b[chosen_bg - 10];
                    let bi = (if is_10 { 0 } else { 2 }) + (if is_plus { 0 } else { 1 });
                    cnt_bg[bi] += 1;
                }
            }

            // 3) Whole-epoch unbiased `N - 1` advantage standardization across ALL `65,536` active frames (no `mu_ep` subtraction in v3 DR-VRPO!)
            let (_mu_ep, sigma_ep, _) = compute_unbiased_epoch_mean_std(&raw_advs);
            if use_cuda {
                mb.executed_actions.copy_from_slice(&unrolled_acts);
                mb.old_log_probs.copy_from_slice(&unrolled_lps);
                for fi in 0..FRAMES_UNROLLED {
                    let row = if fi < n_def_mb { p_def_row } else { p_bg_row };
                    mb.old_probs[fi * janri_core::NUM_V2_ACTIONS
                        ..(fi + 1) * janri_core::NUM_V2_ACTIONS]
                        .copy_from_slice(row);
                    mb.tilde_residuals[fi] = raw_advs[fi] / sigma_ep;
                }
            } else {
                // Algebraically exact sufficient-statistic microbatch (`B = 8, T = 1`) for headless CPU CI!
                mb.executed_actions
                    .copy_from_slice(&[0, 1, 2, 2, 10, 10, 11, 11]);
                mb.old_log_probs.copy_from_slice(&[
                    lp_d[0], lp_d[1], lp_d[2], lp_d[2], lp_b[0], lp_b[0], lp_b[1], lp_b[1],
                ]);
                for fi in 0..8 {
                    let row = if fi < 4 { p_def_row } else { p_bg_row };
                    mb.old_probs[fi * janri_core::NUM_V2_ACTIONS
                        ..(fi + 1) * janri_core::NUM_V2_ACTIONS]
                        .copy_from_slice(row);
                }
                mb.actor_active_mask.copy_from_slice(&[
                    cnt_a as f32,
                    cnt_b as f32,
                    cnt_c_win as f32,
                    cnt_c_baiman as f32,
                    cnt_bg[0] as f32,
                    cnt_bg[1] as f32,
                    cnt_bg[2] as f32,
                    cnt_bg[3] as f32,
                ]);
                mb.tilde_residuals.copy_from_slice(&[
                    (u_a - v_def_pi) / sigma_ep,
                    (u_b - v_def_pi) / sigma_ep,
                    (u_c_win - v_def_pi) / sigma_ep,
                    (u_c_baiman_dealin - v_def_pi) / sigma_ep,
                    bg_plus / sigma_ep,
                    bg_minus / sigma_ep,
                    bg_plus / sigma_ep,
                    bg_minus / sigma_ep,
                ]);
            }

            let peak_lr = 0.035f32;
            let min_lr = 0.002f32;
            let lr = if step < 20 {
                peak_lr * ((step + 1) as f32 / 20.0)
            } else if step < 170 {
                peak_lr
            } else {
                let prog = ((step - 170) as f32) / 130.0;
                min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * prog).cos())
            };
            let opt_cfg = V2MuonAdamwConfig::vrpo_actor_only(lr);

            eng.v2_zero_grad();
            let _ = eng.v2_accum_seq_microbatch(
                &mb,
                V2TrainMode::ActorOnly,
                denoms,
                alpha / sigma_ep,
                1.0,
                0.0,
            );
            let _ = eng.v2_step_muon_adamw(&opt_cfg);
        }

        let final_ev = eng.v2_eval_sequences_no_grad(&eval_2states);
        let pf = &final_ev.old_probs[0..janri_core::NUM_V2_ACTIONS];
        let pi_final = [pf[0], pf[1], pf[2]];
        let ln_pi_ab = (pi_final[0] / pi_final[1]).ln();
        let ln_pi_ac = (pi_final[0] / pi_final[2]).ln();

        eprintln!(
            "[Gate 5] converged QRE policy: pi = [{:.4}, {:.4}, {:.4}] | ln(pi(A)/pi(B)) = {:.4} (theory 2.0000) | ln(pi(A)/pi(C)) = {:.4} (theory 2.7500)",
            pi_final[0], pi_final[1], pi_final[2], ln_pi_ab, ln_pi_ac
        );

        assert!(
            pi_final[0] > pi_final[1] && pi_final[0] > pi_final[2],
            "Gate 5 argmax must be Action A (Genbutsu fold), got pi={pi_final:?}"
        );
        assert!(
            (1.92..=2.08).contains(&ln_pi_ab),
            "Gate 5 failed physical temperature / pt_7d scale check: ln(pi(A)/pi(B)) = {ln_pi_ab:.4} not in [1.92, 2.08] (theory 2.00)"
        );
        assert!(
            (2.60..=2.90).contains(&ln_pi_ac),
            "Gate 5 failed probabilistic -60pt Baiman heavy-tail QRE check: ln(pi(A)/pi(C)) = {ln_pi_ac:.4} not in [2.60, 2.90] (theory 2.75)"
        );
    }

    #[test]
    fn test_hotfix_p1_7_critic_replay_disk_persistence_and_pfsp_v1_rejection() {
        use janri_arena::{
            OpponentLeague, RulesetMixConfig, SeatAssignmentConfig, V2SelfPlayConfig,
            run_v2_self_play_compact_hanchans_updating_league,
        };
        use janri_nn::InferenceEngine;
        use std::collections::VecDeque;
        use std::sync::Arc;

        let tmp = std::env::temp_dir().join(format!(
            "janri_v2_critic_replay_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. Round-trip both 4-player and 3-player `V2CompactHanchanReplay` games through `critic_replay.bin`!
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

        // 2. `[P0-4]` Guard: Reject `ModelGeneration::V1` `--examiner-weights` when PFSP league is active!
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
    fn test_audit_v2_sl_ema_ramp_disjoint_elite_sampler_double_ron_bc_and_cross_dir_resume() {
        use crate::checkpoint::prune_tail_checkpoints_outside_window;
        use crate::v2_shard::{
            StreamingV2KyokuSampler, V2CompactGame, V2CompactKyoku, write_v2_shard_file,
        };
        use janri_core::V2TableStepper;
        use janri_core::{
            DecisionPhase, KyokuState, MjaiEvent, SeatGameHistory, V2DecodedAction, V2TileFamily,
            Wall,
        };

        // 1. `[HIGH-03]` SL EMA cold-start ramp formula:
        //    - `--init-weights` warm-start: NO cold-start wipeout (`step 1` keeps exact `0.9992`)!
        assert_eq!(compute_v2_sl_effective_ema_decay(0.9992, 1, true), 0.9992);
        //    - From scratch (`has_init_weights = false`): `step 1` retains `10/19 > 52%`,
        //      reaches `0.9992` before `step 1,500`, and hits full `0.9998` well before Phase 2 (`step 27,001`)!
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

        // 2. `[HIGH-04.1]` Frame-budget micro-batch chunking bounds ultra-long 144-frame multi-claim kyoku VRAM spikes:
        let long_lens = [144usize; 16]; // 16 * 144 = 2,304 frames > 16 * 96 = 1,536 budget
        let ranges = v2_vrpo::bounded_seq_microbatch_ranges(long_lens.len(), |i| long_lens[i], 16);
        assert_eq!(ranges, vec![(0, 10), (10, 16)]);
        for &(s, e) in &ranges {
            let max_t = long_lens[s..e].iter().copied().max().unwrap();
            assert!((e - s) * max_t <= 16 * 96);
        }

        // 3. `[MED-04]` Disjoint `elite_pool` vs `broad_pool` in `StreamingV2KyokuSampler`:
        //    Build a 50% elite (`year=2024, eb_pt=+2.50, w_sl=2.0`) / 50% non-elite (`year=2015, eb_pt=-1.00, w_sl=0.5`)
        //    `.jv2shard`. Under old duplicate-insertion code, `elite_mix = 0.70` drew `0.70 + 0.30*0.50 = 85%` elite!
        //    With disjoint pools, every 20-kyoku macro-batch draws exact `round(20 * 0.70) == 14` elite + `6` non-elite!
        let tmp = std::env::temp_dir().join(format!(
            "janri_audit_train_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        let rules = RulesetConfig::tenhou_hanchan();
        let make_compact_kyoku = |seed: u64| -> V2CompactKyoku {
            let wall = Wall::from_seed_for_players(seed, 0, 4);
            let wall_tiles = wall.raw_tiles().map(|t| t.0);
            let mut ks = KyokuState::new_with_wall(rules, 0, 0, 0, 0, [25_000; 4], wall);
            let mut stepper = V2TableStepper::new(&ks, [true; 4]);
            let mut active_actions = Vec::new();
            while ks.phase != DecisionPhase::Finished {
                let pm = stepper.pending_v2_frames_mask();
                let mut tick_acts: [Option<(janri_core::V2Action, bool)>; 4] = [None; 4];
                for s in 0..4u8 {
                    if (pm & (1u8 << s)) != 0 {
                        let m = stepper.pending_v2_legal_mask(&ks, s);
                        // Pick `PASS` in claim windows (last action) or first discard so all ticks stay simple & fast
                        let act = if m.contains(janri_core::V2Action::PASS) {
                            janri_core::V2Action::PASS
                        } else {
                            m.first_action().unwrap()
                        };
                        let forced = m.is_forced();
                        if !forced {
                            active_actions.push(act.0);
                        }
                        tick_acts[s as usize] = Some((act, forced));
                    }
                }
                for (s, entry) in tick_acts.iter().enumerate() {
                    if let Some((act, true)) = *entry {
                        assert!(stepper.submit_v2_action(&mut ks, s as u8, act));
                    }
                }
                for (s, entry) in tick_acts.iter().enumerate() {
                    if let Some((act, false)) = *entry {
                        assert!(stepper.submit_v2_action(&mut ks, s as u8, act));
                    }
                }
            }
            V2CompactKyoku {
                round_wind: 0,
                kyoku_idx: 0,
                honba: 0,
                kyotaku: 0,
                start_scores: [25_000; 4],
                post_scores: ks.scores,
                post_kyotaku: ks.kyotaku,
                pre_table_history: [SeatGameHistory::default(); 4],
                wall_tiles,
                active_actions,
            }
        };
        let ck_a = make_compact_kyoku(10_001);
        let ck_b = make_compact_kyoku(10_002);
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
                seat_w_sl_milli: [500; 4], // marker w_sl = 0.5 for non-elite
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

        // 4. `[HIGH-06]` `--mjson-bc` replay extractor handles Double-Ron (both winners labeled `Ron`,
        //    NOT `PASS`!) AND `Hora { pai: None }` Tsumo (`last_drawn` fallback):
        let double_ron_lines = [
            r#"{"type":"start_game","id":0,"names":["A","B","C","D"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1p","9m","9m","9p","9p","1s","1s","9s","9s","2z","5z","6z","7z"],["2p","3p","2m","3m","4m","5m","6m","7m","2s","3s","4s","3z","3z"],["2p","3p","4p","5p","6p","2s","3s","4s","6s","7s","8s","4z","4z"],["1m","1m","8m","8m","1p","1p","8p","8p","1s","9s","2z","5z","6z"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"7z"}"#,
            r#"{"type":"dahai","actor":0,"pai":"1p","tsumogiri":false}"#,
            r#"{"type":"hora","actor":1,"target":0,"pai":"1p","hora_points":1000,"scores":[23000,26000,26000,25000]}"#,
            r#"{"type":"hora","actor":2,"target":0,"pai":"1p","hora_points":1000,"scores":[23000,26000,26000,25000]}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":2,"honba":0,"kyotaku":0,"oya":1,"dora_marker":"1z","scores":[23000,26000,26000,25000],"tehais":[["1m","1m","8m","8m","1p","1p","8p","8p","1s","9s","2z","5z","6z"],["2p","3p","2m","3m","4m","5m","6m","7m","2s","3s","4s","3z","3z"],["1p","9m","9m","9p","9p","1s","1s","9s","9s","2z","5z","6z","7z"],["2p","3p","4p","5p","6p","2s","3s","4s","6s","7s","8s","4z","4z"]]}"#,
            r#"{"type":"tsumo","actor":1,"pai":"1p"}"#,
            r#"{"type":"hora","actor":1,"target":1,"hora_points":1500,"scores":[22500,27500,25500,24500]}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"end_game"}"#,
        ];
        let mjai_evs: Vec<MjaiEvent> = double_ron_lines
            .iter()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        let bc_kyokus =
            v2_vrpo::replay_mjai_events_into_v2_kyokus(&mjai_evs, rules, 1).expect("parse BC log");
        let ron_seat1 = bc_kyokus
            .iter()
            .find(|k| k.kyoku_seq == 0 && k.seat == 1)
            .unwrap();
        let ron_seat2 = bc_kyokus
            .iter()
            .find(|k| k.kyoku_seq == 0 && k.seat == 2)
            .unwrap();
        assert!(matches!(
            ron_seat1.frames.last().unwrap().executed_action.decode(),
            Some(V2DecodedAction::Tile {
                family: V2TileFamily::Ron,
                ..
            })
        ));
        assert!(
            matches!(
                ron_seat2.frames.last().unwrap().executed_action.decode(),
                Some(V2DecodedAction::Tile {
                    family: V2TileFamily::Ron,
                    ..
                })
            ),
            "Second winner in Double-Ron MUST be labeled V2TileFamily::Ron, NOT PASS!"
        );
        let tsumo_seat1 = bc_kyokus
            .iter()
            .find(|k| k.kyoku_seq == 1 && k.seat == 1)
            .unwrap();
        assert!(
            matches!(
                tsumo_seat1.frames.last().unwrap().executed_action.decode(),
                Some(V2DecodedAction::Tile {
                    family: V2TileFamily::Tsumo,
                    ..
                })
            ),
            "Hora with omitted pai=None MUST fall back to last_drawn and label V2TileFamily::Tsumo!"
        );

        // 5. `[MED-02]` Premature `tail_epoch_*.safetensors` pruning & `[MED-07.2]` 3P `--eval-anchor` rejection in 4P:
        let tail_dir = tmp.join("tail_prune");
        std::fs::create_dir_all(&tail_dir).unwrap();
        let p40 = tail_dir.join("tail_epoch_0040.safetensors");
        let p60 = tail_dir.join("tail_epoch_0060.safetensors");
        std::fs::write(&p40, b"old").unwrap();
        std::fs::write(&p60, b"keep").unwrap();
        let mut tracked = vec![p40.clone(), p60.clone()];
        let pruned =
            prune_tail_checkpoints_outside_window(Some(&tail_dir), 51, 1_000, &mut tracked);
        assert_eq!(pruned, 1);
        assert_eq!(tracked, vec![p60.clone()]);
        assert!(!p40.exists());
        assert!(p60.exists());

        // 5b. `[NEW-MED-02]` Forked cross-directory resume (`--resume-dir A --save-dir B`) MUST NEVER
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
        let _ =
            prune_tail_checkpoints_outside_window(Some(&dst_dir_b), 51, 1_000, &mut forked_tracked);
        assert!(
            src_p40.is_file(),
            "Cross-directory prune MUST NOT delete source directory A's tail_epoch_0040.safetensors!"
        );
        assert!(!dst_p45.exists());
        assert!(forked_tracked.is_empty());

        // 5c. `[NEW-MED-01]` Zero-elite corpus in Phase 2 (`elite_mix = 0.70`) MUST NOT rescan all shards every step!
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
        let reads_before =
            crate::v2_shard::TEST_V2_SHARD_READS.load(std::sync::atomic::Ordering::Relaxed);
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
        for _ in 0..10 {
            let b = no_el_sampler.next_macro_batch().unwrap();
            assert_eq!(b.len(), 8);
        }
        drop(no_el_sampler);
        let reads_delta = crate::v2_shard::TEST_V2_SHARD_READS
            .load(std::sync::atomic::Ordering::Relaxed)
            .saturating_sub(reads_before);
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

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_v2_claim_override_vrpo_unbiasedness_and_right_censored_sl_guard() {
        use crate::v2_vrpo::{
            V2SeatKyokuEval, V2TableKyokuEval, compute_whole_table_vrpo_hanchan_targets,
            project_mikiri_scalar_advantage,
        };
        use janri_arena::{V2TableTickRecord, V2TickSeatFrameRef, rotate_abs_g20_to_rel};
        use janri_core::{
            KyokuState, MultiRonPolicy, PlayerState, RankWeights, RulesetConfig, V2Action,
            V2LegalMask, V2TileFamily, compute_v2_claim_overridden_seats, v2_action_claim_priority,
        };
        use janri_nn::keep_tensor_fp32_in_bf16_safetensors;
        use janri_shanten::{HandCounts, Tile34};

        // 1. Real `KyokuState` priority & `Atamahane` causal-override / right-censoring verification:
        //    Seat 0 discards `3m` (`Tile34(2)`):
        //    - Seat 1 (shimocha): `45m 123p 456s 11122z` -> can `ChiLow 3m` (prio 1)
        //    - Seat 2 (toimen):   `33m 234p 567s 33344z` -> can `Pon 3m` (prio 2)
        //    - Seat 3 (kamicha):  `12m 789p 789s 55566z` -> Haku (`5z`) yaku tenpai on `3m` -> can `Ron 3m` (prio 3)
        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("39m19p19s12345677z").unwrap();
        p0.last_drawn = Some((Tile34(2), false));
        let mut p1 = PlayerState::default();
        p1.hand = HandCounts::from_tenhou_str("45m124p458s22346z").unwrap();
        let mut p2 = PlayerState::default();
        p2.hand = HandCounts::from_tenhou_str("33m235p568s33467z").unwrap();
        let mut p3 = PlayerState::default();
        p3.hand = HandCounts::from_tenhou_str("12m789p789s55566z").unwrap();

        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 50;
        ks.execute_discard_without_auto_resolve(0, Tile34(2), false, false, Some(true));

        let m1 = ks.legal_v2_actions(1);
        let m2 = ks.legal_v2_actions(2);
        let m3 = ks.legal_v2_actions(3);
        let chi_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::ChiLow);
        let pon_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::Pon);
        let ron_3m = V2Action::from_tile_family(Tile34(2), V2TileFamily::Ron);
        assert!(m1.contains(chi_3m) && !m1.is_forced());
        assert!(m2.contains(pon_3m) && !m2.is_forced());
        assert!(m3.contains(ron_3m) && !m3.is_forced());

        let masks: [Option<V2LegalMask>; 4] = [None, Some(m1), Some(m2), Some(m3)];

        // 1a. Seat 2 calls `Pon`, Seat 3 passes `Ron`: Seat 1 (`Chi`-only) MUST be overridden (`true`),
        //     while Seat 2 (`Pon` winner) and Seat 3 (`Ron` passer) MUST remain active (`false`)!
        let ov_pon = compute_v2_claim_overridden_seats(
            &ks,
            &masks,
            &[0, 0, v2_action_claim_priority(pon_3m), 0],
            false,
        );
        assert_eq!(ov_pon, [false, true, false, false]);

        // 1b. Seat 1 calls `Chi`, Seats 2 & 3 pass: NO seat is overridden!
        let ov_chi = compute_v2_claim_overridden_seats(
            &ks,
            &masks,
            &[0, v2_action_claim_priority(chi_3m), 0, 0],
            false,
        );
        assert_eq!(ov_chi, [false, false, false, false]);

        // 1c. `Atamahane` upstream vs downstream `Ron`: give Seat 1 `Ron 3m` capability too (`555z`).
        let mut ks_ata = ks.clone();
        ks_ata.rules.multi_ron = MultiRonPolicy::Atamahane;
        ks_ata.players[1].hand = HandCounts::from_tenhou_str("12m123p456s55522z").unwrap();
        let m1_ron = ks_ata.legal_v2_actions(1);
        assert!(m1_ron.contains(ron_3m));
        let masks_ata = [None, Some(m1_ron), Some(m2), Some(m3)];
        // Upstream Seat 1 calls `Ron`: BOTH Seat 2 (`Pon`) and downstream Seat 3 (`Ron`) are overridden!
        let ov_ata_s1 =
            compute_v2_claim_overridden_seats(&ks_ata, &masks_ata, &[0, 3, 0, 3], false);
        assert_eq!(ov_ata_s1, [false, false, true, true]);
        // Upstream Seat 1 passes `Ron` and downstream Seat 3 calls `Ron`: Seat 1's pass WAS causal (`false`), Seat 2 (`Pon`) is overridden (`true`)!
        let ov_ata_s3 =
            compute_v2_claim_overridden_seats(&ks_ata, &masks_ata, &[0, 0, 0, 3], false);
        assert_eq!(ov_ata_s3, [false, false, true, false]);

        // 2. Algebraic QRE Fixed-Point & Off-Policy `\tilde{\rho}` Isolation on `compute_whole_table_vrpo_hanchan_targets`:
        //    Seat 2 (`Pon` w.p. 0.70, `Pass` w.p. 0.30) vs Seat 1 (`Chi` w.p. 0.60, `Pass` w.p. 0.40).
        let p2 = [0.70f32, 0.30]; // 0 = Pon, 1 = Pass
        let p1 = [0.60f32, 0.40]; // 0 = Chi, 1 = Pass
        let u_pon: [[f32; 4]; 4] = [
            [-0.10, -0.10, 0.10, 0.10],
            [-0.30, 0.00, 0.10, 0.20],
            [0.50, 0.10, -0.30, -0.30],
            [-0.10, 0.00, 0.10, 0.00],
        ];
        let u_chi: [[f32; 4]; 4] = [
            [-0.20, 0.00, 0.10, 0.10],
            [0.45, 0.15, -0.30, -0.30],
            [-0.15, -0.15, 0.10, 0.20],
            [-0.10, 0.00, 0.10, 0.00],
        ];
        let u_pass: [[f32; 4]; 4] = [
            [0.10, 0.00, -0.05, -0.05],
            [-0.05, 0.05, 0.00, 0.00],
            [-0.05, -0.05, 0.05, 0.05],
            [0.00, 0.00, 0.00, 0.00],
        ];
        let mut u_bar_pass = [[0.0f32; 4]; 4];
        let mut u_bar = [[0.0f32; 4]; 4];
        for s in 0..4 {
            for r in 0..4 {
                u_bar_pass[s][r] = p1[0] * u_chi[s][r] + p1[1] * u_pass[s][r];
                u_bar[s][r] = p2[0] * u_pon[s][r] + p2[1] * u_bar_pass[s][r];
            }
        }
        // Converged Dueling `Q_oracle` values under overridden-seat masking:
        // - `V_base^(2) == V_base^(1) == u_bar`
        // - `Q^(2)(Pon) = u_pon`, `Q^(2)(Pass) = u_bar_pass`
        // - `Q^(1)(a1) = u_bar + (U(Pass, a1) - u_bar_pass)` (full conditional advantage!)
        let q2_abs = [u_pon, u_bar_pass];
        let mut q1_abs = [[[0.0f32; 4]; 4]; 2];
        for (a1, u_a1) in [u_chi, u_pass].iter().enumerate() {
            for s in 0..4 {
                for r in 0..4 {
                    q1_abs[a1][s][r] = u_bar[s][r] + (u_a1[s][r] - u_bar_pass[s][r]);
                }
            }
        }

        let pad5_g = |g4: [[f32; 4]; 4]| -> [[f32; 5]; 4] {
            std::array::from_fn(|s| [g4[s][0], g4[s][1], g4[s][2], g4[s][3], 0.0])
        };
        let _rw = RankWeights::TENHOU;
        let cond = V2RewardCond::TENHOU_ORIGIN;
        let empty_eval = V2SeatKyokuEval {
            v_base_rel: &[],
            q_exec_rel: &[],
            eval_log_probs: &[],
            beh_log_probs: &[],
        };

        // 2a. When Seat 2 chooses `Pon` (`a2 = 0`), Seat 1 has `actor_overridden = true`:
        //     Verify off-policy `delta_ll[Seat 1] = -10.0` & wild `q_exec[Seat 1]` have ZERO effect on `Y_{k,2}` or `G_before`!
        let tick_pon = [V2TableTickRecord {
            seat_frames: [
                None,
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: true,
                }),
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
            ],
        }];
        let vb1_r = [rotate_abs_g20_to_rel(&pad5_g(u_bar), 1, 4)];
        let vb2_r = [rotate_abs_g20_to_rel(&pad5_g(u_bar), 2, 4)];
        let q2_pon_r = [rotate_abs_g20_to_rel(&pad5_g(q2_abs[0]), 2, 4)];
        let q1_chi_r = [rotate_abs_g20_to_rel(&pad5_g(q1_abs[0]), 1, 4)];
        let wild_q1_r = [[[0.75, -0.25, -0.25, -0.25, 0.0]; 4]];
        let lp2 = [p2[0].ln()];
        let ke_clean = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &tick_pon,
            seat_evals: [
                empty_eval,
                V2SeatKyokuEval {
                    v_base_rel: &vb1_r,
                    q_exec_rel: &q1_chi_r,
                    eval_log_probs: &[-0.5],
                    beh_log_probs: &[-0.5],
                },
                V2SeatKyokuEval {
                    v_base_rel: &vb2_r,
                    q_exec_rel: &q2_pon_r,
                    eval_log_probs: &lp2,
                    beh_log_probs: &lp2,
                },
                empty_eval,
            ],
        }];
        let ke_drifted = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &tick_pon,
            seat_evals: [
                empty_eval,
                V2SeatKyokuEval {
                    v_base_rel: &vb1_r,
                    q_exec_rel: &wild_q1_r,
                    eval_log_probs: &[-12.0],
                    beh_log_probs: &[-0.1],
                },
                V2SeatKyokuEval {
                    v_base_rel: &vb2_r,
                    q_exec_rel: &q2_pon_r,
                    eval_log_probs: &lp2,
                    beh_log_probs: &lp2,
                },
                empty_eval,
            ],
        }];
        let out_c = compute_whole_table_vrpo_hanchan_targets(
            4, cond, pad5_g(u_pon), [true; 4], &ke_clean, 0.25, 1.0, 0.95, 4.0, true,
        );
        let out_d = compute_whole_table_vrpo_hanchan_targets(
            4,
            cond,
            pad5_g(u_pon),
            [true; 4],
            &ke_drifted,
            0.25,
            1.0,
            0.95,
            4.0,
            true,
        );
        assert_eq!(out_c[0].seat_raw_advantages[1][0], 0.0);
        assert_eq!(out_d[0].seat_raw_advantages[1][0], 0.0);
        assert_eq!(
            out_c[0].seat_target_g20[2][0],
            out_d[0].seat_target_g20[2][0]
        );
        assert_eq!(out_c[0].g_before_tick0_abs, out_d[0].g_before_tick0_abs);

        // 2b. When Seat 2 chooses `Pass` (`a2 = 1`), Seat 1 is NOT overridden:
        //     Verify Seat 1 receives the FULL un-shrunk conditional advantage `U(Pass, Chi) - u_bar_pass`
        //     (NOT `0.30 * (U(Pass, Chi) - u_bar_pass)`!), and `g_before == u_bar`!
        let tick_pass = [V2TableTickRecord {
            seat_frames: [
                None,
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                Some(V2TickSeatFrameRef {
                    frame_idx: 0,
                    is_forced: false,
                    actor_overridden: false,
                }),
                None,
            ],
        }];
        let q2_pass_r = [rotate_abs_g20_to_rel(&pad5_g(q2_abs[1]), 2, 4)];
        let lp1_chi = [p1[0].ln()];
        let lp2_pass = [p2[1].ln()];
        let ke_pass_chi = [V2TableKyokuEval {
            next_kyoku_table_v_all: None,
            ticks: &tick_pass,
            seat_evals: [
                empty_eval,
                V2SeatKyokuEval {
                    v_base_rel: &vb1_r,
                    q_exec_rel: &q1_chi_r,
                    eval_log_probs: &lp1_chi,
                    beh_log_probs: &lp1_chi,
                },
                V2SeatKyokuEval {
                    v_base_rel: &vb2_r,
                    q_exec_rel: &q2_pass_r,
                    eval_log_probs: &lp2_pass,
                    beh_log_probs: &lp2_pass,
                },
                empty_eval,
            ],
        }];
        let out_pc = compute_whole_table_vrpo_hanchan_targets(
            4,
            cond,
            pad5_g(u_chi),
            [true; 4],
            &ke_pass_chi,
            0.25,
            1.0,
            0.95,
            4.0,
            false,
        );
        let cond_adv5: [f32; 5] = [
            u_chi[1][0] - u_bar_pass[1][0],
            u_chi[1][1] - u_bar_pass[1][1],
            u_chi[1][2] - u_bar_pass[1][2],
            u_chi[1][3] - u_bar_pass[1][3],
            0.0,
        ];
        let expected_cond_mikiri = project_mikiri_scalar_advantage(cond, 4, &cond_adv5);
        assert!(
            (out_pc[0].seat_raw_advantages[1][0] - expected_cond_mikiri).abs() < 1e-6,
            "Overridden-seat exclusion must preserve full conditional QRE advantage: got {} vs expected {}",
            out_pc[0].seat_raw_advantages[1][0],
            expected_cond_mikiri
        );
        for s in 0..4 {
            for r in 0..4 {
                assert!(
                    (out_pc[0].g_before_tick0_abs[s][r] - u_bar[s][r]).abs() < 1e-6,
                    "G_before mismatch at ({s},{r}): got {} vs {}",
                    out_pc[0].g_before_tick0_abs[s][r],
                    u_bar[s][r]
                );
            }
        }

        // 3. Verify `keep_tensor_fp32_in_bf16_safetensors` contract:
        assert!(keep_tensor_fp32_in_bf16_safetensors(
            "ftt.readout.tile.weight",
            &[512, 20]
        ));
        assert!(!keep_tensor_fp32_in_bf16_safetensors(
            "ftt.q_oracle.blocks.0.spatial.qkv.weight",
            &[1536, 512]
        ));
    }
}
