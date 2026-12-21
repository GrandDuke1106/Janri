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

pub use checkpoint::{
    LoadedRlCheckpoint, LoadedStepCheckpoint, RlCheckpointMeta, SavedLeagueEntryMeta,
    StepCheckpointMeta, fallback_t0_weights_from_checkpoint, prune_premature_tail_checkpoints,
    restore_league_from_checkpoint, rl_resume_meta_path, save_rl_checkpoint, save_step_checkpoint,
    try_load_rl_checkpoint, try_load_step_checkpoint,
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
pub use v2_sl::{V2SlConfig, V2SlReport, pack_v2_sparse_sl_microbatch, run_v2_sl};
pub use v2_vrpo::{
    SOFT_VRPO_MIN_LOG_PROB, V2VrpoConfig, V2VrpoReport, compute_soft_vrpo_kyoku_targets,
    compute_soft_vrpo_kyoku_targets_qboost, extract_v2_mjson_kyoku_sequences, run_v2_vrpo,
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
        LegalActionMask, MjaiEvent, NUM_ACTIONS, RankWeights, RulesetConfig, Wall,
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
    fn test_gate3_soft_vrpo_exact_gae_degeneration_passive_telescoping_and_zero_mean_control_variate()
     {
        configure_process_allocator();
        trim_process_heap();

        // 1) Exact GAE(gamma, lambda) degeneration when A_raw == 0 (Q_oracle(s, a) == V_base(s))!
        let rw = RankWeights::TENHOU;
        let w = rw.0;
        let rms_w = rw.rms();
        let gamma = 0.992f32;
        let lam = 0.93f32;
        let alpha = 0.015f32;

        let is_forced = vec![false, false, false, false];
        let v_base = vec![
            [0.12, 0.03, -0.05, -0.10],
            [0.20, -0.02, -0.06, -0.12],
            [0.05, 0.15, -0.08, -0.12],
            [-0.10, 0.25, -0.05, -0.10],
        ];
        // A_raw == 0 => q_exec == v_base
        let q_zero_adv = v_base.clone();
        let exec_lps = vec![-1.20, -0.65, -2.10, -0.40];
        let entropies = vec![1.50, 1.10, 1.85, 0.75];
        let term_v_dp = [0.75, -0.25, -0.25, -0.25];
        let post_tv_arr = [0.35, 0.05, -0.15, -0.25];
        let post_tv = Some(post_tv_arr);
        let mix = 0.70f32;

        let (g4_gae_deg, soft_adv_deg) = compute_soft_vrpo_kyoku_targets(
            rw,
            alpha,
            &is_forced,
            &v_base,
            &q_zero_adv,
            &exec_lps,
            &entropies,
            term_v_dp,
            post_tv,
            mix,
            gamma,
            lam,
        );

        // Compute textbook multi-step GAE(gamma, lambda) directly from TD residuals delta_t!
        let v_end: [f32; 4] =
            std::array::from_fn(|r| mix * post_tv_arr[r] + (1.0 - mix) * term_v_dp[r]);
        let mut gae4 = [[0.0f32; 4]; 4];
        let mut running = [0.0f32; 4];
        for t in (0..4).rev() {
            for r in 0..4 {
                let delta = if t == 3 {
                    v_end[r] - v_base[t][r]
                } else {
                    gamma * v_base[t + 1][r] - v_base[t][r]
                };
                running[r] = if t == 3 {
                    delta
                } else {
                    delta + gamma * lam * running[r]
                };
                gae4[t][r] = running[r];
            }
        }
        for t in 0..4 {
            let sum_g4: f32 = g4_gae_deg[t].iter().sum();
            assert!(
                sum_g4.abs() < 1e-6,
                "G4 target must preserve zero-sum: got {sum_g4}"
            );
            for r in 0..4 {
                let vrpo_adv_r = g4_gae_deg[t][r] - v_base[t][r];
                assert!(
                    (vrpo_adv_r - gae4[t][r]).abs() < 1e-6,
                    "Gate 3 GAE degeneration failed at t={t}, r={r}: vrpo={vrpo_adv_r} vs gae={}",
                    gae4[t][r]
                );
            }
            let expected_u =
                (w[0] * gae4[t][0] + w[1] * gae4[t][1] + w[2] * gae4[t][2] + w[3] * gae4[t][3])
                    / rms_w;
            let expected_soft = expected_u - alpha * (exec_lps[t] + entropies[t]);
            assert!(
                (soft_adv_deg[t] - expected_soft).abs() < 1e-6,
                "Soft-VRPO closed-loop alpha coupling mismatch at t={t}"
            );
        }

        // Verify SOFT_VRPO_MIN_LOG_PROB (-12.0) clamp on extreme rare actions (`ln pi = -30.0`)
        let (_, clamped_adv) = compute_soft_vrpo_kyoku_targets(
            rw,
            alpha,
            &[false],
            &[v_base[0]],
            &[v_base[0]],
            &[-30.0],
            &[1.0],
            term_v_dp,
            None,
            0.0,
            gamma,
            lam,
        );
        let (_, boundary_adv) = compute_soft_vrpo_kyoku_targets(
            rw,
            alpha,
            &[false],
            &[v_base[0]],
            &[v_base[0]],
            &[SOFT_VRPO_MIN_LOG_PROB],
            &[1.0],
            term_v_dp,
            None,
            0.0,
            gamma,
            lam,
        );
        assert!((clamped_adv[0] - boundary_adv[0]).abs() < 1e-7);

        // 2) Exact Passive-Frame Telescoping (`is_forced == true` for NOOP / forced Riichi TSUMOGIRI):
        //    Inserting arbitrary passive frames with wildly different `v_base` / `q_exec` values
        //    both mid-kyoku AND at the tail of the kyoku MUST leave all active frames' G4 and
        //    Soft-VRPO advantages identical to < 1e-6!
        let active_q = vec![
            [0.18, 0.01, -0.07, -0.12],
            [0.08, 0.06, -0.02, -0.12],
            [0.25, 0.05, -0.12, -0.18],
            [-0.22, 0.30, 0.02, -0.10],
        ];
        let (g4_compact, adv_compact) = compute_soft_vrpo_kyoku_targets(
            rw, alpha, &is_forced, &v_base, &active_q, &exec_lps, &entropies, term_v_dp, post_tv,
            mix, gamma, lam,
        );

        // Expand sequence: [Active0, ForcedA, ForcedB, Active1, Active2, ForcedC, Active3, ForcedTail]
        let exp_forced = vec![false, true, true, false, false, true, false, true];
        let exp_v_base = vec![
            v_base[0],
            [0.60, -0.10, -0.20, -0.30],
            [-0.45, 0.15, 0.10, 0.20],
            v_base[1],
            v_base[2],
            [0.33, 0.17, -0.10, -0.40],
            v_base[3],
            [-0.55, -0.05, 0.25, 0.35],
        ];
        let exp_q = vec![
            active_q[0],
            [0.70, -0.20, -0.20, -0.30],
            [-0.35, 0.05, 0.10, 0.20],
            active_q[1],
            active_q[2],
            [0.13, 0.37, -0.10, -0.40],
            active_q[3],
            [-0.15, -0.45, 0.25, 0.35],
        ];
        let exp_lps = vec![
            exec_lps[0],
            0.0,
            0.0,
            exec_lps[1],
            exec_lps[2],
            0.0,
            exec_lps[3],
            0.0,
        ];
        let exp_ents = vec![
            entropies[0],
            0.0,
            0.0,
            entropies[1],
            entropies[2],
            0.0,
            entropies[3],
            0.0,
        ];
        let (g4_exp, adv_exp) = compute_soft_vrpo_kyoku_targets(
            rw,
            alpha,
            &exp_forced,
            &exp_v_base,
            &exp_q,
            &exp_lps,
            &exp_ents,
            term_v_dp,
            post_tv,
            mix,
            gamma,
            lam,
        );
        let active_slots = [0usize, 3, 4, 6];
        for (orig_i, &exp_i) in active_slots.iter().enumerate() {
            for r in 0..4 {
                assert!(
                    (g4_compact[orig_i][r] - g4_exp[exp_i][r]).abs() < 1e-6,
                    "passive-frame telescoping violated G4 at active {orig_i} -> {exp_i}"
                );
            }
            assert!(
                (adv_compact[orig_i] - adv_exp[exp_i]).abs() < 1e-6,
                "passive-frame telescoping violated Soft-VRPO advantage at active {orig_i}"
            );
        }
        for &forced_i in &[1usize, 2, 5, 7] {
            assert_eq!(
                adv_exp[forced_i], 0.0,
                "forced frames must have 0 advantage"
            );
        }

        // 3) Policy-Weighted Zero-Mean Control-Variate & Entropy Expectation Identity!
        //    Suppose at step t=0 (3 legal actions) and step t=1 (3 legal actions), Q_oracle satisfies
        //    pi_old-weighted Dueling centering: Q(s, a) = V_base(s) + (A_raw(s, a) - sum_{a'} pi(a') A_raw(s, a')).
        //    Verify BOTH:
        //    (a) Exact multi-step control-variate unbiasedness: averaging G_{4,0}^{VRPO} over
        //        a_1 ~ pi_old(. | I_1) cancels Q_oracle(s_1, a_1) - V_base(s_1) to < 1e-6,
        //        matching the pure control-variate-free expectation!
        //    (b) Closed-loop Soft-VRPO temperature centering: averaging \tilde{A}(s_0, a_0; alpha)
        //        over a_0 ~ pi_old(. | I_0) cancels -alpha * (ln pi_old(a_0) + H_0) to < 1e-6!
        let pi0 = [0.55f32, 0.30, 0.15];
        let h0: f32 = -pi0.iter().map(|&p| p * p.ln()).sum::<f32>();
        let pi1 = [0.20f32, 0.50, 0.30];
        let h1: f32 = -pi1.iter().map(|&p| p * p.ln()).sum::<f32>();

        let vb0 = [0.10f32, 0.05, -0.05, -0.10];
        let vb1 = [0.15f32, -0.05, 0.00, -0.10];
        let a_raw1 = [
            [0.30f32, -0.10, -0.10, -0.10],
            [-0.12f32, 0.22, -0.05, -0.05],
            [-0.18f32, -0.02, 0.15, 0.05],
        ];
        let mut mean_a1 = [0.0f32; 4];
        for k in 0..3 {
            for r in 0..4 {
                mean_a1[r] += pi1[k] * a_raw1[k][r];
            }
        }
        let q1_centered: [[f32; 4]; 3] =
            std::array::from_fn(|k| std::array::from_fn(|r| vb1[r] + (a_raw1[k][r] - mean_a1[r])));
        // Branch-dependent terminal outcomes after action a_1
        let branch_ends = [
            [0.75f32, -0.25, -0.25, -0.25],
            [-0.25f32, 0.75, -0.25, -0.25],
            [-0.25f32, -0.25, 0.75, -0.25],
        ];

        let mut expected_g0_vrpo = [0.0f32; 4];
        let mut expected_g0_no_cv = [0.0f32; 4];
        let mut expected_soft_adv0 = 0.0f32;

        for &p0 in &pi0 {
            for a1 in 0..3 {
                let weight = p0 * pi1[a1];
                let (g_vrpo, s_adv_vrpo) = compute_soft_vrpo_kyoku_targets(
                    rw,
                    alpha,
                    &[false, false],
                    &[vb0, vb1],
                    &[vb0, q1_centered[a1]],
                    &[p0.ln(), pi1[a1].ln()],
                    &[h0, h1],
                    branch_ends[a1],
                    None,
                    0.0,
                    gamma,
                    lam,
                );
                let (g_nocv, _) = compute_soft_vrpo_kyoku_targets(
                    rw,
                    alpha,
                    &[false, false],
                    &[vb0, vb1],
                    &[vb0, vb1],
                    &[p0.ln(), pi1[a1].ln()],
                    &[h0, h1],
                    branch_ends[a1],
                    None,
                    0.0,
                    gamma,
                    lam,
                );
                for r in 0..4 {
                    expected_g0_vrpo[r] += weight * g_vrpo[0][r];
                    expected_g0_no_cv[r] += weight * g_nocv[0][r];
                }
                expected_soft_adv0 += weight * s_adv_vrpo[0];
            }
        }

        for r in 0..4 {
            assert!(
                (expected_g0_vrpo[r] - expected_g0_no_cv[r]).abs() < 1e-6,
                "VRPO control variate introduced bias at rank {r}: vrpo={} vs unbiased={}",
                expected_g0_vrpo[r],
                expected_g0_no_cv[r]
            );
        }
        let pure_u0 = (w[0] * (expected_g0_no_cv[0] - vb0[0])
            + w[1] * (expected_g0_no_cv[1] - vb0[1])
            + w[2] * (expected_g0_no_cv[2] - vb0[2])
            + w[3] * (expected_g0_no_cv[3] - vb0[3]))
            / rms_w;
        assert!(
            (expected_soft_adv0 - pure_u0).abs() < 1e-6,
            "pi_old-weighted Soft-VRPO entropy bonus must have zero mean: got {expected_soft_adv0} vs {pure_u0}"
        );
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
        //    - Epoch 3: Stage C 0%-Anchor `Soft-VRPO + TableValueHead + Muon/AdamW` + cross-gen `eval-duplicate`!
        let vrpo_part1 = V2VrpoConfig {
            init_weights_path: None,
            distill_teacher_path: Some(v1_ppo_path.clone()),
            distill_epochs: 1,
            warmup_critic_epochs: 1,
            epochs: 3,
            games_per_epoch: 1,
            microbatch_kyokus: 4,
            grad_accum_steps: 2,
            ppo_epochs_per_rollout: 1,
            league_snapshot_interval: 1,
            examiner_retire_epochs: Some(1),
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
            tail_fraction: 0.50,
            save_dir: Some(v2_ckpt_dir.clone()),
            output_path: v2_vrpo_path.clone(),
            ..Default::default()
        };
        let rep1 = run_v2_vrpo(&vrpo_part1).unwrap();
        assert_eq!(rep1.epochs_completed, 3);
        assert_eq!(rep1.distill_epochs_run, 1);
        assert_eq!(rep1.critic_warmup_epochs_run, 1);
        assert_eq!(rep1.vrpo_rl_epochs_run, 1);
        assert!(rep1.final_metrics.policy_loss.is_finite());
        assert!(rep1.final_metrics.q_oracle_loss.is_finite());
        assert!(rep1.final_metrics.table_value_loss.is_finite());
        assert!(rep1.final_metrics.policy_entropy > 0.0);
        assert!(rl_resume_meta_path(&v2_ckpt_dir).is_file());
        assert!(v2_ckpt_dir.join("latest_deploy_bf16.safetensors").is_file());

        // 3) Resume from `<v2_ckpt_dir>/resume` extending `epochs = 4` (adding a second tail checkpoint
        //    and triggering `examiner_retire_epochs` once >= 2 V2 snapshots exist!)
        let vrpo_part2 = V2VrpoConfig {
            epochs: 4,
            resume: true,
            ..vrpo_part1
        };
        let rep2 = run_v2_vrpo(&vrpo_part2).unwrap();
        assert_eq!(rep2.epochs_completed, 4);
        assert_eq!(rep2.vrpo_rl_epochs_run, 1);
        assert_eq!(rep2.tail_checkpoints_saved.len(), 2);

        // Verify `metrics.jsonl` preserved epochs 1..=3 and appended epoch 4 + cross-gen eval + events!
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

        // Verify `output_path` stripped `v2.oracle_critic.*` while intermediate `tail_epoch_*` kept it
        let vrpo_out_w = JanriWeights::load_safetensors(&v2_vrpo_path).unwrap();
        assert_eq!(vrpo_out_w.config.generation, ModelGeneration::V2);
        assert!(vrpo_out_w.config.is_ftt_v2);
        assert!(!vrpo_out_w.config.has_oracle_critic);
        let tail_w0 = JanriWeights::load_safetensors(&rep2.tail_checkpoints_saved[0]).unwrap();
        assert!(tail_w0.config.has_oracle_critic);

        // 4) Run `EMA(0.9999)` Greedy Model Soup across V2 FTT tail checkpoints anchored against V1 PPO!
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
        assert!(deploy_w.config.is_ftt_v2);
        assert!(!deploy_w.config.has_oracle_critic);
        assert!(deploy_w.get("v2.oracle_critic.v_fc2.weight").is_none());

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
            let sum_tv: f32 = ky.terminal_v_dp.iter().sum();
            assert!(sum_tv.abs() < 1e-6);
            for fr in &ky.frames {
                assert!(fr.legal_mask.contains(fr.executed_action));
                if !fr.is_forced {
                    let tp = fr
                        .teacher_policy_probs
                        .as_ref()
                        .expect("active BC frame has one-hot target");
                    assert!((tp[fr.executed_action.index()] - 1.0).abs() < 1e-6);
                }
            }
        }

        // Run `.mjson` BC Stage A (`distill_epochs = 1`) -> Stage C Soft-VRPO (`epochs = 2`)
        let out_path = tmp.join("v2_bc_vrpo.safetensors");
        let cfg = V2VrpoConfig {
            mjson_bc_paths: vec![mjson_path],
            distill_epochs: 1,
            warmup_critic_epochs: 0,
            epochs: 2,
            games_per_epoch: 1,
            microbatch_kyokus: 4,
            grad_accum_steps: 1,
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
            grad_accum_steps: 1,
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
                assert_eq!(item.record.terminal_v_dp[3], 0.0);
                let sum_tv: f32 = item.record.terminal_v_dp.iter().sum();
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
            epochs: 2,
            games_per_epoch: 2,
            microbatch_kyokus: 2,
            grad_accum_steps: 1,
            ppo_epochs_per_rollout: 1,
            eval_interval: 2,
            eval_wall_sets: 2, // 2 wall sets * 3 cyclic seats = 6 duplicate games
            eval_rulesets: vec![("tenhou-sanma-hanchan".to_string(), sanma_rules)],
            checkpoint_interval: 2,
            save_dir: Some(vrpo_save_dir.clone()),
            tail_fraction: 1.0,
            allow_pure_cpu_smoke: true,
            output_dtype: SafetensorsDtype::F32,
            strip_oracle_critic_on_output: true,
            output_path: vrpo_out.clone(),
            ..V2VrpoConfig::sanma_damped_default()
        })
        .unwrap();
        assert_eq!(vrpo_rep.epochs_completed, 2);
        assert_eq!(vrpo_rep.critic_warmup_epochs_run, 1);
        assert_eq!(vrpo_rep.vrpo_rl_epochs_run, 1);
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
    fn test_paper_aligned_qboost_retrace_raw_score_bonus_and_pre_temporal_resume_upgrade() {
        use janri_arena::compute_terminal_v_dp_with_score_bonus;
        use janri_core::RankWeights;

        // 1) Exact QRE Fixed-Point Invariance & Policy-Weighted Zero-Mean Expectation for `Q-boosting` (`\beta_q \in {0.0, 0.5, 1.0}`):
        //    Suppose at frame 0 there are 3 legal actions with true 4-rank Q-values `q_a[0..3]`.
        //    Under exact QRE stationary policy `\pi^*_\alpha(a) \propto \exp(<w, q_a> / (\alpha * rms(w)))`,
        //    `V_base = \sum_a \pi^*_\alpha(a) q_a`, and if `G_4 == q_a` (converged expected return),
        //    `\tilde{A}(a; \alpha)` MUST vanish identically (`< 1e-6`) for EVERY action `a` and EVERY `q_boost_mix`!
        let rw = RankWeights::TENHOU;
        let alpha = 0.25f32;
        let rms_w = rw.rms();
        let q_actions: [[f32; 4]; 3] = [
            [0.35, 0.15, -0.10, -0.40],
            [0.10, 0.20, 0.05, -0.35],
            [-0.25, -0.05, 0.10, 0.20],
        ];
        let u_actions: [f32; 3] = std::array::from_fn(|a| {
            (rw.0[0] * q_actions[a][0]
                + rw.0[1] * q_actions[a][1]
                + rw.0[2] * q_actions[a][2]
                + rw.0[3] * q_actions[a][3])
                / rms_w
        });
        let max_logit = u_actions
            .iter()
            .map(|&u| u / alpha)
            .fold(f32::NEG_INFINITY, f32::max);
        let exps: [f32; 3] = std::array::from_fn(|a| ((u_actions[a] / alpha) - max_logit).exp());
        let sum_exp: f32 = exps.iter().sum();
        let pi_star: [f32; 3] = std::array::from_fn(|a| exps[a] / sum_exp);
        let ln_pi: [f32; 3] = std::array::from_fn(|a| pi_star[a].ln());
        let entropy: f32 = -pi_star
            .iter()
            .zip(ln_pi.iter())
            .map(|(&p, &lp)| p * lp)
            .sum::<f32>();

        let mut v_base0 = [0.0f32; 4];
        for a in 0..3 {
            for r in 0..4 {
                v_base0[r] += pi_star[a] * q_actions[a][r];
            }
        }
        assert!(v_base0.iter().sum::<f32>().abs() < 1e-6);

        for &beta_q in &[0.0f32, 0.50, 1.0] {
            let mut expected_adv = 0.0f32;
            for a in 0..3 {
                // Frame 0: active (`is_forced = false`), Frame 1: passive (`is_forced = true`) -> telescopes `G_0 == G_1 == q_actions[a]`!
                let (g4, adv) = compute_soft_vrpo_kyoku_targets_qboost(
                    rw,
                    alpha,
                    &[false, true],
                    &[v_base0, [0.1, -0.2, 0.3, -0.2]],
                    &[q_actions[a], [0.0; 4]],
                    &[ln_pi[a], 0.0],
                    &[entropy, 0.0],
                    q_actions[a],
                    None,
                    0.0,
                    0.99,
                    0.95,
                    beta_q,
                    None,
                );
                for r in 0..4 {
                    assert!(
                        (g4[0][r] - q_actions[a][r]).abs() < 1e-6,
                        "passive frame telescoping failed at r={r}"
                    );
                }
                assert!(
                    adv[0].abs() < 1e-5,
                    "QRE fixed-point invariance violated for beta_q={beta_q}, action={a}: adv={}",
                    adv[0]
                );
                assert_eq!(adv[1], 0.0);

                // Also test non-converged `G_4(a) != Q_oracle(a)` (`G_4(a) = Q_oracle(a) + \Delta(a)` with
                // `\sum_a \pi^*(a) \Delta(a) = 0`, while `Q_oracle` uses arbitrary un-converged Dueling `q_unconv(a)`):
                // `\sum_a \pi^*(a) \tilde{A}(a)` MUST remain `0.0` for EVERY `beta_q`!
                let raw_pert = match a {
                    0 => [0.18f32, -0.06, -0.04, -0.08],
                    1 => [-0.12f32, 0.08, 0.02, 0.02],
                    _ => [0.05f32, -0.09, 0.06, -0.02],
                };
                let mean_pert: [f32; 4] = std::array::from_fn(|r| {
                    pi_star[0] * [0.18f32, -0.06, -0.04, -0.08][r]
                        + pi_star[1] * [-0.12f32, 0.08, 0.02, 0.02][r]
                        + pi_star[2] * [0.05f32, -0.09, 0.06, -0.02][r]
                });
                let term_other: [f32; 4] =
                    std::array::from_fn(|r| q_actions[a][r] + (raw_pert[r] - mean_pert[r]));
                let q_unconv: [f32; 4] =
                    std::array::from_fn(|r| v_base0[r] - 0.7 * (raw_pert[r] - mean_pert[r]));
                let (_, adv_nc) = compute_soft_vrpo_kyoku_targets_qboost(
                    rw,
                    alpha,
                    &[false],
                    &[v_base0],
                    &[q_unconv],
                    &[ln_pi[a]],
                    &[entropy],
                    term_other,
                    None,
                    0.0,
                    1.0,
                    0.95,
                    beta_q,
                    None,
                );
                expected_adv += pi_star[a] * adv_nc[0];
            }
            assert!(
                expected_adv.abs() < 1e-5,
                "policy-weighted zero-mean expectation failed for beta_q={beta_q}: {expected_adv}"
            );
        }

        // 2) Off-Policy Retrace(`\lambda`) Truncation `\rho_{t+1} = \min(1, \exp(\ln \pi_{now} - \ln \pi_{beh}))`:
        //    When `\ln \pi_{now}(a_1) = -3.0` and `\ln \pi_{beh}(a_1) = -1.0`, `\rho_1 = \exp(-2.0) < 1.0` shrinks trace `G_1 - Q_1`,
        //    whereas when `\ln \pi_{now}(a_1) = -0.5 > \ln \pi_{beh}(a_1) = -1.5`, `\rho_1` clips cleanly at `1.0`!
        let v_seq = [[0.0f32; 4], [0.10, 0.0, -0.10, 0.0]];
        let q_seq = [[0.0f32; 4], [-0.10, 0.0, 0.10, 0.0]];
        let term = [0.50f32, 0.0, -0.50, 0.0];
        let (g_on, _) = compute_soft_vrpo_kyoku_targets_qboost(
            rw,
            0.01,
            &[false, false],
            &v_seq,
            &q_seq,
            &[-1.0, -0.5],
            &[0.5, 0.5],
            term,
            None,
            0.0,
            1.0,
            0.90,
            0.50,
            None,
        );
        let (g_clipped_1, _) = compute_soft_vrpo_kyoku_targets_qboost(
            rw,
            0.01,
            &[false, false],
            &v_seq,
            &q_seq,
            &[-1.0, -0.5],
            &[0.5, 0.5],
            term,
            None,
            0.0,
            1.0,
            0.90,
            0.50,
            Some(&[-1.0, -1.5]),
        );
        assert!(
            (g_on[0][0] - g_clipped_1[0][0]).abs() < 1e-6,
            "Retrace rho > 1 must clip identically to on-policy rho = 1"
        );
        let (g_shrunk, _) = compute_soft_vrpo_kyoku_targets_qboost(
            rw,
            0.01,
            &[false, false],
            &v_seq,
            &q_seq,
            &[-1.0, -3.0],
            &[0.5, 0.5],
            term,
            None,
            0.0,
            1.0,
            0.90,
            0.50,
            Some(&[-1.0, -1.0]),
        );
        let expected_g0 = v_seq[1][0] + 0.90 * (-2.0f32).exp() * (term[0] - q_seq[1][0]);
        assert!((g_shrunk[0][0] - expected_g0).abs() < 1e-6);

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

        // 4) Pre-Temporal `resume/` Checkpoint Optimizer State Upgrade + 3-Step Critic Replay `run_v2_vrpo`!
        let tmp = unique_test_dir("pre_temporal_resume_and_qboost");
        let save_dir = tmp.join("ckpt");
        let out_p = tmp.join("out.safetensors");
        let base_cfg = V2VrpoConfig {
            distill_epochs: 0,
            warmup_critic_epochs: 0,
            epochs: 1,
            games_per_epoch: 1,
            microbatch_kyokus: 2,
            grad_accum_steps: 1,
            ppo_epochs_per_rollout: 1,
            critic_epochs_per_rollout: 1,
            critic_replay_kyokus: 32,
            q_boost_mix: 0.50,
            raw_score_bonus_per_10k: 0.25,
            model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
            allow_pure_cpu_smoke: true,
            eval_interval: 0,
            checkpoint_interval: 1,
            save_dir: Some(save_dir.clone()),
            output_path: out_p.clone(),
            ..V2VrpoConfig::default()
        };
        let r1 = run_v2_vrpo(&base_cfg).unwrap();
        assert_eq!(r1.epochs_completed, 1);

        // Simulate a pre-temporal `resume/` checkpoint on disk by stripping `.temporal.` tensors from
        // `master.safetensors`, `ema.safetensors`, `optim_exp_avg.safetensors`, `optim_exp_avg_sq.safetensors`, and `param_steps`!
        let resume_dir = save_dir.join("resume");
        let is_ora_temp =
            |name: &str| name.starts_with("ftt.q_oracle.blocks.") && name.contains(".temporal.");
        let full_master =
            JanriWeights::load_safetensors(&resume_dir.join("master.safetensors")).unwrap();
        let kept_indices: Vec<usize> = full_master
            .tensors
            .iter()
            .enumerate()
            .filter_map(|(i, t)| (!is_ora_temp(&t.name)).then_some(i))
            .collect();
        assert_eq!(kept_indices.len() + 10, full_master.tensors.len());

        for fname in [
            "master.safetensors",
            "ema.safetensors",
            "optim_exp_avg.safetensors",
            "optim_exp_avg_sq.safetensors",
        ] {
            let p = resume_dir.join(fname);
            let mut w = JanriWeights::load_safetensors(&p).unwrap();
            w.tensors.retain(|t| !is_ora_temp(&t.name));
            let bytes = w
                .to_safetensors_bytes(SafetensorsDtype::F32, false)
                .unwrap();
            std::fs::write(&p, bytes).unwrap();
        }
        let meta_p = rl_resume_meta_path(&save_dir);
        let mut meta: RlCheckpointMeta =
            serde_json::from_str(&std::fs::read_to_string(&meta_p).unwrap()).unwrap();
        meta.param_steps = kept_indices
            .iter()
            .map(|&i| meta.param_steps[i].max(7))
            .collect();
        std::fs::write(&meta_p, serde_json::to_vec_pretty(&meta).unwrap()).unwrap();

        // Verify `try_load_rl_checkpoint` upgrades `param_steps`, zeros `exp_avg` & `exp_avg_sq` on `.temporal.`,
        // and `run_v2_vrpo --resume` runs Epochs 2 & 3 cleanly with Cross-Epoch Critic Replay!
        let upgraded = try_load_rl_checkpoint(&save_dir).unwrap().unwrap();
        assert_eq!(
            upgraded.optim_state.param_steps.len(),
            full_master.tensors.len()
        );
        for (idx, t) in upgraded.master_weights.tensors.iter().enumerate() {
            if is_ora_temp(&t.name) {
                assert_eq!(upgraded.optim_state.param_steps[idx], 0);
                assert!(
                    upgraded.optim_state.exp_avg.tensors[idx]
                        .data
                        .iter()
                        .all(|&v| v == 0.0)
                );
                assert!(
                    upgraded.optim_state.exp_avg_sq.tensors[idx]
                        .data
                        .iter()
                        .all(|&v| v == 0.0)
                );
            } else {
                assert!(upgraded.optim_state.param_steps[idx] >= 7);
            }
        }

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

            assert_eq!(eager_stats.games_completed, compact_stats.games_completed);
            assert_eq!(eager_stats.kyokus_completed, compact_stats.kyokus_completed);
            assert_eq!(eager_stats.total_steps, compact_stats.total_steps);
            assert_eq!(eager_stats.active_steps, compact_stats.active_steps);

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
                assert_eq!(mk.terminal_v_dp, ek.terminal_v_dp);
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

        // Exercise multi-sub-window (`accum_k = 20 > window_mbs = 16`) streaming replay + sparse `legal_old_probs`
        let tmp = unique_test_dir("compact_streaming_window_vrpo");
        let rep = run_v2_vrpo(&V2VrpoConfig {
            distill_epochs: 0,
            warmup_critic_epochs: 0,
            epochs: 2,
            games_per_epoch: 1,
            microbatch_kyokus: 1,
            grad_accum_steps: 20,
            ppo_epochs_per_rollout: 1,
            critic_epochs_per_rollout: 1,
            critic_replay_kyokus: 64,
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
}
