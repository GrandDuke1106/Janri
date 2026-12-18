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
    render_dashboard_html, resolve_telemetry_dir,
};
pub use v1_mpo::{V1MpoConfig, V1MpoReport, run_v1_mpo};
pub use v1_ppo::{V1PpoConfig, V1PpoReport, compute_rnad_gae_episode, run_v1_ppo};
pub use v1_sl::{V1SlConfig, V1SlReport, run_v1_sl};
pub use v2_vrpo::{
    SOFT_VRPO_MIN_LOG_PROB, V2VrpoConfig, V2VrpoReport, compute_soft_vrpo_kyoku_targets,
    extract_v2_mjson_kyoku_sequences, run_v2_vrpo,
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
}
