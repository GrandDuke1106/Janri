//! `janri-train`: Native training pipelines for `Janri v1` (`.jshard` GRP -> Foundation SL ->
//! Offline MPO -> Online KL-PPO), `Janri v2` (Zero-Human Multi-Ruleset `R-NaD` + Non-Spoiler
//! Dual-Head Critic), and `EMA(0.9999)` 4-Seat Symmetric Duplicate Greedy Model Soup library.

pub mod checkpoint;
pub mod optim;
pub mod shard;
pub mod soup;
pub mod telemetry;
pub mod v1_mpo;
pub mod v1_ppo;
pub mod v1_sl;
pub mod v2_rnad;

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
pub use v1_ppo::{V1PpoConfig, V1PpoReport, run_v1_ppo};
pub use v1_sl::{V1SlConfig, V1SlReport, run_v1_sl};
pub use v2_rnad::{
    V2RnadConfig, V2RnadReport, check_magnet_non_regression, compute_rnad_gae_episode,
    compute_rnad_gae_episode_v2, compute_rnad_gae_episode_v2_with_mix, run_v2_rnad,
    verify_v1_to_v2_step0_equivalence,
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
        InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
        PureCpuEngine, SafetensorsDtype,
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

        // Also verify local analytical magnet KL protection: every non-forced state (including `is_micro_followup`)
        // receives local analytical KL (`is_kl_active = !st.is_forced`), while forced steps (`is_forced = true`) incur 0.0 KL!
        let test_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 31337);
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

        // Verify cross-kyoku shuffle boundary truncation via `V_table` (`compute_rnad_gae_episode_v2`):
        // When `steps[1]` ends kyoku 0 (`kyoku_seq = 0`, `post_kyoku_table_v_dp = Some(tv_next)`) and `steps[2]` is in kyoku 1 (`kyoku_seq = 1`),
        // altering `steps[2]`'s value or `final_utility` MUST NOT perturb kyoku 0's `advantages[0..=1]`!
        let mut cross_a = ep_single_step.clone();
        cross_a.steps[0].kyoku_seq = 0;
        cross_a.steps[1].kyoku_seq = 0;
        cross_a.steps[1].post_kyoku_table_v_dp = Some([0.20, 0.10, -0.10, -0.20]);
        cross_a.steps[2].kyoku_seq = 1;

        let mut cross_b = cross_a.clone();
        cross_b.final_utility = -1.5; // Completely opposite terminal luck in kyoku 1!
        cross_b.steps[2].v_public_pred = [-0.50, -0.10, 0.20, 0.40];
        cross_b.steps[2].v_oracle_pred = Some([-0.50, -0.10, 0.20, 0.40]);

        let (adv_ca, tv_ca) =
            compute_rnad_gae_episode_v2(&cross_a, gamma, gae_lambda, oracle_alpha, true);
        let (adv_cb, tv_cb) =
            compute_rnad_gae_episode_v2(&cross_b, gamma, gae_lambda, oracle_alpha, true);
        assert!(
            (adv_ca[0] - adv_cb[0]).abs() < 1e-6 && (adv_ca[1] - adv_cb[1]).abs() < 1e-6,
            "cross-kyoku V_table bootstrap must isolate kyoku 0 from kyoku 1 deal variance"
        );
        assert_eq!(tv_ca[0], tv_cb[0]);
        assert_eq!(tv_ca[1], tv_cb[1]);
        assert!((adv_ca[2] - adv_cb[2]).abs() > 0.5);
    }

    #[test]
    fn test_4_end_to_end_v1_ppo_to_v2_rnad_to_greedy_model_soup_deploy() {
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
        assert!((cool.oracle_alpha_at(0.0) - 0.5).abs() < 1e-6);
        assert!((cool.oracle_alpha_at(1.0) - 0.2).abs() < 1e-6);
        assert!(matches_glob_pattern(
            "tail_epoch_0003.safetensors",
            "tail_*.safetensors"
        ));
        assert!(!matches_glob_pattern(
            "head_epoch_0003.safetensors",
            "tail_*.safetensors"
        ));

        let tmp = unique_test_dir("e2e_ppo_rnad_soup");
        let v1_ppo_path = tmp.join("janri_v1.safetensors");
        let v2_tail_dir = tmp.join("v2_tail");
        let v2_rnad_path = tmp.join("janri_v2_rnad.safetensors");
        let v2_deploy_path = tmp.join("janri_v2_deploy.safetensors");

        // 1) Run `Janri v1` Online KL-PPO (`tiny_smoke(V1)`) -> exports `janri_v1.safetensors`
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

        // 2) Warm-start `Janri v2` R-NaD + Dual-Head Critic from `janri_v1.safetensors`,
        //    exercising V1->V2 zero-loss upgrade, 4-seat duplicate magnet non-regression gate,
        //    periodic fixed-anchor duplicate telemetry (`eval_interval = 2`),
        //    default Oracle Critic stripping on `output_path`, and tail checkpoint saving!
        let rnad_cfg = V2RnadConfig {
            warm_start_path: Some(v1_ppo_path),
            epochs: 2,
            warmup_critic_epochs: 1,
            warmup_only_on_cold_oracle: false,
            games_per_epoch: 1,
            ppo_epochs_per_rollout: 1,
            batch_size: 64,
            magnet_update_interval: 1,
            magnet_eval_wall_sets: 1,
            league_snapshot_interval: 1,
            tail_fraction: 1.0, // Save both epoch 1 & epoch 2 tail checkpoints so soup averages >= 2 candidates!
            allow_pure_cpu_smoke: true,
            seed: 505,
            eval_interval: 2,
            eval_wall_sets: 1,
            eval_rulesets: vec![(
                "tenhou-hanchan".to_string(),
                RulesetConfig::tenhou_hanchan(),
            )],
            save_dir: Some(v2_tail_dir.clone()),
            output_path: v2_rnad_path.clone(),
            ..Default::default()
        };
        let rnad_rep = run_v2_rnad(&rnad_cfg).unwrap();
        assert!(rnad_rep.warm_start_upgraded_from_v1);
        assert!(rnad_rep.warm_start_max_logit_diff.unwrap() < 1e-5);
        assert!(rnad_rep.final_metrics.policy_entropy > 0.0);
        assert!(
            rnad_rep.final_metrics.clip_fraction >= 0.0
                && rnad_rep.final_metrics.clip_fraction <= 1.0
        );
        assert_eq!(
            rnad_rep.magnet_updates + rnad_rep.magnet_updates_rejected,
            1
        );
        assert_eq!(rnad_rep.tail_checkpoints_saved.len(), 2);

        // Verify `metrics.jsonl` and standalone offline `dashboard.html` were written cleanly!
        let jsonl_path = v2_tail_dir.join("metrics.jsonl");
        let html_path = v2_tail_dir.join("dashboard.html");
        assert!(jsonl_path.is_file());
        assert!(html_path.is_file());
        let jsonl_text = std::fs::read_to_string(&jsonl_path).unwrap();
        let parsed_recs: Vec<TelemetryRecord> = jsonl_text
            .lines()
            .map(|l| serde_json::from_str::<TelemetryRecord>(l).unwrap())
            .collect();
        assert!(
            parsed_recs
                .iter()
                .any(|r| matches!(r, TelemetryRecord::Meta { .. }))
        );
        assert!(parsed_recs.iter().any(
            |r| matches!(r, TelemetryRecord::Train { policy_entropy: Some(e), .. } if *e > 0.0)
        ));
        assert!(parsed_recs.iter().any(
            |r| matches!(r, TelemetryRecord::Eval { ruleset, .. } if ruleset == "tenhou-hanchan")
        ));
        assert!(parsed_recs.iter().any(|r| matches!(r, TelemetryRecord::Event { event_type, .. } if event_type == "warmup_unfreeze")));
        let html_text = std::fs::read_to_string(&html_path).unwrap();
        assert!(html_text.contains("__JANRI_STATIC_RUNS__"));
        assert!(html_text.contains("Tenhou 7-dan"));

        // Verify `V2RnadConfig::default()` strips `v2.oracle_critic.*` on final `output_path` by default,
        // while intermediate `tail_epoch_XXXX.safetensors` retain Oracle Critic before soup stripping!
        let rnad_out_w = JanriWeights::load_safetensors(&v2_rnad_path).unwrap();
        assert_eq!(rnad_out_w.config.generation, ModelGeneration::V2);
        assert!(
            !rnad_out_w.config.has_oracle_critic,
            "default V2 output checkpoint must strip v2.oracle_critic.* automatically"
        );
        let tail_w0 = JanriWeights::load_safetensors(&rnad_rep.tail_checkpoints_saved[0]).unwrap();
        assert!(tail_w0.config.has_oracle_critic);

        // Verify `check_magnet_non_regression` deterministically accepts equal weights (`mean_utility == 0.0 >= -1e-4`)!
        let mag_eng = std::sync::Arc::new(InferenceEngine::new_pure_cpu(rnad_out_w.clone()));
        let mag_client = janri_arena::BatchClient::direct(mag_eng);
        assert!(
            check_magnet_non_regression(&rnad_out_w, &mag_client, 1, 777, false, false).unwrap()
        );

        // 3) Run `EMA(0.9999)` Greedy Model Soup across the saved tail checkpoints with `strip_oracle_critic = true`!
        let soup_cfg = SoupConfig {
            candidates_dir: v2_tail_dir,
            pattern: "tail_*.safetensors".to_string(),
            max_candidates: 16,
            min_improvement: 0.0,
            anchor_path: None,
            eval_rulesets: vec![RulesetConfig::tenhou_hanchan(), RulesetConfig::m_league()],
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
        assert!(soup_rep.final_soup_utility >= soup_rep.best_single_utility);

        let deploy_w = JanriWeights::load_safetensors(&v2_deploy_path).unwrap();
        assert_eq!(deploy_w.config.generation, ModelGeneration::V2);
        assert!(
            !deploy_w.config.has_oracle_critic,
            "deployable Janri v2 checkpoint MUST have has_oracle_critic == false!"
        );
        assert!(deploy_w.get("v2.oracle_critic.head_fc2.weight").is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_v2_rnad_full_checkpoint_resume_examiner_and_telemetry_continuation() {
        let tmp = unique_test_dir("rnad_resume_examiner");
        let examiner_path = tmp.join("v1_offline_examiner.safetensors");
        let save_dir = tmp.join("v2_ckpt");
        let out_path = tmp.join("v2_final.safetensors");

        let v1_exam = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 111);
        v1_exam
            .save_safetensors(&examiner_path, SafetensorsDtype::F32, false)
            .unwrap();

        // Phase 1: train epochs 1..=2 with `examiner_weights_path` + dynamic examiner floor (`0.40 -> 0.15`)
        let cfg_part1 = V2RnadConfig {
            warm_start_path: Some(examiner_path.clone()),
            examiner_weights_path: Some(examiner_path.clone()),
            examiner_floor_prob: 0.40,
            examiner_floor_end_prob: Some(0.15),
            active_league_cohort: 2,
            epochs: 2,
            warmup_critic_epochs: 1,
            games_per_epoch: 1,
            ppo_epochs_per_rollout: 1,
            batch_size: 64,
            magnet_update_interval: 2,
            magnet_eval_wall_sets: 1,
            league_snapshot_interval: 1,
            checkpoint_interval: 1,
            allow_pure_cpu_smoke: true,
            seed: 808,
            save_dir: Some(save_dir.clone()),
            output_path: out_path.clone(),
            ..Default::default()
        };
        let rep1 = run_v2_rnad(&cfg_part1).unwrap();
        assert_eq!(rep1.epochs_completed, 2);
        assert!(rl_resume_meta_path(&save_dir).is_file());

        let loaded = try_load_rl_checkpoint(&save_dir).unwrap().unwrap();
        assert_eq!(loaded.meta.completed_epochs, 2);
        assert!(
            loaded
                .meta
                .league_entries
                .iter()
                .any(|e| e.id == "offline_examiner" && e.is_examiner && e.pinned)
        );

        // Phase 2: resume from `<save_dir>/resume` (WITHOUT passing `warm_start_path`!) and extend target `epochs` from 2 -> 4!
        let cfg_part2 = V2RnadConfig {
            warm_start_path: None,
            epochs: 4,
            resume: true,
            ..cfg_part1
        };
        let rep2 = run_v2_rnad(&cfg_part2).unwrap();
        assert_eq!(rep2.epochs_completed, 4);
        assert_eq!(rep2.total_games, 4);
        assert!(rep2.total_rl_steps > rep1.total_rl_steps);

        // Verify `metrics.jsonl` preserved epochs 1 & 2 and seamlessly appended epochs 3 & 4!
        let jsonl_text = std::fs::read_to_string(save_dir.join("metrics.jsonl")).unwrap();
        let train_epochs: Vec<usize> = jsonl_text
            .lines()
            .filter_map(|l| serde_json::from_str::<TelemetryRecord>(l).ok())
            .filter_map(|r| match r {
                TelemetryRecord::Train { epoch, .. } => epoch,
                _ => None,
            })
            .collect();
        assert_eq!(train_epochs, vec![1, 2, 3, 4]);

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
    fn test_v2_examiner_retirement_evicts_initial_v1_from_league() {
        let tmp = unique_test_dir("rnad_examiner_retire");
        let warm_path = tmp.join("v1_ppo_warm.safetensors");
        let save_dir = tmp.join("v2_retire_ckpt");
        let out_path = tmp.join("v2_retire_out.safetensors");

        let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 222);
        v1_w.save_safetensors(&warm_path, SafetensorsDtype::F32, false)
            .unwrap();

        let cfg = V2RnadConfig {
            warm_start_path: Some(warm_path),
            examiner_weights_path: None,
            examiner_floor_prob: 0.25,
            examiner_retire_epochs: Some(1),
            active_league_cohort: 1,
            epochs: 2,
            warmup_critic_epochs: 0,
            warmup_only_on_cold_oracle: false,
            games_per_epoch: 1,
            ppo_epochs_per_rollout: 1,
            batch_size: 64,
            magnet_update_interval: 0,
            league_snapshot_interval: 1,
            checkpoint_interval: 1,
            allow_pure_cpu_smoke: true,
            seed: 909,
            save_dir: Some(save_dir.clone()),
            output_path: out_path,
            ..Default::default()
        };
        let rep = run_v2_rnad(&cfg).unwrap();
        assert_eq!(rep.epochs_completed, 2);

        let ckpt = try_load_rl_checkpoint(&save_dir).unwrap().unwrap();
        assert!(
            !ckpt.meta.league_entries.iter().any(|e| e.is_examiner),
            "initial v1 examiner must be physically evicted from OpponentLeague after retirement"
        );
        assert!(
            !ckpt
                .meta
                .league_entries
                .iter()
                .any(|e| e.id == "rnad_init_0"),
            "rnad_init_0 must no longer occupy a seat in OpponentLeague"
        );

        let jsonl = std::fs::read_to_string(save_dir.join("metrics.jsonl")).unwrap();
        assert!(
            jsonl.contains("\"examiner_retired\""),
            "metrics.jsonl must record examiner_retired milestone event"
        );

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_v2_tabula_rasa_skips_random_examiner_pinning_and_actor_freeze() {
        let tmp = unique_test_dir("rnad_tabula_rasa");
        let save_dir = tmp.join("v2_tabula_ckpt");
        let out_path = tmp.join("v2_tabula_out.safetensors");

        // Leave `warm_start_path = None`, `examiner_weights_path = None`, and default
        // `warmup_critic_epochs = 3` + `warmup_only_on_cold_oracle = true` + `examiner_floor_prob = 0.25`.
        // Tabula Rasa MUST automatically:
        // 1. Run `0` frozen Actor warmup epochs (`in_warmup == false` on epoch 1);
        // 2. Register `rnad_init_0` as a normal evictable PFSP snapshot (`!is_examiner && !pinned`),
        //    never pinning a random t=0 policy as a floor-protected examiner!
        let cfg = V2RnadConfig {
            warm_start_path: None,
            examiner_weights_path: None,
            model_config: ModelConfig::tiny_smoke(ModelGeneration::V2),
            epochs: 2,
            games_per_epoch: 1,
            ppo_epochs_per_rollout: 1,
            batch_size: 64,
            magnet_update_interval: 0,
            league_snapshot_interval: 0,
            checkpoint_interval: 1,
            allow_pure_cpu_smoke: true,
            seed: 4242,
            save_dir: Some(save_dir.clone()),
            output_path: out_path,
            ..Default::default()
        };
        let rep = run_v2_rnad(&cfg).unwrap();
        assert_eq!(rep.epochs_completed, 2);
        assert!(!rep.warm_start_upgraded_from_v1);

        let ckpt = try_load_rl_checkpoint(&save_dir).unwrap().unwrap();
        let init_entry = ckpt
            .meta
            .league_entries
            .iter()
            .find(|e| e.id == "rnad_init_0")
            .expect("rnad_init_0 should exist as normal initial snapshot");
        assert!(
            !init_entry.is_examiner && !init_entry.pinned,
            "Tabula Rasa random rnad_init_0 must never be pinned or flagged as examiner"
        );

        let jsonl = std::fs::read_to_string(save_dir.join("metrics.jsonl")).unwrap();
        for line in jsonl.lines() {
            if let Ok(TelemetryRecord::Train { in_warmup, .. }) =
                serde_json::from_str::<TelemetryRecord>(line)
            {
                assert!(
                    !in_warmup,
                    "Tabula Rasa default run must not freeze random Actor during warmup"
                );
            }
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_rms_w_physical_scale_alignment_and_soft_kyoku_bootstrap() {
        use crate::v2_rnad::{
            StepGaeMeta, align_rnad_advantages_by_rms_w, compute_kyoku_step_weights,
        };

        configure_process_allocator();
        trim_process_heap();

        // 1. Deterministic `RankWeights::rms()` constants
        assert!((RankWeights::TENHOU.rms() - 3.5_f32.sqrt()).abs() < 1e-6);
        assert!((RankWeights::OPENSKILL.rms() - 1.25_f32.sqrt()).abs() < 1e-6);
        assert!((RankWeights::M_LEAGUE.rms() - 3.25_f32.sqrt()).abs() < 1e-6);
        assert!((RankWeights::MAHJONG_SOUL.rms() - 1.773_062_4).abs() < 1e-5);
        assert!(std::mem::size_of::<StepGaeMeta>() <= 48);

        let mk_meta = |rw: RankWeights, is_forced: bool, adv: f32| StepGaeMeta {
            ep_idx: 0,
            step_idx: 0,
            is_forced,
            rms_w: rw.rms(),
            advantage: adv,
            raw_advantage: adv,
            target_v_dp: [0.0; 4],
            kyoku_step_weight: 1.0,
        };
        let mk_step = |rw: RankWeights, kyoku_seq: u16, is_forced: bool| StepRecord {
            game_id: 1,
            seat: 0,
            kyoku_seq,
            is_micro_followup: false,
            is_forced,
            pub_obs: PublicObs::default(),
            ora_obs: None,
            rank_weights: rw,
            legal_mask: LegalActionMask(0b11),
            action: Action(0),
            behavior_log_prob: -0.5,
            ref_log_probs: [f32::NEG_INFINITY; NUM_ACTIONS],
            v_public_pred: [0.0; 4],
            v_oracle_pred: None,
            kyoku_net_delta: 0.0,
            post_kyoku_table_v_dp: None,
            terminal_v_dp: [0.0; 4],
            terminal_utility: 0.0,
        };

        // 2. Cross-ruleset physical unit alignment + near-equilibrium ΔQ -> 0 decay (no dynamic std amplification!)
        let mut batch_hi = vec![
            mk_meta(RankWeights::TENHOU, false, 0.50 * RankWeights::TENHOU.rms()),
            mk_meta(
                RankWeights::TENHOU,
                false,
                -0.50 * RankWeights::TENHOU.rms(),
            ),
            mk_meta(
                RankWeights::OPENSKILL,
                false,
                0.50 * RankWeights::OPENSKILL.rms(),
            ),
            mk_meta(
                RankWeights::OPENSKILL,
                false,
                -0.50 * RankWeights::OPENSKILL.rms(),
            ),
            mk_meta(RankWeights::TENHOU, true, 9.99),
        ];
        let mut batch_lo = vec![
            mk_meta(RankWeights::TENHOU, false, 0.05 * RankWeights::TENHOU.rms()),
            mk_meta(
                RankWeights::TENHOU,
                false,
                -0.05 * RankWeights::TENHOU.rms(),
            ),
            mk_meta(
                RankWeights::OPENSKILL,
                false,
                0.05 * RankWeights::OPENSKILL.rms(),
            ),
            mk_meta(
                RankWeights::OPENSKILL,
                false,
                -0.05 * RankWeights::OPENSKILL.rms(),
            ),
            mk_meta(RankWeights::TENHOU, true, 9.99),
        ];
        align_rnad_advantages_by_rms_w(&mut batch_hi);
        align_rnad_advantages_by_rms_w(&mut batch_lo);

        // Tenhou and OpenSkill receive identical dimensionless aligned magnitudes (`+0.50` / `-0.50`)
        assert!((batch_hi[0].advantage - 0.50).abs() < 1e-6);
        assert!((batch_hi[2].advantage - 0.50).abs() < 1e-6);
        // Raw physical rank-utility advantage stays unscaled for `AdvHead`
        assert!((batch_hi[0].raw_advantage - 0.50 * RankWeights::TENHOU.rms()).abs() < 1e-6);
        assert_eq!(batch_hi[4].advantage, 0.0);
        assert_eq!(batch_hi[4].raw_advantage, 0.0);
        // Shrinking physical ΔQ by 10x genuinely shrinks aligned advantages by 10x (`0.05` vs `0.50`)!
        assert!((batch_lo[0].advantage - 0.05).abs() < 1e-6);
        assert!((batch_lo[2].advantage - 0.05).abs() < 1e-6);

        // 3. Equal-per-kyoku inverse step weighting (`5`-step Riichi kyoku vs `15`-step passive kyoku)
        let mut steps_ep = Vec::new();
        for _ in 0..5 {
            steps_ep.push(mk_step(RankWeights::TENHOU, 0, false));
        }
        for _ in 0..15 {
            steps_ep.push(mk_step(RankWeights::TENHOU, 1, false));
        }
        let kws = compute_kyoku_step_weights(&steps_ep);
        let sum_k0: f32 = kws[0..5].iter().sum();
        let sum_k1: f32 = kws[5..20].iter().sum();
        assert!((sum_k0 - 1.0).abs() < 1e-6);
        assert!((sum_k1 - 1.0).abs() < 1e-6);

        // 4. Soft cross-kyoku bootstrap homotopy (`mix = 0.0`, `mix = 0.70`, `mix = 1.0`)
        let rw = RankWeights::TENHOU;
        let mut s0 = mk_step(rw, 0, false);
        s0.v_public_pred = [0.10, 0.05, -0.05, -0.10];
        s0.post_kyoku_table_v_dp = Some([0.20, 0.05, -0.05, -0.20]);
        s0.terminal_v_dp = [-0.25, -0.25, -0.25, 0.75];
        s0.terminal_utility = -3.0;

        let mut s1 = mk_step(rw, 1, false);
        s1.v_public_pred = [-0.10, -0.05, 0.05, 0.10];
        s1.terminal_v_dp = [-0.25, -0.25, -0.25, 0.75];
        s1.terminal_utility = -3.0;

        let ep = PlayerEpisode {
            game_id: 99,
            seat: 0,
            rank_weights: rw,
            final_rank: 3,
            final_utility: -3.0,
            steps: vec![s0, s1],
        };
        let (adv_mc, tv_mc) = compute_rnad_gae_episode_v2(&ep, 1.0, 0.95, 0.0, false);
        let (adv_hard, tv_hard) = compute_rnad_gae_episode_v2(&ep, 1.0, 0.95, 0.0, true);
        let (adv_m0, _) = compute_rnad_gae_episode_v2_with_mix(&ep, 1.0, 0.95, 0.0, 0.0);
        let (adv_m1, _) = compute_rnad_gae_episode_v2_with_mix(&ep, 1.0, 0.95, 0.0, 1.0);
        let (adv_m70, tv_m70) = compute_rnad_gae_episode_v2_with_mix(&ep, 1.0, 0.95, 0.0, 0.70);

        assert!((adv_m0[0] - adv_mc[0]).abs() < 1e-6);
        assert!((adv_m1[0] - adv_hard[0]).abs() < 1e-6);
        let expected_70 = 0.70 * adv_hard[0] + 0.30 * adv_mc[0];
        assert!(
            (adv_m70[0] - expected_70).abs() < 1e-5,
            "soft mix=0.70 must equal 0.70*hard + 0.30*mc: got {} vs {expected_70}",
            adv_m70[0]
        );
        let sum_tv70: f32 = tv_m70[0].iter().sum();
        assert!(sum_tv70.abs() < 1e-6);
        let _ = (tv_mc, tv_hard);
    }
}
