use super::*;

#[test]
fn test_sha256_nist_vectors_and_compact_self_play_worker_bit_parity() {
    // 1. Verify pure-Rust FIPS 180-4 SHA-256 against official NIST test vectors.
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );

    let cache_dir = unique_arena_test_dir("worker_parity_cache");

    // 2. Bind pure-Worker Coordinator (`master_participates: false`, lossless `FP32` wire dtype)
    //    so 100% of games execute on the remote WebSocket Worker and reconstruct via `CompactSelfPlayGame`
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("parity_secret_token".to_string()),
        wire_bf16: false,
        master_participates: false,
        allow_rollover_overshoot: false,
        ..WorkerCoordinatorConfig::default()
    })
    .expect("failed to bind loopback WorkerCoordinator");
    let ws_url = format!("ws://{}", coord.local_addr());

    // Verify unauthorized Worker token is rejected immediately.
    let bad_res = run_worker(WorkerClientConfig {
        connect_url: ws_url.clone(),
        auth_token: Some("wrong_token".to_string()),
        worker_name: "bad-worker".to_string(),
        num_envs: 2,
        cache_dir: cache_dir.join("bad"),
        max_sessions: Some(1),
        ..WorkerClientConfig::default()
    });
    assert!(
        bad_res.is_err(),
        "expected wrong worker token to be rejected"
    );

    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let worker_stop = Arc::clone(&stop_flag);
    let worker_cache = cache_dir.join("good");
    let worker_url = ws_url.clone();
    let worker_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: worker_url,
            auth_token: Some("parity_secret_token".to_string()),
            worker_name: "loopback-cpu-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 4,
            cache_dir: worker_cache,
            max_sessions: Some(1),
            stop_flag: worker_stop,
        });
    });

    let learner_eng = make_tiny_v2_engine(8101);
    let magnet_eng = make_tiny_v2_engine(8102);
    let snap_a = make_tiny_v2_engine(8103);
    let snap_b = make_tiny_v2_engine(8104);

    let seat_cfg = SeatAssignmentConfig {
        self_play_seat_prob: 0.50,
        pfsp_power: 2.0,
        min_learner_seats: 1,
        examiner_floor_prob: 0.25,
        active_cohort_size: 2,
    };

    let mut dist_league = OpponentLeague::new(8, seat_cfg);
    dist_league.add_examiner_snapshot("init_exam", Arc::clone(&snap_a));
    dist_league.add_snapshot("hist_1", Arc::clone(&snap_b));

    let mut local_league = OpponentLeague::new(8, seat_cfg);
    local_league.add_examiner_snapshot("init_exam", Arc::clone(&snap_a));
    local_league.add_snapshot("hist_1", Arc::clone(&snap_b));

    let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
    let magnet_cli = BatchClient::direct(Arc::clone(&magnet_eng));

    let sp_cfg = SelfPlayConfig {
        num_games: 4,
        temperature: 1.0,
        collect_oracle_obs: true,
        ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
        exploiter_cond_prob: 0.25,
        base_seed: 77_000,
    };

    let (mut dist_eps, dist_stats) = run_self_play_games_distributed(
        &learner_cli,
        Some(&magnet_cli),
        Some(&mut dist_league),
        &sp_cfg,
        1,
        1,
        Some(&coord),
    )
    .expect("distributed self-play failed");

    let (mut local_eps, local_stats) = run_self_play_games_updating_league(
        &learner_cli,
        Some(&magnet_cli),
        Some(&mut local_league),
        &sp_cfg,
    )
    .expect("local self-play failed");

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = worker_handle.join();

    // Verify disk cache populated immutable snapshots (`magnet`, `init_exam`, `hist_1` = 3 files)
    // and did not persist transient `learner` weights to disk
    let cached_files: Vec<_> = std::fs::read_dir(cache_dir.join("good"))
        .unwrap()
        .flatten()
        .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("gz"))
        .collect();
    assert_eq!(
        cached_files.len(),
        3,
        "expected exactly 3 immutable models cached on Worker disk (magnet + 2 league snapshots)"
    );

    assert_eq!(dist_stats.games_completed, local_stats.games_completed);
    assert_eq!(dist_stats.kyokus_completed, local_stats.kyokus_completed);
    assert_eq!(dist_stats.total_steps, local_stats.total_steps);
    assert_eq!(dist_stats.active_steps, local_stats.active_steps);
    assert_eq!(dist_stats.forced_steps, local_stats.forced_steps);
    assert_eq!(
        dist_stats.micro_followup_steps,
        local_stats.micro_followup_steps
    );
    assert_eq!(
        dist_stats.learner_rank_counts,
        local_stats.learner_rank_counts
    );
    assert!((dist_league.learner_elo() - local_league.learner_elo()).abs() < 1e-9);

    dist_eps.sort_by_key(|e| (e.game_id, e.seat));
    local_eps.sort_by_key(|e| (e.game_id, e.seat));
    assert_eq!(dist_eps.len(), local_eps.len());

    for (de, le) in dist_eps.iter().zip(local_eps.iter()) {
        assert_eq!(de.game_id, le.game_id);
        assert_eq!(de.seat, le.seat);
        assert_eq!(de.rank_weights, le.rank_weights);
        assert_eq!(de.final_rank, le.final_rank);
        assert_eq!(de.final_utility.to_bits(), le.final_utility.to_bits());
        assert_eq!(de.steps.len(), le.steps.len());

        for (ds, ls) in de.steps.iter().zip(le.steps.iter()) {
            assert_eq!(ds.kyoku_seq, ls.kyoku_seq);
            assert_eq!(ds.is_micro_followup, ls.is_micro_followup);
            assert_eq!(ds.is_forced, ls.is_forced);
            assert_eq!(ds.legal_mask, ls.legal_mask);
            assert_eq!(ds.action, ls.action);
            assert_eq!(ds.pub_obs.event_len, ls.pub_obs.event_len);
            assert_eq!(ds.pub_obs.events, ls.pub_obs.events);
            for (&x, &y) in ds.pub_obs.spatial.iter().zip(ls.pub_obs.spatial.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            for (&x, &y) in ds.pub_obs.global.iter().zip(ls.pub_obs.global.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            for (&x, &y) in ds
                .pub_obs
                .v2_spatial
                .iter()
                .zip(ls.pub_obs.v2_spatial.iter())
            {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            for (&x, &y) in ds.pub_obs.v2_global.iter().zip(ls.pub_obs.v2_global.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            for (&x, &y) in ds.pub_obs.table_obs.iter().zip(ls.pub_obs.table_obs.iter()) {
                assert_eq!(x.to_bits(), y.to_bits());
            }
            assert_eq!(ds.ora_obs.is_some(), ls.ora_obs.is_some());
            if let (Some(do_obs), Some(lo_obs)) = (&ds.ora_obs, &ls.ora_obs) {
                for (&x, &y) in do_obs.spatial.iter().zip(lo_obs.spatial.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
                for (&x, &y) in do_obs.global.iter().zip(lo_obs.global.iter()) {
                    assert_eq!(x.to_bits(), y.to_bits());
                }
            }
            #[inline]
            fn assert_nn_f32_parity(a: f32, b: f32, label: &str) {
                #[cfg(not(feature = "libtorch"))]
                assert_eq!(a.to_bits(), b.to_bits(), "{label} bit mismatch");
                #[cfg(feature = "libtorch")]
                assert!(
                    a.to_bits() == b.to_bits() || (a - b).abs() < 1e-4,
                    "{label} MKL batch-tile tolerance exceeded: left={a}, right={b}"
                );
            }

            assert_nn_f32_parity(
                ds.behavior_log_prob,
                ls.behavior_log_prob,
                "behavior_log_prob",
            );
            for a in 0..NUM_ACTIONS {
                assert_nn_f32_parity(ds.ref_log_probs[a], ls.ref_log_probs[a], "ref_log_probs");
            }
            for r in 0..4 {
                assert_nn_f32_parity(ds.v_public_pred[r], ls.v_public_pred[r], "v_public_pred");
                assert_eq!(ds.terminal_v_dp[r].to_bits(), ls.terminal_v_dp[r].to_bits());
            }
            assert_eq!(ds.v_oracle_pred.is_some(), ls.v_oracle_pred.is_some());
            if let (Some(dv), Some(lv)) = (ds.v_oracle_pred, ls.v_oracle_pred) {
                for r in 0..4 {
                    assert_nn_f32_parity(dv[r], lv[r], "v_oracle_pred");
                }
            }
            assert_eq!(
                ds.post_kyoku_table_v_dp.is_some(),
                ls.post_kyoku_table_v_dp.is_some()
            );
            if let (Some(dt), Some(lt)) = (ds.post_kyoku_table_v_dp, ls.post_kyoku_table_v_dp) {
                for r in 0..4 {
                    assert_nn_f32_parity(dt[r], lt[r], "post_kyoku_table_v_dp");
                }
            }
            assert_eq!(ds.kyoku_net_delta.to_bits(), ls.kyoku_net_delta.to_bits());
            assert_eq!(ds.terminal_utility.to_bits(), ls.terminal_utility.to_bits());
        }
    }

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_distributed_hot_plug_mid_run_unplug_and_duplicate_parity() {
    let cache_dir = unique_arena_test_dir("hotplug_unplug");
    let coord = Arc::new(
        WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: "127.0.0.1:0".to_string(),
            auth_token: None,
            wire_bf16: false,
            master_participates: false,
            ..WorkerCoordinatorConfig::default()
        })
        .expect("failed to bind coordinator"),
    );
    let ws_url = format!("ws://{}", coord.local_addr());

    let cand_eng = make_tiny_v2_engine(9101);
    let base_eng = make_tiny_v2_engine(9102);
    let cand_cli = BatchClient::direct(Arc::clone(&cand_eng));
    let base_cli = BatchClient::direct(Arc::clone(&base_eng));

    let dup_cfg = DuplicateConfig {
        num_wall_sets: 6,
        ruleset: RulesetConfig::mahjong_soul_hanchan(),
        base_seed: 2026_9999,
        gating: InferenceGatingConfig::default(),
        ..DuplicateConfig::default()
    };

    // Spawn a background orchestrator that hot-plugs Worker A mid-run, abruptly unplugs Worker A
    // mid-flight so its active leases must be requeued, and hot-plugs Worker B to finish all 6 wall sets
    let coord_for_orch = Arc::clone(&coord);
    let url_a = ws_url.clone();
    let url_b = ws_url.clone();
    let cache_a = cache_dir.join("worker_a");
    let cache_b = cache_dir.join("worker_b");

    let orch = thread::spawn(move || {
        // Delay 35ms so `evaluate_duplicate_4seat_distributed` starts with 0 connected Workers (hot-plug)
        thread::sleep(std::time::Duration::from_millis(35));
        let stop_a = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_a_cl = Arc::clone(&stop_a);
        let h_a = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: url_a,
                worker_name: "worker-A-transient".to_string(),
                num_envs: 2,
                cache_dir: cache_a,
                max_sessions: Some(1),
                stop_flag: stop_a_cl,
                ..WorkerClientConfig::default()
            });
        });

        // Wait until Worker A connects, then abruptly hot-unplug it mid-job.
        let t0 = std::time::Instant::now();
        while coord_for_orch.connected_workers() == 0
            && t0.elapsed() < std::time::Duration::from_secs(5)
        {
            thread::sleep(std::time::Duration::from_millis(10));
        }
        thread::sleep(std::time::Duration::from_millis(45));
        stop_a.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = h_a.join();

        // Hot-plug Worker B to pick up all remaining & requeued wall-set leases.
        let stop_b = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_b_cl = Arc::clone(&stop_b);
        let h_b = thread::spawn(move || {
            let _ = run_worker(WorkerClientConfig {
                connect_url: url_b,
                worker_name: "worker-B-survivor".to_string(),
                num_envs: 8,
                cache_dir: cache_b,
                max_sessions: Some(1),
                stop_flag: stop_b_cl,
                ..WorkerClientConfig::default()
            });
        });
        (stop_b, h_b)
    });

    let dist_rep =
        evaluate_duplicate_4seat_distributed(&cand_cli, &base_cli, &dup_cfg, Some(&coord));
    let (stop_b, h_b) = orch.join().unwrap();

    // Also test multi-epoch self-play across a generation bump (`generation_id = 1 -> 2`) on live Worker B.
    let sp_cfg = SelfPlayConfig {
        num_games: 3,
        temperature: 1.0,
        collect_oracle_obs: true,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        exploiter_cond_prob: 0.0,
        base_seed: 88_100,
    };
    let (_, sp_ep1) = run_self_play_games_distributed(
        &cand_cli,
        Some(&base_cli),
        None,
        &sp_cfg,
        1,
        1,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(sp_ep1.games_completed, 3);

    let sp_cfg2 = SelfPlayConfig {
        base_seed: 88_200,
        ..sp_cfg
    };
    // Normal `lag <= 1` epoch advance (`epoch_rev = 2, generation_id = 1`)
    let (_, sp_ep2) = run_self_play_games_distributed(
        &cand_cli,
        Some(&base_cli),
        None,
        &sp_cfg2,
        2,
        1,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(sp_ep2.games_completed, 3);

    let sp_cfg3 = SelfPlayConfig {
        base_seed: 88_300,
        ..sp_cfg
    };
    // Magnet / Warmup generation boundary bump (`epoch_rev = 3, generation_id = 2`)
    let (eps3, sp_ep3) = run_self_play_games_distributed(
        &cand_cli,
        Some(&base_cli),
        None,
        &sp_cfg3,
        3,
        2,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(sp_ep3.games_completed, 3);
    // Every episode returned after `generation_id = 2` bump must originate strictly from `epoch_rev == 3` (`88_300..88_400`, zero `88_1xx` or `88_2xx` leaks).
    for ep in &eps3 {
        assert!(
            (88_300..88_400).contains(&ep.game_id),
            "stale generation rollover game_id={} leaked across generation_id bump!",
            ep.game_id
        );
    }

    stop_b.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = h_b.join();

    // Compare `dist_rep` against single-node `evaluate_duplicate_4seat` -> must be 100% identical.
    let local_rep = evaluate_duplicate_4seat(&cand_cli, &base_cli, &dup_cfg);
    assert_eq!(dist_rep.total_games, 24);
    assert_eq!(
        dist_rep.challenger_stats.rank_counts,
        local_rep.challenger_stats.rank_counts
    );
    let aivat_tol = if cfg!(feature = "libtorch") {
        1e-5
    } else {
        1e-12
    };
    assert!((dist_rep.mean_utility - local_rep.mean_utility).abs() < 1e-12);
    assert!((dist_rep.aivat_utility - local_rep.aivat_utility).abs() < aivat_tol);
    assert!(
        (dist_rep.paired_se_aivat_utility - local_rep.paired_se_aivat_utility).abs() < aivat_tol
    );
    assert_eq!(
        dist_rep.challenger_stats.rounds,
        local_rep.challenger_stats.rounds
    );
    assert!(
        (dist_rep.challenger_stats.win_rate - local_rep.challenger_stats.win_rate).abs() < 1e-12
    );
    assert!(
        (dist_rep.challenger_stats.deal_in_rate - local_rep.challenger_stats.deal_in_rate).abs()
            < 1e-12
    );

    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_bf16_xor_byte_plane_delta_lossless_with_shuffled_header_and_compression() {
    use janri_nn::SafetensorsDtype;

    let base_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 4242);
    let mut next_w = base_w.clone();
    // Apply realistic small RL parameter updates (~5e-4) so BF16 exponents mostly match.
    for (t_idx, pt) in next_w.tensors.iter_mut().enumerate() {
        for (i, val) in pt.data.iter_mut().enumerate() {
            let delta = (((t_idx * 31 + i) as f32) * 0.137).sin() * 5e-4;
            *val += delta;
        }
    }

    let base_bytes = base_w
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .expect("serialize base BF16");
    let next_bytes = next_w
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .expect("serialize next BF16");

    // Construct a synthetic `.safetensors` buffer for `base_w` with a deliberately altered
    // JSON header length and reordered metadata keys (simulating arbitrary `HashMap` key order)
    // while keeping the exact same 16-bit tensor data section.
    let (orig_base_hdr, base_data) =
        split_safetensors_header_and_data(&base_bytes).expect("split base");
    let (next_hdr, next_data) = split_safetensors_header_and_data(&next_bytes).expect("split next");
    assert_eq!(base_data.len(), next_data.len());

    let orig_json = std::str::from_utf8(&orig_base_hdr[8..]).unwrap();
    // Pad valid JSON header with extra trailing spaces (changing header byte length & bytes)
    let padded_json = format!("{orig_json}        ");
    let mut shuffled_hdr_base_bytes = Vec::with_capacity(8 + padded_json.len() + base_data.len());
    shuffled_hdr_base_bytes.extend_from_slice(&(padded_json.len() as u64).to_le_bytes());
    shuffled_hdr_base_bytes.extend_from_slice(padded_json.as_bytes());
    shuffled_hdr_base_bytes.extend_from_slice(base_data);
    assert_ne!(
        shuffled_hdr_base_bytes.len(),
        next_bytes.len(),
        "header lengths must differ to verify header-order independence"
    );
    assert_ne!(&shuffled_hdr_base_bytes[..8], &next_hdr[..8]);

    let delta_gz =
        encode_safetensors_xor_delta_gz("base_v2_ep261", &shuffled_hdr_base_bytes, &next_bytes)
            .expect("encode XOR delta failed");

    // Compare compressed XOR byte-plane delta size against full compressed `.safetensors`
    let full_gz = {
        use flate2::Compression;
        use flate2::write::GzEncoder;
        use std::io::Write;
        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&next_bytes).unwrap();
        enc.finish().unwrap()
    };
    assert!(
        delta_gz.len() * 2 < full_gz.len(),
        "expected BF16 High/Low Byte-Plane XOR delta ({} B) to be < 50% of full gzip ({} B)",
        delta_gz.len(),
        full_gz.len()
    );

    let reconstructed = decode_safetensors_xor_delta_gz(&delta_gz, |bk| {
        (bk == "base_v2_ep261").then_some(shuffled_hdr_base_bytes.as_slice())
    })
    .expect("decode XOR delta failed");

    assert_eq!(reconstructed, next_bytes);
    assert_eq!(sha256_hex(&reconstructed), sha256_hex(&next_bytes));

    // Missing base key must return a clean error rather than corrupt bytes.
    assert!(decode_safetensors_xor_delta_gz(&delta_gz, |_| None).is_err());

    // Verify `rustls 0.23` (`ring` CryptoProvider) builds outbound `wss://` TLS ClientConfig out of the box.
    let _tls_cfg = rustls::ClientConfig::builder()
        .with_root_certificates(rustls::RootCertStore::empty())
        .with_no_client_auth();
}

#[test]
fn test_distributed_worker_sync_every_3_xor_delta_and_generation_force_sync() {
    use janri_nn::SafetensorsDtype;

    let cache_dir = unique_arena_test_dir("sync_every_3_xor");
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("xor_sync_token".to_string()),
        wire_bf16: true,
        worker_sync_every: 3,
        master_participates: false,
        allow_rollover_overshoot: true,
        ..WorkerCoordinatorConfig::default()
    })
    .expect("bind coordinator");
    let ws_url = format!("ws://{}", coord.local_addr());

    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_cl = Arc::clone(&stop_flag);
    let worker_cache = cache_dir.join("w0");
    let worker_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: ws_url,
            auth_token: Some("xor_sync_token".to_string()),
            worker_name: "xor-delta-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 4,
            cache_dir: worker_cache,
            max_sessions: Some(1),
            stop_flag: stop_cl,
        });
    });

    let perturb_engine = |eng: &Arc<InferenceEngine>, step_tag: f32| {
        let mut w = eng.export_weights();
        for pt in &mut w.tensors {
            for (i, v) in pt.data.iter_mut().enumerate() {
                if i % 7 == 0 {
                    *v += 0.002 * step_tag;
                }
            }
        }
        eng.import_weights(&w).expect("import perturbed weights");
    };

    let learner_eng = make_tiny_ftt_v2_engine(5101);
    let snap1 = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_ftt_v2_engine(5103)
            .export_weights()
            .strip_oracle_critic(),
    ));
    let snap2 = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_ftt_v2_engine(5104)
            .export_weights()
            .strip_oracle_critic(),
    ));

    let mut league = OpponentLeague::new(
        8,
        SeatAssignmentConfig {
            self_play_seat_prob: 0.50,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.25,
            active_cohort_size: 2,
        },
    );
    league.add_examiner_snapshot("exam_0", snap1);
    league.add_snapshot("hist_1", snap2);

    let mut rng = ChaCha8Rng::seed_from_u64(2026);

    let base_sp_cfg = V2SelfPlayConfig {
        num_games: 2,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        base_seed: 91_000,
        ..V2SelfPlayConfig::default()
    };

    // Epoch 1 (`gen = 1`): initial cold connect -> `will_sync_on_epoch(1, 1) == true`.
    // Sequential model fetch streams 1 full `has_oracle=true` learner + 1 full `has_oracle=false`
    // stripped league snapshot (`exam_0`), and ALREADY uses XOR-delta for `hist_1`
    assert!(coord.will_sync_on_epoch(1, 1));
    league.refresh_epoch_cohort(&mut rng);
    let (_, st1) = run_v2_self_play_compact_hanchans_distributed(
        &learner_eng,
        Some(&mut league),
        &base_sp_cfg,
        1,
        1,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(st1.games_completed, 2);
    let (delta_after_ep1, full_after_ep1, _, _) = coord.transfer_stats();
    assert_eq!(
        full_after_ep1, 2,
        "cold start should need only 2 full downloads (1 oracle + 1 stripped), got {full_after_ep1}"
    );
    assert_eq!(
        delta_after_ep1, 1,
        "second stripped league model on cold start should already hit XOR delta, got {delta_after_ep1}"
    );

    // Epochs 2 & 3 (`gen = 1`): learner mutates on Master, but `worker_sync_every = 3`
    // skips publishing to remote Workers -> 0 full and 0 delta transfers
    for ep_rev in [2u64, 3u64] {
        perturb_engine(&learner_eng, ep_rev as f32);
        assert!(
            !coord.will_sync_on_epoch(ep_rev, 1),
            "epoch {ep_rev} must skip remote sync under worker_sync_every=3"
        );
        let sp_cfg = V2SelfPlayConfig {
            base_seed: 91_000 + ep_rev * 1_000,
            ..base_sp_cfg
        };
        let (_, st_mid) = run_v2_self_play_compact_hanchans_distributed(
            &learner_eng,
            Some(&mut league),
            &sp_cfg,
            ep_rev,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st_mid.games_completed, 2);
    }
    let (delta_after_ep3, full_after_ep3, _, _) = coord.transfer_stats();
    assert_eq!(full_after_ep3, full_after_ep1);
    assert_eq!(
        delta_after_ep3, delta_after_ep1,
        "intermediate epochs 2 & 3 must incur 0 model transfers"
    );

    // Epoch 4 (`gen = 1`, `1 + 3 == 4`): scheduled sync epoch.
    perturb_engine(&learner_eng, 4.0);
    assert!(coord.will_sync_on_epoch(4, 1));
    league.refresh_epoch_cohort(&mut rng);
    let (_, st4) = run_v2_self_play_compact_hanchans_distributed(
        &learner_eng,
        Some(&mut league),
        &V2SelfPlayConfig {
            base_seed: 94_000,
            ..base_sp_cfg
        },
        4,
        1,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(st4.games_completed, 2);
    let (delta_after_ep4, full_after_ep4, _, _) = coord.transfer_stats();
    assert_eq!(
        full_after_ep4, full_after_ep3,
        "epoch 4 scheduled sync must NOT fall back to full transfer"
    );
    assert_eq!(
        delta_after_ep4,
        delta_after_ep3 + 1,
        "epoch 4 learner sync must hit BF16 XOR delta against retained epoch 1 baseline"
    );

    // Epoch 5 (`gen = 2`, Warmup Unfreeze 1 epoch after sync):
    // `generation_id` bump must immediately force sync via XOR delta AND drop stale gen=1 rollovers
    perturb_engine(&learner_eng, 5.0);
    let new_learner_key = hash_janri_weights(&learner_eng.export_weights(), SafetensorsDtype::BF16);
    assert!(!new_learner_key.is_empty());
    assert!(
        coord.will_sync_on_epoch(5, 2),
        "generation_id bump must force immediate sync even mid-cycle"
    );
    let (hcs5, st5) = run_v2_self_play_compact_hanchans_distributed(
        &learner_eng,
        Some(&mut league),
        &V2SelfPlayConfig {
            base_seed: 95_000,
            ..base_sp_cfg
        },
        5,
        2,
        Some(&coord),
    )
    .unwrap();
    assert_eq!(st5.games_completed, 2);
    for hc in &hcs5 {
        assert!(
            (95_000..95_100).contains(&hc.game_id),
            "stale generation rollover game_id={} leaked across generation_id=2 bump!",
            hc.game_id
        );
    }
    let (delta_after_ep5, full_after_ep5, _, _) = coord.transfer_stats();
    assert_eq!(full_after_ep5, full_after_ep4);
    assert_eq!(delta_after_ep5, delta_after_ep4 + 1);

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = worker_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_hybrid_master_rollover_cache_upgrade_zigzag_carry_and_smooth_cohort() {
    use janri_nn::SafetensorsDtype;

    // 1. Verify `ZigZag-u16` delta eliminates BF16 power-of-2 mantissa carry avalanches (`0x3F3F <-> 0x3F40`).
    let mut base_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9901);
    for pt in &mut base_w.tensors {
        for v in &mut pt.data {
            *v = f32::from_bits(0x3F3F_0000); // exact BF16 `0x3F3F` (`0b0_01111100_0111111`)
        }
    }
    let mut next_w = base_w.clone();
    for pt in &mut next_w.tensors {
        for (i, v) in pt.data.iter_mut().enumerate() {
            // Alternate `+1 ULP` (`0x3F40`, crosses 6-bit carry) and `-1 ULP` (`0x3F3E`)
            *v = if i % 2 == 0 {
                f32::from_bits(0x3F40_0000)
            } else {
                f32::from_bits(0x3F3E_0000)
            };
        }
    }
    let b_st = base_w
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .unwrap();
    let n_st = next_w
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .unwrap();
    let zz_gz = encode_safetensors_xor_delta_gz("carry_base", &b_st, &n_st).unwrap();
    // Because every parameter changed by identically +1 or -1 ULP (`zz = 2` or `1`, `hi = 0`),
    // `ZigZag-u16` compresses the entire carry-crossing tensor update down to < 10% of raw size
    assert!(
        zz_gz.len() * 5 < n_st.len(),
        "ZigZag-u16 carry delta ({} B) should be < 20% of raw safetensors ({} B)",
        zz_gz.len(),
        n_st.len()
    );
    let rec_st =
        decode_safetensors_xor_delta_gz(&zz_gz, |k| (k == "carry_base").then_some(b_st.as_slice()))
            .unwrap();
    assert_eq!(rec_st, n_st);

    // 2. Verify smooth 1-slot cohort rotation preserves `k - 1` active snapshots per cycle.
    let mut lg = OpponentLeague::new(
        12,
        SeatAssignmentConfig {
            self_play_seat_prob: 0.5,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_floor_prob: 0.0,
            active_cohort_size: 4,
        },
    );
    for i in 0..8 {
        lg.add_snapshot(format!("s_{i}"), make_tiny_v2_engine(7000 + i as u64));
    }
    let mut rng = ChaCha8Rng::seed_from_u64(12345);
    lg.refresh_epoch_cohort(&mut rng);
    let p1: Vec<bool> = lg
        .sampling_probabilities()
        .into_iter()
        .map(|p| p > 0.0)
        .collect();
    assert_eq!(p1.iter().filter(|&&b| b).count(), 4);
    lg.refresh_epoch_cohort(&mut rng);
    let p2: Vec<bool> = lg
        .sampling_probabilities()
        .into_iter()
        .map(|p| p > 0.0)
        .collect();
    assert_eq!(p2.iter().filter(|&&b| b).count(), 4);
    let kept_overlap = p1.iter().zip(p2.iter()).filter(|&(&a, &b)| a && b).count();
    assert_eq!(
        kept_overlap, 3,
        "smooth 1-slot cohort rotation must retain k-1=3 active snapshots, got {kept_overlap}"
    );

    // 3. Verify Hybrid Master (`master_participates: true`, `allow_rollover_overshoot: true`) + Worker
    //    AND `cache_on_disk` upgrade when an evaluated `challenger` joins `OpponentLeague`.
    let cache_dir = unique_arena_test_dir("hybrid_rollover_cache_upgrade");
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: None,
        wire_bf16: true,
        worker_sync_every: 3,
        master_participates: true,
        allow_rollover_overshoot: true,
        ..WorkerCoordinatorConfig::default()
    })
    .unwrap();
    let ws_url = format!("ws://{}", coord.local_addr());
    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_cl = Arc::clone(&stop_flag);
    let w_cache = cache_dir.join("w0");
    let w_cache_check = w_cache.clone();
    let w_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: ws_url,
            worker_name: "hybrid-worker".to_string(),
            num_envs: 3,
            cache_dir: w_cache,
            max_sessions: None,
            stop_flag: stop_cl,
            ..WorkerClientConfig::default()
        });
    });

    let t0 = std::time::Instant::now();
    while coord.connected_workers() == 0 && t0.elapsed() < std::time::Duration::from_secs(5) {
        thread::sleep(std::time::Duration::from_millis(10));
    }

    let learner_eng = make_tiny_v2_engine(6201);
    let cand_stripped = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_v2_engine(6202)
            .export_weights()
            .strip_oracle_critic(),
    ));
    let base_stripped = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_v2_engine(6203)
            .export_weights()
            .strip_oracle_critic(),
    ));
    let cand_hash = hash_janri_weights(&cand_stripped.export_weights(), SafetensorsDtype::BF16);

    let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
    let cand_cli = BatchClient::direct(Arc::clone(&cand_stripped));
    let base_cli = BatchClient::direct(Arc::clone(&base_stripped));

    // Step A: Evaluate `cand_stripped` via `evaluate_duplicate_4seat_distributed` (registers `cache_on_disk = false`!)
    let dup_rep = evaluate_duplicate_4seat_distributed(
        &cand_cli,
        &base_cli,
        &DuplicateConfig {
            num_wall_sets: 2,
            ruleset: RulesetConfig::tenhou_hanchan(),
            base_seed: 333_000,
            ..DuplicateConfig::default()
        },
        Some(&coord),
    );
    assert_eq!(dup_rep.total_games, 8);

    // Step B: Promote that exact `cand_stripped` into `OpponentLeague` (`cache_on_disk` Must upgrade to `true`
    // AND Worker must promote its in-RAM copy to `.safetensors.gz` on disk with 0 re-download).
    let mut hybrid_lg = OpponentLeague::new(4, SeatAssignmentConfig::default());
    hybrid_lg.add_snapshot("ep_600_promoted", Arc::clone(&cand_stripped));

    for ep_rev in [1u64, 2u64] {
        let (eps, st) = run_self_play_games_distributed(
            &learner_cli,
            Some(&base_cli),
            Some(&mut hybrid_lg),
            &SelfPlayConfig {
                num_games: 4,
                temperature: 1.0,
                collect_oracle_obs: true,
                ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                exploiter_cond_prob: 0.0,
                base_seed: 400_000 + ep_rev * 1_000,
            },
            ep_rev,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st.games_completed, 4);
        assert!(!eps.is_empty());
    }

    // Verify `cand_hash` was promoted onto Worker disk cache `.janri_worker_cache/<hash>.safetensors.gz`.
    let promoted_path = w_cache_check.join(format!("{cand_hash}.safetensors.gz"));
    assert!(
        promoted_path.is_file(),
        "cand_stripped evaluated before joining league must be promoted to Worker disk cache: {:?}",
        promoted_path
    );

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = w_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_distributed_hybrid_master_rollover_drain_and_unique_games() {
    use std::collections::HashSet;
    use std::sync::atomic::AtomicBool;
    use std::thread;

    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: None,
        wire_bf16: true,
        heartbeat_timeout: std::time::Duration::from_secs(10),
        master_participates: true, // Hybrid Master + Remote Worker active together.
        allow_rollover_overshoot: true,
        worker_sync_every: 3,
    })
    .unwrap();
    let ws_url = format!("ws://{}", coord.local_addr());

    let cache_dir = std::env::temp_dir().join(format!(
        "janri_hybrid_rollover_test_{}_{}",
        std::process::id(),
        coord.local_addr().port()
    ));
    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_cl = Arc::clone(&stop_flag);
    let w_cache = cache_dir.clone();
    let w_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: ws_url,
            worker_name: "fast-rollover-worker".to_string(),
            num_envs: 6,
            cache_dir: w_cache,
            max_sessions: None,
            stop_flag: stop_cl,
            ..WorkerClientConfig::default()
        });
    });

    let t0 = std::time::Instant::now();
    while coord.connected_workers() == 0 && t0.elapsed() < std::time::Duration::from_secs(5) {
        thread::sleep(std::time::Duration::from_millis(10));
    }

    let learner_eng = make_tiny_v2_engine(7101);
    let anchor_eng = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_v2_engine(7102)
            .export_weights()
            .strip_oracle_critic(),
    ));
    let learner_cli = BatchClient::direct(Arc::clone(&learner_eng));
    let anchor_cli = BatchClient::direct(Arc::clone(&anchor_eng));

    for ep_rev in 1..=6u64 {
        // Pause briefly on ep 2..6 to let remote worker pre-fill rollover inbox while Master
        // still drains any leftover local slots cleanly without duplicate `game_id`s
        if ep_rev >= 2 {
            thread::sleep(std::time::Duration::from_millis(40));
        }
        let (eps, st) = run_self_play_games_distributed(
            &learner_cli,
            Some(&anchor_cli),
            None,
            &SelfPlayConfig {
                num_games: 4,
                temperature: 1.0,
                collect_oracle_obs: true,
                ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
                exploiter_cond_prob: 0.0,
                base_seed: 900_000 + ep_rev * 10_000,
            },
            ep_rev,
            1,
            Some(&coord),
        )
        .unwrap();
        assert_eq!(st.games_completed, 4);
        let unique_game_ids: HashSet<u64> = eps.iter().map(|e| e.game_id).collect();
        assert_eq!(
            unique_game_ids.len(),
            4,
            "every epoch must consume 4 distinct games with zero duplicates (ep {ep_rev})"
        );
    }

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = w_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_v2_compact_distributed_self_play_distillation_and_crossgen_duplicate_aivat() {
    // 1. Verify CompactV2SelfPlayGame wire packet size (< 12 KB/game) & lossless binary round-trip,
    //    plus 100% bit-exact Remote WebSocket Worker vs Local Master trajectory replay parity
    //    across a mixed V2 + V1 PFSP OpponentLeague
    let cache_dir = unique_arena_test_dir("v2_ftt_worker_parity");
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("v2_ftt_secret".to_string()),
        wire_bf16: false,
        master_participates: false,
        allow_rollover_overshoot: false,
        ..WorkerCoordinatorConfig::default()
    })
    .expect("bind V2 WorkerCoordinator");
    let ws_url = format!("ws://{}", coord.local_addr());

    let stop_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let w_stop = Arc::clone(&stop_flag);
    let w_cache = cache_dir.join("w0");
    let w_url = ws_url.clone();
    let w_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: w_url,
            auth_token: Some("v2_ftt_secret".to_string()),
            worker_name: "v2-ftt-cpu-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            num_envs: 4,
            cache_dir: w_cache,
            max_sessions: Some(1),
            stop_flag: w_stop,
        });
    });

    let v2_learner = make_tiny_ftt_v2_engine(20261);
    let v2_snap = Arc::new(InferenceEngine::new_pure_cpu(
        make_tiny_ftt_v2_engine(20262)
            .export_weights()
            .strip_oracle_critic(),
    ));
    let v1_snap = make_tiny_v2_engine(20263);

    let seat_cfg = SeatAssignmentConfig {
        self_play_seat_prob: 0.60,
        pfsp_power: 2.0,
        min_learner_seats: 1,
        examiner_floor_prob: 0.30,
        active_cohort_size: 2,
    };
    let mut dist_lg = OpponentLeague::new(6, seat_cfg);
    dist_lg.add_examiner_snapshot("v1_examiner", Arc::clone(&v1_snap));
    dist_lg.add_snapshot("v2_hist_1", Arc::clone(&v2_snap));

    let mut local_lg = OpponentLeague::new(6, seat_cfg);
    local_lg.add_examiner_snapshot("v1_examiner", Arc::clone(&v1_snap));
    local_lg.add_snapshot("v2_hist_1", Arc::clone(&v2_snap));

    let v2_sp_cfg = V2SelfPlayConfig {
        num_games: 3,
        alpha_min: 0.002,
        alpha_max: 0.040,
        fixed_alpha: None,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
        base_seed: 555_000,
        max_concurrent_tables: 64,
    };

    let (mut dist_hcs, dist_stats) = run_v2_self_play_compact_hanchans_distributed(
        &v2_learner,
        Some(&mut dist_lg),
        &v2_sp_cfg,
        1,
        1,
        Some(&coord),
    )
    .expect("distributed V2 self-play failed");

    let (mut local_hcs, local_stats) = run_v2_self_play_compact_hanchans_updating_league(
        &v2_learner,
        Some(&mut local_lg),
        &v2_sp_cfg,
    )
    .expect("local V2 self-play failed");

    assert_eq!(dist_stats.games_completed, 3);
    assert_eq!(dist_stats.kyokus_completed, local_stats.kyokus_completed);
    assert_eq!(dist_stats.total_steps, local_stats.total_steps);
    assert_eq!(dist_stats.active_steps, local_stats.active_steps);
    assert!((dist_lg.learner_elo() - local_lg.learner_elo()).abs() < 1e-9);

    dist_hcs.sort_by_key(|h| h.game_id);
    local_hcs.sort_by_key(|h| h.game_id);
    assert_eq!(dist_hcs.len(), local_hcs.len());

    for (dh, lh) in dist_hcs.iter().zip(local_hcs.iter()) {
        assert_eq!(dh.game_id, lh.game_id);
        assert_eq!(dh.final_ranks, lh.final_ranks);
        for s in 0..4 {
            assert_eq!(
                dh.final_utilities[s].to_bits(),
                lh.final_utilities[s].to_bits()
            );
        }
        assert_eq!(dh.kyokus.len(), lh.kyokus.len());
        for k_idx in 0..dh.kyokus.len() {
            let d_mat = dh.materialize_table_kyoku(k_idx, true, true);
            let l_mat = lh.materialize_table_kyoku(k_idx, true, true);
            for s in 0..4 {
                if !dh.is_learner[s] || !dh.is_v2_seat[s] {
                    continue;
                }
                let dk = &d_mat.seat_kyokus[s];
                let lk = &l_mat.seat_kyokus[s];
                if dk.frames.is_empty() && lk.frames.is_empty() {
                    continue;
                }
                assert!(
                    !dk.frames.is_empty() && dk.frames.len() <= 96,
                    "Frame Emission Contract violated: frames.len() = {}",
                    dk.frames.len()
                );
                assert_eq!(dk.alpha.to_bits(), lk.alpha.to_bits());
                assert_eq!(dk.ending_class, lk.ending_class);
                assert_eq!(dk.frames.len(), lk.frames.len());
                for (df, lf) in dk.frames.iter().zip(lk.frames.iter()) {
                    assert_eq!(df.legal_mask, lf.legal_mask);
                    assert_eq!(df.executed_action, lf.executed_action);
                    assert_eq!(df.obs.cells, lf.obs.cells);
                    assert_eq!(df.obs.cont, lf.obs.cont);
                    assert!(df.ora_obs.is_some());
                    assert_eq!(
                        df.ora_obs.as_ref().unwrap().spatial,
                        lf.ora_obs.as_ref().unwrap().spatial
                    );
                }
            }
        }
    }

    assert_eq!(DISTRIBUTED_PROTOCOL_VERSION, 4);
    // Verify legacy protocol_version = 1 Worker handshake is deterministically rejected.
    {
        let (mut legacy_ws, _) = tungstenite::connect(&ws_url).expect("connect legacy ws");
        legacy_ws
            .send(tungstenite::Message::Text(
                r#"{"Hello":{"protocol_version":1,"token":"v2_ftt_secret","worker_name":"old-v1-worker","device_info":"CPU","num_envs":2,"instance_id":999}}"#
                    .into(),
            ))
            .expect("send legacy hello");
        let reply = legacy_ws.read().expect("read reject reply");
        let txt = reply.into_text().expect("text reject reply");
        assert!(
            txt.contains("protocol version mismatch") && txt.contains("coordinator=4"),
            "expected protocol version mismatch rejection, got: {txt}"
        );
    }

    // Verify CompactV2SelfPlayGame wire packet size is strictly < 12 KB even on long Hanchans.
    let sample_pkt = CompactV2SelfPlayGame {
        job_id: 1,
        epoch_rev: 1,
        generation_id: 1,
        lease_id: 1,
        game_idx: 0,
        wall_seed: 42,
        rank_weights: [2.0, 1.0, 0.0, -3.0],
        point_bonus_per_10k: 0.0,
        learner_mask: 0x0F,
        seat_alphas: [0.003; 4],
        non_forced_actions: vec![123u16; 900],
        beh_log_probs: vec![-1.2f32; 700],
    };
    let wire_bytes = sample_pkt.encoded_byte_len();
    assert!(
        wire_bytes < 12 * 1024,
        "CompactV2SelfPlayGame wire size {wire_bytes} B must be < 12 KB!"
    );

    // 2. Verify V2 vs V2 exact zero-bias self-symmetry AND Cross-Generation V2 vs V1 AIVAT
    //    (both local and distributed over WebSocket Worker)
    let v2_cli = BatchClient::direct(Arc::clone(&v2_snap));
    let v1_cli = BatchClient::direct(Arc::clone(&v1_snap));
    let sym_cfg = DuplicateConfig {
        num_wall_sets: 1,
        ruleset: RulesetConfig::tenhou_hanchan(),
        base_seed: 707_707,
        ..DuplicateConfig::default()
    };
    let v2_self_rep = evaluate_duplicate_4seat(&v2_cli, &v2_cli, &sym_cfg);
    assert!(
        v2_self_rep.mean_utility.abs() < 1e-6 && (v2_self_rep.mean_rank - 2.5).abs() < 1e-6,
        "V2 vs V2 duplicate self-symmetry failed: mean_u={}, mean_rank={}",
        v2_self_rep.mean_utility,
        v2_self_rep.mean_rank
    );
    assert!(v2_self_rep.aivat_utility.is_finite());

    let cross_dist_rep =
        evaluate_duplicate_4seat_distributed(&v2_cli, &v1_cli, &sym_cfg, Some(&coord));
    let cross_local_rep = evaluate_duplicate_4seat(&v2_cli, &v1_cli, &sym_cfg);
    assert_eq!(cross_dist_rep.total_games, 4);
    assert!((cross_dist_rep.mean_utility - cross_local_rep.mean_utility).abs() < 1e-12);
    let aivat_tol = if cfg!(feature = "libtorch") {
        1e-4
    } else {
        1e-9
    };
    assert!((cross_dist_rep.aivat_utility - cross_local_rep.aivat_utility).abs() < aivat_tol);

    stop_flag.store(true, std::sync::atomic::Ordering::SeqCst);
    drop(coord);
    let _ = w_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
fn test_compact_replay_mixed_gen_bounds_and_1d_fp32_bf16_xor_delta_hash() {
    use crate::v2_runner::V2CompactHanchanReplay;
    use janri_nn::SafetensorsDtype;

    // 1. `V2CompactHanchanReplay::read_binary` accepts `beh_log_probs.len() < actions.len()`
    //    (mixed V1/V2 cross-gen tables) while still rejecting `beh_log_probs.len() > actions.len()`:
    let learner_eng = make_tiny_ftt_v2_engine(9301);
    let (games, _) = run_v2_self_play_compact_hanchans_updating_league(
        &learner_eng,
        None,
        &V2SelfPlayConfig {
            num_games: 1,
            ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
            base_seed: 44_444,
            ..V2SelfPlayConfig::default()
        },
    )
    .unwrap();
    let mut mixed_game = (*games[0]).clone();
    assert!(mixed_game.non_forced_actions.len() > 2);
    mixed_game.beh_log_probs = vec![mixed_game.beh_log_probs[0]].into_boxed_slice();
    for ky in &mut mixed_game.kyokus {
        ky.lp_start = ky.lp_start.min(1);
        ky.lp_end = ky.lp_end.min(1);
    }
    mixed_game.is_v2_seat = [true, false, false, false];
    mixed_game.is_learner = [true, false, false, false];

    let mut buf = Vec::new();
    mixed_game.write_binary(&mut buf).unwrap();
    let mut slice = buf.as_slice();
    let decoded = V2CompactHanchanReplay::read_binary(&mut slice).unwrap();
    assert_eq!(decoded, mixed_game);

    // And `beh_log_probs.len() > non_forced_actions.len()` Must still be rejected:
    let mut corrupt_game = (*games[0]).clone();
    corrupt_game.beh_log_probs =
        vec![-0.5f32; corrupt_game.non_forced_actions.len() + 2].into_boxed_slice();
    let mut bad_buf = Vec::new();
    corrupt_game.write_binary(&mut bad_buf).unwrap();
    let mut bad_slice = bad_buf.as_slice();
    assert!(V2CompactHanchanReplay::read_binary(&mut bad_slice).is_err());

    // 2. `hash_janri_weights(..., BF16)` and `encode_safetensors_xor_delta_gz`
    //    distinguish and losslessly reconstruct sub-BF16 (`1e-5`) updates on 1D `RMSNorm` weights:
    let w_a = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9302);
    let mut w_b = w_a.clone();
    w_b.get_mut("ftt.blocks.0.temporal.q_norm.weight")
        .unwrap()
        .data[0] += 1.0e-5;
    let ha = hash_janri_weights(&w_a, SafetensorsDtype::BF16);
    let hb = hash_janri_weights(&w_b, SafetensorsDtype::BF16);
    assert_ne!(
        ha, hb,
        "hash_janri_weights(BF16) must hash 1D tensors in lossless FP32!"
    );
    let bytes_a = w_a
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .unwrap();
    let bytes_b = w_b
        .to_safetensors_bytes(SafetensorsDtype::BF16, false)
        .unwrap();
    let delta = encode_safetensors_xor_delta_gz(&ha, &bytes_a, &bytes_b).unwrap();
    let rec_b =
        decode_safetensors_xor_delta_gz(&delta, |k| (k == ha).then_some(bytes_a.as_slice()))
            .unwrap();
    assert_eq!(rec_b, bytes_b);
}

#[test]
fn test_v2_zero_overshoot_ws_reconnect_no_deadlock_and_bf16_pf_readout_parity() {
    use janri_nn::SafetensorsDtype;
    use std::io::{Read, Write};
    use std::net::{Shutdown, TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    // 1. Sub-BF16 (`1e-5`) updates to V2 `pf(...)` 2D readout/embed/cond_gb matrices must
    //    alter `hash_janri_weights(..., BF16)` and round-trip losslessly via `ZZ16` XOR delta:
    let w0 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9411);
    for pf_name in [
        "ftt.readout.tile.weight",
        "ftt.embed.cell",
        "ftt.blocks.0.cond_gb.weight",
        "ftt.blocks.0.pre_spatial.rel_bias",
    ] {
        let mut w1 = w0.clone();
        w1.get_mut(pf_name).unwrap().data[0] += 1.0e-5;
        let h0 = hash_janri_weights(&w0, SafetensorsDtype::BF16);
        let h1 = hash_janri_weights(&w1, SafetensorsDtype::BF16);
        assert_ne!(
            h0, h1,
            "hash_janri_weights(BF16) must track sub-BF16 updates on V2 pf(...) tensor '{pf_name}'"
        );
        let b0 = w0
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let b1 = w1
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let delta = encode_safetensors_xor_delta_gz(&h0, &b0, &b1).unwrap();
        let rec = decode_safetensors_xor_delta_gz(&delta, |k| (k == h0).then_some(b0.as_slice()))
            .unwrap();
        assert_eq!(rec, b1);
    }

    // 2. Zero-overshoot (`allow_rollover_overshoot: false`, `master_participates: false`)
    //    same-instance Worker WebSocket drop mid-epoch (after prefetching all `num_games = 6`
    //    seeds into `v2_sp_seed_queue` with `num_envs = 2`) must not deadlock on reconnect
    let cache_dir = unique_arena_test_dir("v2_zero_overshoot_reconnect");
    let coord = WorkerCoordinator::bind(WorkerCoordinatorConfig {
        listen_addr: "127.0.0.1:0".to_string(),
        auth_token: Some("reconnect_v2_tok".to_string()),
        wire_bf16: true,
        master_participates: false,
        allow_rollover_overshoot: false,
        worker_sync_every: 1,
        ..WorkerCoordinatorConfig::default()
    })
    .expect("bind zero-overshoot coordinator");
    let coord_addr = coord.local_addr();

    // Spawn a local TCP proxy that forcibly severs the FIRST WebSocket connection 80ms after
    // handshake (right after initial `RequestLease` prefetches all 4-6 seeds into `v2_sp_seed_queue`!),
    // then cleanly forwards the reconnected session (`conn_idx >= 1`).
    let proxy_listener = TcpListener::bind("127.0.0.1:0").expect("bind proxy");
    let proxy_addr = proxy_listener.local_addr().unwrap();
    proxy_listener.set_nonblocking(true).unwrap();
    let proxy_stop = Arc::new(AtomicBool::new(false));
    let proxy_stop_cl = Arc::clone(&proxy_stop);
    let accepted_conns = Arc::new(AtomicUsize::new(0));
    let accepted_conns_cl = Arc::clone(&accepted_conns);

    let proxy_handle = thread::spawn(move || {
        while !proxy_stop_cl.load(Ordering::Relaxed) {
            match proxy_listener.accept() {
                Ok((cli, _)) => {
                    let conn_idx = accepted_conns_cl.fetch_add(1, Ordering::SeqCst);
                    let srv = match TcpStream::connect(coord_addr) {
                        Ok(s) => s,
                        Err(_) => continue,
                    };
                    let _ = cli.set_nodelay(true);
                    let _ = srv.set_nodelay(true);
                    let kill_first = conn_idx == 0;
                    let drop_flag = Arc::new(AtomicBool::new(false));
                    if kill_first {
                        let cli_kill = cli.try_clone().unwrap();
                        let srv_kill = srv.try_clone().unwrap();
                        let df = Arc::clone(&drop_flag);
                        thread::spawn(move || {
                            // Wait until initial weight upload + lease grant finishes, then cut TCP.
                            thread::sleep(std::time::Duration::from_millis(120));
                            df.store(true, Ordering::SeqCst);
                            let _ = cli_kill.shutdown(Shutdown::Both);
                            let _ = srv_kill.shutdown(Shutdown::Both);
                        });
                    }
                    let mut c_r = cli.try_clone().unwrap();
                    let mut s_w = srv.try_clone().unwrap();
                    let df1 = Arc::clone(&drop_flag);
                    thread::spawn(move || {
                        let mut buf = [0u8; 16384];
                        while !df1.load(Ordering::Relaxed) {
                            match c_r.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    if s_w.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        let _ = s_w.shutdown(Shutdown::Both);
                    });
                    let mut s_r = srv;
                    let mut c_w = cli;
                    let df2 = Arc::clone(&drop_flag);
                    thread::spawn(move || {
                        let mut buf = [0u8; 16384];
                        while !df2.load(Ordering::Relaxed) {
                            match s_r.read(&mut buf) {
                                Ok(0) | Err(_) => break,
                                Ok(n) => {
                                    if c_w.write_all(&buf[..n]).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                        let _ = c_w.shutdown(Shutdown::Both);
                    });
                }
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }
    });

    let w_stop = Arc::new(AtomicBool::new(false));
    let w_stop_cl = Arc::clone(&w_stop);
    let w_url = format!("ws://{proxy_addr}");
    let w_cache = cache_dir.join("w_reconnect");
    let w_handle = thread::spawn(move || {
        let _ = run_worker(WorkerClientConfig {
            connect_url: w_url,
            auth_token: Some("reconnect_v2_tok".to_string()),
            worker_name: "v2-reconnect-worker".to_string(),
            use_cuda: false,
            cuda_device: 0,
            use_bf16: true,
            num_envs: 2, // prefetches `2 * 2 = 4` seeds -> 2 in slots, 2 queued in `v2_sp_seed_queue`
            cache_dir: w_cache,
            max_sessions: None, // Persistent multi-session worker with fixed `worker_instance_id`.
            stop_flag: w_stop_cl,
        });
    });

    let v2_learner = make_tiny_ftt_v2_engine(9412);
    let sp_cfg = V2SelfPlayConfig {
        num_games: 5,
        alpha_min: 0.003,
        alpha_max: 0.003,
        fixed_alpha: None,
        temperature: 1.0,
        ruleset_mix: RulesetMixConfig::v1_tenhou_only(),
        base_seed: 777_100,
        max_concurrent_tables: 64,
    };

    let (hanchans, stats) = run_v2_self_play_compact_hanchans_distributed(
        &v2_learner,
        None,
        &sp_cfg,
        1,
        1,
        Some(&coord),
    )
    .expect("zero-overshoot distributed V2 self-play across mid-epoch TCP drop");

    assert_eq!(hanchans.len(), 5);
    assert_eq!(stats.games_completed, 5);
    assert!(
        accepted_conns.load(Ordering::SeqCst) >= 2,
        "proxy must have severed conn 0 and reconnected conn >= 1"
    );
    let mut game_ids: Vec<u64> = hanchans.iter().map(|h| h.game_id).collect();
    game_ids.sort_unstable();
    assert_eq!(game_ids, vec![777_100, 777_101, 777_102, 777_103, 777_104]);

    w_stop.store(true, Ordering::SeqCst);
    proxy_stop.store(true, Ordering::SeqCst);
    drop(coord);
    let _ = w_handle.join();
    let _ = proxy_handle.join();
    let _ = std::fs::remove_dir_all(&cache_dir);
}
