use super::*;

#[test]
fn test_clap_cli_debug_assert_and_all_subcommands() {
    // 1. Structural clap verification across all 14 subcommands & aliases.
    Cli::command().debug_assert();

    // 2. Ruleset name parser coverage.
    assert_eq!(
        parse_ruleset_name("tenhou-hanchan").unwrap(),
        RulesetConfig::tenhou_hanchan()
    );
    assert_eq!(
        parse_ruleset_name("tenhou").unwrap(),
        RulesetConfig::tenhou_hanchan()
    );
    assert_eq!(
        parse_ruleset_name("tenhou-tonpu").unwrap(),
        RulesetConfig::tenhou_tonpu()
    );
    assert_eq!(
        parse_ruleset_name("mahjong-soul").unwrap(),
        RulesetConfig::mahjong_soul_hanchan()
    );
    assert_eq!(
        parse_ruleset_name("mahjong-soul").unwrap().rank_weights,
        RankWeights::MAHJONG_SOUL
    );
    assert_eq!(
        parse_ruleset_name("mahjong-soul-tournament").unwrap(),
        RulesetConfig::mahjong_soul_tournament()
    );
    assert_eq!(
        parse_ruleset_name("majsoul").unwrap(),
        RulesetConfig::mahjong_soul_hanchan()
    );
    assert_eq!(
        parse_ruleset_name("riichi-dev-openskill").unwrap(),
        RulesetConfig::riichi_dev_openskill()
    );
    assert_eq!(
        parse_ruleset_name("riichi-dev").unwrap(),
        RulesetConfig::riichi_dev_openskill()
    );
    assert_eq!(
        parse_ruleset_name("openskill").unwrap(),
        RulesetConfig::riichi_dev_openskill()
    );
    assert_eq!(
        parse_ruleset_name("m-league").unwrap(),
        RulesetConfig::m_league()
    );
    assert_eq!(
        parse_ruleset_name("mleague").unwrap(),
        RulesetConfig::m_league()
    );
    assert!(parse_ruleset_name("unknown-rule").is_err());

    // 3. Parse every documented subcommand invocation from README.md & reproduction-guide.md
    let cases: &[&[&str]] = &[
        &[
            "janri",
            "bot",
            "--weights",
            "models/janri_v2_soup.safetensors",
            "--ruleset",
            "m-league",
            "--search-worlds",
            "48",
            "--tcp",
            "127.0.0.1:11600",
        ],
        &[
            "janri",
            "bot",
            "--weights",
            "models/janri_v2_soup.safetensors",
            "--tcp-listen",
            "127.0.0.1:11601",
        ],
        &[
            "janri",
            "riichi-dev",
            "--weights",
            "models/janri_v2_soup.safetensors",
            "--token",
            "jwt_sample",
            "--ruleset",
            "riichi-dev-openskill",
            "--validate-first",
            "--auto-reconnect",
            "--search-worlds",
            "32",
            "--search-budget-ms",
            "300",
        ],
        &[
            "janri",
            "review",
            "--weights",
            "models/janri_v2_soup.safetensors",
            "--input",
            "sample_game.mjson.gz",
            "--seat",
            "0",
            "--format",
            "html",
            "--output",
            "review_report.html",
        ],
        &[
            "janri",
            "verify-logs",
            "--dir",
            "/data/tenhou/phoenix_00a9",
            "--ruleset",
            "tenhou-hanchan",
            "--limit",
            "100000",
            "--threads",
            "4",
        ],
        &[
            "janri",
            "eval-duplicate",
            "--challenger",
            "models/janri_v2_soup.safetensors",
            "--anchor",
            "models/janri_v1_offline.safetensors",
            "--ruleset",
            "tenhou-hanchan",
            "--duplicate-seeds",
            "2500",
            "--base-seed",
            "20261211",
            "--mode",
            "1v3",
            "--num-envs",
            "256",
            "--output",
            "eval.json",
        ],
        &[
            "janri",
            "train-pack-jshards",
            "--mjson-dir",
            "/data/tenhou/phoenix_00a9",
            "--out-dir",
            "/data/tenhou/jshards",
            "--val-split-ratio",
            "0.05",
            "--chronological",
        ],
        &[
            "janri",
            "shard",
            "--mjson-dir",
            "/data/tenhou/phoenix_00a9",
            "--out-dir",
            "/data/tenhou/jshards",
        ],
        &[
            "janri",
            "train-v1-sl",
            "--jshard-dir",
            "/data/tenhou/jshards",
            "--batch-size",
            "1024",
            "--peak-lr",
            "6e-4",
            "--min-lr",
            "6e-5",
            "--weight-decay",
            "0.05",
            "--ema-decay",
            "0.9998",
            "--wait-pos-weight",
            "6.0",
            "--suit-augment",
            "--bf16",
            "--output",
            "checkpoints/v1/v1_sl.safetensors",
        ],
        &[
            "janri",
            "train-v1-mpo",
            "--jshard-dir",
            "/data/tenhou/jshards",
            "--init-weights",
            "checkpoints/v1/v1_sl.safetensors",
            "--beta-mpo",
            "4.0",
            "--lambda-shrink",
            "4e-4",
            "--output",
            "models/janri_v1_offline.safetensors",
        ],
        &[
            "janri",
            "train-v1-ppo",
            "--init-weights",
            "models/janri_v1_offline.safetensors",
            "--num-envs",
            "256",
            "--batch-size",
            "1024",
            "--lr-top-backbone",
            "1.5e-5",
            "--lr-policy",
            "1.5e-5",
            "--lr-critic",
            "1.2e-4",
            "--llrd-decay",
            "0.88",
            "--gae-lambda",
            "0.95",
            "--clip-eps",
            "0.18",
            "--beta-kl",
            "0.015",
            "--ema-decay",
            "0.999",
            "--bf16",
            "--output",
            "models/janri_v1_ppo.safetensors",
        ],
        &[
            "janri",
            "train-v2-sl",
            "--shard-dir",
            "/root/tenhou_v2_shards/train",
            "--val-shard-dir",
            "/root/tenhou_v2_shards/val",
            "--cuda",
            "--cuda-devices",
            "0,1",
            "--bf16",
            "--microbatch-kyokus",
            "16",
            "--grad-accum-per-gpu",
            "3",
            "--max-steps",
            "36000",
            "--warmup-steps",
            "1000",
            "--output",
            "/root/janri_v2_sl_ckpt/janri_v2_sl.safetensors",
        ],
        &[
            "janri",
            "train-v2-vrpo",
            "--init-weights",
            "/root/janri_v2_sl_ckpt/janri_v2_sl.safetensors",
            "--warmup-critic-epochs",
            "12",
            "--t-stable",
            "500",
            "--epochs",
            "1000",
            "--rulesets",
            "tenhou-hanchan,riichi-dev-openskill,mahjong-soul,m-league,dirichlet",
            "--ruleset-probs",
            "0.30,0.25,0.25,0.10,0.10",
            "--games-per-epoch",
            "224",
            "--actor-macro-steps",
            "4",
            "--critic-macro-steps",
            "16",
            "--microbatch-kyokus",
            "14",
            "--actor-lr",
            "1.5e-4",
            "--critic-lr",
            "2.5e-4",
            "--muon-wd",
            "0.01",
            "--lambda-kyoku",
            "0.25",
            "--gae-lambda",
            "0.95",
            "--sim-claim-rho-max",
            "4.0",
            "--critic-passes",
            "2",
            "--critic-replay-games",
            "8192",
            "--alpha-min",
            "0.0024",
            "--alpha-max",
            "0.0038",
            "--pfsp-ratio",
            "0.0",
            "--ema-decay",
            "0.990",
            "--tail-ema-decay",
            "0.997",
            "--worker-listen",
            "127.0.0.1:10100",
            "--worker-sync-every",
            "1",
            "--bf16",
            "--save-dir",
            "checkpoints/v2_vrpo",
            "--output",
            "models/janri_v2_ftt.safetensors",
        ],
        &[
            "janri",
            "soup",
            "--candidates-dir",
            "checkpoints/v2_rnad",
            "--pattern",
            "tail_*.safetensors",
            "--eval-rulesets",
            "tenhou-hanchan,riichi-dev-openskill,m-league",
            "--duplicate-seeds",
            "500",
            "--strip-oracle-critic",
            "--worker-listen",
            "127.0.0.1:7879",
            "--output",
            "models/janri_v2_soup.safetensors",
        ],
        &[
            "janri",
            "train-v1-sl",
            "--jshard-dir",
            "/data/tenhou/jshards",
            "--cuda",
            "--cuda-devices",
            "0,1",
            "--bf16",
            "--output",
            "checkpoints/v1/v1_sl.safetensors",
        ],
        &[
            "janri",
            "worker",
            "--connect",
            "wss://worker-coord.example.com/ws",
            "--worker-token",
            "tok_123",
            "--cuda",
            "--cuda-device",
            "1",
            "--bf16",
            "--num-envs",
            "256",
            "--cache-dir",
            ".janri_worker_cache",
        ],
        &[
            "janri",
            "init-weights",
            "--generation",
            "v2",
            "--tiny-smoke",
            "--seed",
            "42",
            "--bf16",
            "--output",
            "tmp.safetensors",
        ],
        &["janri", "bench", "--games", "10", "--threads", "2"],
    ];

    for argv in cases {
        Cli::try_parse_from(*argv)
            .unwrap_or_else(|e| panic!("failed parsing CLI case {argv:?}: {e}"));
    }
}

#[test]
fn test_janri_board_http_incremental_streaming_and_static_export() {
    use crate::board::{
        DiscoveredRunInfo, IncrementalMetricsPayload, export_multi_run_static_html,
        serve_board_on_listener,
    };
    use janri_train::{TelemetryLogger, TelemetryRecord};
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, Ordering};

    let tmp = std::env::temp_dir().join(format!("janri_board_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let run_dir = tmp.join("v2_rnad");
    let mut logger = TelemetryLogger::new(&run_dir, "v2_rnad", "train-v2-rnad", 10).unwrap();
    logger
        .log(
            TelemetryRecord::Train {
                step: 10,
                epoch: Some(1),
                total_target: Some(10),
                elapsed_sec: 1.5,
                eta_sec: Some(13.5),
                lr: 1.5e-5,
                throughput: 42.0,
                total_games: Some(64),
                policy_loss: 0.42,
                value_loss: 0.08,
                oracle_value_loss: Some(0.05),
                table_value_loss: Some(0.07),
                hl_gauss_loss: Some(3.10),
                aux_or_adv_loss: None,
                kl_div: Some(0.011),
                policy_entropy: Some(0.75),
                clip_fraction: Some(0.06),
                grad_norm: 0.31,
                critic_grad_norm: None,
                top1_acc: None,
                val_policy_loss: None,
                learner_elo: Some(1512.0),
                in_warmup: false,
            },
            1,
        )
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = Arc::clone(&stop);
    let tmp_bg = tmp.clone();
    let server_th = std::thread::spawn(move || {
        serve_board_on_listener(listener, &tmp_bg, Some(stop_bg)).unwrap();
    });

    let http_get = |target: &str| -> String {
        let mut s = TcpStream::connect(addr).unwrap();
        write!(
            s,
            "GET {target} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut resp = String::new();
        s.read_to_string(&mut resp).unwrap();
        let (_, body) = resp.split_once("\r\n\r\n").expect("valid HTTP response");
        body.to_string()
    };

    // 1. Index HTML
    let index_body = http_get("/");
    assert!(index_body.contains("Janri Board"));
    assert!(index_body.contains("__JANRI_LIVE_SERVER__ = true"));

    // 2. `/api/runs` discovery
    let runs_body = http_get("/api/runs");
    let runs: Vec<DiscoveredRunInfo> = serde_json::from_str(&runs_body).unwrap();
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].id, "v2_rnad");

    // 3. `/api/metrics` initial fetch (`Meta` + `Train` = 2 complete JSONL lines)
    let m1_body = http_get("/api/metrics?run=v2_rnad&offset=0");
    let m1: IncrementalMetricsPayload = serde_json::from_str(&m1_body).unwrap();
    assert_eq!(m1.lines.len(), 2);
    assert!(m1.next_offset > 0);

    // 4. Simulate a concurrent mid-flush partial line (no trailing `\n` yet) — must not be returned
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(run_dir.join("metrics.jsonl"))
            .unwrap();
        f.write_all(b"{\"kind\":\"event\",\"step\":20").unwrap();
        f.flush().unwrap();
    }
    let m_partial: IncrementalMetricsPayload = serde_json::from_str(&http_get(&format!(
        "/api/metrics?run=v2_rnad&offset={}",
        m1.next_offset
    )))
    .unwrap();
    assert!(m_partial.lines.is_empty());
    assert_eq!(m_partial.next_offset, m1.next_offset);

    // Complete the trailing line and verify exact incremental pickup.
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(run_dir.join("metrics.jsonl"))
            .unwrap();
        f.write_all(
                b",\"epoch\":2,\"elapsed_sec\":3.0,\"event_type\":\"magnet_accept\",\"label\":\"ok\"}\n",
            )
            .unwrap();
        f.flush().unwrap();
    }
    let m2: IncrementalMetricsPayload = serde_json::from_str(&http_get(&format!(
        "/api/metrics?run=v2_rnad&offset={}",
        m1.next_offset
    )))
    .unwrap();
    assert_eq!(m2.lines.len(), 1);
    assert!(m2.lines[0].contains("magnet_accept"));

    // 5. Static multi-run bundle export
    let static_out = tmp.join("all_runs_bundle.html");
    let bundled = export_multi_run_static_html(&tmp, &static_out).unwrap();
    assert_eq!(bundled, 1);
    assert!(static_out.is_file());

    stop.store(true, Ordering::Relaxed);
    server_th.join().unwrap();
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_worker_stack_size_and_requested_threads_wiring() {
    assert_eq!(WORKER_STACK_SIZE_BYTES, 16 * 1024 * 1024);

    let cli_default = Cli::try_parse_from([
        "janri",
        "eval-duplicate",
        "--challenger",
        "c.safetensors",
        "--anchor",
        "a.safetensors",
    ])
    .unwrap();
    assert_eq!(cli_default.command.requested_threads(), None);

    let cli_explicit = Cli::try_parse_from([
        "janri",
        "eval-duplicate",
        "--challenger",
        "c.safetensors",
        "--anchor",
        "a.safetensors",
        "--threads",
        "12",
    ])
    .unwrap();
    assert_eq!(cli_explicit.command.requested_threads(), Some(12));
}

#[test]
fn test_v2_ftt_auto_routing_across_bot_riichi_dev_review_bench_and_crossgen_eval() {
    let tmp = unique_cli_test_dir("v2_ftt_autoroute");
    let v1_path = tmp.join("v1_smoke.safetensors");
    let v2_path = tmp.join("v2_ftt_smoke.safetensors");
    make_tiny_test_weights(71)
        .save_safetensors(&v1_path, SafetensorsDtype::F32, false)
        .unwrap();

    // 1) `LiveMjaiSession` (`janri bot`) driving a `ModelGeneration::V2` (`684`-action FTT + `RingHistory`) engine:
    //    Verify atomic V2 `Riichi*` (`families 4..=7`) -> two-step `mjai` `Reach` + echoed `Reach` -> cached `Dahai`.
    let mut w_v2_reach = make_tiny_v2_ftt_weights(88).strip_oracle_critic();
    let tb = w_v2_reach
        .get_mut("ftt.readout.tile.bias")
        .expect("ftt.readout.tile.bias exists");
    // Bias families 4..=7 (`RiichiTedashi..RiichiTsumogiriRed`) high so V2 selects atomic Riichi when legal.
    for slot in &mut tb.data[4..=7] {
        *slot = 25.0;
    }
    w_v2_reach
        .save_safetensors(&v2_path, SafetensorsDtype::F32, true)
        .unwrap();
    let eng_v2 = InferenceEngine::load_safetensors(&v2_path, false, false).unwrap();
    assert_eq!(eng_v2.generation(), ModelGeneration::V2);

    let mut sess = LiveMjaiSession::new(
        1,
        RulesetConfig::tenhou_hanchan(),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        None,
    );
    let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
    let hero_reach_hand = [
        "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "2p", "3p", "E", "E",
    ]
    .map(str::to_string);
    sess.ingest_event(&MjaiEvent::StartKyoku {
        bakaze: "E".into(),
        kyoku: 1,
        honba: 0,
        kyotaku: 0,
        oya: 0,
        dora_marker: "9m".into(),
        scores: Some([25_000; 4]),
        tehais: [
            unknown_hand.clone(),
            hero_reach_hand,
            unknown_hand.clone(),
            unknown_hand.clone(),
        ],
    })
    .unwrap();
    sess.ingest_event(&MjaiEvent::Tsumo {
        actor: 0,
        pai: "?".into(),
    })
    .unwrap();
    assert_eq!(sess.decide_response(&eng_v2).unwrap(), MjaiEvent::None);
    sess.ingest_event(&MjaiEvent::Dahai {
        actor: 0,
        pai: "N".into(),
        tsumogiri: true,
    })
    .unwrap();
    assert_eq!(sess.decide_response(&eng_v2).unwrap(), MjaiEvent::None);

    sess.ingest_event(&MjaiEvent::Tsumo {
        actor: 1,
        pai: "9p".into(),
    })
    .unwrap();
    let r1 = sess.decide_response(&eng_v2).unwrap();
    assert_eq!(r1, MjaiEvent::Reach { actor: 1 });

    sess.ingest_event(&MjaiEvent::Reach { actor: 1 }).unwrap();
    let r2 = sess.decide_response(&eng_v2).unwrap();
    match r2 {
        MjaiEvent::Dahai {
            actor: 1,
            ref pai,
            tsumogiri,
        } => {
            assert_eq!(pai, "9p");
            assert!(tsumogiri);
        }
        other => panic!("expected cached V2 atomic Riichi Dahai('9p'), got {other:?}"),
    }

    // 2) `riichi.dev` zero-forfeit fallback on `ModelGeneration::V2` (`V2RingHistory::probe` custom mask)
    let allowed_subset = vec![
        json!({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": false}),
        json!({"type": "dahai", "actor": 1, "pai": "2p", "tsumogiri": false}),
    ];
    let cand_missing = MjaiEvent::Dahai {
        actor: 1,
        pai: "1m".into(),
        tsumogiri: false,
    };
    let fb = build_riichi_dev_response_json(
        &cand_missing,
        "req_v2_fb",
        Some(&allowed_subset),
        None,
        &sess,
        &eng_v2,
    )
    .unwrap();
    assert_eq!(fb["request_id"], "req_v2_fb");
    assert!(fb["pai"] == "E" || fb["pai"] == "2p");

    // 3) Cross-generation `eval-duplicate` CLI (`V2` challenger vs `V1` anchor)
    let dup_out = tmp.join("crossgen_dup.json");
    execute_cli(
        Cli::try_parse_from([
            "janri",
            "eval-duplicate",
            "--challenger",
            v2_path.to_str().unwrap(),
            "--anchor",
            v1_path.to_str().unwrap(),
            "--duplicate-seeds",
            "1",
            "--output",
            dup_out.to_str().unwrap(),
        ])
        .unwrap(),
    )
    .unwrap();
    assert!(dup_out.is_file());

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_cli_flag_guards_ruleset_probs_and_eval_wall_sets() {
    let mix = janri_arena::RulesetMixConfig::v2_multi_ruleset();
    assert!(!mix.is_sanma);
    assert!((mix.tenhou_prob - 0.30).abs() < 1e-6);
    assert!((mix.tonpu_prob - 0.00).abs() < 1e-6);
    assert!((mix.openskill_prob - 0.20).abs() < 1e-6);
    assert!((mix.majsoul_prob - 0.20).abs() < 1e-6);
    assert!((mix.m_league_prob - 0.20).abs() < 1e-6);
    assert!((mix.dirichlet_prob - 0.10).abs() < 1e-6);
    let sum = mix.tenhou_prob
        + mix.tonpu_prob
        + mix.openskill_prob
        + mix.majsoul_prob
        + mix.m_league_prob
        + mix.dirichlet_prob;
    assert!((sum - 1.0).abs() < 1e-6);

    let (rulesets, overrides) = cmd_train_eval::parse_eval_rulesets_with_wall_sets(
        "tenhou-hanchan:2500,riichi-dev-openskill:1000,m-league:500,mahjong-soul",
        false,
    )
    .unwrap();
    let labels: Vec<&str> = rulesets.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        labels,
        vec![
            "tenhou-hanchan",
            "riichi-dev-openskill",
            "m-league",
            "mahjong-soul"
        ]
    );
    assert_eq!(overrides, vec![Some(2500), Some(1000), Some(500), None]);

    assert!(cmd_train_eval::parse_eval_rulesets_with_wall_sets("tenhou-hanchan:0", false).is_err());
    assert!(
        cmd_train_eval::parse_eval_rulesets_with_wall_sets("tenhou-sanma-hanchan:500", false)
            .is_err()
    );
    assert!(cmd_train_eval::parse_eval_rulesets_with_wall_sets(" , ", false).is_err());

    let cli = Cli::try_parse_from([
        "janri",
        "train-v2-vrpo",
        "--output",
        "out.safetensors",
        "--eval-rulesets",
        "tenhou-hanchan:2500,riichi-dev-openskill:1000",
        "--verify-epoch-state-locks",
    ])
    .unwrap();
    match cli.command {
        Commands::TrainV2Vrpo(a) => {
            assert_eq!(
                a.eval_rulesets.as_deref(),
                Some("tenhou-hanchan:2500,riichi-dev-openskill:1000")
            );
            assert!(a.verify_epoch_state_locks);
        }
        _ => panic!("expected TrainV2Vrpo"),
    }

    // Legacy conflicting aliases `--kyoku-bootstrap-mix` & `--critic-replay-kyokus` must be rejected,
    // while documented `train-v2-vrpo` flags parse cleanly.
    assert!(
        Cli::try_parse_from([
            "janri",
            "train-v2-vrpo",
            "--kyoku-bootstrap-mix",
            "0.70",
            "--output",
            "out.safetensors",
        ])
        .is_err(),
        "--kyoku-bootstrap-mix alias must be removed to prevent semantic inversion!"
    );
    assert!(
        Cli::try_parse_from([
            "janri",
            "train-v2-vrpo",
            "--critic-replay-kyokus",
            "16384",
            "--output",
            "out.safetensors",
        ])
        .is_err(),
        "--critic-replay-kyokus alias must be removed to prevent 2x unit confusion!"
    );
    let parsed_vrpo = Cli::try_parse_from([
        "janri",
        "train-v2-vrpo",
        "--init-weights",
        "models/janri_v2_sl.safetensors",
        "--cuda",
        "--cuda-devices",
        "0,1",
        "--bf16",
        "--warmup-critic-epochs",
        "12",
        "--epochs",
        "1000",
        "--t-stable",
        "500",
        "--games-per-epoch",
        "224",
        "--actor-macro-steps",
        "4",
        "--critic-macro-steps",
        "16",
        "--microbatch-kyokus",
        "14",
        "--ppo-epochs",
        "1",
        "--actor-lr",
        "1.5e-4",
        "--critic-lr",
        "2.5e-4",
        "--muon-wd",
        "0.01",
        "--alpha-min",
        "0.0024",
        "--alpha-max",
        "0.0038",
        "--lambda-kyoku",
        "0.25",
        "--gae-lambda",
        "0.95",
        "--critic-replay-games",
        "8192",
        "--ema-decay",
        "0.990",
        "--tail-ema-decay",
        "0.997",
        "--output",
        "models/janri_v2_rl_raw.safetensors",
    ])
    .expect("documented reproduction-guide train-v2-vrpo command must parse cleanly");
    if let Commands::TrainV2Vrpo(a) = parsed_vrpo.command {
        assert_eq!(a.ppo_epochs, 1);
        assert_eq!(a.lambda_kyoku, 0.25);
        assert_eq!(a.critic_replay_games, 8_192);
    } else {
        panic!("expected Commands::TrainV2Vrpo");
    }

    // `--omniscient-oracle` exists only on `janri review` (rejected on `bot` / `riichi-dev`).
    assert!(Cli::try_parse_from(["janri", "bot", "--omniscient-oracle"]).is_err());
    assert!(Cli::try_parse_from(["janri", "riichi-dev", "--omniscient-oracle"]).is_err());
    assert!(
        Cli::try_parse_from([
            "janri",
            "review",
            "--input",
            "demo.mjson",
            "--omniscient-oracle"
        ])
        .is_ok()
    );
}
