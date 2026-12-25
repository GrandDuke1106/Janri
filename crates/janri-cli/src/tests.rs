    use super::*;
    use std::path::PathBuf;
    use crate::cli_args::parse_ruleset_mix;
    use janri_shanten::Tile34;
    use crate::bot::{LiveMjaiSession, handle_mjai_json_line, serve_mjai_stream};
    use crate::review::{
        BlunderSeverity, DetectedLogFormat, ReviewFormat, convert_log_to_mjai_events,
        decode_tenhou_16bit_meld, evaluate_game_review, read_log_file_text, render_review_report,
    };
    use crate::riichi_dev::{
        MatchLogRecord, RiichiDevConfig, build_riichi_dev_response_json, compute_hero_final_rank,
        decode_jwt_identity, decode_observation_events, run_riichi_dev_daemon,
    };
    use base64::Engine as _;
    use base64::engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD};
    use clap::CommandFactory;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use janri_core::{DecisionPhase, MjaiEvent, RankWeights};
    use serde_json::{Value, json};
    use std::io::{BufReader, BufWriter, Write};
    use std::net::TcpListener;
    use std::thread;
    use tungstenite::Message;
    use tungstenite::handshake::server::{Request as HsRequest, Response as HsResponse};

    fn unique_cli_test_dir(tag: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("janri_cli_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_tiny_test_weights(seed: u64) -> JanriWeights {
        JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed)
    }

    fn make_tiny_v2_ftt_weights(seed: u64) -> JanriWeights {
        JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed)
    }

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

        // 3. Parse every documented subcommand invocation from README.md & reproduction-guide.md!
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
    fn test_live_mjai_session_partial_info_two_step_reach_and_multi_kan_select() {
        // Part A: Partial-information `"?"` live stream + two-step `Reach -> ReachDiscard`!
        let mut w_reach = make_tiny_test_weights(101);
        if let Some(sp) = w_reach.get_mut("policy.special_fc2.bias") {
            sp.data[0] = 25.0; // Strongly prefer `37: Action::REACH` when legal!
        }
        let eng_reach = InferenceEngine::new_pure_cpu(w_reach);

        let mut session = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );

        // `start_game` dynamically sets `hero_seat = 1`!
        session
            .ingest_event(&MjaiEvent::StartGame {
                names: vec!["Opp0".into(), "Hero1".into(), "Opp2".into(), "Opp3".into()],
                id: Some(1),
                kyoku_first: None,
                aka_flag: Some(true),
            })
            .unwrap();
        assert_eq!(session.hero_seat, 1);
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // `start_kyoku`: Opponents 0, 2, 3 have all `"?"` hidden hands; Hero (seat 1) holds a tenpai
        // hand `123m 456p 789s 23p 11z` (waiting on `1p/4p` once any extra drawn tile is cut).
        let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
        let hero_reach_hand = [
            "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "2p", "3p", "E", "E",
        ]
        .map(str::to_string);
        session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "9m".into(),
                scores: Some([25_000, 25_000, 25_000, 25_000]),
                tehais: [
                    unknown_hand.clone(),
                    hero_reach_hand,
                    unknown_hand.clone(),
                    unknown_hand.clone(),
                ],
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Opponent 0 draws `"?"` and discards `"N"` (Hero cannot claim `"N"` -> must emit `None`, NOT premature discard!).
        session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 0,
                pai: "?".into(),
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );
        session
            .ingest_event(&MjaiEvent::Dahai {
                actor: 0,
                pai: "N".into(),
                tsumogiri: true,
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Hero (seat 1) draws `"9p"` (non-winning tile; discarding `"9p"` preserves `1p/4p` tenpai!).
        session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 1,
                pai: "9p".into(),
            })
            .unwrap();
        let step1_ev = session.decide_response(&eng_reach).unwrap();
        assert_eq!(
            step1_ev,
            MjaiEvent::Reach { actor: 1 },
            "Step 1 of Riichi must emit {{\"type\":\"reach\",\"actor\":1}}"
        );

        // Server echoes `{"type":"reach","actor":1}` back to request the Reach declaration discard!
        session
            .ingest_event(&MjaiEvent::Reach { actor: 1 })
            .unwrap();
        assert_eq!(
            session.kyoku.as_ref().unwrap().phase,
            DecisionPhase::ReachDiscard { actor: 1 }
        );
        let step2_ev = session.decide_response(&eng_reach).unwrap();
        match step2_ev {
            MjaiEvent::Dahai {
                actor: 1,
                ref pai,
                tsumogiri,
            } => {
                assert_eq!(
                    pai, "9p",
                    "only discarding 9p preserves 1p/4p tenpai on 123m 456p 789s 23p EE + 9p!"
                );
                assert!(tsumogiri);
            }
            other => panic!("expected ReachDiscard Dahai from seat 1, got {other:?}"),
        }

        // Server echoes `Dahai` + `ReachAccepted`, and Opponent 2 `"?"` Chis from Opponent 1!
        session.ingest_event(&step2_ev).unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );
        session
            .ingest_event(&MjaiEvent::ReachAccepted {
                actor: 1,
                deltas: Some([0, -1000, 0, 0]),
                scores: Some([25_000, 24_000, 25_000, 25_000]),
            })
            .unwrap();
        assert_eq!(session.tracked_scores, [25_000, 24_000, 25_000, 25_000]);
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        session
            .ingest_event(&MjaiEvent::Chi {
                actor: 2,
                target: 1,
                pai: "9p".into(),
                consumed: ["7p".into(), "8p".into()],
            })
            .unwrap();
        assert_eq!(
            session.decide_response(&eng_reach).unwrap(),
            MjaiEvent::None
        );

        // Part B: Two-Step `Kan -> KanSelect` internal micro-state resolution (`>= 2` Ankan quads)!
        let mut w_kan = make_tiny_test_weights(202);
        if let Some(sp) = w_kan.get_mut("policy.special_fc2.bias") {
            sp.data[5] = 30.0; // `37 + 5 = 42` (`Action::KAN`) strongly preferred!
        }
        let eng_kan = InferenceEngine::new_pure_cpu(w_kan);

        let mut kan_session = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        let hero_multi_kan_hand = [
            "2m", "2m", "2m", "2m", "7p", "7p", "7p", "7p", "4s", "5s", "6s", "E", "E",
        ]
        .map(str::to_string);
        kan_session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "1s".into(),
                scores: Some([25_000; 4]),
                tehais: [
                    hero_multi_kan_hand,
                    unknown_hand.clone(),
                    unknown_hand.clone(),
                    unknown_hand,
                ],
            })
            .unwrap();
        kan_session
            .ingest_event(&MjaiEvent::Tsumo {
                actor: 0,
                pai: "3s".into(),
            })
            .unwrap();
        assert_eq!(
            kan_session
                .kyoku
                .as_ref()
                .unwrap()
                .kan_candidates_mask(0)
                .count_ones(),
            2
        );

        // A single `decide_response` call MUST chain `SelfTurn (Action::KAN)` -> `KanSelect`
        // and emit a single `MjaiEvent::Ankan`!
        let kan_resp = kan_session.decide_response(&eng_kan).unwrap();
        match &kan_resp {
            MjaiEvent::Ankan { actor: 0, consumed } => {
                assert!(
                    consumed == &["2m", "2m", "2m", "2m"] || consumed == &["7p", "7p", "7p", "7p"],
                    "unexpected Ankan consumed quad: {consumed:?}"
                );
            }
            other => panic!("expected single resolved MjaiEvent::Ankan, got {other:?}"),
        }

        // Echoed `Ankan` + `Dora` MUST yield `MjaiEvent::None` until Rinshan `Tsumo` arrives!
        kan_session.ingest_event(&kan_resp).unwrap();
        assert_eq!(
            kan_session.decide_response(&eng_kan).unwrap(),
            MjaiEvent::None
        );
        kan_session
            .ingest_event(&MjaiEvent::Dora {
                dora_marker: "2s".into(),
            })
            .unwrap();
        assert_eq!(
            kan_session.decide_response(&eng_kan).unwrap(),
            MjaiEvent::None
        );

        // Also test `mjsonp` `hello -> join` + `serve_mjai_stream` over a local TCP socket!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_thread = thread::spawn(move || {
            let (stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut writer = BufWriter::new(stream);
            writeln!(
                writer,
                r#"{{"type":"hello","protocol":"mjsonp","protocol_version":3}}"#
            )
            .unwrap();
            writer.flush().unwrap();
            let mut line = String::new();
            std::io::BufRead::read_line(&mut reader, &mut line).unwrap();
            let v: Value = serde_json::from_str(line.trim()).unwrap();
            assert_eq!(v["type"], "join");
            assert_eq!(v["name"], "JanriUnit");
        });

        let client_stream = std::net::TcpStream::connect(addr).unwrap();
        let reader = BufReader::new(client_stream.try_clone().unwrap());
        let writer = BufWriter::new(client_stream);
        let mut tcp_sess = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        let lines = serve_mjai_stream(
            reader,
            writer,
            &mut tcp_sess,
            &eng_reach,
            "JanriUnit",
            "default",
        )
        .unwrap();
        assert_eq!(lines, 1);
        server_thread.join().unwrap();

        let hello_plain = handle_mjai_json_line(
            &mut tcp_sess,
            &eng_reach,
            r#"{"type":"hello"}"#,
            "Janri",
            "default",
        )
        .unwrap()
        .unwrap();
        assert_eq!(hello_plain, r#"{"type":"none"}"#);
    }

    #[test]
    fn test_riichi_dev_jwt_observation_alignment_and_zero_forfeit() {
        // 1. JWT Base64Url identity decoding
        let header_b64 = URL_SAFE_NO_PAD.encode(r#"{"alg":"HS256","typ":"JWT"}"#);
        let payload1_b64 =
            URL_SAFE_NO_PAD.encode(r#"{"bot_id":"janri-alpha-01","bot_name":"JanriV2"}"#);
        let jwt1 = format!("{header_b64}.{payload1_b64}.sig_bytes");
        let id1 = decode_jwt_identity(&jwt1);
        assert_eq!(id1.bot_id, "janri-alpha-01");
        assert_eq!(id1.name, "JanriV2");

        let payload2_b64 = URL_SAFE_NO_PAD.encode(r#"{"sub":"uuid_9988","name":"MyJanri"}"#);
        let id2 = decode_jwt_identity(&format!("Bearer {header_b64}.{payload2_b64}.sig"));
        assert_eq!(id2.bot_id, "uuid_9988");
        assert_eq!(id2.name, "MyJanri");

        let fallback_id = decode_jwt_identity("opaque_api_token_without_dots");
        assert!(fallback_id.bot_id.starts_with("bot_"));
        assert_eq!(fallback_id.name, "janri");

        // 2. Base64 `observation` decoding (`{"player_id": 1, "events": [...]}` with mixed string & object items)
        let obs_payload = json!({
            "player_id": 1,
            "events": [
                r#"{"type":"start_game","id":1,"names":["A","B","C","D"]}"#,
                {
                    "type": "tsumo",
                    "actor": 1,
                    "pai": "5mr"
                }
            ]
        });
        let obs_b64 = STANDARD.encode(serde_json::to_string(&obs_payload).unwrap());
        let (pid, evs) = decode_observation_events(&obs_b64).unwrap();
        assert_eq!(pid, Some(1));
        assert_eq!(evs.len(), 2);
        assert!(matches!(evs[0], MjaiEvent::StartGame { id: Some(1), .. }));
        assert!(matches!(evs[1], MjaiEvent::Tsumo { actor: 1, .. }));

        // 3. Single-layer `"request_id"` injection & `possible_actions` zero-forfeit alignment
        let eng = InferenceEngine::new_pure_cpu(make_tiny_test_weights(303));
        let mut session = LiveMjaiSession::new(
            1,
            RulesetConfig::riichi_dev_openskill(),
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );
        let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
        let hero_hand = [
            "1m", "2m", "3m", "5p", "5pr", "6p", "7p", "2s", "3s", "4s", "E", "E", "S",
        ]
        .map(str::to_string);
        session
            .ingest_event(&MjaiEvent::StartKyoku {
                bakaze: "E".into(),
                kyoku: 1,
                honba: 0,
                kyotaku: 0,
                oya: 0,
                dora_marker: "1s".into(),
                scores: Some([25_000; 4]),
                tehais: [
                    unknown_hand.clone(),
                    hero_hand,
                    unknown_hand.clone(),
                    unknown_hand,
                ],
            })
            .unwrap();

        // 3a. `tsumogiri` boolean auto-alignment on `"dahai"` + single-layer top-level `"request_id"` check!
        let cand_dahai = MjaiEvent::Dahai {
            actor: 1,
            pai: "S".into(),
            tsumogiri: false, // Local candidate says false, server's `possible_actions` requires true!
        };
        let allowed_dahai = vec![json!({
            "type": "dahai",
            "actor": 1,
            "pai": "S",
            "tsumogiri": true
        })];
        let aligned_dahai = build_riichi_dev_response_json(
            &cand_dahai,
            "req_tsumo_align_01",
            Some(&allowed_dahai),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(aligned_dahai["type"], "dahai");
        assert_eq!(aligned_dahai["pai"], "S");
        assert_eq!(aligned_dahai["tsumogiri"], true);
        assert_eq!(aligned_dahai["request_id"], "req_tsumo_align_01");
        assert!(aligned_dahai.get("action").is_none());
        assert!(aligned_dahai.get("data").is_none());

        // 3b. `consumed` aka & ordering alignment on `"pon"`!
        let cand_pon = MjaiEvent::Pon {
            actor: 1,
            target: 0,
            pai: "5p".into(),
            consumed: ["5pr".into(), "5p".into()],
        };
        let allowed_pon = vec![
            json!({"type": "none"}),
            json!({
                "type": "pon",
                "actor": 1,
                "target": 0,
                "pai": "5p",
                "consumed": ["5p", "5pr"]
            }),
        ];
        let aligned_pon = build_riichi_dev_response_json(
            &cand_pon,
            "req_pon_aka_02",
            Some(&allowed_pon),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(aligned_pon["type"], "pon");
        assert_eq!(aligned_pon["consumed"], json!(["5p", "5pr"]));
        assert_eq!(aligned_pon["request_id"], "req_pon_aka_02");

        // 3c. Zero-forfeit neural fallback when primary candidate (`Cut 1m`) is absent from `possible_actions`!
        let cand_missing = MjaiEvent::Dahai {
            actor: 1,
            pai: "1m".into(),
            tsumogiri: false,
        };
        let allowed_subset = vec![
            json!({"type": "dahai", "actor": 1, "pai": "E", "tsumogiri": false}),
            json!({"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": true}),
        ];
        let fallback_resp = build_riichi_dev_response_json(
            &cand_missing,
            "req_fallback_03",
            Some(&allowed_subset),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(fallback_resp["request_id"], "req_fallback_03");
        assert_eq!(fallback_resp["type"], "dahai");
        assert!(
            fallback_resp["pai"] == "E" || fallback_resp["pai"] == "S",
            "fallback MUST select strictly from possible_actions: {fallback_resp}"
        );

        // 4. Tie-breaking rank helper check (`0 < 1 < 2 < 3`)
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 0),
            1
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 1),
            2
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 2),
            3
        );
        assert_eq!(
            compute_hero_final_rank([30_000, 30_000, 20_000, 20_000], 3),
            4
        );
    }

    #[test]
    fn test_riichi_dev_mock_websocket_validate_to_ranked_end_to_end() {
        let tmp = unique_cli_test_dir("riichi_dev_ws");
        let state_dir = tmp.join("state");
        let matches_log = tmp.join("matches.jsonl");

        let header = URL_SAFE_NO_PAD.encode(r#"{"alg":"HS256","typ":"JWT"}"#);
        let payload = URL_SAFE_NO_PAD.encode(r#"{"bot_id":"bot_e2e_77","name":"JanriDaemon"}"#);
        let jwt = format!("{header}.{payload}.signature");
        let expected_auth = format!("Bearer {jwt}");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();

        let server_handle = thread::spawn(move || {
            let unknown_hand: [String; 13] = std::array::from_fn(|_| "?".to_string());
            let hero_hand = [
                "1m", "2m", "3m", "4p", "5p", "6p", "7s", "8s", "9s", "1s", "2s", "E", "S",
            ];

            // --- Connection 1: `/ws/validate` ---
            let (stream1, _) = listener.accept().unwrap();
            let mut path1 = String::new();
            let mut auth1 = String::new();
            let mut ws1 = tungstenite::accept_hdr(stream1, |req: &HsRequest, resp: HsResponse| {
                path1 = req.uri().path().to_string();
                auth1 = req
                    .headers()
                    .get("Authorization")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                Ok(resp)
            })
            .unwrap();
            assert_eq!(path1, "/ws/validate");
            assert_eq!(auth1, expected_auth);

            ws1.send(Message::Text(
                json!({
                    "type": "start_game",
                    "id": 2,
                    "names": ["Bot0", "Bot1", "JanriDaemon", "Bot3"]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let val_obs = json!({
                "player_id": 2,
                "events": [
                    json!({
                        "type": "start_kyoku",
                        "bakaze": "E",
                        "kyoku": 1,
                        "honba": 0,
                        "kyotaku": 0,
                        "oya": 2,
                        "dora_marker": "1m",
                        "scores": [25000, 25000, 25000, 25000],
                        "tehais": [unknown_hand, unknown_hand, hero_hand, unknown_hand]
                    }).to_string(),
                    {
                        "type": "tsumo",
                        "actor": 2,
                        "pai": "W"
                    }
                ]
            });
            let val_possible = vec![
                json!({"type": "dahai", "actor": 2, "pai": "E", "tsumogiri": false}),
                json!({"type": "dahai", "actor": 2, "pai": "W", "tsumogiri": true}),
            ];
            ws1.send(Message::Text(
                json!({
                    "type": "request_action",
                    "request_id": "val_req_001",
                    "observation": STANDARD.encode(val_obs.to_string()),
                    "possible_actions": val_possible,
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let msg1 = ws1.read().unwrap();
            let Message::Text(txt1) = msg1 else {
                panic!("expected Text response in ws/validate, got {msg1:?}");
            };
            let parsed1: Value = serde_json::from_str(txt1.as_ref()).unwrap();
            assert_eq!(parsed1["request_id"], "val_req_001");
            assert_eq!(parsed1["type"], "dahai");
            assert_eq!(parsed1["actor"], 2);
            assert!(parsed1["pai"] == "E" || parsed1["pai"] == "W");

            ws1.send(Message::Text(
                json!({"type": "action_ack", "request_id": "val_req_001", "status": "accepted"})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            ws1.send(Message::Text(
                json!({"type": "validation_result", "passed": true})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            let _ = ws1.read();

            // --- Connection 2: `/ws/ranked` ---
            let (stream2, _) = listener.accept().unwrap();
            let mut path2 = String::new();
            let mut auth2 = String::new();
            let mut ws2 = tungstenite::accept_hdr(stream2, |req: &HsRequest, resp: HsResponse| {
                path2 = req.uri().path().to_string();
                auth2 = req
                    .headers()
                    .get("Authorization")
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_string();
                Ok(resp)
            })
            .unwrap();
            assert_eq!(path2, "/ws/ranked");
            assert_eq!(auth2, expected_auth);

            ws2.send(Message::Text(
                json!({
                    "type": "start_game",
                    "id": 1,
                    "names": ["Alpha", "JanriDaemon", "Gamma", "Delta"]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let rank_obs = json!({
                "player_id": 1,
                "events": [
                    {
                        "type": "start_kyoku",
                        "bakaze": "E",
                        "kyoku": 2,
                        "honba": 0,
                        "kyotaku": 0,
                        "oya": 1,
                        "dora_marker": "5mr",
                        "scores": [25000, 25000, 25000, 25000],
                        "tehais": [unknown_hand, hero_hand, unknown_hand, unknown_hand]
                    },
                    {
                        "type": "tsumo",
                        "actor": 1,
                        "pai": "C"
                    }
                ]
            });
            ws2.send(Message::Text(
                json!({
                    "type": "request_action",
                    "request_id": "rank_req_101",
                    "observation": STANDARD.encode(rank_obs.to_string()),
                    "possible_actions": [
                        {"type": "dahai", "actor": 1, "pai": "C", "tsumogiri": true},
                        {"type": "dahai", "actor": 1, "pai": "S", "tsumogiri": false}
                    ]
                })
                .to_string()
                .into(),
            ))
            .unwrap();

            let msg2 = ws2.read().unwrap();
            let Message::Text(txt2) = msg2 else {
                panic!("expected Text response in ws/ranked, got {msg2:?}");
            };
            let parsed2: Value = serde_json::from_str(txt2.as_ref()).unwrap();
            assert_eq!(parsed2["request_id"], "rank_req_101");
            assert_eq!(parsed2["type"], "dahai");
            assert_eq!(parsed2["actor"], 1);

            ws2.send(Message::Text(
                json!({"type": "action_ack", "request_id": "rank_req_101", "status": "accepted"})
                    .to_string()
                    .into(),
            ))
            .unwrap();
            // Tied top score `[31400, 31400, 19600, 17600]`: Seat 0 gets Rank 1, Seat 1 (Hero) MUST get Rank 2!
            ws2.send(Message::Text(
                json!({
                    "type": "end_game",
                    "scores": [31400, 31400, 19600, 17600],
                    "deltas": [15.2, 5.1, -6.3, -14.0]
                })
                .to_string()
                .into(),
            ))
            .unwrap();
            let _ = ws2.read();
        });

        let eng = Arc::new(InferenceEngine::new_pure_cpu(make_tiny_test_weights(404)));
        let cfg = RiichiDevConfig {
            token: jwt,
            rules: RulesetConfig::riichi_dev_openskill(),
            explicit_ruleset_override: false,
            endpoint_override: Some(format!("ws://127.0.0.1:{port}")),
            validate_first: true,
            validate_only: false,
            auto_reconnect: true,
            state_dir: state_dir.clone(),
            matches_log: matches_log.clone(),
            gating: InferenceGatingConfig::default(),
            search_cfg: None,
            max_ranked_matches: Some(1),
            ping_interval: Duration::from_secs(20),
            pong_timeout: Duration::from_secs(30),
            socket_read_timeout: Duration::from_secs(2),
        };

        run_riichi_dev_daemon(eng, cfg).unwrap();
        server_handle.join().unwrap();

        // Verify `<state_dir>/bot_e2e_77.validated` marker exists!
        let marker_file = state_dir.join("bot_e2e_77.validated");
        assert!(marker_file.is_file(), "validation marker was not written");

        // Verify `matches.jsonl` record!
        let log_content = fs::read_to_string(&matches_log).unwrap();
        let lines: Vec<&str> = log_content.lines().collect();
        assert_eq!(lines.len(), 1);
        let rec: MatchLogRecord = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(rec.bot_id, "bot_e2e_77");
        assert_eq!(rec.hero_seat, 1);
        assert_eq!(rec.rank, 2);
        assert_eq!(rec.scores, [31_400, 31_400, 19_600, 17_600]);
        assert_eq!(rec.deltas, Some(vec![15.2, 5.1, -6.3, -14.0]));
        assert_eq!(rec.names, vec!["Alpha", "JanriDaemon", "Gamma", "Delta"]);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_review_tenhou_xml_16bit_melds_and_text_json_html_reports() {
        // 1. Unit-test Tenhou 16-bit `<N m="..."/>` bitfield decoder across Chi, Pon, Kakan, Ankan, Daiminkan!
        // 1a) Chi by Seat 0 from Seat 3 (`from_rel = 3`): calling `5mr` (`id=16`, pos `r=1`) with `4m` (`id=13`, c0=1) and `6m` (`id=22`, c2=2):
        //     `suit=0, base_rank0=3 -> t_seq=3 -> t = 3*3 + 1 = 10`.
        let m_chi: u16 = 3 | (1 << 2) | (1 << 3) | (2 << 7) | (10 << 10);
        let (ev_chi, _) = decode_tenhou_16bit_meld(0, m_chi, true).unwrap();
        assert_eq!(
            ev_chi,
            MjaiEvent::Chi {
                actor: 0,
                target: 3,
                pai: "5mr".into(),
                consumed: ["4m".into(), "6m".into()],
            }
        );

        // 1b) Pon by Seat 2 from Seat 0 (`from_rel = 2`): calling `5p` (`tile34=13`, `unused_copy=3`, active `[52(5pr), 53(5p), 54(5p)]`, `r=1` -> `called=53("5p")`, consumed `["5pr", "5p"]`):
        let t_pon: u16 = 13 * 3 + 1;
        let m_pon: u16 = 2 | (1 << 3) | (3 << 5) | (t_pon << 9);
        let (ev_pon, _) = decode_tenhou_16bit_meld(2, m_pon, true).unwrap();
        assert_eq!(
            ev_pon,
            MjaiEvent::Pon {
                actor: 2,
                target: 0,
                pai: "5p".into(),
                consumed: ["5pr".into(), "5p".into()],
            }
        );

        // 1c) Kakan upgrading that Pon with the 4th copy (`added_copy = 3` -> `55 = "5p"`):
        let m_kakan: u16 = 2 | (1 << 4) | (3 << 5) | (t_pon << 9);
        let (ev_kakan, _) = decode_tenhou_16bit_meld(2, m_kakan, true).unwrap();
        assert_eq!(
            ev_kakan,
            MjaiEvent::Kakan {
                actor: 2,
                pai: "5p".into(),
                consumed: ["5pr".into(), "5p".into(), "5p".into()],
            }
        );

        // 1d) Ankan by Seat 1 on `5s` (`tile34 = 22`, `id136 = 88`):
        let m_ankan: u16 = 88 << 8;
        let (ev_ankan, _) = decode_tenhou_16bit_meld(1, m_ankan, true).unwrap();
        assert_eq!(
            ev_ankan,
            MjaiEvent::Ankan {
                actor: 1,
                consumed: ["5sr".into(), "5s".into(), "5s".into(), "5s".into()],
            }
        );

        // 1e) Daiminkan by Seat 3 from Seat 1 (`from_rel = 2`) on `E` (`tile34 = 27`, `called_id = 109`):
        let m_minkan: u16 = 2 | (109 << 8);
        let (ev_minkan, _) = decode_tenhou_16bit_meld(3, m_minkan, true).unwrap();
        assert_eq!(
            ev_minkan,
            MjaiEvent::Daiminkan {
                actor: 3,
                target: 1,
                pai: "E".into(),
                consumed: ["E".into(), "E".into(), "E".into()],
            }
        );

        // 2. Full Tenhou `<mjloggm>` XML game with `<INIT>`, `<T../>`, `<D../>`, `<N m="..."/>`,
        //    `<REACH step="1|2"/>`, `<DORA/>`, and `<AGARI/>` -> gzipped `.xml.gz` -> `evaluate_game_review`!
        //
        // Seat 0 haipai: `1m(0),2m(4),3m(8), 4p(48),5pr(52),6p(56), 7s(96),8s(100),9s(104), 2p(40),3p(44), E(108),E(109)`
        // Seat 1 haipai: `1m(1),9m(32), 1p(36),9p(68), 1s(72),9s(105), E(110),S(112),W(116),N(120),P(124),F(128),C(132)`
        // Seat 2 haipai: `5p(53),5p(54), 2m(5),3m(9),4m(12), 2s(76),3s(80),4s(84), 6s(92),7s(97),8s(101), S(113),S(114)`
        // Seat 3 haipai: `4m(13),6m(22), 2p(41),3p(45),4p(49), 2s(77),3s(81),4s(85), 6p(57),7p(60),8p(64), W(117),W(118)`
        //
        // Turn sequence:
        // - Seat 0 draws `5p(55)` (`<T55/>`), discards `5p(55)` (`<D55/>`, tsumogiri=true)
        // - Seat 2 Pons `5p(55)` from Seat 0 (`from_rel=2`, `tile34=13`, `unused_copy=0 (52=5pr)`, active `[53,54,55]`, `r=2` -> `t = 13*3+2 = 41`, `m = 2 | 8 | (0<<5) | (41<<9) = 21002`)
        //   and discards `2m(5)` (`<F5/>`)
        // - Seat 3 draws `5mr(16)` (`<W16/>`), discards `5mr(16)` (`<G16/>`)
        // - Seat 0 draws `C(133)` (`<T133/>`), declares Reach (`<REACH who="0" step="1"/>`), discards `C(133)` (`<D133/>`), `<REACH who="0" step="2" ten="240,250,250,250"/>`
        // - Seat 1 draws `N(121)` (`<U121/>`), discards `1p(36)` (`<E36/>`) -> Seat 0 Rons `1p(36)` (`<AGARI .../>`)!
        let m_seat2_pon: u16 = 2 | (1 << 3) | (41 << 9);
        let sample_xml = format!(
            r#"<mjloggm ver="2.3">
<GO type="169" lobby="0"/>
<UN n0="HeroZero" n1="Player%20One" n2="PonMaster" n3="WestPlayer"/>
<INIT seed="0,0,0,3,4,0" ten="250,250,250,250" oya="0" hai0="0,4,8,48,52,56,96,100,104,40,44,108,109" hai1="1,32,36,68,72,105,110,112,116,120,124,128,132" hai2="53,54,5,9,12,76,80,84,92,97,101,113,114" hai3="13,22,41,45,49,77,81,85,57,60,64,117,118"/>
<T55/><D55/>
<N who="2" m="{m_seat2_pon}"/><F5/>
<W16/><G16/>
<T133/><REACH who="0" step="1"/><D133/><REACH who="0" step="2" ten="240,250,250,250"/>
<U121/><E36/>
<DORA hai="4"/>
<AGARI who="0" fromWho="1" machi="36" doraHai="0" doraHaiUra="8" sc="240,87,250,-77,250,0,250,0" owari="327,7.7,173,-27.7,250,0.0,250,0.0"/>
</mjloggm>"#
        );

        let tmp = unique_cli_test_dir("review_xml");
        let xml_gz_path = tmp.join("sample_tenhou.mjlog.gz");
        {
            let f = fs::File::create(&xml_gz_path).unwrap();
            let mut gz = GzEncoder::new(f, Compression::fast());
            gz.write_all(sample_xml.as_bytes()).unwrap();
            gz.finish().unwrap();
        }

        let decompressed = read_log_file_text(&xml_gz_path).unwrap();
        let (detected_fmt, mjai_events) = convert_log_to_mjai_events(&decompressed).unwrap();
        assert_eq!(detected_fmt, DetectedLogFormat::TenhouXml);
        assert!(mjai_events.iter().any(|e| matches!(
            e,
            MjaiEvent::Pon {
                actor: 2,
                target: 0,
                ..
            }
        )));
        assert!(
            mjai_events
                .iter()
                .any(|e| matches!(e, MjaiEvent::Reach { actor: 0 }))
        );
        assert!(mjai_events.iter().any(|e| matches!(
            e,
            MjaiEvent::Hora {
                actor: 0,
                target: 1,
                ..
            }
        )));

        let eng = InferenceEngine::new_pure_cpu(make_tiny_test_weights(505));
        let report_seat0 = evaluate_game_review(
            detected_fmt,
            &mjai_events,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();

        assert_eq!(report_seat0.player_names[1], "Player One");
        assert_eq!(report_seat0.total_kyokus, 1);
        assert!(
            report_seat0.summary.total_decisions >= 3,
            "expected Seat 0 non-forced decisions (Turn 1, Chi claim on 5mr, Reach, Ron claim on 1p), got {}",
            report_seat0.summary.total_decisions
        );
        assert!((0.0..=100.0).contains(&report_seat0.summary.rating_score));
        for d in &report_seat0.decisions {
            assert!(d.ev_loss >= 0.0);
            assert_eq!(d.severity, BlunderSeverity::from_ev_loss(d.ev_loss));
            assert_eq!(d.opp_wait_probs.len(), 3);
            for row in &d.opp_wait_probs {
                assert_eq!(row.len(), 34);
                for &p in row {
                    assert!((0.0..=1.0).contains(&p));
                }
            }
        }

        // Verify all 3 report formats (`Text`, `Json`, `Html`)!
        let txt_out = render_review_report(&report_seat0, ReviewFormat::Text).unwrap();
        assert!(txt_out.contains("Janri Game Review Report"));
        assert!(txt_out.contains("tenhou-xml"));

        let json_out = render_review_report(&report_seat0, ReviewFormat::Json).unwrap();
        let roundtrip: review::ReviewReport = serde_json::from_str(&json_out).unwrap();
        assert_eq!(
            roundtrip.summary.total_decisions,
            report_seat0.summary.total_decisions
        );

        let html_out = render_review_report(&report_seat0, ReviewFormat::Html).unwrap();
        assert!(html_out.contains("<!DOCTYPE html>"));
        assert!(html_out.contains("Opponent Wait %"));
        assert!(html_out.contains("filterKyoku"));

        // Also test `tenhou.net/6` / Mahjong Soul simplified `{"title":..., "log": [...]}` JSON auto-detection!
        let majsoul_json = json!({
            "title": ["Mahjong Soul Jade Room", "2026-12-11"],
            "name": ["Soul0", "Soul1", "Soul2", "Soul3"],
            "rule": {"disp": "玉の間南喰赤", "aka": 1},
            "log": [[
                [0, 0, 0],
                [25000, 25000, 25000, 25000],
                [11],
                [],
                [11,12,13,24,52,26,37,38,39,22,23,41,41],
                [47],
                ["r60"],
                [12,19,21,29,31,39,41,42,43,44,45,46,47],
                [44],
                [21],
                [25,25,12,13,14,32,33,34,36,37,38,42,42],
                [],
                [],
                [14,16,22,23,24,32,33,34,26,27,28,43,43],
                [],
                [],
                ["和了", [8700, -7700, 0, 0], [0, 1, 0, "40符3飜"]]
            ]]
        });
        let (ms_fmt, ms_events) =
            convert_log_to_mjai_events(&serde_json::to_string(&majsoul_json).unwrap()).unwrap();
        assert_eq!(ms_fmt, DetectedLogFormat::MajsoulJson);
        let ms_rep = evaluate_game_review(
            ms_fmt,
            &ms_events,
            RulesetConfig::mahjong_soul_hanchan(),
            "mahjong-soul",
            None, // Omitted `--seat` reviews all 4 seats!
            &eng,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert!(ms_rep.summary.total_decisions >= 2);

        // 3. End-to-end `execute_cli` subcommands (`init-weights`, `bench`, `eval-duplicate`, `review --output`)!
        let weights_path = tmp.join("smoke_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                weights_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(weights_path.is_file());

        execute_cli(
            Cli::try_parse_from([
                "janri",
                "bench",
                "--games",
                "4",
                "--infer-steps",
                "8",
                "--weights",
                weights_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        let dup_json_path = tmp.join("dup_report.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "eval-duplicate",
                "--challenger",
                weights_path.to_str().unwrap(),
                "--anchor",
                weights_path.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                dup_json_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(dup_json_path.is_file());

        let html_report_path = tmp.join("review_out.html");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                weights_path.to_str().unwrap(),
                "--input",
                xml_gz_path.to_str().unwrap(),
                "--seat",
                "0",
                "--search-worlds",
                "4",
                "--format",
                "html",
                "--output",
                html_report_path.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert!(html_report_path.is_file());

        // Verify `train-v2-rnad` and `soup` CLI strip `v2.oracle_critic.*` by default unless `--keep-oracle-critic` is passed!
        let parsed_soup_default = Cli::try_parse_from([
            "janri",
            "soup",
            "--candidates-dir",
            tmp.to_str().unwrap(),
            "--output",
            tmp.join("soup_default.safetensors").to_str().unwrap(),
        ])
        .unwrap();
        match parsed_soup_default.command {
            Commands::Soup(sa) => assert!(!sa.keep_oracle_critic),
            _ => panic!("expected Soup command"),
        }
        let parsed_soup_keep = Cli::try_parse_from([
            "janri",
            "soup",
            "--candidates-dir",
            tmp.to_str().unwrap(),
            "--keep-oracle-critic",
            "--output",
            tmp.join("soup_keep.safetensors").to_str().unwrap(),
        ])
        .unwrap();
        match parsed_soup_keep.command {
            Commands::Soup(sa) => assert!(sa.keep_oracle_critic),
            _ => panic!("expected Soup command"),
        }

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_riichi_dev_protocol_hardening_and_lossless_fp32_default() {
        use crate::riichi_dev::decode_observation_bundle;

        // 1. `"hora"` (without `"pai"` on server) and `"ryukyoku"` (with custom server `"reason"`)
        //    MUST match directly by `"type"` / `"actor"` and NEVER fall back to raw policy probs!
        let mut w_pass_biased = make_tiny_test_weights(909);
        if let Some(sp) = w_pass_biased.get_mut("policy.special_fc2.bias") {
            sp.data[8] = 50.0; // Raw policy strongly prefers `PASS` over `HORA`, simulating a search override to `HORA`!
        }
        let eng = InferenceEngine::new_pure_cpu(w_pass_biased);
        let session = LiveMjaiSession::new(
            1,
            RulesetConfig::riichi_dev_openskill(),
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );

        // Local search picked `Hora` (with `pai: Some("5p")`), server `possible_actions` has `{"type":"hora","actor":1,"target":0}` (no `pai`!)
        let chosen_hora = MjaiEvent::Hora {
            actor: 1,
            target: 0,
            pai: Some("5p".into()),
            ura_markers: Vec::new(),
            deltas: None,
            scores: None,
        };
        let server_allowed = vec![
            json!({"type": "none"}),
            json!({"type": "hora", "actor": 1, "target": 0}),
        ];
        let resp_hora = build_riichi_dev_response_json(
            &chosen_hora,
            "req_search_hora",
            Some(&server_allowed),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(
            resp_hora["type"], "hora",
            "match_chosen_against_allowed must preserve search Hora decision even when server omits pai!"
        );
        assert_eq!(resp_hora["request_id"], "req_search_hora");

        let chosen_ryu = MjaiEvent::Ryukyoku {
            reason: Some("kyushukyuhai".into()),
            deltas: None,
            scores: None,
        };
        let server_ryu = vec![
            json!({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": false}),
            json!({"type": "ryukyoku", "reason": "nine_terminals"}),
        ];
        let resp_ryu = build_riichi_dev_response_json(
            &chosen_ryu,
            "req_ryu",
            Some(&server_ryu),
            None,
            &session,
            &eng,
        )
        .unwrap();
        assert_eq!(resp_ryu["type"], "ryukyoku");
        assert_eq!(resp_ryu["reason"], "nine_terminals");

        // 2. Tolerant unknown extension event skipping + `riichienv` Tile136 (`16/52/88` red-five) embedded legal_actions!
        let obs_with_ext = json!({
            "player_id": 3,
            "events": [
                {"type": "server_telemetry_ext", "ping_ms": 12},
                {"type": "tsumo", "actor": 3, "pai": "5mr"}
            ],
            "legal_actions": [
                {"action_type": "discard", "tile": 16, "tsumogiri": true},
                {"action_type": "discard", "tile": 52, "tsumogiri": false},
                {"action_type": "discard", "tile": 88, "tsumogiri": false}
            ]
        });
        let b64_ok = STANDARD.encode(obs_with_ext.to_string());
        let (pid, evs, embedded) = decode_observation_bundle(&b64_ok, 0).unwrap();
        assert_eq!(pid, Some(3));
        assert_eq!(evs.len(), 1);
        let emb = embedded.expect("complete riichienv legal_actions must decode");
        assert_eq!(emb.len(), 3);
        assert_eq!(emb[0]["pai"], "5mr");
        assert_eq!(emb[1]["pai"], "5pr");
        assert_eq!(emb[2]["pai"], "5sr");

        // Incomplete/unrecognized embedded `legal_actions` MUST be rejected (`None`), never treated as complete!
        let obs_partial = json!({
            "player_id": 3,
            "events": [],
            "legal_actions": [
                {"action_type": "discard", "tile": 16},
                {"action_type": "mystery_action_99", "foo": 1}
            ]
        });
        let (_, _, emb_partial) =
            decode_observation_bundle(&STANDARD.encode(obs_partial.to_string()), 0).unwrap();
        assert!(
            emb_partial.is_none(),
            "partially unrecognized embedded legal_actions must never be treated as complete"
        );

        // 3. Verify `--bf16` keeps `--save-bf16 = false` (lossless FP32 default), `train-v2` / `train-v2-rnad` aliases parse, and `make-shards` alias parses!
        let parsed_vrpo = Cli::try_parse_from([
            "janri",
            "train-v2-rnad",
            "--cuda",
            "--bf16",
            "--warmup-critic-epochs",
            "3",
            "--examiner-weights",
            "/tmp/exam.safetensors",
            "--examiner-floor-prob",
            "0.40",
            "--active-league-cohort",
            "4",
            "--checkpoint-interval",
            "10",
            "--resume",
            "--save-dir",
            "/tmp/save",
            "--output",
            "/tmp/out.safetensors",
        ])
        .unwrap();
        match parsed_vrpo.command {
            Commands::TrainV2Vrpo(a) => {
                assert!(a.cuda && a.bf16 && !a.save_bf16);
                assert_eq!(a.warmup_critic_epochs, Some(3));
                assert_eq!(a.actor_macro_steps, 4);
                assert_eq!(a.critic_macro_steps, 16);
                assert_eq!(a.examiner_floor_prob, 0.40);
                assert_eq!(a.active_league_cohort, 4);
                assert_eq!(a.checkpoint_interval, 10);
                assert!(a.resume);
            }
            _ => panic!("expected TrainV2Vrpo"),
        }
        assert!(
            Cli::try_parse_from([
                "janri",
                "make-shards",
                "--mjson-dir",
                "/tmp/in",
                "--out-dir",
                "/tmp/out"
            ])
            .is_ok()
        );

        let parsed_eval = Cli::try_parse_from([
            "janri",
            "eval-duplicate",
            "--challenger",
            "/tmp/c.safetensors",
            "--anchor",
            "/tmp/a.safetensors",
            "--ruleset",
            "m-league",
            "--challenger-search-worlds",
            "48",
            "--challenger-search-depth",
            "2",
            "--challenger-search-budget-ms",
            "350",
            "--anchor-zero-cond",
            "--markdown-out",
            "/tmp/eval_details.md",
        ])
        .unwrap();
        match parsed_eval.command {
            Commands::EvalDuplicate(ea) => {
                assert_eq!(ea.challenger_search_worlds, 48);
                assert_eq!(ea.challenger_search_depth, 2);
                assert_eq!(ea.challenger_search_budget_ms, 350);
                assert!(ea.anchor_zero_cond);
                assert_eq!(
                    ea.markdown_out.as_deref(),
                    Some(std::path::Path::new("/tmp/eval_details.md"))
                );
            }
            _ => panic!("expected EvalDuplicate"),
        }

        // 4. Verify `--strip-oracle-critic` conflicts with `--keep-oracle-critic`, and new `train-v1-ppo` / `soup` / search tuning flags parse!
        assert!(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--strip-oracle-critic",
                "--keep-oracle-critic",
                "--output",
                "/tmp/conflict.safetensors",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "janri",
                "soup",
                "--candidates-dir",
                "/tmp/cands",
                "--strip-oracle-critic",
                "--keep-oracle-critic",
                "--output",
                "/tmp/conflict.safetensors",
            ])
            .is_err()
        );
        let parsed_v1_ppo = Cli::try_parse_from([
            "janri",
            "train-v1-ppo",
            "--tail-fraction",
            "0.15",
            "--tail-lr-scale",
            "0.20",
            "--tail-ema-decay",
            "0.9999",
            "--tail-save-interval",
            "25",
            "--wd-backbone",
            "0.0",
            "--wd-critic",
            "1e-4",
            "--ppo-epochs",
            "2",
            "--temperature",
            "1.0",
            "--league-snapshot-interval",
            "10",
            "--max-league-snapshots",
            "24",
            "--output",
            "/tmp/v1_ppo.safetensors",
        ])
        .unwrap();
        match parsed_v1_ppo.command {
            Commands::TrainV1Ppo(pa) => {
                assert_eq!(pa.tail_save_interval, 25);
                assert_eq!(pa.ppo_epochs, 2);
                assert_eq!(pa.league_snapshot_interval, 10);
                assert_eq!(pa.max_league_snapshots, 24);
            }
            _ => panic!("expected TrainV1Ppo"),
        }
        assert!(
            Cli::try_parse_from([
                "janri",
                "bot",
                "--search-worlds",
                "48",
                "--search-min-entropy",
                "0.75",
                "--search-max-gap",
                "0.12",
                "--search-close-points",
                "6000",
                "--search-top-k",
                "4",
            ])
            .is_ok()
        );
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

        // 4. Simulate a concurrent mid-flush partial line (no trailing `\n` yet) — MUST NOT be returned!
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

        // Complete the trailing line and verify exact incremental pickup!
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
        //    Verify atomic V2 `Riichi*` (`families 4..=7`) -> two-step `mjai` `Reach` + echoed `Reach` -> cached `Dahai`!
        let mut w_v2_reach = make_tiny_v2_ftt_weights(88).strip_oracle_critic();
        let tb = w_v2_reach
            .get_mut("ftt.readout.tile.bias")
            .expect("ftt.readout.tile.bias exists");
        // Bias families 4..=7 (`RiichiTedashi..RiichiTsumogiriRed`) high so V2 selects atomic Riichi when legal!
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

        // 2) `riichi.dev` zero-forfeit fallback on `ModelGeneration::V2` (`V2RingHistory::probe` custom mask)!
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

        // 3) Cross-generation `eval-duplicate` CLI (`V2` challenger vs `V1` anchor)!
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
    fn test_sanma_v2_cli_auto_routing_bot_kita_riichi_dev_review_and_train() {
        use crate::riichi_dev::compute_hero_final_rank_for_players;

        // 1) Sanma ruleset parser & 3P/4P mix guard
        assert_eq!(
            parse_ruleset_name("tenhou-sanma-hanchan").unwrap(),
            RulesetConfig::tenhou_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("00b9").unwrap(),
            RulesetConfig::tenhou_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("tenhou-sanma-tonpu").unwrap(),
            RulesetConfig::tenhou_sanma_tonpu()
        );
        assert_eq!(
            parse_ruleset_name("majsoul-sanma").unwrap(),
            RulesetConfig::mahjong_soul_sanma_hanchan()
        );
        assert_eq!(
            parse_ruleset_name("sanma-openskill").unwrap(),
            RulesetConfig::sanma_openskill()
        );
        assert!(!parse_ruleset_name("sanma-marudori").unwrap().tsumo_loss);
        assert!(
            parse_ruleset_mix(Some("tenhou-hanchan,tenhou-sanma-hanchan"), None, false).is_err(),
            "mixing 4P and 3P rulesets must be rejected"
        );
        assert_eq!(
            compute_hero_final_rank_for_players([-3_000, 72_000, 36_000, 0], 0, 3),
            3
        );

        let tmp = unique_cli_test_dir("sanma_v2_cli_e2e");

        // 2) `init-weights --generation v1 --sanma` MUST fail (V1 is 4P-only); V2 4P & V2 3P succeed!
        let bad_v1_sanma = execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v1",
                "--sanma",
                "--tiny-smoke",
                "--output",
                tmp.join("bad_v1.safetensors").to_str().unwrap(),
            ])
            .unwrap(),
        );
        assert!(bad_v1_sanma.is_err());

        let four_p_v2 = tmp.join("four_p_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                four_p_v2.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&four_p_v2)
                .unwrap()
                .config
                .num_players,
            4
        );

        let sanma_init_v2 = tmp.join("sanma_init_v2.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "init-weights",
                "--generation",
                "v2",
                "--sanma",
                "--tiny-smoke",
                "--strip-oracle-critic",
                "--output",
                sanma_init_v2.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let mut w_sanma_kita = JanriWeights::load_safetensors(&sanma_init_v2).unwrap();
        assert_eq!(w_sanma_kita.config.num_players, 3);
        // Bias global slot 2 (`682: KITA`) strongly positive to verify live bot `{"type":"kita"}` emission!
        w_sanma_kita
            .get_mut("ftt.readout.global.bias")
            .expect("ftt.readout.global.bias")
            .data[2] = 30.0;
        w_sanma_kita
            .save_safetensors(&sanma_init_v2, SafetensorsDtype::F32, true)
            .unwrap();

        // 3) Live 3-player Sanma `mjai` bot session (`"nuki"` ingestion + `"kita"` emission + `riichi.dev` alignment)!
        let eng_sanma = InferenceEngine::load_safetensors(&sanma_init_v2, false, false).unwrap();
        let mut sanma_sess = LiveMjaiSession::new(
            1,
            RulesetConfig::tenhou_sanma_hanchan(),
            RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","id":1,"names":["East0","HeroSouth1","West2"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["?","?","?","?","?","?","?","?","?","?","?","?","?"],["1m","9m","1p","2p","3p","4p","5pr","6p","2s","3s","4s","E","E"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"?"}"#,
            r#"{"type":"nuki","actor":0}"#,
            r#"{"type":"tsumo","actor":0,"pai":"?"}"#,
            r#"{"type":"dahai","actor":0,"pai":"9s","tsumogiri":true}"#,
        ] {
            let resp =
                handle_mjai_json_line(&mut sanma_sess, &eng_sanma, line, "JanriSanma", "default")
                    .unwrap()
                    .unwrap();
            assert_eq!(resp, r#"{"type":"none"}"#);
        }
        assert_eq!(
            sanma_sess.kyoku.as_ref().unwrap().players[0].kita_count,
            1,
            "opponent nuki without pai field must increment kita_count"
        );

        let hero_kita_resp = handle_mjai_json_line(
            &mut sanma_sess,
            &eng_sanma,
            r#"{"type":"tsumo","actor":1,"pai":"N"}"#,
            "JanriSanma",
            "default",
        )
        .unwrap()
        .unwrap();
        let kita_json: Value = serde_json::from_str(&hero_kita_resp).unwrap();
        assert_eq!(kita_json["type"], "kita");
        assert_eq!(kita_json["actor"], 1);
        assert_eq!(kita_json["pai"], "N");

        // Verify `riichi.dev` zero-forfeit alignment between `"kita"` and server `"nuki"` + `V2RingHistory::probe` fallback!
        let allowed_nuki = vec![
            json!({"type": "nuki", "actor": 1}),
            json!({"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": true}),
        ];
        let aligned_nuki = build_riichi_dev_response_json(
            &MjaiEvent::Kita {
                actor: 1,
                pai: "N".into(),
            },
            "req_sanma_kita",
            Some(&allowed_nuki),
            None,
            &sanma_sess,
            &eng_sanma,
        )
        .unwrap();
        assert_eq!(aligned_nuki["type"], "nuki");
        assert_eq!(aligned_nuki["request_id"], "req_sanma_kita");

        let fb_kita = build_riichi_dev_response_json(
            &MjaiEvent::Dahai {
                actor: 1,
                pai: "9p".into(),
                tsumogiri: false,
            },
            "req_sanma_fb",
            Some(&[
                json!({"type": "kita", "actor": 1, "pai": "N"}),
                json!({"type": "dahai", "actor": 1, "pai": "1m", "tsumogiri": false}),
            ]),
            None,
            &sanma_sess,
            &eng_sanma,
        )
        .unwrap();
        assert_eq!(fb_kita["type"], "kita");
        assert_eq!(fb_kita["request_id"], "req_sanma_fb");

        // 4) Full CLI `train-v2-vrpo --sanma --init-weights <4p_v2>` -> auto-detected `eval-duplicate` -> `soup` -> `review` -> `bench`!
        let ckpt_dir = tmp.join("vrpo_sanma_ckpt");
        let vrpo_3p_out = tmp.join("vrpo_sanma_out.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "train-v2-vrpo",
                "--sanma",
                "--tiny-smoke",
                "--init-weights",
                four_p_v2.to_str().unwrap(),
                "--t-stable",
                "1",
                "--epochs",
                "2",
                "--games-per-epoch",
                "1",
                "--microbatch-kyokus",
                "2",
                "--actor-macro-steps",
                "1",
                "--critic-macro-steps",
                "1",
                "--ppo-epochs",
                "1",
                "--critic-passes",
                "1",
                "--save-dir",
                ckpt_dir.to_str().unwrap(),
                "--output",
                vrpo_3p_out.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&vrpo_3p_out)
                .unwrap()
                .config
                .num_players,
            3
        );

        // Evaluating a 3P Challenger on an explicit 4P `--ruleset` MUST be rejected!
        assert!(
            execute_cli(
                Cli::try_parse_from([
                    "janri",
                    "eval-duplicate",
                    "--challenger",
                    vrpo_3p_out.to_str().unwrap(),
                    "--anchor",
                    vrpo_3p_out.to_str().unwrap(),
                    "--ruleset",
                    "tenhou-hanchan",
                    "--duplicate-seeds",
                    "1",
                ])
                .unwrap(),
            )
            .is_err()
        );

        // Omitting `--ruleset` and `--sanma` auto-detects 3-seat cyclic duplicate (`1 seed * 3 seats = 3 games`)!
        let dup_json = tmp.join("sanma_dup.json");
        let dup_md = tmp.join("sanma_dup.md");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "eval-duplicate",
                "--challenger",
                vrpo_3p_out.to_str().unwrap(),
                "--anchor",
                four_p_v2.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                dup_json.to_str().unwrap(),
                "--markdown-out",
                dup_md.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let dup_val: Value = serde_json::from_str(&fs::read_to_string(&dup_json).unwrap()).unwrap();
        assert_eq!(dup_val["total_games"], 3);
        let dup_md_text = fs::read_to_string(&dup_md).unwrap();
        assert!(dup_md_text.contains("三顺位分布") && dup_md_text.contains("x2"));

        // `soup` auto-detects 3P Sanma from `ckpt_dir` tail checkpoints without `--sanma`!
        let soup_3p = tmp.join("soup_sanma.safetensors");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "soup",
                "--candidates-dir",
                ckpt_dir.to_str().unwrap(),
                "--duplicate-seeds",
                "1",
                "--output",
                soup_3p.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            JanriWeights::load_safetensors(&soup_3p)
                .unwrap()
                .config
                .num_players,
            3
        );

        // `review` auto-detects 3P Sanma `.mjson` with `"kita"` + `--search-worlds 2`!
        let sanma_mjson = tmp.join("sample_sanma_review.mjson");
        let sample_sanma_lines = [
            r#"{"type":"start_game","names":["Alice","Bob","Carol"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1m","9m","1p","2p","3p","4p","5pr","6p","2s","3s","4s","E","N"],["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","S","S"],["1m","9m","1p","9p","1s","9s","E","S","W","P","F","C","C"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            r#"{"type":"kita","actor":0,"pai":"N"}"#,
            r#"{"type":"tsumo","actor":0,"pai":"E"}"#,
            r#"{"type":"hora","actor":0,"target":0,"pai":"E","deltas":[8000,-4000,-4000]}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"end_game"}"#,
        ]
        .join("\n");
        fs::write(&sanma_mjson, sample_sanma_lines).unwrap();
        let review_html = tmp.join("sanma_review.html");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_mjson.to_str().unwrap(),
                "--seat",
                "0",
                "--search-worlds",
                "2",
                "--format",
                "html",
                "--output",
                review_html.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();
        let html_str = fs::read_to_string(&review_html).unwrap();
        assert!(html_str.contains("Kita(N)"));

        // `bench --weights <soup_3p>` auto-detects 3P Sanma!
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "bench",
                "--games",
                "4",
                "--infer-steps",
                "4",
                "--weights",
                soup_3p.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        // 1. Tenhou 3-player Sanma XML (`<GO type="185"/>`) with `who=0` Pon from Kamicha `seat 2` (`from_rel = 3`)
        //    AND `who=2` Pon from Shimocha `seat 0` (`from_rel = 1`) + Kita (`bit 5 = 1`): must never produce `target = 3`!
        let make_pon_m = |tile34: u16, called_pos: u16, unused_copy: u16, from_rel: u16| -> u16 {
            ((tile34 * 3 + called_pos) << 9) | (unused_copy << 5) | (1 << 3) | (from_rel & 3)
        };
        let m_kita_120: u16 = (120u16 << 8) | (1 << 5); // Tile136(120) = 4z (`N`)
        let m_pon_0_from_2 = make_pon_m(27, 0, 3, 3); // East (`27`), who=0 calling from Kamicha (`from_rel=3` -> seat 2!)
        let m_pon_2_from_0 = make_pon_m(28, 0, 3, 1); // South (`28`), who=2 calling from Shimocha (`from_rel=1` -> seat 0!)
        let sanma_xml = format!(
            concat!(
                r#"<mjloggm ver="2.3"><GO type="185"/><UN n0="A" n1="B" n2="C" n3=""/>"#,
                r#"<INIT seed="0,0,0,0,0,0" ten="350,350,350" oya="0" "#,
                r#"hai0="0,32,36,40,44,48,72,76,80,108,109,112,120" "#,
                r#"hai1="1,33,37,41,45,49,73,77,81,116,117,124,128" "#,
                r#"hai2="2,34,38,42,46,50,74,78,82,110,113,114,132"/>"#,
                r#"<T121/><N who="0" m="{kita}"/><T84/><D112/>"#,
                r#"<N who="2" m="{pon20}"/><F110/>"#,
                r#"<N who="0" m="{pon02}"/><D84/>"#,
                r#"<U85/><E85/><V86/><RYUUKYOKU sc="350,0,350,0,350,0"/></mjloggm>"#,
            ),
            kita = m_kita_120,
            pon20 = m_pon_2_from_0,
            pon02 = m_pon_0_from_2,
        );
        let sanma_xml_path = tmp.join("sanma_pon_kita.xml");
        fs::write(&sanma_xml_path, sanma_xml).unwrap();
        let xml_review_json = tmp.join("sanma_xml_review.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_xml_path.to_str().unwrap(),
                "--seat",
                "0",
                "--format",
                "json",
                "--output",
                xml_review_json.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        // 2. 3-player Sanma `tenhou.net/6` JSON (`14`-element round array with `"n44"` Kita + cross-seat Pon)
        //    AND 3-player Majsoul `RecordNewRound` JSON (`3` accounts -> 3-player `StartGame`)!
        let sanma_net6 = serde_json::json!({
            "name": ["Alice", "Bob", "Carol"],
            "log": [[
                [0, 0, 0],
                [35000, 35000, 35000],
                [11],
                [],
                [11, 19, 21, 22, 23, 24, 52, 26, 32, 33, 34, 41, 41],
                [44, 41],
                ["n44", 0],
                [11, 19, 22, 23, 24, 26, 27, 28, 31, 32, 33, 42, 42],
                [],
                [],
                [11, 19, 21, 29, 31, 39, 41, 42, 43, 45, 46, 47, 47],
                [],
                [],
                ["和了", [8000, -4000, -4000], [0, 0, "満貫"]]
            ]]
        });
        let sanma_net6_path = tmp.join("sanma_net6.json");
        fs::write(
            &sanma_net6_path,
            serde_json::to_string(&sanma_net6).unwrap(),
        )
        .unwrap();
        let net6_out = tmp.join("sanma_net6_review.json");
        execute_cli(
            Cli::try_parse_from([
                "janri",
                "review",
                "--weights",
                soup_3p.to_str().unwrap(),
                "--input",
                sanma_net6_path.to_str().unwrap(),
                "--seat",
                "0",
                "--format",
                "json",
                "--output",
                net6_out.to_str().unwrap(),
            ])
            .unwrap(),
        )
        .unwrap();

        let sanma_ms_json = serde_json::json!({
            "accounts": [
                {"seat": 0, "nickname": "A"},
                {"seat": 1, "nickname": "B"},
                {"seat": 2, "nickname": "C"}
            ],
            "records": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0, "ju": 0, "ben": 0, "liqibang": 0, "dora": "1m",
                        "scores": [35000, 35000, 35000],
                        "tiles0": ["1m","9m","1p","2p","3p","4p","0p","6p","2s","3s","4s","1z","1z","4z"],
                        "tiles1": ["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","2z","2z"],
                        "tiles2": ["1m","9m","1p","9p","1s","9s","1z","2z","3z","5z","6z","7z","7z"]
                    }
                },
                {"name": "RecordBaBei", "data": {"seat": 0}},
                {"name": "RecordDealTile", "data": {"seat": 0, "tile": "1z"}},
                {
                    "name": "RecordHule",
                    "data": {
                        "delta_scores": [8000, -4000, -4000],
                        "scores": [43000, 31000, 31000],
                        "hules": [{"seat": 0, "zimo": true, "hu_tile": "1z"}]
                    }
                }
            ]
        });
        let (_, ms_evs) =
            review::convert_log_to_mjai_events(&serde_json::to_string(&sanma_ms_json).unwrap())
                .unwrap();
        assert!(matches!(
            &ms_evs[0],
            MjaiEvent::StartGame { names, .. } if names.len() == 3
        ));

        // 3. Omniscient `LiveMjaiSession` V2 frame timing: Seat 0 in Riichi (`is_ippatsu = true`),
        //    Seat 1 declares un-robbed `Kita` -> Seat 0's captured `Claim/NOOP` frame MUST preserve `is_ippatsu == 1`,
        //    and `is_ippatsu` clears to `false` immediately after `ingest_event` resolves!
        let mut omni_sess = LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_sanma_hanchan(),
            janri_core::RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","names":["A","B","C"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1p","2p","3p","4p","5pr","6p","2s","3s","4s","6s","7s","1z","1z"],["1m","9m","2p","3p","4p","6p","7p","8p","1s","2s","3s","2z","4z"],["1m","1m","1p","9p","1s","9s","1z","2z","3z","5z","6z","7z","7z"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"9m"}"#,
            r#"{"type":"reach","actor":0}"#,
            r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#,
            r#"{"type":"reach_accepted","actor":0,"scores":[34000,35000,35000]}"#,
            r#"{"type":"tsumo","actor":1,"pai":"9p"}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(line).unwrap();
            omni_sess.ingest_event(&ev).unwrap();
        }
        assert!(omni_sess.kyoku.as_ref().unwrap().players[0].is_ippatsu);
        let kita_ev: MjaiEvent =
            serde_json::from_str(r#"{"type":"kita","actor":1,"pai":"N"}"#).unwrap();
        omni_sess.ingest_event(&kita_ev).unwrap();
        let captured = omni_sess.debug_v2_pending_frames();
        let (last_obs, last_mask) = captured.last().unwrap();
        assert_eq!(*last_mask, janri_core::V2LegalMask::NOOP_ONLY);
        // Seat 0 (`entity 34`), slot 6 (`is_ippatsu`) must be `1` during the Kita claim frame!
        assert_eq!(last_obs.cells[34][6], janri_obs::V2_SEAT_OFFSETS[6] + 1);
        // And after `ingest_event` resolved the unclaimable Kita, `is_ippatsu` is cleared immediately!
        assert!(!omni_sess.kyoku.as_ref().unwrap().players[0].is_ippatsu);

        // 4. `select_v2_greedy_with_gating` All-Last `--minogashi-gate`:
        //    - Last-place Dealer (`oya == hero_seat`) winning a cheap Ron triggers Renchan -> MUST NOT suppress Ron!
        //    - Last-place Non-Dealer winning a cheap Ron that terminates game in 3rd -> MUST suppress Ron to `PASS`!
        let build_south3_claim_ks =
            |oya: u8, scores: [i32; 4], hero: u8| -> janri_core::KyokuState {
                let mut pls: [janri_core::PlayerState; 4] = Default::default();
                // Hero holds `234p 567p 234s 67s 11z` (Tanyao if `67s` wins on `5s`, wait: `11z` blocks Tanyao! Use `22s` pair -> Tanyao 1-han 30-fu = 1000/1500!)
                pls[hero as usize].hand =
                    janri_shanten::HandCounts::from_tenhou_str("234567p2223467s").unwrap();
                for (s, pl) in pls.iter_mut().enumerate().take(3) {
                    if s != hero as usize {
                        pl.hand = janri_shanten::HandCounts::from_tenhou_str("19m19p19s1234567z")
                            .unwrap();
                    }
                }
                let mut ks = janri_core::KyokuState::new_from_stream(
                    RulesetConfig::tenhou_sanma_hanchan(),
                    1, // South
                    2, // South-3 (All-Last in Sanma, `base_rounds = 6`)
                    0,
                    0,
                    oya,
                    scores,
                    janri_shanten::Tile34(0),
                    pls,
                );
                let discarder = (hero + 1) % 3;
                ks.players[discarder as usize]
                    .hand
                    .add(janri_shanten::Tile34(22), false);
                ks.execute_discard_without_auto_resolve(
                    discarder,
                    janri_shanten::Tile34(22), // 5s (ordinary) -> 1-han Tanyao 1000/1500 pts!
                    false,
                    false,
                    Some(false),
                );
                ks
            };
        let ron_5s = janri_core::V2Action::from_tile_family(
            janri_shanten::Tile34(22),
            janri_core::V2TileFamily::Ron,
        );
        let mut fake_out = Box::new(janri_nn::V2InferenceOutput {
            policy_logits: [-10.0; janri_core::NUM_V2_ACTIONS],
            masked_log_probs: [f32::NEG_INFINITY; janri_core::NUM_V2_ACTIONS],
            probs: [0.0; janri_core::NUM_V2_ACTIONS],
            v_dp: [0.0; 5],
            expected_utility: 0.0,
            opp_wait_probs: [[0.0; 34]; 3],
            opp_owns_probs: [[0.0; 34]; 3],
            opp_danger_probs: [[0.0; 34]; 3],
            ending_probs: [0.0; 8],
            oracle_q: None,
        });
        fake_out.masked_log_probs[ron_5s.index()] = -0.1;
        fake_out.masked_log_probs[janri_core::V2Action::PASS.index()] = -2.0;
        let minogashi_gating = InferenceGatingConfig {
            deal_in_risk_penalty: 0.0,
            enable_all_last_minogashi_gate: true,
        };
        // Case A: Hero is `seat 2` = `oya` (last-place dealer with `20,000` vs `45,000 / 40,000`) -> Renchan, keep Ron!
        let ks_dealer_last = build_south3_claim_ks(2, [45_000, 40_000, 20_000, 0], 2);
        let mask_dl = ks_dealer_last.legal_v2_actions(2);
        assert!(mask_dl.contains(ron_5s) && mask_dl.contains(janri_core::V2Action::PASS));
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_dealer_last,
                2,
                mask_dl,
                &fake_out,
                minogashi_gating
            ),
            ron_5s
        );
        // Case B: Hero is `seat 1` != `oya` (`oya = 2`), scores `[45_000, 20_000, 40_000, 0]` (game terminates & locks 3rd!) -> PASS!
        let ks_nondealer_lock3 = build_south3_claim_ks(2, [45_000, 20_000, 40_000, 0], 1);
        let mask_nd = ks_nondealer_lock3.legal_v2_actions(1);
        assert!(mask_nd.contains(ron_5s) && mask_nd.contains(janri_core::V2Action::PASS));
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_nondealer_lock3,
                1,
                mask_nd,
                &fake_out,
                minogashi_gating
            ),
            janri_core::V2Action::PASS
        );
        // Case C: Hero is `seat 1` != `oya` (`oya = 2`), scores `[36_000, 33_000, 36_000, 0]` (`max < 40,000` -> enters West-1!) -> keep Ron!
        let ks_west_ext = build_south3_claim_ks(2, [36_000, 33_000, 36_000, 0], 1);
        let mask_we = ks_west_ext.legal_v2_actions(1);
        assert_eq!(
            bot::select_v2_greedy_with_gating(
                &ks_west_ext,
                1,
                mask_we,
                &fake_out,
                minogashi_gating
            ),
            ron_5s
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_hotfix_e3_e4_e5_sanma_review_oracle_kv_continuity_and_live_bot_ankan_ippatsu() {
        use janri_core::MjaiEvent;

        // 1. `[E-4]` Live non-omniscient `LiveMjaiSession`:
        //    - Seat 1 (hidden hand `"?"`) declares `Reach` -> `Dahai` -> `ReachAccepted` (`is_ippatsu == true`).
        //    - Seat 2 (hidden hand `"?"`) declares red-five `Ankan` (`["5mr", "5m", "5m", "5m"]`).
        //    - Verify the `V2EntityObs` frame captured for `hero_seat = 0` preserves Seat 1's `is_ippatsu == 1`,
        //      pre-resolution `total_kans == 0`, AND Seat 2's red-five `Ankan` identically to `V2TableStepper`!
        let mut session = bot::LiveMjaiSession::new(
            0,
            RulesetConfig::tenhou_hanchan(),
            janri_core::RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            None,
        );
        for ev_json in [
            r#"{"type":"start_game","names":["H","S1","S2","S3"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","1p","2p","3p","1s","2s","3s","2z","2z","3z","4z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"6z"}"#,
            r#"{"type":"dahai","actor":0,"pai":"6z","tsumogiri":true}"#,
            r#"{"type":"tsumo","actor":1,"pai":"?"}"#,
            r#"{"type":"reach","actor":1}"#,
            r#"{"type":"dahai","actor":1,"pai":"9p","tsumogiri":false}"#,
            r#"{"type":"reach_accepted","actor":1,"scores":[25000,24000,25000,25000]}"#,
            r#"{"type":"tsumo","actor":2,"pai":"?"}"#,
            r#"{"type":"ankan","actor":2,"consumed":["5mr","5m","5m","5m"]}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(ev_json).unwrap();
            session.ingest_event(&ev).unwrap();
        }
        let frames = session.debug_v2_pending_frames();
        let (ankan_obs, ankan_mask) = frames.last().expect("Ankan must emit a V2 frame for hero");
        assert_eq!(*ankan_mask, janri_core::V2LegalMask::NOOP_ONLY);
        // Entity `35` (`rel = 1` = Seat 1), slot `6` (`is_ippatsu`) MUST be `1` (`V2_SEAT_OFFSETS[6] + 1`)!
        assert_eq!(ankan_obs.cells[35][6], janri_obs::V2_SEAT_OFFSETS[6] + 1);
        let mut ref_ks = session.kyoku.as_ref().unwrap().clone();
        assert!(
            ref_ks.players[1].is_ippatsu,
            "LiveMjaiSession prematurely cleared Seat 1's is_ippatsu on Seat 2's Ankan!"
        );
        assert_eq!(
            ref_ks.total_kans, 0,
            "LiveMjaiSession prematurely incremented total_kans before Chankan window resolved!"
        );
        assert_eq!(
            ref_ks.players[2].melds[0].aka_count, 1,
            "LiveMjaiSession lost red-five aka_count on opponent Ankan!"
        );
        let ref_obs = janri_obs::V2EntityObs::encode(
            &ref_ks,
            0,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            janri_nn::V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        assert_eq!(ankan_obs.cells, ref_obs.cells);
        assert_eq!(ankan_obs.cont, ref_obs.cont);

        // Once `Dora` arrives, the un-robbed Ankan resolves (`is_ippatsu` clears and `total_kans` becomes `1`)!
        let dora_ev: MjaiEvent =
            serde_json::from_str(r#"{"type":"dora","dora_marker":"2z"}"#).unwrap();
        session.ingest_event(&dora_ev).unwrap();
        ref_ks.apply_live_mjai_event(&dora_ev).unwrap();
        assert!(!session.kyoku.as_ref().unwrap().players[1].is_ippatsu);
        assert_eq!(session.kyoku.as_ref().unwrap().total_kans, 1);

        // 2. `[E-3 & E-5]` 3P Sanma `evaluate_game_review` with `Q_oracle` + `MjaiEvent::None` + post-Pon `tsumogiri: true`:
        let mut cfg3 = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg3.num_players = 3;
        cfg3.has_oracle_critic = true;
        let w3 = JanriWeights::init(cfg3, 2_026_122_306);
        let eng3 = InferenceEngine::new_pure_cpu(w3);

        let sanma_log = [
            r#"{"type":"start_game","id":0,"names":["A","B","C"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1m","scores":[35000,35000,35000],"tehais":[["1m","9m","1p","2p","3p","4p","5p","6p","1s","2s","3s","1z","1z"],["9m","9m","2p","3p","4p","5p","6p","7p","2s","3s","4s","2z","3z"],["1m","1m","3p","4p","5p","6p","7p","8p","3s","4s","5s","5z","6z"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"7z"}"#,
            r#"{"type":"none"}"#,
            r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":false}"#,
            r#"{"type":"pon","actor":1,"target":0,"pai":"9m","consumed":["9m","9m"]}"#,
            r#"{"type":"none"}"#,
            r#"{"type":"dahai","actor":1,"pai":"3z","tsumogiri":true}"#,
            r#"{"type":"end_kyoku"}"#,
            r#"{"type":"end_game"}"#,
        ]
        .join("\n");
        let (fmt, events) = review::convert_log_to_mjai_events(&sanma_log).unwrap();
        let rep = review::evaluate_game_review(
            fmt,
            &events,
            RulesetConfig::tenhou_sanma_hanchan(),
            "tenhou_sanma",
            Some(1),
            &eng3,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert!(
            !rep.decisions.is_empty(),
            "Post-Pon discard with leading MjaiEvent::None and tsumogiri:true must be matched & reviewed!"
        );
        for d in &rep.decisions {
            assert_eq!(
                d.rank_probs[3], 0.0,
                "3P Sanma review rank_probs[3] must be strictly 0.0, got {:?}",
                d.rank_probs
            );
            assert!(
                (d.rank_probs[0] + d.rank_probs[1] + d.rank_probs[2] - 1.0).abs() < 1e-5,
                "3P Sanma review rank_probs[0..3] must sum to 1.0, got {:?}",
                d.rank_probs
            );
        }

        // 3. Anti-spoiler `janri review --search` hard invariant (even when checkpoint has `has_oracle_critic = true`!):
        //    Two `.mjson` logs identical in ALL public events and Hero (`seat = 0`) draws/discards,
        //    differing ONLY in opponents' hidden `tehais`, MUST produce 0-ULP identical review decisions!
        let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg4_ora.num_players = 4;
        cfg4_ora.has_oracle_critic = true;
        let eng4_ora =
            InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_407), true, false)
                .unwrap();

        let make_log_with_opp_hands = |opp1: &str, opp2: &str, opp3: &str| -> String {
            [
                r#"{"type":"start_game","id":0,"names":["Hero","Opp1","Opp2","Opp3"]}"#.to_string(),
                format!(
                    r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","2s","3s","4s","6s","7s","5z","5z"],{opp1},{opp2},{opp3}]}}"#
                ),
                r#"{"type":"tsumo","actor":0,"pai":"9m"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"9m","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":1,"pai":"1z"}"#.to_string(),
                r#"{"type":"dahai","actor":1,"pai":"1z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":2,"pai":"2z"}"#.to_string(),
                r#"{"type":"dahai","actor":2,"pai":"2z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":3,"pai":"3z"}"#.to_string(),
                r#"{"type":"dahai","actor":3,"pai":"3z","tsumogiri":true}"#.to_string(),
                r#"{"type":"tsumo","actor":0,"pai":"8s"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"6s","tsumogiri":false}"#.to_string(),
                r#"{"type":"end_kyoku"}"#.to_string(),
                r#"{"type":"end_game"}"#.to_string(),
            ]
            .join("\n")
        };

        let log_a = make_log_with_opp_hands(
            r#"["4m","5m","6m","1p","2p","3p","7p","8p","9p","1s","1s","7z","7z"]"#,
            r#"["7m","8m","9m","2p","3p","4p","5s","5s","9s","9s","4z","4z","6z"]"#,
            r#"["1m","1m","5m","5m","8p","8p","1s","9s","2z","3z","4z","6z","7z"]"#,
        );
        let log_b = make_log_with_opp_hands(
            r#"["1m","1m","9m","1p","1p","9p","9p","1s","1s","9s","9s","6z","7z"]"#,
            r#"["4m","5m","6m","7m","8m","2p","3p","4p","7p","8p","2z","3z","4z"]"#,
            r#"["5m","5m","8m","2p","8p","8p","1s","5s","5s","4z","4z","6z","7z"]"#,
        );

        let scfg = janri_search::SearchConfig {
            force_trigger: true,
            horizon_decisions: 3,
            top_k_candidates: 3,
            sampler: janri_search::BeliefSamplerConfig {
                num_worlds: 3,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 4,
            },
            seed: 2_026_777,
            ..Default::default()
        };
        let (fmt_a, evs_a) = review::convert_log_to_mjai_events(&log_a).unwrap();
        let (fmt_b, evs_b) = review::convert_log_to_mjai_events(&log_b).unwrap();
        let rep_a = review::evaluate_game_review(
            fmt_a,
            &evs_a,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            Some(&scfg),
        )
        .unwrap();
        let rep_b = review::evaluate_game_review(
            fmt_b,
            &evs_b,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            Some(&scfg),
        )
        .unwrap();

        assert_eq!(rep_a.decisions.len(), 2);
        assert_eq!(rep_b.decisions.len(), 2);
        for (da, db) in rep_a.decisions.iter().zip(rep_b.decisions.iter()) {
            assert_eq!(da.search_worlds_evaluated, 3);
            assert_eq!(
                da.top_ai_action_id, db.top_ai_action_id,
                "Opponent hidden tehais leaked into review --search top_ai_action_id!"
            );
            assert_eq!(
                da.ev_loss.to_bits(),
                db.ev_loss.to_bits(),
                "Opponent hidden tehais leaked into review --search ev_loss!"
            );
            assert_eq!(da.candidates.len(), db.candidates.len());
            for (ca, cb) in da.candidates.iter().zip(db.candidates.iter()) {
                assert_eq!(ca.action_id, cb.action_id);
                assert_eq!(
                    ca.advantage.to_bits(),
                    cb.advantage.to_bits(),
                    "Opponent hidden tehais leaked into review --search candidate advantage!"
                );
                assert_eq!(ca.q_value.to_bits(), cb.q_value.to_bits());
            }
        }
    }

    #[test]
    fn test_audit_majsoul_dora_dedup_blind_single_pass_review_cli_aliases_and_riichi_fallback() {
        use crate::bot::LiveMjaiSession;
        use janri_core::{MjaiEvent, V2Action, V2TileFamily};
        use serde_json::json;

        // 1. `[HIGH-07]` Dangerous legacy CLI aliases `--kyoku-bootstrap-mix` & `--critic-replay-kyokus`
        //    MUST be rejected, while documented production `train-v2-sl` & `train-v2-vrpo` commands parse cleanly!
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

        // 2. `[HIGH-08.1]` Majsoul JSON converter deduplicates cumulative `doras` across post-Kan
        //    `RecordDealTile` events AND tracks actual non-red `5p` in `RecordAnGangAddGang`:
        let majsoul_json = json!({
            "head": { "uuid": "audit-ms-1" },
            "accounts": [
                { "seat": 0, "nickname": "Hero" },
                { "seat": 1, "nickname": "Opp1" },
                { "seat": 2, "nickname": "Opp2" },
                { "seat": 3, "nickname": "Opp3" }
            ],
            "actions": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0,
                        "ju": 0,
                        "ben": 0,
                        "liqibang": 0,
                        "doras": ["1z"],
                        "scores": [25000, 25000, 25000, 25000],
                        "tiles0": ["5p", "5p", "5p", "5p", "1m", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s"],
                        "tiles1": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "1s", "2s", "3s", "5z", "5z", "6z"],
                        "tiles2": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "6s", "7s", "8s", "6z", "7z", "7z"],
                        "tiles3": ["1m", "9m", "1p", "9p", "1s", "9s", "2z", "3z", "4z", "5z", "6z", "7z", "9m"]
                    }
                },
                {
                    "name": "RecordAnGangAddGang",
                    "data": { "seat": 0, "type": 3, "tiles": "5p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 0, "tile": "9s", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 0, "tile": "9s", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 1, "tile": "9p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 1, "tile": "9p", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 2, "tile": "9s", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordNoTile",
                    "data": {}
                }
            ]
        })
        .to_string();
        let (_, ms_events) = review::convert_log_to_mjai_events(&majsoul_json).unwrap();
        let dora_events: Vec<&str> = ms_events
            .iter()
            .filter_map(|e| match e {
                MjaiEvent::Dora { dora_marker } => Some(dora_marker.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            dora_events,
            vec!["S"],
            "Post-Kan cumulative Majsoul doras=['1z','2z'] across 3 RecordDealTile events MUST emit 'S' (2z) ONCE!"
        );

        // `[NEW-LOW-03]` `--omniscient-oracle` exists ONLY on `janri review` (rejected on `bot` / `riichi-dev`),
        // and raw `liqi.proto` Majsoul JSON omitting `RecordDealTile.doras` still emits `Ankan` (`RecordAnGangAddGang.doras`)
        // and delayed `Daiminkan` (`RecordDiscardTile.doras`) Kan-dora indicators accurately!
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
        let raw_proto_ms_json = json!({
            "head": { "uuid": "audit-ms-proto" },
            "accounts": [
                { "seat": 0, "nickname": "Hero" },
                { "seat": 1, "nickname": "Opp1" },
                { "seat": 2, "nickname": "Opp2" },
                { "seat": 3, "nickname": "Opp3" }
            ],
            "actions": [
                {
                    "name": "RecordNewRound",
                    "data": {
                        "chang": 0, "ju": 0, "ben": 0, "liqibang": 0,
                        "doras": ["1z"],
                        "scores": [25000, 25000, 25000, 25000],
                        "tiles0": ["5p", "5p", "5p", "5p", "1m", "2m", "3m", "4m", "6m", "7m", "8m", "2s", "3s", "4s"],
                        "tiles1": ["9m", "9m", "9m", "1p", "2p", "3p", "4p", "6p", "7p", "8p", "5z", "5z", "6z"],
                        "tiles2": ["1p", "2p", "3p", "4p", "6p", "7p", "8p", "6s", "7s", "8s", "6z", "7z", "7z"],
                        "tiles3": ["1m", "9m", "1p", "9p", "1s", "9s", "2z", "3z", "4z", "5z", "6z", "7z", "8s"]
                    }
                },
                {
                    "name": "RecordAnGangAddGang",
                    "data": { "seat": 0, "type": 3, "tiles": "5p", "doras": ["1z", "2z"] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 0, "tile": "9m", "doras": [] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 0, "tile": "9m", "moqie": true, "is_liqi": false }
                },
                {
                    "name": "RecordChiPengGang",
                    "data": { "seat": 1, "type": 2, "tiles": ["9m", "9m", "9m", "9m"], "froms": [1, 1, 1, 0] }
                },
                {
                    "name": "RecordDealTile",
                    "data": { "seat": 1, "tile": "9p", "doras": [] }
                },
                {
                    "name": "RecordDiscardTile",
                    "data": { "seat": 1, "tile": "9p", "moqie": true, "is_liqi": false, "doras": ["1z", "2z", "3z"] }
                },
                {
                    "name": "RecordNoTile",
                    "data": {}
                }
            ]
        })
        .to_string();
        let (_, proto_evs) = review::convert_log_to_mjai_events(&raw_proto_ms_json).unwrap();
        let proto_doras: Vec<&str> = proto_evs
            .iter()
            .filter_map(|e| match e {
                MjaiEvent::Dora { dora_marker } => Some(dora_marker.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(proto_doras, vec!["S", "W"]);
        let ankan_consumed = ms_events
            .iter()
            .find_map(|e| match e {
                MjaiEvent::Ankan { consumed, .. } => Some(consumed.clone()),
                _ => None,
            })
            .unwrap();
        assert!(
            ankan_consumed.iter().all(|t| t == "5p"),
            "Ankan on 4 non-red '5p' tiles must NOT fabricate '5pr', got {ankan_consumed:?}"
        );

        // 3. `[HIGH-08.2]` Single-pass `evaluate_game_review` (`search_cfg = None`) on an unstripped
        //    `has_oracle_critic = true` V2 model MUST be 100% blind by default (0-ULP invariant to opponents' hidden hands)!
        let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg4_ora.num_players = 4;
        cfg4_ora.has_oracle_critic = true;
        let eng4_ora =
            InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_555), true, false)
                .unwrap();
        let mk_log = |opp1: &str| {
            [
                r#"{"type":"start_game","id":0,"names":["Hero","Opp1","Opp2","Opp3"]}"#.to_string(),
                format!(
                    r#"{{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","2s","3s","4s","6s","7s","5z","5z"],{opp1},["7m","8m","9m","2p","3p","4p","5s","5s","9s","9s","4z","4z","6z"],["1m","1m","5m","5m","8p","8p","1s","9s","2z","3z","4z","6z","7z"]]}}"#
                ),
                r#"{"type":"tsumo","actor":0,"pai":"9m"}"#.to_string(),
                r#"{"type":"dahai","actor":0,"pai":"6s","tsumogiri":false}"#.to_string(),
                r#"{"type":"end_kyoku"}"#.to_string(),
                r#"{"type":"end_game"}"#.to_string(),
            ]
            .join("\n")
        };
        let (fa, ea) = review::convert_log_to_mjai_events(&mk_log(
            r#"["4m","5m","6m","1p","2p","3p","7p","8p","9p","1s","1s","7z","7z"]"#,
        ))
        .unwrap();
        let (fb, eb) = review::convert_log_to_mjai_events(&mk_log(
            r#"["1m","1m","9m","1p","1p","9p","9p","1s","1s","9s","9s","6z","7z"]"#,
        ))
        .unwrap();
        let ra = review::evaluate_game_review(
            fa,
            &ea,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        let rb = review::evaluate_game_review(
            fb,
            &eb,
            RulesetConfig::tenhou_hanchan(),
            "tenhou-hanchan",
            Some(0),
            &eng4_ora,
            InferenceGatingConfig::default(),
            None,
        )
        .unwrap();
        assert_eq!(ra.decisions.len(), 1);
        assert_eq!(
            ra.decisions[0].top_ai_action_id,
            rb.decisions[0].top_ai_action_id
        );
        assert_eq!(
            ra.decisions[0].ev_loss.to_bits(),
            rb.decisions[0].ev_loss.to_bits(),
            "Single-pass review leaked opponents' hidden hands into Q_oracle ev_loss!"
        );

        // 4. `[MED-06]` `riichi.dev` `"reach"` action mapping includes red-five Riichi families (5 & 7),
        //    `evaluate_v2_custom_mask` reuses `v2_last_output` without re-probing `v2_ring`, and
        //    fallback away from `"reach"` clears `v2_pending_riichi_dahai`!
        let reach_acts = riichi_dev::mjai_value_to_v2_actions(&json!({"type": "reach"}), None, 0);
        assert!(reach_acts.contains(&V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::RiichiTedashiRed
        )));
        assert!(reach_acts.contains(&V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::RiichiTsumogiriRed
        )));

        let mut sess = LiveMjaiSession::new(
            0,
            RulesetConfig::riichi_dev_openskill(),
            janri_core::RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
            None,
        );
        for line in [
            r#"{"type":"start_game","id":0,"names":["Hero","B","C","D"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5mr","6p","2s","3s","4s","6s","7s","5z","5z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
        ] {
            let ev: MjaiEvent = serde_json::from_str(line).unwrap();
            sess.ingest_event(&ev).unwrap();
        }
        let _ = sess.decide_response(&eng4_ora).unwrap();
        // Force a simulated pending Riichi discard, then trigger `build_riichi_dev_response_json_value`
        // fallback where `possible_actions` only permits `"dahai"` (no `"reach"`):
        let ring_steps_before = sess.debug_v2_ring_steps();
        *sess.v2_pending_riichi_dahai.borrow_mut() = Some(MjaiEvent::Dahai {
            actor: 0,
            pai: "5mr".to_string(),
            tsumogiri: false,
        });
        assert!(sess.debug_has_v2_pending_riichi_dahai());
        let allowed = vec![
            json!({"type": "dahai", "actor": 0, "pai": "5mr", "tsumogiri": false}),
            json!({"type": "dahai", "actor": 0, "pai": "8s", "tsumogiri": true}),
        ];
        let resp = riichi_dev::build_riichi_dev_response_json_value(
            &MjaiEvent::Reach { actor: 0 },
            &json!("req-1"),
            Some(&allowed),
            None,
            &sess,
            &eng4_ora,
        )
        .unwrap();
        assert_eq!(resp.get("type").and_then(|v| v.as_str()), Some("dahai"));
        assert!(
            !sess.debug_has_v2_pending_riichi_dahai(),
            "Fallback away from 'reach' MUST clear v2_pending_riichi_dahai!"
        );
        assert_eq!(
            sess.debug_v2_ring_steps(),
            ring_steps_before,
            "evaluate_v2_custom_mask must reuse cached v2_last_output without advancing v2_ring!"
        );
    }

    #[test]
    fn test_v2_multi_ruleset_probs_and_per_ruleset_eval_wall_sets() {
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
    }
