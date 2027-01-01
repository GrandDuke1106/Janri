use super::*;

#[test]
fn test_live_mjai_session_partial_info_two_step_reach_and_multi_kan_select() {
    // Part A: Partial-information `"?"` live stream + two-step `Reach -> ReachDiscard`.
    let mut w_reach = make_tiny_test_weights(101);
    if let Some(sp) = w_reach.get_mut("policy.special_fc2.bias") {
        sp.data[0] = 25.0; // Strongly prefer `37: Action::REACH` when legal.
    }
    let eng_reach = InferenceEngine::new_pure_cpu(w_reach);

    let mut session = LiveMjaiSession::new(
        0,
        RulesetConfig::tenhou_hanchan(),
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        None,
    );

    // `start_game` dynamically sets `hero_seat = 1`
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

    // Opponent 0 draws `"?"` and discards `"N"` (Hero cannot claim `"N"` -> must emit `None`, not premature discard).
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

    // Hero (seat 1) draws `"9p"` (non-winning tile; discarding `"9p"` preserves `1p/4p` tenpai).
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

    // Server echoes `{"type":"reach","actor":1}` back to request the Reach declaration discard.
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

    // Server echoes `Dahai` + `ReachAccepted`, and Opponent 2 `"?"` Chis from Opponent 1.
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

    // Part B: Two-Step `Kan -> KanSelect` internal micro-state resolution (`>= 2` Ankan quads).
    let mut w_kan = make_tiny_test_weights(202);
    if let Some(sp) = w_kan.get_mut("policy.special_fc2.bias") {
        sp.data[5] = 30.0; // `37 + 5 = 42` (`Action::KAN`) strongly preferred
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

    // A single `decide_response` call must chain `SelfTurn (Action::KAN)` -> `KanSelect`
    // and emit a single `MjaiEvent::Ankan`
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

    // Echoed `Ankan` + `Dora` Must yield `MjaiEvent::None` until Rinshan `Tsumo` arrives.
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

    // Also test `mjsonp` `hello -> join` + `serve_mjai_stream` over a local TCP socket.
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

    // 3a. `tsumogiri` boolean auto-alignment on `"dahai"` + single-layer top-level `"request_id"` check
    let cand_dahai = MjaiEvent::Dahai {
        actor: 1,
        pai: "S".into(),
        tsumogiri: false, // Local candidate says false, server's `possible_actions` requires true.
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

    // 3b. `consumed` aka & ordering alignment on `"pon"`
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

    // 3c. Zero-forfeit neural fallback when primary candidate (`Cut 1m`) is absent from `possible_actions`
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
        // Tied top score `[31400, 31400, 19600, 17600]`: Seat 0 gets Rank 1, Seat 1 (Hero) must get Rank 2.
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

    // Verify `<state_dir>/bot_e2e_77.validated` marker exists.
    let marker_file = state_dir.join("bot_e2e_77.validated");
    assert!(marker_file.is_file(), "validation marker was not written");

    // Verify `matches.jsonl` record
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
fn test_riichi_dev_protocol_hardening_and_lossless_fp32_default() {
    use crate::riichi_dev::decode_observation_bundle;

    // 1. `"hora"` (without `"pai"` on server) and `"ryukyoku"` (with custom server `"reason"`)
    //    Must match directly by `"type"` / `"actor"` and never fall back to raw policy probs.
    let mut w_pass_biased = make_tiny_test_weights(909);
    if let Some(sp) = w_pass_biased.get_mut("policy.special_fc2.bias") {
        sp.data[8] = 50.0; // Raw policy strongly prefers `PASS` over `HORA`, simulating a search override to `HORA`.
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

    // 2. Tolerant unknown extension event skipping + `riichienv` Tile136 (`16/52/88` red-five) embedded legal_actions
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

    // Incomplete/unrecognized embedded `legal_actions` Must be rejected (`None`), never treated as complete.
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

    // 3. Verify `--bf16` keeps `--save-bf16 = false` (lossless FP32 default), `train-v2` / `train-v2-rnad` aliases parse, and `make-shards` alias parses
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

    // 4. Verify `--strip-oracle-critic` conflicts with `--keep-oracle-critic`, and new `train-v1-ppo` / `soup` / search tuning flags parse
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
fn test_live_mjai_session_stamps_persisted_v2_eval_alpha_on_all_frames() {
    let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 9301)
        .strip_oracle_critic();
    w.config.v2_eval_alpha = 0.0012;
    let eng_low = InferenceEngine::new_pure_cpu(w.clone());

    let mut w_hi = w.clone();
    w_hi.config.v2_eval_alpha = 0.0030;
    let eng_hi = InferenceEngine::new_pure_cpu(w_hi);

    let rules = RulesetConfig::tenhou_hanchan();
    let cond = janri_core::V2RewardCond::from_rules(&rules);
    let setup_lines = [
        r#"{"type":"start_game","id":0,"names":["Hero","B","C","D"]}"#,
        r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5p","6p","2s","3s","4s","6s","7s","5z","5z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
        r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
    ];

    // 1. Passive `!actionable` flush + actionable decision must both stamp `0.0012` into `v2_ring`.
    let mut sess_low = LiveMjaiSession::new(
        0,
        rules,
        rules.rank_weights,
        InferenceGatingConfig::default(),
        None,
    );
    let mut sess_probe = LiveMjaiSession::new(
        0,
        rules,
        rules.rank_weights,
        InferenceGatingConfig::default(),
        None,
    );
    ingest_mjai_lines(&mut sess_low, &setup_lines);
    ingest_mjai_lines(&mut sess_probe, &setup_lines);
    let buffered_before = sess_low.debug_v2_pending_frames();
    assert!(!buffered_before.is_empty());
    let custom_mask = sess_probe.kyoku.as_ref().unwrap().legal_v2_actions(0);

    // Uncached `evaluate_v2_custom_mask` probe must stamp `eval_alpha = 0.0012`.
    let probe_low = sess_probe
        .evaluate_v2_custom_mask(&eng_low, custom_mask)
        .expect("probe should succeed");
    let probe_hi = sess_probe
        .evaluate_v2_custom_mask(&eng_hi, custom_mask)
        .expect("probe hi should succeed");

    // Reference ring built directly at `0.0012` must match `probe_low` identically.
    let mut ref_obs = buffered_before.last().unwrap().0;
    ref_obs.set_alpha(0.0012);
    let mut ref_ring = eng_low.v2_new_ring();
    for (o, m) in buffered_before
        .iter()
        .take(buffered_before.len().saturating_sub(1))
    {
        let mut stamped = *o;
        stamped.set_alpha(0.0012);
        let _ = eng_low.v2_forward_with_ring(&mut ref_ring, &stamped, None, *m, cond, true);
    }
    let ref_out =
        eng_low.v2_forward_with_ring(&mut ref_ring, &ref_obs, None, custom_mask, cond, true);
    for a in custom_mask.iter() {
        let i = a.index();
        assert_eq!(
            probe_low.policy_logits[i].to_bits(),
            ref_out.policy_logits[i].to_bits(),
            "evaluate_v2_custom_mask must match reference forward at v2_eval_alpha=0.0012"
        );
    }
    let max_diff_hi = custom_mask
        .iter()
        .map(|a| (probe_low.policy_logits[a.index()] - probe_hi.policy_logits[a.index()]).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_diff_hi > 1e-5,
        "expected distinct logits between v2_eval_alpha=0.0012 and 0.0030, got {max_diff_hi}"
    );

    // After `decide_response` on the actionable turn, `v2_last_output` matches `probe_low` bit-for-bit.
    let _ = sess_low.decide_response(&eng_low).unwrap();
    let cached = sess_low
        .evaluate_v2_custom_mask(&eng_low, custom_mask)
        .unwrap();
    for a in custom_mask.iter() {
        let i = a.index();
        assert_eq!(
            cached.policy_logits[i].to_bits(),
            ref_out.policy_logits[i].to_bits()
        );
    }

    // Flush passive opponent frames (including `!actionable` flush before hero's next draw)
    // and confirm subsequent `evaluate_v2_custom_mask` stays bit-exact with `0.0012`-stamped frames.
    let passive_seq = [
        r#"{"type":"dahai","actor":0,"pai":"8s","tsumogiri":true}"#,
        r#"{"type":"tsumo","actor":1,"pai":"?"}"#,
        r#"{"type":"dahai","actor":1,"pai":"1z","tsumogiri":true}"#,
    ];
    ingest_mjai_lines(&mut sess_low, &passive_seq);
    let passive_frames = sess_low.debug_v2_pending_frames();
    assert!(!passive_frames.is_empty());
    let _ = sess_low.decide_response(&eng_low).unwrap();

    for (o, m) in &passive_frames {
        let mut stamped = *o;
        stamped.set_alpha(0.0012);
        let _ = eng_low.v2_forward_with_ring(&mut ref_ring, &stamped, None, *m, cond, true);
    }
    let mut wrong_ring = eng_low.v2_new_ring();
    let mut first_obs = buffered_before.last().unwrap().0;
    first_obs.set_alpha(0.0012);
    let _ =
        eng_low.v2_forward_with_ring(&mut wrong_ring, &first_obs, None, custom_mask, cond, true);
    for (o, m) in &passive_frames {
        let _ = eng_low.v2_forward_with_ring(&mut wrong_ring, o, None, *m, cond, true);
    }

    let rest_of_turn = [
        r#"{"type":"tsumo","actor":2,"pai":"?"}"#,
        r#"{"type":"dahai","actor":2,"pai":"2z","tsumogiri":true}"#,
    ];
    ingest_mjai_lines(&mut sess_low, &rest_of_turn);
    let next_frames = sess_low.debug_v2_pending_frames();
    assert!(!next_frames.is_empty());
    let _ = sess_low.decide_response(&eng_low).unwrap();
    for (o, m) in &next_frames {
        let mut stamped = *o;
        stamped.set_alpha(0.0012);
        let _ = eng_low.v2_forward_with_ring(&mut ref_ring, &stamped, None, *m, cond, true);
        let _ = eng_low.v2_forward_with_ring(&mut wrong_ring, o, None, *m, cond, true);
    }
    let turn_to_hero = [
        r#"{"type":"tsumo","actor":3,"pai":"?"}"#,
        r#"{"type":"dahai","actor":3,"pai":"3z","tsumogiri":true}"#,
    ];
    for line in turn_to_hero {
        let ev: MjaiEvent = serde_json::from_str(line).unwrap();
        sess_low.ingest_event(&ev).unwrap();
    }
    let s3_frames = sess_low.debug_v2_pending_frames();
    assert!(!s3_frames.is_empty());
    let _ = sess_low.decide_response(&eng_low).unwrap();
    for (o, m) in &s3_frames {
        let mut stamped = *o;
        stamped.set_alpha(0.0012);
        let _ = eng_low.v2_forward_with_ring(&mut ref_ring, &stamped, None, *m, cond, true);
        let _ = eng_low.v2_forward_with_ring(&mut wrong_ring, o, None, *m, cond, true);
    }
    let next_tsumo: MjaiEvent =
        serde_json::from_str(r#"{"type":"tsumo","actor":0,"pai":"9s"}"#).unwrap();
    sess_low.ingest_event(&next_tsumo).unwrap();
    let next_mask = sess_low.kyoku.as_ref().unwrap().legal_v2_actions(0);
    let next_obs_list = sess_low.debug_v2_pending_frames();
    assert!(!next_obs_list.is_empty());
    let mut next_obs_ref = next_obs_list.last().unwrap().0;
    next_obs_ref.set_alpha(0.0012);
    let actual_next = sess_low
        .evaluate_v2_custom_mask(&eng_low, next_mask)
        .unwrap();
    let expected_next =
        eng_low.v2_forward_with_ring(&mut ref_ring, &next_obs_ref, None, next_mask, cond, true);
    let wrong_next =
        eng_low.v2_forward_with_ring(&mut wrong_ring, &next_obs_ref, None, next_mask, cond, true);
    let mut diff_wrong = 0.0f32;
    for a in next_mask.iter() {
        let i = a.index();
        assert_eq!(
            actual_next.policy_logits[i].to_bits(),
            expected_next.policy_logits[i].to_bits(),
            "passive frame in v2_ring must have been stamped with 0.0012"
        );
        diff_wrong =
            diff_wrong.max((actual_next.policy_logits[i] - wrong_next.policy_logits[i]).abs());
    }
    assert!(
        diff_wrong > 1e-5,
        "passive frame temperature must affect subsequent KV-cached logits (diff={diff_wrong})"
    );
}
