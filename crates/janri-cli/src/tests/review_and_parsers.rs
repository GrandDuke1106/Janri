use super::*;

#[test]
fn test_review_tenhou_xml_16bit_melds_and_text_json_html_reports() {
    // 1. Unit-test Tenhou 16-bit `<N m="..."/>` bitfield decoder across Chi, Pon, Kakan, Ankan, Daiminkan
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
    //    `<REACH step="1|2"/>`, `<DORA/>`, and `<AGARI/>` -> gzipped `.xml.gz` -> `evaluate_game_review`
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
    // - Seat 1 draws `N(121)` (`<U121/>`), discards `1p(36)` (`<E36/>`) -> Seat 0 Rons `1p(36)` (`<AGARI .../>`)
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

    // Verify all 3 report formats (`Text`, `Json`, `Html`).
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

    // Also test `tenhou.net/6` / Mahjong Soul simplified `{"title":..., "log": [...]}` JSON auto-detection.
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
        None, // Omitted `--seat` reviews all 4 seats.
        &eng,
        InferenceGatingConfig::default(),
        None,
    )
    .unwrap();
    assert!(ms_rep.summary.total_decisions >= 2);

    // 3. End-to-end `execute_cli` subcommands (`init-weights`, `bench`, `eval-duplicate`, `review --output`)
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

    // Verify `train-v2-vrpo` and `soup` CLI strip `ftt.q_oracle.*` by default unless `--keep-oracle-critic` is passed.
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
fn test_live_bot_ankan_ippatsu_sanma_review_and_search_anti_spoiler() {
    use janri_core::MjaiEvent;

    // 1. Live non-omniscient `LiveMjaiSession`:
    //    - Seat 1 (hidden hand `"?"`) declares `Reach` -> `Dahai` -> `ReachAccepted` (`is_ippatsu == true`).
    //    - Seat 2 (hidden hand `"?"`) declares red-five `Ankan` (`["5mr", "5m", "5m", "5m"]`).
    //    - Verify the `V2EntityObs` frame captured for `hero_seat = 0` preserves Seat 1's `is_ippatsu == 1`,
    //      pre-resolution `total_kans == 0`, AND Seat 2's red-five `Ankan` identically to `V2TableStepper`.
    let mut session = bot::LiveMjaiSession::new(
        0,
        RulesetConfig::tenhou_hanchan(),
        janri_core::RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        None,
    );
    ingest_mjai_lines(
        &mut session,
        &[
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
        ],
    );
    let frames = session.debug_v2_pending_frames();
    let (ankan_obs, ankan_mask) = frames.last().expect("Ankan must emit a V2 frame for hero");
    assert_eq!(*ankan_mask, janri_core::V2LegalMask::NOOP_ONLY);
    // Entity `35` (`rel = 1` = Seat 1), slot `6` (`is_ippatsu`) must be `1` (`V2_SEAT_OFFSETS[6] + 1`).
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

    // Once `Dora` arrives, the un-robbed Ankan resolves (`is_ippatsu` clears and `total_kans` becomes `1`).
    let dora_ev: MjaiEvent = serde_json::from_str(r#"{"type":"dora","dora_marker":"2z"}"#).unwrap();
    session.ingest_event(&dora_ev).unwrap();
    ref_ks.apply_live_mjai_event(&dora_ev).unwrap();
    assert!(!session.kyoku.as_ref().unwrap().players[1].is_ippatsu);
    assert_eq!(session.kyoku.as_ref().unwrap().total_kans, 1);

    // 2. 3P Sanma `evaluate_game_review` with `Q_oracle` + `MjaiEvent::None` + post-Pon `tsumogiri: true`:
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
    //    Two `.mjson` logs identical in all public events and Hero (`seat = 0`) draws/discards,
    //    differing only in opponents' hidden `tehais`, must produce 0-ULP identical review decisions
    let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg4_ora.num_players = 4;
    cfg4_ora.has_oracle_critic = true;
    let use_cuda = InferenceEngine::cuda_is_available();
    let eng4_ora =
        InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_407), use_cuda, false)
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
fn test_majsoul_dora_dedup_blind_single_pass_review_and_riichi_fallback() {
    use crate::bot::LiveMjaiSession;
    use janri_core::{MjaiEvent, V2Action, V2TileFamily};
    use serde_json::json;

    // 1. Majsoul JSON converter deduplicates cumulative `doras` across post-Kan
    //    `RecordDealTile` events AND tracks actual non-red `5p` in `RecordAnGangAddGang`.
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

    // Raw `liqi.proto` Majsoul JSON omitting `RecordDealTile.doras` still emits `Ankan` (`RecordAnGangAddGang.doras`)
    // and delayed `Daiminkan` (`RecordDiscardTile.doras`) Kan-dora indicators accurately.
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

    // 2. Single-pass `evaluate_game_review` (`search_cfg = None`) on an unstripped
    //    `has_oracle_critic = true` V2 model must be 100% blind by default (0-ULP invariant to opponents' hidden hands)
    let mut cfg4_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
    cfg4_ora.num_players = 4;
    cfg4_ora.has_oracle_critic = true;
    let use_cuda = InferenceEngine::cuda_is_available();
    let eng4_ora =
        InferenceEngine::from_weights(JanriWeights::init(cfg4_ora, 2_026_122_555), use_cuda, false)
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

    // 3. `riichi.dev` `"reach"` action mapping includes red-five Riichi families (5 & 7),
    //    `evaluate_v2_custom_mask` reuses `v2_last_output` without re-probing `v2_ring`, and
    //    fallback away from `"reach"` clears `v2_pending_riichi_dahai`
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
    ingest_mjai_lines(
        &mut sess,
        &[
            r#"{"type":"start_game","id":0,"names":["Hero","B","C","D"]}"#,
            r#"{"type":"start_kyoku","bakaze":"E","kyoku":1,"honba":0,"kyotaku":0,"oya":0,"dora_marker":"1z","scores":[25000,25000,25000,25000],"tehais":[["1m","2m","3m","4p","5mr","6p","2s","3s","4s","6s","7s","5z","5z"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"],["?","?","?","?","?","?","?","?","?","?","?","?","?"]]}"#,
            r#"{"type":"tsumo","actor":0,"pai":"8s"}"#,
        ],
    );
    let _ = sess.decide_response(&eng4_ora).unwrap();
    // Force a simulated pending Riichi discard, then trigger `build_riichi_dev_response_json_value`
    // fallback where `possible_actions` Only permits `"dahai"` (no `"reach"`):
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
