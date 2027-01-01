use super::*;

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

    // 2) `init-weights --generation v1 --sanma` Must fail (V1 is 4P-only); V2 4P & V2 3P succeed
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
    // Bias global slot 2 (`682: KITA`) strongly positive to verify live bot `{"type":"kita"}` emission.
    w_sanma_kita
        .get_mut("ftt.readout.global.bias")
        .expect("ftt.readout.global.bias")
        .data[2] = 30.0;
    w_sanma_kita
        .save_safetensors(&sanma_init_v2, SafetensorsDtype::F32, true)
        .unwrap();

    // 3) Live 3-player Sanma `mjai` bot session (`"nuki"` ingestion + `"kita"` emission + `riichi.dev` alignment)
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

    // Verify `riichi.dev` zero-forfeit alignment between `"kita"` and server `"nuki"` + `V2RingHistory::probe` fallback.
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

    // 4) Full CLI `train-v2-vrpo --sanma --init-weights <4p_v2>` -> auto-detected `eval-duplicate` -> `soup` -> `review` -> `bench`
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

    // Evaluating a 3P Challenger on an explicit 4P `--ruleset` Must be rejected.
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

    // Omitting `--ruleset` and `--sanma` auto-detects 3-seat cyclic duplicate (`1 seed * 3 seats = 3 games`).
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

    // `soup` auto-detects 3P Sanma from `ckpt_dir` tail checkpoints without `--sanma`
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

    // `review` auto-detects 3P Sanma `.mjson` with `"kita"` + `--search-worlds 2`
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

    // `bench --weights <soup_3p>` auto-detects 3P Sanma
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
    //    AND `who=2` Pon from Shimocha `seat 0` (`from_rel = 1`) + Kita (`bit 5 = 1`): must never produce `target = 3`.
    let make_pon_m = |tile34: u16, called_pos: u16, unused_copy: u16, from_rel: u16| -> u16 {
        ((tile34 * 3 + called_pos) << 9) | (unused_copy << 5) | (1 << 3) | (from_rel & 3)
    };
    let m_kita_120: u16 = (120u16 << 8) | (1 << 5); // Tile136(120) = 4z (`N`)
    let m_pon_0_from_2 = make_pon_m(27, 0, 3, 3); // East (`27`), who=0 calling from Kamicha (`from_rel=3` -> seat 2)
    let m_pon_2_from_0 = make_pon_m(28, 0, 3, 1); // South (`28`), who=2 calling from Shimocha (`from_rel=1` -> seat 0)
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
    //    AND 3-player Majsoul `RecordNewRound` JSON (`3` accounts -> 3-player `StartGame`).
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
    //    Seat 1 declares un-robbed `Kita` -> Seat 0's captured `Claim/NOOP` frame must preserve `is_ippatsu == 1`,
    //    and `is_ippatsu` clears to `false` immediately after `ingest_event` resolves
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
    // Seat 0 (`entity 34`), slot 6 (`is_ippatsu`) must be `1` during the Kita claim frame.
    assert_eq!(last_obs.cells[34][6], janri_obs::V2_SEAT_OFFSETS[6] + 1);
    // And after `ingest_event` resolved the unclaimable Kita, `is_ippatsu` is cleared immediately.
    assert!(!omni_sess.kyoku.as_ref().unwrap().players[0].is_ippatsu);

    // 4. `select_v2_greedy_with_gating` All-Last `--minogashi-gate`:
    //    - Last-place Dealer (`oya == hero_seat`) winning a cheap Ron triggers Renchan -> must not suppress Ron
    //    - Last-place Non-Dealer winning a cheap Ron that terminates game in 3rd -> must suppress Ron to `PASS`
    let build_south3_claim_ks = |oya: u8, scores: [i32; 4], hero: u8| -> janri_core::KyokuState {
        let mut pls: [janri_core::PlayerState; 4] = Default::default();
        // Hero holds `234p 567p 234s 67s 11z` (Tanyao if `67s` wins on `5s`, wait: `11z` blocks Tanyao. Use `22s` pair -> Tanyao 1-han 30-fu = 1000/1500)
        pls[hero as usize].hand =
            janri_shanten::HandCounts::from_tenhou_str("234567p2223467s").unwrap();
        for (s, pl) in pls.iter_mut().enumerate().take(3) {
            if s != hero as usize {
                pl.hand = janri_shanten::HandCounts::from_tenhou_str("19m19p19s1234567z").unwrap();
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
            janri_shanten::Tile34(22), // 5s (ordinary) -> 1-han Tanyao 1000/1500 pts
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
    // Case A: Hero is `seat 2` = `oya` (last-place dealer with `20,000` vs `45,000 / 40,000`) -> Renchan, keep Ron.
    let ks_dealer_last = build_south3_claim_ks(2, [45_000, 40_000, 20_000, 0], 2);
    let mask_dl = ks_dealer_last.legal_v2_actions(2);
    assert!(mask_dl.contains(ron_5s) && mask_dl.contains(janri_core::V2Action::PASS));
    assert_eq!(
        bot::select_v2_greedy_with_gating(&ks_dealer_last, 2, mask_dl, &fake_out, minogashi_gating),
        ron_5s
    );
    // Case B: Hero is `seat 1` != `oya` (`oya = 2`), scores `[45_000, 20_000, 40_000, 0]` (game terminates & locks 3rd) -> PASS.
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
    // Case C: Hero is `seat 1` != `oya` (`oya = 2`), scores `[36_000, 33_000, 36_000, 0]` (`max < 40,000` -> enters West-1) -> keep Ron.
    let ks_west_ext = build_south3_claim_ks(2, [36_000, 33_000, 36_000, 0], 1);
    let mask_we = ks_west_ext.legal_v2_actions(1);
    assert_eq!(
        bot::select_v2_greedy_with_gating(&ks_west_ext, 1, mask_we, &fake_out, minogashi_gating),
        ron_5s
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn test_sanma_cli_aliases_target_mod3_html_and_net6_kita_kandora() {
    use crate::cli_args::parse_ruleset_name;
    use crate::review::{
        DecisionReview, ReviewReport, ReviewSummary, convert_log_to_mjai_events, render_review_html,
    };
    use crate::riichi_dev::decode_observation_bundle_for_players;
    use base64::Engine as _;
    use base64::engine::general_purpose::STANDARD;
    use janri_core::{MjaiEvent, RulesetConfig};

    let ms_maru = parse_ruleset_name("majsoul-sanma-marudori").unwrap();
    assert_eq!(ms_maru, RulesetConfig::mahjong_soul_sanma_marudori());
    assert!(!ms_maru.tsumo_loss);
    assert!((ms_maru.point_bonus_per_10k - 0.08).abs() < 1e-6);

    // Omitted `target` for actor 0 in 3P Sanma must wrap mod 3 -> seat 2 (never dummy seat 3).
    let obs_json = serde_json::json!({
        "player_id": 0,
        "events": [],
        "possible_actions": [{"action_type": "pon", "actor": 0, "tile": "1p", "consume_tiles": ["1p", "1p"]}]
    });
    let (_, _, emb) =
        decode_observation_bundle_for_players(&STANDARD.encode(obs_json.to_string()), 0, 3)
            .unwrap();
    let pon = emb.unwrap().into_iter().next().unwrap();
    assert_eq!(pon.get("target").and_then(|v| v.as_u64()), Some(2));

    // Tenhou `net6` Sanma log: Daiminkan draws rinshan `4z` (44), immediately chains Kita (`"44n"`).
    // Pending kan-dora (`doras[1]`) must be flushed!
    let net6_no_dora = serde_json::json!({
        "title": ["三麻鳳凰", "00b9"],
        "name": ["A", "B", "C"],
        "rule": {"aka51": 0, "aka52": 1, "aka53": 1, "disp": "三鳳南喰赤"},
        "log": [[
            [0, 0, 0],
            [35000, 35000, 35000],
            [11, 19], [],
            [11,11,11,22,22,22,23,23,23,24,24,24,25], [19, 25], [19, 25],
            [19,19,19,21,21,21,31,31,31,32,32,32,41], ["191919m19", 44, 33], [0, "44n", 33],
            [28,28,28,29,29,29,26,26,26,27,27,27,42], [27], [27],
            ["流局"]
        ]]
    });
    let (_fmt, evs) = convert_log_to_mjai_events(&net6_no_dora.to_string()).unwrap();
    let tsumo_n_pos = evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Tsumo { actor: 1, pai } if pai == "N"))
        .expect("expected Tsumo(N) for seat 1");
    let kita_pos = evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Kita { actor: 1, .. }))
        .expect("expected Kita for seat 1");
    let dora_pos = evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Dora { dora_marker } if dora_marker == "9m"))
        .expect("expected Dora(9m) after chained Daiminkan -> Kita");
    assert!(
        tsumo_n_pos < kita_pos && kita_pos < dora_pos,
        "Daiminkan -> Kita must emit [Tsumo(N), Kita(N), Dora(9m)] in order! events={evs:?}"
    );

    // End-to-end `evaluate_game_review` on seat 1 must preserve the Kita (682) decision,
    // and seat 0's Rob-Kita claim frame must NOT see premature kan-dora ("9m").
    let sanma_w = JanriWeights::init(ModelConfig::tiny_sanma_smoke(), 20270109);
    let sanma_eng = InferenceEngine::new_pure_cpu(sanma_w);
    let rep_seat1 = crate::review::evaluate_game_review(
        _fmt,
        &evs,
        RulesetConfig::tenhou_sanma_hanchan(),
        "tenhou-sanma-hanchan",
        Some(1),
        &sanma_eng,
        InferenceGatingConfig::default(),
        None,
    )
    .unwrap();
    assert!(
        rep_seat1
            .decisions
            .iter()
            .any(|d| d.seat == 1 && d.player_action_id == 682),
        "evaluate_game_review must not drop seat 1's Kita decision after Daiminkan! decisions={:?}",
        rep_seat1
            .decisions
            .iter()
            .map(|d| (d.seat, d.player_action_id, &d.player_action_label))
            .collect::<Vec<_>>()
    );
    let rep_seat0 = crate::review::evaluate_game_review(
        _fmt,
        &evs,
        RulesetConfig::tenhou_sanma_hanchan(),
        "tenhou-sanma-hanchan",
        Some(0),
        &sanma_eng,
        InferenceGatingConfig::default(),
        None,
    )
    .unwrap();
    for d in &rep_seat0.decisions {
        if d.phase_kind.contains("Claim") {
            assert_eq!(
                d.dora_indicators.len(),
                1,
                "Rob-Kita claim frame must not leak premature kan-dora! frame={d:?}"
            );
        }
    }

    // Majsoul Sanma `RecordChiPengGang(Daiminkan) -> RecordDealTile("4z") -> RecordBaBei(doras=["1m","9m"])`
    // must likewise emit `Kita` BEFORE `Dora("9m")`.
    let ms_kita_dora = serde_json::json!({
        "head": { "uuid": "ms-kita-order" },
        "accounts": [
            { "seat": 0, "nickname": "A" },
            { "seat": 1, "nickname": "B" },
            { "seat": 2, "nickname": "C" }
        ],
        "actions": [
            {
                "name": "RecordNewRound",
                "data": {
                    "chang": 0, "ju": 0, "ben": 0, "liqibang": 0,
                    "doras": ["1m"],
                    "scores": [35000, 35000, 35000],
                    "tiles0": ["1m","1m","1m","2p","2p","2p","3p","3p","3p","4p","4p","4p","5p","9m"],
                    "tiles1": ["9m","9m","9m","1p","1p","1p","1s","1s","1s","2s","2s","2s","1z"],
                    "tiles2": ["2p","3p","4p","5p","6p","7p","8p","6s","7s","8s","2z","2z","3z"]
                }
            },
            { "name": "RecordDiscardTile", "data": { "seat": 0, "tile": "9m", "moqie": true, "is_liqi": false } },
            { "name": "RecordChiPengGang", "data": { "seat": 1, "type": 2, "tiles": ["9m","9m","9m","9m"], "froms": [1,1,1,0] } },
            { "name": "RecordDealTile", "data": { "seat": 1, "tile": "4z", "doras": ["1m"] } },
            { "name": "RecordBaBei", "data": { "seat": 1, "doras": ["1m", "9m"] } },
            { "name": "RecordNoTile", "data": {} }
        ]
    });
    let (_ms_fmt, ms_evs) = convert_log_to_mjai_events(&ms_kita_dora.to_string()).unwrap();
    let ms_tsumo_n = ms_evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Tsumo { actor: 1, pai } if pai == "N"))
        .expect("expected Majsoul Tsumo(N)");
    let ms_kita = ms_evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Kita { actor: 1, .. }))
        .expect("expected Majsoul Kita");
    let ms_dora = ms_evs
        .iter()
        .position(|e| matches!(e, MjaiEvent::Dora { dora_marker } if dora_marker == "9m"))
        .expect("expected Majsoul Dora(9m)");
    assert!(
        ms_tsumo_n < ms_kita && ms_kita < ms_dora,
        "Majsoul RecordBaBei must emit [Tsumo(N), Kita(N), Dora(9m)] in order! events={ms_evs:?}"
    );

    // `LiveMjaiSession::reset_game` must reject mismatched 3P/4P `names` while allowing empty `names`.
    let mut sess_4p = bot::LiveMjaiSession::new(
        0,
        RulesetConfig::tenhou_hanchan(),
        janri_core::RankWeights::TENHOU,
        InferenceGatingConfig::default(),
        None,
    );
    assert!(
        sess_4p
            .reset_game(Some(0), vec!["A".into(), "B".into(), "C".into()], None)
            .is_err()
    );
    assert!(sess_4p.reset_game(Some(0), Vec::new(), None).is_ok());
    let mut sess_3p = bot::LiveMjaiSession::new(
        0,
        RulesetConfig::tenhou_sanma_hanchan(),
        janri_core::RankWeights::TENHOU_SANMA,
        InferenceGatingConfig::default(),
        None,
    );
    assert!(
        sess_3p
            .reset_game(
                Some(0),
                vec!["A".into(), "B".into(), "C".into(), "D".into()],
                None
            )
            .is_err()
    );
    assert!(sess_3p.reset_game(Some(0), Vec::new(), None).is_ok());

    // Sanma HTML and text review reports must omit dummy 3rd opponent (`opp_wait_probs[2] = 0.99`)
    // and HTML must render `Kamicha (+2)` without 4P labels `Toimen (+2)` / `Kamicha (+3)`.
    let report = ReviewReport {
        source_format: crate::review::DetectedLogFormat::MjaiJsonl,
        ruleset_name: "tenhou-sanma-hanchan".to_string(),
        rank_weights: janri_core::RankWeights::TENHOU_SANMA.0,
        player_names: vec!["A".into(), "B".into(), "C".into()],
        reviewed_seat: Some(0),
        total_kyokus: 1,
        summary: ReviewSummary {
            total_decisions: 1,
            top1_matches: 0,
            top2_matches: 1,
            top1_match_rate: 0.0,
            top2_match_rate: 1.0,
            mean_ev_loss: 0.1,
            optimal_count: 0,
            inaccuracy_count: 1,
            mistake_count: 0,
            blunder_count: 0,
            rating_score: 90.0,
        },
        kyokus: Vec::new(),
        decisions: vec![DecisionReview {
            decision_index: 0,
            kyoku_index: 0,
            kyoku_label: "E1".to_string(),
            turn: 1,
            seat: 0,
            phase_kind: "SelfTurn".to_string(),
            at_kan_select: false,
            at_reach_discard: false,
            hand_str: "19m123456p1234s4z".to_string(),
            dora_indicators: vec!["1m".to_string()],
            scores: [35_000, 35_000, 35_000, 0],
            v_dp: [0.0; 4],
            player_action_id: 682,
            player_action_label: "Kita(N)".to_string(),
            player_prob: 0.9,
            player_q_value: 0.1,
            top_ai_action_id: 682,
            top_ai_action_label: "Kita(N)".to_string(),
            top_ai_prob: 0.9,
            top_ai_q_value: 0.1,
            is_top1_match: false,
            is_top2_match: true,
            expected_utility: 0.0,
            rank_probs: [0.4, 0.35, 0.25, 0.0],
            ev_loss: 0.1,
            severity: crate::review::BlunderSeverity::Inaccuracy,
            candidates: Vec::new(),
            opp_wait_probs: [vec![0.1; 34], vec![0.2; 34], vec![0.99; 34]],
            search_worlds_evaluated: 0,
        }],
    };
    let html = render_review_html(&report);
    assert!(html.contains("Kamicha (+2)"));
    assert!(!html.contains("Toimen (+2)"));
    assert!(!html.contains("Kamicha (+3)"));
    assert!(html.contains("[40% / 35% / 25%]"));
    let text = crate::review::render_review_text(&report);
    assert!(
        !text.contains("99.0%"),
        "text report leaked opp_wait_probs[2]: {text}"
    );
    assert!(
        text.contains("20.0%"),
        "expected peak active opp wait 20.0% in text report: {text}"
    );
}
