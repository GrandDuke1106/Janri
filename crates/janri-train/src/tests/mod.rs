//! Unit, mathematical invariant, and end-to-end pipeline tests for `janri-train`.

#![allow(
    clippy::field_reassign_with_default,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::type_complexity
)]

pub(super) use super::*;
pub(super) use crate::v2_shard::{permute_v2_action_s3, permute_v2_legal_mask_s3};
#[cfg(feature = "libtorch")]
pub(super) use crate::v2_vrpo::hash_v2_non_actor_tensors;
pub(super) use flate2::Compression;
pub(super) use flate2::write::GzEncoder;
#[cfg(feature = "libtorch")]
pub(super) use janri_arena::sha256_hex;
pub(super) use janri_arena::{PlayerEpisode, StepRecord, compute_terminal_v5};
pub(super) use janri_core::{
    Action, DecisionPhase, DrawReason, GameState, GameVerifyStatus, KyokuOutcome, KyokuState,
    LegalActionMask, MjaiEvent, NUM_ACTIONS, NUM_V2_ACTIONS, PlayerState, RankWeights,
    RulesetConfig, V2Action, V2LegalMask, V2RewardCond, V2TableStepper, Wall,
    action_to_mjai_response, verify_mjai_stream,
};
#[cfg(feature = "libtorch")]
pub(super) use janri_nn::V2MuonAdamwConfig;
pub(super) use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    OptimGroupConfig, ParamTensor, PureCpuEngine, PureCpuSmokeTrainer, SafetensorsDtype,
    TrainEngine, V2_DEFAULT_EVAL_ALPHA, V2_LEGACY_CONT_DIM, V2GlobalDenoms, V2RingHistory,
    V2SeqEvalMicroBatch, V2SeqTrainMicroBatch, V2TrainMode, V3_CELL_CLONE_PAIRS, V3_CELL_ZERO_IDS,
};
pub(super) use janri_obs::{
    NUM_TILE_TOKENS, PublicObs, TABLE_OBS_DIM, V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS,
    V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs,
    V2OracleHandsView, V2OracleObs, encode_table_obs, permute_action_logits, permute_tile34,
    permute_v2_entity_obs, permute_v2_oracle_obs_s3, suit_permutations_for_players,
};
pub(super) use janri_shanten::{HandCounts, Tile34};
pub(super) use rand::prelude::*;
pub(super) use rand_chacha::ChaCha8Rng;
pub(super) use std::collections::BTreeSet;
pub(super) use std::io::Write;
pub(super) use std::path::PathBuf;

mod sanma;
mod v1_pipeline;
mod v2_shards_and_sl;
mod v3_architecture_invariants;
mod vrpo_pipeline;
mod vrpo_targets_and_qre;

pub(super) fn unique_test_dir(tag: &str) -> PathBuf {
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

pub(super) fn bakaze_str(round_wind: u8) -> String {
    match round_wind {
        0 => "E",
        1 => "S",
        2 => "W",
        _ => "N",
    }
    .to_string()
}

pub(super) fn draw_reason_mjai(reason: DrawReason) -> Option<String> {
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
pub(super) fn generate_verified_complete_mjson_game(seed: u64, rules: RulesetConfig) -> String {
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
            let prev_riichi: [bool; 4] = std::array::from_fn(|s| game.kyoku.players[s].is_riichi);
            let prev_melds: [usize; 4] = std::array::from_fn(|s| game.kyoku.players[s].melds.len());

            match game.kyoku.phase {
                DecisionPhase::SelfTurn { actor }
                | DecisionPhase::ReachDiscard { actor }
                | DecisionPhase::MeldDiscard { actor }
                | DecisionPhase::KanSelect { actor } => {
                    let mask = game.kyoku.legal_actions(actor);
                    // Prefer Hora > Reach > Kan > random legal action so rich two-step states occur.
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
                            // Defer MjaiEvent::Ankan/Kakan until second-step KanSelect picks the tile.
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
                    let mut claim_ev_for_seat: [Option<MjaiEvent>; 4] = [None, None, None, None];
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
                            // Note: if ReachAccepted & Dora also triggered before meld, emit ReachAccepted & Dora first.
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
                                let ind_c = wall_ref_dora_card(&wall_ref, rules, di);
                                events.push(MjaiEvent::Dora { dora_marker: ind_c });
                            }
                            events.push(ev);
                            // If Daiminkan immediately drew a rinshan tile into `SelfTurn`, emit `Tsumo`.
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
                let ind_c = wall_ref_dora_card(&wall_ref, rules, di);
                events.push(MjaiEvent::Dora { dora_marker: ind_c });
            }

            // If phase transitioned into a new `SelfTurn` (either normal live draw or rinshan draw), emit `Tsumo`.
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

    // Prove 100% protocol conformance against `janri_core::verify_mjai_stream`.
    let status = verify_mjai_stream(out.as_bytes(), rules)
        .expect("synthetic complete .mjson game must pass verify_mjai_stream with 0 errors");
    assert!(
        matches!(status, GameVerifyStatus::Verified { .. }),
        "expected Verified status, got {status:?}"
    );
    out
}

pub(super) fn extract_ura_strings(base_wall: &Wall, revealed_dora_count: usize) -> Vec<String> {
    let mut w = base_wall.clone();
    while w.dora_indicators().len() < revealed_dora_count {
        let _ = w.reveal_next_dora();
    }
    w.ura_dora_indicators()
        .into_iter()
        .map(|t| t.to_mjai_str(false).to_string())
        .collect()
}

pub(super) fn generate_verified_complete_sanma_mjson_game(
    seed: u64,
    rules: RulesetConfig,
) -> String {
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
            let prev_riichi: [bool; 3] = std::array::from_fn(|s| game.kyoku.players[s].is_riichi);
            let prev_melds: [usize; 3] = std::array::from_fn(|s| game.kyoku.players[s].melds.len());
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
                    let ind_c = wall_ref_dora_card(&wall_ref, rules, di);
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
                            assert!(stepper.submit_v2_action(&mut game.kyoku, s, V2Action::NOOP));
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
                                let calls: Vec<V2Action> =
                                    all_c.into_iter().filter(|&a| a != V2Action::PASS).collect();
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
                                let ind_c = wall_ref_dora_card(&wall_ref, rules, di);
                                lines.push(
                                    serde_json::to_string(&MjaiEvent::Dora { dora_marker: ind_c })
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
                let ind_c = wall_ref_dora_card(&wall_ref, rules, di);
                lines.push(serde_json::to_string(&MjaiEvent::Dora { dora_marker: ind_c }).unwrap());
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

pub(super) fn extract_sanma_ura_strings(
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

pub(super) fn wall_ref_dora_card(
    base_wall: &Wall,
    rules: RulesetConfig,
    dora_idx: usize,
) -> String {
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

pub(super) fn make_fast_compact_kyoku(
    rules: RulesetConfig,
    seed: u64,
) -> crate::v2_shard::V2CompactKyoku {
    use janri_core::{SeatGameHistory, V2TableStepper};
    let p_cnt = rules.active_players();
    let wall = Wall::from_seed_for_players(seed, 0, p_cnt as u8);
    let wall_tiles = wall.raw_tiles().map(|t| t.0);
    let start_scores = if p_cnt == 3 {
        [35_000, 35_000, 35_000, 0]
    } else {
        [25_000; 4]
    };
    let mut ks = janri_core::KyokuState::new_with_wall(rules, 0, 0, 0, 0, start_scores, wall);
    let mut stepper = V2TableStepper::new(&ks, [true; 4]);
    let mut active_actions = Vec::new();
    while ks.phase != DecisionPhase::Finished {
        let pm = stepper.pending_v2_frames_mask();
        let mut tick_acts: [Option<(janri_core::V2Action, bool)>; 4] = [None; 4];
        for s in 0..p_cnt {
            if (pm & (1u8 << s)) != 0 {
                let m = stepper.pending_v2_legal_mask(&ks, s as u8);
                let act = if m.contains(janri_core::V2Action::PASS) {
                    janri_core::V2Action::PASS
                } else {
                    m.first_action().unwrap()
                };
                let forced = m.is_forced();
                if !forced {
                    active_actions.push(act.0);
                }
                tick_acts[s] = Some((act, forced));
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
    crate::v2_shard::V2CompactKyoku {
        round_wind: 0,
        kyoku_idx: 0,
        honba: 0,
        kyotaku: 0,
        start_scores,
        post_scores: ks.scores,
        post_kyotaku: ks.kyotaku,
        pre_table_history: [SeatGameHistory::default(); 4],
        wall_tiles,
        active_actions,
    }
}

const REAL_V2_SL_CKPT_REL: &str =
    "../../checkpoints/openbayes_v2_backup/janri_v2_sl_ckpt/v2_sl_best.safetensors";

pub(super) fn real_v2_sl_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(REAL_V2_SL_CKPT_REL)
}

#[cfg(feature = "libtorch")]
pub(super) fn hash_v2_actor_tensors(weights: &JanriWeights) -> String {
    let mut raw_bytes: Vec<u8> = Vec::with_capacity(1024 * 1024);
    for pt in &weights.tensors {
        if !JanriWeights::is_v2_actor_param(&pt.name) {
            continue;
        }
        raw_bytes.extend_from_slice(pt.name.as_bytes());
        raw_bytes.push(0);
        for &d in &pt.shape {
            raw_bytes.extend_from_slice(&(d as u64).to_le_bytes());
        }
        for &v in &pt.data {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    sha256_hex(&raw_bytes)
}

/// Build an exact un-upgraded zero-padded shape bridge around a raw `v2_arch_version = 2`
/// checkpoint (`310` tensors -> `311` tensors) with zero bias absorption, zero cell cloning,
/// zero column clearing, and zero random re-init.
/// At `cond_in = [0; 6]` and `obs_v2.cont[38][8] = sqrt(3.5)`, every output of `PureCpuEngine`
/// on this bridge equals the original pre-upgrade `v2` forward pass bit-for-bit.
pub(super) fn raw_v2_to_shape_bridge(raw: &JanriWeights) -> JanriWeights {
    assert_eq!(raw.config.v2_arch_version, 2);
    let mut out = raw.clone();
    out.config.v2_arch_version = 3;

    let d = out.config.d_model;
    let cd = out.config.cond_dim;
    let od = out.config.oracle_dim;
    let mid_d = (d / 2).max(32);

    // 1. Zero-pad `cont_{tile,seat,reg}.weight` from [rows, 16] -> [rows, 24] without modifying 0..16.
    for pfx in ["ftt.embed", "ftt.q_oracle.embed"] {
        for sub in ["cont_tile", "cont_seat", "cont_reg"] {
            let wn = format!("{pfx}.{sub}.weight");
            let wt = out.get_mut(&wn).unwrap();
            let rows = wt.shape[0];
            assert_eq!(wt.shape, vec![rows, V2_LEGACY_CONT_DIM]);
            let mut nw = vec![0.0f32; rows * V2_CONT_DIM];
            for r in 0..rows {
                nw[r * V2_CONT_DIM..r * V2_CONT_DIM + V2_LEGACY_CONT_DIM].copy_from_slice(
                    &wt.data[r * V2_LEGACY_CONT_DIM..(r + 1) * V2_LEGACY_CONT_DIM],
                );
            }
            wt.shape = vec![rows, V2_CONT_DIM];
            wt.data = nw;
        }
    }

    // 2. Zero-pad `cond.fc1.weight` [cd, 5] -> [cd, 6] and clone padded Actor cond into `critic_cond`.
    let mut actor_cond_padded = Vec::new();
    for wn in ["ftt.cond.fc1.weight", "ftt.q_oracle.cond.fc1.weight"] {
        let wt = out.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![cd, 5]);
        let mut nw = vec![0.0f32; cd * 6];
        for r in 0..cd {
            nw[r * 6..r * 6 + 5].copy_from_slice(&wt.data[r * 5..(r + 1) * 5]);
        }
        wt.shape = vec![cd, 6];
        wt.data = nw.clone();
        if wn == "ftt.cond.fc1.weight" {
            actor_cond_padded = nw;
        }
    }
    let pos = out
        .tensors
        .iter()
        .position(|t| t.name == "ftt.cond.fc1.weight")
        .unwrap();
    out.tensors.insert(
        pos + 1,
        ParamTensor {
            name: "ftt.critic_cond.fc1.weight".to_string(),
            shape: vec![cd, 6],
            data: actor_cond_padded,
        },
    );
    let mut out = JanriWeights::from_tensors(out.config, out.tensors).unwrap();

    // 3. Zero-pad readout heads' 5th value channel (row 4).
    let pad_4_to_5 = |w: &mut JanriWeights, wn: &str, bn: &str, cols: usize| {
        let wt = w.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![4, cols]);
        let mut nw = vec![0.0f32; 5 * cols];
        nw[..4 * cols].copy_from_slice(&wt.data);
        wt.shape = vec![5, cols];
        wt.data = nw;

        let bt = w.get_mut(bn).unwrap();
        assert_eq!(bt.shape, vec![4]);
        bt.shape = vec![5];
        bt.data.push(0.0);
    };
    pad_4_to_5(
        &mut out,
        "ftt.pub_value.fc2.weight",
        "ftt.pub_value.fc2.bias",
        mid_d,
    );
    pad_4_to_5(
        &mut out,
        "ftt.table_value.fc3.weight",
        "ftt.table_value.fc3.bias",
        mid_d,
    );
    pad_4_to_5(
        &mut out,
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.v_fc2.bias",
        od,
    );

    let pad_a_4_to_5 = |w: &mut JanriWeights, wn: &str, bn: &str, actions: usize| {
        let wt = w.get_mut(wn).unwrap();
        assert_eq!(wt.shape, vec![actions * 16, od]);
        let mut nw = vec![0.0f32; actions * 20 * od];
        for a in 0..actions {
            for rel in 0..4 {
                for r in 0..4 {
                    let src_row = a * 16 + rel * 4 + r;
                    let dst_row = a * 20 + rel * 5 + r;
                    nw[dst_row * od..(dst_row + 1) * od]
                        .copy_from_slice(&wt.data[src_row * od..(src_row + 1) * od]);
                }
            }
        }
        wt.shape = vec![actions * 20, od];
        wt.data = nw;

        let bt = w.get_mut(bn).unwrap();
        assert_eq!(bt.shape, vec![actions * 16]);
        let mut nb = vec![0.0f32; actions * 20];
        for a in 0..actions {
            for rel in 0..4 {
                for r in 0..4 {
                    nb[a * 20 + rel * 5 + r] = bt.data[a * 16 + rel * 4 + r];
                }
            }
        }
        bt.shape = vec![actions * 20];
        bt.data = nb;
    };
    pad_a_4_to_5(
        &mut out,
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_tile.bias",
        20,
    );
    pad_a_4_to_5(
        &mut out,
        "ftt.q_oracle.a_global.weight",
        "ftt.q_oracle.a_global.bias",
        4,
    );

    out
}

/// Generate `count` valid random frames (mix of 14-tile discard & 13-tile claim/passive frames).
pub(super) fn sample_frames(
    rules: RulesetConfig,
    cond: V2RewardCond,
    count: usize,
    seed: u64,
) -> Vec<(V2EntityObs, V2OracleObs, V2LegalMask, [f32; TABLE_OBS_DIM])> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let p_cnt = rules.active_players();
    let mut out = Vec::with_capacity(count);
    let mut game_idx = 0u64;
    while out.len() < count {
        let mut gs = GameState::new(rules, seed.wrapping_add(game_idx * 997));
        game_idx += 1;
        let tbl_obs = encode_table_obs(
            &rules,
            gs.kyoku.round_wind,
            gs.kyoku.kyoku_idx,
            gs.kyoku.honba,
            gs.kyoku.kyotaku,
            gs.kyoku.scores,
            gs.kyoku.oya,
        );
        let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
        for _step in 0..48 {
            if out.len() >= count || gs.kyoku.outcome.is_some() {
                break;
            }
            let mut pending: Vec<(u8, V2LegalMask)> = Vec::new();
            for s in 0..p_cnt {
                if stepper.has_pending_v2_frame(s as u8) {
                    let mask = stepper.pending_v2_legal_mask(&gs.kyoku, s as u8);
                    if !mask.is_empty() {
                        pending.push((s as u8, mask));
                    }
                }
            }
            if pending.is_empty() {
                break;
            }
            // Submit passive `NOOP_ONLY` seats before the acting seat (required by `V2TableStepper`).
            pending.sort_by_key(|(_, m)| if m.is_noop_only() { 0u8 } else { 1u8 });
            let mut progressed = false;
            for (s, mask) in pending {
                let acts: Vec<V2Action> = mask.iter().collect();
                if out.len() < count {
                    let obs = V2EntityObs::encode(&gs.kyoku, s, cond, V2_DEFAULT_EVAL_ALPHA, false);
                    let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, s));
                    out.push((obs, ora, mask, tbl_obs));
                }
                let chosen = acts[rng.random_range(0..acts.len())];
                stepper.submit_v2_action(&mut gs.kyoku, s, chosen);
                progressed = true;
            }
            if !progressed {
                break;
            }
        }
    }
    out
}

/// Build one 14-tile discard frame & one 13-tile claim frame with non-zero Matagi/Ura-suji (`tc[16..19]`),
/// tedashi proximity (`tc[19..22]`), and reversal tiers (`tc[22..24]`).
pub(super) fn build_rich_s3_frames(
    rules: RulesetConfig,
    suit_perm: [usize; 3],
) -> (
    (V2EntityObs, V2OracleObs, V2LegalMask),
    (V2EntityObs, V2OracleObs, V2LegalMask),
) {
    let pt = |t: Tile34| Tile34(janri_obs::permute_tile34(t.index(), suit_perm) as u8);
    let ph = |h: &HandCounts| -> HandCounts {
        let mut out = HandCounts::default();
        for t in 0..34 {
            out.counts[janri_obs::permute_tile34(t, suit_perm)] = h.counts[t];
        }
        for s in 0..3 {
            out.aka[suit_perm[s]] = h.aka[s];
        }
        out
    };
    let make_discard_frame = |is_14: bool| -> (V2EntityObs, V2OracleObs, V2LegalMask) {
        let mut p0 = PlayerState::default();
        let h0 = if is_14 {
            HandCounts::from_tenhou_str("23456m234p234s11z0m").unwrap()
        } else {
            HandCounts::from_tenhou_str("23456m234p234s11z").unwrap()
        };
        p0.hand = ph(&h0);
        if is_14 {
            p0.last_drawn = Some((pt(Tile34(4)), true));
        }

        let mut p1 = PlayerState::default();
        p1.hand = ph(&HandCounts::from_tenhou_str("123456789m1234p").unwrap());
        p1.is_riichi = true;
        p1.reach_declared = true;
        p1.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(3)), // 4m tedashi before riichi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });
        p1.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(5)), // 6m riichi declaration tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: true,
            was_called: false,
            turn_idx: 1,
            meld_count_at_discard: 0,
        });

        let mut p2 = PlayerState::default();
        p2.hand = ph(&HandCounts::from_tenhou_str("123456789p1234s").unwrap());
        p2.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(13)), // 5p tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });

        let mut p3 = PlayerState::default();
        p3.hand = ph(&HandCounts::from_tenhou_str("1m123456789s123z").unwrap());
        p3.last_drawn = Some((pt(Tile34(0)), false));
        p3.discards.push(janri_core::DiscardRecord {
            tile: pt(Tile34(21)), // 4s tedashi
            is_aka: false,
            tsumogiri: false,
            is_riichi_declare: false,
            was_called: false,
            turn_idx: 0,
            meld_count_at_discard: 0,
        });

        let mut ks = KyokuState::new_from_stream(
            rules,
            1, // South
            3, // South 4
            0,
            1,
            0,
            [18_000, 32_000, 26_000, 23_000],
            pt(Tile34(27)),
            [p0, p1, p2, p3],
        );
        ks.live_remaining = 36;
        ks.dora_indicators = vec![pt(Tile34(1))].into();
        if !is_14 {
            ks.execute_discard_without_auto_resolve(3, pt(Tile34(0)), false, false, Some(true));
        }
        let cond = V2RewardCond::from_rules(&rules);
        let obs = V2EntityObs::encode(&ks, 0, cond, V2_DEFAULT_EVAL_ALPHA, false);
        let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks, 0));
        let mut mask = ks.legal_v2_actions(0);
        if mask.is_empty() {
            // Ensure a valid 13-tile claim mask even if no yaku call exists on 1m
            mask.set(V2Action::PASS);
            mask.set(V2Action::from_tile_family(
                pt(Tile34(1)),
                janri_core::V2TileFamily::ChiLow,
            ));
        }
        (obs, ora, mask)
    };
    (make_discard_frame(true), make_discard_frame(false))
}

/// Perturb newly-added `row 4` value weights to non-zero values so col-4 equivariance,
/// Sanma masking, and `PureCpu` vs `LibTorch` parity are all exercised non-trivially.
pub(super) fn seed_nonzero_v5_readouts(w: &mut JanriWeights, seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let od = w.config.oracle_dim;
    let mid_d = (w.config.d_model / 2).max(32);
    for (wn, cols) in [
        ("ftt.pub_value.fc2.weight", mid_d),
        ("ftt.table_value.fc3.weight", mid_d),
        ("ftt.q_oracle.v_fc2.weight", od),
    ] {
        if let Some(t) = w.get_mut(wn) {
            for c in 0..cols {
                t.data[4 * cols + c] = rng.random_range(-0.08..0.08);
            }
        }
    }
    for (bn, len) in [
        ("ftt.pub_value.fc2.bias", 5usize),
        ("ftt.table_value.fc3.bias", 5usize),
        ("ftt.q_oracle.v_fc2.bias", 5usize),
    ] {
        if let Some(t) = w.get_mut(bn)
            && len == 5
        {
            t.data[4] = rng.random_range(-0.15..0.15);
        }
    }
    for (wn, actions) in [
        ("ftt.q_oracle.a_tile.weight", 20usize),
        ("ftt.q_oracle.a_global.weight", 4usize),
    ] {
        if let Some(t) = w.get_mut(wn) {
            for a in 0..actions {
                for rel in 0..4 {
                    let row = a * 20 + rel * 5 + 4;
                    for c in 0..od {
                        t.data[row * od + c] = rng.random_range(-0.05..0.05);
                    }
                }
            }
        }
    }
    for (bn, actions) in [
        ("ftt.q_oracle.a_tile.bias", 20usize),
        ("ftt.q_oracle.a_global.bias", 4usize),
    ] {
        if let Some(t) = w.get_mut(bn) {
            for a in 0..actions {
                for rel in 0..4 {
                    t.data[a * 20 + rel * 5 + 4] = rng.random_range(-0.10..0.10);
                }
            }
        }
    }
}
