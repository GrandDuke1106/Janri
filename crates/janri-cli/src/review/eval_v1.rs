use super::{
    BlunderSeverity, CandidateActionReview, DecisionReview, DetectedLogFormat, KyokuReviewSummary,
    ReviewReport, ReviewSummary,
};
use anyhow::{Result, bail};
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent, RulesetConfig,
    action_to_mjai_response,
};
use janri_nn::{InferenceEngine, InferenceGatingConfig, ModelGeneration};
use janri_obs::{NUM_TILE_TOKENS, PublicObs};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::{HandCounts, MeldInfo, MeldKind, Tile34};
use smallvec::SmallVec;
use std::fmt::Write as _;

// ============================================================================
// 3. Game Replay & Neural Decision Evaluation Engine
// ============================================================================

struct CapturedDecision {
    kyoku_index: usize,
    kyoku_label: String,
    turn: u8,
    seat: u8,
    kyoku_snapshot: Box<KyokuState>,
    legal_mask: LegalActionMask,
    player_action: Action,
}

pub(super) fn format_kyoku_label(round_wind: u8, kyoku_idx: u8, honba: u8) -> String {
    let wind_name = match round_wind {
        0 => "East",
        1 => "South",
        2 => "West",
        _ => "North",
    };
    format!("{wind_name} {} (Honba {honba})", kyoku_idx + 1)
}

pub(super) fn format_hand_and_melds(
    hand: &HandCounts,
    melds: &[MeldInfo],
    kita_count: u8,
) -> String {
    let mut out = String::with_capacity(48);
    for (suit_idx, suffix) in [(0usize, 'm'), (9, 'p'), (18, 's'), (27, 'z')] {
        let len = if suffix == 'z' { 7 } else { 9 };
        let mut suit_buf = String::new();
        for r in 0..len {
            let t = Tile34((suit_idx + r) as u8);
            let cnt = hand.counts[t.index()];
            if cnt == 0 {
                continue;
            }
            let has_aka = t.aka_slot().is_some_and(|slot| hand.aka[slot]);
            if has_aka {
                suit_buf.push('0');
                for _ in 1..cnt {
                    suit_buf.push(char::from(b'1' + (r as u8)));
                }
            } else {
                for _ in 0..cnt {
                    suit_buf.push(char::from(b'1' + (r as u8)));
                }
            }
        }
        if !suit_buf.is_empty() {
            out.push_str(&suit_buf);
            out.push(suffix);
        }
    }
    if !melds.is_empty() || kita_count > 0 {
        out.push_str(" [");
        for (idx, m) in melds.iter().enumerate() {
            if idx > 0 {
                out.push(' ');
            }
            let tag = match m.kind {
                MeldKind::Chi => "Chi",
                MeldKind::Pon => "Pon",
                MeldKind::Daiminkan => "Minkan",
                MeldKind::Kakan => "Kakan",
                MeldKind::Ankan => "Ankan",
            };
            let _ = write!(out, "{tag}({})", m.base_tile);
        }
        if kita_count > 0 {
            if !melds.is_empty() {
                out.push(' ');
            }
            let _ = write!(out, "Kita(N)x{kita_count}");
        }
        out.push(']');
    }
    out
}

fn format_action_label(ks: &KyokuState, seat: u8, act: Action) -> String {
    if ks.phase.is_kan_select()
        && let Some(kt) = act.as_kan_tile()
    {
        return format!("Kan({})", kt.to_mjai_str(false));
    }
    match act {
        Action::PASS => "Pass".to_string(),
        Action::REACH => "Riichi".to_string(),
        Action::HORA => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Ron({})", tile.to_mjai_str(is_aka))
            }
            _ => "Tsumo".to_string(),
        },
        Action::RYUKYOKU => "KyushuKyuhai".to_string(),
        Action::PON => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Pon({})", tile.to_mjai_str(is_aka))
            }
            _ => "Pon".to_string(),
        },
        Action::KAN => match ks.phase {
            DecisionPhase::Claim { tile, is_aka, .. } => {
                format!("Daiminkan({})", tile.to_mjai_str(is_aka))
            }
            _ => {
                let m = ks.kan_candidates_mask(seat);
                if m.count_ones() == 1 {
                    let kt = Tile34(m.trailing_zeros() as u8);
                    format!("Kan({})", kt.to_mjai_str(false))
                } else {
                    "Kan".to_string()
                }
            }
        },
        Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH => {
            let ev = action_to_mjai_response(ks, seat, act, None);
            if let MjaiEvent::Chi { pai, consumed, .. } = ev {
                format!("Chi({pai} w/ {}{})", consumed[0], consumed[1])
            } else {
                format!("{act:?}")
            }
        }
        _ if act.is_discard() => {
            let (t, is_aka) = act.as_discard().unwrap();
            let tg = ks.players[seat as usize].last_drawn == Some((t, is_aka));
            if tg {
                format!("Cut {} (tsumogiri)", t.to_mjai_str(is_aka))
            } else {
                format!("Cut {}", t.to_mjai_str(is_aka))
            }
        }
        _ => format!("Action({})", act.0),
    }
}

pub(super) fn phase_kind_name(phase: DecisionPhase) -> &'static str {
    match phase {
        DecisionPhase::SelfTurn { .. } => "self_turn",
        DecisionPhase::ReachDiscard { .. } => "reach_discard",
        DecisionPhase::MeldDiscard { .. } => "meld_discard",
        DecisionPhase::KanSelect { .. } => "kan_select",
        DecisionPhase::Claim { .. } => "claim",
        DecisionPhase::Finished => "finished",
    }
}

fn maybe_capture_decision(
    ks: &KyokuState,
    seat: u8,
    player_action: Action,
    reviewed_seat: Option<u8>,
    kyoku_index: usize,
    kyoku_label: &str,
    captured: &mut Vec<CapturedDecision>,
) {
    if let Some(target_seat) = reviewed_seat
        && seat != target_seat
    {
        return;
    }
    let legal = ks.legal_actions(seat);
    if legal.count() < 2 || !legal.contains(player_action) {
        return;
    }
    let turn = (ks.players[seat as usize].discards.len() as u8).saturating_add(1);
    captured.push(CapturedDecision {
        kyoku_index,
        kyoku_label: kyoku_label.to_string(),
        turn,
        seat,
        kyoku_snapshot: Box::new(ks.clone()),
        legal_mask: legal,
        player_action,
    });
}

fn capture_passed_open_claims(
    ks: &KyokuState,
    exclude_seat: Option<u8>,
    only_higher_priority_than: Option<Action>,
    reviewed_seat: Option<u8>,
    kyoku_index: usize,
    kyoku_label: &str,
    captured: &mut Vec<CapturedDecision>,
) {
    let DecisionPhase::Claim { discarder, .. } = ks.phase else {
        return;
    };
    for s in 0..4u8 {
        if s == discarder || Some(s) == exclude_seat || ks.claim_responses[s as usize].is_some() {
            continue;
        }
        let legal = ks.legal_actions(s);
        if legal.count() < 2 {
            continue;
        }
        let had_higher_priority = match only_higher_priority_than {
            None => true,
            Some(Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH) => {
                // Any player who could Hora, Pon, or Daiminkan had strict priority over Chi.
                legal.contains(Action::HORA)
                    || legal.contains(Action::PON)
                    || legal.contains(Action::KAN)
            }
            Some(Action::PON | Action::KAN) => {
                // Only a player who could Hora had strict priority over Pon/Daiminkan.
                legal.contains(Action::HORA)
            }
            _ => false,
        };
        if had_higher_priority {
            maybe_capture_decision(
                ks,
                s,
                Action::PASS,
                reviewed_seat,
                kyoku_index,
                kyoku_label,
                captured,
            );
        }
    }
}

/// Replay `events`, evaluate every non-forced decision for `reviewed_seat` (`None` = all known seats)
/// Strictly from Hero's blind public+own-hand perspective (`omniscient_oracle = false`), optionally
/// refining critical turns with blind posterior search (`search_cfg`), and build a [`ReviewReport`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_game_review(
    source_format: DetectedLogFormat,
    events: &[MjaiEvent],
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    engine: &InferenceEngine,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
) -> Result<ReviewReport> {
    evaluate_game_review_with_oracle(
        source_format,
        events,
        rules,
        ruleset_name,
        reviewed_seat,
        engine,
        gating,
        search_cfg,
        false,
    )
}

/// Replay `events` and build a [`ReviewReport`], allowing optional opt-in to omniscient `Q_oracle`
/// advantages (`omniscient_oracle = true`) when `search_cfg` is `None` and the checkpoint retains `ftt.q_oracle.*`.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_game_review_with_oracle(
    source_format: DetectedLogFormat,
    events: &[MjaiEvent],
    rules: RulesetConfig,
    ruleset_name: &str,
    reviewed_seat: Option<u8>,
    engine: &InferenceEngine,
    gating: InferenceGatingConfig,
    search_cfg: Option<&SearchConfig>,
    omniscient_oracle: bool,
) -> Result<ReviewReport> {
    let max_seats = rules.active_players() as u8;
    if let Some(s) = reviewed_seat
        && s >= max_seats
    {
        bail!("--seat must be 0..={}, got {s}", max_seats - 1);
    }
    if rules.is_sanma() && engine.generation() == ModelGeneration::V1 {
        bail!(
            "Janri v1 supports 4-player Riichi only; use a Janri v2 checkpoint for 3-player Sanma review"
        );
    }
    if engine.generation() == ModelGeneration::V2 {
        return super::eval_v2::evaluate_game_review_v2(
            source_format,
            events,
            rules,
            ruleset_name,
            reviewed_seat,
            engine,
            gating,
            search_cfg,
            omniscient_oracle,
        );
    }

    let mut player_names = vec![
        "Player0".to_string(),
        "Player1".to_string(),
        "Player2".to_string(),
        "Player3".to_string(),
    ];
    let mut tracked_scores = [rules.start_score; 4];
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_labels: Vec<String> = Vec::new();
    let mut captured: Vec<CapturedDecision> = Vec::new();

    let mut ev_idx = 0usize;
    while ev_idx < events.len() {
        let ev = &events[ev_idx];
        ev_idx += 1;
        match ev {
            MjaiEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                table_history = [janri_core::SeatGameHistory::default(); 4];
            }
            MjaiEvent::StartKyoku {
                bakaze,
                kyoku,
                honba,
                kyotaku,
                oya,
                dora_marker,
                scores,
                tehais,
            } => {
                if let Some(prev) = current_kyoku.as_mut() {
                    prev.record_completed_into_history(&mut table_history);
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    tracked_scores,
                    tehais,
                )?;
                ks.table_history = table_history;
                tracked_scores = ks.scores;
                let label = format_kyoku_label(ks.round_wind, ks.kyoku_idx, ks.honba);
                kyoku_labels.push(label);
                current_kyoku = Some(ks);
            }
            MjaiEvent::Tsumo { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Reach { actor } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::REACH,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dahai { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (tile, is_aka) = parse_known_tile(pai)?;
                    let act = Action::from_discard(tile, is_aka);
                    maybe_capture_decision(
                        ks,
                        *actor,
                        act,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Chi {
                actor,
                pai,
                consumed,
                ..
            } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (_, _, chi_act, _) = decode_mjai_chi(pai, consumed)?;
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(chi_act),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        chi_act,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Pon { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(Action::PON),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::PON,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    capture_passed_open_claims(
                        ks,
                        Some(*actor),
                        Some(Action::KAN),
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    let (kt, _) = parse_known_tile(&consumed[0])?;
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    if ks.kan_candidates_mask(*actor).count_ones() >= 2 {
                        let mut ks_sel = ks.clone();
                        if ks_sel.apply_action(*actor, Action::KAN) {
                            maybe_capture_decision(
                                &ks_sel,
                                *actor,
                                Action::from_kan_tile(kt),
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    let (kt, _) = parse_known_tile(pai)?;
                    maybe_capture_decision(
                        ks,
                        *actor,
                        Action::KAN,
                        reviewed_seat,
                        k_idx,
                        k_lbl,
                        &mut captured,
                    );
                    if ks.kan_candidates_mask(*actor).count_ones() >= 2 {
                        let mut ks_sel = ks.clone();
                        if ks_sel.apply_action(*actor, Action::KAN) {
                            maybe_capture_decision(
                                &ks_sel,
                                *actor,
                                Action::from_kan_tile(kt),
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dora { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if matches!(
                        ks.phase,
                        DecisionPhase::Claim { is_kakan: true, .. }
                            | DecisionPhase::Claim { is_ankan: true, .. }
                    ) {
                        capture_passed_open_claims(
                            ks,
                            None,
                            None,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                    }
                    ks.apply_live_mjai_event(ev)?;
                }
            }
            MjaiEvent::Hora { actor, target, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    if actor == target {
                        maybe_capture_decision(
                            ks,
                            *actor,
                            Action::HORA,
                            reviewed_seat,
                            k_idx,
                            k_lbl,
                            &mut captured,
                        );
                        ks.apply_live_mjai_event(ev)?;
                        tracked_scores = ks.scores;
                    } else {
                        // Collect all consecutive Ron `Hora` events (Double/Triple Ron) on the open Claim window
                        let mut ron_winners: SmallVec<[u8; 3]> = SmallVec::new();
                        ron_winners.push(*actor);
                        let mut extra_end = ev_idx;
                        while extra_end < events.len() {
                            if let MjaiEvent::Hora {
                                actor: w2,
                                target: t2,
                                ..
                            } = &events[extra_end]
                                && w2 != t2
                                && t2 == target
                            {
                                ron_winners.push(*w2);
                                extra_end += 1;
                            } else {
                                break;
                            }
                        }

                        // Capture both Ron winners (`Action::HORA`) and any eligible player who passed Ron (`Minogashi`!)
                        for s in 0..4u8 {
                            if s == *target {
                                continue;
                            }
                            if ron_winners.contains(&s) {
                                maybe_capture_decision(
                                    ks,
                                    s,
                                    Action::HORA,
                                    reviewed_seat,
                                    k_idx,
                                    k_lbl,
                                    &mut captured,
                                );
                            } else if ks.legal_actions(s).contains(Action::HORA) {
                                maybe_capture_decision(
                                    ks,
                                    s,
                                    Action::PASS,
                                    reviewed_seat,
                                    k_idx,
                                    k_lbl,
                                    &mut captured,
                                );
                            }
                        }

                        ks.apply_live_mjai_event(ev)?;
                        for extra_ev in &events[ev_idx..extra_end] {
                            ks.apply_live_mjai_event(extra_ev)?;
                        }
                        ev_idx = extra_end;
                        tracked_scores = ks.scores;
                    }
                }
            }
            MjaiEvent::Ryukyoku { .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    match ks.phase {
                        DecisionPhase::SelfTurn { actor } => {
                            maybe_capture_decision(
                                ks,
                                actor,
                                Action::RYUKYOKU,
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                        DecisionPhase::Claim { .. } => {
                            capture_passed_open_claims(
                                ks,
                                None,
                                None,
                                reviewed_seat,
                                k_idx,
                                k_lbl,
                                &mut captured,
                            );
                        }
                        _ => {}
                    }
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Kita { .. } => {
                bail!("3-player Sanma Kita event requires a Janri v2 checkpoint and Sanma ruleset");
            }
            MjaiEvent::ReachAccepted { .. }
            | MjaiEvent::EndKyoku
            | MjaiEvent::EndGame
            | MjaiEvent::None => {
                if let Some(ks) = current_kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    if matches!(ev, MjaiEvent::EndKyoku | MjaiEvent::EndGame) {
                        ks.record_completed_into_history(&mut table_history);
                    }
                }
            }
        }
    }

    // Batch-evaluate all captured non-forced decisions through `InferenceEngine`.
    let n = captured.len();
    let mut pub_batch = Vec::with_capacity(n);
    let mut mask_batch = Vec::with_capacity(n);
    let rw_batch = vec![rules.rank_weights; n];
    for cap in &captured {
        pub_batch.push(PublicObs::encode(&cap.kyoku_snapshot, cap.seat));
        mask_batch.push(cap.legal_mask);
    }

    let outputs = if n > 0 {
        engine.forward_batch(&pub_batch, None, &mask_batch, &rw_batch, gating)
    } else {
        Vec::new()
    };

    let mut decisions = Vec::with_capacity(n);
    let mut top1_matches = 0usize;
    let mut top2_matches = 0usize;
    let mut sum_ev_loss = 0.0f64;
    let mut optimal_count = 0usize;
    let mut inaccuracy_count = 0usize;
    let mut mistake_count = 0usize;
    let mut blunder_count = 0usize;

    let mut kyoku_summaries: Vec<KyokuReviewSummary> = kyoku_labels
        .iter()
        .enumerate()
        .map(|(idx, lbl)| KyokuReviewSummary {
            kyoku_index: idx,
            kyoku_label: lbl.clone(),
            decisions: 0,
            top1_matches: 0,
            mean_ev_loss: 0.0,
            inaccuracies: 0,
            mistakes: 0,
            blunders: 0,
        })
        .collect();

    for (d_idx, ((cap, pub_obs), mut out)) in captured
        .into_iter()
        .zip(pub_batch.iter())
        .zip(outputs)
        .enumerate()
    {
        let ks = &cap.kyoku_snapshot;
        let legal = cap.legal_mask;
        let mut legal_acts: Vec<Action> = legal.iter().collect();

        // Fallback for SL checkpoints whose `AdvHead` (`adv.fc2`) is zero-initialized:
        // derive policy-centered Empirical-Bayes-shrunk Boltzmann advantages (`τ = 0.25`, `p_0 = 4e-4`)
        // so `ev_loss` and `BlunderSeverity` remain calibrated even before MPO/RL advantage training
        if legal_acts.len() >= 2
            && legal_acts
                .iter()
                .all(|&a| out.advantages[a.index()].abs() < 1e-6)
        {
            let mean_lp: f32 = legal_acts
                .iter()
                .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
                .sum();
            let mut center = 0.0f32;
            for &a in &legal_acts {
                let p = out.probs[a.index()];
                let lp = out.masked_log_probs[a.index()].max(-16.0);
                let shrink = p / (p + 4e-4);
                let imp = ((lp - mean_lp) * 0.25) * shrink;
                out.advantages[a.index()] = imp;
                center += p * imp;
            }
            for &a in &legal_acts {
                out.advantages[a.index()] -= center;
            }
        }

        // Optional blind `PublicObs` posterior rollout search refinement on critical turns
        // (reusing batched root `out` via `search_with_base_output` to avoid duplicate forward passes).
        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<Action> = None;
        if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_with_base_output(
                engine,
                out.clone(),
                ks,
                cap.seat,
                rules.rank_weights,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                // Align searched rollout scores onto the root `AdvHead` baseline so `top_ai_act` (`candidates[0]`)
                // Strictly achieves the global maximum advantage across all legal actions (`is_top1 => ev_loss == 0.0`)
                // while preserving exact physical rollout utility differences `ce_a.score - ce_b.score`
                let raw_max_adv = legal_acts
                    .iter()
                    .map(|&a| out.advantages[a.index()])
                    .fold(f32::NEG_INFINITY, f32::max);
                let best_score = s_res.candidates[0].score;
                let mut min_searched_adv = raw_max_adv;
                for ce in &s_res.candidates {
                    let aligned_adv = raw_max_adv + (ce.score - best_score);
                    out.advantages[ce.action.index()] = aligned_adv;
                    min_searched_adv = min_searched_adv.min(aligned_adv);
                }
                for &act in &legal_acts {
                    if !s_res.candidates.iter().any(|c| c.action == act) {
                        out.advantages[act.index()] =
                            out.advantages[act.index()].min(min_searched_adv - 1e-4);
                    }
                }
                legal_acts.sort_by(|&a, &b| {
                    let pos_a = s_res.candidates.iter().position(|c| c.action == a);
                    let pos_b = s_res.candidates.iter().position(|c| c.action == b);
                    match (pos_a, pos_b) {
                        (Some(ia), Some(ib)) => ia.cmp(&ib),
                        (Some(_), None) => std::cmp::Ordering::Less,
                        (None, Some(_)) => std::cmp::Ordering::Greater,
                        (None, None) => out.probs[b.index()]
                            .total_cmp(&out.probs[a.index()])
                            .then_with(|| a.0.cmp(&b.0)),
                    }
                });
            }
        }
        if search_override_top.is_none() {
            // Rank legal actions by policy probability `π(a)` descending.
            legal_acts.sort_by(|&a, &b| {
                out.probs[b.index()]
                    .total_cmp(&out.probs[a.index()])
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(legal_acts[0]);
        let is_top1 = cap.player_action == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == cap.player_action);

        let max_adv = legal_acts
            .iter()
            .map(|&a| out.advantages[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = out.advantages[cap.player_action.index()];
        let ev_loss = (max_adv - player_adv).max(0.0);
        let severity = BlunderSeverity::from_ev_loss(ev_loss);

        if is_top1 {
            top1_matches += 1;
        }
        if is_top2 {
            top2_matches += 1;
        }
        sum_ev_loss += f64::from(ev_loss);
        match severity {
            BlunderSeverity::Optimal => optimal_count += 1,
            BlunderSeverity::Inaccuracy => inaccuracy_count += 1,
            BlunderSeverity::Mistake => mistake_count += 1,
            BlunderSeverity::Blunder => blunder_count += 1,
        }

        if let Some(ksum) = kyoku_summaries.get_mut(cap.kyoku_index) {
            ksum.decisions += 1;
            if is_top1 {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(ev_loss);
            match severity {
                BlunderSeverity::Optimal => {}
                BlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                BlunderSeverity::Mistake => ksum.mistakes += 1,
                BlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }

        let tile_combined_risk = |t_idx: usize| -> f32 {
            let mut p_safe = 1.0f32;
            for opp in 0..3usize {
                let is_genbutsu = pub_obs.spatial[(76 + opp) * NUM_TILE_TOKENS + t_idx] > 0.5;
                if !is_genbutsu {
                    p_safe *= 1.0 - out.opp_wait_probs[opp][t_idx].clamp(0.0, 1.0);
                }
            }
            (1.0 - p_safe).clamp(0.0, 1.0)
        };

        let candidates: Vec<CandidateActionReview> = legal_acts
            .iter()
            .map(|&act| {
                let deal_in_risk = if !ks.phase.is_kan_select() {
                    if let Some((tile, _)) = act.as_discard() {
                        tile_combined_risk(tile.index())
                    } else if act == Action::REACH {
                        let mut min_r = f32::INFINITY;
                        for t_idx in 0..NUM_TILE_TOKENS {
                            if pub_obs.spatial[95 * NUM_TILE_TOKENS + t_idx] > 0.5 {
                                min_r = min_r.min(tile_combined_risk(t_idx));
                            }
                        }
                        if min_r.is_finite() { min_r } else { 0.0 }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let adv = out.advantages[act.index()];
                CandidateActionReview {
                    action_id: u16::from(act.0),
                    label: format_action_label(ks, cap.seat, act),
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk,
                }
            })
            .collect();

        let p_state = &ks.players[cap.seat as usize];
        let hand_str = format_hand_and_melds(&p_state.hand, &p_state.melds, p_state.kita_count);
        let doras: Vec<String> = ks
            .dora_indicators
            .iter()
            .map(|&t| {
                let is_aka = t
                    .aka_slot()
                    .is_some_and(|slot| (ks.dora_indicator_aka_mask & (1u8 << slot)) != 0);
                t.to_mjai_str(is_aka).to_string()
            })
            .collect();

        let top_ai_adv = out.advantages[top_ai_act.index()];
        decisions.push(DecisionReview {
            decision_index: d_idx,
            kyoku_index: cap.kyoku_index,
            kyoku_label: cap.kyoku_label,
            turn: cap.turn,
            seat: cap.seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            at_kan_select: ks.phase.is_kan_select(),
            at_reach_discard: ks.phase.is_reach_discard(),
            hand_str,
            dora_indicators: doras,
            scores: ks.scores,
            v_dp: [out.v_dp[0], out.v_dp[1], out.v_dp[2], out.v_dp[3]],
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_id: u16::from(cap.player_action.0),
            player_action_label: format_action_label(ks, cap.seat, cap.player_action),
            player_prob: out.probs[cap.player_action.index()],
            player_q_value: out.expected_utility + player_adv,
            top_ai_action_id: u16::from(top_ai_act.0),
            top_ai_action_label: format_action_label(ks, cap.seat, top_ai_act),
            top_ai_prob: out.probs[top_ai_act.index()],
            top_ai_q_value: out.expected_utility + top_ai_adv,
            is_top1_match: is_top1,
            is_top2_match: is_top2,
            ev_loss,
            severity,
            candidates,
            opp_wait_probs: out.opp_wait_probs.map(|row| row.to_vec()),
            search_worlds_evaluated,
        });
    }

    for ksum in &mut kyoku_summaries {
        if ksum.decisions > 0 {
            ksum.mean_ev_loss /= ksum.decisions as f64;
        }
    }

    let total_decisions = decisions.len();
    let (top1_rate, top2_rate, mean_ev_loss, rating_score) = if total_decisions > 0 {
        let r1 = top1_matches as f64 / total_decisions as f64;
        let r2 = top2_matches as f64 / total_decisions as f64;
        let mean_loss = sum_ev_loss / total_decisions as f64;
        let rating = (100.0 * (-4.5 * mean_loss).exp()).clamp(0.0, 100.0);
        (r1, r2, mean_loss, rating)
    } else {
        (1.0, 1.0, 0.0, 100.0)
    };

    Ok(ReviewReport {
        source_format,
        ruleset_name: ruleset_name.to_string(),
        rank_weights: rules.rank_weights.0,
        reviewed_seat,
        player_names,
        total_kyokus: kyoku_summaries.len(),
        summary: ReviewSummary {
            total_decisions,
            top1_matches,
            top2_matches,
            top1_match_rate: top1_rate,
            top2_match_rate: top2_rate,
            mean_ev_loss,
            optimal_count,
            inaccuracy_count,
            mistake_count,
            blunder_count,
            rating_score,
        },
        kyokus: kyoku_summaries,
        decisions,
    })
}
