use super::eval_v1::{format_hand_and_melds, format_kyoku_label, phase_kind_name};
use super::{
    BlunderSeverity, CandidateActionReview, DecisionReview, DetectedLogFormat,
    KyokuReviewSummary, ReviewReport, ReviewSummary,
};
use anyhow::Result;
use janri_core::mjai::parse_known_tile;
use janri_core::{
    DecisionPhase, KyokuState, MjaiEvent, NUM_V2_ACTIONS, RulesetConfig, V2Action,
    V2DecodedAction, V2LegalMask, V2TileFamily, v2_action_to_mjai_response,
};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, V2_DEFAULT_EVAL_ALPHA, V2RingHistory,
    select_v2_greedy_with_gating,
};
use janri_obs::{V2EntityObs, V2OracleHandsView, V2OracleObs};
use janri_search::{PosteriorSearchEngine, SearchConfig};
use janri_shanten::Tile34;

fn format_v2_action_label(ks: &KyokuState, seat: u8, act: V2Action) -> String {
    match act.decode() {
        Some(V2DecodedAction::Pass) => "Pass".to_string(),
        Some(V2DecodedAction::Kyuushu) => "KyushuKyuhai".to_string(),
        Some(V2DecodedAction::Kita) => "Kita(N)".to_string(),
        Some(V2DecodedAction::Noop) | None => "Noop".to_string(),
        Some(V2DecodedAction::Tile { tile, family }) => match family {
            V2TileFamily::Tedashi => format!("Cut {}", tile.to_mjai_str(false)),
            V2TileFamily::TedashiRed => format!("Cut {}", tile.to_mjai_str(true)),
            V2TileFamily::Tsumogiri => format!("Cut {} (tsumogiri)", tile.to_mjai_str(false)),
            V2TileFamily::TsumogiriRed => format!("Cut {} (tsumogiri)", tile.to_mjai_str(true)),
            V2TileFamily::RiichiTedashi => format!("Riichi + Cut {}", tile.to_mjai_str(false)),
            V2TileFamily::RiichiTedashiRed => format!("Riichi + Cut {}", tile.to_mjai_str(true)),
            V2TileFamily::RiichiTsumogiri => {
                format!("Riichi + Cut {} (tsumogiri)", tile.to_mjai_str(false))
            }
            V2TileFamily::RiichiTsumogiriRed => {
                format!("Riichi + Cut {} (tsumogiri)", tile.to_mjai_str(true))
            }
            V2TileFamily::Kan => format!("Kan({})", tile.to_mjai_str(false)),
            V2TileFamily::Tsumo => format!("Tsumo({})", tile.to_mjai_str(false)),
            V2TileFamily::Ron => format!("Ron({})", tile.to_mjai_str(false)),
            V2TileFamily::Pon => format!("Pon({})", tile.to_mjai_str(false)),
            V2TileFamily::PonRed => format!("PonRed({})", tile.to_mjai_str(false)),
            V2TileFamily::OpenKan => format!("Daiminkan({})", tile.to_mjai_str(false)),
            V2TileFamily::ChiLow
            | V2TileFamily::ChiMid
            | V2TileFamily::ChiHigh
            | V2TileFamily::ChiLowRed
            | V2TileFamily::ChiMidRed
            | V2TileFamily::ChiHighRed => {
                if let MjaiEvent::Chi { pai, consumed, .. } =
                    v2_action_to_mjai_response(ks, seat, act, true)
                {
                    format!("Chi({pai} w/ {}{})", consumed[0], consumed[1])
                } else {
                    format!("{family:?}({})", tile.to_mjai_str(false))
                }
            }
        },
    }
}

fn match_v2_self_turn_action_in_log(
    tail: &[MjaiEvent],
    actor: u8,
    legal: V2LegalMask,
) -> Option<V2Action> {
    let mut non_none = tail.iter().filter(|ev| !matches!(ev, MjaiEvent::None));
    let first = non_none.next()?;
    match first {
        MjaiEvent::Reach { actor: a } if *a == actor => {
            if let Some(MjaiEvent::Dahai {
                actor: a2,
                pai,
                tsumogiri,
            }) = non_none.next()
                && *a2 == actor
            {
                let (t, is_aka) = parse_known_tile(pai).ok()?;
                let primary_fam = match (*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::RiichiTedashi,
                    (false, true) => V2TileFamily::RiichiTedashiRed,
                    (true, false) => V2TileFamily::RiichiTsumogiri,
                    (true, true) => V2TileFamily::RiichiTsumogiriRed,
                };
                let primary = V2Action::from_tile_family(t, primary_fam);
                if legal.contains(primary) {
                    return Some(primary);
                }
                let alt_fam = match (!*tsumogiri, is_aka) {
                    (false, false) => V2TileFamily::RiichiTedashi,
                    (false, true) => V2TileFamily::RiichiTedashiRed,
                    (true, false) => V2TileFamily::RiichiTsumogiri,
                    (true, true) => V2TileFamily::RiichiTsumogiriRed,
                };
                let alt = V2Action::from_tile_family(t, alt_fam);
                return Some(if legal.contains(alt) { alt } else { primary });
            }
            None
        }
        MjaiEvent::Dahai {
            actor: a,
            pai,
            tsumogiri,
        } if *a == actor => {
            let (t, is_aka) = parse_known_tile(pai).ok()?;
            let primary_fam = match (*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let primary = V2Action::from_tile_family(t, primary_fam);
            if legal.contains(primary) {
                return Some(primary);
            }
            // Post-meld `Chi/Pon` discards logged with `tsumogiri: true` map legally to `Tedashi*` (`last_drawn == None`).
            let alt_fam = match (!*tsumogiri, is_aka) {
                (false, false) => V2TileFamily::Tedashi,
                (false, true) => V2TileFamily::TedashiRed,
                (true, false) => V2TileFamily::Tsumogiri,
                (true, true) => V2TileFamily::TsumogiriRed,
            };
            let alt = V2Action::from_tile_family(t, alt_fam);
            Some(if legal.contains(alt) { alt } else { primary })
        }
        MjaiEvent::Ankan {
            actor: a, consumed, ..
        } if *a == actor => {
            let (t, _) = parse_known_tile(&consumed[0]).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        MjaiEvent::Kakan { actor: a, pai, .. } if *a == actor => {
            let (t, _) = parse_known_tile(pai).ok()?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Kan))
        }
        MjaiEvent::Hora {
            actor: a,
            target,
            pai,
            ..
        } if *a == actor && *target == actor => {
            let t = pai
                .as_deref()
                .and_then(|s| parse_known_tile(s).ok())
                .map(|(x, _)| x)?;
            Some(V2Action::from_tile_family(t, V2TileFamily::Tsumo))
        }
        MjaiEvent::Kita { actor: a, .. } if *a == actor => Some(V2Action::KITA),
        MjaiEvent::Ryukyoku { .. } => Some(V2Action::KYUUSHU),
        _ => None,
    }
}

/// Match `seat`'s observed claim decision in an MJAI event log tail, returning `None` when
/// `seat`'s true click was right-censored by another player's higher-priority claim (`Ron > Pon/OpenKan > Chi`),
/// upstream `Atamahane` head-bump `Ron`, or post-discard abortive draw (`Sanchahou` / `Suukantsu` / etc.).
pub(super) fn match_v2_claim_action_in_log(
    ks: &KyokuState,
    tail: &[MjaiEvent],
    discarder: u8,
    seat: u8,
    ct: Tile34,
) -> Option<V2Action> {
    let mask = ks.legal_v2_actions(seat);
    if mask.is_forced() {
        return Some(mask.first_action().unwrap_or(V2Action::NOOP));
    }
    let p_u8 = ks.rules.active_players() as u8;
    let mut choices = [V2Action::PASS; 4];
    let mut post_discard_abort = false;

    let mut cur = 0usize;
    while cur < tail.len()
        && matches!(
            tail[cur],
            MjaiEvent::ReachAccepted { .. } | MjaiEvent::Dora { .. } | MjaiEvent::None
        )
    {
        cur += 1;
    }

    if let Some(first_ev) = tail.get(cur) {
        match first_ev {
            MjaiEvent::Hora { target, .. } if *target == discarder => {
                let mut scan = cur;
                while scan < tail.len() {
                    match &tail[scan] {
                        MjaiEvent::Hora { actor, target, .. }
                            if *target == discarder && *actor != *target =>
                        {
                            choices[(*actor as usize) & 3] =
                                V2Action::from_tile_family(ct, V2TileFamily::Ron);
                            scan += 1;
                        }
                        MjaiEvent::ReachAccepted { .. }
                        | MjaiEvent::Dora { .. }
                        | MjaiEvent::None => {
                            scan += 1;
                        }
                        _ => break,
                    }
                }
            }
            MjaiEvent::Ryukyoku { reason, .. } => {
                let ron_act = V2Action::from_tile_family(ct, V2TileFamily::Ron);
                let ron_capable: Vec<u8> = (0..p_u8)
                    .filter(|&s| s != discarder && ks.legal_v2_actions(s).contains(ron_act))
                    .collect();
                if reason.as_deref() == Some("sanchahou")
                    || (ron_capable.len() == 3 && ks.live_remaining > 0)
                {
                    for s in ron_capable {
                        choices[s as usize] = ron_act;
                    }
                } else {
                    post_discard_abort = true;
                }
            }
            MjaiEvent::Pon {
                actor, consumed, ..
            } => {
                let own_red = consumed
                    .iter()
                    .any(|s| parse_known_tile(s).is_ok_and(|(_, aka)| aka));
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(
                    ct,
                    if own_red {
                        V2TileFamily::PonRed
                    } else {
                        V2TileFamily::Pon
                    },
                );
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                choices[(*actor as usize) & 3] =
                    V2Action::from_tile_family(ct, V2TileFamily::OpenKan);
            }
            MjaiEvent::Chi {
                actor, consumed, ..
            } => {
                let (p1, a1) = parse_known_tile(&consumed[0]).unwrap_or((ct, false));
                let (p2, a2) = parse_known_tile(&consumed[1]).unwrap_or((ct, false));
                let own_red = a1 || a2;
                let min_p = p1.0.min(p2.0);
                let max_p = p1.0.max(p2.0);
                let fam = if ct.0 < min_p {
                    if own_red {
                        V2TileFamily::ChiLowRed
                    } else {
                        V2TileFamily::ChiLow
                    }
                } else if ct.0 > max_p {
                    if own_red {
                        V2TileFamily::ChiHighRed
                    } else {
                        V2TileFamily::ChiHigh
                    }
                } else if own_red {
                    V2TileFamily::ChiMidRed
                } else {
                    V2TileFamily::ChiMid
                };
                choices[(*actor as usize) & 3] = V2Action::from_tile_family(ct, fam);
            }
            _ => {}
        }
    }

    let mut seat_masks: [Option<V2LegalMask>; 4] = [None; 4];
    let mut chosen_all = [V2Action::NOOP; 4];
    let mut chosen_prios = [0u8; 4];
    for s in 0..p_u8 {
        if s == discarder {
            continue;
        }
        let m = if s == seat {
            mask
        } else {
            ks.legal_v2_actions(s)
        };
        seat_masks[s as usize] = Some(m);
        let picked = choices[s as usize];
        // Note: in partial/hidden-hand replay logs where an opponent's hand has `unknown_tiles > 0`,
        // `m` for `s != seat` might not contain `picked`; trust the log's actual winning event `picked`
        // for `chosen_prios` when `picked != PASS`
        let c_act = if m.is_forced() && picked == V2Action::PASS {
            m.first_action().unwrap_or(V2Action::NOOP)
        } else if picked != V2Action::PASS || m.contains(V2Action::PASS) {
            picked
        } else {
            m.first_action().unwrap_or(V2Action::NOOP)
        };
        chosen_all[s as usize] = c_act;
        chosen_prios[s as usize] = janri_core::v2_action_claim_priority(c_act);
    }

    let overridden = janri_core::compute_v2_claim_overridden_seats(
        ks,
        &seat_masks,
        &chosen_prios,
        post_discard_abort,
    );
    if overridden[seat as usize] {
        return None;
    }

    let my_picked = chosen_all[seat as usize];
    if mask.contains(my_picked) {
        Some(my_picked)
    } else if mask.contains(V2Action::PASS) {
        Some(V2Action::PASS)
    } else {
        Some(mask.first_action().unwrap_or(V2Action::NOOP))
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn evaluate_game_review_v2(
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
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let review_seats: [bool; 4] = std::array::from_fn(|s| {
        s < p_cnt
            && match reviewed_seat {
                Some(rs) => rs as usize == s,
                None => true,
            }
    });
    let track_rings: [bool; 4] = review_seats;
    let mut rings: [V2RingHistory; 4] = std::array::from_fn(|_| engine.v2_new_ring());

    let mut player_names: Vec<String> = (0..p_cnt).map(|s| format!("Player{s}")).collect();
    let mut tracked_scores = [rules.start_score; 4];
    if rules.is_sanma() {
        tracked_scores[3] = 0;
    }
    let mut table_history = [janri_core::SeatGameHistory::default(); 4];
    let mut current_kyoku: Option<KyokuState> = None;
    let mut kyoku_labels: Vec<String> = Vec::new();
    let mut kyoku_summaries: Vec<KyokuReviewSummary> = Vec::new();
    let mut decisions: Vec<DecisionReview> = Vec::new();

    let mut top1_matches = 0usize;
    let mut top2_matches = 0usize;
    let mut sum_ev_loss = 0.0f64;
    let mut optimal_count = 0usize;
    let mut inaccuracy_count = 0usize;
    let mut mistake_count = 0usize;
    let mut blunder_count = 0usize;

    #[allow(clippy::too_many_arguments)]
    let mut eval_v2_seat_frame = |ks: &KyokuState,
                                  seat: u8,
                                  legal: V2LegalMask,
                                  awaiting_dmk: bool,
                                  player_action_opt: Option<V2Action>,
                                  kyoku_index: usize,
                                  kyoku_label: &str,
                                  rings: &mut [V2RingHistory; 4]| {
        if !track_rings[seat as usize] || ks.players[seat as usize].unknown_tiles > 0 {
            return;
        }
        let all_known = ks.players[..p_cnt].iter().all(|p| p.unknown_tiles == 0);
        // Strictly disable omniscient `Q_oracle` by default (and unconditionally when `--search` is enabled)
        // so `janri review` stays 100% blind to opponents' hidden hands and consistent with `top_ai_act`
        // unless the user explicitly passes `--omniscient-oracle`.
        let ora_opt = (omniscient_oracle
            && search_cfg.is_none()
            && all_known
            && engine.config().has_oracle_critic)
            .then(|| V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, seat)));

        let is_reviewable = review_seats[seat as usize]
            && !awaiting_dmk
            && legal.count() >= 2
            && player_action_opt.is_some_and(|pa| legal.contains(pa));

        let cond = janri_core::V2RewardCond::from_rules(&rules);
        let p_u8 = rules.active_players() as u8;
        if !is_reviewable {
            let obs = V2EntityObs::encode(
                ks,
                seat,
                cond,
                V2_DEFAULT_EVAL_ALPHA,
                awaiting_dmk,
            );
            let _ = engine.v2_forward_with_ring(
                &mut rings[seat as usize],
                &obs,
                ora_opt.as_ref(),
                legal,
                cond,
                true,
            );
            return;
        }

        let player_act = player_action_opt.unwrap();

        let mut search_worlds_evaluated = 0usize;
        let mut search_override_top: Option<V2Action> = None;
        let mut search_cands = Vec::new();

        let out = if let Some(scfg) = search_cfg {
            let s_res = PosteriorSearchEngine::search_v2_with_gating(
                engine,
                &mut rings[seat as usize],
                ks,
                seat,
                legal,
                false,
                cond,
                V2_DEFAULT_EVAL_ALPHA,
                gating,
                scfg,
            );
            if s_res.num_worlds_evaluated > 0 && !s_res.candidates.is_empty() {
                search_worlds_evaluated = s_res.num_worlds_evaluated;
                search_override_top = Some(s_res.chosen_action);
                search_cands = s_res.candidates;
            }
            *s_res.base_output
        } else {
            let obs = V2EntityObs::encode(ks, seat, cond, V2_DEFAULT_EVAL_ALPHA, false);
            engine.v2_forward_with_ring(
                &mut rings[seat as usize],
                &obs,
                ora_opt.as_ref(),
                legal,
                cond,
                true,
            )
        };

        let mut legal_acts: Vec<V2Action> = legal.iter().collect();
        let mut advs = vec![0.0f32; NUM_V2_ACTIONS];
        if let Some(ref oq) = out.oracle_q {
            // Center uniform-mean Dueling Q_u(a) around policy expectation sum_{a'} pi(a'|s) Q_u(a')
            let mut q_u = vec![0.0f32; NUM_V2_ACTIONS];
            let mut v_pi = 0.0f32;
            for &a in &legal_acts {
                let u = cond.utility_of_v5(&oq.q_actions[a.index()][0], p_u8);
                q_u[a.index()] = u;
                v_pi += out.probs[a.index()] * u;
            }
            for &a in &legal_acts {
                advs[a.index()] = q_u[a.index()] - v_pi;
            }
        } else {
            // Exact unshrunk QRE policy-implied utility advantage (no 0.02 floor or p/(p+4e-4) distortion)
            let mean_lp: f32 = legal_acts
                .iter()
                .map(|&a| out.probs[a.index()] * out.masked_log_probs[a.index()].max(-16.0))
                .sum();
            let s14 = 14.0_f32.sqrt();
            let mikiri_scale = if p_u8 == 3 {
                12.0 * s14 / 19.0
            } else {
                9.0 * s14 / 16.0
            };
            let temp_scale = cond.rms_total(p_u8) * V2_DEFAULT_EVAL_ALPHA / mikiri_scale;
            let mut center = 0.0f32;
            for &a in &legal_acts {
                let p = out.probs[a.index()];
                let lp = out.masked_log_probs[a.index()].max(-16.0);
                let imp = (lp - mean_lp) * temp_scale;
                advs[a.index()] = imp;
                center += p * imp;
            }
            for &a in &legal_acts {
                advs[a.index()] -= center;
            }
        }

        if !search_cands.is_empty() {
            let raw_max_adv = legal_acts
                .iter()
                .map(|&a| advs[a.index()])
                .fold(f32::NEG_INFINITY, f32::max);
            let best_score = search_cands[0].score;
            let mut min_searched_adv = raw_max_adv;
            for ce in &search_cands {
                let aligned = raw_max_adv + (ce.score - best_score);
                advs[ce.action.index()] = aligned;
                min_searched_adv = min_searched_adv.min(aligned);
            }
            for &act in &legal_acts {
                if !search_cands.iter().any(|c| c.action == act) {
                    advs[act.index()] = advs[act.index()].min(min_searched_adv - 1e-4);
                }
            }
            legal_acts.sort_by(|&a, &b| {
                let pos_a = search_cands.iter().position(|c| c.action == a);
                let pos_b = search_cands.iter().position(|c| c.action == b);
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
        let gated_top = select_v2_greedy_with_gating(ks, seat, legal, &out, gating);
        if search_cands.is_empty() {
            legal_acts.sort_by(|&a, &b| {
                let a_top = a == gated_top;
                let b_top = b == gated_top;
                b_top
                    .cmp(&a_top)
                    .then_with(|| out.probs[b.index()].total_cmp(&out.probs[a.index()]))
                    .then_with(|| a.0.cmp(&b.0))
            });
        }

        let top_ai_act = search_override_top.unwrap_or(gated_top);
        let is_top1 = player_act == top_ai_act;
        let is_top2 = legal_acts.iter().take(2).any(|&a| a == player_act);
        let max_adv = legal_acts
            .iter()
            .map(|&a| advs[a.index()])
            .fold(f32::NEG_INFINITY, f32::max);
        let player_adv = advs[player_act.index()];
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

        let tile_combined_risk = |t_idx: usize| -> f32 {
            let mut p_safe = 1.0f32;
            for opp_d in &out.opp_danger_probs[..p_cnt - 1] {
                p_safe *= 1.0 - opp_d[t_idx].clamp(0.0, 1.0);
            }
            (1.0 - p_safe).clamp(0.0, 1.0)
        };

        let candidates: Vec<CandidateActionReview> = legal_acts
            .iter()
            .map(|&act| {
                let deal_in_risk = match act.decode() {
                    Some(V2DecodedAction::Tile {
                        tile,
                        family:
                            V2TileFamily::Tedashi
                            | V2TileFamily::TedashiRed
                            | V2TileFamily::Tsumogiri
                            | V2TileFamily::TsumogiriRed
                            | V2TileFamily::RiichiTedashi
                            | V2TileFamily::RiichiTedashiRed
                            | V2TileFamily::RiichiTsumogiri
                            | V2TileFamily::RiichiTsumogiriRed,
                    }) => tile_combined_risk(tile.index()),
                    _ => 0.0,
                };
                let adv = advs[act.index()];
                CandidateActionReview {
                    action_id: act.0,
                    label: format_v2_action_label(ks, seat, act),
                    prob: out.probs[act.index()],
                    advantage: adv,
                    q_value: out.expected_utility + adv,
                    deal_in_risk,
                }
            })
            .collect();

        let p_state = &ks.players[seat as usize];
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
        let turn = (p_state.discards.len() as u8).saturating_add(1);
        let top_ai_adv = advs[top_ai_act.index()];
        let d_idx = decisions.len();
        decisions.push(DecisionReview {
            decision_index: d_idx,
            kyoku_index,
            kyoku_label: kyoku_label.to_string(),
            turn,
            seat,
            phase_kind: phase_kind_name(ks.phase).to_string(),
            at_kan_select: false,
            at_reach_discard: false,
            hand_str,
            dora_indicators: doras,
            scores: ks.scores,
            v_dp: [out.v_dp[0], out.v_dp[1], out.v_dp[2], out.v_dp[3]],
            rank_probs: out.rank_probabilities_for_players(rules.num_players),
            expected_utility: out.expected_utility,
            player_action_id: player_act.0,
            player_action_label: format_v2_action_label(ks, seat, player_act),
            player_prob: out.probs[player_act.index()],
            player_q_value: out.expected_utility + player_adv,
            top_ai_action_id: top_ai_act.0,
            top_ai_action_label: format_v2_action_label(ks, seat, top_ai_act),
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
    };

    for (idx, ev) in events.iter().enumerate() {
        match ev {
            MjaiEvent::StartGame { names, .. } => {
                if !names.is_empty() {
                    player_names = names.clone();
                }
                table_history = [janri_core::SeatGameHistory::default(); 4];
                for r in &mut rings {
                    r.reset();
                }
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
                for (s, r) in rings.iter_mut().enumerate() {
                    if track_rings[s] {
                        r.reset();
                    }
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
                let k_idx = kyoku_labels.len();
                kyoku_labels.push(label.clone());
                kyoku_summaries.push(KyokuReviewSummary {
                    kyoku_index: k_idx,
                    kyoku_label: label,
                    decisions: 0,
                    top1_matches: 0,
                    mean_ev_loss: 0.0,
                    inaccuracies: 0,
                    mistakes: 0,
                    blunders: 0,
                });
                current_kyoku = Some(ks);
            }
            MjaiEvent::Tsumo { actor, pai } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    if pai != "?" && track_rings[*actor as usize] {
                        let k_idx = kyoku_labels.len() - 1;
                        let k_lbl = &kyoku_labels[k_idx];
                        let legal = ks.legal_v2_actions(*actor);
                        let p_act =
                            match_v2_self_turn_action_in_log(&events[idx + 1..], *actor, legal);
                        eval_v2_seat_frame(
                            ks, *actor, legal, false, p_act, k_idx, k_lbl, &mut rings,
                        );
                    }
                }
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    let (tile, is_aka) = parse_known_tile(pai)?;
                    let is_reach_discard = matches!(ks.phase, DecisionPhase::ReachDiscard { .. })
                        || (ks.players[*actor as usize].reach_declared
                            && !ks.players[*actor as usize].is_riichi);
                    // Open transient Claim window before auto-resolve so all active non-discarders emit exact V2 claim/NOOP frames.
                    ks.resolve_pending_claims_as_all_pass();
                    ks.kuikae_forbidden = 0;
                    ks.execute_discard_without_auto_resolve(
                        *actor,
                        tile,
                        is_aka,
                        is_reach_discard,
                        Some(*tsumogiri),
                    );
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act = match_v2_claim_action_in_log(
                                ks,
                                &events[idx + 1..],
                                *actor,
                                s,
                                tile,
                            );
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Chi { actor, .. } | MjaiEvent::Pon { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            if s == *actor {
                                let mask = ks.legal_v2_actions(s);
                                let p_act =
                                    match_v2_self_turn_action_in_log(&events[idx + 1..], s, mask);
                                eval_v2_seat_frame(
                                    ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings,
                                );
                            } else {
                                eval_v2_seat_frame(
                                    ks,
                                    s,
                                    V2LegalMask::NOOP_ONLY,
                                    false,
                                    None,
                                    k_idx,
                                    k_lbl,
                                    &mut rings,
                                );
                            }
                        }
                    }
                }
            }
            MjaiEvent::Daiminkan { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.apply_live_mjai_event(ev)?;
                    tracked_scores = ks.scores;
                    for s in 0..p_u8 {
                        if s != *actor && track_rings[s as usize] {
                            eval_v2_seat_frame(
                                ks,
                                s,
                                V2LegalMask::NOOP_ONLY,
                                true,
                                None,
                                k_idx,
                                k_lbl,
                                &mut rings,
                            );
                        }
                    }
                }
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    let (kt, a0) = parse_known_tile(&consumed[0])?;
                    let (_, a1) = parse_known_tile(&consumed[1])?;
                    let (_, a2) = parse_known_tile(&consumed[2])?;
                    let (_, a3) = parse_known_tile(&consumed[3])?;
                    let has_aka = a0 || a1 || a2 || a3;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((true, has_aka)));
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act =
                                match_v2_claim_action_in_log(ks, &events[idx + 1..], *actor, s, kt);
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    let (kt, k_aka) = parse_known_tile(pai)?;
                    ks.execute_self_kan_without_auto_resolve_ext(*actor, kt, Some((false, k_aka)));
                    tracked_scores = ks.scores;
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act =
                                match_v2_claim_action_in_log(ks, &events[idx + 1..], *actor, s, kt);
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Kita { actor, .. } => {
                if let Some(ks) = current_kyoku.as_mut() {
                    let k_idx = kyoku_labels.len() - 1;
                    let k_lbl = &kyoku_labels[k_idx];
                    ks.resolve_pending_claims_as_all_pass();
                    ks.execute_kita_without_auto_resolve(*actor);
                    tracked_scores = ks.scores;
                    let north = Tile34(30);
                    for pass_reviewed_first in [true, false] {
                        for s in 0..p_u8 {
                            if s == *actor
                                || !track_rings[s as usize]
                                || (review_seats[s as usize] != pass_reviewed_first)
                            {
                                continue;
                            }
                            let mask = ks.legal_v2_actions(s);
                            let p_act = match_v2_claim_action_in_log(
                                ks,
                                &events[idx + 1..],
                                *actor,
                                s,
                                north,
                            );
                            eval_v2_seat_frame(ks, s, mask, false, p_act, k_idx, k_lbl, &mut rings);
                        }
                    }
                }
            }
            MjaiEvent::Reach { .. }
            | MjaiEvent::ReachAccepted { .. }
            | MjaiEvent::Dora { .. }
            | MjaiEvent::Hora { .. }
            | MjaiEvent::Ryukyoku { .. }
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

    for d in &decisions {
        if let Some(ksum) = kyoku_summaries.get_mut(d.kyoku_index) {
            ksum.decisions += 1;
            if d.is_top1_match {
                ksum.top1_matches += 1;
            }
            ksum.mean_ev_loss += f64::from(d.ev_loss);
            match d.severity {
                BlunderSeverity::Optimal => {}
                BlunderSeverity::Inaccuracy => ksum.inaccuracies += 1,
                BlunderSeverity::Mistake => ksum.mistakes += 1,
                BlunderSeverity::Blunder => ksum.blunders += 1,
            }
        }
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
