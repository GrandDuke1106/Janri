//! Bidirectional `mjai` JSON protocol event definitions and `Action` translator.

use crate::action::{Action, DecisionPhase};
use crate::meld::classify_chi_action;
use crate::state::KyokuState;
use anyhow::{Context, Result, bail};
use janri_shanten::{MjaiTile, Tile34};
use serde::{Deserialize, Serialize};

/// Complete `mjai` JSONL protocol event representation.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MjaiEvent {
    StartGame {
        #[serde(default)]
        names: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        kyoku_first: Option<u8>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        aka_flag: Option<bool>,
    },
    StartKyoku {
        bakaze: String,
        kyoku: u8,
        honba: u8,
        kyotaku: u8,
        oya: u8,
        dora_marker: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<[i32; 4]>,
        tehais: [[String; 13]; 4],
    },
    Tsumo {
        actor: u8,
        pai: String,
    },
    Dahai {
        actor: u8,
        pai: String,
        tsumogiri: bool,
    },
    Reach {
        actor: u8,
    },
    ReachAccepted {
        actor: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deltas: Option<[i32; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<[i32; 4]>,
    },
    Chi {
        actor: u8,
        target: u8,
        pai: String,
        consumed: [String; 2],
    },
    Pon {
        actor: u8,
        target: u8,
        pai: String,
        consumed: [String; 2],
    },
    Daiminkan {
        actor: u8,
        target: u8,
        pai: String,
        consumed: [String; 3],
    },
    Kakan {
        actor: u8,
        pai: String,
        consumed: [String; 3],
    },
    Ankan {
        actor: u8,
        consumed: [String; 4],
    },
    Dora {
        dora_marker: String,
    },
    Hora {
        actor: u8,
        target: u8,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        pai: Option<String>,
        #[serde(default, alias = "uradora_markers")]
        ura_markers: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deltas: Option<[i32; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<[i32; 4]>,
    },
    Ryukyoku {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reason: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        deltas: Option<[i32; 4]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        scores: Option<[i32; 4]>,
    },
    EndKyoku,
    EndGame,
    None,
}

#[inline]
pub fn parse_known_tile(s: &str) -> Result<(Tile34, bool)> {
    match Tile34::parse_mjai(s) {
        Some(MjaiTile::Known { tile, is_aka }) => Ok((tile, is_aka)),
        Some(MjaiTile::Unknown) => {
            bail!("unexpected unknown '?' tile where concrete tile required")
        }
        Option::None => bail!("invalid mjai tile token: '{s}'"),
    }
}

#[inline]
pub fn parse_bakaze(s: &str) -> Result<u8> {
    match s {
        "E" => Ok(0),
        "S" => Ok(1),
        "W" => Ok(2),
        "N" => Ok(3),
        _ => bail!("invalid bakaze '{s}'"),
    }
}

pub type DecodedChi = (Tile34, bool, Action, [(Tile34, bool); 2]);

/// Decode a `chi` event's `(pai, consumed)` into canonical `Action::{CHI_LOW, CHI_MID, CHI_HIGH}`
/// and parsed consumed pairs.
pub fn decode_mjai_chi(pai: &str, consumed: &[String; 2]) -> Result<DecodedChi> {
    let (called_t, called_aka) = parse_known_tile(pai)?;
    let (c0, a0) = parse_known_tile(&consumed[0])?;
    let (c1, a1) = parse_known_tile(&consumed[1])?;
    let base_idx = called_t.0.min(c0.0).min(c1.0);
    let act = classify_chi_action(Tile34(base_idx), called_t)
        .with_context(|| format!("non-contiguous chi tiles: {pai} with {consumed:?}"))?;
    Ok((called_t, called_aka, act, [(c0, a0), (c1, a1)]))
}

/// Translate a chosen `Action` (`0..=45`) by `seat` in `kyoku` into its outgoing `MjaiEvent` response
/// for live `mjai` Bot play. Note: if `action == Action::KAN` in `SelfTurn` with `>= 2` kan candidates,
/// the caller first resolves the second-step `KanSelect` tile `kan_tile` and passes `Some(kan_tile)`.
pub fn action_to_mjai_response(
    kyoku: &KyokuState,
    seat: u8,
    action: Action,
    resolved_kan_tile: Option<Tile34>,
) -> MjaiEvent {
    let p = &kyoku.players[seat as usize];
    match action {
        Action::PASS => MjaiEvent::None,
        Action::REACH => MjaiEvent::Reach { actor: seat },
        Action::RYUKYOKU => MjaiEvent::Ryukyoku {
            reason: Some("kyushukyuhai".to_string()),
            deltas: Option::None,
            scores: Option::None,
        },
        Action::HORA => match kyoku.phase {
            DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                ..
            } => MjaiEvent::Hora {
                actor: seat,
                target: discarder,
                pai: Some(tile.to_mjai_str(is_aka).to_string()),
                ura_markers: Vec::new(),
                deltas: Option::None,
                scores: Option::None,
            },
            _ => {
                let (wt, w_aka) = p.last_drawn.unwrap_or((Tile34(0), false));
                MjaiEvent::Hora {
                    actor: seat,
                    target: seat,
                    pai: Some(wt.to_mjai_str(w_aka).to_string()),
                    ura_markers: Vec::new(),
                    deltas: Option::None,
                    scores: Option::None,
                }
            }
        },
        Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH => {
            let DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                ..
            } = kyoku.phase
            else {
                return MjaiEvent::None;
            };
            let (_, p1, p2) = crate::meld::chi_partners(action, tile).unwrap();
            let a1 = p1.aka_slot().is_some_and(|s| p.hand.aka[s]);
            let a2 = p2.aka_slot().is_some_and(|s| p.hand.aka[s]);
            MjaiEvent::Chi {
                actor: seat,
                target: discarder,
                pai: tile.to_mjai_str(is_aka).to_string(),
                consumed: [
                    p1.to_mjai_str(a1).to_string(),
                    p2.to_mjai_str(a2).to_string(),
                ],
            }
        }
        Action::PON => {
            let DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                ..
            } = kyoku.phase
            else {
                return MjaiEvent::None;
            };
            let has_aka_in_hand = tile.aka_slot().is_some_and(|s| p.hand.aka[s]) && !is_aka;
            MjaiEvent::Pon {
                actor: seat,
                target: discarder,
                pai: tile.to_mjai_str(is_aka).to_string(),
                consumed: [
                    tile.to_mjai_str(has_aka_in_hand).to_string(),
                    tile.to_mjai_str(false).to_string(),
                ],
            }
        }
        Action::KAN => match kyoku.phase {
            DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                ..
            } => {
                let has_aka_in_hand = tile.aka_slot().is_some_and(|s| p.hand.aka[s]) && !is_aka;
                MjaiEvent::Daiminkan {
                    actor: seat,
                    target: discarder,
                    pai: tile.to_mjai_str(is_aka).to_string(),
                    consumed: [
                        tile.to_mjai_str(has_aka_in_hand).to_string(),
                        tile.to_mjai_str(false).to_string(),
                        tile.to_mjai_str(false).to_string(),
                    ],
                }
            }
            _ => {
                let kt = resolved_kan_tile.unwrap_or_else(|| {
                    let m = kyoku.kan_candidates_mask(seat);
                    Tile34(m.trailing_zeros() as u8)
                });
                format_self_kan_event(p, seat, kt)
            }
        },
        _ if kyoku.phase.is_kan_select() => {
            let kt = action.as_kan_tile().unwrap_or(Tile34(0));
            format_self_kan_event(p, seat, kt)
        }
        _ if action.is_discard() => {
            let (tile, is_aka) = action.as_discard().unwrap();
            let tsumogiri = p.last_drawn == Some((tile, is_aka));
            MjaiEvent::Dahai {
                actor: seat,
                pai: tile.to_mjai_str(is_aka).to_string(),
                tsumogiri,
            }
        }
        _ => MjaiEvent::None,
    }
}

fn format_self_kan_event(p: &crate::state::PlayerState, seat: u8, kt: Tile34) -> MjaiEvent {
    if p.hand.counts[kt.index()] == 4 {
        let has_aka = kt.aka_slot().is_some_and(|s| p.hand.aka[s]);
        MjaiEvent::Ankan {
            actor: seat,
            consumed: [
                kt.to_mjai_str(has_aka).to_string(),
                kt.to_mjai_str(false).to_string(),
                kt.to_mjai_str(false).to_string(),
                kt.to_mjai_str(false).to_string(),
            ],
        }
    } else {
        let add_aka = kt.aka_slot().is_some_and(|s| p.hand.aka[s]);
        let meld_aka = p
            .melds
            .iter()
            .find(|m| m.kind == janri_shanten::MeldKind::Pon && m.base_tile == kt)
            .is_some_and(|m| m.aka_count > 0);
        MjaiEvent::Kakan {
            actor: seat,
            pai: kt.to_mjai_str(add_aka).to_string(),
            consumed: [
                kt.to_mjai_str(meld_aka).to_string(),
                kt.to_mjai_str(false).to_string(),
                kt.to_mjai_str(false).to_string(),
            ],
        }
    }
}

impl KyokuState {
    /// Construct a stream-driven `KyokuState` from a `StartKyoku` `MjaiEvent`
    /// (supports both omniscient replay logs and live partial-information `"?"` bot streams).
    #[allow(clippy::too_many_arguments)]
    pub fn from_start_kyoku_mjai(
        rules: crate::ruleset::RulesetConfig,
        bakaze: &str,
        kyoku: u8,
        honba: u8,
        kyotaku: u8,
        oya: u8,
        dora_marker: &str,
        scores: Option<[i32; 4]>,
        fallback_scores: [i32; 4],
        tehais: &[[String; 13]; 4],
    ) -> Result<Self> {
        if oya >= 4 {
            bail!("invalid oya seat {oya} in StartKyoku (expected 0..=3)");
        }
        let rw = parse_bakaze(bakaze)?;
        let k_idx = kyoku.checked_sub(1).context("kyoku must be 1..=4")?;
        if k_idx >= 4 {
            bail!("invalid kyoku {kyoku} in StartKyoku (expected 1..=4)");
        }
        let init_scores = scores.unwrap_or(fallback_scores);
        let (dora_t, dora_aka) = parse_known_tile(dora_marker)?;
        let mut players: [crate::state::PlayerState; 4] = Default::default();
        for (seat, hand_strs) in tehais.iter().enumerate() {
            for ts in hand_strs {
                match Tile34::parse_mjai(ts) {
                    Some(MjaiTile::Known { tile, is_aka }) => {
                        if !players[seat].hand.add(tile, is_aka) {
                            bail!("more than 4 copies of tile '{ts}' in StartKyoku");
                        }
                    }
                    Some(MjaiTile::Unknown) => {
                        players[seat].unknown_tiles += 1;
                    }
                    Option::None => bail!("invalid mjai tehai token '{ts}'"),
                }
            }
        }
        let mut ks = Self::new_from_stream(
            rules,
            rw,
            k_idx,
            honba,
            kyotaku,
            oya,
            init_scores,
            dora_t,
            players,
        );
        ks.record_dora_indicator_aka(dora_t, dora_aka);
        Ok(ks)
    }

    fn auto_pass_pending_claims(&mut self) {
        if matches!(self.phase, DecisionPhase::Claim { .. }) {
            for slot in &mut self.claim_responses {
                if slot.is_none() {
                    *slot = Some(Action::PASS);
                }
            }
            self.try_resolve_claims();
        }
    }

    fn finalize_non_ron_claim_preamble(&mut self, called_tile: Tile34) {
        if let Some(r_actor) = self.pending_reach_actor.take() {
            self.scores[r_actor as usize] -= 1000;
            self.kyotaku += 1;
            self.players[r_actor as usize].is_riichi = true;
            self.players[r_actor as usize].is_ippatsu = true;
        }
        if let DecisionPhase::Claim { discarder, .. } = self.phase {
            for opp in 0..4u8 {
                if opp == discarder {
                    continue;
                }
                let waits = self.players[opp as usize].current_waits_mask();
                let in_r = self.players[opp as usize].is_riichi;
                self.players[opp as usize]
                    .furiten
                    .record_passed_tile(called_tile, waits, in_r);
            }
        }
        self.flush_pending_kan_dora();
    }

    /// Incrementally advance `KyokuState` on an incoming `MjaiEvent` in live `mjai` Bot,
    /// `riichi.dev` WebSocket client, or omniscient game Reviewer mode.
    pub fn apply_live_mjai_event(&mut self, ev: &MjaiEvent) -> Result<()> {
        match ev {
            MjaiEvent::StartGame { .. } | MjaiEvent::StartKyoku { .. } | MjaiEvent::None => {}
            MjaiEvent::Tsumo { actor, pai } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in Tsumo");
                }
                self.auto_pass_pending_claims();
                self.live_remaining = self.live_remaining.saturating_sub(1);
                self.phase = DecisionPhase::SelfTurn { actor: *actor };
                match Tile34::parse_mjai(pai) {
                    Some(MjaiTile::Known { tile, is_aka }) => {
                        self.players[*actor as usize].hand.add(tile, is_aka);
                        self.players[*actor as usize].last_drawn = Some((tile, is_aka));
                    }
                    Some(MjaiTile::Unknown) => {
                        self.players[*actor as usize].unknown_tiles += 1;
                        self.players[*actor as usize].last_drawn = Option::None;
                    }
                    Option::None => bail!("invalid tsumo tile '{pai}'"),
                }
            }
            MjaiEvent::Reach { actor } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in Reach");
                }
                self.auto_pass_pending_claims();
                self.players[*actor as usize].reach_declared = true;
                self.phase = DecisionPhase::ReachDiscard { actor: *actor };
            }
            MjaiEvent::Dahai {
                actor,
                pai,
                tsumogiri,
            } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in Dahai");
                }
                if matches!(self.phase, DecisionPhase::Claim { .. }) {
                    self.auto_pass_pending_claims();
                }
                let (tile, is_aka) = parse_known_tile(pai)?;
                let is_reach_discard = matches!(self.phase, DecisionPhase::ReachDiscard { .. })
                    || (self.players[*actor as usize].reach_declared
                        && !self.players[*actor as usize].is_riichi);
                self.kuikae_forbidden = 0;
                self.execute_discard(*actor, tile, is_aka, is_reach_discard, Some(*tsumogiri));
            }
            MjaiEvent::ReachAccepted {
                actor,
                scores,
                deltas,
            } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in ReachAccepted");
                }
                if self.pending_reach_actor == Some(*actor)
                    || !self.players[*actor as usize].is_riichi
                {
                    if self.pending_reach_actor.take() == Some(*actor) {
                        self.scores[*actor as usize] -= 1000;
                        self.kyotaku += 1;
                    } else if let Some(d) = deltas {
                        for (s, &dv) in self.scores.iter_mut().zip(d.iter()) {
                            *s += dv;
                        }
                        self.kyotaku += 1;
                    } else {
                        self.scores[*actor as usize] -= 1000;
                        self.kyotaku += 1;
                    }
                    self.players[*actor as usize].is_riichi = true;
                    self.players[*actor as usize].is_ippatsu = true;
                }
                if let Some(sc) = scores {
                    self.scores = *sc;
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                if *actor >= 4 || *target >= 4 {
                    bail!("invalid actor/target ({actor}, {target}) in Chi");
                }
                let (called_t, called_aka, chi_act, pairs) = decode_mjai_chi(pai, consumed)?;
                self.finalize_non_ron_claim_preamble(called_t);
                self.execute_chi(*actor, *target, called_t, called_aka, chi_act, Some(pairs));
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                if *actor >= 4 || *target >= 4 {
                    bail!("invalid actor/target ({actor}, {target}) in Pon");
                }
                let (called_t, called_aka) = parse_known_tile(pai)?;
                let (_, a0) = parse_known_tile(&consumed[0])?;
                let (_, a1) = parse_known_tile(&consumed[1])?;
                self.finalize_non_ron_claim_preamble(called_t);
                self.execute_pon(
                    *actor,
                    *target,
                    called_t,
                    called_aka,
                    Some(u8::from(a0) + u8::from(a1)),
                );
            }
            MjaiEvent::Daiminkan {
                actor, target, pai, ..
            } => {
                if *actor >= 4 || *target >= 4 {
                    bail!("invalid actor/target ({actor}, {target}) in Daiminkan");
                }
                let (called_t, called_aka) = parse_known_tile(pai)?;
                self.finalize_non_ron_claim_preamble(called_t);
                self.execute_daiminkan(*actor, *target, called_t, called_aka);
            }
            MjaiEvent::Ankan { actor, consumed } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in Ankan");
                }
                self.auto_pass_pending_claims();
                let (kt, a0) = parse_known_tile(&consumed[0])?;
                let (_, a1) = parse_known_tile(&consumed[1])?;
                let (_, a2) = parse_known_tile(&consumed[2])?;
                let (_, a3) = parse_known_tile(&consumed[3])?;
                let has_aka = a0 || a1 || a2 || a3;
                self.execute_self_kan(*actor, kt, Some((true, has_aka)));
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                if *actor >= 4 {
                    bail!("invalid actor {actor} in Kakan");
                }
                self.auto_pass_pending_claims();
                let (kt, add_aka) = parse_known_tile(pai)?;
                self.execute_self_kan(*actor, kt, Some((false, add_aka)));
            }
            MjaiEvent::Dora { dora_marker } => {
                if matches!(
                    self.phase,
                    DecisionPhase::Claim { is_kakan: true, .. }
                        | DecisionPhase::Claim { is_ankan: true, .. }
                ) {
                    self.auto_pass_pending_claims();
                }
                let (dt, d_aka) = parse_known_tile(dora_marker)?;
                self.push_revealed_dora(dt, d_aka);
                self.pending_kan_dora = self.pending_kan_dora.saturating_sub(1);
            }
            MjaiEvent::Hora {
                actor,
                target,
                scores,
                deltas,
                ..
            } => {
                // If an opponent Ron'd a Riichi declaration tile, `ReachAccepted` never fired so no 1000 stick was paid!
                self.pending_reach_actor = Option::None;
                if *actor < 4 {
                    self.stream_won_mask |= 1u8 << *actor;
                    if *actor != *target && *target < 4 {
                        self.stream_dealt_in_mask |= 1u8 << *target;
                    }
                }
                if let Some(sc) = scores {
                    self.scores = *sc;
                } else if let Some(d) = deltas {
                    for (s, &dv) in self.scores.iter_mut().zip(d.iter()) {
                        *s += dv;
                    }
                }
                self.kyotaku = 0;
                self.phase = DecisionPhase::Finished;
            }
            MjaiEvent::Ryukyoku { scores, deltas, .. } => {
                self.pending_reach_actor = Option::None;
                if let Some(sc) = scores {
                    self.scores = *sc;
                } else if let Some(d) = deltas {
                    for (s, &dv) in self.scores.iter_mut().zip(d.iter()) {
                        *s += dv;
                    }
                }
                self.phase = DecisionPhase::Finished;
            }
            MjaiEvent::EndKyoku | MjaiEvent::EndGame => {
                self.phase = DecisionPhase::Finished;
            }
        }
        Ok(())
    }
}
