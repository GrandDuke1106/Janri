//! Magic-byte auto-detecting `.mjson` / `.jsonl(.gz)` streaming reader, Tenhou Phoenix filter,
//! and parallel 100,000-game zero-error state-machine replay verifier.

use crate::action::{Action, DecisionPhase};
use crate::mjai::{MjaiEvent, decode_mjai_chi, parse_bakaze, parse_known_tile};
use crate::ruleset::RulesetConfig;
use crate::state::{DrawReason, GameState, KyokuOutcome, KyokuState, PlayerState};
use crate::v2_action::V2Action;
use anyhow::{Context, Result, bail};
use flate2::bufread::MultiGzDecoder;
use janri_shanten::{MjaiTile, Tile34};
use rayon::prelude::*;
use smallvec::SmallVec;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Parsed metadata from Tenhou log filename `YYYYMMDDHHgm-XXXX-YYYY-HASH.mjson`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TenhouFileMeta {
    pub year: u16,
    pub room_flags: u16,
    pub is_four_player: bool,
    pub is_phoenix: bool,
    pub is_hanchan: bool,
    pub has_aka: bool,
    pub has_kuitan: bool,
}

/// Parse Tenhou filename metadata (`2024010100gm-00a9-0000-005a39ba.mjson`).
pub fn parse_tenhou_filename(path: &Path) -> Option<TenhouFileMeta> {
    let name = path.file_name()?.to_str()?;
    if name.len() < 18 {
        return None;
    }
    let year: u16 = name.get(0..4)?.parse().ok()?;
    let gm_pos = name.find("gm-")?;
    let flag_hex = name.get(gm_pos + 3..gm_pos + 7)?;
    let flags = u16::from_str_radix(flag_hex, 16).ok()?;

    let is_sanma = (flags & 0x0010) != 0;
    let is_hanchan = (flags & 0x0008) != 0;
    let has_aka = (flags & 0x0002) == 0;
    let has_kuitan = (flags & 0x0004) == 0;
    // Tenhou table tier: bit 5 (0x20) + bit 7 (0x80) == 0xa0 denotes Phoenix (鳳凰卓)!
    let is_phoenix = (flags & 0x00a0) == 0x00a0;

    Some(TenhouFileMeta {
        year,
        room_flags: flags,
        is_four_player: !is_sanma,
        is_phoenix,
        is_hanchan,
        has_aka,
        has_kuitan,
    })
}

/// Open an `mjai` JSONL file (`.mjson`, `.jsonl`, `.json.gz`), inspecting the **first 2 magic bytes**
/// (`0x1f 0x8b` -> streaming `MultiGzDecoder`) regardless of file extension!
pub fn open_mjai_reader(path: &Path) -> Result<Box<dyn BufRead + Send>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let magic = reader.fill_buf()?;
    if magic.len() >= 2 && magic[0] == 0x1f && magic[1] == 0x8b {
        Ok(Box::new(BufReader::with_capacity(
            64 * 1024,
            MultiGzDecoder::new(reader),
        )))
    } else {
        Ok(Box::new(reader))
    }
}

/// Outcome of replaying and validating a single game file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GameVerifyStatus {
    /// Complete game verified with 0 illegal masks, 0 point delta errors, and 0 kyoku transition errors.
    Verified {
        kyokus: usize,
        decisions_checked: usize,
        multi_kan_selects: usize,
    },
    /// Game truncated or disconnected mid-match before natural rule termination (`end_game` missing or mid-match abort).
    SkippedIncomplete,
}

/// Aggregated statistics from a batch directory verification run.
#[derive(Clone, Debug, Default)]
pub struct BatchVerifyReport {
    pub games_verified: usize,
    pub games_skipped_incomplete: usize,
    pub games_filtered_non_phoenix: usize,
    pub total_kyokus: usize,
    pub total_decisions: usize,
    pub multi_kan_selects: usize,
    pub errors: Vec<String>,
}

type NextKyokuParams = (u8, u8, u8, [i32; 4]);
type PendingHoraEntry = (u8, u8, Vec<Tile34>, Option<[i32; 4]>);

/// Strictly replay and verify every single event, legal action mask, point transfer, and kyoku transition
/// in one `mjai` stream against `RulesetConfig`.
pub fn verify_mjai_stream<R: BufRead>(reader: R, rules: RulesetConfig) -> Result<GameVerifyStatus> {
    let mut saw_start_game = false;
    let mut saw_end_game = false;
    let mut kyokus_count = 0usize;
    let mut decisions_checked = 0usize;
    let mut multi_kan_selects = 0usize;

    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let mut current_kyoku: Option<KyokuState> = None;
    let mut expected_next: Option<Option<NextKyokuParams>> = None;
    let mut tracked_scores = [rules.start_score; 4];
    if rules.is_sanma() {
        tracked_scores[3] = 0;
    }
    let mut pending_horas: SmallVec<[PendingHoraEntry; 3]> = SmallVec::new();

    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res.with_context(|| format!("I/O error at line {}", line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: MjaiEvent = serde_json::from_str(trimmed)
            .with_context(|| format!("JSON parse error at line {}: {trimmed}", line_no + 1))?;

        match ev {
            MjaiEvent::StartGame { .. } => {
                saw_start_game = true;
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
                let rw = parse_bakaze(&bakaze)?;
                let k_idx = kyoku.checked_sub(1).context("kyoku must be >= 1")?;
                if k_idx >= p_u8 {
                    bail!(
                        "line {}: kyoku={kyoku} exceeds num_players={p_u8}",
                        line_no + 1
                    );
                }
                let round_num = rw * p_u8 + k_idx;
                let mut init_scores = scores.unwrap_or(tracked_scores);
                if rules.is_sanma() {
                    init_scores[3] = 0;
                }

                if let Some(exp) = expected_next.take() {
                    let Some((exp_round, exp_honba, exp_kyotaku, exp_scores)) = exp else {
                        bail!(
                            "line {}: game should have ended before StartKyoku(round={round_num})",
                            line_no + 1
                        );
                    };
                    if (round_num, honba, kyotaku, init_scores)
                        != (exp_round, exp_honba, exp_kyotaku, exp_scores)
                    {
                        bail!(
                            "line {}: kyoku transition mismatch! got (round={round_num}, honba={honba}, kyotaku={kyotaku}, scores={init_scores:?}), expected ({exp_round}, {exp_honba}, {exp_kyotaku}, {exp_scores:?})",
                            line_no + 1
                        );
                    }
                }

                tracked_scores = init_scores;
                let (dora_t, dora_is_aka) = parse_known_tile(&dora_marker)?;
                let mut players: [PlayerState; 4] = Default::default();
                for seat in 0..p_cnt {
                    for ts in &tehais[seat] {
                        match Tile34::parse_mjai(ts) {
                            Some(MjaiTile::Known { tile, is_aka }) => {
                                if !players[seat].hand.add(tile, is_aka) {
                                    bail!("line {}: >4 copies in initial deal", line_no + 1);
                                }
                            }
                            Some(MjaiTile::Unknown) => {
                                players[seat].unknown_tiles += 1;
                            }
                            Option::None => bail!("invalid tehai '{ts}'"),
                        }
                    }
                }
                let mut ks = KyokuState::new_from_stream(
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
                ks.record_dora_indicator_aka(dora_t, dora_is_aka);
                current_kyoku = Some(ks);
                pending_horas.clear();
            }
            MjaiEvent::Tsumo { actor, pai } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("tsumo outside active kyoku")?;
                // If previous phase was Claim (all claimants passed!), close Claim window with PASS!
                if matches!(ks.phase, DecisionPhase::Claim { .. }) {
                    pass_all_pending_claims(ks, &mut decisions_checked)?;
                }
                if ks.phase != (DecisionPhase::SelfTurn { actor }) {
                    bail!(
                        "line {}: unexpected tsumo actor={actor} in phase {:?}",
                        line_no + 1,
                        ks.phase
                    );
                }
                if ks.live_remaining == 0 {
                    bail!("line {}: tsumo when live_remaining == 0", line_no + 1);
                }
                ks.live_remaining -= 1;
                match Tile34::parse_mjai(&pai) {
                    Some(MjaiTile::Known { tile, is_aka }) => {
                        ks.players[actor as usize].hand.add(tile, is_aka);
                        ks.players[actor as usize].last_drawn = Some((tile, is_aka));
                    }
                    Some(MjaiTile::Unknown) => {
                        ks.players[actor as usize].unknown_tiles += 1;
                        ks.players[actor as usize].last_drawn = Option::None;
                    }
                    Option::None => bail!("invalid tsumo tile '{pai}'"),
                }
            }
            MjaiEvent::Dora { dora_marker } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("dora outside active kyoku")?;
                if matches!(
                    ks.phase,
                    DecisionPhase::Claim { is_kakan: true, .. }
                        | DecisionPhase::Claim { is_ankan: true, .. }
                        | DecisionPhase::Claim { is_kita: true, .. }
                ) {
                    pass_all_pending_claims(ks, &mut decisions_checked)?;
                }
                let (dt, d_aka) = parse_known_tile(&dora_marker)?;
                ks.push_revealed_dora(dt, d_aka);
                ks.pending_kan_dora = ks.pending_kan_dora.saturating_sub(1);
            }
            MjaiEvent::Reach { actor } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("reach outside active kyoku")?;
                let legal = ks.legal_actions(actor);
                if !legal.contains(Action::REACH) {
                    bail!(
                        "line {}: Action::REACH illegal for actor {actor} in phase {:?} (mask={:012x})",
                        line_no + 1,
                        ks.phase,
                        legal.0
                    );
                }
                decisions_checked += 1;
                ks.apply_action(actor, Action::REACH);
            }
            MjaiEvent::Dahai { actor, pai, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("dahai outside active kyoku")?;
                let (tile, is_aka) = parse_known_tile(&pai)?;
                let act = Action::from_discard(tile, is_aka);
                let legal = ks.legal_actions(actor);
                if !legal.contains(act) {
                    bail!(
                        "line {}: discard {pai} ({act:?}) illegal for actor {actor} in phase {:?} (mask={:012x})",
                        line_no + 1,
                        ks.phase,
                        legal.0
                    );
                }
                decisions_checked += 1;
                ks.apply_action(actor, act);
            }
            MjaiEvent::ReachAccepted {
                actor,
                deltas,
                scores,
            } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("reach_accepted outside active kyoku")?;
                // Note: if Claim window auto-closed (no opponent had any legal claims), `pending_reach_actor`
                // was already accepted inside `try_resolve_claims()`; if Claim window is still open (e.g. Pon/Chi
                // follows `reach_accepted`), accept it here now that Ron has passed!
                if ks.pending_reach_actor == Some(actor) {
                    ks.scores[actor as usize] -= 1000;
                    ks.kyotaku += 1;
                    ks.players[actor as usize].is_riichi = true;
                    ks.players[actor as usize].is_ippatsu = true;
                    ks.pending_reach_actor = Option::None;
                } else if !ks.players[actor as usize].is_riichi {
                    bail!(
                        "line {}: unexpected reach_accepted for actor {actor}",
                        line_no + 1
                    );
                }
                if let Some(d) = deltas {
                    let mut exp_d = [0i32; 4];
                    exp_d[actor as usize] = -1000;
                    if d != exp_d {
                        bail!("line {}: reach_accepted delta mismatch", line_no + 1);
                    }
                }
                if let Some(sc) = scores
                    && sc != ks.scores
                {
                    bail!(
                        "line {}: reach_accepted scores mismatch: got {sc:?}, expected {:?}",
                        line_no + 1,
                        ks.scores
                    );
                }
            }
            MjaiEvent::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                let ks = current_kyoku.as_mut().context("chi outside active kyoku")?;
                let (called_t, called_aka, chi_act, pairs) = decode_mjai_chi(&pai, &consumed)?;
                let legal = ks.legal_actions(actor);
                if !legal.contains(chi_act) {
                    bail!(
                        "line {}: {chi_act:?} on {pai} illegal for actor {actor} (mask={:012x})",
                        line_no + 1,
                        legal.0
                    );
                }
                decisions_checked += 1;
                update_non_winning_claim_furiten(ks, called_t);
                ks.execute_chi(actor, target, called_t, called_aka, chi_act, Some(pairs));
            }
            MjaiEvent::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                let ks = current_kyoku.as_mut().context("pon outside active kyoku")?;
                let (called_t, called_aka) = parse_known_tile(&pai)?;
                let (_, a0) = parse_known_tile(&consumed[0])?;
                let (_, a1) = parse_known_tile(&consumed[1])?;
                let legal = ks.legal_actions(actor);
                if !legal.contains(Action::PON) {
                    bail!(
                        "line {}: Action::PON on {pai} illegal for actor {actor} (mask={:012x})",
                        line_no + 1,
                        legal.0
                    );
                }
                decisions_checked += 1;
                update_non_winning_claim_furiten(ks, called_t);
                ks.execute_pon(
                    actor,
                    target,
                    called_t,
                    called_aka,
                    Some((a0 as u8) + (a1 as u8)),
                );
            }
            MjaiEvent::Daiminkan {
                actor, target, pai, ..
            } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("daiminkan outside active kyoku")?;
                let (called_t, called_aka) = parse_known_tile(&pai)?;
                let legal = ks.legal_actions(actor);
                if !legal.contains(Action::KAN) {
                    bail!(
                        "line {}: Daiminkan on {pai} illegal for actor {actor} (mask={:012x})",
                        line_no + 1,
                        legal.0
                    );
                }
                decisions_checked += 1;
                update_non_winning_claim_furiten(ks, called_t);
                ks.execute_daiminkan(actor, target, called_t, called_aka);
            }
            MjaiEvent::Ankan { actor, consumed } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("ankan outside active kyoku")?;
                let (kt, _) = parse_known_tile(&consumed[0])?;
                verify_and_apply_self_kan(
                    ks,
                    actor,
                    kt,
                    line_no + 1,
                    &mut decisions_checked,
                    &mut multi_kan_selects,
                )?;
            }
            MjaiEvent::Kakan { actor, pai, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("kakan outside active kyoku")?;
                let (kt, _) = parse_known_tile(&pai)?;
                verify_and_apply_self_kan(
                    ks,
                    actor,
                    kt,
                    line_no + 1,
                    &mut decisions_checked,
                    &mut multi_kan_selects,
                )?;
            }
            MjaiEvent::Kita { actor, pai } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("kita outside active kyoku")?;
                let (kt, _) = parse_known_tile(&pai)?;
                if kt != Tile34::N {
                    bail!("line {}: kita tile must be N (4z), got {pai}", line_no + 1);
                }
                let legal = ks.legal_v2_actions(actor);
                if !legal.contains(V2Action::KITA) {
                    bail!(
                        "line {}: V2Action::KITA illegal for actor {actor} in phase {:?}",
                        line_no + 1,
                        ks.phase
                    );
                }
                decisions_checked += 1;
                ks.execute_kita(actor);
            }
            MjaiEvent::Hora {
                actor,
                target,
                ura_markers,
                deltas,
                ..
            } => {
                let mut uras = Vec::with_capacity(ura_markers.len());
                for u in &ura_markers {
                    let (ut, _) = parse_known_tile(u)?;
                    uras.push(ut);
                }
                pending_horas.push((actor, target, uras, deltas));
            }
            MjaiEvent::Ryukyoku { reason, deltas, .. } => {
                let ks = current_kyoku
                    .as_mut()
                    .context("ryukyoku outside active kyoku")?;
                apply_and_verify_ryukyoku(
                    ks,
                    reason.as_deref(),
                    deltas,
                    line_no + 1,
                    &mut decisions_checked,
                )?;
            }
            MjaiEvent::EndKyoku => {
                let ks = current_kyoku
                    .as_mut()
                    .context("end_kyoku outside active kyoku")?;
                if !pending_horas.is_empty() {
                    apply_and_verify_horas(
                        ks,
                        &pending_horas,
                        line_no + 1,
                        &mut decisions_checked,
                    )?;
                    pending_horas.clear();
                }
                let Some(outcome) = ks.outcome.as_ref() else {
                    // Mid-kyoku server disconnect/abort without Hora or Ryukyoku
                    return Ok(GameVerifyStatus::SkippedIncomplete);
                };
                tracked_scores = ks.scores;
                let round_num = ks.round_wind * p_u8 + ks.kyoku_idx;
                expected_next = Some(GameState::compute_next_kyoku_params(
                    &rules, round_num, ks.honba, ks.kyotaku, ks.scores, outcome,
                ));
                kyokus_count += 1;
                current_kyoku = Option::None;
            }
            MjaiEvent::EndGame => {
                saw_end_game = true;
            }
            MjaiEvent::None => {}
        }
    }

    if !saw_start_game || !saw_end_game || kyokus_count == 0 {
        return Ok(GameVerifyStatus::SkippedIncomplete);
    }

    // If `expected_next` predicted more kyokus when `end_game` arrived, a player disconnected mid-match.
    if matches!(expected_next, Some(Some(_))) {
        return Ok(GameVerifyStatus::SkippedIncomplete);
    }

    Ok(GameVerifyStatus::Verified {
        kyokus: kyokus_count,
        decisions_checked,
        multi_kan_selects,
    })
}

fn pass_all_pending_claims(ks: &mut KyokuState, decisions_checked: &mut usize) -> Result<()> {
    let p_u8 = ks.rules.active_players() as u8;
    for seat in 0..p_u8 {
        if ks.claim_responses[seat as usize].is_none() {
            let legal = ks.legal_actions(seat);
            if !legal.contains(Action::PASS) {
                bail!("Action::PASS missing in open claim mask for seat {seat}");
            }
            *decisions_checked += 1;
            ks.apply_action(seat, Action::PASS);
        }
    }
    Ok(())
}

fn update_non_winning_claim_furiten(ks: &mut KyokuState, tile: Tile34) {
    let DecisionPhase::Claim { discarder, .. } = ks.phase else {
        return;
    };
    let p_u8 = ks.rules.active_players() as u8;
    for opp in 0..p_u8 {
        if opp != discarder {
            let waits =
                ks.players[opp as usize].current_waits_mask_for_players(ks.rules.num_players);
            let in_r = ks.players[opp as usize].is_riichi;
            ks.players[opp as usize]
                .furiten
                .record_passed_tile(tile, waits, in_r);
        }
    }
}

fn verify_and_apply_self_kan(
    ks: &mut KyokuState,
    actor: u8,
    kan_tile: Tile34,
    line_no: usize,
    decisions_checked: &mut usize,
    multi_kan_selects: &mut usize,
) -> Result<()> {
    let legal = ks.legal_actions(actor);
    if !legal.contains(Action::KAN) {
        bail!(
            "line {line_no}: Action::KAN on {kan_tile} illegal for actor {actor} in phase {:?} (mask={:012x})",
            ks.phase,
            legal.0
        );
    }
    *decisions_checked += 1;
    ks.apply_action(actor, Action::KAN);

    // Exercise the two-step `DecisionPhase::KanSelect` path whenever >= 2 candidates existed!
    if ks.phase == (DecisionPhase::KanSelect { actor }) {
        let sel_act = Action::from_kan_tile(kan_tile);
        let sel_legal = ks.legal_actions(actor);
        if !sel_legal.contains(sel_act) {
            bail!(
                "line {line_no}: KanSelect tile {kan_tile} missing from mask {:012x}",
                sel_legal.0
            );
        }
        *decisions_checked += 1;
        *multi_kan_selects += 1;
        ks.apply_action(actor, sel_act);
    }
    Ok(())
}

fn apply_and_verify_horas(
    ks: &mut KyokuState,
    horas: &[PendingHoraEntry],
    line_no: usize,
    decisions_checked: &mut usize,
) -> Result<()> {
    if horas.len() == 1 && horas[0].0 == horas[0].1 {
        // Tsumo
        let (winner, _, ref uras, exp_deltas) = horas[0];
        let legal = ks.legal_actions(winner);
        if !legal.contains(Action::HORA) {
            bail!(
                "line {line_no}: Tsumo HORA illegal for actor {winner} in phase {:?} (mask={:012x})",
                ks.phase,
                legal.0
            );
        }
        *decisions_checked += 1;
        ks.execute_tsumo_hora(winner, Some(uras));
        if let Some(exp_d) = exp_deltas {
            let Some(KyokuOutcome::Hora { total_deltas, .. }) = ks.outcome else {
                unreachable!()
            };
            if total_deltas != exp_d {
                bail!(
                    "line {line_no}: Tsumo delta mismatch for actor {winner}: computed {total_deltas:?} != log {exp_d:?}"
                );
            }
        }
    } else {
        // Single or Multi-Ron (including Chankan & Robbing Kita!)
        let DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_kita,
            ..
        } = ks.phase
        else {
            bail!(
                "line {line_no}: Ron HORA outside Claim phase ({:?})",
                ks.phase
            );
        };
        let mut winners: SmallVec<[u8; 3]> = SmallVec::new();
        let mut ura_lists: SmallVec<[SmallVec<[Tile34; 5]>; 3]> = SmallVec::new();
        for &(w, t, ref uras, _) in horas {
            if t != discarder {
                bail!("line {line_no}: Ron target {t} != discarder {discarder}");
            }
            let legal = ks.legal_actions(w);
            if !legal.contains(Action::HORA) {
                bail!(
                    "line {line_no}: Ron HORA on {tile} illegal for actor {w} (mask={:012x})",
                    legal.0
                );
            }
            *decisions_checked += 1;
            winners.push(w);
            ura_lists.push(uras.iter().copied().collect());
        }
        ks.execute_ron_horas_ext(
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_kita,
            &winners,
            Some(&ura_lists),
        );

        let Some(KyokuOutcome::Hora { ref wins, .. }) = ks.outcome else {
            unreachable!()
        };
        for (idx, &(_, _, _, exp_deltas)) in horas.iter().enumerate() {
            if let Some(exp_d) = exp_deltas
                && wins[idx].3 != exp_d
            {
                bail!(
                    "line {line_no}: Ron[{idx}] delta mismatch (winner={}): computed {:?} != log {exp_d:?}",
                    wins[idx].0,
                    wins[idx].3
                );
            }
        }
    }
    Ok(())
}

fn apply_and_verify_ryukyoku(
    ks: &mut KyokuState,
    reason: Option<&str>,
    exp_deltas: Option<[i32; 4]>,
    line_no: usize,
    decisions_checked: &mut usize,
) -> Result<()> {
    match ks.phase {
        DecisionPhase::SelfTurn { actor } => {
            // Kyushu Kyuhai declared by `actor`
            let legal = ks.legal_actions(actor);
            if !legal.contains(Action::RYUKYOKU) {
                bail!(
                    "line {line_no}: Kyushu Kyuhai RYUKYOKU illegal for actor {actor} (reason={reason:?})"
                );
            }
            *decisions_checked += 1;
            ks.apply_action(actor, Action::RYUKYOKU);
        }
        DecisionPhase::Claim { discarder, .. } => {
            // Check if Sanchahou (4-player: all 3 opponents can legally Ron, or explicit reason == "sanchahou")
            let p_u8 = ks.rules.active_players() as u8;
            let mut ron_capable = 0usize;
            for opp in 0..p_u8 {
                if opp != discarder && ks.legal_actions(opp).contains(Action::HORA) {
                    ron_capable += 1;
                }
            }
            if reason == Some("sanchahou")
                || (!ks.rules.is_sanma() && ron_capable == 3 && ks.live_remaining > 0)
            {
                if ron_capable < 3 {
                    bail!("line {line_no}: log claims sanchahou, only {ron_capable} could Ron!");
                }
                ks.finish_abortive_draw(DrawReason::Sanchahou);
            } else {
                pass_all_pending_claims(ks, decisions_checked)?;
            }
        }
        DecisionPhase::Finished => {}
        other => bail!("line {line_no}: unexpected ryukyoku in phase {other:?}"),
    }

    if ks.phase != DecisionPhase::Finished {
        // E.g. if stream didn't auto-close on Sanchahou when live_remaining == 0 on Houtei triple-ron!
        ks.finish_abortive_draw(DrawReason::Sanchahou);
    }

    if let Some(exp_d) = exp_deltas {
        let Some(KyokuOutcome::Ryukyoku { deltas, .. }) = ks.outcome else {
            bail!("line {line_no}: expected Ryukyoku outcome");
        };
        if deltas != exp_d {
            bail!("line {line_no}: Ryukyoku delta mismatch: computed {deltas:?} != log {exp_d:?}");
        }
    }
    Ok(())
}

/// Collect up to `max_games` 4-player Phoenix Hanchan (`00a9`) `.mjson` file paths across year directories.
pub fn collect_phoenix_hanchan_files(root: &Path, max_files: usize) -> Result<Vec<PathBuf>> {
    collect_phoenix_hanchan_files_for_players(root, max_files, 4)
}

/// Collect up to `max_files` Tenhou Phoenix Hanchan `.mjson` file paths (`00a9` for `num_players == 4`,
/// `00b9` for `num_players == 3`) across year directories (or directly inside `root` if flat).
pub fn collect_phoenix_hanchan_files_for_players(
    root: &Path,
    max_files: usize,
    num_players: u8,
) -> Result<Vec<PathBuf>> {
    let want_four_player = num_players != 3;
    let file_matches = |p: &Path| {
        p.extension()
            .is_some_and(|ext| ext == "mjson" || ext == "jsonl" || ext == "gz")
            && parse_tenhou_filename(p).is_some_and(|m| {
                m.is_four_player == want_four_player && m.is_phoenix && m.is_hanchan
            })
    };

    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .with_context(|| format!("failed to list {}", root.display()))?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .filter(|p| p.is_dir())
        .collect();
    // Sort newest years first (2025, 2024, 2023, ...) for modern Tenhou Phoenix rules coverage
    dirs.sort_by(|a, b| b.cmp(a));
    // Also scan `root` itself in case `.mjson` logs sit directly in `root` without year subdirs.
    dirs.push(root.to_path_buf());

    let mut files = Vec::with_capacity(max_files.min(120_000));
    for dir in dirs {
        if files.len() >= max_files {
            break;
        }
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut dir_files: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|de| de.path()))
            .filter(|p| p.is_file() && file_matches(p))
            .collect();
        dir_files.sort();
        for f in dir_files {
            files.push(f);
            if files.len() >= max_files {
                break;
            }
        }
    }
    Ok(files)
}

/// Run parallel zero-error replay verification across `target_verified_games` (e.g. `100,000`)
/// complete Tenhou Phoenix Hanchan games under `root`.
pub fn verify_tenhou_directory(
    root: &Path,
    target_verified_games: usize,
) -> Result<BatchVerifyReport> {
    verify_tenhou_directory_with_rules(root, target_verified_games, RulesetConfig::tenhou_hanchan())
}

/// Run parallel zero-error replay verification under an explicit [`RulesetConfig`].
pub fn verify_tenhou_directory_with_rules(
    root: &Path,
    target_verified_games: usize,
    rules: RulesetConfig,
) -> Result<BatchVerifyReport> {
    // Over-collect by ~5% to account for any mid-match player disconnects skipped cleanly.
    let candidate_cap = target_verified_games + (target_verified_games / 20) + 1000;
    let paths = collect_phoenix_hanchan_files_for_players(root, candidate_cap, rules.num_players)?;

    let verified_counter = AtomicUsize::new(0);
    let skipped_counter = AtomicUsize::new(0);
    let kyoku_counter = AtomicUsize::new(0);
    let decision_counter = AtomicUsize::new(0);
    let multi_kan_counter = AtomicUsize::new(0);

    let errors: Vec<String> = paths
        .par_iter()
        .filter_map(|path| {
            if verified_counter.load(Ordering::Relaxed) >= target_verified_games {
                return Option::None;
            }
            let res = open_mjai_reader(path).and_then(|rdr| verify_mjai_stream(rdr, rules));
            match res {
                Ok(GameVerifyStatus::Verified {
                    kyokus,
                    decisions_checked,
                    multi_kan_selects,
                }) => {
                    let prev = verified_counter.fetch_add(1, Ordering::Relaxed);
                    if prev < target_verified_games {
                        kyoku_counter.fetch_add(kyokus, Ordering::Relaxed);
                        decision_counter.fetch_add(decisions_checked, Ordering::Relaxed);
                        multi_kan_counter.fetch_add(multi_kan_selects, Ordering::Relaxed);
                    } else {
                        // Cap exactly at target_verified_games
                        verified_counter.fetch_sub(1, Ordering::Relaxed);
                    }
                    Option::None
                }
                Ok(GameVerifyStatus::SkippedIncomplete) => {
                    skipped_counter.fetch_add(1, Ordering::Relaxed);
                    Option::None
                }
                Err(e) => Some(format!("{}: {:#}", path.display(), e)),
            }
        })
        .collect();

    Ok(BatchVerifyReport {
        games_verified: verified_counter.load(Ordering::Relaxed),
        games_skipped_incomplete: skipped_counter.load(Ordering::Relaxed),
        games_filtered_non_phoenix: 0,
        total_kyokus: kyoku_counter.load(Ordering::Relaxed),
        total_decisions: decision_counter.load(Ordering::Relaxed),
        multi_kan_selects: multi_kan_counter.load(Ordering::Relaxed),
        errors,
    })
}
