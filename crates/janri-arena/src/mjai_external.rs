//! Generic persistent `mjai` (`mjsonp` JSONL over `stdio`) external subprocess pool
//! and symmetric duplicate wall evaluator (`evaluate_duplicate_mixed`).
//!
//! Enables zero-bias 4-seat (4P Riichi) and 3-seat (3P Sanma) duplicate evaluation
//! between any combination of native in-process `Janri` checkpoints (`V1` or `V2`,
//! including selective blind posterior search and 13-tile `AIVAT` variance reduction)
//! and external standard `mjai` command-line engines (`--challenger-mjai-cmd` / `--anchor-mjai-cmd`).

use crate::batcher::BatchClient;
use crate::buffer::compute_terminal_v_dp;
use crate::duplicate::{
    DuplicateConfig, DuplicateReport, GOLDEN_GAMMA, SideStatsAccum, SingleDuplicateGameResult,
    aggregate_duplicate_outcomes, compute_final_exact_scores, evaluate_duplicate_4seat,
    push_aivat_13tile_obs_quad, push_aivat_13tile_v2_obs_quad, reconstruct_seat_rank_probs,
    record_kyoku_tactical_stats, score_aivat_tuple_outputs, score_aivat_tuple_v2_outputs,
};
use crate::v2_runner::{
    MAX_CONCURRENT_V2_SELF_PLAY_TABLES, V2MultiEngineRingPool, apply_stepper_tick_actions,
};
use anyhow::{Context, Result, bail};
use janri_core::mjai::{decode_mjai_chi, parse_known_tile};
use janri_core::{
    Action, DecisionPhase, DrawReason, GameState, KyokuOutcome, KyokuState, LegalActionMask,
    MjaiEvent, PublicEventKind, RankWeights, RulesetConfig, V2Action, V2LegalMask, V2RewardCond,
    V2TableStepper, V2TileFamily, Wall,
};
use janri_nn::{
    InferenceEngine, ModelGeneration, V2_DEFAULT_EVAL_ALPHA, V2InferenceOutput,
    select_v2_greedy_with_gating,
};
use janri_obs::{PublicObs, V2EntityObs};
use janri_search::PosteriorSearchEngine;
use janri_shanten::{HandCounts, MeldInfo, MeldKind, Tile34, Tile136};
use parking_lot::Mutex;
use rayon::prelude::*;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Arc;
use std::time::Instant;

const MAX_MJAI_RESP_BYTES: usize = 1024 * 1024;

/// A single warm external `mjai` child process pinned to a specific table seat (`0..=3`).
pub struct MjaiChildProcess {
    seat: u8,
    cmd_line: String,
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    line_buf: String,
}

impl MjaiChildProcess {
    fn spawn(cmd_template: &str, seat: u8) -> Result<Self> {
        let seat_str = seat.to_string();
        let cmd_line = cmd_template.replace("{seat}", &seat_str);
        if cmd_line.trim().is_empty() {
            bail!("external mjai command template cannot be empty");
        }
        let mut command = if cfg!(windows) {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(&cmd_line);
            c
        } else {
            let mut c = Command::new("sh");
            c.arg("-c").arg(&cmd_line);
            c
        };
        command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit());

        let mut child = command
            .spawn()
            .with_context(|| format!("failed to spawn external mjai command: `{cmd_line}`"))?;
        let stdin = BufWriter::new(
            child
                .stdin
                .take()
                .context("external mjai child missing piped stdin")?,
        );
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .context("external mjai child missing piped stdout")?,
        );
        Ok(Self {
            seat,
            cmd_line,
            child,
            stdin,
            stdout,
            line_buf: String::with_capacity(512),
        })
    }

    /// Send one single-line `mjai` JSON event and read the single-line `mjai` JSON reply.
    fn exchange_raw(&mut self, event_json: &str) -> Result<MjaiEvent> {
        writeln!(self.stdin, "{event_json}").with_context(|| {
            format!(
                "failed writing mjai event to seat {} subprocess (`{}`): {event_json}",
                self.seat, self.cmd_line
            )
        })?;
        self.stdin.flush().with_context(|| {
            format!(
                "failed flushing stdin to seat {} subprocess (`{}`)",
                self.seat, self.cmd_line
            )
        })?;

        loop {
            self.line_buf.clear();
            let n = (&mut self.stdout)
                .take((MAX_MJAI_RESP_BYTES + 1) as u64)
                .read_line(&mut self.line_buf)
                .with_context(|| {
                    format!(
                        "failed reading stdout from seat {} subprocess (`{}`)",
                        self.seat, self.cmd_line
                    )
                })?;
            if n == 0 {
                bail!(
                    "external mjai subprocess (`{}`, seat {}) closed stdout unexpectedly after `{event_json}`",
                    self.cmd_line,
                    self.seat
                );
            }
            if self.line_buf.len() > MAX_MJAI_RESP_BYTES && !self.line_buf.ends_with('\n') {
                bail!(
                    "external mjai subprocess (`{}`) emitted >1 MiB line",
                    self.cmd_line
                );
            }
            let trimmed = self.line_buf.trim();
            if trimmed.is_empty() {
                continue;
            }
            let val: Value = serde_json::from_str(trimmed).with_context(|| {
                format!(
                    "external mjai subprocess (`{}`) emitted invalid JSON: `{trimmed}`",
                    self.cmd_line
                )
            })?;
            let ty = val.get("type").and_then(Value::as_str).unwrap_or("none");
            if ty == "none" {
                return Ok(MjaiEvent::None);
            }
            let ev: MjaiEvent = serde_json::from_value(val).with_context(|| {
                format!(
                    "external mjai subprocess (`{}`) emitted unsupported event: `{trimmed}`",
                    self.cmd_line
                )
            })?;
            return Ok(ev);
        }
    }

    fn shutdown(self) {
        drop(self);
    }
}

impl Drop for MjaiChildProcess {
    fn drop(&mut self) {
        // Flush and close child stdin by replacing with an inert sink or letting Child kill clean up:
        let _ = self.stdin.flush();
        match self.child.try_wait() {
            Ok(Some(_)) => {}
            _ => {
                let _ = self.child.kill();
                let _ = self.child.wait();
            }
        }
    }
}

/// Thread-safe seat-partitioned pool of persistent external `mjai` subprocesses.
///
/// Subprocesses stay alive across consecutive Hanchan games (`start_game -> ... -> end_game`)
/// to amortize model weight loading overhead down to zero. If a subprocess exits after `end_game`,
/// it is transparently respawned at the next `start_game`.
pub struct ExternalMjaiPool {
    cmd_template: String,
    idle_by_seat: [Mutex<Vec<MjaiChildProcess>>; 4],
}

impl ExternalMjaiPool {
    pub fn new(cmd_template: impl Into<String>) -> Result<Self> {
        let tpl = cmd_template.into();
        if tpl.trim().is_empty() {
            bail!("external mjai command template must not be empty");
        }
        Ok(Self {
            cmd_template: tpl,
            idle_by_seat: std::array::from_fn(|_| Mutex::new(Vec::new())),
        })
    }

    #[inline]
    pub fn command_template(&self) -> &str {
        &self.cmd_template
    }

    fn checkout_and_start_game(&self, seat: u8, names: &[&str]) -> Result<MjaiChildProcess> {
        let idx = (seat as usize) & 3;
        let start_json = serde_json::to_string(&json!({
            "type": "start_game",
            "id": seat,
            "names": names,
        }))?;

        let cached = self.idle_by_seat[idx].lock().pop();
        if let Some(mut proc) = cached {
            if proc.exchange_raw(&start_json).is_ok() {
                return Ok(proc);
            }
            proc.shutdown();
        }

        let mut fresh = MjaiChildProcess::spawn(&self.cmd_template, seat)?;
        let _ = fresh.exchange_raw(&start_json)?;
        Ok(fresh)
    }

    fn checkin_after_end_game(&self, mut proc: MjaiChildProcess) {
        let idx = (proc.seat as usize) & 3;
        if proc.exchange_raw(r#"{"type":"end_game"}"#).is_ok() {
            self.idle_by_seat[idx].lock().push(proc);
        } else {
            proc.shutdown();
        }
    }
}

impl Drop for ExternalMjaiPool {
    fn drop(&mut self) {
        for slot in &self.idle_by_seat {
            let procs: Vec<MjaiChildProcess> = std::mem::take(&mut *slot.lock());
            for p in procs {
                p.shutdown();
            }
        }
    }
}

/// Participant specification for one side (`Challenger` or `Anchor`) of [`evaluate_duplicate_mixed`].
#[derive(Clone)]
pub enum DuplicateParticipant {
    Native(Arc<InferenceEngine>),
    ExternalMjai(Arc<ExternalMjaiPool>),
}

impl DuplicateParticipant {
    #[inline]
    pub const fn is_external(&self) -> bool {
        matches!(self, Self::ExternalMjai(_))
    }

    #[inline]
    pub fn native_engine(&self) -> Option<&Arc<InferenceEngine>> {
        match self {
            Self::Native(eng) => Some(eng),
            Self::ExternalMjai(_) => None,
        }
    }
}

fn format_hand_counts_to_mjai_vec(hand: &HandCounts) -> Vec<String> {
    let mut out = Vec::with_capacity(14);
    for t in 0..34u8 {
        let cnt = hand.counts[t as usize];
        if cnt == 0 {
            continue;
        }
        let tile = Tile34(t);
        let has_aka = tile.aka_slot().is_some_and(|s| hand.aka[s]);
        if has_aka {
            out.push(tile.to_mjai_str(true).to_string());
            for _ in 1..cnt {
                out.push(tile.to_mjai_str(false).to_string());
            }
        } else {
            for _ in 0..cnt {
                out.push(tile.to_mjai_str(false).to_string());
            }
        }
    }
    out
}

fn format_initial_hand_cards(rules: &RulesetConfig, cards: &[Tile136]) -> [String; 13] {
    let mut hc = HandCounts::new();
    for &c in cards {
        hc.add(c.tile34(), rules.card_is_aka(c));
    }
    let v = format_hand_counts_to_mjai_vec(&hc);
    debug_assert_eq!(v.len(), 13);
    std::array::from_fn(|i| v.get(i).cloned().unwrap_or_else(|| "?".to_string()))
}

fn format_open_meld_event_json(caller: u8, meld: &MeldInfo) -> Result<String> {
    let target = meld.from_who.unwrap_or(caller);
    let called_tile = meld.called_tile.unwrap_or(meld.base_tile);
    let called_aka = meld.called_is_aka;
    let pai_str = called_tile.to_mjai_str(called_aka);
    let rem_aka = meld.aka_count.saturating_sub(u8::from(called_aka));

    match meld.kind {
        MeldKind::Pon => {
            let c_aka = rem_aka > 0;
            Ok(serde_json::to_string(&json!({
                "type": "pon",
                "actor": caller,
                "target": target,
                "pai": pai_str,
                "consumed": [
                    called_tile.to_mjai_str(c_aka),
                    called_tile.to_mjai_str(false),
                ],
            }))?)
        }
        MeldKind::Daiminkan => {
            let c_aka = rem_aka > 0;
            Ok(serde_json::to_string(&json!({
                "type": "daiminkan",
                "actor": caller,
                "target": target,
                "pai": pai_str,
                "consumed": [
                    called_tile.to_mjai_str(c_aka),
                    called_tile.to_mjai_str(false),
                    called_tile.to_mjai_str(false),
                ],
            }))?)
        }
        MeldKind::Chi => {
            let b = meld.base_tile.0;
            let mut partners: Vec<Tile34> = Vec::with_capacity(2);
            for d in 0..3u8 {
                let t = Tile34(b + d);
                if t != called_tile {
                    partners.push(t);
                }
            }
            let p0 = partners[0];
            let p1 = partners[1];
            let a0 = rem_aka > 0 && p0.aka_slot().is_some();
            let a1 = rem_aka > 0 && !a0 && p1.aka_slot().is_some();
            Ok(serde_json::to_string(&json!({
                "type": "chi",
                "actor": caller,
                "target": target,
                "pai": pai_str,
                "consumed": [
                    p0.to_mjai_str(a0),
                    p1.to_mjai_str(a1),
                ],
            }))?)
        }
        _ => bail!("unexpected open meld kind {:?}", meld.kind),
    }
}

fn format_self_kan_event_json(
    kyoku: &KyokuState,
    actor: u8,
    tile: Tile34,
    claim_aka: bool,
    is_ankan: bool,
) -> Result<String> {
    let p = &kyoku.players[actor as usize];
    if is_ankan {
        let has_aka = p
            .melds
            .iter()
            .rev()
            .find(|m| m.kind == MeldKind::Ankan && m.base_tile == tile)
            .is_some_and(|m| m.aka_count > 0);
        Ok(serde_json::to_string(&json!({
            "type": "ankan",
            "actor": actor,
            "consumed": [
                tile.to_mjai_str(has_aka),
                tile.to_mjai_str(false),
                tile.to_mjai_str(false),
                tile.to_mjai_str(false),
            ],
        }))?)
    } else {
        let total_aka = p
            .melds
            .iter()
            .rev()
            .find(|m| m.kind == MeldKind::Kakan && m.base_tile == tile)
            .map_or(u8::from(claim_aka), |m| m.aka_count);
        let pon_had_aka = total_aka.saturating_sub(u8::from(claim_aka)) > 0;
        Ok(serde_json::to_string(&json!({
            "type": "kakan",
            "actor": actor,
            "pai": tile.to_mjai_str(claim_aka),
            "consumed": [
                tile.to_mjai_str(pon_had_aka),
                tile.to_mjai_str(false),
                tile.to_mjai_str(false),
            ],
        }))?)
    }
}

/// Decode an external `mjai` bot's turn action (`SelfTurn` or `MeldDiscard`) into a verified legal [`V2Action`].
fn decode_mjai_turn_to_v2_action(
    legal: V2LegalMask,
    is_reach: bool,
    ev: &MjaiEvent,
) -> Result<V2Action> {
    let cand_opt: Option<V2Action> = match ev {
        MjaiEvent::Hora { .. } => {
            // Find the single legal `V2TileFamily::Tsumo` action in `legal`.
            (0..34u8)
                .map(|t| V2Action::from_tile_family(Tile34(t), V2TileFamily::Tsumo))
                .find(|&a| legal.contains(a))
        }
        MjaiEvent::Ryukyoku { .. } => Some(V2Action::KYUUSHU),
        MjaiEvent::Kita { .. } => Some(V2Action::KITA),
        MjaiEvent::Ankan { consumed, .. } => {
            let (kt, _) = parse_known_tile(&consumed[0])?;
            Some(V2Action::from_tile_family(kt, V2TileFamily::Kan))
        }
        MjaiEvent::Kakan { pai, .. } => {
            let (kt, _) = parse_known_tile(pai)?;
            Some(V2Action::from_tile_family(kt, V2TileFamily::Kan))
        }
        MjaiEvent::Dahai { pai, tsumogiri, .. } => {
            let (dt, is_aka) = parse_known_tile(pai)?;
            let primary_fam = match (is_reach, *tsumogiri, is_aka) {
                (false, false, false) => V2TileFamily::Tedashi,
                (false, false, true) => V2TileFamily::TedashiRed,
                (false, true, false) => V2TileFamily::Tsumogiri,
                (false, true, true) => V2TileFamily::TsumogiriRed,
                (true, false, false) => V2TileFamily::RiichiTedashi,
                (true, false, true) => V2TileFamily::RiichiTedashiRed,
                (true, true, false) => V2TileFamily::RiichiTsumogiri,
                (true, true, true) => V2TileFamily::RiichiTsumogiriRed,
            };
            let alt_fam = match (is_reach, !*tsumogiri, is_aka) {
                (false, false, false) => V2TileFamily::Tedashi,
                (false, false, true) => V2TileFamily::TedashiRed,
                (false, true, false) => V2TileFamily::Tsumogiri,
                (false, true, true) => V2TileFamily::TsumogiriRed,
                (true, false, false) => V2TileFamily::RiichiTedashi,
                (true, false, true) => V2TileFamily::RiichiTedashiRed,
                (true, true, false) => V2TileFamily::RiichiTsumogiri,
                (true, true, true) => V2TileFamily::RiichiTsumogiriRed,
            };
            let a_pri = V2Action::from_tile_family(dt, primary_fam);
            let a_alt = V2Action::from_tile_family(dt, alt_fam);
            if legal.contains(a_pri) {
                Some(a_pri)
            } else if legal.contains(a_alt) {
                Some(a_alt)
            } else {
                None
            }
        }
        _ => None,
    };

    if let Some(act) = cand_opt
        && legal.contains(act)
    {
        return Ok(act);
    }
    if let Some(fallback) = legal.iter().next() {
        eprintln!(
            "[janri-mjai-eval] warning: external bot returned non-legal turn event {ev:?} (is_reach={is_reach}); falling back to {fallback:?}"
        );
        return Ok(fallback);
    }
    bail!("empty legal V2 action mask in turn phase")
}

/// Decode an external `mjai` bot's claim response (`DecisionPhase::Claim`) into a verified legal [`V2Action`].
fn decode_mjai_claim_to_v2_action(
    kyoku: &KyokuState,
    legal: V2LegalMask,
    ev: &MjaiEvent,
) -> Result<V2Action> {
    let DecisionPhase::Claim { tile, .. } = kyoku.phase else {
        return Ok(V2Action::PASS);
    };
    let cand: V2Action = match ev {
        MjaiEvent::None => V2Action::PASS,
        MjaiEvent::Hora { .. } => V2Action::from_tile_family(tile, V2TileFamily::Ron),
        MjaiEvent::Daiminkan { .. } => V2Action::from_tile_family(tile, V2TileFamily::OpenKan),
        MjaiEvent::Pon { consumed, .. } => {
            let (_, a0) = parse_known_tile(&consumed[0])?;
            let (_, a1) = parse_known_tile(&consumed[1])?;
            let fam = if a0 || a1 {
                V2TileFamily::PonRed
            } else {
                V2TileFamily::Pon
            };
            V2Action::from_tile_family(tile, fam)
        }
        MjaiEvent::Chi { pai, consumed, .. } => {
            let (_, _, chi_act, pairs) = decode_mjai_chi(pai, consumed)?;
            let use_red = pairs[0].1 || pairs[1].1;
            let fam = match (chi_act, use_red) {
                (Action::CHI_LOW, false) => V2TileFamily::ChiLow,
                (Action::CHI_LOW, true) => V2TileFamily::ChiLowRed,
                (Action::CHI_MID, false) => V2TileFamily::ChiMid,
                (Action::CHI_MID, true) => V2TileFamily::ChiMidRed,
                (_, false) => V2TileFamily::ChiHigh,
                (_, true) => V2TileFamily::ChiHighRed,
            };
            V2Action::from_tile_family(tile, fam)
        }
        _ => V2Action::PASS,
    };

    if legal.contains(cand) {
        return Ok(cand);
    }
    if legal.contains(V2Action::PASS) {
        if !matches!(ev, MjaiEvent::None) {
            eprintln!(
                "[janri-mjai-eval] warning: external bot returned non-legal claim {ev:?}; falling back to PASS"
            );
        }
        return Ok(V2Action::PASS);
    }
    Ok(legal.iter().next().unwrap_or(V2Action::PASS))
}

enum SeatRuntime {
    NativeV2 {
        eng: Arc<InferenceEngine>,
        ring_slot: u32,
    },
    NativeV1 {
        eng: Arc<InferenceEngine>,
    },
    External {
        pool: Arc<ExternalMjaiPool>,
        proc: Option<MjaiChildProcess>,
    },
    Inactive,
}

struct ActiveMixedDupTable {
    flat_idx: usize,
    wall_seed: u64,
    cand_seat: u8,
    seats: [SeatRuntime; 4],
    is_v2_seat: [bool; 4],
    game: GameState,
    stepper: V2TableStepper,
    kyoku_start_scores: [i32; 4],
    cur_round_number: u8,
    pending_kyoku_opening_wall: Option<Wall>,
    pending_ext_v2_actions: [Option<V2Action>; 4],
    reach_broadcasted_for_turn: bool,
    safety_ticks: usize,
    cand_non_forced_decisions: usize,
    cand_search_triggered_decisions: usize,
    aivat_v1_obs: Vec<PublicObs>,
    aivat_v2_obs: Vec<V2EntityObs>,
    cand_accum: SideStatsAccum,
    anchor_accum: SideStatsAccum,
}

impl ActiveMixedDupTable {
    fn ensure_processes_started(&mut self) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let names_4 = ["P0", "P1", "P2", "P3"];
        let names = &names_4[..p_cnt];
        for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
            if let SeatRuntime::External { pool, proc } = seat_rt
                && proc.is_none()
            {
                let child = pool.checkout_and_start_game(s as u8, names)?;
                *proc = Some(child);
            }
        }
        Ok(())
    }

    fn recycle_processes_at_end_game(&mut self) {
        let p_cnt = self.game.rules.active_players();
        for seat_rt in self.seats.iter_mut().take(p_cnt) {
            if let SeatRuntime::External { pool, proc } = seat_rt
                && let Some(child) = proc.take()
            {
                pool.checkin_after_end_game(child);
            }
        }
    }

    fn broadcast_expect_none(&mut self, event_json: &str) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        for seat_rt in self.seats.iter_mut().take(p_cnt) {
            if let SeatRuntime::External {
                proc: Some(child), ..
            } = seat_rt
            {
                let _ = child.exchange_raw(event_json)?;
            }
        }
        Ok(())
    }

    fn emit_kyoku_opening(&mut self, wall: &Wall) -> Result<()> {
        self.ensure_processes_started()?;
        let p_cnt = self.game.rules.active_players();
        let p_u8 = p_cnt as u8;
        let round_wind = self.game.round_number / p_u8;
        let kyoku_num = (self.game.round_number % p_u8) + 1;
        let oya = self.game.kyoku.oya;
        let bakaze = match round_wind {
            0 => "E",
            1 => "S",
            2 => "W",
            _ => "N",
        };
        let dora_card = wall.initial_dora_indicator();
        let dora_str = dora_card
            .tile34()
            .to_mjai_str(self.game.rules.card_is_aka(dora_card));
        let init_hands = wall.initial_hands();
        let formatted_hands: [[String; 13]; 4] = std::array::from_fn(|s| {
            if s < p_cnt {
                format_initial_hand_cards(&self.game.rules, &init_hands[s])
            } else {
                std::array::from_fn(|_| "?".to_string())
            }
        });
        let hidden_hand: [&str; 13] = ["?"; 13];
        let scores_slice = &self.kyoku_start_scores[..p_cnt];

        for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
            if let SeatRuntime::External {
                proc: Some(child), ..
            } = seat_rt
            {
                let mut tehais_val = Vec::with_capacity(p_cnt);
                for (j, fh) in formatted_hands.iter().enumerate().take(p_cnt) {
                    if j == s {
                        tehais_val.push(json!(fh));
                    } else {
                        tehais_val.push(json!(hidden_hand));
                    }
                }
                let sk_json = serde_json::to_string(&json!({
                    "type": "start_kyoku",
                    "bakaze": bakaze,
                    "kyoku": kyoku_num,
                    "honba": self.game.kyoku.honba,
                    "kyotaku": self.game.kyoku.start_kyotaku,
                    "oya": oya,
                    "dora_marker": dora_str,
                    "scores": scores_slice,
                    "tehais": tehais_val,
                }))?;
                let _ = child.exchange_raw(&sk_json)?;
            }
        }

        self.pending_ext_v2_actions = [None; 4];
        self.reach_broadcasted_for_turn = false;
        self.emit_tsumo_and_capture(oya)?;
        Ok(())
    }

    fn emit_tsumo_and_capture(&mut self, actor: u8) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let (drawn_t, drawn_aka) = self.game.kyoku.players[actor as usize]
            .last_drawn
            .context("actor missing last_drawn on tsumo")?;
        let known_pai = drawn_t.to_mjai_str(drawn_aka);
        let known_json = serde_json::to_string(&json!({
            "type": "tsumo",
            "actor": actor,
            "pai": known_pai,
        }))?;
        let hidden_json = serde_json::to_string(&json!({
            "type": "tsumo",
            "actor": actor,
            "pai": "?",
        }))?;

        let mut actor_reply: Option<MjaiEvent> = None;
        for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
            if let SeatRuntime::External {
                proc: Some(child), ..
            } = seat_rt
            {
                let msg = if s as u8 == actor {
                    &known_json
                } else {
                    &hidden_json
                };
                let ev = child.exchange_raw(msg)?;
                if s as u8 == actor {
                    actor_reply = Some(ev);
                }
            }
        }

        if let Some(ev) = actor_reply {
            let legal = self.stepper.pending_v2_legal_mask(&self.game.kyoku, actor);
            if matches!(ev, MjaiEvent::Reach { .. }) {
                let reach_json = serde_json::to_string(&json!({
                    "type": "reach",
                    "actor": actor,
                }))?;
                let mut followup_dahai = MjaiEvent::None;
                for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
                    if let SeatRuntime::External {
                        proc: Some(child), ..
                    } = seat_rt
                    {
                        let r_ev = child.exchange_raw(&reach_json)?;
                        if s as u8 == actor {
                            followup_dahai = r_ev;
                        }
                    }
                }
                self.reach_broadcasted_for_turn = true;
                let v2_act = decode_mjai_turn_to_v2_action(legal, true, &followup_dahai)?;
                self.pending_ext_v2_actions[actor as usize] = Some(v2_act);
            } else {
                self.reach_broadcasted_for_turn = false;
                let v2_act = decode_mjai_turn_to_v2_action(legal, false, &ev)?;
                self.pending_ext_v2_actions[actor as usize] = Some(v2_act);
            }
        }
        Ok(())
    }

    fn emit_claim_opening_and_capture(&mut self, discarder: u8, event_json: &str) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let mut replies: [Option<MjaiEvent>; 4] = [None, None, None, None];
        for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
            if let SeatRuntime::External {
                proc: Some(child), ..
            } = seat_rt
            {
                let ev = child.exchange_raw(event_json)?;
                if s as u8 != discarder {
                    replies[s] = Some(ev);
                }
            }
        }
        for (s, rep_opt) in replies.iter().enumerate().take(p_cnt) {
            if let Some(ev) = rep_opt {
                let legal = self
                    .stepper
                    .pending_v2_legal_mask(&self.game.kyoku, s as u8);
                let v2_act = decode_mjai_claim_to_v2_action(&self.game.kyoku, legal, ev)?;
                self.pending_ext_v2_actions[s] = Some(v2_act);
            }
        }
        Ok(())
    }

    fn emit_meld_call_and_capture(&mut self, caller: u8, event_json: &str) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let mut caller_reply: Option<MjaiEvent> = None;
        for (s, seat_rt) in self.seats.iter_mut().enumerate().take(p_cnt) {
            if let SeatRuntime::External {
                proc: Some(child), ..
            } = seat_rt
            {
                let ev = child.exchange_raw(event_json)?;
                if s as u8 == caller {
                    caller_reply = Some(ev);
                }
            }
        }
        if let Some(ev) = caller_reply {
            let legal = self.stepper.pending_v2_legal_mask(&self.game.kyoku, caller);
            let v2_act = decode_mjai_turn_to_v2_action(legal, false, &ev)?;
            self.pending_ext_v2_actions[caller as usize] = Some(v2_act);
        }
        Ok(())
    }

    fn emit_kyoku_terminal_and_end(
        &mut self,
        pre_terminal_scores: [i32; 4],
        ron_claim_tile: Option<(Tile34, bool)>,
    ) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let outcome = self
            .game
            .kyoku
            .outcome
            .clone()
            .context("finished kyoku missing outcome")?;

        match outcome {
            KyokuOutcome::Hora { wins, .. } => {
                let mut running_scores = pre_terminal_scores;
                for (winner, target, _agari, deltas) in wins {
                    for s in 0..p_cnt {
                        running_scores[s] += deltas[s];
                    }
                    let mut closed_hand = self.game.kyoku.players[winner as usize].hand;
                    let (win_t, win_aka) = if winner == target {
                        let (wt, wa) = self.game.kyoku.players[winner as usize]
                            .last_drawn
                            .unwrap_or((Tile34(0), false));
                        let _ = closed_hand.remove(wt, wa);
                        (wt, wa)
                    } else {
                        ron_claim_tile.unwrap_or((Tile34(0), false))
                    };
                    let tehai_vec = format_hand_counts_to_mjai_vec(&closed_hand);
                    let hora_json = serde_json::to_string(&json!({
                        "type": "hora",
                        "actor": winner,
                        "target": target,
                        "pai": win_t.to_mjai_str(win_aka),
                        "uradora_markers": [],
                        "tehai": tehai_vec,
                        "deltas": &deltas[..p_cnt],
                        "scores": &running_scores[..p_cnt],
                    }))?;
                    self.broadcast_expect_none(&hora_json)?;
                }
            }
            KyokuOutcome::Ryukyoku {
                reason,
                tenpai,
                deltas,
            } => {
                let reason_str = match reason {
                    DrawReason::Exhaustive => "fanpai",
                    DrawReason::NagashiMangan => "nagashimangan",
                    DrawReason::KyushuKyuhai => "kyushukyuhai",
                    DrawReason::SuufonRenda => "suufonrenda",
                    DrawReason::SuuchaRiichi => "suuchariichi",
                    DrawReason::Suukantsu => "suukantsu",
                    DrawReason::Sanchahou => "sanchahou",
                };
                let final_scores = &self.game.kyoku.scores[..p_cnt];
                let mut tehais_val = Vec::with_capacity(p_cnt);
                for s in 0..p_cnt {
                    if !reason.is_abortive() && tenpai[s] {
                        tehais_val.push(json!(format_hand_counts_to_mjai_vec(
                            &self.game.kyoku.players[s].hand
                        )));
                    } else {
                        let cnt: usize = self.game.kyoku.players[s]
                            .hand
                            .counts
                            .iter()
                            .map(|&c| c as usize)
                            .sum();
                        tehais_val.push(json!(vec!["?"; cnt]));
                    }
                }
                let ryu_json = serde_json::to_string(&json!({
                    "type": "ryukyoku",
                    "reason": reason_str,
                    "tehais": tehais_val,
                    "deltas": &deltas[..p_cnt],
                    "scores": final_scores,
                }))?;
                self.broadcast_expect_none(&ryu_json)?;
            }
        }

        self.broadcast_expect_none(r#"{"type":"end_kyoku"}"#)?;
        Ok(())
    }

    fn apply_tick_and_sync_mjai(
        &mut self,
        cv2: &[Option<V2Action>; 4],
        cv1: &[Option<Action>; 4],
    ) -> Result<()> {
        let p_cnt = self.game.rules.active_players();
        let pre_phase = self.game.kyoku.phase;
        let pre_awaiting_dmk = self.stepper.is_awaiting_daiminkan_noop();
        let pre_pending_reach = self.game.kyoku.pending_reach_actor;
        let pre_scores = self.game.kyoku.scores;
        let pre_event_len = self.game.kyoku.event_len as usize;
        let pre_turn_actor: Option<u8> = match pre_phase {
            DecisionPhase::SelfTurn { actor }
            | DecisionPhase::ReachDiscard { actor }
            | DecisionPhase::KanSelect { actor }
            | DecisionPhase::MeldDiscard { actor } => Some(actor),
            _ => None,
        };
        let pre_actor_riichi =
            pre_turn_actor.is_some_and(|a| self.game.kyoku.players[a as usize].is_riichi);
        let pre_actor_discards =
            pre_turn_actor.map_or(0, |a| self.game.kyoku.players[a as usize].discards.len());
        let pre_actor_kita =
            pre_turn_actor.map_or(0, |a| self.game.kyoku.players[a as usize].kita_count);

        apply_stepper_tick_actions(&mut self.stepper, &mut self.game.kyoku, cv2, cv1)?;

        let post_phase = self.game.kyoku.phase;
        let post_awaiting_dmk = self.stepper.is_awaiting_daiminkan_noop();

        // 1. Passive NOOP tick completing `Daiminkan` rinshan draw:
        if pre_awaiting_dmk {
            if let DecisionPhase::SelfTurn { actor } = post_phase {
                self.emit_tsumo_and_capture(actor)?;
            }
            return Ok(());
        }

        // 2. Native V1 intermediate two-step `ReachDiscard` or `KanSelect` micro-state: wait 1 tick.
        if matches!(
            post_phase,
            DecisionPhase::ReachDiscard { .. } | DecisionPhase::KanSelect { .. }
        ) {
            return Ok(());
        }

        match pre_phase {
            DecisionPhase::SelfTurn { .. }
            | DecisionPhase::ReachDiscard { .. }
            | DecisionPhase::KanSelect { .. }
            | DecisionPhase::MeldDiscard { .. } => match post_phase {
                DecisionPhase::Finished
                    if matches!(
                        self.game.kyoku.outcome,
                        Some(KyokuOutcome::Hora { .. })
                            | Some(KyokuOutcome::Ryukyoku {
                                reason: DrawReason::KyushuKyuhai,
                                ..
                            })
                    ) =>
                {
                    // Immediate Tsumo Hora or Kyuushu Kyuuhai abortive draw (no discard/kan/kita occurred):
                    self.emit_kyoku_terminal_and_end(pre_scores, None)?;
                }
                DecisionPhase::Claim {
                    discarder,
                    tile,
                    is_aka,
                    is_kakan,
                    is_ankan,
                    is_kita,
                } => {
                    if is_kita {
                        let kita_json = serde_json::to_string(&json!({
                            "type": "kita",
                            "actor": discarder,
                            "pai": "N",
                        }))?;
                        self.emit_claim_opening_and_capture(discarder, &kita_json)?;
                    } else if is_ankan || is_kakan {
                        let kan_json = format_self_kan_event_json(
                            &self.game.kyoku,
                            discarder,
                            tile,
                            is_aka,
                            is_ankan,
                        )?;
                        self.emit_claim_opening_and_capture(discarder, &kan_json)?;
                    } else {
                        let is_reach_disc = self.game.kyoku.pending_reach_actor == Some(discarder);
                        if is_reach_disc && !self.reach_broadcasted_for_turn {
                            let reach_json = serde_json::to_string(&json!({
                                "type": "reach",
                                "actor": discarder,
                            }))?;
                            self.broadcast_expect_none(&reach_json)?;
                        }
                        self.reach_broadcasted_for_turn = false;
                        let last_d = self.game.kyoku.players[discarder as usize]
                            .discards
                            .last()
                            .context("discarder missing DiscardRecord")?;
                        let dahai_json = serde_json::to_string(&json!({
                            "type": "dahai",
                            "actor": discarder,
                            "pai": last_d.tile.to_mjai_str(last_d.is_aka),
                            "tsumogiri": last_d.tsumogiri,
                        }))?;
                        self.emit_claim_opening_and_capture(discarder, &dahai_json)?;
                    }
                }
                DecisionPhase::SelfTurn { .. } | DecisionPhase::Finished => {
                    // Auto-resolved claim window inside a single tick (occurs when `actor` is the sole
                    // `is_v2_seat` and all `NativeV1` opponents had zero legal claims):
                    let actor = pre_turn_actor.expect("turn phase has actor");
                    let cur_event_len = self.game.kyoku.event_len as usize;
                    let mut post_reach_scores = pre_scores;

                    if self.game.kyoku.players[actor as usize].kita_count > pre_actor_kita {
                        let kita_json = serde_json::to_string(&json!({
                            "type": "kita",
                            "actor": actor,
                            "pai": "N",
                        }))?;
                        self.broadcast_expect_none(&kita_json)?;
                    } else if self.game.kyoku.players[actor as usize].discards.len()
                        > pre_actor_discards
                    {
                        let just_accepted_riichi =
                            !pre_actor_riichi && self.game.kyoku.players[actor as usize].is_riichi;
                        if just_accepted_riichi && !self.reach_broadcasted_for_turn {
                            let reach_json = serde_json::to_string(&json!({
                                "type": "reach",
                                "actor": actor,
                            }))?;
                            self.broadcast_expect_none(&reach_json)?;
                        }
                        self.reach_broadcasted_for_turn = false;
                        let last_d = self.game.kyoku.players[actor as usize]
                            .discards
                            .last()
                            .context("discarder missing DiscardRecord")?;
                        let dahai_json = serde_json::to_string(&json!({
                            "type": "dahai",
                            "actor": actor,
                            "pai": last_d.tile.to_mjai_str(last_d.is_aka),
                            "tsumogiri": last_d.tsumogiri,
                        }))?;
                        self.broadcast_expect_none(&dahai_json)?;

                        if just_accepted_riichi {
                            post_reach_scores[actor as usize] -= 1000;
                            let mut r_deltas = [0i32; 4];
                            r_deltas[actor as usize] = -1000;
                            let ra_json = serde_json::to_string(&json!({
                                "type": "reach_accepted",
                                "actor": actor,
                                "deltas": &r_deltas[..p_cnt],
                                "scores": &post_reach_scores[..p_cnt],
                            }))?;
                            self.broadcast_expect_none(&ra_json)?;
                        }
                    } else if pre_event_len < cur_event_len {
                        let first_ev = self.game.kyoku.events[pre_event_len];
                        let k_id = first_ev.kind_id();
                        if k_id == PublicEventKind::Ankan as u8
                            || k_id == PublicEventKind::Kakan as u8
                        {
                            let is_ankan = k_id == PublicEventKind::Ankan as u8;
                            let kan_json = format_self_kan_event_json(
                                &self.game.kyoku,
                                actor,
                                Tile34(first_ev.tile_idx() as u8),
                                first_ev.is_aka(),
                                is_ankan,
                            )?;
                            self.broadcast_expect_none(&kan_json)?;
                        }
                    }

                    let auto_doras: Vec<(Tile34, bool)> = self.game.kyoku.events
                        [pre_event_len..cur_event_len]
                        .iter()
                        .filter(|ev| ev.kind_id() == PublicEventKind::DoraReveal as u8)
                        .map(|ev| (Tile34(ev.tile_idx() as u8), ev.is_aka()))
                        .collect();
                    for (dt, d_aka) in auto_doras {
                        let dora_json = serde_json::to_string(&json!({
                            "type": "dora",
                            "dora_marker": dt.to_mjai_str(d_aka),
                        }))?;
                        self.broadcast_expect_none(&dora_json)?;
                    }

                    if post_phase == DecisionPhase::Finished {
                        self.emit_kyoku_terminal_and_end(post_reach_scores, None)?;
                    } else if let DecisionPhase::SelfTurn { actor: next_actor } = post_phase {
                        self.emit_tsumo_and_capture(next_actor)?;
                    }
                }
                _ => {}
            },
            DecisionPhase::Claim { tile, is_aka, .. } => {
                // If still waiting on remaining seats in `Claim` (should not happen in synchronous ticks), wait.
                if matches!(post_phase, DecisionPhase::Claim { .. }) {
                    return Ok(());
                }

                // Check Ron or Triple-Ron (`Sanchahou`) before `reach_accepted` / `dora`:
                let is_ron_or_sanchahou = matches!(
                    self.game.kyoku.outcome,
                    Some(KyokuOutcome::Hora { .. })
                        | Some(KyokuOutcome::Ryukyoku {
                            reason: DrawReason::Sanchahou,
                            ..
                        })
                );
                if post_phase == DecisionPhase::Finished && is_ron_or_sanchahou {
                    self.emit_kyoku_terminal_and_end(pre_scores, Some((tile, is_aka)))?;
                    return Ok(());
                }

                let mut post_reach_scores = pre_scores;
                if let Some(r_actor) = pre_pending_reach {
                    post_reach_scores[r_actor as usize] -= 1000;
                    let mut r_deltas = [0i32; 4];
                    r_deltas[r_actor as usize] = -1000;
                    let ra_json = serde_json::to_string(&json!({
                        "type": "reach_accepted",
                        "actor": r_actor,
                        "deltas": &r_deltas[..p_cnt],
                        "scores": &post_reach_scores[..p_cnt],
                    }))?;
                    self.broadcast_expect_none(&ra_json)?;
                }

                // Emit any newly revealed Kan-Dora indicators in exact chronological order:
                let cur_event_len = self.game.kyoku.event_len as usize;
                let mut revealed_doras: Vec<(Tile34, bool)> = Vec::new();
                let mut direct_daiminkan_caller: Option<u8> = None;
                for &ev in &self.game.kyoku.events[pre_event_len..cur_event_len] {
                    if ev.kind_id() == PublicEventKind::DoraReveal as u8 {
                        revealed_doras.push((Tile34(ev.tile_idx() as u8), ev.is_aka()));
                    } else if ev.kind_id() == PublicEventKind::Daiminkan as u8 {
                        direct_daiminkan_caller = Some(ev.actor());
                    }
                }
                for (dt, d_aka) in revealed_doras {
                    let dora_json = serde_json::to_string(&json!({
                        "type": "dora",
                        "dora_marker": dt.to_mjai_str(d_aka),
                    }))?;
                    self.broadcast_expect_none(&dora_json)?;
                }

                if post_phase == DecisionPhase::Finished {
                    self.emit_kyoku_terminal_and_end(post_reach_scores, None)?;
                } else if post_awaiting_dmk {
                    if let Some(caller) = direct_daiminkan_caller
                        && let Some(meld) = self.game.kyoku.players[caller as usize].melds.last()
                    {
                        let dmk_json = format_open_meld_event_json(caller, meld)?;
                        self.broadcast_expect_none(&dmk_json)?;
                    }
                } else if let DecisionPhase::MeldDiscard { actor: caller } = post_phase {
                    let meld = self.game.kyoku.players[caller as usize]
                        .melds
                        .last()
                        .cloned()
                        .context("caller missing open meld in MeldDiscard")?;
                    let meld_json = format_open_meld_event_json(caller, &meld)?;
                    self.emit_meld_call_and_capture(caller, &meld_json)?;
                } else if let DecisionPhase::SelfTurn { actor: next_actor } = post_phase {
                    if let Some(caller) = direct_daiminkan_caller
                        && let Some(meld) = self.game.kyoku.players[caller as usize].melds.last()
                    {
                        let dmk_json = format_open_meld_event_json(caller, meld)?;
                        self.broadcast_expect_none(&dmk_json)?;
                    }
                    self.emit_tsumo_and_capture(next_actor)?;
                }
            }
            DecisionPhase::Finished => {}
        }

        Ok(())
    }
}

struct AsyncLiveProgress {
    completed: usize,
    sum_th_raw: f64,
    sum_th_aivat: f64,
    sum_rank: f64,
    last_log_t: Instant,
}

fn evaluate_duplicate_async_v1_or_external(
    challenger: &DuplicateParticipant,
    anchor: &DuplicateParticipant,
    cfg: &DuplicateConfig,
    max_concurrent_tables_hint: usize,
    aivat_eng: Option<&Arc<InferenceEngine>>,
) -> Result<DuplicateReport> {
    let n = cfg.num_wall_sets.max(1);
    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let total_games = n * p_cnt;
    let cand_rw = cfg.ruleset.rank_weights;
    let base_rw = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };

    let cand_cli: Option<BatchClient> = challenger
        .native_engine()
        .map(|e| BatchClient::queued(Arc::clone(e), 128, 120));
    let base_cli: Option<BatchClient> = match (challenger.native_engine(), anchor.native_engine()) {
        (Some(ce), Some(be)) if Arc::ptr_eq(ce, be) => cand_cli.clone(),
        (_, Some(be)) => Some(BatchClient::queued(Arc::clone(be), 128, 120)),
        _ => None,
    };
    let aivat_cli: Option<BatchClient> = match aivat_eng {
        Some(ae) if anchor.native_engine().is_some_and(|be| Arc::ptr_eq(ae, be)) => {
            base_cli.clone()
        }
        Some(ae)
            if challenger
                .native_engine()
                .is_some_and(|ce| Arc::ptr_eq(ae, ce)) =>
        {
            cand_cli.clone()
        }
        Some(ae) => Some(BatchClient::queued(Arc::clone(ae), 128, 120)),
        None => None,
    };

    let ext_seats_per_table = usize::from(challenger.is_external())
        + (p_cnt.saturating_sub(1)) * usize::from(anchor.is_external());
    let global_threads = rayon::current_num_threads().max(1);
    let default_workers = if ext_seats_per_table <= 1 {
        global_threads.clamp(4, 32)
    } else {
        (global_threads / ext_seats_per_table.max(1)).clamp(2, 16)
    };
    let num_workers = if max_concurrent_tables_hint > 0 {
        max_concurrent_tables_hint.min(total_games).clamp(1, 64)
    } else {
        default_workers.min(total_games).clamp(1, 64)
    };

    let worker_pool = rayon::ThreadPoolBuilder::new()
        .num_threads(num_workers)
        .stack_size(16 * 1024 * 1024)
        .build()
        .context("failed to build async MJAI duplicate ThreadPool")?;

    let eval_t0 = Instant::now();
    let progress = Mutex::new(AsyncLiveProgress {
        completed: 0,
        sum_th_raw: 0.0,
        sum_th_aivat: 0.0,
        sum_rank: 0.0,
        last_log_t: Instant::now(),
    });

    let raw_outcomes: Vec<SingleDuplicateGameResult> = worker_pool.install(|| {
        (0..total_games)
            .into_par_iter()
            .map(|flat_idx| -> Result<SingleDuplicateGameResult> {
                let set_idx = flat_idx / p_cnt;
                let cand_seat = (flat_idx % p_cnt) as u8;
                let wall_seed = cfg
                    .base_seed
                    .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
                let game = GameState::new(cfg.ruleset, wall_seed);

                let mut is_v2_seat = [false; 4];
                let seats: [SeatRuntime; 4] = std::array::from_fn(|s| {
                    if s >= p_cnt {
                        return SeatRuntime::Inactive;
                    }
                    let side = if s as u8 == cand_seat {
                        challenger
                    } else {
                        anchor
                    };
                    match side {
                        DuplicateParticipant::Native(eng) => SeatRuntime::NativeV1 {
                            eng: Arc::clone(eng),
                        },
                        DuplicateParticipant::ExternalMjai(pool) => {
                            is_v2_seat[s] = true;
                            SeatRuntime::External {
                                pool: Arc::clone(pool),
                                proc: None,
                            }
                        }
                    }
                });

                let stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
                let kyoku_start_scores = game.kyoku.scores;
                let cur_round_number = game.round_number;
                let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);

                let mut aivat_u_corr = 0.0_f64;
                let mut aivat_th_corr = 0.0_f64;
                let mut quad_buf = Vec::with_capacity(p_cnt);
                let mut eval_aivat_wall = |rules: RulesetConfig,
                                           rn: u8,
                                           hb: u8,
                                           ky: u8,
                                           sc: [i32; 4],
                                           th: [janri_core::SeatGameHistory; 4],
                                           w: &Wall|
                 -> Result<()> {
                    if let Some(ref a_cli) = aivat_cli {
                        quad_buf.clear();
                        push_aivat_13tile_obs_quad(
                            &mut quad_buf,
                            rules,
                            rn,
                            hb,
                            ky,
                            sc,
                            th,
                            w,
                            cand_seat,
                        );
                        let mut outs = Vec::with_capacity(p_cnt);
                        for obs in &quad_buf {
                            outs.push(a_cli.try_infer(
                                obs,
                                None,
                                LegalActionMask::EMPTY,
                                cand_rw,
                                cfg.anchor_gating,
                            )?);
                        }
                        let (du, dth) = score_aivat_tuple_outputs(&outs, cand_seat, is_sanma);
                        aivat_u_corr += du;
                        aivat_th_corr += dth;
                    }
                    Ok(())
                };

                eval_aivat_wall(
                    game.rules,
                    0,
                    0,
                    0,
                    game.scores,
                    game.table_history,
                    &wall0,
                )?;

                let mut tbl = ActiveMixedDupTable {
                    flat_idx,
                    wall_seed,
                    cand_seat,
                    seats,
                    is_v2_seat,
                    game,
                    stepper,
                    kyoku_start_scores,
                    cur_round_number,
                    pending_kyoku_opening_wall: Some(wall0),
                    pending_ext_v2_actions: [None; 4],
                    reach_broadcasted_for_turn: false,
                    safety_ticks: 0,
                    cand_non_forced_decisions: 0,
                    cand_search_triggered_decisions: 0,
                    aivat_v1_obs: Vec::new(),
                    aivat_v2_obs: Vec::new(),
                    cand_accum: SideStatsAccum::default(),
                    anchor_accum: SideStatsAccum::default(),
                };

                loop {
                    while !tbl.game.is_game_over
                        && tbl.game.kyoku.phase == DecisionPhase::Finished
                        && tbl.stepper.pending_v2_frames_mask() == 0
                        && tbl.stepper.pending_v1_actions_mask() == 0
                    {
                        let outcome = tbl
                            .game
                            .kyoku
                            .outcome
                            .clone()
                            .expect("finished kyoku has outcome");
                        record_kyoku_tactical_stats(
                            &tbl.game.kyoku,
                            tbl.cur_round_number,
                            tbl.kyoku_start_scores,
                            &outcome,
                            tbl.cand_seat,
                            &mut tbl.cand_accum,
                            &mut tbl.anchor_accum,
                        );
                        tbl.game.scores = tbl.game.kyoku.scores;
                        tbl.game.kyotaku = tbl.game.kyoku.kyotaku;
                        tbl.game
                            .kyoku
                            .record_completed_into_history(&mut tbl.game.table_history);
                        if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
                            &tbl.game.rules,
                            tbl.game.round_number,
                            tbl.game.honba,
                            tbl.game.kyotaku,
                            tbl.game.scores,
                            &outcome,
                        ) {
                            tbl.game.round_number = nr;
                            tbl.game.honba = nh;
                            tbl.game.kyotaku = nk;
                            tbl.game.kyoku_counter += 1;
                            let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
                            let synced_wall =
                                Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
                            eval_aivat_wall(
                                tbl.game.rules,
                                nr,
                                nh,
                                nk,
                                sc,
                                tbl.game.table_history,
                                &synced_wall,
                            )?;
                            let mut next_k = KyokuState::new_with_wall(
                                tbl.game.rules,
                                nr / p_u8,
                                nr % p_u8,
                                nh,
                                nk,
                                sc,
                                synced_wall.clone(),
                            );
                            next_k.table_history = tbl.game.table_history;
                            tbl.game.kyoku = next_k;
                            tbl.kyoku_start_scores = tbl.game.kyoku.scores;
                            tbl.cur_round_number = tbl.game.round_number;
                            tbl.stepper = V2TableStepper::new(&tbl.game.kyoku, tbl.is_v2_seat);
                            tbl.pending_kyoku_opening_wall = Some(synced_wall);
                        } else {
                            tbl.game.is_game_over = true;
                            let (ranks, utils) = tbl
                                .game
                                .rules
                                .settle_final_game(tbl.game.scores, tbl.game.kyotaku);
                            tbl.game.final_ranks = Some(ranks);
                            tbl.game.final_utilities = Some(utils);
                        }
                    }

                    if tbl.game.is_game_over {
                        break;
                    }
                    tbl.safety_ticks += 1;
                    if tbl.safety_ticks > 50_000 {
                        bail!(
                            "External MJAI duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 ticks",
                            tbl.wall_seed,
                            tbl.cand_seat
                        );
                    }

                    if let Some(w) = tbl.pending_kyoku_opening_wall.take() {
                        tbl.emit_kyoku_opening(&w)?;
                    }

                    let mut cv2: [Option<V2Action>; 4] = [None; 4];
                    let mut cv1: [Option<Action>; 4] = [None; 4];
                    for seat in 0..p_u8 {
                        let s = seat as usize;
                        let is_cand = seat == tbl.cand_seat;
                        if matches!(tbl.seats[s], SeatRuntime::External { .. })
                            && tbl.stepper.has_pending_v2_frame(seat)
                        {
                            let mask = tbl.stepper.pending_v2_legal_mask(&tbl.game.kyoku, seat);
                            if is_cand && !mask.is_forced() {
                                tbl.cand_non_forced_decisions += 1;
                            }
                            let act = if mask == V2LegalMask::NOOP_ONLY {
                                V2Action::NOOP
                            } else {
                                tbl.pending_ext_v2_actions[s]
                                    .take()
                                    .filter(|&a| mask.contains(a))
                                    .unwrap_or_else(|| mask.iter().next().unwrap_or(V2Action::PASS))
                            };
                            cv2[s] = Some(act);
                        } else if matches!(tbl.seats[s], SeatRuntime::NativeV1 { .. })
                            && tbl.stepper.has_pending_v1_action(seat)
                        {
                            let mask = tbl.game.kyoku.legal_actions(seat);
                            if !mask.is_empty() {
                                if mask.is_forced() {
                                    cv1[s] = mask.first_action();
                                } else {
                                    if is_cand {
                                        tbl.cand_non_forced_decisions += 1;
                                    }
                                    let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
                                    let rw = if is_cand { cand_rw } else { base_rw };
                                    let gating = if is_cand {
                                        cfg.gating
                                    } else {
                                        cfg.anchor_gating
                                    };
                                    let cli = if is_cand {
                                        cand_cli.as_ref().expect("native V1 challenger client")
                                    } else {
                                        base_cli.as_ref().expect("native V1 anchor client")
                                    };
                                    let out = cli.try_infer(&pub_obs, None, mask, rw, gating)?;
                                    cv1[s] = Some(out.greedy_action(mask));
                                }
                            }
                        }
                    }

                    tbl.apply_tick_and_sync_mjai(&cv2, &cv1)?;
                }

                tbl.recycle_processes_at_end_game();

                let all_v_dp =
                    compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
                let exact_final_scores =
                    compute_final_exact_scores(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
                let start_score_f = tbl.game.rules.start_score as f64;
                let mut cand_probs_out = [0.25_f64; 4];
                for (s, &v_dp) in all_v_dp[..p_cnt].iter().enumerate() {
                    let probs = reconstruct_seat_rank_probs(v_dp, is_sanma);
                    let acc = if s == tbl.cand_seat as usize {
                        cand_probs_out = probs;
                        &mut tbl.cand_accum
                    } else {
                        &mut tbl.anchor_accum
                    };
                    acc.record_finished_seat_game(
                        probs,
                        tbl.game.scores[s] < 0,
                        exact_final_scores[s] - start_score_f,
                    );
                }

                let c_idx = tbl.cand_seat as usize;
                let util = tbl.game.final_utilities.unwrap()[c_idx];
                let rank_1based = 1.0 * cand_probs_out[0]
                    + 2.0 * cand_probs_out[1]
                    + 3.0 * cand_probs_out[2]
                    + 4.0 * cand_probs_out[3];
                let gth = if is_sanma {
                    90.0 * cand_probs_out[0] + 22.5 * cand_probs_out[1] - 112.5 * cand_probs_out[2]
                } else {
                    90.0 * cand_probs_out[0] + 45.0 * cand_probs_out[1] - 135.0 * cand_probs_out[3]
                };

                if total_games >= 32 {
                    let mut p = progress.lock();
                    p.completed += 1;
                    p.sum_th_raw += gth;
                    p.sum_th_aivat += gth - aivat_th_corr;
                    p.sum_rank += rank_1based;
                    if p.last_log_t.elapsed().as_secs() >= 30 || p.completed == total_games {
                        p.last_log_t = Instant::now();
                        let el = eval_t0.elapsed().as_secs_f64().max(1e-3);
                        let gps = (p.completed as f64) / el;
                        let rem_min = ((total_games.saturating_sub(p.completed)) as f64)
                            / gps.max(1e-6)
                            / 60.0;
                        let cg_f = p.completed as f64;
                        eprintln!(
                            "[janri-mjai-eval] {}/{total_games} games ({:.1}%) | {:.2} games/s | ETA {:.1}m | Tenhou 7d = {:+.2} pt (AIVAT {:+.2} pt) | rank = {:.4}",
                            p.completed,
                            100.0 * cg_f / (total_games as f64),
                            gps,
                            rem_min,
                            p.sum_th_raw / cg_f,
                            p.sum_th_aivat / cg_f,
                            p.sum_rank / cg_f,
                        );
                    }
                }

                Ok(SingleDuplicateGameResult {
                    cand_rank_1based: rank_1based,
                    cand_rank_probs: cand_probs_out,
                    cand_final_utility: util,
                    cand_aivat_u_corr: aivat_u_corr,
                    cand_aivat_th_corr: aivat_th_corr,
                    cand_non_forced_decisions: tbl.cand_non_forced_decisions,
                    cand_search_triggered_decisions: tbl.cand_search_triggered_decisions,
                    cand_accum: tbl.cand_accum,
                    anchor_accum: tbl.anchor_accum,
                })
            })
            .collect::<Result<Vec<_>>>()
    })?;

    Ok(aggregate_duplicate_outcomes(n, &raw_outcomes, cfg))
}

/// Evaluate symmetric 4-seat (4P) or 3-seat (3P Sanma) duplicate wall clusters between
/// any combination of native `Janri` checkpoints and external `mjai` subprocess pools.
pub fn evaluate_duplicate_mixed(
    challenger: &DuplicateParticipant,
    anchor: &DuplicateParticipant,
    cfg: &DuplicateConfig,
    max_concurrent_tables_hint: usize,
    explicit_aivat_engine: Option<&Arc<InferenceEngine>>,
) -> Result<DuplicateReport> {
    if let (DuplicateParticipant::Native(c_eng), DuplicateParticipant::Native(b_eng)) =
        (challenger, anchor)
    {
        let cc = BatchClient::direct(Arc::clone(c_eng));
        let bc = BatchClient::direct(Arc::clone(b_eng));
        return Ok(evaluate_duplicate_4seat(&cc, &bc, cfg));
    }

    let n = cfg.num_wall_sets.max(1);
    let is_sanma = cfg.ruleset.is_sanma();
    let p_cnt = cfg.ruleset.active_players();
    let p_u8 = cfg.ruleset.num_players;
    let total_games = n * p_cnt;
    let flat_indices: Vec<usize> = (0..total_games).collect();

    let cand_rw = cfg.ruleset.rank_weights;
    let cand_cond = V2RewardCond::from_rules(&cfg.ruleset);
    let base_rw = if cfg.anchor_zero_cond {
        if is_sanma {
            RankWeights::TENHOU_SANMA
        } else {
            RankWeights::TENHOU
        }
    } else {
        cfg.ruleset.rank_weights
    };
    let base_cond = if cfg.anchor_zero_cond {
        if is_sanma {
            V2RewardCond::TENHOU_SANMA_ORIGIN
        } else {
            V2RewardCond::TENHOU_ORIGIN
        }
    } else {
        cand_cond
    };

    // Select an unbiased 13-tile AIVAT value baseline engine whenever at least one native engine is available.
    let aivat_eng: Option<Arc<InferenceEngine>> = explicit_aivat_engine
        .cloned()
        .or_else(|| anchor.native_engine().cloned())
        .or_else(|| challenger.native_engine().cloned());
    let aivat_is_v2 = aivat_eng
        .as_ref()
        .is_some_and(|e| e.generation() == ModelGeneration::V2);

    let has_native_v2 = challenger
        .native_engine()
        .is_some_and(|e| e.generation() == ModelGeneration::V2)
        || anchor
            .native_engine()
            .is_some_and(|e| e.generation() == ModelGeneration::V2);

    // Fast barrier-free asynchronous multi-threaded path when no seat requires single-thread-owned
    // `V2MultiEngineRingPool` (e.g. `ExternalMjai` vs `Native(V1)` or `ExternalMjai` vs `ExternalMjai`):
    // every Rayon worker thread drives its own table end-to-end at 100% CPU utilization with zero
    // cross-table tick barriers while `BatchClient::queued` dynamically coalesces GPU inferences
    if !has_native_v2 && !aivat_is_v2 {
        return evaluate_duplicate_async_v1_or_external(
            challenger,
            anchor,
            cfg,
            max_concurrent_tables_hint,
            aivat_eng.as_ref(),
        );
    }

    let v2_search_cfg = cfg.challenger_search.filter(|sc| {
        sc.sampler.num_worlds > 0
            && challenger
                .native_engine()
                .is_some_and(|e| e.generation() == ModelGeneration::V2)
    });

    // Bound concurrent tables so external CPU subprocess count does not thrash CPU cores / RAM:
    let ext_seats_per_table = usize::from(challenger.is_external())
        + (p_cnt.saturating_sub(1)) * usize::from(anchor.is_external());
    let threads = rayon::current_num_threads().max(1);
    let default_slot_cap = if ext_seats_per_table <= 1 {
        threads.clamp(4, 32)
    } else {
        (threads / ext_seats_per_table.max(1)).clamp(2, 16)
    };
    let max_slots = if max_concurrent_tables_hint > 0 {
        max_concurrent_tables_hint
            .min(total_games)
            .min(MAX_CONCURRENT_V2_SELF_PLAY_TABLES)
    } else {
        default_slot_cap
            .min(total_games)
            .min(MAX_CONCURRENT_V2_SELF_PLAY_TABLES)
    };

    let reserve_cap = (max_slots * 4 + 4).div_ceil(32).saturating_mul(32).max(32);
    if let Some(c_eng) = challenger.native_engine()
        && c_eng.generation() == ModelGeneration::V2
    {
        c_eng.v2_pool_init(reserve_cap);
    }
    if let Some(b_eng) = anchor.native_engine()
        && b_eng.generation() == ModelGeneration::V2
    {
        b_eng.v2_pool_init(reserve_cap);
    }
    if let Some(ref a_eng) = aivat_eng
        && a_eng.generation() == ModelGeneration::V2
    {
        a_eng.v2_pool_init(reserve_cap);
    }

    let mut ring_pool = V2MultiEngineRingPool::new();
    let aivat_v2_slot = if aivat_is_v2 {
        ring_pool.acquire_slot(aivat_eng.as_ref().unwrap())
    } else {
        None
    };

    let mut slots: Vec<Option<ActiveMixedDupTable>> = (0..max_slots).map(|_| None).collect();
    let mut cursor = 0usize;
    let mut active_count = 0usize;
    let mut pending_retired: Vec<ActiveMixedDupTable> = Vec::with_capacity(64);
    let mut outcomes_by_idx: Vec<Option<SingleDuplicateGameResult>> = vec![None; total_games];
    let mut completed_games = 0usize;
    let mut sum_th_raw = 0.0_f64;
    let mut sum_th_aivat = 0.0_f64;
    let mut sum_rank = 0.0_f64;
    let eval_t0 = Instant::now();
    let mut last_log_t = Instant::now();

    let flush_retired_batch = |batch: &mut Vec<ActiveMixedDupTable>,
                               outcomes_by_idx: &mut [Option<SingleDuplicateGameResult>],
                               completed_games: &mut usize,
                               sum_th_raw: &mut f64,
                               sum_th_aivat: &mut f64,
                               sum_rank: &mut f64| {
        if batch.is_empty() {
            return;
        }
        let mut aivat_corrs: Vec<(f64, f64)> = vec![(0.0, 0.0); batch.len()];
        if let Some(ref a_eng) = aivat_eng {
            if aivat_is_v2 {
                let a_slot = aivat_v2_slot.unwrap_or(0);
                a_eng.v2_pool_init((a_slot as usize) + 1);
                a_eng.v2_pool_reset_slots(&[a_slot]);
                let mut flat_v2_obs = Vec::new();
                let mut tuple_meta = Vec::new();
                for (idx, tbl) in batch.iter().enumerate() {
                    let n_q = tbl.aivat_v2_obs.len() / p_cnt;
                    for _ in 0..n_q {
                        tuple_meta.push((idx, tbl.cand_seat));
                    }
                    flat_v2_obs.extend_from_slice(&tbl.aivat_v2_obs);
                }
                const CHUNK: usize = 384;
                let mut start = 0usize;
                let mut q_cur = 0usize;
                while start < flat_v2_obs.len() {
                    let end = (start + CHUNK).min(flat_v2_obs.len());
                    let len = end - start;
                    let slot_vec = vec![a_slot; len];
                    let mask_vec = vec![V2LegalMask::NOOP_ONLY; len];
                    let cond_vec = vec![base_cond; len];
                    let outs = a_eng.v2_pool_forward_batch(
                        &slot_vec,
                        false,
                        &flat_v2_obs[start..end],
                        None,
                        &mask_vec,
                        &cond_vec,
                    );
                    for chunk in outs.chunks_exact(p_cnt) {
                        let (idx, c_seat) = tuple_meta[q_cur];
                        q_cur += 1;
                        let (du, dth) =
                            score_aivat_tuple_v2_outputs(chunk, c_seat, is_sanma, cand_cond);
                        aivat_corrs[idx].0 += du;
                        aivat_corrs[idx].1 += dth;
                    }
                    start = end;
                }
            } else {
                let mut flat_v1_obs = Vec::new();
                let mut tuple_meta = Vec::new();
                for (idx, tbl) in batch.iter().enumerate() {
                    let n_q = tbl.aivat_v1_obs.len() / p_cnt;
                    for _ in 0..n_q {
                        tuple_meta.push((idx, tbl.cand_seat));
                    }
                    flat_v1_obs.extend_from_slice(&tbl.aivat_v1_obs);
                }
                const CHUNK: usize = 480;
                let empty_masks = [LegalActionMask::EMPTY; CHUNK];
                let rws = [cand_rw; CHUNK];
                let mut start = 0usize;
                let mut q_cur = 0usize;
                while start < flat_v1_obs.len() {
                    let end = (start + CHUNK).min(flat_v1_obs.len());
                    let len = end - start;
                    let outs = a_eng.forward_batch(
                        &flat_v1_obs[start..end],
                        None,
                        &empty_masks[..len],
                        &rws[..len],
                        cfg.anchor_gating,
                    );
                    for chunk in outs.chunks_exact(p_cnt) {
                        let (idx, c_seat) = tuple_meta[q_cur];
                        q_cur += 1;
                        let (du, dth) = score_aivat_tuple_outputs(chunk, c_seat, is_sanma);
                        aivat_corrs[idx].0 += du;
                        aivat_corrs[idx].1 += dth;
                    }
                    start = end;
                }
            }
        }

        for (mut tbl, (au_corr, ath_corr)) in batch.drain(..).zip(aivat_corrs) {
            let all_v_dp =
                compute_terminal_v_dp(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let exact_final_scores =
                compute_final_exact_scores(&tbl.game.rules, tbl.game.scores, tbl.game.kyotaku);
            let start_score_f = tbl.game.rules.start_score as f64;
            let mut cand_probs_out = [0.25_f64; 4];

            for (s, &v_dp) in all_v_dp[..p_cnt].iter().enumerate() {
                let probs = reconstruct_seat_rank_probs(v_dp, is_sanma);
                let acc = if s == tbl.cand_seat as usize {
                    cand_probs_out = probs;
                    &mut tbl.cand_accum
                } else {
                    &mut tbl.anchor_accum
                };
                acc.record_finished_seat_game(
                    probs,
                    tbl.game.scores[s] < 0,
                    exact_final_scores[s] - start_score_f,
                );
            }

            let c_idx = tbl.cand_seat as usize;
            let util = tbl.game.final_utilities.unwrap()[c_idx];
            let rank_1based = 1.0 * cand_probs_out[0]
                + 2.0 * cand_probs_out[1]
                + 3.0 * cand_probs_out[2]
                + 4.0 * cand_probs_out[3];
            let gth = if is_sanma {
                90.0 * cand_probs_out[0] + 22.5 * cand_probs_out[1] - 112.5 * cand_probs_out[2]
            } else {
                90.0 * cand_probs_out[0] + 45.0 * cand_probs_out[1] - 135.0 * cand_probs_out[3]
            };
            *completed_games += 1;
            *sum_th_raw += gth;
            *sum_th_aivat += gth - ath_corr;
            *sum_rank += rank_1based;

            outcomes_by_idx[tbl.flat_idx] = Some(SingleDuplicateGameResult {
                cand_rank_1based: rank_1based,
                cand_rank_probs: cand_probs_out,
                cand_final_utility: util,
                cand_aivat_u_corr: au_corr,
                cand_aivat_th_corr: ath_corr,
                cand_non_forced_decisions: tbl.cand_non_forced_decisions,
                cand_search_triggered_decisions: tbl.cand_search_triggered_decisions,
                cand_accum: tbl.cand_accum,
                anchor_accum: tbl.anchor_accum,
            });
        }
    };

    let spawn_table =
        |flat_idx: usize, ring_pool: &mut V2MultiEngineRingPool| -> ActiveMixedDupTable {
            let set_idx = flat_idx / p_cnt;
            let cand_seat = (flat_idx % p_cnt) as u8;
            let wall_seed = cfg
                .base_seed
                .wrapping_add((set_idx as u64).wrapping_mul(GOLDEN_GAMMA));
            let game = GameState::new(cfg.ruleset, wall_seed);

            let mut is_v2_seat = [false; 4];
            let seats: [SeatRuntime; 4] = std::array::from_fn(|s| {
                if s >= p_cnt {
                    return SeatRuntime::Inactive;
                }
                let side = if s as u8 == cand_seat {
                    challenger
                } else {
                    anchor
                };
                match side {
                    DuplicateParticipant::Native(eng) => {
                        if eng.generation() == ModelGeneration::V2 {
                            is_v2_seat[s] = true;
                            let rslot = ring_pool
                                .acquire_slot(eng)
                                .expect("V2 engine acquires RingPool slot");
                            SeatRuntime::NativeV2 {
                                eng: Arc::clone(eng),
                                ring_slot: rslot,
                            }
                        } else {
                            SeatRuntime::NativeV1 {
                                eng: Arc::clone(eng),
                            }
                        }
                    }
                    DuplicateParticipant::ExternalMjai(pool) => {
                        is_v2_seat[s] = true;
                        SeatRuntime::External {
                            pool: Arc::clone(pool),
                            proc: None,
                        }
                    }
                }
            });

            let stepper = V2TableStepper::new(&game.kyoku, is_v2_seat);
            let kyoku_start_scores = game.kyoku.scores;
            let cur_round_number = game.round_number;

            let mut aivat_v1_obs = Vec::new();
            let mut aivat_v2_obs = Vec::new();
            let wall0 = Wall::from_seed_for_players(wall_seed, 0, p_u8);
            let aivat_eval_alpha = aivat_eng
                .as_ref()
                .map_or(V2_DEFAULT_EVAL_ALPHA, |e| e.config().v2_eval_alpha);
            if aivat_eng.is_some() {
                if aivat_is_v2 {
                    push_aivat_13tile_v2_obs_quad(
                        &mut aivat_v2_obs,
                        game.rules,
                        0,
                        0,
                        0,
                        game.scores,
                        game.table_history,
                        &wall0,
                        cand_seat,
                        base_cond,
                        aivat_eval_alpha,
                    );
                } else {
                    push_aivat_13tile_obs_quad(
                        &mut aivat_v1_obs,
                        game.rules,
                        0,
                        0,
                        0,
                        game.scores,
                        game.table_history,
                        &wall0,
                        cand_seat,
                    );
                }
            }

            ActiveMixedDupTable {
                flat_idx,
                wall_seed,
                cand_seat,
                seats,
                is_v2_seat,
                game,
                stepper,
                kyoku_start_scores,
                cur_round_number,
                pending_kyoku_opening_wall: Some(wall0),
                pending_ext_v2_actions: [None; 4],
                reach_broadcasted_for_turn: false,
                safety_ticks: 0,
                cand_non_forced_decisions: 0,
                cand_search_triggered_decisions: 0,
                aivat_v1_obs,
                aivat_v2_obs,
                cand_accum: SideStatsAccum::default(),
                anchor_accum: SideStatsAccum::default(),
            }
        };

    loop {
        for s_opt in &mut slots {
            if s_opt.is_none() && cursor < flat_indices.len() {
                let f_idx = flat_indices[cursor];
                cursor += 1;
                *s_opt = Some(spawn_table(f_idx, &mut ring_pool));
                active_count += 1;
            }
        }
        if active_count == 0 {
            break;
        }

        // Advance completed kyokus and retire finished games:
        for s_opt in &mut slots {
            let mut game_done = false;
            if let Some(tbl) = s_opt.as_mut() {
                while !tbl.game.is_game_over
                    && tbl.game.kyoku.phase == DecisionPhase::Finished
                    && tbl.stepper.pending_v2_frames_mask() == 0
                    && tbl.stepper.pending_v1_actions_mask() == 0
                {
                    let outcome = tbl
                        .game
                        .kyoku
                        .outcome
                        .clone()
                        .expect("finished kyoku has outcome");
                    record_kyoku_tactical_stats(
                        &tbl.game.kyoku,
                        tbl.cur_round_number,
                        tbl.kyoku_start_scores,
                        &outcome,
                        tbl.cand_seat,
                        &mut tbl.cand_accum,
                        &mut tbl.anchor_accum,
                    );

                    tbl.game.scores = tbl.game.kyoku.scores;
                    tbl.game.kyotaku = tbl.game.kyoku.kyotaku;
                    tbl.game
                        .kyoku
                        .record_completed_into_history(&mut tbl.game.table_history);
                    if let Some((nr, nh, nk, sc)) = GameState::compute_next_kyoku_params(
                        &tbl.game.rules,
                        tbl.game.round_number,
                        tbl.game.honba,
                        tbl.game.kyotaku,
                        tbl.game.scores,
                        &outcome,
                    ) {
                        tbl.game.round_number = nr;
                        tbl.game.honba = nh;
                        tbl.game.kyotaku = nk;
                        tbl.game.kyoku_counter += 1;
                        let kyoku_salt = ((nr as u64) << 16) | (nh as u64);
                        let synced_wall =
                            Wall::from_seed_for_players(tbl.wall_seed, kyoku_salt, p_u8);
                        if let Some(ref ae) = aivat_eng {
                            if aivat_is_v2 {
                                push_aivat_13tile_v2_obs_quad(
                                    &mut tbl.aivat_v2_obs,
                                    tbl.game.rules,
                                    nr,
                                    nh,
                                    nk,
                                    sc,
                                    tbl.game.table_history,
                                    &synced_wall,
                                    tbl.cand_seat,
                                    base_cond,
                                    ae.config().v2_eval_alpha,
                                );
                            } else {
                                push_aivat_13tile_obs_quad(
                                    &mut tbl.aivat_v1_obs,
                                    tbl.game.rules,
                                    nr,
                                    nh,
                                    nk,
                                    sc,
                                    tbl.game.table_history,
                                    &synced_wall,
                                    tbl.cand_seat,
                                );
                            }
                        }
                        let mut next_k = KyokuState::new_with_wall(
                            tbl.game.rules,
                            nr / p_u8,
                            nr % p_u8,
                            nh,
                            nk,
                            sc,
                            synced_wall.clone(),
                        );
                        next_k.table_history = tbl.game.table_history;
                        tbl.game.kyoku = next_k;
                        tbl.kyoku_start_scores = tbl.game.kyoku.scores;
                        tbl.cur_round_number = tbl.game.round_number;
                        for seat_rt in tbl.seats.iter().take(p_cnt) {
                            if let SeatRuntime::NativeV2 { eng, ring_slot } = seat_rt {
                                eng.v2_pool_reset_slots(&[*ring_slot]);
                            }
                        }
                        tbl.stepper = V2TableStepper::new(&tbl.game.kyoku, tbl.is_v2_seat);
                        tbl.pending_kyoku_opening_wall = Some(synced_wall);
                    } else {
                        tbl.game.is_game_over = true;
                        let (ranks, utils) = tbl
                            .game
                            .rules
                            .settle_final_game(tbl.game.scores, tbl.game.kyotaku);
                        tbl.game.final_ranks = Some(ranks);
                        tbl.game.final_utilities = Some(utils);
                    }
                }

                if tbl.game.is_game_over {
                    game_done = true;
                } else {
                    tbl.safety_ticks += 1;
                    if tbl.safety_ticks > 50_000 {
                        bail!(
                            "External MJAI duplicate game (wall_seed={}, cand_seat={}) exceeded 50,000 ticks",
                            tbl.wall_seed,
                            tbl.cand_seat
                        );
                    }
                }
            }
            if game_done {
                let mut done = s_opt.take().unwrap();
                done.recycle_processes_at_end_game();
                for seat_rt in done.seats.iter().take(p_cnt) {
                    if let SeatRuntime::NativeV2 { eng, ring_slot } = seat_rt {
                        ring_pool.release_slot(eng, Some(*ring_slot));
                    }
                }
                active_count -= 1;
                pending_retired.push(done);
                if pending_retired.len() >= 64
                    || (total_games >= 32 && last_log_t.elapsed().as_secs() >= 30)
                {
                    flush_retired_batch(
                        &mut pending_retired,
                        &mut outcomes_by_idx,
                        &mut completed_games,
                        &mut sum_th_raw,
                        &mut sum_th_aivat,
                        &mut sum_rank,
                    );
                }
                if total_games >= 32 && completed_games > 0 && last_log_t.elapsed().as_secs() >= 30
                {
                    last_log_t = Instant::now();
                    let el = eval_t0.elapsed().as_secs_f64().max(1e-3);
                    let gps = (completed_games as f64) / el;
                    let rem_min = ((total_games.saturating_sub(completed_games)) as f64)
                        / gps.max(1e-6)
                        / 60.0;
                    let cg_f = completed_games as f64;
                    eprintln!(
                        "[janri-mjai-eval] {completed_games}/{total_games} games ({:.1}%) | {:.2} games/s | ETA {:.1}m | Tenhou 7d = {:+.2} pt (AIVAT {:+.2} pt) | rank = {:.4}",
                        100.0 * cg_f / (total_games as f64),
                        gps,
                        rem_min,
                        sum_th_raw / cg_f,
                        sum_th_aivat / cg_f,
                        sum_rank / cg_f,
                    );
                }
            }
        }

        if active_count == 0 && cursor >= flat_indices.len() {
            break;
        }
        if slots.iter().all(Option::is_none) {
            continue;
        }

        // Send any pending `start_game` + `start_kyoku` + dealer opening `tsumo` across external MJAI seats in parallel:
        let open_results: Vec<Result<()>> = slots
            .par_iter_mut()
            .map(|s_opt| {
                if let Some(tbl) = s_opt.as_mut()
                    && let Some(w) = tbl.pending_kyoku_opening_wall.take()
                {
                    tbl.emit_kyoku_opening(&w)?;
                }
                Ok(())
            })
            .collect();
        for res in open_results {
            res?;
        }

        let mut chosen_v2_by_tbl: Vec<[Option<V2Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut chosen_v1_by_tbl: Vec<[Option<Action>; 4]> = vec![[None; 4]; slots.len()];
        let mut cand_nf_inc: Vec<usize> = vec![0; slots.len()];
        let mut cand_st_inc: Vec<usize> = vec![0; slots.len()];

        // Resolve external MJAI seats (whose replies were already captured synchronously on the triggering event):
        for (t_idx, s_opt) in slots.iter_mut().enumerate() {
            let Some(tbl) = s_opt.as_mut() else {
                continue;
            };
            for seat in 0..p_u8 {
                let s = seat as usize;
                if matches!(tbl.seats[s], SeatRuntime::External { .. })
                    && tbl.stepper.has_pending_v2_frame(seat)
                {
                    let mask = tbl.stepper.pending_v2_legal_mask(&tbl.game.kyoku, seat);
                    if seat == tbl.cand_seat && !mask.is_forced() {
                        cand_nf_inc[t_idx] += 1;
                    }
                    let act = if mask == V2LegalMask::NOOP_ONLY {
                        V2Action::NOOP
                    } else {
                        tbl.pending_ext_v2_actions[s]
                            .take()
                            .filter(|&a| mask.contains(a))
                            .unwrap_or_else(|| mask.iter().next().unwrap_or(V2Action::PASS))
                    };
                    chosen_v2_by_tbl[t_idx][s] = Some(act);
                }
            }
        }

        struct DupV2Req {
            table_idx: usize,
            seat: u8,
            ring_slot: u32,
            awaiting_dmk: bool,
            mask: V2LegalMask,
            cond: V2RewardCond,
            obs: V2EntityObs,
        }
        struct DupV1Req {
            table_idx: usize,
            seat: u8,
            is_cand: bool,
            mask: LegalActionMask,
            rw: RankWeights,
            pub_obs: PublicObs,
        }

        #[allow(clippy::type_complexity)]
        let encoded: Vec<(
            Vec<(usize, Arc<InferenceEngine>, DupV2Req)>,
            Vec<(usize, Arc<InferenceEngine>, DupV1Req)>,
        )> = slots
            .par_iter()
            .enumerate()
            .filter_map(|(t_idx, s_opt)| {
                let tbl = s_opt.as_ref()?;
                let awaiting_dmk = tbl.stepper.is_awaiting_daiminkan_noop();
                let mut v2_reqs = Vec::with_capacity(4);
                let mut v1_reqs = Vec::with_capacity(3);
                for seat in 0..p_u8 {
                    let s = seat as usize;
                    let is_cand = seat == tbl.cand_seat;
                    let rw = if is_cand { cand_rw } else { base_rw };
                    let cond = if is_cand { cand_cond } else { base_cond };
                    match &tbl.seats[s] {
                        SeatRuntime::NativeV2 { eng, ring_slot }
                            if tbl.stepper.has_pending_v2_frame(seat) =>
                        {
                            let mask = tbl.stepper.pending_v2_legal_mask(&tbl.game.kyoku, seat);
                            let obs = V2EntityObs::encode(
                                &tbl.game.kyoku,
                                seat,
                                cond,
                                eng.config().v2_eval_alpha,
                                awaiting_dmk,
                            );
                            v2_reqs.push((
                                Arc::as_ptr(eng) as usize,
                                Arc::clone(eng),
                                DupV2Req {
                                    table_idx: t_idx,
                                    seat,
                                    ring_slot: *ring_slot,
                                    awaiting_dmk,
                                    mask,
                                    cond,
                                    obs,
                                },
                            ));
                        }
                        SeatRuntime::NativeV1 { eng }
                            if tbl.stepper.has_pending_v1_action(seat) =>
                        {
                            let mask = tbl.game.kyoku.legal_actions(seat);
                            if !mask.is_empty() {
                                let pub_obs = PublicObs::encode(&tbl.game.kyoku, seat);
                                v1_reqs.push((
                                    Arc::as_ptr(eng) as usize,
                                    Arc::clone(eng),
                                    DupV1Req {
                                        table_idx: t_idx,
                                        seat,
                                        is_cand,
                                        mask,
                                        rw,
                                        pub_obs,
                                    },
                                ));
                            }
                        }
                        _ => {}
                    }
                }
                Some((v2_reqs, v1_reqs))
            })
            .collect();

        let mut v2_groups: HashMap<usize, (Arc<InferenceEngine>, Vec<DupV2Req>)> = HashMap::new();
        let mut v1_groups: HashMap<(usize, bool), (Arc<InferenceEngine>, Vec<DupV1Req>)> =
            HashMap::new();
        for (v2s, v1s) in encoded {
            for (k, eng, r) in v2s {
                v2_groups
                    .entry(k)
                    .or_insert_with(|| (eng, Vec::new()))
                    .1
                    .push(r);
            }
            for (k, eng, r) in v1s {
                if r.mask.is_forced() {
                    v1_groups
                        .entry((0, false))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                } else {
                    v1_groups
                        .entry((k, r.is_cand))
                        .or_insert_with(|| (eng, Vec::new()))
                        .1
                        .push(r);
                }
            }
        }

        let mut cand_search_jobs: Vec<(DupV2Req, V2InferenceOutput)> = Vec::new();
        for (_, (eng, reqs)) in v2_groups {
            let b = reqs.len();
            let mut rslots = Vec::with_capacity(b);
            let mut frames = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut conds = Vec::with_capacity(b);
            for r in &reqs {
                rslots.push(r.ring_slot);
                frames.push(r.obs);
                masks.push(r.mask);
                conds.push(r.cond);
            }
            let outs = eng.v2_pool_forward_batch(&rslots, true, &frames, None, &masks, &conds);
            for (r, out) in reqs.into_iter().zip(outs) {
                if let Some(tbl) = slots[r.table_idx].as_ref() {
                    let is_cand = r.seat == tbl.cand_seat;
                    if is_cand && !r.mask.is_forced() {
                        cand_nf_inc[r.table_idx] += 1;
                    }
                    if is_cand && !r.mask.is_forced() && v2_search_cfg.is_some() {
                        cand_search_jobs.push((r, out));
                    } else {
                        let act = if r.mask.is_forced() {
                            r.mask.iter().next().unwrap_or(V2Action::NOOP)
                        } else {
                            let gating = if is_cand {
                                cfg.gating
                            } else {
                                cfg.anchor_gating
                            };
                            select_v2_greedy_with_gating(
                                &tbl.game.kyoku,
                                r.seat,
                                r.mask,
                                &out,
                                gating,
                            )
                        };
                        chosen_v2_by_tbl[r.table_idx][r.seat as usize] = Some(act);
                    }
                }
            }
        }

        if let Some(ref scfg) = v2_search_cfg
            && !cand_search_jobs.is_empty()
            && let Some(cand_eng) = challenger.native_engine()
        {
            let search_results: Vec<(usize, u8, V2Action, bool)> = cand_search_jobs
                .into_par_iter()
                .map(|(r, root_out)| {
                    let tbl = slots[r.table_idx].as_ref().unwrap();
                    let res = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
                        cand_eng,
                        r.ring_slot,
                        root_out,
                        &tbl.game.kyoku,
                        r.seat,
                        r.mask,
                        r.awaiting_dmk,
                        r.cond,
                        cand_eng.config().v2_eval_alpha,
                        cfg.gating,
                        scfg,
                    );
                    (
                        r.table_idx,
                        r.seat,
                        res.chosen_action,
                        res.num_worlds_evaluated > 0,
                    )
                })
                .collect();
            for (t_idx, seat, act, triggered) in search_results {
                if triggered {
                    cand_st_inc[t_idx] += 1;
                }
                chosen_v2_by_tbl[t_idx][seat as usize] = Some(act);
            }
        }

        for ((k, is_cand), (eng, reqs)) in v1_groups {
            if k == 0 && !is_cand {
                for r in reqs {
                    chosen_v1_by_tbl[r.table_idx][r.seat as usize] = r.mask.first_action();
                }
                continue;
            }
            let b = reqs.len();
            let mut pubs = Vec::with_capacity(b);
            let mut masks = Vec::with_capacity(b);
            let mut rws = Vec::with_capacity(b);
            for r in &reqs {
                pubs.push(r.pub_obs.clone());
                masks.push(r.mask);
                rws.push(r.rw);
            }
            let gating = if is_cand {
                cfg.gating
            } else {
                cfg.anchor_gating
            };
            let outs = eng.forward_batch(&pubs, None, &masks, &rws, gating);
            for (r, out) in reqs.into_iter().zip(outs) {
                if r.is_cand {
                    cand_nf_inc[r.table_idx] += 1;
                }
                chosen_v1_by_tbl[r.table_idx][r.seat as usize] = Some(out.greedy_action(r.mask));
            }
        }

        let step_results: Vec<Result<()>> = slots
            .par_iter_mut()
            .zip(
                chosen_v2_by_tbl
                    .into_par_iter()
                    .zip(chosen_v1_by_tbl.into_par_iter())
                    .zip(cand_nf_inc.into_par_iter().zip(cand_st_inc.into_par_iter())),
            )
            .map(|(s_opt, ((cv2, cv1), (nf, st)))| {
                if let Some(tbl) = s_opt.as_mut() {
                    tbl.cand_non_forced_decisions += nf;
                    tbl.cand_search_triggered_decisions += st;
                    tbl.apply_tick_and_sync_mjai(&cv2, &cv1)?;
                }
                Ok(())
            })
            .collect();
        for res in step_results {
            res?;
        }
    }

    flush_retired_batch(
        &mut pending_retired,
        &mut outcomes_by_idx,
        &mut completed_games,
        &mut sum_th_raw,
        &mut sum_th_aivat,
        &mut sum_rank,
    );
    if let Some(ref a_eng) = aivat_eng {
        ring_pool.release_slot(a_eng, aivat_v2_slot);
    }

    let raw_outcomes: Vec<SingleDuplicateGameResult> = outcomes_by_idx
        .into_iter()
        .map(|opt| opt.expect("every duplicate game slot populated"))
        .collect();

    Ok(aggregate_duplicate_outcomes(n, &raw_outcomes, cfg))
}

#[cfg(test)]
mod tests {
    use super::*;
    use janri_nn::{JanriWeights, ModelConfig};

    #[test]
    fn test_external_mjai_pool_persistent_4p_and_3p_sanma_duplicate() {
        // Minimal self-contained Python `mjai` stdio bot supporting multi-game persistent `stdin`
        // (plays tsumogiri on own `tsumo` and `none` on all other events, verifying `{seat}` template,
        // private `"?"` masking, persistent `end_game -> start_game` process reuse, and 13-tile AIVAT):
        let py_bot = concat!(
            "python3 -u -c '",
            "import sys, json\n",
            "seat = int(sys.argv[1])\n",
            "for raw in sys.stdin:\n",
            "    raw = raw.strip()\n",
            "    if not raw: continue\n",
            "    ev = json.loads(raw)\n",
            "    t = ev.get(\"type\")\n",
            "    if t == \"start_kyoku\":\n",
            "        th = ev[\"tehais\"]\n",
            "        assert all(x != \"?\" for x in th[seat])\n",
            "        for j, h in enumerate(th):\n",
            "            if j != seat: assert all(x == \"?\" for x in h)\n",
            "        print(\"{\\\"type\\\":\\\"none\\\"}\", flush=True)\n",
            "    elif t == \"tsumo\" and ev.get(\"actor\") == seat:\n",
            "        pai = ev[\"pai\"]\n",
            "        assert pai != \"?\"\n",
            "        print(json.dumps({\"type\":\"dahai\",\"actor\":seat,\"pai\":pai,\"tsumogiri\":True}), flush=True)\n",
            "    else:\n",
            "        if t == \"tsumo\": assert ev[\"pai\"] == \"?\"\n",
            "        print(\"{\\\"type\\\":\\\"none\\\"}\", flush=True)\n",
            "' {seat}"
        );

        // 1. 4-player Riichi: External MJAI Challenger vs Native V1 Anchor (tests auto-resolved V1 claims + AIVAT + multi-game process reuse)
        let v1_eng = Arc::new(
            InferenceEngine::from_weights(
                JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 20261224),
                true,
                false,
            )
            .unwrap(),
        );
        let pool4 = Arc::new(ExternalMjaiPool::new(py_bot).unwrap());
        let cfg4 = DuplicateConfig {
            num_wall_sets: 2, // 8 games across 4 seats -> forces process reuse across games
            ruleset: RulesetConfig::tenhou_hanchan(),
            base_seed: 42,
            ..DuplicateConfig::default()
        };
        let rep4 = evaluate_duplicate_mixed(
            &DuplicateParticipant::ExternalMjai(Arc::clone(&pool4)),
            &DuplicateParticipant::Native(Arc::clone(&v1_eng)),
            &cfg4,
            4,
            None,
        )
        .unwrap();
        assert_eq!(rep4.total_games, 8);
        assert_eq!(rep4.challenger_stats.games, 8);
        assert_eq!(rep4.anchor_stats.games, 24);
        assert!(rep4.mean_rank >= 1.0 && rep4.mean_rank <= 4.0);

        // 2. Self-play symmetry check (`External` vs identical `External` -> exact 0.0 utility & 2.5000 mean rank)
        let rep_sym = evaluate_duplicate_mixed(
            &DuplicateParticipant::ExternalMjai(Arc::clone(&pool4)),
            &DuplicateParticipant::ExternalMjai(Arc::clone(&pool4)),
            &cfg4,
            4,
            Some(&v1_eng),
        )
        .unwrap();
        assert!((rep_sym.mean_utility).abs() < 1e-6);
        assert!((rep_sym.mean_rank - 2.5).abs() < 1e-6);

        // 3. 3-player Sanma: Native V2 Challenger vs External MJAI Anchor
        let mut v2_sanma_cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        v2_sanma_cfg.num_players = 3;
        let use_cuda = InferenceEngine::cuda_is_available();
        let v2_sanma_eng = Arc::new(
            InferenceEngine::from_weights(
                JanriWeights::init(v2_sanma_cfg, 20261225),
                use_cuda,
                false,
            )
            .unwrap(),
        );
        let pool3 = Arc::new(ExternalMjaiPool::new(py_bot).unwrap());
        let cfg3 = DuplicateConfig {
            num_wall_sets: 1, // 3 games
            ruleset: RulesetConfig::tenhou_sanma_hanchan(),
            base_seed: 99,
            ..DuplicateConfig::default()
        };
        let rep3 = evaluate_duplicate_mixed(
            &DuplicateParticipant::Native(v2_sanma_eng),
            &DuplicateParticipant::ExternalMjai(pool3),
            &cfg3,
            3,
            None,
        )
        .unwrap();
        assert_eq!(rep3.total_games, 3);
        assert_eq!(rep3.challenger_stats.games, 3);
        assert_eq!(rep3.anchor_stats.games, 6);
    }
}
