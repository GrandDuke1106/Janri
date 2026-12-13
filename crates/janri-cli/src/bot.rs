//! Live `mjai` (`mjsonp` JSONL) game session state machine and `stdio` / `TCP` client & server bot.
//!
//! Bridges Janri's canonical 46-action discrete policy/search space (including two-step
//! `Reach -> ReachDiscard` and `Kan -> KanSelect` micro-states) to external `mjai` coordinators
//! and the `riichi.dev` WebSocket daemon.

use anyhow::{Context, Result, bail};
use clap::Args;
use janri_core::{
    Action, DecisionPhase, KyokuState, LegalActionMask, MjaiEvent, RankWeights, RulesetConfig,
    action_to_mjai_response,
};
use janri_nn::{InferenceEngine, InferenceGatingConfig, InferenceOutput};
use janri_obs::PublicObs;
use janri_search::{BeliefSamplerConfig, PosteriorSearchEngine, SearchConfig, SearchTriggerConfig};
use janri_shanten::Tile34;
use serde_json::{Value, json};
use std::cell::Cell;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;

/// Optional fine-grained blind posterior search trigger & belief sampler CLI overrides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Args)]
pub struct CliSearchTuningArgs {
    /// Minimum legal-action policy Shannon entropy (nats) to trigger search (default `0.85`).
    #[arg(long)]
    pub search_min_entropy: Option<f32>,
    /// Maximum `p_top1 - p_top2` probability gap to trigger search (default `0.22`).
    #[arg(long)]
    pub search_max_gap: Option<f32>,
    /// High-confidence fast-path skip threshold `p_top1 >= thresh` except on `MinogashiCheck` (`0.0` disables; default `0.85`).
    #[arg(long)]
    pub search_max_top1_skip: Option<f32>,
    /// All-Last close-race point distance threshold to trigger search (`0` disables All-Last margin trigger; default `8000`).
    #[arg(long)]
    pub search_close_points: Option<i32>,
    /// Number of top root policy candidates evaluated per posterior world (default `4`).
    #[arg(long)]
    pub search_top_k: Option<usize>,
    /// Root `AdvHead` utility blend weight for rollout tie-breaking (default `0.15`).
    #[arg(long)]
    pub search_prior_blend: Option<f32>,
    /// Number of 136-tile Gibbs sweeps per sampled posterior world (default `2`).
    #[arg(long)]
    pub search_gibbs_sweeps: Option<usize>,
    /// Unconditionally trigger posterior rollout search on every non-forced decision (`legal >= 2`).
    #[arg(long)]
    pub search_force: bool,
}

/// Build an optional [`SearchConfig`] from CLI search arguments (`--search-worlds`, `--search-depth`, `--search-budget-ms`).
pub fn build_optional_search_config(
    search_worlds: usize,
    search_depth_turns: usize,
    search_budget_ms: u64,
) -> Option<SearchConfig> {
    build_optional_search_config_with_tuning(
        search_worlds,
        search_depth_turns,
        search_budget_ms,
        CliSearchTuningArgs::default(),
    )
}

/// Build an optional [`SearchConfig`] incorporating fine-grained [`CliSearchTuningArgs`] overrides.
pub fn build_optional_search_config_with_tuning(
    search_worlds: usize,
    search_depth_turns: usize,
    search_budget_ms: u64,
    tuning: CliSearchTuningArgs,
) -> Option<SearchConfig> {
    if search_worlds == 0 {
        return None;
    }
    let mut num_worlds = search_worlds;
    let mut horizon_decisions = (search_depth_turns.max(1) * 4).clamp(4, 16);
    if !tuning.search_force {
        if search_budget_ms > 0 && search_budget_ms < 80 {
            num_worlds = num_worlds.min(16);
            horizon_decisions = horizon_decisions.min(4);
        } else if search_budget_ms > 0 && search_budget_ms < 200 {
            num_worlds = num_worlds.min(32);
            horizon_decisions = horizon_decisions.min(6);
        }
    }

    let mut trigger = SearchTriggerConfig::default();
    if let Some(ent) = tuning.search_min_entropy {
        trigger.min_entropy_nats = ent.max(0.0);
    }
    if let Some(gap) = tuning.search_max_gap {
        trigger.top2_prob_gap_max = gap.clamp(0.0, 1.0);
    }
    if let Some(skip) = tuning.search_max_top1_skip {
        trigger.max_skip_top1_prob = skip.clamp(0.0, 1.0);
    }
    if let Some(pts) = tuning.search_close_points {
        if pts <= 0 {
            trigger.always_in_all_last_close_race = false;
            trigger.close_race_point_margin = 0;
        } else {
            trigger.always_in_all_last_close_race = true;
            trigger.close_race_point_margin = pts;
        }
    }

    let mut sampler = BeliefSamplerConfig {
        num_worlds,
        ..BeliefSamplerConfig::default()
    };
    if let Some(sweeps) = tuning.search_gibbs_sweeps {
        sampler.gibbs_sweeps = sweeps;
    }

    let mut cfg = SearchConfig {
        trigger,
        sampler,
        force_trigger: tuning.search_force,
        horizon_decisions,
        budget_ms: search_budget_ms,
        ..SearchConfig::default()
    };
    if let Some(k) = tuning.search_top_k {
        cfg.top_k_candidates = k.max(2);
    }
    if let Some(blend) = tuning.search_prior_blend {
        cfg.prior_utility_blend = blend.max(0.0);
    }
    Some(cfg)
}

/// Incremental live `mjai` game session shared by `janri bot` (`stdio` / `TCP`) and `janri riichi-dev`.
#[derive(Clone, Debug)]
pub struct LiveMjaiSession {
    pub hero_seat: u8,
    pub rules: RulesetConfig,
    pub rank_weights: RankWeights,
    pub gating: InferenceGatingConfig,
    pub search_cfg: Option<SearchConfig>,
    pub tracked_scores: [i32; 4],
    pub table_history: [janri_core::SeatGameHistory; 4],
    pub kyoku: Option<KyokuState>,
    pub player_names: Vec<String>,
    /// Tracks whether `decide_response` has already answered the current actionable phase prompt,
    /// preventing duplicate emissions when non-actionable notifications (`reach_accepted`, `dora`)
    /// arrive in line-by-line `stdio` mode while still supporting batched `riichi.dev` observations.
    responded_current_prompt: Cell<bool>,
    /// Tracks whether Hero just emitted `MjaiEvent::Reach` and is awaiting either the server's
    /// echoed `reach` event or a direct follow-up discard prompt (`none` or empty-events `request_action`).
    pending_hero_reach_echo: Cell<bool>,
}

impl LiveMjaiSession {
    pub fn new(
        hero_seat: u8,
        rules: RulesetConfig,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
        search_cfg: Option<SearchConfig>,
    ) -> Self {
        Self {
            hero_seat,
            rules,
            rank_weights,
            gating,
            search_cfg,
            tracked_scores: [rules.start_score; 4],
            table_history: [janri_core::SeatGameHistory::default(); 4],
            kyoku: None,
            player_names: Vec::new(),
            responded_current_prompt: Cell::new(false),
            pending_hero_reach_echo: Cell::new(false),
        }
    }

    /// Reset table state at `start_game`.
    pub fn reset_game(
        &mut self,
        hero_seat: Option<u8>,
        names: Vec<String>,
        rank_weights_override: Option<RankWeights>,
    ) -> Result<()> {
        if let Some(seat) = hero_seat {
            if seat >= 4 {
                bail!("invalid hero seat id {seat} in start_game (expected 0..=3)");
            }
            self.hero_seat = seat;
        }
        if let Some(rw) = rank_weights_override {
            self.rank_weights = rw;
            self.rules.rank_weights = rw;
        }
        if !names.is_empty() {
            self.player_names = names;
        }
        self.tracked_scores = [self.rules.start_score; 4];
        self.table_history = [janri_core::SeatGameHistory::default(); 4];
        self.kyoku = None;
        self.responded_current_prompt.set(false);
        self.pending_hero_reach_echo.set(false);
        Ok(())
    }

    /// Clear the per-prompt response latch (used when an explicit `request_action` frame arrives).
    pub fn clear_prompt_latch(&self) {
        self.responded_current_prompt.set(false);
    }

    /// If Hero previously emitted `MjaiEvent::Reach` and the coordinator immediately prompts for the
    /// riichi declaration discard without echoing `{"type":"reach"}` back first, advance `KyokuState`
    /// into `DecisionPhase::ReachDiscard { actor: hero_seat }`.
    pub fn materialize_pending_reach_if_needed(&mut self) {
        if !self.pending_hero_reach_echo.get() {
            return;
        }
        self.pending_hero_reach_echo.set(false);
        if let Some(ks) = self.kyoku.as_mut()
            && ks.phase
                == (DecisionPhase::SelfTurn {
                    actor: self.hero_seat,
                })
        {
            let _ = ks.apply_action(self.hero_seat, Action::REACH);
            self.responded_current_prompt.set(false);
        }
    }

    /// Advance the live session state on an incoming [`MjaiEvent`].
    pub fn ingest_event(&mut self, ev: &MjaiEvent) -> Result<()> {
        match ev {
            MjaiEvent::StartGame { id, names, .. } => {
                self.reset_game(*id, names.clone(), None)?;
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
                if let Some(prev) = self.kyoku.as_mut() {
                    prev.record_completed_into_history(&mut self.table_history);
                }
                let mut ks = KyokuState::from_start_kyoku_mjai(
                    self.rules,
                    bakaze,
                    *kyoku,
                    *honba,
                    *kyotaku,
                    *oya,
                    dora_marker,
                    *scores,
                    self.tracked_scores,
                    tehais,
                )?;
                ks.table_history = self.table_history;
                self.tracked_scores = ks.scores;
                self.kyoku = Some(ks);
                self.responded_current_prompt.set(false);
                self.pending_hero_reach_echo.set(false);
            }
            MjaiEvent::Reach { actor } => {
                if *actor == self.hero_seat {
                    self.pending_hero_reach_echo.set(false);
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
                self.responded_current_prompt.set(false);
            }
            MjaiEvent::Tsumo { .. }
            | MjaiEvent::Dahai { .. }
            | MjaiEvent::Chi { .. }
            | MjaiEvent::Pon { .. }
            | MjaiEvent::Daiminkan { .. }
            | MjaiEvent::Ankan { .. }
            | MjaiEvent::Kakan { .. } => {
                self.pending_hero_reach_echo.set(false);
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
                self.responded_current_prompt.set(false);
            }
            MjaiEvent::ReachAccepted { scores, deltas, .. }
            | MjaiEvent::Hora { scores, deltas, .. }
            | MjaiEvent::Ryukyoku { scores, deltas, .. } => {
                if matches!(ev, MjaiEvent::Hora { .. } | MjaiEvent::Ryukyoku { .. }) {
                    self.pending_hero_reach_echo.set(false);
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                } else if let Some(sc) = scores {
                    self.tracked_scores = *sc;
                } else if let Some(d) = deltas {
                    for (dst, &dv) in self.tracked_scores.iter_mut().zip(d.iter()) {
                        *dst += dv;
                    }
                }
            }
            MjaiEvent::None => {
                if self.pending_hero_reach_echo.get() {
                    self.materialize_pending_reach_if_needed();
                } else if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                }
            }
            MjaiEvent::Dora { .. } | MjaiEvent::EndKyoku => {
                if matches!(ev, MjaiEvent::EndKyoku) {
                    self.pending_hero_reach_echo.set(false);
                }
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    if matches!(ev, MjaiEvent::EndKyoku) {
                        ks.record_completed_into_history(&mut self.table_history);
                    }
                }
            }
            MjaiEvent::EndGame => {
                if let Some(ks) = self.kyoku.as_mut() {
                    ks.apply_live_mjai_event(ev)?;
                    self.tracked_scores = ks.scores;
                    ks.record_completed_into_history(&mut self.table_history);
                }
                self.kyoku = None;
                self.responded_current_prompt.set(false);
                self.pending_hero_reach_echo.set(false);
            }
        }
        Ok(())
    }

    /// True iff `hero_seat` currently holds an actionable turn or open claim window.
    fn is_hero_actionable(&self, ks: &KyokuState) -> bool {
        if self.hero_seat >= 4 || self.responded_current_prompt.get() {
            return false;
        }
        let hero_player = &ks.players[self.hero_seat as usize];
        if hero_player.unknown_tiles > 0 {
            return false;
        }
        match ks.phase {
            DecisionPhase::SelfTurn { actor } if actor == self.hero_seat => {
                // In stream mode (`wall == None`), `KyokuState` enters `SelfTurn { actor }` after
                // `StartKyoku`, a passed `Dahai`, or `Ankan/Kakan/Daiminkan` while waiting for the
                // server's `Tsumo` event. Hero has drawn their 14th (or post-meld `3k + 2`) tile
                // iff `hand.total_tiles() % 3 == 2`!
                hero_player.hand.total_tiles() % 3 == 2
            }
            DecisionPhase::ReachDiscard { actor }
            | DecisionPhase::MeldDiscard { actor }
            | DecisionPhase::KanSelect { actor } => actor == self.hero_seat,
            DecisionPhase::Claim { discarder, .. } => {
                discarder != self.hero_seat && ks.claim_responses[self.hero_seat as usize].is_none()
            }
            _ => false,
        }
    }

    /// Decide the outgoing [`MjaiEvent`] response for `hero_seat` along with the root [`InferenceOutput`]
    /// (if neural evaluation ran).
    pub fn decide_response_with_output(
        &self,
        engine: &InferenceEngine,
    ) -> Result<(MjaiEvent, Option<InferenceOutput>)> {
        let Some(ks) = &self.kyoku else {
            return Ok((MjaiEvent::None, None));
        };
        if !self.is_hero_actionable(ks) {
            return Ok((MjaiEvent::None, None));
        }

        let legal = ks.legal_actions(self.hero_seat);
        if legal.is_empty() {
            return Ok((MjaiEvent::None, None));
        }

        self.responded_current_prompt.set(true);

        let (chosen, base_out) = self.select_action_on_state(engine, ks, legal);

        // Two-step `KanSelect` micro-state resolution:
        // When `Action::KAN` is chosen on a self turn with >= 2 distinct Ankan/Kakan candidates,
        // immediately transition a cloned `KyokuState` into `DecisionPhase::KanSelect { actor: hero_seat }`
        // (`at_kan_select == true`, routing through dedicated `kan_select_head`) to pick the exact quad tile
        // and emit a single protocol-compliant `ankan` or `kakan` `MjaiEvent`!
        let mut resolved_kan_tile: Option<Tile34> = None;
        if chosen == Action::KAN
            && !matches!(ks.phase, DecisionPhase::Claim { .. })
            && ks.kan_candidates_mask(self.hero_seat).count_ones() >= 2
        {
            let mut ks2 = ks.clone();
            if ks2.apply_action(self.hero_seat, Action::KAN) {
                let legal2 = ks2.legal_actions(self.hero_seat);
                if !legal2.is_empty() {
                    let (kan_act, _) = self.select_action_on_state(engine, &ks2, legal2);
                    resolved_kan_tile = kan_act.as_kan_tile();
                }
            }
        }

        let response = action_to_mjai_response(ks, self.hero_seat, chosen, resolved_kan_tile);
        if matches!(response, MjaiEvent::Reach { actor } if actor == self.hero_seat) {
            self.pending_hero_reach_echo.set(true);
        }
        Ok((response, Some(base_out)))
    }

    /// Decide the outgoing [`MjaiEvent`] response for `hero_seat`.
    pub fn decide_response(&self, engine: &InferenceEngine) -> Result<MjaiEvent> {
        let (ev, _) = self.decide_response_with_output(engine)?;
        Ok(ev)
    }

    /// Evaluate `engine` on `ks` for `hero_seat` even over a custom [`LegalActionMask`]
    /// (used by `riichi.dev` fallback scoring when `possible_actions` diverges from local state).
    pub fn evaluate_custom_mask(
        &self,
        engine: &InferenceEngine,
        mask: LegalActionMask,
    ) -> Option<InferenceOutput> {
        let ks = self.kyoku.as_ref()?;
        if self.hero_seat >= 4 || mask.is_empty() {
            return None;
        }
        let pub_obs = PublicObs::encode(ks, self.hero_seat);
        Some(engine.forward_single(&pub_obs, None, mask, self.rank_weights, self.gating))
    }

    /// Evaluate `engine` in `DecisionPhase::KanSelect` (`at_kan_select == true`, routing `0..=33`
    /// through `kan_select_head`) over `mask` for multi-kan fallback disambiguation.
    pub fn evaluate_kan_select_mask(
        &self,
        engine: &InferenceEngine,
        mask: LegalActionMask,
    ) -> Option<InferenceOutput> {
        let mut ks2 = self.kyoku.as_ref()?.clone();
        if self.hero_seat >= 4 || mask.is_empty() {
            return None;
        }
        ks2.phase = DecisionPhase::KanSelect {
            actor: self.hero_seat,
        };
        let pub_obs = PublicObs::encode(&ks2, self.hero_seat);
        Some(engine.forward_single(&pub_obs, None, mask, self.rank_weights, self.gating))
    }

    fn select_action_on_state(
        &self,
        engine: &InferenceEngine,
        ks: &KyokuState,
        legal: LegalActionMask,
    ) -> (Action, InferenceOutput) {
        if let Some(ref scfg) = self.search_cfg {
            let res = PosteriorSearchEngine::search_or_greedy(
                engine,
                ks,
                self.hero_seat,
                self.rank_weights,
                self.gating,
                scfg,
            );
            (res.chosen_action, res.base_output)
        } else {
            let pub_obs = PublicObs::encode(ks, self.hero_seat);
            let out = engine.forward_single(&pub_obs, None, legal, self.rank_weights, self.gating);
            let act = out.greedy_action(legal);
            (act, out)
        }
    }
}

/// Process a single newline-delimited `mjai` / `mjsonp` JSON line and serialize the single-line JSON response.
pub fn handle_mjai_json_line(
    session: &mut LiveMjaiSession,
    engine: &InferenceEngine,
    line: &str,
    bot_name: &str,
    room: &str,
) -> Result<Option<String>> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }

    let raw_val: Value =
        serde_json::from_str(trimmed).with_context(|| format!("invalid mjai JSON: {trimmed}"))?;
    let msg_type = raw_val
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();

    // Support `mjsonp` initial handshake (`{"type":"hello","protocol":"mjsonp",...}`).
    if msg_type == "hello" {
        let resp = if raw_val.get("protocol").and_then(Value::as_str) == Some("mjsonp") {
            json!({
                "type": "join",
                "name": bot_name,
                "room": room,
            })
        } else {
            json!({ "type": "none" })
        };
        return Ok(Some(serde_json::to_string(&resp)?));
    }

    if msg_type == "error" {
        eprintln!("[janri-bot] server notification: {trimmed}");
        return Ok(Some(r#"{"type":"none"}"#.to_string()));
    }

    if !is_known_mjai_event_type(msg_type) {
        eprintln!("[janri-bot] ignoring unknown extension event type '{msg_type}'");
        return Ok(Some(r#"{"type":"none"}"#.to_string()));
    }

    let ev: MjaiEvent = serde_json::from_value(raw_val)
        .with_context(|| format!("unsupported mjai event payload: {trimmed}"))?;
    session.ingest_event(&ev)?;
    let resp_ev = session.decide_response(engine)?;
    Ok(Some(serde_json::to_string(&resp_ev)?))
}

/// True iff `kind` is one of the 17 standard `mjai` game event types.
pub fn is_known_mjai_event_type(kind: &str) -> bool {
    matches!(
        kind,
        "start_game"
            | "start_kyoku"
            | "tsumo"
            | "dahai"
            | "reach"
            | "reach_accepted"
            | "pon"
            | "chi"
            | "daiminkan"
            | "ankan"
            | "kakan"
            | "dora"
            | "hora"
            | "ryukyoku"
            | "end_kyoku"
            | "end_game"
            | "none"
    )
}

/// Drive a bidirectional line-delimited `mjai` stream (`stdin/stdout` or `TcpStream`) until EOF or `end_game`.
pub fn serve_mjai_stream<R: BufRead, W: Write>(
    mut reader: R,
    mut writer: W,
    session: &mut LiveMjaiSession,
    engine: &InferenceEngine,
    bot_name: &str,
    room: &str,
) -> Result<usize> {
    const MAX_MJAI_LINE_BYTES: usize = 1024 * 1024;
    let mut lines_processed = 0usize;
    let mut line = String::with_capacity(4096);
    loop {
        line.clear();
        let n = (&mut reader)
            .take((MAX_MJAI_LINE_BYTES + 1) as u64)
            .read_line(&mut line)
            .context("failed reading from mjai input stream")?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_MJAI_LINE_BYTES && !line.ends_with('\n') {
            bail!("incoming mjai JSONL line exceeded 1 MiB safety limit");
        }
        if let Some(resp_json) = handle_mjai_json_line(session, engine, &line, bot_name, room)? {
            writeln!(writer, "{resp_json}").context("failed writing to mjai output stream")?;
            writer
                .flush()
                .context("failed flushing mjai output stream")?;
            lines_processed += 1;
        }
    }
    Ok(lines_processed)
}

/// Runtime options for `janri bot`.
#[derive(Clone, Debug)]
pub struct BotRunOptions {
    pub initial_seat: u8,
    pub rules: RulesetConfig,
    pub gating: InferenceGatingConfig,
    pub search_cfg: Option<SearchConfig>,
    pub bot_name: String,
    pub room: String,
    pub transport: BotTransport,
}

/// Transport mode for `janri bot`.
#[derive(Clone, Debug)]
pub enum BotTransport {
    Stdio,
    TcpConnect(String),
    TcpListen(String),
}

/// Execute `janri bot` over `--stdio`, `--tcp <HOST:PORT>`, or `--tcp-listen <HOST:PORT>`.
pub fn run_bot(engine: Arc<InferenceEngine>, opts: BotRunOptions) -> Result<()> {
    match opts.transport {
        BotTransport::Stdio => {
            let stdin = std::io::stdin();
            let stdout = std::io::stdout();
            let reader = BufReader::new(stdin.lock());
            let writer = BufWriter::new(stdout.lock());
            let mut session = LiveMjaiSession::new(
                opts.initial_seat,
                opts.rules,
                opts.rules.rank_weights,
                opts.gating,
                opts.search_cfg,
            );
            serve_mjai_stream(
                reader,
                writer,
                &mut session,
                &engine,
                &opts.bot_name,
                &opts.room,
            )?;
            Ok(())
        }
        BotTransport::TcpConnect(ref addr) => {
            eprintln!("[janri-bot] connecting to mjai TCP server at {addr}...");
            let stream = TcpStream::connect(addr)
                .with_context(|| format!("failed to connect to mjai TCP host {addr}"))?;
            let _ = stream.set_nodelay(true);
            let reader = BufReader::new(
                stream
                    .try_clone()
                    .context("failed to clone mjai TcpStream")?,
            );
            let writer = BufWriter::new(stream);
            let mut session = LiveMjaiSession::new(
                opts.initial_seat,
                opts.rules,
                opts.rules.rank_weights,
                opts.gating,
                opts.search_cfg,
            );
            serve_mjai_stream(
                reader,
                writer,
                &mut session,
                &engine,
                &opts.bot_name,
                &opts.room,
            )?;
            Ok(())
        }
        BotTransport::TcpListen(ref bind_addr) => {
            let listener = TcpListener::bind(bind_addr)
                .with_context(|| format!("failed to bind mjai TCP listener on {bind_addr}"))?;
            eprintln!("[janri-bot] listening for mjai TCP connections on {bind_addr}...");
            for incoming in listener.incoming() {
                match incoming {
                    Ok(stream) => {
                        let peer = stream.peer_addr().ok();
                        let _ = stream.set_nodelay(true);
                        let eng = Arc::clone(&engine);
                        let conn_opts = opts.clone();
                        let _ = thread::Builder::new()
                            .name("janri-tcp-bot".to_string())
                            .stack_size(16 * 1024 * 1024)
                            .spawn(move || {
                                eprintln!("[janri-bot] accepted mjai session from {peer:?}");
                                let Ok(read_half) = stream.try_clone() else {
                                    return;
                                };
                                let reader = BufReader::new(read_half);
                                let writer = BufWriter::new(stream);
                                let mut session = LiveMjaiSession::new(
                                    conn_opts.initial_seat,
                                    conn_opts.rules,
                                    conn_opts.rules.rank_weights,
                                    conn_opts.gating,
                                    conn_opts.search_cfg,
                                );
                                if let Err(err) = serve_mjai_stream(
                                    reader,
                                    writer,
                                    &mut session,
                                    &eng,
                                    &conn_opts.bot_name,
                                    &conn_opts.room,
                                ) {
                                    eprintln!(
                                        "[janri-bot] session {peer:?} ended with error: {err:#}"
                                    );
                                } else {
                                    eprintln!("[janri-bot] session {peer:?} completed cleanly");
                                }
                            });
                    }
                    Err(err) => {
                        eprintln!("[janri-bot] TCP accept error: {err}");
                    }
                }
            }
            Ok(())
        }
    }
}
