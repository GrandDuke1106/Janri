//! Pure-memory Riichi Mahjong `KyokuState` and `GameState` engine.

use crate::action::{Action, DecisionPhase, LegalActionMask};
use crate::furiten::FuritenState;
use crate::meld::{
    can_chi, can_pon, chi_partners, kuikae_forbidden_mask, make_meld, make_open_meld,
};
use crate::ruleset::{MultiRonPolicy, RulesetConfig};
use crate::wall::Wall;
use janri_shanten::{
    AgariContext, AgariScore, HandCounts, MeldInfo, MeldKind, PaoLiability, ResolvedMentsu, Tile34,
    WinningInterpretation, compute_shanten_for_players, enumerate_winning_interpretations,
    kokushi_shanten, score_agari, settle_hora_deltas_for_table, tenpai_discards_mask_for_players,
    tenpai_waits_mask, tenpai_waits_mask_for_players,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

/// 8-aligned capacity for per-kyoku public atomic events (`<= 115` physical upper bound even with 4 kans & multi-meld haitei).
pub const MAX_PUBLIC_EVENTS: usize = 128;

/// Number of distinct public atomic event kinds (`0..14`).
pub const NUM_PUBLIC_EVENT_KINDS: usize = 14;

/// Discrete public atomic event type recorded in [`KyokuState::events`].
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PublicEventKind {
    DoraReveal = 0,
    Tedashi = 1,
    Tsumogiri = 2,
    RiichiTedashi = 3,
    RiichiTsumogiri = 4,
    ChiLow = 5,
    ChiMid = 6,
    ChiHigh = 7,
    PonFromShimo = 8,
    PonFromToimen = 9,
    PonFromKami = 10,
    Daiminkan = 11,
    Kakan = 12,
    Ankan = 13,
}

/// 4-byte packed public atomic event token:
/// - `bits 0..2`: `actor` (`0..4`, or egocentric `rel_actor` after [`Self::relative_to`])
/// - `bits 2..6`: [`PublicEventKind`] (`0..14`)
/// - `bits 6..12`: `Tile34` index (`0..34`)
/// - `bit 12`: `is_aka` (`0` or `1`)
/// - `bits 13..20`: `turn_idx` (`0..127`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicAtomicEvent(pub u32);

impl PublicAtomicEvent {
    #[inline]
    pub const fn new(
        actor: u8,
        kind: PublicEventKind,
        tile: Tile34,
        is_aka: bool,
        turn_idx: u8,
    ) -> Self {
        let a = (actor & 0x3) as u32;
        let k = ((kind as u8) & 0xF) as u32;
        let t = (tile.0 & 0x3F) as u32;
        let aka = if is_aka { 1u32 } else { 0u32 };
        let trn = (if turn_idx > 127 { 127 } else { turn_idx }) as u32;
        Self(a | (k << 2) | (t << 6) | (aka << 12) | (trn << 13))
    }

    #[inline]
    pub const fn actor(self) -> u8 {
        (self.0 & 0x3) as u8
    }

    #[inline]
    pub const fn kind_id(self) -> u8 {
        ((self.0 >> 2) & 0xF) as u8
    }

    #[inline]
    pub const fn tile_idx(self) -> usize {
        ((self.0 >> 6) & 0x3F) as usize
    }

    #[inline]
    pub const fn is_aka(self) -> bool {
        ((self.0 >> 12) & 0x1) != 0
    }

    #[inline]
    pub const fn turn_idx(self) -> u8 {
        ((self.0 >> 13) & 0x7F) as u8
    }

    /// Rotate `actor` into `hero_seat`'s egocentric frame (`0=Self, 1=Shimocha, 2=Toimen, 3=Kamicha`).
    #[inline]
    pub const fn relative_to(self, hero_seat: u8) -> u32 {
        let rel = ((self.actor() + 4 - (hero_seat & 0x3)) & 0x3) as u32;
        (self.0 & !0x3) | rel
    }

    #[inline]
    pub const fn with_aka(self, is_aka: bool) -> Self {
        if is_aka {
            Self(self.0 | (1u32 << 12))
        } else {
            Self(self.0 & !(1u32 << 12))
        }
    }
}

/// Cumulative public style statistics of a player across already-completed kyokus in the same game.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeatGameHistory {
    pub rounds_played: u16,
    pub call_rounds: u16,
    pub riichi_rounds: u16,
    pub win_rounds: u16,
    pub deal_in_rounds: u16,
    #[serde(default)]
    pub early_riichi_rounds: u16,
    #[serde(default)]
    pub v3_rounds: u16,
    #[serde(default)]
    pub vs_riichi_push_discards: u32,
    #[serde(default)]
    pub vs_riichi_total_discards: u32,
    #[serde(default)]
    pub tsumogiri_discards: u32,
    #[serde(default)]
    pub total_discards: u32,
    #[serde(default)]
    pub win_points_div100_sum: u32,
    #[serde(default)]
    pub v3_win_rounds: u16,
}

/// Single discard record in a player's river (`kawa`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscardRecord {
    pub tile: Tile34,
    pub is_aka: bool,
    pub tsumogiri: bool,
    pub is_riichi_declare: bool,
    pub was_called: bool,
    pub turn_idx: u8,
    pub meld_count_at_discard: u8,
}

/// Abortive or exhaustive draw reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrawReason {
    Exhaustive,
    NagashiMangan,
    KyushuKyuhai,
    SuufonRenda,
    SuuchaRiichi,
    Suukantsu,
    Sanchahou,
}

impl DrawReason {
    #[inline]
    pub const fn is_abortive(self) -> bool {
        !matches!(self, Self::Exhaustive | Self::NagashiMangan)
    }
}

pub type HoraRecord = (u8, u8, AgariScore, [i32; 4]);

/// Terminal outcome of a single kyoku.
#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum KyokuOutcome {
    Hora {
        /// `(winner_seat, target_seat, AgariScore, per_hora_deltas)` in turn-priority order.
        wins: SmallVec<[HoraRecord; 3]>,
        total_deltas: [i32; 4],
    },
    Ryukyoku {
        reason: DrawReason,
        tenpai: [bool; 4],
        deltas: [i32; 4],
    },
}

/// Per-player state within a kyoku.
#[derive(Clone, Debug, Default)]
pub struct PlayerState {
    pub hand: HandCounts,
    /// Number of opaque `"?"` hidden tiles (always `0` in self-play & omniscient replay; `>0` for opponents in live bot mode).
    pub unknown_tiles: u8,
    pub melds: SmallVec<[MeldInfo; 4]>,
    pub discards: SmallVec<[DiscardRecord; 24]>,
    pub furiten: FuritenState,
    pub reach_declared: bool,
    pub is_riichi: bool,
    pub is_double_riichi: bool,
    pub is_ippatsu: bool,
    pub has_discarded: bool,
    pub any_discard_called: bool,
    pub last_drawn: Option<(Tile34, bool)>,
    pub pao_daisangen: Option<u8>,
    pub pao_daisuushii: Option<u8>,
    pub pao_suukantsu: Option<u8>,
    pub pao_rinshan: Option<u8>,
    /// Number of extracted North (`4z` Kita) tiles in 3-player Sanma (`0` in 4-player Riichi, `0..=4` in Sanma).
    pub kita_count: u8,
    /// `global_turn_counter` timestamps of each extracted North (`Kita`), used for exact post-Riichi genbutsu & `since_discard`.
    pub kita_turns: SmallVec<[u8; 4]>,
}

impl PlayerState {
    #[inline]
    pub fn is_menzen(&self) -> bool {
        self.melds.iter().all(|m| !m.kind.is_open())
    }

    #[inline]
    pub fn total_aka_with(&self, extra_aka: bool) -> u8 {
        let meld_aka: u8 = self.melds.iter().map(|m| m.aka_count).sum();
        self.hand.aka_count() + meld_aka + (extra_aka as u8)
    }

    #[inline]
    pub fn distinct_yaochuu_in_hand(&self) -> u8 {
        Tile34::YAOCHUU_INDICES
            .iter()
            .filter(|&&idx| self.hand.counts[idx as usize] > 0)
            .count() as u8
    }

    #[inline]
    pub fn current_waits_mask(&self) -> u64 {
        if self.unknown_tiles > 0 {
            return 0;
        }
        tenpai_waits_mask(&self.hand.counts, self.melds.len())
    }

    #[inline]
    pub fn current_waits_mask_for_players(&self, num_players: u8) -> u64 {
        if self.unknown_tiles > 0 {
            return 0;
        }
        tenpai_waits_mask_for_players(&self.hand.counts, self.melds.len(), num_players)
    }
}

/// Active state of a single Kyoku (hand).
#[derive(Clone, Debug)]
pub struct KyokuState {
    pub rules: RulesetConfig,
    /// `0=E, 1=S, 2=W, 3=N`.
    pub round_wind: u8,
    /// `0..4` (`kyoku 1..=4` -> `0..=3`, equals `oya`).
    pub kyoku_idx: u8,
    pub honba: u8,
    pub kyotaku: u8,
    /// Immutable start-of-kyoku `kyotaku` (before any mid-kyoku Riichi sticks), keeping `table_obs` unbiased.
    pub start_kyotaku: u8,
    pub oya: u8,
    pub scores: [i32; 4],
    /// Immutable start-of-kyoku `scores` (before any mid-kyoku `-1000` Riichi sticks), keeping `table_obs` unbiased.
    pub start_scores: [i32; 4],
    pub players: [PlayerState; 4],
    pub dora_indicators: SmallVec<[Tile34; 5]>,
    /// 3-bit physical red-five indicator mask (`bit 0 = 5mr, bit 1 = 5pr, bit 2 = 5sr`) for exact 136-card conservation.
    pub dora_indicator_aka_mask: u8,
    pub live_remaining: u8,
    pub phase: DecisionPhase,
    pub any_call_or_kan: bool,
    pub is_rinshan_turn: bool,
    pub kuikae_forbidden: u64,
    pub total_kans: u8,
    pub kan_owners_mask: u8,
    pub pending_kan_dora: u8,
    pub pending_reach_actor: Option<u8>,
    pub global_turn_counter: u8,
    /// Pending claim intents collected during simultaneous `DecisionPhase::Claim`.
    pub claim_responses: [Option<Action>; 4],
    pub outcome: Option<KyokuOutcome>,
    /// Compact public atomic event sequence for `Janri v2` causal event attention (`<= 128` events).
    pub events: [PublicAtomicEvent; MAX_PUBLIC_EVENTS],
    pub event_len: u8,
    /// Public style statistics of the 4 seats accumulated strictly over prior finished kyokus of this game.
    pub table_history: [SeatGameHistory; 4],
    pub(crate) stream_won_mask: u8,
    pub(crate) stream_dealt_in_mask: u8,
    pub(crate) stream_win_points_div100: [u32; 4],
    pub(crate) history_recorded: bool,
    /// Private physical wall (present in self-play/search; `None` when driven by external `mjai` stream).
    wall: Option<Wall>,
}

impl KyokuState {
    /// Initialize a self-play kyoku from a `Wall` and automatically draw the dealer's 14th tile.
    pub fn new_with_wall(
        rules: RulesetConfig,
        round_wind: u8,
        kyoku_idx: u8,
        honba: u8,
        kyotaku: u8,
        scores: [i32; 4],
        mut wall: Wall,
    ) -> Self {
        let p_cnt = rules.active_players();
        let oya = kyoku_idx % (p_cnt as u8);
        let init_hands = wall.initial_hands();
        let mut players: [PlayerState; 4] = Default::default();
        for seat in 0..p_cnt {
            for &card in &init_hands[seat] {
                players[seat]
                    .hand
                    .add(card.tile34(), rules.card_is_aka(card));
            }
        }
        let init_ind = wall.initial_dora_indicator();
        let init_ind_aka = rules.card_is_aka(init_ind);
        let mut dora_indicators = SmallVec::new();
        dora_indicators.push(init_ind.tile34());
        let mut dora_indicator_aka_mask = 0u8;
        if init_ind_aka && let Some(slot) = init_ind.tile34().aka_slot() {
            dora_indicator_aka_mask |= 1u8 << slot;
        }

        let first_draw = wall
            .draw_live()
            .expect("initial wall has live tiles (70 in 4P / 55 in 3P)");
        let first_draw_aka = rules.card_is_aka(first_draw);
        let live_rem = wall.live_remaining();
        players[oya as usize]
            .hand
            .add(first_draw.tile34(), first_draw_aka);
        players[oya as usize].last_drawn = Some((first_draw.tile34(), first_draw_aka));

        let mut events = [PublicAtomicEvent::default(); MAX_PUBLIC_EVENTS];
        events[0] = PublicAtomicEvent::new(
            oya,
            PublicEventKind::DoraReveal,
            init_ind.tile34(),
            init_ind_aka,
            0,
        );

        Self {
            rules,
            round_wind,
            kyoku_idx,
            honba,
            kyotaku,
            start_kyotaku: kyotaku,
            oya,
            scores,
            start_scores: scores,
            players,
            dora_indicators,
            dora_indicator_aka_mask,
            live_remaining: live_rem,
            phase: DecisionPhase::SelfTurn { actor: oya },
            any_call_or_kan: false,
            is_rinshan_turn: false,
            kuikae_forbidden: 0,
            total_kans: 0,
            kan_owners_mask: 0,
            pending_kan_dora: 0,
            pending_reach_actor: None,
            global_turn_counter: 0,
            claim_responses: [None; 4],
            outcome: None,
            events,
            event_len: 1,
            table_history: [SeatGameHistory::default(); 4],
            stream_won_mask: 0,
            stream_dealt_in_mask: 0,
            stream_win_points_div100: [0; 4],
            history_recorded: false,
            wall: Some(wall),
        }
    }

    /// Initialize a stream-driven kyoku (waiting for dealer's first `on_external_tsumo`), used for `mjai` Bot & Replay.
    #[allow(clippy::too_many_arguments)]
    pub fn new_from_stream(
        rules: RulesetConfig,
        round_wind: u8,
        kyoku_idx: u8,
        honba: u8,
        kyotaku: u8,
        oya: u8,
        scores: [i32; 4],
        dora_marker: Tile34,
        hands: [PlayerState; 4],
    ) -> Self {
        let mut dora_indicators = SmallVec::new();
        dora_indicators.push(dora_marker);
        let mut events = [PublicAtomicEvent::default(); MAX_PUBLIC_EVENTS];
        events[0] = PublicAtomicEvent::new(oya, PublicEventKind::DoraReveal, dora_marker, false, 0);
        Self {
            rules,
            round_wind,
            kyoku_idx,
            honba,
            kyotaku,
            start_kyotaku: kyotaku,
            oya,
            scores,
            start_scores: scores,
            players: hands,
            dora_indicators,
            dora_indicator_aka_mask: 0,
            live_remaining: if rules.is_sanma() { 55 } else { 70 },
            phase: DecisionPhase::SelfTurn { actor: oya },
            any_call_or_kan: false,
            is_rinshan_turn: false,
            kuikae_forbidden: 0,
            total_kans: 0,
            kan_owners_mask: 0,
            pending_kan_dora: 0,
            pending_reach_actor: None,
            global_turn_counter: 0,
            claim_responses: [None; 4],
            outcome: None,
            events,
            event_len: 1,
            table_history: [SeatGameHistory::default(); 4],
            stream_won_mask: 0,
            stream_dealt_in_mask: 0,
            stream_win_points_div100: [0; 4],
            history_recorded: false,
            wall: None,
        }
    }

    /// Write-only injection of sampled opponent hands and a consistent unseen `Wall` onto a cloned
    /// `KyokuState` for inference-time posterior search (`janri-search`).
    /// Deliberately provides no getter for `wall`, preserving compile-time non-spoiler guarantees.
    pub fn install_sampled_wall_for_search(
        &mut self,
        observer_seat: u8,
        sampled_hands: [HandCounts; 4],
        sampled_wall: Wall,
    ) {
        for (seat, hand) in sampled_hands.into_iter().enumerate() {
            if seat != observer_seat as usize {
                self.players[seat].hand = hand;
                self.players[seat].unknown_tiles = 0;
                self.players[seat].last_drawn = None;
            }
        }
        self.live_remaining = sampled_wall.live_remaining();
        self.wall = Some(sampled_wall);
    }

    /// Attach a sampled consistent `Wall` to a partial-information `KyokuState` for `janri-search` blind rollouts.
    pub fn attach_search_wall(&mut self, wall: Wall) {
        self.wall = Some(wall);
    }

    /// Append a public atomic event to the 128-slot ring/capped buffer.
    #[inline]
    pub fn push_public_event(
        &mut self,
        actor: u8,
        kind: PublicEventKind,
        tile: Tile34,
        is_aka: bool,
    ) {
        let idx = self.event_len as usize;
        if idx < MAX_PUBLIC_EVENTS {
            self.events[idx] =
                PublicAtomicEvent::new(actor, kind, tile, is_aka, self.global_turn_counter);
            self.event_len += 1;
        }
    }

    /// Reveal a new Kan-Dora indicator (capped at official 5 indicators), updating `dora_indicators`, `dora_indicator_aka_mask`, and `events`.
    #[inline]
    pub fn push_revealed_dora(&mut self, tile: Tile34, is_aka: bool) {
        if self.dora_indicators.len() >= 5 {
            return;
        }
        self.dora_indicators.push(tile);
        self.record_dora_indicator_aka(tile, is_aka);
        self.push_public_event(self.oya, PublicEventKind::DoraReveal, tile, is_aka);
    }

    /// Record physical red-five status of a revealed dora indicator (`5mr`, `5pr`, or `5sr`).
    #[inline]
    pub fn record_dora_indicator_aka(&mut self, tile: Tile34, is_aka: bool) {
        if is_aka && let Some(slot) = tile.aka_slot() {
            self.dora_indicator_aka_mask |= 1u8 << slot;
            // Sync initial DoraReveal event's `is_aka` bit when called right after `new_from_stream`.
            for i in (0..self.event_len as usize).rev() {
                let ev = self.events[i];
                if ev.kind_id() == PublicEventKind::DoraReveal as u8
                    && ev.tile_idx() == tile.index()
                {
                    self.events[i] = ev.with_aka(true);
                    break;
                }
            }
        }
    }

    /// Idempotently accumulate this finished kyoku's public action/outcome statistics into `history`.
    pub fn record_completed_into_history(&mut self, history: &mut [SeatGameHistory; 4]) {
        if self.history_recorded {
            return;
        }
        if self.outcome.is_none()
            && self.phase != DecisionPhase::Finished
            && self.global_turn_counter == 0
        {
            return;
        }
        self.history_recorded = true;

        let p_cnt = self.rules.active_players();
        let mut won_mask = self.stream_won_mask;
        let mut dealt_in_mask = self.stream_dealt_in_mask;
        let mut win_pts_div100 = self.stream_win_points_div100;
        if let Some(KyokuOutcome::Hora { ref wins, .. }) = self.outcome {
            win_pts_div100 = [0; 4];
            for &(w, t, ref agari, _) in wins {
                if w < 4 {
                    won_mask |= 1u8 << w;
                    win_pts_div100[w as usize] = win_pts_div100[w as usize]
                        .saturating_add((agari.hand_points.max(0) / 100) as u32);
                }
                if w != t && t < 4 {
                    dealt_in_mask |= 1u8 << t;
                }
            }
        }

        // Collect per-seat riichi declaration turn_idx for exact chronological vs-riichi push accounting.
        let mut riichi_turn = [None::<u8>; 4];
        for s in 0..p_cnt {
            riichi_turn[s] = self.players[s]
                .discards
                .iter()
                .find(|d| d.is_riichi_declare)
                .map(|d| d.turn_idx);
        }

        for (s, h) in history.iter_mut().enumerate().take(p_cnt) {
            h.rounds_played = h.rounds_played.saturating_add(1);
            h.v3_rounds = h.v3_rounds.saturating_add(1);
            if self.players[s].melds.iter().any(|m| m.kind.is_open()) {
                h.call_rounds = h.call_rounds.saturating_add(1);
            }
            if self.players[s].is_riichi {
                h.riichi_rounds = h.riichi_rounds.saturating_add(1);
            }
            if (self.players[s].is_riichi || self.players[s].reach_declared)
                && let Some(pos) = self.players[s]
                    .discards
                    .iter()
                    .position(|d| d.is_riichi_declare)
                && pos < 6
            {
                h.early_riichi_rounds = h.early_riichi_rounds.saturating_add(1);
            }
            if (won_mask & (1u8 << s)) != 0 {
                h.win_rounds = h.win_rounds.saturating_add(1);
                h.v3_win_rounds = h.v3_win_rounds.saturating_add(1);
                h.win_points_div100_sum = h.win_points_div100_sum.saturating_add(win_pts_div100[s]);
            }
            if (dealt_in_mask & (1u8 << s)) != 0 {
                h.deal_in_rounds = h.deal_in_rounds.saturating_add(1);
            }

            // Reconstruct tsumogiri & vs-riichi non-genbutsu push rates across this seat's discards.
            for d in &self.players[s].discards {
                h.total_discards = h.total_discards.saturating_add(1);
                if d.tsumogiri {
                    h.tsumogiri_discards = h.tsumogiri_discards.saturating_add(1);
                }
                // Only count while seat `s` has not yet declared riichi before `d.turn_idx`.
                let self_already_riichi = riichi_turn[s].is_some_and(|rt| rt < d.turn_idx);
                if !self_already_riichi && !d.is_riichi_declare {
                    let mut any_opp_riichi = false;
                    let mut pushed_any = false;
                    for o in 0..p_cnt {
                        if o == s {
                            continue;
                        }
                        let Some(ort) = riichi_turn[o] else {
                            continue;
                        };
                        if ort >= d.turn_idx {
                            continue;
                        }
                        any_opp_riichi = true;
                        let dt = d.tile;
                        // Check if `dt` was already Genbutsu against opponent `o` Strictly before `d.turn_idx`.
                        let mut is_gen = self.players[o]
                            .discards
                            .iter()
                            .any(|od| od.turn_idx < d.turn_idx && od.tile == dt);
                        if !is_gen {
                            for (p, player_p) in self.players.iter().enumerate().take(p_cnt) {
                                // `o`'s own river discards were already checked above, whereas
                                // `Kita` (`4z`) does not enter `discards`; a post-riichi self-`Kita`
                                // either misses `o`'s waits or triggers permanent `riichi_furiten`,
                                // so `4z` is 100% Genbutsu against `o`.
                                if p != o
                                    && player_p.discards.iter().any(|pd| {
                                        pd.turn_idx > ort
                                            && pd.turn_idx < d.turn_idx
                                            && pd.tile == dt
                                    })
                                {
                                    is_gen = true;
                                    break;
                                }
                                if dt.0 == 30
                                    && player_p
                                        .kita_turns
                                        .iter()
                                        .any(|&kt| kt > ort && kt < d.turn_idx)
                                {
                                    is_gen = true;
                                    break;
                                }
                            }
                        }
                        if !is_gen {
                            pushed_any = true;
                        }
                    }
                    if any_opp_riichi {
                        h.vs_riichi_total_discards = h.vs_riichi_total_discards.saturating_add(1);
                        if pushed_any {
                            h.vs_riichi_push_discards = h.vs_riichi_push_discards.saturating_add(1);
                        }
                    }
                }
            }
        }
    }

    /// Seat wind (`0=E, 1=S, 2=W` in 3P; `0=E, 1=S, 2=W, 3=N` in 4P) of `seat`.
    #[inline]
    pub const fn seat_wind(&self, seat: u8) -> u8 {
        let p = self.rules.active_players() as u8;
        ((seat % p) + p - (self.oya % p)) % p
    }

    /// Total extracted North (`4z` Kita) tiles across all active seats (`0` in 4P, `0..=4` in 3P Sanma).
    #[inline]
    pub fn total_kita(&self) -> u8 {
        let p_cnt = self.rules.active_players();
        let mut sum = 0u8;
        let mut s = 0usize;
        while s < p_cnt {
            sum = sum.saturating_add(self.players[s].kita_count);
            s += 1;
        }
        sum
    }

    /// Compute the 34-bit mask of legal self-turn `Ankan` / `Kakan` candidate tiles for `actor`.
    pub fn kan_candidates_mask(&self, actor: u8) -> u64 {
        if actor >= self.rules.active_players() as u8 {
            return 0;
        }
        let is_sanma = self.rules.is_sanma();
        let p = &self.players[actor as usize];
        if p.unknown_tiles > 0 || self.live_remaining == 0 || self.total_kans >= 4 {
            return 0;
        }
        let mut mask = 0u64;
        if p.is_riichi {
            // In Riichi: only the just-drawn tile can be Ankan'd (Okurikan forbidden),
            // and only if waits & mentsu decompositions remain strictly invariant
            if let Some((drawn_t, _)) = p.last_drawn
                && (!is_sanma || drawn_t.is_sanma_tile())
                && p.hand.counts[drawn_t.index()] == 4
                && self.is_valid_riichi_ankan(actor, drawn_t)
            {
                mask |= 1u64 << drawn_t.0;
            }
        } else {
            for t in 0..34usize {
                if is_sanma && !Tile34(t as u8).is_sanma_tile() {
                    continue;
                }
                let is_ankan_cand = p.hand.counts[t] == 4;
                let is_kakan_cand = p.hand.counts[t] >= 1
                    && p.melds
                        .iter()
                        .any(|m| m.kind == MeldKind::Pon && m.base_tile.index() == t);
                if is_ankan_cand || is_kakan_cand {
                    mask |= 1u64 << t;
                }
            }
        }
        mask
    }

    fn is_valid_riichi_ankan(&self, actor: u8, kan_tile: Tile34) -> bool {
        let num_p = self.rules.num_players;
        let p = &self.players[actor as usize];
        let mut locked_quads = 0u64;
        for m in &p.melds {
            if m.kind.is_kan() {
                locked_quads |= 1u64 << m.base_tile.0;
            }
        }

        let mut h13 = p.hand.counts;
        h13[kan_tile.index()] = 3;
        let m_len = p.melds.len();
        let waits_before = tenpai_waits_mask_for_players(&h13, m_len, num_p) & !locked_quads;
        if waits_before == 0 || (waits_before & (1u64 << kan_tile.0)) != 0 {
            return false;
        }

        let mut h_after = p.hand.counts;
        h_after[kan_tile.index()] = 0;
        let waits_after = tenpai_waits_mask_for_players(&h_after, m_len + 1, num_p)
            & !(locked_quads | (1u64 << kan_tile.0));
        if waits_after != waits_before {
            return false;
        }

        if self.rules.strict_riichi_ankan_mentsu {
            // Mahjong Soul / M-League stricter check: in EVERY valid winning interpretation of `h13 + {w}`,
            // `kan_tile` Must appear strictly as a closed `Koutsu(kan_tile)`.
            for w in 0..34u8 {
                if (waits_before & (1u64 << w)) == 0 {
                    continue;
                }
                let mut h14 = h13;
                h14[w as usize] += 1;
                let interps = enumerate_winning_interpretations(&h14, &p.melds, Tile34(w), true);
                if interps.is_empty() {
                    return false;
                }
                for interp in &interps {
                    match interp {
                        WinningInterpretation::Regular { mentsu, .. } => {
                            let has_isolated_ankou = mentsu.iter().any(|m| {
                                matches!(
                                    *m,
                                    ResolvedMentsu::Koutsu {
                                        tile,
                                        is_open: false
                                    } if tile == kan_tile
                                )
                            });
                            if !has_isolated_ankou {
                                return false;
                            }
                        }
                        WinningInterpretation::Chiitoitsu { .. }
                        | WinningInterpretation::Kokushi { .. } => {
                            return false;
                        }
                    }
                }
            }
        }

        true
    }

    /// Compute the exact 46-bit `LegalActionMask` for `seat` in the current `DecisionPhase`.
    pub fn legal_actions(&self, seat: u8) -> LegalActionMask {
        let mut mask = LegalActionMask::EMPTY;
        let p_u8 = self.rules.active_players() as u8;
        if seat >= p_u8 {
            return mask;
        }
        let p = &self.players[seat as usize];
        if p.unknown_tiles > 0 {
            return mask;
        }

        match self.phase {
            DecisionPhase::Finished => {}
            DecisionPhase::SelfTurn { actor } if actor == seat => {
                // 1. Tsumo Hora check
                if self.can_tsumo_hora(seat) {
                    mask.set(Action::HORA);
                }

                // 2. Kyushu Kyuhai check (first uninterrupted turn)
                if self.rules.abortive_draws
                    && !self.any_call_or_kan
                    && !p.has_discarded
                    && p.distinct_yaochuu_in_hand() >= 9
                {
                    mask.set(Action::RYUKYOKU);
                }

                // 3. Ankan / Kakan check
                if self.kan_candidates_mask(seat) != 0 {
                    mask.set(Action::KAN);
                }

                // 4. Discards & Riichi
                if p.is_riichi {
                    // Must tsumogiri the just-drawn tile
                    if let Some((dt, d_aka)) = p.last_drawn {
                        mask.set(Action::from_discard(dt, d_aka));
                    }
                } else {
                    self.add_hand_discard_actions(&p.hand, 0, &mut mask);

                    // Reach declaration check
                    if p.is_menzen()
                        && self.live_remaining >= p_u8
                        && (self.rules.allow_riichi_below_1000
                            || self.scores[seat as usize] >= 1000)
                    {
                        let mut c_copy = p.hand.counts;
                        if tenpai_discards_mask_for_players(
                            &mut c_copy,
                            p.melds.len(),
                            self.rules.num_players,
                        ) != 0
                        {
                            mask.set(Action::REACH);
                        }
                    }
                }
            }
            DecisionPhase::MeldDiscard { actor } if actor == seat => {
                self.add_hand_discard_actions(&p.hand, self.kuikae_forbidden, &mut mask);
            }
            DecisionPhase::ReachDiscard { actor } if actor == seat => {
                let mut c_copy = p.hand.counts;
                let tenpai_tiles = tenpai_discards_mask_for_players(
                    &mut c_copy,
                    p.melds.len(),
                    self.rules.num_players,
                );
                let allowed_forbidden = !tenpai_tiles;
                self.add_hand_discard_actions(&p.hand, allowed_forbidden, &mut mask);
            }
            DecisionPhase::KanSelect { actor } if actor == seat => {
                let k_mask = self.kan_candidates_mask(seat);
                mask.0 |= k_mask;
            }
            DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                is_kakan,
                is_ankan,
                is_kita,
            } if discarder != seat && self.claim_responses[seat as usize].is_none() => {
                // Check Ron / Chankan / Robbing Kita
                if self.can_ron_hora_ext(seat, tile, is_aka, is_kakan, is_ankan, is_kita) {
                    mask.set(Action::HORA);
                }

                // Normal discard claims (Pon / Daiminkan / Chi) — not allowed on Kakan/Ankan/Kita or in Riichi or on Houtei (`live_remaining == 0`).
                if !is_kakan && !is_ankan && !is_kita && !p.is_riichi && self.live_remaining > 0 {
                    if can_pon(&p.hand, tile) {
                        mask.set(Action::PON);
                    }
                    if p.hand.counts[tile.index()] == 3 && self.total_kans < 4 {
                        mask.set(Action::KAN);
                    }
                    // Chi is 4-player only, strictly from Kamicha (`(discarder + 1) % 4 == seat`)
                    if !self.rules.is_sanma() && (discarder + 1) % 4 == seat {
                        for &chi_act in &[Action::CHI_LOW, Action::CHI_MID, Action::CHI_HIGH] {
                            if can_chi(&p.hand, chi_act, tile) {
                                mask.set(chi_act);
                            }
                        }
                    }
                }

                if !mask.is_empty() {
                    mask.set(Action::PASS);
                }
            }
            _ => {}
        }

        mask
    }

    fn add_hand_discard_actions(
        &self,
        hand: &HandCounts,
        forbidden_mask: u64,
        mask: &mut LegalActionMask,
    ) {
        let is_sanma = self.rules.is_sanma();
        for t in 0..34u8 {
            if is_sanma && !Tile34(t).is_sanma_tile() {
                continue;
            }
            let c = hand.counts[t as usize];
            if c == 0 || (forbidden_mask & (1u64 << t)) != 0 {
                continue;
            }
            let tile = Tile34(t);
            if let Some(slot) = tile.aka_slot()
                && hand.aka[slot]
            {
                mask.set(Action::from_discard(tile, true));
                if c >= 2 {
                    mask.set(Action::from_discard(tile, false));
                }
            } else {
                mask.set(Action::from_discard(tile, false));
            }
        }
    }

    pub fn can_tsumo_hora(&self, seat: u8) -> bool {
        if seat >= self.rules.active_players() as u8 {
            return false;
        }
        let p = &self.players[seat as usize];
        if p.unknown_tiles > 0 {
            return false;
        }
        let Some((win_tile, _)) = p.last_drawn else {
            return false;
        };
        if compute_shanten_for_players(&p.hand.counts, p.melds.len(), self.rules.num_players) != -1
        {
            return false;
        }
        let is_first = !self.any_call_or_kan && !p.has_discarded;
        let ctx = AgariContext {
            closed_counts: &p.hand.counts,
            melds: &p.melds,
            win_tile,
            is_tsumo: true,
            seat_wind: self.seat_wind(seat),
            round_wind: self.round_wind,
            is_riichi: p.is_riichi,
            is_double_riichi: p.is_double_riichi,
            is_ippatsu: p.is_ippatsu,
            is_rinshan: self.is_rinshan_turn,
            is_chankan: false,
            is_haitei: self.live_remaining == 0 && !self.is_rinshan_turn,
            is_houtei: false,
            is_tenhou: is_first && seat == self.oya,
            is_chiihou: is_first && seat != self.oya,
            total_aka_count: p.total_aka_with(false),
            kita_count: p.kita_count,
            dora_indicators: &self.dora_indicators,
            ura_dora_indicators: &[],
            rules: self.rules.scoring,
        };
        score_agari(&ctx).is_some()
    }

    pub fn can_ron_hora(
        &self,
        seat: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        is_ankan: bool,
    ) -> bool {
        self.can_ron_hora_ext(seat, tile, is_aka, is_kakan, is_ankan, false)
    }

    pub fn can_ron_hora_ext(
        &self,
        seat: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        is_ankan: bool,
        is_kita: bool,
    ) -> bool {
        if seat >= self.rules.active_players() as u8 {
            return false;
        }
        let p = &self.players[seat as usize];
        if p.unknown_tiles > 0 {
            return false;
        }
        if is_ankan {
            if !self.rules.allow_kokushi_ankan_chankan || !p.melds.is_empty() {
                return false;
            }
            let waits = p.current_waits_mask_for_players(self.rules.num_players);
            if p.furiten.is_any_furiten(waits) {
                return false;
            }
            let mut c = p.hand.counts;
            if c[tile.index()] >= 4 {
                return false;
            }
            c[tile.index()] += 1;
            return kokushi_shanten(&c) == -1;
        }

        let waits = p.current_waits_mask_for_players(self.rules.num_players);
        if (waits & (1u64 << tile.0)) == 0 || p.furiten.is_any_furiten(waits) {
            return false;
        }

        let mut c = p.hand.counts;
        c[tile.index()] += 1;
        // critical SANMA RULE: Robbing an opponent's `Kita` (`is_kita == true`) never grants the 1-han `Chankan` yaku
        let ctx = AgariContext {
            closed_counts: &c,
            melds: &p.melds,
            win_tile: tile,
            is_tsumo: false,
            seat_wind: self.seat_wind(seat),
            round_wind: self.round_wind,
            is_riichi: p.is_riichi,
            is_double_riichi: p.is_double_riichi,
            is_ippatsu: p.is_ippatsu,
            is_rinshan: false,
            is_chankan: is_kakan,
            is_haitei: false,
            is_houtei: self.live_remaining == 0 && !is_kakan && !is_kita,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: p.total_aka_with(is_aka),
            kita_count: p.kita_count,
            dora_indicators: &self.dora_indicators,
            ura_dora_indicators: &[],
            rules: self.rules.scoring,
        };
        score_agari(&ctx).is_some()
    }

    /// Resolve active Pao liability for `winner_seat` given winning `AgariScore`.
    pub fn resolve_pao(&self, winner_seat: u8, score: &AgariScore) -> Option<PaoLiability> {
        let p = &self.players[winner_seat as usize];
        if score.yakuman_multiplier > 0 {
            use janri_shanten::Yaku;
            for &(yk, mult) in &score.yaku {
                match yk {
                    Yaku::Daisangen if p.pao_daisangen.is_some() => {
                        return Some(PaoLiability {
                            seat: p.pao_daisangen.unwrap(),
                            yakuman_mult: mult,
                        });
                    }
                    Yaku::Daisuushii if p.pao_daisuushii.is_some() => {
                        return Some(PaoLiability {
                            seat: p.pao_daisuushii.unwrap(),
                            yakuman_mult: mult,
                        });
                    }
                    Yaku::Suukantsu if p.pao_suukantsu.is_some() => {
                        return Some(PaoLiability {
                            seat: p.pao_suukantsu.unwrap(),
                            yakuman_mult: mult,
                        });
                    }
                    _ => {}
                }
            }
        }
        if self.rules.daiminkan_rinshan_pao
            && self.is_rinshan_turn
            && let Some(feeder) = p.pao_rinshan
        {
            return Some(PaoLiability {
                seat: feeder,
                yakuman_mult: 0,
            });
        }
        None
    }

    /// Step the kyoku forward in self-play / search mode by applying `action` from `seat`.
    pub fn apply_action(&mut self, seat: u8, action: Action) -> bool {
        let legal = self.legal_actions(seat);
        if !legal.contains(action) {
            return false;
        }

        match self.phase {
            DecisionPhase::SelfTurn { actor } => {
                debug_assert_eq!(actor, seat);
                match action {
                    Action::HORA => self.execute_tsumo_hora(seat, None),
                    Action::RYUKYOKU => self.finish_abortive_draw(DrawReason::KyushuKyuhai),
                    Action::REACH => {
                        self.players[seat as usize].reach_declared = true;
                        self.phase = DecisionPhase::ReachDiscard { actor: seat };
                    }
                    Action::KAN => {
                        let k_mask = self.kan_candidates_mask(seat);
                        if k_mask.count_ones() == 1 {
                            let t = Tile34(k_mask.trailing_zeros() as u8);
                            self.execute_self_kan(seat, t, None);
                        } else {
                            self.phase = DecisionPhase::KanSelect { actor: seat };
                        }
                    }
                    _ if action.is_discard() => {
                        let (tile, is_aka) = action.as_discard().unwrap();
                        self.execute_discard(seat, tile, is_aka, false, None);
                    }
                    _ => return false,
                }
            }
            DecisionPhase::ReachDiscard { actor } => {
                debug_assert_eq!(actor, seat);
                let (tile, is_aka) = action.as_discard().unwrap();
                self.execute_discard(seat, tile, is_aka, true, None);
            }
            DecisionPhase::MeldDiscard { actor } => {
                debug_assert_eq!(actor, seat);
                let (tile, is_aka) = action.as_discard().unwrap();
                self.kuikae_forbidden = 0;
                self.execute_discard(seat, tile, is_aka, false, None);
            }
            DecisionPhase::KanSelect { actor } => {
                debug_assert_eq!(actor, seat);
                let tile = action.as_kan_tile().unwrap();
                self.execute_self_kan(seat, tile, None);
            }
            DecisionPhase::Claim { .. } => {
                self.claim_responses[seat as usize] = Some(action);
                self.try_resolve_claims();
            }
            DecisionPhase::Finished => return false,
        }

        true
    }

    pub(crate) fn execute_discard(
        &mut self,
        seat: u8,
        tile: Tile34,
        is_aka: bool,
        is_reach_discard: bool,
        explicit_tsumogiri: Option<bool>,
    ) {
        self.execute_discard_without_auto_resolve(
            seat,
            tile,
            is_aka,
            is_reach_discard,
            explicit_tsumogiri,
        );
        self.open_claim_window(seat, tile, is_aka, false, false, false);
    }

    pub fn execute_discard_without_auto_resolve(
        &mut self,
        seat: u8,
        tile: Tile34,
        is_aka: bool,
        is_reach_discard: bool,
        explicit_tsumogiri: Option<bool>,
    ) {
        let s = seat as usize;
        // If player in Riichi passed Tsumo on a winning tile, record permanent riichi furiten.
        if self.players[s].unknown_tiles == 0
            && self.players[s].is_riichi
            && let Some((drawn_t, _)) = self.players[s].last_drawn
        {
            let mut h13 = self.players[s].hand.counts;
            h13[drawn_t.index()] -= 1;
            let waits = tenpai_waits_mask_for_players(
                &h13,
                self.players[s].melds.len(),
                self.rules.num_players,
            );
            self.players[s]
                .furiten
                .record_passed_tile(drawn_t, waits, true);
        }

        let tsumogiri =
            explicit_tsumogiri.unwrap_or(self.players[s].last_drawn == Some((tile, is_aka)));
        if !self.players[s].hand.remove(tile, is_aka) {
            debug_assert!(
                self.players[s].unknown_tiles > 0,
                "discarded tile must exist in hand or unknown_tiles"
            );
            self.players[s].unknown_tiles = self.players[s].unknown_tiles.saturating_sub(1);
        }

        // Ippatsu clears after the player's own non-reach discard
        if !is_reach_discard {
            self.players[s].is_ippatsu = false;
        }
        self.players[s].last_drawn = None;
        self.players[s].pao_rinshan = None;
        self.is_rinshan_turn = false;

        let ev_kind = match (is_reach_discard, tsumogiri) {
            (false, false) => PublicEventKind::Tedashi,
            (false, true) => PublicEventKind::Tsumogiri,
            (true, false) => PublicEventKind::RiichiTedashi,
            (true, true) => PublicEventKind::RiichiTsumogiri,
        };
        self.push_public_event(seat, ev_kind, tile, is_aka);

        let meld_cnt = self.players[s].melds.len() as u8;
        self.players[s].discards.push(DiscardRecord {
            tile,
            is_aka,
            tsumogiri,
            is_riichi_declare: is_reach_discard,
            was_called: false,
            turn_idx: self.global_turn_counter,
            meld_count_at_discard: meld_cnt,
        });
        self.global_turn_counter = self.global_turn_counter.saturating_add(1);
        self.players[s].has_discarded = true;
        self.players[s].furiten.record_own_discard(tile);

        if is_reach_discard {
            self.pending_reach_actor = Some(seat);
            if !self.any_call_or_kan && self.players[s].discards.len() == 1 {
                self.players[s].is_double_riichi = true;
            }
        }

        self.init_pending_claim_responses(seat);
        self.phase = DecisionPhase::Claim {
            discarder: seat,
            tile,
            is_aka,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
    }

    pub(crate) fn execute_self_kan(
        &mut self,
        seat: u8,
        tile: Tile34,
        explicit_ankan_and_aka: Option<(bool, bool)>,
    ) {
        let (is_ankan, claim_aka) = self.execute_self_kan_inner(seat, tile, explicit_ankan_and_aka);
        self.open_claim_window(seat, tile, claim_aka, !is_ankan, is_ankan, false);
    }

    pub(crate) fn execute_self_kan_without_auto_resolve(&mut self, seat: u8, tile: Tile34) {
        self.execute_self_kan_without_auto_resolve_ext(seat, tile, None);
    }

    /// Declare closed `Ankan` or added `Kakan` without auto-resolving the Chankan claim window,
    /// allowing `V2TableStepper`, omniscient game review, and `.mjson` replay to emit exact
    /// pre-resolution opponent `Claim` / `NOOP` frames before `complete_self_kan_after_chankan`.
    pub fn execute_self_kan_without_auto_resolve_ext(
        &mut self,
        seat: u8,
        tile: Tile34,
        explicit_ankan_and_aka: Option<(bool, bool)>,
    ) {
        let (is_ankan, claim_aka) = self.execute_self_kan_inner(seat, tile, explicit_ankan_and_aka);
        self.init_pending_claim_responses(seat);
        self.phase = DecisionPhase::Claim {
            discarder: seat,
            tile,
            is_aka: claim_aka,
            is_kakan: !is_ankan,
            is_ankan,
            is_kita: false,
        };
    }

    /// Execute 3-player Sanma North extraction (`Kita`) and open the non-Chankan Ron claim window.
    pub fn execute_kita(&mut self, seat: u8) {
        self.execute_kita_without_auto_resolve(seat);
        self.open_claim_window(seat, Tile34::N, false, false, false, true);
    }

    /// Declare 3-player Sanma `Kita` without auto-resolving claims (used by `V2TableStepper` so both
    /// active opponents receive their public `Claim` / `NOOP` frame before the Rinshan draw occurs).
    pub fn execute_kita_without_auto_resolve(&mut self, seat: u8) {
        let s = seat as usize;
        // If player in Riichi passed Tsumo on `4z` to extract Kita instead, record permanent riichi furiten.
        if self.players[s].unknown_tiles == 0
            && self.players[s].is_riichi
            && let Some((drawn_t, _)) = self.players[s].last_drawn
        {
            let mut h13 = self.players[s].hand.counts;
            h13[drawn_t.index()] = h13[drawn_t.index()].saturating_sub(1);
            let waits = tenpai_waits_mask_for_players(
                &h13,
                self.players[s].melds.len(),
                self.rules.num_players,
            );
            self.players[s]
                .furiten
                .record_passed_tile(drawn_t, waits, true);
        }

        if !self.players[s].hand.remove(Tile34::N, false) {
            debug_assert!(
                self.players[s].unknown_tiles > 0,
                "Kita requires 4z in hand or unknown_tiles"
            );
            self.players[s].unknown_tiles = self.players[s].unknown_tiles.saturating_sub(1);
        }

        self.players[s].kita_count = self.players[s].kita_count.saturating_add(1);
        self.players[s].kita_turns.push(self.global_turn_counter);
        self.global_turn_counter = self.global_turn_counter.saturating_add(1);
        self.players[s].last_drawn = None;
        self.players[s].pao_rinshan = None;
        self.is_rinshan_turn = false;

        self.init_pending_claim_responses(seat);
        self.phase = DecisionPhase::Claim {
            discarder: seat,
            tile: Tile34::N,
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: true,
        };
    }

    #[inline]
    fn init_pending_claim_responses(&mut self, discarder: u8) {
        let p_u8 = self.rules.active_players() as u8;
        self.claim_responses = [None; 4];
        self.claim_responses[(discarder as usize) & 3] = Some(Action::PASS);
        for inactive in p_u8..4u8 {
            self.claim_responses[inactive as usize] = Some(Action::PASS);
        }
    }

    /// Resolve any currently open `DecisionPhase::Claim` window as all-PASS (used when stepping
    /// omniscient logs after pre-resolution `Claim` frames have been recorded).
    pub fn resolve_pending_claims_as_all_pass(&mut self) {
        if matches!(self.phase, DecisionPhase::Claim { .. }) {
            for slot in &mut self.claim_responses {
                if slot.is_none() {
                    *slot = Some(Action::PASS);
                }
            }
            self.try_resolve_claims();
        }
    }

    fn execute_self_kan_inner(
        &mut self,
        seat: u8,
        tile: Tile34,
        explicit_ankan_and_aka: Option<(bool, bool)>,
    ) -> (bool, bool) {
        let s = seat as usize;
        // Note: `is_ippatsu` is not cleared yet because an opponent's `Chankan` on this Kakan/Ankan
        // legally combines with `Ippatsu` (`一発槍槓`)! `is_ippatsu` clears in `complete_self_kan_after_chankan`.
        self.any_call_or_kan = true;
        self.players[s].pao_rinshan = None;

        let is_ankan = match explicit_ankan_and_aka {
            Some((ankan_flag, _)) => ankan_flag,
            None => self.players[s].hand.counts[tile.index()] == 4,
        };
        if is_ankan {
            let mut aka_cnt = 0u8;
            if let Some((_, explicit_aka)) = explicit_ankan_and_aka {
                aka_cnt = u8::from(explicit_aka);
                if let Some(slot) = tile.aka_slot()
                    && explicit_aka
                {
                    self.players[s].hand.aka[slot] = false;
                }
            } else if let Some(slot) = tile.aka_slot()
                && self.players[s].hand.aka[slot]
            {
                self.players[s].hand.aka[slot] = false;
                aka_cnt = 1;
            }
            let known = self.players[s].hand.counts[tile.index()];
            self.players[s].hand.counts[tile.index()] = 0;
            if known < 4 {
                self.players[s].unknown_tiles =
                    self.players[s].unknown_tiles.saturating_sub(4 - known);
            }
            self.players[s]
                .melds
                .push(make_meld(MeldKind::Ankan, tile, aka_cnt, None));
            self.push_public_event(seat, PublicEventKind::Ankan, tile, aka_cnt > 0);
            self.players[s].last_drawn = None;
            (true, false)
        } else {
            // Kakan
            let is_aka = match explicit_ankan_and_aka {
                Some((_, explicit_aka)) => explicit_aka,
                None => tile
                    .aka_slot()
                    .is_some_and(|slot| self.players[s].hand.aka[slot]),
            };
            if !self.players[s].hand.remove(tile, is_aka) {
                debug_assert!(self.players[s].unknown_tiles > 0);
                self.players[s].unknown_tiles = self.players[s].unknown_tiles.saturating_sub(1);
            }
            for m in &mut self.players[s].melds {
                if m.kind == MeldKind::Pon && m.base_tile == tile {
                    m.kind = MeldKind::Kakan;
                    if is_aka {
                        m.aka_count += 1;
                    }
                    break;
                }
            }
            self.push_public_event(seat, PublicEventKind::Kakan, tile, is_aka);
            self.players[s].last_drawn = None;
            (false, is_aka)
        }
    }

    fn open_claim_window(
        &mut self,
        discarder: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        is_ankan: bool,
        is_kita: bool,
    ) {
        let p_u8 = self.rules.active_players() as u8;
        self.phase = DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_ankan,
            is_kita,
        };
        self.init_pending_claim_responses(discarder);

        let mut any_open = false;
        for opp in 0..p_u8 {
            if opp == discarder {
                continue;
            }
            let l = self.legal_actions(opp);
            if l.is_empty() {
                // Passing an opponent's discard, Kakan, or Kita sets temp/riichi furiten if `tile` is in waits_mask.
                // NOTE: An opponent's closed `Ankan` Never induces furiten on non-Kokushi hands.
                if !is_ankan {
                    let waits = self.players[opp as usize]
                        .current_waits_mask_for_players(self.rules.num_players);
                    let in_r = self.players[opp as usize].is_riichi;
                    self.players[opp as usize]
                        .furiten
                        .record_passed_tile(tile, waits, in_r);
                }
                self.claim_responses[opp as usize] = Some(Action::PASS);
            } else {
                any_open = true;
            }
        }

        let has_hidden_opponents = self.wall.is_none()
            && (0..p_u8)
                .any(|opp| opp != discarder && self.players[opp as usize].unknown_tiles > 0);
        if !any_open && !has_hidden_opponents {
            self.try_resolve_claims();
        }
    }

    pub(crate) fn try_resolve_claims(&mut self) {
        let DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_ankan,
            is_kita,
        } = self.phase
        else {
            return;
        };

        let p_cnt = self.rules.active_players();
        let p_u8 = p_cnt as u8;
        if self.claim_responses[..p_cnt].iter().any(Option::is_none) {
            return;
        }

        // Update furiten for any active player who had `tile` in waits_mask and did not claim `Action::HORA`
        // (For `is_ankan`, only a player who actually could Kokushi-Chankan and passed becomes furiten)
        for opp in 0..p_u8 {
            if opp == discarder {
                continue;
            }
            if self.claim_responses[opp as usize] != Some(Action::HORA)
                && (!is_ankan
                    || self.can_ron_hora_ext(opp, tile, is_aka, is_kakan, is_ankan, is_kita))
            {
                let waits = self.players[opp as usize]
                    .current_waits_mask_for_players(self.rules.num_players);
                let in_r = self.players[opp as usize].is_riichi;
                self.players[opp as usize]
                    .furiten
                    .record_passed_tile(tile, waits, in_r);
            }
        }

        // 1. Priority 1: Hora (Ron / Chankan / Robbing Kita) ordered counter-clockwise from `discarder`
        let mut ron_winners: SmallVec<[u8; 3]> = SmallVec::new();
        for offset in 1..p_u8 {
            let s = (discarder + offset) % p_u8;
            if self.claim_responses[s as usize] == Some(Action::HORA) {
                ron_winners.push(s);
            }
        }

        if !ron_winners.is_empty() {
            if ron_winners.len() == 3
                && self.rules.multi_ron == MultiRonPolicy::DoubleRonTripleAbort
                && self.rules.abortive_draws
            {
                self.finish_abortive_draw(DrawReason::Sanchahou);
                return;
            }
            if self.rules.multi_ron == MultiRonPolicy::Atamahane && ron_winners.len() > 1 {
                ron_winners.truncate(1);
            }
            self.execute_ron_horas_ext(
                discarder,
                tile,
                is_aka,
                is_kakan,
                is_kita,
                &ron_winners,
                None,
            );
            return;
        }

        // If this was a Sanma `Kita` claim window and nobody robbed it: complete Kita Rinshan draw.
        if is_kita {
            self.complete_kita_after_claim(discarder);
            return;
        }

        // If this was a Kakan / Ankan Chankan window and nobody Ron'd: complete the Kan.
        if is_kakan || is_ankan {
            self.complete_self_kan_after_chankan(discarder, is_ankan);
            return;
        }

        // Nobody Ron'd `dahai`: finalize any pending Reach acceptance (`-1000` pts, `kyotaku += 1`).
        if let Some(r_actor) = self.pending_reach_actor.take() {
            self.scores[r_actor as usize] -= 1000;
            self.kyotaku += 1;
            self.players[r_actor as usize].is_riichi = true;
            self.players[r_actor as usize].is_ippatsu = true;
        }

        // Reveal any pending Kan-Dora from a prior Daiminkan/Kakan now that the discard passed Ron.
        self.flush_pending_kan_dora();

        if self.rules.abortive_draws {
            if self.total_kans == 4 && self.kan_owners_mask.count_ones() >= 2 {
                self.finish_abortive_draw(DrawReason::Suukantsu);
                return;
            }
            // Note: 3-player Sanma disables 3-player Riichi abort and 3-wind / 4-wind abort.
            if !self.rules.is_sanma() {
                if self.players.iter().all(|pl| pl.is_riichi) {
                    self.finish_abortive_draw(DrawReason::SuuchaRiichi);
                    return;
                }
                if !self.any_call_or_kan
                    && self.players.iter().all(|pl| pl.discards.len() == 1)
                    && tile.is_wind()
                    && self.players.iter().all(|pl| pl.discards[0].tile == tile)
                {
                    self.finish_abortive_draw(DrawReason::SuufonRenda);
                    return;
                }
            }
        }

        // 2. Priority 2: Pon or Daiminkan
        for offset in 1..p_u8 {
            let caller = (discarder + offset) % p_u8;
            match self.claim_responses[caller as usize] {
                Some(Action::PON) => {
                    self.execute_pon(caller, discarder, tile, is_aka, None);
                    return;
                }
                Some(Action::KAN) => {
                    self.execute_daiminkan(caller, discarder, tile, is_aka);
                    return;
                }
                _ => {}
            }
        }

        // 3. Priority 3: Chi (4-player only, Kamicha -> `caller = (discarder + 1) % 4`)
        if !self.rules.is_sanma() {
            let kamicha_next = (discarder + 1) % 4;
            if let Some(act @ (Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH)) =
                self.claim_responses[kamicha_next as usize]
            {
                self.execute_chi(kamicha_next, discarder, tile, is_aka, act, None);
                return;
            }
        }

        // 4. Nobody claimed: advance to next player's `tsumo` or Exhaustive Draw
        self.advance_to_next_draw_or_exhaustive();
    }

    pub(crate) fn advance_to_next_draw_or_exhaustive(&mut self) {
        let discarder = match self.phase {
            DecisionPhase::Claim { discarder, .. } => discarder,
            _ => return,
        };
        if self.live_remaining == 0 {
            self.finish_exhaustive_draw();
        } else {
            let p_u8 = self.rules.active_players() as u8;
            let next_seat = (discarder + 1) % p_u8;
            let ns = next_seat as usize;
            if !self.players[ns].is_riichi && !self.players[ns].reach_declared {
                self.players[ns].furiten.temp_furiten = false;
            }
            let rules = self.rules;
            if let Some(wall) = self.wall.as_mut() {
                let drawn = wall.draw_live().expect("live_remaining > 0");
                let drawn_aka = rules.card_is_aka(drawn);
                self.live_remaining = wall.live_remaining();
                self.players[ns].hand.add(drawn.tile34(), drawn_aka);
                self.players[ns].last_drawn = Some((drawn.tile34(), drawn_aka));
            }
            self.phase = DecisionPhase::SelfTurn { actor: next_seat };
        }
    }

    pub fn complete_kita_after_claim(&mut self, actor: u8) {
        // Un-robbed Kita breaks all players' `is_ippatsu` AND breaks `first_turn_uninterrupted` (`any_call_or_kan`).
        for pl in &mut self.players {
            pl.is_ippatsu = false;
        }
        self.any_call_or_kan = true;
        self.flush_pending_kan_dora();
        self.is_rinshan_turn = true;
        let rules = self.rules;
        if let Some(wall) = self.wall.as_mut() {
            let drawn = wall.draw_rinshan().expect("kita rinshan available");
            let drawn_aka = rules.card_is_aka(drawn);
            self.live_remaining = wall.live_remaining();
            let s = actor as usize;
            self.players[s].hand.add(drawn.tile34(), drawn_aka);
            self.players[s].last_drawn = Some((drawn.tile34(), drawn_aka));
        }
        self.phase = DecisionPhase::SelfTurn { actor };
    }

    pub fn complete_self_kan_after_chankan(&mut self, actor: u8, is_ankan: bool) {
        // Now that Chankan has passed, clear all players' `is_ippatsu`.
        for pl in &mut self.players {
            pl.is_ippatsu = false;
        }
        self.total_kans += 1;
        self.kan_owners_mask |= 1u8 << actor;

        // Flush any previously pending kan dora (chained kan), and for Ankan immediately flip new dora too.
        self.flush_pending_kan_dora();
        let rules = self.rules;
        if is_ankan {
            let revealed = self.wall.as_mut().and_then(|wall| wall.reveal_next_dora());
            if let Some(ind) = revealed {
                self.push_revealed_dora(ind.tile34(), rules.card_is_aka(ind));
            }
        } else {
            self.pending_kan_dora += 1;
        }

        self.is_rinshan_turn = true;
        if let Some(wall) = self.wall.as_mut() {
            let drawn = wall.draw_rinshan().expect("rinshan available");
            let drawn_aka = rules.card_is_aka(drawn);
            self.live_remaining = wall.live_remaining();
            let s = actor as usize;
            self.players[s].hand.add(drawn.tile34(), drawn_aka);
            self.players[s].last_drawn = Some((drawn.tile34(), drawn_aka));
        }
        self.phase = DecisionPhase::SelfTurn { actor };
    }

    pub(crate) fn flush_pending_kan_dora(&mut self) {
        if self.pending_kan_dora > 0 {
            let rules = self.rules;
            let mut revealed_list: SmallVec<[(Tile34, bool); 4]> = SmallVec::new();
            if let Some(wall) = self.wall.as_mut() {
                for _ in 0..self.pending_kan_dora {
                    if let Some(ind) = wall.reveal_next_dora() {
                        revealed_list.push((ind.tile34(), rules.card_is_aka(ind)));
                    }
                }
            }
            for (dt, d_aka) in revealed_list {
                self.push_revealed_dora(dt, d_aka);
            }
            self.pending_kan_dora = 0;
        }
    }

    pub(crate) fn execute_pon(
        &mut self,
        caller: u8,
        target: u8,
        tile: Tile34,
        called_aka: bool,
        explicit_consumed_aka: Option<u8>,
    ) {
        for pl in &mut self.players {
            pl.is_ippatsu = false;
        }
        self.any_call_or_kan = true;
        self.players[target as usize].any_discard_called = true;
        if let Some(last_d) = self.players[target as usize].discards.last_mut() {
            last_d.was_called = true;
        }

        let c = caller as usize;
        self.check_and_record_meld_pao(caller, target, tile, false);

        let hand_has_aka = tile
            .aka_slot()
            .is_some_and(|slot| self.players[c].hand.aka[slot]);
        let consume_aka = match explicit_consumed_aka {
            Some(k) => k > 0,
            None => hand_has_aka && !called_aka, // Prefer locking red-5 into the Pon meld.
        };

        if self.players[c].hand.counts[tile.index()] > 0 {
            if consume_aka {
                self.players[c].hand.remove(tile, true);
                if self.players[c].hand.counts[tile.index()] > 0 {
                    self.players[c].hand.remove(tile, false);
                } else {
                    self.players[c].unknown_tiles = self.players[c].unknown_tiles.saturating_sub(1);
                }
            } else {
                for _ in 0..2 {
                    if self.players[c].hand.counts[tile.index()] > 0 {
                        self.players[c].hand.remove(tile, false);
                    } else {
                        self.players[c].unknown_tiles =
                            self.players[c].unknown_tiles.saturating_sub(1);
                    }
                }
            }
        } else {
            self.players[c].unknown_tiles = self.players[c].unknown_tiles.saturating_sub(2);
        }

        let total_aka = (called_aka as u8) + (consume_aka as u8);
        self.players[c].melds.push(make_open_meld(
            MeldKind::Pon,
            tile,
            total_aka,
            target,
            tile,
            called_aka,
        ));
        let pon_kind = if self.rules.is_sanma() {
            match (target + 3 - caller) % 3 {
                1 => PublicEventKind::PonFromShimo,
                _ => PublicEventKind::PonFromKami,
            }
        } else {
            match (target + 4 - caller) % 4 {
                1 => PublicEventKind::PonFromShimo,
                2 => PublicEventKind::PonFromToimen,
                _ => PublicEventKind::PonFromKami,
            }
        };
        self.push_public_event(caller, pon_kind, tile, total_aka > 0);
        self.players[c].furiten.temp_furiten = false;
        self.kuikae_forbidden = kuikae_forbidden_mask(MeldKind::Pon, tile, tile);
        self.phase = DecisionPhase::MeldDiscard { actor: caller };
    }

    pub(crate) fn execute_chi(
        &mut self,
        caller: u8,
        target: u8,
        tile: Tile34,
        called_aka: bool,
        chi_action: Action,
        explicit_consumed: Option<[(Tile34, bool); 2]>,
    ) {
        for pl in &mut self.players {
            pl.is_ippatsu = false;
        }
        self.any_call_or_kan = true;
        self.players[target as usize].any_discard_called = true;
        if let Some(last_d) = self.players[target as usize].discards.last_mut() {
            last_d.was_called = true;
        }

        let c = caller as usize;
        let (base, p1, p2) = chi_partners(chi_action, tile).expect("valid chi action");
        let pairs = match explicit_consumed {
            Some(arr) => arr,
            None => {
                // Default optimal policy: prefer consuming red-5 into the meld
                let a1 = p1
                    .aka_slot()
                    .is_some_and(|slot| self.players[c].hand.aka[slot]);
                let a2 = p2
                    .aka_slot()
                    .is_some_and(|slot| self.players[c].hand.aka[slot]);
                [(p1, a1), (p2, a2)]
            }
        };

        let mut aka_cnt = called_aka as u8;
        for &(pt, p_aka) in &pairs {
            if p_aka {
                aka_cnt += 1;
            }
            if !self.players[c].hand.remove(pt, p_aka) {
                self.players[c].unknown_tiles = self.players[c].unknown_tiles.saturating_sub(1);
            }
        }

        self.players[c].melds.push(make_open_meld(
            MeldKind::Chi,
            base,
            aka_cnt,
            target,
            tile,
            called_aka,
        ));
        let chi_kind = match chi_action {
            Action::CHI_LOW => PublicEventKind::ChiLow,
            Action::CHI_MID => PublicEventKind::ChiMid,
            _ => PublicEventKind::ChiHigh,
        };
        self.push_public_event(caller, chi_kind, tile, aka_cnt > 0);
        self.players[c].furiten.temp_furiten = false;
        self.kuikae_forbidden = kuikae_forbidden_mask(MeldKind::Chi, base, tile);
        self.phase = DecisionPhase::MeldDiscard { actor: caller };
    }

    pub(crate) fn execute_daiminkan(
        &mut self,
        caller: u8,
        target: u8,
        tile: Tile34,
        called_aka: bool,
    ) {
        self.execute_daiminkan_declare_only(caller, target, tile, called_aka);
        self.complete_daiminkan_rinshan_draw(caller);
    }

    pub(crate) fn execute_daiminkan_declare_only(
        &mut self,
        caller: u8,
        target: u8,
        tile: Tile34,
        called_aka: bool,
    ) {
        for pl in &mut self.players {
            pl.is_ippatsu = false;
        }
        self.any_call_or_kan = true;
        self.players[target as usize].any_discard_called = true;
        if let Some(last_d) = self.players[target as usize].discards.last_mut() {
            last_d.was_called = true;
        }

        let c = caller as usize;
        self.check_and_record_meld_pao(caller, target, tile, true);
        if self.rules.daiminkan_rinshan_pao {
            self.players[c].pao_rinshan = Some(target);
        }

        let mut aka_cnt = called_aka as u8;
        if let Some(slot) = tile.aka_slot() {
            if self.players[c].hand.aka[slot] {
                self.players[c].hand.aka[slot] = false;
                aka_cnt = 1;
            } else if !called_aka && self.players[c].unknown_tiles > 0 && self.rules.aka_fives[slot]
            {
                // All 4 copies of an aka-enabled 5-tile include the single red five.
                aka_cnt = 1;
            }
        }
        let known = self.players[c].hand.counts[tile.index()];
        self.players[c].hand.counts[tile.index()] = 0;
        if known < 3 {
            self.players[c].unknown_tiles = self.players[c].unknown_tiles.saturating_sub(3 - known);
        }

        self.players[c].melds.push(make_open_meld(
            MeldKind::Daiminkan,
            tile,
            aka_cnt,
            target,
            tile,
            called_aka,
        ));
        self.push_public_event(caller, PublicEventKind::Daiminkan, tile, aka_cnt > 0);
        self.players[c].furiten.temp_furiten = false;

        self.total_kans += 1;
        self.kan_owners_mask |= 1u8 << caller;
        self.pending_kan_dora += 1;
        self.is_rinshan_turn = true;
        self.players[c].last_drawn = None;
        self.phase = DecisionPhase::SelfTurn { actor: caller };
    }

    pub(crate) fn complete_daiminkan_rinshan_draw(&mut self, caller: u8) {
        let c = caller as usize;
        let rules = self.rules;
        if let Some(wall) = self.wall.as_mut() {
            let drawn = wall.draw_rinshan().expect("rinshan available");
            let drawn_aka = rules.card_is_aka(drawn);
            self.live_remaining = wall.live_remaining();
            self.players[c].hand.add(drawn.tile34(), drawn_aka);
            self.players[c].last_drawn = Some((drawn.tile34(), drawn_aka));
        }
        self.phase = DecisionPhase::SelfTurn { actor: caller };
    }

    fn check_and_record_meld_pao(
        &mut self,
        caller: u8,
        feeder: u8,
        tile: Tile34,
        is_daiminkan: bool,
    ) {
        let p = &mut self.players[caller as usize];
        if tile.is_dragon() {
            let existing_dragons = p
                .melds
                .iter()
                .filter(|m| m.kind != MeldKind::Chi && m.base_tile.is_dragon())
                .count();
            if existing_dragons == 2 {
                p.pao_daisangen = Some(feeder);
            }
        } else if tile.is_wind() {
            let existing_winds = p
                .melds
                .iter()
                .filter(|m| m.kind != MeldKind::Chi && m.base_tile.is_wind())
                .count();
            if existing_winds == 3 {
                p.pao_daisuushii = Some(feeder);
            }
        }
        if is_daiminkan && self.rules.suukantsu_pao {
            let existing_kans = p.melds.iter().filter(|m| m.kind.is_kan()).count();
            if existing_kans == 3 {
                p.pao_suukantsu = Some(feeder);
            }
        }
    }

    pub(crate) fn execute_tsumo_hora(&mut self, winner: u8, explicit_ura: Option<&[Tile34]>) {
        let ura: SmallVec<[Tile34; 5]> = match explicit_ura {
            Some(u) => u.iter().copied().collect(),
            None => self
                .wall
                .as_ref()
                .map_or_else(SmallVec::new, Wall::ura_dora_indicators),
        };
        let p = &self.players[winner as usize];
        let (win_tile, _) = p.last_drawn.expect("tsumo winner has last_drawn");
        let is_first = !self.any_call_or_kan && !p.has_discarded;
        let ctx = AgariContext {
            closed_counts: &p.hand.counts,
            melds: &p.melds,
            win_tile,
            is_tsumo: true,
            seat_wind: self.seat_wind(winner),
            round_wind: self.round_wind,
            is_riichi: p.is_riichi,
            is_double_riichi: p.is_double_riichi,
            is_ippatsu: p.is_ippatsu,
            is_rinshan: self.is_rinshan_turn,
            is_chankan: false,
            is_haitei: self.live_remaining == 0 && !self.is_rinshan_turn,
            is_houtei: false,
            is_tenhou: is_first && winner == self.oya,
            is_chiihou: is_first && winner != self.oya,
            total_aka_count: p.total_aka_with(false),
            kita_count: p.kita_count,
            dora_indicators: &self.dora_indicators,
            ura_dora_indicators: &ura,
            rules: self.rules.scoring,
        };
        let agari = score_agari(&ctx).expect("verified legal tsumo hora");
        let pao = self.resolve_pao(winner, &agari);
        let deltas = settle_hora_deltas_for_table(
            &agari,
            self.oya,
            winner,
            winner,
            self.honba,
            self.kyotaku,
            pao,
            self.rules.num_players,
            self.rules.honba_points,
            self.rules.tsumo_loss,
        );
        for (sc, &d) in self.scores.iter_mut().zip(deltas.iter()) {
            *sc += d;
        }
        self.kyotaku = 0;
        let mut wins = SmallVec::new();
        wins.push((winner, winner, agari, deltas));
        self.outcome = Some(KyokuOutcome::Hora {
            wins,
            total_deltas: deltas,
        });
        self.phase = DecisionPhase::Finished;
    }

    pub fn execute_ron_horas(
        &mut self,
        discarder: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        winners: &[u8],
        explicit_uras: Option<&[SmallVec<[Tile34; 5]>]>,
    ) {
        self.execute_ron_horas_ext(
            discarder,
            tile,
            is_aka,
            is_kakan,
            false,
            winners,
            explicit_uras,
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_ron_horas_ext(
        &mut self,
        discarder: u8,
        tile: Tile34,
        is_aka: bool,
        is_kakan: bool,
        is_kita: bool,
        winners: &[u8],
        explicit_uras: Option<&[SmallVec<[Tile34; 5]>]>,
    ) {
        let wall_ura = self
            .wall
            .as_ref()
            .map_or_else(SmallVec::new, Wall::ura_dora_indicators);

        let mut total_deltas = [0i32; 4];
        let mut wins = SmallVec::new();

        for (idx, &winner) in winners.iter().enumerate() {
            let ura_slice: &[Tile34] = match explicit_uras {
                Some(list) if idx < list.len() => &list[idx],
                _ => &wall_ura,
            };
            let p = &self.players[winner as usize];
            let mut c = p.hand.counts;
            c[tile.index()] += 1;
            let ctx = AgariContext {
                closed_counts: &c,
                melds: &p.melds,
                win_tile: tile,
                is_tsumo: false,
                seat_wind: self.seat_wind(winner),
                round_wind: self.round_wind,
                is_riichi: p.is_riichi,
                is_double_riichi: p.is_double_riichi,
                is_ippatsu: p.is_ippatsu,
                is_rinshan: false,
                is_chankan: is_kakan,
                is_haitei: false,
                is_houtei: self.live_remaining == 0 && !is_kakan && !is_kita,
                is_tenhou: false,
                is_chiihou: false,
                total_aka_count: p.total_aka_with(is_aka),
                kita_count: p.kita_count,
                dora_indicators: &self.dora_indicators,
                ura_dora_indicators: ura_slice,
                rules: self.rules.scoring,
            };
            let agari = score_agari(&ctx).expect("verified legal ron hora");
            let pao = self.resolve_pao(winner, &agari);
            let honba_for_this = if idx == 0 || !self.rules.double_ron_honba_atamahane {
                self.honba
            } else {
                0
            };
            let kyotaku_for_this = if idx == 0 { self.kyotaku } else { 0 };
            let deltas = settle_hora_deltas_for_table(
                &agari,
                self.oya,
                winner,
                discarder,
                honba_for_this,
                kyotaku_for_this,
                pao,
                self.rules.num_players,
                self.rules.honba_points,
                self.rules.tsumo_loss,
            );
            for i in 0..4 {
                self.scores[i] += deltas[i];
                total_deltas[i] += deltas[i];
            }
            wins.push((winner, discarder, agari, deltas));
        }
        self.kyotaku = 0;
        self.pending_reach_actor = None;
        self.outcome = Some(KyokuOutcome::Hora { wins, total_deltas });
        self.phase = DecisionPhase::Finished;
    }

    pub(crate) fn finish_abortive_draw(&mut self, reason: DrawReason) {
        self.outcome = Some(KyokuOutcome::Ryukyoku {
            reason,
            tenpai: [false; 4],
            deltas: [0; 4],
        });
        self.phase = DecisionPhase::Finished;
    }

    pub(crate) fn finish_exhaustive_draw(&mut self) {
        let p_cnt = self.rules.active_players();
        let mut tenpai = [false; 4];
        for (tp, pl) in tenpai[..p_cnt].iter_mut().zip(self.players[..p_cnt].iter()) {
            if pl.unknown_tiles == 0 {
                *tp = compute_shanten_for_players(
                    &pl.hand.counts,
                    pl.melds.len(),
                    self.rules.num_players,
                ) == 0;
            }
        }

        // Check Nagashi Mangan (流し満貫) across active seats `0..p_cnt`
        let mut nagashi_winners: SmallVec<[usize; 2]> = SmallVec::new();
        if self.rules.nagashi_mangan {
            for (s, pl) in self.players[..p_cnt].iter().enumerate() {
                if !pl.discards.is_empty()
                    && !pl.any_discard_called
                    && pl.discards.iter().all(|d| d.tile.is_terminal_or_honor())
                {
                    nagashi_winners.push(s);
                }
            }
        }

        let mut deltas = [0i32; 4];
        let reason = if !nagashi_winners.is_empty() {
            let mangan_score = AgariScore {
                yaku: SmallVec::new(),
                yaku_han: 0,
                dora_han: 0,
                aka_han: 0,
                ura_han: 0,
                kita_han: 0,
                total_han: 5,
                fu: 30,
                yakuman_multiplier: 0,
                base_points: 2000,
                hand_points: 0,
            };
            for &w in &nagashi_winners {
                let d = settle_hora_deltas_for_table(
                    &mangan_score,
                    self.oya,
                    w as u8,
                    w as u8,
                    0,
                    0,
                    None,
                    self.rules.num_players,
                    self.rules.honba_points,
                    self.rules.tsumo_loss,
                );
                for s in 0..p_cnt {
                    deltas[s] += d[s];
                }
            }
            DrawReason::NagashiMangan
        } else {
            let num_tenpai = tenpai[..p_cnt].iter().filter(|&&b| b).count();
            if (1..p_cnt).contains(&num_tenpai) {
                let bappu = self.rules.noten_bappu_total;
                let gain = bappu / (num_tenpai as i32);
                let loss = bappu / ((p_cnt - num_tenpai) as i32);
                for s in 0..p_cnt {
                    deltas[s] = if tenpai[s] { gain } else { -loss };
                }
            }
            DrawReason::Exhaustive
        };

        for (sc, &d) in self.scores.iter_mut().zip(deltas.iter()) {
            *sc += d;
        }
        self.outcome = Some(KyokuOutcome::Ryukyoku {
            reason,
            tenpai,
            deltas,
        });
        self.phase = DecisionPhase::Finished;
    }
}

/// Complete multi-kyoku `GameState` tracking East/South/West transitions, Agariyame/Tenpaiyame, and final settlement.
#[derive(Clone, Debug)]
pub struct GameState {
    pub rules: RulesetConfig,
    pub seed: u64,
    pub kyoku_counter: u64,
    /// Sequential round index: `0..P = E1..EP`, `P..2P = S1..SP`, `2P..3P = W1..WP` (`P = 4` or `3`).
    pub round_number: u8,
    pub honba: u8,
    pub kyotaku: u8,
    pub scores: [i32; 4],
    pub table_history: [SeatGameHistory; 4],
    pub kyoku: KyokuState,
    pub is_game_over: bool,
    pub final_ranks: Option<[u8; 4]>,
    pub final_utilities: Option<[f32; 4]>,
}

impl GameState {
    pub fn new(rules: RulesetConfig, seed: u64) -> Self {
        let p_cnt = rules.active_players();
        let mut scores = [0i32; 4];
        for slot in &mut scores[..p_cnt] {
            *slot = rules.start_score;
        }
        let wall = Wall::from_seed_for_players(seed, 0, rules.num_players);
        let kyoku = KyokuState::new_with_wall(rules, 0, 0, 0, 0, scores, wall);
        Self {
            rules,
            seed,
            kyoku_counter: 0,
            round_number: 0,
            honba: 0,
            kyotaku: 0,
            scores,
            table_history: [SeatGameHistory::default(); 4],
            kyoku,
            is_game_over: false,
            final_ranks: None,
            final_utilities: None,
        }
    }

    /// Compute the next game transition from a finished `KyokuState`.
    /// Returns `None` if the game terminates, or `Some((next_round_number, next_honba, next_kyotaku, scores))`.
    pub fn compute_next_kyoku_params(
        rules: &RulesetConfig,
        round_number: u8,
        honba: u8,
        kyotaku: u8,
        scores: [i32; 4],
        outcome: &KyokuOutcome,
    ) -> Option<(u8, u8, u8, [i32; 4])> {
        let p_cnt = rules.active_players();
        let p_u8 = p_cnt as u8;

        // 1. Bankruptcy (Tobi) check strictly over active seats `0..p_cnt`
        if rules.bust_ends_game && scores[..p_cnt].iter().any(|&s| s < 0) {
            return None;
        }

        let oya = round_number % p_u8;
        let is_all_last_or_later = round_number + 1 >= rules.base_rounds;

        // Helper: is `oya` Strictly 1st place (with initial-seat tie-break) and `>= return_score`?
        let oya_is_top_and_above_return = || -> bool {
            let os = scores[oya as usize];
            if os < rules.return_score {
                return false;
            }
            for j in 0..p_u8 {
                if j == oya {
                    continue;
                }
                let js = scores[j as usize];
                if js > os || (js == os && j < oya) {
                    return false;
                }
            }
            true
        };

        let (next_round, next_honba) = match outcome {
            KyokuOutcome::Hora { wins, .. } => {
                let dealer_won = wins.iter().any(|&(w, _, _, _)| w == oya);
                if dealer_won {
                    if rules.agariyame && is_all_last_or_later && oya_is_top_and_above_return() {
                        return None;
                    }
                    (round_number, honba + 1)
                } else {
                    (round_number + 1, 0)
                }
            }
            KyokuOutcome::Ryukyoku { reason, tenpai, .. } => {
                if reason.is_abortive() {
                    (round_number, honba + 1)
                } else if tenpai[oya as usize] {
                    if rules.tenpaiyame && is_all_last_or_later && oya_is_top_and_above_return() {
                        return None;
                    }
                    (round_number, honba + 1)
                } else {
                    (round_number + 1, honba + 1)
                }
            }
        };

        // Check if advancing `next_round` (oya-nagare) ends the game or enters/continues West extension
        if next_round > round_number && next_round >= rules.base_rounds {
            if !rules.west_extension {
                return None;
            }
            // Entering or continuing West extension (`base_rounds .. base_rounds + P`):
            // ends if any active player `>= return_score` OR if all `P` West rounds completed
            if scores[..p_cnt].iter().any(|&s| s >= rules.return_score)
                || next_round >= rules.base_rounds + p_u8
            {
                return None;
            }
        }

        Some((next_round, next_honba, kyotaku, scores))
    }

    /// Advance `GameState` after `self.kyoku` reaches `DecisionPhase::Finished`.
    pub fn advance_after_kyoku(&mut self) {
        if self.is_game_over {
            return;
        }
        let Some(outcome) = self.kyoku.outcome.clone() else {
            return;
        };
        self.scores = self.kyoku.scores;
        self.kyotaku = self.kyoku.kyotaku;
        self.kyoku
            .record_completed_into_history(&mut self.table_history);

        if let Some((nr, nh, nk, sc)) = Self::compute_next_kyoku_params(
            &self.rules,
            self.round_number,
            self.honba,
            self.kyotaku,
            self.scores,
            &outcome,
        ) {
            let p_u8 = self.rules.active_players() as u8;
            self.round_number = nr;
            self.honba = nh;
            self.kyotaku = nk;
            self.kyoku_counter += 1;
            let wall =
                Wall::from_seed_for_players(self.seed, self.kyoku_counter, self.rules.num_players);
            let mut next_k =
                KyokuState::new_with_wall(self.rules, nr / p_u8, nr % p_u8, nh, nk, sc, wall);
            next_k.table_history = self.table_history;
            self.kyoku = next_k;
        } else {
            self.is_game_over = true;
            let (ranks, utils) = self.rules.settle_final_game(self.scores, self.kyotaku);
            self.final_ranks = Some(ranks);
            self.final_utilities = Some(utils);
        }
    }
}
