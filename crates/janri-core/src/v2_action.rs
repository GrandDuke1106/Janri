//! `Janri v2` 684-dimensional atomic single-step action space (`34 tiles × 20 families + 4 global`),
//! `S_3` suit-equivariant action permutations, and the exact Frame Emission Contract stepper.
//!
//! Completely non-destructive to `Janri v1` (`Action(0..46)` and `KyokuState::apply_action` remain untouched).

use crate::action::{Action, DecisionPhase};
use crate::meld::{can_chi, chi_partners};
use crate::mjai::MjaiEvent;
use crate::ruleset::MultiRonPolicy;
use crate::state::{DrawReason, KyokuState};
use janri_shanten::{MeldKind, Tile34, tenpai_waits_mask_for_players};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

pub const V2_TILE_KEYS: usize = 34;
pub const V2_TILE_FAMILIES: usize = 20;
pub const V2_TILE_ACTIONS: usize = V2_TILE_KEYS * V2_TILE_FAMILIES; // 680
pub const V2_GLOBAL_ACTIONS: usize = 4;
pub const NUM_V2_ACTIONS: usize = V2_TILE_ACTIONS + V2_GLOBAL_ACTIONS; // 684

/// Per-tile action family (`0..20`) in `action_id = tile_row * 20 + family`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum V2TileFamily {
    Tedashi = 0,
    TedashiRed = 1,
    Tsumogiri = 2,
    TsumogiriRed = 3,
    RiichiTedashi = 4,
    RiichiTedashiRed = 5,
    RiichiTsumogiri = 6,
    RiichiTsumogiriRed = 7,
    /// Closed Kan (`Ankan`, holding 4 copies) or Added Kan (`Kakan`, holding 1 copy + existing open `Pon`).
    Kan = 8,
    Tsumo = 9,
    Ron = 10,
    /// Open `Pon` consuming 2 ordinary copies from own closed hand.
    Pon = 11,
    /// Open `Pon` consuming 1 red five + 1 ordinary copy from own closed hand.
    PonRed = 12,
    /// Open `Daiminkan` consuming all 3 held copies from own closed hand.
    OpenKan = 13,
    /// `Chi` where claimed tile is lowest `[t, t+1, t+2]`, consuming 2 ordinary copies from own closed hand.
    ChiLow = 14,
    /// `Chi` where claimed tile is middle `[t-1, t, t+1]`, consuming 2 ordinary copies from own closed hand.
    ChiMid = 15,
    /// `Chi` where claimed tile is highest `[t-2, t-1, t]`, consuming 2 ordinary copies from own closed hand.
    ChiHigh = 16,
    /// `ChiLow` consuming 1 red five + 1 ordinary copy from own closed hand.
    ChiLowRed = 17,
    /// `ChiMid` consuming 1 red five + 1 ordinary copy from own closed hand.
    ChiMidRed = 18,
    /// `ChiHigh` consuming 1 red five + 1 ordinary copy from own closed hand.
    ChiHighRed = 19,
}

impl V2TileFamily {
    #[inline]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Tedashi),
            1 => Some(Self::TedashiRed),
            2 => Some(Self::Tsumogiri),
            3 => Some(Self::TsumogiriRed),
            4 => Some(Self::RiichiTedashi),
            5 => Some(Self::RiichiTedashiRed),
            6 => Some(Self::RiichiTsumogiri),
            7 => Some(Self::RiichiTsumogiriRed),
            8 => Some(Self::Kan),
            9 => Some(Self::Tsumo),
            10 => Some(Self::Ron),
            11 => Some(Self::Pon),
            12 => Some(Self::PonRed),
            13 => Some(Self::OpenKan),
            14 => Some(Self::ChiLow),
            15 => Some(Self::ChiMid),
            16 => Some(Self::ChiHigh),
            17 => Some(Self::ChiLowRed),
            18 => Some(Self::ChiMidRed),
            19 => Some(Self::ChiHighRed),
            _ => None,
        }
    }

    #[inline]
    pub const fn is_riichi_discard(self) -> bool {
        matches!(
            self,
            Self::RiichiTedashi
                | Self::RiichiTedashiRed
                | Self::RiichiTsumogiri
                | Self::RiichiTsumogiriRed
        )
    }

    #[inline]
    pub const fn is_discard_or_riichi(self) -> bool {
        (self as u8) <= 7
    }
}

/// Decoded structure of a `V2Action(0..684)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2DecodedAction {
    Tile {
        tile: Tile34,
        family: V2TileFamily,
    },
    Pass,
    Kyuushu,
    /// 3-player Sanma North extraction (`682`; permanently masked illegal in 4-player Riichi).
    Kita,
    Noop,
}

/// Canonical 684-dimensional atomic action index (`0..684`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct V2Action(pub u16);

impl V2Action {
    pub const PASS: Self = Self(680);
    pub const KYUUSHU: Self = Self(681);
    pub const KITA: Self = Self(682);
    pub const DUMMY: Self = Self(682);
    pub const NOOP: Self = Self(683);

    #[inline]
    pub const fn new(id: u16) -> Option<Self> {
        if (id as usize) < NUM_V2_ACTIONS {
            Some(Self(id))
        } else {
            None
        }
    }

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    #[inline]
    pub const fn from_tile_family(tile: Tile34, family: V2TileFamily) -> Self {
        Self((tile.0 as u16) * (V2_TILE_FAMILIES as u16) + (family as u16))
    }

    #[inline]
    pub const fn decode(self) -> Option<V2DecodedAction> {
        let id = self.0 as usize;
        if id < V2_TILE_ACTIONS {
            let tile = Tile34((id / V2_TILE_FAMILIES) as u8);
            let fam = match V2TileFamily::from_u8((id % V2_TILE_FAMILIES) as u8) {
                Some(f) => f,
                None => return None,
            };
            Some(V2DecodedAction::Tile { tile, family: fam })
        } else {
            match id - V2_TILE_ACTIONS {
                0 => Some(V2DecodedAction::Pass),
                1 => Some(V2DecodedAction::Kyuushu),
                2 => Some(V2DecodedAction::Kita),
                3 => Some(V2DecodedAction::Noop),
                _ => None,
            }
        }
    }

    /// If `self` is an atomic Riichi declaration (`families 4..=7`), returns the corresponding
    /// non-Riichi `Dahai` action (`families 0..=3`) for answering a live MJAI server's echoed `reach`
    /// with zero extra neural forward passes.
    #[inline]
    pub const fn riichi_followup_dahai(self) -> Option<Self> {
        if (self.0 as usize) < V2_TILE_ACTIONS {
            let fam = (self.0 as usize) % V2_TILE_FAMILIES;
            if fam >= 4 && fam <= 7 {
                return Some(Self(self.0 - 4));
            }
        }
        None
    }

    /// Permute `self` under an `$S_3$` suit permutation `suit_perm` (`new_suit = suit_perm[old_suit]`).
    #[inline]
    pub const fn permute_suit(self, suit_perm: &[usize; 3]) -> Self {
        let id = self.0 as usize;
        if id < 27 * V2_TILE_FAMILIES {
            let old_tile = id / V2_TILE_FAMILIES;
            let fam = id % V2_TILE_FAMILIES;
            let old_suit = old_tile / 9;
            let rank = old_tile % 9;
            let new_tile = suit_perm[old_suit] * 9 + rank;
            Self((new_tile * V2_TILE_FAMILIES + fam) as u16)
        } else {
            self
        }
    }

    pub fn label(self) -> String {
        match self.decode() {
            Some(V2DecodedAction::Pass) => "pass".to_string(),
            Some(V2DecodedAction::Kyuushu) => "kyuushu".to_string(),
            Some(V2DecodedAction::Kita) => "kita".to_string(),
            Some(V2DecodedAction::Noop) => "noop".to_string(),
            Some(V2DecodedAction::Tile { tile, family }) => {
                let ord = tile.to_mjai_str(false);
                let red = tile.to_mjai_str(tile.aka_slot().is_some());
                match family {
                    V2TileFamily::Tedashi => format!("dahai {ord} (tedashi)"),
                    V2TileFamily::TedashiRed => format!("dahai {red} (tedashi)"),
                    V2TileFamily::Tsumogiri => format!("dahai {ord} (tsumogiri)"),
                    V2TileFamily::TsumogiriRed => format!("dahai {red} (tsumogiri)"),
                    V2TileFamily::RiichiTedashi => format!("reach+dahai {ord} (tedashi)"),
                    V2TileFamily::RiichiTedashiRed => format!("reach+dahai {red} (tedashi)"),
                    V2TileFamily::RiichiTsumogiri => format!("reach+dahai {ord} (tsumogiri)"),
                    V2TileFamily::RiichiTsumogiriRed => format!("reach+dahai {red} (tsumogiri)"),
                    V2TileFamily::Kan => format!("kan {ord}"),
                    V2TileFamily::Tsumo => format!("tsumo {ord}"),
                    V2TileFamily::Ron => format!("ron {ord}"),
                    V2TileFamily::Pon => format!("pon {ord}"),
                    V2TileFamily::PonRed => format!("pon {ord} (red)"),
                    V2TileFamily::OpenKan => format!("daiminkan {ord}"),
                    V2TileFamily::ChiLow => format!("chi_low {ord}"),
                    V2TileFamily::ChiMid => format!("chi_mid {ord}"),
                    V2TileFamily::ChiHigh => format!("chi_high {ord}"),
                    V2TileFamily::ChiLowRed => format!("chi_low {ord} (red)"),
                    V2TileFamily::ChiMidRed => format!("chi_mid {ord} (red)"),
                    V2TileFamily::ChiHighRed => format!("chi_high {ord} (red)"),
                }
            }
            None => format!("invalid({})", self.0),
        }
    }
}

/// Permute a 684-element slice (`logits`, `probs`, or `Q[:, r]`) under `$S_3$` `suit_perm`.
#[inline]
pub fn permute_v2_action_array<T: Copy>(
    src: &[T; NUM_V2_ACTIONS],
    suit_perm: &[usize; 3],
) -> [T; NUM_V2_ACTIONS] {
    let mut dst = *src;
    for (old_suit, &new_suit) in suit_perm.iter().enumerate() {
        let src_off = old_suit * 9 * V2_TILE_FAMILIES;
        let dst_off = new_suit * 9 * V2_TILE_FAMILIES;
        let len = 9 * V2_TILE_FAMILIES;
        dst[dst_off..dst_off + len].copy_from_slice(&src[src_off..src_off + len]);
    }
    dst
}

/// Compact stack-allocated 684-bit legal action mask (`11 * 64 = 704` bits).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct V2LegalMask(pub [u64; 11]);

impl V2LegalMask {
    pub const EMPTY: Self = Self([0u64; 11]);
    pub const NOOP_ONLY: Self = {
        let mut w = [0u64; 11];
        w[683 / 64] = 1u64 << (683 % 64);
        Self(w)
    };

    #[inline]
    pub const fn set(&mut self, action: V2Action) {
        let idx = action.0 as usize;
        if idx < NUM_V2_ACTIONS {
            self.0[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub const fn set_raw(&mut self, idx: usize) {
        if idx < NUM_V2_ACTIONS {
            self.0[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    #[inline]
    pub const fn contains(self, action: V2Action) -> bool {
        let idx = action.0 as usize;
        if idx < NUM_V2_ACTIONS {
            (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub const fn contains_raw(self, idx: usize) -> bool {
        if idx < NUM_V2_ACTIONS {
            (self.0[idx >> 6] & (1u64 << (idx & 63))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub const fn count(self) -> u32 {
        let mut c = 0u32;
        let mut i = 0;
        while i < 11 {
            c += self.0[i].count_ones();
            i += 1;
        }
        c
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        let mut i = 0;
        while i < 11 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// True iff `legal_count == 1` (e.g. passive `NOOP` or forced Riichi `TSUMOGIRI`).
    #[inline]
    pub const fn is_forced(self) -> bool {
        self.count() == 1
    }

    #[inline]
    pub fn is_noop_only(self) -> bool {
        self == Self::NOOP_ONLY
    }

    #[inline]
    pub const fn first_action(self) -> Option<V2Action> {
        let mut i = 0;
        while i < 11 {
            let w = self.0[i];
            if w != 0 {
                let id = (i * 64 + (w.trailing_zeros() as usize)) as u16;
                return V2Action::new(id);
            }
            i += 1;
        }
        None
    }

    pub fn iter(self) -> impl Iterator<Item = V2Action> {
        let mut words = self.0;
        let mut word_idx = 0usize;
        core::iter::from_fn(move || {
            while word_idx < 11 {
                let w = words[word_idx];
                if w != 0 {
                    let tz = w.trailing_zeros() as usize;
                    words[word_idx] &= w - 1;
                    let id = (word_idx * 64 + tz) as u16;
                    return V2Action::new(id);
                }
                word_idx += 1;
            }
            None
        })
    }

    pub fn to_u8_array(self) -> [u8; NUM_V2_ACTIONS] {
        let mut out = [0u8; NUM_V2_ACTIONS];
        for act in self.iter() {
            out[act.index()] = 1;
        }
        out
    }

    pub fn from_u8_slice(slice: &[u8]) -> Self {
        let mut m = Self::EMPTY;
        for (i, &v) in slice.iter().take(NUM_V2_ACTIONS).enumerate() {
            if v != 0 {
                m.set_raw(i);
            }
        }
        m
    }

    #[inline]
    pub fn permute_suit(self, suit_perm: &[usize; 3]) -> Self {
        let mut out = Self::EMPTY;
        for act in self.iter() {
            out.set(act.permute_suit(suit_perm));
        }
        out
    }
}

/// Claim priority of a `V2Action` inside a `DecisionPhase::Claim` window:
/// `Ron = 3 > Pon / PonRed / OpenKan = 2 > Chi* = 1 > Pass / others = 0`.
#[inline]
pub const fn v2_action_claim_priority(act: V2Action) -> u8 {
    match act.decode() {
        Some(V2DecodedAction::Tile { family, .. }) => match family {
            V2TileFamily::Ron => 3,
            V2TileFamily::Pon | V2TileFamily::PonRed | V2TileFamily::OpenKan => 2,
            V2TileFamily::ChiLow
            | V2TileFamily::ChiMid
            | V2TileFamily::ChiHigh
            | V2TileFamily::ChiLowRed
            | V2TileFamily::ChiMidRed
            | V2TileFamily::ChiHighRed => 1,
            _ => 0,
        },
        _ => 0,
    }
}

/// Claim priority of a V1 `Action` inside a `DecisionPhase::Claim` window:
/// `HORA = 3 > PON / KAN = 2 > CHI_* = 1 > PASS / others = 0`.
#[inline]
pub const fn v1_action_claim_priority(act: Action) -> u8 {
    match act {
        Action::HORA => 3,
        Action::PON | Action::KAN => 2,
        Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH => 1,
        _ => 0,
    }
}

/// Maximum legal claim priority (`0..=3`) available in `mask`.
#[inline]
pub fn v2_max_legal_claim_priority(mask: V2LegalMask) -> u8 {
    let mut best = 0u8;
    for act in mask.iter() {
        let p = v2_action_claim_priority(act);
        if p > best {
            best = p;
            if best == 3 {
                break;
            }
        }
    }
    best
}

/// Identify non-forced claim seats (`0..P`) whose action on the current `DecisionPhase::Claim`
/// tick is **causally overridden** (in online self-play) / **right-censored** (in offline logs):
///
/// 1. When at least one seat claims `Ron` (`prio == 3`):
///    - Under `MultiRonPolicy::Atamahane`, let `first_ron_off` be the minimum counterclockwise
///      offset `(s + P - discarder) % P` among `Ron` claimants: every active seat `s` with
///      `max_legal_prio(s) < 3` OR `offset(s) > first_ron_off` is overridden (`true`), while
///      upstream `Ron`-capable passers (`max_legal_prio == 3 && offset < first_ron_off`) and
///      the head-bump winner (`offset == first_ron_off`) are causally effective (`false`).
///    - Under `DoubleRon` / `DoubleRonTripleAbort`, every active seat with `max_legal_prio(s) < 3`
///      is overridden (`true`), while all `Ron`-capable seats (`max_legal_prio == 3`) are effective (`false`).
/// 2. When nobody claims `Ron` and a post-discard abortive draw (`Suukantsu`, `SuuchaRiichi`,
///    `SuufonRenda`) triggers before `Pon/Kan/Chi` resolution (or `force_post_discard_abort` is set
///    from an offline `Ryukyoku` event): every active seat with `max_legal_prio(s) < 3` is overridden (`true`).
/// 3. When nobody claims `Ron` (and no abortive draw fires) and a seat claims `Pon / OpenKan` (`prio == 2`):
///    every active seat with `max_legal_prio(s) < 2` (`Chi`-only shimocha) — or downstream `prio == 2`
///    beyond `first_pon_off` — is overridden (`true`), while `Ron`-capable passers (`max_legal_prio == 3`)
///    and the `Pon / OpenKan` caller remain causally effective (`false`).
/// 4. When `Chi` wins or all seats `Pass` (`winning_prio <= 1`), no seat is overridden (`[false; 4]`).
pub fn compute_v2_claim_overridden_seats(
    kyoku: &KyokuState,
    legal_masks: &[Option<V2LegalMask>; 4],
    chosen_prios: &[u8; 4],
    force_post_discard_abort: bool,
) -> [bool; 4] {
    let mut overridden = [false; 4];
    let DecisionPhase::Claim {
        discarder,
        tile,
        is_kakan,
        is_ankan,
        is_kita,
        ..
    } = kyoku.phase
    else {
        return overridden;
    };

    let p_cnt = kyoku.rules.active_players();
    let p_u8 = p_cnt as u8;

    // 1. Check `Ron` (`prio == 3`) in counterclockwise order from `discarder`.
    let mut first_ron_off: Option<u8> = None;
    for offset in 1..p_u8 {
        let s = (discarder + offset) % p_u8;
        if chosen_prios[s as usize] == 3 {
            first_ron_off = Some(offset);
            break;
        }
    }
    if let Some(r_off) = first_ron_off {
        let is_atamahane = kyoku.rules.multi_ron == MultiRonPolicy::Atamahane;
        for offset in 1..p_u8 {
            let s = ((discarder + offset) % p_u8) as usize;
            if let Some(m) = legal_masks[s]
                && !m.is_forced()
            {
                let max_p = v2_max_legal_claim_priority(m);
                if max_p < 3 || (is_atamahane && offset > r_off) {
                    overridden[s] = true;
                }
            }
        }
        return overridden;
    }

    // 2. Check post-discard abortive draws (`Suukantsu`, `SuuchaRiichi`, `SuufonRenda`) when nobody Ron'd.
    let natural_abort = !is_kita
        && !is_kakan
        && !is_ankan
        && kyoku.rules.abortive_draws
        && ((kyoku.total_kans == 4 && kyoku.kan_owners_mask.count_ones() >= 2)
            || (!kyoku.rules.is_sanma()
                && ((0..p_cnt).all(|i| {
                    kyoku.players[i].is_riichi || kyoku.pending_reach_actor == Some(i as u8)
                }) || (!kyoku.any_call_or_kan
                    && tile.is_wind()
                    && kyoku.players[..p_cnt]
                        .iter()
                        .all(|pl| pl.discards.len() == 1 && pl.discards[0].tile == tile)))));
    if force_post_discard_abort || natural_abort {
        for offset in 1..p_u8 {
            let s = ((discarder + offset) % p_u8) as usize;
            if let Some(m) = legal_masks[s]
                && !m.is_forced()
                && v2_max_legal_claim_priority(m) < 3
            {
                overridden[s] = true;
            }
        }
        return overridden;
    }

    // 3. Check `Pon / OpenKan` (`prio == 2`).
    let mut first_pon_off: Option<u8> = None;
    for offset in 1..p_u8 {
        let s = (discarder + offset) % p_u8;
        if chosen_prios[s as usize] == 2 {
            first_pon_off = Some(offset);
            break;
        }
    }
    if let Some(p_off) = first_pon_off {
        for offset in 1..p_u8 {
            let s = ((discarder + offset) % p_u8) as usize;
            if let Some(m) = legal_masks[s]
                && !m.is_forced()
            {
                let max_p = v2_max_legal_claim_priority(m);
                if max_p < 2 || (max_p == 2 && offset > p_off) {
                    overridden[s] = true;
                }
            }
        }
        return overridden;
    }

    overridden
}

/// Compute capacity-filtered 34-bit tenpai wait mask excluding tiles where `closed_hand[w] + self_melds[w] >= 4`.
#[inline]
pub fn v2_meld_capped_waits_mask(counts: &[u8; 34], melds: &[janri_shanten::MeldInfo]) -> u64 {
    v2_meld_capped_waits_mask_for_players(counts, melds, 4, 0)
}

/// Compute capacity-filtered 34-bit tenpai wait mask for `num_players` (`4` or `3`),
/// excluding tiles where `closed_hand[w] + self_melds[w] >= 4`.
/// Note: In Tenhou (`00b9`) and Mahjong Soul 3-player Sanma, self-extracted Norths (`Kita`) are
/// NOT part of `closed_hand + self_melds`, so karaten North-tanki Riichi after 3 self-extracted
/// Norths remains legal (consistent with exhaustive-draw tenpai rules).
#[inline]
pub fn v2_meld_capped_waits_mask_for_players(
    counts: &[u8; 34],
    melds: &[janri_shanten::MeldInfo],
    num_players: u8,
    _self_kita_count: u8,
) -> u64 {
    let raw = tenpai_waits_mask_for_players(counts, melds.len(), num_players);
    if raw == 0 || melds.is_empty() {
        return raw;
    }
    let mut self_exposed = [0u8; 34];
    for m in melds {
        match m.kind {
            MeldKind::Chi => {
                let b = m.base_tile.index();
                if b + 2 < 27 {
                    self_exposed[b] += 1;
                    self_exposed[b + 1] += 1;
                    self_exposed[b + 2] += 1;
                }
            }
            MeldKind::Pon => {
                self_exposed[m.base_tile.index()] += 3;
            }
            MeldKind::Daiminkan | MeldKind::Kakan | MeldKind::Ankan => {
                self_exposed[m.base_tile.index()] += 4;
            }
        }
    }
    let mut filtered = 0u64;
    for t in 0..34usize {
        if (raw & (1u64 << t)) != 0 && counts[t].saturating_add(self_exposed[t]) < 4 {
            filtered |= 1u64 << t;
        }
    }
    filtered
}

impl KyokuState {
    /// Compute the exact 684-bit `V2LegalMask` for `seat` at the current table state.
    /// When `seat` has no active decision right (e.g., passive public event observation or `Finished`),
    /// returns `V2LegalMask::NOOP_ONLY` (`action 683`).
    pub fn legal_v2_actions(&self, seat: u8) -> V2LegalMask {
        let p_u8 = self.rules.active_players() as u8;
        if seat >= p_u8 {
            return V2LegalMask::NOOP_ONLY;
        }
        let is_sanma = self.rules.is_sanma();
        let p = &self.players[seat as usize];
        if p.unknown_tiles > 0 || self.phase == DecisionPhase::Finished {
            return V2LegalMask::NOOP_ONLY;
        }

        let mut mask = V2LegalMask::EMPTY;

        match self.phase {
            DecisionPhase::SelfTurn { actor } | DecisionPhase::MeldDiscard { actor } => {
                if actor != seat {
                    return V2LegalMask::NOOP_ONLY;
                }
                let after_call = matches!(self.phase, DecisionPhase::MeldDiscard { .. });

                // 1. Tsumo Hora check
                if !after_call
                    && let Some((drawn_t, _)) = p.last_drawn
                    && (!is_sanma || drawn_t.is_sanma_tile())
                    && self.can_tsumo_hora(seat)
                {
                    mask.set(V2Action::from_tile_family(drawn_t, V2TileFamily::Tsumo));
                }

                // 2. Atomic Riichi eligibility (`live_remaining >= P`)
                let riichi_ok = !after_call
                    && !p.is_riichi
                    && !p.reach_declared
                    && p.is_menzen()
                    && (self.rules.allow_riichi_below_1000 || self.scores[seat as usize] >= 1000)
                    && self.live_remaining >= p_u8;

                // 3. Discards (Tedashi / Tsumogiri, Ordinary / Red) + Atomic Riichi Discards
                if p.is_riichi && !after_call {
                    if let Some((drawn_t, drawn_red)) = p.last_drawn
                        && (!is_sanma || drawn_t.is_sanma_tile())
                    {
                        let fam = if drawn_red {
                            V2TileFamily::TsumogiriRed
                        } else {
                            V2TileFamily::Tsumogiri
                        };
                        mask.set(V2Action::from_tile_family(drawn_t, fam));
                    }
                } else {
                    let forbid = if after_call { self.kuikae_forbidden } else { 0 };
                    for t in 0..34u8 {
                        if is_sanma && !Tile34(t).is_sanma_tile() {
                            continue;
                        }
                        let total = p.hand.counts[t as usize];
                        if total == 0 || (forbid & (1u64 << t)) != 0 {
                            continue;
                        }
                        let tile = Tile34(t);
                        let red = u8::from(tile.aka_slot().is_some_and(|s| p.hand.aka[s]));
                        let ord = total.saturating_sub(red);
                        let is_drawn_ord = !after_call && p.last_drawn == Some((tile, false));
                        let is_drawn_red = !after_call && p.last_drawn == Some((tile, true));

                        let tenpai_after = if riichi_ok {
                            let mut cand = p.hand.counts;
                            cand[t as usize] -= 1;
                            v2_meld_capped_waits_mask_for_players(
                                &cand,
                                &p.melds,
                                self.rules.num_players,
                                p.kita_count,
                            ) != 0
                        } else {
                            false
                        };

                        if ord > u8::from(is_drawn_ord) {
                            mask.set(V2Action::from_tile_family(tile, V2TileFamily::Tedashi));
                            if tenpai_after {
                                mask.set(V2Action::from_tile_family(
                                    tile,
                                    V2TileFamily::RiichiTedashi,
                                ));
                            }
                        }
                        if red > u8::from(is_drawn_red) {
                            mask.set(V2Action::from_tile_family(tile, V2TileFamily::TedashiRed));
                            if tenpai_after {
                                mask.set(V2Action::from_tile_family(
                                    tile,
                                    V2TileFamily::RiichiTedashiRed,
                                ));
                            }
                        }
                        if is_drawn_ord && ord > 0 {
                            mask.set(V2Action::from_tile_family(tile, V2TileFamily::Tsumogiri));
                            if tenpai_after {
                                mask.set(V2Action::from_tile_family(
                                    tile,
                                    V2TileFamily::RiichiTsumogiri,
                                ));
                            }
                        }
                        if is_drawn_red && red > 0 {
                            mask.set(V2Action::from_tile_family(tile, V2TileFamily::TsumogiriRed));
                            if tenpai_after {
                                mask.set(V2Action::from_tile_family(
                                    tile,
                                    V2TileFamily::RiichiTsumogiriRed,
                                ));
                            }
                        }
                    }
                }

                // 4. Single-step Ankan / Kakan (`KAN` family 8, per tile!)
                if !after_call {
                    let mut k_mask = self.kan_candidates_mask(seat);
                    while k_mask != 0 {
                        let t = k_mask.trailing_zeros() as u8;
                        k_mask &= k_mask - 1;
                        mask.set(V2Action::from_tile_family(Tile34(t), V2TileFamily::Kan));
                    }
                }

                // 5. 3-player Sanma `KITA` (`682`):
                // Legal on own draw turn (`!after_call`), non-Haitei (`live_remaining > 0`), holding `4z` (`Tile34::N`);
                // if already in Riichi, ONLY legal when the just-drawn tile is `4z` (pre-Riichi `4z` in closed hand is forbidden!).
                if is_sanma
                    && !after_call
                    && self.live_remaining > 0
                    && p.hand.counts[Tile34::N.index()] > 0
                    && (!p.is_riichi || p.last_drawn.is_some_and(|(dt, _)| dt == Tile34::N))
                {
                    mask.set(V2Action::KITA);
                }

                // 6. Kyuushu Kyuuhai (`681`)
                if !after_call
                    && self.rules.abortive_draws
                    && !self.any_call_or_kan
                    && !p.has_discarded
                    && p.distinct_yaochuu_in_hand() >= 9
                {
                    mask.set(V2Action::KYUUSHU);
                }

                if mask.is_empty() {
                    return V2LegalMask::NOOP_ONLY;
                }
                mask
            }

            DecisionPhase::Claim {
                discarder,
                tile,
                is_aka,
                is_kakan,
                is_ankan,
                is_kita,
            } => {
                if discarder == seat || (is_sanma && !tile.is_sanma_tile()) {
                    return V2LegalMask::NOOP_ONLY;
                }
                let mut any_claim = false;

                // 1. Ron / Chankan / Robbing Kita (`RON` family 10; note `is_kita` does NOT confer 1-han Chankan yaku)
                if self.can_ron_hora_ext(seat, tile, is_aka, is_kakan, is_ankan, is_kita) {
                    mask.set(V2Action::from_tile_family(tile, V2TileFamily::Ron));
                    any_claim = true;
                }

                // Suppress Pon / OpenKan / Chi if 4 split kans are already on the table (post-discard Suukantsu abort).
                let four_kan_abort_discard = self.rules.abortive_draws
                    && self.total_kans >= 4
                    && self.kan_owners_mask.count_ones() >= 2;

                if !is_kakan
                    && !is_ankan
                    && !is_kita
                    && !p.is_riichi
                    && !p.reach_declared
                    && self.live_remaining > 0
                    && !four_kan_abort_discard
                {
                    let ct = tile.index();
                    let total = p.hand.counts[ct];
                    let red = u8::from(tile.aka_slot().is_some_and(|s| p.hand.aka[s]));
                    let ord = total.saturating_sub(red);

                    let has_non_ct_tile = p
                        .hand
                        .counts
                        .iter()
                        .enumerate()
                        .any(|(t, &c)| t != ct && c > 0);

                    if has_non_ct_tile && ord >= 2 {
                        mask.set(V2Action::from_tile_family(tile, V2TileFamily::Pon));
                        any_claim = true;
                    }
                    if has_non_ct_tile && red >= 1 && ord >= 1 {
                        mask.set(V2Action::from_tile_family(tile, V2TileFamily::PonRed));
                        any_claim = true;
                    }
                    if total >= 3 && self.total_kans < 4 {
                        mask.set(V2Action::from_tile_family(tile, V2TileFamily::OpenKan));
                        any_claim = true;
                    }

                    // Chi (4-player ONLY, from Kamicha only, suited tiles only)
                    if !is_sanma && (discarder + 1) % 4 == seat && tile.is_suited() {
                        for &(chi_v1, fam_plain, fam_red) in &[
                            (
                                Action::CHI_LOW,
                                V2TileFamily::ChiLow,
                                V2TileFamily::ChiLowRed,
                            ),
                            (
                                Action::CHI_MID,
                                V2TileFamily::ChiMid,
                                V2TileFamily::ChiMidRed,
                            ),
                            (
                                Action::CHI_HIGH,
                                V2TileFamily::ChiHigh,
                                V2TileFamily::ChiHighRed,
                            ),
                        ] {
                            if can_chi(&p.hand, chi_v1, tile)
                                && let Some((_, p1, p2)) = chi_partners(chi_v1, tile)
                            {
                                let r1 = u8::from(p1.aka_slot().is_some_and(|s| p.hand.aka[s]));
                                let o1 = p.hand.counts[p1.index()].saturating_sub(r1);
                                let r2 = u8::from(p2.aka_slot().is_some_and(|s| p.hand.aka[s]));
                                let o2 = p.hand.counts[p2.index()].saturating_sub(r2);

                                if o1 >= 1 && o2 >= 1 {
                                    mask.set(V2Action::from_tile_family(tile, fam_plain));
                                    any_claim = true;
                                }
                                if (r1 >= 1 && o2 >= 1) || (o1 >= 1 && r2 >= 1) {
                                    mask.set(V2Action::from_tile_family(tile, fam_red));
                                    any_claim = true;
                                }
                            }
                        }
                    }
                }

                if any_claim {
                    mask.set(V2Action::PASS);
                    mask
                } else {
                    V2LegalMask::NOOP_ONLY
                }
            }

            // V1-only micro-states (`ReachDiscard` / `KanSelect`) or `Finished`.
            DecisionPhase::ReachDiscard { .. }
            | DecisionPhase::KanSelect { .. }
            | DecisionPhase::Finished => V2LegalMask::NOOP_ONLY,
        }
    }
}

/// Convert a chosen `V2Action` by `seat` in `kyoku` into its outgoing `MjaiEvent` response.
/// When `for_live_reply == true`, an atomic Riichi action (`families 4..=7`) first emits
/// `MjaiEvent::Reach { actor: seat }`, and the caller caches `action.riichi_followup_dahai()`
/// to reply immediately to the server's echoed `reach` event with 0 extra forward passes.
pub fn v2_action_to_mjai_response(
    kyoku: &KyokuState,
    seat: u8,
    action: V2Action,
    for_live_reply: bool,
) -> MjaiEvent {
    let p = &kyoku.players[seat as usize];
    match action.decode() {
        Some(V2DecodedAction::Pass | V2DecodedAction::Noop) | None => MjaiEvent::None,
        Some(V2DecodedAction::Kita) => MjaiEvent::Kita {
            actor: seat,
            pai: "N".to_string(),
        },
        Some(V2DecodedAction::Kyuushu) => MjaiEvent::Ryukyoku {
            reason: Some("kyushukyuhai".to_string()),
            deltas: None,
            scores: None,
        },
        Some(V2DecodedAction::Tile { tile, family }) => match family {
            V2TileFamily::Tedashi
            | V2TileFamily::TedashiRed
            | V2TileFamily::Tsumogiri
            | V2TileFamily::TsumogiriRed => {
                let is_aka = matches!(
                    family,
                    V2TileFamily::TedashiRed | V2TileFamily::TsumogiriRed
                ) && tile.aka_slot().is_some();
                let tsumogiri =
                    matches!(family, V2TileFamily::Tsumogiri | V2TileFamily::TsumogiriRed);
                MjaiEvent::Dahai {
                    actor: seat,
                    pai: tile.to_mjai_str(is_aka).to_string(),
                    tsumogiri,
                }
            }
            V2TileFamily::RiichiTedashi
            | V2TileFamily::RiichiTedashiRed
            | V2TileFamily::RiichiTsumogiri
            | V2TileFamily::RiichiTsumogiriRed => {
                if for_live_reply {
                    MjaiEvent::Reach { actor: seat }
                } else {
                    let is_aka = matches!(
                        family,
                        V2TileFamily::RiichiTedashiRed | V2TileFamily::RiichiTsumogiriRed
                    ) && tile.aka_slot().is_some();
                    let tsumogiri = matches!(
                        family,
                        V2TileFamily::RiichiTsumogiri | V2TileFamily::RiichiTsumogiriRed
                    );
                    MjaiEvent::Dahai {
                        actor: seat,
                        pai: tile.to_mjai_str(is_aka).to_string(),
                        tsumogiri,
                    }
                }
            }
            V2TileFamily::Kan => {
                if p.hand.counts[tile.index()] == 4 {
                    let has_aka = tile.aka_slot().is_some_and(|s| p.hand.aka[s]);
                    MjaiEvent::Ankan {
                        actor: seat,
                        consumed: [
                            tile.to_mjai_str(has_aka).to_string(),
                            tile.to_mjai_str(false).to_string(),
                            tile.to_mjai_str(false).to_string(),
                            tile.to_mjai_str(false).to_string(),
                        ],
                    }
                } else {
                    let add_aka = tile.aka_slot().is_some_and(|s| p.hand.aka[s]);
                    let meld_aka = p
                        .melds
                        .iter()
                        .find(|m| m.kind == MeldKind::Pon && m.base_tile == tile)
                        .is_some_and(|m| m.aka_count > 0);
                    MjaiEvent::Kakan {
                        actor: seat,
                        pai: tile.to_mjai_str(add_aka).to_string(),
                        consumed: [
                            tile.to_mjai_str(meld_aka).to_string(),
                            tile.to_mjai_str(false).to_string(),
                            tile.to_mjai_str(false).to_string(),
                        ],
                    }
                }
            }
            V2TileFamily::Tsumo => {
                let (wt, w_aka) = p.last_drawn.unwrap_or((tile, false));
                MjaiEvent::Hora {
                    actor: seat,
                    target: seat,
                    pai: Some(wt.to_mjai_str(w_aka).to_string()),
                    ura_markers: Vec::new(),
                    deltas: None,
                    scores: None,
                }
            }
            V2TileFamily::Ron => {
                let DecisionPhase::Claim {
                    discarder,
                    tile: ct,
                    is_aka,
                    ..
                } = kyoku.phase
                else {
                    return MjaiEvent::None;
                };
                MjaiEvent::Hora {
                    actor: seat,
                    target: discarder,
                    pai: Some(ct.to_mjai_str(is_aka).to_string()),
                    ura_markers: Vec::new(),
                    deltas: None,
                    scores: None,
                }
            }
            V2TileFamily::Pon | V2TileFamily::PonRed => {
                let DecisionPhase::Claim {
                    discarder,
                    tile: ct,
                    is_aka,
                    ..
                } = kyoku.phase
                else {
                    return MjaiEvent::None;
                };
                let use_own_red =
                    family == V2TileFamily::PonRed && ct.aka_slot().is_some_and(|s| p.hand.aka[s]);
                MjaiEvent::Pon {
                    actor: seat,
                    target: discarder,
                    pai: ct.to_mjai_str(is_aka).to_string(),
                    consumed: [
                        ct.to_mjai_str(use_own_red).to_string(),
                        ct.to_mjai_str(false).to_string(),
                    ],
                }
            }
            V2TileFamily::OpenKan => {
                let DecisionPhase::Claim {
                    discarder,
                    tile: ct,
                    is_aka,
                    ..
                } = kyoku.phase
                else {
                    return MjaiEvent::None;
                };
                let has_aka_in_hand = ct.aka_slot().is_some_and(|s| p.hand.aka[s]) && !is_aka;
                MjaiEvent::Daiminkan {
                    actor: seat,
                    target: discarder,
                    pai: ct.to_mjai_str(is_aka).to_string(),
                    consumed: [
                        ct.to_mjai_str(has_aka_in_hand).to_string(),
                        ct.to_mjai_str(false).to_string(),
                        ct.to_mjai_str(false).to_string(),
                    ],
                }
            }
            V2TileFamily::ChiLow
            | V2TileFamily::ChiMid
            | V2TileFamily::ChiHigh
            | V2TileFamily::ChiLowRed
            | V2TileFamily::ChiMidRed
            | V2TileFamily::ChiHighRed => {
                let DecisionPhase::Claim {
                    discarder,
                    tile: ct,
                    is_aka,
                    ..
                } = kyoku.phase
                else {
                    return MjaiEvent::None;
                };
                let (chi_v1, use_red) = match family {
                    V2TileFamily::ChiLow => (Action::CHI_LOW, false),
                    V2TileFamily::ChiMid => (Action::CHI_MID, false),
                    V2TileFamily::ChiHigh => (Action::CHI_HIGH, false),
                    V2TileFamily::ChiLowRed => (Action::CHI_LOW, true),
                    V2TileFamily::ChiMidRed => (Action::CHI_MID, true),
                    V2TileFamily::ChiHighRed => (Action::CHI_HIGH, true),
                    _ => unreachable!(),
                };
                let Some((_, p1, p2)) = chi_partners(chi_v1, ct) else {
                    return MjaiEvent::None;
                };
                let a1 = use_red && p1.aka_slot().is_some_and(|s| p.hand.aka[s]);
                let a2 = use_red && !a1 && p2.aka_slot().is_some_and(|s| p.hand.aka[s]);
                MjaiEvent::Chi {
                    actor: seat,
                    target: discarder,
                    pai: ct.to_mjai_str(is_aka).to_string(),
                    consumed: [
                        p1.to_mjai_str(a1).to_string(),
                        p2.to_mjai_str(a2).to_string(),
                    ],
                }
            }
        },
    }
}

/// Frame Emission Contract disposition for an incoming `MjaiEvent` from `hero_seat`'s perspective:
/// - Hidden opponent `Tsumo("?")`: `EmitNone` (0 redundant frames).
/// - Own `Tsumo`: `EmitFrame` (1 active frame).
/// - Public opponent `Dahai` / `Ankan` / `Kakan` / `Daiminkan`: `EmitFrame` (claim window or `NOOP`).
/// - Own `Dahai` / `Ankan` / `Kakan` / `Daiminkan`: `EmitNone` (`hero` already acted on the preceding turn/claim frame).
/// - Any `Chi` / `Pon`: `EmitFrame` (`hero == actor` active post-call `MeldDiscard`; `hero != actor` passive `NOOP`).
/// - `StartGame` / `StartKyoku`: `ResetRing` (clears `RingHistory`, 0 frames).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum V2MjaiFrameDisposition {
    ResetRing,
    EmitFrame,
    EmitNone,
}

#[inline]
pub fn classify_v2_mjai_frame_emission(hero_seat: u8, ev: &MjaiEvent) -> V2MjaiFrameDisposition {
    match ev {
        MjaiEvent::StartGame { .. } | MjaiEvent::StartKyoku { .. } => {
            V2MjaiFrameDisposition::ResetRing
        }
        MjaiEvent::Tsumo { actor, pai } => {
            if *actor == hero_seat && pai != "?" {
                V2MjaiFrameDisposition::EmitFrame
            } else {
                V2MjaiFrameDisposition::EmitNone
            }
        }
        MjaiEvent::Dahai { actor, .. }
        | MjaiEvent::Ankan { actor, .. }
        | MjaiEvent::Kakan { actor, .. }
        | MjaiEvent::Daiminkan { actor, .. }
        | MjaiEvent::Kita { actor, .. } => {
            if *actor != hero_seat {
                V2MjaiFrameDisposition::EmitFrame
            } else {
                V2MjaiFrameDisposition::EmitNone
            }
        }
        MjaiEvent::Chi { .. } | MjaiEvent::Pon { .. } => V2MjaiFrameDisposition::EmitFrame,
        MjaiEvent::Reach { .. }
        | MjaiEvent::ReachAccepted { .. }
        | MjaiEvent::Dora { .. }
        | MjaiEvent::Hora { .. }
        | MjaiEvent::Ryukyoku { .. }
        | MjaiEvent::EndKyoku
        | MjaiEvent::EndGame
        | MjaiEvent::None => V2MjaiFrameDisposition::EmitNone,
    }
}

/// Authoritative multi-seat V2 / Cross-Gen (`V1` + `V2`) frame-accurate table coordinator.
///
/// Enforces the exact **Frame Emission Contract** in self-play, online distillation, search rollouts,
/// and cross-generation `eval-duplicate` tables, guaranteeing 100% bit-identity with live `MjaiEvent` streams:
/// 1. `SelfTurn { actor }`: emits 1 frame ONLY for `actor` (if `is_v2_seat[actor]`); opponents see 0 frames on hidden draws.
/// 2. `Claim { discarder, .. }` (after `Dahai`, `Ankan`, or `Kakan`): emits 1 frame for every `V2` seat `s != discarder`
///    (either `{claims..., PASS}` or `{NOOP}`), plus queries any `V1` seat `s != discarder` with non-empty `legal_actions`.
/// 3. `MeldDiscard { actor: caller }` (after `Chi` or `Pon`): emits 1 `NOOP` frame for every `V2` seat `s != caller`
///    AND 1 active discard frame for `caller` (if `is_v2_seat[caller]`, else queries `V1` `caller`).
/// 4. `Daiminkan` by `caller`: emits 1 `NOOP` frame for every `V2` seat `s != caller` BEFORE drawing `caller`'s rinshan tile,
///    then draws `caller`'s rinshan tile and enters `SelfTurn { actor: caller }`.
#[derive(Clone, Debug)]
pub struct V2TableStepper {
    /// Which seats (`0..4`) run stateful `V2` (`684`-action `RingHistory` FTT) vs stateless `V1`/`V2Legacy` (`46`-action).
    pub is_v2_seat: [bool; 4],
    /// Bitmask (`bits 0..4`) of seats that currently owe a V2 frame forward pass before the table advances.
    pending_v2_frames_mask: u8,
    /// Bitmask (`bits 0..4`) of `V1` seats that currently owe a 46-action decision before the table advances.
    pending_v1_actions_mask: u8,
    /// Pending `V2Action` responses collected during `DecisionPhase::Claim`.
    v2_claim_responses: [Option<V2Action>; 4],
    /// Pending `Daiminkan` caller waiting to draw their rinshan tile right after `s != caller` consume the `Daiminkan` `NOOP` frame.
    pending_daiminkan_caller: Option<u8>,
}

impl V2TableStepper {
    /// Initialize a `V2TableStepper` at the start of a newly dealt `KyokuState` (`SelfTurn { actor: oya }`).
    pub fn new(kyoku: &KyokuState, is_v2_seat: [bool; 4]) -> Self {
        let mut st = Self {
            is_v2_seat,
            pending_v2_frames_mask: 0,
            pending_v1_actions_mask: 0,
            v2_claim_responses: [None; 4],
            pending_daiminkan_caller: None,
        };
        st.schedule_phase_entry(kyoku, None);
        st
    }

    #[inline]
    pub const fn new_all_v2(kyoku: &KyokuState) -> Self {
        let is_v2_seat = if kyoku.rules.is_sanma() {
            [true, true, true, false]
        } else {
            [true; 4]
        };
        let mut st = Self {
            is_v2_seat,
            pending_v2_frames_mask: 0,
            pending_v1_actions_mask: 0,
            v2_claim_responses: [None; 4],
            pending_daiminkan_caller: None,
        };
        if let DecisionPhase::SelfTurn { actor } = kyoku.phase {
            st.pending_v2_frames_mask = 1u8 << actor;
        }
        st
    }

    #[inline]
    pub const fn pending_v2_frames_mask(&self) -> u8 {
        self.pending_v2_frames_mask
    }

    #[inline]
    pub const fn pending_v1_actions_mask(&self) -> u8 {
        self.pending_v1_actions_mask
    }

    #[inline]
    pub const fn has_pending_v2_frame(&self, seat: u8) -> bool {
        (self.pending_v2_frames_mask & (1u8 << seat)) != 0
    }

    #[inline]
    pub const fn has_pending_v1_action(&self, seat: u8) -> bool {
        (self.pending_v1_actions_mask & (1u8 << seat)) != 0
    }

    /// True iff `kyoku` is momentarily paused after a `Daiminkan` declaration (before `caller`'s rinshan draw)
    /// so non-caller `V2` seats observe the public `Daiminkan` event with exact pre-rinshan `live_remaining`.
    #[inline]
    pub const fn is_awaiting_daiminkan_noop(&self) -> bool {
        self.pending_daiminkan_caller.is_some()
    }

    /// Legal `V2LegalMask` for a `V2` seat that currently has `has_pending_v2_frame(seat) == true`.
    #[inline]
    pub fn pending_v2_legal_mask(&self, kyoku: &KyokuState, seat: u8) -> V2LegalMask {
        if self.pending_daiminkan_caller.is_some() {
            return V2LegalMask::NOOP_ONLY;
        }
        kyoku.legal_v2_actions(seat)
    }

    fn schedule_phase_entry(&mut self, kyoku: &KyokuState, emit_meld_noop_except: Option<u8>) {
        self.pending_v2_frames_mask = 0;
        self.pending_v1_actions_mask = 0;
        let p_u8 = kyoku.rules.active_players() as u8;

        if let Some(caller) = self.pending_daiminkan_caller {
            for s in 0..p_u8 {
                if s != caller && self.is_v2_seat[s as usize] {
                    self.pending_v2_frames_mask |= 1u8 << s;
                }
            }
            return;
        }

        match kyoku.phase {
            DecisionPhase::Finished => {}
            DecisionPhase::SelfTurn { actor } => {
                if actor < p_u8 {
                    if self.is_v2_seat[actor as usize] {
                        self.pending_v2_frames_mask |= 1u8 << actor;
                    } else {
                        self.pending_v1_actions_mask |= 1u8 << actor;
                    }
                }
            }
            DecisionPhase::MeldDiscard { actor } => {
                if emit_meld_noop_except == Some(actor) {
                    for s in 0..p_u8 {
                        if s != actor && self.is_v2_seat[s as usize] {
                            self.pending_v2_frames_mask |= 1u8 << s;
                        }
                    }
                }
                if actor < p_u8 {
                    if self.is_v2_seat[actor as usize] {
                        self.pending_v2_frames_mask |= 1u8 << actor;
                    } else {
                        self.pending_v1_actions_mask |= 1u8 << actor;
                    }
                }
            }
            DecisionPhase::ReachDiscard { actor } | DecisionPhase::KanSelect { actor } => {
                // V1-only second micro-step: 0 V2 frames emitted.
                debug_assert!(!self.is_v2_seat[actor as usize]);
                self.pending_v1_actions_mask |= 1u8 << actor;
            }
            DecisionPhase::Claim { discarder, .. } => {
                for s in 0..p_u8 {
                    if s == discarder {
                        continue;
                    }
                    if self.is_v2_seat[s as usize] {
                        self.pending_v2_frames_mask |= 1u8 << s;
                    } else if !kyoku.legal_actions(s).is_empty() {
                        self.pending_v1_actions_mask |= 1u8 << s;
                    }
                }
            }
        }
    }

    /// Submit `action` (`0..684`) for a `V2` seat whose frame was just evaluated (`RingHistory` advanced by 1).
    pub fn submit_v2_action(&mut self, kyoku: &mut KyokuState, seat: u8, action: V2Action) -> bool {
        if !self.has_pending_v2_frame(seat) {
            return false;
        }
        let legal = self.pending_v2_legal_mask(kyoku, seat);
        if !legal.contains(action) {
            return false;
        }
        self.pending_v2_frames_mask &= !(1u8 << seat);

        // 1. Passive NOOP frames during Daiminkan declaration or opponent MeldDiscard:
        if self.pending_daiminkan_caller.is_some() {
            if self.pending_v2_frames_mask == 0 {
                let caller = self.pending_daiminkan_caller.take().unwrap();
                kyoku.complete_daiminkan_rinshan_draw(caller);
                self.schedule_phase_entry(kyoku, None);
            }
            return true;
        }
        if let DecisionPhase::MeldDiscard { actor } = kyoku.phase
            && seat != actor
        {
            // Opponent's passive NOOP frame on `actor`'s Chi/Pon consumed.
            return true;
        }

        // 2. Active Turn (`SelfTurn` / `MeldDiscard`) or `Claim` response:
        match kyoku.phase {
            DecisionPhase::SelfTurn { actor } | DecisionPhase::MeldDiscard { actor }
                if actor == seat =>
            {
                let after_call = matches!(kyoku.phase, DecisionPhase::MeldDiscard { .. });
                // Wait: if `after_call`, ensure all `s != actor` passive NOOP frames either already ran
                // or note: callers in lockstep evaluate all `pending_v2_frames_mask` seats on the SAME snapshot
                // BEFORE calling `submit_v2_action`! Enforce that `pending_v2_frames_mask == 0` before mutating `kyoku`.
                debug_assert_eq!(
                    self.pending_v2_frames_mask, 0,
                    "submit all passive NOOP frames in the tick before mutating MeldDiscard"
                );
                if after_call {
                    kyoku.kuikae_forbidden = 0;
                }
                self.apply_v2_turn_action(kyoku, seat, action);
            }
            DecisionPhase::Claim { .. } => {
                self.v2_claim_responses[seat as usize] = Some(action);
                self.try_resolve_mixed_claims(kyoku);
            }
            _ => return false,
        }

        true
    }

    /// Submit a 46-dim `Action` for a `V1` / `V2Legacy` seat on a cross-generation table.
    pub fn submit_v1_action(&mut self, kyoku: &mut KyokuState, seat: u8, action: Action) -> bool {
        if !self.has_pending_v1_action(seat) {
            return false;
        }
        let legal = kyoku.legal_actions(seat);
        if !legal.contains(action) {
            return false;
        }
        self.pending_v1_actions_mask &= !(1u8 << seat);

        match kyoku.phase {
            DecisionPhase::SelfTurn { actor } if actor == seat => match action {
                Action::HORA => {
                    kyoku.execute_tsumo_hora(seat, None);
                    self.schedule_phase_entry(kyoku, None);
                }
                Action::RYUKYOKU => {
                    kyoku.finish_abortive_draw(DrawReason::KyushuKyuhai);
                    self.schedule_phase_entry(kyoku, None);
                }
                Action::REACH => {
                    kyoku.players[seat as usize].reach_declared = true;
                    kyoku.phase = DecisionPhase::ReachDiscard { actor: seat };
                    self.schedule_phase_entry(kyoku, None);
                }
                Action::KAN => {
                    let k_mask = kyoku.kan_candidates_mask(seat);
                    if k_mask.count_ones() == 1 {
                        let t = Tile34(k_mask.trailing_zeros() as u8);
                        self.open_v2_self_kan(kyoku, seat, t);
                    } else {
                        kyoku.phase = DecisionPhase::KanSelect { actor: seat };
                        self.schedule_phase_entry(kyoku, None);
                    }
                }
                _ if action.is_discard() => {
                    let (tile, is_aka) = action.as_discard().unwrap();
                    self.open_v2_discard(kyoku, seat, tile, is_aka, false, None);
                }
                _ => return false,
            },
            DecisionPhase::ReachDiscard { actor } if actor == seat => {
                let (tile, is_aka) = action.as_discard().unwrap();
                self.open_v2_discard(kyoku, seat, tile, is_aka, true, None);
            }
            DecisionPhase::MeldDiscard { actor } if actor == seat => {
                debug_assert_eq!(
                    self.pending_v2_frames_mask, 0,
                    "submit passive V2 NOOP frames before mutating V1 MeldDiscard"
                );
                let (tile, is_aka) = action.as_discard().unwrap();
                kyoku.kuikae_forbidden = 0;
                self.open_v2_discard(kyoku, seat, tile, is_aka, false, None);
            }
            DecisionPhase::KanSelect { actor } if actor == seat => {
                let tile = action.as_kan_tile().unwrap();
                self.open_v2_self_kan(kyoku, seat, tile);
            }
            DecisionPhase::Claim { .. } => {
                kyoku.claim_responses[seat as usize] = Some(action);
                self.try_resolve_mixed_claims(kyoku);
            }
            DecisionPhase::Finished => return false,
            _ => return false,
        }
        true
    }

    fn apply_v2_turn_action(&mut self, kyoku: &mut KyokuState, seat: u8, action: V2Action) {
        match action.decode() {
            Some(V2DecodedAction::Kyuushu) => {
                kyoku.finish_abortive_draw(DrawReason::KyushuKyuhai);
                self.schedule_phase_entry(kyoku, None);
            }
            Some(V2DecodedAction::Kita) => {
                self.open_v2_kita(kyoku, seat);
            }
            Some(V2DecodedAction::Tile { tile, family }) => match family {
                V2TileFamily::Tsumo => {
                    kyoku.execute_tsumo_hora(seat, None);
                    self.schedule_phase_entry(kyoku, None);
                }
                V2TileFamily::Kan => {
                    self.open_v2_self_kan(kyoku, seat, tile);
                }
                V2TileFamily::Tedashi
                | V2TileFamily::TedashiRed
                | V2TileFamily::Tsumogiri
                | V2TileFamily::TsumogiriRed
                | V2TileFamily::RiichiTedashi
                | V2TileFamily::RiichiTedashiRed
                | V2TileFamily::RiichiTsumogiri
                | V2TileFamily::RiichiTsumogiriRed => {
                    let is_reach = family.is_riichi_discard();
                    let is_aka = matches!(
                        family,
                        V2TileFamily::TedashiRed
                            | V2TileFamily::TsumogiriRed
                            | V2TileFamily::RiichiTedashiRed
                            | V2TileFamily::RiichiTsumogiriRed
                    );
                    let is_tsumogiri = matches!(
                        family,
                        V2TileFamily::Tsumogiri
                            | V2TileFamily::TsumogiriRed
                            | V2TileFamily::RiichiTsumogiri
                            | V2TileFamily::RiichiTsumogiriRed
                    );
                    if is_reach {
                        kyoku.players[seat as usize].reach_declared = true;
                    }
                    self.open_v2_discard(kyoku, seat, tile, is_aka, is_reach, Some(is_tsumogiri));
                }
                _ => unreachable!("illegal V2 turn family {:?}", family),
            },
            _ => unreachable!("illegal V2 turn action {:?}", action),
        }
    }

    fn open_v2_discard(
        &mut self,
        kyoku: &mut KyokuState,
        seat: u8,
        tile: Tile34,
        is_aka: bool,
        is_reach_discard: bool,
        explicit_tsumogiri: Option<bool>,
    ) {
        kyoku.execute_discard_without_auto_resolve(
            seat,
            tile,
            is_aka,
            is_reach_discard,
            explicit_tsumogiri,
        );
        self.init_mixed_claim_window(kyoku);
    }

    fn open_v2_self_kan(&mut self, kyoku: &mut KyokuState, seat: u8, tile: Tile34) {
        kyoku.execute_self_kan_without_auto_resolve(seat, tile);
        self.init_mixed_claim_window(kyoku);
    }

    fn open_v2_kita(&mut self, kyoku: &mut KyokuState, seat: u8) {
        kyoku.execute_kita_without_auto_resolve(seat);
        self.init_mixed_claim_window(kyoku);
    }

    fn init_mixed_claim_window(&mut self, kyoku: &mut KyokuState) {
        let DecisionPhase::Claim {
            discarder,
            tile,
            is_ankan,
            ..
        } = kyoku.phase
        else {
            self.schedule_phase_entry(kyoku, None);
            return;
        };

        let p_u8 = kyoku.rules.active_players() as u8;
        self.v2_claim_responses = [None; 4];
        kyoku.claim_responses = [None; 4];
        self.v2_claim_responses[discarder as usize] = Some(V2Action::PASS);
        kyoku.claim_responses[discarder as usize] = Some(Action::PASS);
        for inactive in p_u8..4u8 {
            self.v2_claim_responses[inactive as usize] = Some(V2Action::PASS);
            kyoku.claim_responses[inactive as usize] = Some(Action::PASS);
        }

        for opp in 0..p_u8 {
            if opp == discarder {
                continue;
            }
            if !self.is_v2_seat[opp as usize] && kyoku.legal_actions(opp).is_empty() {
                if !is_ankan {
                    let waits = kyoku.players[opp as usize]
                        .current_waits_mask_for_players(kyoku.rules.num_players);
                    let in_r = kyoku.players[opp as usize].is_riichi;
                    kyoku.players[opp as usize]
                        .furiten
                        .record_passed_tile(tile, waits, in_r);
                }
                kyoku.claim_responses[opp as usize] = Some(Action::PASS);
            }
        }

        self.schedule_phase_entry(kyoku, None);
        if self.pending_v2_frames_mask == 0 && self.pending_v1_actions_mask == 0 {
            self.try_resolve_mixed_claims(kyoku);
        }
    }

    fn try_resolve_mixed_claims(&mut self, kyoku: &mut KyokuState) {
        if self.pending_v2_frames_mask != 0 || self.pending_v1_actions_mask != 0 {
            return;
        }
        let DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_ankan,
            is_kita,
        } = kyoku.phase
        else {
            return;
        };

        let p_cnt = kyoku.rules.active_players();
        let p_u8 = p_cnt as u8;

        // Normalize every response into both `kyoku.claim_responses` (coarse priority) and `v2_claim_responses` (exact red-5 details).
        for opp in 0..p_u8 {
            if opp == discarder {
                continue;
            }
            if self.is_v2_seat[opp as usize] {
                let v2a = self.v2_claim_responses[opp as usize].unwrap_or(V2Action::PASS);
                let coarse = match v2a.decode() {
                    Some(V2DecodedAction::Tile { family, .. }) => match family {
                        V2TileFamily::Ron => Action::HORA,
                        V2TileFamily::Pon | V2TileFamily::PonRed => Action::PON,
                        V2TileFamily::OpenKan => Action::KAN,
                        V2TileFamily::ChiLow | V2TileFamily::ChiLowRed => Action::CHI_LOW,
                        V2TileFamily::ChiMid | V2TileFamily::ChiMidRed => Action::CHI_MID,
                        V2TileFamily::ChiHigh | V2TileFamily::ChiHighRed => Action::CHI_HIGH,
                        _ => Action::PASS,
                    },
                    _ => Action::PASS,
                };
                kyoku.claim_responses[opp as usize] = Some(coarse);
            }
        }

        // 0. Record pass-furiten for any active seat that did NOT claim `Action::HORA`.
        for opp in 0..p_u8 {
            if opp == discarder {
                continue;
            }
            if kyoku.claim_responses[opp as usize] != Some(Action::HORA)
                && (!is_ankan
                    || kyoku.can_ron_hora_ext(opp, tile, is_aka, is_kakan, is_ankan, is_kita))
            {
                let waits = kyoku.players[opp as usize]
                    .current_waits_mask_for_players(kyoku.rules.num_players);
                let in_r = kyoku.players[opp as usize].is_riichi;
                kyoku.players[opp as usize]
                    .furiten
                    .record_passed_tile(tile, waits, in_r);
            }
        }

        // 1. Priority 1: Hora (Ron / Chankan / Robbing Kita)
        let mut ron_winners: SmallVec<[u8; 3]> = SmallVec::new();
        for offset in 1..p_u8 {
            let s = (discarder + offset) % p_u8;
            if kyoku.claim_responses[s as usize] == Some(Action::HORA) {
                ron_winners.push(s);
            }
        }
        if !ron_winners.is_empty() {
            if ron_winners.len() == 3
                && kyoku.rules.multi_ron == MultiRonPolicy::DoubleRonTripleAbort
                && kyoku.rules.abortive_draws
            {
                kyoku.finish_abortive_draw(DrawReason::Sanchahou);
                self.schedule_phase_entry(kyoku, None);
                return;
            }
            if kyoku.rules.multi_ron == MultiRonPolicy::Atamahane && ron_winners.len() > 1 {
                ron_winners.truncate(1);
            }
            kyoku.execute_ron_horas_ext(
                discarder,
                tile,
                is_aka,
                is_kakan,
                is_kita,
                &ron_winners,
                None,
            );
            self.schedule_phase_entry(kyoku, None);
            return;
        }

        // Sanma `Kita` passed -> complete Kita Rinshan draw and enter `SelfTurn { actor: discarder }`!
        if is_kita {
            kyoku.complete_kita_after_claim(discarder);
            self.schedule_phase_entry(kyoku, None);
            return;
        }

        // Chankan passed -> complete self Kan (draws rinshan and enters `SelfTurn { actor: discarder }`).
        if is_kakan || is_ankan {
            kyoku.complete_self_kan_after_chankan(discarder, is_ankan);
            self.schedule_phase_entry(kyoku, None);
            return;
        }

        // Finalize pending Riichi stick (`-1000`, `kyotaku += 1`) & pending Kan-Dora!
        if let Some(r_actor) = kyoku.pending_reach_actor.take() {
            kyoku.scores[r_actor as usize] -= 1000;
            kyoku.kyotaku += 1;
            kyoku.players[r_actor as usize].is_riichi = true;
            kyoku.players[r_actor as usize].is_ippatsu = true;
        }
        kyoku.flush_pending_kan_dora();

        // Post-discard abortive draws (`Suukantsu`; plus 4P-only `SuuchaRiichi` & `SuufonRenda`)
        if kyoku.rules.abortive_draws {
            if kyoku.total_kans == 4 && kyoku.kan_owners_mask.count_ones() >= 2 {
                kyoku.finish_abortive_draw(DrawReason::Suukantsu);
                self.schedule_phase_entry(kyoku, None);
                return;
            }
            if !kyoku.rules.is_sanma() {
                if kyoku.players[..p_cnt].iter().all(|pl| pl.is_riichi) {
                    kyoku.finish_abortive_draw(DrawReason::SuuchaRiichi);
                    self.schedule_phase_entry(kyoku, None);
                    return;
                }
                if !kyoku.any_call_or_kan
                    && kyoku.players[..p_cnt]
                        .iter()
                        .all(|pl| pl.discards.len() == 1)
                    && tile.is_wind()
                    && kyoku.players[..p_cnt]
                        .iter()
                        .all(|pl| pl.discards[0].tile == tile)
                {
                    kyoku.finish_abortive_draw(DrawReason::SuufonRenda);
                    self.schedule_phase_entry(kyoku, None);
                    return;
                }
            }
        }

        // 2. Priority 2: Pon or Daiminkan
        for offset in 1..p_u8 {
            let caller = (discarder + offset) % p_u8;
            match kyoku.claim_responses[caller as usize] {
                Some(Action::PON) => {
                    let explicit_aka = if self.is_v2_seat[caller as usize] {
                        match self.v2_claim_responses[caller as usize].and_then(V2Action::decode) {
                            Some(V2DecodedAction::Tile {
                                family: V2TileFamily::PonRed,
                                ..
                            }) => Some(1u8),
                            _ => Some(0u8),
                        }
                    } else {
                        None
                    };
                    kyoku.execute_pon(caller, discarder, tile, is_aka, explicit_aka);
                    self.schedule_phase_entry(kyoku, Some(caller));
                    return;
                }
                Some(Action::KAN) => {
                    // Declare Daiminkan FIRST so `s != caller` V2 seats observe the public Daiminkan frame
                    // with exact pre-rinshan `live_remaining`, then draw rinshan!
                    let any_other_v2 =
                        (0..p_u8).any(|s| s != caller && self.is_v2_seat[s as usize]);
                    if any_other_v2 {
                        kyoku.execute_daiminkan_declare_only(caller, discarder, tile, is_aka);
                        self.pending_daiminkan_caller = Some(caller);
                        self.schedule_phase_entry(kyoku, None);
                    } else {
                        kyoku.execute_daiminkan(caller, discarder, tile, is_aka);
                        self.schedule_phase_entry(kyoku, None);
                    }
                    return;
                }
                _ => {}
            }
        }

        // 3. Priority 3: Chi (4-player only, `caller = (discarder + 1) % 4`)
        if !kyoku.rules.is_sanma() {
            let kamicha_next = (discarder + 1) % 4;
            if let Some(act @ (Action::CHI_LOW | Action::CHI_MID | Action::CHI_HIGH)) =
                kyoku.claim_responses[kamicha_next as usize]
            {
                let explicit_consumed = if self.is_v2_seat[kamicha_next as usize] {
                    let use_red = matches!(
                        self.v2_claim_responses[kamicha_next as usize].and_then(V2Action::decode),
                        Some(V2DecodedAction::Tile {
                            family: V2TileFamily::ChiLowRed
                                | V2TileFamily::ChiMidRed
                                | V2TileFamily::ChiHighRed,
                            ..
                        })
                    );
                    let (_, p1, p2) = chi_partners(act, tile).expect("verified legal chi");
                    let p_hand = &kyoku.players[kamicha_next as usize].hand;
                    let a1 = use_red && p1.aka_slot().is_some_and(|s| p_hand.aka[s]);
                    let a2 = use_red && !a1 && p2.aka_slot().is_some_and(|s| p_hand.aka[s]);
                    Some([(p1, a1), (p2, a2)])
                } else {
                    None
                };
                kyoku.execute_chi(
                    kamicha_next,
                    discarder,
                    tile,
                    is_aka,
                    act,
                    explicit_consumed,
                );
                self.schedule_phase_entry(kyoku, Some(kamicha_next));
                return;
            }
        }

        // 4. Nobody claimed -> next live draw or exhaustive draw!
        kyoku.advance_to_next_draw_or_exhaustive();
        self.schedule_phase_entry(kyoku, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ruleset::RulesetConfig;
    use crate::state::{GameState, PlayerState};
    use janri_shanten::HandCounts;
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn test_v2_684_tedashi_tsumogiri_atomic_riichi_and_red_calls() {
        // 1. Holding `5m + 5mr + 3m + 3m` and drawing ordinary `3m`:
        // Both `TEDASHI(3m)` (karagiri!) and `TSUMOGIRI(3m)` must be simultaneously legal!
        let p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("3350m123p123789s2z").unwrap(),
            last_drawn: Some((Tile34(2), false)), // just drew ordinary `3m`
            ..Default::default()
        };
        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(0),
            [
                p0,
                PlayerState::default(),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks.live_remaining = 69;

        let m = ks.legal_v2_actions(0);
        // 3m (`Tile34(2)`): BOTH Tedashi and Tsumogiri legal!
        assert!(m.contains(V2Action::from_tile_family(Tile34(2), V2TileFamily::Tedashi)));
        assert!(m.contains(V2Action::from_tile_family(
            Tile34(2),
            V2TileFamily::Tsumogiri
        )));
        // 5m (`Tile34(4)`): BOTH Tedashi (ordinary) and TedashiRed legal, NO Tsumogiri!
        assert!(m.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::Tedashi)));
        assert!(m.contains(V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::TedashiRed
        )));
        assert!(!m.contains(V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::Tsumogiri
        )));
        assert!(!m.contains(V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::TsumogiriRed
        )));
        // Discarding `2z` (`Tile34(28)`) achieves shanpon tenpai (`33m + 50m`) -> `RIICHI_TEDASHI(2z)` legal!
        assert!(m.contains(V2Action::from_tile_family(
            Tile34(28),
            V2TileFamily::RiichiTedashi
        )));

        // 2. Red-five Pon/Chi semantics: `PON_RED` and `CHI_*_RED` strictly mean consuming OWN closed-hand red five!
        // Opponent 0 discards `5mr` (`Tile34(4), is_aka = true`), while Seat 1 holds `[4m, 5m, 5m, 6m, ...]`:
        let p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("4556m123p123s112z").unwrap(), // NO red 5m in p1's hand!
            ..Default::default()
        };
        let p2 = PlayerState {
            hand: HandCounts::from_tenhou_str("50m123456p123s11z").unwrap(), // p2 holds 5m + 5mr!
            ..Default::default()
        };

        let mut ks_claim = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(0),
            [PlayerState::default(), p1, p2, PlayerState::default()],
        );
        ks_claim.live_remaining = 50;
        // Case A: Opponent 0 discards `5mr` -> p1 has `ord=2, red=0` -> ONLY `PON` & `CHI_MID` (NO `*_RED`!)
        ks_claim.phase = DecisionPhase::Claim {
            discarder: 0,
            tile: Tile34(4),
            is_aka: true,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        let m1 = ks_claim.legal_v2_actions(1);
        assert!(m1.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::Pon)));
        assert!(!m1.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::PonRed)));
        assert!(m1.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::ChiMid)));
        assert!(!m1.contains(V2Action::from_tile_family(
            Tile34(4),
            V2TileFamily::ChiMidRed
        )));

        // Case B: Opponent 0 discards ordinary `5m` (`is_aka = false`) -> p2 has `ord=1, red=1` -> ONLY `PON_RED` (NO plain `PON`)!
        ks_claim.phase = DecisionPhase::Claim {
            discarder: 0,
            tile: Tile34(4),
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        let m2 = ks_claim.legal_v2_actions(2);
        assert!(!m2.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::Pon)));
        assert!(m2.contains(V2Action::from_tile_family(Tile34(4), V2TileFamily::PonRed)));
    }

    #[test]
    fn test_v2_frame_emission_contract_and_cross_gen_rollouts() {
        let mut rng = ChaCha8Rng::seed_from_u64(20261217);
        let rulesets = [
            RulesetConfig::tenhou_hanchan(),
            RulesetConfig::mahjong_soul_hanchan(),
            RulesetConfig::riichi_dev_openskill(),
            RulesetConfig::m_league(),
        ];

        let mut max_frames_seen = 0usize;
        for g in 0..120u64 {
            let is_v2 = match g % 3 {
                0 => [true, true, true, true],    // Pure V2 table
                1 => [true, false, false, false], // 1x V2 vs 3x V1 (duplicate eval config A)
                _ => [false, true, true, true],   // 1x V1 vs 3x V2 (duplicate eval config B)
            };
            let mut game = GameState::new(rulesets[(g as usize) % 4], 90_000 + g);
            while !game.is_game_over {
                let mut stepper = V2TableStepper::new(&game.kyoku, is_v2);
                let mut seat_frames = [0usize; 4];
                let mut ticks = 0usize;

                while game.kyoku.phase != DecisionPhase::Finished {
                    ticks += 1;
                    assert!(ticks < 20_000, "stepper loop guard");

                    let v2_pend = stepper.pending_v2_frames_mask();
                    let v1_pend = stepper.pending_v1_actions_mask();
                    assert!(v2_pend != 0 || v1_pend != 0);

                    // Collect decisions on the immutable snapshot before submitting (exact lockstep semantics).
                    // Note: in MeldDiscard, passive NOOP seats must submit before the active discarder mutates phase.
                    let mut passive_v2: SmallVec<[(u8, V2Action); 4]> = SmallVec::new();
                    let mut active_v2: SmallVec<[(u8, V2Action); 4]> = SmallVec::new();
                    for s in 0..4u8 {
                        if (v2_pend & (1u8 << s)) != 0 {
                            seat_frames[s as usize] += 1;
                            let mask = stepper.pending_v2_legal_mask(&game.kyoku, s);
                            assert!(!mask.is_empty());
                            let choices: SmallVec<[V2Action; 32]> = mask.iter().collect();
                            let chosen = choices[rng.random_range(0..choices.len())];
                            if matches!(game.kyoku.phase, DecisionPhase::MeldDiscard { actor } if actor != s)
                            {
                                assert_eq!(chosen, V2Action::NOOP);
                                passive_v2.push((s, chosen));
                            } else {
                                active_v2.push((s, chosen));
                            }
                        }
                    }

                    let mut active_v1: SmallVec<[(u8, Action); 4]> = SmallVec::new();
                    for s in 0..4u8 {
                        if (v1_pend & (1u8 << s)) != 0 {
                            let mask = game.kyoku.legal_actions(s);
                            assert!(!mask.is_empty());
                            let choices: SmallVec<[Action; 32]> = mask.iter().collect();
                            let chosen = choices[rng.random_range(0..choices.len())];
                            active_v1.push((s, chosen));
                        }
                    }

                    for (s, a) in passive_v2 {
                        assert!(stepper.submit_v2_action(&mut game.kyoku, s, a));
                    }
                    for (s, a) in active_v2 {
                        assert!(stepper.submit_v2_action(&mut game.kyoku, s, a));
                    }
                    for (s, a) in active_v1 {
                        assert!(stepper.submit_v1_action(&mut game.kyoku, s, a));
                    }
                }

                let oya = game.kyoku.oya as usize;
                let had_public_action =
                    game.kyoku.global_turn_counter > 0 || game.kyoku.any_call_or_kan;
                for s in 0..4 {
                    if is_v2[s] {
                        if s == oya || had_public_action {
                            assert!(
                                seat_frames[s] >= 1,
                                "V2 seat {} had 0 frames despite public actions",
                                s
                            );
                        }
                        assert!(
                            seat_frames[s] <= 96,
                            "V2 kyoku frame count {} exceeded <= 96 contract",
                            seat_frames[s]
                        );
                        max_frames_seen = max_frames_seen.max(seat_frames[s]);
                    }
                }
                game.advance_after_kyoku();
            }
            assert!(game.final_ranks.is_some());
        }
        assert!(max_frames_seen <= 96);
    }
}
