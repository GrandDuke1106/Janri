//! High-speed `PublicObs` (`[96, 34]` spatial + `[64]` global) feature encoder.

use crate::defense::{compute_genbutsu_mask, compute_kabe_barriers, compute_suji_scores};
use crate::spec::{
    MAX_PUBLIC_EVENTS, NUM_TILE_TOKENS, PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_CHANNELS,
    PUBLIC_SPATIAL_FLOATS, TABLE_OBS_DIM, V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_CHANNELS,
    V2_EXTRA_SPATIAL_FLOATS,
};
use janri_core::{
    Action, DecisionPhase, KyokuState, RulesetConfig, TieBreakPolicy,
    meld::{chi_partners, classify_chi_action},
};
use janri_shanten::{MeldKind, Tile34, compute_shanten_and_ukeire, tenpai_discards_mask};

/// Stack-allocated `PublicObs` tensor bundle ready for `Janri v1` & `Janri v2` neural inference or ring-buffer storage.
#[derive(Clone, Debug)]
pub struct PublicObs {
    /// Row-major `[96, 34]` spatial tensor (`spatial[ch * 34 + tile]`) shared by `v1` and `v2`.
    pub spatial: [f32; PUBLIC_SPATIAL_FLOATS],
    /// `[64]` global context vector shared by `v1` and `v2`.
    pub global: [f32; PUBLIC_GLOBAL_DIM],
    /// `Janri v2` zero-init `V2ExtraStem` spatial channels (`[24, 34]`): red-five river/claim/dora/unseen & fine meld geometry.
    pub v2_spatial: [f32; V2_EXTRA_SPATIAL_FLOATS],
    /// `Janri v2` zero-init `V2ExtraStem` global tactical flags & `12D` same-game cross-kyoku opponent style profile (`[32]`).
    pub v2_global: [f32; V2_EXTRA_GLOBAL_DIM],
    /// `Janri v2` egocentric packed 32-bit public atomic event sequence (`<= 128` events).
    pub events: [u32; MAX_PUBLIC_EVENTS],
    /// Number of active public atomic events in `events[0..event_len]`.
    pub event_len: u8,
    /// `Janri v2` strictly hand-free, wall-free, dora-free pure scoreboard vector (`[48]`) for `TableValueHead`.
    pub table_obs: [f32; TABLE_OBS_DIM],
}

impl Default for PublicObs {
    fn default() -> Self {
        Self {
            spatial: [0.0; PUBLIC_SPATIAL_FLOATS],
            global: [0.0; PUBLIC_GLOBAL_DIM],
            v2_spatial: [0.0; V2_EXTRA_SPATIAL_FLOATS],
            v2_global: [0.0; V2_EXTRA_GLOBAL_DIM],
            events: [0; MAX_PUBLIC_EVENTS],
            event_len: 0,
            table_obs: [0.0; TABLE_OBS_DIM],
        }
    }
}

impl PublicObs {
    /// Encode `PublicObs` directly in-place into `self` without constructing a second stack buffer.
    #[inline]
    pub fn encode_into(&mut self, kyoku: &KyokuState, hero_seat: u8) {
        encode_public_obs_into(kyoku, hero_seat, &mut self.spatial, &mut self.global);
        encode_v2_extensions_into(
            kyoku,
            hero_seat,
            &mut self.v2_spatial,
            &mut self.v2_global,
            &mut self.events,
            &mut self.event_len,
            &mut self.table_obs,
        );
    }

    #[inline]
    pub fn encode(kyoku: &KyokuState, hero_seat: u8) -> Self {
        let mut obs = Self::default();
        obs.encode_into(kyoku, hero_seat);
        obs
    }

    /// Construct a `PublicObs` from `v1` `[96, 34]` + `[64]` tensors (used by `.jshard` `v1` offline SL/MPO).
    #[inline]
    pub const fn from_v1_tensors(
        spatial: [f32; PUBLIC_SPATIAL_FLOATS],
        global: [f32; PUBLIC_GLOBAL_DIM],
    ) -> Self {
        Self {
            spatial,
            global,
            v2_spatial: [0.0; V2_EXTRA_SPATIAL_FLOATS],
            v2_global: [0.0; V2_EXTRA_GLOBAL_DIM],
            events: [0; MAX_PUBLIC_EVENTS],
            event_len: 0,
            table_obs: [0.0; TABLE_OBS_DIM],
        }
    }
}

/// Zero-allocation encoder writing `PublicObs` directly into pre-allocated `[96 * 34]` and `[64]` buffers.
#[allow(clippy::needless_range_loop)]
pub fn encode_public_obs_into(
    kyoku: &KyokuState,
    hero_seat: u8,
    spatial: &mut [f32; PUBLIC_SPATIAL_FLOATS],
    global: &mut [f32; PUBLIC_GLOBAL_DIM],
) {
    spatial.fill(0.0);
    global.fill(0.0);

    let h_idx = hero_seat as usize;
    let hero = &kyoku.players[h_idx];
    let legal_mask = kyoku.legal_actions(hero_seat);

    #[inline(always)]
    fn set_sp(buf: &mut [f32; PUBLIC_SPATIAL_FLOATS], ch: usize, tile: usize, val: f32) {
        buf[ch * NUM_TILE_TOKENS + tile] = val;
    }

    // Track total publicly visible counts `[0..34]` across hero hand + all melds + uncalled discards + dora indicators
    let mut visible_counts = [0u8; 34];

    // ---- Group 1 (ch 0..8): Self Closed Hand & Tactical Masks ----
    for t in 0..34usize {
        let c = hero.hand.counts[t];
        visible_counts[t] = visible_counts[t].saturating_add(c);
        for k in 0..4usize {
            if c > (k as u8) {
                set_sp(spatial, k, t, 1.0);
            }
        }
    }
    if hero.hand.aka[0] {
        set_sp(spatial, 4, 4, 1.0);
    }
    if hero.hand.aka[1] {
        set_sp(spatial, 4, 13, 1.0);
    }
    if hero.hand.aka[2] {
        set_sp(spatial, 4, 22, 1.0);
    }

    // Channel 5: legal discard mask (normal or aka)
    if !kyoku.phase.is_kan_select() {
        for act in legal_mask.iter() {
            if let Some((tile, _)) = act.as_discard() {
                set_sp(spatial, 5, tile.index(), 1.0);
            }
        }
    }

    // Channels 6 & 7: exact ukeire & tenpai wait mask (via fast O(1) janri-shanten lookup)
    let total_closed: u8 = hero.hand.total_tiles();
    let needed_3m1 = ((4 - hero.melds.len()) * 3 + 1) as u8;
    let (hero_shanten, waits_mask) = if total_closed == needed_3m1 {
        let su = compute_shanten_and_ukeire(&hero.hand.counts, hero.melds.len());
        for t in 0..34usize {
            if (su.ukeire_mask & (1u64 << t)) != 0 {
                set_sp(spatial, 6, t, 1.0);
                if su.shanten == 0 {
                    set_sp(spatial, 7, t, 1.0);
                }
            }
        }
        (su.shanten, if su.shanten == 0 { su.ukeire_mask } else { 0 })
    } else if total_closed == needed_3m1 + 1 {
        // 14-tile hand: highlight tiles whose discard achieves optimal shanten, and union of resulting ukeire
        let cur_s = janri_shanten::compute_shanten(&hero.hand.counts, hero.melds.len());
        let mut counts_copy = hero.hand.counts;
        let mut union_ukeire = 0u64;
        let mut union_waits = 0u64;
        let target_after_discard = cur_s.max(0);
        for d in 0..34usize {
            if counts_copy[d] > 0 {
                counts_copy[d] -= 1;
                let su = compute_shanten_and_ukeire(&counts_copy, hero.melds.len());
                if su.shanten <= target_after_discard {
                    union_ukeire |= su.ukeire_mask;
                    if su.shanten == 0 {
                        union_waits |= su.ukeire_mask;
                    }
                }
                counts_copy[d] += 1;
            }
        }
        for t in 0..34usize {
            if (union_ukeire & (1u64 << t)) != 0 {
                set_sp(spatial, 6, t, 1.0);
            }
            if (union_waits & (1u64 << t)) != 0 {
                set_sp(spatial, 7, t, 1.0);
            }
        }
        (cur_s, union_waits)
    } else {
        (0, 0)
    };

    // ---- Group 2 (ch 8..36): 4 Players' Melds & Kan State (`r = 0..4`, base `8 + 7*r`) ----
    for r in 0..4usize {
        let seat = (h_idx + r) % 4;
        let pl = &kyoku.players[seat];
        let base_ch = 8 + 7 * r;
        let mut meld_tile_counts = [0u8; 34];
        for m in &pl.melds {
            for t in m.tiles() {
                meld_tile_counts[t.index()] += 1;
                visible_counts[t.index()] = visible_counts[t.index()].saturating_add(1);
            }
            if m.aka_count > 0 {
                for t in m.tiles() {
                    if t.is_five() {
                        set_sp(spatial, base_ch + 4, t.index(), 1.0);
                    }
                }
            }
            match m.kind {
                MeldKind::Ankan => set_sp(spatial, base_ch + 5, m.base_tile.index(), 1.0),
                MeldKind::Daiminkan | MeldKind::Kakan => {
                    set_sp(spatial, base_ch + 6, m.base_tile.index(), 1.0);
                }
                _ => {}
            }
        }
        for (t, &mc) in meld_tile_counts.iter().enumerate() {
            for k in 0..4usize {
                if mc > (k as u8) {
                    set_sp(spatial, base_ch + k, t, 1.0);
                }
            }
        }
    }

    // ---- Group 3 (ch 36..72): 4 Players' Discard Rivers & Temporal Dynamics (`r = 0..4`, base `36 + 9*r`) ----
    let cur_turn = kyoku.global_turn_counter as f32;
    for r in 0..4usize {
        let seat = (h_idx + r) % 4;
        let pl = &kyoku.players[seat];
        let base_ch = 36 + 9 * r;
        let cur_meld_cnt = pl.melds.len() as u8;
        let mut river_counts = [0u8; 34];
        let mut riichi_seen = false;

        for d in &pl.discards {
            let ti = d.tile.index();
            river_counts[ti] = river_counts[ti].saturating_add(1);
            if !d.was_called {
                visible_counts[ti] = visible_counts[ti].saturating_add(1);
            }
            if !d.tsumogiri {
                set_sp(spatial, base_ch + 4, ti, 1.0);
                if d.meld_count_at_discard == cur_meld_cnt {
                    set_sp(spatial, base_ch + 5, ti, 1.0);
                }
            }
            let dt = (cur_turn - (d.turn_idx as f32)).max(0.0);
            let decay_short = (-dt / 6.0).exp();
            let decay_long = (-dt / 18.0).exp();
            let idx_short = (base_ch + 6) * NUM_TILE_TOKENS + ti;
            let idx_long = (base_ch + 7) * NUM_TILE_TOKENS + ti;
            if decay_short > spatial[idx_short] {
                spatial[idx_short] = decay_short;
            }
            if decay_long > spatial[idx_long] {
                spatial[idx_long] = decay_long;
            }

            if d.is_riichi_declare {
                riichi_seen = true;
                set_sp(spatial, base_ch + 8, ti, 1.0);
            } else if riichi_seen {
                let idx_r = (base_ch + 8) * NUM_TILE_TOKENS + ti;
                if spatial[idx_r] < 0.5 {
                    spatial[idx_r] = 0.5;
                }
            }
        }
        for (t, &rc) in river_counts.iter().enumerate() {
            for k in 0..4usize {
                if rc > (k as u8) {
                    set_sp(spatial, base_ch + k, t, 1.0);
                }
            }
        }
    }

    // Add dora indicators to `visible_counts` (unless already counted via kakan/river? Dead wall tiles are disjoint!)
    let mut dora_mult = [0u8; 34];
    let mut ind_mult = [0u8; 34];
    for &ind in &kyoku.dora_indicators {
        visible_counts[ind.index()] = visible_counts[ind.index()].saturating_add(1);
        ind_mult[ind.index()] = ind_mult[ind.index()].saturating_add(1);
        let actual = ind.dora_from_indicator();
        dora_mult[actual.index()] = dora_mult[actual.index()].saturating_add(1);
    }

    // ---- Group 4 (ch 72..90): Defensive Geometry, Visibility & Dora ----
    for (t, &vc) in visible_counts.iter().enumerate() {
        for k in 0..4usize {
            if vc > (k as u8) {
                set_sp(spatial, 72 + k, t, 1.0);
            }
        }
    }
    for opp_r in 1..=3usize {
        let opp_seat = ((h_idx + opp_r) % 4) as u8;
        let gen_mask = compute_genbutsu_mask(kyoku, opp_seat);
        let suji = compute_suji_scores(gen_mask);
        for t in 0..34usize {
            if (gen_mask & (1u64 << t)) != 0 {
                set_sp(spatial, 75 + opp_r, t, 1.0); // ch 76, 77, 78
            }
            if suji[t] > 0.0 {
                set_sp(spatial, 78 + opp_r, t, suji[t]); // ch 79, 80, 81
            }
        }
    }
    let (no_chance, one_chance) = compute_kabe_barriers(&visible_counts);
    for t in 0..34usize {
        if no_chance[t] > 0.0 {
            set_sp(spatial, 82, t, no_chance[t]);
        }
        if one_chance[t] > 0.0 {
            set_sp(spatial, 83, t, one_chance[t]);
        }
        if ind_mult[t] > 0 {
            set_sp(spatial, 84, t, (ind_mult[t] as f32 * 0.5).min(1.0));
        }
        if dora_mult[t] >= 1 {
            set_sp(spatial, 85, t, 1.0);
        }
        if dora_mult[t] >= 2 {
            set_sp(spatial, 86, t, 1.0);
        }
    }
    let hero_sw = kyoku.seat_wind(hero_seat);
    set_sp(spatial, 87, 27 + (hero_sw as usize % 4), 1.0);
    set_sp(spatial, 88, 27 + (kyoku.round_wind as usize % 4), 1.0);
    set_sp(spatial, 89, Tile34::P.index(), 1.0);
    set_sp(spatial, 89, Tile34::F.index(), 1.0);
    set_sp(spatial, 89, Tile34::C.index(), 1.0);

    // ---- Group 5 (ch 90..96): Current Decision & Two-Step Micro-State Context ----
    match kyoku.phase {
        DecisionPhase::Claim { tile, .. } => {
            set_sp(spatial, 90, tile.index(), 1.0);
            if legal_mask.contains(Action::CHI_LOW)
                && let Some((_, p1, p2)) = chi_partners(Action::CHI_LOW, tile)
            {
                set_sp(spatial, 91, p1.index(), 1.0);
                set_sp(spatial, 91, p2.index(), 1.0);
            }
            if legal_mask.contains(Action::CHI_MID)
                && let Some((_, p1, p2)) = chi_partners(Action::CHI_MID, tile)
            {
                set_sp(spatial, 92, p1.index(), 1.0);
                set_sp(spatial, 92, p2.index(), 1.0);
            }
            if legal_mask.contains(Action::CHI_HIGH)
                && let Some((_, p1, p2)) = chi_partners(Action::CHI_HIGH, tile)
            {
                set_sp(spatial, 93, p1.index(), 1.0);
                set_sp(spatial, 93, p2.index(), 1.0);
            }
            if legal_mask.contains(Action::KAN) {
                set_sp(spatial, 94, tile.index(), 1.0);
            }
        }
        DecisionPhase::SelfTurn { actor } if actor == hero_seat => {
            if let Some((dt, _)) = hero.last_drawn {
                set_sp(spatial, 90, dt.index(), 1.0);
            }
            let k_mask = kyoku.kan_candidates_mask(hero_seat);
            for t in 0..34usize {
                if (k_mask & (1u64 << t)) != 0 {
                    set_sp(spatial, 94, t, 1.0);
                }
            }
            if legal_mask.contains(Action::REACH) {
                let mut c_copy = hero.hand.counts;
                let td_mask = tenpai_discards_mask(&mut c_copy, hero.melds.len());
                for t in 0..34usize {
                    if (td_mask & (1u64 << t)) != 0 {
                        set_sp(spatial, 95, t, 1.0);
                    }
                }
            }
        }
        DecisionPhase::KanSelect { actor } if actor == hero_seat => {
            let k_mask = kyoku.kan_candidates_mask(hero_seat);
            for t in 0..34usize {
                if (k_mask & (1u64 << t)) != 0 {
                    set_sp(spatial, 94, t, 1.0);
                }
            }
        }
        DecisionPhase::ReachDiscard { actor } if actor == hero_seat => {
            let mut c_copy = hero.hand.counts;
            let td_mask = tenpai_discards_mask(&mut c_copy, hero.melds.len());
            for t in 0..34usize {
                if (td_mask & (1u64 << t)) != 0 {
                    set_sp(spatial, 95, t, 1.0);
                }
            }
        }
        _ => {}
    }

    // ==== Global Context Vector `[64]` ====
    if (kyoku.round_wind as usize) < 3 {
        global[kyoku.round_wind as usize] = 1.0; // 0..3
    }
    global[3 + (kyoku.kyoku_idx as usize % 4)] = 1.0; // 3..7
    global[7 + (hero_sw as usize % 4)] = 1.0; // 7..11
    global[11 + (h_idx % 4)] = 1.0; // 11..15: initial East-1 seat
    global[15] = (kyoku.honba as f32 / 5.0).min(2.0);
    global[16] = (kyoku.kyotaku as f32 / 4.0).min(2.0);
    global[17] = kyoku.live_remaining as f32 / 70.0;
    if kyoku.live_remaining <= 16 {
        global[18] = 1.0;
    }
    if kyoku.live_remaining <= 8 {
        global[19] = 1.0;
    }
    if kyoku.live_remaining <= 4 {
        global[20] = 1.0;
    }
    if kyoku.live_remaining == 0 {
        global[21] = 1.0;
    }

    let hero_score = kyoku.scores[h_idx] as f32;
    for r in 0..4usize {
        let sc = kyoku.scores[(h_idx + r) % 4];
        global[22 + r] = (sc - 25_000) as f32 / 25_000.0; // 22..26
        global[35 + r] = ((sc - kyoku.rules.return_score) as f32 / 15_000.0).clamp(-2.0, 2.0); // 35..39
    }

    // 26..35: Multi-scale tanh score differentials against opponents `r = 1, 2, 3`
    for opp_r in 1..=3usize {
        let opp_sc = kyoku.scores[(h_idx + opp_r) % 4] as f32;
        let diff = hero_score - opp_sc;
        let base_g = 26 + (opp_r - 1) * 3;
        global[base_g] = (diff / 2_000.0).tanh();
        global[base_g + 1] = (diff / 8_000.0).tanh();
        global[base_g + 2] = (diff / 20_000.0).tanh();
    }

    // 39..43: Current table rank distribution (1-hot under InitialSeatOrder; uniform tie split under SplitRankWeights!)
    let is_split = kyoku.rules.tie_break == TieBreakPolicy::SplitRankWeights;
    if is_split {
        let mut strictly_higher = 0usize;
        let mut tied_total = 1usize;
        for s in 0..4usize {
            if s == h_idx {
                continue;
            }
            if kyoku.scores[s] > kyoku.scores[h_idx] {
                strictly_higher += 1;
            } else if kyoku.scores[s] == kyoku.scores[h_idx] {
                tied_total += 1;
            }
        }
        let share = 1.0 / (tied_total as f32);
        for r in strictly_higher..(strictly_higher + tied_total).min(4) {
            global[39 + r] = share;
        }
    } else {
        let mut hero_rank = 0usize;
        for s in 0..4usize {
            if s == h_idx {
                continue;
            }
            let beats_hero = kyoku.scores[s] > kyoku.scores[h_idx]
                || (kyoku.scores[s] == kyoku.scores[h_idx] && s < h_idx);
            if beats_hero {
                hero_rank += 1;
            }
        }
        global[39 + hero_rank] = 1.0;
    }

    // 43..47: Explicit Tie-Break Dominance `self_wins_tie[3]` & `is_split_tie_rule`
    let is_split = kyoku.rules.tie_break == TieBreakPolicy::SplitRankWeights;
    for opp_r in 1..=3usize {
        let opp_seat = (h_idx + opp_r) % 4;
        global[43 + (opp_r - 1)] = if is_split {
            0.5
        } else if h_idx < opp_seat {
            1.0
        } else {
            0.0
        };
    }
    global[46] = if is_split { 1.0 } else { 0.0 };

    // 47..50: All-Last & West extension & Agariyame eligibility
    let round_num = kyoku.round_wind * 4 + kyoku.kyoku_idx;
    if round_num + 1 >= kyoku.rules.base_rounds {
        global[47] = 1.0; // is_all_last_or_later
    }
    if round_num >= kyoku.rules.base_rounds {
        global[48] = 1.0; // is_west_extension
    }
    let oya_idx = kyoku.oya as usize;
    let oya_top = (0..4usize).all(|j| {
        j == oya_idx
            || kyoku.scores[oya_idx] > kyoku.scores[j]
            || (kyoku.scores[oya_idx] == kyoku.scores[j] && oya_idx < j)
    });
    if round_num + 1 >= kyoku.rules.base_rounds
        && kyoku.rules.agariyame
        && kyoku.scores[oya_idx] >= kyoku.rules.return_score
        && oya_top
    {
        global[49] = 1.0;
    }

    // 50..58: Riichi & Open meld counts
    for r in 0..4usize {
        let pl = &kyoku.players[(h_idx + r) % 4];
        if pl.is_riichi || pl.reach_declared {
            global[50 + r] = 1.0;
        }
        let open_cnt = pl.melds.iter().filter(|m| m.kind.is_open()).count();
        global[54 + r] = open_cnt as f32 / 4.0;
    }

    // 58: Self shanten scaled `[-1..6] -> [0.0..1.0]`
    global[58] = ((hero_shanten + 1).clamp(0, 7) as f32) / 7.0;

    // 59..62: Self furiten flags
    if hero.furiten.is_discard_furiten(waits_mask) {
        global[59] = 1.0;
    }
    if hero.furiten.temp_furiten {
        global[60] = 1.0;
    }
    if hero.furiten.riichi_furiten {
        global[61] = 1.0;
    }

    // 62..64: Two-step micro-state flags `[at_kan_select, at_reach_declare]`
    if kyoku.phase.is_kan_select() {
        global[62] = 1.0;
    }
    if kyoku.phase.is_reach_discard() {
        global[63] = 1.0;
    }

    let _ = PUBLIC_SPATIAL_CHANNELS;
}

/// Encode pure hand-free, wall-free, dora-free scoreboard state `[48]` for `Janri v2` `TableValueHead`.
#[allow(clippy::needless_range_loop)]
pub fn encode_table_obs(
    rules: &RulesetConfig,
    round_wind: u8,
    kyoku_idx: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    hero_seat: u8,
) -> [f32; TABLE_OBS_DIM] {
    let mut out = [0.0f32; TABLE_OBS_DIM];
    encode_table_obs_into(
        rules, round_wind, kyoku_idx, honba, kyotaku, scores, hero_seat, &mut out,
    );
    out
}

/// Zero-allocation encoder for the `48D` pure scoreboard `table_obs` vector.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
pub fn encode_table_obs_into(
    rules: &RulesetConfig,
    round_wind: u8,
    kyoku_idx: u8,
    honba: u8,
    kyotaku: u8,
    scores: [i32; 4],
    hero_seat: u8,
    table_obs: &mut [f32; TABLE_OBS_DIM],
) {
    table_obs.fill(0.0);
    let is_sanma = rules.is_sanma();
    let p_cnt = rules.active_players();
    let p_u8 = p_cnt as u8;
    let h_idx = (hero_seat as usize) % p_cnt;
    let oya = kyoku_idx % p_u8;
    let hero_sw = ((hero_seat % p_u8) + p_u8 - oya) % p_u8;

    if (round_wind as usize) < 3 {
        table_obs[round_wind as usize] = 1.0; // 0..3
    }
    table_obs[3 + (kyoku_idx as usize % p_cnt)] = 1.0; // 3..7
    table_obs[7 + (hero_sw as usize % p_cnt)] = 1.0; // 7..11
    table_obs[11 + h_idx] = 1.0; // 11..15: initial East-1 seat
    table_obs[15] = (honba as f32 / 5.0).min(2.0);
    table_obs[16] = (kyotaku as f32 / 4.0).min(2.0);

    let hero_score = scores[h_idx] as f32;
    let start_center = if is_sanma { rules.start_score } else { 25_000 };
    for r in 0..p_cnt {
        let sc = scores[(h_idx + r) % p_cnt];
        table_obs[17 + r] = (sc - start_center) as f32 / 25_000.0; // 17..21 (`r=3` stays `0.0` in Sanma)
        table_obs[21 + r] = ((sc - rules.return_score) as f32 / 15_000.0).clamp(-2.0, 2.0); // 21..25
    }

    for opp_r in 1..p_cnt {
        let opp_sc = scores[(h_idx + opp_r) % p_cnt] as f32;
        let diff = hero_score - opp_sc;
        let base_g = 25 + (opp_r - 1) * 3; // 25..34 (`opp_r=3` stays `0.0` in Sanma)
        table_obs[base_g] = (diff / 2_000.0).tanh();
        table_obs[base_g + 1] = (diff / 8_000.0).tanh();
        table_obs[base_g + 2] = (diff / 20_000.0).tanh();
    }

    let is_split = rules.tie_break == TieBreakPolicy::SplitRankWeights;
    if is_split {
        let mut strictly_higher = 0usize;
        let mut tied_total = 1usize;
        for s in 0..p_cnt {
            if s == h_idx {
                continue;
            }
            if scores[s] > scores[h_idx] {
                strictly_higher += 1;
            } else if scores[s] == scores[h_idx] {
                tied_total += 1;
            }
        }
        let share = 1.0 / (tied_total as f32);
        for r in strictly_higher..(strictly_higher + tied_total).min(p_cnt) {
            table_obs[34 + r] = share; // 34..38 (`37` stays `0.0` in Sanma)
        }
    } else {
        let mut hero_rank = 0usize;
        for s in 0..p_cnt {
            if s == h_idx {
                continue;
            }
            let beats_hero = scores[s] > scores[h_idx] || (scores[s] == scores[h_idx] && s < h_idx);
            if beats_hero {
                hero_rank += 1;
            }
        }
        table_obs[34 + hero_rank] = 1.0; // 34..38
    }

    for opp_r in 1..p_cnt {
        let opp_seat = (h_idx + opp_r) % p_cnt;
        table_obs[38 + (opp_r - 1)] = if is_split {
            0.5
        } else if h_idx < opp_seat {
            1.0
        } else {
            0.0
        };
    }
    table_obs[41] = if is_split { 1.0 } else { 0.0 };

    let round_num = round_wind * p_u8 + (kyoku_idx % p_u8);
    if round_num + 1 >= rules.base_rounds {
        table_obs[42] = 1.0;
    }
    if round_num >= rules.base_rounds {
        table_obs[43] = 1.0;
    }
    let oya_idx = oya as usize;
    let oya_top = (0..p_cnt).all(|j| {
        j == oya_idx || scores[oya_idx] > scores[j] || (scores[oya_idx] == scores[j] && oya_idx < j)
    });
    if round_num + 1 >= rules.base_rounds
        && rules.agariyame
        && scores[oya_idx] >= rules.return_score
        && oya_top
    {
        table_obs[44] = 1.0;
    }
    if (rules.base_rounds as usize) <= p_cnt {
        table_obs[45] = 1.0;
    }
    if rules.bust_ends_game {
        table_obs[46] = 1.0;
    }
    let min_sc = scores[..p_cnt].iter().copied().min().unwrap_or(0);
    table_obs[47] = ((min_sc as f32) / 10_000.0).clamp(-1.0, 3.0);
}

/// Zero-allocation encoder for `Janri v2` `V2ExtraStem` (`[24, 34]` + `[32]`), `128`-step `events`, and `table_obs`.
/// Strictly preserves $S_3$ suit-permutation equivariance across Manzu, Pinzu, and Souzu!
#[allow(clippy::needless_range_loop)]
pub fn encode_v2_extensions_into(
    kyoku: &KyokuState,
    hero_seat: u8,
    v2_spatial: &mut [f32; V2_EXTRA_SPATIAL_FLOATS],
    v2_global: &mut [f32; V2_EXTRA_GLOBAL_DIM],
    events: &mut [u32; MAX_PUBLIC_EVENTS],
    event_len: &mut u8,
    table_obs: &mut [f32; TABLE_OBS_DIM],
) {
    v2_spatial.fill(0.0);
    v2_global.fill(0.0);
    events.fill(0);

    let h_idx = (hero_seat as usize) % 4;
    let hero = &kyoku.players[h_idx];

    #[inline(always)]
    fn set_v2_sp(buf: &mut [f32; V2_EXTRA_SPATIAL_FLOATS], ch: usize, tile: usize, val: f32) {
        buf[ch * NUM_TILE_TOKENS + tile] = val;
    }

    // Track visible red fives (`0=5mr, 1=5pr, 2=5sr`) across hero closed hand, all melds, uncalled rivers, dora indicators, and pending claim
    let mut aka_seen = [false; 3];
    for s in 0..3usize {
        if hero.hand.aka[s] {
            aka_seen[s] = true;
        }
        if (kyoku.dora_indicator_aka_mask & (1u8 << s)) != 0 {
            aka_seen[s] = true;
            set_v2_sp(v2_spatial, 2, 4 + 9 * s, 1.0); // ch 2: revealed dora indicator is red five
        }
    }

    let mut claim_is_aka_scalar = false;
    match kyoku.phase {
        DecisionPhase::Claim {
            tile,
            is_aka,
            is_kakan,
            is_ankan,
            ..
        } => {
            if is_aka {
                claim_is_aka_scalar = true;
                set_v2_sp(v2_spatial, 0, tile.index(), 1.0); // ch 0: pending claim tile is red five
                if !is_kakan
                    && !is_ankan
                    && let Some(slot) = tile.aka_slot()
                {
                    aka_seen[slot] = true;
                }
            }
            if is_kakan || is_ankan {
                v2_global[9] = 1.0; // chankan claim window
            }
            if is_kakan {
                v2_global[10] = 1.0;
            }
            if is_ankan {
                v2_global[11] = 1.0;
            }
        }
        DecisionPhase::SelfTurn { actor } if actor == hero_seat => {
            if let Some((dt, true)) = hero.last_drawn {
                set_v2_sp(v2_spatial, 1, dt.index(), 1.0); // ch 1: hero's drawn tile is red five
            }
        }
        _ => {}
    }

    // Channels 3..7: uncalled red-five discards in each player's river (`r = 0..4`)
    // Channels 8..20: exact Chi called-tile geometry (`ChiLow`, `ChiMid`, `ChiHigh` per player `r = 0..4`)
    // Channels 20..24: open meld called-tiles grouped by egocentric feeder seat (`0=Hero, 1=Shimo, 2=Toimen, 3=Kami`)
    for r in 0..4usize {
        let seat = (h_idx + r) % 4;
        let pl = &kyoku.players[seat];

        if pl.is_ippatsu {
            v2_global[r] = 1.0; // 0..4: active ippatsu
        }
        if pl.is_double_riichi {
            v2_global[4 + r] = 1.0; // 4..8: double riichi
        }

        for d in &pl.discards {
            if d.is_aka && !d.was_called {
                set_v2_sp(v2_spatial, 3 + r, d.tile.index(), 1.0);
                if let Some(slot) = d.tile.aka_slot() {
                    aka_seen[slot] = true;
                }
            }
        }

        for m in &pl.melds {
            if m.aka_count > 0 {
                for t in m.tiles() {
                    if let Some(slot) = t.aka_slot() {
                        aka_seen[slot] = true;
                    }
                }
            }
            if m.kind == MeldKind::Chi
                && let Some(ct) = m.called_tile
                && let Some(chi_act) = classify_chi_action(m.base_tile, ct)
            {
                let sub = match chi_act {
                    Action::CHI_LOW => 0,
                    Action::CHI_MID => 1,
                    _ => 2,
                };
                set_v2_sp(v2_spatial, 8 + 3 * r + sub, ct.index(), 1.0);
            }
            if m.kind.is_open()
                && let (Some(feeder), Some(ct)) = (m.from_who, m.called_tile)
            {
                let rel_feeder = ((feeder as usize) + 4 - h_idx) % 4;
                set_v2_sp(v2_spatial, 20 + rel_feeder, ct.index(), 1.0);
            }
        }
    }

    // Channel 7: unseen red five still hidden in opponent hands / wall (placed at 4, 13, 22 for exact S_3 equivariance!)
    let mut unseen_aka_cnt = 0u8;
    for s in 0..3usize {
        if !aka_seen[s] {
            set_v2_sp(v2_spatial, 7, 4 + 9 * s, 1.0);
            unseen_aka_cnt += 1;
        }
    }

    if !kyoku.any_call_or_kan && kyoku.global_turn_counter < 4 {
        v2_global[8] = 1.0; // uninterrupted first go-around
    }
    if kyoku.is_rinshan_turn {
        v2_global[12] = 1.0;
    }
    if claim_is_aka_scalar {
        v2_global[13] = 1.0;
    }
    v2_global[14] = (unseen_aka_cnt as f32) / 3.0;
    v2_global[15] = (kyoku.total_kans as f32) / 4.0;

    // 16..20: Pao liability awareness (`16`: hero owes pao to someone; `17..20`: opponent `opp_r` owes or holds pao)
    let hero_u8 = hero_seat;
    let hero_owes_pao = kyoku.players.iter().any(|p| {
        p.pao_daisangen == Some(hero_u8)
            || p.pao_daisuushii == Some(hero_u8)
            || p.pao_suukantsu == Some(hero_u8)
            || p.pao_rinshan == Some(hero_u8)
    });
    if hero_owes_pao {
        v2_global[16] = 1.0;
    }
    for opp_r in 1..=3usize {
        let opp_pl = &kyoku.players[(h_idx + opp_r) % 4];
        if opp_pl.pao_daisangen.is_some()
            || opp_pl.pao_daisuushii.is_some()
            || opp_pl.pao_suukantsu.is_some()
            || opp_pl.pao_rinshan.is_some()
        {
            v2_global[16 + opp_r] = 1.0;
        }
    }

    // 20..32 (`12D`): Empirical-Bayes Laplace-shrunk same-game cross-kyoku opponent style statistics
    for opp_r in 1..=3usize {
        let opp_seat = (h_idx + opp_r) % 4;
        let hist = kyoku.table_history[opp_seat];
        let n = hist.rounds_played as f32;
        let base_idx = 20 + (opp_r - 1) * 4;
        if n > 0.0 {
            let denom = n + 4.0;
            v2_global[base_idx] = (n / 12.0).min(1.5);
            v2_global[base_idx + 1] = ((hist.call_rounds as f32) - 0.32 * n) / denom;
            v2_global[base_idx + 2] = ((hist.riichi_rounds as f32) - 0.18 * n) / denom;
            v2_global[base_idx + 3] =
                (((hist.win_rounds as f32) - (hist.deal_in_rounds as f32)) - 0.08 * n) / denom;
        }
    }

    // Egocentric 128-event sequence
    let n_ev = (kyoku.event_len as usize).min(MAX_PUBLIC_EVENTS);
    for i in 0..n_ev {
        events[i] = kyoku.events[i].relative_to(hero_seat);
    }
    *event_len = n_ev as u8;

    encode_table_obs_into(
        &kyoku.rules,
        kyoku.round_wind,
        kyoku.kyoku_idx,
        kyoku.honba,
        kyoku.start_kyotaku,
        kyoku.start_scores,
        hero_seat,
        table_obs,
    );
    let _ = V2_EXTRA_SPATIAL_CHANNELS;
}
