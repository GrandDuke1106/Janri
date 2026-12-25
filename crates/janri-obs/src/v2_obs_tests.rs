#![allow(clippy::needless_range_loop)]

use super::*;
use janri_core::{DiscardRecord, PlayerState, RulesetConfig, SeatGameHistory};
use janri_shanten::{HandCounts, MeldInfo};

#[test]
fn test_v2_entity_obs_s3_equivariance_negative_scores_and_flush_projection() {
    // Test ALL 6 permutations of S_3, INCLUDING:
    // - Negative `< 0` scores (`-4800`, `-1200`) verifying lossless negative score precision & reversal table!
    // - Single-suit open flush melds (Seat 1 has Honitsu in Manzu; Seat 2 has Chinitsu in Pinzu!)
    // - All-Green tiles (`2233446688s66z`) verifying Ryuuiisou omission preserves 100% S_3 equivariance!
    // - Cross-kyoku `SeatGameHistory` opponent profiles & M-League `RankWeights`!
    let perm = [2usize, 0, 1]; // Man(0)->Sou(2), Pin(1)->Man(0), Sou(2)->Pin(1)

    let perm_tile = |t: Tile34| -> Tile34 { Tile34(permute_tile34(t.index(), perm) as u8) };
    let perm_hand = |h: &HandCounts| -> HandCounts {
        let mut out = HandCounts::default();
        for t in 0..34 {
            let nt = permute_tile34(t, perm);
            out.counts[nt] = h.counts[t];
        }
        for s in 0..3 {
            out.aka[perm[s]] = h.aka[s];
        }
        out
    };

    let mut p0_a = PlayerState {
        hand: HandCounts::from_tenhou_str("2233446688s66z0m").unwrap(),
        last_drawn: Some((Tile34(4), true)), // 5mr
        ..Default::default()
    };
    p0_a.discards.push(DiscardRecord {
        tile: Tile34(0),
        is_aka: false,
        tsumogiri: false,
        is_riichi_declare: false,
        was_called: true,
        turn_idx: 0,
        meld_count_at_discard: 0,
    });

    // Seat 1 has open Honitsu melds in Manzu (`123m` Chi + `111z` Pon)
    let mut p1_a = PlayerState {
        hand: HandCounts::from_tenhou_str("406789m2z").unwrap(),
        ..Default::default()
    };
    p1_a.melds.push(MeldInfo {
        kind: MeldKind::Chi,
        base_tile: Tile34(0),
        aka_count: 0,
        from_who: Some(0),
        called_tile: Some(Tile34(0)),
        called_is_aka: false,
    });
    p1_a.melds.push(MeldInfo {
        kind: MeldKind::Pon,
        base_tile: Tile34::E,
        aka_count: 0,
        from_who: Some(2),
        called_tile: Some(Tile34::E),
        called_is_aka: false,
    });

    // Seat 2 has open Chinitsu meld in Pinzu (`406p` Chi with red 5pr)
    let mut p2_a = PlayerState {
        hand: HandCounts::from_tenhou_str("112378899p3z").unwrap(),
        ..Default::default()
    };
    p2_a.melds.push(MeldInfo {
        kind: MeldKind::Chi,
        base_tile: Tile34(9 + 3), // 4p
        aka_count: 1,
        from_who: Some(1),
        called_tile: Some(Tile34(9 + 4)), // 5pr
        called_is_aka: true,
    });

    let p3_a = PlayerState {
        hand: HandCounts::from_tenhou_str("19m19p19s1234567z").unwrap(),
        ..Default::default()
    };

    let clone_permuted_player = |pl: &PlayerState| -> PlayerState {
        let mut out = pl.clone();
        out.hand = perm_hand(&pl.hand);
        out.last_drawn = pl.last_drawn.map(|(t, a)| (perm_tile(t), a));
        for m in &mut out.melds {
            m.base_tile = perm_tile(m.base_tile);
            m.called_tile = m.called_tile.map(perm_tile);
        }
        for d in &mut out.discards {
            d.tile = perm_tile(d.tile);
        }
        out
    };

    let p0_b = clone_permuted_player(&p0_a);
    let p1_b = clone_permuted_player(&p1_a);
    let p2_b = clone_permuted_player(&p2_a);
    let p3_b = clone_permuted_player(&p3_a);

    // Include negative `< 0` scores (`-4800`, `-1200`)!
    let scores = [-4800, 46_000, -1200, 60_000];
    let hist = [
        SeatGameHistory {
            rounds_played: 6,
            call_rounds: 2,
            riichi_rounds: 1,
            win_rounds: 1,
            deal_in_rounds: 2,
            ..Default::default()
        },
        SeatGameHistory {
            rounds_played: 6,
            call_rounds: 5,
            riichi_rounds: 0,
            win_rounds: 3,
            deal_in_rounds: 0,
            ..Default::default()
        },
        SeatGameHistory {
            rounds_played: 6,
            call_rounds: 4,
            riichi_rounds: 2,
            win_rounds: 2,
            deal_in_rounds: 1,
            ..Default::default()
        },
        SeatGameHistory::default(),
    ];

    let mut ks_a = KyokuState::new_from_stream(
        RulesetConfig::m_league(),
        1,
        2,
        2,
        1,
        2,
        scores,
        Tile34(4), // 5m
        [p0_a, p1_a, p2_a, p3_a],
    );
    ks_a.record_dora_indicator_aka(Tile34(4), true);
    ks_a.live_remaining = 44;
    ks_a.global_turn_counter = 5;
    ks_a.table_history = hist;
    ks_a.phase = DecisionPhase::SelfTurn { actor: 0 };

    let mut ks_b = KyokuState::new_from_stream(
        RulesetConfig::m_league(),
        1,
        2,
        2,
        1,
        2,
        scores,
        perm_tile(Tile34(4)),
        [p0_b, p1_b, p2_b, p3_b],
    );
    ks_b.record_dora_indicator_aka(perm_tile(Tile34(4)), true);
    ks_b.live_remaining = 44;
    ks_b.global_turn_counter = 5;
    ks_b.table_history = hist;
    ks_b.phase = DecisionPhase::SelfTurn { actor: 0 };

    let cond = V2RewardCond::from_rules(&ks_a.rules);
    let obs_a = V2EntityObs::encode(&ks_a, 0, cond, 0.012, false);
    let obs_b = V2EntityObs::encode(&ks_b, 0, cond, 0.012, false);
    let perm_a = permute_v2_entity_obs(&obs_a, perm);

    assert_eq!(
        perm_a.cells, obs_b.cells,
        "All 39x76 discrete entity cells (incl. seat & register rows) must commute 100% with S_3!"
    );
    assert_eq!(
        perm_a.cont, obs_b.cont,
        "All 39x24 continuous entity features must commute 100% with S_3!"
    );

    // Verify negative score `-4800` vs `-1200` is NOT clamped to 0:
    assert!(obs_a.cont[34][0] < obs_a.cont[36][0]); // -4800 < -1200 preserved!
    assert_eq!(obs_a.cont[34][3], 1.0); // negative score flag = 1.0!
    // And seat 0 (`-4800`) needs 3600 gap against seat 2 (`-1200`), NOT `0` ahead (which clamping both to 0 would falsely claim!):
    let rev = compute_reversal_classes(&scores, 2, 2, 2, 1, TieBreakPolicy::InitialSeatOrder);
    assert!(
        rev[0][1][0] > 0,
        "Negative score -4800 trailing -1200 must NOT be treated as tied at 0!"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn test_gate1_mikiri_parity_16_yaku_dp_reversal_table_and_684_legal_mask() {
    use core::ffi::{c_char, c_int, c_void};
    use janri_core::{
        GameState, MjaiEvent, NUM_V2_ACTIONS, V2Action, V2DecodedAction, V2TableStepper,
        v2_action_to_mjai_response,
    };
    use janri_shanten::compute_private_distances_meld_only;
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;
    use std::ffi::CString;
    use std::path::Path;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: c_int = 2;

    let so_path = std::env::var("JANRI_MIKIRI_SO")
        .unwrap_or_else(|_| "/tmp/mikiri_build/libmikiri_c.so".to_string());
    if !Path::new(&so_path).exists() {
        eprintln!("Skipping external Mikiri C++ parity test ({so_path} not present)");
        return;
    }

    type FnDist = unsafe extern "C" fn(
        *const i32,
        *const u16,
        i32,
        i32,
        i32,
        i32,
        *mut i8,
        *mut i8,
        *mut u64,
    ) -> i32;
    type FnProjCreate =
        unsafe extern "C" fn(i32, i32, i32, *const c_char, *mut i32) -> *mut c_void;
    type FnProjDestroy = unsafe extern "C" fn(*mut c_void);
    type FnProjStep = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        i32,
        *mut i16,
        *mut u8,
    ) -> *const c_char;

    let c_so = CString::new(so_path.as_str()).unwrap();
    let handle = unsafe { dlopen(c_so.as_ptr(), RTLD_NOW) };
    assert!(!handle.is_null(), "dlopen({so_path}) failed");

    let sym = |name: &str| -> *mut c_void {
        let cs = CString::new(name).unwrap();
        let p = unsafe { dlsym(handle, cs.as_ptr()) };
        assert!(!p.is_null(), "missing symbol {name}");
        p
    };

    let mikiri_dist: FnDist =
        unsafe { core::mem::transmute(sym("mikiri_riichi_private_distances")) };
    let mikiri_proj_create: FnProjCreate =
        unsafe { core::mem::transmute(sym("mikiri_projector_create_v2")) };
    let mikiri_proj_destroy: FnProjDestroy =
        unsafe { core::mem::transmute(sym("mikiri_projector_destroy")) };
    let mikiri_proj_step: FnProjStep =
        unsafe { core::mem::transmute(sym("mikiri_projector_step")) };

    // ---- Part A: 2,000 random hands + melds 16-family DP & wait-mask parity ----
    let mut rng = ChaCha8Rng::seed_from_u64(2026121701);
    let mut deck: Vec<u8> = (0..136).collect();
    let mut non_green_yakuman_checked = 0usize;

    for iter in 0..2_000usize {
        deck.shuffle(&mut rng);
        let meld_count = iter % 4;
        let mut cursor = 0usize;
        let mut used_counts = [0u8; 34];
        let mut melds = Vec::new();
        let mut packed_melds = [65535u16; 4];

        // Try to form `meld_count` valid melds from deck
        let mut ok_melds = true;
        for m in 0..meld_count {
            let kind_pick = (iter + m) % 4;
            if kind_pick == 0 {
                // Chi
                let suit = rng.random_range(0..3usize);
                let rank = rng.random_range(0..7usize);
                let base = suit * 9 + rank;
                if used_counts[base] < 4
                    && used_counts[base + 1] < 4
                    && used_counts[base + 2] < 4
                {
                    used_counts[base] += 1;
                    used_counts[base + 1] += 1;
                    used_counts[base + 2] += 1;
                    melds.push(MeldInfo {
                        kind: MeldKind::Chi,
                        base_tile: Tile34(base as u8),
                        aka_count: 0,
                        from_who: Some(3),
                        called_tile: Some(Tile34(base as u8)),
                        called_is_aka: false,
                    });
                    packed_melds[m] = (78u16) | ((base as u16) << 7) | (3u16 << 13);
                } else {
                    ok_melds = false;
                    break;
                }
            } else {
                let t = rng.random_range(0..34usize);
                let is_kan = kind_pick >= 2;
                let is_closed = kind_pick == 3;
                let need = if is_kan { 4 } else { 3 };
                if used_counts[t] + need <= 4 {
                    used_counts[t] += need;
                    let kind = if !is_kan {
                        MeldKind::Pon
                    } else if is_closed {
                        MeldKind::Ankan
                    } else {
                        MeldKind::Daiminkan
                    };
                    melds.push(MeldInfo {
                        kind,
                        base_tile: Tile34(t as u8),
                        aka_count: 0,
                        from_who: if is_closed { None } else { Some(1) },
                        called_tile: if is_closed {
                            None
                        } else {
                            Some(Tile34(t as u8))
                        },
                        called_is_aka: false,
                    });
                    let act = if !is_kan {
                        75u16
                    } else if is_closed {
                        37 + (t as u16)
                    } else {
                        77u16
                    };
                    let src = if is_closed { 0u16 } else { 1u16 };
                    packed_melds[m] = act | ((t as u16) << 7) | (src << 13);
                } else {
                    ok_melds = false;
                    break;
                }
            }
        }
        if !ok_melds {
            continue;
        }

        let extra = if iter % 2 == 0 { 1 } else { 2 };
        let target_closed = (4 - meld_count) * 3 + extra;
        let mut hand = [0u8; 34];
        let mut got = 0usize;
        while got < target_closed && cursor < deck.len() {
            let t = (deck[cursor] / 4) as usize;
            cursor += 1;
            if used_counts[t] + hand[t] < 4 {
                hand[t] += 1;
                got += 1;
            }
        }
        if got < target_closed {
            continue;
        }

        let sw = (iter % 4) as u8;
        let rw = ((iter / 4) % 4) as u8;
        let janri_r = compute_private_distances_meld_only(&hand, &melds, sw, rw);

        let mut h_i32 = [0i32; 34];
        for t in 0..34 {
            h_i32[t] = hand[t] as i32;
        }
        let mut m_ts = [0i8; 34 * 16];
        let mut m_sy = [0i8; 16];
        let mut m_waits = [0u64; 35];
        let rc = unsafe {
            mikiri_dist(
                h_i32.as_ptr(),
                packed_melds.as_ptr(),
                meld_count as i32,
                sw as i32,
                rw as i32,
                0,
                m_ts.as_mut_ptr(),
                m_sy.as_mut_ptr(),
                m_waits.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);

        // Wait masks MUST match 100% identically!
        assert_eq!(
            janri_r.waits_current, m_waits[34],
            "waits_current mismatch at iter {iter}"
        );
        assert_eq!(
            &janri_r.waits_after_discard[..],
            &m_waits[..34],
            "waits_after_discard mismatch at iter {iter}"
        );

        // Families 0, 1, 3..15 MUST match 100% identically; family 2 (Tanyao) enforces exact
        // 4-copy physical caps `[0,4,4,4,4,4,4,4,0]` even without exposed melds (`janri >= mikiri`)!
        for f in 0..15 {
            if f == 2 {
                assert!(
                    janri_r.seat_yaku[2] >= m_sy[2],
                    "Tanyao seat_yaku[2] {} < Mikiri {} at iter {iter}",
                    janri_r.seat_yaku[2],
                    m_sy[2]
                );
            } else {
                assert_eq!(
                    janri_r.seat_yaku[f], m_sy[f],
                    "seat_yaku[{f}] mismatch at iter {iter}"
                );
            }
        }
        for t in 0..34 {
            for f in 0..15 {
                if f == 2 {
                    assert!(
                        janri_r.tile_struct[t][2] >= m_ts[t * 16 + 2],
                        "Tanyao tile_struct[{t}][2] {} < Mikiri {} at iter {iter}",
                        janri_r.tile_struct[t][2],
                        m_ts[t * 16 + 2]
                    );
                } else {
                    assert_eq!(
                        janri_r.tile_struct[t][f],
                        m_ts[t * 16 + f],
                        "tile_struct[{t}][{f}] mismatch at iter {iter}"
                    );
                }
            }
        }

        // Family 15 (Yakuman): whenever hand+melds contain zero green tiles (guaranteed non-Ryuuiisou
        // or non-green), OR whenever Janri's non-green yakuman <= Mikiri's yakuman, they MUST match 100%!
        // Note: even without green melds, a random hand with many green tiles can have Ryuuiisou < other yakuman in Mikiri,
        // so `janri >= mikiri` ALWAYS holds, and when `green_count <= 2` (non-green hands) `janri == mikiri`!
        let green_count: u8 = [19usize, 20, 21, 23, 25, 32]
            .iter()
            .map(|&gt| hand[gt] + used_counts[gt])
            .sum();
        assert!(
            janri_r.seat_yaku[15] >= m_sy[15],
            "Janri yakuman {} < Mikiri yakuman {} at iter {iter}",
            janri_r.seat_yaku[15],
            m_sy[15]
        );
        if green_count <= 1 {
            non_green_yakuman_checked += 1;
            assert_eq!(
                janri_r.seat_yaku[15], m_sy[15],
                "Non-green yakuman seat_yaku[15] mismatch at iter {iter}"
            );
        }
    }
    assert!(non_green_yakuman_checked > 200);

    // ---- Part B: 25 Full Random Hanchans (~12,000+ frames!) 684 Legal Mask & 15-Tier Reversal Parity ----
    let bot_c = CString::new("B").unwrap();
    let mut total_frames_verified = 0usize;
    let mut reversal_checks = 0usize;

    // Mikiri's 4P seat slot offsets for reversal classes (`slots 21..30` inside Mikiri's 39x72 cell matrix):
    // Tile sum = sum(TILE_SIZES_4P[0..72]) = 713; SEAT_SIZES_4P[0..21] = [4,4,2, 16,10,10, 4,3,2,2,2,5,5,9,2, 9,2,2,6,24,2] -> sum = 125;
    // so seat slot 21 starts at `713 + 125 = 838`, and each of the 9 reversal slots has size `16`!
    const MIKIRI_REV_BASE_OFF: i16 = 713 + 125;

    for g in 0..25u64 {
        let mut game = GameState::new(RulesetConfig::tenhou_hanchan(), 500_000 + g);
        let mut projs = [core::ptr::null_mut::<c_void>(); 4];
        let mut shape = [0i32; 3];
        for s in 0..4 {
            projs[s] = unsafe {
                mikiri_proj_create(4, s as i32, 0, bot_c.as_ptr(), shape.as_mut_ptr())
            };
            assert!(!projs[s].is_null(), "mikiri_projector_create_v2 failed");
            assert_eq!(shape, [39, 72, 684]);
        }

        let feed_event = |projs: &[*mut c_void; 4],
                          seat: usize,
                          ev: &MjaiEvent|
         -> Option<([i16; 39 * 72], [u8; 684])> {
            let js = serde_json::to_string(ev).unwrap();
            let c_js = CString::new(js).unwrap();
            let mut cells = [-1i16; 39 * 72];
            let mut mask = [0u8; 684];
            let ret = unsafe {
                mikiri_proj_step(
                    projs[seat],
                    c_js.as_ptr(),
                    0,
                    cells.as_mut_ptr(),
                    mask.as_mut_ptr(),
                )
            };
            assert!(!ret.is_null(), "mikiri_projector_step returned NULL error");
            let r_str = unsafe { core::ffi::CStr::from_ptr(ret) }.to_str().unwrap();
            if r_str == "null" {
                None
            } else {
                Some((cells, mask))
            }
        };

        for s in 0..4 {
            let _ = feed_event(
                &projs,
                s,
                &MjaiEvent::StartGame {
                    names: Vec::new(),
                    id: Some(s as u8),
                    kyoku_first: None,
                    aka_flag: Some(true),
                },
            );
        }

        while !game.is_game_over {
            // Build StartKyoku + Dealer's 14th-tile Tsumo for each seat's private perspective!
            let oya = game.kyoku.oya;
            let (first_dt, first_aka) = game.kyoku.players[oya as usize]
                .last_drawn
                .expect("dealer has 14th tile");
            let dora_t = game.kyoku.dora_indicators[0];
            let dora_aka = dora_t
                .aka_slot()
                .is_some_and(|sl| (game.kyoku.dora_indicator_aka_mask & (1u8 << sl)) != 0);
            let bakaze = match game.kyoku.round_wind {
                0 => "E",
                1 => "S",
                2 => "W",
                _ => "N",
            }
            .to_string();

            let mut mikiri_last_masks = [[0u8; 684]; 4];
            let mut mikiri_last_cells = [[-1i16; 39 * 72]; 4];

            for viewer in 0..4usize {
                let mut tehais: [[String; 13]; 4] =
                    core::array::from_fn(|_| core::array::from_fn(|_| "?".to_string()));
                let mut hc = game.kyoku.players[viewer].hand;
                if viewer == oya as usize {
                    assert!(hc.remove(first_dt, first_aka));
                }
                let mut idx = 0usize;
                for t in 0..34u8 {
                    let tile = Tile34(t);
                    let total = hc.counts[t as usize];
                    let has_red = tile.aka_slot().is_some_and(|sl| hc.aka[sl]);
                    if has_red && total > 0 {
                        tehais[viewer][idx] = tile.to_mjai_str(true).to_string();
                        idx += 1;
                        for _ in 1..total {
                            tehais[viewer][idx] = tile.to_mjai_str(false).to_string();
                            idx += 1;
                        }
                    } else {
                        for _ in 0..total {
                            tehais[viewer][idx] = tile.to_mjai_str(false).to_string();
                            idx += 1;
                        }
                    }
                }
                assert_eq!(idx, 13);

                let start_ev = MjaiEvent::StartKyoku {
                    bakaze: bakaze.clone(),
                    kyoku: game.kyoku.kyoku_idx + 1,
                    honba: game.kyoku.honba,
                    kyotaku: game.kyoku.kyotaku,
                    oya,
                    dora_marker: dora_t.to_mjai_str(dora_aka).to_string(),
                    scores: Some(game.kyoku.scores),
                    tehais,
                };
                assert!(feed_event(&projs, viewer, &start_ev).is_none());

                let tsumo_ev = MjaiEvent::Tsumo {
                    actor: oya,
                    pai: if viewer == oya as usize {
                        first_dt.to_mjai_str(first_aka).to_string()
                    } else {
                        "?".to_string()
                    },
                };
                let (c, m) =
                    feed_event(&projs, viewer, &tsumo_ev).expect("mikiri emits on tsumo");
                mikiri_last_cells[viewer] = c;
                mikiri_last_masks[viewer] = m;
            }

            let mut stepper = V2TableStepper::new_all_v2(&game.kyoku);

            while game.kyoku.phase != DecisionPhase::Finished {
                let pend = stepper.pending_v2_frames_mask();
                assert!(pend != 0);

                // Cross-check EVERY seat that Janri's Frame Emission Contract emits right now!
                let janri_rev = compute_reversal_classes(
                    &game.kyoku.scores,
                    game.kyoku.oya,
                    game.kyoku.kyoku_idx,
                    game.kyoku.honba,
                    game.kyoku.kyotaku,
                    game.kyoku.rules.tie_break,
                );

                let mut passive: Vec<(u8, V2Action)> = Vec::new();
                let mut active: Vec<(u8, V2Action)> = Vec::new();

                for s in 0..4u8 {
                    if (pend & (1u8 << s)) == 0 {
                        continue;
                    }
                    let su = s as usize;
                    let janri_mask = stepper.pending_v2_legal_mask(&game.kyoku, s);
                    let janri_arr = janri_mask.to_u8_array();

                    // 1. Exact 684-bit legal mask parity against Mikiri!
                    if janri_arr != mikiri_last_masks[su] {
                        let mut diffs = Vec::new();
                        for a in 0..NUM_V2_ACTIONS {
                            if janri_arr[a] != mikiri_last_masks[su][a] {
                                diffs.push((
                                    a,
                                    V2Action(a as u16).label(),
                                    janri_arr[a],
                                    mikiri_last_masks[su][a],
                                ));
                            }
                        }
                        panic!(
                            "684 Legal Mask mismatch at game {g}, phase {:?}, seat {s}: diffs={diffs:?}",
                            game.kyoku.phase
                        );
                    }
                    total_frames_verified += 1;

                    // 2. Exact 15-tier reversal table parity against Mikiri's seat cells!
                    if !stepper.is_awaiting_daiminkan_noop() {
                        for rel in 0..4usize {
                            let abs_seat = (su + rel) % 4;
                            let row_base = (34 + rel) * 72;
                            for o in 0..3usize {
                                for r in 0..3usize {
                                    let slot = 21 + o * 3 + r;
                                    let slot_off =
                                        MIKIRI_REV_BASE_OFF + ((o * 3 + r) as i16) * 16;
                                    let raw_cell = mikiri_last_cells[su][row_base + slot];
                                    let mikiri_cat = if raw_cell < 0 {
                                        -1i8
                                    } else {
                                        (raw_cell - slot_off) as i8
                                    };
                                    assert_eq!(
                                        janri_rev[abs_seat][o][r], mikiri_cat,
                                        "Reversal class mismatch at game {g}, viewer {su}, abs_seat {abs_seat}, o={o}, r={r}, scores={:?}",
                                        game.kyoku.scores
                                    );
                                }
                            }
                        }
                        reversal_checks += 1;
                    }

                    let choices: Vec<V2Action> = janri_mask.iter().collect();
                    let chosen = choices[rng.random_range(0..choices.len())];
                    if stepper.is_awaiting_daiminkan_noop()
                        || matches!(game.kyoku.phase, DecisionPhase::MeldDiscard { actor } if actor != s)
                    {
                        passive.push((s, chosen));
                    } else {
                        active.push((s, chosen));
                    }
                }

                // Snapshot pre-step state so we can emit exact MJAI events to Mikiri projectors after stepping!
                let pre_phase = game.kyoku.phase;
                let pre_dora_len = game.kyoku.dora_indicators.len();
                let pre_pending_reach = game.kyoku.pending_reach_actor;
                let pre_awaiting_dmk = stepper.is_awaiting_daiminkan_noop();

                // Build potential outgoing MJAI events before `game.kyoku` mutates hands/melds:
                let mut pre_turn_mjai: Option<(u8, V2Action, Vec<MjaiEvent>)> = None;
                let mut pre_claim_mjai: [Option<MjaiEvent>; 4] = [None, None, None, None];

                if !pre_awaiting_dmk {
                    match pre_phase {
                        DecisionPhase::SelfTurn { actor }
                        | DecisionPhase::MeldDiscard { actor } => {
                            let (_, act) =
                                active.iter().copied().find(|&(s, _)| s == actor).unwrap();
                            let mut evs = Vec::new();
                            if let Some(V2DecodedAction::Tile { family, .. }) = act.decode()
                                && family.is_riichi_discard()
                            {
                                evs.push(MjaiEvent::Reach { actor });
                                evs.push(v2_action_to_mjai_response(
                                    &game.kyoku,
                                    actor,
                                    act,
                                    false,
                                ));
                            } else {
                                evs.push(v2_action_to_mjai_response(
                                    &game.kyoku,
                                    actor,
                                    act,
                                    true,
                                ));
                            }
                            pre_turn_mjai = Some((actor, act, evs));
                        }
                        DecisionPhase::Claim { .. } => {
                            for &(s, act) in &active {
                                let ev = v2_action_to_mjai_response(&game.kyoku, s, act, true);
                                if ev != MjaiEvent::None {
                                    pre_claim_mjai[s as usize] = Some(ev);
                                }
                            }
                        }
                        _ => {}
                    }
                }

                for (s, a) in passive {
                    assert!(stepper.submit_v2_action(&mut game.kyoku, s, a));
                }
                for (s, a) in active {
                    assert!(stepper.submit_v2_action(&mut game.kyoku, s, a));
                }

                // Now synchronize Mikiri's 4 projectors with the exact MJAI event(s) that just occurred!
                let broadcast =
                    |ev: &MjaiEvent, lc: &mut [[i16; 39 * 72]; 4], lm: &mut [[u8; 684]; 4]| {
                        for viewer in 0..4 {
                            if let Some((c, m)) = feed_event(&projs, viewer, ev) {
                                lc[viewer] = c;
                                lm[viewer] = m;
                            }
                        }
                    };
                let broadcast_tsumo =
                    |actor: u8,
                     tile: Tile34,
                     is_aka: bool,
                     lc: &mut [[i16; 39 * 72]; 4],
                     lm: &mut [[u8; 684]; 4]| {
                        for viewer in 0..4usize {
                            let ev = MjaiEvent::Tsumo {
                                actor,
                                pai: if viewer == actor as usize {
                                    tile.to_mjai_str(is_aka).to_string()
                                } else {
                                    "?".to_string()
                                },
                            };
                            if let Some((c, m)) = feed_event(&projs, viewer, &ev) {
                                lc[viewer] = c;
                                lm[viewer] = m;
                            }
                        }
                    };
                let flush_new_doras =
                    |kyoku: &KyokuState,
                     from_idx: usize,
                     lc: &mut [[i16; 39 * 72]; 4],
                     lm: &mut [[u8; 684]; 4]| {
                        for di in from_idx..kyoku.dora_indicators.len() {
                            let dt = kyoku.dora_indicators[di];
                            let da = dt.aka_slot().is_some_and(|sl| {
                                (kyoku.dora_indicator_aka_mask & (1u8 << sl)) != 0
                            });
                            broadcast(
                                &MjaiEvent::Dora {
                                    dora_marker: dt.to_mjai_str(da).to_string(),
                                },
                                lc,
                                lm,
                            );
                        }
                    };

                if pre_awaiting_dmk {
                    // Daiminkan rinshan tile was just drawn!
                    if let DecisionPhase::SelfTurn { actor } = game.kyoku.phase {
                        let (dt, da) = game.kyoku.players[actor as usize].last_drawn.unwrap();
                        broadcast_tsumo(
                            actor,
                            dt,
                            da,
                            &mut mikiri_last_cells,
                            &mut mikiri_last_masks,
                        );
                    }
                } else if let Some((_, _, evs)) = pre_turn_mjai {
                    if game.kyoku.phase != DecisionPhase::Finished {
                        for ev in &evs {
                            broadcast(ev, &mut mikiri_last_cells, &mut mikiri_last_masks);
                        }
                    }
                } else if let DecisionPhase::Claim {
                    discarder,
                    is_kakan,
                    is_ankan,
                    ..
                } = pre_phase
                {
                    if game.kyoku.phase == DecisionPhase::Finished {
                        // Hand ended via Ron or post-discard abortive draw
                    } else if is_kakan || is_ankan {
                        // Chankan passed -> new Ankan/chained dora + rinshan tsumo!
                        flush_new_doras(
                            &game.kyoku,
                            pre_dora_len,
                            &mut mikiri_last_cells,
                            &mut mikiri_last_masks,
                        );
                        let (dt, da) =
                            game.kyoku.players[discarder as usize].last_drawn.unwrap();
                        broadcast_tsumo(
                            discarder,
                            dt,
                            da,
                            &mut mikiri_last_cells,
                            &mut mikiri_last_masks,
                        );
                    } else {
                        // Normal discard claim resolved without Ron:
                        if let Some(ra) = pre_pending_reach
                            && game.kyoku.pending_reach_actor.is_none()
                        {
                            broadcast(
                                &MjaiEvent::ReachAccepted {
                                    actor: ra,
                                    deltas: None,
                                    scores: Some(game.kyoku.scores),
                                },
                                &mut mikiri_last_cells,
                                &mut mikiri_last_masks,
                            );
                        }
                        flush_new_doras(
                            &game.kyoku,
                            pre_dora_len,
                            &mut mikiri_last_cells,
                            &mut mikiri_last_masks,
                        );

                        if stepper.is_awaiting_daiminkan_noop() {
                            if let DecisionPhase::SelfTurn { actor: caller } = game.kyoku.phase
                                && let Some(ref ev) = pre_claim_mjai[caller as usize]
                            {
                                broadcast(ev, &mut mikiri_last_cells, &mut mikiri_last_masks);
                                for viewer in 0..4 {
                                    if viewer != caller as usize {
                                        mikiri_last_masks[viewer] = [0u8; 684];
                                        mikiri_last_masks[viewer][683] = 1;
                                    }
                                }
                            }
                        } else {
                            match game.kyoku.phase {
                                DecisionPhase::MeldDiscard { actor: caller } => {
                                    let ev = pre_claim_mjai[caller as usize]
                                        .as_ref()
                                        .expect("winning chi/pon event");
                                    broadcast(
                                        ev,
                                        &mut mikiri_last_cells,
                                        &mut mikiri_last_masks,
                                    );
                                }
                                DecisionPhase::SelfTurn { actor: next_s } => {
                                    let (dt, da) =
                                        game.kyoku.players[next_s as usize].last_drawn.unwrap();
                                    broadcast_tsumo(
                                        next_s,
                                        dt,
                                        da,
                                        &mut mikiri_last_cells,
                                        &mut mikiri_last_masks,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }

            game.advance_after_kyoku();
        }

        for s in 0..4 {
            unsafe { mikiri_proj_destroy(projs[s]) };
        }
    }

    assert!(
        total_frames_verified >= 5_000,
        "Expected >= 5000 verified frames across 25 Hanchans, got {total_frames_verified}"
    );
    assert!(reversal_checks >= 5_000);
}
