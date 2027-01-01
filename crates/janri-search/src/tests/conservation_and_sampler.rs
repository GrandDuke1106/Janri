use super::*;

#[test]
fn test_136_tile_exact_physical_conservation_and_riichi_constraints() {
    // Construct a rich mid-game KyokuState with:
    // - Melds: Chi [4m, 5mr, 6m] on Seat 0, Pon [S, S, S] on Seat 2, Ankan [C, C, C, C] on Seat 3 (total_kans = 1)
    // - Called discards (`was_called == true`, must not be double-subtracted) and uncalled discards (incl. `5pr`)
    // - Red five `5sr` in Seat 0's closed hand
    // - 2 revealed dora indicators (`1m`, `1s`)
    // - Seat 1 in Riichi (`is_riichi = true`), requiring tenpai (`shanten <= 0`) and non-furiten waits
    let mut p0 = PlayerState {
        hand: HandCounts::from_tenhou_str("23m345p2340s11z").unwrap(), // 11 closed tiles (incl. 5sr)
        last_drawn: Some((Tile34(1), false)),
        ..Default::default()
    };
    p0.melds.push(MeldInfo {
        kind: MeldKind::Chi,
        base_tile: Tile34(3), // 4m, 5mr, 6m
        aka_count: 1,
        from_who: Some(3),
        called_tile: Some(Tile34(3)),
        called_is_aka: false,
    });

    // Seat 1: in Riichi, 13 unknown hidden tiles, 2 uncalled discards (`9m`, `5pr`) + 1 called discard (`S`)
    let mut p1 = PlayerState {
        unknown_tiles: 13,
        is_riichi: true,
        has_discarded: true,
        any_discard_called: true,
        ..Default::default()
    };
    p1.discards = smallvec![
        mk_discard(Tile34(8), false, false, false, 1), // 9m (uncalled)
        mk_discard(Tile34::S, false, true, false, 3),  // S (called by Seat 2 Pon)
        mk_discard(Tile34(13), true, false, true, 6),  // 5pr (uncalled, riichi declare)
    ];
    for d in &p1.discards {
        p1.furiten.record_own_discard(d.tile);
    }

    // Seat 2: Pon of S (`2z`), 10 unknown closed tiles, 2 uncalled discards (`9p`, `9s`)
    let mut p2 = PlayerState {
        unknown_tiles: 10,
        has_discarded: true,
        ..Default::default()
    };
    p2.melds.push(MeldInfo {
        kind: MeldKind::Pon,
        base_tile: Tile34::S,
        aka_count: 0,
        from_who: Some(1),
        called_tile: Some(Tile34::S),
        called_is_aka: false,
    });
    p2.discards = smallvec![
        mk_discard(Tile34(17), false, false, false, 2), // 9p
        mk_discard(Tile34(26), false, false, false, 5), // 9s
    ];

    // Seat 3: Ankan of C (`7z`), 10 unknown closed tiles, 1 called discard (`4m`) + 1 uncalled discard (`W`)
    let mut p3 = PlayerState {
        unknown_tiles: 10,
        has_discarded: true,
        any_discard_called: true,
        ..Default::default()
    };
    p3.melds.push(MeldInfo {
        kind: MeldKind::Ankan,
        base_tile: Tile34::C,
        aka_count: 0,
        from_who: None,
        called_tile: None,
        called_is_aka: false,
    });
    p3.discards = smallvec![
        mk_discard(Tile34(3), false, true, false, 0), // 4m (called by Seat 0 Chi)
        mk_discard(Tile34::W, false, false, false, 4), // W (uncalled)
    ];

    // Total tiles in play:
    // Closed hands: 11 + 13 + 10 + 10 = 44
    // Melds: 3 (Chi) + 3 (Pon) + 4 (Ankan) = 10
    // Uncalled discards: 2 (p1) + 2 (p2) + 1 (p3) = 5
    // Dead wall: 14 (2 revealed dora + 12 unrevealed)
    // Remaining live wall: 136 - (44 + 10 + 5 + 14) = 63.
    let mut ks = KyokuState::new_from_stream(
        RulesetConfig::tenhou_hanchan(),
        0,
        0,
        1,
        1,
        0,
        [26_000, 24_000, 25_000, 24_000],
        Tile34(0), // 1m dora indicator
        [p0, p1, p2, p3],
    );
    ks.dora_indicators.push(Tile34(18)); // 2nd dora indicator `1s` from Ankan
    ks.total_kans = 1;
    ks.kan_owners_mask = 1 << 3;
    ks.any_call_or_kan = true;
    ks.live_remaining = 63;
    ks.global_turn_counter = 7;
    ks.phase = DecisionPhase::SelfTurn { actor: 0 };

    let engine = make_smoke_engine(2026);
    let pub_obs = PublicObs::encode(&ks, 0);
    let mask = ks.legal_actions(0);
    let base_out = engine.forward_single(
        &pub_obs,
        None,
        mask,
        RankWeights::TENHOU,
        InferenceGatingConfig::default(),
    );

    let sampler_cfg = BeliefSamplerConfig {
        num_worlds: 32,
        gibbs_sweeps: 3,
        prior_temperature: 1.0,
        riichi_resample_tries: 24,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(424242);
    let (worlds, audits) =
        sample_consistent_worlds_with_audit(&ks, 0, &base_out, &sampler_cfg, &mut rng);

    assert_eq!(worlds.len(), 32);
    assert_eq!(audits.len(), 32);

    let p1_disc_mask = (1u64 << 8) | (1u64 << Tile34::S.0) | (1u64 << 13);

    for (w_idx, (world, audit)) in worlds.iter().zip(audits.iter()).enumerate() {
        // 1. Exact closed hand counts & observer invariance
        assert_eq!(world.sampled_hands[0], ks.players[0].hand);
        assert_eq!(world.sampled_hands[0].total_tiles(), 11);
        assert_eq!(world.sampled_hands[1].total_tiles(), 13);
        assert_eq!(world.sampled_hands[2].total_tiles(), 10);
        assert_eq!(world.sampled_hands[3].total_tiles(), 10);

        // 2. Riichi opponent (Seat 1) tenpai + non-furiten constraint check
        assert!(
            world.riichi_constraints_satisfied,
            "world {w_idx} failed Riichi tenpai/non-furiten constraint"
        );
        assert_eq!(compute_shanten(&world.sampled_hands[1].counts, 0), 0);
        let s1_waits = tenpai_waits_mask(&world.sampled_hands[1].counts, 0);
        assert_ne!(s1_waits, 0);
        assert_eq!(
            s1_waits & p1_disc_mask,
            0,
            "Riichi waits {s1_waits:#x} overlapped own discards {p1_disc_mask:#x}"
        );

        // 3. Exhausted quad (`7z = C` Ankan) must have 0 copies in all hands & active wall
        for hand in &world.sampled_hands {
            assert_eq!(hand.counts[Tile34::C.index()], 0);
        }

        // 4. Verify revealed dora indicators and remaining live wall length on `sampled_wall`
        assert_eq!(world.sampled_wall.live_remaining(), 63);
        assert_eq!(
            world.sampled_wall.dora_indicators().as_slice(),
            &[Tile34(0), Tile34(18)]
        );
        assert_eq!(audit.rinshan_drawn, 1);
        assert_eq!(audit.dora_revealed, 2);
        assert_eq!(audit.live_end, 121);
        assert_eq!(audit.live_cursor, 121 - 63);

        // 5. Exact 136-tile union conservation across:
        //    4 closed hands (44) + all melds (10) + uncalled discards (5) + live wall (63) + 14-tile dead wall (14) = 136
        let mut tile34_totals = [0u8; 34];
        let mut aka_totals = [0u8; 3];

        // 5a) 4 closed hands
        for sampled_hand in &world.sampled_hands {
            for (dst, &cnt) in tile34_totals.iter_mut().zip(sampled_hand.counts.iter()) {
                *dst += cnt;
            }
            for (dst, &has_aka) in aka_totals.iter_mut().zip(sampled_hand.aka.iter()) {
                if has_aka {
                    *dst += 1;
                }
            }
        }

        // 5b) All 4 players' melds
        for pl in &ks.players {
            for m in &pl.melds {
                for t in m.tiles() {
                    tile34_totals[t.index()] += 1;
                }
                if m.aka_count > 0 {
                    for t in m.tiles() {
                        if let Some(slot) = t.aka_slot() {
                            aka_totals[slot] += m.aka_count;
                            break;
                        }
                    }
                }
            }
        }

        // 5c) Uncalled discards only (`!d.was_called`)
        for pl in &ks.players {
            for d in &pl.discards {
                if !d.was_called {
                    tile34_totals[d.tile.index()] += 1;
                    if d.is_aka
                        && let Some(slot) = d.tile.aka_slot()
                    {
                        aka_totals[slot] += 1;
                    }
                }
            }
        }

        // 5d) Remaining 63-tile live wall (`audit.live_cursor..audit.live_end`), cross-checked against `draw_live()`
        let mut wall_clone = world.sampled_wall.clone();
        let mut drawn_live = Vec::new();
        while let Some(c) = wall_clone.draw_live() {
            drawn_live.push(c);
        }
        assert_eq!(drawn_live.len(), 63);
        assert_eq!(
            drawn_live.as_slice(),
            &audit.tiles[audit.live_cursor..audit.live_end]
        );
        for &c in &drawn_live {
            tile34_totals[c.tile34().index()] += 1;
            if c.is_aka()
                && let Some(slot) = c.tile34().aka_slot()
            {
                aka_totals[slot] += 1;
            }
        }

        // 5e) 14-tile dead wall (`live_end..122` [1 shifted] + `122..132` [5 dora + 5 ura] + `133..136` [3 remaining rinshan] = 14)
        let mut dead_wall_cards: Vec<Tile136> = Vec::with_capacity(14);
        dead_wall_cards.extend_from_slice(&audit.tiles[audit.live_end..122]);
        dead_wall_cards.extend_from_slice(&audit.tiles[122..132]);
        dead_wall_cards.extend_from_slice(&audit.tiles[(132 + audit.rinshan_drawn)..136]);
        assert_eq!(dead_wall_cards.len(), 14);

        for &c in &dead_wall_cards {
            tile34_totals[c.tile34().index()] += 1;
            if c.is_aka()
                && let Some(slot) = c.tile34().aka_slot()
            {
                aka_totals[slot] += 1;
            }
        }

        assert_eq!(
            tile34_totals, [4u8; 34],
            "world {w_idx} violated 4-copy Tile34 conservation: {tile34_totals:?}"
        );
        assert_eq!(
            aka_totals,
            [1, 1, 1],
            "world {w_idx} violated red-five (5mr, 5pr, 5sr) conservation: {aka_totals:?}"
        );

        // Also confirm the full 136-element `Wall` array is an exact permutation of `Tile136(0..136)`.
        let mut seen_136 = [0u8; 136];
        for &c in &audit.tiles {
            seen_136[c.0 as usize] += 1;
        }
        assert_eq!(seen_136, [1u8; 136]);
    }
}

#[test]
fn test_live_self_play_midgame_snapshots_conservation_and_search() {
    use janri_core::GameState;
    use rand::Rng;

    let engine = make_smoke_engine(9001);
    let mut rng = ChaCha8Rng::seed_from_u64(5150);
    let search_cfg = SearchConfig {
        force_trigger: true,
        horizon_decisions: 6,
        top_k_candidates: 3,
        sampler: BeliefSamplerConfig {
            num_worlds: 6,
            gibbs_sweeps: 1,
            prior_temperature: 1.0,
            riichi_resample_tries: 8,
        },
        seed: 42,
        ..Default::default()
    };

    let rulesets = [
        (RulesetConfig::tenhou_hanchan(), RankWeights::TENHOU),
        (RulesetConfig::m_league(), RankWeights::M_LEAGUE),
        (
            RulesetConfig::riichi_dev_openskill(),
            RankWeights::OPENSKILL,
        ),
    ];

    let mut verified_decisions = 0usize;
    for (g_idx, &(rules, rw)) in rulesets.iter().enumerate() {
        let mut game = GameState::new(rules, 70_000 + g_idx as u64);
        for step in 0..60usize {
            if game.kyoku.phase == DecisionPhase::Finished {
                game.advance_after_kyoku();
                if game.is_game_over {
                    break;
                }
            }
            let mut active = None;
            for seat in 0..4u8 {
                let m = game.kyoku.legal_actions(seat);
                if !m.is_empty() {
                    active = Some((seat, m));
                    break;
                }
            }
            let Some((seat, mask)) = active else {
                break;
            };

            if mask.count() >= 2 && step % 11 == 0 {
                let res = PosteriorSearchEngine::search_or_greedy(
                    &engine,
                    &game.kyoku,
                    seat,
                    rw,
                    InferenceGatingConfig::default(),
                    &search_cfg,
                );
                assert!(
                    mask.contains(res.chosen_action),
                    "search chose illegal action {:?}",
                    res.chosen_action
                );
                assert_eq!(res.num_worlds_evaluated, 6);

                // Also audit 136-card conservation at this organic mid-game snapshot.
                let (_, audits) = sample_consistent_worlds_with_audit(
                    &game.kyoku,
                    seat,
                    &res.base_output,
                    &search_cfg.sampler,
                    &mut rng,
                );
                for a in &audits {
                    let mut seen = [0u8; 136];
                    for &c in &a.tiles {
                        seen[c.0 as usize] += 1;
                    }
                    assert_eq!(seen, [1u8; 136]);
                }
                verified_decisions += 1;
                assert!(game.kyoku.apply_action(seat, res.chosen_action));
            } else {
                let acts: Vec<Action> = mask.iter().collect();
                let pick = acts[rng.random_range(0..acts.len())];
                assert!(game.kyoku.apply_action(seat, pick));
            }
        }
    }
    assert!(verified_decisions >= 8);
}
