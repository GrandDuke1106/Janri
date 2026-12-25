//! `janri-search`: Inference-time tile-conserved `AuxHiddenHead` posterior belief sampler
//! and strictly blind `PublicObs`-only 1~2 turn rollout search plugin.

pub mod rollout;
pub mod sampler;
pub mod trigger;

pub use rollout::{
    CandidateEval, PosteriorSearchEngine, SearchConfig, SearchResult, V2CandidateEval,
    V2SearchResult,
};
pub use sampler::{
    BeliefSamplerConfig, SampledWorld, sample_consistent_worlds,
    sample_consistent_worlds_from_posteriors, sample_consistent_worlds_v2,
};
pub use trigger::{
    SearchTriggerConfig, TriggerReason, should_trigger_search, should_trigger_v2_search,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::sample_consistent_worlds_with_audit;
    use janri_core::{
        Action, DecisionPhase, DiscardRecord, KyokuState, LegalActionMask, NUM_ACTIONS,
        PlayerState, RankWeights, RulesetConfig, Wall,
    };
    use janri_nn::{
        InferenceEngine, InferenceGatingConfig, InferenceOutput, JanriWeights, ModelConfig,
        ModelGeneration,
    };
    use janri_obs::PublicObs;
    use janri_shanten::{
        HandCounts, MeldInfo, MeldKind, Tile34, Tile136, compute_shanten, tenpai_waits_mask,
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use smallvec::smallvec;

    fn make_smoke_engine(seed: u64) -> InferenceEngine {
        let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), seed);
        InferenceEngine::new_pure_cpu(weights)
    }

    fn make_v2_smoke_engine(seed: u64) -> InferenceEngine {
        let weights = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed);
        InferenceEngine::new_pure_cpu(weights)
    }

    fn mk_discard(
        tile: Tile34,
        is_aka: bool,
        was_called: bool,
        is_riichi_declare: bool,
        turn_idx: u8,
    ) -> DiscardRecord {
        DiscardRecord {
            tile,
            is_aka,
            tsumogiri: false,
            is_riichi_declare,
            was_called,
            turn_idx,
            meld_count_at_discard: 0,
        }
    }

    #[test]
    fn test_136_tile_exact_physical_conservation_and_riichi_constraints() {
        // Construct a rich mid-game KyokuState with:
        // - Melds: Chi [4m, 5mr, 6m] on Seat 0, Pon [S, S, S] on Seat 2, Ankan [C, C, C, C] on Seat 3 (total_kans = 1)
        // - Called discards (`was_called == true`, must NOT be double-subtracted!) and uncalled discards (incl. `5pr`)
        // - Red five `5sr` in Seat 0's closed hand
        // - 2 revealed dora indicators (`1m`, `1s`)
        // - Seat 1 in Riichi (`is_riichi = true`), requiring tenpai (`shanten <= 0`) and non-furiten waits!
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
            mk_discard(Tile34::S, false, true, false, 3),  // S (called by Seat 2 Pon!)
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
            mk_discard(Tile34(3), false, true, false, 0), // 4m (called by Seat 0 Chi!)
            mk_discard(Tile34::W, false, false, false, 4), // W (uncalled)
        ];

        // Total tiles in play:
        // Closed hands: 11 + 13 + 10 + 10 = 44
        // Melds: 3 (Chi) + 3 (Pon) + 4 (Ankan) = 10
        // Uncalled discards: 2 (p1) + 2 (p2) + 1 (p3) = 5
        // Dead wall: 14 (2 revealed dora + 12 unrevealed)
        // Remaining live wall: 136 - (44 + 10 + 5 + 14) = 63!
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
            //    4 closed hands (44) + all melds (10) + uncalled discards (5) + live wall (63) + 14-tile dead wall (14) = 136!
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

            // 5c) Uncalled discards ONLY (`!d.was_called`)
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

            // 5e) 14-tile dead wall (`live_end..122` [1 shifted] + `122..132` [5 dora + 5 ura] + `133..136` [3 remaining rinshan] = 14!)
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

            // Also confirm the full 136-element `Wall` array is an exact permutation of `Tile136(0..136)`!
            let mut seen_136 = [0u8; 136];
            for &c in &audit.tiles {
                seen_136[c.0 as usize] += 1;
            }
            assert_eq!(seen_136, [1u8; 136]);
        }
    }

    #[test]
    fn test_strict_non_cheating_blind_rollout_invariance() {
        // Construct THREE KyokuStates (`ks_a`, `ks_b`, `ks_partial`) with IDENTICAL public state and
        // `observer_seat = 0` hand, but completely DIFFERENT opponent hidden hands, walls, furiten flags,
        // and pre-populated `claim_responses`. Both `sample_consistent_worlds` and `search_or_greedy`
        // MUST produce 100% BIT-IDENTICAL outputs!
        let engine = make_smoke_engine(777);
        let rules = RulesetConfig::tenhou_hanchan();

        // Hero (Seat 0) holds `34m 234p 567s 234s 11z` in a Claim window on Seat 3's discarded `5m`
        // (Hero can ChiHigh `[3m,4m,5m]` or Pass; in a second test, Hero is in SelfTurn).
        let hero_hand = HandCounts::from_tenhou_str("34m234p234567s11z").unwrap();

        let mk_common_state = |opp_hands: Option<[HandCounts; 3]>,
                               wall_seed: u64,
                               hidden_furiten: bool,
                               hidden_claim: Option<Action>|
         -> KyokuState {
            let mut p0 = PlayerState {
                hand: hero_hand,
                has_discarded: true,
                ..Default::default()
            };
            p0.discards
                .push(mk_discard(Tile34(8), false, false, false, 0));
            p0.furiten.record_own_discard(Tile34(8));

            let mut p1 = PlayerState::default();
            let mut p2 = PlayerState::default();
            let mut p3 = PlayerState::default();

            match opp_hands {
                Some([h1, h2, h3]) => {
                    p1.hand = h1;
                    p2.hand = h2;
                    p3.hand = h3;
                }
                None => {
                    p1.unknown_tiles = 13;
                    p2.unknown_tiles = 13;
                    p3.unknown_tiles = 13;
                }
            }

            p1.has_discarded = true;
            p1.discards
                .push(mk_discard(Tile34(17), false, false, false, 1));
            p1.furiten.record_own_discard(Tile34(17));
            p1.furiten.temp_furiten = hidden_furiten;

            p2.has_discarded = true;
            p2.discards
                .push(mk_discard(Tile34(26), false, false, false, 2));
            p2.furiten.record_own_discard(Tile34(26));

            p3.has_discarded = true;
            p3.discards
                .push(mk_discard(Tile34(4), false, false, false, 3)); // 5m active claim discard!
            p3.furiten.record_own_discard(Tile34(4));

            let mut ks = KyokuState::new_from_stream(
                rules,
                0,
                1,
                0,
                0,
                1,
                [25_000; 4],
                Tile34(27), // E dora marker
                [p0, p1, p2, p3],
            );
            ks.live_remaining = 66;
            ks.global_turn_counter = 4;
            ks.phase = DecisionPhase::Claim {
                discarder: 3,
                tile: Tile34(4),
                is_aka: false,
                is_kakan: false,
                is_ankan: false,
                is_kita: false,
            };
            ks.claim_responses = [None, hidden_claim, Some(Action::PASS), Some(Action::PASS)];
            ks.attach_search_wall(Wall::from_seed(wall_seed, 99));
            ks
        };

        let ks_a = mk_common_state(
            Some([
                HandCounts::from_tenhou_str("55m123p456s22334z").unwrap(), // Seat 1 could Pon 5m in true world A!
                HandCounts::from_tenhou_str("112233m4455p667z").unwrap(),
                HandCounts::from_tenhou_str("667788m1122s335z").unwrap(),
            ]),
            1001,
            true,
            None, // Seat 1 has pending claim in omniscient world A
        );
        let ks_b = mk_common_state(
            Some([
                HandCounts::from_tenhou_str("123789m789p4455z").unwrap(), // Completely different hidden hands in world B!
                HandCounts::from_tenhou_str("456m123s5566777z").unwrap(),
                HandCounts::from_tenhou_str("147m258p369s2346z").unwrap(),
            ]),
            9_999_999,
            false,
            Some(Action::PASS),
        );
        let ks_partial = mk_common_state(None, 555_555, false, Some(Action::PASS));

        let search_cfg = SearchConfig {
            force_trigger: true,
            horizon_decisions: 8,
            top_k_candidates: 4,
            sampler: BeliefSamplerConfig {
                num_worlds: 16,
                gibbs_sweeps: 2,
                prior_temperature: 1.0,
                riichi_resample_tries: 12,
            },
            seed: 20261211,
            ..Default::default()
        };

        let res_a = PosteriorSearchEngine::search_or_greedy(
            &engine,
            &ks_a,
            0,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            &search_cfg,
        );
        let res_b = PosteriorSearchEngine::search_or_greedy(
            &engine,
            &ks_b,
            0,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            &search_cfg,
        );
        let res_partial = PosteriorSearchEngine::search_or_greedy(
            &engine,
            &ks_partial,
            0,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            &search_cfg,
        );

        assert_eq!(res_a.num_worlds_evaluated, 16);
        for other in [&res_b, &res_partial] {
            assert_eq!(res_a.chosen_action, other.chosen_action);
            assert_eq!(res_a.trigger_reason, other.trigger_reason);
            assert_eq!(res_a.num_worlds_evaluated, other.num_worlds_evaluated);
            assert_eq!(res_a.candidates.len(), other.candidates.len());
            for (ca, cb) in res_a.candidates.iter().zip(other.candidates.iter()) {
                assert_eq!(ca.action, cb.action);
                assert_eq!(ca.prior_prob.to_bits(), cb.prior_prob.to_bits());
                assert_eq!(
                    ca.mean_rollout_utility.to_bits(),
                    cb.mean_rollout_utility.to_bits()
                );
                assert_eq!(ca.score.to_bits(), cb.score.to_bits());
            }
            for a in 0..NUM_ACTIONS {
                assert_eq!(
                    res_a.base_output.policy_logits[a].to_bits(),
                    other.base_output.policy_logits[a].to_bits()
                );
            }
        }
    }

    #[test]
    fn test_all_last_exact_terminal_minogashi_and_point_threshold() {
        // South 4 (All-Last, `round_wind = 1, kyoku_idx = 3, oya = 3`) under Tenhou Hanchan rules (`[2, 1, 0, -3]`):
        // Seat 1 (`observer_seat = 1`, non-dealer) holds an open Tanyao tenpai (`Chi 234m` + `23p 678p 345s 66s`)
        // worth EXACTLY 1,000 points (1 han 30 fu) on Seat 2's discarded `4p` (`Tile34(12)`).
        let engine = make_smoke_engine(31415);

        let build_all_last_claim = |scores: [i32; 4]| -> KyokuState {
            let mut p1 = PlayerState {
                hand: HandCounts::from_tenhou_str("23678p34566s").unwrap(), // 10 tiles, tenpai on 1p/4p (only 4p has Tanyao!)
                has_discarded: true,
                ..Default::default()
            };
            p1.melds.push(MeldInfo {
                kind: MeldKind::Chi,
                base_tile: Tile34(1), // 234m
                aka_count: 0,
                from_who: Some(0),
                called_tile: Some(Tile34(1)),
                called_is_aka: false,
            });

            let mut p0 = PlayerState {
                unknown_tiles: 13,
                has_discarded: true,
                any_discard_called: true,
                ..Default::default()
            };
            p0.discards
                .push(mk_discard(Tile34(1), false, true, false, 0)); // 2m called by p1

            let mut p2 = PlayerState {
                unknown_tiles: 13,
                has_discarded: true,
                ..Default::default()
            };
            p2.discards
                .push(mk_discard(Tile34(12), false, false, false, 1)); // 4p discarded by Toimen (Seat 2)

            let p3 = PlayerState {
                unknown_tiles: 13,
                ..Default::default()
            };

            let mut ks = KyokuState::new_from_stream(
                RulesetConfig::tenhou_hanchan(),
                1, // South
                3, // South 4 (`oya = 3`)
                0,
                0,
                3,
                scores,
                Tile34::E, // Dora = S (0 dora in Seat 1's Tanyao hand)
                [p0, p1, p2, p3],
            );
            ks.any_call_or_kan = true;
            ks.live_remaining = 68;
            ks.global_turn_counter = 2;
            ks.phase = DecisionPhase::Claim {
                discarder: 2,
                tile: Tile34(12), // 4p
                is_aka: false,
                is_kakan: false,
                is_ankan: false,
                is_kita: false,
            };
            ks
        };

        let cfg = SearchConfig {
            horizon_decisions: 6,
            sampler: BeliefSamplerConfig {
                num_worlds: 16,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 8,
            },
            seed: 8888,
            ..Default::default()
        };

        // Case A (Minogashi MUST reject locked-4th-place 1,000-pt Ron):
        // Scores `[36_000, 17_000, 23_000, 24_000]`:
        // Winning 1,000 pts off Seat 2 yields `[36_000, 18_000, 22_000, 24_000]` -> Game Over (`36,000 >= 30,000`, non-oya win),
        // locking Seat 1 in 4th place (`-3.0` exact Tenhou utility)!
        let ks_locked_4th = build_all_last_claim([36_000, 17_000, 23_000, 24_000]);
        let mask_4th = ks_locked_4th.legal_actions(1);
        assert!(mask_4th.contains(Action::HORA));
        assert!(mask_4th.contains(Action::PASS));

        let res_minogashi = PosteriorSearchEngine::search_or_greedy(
            &engine,
            &ks_locked_4th,
            1,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            &cfg,
        );
        assert_eq!(
            res_minogashi.trigger_reason,
            Some(TriggerReason::MinogashiCheck)
        );
        assert_eq!(res_minogashi.num_worlds_evaluated, 16);

        let hora_4th = res_minogashi
            .candidates
            .iter()
            .find(|c| c.action == Action::HORA)
            .expect("HORA must be evaluated");
        let pass_4th = res_minogashi
            .candidates
            .iter()
            .find(|c| c.action == Action::PASS)
            .expect("PASS must be evaluated");

        assert!(
            (hora_4th.mean_rollout_utility - (-3.0)).abs() < 1e-6,
            "1,000-pt Ron locking 4th place must settle exact -3.0 utility, got {}",
            hora_4th.mean_rollout_utility
        );
        assert!(
            pass_4th.mean_rollout_utility > hora_4th.mean_rollout_utility + 0.5,
            "PASS keeping hand alive must beat locked -3.0, got {} vs {}",
            pass_4th.mean_rollout_utility,
            hora_4th.mean_rollout_utility
        );
        assert_eq!(
            res_minogashi.chosen_action,
            Action::PASS,
            "Search must pass (Minogashi) a cheap Ron that locks 4th place!"
        );

        // Case B (Contrast: 1,000-pt Ron overtakes 1st place and clears 30,000 return_score!):
        // Scores `[30_500, 29_800, 20_000, 19_700]`:
        // Winning 1,000 pts off Seat 2 yields `[30_500, 30_800, 19_000, 19_700]` -> Game Over in 1st place (`+2.0` utility)!
        let ks_clinch_1st = build_all_last_claim([30_500, 29_800, 20_000, 19_700]);
        let res_clinch = PosteriorSearchEngine::search_or_greedy(
            &engine,
            &ks_clinch_1st,
            1,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
            &cfg,
        );
        assert_eq!(
            res_clinch.trigger_reason,
            Some(TriggerReason::MinogashiCheck)
        );
        let hora_1st = res_clinch
            .candidates
            .iter()
            .find(|c| c.action == Action::HORA)
            .expect("HORA must be evaluated");
        assert!(
            (hora_1st.mean_rollout_utility - 2.0).abs() < 1e-6,
            "1,000-pt Ron clinching 1st place must settle exact +2.0 utility, got {}",
            hora_1st.mean_rollout_utility
        );
        assert_eq!(
            res_clinch.chosen_action,
            Action::HORA,
            "Search must take HORA when 1,000-pt Ron clinches 1st place!"
        );
    }

    #[test]
    fn test_trigger_reasons_and_posterior_ownership_shift() {
        // 1. Verify all 4 `TriggerReason` branches and forced/finished non-trigger guards.
        let p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("123456m23456p112z").unwrap(),
            last_drawn: Some((Tile34(28), false)),
            ..Default::default()
        };
        let mut ks = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0, // East 1
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            [
                p0,
                PlayerState {
                    unknown_tiles: 13,
                    ..Default::default()
                },
                PlayerState {
                    unknown_tiles: 13,
                    ..Default::default()
                },
                PlayerState {
                    unknown_tiles: 13,
                    ..Default::default()
                },
            ],
        );

        let mut mask = LegalActionMask::EMPTY;
        mask.set(Action(0));
        mask.set(Action(1));

        let mut sharp_out = InferenceOutput {
            policy_logits: [0.0; NUM_ACTIONS],
            masked_log_probs: [f32::NEG_INFINITY; NUM_ACTIONS],
            probs: [0.0; NUM_ACTIONS],
            v_dp: [0.0; 4],
            table_v_dp: [0.0; 4],
            table_expected_utility: 0.0,
            kyoku_delta_ev: 0.0,
            expected_utility: 0.0,
            advantages: [0.0; NUM_ACTIONS],
            opp_wait_probs: [[0.05; 34]; 3],
            opp_owns_probs: [[0.25; 34]; 3],
            oracle_v_dp: None,
        };
        sharp_out.probs[0] = 0.96;
        sharp_out.probs[1] = 0.04;
        sharp_out.masked_log_probs[0] = 0.96f32.ln();
        sharp_out.masked_log_probs[1] = 0.04f32.ln();

        let trig_cfg = SearchTriggerConfig::default();

        // Low entropy (0.168 nats < 0.55) and wide gap (0.92 > 0.22) in East 1 -> does NOT trigger!
        assert_eq!(
            should_trigger_search(&ks, 0, mask, &sharp_out, &trig_cfg),
            None
        );

        // Single forced action never triggers
        let mut single_mask = LegalActionMask::EMPTY;
        single_mask.set(Action(0));
        assert_eq!(
            should_trigger_search(&ks, 0, single_mask, &sharp_out, &trig_cfg),
            None
        );

        // Close top-2 margin with 2 actions where entropy (0.68 nats) < default min_entropy_nats (0.85):
        let mut margin_out = sharp_out.clone();
        margin_out.probs[0] = 0.58;
        margin_out.probs[1] = 0.42;
        margin_out.masked_log_probs[0] = 0.58f32.ln();
        margin_out.masked_log_probs[1] = 0.42f32.ln();
        assert_eq!(
            should_trigger_search(&ks, 0, mask, &margin_out, &trig_cfg),
            Some(TriggerReason::CloseTop2Margin)
        );
        // With lowered min_entropy_nats (0.55), 0.68 nats triggers HighPolicyEntropy!
        let low_ent_cfg = SearchTriggerConfig {
            min_entropy_nats: 0.55,
            ..trig_cfg
        };
        assert_eq!(
            should_trigger_search(&ks, 0, mask, &margin_out, &low_ent_cfg),
            Some(TriggerReason::HighPolicyEntropy)
        );

        // In South 4 close race (`[28_000, 26_000, 24_000, 22_000]`):
        // - Ultra-sharp policy (`top1 = 0.96 >= 0.85`) is skipped by `max_skip_top1_prob = 0.85` fast-path!
        // - Moderately confident policy (`top1 = 0.78 < 0.85`, gap `0.56 > 0.22`, ent `0.53 < 0.85`) triggers `AllLastRankBoundary`!
        ks.round_wind = 1;
        ks.kyoku_idx = 3;
        ks.scores = [28_000, 26_000, 24_000, 22_000];
        assert_eq!(
            should_trigger_search(&ks, 0, mask, &sharp_out, &trig_cfg),
            None
        );
        let mut mod_out = sharp_out.clone();
        mod_out.probs[0] = 0.78;
        mod_out.probs[1] = 0.22;
        mod_out.masked_log_probs[0] = 0.78f32.ln();
        mod_out.masked_log_probs[1] = 0.22f32.ln();
        assert_eq!(
            should_trigger_search(&ks, 0, mask, &mod_out, &trig_cfg),
            Some(TriggerReason::AllLastRankBoundary)
        );

        // 2. Verify AuxHiddenHead ownership posterior strongly shifts opponent tile sampling toward high-prob tiles!
        let mut biased_out = sharp_out;
        biased_out.opp_owns_probs = [[0.02; 34]; 3];
        biased_out.opp_owns_probs[0][Tile34::P.index()] = 0.98; // Shimocha (Seat 1) strongly predicted to hold Haku (P)!

        let mut rng = ChaCha8Rng::seed_from_u64(12345);
        let worlds = sample_consistent_worlds(
            &ks,
            0,
            &biased_out,
            &BeliefSamplerConfig {
                num_worlds: 64,
                gibbs_sweeps: 2,
                prior_temperature: 0.5,
                riichi_resample_tries: 8,
            },
            &mut rng,
        );
        let shimocha_p_copies: usize = worlds
            .iter()
            .map(|w| w.sampled_hands[1].counts[Tile34::P.index()] as usize)
            .sum();
        let baseline_f_copies: usize = worlds
            .iter()
            .map(|w| w.sampled_hands[1].counts[Tile34::F.index()] as usize)
            .sum();
        assert!(
            shimocha_p_copies > baseline_f_copies * 3,
            "High AuxHiddenHead ownership prior must shift sampled hands: P={shimocha_p_copies} vs F={baseline_f_copies}"
        );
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

                    // Also audit 136-card conservation at this organic mid-game snapshot!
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

    #[test]
    fn test_v2_ring_probe_search_non_cheating_parent_invariance_and_minogashi() {
        use janri_core::{NUM_V2_ACTIONS, V2Action, V2LegalMask, V2TileFamily};
        use janri_nn::V2_DEFAULT_EVAL_ALPHA;
        use janri_obs::V2EntityObs;

        let engine = make_v2_smoke_engine(20261218);
        let rules = RulesetConfig::tenhou_hanchan();

        // 1. Pre-warm a parent V2RingHistory with 2 historical frames, then verify:
        //    (a) `search_v2_with_ring` commits exactly 1 frame (+1 step) to `parent_ring` without
        //        corrupting `parent_ring`'s historical KV slots from speculative `V2RingProbe` branches;
        //    (b) `search_v2_with_ring` produces 100% BIT-IDENTICAL outputs across worlds with different
        //        hidden opponent hands / walls / furiten flags;
        //    (c) All-Last Minogashi rejects a locked-4th-place 1,000-pt Ron (`-3.0`) in favor of `PASS`,
        //        and clinches 1st place (`+2.0`) when 1,000-pt Ron overtakes the leader!
        let build_all_last_claim = |scores: [i32; 4], hidden_wall_seed: u64| -> KyokuState {
            let mut p1 = PlayerState {
                hand: HandCounts::from_tenhou_str("23678p34566s").unwrap(),
                has_discarded: true,
                ..Default::default()
            };
            p1.melds.push(MeldInfo {
                kind: MeldKind::Chi,
                base_tile: Tile34(1), // 234m
                aka_count: 0,
                from_who: Some(0),
                called_tile: Some(Tile34(1)),
                called_is_aka: false,
            });
            let mut p0 = PlayerState {
                unknown_tiles: 13,
                has_discarded: true,
                any_discard_called: true,
                ..Default::default()
            };
            p0.discards
                .push(mk_discard(Tile34(1), false, true, false, 0));
            let mut p2 = PlayerState {
                unknown_tiles: 13,
                has_discarded: true,
                ..Default::default()
            };
            p2.discards
                .push(mk_discard(Tile34(12), false, false, false, 1)); // 4p discarded by Seat 2
            let p3 = PlayerState {
                unknown_tiles: 13,
                ..Default::default()
            };

            let mut ks = KyokuState::new_from_stream(
                rules,
                1,
                3,
                0,
                0,
                3,
                scores,
                Tile34::E,
                [p0, p1, p2, p3],
            );
            ks.any_call_or_kan = true;
            ks.live_remaining = 68;
            ks.global_turn_counter = 2;
            ks.phase = DecisionPhase::Claim {
                discarder: 2,
                tile: Tile34(12), // 4p
                is_aka: false,
                is_kakan: false,
                is_ankan: false,
                is_kita: false,
            };
            ks.attach_search_wall(Wall::from_seed(hidden_wall_seed, 77));
            ks
        };

        let ks_4th_a = build_all_last_claim([36_000, 17_000, 23_000, 24_000], 111);
        let ks_4th_b = build_all_last_claim([36_000, 17_000, 23_000, 24_000], 999_999);
        let mask_v2 = ks_4th_a.legal_v2_actions(1);
        let ron_4p = V2Action::from_tile_family(Tile34(12), V2TileFamily::Ron);
        assert!(mask_v2.contains(ron_4p));
        assert!(mask_v2.contains(V2Action::PASS));

        let prep_ring = || -> janri_nn::V2RingHistory {
            let mut r = engine.v2_new_ring();
            let pre_obs = V2EntityObs::encode(
                &ks_4th_a,
                1,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                false,
            );
            let _ = engine.v2_forward_with_ring(
                &mut r,
                &pre_obs,
                None,
                V2LegalMask::NOOP_ONLY,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            assert_eq!(r.total_steps(), 1);
            r
        };

        let cfg = SearchConfig {
            horizon_decisions: 5,
            top_k_candidates: 3,
            sampler: BeliefSamplerConfig {
                num_worlds: 8,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 6,
            },
            seed: 2026_1218,
            ..Default::default()
        };

        let mut ring_a = prep_ring();
        let mut ring_b = prep_ring();
        let mut ring_ref = prep_ring();

        let res_a = PosteriorSearchEngine::search_v2_with_ring(
            &engine,
            &mut ring_a,
            &ks_4th_a,
            1,
            mask_v2,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            &cfg,
        );
        let res_b = PosteriorSearchEngine::search_v2_with_ring(
            &engine,
            &mut ring_b,
            &ks_4th_b,
            1,
            mask_v2,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            &cfg,
        );

        assert_eq!(ring_a.total_steps(), 2);
        assert_eq!(res_a.trigger_reason, Some(TriggerReason::MinogashiCheck));
        assert_eq!(res_a.num_worlds_evaluated, 8);
        assert_eq!(res_a.chosen_action, V2Action::PASS);
        assert_eq!(res_a.chosen_action, res_b.chosen_action);
        for i in 0..NUM_V2_ACTIONS {
            assert_eq!(
                res_a.base_output.policy_logits[i].to_bits(),
                res_b.base_output.policy_logits[i].to_bits()
            );
        }

        // Verify `ring_a` after 8x2 speculative `V2RingProbe` branches matches `ring_ref` with 0 probes!
        let root_obs = V2EntityObs::encode(
            &ks_4th_a,
            1,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let _ = engine.v2_forward_with_ring(
            &mut ring_ref,
            &root_obs,
            None,
            mask_v2,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let next_after_a = engine.v2_forward_with_ring(
            &mut ring_a,
            &root_obs,
            None,
            mask_v2,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            false,
        );
        let next_after_ref = engine.v2_forward_with_ring(
            &mut ring_ref,
            &root_obs,
            None,
            mask_v2,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            false,
        );
        for i in 0..NUM_V2_ACTIONS {
            assert_eq!(
                next_after_a.policy_logits[i].to_bits(),
                next_after_ref.policy_logits[i].to_bits(),
                "V2RingProbe rollout mutated parent_ring at action {i}"
            );
        }

        // Contrast: 1,000-pt Ron clinching 1st place (`+2.0` utility) MUST select `ron_4p`!
        let ks_clinch = build_all_last_claim([30_500, 29_800, 20_000, 19_700], 222);
        let mut ring_clinch = prep_ring();
        let res_clinch = PosteriorSearchEngine::search_v2_with_ring(
            &engine,
            &mut ring_clinch,
            &ks_clinch,
            1,
            ks_clinch.legal_v2_actions(1),
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            &cfg,
        );
        assert_eq!(res_clinch.chosen_action, ron_4p);
    }

    #[test]
    fn test_sanma_108_tile_and_kita_physical_conservation_plus_v2_probe_search() {
        use crate::sampler::sample_consistent_worlds_v2_with_audit;
        use janri_core::{NUM_V2_ACTIONS, V2Action};
        use janri_nn::V2_DEFAULT_EVAL_ALPHA;
        use janri_obs::V2EntityObs;
        use janri_shanten::{compute_shanten_for_players, tenpai_waits_mask_for_players};

        let weights = JanriWeights::init(ModelConfig::tiny_sanma_smoke(), 20261221);
        assert_eq!(weights.config.num_players, 3);
        let engine = InferenceEngine::new_pure_cpu(weights);

        let mut p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("19m234p2340s34z").unwrap(),
            last_drawn: Some((Tile34::N, false)),
            kita_count: 1,
            kita_turns: smallvec![1],
            ..Default::default()
        };
        p0.melds.push(MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34::E,
            aka_count: 0,
            from_who: Some(2),
            called_tile: Some(Tile34::E),
            called_is_aka: false,
        });

        let mut p1 = PlayerState {
            unknown_tiles: 13,
            is_riichi: true,
            has_discarded: true,
            kita_count: 1,
            kita_turns: smallvec![2],
            ..Default::default()
        };
        p1.discards = smallvec![
            mk_discard(Tile34(8), false, false, false, 2), // 9m
            mk_discard(Tile34(13), true, false, true, 5),  // 5pr (Riichi declare at turn 5)
        ];
        for d in &p1.discards {
            p1.furiten.record_own_discard(d.tile);
        }

        let mut p2 = PlayerState {
            unknown_tiles: 7,
            has_discarded: true,
            any_discard_called: true,
            kita_count: 1,
            kita_turns: smallvec![7],
            ..Default::default()
        };
        p2.melds.push(MeldInfo {
            kind: MeldKind::Ankan,
            base_tile: Tile34::F,
            aka_count: 0,
            from_who: None,
            called_tile: None,
            called_is_aka: false,
        });
        p2.melds.push(MeldInfo {
            kind: MeldKind::Ankan,
            base_tile: Tile34::C,
            aka_count: 0,
            from_who: None,
            called_tile: None,
            called_is_aka: false,
        });
        p2.discards = smallvec![
            mk_discard(Tile34::E, false, true, false, 3), // E (called by Seat 0 Pon)
            mk_discard(Tile34::W, false, false, false, 6), // W (uncalled, post-Riichi)
        ];

        let p3 = PlayerState::default();

        let rules = RulesetConfig::tenhou_sanma_hanchan();
        let mut ks = KyokuState::new_from_stream(
            rules,
            0,
            0,
            1,
            1,
            0,
            [36_000, 34_000, 35_000, 0],
            Tile34(0),
            [p0, p1, p2, p3],
        );
        ks.dora_indicators.push(Tile34(9));
        ks.dora_indicators.push(Tile34(18));
        ks.total_kans = 2;
        ks.kan_owners_mask = 1 << 2;
        ks.any_call_or_kan = true;
        ks.live_remaining = 46;
        ks.global_turn_counter = 8;
        ks.phase = DecisionPhase::SelfTurn { actor: 0 };

        let mask = ks.legal_v2_actions(0);
        assert!(mask.contains(V2Action::KITA));

        let mut parent_ring = engine.v2_new_ring();
        let root_obs = V2EntityObs::encode(
            &ks,
            0,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let base_out = engine.v2_forward_with_ring(
            &mut parent_ring,
            &root_obs,
            None,
            mask,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            false,
        );

        let sampler_cfg = BeliefSamplerConfig {
            num_worlds: 24,
            gibbs_sweeps: 3,
            prior_temperature: 1.0,
            riichi_resample_tries: 24,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(20261221);
        let (worlds, audits) =
            sample_consistent_worlds_v2_with_audit(&ks, 0, &base_out, &sampler_cfg, &mut rng);
        assert_eq!(worlds.len(), 24);
        assert_eq!(audits.len(), 24);

        for (w_idx, (world, audit)) in worlds.iter().zip(audits.iter()).enumerate() {
            assert_eq!(world.sampled_hands[0], ks.players[0].hand);
            assert_eq!(world.sampled_hands[0].total_tiles(), 11);
            assert_eq!(world.sampled_hands[1].total_tiles(), 13);
            assert_eq!(world.sampled_hands[2].total_tiles(), 7);
            assert_eq!(world.sampled_hands[3].total_tiles(), 0);

            for opp_hand in &world.sampled_hands[1..=2] {
                assert_eq!(&opp_hand.counts[1..=7], &[0u8; 7]);
                assert_eq!(opp_hand.counts[Tile34::N.index()], 0);
            }

            assert!(
                world.riichi_constraints_satisfied,
                "Sanma world {w_idx} failed Riichi tenpai/non-furiten constraint"
            );
            assert_eq!(
                compute_shanten_for_players(&world.sampled_hands[1].counts, 0, 3),
                0
            );
            let s1_waits = tenpai_waits_mask_for_players(&world.sampled_hands[1].counts, 0, 3);
            assert_ne!(s1_waits, 0);
            assert_eq!(s1_waits & ((1u64 << 8) | (1u64 << 13)), 0);

            assert_eq!(audit.rinshan_drawn, 5);
            assert_eq!(audit.dora_revealed, 3);
            assert_eq!(audit.live_end, 89);
            assert_eq!(audit.live_cursor, 43);
            assert_eq!(world.sampled_wall.num_players(), 3);
            assert_eq!(world.sampled_wall.live_remaining(), 46);
            assert_eq!(
                world.sampled_wall.dora_indicators().as_slice(),
                &[Tile34(0), Tile34(9), Tile34(18)]
            );

            let mut seen_136 = [0u8; 136];
            for &c in &audit.tiles[..108] {
                assert!(c.tile34().is_sanma_tile());
                seen_136[c.0 as usize] += 1;
            }
            for (id, &cnt) in seen_136.iter().enumerate() {
                let expected = u8::from(!(4..32).contains(&id));
                assert_eq!(
                    cnt, expected,
                    "Sanma 108-card permutation broken at Tile136({id}) in world {w_idx}"
                );
            }
        }

        let search_cfg = SearchConfig {
            force_trigger: true,
            horizon_decisions: 4,
            top_k_candidates: 3,
            sampler: BeliefSamplerConfig {
                num_worlds: 4,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 8,
            },
            seed: 777,
            ..Default::default()
        };
        let mut ring_search = engine.v2_new_ring();
        let mut ring_ref = engine.v2_new_ring();
        let res = PosteriorSearchEngine::search_v2_with_ring(
            &engine,
            &mut ring_search,
            &ks,
            0,
            mask,
            false,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            &search_cfg,
        );
        assert_eq!(res.num_worlds_evaluated, 4);
        assert!(mask.contains(res.chosen_action));
        assert!(
            res.candidates.iter().any(|c| c.action == V2Action::KITA),
            "KITA must always be evaluated among Sanma root search candidates when legal"
        );

        let _ = engine.v2_forward_with_ring(
            &mut ring_ref,
            &root_obs,
            None,
            mask,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        let probe_a = engine.v2_forward_with_ring(
            &mut ring_search,
            &root_obs,
            None,
            mask,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            false,
        );
        let probe_b = engine.v2_forward_with_ring(
            &mut ring_ref,
            &root_obs,
            None,
            mask,
            janri_core::V2RewardCond::TENHOU_SANMA_ORIGIN,
            false,
        );
        for i in 0..NUM_V2_ACTIONS {
            assert_eq!(
                probe_a.policy_logits[i].to_bits(),
                probe_b.policy_logits[i].to_bits(),
                "Sanma V2RingProbe search mutated parent_ring at action {i}"
            );
        }
    }

    #[test]
    fn test_hotfix_e1_v2_search_batched_ring_pool_riichi_candidate_opp_context_and_no_slot_collision()
     {
        use janri_core::{GameState, V2DecodedAction, V2LegalMask};
        use janri_nn::V2_DEFAULT_EVAL_ALPHA;
        use janri_obs::V2EntityObs;

        let weights =
            JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2_026_122_305);
        let engine = InferenceEngine::from_weights(weights, true, true).unwrap();

        // Pre-allocate and populate user pool slot `0` (simulating `eval-duplicate` active table slots)
        // to prove `search_v2_with_context`'s ephemeral lease never overwrites user slots!
        engine.v2_pool_init(4);
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 31415);
        let mut ks = gs.kyoku.clone();
        // Give seat 0 a 14-tile tenpai hand (`123m 456p 789s 23p 55z` + `9m` drawn) so `Riichi*` is legal!
        ks.players[0].hand = HandCounts::from_tenhou_str("1239m23456p789s55z").unwrap();
        ks.players[0].last_drawn = Some((Tile34(8), false));
        ks.phase = DecisionPhase::SelfTurn { actor: 0 };
        let legal = ks.legal_v2_actions(0);
        assert!(
            legal.iter().any(|a| matches!(
                a.decode(),
                Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
            )),
            "expected at least one legal atomic Riichi candidate"
        );

        let user_obs =
            V2EntityObs::encode(&ks, 0, janri_core::V2RewardCond::TENHOU_ORIGIN, V2_DEFAULT_EVAL_ALPHA, false);
        let _ = engine.v2_pool_forward_batch(
            &[0],
            true,
            &[user_obs],
            None,
            &[legal],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let before_peek = engine.v2_pool_forward_batch(
            &[0],
            false,
            &[user_obs],
            None,
            &[legal],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );

        let scfg = SearchConfig {
            force_trigger: true,
            horizon_decisions: 6,
            top_k_candidates: 2,
            sampler: BeliefSamplerConfig {
                num_worlds: 4,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 8,
            },
            seed: 2026,
            ..Default::default()
        };

        let mut hero_ring = engine.v2_new_ring();
        let gating = InferenceGatingConfig {
            deal_in_risk_penalty: 0.25,
            enable_all_last_minogashi_gate: true,
        };

        let t0 = std::time::Instant::now();
        let res = PosteriorSearchEngine::search_v2_with_gating(
            &engine,
            &mut hero_ring,
            &ks,
            0,
            legal,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            gating,
            &scfg,
        );
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res.num_worlds_evaluated, 4);
        assert_eq!(hero_ring.total_steps, 1);
        assert!(legal.contains(res.chosen_action));
        assert!(
            res.candidates.iter().any(|c| matches!(
                c.action.decode(),
                Some(V2DecodedAction::Tile { family, .. }) if family.is_riichi_discard()
            )),
            "select_v2_root_candidates must always preserve at least one legal Riichi* action (got {:?}, {:.1}ms)",
            res.candidates,
            elapsed_ms
        );

        // Verify 0-ULP parity between `search_v2_with_gating` (host `V2RingHistory`) and
        // `search_v2_from_committed_pool_slot` (on-GPU committed user pool slot `0`, zero PCIe KV copy)!
        let mut slot0_ring = engine.v2_new_ring();
        let slot0_base_out = engine.v2_forward_with_ring(
            &mut slot0_ring,
            &user_obs,
            None,
            legal,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        engine.v2_pool_reset_slots(&[0]);
        let pool_base_outs = engine.v2_pool_forward_batch(
            &[0],
            true,
            &[user_obs],
            None,
            &[legal],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let res_pool = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
            &engine,
            0,
            pool_base_outs.into_iter().next().unwrap(),
            &ks,
            0,
            legal,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            gating,
            &scfg,
        );
        assert_eq!(res_pool.chosen_action, res.chosen_action);
        assert_eq!(res_pool.candidates.len(), res.candidates.len());
        for (ca, cb) in res_pool.candidates.iter().zip(res.candidates.iter()) {
            assert_eq!(ca.action, cb.action);
            assert_eq!(ca.score.to_bits(), cb.score.to_bits());
            assert_eq!(
                ca.mean_rollout_utility.to_bits(),
                cb.mean_rollout_utility.to_bits()
            );
        }
        assert_eq!(
            slot0_base_out.expected_utility.to_bits(),
            res.base_output.expected_utility.to_bits()
        );

        // Verify user slot `0` was 100% untouched by ephemeral search slots!
        let after_peek = engine.v2_pool_forward_batch(
            &[0],
            false,
            &[user_obs],
            None,
            &[V2LegalMask::NOOP_ONLY],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let before_noop = engine.v2_pool_forward_batch(
            &[0],
            false,
            &[user_obs],
            None,
            &[V2LegalMask::NOOP_ONLY],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        assert_eq!(after_peek[0].v_dp, before_peek[0].v_dp);
        assert_eq!(after_peek[0].v_dp, before_noop[0].v_dp);
    }

    #[test]
    fn test_v2_search_hard_invariants_concurrency_bit_parity_and_anti_spoiler_blindness() {
        use janri_core::{GameState, V2Action, V2LegalMask, V2TileFamily};
        use janri_nn::{V2_DEFAULT_EVAL_ALPHA, v2_gated_action_score};
        use janri_obs::V2EntityObs;
        use std::sync::{Arc, Barrier};

        let weights =
            JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2_026_122_399);
        let engine = Arc::new(InferenceEngine::from_weights(weights, true, false).unwrap());

        // ---- Invariant A: Anti-spoiler blindness invariance ----
        // Two `KyokuState`s with 100% identical public state & hero hand (`seat = 0`), but completely
        // different hidden opponent closed hands & unseen wall order, MUST produce 0-ULP identical
        // `chosen_action`, `base_output`, and per-candidate rollout scores!
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 77_889);
        let mut ks_a = gs.kyoku.clone();
        ks_a.players[0].hand = HandCounts::from_tenhou_str("1237m23456p678s55z").unwrap();
        ks_a.players[0].last_drawn = Some((Tile34(6), false));
        ks_a.phase = DecisionPhase::SelfTurn { actor: 0 };

        let mut ks_b = ks_a.clone();
        // Replace opponent closed hands (`seats 1..=3`) with completely different hidden tiles
        // (tenpai pinfu hands vs honor/terminal hands) without altering any public discard or meld!
        ks_a.players[1].hand = HandCounts::from_tenhou_str("234m345p234s2234z").unwrap();
        ks_a.players[2].hand = HandCounts::from_tenhou_str("567m678p345s6677z").unwrap();
        ks_a.players[3].hand = HandCounts::from_tenhou_str("789m112p789s1144z").unwrap();

        ks_b.players[1].hand = HandCounts::from_tenhou_str("1199m1199p1199s1z").unwrap();
        ks_b.players[2].hand = HandCounts::from_tenhou_str("2288m2288p2288s2z").unwrap();
        ks_b.players[3].hand = HandCounts::from_tenhou_str("3344m4477p3344s3z").unwrap();

        let legal0 = ks_a.legal_v2_actions(0);
        assert_eq!(legal0, ks_b.legal_v2_actions(0));
        let scfg = SearchConfig {
            force_trigger: true,
            horizon_decisions: 6,
            top_k_candidates: 3,
            sampler: BeliefSamplerConfig {
                num_worlds: 4,
                gibbs_sweeps: 1,
                prior_temperature: 1.0,
                riichi_resample_tries: 8,
            },
            seed: 99_101,
            ..Default::default()
        };
        let gating = InferenceGatingConfig {
            deal_in_risk_penalty: 1.5,
            enable_all_last_minogashi_gate: true,
        };

        let mut ring_a = engine.v2_new_ring();
        let mut ring_b = engine.v2_new_ring();
        let res_a = PosteriorSearchEngine::search_v2_with_gating(
            &engine,
            &mut ring_a,
            &ks_a,
            0,
            legal0,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            gating,
            &scfg,
        );
        let res_b = PosteriorSearchEngine::search_v2_with_gating(
            &engine,
            &mut ring_b,
            &ks_b,
            0,
            legal0,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            gating,
            &scfg,
        );
        assert_eq!(res_a.num_worlds_evaluated, 4);
        assert_eq!(res_a.chosen_action, res_b.chosen_action);
        assert_eq!(res_a.candidates.len(), res_b.candidates.len());
        for (ca, cb) in res_a.candidates.iter().zip(res_b.candidates.iter()) {
            assert_eq!(ca.action, cb.action);
            assert_eq!(
                ca.score.to_bits(),
                cb.score.to_bits(),
                "Hidden opponent hand spoiler leaked into blind V2 search candidate {:?}!",
                ca.action
            );
            assert_eq!(
                ca.mean_rollout_utility.to_bits(),
                cb.mean_rollout_utility.to_bits()
            );
        }

        // Verify `v2_gated_action_score` explicitly penalizes dangerous tiles at root candidate selection!
        let mut synth_out = *res_a.base_output.clone();
        let act_7m = V2Action::from_tile_family(Tile34(6), V2TileFamily::Tsumogiri);
        let act_1m = V2Action::from_tile_family(Tile34(0), V2TileFamily::Tedashi);
        assert!(legal0.contains(act_7m) && legal0.contains(act_1m));
        synth_out.masked_log_probs[act_7m.index()] = -0.50;
        synth_out.masked_log_probs[act_1m.index()] = -0.80;
        synth_out.opp_danger_probs = [[0.0; 34]; 3];
        synth_out.opp_danger_probs[0][6] = 0.90; // `7m` has 90% deal-in danger!
        let g_7m = v2_gated_action_score(
            &ks_a,
            0,
            legal0,
            &synth_out,
            act_7m,
            InferenceGatingConfig {
                deal_in_risk_penalty: 1.0,
                enable_all_last_minogashi_gate: false,
            },
        );
        let g_1m = v2_gated_action_score(
            &ks_a,
            0,
            legal0,
            &synth_out,
            act_1m,
            InferenceGatingConfig {
                deal_in_risk_penalty: 1.0,
                enable_all_last_minogashi_gate: false,
            },
        );
        assert!(
            g_1m > g_7m,
            "deal_in_risk_penalty must demote 90%-danger 7m ({g_7m}) below safe 1m ({g_1m})"
        );

        // ---- Invariant B: 8-thread concurrent scratch-slot (`0` & `1`) + `search_v2_with_gating` 0-ULP parity ----
        let num_jobs = 8usize;
        let mut job_states = Vec::with_capacity(num_jobs);
        let mut expected_rings = Vec::with_capacity(num_jobs);
        let mut expected_probes = Vec::with_capacity(num_jobs);
        let mut expected_searches = Vec::with_capacity(num_jobs);

        for j in 0..num_jobs {
            let gsj = GameState::new(RulesetConfig::tenhou_hanchan(), 50_000 + (j as u64) * 137);
            let ksj = gsj.kyoku;
            let seat = match ksj.phase {
                DecisionPhase::SelfTurn { actor } => actor,
                _ => 0,
            };
            let mask = ksj.legal_v2_actions(seat);
            let obs = V2EntityObs::encode(
                &ksj,
                seat,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                false,
            );

            // Sequential ground truth: 2 committed ring steps + 1 probe step + 1 full rollout search
            let mut ref_ring = engine.v2_new_ring();
            let _ = engine.v2_forward_with_ring(
                &mut ref_ring,
                &obs,
                None,
                V2LegalMask::NOOP_ONLY,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            let probe_out = {
                let mut probe = ref_ring.probe();
                engine.v2_probe_with_ring(&mut probe, &obs, None, mask, janri_core::V2RewardCond::TENHOU_ORIGIN)
            };
            let s_res = PosteriorSearchEngine::search_v2_with_gating(
                &engine,
                &mut ref_ring,
                &ksj,
                seat,
                mask,
                false,
                janri_core::V2RewardCond::TENHOU_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                InferenceGatingConfig::default(),
                &SearchConfig {
                    force_trigger: true,
                    horizon_decisions: 3,
                    top_k_candidates: 2,
                    sampler: BeliefSamplerConfig {
                        num_worlds: 2,
                        gibbs_sweeps: 0,
                        prior_temperature: 1.0,
                        riichi_resample_tries: 4,
                    },
                    seed: 7_000 + (j as u64),
                    ..Default::default()
                },
            );
            job_states.push((ksj, seat, mask, obs));
            expected_rings.push(ref_ring);
            expected_probes.push(probe_out.v_dp);
            expected_searches.push((
                s_res.chosen_action,
                s_res
                    .candidates
                    .iter()
                    .map(|c| c.score.to_bits())
                    .collect::<Vec<u32>>(),
            ));
        }

        let barrier = Barrier::new(num_jobs);
        let par_results: Vec<_> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(num_jobs);
            for (j, (ksj, seat, mask, obs)) in job_states.iter().enumerate() {
                let eng = Arc::clone(&engine);
                let bar = &barrier;
                handles.push(scope.spawn(move || {
                    let mut ring = eng.v2_new_ring();
                    bar.wait();
                    let _ = eng.v2_forward_with_ring(
                        &mut ring,
                        obs,
                        None,
                        V2LegalMask::NOOP_ONLY,
                        janri_core::V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                    let probe_out = {
                        let mut probe = ring.probe();
                        eng.v2_probe_with_ring(&mut probe, obs, None, *mask, janri_core::V2RewardCond::TENHOU_ORIGIN)
                    };
                    let s_res = PosteriorSearchEngine::search_v2_with_gating(
                        &eng,
                        &mut ring,
                        ksj,
                        *seat,
                        *mask,
                        false,
                        janri_core::V2RewardCond::TENHOU_ORIGIN,
                        V2_DEFAULT_EVAL_ALPHA,
                        InferenceGatingConfig::default(),
                        &SearchConfig {
                            force_trigger: true,
                            horizon_decisions: 3,
                            top_k_candidates: 2,
                            sampler: BeliefSamplerConfig {
                                num_worlds: 2,
                                gibbs_sweeps: 0,
                                prior_temperature: 1.0,
                                riichi_resample_tries: 4,
                            },
                            seed: 7_000 + (j as u64),
                            ..Default::default()
                        },
                    );
                    (
                        ring,
                        probe_out.v_dp,
                        s_res.chosen_action,
                        s_res
                            .candidates
                            .iter()
                            .map(|c| c.score.to_bits())
                            .collect::<Vec<u32>>(),
                    )
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for j in 0..num_jobs {
            let (ref ring, probe_v, chosen, ref scores) = par_results[j];
            assert_eq!(ring.total_steps, expected_rings[j].total_steps);
            for (a, b) in ring.k_cache.iter().zip(expected_rings[j].k_cache.iter()) {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "Concurrent v2_forward_with_ring corrupted KV cache on job {j}"
                );
            }
            for r in 0..4 {
                assert_eq!(
                    probe_v[r].to_bits(),
                    expected_probes[j][r].to_bits(),
                    "Concurrent v2_probe_with_ring race on job {j}"
                );
            }
            assert_eq!(
                chosen, expected_searches[j].0,
                "Concurrent search action race on job {j}"
            );
            assert_eq!(
                *scores, expected_searches[j].1,
                "Concurrent search score race on job {j}"
            );
        }

        // `[NEW-LOW-02]` External caller invoking `search_v2_from_committed_pool_slot` on slot `5`
        // WITHOUT calling `v2_pool_init` beforehand MUST have slot `5` auto-protected from ephemeral slots!
        let (ref ks, seat, mask, ref root_obs) = job_states[0];
        let w_clone = engine.export_weights();
        let fresh_eng = InferenceEngine::from_weights(w_clone.clone(), true, false).unwrap();
        let ref_eng = InferenceEngine::from_weights(w_clone, true, false).unwrap();
        ref_eng.v2_pool_init(8);
        let scfg = SearchConfig {
            force_trigger: true,
            horizon_decisions: 3,
            top_k_candidates: 2,
            sampler: BeliefSamplerConfig {
                num_worlds: 2,
                gibbs_sweeps: 0,
                prior_temperature: 1.0,
                riichi_resample_tries: 4,
            },
            seed: 7_999,
            ..Default::default()
        };
        let base_fresh = fresh_eng.v2_pool_forward_batch(
            &[5],
            true,
            std::slice::from_ref(root_obs),
            None,
            &[mask],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let base_ref = ref_eng.v2_pool_forward_batch(
            &[5],
            true,
            std::slice::from_ref(root_obs),
            None,
            &[mask],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let s_fresh = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
            &fresh_eng,
            5,
            base_fresh[0].clone(),
            ks,
            seat,
            mask,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            0.003,
            InferenceGatingConfig::default(),
            &scfg,
        );
        let s_ref = PosteriorSearchEngine::search_v2_from_committed_pool_slot(
            &ref_eng,
            5,
            base_ref[0].clone(),
            ks,
            seat,
            mask,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            0.003,
            InferenceGatingConfig::default(),
            &scfg,
        );
        assert_eq!(s_fresh.chosen_action, s_ref.chosen_action);
        let post_fresh = fresh_eng.v2_pool_forward_batch(
            &[5],
            false,
            std::slice::from_ref(root_obs),
            None,
            &[mask],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        let post_ref = ref_eng.v2_pool_forward_batch(
            &[5],
            false,
            std::slice::from_ref(root_obs),
            None,
            &[mask],
            &[janri_core::V2RewardCond::TENHOU_ORIGIN],
        );
        assert_eq!(
            post_fresh[0].v_dp[0].to_bits(),
            post_ref[0].v_dp[0].to_bits(),
            "search_v2_from_committed_pool_slot without prior v2_pool_init clobbered user slot 5!"
        );
    }

    #[test]
    #[allow(clippy::field_reassign_with_default)]
    fn test_sanma_kyoku_transition_and_v2_quiet_horizon_hero_sync() {
        use janri_core::{
            Action, KyokuState, PlayerState, RankWeights, RulesetConfig, V2TableStepper,
        };
        use janri_nn::{
            InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
        };
        use janri_obs::PublicObs;
        use janri_shanten::{HandCounts, Tile34};

        // 1. `[Fix #4]` 3-player Sanma South-2 (`round_wind = 1, kyoku_idx = 1` -> `round_num = 4`, NOT `5`!):
        //    Seat 2 (`observer_seat = 2`, West / non-dealer) holds a 1,000-pt Tsumo (`HORA`) vs discard.
        //    Under Sanma Hanchan (`last_round = 5`), winning South-2 advances to `nr = 5` (South-3, `1, 2`),
        //    NOT Game Over! Test both V1 (`build_next_kyoku_public_obs`) and V2 (`encode_table_obs`) leaf paths!
        let rules_3p = RulesetConfig::tenhou_sanma_hanchan();
        let mut s0 = PlayerState::default();
        s0.unknown_tiles = 13;
        let mut s1 = PlayerState::default();
        s1.unknown_tiles = 13;
        let mut s2 = PlayerState::default();
        s2.hand = HandCounts::from_tenhou_str("234p234567s33344z").unwrap(); // West (`3z`) triplet -> Tsumo legal!
        s2.last_drawn = Some((Tile34(30), false)); // 4z
        let mut ks_3p = KyokuState::new_from_stream(
            rules_3p,
            1, // South
            1, // South-2 (`oya = 1`)
            0,
            0,
            1,
            [35_000, 35_000, 35_000, 0],
            Tile34(9), // 1p dora ind
            [s0, s1, s2, PlayerState::default()],
        );
        ks_3p.phase = janri_core::DecisionPhase::SelfTurn { actor: 2 };
        ks_3p.live_remaining = 40;
        assert!(ks_3p.legal_actions(2).contains(Action::HORA));

        let mut cfg_v1_3p = ModelConfig::tiny_smoke(ModelGeneration::V1);
        cfg_v1_3p.num_players = 3;
        let mut w_v1_3p = JanriWeights::init(cfg_v1_3p, 301);
        // Zero V1 value head so `build_next_kyoku_public_obs` gives ~`0.0`, whereas false Game Over at `[35000, 34000, 36000]`
        // would return Seat 2's 1st-place Tenhou Sanma utility (`> +1.0`!).
        for t in &mut w_v1_3p.tensors {
            if t.name.starts_with("value.") {
                t.data.fill(0.0);
            }
        }
        let eng_v1_3p = InferenceEngine::from_weights(w_v1_3p, false, false).unwrap();
        let scfg_3p = SearchConfig {
            force_trigger: true,
            horizon_decisions: 1,
            top_k_candidates: 2,
            sampler: BeliefSamplerConfig {
                num_worlds: 2,
                gibbs_sweeps: 0,
                prior_temperature: 1.0,
                riichi_resample_tries: 4,
            },
            seed: 20261223,
            ..Default::default()
        };
        let pub_3p = PublicObs::encode(&ks_3p, 2);
        let base_3p = eng_v1_3p.forward_single(
            &pub_3p,
            None,
            ks_3p.legal_actions(2),
            RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
        );
        let res_3p = PosteriorSearchEngine::search_with_base_output(
            &eng_v1_3p,
            base_3p,
            &ks_3p,
            2,
            RankWeights::TENHOU_SANMA,
            InferenceGatingConfig::default(),
            &scfg_3p,
        );
        let hora_cand = res_3p
            .candidates
            .iter()
            .find(|c| c.action == Action::HORA)
            .expect("HORA candidate evaluated");
        assert!(
            hora_cand.mean_rollout_utility.abs() < 0.5,
            "Sanma South-2 Tsumo falsely settled as Hanchan Game Over (mean_rollout_utility={}) instead of continuing to South-3!",
            hora_cand.mean_rollout_utility
        );

        // 2. `[Fix #5.1]` 4-player V2 Search with `horizon_decisions = 2` on a quiet no-claim hand:
        //    Verify post-horizon hero leaf synchronization advances until `observer_seat` receives a
        //    genuine post-root pending frame rather than collapsing all quiet discards onto `base_out.expected_utility`!
        let mut cfg_v2 = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg_v2.has_oracle_critic = false;
        let w_v2 = JanriWeights::init(cfg_v2, 202607);
        let eng_v2 = InferenceEngine::from_weights(w_v2, false, false).unwrap();

        let mut p0 = PlayerState::default();
        p0.hand = HandCounts::from_tenhou_str("19m19p19s12345677z").unwrap();
        p0.last_drawn = Some((Tile34(33), false));
        let mut opp_unknown = PlayerState::default();
        opp_unknown.unknown_tiles = 13;
        let mut ks_v2 = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25_000; 4],
            Tile34(0),
            [p0, opp_unknown.clone(), opp_unknown.clone(), opp_unknown],
        );
        ks_v2.live_remaining = 69;
        let stepper_check = V2TableStepper::new(&ks_v2, [true; 4]);
        let legal_v2 = stepper_check.pending_v2_legal_mask(&ks_v2, 0);
        let mut ring0 = eng_v2.v2_new_ring();
        let scfg_v2 = SearchConfig {
            force_trigger: true,
            horizon_decisions: 2,
            top_k_candidates: 3,
            sampler: BeliefSamplerConfig {
                num_worlds: 2,
                gibbs_sweeps: 0,
                prior_temperature: 1.0,
                riichi_resample_tries: 4,
            },
            seed: 99_881,
            ..Default::default()
        };
        let s_v2 = PosteriorSearchEngine::search_v2_with_gating(
            &eng_v2,
            &mut ring0,
            &ks_v2,
            0,
            legal_v2,
            false,
            janri_core::V2RewardCond::TENHOU_ORIGIN,
            0.003,
            InferenceGatingConfig::default(),
            &scfg_v2,
        );
        assert!(s_v2.candidates.len() >= 2);
        let base_u = s_v2.base_output.expected_utility;
        let any_refreshed = s_v2
            .candidates
            .iter()
            .any(|c| (c.mean_rollout_utility - base_u).abs() > 1e-6);
        assert!(
            any_refreshed,
            "V2 search with horizon_decisions=2 fell back to stale pre-root base_out.expected_utility ({base_u}) across all candidates!"
        );
    }
}
