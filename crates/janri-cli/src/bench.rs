use crate::cli_args::*;
use anyhow::Result;
use janri_core::{DecisionPhase, GameState, RulesetConfig};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA,
};
use janri_obs::{
    ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_FLOATS, OracleHandsView, PUBLIC_GLOBAL_DIM,
    PUBLIC_SPATIAL_FLOATS, PublicObs, V2EntityObs, encode_oracle_obs_into, encode_public_obs_into,
};
use janri_shanten::{
    AgariContext, HandCounts, MeldInfo, MeldKind, ScoringRules, Tile34,
    compute_shanten_and_ukeire_for_players, compute_shanten_for_players, score_agari,
};
use rayon::prelude::*;
use std::time::Instant;

pub(crate) fn run_bench(args: BenchArgs) -> Result<()> {
            configure_rayon_threads(args.threads);
            let use_cuda = effective_use_cuda(args.cuda);
            let devices = parse_cuda_devices(args.cuda_device, args.cuda_devices.as_deref())?;
            let bsz = args.batch_size.max(1);
            let loaded_weights = match args.weights {
                Some(ref p) => Some(JanriWeights::load_safetensors(p)?),
                None => None,
            };
            let weights_is_sanma = loaded_weights.as_ref().is_some_and(|w| w.config.is_sanma());
            let rules = match args.ruleset.as_deref() {
                Some(rs) => parse_ruleset_name(rs)?,
                None if args.sanma || weights_is_sanma => RulesetConfig::tenhou_sanma_hanchan(),
                None => RulesetConfig::tenhou_hanchan(),
            };
            let p_u8 = rules.active_players() as u8;

            // 1. Single-core primitive microbenchmarks (`ns/call` & `µs/call`).
            run_primitive_microbenchmarks(rules);

            // 2. State-machine parallel self-play throughput benchmark (`games/sec`).
            let t_sm = Instant::now();
            let (total_kyokus, total_decisions): (usize, usize) = (0..args.games)
                .into_par_iter()
                .map(|g_idx| {
                    use rand::prelude::*;
                    use rand_chacha::ChaCha8Rng;
                    let seed = 0xBEEF_0000 + (g_idx as u64);
                    let mut rng = ChaCha8Rng::seed_from_u64(seed);
                    let mut game = GameState::new(rules, seed);
                    let mut kyokus = 0usize;
                    let mut decisions = 0usize;
                    while !game.is_game_over {
                        kyokus += 1;
                        while game.kyoku.phase != DecisionPhase::Finished {
                            for seat in 0..p_u8 {
                                let m = game.kyoku.legal_actions(seat);
                                if !m.is_empty() {
                                    decisions += 1;
                                    let chosen = if m.is_forced() {
                                        m.first_action().unwrap()
                                    } else {
                                        let count = m.count() as usize;
                                        let pick = rng.random_range(0..count);
                                        m.iter().nth(pick).unwrap()
                                    };
                                    game.kyoku.apply_action(seat, chosen);
                                    break;
                                }
                            }
                        }
                        game.advance_after_kyoku();
                    }
                    (kyokus, decisions)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            let sm_secs = t_sm.elapsed().as_secs_f64().max(1e-6);

            // 3. Neural inference benchmark (`steps/sec` & `decisions/sec`).
            let engine = match loaded_weights {
                Some(loaded) => {
                    InferenceEngine::from_weights_on_devices(loaded, use_cuda, &devices, args.bf16)?
                }
                None => {
                    let init_mc = if rules.is_sanma() {
                        ModelConfig::tiny_sanma_smoke()
                    } else {
                        ModelConfig::tiny_smoke(ModelGeneration::V2)
                    };
                    let init_w = JanriWeights::init(init_mc, 2026);
                    InferenceEngine::from_weights_on_devices(init_w, use_cuda, &devices, args.bf16)?
                }
            };
            let sample_gs = GameState::new(rules, 777);
            let t_nn = Instant::now();
            if engine.generation() == ModelGeneration::V2 {
                let cond = janri_core::V2RewardCond::from_rules(&rules);
                let v2_obs = V2EntityObs::encode(
                    &sample_gs.kyoku,
                    sample_gs.kyoku.oya,
                    cond,
                    V2_DEFAULT_EVAL_ALPHA,
                    false,
                );
                let v2_mask = sample_gs.kyoku.legal_v2_actions(sample_gs.kyoku.oya);
                if bsz == 1 {
                    let mut ring = engine.v2_new_ring();
                    for step in 0..args.infer_steps {
                        if step > 0 && step.is_multiple_of(64) {
                            ring.reset();
                        }
                        let out = engine.v2_forward_with_ring(
                            &mut ring,
                            &v2_obs,
                            None,
                            v2_mask,
                            cond,
                            true,
                        );
                        std::hint::black_box(out.expected_utility);
                    }
                } else {
                    engine.v2_pool_init(bsz);
                    let slot_ids: Vec<u32> = (0..bsz as u32).collect();
                    engine.v2_pool_reset_slots(&slot_ids);
                    let obs_batch = vec![v2_obs; bsz];
                    let mask_batch = vec![v2_mask; bsz];
                    let cond_batch = vec![cond; bsz];
                    for step in 0..args.infer_steps {
                        if step > 0 && step.is_multiple_of(64) {
                            engine.v2_pool_reset_slots(&slot_ids);
                        }
                        let outs = engine.v2_pool_forward_batch(
                            &slot_ids,
                            true,
                            &obs_batch,
                            None,
                            &mask_batch,
                            &cond_batch,
                        );
                        std::hint::black_box(outs[0].expected_utility);
                    }
                }
            } else {
                let pub_obs = PublicObs::encode(&sample_gs.kyoku, sample_gs.kyoku.oya);
                let legal_mask = sample_gs.kyoku.legal_actions(sample_gs.kyoku.oya);
                if bsz == 1 {
                    for _ in 0..args.infer_steps {
                        let out = engine.forward_single(
                            &pub_obs,
                            None,
                            legal_mask,
                            rules.rank_weights,
                            InferenceGatingConfig::default(),
                        );
                        std::hint::black_box(out.expected_utility);
                    }
                } else {
                    let pub_batch = vec![pub_obs; bsz];
                    let mask_batch = vec![legal_mask; bsz];
                    let rw_batch = vec![rules.rank_weights; bsz];
                    for _ in 0..args.infer_steps {
                        let outs = engine.forward_batch(
                            &pub_batch,
                            None,
                            &mask_batch,
                            &rw_batch,
                            InferenceGatingConfig::default(),
                        );
                        std::hint::black_box(outs[0].expected_utility);
                    }
                }
            }
            let nn_secs = t_nn.elapsed().as_secs_f64().max(1e-6);
            let total_nn_items = args.infer_steps.saturating_mul(bsz);

            println!(
                "State Machine : {} games ({} kyokus, {} decisions) in {:.3}s -> {:.1} games/sec ({:.0} decisions/sec)",
                args.games,
                total_kyokus,
                total_decisions,
                sm_secs,
                (args.games as f64) / sm_secs,
                (total_decisions as f64) / sm_secs,
            );
            println!(
                "Neural Engine : {} batches x B={} ({} decisions) in {:.3}s -> {:.1} decisions/sec ({:.3} ms/batch)",
                args.infer_steps,
                bsz,
                total_nn_items,
                nn_secs,
                (total_nn_items as f64) / nn_secs,
                (nn_secs * 1_000.0) / (args.infer_steps.max(1) as f64),
            );
            Ok(())

}

fn run_primitive_microbenchmarks(rules: RulesetConfig) {
    // 0. Cold-start Base-5 table initialization (`OnceLock`, measured before any shanten/game call).
    let t_tbl = Instant::now();
    let tbl_ref = std::hint::black_box(janri_shanten::tables::tables());
    let tbl_ms = t_tbl.elapsed().as_secs_f64() * 1_000.0;
    std::hint::black_box(tbl_ref.suit.len());

    // Collect 512 realistic mid-game `(KyokuState, active_seat)` snapshots + `(counts, num_melds)` hands
    // while simultaneously measuring single-core `legal_actions + apply_action` across 400 Hanchan games.
    let mut snapshots = Vec::with_capacity(512);
    let mut hand_samples: Vec<([u8; 34], usize)> = Vec::with_capacity(512);
    let mut xorshift = 0x9E37_79B9_7F4A_7C15_u64;
    let next_u64 = |st: &mut u64| -> u64 {
        let mut x = *st;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *st = x;
        x
    };

    let p_u8 = rules.active_players() as u8;
    for g_idx in 0..24_u64 {
        let mut game = GameState::new(rules, 0xCAFE_0000 + g_idx);
        let mut step_idx = 0usize;
        while !game.is_game_over && snapshots.len() < 512 {
            while game.kyoku.phase != DecisionPhase::Finished && snapshots.len() < 512 {
                for seat in 0..p_u8 {
                    let m = game.kyoku.legal_actions(seat);
                    if !m.is_empty() {
                        step_idx += 1;
                        if step_idx.is_multiple_of(23) {
                            let p = &game.kyoku.players[seat as usize];
                            hand_samples.push((p.hand.counts, p.melds.len()));
                            snapshots.push((game.kyoku.clone(), seat));
                        }
                        let chosen = if m.is_forced() {
                            m.first_action().unwrap()
                        } else {
                            let pick = (next_u64(&mut xorshift) as usize) % (m.count() as usize);
                            m.iter().nth(pick).unwrap()
                        };
                        game.kyoku.apply_action(seat, chosen);
                        break;
                    }
                }
            }
            game.advance_after_kyoku();
        }
    }

    // 1. `compute_shanten_for_players(&counts, num_melds, num_players)`
    let shanten_iters = 2_000_000usize;
    let mut shanten_sink = 0i64;
    let t_sh = Instant::now();
    for i in 0..shanten_iters {
        let sample = &hand_samples[i % hand_samples.len()];
        let s = compute_shanten_for_players(
            std::hint::black_box(&sample.0),
            std::hint::black_box(sample.1),
            rules.num_players,
        );
        shanten_sink += i64::from(std::hint::black_box(s));
    }
    let shanten_ns = t_sh.elapsed().as_secs_f64() * 1e9 / (shanten_iters as f64);
    std::hint::black_box(shanten_sink);

    // 2. `compute_shanten_and_ukeire_for_players(&counts, num_melds, num_players)`
    let ukeire_iters = 1_000_000usize;
    let mut ukeire_sink = 0u64;
    let t_uk = Instant::now();
    for i in 0..ukeire_iters {
        let sample = &hand_samples[i % hand_samples.len()];
        let res = compute_shanten_and_ukeire_for_players(
            std::hint::black_box(&sample.0),
            std::hint::black_box(sample.1),
            rules.num_players,
        );
        ukeire_sink ^= std::hint::black_box(res.ukeire_mask) ^ (res.shanten as u64);
    }
    let ukeire_ns = t_uk.elapsed().as_secs_f64() * 1e9 / (ukeire_iters as f64);
    std::hint::black_box(ukeire_sink);

    // 3. `score_agari` across 8 diverse winning hands (including multi-interpretation Takane-dori,
    //    open melds, Chinitsu, Ryanpeikou vs Chiitoitsu, and Kokushi Musou).
    let h_pinfu = HandCounts::from_tenhou_str("233445m345p678s55p").unwrap();
    let h_ryanpeikou = HandCounts::from_tenhou_str("223344m556677p88s").unwrap();
    let h_toitoi = HandCounts::from_tenhou_str("222m444s77p").unwrap();
    let m_toitoi = [
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(14),
            aka_count: 0,
            from_who: Some(1),
            called_tile: Some(Tile34(14)),
            called_is_aka: false,
        },
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(16),
            aka_count: 0,
            from_who: Some(2),
            called_tile: Some(Tile34(16)),
            called_is_aka: false,
        },
    ];
    let h_chinitsu = HandCounts::from_tenhou_str("11123455678999m").unwrap();
    let h_honitsu = HandCounts::from_tenhou_str("234678s55z").unwrap();
    let m_honitsu = [
        MeldInfo {
            kind: MeldKind::Pon,
            base_tile: Tile34(33),
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(33)),
            called_is_aka: false,
        },
        MeldInfo {
            kind: MeldKind::Chi,
            base_tile: Tile34(24),
            aka_count: 0,
            from_who: Some(3),
            called_tile: Some(Tile34(24)),
            called_is_aka: false,
        },
    ];
    let h_chiitoi = HandCounts::from_tenhou_str("1199m2288p3377s66z").unwrap();
    let h_kokushi = HandCounts::from_tenhou_str("19m19p19s12345677z").unwrap();
    let h_sanshoku = HandCounts::from_tenhou_str("234m234p234s777p33z").unwrap();
    let dora_ind = [Tile34(1)];
    let ura_ind = [Tile34(13)];
    let empty_melds: [MeldInfo; 0] = [];
    let scoring_rules = ScoringRules::tenhou();

    let agari_cases = [
        AgariContext {
            closed_counts: &h_pinfu.counts,
            melds: &empty_melds,
            win_tile: Tile34(2),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: true,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 1,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_ryanpeikou.counts,
            melds: &empty_melds,
            win_tile: Tile34(25),
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 2,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_toitoi.counts,
            melds: &m_toitoi,
            win_tile: Tile34(1),
            is_tsumo: false,
            seat_wind: 2,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_chinitsu.counts,
            melds: &empty_melds,
            win_tile: Tile34(4),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 1,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 1,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_honitsu.counts,
            melds: &m_honitsu,
            win_tile: Tile34(31),
            is_tsumo: false,
            seat_wind: 1,
            round_wind: 1,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_chiitoi.counts,
            melds: &empty_melds,
            win_tile: Tile34(32),
            is_tsumo: true,
            seat_wind: 3,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_kokushi.counts,
            melds: &empty_melds,
            win_tile: Tile34(0),
            is_tsumo: true,
            seat_wind: 0,
            round_wind: 0,
            is_riichi: false,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &[],
            rules: scoring_rules,
        },
        AgariContext {
            closed_counts: &h_sanshoku.counts,
            melds: &empty_melds,
            win_tile: Tile34(29),
            is_tsumo: false,
            seat_wind: 2,
            round_wind: 0,
            is_riichi: true,
            is_double_riichi: false,
            is_ippatsu: false,
            is_rinshan: false,
            is_chankan: false,
            is_haitei: false,
            is_houtei: false,
            is_tenhou: false,
            is_chiihou: false,
            total_aka_count: 0,
            kita_count: 0,
            dora_indicators: &dora_ind,
            ura_dora_indicators: &ura_ind,
            rules: scoring_rules,
        },
    ];
    for (idx, ctx) in agari_cases.iter().enumerate() {
        assert!(
            score_agari(ctx).is_some(),
            "benchmark agari fixture {idx} must be a valid winning hand"
        );
    }

    let agari_iters = 500_000usize;
    let mut agari_sink = 0i64;
    let t_ag = Instant::now();
    for i in 0..agari_iters {
        let ctx = std::hint::black_box(&agari_cases[i & 7]);
        if let Some(sc) = score_agari(ctx) {
            agari_sink += i64::from(std::hint::black_box(sc.hand_points));
        }
    }
    let agari_ns = t_ag.elapsed().as_secs_f64() * 1e9 / (agari_iters as f64);
    std::hint::black_box(agari_sink);

    // 4. Single-core `KyokuState::legal_actions + apply_action` across 400 sequential Hanchan games.
    let single_core_games = 400u64;
    let mut single_core_decisions = 0usize;
    let t_step = Instant::now();
    for g_idx in 0..single_core_games {
        let mut game = GameState::new(rules, 0xABCD_0000 + g_idx);
        while !game.is_game_over {
            while game.kyoku.phase != DecisionPhase::Finished {
                for seat in 0..p_u8 {
                    let m = game.kyoku.legal_actions(seat);
                    if !m.is_empty() {
                        single_core_decisions += 1;
                        let chosen = if m.is_forced() {
                            m.first_action().unwrap()
                        } else {
                            let pick = (next_u64(&mut xorshift) as usize) % (m.count() as usize);
                            m.iter().nth(pick).unwrap()
                        };
                        game.kyoku.apply_action(seat, chosen);
                        break;
                    }
                }
            }
            game.advance_after_kyoku();
        }
    }
    let step_ns = t_step.elapsed().as_secs_f64() * 1e9 / (single_core_decisions.max(1) as f64);

    // 5. `encode_public_obs_into` (`[96, 34] + [64]`)
    let pub_iters = 200_000usize;
    let mut pub_sp = [0.0f32; PUBLIC_SPATIAL_FLOATS];
    let mut pub_gl = [0.0f32; PUBLIC_GLOBAL_DIM];
    let mut obs_sink = 0.0f32;
    let t_pub = Instant::now();
    for i in 0..pub_iters {
        let snap = &snapshots[i % snapshots.len()];
        encode_public_obs_into(
            std::hint::black_box(&snap.0),
            std::hint::black_box(snap.1),
            &mut pub_sp,
            &mut pub_gl,
        );
        obs_sink += std::hint::black_box(pub_sp[0] + pub_gl[0]);
    }
    let pub_us = t_pub.elapsed().as_secs_f64() * 1e6 / (pub_iters as f64);

    // 6. `encode_oracle_obs_into` (`[24, 34] + [24]`)
    let ora_iters = 400_000usize;
    let mut ora_sp = [0.0f32; ORACLE_SPATIAL_FLOATS];
    let mut ora_gl = [0.0f32; ORACLE_GLOBAL_DIM];
    let t_ora = Instant::now();
    for i in 0..ora_iters {
        let snap = &snapshots[i % snapshots.len()];
        let view = OracleHandsView::from_kyoku(
            std::hint::black_box(&snap.0),
            std::hint::black_box(snap.1),
        );
        encode_oracle_obs_into(view, &mut ora_sp, &mut ora_gl);
        obs_sink += std::hint::black_box(ora_sp[0] + ora_gl[0]);
    }
    let ora_us = t_ora.elapsed().as_secs_f64() * 1e6 / (ora_iters as f64);
    std::hint::black_box(obs_sink);

    println!("=== Single-Core Primitive Microbenchmarks ===");
    println!("init_tables (OnceLock)      : {tbl_ms:.2} ms (one-time startup)");
    println!("compute_shanten             : {shanten_ns:.1} ns/call");
    println!("compute_shanten_and_ukeire  : {ukeire_ns:.1} ns/call");
    println!("score_agari (Takane-dori)   : {agari_ns:.1} ns/call");
    println!(
        "legal_actions + apply_action: {step_ns:.1} ns/decision ({single_core_decisions} decisions)"
    );
    println!("encode_public_obs_into      : {pub_us:.3} us/call");
    println!("encode_oracle_obs_into      : {ora_us:.3} us/call");
    println!("=== System Throughput Benchmarks ===");
}

