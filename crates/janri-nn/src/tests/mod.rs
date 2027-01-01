#![allow(clippy::needless_range_loop)]

pub(super) use super::*;
#[cfg(feature = "libtorch")]
pub(super) use janri_core::V2TableStepper;
pub(super) use janri_core::{
    Action, DecisionPhase, DiscardRecord, GameState, KyokuState, NUM_ACTIONS, NUM_V2_ACTIONS,
    PlayerState, PublicEventKind, RulesetConfig, Wall, permute_v2_action_array,
};
#[cfg(feature = "libtorch")]
pub(super) use janri_obs::{
    V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS,
};
pub(super) use janri_obs::{
    V2OracleHandsView, V2OracleObs, encode_table_obs, permute_action_logits, permute_tile34,
    permute_v2_oracle_obs_s3,
};
pub(super) use janri_shanten::{HandCounts, Tile34};

pub(super) fn table_obs_of(ks: &KyokuState, hero_seat: u8) -> [f32; TABLE_OBS_DIM] {
    encode_table_obs(
        &ks.rules,
        ks.round_wind,
        ks.kyoku_idx,
        ks.honba,
        ks.start_kyotaku,
        ks.start_scores,
        hero_seat,
    )
}

pub(super) fn permute_kyoku_state_s3(src: &KyokuState, perm: [usize; 3]) -> KyokuState {
    let map_tile = |t: Tile34| Tile34(permute_tile34(t.index(), perm) as u8);
    let map_hand = |h: &HandCounts| {
        let mut counts = [0u8; 34];
        for t in 0..34 {
            counts[permute_tile34(t, perm)] = h.counts[t];
        }
        let mut aka = [false; 3];
        for s in 0..3 {
            aka[perm[s]] = h.aka[s];
        }
        HandCounts { counts, aka }
    };

    let mut dst = src.clone();
    dst.dora_indicators = src.dora_indicators.iter().copied().map(map_tile).collect();
    let mut new_ind_aka = 0u8;
    for s in 0..3 {
        if (src.dora_indicator_aka_mask & (1u8 << s)) != 0 {
            new_ind_aka |= 1u8 << perm[s];
        }
    }
    dst.dora_indicator_aka_mask = new_ind_aka;

    let ev_n = (src.event_len as usize).min(src.events.len());
    for ev in &mut dst.events[..ev_n] {
        let t = ev.tile_idx();
        if t < 34 {
            let pt = permute_tile34(t, perm) as u32;
            ev.0 = (ev.0 & !(0x3F << 6)) | (pt << 6);
        }
    }

    let mut new_kuikae = 0u64;
    for t in 0..34 {
        if (src.kuikae_forbidden & (1u64 << t)) != 0 {
            new_kuikae |= 1u64 << permute_tile34(t, perm);
        }
    }
    dst.kuikae_forbidden = new_kuikae;

    for p in 0..4 {
        dst.players[p].hand = map_hand(&src.players[p].hand);
        dst.players[p].last_drawn = src.players[p]
            .last_drawn
            .map(|(t, is_aka)| (map_tile(t), is_aka));
        for m in &mut dst.players[p].melds {
            m.base_tile = map_tile(m.base_tile);
            m.called_tile = m.called_tile.map(map_tile);
        }
        for d in &mut dst.players[p].discards {
            d.tile = map_tile(d.tile);
        }
        let mut new_disc_mask = 0u64;
        for t in 0..34 {
            let pt = permute_tile34(t, perm);
            if (src.players[p].furiten.discarded_mask & (1u64 << t)) != 0 {
                new_disc_mask |= 1u64 << pt;
            }
        }
        dst.players[p].furiten.discarded_mask = new_disc_mask;
    }
    dst.phase = match src.phase {
        DecisionPhase::SelfTurn { actor } => DecisionPhase::SelfTurn { actor },
        DecisionPhase::MeldDiscard { actor } => DecisionPhase::MeldDiscard { actor },
        DecisionPhase::ReachDiscard { actor } => DecisionPhase::ReachDiscard { actor },
        DecisionPhase::KanSelect { actor } => DecisionPhase::KanSelect { actor },
        DecisionPhase::Claim {
            discarder,
            tile,
            is_aka,
            is_kakan,
            is_ankan,
            is_kita,
        } => DecisionPhase::Claim {
            discarder,
            tile: map_tile(tile),
            is_aka,
            is_kakan,
            is_ankan,
            is_kita,
        },
        DecisionPhase::Finished => DecisionPhase::Finished,
    };
    dst
}

mod sanma;
mod v1;
mod v2_backend_parity;
mod v2_equivariance;
mod v2_params_and_dtype;
mod v2_ring_pool;

pub(super) fn make_nonzero_v2_test_weights(seed: u64) -> JanriWeights {
    let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), seed);
    for name in [
        "ftt.blocks.0.cond_gb.weight",
        "ftt.blocks.1.cond_gb.weight",
        "ftt.blocks.0.pre_spatial.rel_bias",
        "ftt.blocks.0.post_spatial.rel_bias",
        "ftt.blocks.1.pre_spatial.rel_bias",
        "ftt.output_cond_gb.weight",
        "ftt.pub_value.fc2.weight",
        "ftt.table_value.fc3.weight",
        "ftt.q_oracle.blocks.0.cond_gb.weight",
        "ftt.q_oracle.blocks.1.cond_gb.weight",
        "ftt.q_oracle.blocks.0.spatial.rel_bias",
        "ftt.q_oracle.blocks.1.spatial.rel_bias",
        "ftt.q_oracle.out_cond_gb.weight",
        "ftt.q_oracle.v_fc2.weight",
        "ftt.q_oracle.a_tile.weight",
        "ftt.q_oracle.a_tile.bias",
        "ftt.q_oracle.a_global.weight",
        "ftt.q_oracle.a_global.bias",
    ] {
        let pt = w.get_mut(name).unwrap();
        for (k, v) in pt.data.iter_mut().enumerate() {
            *v = ((k as f32 + 1.0) * 0.071).sin() * 0.18;
        }
    }
    w
}

#[cfg(feature = "libtorch")]
pub(super) fn flatten_v2_obs(obs: &V2EntityObs) -> (Vec<i16>, Vec<f32>) {
    let mut cells_i16 = Vec::with_capacity(V2_NUM_ENTITIES * V2_MAX_SLOTS);
    let mut cont_f32 = Vec::with_capacity(V2_NUM_ENTITIES * V2_CONT_DIM);
    for ent in 0..V2_NUM_ENTITIES {
        cells_i16.extend_from_slice(&obs.cells[ent]);
        cont_f32.extend_from_slice(&obs.cont[ent]);
    }
    (cells_i16, cont_f32)
}

#[cfg(feature = "libtorch")]
pub(super) fn pack_single_frame_eval_mb(
    obs: &V2EntityObs,
    ora: &V2OracleObs,
    mask: janri_core::V2LegalMask,
    alpha: f32,
) -> V2SeqEvalMicroBatch {
    let (cells_i16, cont_f32) = flatten_v2_obs(obs);
    V2SeqEvalMicroBatch {
        batch_seqs: 1,
        max_seq_len: 1,
        seq_lens: vec![1],
        cells_i16,
        cont_f32,
        alphas_f32: vec![alpha],
        cond6_f32: vec![0.0; 6],
        reward_proj5_f32: Vec::new(),
        legal_masks_u64: mask.0.to_vec(),
        executed_actions: vec![mask.first_action().unwrap().index() as i64],
        ora_sp: ora.spatial.to_vec(),
        ora_gl: ora.global.to_vec(),
    }
}

#[cfg(feature = "libtorch")]
pub(super) fn pack_single_frame_train_mb(
    obs: &V2EntityObs,
    ora: &V2OracleObs,
    mask: janri_core::V2LegalMask,
    act: janri_core::V2Action,
    cond6: Vec<f32>,
    terminal_v5: Vec<f32>,
    alpha: f32,
) -> V2SeqTrainMicroBatch {
    let (cells_i16, cont_f32) = flatten_v2_obs(obs);
    V2SeqTrainMicroBatch {
        batch_seqs: 1,
        max_seq_len: 1,
        seq_lens: vec![1],
        cells_i16,
        cont_f32,
        alphas_f32: vec![alpha],
        cond6_f32: cond6.clone(),
        table_batch_size: 1,
        table_obs_f32: vec![0.0; TABLE_OBS_DIM],
        table_cond6_f32: cond6,
        terminal_v5,
        ora_sp: ora.spatial.to_vec(),
        ora_gl: ora.global.to_vec(),
        legal_masks_u64: mask.0.to_vec(),
        executed_actions: vec![act.index() as i64],
        valid_frame_mask: vec![1.0],
        actor_active_mask: vec![1.0],
        old_log_probs: vec![0.0],
        old_probs: Vec::new(),
        tilde_q_adv684: Vec::new(),
        tilde_residuals: Vec::new(),
        beh_corrs: Vec::new(),
        target_g20: vec![0.0; 20],
        aux_wait_targets: vec![0.0; 3 * 34],
        aux_own_targets: vec![0.0; 3 * 34],
        aux_danger_targets: vec![0.0; 3 * 34],
        ending_targets: vec![0],
    }
}
