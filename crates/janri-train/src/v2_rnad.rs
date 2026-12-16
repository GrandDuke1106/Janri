//! `Janri v2` Zero-Human Multi-Ruleset Regularized Nash Dynamics (`R-NaD`)
//! and Non-Spoiler Wall-Free Dual-Head Critic (`V_mix = (1 - α) V_public + α V_oracle`).

use crate::checkpoint::{
    fallback_t0_weights_from_checkpoint, prune_premature_tail_checkpoints,
    restore_league_from_checkpoint_on_device, save_rl_checkpoint, try_load_rl_checkpoint,
};
use crate::optim::RlCooldownSchedule;
use crate::shard::{recenter_zero_sum_v_dp, save_safetensors_atomic};
use crate::telemetry::{
    TelemetryLogger, TelemetryRecord, estimate_tenhou_phoenix_stable_dan, resolve_telemetry_dir,
};
use anyhow::{Result, bail};
use crossbeam_channel::bounded;
use janri_arena::{
    BatchClient, BatchInferenceQueue, DuplicateConfig, OpponentLeague, PlayerEpisode,
    RulesetMixConfig, SeatAssignmentConfig, SelfPlayConfig, StepRecord, WorkerCoordinator,
    WorkerCoordinatorConfig, evaluate_duplicate_4seat_distributed, run_self_play_games_distributed,
};
use janri_core::{DecisionPhase, GameState, NUM_ACTIONS, RulesetConfig};
use janri_nn::{
    InferenceEngine, InferenceGatingConfig, JanriWeights, ModelConfig, ModelGeneration,
    OptimGroupConfig, PureCpuEngine, RlBatch, RlSampleView, RlStepMetrics, SafetensorsDtype,
    TrainEngine,
};
use janri_obs::{HandsOnlyOracleObs, OracleHandsView, PublicObs};
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

const fn default_f32_dtype() -> SafetensorsDtype {
    SafetensorsDtype::F32
}

const fn default_magnet_eval_wall_sets() -> usize {
    128
}

const fn default_examiner_floor_prob() -> f64 {
    0.35
}

const fn default_active_league_cohort() -> usize {
    4
}

const fn default_checkpoint_interval() -> usize {
    10
}

const fn default_tail_save_interval() -> usize {
    25
}

const fn default_max_tail_checkpoints() -> usize {
    24
}

const fn default_entropy_floor() -> f32 {
    0.26
}

const fn default_entropy_coef_max() -> f32 {
    0.015
}

const fn default_exploiter_cond_prob() -> f32 {
    0.0
}

const fn default_kyoku_bootstrap_mix() -> f32 {
    0.70
}

const fn default_v2_side_lr_mult() -> f64 {
    3.5
}

const fn default_eval_wall_sets() -> usize {
    64
}

const fn default_warmup_critic_epochs() -> usize {
    3
}

const fn default_examiner_retire_epochs() -> Option<usize> {
    Some(120)
}

const fn default_worker_sync_every() -> usize {
    1
}

const fn default_true() -> bool {
    true
}

#[inline]
fn dot4(w: [f32; 4], v: [f32; 4]) -> f32 {
    w[0] * v[0] + w[1] * v[1] + w[2] * v[2] + w[3] * v[3]
}

/// Zero-copy per-decision GAE metadata indexing directly into `episodes[ep_idx].steps[step_idx]`
/// (`44` bytes/step = `~20 MiB` for `480,000` steps, completely eliminating `10.2 GiB` of
/// `StepRecord` buffer duplication and WSL2 swap thrashing during `1,024`-game rollouts!).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StepGaeMeta {
    pub ep_idx: u32,
    pub step_idx: u32,
    pub is_forced: bool,
    pub rms_w: f32,
    pub advantage: f32,
    pub raw_advantage: f32,
    pub target_v_dp: [f32; 4],
    pub kyoku_step_weight: f32,
}

/// Compute per-step inverse kyoku step-count weights `1.0 / K` across an episode so every
/// `(game, seat, kyoku_seq)` receives equal `1.0` total supervision weight in `TableValueHead`
/// and `HL-Gauss`, eliminating post-Riichi skipped-forced-turn survivor bias.
pub(crate) fn compute_kyoku_step_weights(steps: &[StepRecord]) -> Vec<f32> {
    let n = steps.len();
    let mut weights = vec![1.0f32; n];
    let mut i = 0usize;
    while i < n {
        let kseq = steps[i].kyoku_seq;
        let mut j = i + 1;
        while j < n && steps[j].kyoku_seq == kseq {
            j += 1;
        }
        let mut weighted_sum = 0.0f32;
        for s in &steps[i..j] {
            weighted_sum += if s.is_forced { 0.25 } else { 1.0 };
        }
        let inv = if weighted_sum > 1e-6 {
            1.0 / weighted_sum
        } else {
            1.0
        };
        for w_slot in &mut weights[i..j] {
            *w_slot = inv;
        }
        i = j;
    }
    weights
}

/// Normalize advantages (`mean = 0, std = 1`) strictly across active (`!is_forced`) decisions,
/// zeroing forced-step advantages (`is_forced == true`) while preserving physical `raw_advantage` for `AdvHead`
/// (used by `Janri v1` single-ruleset KL-PPO).
pub(crate) fn normalize_active_advantages(metas: &mut [StepGaeMeta]) {
    let mut count = 0usize;
    let mut sum = 0.0f64;
    for m in metas.iter() {
        if !m.is_forced {
            sum += m.advantage as f64;
            count += 1;
        }
    }
    if count < 2 {
        for m in metas.iter_mut() {
            if m.is_forced {
                m.advantage = 0.0;
                m.raw_advantage = 0.0;
            }
        }
        return;
    }
    let mean = sum / (count as f64);
    let mut var_sum = 0.0f64;
    for m in metas.iter() {
        if !m.is_forced {
            let d = (m.advantage as f64) - mean;
            var_sum += d * d;
        }
    }
    let std = (var_sum / (count as f64)).sqrt();
    let inv_std = if std > 1e-6 { 1.0 / (std + 1e-8) } else { 1.0 };

    for m in metas.iter_mut() {
        if m.is_forced {
            m.advantage = 0.0;
            m.raw_advantage = 0.0;
        } else {
            m.advantage = (((m.advantage as f64) - mean) * inv_std) as f32;
        }
    }
}

/// Deterministic physical-scale cross-ruleset advantage alignment for `Janri v2` `R-NaD`:
/// divides each active sample's physical advantage by its ruleset constant `rms(w) = sqrt(0.25 * sum_r w_r^2)`
/// (`1.8708` Tenhou, `1.7731` Mahjong Soul, `1.8028` M-League, `1.1180` OpenSkill) and subtracts ONLY
/// the active-batch mean (never dividing by dynamic residual `std`!).
///
/// Preserves true `ΔQ -> 0` gradient decay at the `R-NaD` Nash fixed point while guaranteeing that a
/// single `--eta-rnad` exerts identical physical regularization across all rulesets.
pub(crate) fn align_rnad_advantages_by_rms_w(metas: &mut [StepGaeMeta]) {
    let mut count = 0usize;
    let mut sum = 0.0f64;
    for m in metas.iter_mut() {
        if m.is_forced {
            m.advantage = 0.0;
            m.raw_advantage = 0.0;
        } else {
            let rms_w = m.rms_w.max(0.25);
            m.advantage /= rms_w;
            sum += m.advantage as f64;
            count += 1;
        }
    }
    if count >= 2 {
        let mean = (sum / (count as f64)) as f32;
        for m in metas.iter_mut() {
            if !m.is_forced {
                m.advantage -= mean;
            }
        }
    }
}

/// Exact Unbiased Micro-Step-Invariant Dual-Head Critic GAE estimator:
/// - Evaluates $V_{\text{mix}}(s_t) = (1 - \alpha) \langle w, v_{\text{pub}, t} \rangle + \alpha \langle w, v_{\text{ora}, t} \rangle$.
/// - Computes pure outcome TD($\lambda$) advantages aligned 1:1 with the pure-outcome Dual-Head Critic
///   (with zero cross-step backward `r_reg` accumulation so two-step `Chi/Pon/Reach` actions never suffer
///   double KL penalties, while local per-state analytical $\eta \cdot D_{\text{KL}}(\pi_\theta \| \pi_{\text{magnet}})$
///   anchors all non-forced states `kl_active_mask = !is_forced` inside `train_rl_step`).
/// - Sets $\gamma_t = 1.0, \lambda_t = 1.0$ whenever `step[t + 1].is_micro_followup || step[t + 1].is_forced`,
///   so intra-turn micro-states and forced post-riichi tsumogiri steps telescope cleanly without artificial decay.
/// - Returns `(advantages, target_v_dps)` where every `target_v_dps[t]` is an exact zero-sum 4-rank TD($\lambda$) target (`sum == 0.0`).
pub fn compute_rnad_gae_episode(
    ep: &PlayerEpisode,
    gamma: f32,
    gae_lambda: f32,
    oracle_alpha: f32,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    compute_rnad_gae_episode_v2(ep, gamma, gae_lambda, oracle_alpha, false)
}

/// Extended `Janri v2` Dual-Head + Cross-Kyoku `TableValueHead` Truncated GAE estimator:
/// - When `use_table_bootstrap == true` (enabled after `warmup_critic_epochs` so `V_table` is calibrated),
///   any cross-kyoku shuffle boundary (`ep.steps[t].kyoku_seq != ep.steps[t + 1].kyoku_seq`) truncates
///   backward TD($\lambda$) propagation at `post_kyoku_table_v_dp` ($V_{\text{table}}(s_{\text{table}, j+1}, \Delta w)$),
///   completely eliminating future deal-luck variance across subsequent hands $j+1 \dots J$!
/// - Within each kyoku, preserves exact micro-step invariance ($\gamma_t = 1, \lambda_t = 1$ across
///   `is_micro_followup || is_forced`) and zero-sum 4-rank `target_v_dps`.
pub fn compute_rnad_gae_episode_v2(
    ep: &PlayerEpisode,
    gamma: f32,
    gae_lambda: f32,
    oracle_alpha: f32,
    use_table_bootstrap: bool,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    compute_rnad_gae_episode_v2_with_mix(
        ep,
        gamma,
        gae_lambda,
        oracle_alpha,
        if use_table_bootstrap { 1.0 } else { 0.0 },
    )
}

/// Soft cross-kyoku `TableValueHead` GAE estimator (`kyoku_bootstrap_mix` in `[0.0, 1.0]`):
/// - `0.0`: exact full-Hanchan TD($\lambda$) without cross-kyoku truncation;
/// - `1.0`: hard cross-kyoku truncation at 4-seat doubly-zero-sum centered `post_kyoku_table_v_dp`;
/// - `0.70` (default): `70%` centered `V_table(s_{j+1})` + `30%` true downstream TD($\lambda$) return,
///   cutting future deal-shuffle variance by `91%` (`0.30^2 = 0.09`) while retaining `30%` true outcome anchor.
pub fn compute_rnad_gae_episode_v2_with_mix(
    ep: &PlayerEpisode,
    gamma: f32,
    gae_lambda: f32,
    oracle_alpha: f32,
    kyoku_bootstrap_mix: f32,
) -> (Vec<f32>, Vec<[f32; 4]>) {
    let t_len = ep.steps.len();
    if t_len == 0 {
        return (Vec::new(), Vec::new());
    }

    let mix = kyoku_bootstrap_mix.clamp(0.0, 1.0);
    let w = ep.rank_weights.0;
    let alpha = oracle_alpha.clamp(0.0, 1.0);
    let one_minus_alpha = 1.0 - alpha;

    let mut v_mix = Vec::with_capacity(t_len);
    let mut v4_mix = Vec::with_capacity(t_len);

    for step in &ep.steps {
        let v_pub = dot4(w, step.v_public_pred);
        let ora_vec = step.v_oracle_pred.unwrap_or(step.v_public_pred);
        let v_ora = dot4(w, ora_vec);
        v_mix.push(one_minus_alpha * v_pub + alpha * v_ora);
        v4_mix.push([
            one_minus_alpha * step.v_public_pred[0] + alpha * ora_vec[0],
            one_minus_alpha * step.v_public_pred[1] + alpha * ora_vec[1],
            one_minus_alpha * step.v_public_pred[2] + alpha * ora_vec[2],
            one_minus_alpha * step.v_public_pred[3] + alpha * ora_vec[3],
        ]);
    }

    let mut advantages = vec![0.0f32; t_len];
    let mut target_v_dps = vec![[0.0f32; 4]; t_len];
    let mut gae = 0.0f32;
    let mut gae4 = [0.0f32; 4];

    for t in (0..t_len).rev() {
        if t == t_len - 1 {
            if mix > 0.0
                && let Some(tv) = ep.steps[t].post_kyoku_table_v_dp
            {
                let blended_u = mix * dot4(w, tv) + (1.0 - mix) * ep.final_utility;
                gae = blended_u - v_mix[t];
                for r in 0..4 {
                    let blended_4 = mix * tv[r] + (1.0 - mix) * ep.steps[t].terminal_v_dp[r];
                    gae4[r] = blended_4 - v4_mix[t][r];
                }
            } else {
                let delta_t = ep.final_utility - v_mix[t];
                gae = delta_t;
                for r in 0..4 {
                    gae4[r] = ep.steps[t].terminal_v_dp[r] - v4_mix[t][r];
                }
            }
        } else {
            let no_discount = ep.steps[t + 1].is_micro_followup || ep.steps[t + 1].is_forced;
            let gamma_t = if no_discount { 1.0 } else { gamma };
            let lambda_t = if no_discount { 1.0 } else { gae_lambda };

            if mix > 0.0
                && ep.steps[t].kyoku_seq != ep.steps[t + 1].kyoku_seq
                && let Some(tv) = ep.steps[t].post_kyoku_table_v_dp
            {
                let downstream_u = gamma_t * (v_mix[t + 1] + lambda_t * gae);
                let blended_u = mix * dot4(w, tv) + (1.0 - mix) * downstream_u;
                gae = blended_u - v_mix[t];
                for r in 0..4 {
                    let downstream_4 = gamma_t * (v4_mix[t + 1][r] + lambda_t * gae4[r]);
                    let blended_4 = mix * tv[r] + (1.0 - mix) * downstream_4;
                    gae4[r] = blended_4 - v4_mix[t][r];
                }
            } else {
                let delta_t = gamma_t * v_mix[t + 1] - v_mix[t];
                gae = delta_t + gamma_t * lambda_t * gae;

                for r in 0..4 {
                    let d4 = gamma_t * v4_mix[t + 1][r] - v4_mix[t][r];
                    gae4[r] = d4 + gamma_t * lambda_t * gae4[r];
                }
            }
        }

        advantages[t] = gae;
        let raw_tv = [
            v4_mix[t][0] + gae4[0],
            v4_mix[t][1] + gae4[1],
            v4_mix[t][2] + gae4[2],
            v4_mix[t][3] + gae4[3],
        ];
        target_v_dps[t] = recenter_zero_sum_v_dp(raw_tv);
    }

    (advantages, target_v_dps)
}

fn parse_tail_epoch_number(path: &std::path::Path, fallback: usize) -> usize {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
        return fallback;
    };
    stem.rsplit('_')
        .next()
        .and_then(|tok| tok.parse::<usize>().ok())
        .unwrap_or(fallback)
}

/// Cap on-disk `tail_epoch_*.safetensors` snapshots to `max_keep` (`0` = unlimited) via minimum-span
/// interior thinning, always preserving the first and latest tail checkpoints across long unattended runs.
pub(crate) fn cap_saved_tail_checkpoints(saved: &mut Vec<PathBuf>, max_keep: usize) {
    if max_keep == 0 || saved.len() <= max_keep {
        return;
    }
    if max_keep == 1 {
        while saved.len() > 1 {
            let removed = saved.remove(0);
            let _ = std::fs::remove_file(removed);
        }
        return;
    }
    while saved.len() > max_keep {
        let mut best_idx = 1usize;
        let mut best_span = usize::MAX;
        for i in 1..(saved.len() - 1) {
            let prev_ep = parse_tail_epoch_number(&saved[i - 1], i - 1);
            let next_ep = parse_tail_epoch_number(&saved[i + 1], i + 1);
            let span = next_ep.saturating_sub(prev_ep);
            if span < best_span {
                best_span = span;
                best_idx = i;
            }
        }
        let evicted = saved.remove(best_idx);
        let _ = std::fs::remove_file(evicted);
    }
}

/// Fast 4-seat symmetric duplicate non-regression gate (`mean_utility >= -1e-4`) before promoting `EMA`
/// as the new rolling Nash regularization magnet (`pi_magnet`).
pub fn check_magnet_non_regression(
    cand_weights: &JanriWeights,
    magnet_client: &BatchClient,
    num_wall_sets: usize,
    seed: u64,
    use_cuda: bool,
    use_bf16: bool,
) -> Result<bool> {
    let (passed, _) = check_magnet_non_regression_on_ruleset(
        cand_weights,
        magnet_client,
        RulesetConfig::riichi_dev_openskill(),
        num_wall_sets,
        seed,
        use_cuda,
        0,
        use_bf16,
        None,
    )?;
    Ok(passed)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn check_magnet_non_regression_on_ruleset(
    cand_weights: &JanriWeights,
    magnet_client: &BatchClient,
    ruleset: RulesetConfig,
    num_wall_sets: usize,
    seed: u64,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(bool, f64)> {
    if num_wall_sets == 0 {
        return Ok((true, 0.0));
    }
    let stripped = if cand_weights.config.has_oracle_critic {
        cand_weights.strip_oracle_critic()
    } else {
        cand_weights.clone()
    };
    let cand_eng = Arc::new(InferenceEngine::from_weights_on_device(
        stripped,
        use_cuda,
        cuda_device,
        use_bf16,
    )?);
    let max_b = (num_wall_sets * 4).clamp(4, if use_cuda { 256 } else { 128 });
    let _cand_q = (use_cuda || num_wall_sets > 2)
        .then(|| BatchInferenceQueue::new(Arc::clone(&cand_eng), max_b, 250));
    let cand_client = match &_cand_q {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&cand_eng)),
    };

    let dup_cfg = DuplicateConfig {
        num_wall_sets,
        ruleset,
        base_seed: seed,
        gating: InferenceGatingConfig::default(),
        ..DuplicateConfig::default()
    };
    let rep =
        evaluate_duplicate_4seat_distributed(&cand_client, magnet_client, &dup_cfg, coordinator);
    let u_est = if num_wall_sets >= 8 {
        rep.aivat_utility
    } else {
        rep.mean_utility
    };
    Ok((u_est >= -1e-4, u_est))
}

/// Multi-ruleset 4-seat duplicate + `AIVAT` non-regression gate across all active rulesets in `mix`.
///
/// `wall_sets_per_ruleset` specifies the exact number of 4-seat duplicate wall clusters (`4 * N` games)
/// evaluated **per active ruleset** (e.g. `2500` = `10,000` duplicate games per ruleset).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_magnet_non_regression_multi(
    cand_weights: &JanriWeights,
    magnet_client: &BatchClient,
    mix: &RulesetMixConfig,
    wall_sets_per_ruleset: usize,
    seed: u64,
    use_cuda: bool,
    cuda_device: usize,
    use_bf16: bool,
    coordinator: Option<&WorkerCoordinator>,
) -> Result<(bool, f64)> {
    if wall_sets_per_ruleset == 0 {
        return Ok((true, 0.0));
    }
    let active_rules: Vec<(f32, RulesetConfig)> = [
        (mix.tenhou_prob, RulesetConfig::tenhou_hanchan()),
        (mix.tonpu_prob, RulesetConfig::tenhou_tonpu()),
        (mix.openskill_prob, RulesetConfig::riichi_dev_openskill()),
        (mix.majsoul_prob, RulesetConfig::mahjong_soul_hanchan()),
        (mix.m_league_prob, RulesetConfig::m_league()),
    ]
    .into_iter()
    .filter(|(p, _)| *p > 0.0)
    .collect();

    if active_rules.len() <= 1 {
        return check_magnet_non_regression_on_ruleset(
            cand_weights,
            magnet_client,
            mix.primary_ruleset(),
            wall_sets_per_ruleset,
            seed,
            use_cuda,
            cuda_device,
            use_bf16,
            coordinator,
        );
    }

    let stripped = if cand_weights.config.has_oracle_critic {
        cand_weights.strip_oracle_critic()
    } else {
        cand_weights.clone()
    };
    let cand_eng = Arc::new(InferenceEngine::from_weights_on_device(
        stripped,
        use_cuda,
        cuda_device,
        use_bf16,
    )?);
    let max_b = (wall_sets_per_ruleset * 4).clamp(4, if use_cuda { 256 } else { 128 });
    let _cand_q = (use_cuda || wall_sets_per_ruleset > 2)
        .then(|| BatchInferenceQueue::new(Arc::clone(&cand_eng), max_b, 250));
    let cand_client = match &_cand_q {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&cand_eng)),
    };

    let per_rs_sets = wall_sets_per_ruleset.max(1);
    let mut weighted_u = 0.0_f64;
    let mut w_sum = 0.0_f64;
    for (idx, (prob, rs)) in active_rules.into_iter().enumerate() {
        let dup_cfg = DuplicateConfig {
            num_wall_sets: per_rs_sets,
            ruleset: rs,
            base_seed: seed.wrapping_add((idx as u64).wrapping_mul(13_337)),
            gating: InferenceGatingConfig::default(),
            ..DuplicateConfig::default()
        };
        let rep = evaluate_duplicate_4seat_distributed(
            &cand_client,
            magnet_client,
            &dup_cfg,
            coordinator,
        );
        let u_est = if per_rs_sets >= 8 {
            rep.aivat_utility
        } else {
            rep.mean_utility
        };
        let w = prob as f64;
        weighted_u += w * u_est;
        w_sum += w;
    }
    let mean_u = if w_sum > 0.0 { weighted_u / w_sum } else { 0.0 };
    Ok((mean_u >= -1e-4, mean_u))
}

/// Configuration for `Janri v2` Zero-Human Multi-Ruleset `R-NaD` + Dual-Head Critic (`run_v2_rnad`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2RnadConfig {
    pub warm_start_path: Option<PathBuf>,
    pub model_config: ModelConfig,
    pub ruleset_mix: RulesetMixConfig,
    /// Strictly `0.0` by default — zero human CE supervision during `Janri v2` self-play!
    pub human_ce_weight: f32,
    pub games_per_epoch: usize,
    pub epochs: usize,
    pub ppo_epochs_per_rollout: usize,
    pub batch_size: usize,
    pub lr_top_backbone: f32,
    pub lr_policy: f32,
    pub lr_critic: f32,
    /// Decoupled LR multiplier (`3.5` default) applied to newly zero-initialized `v2.*` side-branches (`V2SideBranch`).
    #[serde(default = "default_v2_side_lr_mult")]
    pub v2_side_lr_mult: f64,
    pub llrd_decay: f64,
    pub wd_backbone: f64,
    pub wd_critic: f64,
    pub gamma: f32,
    pub gae_lambda: f32,
    pub clip_eps: f32,
    pub eta_rnad: f32,
    /// Minimum active-state policy Shannon entropy floor in nats (`0.26` default; `0.0` disables guard).
    #[serde(default = "default_entropy_floor")]
    pub entropy_floor: f32,
    /// Peak direct entropy bonus coefficient activated smoothly when policy entropy dips below `entropy_floor` (`0.015` default).
    #[serde(default = "default_entropy_coef_max")]
    pub entropy_coef_max: f32,
    pub oracle_alpha_start: f32,
    pub oracle_alpha_end: f32,
    /// Number of initial epochs freezing Actor (`Stem/Backbone/Pool/PolicyHead`) while warming up
    /// zero-initialized residual `V_oracle` (`3` by default when upgrading from `V1`, `0` when resuming unstripped `V2`).
    #[serde(default = "default_warmup_critic_epochs")]
    pub warmup_critic_epochs: usize,
    /// When `true` (default), `warmup_critic_epochs` runs automatically only if `OracleCritic` was newly initialized.
    #[serde(default = "default_true")]
    pub warmup_only_on_cold_oracle: bool,
    pub pfsp_self_play_prob: f32,
    pub pfsp_power: f64,
    pub min_learner_seats: usize,
    /// Optional fixed baseline examiner `.safetensors` (e.g. `janri_v1_offline.safetensors`) pinned
    /// into `OpponentLeague` to anchor standard human-like play and prevent cyclic self-play drift.
    #[serde(default)]
    pub examiner_weights_path: Option<PathBuf>,
    /// Minimum probability (`0.0..=1.0`) among non-learner opponent draws guaranteed for the baseline examiner
    /// (`0.0` disables floor; default `0.35`).
    #[serde(default = "default_examiner_floor_prob")]
    pub examiner_floor_prob: f64,
    /// Optional final-epoch examiner floor probability (`0.0..=1.0`) for linear annealing across epochs
    /// (`None` = hold `examiner_floor_prob` constant, or decay linearly to `0.0` over `examiner_retire_epochs` when set).
    #[serde(default)]
    pub examiner_floor_end_prob: Option<f64>,
    /// Optional epoch milestone after which the initial `t=0` warm-start examiner is physically retired
    /// and evicted from `OpponentLeague` once `>= active_league_cohort` `v2` snapshots exist (`Some(120)` default; `None` = never retire).
    #[serde(default = "default_examiner_retire_epochs")]
    pub examiner_retire_epochs: Option<usize>,
    /// Maximum number of non-pinned historical PFSP snapshots active per epoch (`0` = all active; default `4`).
    #[serde(default = "default_active_league_cohort")]
    pub active_league_cohort: usize,
    /// Per-opponent-seat probability (`0.0` default = pure symmetric same-ruleset payoffs) of injecting extreme top-heavy / 4th-avoiding `Δw_opp` onto historical league opponents.
    #[serde(default = "default_exploiter_cond_prob")]
    pub exploiter_cond_prob: f32,
    /// Cross-kyoku soft `V_table` bootstrap weight (`0.70` default = `70%` centered `V_table` + `30%` true downstream return).
    #[serde(default = "default_kyoku_bootstrap_mix")]
    pub kyoku_bootstrap_mix: f32,
    /// Require Magnet promotion to pass non-regression against BOTH the current rolling Magnet AND the initial `t=0` warm-start / fixed anchor (`true` default).
    #[serde(default = "default_true")]
    pub dual_anchor_magnet_gate: bool,
    pub magnet_update_interval: usize,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) used to gate rolling magnet promotion (`0` disables gate).
    #[serde(default = "default_magnet_eval_wall_sets")]
    pub magnet_eval_wall_sets: usize,
    pub league_snapshot_interval: usize,
    pub max_league_snapshots: usize,
    pub ema_decay: f32,
    pub tail_fraction: f32,
    pub tail_lr_scale: f32,
    pub tail_ema_decay: f32,
    /// Save `tail_epoch_XXXX.safetensors` every N epochs inside the tail cooldown phase (plus first & final tail epoch; default `25`, `0` = disabled).
    #[serde(default = "default_tail_save_interval")]
    pub tail_save_interval: usize,
    /// Maximum number of `tail_epoch_XXXX.safetensors` files retained on disk (`24` default; `0` = unlimited).
    #[serde(default = "default_max_tail_checkpoints")]
    pub max_tail_checkpoints: usize,
    pub temperature: f32,
    pub max_grad_norm: f32,
    pub use_cuda: bool,
    #[serde(default)]
    pub cuda_device: usize,
    pub use_bf16: bool,
    pub allow_pure_cpu_smoke: bool,
    #[serde(default)]
    pub worker_listen: Option<String>,
    #[serde(default)]
    pub worker_token: Option<String>,
    /// Period (in self-play epochs) between publishing refreshed learner weights & league cohorts
    /// to remote Workers (`1` default; `> 1` skips intermediate uploads while immediately syncing on `generation_id` changes).
    #[serde(default = "default_worker_sync_every")]
    pub worker_sync_every: usize,
    pub seed: u64,
    #[serde(default = "default_f32_dtype")]
    pub save_dtype: SafetensorsDtype,
    pub strip_oracle_on_output: bool,
    /// Optional fixed `.safetensors` anchor for periodic 4-seat duplicate evaluation (defaults to `t=0` initial weights).
    #[serde(default)]
    pub eval_anchor_path: Option<PathBuf>,
    /// Run periodic 4-seat duplicate evaluation every `eval_interval` epochs (`0` = disabled).
    #[serde(default)]
    pub eval_interval: usize,
    /// Number of 4-seat duplicate wall sets (`4 * N` games) per ruleset on each periodic evaluation.
    #[serde(default = "default_eval_wall_sets")]
    pub eval_wall_sets: usize,
    /// Optional explicit `(label, RulesetConfig)` list for periodic evaluation (defaults to Tenhou, OpenSkill, Mahjong Soul, M-League).
    #[serde(default)]
    pub eval_rulesets: Vec<(String, RulesetConfig)>,
    /// Save full resume bundle (`master + ema + magnet + AdamW moments + league`) every N epochs when `save_dir` is set (`0` = disabled).
    #[serde(default = "default_checkpoint_interval")]
    pub checkpoint_interval: usize,
    /// Automatically resume from `<resume_dir_or_save_dir>/resume/resume_state.json` if present.
    #[serde(default)]
    pub resume: bool,
    /// Optional explicit resume directory (defaults to `save_dir` when `resume == true`).
    #[serde(default)]
    pub resume_dir: Option<PathBuf>,
    pub save_dir: Option<PathBuf>,
    pub output_path: PathBuf,
}

impl Default for V2RnadConfig {
    fn default() -> Self {
        Self {
            warm_start_path: None,
            model_config: ModelConfig::v2_default(),
            ruleset_mix: RulesetMixConfig::v2_multi_ruleset(),
            human_ce_weight: 0.0,
            games_per_epoch: 64,
            epochs: 100,
            ppo_epochs_per_rollout: 2,
            batch_size: 1024,
            lr_top_backbone: 1.5e-5,
            lr_policy: 1.5e-5,
            lr_critic: 1.2e-4,
            v2_side_lr_mult: 3.5,
            llrd_decay: 0.88,
            wd_backbone: 0.0,
            wd_critic: 1e-4,
            gamma: 1.0,
            gae_lambda: 0.95,
            clip_eps: 0.18,
            eta_rnad: 0.018,
            entropy_floor: 0.26,
            entropy_coef_max: 0.015,
            oracle_alpha_start: 0.5,
            oracle_alpha_end: 0.2,
            warmup_critic_epochs: 3,
            warmup_only_on_cold_oracle: true,
            pfsp_self_play_prob: 0.75,
            pfsp_power: 2.0,
            min_learner_seats: 1,
            examiner_weights_path: None,
            examiner_floor_prob: 0.25,
            examiner_floor_end_prob: None,
            examiner_retire_epochs: Some(120),
            active_league_cohort: 4,
            exploiter_cond_prob: 0.0,
            kyoku_bootstrap_mix: 0.70,
            dual_anchor_magnet_gate: true,
            magnet_update_interval: 25,
            magnet_eval_wall_sets: 128,
            league_snapshot_interval: 20,
            max_league_snapshots: 24,
            ema_decay: 0.9995,
            tail_fraction: 0.15,
            tail_lr_scale: 0.20,
            tail_ema_decay: 0.9999,
            tail_save_interval: 25,
            max_tail_checkpoints: 24,
            temperature: 1.0,
            max_grad_norm: 1.0,
            use_cuda: false,
            cuda_device: 0,
            use_bf16: false,
            allow_pure_cpu_smoke: false,
            worker_listen: None,
            worker_token: None,
            worker_sync_every: 1,
            seed: 2027,
            save_dtype: SafetensorsDtype::F32,
            strip_oracle_on_output: true,
            eval_anchor_path: None,
            eval_interval: 0,
            eval_wall_sets: 64,
            eval_rulesets: Vec::new(),
            checkpoint_interval: 10,
            resume: false,
            resume_dir: None,
            save_dir: None,
            output_path: PathBuf::from("janri_v2_rnad.safetensors"),
        }
    }
}

/// Summary report emitted by [`run_v2_rnad`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct V2RnadReport {
    pub epochs_completed: usize,
    pub total_games: usize,
    pub total_rl_steps: usize,
    pub warm_start_upgraded_from_v1: bool,
    pub warm_start_max_logit_diff: Option<f32>,
    pub magnet_updates: usize,
    pub magnet_updates_rejected: usize,
    pub final_learner_elo: f64,
    pub initial_metrics: RlStepMetrics,
    pub final_metrics: RlStepMetrics,
    pub tail_checkpoints_saved: Vec<PathBuf>,
    pub output_path: PathBuf,
}

/// Verify step-0 zero-loss equivalence between a `Janri v1` checkpoint and its upgraded `Janri v2`
/// checkpoint (`Zero-Init AdaRMSNorm` + zero-init `v2.act_eq` residual projections), even under non-Tenhou $\Delta w \ne 0$.
pub fn verify_v1_to_v2_step0_equivalence(v1: &JanriWeights, v2: &JanriWeights) -> Result<f32> {
    let gs = GameState::new(RulesetConfig::riichi_dev_openskill(), 12_345);
    let actor = match gs.kyoku.phase {
        DecisionPhase::SelfTurn { actor } => actor,
        _ => 0,
    };
    let pub_obs = PublicObs::encode(&gs.kyoku, actor);
    let ora_obs = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&gs.kyoku, actor));
    let mask = gs.kyoku.legal_actions(actor);
    let rw = gs.rules.rank_weights;

    let cpu1 = PureCpuEngine::new(v1.clone());
    let cpu2 = PureCpuEngine::new(v2.clone());
    let out1 = cpu1.forward_single(&pub_obs, None, mask, rw, InferenceGatingConfig::default());
    let out2 = cpu2.forward_single(
        &pub_obs,
        Some(&ora_obs),
        mask,
        rw,
        InferenceGatingConfig::default(),
    );

    let mut max_logit_diff = 0.0f32;
    for a in 0..NUM_ACTIONS {
        let d = (out1.policy_logits[a] - out2.policy_logits[a]).abs();
        if d > max_logit_diff {
            max_logit_diff = d;
        }
    }
    if max_logit_diff > 1e-5 {
        bail!(
            "V1 -> V2 step-0 warm-start equivalence violated: max_logit_diff = {max_logit_diff} > 1e-5"
        );
    }
    for r in 0..4 {
        let dv = (out1.v_dp[r] - out2.v_dp[r]).abs();
        if dv > 1e-5 {
            bail!("V1 -> V2 step-0 v_dp[{r}] equivalence violated: diff = {dv} > 1e-5");
        }
        if let Some(ov) = out2.oracle_v_dp {
            let dov = (out2.v_dp[r] - ov[r]).abs();
            if dov > 1e-5 {
                bail!(
                    "V1 -> V2 step-0 residual oracle_v_dp[{r}] equivalence violated: diff = {dov} > 1e-5"
                );
            }
        }
    }
    Ok(max_logit_diff)
}

/// Run `Janri v2` Zero-Human Multi-Ruleset `R-NaD` + Dual-Head Critic training, including:
/// - Automatic `V1 -> V2` zero-loss warm-start upgrade & step-0 equivalence verification,
/// - Table-coherent multi-ruleset sampling (`Tenhou 30% / OpenSkill 25% / Mahjong Soul 15% / M-League 20% / Dirichlet 10%`),
/// - Micro-batched `learner_client` and `magnet_client` (`BatchInferenceQueue`),
/// - In-device GPU/CPU EMA updates (zero per-minibatch PCIe stalls),
/// - 4-seat duplicate non-regression gated rolling Nash regularization magnet updates,
/// - PFSP historical opponent league (`OpponentLeague`),
/// - Tail cooldown (`EMA 0.999 -> 0.9999`, `1.0x -> 0.20x` LR, $\alpha: 0.5 \to 0.2$) saving `tail_epoch_XXXX.safetensors` snapshots.
pub fn run_v2_rnad(cfg: &V2RnadConfig) -> Result<V2RnadReport> {
    if cfg.epochs == 0 || cfg.games_per_epoch == 0 {
        bail!("V2RnadConfig::epochs and games_per_epoch must be >= 1");
    }
    crate::configure_process_allocator();
    if cfg.human_ce_weight != 0.0 {
        bail!(
            "Janri v2 R-NaD enforces pure zero-human self-play (expected human_ce_weight == 0.0, got {})",
            cfg.human_ce_weight
        );
    }

    // Optional resume lookup BEFORE loading/initializing `init_w` so `--resume` works cleanly
    // even when `--warm-start` / `--eval-anchor` are omitted on the resumed CLI invocation!
    let loaded_resume = if let Some(explicit_dir) = &cfg.resume_dir {
        let Some(ckpt) = try_load_rl_checkpoint(explicit_dir)? else {
            bail!(
                "explicit --resume-dir {} does not contain resume/resume_state.json",
                explicit_dir.display()
            );
        };
        Some(ckpt)
    } else if cfg.resume {
        let Some(dir) = &cfg.save_dir else {
            bail!("--resume requires --save-dir (or --resume-dir) to locate resume checkpoints");
        };
        try_load_rl_checkpoint(dir)?
    } else {
        None
    };

    let is_tabula_rasa = loaded_resume.is_none() && cfg.warm_start_path.is_none();
    let (init_w, warm_start_upgraded_from_v1, warm_start_max_logit_diff, cold_oracle) =
        if let Some(ckpt) = &loaded_resume {
            let still_cold = !ckpt.meta.warmup_unfreeze_logged
                && ckpt.meta.completed_epochs < cfg.warmup_critic_epochs;
            (ckpt.master_weights.clone(), false, None, still_cold)
        } else {
            match &cfg.warm_start_path {
                Some(path) => {
                    let mut loaded = JanriWeights::load_safetensors(path)?;
                    if loaded.config.generation == ModelGeneration::V1 {
                        let upgraded = JanriWeights::upgrade_v1_to_v2(&loaded, cfg.seed, true)?;
                        let max_diff = verify_v1_to_v2_step0_equivalence(&loaded, &upgraded)?;
                        (upgraded, true, Some(max_diff), true)
                    } else {
                        let reattached = loaded.ensure_oracle_critic(cfg.seed);
                        (loaded, false, None, reattached)
                    }
                }
                None => {
                    // Pure Tabula Rasa initialization: both Actor and Critic start randomly
                    // initialized, so do not freeze Actor unless `--warmup-critic-epochs` was
                    // explicitly forced (`warmup_only_on_cold_oracle == false`).
                    let mut mc = cfg.model_config.clone();
                    mc.generation = ModelGeneration::V2;
                    (JanriWeights::init(mc, cfg.seed), false, None, false)
                }
            }
        };

    let has_oracle = init_w.config.has_oracle_critic;
    let effective_warmup_epochs = if cfg.warmup_only_on_cold_oracle && !cold_oracle {
        0
    } else if cfg.allow_pure_cpu_smoke && cfg.epochs <= cfg.warmup_critic_epochs {
        cfg.epochs / 2
    } else {
        cfg.warmup_critic_epochs.min(cfg.epochs)
    };

    let base_lr = cfg.lr_top_backbone.max(1e-12);
    let optim_cfg = OptimGroupConfig {
        llrd_decay: cfg.llrd_decay,
        policy_lr_mult: (cfg.lr_policy as f64) / (base_lr as f64),
        critic_lr_mult: (cfg.lr_critic as f64) / (base_lr as f64),
        v2_side_lr_mult: cfg.v2_side_lr_mult,
        backbone_policy_wd_2d: cfg.wd_backbone,
        critic_wd_2d: cfg.wd_critic,
    };
    let (warmup_lr_mults, _) = optim_cfg.build_param_schedules_for_phase(&init_w, true);
    let (full_lr_mults, _) = optim_cfg.build_param_schedules_for_phase(&init_w, false);

    let coordinator = match &cfg.worker_listen {
        Some(addr) => Some(WorkerCoordinator::bind(WorkerCoordinatorConfig {
            listen_addr: addr.clone(),
            auth_token: cfg.worker_token.clone(),
            wire_bf16: cfg.use_bf16,
            worker_sync_every: cfg.worker_sync_every.max(1),
            ..WorkerCoordinatorConfig::default()
        })?),
        None => None,
    };

    let trainer = TrainEngine::new_on_device(
        &init_w,
        optim_cfg,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
        cfg.allow_pure_cpu_smoke,
    )?;

    let use_queues = cfg.use_cuda || cfg.games_per_epoch > 4;
    let queue_max_b = if cfg.use_cuda { 256 } else { 128 };
    let init_public_only = if init_w.config.has_oracle_critic {
        init_w.strip_oracle_critic()
    } else {
        init_w.clone()
    };

    // Rolling Nash regularization magnet `ref_anchor` (public-only read-only engine, micro-batched!)
    let magnet_init = loaded_resume
        .as_ref()
        .map(|c| c.magnet_weights.clone())
        .unwrap_or_else(|| init_public_only.clone());
    let magnet_eng = Arc::new(InferenceEngine::from_weights_on_device(
        magnet_init,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let _magnet_queue_guard =
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(&magnet_eng), queue_max_b, 250));
    let magnet_client = match &_magnet_queue_guard {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&magnet_eng)),
    };

    // Live learner rollout engine & micro-batched client
    let learner_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_w.clone(),
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let _learner_queue_guard =
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(&learner_eng), queue_max_b, 250));
    let learner_client = match &_learner_queue_guard {
        Some(q) => q.client(),
        None => BatchClient::direct(Arc::clone(&learner_eng)),
    };

    // PFSP OpponentLeague seeded with pinned initial warm-start + optional offline baseline examiner
    let seat_cfg = SeatAssignmentConfig {
        self_play_seat_prob: cfg.pfsp_self_play_prob,
        pfsp_power: cfg.pfsp_power,
        min_learner_seats: cfg.min_learner_seats,
        examiner_floor_prob: cfg.examiner_floor_prob,
        active_cohort_size: cfg.active_league_cohort,
    };
    let mut league = OpponentLeague::new(cfg.max_league_snapshots, seat_cfg);
    if use_queues {
        league.enable_batch_queue(queue_max_b, 250);
    }

    let init_snap_eng = Arc::new(InferenceEngine::from_weights_on_device(
        init_public_only,
        cfg.use_cuda,
        cfg.cuda_device,
        cfg.use_bf16,
    )?);
    let need_fixed_anchor = (cfg.eval_interval > 0 && cfg.eval_wall_sets > 0)
        || (cfg.dual_anchor_magnet_gate
            && cfg.magnet_update_interval > 0
            && cfg.magnet_eval_wall_sets > 0
            && (!is_tabula_rasa || cfg.eval_anchor_path.is_some() || loaded_resume.is_some()));
    let fixed_eval_anchor_eng = if need_fixed_anchor {
        if let Some(p) = &cfg.eval_anchor_path {
            let mut ew = JanriWeights::load_safetensors(p)?;
            if ew.config.has_oracle_critic {
                ew = ew.strip_oracle_critic();
            }
            Some(Arc::new(InferenceEngine::from_weights_on_device(
                ew,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?))
        } else if let Some(ckpt) = &loaded_resume {
            let mut ew = if let Some(ref saved_ew) = ckpt.eval_anchor_weights {
                saved_ew.clone()
            } else if let Some(ref wp) = cfg.warm_start_path {
                JanriWeights::load_safetensors(wp)?
            } else {
                fallback_t0_weights_from_checkpoint(ckpt)
            };
            if ew.config.has_oracle_critic {
                ew = ew.strip_oracle_critic();
            }
            Some(Arc::new(InferenceEngine::from_weights_on_device(
                ew,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?))
        } else {
            Some(Arc::clone(&init_snap_eng))
        }
    } else {
        None
    };
    let fixed_eval_queue = fixed_eval_anchor_eng.as_ref().and_then(|e| {
        use_queues.then(|| BatchInferenceQueue::new(Arc::clone(e), queue_max_b, 150))
    });
    let active_eval_rulesets: Vec<(String, RulesetConfig)> = if !cfg.eval_rulesets.is_empty() {
        cfg.eval_rulesets.clone()
    } else {
        vec![
            (
                "tenhou-hanchan".to_string(),
                RulesetConfig::tenhou_hanchan(),
            ),
            (
                "riichi-dev-openskill".to_string(),
                RulesetConfig::riichi_dev_openskill(),
            ),
            (
                "mahjong-soul".to_string(),
                RulesetConfig::mahjong_soul_hanchan(),
            ),
            ("m-league".to_string(), RulesetConfig::m_league()),
        ]
    };

    let cooldown = RlCooldownSchedule {
        tail_fraction: cfg.tail_fraction,
        tail_lr_scale: cfg.tail_lr_scale,
        ema_decay: cfg.ema_decay,
        tail_ema_decay: cfg.tail_ema_decay,
        oracle_alpha_start: cfg.oracle_alpha_start,
        oracle_alpha_end: cfg.oracle_alpha_end,
    };

    let mut start_epoch = 0usize;
    let mut total_games = 0usize;
    let mut total_rl_steps = 0usize;
    let mut magnet_updates = 0usize;
    let mut magnet_updates_rejected = 0usize;
    let mut initial_metrics = RlStepMetrics::default();
    let mut final_metrics = RlStepMetrics::default();
    let mut tail_checkpoints_saved = Vec::new();
    let mut warmup_unfreeze_logged = false;
    let mut entered_tail_logged = false;
    let mut elapsed_sec_offset = 0.0_f64;

    if let Some(ckpt) = &loaded_resume {
        trainer.import_weights(&ckpt.master_weights)?;
        trainer.import_ema_weights(&ckpt.ema_weights)?;
        trainer.import_optimizer_state(&ckpt.optim_state)?;
        learner_eng.import_weights(&ckpt.master_weights)?;
        magnet_eng.import_weights(&ckpt.magnet_weights)?;
        restore_league_from_checkpoint_on_device(
            &mut league,
            ckpt,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?;

        start_epoch = ckpt.meta.completed_epochs;
        total_games = ckpt.meta.total_games;
        total_rl_steps = ckpt.meta.total_rl_steps;
        magnet_updates = ckpt.meta.magnet_updates;
        magnet_updates_rejected = ckpt.meta.magnet_updates_rejected;
        warmup_unfreeze_logged = ckpt.meta.warmup_unfreeze_logged;
        entered_tail_logged = ckpt.meta.entered_tail_logged;
        elapsed_sec_offset = ckpt.meta.elapsed_sec_offset;
        tail_checkpoints_saved = ckpt.meta.tail_checkpoints_saved.clone();
        initial_metrics = ckpt.meta.initial_metrics;
        final_metrics = ckpt.meta.final_metrics;
        eprintln!(
            "[train-v2-rnad] resumed from epoch {}/{} ({} games, {} steps, learner Elo {:.1})",
            start_epoch, cfg.epochs, total_games, total_rl_steps, ckpt.meta.learner_elo
        );
        if start_epoch < cfg.epochs
            && !cooldown.is_in_tail(RlCooldownSchedule::progress_of(start_epoch, cfg.epochs))
        {
            entered_tail_logged = false;
            if !tail_checkpoints_saved.is_empty() {
                let removed = prune_premature_tail_checkpoints(
                    cfg.save_dir.as_deref(),
                    &mut tail_checkpoints_saved,
                );
                if removed > 0 {
                    eprintln!(
                        "[train-v2-rnad] --epochs extended out of tail cooldown; cleared {removed} premature tail_epoch_*.safetensors snapshot(s)"
                    );
                }
            }
        }
    } else if let Some(exam_path) = &cfg.examiner_weights_path {
        let mut exam_w = JanriWeights::load_safetensors(exam_path)?;
        if exam_w.config.has_oracle_critic {
            exam_w = exam_w.strip_oracle_critic();
        }
        let exam_eng = Arc::new(InferenceEngine::from_weights_on_device(
            exam_w,
            cfg.use_cuda,
            cfg.cuda_device,
            cfg.use_bf16,
        )?);
        if cfg.examiner_retire_epochs == Some(0) {
            league.add_snapshot("offline_examiner", exam_eng);
            league.add_snapshot("rnad_init_0", init_snap_eng);
        } else {
            league.add_examiner_snapshot("offline_examiner", exam_eng);
            if is_tabula_rasa {
                league.add_snapshot("rnad_init_0", init_snap_eng);
            } else {
                league.add_pinned_snapshot("rnad_init_0", init_snap_eng);
            }
        }
    } else if is_tabula_rasa || cfg.examiner_retire_epochs == Some(0) {
        // Never pin a pure-random `t=0` Tabula Rasa policy as a floor-protected examiner!
        league.add_snapshot("rnad_init_0", init_snap_eng);
    } else {
        league.add_examiner_snapshot("rnad_init_0", init_snap_eng);
    }

    let run_name = cfg
        .output_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("v2_rnad");
    let mut telemetry = TelemetryLogger::open_or_resume(
        resolve_telemetry_dir(cfg.save_dir.as_deref(), &cfg.output_path),
        run_name,
        "train-v2-rnad",
        cfg.epochs,
        loaded_resume.as_ref().map(|c| c.meta.completed_epochs),
    )?;

    let t_start = Instant::now();
    let mut entropy_ema = cfg.entropy_floor.max(0.55);

    for epoch_idx in start_epoch..cfg.epochs {
        let ep_t0 = Instant::now();
        let mut rng = ChaCha8Rng::seed_from_u64(
            cfg.seed ^ 0x524E_4144 ^ (epoch_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let in_critic_warmup = epoch_idx < effective_warmup_epochs;
        if effective_warmup_epochs > 0 && !in_critic_warmup && !warmup_unfreeze_logged {
            warmup_unfreeze_logged = true;
            telemetry.log(
                TelemetryRecord::Event {
                    step: total_rl_steps,
                    epoch: Some(epoch_idx + 1),
                    elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                    event_type: "warmup_unfreeze".to_string(),
                    label: "Actor Unfrozen (OracleCritic Warmup Complete)".to_string(),
                    value: None,
                },
                1,
            )?;
        }
        trainer.set_param_lr_mults(if in_critic_warmup {
            &warmup_lr_mults
        } else {
            &full_lr_mults
        })?;

        let progress = RlCooldownSchedule::progress_of(epoch_idx, cfg.epochs);
        let min_v2_snaps_for_retire = cfg
            .active_league_cohort
            .max(1)
            .min(league.max_snapshots().max(1));
        let mut retired_examiner_this_epoch = false;
        if let Some(retire_ep) = cfg.examiner_retire_epochs
            && epoch_idx >= retire_ep
            && league.has_retirable_examiner()
            && league.non_pinned_count() >= min_v2_snaps_for_retire
        {
            let retired_cnt = league.retire_examiners();
            if retired_cnt > 0 {
                retired_examiner_this_epoch = true;
                eprintln!(
                    "[train-v2-rnad] ep {}/{}: retired {retired_cnt} initial v1 examiner/seed entry from OpponentLeague ({} pure v2 snapshots active)",
                    epoch_idx + 1,
                    cfg.epochs,
                    league.len()
                );
                telemetry.log(
                    TelemetryRecord::Event {
                        step: total_rl_steps,
                        epoch: Some(epoch_idx + 1),
                        elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        event_type: "examiner_retired".to_string(),
                        label: format!("Initial v1 Examiner Retired ({retired_cnt} removed)"),
                        value: None,
                    },
                    1,
                )?;
            }
        }

        let cur_examiner_floor = if !league.has_retirable_examiner() {
            0.0
        } else if let Some(retire_ep) = cfg.examiner_retire_epochs {
            if retire_ep == 0 || epoch_idx >= retire_ep {
                0.0
            } else {
                let end_p = cfg.examiner_floor_end_prob.unwrap_or(0.0).clamp(0.0, 1.0);
                let frac = (epoch_idx as f64) / (retire_ep as f64);
                cfg.examiner_floor_prob + frac * (end_p - cfg.examiner_floor_prob)
            }
        } else {
            match cfg.examiner_floor_end_prob {
                Some(end_p) => {
                    cfg.examiner_floor_prob
                        + (progress as f64) * (end_p.clamp(0.0, 1.0) - cfg.examiner_floor_prob)
                }
                None => cfg.examiner_floor_prob,
            }
        };
        let epoch_rev = (epoch_idx + 1) as u64;
        let generation_id = 1u64 + (magnet_updates as u64) + u64::from(!in_critic_warmup);
        league.set_examiner_floor_prob(cur_examiner_floor);
        let should_refresh_cohort = retired_examiner_this_epoch
            || coordinator
                .as_ref()
                .is_none_or(|c| c.will_sync_on_epoch(epoch_rev, generation_id));
        if should_refresh_cohort {
            league.refresh_epoch_cohort(&mut rng);
        }
        let cur_lr = cooldown.lr_at(base_lr, progress);
        let cur_ema_decay = cooldown.ema_decay_at(progress);
        let cur_oracle_alpha = if has_oracle {
            cooldown.oracle_alpha_at(progress)
        } else {
            0.0
        };

        let sp_cfg = SelfPlayConfig {
            num_games: cfg.games_per_epoch,
            temperature: cfg.temperature,
            collect_oracle_obs: true,
            ruleset_mix: cfg.ruleset_mix,
            exploiter_cond_prob: cfg.exploiter_cond_prob,
            base_seed: cfg
                .seed
                .wrapping_add((epoch_idx as u64).wrapping_mul(1_000_003)),
        };

        let sp_t0 = Instant::now();
        let (episodes, stats) = run_self_play_games_distributed(
            &learner_client,
            Some(&magnet_client),
            Some(&mut league),
            &sp_cfg,
            epoch_rev,
            generation_id,
            coordinator.as_ref(),
        )?;
        crate::trim_process_heap();
        let sp_secs = sp_t0.elapsed().as_secs_f64();
        total_games += stats.games_completed;

        let grad_t0 = Instant::now();
        let use_table_bootstrap = !in_critic_warmup && (!is_tabula_rasa || epoch_idx >= 3);
        let eff_bootstrap_mix = if use_table_bootstrap {
            cfg.kyoku_bootstrap_mix.clamp(0.0, 1.0)
        } else {
            0.0
        };
        // Zero-copy parallel GAE: keep `episodes: Vec<PlayerEpisode>` untouched in place and emit
        // only lightweight `StepGaeMeta` (`~20 MiB` for `480,000` steps instead of copying `10.2 GiB`
        // of `StepRecord` bytes into a second giant allocation!).
        let gamma_val = cfg.gamma;
        let gae_lam = cfg.gae_lambda;
        let per_ep_metas: Vec<(Vec<StepGaeMeta>, bool)> = episodes
            .par_iter()
            .enumerate()
            .map(|(ep_idx, ep)| {
                let kyoku_weights = compute_kyoku_step_weights(&ep.steps);
                let (advs, target_v_dps) = compute_rnad_gae_episode_v2_with_mix(
                    ep,
                    gamma_val,
                    gae_lam,
                    cur_oracle_alpha,
                    eff_bootstrap_mix,
                );
                let ep_u32 = ep_idx as u32;
                let mut all_ora = true;
                let mut ep_vec = Vec::with_capacity(ep.steps.len());
                for (step_idx, (((step, adv), tv), kw)) in ep
                    .steps
                    .iter()
                    .zip(advs)
                    .zip(target_v_dps)
                    .zip(kyoku_weights)
                    .enumerate()
                {
                    if step.ora_obs.is_none() {
                        all_ora = false;
                    }
                    ep_vec.push(StepGaeMeta {
                        ep_idx: ep_u32,
                        step_idx: step_idx as u32,
                        is_forced: step.is_forced,
                        rms_w: step.rank_weights.rms(),
                        advantage: adv,
                        raw_advantage: adv,
                        target_v_dp: tv,
                        kyoku_step_weight: kw,
                    });
                }
                (ep_vec, all_ora)
            })
            .collect();
        let total_meta_len: usize = per_ep_metas.iter().map(|(v, _)| v.len()).sum();
        let mut include_ora = true;
        let mut metas = Vec::with_capacity(total_meta_len);
        for (ep_vec, ep_ora) in per_ep_metas {
            include_ora &= ep_ora;
            metas.extend(ep_vec);
        }
        align_rnad_advantages_by_rms_w(&mut metas);

        if !metas.is_empty() {
            let eff_batch = cfg.batch_size.max(1).min(metas.len());
            let min_chunk = if metas.len() >= eff_batch {
                (eff_batch / 4).max(2)
            } else {
                1
            };
            let mut indices: Vec<usize> = (0..metas.len()).collect();
            let mut scheduled_chunks: Vec<Vec<usize>> = Vec::new();
            for _ in 0..cfg.ppo_epochs_per_rollout.max(1) {
                indices.shuffle(&mut rng);
                for chunk in indices.chunks(eff_batch) {
                    if chunk.len() < min_chunk || chunk.iter().all(|&idx| metas[idx].is_forced) {
                        continue;
                    }
                    scheduled_chunks.push(chunk.to_vec());
                }
            }
            drop(indices);

            if !scheduled_chunks.is_empty() {
                let episodes_ref: &[PlayerEpisode] = &episodes;
                let metas_ref: &[StepGaeMeta] = &metas;
                let chunks_ref: &[Vec<usize>] = &scheduled_chunks;
                let n_bufs = scheduled_chunks.len().min(3);
                let (free_tx, free_rx) = bounded::<RlBatch>(3);
                let (ready_tx, ready_rx) = bounded::<RlBatch>(2);
                for _ in 0..n_bufs {
                    let _ = free_tx.send(RlBatch::with_capacity(eff_batch, include_ora));
                }

                std::thread::scope(|scope| {
                    let prod_free_rx = free_rx;
                    let prod_ready_tx = ready_tx;
                    scope.spawn(move || {
                        for chunk in chunks_ref {
                            let Ok(mut batch) = prod_free_rx.recv() else {
                                break;
                            };
                            batch.pack_v2_parallel(eff_batch, chunk.len(), include_ora, |row_i| {
                                let meta = &metas_ref[chunk[row_i]];
                                let step = &episodes_ref[meta.ep_idx as usize].steps
                                    [meta.step_idx as usize];
                                let active = !meta.is_forced;
                                RlSampleView {
                                    pub_obs: &step.pub_obs,
                                    ora_obs: step.ora_obs.as_ref(),
                                    rank_weights: step.rank_weights,
                                    legal_mask: step.legal_mask,
                                    action: step.action.index(),
                                    old_log_prob: step.behavior_log_prob,
                                    ref_log_probs: &step.ref_log_probs,
                                    advantage: meta.advantage,
                                    raw_advantage: meta.raw_advantage,
                                    target_v_dp: &meta.target_v_dp,
                                    terminal_v_dp: &step.terminal_v_dp,
                                    kyoku_net_delta: step.kyoku_net_delta,
                                    kyoku_step_weight: meta.kyoku_step_weight,
                                    is_actor_active: active,
                                    is_kl_active: active,
                                }
                            });
                            if prod_ready_tx.send(batch).is_err() {
                                break;
                            }
                        }
                    });

                    while let Ok(mut rl_batch) = ready_rx.recv() {
                        let (eff_eta_rnad, ent_bonus) =
                            if cfg.entropy_floor > 0.0 && entropy_ema < cfg.entropy_floor {
                                let gap = ((cfg.entropy_floor - entropy_ema)
                                    / cfg.entropy_floor.max(1e-4))
                                .clamp(0.0, 1.0);
                                (
                                    cfg.eta_rnad * (1.0 + gap),
                                    cfg.entropy_coef_max.max(0.0) * gap,
                                )
                            } else {
                                (cfg.eta_rnad, 0.0)
                            };
                        rl_batch.entropy_bonus_coef = ent_bonus;
                        let m = trainer.train_rl_step(
                            &rl_batch,
                            cfg.clip_eps,
                            eff_eta_rnad,
                            cur_oracle_alpha,
                            cur_lr,
                            cfg.max_grad_norm,
                            cur_ema_decay,
                        );
                        let _ = free_tx.send(rl_batch);
                        if m.policy_entropy > 0.0 && m.policy_entropy.is_finite() {
                            entropy_ema = 0.90 * entropy_ema + 0.10 * m.policy_entropy;
                        }
                        if total_rl_steps == 0 {
                            initial_metrics = m;
                        }
                        final_metrics = m;
                        total_rl_steps += 1;
                    }
                });
            }
            drop(scheduled_chunks);

            let updated_live = trainer.export_weights();
            learner_eng.import_weights(&updated_live)?;
        }
        // Release the ~10 GiB episode rollout buffers and immediately return freed pages to WSL2 OS
        // before Magnet / DuplicateEval / Checkpoint I/O / next epoch!
        drop(metas);
        drop(episodes);
        crate::trim_process_heap();
        let grad_secs = grad_t0.elapsed().as_secs_f64();

        let need_magnet = !in_critic_warmup
            && cfg.magnet_update_interval > 0
            && (epoch_idx + 1) % cfg.magnet_update_interval == 0;
        let need_snap =
            cfg.league_snapshot_interval > 0 && (epoch_idx + 1) % cfg.league_snapshot_interval == 0;
        let in_tail = cooldown.is_in_tail(progress);
        let is_first_tail_epoch = in_tail && !entered_tail_logged;
        let need_tail = cfg.save_dir.is_some()
            && in_tail
            && cfg.tail_save_interval > 0
            && (is_first_tail_epoch
                || epoch_idx + 1 == cfg.epochs
                || (epoch_idx + 1) % cfg.tail_save_interval == 0);
        let need_latest = cfg.save_dir.is_some();
        let need_eval = cfg.eval_interval > 0
            && cfg.eval_wall_sets > 0
            && ((epoch_idx + 1) % cfg.eval_interval == 0 || epoch_idx + 1 == cfg.epochs);

        let epoch_ema = (need_magnet || need_snap || need_tail || need_latest || need_eval)
            .then(|| trainer.export_ema_weights());

        if in_tail && !entered_tail_logged {
            entered_tail_logged = true;
            telemetry.log(
                TelemetryRecord::Event {
                    step: total_rl_steps,
                    epoch: Some(epoch_idx + 1),
                    elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                    event_type: "tail_cooldown_start".to_string(),
                    label: "Tail Cooldown (0.20x LR, EMA 0.9999)".to_string(),
                    value: None,
                },
                1,
            )?;
        }

        let mut magnet_status = String::new();
        // Rolling Nash regularization magnet update (`ref_anchor <- EMA`), gated on 4-seat duplicate non-regression
        // against BOTH current rolling `magnet_client` AND (once `magnet_updates >= 1`) the initial `t=0` warm-start / fixed anchor!
        if need_magnet {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let gate_seed = cfg
                .seed
                .wrapping_add(0x4D41_474E)
                .wrapping_add((epoch_idx as u64).wrapping_mul(7_919));
            let (passed_prev, gate_u_prev) = check_magnet_non_regression_multi(
                ema_w,
                &magnet_client,
                &cfg.ruleset_mix,
                cfg.magnet_eval_wall_sets,
                gate_seed,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
                coordinator.as_ref(),
            )?;

            let need_second_anchor = passed_prev
                && cfg.dual_anchor_magnet_gate
                && cfg.magnet_eval_wall_sets > 0
                && (magnet_updates > 0
                    || (cfg.eval_anchor_path.is_some()
                        && cfg.eval_anchor_path != cfg.warm_start_path));

            let (passed_init, gate_u_init_opt) =
                if need_second_anchor && let Some(ref anchor_eng) = fixed_eval_anchor_eng {
                    let init_cli = match &fixed_eval_queue {
                        Some(q) => q.client(),
                        None => BatchClient::direct(Arc::clone(anchor_eng)),
                    };
                    let (ok_init, u_init) = check_magnet_non_regression_multi(
                        ema_w,
                        &init_cli,
                        &cfg.ruleset_mix,
                        cfg.magnet_eval_wall_sets,
                        gate_seed ^ 0xA5C0_1234,
                        cfg.use_cuda,
                        cfg.cuda_device,
                        cfg.use_bf16,
                        coordinator.as_ref(),
                    )?;
                    (ok_init, Some(u_init))
                } else {
                    (true, None)
                };

            let passed = passed_prev && passed_init;
            let gate_u = match gate_u_init_opt {
                Some(u_init) => gate_u_prev.min(u_init),
                None => gate_u_prev,
            };

            if passed {
                let ema_pub = if ema_w.config.has_oracle_critic {
                    ema_w.strip_oracle_critic()
                } else {
                    ema_w.clone()
                };
                magnet_eng.import_weights(&ema_pub)?;
                if let Some(ref coord) = coordinator {
                    coord.invalidate_engine_cache(&magnet_eng);
                }
                magnet_updates += 1;
                let detail = match gate_u_init_opt {
                    Some(u_init) => format!("prev {gate_u_prev:+.4}, init {u_init:+.4}"),
                    None => format!("{gate_u_prev:+.4}"),
                };
                magnet_status = format!(" | magnet ACCEPT({detail})");
                telemetry.log(
                    TelemetryRecord::Event {
                        step: total_rl_steps,
                        epoch: Some(epoch_idx + 1),
                        elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        event_type: "magnet_accept".to_string(),
                        label: format!("Magnet Promoted #{magnet_updates} ({detail})"),
                        value: Some(gate_u),
                    },
                    1,
                )?;
            } else {
                magnet_updates_rejected += 1;
                let detail = match gate_u_init_opt {
                    Some(u_init) => format!("prev {gate_u_prev:+.4}, init {u_init:+.4}"),
                    None => format!("{gate_u_prev:+.4}"),
                };
                magnet_status = format!(" | magnet REJECT({detail})");
                telemetry.log(
                    TelemetryRecord::Event {
                        step: total_rl_steps,
                        epoch: Some(epoch_idx + 1),
                        elapsed_sec: elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        event_type: "magnet_reject".to_string(),
                        label: format!("Magnet Rejected ({detail})"),
                        value: Some(gate_u),
                    },
                    1,
                )?;
            }
        }

        // Periodic PFSP historical league snapshot (stripped public-only to save VRAM!)
        if need_snap {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let ema_pub = if ema_w.config.has_oracle_critic {
                ema_w.strip_oracle_critic()
            } else {
                ema_w.clone()
            };
            let snap_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_pub,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            league.add_snapshot(format!("rnad_ema_ep_{}", epoch_idx + 1), snap_eng);
        }

        let ep_secs = ep_t0.elapsed().as_secs_f64().max(1e-6);
        let session_secs = t_start.elapsed().as_secs_f64().max(1e-6);
        let tot_secs = elapsed_sec_offset + session_secs;
        let session_done = (epoch_idx + 1 - start_epoch).max(1) as f64;
        let eta_sec = session_secs * ((cfg.epochs - (epoch_idx + 1)) as f64) / session_done;

        // Save atomic `latest_ema.safetensors`, tail cooldown snapshots, & periodic full `--resume` bundle
        if let Some(dir) = &cfg.save_dir {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            std::fs::create_dir_all(dir)?;
            let latest_path = dir.join("latest_ema.safetensors");
            save_safetensors_atomic(ema_w, &latest_path, cfg.save_dtype, false)?;
            if need_tail {
                let tail_path = dir.join(format!("tail_epoch_{:04}.safetensors", epoch_idx + 1));
                save_safetensors_atomic(ema_w, &tail_path, cfg.save_dtype, false)?;
                if !tail_checkpoints_saved.contains(&tail_path) {
                    tail_checkpoints_saved.push(tail_path);
                }
                cap_saved_tail_checkpoints(&mut tail_checkpoints_saved, cfg.max_tail_checkpoints);
            }
            let need_ckpt = cfg.checkpoint_interval > 0
                && ((epoch_idx + 1) % cfg.checkpoint_interval == 0
                    || need_magnet
                    || epoch_idx + 1 == cfg.epochs);
            if need_ckpt {
                save_rl_checkpoint(
                    dir,
                    "train-v2-rnad",
                    &trainer,
                    Some(ema_w),
                    &magnet_eng,
                    fixed_eval_anchor_eng.as_deref(),
                    &league,
                    epoch_idx + 1,
                    total_games,
                    total_rl_steps,
                    magnet_updates,
                    magnet_updates_rejected,
                    warmup_unfreeze_logged,
                    entered_tail_logged,
                    tot_secs,
                    &tail_checkpoints_saved,
                    initial_metrics,
                    final_metrics,
                )?;
            }
        }
        let gps = (stats.games_completed as f64) / ep_secs;
        let phase_tag = if in_critic_warmup { " [warmup]" } else { "" };
        eprintln!(
            "[train-v2-rnad] ep {}/{}{} | {:.1} games/s | lr {:.2e} | pol {:.4} | v_pub {:.4} | v_ora {:.4} | kl {:.4} | ent {:.3} | clip {:.1}% | elo {:.1}{} | {:.1}s [sp {:.1}s + grad {:.1}s] (ETA {:.0}s)",
            epoch_idx + 1,
            cfg.epochs,
            phase_tag,
            gps,
            cur_lr,
            final_metrics.policy_loss,
            final_metrics.value_loss,
            final_metrics.oracle_value_loss,
            final_metrics.kl_div,
            final_metrics.policy_entropy,
            final_metrics.clip_fraction * 100.0,
            league.learner_elo(),
            magnet_status,
            ep_secs,
            sp_secs,
            grad_secs,
            eta_sec
        );
        telemetry.log(
            TelemetryRecord::Train {
                step: total_rl_steps,
                epoch: Some(epoch_idx + 1),
                total_target: Some(cfg.epochs),
                elapsed_sec: tot_secs,
                eta_sec: Some(eta_sec),
                lr: cur_lr,
                throughput: gps,
                total_games: Some(total_games),
                policy_loss: final_metrics.policy_loss,
                value_loss: final_metrics.value_loss,
                oracle_value_loss: Some(final_metrics.oracle_value_loss),
                table_value_loss: Some(final_metrics.table_value_loss),
                hl_gauss_loss: Some(final_metrics.hl_gauss_loss),
                aux_or_adv_loss: None,
                kl_div: Some(final_metrics.kl_div),
                policy_entropy: Some(final_metrics.policy_entropy),
                clip_fraction: Some(final_metrics.clip_fraction),
                grad_norm: final_metrics.grad_norm,
                top1_acc: None,
                val_policy_loss: None,
                learner_elo: Some(league.learner_elo()),
                in_warmup: in_critic_warmup,
            },
            1,
        )?;

        if need_eval && let Some(ref anchor_eng) = fixed_eval_anchor_eng {
            let ema_w = epoch_ema.as_ref().expect("epoch_ema exported");
            let ema_pub = if ema_w.config.has_oracle_critic {
                ema_w.strip_oracle_critic()
            } else {
                ema_w.clone()
            };
            let cand_eng = Arc::new(InferenceEngine::from_weights_on_device(
                ema_pub,
                cfg.use_cuda,
                cfg.cuda_device,
                cfg.use_bf16,
            )?);
            let cand_q = use_queues
                .then(|| BatchInferenceQueue::new(Arc::clone(&cand_eng), queue_max_b, 150));
            let cand_cli = match &cand_q {
                Some(q) => q.client(),
                None => BatchClient::direct(Arc::clone(&cand_eng)),
            };
            let base_cli = match &fixed_eval_queue {
                Some(q) => q.client(),
                None => BatchClient::direct(Arc::clone(anchor_eng)),
            };
            for (r_idx, (r_label, r_cfg)) in active_eval_rulesets.iter().enumerate() {
                let dup_cfg = DuplicateConfig {
                    num_wall_sets: cfg.eval_wall_sets,
                    ruleset: *r_cfg,
                    base_seed: (cfg.seed ^ 0xE7A1_2026_5EED)
                        .wrapping_add((r_idx as u64).wrapping_mul(10_007)),
                    gating: InferenceGatingConfig::default(),
                    ..DuplicateConfig::default()
                };
                let rep = evaluate_duplicate_4seat_distributed(
                    &cand_cli,
                    &base_cli,
                    &dup_cfg,
                    coordinator.as_ref(),
                );
                let dan = estimate_tenhou_phoenix_stable_dan(rep.rank_rates);
                eprintln!(
                    "[train-v2-rnad-eval] ep {}/{} [{}] | AIVAT Δu {:+.4} ± {:.4} (raw {:+.4}) | Tenhou AIVAT {:+.2} ± {:.2} pt ({:.2}d) | MS {:+.2} pt | ML {:+.2} pt | rank {:.4} | W/D/C/R {:.1}%/{:.1}%/{:.1}%/{:.1}%",
                    epoch_idx + 1,
                    cfg.epochs,
                    r_label,
                    rep.aivat_utility,
                    1.96 * rep.paired_se_aivat_utility,
                    rep.mean_utility,
                    rep.aivat_tenhou_7dan_pt_ev,
                    1.96 * rep.paired_se_aivat_tenhou_7dan_pt,
                    dan,
                    rep.majsoul_pt_ev,
                    rep.m_league_pt_ev,
                    rep.mean_rank,
                    rep.challenger_stats.win_rate * 100.0,
                    rep.challenger_stats.deal_in_rate * 100.0,
                    rep.challenger_stats.call_rate * 100.0,
                    rep.challenger_stats.riichi_rate * 100.0,
                );
                telemetry.log(
                    TelemetryRecord::from_duplicate_report(
                        total_rl_steps,
                        epoch_idx + 1,
                        elapsed_sec_offset + t_start.elapsed().as_secs_f64(),
                        r_label.clone(),
                        &rep,
                    ),
                    1,
                )?;
            }
        }
    }

    telemetry.flush_html()?;

    let final_ema = trainer.export_ema_weights();
    save_safetensors_atomic(
        &final_ema,
        &cfg.output_path,
        cfg.save_dtype,
        cfg.strip_oracle_on_output,
    )?;

    Ok(V2RnadReport {
        epochs_completed: start_epoch.max(cfg.epochs),
        total_games,
        total_rl_steps,
        warm_start_upgraded_from_v1,
        warm_start_max_logit_diff,
        magnet_updates,
        magnet_updates_rejected,
        final_learner_elo: league.learner_elo(),
        initial_metrics,
        final_metrics,
        tail_checkpoints_saved,
        output_path: cfg.output_path.clone(),
    })
}
