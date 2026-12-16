//! `janri-nn`: Dual-backend (`C++20 libtorch BF16/FP32` + zero-`libtorch.so` pure-Rust CPU)
//! neural network library for `Janri v1` and `Janri v2`, with native `.safetensors` I/O.

pub mod config;
pub mod graph_bias;
pub mod params;
pub mod pure_cpu;
pub mod safetensors_io;
#[cfg(feature = "libtorch")]
pub mod torch_backend;
pub mod train_types;

pub use config::{
    InferenceGatingConfig, InferenceOutput, LN_WAIT_POS_WEIGHT, ModelConfig, ModelGeneration,
};
pub use graph_bias::{
    EVENT_CROSS_REL_MATRIX, EVENT_SELF_REL_MATRIX, GRAPH_REL_MATRIX, NUM_EVENT_CROSS_RELATIONS,
    NUM_EVENT_SELF_RELATIONS, NUM_GRAPH_RELATIONS, compute_hl_gauss_target, hl_gauss_bin_center,
    tile_role_index,
};
pub use params::{JanriWeights, ParamGroupKind, ParamTensor};
pub use pure_cpu::{
    PureCpuEngine, apply_deal_in_risk_gating, apply_minogashi_gate, compute_masked_log_softmax,
};
pub use safetensors_io::SafetensorsDtype;
#[cfg(feature = "libtorch")]
pub use torch_backend::TorchEngine;
pub use train_types::{
    MpoBatch, MpoStepMetrics, OptimGroupConfig, OptimizerState, PureCpuSmokeTrainer, RlBatch,
    RlSampleView, RlStepMetrics, SlBatch, SlStepMetrics,
};

use anyhow::Result;
#[cfg(not(feature = "libtorch"))]
use anyhow::bail;
use janri_core::{LegalActionMask, RankWeights};
use janri_obs::{HandsOnlyOracleObs, PublicObs, TABLE_OBS_DIM};
use parking_lot::RwLock;

/// Thread-safe unified inference backend (`Send + Sync`) usable seamlessly by `janri-arena`,
/// `janri-search`, `janri-train`, and `janri-cli`.
pub enum InferenceEngine {
    /// Zero-external-dependency pure-Rust CPU backend (`--features pure-cpu`).
    PureCpu(RwLock<PureCpuEngine>),
    /// C++20 `<torch/torch.h>` `BF16/FP32` batched engine (`--features libtorch`).
    #[cfg(feature = "libtorch")]
    Torch(TorchEngine),
}

impl InferenceEngine {
    /// Always construct a pure-Rust zero-`libtorch.so` CPU inference engine.
    pub fn new_pure_cpu(weights: JanriWeights) -> Self {
        Self::PureCpu(RwLock::new(PureCpuEngine::new(weights)))
    }

    /// Construct the fastest compiled inference engine (`TorchEngine` when `libtorch` feature is active,
    /// otherwise `PureCpuEngine`) on default CUDA device `0` (or CPU).
    pub fn from_weights(weights: JanriWeights, use_cuda: bool, use_bf16: bool) -> Result<Self> {
        Self::from_weights_on_device(weights, use_cuda, 0, use_bf16)
    }

    /// Construct an `InferenceEngine` pinned to a specific `cuda_device` index (`0`-based).
    pub fn from_weights_on_device(
        weights: JanriWeights,
        use_cuda: bool,
        cuda_device: usize,
        use_bf16: bool,
    ) -> Result<Self> {
        #[cfg(feature = "libtorch")]
        {
            let eng = TorchEngine::new_infer_on_device(&weights, use_cuda, cuda_device, use_bf16)?;
            Ok(Self::Torch(eng))
        }
        #[cfg(not(feature = "libtorch"))]
        {
            let _ = (use_cuda, cuda_device, use_bf16);
            Ok(Self::new_pure_cpu(weights))
        }
    }

    /// Construct a sharded multi-device `InferenceEngine` across `cuda_devices`.
    pub fn from_weights_on_devices(
        weights: JanriWeights,
        use_cuda: bool,
        cuda_devices: &[usize],
        use_bf16: bool,
    ) -> Result<Self> {
        #[cfg(feature = "libtorch")]
        {
            let eng =
                TorchEngine::new_infer_on_devices(&weights, use_cuda, cuda_devices, use_bf16)?;
            Ok(Self::Torch(eng))
        }
        #[cfg(not(feature = "libtorch"))]
        {
            let _ = (use_cuda, cuda_devices, use_bf16);
            Ok(Self::new_pure_cpu(weights))
        }
    }

    /// Load `.safetensors` directly into an `InferenceEngine` on default CUDA device `0` (or CPU).
    pub fn load_safetensors(
        path: &std::path::Path,
        use_cuda: bool,
        use_bf16: bool,
    ) -> Result<Self> {
        Self::load_safetensors_on_device(path, use_cuda, 0, use_bf16)
    }

    /// Load `.safetensors` directly into an `InferenceEngine` pinned to `cuda_device`.
    pub fn load_safetensors_on_device(
        path: &std::path::Path,
        use_cuda: bool,
        cuda_device: usize,
        use_bf16: bool,
    ) -> Result<Self> {
        let weights = JanriWeights::load_safetensors(path)?;
        Self::from_weights_on_device(weights, use_cuda, cuda_device, use_bf16)
    }

    pub fn config(&self) -> ModelConfig {
        match self {
            Self::PureCpu(e) => e.read().config().clone(),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.config().clone(),
        }
    }

    pub fn export_weights(&self) -> JanriWeights {
        match self {
            Self::PureCpu(e) => e.read().weights.clone(),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.export_weights(),
        }
    }

    pub fn import_weights(&self, weights: &JanriWeights) -> Result<()> {
        match self {
            Self::PureCpu(e) => {
                *e.write() = PureCpuEngine::new(weights.clone());
                Ok(())
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.import_weights(weights),
        }
    }

    pub fn forward_single(
        &self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
    ) -> InferenceOutput {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .forward_single(pub_obs, ora_obs, legal_mask, rank_weights, gating)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => {
                let ora_slice = ora_obs.map(std::slice::from_ref);
                let mut vec = e.forward_batch(
                    std::slice::from_ref(pub_obs),
                    ora_slice,
                    std::slice::from_ref(&legal_mask),
                    std::slice::from_ref(&rank_weights),
                    gating,
                );
                vec.pop().expect("single batch has 1 output")
            }
        }
    }

    pub fn forward_batch(
        &self,
        pub_obs: &[PublicObs],
        ora_obs: Option<&[HandsOnlyOracleObs]>,
        legal_masks: &[LegalActionMask],
        rank_weights: &[RankWeights],
        gating: InferenceGatingConfig,
    ) -> Vec<InferenceOutput> {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .forward_batch(pub_obs, ora_obs, legal_masks, rank_weights, gating)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_batch(pub_obs, ora_obs, legal_masks, rank_weights, gating),
        }
    }

    /// Fast scoreboard-only evaluation of `TableValueHead` (`V_table(table_obs[48], Δw)` -> `table_v_dp[4]`).
    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        rank_weights: &[RankWeights],
    ) -> Vec<[f32; 4]> {
        match self {
            Self::PureCpu(e) => e.read().forward_table_values(table_obs_batch, rank_weights),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_table_values(table_obs_batch, rank_weights),
        }
    }
}

/// Unified training backend (`TorchEngine` full C++20 `libtorch` autograd when `--features libtorch`
/// is enabled; `PureCpuSmokeTrainer` fallback for zero-`libtorch.so` unit tests).
pub enum TrainEngine {
    #[cfg(feature = "libtorch")]
    Torch(TorchEngine),
    PureCpuSmoke(Box<PureCpuSmokeTrainer>),
}

impl TrainEngine {
    /// True iff compiled with `--features libtorch`.
    #[inline]
    pub const fn has_libtorch_feature() -> bool {
        cfg!(feature = "libtorch")
    }

    /// Construct a `TrainEngine` on default CUDA device `0` (or CPU).
    pub fn new(
        weights: &JanriWeights,
        optim_cfg: OptimGroupConfig,
        use_cuda: bool,
        use_bf16: bool,
        allow_pure_cpu_smoke: bool,
    ) -> Result<Self> {
        Self::new_on_devices(
            weights,
            optim_cfg,
            use_cuda,
            &[0],
            use_bf16,
            allow_pure_cpu_smoke,
        )
    }

    /// Construct a `TrainEngine` pinned to a single `cuda_device`.
    pub fn new_on_device(
        weights: &JanriWeights,
        optim_cfg: OptimGroupConfig,
        use_cuda: bool,
        cuda_device: usize,
        use_bf16: bool,
        allow_pure_cpu_smoke: bool,
    ) -> Result<Self> {
        Self::new_on_devices(
            weights,
            optim_cfg,
            use_cuda,
            std::slice::from_ref(&cuda_device),
            use_bf16,
            allow_pure_cpu_smoke,
        )
    }

    /// Construct a `TrainEngine` spanning one or more devices (`cuda_devices[0]` primary + `cuda_devices[1..]`
    /// data-parallel sub-batch replicas for Foundation SL & Offline MPO).
    pub fn new_on_devices(
        weights: &JanriWeights,
        optim_cfg: OptimGroupConfig,
        use_cuda: bool,
        cuda_devices: &[usize],
        use_bf16: bool,
        allow_pure_cpu_smoke: bool,
    ) -> Result<Self> {
        #[cfg(feature = "libtorch")]
        {
            let _ = allow_pure_cpu_smoke;
            Ok(Self::Torch(TorchEngine::new_on_devices(
                weights,
                optim_cfg,
                use_cuda,
                cuda_devices,
                use_bf16,
            )?))
        }
        #[cfg(not(feature = "libtorch"))]
        {
            let _ = (optim_cfg, use_cuda, cuda_devices, use_bf16);
            if !allow_pure_cpu_smoke {
                bail!(
                    "Full-backbone autograd training requires compiling with `--features libtorch` (or pass `allow_pure_cpu_smoke = true` for CPU smoke tests)."
                );
            }
            Ok(Self::PureCpuSmoke(Box::new(PureCpuSmokeTrainer::new(
                weights.clone(),
            ))))
        }
    }

    #[inline]
    pub const fn is_libtorch(&self) -> bool {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(_) => true,
            Self::PureCpuSmoke(_) => false,
        }
    }

    pub fn config(&self) -> &ModelConfig {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.config(),
            Self::PureCpuSmoke(e) => e.config(),
        }
    }

    pub fn export_weights(&self) -> JanriWeights {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.export_weights(),
            Self::PureCpuSmoke(e) => e.export_weights(),
        }
    }

    pub fn import_weights(&self, weights: &JanriWeights) -> Result<()> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.import_weights(weights),
            Self::PureCpuSmoke(e) => e.import_weights(weights),
        }
    }

    pub fn export_ema_weights(&self) -> JanriWeights {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.export_ema_weights(),
            Self::PureCpuSmoke(e) => e.export_ema_weights(),
        }
    }

    pub fn import_ema_weights(&self, weights: &JanriWeights) -> Result<()> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.import_ema_weights(weights),
            Self::PureCpuSmoke(e) => e.import_ema_weights(weights),
        }
    }

    pub fn export_optimizer_state(&self) -> OptimizerState {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.export_optimizer_state(),
            Self::PureCpuSmoke(e) => e.export_optimizer_state(),
        }
    }

    pub fn import_optimizer_state(&self, state: &OptimizerState) -> Result<()> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.import_optimizer_state(state),
            Self::PureCpuSmoke(e) => e.import_optimizer_state(state),
        }
    }

    pub fn set_param_lr_mults(&self, lr_mults: &[f64]) -> Result<()> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.set_param_lr_mults(lr_mults),
            Self::PureCpuSmoke(_) => {
                let _ = lr_mults;
                Ok(())
            }
        }
    }

    pub fn forward_batch(
        &self,
        pub_obs: &[PublicObs],
        ora_obs: Option<&[HandsOnlyOracleObs]>,
        legal_masks: &[LegalActionMask],
        rank_weights: &[RankWeights],
        gating: InferenceGatingConfig,
    ) -> Vec<InferenceOutput> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_batch(pub_obs, ora_obs, legal_masks, rank_weights, gating),
            Self::PureCpuSmoke(e) => {
                let cpu = PureCpuEngine::new(e.export_weights());
                cpu.forward_batch(pub_obs, ora_obs, legal_masks, rank_weights, gating)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_sl_step(
        &self,
        batch: &SlBatch,
        value_loss_coef: f32,
        wait_loss_coef: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
    ) -> SlStepMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.train_sl_step(
                batch,
                value_loss_coef,
                wait_loss_coef,
                base_lr,
                max_grad_norm,
                ema_decay,
            ),
            Self::PureCpuSmoke(e) => e.train_sl_step(
                batch,
                value_loss_coef,
                wait_loss_coef,
                base_lr,
                max_grad_norm,
                ema_decay,
            ),
        }
    }

    pub fn train_mpo_step(
        &self,
        batch: &MpoBatch,
        beta_mpo: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
    ) -> MpoStepMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.train_mpo_step(batch, beta_mpo, base_lr, max_grad_norm, ema_decay),
            Self::PureCpuSmoke(e) => {
                e.train_mpo_step(batch, beta_mpo, base_lr, max_grad_norm, ema_decay)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn train_rl_step(
        &self,
        batch: &RlBatch,
        clip_eps: f32,
        beta_kl: f32,
        oracle_critic_weight: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
    ) -> RlStepMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.train_rl_step(
                batch,
                clip_eps,
                beta_kl,
                oracle_critic_weight,
                base_lr,
                max_grad_norm,
                ema_decay,
            ),
            Self::PureCpuSmoke(e) => e.train_rl_step(
                batch,
                clip_eps,
                beta_kl,
                oracle_critic_weight,
                base_lr,
                max_grad_norm,
                ema_decay,
            ),
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use janri_core::{
        Action, DecisionPhase, GameState, KyokuState, NUM_ACTIONS, PlayerState, RulesetConfig,
    };
    use janri_obs::{OracleHandsView, permute_action_logits, permute_tile34};
    use janri_shanten::{HandCounts, Tile34};

    #[test]
    fn test_production_param_count_and_v1_to_v2_zero_loss_warmstart() {
        // Verify full production V1 parameter count (~20-30M range, exact clean structure)
        let full_v1 = JanriWeights::init(ModelConfig::v1_default(), 42);
        let total_p = full_v1.total_parameters();
        assert!(
            (18_000_000..35_000_000).contains(&total_p),
            "unexpected production V1 param count: {total_p}"
        );

        // Verify tiny_smoke V1 -> V2 zero-loss warm-start (`max|π_v2(Δw=0) - π_v1| < 1e-6`)
        let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 777);
        let v2_w = JanriWeights::upgrade_v1_to_v2(&v1_w, 888, true).unwrap();

        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 12345);
        let actor = match gs.kyoku.phase {
            DecisionPhase::SelfTurn { actor } => actor,
            _ => 0,
        };
        let pub_obs = PublicObs::encode(&gs.kyoku, actor);
        let ora_obs = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&gs.kyoku, actor));
        let mask = gs.kyoku.legal_actions(actor);

        let cpu_v1 = PureCpuEngine::new(v1_w.clone());
        let cpu_v2 = PureCpuEngine::new(v2_w.clone());

        let out1 = cpu_v1.forward_single(
            &pub_obs,
            None,
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let out2 = cpu_v2.forward_single(
            &pub_obs,
            Some(&ora_obs),
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );

        // Zero-sum ValueHead check: `sum(v_dp) == 0`
        let v_sum: f32 = out1.v_dp.iter().sum();
        assert!(v_sum.abs() < 1e-6, "v_dp must be zero-sum, got {v_sum}");

        // Policy-centered AdvHead check: `sum_a pi(a) * A(a) == 0`
        let adv_expect: f32 = (0..NUM_ACTIONS)
            .map(|a| out1.probs[a] * out1.advantages[a])
            .sum();
        assert!(
            adv_expect.abs() < 1e-6,
            "AdvHead must be policy-centered, got {adv_expect}"
        );

        // V1 -> V2 warm-start exact invariance at step 0 (even under OpenSkill weights due to zero-init AdaRMSNorm!)
        for a in 0..NUM_ACTIONS {
            let diff = (out1.policy_logits[a] - out2.policy_logits[a]).abs();
            assert!(
                diff < 1e-6,
                "V1->V2 warm-start logit mismatch at action {a}: {diff}"
            );
        }
        for r in 0..4 {
            assert!((out1.v_dp[r] - out2.v_dp[r]).abs() < 1e-6);
        }
        assert!(out2.oracle_v_dp.is_some());
        let ora_v = out2.oracle_v_dp.unwrap();
        let ora_sum: f32 = ora_v.iter().sum();
        assert!(ora_sum.abs() < 1e-6, "oracle_v_dp must also be zero-sum");
        for r in 0..4 {
            assert!(
                (ora_v[r] - out2.v_dp[r]).abs() < 1e-6,
                "step-0 zero-init residual OracleCritic must equal V_public identically!"
            );
        }

        // Verify `ensure_oracle_critic` re-attaches zero-init residual OracleCritic onto stripped V2 weights
        let mut stripped_v2 = v2_w.strip_oracle_critic();
        assert!(!stripped_v2.config.has_oracle_critic);
        assert!(stripped_v2.ensure_oracle_critic(999));
        assert!(stripped_v2.config.has_oracle_critic);
        assert_eq!(stripped_v2.tensors.len(), v2_w.tensors.len());
        let mixed_soup = JanriWeights::average_soup(&[&v2_w, &v2_w.strip_oracle_critic()]).unwrap();
        assert!(!mixed_soup.config.has_oracle_critic);

        // Verify `kan_select_head` dedicated routing (`at_kan_select = true` vs `false`)
        let mut pub_ks = pub_obs.clone();
        pub_ks.global[62] = 1.0;
        let out_ks = cpu_v1.forward_single(
            &pub_ks,
            None,
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let max_ks_diff = (0..34)
            .map(|t| (out1.policy_logits[t] - out_ks.policy_logits[t]).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_ks_diff > 1e-3,
            "kan_select_head must route 0..=33 independently when at_kan_select == true"
        );

        // Verify `.safetensors` F32 & BF16 save/load + `strip_oracle_critic`
        let tmp_dir = std::env::temp_dir().join("janri_nn_test_st");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let f32_path = tmp_dir.join("test_v2_f32.safetensors");
        let bf16_stripped_path = tmp_dir.join("test_v2_deploy_bf16.safetensors");

        v2_w.save_safetensors(&f32_path, SafetensorsDtype::F32, false)
            .unwrap();
        let reloaded_f32 = JanriWeights::load_safetensors(&f32_path).unwrap();
        assert!(reloaded_f32.config.has_oracle_critic);
        assert_eq!(reloaded_f32.tensors, v2_w.tensors);

        v2_w.save_safetensors(&bf16_stripped_path, SafetensorsDtype::BF16, true)
            .unwrap();
        let reloaded_deploy = JanriWeights::load_safetensors(&bf16_stripped_path).unwrap();
        assert!(!reloaded_deploy.config.has_oracle_critic);
        assert!(
            reloaded_deploy
                .get("v2.oracle_critic.head_fc2.weight")
                .is_none()
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_s3_suit_equivariance_end_to_end_v1_and_v2() {
        // Test full 12-layer-style architecture (`tiny_smoke` V2 with NON-ZERO `v2.act_eq` & `v2.cond` weights!)
        let mut v2_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 2026);
        // Activate ALL zero-init v2 gates/outputs (`act_eq`, `extra_stem`, `event_enc`, `table_value`, `hl_gauss`)
        // with non-zero weights AND populate rich multi-step events & melds so every new operator is S_3-verified!
        for name in [
            "v2.act_eq.chi_fc2.weight",
            "v2.act_eq.other_fc2.weight",
            "v2.extra_stem.tile_fc2.weight",
            "v2.extra_stem.glob_fc2.weight",
            "v2.event_enc.cross_out.weight",
            "v2.event_enc.layers.0.rel_bias",
            "v2.event_enc.layers.0.same_actor_bias",
            "v2.event_enc.layers.1.rel_bias",
            "v2.event_enc.cross_rel_bias",
            "v2.table_value.fc3.weight",
            "v2.hl_gauss.fc2.weight",
        ] {
            let pt = v2_w.get_mut(name).unwrap();
            for (k, v) in pt.data.iter_mut().enumerate() {
                *v = ((k as f32 + 1.0) * 0.037).sin() * 0.25;
            }
        }
        let engine = PureCpuEngine::new(v2_w);

        let perm = [1usize, 0, 2]; // Swap Manzu <-> Pinzu
        let h0_a = HandCounts::from_tenhou_str("23450m67p234s112z").unwrap();
        let h1_a = HandCounts::from_tenhou_str("123m2345p567s334z").unwrap();
        let h0_b = HandCounts::from_tenhou_str("67m23450p234s112z").unwrap();
        let h1_b = HandCounts::from_tenhou_str("2345m123p567s334z").unwrap();

        let mk_p = |hand: HandCounts| PlayerState {
            hand,
            is_ippatsu: true,
            ..Default::default()
        };

        let mut ks_a = KyokuState::new_from_stream(
            RulesetConfig::riichi_dev_openskill(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(1), // 2m dora marker
            [
                mk_p(h0_a),
                mk_p(h1_a),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks_a.push_public_event(3, janri_core::PublicEventKind::Tedashi, Tile34(0), false); // 1m -> 2m penchan sequence!
        ks_a.push_public_event(3, janri_core::PublicEventKind::Tedashi, Tile34(1), false);
        ks_a.push_public_event(1, janri_core::PublicEventKind::ChiLow, Tile34(9 + 2), true);
        ks_a.table_history[1] = janri_core::SeatGameHistory {
            rounds_played: 5,
            call_rounds: 3,
            riichi_rounds: 1,
            win_rounds: 2,
            deal_in_rounds: 1,
        };
        ks_a.phase = DecisionPhase::Claim {
            discarder: 3,
            tile: Tile34(4), // 5mr red-five discarded by Kamicha!
            is_aka: true,
            is_kakan: false,
            is_ankan: false,
        };

        let mut ks_b = KyokuState::new_from_stream(
            RulesetConfig::riichi_dev_openskill(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(9 + 1), // 2p dora marker
            [
                mk_p(h0_b),
                mk_p(h1_b),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks_b.push_public_event(3, janri_core::PublicEventKind::Tedashi, Tile34(9), false);
        ks_b.push_public_event(
            3,
            janri_core::PublicEventKind::Tedashi,
            Tile34(9 + 1),
            false,
        );
        ks_b.push_public_event(1, janri_core::PublicEventKind::ChiLow, Tile34(2), true);
        ks_b.table_history[1] = ks_a.table_history[1];
        ks_b.phase = DecisionPhase::Claim {
            discarder: 3,
            tile: Tile34(9 + 4), // 5pr red-five discarded by Kamicha!
            is_aka: true,
            is_kakan: false,
            is_ankan: false,
        };

        let pub_a = PublicObs::encode(&ks_a, 0);
        let pub_b = PublicObs::encode(&ks_b, 0);
        let mask_a = ks_a.legal_actions(0);
        let mask_b = ks_b.legal_actions(0);

        let out_a = engine.forward_single(
            &pub_a,
            None,
            mask_a,
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
        );
        let out_b = engine.forward_single(
            &pub_b,
            None,
            mask_b,
            RankWeights::OPENSKILL,
            InferenceGatingConfig::default(),
        );

        let permuted_logits_a = permute_action_logits(&out_a.policy_logits, perm);
        for a in 0..NUM_ACTIONS {
            let diff = (permuted_logits_a[a] - out_b.policy_logits[a]).abs();
            assert!(
                diff < 1e-5,
                "S_3 suit equivariance violated on action {a}: {} vs {} (diff={diff})",
                permuted_logits_a[a],
                out_b.policy_logits[a]
            );
        }
        for r in 0..4 {
            assert!((out_a.v_dp[r] - out_b.v_dp[r]).abs() < 1e-5);
            assert!((out_a.table_v_dp[r] - out_b.table_v_dp[r]).abs() < 1e-5);
        }
        assert!((out_a.kyoku_delta_ev - out_b.kyoku_delta_ev).abs() < 1e-3);
        for opp in 0..3 {
            for t in 0..34 {
                let pt = permute_tile34(t, perm);
                assert!(
                    (out_a.opp_wait_probs[opp][t] - out_b.opp_wait_probs[opp][pt]).abs() < 1e-5
                );
            }
        }
    }

    #[test]
    fn test_optim_schedules_and_pure_cpu_smoke_trainer() {
        let w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 99);
        let (lrs, wds) = OptimGroupConfig::online_rl().build_param_schedules(&w);
        assert_eq!(lrs.len(), w.tensors.len());
        assert_eq!(wds.len(), w.tensors.len());

        for (i, pt) in w.tensors.iter().enumerate() {
            if pt.name == "stem.tile_proj.weight" {
                let expected = 0.88_f64.powi(3); // tiny_smoke has 2 layers -> stem depth = 3
                assert!((lrs[i] - expected).abs() < 1e-9);
                assert_eq!(wds[i], 0.0);
            } else if pt.name == "value.fc1.weight" {
                assert!((lrs[i] - 8.0).abs() < 1e-9); // 1.2e-4 / 1.5e-5 = 8.0
                assert!((wds[i] - 1e-4).abs() < 1e-12);
            } else if pt.name == "v2.event_enc.cross_out.weight"
                || pt.name == "v2.extra_stem.tile_fc1.weight"
            {
                assert!(
                    (lrs[i] - 3.5).abs() < 1e-9,
                    "v2 side-branch {} must use 3.5x LR mult, got {}",
                    pt.name,
                    lrs[i]
                );
            } else if pt.name.contains("norm") {
                assert_eq!(wds[i], 0.0);
            }
        }

        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 555);
        let pub_obs = PublicObs::encode(&gs.kyoku, 0);
        let mask = LegalActionMask((1u64 << Action::HORA.0) | (1u64 << Action::PASS.0));

        let smoke = PureCpuSmokeTrainer::new(w);
        let mut batch = SlBatch::with_capacity(2, false);
        let mut target_pi = [0.0f32; NUM_ACTIONS];
        target_pi[Action::HORA.index()] = 1.0;
        batch.push(
            &pub_obs,
            RankWeights::TENHOU,
            mask,
            &target_pi,
            &[0.45, 0.05, -0.15, -0.35],
            &[[0.0; 34]; 3],
            None,
        );
        let m0 = smoke.train_sl_step(&batch, 1.0, 0.5, 1e-2, 1.0, 0.9);
        let m1 = smoke.train_sl_step(&batch, 1.0, 0.5, 1e-2, 1.0, 0.9);
        assert!(m1.policy_loss < m0.policy_loss);
        assert!(m1.value_loss < m0.value_loss);
        let ema_w = smoke.export_ema_weights();
        assert_ne!(
            ema_w.get("policy.special_fc2.bias").unwrap().data,
            smoke
                .export_weights()
                .get("policy.special_fc2.bias")
                .unwrap()
                .data
        );
    }

    #[test]
    fn test_minogashi_gate_and_genbutsu_reach_risk_gating() {
        let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 4242);
        // Force `AdvHead` to strongly prefer `PASS (45)` over `HORA (43)` so `minogashi_gate` triggers
        {
            let ab = w.get_mut("adv.special_fc2.bias").unwrap();
            ab.data[Action::PASS.index() - 37] = 2.0;
            ab.data[Action::HORA.index() - 37] = -2.0;
        }
        let cpu = PureCpuEngine::new(w.clone());

        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 999);
        let mut obs = PublicObs::encode(&gs.kyoku, 0);
        // Enable All-Last flag (`global[47] = 1.0`)
        obs.global[47] = 1.0;

        let mut mino_mask = LegalActionMask::EMPTY;
        mino_mask.set(Action::HORA);
        mino_mask.set(Action::PASS);

        let out_no_gate = cpu.forward_single(
            &obs,
            None,
            mino_mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let out_with_gate = cpu.forward_single(
            &obs,
            None,
            mino_mask,
            RankWeights::TENHOU,
            InferenceGatingConfig {
                deal_in_risk_penalty: 0.0,
                enable_all_last_minogashi_gate: true,
            },
        );
        assert!(
            out_with_gate.probs[Action::PASS.index()]
                > out_no_gate.probs[Action::PASS.index()] + 0.05,
            "minogashi_gate must increase probs[PASS]: before={} after={}",
            out_no_gate.probs[Action::PASS.index()],
            out_with_gate.probs[Action::PASS.index()]
        );
        let sum_p: f32 = mino_mask
            .iter()
            .map(|a| out_with_gate.probs[a.index()])
            .sum();
        assert!((sum_p - 1.0).abs() < 1e-6);

        // Verify `deal_in_risk_penalty` skips 100% safe Genbutsu (`ch 76..79`) and penalizes `Action::REACH (37)`!
        let mut risk_obs = obs.clone();
        // Tile 0 (`1m`) is 100% safe Genbutsu against all 3 opponents (`ch 76, 77, 78`); Tile 1 (`2m`) is NOT Genbutsu!
        for opp in 0..3 {
            risk_obs.spatial[(76 + opp) * 34] = 1.0;
            risk_obs.spatial[(76 + opp) * 34 + 1] = 0.0;
        }
        // Only Tile 1 (`2m`) is a legal riichi tenpai-discard (`ch 95`), so Reach must inherit Tile 1's risk!
        risk_obs.spatial[95 * 34 + 1] = 1.0;

        let mut risk_mask = LegalActionMask::EMPTY;
        risk_mask.set(Action(0));
        risk_mask.set(Action(1));
        risk_mask.set(Action::REACH);

        let base_out = cpu.forward_single(
            &risk_obs,
            None,
            risk_mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let gated_out = cpu.forward_single(
            &risk_obs,
            None,
            risk_mask,
            RankWeights::TENHOU,
            InferenceGatingConfig {
                deal_in_risk_penalty: 2.0,
                enable_all_last_minogashi_gate: false,
            },
        );
        assert!(
            (gated_out.policy_logits[0] - base_out.policy_logits[0]).abs() < 1e-6,
            "100% Genbutsu tile must have zero deal-in penalty"
        );
        assert!(
            gated_out.policy_logits[1] < base_out.policy_logits[1] - 1e-3,
            "non-genbutsu tile must be penalized by deal_in_risk_penalty"
        );
        assert!(
            (gated_out.policy_logits[Action::REACH.index()]
                - base_out.policy_logits[Action::REACH.index()]
                - (gated_out.policy_logits[1] - base_out.policy_logits[1]))
                .abs()
                < 1e-6,
            "Action::REACH must be penalized by the minimum risk over ch 95 tenpai discards"
        );

        #[cfg(feature = "libtorch")]
        {
            let torch_eng =
                TorchEngine::new(&w, OptimGroupConfig::online_rl(), false, false).unwrap();
            let t_mino = torch_eng.forward_batch(
                std::slice::from_ref(&obs),
                None,
                std::slice::from_ref(&mino_mask),
                &[RankWeights::TENHOU],
                InferenceGatingConfig {
                    deal_in_risk_penalty: 1.5,
                    enable_all_last_minogashi_gate: true,
                },
            );
            let c_mino = cpu.forward_single(
                &obs,
                None,
                mino_mask,
                RankWeights::TENHOU,
                InferenceGatingConfig {
                    deal_in_risk_penalty: 1.5,
                    enable_all_last_minogashi_gate: true,
                },
            );
            for a in 0..NUM_ACTIONS {
                assert!((t_mino[0].probs[a] - c_mino.probs[a]).abs() < 1e-5);
            }
        }
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_libtorch_vs_pure_cpu_parity_and_autograd_steps() {
        // When `CUDA_VISIBLE_DEVICES` is explicitly set to `""` or `"-1"`, CUDA must remain masked out.
        if matches!(
            std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
            Ok("") | Ok("-1")
        ) {
            assert!(
                !TorchEngine::cuda_is_available(),
                "CUDA must be invisible when CUDA_VISIBLE_DEVICES is explicitly empty or -1"
            );
        }

        // Test parity on V2 with NON-ZERO AdaRMSNorm, V2ExtraStem, EventHistory, TableValueHead, HL-Gauss & Action-Equivariant weights!
        let mut v2_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 31415);
        for name in [
            "v2.cond.blocks.0.gamma_beta.weight",
            "v2.cond.blocks.1.gamma_beta.weight",
            "v2.cond.final_and_pool.weight",
            "v2.cond.value_residual.weight",
            "v2.extra_stem.tile_fc2.weight",
            "v2.extra_stem.glob_fc2.weight",
            "v2.event_enc.cross_out.weight",
            "v2.event_enc.layers.0.rel_bias",
            "v2.event_enc.layers.0.same_actor_bias",
            "v2.event_enc.layers.1.rel_bias",
            "v2.event_enc.cross_rel_bias",
            "v2.table_value.fc3.weight",
            "v2.hl_gauss.fc2.weight",
            "v2.act_eq.chi_fc2.weight",
            "v2.act_eq.other_fc2.weight",
            "v2.oracle_critic.head_fc2.weight",
            "v2.oracle_critic.hlg_fc2.weight",
            "policy.aka_fc2.weight",
            "adv.tile_fc2.weight",
            "adv.special_fc2.weight",
        ] {
            let pt = v2_w.get_mut(name).unwrap();
            for (k, v) in pt.data.iter_mut().enumerate() {
                *v = ((k as f32 + 1.0) * 0.13).cos() * 0.2;
            }
        }

        let cpu_eng = PureCpuEngine::new(v2_w.clone());
        let torch_eng =
            TorchEngine::new(&v2_w, OptimGroupConfig::online_rl(), false, false).unwrap();
        let torch_ro = TorchEngine::new_infer(&v2_w, false, false).unwrap();
        assert_eq!(torch_ro.export_ema_weights().tensors, v2_w.tensors);
        assert!(!torch_eng.is_using_cuda());

        let mut gs1 = GameState::new(RulesetConfig::riichi_dev_openskill(), 1001);
        gs1.kyoku
            .push_public_event(0, janri_core::PublicEventKind::Tedashi, Tile34(2), false);
        gs1.kyoku
            .push_public_event(1, janri_core::PublicEventKind::ChiMid, Tile34(2), true);
        gs1.kyoku.push_public_event(
            1,
            janri_core::PublicEventKind::RiichiTedashi,
            Tile34(13),
            true,
        );
        let gs2 = GameState::new(RulesetConfig::m_league(), 2002);

        let mut pub1 = PublicObs::encode(&gs1.kyoku, 0);
        let ora1 = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&gs1.kyoku, 0));
        let mask1 = gs1.kyoku.legal_actions(0);

        // Test `at_kan_select = true` on item 2!
        let mut pub2 = PublicObs::encode(&gs2.kyoku, 0);
        pub2.global[62] = 1.0;
        pub1.spatial[90 * 34 + 5] = 1.0;
        pub1.spatial[91 * 34 + 6] = 1.0;
        pub1.spatial[91 * 34 + 7] = 1.0;
        let ora2 = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&gs2.kyoku, 0));
        let mut mask2 = LegalActionMask::EMPTY;
        mask2.set(Action(2));
        mask2.set(Action(15));

        let pubs = [pub1, pub2];
        let oras = [ora1, ora2];
        let masks = [mask1, mask2];
        let rws = [RankWeights::OPENSKILL, RankWeights::M_LEAGUE];

        let cpu_outs = cpu_eng.forward_batch(
            &pubs,
            Some(&oras),
            &masks,
            &rws,
            InferenceGatingConfig::default(),
        );
        let torch_outs = torch_eng.forward_batch(
            &pubs,
            Some(&oras),
            &masks,
            &rws,
            InferenceGatingConfig::default(),
        );

        for b in 0..2 {
            let tbl_slice = [pubs[b].table_obs];
            let rw_slice = [rws[b]];
            let cpu_tv = cpu_eng.forward_table_values(&tbl_slice, &rw_slice);
            let torch_tv = torch_eng.forward_table_values(&tbl_slice, &rw_slice);
            for r in 0..4 {
                assert!(
                    (cpu_tv[0][r] - torch_tv[0][r]).abs() < 1e-5
                        && (cpu_tv[0][r] - cpu_outs[b].table_v_dp[r]).abs() < 1e-5,
                    "forward_table_values parity mismatch at b={b} r={r}"
                );
            }
            for a in 0..NUM_ACTIONS {
                let d_logit = (cpu_outs[b].policy_logits[a] - torch_outs[b].policy_logits[a]).abs();
                assert!(
                    d_logit < 1e-5,
                    "batch {b} action {a} logit parity error: {d_logit}"
                );
                let d_prob = (cpu_outs[b].probs[a] - torch_outs[b].probs[a]).abs();
                assert!(
                    d_prob < 1e-5,
                    "batch {b} action {a} prob parity error: {d_prob}"
                );
                let d_adv = (cpu_outs[b].advantages[a] - torch_outs[b].advantages[a]).abs();
                assert!(
                    d_adv < 1e-5,
                    "batch {b} action {a} adv parity error: {d_adv}"
                );
            }
            for r in 0..4 {
                assert!((cpu_outs[b].v_dp[r] - torch_outs[b].v_dp[r]).abs() < 1e-5);
                assert!((cpu_outs[b].table_v_dp[r] - torch_outs[b].table_v_dp[r]).abs() < 1e-5);
                assert!(
                    (cpu_outs[b].oracle_v_dp.unwrap()[r] - torch_outs[b].oracle_v_dp.unwrap()[r])
                        .abs()
                        < 1e-5
                );
            }
            assert!(
                (cpu_outs[b].kyoku_delta_ev - torch_outs[b].kyoku_delta_ev).abs() < 0.5,
                "HL-Gauss kyoku_delta_ev mismatch: {} vs {}",
                cpu_outs[b].kyoku_delta_ev,
                torch_outs[b].kyoku_delta_ev
            );
            for opp in 0..3 {
                for t in 0..34 {
                    assert!(
                        (cpu_outs[b].opp_wait_probs[opp][t] - torch_outs[b].opp_wait_probs[opp][t])
                            .abs()
                            < 1e-5
                    );
                }
            }
        }

        // Now verify real C++20 libtorch autograd + LLRD AdamW training steps across SL, MPO, and R-NaD!
        // 1) Foundation SL step
        let mut sl_batch = SlBatch::with_capacity(2, false);
        let mut target_pi = [0.0f32; NUM_ACTIONS];
        let target_act = masks[0].first_action().unwrap().index();
        target_pi[target_act] = 1.0;
        sl_batch.push(
            &pubs[0],
            RankWeights::TENHOU,
            masks[0],
            &target_pi,
            &[0.30, 0.10, -0.10, -0.30],
            &[[0.0; 34]; 3],
            None,
        );
        let sm0 = torch_eng.train_sl_step(&sl_batch, 1.0, 0.5, 5e-4, 1.0, 0.9);
        let mut sm_last = sm0;
        for _ in 0..5 {
            sm_last = torch_eng.train_sl_step(&sl_batch, 1.0, 0.5, 5e-4, 1.0, 0.9);
        }
        assert!(sm0.grad_norm.is_finite() && sm0.grad_norm > 0.0);
        assert!(
            sm_last.policy_loss < sm0.policy_loss,
            "SL policy loss did not decrease: {} -> {}",
            sm0.policy_loss,
            sm_last.policy_loss
        );
        assert!(sm_last.value_loss < sm0.value_loss);

        // 2) Offline MPO step
        let mut mpo_batch = MpoBatch::with_capacity(1);
        mpo_batch.push(
            &pubs[0],
            RankWeights::TENHOU,
            masks[0],
            target_act,
            0.75,
            &[0.30, 0.10, -0.10, -0.30],
            &torch_outs[0].masked_log_probs,
        );
        let mm0 = torch_eng.train_mpo_step(&mpo_batch, 4.0, 3e-4, 1.0, 0.9);
        let mm1 = torch_eng.train_mpo_step(&mpo_batch, 4.0, 3e-4, 1.0, 0.9);
        assert!(mm0.grad_norm.is_finite() && mm0.grad_norm > 0.0);
        assert!(mm1.adv_loss < mm0.adv_loss);

        // 3) Online R-NaD + Dual-Head Critic step (including micro-followup `is_kl_active = false` check!)
        let post_mpo_out = torch_eng.forward_batch(
            &pubs[..1],
            Some(&oras[..1]),
            &masks[..1],
            &rws[..1],
            InferenceGatingConfig::default(),
        );
        let mut rl_micro = RlBatch::with_capacity(1, true);
        let mut shifted_ref = post_mpo_out[0].masked_log_probs;
        shifted_ref[target_act] -= 1.0;
        rl_micro.push(
            &pubs[0],
            Some(&oras[0]),
            RankWeights::OPENSKILL,
            masks[0],
            target_act,
            post_mpo_out[0].masked_log_probs[target_act],
            &shifted_ref,
            0.0,
            0.0,
            &[0.40, 0.10, -0.15, -0.35],
            true,
            false, // forced/inactive KL mask: KL penalty MUST be strictly 0!
        );
        let rm_micro = torch_eng.train_rl_step(&rl_micro, 0.18, 0.015, 0.5, 0.0, 1.0, 1.0);
        assert_eq!(
            rm_micro.kl_div, 0.0,
            "kl_active_mask=false step must incur zero KL penalty"
        );

        // Verify warmup_critic_epochs (`freeze_actor = true`) freezes Actor & updates Critic cleanly,
        // and unfreezing (`freeze_actor = false`) updates Actor with per-param `param_step[i]` without NaN/spike!
        let (warmup_lrs, _) =
            OptimGroupConfig::online_rl().build_param_schedules_for_phase(&v2_w, true);
        let (full_lrs, _) =
            OptimGroupConfig::online_rl().build_param_schedules_for_phase(&v2_w, false);
        torch_eng.set_param_lr_mults(&warmup_lrs).unwrap();
        let pre_warmup_w = torch_eng.export_weights();

        let mut rl_batch = RlBatch::with_capacity(1, true);
        rl_batch.push_v2(
            &pubs[0],
            Some(&oras[0]),
            RankWeights::OPENSKILL,
            masks[0],
            target_act,
            post_mpo_out[0].masked_log_probs[target_act],
            &post_mpo_out[0].masked_log_probs,
            1.25,
            0.12,
            &[0.40, 0.10, -0.15, -0.35],
            &[0.40, 0.10, -0.15, -0.35],
            8000.0,
            true,
            true,
        );
        let rw0 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.5, 5e-5, 1.0, 0.9);
        assert!(rw0.grad_norm.is_finite() && rw0.grad_norm > 0.0);
        let post_warmup_w = torch_eng.export_weights();
        assert_eq!(
            pre_warmup_w.get("policy.special_fc2.bias").unwrap().data,
            post_warmup_w.get("policy.special_fc2.bias").unwrap().data,
            "Actor must remain strictly frozen during warmup_critic_epochs"
        );
        assert_ne!(
            pre_warmup_w.get("value.fc2.bias").unwrap().data,
            post_warmup_w.get("value.fc2.bias").unwrap().data,
            "Critic must update during warmup_critic_epochs"
        );

        // Unfreeze Actor & test huge illegal logit (+200.0 on illegal action 44: Ryukyoku) for 0*inf NaN immunity!
        torch_eng.set_param_lr_mults(&full_lrs).unwrap();
        {
            let mut huge_illegal_w = torch_eng.export_weights();
            huge_illegal_w
                .get_mut("policy.special_fc2.bias")
                .unwrap()
                .data[44 - 37] = 200.0;
            torch_eng.import_weights(&huge_illegal_w).unwrap();
        }
        let rm0 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.5, 5e-5, 1.0, 0.9);
        let rm1 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.5, 5e-5, 1.0, 0.9);
        assert!(
            rm0.grad_norm.is_finite() && rm0.grad_norm > 0.0 && rm1.grad_norm.is_finite(),
            "backward pass must never NaN even with +200.0 illegal logit"
        );
        assert!(rm0.value_loss < rw0.value_loss && rm1.value_loss < rm0.value_loss);
        assert!(
            rm0.oracle_value_loss < rw0.oracle_value_loss
                && rm1.oracle_value_loss < rm0.oracle_value_loss
        );
        assert!(
            rm0.table_value_loss < rw0.table_value_loss
                && rm1.table_value_loss < rm0.table_value_loss,
            "TableValueHead loss did not decrease: {} -> {} -> {}",
            rw0.table_value_loss,
            rm0.table_value_loss,
            rm1.table_value_loss
        );
        assert!(
            rm0.hl_gauss_loss < rw0.hl_gauss_loss && rm1.hl_gauss_loss < rm0.hl_gauss_loss,
            "HL-Gauss loss did not decrease: {} -> {} -> {}",
            rw0.hl_gauss_loss,
            rm0.hl_gauss_loss,
            rm1.hl_gauss_loss
        );

        // Verify in-device EMA weights exported cleanly and differ from initial & live weights
        let ema_exported = torch_eng.export_ema_weights();
        let live_exported = torch_eng.export_weights();
        assert_ne!(
            ema_exported.get("value.fc2.bias").unwrap().data,
            live_exported.get("value.fc2.bias").unwrap().data
        );

        // Verify AdamW `export_optimizer_state` + `import_optimizer_state` produces bit-identical resumed steps!
        let optim_state = torch_eng.export_optimizer_state();
        assert!(optim_state.param_steps.iter().any(|&s| s > 0));
        let fresh_resumed =
            TorchEngine::new(&live_exported, OptimGroupConfig::online_rl(), false, false).unwrap();
        fresh_resumed.import_ema_weights(&ema_exported).unwrap();
        fresh_resumed.import_optimizer_state(&optim_state).unwrap();
        let _ = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.5, 5e-5, 1.0, 0.9);
        let _ = fresh_resumed.train_rl_step(&rl_batch, 0.18, 0.015, 0.5, 5e-5, 1.0, 0.9);
        assert_eq!(
            torch_eng
                .export_weights()
                .get("value.fc2.bias")
                .unwrap()
                .data,
            fresh_resumed
                .export_weights()
                .get("value.fc2.bias")
                .unwrap()
                .data,
            "resumed TorchEngine with imported AdamW state must match continuous run identically"
        );

        // 4) Reset the synthetic +200.0 bias probe, export trained weights back to `PureCpuEngine`, and verify `< 1e-5` parity STILL holds!
        let mut exported = torch_eng.export_weights();
        exported.get_mut("policy.special_fc2.bias").unwrap().data[44 - 37] = 0.0;
        torch_eng.import_weights(&exported).unwrap();
        let cpu_after = PureCpuEngine::new(exported);
        let c_out = cpu_after.forward_batch(
            &pubs,
            Some(&oras),
            &masks,
            &rws,
            InferenceGatingConfig::default(),
        );
        let t_out = torch_eng.forward_batch(
            &pubs,
            Some(&oras),
            &masks,
            &rws,
            InferenceGatingConfig::default(),
        );
        for a in 0..NUM_ACTIONS {
            assert!((c_out[0].policy_logits[a] - t_out[0].policy_logits[a]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_real_v1_checkpoint_upgrade_to_v2_if_present() {
        let ppo_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/janri_v1_ppo.safetensors");
        if !ppo_path.exists() {
            return;
        }
        let v1_w = JanriWeights::load_safetensors(&ppo_path).unwrap();
        assert_eq!(v1_w.config.generation, ModelGeneration::V1);
        let v2_w = JanriWeights::upgrade_v1_to_v2(&v1_w, 9001, true).unwrap();
        assert_eq!(v2_w.config.generation, ModelGeneration::V2);

        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 20261213);
        let pub_obs = PublicObs::encode(&gs.kyoku, 0);
        let mask = gs.kyoku.legal_actions(0);

        let eng_v1 = PureCpuEngine::new(v1_w);
        let eng_v2 = PureCpuEngine::new(v2_w);
        let out_v1 = eng_v1.forward_single(
            &pub_obs,
            None,
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let out_v2 = eng_v2.forward_single(
            &pub_obs,
            None,
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        for a in 0..NUM_ACTIONS {
            assert!(
                (out_v1.policy_logits[a] - out_v2.policy_logits[a]).abs() < 1e-6,
                "real janri_v1_ppo -> v2 warmstart logit drift on action {a}"
            );
        }
        for r in 0..4 {
            assert!((out_v1.v_dp[r] - out_v2.v_dp[r]).abs() < 1e-6);
        }
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_multi_device_data_parallel_sl_and_mpo_parity() {
        let init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2026);

        let mut pubs = Vec::new();
        let mut masks = Vec::new();
        for seed in 0..5u64 {
            let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 50_000 + seed);
            let actor = gs.kyoku.oya;
            pubs.push(PublicObs::encode(&gs.kyoku, actor));
            masks.push(gs.kyoku.legal_actions(actor));
        }
        let rws = vec![RankWeights::TENHOU; 5];

        // 1. Sharded multi-replica `forward_batch` (B = 5 across 2 replicas: 3 + 2 uneven split!)
        let single_inf = TorchEngine::new_infer_on_devices(&init_w, false, &[0], false).unwrap();
        let multi_inf = TorchEngine::new_infer_on_devices(&init_w, false, &[0, 1], false).unwrap();
        let out_s =
            single_inf.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
        let out_m =
            multi_inf.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
        assert_eq!(out_s.len(), 5);
        assert_eq!(out_m.len(), 5);
        for i in 0..5 {
            for a in 0..NUM_ACTIONS {
                assert!((out_s[i].policy_logits[a] - out_m[i].policy_logits[a]).abs() < 1e-5);
            }
            for r in 0..4 {
                assert!((out_s[i].v_dp[r] - out_m[i].v_dp[r]).abs() < 1e-5);
            }
        }

        // 2. 2-step multi-replica `train_sl_step` parity (B = 5 uneven split -> gradient average + AdamW + EMA + broadcast)
        let mut sl_batch = SlBatch::with_capacity(5, true);
        for i in 0..5 {
            let act = masks[i].first_action().unwrap().index();
            let mut t_pol = [0.0f32; NUM_ACTIONS];
            t_pol[act] = 1.0;
            let t_vdp = [0.25f32, 0.05, -0.10, -0.20];
            let t_wait = [[0.0f32; 34]; 3];
            let t_owns = [[0.0f32; 34]; 3];
            sl_batch.push(
                &pubs[i],
                RankWeights::TENHOU,
                masks[i],
                &t_pol,
                &t_vdp,
                &t_wait,
                Some(&t_owns),
            );
        }

        let eng_1 = TorchEngine::new_on_devices(
            &init_w,
            OptimGroupConfig::foundation_sl(),
            false,
            &[0],
            false,
        )
        .unwrap();
        let eng_2 = TorchEngine::new_on_devices(
            &init_w,
            OptimGroupConfig::foundation_sl(),
            false,
            &[0, 1],
            false,
        )
        .unwrap();

        for _ in 0..2 {
            let m1 = eng_1.train_sl_step(&sl_batch, 1.0, 0.5, 3e-4, 1.0, 0.99);
            let m2 = eng_2.train_sl_step(&sl_batch, 1.0, 0.5, 3e-4, 1.0, 0.99);
            assert!((m1.policy_loss - m2.policy_loss).abs() < 1e-5);
            assert!((m1.value_loss - m2.value_loss).abs() < 1e-5);
            assert!((m1.wait_loss - m2.wait_loss).abs() < 1e-5);
            assert!((m1.grad_norm - m2.grad_norm).abs() < 1e-4);
        }

        let w1 = eng_1.export_ema_weights();
        let w2 = eng_2.export_ema_weights();
        for (t1, t2) in w1.tensors.iter().zip(w2.tensors.iter()) {
            for (&a, &b) in t1.data.iter().zip(t2.data.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "multi-device SL EMA drift on {}: {a} vs {b}",
                    t1.name
                );
            }
        }

        // 3. 2-step multi-replica `train_mpo_step` parity
        let mut mpo_batch = MpoBatch::with_capacity(5);
        for i in 0..5 {
            let act = masks[i].first_action().unwrap().index();
            let t_vdp = [0.25f32, 0.05, -0.10, -0.20];
            mpo_batch.push(
                &pubs[i],
                RankWeights::TENHOU,
                masks[i],
                act,
                0.35,
                &t_vdp,
                &out_s[i].masked_log_probs,
            );
        }
        let mpo_1 = TorchEngine::new_on_devices(
            &init_w,
            OptimGroupConfig::offline_mpo(),
            false,
            &[0],
            false,
        )
        .unwrap();
        let mpo_2 = TorchEngine::new_on_devices(
            &init_w,
            OptimGroupConfig::offline_mpo(),
            false,
            &[0, 1],
            false,
        )
        .unwrap();
        for _ in 0..2 {
            let m1 = mpo_1.train_mpo_step(&mpo_batch, 4.0, 1.5e-4, 1.0, 0.99);
            let m2 = mpo_2.train_mpo_step(&mpo_batch, 4.0, 1.5e-4, 1.0, 0.99);
            assert!((m1.mpo_policy_loss - m2.mpo_policy_loss).abs() < 1e-5);
            assert!((m1.adv_loss - m2.adv_loss).abs() < 1e-5);
            assert!((m1.value_loss - m2.value_loss).abs() < 1e-5);
            let rel_gnorm_diff = (m1.grad_norm - m2.grad_norm).abs() / m1.grad_norm.max(1.0);
            assert!(
                rel_gnorm_diff < 1e-4,
                "MPO grad_norm mismatch: single={} vs multi={} (rel={rel_gnorm_diff})",
                m1.grad_norm,
                m2.grad_norm
            );
        }
        let mw1 = mpo_1.export_ema_weights();
        let mw2 = mpo_2.export_ema_weights();
        for (t1, t2) in mw1.tensors.iter().zip(mw2.tensors.iter()) {
            for (&a, &b) in t1.data.iter().zip(t2.data.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "multi-device MPO EMA drift on {}: {a} vs {b}",
                    t1.name
                );
            }
        }
    }

    #[test]
    fn test_rl_batch_parallel_padded_parity_and_llrd_grouped_adamw() {
        use janri_obs::OracleHandsView;

        let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg.has_oracle_critic = true;
        let init_w = JanriWeights::init(cfg, 2027);

        let mut pubs = Vec::new();
        let mut oras = Vec::new();
        let mut masks = Vec::new();
        for seed in 0..3u64 {
            let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 77_000 + seed);
            let actor = gs.kyoku.oya;
            pubs.push(PublicObs::encode(&gs.kyoku, actor));
            oras.push(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &gs.kyoku, actor,
            )));
            masks.push(gs.kyoku.legal_actions(actor));
        }

        let ref_lp = [-3.0f32; NUM_ACTIONS];
        let target_v = [0.30f32, 0.05, -0.10, -0.25];
        let term_v = [0.40f32, -0.05, -0.15, -0.20];

        let mut unpadded = RlBatch::with_capacity(3, true);
        for i in 0..3 {
            let act = masks[i].first_action().unwrap().index();
            let is_active = i != 1; // mix active (1.0) and forced (0.0) steps!
            unpadded.push_v2_weighted(
                &pubs[i],
                Some(&oras[i]),
                RankWeights::TENHOU,
                masks[i],
                act,
                -1.2,
                &ref_lp,
                0.25 * (i as f32 + 1.0),
                0.15 * (i as f32 + 1.0),
                &target_v,
                &term_v,
                2400.0 * (i as f32 - 1.0),
                0.5,
                is_active,
                is_active,
            );
        }

        let mut padded = RlBatch::with_capacity(768, true);
        padded.pack_v2_parallel(768, 3, true, |i| {
            let act = masks[i].first_action().unwrap().index();
            let is_active = i != 1;
            RlSampleView {
                pub_obs: &pubs[i],
                ora_obs: Some(&oras[i]),
                rank_weights: RankWeights::TENHOU,
                legal_mask: masks[i],
                action: act,
                old_log_prob: -1.2,
                ref_log_probs: &ref_lp,
                advantage: 0.25 * (i as f32 + 1.0),
                raw_advantage: 0.15 * (i as f32 + 1.0),
                target_v_dp: &target_v,
                terminal_v_dp: &term_v,
                kyoku_net_delta: 2400.0 * (i as f32 - 1.0),
                kyoku_step_weight: 0.5,
                is_actor_active: is_active,
                is_kl_active: is_active,
            }
        });
        assert_eq!(padded.batch_size, 768);

        // 1. PureCpuSmokeTrainer padded vs unpadded parity
        let cpu_a = PureCpuSmokeTrainer::new(init_w.clone());
        let cpu_b = PureCpuSmokeTrainer::new(init_w.clone());
        let cm_a = cpu_a.train_rl_step(&unpadded, 0.18, 0.02, 0.4, 1.5e-5, 1.0, 0.99);
        let cm_b = cpu_b.train_rl_step(&padded, 0.18, 0.02, 0.4, 1.5e-5, 1.0, 0.99);
        assert!((cm_a.policy_loss - cm_b.policy_loss).abs() < 1e-6);
        assert!((cm_a.value_loss - cm_b.value_loss).abs() < 1e-6);
        assert!((cm_a.kl_div - cm_b.kl_div).abs() < 1e-6);

        // 2. C++20 libtorch LLRD grouped `_foreach` AdamW + all 8 v2 loss terms padded vs unpadded parity
        #[cfg(feature = "libtorch")]
        {
            let optim_cfg = OptimGroupConfig {
                llrd_decay: 0.88,
                policy_lr_mult: 1.0,
                v2_side_lr_mult: 3.5,
                critic_lr_mult: 8.0,
                backbone_policy_wd_2d: 0.0,
                critic_wd_2d: 1e-4,
            };
            let t_a = TorchEngine::new_on_devices(&init_w, optim_cfg, false, &[0], false).unwrap();
            let t_b = TorchEngine::new_on_devices(&init_w, optim_cfg, false, &[0], false).unwrap();
            for _ in 0..2 {
                let ma = t_a.train_rl_step(&unpadded, 0.18, 0.02, 0.4, 1.5e-4, 1.0, 0.99);
                let mb = t_b.train_rl_step(&padded, 0.18, 0.02, 0.4, 1.5e-4, 1.0, 0.99);
                assert!((ma.policy_loss - mb.policy_loss).abs() < 1e-5);
                assert!((ma.value_loss - mb.value_loss).abs() < 1e-5);
                assert!((ma.oracle_value_loss - mb.oracle_value_loss).abs() < 1e-5);
                assert!((ma.table_value_loss - mb.table_value_loss).abs() < 1e-5);
                assert!((ma.hl_gauss_loss - mb.hl_gauss_loss).abs() < 1e-5);
                assert!((ma.kl_div - mb.kl_div).abs() < 1e-5);
                assert!((ma.grad_norm - mb.grad_norm).abs() < 1e-4);
            }
            let wa = t_a.export_weights();
            let wb = t_b.export_weights();
            for (ta, tb) in wa.tensors.iter().zip(wb.tensors.iter()) {
                for (&va, &vb) in ta.data.iter().zip(tb.data.iter()) {
                    assert!(
                        (va - vb).abs() < 1e-5,
                        "padded RlBatch LLRD drift on {}: {va} vs {vb}",
                        ta.name
                    );
                }
            }
        }
    }
}
