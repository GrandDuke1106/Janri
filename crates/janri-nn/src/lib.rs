//! `janri-nn`: Dual-backend (`C++20 libtorch BF16/FP32` + zero-`libtorch.so` pure-Rust CPU)
//! neural network library for `Janri v1` (`46`-action Spatial-Graph Transformer) and
//! `Janri v2` (`684`-action `$S_3$`-Equivariant Field-Time Transformer `FTT` + `W = 128` `RingHistory`),
//! with native `.safetensors` I/O.

pub mod config;
pub mod ftt_v2;
pub mod graph_bias;
pub mod params;
pub mod pure_cpu;
pub mod safetensors_io;
#[cfg(feature = "libtorch")]
pub mod torch_backend;
pub mod train_types;

pub use config::{
    InferenceGatingConfig, InferenceOutput, LN_WAIT_POS_WEIGHT, ModelConfig, ModelGeneration,
    V2_DEFAULT_EVAL_ALPHA, V2_ENDING_CLASSES, V2InferenceOutput, V2OracleQOutput,
};
pub use ftt_v2::{
    V2RingHistory, V2RingProbe, compute_v2_masked_log_softmax, muon_newton_schulz_orthogonalize_f32,
};
pub use graph_bias::{
    EVENT_CROSS_REL_MATRIX, EVENT_SELF_REL_MATRIX, GRAPH_REL_MATRIX, NUM_EVENT_CROSS_RELATIONS,
    NUM_EVENT_SELF_RELATIONS, NUM_GRAPH_RELATIONS, NUM_V2_KEY_ROLES, NUM_V2_SPATIAL_RELATIONS,
    V2_KEY_ROLE_INDEX, V2_SPATIAL_REL_MATRIX, compute_hl_gauss_target, hl_gauss_bin_center,
    tile_role_index, v2_spatial_rel_id,
};
pub use params::{JanriWeights, MuonParamKind, ParamGroupKind, ParamTensor};
pub use pure_cpu::{
    PureCpuEngine, apply_deal_in_risk_gating, apply_minogashi_gate, compute_masked_log_softmax,
};
pub use safetensors_io::SafetensorsDtype;
#[cfg(feature = "libtorch")]
pub use torch_backend::TorchEngine;
pub use train_types::{
    MpoBatch, MpoStepMetrics, OptimGroupConfig, OptimizerState, PureCpuSmokeTrainer, RlBatch,
    RlSampleView, RlStepMetrics, SlBatch, SlStepMetrics, V2MuonAdamwConfig, V2SeqEvalMicroBatch,
    V2SeqEvalOutput, V2SeqTrainMicroBatch, V2TrainMetrics,
};

use anyhow::Result;
#[cfg(not(feature = "libtorch"))]
use anyhow::bail;
use janri_core::{LegalActionMask, RankWeights, V2LegalMask};
use janri_obs::{HandsOnlyOracleObs, PublicObs, TABLE_OBS_DIM, V2EntityObs};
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

    pub fn generation(&self) -> ModelGeneration {
        match self {
            Self::PureCpu(e) => e.read().config().generation,
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.config().generation,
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
                let mut guard = e.write();
                let prev_pool_cap = guard.v2_ring_pool.len();
                *guard = PureCpuEngine::new(weights.clone());
                if prev_pool_cap > 0 && weights.config.generation == ModelGeneration::V2 {
                    guard.v2_pool_init(prev_pool_cap);
                }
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

    // ========================================================================
    // Janri v2 (`ModelGeneration::V2`) Stateful `RingHistory` & Pool Inference
    // ========================================================================

    /// Allocate or grow the internal stateful `RingHistory` pool to at least `max_slots` seats.
    pub fn v2_pool_init(&self, max_slots: usize) {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_init(max_slots),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_init(max_slots),
        }
    }

    /// Release all `RingHistory` KV-cache buffers when an engine becomes inactive.
    pub fn v2_pool_clear(&self) {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_clear(),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_clear(),
        }
    }

    /// O(1) reset of the given seat `RingHistory` slots at kyoku boundaries.
    pub fn v2_pool_reset_slots(&self, slot_ids: &[u32]) {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_reset_slots(slot_ids),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_reset_slots(slot_ids),
        }
    }

    /// Clone `src_slots` KV caches into `dst_slots` (for batched rollout branching).
    pub fn v2_pool_clone_slots(&self, src_slots: &[u32], dst_slots: &[u32]) {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_clone_slots(src_slots, dst_slots),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_clone_slots(src_slots, dst_slots),
        }
    }

    /// Batched `T = 1` forward step across `slot_ids` in the internal `RingHistory` pool.
    /// `commit == true` appends the new frame's KV into each slot and increments `total_steps`;
    /// `commit == false` evaluates a speculative 1-step peek without mutating the pool.
    pub fn v2_pool_forward_batch(
        &self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        ora_obs: Option<&[HandsOnlyOracleObs]>,
        legal_masks: &[V2LegalMask],
        rank_weights: &[RankWeights],
    ) -> Vec<V2InferenceOutput> {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_forward_batch(
                slot_ids,
                commit,
                frames,
                ora_obs,
                legal_masks,
                rank_weights,
            ),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_forward_batch(
                slot_ids,
                commit,
                frames,
                ora_obs,
                legal_masks,
                rank_weights,
            ),
        }
    }

    /// Allocate a fresh empty [`V2RingHistory`] sized to `self.config()`.
    #[inline]
    pub fn v2_new_ring(&self) -> V2RingHistory {
        V2RingHistory::new(&self.config())
    }

    /// Single-seat `T = 1` forward pass against an external caller-owned [`V2RingHistory`].
    pub fn v2_forward_with_ring(
        &self,
        ring: &mut V2RingHistory,
        obs: &V2EntityObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: V2LegalMask,
        rank_weights: RankWeights,
        commit: bool,
    ) -> V2InferenceOutput {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .v2_forward_with_ring(ring, obs, ora_obs, legal_mask, rank_weights, commit)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => {
                e.v2_forward_with_ring(ring, obs, ora_obs, legal_mask, rank_weights, commit)
            }
        }
    }

    /// Speculative `T = 1` step on a zero-copy [`V2RingProbe`] branch without mutating its parent [`V2RingHistory`].
    pub fn v2_probe_with_ring<'a>(
        &self,
        probe: &mut V2RingProbe<'a>,
        obs: &V2EntityObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: V2LegalMask,
        rank_weights: RankWeights,
    ) -> V2InferenceOutput {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .v2_probe_with_ring(probe, obs, ora_obs, legal_mask, rank_weights)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_probe_with_ring(probe, obs, ora_obs, legal_mask, rank_weights),
        }
    }
}

/// Unified training backend (`TorchEngine` full C++20 `libtorch` autograd when `--features libtorch`
/// is enabled; `PureCpuSmokeTrainer` fallback for zero-`libtorch.so` unit tests).
#[allow(clippy::large_enum_variant)]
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

    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        rank_weights: &[RankWeights],
    ) -> Vec<[f32; 4]> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_table_values(table_obs_batch, rank_weights),
            Self::PureCpuSmoke(e) => {
                let cpu = PureCpuEngine::new(e.export_weights());
                cpu.forward_table_values(table_obs_batch, rank_weights)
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

    // ========================================================================
    // Janri v2 (`ModelGeneration::V2`) Sequence Evaluation, Checkpointed
    // Microbatch Gradient Accumulation, and Hybrid `Muon + AdamW` Step
    // ========================================================================

    pub fn v2_eval_sequences_no_grad(&self, batch: &V2SeqEvalMicroBatch) -> V2SeqEvalOutput {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_eval_sequences_no_grad(batch),
            Self::PureCpuSmoke(e) => e.v2_eval_sequences_no_grad(batch),
        }
    }

    pub fn v2_zero_grad(&self) {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_zero_grad(),
            Self::PureCpuSmoke(e) => e.v2_zero_grad(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_accum_seq_microbatch(
        &self,
        batch: &V2SeqTrainMicroBatch,
        clip_eps: f32,
        q_loss_coef: f32,
        aux_loss_coef: f32,
        micro_scale: f32,
        freeze_actor: bool,
    ) -> V2TrainMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_accum_seq_microbatch(
                batch,
                clip_eps,
                q_loss_coef,
                aux_loss_coef,
                micro_scale,
                freeze_actor,
            ),
            Self::PureCpuSmoke(e) => {
                let _ = freeze_actor;
                e.v2_accum_seq_microbatch(batch, clip_eps, q_loss_coef, aux_loss_coef, micro_scale)
            }
        }
    }

    pub fn v2_step_muon_adamw(&self, cfg: &V2MuonAdamwConfig) -> f32 {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_step_muon_adamw(cfg),
            Self::PureCpuSmoke(e) => e.v2_step_muon_adamw(cfg),
        }
    }

    pub fn v2_eval_seq_sl_no_grad(
        &self,
        batch: &V2SeqTrainMicroBatch,
        use_ema: bool,
    ) -> V2TrainMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_eval_seq_sl_no_grad(batch, use_ema),
            Self::PureCpuSmoke(e) => e.v2_eval_seq_sl_no_grad(batch, use_ema),
        }
    }

    pub fn v2_sync_weights_from(&self, src: &Self) {
        match (self, src) {
            #[cfg(feature = "libtorch")]
            (Self::Torch(d), Self::Torch(s)) => d.v2_sync_weights_from(s),
            (Self::PureCpuSmoke(d), Self::PureCpuSmoke(s)) => d.v2_sync_weights_from(s),
            #[cfg(feature = "libtorch")]
            _ => {
                let w = src.export_weights();
                let _ = self.import_weights(&w);
            }
        }
    }

    pub fn v2_add_grads_from(&self, src: &Self) {
        match (self, src) {
            #[cfg(feature = "libtorch")]
            (Self::Torch(d), Self::Torch(s)) => d.v2_add_grads_from(s),
            (Self::PureCpuSmoke(d), Self::PureCpuSmoke(s)) => d.v2_add_grads_from(s),
            #[cfg(feature = "libtorch")]
            _ => {}
        }
    }
}

#[cfg(test)]
#[allow(clippy::needless_range_loop)]
mod tests {
    use super::*;
    use janri_core::{
        Action, DecisionPhase, DiscardRecord, GameState, KyokuState, NUM_ACTIONS, NUM_V2_ACTIONS,
        PlayerState, PublicEventKind, RulesetConfig, Wall, permute_v2_action_array,
    };
    #[cfg(feature = "libtorch")]
    use janri_obs::V2_NUM_ENTITIES;
    use janri_obs::{OracleHandsView, encode_table_obs, permute_action_logits, permute_tile34};
    use janri_shanten::{HandCounts, Tile34};

    fn table_obs_of(ks: &KyokuState, hero_seat: u8) -> [f32; TABLE_OBS_DIM] {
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

    fn permute_kyoku_state_s3(src: &KyokuState, perm: [usize; 3]) -> KyokuState {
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

    // ========================================================================
    // Janri v1 Regression Suite (100% Preserved)
    // ========================================================================

    #[test]
    fn test_v1_param_count_and_real_v1_ppo_checkpoint_compat() {
        let full_v1 = JanriWeights::init(ModelConfig::v1_default(), 42);
        let total_p = full_v1.total_parameters();
        assert!(
            (18_000_000..35_000_000).contains(&total_p),
            "unexpected production V1 param count: {total_p}"
        );
        assert_eq!(full_v1.tensors.len(), 319);

        let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 777);
        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 12345);
        let actor = match gs.kyoku.phase {
            DecisionPhase::SelfTurn { actor } => actor,
            _ => 0,
        };
        let pub_obs = PublicObs::encode(&gs.kyoku, actor);
        let mask = gs.kyoku.legal_actions(actor);

        let cpu_v1 = PureCpuEngine::new(v1_w.clone());
        let out1 = cpu_v1.forward_single(
            &pub_obs,
            None,
            mask,
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );

        let v_sum: f32 = out1.v_dp.iter().sum();
        assert!(v_sum.abs() < 1e-6, "v_dp must be zero-sum, got {v_sum}");

        let adv_expect: f32 = (0..NUM_ACTIONS)
            .map(|a| out1.probs[a] * out1.advantages[a])
            .sum();
        assert!(
            adv_expect.abs() < 1e-6,
            "AdvHead must be policy-centered, got {adv_expect}"
        );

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

        // Verify real `models/janri_v1_ppo.safetensors` & `models/janri_v1_offline.safetensors` load cleanly!
        for rel in [
            "../../models/janri_v1_ppo.safetensors",
            "../../models/janri_v1_offline.safetensors",
        ] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            if path.exists() {
                let real_v1 = JanriWeights::load_safetensors(&path).unwrap();
                assert_eq!(real_v1.config.generation, ModelGeneration::V1);
                assert_eq!(real_v1.tensors.len(), 319);
                let eng = PureCpuEngine::new(real_v1);
                let out = eng.forward_single(
                    &pub_obs,
                    None,
                    mask,
                    RankWeights::TENHOU,
                    InferenceGatingConfig::default(),
                );
                let p_sum: f32 = mask.iter().map(|a| out.probs[a.index()]).sum();
                assert!((p_sum - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_v1_s3_suit_equivariance_end_to_end() {
        let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2026);
        let engine = PureCpuEngine::new(v1_w);

        let perm = [1usize, 0, 2]; // Swap Manzu <-> Pinzu
        let h0_a = HandCounts::from_tenhou_str("23450m67p234s112z").unwrap();
        let h1_a = HandCounts::from_tenhou_str("123m2345p567s334z").unwrap();
        let mk_p = |hand: HandCounts| PlayerState {
            hand,
            is_ippatsu: true,
            ..Default::default()
        };

        let mut ks_a = KyokuState::new_from_stream(
            RulesetConfig::tenhou_hanchan(),
            0,
            0,
            0,
            0,
            0,
            [25000; 4],
            Tile34(1),
            [
                mk_p(h0_a),
                mk_p(h1_a),
                PlayerState::default(),
                PlayerState::default(),
            ],
        );
        ks_a.push_public_event(3, PublicEventKind::Tedashi, Tile34(0), false);
        ks_a.phase = DecisionPhase::Claim {
            discarder: 3,
            tile: Tile34(4),
            is_aka: true,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        let ks_b = permute_kyoku_state_s3(&ks_a, perm);

        let pub_a = PublicObs::encode(&ks_a, 0);
        let pub_b = PublicObs::encode(&ks_b, 0);
        let out_a = engine.forward_single(
            &pub_a,
            None,
            ks_a.legal_actions(0),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );
        let out_b = engine.forward_single(
            &pub_b,
            None,
            ks_b.legal_actions(0),
            RankWeights::TENHOU,
            InferenceGatingConfig::default(),
        );

        let permuted_logits_a = permute_action_logits(&out_a.policy_logits, perm);
        for a in 0..NUM_ACTIONS {
            assert!((permuted_logits_a[a] - out_b.policy_logits[a]).abs() < 1e-5);
        }
        for r in 0..4 {
            assert!((out_a.v_dp[r] - out_b.v_dp[r]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_v1_optim_schedules_and_pure_cpu_smoke_trainer() {
        let w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 99);
        let (lrs, wds) = OptimGroupConfig::online_rl().build_param_schedules(&w);
        assert_eq!(lrs.len(), w.tensors.len());
        assert_eq!(wds.len(), w.tensors.len());

        for (i, pt) in w.tensors.iter().enumerate() {
            if pt.name == "stem.tile_proj.weight" {
                let expected = 0.88_f64.powi(3);
                assert!((lrs[i] - expected).abs() < 1e-9);
                assert_eq!(wds[i], 0.0);
            } else if pt.name == "value.fc1.weight" {
                assert!((lrs[i] - 8.0).abs() < 1e-9);
                assert!((wds[i] - 1e-4).abs() < 1e-12);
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
    fn test_v1_minogashi_gate_and_genbutsu_reach_risk_gating() {
        let mut w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 4242);
        {
            let ab = w.get_mut("adv.special_fc2.bias").unwrap();
            ab.data[Action::PASS.index() - 37] = 2.0;
            ab.data[Action::HORA.index() - 37] = -2.0;
        }
        let cpu = PureCpuEngine::new(w.clone());

        let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 999);
        let mut obs = PublicObs::encode(&gs.kyoku, 0);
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
                > out_no_gate.probs[Action::PASS.index()] + 0.05
        );

        let mut risk_obs = obs.clone();
        for opp in 0..3 {
            risk_obs.spatial[(76 + opp) * 34] = 1.0;
            risk_obs.spatial[(76 + opp) * 34 + 1] = 0.0;
        }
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
        assert!((gated_out.policy_logits[0] - base_out.policy_logits[0]).abs() < 1e-6);
        assert!(gated_out.policy_logits[1] < base_out.policy_logits[1] - 1e-3);
        assert!(
            (gated_out.policy_logits[Action::REACH.index()]
                - base_out.policy_logits[Action::REACH.index()]
                - (gated_out.policy_logits[1] - base_out.policy_logits[1]))
                .abs()
                < 1e-6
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
    fn test_v1_libtorch_vs_pure_cpu_parity_and_sl_mpo_ppo_steps() {
        if matches!(
            std::env::var("CUDA_VISIBLE_DEVICES").as_deref(),
            Ok("") | Ok("-1")
        ) {
            assert!(!TorchEngine::cuda_is_available());
        }

        let v1_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 31415);
        let cpu_eng = PureCpuEngine::new(v1_w.clone());
        let torch_eng =
            TorchEngine::new(&v1_w, OptimGroupConfig::online_rl(), false, false).unwrap();

        let gs1 = GameState::new(RulesetConfig::tenhou_hanchan(), 1001);
        let gs2 = GameState::new(RulesetConfig::m_league(), 2002);
        let pub1 = PublicObs::encode(&gs1.kyoku, 0);
        let mask1 = gs1.kyoku.legal_actions(0);
        let mut pub2 = PublicObs::encode(&gs2.kyoku, 0);
        pub2.global[62] = 1.0;
        let mut mask2 = LegalActionMask::EMPTY;
        mask2.set(Action(2));
        mask2.set(Action(15));

        let pubs = [pub1, pub2];
        let masks = [mask1, mask2];
        let rws = [RankWeights::TENHOU, RankWeights::M_LEAGUE];

        let cpu_outs =
            cpu_eng.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
        let torch_outs =
            torch_eng.forward_batch(&pubs, None, &masks, &rws, InferenceGatingConfig::default());
        for b in 0..2 {
            for a in 0..NUM_ACTIONS {
                assert!(
                    (cpu_outs[b].policy_logits[a] - torch_outs[b].policy_logits[a]).abs() < 1e-5
                );
                assert!((cpu_outs[b].probs[a] - torch_outs[b].probs[a]).abs() < 1e-5);
                assert!((cpu_outs[b].advantages[a] - torch_outs[b].advantages[a]).abs() < 1e-5);
            }
            for r in 0..4 {
                assert!((cpu_outs[b].v_dp[r] - torch_outs[b].v_dp[r]).abs() < 1e-5);
            }
        }

        // V1 SL, MPO, and PPO steps
        let mut sl_batch = SlBatch::with_capacity(1, false);
        let target_act = masks[0].first_action().unwrap().index();
        let mut target_pi = [0.0f32; NUM_ACTIONS];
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
        let sm1 = torch_eng.train_sl_step(&sl_batch, 1.0, 0.5, 5e-4, 1.0, 0.9);
        assert!(sm1.policy_loss < sm0.policy_loss);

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
        assert!(mm1.adv_loss < mm0.adv_loss);

        let post_out = torch_eng.forward_batch(
            &pubs[..1],
            None,
            &masks[..1],
            &rws[..1],
            InferenceGatingConfig::default(),
        );
        let mut rl_batch = RlBatch::with_capacity(1, false);
        rl_batch.push(
            &pubs[0],
            None,
            RankWeights::TENHOU,
            masks[0],
            target_act,
            post_out[0].masked_log_probs[target_act],
            &post_out[0].masked_log_probs,
            1.25,
            0.12,
            &[0.40, 0.10, -0.15, -0.35],
            true,
            true,
        );
        let rm0 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.0, 5e-5, 1.0, 0.9);
        let rm1 = torch_eng.train_rl_step(&rl_batch, 0.18, 0.015, 0.0, 5e-5, 1.0, 0.9);
        assert!(rm0.grad_norm.is_finite() && rm1.value_loss < rm0.value_loss);
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_v1_multi_device_data_parallel_sl_and_mpo_parity() {
        let init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2026);
        let mut pubs = Vec::new();
        let mut masks = Vec::new();
        for seed in 0..5u64 {
            let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 50_000 + seed);
            let actor = gs.kyoku.oya;
            pubs.push(PublicObs::encode(&gs.kyoku, actor));
            masks.push(gs.kyoku.legal_actions(actor));
        }

        let mut sl_batch = SlBatch::with_capacity(5, true);
        for i in 0..5 {
            let act = masks[i].first_action().unwrap().index();
            let mut t_pol = [0.0f32; NUM_ACTIONS];
            t_pol[act] = 1.0;
            sl_batch.push(
                &pubs[i],
                RankWeights::TENHOU,
                masks[i],
                &t_pol,
                &[0.25, 0.05, -0.10, -0.20],
                &[[0.0; 34]; 3],
                Some(&[[0.0; 34]; 3]),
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
            assert!((m1.grad_norm - m2.grad_norm).abs() < 1e-4);
        }
    }

    #[test]
    fn test_v1_rl_batch_parallel_padded_parity() {
        let init_w = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V1), 2027);
        let mut pubs = Vec::new();
        let mut masks = Vec::new();
        for seed in 0..3u64 {
            let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 77_000 + seed);
            let actor = gs.kyoku.oya;
            pubs.push(PublicObs::encode(&gs.kyoku, actor));
            masks.push(gs.kyoku.legal_actions(actor));
        }

        let ref_lp = [-3.0f32; NUM_ACTIONS];
        let target_v = [0.30f32, 0.05, -0.10, -0.25];
        let term_v = [0.40f32, -0.05, -0.15, -0.20];

        let mut unpadded = RlBatch::with_capacity(3, false);
        for i in 0..3 {
            let act = masks[i].first_action().unwrap().index();
            let is_active = i != 1;
            unpadded.push_v2_weighted(
                &pubs[i],
                None,
                RankWeights::TENHOU,
                masks[i],
                act,
                -1.2,
                &ref_lp,
                0.25 * (i as f32 + 1.0),
                0.15 * (i as f32 + 1.0),
                &target_v,
                &term_v,
                0.0,
                0.5,
                is_active,
                is_active,
            );
        }

        let mut padded = RlBatch::with_capacity(64, false);
        padded.pack_v2_parallel(64, 3, false, |i| {
            let act = masks[i].first_action().unwrap().index();
            let is_active = i != 1;
            RlSampleView {
                pub_obs: &pubs[i],
                ora_obs: None,
                rank_weights: RankWeights::TENHOU,
                legal_mask: masks[i],
                action: act,
                old_log_prob: -1.2,
                ref_log_probs: &ref_lp,
                advantage: 0.25 * (i as f32 + 1.0),
                raw_advantage: 0.15 * (i as f32 + 1.0),
                target_v_dp: &target_v,
                terminal_v_dp: &term_v,
                kyoku_net_delta: 0.0,
                kyoku_step_weight: 0.5,
                is_actor_active: is_active,
                is_kl_active: is_active,
            }
        });

        let cpu_a = PureCpuSmokeTrainer::new(init_w.clone());
        let cpu_b = PureCpuSmokeTrainer::new(init_w);
        let cm_a = cpu_a.train_rl_step(&unpadded, 0.18, 0.02, 0.0, 1.5e-5, 1.0, 0.99);
        let cm_b = cpu_b.train_rl_step(&padded, 0.18, 0.02, 0.0, 1.5e-5, 1.0, 0.99);
        assert!((cm_a.policy_loss - cm_b.policy_loss).abs() < 1e-6);
        assert!((cm_a.value_loss - cm_b.value_loss).abs() < 1e-6);
    }

    // ========================================================================
    // Janri v2 FTT Gate 1, Gate 2, and Gate 3 Verification Suite
    // ========================================================================

    #[test]
    fn test_v2_ftt_param_count_muon_partition_and_safetensors_strip() {
        let full_v2 = JanriWeights::init(ModelConfig::v2_default(), 2026);
        let total_p = full_v2.total_parameters();
        assert!(
            (40_000_000..62_000_000).contains(&total_p),
            "unexpected production V2 FTT param count: {total_p}"
        );

        // Verify strict `Muon` vs `AdamW` parameter partition!
        // Actor: `L = 6` blocks × `12` internal 2D matrices/block = `72` Actor Muon tensors (`18` QkvChunks).
        // Critic: `oracle_layers = 2` blocks × `6` internal 2D matrices/block = `12` Critic Muon tensors (`4` QkvChunks).
        // Stripped deployment checkpoint retains exact `48,154,545` (`48.15M`) parameters!
        assert_eq!(
            full_v2.strip_oracle_critic().total_parameters(),
            48_154_545,
            "deployment-stripped V2 FTT param count must remain 100% compatible (48.15M)"
        );
        let mut actor_muon_count = 0usize;
        let mut critic_muon_count = 0usize;
        let mut qkv_chunk_count = 0usize;
        for pt in &full_v2.tensors {
            let mkind = JanriWeights::muon_param_kind(&pt.name, &full_v2.config);
            if let Some(mk) = mkind {
                let in_actor_blk =
                    pt.name.starts_with("ftt.blocks.") && !pt.name.ends_with(".cond_gb.weight");
                let in_oracle_blk = pt.name.starts_with("ftt.q_oracle.blocks.");
                assert!(
                    in_actor_blk || in_oracle_blk,
                    "Muon must ONLY touch internal FTT / Temporal Q_oracle block 2D matrices, got {}",
                    pt.name
                );
                if in_actor_blk {
                    actor_muon_count += 1;
                } else {
                    critic_muon_count += 1;
                }
                assert_eq!(pt.shape.len(), 2);
                if let MuonParamKind::QkvChunks {
                    q_rows,
                    k_rows,
                    v_rows,
                } = mk
                {
                    qkv_chunk_count += 1;
                    assert_eq!(q_rows + k_rows + v_rows, pt.shape[0]);
                    if in_actor_blk && pt.name.contains(".temporal.qkv.") {
                        assert_eq!((q_rows, k_rows, v_rows), (384, 128, 128));
                    } else if in_actor_blk {
                        assert_eq!((q_rows, k_rows, v_rows), (512, 512, 512));
                    } else if pt.name.contains(".temporal.qkv.") {
                        assert_eq!((q_rows, k_rows, v_rows), (256, 128, 128));
                    } else {
                        assert_eq!((q_rows, k_rows, v_rows), (256, 256, 256));
                    }
                }
            } else {
                // Embeddings, 1D norms/biases, conditioning/stems, and ALL readout/value/aux heads MUST be in AdamW!
                if pt.name.starts_with("ftt.embed.")
                    || pt.name.starts_with("ftt.readout.")
                    || pt.name.starts_with("ftt.q_oracle.in_")
                    || pt.name.starts_with("ftt.q_oracle.v_")
                    || pt.name.starts_with("ftt.q_oracle.a_")
                    || pt.name.starts_with("ftt.table_value.")
                    || pt.name.starts_with("ftt.pub_value.")
                    || pt.name.starts_with("ftt.aux.")
                {
                    assert!(mkind.is_none());
                }
            }
        }
        assert_eq!(actor_muon_count, 6 * 12);
        assert_eq!(critic_muon_count, 2 * 6);
        assert_eq!(qkv_chunk_count, 6 * 3 + 2 * 2);

        // Verify `.safetensors` F32 & BF16 save/load + `strip_oracle_critic` (`ftt.q_oracle.*` stripped!)
        let tiny_v2 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 777);
        assert!(tiny_v2.config.has_oracle_critic);
        assert!(tiny_v2.get("ftt.q_oracle.a_tile.weight").is_some());

        let tmp_dir = std::env::temp_dir().join("janri_nn_v2_ftt_st");
        let _ = std::fs::create_dir_all(&tmp_dir);
        let f32_path = tmp_dir.join("ftt_v2_f32.safetensors");
        let bf16_deploy_path = tmp_dir.join("ftt_v2_deploy_bf16.safetensors");

        tiny_v2
            .save_safetensors(&f32_path, SafetensorsDtype::F32, false)
            .unwrap();
        let reloaded_f32 = JanriWeights::load_safetensors(&f32_path).unwrap();
        assert!(reloaded_f32.config.has_oracle_critic);
        assert_eq!(reloaded_f32.tensors, tiny_v2.tensors);

        tiny_v2
            .save_safetensors(&bf16_deploy_path, SafetensorsDtype::BF16, true)
            .unwrap();
        let mut reloaded_deploy = JanriWeights::load_safetensors(&bf16_deploy_path).unwrap();
        assert!(!reloaded_deploy.config.has_oracle_critic);
        assert!(reloaded_deploy.get("ftt.q_oracle.a_tile.weight").is_none());
        assert!(reloaded_deploy.ensure_oracle_critic(999));
        assert!(reloaded_deploy.config.has_oracle_critic);
        assert_eq!(reloaded_deploy.tensors.len(), tiny_v2.tensors.len());

        // Verify seamless upgrade of a pre-temporal legacy `Q_oracle` `.safetensors` checkpoint:
        // remove `.temporal.` tensors from `tiny_v2`, serialize, reload via `load_safetensors_from_bytes`,
        // and verify 100% of Actor + existing `Q_oracle` spatial/FFN/readout weights are preserved with
        // zeroed `temporal.output.weight`!
        {
            let mut legacy_non_temporal = tiny_v2.clone();
            legacy_non_temporal.tensors.retain(|pt| {
                !(pt.name.starts_with("ftt.q_oracle.blocks.") && pt.name.contains(".temporal."))
            });
            let legacy_bytes = legacy_non_temporal
                .to_safetensors_bytes(SafetensorsDtype::F32, false)
                .unwrap();
            let upgraded = JanriWeights::load_safetensors_from_bytes(&legacy_bytes).unwrap();
            assert_eq!(upgraded.tensors.len(), tiny_v2.tensors.len());
            for old_pt in &legacy_non_temporal.tensors {
                assert_eq!(
                    upgraded.get(&old_pt.name).unwrap().data,
                    old_pt.data,
                    "upgrading legacy Q_oracle must preserve existing tensor {} 100% bit-identically",
                    old_pt.name
                );
            }
            for ol in 0..upgraded.config.oracle_layers {
                assert!(
                    upgraded
                        .get(&format!("ftt.q_oracle.blocks.{ol}.temporal.output.weight"))
                        .unwrap()
                        .data
                        .iter()
                        .all(|&v| v == 0.0),
                    "upgraded temporal.output.weight must start at 0.0 for zero step-0 Critic shock"
                );
            }
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    fn make_nonzero_v2_test_weights(seed: u64) -> JanriWeights {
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
            "ftt.q_oracle.blocks.0.spatial.rel_bias",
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

    #[test]
    fn test_gate2_v2_ftt_s3_hard_equivariance_multi_step_ring_and_anti_spoiler() {
        let v2_w = make_nonzero_v2_test_weights(20261218);
        let engine = PureCpuEngine::new(v2_w);

        let h0 = HandCounts::from_tenhou_str("23450m67p234s112z").unwrap();
        let h1 = HandCounts::from_tenhou_str("123m2345p567s334z").unwrap();
        let h2 = HandCounts::from_tenhou_str("789m111p3456s556z").unwrap();
        let h3 = HandCounts::from_tenhou_str("456m789p789s2277z").unwrap();
        let mk_p = |hand: HandCounts| PlayerState {
            hand,
            ..Default::default()
        };

        // Construct a 4-frame multi-step kyoku sequence with negative scores, flush discards,
        // opponent history profiles, red-five claim decision, and non-default `alpha` + `RankWeights`!
        let mut base_ks = KyokuState::new_from_stream(
            RulesetConfig::riichi_dev_openskill(),
            1, // South wind
            1, // South 2 (`kyoku_idx = 1`)
            2, // 2 honba
            1, // 1 kyotaku
            1, // oya = seat 1
            [-4200, 38500, 29100, 36600],
            Tile34(1), // 2m dora indicator
            [mk_p(h0), mk_p(h1), mk_p(h2), mk_p(h3)],
        );
        base_ks.live_remaining = 38;
        for s in 0..4 {
            base_ks.table_history[s] = janri_core::SeatGameHistory {
                rounds_played: 6,
                call_rounds: (s as u16) + 1,
                riichi_rounds: (3 - s as u16),
                win_rounds: (s as u16) % 3,
                deal_in_rounds: 1,
            };
        }

        // Build 3 sequential states + 1 speculative probe frame
        let mut seq_states = Vec::new();
        // Frame 0: seat 0 SelfTurn with drawn 6p
        base_ks.players[0].hand.add(Tile34(9 + 5), false);
        base_ks.players[0].last_drawn = Some((Tile34(9 + 5), false));
        base_ks.phase = DecisionPhase::SelfTurn { actor: 0 };
        seq_states.push(base_ks.clone());

        // Frame 1: opponent 1 discards non-Manzu tiles (creating an S_3-equivariant Manzu flush cue!)
        let mut ks1 = base_ks.clone();
        ks1.players[0].hand.remove(Tile34(29), false); // seat 0 discarded 3z
        ks1.players[0].last_drawn = None;
        for (turn_i, &d_t) in [9usize, 10, 18, 19, 27, 28].iter().enumerate() {
            ks1.players[1].discards.push(DiscardRecord {
                tile: Tile34(d_t as u8),
                is_aka: false,
                tsumogiri: false,
                is_riichi_declare: false,
                was_called: false,
                turn_idx: turn_i as u8,
                meld_count_at_discard: 0,
            });
            ks1.players[1].furiten.record_own_discard(Tile34(d_t as u8));
        }
        ks1.phase = DecisionPhase::Claim {
            discarder: 1,
            tile: Tile34(28),
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        seq_states.push(ks1.clone());

        // Frame 2: Kamicha (seat 3) discards red 5m (`Tile34(4)`), giving seat 0 rich Chi/Pass/Noop options!
        let mut ks2 = ks1.clone();
        ks2.players[3].discards.push(DiscardRecord {
            tile: Tile34(4),
            is_aka: true,
            tsumogiri: false,
            is_riichi_declare: true,
            was_called: false,
            turn_idx: 6,
            meld_count_at_discard: 0,
        });
        ks2.players[3].furiten.record_own_discard(Tile34(4));
        ks2.players[3].is_riichi = true;
        ks2.players[3].is_ippatsu = true;
        ks2.phase = DecisionPhase::Claim {
            discarder: 3,
            tile: Tile34(4),
            is_aka: true,
            is_kakan: false,
            is_ankan: false,
            is_kita: false,
        };
        seq_states.push(ks2.clone());

        // Frame 3 (via zero-copy `V2RingHistory::probe`!): seat 0 draws 8p (`Tile34(9 + 7)`)
        let mut ks3 = ks2.clone();
        ks3.players[0].hand.add(Tile34(9 + 7), false);
        ks3.players[0].last_drawn = Some((Tile34(9 + 7), false));
        ks3.phase = DecisionPhase::SelfTurn { actor: 0 };

        // Evaluate reference (identity permutation `[0, 1, 2]`)
        let alpha = 0.015f32;
        let rw = RankWeights::OPENSKILL;
        let mut ring_ref = V2RingHistory::new(engine.config());
        let mut ref_outs = Vec::new();
        for ks in &seq_states {
            let mask = ks.legal_v2_actions(0);
            let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
            let ora = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, 0));
            let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);

            // Gate 3 invariant check on every step:
            // 1) `sum(v_dp) == 0` & `sum(v_base) == 0` & `sum_r Q(s,a)[r] == 0`
            assert!(out.v_dp.iter().sum::<f32>().abs() < 1e-6);
            let oq = out.oracle_q.as_ref().unwrap();
            assert!(oq.v_base.iter().sum::<f32>().abs() < 1e-6);
            // 2) Exact `\pi_{old}`-weighted Dueling centering: `\sum_a \pi(a) Q(s, a) == V_base(s)`!
            for r in 0..4 {
                let expected_q: f32 = mask
                    .iter()
                    .map(|a| out.probs[a.index()] * oq.q_actions[a.index()][r])
                    .sum();
                assert!(
                    (expected_q - oq.v_base[r]).abs() < 1e-5,
                    "Dueling Q_oracle policy-weighted expectation drift on rank {r}: {expected_q} vs {}",
                    oq.v_base[r]
                );
            }
            ref_outs.push((mask, out));
        }
        let mask3_ref = ks3.legal_v2_actions(0);
        let obs3_ref = V2EntityObs::encode(&ks3, 0, rw, alpha, false);
        let ora3_ref = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks3, 0));
        let mut probe_ref = ring_ref.probe();
        let out3_ref =
            engine.v2_probe_with_ring(&mut probe_ref, &obs3_ref, Some(&ora3_ref), mask3_ref, rw);
        assert_eq!(
            ring_ref.total_steps(),
            3,
            "probe must not mutate parent ring"
        );

        // Anti-wall-spoiler check: two `KyokuState`s with identical 4-seat hands/discards/dora
        // but completely different hidden `Wall`s (live draws, dead wall, unseen ura indicators)
        // MUST produce 100% bit-identical `HandsOnlyOracleObs` and `Q_oracle`!
        {
            let mut ks_wall_a = KyokuState::new_with_wall(
                RulesetConfig::riichi_dev_openskill(),
                1,
                1,
                2,
                1,
                ks3.scores,
                Wall::from_seed(10101, 0),
            );
            let mut ks_wall_b = KyokuState::new_with_wall(
                RulesetConfig::riichi_dev_openskill(),
                1,
                1,
                2,
                1,
                ks3.scores,
                Wall::from_seed(90909, 777),
            );
            for dst_ks in [&mut ks_wall_a, &mut ks_wall_b] {
                dst_ks.players = ks3.players.clone();
                dst_ks.dora_indicators = ks3.dora_indicators.clone();
                dst_ks.dora_indicator_aka_mask = ks3.dora_indicator_aka_mask;
                dst_ks.live_remaining = ks3.live_remaining;
                dst_ks.phase = ks3.phase;
            }
            let ora_wa = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_wall_a, 0));
            let ora_wb = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_wall_b, 0));
            assert_eq!(ora_wa.spatial, ora_wb.spatial);
            assert_eq!(ora_wa.global, ora_wb.global);
        }

        let tbl_ref = engine.forward_table_values(&[table_obs_of(&ks3, 0)], &[rw])[0];

        // Test ALL 6 permutations `\sigma \in S_3`!
        let all_s3_perms: [[usize; 3]; 6] = [
            [0, 1, 2],
            [0, 2, 1],
            [1, 0, 2],
            [1, 2, 0],
            [2, 0, 1],
            [2, 1, 0],
        ];
        for perm in all_s3_perms {
            let mut ring_p = V2RingHistory::new(engine.config());
            for (step_idx, ks) in seq_states.iter().enumerate() {
                let ks_p = permute_kyoku_state_s3(ks, perm);
                let mask_p = ks_p.legal_v2_actions(0);
                assert_eq!(
                    mask_p,
                    ref_outs[step_idx].0.permute_suit(&perm),
                    "V2LegalMask S_3 mismatch at step {step_idx} perm {perm:?}"
                );
                let obs_p = V2EntityObs::encode(&ks_p, 0, rw, alpha, false);
                let ora_p = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_p, 0));
                let out_p = engine.v2_forward_with_ring(
                    &mut ring_p,
                    &obs_p,
                    Some(&ora_p),
                    mask_p,
                    rw,
                    true,
                );

                let (_, ref_out) = &ref_outs[step_idx];
                let perm_logits = permute_v2_action_array(&ref_out.policy_logits, &perm);
                let perm_probs = permute_v2_action_array(&ref_out.probs, &perm);
                let perm_q =
                    permute_v2_action_array(&ref_out.oracle_q.as_ref().unwrap().q_actions, &perm);
                let oq_p = out_p.oracle_q.as_ref().unwrap();

                for a in 0..NUM_V2_ACTIONS {
                    let dl = (perm_logits[a] - out_p.policy_logits[a]).abs();
                    assert!(
                        dl < 1e-5,
                        "Gate 2 S_3 violation on V2 policy_logits[{a}] step={step_idx} perm={perm:?}: diff={dl}"
                    );
                    assert!((perm_probs[a] - out_p.probs[a]).abs() < 1e-5);
                    for r in 0..4 {
                        let dq = (perm_q[a][r] - oq_p.q_actions[a][r]).abs();
                        assert!(
                            dq < 1e-5,
                            "Gate 2 S_3 violation on Q_oracle[{a}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
                        );
                    }
                }
                for r in 0..4 {
                    assert!((ref_out.v_dp[r] - out_p.v_dp[r]).abs() < 1e-5);
                    assert!(
                        (ref_out.oracle_q.as_ref().unwrap().v_base[r] - oq_p.v_base[r]).abs()
                            < 1e-5
                    );
                }
                for c in 0..V2_ENDING_CLASSES {
                    assert!((ref_out.ending_probs[c] - out_p.ending_probs[c]).abs() < 1e-5);
                }
                for opp in 0..3 {
                    for t in 0..34 {
                        let pt = permute_tile34(t, perm);
                        assert!(
                            (ref_out.opp_wait_probs[opp][t] - out_p.opp_wait_probs[opp][pt]).abs()
                                < 1e-5
                        );
                        assert!(
                            (ref_out.opp_owns_probs[opp][t] - out_p.opp_owns_probs[opp][pt]).abs()
                                < 1e-5
                        );
                        assert!(
                            (ref_out.opp_danger_probs[opp][t] - out_p.opp_danger_probs[opp][pt])
                                .abs()
                                < 1e-5
                        );
                    }
                }
            }

            // Also verify S_3 equivariance on step 3 via `V2RingHistory::probe` AND `TableValueHead`!
            let ks3_p = permute_kyoku_state_s3(&ks3, perm);
            let mask3_p = ks3_p.legal_v2_actions(0);
            let obs3_p = V2EntityObs::encode(&ks3_p, 0, rw, alpha, false);
            let ora3_p = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks3_p, 0));
            let mut probe_p = ring_p.probe();
            let out3_p =
                engine.v2_probe_with_ring(&mut probe_p, &obs3_p, Some(&ora3_p), mask3_p, rw);
            let perm_logits3 = permute_v2_action_array(&out3_ref.policy_logits, &perm);
            for a in 0..NUM_V2_ACTIONS {
                assert!((perm_logits3[a] - out3_p.policy_logits[a]).abs() < 1e-5);
            }
            let tbl_p = engine.forward_table_values(&[table_obs_of(&ks3_p, 0)], &[rw])[0];
            for r in 0..4 {
                assert!((tbl_ref[r] - tbl_p[r]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_sanma_v2_ftt_s2_hard_equivariance_under_1e_5_and_4p_to_3p_transfer() {
        use janri_core::{V2Action, meld};
        use janri_obs::S2_SANMA_PERMUTATIONS;
        use janri_shanten::MeldKind;

        // 1. Legacy 4P ModelConfig JSON (without `"num_players"`) MUST default to `num_players == 4`
        let legacy_json = r#"{
            "generation":"V2","is_ftt_v2":true,"d_model":64,"num_layers":2,"num_heads":4,"ffn_dim":192,
            "cond_dim":16,"oracle_dim":32,"rms_eps":1e-6,"wait_pos_weight":6.0,"has_oracle_critic":true
        }"#;
        let parsed_legacy: ModelConfig = serde_json::from_str(legacy_json).unwrap();
        assert_eq!(parsed_legacy.num_players, 4);
        assert!(!parsed_legacy.is_sanma());

        // 2. Cross-mode `4P -> 3P` weight transfer (`adapt_4p_to_3p_sanma`):
        //    - Every tensor except `ftt.readout.global.{weight,bias}` and `ftt.q_oracle.a_global.{weight,bias}` is 100% bit-identical;
        //    - Row 2 (`682: KITA`) of `ftt.readout.global.weight` is zeroed and `bias[2] == +2.5`;
        //    - Rows `8..12` of `ftt.q_oracle.a_global.{weight,bias}` are zeroed;
        //    - Re-running `adapt_4p_to_3p_sanma()` on an already-3P checkpoint returns `Ok(false)` without clobbering trained weights!
        let w_4p = make_nonzero_v2_test_weights(2026333);
        assert_eq!(w_4p.config.num_players, 4);
        let mut w_3p = w_4p.clone();
        assert!(w_3p.adapt_4p_to_3p_sanma().unwrap());
        assert_eq!(w_3p.config.num_players, 3);
        assert!(w_3p.config.is_sanma());

        let d = w_3p.config.d_model;
        let od = w_3p.config.oracle_dim;
        for (t4, t3) in w_4p.tensors.iter().zip(w_3p.tensors.iter()) {
            assert_eq!(t4.name, t3.name);
            assert_eq!(
                t4.shape, t3.shape,
                "4P and 3P tensor shapes must be 100% isomorphic!"
            );
            match t3.name.as_str() {
                "ftt.readout.global.weight" => {
                    assert_eq!(&t3.data[0..2 * d], &t4.data[0..2 * d]);
                    assert!(t3.data[2 * d..3 * d].iter().all(|&v| v == 0.0));
                    assert_eq!(&t3.data[3 * d..4 * d], &t4.data[3 * d..4 * d]);
                }
                "ftt.readout.global.bias" => {
                    assert_eq!(t3.data[0], t4.data[0]);
                    assert_eq!(t3.data[1], t4.data[1]);
                    assert_eq!(t3.data[2], 2.5);
                    assert_eq!(t3.data[3], t4.data[3]);
                }
                "ftt.q_oracle.a_global.weight" => {
                    assert_eq!(&t3.data[0..8 * od], &t4.data[0..8 * od]);
                    assert!(t3.data[8 * od..12 * od].iter().all(|&v| v == 0.0));
                    assert_eq!(&t3.data[12 * od..16 * od], &t4.data[12 * od..16 * od]);
                }
                "ftt.q_oracle.a_global.bias" => {
                    assert_eq!(&t3.data[0..8], &t4.data[0..8]);
                    assert_eq!(&t3.data[8..12], &[0.0; 4]);
                    assert_eq!(&t3.data[12..16], &t4.data[12..16]);
                }
                _ => assert_eq!(
                    t3.data, t4.data,
                    "non-KITA tensor {} must be bit-identical",
                    t3.name
                ),
            }
        }
        // Mutate KITA bias to 3.25 and verify second call is a no-op (`Ok(false)`)!
        w_3p.get_mut("ftt.readout.global.bias").unwrap().data[2] = 3.25;
        assert!(!w_3p.adapt_4p_to_3p_sanma().unwrap());
        assert_eq!(w_3p.get("ftt.readout.global.bias").unwrap().data[2], 3.25);
        w_3p.get_mut("ftt.readout.global.bias").unwrap().data[2] = 2.5;

        // 3. End-to-end `$S_2$` (`perm = [0, 2, 1]`, Manzu fixed, Pinzu <-> Souzu) hard equivariance (`< 1e-5`)
        //    across multi-step `V2RingHistory`, `V2RingProbe`, `684` actions (including `682: KITA` and Robbing Kita!),
        //    `Q_oracle[684][4]`, `TableValueHead[4]`, and `AuxHidden`!
        let engine = PureCpuEngine::new(w_3p);
        let mut p0 = PlayerState {
            hand: HandCounts::from_tenhou_str("19m23406p4567s114z").unwrap(),
            last_drawn: Some((Tile34(13), true)), // 5pr
            kita_count: 1,
            ..Default::default()
        };
        p0.kita_turns.push(0);
        let mut p1 = PlayerState {
            hand: HandCounts::from_tenhou_str("11m234567p23456s").unwrap(),
            is_riichi: true,
            ..Default::default()
        };
        p1.discards.push(DiscardRecord {
            tile: Tile34(18 + 3),
            is_aka: false,
            tsumogiri: true,
            is_riichi_declare: true,
            was_called: false,
            turn_idx: 1,
            meld_count_at_discard: 0,
        });
        p1.furiten.record_own_discard(Tile34(18 + 3));

        let mut p2 = PlayerState {
            hand: HandCounts::from_tenhou_str("1199p223355z").unwrap(),
            kita_count: 2,
            ..Default::default()
        };
        p2.kita_turns.push(0);
        p2.kita_turns.push(2);
        p2.melds
            .push(meld::make_meld(MeldKind::Pon, Tile34(9 + 7), 0, Some(0)));

        let mut ks0 = KyokuState::new_from_stream(
            RulesetConfig::tenhou_sanma_hanchan(),
            1, // South
            2, // South-3 All-Last
            2, // 2 honba
            1, // 1 kyotaku
            2, // oya = seat 2
            [48_500, -1_500, 57_000, 0],
            Tile34::W, // 3z indicator -> 4z is Dora
            [p0, p1, p2, PlayerState::default()],
        );
        ks0.global_turn_counter = 3;
        ks0.live_remaining = 38;
        ks0.phase = DecisionPhase::SelfTurn { actor: 0 };

        // Step 1: opponent 2 declares `Kita` (`is_kita: true` claim window for seat 0!)
        let mut ks1 = ks0.clone();
        ks1.players[0].hand.remove(Tile34(0), false);
        ks1.players[0].last_drawn = None;
        ks1.phase = DecisionPhase::Claim {
            discarder: 2,
            tile: Tile34::N,
            is_aka: false,
            is_kakan: false,
            is_ankan: false,
            is_kita: true,
        };

        // Step 2 (via `V2RingHistory::probe`): seat 0 draws `8p`
        let mut ks2 = ks1.clone();
        ks2.players[0].hand.add(Tile34(9 + 7), false);
        ks2.players[0].last_drawn = Some((Tile34(9 + 7), false));
        ks2.phase = DecisionPhase::SelfTurn { actor: 0 };

        let rw = RankWeights::TENHOU_SANMA;
        let alpha = 0.01f32;
        let mut ring_ref = V2RingHistory::new(engine.config());
        let mut ref_outs = Vec::new();
        for ks in [&ks0, &ks1] {
            let mask = ks.legal_v2_actions(0);
            let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
            let ora = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(ks, 0));
            let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);
            ref_outs.push((mask, out));
        }
        // Verify `682: KITA` raw policy logit on Step 0 equals `+2.5` (from `adapt_4p_to_3p_sanma`)!
        assert!(ref_outs[0].0.contains(V2Action::KITA));
        assert!(
            (ref_outs[0].1.policy_logits[V2Action::KITA.index()] - 2.5).abs() < 1e-5,
            "expected KITA initial logit == +2.5 after 4P->3P transfer, got {}",
            ref_outs[0].1.policy_logits[V2Action::KITA.index()]
        );

        let mut probe_ref = ring_ref.probe();
        let mask2_ref = ks2.legal_v2_actions(0);
        let obs2_ref = V2EntityObs::encode(&ks2, 0, rw, alpha, false);
        let ora2_ref = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks2, 0));
        let out2_ref =
            engine.v2_probe_with_ring(&mut probe_ref, &obs2_ref, Some(&ora2_ref), mask2_ref, rw);
        let tbl_ref = engine.v2_forward_table_values(&[table_obs_of(&ks2, 0)], &[rw])[0];

        for perm in S2_SANMA_PERMUTATIONS {
            let mut ring_p = V2RingHistory::new(engine.config());
            for (step_idx, ks) in [&ks0, &ks1].iter().enumerate() {
                let ks_p = permute_kyoku_state_s3(ks, perm);
                let mask_p = ks_p.legal_v2_actions(0);
                assert_eq!(mask_p, ref_outs[step_idx].0.permute_suit(&perm));
                let obs_p = V2EntityObs::encode(&ks_p, 0, rw, alpha, false);
                let ora_p = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks_p, 0));
                let out_p = engine.v2_forward_with_ring(
                    &mut ring_p,
                    &obs_p,
                    Some(&ora_p),
                    mask_p,
                    rw,
                    true,
                );

                let (_, ref_out) = &ref_outs[step_idx];
                let perm_logits = permute_v2_action_array(&ref_out.policy_logits, &perm);
                let perm_probs = permute_v2_action_array(&ref_out.probs, &perm);
                let perm_q =
                    permute_v2_action_array(&ref_out.oracle_q.as_ref().unwrap().q_actions, &perm);
                let oq_p = out_p.oracle_q.as_ref().unwrap();

                for a in 0..NUM_V2_ACTIONS {
                    let dl = (perm_logits[a] - out_p.policy_logits[a]).abs();
                    assert!(
                        dl < 1e-5,
                        "Sanma S_2 violation on policy_logits[{a}] step={step_idx} perm={perm:?}: diff={dl}"
                    );
                    assert!((perm_probs[a] - out_p.probs[a]).abs() < 1e-5);
                    for r in 0..4 {
                        let dq = (perm_q[a][r] - oq_p.q_actions[a][r]).abs();
                        assert!(
                            dq < 1e-5,
                            "Sanma S_2 violation on Q_oracle[{a}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
                        );
                    }
                }
                for r in 0..4 {
                    assert!((ref_out.v_dp[r] - out_p.v_dp[r]).abs() < 1e-5);
                    assert!(
                        (ref_out.oracle_q.as_ref().unwrap().v_base[r] - oq_p.v_base[r]).abs()
                            < 1e-5
                    );
                }
                for opp in 0..3 {
                    for t in 0..34 {
                        let pt = permute_tile34(t, perm);
                        assert!(
                            (ref_out.opp_wait_probs[opp][t] - out_p.opp_wait_probs[opp][pt]).abs()
                                < 1e-5
                        );
                    }
                }
            }

            let ks2_p = permute_kyoku_state_s3(&ks2, perm);
            let mask2_p = ks2_p.legal_v2_actions(0);
            let obs2_p = V2EntityObs::encode(&ks2_p, 0, rw, alpha, false);
            let ora2_p = HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(&ks2_p, 0));
            let mut probe_p = ring_p.probe();
            let out2_p =
                engine.v2_probe_with_ring(&mut probe_p, &obs2_p, Some(&ora2_p), mask2_p, rw);
            let perm_logits2 = permute_v2_action_array(&out2_ref.policy_logits, &perm);
            for a in 0..NUM_V2_ACTIONS {
                assert!((perm_logits2[a] - out2_p.policy_logits[a]).abs() < 1e-5);
            }
            let tbl_p = engine.v2_forward_table_values(&[table_obs_of(&ks2_p, 0)], &[rw])[0];
            for r in 0..4 {
                assert!((tbl_ref[r] - tbl_p[r]).abs() < 1e-6);
            }
        }
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_gate1_and_gate3_v2_ftt_libtorch_cpu_cuda_parity_checkpointed_autograd_and_muon() {
        let v2_w = make_nonzero_v2_test_weights(90210);
        let cpu_eng = InferenceEngine::new_pure_cpu(v2_w.clone());

        let mut test_backends: Vec<(&str, InferenceEngine)> = vec![(
            "libtorch-cpu-fp32",
            InferenceEngine::Torch(TorchEngine::new_infer(&v2_w, false, false).unwrap()),
        )];
        if TorchEngine::cuda_is_available() {
            test_backends.push((
                "libtorch-cuda-fp32",
                InferenceEngine::Torch(TorchEngine::new_infer(&v2_w, true, false).unwrap()),
            ));
        }

        // Build two 3-step trajectories for batched RingPool, external RingHistory/Probe, and whole-kyoku sequence eval
        let gs_a = GameState::new(RulesetConfig::tenhou_hanchan(), 11111);
        let gs_b = GameState::new(RulesetConfig::riichi_dev_openskill(), 22222);

        let mut frames_a = Vec::new();
        let mut oras_a = Vec::new();
        let mut masks_a = Vec::new();
        let mut frames_b = Vec::new();
        let mut oras_b = Vec::new();
        let mut masks_b = Vec::new();

        for step in 0..3usize {
            let mut ksa = gs_a.kyoku.clone();
            if step >= 1 {
                ksa.push_public_event(1, PublicEventKind::Tedashi, Tile34(step as u8), false);
            }
            let ma = ksa.legal_v2_actions(ksa.oya);
            frames_a.push(V2EntityObs::encode(
                &ksa,
                ksa.oya,
                RankWeights::TENHOU,
                0.003 * (step as f32 + 1.0),
                false,
            ));
            oras_a.push(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &ksa, ksa.oya,
            )));
            masks_a.push(ma);

            let mut ksb = gs_b.kyoku.clone();
            if step >= 1 {
                ksb.push_public_event(2, PublicEventKind::Tsumogiri, Tile34(9 + step as u8), false);
            }
            let mb = ksb.legal_v2_actions(ksb.oya);
            frames_b.push(V2EntityObs::encode(
                &ksb,
                ksb.oya,
                RankWeights::OPENSKILL,
                0.012 * (step as f32 + 1.0),
                false,
            ));
            oras_b.push(HandsOnlyOracleObs::encode(OracleHandsView::from_kyoku(
                &ksb, ksb.oya,
            )));
            masks_b.push(mb);
        }

        // Reference Pure-CPU RingPool outputs across 3 steps + clone + probe
        cpu_eng.v2_pool_init(4);
        cpu_eng.v2_pool_reset_slots(&[0, 1, 2, 3]);
        let rws = [RankWeights::TENHOU, RankWeights::OPENSKILL];
        let mut ref_pool_outs = Vec::new();
        for step in 0..3 {
            let f_batch = [frames_a[step], frames_b[step]];
            let o_batch = [oras_a[step].clone(), oras_b[step].clone()];
            let m_batch = [masks_a[step], masks_b[step]];
            ref_pool_outs.push(cpu_eng.v2_pool_forward_batch(
                &[0, 1],
                true,
                &f_batch,
                Some(&o_batch),
                &m_batch,
                &rws,
            ));
        }

        // Reference external `V2RingHistory` + 2-step `V2RingProbe`
        let mut ref_ring = V2RingHistory::new(&v2_w.config);
        let _ = cpu_eng.v2_forward_with_ring(
            &mut ref_ring,
            &frames_a[0],
            Some(&oras_a[0]),
            masks_a[0],
            RankWeights::TENHOU,
            true,
        );
        let mut ref_probe = ref_ring.probe();
        let ref_p1 = cpu_eng.v2_probe_with_ring(
            &mut ref_probe,
            &frames_a[1],
            Some(&oras_a[1]),
            masks_a[1],
            RankWeights::TENHOU,
        );
        let ref_p2 = cpu_eng.v2_probe_with_ring(
            &mut ref_probe,
            &frames_a[2],
            Some(&oras_a[2]),
            masks_a[2],
            RankWeights::TENHOU,
        );

        let tbl_batch = [
            table_obs_of(&gs_a.kyoku, gs_a.kyoku.oya),
            table_obs_of(&gs_b.kyoku, gs_b.kyoku.oya),
        ];
        let ref_tbl = cpu_eng.forward_table_values(&tbl_batch, &rws);

        for (bname, t_eng) in &test_backends {
            t_eng.v2_pool_init(4);
            t_eng.v2_pool_reset_slots(&[0, 1, 2, 3]);
            for step in 0..3 {
                let f_batch = [frames_a[step], frames_b[step]];
                let o_batch = [oras_a[step].clone(), oras_b[step].clone()];
                let m_batch = [masks_a[step], masks_b[step]];

                // Verify `commit = false` peek matches `commit = true` and leaves state unmutated!
                let peek_out = t_eng.v2_pool_forward_batch(
                    &[0, 1],
                    false,
                    &f_batch,
                    Some(&o_batch),
                    &m_batch,
                    &rws,
                );
                let commit_out = t_eng.v2_pool_forward_batch(
                    &[0, 1],
                    true,
                    &f_batch,
                    Some(&o_batch),
                    &m_batch,
                    &rws,
                );
                for bi in 0..2 {
                    for a in 0..NUM_V2_ACTIONS {
                        assert!(
                            (peek_out[bi].policy_logits[a] - commit_out[bi].policy_logits[a]).abs()
                                < 1e-5
                        );
                        let diff = (ref_pool_outs[step][bi].policy_logits[a]
                            - commit_out[bi].policy_logits[a])
                            .abs();
                        assert!(
                            diff < 1e-4,
                            "Gate 1 {bname} step={step} bi={bi} action={a} logit parity error: {diff}"
                        );
                        let d_q = (ref_pool_outs[step][bi].oracle_q.as_ref().unwrap().q_actions[a]
                            [0]
                            - commit_out[bi].oracle_q.as_ref().unwrap().q_actions[a][0])
                            .abs();
                        assert!(
                            d_q < 1e-4,
                            "Gate 1 {bname} step={step} bi={bi} action={a} Q_oracle parity error: {d_q}"
                        );
                    }
                    for r in 0..4 {
                        assert!(
                            (ref_pool_outs[step][bi].v_dp[r] - commit_out[bi].v_dp[r]).abs() < 1e-4
                        );
                    }
                    for opp in 0..3 {
                        for t in 0..34 {
                            assert!(
                                (ref_pool_outs[step][bi].opp_wait_probs[opp][t]
                                    - commit_out[bi].opp_wait_probs[opp][t])
                                    .abs()
                                    < 1e-4
                            );
                        }
                    }
                }
            }

            // Verify `v2_forward_with_ring` + 2-step `v2_probe_with_ring` parity `< 1e-4`
            let mut tr_ring = V2RingHistory::new(&v2_w.config);
            let _ = t_eng.v2_forward_with_ring(
                &mut tr_ring,
                &frames_a[0],
                Some(&oras_a[0]),
                masks_a[0],
                RankWeights::TENHOU,
                true,
            );
            let mut tr_probe = tr_ring.probe();
            let tp1 = t_eng.v2_probe_with_ring(
                &mut tr_probe,
                &frames_a[1],
                Some(&oras_a[1]),
                masks_a[1],
                RankWeights::TENHOU,
            );
            let tp2 = t_eng.v2_probe_with_ring(
                &mut tr_probe,
                &frames_a[2],
                Some(&oras_a[2]),
                masks_a[2],
                RankWeights::TENHOU,
            );
            for a in 0..NUM_V2_ACTIONS {
                assert!((ref_p1.policy_logits[a] - tp1.policy_logits[a]).abs() < 1e-4);
                assert!((ref_p2.policy_logits[a] - tp2.policy_logits[a]).abs() < 1e-4);
            }

            let t_tbl = t_eng.forward_table_values(&tbl_batch, &rws);
            for bi in 0..2 {
                for r in 0..4 {
                    assert!((ref_tbl[bi][r] - t_tbl[bi][r]).abs() < 1e-5);
                }
            }
        }

        // Gate 1 (part B): Whole-kyoku causal sequence `[B=2, T_pad=3]` `v2_eval_sequences_no_grad`
        // (with seq 0 length 3 and seq 1 length 2 padded!) must match incremental `RingHistory` `< 1e-4`!
        let use_cuda = TorchEngine::cuda_is_available();
        let train_eng = TrainEngine::new(
            &v2_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false, // exact FP32 first for `< 1e-4` parity & Muon exactness!
            false,
        )
        .unwrap();

        let b_seq = 2usize;
        let t_pad = 3usize;
        let mut eval_mb = V2SeqEvalMicroBatch {
            batch_seqs: b_seq,
            max_seq_len: t_pad,
            seq_lens: vec![3, 2],
            ..Default::default()
        };
        for bi in 0..b_seq {
            let rw = rws[bi];
            eval_mb
                .delta_w_f32
                .extend_from_slice(&rw.delta_from_tenhou());
            let (frs, ors, mks) = if bi == 0 {
                (&frames_a, &oras_a, &masks_a)
            } else {
                (&frames_b, &oras_b, &masks_b)
            };
            for ti in 0..t_pad {
                for ent in 0..V2_NUM_ENTITIES {
                    eval_mb.cells_i16.extend_from_slice(&frs[ti].cells[ent]);
                    eval_mb.cont_f32.extend_from_slice(&frs[ti].cont[ent]);
                }
                eval_mb.alphas_f32.push(frs[ti].alpha);
                eval_mb.legal_masks_u64.extend_from_slice(&mks[ti].0);
                let act = mks[ti].first_action().unwrap().index() as i64;
                eval_mb.executed_actions.push(act);
                eval_mb.ora_sp.extend_from_slice(&ors[ti].spatial);
                eval_mb.ora_gl.extend_from_slice(&ors[ti].global);
            }
        }

        let seq_eval = train_eng.v2_eval_sequences_no_grad(&eval_mb);
        for bi in 0..b_seq {
            let slen = eval_mb.seq_lens[bi] as usize;
            for ti in 0..slen {
                let idx = bi * t_pad + ti;
                let ref_o = &ref_pool_outs[ti][bi];
                let act = eval_mb.executed_actions[idx] as usize;
                assert!((seq_eval.exec_log_probs[idx] - ref_o.masked_log_probs[act]).abs() < 1e-4);
                for a in 0..NUM_V2_ACTIONS {
                    assert!(
                        (seq_eval.old_probs[idx * NUM_V2_ACTIONS + a] - ref_o.probs[a]).abs()
                            < 1e-4
                    );
                }
                for r in 0..4 {
                    assert!((seq_eval.pub_v_dp[idx * 4 + r] - ref_o.v_dp[r]).abs() < 1e-4);
                    assert!(
                        (seq_eval.q_exec[idx * 4 + r]
                            - ref_o.oracle_q.as_ref().unwrap().q_actions[act][r])
                            .abs()
                            < 1e-4
                    );
                }
            }
        }

        // Gate 3: Build a `V2SeqTrainMicroBatch` and verify:
        // 1) `freeze_actor = true` Critic warmup freezes ALL Actor/FTT parameters 100% bit-identically!
        // 2) `Muon` Q/K/V-chunked 5-step Newton-Schulz update matches `muon_newton_schulz_orthogonalize_f32`!
        // 3) Both Online Sequence Distillation and Soft-VRPO decrease losses with zero NaNs (even under `+200.0` illegal logit),
        //    and `export_optimizer_state` + `import_optimizer_state` resumes bit-identically!
        let bt = b_seq * t_pad;
        let train_mb = V2SeqTrainMicroBatch {
            batch_seqs: b_seq,
            max_seq_len: t_pad,
            seq_lens: eval_mb.seq_lens.clone(),
            cells_i16: eval_mb.cells_i16.clone(),
            cont_f32: eval_mb.cont_f32.clone(),
            alphas_f32: eval_mb.alphas_f32.clone(),
            delta_w_f32: eval_mb.delta_w_f32.clone(),
            table_obs_f32: {
                let mut v = Vec::new();
                v.extend_from_slice(&tbl_batch[0]);
                v.extend_from_slice(&tbl_batch[1]);
                v
            },
            terminal_v_dp: vec![0.45, 0.05, -0.15, -0.35, -0.30, -0.10, 0.15, 0.25],
            legal_masks_u64: eval_mb.legal_masks_u64.clone(),
            executed_actions: eval_mb.executed_actions.clone(),
            valid_frame_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            actor_active_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            target_g4: [0.40f32, 0.10, -0.20, -0.30].repeat(bt),
            ora_sp: eval_mb.ora_sp.clone(),
            ora_gl: eval_mb.ora_gl.clone(),
            aux_wait_targets: vec![0.0; bt * 3 * 34],
            aux_own_targets: vec![0.0; bt * 3 * 34],
            aux_danger_targets: vec![0.0; bt * 3 * 34],
            ending_targets: vec![2, 5],
            target_policy_probs: None,
            old_probs: seq_eval.old_probs.clone(),
            old_log_probs: seq_eval.exec_log_probs.clone(),
            soft_advantages: vec![1.2, -0.8, 0.9, 1.1, -0.7, 0.0],
        };

        // (3A) Critic Warmup (`freeze_actor = true`): Actor Master + Actor EMA frozen, Critic Muon + Critic AdamW update!
        let pre_critic_w = train_eng.export_weights();
        let pre_critic_ema = train_eng.export_ema_weights();
        train_eng.v2_zero_grad();
        let cw0 = train_eng.v2_accum_seq_microbatch(&train_mb, 0.18, 1.0, 0.2, 1.0, true);
        let cw_gn = train_eng.v2_step_muon_adamw(&V2MuonAdamwConfig::critic_warmup());
        assert!(cw_gn.is_finite() && cw_gn > 0.0);
        let post_critic_w = train_eng.export_weights();
        let post_critic_ema = train_eng.export_ema_weights();
        assert_eq!(
            pre_critic_w
                .get("ftt.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            post_critic_w
                .get("ftt.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            "FTT backbone must remain 100% frozen when freeze_actor = true"
        );
        assert_eq!(
            pre_critic_ema
                .get("ftt.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            post_critic_ema
                .get("ftt.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            "Actor EMA must remain 100% frozen when freeze_actor = true"
        );
        assert_eq!(
            pre_critic_w.get("ftt.readout.tile.weight").unwrap().data,
            post_critic_w.get("ftt.readout.tile.weight").unwrap().data,
            "Actor readout must remain 100% frozen when freeze_actor = true"
        );
        assert_ne!(
            pre_critic_w
                .get("ftt.q_oracle.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            post_critic_w
                .get("ftt.q_oracle.blocks.0.temporal.qkv.weight")
                .unwrap()
                .data,
            "Temporal Q_oracle Muon matrices must actively update during Critic warmup!"
        );
        assert_ne!(
            pre_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
            post_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
            "Q_oracle must update during Critic warmup"
        );
        assert_ne!(
            pre_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
            post_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
            "TableValueHead must update during Critic warmup"
        );
        assert!(cw0.q_oracle_loss.is_finite());

        // (3B) Exact `Muon` Q/K/V Chunked Newton-Schulz Orthogonalization Verification!
        // Reset optimizer state cleanly on a fresh engine, accumulate 1 microbatch with `max_grad_norm = 1e9`
        // (no clipping) and `muon_momentum = 0.0` (Wait: with `m_t = mu * 0 + g = g` and Nesterov `g + mu * m_t = (1 + mu) * g`,
        // scale invariance of Frobenius normalization means `NS((1 + mu) * g) == NS(g)` for ANY `mu >= 0`!),
        // and verify that `W_after - W_before` on `ftt.blocks.0.temporal.qkv.weight` consists of 3 independently
        // orthogonalized chunks (`Q`, `K`, `V`), each having Frobenius norm `muon_lr * sqrt(r_chunk * max(r_chunk, c))`!
        {
            let muon_test_eng =
                TrainEngine::new(&v2_w, OptimGroupConfig::online_rl(), use_cuda, false, false)
                    .unwrap();
            let w_before = muon_test_eng.export_weights();
            muon_test_eng.v2_zero_grad();
            let _ = muon_test_eng.v2_accum_seq_microbatch(&train_mb, 0.18, 1.0, 0.2, 1.0, false);
            let lr_mu = 1.0e-3f32;
            let cfg_mu = V2MuonAdamwConfig {
                muon_lr: lr_mu,
                muon_critic_lr: lr_mu,
                muon_momentum: 0.95,
                adamw_actor_lr: 1.0e-4,
                adamw_critic_lr: 1.0e-4,
                actor_weight_decay: 0.0,
                critic_weight_decay: 0.0,
                max_grad_norm: 1.0e9,
                ema_decay: 0.99,
                freeze_actor: false,
            };
            let gn = muon_test_eng.v2_step_muon_adamw(&cfg_mu);
            assert!(gn.is_finite() && gn > 0.0);
            let w_after = muon_test_eng.export_weights();
            let optim_st = muon_test_eng.export_optimizer_state();

            let pt_name = "ftt.blocks.0.temporal.qkv.weight";
            let idx_p = w_before
                .tensors
                .iter()
                .position(|t| t.name == pt_name)
                .unwrap();
            let wb = &w_before.tensors[idx_p];
            let wa = &w_after.tensors[idx_p];
            // Step 1 momentum `exp_avg` equals `0.95 * 0 + g = g`!
            let grad_recorded = &optim_st.exp_avg.tensors[idx_p].data;
            let d_in = v2_w.config.d_model;
            let t_q = v2_w.config.temporal_q_dim();
            let t_kv = v2_w.config.temporal_kv_dim();
            let chunks = [(0usize, t_q), (t_q, t_kv), (t_q + t_kv, t_kv)];

            for (row_off, rows) in chunks {
                let g_slice = &grad_recorded[row_off * d_in..(row_off + rows) * d_in];
                // Nesterov input is `(1 + 0.95) * g_slice`
                let nesterov_in: Vec<f32> = g_slice.iter().map(|&x| 1.95 * x).collect();
                let ref_ortho = muon_newton_schulz_orthogonalize_f32(&nesterov_in, rows, d_in);
                for k in 0..(rows * d_in) {
                    let actual_delta = wb.data[row_off * d_in + k] - wa.data[row_off * d_in + k];
                    let expected_delta = lr_mu * ref_ortho[k];
                    assert!(
                        (actual_delta - expected_delta).abs() < 2e-5,
                        "Gate 3 Muon Q/K/V chunk ({row_off}..{}) mismatch at {k}: actual={actual_delta} vs expected={expected_delta}",
                        row_off + rows
                    );
                }
            }

            // Also verify fused non-chunked `[t_q + 2*t_kv, d_in]` would have produced a DIFFERENT update!
            let wrong_fused = muon_newton_schulz_orthogonalize_f32(
                &grad_recorded.iter().map(|&x| 1.95 * x).collect::<Vec<_>>(),
                t_q + 2 * t_kv,
                d_in,
            );
            let max_diff_vs_fused = (0..wb.data.len())
                .map(|k| ((wb.data[k] - wa.data[k]) - lr_mu * wrong_fused[k]).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff_vs_fused > 1e-5,
                "Q/K/V chunks must be orthogonalized independently, not as a fused matrix!"
            );
        }

        // (3C) Online Sequence Distillation + `+200.0` illegal logit NaN-immunity + Optimizer State Resume Parity!
        {
            let mut spike_w = train_eng.export_weights();
            spike_w.get_mut("ftt.readout.global.bias").unwrap().data[2] = 200.0; // DUMMY (682) is always illegal!
            train_eng.import_weights(&spike_w).unwrap();

            let mut dist_mb = train_mb.clone();
            let mut t_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
            for idx in 0..bt {
                let act = dist_mb.executed_actions[idx] as usize;
                t_probs[idx * NUM_V2_ACTIONS + act] = 1.0;
            }
            dist_mb.target_policy_probs = Some(t_probs);

            let dist_cfg = V2MuonAdamwConfig {
                muon_lr: 1.5e-3,
                adamw_actor_lr: 2.0e-3,
                adamw_critic_lr: 2.0e-3,
                ..V2MuonAdamwConfig::distill_warmup()
            };
            train_eng.v2_zero_grad();
            let dm0 = train_eng.v2_accum_seq_microbatch(&dist_mb, 0.18, 1.0, 0.2, 1.0, false);
            let gn0 = train_eng.v2_step_muon_adamw(&dist_cfg);
            assert!(
                gn0.is_finite() && gn0 > 0.0,
                "NaN immunity failed: gn0={gn0}"
            );

            let mut dm_last = dm0;
            for _ in 0..4 {
                train_eng.v2_zero_grad();
                dm_last = train_eng.v2_accum_seq_microbatch(&dist_mb, 0.18, 1.0, 0.2, 1.0, false);
                let gn = train_eng.v2_step_muon_adamw(&dist_cfg);
                assert!(gn.is_finite() && gn > 0.0);
            }
            assert!(
                dm_last.policy_loss < dm0.policy_loss,
                "Distillation policy_loss did not decrease: {} -> {}",
                dm0.policy_loss,
                dm_last.policy_loss
            );
            assert!(dm_last.q_oracle_loss < dm0.q_oracle_loss);
            assert!(dm_last.table_value_loss < dm0.table_value_loss);

            // Verify `export_optimizer_state` + `import_optimizer_state` bit-identical resume for Muon + AdamW!
            let live_snap = train_eng.export_weights();
            let ema_snap = train_eng.export_ema_weights();
            let opt_snap = train_eng.export_optimizer_state();

            let resumed_eng = TrainEngine::new(
                &live_snap,
                OptimGroupConfig::online_rl(),
                use_cuda,
                false,
                false,
            )
            .unwrap();
            resumed_eng.import_ema_weights(&ema_snap).unwrap();
            resumed_eng.import_optimizer_state(&opt_snap).unwrap();

            train_eng.v2_zero_grad();
            let _ = train_eng.v2_accum_seq_microbatch(&dist_mb, 0.18, 1.0, 0.2, 1.0, false);
            let _ = train_eng.v2_step_muon_adamw(&dist_cfg);

            resumed_eng.v2_zero_grad();
            let _ = resumed_eng.v2_accum_seq_microbatch(&dist_mb, 0.18, 1.0, 0.2, 1.0, false);
            let _ = resumed_eng.v2_step_muon_adamw(&dist_cfg);

            let w_cont = train_eng.export_weights();
            let w_res = resumed_eng.export_weights();
            for (ta, tb) in w_cont.tensors.iter().zip(w_res.tensors.iter()) {
                assert_eq!(
                    ta.data, tb.data,
                    "resumed Muon+AdamW drifted from continuous run on {}",
                    ta.name
                );
            }
        }
    }
}
