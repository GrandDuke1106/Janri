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
    select_v2_greedy_with_gating, v2_gated_action_score,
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
pub use params::{
    JanriWeights, MuonParamKind, ParamGroupKind, ParamTensor, V2_LEGACY_CONT_DIM,
    V3_CELL_CLONE_PAIRS, V3_CELL_ZERO_IDS,
};
pub use pure_cpu::{
    PureCpuEngine, apply_deal_in_risk_gating, apply_minogashi_gate, compute_masked_log_softmax,
};
pub use safetensors_io::{SafetensorsDtype, keep_tensor_fp32_in_bf16_safetensors};
#[cfg(feature = "libtorch")]
pub use torch_backend::TorchEngine;
pub use train_types::{
    MpoBatch, MpoStepMetrics, OptimGroupConfig, OptimizerState, PureCpuSmokeTrainer, RlBatch,
    RlSampleView, RlStepMetrics, SlBatch, SlStepMetrics, V2GlobalDenoms, V2MuonAdamwConfig,
    V2SeqEvalMicroBatch, V2SeqEvalOutput, V2SeqTrainMicroBatch, V2StepGradNorms, V2TrainMetrics,
    V2TrainMode,
};

use anyhow::Result;
#[cfg(not(feature = "libtorch"))]
use anyhow::bail;
use janri_core::{LegalActionMask, RankWeights, V2LegalMask, V2RewardCond};
use janri_obs::{HandsOnlyOracleObs, PublicObs, TABLE_OBS_DIM, V2EntityObs, V2OracleObs};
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

    /// Fast scoreboard-only evaluation of `TableValueHead` (`V_table(table_obs[48], cond6)` -> `table_v5[5]`).
    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        conds: &[V2RewardCond],
    ) -> Vec<[f32; 5]> {
        match self {
            Self::PureCpu(e) => e.read().forward_table_values(table_obs_batch, conds),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_table_values(table_obs_batch, conds),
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

    /// Import an external [`V2RingHistory`] into user pool slot `slot_id` (one-time H2D upload on CUDA).
    pub fn v2_pool_import_slot(&self, slot_id: u32, ring: &V2RingHistory) {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_import_slot(slot_id, ring),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_import_slot(slot_id, ring),
        }
    }

    /// Acquire a contiguous block of `count` ephemeral `RingPool` user slots (`base_slot .. base_slot + count`)
    /// guaranteed not to collide with any active `v2_pool_init` table slots or concurrent search threads.
    pub fn v2_acquire_ephemeral_slots(&self, count: u32) -> V2EphemeralSlotLease<'_> {
        match self {
            Self::PureCpu(e) => {
                let base_slot = e.write().v2_alloc_ephemeral_slots(count);
                V2EphemeralSlotLease {
                    engine: self,
                    base_slot,
                    count,
                    #[cfg(feature = "libtorch")]
                    _torch_guard: None,
                }
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => {
                let (guard, base_slot) = e.v2_lock_ephemeral_slots(count);
                V2EphemeralSlotLease {
                    engine: self,
                    base_slot,
                    count,
                    _torch_guard: Some(guard),
                }
            }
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
        ora_obs: Option<&[V2OracleObs]>,
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_forward_batch(
                slot_ids,
                commit,
                frames,
                ora_obs,
                legal_masks,
                conds,
            ),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_forward_batch(
                slot_ids,
                commit,
                frames,
                ora_obs,
                legal_masks,
                conds,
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
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
        commit: bool,
    ) -> V2InferenceOutput {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .v2_forward_with_ring(ring, obs, ora_obs, legal_mask, cond, commit)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => {
                e.v2_forward_with_ring(ring, obs, ora_obs, legal_mask, cond, commit)
            }
        }
    }

    /// Speculative `T = 1` step on a zero-copy [`V2RingProbe`] branch without mutating its parent [`V2RingHistory`].
    pub fn v2_probe_with_ring<'a>(
        &self,
        probe: &mut V2RingProbe<'a>,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
    ) -> V2InferenceOutput {
        match self {
            Self::PureCpu(e) => {
                e.read()
                    .v2_probe_with_ring(probe, obs, ora_obs, legal_mask, cond)
            }
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_probe_with_ring(probe, obs, ora_obs, legal_mask, cond),
        }
    }
}

/// RAII lease over a contiguous range of ephemeral `RingPool` slots used by batched V2 search.
pub struct V2EphemeralSlotLease<'a> {
    engine: &'a InferenceEngine,
    base_slot: u32,
    count: u32,
    #[cfg(feature = "libtorch")]
    _torch_guard: Option<parking_lot::MutexGuard<'a, ()>>,
}

impl V2EphemeralSlotLease<'_> {
    #[inline]
    pub const fn base_slot(&self) -> u32 {
        self.base_slot
    }

    #[inline]
    pub const fn count(&self) -> u32 {
        self.count
    }
}

impl Drop for V2EphemeralSlotLease<'_> {
    fn drop(&mut self) {
        match self.engine {
            InferenceEngine::PureCpu(e) => {
                e.write()
                    .v2_free_ephemeral_slots(self.base_slot, self.count);
            }
            #[cfg(feature = "libtorch")]
            InferenceEngine::Torch(_) => {}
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
        conds: &[V2RewardCond],
    ) -> Vec<[f32; 5]> {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.forward_table_values(table_obs_batch, conds),
            Self::PureCpuSmoke(e) => {
                let cpu = PureCpuEngine::new(e.export_weights());
                cpu.forward_table_values(table_obs_batch, conds)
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
        mode: V2TrainMode,
        denoms: V2GlobalDenoms,
        reg_alpha: f32,
        q_loss_coef: f32,
        aux_loss_coef: f32,
    ) -> V2TrainMetrics {
        self.v2_accum_seq_microbatch_with_ckpt(
            batch,
            mode,
            denoms,
            reg_alpha,
            q_loss_coef,
            aux_loss_coef,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v2_accum_seq_microbatch_with_ckpt(
        &self,
        batch: &V2SeqTrainMicroBatch,
        mode: V2TrainMode,
        denoms: V2GlobalDenoms,
        reg_alpha: f32,
        q_loss_coef: f32,
        aux_loss_coef: f32,
        use_checkpointing: bool,
    ) -> V2TrainMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_accum_seq_microbatch_with_ckpt(
                batch,
                mode,
                denoms,
                reg_alpha,
                q_loss_coef,
                aux_loss_coef,
                use_checkpointing,
            ),
            Self::PureCpuSmoke(e) => {
                let _ = use_checkpointing;
                e.v2_accum_seq_microbatch(
                    batch,
                    mode,
                    denoms,
                    reg_alpha,
                    q_loss_coef,
                    aux_loss_coef,
                )
            }
        }
    }

    pub fn v2_step_muon_adamw(&self, cfg: &V2MuonAdamwConfig) -> V2StepGradNorms {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_step_muon_adamw(cfg),
            Self::PureCpuSmoke(e) => e.v2_step_muon_adamw(cfg),
        }
    }

    pub fn v2_update_ema(&self, decay: f32, include_actor: bool) {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_update_ema(decay, include_actor),
            Self::PureCpuSmoke(e) => e.v2_update_ema(decay, include_actor),
        }
    }

    pub fn v2_export_grads(&self) -> JanriWeights {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_export_grads(),
            Self::PureCpuSmoke(e) => e.v2_export_grads(),
        }
    }

    pub fn v2_import_grads(&self, grads: &JanriWeights) {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_import_grads(grads),
            Self::PureCpuSmoke(e) => e.v2_import_grads(grads),
        }
    }

    pub fn v2_eval_seq_sl_no_grad(
        &self,
        batch: &V2SeqTrainMicroBatch,
        denoms: V2GlobalDenoms,
        use_ema: bool,
    ) -> V2TrainMetrics {
        match self {
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_eval_seq_sl_no_grad(batch, denoms, use_ema),
            Self::PureCpuSmoke(e) => e.v2_eval_seq_sl_no_grad(batch, denoms, use_ema),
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
    use janri_obs::{
        V2OracleHandsView, V2OracleObs, encode_table_obs, permute_action_logits, permute_tile34,
        permute_v2_oracle_obs_s3,
    };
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
        assert_eq!(full_v2.config.v2_arch_version, 3);
        let total_p = full_v2.total_parameters();
        assert_eq!(
            total_p, 69_914_616,
            "unexpected production V3 FTT + 6-layer OD=512 Q_oracle param count: {total_p}"
        );

        // Verify strict `Muon` vs `AdamW` parameter partition!
        // Stripped deployment checkpoint retains exact `198` tensors and `48,167,795` parameters!
        let stripped_v2 = full_v2.strip_oracle_critic();
        assert_eq!(stripped_v2.tensors.len(), 198);
        assert_eq!(
            stripped_v2.total_parameters(),
            48_167_795,
            "deployment-stripped V3 FTT param count must match spec (48,167,795)"
        );
        let mut actor_muon_count = 0usize;
        let mut critic_muon_count = 0usize;
        let mut qkv_chunk_count = 0usize;
        for pt in &full_v2.tensors {
            let mkind = JanriWeights::muon_param_kind(&pt.name, &full_v2.config);
            if let Some(mk) = mkind {
                let in_actor_blk =
                    pt.name.starts_with("ftt.blocks.") && !pt.name.ends_with(".cond_gb.weight");
                let in_oracle_blk = pt.name.starts_with("ftt.q_oracle.blocks.")
                    && !pt.name.ends_with(".cond_gb.weight");
                assert!(
                    in_actor_blk || in_oracle_blk,
                    "Muon must ONLY touch internal FTT / Q_oracle block 2D matrices, got {}",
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
                    if pt.name.contains(".temporal.qkv.") {
                        assert_eq!((q_rows, k_rows, v_rows), (384, 128, 128));
                    } else {
                        assert_eq!((q_rows, k_rows, v_rows), (512, 512, 512));
                    }
                }
            } else {
                // Embeddings, 1D norms/biases, conditioning/stems, and ALL readout/value/aux heads MUST be in AdamW!
                if pt.name.starts_with("ftt.embed.")
                    || pt.name.starts_with("ftt.readout.")
                    || pt.name.starts_with("ftt.q_oracle.embed.")
                    || pt.name.starts_with("ftt.q_oracle.cond.")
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
        assert_eq!(critic_muon_count, 6 * 6);
        assert_eq!(qkv_chunk_count, 6 * 3 + 6 * 2);

        // Verify `.safetensors` F32 & BF16 save/load + `strip_oracle_critic` (`ftt.q_oracle.*` stripped!)
        let tiny_v2 = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 777);
        assert_eq!(tiny_v2.config.v2_arch_version, 3);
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
        assert!(reloaded_deploy.ensure_oracle_critic(999).unwrap());
        assert!(reloaded_deploy.config.has_oracle_critic);
        assert_eq!(reloaded_deploy.tensors.len(), tiny_v2.tensors.len());

        // Gate 1: Hard-reject legacy V2 `.safetensors` (`v2_arch_version == 0`), INCLUDING 198-tensor
        // stripped deployment weights that share identical Actor tensor shapes!
        {
            let mut legacy_full = tiny_v2.clone();
            legacy_full.config.v2_arch_version = 0;
            let legacy_full_bytes = legacy_full
                .to_safetensors_bytes(SafetensorsDtype::F32, false)
                .unwrap();
            assert!(
                JanriWeights::load_safetensors_from_bytes(&legacy_full_bytes).is_err(),
                "legacy v2_arch_version=0 full checkpoint must be hard-rejected"
            );

            let mut legacy_stripped = full_v2.strip_oracle_critic();
            assert_eq!(legacy_stripped.tensors.len(), 198);
            legacy_stripped.config.v2_arch_version = 0;
            let legacy_stripped_bytes = legacy_stripped
                .to_safetensors_bytes(SafetensorsDtype::BF16, false)
                .unwrap();
            assert!(
                JanriWeights::load_safetensors_from_bytes(&legacy_stripped_bytes).is_err(),
                "legacy v2_arch_version=0 198-tensor stripped checkpoint must be hard-rejected"
            );
            assert!(
                legacy_stripped.ensure_oracle_critic(123).is_err(),
                "ensure_oracle_critic must hard-reject v2_arch_version != 3"
            );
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
                ..Default::default()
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
        let rw = V2RewardCond::new(RankWeights::OPENSKILL, 0.0);
        let mut ring_ref = V2RingHistory::new(engine.config());
        let mut ref_outs = Vec::new();
        let mut ref_oras = Vec::new();
        for ks in &seq_states {
            let mask = ks.legal_v2_actions(0);
            let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
            let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, 0));
            let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);

            // Gate 2 invariant check on every step:
            // 1) `sum(v_dp[0..4]) == 0` & `[4_rel, 4_rank]` doubly-zero-sum + `col 4` seat-mean zero-sum!
            assert!(out.v_dp[0..4].iter().sum::<f32>().abs() < 1e-5);
            let oq = out.oracle_q.as_ref().unwrap();
            for rel in 0..4 {
                assert!(oq.v_base[rel][0..4].iter().sum::<f32>().abs() < 1e-5);
            }
            for r in 0..5 {
                let col_sum: f32 = (0..4).map(|rel| oq.v_base[rel][r]).sum();
                assert!(col_sum.abs() < 1e-5);
            }
            for a in mask.iter() {
                let qa = &oq.q_actions[a.index()];
                for rel in 0..4 {
                    assert!(qa[rel][0..4].iter().sum::<f32>().abs() < 1e-5);
                }
                for r in 0..5 {
                    let col_sum: f32 = (0..4).map(|rel| qa[rel][r]).sum();
                    assert!(col_sum.abs() < 1e-5);
                }
            }
            // 2) Exact uniform-legal-mean Dueling centering: `mean_{a in legal} Q(s, a)[rel][c] == V_base(s)[rel][c]`!
            let legal_cnt = mask.count().max(1) as f32;
            for rel in 0..4 {
                for r in 0..5 {
                    let expected_q: f32 = mask
                        .iter()
                        .map(|a| oq.q_actions[a.index()][rel][r])
                        .sum::<f32>()
                        / legal_cnt;
                    assert!(
                        (expected_q - oq.v_base[rel][r]).abs() < 1e-5,
                        "Dueling Q_oracle uniform-mean expectation drift on [rel={rel}][c={r}]: {expected_q} vs {}",
                        oq.v_base[rel][r]
                    );
                }
            }
            ref_oras.push(ora);
            ref_outs.push((mask, out));
        }
        let mask3_ref = ks3.legal_v2_actions(0);
        let obs3_ref = V2EntityObs::encode(&ks3, 0, rw, alpha, false);
        let ora3_ref = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3, 0));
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
        // MUST produce 100% bit-identical `V2OracleObs` and `Q_oracle`!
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
            let ora_wa = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_wall_a, 0));
            let ora_wb = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_wall_b, 0));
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
                let ora_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_p, 0));
                // Encoding-level exact S_3 equivariance check!
                assert_eq!(
                    ora_p,
                    permute_v2_oracle_obs_s3(&ref_oras[step_idx], perm),
                    "V2OracleObs encoding S_3 mismatch at step {step_idx} perm {perm:?}"
                );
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
                    for rel in 0..4 {
                        for r in 0..4 {
                            let dq = (perm_q[a][rel][r] - oq_p.q_actions[a][rel][r]).abs();
                            assert!(
                                dq < 1e-5,
                                "Gate 2 S_3 violation on Q_oracle[{a}][{rel}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
                            );
                        }
                    }
                }
                for r in 0..4 {
                    assert!((ref_out.v_dp[r] - out_p.v_dp[r]).abs() < 1e-5);
                    for rel in 0..4 {
                        assert!(
                            (ref_out.oracle_q.as_ref().unwrap().v_base[rel][r]
                                - oq_p.v_base[rel][r])
                                .abs()
                                < 1e-5
                        );
                    }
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
            let ora3_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks3_p, 0));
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
                    assert_eq!(&t3.data[0..40 * od], &t4.data[0..40 * od]);
                    assert!(t3.data[40 * od..60 * od].iter().all(|&v| v == 0.0));
                    assert_eq!(&t3.data[60 * od..80 * od], &t4.data[60 * od..80 * od]);
                }
                "ftt.q_oracle.a_global.bias" => {
                    assert_eq!(&t3.data[0..40], &t4.data[0..40]);
                    assert_eq!(&t3.data[40..60], &[0.0; 20]);
                    assert_eq!(&t3.data[60..80], &t4.data[60..80]);
                }
                "ftt.embed.cont_reg.weight" | "ftt.q_oracle.embed.cont_reg.weight" => {
                    let cols = t3.shape[1];
                    for r in 0..t3.shape[0] {
                        assert_eq!(t3.data[r * cols + 15], 0.0);
                        for c in 0..cols {
                            if c != 15 {
                                assert_eq!(t3.data[r * cols + c], t4.data[r * cols + c]);
                            }
                        }
                    }
                }
                "ftt.embed.cont_reg.bias" | "ftt.q_oracle.embed.cont_reg.bias" => {
                    let w_name = t3.name.replace(".bias", ".weight");
                    let w4 = w_4p.get(&w_name).unwrap();
                    let cols = w4.shape[1];
                    for r in 0..t3.data.len() {
                        assert!((t3.data[r] - (t4.data[r] + w4.data[r * cols + 15])).abs() < 1e-6);
                    }
                }
                name if name.contains(".cond_gb.")
                    || name.contains(".output_cond_gb.")
                    || name.contains(".out_cond_gb.") =>
                {
                    assert!(
                        t3.data.iter().all(|&v| v == 0.0),
                        "AdaRMSNorm(Δw) gate {} must be reset to zero on 4P->3P transfer",
                        t3.name
                    );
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
        // Re-populate non-zero `cond_gb` weights on the 3P model so Section 3 exercises active `AdaRMSNorm(Δw)` S_2 equivariance too!
        for (t4, t3) in w_4p.tensors.iter().zip(w_3p.tensors.iter_mut()) {
            if t3.name.contains("cond_gb.") {
                t3.data.copy_from_slice(&t4.data);
            }
        }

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

        let rw = V2RewardCond::TENHOU_SANMA_ORIGIN;
        let alpha = 0.01f32;
        let mut ring_ref = V2RingHistory::new(engine.config());
        let mut ref_outs = Vec::new();
        for ks in [&ks0, &ks1] {
            let mask = ks.legal_v2_actions(0);
            let obs = V2EntityObs::encode(ks, 0, rw, alpha, false);
            let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(ks, 0));
            let out = engine.v2_forward_with_ring(&mut ring_ref, &obs, Some(&ora), mask, rw, true);

            // Gate 2 Sanma active-[0..3] zero-sum and `rank = 3` / `rel = 3` strict 0.0 assertions (col 4 active!)
            assert_eq!(
                out.v_dp[3], 0.0,
                "Sanma pub_value rank=3 must be strictly 0.0"
            );
            assert!(out.v_dp[0..3].iter().sum::<f32>().abs() < 1e-5);
            let oq = out.oracle_q.as_ref().unwrap();
            for rel in 0..3 {
                assert_eq!(oq.v_base[rel][3], 0.0);
                assert!(oq.v_base[rel][0..3].iter().sum::<f32>().abs() < 1e-5);
            }
            assert_eq!(
                oq.v_base[3], [0.0; 5],
                "Sanma dummy seat rel=3 must be strictly 0.0"
            );
            for r in [0usize, 1, 2, 4] {
                let col_sum: f32 = (0..3).map(|rel| oq.v_base[rel][r]).sum();
                assert!(col_sum.abs() < 1e-5);
            }
            for a in 0..NUM_V2_ACTIONS {
                assert_eq!(oq.q_actions[a][3], [0.0; 5]);
                for rel in 0..3 {
                    assert_eq!(oq.q_actions[a][rel][3], 0.0);
                }
            }
            ref_outs.push((mask, out));
        }

        // Verify `ora_seat_proj(bias=false)` dummy seat `rel = 3` (`ora.global[48..72]`) strict zero leak!
        {
            let mask0 = ks0.legal_v2_actions(0);
            let obs0 = V2EntityObs::encode(&ks0, 0, rw, alpha, false);
            let mut ora_poison = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks0, 0));
            for g in &mut ora_poison.global[48..72] {
                *g = 999.0;
            }
            let mut ring_poison = V2RingHistory::new(engine.config());
            let out_poison = engine.v2_forward_with_ring(
                &mut ring_poison,
                &obs0,
                Some(&ora_poison),
                mask0,
                rw,
                true,
            );
            assert_eq!(
                out_poison.oracle_q.as_ref().unwrap().v_base,
                ref_outs[0].1.oracle_q.as_ref().unwrap().v_base,
                "Sanma dummy seat rel=3 leaked into Q_oracle!"
            );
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
        let ora2_ref = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks2, 0));
        let out2_ref =
            engine.v2_probe_with_ring(&mut probe_ref, &obs2_ref, Some(&ora2_ref), mask2_ref, rw);
        let tbl_ref = engine.v2_forward_table_values(&[table_obs_of(&ks2, 0)], &[rw])[0];
        assert_eq!(
            tbl_ref[3], 0.0,
            "Sanma TableValueHead rank=3 must be strictly 0.0"
        );
        assert!(tbl_ref[0..3].iter().sum::<f32>().abs() < 1e-5);

        for perm in S2_SANMA_PERMUTATIONS {
            let mut ring_p = V2RingHistory::new(engine.config());
            for (step_idx, ks) in [&ks0, &ks1].iter().enumerate() {
                let ks_p = permute_kyoku_state_s3(ks, perm);
                let mask_p = ks_p.legal_v2_actions(0);
                assert_eq!(mask_p, ref_outs[step_idx].0.permute_suit(&perm));
                let obs_p = V2EntityObs::encode(&ks_p, 0, rw, alpha, false);
                let ora_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks_p, 0));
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
                    for rel in 0..4 {
                        for r in 0..4 {
                            let dq = (perm_q[a][rel][r] - oq_p.q_actions[a][rel][r]).abs();
                            assert!(
                                dq < 1e-5,
                                "Sanma S_2 violation on Q_oracle[{a}][{rel}][{r}] step={step_idx} perm={perm:?}: diff={dq}"
                            );
                        }
                    }
                }
                for r in 0..4 {
                    assert!((ref_out.v_dp[r] - out_p.v_dp[r]).abs() < 1e-5);
                    for rel in 0..4 {
                        assert!(
                            (ref_out.oracle_q.as_ref().unwrap().v_base[rel][r]
                                - oq_p.v_base[rel][r])
                                .abs()
                                < 1e-5
                        );
                    }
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
            let ora2_p = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ks2_p, 0));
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
                V2RewardCond::TENHOU_ORIGIN,
                0.003 * (step as f32 + 1.0),
                false,
            ));
            oras_a.push(V2OracleObs::encode(V2OracleHandsView::from_kyoku(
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
                V2RewardCond::new(RankWeights::OPENSKILL, 0.0),
                0.012 * (step as f32 + 1.0),
                false,
            ));
            oras_b.push(V2OracleObs::encode(V2OracleHandsView::from_kyoku(
                &ksb, ksb.oya,
            )));
            masks_b.push(mb);
        }

        // Reference Pure-CPU RingPool outputs across 3 steps + clone + probe
        cpu_eng.v2_pool_init(4);
        cpu_eng.v2_pool_reset_slots(&[0, 1, 2, 3]);
        let rws = [
            V2RewardCond::TENHOU_ORIGIN,
            V2RewardCond::new(RankWeights::OPENSKILL, 0.0),
        ];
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
            V2RewardCond::TENHOU_ORIGIN,
            true,
        );
        let mut ref_probe = ref_ring.probe();
        let ref_p1 = cpu_eng.v2_probe_with_ring(
            &mut ref_probe,
            &frames_a[1],
            Some(&oras_a[1]),
            masks_a[1],
            V2RewardCond::TENHOU_ORIGIN,
        );
        let ref_p2 = cpu_eng.v2_probe_with_ring(
            &mut ref_probe,
            &frames_a[2],
            Some(&oras_a[2]),
            masks_a[2],
            V2RewardCond::TENHOU_ORIGIN,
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
                            diff < 1e-5,
                            "Gate 2 {bname} step={step} bi={bi} action={a} logit parity error: {diff}"
                        );
                        for rel in 0..4 {
                            for r in 0..4 {
                                let d_q =
                                    (ref_pool_outs[step][bi].oracle_q.as_ref().unwrap().q_actions
                                        [a][rel][r]
                                        - commit_out[bi].oracle_q.as_ref().unwrap().q_actions[a]
                                            [rel][r])
                                        .abs();
                                assert!(
                                    d_q < 1e-5,
                                    "Gate 2 {bname} step={step} bi={bi} action={a} rel={rel} r={r} Q_oracle parity error: {d_q}"
                                );
                            }
                        }
                    }
                    for r in 0..4 {
                        assert!(
                            (ref_pool_outs[step][bi].v_dp[r] - commit_out[bi].v_dp[r]).abs() < 1e-5
                        );
                    }
                    for opp in 0..3 {
                        for t in 0..34 {
                            assert!(
                                (ref_pool_outs[step][bi].opp_wait_probs[opp][t]
                                    - commit_out[bi].opp_wait_probs[opp][t])
                                    .abs()
                                    < 1e-5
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
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            let mut tr_probe = tr_ring.probe();
            let tp1 = t_eng.v2_probe_with_ring(
                &mut tr_probe,
                &frames_a[1],
                Some(&oras_a[1]),
                masks_a[1],
                V2RewardCond::TENHOU_ORIGIN,
            );
            let tp2 = t_eng.v2_probe_with_ring(
                &mut tr_probe,
                &frames_a[2],
                Some(&oras_a[2]),
                masks_a[2],
                V2RewardCond::TENHOU_ORIGIN,
            );
            for a in 0..NUM_V2_ACTIONS {
                assert!((ref_p1.policy_logits[a] - tp1.policy_logits[a]).abs() < 1e-4);
                assert!((ref_p2.policy_logits[a] - tp2.policy_logits[a]).abs() < 1e-4);
            }

            let t_tbl = t_eng.forward_table_values(&tbl_batch, &rws);
            for bi in 0..2 {
                for r in 0..5 {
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
            eval_mb.cond6_f32.extend_from_slice(&rw.cond_in6(4));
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
                for r in 0..5 {
                    assert!((seq_eval.pub_v_dp[idx * 5 + r] - ref_o.v_dp[r]).abs() < 1e-5);
                    for rel in 0..4 {
                        let flat_20 = idx * 20 + rel * 5 + r;
                        assert!(
                            (seq_eval.q_exec[flat_20]
                                - ref_o.oracle_q.as_ref().unwrap().q_actions[act][rel][r])
                                .abs()
                                < 1e-5
                        );
                    }
                }
            }
        }

        // Gate 2.3: Super-window `ftt_window = 16, T = 40` causal band-mask parity `< 1e-5`
        // between incremental `V2RingHistory` and C++ `v2_eval_sequences_no_grad` (covering both Actor & 6-layer `Q_oracle`)!
        {
            let mut sw_cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
            sw_cfg.ftt_window = 16;
            let mut sw_w = make_nonzero_v2_test_weights(4016);
            sw_w.config.ftt_window = 16;
            let _ = sw_cfg;
            let sw_cpu = InferenceEngine::new_pure_cpu(sw_w.clone());
            let sw_tr =
                TrainEngine::new(&sw_w, OptimGroupConfig::online_rl(), use_cuda, false, false)
                    .unwrap();

            let mut sw_ring = V2RingHistory::new(&sw_w.config);
            let t_long = 40usize;
            let ml_cond = V2RewardCond::new(RankWeights::M_LEAGUE, 0.50);
            let mut sw_eval_mb = V2SeqEvalMicroBatch {
                batch_seqs: 1,
                max_seq_len: t_long,
                seq_lens: vec![t_long as i32],
                cond6_f32: ml_cond.cond_in6(4).to_vec(),
                ..Default::default()
            };
            let mut ring_lps = Vec::with_capacity(t_long);
            let mut ring_q20 = Vec::with_capacity(t_long);
            let mut ksw = gs_b.kyoku.clone();
            for ti in 0..t_long {
                if ti >= 1 {
                    ksw.push_public_event(
                        (ti % 4) as u8,
                        PublicEventKind::Tedashi,
                        Tile34((ti % 34) as u8),
                        false,
                    );
                }
                let m = ksw.legal_v2_actions(ksw.oya);
                let act = m.first_action().unwrap().index();
                let a_cur = 0.0024 + (ti as f32 * 0.00003);
                let fr = V2EntityObs::encode(&ksw, ksw.oya, ml_cond, a_cur, false);
                let or_obs = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&ksw, ksw.oya));
                let ro_ring = sw_cpu.v2_forward_with_ring(
                    &mut sw_ring,
                    &fr,
                    Some(&or_obs),
                    m,
                    ml_cond,
                    true,
                );
                ring_lps.push(ro_ring.masked_log_probs[act]);
                ring_q20.push(ro_ring.oracle_q.unwrap().q_actions[act]);

                for ent in 0..V2_NUM_ENTITIES {
                    sw_eval_mb.cells_i16.extend_from_slice(&fr.cells[ent]);
                    sw_eval_mb.cont_f32.extend_from_slice(&fr.cont[ent]);
                }
                sw_eval_mb.alphas_f32.push(fr.alpha);
                sw_eval_mb.legal_masks_u64.extend_from_slice(&m.0);
                sw_eval_mb.executed_actions.push(act as i64);
                sw_eval_mb.ora_sp.extend_from_slice(&or_obs.spatial);
                sw_eval_mb.ora_gl.extend_from_slice(&or_obs.global);
            }
            let sw_seq = sw_tr.v2_eval_sequences_no_grad(&sw_eval_mb);
            for ti in 0..t_long {
                let dlp = (sw_seq.exec_log_probs[ti] - ring_lps[ti]).abs();
                assert!(
                    dlp < 1e-5,
                    "T > ftt_window Actor parity failed at t={ti}: diff={dlp}"
                );
                for rel in 0..4 {
                    for r in 0..5 {
                        let dq =
                            (sw_seq.q_exec[ti * 20 + rel * 5 + r] - ring_q20[ti][rel][r]).abs();
                        assert!(
                            dq < 1e-5,
                            "T > ftt_window Q_oracle parity failed at t={ti} [{rel}][{r}]: diff={dq}"
                        );
                    }
                }
            }
        }

        // Gate 3 & Gate 4 core checks on `V2SeqTrainMicroBatch`:
        let bt = b_seq * t_pad;
        let train_mb = V2SeqTrainMicroBatch {
            batch_seqs: b_seq,
            max_seq_len: t_pad,
            seq_lens: eval_mb.seq_lens.clone(),
            cells_i16: eval_mb.cells_i16.clone(),
            cont_f32: eval_mb.cont_f32.clone(),
            alphas_f32: eval_mb.alphas_f32.clone(),
            cond6_f32: eval_mb.cond6_f32.clone(),
            table_batch_size: 2,
            table_obs_f32: {
                let mut v = Vec::new();
                v.extend_from_slice(&tbl_batch[0]);
                v.extend_from_slice(&tbl_batch[1]);
                v
            },
            table_cond6_f32: eval_mb.cond6_f32.clone(),
            terminal_v5: vec![0.45, 0.05, -0.15, -0.35, 0.5, -0.30, -0.10, 0.15, 0.25, -0.5],
            legal_masks_u64: eval_mb.legal_masks_u64.clone(),
            executed_actions: eval_mb.executed_actions.clone(),
            valid_frame_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            actor_active_mask: vec![1.0, 1.0, 1.0, 1.0, 1.0, 0.0],
            target_g20: [
                0.40f32, 0.10, -0.20, -0.30, 0.3, -0.15, 0.25, 0.05, -0.15, -0.1, -0.10, -0.20,
                0.25, 0.05, -0.1, -0.15, -0.15, -0.10, 0.40, -0.1,
            ]
            .repeat(bt),
            ora_sp: eval_mb.ora_sp.clone(),
            ora_gl: eval_mb.ora_gl.clone(),
            aux_wait_targets: vec![0.0; bt * 3 * 34],
            aux_own_targets: vec![0.0; bt * 3 * 34],
            aux_danger_targets: vec![0.0; bt * 3 * 34],
            ending_targets: vec![2, 5],
            target_policy_probs: None,
            old_probs: seq_eval.old_probs.clone(),
            old_log_probs: seq_eval.exec_log_probs.clone(),
            tilde_q_adv684: vec![0.0; bt * NUM_V2_ACTIONS],
            tilde_residuals: vec![1.2, -0.8, 0.9, 1.1, -0.7, 0.0],
            beh_corrs: vec![1.0; bt],
        };
        let denoms = V2GlobalDenoms::from_single_microbatch(&train_mb);

        // (3A) Critic Warmup (`CriticWithPubAux` + `v2_update_ema(0.990, false)`):
        // Actor Master + Actor EMA frozen 100% bit-identically, Critic Muon + Critic AdamW update!
        let pre_critic_w = train_eng.export_weights();
        let pre_critic_ema = train_eng.export_ema_weights();
        train_eng.v2_zero_grad();
        let cw0 = train_eng.v2_accum_seq_microbatch(
            &train_mb,
            V2TrainMode::CriticWithPubAux,
            denoms,
            0.003,
            1.0,
            0.2,
        );
        let cw_gn = train_eng.v2_step_muon_adamw(&V2MuonAdamwConfig::vrpo_critic_only(2.5e-4));
        train_eng.v2_update_ema(0.990, false);
        assert_eq!(cw_gn.actor_grad_norm, 0.0);
        assert!(cw_gn.critic_grad_norm.is_finite() && cw_gn.critic_grad_norm > 0.0);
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
            "FTT backbone must remain 100% frozen in CriticWithPubAux"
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
            "Actor EMA must remain 100% frozen when include_actor = false"
        );
        assert_eq!(
            pre_critic_w.get("ftt.readout.tile.weight").unwrap().data,
            post_critic_w.get("ftt.readout.tile.weight").unwrap().data,
            "Actor readout must remain 100% frozen in CriticWithPubAux"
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
            "Independent 6-layer Q_oracle Muon matrices must actively update!"
        );
        assert_ne!(
            pre_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
            post_critic_w.get("ftt.q_oracle.v_fc2.bias").unwrap().data,
            "Q_oracle must update during CriticWithPubAux"
        );
        assert_ne!(
            pre_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
            post_critic_w.get("ftt.table_value.fc3.bias").unwrap().data,
            "TableValueHead must update during CriticWithPubAux"
        );
        assert!(cw0.q_oracle_loss.is_finite());

        // (3B) Exact `Muon` Q/K/V Chunked FP32 (`match_rms_adamw`) Newton-Schulz Verification
        // + Gate 4 Per-Block Gradient Checkpointing (`use_checkpointing = true` vs `false`) All-200+-Tensor Parity!
        {
            let ckpt_eng =
                TrainEngine::new(&v2_w, OptimGroupConfig::online_rl(), use_cuda, false, false)
                    .unwrap();
            let ref_autograd_eng =
                TrainEngine::new(&v2_w, OptimGroupConfig::online_rl(), use_cuda, false, false)
                    .unwrap();

            ckpt_eng.v2_zero_grad();
            let m_ckpt = ckpt_eng.v2_accum_seq_microbatch_with_ckpt(
                &train_mb,
                V2TrainMode::JointSl,
                denoms,
                0.003,
                1.0,
                0.2,
                true,
            );
            ref_autograd_eng.v2_zero_grad();
            let m_ref = ref_autograd_eng.v2_accum_seq_microbatch_with_ckpt(
                &train_mb,
                V2TrainMode::JointSl,
                denoms,
                0.003,
                1.0,
                0.2,
                false,
            );
            assert!((m_ckpt.policy_loss - m_ref.policy_loss).abs() < 1e-5);
            assert!((m_ckpt.q_oracle_loss - m_ref.q_oracle_loss).abs() < 1e-5);

            let g_ckpt = ckpt_eng.v2_export_grads();
            let g_ref = ref_autograd_eng.v2_export_grads();
            assert!(
                g_ckpt
                    .get("ftt.cond.fc1.weight")
                    .unwrap()
                    .data
                    .iter()
                    .any(|&x| x.abs() > 1e-6),
                "ftt.cond.fc1.weight gradient must be strictly non-zero under non-Tenhou delta_w!"
            );
            assert!(
                g_ckpt
                    .get("ftt.q_oracle.cond.fc1.weight")
                    .unwrap()
                    .data
                    .iter()
                    .any(|&x| x.abs() > 1e-6),
                "ftt.q_oracle.cond.fc1.weight gradient must be strictly non-zero under non-Tenhou delta_w!"
            );
            for (tc, tr) in g_ckpt.tensors.iter().zip(g_ref.tensors.iter()) {
                assert_eq!(tc.name, tr.name);
                let max_err = tc
                    .data
                    .iter()
                    .zip(tr.data.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "Gate 4 checkpointed vs uncheckpointed gradient mismatch on {}: max_err={max_err}",
                    tc.name
                );
            }

            let w_before = ckpt_eng.export_weights();
            let lr_mu = 1.0e-3f32;
            let cfg_mu = V2MuonAdamwConfig {
                muon_lr: lr_mu,
                muon_critic_lr: lr_mu,
                muon_momentum: 0.95,
                adamw_actor_lr: 1.0e-4,
                adamw_critic_lr: 1.0e-4,
                actor_weight_decay: 0.01,
                critic_weight_decay: 0.01,
                max_grad_norm: 1.0e9,
            };
            let gn = ckpt_eng.v2_step_muon_adamw(&cfg_mu);
            assert!(gn.actor_grad_norm > 0.0 && gn.critic_grad_norm > 0.0);
            let w_after = ckpt_eng.export_weights();
            let optim_st = ckpt_eng.export_optimizer_state();

            let pt_name = "ftt.blocks.0.temporal.qkv.weight";
            let idx_p = w_before
                .tensors
                .iter()
                .position(|t| t.name == pt_name)
                .unwrap();
            let wb = &w_before.tensors[idx_p];
            let wa = &w_after.tensors[idx_p];
            // Step 1 momentum `exp_avg` equals `0.95 * 0 + (1 - 0.95) * g = 0.05 * g`,
            // and Nesterov `g.lerp(mom, 0.95) = 0.0975 * g`!
            let mom_recorded = &optim_st.exp_avg.tensors[idx_p].data;
            let d_in = v2_w.config.d_model;
            let t_q = v2_w.config.temporal_q_dim();
            let t_kv = v2_w.config.temporal_kv_dim();
            let chunks = [(0usize, t_q), (t_q, t_kv), (t_q + t_kv, t_kv)];

            for (row_off, rows) in chunks {
                let m_slice = &mom_recorded[row_off * d_in..(row_off + rows) * d_in];
                let nesterov_in: Vec<f32> = m_slice.iter().map(|&m| (0.0975 / 0.05) * m).collect();
                let ref_ortho = muon_newton_schulz_orthogonalize_f32(&nesterov_in, rows, d_in);
                for k in 0..(rows * d_in) {
                    let expected_after =
                        wb.data[row_off * d_in + k] * (1.0 - lr_mu * 0.01) - lr_mu * ref_ortho[k];
                    let actual_after = wa.data[row_off * d_in + k];
                    assert!(
                        (actual_after - expected_after).abs() < 1e-5,
                        "Gate 3 Muon Q/K/V chunk ({row_off}..{}) mismatch at {k}: actual={actual_after} vs expected={expected_after}",
                        row_off + rows
                    );
                }
            }
        }

        // (3C) `JointSl` + `+200.0` illegal logit NaN-immunity + `100x` Critic loss Actor step invariance + Optimizer State Resume Parity!
        {
            let mut spike_w = train_eng.export_weights();
            spike_w.get_mut("ftt.readout.global.bias").unwrap().data[2] = 200.0; // KITA (682) is illegal in 4P!
            train_eng.import_weights(&spike_w).unwrap();

            let sl_cfg = V2MuonAdamwConfig::stage1_sl(1.5e-3);

            // Verify Gate 4: scaling Critic loss by `100x` in `JointSl` leaves Actor weights 100% bit-identical!
            {
                let eng_1x = TrainEngine::new(
                    &spike_w,
                    OptimGroupConfig::online_rl(),
                    use_cuda,
                    false,
                    false,
                )
                .unwrap();
                let eng_100x = TrainEngine::new(
                    &spike_w,
                    OptimGroupConfig::online_rl(),
                    use_cuda,
                    false,
                    false,
                )
                .unwrap();
                eng_1x.v2_zero_grad();
                let _ = eng_1x.v2_accum_seq_microbatch(
                    &train_mb,
                    V2TrainMode::JointSl,
                    denoms,
                    0.003,
                    1.0,
                    0.2,
                );
                let gn_1x = eng_1x.v2_step_muon_adamw(&sl_cfg);

                eng_100x.v2_zero_grad();
                let _ = eng_100x.v2_accum_seq_microbatch(
                    &train_mb,
                    V2TrainMode::JointSl,
                    denoms,
                    0.003,
                    100.0,
                    0.2,
                );
                let gn_100x = eng_100x.v2_step_muon_adamw(&sl_cfg);
                assert!((gn_1x.actor_grad_norm - gn_100x.actor_grad_norm).abs() < 1e-6);
                let w_1x = eng_1x.export_weights();
                let w_100x = eng_100x.export_weights();
                for (t1, t100) in w_1x.tensors.iter().zip(w_100x.tensors.iter()) {
                    if JanriWeights::is_v2_actor_param(&t1.name) {
                        assert_eq!(
                            t1.data, t100.data,
                            "Gate 4 failed: 100x Critic loss altered Actor parameter {}!",
                            t1.name
                        );
                    }
                }
            }

            let mut dist_mb = train_mb.clone();
            let mut t_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
            for idx in 0..bt {
                let act = dist_mb.executed_actions[idx] as usize;
                t_probs[idx * NUM_V2_ACTIONS + act] = 1.0;
            }
            dist_mb.target_policy_probs = Some(t_probs);

            train_eng.v2_zero_grad();
            let dm0 = train_eng.v2_accum_seq_microbatch(
                &dist_mb,
                V2TrainMode::JointSl,
                denoms,
                0.003,
                1.0,
                0.2,
            );
            let gn0 = train_eng.v2_step_muon_adamw(&sl_cfg);
            assert!(
                gn0.actor_grad_norm.is_finite()
                    && gn0.actor_grad_norm > 0.0
                    && gn0.critic_grad_norm.is_finite()
                    && gn0.critic_grad_norm > 0.0,
                "NaN immunity failed: gn0={gn0:?}"
            );

            let mut dm_last = dm0;
            for _ in 0..4 {
                train_eng.v2_zero_grad();
                dm_last = train_eng.v2_accum_seq_microbatch(
                    &dist_mb,
                    V2TrainMode::JointSl,
                    denoms,
                    0.003,
                    1.0,
                    0.2,
                );
                let gn = train_eng.v2_step_muon_adamw(&sl_cfg);
                assert!(gn.actor_grad_norm.is_finite() && gn.critic_grad_norm.is_finite());
            }
            assert!(
                dm_last.policy_loss < dm0.policy_loss,
                "JointSl policy_loss did not decrease: {} -> {}",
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
            let _ = train_eng.v2_accum_seq_microbatch(
                &dist_mb,
                V2TrainMode::JointSl,
                denoms,
                0.003,
                1.0,
                0.2,
            );
            let _ = train_eng.v2_step_muon_adamw(&sl_cfg);
            train_eng.v2_update_ema(0.9992, true);

            resumed_eng.v2_zero_grad();
            let _ = resumed_eng.v2_accum_seq_microbatch(
                &dist_mb,
                V2TrainMode::JointSl,
                denoms,
                0.003,
                1.0,
                0.2,
            );
            let _ = resumed_eng.v2_step_muon_adamw(&sl_cfg);
            resumed_eng.v2_update_ema(0.9992, true);

            let w_cont = train_eng.export_weights();
            let w_res = resumed_eng.export_weights();
            let ema_cont = train_eng.export_ema_weights();
            let ema_res = resumed_eng.export_ema_weights();
            for ((ta, tb), (ea, eb)) in w_cont
                .tensors
                .iter()
                .zip(w_res.tensors.iter())
                .zip(ema_cont.tensors.iter().zip(ema_res.tensors.iter()))
            {
                assert_eq!(
                    ta.data, tb.data,
                    "resumed Muon+AdamW drifted from continuous run on {}",
                    ta.name
                );
                assert_eq!(
                    ea.data, eb.data,
                    "resumed EMA drifted from continuous run on {}",
                    ea.name
                );
            }
        }
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_hotfix_p0_1_dueling_q_oracle_active_off_policy_unbiased_fixed_point() {
        use janri_core::NUM_V2_ACTIONS;
        use janri_obs::{
            V2_ABSENT_CELL, V2_CONT_DIM, V2_MAX_SLOTS, V2_NUM_ENTITIES, V2_ORACLE_GLOBAL_DIM,
            V2_ORACLE_SPATIAL_CHANNELS,
        };

        let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg.has_oracle_critic = true;
        let weights = JanriWeights::init(cfg, 2_026_122_301);
        let use_cuda = TorchEngine::cuda_is_available();
        let eng = TrainEngine::new(
            &weights,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();

        // Sequence of `B = 2` trajectories, `T = 2` frames:
        // - `t = 0`: ACTIVE 2-action state (`A_legal = {0, 1}`).
        //   Behavior policy took action `0` (reward `+0.30`) on sample `b = 0` and blunder action `1`
        //   (reward `-0.30`) on sample `b = 1` (`50% / 50%` behavior mix, empirical mean `0.0`),
        //   while current evaluation policy `pi_eval` puts `100%` mass (`[1.0, 0.0]`) on action `0`!
        // - `t = 1`: PASSIVE forced single-action state (`A_legal = {NOOP}`, `actor_active_mask = 0.0`)
        //   with deterministic target `+0.15`.
        let b = 2usize;
        let t_max = 2usize;
        let bt = b * t_max;
        let mut cells_i16 = vec![V2_ABSENT_CELL; bt * V2_NUM_ENTITIES * V2_MAX_SLOTS];
        let mut cont_f32 = vec![0.0f32; bt * V2_NUM_ENTITIES * V2_CONT_DIM];
        let ora_sp = vec![0.1f32; bt * V2_ORACLE_SPATIAL_CHANNELS * 34];
        let mut ora_gl = vec![0.0f32; bt * V2_ORACLE_GLOBAL_DIM];
        for bi in 0..b {
            let f0 = bi * t_max;
            let f1 = bi * t_max + 1;
            cells_i16[f0 * V2_NUM_ENTITIES * V2_MAX_SLOTS] = 0;
            cont_f32[f0 * V2_NUM_ENTITIES * V2_CONT_DIM] = 1.0;
            ora_gl[f0 * V2_ORACLE_GLOBAL_DIM] = 0.5;

            cells_i16[f1 * V2_NUM_ENTITIES * V2_MAX_SLOTS] = 1;
            cont_f32[f1 * V2_NUM_ENTITIES * V2_CONT_DIM + 1] = -1.0;
            ora_gl[f1 * V2_ORACLE_GLOBAL_DIM + 1] = -0.5;
        }

        let mut legal_masks_u64 = vec![0u64; bt * 11];
        let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
        let mut executed_actions = vec![0i64; bt];
        let valid_frame_mask = vec![1.0f32; bt];
        let mut actor_active_mask = vec![0.0f32; bt];
        let mut target_g20 = vec![0.0f32; bt * 20];

        let set_zero_sum_g20 = |dst: &mut [f32], val: f32| {
            dst[0] = val;
            dst[1] = -val;
            dst[5] = -val;
            dst[6] = val;
        };

        for bi in 0..b {
            let f0 = bi * t_max;
            legal_masks_u64[f0 * 11] = 0b11;
            old_probs[f0 * NUM_V2_ACTIONS] = 1.0;
            actor_active_mask[f0] = 1.0;
            if bi == 0 {
                executed_actions[f0] = 0;
                set_zero_sum_g20(&mut target_g20[f0 * 20..(f0 + 1) * 20], 0.30);
            } else {
                executed_actions[f0] = 1;
                set_zero_sum_g20(&mut target_g20[f0 * 20..(f0 + 1) * 20], -0.30);
            }

            let f1 = bi * t_max + 1;
            let noop = janri_core::V2Action::NOOP.index();
            legal_masks_u64[f1 * 11 + (noop >> 6)] = 1u64 << (noop & 63);
            old_probs[f1 * NUM_V2_ACTIONS + noop] = 1.0;
            executed_actions[f1] = noop as i64;
            actor_active_mask[f1] = 0.0;
            set_zero_sum_g20(&mut target_g20[f1 * 20..(f1 + 1) * 20], 0.15);
        }

        let mb = V2SeqTrainMicroBatch {
            batch_seqs: b,
            max_seq_len: t_max,
            seq_lens: vec![t_max as i32; b],
            cells_i16,
            cont_f32,
            alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA; bt],
            cond6_f32: vec![0.0f32; b * 6],
            legal_masks_u64,
            executed_actions,
            valid_frame_mask,
            actor_active_mask,
            target_g20,
            ora_sp: ora_sp.clone(),
            ora_gl: ora_gl.clone(),
            aux_wait_targets: vec![0.0f32; bt * 3 * 34],
            aux_own_targets: vec![0.0f32; bt * 3 * 34],
            aux_danger_targets: vec![0.0f32; bt * 3 * 34],
            ending_targets: vec![0i64; b],
            target_policy_probs: None,
            old_probs,
            old_log_probs: vec![0.0f32; bt],
            tilde_q_adv684: Vec::new(),
            tilde_residuals: Vec::new(),
            beh_corrs: Vec::new(),
            table_batch_size: 1,
            table_obs_f32: vec![0.0f32; TABLE_OBS_DIM],
            table_cond6_f32: vec![0.0f32; 6],
            terminal_v5: vec![0.0f32; 5],
        };
        let denoms = V2GlobalDenoms::from_single_microbatch(&mb);
        let mut critic_cfg = V2MuonAdamwConfig::vrpo_critic_only(4e-3);
        critic_cfg.critic_weight_decay = 0.0;

        for _ in 0..160 {
            eng.v2_zero_grad();
            let _ = eng.v2_accum_seq_microbatch(
                &mb,
                V2TrainMode::CriticOnlyNoAux,
                denoms,
                0.003,
                1.0,
                0.0,
            );
            let _ = eng.v2_step_muon_adamw(&critic_cfg);
        }

        let mut trained_w = eng.export_weights();
        for pt in &mut trained_w.tensors {
            if pt.name == "ftt.readout.tile.weight" || pt.name == "ftt.readout.global.weight" {
                pt.data.fill(0.0);
            } else if pt.name == "ftt.readout.tile.bias" {
                pt.data.fill(-20.0);
                pt.data[0] = 20.0;
            }
        }
        let check_eng = TrainEngine::new(
            &trained_w,
            OptimGroupConfig::online_rl(),
            use_cuda,
            false,
            false,
        )
        .unwrap();
        let eval_mb = V2SeqEvalMicroBatch {
            batch_seqs: b,
            max_seq_len: t_max,
            seq_lens: vec![t_max as i32; b],
            cells_i16: mb.cells_i16.clone(),
            cont_f32: mb.cont_f32.clone(),
            alphas_f32: mb.alphas_f32.clone(),
            cond6_f32: mb.cond6_f32.clone(),
            reward_proj5_f32: Vec::new(),
            legal_masks_u64: mb.legal_masks_u64.clone(),
            executed_actions: mb.executed_actions.clone(),
            ora_sp,
            ora_gl,
        };
        let ev = check_eng.v2_eval_sequences_no_grad(&eval_mb);
        let v_base_active = ev.v_base[0];
        let q_opt_a0 = ev.q_exec[0];
        let q_blunder_a1 = ev.q_exec[2 * 20];
        let v_base_passive = ev.v_base[20];

        assert!(
            (q_opt_a0 - 0.30).abs() < 0.015 && (v_base_active - 0.30).abs() < 0.015,
            "v3 policy-expected out_v_base / Q(s,a0) mismatch! Expected +0.30 under pi=[1,0], got V_base={v_base_active:.4}, Q(s,a0)={q_opt_a0:.4}"
        );
        assert!(
            (q_blunder_a1 - (-0.30)).abs() < 0.015,
            "Expected Q(s, blunder a1)=-0.30, got {q_blunder_a1:.4}"
        );
        assert!(
            (v_base_passive - 0.15).abs() < 0.015,
            "Passive forced-frame V_base anchor failed! Expected +0.15, got {v_base_passive:.4}"
        );
    }

    #[cfg(feature = "libtorch")]
    #[test]
    fn test_hotfix_p0_3_cuda_bf16_fp32_6layer_residual_relu2_and_ring_pool_parity() {
        use janri_core::{GameState, NUM_V2_ACTIONS, RulesetConfig, V2Action, V2TableStepper};
        use janri_obs::{V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_CHANNELS};

        if !TorchEngine::cuda_is_available() {
            return;
        }

        // Full 6-layer depth (`36` sublayers across Actor + 6-layer `Q_oracle`) with `d = 128` for fast CI execution!
        let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg.num_layers = 6;
        cfg.oracle_layers = 6;
        cfg.d_model = 128;
        cfg.num_heads = 4;
        cfg.ffn_dim = 384;
        cfg.ftt_temporal_heads = 4;
        cfg.ftt_temporal_kv_heads = 2;
        cfg.oracle_dim = 128;
        cfg.oracle_heads = 4;
        cfg.oracle_temporal_heads = 4;
        cfg.oracle_temporal_kv_heads = 2;
        cfg.oracle_ffn_dim = 384;
        cfg.has_oracle_critic = true;

        let weights = JanriWeights::init(cfg, 2_026_122_303);

        // 1. Incremental `RingHistory` vs `RingPool` (`import_slot` + `clone_slots` + `forward_batch`) under CUDA BF16 & FP32
        let eng_fp32 = InferenceEngine::from_weights(weights.clone(), true, false).unwrap();
        let eng_bf16 = InferenceEngine::from_weights(weights.clone(), true, true).unwrap();

        let mut gs = GameState::new(RulesetConfig::tenhou_hanchan(), 9901);
        let mut stepper = V2TableStepper::new_all_v2(&gs.kyoku);
        let mut ring_fp32 = eng_fp32.v2_new_ring();
        let mut ring_bf16 = eng_bf16.v2_new_ring();

        for step_idx in 0..8 {
            let pending = stepper.pending_v2_frames_mask();
            if pending == 0 {
                break;
            }
            let dmk = stepper.is_awaiting_daiminkan_noop();
            let mut acts = [None; 4];
            for s in 0..4u8 {
                if (pending & (1u8 << s)) == 0 {
                    continue;
                }
                let mask = stepper.pending_v2_legal_mask(&gs.kyoku, s);
                if s == 0 {
                    let obs = V2EntityObs::encode(
                        &gs.kyoku,
                        0,
                        V2RewardCond::TENHOU_ORIGIN,
                        V2_DEFAULT_EVAL_ALPHA,
                        dmk,
                    );
                    let ora =
                        V2OracleObs::encode(janri_obs::V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
                    if step_idx == 4 {
                        eng_bf16.v2_pool_import_slot(0, &ring_bf16);
                        eng_bf16.v2_pool_clone_slots(&[0], &[3]);
                        let pool_outs = eng_bf16.v2_pool_forward_batch(
                            &[0, 3],
                            true,
                            &[obs, obs],
                            Some(&[ora.clone(), ora.clone()]),
                            &[mask, mask],
                            &[V2RewardCond::TENHOU_ORIGIN, V2RewardCond::TENHOU_ORIGIN],
                        );
                        let out_b = eng_bf16.v2_forward_with_ring(
                            &mut ring_bf16,
                            &obs,
                            Some(&ora),
                            mask,
                            V2RewardCond::TENHOU_ORIGIN,
                            true,
                        );
                        let out_f = eng_fp32.v2_forward_with_ring(
                            &mut ring_fp32,
                            &obs,
                            Some(&ora),
                            mask,
                            V2RewardCond::TENHOU_ORIGIN,
                            true,
                        );
                        for act in mask.iter() {
                            let ai = act.index();
                            assert!(
                                (pool_outs[0].policy_logits[ai] - out_b.policy_logits[ai]).abs()
                                    < 1e-4
                                    && (pool_outs[1].policy_logits[ai] - out_b.policy_logits[ai])
                                        .abs()
                                        < 1e-4,
                                "BF16 RingPool clone/import diverged from v2_forward_with_ring"
                            );
                            assert!(
                                (out_b.probs[ai] - out_f.probs[ai]).abs() < 0.02,
                                "6-layer BF16 vs FP32 probability drift too large at action {ai}: {} vs {}",
                                out_b.probs[ai],
                                out_f.probs[ai]
                            );
                        }
                        acts[0] = Some(out_b.greedy_action(mask));
                    } else {
                        let out_f = eng_fp32.v2_forward_with_ring(
                            &mut ring_fp32,
                            &obs,
                            Some(&ora),
                            mask,
                            V2RewardCond::TENHOU_ORIGIN,
                            true,
                        );
                        let out_b = eng_bf16.v2_forward_with_ring(
                            &mut ring_bf16,
                            &obs,
                            Some(&ora),
                            mask,
                            V2RewardCond::TENHOU_ORIGIN,
                            true,
                        );
                        for act in mask.iter() {
                            let ai = act.index();
                            assert!(
                                out_b.policy_logits[ai].is_finite()
                                    && (out_b.probs[ai] - out_f.probs[ai]).abs() < 0.02
                            );
                        }
                        acts[0] = Some(out_b.greedy_action(mask));
                    }
                } else {
                    acts[s as usize] = mask.first_action();
                }
            }
            for s in 0..4u8 {
                if let Some(a) = acts[s as usize]
                    && a == V2Action::NOOP
                    && (dmk
                        || matches!(gs.kyoku.phase, janri_core::DecisionPhase::MeldDiscard { actor } if actor != s))
                {
                    let _ = stepper.submit_v2_action(&mut gs.kyoku, s, a);
                    acts[s as usize] = None;
                }
            }
            for s in 0..4u8 {
                if let Some(a) = acts[s as usize] {
                    let _ = stepper.submit_v2_action(&mut gs.kyoku, s, a);
                }
            }
        }

        // 2. Sequence Forward + Checkpointed Backward under CUDA BF16 vs CUDA FP32 across all 3 V2TrainModes
        let tr_fp32 =
            TrainEngine::new(&weights, OptimGroupConfig::online_rl(), true, false, false).unwrap();
        let tr_bf16 =
            TrainEngine::new(&weights, OptimGroupConfig::online_rl(), true, true, false).unwrap();

        let b = 2usize;
        let t_max = 4usize;
        let bt = b * t_max;
        let mut legal_masks_u64 = vec![0u64; bt * 11];
        let mut target_policy_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
        let mut old_probs = vec![0.0f32; bt * NUM_V2_ACTIONS];
        for fi in 0..bt {
            legal_masks_u64[fi * 11] = 0b111;
            target_policy_probs[fi * NUM_V2_ACTIONS] = 0.5;
            target_policy_probs[fi * NUM_V2_ACTIONS + 1] = 0.3;
            target_policy_probs[fi * NUM_V2_ACTIONS + 2] = 0.2;
            old_probs[fi * NUM_V2_ACTIONS] = 0.4;
            old_probs[fi * NUM_V2_ACTIONS + 1] = 0.35;
            old_probs[fi * NUM_V2_ACTIONS + 2] = 0.25;
        }

        let mb = V2SeqTrainMicroBatch {
            batch_seqs: b,
            max_seq_len: t_max,
            seq_lens: vec![t_max as i32; b],
            cells_i16: vec![0i16; bt * janri_obs::V2_NUM_ENTITIES * janri_obs::V2_MAX_SLOTS],
            cont_f32: vec![0.25f32; bt * janri_obs::V2_NUM_ENTITIES * janri_obs::V2_CONT_DIM],
            alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA; bt],
            cond6_f32: vec![0.0f32; b * 6],
            legal_masks_u64,
            executed_actions: vec![0i64; bt],
            valid_frame_mask: vec![1.0f32; bt],
            actor_active_mask: vec![1.0f32; bt],
            target_g20: vec![0.0f32; bt * 20],
            ora_sp: vec![0.15f32; bt * V2_ORACLE_SPATIAL_CHANNELS * 34],
            ora_gl: vec![0.1f32; bt * V2_ORACLE_GLOBAL_DIM],
            aux_wait_targets: vec![0.0f32; bt * 3 * 34],
            aux_own_targets: vec![0.0f32; bt * 3 * 34],
            aux_danger_targets: vec![0.0f32; bt * 3 * 34],
            ending_targets: vec![0i64; b],
            target_policy_probs: Some(target_policy_probs),
            old_probs,
            old_log_probs: vec![-0.916_290_7f32; bt],
            tilde_q_adv684: vec![0.0f32; bt * NUM_V2_ACTIONS],
            tilde_residuals: vec![0.75f32; bt],
            beh_corrs: vec![1.0f32; bt],
            table_batch_size: b,
            table_obs_f32: vec![0.05f32; b * TABLE_OBS_DIM],
            table_cond6_f32: vec![0.0f32; b * 6],
            terminal_v5: vec![0.0f32; b * 5],
        };
        let denoms = V2GlobalDenoms::from_single_microbatch(&mb);

        for mode in [
            V2TrainMode::JointSl,
            V2TrainMode::ActorOnly,
            V2TrainMode::CriticWithPubAux,
        ] {
            tr_fp32.v2_zero_grad();
            tr_bf16.v2_zero_grad();
            let mf = tr_fp32.v2_accum_seq_microbatch(&mb, mode, denoms, 0.003, 1.0, 0.05);
            let mb16 = tr_bf16.v2_accum_seq_microbatch(&mb, mode, denoms, 0.003, 1.0, 0.05);
            assert!(
                (mf.policy_loss - mb16.policy_loss).abs() < 1e-2
                    && (mf.q_oracle_loss - mb16.q_oracle_loss).abs() < 1e-2,
                "6-layer BF16 vs FP32 loss mismatch in {mode:?}: {mf:?} vs {mb16:?}"
            );
            let opt = V2MuonAdamwConfig::stage1_sl(0.0);
            let gnf = tr_fp32.v2_step_muon_adamw(&opt);
            let gnb = tr_bf16.v2_step_muon_adamw(&opt);
            assert!(
                gnf.is_finite() && gnb.is_finite(),
                "Non-finite grad norms in {mode:?}: fp32={gnf:?}, bf16={gnb:?}"
            );
            if mode != V2TrainMode::CriticWithPubAux {
                let rel_a = (gnf.actor_grad_norm - gnb.actor_grad_norm).abs()
                    / gnf.actor_grad_norm.max(1e-4);
                assert!(
                    rel_a < 0.05,
                    "6-layer BF16 Actor grad_norm drifted from FP32 in {mode:?}: {} vs {}",
                    gnf.actor_grad_norm,
                    gnb.actor_grad_norm
                );
            }
        }
    }

    #[test]
    fn test_hotfix_m2_sanma_spatial_ghost_entities_zero_leak_and_s2_equivariance() {
        use janri_core::{GameState, RulesetConfig, V2Action, V2DecodedAction};
        use janri_obs::{
            V2_ORACLE_SPATIAL_CHANNELS, V2OracleHandsView, permute_tile34, permute_v2_oracle_obs_s3,
        };

        let mut cfg = ModelConfig::tiny_smoke(ModelGeneration::V2);
        cfg.num_players = 3;
        cfg.has_oracle_critic = true;
        let weights = JanriWeights::init(cfg, 2_026_122_304);

        let gs = GameState::new(RulesetConfig::tenhou_sanma_hanchan(), 4242);
        let mask = gs.kyoku.legal_v2_actions(0);
        let clean_obs = V2EntityObs::encode(
            &gs.kyoku,
            0,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            V2_DEFAULT_EVAL_ALPHA,
            false,
        );
        let clean_ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));

        // Poison ALL 8 dead ghost entities in 3P Sanma: `1..=7` (`2m..8m`) AND `37` (dummy 4th seat)!
        let mut poisoned_obs = clean_obs;
        for dead_ent in [1usize, 2, 3, 4, 5, 6, 7, 37] {
            poisoned_obs.cont[dead_ent] = [999.0f32; 24];
            poisoned_obs.cells[dead_ent][0] = 0;
        }
        let mut poisoned_ora = clean_ora.clone();
        for dead_tile in 1..=7usize {
            for ch in 0..V2_ORACLE_SPATIAL_CHANNELS {
                poisoned_ora.spatial[ch * 34 + dead_tile] = 777.0;
            }
        }

        // 1. PureCpuEngine: exact 0-ULP ghost-column isolation + `< 1e-5` `$S_2$` equivariance!
        let cpu_eng = InferenceEngine::new_pure_cpu(weights.clone());
        let mut r_clean = cpu_eng.v2_new_ring();
        let mut r_poison = cpu_eng.v2_new_ring();
        let out_clean = cpu_eng.v2_forward_with_ring(
            &mut r_clean,
            &clean_obs,
            Some(&clean_ora),
            mask,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        let out_poison = cpu_eng.v2_forward_with_ring(
            &mut r_poison,
            &poisoned_obs,
            Some(&poisoned_ora),
            mask,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        for act in mask.iter() {
            let ai = act.index();
            assert_eq!(
                out_clean.policy_logits[ai].to_bits(),
                out_poison.policy_logits[ai].to_bits(),
                "Sanma ghost entities leaked into PureCpu Actor logit at legal action {ai}"
            );
            let qa_c = out_clean.oracle_q.as_ref().unwrap().q_actions[ai];
            let qa_p = out_poison.oracle_q.as_ref().unwrap().q_actions[ai];
            for (row_c, row_p) in qa_c.iter().take(3).zip(qa_p.iter().take(3)) {
                for (&vc, &vp) in row_c.iter().take(3).zip(row_p.iter().take(3)) {
                    assert_eq!(
                        vc.to_bits(),
                        vp.to_bits(),
                        "Sanma ghost entities leaked into PureCpu Q_oracle at action {ai}"
                    );
                }
            }
        }
        assert_eq!(out_clean.v_dp, out_poison.v_dp);
        let rp = out_clean.rank_probabilities_for_players(3);
        assert_eq!(rp[3], 0.0);
        assert!((rp[0] + rp[1] + rp[2] - 1.0).abs() < 1e-6);

        // Verify `$S_2$` Pinzu <-> Souzu (`[0, 2, 1]`) equivariance under the new Sanma spatial mask!
        let perm = [0usize, 2, 1];
        let mut perm_obs = clean_obs;
        for t in 0..27 {
            let dst = permute_tile34(t, perm);
            perm_obs.cells[dst] = clean_obs.cells[t];
            perm_obs.cont[dst] = clean_obs.cont[t];
        }
        let perm_ora = permute_v2_oracle_obs_s3(&clean_ora, perm);
        let mut perm_mask = janri_core::V2LegalMask::EMPTY;
        for act in mask.iter() {
            let mapped = match act.decode().unwrap() {
                V2DecodedAction::Tile { tile, family } => {
                    let t_idx = tile.index();
                    let nt = if t_idx < 27 {
                        janri_shanten::Tile34(permute_tile34(t_idx, perm) as u8)
                    } else {
                        tile
                    };
                    V2Action::from_tile_family(nt, family)
                }
                _ => act,
            };
            perm_mask.set(mapped);
        }
        let mut r_perm = cpu_eng.v2_new_ring();
        let out_perm = cpu_eng.v2_forward_with_ring(
            &mut r_perm,
            &perm_obs,
            Some(&perm_ora),
            perm_mask,
            V2RewardCond::TENHOU_SANMA_ORIGIN,
            true,
        );
        for act in mask.iter() {
            let mapped = match act.decode().unwrap() {
                V2DecodedAction::Tile { tile, family } => {
                    let t_idx = tile.index();
                    let nt = if t_idx < 27 {
                        janri_shanten::Tile34(permute_tile34(t_idx, perm) as u8)
                    } else {
                        tile
                    };
                    V2Action::from_tile_family(nt, family)
                }
                _ => act,
            };
            assert!(
                (out_clean.policy_logits[act.index()] - out_perm.policy_logits[mapped.index()])
                    .abs()
                    < 1e-5,
                "Sanma S2 equivariance broken at {act:?}"
            );
        }

        // 2. TorchEngine (CUDA FP32 if available, else CPU): verify both `RingHistory` AND sequence `v2_eval_sequences_no_grad`!
        #[cfg(feature = "libtorch")]
        {
            let use_cuda = TorchEngine::cuda_is_available();
            let torch_infer =
                InferenceEngine::from_weights(weights.clone(), use_cuda, false).unwrap();
            let mut tr_c = torch_infer.v2_new_ring();
            let mut tr_p = torch_infer.v2_new_ring();
            let to_c = torch_infer.v2_forward_with_ring(
                &mut tr_c,
                &clean_obs,
                Some(&clean_ora),
                mask,
                V2RewardCond::TENHOU_SANMA_ORIGIN,
                true,
            );
            let to_p = torch_infer.v2_forward_with_ring(
                &mut tr_p,
                &poisoned_obs,
                Some(&poisoned_ora),
                mask,
                V2RewardCond::TENHOU_SANMA_ORIGIN,
                true,
            );
            for act in mask.iter() {
                let ai = act.index();
                assert!(
                    (to_c.policy_logits[ai] - to_p.policy_logits[ai]).abs() < 1e-5
                        && (to_c.policy_logits[ai] - out_clean.policy_logits[ai]).abs() < 1e-4,
                    "Sanma ghost entities leaked into LibTorch RingHistory at action {ai}"
                );
            }

            let tr_seq = TrainEngine::new(
                &weights,
                OptimGroupConfig::online_rl(),
                use_cuda,
                false,
                false,
            )
            .unwrap();
            let pack_1 = |o: &V2EntityObs, ora: &V2OracleObs| -> V2SeqEvalMicroBatch {
                let mut cells_i16 = Vec::with_capacity(39 * 80);
                let mut cont_f32 = Vec::with_capacity(39 * 24);
                for ent in 0..39 {
                    cells_i16.extend_from_slice(&o.cells[ent]);
                    cont_f32.extend_from_slice(&o.cont[ent]);
                }
                V2SeqEvalMicroBatch {
                    batch_seqs: 1,
                    max_seq_len: 1,
                    seq_lens: vec![1],
                    cells_i16,
                    cont_f32,
                    alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA],
                    cond6_f32: vec![0.0; 6],
                    reward_proj5_f32: Vec::new(),
                    legal_masks_u64: mask.0.to_vec(),
                    executed_actions: vec![mask.first_action().unwrap().index() as i64],
                    ora_sp: ora.spatial.to_vec(),
                    ora_gl: ora.global.to_vec(),
                }
            };
            let seq_c = tr_seq.v2_eval_sequences_no_grad(&pack_1(&clean_obs, &clean_ora));
            let seq_p = tr_seq.v2_eval_sequences_no_grad(&pack_1(&poisoned_obs, &poisoned_ora));
            assert!(
                (seq_c.exec_log_probs[0] - seq_p.exec_log_probs[0]).abs() < 1e-5,
                "Sanma ghost entities leaked into LibTorch sequence path"
            );
            for (&qc, &qp) in seq_c.q_exec.iter().zip(seq_p.q_exec.iter()).take(16) {
                assert!(
                    (qc - qp).abs() < 1e-5,
                    "Sanma ghost entities leaked into LibTorch Q_oracle sequence path"
                );
            }
        }
    }

    #[test]
    fn test_audit_v2_exact_param_counts_3p_cond_zeroing_1d_fp32_bf16_rmsnorm_and_ffi_guard() {
        // 1. `[HIGH-07]` Lock exact production `ModelConfig::v2_default()` parameter counts to `hyperparameters.md`:
        let w_full = JanriWeights::init(ModelConfig::v2_default(), 42);
        let w_stripped = w_full.strip_oracle_critic();
        assert_eq!(w_full.total_parameters(), 69_914_616);
        assert_eq!(w_stripped.total_parameters(), 48_167_795);

        // 2. `[MED-08]` `adapt_4p_to_3p_sanma` MUST zero all trained `AdaRMSNorm(Δw)` gates
        //    (`*.cond_gb.*`, `*.output_cond_gb.*`, `*.out_cond_gb.*`) to prevent 2x OOD extrapolation:
        let mut w_4p = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 777);
        let mut touched_gates = 0usize;
        for pt in &mut w_4p.tensors {
            if pt.name.contains("cond_gb.") {
                pt.data.fill(0.42);
                touched_gates += 1;
            }
        }
        assert_eq!(touched_gates, 6);
        w_4p.adapt_4p_to_3p_sanma().unwrap();
        for pt in &w_4p.tensors {
            if pt.name.contains("cond_gb.") {
                assert!(
                    pt.data.iter().all(|&x| x == 0.0),
                    "adapt_4p_to_3p_sanma left non-zero AdaRMSNorm gate in '{}'",
                    pt.name
                );
            }
        }

        // 3. `[MED-09.1]` & V2 `pf(...)` parity: `SafetensorsDtype::BF16` preserves 1D norm/bias
        //    vectors AND V2 `pf(...)` 2D readout/embed/cond_gb/rel_bias matrices in lossless `FP32`
        //    while compressing backbone `pc(...)` FFN/QKV matrices to `BF16`:
        let mut w_1d = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 888);
        let exact_sub_bf16_val = 1.000_123_4_f32; // differs from 1.0 by 1.2e-4 << BF16 step 7.8e-3!
        for exact_name in [
            "ftt.blocks.0.pre_spatial.q_norm.weight",
            "ftt.readout.tile.weight",
            "ftt.readout.global.weight",
            "ftt.embed.cell",
            "ftt.cond.fc1.weight",
            "ftt.blocks.0.cond_gb.weight",
            "ftt.blocks.0.pre_spatial.rel_bias",
            "ftt.output_cond_gb.weight",
        ] {
            w_1d.get_mut(exact_name).unwrap().data[0] = exact_sub_bf16_val;
        }
        w_1d.get_mut("ftt.blocks.0.post_ffn.up.weight")
            .unwrap()
            .data[0] = exact_sub_bf16_val;
        let bf16_bytes = w_1d
            .to_safetensors_bytes(SafetensorsDtype::BF16, false)
            .unwrap();
        let w_1d_loaded = JanriWeights::load_safetensors_from_bytes(&bf16_bytes).unwrap();
        for exact_name in [
            "ftt.blocks.0.pre_spatial.q_norm.weight",
            "ftt.readout.tile.weight",
            "ftt.readout.global.weight",
            "ftt.embed.cell",
            "ftt.cond.fc1.weight",
            "ftt.blocks.0.cond_gb.weight",
            "ftt.blocks.0.pre_spatial.rel_bias",
            "ftt.output_cond_gb.weight",
        ] {
            assert_eq!(
                w_1d_loaded.get(exact_name).unwrap().data[0].to_bits(),
                exact_sub_bf16_val.to_bits(),
                "V2 pf(...) tensor '{exact_name}' must remain lossless FP32 inside SafetensorsDtype::BF16!"
            );
        }
        assert_ne!(
            w_1d_loaded
                .get("ftt.blocks.0.post_ffn.up.weight")
                .unwrap()
                .data[0]
                .to_bits(),
            exact_sub_bf16_val.to_bits(),
            "Backbone pc(...) FFN matrix must still compress to BF16 inside SafetensorsDtype::BF16!"
        );

        // 3b. `[NEW-LOW-01]` `V2RingHistory` independent `ora_total_steps` guard:
        //     Advancing 1 committed step with `ora_obs = None` and then passing `ora_obs = Some`
        //     mid-kyoku MUST fail with explicit desynchronization assertion on BOTH PureCpu & LibTorch!
        {
            use janri_core::{GameState, RulesetConfig, V2Action, V2LegalMask};
            use janri_obs::V2OracleHandsView;

            let mut cfg_ora = ModelConfig::tiny_smoke(ModelGeneration::V2);
            cfg_ora.has_oracle_critic = true;
            let w_ora = JanriWeights::init(cfg_ora, 912);
            let gs = GameState::new(RulesetConfig::tenhou_hanchan(), 31415);
            let obs = V2EntityObs::encode(
                &gs.kyoku,
                0,
                V2RewardCond::TENHOU_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                false,
            );
            let ora = V2OracleObs::encode(V2OracleHandsView::from_kyoku(&gs.kyoku, 0));
            let mut m = V2LegalMask::EMPTY;
            m.set(V2Action(0));

            let cpu_e = InferenceEngine::new_pure_cpu(w_ora.clone());
            let mut cpu_r = cpu_e.v2_new_ring();
            let _ = cpu_e.v2_forward_with_ring(
                &mut cpu_r,
                &obs,
                None,
                m,
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            assert_eq!(cpu_r.total_steps(), 1);
            assert_eq!(cpu_r.ora_total_steps(), 0);
            let cpu_desync = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut r2 = cpu_r.clone();
                let _ = cpu_e.v2_forward_with_ring(
                    &mut r2,
                    &obs,
                    Some(&ora),
                    m,
                    V2RewardCond::TENHOU_ORIGIN,
                    true,
                );
            }));
            assert!(
                cpu_desync.is_err(),
                "PureCpuEngine must reject mid-kyoku None->Some ora_obs desync"
            );

            #[cfg(feature = "libtorch")]
            {
                let use_cuda = TorchEngine::cuda_is_available();
                let th_e = InferenceEngine::from_weights(w_ora, use_cuda, false).unwrap();
                let mut th_r = th_e.v2_new_ring();
                let _ = th_e.v2_forward_with_ring(
                    &mut th_r,
                    &obs,
                    None,
                    m,
                    V2RewardCond::TENHOU_ORIGIN,
                    true,
                );
                assert_eq!(th_r.total_steps(), 1);
                assert_eq!(th_r.ora_total_steps(), 0);
                let th_desync = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut r2 = th_r.clone();
                    let _ = th_e.v2_forward_with_ring(
                        &mut r2,
                        &obs,
                        Some(&ora),
                        m,
                        V2RewardCond::TENHOU_ORIGIN,
                        true,
                    );
                }));
                assert!(
                    th_desync.is_err(),
                    "TorchEngine must reject mid-kyoku None->Some ora_obs desync"
                );
            }
        }

        // 4. `[MED-10.1]`, `[HIGH-05]`, `[LOW-03]`, `[MED-01]` LibTorch C++ FFI regression checks:
        #[cfg(feature = "libtorch")]
        {
            use janri_core::{GameState, RulesetConfig, V2Action, V2LegalMask};

            let use_cuda = TorchEngine::cuda_is_available();
            let game = GameState::new(RulesetConfig::tenhou_hanchan(), 2026);
            let obs = V2EntityObs::encode(
                &game.kyoku,
                0,
                V2RewardCond::TENHOU_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                false,
            );
            let mut mask = V2LegalMask::EMPTY;
            mask.set(V2Action(0));
            mask.set(V2Action(20));

            // 4a. `[MED-10.1]` Sub-BF16 perturbation (`+0.002`) in `q_norm.weight` MUST change BF16 forward logits!
            let w_base = JanriWeights::init(ModelConfig::tiny_smoke(ModelGeneration::V2), 901)
                .strip_oracle_critic();
            let mut w_pert = w_base.clone();
            for v in &mut w_pert
                .get_mut("ftt.blocks.0.pre_spatial.q_norm.weight")
                .unwrap()
                .data
            {
                *v += 0.002; // 1.000 vs 1.002 both round to 1.0 in BF16 if weight_fp32 were cast to BF16 first!
            }
            let eng_a = InferenceEngine::from_weights(w_base.clone(), use_cuda, true).unwrap();
            let eng_b = InferenceEngine::from_weights(w_pert.clone(), use_cuda, true).unwrap();
            let mut ra = eng_a.v2_new_ring();
            let mut rb = eng_b.v2_new_ring();
            let oa = eng_a.v2_forward_with_ring(
                &mut ra,
                &obs,
                None,
                mask,
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            let ob = eng_b.v2_forward_with_ring(
                &mut rb,
                &obs,
                None,
                mask,
                V2RewardCond::TENHOU_ORIGIN,
                true,
            );
            let max_diff = (oa.policy_logits[0] - ob.policy_logits[0])
                .abs()
                .max((oa.policy_logits[20] - ob.policy_logits[20]).abs());
            assert!(
                max_diff > 1e-6,
                "rmsnorm_fp32 in BF16 mode quantized weight_fp32 before multiplication (max_diff={max_diff})"
            );

            // 4b. `[MED-01]` `TorchEngine::v2_sync_weights_from` MUST refresh `bf16_infer_params`!
            let dst_te = TorchEngine::new_infer(&w_base, use_cuda, true).unwrap();
            let mut w_big = w_base.clone();
            for v in &mut w_big
                .get_mut("ftt.blocks.0.post_ffn.up.weight")
                .unwrap()
                .data
            {
                *v *= -2.5;
            }
            let src_te = TorchEngine::new_infer(&w_big, use_cuda, true).unwrap();
            dst_te.v2_pool_reset_slots(&[0]);
            let before_sync = dst_te.v2_pool_forward_batch(
                &[0],
                false,
                std::slice::from_ref(&obs),
                None,
                &[mask],
                &[V2RewardCond::TENHOU_ORIGIN],
            );
            dst_te.v2_sync_weights_from(&src_te);
            let after_sync = dst_te.v2_pool_forward_batch(
                &[0],
                false,
                std::slice::from_ref(&obs),
                None,
                &[mask],
                &[V2RewardCond::TENHOU_ORIGIN],
            );
            assert!(
                (before_sync[0].policy_logits[0] - after_sync[0].policy_logits[0]).abs() > 1e-4,
                "v2_sync_weights_from failed to refresh bf16_infer_params!"
            );

            // 4c. `[HIGH-05]` & `[LOW-03]` C++ `TORCH_CHECK` on duplicate `slot_ids` with `commit = true`
            //     MUST be caught at the `extern "C"` boundary and converted into a catchable Rust panic!
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = dst_te.v2_pool_forward_batch(
                    &[0, 0],
                    true,
                    &[obs, obs],
                    None,
                    &[mask, mask],
                    &[V2RewardCond::TENHOU_ORIGIN, V2RewardCond::TENHOU_ORIGIN],
                );
            }));
            let err_payload =
                caught.expect_err("duplicate slot_ids with commit=true must panic cleanly");
            let msg = if let Some(s) = err_payload.downcast_ref::<String>() {
                s.as_str()
            } else if let Some(s) = err_payload.downcast_ref::<&str>() {
                s
            } else {
                ""
            };
            assert!(
                msg.contains("duplicate slot_id"),
                "expected caught C++ FFI error mentioning 'duplicate slot_id', got: {msg}"
            );

            // 5. `[Fix #5.3]` 3-player Sanma `AuxHidden` loss & gradients MUST strictly mask out
            //    dummy `opp == 2` (`rel = 3`) and absent `2m..8m` (`tiles 1..=7`)!
            let mut cfg_3p = ModelConfig::tiny_smoke(ModelGeneration::V2);
            cfg_3p.num_players = 3;
            let w_3p = JanriWeights::init(cfg_3p, 95_301);
            let tr_clean =
                TrainEngine::new(&w_3p, OptimGroupConfig::online_rl(), use_cuda, false, true)
                    .unwrap();
            let tr_poisoned =
                TrainEngine::new(&w_3p, OptimGroupConfig::online_rl(), use_cuda, false, true)
                    .unwrap();

            let mut rules_3p = janri_core::RulesetConfig::tenhou_sanma_hanchan();
            rules_3p.num_players = 3;
            let mut g_3p = janri_core::GameState::new(rules_3p, 3_333);
            let obs_3p = V2EntityObs::encode(
                &g_3p.kyoku,
                0,
                V2RewardCond::TENHOU_SANMA_ORIGIN,
                V2_DEFAULT_EVAL_ALPHA,
                false,
            );
            let ora_3p =
                V2OracleObs::encode(janri_obs::V2OracleHandsView::from_kyoku(&g_3p.kyoku, 0));
            let mask_3p = g_3p.kyoku.legal_v2_actions(0);
            let act_3p = mask_3p.first_action().unwrap();
            let _ = &mut g_3p;

            let mut cells_i16 = Vec::with_capacity(39 * 80);
            let mut cont_f32 = Vec::with_capacity(39 * 24);
            for ent in 0..39 {
                cells_i16.extend_from_slice(&obs_3p.cells[ent]);
                cont_f32.extend_from_slice(&obs_3p.cont[ent]);
            }
            let make_mb = |poison_sanma_dead: bool| -> V2SeqTrainMicroBatch {
                let mut wait_t = vec![0.0f32; 3 * 34];
                let mut own_t = vec![0.0f32; 3 * 34];
                let mut danger_t = vec![0.0f32; 3 * 34];
                wait_t[0] = 1.0; // 1m on opp 0 (valid!)
                own_t[34 + 8] = 1.0; // 9m on opp 1 (valid!)
                if poison_sanma_dead {
                    for opp in 0..3 {
                        for t in 0..34 {
                            if opp == 2 || (1..=7).contains(&t) {
                                wait_t[opp * 34 + t] = 1.0;
                                own_t[opp * 34 + t] = 1.0;
                                danger_t[opp * 34 + t] = 1.0;
                            }
                        }
                    }
                }
                let c6_3p = V2RewardCond::TENHOU_SANMA_ORIGIN.cond_in6(3).to_vec();
                V2SeqTrainMicroBatch {
                    batch_seqs: 1,
                    max_seq_len: 1,
                    seq_lens: vec![1],
                    cells_i16: cells_i16.clone(),
                    cont_f32: cont_f32.clone(),
                    alphas_f32: vec![V2_DEFAULT_EVAL_ALPHA],
                    cond6_f32: c6_3p.clone(),
                    table_batch_size: 1,
                    table_obs_f32: vec![0.0; 48],
                    table_cond6_f32: c6_3p,
                    terminal_v5: vec![0.5, 0.0, -0.5, 0.0, 0.25],
                    legal_masks_u64: mask_3p.0.to_vec(),
                    executed_actions: vec![act_3p.index() as i64],
                    valid_frame_mask: vec![1.0],
                    actor_active_mask: vec![1.0],
                    target_g20: vec![
                        0.5, 0.0, -0.5, 0.0, 0.25, -0.25, 0.25, 0.0, 0.0, -0.1, -0.25, -0.25, 0.5,
                        0.0, -0.15, 0.0, 0.0, 0.0, 0.0, 0.0,
                    ],
                    ora_sp: ora_3p.spatial.to_vec(),
                    ora_gl: ora_3p.global.to_vec(),
                    aux_wait_targets: wait_t,
                    aux_own_targets: own_t,
                    aux_danger_targets: danger_t,
                    ending_targets: vec![0],
                    target_policy_probs: None,
                    old_probs: Vec::new(),
                    old_log_probs: vec![0.0],
                    tilde_q_adv684: Vec::new(),
                    tilde_residuals: Vec::new(),
                    beh_corrs: Vec::new(),
                }
            };

            let den = V2GlobalDenoms {
                w_active: 1.0,
                n_valid_critic: 1.0,
                n_valid_pub_aux: 1.0,
                b_table_samples: 1.0,
            };
            let mb_clean = make_mb(false);
            let mb_poison = make_mb(true);

            let ev_c = tr_clean.v2_eval_seq_sl_no_grad(&mb_clean, den, false);
            let ev_p = tr_poisoned.v2_eval_seq_sl_no_grad(&mb_poison, den, false);
            assert!(
                (ev_c.aux_loss - ev_p.aux_loss).abs() < 1e-6,
                "Sanma dead tiles / opp2 leaked into eval aux_loss: clean={} vs poisoned={}",
                ev_c.aux_loss,
                ev_p.aux_loss
            );

            tr_clean.v2_zero_grad();
            tr_poisoned.v2_zero_grad();
            let ac_c = tr_clean.v2_accum_seq_microbatch(
                &mb_clean,
                V2TrainMode::JointSl,
                den,
                0.003,
                1.0,
                1.0,
            );
            let ac_p = tr_poisoned.v2_accum_seq_microbatch(
                &mb_poison,
                V2TrainMode::JointSl,
                den,
                0.003,
                1.0,
                1.0,
            );
            assert!((ac_c.aux_loss - ac_p.aux_loss).abs() < 1e-6);

            let opt_cfg = V2MuonAdamwConfig::vrpo_critic_only(4e-3);
            let _ = tr_clean.v2_step_muon_adamw(&opt_cfg);
            let _ = tr_poisoned.v2_step_muon_adamw(&opt_cfg);
            let wc_after = tr_clean.export_weights();
            let wp_after = tr_poisoned.export_weights();
            for (tc, tp) in wc_after.tensors.iter().zip(wp_after.tensors.iter()) {
                for (&vc, &vp) in tc.data.iter().zip(tp.data.iter()) {
                    assert!(
                        (vc - vp).abs() < 1e-7,
                        "Sanma dead tiles / opp2 leaked into backward gradients of tensor {}",
                        tc.name
                    );
                }
            }
        }
    }
}
