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
    /// Returns `true` when compiled with `--features libtorch` and a CUDA device is available at runtime.
    #[inline]
    pub fn cuda_is_available() -> bool {
        #[cfg(feature = "libtorch")]
        {
            TorchEngine::cuda_is_available()
        }
        #[cfg(not(feature = "libtorch"))]
        {
            false
        }
    }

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

    /// Export user pool slot `slot_id` back into a host-resident [`V2RingHistory`].
    pub fn v2_pool_export_slot(&self, slot_id: u32, include_ora: bool) -> V2RingHistory {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_export_slot(slot_id, include_ora),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_pool_export_slot(slot_id, include_ora),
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
            Self::Torch(e) => {
                e.v2_pool_forward_batch(slot_ids, commit, frames, ora_obs, legal_masks, conds)
            }
        }
    }

    /// Batched `T = 1` policy-only RingPool forward pass (skips `pub_value`, `aux9`, and `ending`
    /// readouts and `critic_e_cond` projection; used by Step 0 self-play rollouts).
    pub fn v2_pool_forward_policy_only_batch(
        &self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        match self {
            Self::PureCpu(e) => e.write().v2_pool_forward_policy_only_batch(
                slot_ids,
                commit,
                frames,
                legal_masks,
                conds,
            ),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => {
                e.v2_pool_forward_policy_only_batch(slot_ids, commit, frames, legal_masks, conds)
            }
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
            Self::PureCpu(e) => e
                .read()
                .v2_forward_with_ring(ring, obs, ora_obs, legal_mask, cond, commit),
            #[cfg(feature = "libtorch")]
            Self::Torch(e) => e.v2_forward_with_ring(ring, obs, ora_obs, legal_mask, cond, commit),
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
            Self::PureCpu(e) => e
                .read()
                .v2_probe_with_ring(probe, obs, ora_obs, legal_mask, cond),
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
mod tests;
