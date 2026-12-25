//! Safe `Send + Sync` Rust FFI wrapper over `csrc/libtorch_bridge.cpp` (`--features libtorch`).
//!
//! Executes matmuls/convs in `BF16` on CUDA (or `FP32` on CPU) while strictly maintaining `FP32`
//! precision for all RMSNorms, QK-RMSNorms, Softmax/LogSoftmax, zero-sum `ValueHead` centering,
//! autograd master parameters, and LLRD (`0.88^d`) decoupled AdamW state.

use crate::config::{
    InferenceGatingConfig, InferenceOutput, ModelConfig, ModelGeneration, V2_ENDING_CLASSES,
    V2InferenceOutput, V2OracleQOutput,
};
use crate::ftt_v2::{V2RingHistory, V2RingProbe};
use crate::params::JanriWeights;
use crate::pure_cpu::{
    apply_deal_in_risk_gating, apply_minogashi_gate, compute_masked_log_softmax,
};
use crate::train_types::{
    MpoBatch, MpoStepMetrics, OptimGroupConfig, OptimizerState, RlBatch, RlStepMetrics, SlBatch,
    SlStepMetrics, V2GlobalDenoms, V2MuonAdamwConfig, V2SeqEvalMicroBatch, V2SeqEvalOutput,
    V2SeqTrainMicroBatch, V2StepGradNorms, V2TrainMetrics, V2TrainMode,
};
use anyhow::{Result, bail};
use janri_core::{
    LegalActionMask, MAX_PUBLIC_EVENTS, NUM_ACTIONS, NUM_V2_ACTIONS, RankWeights, V2LegalMask,
    V2RewardCond,
};
use janri_obs::{
    HandsOnlyOracleObs, NUM_TILE_TOKENS, ORACLE_GLOBAL_DIM, ORACLE_SPATIAL_FLOATS,
    PUBLIC_GLOBAL_DIM, PUBLIC_SPATIAL_FLOATS, PublicObs, TABLE_OBS_DIM, V2_CONT_DIM,
    V2_EXTRA_GLOBAL_DIM, V2_EXTRA_SPATIAL_FLOATS, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_GLOBAL_DIM, V2_ORACLE_SPATIAL_FLOATS, V2EntityObs, V2OracleObs,
};
use parking_lot::Mutex;
use std::ffi::{CString, c_char, c_void};

unsafe extern "C" {
    fn janri_torch_take_last_error(out_buf: *mut c_char, buf_cap: i32) -> i32;
    fn janri_torch_cuda_is_available() -> i32;
    fn janri_torch_cuda_device_count() -> i32;

    fn janri_torch_create(
        d_model: i32,
        num_layers: i32,
        num_heads: i32,
        ffn_dim: i32,
        num_pool_queries: i32,
        pool_value_dim: i32,
        pool_dim: i32,
        cond_dim: i32,
        oracle_dim: i32,
        ftt_temporal_heads: i32,
        ftt_temporal_kv_heads: i32,
        ftt_window: i32,
        rope_base: f32,
        oracle_layers: i32,
        oracle_heads: i32,
        oracle_temporal_heads: i32,
        oracle_temporal_kv_heads: i32,
        oracle_ffn_dim: i32,
        rms_eps: f32,
        eb_lambda_shrink: f32,
        wait_pos_weight: f32,
        is_v2: i32,
        num_players: i32,
        has_oracle_critic: i32,
        use_cuda: i32,
        cuda_devices: *const i32,
        num_cuda_devices: i32,
        use_bf16: i32,
        is_train: i32,
        num_params: i32,
        param_names: *const *const c_char,
        param_data: *const *const f32,
        param_numels: *const i64,
        param_shapes: *const *const i64,
        param_ndims: *const i32,
        param_lr_mults: *const f64,
        param_wds: *const f64,
    ) -> *mut c_void;

    fn janri_torch_destroy(handle: *mut c_void);

    fn janri_torch_set_lr_mults(handle: *mut c_void, param_lr_mults: *const f64, num_params: i32);

    fn janri_torch_export_params(
        handle: *mut c_void,
        out_ptrs: *const *mut f32,
        numels: *const i64,
    );

    fn janri_torch_import_params(
        handle: *mut c_void,
        in_ptrs: *const *const f32,
        numels: *const i64,
    );

    fn janri_torch_export_ema_params(
        handle: *mut c_void,
        out_ptrs: *const *mut f32,
        numels: *const i64,
    );

    fn janri_torch_import_ema_params(
        handle: *mut c_void,
        in_ptrs: *const *const f32,
        numels: *const i64,
    );

    fn janri_torch_export_optim_state(
        handle: *mut c_void,
        out_exp_avg: *const *mut f32,
        out_exp_avg_sq: *const *mut f32,
        out_param_steps: *mut i64,
        numels: *const i64,
    );

    fn janri_torch_import_optim_state(
        handle: *mut c_void,
        in_exp_avg: *const *const f32,
        in_exp_avg_sq: *const *const f32,
        in_param_steps: *const i64,
        numels: *const i64,
    );

    fn janri_torch_forward_table_values(
        handle: *mut c_void,
        b: i64,
        table_obs: *const f32,
        cond6: *const f32,
        out_table_v5: *mut f32,
    );

    fn janri_torch_forward_infer(
        handle: *mut c_void,
        b: i64,
        pub_sp: *const f32,
        pub_gl: *const f32,
        delta_w: *const f32,
        legal_masks: *const u64,
        out_logits: *mut f32,
        out_log_probs: *mut f32,
        out_probs: *mut f32,
        out_v_dp: *mut f32,
        out_adv: *mut f32,
        out_wait_probs: *mut f32,
        out_own_probs: *mut f32,
    );

    fn janri_torch_train_sl_step(
        handle: *mut c_void,
        b: i64,
        pub_sp: *const f32,
        pub_gl: *const f32,
        delta_w: *const f32,
        legal_masks: *const u64,
        target_policy: *const f32,
        target_v_dp: *const f32,
        target_wait: *const f32,
        target_owns_nullable: *const f32,
        value_loss_coef: f32,
        wait_loss_coef: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
        out_metrics5: *mut f32,
    );

    fn janri_torch_train_mpo_step(
        handle: *mut c_void,
        b: i64,
        pub_sp: *const f32,
        pub_gl: *const f32,
        delta_w: *const f32,
        legal_masks: *const u64,
        actions: *const i64,
        target_adv: *const f32,
        target_v_dp: *const f32,
        prior_log_probs: *const f32,
        beta_mpo: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
        out_metrics5: *mut f32,
    );

    fn janri_torch_train_rl_step(
        handle: *mut c_void,
        b: i64,
        pub_sp: *const f32,
        pub_gl: *const f32,
        v2_sp_nullable: *const f32,
        v2_gl_nullable: *const f32,
        events_u32_nullable: *const u32,
        event_lens_nullable: *const u8,
        table_obs_nullable: *const f32,
        delta_w: *const f32,
        rank_w: *const f32,
        legal_masks: *const u64,
        actions: *const i64,
        old_log_probs: *const f32,
        ref_log_probs: *const f32,
        advantages: *const f32,
        raw_advantages: *const f32,
        target_v_dp: *const f32,
        terminal_v_dp_nullable: *const f32,
        kyoku_net_delta_nullable: *const f32,
        kyoku_step_weights_nullable: *const f32,
        actor_active_mask: *const f32,
        kl_active_mask: *const f32,
        ora_sp_nullable: *const f32,
        ora_gl_nullable: *const f32,
        clip_eps: f32,
        beta_kl: f32,
        entropy_bonus_coef: f32,
        oracle_critic_weight: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
        out_metrics9: *mut f32,
    );

    fn janri_torch_v2_pool_init(handle: *mut c_void, max_slots: i32);

    fn janri_torch_v2_pool_clear(handle: *mut c_void);

    fn janri_torch_v2_pool_reset_slots(handle: *mut c_void, slot_ids: *const i32, num_slots: i32);

    fn janri_torch_v2_pool_clone_slots(
        handle: *mut c_void,
        src_slots: *const i32,
        dst_slots: *const i32,
        num_pairs: i32,
    );

    fn janri_torch_v2_pool_import_slot(
        handle: *mut c_void,
        slot_id: i32,
        total_steps: i32,
        in_k_f32: *const f32,
        in_v_f32: *const f32,
        in_ora_k_f32_nullable: *const f32,
        in_ora_v_f32_nullable: *const f32,
    );

    fn janri_torch_v2_pool_export_slot(
        handle: *mut c_void,
        slot_id: i32,
        out_k_f32: *mut f32,
        out_v_f32: *mut f32,
        out_ora_k_f32_nullable: *mut f32,
        out_ora_v_f32_nullable: *mut f32,
    ) -> i32;

    fn janri_torch_v2_pool_forward_batch(
        handle: *mut c_void,
        b: i64,
        slot_ids: *const i32,
        commit: i32,
        cells_i16: *const i16,
        cont_f32: *const f32,
        alphas_f32: *const f32,
        cond6_f32: *const f32,
        legal_masks_u64: *const u64,
        ora_sp_nullable: *const f32,
        ora_gl_nullable: *const f32,
        out_logits684: *mut f32,
        out_log_probs684: *mut f32,
        out_probs684: *mut f32,
        out_v_dp5: *mut f32,
        out_wait102: *mut f32,
        out_own102: *mut f32,
        out_danger102: *mut f32,
        out_ending8: *mut f32,
        out_ora_v_base20_nullable: *mut f32,
        out_ora_q13680_nullable: *mut f32,
    );

    fn janri_torch_v2_pool_forward_policy_only_batch(
        handle: *mut c_void,
        b: i64,
        slot_ids: *const i32,
        commit: i32,
        cells_i16: *const i16,
        cont_f32: *const f32,
        alphas_f32: *const f32,
        cond6_f32: *const f32,
        legal_masks_u64: *const u64,
        out_logits684: *mut f32,
        out_log_probs684: *mut f32,
        out_probs684: *mut f32,
    );

    fn janri_torch_v2_eval_sequences_no_grad(
        handle: *mut c_void,
        b: i64,
        t: i64,
        cells_i16: *const i16,
        cont_f32: *const f32,
        alphas_f32: *const f32,
        cond6_f32: *const f32,
        reward_proj5_nullable: *const f32,
        legal_masks_u64: *const u64,
        executed_actions: *const i64,
        ora_sp_nullable: *const f32,
        ora_gl_nullable: *const f32,
        out_old_probs: *mut f32,
        out_exec_lp: *mut f32,
        out_entropies: *mut f32,
        out_v_base: *mut f32,
        out_q_exec: *mut f32,
        out_pub_v_dp: *mut f32,
        out_hero_q_adv684_nullable: *mut f32,
    );

    fn janri_torch_v2_zero_grad(handle: *mut c_void);

    fn janri_torch_v2_accum_seq_microbatch(
        handle: *mut c_void,
        b: i64,
        t: i64,
        b_tbl: i64,
        train_mode: i32,
        use_checkpointing: i32,
        cells_i16_nullable: *const i16,
        cont_f32_nullable: *const f32,
        alphas_f32_nullable: *const f32,
        cond6_f32_nullable: *const f32,
        table_obs_f32_nullable: *const f32,
        table_cond6_f32_nullable: *const f32,
        terminal_v5_f32_nullable: *const f32,
        legal_masks_u64_nullable: *const u64,
        executed_actions_nullable: *const i64,
        valid_frame_mask_nullable: *const f32,
        actor_active_mask_nullable: *const f32,
        target_g20_nullable: *const f32,
        ora_sp_nullable: *const f32,
        ora_gl_nullable: *const f32,
        aux_wait_targets_nullable: *const f32,
        aux_own_targets_nullable: *const f32,
        aux_danger_targets_nullable: *const f32,
        ending_targets_nullable: *const i64,
        old_probs_nullable: *const f32,
        old_log_probs_nullable: *const f32,
        tilde_q_adv684_nullable: *const f32,
        tilde_residuals_nullable: *const f32,
        beh_corrs_nullable: *const f32,
        global_w_active: f32,
        global_n_valid_critic: f32,
        global_n_valid_pub_aux: f32,
        global_b_table: f32,
        reg_alpha: f32,
        q_loss_coef: f32,
        aux_loss_coef: f32,
        out_metrics8: *mut f32,
    );

    fn janri_torch_v2_step_muon_adamw(
        handle: *mut c_void,
        muon_lr: f32,
        muon_critic_lr: f32,
        muon_momentum: f32,
        adamw_actor_lr: f32,
        adamw_critic_lr: f32,
        actor_wd: f32,
        critic_wd: f32,
        max_grad_norm: f32,
        out_grad_norms2: *mut f32,
    );

    fn janri_torch_v2_update_ema(handle: *mut c_void, decay: f32, include_actor: i32);

    fn janri_torch_v2_export_grads(
        handle: *mut c_void,
        out_ptrs: *const *mut f32,
        numels: *const i64,
    );

    fn janri_torch_v2_import_grads(
        handle: *mut c_void,
        in_ptrs: *const *const f32,
        numels: *const i64,
    );

    fn janri_torch_v2_eval_seq_sl_no_grad(
        handle: *mut c_void,
        b: i64,
        t: i64,
        b_tbl: i64,
        cells_i16_nullable: *const i16,
        cont_f32_nullable: *const f32,
        alphas_f32_nullable: *const f32,
        cond6_f32_nullable: *const f32,
        table_obs_f32_nullable: *const f32,
        table_cond6_f32_nullable: *const f32,
        terminal_v5_f32_nullable: *const f32,
        legal_masks_u64_nullable: *const u64,
        executed_actions_nullable: *const i64,
        valid_frame_mask_nullable: *const f32,
        actor_active_mask_nullable: *const f32,
        target_g20_nullable: *const f32,
        ora_sp_nullable: *const f32,
        ora_gl_nullable: *const f32,
        aux_wait_targets_nullable: *const f32,
        aux_own_targets_nullable: *const f32,
        aux_danger_targets_nullable: *const f32,
        ending_targets_nullable: *const i64,
        global_w_active: f32,
        global_n_valid: f32,
        global_b_table: f32,
        use_ema: i32,
        out_metrics8: *mut f32,
    );

    fn janri_torch_v2_sync_weights_from(dst_handle: *mut c_void, src_handle: *mut c_void);

    fn janri_torch_v2_add_grads_from(dst_handle: *mut c_void, src_handle: *mut c_void);
}

#[inline]
fn take_ffi_error_opt() -> Option<String> {
    let mut buf = [0u8; 2048];
    let n = unsafe { janri_torch_take_last_error(buf.as_mut_ptr() as *mut c_char, 2048) };
    if n <= 0 {
        return None;
    }
    let valid_len = (n as usize).min(buf.len() - 1);
    Some(String::from_utf8_lossy(&buf[..valid_len]).into_owned())
}

#[inline]
fn check_ffi_error() {
    if let Some(msg) = take_ffi_error_opt() {
        panic!("C++ libtorch FFI exception: {msg}");
    }
}

#[inline]
fn user_slot_to_raw_i32(slot_id: u32, offset: i32) -> i32 {
    let base = i32::try_from(slot_id).expect("RingPool user slot_id overflows i32");
    base.checked_add(offset)
        .expect("RingPool raw slot_id overflows i32")
}

struct RawTorchHandle(*mut c_void);

// SAFETY: All calls on `RawTorchHandle` are serialized behind `parking_lot::Mutex<RawTorchHandle>`.
unsafe impl Send for RawTorchHandle {}

impl Drop for RawTorchHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                janri_torch_destroy(self.0);
            }
        }
    }
}

/// Thread-safe C++20 `libtorch` inference, autograd, and LLRD AdamW engine.
pub struct TorchEngine {
    handle: Mutex<RawTorchHandle>,
    skeleton: JanriWeights,
    using_cuda: bool,
    v2_reserved_user_slots: std::sync::atomic::AtomicU32,
    v2_ephemeral_lock: Mutex<()>,
}

impl TorchEngine {
    /// Query whether `libtorch` sees an available CUDA GPU (returns `false` when `CUDA_VISIBLE_DEVICES=""`).
    pub fn cuda_is_available() -> bool {
        // Respect explicit empty `CUDA_VISIBLE_DEVICES=""` lockout without even probing CUDA runtime if disabled
        if let Ok(val) = std::env::var("CUDA_VISIBLE_DEVICES")
            && (val.trim().is_empty() || val.trim() == "-1")
        {
            return false;
        }
        unsafe { janri_torch_cuda_is_available() != 0 }
    }

    /// Query how many CUDA GPUs `libtorch` sees (`0` when `CUDA_VISIBLE_DEVICES=""` or CUDA is unavailable).
    pub fn cuda_device_count() -> usize {
        if let Ok(val) = std::env::var("CUDA_VISIBLE_DEVICES")
            && (val.trim().is_empty() || val.trim() == "-1")
        {
            return 0;
        }
        let n = unsafe { janri_torch_cuda_device_count() };
        n.max(0) as usize
    }

    /// Construct a trainable `TorchEngine` on default CUDA device `0` (or CPU) from canonical `JanriWeights`.
    pub fn new(
        weights: &JanriWeights,
        optim_cfg: OptimGroupConfig,
        use_cuda: bool,
        use_bf16: bool,
    ) -> Result<Self> {
        Self::new_with_mode(weights, Some(optim_cfg), use_cuda, &[0], use_bf16)
    }

    /// Construct a trainable `TorchEngine` on one or more CUDA devices (`cuda_devices[0]` is primary,
    /// `cuda_devices[1..]` are data-parallel sub-batch replicas for SL/MPO).
    pub fn new_on_devices(
        weights: &JanriWeights,
        optim_cfg: OptimGroupConfig,
        use_cuda: bool,
        cuda_devices: &[usize],
        use_bf16: bool,
    ) -> Result<Self> {
        let devs = if cuda_devices.is_empty() {
            &[0][..]
        } else {
            cuda_devices
        };
        Self::new_with_mode(weights, Some(optim_cfg), use_cuda, devs, use_bf16)
    }

    /// Construct a lightweight read-only inference `TorchEngine` (`requires_grad=false`, zero AdamW/EMA VRAM buffers).
    pub fn new_infer(weights: &JanriWeights, use_cuda: bool, use_bf16: bool) -> Result<Self> {
        Self::new_with_mode(weights, None, use_cuda, &[0], use_bf16)
    }

    /// Construct a lightweight read-only inference `TorchEngine` pinned to `cuda_device`.
    pub fn new_infer_on_device(
        weights: &JanriWeights,
        use_cuda: bool,
        cuda_device: usize,
        use_bf16: bool,
    ) -> Result<Self> {
        Self::new_with_mode(
            weights,
            None,
            use_cuda,
            std::slice::from_ref(&cuda_device),
            use_bf16,
        )
    }

    /// Construct a sharded multi-device read-only inference `TorchEngine` across `cuda_devices`.
    pub fn new_infer_on_devices(
        weights: &JanriWeights,
        use_cuda: bool,
        cuda_devices: &[usize],
        use_bf16: bool,
    ) -> Result<Self> {
        let devs = if cuda_devices.is_empty() {
            &[0][..]
        } else {
            cuda_devices
        };
        Self::new_with_mode(weights, None, use_cuda, devs, use_bf16)
    }

    fn new_with_mode(
        weights: &JanriWeights,
        optim_cfg: Option<OptimGroupConfig>,
        use_cuda: bool,
        cuda_devices: &[usize],
        use_bf16: bool,
    ) -> Result<Self> {
        let cfg = &weights.config;
        let cuda_env_locked = matches!(
            std::env::var("CUDA_VISIBLE_DEVICES"),
            Ok(v) if v.trim().is_empty() || v.trim() == "-1"
        );
        let cuda_avail = !cuda_env_locked && Self::cuda_is_available();
        if use_cuda && !cuda_env_locked && !cuda_avail {
            bail!(
                "CUDA execution was explicitly requested (`--cuda`), but `libtorch` reports `torch::cuda::is_available() == false` (verify NVIDIA driver and `libtorch_cuda.so` installation)"
            );
        }
        let allow_cuda = use_cuda && cuda_avail;
        let mut dev_ids_i32: Vec<i32> = if cuda_devices.is_empty() {
            vec![0]
        } else {
            cuda_devices.iter().map(|&d| d as i32).collect()
        };
        if allow_cuda {
            let avail_cnt = Self::cuda_device_count();
            for &d in &dev_ids_i32 {
                if d < 0 || (d as usize) >= avail_cnt {
                    bail!(
                        "Requested CUDA device index {d} is out of range (visible CUDA devices: {avail_cnt}; valid indices: 0..{avail_cnt})"
                    );
                }
            }
        } else if dev_ids_i32.is_empty() {
            dev_ids_i32.push(0);
        }

        let is_train = optim_cfg.is_some();
        let (lr_mults, wds) = match optim_cfg {
            Some(oc) => oc.build_param_schedules(weights),
            None => (Vec::new(), Vec::new()),
        };

        let n = weights.tensors.len();
        let mut c_names = Vec::with_capacity(n);
        let mut name_ptrs = Vec::with_capacity(n);
        let mut data_ptrs = Vec::with_capacity(n);
        let mut numels = Vec::with_capacity(n);
        let mut shapes_i64: Vec<Vec<i64>> = Vec::with_capacity(n);
        let mut shape_ptrs = Vec::with_capacity(n);
        let mut ndims = Vec::with_capacity(n);

        for pt in &weights.tensors {
            let cs = CString::new(pt.name.as_str())?;
            c_names.push(cs);
            data_ptrs.push(pt.data.as_ptr());
            numels.push(pt.data.len() as i64);
            let s64: Vec<i64> = pt.shape.iter().map(|&d| d as i64).collect();
            ndims.push(s64.len() as i32);
            shapes_i64.push(s64);
        }
        for cs in &c_names {
            name_ptrs.push(cs.as_ptr());
        }
        for s in &shapes_i64 {
            shape_ptrs.push(s.as_ptr());
        }

        let ptr = unsafe {
            janri_torch_create(
                cfg.d_model as i32,
                cfg.num_layers as i32,
                cfg.num_heads as i32,
                cfg.ffn_dim as i32,
                cfg.num_pool_queries as i32,
                cfg.pool_value_dim as i32,
                cfg.pool_dim as i32,
                cfg.cond_dim as i32,
                cfg.oracle_dim as i32,
                cfg.ftt_temporal_heads as i32,
                cfg.ftt_temporal_kv_heads as i32,
                cfg.ftt_window as i32,
                cfg.rope_base,
                cfg.oracle_layers as i32,
                cfg.oracle_heads as i32,
                cfg.oracle_temporal_heads as i32,
                cfg.oracle_temporal_kv_heads as i32,
                cfg.oracle_ffn_dim as i32,
                cfg.rms_eps,
                cfg.eb_lambda_shrink,
                cfg.wait_pos_weight,
                i32::from(cfg.generation == ModelGeneration::V2),
                cfg.num_players as i32,
                i32::from(cfg.has_oracle_critic),
                i32::from(allow_cuda),
                dev_ids_i32.as_ptr(),
                dev_ids_i32.len() as i32,
                i32::from(use_bf16),
                i32::from(is_train),
                n as i32,
                name_ptrs.as_ptr(),
                data_ptrs.as_ptr(),
                numels.as_ptr(),
                shape_ptrs.as_ptr(),
                ndims.as_ptr(),
                if is_train {
                    lr_mults.as_ptr()
                } else {
                    std::ptr::null()
                },
                if is_train {
                    wds.as_ptr()
                } else {
                    std::ptr::null()
                },
            )
        };

        if ptr.is_null() {
            if let Some(err) = take_ffi_error_opt() {
                bail!("janri_torch_create failed: {err}");
            }
            bail!("janri_torch_create returned null pointer");
        }

        Ok(Self {
            handle: Mutex::new(RawTorchHandle(ptr)),
            skeleton: weights.clone(),
            using_cuda: allow_cuda,
            v2_reserved_user_slots: std::sync::atomic::AtomicU32::new(0),
            v2_ephemeral_lock: Mutex::new(()),
        })
    }

    /// Dynamically update per-parameter learning-rate multipliers (e.g. freezing Actor during `warmup_critic_epochs`).
    pub fn set_param_lr_mults(&self, lr_mults: &[f64]) -> Result<()> {
        if lr_mults.len() != self.skeleton.tensors.len() {
            bail!(
                "lr_mults length mismatch: got {}, expected {}",
                lr_mults.len(),
                self.skeleton.tensors.len()
            );
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_set_lr_mults(guard.0, lr_mults.as_ptr(), lr_mults.len() as i32);
        }
        check_ffi_error();
        Ok(())
    }

    #[inline]
    pub const fn config(&self) -> &ModelConfig {
        &self.skeleton.config
    }

    #[inline]
    pub const fn is_using_cuda(&self) -> bool {
        self.using_cuda
    }

    /// Snapshot live `FP32` master parameters from C++ `libtorch` back into `JanriWeights`.
    pub fn export_weights(&self) -> JanriWeights {
        let mut out = self.skeleton.clone();
        let mut ptrs = Vec::with_capacity(out.tensors.len());
        let mut numels = Vec::with_capacity(out.tensors.len());
        for pt in &mut out.tensors {
            ptrs.push(pt.data.as_mut_ptr());
            numels.push(pt.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_export_params(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
        out
    }

    /// Hot-reload weights into C++ `libtorch` master parameters without reallocating buffers.
    pub fn import_weights(&self, weights: &JanriWeights) -> Result<()> {
        if weights.tensors.len() != self.skeleton.tensors.len() {
            bail!(
                "parameter count mismatch on import: got {}, expected {}",
                weights.tensors.len(),
                self.skeleton.tensors.len()
            );
        }
        let mut ptrs = Vec::with_capacity(weights.tensors.len());
        let mut numels = Vec::with_capacity(weights.tensors.len());
        for (src, dst) in weights.tensors.iter().zip(self.skeleton.tensors.iter()) {
            if src.data.len() != dst.data.len() {
                bail!("shape mismatch on parameter '{}'", dst.name);
            }
            ptrs.push(src.data.as_ptr());
            numels.push(src.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_import_params(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
        Ok(())
    }

    /// Snapshot in-device `FP32` EMA shadow parameters back into `JanriWeights` (called only at
    /// epoch/checkpoint boundaries, avoiding per-minibatch PCIe `cudaMemcpyDtoH` stalls).
    pub fn export_ema_weights(&self) -> JanriWeights {
        let mut out = self.skeleton.clone();
        let mut ptrs = Vec::with_capacity(out.tensors.len());
        let mut numels = Vec::with_capacity(out.tensors.len());
        for pt in &mut out.tensors {
            ptrs.push(pt.data.as_mut_ptr());
            numels.push(pt.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_export_ema_params(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
        out
    }

    /// Hot-reload in-device `FP32` EMA shadow parameters without reallocating buffers.
    pub fn import_ema_weights(&self, weights: &JanriWeights) -> Result<()> {
        if weights.tensors.len() != self.skeleton.tensors.len() {
            bail!(
                "EMA parameter count mismatch on import: got {}, expected {}",
                weights.tensors.len(),
                self.skeleton.tensors.len()
            );
        }
        let mut ptrs = Vec::with_capacity(weights.tensors.len());
        let mut numels = Vec::with_capacity(weights.tensors.len());
        for (src, dst) in weights.tensors.iter().zip(self.skeleton.tensors.iter()) {
            if src.data.len() != dst.data.len() {
                bail!("shape mismatch on EMA parameter '{}'", dst.name);
            }
            ptrs.push(src.data.as_ptr());
            numels.push(src.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_import_ema_params(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
        Ok(())
    }

    /// Export full `FP32` AdamW first/second moments (`exp_avg`, `exp_avg_sq`) and per-parameter `param_steps`.
    pub fn export_optimizer_state(&self) -> OptimizerState {
        let mut exp_avg = self.skeleton.clone();
        let mut exp_avg_sq = self.skeleton.clone();
        let n = self.skeleton.tensors.len();
        let mut m1_ptrs = Vec::with_capacity(n);
        let mut m2_ptrs = Vec::with_capacity(n);
        let mut numels = Vec::with_capacity(n);
        let mut param_steps = vec![0_i64; n];
        for (t1, t2) in exp_avg
            .tensors
            .iter_mut()
            .zip(exp_avg_sq.tensors.iter_mut())
        {
            m1_ptrs.push(t1.data.as_mut_ptr());
            m2_ptrs.push(t2.data.as_mut_ptr());
            numels.push(t1.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_export_optim_state(
                guard.0,
                m1_ptrs.as_ptr(),
                m2_ptrs.as_ptr(),
                param_steps.as_mut_ptr(),
                numels.as_ptr(),
            );
        }
        check_ffi_error();
        OptimizerState {
            exp_avg,
            exp_avg_sq,
            param_steps,
        }
    }

    /// Hot-reload full `FP32` AdamW first/second moments (`exp_avg`, `exp_avg_sq`) and per-parameter `param_steps`.
    pub fn import_optimizer_state(&self, state: &OptimizerState) -> Result<()> {
        let n = self.skeleton.tensors.len();
        if state.exp_avg.tensors.len() != n
            || state.exp_avg_sq.tensors.len() != n
            || state.param_steps.len() != n
        {
            bail!(
                "optimizer state parameter count mismatch: expected {n}, got ({}, {}, {})",
                state.exp_avg.tensors.len(),
                state.exp_avg_sq.tensors.len(),
                state.param_steps.len()
            );
        }
        let mut m1_ptrs = Vec::with_capacity(n);
        let mut m2_ptrs = Vec::with_capacity(n);
        let mut numels = Vec::with_capacity(n);
        for ((t1, t2), dst) in state
            .exp_avg
            .tensors
            .iter()
            .zip(state.exp_avg_sq.tensors.iter())
            .zip(self.skeleton.tensors.iter())
        {
            if t1.data.len() != dst.data.len() || t2.data.len() != dst.data.len() {
                bail!("optimizer state shape mismatch on parameter '{}'", dst.name);
            }
            m1_ptrs.push(t1.data.as_ptr());
            m2_ptrs.push(t2.data.as_ptr());
            numels.push(dst.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_import_optim_state(
                guard.0,
                m1_ptrs.as_ptr(),
                m2_ptrs.as_ptr(),
                state.param_steps.as_ptr(),
                numels.as_ptr(),
            );
        }
        check_ffi_error();
        Ok(())
    }

    /// Fast scoreboard-only batch evaluation of `TableValueHead` (`V_table(table_obs[48], cond6)` -> `table_v5[5]`),
    /// avoiding any 12-layer backbone pass at kyoku boundaries (`[0.0; 5]` on `v1`).
    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        conds: &[V2RewardCond],
    ) -> Vec<[f32; 5]> {
        let b = table_obs_batch.len();
        if b == 0 {
            return Vec::new();
        }
        assert_eq!(b, conds.len());
        if self.skeleton.config.generation != ModelGeneration::V2 {
            return vec![[0.0f32; 5]; b];
        }
        let p_cnt = self.skeleton.config.active_players() as u8;

        let mut flat_tbl = Vec::with_capacity(b * TABLE_OBS_DIM);
        let mut flat_c6 = Vec::with_capacity(b * 6);
        for (tbl, c) in table_obs_batch.iter().zip(conds.iter()) {
            flat_tbl.extend_from_slice(tbl);
            flat_c6.extend_from_slice(&c.cond_in6(p_cnt));
        }
        let mut out_flat = vec![0.0f32; b * 5];
        {
            let guard = self.handle.lock();
            unsafe {
                janri_torch_forward_table_values(
                    guard.0,
                    b as i64,
                    flat_tbl.as_ptr(),
                    flat_c6.as_ptr(),
                    out_flat.as_mut_ptr(),
                );
            }
            check_ffi_error();
        }
        let mut out = Vec::with_capacity(b);
        for i in 0..b {
            let mut tv = [0.0f32; 5];
            tv.copy_from_slice(&out_flat[i * 5..(i + 1) * 5]);
            out.push(tv);
        }
        out
    }

    /// Batched forward inference via C++20 `libtorch`.
    pub fn forward_batch(
        &self,
        pub_obs: &[PublicObs],
        ora_obs: Option<&[HandsOnlyOracleObs]>,
        legal_masks: &[LegalActionMask],
        rank_weights: &[RankWeights],
        gating: InferenceGatingConfig,
    ) -> Vec<InferenceOutput> {
        let b = pub_obs.len();
        if b == 0 {
            return Vec::new();
        }
        assert_eq!(b, legal_masks.len());
        assert_eq!(b, rank_weights.len());

        let mut pub_sp = Vec::with_capacity(b * PUBLIC_SPATIAL_FLOATS);
        let mut pub_gl = Vec::with_capacity(b * PUBLIC_GLOBAL_DIM);
        let mut delta_w = Vec::with_capacity(b * 4);
        let mut masks_u64 = Vec::with_capacity(b);

        for i in 0..b {
            pub_sp.extend_from_slice(&pub_obs[i].spatial);
            pub_gl.extend_from_slice(&pub_obs[i].global);
            delta_w.extend_from_slice(&rank_weights[i].delta_from_tenhou());
            masks_u64.push(legal_masks[i].0);
        }

        let _ = ora_obs;

        let mut out_logits = vec![0.0f32; b * NUM_ACTIONS];
        let mut out_lp = vec![0.0f32; b * NUM_ACTIONS];
        let mut out_probs = vec![0.0f32; b * NUM_ACTIONS];
        let mut out_v_dp = vec![0.0f32; b * 4];
        let mut out_adv = vec![0.0f32; b * NUM_ACTIONS];
        let mut out_wait = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];
        let mut out_own = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];

        {
            let guard = self.handle.lock();
            unsafe {
                janri_torch_forward_infer(
                    guard.0,
                    b as i64,
                    pub_sp.as_ptr(),
                    pub_gl.as_ptr(),
                    delta_w.as_ptr(),
                    masks_u64.as_ptr(),
                    out_logits.as_mut_ptr(),
                    out_lp.as_mut_ptr(),
                    out_probs.as_mut_ptr(),
                    out_v_dp.as_mut_ptr(),
                    out_adv.as_mut_ptr(),
                    out_wait.as_mut_ptr(),
                    out_own.as_mut_ptr(),
                );
            }
            check_ffi_error();
        }

        let mut results = Vec::with_capacity(b);
        for i in 0..b {
            let mut policy_logits = [0.0f32; NUM_ACTIONS];
            let mut masked_log_probs = [f32::NEG_INFINITY; NUM_ACTIONS];
            let mut probs = [0.0f32; NUM_ACTIONS];
            let mut v_dp = [0.0f32; 4];
            let table_v_dp = [0.0f32; 4];
            let mut advantages = [0.0f32; NUM_ACTIONS];
            let mut opp_wait_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
            let mut opp_owns_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];

            policy_logits.copy_from_slice(&out_logits[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
            v_dp.copy_from_slice(&out_v_dp[i * 4..(i + 1) * 4]);
            advantages.copy_from_slice(&out_adv[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);

            for opp in 0..3 {
                let base = (i * 3 + opp) * NUM_TILE_TOKENS;
                opp_wait_probs[opp].copy_from_slice(&out_wait[base..base + NUM_TILE_TOKENS]);
                opp_owns_probs[opp].copy_from_slice(&out_own[base..base + NUM_TILE_TOKENS]);
            }

            let mask = legal_masks[i];
            let at_kan_select = pub_obs[i].global[62] > 0.5;
            let risk_gated = gating.deal_in_risk_penalty > 0.0 && !at_kan_select;
            if risk_gated {
                apply_deal_in_risk_gating(
                    &pub_obs[i],
                    mask,
                    at_kan_select,
                    gating.deal_in_risk_penalty,
                    &opp_wait_probs,
                    &mut policy_logits,
                );
            }
            let mino_gated =
                apply_minogashi_gate(&pub_obs[i], mask, gating, &advantages, &mut policy_logits);
            if risk_gated || mino_gated {
                let (mlp, pr) = compute_masked_log_softmax(&policy_logits, mask);
                masked_log_probs = mlp;
                probs = pr;
            } else {
                for act in mask.iter() {
                    let a = act.index();
                    masked_log_probs[a] = out_lp[i * NUM_ACTIONS + a];
                    probs[a] = out_probs[i * NUM_ACTIONS + a];
                }
            }

            let rw = rank_weights[i].0;
            let expected_utility =
                rw[0] * v_dp[0] + rw[1] * v_dp[1] + rw[2] * v_dp[2] + rw[3] * v_dp[3];
            let table_expected_utility = 0.0f32;
            let oracle_v_dp = None;

            results.push(InferenceOutput {
                policy_logits,
                masked_log_probs,
                probs,
                v_dp,
                expected_utility,
                advantages,
                opp_wait_probs,
                opp_owns_probs,
                table_v_dp,
                table_expected_utility,
                kyoku_delta_ev: 0.0,
                oracle_v_dp,
            });
        }

        results
    }

    /// Execute one Foundation SL autograd + AdamW step.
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
        let b = batch.batch_size;
        assert!(b > 0, "empty SlBatch");
        assert_eq!(batch.pub_sp.len(), b * PUBLIC_SPATIAL_FLOATS);
        assert_eq!(batch.pub_gl.len(), b * PUBLIC_GLOBAL_DIM);
        assert_eq!(batch.delta_w.len(), b * 4);
        assert_eq!(batch.legal_masks.len(), b);
        assert_eq!(batch.target_policy.len(), b * NUM_ACTIONS);
        assert_eq!(batch.target_v_dp.len(), b * 4);
        assert_eq!(batch.target_wait.len(), b * 3 * NUM_TILE_TOKENS);
        if let Some(ref owns) = batch.target_owns {
            assert_eq!(owns.len(), b * 3 * NUM_TILE_TOKENS);
        }
        let mut metrics = [0.0f32; 5];
        let owns_ptr = batch
            .target_owns
            .as_ref()
            .map_or(std::ptr::null(), |v| v.as_ptr());

        let guard = self.handle.lock();
        unsafe {
            janri_torch_train_sl_step(
                guard.0,
                b as i64,
                batch.pub_sp.as_ptr(),
                batch.pub_gl.as_ptr(),
                batch.delta_w.as_ptr(),
                batch.legal_masks.as_ptr(),
                batch.target_policy.as_ptr(),
                batch.target_v_dp.as_ptr(),
                batch.target_wait.as_ptr(),
                owns_ptr,
                value_loss_coef,
                wait_loss_coef,
                base_lr,
                max_grad_norm,
                ema_decay,
                metrics.as_mut_ptr(),
            );
        }
        check_ffi_error();
        SlStepMetrics {
            policy_loss: metrics[0],
            value_loss: metrics[1],
            wait_loss: metrics[2],
            grad_norm: metrics[3],
            top1_acc: metrics[4],
        }
    }

    /// Execute one Stage 4 Offline MPO & Empirical-Bayes `AdvHead` calibration autograd + AdamW step.
    pub fn train_mpo_step(
        &self,
        batch: &MpoBatch,
        beta_mpo: f32,
        base_lr: f32,
        max_grad_norm: f32,
        ema_decay: f32,
    ) -> MpoStepMetrics {
        let b = batch.batch_size;
        assert!(b > 0, "empty MpoBatch");
        assert_eq!(batch.pub_sp.len(), b * PUBLIC_SPATIAL_FLOATS);
        assert_eq!(batch.pub_gl.len(), b * PUBLIC_GLOBAL_DIM);
        assert_eq!(batch.delta_w.len(), b * 4);
        assert_eq!(batch.legal_masks.len(), b);
        assert_eq!(batch.actions.len(), b);
        assert_eq!(batch.target_adv.len(), b);
        assert_eq!(batch.target_v_dp.len(), b * 4);
        assert_eq!(batch.prior_log_probs.len(), b * NUM_ACTIONS);
        let mut metrics = [0.0f32; 5];
        let guard = self.handle.lock();
        unsafe {
            janri_torch_train_mpo_step(
                guard.0,
                b as i64,
                batch.pub_sp.as_ptr(),
                batch.pub_gl.as_ptr(),
                batch.delta_w.as_ptr(),
                batch.legal_masks.as_ptr(),
                batch.actions.as_ptr(),
                batch.target_adv.as_ptr(),
                batch.target_v_dp.as_ptr(),
                batch.prior_log_probs.as_ptr(),
                beta_mpo,
                base_lr,
                max_grad_norm,
                ema_decay,
                metrics.as_mut_ptr(),
            );
        }
        check_ffi_error();
        MpoStepMetrics {
            mpo_policy_loss: metrics[0],
            adv_loss: metrics[1],
            value_loss: metrics[2],
            grad_norm: metrics[3],
            top1_acc: metrics[4],
        }
    }

    /// Execute one Online RL (`v1` KL-PPO or `v2` Multi-Ruleset `R-NaD` + Dual-Head Critic) autograd + LLRD AdamW step.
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
        let b = batch.batch_size;
        assert!(b > 0, "empty RlBatch");
        assert_eq!(batch.pub_sp.len(), b * PUBLIC_SPATIAL_FLOATS);
        assert_eq!(batch.pub_gl.len(), b * PUBLIC_GLOBAL_DIM);
        assert_eq!(batch.delta_w.len(), b * 4);
        assert_eq!(batch.rank_w.len(), b * 4);
        assert_eq!(batch.legal_masks.len(), b);
        assert_eq!(batch.actions.len(), b);
        assert_eq!(batch.old_log_probs.len(), b);
        assert_eq!(batch.ref_log_probs.len(), b * NUM_ACTIONS);
        assert_eq!(batch.advantages.len(), b);
        assert_eq!(batch.raw_advantages.len(), b);
        assert_eq!(batch.target_v_dp.len(), b * 4);
        assert_eq!(batch.actor_active_mask.len(), b);
        assert_eq!(batch.kl_active_mask.len(), b);
        if let Some(ref osp) = batch.ora_sp {
            assert_eq!(osp.len(), b * ORACLE_SPATIAL_FLOATS);
        }
        if let Some(ref ogl) = batch.ora_gl {
            assert_eq!(ogl.len(), b * ORACLE_GLOBAL_DIM);
        }
        let mut metrics = [0.0f32; 9];
        let is_v2 = self.skeleton.config.generation == ModelGeneration::V2;
        let osp_ptr = batch
            .ora_sp
            .as_ref()
            .map_or(std::ptr::null(), |v| v.as_ptr());
        let ogl_ptr = batch
            .ora_gl
            .as_ref()
            .map_or(std::ptr::null(), |v| v.as_ptr());
        let v2_sp_ptr = if is_v2 && batch.v2_sp.len() == b * V2_EXTRA_SPATIAL_FLOATS {
            batch.v2_sp.as_ptr()
        } else {
            std::ptr::null()
        };
        let v2_gl_ptr = if is_v2 && batch.v2_gl.len() == b * V2_EXTRA_GLOBAL_DIM {
            batch.v2_gl.as_ptr()
        } else {
            std::ptr::null()
        };
        let ev_u32_ptr = if is_v2 && batch.events_u32.len() == b * MAX_PUBLIC_EVENTS {
            batch.events_u32.as_ptr()
        } else {
            std::ptr::null()
        };
        let ev_len_ptr = if is_v2 && batch.event_lens.len() == b {
            batch.event_lens.as_ptr()
        } else {
            std::ptr::null()
        };
        let tbl_ptr = if is_v2 && batch.table_obs.len() == b * TABLE_OBS_DIM {
            batch.table_obs.as_ptr()
        } else {
            std::ptr::null()
        };
        let term_vdp_ptr = if is_v2 && batch.terminal_v_dp.len() == b * 4 {
            batch.terminal_v_dp.as_ptr()
        } else {
            std::ptr::null()
        };
        let kdelta_ptr = if is_v2 && batch.kyoku_net_delta.len() == b {
            batch.kyoku_net_delta.as_ptr()
        } else {
            std::ptr::null()
        };
        let kweight_ptr = if is_v2 && batch.kyoku_step_weights.len() == b {
            batch.kyoku_step_weights.as_ptr()
        } else {
            std::ptr::null()
        };

        let guard = self.handle.lock();
        unsafe {
            janri_torch_train_rl_step(
                guard.0,
                b as i64,
                batch.pub_sp.as_ptr(),
                batch.pub_gl.as_ptr(),
                v2_sp_ptr,
                v2_gl_ptr,
                ev_u32_ptr,
                ev_len_ptr,
                tbl_ptr,
                batch.delta_w.as_ptr(),
                batch.rank_w.as_ptr(),
                batch.legal_masks.as_ptr(),
                batch.actions.as_ptr(),
                batch.old_log_probs.as_ptr(),
                batch.ref_log_probs.as_ptr(),
                batch.advantages.as_ptr(),
                batch.raw_advantages.as_ptr(),
                batch.target_v_dp.as_ptr(),
                term_vdp_ptr,
                kdelta_ptr,
                kweight_ptr,
                batch.actor_active_mask.as_ptr(),
                batch.kl_active_mask.as_ptr(),
                osp_ptr,
                ogl_ptr,
                clip_eps,
                beta_kl,
                batch.entropy_bonus_coef,
                oracle_critic_weight,
                base_lr,
                max_grad_norm,
                ema_decay,
                metrics.as_mut_ptr(),
            );
        }
        check_ffi_error();
        RlStepMetrics {
            policy_loss: metrics[0],
            value_loss: metrics[1],
            kl_div: metrics[2],
            oracle_value_loss: metrics[3],
            grad_norm: metrics[4],
            policy_entropy: metrics[5],
            clip_fraction: metrics[6],
            table_value_loss: metrics[7],
            hl_gauss_loss: metrics[8],
            aux_loss: None,
            critic_grad_norm: None,
        }
    }

    // ========================================================================
    // Janri v2 FTT: GPU-Resident RingPool, Sequence Eval, Checkpointed Training,
    // and Hybrid Muon + AdamW Step
    // ========================================================================
    // Internal RingPool slot layout reserves slots `0` and `1` for host `V2RingHistory`
    // and `V2RingProbe` calls, offsetting user pool slots by `+2` so they never collide.

    const V2_POOL_USER_SLOT_OFFSET: i32 = 2;

    pub fn v2_pool_init(&self, max_slots: usize) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let max_u32 = u32::try_from(max_slots).expect("RingPool max_slots overflows u32");
        let raw_cap = user_slot_to_raw_i32(max_u32, Self::V2_POOL_USER_SLOT_OFFSET);
        self.v2_reserved_user_slots
            .fetch_max(max_u32, std::sync::atomic::Ordering::AcqRel);
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_init(guard.0, raw_cap);
        }
        check_ffi_error();
    }

    pub fn v2_pool_clear(&self) {
        if self.skeleton.config.generation != ModelGeneration::V2 {
            return;
        }
        self.v2_reserved_user_slots
            .store(0, std::sync::atomic::Ordering::Release);
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_clear(guard.0);
        }
        check_ffi_error();
    }

    pub(crate) fn v2_lock_ephemeral_slots(
        &self,
        count: u32,
    ) -> (parking_lot::MutexGuard<'_, ()>, u32) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let ephem_guard = self.v2_ephemeral_lock.lock();
        let base = self
            .v2_reserved_user_slots
            .load(std::sync::atomic::Ordering::Acquire);
        let needed_user = base
            .checked_add(count)
            .expect("ephemeral RingPool slot count overflows u32");
        let needed_raw = user_slot_to_raw_i32(needed_user, Self::V2_POOL_USER_SLOT_OFFSET);
        {
            let guard = self.handle.lock();
            unsafe {
                janri_torch_v2_pool_init(guard.0, needed_raw);
            }
            check_ffi_error();
        }
        (ephem_guard, base)
    }

    pub fn v2_pool_reset_slots(&self, slot_ids: &[u32]) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        if slot_ids.is_empty() {
            return;
        }
        let shifted: Vec<i32> = slot_ids
            .iter()
            .map(|&s| user_slot_to_raw_i32(s, Self::V2_POOL_USER_SLOT_OFFSET))
            .collect();
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_reset_slots(guard.0, shifted.as_ptr(), shifted.len() as i32);
        }
        check_ffi_error();
    }

    pub fn v2_pool_clone_slots(&self, src_slots: &[u32], dst_slots: &[u32]) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        assert_eq!(src_slots.len(), dst_slots.len());
        if src_slots.is_empty() {
            return;
        }
        let s_vec: Vec<i32> = src_slots
            .iter()
            .map(|&s| user_slot_to_raw_i32(s, Self::V2_POOL_USER_SLOT_OFFSET))
            .collect();
        let d_vec: Vec<i32> = dst_slots
            .iter()
            .map(|&d| user_slot_to_raw_i32(d, Self::V2_POOL_USER_SLOT_OFFSET))
            .collect();
        let max_raw = s_vec.iter().chain(d_vec.iter()).copied().max().unwrap_or(0);
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_init(guard.0, max_raw + 1);
            check_ffi_error();
            janri_torch_v2_pool_clone_slots(
                guard.0,
                s_vec.as_ptr(),
                d_vec.as_ptr(),
                s_vec.len() as i32,
            );
        }
        check_ffi_error();
    }

    pub fn v2_pool_import_slot(&self, slot_id: u32, ring: &V2RingHistory) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let cfg = &self.skeleton.config;
        let expected_actor_kv = cfg.num_layers
            * V2_NUM_ENTITIES
            * cfg.ftt_temporal_kv_heads
            * cfg.ftt_window
            * cfg.head_dim();
        assert_eq!(ring.k_cache.len(), expected_actor_kv);
        assert_eq!(ring.v_cache.len(), expected_actor_kv);
        let has_ora_cache = (!ring.ora_k_cache.is_empty() || !ring.ora_v_cache.is_empty())
            && cfg.has_oracle_critic
            && ring.ora_total_steps == ring.total_steps;
        if (!ring.ora_k_cache.is_empty() || !ring.ora_v_cache.is_empty()) && cfg.has_oracle_critic {
            assert_eq!(
                ring.ora_total_steps, ring.total_steps,
                "v2_pool_import_slot: V2RingHistory Q_oracle steps ({}) desynchronized from Actor steps ({})",
                ring.ora_total_steps, ring.total_steps
            );
            let ohd = cfg.oracle_dim / cfg.oracle_heads.max(1);
            let expected_ora_kv = cfg.oracle_layers
                * V2_NUM_ENTITIES
                * cfg.oracle_temporal_kv_heads
                * cfg.ftt_window
                * ohd;
            assert_eq!(ring.ora_k_cache.len(), expected_ora_kv);
            assert_eq!(ring.ora_v_cache.len(), expected_ora_kv);
        }
        let raw_sid = user_slot_to_raw_i32(slot_id, Self::V2_POOL_USER_SLOT_OFFSET);
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_import_slot(
                guard.0,
                raw_sid,
                i32::try_from(ring.total_steps).expect("ring.total_steps overflows i32"),
                ring.k_cache.as_ptr(),
                ring.v_cache.as_ptr(),
                if !has_ora_cache {
                    std::ptr::null()
                } else {
                    ring.ora_k_cache.as_ptr()
                },
                if !has_ora_cache {
                    std::ptr::null()
                } else {
                    ring.ora_v_cache.as_ptr()
                },
            );
        }
        check_ffi_error();
    }

    pub fn v2_pool_export_slot(&self, slot_id: u32, include_ora: bool) -> V2RingHistory {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let cfg = &self.skeleton.config;
        let mut ring = V2RingHistory::new(cfg);
        let export_ora = include_ora && cfg.has_oracle_critic;
        if export_ora {
            ring.ensure_ora_cache();
        }
        let raw_sid = user_slot_to_raw_i32(slot_id, Self::V2_POOL_USER_SLOT_OFFSET);
        let guard = self.handle.lock();
        let steps = unsafe {
            janri_torch_v2_pool_export_slot(
                guard.0,
                raw_sid,
                ring.k_cache.as_mut_ptr(),
                ring.v_cache.as_mut_ptr(),
                if export_ora {
                    ring.ora_k_cache.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if export_ora {
                    ring.ora_v_cache.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            )
        };
        check_ffi_error();
        ring.total_steps = steps.max(0) as usize;
        if export_ora {
            ring.ora_total_steps = ring.total_steps;
        }
        ring
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn v2_raw_slots_forward_locked(
        &self,
        raw_handle: *mut c_void,
        raw_slot_ids: &[i32],
        commit: bool,
        frames: &[V2EntityObs],
        ora_obs: Option<&[V2OracleObs]>,
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        let b = raw_slot_ids.len();
        assert_eq!(b, frames.len());
        assert_eq!(b, legal_masks.len());
        assert_eq!(b, conds.len());
        if b == 0 {
            return Vec::new();
        }
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let p_cnt = self.skeleton.config.active_players() as u8;

        let mut cells_i16 = Vec::with_capacity(b * V2_NUM_ENTITIES * V2_MAX_SLOTS);
        let mut cont_f32 = Vec::with_capacity(b * V2_NUM_ENTITIES * V2_CONT_DIM);
        let mut alphas_f32 = Vec::with_capacity(b);
        let mut cond6_f32 = Vec::with_capacity(b * 6);
        let mut masks_u64 = Vec::with_capacity(b * 11);

        for i in 0..b {
            for ent in 0..V2_NUM_ENTITIES {
                cells_i16.extend_from_slice(&frames[i].cells[ent]);
                cont_f32.extend_from_slice(&frames[i].cont[ent]);
            }
            alphas_f32.push(frames[i].alpha);
            cond6_f32.extend_from_slice(&conds[i].cond_in6(p_cnt));
            masks_u64.extend_from_slice(&legal_masks[i].0);
        }

        let eval_ora = self.skeleton.config.has_oracle_critic && ora_obs.is_some();
        let (mut ora_sp, mut ora_gl) = (Vec::new(), Vec::new());
        if let (true, Some(oras)) = (eval_ora, ora_obs) {
            assert_eq!(b, oras.len());
            ora_sp.reserve(b * V2_ORACLE_SPATIAL_FLOATS);
            ora_gl.reserve(b * V2_ORACLE_GLOBAL_DIM);
            for o in oras {
                ora_sp.extend_from_slice(&o.spatial);
                ora_gl.extend_from_slice(&o.global);
            }
        }

        let mut out_logits = vec![0.0f32; b * NUM_V2_ACTIONS];
        let mut out_lp = vec![0.0f32; b * NUM_V2_ACTIONS];
        let mut out_probs = vec![0.0f32; b * NUM_V2_ACTIONS];
        let mut out_v_dp = vec![0.0f32; b * 5];
        let mut out_wait = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];
        let mut out_own = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];
        let mut out_danger = vec![0.0f32; b * 3 * NUM_TILE_TOKENS];
        let mut out_ending = vec![0.0f32; b * V2_ENDING_CLASSES];
        let mut out_ora_v = if eval_ora {
            vec![0.0f32; b * 20]
        } else {
            Vec::new()
        };
        let mut out_ora_q = if eval_ora {
            vec![0.0f32; b * NUM_V2_ACTIONS * 20]
        } else {
            Vec::new()
        };

        unsafe {
            janri_torch_v2_pool_forward_batch(
                raw_handle,
                b as i64,
                raw_slot_ids.as_ptr(),
                i32::from(commit),
                cells_i16.as_ptr(),
                cont_f32.as_ptr(),
                alphas_f32.as_ptr(),
                cond6_f32.as_ptr(),
                masks_u64.as_ptr(),
                if eval_ora {
                    ora_sp.as_ptr()
                } else {
                    std::ptr::null()
                },
                if eval_ora {
                    ora_gl.as_ptr()
                } else {
                    std::ptr::null()
                },
                out_logits.as_mut_ptr(),
                out_lp.as_mut_ptr(),
                out_probs.as_mut_ptr(),
                out_v_dp.as_mut_ptr(),
                out_wait.as_mut_ptr(),
                out_own.as_mut_ptr(),
                out_danger.as_mut_ptr(),
                out_ending.as_mut_ptr(),
                if eval_ora {
                    out_ora_v.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if eval_ora {
                    out_ora_q.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            );
        }
        check_ffi_error();

        let mut results = Vec::with_capacity(b);
        for i in 0..b {
            let mut policy_logits = [0.0f32; NUM_V2_ACTIONS];
            let mut masked_log_probs = [f32::NEG_INFINITY; NUM_V2_ACTIONS];
            let mut probs = [0.0f32; NUM_V2_ACTIONS];
            let mut v_dp = [0.0f32; 5];
            let mut opp_wait_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
            let mut opp_owns_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
            let mut opp_danger_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
            let mut ending_probs = [0.0f32; V2_ENDING_CLASSES];

            policy_logits
                .copy_from_slice(&out_logits[i * NUM_V2_ACTIONS..(i + 1) * NUM_V2_ACTIONS]);
            v_dp.copy_from_slice(&out_v_dp[i * 5..(i + 1) * 5]);
            ending_probs
                .copy_from_slice(&out_ending[i * V2_ENDING_CLASSES..(i + 1) * V2_ENDING_CLASSES]);
            for act in legal_masks[i].iter() {
                let a = act.index();
                masked_log_probs[a] = out_lp[i * NUM_V2_ACTIONS + a];
                probs[a] = out_probs[i * NUM_V2_ACTIONS + a];
            }
            for opp in 0..3 {
                let base = (i * 3 + opp) * NUM_TILE_TOKENS;
                opp_wait_probs[opp].copy_from_slice(&out_wait[base..base + NUM_TILE_TOKENS]);
                opp_owns_probs[opp].copy_from_slice(&out_own[base..base + NUM_TILE_TOKENS]);
                opp_danger_probs[opp].copy_from_slice(&out_danger[base..base + NUM_TILE_TOKENS]);
            }

            let expected_utility = conds[i].utility_of_v5(&v_dp, p_cnt);
            let oracle_q = eval_ora.then(|| {
                let mut v_base = [[0.0f32; 5]; 4];
                for rel in 0..4 {
                    v_base[rel]
                        .copy_from_slice(&out_ora_v[i * 20 + rel * 5..i * 20 + (rel + 1) * 5]);
                }
                let mut q_actions = [[[0.0f32; 5]; 4]; NUM_V2_ACTIONS];
                let q_src = &out_ora_q[i * NUM_V2_ACTIONS * 20..(i + 1) * NUM_V2_ACTIONS * 20];
                for a in 0..NUM_V2_ACTIONS {
                    for rel in 0..4 {
                        q_actions[a][rel]
                            .copy_from_slice(&q_src[a * 20 + rel * 5..a * 20 + (rel + 1) * 5]);
                    }
                }
                Box::new(V2OracleQOutput { v_base, q_actions })
            });

            results.push(V2InferenceOutput {
                policy_logits,
                masked_log_probs,
                probs,
                v_dp,
                expected_utility,
                opp_wait_probs,
                opp_owns_probs,
                opp_danger_probs,
                ending_probs,
                oracle_q,
            });
        }
        results
    }

    #[allow(clippy::too_many_arguments)]
    fn v2_raw_slots_forward(
        &self,
        raw_slot_ids: &[i32],
        commit: bool,
        frames: &[V2EntityObs],
        ora_obs: Option<&[V2OracleObs]>,
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        let guard = self.handle.lock();
        self.v2_raw_slots_forward_locked(
            guard.0,
            raw_slot_ids,
            commit,
            frames,
            ora_obs,
            legal_masks,
            conds,
        )
    }

    pub fn v2_pool_forward_batch(
        &self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        ora_obs: Option<&[V2OracleObs]>,
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        let raw_slots: Vec<i32> = slot_ids
            .iter()
            .map(|&s| user_slot_to_raw_i32(s, Self::V2_POOL_USER_SLOT_OFFSET))
            .collect();
        self.v2_raw_slots_forward(
            &raw_slots,
            commit,
            frames,
            ora_obs,
            legal_masks,
            conds,
        )
    }

    pub fn v2_pool_forward_policy_only_batch(
        &self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        let b = slot_ids.len();
        assert_eq!(b, frames.len());
        assert_eq!(b, legal_masks.len());
        assert_eq!(b, conds.len());
        if b == 0 {
            return Vec::new();
        }
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let p_cnt = self.skeleton.config.active_players() as u8;
        let raw_slots: Vec<i32> = slot_ids
            .iter()
            .map(|&s| user_slot_to_raw_i32(s, Self::V2_POOL_USER_SLOT_OFFSET))
            .collect();

        let mut cells_i16 = Vec::with_capacity(b * V2_NUM_ENTITIES * V2_MAX_SLOTS);
        let mut cont_f32 = Vec::with_capacity(b * V2_NUM_ENTITIES * V2_CONT_DIM);
        let mut alphas_f32 = Vec::with_capacity(b);
        let mut cond6_f32 = Vec::with_capacity(b * 6);
        let mut masks_u64 = Vec::with_capacity(b * 11);

        for i in 0..b {
            for ent in 0..V2_NUM_ENTITIES {
                cells_i16.extend_from_slice(&frames[i].cells[ent]);
                cont_f32.extend_from_slice(&frames[i].cont[ent]);
            }
            alphas_f32.push(frames[i].alpha);
            cond6_f32.extend_from_slice(&conds[i].cond_in6(p_cnt));
            masks_u64.extend_from_slice(&legal_masks[i].0);
        }

        let mut out_logits = vec![0.0f32; b * NUM_V2_ACTIONS];
        let mut out_lp = vec![0.0f32; b * NUM_V2_ACTIONS];
        let mut out_probs = vec![0.0f32; b * NUM_V2_ACTIONS];

        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_forward_policy_only_batch(
                guard.0,
                b as i64,
                raw_slots.as_ptr(),
                i32::from(commit),
                cells_i16.as_ptr(),
                cont_f32.as_ptr(),
                alphas_f32.as_ptr(),
                cond6_f32.as_ptr(),
                masks_u64.as_ptr(),
                out_logits.as_mut_ptr(),
                out_lp.as_mut_ptr(),
                out_probs.as_mut_ptr(),
            );
        }
        check_ffi_error();
        drop(guard);

        let mut results = Vec::with_capacity(b);
        for i in 0..b {
            let mut policy_logits = [0.0f32; NUM_V2_ACTIONS];
            let mut masked_log_probs = [f32::NEG_INFINITY; NUM_V2_ACTIONS];
            let mut probs = [0.0f32; NUM_V2_ACTIONS];
            policy_logits
                .copy_from_slice(&out_logits[i * NUM_V2_ACTIONS..(i + 1) * NUM_V2_ACTIONS]);
            for act in legal_masks[i].iter() {
                let a = act.index();
                masked_log_probs[a] = out_lp[i * NUM_V2_ACTIONS + a];
                probs[a] = out_probs[i * NUM_V2_ACTIONS + a];
            }
            results.push(V2InferenceOutput {
                policy_logits,
                masked_log_probs,
                probs,
                v_dp: [0.0; 5],
                expected_utility: 0.0,
                opp_wait_probs: [[0.0; NUM_TILE_TOKENS]; 3],
                opp_owns_probs: [[0.0; NUM_TILE_TOKENS]; 3],
                opp_danger_probs: [[0.0; NUM_TILE_TOKENS]; 3],
                ending_probs: [0.0; V2_ENDING_CLASSES],
                oracle_q: None,
            });
        }
        results
    }

    pub fn v2_forward_with_ring(
        &self,
        ring: &mut V2RingHistory,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
        commit: bool,
    ) -> V2InferenceOutput {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let cfg = &self.skeleton.config;
        let expected_actor_kv = cfg.num_layers
            * V2_NUM_ENTITIES
            * cfg.ftt_temporal_kv_heads
            * cfg.ftt_window
            * cfg.head_dim();
        assert_eq!(ring.k_cache.len(), expected_actor_kv);
        assert_eq!(ring.v_cache.len(), expected_actor_kv);
        let eval_ora = cfg.has_oracle_critic && ora_obs.is_some();
        if eval_ora {
            assert_eq!(
                ring.ora_total_steps, ring.total_steps,
                "V2RingHistory Q_oracle steps ({}) desynchronized from Actor steps ({})",
                ring.ora_total_steps, ring.total_steps
            );
            ring.ensure_ora_cache();
            let ohd = cfg.oracle_dim / cfg.oracle_heads.max(1);
            let expected_ora_kv = cfg.oracle_layers
                * V2_NUM_ENTITIES
                * cfg.oracle_temporal_kv_heads
                * cfg.ftt_window
                * ohd;
            assert_eq!(ring.ora_k_cache.len(), expected_ora_kv);
            assert_eq!(ring.ora_v_cache.len(), expected_ora_kv);
        }
        let sync_ora = cfg.has_oracle_critic
            && !ring.ora_k_cache.is_empty()
            && ring.ora_total_steps == ring.total_steps;
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_import_slot(
                guard.0,
                0,
                i32::try_from(ring.total_steps).expect("ring.total_steps overflows i32"),
                ring.k_cache.as_ptr(),
                ring.v_cache.as_ptr(),
                if sync_ora {
                    ring.ora_k_cache.as_ptr()
                } else {
                    std::ptr::null()
                },
                if sync_ora {
                    ring.ora_v_cache.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
        }
        check_ffi_error();
        let mut vec = self.v2_raw_slots_forward_locked(
            guard.0,
            &[0],
            commit,
            std::slice::from_ref(obs),
            ora_obs.map(std::slice::from_ref),
            std::slice::from_ref(&legal_mask),
            std::slice::from_ref(&cond),
        );
        if commit {
            let steps = unsafe {
                janri_torch_v2_pool_export_slot(
                    guard.0,
                    0,
                    ring.k_cache.as_mut_ptr(),
                    ring.v_cache.as_mut_ptr(),
                    if eval_ora {
                        ring.ora_k_cache.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                    if eval_ora {
                        ring.ora_v_cache.as_mut_ptr()
                    } else {
                        std::ptr::null_mut()
                    },
                )
            };
            check_ffi_error();
            ring.total_steps = steps.max(0) as usize;
            if eval_ora {
                ring.ora_total_steps = ring.total_steps;
            }
        }
        drop(guard);
        vec.pop().expect("single ring step output")
    }

    pub fn v2_probe_with_ring<'a>(
        &self,
        probe: &mut V2RingProbe<'a>,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
    ) -> V2InferenceOutput {
        let mut materialized = probe.materialize_ring();
        let cfg = &self.skeleton.config;
        let expected_actor_kv = cfg.num_layers
            * V2_NUM_ENTITIES
            * cfg.ftt_temporal_kv_heads
            * cfg.ftt_window
            * cfg.head_dim();
        assert_eq!(materialized.k_cache.len(), expected_actor_kv);
        assert_eq!(materialized.v_cache.len(), expected_actor_kv);
        let eval_ora = cfg.has_oracle_critic && ora_obs.is_some();
        if eval_ora {
            assert_eq!(
                materialized.ora_total_steps, materialized.total_steps,
                "V2RingProbe Q_oracle steps ({}) desynchronized from Actor steps ({})",
                materialized.ora_total_steps, materialized.total_steps
            );
            materialized.ensure_ora_cache();
            let ohd = cfg.oracle_dim / cfg.oracle_heads.max(1);
            let expected_ora_kv = cfg.oracle_layers
                * V2_NUM_ENTITIES
                * cfg.oracle_temporal_kv_heads
                * cfg.ftt_window
                * ohd;
            assert_eq!(materialized.ora_k_cache.len(), expected_ora_kv);
            assert_eq!(materialized.ora_v_cache.len(), expected_ora_kv);
        }
        let sync_ora = cfg.has_oracle_critic
            && !materialized.ora_k_cache.is_empty()
            && materialized.ora_total_steps == materialized.total_steps;
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_pool_import_slot(
                guard.0,
                1,
                i32::try_from(materialized.total_steps)
                    .expect("materialized.total_steps overflows i32"),
                materialized.k_cache.as_ptr(),
                materialized.v_cache.as_ptr(),
                if sync_ora {
                    materialized.ora_k_cache.as_ptr()
                } else {
                    std::ptr::null()
                },
                if sync_ora {
                    materialized.ora_v_cache.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
        }
        check_ffi_error();
        let mut vec = self.v2_raw_slots_forward_locked(
            guard.0,
            &[1],
            true,
            std::slice::from_ref(obs),
            ora_obs.map(std::slice::from_ref),
            std::slice::from_ref(&legal_mask),
            std::slice::from_ref(&cond),
        );
        let steps = unsafe {
            janri_torch_v2_pool_export_slot(
                guard.0,
                1,
                materialized.k_cache.as_mut_ptr(),
                materialized.v_cache.as_mut_ptr(),
                if eval_ora {
                    materialized.ora_k_cache.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
                if eval_ora {
                    materialized.ora_v_cache.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            )
        };
        check_ffi_error();
        drop(guard);
        materialized.total_steps = steps.max(0) as usize;
        if eval_ora {
            materialized.ora_total_steps = materialized.total_steps;
        }
        probe.record_committed_ring_step(&materialized);
        vec.pop().expect("single probe step output")
    }

    pub fn v2_eval_sequences_no_grad(&self, batch: &V2SeqEvalMicroBatch) -> V2SeqEvalOutput {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let b = batch.batch_seqs;
        let t = batch.max_seq_len;
        let bt = b * t;
        let want_hero_q = b > 0 && batch.reward_proj5_f32.len() == b * 5;
        let mut out = V2SeqEvalOutput {
            old_probs: vec![0.0; bt * NUM_V2_ACTIONS],
            exec_log_probs: vec![0.0; bt],
            entropies: vec![0.0; bt],
            v_base: vec![0.0; bt * 20],
            q_exec: vec![0.0; bt * 20],
            pub_v_dp: vec![0.0; bt * 5],
            hero_q_adv684: if want_hero_q {
                vec![0.0; bt * NUM_V2_ACTIONS]
            } else {
                Vec::new()
            },
        };
        if bt == 0 {
            return out;
        }
        assert_eq!(batch.cells_i16.len(), bt * V2_NUM_ENTITIES * V2_MAX_SLOTS);
        assert_eq!(batch.cont_f32.len(), bt * V2_NUM_ENTITIES * V2_CONT_DIM);
        assert_eq!(batch.alphas_f32.len(), bt);
        assert_eq!(batch.cond6_f32.len(), b * 6);
        assert_eq!(batch.legal_masks_u64.len(), bt * 11);
        assert_eq!(batch.executed_actions.len(), bt);
        let has_ora = self.skeleton.config.has_oracle_critic
            && batch.ora_sp.len() == bt * V2_ORACLE_SPATIAL_FLOATS
            && batch.ora_gl.len() == bt * V2_ORACLE_GLOBAL_DIM;

        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_eval_sequences_no_grad(
                guard.0,
                b as i64,
                t as i64,
                batch.cells_i16.as_ptr(),
                batch.cont_f32.as_ptr(),
                batch.alphas_f32.as_ptr(),
                batch.cond6_f32.as_ptr(),
                if want_hero_q {
                    batch.reward_proj5_f32.as_ptr()
                } else {
                    std::ptr::null()
                },
                batch.legal_masks_u64.as_ptr(),
                batch.executed_actions.as_ptr(),
                if has_ora {
                    batch.ora_sp.as_ptr()
                } else {
                    std::ptr::null()
                },
                if has_ora {
                    batch.ora_gl.as_ptr()
                } else {
                    std::ptr::null()
                },
                out.old_probs.as_mut_ptr(),
                out.exec_log_probs.as_mut_ptr(),
                out.entropies.as_mut_ptr(),
                out.v_base.as_mut_ptr(),
                out.q_exec.as_mut_ptr(),
                out.pub_v_dp.as_mut_ptr(),
                if want_hero_q {
                    out.hero_q_adv684.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                },
            );
        }
        check_ffi_error();
        out
    }

    pub fn v2_zero_grad(&self) {
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_zero_grad(guard.0);
        }
        check_ffi_error();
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
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let b = batch.batch_seqs;
        let t = batch.max_seq_len;
        let bt = b * t;
        let b_tbl = batch.table_batch_size;
        if bt == 0 && b_tbl == 0 {
            return V2TrainMetrics::default();
        }
        if bt > 0 {
            assert_eq!(batch.cells_i16.len(), bt * V2_NUM_ENTITIES * V2_MAX_SLOTS);
            assert_eq!(batch.cont_f32.len(), bt * V2_NUM_ENTITIES * V2_CONT_DIM);
            assert_eq!(batch.alphas_f32.len(), bt);
            assert_eq!(batch.cond6_f32.len(), b * 6);
            assert_eq!(batch.legal_masks_u64.len(), bt * 11);
            assert_eq!(batch.executed_actions.len(), bt);
            assert_eq!(batch.valid_frame_mask.len(), bt);
            assert_eq!(batch.actor_active_mask.len(), bt);
        }
        if b_tbl > 0 {
            assert_eq!(batch.table_obs_f32.len(), b_tbl * TABLE_OBS_DIM);
            assert_eq!(batch.table_cond6_f32.len(), b_tbl * 6);
            assert_eq!(batch.terminal_v5.len(), b_tbl * 5);
        }

        let has_ora = bt > 0
            && mode != V2TrainMode::ActorOnly
            && self.skeleton.config.has_oracle_critic
            && batch.ora_sp.len() == bt * V2_ORACLE_SPATIAL_FLOATS
            && batch.ora_gl.len() == bt * V2_ORACLE_GLOBAL_DIM;

        let has_aux = bt > 0
            && matches!(mode, V2TrainMode::JointSl | V2TrainMode::CriticWithPubAux)
            && batch.aux_wait_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.aux_own_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.aux_danger_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.ending_targets.len() == b;

        let ptr_or_null = |cond: bool, v: &[f32]| -> *const f32 {
            if cond && !v.is_empty() {
                v.as_ptr()
            } else {
                std::ptr::null()
            }
        };

        let mut m8 = [0.0f32; 8];
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_accum_seq_microbatch(
                guard.0,
                b as i64,
                t as i64,
                b_tbl as i64,
                mode as i32,
                i32::from(use_checkpointing),
                if bt > 0 {
                    batch.cells_i16.as_ptr()
                } else {
                    std::ptr::null()
                },
                ptr_or_null(bt > 0, &batch.cont_f32),
                ptr_or_null(bt > 0, &batch.alphas_f32),
                ptr_or_null(b > 0, &batch.cond6_f32),
                ptr_or_null(b_tbl > 0, &batch.table_obs_f32),
                ptr_or_null(b_tbl > 0, &batch.table_cond6_f32),
                ptr_or_null(b_tbl > 0, &batch.terminal_v5),
                if bt > 0 {
                    batch.legal_masks_u64.as_ptr()
                } else {
                    std::ptr::null()
                },
                if bt > 0 {
                    batch.executed_actions.as_ptr()
                } else {
                    std::ptr::null()
                },
                ptr_or_null(bt > 0, &batch.valid_frame_mask),
                ptr_or_null(bt > 0, &batch.actor_active_mask),
                ptr_or_null(
                    bt > 0 && batch.target_g20.len() == bt * 20,
                    &batch.target_g20,
                ),
                ptr_or_null(has_ora, &batch.ora_sp),
                ptr_or_null(has_ora, &batch.ora_gl),
                ptr_or_null(has_aux, &batch.aux_wait_targets),
                ptr_or_null(has_aux, &batch.aux_own_targets),
                ptr_or_null(has_aux, &batch.aux_danger_targets),
                if has_aux {
                    batch.ending_targets.as_ptr()
                } else {
                    std::ptr::null()
                },
                ptr_or_null(
                    bt > 0 && batch.old_probs.len() == bt * NUM_V2_ACTIONS,
                    &batch.old_probs,
                ),
                ptr_or_null(
                    bt > 0 && batch.old_log_probs.len() == bt,
                    &batch.old_log_probs,
                ),
                ptr_or_null(
                    bt > 0 && batch.tilde_q_adv684.len() == bt * NUM_V2_ACTIONS,
                    &batch.tilde_q_adv684,
                ),
                ptr_or_null(
                    bt > 0 && batch.tilde_residuals.len() == bt,
                    &batch.tilde_residuals,
                ),
                ptr_or_null(bt > 0 && batch.beh_corrs.len() == bt, &batch.beh_corrs),
                denoms.w_active,
                denoms.n_valid_critic,
                denoms.n_valid_pub_aux,
                denoms.b_table_samples,
                reg_alpha,
                q_loss_coef,
                aux_loss_coef,
                m8.as_mut_ptr(),
            );
        }
        check_ffi_error();
        V2TrainMetrics {
            policy_loss: m8[0],
            q_oracle_loss: m8[1],
            pub_value_loss: m8[2],
            table_value_loss: m8[3],
            aux_loss: m8[4],
            policy_entropy: m8[5],
            clip_fraction: m8[6],
            top1_acc: m8[7],
            grad_norm: 0.0,
            critic_grad_norm: 0.0,
        }
    }

    pub fn v2_step_muon_adamw(&self, cfg: &V2MuonAdamwConfig) -> V2StepGradNorms {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let mut gn2 = [0.0f32; 2];
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_step_muon_adamw(
                guard.0,
                cfg.muon_lr,
                cfg.muon_critic_lr,
                cfg.muon_momentum,
                cfg.adamw_actor_lr,
                cfg.adamw_critic_lr,
                cfg.actor_weight_decay,
                cfg.critic_weight_decay,
                cfg.max_grad_norm,
                gn2.as_mut_ptr(),
            );
        }
        check_ffi_error();
        V2StepGradNorms {
            actor_grad_norm: gn2[0],
            critic_grad_norm: gn2[1],
        }
    }

    pub fn v2_update_ema(&self, decay: f32, include_actor: bool) {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_update_ema(guard.0, decay, i32::from(include_actor));
        }
        check_ffi_error();
    }

    pub fn v2_export_grads(&self) -> JanriWeights {
        let mut out = self.skeleton.clone();
        let mut ptrs = Vec::with_capacity(out.tensors.len());
        let mut numels = Vec::with_capacity(out.tensors.len());
        for pt in &mut out.tensors {
            pt.data.fill(0.0);
            ptrs.push(pt.data.as_mut_ptr());
            numels.push(pt.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_export_grads(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
        out
    }

    pub fn v2_import_grads(&self, grads: &JanriWeights) {
        assert_eq!(grads.tensors.len(), self.skeleton.tensors.len());
        let mut ptrs = Vec::with_capacity(grads.tensors.len());
        let mut numels = Vec::with_capacity(grads.tensors.len());
        for (gt, st) in grads.tensors.iter().zip(self.skeleton.tensors.iter()) {
            assert_eq!(gt.name, st.name);
            assert_eq!(gt.data.len(), st.data.len());
            ptrs.push(gt.data.as_ptr());
            numels.push(gt.data.len() as i64);
        }
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_import_grads(guard.0, ptrs.as_ptr(), numels.as_ptr());
        }
        check_ffi_error();
    }

    pub fn v2_eval_seq_sl_no_grad(
        &self,
        batch: &V2SeqTrainMicroBatch,
        denoms: V2GlobalDenoms,
        use_ema: bool,
    ) -> V2TrainMetrics {
        assert_eq!(self.skeleton.config.generation, ModelGeneration::V2);
        let b = batch.batch_seqs;
        let t = batch.max_seq_len;
        let bt = b * t;
        let b_tbl = batch.table_batch_size;
        if bt == 0 && b_tbl == 0 {
            return V2TrainMetrics::default();
        }
        if bt > 0 {
            assert_eq!(batch.cells_i16.len(), bt * V2_NUM_ENTITIES * V2_MAX_SLOTS);
            assert_eq!(batch.cont_f32.len(), bt * V2_NUM_ENTITIES * V2_CONT_DIM);
            assert_eq!(batch.alphas_f32.len(), bt);
            assert_eq!(batch.cond6_f32.len(), b * 6);
            assert_eq!(batch.legal_masks_u64.len(), bt * 11);
            assert_eq!(batch.executed_actions.len(), bt);
            assert_eq!(batch.valid_frame_mask.len(), bt);
            assert_eq!(batch.actor_active_mask.len(), bt);
        }
        if b_tbl > 0 {
            assert_eq!(batch.table_obs_f32.len(), b_tbl * TABLE_OBS_DIM);
            assert_eq!(batch.table_cond6_f32.len(), b_tbl * 6);
            assert_eq!(batch.terminal_v5.len(), b_tbl * 5);
        }
        let has_ora = bt > 0
            && self.skeleton.config.has_oracle_critic
            && batch.ora_sp.len() == bt * V2_ORACLE_SPATIAL_FLOATS
            && batch.ora_gl.len() == bt * V2_ORACLE_GLOBAL_DIM;
        let has_aux = bt > 0
            && batch.aux_wait_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.aux_own_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.aux_danger_targets.len() == bt * 3 * NUM_TILE_TOKENS
            && batch.ending_targets.len() == b;
        let ptr_or_null = |cond: bool, v: &[f32]| -> *const f32 {
            if cond && !v.is_empty() {
                v.as_ptr()
            } else {
                std::ptr::null()
            }
        };

        let mut m8 = [0.0f32; 8];
        let guard = self.handle.lock();
        unsafe {
            janri_torch_v2_eval_seq_sl_no_grad(
                guard.0,
                b as i64,
                t as i64,
                b_tbl as i64,
                if bt > 0 {
                    batch.cells_i16.as_ptr()
                } else {
                    std::ptr::null()
                },
                ptr_or_null(bt > 0, &batch.cont_f32),
                ptr_or_null(bt > 0, &batch.alphas_f32),
                ptr_or_null(b > 0, &batch.cond6_f32),
                ptr_or_null(b_tbl > 0, &batch.table_obs_f32),
                ptr_or_null(b_tbl > 0, &batch.table_cond6_f32),
                ptr_or_null(b_tbl > 0, &batch.terminal_v5),
                if bt > 0 {
                    batch.legal_masks_u64.as_ptr()
                } else {
                    std::ptr::null()
                },
                if bt > 0 {
                    batch.executed_actions.as_ptr()
                } else {
                    std::ptr::null()
                },
                ptr_or_null(bt > 0, &batch.valid_frame_mask),
                ptr_or_null(bt > 0, &batch.actor_active_mask),
                ptr_or_null(
                    bt > 0 && batch.target_g20.len() == bt * 20,
                    &batch.target_g20,
                ),
                ptr_or_null(has_ora, &batch.ora_sp),
                ptr_or_null(has_ora, &batch.ora_gl),
                ptr_or_null(has_aux, &batch.aux_wait_targets),
                ptr_or_null(has_aux, &batch.aux_own_targets),
                ptr_or_null(has_aux, &batch.aux_danger_targets),
                if has_aux {
                    batch.ending_targets.as_ptr()
                } else {
                    std::ptr::null()
                },
                denoms.w_active,
                denoms.n_valid_pub_aux,
                denoms.b_table_samples,
                i32::from(use_ema),
                m8.as_mut_ptr(),
            );
        }
        check_ffi_error();
        V2TrainMetrics {
            policy_loss: m8[0],
            q_oracle_loss: m8[1],
            pub_value_loss: m8[2],
            table_value_loss: m8[3],
            aux_loss: m8[4],
            policy_entropy: m8[5],
            clip_fraction: m8[6],
            top1_acc: m8[7],
            grad_norm: 0.0,
            critic_grad_norm: 0.0,
        }
    }

    pub fn v2_sync_weights_from(&self, src: &Self) {
        if std::ptr::eq(self, src) {
            return;
        }
        let self_addr = self as *const Self as usize;
        let src_addr = src as *const Self as usize;
        let (dst_guard, src_guard) = if self_addr < src_addr {
            let dg = self.handle.lock();
            let sg = src.handle.lock();
            (dg, sg)
        } else {
            let sg = src.handle.lock();
            let dg = self.handle.lock();
            (dg, sg)
        };
        unsafe {
            janri_torch_v2_sync_weights_from(dst_guard.0, src_guard.0);
        }
        check_ffi_error();
    }

    pub fn v2_add_grads_from(&self, src: &Self) {
        if std::ptr::eq(self, src) {
            return;
        }
        let self_addr = self as *const Self as usize;
        let src_addr = src as *const Self as usize;
        let (dst_guard, src_guard) = if self_addr < src_addr {
            let dg = self.handle.lock();
            let sg = src.handle.lock();
            (dg, sg)
        } else {
            let sg = src.handle.lock();
            let dg = self.handle.lock();
            (dg, sg)
        };
        unsafe {
            janri_torch_v2_add_grads_from(dst_guard.0, src_guard.0);
        }
        check_ffi_error();
    }
}
