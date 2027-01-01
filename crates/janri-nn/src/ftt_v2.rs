//! Pure-Rust CPU Backend for `Janri v2` (`$S_3$`-Equivariant 6-Sublayer Field-Time Transformer `FTT`),
//! `W = 128` Circular `V2RingHistory`, Zero-Copy Speculative `V2RingProbe`, `684`-Action Readout,
//! Detached `AuxHidden` & `pub_value`, `TableValueHead`, Independent 6-Layer Whole-Table `Q_oracle`,
//! and Reference `FP32 Muon(match_rms_adamw)`.

use crate::config::{
    LN_WAIT_POS_WEIGHT, ModelConfig, ModelGeneration, V2_ENDING_CLASSES, V2InferenceOutput,
    V2OracleQOutput,
};
use crate::graph_bias::{NUM_V2_SPATIAL_RELATIONS, V2_KEY_ROLE_INDEX, V2_SPATIAL_REL_MATRIX};
use crate::pure_cpu::{
    PureCpuEngine, dot_f32, linear_into, linear_seq_into, rmsnorm_into, sigmoid, silu,
    softmax_inplace,
};
use janri_core::{NUM_V2_ACTIONS, V2_TILE_ACTIONS, V2_TILE_FAMILIES, V2LegalMask, V2RewardCond};
use janri_obs::{
    NUM_TILE_TOKENS, TABLE_OBS_DIM, V2_CELL_VOCAB, V2_MAX_SLOTS, V2_NUM_ENTITIES,
    V2_ORACLE_SPATIAL_CHANNELS, V2EntityObs, V2OracleObs,
};
use rayon::prelude::*;

/// Numerically stable `FP32` `SafeLogSoftmax` over a 684-bit `V2LegalMask`.
pub fn compute_v2_masked_log_softmax(
    logits: &[f32; NUM_V2_ACTIONS],
    legal_mask: V2LegalMask,
) -> ([f32; NUM_V2_ACTIONS], [f32; NUM_V2_ACTIONS]) {
    let mut log_probs = [f32::NEG_INFINITY; NUM_V2_ACTIONS];
    let mut probs = [0.0f32; NUM_V2_ACTIONS];
    if legal_mask.is_empty() {
        return (log_probs, probs);
    }
    let mut max_l = f32::NEG_INFINITY;
    for act in legal_mask.iter() {
        let l = logits[act.index()];
        if l > max_l {
            max_l = l;
        }
    }
    let mut sum_exp = 0.0f32;
    for act in legal_mask.iter() {
        let i = act.index();
        let e = (logits[i] - max_l).exp();
        probs[i] = e;
        sum_exp += e;
    }
    let lse = max_l + sum_exp.max(1e-30).ln();
    let inv_sum = 1.0 / sum_exp.max(1e-30);
    for act in legal_mask.iter() {
        let i = act.index();
        log_probs[i] = logits[i] - lse;
        probs[i] *= inv_sum;
    }
    (log_probs, probs)
}

/// Stateful `W = 128` full-kyoku circular Temporal GQA KV cache for one `Janri v2` player seat.
///
/// Stores pre-normalized and `RoPE(pos)`-rotated keys (`k_cache`) and values (`v_cache`) in layout
/// `[num_layers, K=39, kv_heads, window, head_dim]`.
#[derive(Clone, Debug)]
pub struct V2RingHistory {
    pub num_layers: usize,
    pub kv_heads: usize,
    pub window: usize,
    pub head_dim: usize,
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub ora_layers: usize,
    pub ora_kv_heads: usize,
    pub ora_head_dim: usize,
    pub ora_k_cache: Vec<f32>,
    pub ora_v_cache: Vec<f32>,
    pub total_steps: usize,
    pub ora_total_steps: usize,
}

impl V2RingHistory {
    pub fn new(config: &ModelConfig) -> Self {
        assert_eq!(config.generation, ModelGeneration::V2);
        let num_layers = config.num_layers;
        let kv_heads = config.ftt_temporal_kv_heads;
        let window = config.ftt_window.max(1);
        let head_dim = config.temporal_head_dim();
        let numel = num_layers * V2_NUM_ENTITIES * kv_heads * window * head_dim;
        let ora_layers = if config.has_oracle_critic {
            config.oracle_layers
        } else {
            0
        };
        let ora_kv_heads = config.oracle_temporal_kv_heads.max(1);
        let ora_head_dim = config.oracle_head_dim();
        Self {
            num_layers,
            kv_heads,
            window,
            head_dim,
            k_cache: vec![0.0f32; numel],
            v_cache: vec![0.0f32; numel],
            ora_layers,
            ora_kv_heads,
            ora_head_dim,
            ora_k_cache: Vec::new(),
            ora_v_cache: Vec::new(),
            total_steps: 0,
            ora_total_steps: 0,
        }
    }

    #[inline]
    pub(crate) const fn empty_placeholder() -> Self {
        Self {
            num_layers: 0,
            kv_heads: 0,
            window: 1,
            head_dim: 0,
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            ora_layers: 0,
            ora_kv_heads: 0,
            ora_head_dim: 0,
            ora_k_cache: Vec::new(),
            ora_v_cache: Vec::new(),
            total_steps: 0,
            ora_total_steps: 0,
        }
    }

    #[inline]
    pub(crate) fn ensure_ora_cache(&mut self) {
        if self.ora_layers > 0 && self.ora_k_cache.is_empty() {
            let ora_numel = self.ora_layers
                * V2_NUM_ENTITIES
                * self.ora_kv_heads
                * self.window
                * self.ora_head_dim;
            self.ora_k_cache.resize(ora_numel, 0.0);
            self.ora_v_cache.resize(ora_numel, 0.0);
        }
    }

    /// O(1) kyoku boundary reset without reallocating or zeroing the backing buffers.
    #[inline]
    pub fn reset(&mut self) {
        self.total_steps = 0;
        self.ora_total_steps = 0;
    }

    #[inline]
    pub const fn total_steps(&self) -> usize {
        self.total_steps
    }

    #[inline]
    pub const fn ora_total_steps(&self) -> usize {
        self.ora_total_steps
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.total_steps.min(self.window)
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.total_steps == 0
    }

    /// Create a zero-copy read-only speculative branch (`probe`) borrowing `self` as parent.
    /// Zero heap allocations occur until speculative frames are pushed onto the probe overlay.
    #[inline]
    pub const fn probe(&self) -> V2RingProbe<'_> {
        V2RingProbe {
            parent: self,
            overlay_k: Vec::new(),
            overlay_v: Vec::new(),
            overlay_ora_k: Vec::new(),
            overlay_ora_v: Vec::new(),
            delta_steps: 0,
            ora_delta_steps: 0,
        }
    }

    #[inline]
    pub(crate) fn slot_offset(
        &self,
        layer: usize,
        entity: usize,
        hkv: usize,
        slot: usize,
    ) -> usize {
        (((layer * V2_NUM_ENTITIES + entity) * self.kv_heads + hkv) * self.window + slot)
            * self.head_dim
    }

    #[inline]
    pub(crate) fn ora_slot_offset(
        &self,
        ol: usize,
        entity: usize,
        hkv: usize,
        slot: usize,
    ) -> usize {
        (((ol * V2_NUM_ENTITIES + entity) * self.ora_kv_heads + hkv) * self.window + slot)
            * self.ora_head_dim
    }
}

/// Zero-copy read-only speculative overlay over a parent [`V2RingHistory`] (used by `janri-search`
/// 136-tile posterior rollout trees so branching never copies the 15 MB parent KV ring).
#[derive(Clone, Debug)]
pub struct V2RingProbe<'a> {
    pub parent: &'a V2RingHistory,
    /// Sparse appended frames `[delta_steps, num_layers, K=39, kv_heads, head_dim]`.
    overlay_k: Vec<f32>,
    overlay_v: Vec<f32>,
    overlay_ora_k: Vec<f32>,
    overlay_ora_v: Vec<f32>,
    delta_steps: usize,
    ora_delta_steps: usize,
}

impl<'a> V2RingProbe<'a> {
    #[inline]
    pub const fn total_steps(&self) -> usize {
        self.parent.total_steps + self.delta_steps
    }

    #[inline]
    pub const fn delta_steps(&self) -> usize {
        self.delta_steps
    }

    /// Fork an active speculative probe cheaply (copies only the tiny branch overlay, sharing `parent`).
    #[inline]
    pub fn fork(&self) -> Self {
        Self {
            parent: self.parent,
            overlay_k: self.overlay_k.clone(),
            overlay_v: self.overlay_v.clone(),
            overlay_ora_k: self.overlay_ora_k.clone(),
            overlay_ora_v: self.overlay_ora_v.clone(),
            delta_steps: self.delta_steps,
            ora_delta_steps: self.ora_delta_steps,
        }
    }

    /// Reset this probe back to the parent snapshot in O(1) while retaining overlay capacity for reuse.
    #[inline]
    pub fn rewind_to_parent(&mut self) {
        self.overlay_k.clear();
        self.overlay_v.clear();
        self.overlay_ora_k.clear();
        self.overlay_ora_v.clear();
        self.delta_steps = 0;
        self.ora_delta_steps = 0;
    }

    #[cfg(feature = "libtorch")]
    pub(crate) fn materialize_ring(&self) -> V2RingHistory {
        let mut ring = self.parent.clone();
        let hd = ring.head_dim;
        let win = ring.window;
        for d_idx in 0..self.delta_steps {
            let slot = (self.parent.total_steps + d_idx) % win;
            for l in 0..ring.num_layers {
                for ent in 0..V2_NUM_ENTITIES {
                    for hkv in 0..ring.kv_heads {
                        let dst = ring.slot_offset(l, ent, hkv, slot);
                        let src = self.overlay_offset(d_idx, l, ent, hkv);
                        ring.k_cache[dst..dst + hd].copy_from_slice(&self.overlay_k[src..src + hd]);
                        ring.v_cache[dst..dst + hd].copy_from_slice(&self.overlay_v[src..src + hd]);
                    }
                }
            }
        }
        if !self.overlay_ora_k.is_empty() && ring.ora_layers > 0 {
            ring.ensure_ora_cache();
            let ohd = ring.ora_head_dim;
            let ora_stride = self.ora_frame_stride();
            for d_idx in 0..self.delta_steps {
                if (d_idx + 1) * ora_stride > self.overlay_ora_k.len() {
                    break;
                }
                let slot = (self.parent.total_steps + d_idx) % win;
                for ol in 0..ring.ora_layers {
                    for ent in 0..V2_NUM_ENTITIES {
                        for hkv in 0..ring.ora_kv_heads {
                            let dst = ring.ora_slot_offset(ol, ent, hkv, slot);
                            let src = self.ora_overlay_offset(d_idx, ol, ent, hkv);
                            ring.ora_k_cache[dst..dst + ohd]
                                .copy_from_slice(&self.overlay_ora_k[src..src + ohd]);
                            ring.ora_v_cache[dst..dst + ohd]
                                .copy_from_slice(&self.overlay_ora_v[src..src + ohd]);
                        }
                    }
                }
            }
        }
        ring.total_steps = self.parent.total_steps + self.delta_steps;
        ring.ora_total_steps = self.parent.ora_total_steps + self.ora_delta_steps;
        ring
    }

    #[cfg(feature = "libtorch")]
    pub(crate) fn record_committed_ring_step(&mut self, updated: &V2RingHistory) {
        let cur_delta = self.delta_steps;
        let pos = self.parent.total_steps + cur_delta;
        let slot = pos % updated.window;
        let hd = updated.head_dim;
        let f_stride = self.frame_stride();
        self.overlay_k.resize((cur_delta + 1) * f_stride, 0.0);
        self.overlay_v.resize((cur_delta + 1) * f_stride, 0.0);
        for l in 0..updated.num_layers {
            for ent in 0..V2_NUM_ENTITIES {
                for hkv in 0..updated.kv_heads {
                    let src = updated.slot_offset(l, ent, hkv, slot);
                    let dst = self.overlay_offset(cur_delta, l, ent, hkv);
                    self.overlay_k[dst..dst + hd].copy_from_slice(&updated.k_cache[src..src + hd]);
                    self.overlay_v[dst..dst + hd].copy_from_slice(&updated.v_cache[src..src + hd]);
                }
            }
        }
        if !updated.ora_k_cache.is_empty()
            && updated.ora_layers > 0
            && updated.ora_total_steps == updated.total_steps
        {
            let ohd = updated.ora_head_dim;
            let ora_stride = self.ora_frame_stride();
            self.overlay_ora_k.resize((cur_delta + 1) * ora_stride, 0.0);
            self.overlay_ora_v.resize((cur_delta + 1) * ora_stride, 0.0);
            for ol in 0..updated.ora_layers {
                for ent in 0..V2_NUM_ENTITIES {
                    for hkv in 0..updated.ora_kv_heads {
                        let src = updated.ora_slot_offset(ol, ent, hkv, slot);
                        let dst = self.ora_overlay_offset(cur_delta, ol, ent, hkv);
                        self.overlay_ora_k[dst..dst + ohd]
                            .copy_from_slice(&updated.ora_k_cache[src..src + ohd]);
                        self.overlay_ora_v[dst..dst + ohd]
                            .copy_from_slice(&updated.ora_v_cache[src..src + ohd]);
                    }
                }
            }
            self.ora_delta_steps += 1;
        }
        self.delta_steps += 1;
    }

    #[inline]
    fn frame_stride(&self) -> usize {
        self.parent.num_layers * V2_NUM_ENTITIES * self.parent.kv_heads * self.parent.head_dim
    }

    #[inline]
    fn overlay_offset(&self, step_idx: usize, layer: usize, entity: usize, hkv: usize) -> usize {
        step_idx * self.frame_stride()
            + ((layer * V2_NUM_ENTITIES + entity) * self.parent.kv_heads + hkv)
                * self.parent.head_dim
    }

    #[inline]
    fn ora_frame_stride(&self) -> usize {
        self.parent.ora_layers
            * V2_NUM_ENTITIES
            * self.parent.ora_kv_heads
            * self.parent.ora_head_dim
    }

    #[inline]
    fn ora_overlay_offset(&self, step_idx: usize, ol: usize, entity: usize, hkv: usize) -> usize {
        step_idx * self.ora_frame_stride()
            + ((ol * V2_NUM_ENTITIES + entity) * self.parent.ora_kv_heads + hkv)
                * self.parent.ora_head_dim
    }
}

enum OracleTemporalCtx<'a, 'p> {
    Ring {
        ring: &'a mut V2RingHistory,
        pos: usize,
        commit: bool,
    },
    Probe {
        probe: &'a mut V2RingProbe<'p>,
        pos: usize,
        cur_delta: usize,
    },
}

#[inline]
fn apply_alpha_rotation_inplace(vec_d: &mut [f32], alpha: f32) {
    let d = vec_d.len();
    let half = d / 2;
    let safe_alpha = alpha.clamp(1e-5, 1.0);
    let u = safe_alpha.ln();
    if u.abs() < 1e-12 {
        return;
    }
    for i in 0..half {
        let omega = 10_000.0_f32.powf(-(2.0 * i as f32) / (d as f32));
        let theta = u * omega;
        let (s, c) = theta.sin_cos();
        let a = vec_d[i];
        let b = vec_d[i + half];
        vec_d[i] = a * c - b * s;
        vec_d[i + half] = a * s + b * c;
    }
}

#[inline]
pub(crate) fn center_active_ranks_1d(raw4: [f32; 4], p_cnt: usize) -> [f32; 4] {
    if p_cnt == 3 {
        let m = (raw4[0] as f64 + raw4[1] as f64 + raw4[2] as f64) / 3.0;
        [
            (raw4[0] as f64 - m) as f32,
            (raw4[1] as f64 - m) as f32,
            (raw4[2] as f64 - m) as f32,
            0.0,
        ]
    } else {
        let m = 0.25 * (raw4[0] as f64 + raw4[1] as f64 + raw4[2] as f64 + raw4[3] as f64);
        [
            (raw4[0] as f64 - m) as f32,
            (raw4[1] as f64 - m) as f32,
            (raw4[2] as f64 - m) as f32,
            (raw4[3] as f64 - m) as f32,
        ]
    }
}

#[inline]
#[allow(clippy::needless_range_loop)]
pub(crate) fn center_active_pp_2d(mat: &mut [[f32; 4]; 4], p_cnt: usize) {
    let p = p_cnt.clamp(3, 4);
    let inv_p = 1.0 / (p as f32);
    for rel in 0..4 {
        for r in 0..4 {
            if rel >= p || r >= p {
                mat[rel][r] = 0.0;
            }
        }
    }
    for rel in 0..p {
        let mut row_sum = 0.0f32;
        for r in 0..p {
            row_sum += mat[rel][r];
        }
        let row_mean = row_sum * inv_p;
        for r in 0..p {
            mat[rel][r] -= row_mean;
        }
    }
    for r in 0..p {
        let mut col_sum = 0.0f32;
        for rel in 0..p {
            col_sum += mat[rel][r];
        }
        let col_mean = col_sum * inv_p;
        for rel in 0..p {
            mat[rel][r] -= col_mean;
        }
    }
}

#[inline]
fn apply_rope_inplace(vec_hd: &mut [f32], pos: usize, rope_base: f32) {
    if pos == 0 {
        return;
    }
    let hd = vec_hd.len();
    let half = hd / 2;
    let pos_f = pos as f32;
    for i in 0..half {
        let inv_freq = rope_base.powf(-(2.0 * i as f32) / (hd as f32));
        let theta = pos_f * inv_freq;
        let (s, c) = theta.sin_cos();
        let a = vec_hd[i];
        let b = vec_hd[i + half];
        vec_hd[i] = a * c - b * s;
        vec_hd[i + half] = a * s + b * c;
    }
}

/// Reference `FP32` 5-step Quintic Newton-Schulz orthogonalization (`(3.4445, -4.7750, 2.0315)`)
/// with `match_rms_adamw` (`sqrt(max(rows, cols)) * sqrt(1 / 19)`) RMS scaling.
pub fn muon_newton_schulz_orthogonalize_f32(mat: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(mat.len(), rows * cols);
    let mut norm_sq = 0.0f32;
    for &v in mat {
        norm_sq += v * v;
    }
    let inv_norm = 1.0f32 / (norm_sq.sqrt() + 1e-7f32);

    let transposed = rows > cols;
    let (r, c) = if transposed {
        (cols, rows)
    } else {
        (rows, cols)
    };
    let mut x = vec![0.0f32; r * c];
    if transposed {
        for i in 0..rows {
            for j in 0..cols {
                x[j * rows + i] = mat[i * cols + j] * inv_norm;
            }
        }
    } else {
        for (dst, &src) in x.iter_mut().zip(mat.iter()) {
            *dst = src * inv_norm;
        }
    }

    const A_COEF: f32 = 3.4445;
    const B_COEF: f32 = -4.7750;
    const C_COEF: f32 = 2.0315;

    let mut gram = vec![0.0f32; r * r];
    let mut b_mat = vec![0.0f32; r * r];
    let mut next_x = vec![0.0f32; r * c];

    for _ in 0..5 {
        // gram = X @ X^T ([r, r])
        for i in 0..r {
            let xi = &x[i * c..(i + 1) * c];
            for j in i..r {
                let xj = &x[j * c..(j + 1) * c];
                let d = dot_f32(xi, xj);
                gram[i * r + j] = d;
                gram[j * r + i] = d;
            }
        }
        // b_mat = B_COEF * gram + C_COEF * (gram @ gram)
        for i in 0..r {
            let gi = &gram[i * r..(i + 1) * r];
            for j in i..r {
                let gj = &gram[j * r..(j + 1) * r];
                let g2 = dot_f32(gi, gj);
                let val = B_COEF * gram[i * r + j] + C_COEF * g2;
                b_mat[i * r + j] = val;
                b_mat[j * r + i] = val;
            }
        }
        // next_x = A_COEF * X + b_mat @ X
        for i in 0..r {
            let bi = &b_mat[i * r..(i + 1) * r];
            for col in 0..c {
                let mut acc = A_COEF * x[i * c + col];
                for k in 0..r {
                    acc += bi[k] * x[k * c + col];
                }
                next_x[i * c + col] = acc;
            }
        }
        std::mem::swap(&mut x, &mut next_x);
    }

    let scale = (rows.max(cols) as f32).sqrt() * (1.0_f32 / 19.0_f32).sqrt();
    if transposed {
        let mut out = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[i * cols + j] = x[j * rows + i] * scale;
            }
        }
        out
    } else {
        for v in &mut x {
            *v *= scale;
        }
        x
    }
}

#[inline]
#[allow(clippy::needless_range_loop)]
pub(crate) fn center_rel_v5(mat: &mut [[f32; 5]; 4], p_cnt: usize) {
    let p = p_cnt.clamp(3, 4);
    let inv_p = 1.0 / (p as f32);
    let mut ranks4 = [[0.0f32; 4]; 4];
    let mut s4 = [0.0f32; 4];
    for rel in 0..4 {
        for r in 0..4 {
            ranks4[rel][r] = mat[rel][r];
        }
        s4[rel] = mat[rel][4];
    }
    center_active_pp_2d(&mut ranks4, p);
    let s_centered = center_active_ranks_1d(s4, p);
    for rel in 0..4 {
        for r in 0..4 {
            mat[rel][r] = ranks4[rel][r];
        }
        mat[rel][4] = if rel < p { s_centered[rel] } else { 0.0 };
    }
    let _ = inv_p;
}

/// Extra internal readout tensors exposed for `PureCpuSmokeTrainer` exact loss parity with `libtorch`.
#[derive(Clone, Debug)]
pub(crate) struct V2CpuReadoutExtras {
    pub pub_s_centered4: [f32; 4],
    pub wait_logits: [[f32; NUM_TILE_TOKENS]; 3],
    pub own_logits: [[f32; NUM_TILE_TOKENS]; 3],
    pub danger_logits: [[f32; NUM_TILE_TOKENS]; 3],
    pub ending_logits: [f32; V2_ENDING_CLASSES],
}

impl PureCpuEngine {
    #[inline]
    pub(crate) fn v2_compute_e_cond_6(&self, cond6: &[f32; 6]) -> Vec<f32> {
        let cd = self.weights.config.cond_dim;
        let mut e_cond = vec![0.0f32; cd];
        linear_into(self.p("ftt.cond.fc1.weight"), None, cond6, &mut e_cond);
        for v in &mut e_cond {
            *v = silu(*v);
        }
        e_cond
    }

    #[inline]
    pub(crate) fn v2_compute_critic_e_cond_6(&self, cond6: &[f32; 6]) -> Vec<f32> {
        let cd = self.weights.config.cond_dim;
        let mut e_cond = vec![0.0f32; cd];
        linear_into(
            self.p("ftt.critic_cond.fc1.weight"),
            None,
            cond6,
            &mut e_cond,
        );
        for v in &mut e_cond {
            *v = silu(*v);
        }
        e_cond
    }

    #[inline]
    pub(crate) fn v2_compute_ora_e_cond_6(&self, cond6: &[f32; 6]) -> Vec<f32> {
        let cd = self.weights.config.cond_dim;
        let mut e_cond = vec![0.0f32; cd];
        linear_into(
            self.p("ftt.q_oracle.cond.fc1.weight"),
            None,
            cond6,
            &mut e_cond,
        );
        for v in &mut e_cond {
            *v = silu(*v);
        }
        e_cond
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn v2_compute_e_cond(&self, cond: V2RewardCond) -> Vec<f32> {
        let c6 = cond.cond_in6(self.weights.config.active_players() as u8);
        self.v2_compute_e_cond_6(&c6)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn v2_compute_critic_e_cond(&self, cond: V2RewardCond) -> Vec<f32> {
        let c6 = cond.cond_in6(self.weights.config.active_players() as u8);
        self.v2_compute_critic_e_cond_6(&c6)
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn v2_compute_ora_e_cond(&self, cond: V2RewardCond) -> Vec<f32> {
        let c6 = cond.cond_in6(self.weights.config.active_players() as u8);
        self.v2_compute_ora_e_cond_6(&c6)
    }

    /// Scoreboard-only batch evaluation taking raw `cond6: [f32; 6]` directly.
    pub(crate) fn v2_forward_table_values_cond6(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        cond6_batch: &[[f32; 6]],
    ) -> Vec<[f32; 5]> {
        assert_eq!(self.weights.config.generation, ModelGeneration::V2);
        assert_eq!(table_obs_batch.len(), cond6_batch.len());
        let cfg = &self.weights.config;
        let cd = cfg.cond_dim;
        let mid_d = (cfg.d_model / 2).max(32);
        let p_cnt = cfg.active_players();

        table_obs_batch
            .iter()
            .zip(cond6_batch.iter())
            .map(|(tbl, c6)| {
                let critic_ec = self.v2_compute_critic_e_cond_6(c6);
                let mut tbl_in = vec![0.0f32; TABLE_OBS_DIM + cd];
                tbl_in[0..TABLE_OBS_DIM].copy_from_slice(tbl);
                tbl_in[TABLE_OBS_DIM..TABLE_OBS_DIM + cd].copy_from_slice(&critic_ec);

                let mut h1_raw = vec![0.0f32; mid_d];
                let mut h1 = vec![0.0f32; mid_d];
                let mut h2 = vec![0.0f32; mid_d];
                linear_into(
                    self.p("ftt.table_value.fc1.weight"),
                    Some(self.p("ftt.table_value.fc1.bias")),
                    &tbl_in,
                    &mut h1_raw,
                );
                rmsnorm_into(
                    &h1_raw,
                    self.p("ftt.table_value.norm1.weight"),
                    None,
                    None,
                    cfg.rms_eps,
                    &mut h1,
                );
                for v in &mut h1 {
                    *v = silu(*v);
                }
                linear_into(
                    self.p("ftt.table_value.fc2.weight"),
                    Some(self.p("ftt.table_value.fc2.bias")),
                    &h1,
                    &mut h2,
                );
                for v in &mut h2 {
                    *v = silu(*v);
                }
                let mut raw5 = [0.0f32; 5];
                linear_into(
                    self.p("ftt.table_value.fc3.weight"),
                    Some(self.p("ftt.table_value.fc3.bias")),
                    &h2,
                    &mut raw5,
                );
                let ranks4 = center_active_ranks_1d([raw5[0], raw5[1], raw5[2], raw5[3]], p_cnt);
                [ranks4[0], ranks4[1], ranks4[2], ranks4[3], raw5[4]]
            })
            .collect()
    }

    /// Scoreboard-only batch evaluation of `ftt.table_value.*` (`V_table(table_obs[48], cond6)` -> `table_v5[5]`).
    pub fn v2_forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        conds: &[V2RewardCond],
    ) -> Vec<[f32; 5]> {
        let p_cnt = self.weights.config.active_players() as u8;
        let c6s: Vec<[f32; 6]> = conds.iter().map(|c| c.cond_in6(p_cnt)).collect();
        self.v2_forward_table_values_cond6(table_obs_batch, &c6s)
    }

    #[allow(clippy::needless_range_loop)]
    fn v2_embed_single_frame(&self, obs: &V2EntityObs, out_seq: &mut [f32]) {
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let eps = cfg.rms_eps;
        let cell_emb = self.p("ftt.embed.cell");
        let key_emb = self.p("ftt.embed.key");
        let ct_w = self.p("ftt.embed.cont_tile.weight");
        let ct_b = self.p("ftt.embed.cont_tile.bias");
        let cs_w = self.p("ftt.embed.cont_seat.weight");
        let cs_b = self.p("ftt.embed.cont_seat.bias");
        let cr_w = self.p("ftt.embed.cont_reg.weight");
        let cr_b = self.p("ftt.embed.cont_reg.bias");
        let in_nw = self.p("ftt.embed.in_norm.weight");

        let mut raw = vec![0.0f32; d];
        let mut cont_proj = vec![0.0f32; d];

        for k in 0..V2_NUM_ENTITIES {
            let role = V2_KEY_ROLE_INDEX[k];
            raw.copy_from_slice(&key_emb[role * d..(role + 1) * d]);

            for s in 0..V2_MAX_SLOTS {
                let id = obs.cells[k][s];
                if id >= 0 && (id as usize) < V2_CELL_VOCAB {
                    let uid = id as usize;
                    let emb = &cell_emb[uid * d..(uid + 1) * d];
                    for c in 0..d {
                        raw[c] += emb[c];
                    }
                }
            }

            if k < 34 {
                linear_into(ct_w, Some(ct_b), &obs.cont[k], &mut cont_proj);
            } else if k < 38 {
                linear_into(cs_w, Some(cs_b), &obs.cont[k], &mut cont_proj);
            } else {
                linear_into(cr_w, Some(cr_b), &obs.cont[k], &mut cont_proj);
            }
            for c in 0..d {
                raw[c] += cont_proj[c];
            }

            let dst = &mut out_seq[k * d..(k + 1) * d];
            rmsnorm_into(&raw, in_nw, None, None, eps, dst);
            apply_alpha_rotation_inplace(dst, obs.alpha);
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn v2_embed_q_oracle_single_frame(
        &self,
        obs: &V2EntityObs,
        ora: &V2OracleObs,
        out_seq: &mut [f32],
    ) {
        let cfg = &self.weights.config;
        let od = cfg.oracle_dim;
        let eps = cfg.rms_eps;
        let p_cnt = cfg.active_players();

        let cell_emb = self.p("ftt.q_oracle.embed.cell");
        let key_emb = self.p("ftt.q_oracle.embed.key");
        let ct_w = self.p("ftt.q_oracle.embed.cont_tile.weight");
        let ct_b = self.p("ftt.q_oracle.embed.cont_tile.bias");
        let cs_w = self.p("ftt.q_oracle.embed.cont_seat.weight");
        let cs_b = self.p("ftt.q_oracle.embed.cont_seat.bias");
        let cr_w = self.p("ftt.q_oracle.embed.cont_reg.weight");
        let cr_b = self.p("ftt.q_oracle.embed.cont_reg.bias");
        let ot_w = self.p("ftt.q_oracle.embed.ora_tile_proj.weight");
        let ot_b = self.p("ftt.q_oracle.embed.ora_tile_proj.bias");
        let os_w = self.p("ftt.q_oracle.embed.ora_seat_proj.weight");
        let in_nw = self.p("ftt.q_oracle.embed.in_norm.weight");

        let mut raw = vec![0.0f32; od];
        let mut proj = vec![0.0f32; od];
        let mut tile_ora = [0.0f32; V2_ORACLE_SPATIAL_CHANNELS];

        for k in 0..V2_NUM_ENTITIES {
            let role = V2_KEY_ROLE_INDEX[k];
            raw.copy_from_slice(&key_emb[role * od..(role + 1) * od]);

            for s in 0..V2_MAX_SLOTS {
                let id = obs.cells[k][s];
                if id >= 0 && (id as usize) < V2_CELL_VOCAB {
                    let uid = id as usize;
                    let emb = &cell_emb[uid * od..(uid + 1) * od];
                    for c in 0..od {
                        raw[c] += emb[c];
                    }
                }
            }

            if k < 34 {
                linear_into(ct_w, Some(ct_b), &obs.cont[k], &mut proj);
                for c in 0..od {
                    raw[c] += proj[c];
                }
                for ch in 0..V2_ORACLE_SPATIAL_CHANNELS {
                    tile_ora[ch] = ora.spatial[ch * NUM_TILE_TOKENS + k];
                }
                linear_into(ot_w, Some(ot_b), &tile_ora, &mut proj);
                for c in 0..od {
                    raw[c] += proj[c];
                }
            } else if k < 38 {
                linear_into(cs_w, Some(cs_b), &obs.cont[k], &mut proj);
                for c in 0..od {
                    raw[c] += proj[c];
                }
                let rel = k - 34;
                // Add bias-free `ora_seat_proj` Only on active opponent seats `rel in 1..P`
                // (`rel == 0` hero gets 0; Sanma dummy seat `rel >= 3` / entity `37` is strictly masked to 0).
                if rel >= 1 && rel < p_cnt {
                    let opp = rel - 1;
                    let seat_ora = &ora.global[opp * 24..(opp + 1) * 24];
                    linear_into(os_w, None, seat_ora, &mut proj);
                    for c in 0..od {
                        raw[c] += proj[c];
                    }
                }
            } else {
                linear_into(cr_w, Some(cr_b), &obs.cont[k], &mut proj);
                for c in 0..od {
                    raw[c] += proj[c];
                }
            }

            let dst = &mut out_seq[k * od..(k + 1) * od];
            rmsnorm_into(&raw, in_nw, None, None, eps, dst);
            apply_alpha_rotation_inplace(dst, obs.alpha);
        }
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn v2_spatial_mha_39_inplace(
        &self,
        seq: &mut [f32],
        d: usize,
        num_heads: usize,
        head_dim: usize,
        norm_w: &[f32],
        gamma_add: Option<&[f32]>,
        beta_add: Option<&[f32]>,
        qkv_w: &[f32],
        qn_w: &[f32],
        kn_w: &[f32],
        rel_bias: &[f32],
        out_w: &[f32],
        eps: f32,
    ) {
        let s_dim = num_heads * head_dim;
        let mut u_seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        for k in 0..V2_NUM_ENTITIES {
            rmsnorm_into(
                &seq[k * d..(k + 1) * d],
                norm_w,
                gamma_add,
                beta_add,
                eps,
                &mut u_seq[k * d..(k + 1) * d],
            );
        }

        let mut qkv = vec![0.0f32; V2_NUM_ENTITIES * 3 * s_dim];
        linear_seq_into(qkv_w, None, &u_seq, V2_NUM_ENTITIES, d, 3 * s_dim, &mut qkv);

        let mut q_normed = vec![0.0f32; V2_NUM_ENTITIES * s_dim];
        let mut k_normed = vec![0.0f32; V2_NUM_ENTITIES * s_dim];
        for k in 0..V2_NUM_ENTITIES {
            let base = k * 3 * s_dim;
            for h in 0..num_heads {
                let q_src = &qkv[base + h * head_dim..base + (h + 1) * head_dim];
                let k_src = &qkv[base + s_dim + h * head_dim..base + s_dim + (h + 1) * head_dim];
                rmsnorm_into(
                    q_src,
                    qn_w,
                    None,
                    None,
                    eps,
                    &mut q_normed[k * s_dim + h * head_dim..k * s_dim + (h + 1) * head_dim],
                );
                rmsnorm_into(
                    k_src,
                    kn_w,
                    None,
                    None,
                    eps,
                    &mut k_normed[k * s_dim + h * head_dim..k * s_dim + (h + 1) * head_dim],
                );
            }
        }

        let scale = 1.0 / (head_dim as f32).sqrt();
        let is_sanma = self.weights.config.is_sanma();
        let mut ctx = vec![0.0f32; V2_NUM_ENTITIES * s_dim];
        let mut scores = [0.0f32; V2_NUM_ENTITIES];

        for h in 0..num_heads {
            let rb_h = &rel_bias[h * NUM_V2_SPATIAL_RELATIONS..(h + 1) * NUM_V2_SPATIAL_RELATIONS];
            for i in 0..V2_NUM_ENTITIES {
                let qi = &q_normed[i * s_dim + h * head_dim..i * s_dim + (h + 1) * head_dim];
                for j in 0..V2_NUM_ENTITIES {
                    if is_sanma && ((1..=7).contains(&j) || j == 37) {
                        scores[j] = -1.0e9;
                    } else {
                        let kj =
                            &k_normed[j * s_dim + h * head_dim..j * s_dim + (h + 1) * head_dim];
                        let rel_id = V2_SPATIAL_REL_MATRIX[i][j] as usize;
                        scores[j] = dot_f32(qi, kj) * scale + rb_h[rel_id];
                    }
                }
                softmax_inplace(&mut scores);
                let out_hi = &mut ctx[i * s_dim + h * head_dim..i * s_dim + (h + 1) * head_dim];
                for j in 0..V2_NUM_ENTITIES {
                    let w = scores[j];
                    let v_base = j * 3 * s_dim + 2 * s_dim + h * head_dim;
                    let vj = &qkv[v_base..v_base + head_dim];
                    for c in 0..head_dim {
                        out_hi[c] += w * vj[c];
                    }
                }
            }
        }

        let mut proj = vec![0.0f32; V2_NUM_ENTITIES * d];
        linear_seq_into(out_w, None, &ctx, V2_NUM_ENTITIES, s_dim, d, &mut proj);
        for idx in 0..(V2_NUM_ENTITIES * d) {
            seq[idx] += proj[idx];
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn v2_relu2_ffn_39_inplace(
        &self,
        seq: &mut [f32],
        d: usize,
        ffn_dim: usize,
        norm_w: &[f32],
        gamma_add: Option<&[f32]>,
        beta_add: Option<&[f32]>,
        up_w: &[f32],
        down_w: &[f32],
        eps: f32,
    ) {
        let mut u_seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        for k in 0..V2_NUM_ENTITIES {
            rmsnorm_into(
                &seq[k * d..(k + 1) * d],
                norm_w,
                gamma_add,
                beta_add,
                eps,
                &mut u_seq[k * d..(k + 1) * d],
            );
        }
        let mut hid = vec![0.0f32; V2_NUM_ENTITIES * ffn_dim];
        linear_seq_into(up_w, None, &u_seq, V2_NUM_ENTITIES, d, ffn_dim, &mut hid);
        for v in &mut hid {
            let r = v.max(0.0);
            *v = r * r;
        }
        let mut proj = vec![0.0f32; V2_NUM_ENTITIES * d];
        linear_seq_into(down_w, None, &hid, V2_NUM_ENTITIES, ffn_dim, d, &mut proj);
        for idx in 0..(V2_NUM_ENTITIES * d) {
            seq[idx] += proj[idx];
        }
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    fn v2_readout_heads(
        &self,
        obs: &V2EntityObs,
        x_seq: &[f32],
        actor_e_cond: &[f32],
        critic_e_cond: &[f32],
        cond6: &[f32; 6],
        cond_opt: Option<V2RewardCond>,
        ora_obs: Option<&V2OracleObs>,
        ora_ctx: Option<OracleTemporalCtx<'_, '_>>,
        legal_mask: V2LegalMask,
    ) -> (V2InferenceOutput, V2CpuReadoutExtras) {
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let eps = cfg.rms_eps;
        let mid_d = (d / 2).max(32);
        let p_cnt = cfg.active_players();

        let mut out_gb = vec![0.0f32; 2 * d];
        linear_into(
            self.p("ftt.output_cond_gb.weight"),
            None,
            actor_e_cond,
            &mut out_gb,
        );
        let out_nw = self.p("ftt.output_norm.weight");
        let mut h_final = vec![0.0f32; V2_NUM_ENTITIES * d];
        for k in 0..V2_NUM_ENTITIES {
            rmsnorm_into(
                &x_seq[k * d..(k + 1) * d],
                out_nw,
                Some(&out_gb[0..d]),
                Some(&out_gb[d..2 * d]),
                eps,
                &mut h_final[k * d..(k + 1) * d],
            );
        }

        // 1. 684-action $S_3$-equivariant Actor readout (`[34, 20]` + `[4]`)
        let mut policy_logits = [0.0f32; NUM_V2_ACTIONS];
        linear_seq_into(
            self.p("ftt.readout.tile.weight"),
            Some(self.p("ftt.readout.tile.bias")),
            &h_final[0..34 * d],
            34,
            d,
            V2_TILE_FAMILIES,
            &mut policy_logits[0..V2_TILE_ACTIONS],
        );
        linear_into(
            self.p("ftt.readout.global.weight"),
            Some(self.p("ftt.readout.global.bias")),
            &h_final[38 * d..39 * d],
            &mut policy_logits[V2_TILE_ACTIONS..NUM_V2_ACTIONS],
        );

        let (masked_log_probs, probs) = compute_v2_masked_log_softmax(&policy_logits, legal_mask);

        // 2. 4-seat shared `pub_value`: hero ranks [0..4] 1D-centered only; score col [4] double-masked across 0..P
        let cd = cfg.cond_dim;
        let pv_w1 = self.p("ftt.pub_value.fc1.weight");
        let pv_b1 = self.p("ftt.pub_value.fc1.bias");
        let pv_w2 = self.p("ftt.pub_value.fc2.weight");
        let pv_b2 = self.p("ftt.pub_value.fc2.bias");
        let mut pv_in = vec![0.0f32; 2 * d + cd];
        pv_in[d..2 * d].copy_from_slice(&h_final[38 * d..39 * d]);
        pv_in[2 * d..2 * d + cd].copy_from_slice(critic_e_cond);
        let mut pv_h = vec![0.0f32; mid_d];
        let mut pv_raw4 = [[0.0f32; 5]; 4];
        for rel in 0..4usize {
            pv_in[0..d].copy_from_slice(&h_final[(34 + rel) * d..(35 + rel) * d]);
            linear_into(pv_w1, Some(pv_b1), &pv_in, &mut pv_h);
            for v in &mut pv_h {
                *v = silu(*v);
            }
            linear_into(pv_w2, Some(pv_b2), &pv_h, &mut pv_raw4[rel]);
        }
        let rank0 = center_active_ranks_1d(
            [pv_raw4[0][0], pv_raw4[0][1], pv_raw4[0][2], pv_raw4[0][3]],
            p_cnt,
        );
        let s_raw = [pv_raw4[0][4], pv_raw4[1][4], pv_raw4[2][4], pv_raw4[3][4]];
        let pub_s_centered4 = center_active_ranks_1d(s_raw, p_cnt);
        let v_dp = [rank0[0], rank0[1], rank0[2], rank0[3], pub_s_centered4[0]];
        let expected_utility = match cond_opt {
            Some(c) => c.utility_of_v5(&v_dp, p_cnt as u8),
            None => 0.0,
        };

        // 3. Detached `AuxHidden` (`wait[3,34], own[3,34], danger[3,34], ending[8]`)
        let ln_wait_pw = if cfg.wait_pos_weight > 1e-6 {
            cfg.wait_pos_weight.ln()
        } else {
            LN_WAIT_POS_WEIGHT
        };
        let aux_tw1 = self.p("ftt.aux.tile_fc1.weight");
        let aux_tb1 = self.p("ftt.aux.tile_fc1.bias");
        let aux_tw2 = self.p("ftt.aux.tile_fc2.weight");
        let aux_tb2 = self.p("ftt.aux.tile_fc2.bias");

        let mut pair_2d = vec![0.0f32; 2 * d];
        let mut aux_h = vec![0.0f32; mid_d];
        let mut out9 = [0.0f32; 9];
        let mut opp_wait_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut opp_owns_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut opp_danger_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut wait_logits = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut own_logits = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut danger_logits = [[0.0f32; NUM_TILE_TOKENS]; 3];

        for t in 0..34usize {
            pair_2d[0..d].copy_from_slice(&h_final[t * d..(t + 1) * d]);
            pair_2d[d..2 * d].copy_from_slice(&h_final[38 * d..39 * d]);
            linear_into(aux_tw1, Some(aux_tb1), &pair_2d, &mut aux_h);
            for v in &mut aux_h {
                *v = silu(*v);
            }
            linear_into(aux_tw2, Some(aux_tb2), &aux_h, &mut out9);
            for opp in 0..3 {
                wait_logits[opp][t] = out9[opp];
                own_logits[opp][t] = out9[3 + opp];
                danger_logits[opp][t] = out9[6 + opp];
                if self.weights.config.num_players == 3 && (opp >= 2 || (1..=7).contains(&t)) {
                    opp_wait_probs[opp][t] = 0.0;
                    opp_owns_probs[opp][t] = 0.0;
                    opp_danger_probs[opp][t] = 0.0;
                } else {
                    opp_wait_probs[opp][t] = sigmoid(out9[opp] - ln_wait_pw);
                    opp_owns_probs[opp][t] = sigmoid(out9[3 + opp]);
                    opp_danger_probs[opp][t] = sigmoid(out9[6 + opp] - ln_wait_pw);
                }
            }
        }

        pair_2d[0..d].copy_from_slice(&h_final[34 * d..35 * d]);
        pair_2d[d..2 * d].copy_from_slice(&h_final[38 * d..39 * d]);
        linear_into(
            self.p("ftt.aux.ending_fc1.weight"),
            Some(self.p("ftt.aux.ending_fc1.bias")),
            &pair_2d,
            &mut aux_h,
        );
        for v in &mut aux_h {
            *v = silu(*v);
        }
        let mut ending_logits = [0.0f32; V2_ENDING_CLASSES];
        linear_into(
            self.p("ftt.aux.ending_fc2.weight"),
            Some(self.p("ftt.aux.ending_fc2.bias")),
            &aux_h,
            &mut ending_logits,
        );
        let mut ending_probs = ending_logits;
        softmax_inplace(&mut ending_probs);

        // 4. Optional Independent 6-Layer $S_3$-Equivariant Whole-Table Uniform-Legal-Mean Dueling `Q_oracle`
        let oracle_q = if cfg.has_oracle_critic {
            match (ora_obs, ora_ctx) {
                (Some(ora), Some(ctx)) => Some(Box::new(
                    self.v2_forward_q_oracle(obs, cond6, ora, ctx, legal_mask),
                )),
                _ => None,
            }
        } else {
            None
        };

        (
            V2InferenceOutput {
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
            },
            V2CpuReadoutExtras {
                pub_s_centered4,
                wait_logits,
                own_logits,
                danger_logits,
                ending_logits,
            },
        )
    }

    #[allow(clippy::needless_range_loop)]
    fn v2_forward_q_oracle(
        &self,
        obs: &V2EntityObs,
        cond6: &[f32; 6],
        ora: &V2OracleObs,
        mut ora_ctx: OracleTemporalCtx<'_, '_>,
        legal_mask: V2LegalMask,
    ) -> V2OracleQOutput {
        let cfg = &self.weights.config;
        let cd = cfg.cond_dim;
        let od = cfg.oracle_dim;
        let oh = cfg.oracle_heads;
        let ohd = cfg.oracle_head_dim();
        let ot_heads = cfg.oracle_temporal_heads;
        let okv = cfg.oracle_temporal_kv_heads.max(1);
        let ot_q = cfg.oracle_temporal_q_dim();
        let ot_kv = cfg.oracle_temporal_kv_dim();
        let gqa_group = (ot_heads / okv).max(1);
        let offn = cfg.oracle_ffn_dim;
        let eps = cfg.rms_eps;
        let ot_scale = 1.0 / (ohd as f32).sqrt();
        let p_cnt = cfg.active_players();

        match &mut ora_ctx {
            OracleTemporalCtx::Ring { ring, pos, .. } => {
                assert_eq!(
                    ring.ora_total_steps, *pos,
                    "V2RingHistory Q_oracle steps ({}) desynchronized from Actor steps ({})",
                    ring.ora_total_steps, *pos
                );
                ring.ensure_ora_cache();
            }
            OracleTemporalCtx::Probe {
                probe, cur_delta, ..
            } => {
                assert_eq!(
                    probe.parent.ora_total_steps, probe.parent.total_steps,
                    "V2RingProbe parent Q_oracle steps ({}) desynchronized from Actor steps ({})",
                    probe.parent.ora_total_steps, probe.parent.total_steps
                );
                assert_eq!(
                    probe.ora_delta_steps, *cur_delta,
                    "V2RingProbe Q_oracle delta steps ({}) desynchronized from Actor delta steps ({})",
                    probe.ora_delta_steps, *cur_delta
                );
                let ora_stride = probe.ora_frame_stride();
                probe
                    .overlay_ora_k
                    .resize((*cur_delta + 1) * ora_stride, 0.0);
                probe
                    .overlay_ora_v
                    .resize((*cur_delta + 1) * ora_stride, 0.0);
            }
        }

        let ora_e_cond = self.v2_compute_ora_e_cond_6(cond6);
        let mut z = vec![0.0f32; V2_NUM_ENTITIES * od];
        self.v2_embed_q_oracle_single_frame(obs, ora, &mut z);

        let mut ora_gb = vec![0.0f32; 6 * od];
        let mut u_ora = vec![0.0f32; V2_NUM_ENTITIES * od];
        let mut ot_qkv = vec![0.0f32; V2_NUM_ENTITIES * (ot_q + 2 * ot_kv)];
        let mut q_rot = vec![0.0f32; ohd];
        let mut k_cur = vec![0.0f32; okv * ohd];
        let zero_hd = vec![0.0f32; ohd];
        let mut ot_ctx = vec![0.0f32; V2_NUM_ENTITIES * ot_q];
        let mut ot_proj = vec![0.0f32; V2_NUM_ENTITIES * od];

        for ol in 0..cfg.oracle_layers {
            let pfx = format!("ftt.q_oracle.blocks.{ol}");
            linear_into(
                self.p(&format!("{pfx}.cond_gb.weight")),
                None,
                &ora_e_cond,
                &mut ora_gb,
            );

            // 1. Spatial MHA (`8 x 64`, AdaRMSNorm(Δw))
            self.v2_spatial_mha_39_inplace(
                &mut z,
                od,
                oh,
                ohd,
                self.p(&format!("{pfx}.spatial.norm.weight")),
                Some(&ora_gb[0..od]),
                Some(&ora_gb[od..2 * od]),
                self.p(&format!("{pfx}.spatial.qkv.weight")),
                self.p(&format!("{pfx}.spatial.q_norm.weight")),
                self.p(&format!("{pfx}.spatial.k_norm.weight")),
                self.p(&format!("{pfx}.spatial.rel_bias")),
                self.p(&format!("{pfx}.spatial.output.weight")),
                eps,
            );

            // 2. Causal Sliding-Window Temporal GQA (`Q = 6 x 64, KV = 2 x 64, W = 128`, AdaRMSNorm(Δw))
            let otn_w = self.p(&format!("{pfx}.temporal.norm.weight"));
            for k in 0..V2_NUM_ENTITIES {
                rmsnorm_into(
                    &z[k * od..(k + 1) * od],
                    otn_w,
                    Some(&ora_gb[2 * od..3 * od]),
                    Some(&ora_gb[3 * od..4 * od]),
                    eps,
                    &mut u_ora[k * od..(k + 1) * od],
                );
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.qkv.weight")),
                None,
                &u_ora,
                V2_NUM_ENTITIES,
                od,
                ot_q + 2 * ot_kv,
                &mut ot_qkv,
            );
            let otqn_w = self.p(&format!("{pfx}.temporal.q_norm.weight"));
            let otkn_w = self.p(&format!("{pfx}.temporal.k_norm.weight"));

            ot_ctx.fill(0.0);
            match &mut ora_ctx {
                OracleTemporalCtx::Ring { ring, pos, commit } => {
                    let pos = *pos;
                    let commit = *commit;
                    let start_pos = (pos + 1).saturating_sub(ring.window);
                    let hist_len = pos + 1 - start_pos;
                    let write_slot = pos % ring.window;
                    let mut scores = vec![0.0f32; hist_len];

                    for ent in 0..V2_NUM_ENTITIES {
                        let row = &ot_qkv[ent * (ot_q + 2 * ot_kv)..(ent + 1) * (ot_q + 2 * ot_kv)];
                        let v_row = &row[ot_q + ot_kv..ot_q + 2 * ot_kv];
                        for hkv in 0..okv {
                            let ks = &row[ot_q + hkv * ohd..ot_q + (hkv + 1) * ohd];
                            let kd = &mut k_cur[hkv * ohd..(hkv + 1) * ohd];
                            rmsnorm_into(ks, otkn_w, None, None, eps, kd);
                            apply_rope_inplace(kd, pos, cfg.rope_base);
                            if commit {
                                let off = ring.ora_slot_offset(ol, ent, hkv, write_slot);
                                ring.ora_k_cache[off..off + ohd].copy_from_slice(kd);
                                ring.ora_v_cache[off..off + ohd]
                                    .copy_from_slice(&v_row[hkv * ohd..(hkv + 1) * ohd]);
                            }
                        }

                        for hq in 0..ot_heads {
                            let hkv = hq / gqa_group;
                            let qs = &row[hq * ohd..(hq + 1) * ohd];
                            rmsnorm_into(qs, otqn_w, None, None, eps, &mut q_rot);
                            apply_rope_inplace(&mut q_rot, pos, cfg.rope_base);

                            for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                                let kj = if s_pos == pos && !commit {
                                    &k_cur[hkv * ohd..(hkv + 1) * ohd]
                                } else {
                                    let off =
                                        ring.ora_slot_offset(ol, ent, hkv, s_pos % ring.window);
                                    &ring.ora_k_cache[off..off + ohd]
                                };
                                scores[idx_s] = dot_f32(&q_rot, kj) * ot_scale;
                            }
                            softmax_inplace(&mut scores);

                            let out_h =
                                &mut ot_ctx[ent * ot_q + hq * ohd..ent * ot_q + (hq + 1) * ohd];
                            for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                                let w = scores[idx_s];
                                let vj = if s_pos == pos && !commit {
                                    &v_row[hkv * ohd..(hkv + 1) * ohd]
                                } else {
                                    let off =
                                        ring.ora_slot_offset(ol, ent, hkv, s_pos % ring.window);
                                    &ring.ora_v_cache[off..off + ohd]
                                };
                                for c in 0..ohd {
                                    out_h[c] += w * vj[c];
                                }
                            }
                        }
                    }
                }
                OracleTemporalCtx::Probe {
                    probe,
                    pos,
                    cur_delta,
                } => {
                    let pos = *pos;
                    let cur_delta = *cur_delta;
                    let parent_steps = probe.parent.total_steps;
                    let window = probe.parent.window;
                    let start_pos = (pos + 1).saturating_sub(window);
                    let hist_len = pos + 1 - start_pos;
                    let mut scores = vec![0.0f32; hist_len];

                    for ent in 0..V2_NUM_ENTITIES {
                        let row = &ot_qkv[ent * (ot_q + 2 * ot_kv)..(ent + 1) * (ot_q + 2 * ot_kv)];
                        let v_row = &row[ot_q + ot_kv..ot_q + 2 * ot_kv];
                        for hkv in 0..okv {
                            let ks = &row[ot_q + hkv * ohd..ot_q + (hkv + 1) * ohd];
                            let kd = &mut k_cur[hkv * ohd..(hkv + 1) * ohd];
                            rmsnorm_into(ks, otkn_w, None, None, eps, kd);
                            apply_rope_inplace(kd, pos, cfg.rope_base);
                            let ov_off = probe.ora_overlay_offset(cur_delta, ol, ent, hkv);
                            probe.overlay_ora_k[ov_off..ov_off + ohd].copy_from_slice(kd);
                            probe.overlay_ora_v[ov_off..ov_off + ohd]
                                .copy_from_slice(&v_row[hkv * ohd..(hkv + 1) * ohd]);
                        }

                        for hq in 0..ot_heads {
                            let hkv = hq / gqa_group;
                            let qs = &row[hq * ohd..(hq + 1) * ohd];
                            rmsnorm_into(qs, otqn_w, None, None, eps, &mut q_rot);
                            apply_rope_inplace(&mut q_rot, pos, cfg.rope_base);

                            for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                                let kj = if s_pos < parent_steps {
                                    if probe.parent.ora_k_cache.is_empty() {
                                        &zero_hd[..]
                                    } else {
                                        let off = probe.parent.ora_slot_offset(
                                            ol,
                                            ent,
                                            hkv,
                                            s_pos % window,
                                        );
                                        &probe.parent.ora_k_cache[off..off + ohd]
                                    }
                                } else {
                                    let ov_off = probe.ora_overlay_offset(
                                        s_pos - parent_steps,
                                        ol,
                                        ent,
                                        hkv,
                                    );
                                    &probe.overlay_ora_k[ov_off..ov_off + ohd]
                                };
                                scores[idx_s] = dot_f32(&q_rot, kj) * ot_scale;
                            }
                            softmax_inplace(&mut scores);

                            let out_h =
                                &mut ot_ctx[ent * ot_q + hq * ohd..ent * ot_q + (hq + 1) * ohd];
                            for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                                let w = scores[idx_s];
                                let vj = if s_pos < parent_steps {
                                    if probe.parent.ora_v_cache.is_empty() {
                                        &zero_hd[..]
                                    } else {
                                        let off = probe.parent.ora_slot_offset(
                                            ol,
                                            ent,
                                            hkv,
                                            s_pos % window,
                                        );
                                        &probe.parent.ora_v_cache[off..off + ohd]
                                    }
                                } else {
                                    let ov_off = probe.ora_overlay_offset(
                                        s_pos - parent_steps,
                                        ol,
                                        ent,
                                        hkv,
                                    );
                                    &probe.overlay_ora_v[ov_off..ov_off + ohd]
                                };
                                for c in 0..ohd {
                                    out_h[c] += w * vj[c];
                                }
                            }
                        }
                    }
                }
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.output.weight")),
                None,
                &ot_ctx,
                V2_NUM_ENTITIES,
                ot_q,
                od,
                &mut ot_proj,
            );
            for idx in 0..(V2_NUM_ENTITIES * od) {
                z[idx] += ot_proj[idx];
            }

            // 3. ReLU^2 FFN (`512 -> 1536 -> 512`, AdaRMSNorm(Δw))
            self.v2_relu2_ffn_39_inplace(
                &mut z,
                od,
                offn,
                self.p(&format!("{pfx}.ffn.norm.weight")),
                Some(&ora_gb[4 * od..5 * od]),
                Some(&ora_gb[5 * od..6 * od]),
                self.p(&format!("{pfx}.ffn.up.weight")),
                self.p(&format!("{pfx}.ffn.down.weight")),
                eps,
            );
        }

        let mut ora_out_gb = vec![0.0f32; 2 * od];
        linear_into(
            self.p("ftt.q_oracle.out_cond_gb.weight"),
            None,
            &ora_e_cond,
            &mut ora_out_gb,
        );
        let mut z_out = vec![0.0f32; V2_NUM_ENTITIES * od];
        let out_nw = self.p("ftt.q_oracle.out_norm.weight");
        for k in 0..V2_NUM_ENTITIES {
            rmsnorm_into(
                &z[k * od..(k + 1) * od],
                out_nw,
                Some(&ora_out_gb[0..od]),
                Some(&ora_out_gb[od..2 * od]),
                eps,
                &mut z_out[k * od..(k + 1) * od],
            );
        }

        // 4-seat state value `v_base [4_rel][5]`
        let vw1 = self.p("ftt.q_oracle.v_fc1.weight");
        let vb1 = self.p("ftt.q_oracle.v_fc1.bias");
        let vw2 = self.p("ftt.q_oracle.v_fc2.weight");
        let vb2 = self.p("ftt.q_oracle.v_fc2.bias");
        let mut v_in = vec![0.0f32; 2 * od + cd];
        v_in[od..2 * od].copy_from_slice(&z_out[38 * od..39 * od]);
        v_in[2 * od..2 * od + cd].copy_from_slice(&ora_e_cond);
        let mut v_h = vec![0.0f32; od];
        let mut v_base = [[0.0f32; 5]; 4];
        for rel in 0..4usize {
            v_in[0..od].copy_from_slice(&z_out[(34 + rel) * od..(35 + rel) * od]);
            linear_into(vw1, Some(vb1), &v_in, &mut v_h);
            for v in &mut v_h {
                *v = silu(*v);
            }
            linear_into(vw2, Some(vb2), &v_h, &mut v_base[rel]);
        }
        center_rel_v5(&mut v_base, p_cnt);

        // 4-seat action advantages `a_raw [684][4_rel][5]`
        let mut a_flat = vec![0.0f32; NUM_V2_ACTIONS * 20];
        linear_seq_into(
            self.p("ftt.q_oracle.a_tile.weight"),
            Some(self.p("ftt.q_oracle.a_tile.bias")),
            &z_out[0..34 * od],
            34,
            od,
            V2_TILE_FAMILIES * 20,
            &mut a_flat[0..V2_TILE_ACTIONS * 20],
        );
        linear_into(
            self.p("ftt.q_oracle.a_global.weight"),
            Some(self.p("ftt.q_oracle.a_global.bias")),
            &z_out[38 * od..39 * od],
            &mut a_flat[V2_TILE_ACTIONS * 20..NUM_V2_ACTIONS * 20],
        );

        let mut a_raw = [[[0.0f32; 5]; 4]; NUM_V2_ACTIONS];
        for a in 0..NUM_V2_ACTIONS {
            let base = a * 20;
            for rel in 0..4 {
                a_raw[a][rel].copy_from_slice(&a_flat[base + rel * 5..base + (rel + 1) * 5]);
            }
            center_rel_v5(&mut a_raw[a], p_cnt);
        }

        // Policy-independent Uniform-Legal-Mean Dueling (matches `libtorch_bridge.cpp`).
        let mut a_mean = [[0.0f32; 5]; 4];
        let mut legal_cnt = 0usize;
        for act in legal_mask.iter() {
            let a = act.index();
            legal_cnt += 1;
            for rel in 0..4 {
                for c in 0..5 {
                    a_mean[rel][c] += a_raw[a][rel][c];
                }
            }
        }
        let inv_cnt = 1.0 / (legal_cnt.max(1) as f32);
        for rel in 0..4 {
            for c in 0..5 {
                a_mean[rel][c] *= inv_cnt;
            }
        }
        let mut q_actions = [v_base; NUM_V2_ACTIONS];
        for act in legal_mask.iter() {
            let a = act.index();
            for rel in 0..4 {
                for c in 0..5 {
                    q_actions[a][rel][c] = v_base[rel][c] + (a_raw[a][rel][c] - a_mean[rel][c]);
                }
            }
        }

        V2OracleQOutput { v_base, q_actions }
    }

    /// Incremental `T = 1` forward pass on `V2RingHistory` (`commit = true` advances `ring`;
    /// `commit = false` performs a non-mutating 1-step peek).
    #[allow(clippy::needless_range_loop)]
    pub fn v2_forward_with_ring(
        &self,
        ring: &mut V2RingHistory,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
        commit: bool,
    ) -> V2InferenceOutput {
        let c6 = cond.cond_in6(self.weights.config.active_players() as u8);
        self.v2_forward_with_ring_cond6_ext(ring, obs, ora_obs, legal_mask, &c6, Some(cond), commit)
            .0
    }

    #[doc(hidden)]
    pub fn v2_forward_with_ring_and_pub_s4(
        &self,
        ring: &mut V2RingHistory,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
        commit: bool,
    ) -> (V2InferenceOutput, [f32; 4]) {
        let c6 = cond.cond_in6(self.weights.config.active_players() as u8);
        let (out, ext) = self.v2_forward_with_ring_cond6_ext(
            ring,
            obs,
            ora_obs,
            legal_mask,
            &c6,
            Some(cond),
            commit,
        );
        (out, ext.pub_s_centered4)
    }

    #[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
    pub(crate) fn v2_forward_with_ring_cond6_ext(
        &self,
        ring: &mut V2RingHistory,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond6: &[f32; 6],
        cond_opt: Option<V2RewardCond>,
        commit: bool,
    ) -> (V2InferenceOutput, V2CpuReadoutExtras) {
        let cfg = &self.weights.config;
        assert_eq!(cfg.generation, ModelGeneration::V2);
        let d = cfg.d_model;
        let h_s = cfg.num_heads;
        let hd_s = cfg.head_dim();
        let ffn = cfg.ffn_dim;
        let h_q = cfg.ftt_temporal_heads;
        let h_kv = cfg.ftt_temporal_kv_heads;
        let t_hd = cfg.temporal_head_dim();
        let t_q = cfg.temporal_q_dim();
        let t_kv = cfg.temporal_kv_dim();
        let gqa_group = h_q / h_kv;
        let eps = cfg.rms_eps;
        let pos = ring.total_steps;
        let start_pos = (pos + 1).saturating_sub(ring.window);
        let hist_len = pos + 1 - start_pos;
        let write_slot = pos % ring.window;

        let e_cond = self.v2_compute_e_cond_6(cond6);
        let critic_e_cond = self.v2_compute_critic_e_cond_6(cond6);
        let mut seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        self.v2_embed_single_frame(obs, &mut seq);

        let mut gb = vec![0.0f32; 12 * d];
        let mut u_seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        let mut t_qkv = vec![0.0f32; V2_NUM_ENTITIES * (t_q + 2 * t_kv)];
        let mut q_rot = vec![0.0f32; t_hd];
        let mut k_cur = vec![0.0f32; h_kv * t_hd];
        let mut t_ctx = vec![0.0f32; V2_NUM_ENTITIES * t_q];
        let mut t_proj = vec![0.0f32; V2_NUM_ENTITIES * d];
        let mut scores = vec![0.0f32; hist_len];
        let t_scale = 1.0 / (t_hd as f32).sqrt();

        for l in 0..cfg.num_layers {
            let pfx = format!("ftt.blocks.{l}");
            linear_into(
                self.p(&format!("{pfx}.cond_gb.weight")),
                None,
                &e_cond,
                &mut gb,
            );

            // 1. pre_spatial
            self.v2_spatial_mha_39_inplace(
                &mut seq,
                d,
                h_s,
                hd_s,
                self.p(&format!("{pfx}.pre_spatial.norm.weight")),
                Some(&gb[0..d]),
                Some(&gb[d..2 * d]),
                self.p(&format!("{pfx}.pre_spatial.qkv.weight")),
                self.p(&format!("{pfx}.pre_spatial.q_norm.weight")),
                self.p(&format!("{pfx}.pre_spatial.k_norm.weight")),
                self.p(&format!("{pfx}.pre_spatial.rel_bias")),
                self.p(&format!("{pfx}.pre_spatial.output.weight")),
                eps,
            );

            // 2. pre_ffn
            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.pre_ffn.norm.weight")),
                Some(&gb[2 * d..3 * d]),
                Some(&gb[3 * d..4 * d]),
                self.p(&format!("{pfx}.pre_ffn.up.weight")),
                self.p(&format!("{pfx}.pre_ffn.down.weight")),
                eps,
            );

            // 3. temporal GQA (`W = 128`)
            let tn_w = self.p(&format!("{pfx}.temporal.norm.weight"));
            for k in 0..V2_NUM_ENTITIES {
                rmsnorm_into(
                    &seq[k * d..(k + 1) * d],
                    tn_w,
                    Some(&gb[4 * d..5 * d]),
                    Some(&gb[5 * d..6 * d]),
                    eps,
                    &mut u_seq[k * d..(k + 1) * d],
                );
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.qkv.weight")),
                None,
                &u_seq,
                V2_NUM_ENTITIES,
                d,
                t_q + 2 * t_kv,
                &mut t_qkv,
            );
            let tqn_w = self.p(&format!("{pfx}.temporal.q_norm.weight"));
            let tkn_w = self.p(&format!("{pfx}.temporal.k_norm.weight"));

            t_ctx.fill(0.0);
            for ent in 0..V2_NUM_ENTITIES {
                let row = &t_qkv[ent * (t_q + 2 * t_kv)..(ent + 1) * (t_q + 2 * t_kv)];
                let v_row = &row[t_q + t_kv..t_q + 2 * t_kv];
                for hkv in 0..h_kv {
                    let ks = &row[t_q + hkv * t_hd..t_q + (hkv + 1) * t_hd];
                    let kd = &mut k_cur[hkv * t_hd..(hkv + 1) * t_hd];
                    rmsnorm_into(ks, tkn_w, None, None, eps, kd);
                    apply_rope_inplace(kd, pos, cfg.rope_base);
                    if commit {
                        let off = ring.slot_offset(l, ent, hkv, write_slot);
                        ring.k_cache[off..off + t_hd].copy_from_slice(kd);
                        ring.v_cache[off..off + t_hd]
                            .copy_from_slice(&v_row[hkv * t_hd..(hkv + 1) * t_hd]);
                    }
                }

                for hq in 0..h_q {
                    let hkv = hq / gqa_group;
                    let qs = &row[hq * t_hd..(hq + 1) * t_hd];
                    rmsnorm_into(qs, tqn_w, None, None, eps, &mut q_rot);
                    apply_rope_inplace(&mut q_rot, pos, cfg.rope_base);

                    for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                        let kj = if s_pos == pos && !commit {
                            &k_cur[hkv * t_hd..(hkv + 1) * t_hd]
                        } else {
                            let off = ring.slot_offset(l, ent, hkv, s_pos % ring.window);
                            &ring.k_cache[off..off + t_hd]
                        };
                        scores[idx_s] = dot_f32(&q_rot, kj) * t_scale;
                    }
                    softmax_inplace(&mut scores);

                    let out_h = &mut t_ctx[ent * t_q + hq * t_hd..ent * t_q + (hq + 1) * t_hd];
                    for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                        let w = scores[idx_s];
                        let vj = if s_pos == pos && !commit {
                            &v_row[hkv * t_hd..(hkv + 1) * t_hd]
                        } else {
                            let off = ring.slot_offset(l, ent, hkv, s_pos % ring.window);
                            &ring.v_cache[off..off + t_hd]
                        };
                        for c in 0..t_hd {
                            out_h[c] += w * vj[c];
                        }
                    }
                }
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.output.weight")),
                None,
                &t_ctx,
                V2_NUM_ENTITIES,
                t_q,
                d,
                &mut t_proj,
            );
            for idx in 0..(V2_NUM_ENTITIES * d) {
                seq[idx] += t_proj[idx];
            }

            // 4. mid_ffn
            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.mid_ffn.norm.weight")),
                Some(&gb[6 * d..7 * d]),
                Some(&gb[7 * d..8 * d]),
                self.p(&format!("{pfx}.mid_ffn.up.weight")),
                self.p(&format!("{pfx}.mid_ffn.down.weight")),
                eps,
            );

            // 5. post_spatial
            self.v2_spatial_mha_39_inplace(
                &mut seq,
                d,
                h_s,
                hd_s,
                self.p(&format!("{pfx}.post_spatial.norm.weight")),
                Some(&gb[8 * d..9 * d]),
                Some(&gb[9 * d..10 * d]),
                self.p(&format!("{pfx}.post_spatial.qkv.weight")),
                self.p(&format!("{pfx}.post_spatial.q_norm.weight")),
                self.p(&format!("{pfx}.post_spatial.k_norm.weight")),
                self.p(&format!("{pfx}.post_spatial.rel_bias")),
                self.p(&format!("{pfx}.post_spatial.output.weight")),
                eps,
            );

            // 6. post_ffn
            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.post_ffn.norm.weight")),
                Some(&gb[10 * d..11 * d]),
                Some(&gb[11 * d..12 * d]),
                self.p(&format!("{pfx}.post_ffn.up.weight")),
                self.p(&format!("{pfx}.post_ffn.down.weight")),
                eps,
            );
        }

        let eval_ora = cfg.has_oracle_critic && ora_obs.is_some();
        let out = self.v2_readout_heads(
            obs,
            &seq,
            &e_cond,
            &critic_e_cond,
            cond6,
            cond_opt,
            ora_obs,
            Some(OracleTemporalCtx::Ring { ring, pos, commit }),
            legal_mask,
        );
        if commit {
            ring.total_steps += 1;
            if eval_ora {
                ring.ora_total_steps += 1;
            }
        }
        out
    }

    /// Speculative `T = 1` step on a zero-copy [`V2RingProbe`] overlay (appends onto `probe` without
    /// touching or cloning the read-only parent `V2RingHistory`).
    #[allow(clippy::needless_range_loop)]
    pub fn v2_probe_with_ring<'a>(
        &self,
        probe: &mut V2RingProbe<'a>,
        obs: &V2EntityObs,
        ora_obs: Option<&V2OracleObs>,
        legal_mask: V2LegalMask,
        cond: V2RewardCond,
    ) -> V2InferenceOutput {
        let cfg = &self.weights.config;
        assert_eq!(cfg.generation, ModelGeneration::V2);
        let d = cfg.d_model;
        let h_s = cfg.num_heads;
        let hd_s = cfg.head_dim();
        let ffn = cfg.ffn_dim;
        let h_q = cfg.ftt_temporal_heads;
        let h_kv = cfg.ftt_temporal_kv_heads;
        let t_hd = cfg.temporal_head_dim();
        let t_q = cfg.temporal_q_dim();
        let t_kv = cfg.temporal_kv_dim();
        let gqa_group = h_q / h_kv;
        let eps = cfg.rms_eps;

        let parent_steps = probe.parent.total_steps;
        let cur_delta = probe.delta_steps;
        let pos = parent_steps + cur_delta;
        let window = probe.parent.window;
        let start_pos = (pos + 1).saturating_sub(window);
        let hist_len = pos + 1 - start_pos;

        let f_stride = probe.frame_stride();
        probe.overlay_k.resize((cur_delta + 1) * f_stride, 0.0);
        probe.overlay_v.resize((cur_delta + 1) * f_stride, 0.0);

        let cond6 = cond.cond_in6(cfg.active_players() as u8);
        let e_cond = self.v2_compute_e_cond_6(&cond6);
        let critic_e_cond = self.v2_compute_critic_e_cond_6(&cond6);
        let mut seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        self.v2_embed_single_frame(obs, &mut seq);

        let mut gb = vec![0.0f32; 12 * d];
        let mut u_seq = vec![0.0f32; V2_NUM_ENTITIES * d];
        let mut t_qkv = vec![0.0f32; V2_NUM_ENTITIES * (t_q + 2 * t_kv)];
        let mut q_rot = vec![0.0f32; t_hd];
        let mut k_rot = vec![0.0f32; t_hd];
        let mut t_ctx = vec![0.0f32; V2_NUM_ENTITIES * t_q];
        let mut t_proj = vec![0.0f32; V2_NUM_ENTITIES * d];
        let mut scores = vec![0.0f32; hist_len];
        let t_scale = 1.0 / (t_hd as f32).sqrt();

        for l in 0..cfg.num_layers {
            let pfx = format!("ftt.blocks.{l}");
            linear_into(
                self.p(&format!("{pfx}.cond_gb.weight")),
                None,
                &e_cond,
                &mut gb,
            );

            self.v2_spatial_mha_39_inplace(
                &mut seq,
                d,
                h_s,
                hd_s,
                self.p(&format!("{pfx}.pre_spatial.norm.weight")),
                Some(&gb[0..d]),
                Some(&gb[d..2 * d]),
                self.p(&format!("{pfx}.pre_spatial.qkv.weight")),
                self.p(&format!("{pfx}.pre_spatial.q_norm.weight")),
                self.p(&format!("{pfx}.pre_spatial.k_norm.weight")),
                self.p(&format!("{pfx}.pre_spatial.rel_bias")),
                self.p(&format!("{pfx}.pre_spatial.output.weight")),
                eps,
            );

            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.pre_ffn.norm.weight")),
                Some(&gb[2 * d..3 * d]),
                Some(&gb[3 * d..4 * d]),
                self.p(&format!("{pfx}.pre_ffn.up.weight")),
                self.p(&format!("{pfx}.pre_ffn.down.weight")),
                eps,
            );

            let tn_w = self.p(&format!("{pfx}.temporal.norm.weight"));
            for k in 0..V2_NUM_ENTITIES {
                rmsnorm_into(
                    &seq[k * d..(k + 1) * d],
                    tn_w,
                    Some(&gb[4 * d..5 * d]),
                    Some(&gb[5 * d..6 * d]),
                    eps,
                    &mut u_seq[k * d..(k + 1) * d],
                );
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.qkv.weight")),
                None,
                &u_seq,
                V2_NUM_ENTITIES,
                d,
                t_q + 2 * t_kv,
                &mut t_qkv,
            );
            let tqn_w = self.p(&format!("{pfx}.temporal.q_norm.weight"));
            let tkn_w = self.p(&format!("{pfx}.temporal.k_norm.weight"));

            t_ctx.fill(0.0);
            for ent in 0..V2_NUM_ENTITIES {
                let row = &t_qkv[ent * (t_q + 2 * t_kv)..(ent + 1) * (t_q + 2 * t_kv)];
                let v_row = &row[t_q + t_kv..t_q + 2 * t_kv];
                for hkv in 0..h_kv {
                    let ks = &row[t_q + hkv * t_hd..t_q + (hkv + 1) * t_hd];
                    rmsnorm_into(ks, tkn_w, None, None, eps, &mut k_rot);
                    apply_rope_inplace(&mut k_rot, pos, cfg.rope_base);
                    let ov_off = probe.overlay_offset(cur_delta, l, ent, hkv);
                    probe.overlay_k[ov_off..ov_off + t_hd].copy_from_slice(&k_rot);
                    probe.overlay_v[ov_off..ov_off + t_hd]
                        .copy_from_slice(&v_row[hkv * t_hd..(hkv + 1) * t_hd]);
                }

                for hq in 0..h_q {
                    let hkv = hq / gqa_group;
                    let qs = &row[hq * t_hd..(hq + 1) * t_hd];
                    rmsnorm_into(qs, tqn_w, None, None, eps, &mut q_rot);
                    apply_rope_inplace(&mut q_rot, pos, cfg.rope_base);

                    for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                        let kj = if s_pos < parent_steps {
                            let off = probe.parent.slot_offset(l, ent, hkv, s_pos % window);
                            &probe.parent.k_cache[off..off + t_hd]
                        } else {
                            let ov_off = probe.overlay_offset(s_pos - parent_steps, l, ent, hkv);
                            &probe.overlay_k[ov_off..ov_off + t_hd]
                        };
                        scores[idx_s] = dot_f32(&q_rot, kj) * t_scale;
                    }
                    softmax_inplace(&mut scores);

                    let out_h = &mut t_ctx[ent * t_q + hq * t_hd..ent * t_q + (hq + 1) * t_hd];
                    for (idx_s, s_pos) in (start_pos..=pos).enumerate() {
                        let w = scores[idx_s];
                        let vj = if s_pos < parent_steps {
                            let off = probe.parent.slot_offset(l, ent, hkv, s_pos % window);
                            &probe.parent.v_cache[off..off + t_hd]
                        } else {
                            let ov_off = probe.overlay_offset(s_pos - parent_steps, l, ent, hkv);
                            &probe.overlay_v[ov_off..ov_off + t_hd]
                        };
                        for c in 0..t_hd {
                            out_h[c] += w * vj[c];
                        }
                    }
                }
            }
            linear_seq_into(
                self.p(&format!("{pfx}.temporal.output.weight")),
                None,
                &t_ctx,
                V2_NUM_ENTITIES,
                t_q,
                d,
                &mut t_proj,
            );
            for idx in 0..(V2_NUM_ENTITIES * d) {
                seq[idx] += t_proj[idx];
            }

            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.mid_ffn.norm.weight")),
                Some(&gb[6 * d..7 * d]),
                Some(&gb[7 * d..8 * d]),
                self.p(&format!("{pfx}.mid_ffn.up.weight")),
                self.p(&format!("{pfx}.mid_ffn.down.weight")),
                eps,
            );

            self.v2_spatial_mha_39_inplace(
                &mut seq,
                d,
                h_s,
                hd_s,
                self.p(&format!("{pfx}.post_spatial.norm.weight")),
                Some(&gb[8 * d..9 * d]),
                Some(&gb[9 * d..10 * d]),
                self.p(&format!("{pfx}.post_spatial.qkv.weight")),
                self.p(&format!("{pfx}.post_spatial.q_norm.weight")),
                self.p(&format!("{pfx}.post_spatial.k_norm.weight")),
                self.p(&format!("{pfx}.post_spatial.rel_bias")),
                self.p(&format!("{pfx}.post_spatial.output.weight")),
                eps,
            );

            self.v2_relu2_ffn_39_inplace(
                &mut seq,
                d,
                ffn,
                self.p(&format!("{pfx}.post_ffn.norm.weight")),
                Some(&gb[10 * d..11 * d]),
                Some(&gb[11 * d..12 * d]),
                self.p(&format!("{pfx}.post_ffn.up.weight")),
                self.p(&format!("{pfx}.post_ffn.down.weight")),
                eps,
            );
        }

        let eval_ora = cfg.has_oracle_critic && ora_obs.is_some();
        let (out, _) = self.v2_readout_heads(
            obs,
            &seq,
            &e_cond,
            &critic_e_cond,
            &cond6,
            Some(cond),
            ora_obs,
            Some(OracleTemporalCtx::Probe {
                probe,
                pos,
                cur_delta,
            }),
            legal_mask,
        );
        probe.delta_steps += 1;
        if eval_ora {
            probe.ora_delta_steps += 1;
        }
        out
    }

    /// Whole-kyoku causal sequence forward pass (`[T, K=39]`) producing identical outputs to `T`
    /// sequential calls to [`Self::v2_forward_with_ring`].
    pub fn v2_forward_sequence(
        &self,
        frames: &[V2EntityObs],
        ora_seq: Option<&[V2OracleObs]>,
        legal_masks: &[V2LegalMask],
        cond: V2RewardCond,
    ) -> Vec<V2InferenceOutput> {
        assert_eq!(frames.len(), legal_masks.len());
        if let Some(os) = ora_seq {
            assert_eq!(os.len(), frames.len());
        }
        let mut ring = V2RingHistory::new(&self.weights.config);
        let mut outs = Vec::with_capacity(frames.len());
        for t in 0..frames.len() {
            let out = self.v2_forward_with_ring(
                &mut ring,
                &frames[t],
                ora_seq.map(|s| &s[t]),
                legal_masks[t],
                cond,
                true,
            );
            outs.push(out);
        }
        outs
    }

    pub(crate) fn v2_ensure_pool_len(&mut self, min_len: usize) {
        if self.v2_ring_pool.len() < min_len {
            let cfg = self.weights.config.clone();
            self.v2_ring_pool
                .resize_with(min_len, || V2RingHistory::new(&cfg));
        }
    }

    pub fn v2_pool_init(&mut self, max_slots: usize) {
        self.v2_reserved_user_slots = self.v2_reserved_user_slots.max(max_slots as u32);
        let r = self.v2_reserved_user_slots;
        self.v2_ephemeral_cursor = self.v2_ephemeral_cursor.max(r);
        self.v2_ephemeral_free.retain_mut(|(base, cap)| {
            let end = *base + *cap;
            if end <= r {
                false
            } else if *base < r {
                *base = r;
                *cap = end - r;
                true
            } else {
                true
            }
        });
        self.v2_ensure_pool_len(max_slots);
    }

    pub fn v2_pool_clear(&mut self) {
        self.v2_ring_pool.clear();
        self.v2_ring_pool.shrink_to_fit();
        self.v2_reserved_user_slots = 0;
        self.v2_ephemeral_cursor = 0;
        self.v2_ephemeral_free.clear();
    }

    pub(crate) fn v2_alloc_ephemeral_slots(&mut self, count: u32) -> u32 {
        if let Some(pos) = self.v2_ephemeral_free.iter().position(|&(_, c)| c >= count) {
            let (base, cap) = self.v2_ephemeral_free.swap_remove(pos);
            if cap > count {
                self.v2_ephemeral_free.push((base + count, cap - count));
            }
            self.v2_ensure_pool_len((base + count) as usize);
            return base;
        }
        let base = self.v2_ephemeral_cursor.max(self.v2_reserved_user_slots);
        self.v2_ephemeral_cursor = base + count;
        self.v2_ensure_pool_len((base + count) as usize);
        base
    }

    pub(crate) fn v2_free_ephemeral_slots(&mut self, base: u32, count: u32) {
        if count > 0 {
            self.v2_ephemeral_free.push((base, count));
        }
    }

    pub fn v2_pool_reset_slots(&mut self, slot_ids: &[u32]) {
        for &sid in slot_ids {
            let s = sid as usize;
            if s < self.v2_ring_pool.len() {
                self.v2_ring_pool[s].reset();
            }
        }
    }

    pub fn v2_pool_clone_slots(&mut self, src_slots: &[u32], dst_slots: &[u32]) {
        assert_eq!(src_slots.len(), dst_slots.len());
        let max_dst = dst_slots.iter().copied().max().unwrap_or(0) as usize;
        if !dst_slots.is_empty() {
            self.v2_ensure_pool_len(max_dst + 1);
        }
        for (&src, &dst) in src_slots.iter().zip(dst_slots.iter()) {
            let s = src as usize;
            let d = dst as usize;
            if s != d && s < self.v2_ring_pool.len() && d < self.v2_ring_pool.len() {
                let cloned = self.v2_ring_pool[s].clone();
                self.v2_ring_pool[d] = cloned;
            }
        }
    }

    pub fn v2_pool_import_slot(&mut self, slot_id: u32, ring: &V2RingHistory) {
        let sid = slot_id as usize;
        self.v2_ensure_pool_len(sid + 1);
        self.v2_ring_pool[sid] = ring.clone();
    }

    pub fn v2_pool_export_slot(&mut self, slot_id: u32, include_ora: bool) -> V2RingHistory {
        let sid = slot_id as usize;
        self.v2_ensure_pool_len(sid + 1);
        let mut ring = self.v2_ring_pool[sid].clone();
        if !include_ora {
            ring.ora_k_cache.clear();
            ring.ora_v_cache.clear();
            ring.ora_total_steps = 0;
        }
        ring
    }

    pub fn v2_pool_forward_batch(
        &mut self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        ora_obs: Option<&[V2OracleObs]>,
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
        if let Some(os) = ora_obs {
            assert_eq!(b, os.len());
        }
        let max_sid = slot_ids.iter().copied().max().unwrap_or(0) as usize;
        self.v2_ensure_pool_len(max_sid + 1);

        if !commit || b <= 2 {
            let mut outs = Vec::with_capacity(b);
            for i in 0..b {
                let sid = slot_ids[i] as usize;
                let mut ring_tmp = if commit {
                    std::mem::replace(
                        &mut self.v2_ring_pool[sid],
                        V2RingHistory::empty_placeholder(),
                    )
                } else {
                    self.v2_ring_pool[sid].clone()
                };
                let out = self.v2_forward_with_ring(
                    &mut ring_tmp,
                    &frames[i],
                    ora_obs.map(|s| &s[i]),
                    legal_masks[i],
                    conds[i],
                    commit,
                );
                if commit {
                    self.v2_ring_pool[sid] = ring_tmp;
                }
                outs.push(out);
            }
            return outs;
        }

        let mut extracted: Vec<Option<V2RingHistory>> = Vec::with_capacity(b);
        let mut all_distinct = true;
        for &sid_u32 in slot_ids {
            let sid = sid_u32 as usize;
            if self.v2_ring_pool[sid].num_layers == 0 {
                all_distinct = false;
                break;
            }
            extracted.push(Some(std::mem::replace(
                &mut self.v2_ring_pool[sid],
                V2RingHistory::empty_placeholder(),
            )));
        }
        if !all_distinct {
            for (k, opt) in extracted.into_iter().enumerate() {
                if let Some(r) = opt {
                    self.v2_ring_pool[slot_ids[k] as usize] = r;
                }
            }
            let mut outs = Vec::with_capacity(b);
            for i in 0..b {
                let sid = slot_ids[i] as usize;
                let mut ring_tmp = self.v2_ring_pool[sid].clone();
                let out = self.v2_forward_with_ring(
                    &mut ring_tmp,
                    &frames[i],
                    ora_obs.map(|s| &s[i]),
                    legal_masks[i],
                    conds[i],
                    true,
                );
                self.v2_ring_pool[sid] = ring_tmp;
                outs.push(out);
            }
            return outs;
        }

        let engine_ref: &PureCpuEngine = self;
        let pairs: Vec<(V2RingHistory, V2InferenceOutput)> = extracted
            .into_par_iter()
            .enumerate()
            .map(|(i, opt)| {
                let mut ring = opt.expect("distinct ring");
                let out = engine_ref.v2_forward_with_ring(
                    &mut ring,
                    &frames[i],
                    ora_obs.map(|s| &s[i]),
                    legal_masks[i],
                    conds[i],
                    true,
                );
                (ring, out)
            })
            .collect();

        let mut outs = Vec::with_capacity(b);
        for (i, (ring, out)) in pairs.into_iter().enumerate() {
            self.v2_ring_pool[slot_ids[i] as usize] = ring;
            outs.push(out);
        }
        outs
    }

    pub fn v2_pool_forward_policy_only_batch(
        &mut self,
        slot_ids: &[u32],
        commit: bool,
        frames: &[V2EntityObs],
        legal_masks: &[V2LegalMask],
        conds: &[V2RewardCond],
    ) -> Vec<V2InferenceOutput> {
        let mut outs =
            self.v2_pool_forward_batch(slot_ids, commit, frames, None, legal_masks, conds);
        for o in &mut outs {
            o.v_dp = [0.0; 5];
            o.expected_utility = 0.0;
            o.opp_wait_probs = [[0.0; NUM_TILE_TOKENS]; 3];
            o.opp_owns_probs = [[0.0; NUM_TILE_TOKENS]; 3];
            o.opp_danger_probs = [[0.0; NUM_TILE_TOKENS]; 3];
            o.ending_probs = [0.0; V2_ENDING_CLASSES];
            o.oracle_q = None;
        }
        outs
    }
}
