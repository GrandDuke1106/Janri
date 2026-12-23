//! 100% Pure-Rust Zero-`libtorch.so` CPU Forward Inference Backend (`--features pure-cpu`).
//!
//! Enables lightweight single-binary deployment (`~4 MB`, zero external C++ `.so` dependencies)
//! while maintaining `< 1e-5` numerical equivalence with the C++20 `libtorch` backend on identical `.safetensors`.

use crate::config::{InferenceGatingConfig, InferenceOutput, ModelConfig, ModelGeneration};
use crate::ftt_v2::V2RingHistory;
use crate::graph_bias::{GRAPH_REL_MATRIX, NUM_GRAPH_RELATIONS, tile_role_index};
use crate::params::JanriWeights;
use janri_core::{Action, LegalActionMask, NUM_ACTIONS, RankWeights};
use janri_obs::{HandsOnlyOracleObs, NUM_SEQ_TOKENS, NUM_TILE_TOKENS, PublicObs, TABLE_OBS_DIM};
use rayon::prelude::*;
use std::collections::HashMap;

#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 8;
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    for c in 0..chunks {
        let base = c * 8;
        let wa = &a[base..base + 8];
        let xb = &b[base..base + 8];
        s0 += wa[0] * xb[0];
        s1 += wa[1] * xb[1];
        s2 += wa[2] * xb[2];
        s3 += wa[3] * xb[3];
        s4 += wa[4] * xb[4];
        s5 += wa[5] * xb[5];
        s6 += wa[6] * xb[6];
        s7 += wa[7] * xb[7];
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for i in (chunks * 8)..n {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub(crate) fn linear_into(weight: &[f32], bias: Option<&[f32]>, input: &[f32], out: &mut [f32]) {
    let in_dim = input.len();
    debug_assert_eq!(weight.len(), out.len() * in_dim);
    for (o_idx, dst) in out.iter_mut().enumerate() {
        let row = &weight[o_idx * in_dim..(o_idx + 1) * in_dim];
        let b0 = bias.map_or(0.0f32, |b| b[o_idx]);
        *dst = b0 + dot_f32(row, input);
    }
}

/// Cache-blocked sequence GEMM `out_seq[T, out_dim] = input_seq[T, in_dim] @ weight[out_dim, in_dim]^T + bias`:
/// streams `weight` once while keeping `input_seq` (`~45 KB` for `[35, 320]`) hot in L1D cache.
#[inline]
pub(crate) fn linear_seq_into(
    weight: &[f32],
    bias: Option<&[f32]>,
    input_seq: &[f32],
    num_tokens: usize,
    in_dim: usize,
    out_dim: usize,
    out_seq: &mut [f32],
) {
    debug_assert_eq!(weight.len(), out_dim * in_dim);
    debug_assert_eq!(input_seq.len(), num_tokens * in_dim);
    debug_assert_eq!(out_seq.len(), num_tokens * out_dim);
    for o_idx in 0..out_dim {
        let row = &weight[o_idx * in_dim..(o_idx + 1) * in_dim];
        let b0 = bias.map_or(0.0f32, |b| b[o_idx]);
        for t in 0..num_tokens {
            let inp = &input_seq[t * in_dim..(t + 1) * in_dim];
            out_seq[t * out_dim + o_idx] = b0 + dot_f32(row, inp);
        }
    }
}

#[inline]
pub(crate) fn rmsnorm_into(
    x: &[f32],
    weight: &[f32],
    gamma_add: Option<&[f32]>,
    beta_add: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) {
    let d = x.len();
    let mut sq_sum = 0.0f32;
    for &v in x {
        sq_sum += v * v;
    }
    let inv_rms = 1.0 / (sq_sum / (d as f32) + eps).sqrt();
    match (gamma_add, beta_add) {
        (Some(g), Some(b)) => {
            for i in 0..d {
                out[i] = (x[i] * inv_rms * weight[i]) * (1.0 + g[i]) + b[i];
            }
        }
        _ => {
            for i in 0..d {
                out[i] = x[i] * inv_rms * weight[i];
            }
        }
    }
}

#[inline]
pub(crate) fn softmax_inplace(scores: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &s in scores.iter() {
        if s > max_v {
            max_v = s;
        }
    }
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        let e = (*s - max_v).exp();
        *s = e;
        sum += e;
    }
    let inv = 1.0 / sum.max(1e-20);
    for s in scores.iter_mut() {
        *s *= inv;
    }
}

/// Fast pure-Rust indexed view over [`JanriWeights`] avoiding string lookups during inference.
#[derive(Clone, Debug)]
pub struct PureCpuEngine {
    pub weights: JanriWeights,
    idx_map: HashMap<String, usize>,
    pub(crate) v2_ring_pool: Vec<V2RingHistory>,
    pub(crate) v2_reserved_user_slots: u32,
    pub(crate) v2_ephemeral_cursor: u32,
    pub(crate) v2_ephemeral_free: Vec<(u32, u32)>,
}

impl PureCpuEngine {
    pub fn new(weights: JanriWeights) -> Self {
        let idx_map = weights
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Self {
            weights,
            idx_map,
            v2_ring_pool: Vec::new(),
            v2_reserved_user_slots: 0,
            v2_ephemeral_cursor: 0,
            v2_ephemeral_free: Vec::new(),
        }
    }

    #[inline]
    pub(crate) fn p(&self, name: &str) -> &[f32] {
        let idx = self.idx_map[name];
        &self.weights.tensors[idx].data
    }

    #[inline]
    pub const fn config(&self) -> &ModelConfig {
        &self.weights.config
    }

    /// Fast scoreboard-only batch evaluation of `TableValueHead` (`V_table(table_obs, Δw)` -> `table_v_dp[4]`),
    /// avoiding any backbone pass at kyoku boundaries (`[0.0; 4]` on `v1`).
    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        rank_weights: &[RankWeights],
    ) -> Vec<[f32; 4]> {
        debug_assert_eq!(table_obs_batch.len(), rank_weights.len());
        if self.weights.config.generation == ModelGeneration::V2 {
            return self.v2_forward_table_values(table_obs_batch, rank_weights);
        }
        vec![[0.0f32; 4]; table_obs_batch.len()]
    }

    /// Parallel batch inference over `batch` `Janri v1` observations using Rayon worker pool.
    pub fn forward_batch(
        &self,
        pub_obs: &[PublicObs],
        ora_obs: Option<&[HandsOnlyOracleObs]>,
        legal_masks: &[LegalActionMask],
        rank_weights: &[RankWeights],
        gating: InferenceGatingConfig,
    ) -> Vec<InferenceOutput> {
        debug_assert_eq!(pub_obs.len(), legal_masks.len());
        debug_assert_eq!(pub_obs.len(), rank_weights.len());
        (0..pub_obs.len())
            .into_par_iter()
            .map(|i| {
                let ora = ora_obs.map(|s| &s[i]);
                self.forward_single(&pub_obs[i], ora, legal_masks[i], rank_weights[i], gating)
            })
            .collect()
    }

    /// Single-decision forward pass (`Janri v1` 46-action stateless interface).
    #[allow(clippy::needless_range_loop)]
    pub fn forward_single(
        &self,
        pub_obs: &PublicObs,
        _ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
    ) -> InferenceOutput {
        assert_eq!(
            self.weights.config.generation,
            ModelGeneration::V1,
            "PureCpuEngine::forward_single(PublicObs) is for Janri v1; use v2_forward_with_ring for Janri v2 FTT"
        );
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let h = cfg.num_heads;
        let hd = cfg.head_dim();
        let ffn = cfg.ffn_dim;
        let q_cnt = cfg.num_pool_queries;
        let pv = cfg.pool_value_dim;
        let p_dim = cfg.pool_dim;
        let eps = cfg.rms_eps;

        // ---- 1. InputStem (`[96, 34]` + `[64]` -> `[35, d]`) ----
        let mut seq = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let tile_proj_w = self.p("stem.tile_proj.weight");
        let tile_proj_b = self.p("stem.tile_proj.bias");
        let role_emb = self.p("stem.tile_role_emb");
        let tile_norm_w = self.p("stem.tile_norm.weight");

        let mut col_buf = [0.0f32; 96];
        let mut tmp_d = vec![0.0f32; d];
        for t in 0..NUM_TILE_TOKENS {
            for ch in 0..cfg.c_pub() {
                col_buf[ch] = pub_obs.spatial[ch * NUM_TILE_TOKENS + t];
            }
            linear_into(
                tile_proj_w,
                Some(tile_proj_b),
                &col_buf[..cfg.c_pub()],
                &mut tmp_d,
            );
            let r_idx = tile_role_index(t);
            let r_slice = &role_emb[r_idx * d..(r_idx + 1) * d];
            for c in 0..d {
                tmp_d[c] += r_slice[c];
            }
            rmsnorm_into(
                &tmp_d,
                tile_norm_w,
                None,
                None,
                eps,
                &mut seq[t * d..(t + 1) * d],
            );
        }

        let mut g1 = vec![0.0f32; d];
        linear_into(
            self.p("stem.global_fc1.weight"),
            Some(self.p("stem.global_fc1.bias")),
            &pub_obs.global,
            &mut g1,
        );
        for v in &mut g1 {
            *v = silu(*v);
        }
        linear_into(
            self.p("stem.global_fc2.weight"),
            Some(self.p("stem.global_fc2.bias")),
            &g1,
            &mut tmp_d,
        );
        rmsnorm_into(
            &tmp_d,
            self.p("stem.global_norm.weight"),
            None,
            None,
            eps,
            &mut seq[34 * d..35 * d],
        );

        // Scratch buffers reused across all 12 blocks
        let mut u_seq = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut conv_out = vec![0.0f32; 34 * d];
        let mut gated_seq = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut q_all = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut k_all = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut v_all = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut attn_ctx = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut proj_seq = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut ffn_gate_seq = vec![0.0f32; NUM_SEQ_TOKENS * ffn];
        let mut ffn_up_seq = vec![0.0f32; NUM_SEQ_TOKENS * ffn];

        // ---- 2. 12 Hybrid Backbone Blocks ----
        for l in 0..cfg.num_layers {
            // == Sublayer A: SuitCleanConv(k=5) + HonorMixer + GlobalGate ==
            let conv_norm_w = self.p(&format!("blocks.{l}.conv_norm.weight"));
            for t in 0..NUM_SEQ_TOKENS {
                rmsnorm_into(
                    &seq[t * d..(t + 1) * d],
                    conv_norm_w,
                    None,
                    None,
                    eps,
                    &mut u_seq[t * d..(t + 1) * d],
                );
            }

            conv_out.fill(0.0);
            let dw_w = self.p(&format!("blocks.{l}.conv.dw_weight"));
            for suit in 0..3usize {
                let base_t = suit * 9;
                for r in 0..9usize {
                    let dst = &mut conv_out[(base_t + r) * d..(base_t + r + 1) * d];
                    for k in 0..5usize {
                        let sr = (r + k) as isize - 2;
                        if (0..9).contains(&sr) {
                            let src =
                                &u_seq[(base_t + sr as usize) * d..(base_t + sr as usize + 1) * d];
                            for c in 0..d {
                                dst[c] += dw_w[c * 5 + k] * src[c];
                            }
                        }
                    }
                }
            }

            let honor_w = self.p(&format!("blocks.{l}.conv.honor_weight"));
            let honor_sc = self.p(&format!("blocks.{l}.conv.honor_scale"));
            for hi in 0..7usize {
                let dst = &mut conv_out[(27 + hi) * d..(28 + hi) * d];
                for hj in 0..7usize {
                    let hw = honor_w[hi * 7 + hj];
                    let src = &u_seq[(27 + hj) * d..(28 + hj) * d];
                    for c in 0..d {
                        dst[c] += hw * src[c];
                    }
                }
                for c in 0..d {
                    dst[c] *= honor_sc[c];
                }
            }

            let mut gate_vec = vec![0.0f32; d];
            linear_into(
                self.p(&format!("blocks.{l}.conv.global_gate.weight")),
                Some(self.p(&format!("blocks.{l}.conv.global_gate.bias"))),
                &u_seq[34 * d..35 * d],
                &mut gate_vec,
            );
            for v in &mut gate_vec {
                *v = sigmoid(*v);
            }

            let mut mean_tiles = vec![0.0f32; d];
            for t in 0..34usize {
                let src = &conv_out[t * d..(t + 1) * d];
                let dst = &mut gated_seq[t * d..(t + 1) * d];
                for c in 0..d {
                    mean_tiles[c] += src[c];
                    dst[c] = silu(src[c]) * gate_vec[c];
                }
            }
            for c in 0..d {
                gated_seq[34 * d + c] = silu(u_seq[34 * d + c] + mean_tiles[c] / 34.0);
            }

            let pw_w = self.p(&format!("blocks.{l}.conv.pw_proj.weight"));
            let ls_conv = self.p(&format!("blocks.{l}.ls_conv"));
            linear_seq_into(pw_w, None, &gated_seq, NUM_SEQ_TOKENS, d, d, &mut proj_seq);
            for t in 0..NUM_SEQ_TOKENS {
                let src = &proj_seq[t * d..(t + 1) * d];
                let dst = &mut seq[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += ls_conv[c] * src[c];
                }
            }

            // == Sublayer B: 35x35 QK-RMSNorm Tile-Graph Attention ==
            let attn_norm_w = self.p(&format!("blocks.{l}.attn_norm.weight"));
            for t in 0..NUM_SEQ_TOKENS {
                rmsnorm_into(
                    &seq[t * d..(t + 1) * d],
                    attn_norm_w,
                    None,
                    None,
                    eps,
                    &mut u_seq[t * d..(t + 1) * d],
                );
            }

            let qw = self.p(&format!("blocks.{l}.attn.q_proj.weight"));
            let kw = self.p(&format!("blocks.{l}.attn.k_proj.weight"));
            let vw = self.p(&format!("blocks.{l}.attn.v_proj.weight"));
            let qn_w = self.p(&format!("blocks.{l}.attn.q_norm.weight"));
            let kn_w = self.p(&format!("blocks.{l}.attn.k_norm.weight"));
            let mut tmp_hd = vec![0.0f32; hd];

            linear_seq_into(qw, None, &u_seq, NUM_SEQ_TOKENS, d, d, &mut q_all);
            linear_seq_into(kw, None, &u_seq, NUM_SEQ_TOKENS, d, d, &mut k_all);
            linear_seq_into(vw, None, &u_seq, NUM_SEQ_TOKENS, d, d, &mut v_all);
            for t in 0..NUM_SEQ_TOKENS {
                for head in 0..h {
                    let hs = t * d + head * hd;
                    tmp_hd.copy_from_slice(&q_all[hs..hs + hd]);
                    rmsnorm_into(&tmp_hd, qn_w, None, None, eps, &mut q_all[hs..hs + hd]);
                    tmp_hd.copy_from_slice(&k_all[hs..hs + hd]);
                    rmsnorm_into(&tmp_hd, kn_w, None, None, eps, &mut k_all[hs..hs + hd]);
                }
            }

            attn_ctx.fill(0.0);
            let rel_bias = self.p(&format!("blocks.{l}.attn.rel_bias"));
            let attn_scale = 1.0 / (hd as f32).sqrt();
            let mut scores35 = [0.0f32; NUM_SEQ_TOKENS];

            for head in 0..h {
                let rb_h = &rel_bias[head * NUM_GRAPH_RELATIONS..(head + 1) * NUM_GRAPH_RELATIONS];
                for i in 0..NUM_SEQ_TOKENS {
                    let qi = &q_all[i * d + head * hd..i * d + (head + 1) * hd];
                    for j in 0..NUM_SEQ_TOKENS {
                        let kj = &k_all[j * d + head * hd..j * d + (head + 1) * hd];
                        let mut dot = 0.0f32;
                        for c in 0..hd {
                            dot += qi[c] * kj[c];
                        }
                        let rel_id = GRAPH_REL_MATRIX[i][j] as usize;
                        scores35[j] = dot * attn_scale + rb_h[rel_id];
                    }
                    softmax_inplace(&mut scores35);
                    let out_hi = &mut attn_ctx[i * d + head * hd..i * d + (head + 1) * hd];
                    for j in 0..NUM_SEQ_TOKENS {
                        let w = scores35[j];
                        let vj = &v_all[j * d + head * hd..j * d + (head + 1) * hd];
                        for c in 0..hd {
                            out_hi[c] += w * vj[c];
                        }
                    }
                }
            }

            let ow = self.p(&format!("blocks.{l}.attn.o_proj.weight"));
            let ls_attn = self.p(&format!("blocks.{l}.ls_attn"));
            linear_seq_into(ow, None, &attn_ctx, NUM_SEQ_TOKENS, d, d, &mut proj_seq);
            for t in 0..NUM_SEQ_TOKENS {
                let src = &proj_seq[t * d..(t + 1) * d];
                let dst = &mut seq[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += ls_attn[c] * src[c];
                }
            }

            // == Sublayer C: SwiGLU FFN ==
            let ffn_norm_w = self.p(&format!("blocks.{l}.ffn_norm.weight"));
            let wg = self.p(&format!("blocks.{l}.ffn.w_gate.weight"));
            let wu = self.p(&format!("blocks.{l}.ffn.w_up.weight"));
            let wd = self.p(&format!("blocks.{l}.ffn.w_down.weight"));
            let ls_ffn = self.p(&format!("blocks.{l}.ls_ffn"));

            for t in 0..NUM_SEQ_TOKENS {
                let ut = &mut u_seq[t * d..(t + 1) * d];
                rmsnorm_into(&seq[t * d..(t + 1) * d], ffn_norm_w, None, None, eps, ut);
            }
            linear_seq_into(wg, None, &u_seq, NUM_SEQ_TOKENS, d, ffn, &mut ffn_gate_seq);
            linear_seq_into(wu, None, &u_seq, NUM_SEQ_TOKENS, d, ffn, &mut ffn_up_seq);
            for idx in 0..(NUM_SEQ_TOKENS * ffn) {
                ffn_gate_seq[idx] = silu(ffn_gate_seq[idx]) * ffn_up_seq[idx];
            }
            linear_seq_into(
                wd,
                None,
                &ffn_gate_seq,
                NUM_SEQ_TOKENS,
                ffn,
                d,
                &mut proj_seq,
            );
            for t in 0..NUM_SEQ_TOKENS {
                let src = &proj_seq[t * d..(t + 1) * d];
                let dst = &mut seq[t * d..(t + 1) * d];
                for c in 0..d {
                    dst[c] += ls_ffn[c] * src[c];
                }
            }
        }

        // ---- 3. Final Norm & MultiQueryPool (1024D) ----
        let final_norm_w = self.p("final_norm.weight");
        let mut h_final = vec![0.0f32; NUM_SEQ_TOKENS * d];
        for t in 0..NUM_SEQ_TOKENS {
            rmsnorm_into(
                &seq[t * d..(t + 1) * d],
                final_norm_w,
                None,
                None,
                eps,
                &mut h_final[t * d..(t + 1) * d],
            );
        }

        let pool_kw = self.p("pool.k_proj.weight");
        let pool_vw = self.p("pool.v_proj.weight");
        let mut pool_k = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut pool_v = vec![0.0f32; NUM_SEQ_TOKENS * pv];
        linear_seq_into(pool_kw, None, &h_final, NUM_SEQ_TOKENS, d, d, &mut pool_k);
        linear_seq_into(pool_vw, None, &h_final, NUM_SEQ_TOKENS, d, pv, &mut pool_v);

        let queries = self.p("pool.queries");
        let q_scale = 1.0 / (d as f32).sqrt();
        let mut concat_pool = vec![0.0f32; q_cnt * pv + d];
        let mut q_scores = [0.0f32; NUM_SEQ_TOKENS];
        for q in 0..q_cnt {
            let q_vec = &queries[q * d..(q + 1) * d];
            for t in 0..NUM_SEQ_TOKENS {
                let kt = &pool_k[t * d..(t + 1) * d];
                let mut dot = 0.0f32;
                for c in 0..d {
                    dot += q_vec[c] * kt[c];
                }
                q_scores[t] = dot * q_scale;
            }
            softmax_inplace(&mut q_scores);
            let dst = &mut concat_pool[q * pv..(q + 1) * pv];
            for t in 0..NUM_SEQ_TOKENS {
                let w = q_scores[t];
                let vt = &pool_v[t * pv..(t + 1) * pv];
                for c in 0..pv {
                    dst[c] += w * vt[c];
                }
            }
        }
        concat_pool[q_cnt * pv..q_cnt * pv + d].copy_from_slice(&h_final[34 * d..35 * d]);

        let mut p_raw = vec![0.0f32; p_dim];
        linear_into(
            self.p("pool.out_proj.weight"),
            Some(self.p("pool.out_proj.bias")),
            &concat_pool,
            &mut p_raw,
        );
        let mut h_pool = vec![0.0f32; p_dim];
        rmsnorm_into(
            &p_raw,
            self.p("pool.out_norm.weight"),
            None,
            None,
            eps,
            &mut h_pool,
        );
        for v in &mut h_pool {
            *v = silu(*v);
        }

        // ---- 4. Four Output Heads (+ v2 Action-Equivariant Residual) ----
        let mid_p = (d / 2).max(32);
        let mid_aka = (d / 4).max(16);
        let mid_sp = (p_dim / 4).max(64);

        // 4a. PolicyHead
        let mut policy_logits = [0.0f32; NUM_ACTIONS];
        let mut h_ctx = vec![0.0f32; d];
        linear_into(
            self.p("policy.ctx_proj.weight"),
            Some(self.p("policy.ctx_proj.bias")),
            &h_pool,
            &mut h_ctx,
        );

        let at_kan_select = pub_obs.global[62] > 0.5;
        let disc_w1 = self.p("policy.discard_fc1.weight");
        let disc_b1 = self.p("policy.discard_fc1.bias");
        let disc_w2 = self.p("policy.discard_fc2.weight");
        let disc_b2 = self.p("policy.discard_fc2.bias");
        let ks_w1 = self.p("policy.kan_select_fc1.weight");
        let ks_b1 = self.p("policy.kan_select_fc1.bias");
        let ks_w2 = self.p("policy.kan_select_fc2.weight");
        let ks_b2 = self.p("policy.kan_select_fc2.bias");

        let mut pair_2d = vec![0.0f32; 2 * d];
        let mut mid_buf = vec![0.0f32; mid_p];
        let mut out_1 = [0.0f32; 1];
        let mut base_discard_logits = [0.0f32; 34];

        for t in 0..34usize {
            pair_2d[0..d].copy_from_slice(&h_final[t * d..(t + 1) * d]);
            pair_2d[d..2 * d].copy_from_slice(&h_ctx);

            linear_into(disc_w1, Some(disc_b1), &pair_2d, &mut mid_buf);
            for v in &mut mid_buf {
                *v = silu(*v);
            }
            linear_into(disc_w2, Some(disc_b2), &mid_buf, &mut out_1);
            base_discard_logits[t] = out_1[0];

            if at_kan_select {
                linear_into(ks_w1, Some(ks_b1), &pair_2d, &mut mid_buf);
                for v in &mut mid_buf {
                    *v = silu(*v);
                }
                linear_into(ks_w2, Some(ks_b2), &mid_buf, &mut out_1);
                policy_logits[t] = out_1[0];
            } else {
                policy_logits[t] = base_discard_logits[t];
            }
        }

        // Red-five aka discards (`34..=36`)
        let aka_w1 = self.p("policy.aka_fc1.weight");
        let aka_b1 = self.p("policy.aka_fc1.bias");
        let aka_w2 = self.p("policy.aka_fc2.weight");
        let aka_b2 = self.p("policy.aka_fc2.bias");
        let mut aka_mid = vec![0.0f32; mid_aka];
        for s in 0..3usize {
            let t_five = 4 + 9 * s;
            pair_2d[0..d].copy_from_slice(&h_final[t_five * d..(t_five + 1) * d]);
            pair_2d[d..2 * d].copy_from_slice(&h_ctx);
            linear_into(aka_w1, Some(aka_b1), &pair_2d, &mut aka_mid);
            for v in &mut aka_mid {
                *v = silu(*v);
            }
            linear_into(aka_w2, Some(aka_b2), &aka_mid, &mut out_1);
            policy_logits[34 + s] = base_discard_logits[t_five] + out_1[0];
        }

        // Special actions (`37..=45`)
        let mut sp_mid = vec![0.0f32; mid_sp];
        linear_into(
            self.p("policy.special_fc1.weight"),
            Some(self.p("policy.special_fc1.bias")),
            &h_pool,
            &mut sp_mid,
        );
        for v in &mut sp_mid {
            *v = silu(*v);
        }
        linear_into(
            self.p("policy.special_fc2.weight"),
            Some(self.p("policy.special_fc2.bias")),
            &sp_mid,
            &mut policy_logits[37..46],
        );

        // 4b. Zero-Sum Mean-Centered ValueHead (`v_dp[4] = raw - mean(raw)`)
        linear_into(
            self.p("value.fc1.weight"),
            Some(self.p("value.fc1.bias")),
            &h_pool,
            &mut sp_mid,
        );
        for v in &mut sp_mid {
            *v = silu(*v);
        }
        let mut v_raw = [0.0f32; 4];
        linear_into(
            self.p("value.fc2.weight"),
            Some(self.p("value.fc2.bias")),
            &sp_mid,
            &mut v_raw,
        );
        let v_mean = 0.25 * (v_raw[0] + v_raw[1] + v_raw[2] + v_raw[3]);
        let v_dp = [
            v_raw[0] - v_mean,
            v_raw[1] - v_mean,
            v_raw[2] - v_mean,
            v_raw[3] - v_mean,
        ];
        let expected_utility = rank_weights.0[0] * v_dp[0]
            + rank_weights.0[1] * v_dp[1]
            + rank_weights.0[2] * v_dp[2]
            + rank_weights.0[3] * v_dp[3];

        // 4c. Debiased AuxHiddenHead (`opp_wait_probs` with `-ln(6.0)`, `opp_owns_probs`)
        let mut h_aux = vec![0.0f32; d];
        linear_into(
            self.p("aux.ctx_proj.weight"),
            Some(self.p("aux.ctx_proj.bias")),
            &h_pool,
            &mut h_aux,
        );
        let aux_w1 = self.p("aux.fc1.weight");
        let aux_b1 = self.p("aux.fc1.bias");
        let aux_w2 = self.p("aux.fc2.weight");
        let aux_b2 = self.p("aux.fc2.bias");
        let mut out6 = [0.0f32; 6];
        let mut opp_wait_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];
        let mut opp_owns_probs = [[0.0f32; NUM_TILE_TOKENS]; 3];

        let ln_wait_pw = if cfg.wait_pos_weight > 1e-6 {
            cfg.wait_pos_weight.ln()
        } else {
            crate::config::LN_WAIT_POS_WEIGHT
        };
        for t in 0..34usize {
            pair_2d[0..d].copy_from_slice(&h_final[t * d..(t + 1) * d]);
            pair_2d[d..2 * d].copy_from_slice(&h_aux);
            linear_into(aux_w1, Some(aux_b1), &pair_2d, &mut mid_buf);
            for v in &mut mid_buf {
                *v = silu(*v);
            }
            linear_into(aux_w2, Some(aux_b2), &mid_buf, &mut out6);
            for opp in 0..3 {
                opp_wait_probs[opp][t] = sigmoid(out6[opp] - ln_wait_pw);
                opp_owns_probs[opp][t] = sigmoid(out6[3 + opp]);
            }
        }

        // Compute raw pre-gating `FP32` `SafeLogSoftmax` over `legal_mask` (used for intrinsic `AdvHead` centering)
        let (mut masked_log_probs, mut probs) =
            compute_masked_log_softmax(&policy_logits, legal_mask);

        // 4d. Policy-Centered & Empirical-Bayes Shrunk AdvHead
        let mut a_raw = [0.0f32; NUM_ACTIONS];
        let mut h_adv = vec![0.0f32; d];
        linear_into(
            self.p("adv.ctx_proj.weight"),
            Some(self.p("adv.ctx_proj.bias")),
            &h_pool,
            &mut h_adv,
        );
        let adv_tw1 = self.p("adv.tile_fc1.weight");
        let adv_tb1 = self.p("adv.tile_fc1.bias");
        let adv_tw2 = self.p("adv.tile_fc2.weight");
        let adv_tb2 = self.p("adv.tile_fc2.bias");
        for t in 0..34usize {
            pair_2d[0..d].copy_from_slice(&h_final[t * d..(t + 1) * d]);
            pair_2d[d..2 * d].copy_from_slice(&h_adv);
            linear_into(adv_tw1, Some(adv_tb1), &pair_2d, &mut mid_buf);
            for v in &mut mid_buf {
                *v = silu(*v);
            }
            linear_into(adv_tw2, Some(adv_tb2), &mid_buf, &mut out_1);
            a_raw[t] = out_1[0];
        }
        let aka_b = self.p("adv.aka_bias");
        a_raw[34] = a_raw[4] + aka_b[0];
        a_raw[35] = a_raw[13] + aka_b[1];
        a_raw[36] = a_raw[22] + aka_b[2];
        linear_into(
            self.p("adv.special_fc1.weight"),
            Some(self.p("adv.special_fc1.bias")),
            &h_pool,
            &mut sp_mid,
        );
        for v in &mut sp_mid {
            *v = silu(*v);
        }
        linear_into(
            self.p("adv.special_fc2.weight"),
            Some(self.p("adv.special_fc2.bias")),
            &sp_mid,
            &mut a_raw[37..46],
        );

        let mut advantages = [0.0f32; NUM_ACTIONS];
        let mut mean_adv = 0.0f32;
        for act in legal_mask.iter() {
            let i = act.index();
            let pi = probs[i];
            let shrunk = (pi / (pi + cfg.eb_lambda_shrink)) * a_raw[i];
            advantages[i] = shrunk;
            mean_adv += pi * shrunk;
        }
        for act in legal_mask.iter() {
            advantages[act.index()] -= mean_adv;
        }

        // Optional post-hoc inference gates (`deal_in_risk_penalty` & All-Last `minogashi_gate`),
        // followed by final `masked_log_probs` & `probs` recomputation whenever logits are gated.
        let risk_gated = gating.deal_in_risk_penalty > 0.0 && !at_kan_select;
        if risk_gated {
            apply_deal_in_risk_gating(
                pub_obs,
                legal_mask,
                at_kan_select,
                gating.deal_in_risk_penalty,
                &opp_wait_probs,
                &mut policy_logits,
            );
        }
        let mino_gated =
            apply_minogashi_gate(pub_obs, legal_mask, gating, &advantages, &mut policy_logits);
        if risk_gated || mino_gated {
            let (mlp, pr) = compute_masked_log_softmax(&policy_logits, legal_mask);
            masked_log_probs = mlp;
            probs = pr;
        }

        InferenceOutput {
            policy_logits,
            masked_log_probs,
            probs,
            v_dp,
            expected_utility,
            advantages,
            opp_wait_probs,
            opp_owns_probs,
            table_v_dp: [0.0f32; 4],
            table_expected_utility: 0.0f32,
            kyoku_delta_ev: 0.0f32,
            oracle_v_dp: None,
        }
    }
}

/// Numerically stable `FP32` `SafeLogSoftmax` over a 46-bit `LegalActionMask`.
pub fn compute_masked_log_softmax(
    logits: &[f32; NUM_ACTIONS],
    legal_mask: LegalActionMask,
) -> ([f32; NUM_ACTIONS], [f32; NUM_ACTIONS]) {
    let mut log_probs = [f32::NEG_INFINITY; NUM_ACTIONS];
    let mut probs = [0.0f32; NUM_ACTIONS];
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

/// Apply optional `deal_in_risk_penalty` to discard slots (`0..=36`) and `Action::REACH (37)`,
/// strictly zeroing risk on tiles marked as 100% safe `Genbutsu` (`PublicObs` channels `76..79`).
pub fn apply_deal_in_risk_gating(
    pub_obs: &PublicObs,
    legal_mask: LegalActionMask,
    at_kan_select: bool,
    deal_in_risk_penalty: f32,
    opp_wait_probs: &[[f32; NUM_TILE_TOKENS]; 3],
    policy_logits: &mut [f32; NUM_ACTIONS],
) {
    if deal_in_risk_penalty <= 0.0 || at_kan_select {
        return;
    }
    let mut tile_risks = [0.0f32; NUM_TILE_TOKENS];
    for (t, tr) in tile_risks.iter_mut().enumerate() {
        let mut max_risk = 0.0f32;
        for (opp, wait_row) in opp_wait_probs.iter().enumerate() {
            let is_genbutsu = pub_obs.spatial[(76 + opp) * NUM_TILE_TOKENS + t] > 0.5;
            if !is_genbutsu {
                max_risk = max_risk.max(wait_row[t]);
            }
        }
        *tr = max_risk;
        let pen = deal_in_risk_penalty * max_risk;
        policy_logits[t] -= pen;
        if t == 4 {
            policy_logits[34] -= pen;
        } else if t == 13 {
            policy_logits[35] -= pen;
        } else if t == 22 {
            policy_logits[36] -= pen;
        }
    }

    if legal_mask.contains(Action::REACH) {
        let mut min_reach_risk = f32::INFINITY;
        for (t, &r) in tile_risks.iter().enumerate() {
            if pub_obs.spatial[95 * NUM_TILE_TOKENS + t] > 0.5 && r < min_reach_risk {
                min_reach_risk = r;
            }
        }
        if min_reach_risk.is_finite() {
            policy_logits[Action::REACH.index()] -= deal_in_risk_penalty * min_reach_risk;
        }
    }
}

/// Apply optional All-Last `Minogashi` (`見逃し`) logit boost to `Action::PASS (45)` when passing has
/// higher estimated advantage than winning immediately (`Action::HORA (43)`). Returns `true` if mutated.
pub fn apply_minogashi_gate(
    pub_obs: &PublicObs,
    legal_mask: LegalActionMask,
    gating: InferenceGatingConfig,
    advantages: &[f32; NUM_ACTIONS],
    policy_logits: &mut [f32; NUM_ACTIONS],
) -> bool {
    if gating.enable_all_last_minogashi_gate
        && pub_obs.global[47] > 0.5
        && legal_mask.contains(Action::HORA)
        && legal_mask.contains(Action::PASS)
        && advantages[Action::PASS.index()] > advantages[Action::HORA.index()] + 0.05
    {
        policy_logits[Action::PASS.index()] += 1.0;
        true
    } else {
        false
    }
}
