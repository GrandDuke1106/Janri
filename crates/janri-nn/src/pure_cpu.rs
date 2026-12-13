//! 100% Pure-Rust Zero-`libtorch.so` CPU Forward Inference Backend (`--features pure-cpu`).
//!
//! Enables lightweight single-binary deployment (`~4 MB`, zero external C++ `.so` dependencies)
//! while maintaining `< 1e-5` numerical equivalence with the C++20 `libtorch` backend on identical `.safetensors`.

use crate::config::{InferenceGatingConfig, InferenceOutput, ModelConfig, ModelGeneration};
use crate::graph_bias::{
    EVENT_CROSS_REL_MATRIX, EVENT_SELF_REL_MATRIX, GRAPH_REL_MATRIX, NUM_EVENT_CROSS_RELATIONS,
    NUM_EVENT_SELF_RELATIONS, NUM_GRAPH_RELATIONS, hl_gauss_bin_center, tile_role_index,
};
use crate::params::JanriWeights;
use janri_core::{
    Action, LegalActionMask, MAX_PUBLIC_EVENTS, NUM_ACTIONS, NUM_PUBLIC_EVENT_KINDS, RankWeights,
};
use janri_obs::{
    HL_GAUSS_BINS, HandsOnlyOracleObs, NUM_SEQ_TOKENS, NUM_TILE_TOKENS, PUBLIC_SPATIAL_FLOATS,
    PublicObs, TABLE_OBS_DIM, V2_EXTRA_SPATIAL_CHANNELS,
};
use janri_shanten::Tile34;
use rayon::prelude::*;
use std::collections::HashMap;

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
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
fn linear_into(weight: &[f32], bias: Option<&[f32]>, input: &[f32], out: &mut [f32]) {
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
fn linear_seq_into(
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
fn rmsnorm_into(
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
fn softmax_inplace(scores: &mut [f32]) {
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
}

impl PureCpuEngine {
    pub fn new(weights: JanriWeights) -> Self {
        let idx_map = weights
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Self { weights, idx_map }
    }

    #[inline]
    fn p(&self, name: &str) -> &[f32] {
        let idx = self.idx_map[name];
        &self.weights.tensors[idx].data
    }

    #[inline]
    pub const fn config(&self) -> &ModelConfig {
        &self.weights.config
    }

    /// Fast scoreboard-only batch evaluation of `TableValueHead` (`V_table(table_obs, Δw)` -> `table_v_dp[4]`),
    /// avoiding any 12-layer backbone pass at kyoku boundaries (`[0.0; 4]` on `v1`).
    pub fn forward_table_values(
        &self,
        table_obs_batch: &[[f32; TABLE_OBS_DIM]],
        rank_weights: &[RankWeights],
    ) -> Vec<[f32; 4]> {
        debug_assert_eq!(table_obs_batch.len(), rank_weights.len());
        let cfg = &self.weights.config;
        if cfg.generation != ModelGeneration::V2 {
            return vec![[0.0f32; 4]; table_obs_batch.len()];
        }
        let cd = cfg.cond_dim;
        table_obs_batch
            .iter()
            .zip(rank_weights.iter())
            .map(|(tbl, rw)| {
                let mut e_cond = vec![0.0f32; cd];
                let dw = rw.delta_from_tenhou();
                let l1 = dw[0].abs() + dw[1].abs() + dw[2].abs() + dw[3].abs();
                let in5 = [dw[0], dw[1], dw[2], dw[3], l1];
                linear_into(self.p("v2.cond.fc1.weight"), None, &in5, &mut e_cond);
                for v in &mut e_cond {
                    *v = silu(*v);
                }
                self.eval_table_value_single(tbl, &e_cond)
            })
            .collect()
    }

    fn eval_table_value_single(
        &self,
        table_obs: &[f32; TABLE_OBS_DIM],
        e_cond: &[f32],
    ) -> [f32; 4] {
        let cfg = &self.weights.config;
        let mid_eq = (cfg.d_model / 2).max(32);
        let cd = cfg.cond_dim;
        let mut tbl_in = vec![0.0f32; TABLE_OBS_DIM + cd];
        tbl_in[0..TABLE_OBS_DIM].copy_from_slice(table_obs);
        tbl_in[TABLE_OBS_DIM..TABLE_OBS_DIM + cd].copy_from_slice(e_cond);

        let mut h1_raw = vec![0.0f32; mid_eq];
        let mut h1 = vec![0.0f32; mid_eq];
        let mut h2 = vec![0.0f32; mid_eq];
        linear_into(
            self.p("v2.table_value.fc1.weight"),
            Some(self.p("v2.table_value.fc1.bias")),
            &tbl_in,
            &mut h1_raw,
        );
        rmsnorm_into(
            &h1_raw,
            self.p("v2.table_value.norm1.weight"),
            None,
            None,
            cfg.rms_eps,
            &mut h1,
        );
        for v in &mut h1 {
            *v = silu(*v);
        }
        linear_into(
            self.p("v2.table_value.fc2.weight"),
            Some(self.p("v2.table_value.fc2.bias")),
            &h1,
            &mut h2,
        );
        for v in &mut h2 {
            *v = silu(*v);
        }
        let mut raw4 = [0.0f32; 4];
        linear_into(
            self.p("v2.table_value.fc3.weight"),
            Some(self.p("v2.table_value.fc3.bias")),
            &h2,
            &mut raw4,
        );
        let m = 0.25 * (raw4[0] + raw4[1] + raw4[2] + raw4[3]);
        [raw4[0] - m, raw4[1] - m, raw4[2] - m, raw4[3] - m]
    }

    #[allow(clippy::needless_range_loop)]
    fn apply_v2_extra_stem_and_event_history(&self, pub_obs: &PublicObs, seq: &mut [f32]) {
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let h = cfg.num_heads;
        let hd = cfg.head_dim();
        let eps = cfg.rms_eps;
        let mid_eq = (d / 2).max(32);

        // 1a. Zero-Init `V2ExtraStem` (`[24, 34]` spatial + `[32]` global)
        let ex_tw1 = self.p("v2.extra_stem.tile_fc1.weight");
        let ex_tb1 = self.p("v2.extra_stem.tile_fc1.bias");
        let ex_tw2 = self.p("v2.extra_stem.tile_fc2.weight");
        let mut col24 = [0.0f32; V2_EXTRA_SPATIAL_CHANNELS];
        let mut ex_mid = vec![0.0f32; mid_eq];
        let mut ex_out = vec![0.0f32; d];

        for t in 0..NUM_TILE_TOKENS {
            for ch in 0..V2_EXTRA_SPATIAL_CHANNELS {
                col24[ch] = pub_obs.v2_spatial[ch * NUM_TILE_TOKENS + t];
            }
            linear_into(ex_tw1, Some(ex_tb1), &col24, &mut ex_mid);
            for v in &mut ex_mid {
                *v = silu(*v);
            }
            linear_into(ex_tw2, None, &ex_mid, &mut ex_out);
            let dst = &mut seq[t * d..(t + 1) * d];
            for c in 0..d {
                dst[c] += ex_out[c];
            }
        }

        linear_into(
            self.p("v2.extra_stem.glob_fc1.weight"),
            Some(self.p("v2.extra_stem.glob_fc1.bias")),
            &pub_obs.v2_global,
            &mut ex_mid,
        );
        for v in &mut ex_mid {
            *v = silu(*v);
        }
        linear_into(
            self.p("v2.extra_stem.glob_fc2.weight"),
            None,
            &ex_mid,
            &mut ex_out,
        );
        for c in 0..d {
            seq[34 * d + c] += ex_out[c];
        }

        // 1b. `128`-Step Causal `EventHistory` Encoder + Zero-Init Gated Cross-Attention (`35 <- L`)
        let ev_len = (pub_obs.event_len as usize).min(MAX_PUBLIC_EVENTS);
        if ev_len == 0 {
            return;
        }

        let ed = cfg.event_dim;
        let eh = cfg.num_event_heads;
        let ehd = cfg.event_head_dim();
        let effn = cfg.event_ffn_dim;

        let ak_emb = self.p("v2.event_enc.actor_kind_emb");
        let r_emb = self.p("v2.event_enc.role_emb");
        let at_emb = self.p("v2.event_enc.aka_turn_emb");
        let in_nw = self.p("v2.event_enc.in_norm.weight");

        let mut ev_actors = [0u8; MAX_PUBLIC_EVENTS];
        let mut ev_tiles = [0usize; MAX_PUBLIC_EVENTS];
        let mut ev_seq = vec![0.0f32; ev_len * ed];
        let mut raw_e = vec![0.0f32; ed];

        for i in 0..ev_len {
            let tok = pub_obs.events[i];
            let rel_actor = (tok & 0x3) as usize;
            let kind_id = (((tok >> 2) & 0xF) as usize).min(NUM_PUBLIC_EVENT_KINDS - 1);
            let tile_idx = (((tok >> 6) & 0x3F) as usize).min(NUM_TILE_TOKENS - 1);
            let is_aka = ((tok >> 12) & 0x1) as usize;
            let turn_bucket = (((tok >> 13) & 0x7F) as usize / 2).min(15);

            ev_actors[i] = rel_actor as u8;
            ev_tiles[i] = tile_idx;

            let ak_idx = rel_actor * NUM_PUBLIC_EVENT_KINDS + kind_id;
            let role_idx = tile_role_index(tile_idx);
            let at_idx = is_aka * 16 + turn_bucket;

            let ak_s = &ak_emb[ak_idx * ed..(ak_idx + 1) * ed];
            let r_s = &r_emb[role_idx * ed..(role_idx + 1) * ed];
            let at_s = &at_emb[at_idx * ed..(at_idx + 1) * ed];
            for c in 0..ed {
                raw_e[c] = ak_s[c] + r_s[c] + at_s[c];
            }
            rmsnorm_into(
                &raw_e,
                in_nw,
                None,
                None,
                eps,
                &mut ev_seq[i * ed..(i + 1) * ed],
            );
        }

        let mut u_ev = vec![0.0f32; ev_len * ed];
        let mut q_ev = vec![0.0f32; ev_len * ed];
        let mut k_ev = vec![0.0f32; ev_len * ed];
        let mut v_ev = vec![0.0f32; ev_len * ed];
        let mut ctx_ev = vec![0.0f32; ev_len * ed];
        let mut proj_ev = vec![0.0f32; ev_len * ed];
        let mut fg_ev = vec![0.0f32; ev_len * effn];
        let mut fu_ev = vec![0.0f32; ev_len * effn];
        let mut tmp_ehd = vec![0.0f32; ehd];
        let mut scores_ev = [0.0f32; MAX_PUBLIC_EVENTS];
        let ev_scale = 1.0 / (ehd as f32).sqrt();

        for el in 0..cfg.num_event_layers {
            let pfx = format!("v2.event_enc.layers.{el}");
            let an_w = self.p(&format!("{pfx}.attn_norm.weight"));
            for i in 0..ev_len {
                rmsnorm_into(
                    &ev_seq[i * ed..(i + 1) * ed],
                    an_w,
                    None,
                    None,
                    eps,
                    &mut u_ev[i * ed..(i + 1) * ed],
                );
            }
            linear_seq_into(
                self.p(&format!("{pfx}.q_proj.weight")),
                None,
                &u_ev,
                ev_len,
                ed,
                ed,
                &mut q_ev,
            );
            linear_seq_into(
                self.p(&format!("{pfx}.k_proj.weight")),
                None,
                &u_ev,
                ev_len,
                ed,
                ed,
                &mut k_ev,
            );
            linear_seq_into(
                self.p(&format!("{pfx}.v_proj.weight")),
                None,
                &u_ev,
                ev_len,
                ed,
                ed,
                &mut v_ev,
            );

            let qn_w = self.p(&format!("{pfx}.q_norm.weight"));
            let kn_w = self.p(&format!("{pfx}.k_norm.weight"));
            for i in 0..ev_len {
                for head in 0..eh {
                    let hs = i * ed + head * ehd;
                    tmp_ehd.copy_from_slice(&q_ev[hs..hs + ehd]);
                    rmsnorm_into(&tmp_ehd, qn_w, None, None, eps, &mut q_ev[hs..hs + ehd]);
                    tmp_ehd.copy_from_slice(&k_ev[hs..hs + ehd]);
                    rmsnorm_into(&tmp_ehd, kn_w, None, None, eps, &mut k_ev[hs..hs + ehd]);
                }
            }

            ctx_ev.fill(0.0);
            let rb = self.p(&format!("{pfx}.rel_bias"));
            let sab = self.p(&format!("{pfx}.same_actor_bias"));
            for head in 0..eh {
                let rb_h =
                    &rb[head * NUM_EVENT_SELF_RELATIONS..(head + 1) * NUM_EVENT_SELF_RELATIONS];
                let sa_h = sab[head];
                for i in 0..ev_len {
                    let qi = &q_ev[i * ed + head * ehd..i * ed + (head + 1) * ehd];
                    let ti = ev_tiles[i];
                    let ai = ev_actors[i];
                    // Strictly causal (`j in 0..=i`)
                    for j in 0..=i {
                        let kj = &k_ev[j * ed + head * ehd..j * ed + (head + 1) * ehd];
                        let mut dot = 0.0f32;
                        for c in 0..ehd {
                            dot += qi[c] * kj[c];
                        }
                        let rel_id = EVENT_SELF_REL_MATRIX[ti][ev_tiles[j]] as usize;
                        let actor_b = if ai == ev_actors[j] { sa_h } else { 0.0 };
                        scores_ev[j] = dot * ev_scale + rb_h[rel_id] + actor_b;
                    }
                    softmax_inplace(&mut scores_ev[..=i]);
                    let out_hi = &mut ctx_ev[i * ed + head * ehd..i * ed + (head + 1) * ehd];
                    for j in 0..=i {
                        let w = scores_ev[j];
                        let vj = &v_ev[j * ed + head * ehd..j * ed + (head + 1) * ehd];
                        for c in 0..ehd {
                            out_hi[c] += w * vj[c];
                        }
                    }
                }
            }

            linear_seq_into(
                self.p(&format!("{pfx}.o_proj.weight")),
                None,
                &ctx_ev,
                ev_len,
                ed,
                ed,
                &mut proj_ev,
            );
            let ls_a = self.p(&format!("{pfx}.ls_attn"));
            for i in 0..ev_len {
                let dst = &mut ev_seq[i * ed..(i + 1) * ed];
                let src = &proj_ev[i * ed..(i + 1) * ed];
                for c in 0..ed {
                    dst[c] += ls_a[c] * src[c];
                }
            }

            let fn_w = self.p(&format!("{pfx}.ffn_norm.weight"));
            for i in 0..ev_len {
                rmsnorm_into(
                    &ev_seq[i * ed..(i + 1) * ed],
                    fn_w,
                    None,
                    None,
                    eps,
                    &mut u_ev[i * ed..(i + 1) * ed],
                );
            }
            linear_seq_into(
                self.p(&format!("{pfx}.w_gate.weight")),
                None,
                &u_ev,
                ev_len,
                ed,
                effn,
                &mut fg_ev,
            );
            linear_seq_into(
                self.p(&format!("{pfx}.w_up.weight")),
                None,
                &u_ev,
                ev_len,
                ed,
                effn,
                &mut fu_ev,
            );
            for idx in 0..(ev_len * effn) {
                fg_ev[idx] = silu(fg_ev[idx]) * fu_ev[idx];
            }
            linear_seq_into(
                self.p(&format!("{pfx}.w_down.weight")),
                None,
                &fg_ev,
                ev_len,
                effn,
                ed,
                &mut proj_ev,
            );
            let ls_f = self.p(&format!("{pfx}.ls_ffn"));
            for i in 0..ev_len {
                let dst = &mut ev_seq[i * ed..(i + 1) * ed];
                let src = &proj_ev[i * ed..(i + 1) * ed];
                for c in 0..ed {
                    dst[c] += ls_f[c] * src[c];
                }
            }
        }

        // Cross-Attention: `35` Tile/Global Tokens query `ev_len` Event Tokens
        let ev_fn_w = self.p("v2.event_enc.final_norm.weight");
        for i in 0..ev_len {
            rmsnorm_into(
                &ev_seq[i * ed..(i + 1) * ed],
                ev_fn_w,
                None,
                None,
                eps,
                &mut u_ev[i * ed..(i + 1) * ed],
            );
        }

        let mut q_in_seq = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let cqn_in_w = self.p("v2.event_enc.cross_q_norm_in.weight");
        for t in 0..NUM_SEQ_TOKENS {
            rmsnorm_into(
                &seq[t * d..(t + 1) * d],
                cqn_in_w,
                None,
                None,
                eps,
                &mut q_in_seq[t * d..(t + 1) * d],
            );
        }

        let mut qc = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let mut kc = vec![0.0f32; ev_len * d];
        let mut vc = vec![0.0f32; ev_len * d];
        linear_seq_into(
            self.p("v2.event_enc.cross_q_proj.weight"),
            None,
            &q_in_seq,
            NUM_SEQ_TOKENS,
            d,
            d,
            &mut qc,
        );
        linear_seq_into(
            self.p("v2.event_enc.cross_k_proj.weight"),
            None,
            &u_ev,
            ev_len,
            ed,
            d,
            &mut kc,
        );
        linear_seq_into(
            self.p("v2.event_enc.cross_v_proj.weight"),
            None,
            &u_ev,
            ev_len,
            ed,
            d,
            &mut vc,
        );

        let mut tmp_hd = vec![0.0f32; hd];
        let cqn_w = self.p("v2.event_enc.cross_qn.weight");
        let ckn_w = self.p("v2.event_enc.cross_kn.weight");
        for t in 0..NUM_SEQ_TOKENS {
            for head in 0..h {
                let hs = t * d + head * hd;
                tmp_hd.copy_from_slice(&qc[hs..hs + hd]);
                rmsnorm_into(&tmp_hd, cqn_w, None, None, eps, &mut qc[hs..hs + hd]);
            }
        }
        for j in 0..ev_len {
            for head in 0..h {
                let hs = j * d + head * hd;
                tmp_hd.copy_from_slice(&kc[hs..hs + hd]);
                rmsnorm_into(&tmp_hd, ckn_w, None, None, eps, &mut kc[hs..hs + hd]);
            }
        }

        let mut cross_ctx = vec![0.0f32; NUM_SEQ_TOKENS * d];
        let crb = self.p("v2.event_enc.cross_rel_bias");
        let c_scale = 1.0 / (hd as f32).sqrt();
        for head in 0..h {
            let crb_h =
                &crb[head * NUM_EVENT_CROSS_RELATIONS..(head + 1) * NUM_EVENT_CROSS_RELATIONS];
            for q_tok in 0..NUM_SEQ_TOKENS {
                let qq = &qc[q_tok * d + head * hd..q_tok * d + (head + 1) * hd];
                for j in 0..ev_len {
                    let kj = &kc[j * d + head * hd..j * d + (head + 1) * hd];
                    let mut dot = 0.0f32;
                    for c in 0..hd {
                        dot += qq[c] * kj[c];
                    }
                    let rel_id = EVENT_CROSS_REL_MATRIX[q_tok][ev_tiles[j]] as usize;
                    scores_ev[j] = dot * c_scale + crb_h[rel_id];
                }
                softmax_inplace(&mut scores_ev[..ev_len]);
                let out_hq = &mut cross_ctx[q_tok * d + head * hd..q_tok * d + (head + 1) * hd];
                for j in 0..ev_len {
                    let w = scores_ev[j];
                    let vj = &vc[j * d + head * hd..j * d + (head + 1) * hd];
                    for c in 0..hd {
                        out_hq[c] += w * vj[c];
                    }
                }
            }
        }

        let mut cross_proj = vec![0.0f32; NUM_SEQ_TOKENS * d];
        linear_seq_into(
            self.p("v2.event_enc.cross_out.weight"),
            None,
            &cross_ctx,
            NUM_SEQ_TOKENS,
            d,
            d,
            &mut cross_proj,
        );
        for idx in 0..(NUM_SEQ_TOKENS * d) {
            seq[idx] += cross_proj[idx];
        }
    }

    /// Parallel batch inference over `batch` observations using Rayon worker pool.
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

    /// Single-decision forward pass (`Janri v1` or `Janri v2`).
    #[allow(clippy::needless_range_loop)]
    pub fn forward_single(
        &self,
        pub_obs: &PublicObs,
        ora_obs: Option<&HandsOnlyOracleObs>,
        legal_mask: LegalActionMask,
        rank_weights: RankWeights,
        gating: InferenceGatingConfig,
    ) -> InferenceOutput {
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let h = cfg.num_heads;
        let hd = cfg.head_dim();
        let ffn = cfg.ffn_dim;
        let q_cnt = cfg.num_pool_queries;
        let pv = cfg.pool_value_dim;
        let p_dim = cfg.pool_dim;
        let eps = cfg.rms_eps;
        let is_v2 = cfg.generation == ModelGeneration::V2;

        // ---- 0. Optional v2 Conditioning Embedding `e_cond` ----
        let cd = cfg.cond_dim;
        let mut e_cond = vec![0.0f32; cd];
        if is_v2 {
            let dw = rank_weights.delta_from_tenhou();
            let l1 = dw[0].abs() + dw[1].abs() + dw[2].abs() + dw[3].abs();
            let in5 = [dw[0], dw[1], dw[2], dw[3], l1];
            linear_into(self.p("v2.cond.fc1.weight"), None, &in5, &mut e_cond);
            for v in &mut e_cond {
                *v = silu(*v);
            }
        }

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

        if is_v2 {
            self.apply_v2_extra_stem_and_event_history(pub_obs, &mut seq);
        }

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
        let mut gb_block = vec![0.0f32; 6 * d];

        // ---- 2. 12 Hybrid Backbone Blocks ----
        for l in 0..cfg.num_layers {
            if is_v2 {
                let gb_w = self.p(&format!("v2.cond.blocks.{l}.gamma_beta.weight"));
                linear_into(gb_w, None, &e_cond, &mut gb_block);
            }

            // == Sublayer A: SuitCleanConv(k=5) + HonorMixer + GlobalGate ==
            let conv_norm_w = self.p(&format!("blocks.{l}.conv_norm.weight"));
            for t in 0..NUM_SEQ_TOKENS {
                let (ga, ba) = if is_v2 {
                    (Some(&gb_block[0..d]), Some(&gb_block[d..2 * d]))
                } else {
                    (None, None)
                };
                rmsnorm_into(
                    &seq[t * d..(t + 1) * d],
                    conv_norm_w,
                    ga,
                    ba,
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
                let (ga, ba) = if is_v2 {
                    (Some(&gb_block[2 * d..3 * d]), Some(&gb_block[3 * d..4 * d]))
                } else {
                    (None, None)
                };
                rmsnorm_into(
                    &seq[t * d..(t + 1) * d],
                    attn_norm_w,
                    ga,
                    ba,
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
                let (ga, ba) = if is_v2 {
                    (Some(&gb_block[4 * d..5 * d]), Some(&gb_block[5 * d..6 * d]))
                } else {
                    (None, None)
                };
                let ut = &mut u_seq[t * d..(t + 1) * d];
                rmsnorm_into(&seq[t * d..(t + 1) * d], ffn_norm_w, ga, ba, eps, ut);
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
        let mut gb_fp = vec![0.0f32; 2 * d + 2 * p_dim];
        if is_v2 {
            linear_into(
                self.p("v2.cond.final_and_pool.weight"),
                None,
                &e_cond,
                &mut gb_fp,
            );
        }
        let final_norm_w = self.p("final_norm.weight");
        let mut h_final = vec![0.0f32; NUM_SEQ_TOKENS * d];
        for t in 0..NUM_SEQ_TOKENS {
            let (ga, ba) = if is_v2 {
                (Some(&gb_fp[0..d]), Some(&gb_fp[d..2 * d]))
            } else {
                (None, None)
            };
            rmsnorm_into(
                &seq[t * d..(t + 1) * d],
                final_norm_w,
                ga,
                ba,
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
        let (ga_p, ba_p) = if is_v2 {
            (
                Some(&gb_fp[2 * d..2 * d + p_dim]),
                Some(&gb_fp[2 * d + p_dim..2 * d + 2 * p_dim]),
            )
        } else {
            (None, None)
        };
        rmsnorm_into(
            &p_raw,
            self.p("pool.out_norm.weight"),
            ga_p,
            ba_p,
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

        // v2 Full Action-Space (`0..=45`) Equivariant Residual Branch
        if is_v2 {
            let tok_target = pool_masked_tokens(&h_final, &pub_obs.spatial, 90, d);
            let tok_chi_low = pool_masked_tokens(&h_final, &pub_obs.spatial, 91, d);
            let tok_chi_mid = pool_masked_tokens(&h_final, &pub_obs.spatial, 92, d);
            let tok_chi_high = pool_masked_tokens(&h_final, &pub_obs.spatial, 93, d);
            let tok_kan = pool_masked_tokens(&h_final, &pub_obs.spatial, 94, d);
            let tok_reach = pool_masked_tokens(&h_final, &pub_obs.spatial, 95, d);

            let mut tok_yaochuu = vec![0.0f32; d];
            for &yi in &Tile34::YAOCHUU_INDICES {
                let t = yi as usize;
                for c in 0..d {
                    tok_yaochuu[c] += h_final[t * d + c] / 13.0;
                }
            }

            let chi_w1 = self.p("v2.act_eq.chi_fc1.weight");
            let chi_b1 = self.p("v2.act_eq.chi_fc1.bias");
            let chi_w2 = self.p("v2.act_eq.chi_fc2.weight");
            let chi_b2 = self.p("v2.act_eq.chi_fc2.bias");
            let mut triple_3d = vec![0.0f32; 3 * d];
            let mut eq_mid = vec![0.0f32; mid_p];

            for (act_id, partner_tok) in [
                (38usize, &tok_chi_low),
                (39usize, &tok_chi_mid),
                (40usize, &tok_chi_high),
            ] {
                triple_3d[0..d].copy_from_slice(&tok_target);
                triple_3d[d..2 * d].copy_from_slice(partner_tok);
                triple_3d[2 * d..3 * d].copy_from_slice(&h_ctx);
                linear_into(chi_w1, Some(chi_b1), &triple_3d, &mut eq_mid);
                for v in &mut eq_mid {
                    *v = silu(*v);
                }
                linear_into(chi_w2, Some(chi_b2), &eq_mid, &mut out_1);
                policy_logits[act_id] += out_1[0];
            }

            let oth_w1 = self.p("v2.act_eq.other_fc1.weight");
            let oth_b1 = self.p("v2.act_eq.other_fc1.bias");
            let oth_w2 = self.p("v2.act_eq.other_fc2.weight");
            let oth_b2 = self.p("v2.act_eq.other_fc2.bias");
            for (slot, (act_id, assoc_tok)) in [
                (37usize, &tok_reach),
                (41usize, &tok_target),
                (42usize, &tok_kan),
                (43usize, &tok_target),
                (44usize, &tok_yaochuu),
                (45usize, &tok_target),
            ]
            .into_iter()
            .enumerate()
            {
                pair_2d[0..d].copy_from_slice(assoc_tok);
                pair_2d[d..2 * d].copy_from_slice(&h_ctx);
                linear_into(oth_w1, Some(oth_b1), &pair_2d, &mut eq_mid);
                for v in &mut eq_mid {
                    *v = silu(*v);
                }
                let row = &oth_w2[slot * mid_p..(slot + 1) * mid_p];
                let mut acc = oth_b2[slot];
                for c in 0..mid_p {
                    acc += row[c] * eq_mid[c];
                }
                policy_logits[act_id] += acc;
            }
        }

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
        if is_v2 {
            let mut v_res = [0.0f32; 4];
            linear_into(
                self.p("v2.cond.value_residual.weight"),
                None,
                &e_cond,
                &mut v_res,
            );
            for r in 0..4 {
                v_raw[r] += v_res[r];
            }
        }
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

        // 5. Optional v2 `TableValueHead`, `HL-Gauss` 51-bin point delta EV, and Residual Oracle Critic
        let (table_v_dp, table_expected_utility, kyoku_delta_ev) = if is_v2 {
            let tv = self.eval_table_value_single(&pub_obs.table_obs, &e_cond);
            let tu = rank_weights.0[0] * tv[0]
                + rank_weights.0[1] * tv[1]
                + rank_weights.0[2] * tv[2]
                + rank_weights.0[3] * tv[3];

            linear_into(
                self.p("v2.hl_gauss.fc1.weight"),
                Some(self.p("v2.hl_gauss.fc1.bias")),
                &h_pool,
                &mut sp_mid,
            );
            for v in &mut sp_mid {
                *v = silu(*v);
            }
            let mut hlg_logits = [0.0f32; HL_GAUSS_BINS];
            linear_into(
                self.p("v2.hl_gauss.fc2.weight"),
                Some(self.p("v2.hl_gauss.fc2.bias")),
                &sp_mid,
                &mut hlg_logits,
            );
            softmax_inplace(&mut hlg_logits);
            let mut ev_pts = 0.0f32;
            for (k, &pk) in hlg_logits.iter().enumerate() {
                ev_pts += pk * hl_gauss_bin_center(k);
            }
            (tv, tu, ev_pts)
        } else {
            ([0.0f32; 4], 0.0f32, 0.0f32)
        };

        let oracle_v_dp = if is_v2 && cfg.has_oracle_critic {
            ora_obs.map(|ora| self.forward_oracle_critic(ora, &h_final, &e_cond, &v_dp))
        } else {
            None
        };

        InferenceOutput {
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
            kyoku_delta_ev,
            oracle_v_dp,
        }
    }

    #[allow(clippy::needless_range_loop)]
    fn forward_oracle_critic(
        &self,
        ora: &HandsOnlyOracleObs,
        h_final: &[f32],
        e_cond: &[f32],
        v_dp_public: &[f32; 4],
    ) -> [f32; 4] {
        let cfg = &self.weights.config;
        let d = cfg.d_model;
        let od = cfg.oracle_dim;
        let cd = cfg.cond_dim;

        let tp_w = self.p("v2.oracle_critic.tile_proj.weight");
        let tp_b = self.p("v2.oracle_critic.tile_proj.bias");
        let gp_w = self.p("v2.oracle_critic.glob_proj.weight");
        let gp_b = self.p("v2.oracle_critic.glob_proj.bias");
        let fuse_w = self.p("v2.oracle_critic.fuse_fc1.weight");
        let fuse_b = self.p("v2.oracle_critic.fuse_fc1.bias");
        let fuse_nw = self.p("v2.oracle_critic.fuse_norm.weight");

        let mut o_tok = vec![0.0f32; od];
        let mut fuse_in = vec![0.0f32; d + od];
        let mut fuse_raw = vec![0.0f32; od];
        let mut fuse_normed = vec![0.0f32; od];
        let mut mean_tiles = vec![0.0f32; od];
        let mut col_ora = [0.0f32; 24];

        for t in 0..34usize {
            for ch in 0..cfg.c_ora() {
                col_ora[ch] = ora.spatial[ch * NUM_TILE_TOKENS + t];
            }
            linear_into(tp_w, Some(tp_b), &col_ora[..cfg.c_ora()], &mut o_tok);
            fuse_in[0..d].copy_from_slice(&h_final[t * d..(t + 1) * d]);
            fuse_in[d..d + od].copy_from_slice(&o_tok);
            linear_into(fuse_w, Some(fuse_b), &fuse_in, &mut fuse_raw);
            rmsnorm_into(
                &fuse_raw,
                fuse_nw,
                None,
                None,
                cfg.rms_eps,
                &mut fuse_normed,
            );
            for c in 0..od {
                mean_tiles[c] += silu(fuse_normed[c]) / 34.0;
            }
        }

        linear_into(gp_w, Some(gp_b), &ora.global, &mut o_tok);
        fuse_in[0..d].copy_from_slice(&h_final[34 * d..35 * d]);
        fuse_in[d..d + od].copy_from_slice(&o_tok);
        linear_into(fuse_w, Some(fuse_b), &fuse_in, &mut fuse_raw);
        rmsnorm_into(
            &fuse_raw,
            fuse_nw,
            None,
            None,
            cfg.rms_eps,
            &mut fuse_normed,
        );
        for v in &mut fuse_normed {
            *v = silu(*v);
        }

        let mut head_in = vec![0.0f32; 2 * od + cd];
        head_in[0..od].copy_from_slice(&mean_tiles);
        head_in[od..2 * od].copy_from_slice(&fuse_normed);
        head_in[2 * od..2 * od + cd].copy_from_slice(e_cond);

        let mut h1 = vec![0.0f32; od];
        linear_into(
            self.p("v2.oracle_critic.head_fc1.weight"),
            Some(self.p("v2.oracle_critic.head_fc1.bias")),
            &head_in,
            &mut h1,
        );
        for v in &mut h1 {
            *v = silu(*v);
        }
        let mut raw4 = [0.0f32; 4];
        linear_into(
            self.p("v2.oracle_critic.head_fc2.weight"),
            Some(self.p("v2.oracle_critic.head_fc2.bias")),
            &h1,
            &mut raw4,
        );
        let m = 0.25 * (raw4[0] + raw4[1] + raw4[2] + raw4[3]);
        [
            v_dp_public[0] + (raw4[0] - m),
            v_dp_public[1] + (raw4[1] - m),
            v_dp_public[2] + (raw4[2] - m),
            v_dp_public[3] + (raw4[3] - m),
        ]
    }
}

fn pool_masked_tokens(
    h_final: &[f32],
    pub_spatial: &[f32; PUBLIC_SPATIAL_FLOATS],
    ch_idx: usize,
    d: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; d];
    let mut cnt = 0.0f32;
    let base = ch_idx * NUM_TILE_TOKENS;
    for t in 0..NUM_TILE_TOKENS {
        let m = pub_spatial[base + t];
        if m > 0.5 {
            cnt += 1.0;
            let src = &h_final[t * d..(t + 1) * d];
            for c in 0..d {
                out[c] += src[c];
            }
        }
    }
    if cnt > 0.0 {
        for v in &mut out {
            *v /= cnt;
        }
    }
    out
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
