// C++20 libtorch (<torch/torch.h>) BF16/FP32 forward, autograd, and LLRD AdamW engine for Janri.
// Strict numerical invariant: all reductions (RMSNorm, QK-RMSNorm, Softmax, LogSoftmax, ValueHead mean-centering,
// and losses) execute in FP32 (`torch::kFloat32`), while matmuls/convs run in `BF16` (CUDA) or `FP32` (CPU).

#include <torch/torch.h>
#include <c10/core/DeviceGuard.h>
#ifdef JANRI_HAS_CUDA_GRAPH
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifndef _WIN32
#include <dlfcn.h>
#endif
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace F = torch::nn::functional;

namespace {

static std::once_flag g_torch_threads_once;
static std::once_flag g_torch_cuda_dlopen_once;

bool is_cuda_env_disabled() {
    const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES");
    if (cvd == nullptr) {
        return false;
    }
    while (*cvd == ' ' || *cvd == '\t') {
        ++cvd;
    }
    return (cvd[0] == '\0') || (std::strcmp(cvd, "-1") == 0);
}

// Modern GNU `ld --as-needed` strips `libtorch_cuda.so` from downstream Rust binary `DT_NEEDED`
// entries because `libtorch_cuda.so` registers CUDA dispatch kernels via static constructors without
// direct symbol calls from C++. Explicitly `dlopen`ing `libc10_cuda.so` + `libtorch_cuda.so` with
// `RTLD_GLOBAL` guarantees CUDA/cuBLAS/cuDNN BF16 kernel registration across all binaries while
// resolving `$ORIGIN/../../nvidia/*/lib` `RUNPATH` entries automatically.
void ensure_cuda_backend_loaded() {
    if (is_cuda_env_disabled()) {
        return;
    }
#ifndef _WIN32
    std::call_once(g_torch_cuda_dlopen_once, []() {
#ifdef JANRI_TORCH_LIB_DIR
        const std::string base(JANRI_TORCH_LIB_DIR);
        const std::string c10_cuda_path = base + "/libc10_cuda.so";
        const std::string torch_cuda_path = base + "/libtorch_cuda.so";
        if (dlopen(c10_cuda_path.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
            dlopen("libc10_cuda.so", RTLD_NOW | RTLD_GLOBAL);
        }
        if (dlopen(torch_cuda_path.c_str(), RTLD_NOW | RTLD_GLOBAL) == nullptr) {
            dlopen("libtorch_cuda.so", RTLD_NOW | RTLD_GLOBAL);
        }
#else
        dlopen("libc10_cuda.so", RTLD_NOW | RTLD_GLOBAL);
        dlopen("libtorch_cuda.so", RTLD_NOW | RTLD_GLOBAL);
#endif
    });
#endif
}

void init_torch_threads_once() {
    std::call_once(g_torch_threads_once, []() {
        const char* omp = std::getenv("OMP_NUM_THREADS");
        const char* th = std::getenv("TORCH_NUM_THREADS");
        if ((omp == nullptr || omp[0] == '\0') && (th == nullptr || th[0] == '\0')) {
            at::set_num_threads(1);
        }
        at::globalContext().setAllowTF32CuBLAS(true);
        at::globalContext().setAllowTF32CuDNN(true);
        at::globalContext().setBenchmarkCuDNN(true);
    });
}

constexpr int kNumTiles = 34;
constexpr int kSeqLen = 35;
constexpr int kNumActions = 46;
constexpr int kNumGraphRels = 11;
constexpr int kMaxEvents = 128;
constexpr int kHlGaussBins = 51;
constexpr float kHlGaussMinPts = -32000.0f;
constexpr float kHlGaussMaxPts = 32000.0f;
constexpr float kHlGaussStepPts = 1280.0f;
constexpr float kHlGaussSigmaPts = 960.0f;
constexpr float kLnWaitPosWeight = 1.7917595f;

static const int64_t kYaochuuIdx[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
static const int64_t kFiveIdx[3] = {4, 13, 22};

void build_static_indices(
    torch::Device dev,
    torch::Tensor& out_role_idx,
    torch::Tensor& out_rel_flat,
    torch::Tensor& out_yaochuu,
    torch::Tensor& out_five_idx,
    torch::Tensor& out_ev_self_rel_34x34,
    torch::Tensor& out_ev_cross_rel_35x34,
    torch::Tensor& out_hlg_centers,
    torch::Tensor& out_hlg_edges
) {
    int64_t roles[kNumTiles];
    for (int t = 0; t < kNumTiles; ++t) {
        roles[t] = (t < 27) ? (t % 9) : (9 + (t - 27));
    }
    out_role_idx = torch::from_blob(roles, {kNumTiles}, torch::kInt64).clone().to(dev);

    int64_t rels[kSeqLen * kSeqLen];
    for (int i = 0; i < kSeqLen; ++i) {
        for (int j = 0; j < kSeqLen; ++j) {
            int64_t r = 10;
            if (i == 34 && j == 34) r = 1;
            else if (i < 34 && j == 34) r = 2;
            else if (i == 34 && j < 34) r = 3;
            else if (i == j) r = 0;
            else if (i < 27 && j < 27) {
                int si = i / 9, sj = j / 9, ri = i % 9, rj = j % 9;
                if (si == sj) {
                    int diff = std::abs(ri - rj);
                    r = (diff == 1) ? 4 : (diff == 2) ? 5 : (diff == 3) ? 6 : 7;
                } else if (ri == rj) {
                    r = 8;
                }
            } else if (i >= 27 && j >= 27) {
                r = 9;
            }
            rels[i * kSeqLen + j] = r;
        }
    }
    out_rel_flat = torch::from_blob(rels, {kSeqLen * kSeqLen}, torch::kInt64).clone().to(dev);
    out_yaochuu = torch::from_blob(const_cast<int64_t*>(kYaochuuIdx), {13}, torch::kInt64).clone().to(dev);
    out_five_idx = torch::from_blob(const_cast<int64_t*>(kFiveIdx), {3}, torch::kInt64).clone().to(dev);

    int64_t self_rels[kNumTiles * kNumTiles];
    for (int i = 0; i < kNumTiles; ++i) {
        for (int j = 0; j < kNumTiles; ++j) {
            int64_t r = 21;
            if (i < 27 && j < 27) {
                if ((i / 9) == (j / 9)) {
                    r = (i % 9) - (j % 9) + 8; // 0..=16 signed rank diff!
                } else if ((i % 9) == (j % 9)) {
                    r = 17;
                } else {
                    r = 18;
                }
            } else if (i >= 27 && j >= 27) {
                r = (i == j) ? 19 : 20;
            }
            self_rels[i * kNumTiles + j] = r;
        }
    }
    out_ev_self_rel_34x34 = torch::from_blob(self_rels, {kNumTiles, kNumTiles}, torch::kInt64).clone().to(dev);

    int64_t cross_rels[kSeqLen * kNumTiles];
    for (int q = 0; q < kSeqLen; ++q) {
        for (int j = 0; j < kNumTiles; ++j) {
            int64_t r = 23;
            if (q == 34) {
                r = (j < 27) ? 21 : 22;
            } else if (q < 27 && j < 27) {
                if ((q / 9) == (j / 9)) {
                    r = (q % 9) - (j % 9) + 8; // 0..=16 signed rank diff!
                } else if ((q % 9) == (j % 9)) {
                    r = 17;
                } else {
                    r = 18;
                }
            } else if (q >= 27 && j >= 27) {
                r = (q == j) ? 19 : 20;
            }
            cross_rels[q * kNumTiles + j] = r;
        }
    }
    out_ev_cross_rel_35x34 = torch::from_blob(cross_rels, {kSeqLen, kNumTiles}, torch::kInt64).clone().to(dev);

    float centers[kHlGaussBins];
    for (int k = 0; k < kHlGaussBins; ++k) {
        centers[k] = kHlGaussMinPts + static_cast<float>(k) * kHlGaussStepPts;
    }
    out_hlg_centers = torch::from_blob(centers, {kHlGaussBins}, torch::kFloat32).clone().to(dev);

    float edges[kHlGaussBins - 1];
    for (int k = 0; k < kHlGaussBins - 1; ++k) {
        edges[k] = kHlGaussMinPts + (static_cast<float>(k) + 0.5f) * kHlGaussStepPts;
    }
    out_hlg_edges = torch::from_blob(edges, {kHlGaussBins - 1}, torch::kFloat32).clone().to(dev);
}

inline torch::Tensor rmsnorm_fp32(
    const torch::Tensor& x,
    const torch::Tensor& weight_fp32,
    const c10::optional<torch::Tensor>& gamma_add_fp32,
    const c10::optional<torch::Tensor>& beta_add_fp32,
    double eps,
    torch::ScalarType out_dtype
) {
    const int64_t norm_dim = x.size(-1);
    if (!gamma_add_fp32.has_value() && !beta_add_fp32.has_value()) {
        if (x.scalar_type() == out_dtype) {
            auto w = (weight_fp32.scalar_type() == out_dtype) ? weight_fp32 : weight_fp32.to(out_dtype);
            return at::rms_norm(x, {norm_dim}, w, eps);
        }
        auto x32 = (x.scalar_type() == torch::kFloat32) ? x : x.to(torch::kFloat32);
        return at::rms_norm(x32, {norm_dim}, weight_fp32, eps).to(out_dtype);
    }
    auto x32 = (x.scalar_type() == torch::kFloat32) ? x : x.to(torch::kFloat32);
    auto normed = at::rms_norm(x32, {norm_dim}, weight_fp32, eps);
    normed = normed * (1.0f + gamma_add_fp32.value()) + beta_add_fp32.value();
    return (normed.scalar_type() == out_dtype) ? normed : normed.to(out_dtype);
}

struct BlockHandles {
    int conv_norm_w, dw_w, honor_w, honor_sc, gg_w, gg_b, pw_w, ls_conv;
    int attn_norm_w, qw, kw, vw, ow, qn_w, kn_w, rel_bias, ls_attn;
    int ffn_norm_w, wg, wu, wd, ls_ffn;
    int v2_gb_w = -1;
};

struct EventLayerHandles {
    int attn_norm_w, qw, kw, vw, ow, qn_w, kn_w, rel_bias, same_actor_bias, ls_attn;
    int ffn_norm_w, wg, wu, wd, ls_ffn;
};

struct TorchEngineImpl {
    int d_model;
    int num_layers;
    int num_heads;
    int head_dim;
    int ffn_dim;
    int num_pool_queries;
    int pool_value_dim;
    int pool_dim;
    int cond_dim;
    int oracle_dim;
    int event_dim = 192;
    int num_event_layers = 2;
    int num_event_heads = 3;
    int event_head_dim = 64;
    int event_ffn_dim = 384;
    double rms_eps;
    double eb_lambda_shrink;
    double wait_pos_weight = 6.0;
    float ln_wait_pos_weight = kLnWaitPosWeight;
    bool is_v2;
    bool has_oracle_critic;
    bool is_train = true;
    torch::Device device;
    torch::ScalarType compute_dtype;

    std::vector<torch::Tensor> master_params;     // Always FP32 (`requires_grad == is_train`)
    std::vector<torch::Tensor> bf16_infer_params; // Pre-cast BF16 weights for read-only (`!is_train`) GPU engines
    std::vector<torch::Tensor> ema_params;        // Allocated only when `is_train == true`
    std::vector<torch::Tensor> exp_avg;           // Allocated only when `is_train == true`
    std::vector<torch::Tensor> exp_avg_sq;        // Allocated only when `is_train == true`
    std::vector<double> param_lr_mult;
    std::vector<double> param_wd;
    std::vector<int64_t> param_step;              // Per-parameter AdamW step counter (prevents freeze/unfreeze bc2 shock!)

    std::unordered_map<std::string, int> name_map;
    torch::Tensor role_idx_34;
    torch::Tensor rel_flat_1225;
    torch::Tensor yaochuu_idx_13;
    torch::Tensor five_idx_3;
    torch::Tensor ev_self_rel_34x34;
    torch::Tensor ev_cross_rel_35x34;
    torch::Tensor hlg_centers_51;
    torch::Tensor hlg_edges_50;
    torch::Tensor wait_pw_tensor;

#ifdef JANRI_HAS_CUDA_GRAPH
    struct SlCudaGraphState {
        bool captured = false;
        int64_t B = 0;
        bool has_owns = false;
        float value_loss_coef = 0.0f;
        float wait_loss_coef = 0.0f;
        c10::optional<at::cuda::CUDAStream> stream;
        std::unique_ptr<at::cuda::CUDAGraph> graph;
        torch::Tensor g_sp, g_gl, g_dw, g_mask, g_pol, g_vdp, g_wait, g_own, g_metrics4;
    } sl_graph;

    struct RlCudaGraphState {
        bool captured = false;
        bool capture_failed = false;
        int64_t B = 0;
        bool has_ora = false;
        bool has_v2_sp = false;
        bool has_v2_gl = false;
        bool has_tbl = false;
        bool has_ev = false;
        bool has_term_vdp = false;
        bool has_kyoku_delta = false;
        bool has_kyoku_weights = false;
        c10::optional<at::cuda::CUDAStream> stream;
        std::unique_ptr<at::cuda::CUDAGraph> graph;
        // Device static graph buffers
        torch::Tensor g_sp, g_gl, g_dw, g_rw, g_mask, g_act, g_old_lp, g_ref_lp;
        torch::Tensor g_adv, g_raw_adv, g_vdp, g_active, g_kl_active, g_scalars4;
        torch::Tensor g_osp, g_ogl, g_v2sp, g_v2gl, g_tbl, g_ev_tok_i32, g_ev_len_u8;
        torch::Tensor g_term_vdp, g_kdelta, g_kweight, g_metrics8;
        // Pinned host staging buffers for zero-driver-stall async PCIe H2D DMA
        torch::Tensor h_sp, h_gl, h_dw, h_rw, h_mask, h_act, h_old_lp, h_ref_lp;
        torch::Tensor h_adv, h_raw_adv, h_vdp, h_active, h_kl_active, h_scalars4;
        torch::Tensor h_osp, h_ogl, h_v2sp, h_v2gl, h_tbl, h_ev_tok_i32, h_ev_len_u8;
        torch::Tensor h_term_vdp, h_kdelta, h_kweight;
    } rl_graph;

    void reset_sl_cuda_graph() {
        if (sl_graph.captured) {
            c10::OptionalDeviceGuard dev_guard(device);
            if (device.is_cuda()) {
                torch::cuda::synchronize(device.index());
            }
            sl_graph.graph.reset();
            sl_graph = SlCudaGraphState{};
            for (auto& p : master_params) {
                if (p.grad().defined()) {
                    p.mutable_grad().reset();
                }
            }
        }
    }

    void reset_rl_cuda_graph() {
        if (rl_graph.captured) {
            c10::OptionalDeviceGuard dev_guard(device);
            if (device.is_cuda()) {
                torch::cuda::synchronize(device.index());
            }
            rl_graph.graph.reset();
            rl_graph = RlCudaGraphState{};
            for (auto& p : master_params) {
                if (p.grad().defined()) {
                    p.mutable_grad().reset();
                }
            }
        }
    }
#else
    void reset_sl_cuda_graph() {}
    void reset_rl_cuda_graph() {}
#endif

    // Indexed parameter handles
    int stem_tp_w, stem_tp_b, stem_role_emb, stem_tn_w;
    int stem_g1_w, stem_g1_b, stem_g2_w, stem_g2_b, stem_gn_w;
    std::vector<BlockHandles> blocks;
    int final_norm_w, pool_q, pool_kw, pool_vw, pool_ow, pool_ob, pool_on_w;

    int pol_ctx_w, pol_ctx_b, pol_dw1, pol_db1, pol_dw2, pol_db2;
    int pol_kw1, pol_kb1, pol_kw2, pol_kb2;
    int pol_aw1, pol_ab1, pol_aw2, pol_ab2;
    int pol_sw1, pol_sb1, pol_sw2, pol_sb2;

    int val_w1, val_b1, val_w2, val_b2;
    int adv_ctx_w, adv_ctx_b, adv_tw1, adv_tb1, adv_tw2, adv_tb2, adv_aka_b, adv_sw1, adv_sb1, adv_sw2, adv_sb2;
    int aux_ctx_w, aux_ctx_b, aux_w1, aux_b1, aux_w2, aux_b2;

    // v2 handles
    int v2_cond_fc1_w = -1, v2_fp_w = -1, v2_val_res_w = -1;
    int v2_chi_w1 = -1, v2_chi_b1 = -1, v2_chi_w2 = -1, v2_chi_b2 = -1;
    int v2_oth_w1 = -1, v2_oth_b1 = -1, v2_oth_w2 = -1, v2_oth_b2 = -1;
    int v2_ex_tw1 = -1, v2_ex_tb1 = -1, v2_ex_tw2 = -1;
    int v2_ex_gw1 = -1, v2_ex_gb1 = -1, v2_ex_gw2 = -1;
    int v2_ev_ak_emb = -1, v2_ev_role_emb = -1, v2_ev_at_emb = -1, v2_ev_in_nw = -1;
    std::vector<EventLayerHandles> v2_ev_layers;
    int v2_ev_fn_w = -1, v2_ev_cqn_in_w = -1, v2_ev_cq_w = -1, v2_ev_ck_w = -1, v2_ev_cv_w = -1;
    int v2_ev_cqn_w = -1, v2_ev_ckn_w = -1, v2_ev_crb = -1, v2_ev_co_w = -1;
    int v2_tbl_w1 = -1, v2_tbl_b1 = -1, v2_tbl_nw1 = -1, v2_tbl_w2 = -1, v2_tbl_b2 = -1, v2_tbl_w3 = -1, v2_tbl_b3 = -1;
    int v2_hlg_w1 = -1, v2_hlg_b1 = -1, v2_hlg_w2 = -1, v2_hlg_b2 = -1;
    int v2_ora_tp_w = -1, v2_ora_tp_b = -1, v2_ora_gp_w = -1, v2_ora_gp_b = -1;
    int v2_ora_fw = -1, v2_ora_fb = -1, v2_ora_fnw = -1;
    int v2_ora_hw1 = -1, v2_ora_hb1 = -1, v2_ora_hw2 = -1, v2_ora_hb2 = -1;
    int v2_ora_hlg_w2 = -1, v2_ora_hlg_b2 = -1;

    // Optional multi-GPU data-parallel replicas (`train-v1-sl`, `train-v1-mpo`, and sharded `forward_infer`).
    std::vector<std::unique_ptr<TorchEngineImpl>> replicas;
    int cached_large_vram_32g = -1;

    TorchEngineImpl() : device(torch::kCPU), compute_dtype(torch::kFloat32) {}

    bool is_large_vram_device() {
        if (cached_large_vram_32g >= 0) {
            return cached_large_vram_32g != 0;
        }
#ifdef JANRI_HAS_CUDA_GRAPH
        if (device.is_cuda()) {
            c10::cuda::CUDAGuard guard(device);
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
                // Use 28 GiB threshold so 32 GB GPUs (e.g. RTX 5090 reporting ~31.4-31.8 GiB
                // usable VRAM after driver carveout) qualify alongside 40-96 GB GPUs.
                cached_large_vram_32g =
                    (total_bytes >= (static_cast<size_t>(28) << 30)) ? 1 : 0;
                return cached_large_vram_32g != 0;
            }
        }
#endif
        cached_large_vram_32g = 0;
        return false;
    }

    void broadcast_params_to_replicas() {
        if (replicas.empty()) {
            return;
        }
        torch::NoGradGuard no_grad;
        auto sync_one = [this](TorchEngineImpl* rep) {
            c10::OptionalDeviceGuard rep_guard(rep->device);
            const size_t n = master_params.size();
            for (size_t i = 0; i < n; ++i) {
                rep->master_params[i].copy_(master_params[i].detach(), /*non_blocking=*/false);
                if (!rep->bf16_infer_params.empty()) {
                    rep->bf16_infer_params[i].copy_(rep->master_params[i].to(rep->compute_dtype));
                }
            }
        };
        if (replicas.size() == 1) {
            sync_one(replicas[0].get());
        } else {
            std::vector<std::thread> workers;
            workers.reserve(replicas.size());
            for (auto& rep : replicas) {
                workers.emplace_back(sync_one, rep.get());
            }
            for (auto& th : workers) {
                th.join();
            }
        }
    }

    int idx(const std::string& name) const {
        auto it = name_map.find(name);
        TORCH_CHECK(it != name_map.end(), "Missing parameter in TorchEngineImpl: ", name);
        return it->second;
    }

    inline torch::Tensor pc(int i) const {
        if (compute_dtype == torch::kFloat32) {
            return master_params[i];
        }
        if (!bf16_infer_params.empty()) {
            return bf16_infer_params[i];
        }
        return master_params[i].to(compute_dtype);
    }

    inline const torch::Tensor& pf(int i) const {
        return master_params[i];
    }

    void bind_handles() {
        stem_tp_w = idx("stem.tile_proj.weight");
        stem_tp_b = idx("stem.tile_proj.bias");
        stem_role_emb = idx("stem.tile_role_emb");
        stem_tn_w = idx("stem.tile_norm.weight");
        stem_g1_w = idx("stem.global_fc1.weight");
        stem_g1_b = idx("stem.global_fc1.bias");
        stem_g2_w = idx("stem.global_fc2.weight");
        stem_g2_b = idx("stem.global_fc2.bias");
        stem_gn_w = idx("stem.global_norm.weight");

        blocks.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            std::string p = "blocks." + std::to_string(l);
            auto& b = blocks[l];
            b.conv_norm_w = idx(p + ".conv_norm.weight");
            b.dw_w = idx(p + ".conv.dw_weight");
            b.honor_w = idx(p + ".conv.honor_weight");
            b.honor_sc = idx(p + ".conv.honor_scale");
            b.gg_w = idx(p + ".conv.global_gate.weight");
            b.gg_b = idx(p + ".conv.global_gate.bias");
            b.pw_w = idx(p + ".conv.pw_proj.weight");
            b.ls_conv = idx(p + ".ls_conv");

            b.attn_norm_w = idx(p + ".attn_norm.weight");
            b.qw = idx(p + ".attn.q_proj.weight");
            b.kw = idx(p + ".attn.k_proj.weight");
            b.vw = idx(p + ".attn.v_proj.weight");
            b.ow = idx(p + ".attn.o_proj.weight");
            b.qn_w = idx(p + ".attn.q_norm.weight");
            b.kn_w = idx(p + ".attn.k_norm.weight");
            b.rel_bias = idx(p + ".attn.rel_bias");
            b.ls_attn = idx(p + ".ls_attn");

            b.ffn_norm_w = idx(p + ".ffn_norm.weight");
            b.wg = idx(p + ".ffn.w_gate.weight");
            b.wu = idx(p + ".ffn.w_up.weight");
            b.wd = idx(p + ".ffn.w_down.weight");
            b.ls_ffn = idx(p + ".ls_ffn");

            if (is_v2) {
                b.v2_gb_w = idx("v2.cond.blocks." + std::to_string(l) + ".gamma_beta.weight");
            }
        }

        final_norm_w = idx("final_norm.weight");
        pool_q = idx("pool.queries");
        pool_kw = idx("pool.k_proj.weight");
        pool_vw = idx("pool.v_proj.weight");
        pool_ow = idx("pool.out_proj.weight");
        pool_ob = idx("pool.out_proj.bias");
        pool_on_w = idx("pool.out_norm.weight");

        pol_ctx_w = idx("policy.ctx_proj.weight");
        pol_ctx_b = idx("policy.ctx_proj.bias");
        pol_dw1 = idx("policy.discard_fc1.weight");
        pol_db1 = idx("policy.discard_fc1.bias");
        pol_dw2 = idx("policy.discard_fc2.weight");
        pol_db2 = idx("policy.discard_fc2.bias");
        pol_kw1 = idx("policy.kan_select_fc1.weight");
        pol_kb1 = idx("policy.kan_select_fc1.bias");
        pol_kw2 = idx("policy.kan_select_fc2.weight");
        pol_kb2 = idx("policy.kan_select_fc2.bias");
        pol_aw1 = idx("policy.aka_fc1.weight");
        pol_ab1 = idx("policy.aka_fc1.bias");
        pol_aw2 = idx("policy.aka_fc2.weight");
        pol_ab2 = idx("policy.aka_fc2.bias");
        pol_sw1 = idx("policy.special_fc1.weight");
        pol_sb1 = idx("policy.special_fc1.bias");
        pol_sw2 = idx("policy.special_fc2.weight");
        pol_sb2 = idx("policy.special_fc2.bias");

        val_w1 = idx("value.fc1.weight");
        val_b1 = idx("value.fc1.bias");
        val_w2 = idx("value.fc2.weight");
        val_b2 = idx("value.fc2.bias");

        adv_ctx_w = idx("adv.ctx_proj.weight");
        adv_ctx_b = idx("adv.ctx_proj.bias");
        adv_tw1 = idx("adv.tile_fc1.weight");
        adv_tb1 = idx("adv.tile_fc1.bias");
        adv_tw2 = idx("adv.tile_fc2.weight");
        adv_tb2 = idx("adv.tile_fc2.bias");
        adv_aka_b = idx("adv.aka_bias");
        adv_sw1 = idx("adv.special_fc1.weight");
        adv_sb1 = idx("adv.special_fc1.bias");
        adv_sw2 = idx("adv.special_fc2.weight");
        adv_sb2 = idx("adv.special_fc2.bias");

        aux_ctx_w = idx("aux.ctx_proj.weight");
        aux_ctx_b = idx("aux.ctx_proj.bias");
        aux_w1 = idx("aux.fc1.weight");
        aux_b1 = idx("aux.fc1.bias");
        aux_w2 = idx("aux.fc2.weight");
        aux_b2 = idx("aux.fc2.bias");

        if (is_v2) {
            v2_cond_fc1_w = idx("v2.cond.fc1.weight");
            v2_fp_w = idx("v2.cond.final_and_pool.weight");
            v2_val_res_w = idx("v2.cond.value_residual.weight");
            v2_chi_w1 = idx("v2.act_eq.chi_fc1.weight");
            v2_chi_b1 = idx("v2.act_eq.chi_fc1.bias");
            v2_chi_w2 = idx("v2.act_eq.chi_fc2.weight");
            v2_chi_b2 = idx("v2.act_eq.chi_fc2.bias");
            v2_oth_w1 = idx("v2.act_eq.other_fc1.weight");
            v2_oth_b1 = idx("v2.act_eq.other_fc1.bias");
            v2_oth_w2 = idx("v2.act_eq.other_fc2.weight");
            v2_oth_b2 = idx("v2.act_eq.other_fc2.bias");

            v2_ex_tw1 = idx("v2.extra_stem.tile_fc1.weight");
            v2_ex_tb1 = idx("v2.extra_stem.tile_fc1.bias");
            v2_ex_tw2 = idx("v2.extra_stem.tile_fc2.weight");
            v2_ex_gw1 = idx("v2.extra_stem.glob_fc1.weight");
            v2_ex_gb1 = idx("v2.extra_stem.glob_fc1.bias");
            v2_ex_gw2 = idx("v2.extra_stem.glob_fc2.weight");

            v2_ev_ak_emb = idx("v2.event_enc.actor_kind_emb");
            v2_ev_role_emb = idx("v2.event_enc.role_emb");
            v2_ev_at_emb = idx("v2.event_enc.aka_turn_emb");
            v2_ev_in_nw = idx("v2.event_enc.in_norm.weight");
            v2_ev_layers.resize(num_event_layers);
            for (int el = 0; el < num_event_layers; ++el) {
                std::string ep = "v2.event_enc.layers." + std::to_string(el);
                auto& eh_ref = v2_ev_layers[el];
                eh_ref.attn_norm_w = idx(ep + ".attn_norm.weight");
                eh_ref.qw = idx(ep + ".q_proj.weight");
                eh_ref.kw = idx(ep + ".k_proj.weight");
                eh_ref.vw = idx(ep + ".v_proj.weight");
                eh_ref.ow = idx(ep + ".o_proj.weight");
                eh_ref.qn_w = idx(ep + ".q_norm.weight");
                eh_ref.kn_w = idx(ep + ".k_norm.weight");
                eh_ref.rel_bias = idx(ep + ".rel_bias");
                eh_ref.same_actor_bias = idx(ep + ".same_actor_bias");
                eh_ref.ls_attn = idx(ep + ".ls_attn");
                eh_ref.ffn_norm_w = idx(ep + ".ffn_norm.weight");
                eh_ref.wg = idx(ep + ".w_gate.weight");
                eh_ref.wu = idx(ep + ".w_up.weight");
                eh_ref.wd = idx(ep + ".w_down.weight");
                eh_ref.ls_ffn = idx(ep + ".ls_ffn");
            }
            v2_ev_fn_w = idx("v2.event_enc.final_norm.weight");
            v2_ev_cqn_in_w = idx("v2.event_enc.cross_q_norm_in.weight");
            v2_ev_cq_w = idx("v2.event_enc.cross_q_proj.weight");
            v2_ev_ck_w = idx("v2.event_enc.cross_k_proj.weight");
            v2_ev_cv_w = idx("v2.event_enc.cross_v_proj.weight");
            v2_ev_cqn_w = idx("v2.event_enc.cross_qn.weight");
            v2_ev_ckn_w = idx("v2.event_enc.cross_kn.weight");
            v2_ev_crb = idx("v2.event_enc.cross_rel_bias");
            v2_ev_co_w = idx("v2.event_enc.cross_out.weight");

            v2_tbl_w1 = idx("v2.table_value.fc1.weight");
            v2_tbl_b1 = idx("v2.table_value.fc1.bias");
            v2_tbl_nw1 = idx("v2.table_value.norm1.weight");
            v2_tbl_w2 = idx("v2.table_value.fc2.weight");
            v2_tbl_b2 = idx("v2.table_value.fc2.bias");
            v2_tbl_w3 = idx("v2.table_value.fc3.weight");
            v2_tbl_b3 = idx("v2.table_value.fc3.bias");

            v2_hlg_w1 = idx("v2.hl_gauss.fc1.weight");
            v2_hlg_b1 = idx("v2.hl_gauss.fc1.bias");
            v2_hlg_w2 = idx("v2.hl_gauss.fc2.weight");
            v2_hlg_b2 = idx("v2.hl_gauss.fc2.bias");

            if (has_oracle_critic) {
                v2_ora_tp_w = idx("v2.oracle_critic.tile_proj.weight");
                v2_ora_tp_b = idx("v2.oracle_critic.tile_proj.bias");
                v2_ora_gp_w = idx("v2.oracle_critic.glob_proj.weight");
                v2_ora_gp_b = idx("v2.oracle_critic.glob_proj.bias");
                v2_ora_fw = idx("v2.oracle_critic.fuse_fc1.weight");
                v2_ora_fb = idx("v2.oracle_critic.fuse_fc1.bias");
                v2_ora_fnw = idx("v2.oracle_critic.fuse_norm.weight");
                v2_ora_hw1 = idx("v2.oracle_critic.head_fc1.weight");
                v2_ora_hb1 = idx("v2.oracle_critic.head_fc1.bias");
                v2_ora_hw2 = idx("v2.oracle_critic.head_fc2.weight");
                v2_ora_hb2 = idx("v2.oracle_critic.head_fc2.bias");
                v2_ora_hlg_w2 = idx("v2.oracle_critic.hlg_fc2.weight");
                v2_ora_hlg_b2 = idx("v2.oracle_critic.hlg_fc2.bias");
            }
        }
    }

    torch::Tensor forward_table_value(
        const torch::Tensor& table_obs_in, // [B, 48] float32
        const torch::Tensor& e_cond_det    // [B, cd] float32 (detached)
    ) const {
        auto tin = torch::cat({table_obs_in, e_cond_det}, -1).to(compute_dtype); // [B, 48 + cd]
        auto h1_raw = F::linear(tin, pc(v2_tbl_w1), pc(v2_tbl_b1));
        auto h1 = torch::silu(rmsnorm_fp32(h1_raw, pf(v2_tbl_nw1), c10::nullopt, c10::nullopt, rms_eps, compute_dtype));
        auto h2 = torch::silu(F::linear(h1, pc(v2_tbl_w2), pc(v2_tbl_b2)));
        auto raw4 = F::linear(h2, pc(v2_tbl_w3), pc(v2_tbl_b3)).to(torch::kFloat32);
        return raw4 - raw4.mean(-1, /*keepdim=*/true);
    }

    struct ForwardTensors {
        torch::Tensor logits_fp32;          // [B, 46]
        torch::Tensor masked_log_probs_fp32;// [B, 46]
        torch::Tensor probs_fp32;           // [B, 46]
        torch::Tensor v_dp_fp32;            // [B, 4] (zero-sum!)
        torch::Tensor adv_fp32;             // [B, 46] (policy-centered & EB-shrunk)
        torch::Tensor wait_logits_fp32;     // [B, 3, 34]
        torch::Tensor own_logits_fp32;      // [B, 3, 34]
        torch::Tensor table_v_dp_fp32;      // [B, 4] (zero-sum!)
        torch::Tensor pub_hlg_logits_fp32;  // [B, 51]
        torch::Tensor kyoku_delta_ev_fp32;  // [B, 1]
        c10::optional<torch::Tensor> oracle_v_dp_fp32; // [B, 4]
        c10::optional<torch::Tensor> ora_hlg_logits_fp32; // [B, 51]
    };

    ForwardTensors forward(
        const torch::Tensor& pub_sp_in,   // [B, 96, 34] float32
        const torch::Tensor& pub_gl_in,   // [B, 64] float32
        const torch::Tensor& delta_w_in,  // [B, 4] float32
        const torch::Tensor& legal_mask_bool, // [B, 46] bool
        const c10::optional<torch::Tensor>& ora_sp_in, // [B, 24, 34]
        const c10::optional<torch::Tensor>& ora_gl_in, // [B, 24]
        bool detach_adv_backbone = false,
        bool need_adv = true,
        const c10::optional<torch::Tensor>& v2_sp_in = c10::nullopt, // [B, 24, 34] float32
        const c10::optional<torch::Tensor>& v2_gl_in = c10::nullopt, // [B, 32] float32
        const c10::optional<torch::Tensor>& ev_tok_in = c10::nullopt,// [B, L] int64
        const c10::optional<torch::Tensor>& ev_len_in = c10::nullopt,// [B] int64
        const c10::optional<torch::Tensor>& tbl_obs_in = c10::nullopt// [B, 48] float32
    ) const {
        const int64_t B = pub_sp_in.size(0);
        const int64_t D = d_model;
        const int64_t H = num_heads;
        const int64_t HD = head_dim;

        torch::Tensor e_cond_fp32;
        if (is_v2) {
            auto l1 = delta_w_in.abs().sum(-1, /*keepdim=*/true);
            auto in5 = torch::cat({delta_w_in, l1}, -1); // [B, 5] FP32
            e_cond_fp32 = torch::silu(F::linear(in5, pf(v2_cond_fc1_w))); // [B, cd] FP32
        }

        // ---- 1. InputStem ----
        // Use FP32 `F::embedding` so backward invokes shared-memory warp-reduced `embedding_dense_backward`
        // instead of serialized BF16 `index_select_backward` global atomicCAS contention!
        auto tiles_in = pub_sp_in.transpose(1, 2).contiguous().to(compute_dtype); // [B, 34, 96]
        auto role_e = F::embedding(role_idx_34, pf(stem_role_emb)).to(compute_dtype).unsqueeze(0); // [1, 34, D]
        auto tile_tok = F::linear(tiles_in, pc(stem_tp_w), pc(stem_tp_b)) + role_e;
        tile_tok = rmsnorm_fp32(tile_tok, pf(stem_tn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);

        auto g1 = torch::silu(F::linear(pub_gl_in.to(compute_dtype), pc(stem_g1_w), pc(stem_g1_b)));
        auto g2 = F::linear(g1, pc(stem_g2_w), pc(stem_g2_b)).unsqueeze(1); // [B, 1, D]
        auto glob_tok = rmsnorm_fp32(g2, pf(stem_gn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);

        auto seq = torch::cat({tile_tok, glob_tok}, 1); // [B, 35, D]

        // ---- 1b. Janri v2 Zero-Init V2ExtraStem & 128-Step Causal EventHistory ----
        if (is_v2) {
            auto ex_sp = v2_sp_in.has_value()
                ? v2_sp_in.value().transpose(1, 2).contiguous().to(compute_dtype)
                : torch::zeros({B, 34, 24}, torch::TensorOptions().dtype(compute_dtype).device(device));
            auto ex_gl = v2_gl_in.has_value()
                ? v2_gl_in.value().to(compute_dtype)
                : torch::zeros({B, 32}, torch::TensorOptions().dtype(compute_dtype).device(device));

            auto ex_t = F::linear(torch::silu(F::linear(ex_sp, pc(v2_ex_tw1), pc(v2_ex_tb1))), pc(v2_ex_tw2));
            auto ex_g = F::linear(torch::silu(F::linear(ex_gl, pc(v2_ex_gw1), pc(v2_ex_gb1))), pc(v2_ex_gw2)).unsqueeze(1);
            seq = seq + torch::cat({ex_t, ex_g}, 1);

            if (ev_tok_in.has_value() && ev_len_in.has_value() && ev_tok_in.value().size(1) > 0) {
                const auto& ev_tok = ev_tok_in.value(); // [B, L] int64
                const auto& ev_len = ev_len_in.value(); // [B] int64
                const int64_t L = ev_tok.size(1);
                const int64_t ED = event_dim;
                const int64_t EH = num_event_heads;
                const int64_t EHD = event_head_dim;

                auto rel_actor = ev_tok.bitwise_and(3);
                auto kind_id = ev_tok.bitwise_right_shift(2).bitwise_and(15).clamp_max(13);
                auto tile_idx = ev_tok.bitwise_right_shift(6).bitwise_and(63).clamp_max(33);
                auto is_aka = ev_tok.bitwise_right_shift(12).bitwise_and(1);
                auto turn_bucket = (ev_tok.bitwise_right_shift(13).bitwise_and(127).div(2, "trunc")).clamp_max(15);

                auto ak_idx = rel_actor * 14 + kind_id; // [B, L]
                auto r_idx = role_idx_34.index_select(0, tile_idx.reshape({B * L})).view({B, L});
                auto at_idx = is_aka * 16 + turn_bucket; // [B, L]

                auto raw_e = (F::embedding(ak_idx, pf(v2_ev_ak_emb))
                            + F::embedding(r_idx, pf(v2_ev_role_emb))
                            + F::embedding(at_idx, pf(v2_ev_at_emb))).to(compute_dtype);
                auto ev_seq = rmsnorm_fp32(raw_e, pf(v2_ev_in_nw), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);

                auto tile_oh = F::one_hot(tile_idx, 34).to(compute_dtype); // [B, L, 34]
                auto tile_oh_u1 = tile_oh.unsqueeze(1); // [B, 1, L, 34]
                auto tile_oh_t_u1 = tile_oh.transpose(1, 2).contiguous().unsqueeze(1); // [B, 1, 34, L]
                auto same_actor = (rel_actor.unsqueeze(2) == rel_actor.unsqueeze(1)).to(compute_dtype); // [B, L, L]

                auto idx_L = torch::arange(L, torch::TensorOptions().dtype(torch::kInt64).device(device));
                auto i_grid = idx_L.view({1, L, 1});
                auto j_grid = idx_L.view({1, 1, L});
                auto len_grid = ev_len.view({B, 1, 1});
                auto valid_self = (j_grid <= i_grid) & ((j_grid < len_grid) | (i_grid == j_grid)); // [B, L, L]

                const double ev_scale = 1.0 / std::sqrt(static_cast<double>(EHD));
                for (int el = 0; el < num_event_layers; ++el) {
                    const auto& el_h = v2_ev_layers[el];
                    auto u_ev = rmsnorm_fp32(ev_seq, pf(el_h.attn_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
                    auto qkv_w = torch::cat({pc(el_h.qw), pc(el_h.kw), pc(el_h.vw)}, 0);
                    auto qkv = F::linear(u_ev, qkv_w).chunk(3, -1);
                    auto qe = rmsnorm_fp32(qkv[0].view({B, L, EH, EHD}), pf(el_h.qn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);
                    auto ke = rmsnorm_fp32(qkv[1].view({B, L, EH, EHD}), pf(el_h.kn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);
                    auto ve = qkv[2].view({B, L, EH, EHD}).transpose(1, 2);

                    // Factorize `[B, EH, L, L]` relational bias via `[1, EH, 34, 34]` + two BF16 TensorCore GEMMs
                    // (`P @ T_eh @ P^T`), avoiding 10M+ `[B, L, L]` atomic collisions in `embedding_dense_backward`!
                    auto t_rel_34 = F::embedding(ev_self_rel_34x34, pf(el_h.rel_bias).t().contiguous())
                                        .permute({2, 0, 1})
                                        .contiguous()
                                        .to(compute_dtype)
                                        .unsqueeze(0); // [1, EH, 34, 34]
                    auto b_rel = torch::matmul(torch::matmul(tile_oh_u1, t_rel_34), tile_oh_t_u1); // [B, EH, L, L]
                    auto b_act = pc(el_h.same_actor_bias).view({1, EH, 1, 1}) * same_actor.unsqueeze(1);
                    auto bias_comb = b_rel + b_act;
                    auto attn_bias = torch::where(
                        valid_self.unsqueeze(1),
                        bias_comb,
                        torch::full({1}, static_cast<float>(-1e9f), bias_comb.options())
                    );
                    auto ctx = at::scaled_dot_product_attention(qe, ke, ve, attn_bias, 0.0, false, ev_scale)
                                   .transpose(1, 2)
                                   .contiguous()
                                   .view({B, L, ED});
                    ev_seq = ev_seq + F::linear(ctx, pc(el_h.ow)) * pc(el_h.ls_attn).view({1, 1, ED});

                    auto uf = rmsnorm_fp32(ev_seq, pf(el_h.ffn_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
                    auto gu = F::linear(uf, torch::cat({pc(el_h.wg), pc(el_h.wu)}, 0)).chunk(2, -1);
                    auto fmid = torch::silu(gu[0]) * gu[1];
                    ev_seq = ev_seq + F::linear(fmid, pc(el_h.wd)) * pc(el_h.ls_ffn).view({1, 1, ED});
                }

                auto ev_final = rmsnorm_fp32(ev_seq, pf(v2_ev_fn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
                auto q_in = rmsnorm_fp32(seq, pf(v2_ev_cqn_in_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
                auto qc = rmsnorm_fp32(F::linear(q_in, pc(v2_ev_cq_w)).view({B, kSeqLen, H, HD}), pf(v2_ev_cqn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);
                auto kv_c = F::linear(ev_final, torch::cat({pc(v2_ev_ck_w), pc(v2_ev_cv_w)}, 0)).chunk(2, -1);
                auto kc = rmsnorm_fp32(kv_c[0].view({B, L, H, HD}), pf(v2_ev_ckn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);
                auto vc = kv_c[1].view({B, L, H, HD}).transpose(1, 2);

                // Factorize `[B, H, 35, L]` cross-attention bias via `[1, H, 35, 34] @ [B, 1, 34, L]` BF16 GEMM!
                auto crb_35x34 = F::embedding(ev_cross_rel_35x34, pf(v2_ev_crb).t().contiguous())
                                     .permute({2, 0, 1})
                                     .contiguous()
                                     .to(compute_dtype)
                                     .unsqueeze(0); // [1, H, 35, 34]
                auto crb = torch::matmul(crb_35x34, tile_oh_t_u1); // [B, H, 35, L]
                auto valid_cross = (j_grid < len_grid) | ((len_grid == 0) & (j_grid == 0)); // [B, 1, L]
                auto cross_bias = torch::where(
                    valid_cross.unsqueeze(1),
                    crb,
                    torch::full({1}, static_cast<float>(-1e9f), crb.options())
                );
                const double c_scale = 1.0 / std::sqrt(static_cast<double>(HD));
                auto cross_ctx = at::scaled_dot_product_attention(qc, kc, vc, cross_bias, 0.0, false, c_scale)
                                     .transpose(1, 2)
                                     .contiguous()
                                     .view({B, kSeqLen, D});
                cross_ctx = cross_ctx * (ev_len > 0).to(compute_dtype).view({B, 1, 1});
                seq = seq + F::linear(cross_ctx, pc(v2_ev_co_w));
            }
        }

        // ---- 2. 12 Backbone Blocks ----
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(HD));
        for (int l = 0; l < num_layers; ++l) {
            const auto& blk = blocks[l];
            c10::optional<torch::Tensor> ga_c, ba_c, ga_a, ba_a, ga_f, ba_f;
            if (is_v2) {
                auto gb = F::linear(e_cond_fp32, pf(blk.v2_gb_w)).unsqueeze(1); // [B, 1, 6*D]
                auto chunks = gb.chunk(6, -1);
                ga_c = chunks[0]; ba_c = chunks[1];
                ga_a = chunks[2]; ba_a = chunks[3];
                ga_f = chunks[4]; ba_f = chunks[5];
            }

            // Sublayer A: SuitCleanConv(k=5) + HonorMixer + GlobalGate
            auto u = rmsnorm_fp32(seq, pf(blk.conv_norm_w), ga_c, ba_c, rms_eps, compute_dtype);
            auto dw_kernel = pc(blk.dw_w).unsqueeze(1); // [D, 1, 5]
            auto suits_in = u.slice(1, 0, 27).reshape({B * 3, 9, D}).transpose(1, 2); // [3*B, D, 9]
            auto suits_conv = torch::conv1d(suits_in, dw_kernel, {}, 1, 2, 1, D)
                                  .transpose(1, 2)
                                  .reshape({B, 27, D});
            auto hon = torch::matmul(pc(blk.honor_w), u.slice(1, 27, 34)) * pc(blk.honor_sc).view({1, 1, D});
            auto conv34 = torch::cat({suits_conv, hon}, 1); // [B, 34, D]

            auto u_glob = u.select(1, 34); // [B, D]
            auto gate = torch::sigmoid(F::linear(u_glob, pc(blk.gg_w), pc(blk.gg_b))).unsqueeze(1); // [B, 1, D]
            auto gated_tiles = torch::silu(conv34) * gate;
            auto gated_glob = torch::silu(u_glob + conv34.mean(1)).unsqueeze(1);
            auto gated = torch::cat({gated_tiles, gated_glob}, 1);
            seq = seq + F::linear(gated, pc(blk.pw_w)) * pc(blk.ls_conv).view({1, 1, D});

            // Sublayer B: 35x35 QK-RMSNorm Tile-Graph Attention
            auto ua = rmsnorm_fp32(seq, pf(blk.attn_norm_w), ga_a, ba_a, rms_eps, compute_dtype);
            auto qkv_w = torch::cat({pc(blk.qw), pc(blk.kw), pc(blk.vw)}, 0); // [3*D, D]
            auto qkv = F::linear(ua, qkv_w).chunk(3, -1);
            auto q = qkv[0].view({B, kSeqLen, H, HD});
            auto k = qkv[1].view({B, kSeqLen, H, HD});
            auto v = qkv[2].view({B, kSeqLen, H, HD}).transpose(1, 2); // [B, H, 35, HD]

            q = rmsnorm_fp32(q, pf(blk.qn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);
            k = rmsnorm_fp32(k, pf(blk.kn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype).transpose(1, 2);

            auto b_struct = F::embedding(rel_flat_1225, pf(blk.rel_bias).t().contiguous())
                                .transpose(0, 1)
                                .contiguous()
                                .view({1, H, kSeqLen, kSeqLen})
                                .to(compute_dtype);
            auto attn_out = at::scaled_dot_product_attention(
                                q, k, v, b_struct, /*dropout_p=*/0.0, /*is_causal=*/false, attn_scale
                            )
                                .transpose(1, 2)
                                .contiguous()
                                .view({B, kSeqLen, D});
            seq = seq + F::linear(attn_out, pc(blk.ow)) * pc(blk.ls_attn).view({1, 1, D});

            // Sublayer C: SwiGLU FFN
            auto uf = rmsnorm_fp32(seq, pf(blk.ffn_norm_w), ga_f, ba_f, rms_eps, compute_dtype);
            auto gu_w = torch::cat({pc(blk.wg), pc(blk.wu)}, 0); // [2*ffn_dim, D]
            auto gu = F::linear(uf, gu_w).chunk(2, -1);
            auto ffn_mid = torch::silu(gu[0]) * gu[1];
            seq = seq + F::linear(ffn_mid, pc(blk.wd)) * pc(blk.ls_ffn).view({1, 1, D});
        }

        // ---- 3. Final Norm & MultiQueryPool (1024D) ----
        c10::optional<torch::Tensor> ga_fn, ba_fn, ga_pl, ba_pl;
        if (is_v2) {
            auto gbfp = F::linear(e_cond_fp32, pf(v2_fp_w)); // [B, 2*D + 2*P]
            ga_fn = gbfp.slice(1, 0, D).unsqueeze(1);
            ba_fn = gbfp.slice(1, D, 2 * D).unsqueeze(1);
            ga_pl = gbfp.slice(1, 2 * D, 2 * D + pool_dim);
            ba_pl = gbfp.slice(1, 2 * D + pool_dim, 2 * D + 2 * pool_dim);
        }
        auto h_final = rmsnorm_fp32(seq, pf(final_norm_w), ga_fn, ba_fn, rms_eps, compute_dtype); // [B, 35, D]

        auto pk = F::linear(h_final, pc(pool_kw)).to(torch::kFloat32); // [B, 35, D]
        auto pv = F::linear(h_final, pc(pool_vw)); // [B, 35, PV]
        auto pq_scores = torch::matmul(pf(pool_q).unsqueeze(0), pk.transpose(1, 2)) / std::sqrt(static_cast<double>(D)); // [B, Q, 35]
        auto pq_weights = torch::softmax(pq_scores, -1).to(compute_dtype);
        auto pooled_q = torch::matmul(pq_weights, pv).reshape({B, num_pool_queries * pool_value_dim});
        auto concat_pool = torch::cat({pooled_q, h_final.select(1, 34)}, -1);
        auto p_raw = F::linear(concat_pool, pc(pool_ow), pc(pool_ob));
        auto h_pool = torch::silu(rmsnorm_fp32(p_raw, pf(pool_on_w), ga_pl, ba_pl, rms_eps, compute_dtype)); // [B, P]

        // ---- 4. Four Heads (+ v2 Equivariant Residual) ----
        auto h_tiles = h_final.slice(1, 0, 34); // [B, 34, D]
        auto h_ctx = F::linear(h_pool, pc(pol_ctx_w), pc(pol_ctx_b)); // [B, D]
        auto h_ctx_exp = h_ctx.unsqueeze(1).expand({B, 34, D});
        auto tile_pair = torch::cat({h_tiles, h_ctx_exp}, -1); // [B, 34, 2*D]

        auto base_disc = F::linear(torch::silu(F::linear(tile_pair, pc(pol_dw1), pc(pol_db1))), pc(pol_dw2), pc(pol_db2)).squeeze(-1); // [B, 34]
        auto ks_logits = F::linear(torch::silu(F::linear(tile_pair, pc(pol_kw1), pc(pol_kb1))), pc(pol_kw2), pc(pol_kb2)).squeeze(-1); // [B, 34]

        auto at_ks = (pub_gl_in.select(1, 62) > 0.5f).unsqueeze(1); // [B, 1] bool
        auto slot_0_33 = torch::where(at_ks, ks_logits, base_disc); // [B, 34]

        auto five_pair = tile_pair.index_select(1, five_idx_3); // [B, 3, 2*D]
        auto aka_res = F::linear(torch::silu(F::linear(five_pair, pc(pol_aw1), pc(pol_ab1))), pc(pol_aw2), pc(pol_ab2)).squeeze(-1); // [B, 3]
        auto slot_34_36 = base_disc.index_select(1, five_idx_3) + aka_res; // [B, 3]

        auto slot_37_45 = F::linear(torch::silu(F::linear(h_pool, pc(pol_sw1), pc(pol_sb1))), pc(pol_sw2), pc(pol_sb2)); // [B, 9]

        if (is_v2) {
            auto mask_pool = [&](int ch) -> torch::Tensor {
                auto m = (pub_sp_in.select(1, ch) > 0.5f).to(torch::kFloat32).unsqueeze(-1); // [B, 34, 1]
                auto cnt = m.sum(1).clamp_min(1.0f);
                return ((h_tiles.to(torch::kFloat32) * m).sum(1) / cnt).to(compute_dtype); // [B, D]
            };
            auto tok_target = mask_pool(90);
            auto tok_cl = mask_pool(91);
            auto tok_cm = mask_pool(92);
            auto tok_ch = mask_pool(93);
            auto tok_kan = mask_pool(94);
            auto tok_reach = mask_pool(95);
            auto tok_yao = h_tiles.index_select(1, yaochuu_idx_13).mean(1); // [B, D]

            auto chi_score = [&](const torch::Tensor& ptok) {
                auto t3 = torch::cat({tok_target, ptok, h_ctx}, -1);
                return F::linear(torch::silu(F::linear(t3, pc(v2_chi_w1), pc(v2_chi_b1))), pc(v2_chi_w2), pc(v2_chi_b2)); // [B, 1]
            };
            auto c_low = chi_score(tok_cl);
            auto c_mid = chi_score(tok_cm);
            auto c_high = chi_score(tok_ch);

            auto oth_score = [&](const torch::Tensor& atok, int slot) {
                auto p2 = torch::cat({atok, h_ctx}, -1);
                auto mid = torch::silu(F::linear(p2, pc(v2_oth_w1), pc(v2_oth_b1)));
                auto w_row = pc(v2_oth_w2).select(0, slot).unsqueeze(0);
                auto b_row = pc(v2_oth_b2).slice(0, slot, slot + 1);
                return F::linear(mid, w_row, b_row); // [B, 1]
            };
            auto r37 = oth_score(tok_reach, 0);
            auto r41 = oth_score(tok_target, 1);
            auto r42 = oth_score(tok_kan, 2);
            auto r43 = oth_score(tok_target, 3);
            auto r44 = oth_score(tok_yao, 4);
            auto r45 = oth_score(tok_target, 5);

            auto res9 = torch::cat({r37, c_low, c_mid, c_high, r41, r42, r43, r44, r45}, -1);
            slot_37_45 = slot_37_45 + res9;
        }

        auto logits32 = torch::cat({slot_0_33, slot_34_36, slot_37_45}, -1).to(torch::kFloat32); // [B, 46]

        // Safe FP32 Masked LogSoftmax (exp strictly over `masked_logits - max_l` so illegal slots never overflow to +inf / 0*inf NaN!)
        auto neg_inf = torch::full_like(logits32, -1e9f);
        auto masked_logits = torch::where(legal_mask_bool, logits32, neg_inf);
        auto max_l = std::get<0>(masked_logits.max(-1, /*keepdim=*/true));
        auto exp_l = torch::where(legal_mask_bool, torch::exp(masked_logits - max_l), torch::zeros_like(logits32));
        auto sum_exp = exp_l.sum(-1, /*keepdim=*/true).clamp_min(1e-30f);
        auto lse = max_l + torch::log(sum_exp);
        auto log_probs32 = torch::where(legal_mask_bool, logits32 - lse, neg_inf);
        auto probs32 = exp_l / sum_exp;

        // Zero-Sum Mean-Centered ValueHead (`v_dp = raw - mean(raw)`)
        auto v_raw = F::linear(torch::silu(F::linear(h_pool, pc(val_w1), pc(val_b1))), pc(val_w2), pc(val_b2)).to(torch::kFloat32);
        if (is_v2) {
            v_raw = v_raw + F::linear(e_cond_fp32, pf(v2_val_res_w));
        }
        auto v_dp32 = v_raw - v_raw.mean(-1, /*keepdim=*/true);

        // Policy-Centered & Empirical-Bayes Shrunk AdvHead
        // Strictly detach `probs32` so `adv_loss` never leaks spurious baseline gradients into `PolicyHead`!
        torch::Tensor adv32;
        if (need_adv) {
            auto adv_pool_in = detach_adv_backbone ? h_pool.detach() : h_pool;
            auto adv_tiles_in = detach_adv_backbone ? h_tiles.detach() : h_tiles;
            auto h_adv = F::linear(adv_pool_in, pc(adv_ctx_w), pc(adv_ctx_b)).unsqueeze(1).expand({B, 34, D});
            auto adv_pair = torch::cat({adv_tiles_in, h_adv}, -1);
            auto a_tile = F::linear(torch::silu(F::linear(adv_pair, pc(adv_tw1), pc(adv_tb1))), pc(adv_tw2), pc(adv_tb2)).squeeze(-1);
            auto a_aka = a_tile.index_select(1, five_idx_3) + pc(adv_aka_b).unsqueeze(0);
            auto a_sp = F::linear(torch::silu(F::linear(adv_pool_in, pc(adv_sw1), pc(adv_sb1))), pc(adv_sw2), pc(adv_sb2));
            auto a_raw32 = torch::cat({a_tile, a_aka, a_sp}, -1).to(torch::kFloat32);

            auto p_det = probs32.detach();
            auto eb_factor = p_det / (p_det + static_cast<float>(eb_lambda_shrink));
            auto a_shrunk = torch::where(legal_mask_bool, eb_factor * a_raw32, torch::zeros_like(a_raw32));
            auto a_mean = (p_det * a_shrunk).sum(-1, /*keepdim=*/true);
            adv32 = torch::where(legal_mask_bool, a_shrunk - a_mean, torch::zeros_like(a_shrunk));
        }

        // Debiased AuxHiddenHead
        auto h_aux = F::linear(h_pool, pc(aux_ctx_w), pc(aux_ctx_b)).unsqueeze(1).expand({B, 34, D});
        auto aux_pair = torch::cat({h_tiles, h_aux}, -1);
        auto aux6 = F::linear(torch::silu(F::linear(aux_pair, pc(aux_w1), pc(aux_b1))), pc(aux_w2), pc(aux_b2))
                        .to(torch::kFloat32)
                        .transpose(1, 2)
                        .contiguous(); // [B, 6, 34]
        auto wait_logits = aux6.slice(1, 0, 3);
        auto own_logits = aux6.slice(1, 3, 6);

        // Optional v2 TableValueHead, HL-Gauss 51-bin head, and Wall-Free Residual Oracle Critic
        torch::Tensor table_v_dp;
        torch::Tensor pub_hlg_logits;
        torch::Tensor kyoku_delta_ev;
        if (is_v2) {
            auto tbl_in = tbl_obs_in.has_value()
                ? tbl_obs_in.value()
                : torch::zeros({B, 48}, torch::TensorOptions().dtype(torch::kFloat32).device(device));
            table_v_dp = forward_table_value(tbl_in, e_cond_fp32.detach());

            pub_hlg_logits = F::linear(
                torch::silu(F::linear(h_pool, pc(v2_hlg_w1), pc(v2_hlg_b1))),
                pc(v2_hlg_w2),
                pc(v2_hlg_b2)
            ).to(torch::kFloat32); // [B, 51]
            auto hlg_probs = torch::softmax(pub_hlg_logits, -1);
            kyoku_delta_ev = (hlg_probs * hlg_centers_51.unsqueeze(0)).sum(-1, /*keepdim=*/true); // [B, 1]
        } else {
            auto f_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
            table_v_dp = torch::zeros({B, 4}, f_opts);
            pub_hlg_logits = torch::zeros({B, kHlGaussBins}, f_opts);
            kyoku_delta_ev = torch::zeros({B, 1}, f_opts);
        }

        c10::optional<torch::Tensor> ora_v_dp = c10::nullopt;
        c10::optional<torch::Tensor> ora_hlg_logits = c10::nullopt;
        if (is_v2 && has_oracle_critic && ora_sp_in.has_value() && ora_gl_in.has_value()) {
            auto h_det = h_final.detach();
            auto e_cond_det = e_cond_fp32.detach().to(compute_dtype);
            auto ot = F::linear(ora_sp_in.value().transpose(1, 2).contiguous().to(compute_dtype), pc(v2_ora_tp_w), pc(v2_ora_tp_b)); // [B, 34, OD]
            auto og = F::linear(ora_gl_in.value().to(compute_dtype), pc(v2_ora_gp_w), pc(v2_ora_gp_b)).unsqueeze(1); // [B, 1, OD]
            auto o_seq = torch::cat({ot, og}, 1); // [B, 35, OD]
            auto f_in = torch::cat({h_det, o_seq}, -1);
            auto f_raw = F::linear(f_in, pc(v2_ora_fw), pc(v2_ora_fb));
            auto f_act = torch::silu(rmsnorm_fp32(f_raw, pf(v2_ora_fnw), c10::nullopt, c10::nullopt, rms_eps, compute_dtype));
            auto mean_ot = f_act.slice(1, 0, 34).mean(1);
            auto glob_ot = f_act.select(1, 34);
            auto hin = torch::cat({mean_ot, glob_ot, e_cond_det}, -1);
            auto ora_h1 = torch::silu(F::linear(hin, pc(v2_ora_hw1), pc(v2_ora_hb1)));
            auto oraw = F::linear(ora_h1, pc(v2_ora_hw2), pc(v2_ora_hb2)).to(torch::kFloat32);
            ora_v_dp = v_dp32.detach() + (oraw - oraw.mean(-1, /*keepdim=*/true));
            ora_hlg_logits = F::linear(ora_h1, pc(v2_ora_hlg_w2), pc(v2_ora_hlg_b2)).to(torch::kFloat32);
        }

        return ForwardTensors{
            logits32,
            log_probs32,
            probs32,
            v_dp32,
            adv32,
            wait_logits,
            own_logits,
            table_v_dp,
            pub_hlg_logits,
            kyoku_delta_ev,
            ora_v_dp,
            ora_hlg_logits
        };
    }

    float step_adamw(double base_lr, double max_grad_norm, double ema_decay, bool keep_grad_buffers = false) {
        TORCH_CHECK(is_train, "step_adamw called on read-only inference TorchEngineImpl");
        torch::NoGradGuard no_grad;

        const size_t n_total = master_params.size();
        std::vector<size_t> active_idx;
        std::vector<torch::Tensor> active_params;
        std::vector<torch::Tensor> active_grads;
        std::vector<torch::Tensor> active_m1;
        std::vector<torch::Tensor> active_m2;
        active_idx.reserve(n_total);
        active_params.reserve(n_total);
        active_grads.reserve(n_total);
        active_m1.reserve(n_total);
        active_m2.reserve(n_total);

        for (size_t i = 0; i < n_total; ++i) {
            auto& p = master_params[i];
            if (!p.grad().defined()) continue;
            if (base_lr * param_lr_mult[i] <= 0.0) {
                if (keep_grad_buffers) {
                    p.grad().zero_();
                } else {
                    p.mutable_grad().reset();
                }
                continue;
            }
            active_idx.push_back(i);
            active_params.push_back(p);
            active_grads.push_back(
                p.grad().scalar_type() == torch::kFloat32 ? p.grad() : p.grad().to(torch::kFloat32)
            );
            active_m1.push_back(exp_avg[i]);
            active_m2.push_back(exp_avg_sq[i]);
        }

        double grad_norm = 0.0;
        if (!active_grads.empty()) {
            // Multi-tensor fused L2 norm across all active gradient tensors (single D2H sync!)
            auto per_norms = torch::_foreach_norm(active_grads, 2.0);
            double total_sq_norm = torch::stack(per_norms).pow(2).sum().item<double>();
            grad_norm = std::sqrt(total_sq_norm);
            if (!std::isfinite(grad_norm)) {
                for (auto& p : master_params) {
                    if (p.grad().defined()) {
                        if (keep_grad_buffers) {
                            p.grad().zero_();
                        } else {
                            p.mutable_grad().reset();
                        }
                    }
                }
                return static_cast<float>(grad_norm);
            }

            if (max_grad_norm > 0.0 && grad_norm > max_grad_norm) {
                const double clip_coef = max_grad_norm / (grad_norm + 1e-8);
                torch::_foreach_mul_(active_grads, clip_coef);
            }

            const double beta1 = 0.9;
            const double beta2 = 0.999;

            // Multi-tensor fused AdamW first & second moment updates (`4` kernels instead of `4 * N`!)
            torch::_foreach_mul_(active_m1, beta1);
            torch::_foreach_add_(active_m1, active_grads, 1.0 - beta1);
            torch::_foreach_mul_(active_m2, beta2);
            torch::_foreach_addcmul_(active_m2, active_grads, active_grads, 1.0 - beta2);

            bool uniform_lr_step = true;
            const size_t i0 = active_idx[0];
            const int64_t next_step_0 = param_step[i0] + 1;
            const double lr_0 = base_lr * param_lr_mult[i0];
            double uniform_pos_wd = -1.0;
            bool uniform_wd_ok = true;
            std::vector<torch::Tensor> wd_params;
            wd_params.reserve(active_idx.size());

            for (size_t k = 0; k < active_idx.size(); ++k) {
                const size_t idx = active_idx[k];
                param_step[idx] += 1;
                const double lr_i = base_lr * param_lr_mult[idx];
                if (param_step[idx] != next_step_0 || std::abs(lr_i - lr_0) > 1e-15) {
                    uniform_lr_step = false;
                }
                const double wd_i = param_wd[idx];
                if (wd_i > 0.0) {
                    wd_params.push_back(active_params[k]);
                    if (uniform_pos_wd < 0.0) {
                        uniform_pos_wd = wd_i;
                    } else if (std::abs(wd_i - uniform_pos_wd) > 1e-15) {
                        uniform_wd_ok = false;
                    }
                }
            }

            auto denoms = torch::_foreach_sqrt(active_m2);

            if (uniform_lr_step) {
                if (!wd_params.empty()) {
                    if (uniform_wd_ok) {
                        torch::_foreach_mul_(wd_params, 1.0 - lr_0 * uniform_pos_wd);
                    } else {
                        for (size_t k = 0; k < active_idx.size(); ++k) {
                            const double wd_i = param_wd[active_idx[k]];
                            if (wd_i > 0.0) {
                                active_params[k].mul_(1.0 - lr_0 * wd_i);
                            }
                        }
                    }
                }
                const double step_d = static_cast<double>(next_step_0);
                const double bc1 = 1.0 - std::pow(beta1, step_d);
                const double bc2 = 1.0 - std::pow(beta2, step_d);
                torch::_foreach_div_(denoms, std::sqrt(bc2));
                torch::_foreach_add_(denoms, 1e-8);
                torch::_foreach_addcdiv_(active_params, active_m1, denoms, -lr_0 / bc1);
            } else {
                // Group LLRD parameters by `(lr_i, wd_i, step_i)` (~15-18 depth buckets instead of ~360
                // single-tensor launches) so multi-tensor `torch::_foreach_*` eliminates ~1,400 WDDM
                // kernel launch thunks on every RL update step!
                struct LLRDAdamwGroup {
                    double lr_i;
                    double wd_i;
                    int64_t step_i;
                    std::vector<torch::Tensor> params;
                    std::vector<torch::Tensor> m1;
                    std::vector<torch::Tensor> denoms;
                };
                std::vector<LLRDAdamwGroup> groups;
                groups.reserve(24);
                for (size_t k = 0; k < active_idx.size(); ++k) {
                    const size_t idx = active_idx[k];
                    const double lr_i = base_lr * param_lr_mult[idx];
                    const double wd_i = param_wd[idx];
                    const int64_t step_i = param_step[idx];
                    size_t found = groups.size();
                    for (size_t g = 0; g < groups.size(); ++g) {
                        if (groups[g].step_i == step_i
                            && std::abs(groups[g].lr_i - lr_i) <= 1e-15
                            && std::abs(groups[g].wd_i - wd_i) <= 1e-15) {
                            found = g;
                            break;
                        }
                    }
                    if (found == groups.size()) {
                        LLRDAdamwGroup ng;
                        ng.lr_i = lr_i;
                        ng.wd_i = wd_i;
                        ng.step_i = step_i;
                        ng.params.reserve(32);
                        ng.m1.reserve(32);
                        ng.denoms.reserve(32);
                        groups.push_back(std::move(ng));
                    }
                    groups[found].params.push_back(active_params[k]);
                    groups[found].m1.push_back(active_m1[k]);
                    groups[found].denoms.push_back(denoms[k]);
                }

                for (auto& g : groups) {
                    if (g.wd_i > 0.0) {
                        torch::_foreach_mul_(g.params, 1.0 - g.lr_i * g.wd_i);
                    }
                    const double step_d = static_cast<double>(g.step_i);
                    const double bc1 = 1.0 - std::pow(beta1, step_d);
                    const double bc2 = 1.0 - std::pow(beta2, step_d);
                    torch::_foreach_div_(g.denoms, std::sqrt(bc2));
                    torch::_foreach_add_(g.denoms, 1e-8);
                    torch::_foreach_addcdiv_(g.params, g.m1, g.denoms, -g.lr_i / bc1);
                }
            }

            if (!keep_grad_buffers) {
                for (auto& p : active_params) {
                    p.mutable_grad().reset();
                }
            }
        }

        // In-device multi-tensor fused EMA update (`2` CUDA launches instead of `2 * N`!)
        if (!ema_params.empty()) {
            if (ema_decay > 0.0 && ema_decay < 1.0) {
                torch::_foreach_mul_(ema_params, ema_decay);
                torch::_foreach_add_(ema_params, master_params, 1.0 - ema_decay);
            } else if (ema_decay <= 0.0) {
                torch::_foreach_copy_(ema_params, master_params);
            }
        }
        return static_cast<float>(grad_norm);
    }
};

inline void unpack_masks_u64_to_bool(const uint64_t* masks, int64_t B, bool* out_bool) {
    for (int64_t b = 0; b < B; ++b) {
        const uint64_t m = masks[b];
        bool* row = out_bool + b * kNumActions;
        for (int a = 0; a < kNumActions; ++a) {
            row[a] = ((m >> a) & 1ULL) != 0ULL;
        }
    }
}

torch::Tensor masks_u64_to_bool(const uint64_t* masks, int64_t B, torch::Device dev) {
    auto cpu_bool = torch::empty({B, kNumActions}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
    unpack_masks_u64_to_bool(masks, B, cpu_bool.data_ptr<bool>());
    return dev.is_cpu() ? cpu_bool : cpu_bool.to(dev);
}

std::unique_ptr<TorchEngineImpl> create_single_device_impl(
    torch::Device target_device,
    bool use_bf16_compute,
    bool is_train_flag,
    bool alloc_optim_ema,
    int32_t d_model,
    int32_t num_layers,
    int32_t num_heads,
    int32_t ffn_dim,
    int32_t num_pool_queries,
    int32_t pool_value_dim,
    int32_t pool_dim,
    int32_t cond_dim,
    int32_t oracle_dim,
    int32_t event_dim,
    int32_t num_event_layers,
    int32_t num_event_heads,
    int32_t event_ffn_dim,
    float rms_eps,
    float eb_lambda_shrink,
    float wait_pos_weight,
    bool is_v2_flag,
    bool has_oracle_critic_flag,
    int32_t num_params,
    const char* const* param_names,
    const float* const* param_data,
    const int64_t* const* param_shapes,
    const int32_t* param_ndims,
    const double* param_lr_mults,
    const double* param_wds
) {
    c10::OptionalDeviceGuard dev_guard(target_device);
    auto eng = std::make_unique<TorchEngineImpl>();
    eng->d_model = d_model;
    eng->num_layers = num_layers;
    eng->num_heads = num_heads;
    eng->head_dim = d_model / num_heads;
    eng->ffn_dim = ffn_dim;
    eng->num_pool_queries = num_pool_queries;
    eng->pool_value_dim = pool_value_dim;
    eng->pool_dim = pool_dim;
    eng->cond_dim = cond_dim;
    eng->oracle_dim = oracle_dim;
    eng->event_dim = event_dim;
    eng->num_event_layers = num_event_layers;
    eng->num_event_heads = num_event_heads;
    eng->event_head_dim = event_dim / num_event_heads;
    eng->event_ffn_dim = event_ffn_dim;
    eng->rms_eps = rms_eps;
    eng->eb_lambda_shrink = eb_lambda_shrink;
    eng->wait_pos_weight = (wait_pos_weight > 1e-6f) ? static_cast<double>(wait_pos_weight) : 6.0;
    eng->ln_wait_pos_weight = static_cast<float>(std::log(eng->wait_pos_weight));
    eng->is_v2 = is_v2_flag;
    eng->has_oracle_critic = has_oracle_critic_flag;
    eng->is_train = is_train_flag;
    eng->device = target_device;
    eng->compute_dtype = (use_bf16_compute && target_device.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;

    build_static_indices(
        eng->device,
        eng->role_idx_34,
        eng->rel_flat_1225,
        eng->yaochuu_idx_13,
        eng->five_idx_3,
        eng->ev_self_rel_34x34,
        eng->ev_cross_rel_35x34,
        eng->hlg_centers_51,
        eng->hlg_edges_50
    );
    eng->wait_pw_tensor = torch::tensor(
        static_cast<float>(eng->wait_pos_weight),
        torch::TensorOptions().dtype(torch::kFloat32).device(eng->device)
    );

    eng->master_params.reserve(num_params);
    if (eng->is_train && alloc_optim_ema) {
        eng->ema_params.reserve(num_params);
        eng->exp_avg.reserve(num_params);
        eng->exp_avg_sq.reserve(num_params);
        eng->param_step.assign(num_params, 0);
        eng->param_lr_mult.assign(param_lr_mults, param_lr_mults + num_params);
        eng->param_wd.assign(param_wds, param_wds + num_params);
    } else if (!eng->is_train && eng->compute_dtype != torch::kFloat32) {
        eng->bf16_infer_params.reserve(num_params);
    }

    for (int32_t i = 0; i < num_params; ++i) {
        std::vector<int64_t> shape(param_shapes[i], param_shapes[i] + param_ndims[i]);
        auto t = torch::from_blob(const_cast<float*>(param_data[i]), shape, torch::kFloat32)
                     .clone()
                     .to(eng->device)
                     .set_requires_grad(eng->is_train);
        eng->name_map[std::string(param_names[i])] = i;
        if (eng->is_train && alloc_optim_ema) {
            eng->ema_params.push_back(t.detach().clone());
            eng->exp_avg.push_back(torch::zeros_like(t));
            eng->exp_avg_sq.push_back(torch::zeros_like(t));
        } else if (!eng->is_train && eng->compute_dtype != torch::kFloat32) {
            eng->bf16_infer_params.push_back(t.to(eng->compute_dtype));
        }
        eng->master_params.push_back(std::move(t));
    }

    eng->bind_handles();
    return eng;
}

void forward_infer_slice_on_device(
    TorchEngineImpl* eng,
    int64_t sub_B,
    int64_t offset,
    const float* pub_sp,
    const float* pub_gl,
    const float* v2_sp_nullable,
    const float* v2_gl_nullable,
    const uint32_t* events_u32_nullable,
    const uint8_t* event_lens_nullable,
    const float* table_obs_nullable,
    const float* delta_w,
    const uint64_t* legal_masks,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    float* out_logits,
    float* out_log_probs,
    float* out_probs,
    float* out_v_dp,
    float* out_adv,
    float* out_wait_probs,
    float* out_own_probs,
    float* out_table_v_dp,
    float* out_kyoku_delta_ev,
    float* out_ora_v_dp_nullable
) {
    if (sub_B <= 0) {
        return;
    }
    torch::NoGradGuard no_grad;
    c10::OptionalDeviceGuard dev_guard(eng->device);
    auto dev = eng->device;

    auto t_sp = torch::from_blob(const_cast<float*>(pub_sp + offset * 96 * 34), {sub_B, 96, 34}, torch::kFloat32).to(dev);
    auto t_gl = torch::from_blob(const_cast<float*>(pub_gl + offset * 64), {sub_B, 64}, torch::kFloat32).to(dev);
    auto t_dw = torch::from_blob(const_cast<float*>(delta_w + offset * 4), {sub_B, 4}, torch::kFloat32).to(dev);
    auto t_mask = masks_u64_to_bool(legal_masks + offset, sub_B, dev);

    c10::optional<torch::Tensor> t_osp = c10::nullopt;
    c10::optional<torch::Tensor> t_ogl = c10::nullopt;
    if (ora_sp_nullable != nullptr && ora_gl_nullable != nullptr) {
        t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable + offset * 24 * 34), {sub_B, 24, 34}, torch::kFloat32).to(dev);
        t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable + offset * 24), {sub_B, 24}, torch::kFloat32).to(dev);
    }

    c10::optional<torch::Tensor> t_v2sp = c10::nullopt;
    c10::optional<torch::Tensor> t_v2gl = c10::nullopt;
    c10::optional<torch::Tensor> t_ev_tok = c10::nullopt;
    c10::optional<torch::Tensor> t_ev_len = c10::nullopt;
    c10::optional<torch::Tensor> t_tbl = c10::nullopt;
    if (eng->is_v2) {
        if (v2_sp_nullable != nullptr) {
            t_v2sp = torch::from_blob(const_cast<float*>(v2_sp_nullable + offset * 24 * 34), {sub_B, 24, 34}, torch::kFloat32).to(dev);
        }
        if (v2_gl_nullable != nullptr) {
            t_v2gl = torch::from_blob(const_cast<float*>(v2_gl_nullable + offset * 32), {sub_B, 32}, torch::kFloat32).to(dev);
        }
        if (table_obs_nullable != nullptr) {
            t_tbl = torch::from_blob(const_cast<float*>(table_obs_nullable + offset * 48), {sub_B, 48}, torch::kFloat32).to(dev);
        }
        if (events_u32_nullable != nullptr && event_lens_nullable != nullptr) {
            const uint32_t* sub_events = events_u32_nullable + offset * kMaxEvents;
            const uint8_t* sub_lens = event_lens_nullable + offset;
            int64_t max_l = 0;
            for (int64_t i = 0; i < sub_B; ++i) {
                int64_t li = static_cast<int64_t>(sub_lens[i]);
                if (li > kMaxEvents) li = kMaxEvents;
                if (li > max_l) max_l = li;
            }
            if (max_l > 0) {
                t_ev_tok = torch::from_blob(
                    reinterpret_cast<int32_t*>(const_cast<uint32_t*>(sub_events)),
                    {sub_B, kMaxEvents},
                    torch::kInt32
                ).slice(1, 0, max_l).contiguous().to(dev, torch::kInt64);
                t_ev_len = torch::from_blob(
                    const_cast<uint8_t*>(sub_lens),
                    {sub_B},
                    torch::kUInt8
                ).to(dev, torch::kInt64).clamp_max(kMaxEvents);
            }
        }
    }

    auto res = eng->forward(
        t_sp, t_gl, t_dw, t_mask, t_osp, t_ogl,
        /*detach_adv_backbone=*/false, /*need_adv=*/true,
        t_v2sp, t_v2gl, t_ev_tok, t_ev_len, t_tbl
    );
    auto wait_p = torch::sigmoid(res.wait_logits_fp32 - eng->ln_wait_pos_weight).reshape({sub_B, 102});
    auto own_p = torch::sigmoid(res.own_logits_fp32).reshape({sub_B, 102});

    const bool has_ora_out = (out_ora_v_dp_nullable != nullptr && res.oracle_v_dp_fp32.has_value());
    std::vector<torch::Tensor> cat_parts;
    cat_parts.reserve(has_ora_out ? 10 : 9);
    cat_parts.push_back(res.logits_fp32);
    cat_parts.push_back(res.masked_log_probs_fp32);
    cat_parts.push_back(res.probs_fp32);
    cat_parts.push_back(res.v_dp_fp32);
    cat_parts.push_back(res.adv_fp32);
    cat_parts.push_back(wait_p);
    cat_parts.push_back(own_p);
    cat_parts.push_back(res.table_v_dp_fp32);
    cat_parts.push_back(res.kyoku_delta_ev_fp32);
    if (has_ora_out) {
        cat_parts.push_back(res.oracle_v_dp_fp32.value());
    }

    auto cpu_pack = torch::cat(cat_parts, /*dim=*/1).to(torch::kCPU, torch::kFloat32).contiguous();
    const float* base_ptr = cpu_pack.data_ptr<float>();
    const int64_t row_stride = has_ora_out ? 401 : 397;

    for (int64_t i = 0; i < sub_B; ++i) {
        const int64_t dst = offset + i;
        const float* row = base_ptr + i * row_stride;
        std::memcpy(out_logits + dst * 46, row + 0, 46 * sizeof(float));
        std::memcpy(out_log_probs + dst * 46, row + 46, 46 * sizeof(float));
        std::memcpy(out_probs + dst * 46, row + 92, 46 * sizeof(float));
        std::memcpy(out_v_dp + dst * 4, row + 138, 4 * sizeof(float));
        std::memcpy(out_adv + dst * 46, row + 142, 46 * sizeof(float));
        std::memcpy(out_wait_probs + dst * 102, row + 188, 102 * sizeof(float));
        std::memcpy(out_own_probs + dst * 102, row + 290, 102 * sizeof(float));
        std::memcpy(out_table_v_dp + dst * 4, row + 392, 4 * sizeof(float));
        out_kyoku_delta_ev[dst] = row[396];
        if (has_ora_out) {
            std::memcpy(out_ora_v_dp_nullable + dst * 4, row + 397, 4 * sizeof(float));
        }
    }
}

void accumulate_replica_gradients(TorchEngineImpl* primary) {
    torch::NoGradGuard no_grad;
    c10::OptionalDeviceGuard primary_guard(primary->device);
    const size_t n_params = primary->master_params.size();
    for (auto& rep : primary->replicas) {
        for (size_t i = 0; i < n_params; ++i) {
            auto& rg = rep->master_params[i].grad();
            if (!rg.defined()) {
                continue;
            }
            auto rg_on_primary = rg.detach().to(primary->device, torch::kFloat32);
            if (primary->master_params[i].grad().defined()) {
                primary->master_params[i].mutable_grad().add_(rg_on_primary);
            } else {
                primary->master_params[i].mutable_grad() = rg_on_primary;
            }
            c10::OptionalDeviceGuard rep_guard(rep->device);
            rep->master_params[i].mutable_grad().reset();
        }
    }
}

} // namespace

extern "C" {

int32_t janri_torch_cuda_is_available() {
    if (is_cuda_env_disabled()) {
        return 0;
    }
    ensure_cuda_backend_loaded();
    return torch::cuda::is_available() ? 1 : 0;
}

int32_t janri_torch_cuda_device_count() {
    if (is_cuda_env_disabled()) {
        return 0;
    }
    ensure_cuda_backend_loaded();
    if (!torch::cuda::is_available()) {
        return 0;
    }
    return static_cast<int32_t>(torch::cuda::device_count());
}

void* janri_torch_create(
    int32_t d_model,
    int32_t num_layers,
    int32_t num_heads,
    int32_t ffn_dim,
    int32_t num_pool_queries,
    int32_t pool_value_dim,
    int32_t pool_dim,
    int32_t cond_dim,
    int32_t oracle_dim,
    int32_t event_dim,
    int32_t num_event_layers,
    int32_t num_event_heads,
    int32_t event_ffn_dim,
    float rms_eps,
    float eb_lambda_shrink,
    float wait_pos_weight,
    int32_t is_v2,
    int32_t has_oracle_critic,
    int32_t use_cuda,
    const int32_t* cuda_devices,
    int32_t num_cuda_devices,
    int32_t use_bf16,
    int32_t is_train,
    int32_t num_params,
    const char* const* param_names,
    const float* const* param_data,
    const int64_t* param_numels,
    const int64_t* const* param_shapes,
    const int32_t* param_ndims,
    const double* param_lr_mults,
    const double* param_wds
) {
    try {
        init_torch_threads_once();
    if (use_cuda != 0) {
        ensure_cuda_backend_loaded();
    }
    (void)param_numels;

    const bool cuda_ok = (use_cuda != 0) && torch::cuda::is_available();
    const bool use_bf16_flag = (use_bf16 != 0);
    const bool is_train_flag = (is_train != 0);
    const bool is_v2_flag = (is_v2 != 0);
    const bool has_ora_flag = (has_oracle_critic != 0);

    const int32_t n_devs = (num_cuda_devices > 0 && cuda_devices != nullptr) ? num_cuda_devices : 1;
    std::vector<torch::Device> resolved_devices;
    resolved_devices.reserve(static_cast<size_t>(n_devs));
    if (cuda_ok) {
        const int32_t avail = static_cast<int32_t>(torch::cuda::device_count());
        for (int32_t k = 0; k < n_devs; ++k) {
            const int32_t d_id = (cuda_devices != nullptr && num_cuda_devices > 0) ? cuda_devices[k] : 0;
            TORCH_CHECK(
                d_id >= 0 && d_id < avail,
                "Requested CUDA device index ", d_id, " is out of range (visible CUDA devices: ", avail, ")"
            );
            resolved_devices.emplace_back(torch::kCUDA, static_cast<c10::DeviceIndex>(d_id));
        }
    } else {
        for (int32_t k = 0; k < n_devs; ++k) {
            resolved_devices.emplace_back(torch::kCPU);
        }
    }

    auto primary = create_single_device_impl(
        resolved_devices[0],
        use_bf16_flag,
        is_train_flag,
        /*alloc_optim_ema=*/is_train_flag,
        d_model,
        num_layers,
        num_heads,
        ffn_dim,
        num_pool_queries,
        pool_value_dim,
        pool_dim,
        cond_dim,
        oracle_dim,
        event_dim,
        num_event_layers,
        num_event_heads,
        event_ffn_dim,
        rms_eps,
        eb_lambda_shrink,
        wait_pos_weight,
        is_v2_flag,
        has_ora_flag,
        num_params,
        param_names,
        param_data,
        param_shapes,
        param_ndims,
        param_lr_mults,
        param_wds
    );

    if (n_devs > 1) {
        primary->replicas.reserve(static_cast<size_t>(n_devs - 1));
        for (int32_t r = 1; r < n_devs; ++r) {
            auto rep = create_single_device_impl(
                resolved_devices[static_cast<size_t>(r)],
                use_bf16_flag,
                is_train_flag,
                /*alloc_optim_ema=*/false,
                d_model,
                num_layers,
                num_heads,
                ffn_dim,
                num_pool_queries,
                pool_value_dim,
                pool_dim,
                cond_dim,
                oracle_dim,
                event_dim,
                num_event_layers,
                num_event_heads,
                event_ffn_dim,
                rms_eps,
                eb_lambda_shrink,
                wait_pos_weight,
                is_v2_flag,
                has_ora_flag,
                num_params,
                param_names,
                param_data,
                param_shapes,
                param_ndims,
                param_lr_mults,
                param_wds
            );
            primary->replicas.push_back(std::move(rep));
        }
    }

    return primary.release();
    } catch (...) {
        return nullptr;
    }
}

void janri_torch_destroy(void* handle) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    if (eng != nullptr) {
        eng->reset_sl_cuda_graph();
        eng->reset_rl_cuda_graph();
        for (auto& rep : eng->replicas) {
            if (rep != nullptr) {
                rep->reset_sl_cuda_graph();
                rep->reset_rl_cuda_graph();
            }
        }
        eng->replicas.clear();
    }
    delete eng;
}

void janri_torch_set_lr_mults(void* handle, const double* param_lr_mults, int32_t num_params) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    if (eng->is_train && static_cast<size_t>(num_params) == eng->master_params.size()) {
        eng->param_lr_mult.assign(param_lr_mults, param_lr_mults + num_params);
    }
}

void janri_torch_export_params(void* handle, float* const* out_ptrs, const int64_t* numels) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto cpu_t = eng->master_params[i].detach().to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_ptrs[i], cpu_t.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
    }
}

void janri_torch_import_params(void* handle, const float* const* in_ptrs, const int64_t* numels) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto src = torch::from_blob(const_cast<float*>(in_ptrs[i]), {numels[i]}, torch::kFloat32);
        eng->master_params[i].view({numels[i]}).copy_(src.to(eng->device));
        if (!eng->bf16_infer_params.empty()) {
            eng->bf16_infer_params[i].copy_(eng->master_params[i].to(eng->compute_dtype));
        }
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
    eng->broadcast_params_to_replicas();
}

void janri_torch_export_ema_params(void* handle, float* const* out_ptrs, const int64_t* numels) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    const auto& src_vec = eng->ema_params.empty() ? eng->master_params : eng->ema_params;
    for (size_t i = 0; i < src_vec.size(); ++i) {
        auto cpu_t = src_vec[i].detach().to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_ptrs[i], cpu_t.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
    }
}

void janri_torch_import_ema_params(void* handle, const float* const* in_ptrs, const int64_t* numels) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (eng->ema_params.empty()) {
        janri_torch_import_params(handle, in_ptrs, numels);
        return;
    }
    for (size_t i = 0; i < eng->ema_params.size(); ++i) {
        auto src = torch::from_blob(const_cast<float*>(in_ptrs[i]), {numels[i]}, torch::kFloat32);
        eng->ema_params[i].view({numels[i]}).copy_(src.to(eng->device));
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
}

void janri_torch_export_optim_state(
    void* handle,
    float* const* out_exp_avg,
    float* const* out_exp_avg_sq,
    int64_t* out_param_steps,
    const int64_t* numels
) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (!eng->is_train || eng->exp_avg.size() != eng->master_params.size()) {
        for (size_t i = 0; i < eng->master_params.size(); ++i) {
            std::memset(out_exp_avg[i], 0, static_cast<size_t>(numels[i]) * sizeof(float));
            std::memset(out_exp_avg_sq[i], 0, static_cast<size_t>(numels[i]) * sizeof(float));
            out_param_steps[i] = 0;
        }
        return;
    }
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto m1 = eng->exp_avg[i].detach().to(torch::kCPU, torch::kFloat32).contiguous();
        auto m2 = eng->exp_avg_sq[i].detach().to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_exp_avg[i], m1.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
        std::memcpy(out_exp_avg_sq[i], m2.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
        out_param_steps[i] = eng->param_step[i];
    }
}

void janri_torch_import_optim_state(
    void* handle,
    const float* const* in_exp_avg,
    const float* const* in_exp_avg_sq,
    const int64_t* in_param_steps,
    const int64_t* numels
) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (!eng->is_train || eng->exp_avg.size() != eng->master_params.size()) {
        return;
    }
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto m1 = torch::from_blob(const_cast<float*>(in_exp_avg[i]), {numels[i]}, torch::kFloat32);
        auto m2 = torch::from_blob(const_cast<float*>(in_exp_avg_sq[i]), {numels[i]}, torch::kFloat32);
        eng->exp_avg[i].view({numels[i]}).copy_(m1.to(eng->device));
        eng->exp_avg_sq[i].view({numels[i]}).copy_(m2.to(eng->device));
        eng->param_step[i] = in_param_steps[i];
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
}

void janri_torch_forward_table_values(
    void* handle,
    int64_t B,
    const float* table_obs,
    const float* delta_w,
    float* out_table_v_dp
) {
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (!eng->is_v2) {
        std::memset(out_table_v_dp, 0, static_cast<size_t>(B * 4) * sizeof(float));
        return;
    }
    auto dev = eng->device;
    auto t_tbl = torch::from_blob(const_cast<float*>(table_obs), {B, 48}, torch::kFloat32).to(dev);
    auto t_dw = torch::from_blob(const_cast<float*>(delta_w), {B, 4}, torch::kFloat32).to(dev);
    auto l1 = t_dw.abs().sum(-1, /*keepdim=*/true);
    auto in5 = torch::cat({t_dw, l1}, -1);
    auto e_cond = torch::silu(F::linear(in5, eng->pf(eng->v2_cond_fc1_w)));
    auto tv = eng->forward_table_value(t_tbl, e_cond).to(torch::kCPU, torch::kFloat32).contiguous();
    std::memcpy(out_table_v_dp, tv.data_ptr<float>(), static_cast<size_t>(B * 4) * sizeof(float));
}

void janri_torch_forward_infer(
    void* handle,
    int64_t B,
    const float* pub_sp,
    const float* pub_gl,
    const float* v2_sp_nullable,
    const float* v2_gl_nullable,
    const uint32_t* events_u32_nullable,
    const uint8_t* event_lens_nullable,
    const float* table_obs_nullable,
    const float* delta_w,
    const uint64_t* legal_masks,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    float* out_logits,
    float* out_log_probs,
    float* out_probs,
    float* out_v_dp,
    float* out_adv,
    float* out_wait_probs,
    float* out_own_probs,
    float* out_table_v_dp,
    float* out_kyoku_delta_ev,
    float* out_ora_v_dp_nullable
) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    const size_t num_devs = 1 + eng->replicas.size();
    if (num_devs <= 1 || B < static_cast<int64_t>(num_devs) * 2) {
        forward_infer_slice_on_device(
            eng, B, 0,
            pub_sp, pub_gl, v2_sp_nullable, v2_gl_nullable,
            events_u32_nullable, event_lens_nullable, table_obs_nullable,
            delta_w, legal_masks, ora_sp_nullable, ora_gl_nullable,
            out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
            out_wait_probs, out_own_probs, out_table_v_dp, out_kyoku_delta_ev, out_ora_v_dp_nullable
        );
        return;
    }

    const int64_t base_b = B / static_cast<int64_t>(num_devs);
    const int64_t rem_b = B % static_cast<int64_t>(num_devs);
    std::vector<std::pair<int64_t, int64_t>> slices(num_devs);
    int64_t cursor = 0;
    for (size_t k = 0; k < num_devs; ++k) {
        const int64_t sub_b = base_b + (static_cast<int64_t>(k) < rem_b ? 1 : 0);
        slices[k] = {cursor, sub_b};
        cursor += sub_b;
    }

    std::vector<std::thread> workers;
    workers.reserve(num_devs - 1);
    for (size_t r = 0; r < eng->replicas.size(); ++r) {
        TorchEngineImpl* rep_ptr = eng->replicas[r].get();
        const auto [off, sub_b] = slices[r + 1];
        workers.emplace_back([=]() {
            forward_infer_slice_on_device(
                rep_ptr, sub_b, off,
                pub_sp, pub_gl, v2_sp_nullable, v2_gl_nullable,
                events_u32_nullable, event_lens_nullable, table_obs_nullable,
                delta_w, legal_masks, ora_sp_nullable, ora_gl_nullable,
                out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
                out_wait_probs, out_own_probs, out_table_v_dp, out_kyoku_delta_ev, out_ora_v_dp_nullable
            );
        });
    }

    forward_infer_slice_on_device(
        eng, slices[0].second, slices[0].first,
        pub_sp, pub_gl, v2_sp_nullable, v2_gl_nullable,
        events_u32_nullable, event_lens_nullable, table_obs_nullable,
        delta_w, legal_masks, ora_sp_nullable, ora_gl_nullable,
        out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
        out_wait_probs, out_own_probs, out_table_v_dp, out_kyoku_delta_ev, out_ora_v_dp_nullable
    );

    for (auto& th : workers) {
        th.join();
    }
}

// Foundation SL autograd step (`target_policy` holds 1-hot / smooth target probs and `target_wait`
// holds binary 0/1 labels trained with `pos_weight = 6.0`).
void janri_torch_train_sl_step(
    void* handle,
    int64_t B,
    const float* pub_sp,
    const float* pub_gl,
    const float* delta_w,
    const uint64_t* legal_masks,
    const float* target_policy, // [B, 46]: target probs
    const float* target_v_dp,   // [B, 4]: zero-sum rank target
    const float* target_wait,   // [B, 3 * 34]
    const float* target_owns_nullable, // [B, 3 * 34] optional for SL
    float value_loss_coef,
    float wait_loss_coef,
    float base_lr,
    float max_grad_norm,
    float ema_decay,
    float* out_metrics5 // [policy_loss, value_loss, wait_loss, grad_norm, top1_acc]
) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);
    const bool has_owns = (target_owns_nullable != nullptr);

    auto run_sl_on_engine = [&](
        TorchEngineImpl* dev_eng,
        const torch::Tensor& t_sp,
        const torch::Tensor& t_gl,
        const torch::Tensor& t_dw,
        const torch::Tensor& t_mask,
        const torch::Tensor& t_pol,
        const torch::Tensor& t_vdp,
        const torch::Tensor& t_wait,
        const c10::optional<torch::Tensor>& t_own_opt,
        float loss_scale
    ) -> torch::Tensor {
        auto fwd = dev_eng->forward(
            t_sp,
            t_gl,
            t_dw,
            t_mask,
            c10::nullopt,
            c10::nullopt,
            /*detach_adv_backbone=*/false,
            /*need_adv=*/false
        );

        auto s_logp = torch::where(t_mask, fwd.masked_log_probs_fp32, torch::zeros_like(t_pol));
        auto pol_loss = -(t_pol * s_logp).sum(-1).mean();
        auto val_loss = torch::mse_loss(fwd.v_dp_fp32, t_vdp);

        auto wait_loss = F::binary_cross_entropy_with_logits(
            fwd.wait_logits_fp32,
            t_wait,
            F::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(dev_eng->wait_pw_tensor)
        );
        if (t_own_opt.has_value()) {
            wait_loss = wait_loss + 0.5f * F::binary_cross_entropy_with_logits(fwd.own_logits_fp32, t_own_opt.value());
        }

        auto neg_inf = torch::full_like(t_pol, -1e9f);
        auto t_top1 = torch::where(t_mask, t_pol, neg_inf).argmax(-1);
        auto s_top1 = torch::where(t_mask, fwd.masked_log_probs_fp32, neg_inf).argmax(-1);
        auto top1_acc = (s_top1 == t_top1).to(torch::kFloat32).mean();

        auto total_loss = (pol_loss + value_loss_coef * val_loss + wait_loss_coef * wait_loss) * loss_scale;
        total_loss.backward();
        return torch::stack({pol_loss.detach(), val_loss.detach(), wait_loss.detach(), top1_acc.detach()});
    };

    const size_t num_devs = 1 + eng->replicas.size();
    if (num_devs > 1 && B >= static_cast<int64_t>(num_devs)) {
        eng->reset_sl_cuda_graph();
        const int64_t base_b = B / static_cast<int64_t>(num_devs);
        const int64_t rem_b = B % static_cast<int64_t>(num_devs);
        std::vector<std::pair<int64_t, int64_t>> slices(num_devs);
        int64_t cursor = 0;
        for (size_t k = 0; k < num_devs; ++k) {
            const int64_t sub_b = base_b + (static_cast<int64_t>(k) < rem_b ? 1 : 0);
            slices[k] = {cursor, sub_b};
            cursor += sub_b;
        }

        std::vector<std::array<float, 4>> sub_metrics(num_devs, {0.0f, 0.0f, 0.0f, 0.0f});
        auto run_shard = [&](size_t k, TorchEngineImpl* dev_eng) {
            c10::OptionalDeviceGuard shard_guard(dev_eng->device);
            for (auto& p : dev_eng->master_params) {
                if (p.grad().defined()) {
                    p.mutable_grad().reset();
                }
            }
            const auto [off, sub_b] = slices[k];
            const float w_k = static_cast<float>(sub_b) / static_cast<float>(B);
            auto d = dev_eng->device;
            auto t_sp = torch::from_blob(const_cast<float*>(pub_sp + off * 96 * 34), {sub_b, 96, 34}, torch::kFloat32).to(d);
            auto t_gl = torch::from_blob(const_cast<float*>(pub_gl + off * 64), {sub_b, 64}, torch::kFloat32).to(d);
            auto t_dw = torch::from_blob(const_cast<float*>(delta_w + off * 4), {sub_b, 4}, torch::kFloat32).to(d);
            auto t_mask = masks_u64_to_bool(legal_masks + off, sub_b, d);
            auto t_pol = torch::from_blob(const_cast<float*>(target_policy + off * 46), {sub_b, 46}, torch::kFloat32).to(d);
            auto t_vdp = torch::from_blob(const_cast<float*>(target_v_dp + off * 4), {sub_b, 4}, torch::kFloat32).to(d);
            auto t_wait = torch::from_blob(const_cast<float*>(target_wait + off * 3 * 34), {sub_b, 3, 34}, torch::kFloat32).to(d);
            c10::optional<torch::Tensor> t_own_opt = c10::nullopt;
            if (has_owns) {
                t_own_opt = torch::from_blob(const_cast<float*>(target_owns_nullable + off * 3 * 34), {sub_b, 3, 34}, torch::kFloat32).to(d);
            }
            auto m4_cpu = run_sl_on_engine(dev_eng, t_sp, t_gl, t_dw, t_mask, t_pol, t_vdp, t_wait, t_own_opt, w_k).to(torch::kCPU);
            const float* mp = m4_cpu.data_ptr<float>();
            sub_metrics[k] = {mp[0] * w_k, mp[1] * w_k, mp[2] * w_k, mp[3] * w_k};
        };

        std::vector<std::thread> workers;
        workers.reserve(num_devs - 1);
        for (size_t r = 0; r < eng->replicas.size(); ++r) {
            TorchEngineImpl* rep_ptr = eng->replicas[r].get();
            const size_t k = r + 1;
            workers.emplace_back([&, k, rep_ptr]() { run_shard(k, rep_ptr); });
        }
        run_shard(0, eng);
        for (auto& th : workers) {
            th.join();
        }

        accumulate_replica_gradients(eng);
        float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay);
        eng->broadcast_params_to_replicas();

        float agg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t k = 0; k < num_devs; ++k) {
            for (int m = 0; m < 4; ++m) {
                agg[m] += sub_metrics[k][static_cast<size_t>(m)];
            }
        }
        out_metrics5[0] = agg[0];
        out_metrics5[1] = agg[1];
        out_metrics5[2] = agg[2];
        out_metrics5[3] = gnorm;
        out_metrics5[4] = agg[3];
        return;
    }

    auto run_fwd_loss_bwd = [&](
        const torch::Tensor& t_sp,
        const torch::Tensor& t_gl,
        const torch::Tensor& t_dw,
        const torch::Tensor& t_mask,
        const torch::Tensor& t_pol,
        const torch::Tensor& t_vdp,
        const torch::Tensor& t_wait,
        const c10::optional<torch::Tensor>& t_own_opt
    ) -> torch::Tensor {
        return run_sl_on_engine(eng, t_sp, t_gl, t_dw, t_mask, t_pol, t_vdp, t_wait, t_own_opt, 1.0f);
    };

#ifdef JANRI_HAS_CUDA_GRAPH
    eng->reset_rl_cuda_graph();
    const bool allow_graph = dev.is_cuda()
        && (B >= 64)
        && (std::getenv("JANRI_DISABLE_CUDA_GRAPH") == nullptr);
    if (allow_graph) {
        auto& gs = eng->sl_graph;
        const bool same_sig = gs.captured
            && gs.B == B
            && gs.has_owns == has_owns
            && std::abs(gs.value_loss_coef - value_loss_coef) < 1e-7f
            && std::abs(gs.wait_loss_coef - wait_loss_coef) < 1e-7f;

        if (!same_sig) {
            eng->reset_sl_cuda_graph();
            torch::cuda::synchronize(dev.index());
            gs.B = B;
            gs.has_owns = has_owns;
            gs.value_loss_coef = value_loss_coef;
            gs.wait_loss_coef = wait_loss_coef;
            gs.stream = at::cuda::getStreamFromPool(false, dev.index());
            gs.graph = std::make_unique<at::cuda::CUDAGraph>();

            auto f_opts = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
            auto b_opts = torch::TensorOptions().dtype(torch::kBool).device(dev);
            gs.g_sp = torch::empty({B, 96, 34}, f_opts);
            gs.g_gl = torch::empty({B, 64}, f_opts);
            gs.g_dw = torch::empty({B, 4}, f_opts);
            gs.g_mask = torch::empty({B, 46}, b_opts);
            gs.g_pol = torch::empty({B, 46}, f_opts);
            gs.g_vdp = torch::empty({B, 4}, f_opts);
            gs.g_wait = torch::empty({B, 3, 34}, f_opts);
            if (has_owns) {
                gs.g_own = torch::empty({B, 3, 34}, f_opts);
            }
            gs.g_metrics4 = torch::zeros({4}, f_opts);

            at::cuda::CUDAStreamGuard guard(gs.stream.value());
            gs.g_sp.copy_(torch::from_blob(const_cast<float*>(pub_sp), {B, 96, 34}, torch::kFloat32));
            gs.g_gl.copy_(torch::from_blob(const_cast<float*>(pub_gl), {B, 64}, torch::kFloat32));
            gs.g_dw.copy_(torch::from_blob(const_cast<float*>(delta_w), {B, 4}, torch::kFloat32));
            gs.g_mask.copy_(masks_u64_to_bool(legal_masks, B, torch::kCPU));
            gs.g_pol.copy_(torch::from_blob(const_cast<float*>(target_policy), {B, 46}, torch::kFloat32));
            gs.g_vdp.copy_(torch::from_blob(const_cast<float*>(target_v_dp), {B, 4}, torch::kFloat32));
            gs.g_wait.copy_(torch::from_blob(const_cast<float*>(target_wait), {B, 3, 34}, torch::kFloat32));
            c10::optional<torch::Tensor> own_opt = c10::nullopt;
            if (has_owns) {
                gs.g_own.copy_(torch::from_blob(const_cast<float*>(target_owns_nullable), {B, 3, 34}, torch::kFloat32));
                own_opt = gs.g_own;
            }

            // Warmup on capture stream to allocate persistent `.grad()` buffers & cuBLAS/cuDNN handles,
            // then release temporary activation cache before capturing the graph's private memory pool!
            for (int w = 0; w < 2; ++w) {
                for (auto& p : eng->master_params) {
                    if (p.grad().defined()) {
                        p.grad().zero_();
                    }
                }
                auto tmp_m4 = run_fwd_loss_bwd(gs.g_sp, gs.g_gl, gs.g_dw, gs.g_mask, gs.g_pol, gs.g_vdp, gs.g_wait, own_opt);
                (void)tmp_m4;
            }
            gs.stream.value().synchronize();
            c10::cuda::CUDACachingAllocator::emptyCache();

            // Capture zero_grad + forward + loss + backward into a single static CUDA Graph
            {
                std::vector<torch::Tensor> cap_grads;
                cap_grads.reserve(eng->master_params.size());
                for (auto& p : eng->master_params) {
                    if (p.grad().defined()) {
                        cap_grads.push_back(p.grad());
                    }
                }
                gs.graph->capture_begin();
                if (!cap_grads.empty()) {
                    torch::_foreach_zero_(cap_grads);
                }
                auto m4 = run_fwd_loss_bwd(gs.g_sp, gs.g_gl, gs.g_dw, gs.g_mask, gs.g_pol, gs.g_vdp, gs.g_wait, own_opt);
                gs.g_metrics4.copy_(m4);
                gs.graph->capture_end();
            }
            gs.stream.value().synchronize();
            gs.captured = true;

            // Replay once immediately on step-1 inputs so `p.grad()` and `g_metrics4` hold exact post-capture values
            gs.graph->replay();
            float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay, /*keep_grad_buffers=*/true);
            auto packed_cpu = gs.g_metrics4.to(torch::kCPU);
            const float* p_ptr = packed_cpu.data_ptr<float>();
            out_metrics5[0] = p_ptr[0];
            out_metrics5[1] = p_ptr[1];
            out_metrics5[2] = p_ptr[2];
            out_metrics5[3] = gnorm;
            out_metrics5[4] = p_ptr[3];
            return;
        }

        // Fast steady-state CUDA Graph replay (`1` WDDM driver launch for all ~1,700 fwd+bwd kernels!)
        at::cuda::CUDAStreamGuard guard(gs.stream.value());
        gs.g_sp.copy_(torch::from_blob(const_cast<float*>(pub_sp), {B, 96, 34}, torch::kFloat32));
        gs.g_gl.copy_(torch::from_blob(const_cast<float*>(pub_gl), {B, 64}, torch::kFloat32));
        gs.g_dw.copy_(torch::from_blob(const_cast<float*>(delta_w), {B, 4}, torch::kFloat32));
        gs.g_mask.copy_(masks_u64_to_bool(legal_masks, B, torch::kCPU));
        gs.g_pol.copy_(torch::from_blob(const_cast<float*>(target_policy), {B, 46}, torch::kFloat32));
        gs.g_vdp.copy_(torch::from_blob(const_cast<float*>(target_v_dp), {B, 4}, torch::kFloat32));
        gs.g_wait.copy_(torch::from_blob(const_cast<float*>(target_wait), {B, 3, 34}, torch::kFloat32));
        if (has_owns) {
            gs.g_own.copy_(torch::from_blob(const_cast<float*>(target_owns_nullable), {B, 3, 34}, torch::kFloat32));
        }

        gs.graph->replay();
        float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay, /*keep_grad_buffers=*/true);
        auto packed_cpu = gs.g_metrics4.to(torch::kCPU);
        const float* p_ptr = packed_cpu.data_ptr<float>();
        out_metrics5[0] = p_ptr[0];
        out_metrics5[1] = p_ptr[1];
        out_metrics5[2] = p_ptr[2];
        out_metrics5[3] = gnorm;
        out_metrics5[4] = p_ptr[3];
        return;
    }
#endif

    eng->reset_sl_cuda_graph();
    auto t_sp = torch::from_blob(const_cast<float*>(pub_sp), {B, 96, 34}, torch::kFloat32).to(dev);
    auto t_gl = torch::from_blob(const_cast<float*>(pub_gl), {B, 64}, torch::kFloat32).to(dev);
    auto t_dw = torch::from_blob(const_cast<float*>(delta_w), {B, 4}, torch::kFloat32).to(dev);
    auto t_mask = masks_u64_to_bool(legal_masks, B, dev);
    auto t_pol = torch::from_blob(const_cast<float*>(target_policy), {B, 46}, torch::kFloat32).to(dev);
    auto t_vdp = torch::from_blob(const_cast<float*>(target_v_dp), {B, 4}, torch::kFloat32).to(dev);
    auto t_wait = torch::from_blob(const_cast<float*>(target_wait), {B, 3, 34}, torch::kFloat32).to(dev);
    c10::optional<torch::Tensor> t_own_opt = c10::nullopt;
    if (has_owns) {
        t_own_opt = torch::from_blob(const_cast<float*>(target_owns_nullable), {B, 3, 34}, torch::kFloat32).to(dev);
    }

    auto m4_dev = run_fwd_loss_bwd(t_sp, t_gl, t_dw, t_mask, t_pol, t_vdp, t_wait, t_own_opt);
    float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay);

    auto packed = m4_dev.to(torch::kCPU);
    const float* p_ptr = packed.data_ptr<float>();
    out_metrics5[0] = p_ptr[0];
    out_metrics5[1] = p_ptr[1];
    out_metrics5[2] = p_ptr[2];
    out_metrics5[3] = gnorm;
    out_metrics5[4] = p_ptr[3];
}

// Offline MPO + Empirical-Bayes AdvHead calibration step (`beta_mpo = 4.0`).
void janri_torch_train_mpo_step(
    void* handle,
    int64_t B,
    const float* pub_sp,
    const float* pub_gl,
    const float* delta_w,
    const uint64_t* legal_masks,
    const int64_t* actions,       // [B]
    const float* target_adv,      // [B] empirical GAE/MC advantage for taken action
    const float* target_v_dp,     // [B, 4]
    const float* prior_log_probs, // [B, 46] SL anchor log_pi
    float beta_mpo,
    float base_lr,
    float max_grad_norm,
    float ema_decay,
    float* out_metrics5 // [mpo_pol_loss, adv_loss, val_loss, grad_norm, top1_acc]
) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    eng->reset_sl_cuda_graph();
    eng->reset_rl_cuda_graph();
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);

    auto run_mpo_on_engine = [&](
        TorchEngineImpl* dev_eng,
        int64_t off,
        int64_t sub_b,
        float loss_scale
    ) -> torch::Tensor {
        auto d = dev_eng->device;
        auto t_sp = torch::from_blob(const_cast<float*>(pub_sp + off * 96 * 34), {sub_b, 96, 34}, torch::kFloat32).to(d);
        auto t_gl = torch::from_blob(const_cast<float*>(pub_gl + off * 64), {sub_b, 64}, torch::kFloat32).to(d);
        auto t_dw = torch::from_blob(const_cast<float*>(delta_w + off * 4), {sub_b, 4}, torch::kFloat32).to(d);
        auto t_mask = masks_u64_to_bool(legal_masks + off, sub_b, d);
        auto t_act = torch::from_blob(const_cast<int64_t*>(actions + off), {sub_b, 1}, torch::kInt64).to(d);
        auto t_adv = torch::from_blob(const_cast<float*>(target_adv + off), {sub_b}, torch::kFloat32).to(d);
        auto t_vdp = torch::from_blob(const_cast<float*>(target_v_dp + off * 4), {sub_b, 4}, torch::kFloat32).to(d);
        auto t_prior_lp = torch::from_blob(const_cast<float*>(prior_log_probs + off * 46), {sub_b, 46}, torch::kFloat32).to(d);

        auto fwd = dev_eng->forward(t_sp, t_gl, t_dw, t_mask, c10::nullopt, c10::nullopt);

        auto pred_a_taken = fwd.adv_fp32.gather(1, t_act).squeeze(1);
        auto adv_loss = torch::mse_loss(pred_a_taken, t_adv);
        auto val_loss = torch::mse_loss(fwd.v_dp_fp32, t_vdp);

        // Non-parametric MPO E-step target distribution `q(a|s) ∝ pi_prior(a|s) * exp(beta_mpo * A_EB_detached(s, a))`
        auto q_logits = torch::where(
            t_mask,
            t_prior_lp + beta_mpo * fwd.adv_fp32.detach(),
            torch::full_like(t_prior_lp, -1e9f)
        );
        auto q_probs = torch::softmax(q_logits, -1);
        auto s_logp = torch::where(t_mask, fwd.masked_log_probs_fp32, torch::zeros_like(t_prior_lp));
        auto mpo_pol_loss = -(q_probs * s_logp).sum(-1).mean();

        auto s_masked = torch::where(t_mask, fwd.masked_log_probs_fp32, torch::full_like(t_prior_lp, -1e9f));
        auto top1_acc = (s_masked.argmax(-1) == q_logits.argmax(-1)).to(torch::kFloat32).mean();

        auto total_loss = (mpo_pol_loss + adv_loss + val_loss) * loss_scale;
        total_loss.backward();
        return torch::stack({mpo_pol_loss.detach(), adv_loss.detach(), val_loss.detach(), top1_acc.detach()});
    };

    const size_t num_devs = 1 + eng->replicas.size();
    if (num_devs > 1 && B >= static_cast<int64_t>(num_devs)) {
        const int64_t base_b = B / static_cast<int64_t>(num_devs);
        const int64_t rem_b = B % static_cast<int64_t>(num_devs);
        std::vector<std::pair<int64_t, int64_t>> slices(num_devs);
        int64_t cursor = 0;
        for (size_t k = 0; k < num_devs; ++k) {
            const int64_t sub_b = base_b + (static_cast<int64_t>(k) < rem_b ? 1 : 0);
            slices[k] = {cursor, sub_b};
            cursor += sub_b;
        }

        std::vector<std::array<float, 4>> sub_metrics(num_devs, {0.0f, 0.0f, 0.0f, 0.0f});
        auto run_shard = [&](size_t k, TorchEngineImpl* dev_eng) {
            c10::OptionalDeviceGuard shard_guard(dev_eng->device);
            for (auto& p : dev_eng->master_params) {
                if (p.grad().defined()) {
                    p.mutable_grad().reset();
                }
            }
            const auto [off, sub_b] = slices[k];
            const float w_k = static_cast<float>(sub_b) / static_cast<float>(B);
            auto m4_cpu = run_mpo_on_engine(dev_eng, off, sub_b, w_k).to(torch::kCPU);
            const float* mp = m4_cpu.data_ptr<float>();
            sub_metrics[k] = {mp[0] * w_k, mp[1] * w_k, mp[2] * w_k, mp[3] * w_k};
        };

        std::vector<std::thread> workers;
        workers.reserve(num_devs - 1);
        for (size_t r = 0; r < eng->replicas.size(); ++r) {
            TorchEngineImpl* rep_ptr = eng->replicas[r].get();
            const size_t k = r + 1;
            workers.emplace_back([&, k, rep_ptr]() { run_shard(k, rep_ptr); });
        }
        run_shard(0, eng);
        for (auto& th : workers) {
            th.join();
        }

        accumulate_replica_gradients(eng);
        float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay);
        eng->broadcast_params_to_replicas();

        float agg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (size_t k = 0; k < num_devs; ++k) {
            for (int m = 0; m < 4; ++m) {
                agg[m] += sub_metrics[k][static_cast<size_t>(m)];
            }
        }
        out_metrics5[0] = agg[0];
        out_metrics5[1] = agg[1];
        out_metrics5[2] = agg[2];
        out_metrics5[3] = gnorm;
        out_metrics5[4] = agg[3];
        return;
    }

    auto packed = run_mpo_on_engine(eng, 0, B, 1.0f).to(torch::kCPU);
    float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay);

    const float* p_ptr = packed.data_ptr<float>();
    out_metrics5[0] = p_ptr[0];
    out_metrics5[1] = p_ptr[1];
    out_metrics5[2] = p_ptr[2];
    out_metrics5[3] = gnorm;
    out_metrics5[4] = p_ptr[3];
}

// Unified Online RL (`v1` KL-PPO and `v2` Multi-Ruleset R-NaD + Dual-Head Critic + TableValueHead + HL-Gauss) autograd step.
void janri_torch_train_rl_step(
    void* handle,
    int64_t B,
    const float* pub_sp,
    const float* pub_gl,
    const float* v2_sp_nullable,
    const float* v2_gl_nullable,
    const uint32_t* events_u32_nullable,
    const uint8_t* event_lens_nullable,
    const float* table_obs_nullable,
    const float* delta_w,
    const float* rank_w,          // [B, 4] ruleset weights w
    const uint64_t* legal_masks,
    const int64_t* actions,       // [B]
    const float* old_log_probs,   // [B] behavior log_pi(a_t | s_t)
    const float* ref_log_probs,   // [B, 46] anchor policy log_pi_reg(. | s_t)
    const float* advantages,      // [B] batch-normalized PPO surrogate advantages
    const float* raw_advantages,  // [B] unnormalized physical rank-utility GAE targets for AdvHead
    const float* target_v_dp,     // [B, 4] terminal/bootstrapped zero-sum rank target
    const float* terminal_v_dp_nullable, // [B, 4] exact unbiased Hanchan terminal rank target for TableValueHead
    const float* kyoku_net_delta_nullable, // [B] single-kyoku net point delta in points for HL-Gauss
    const float* kyoku_step_weights_nullable, // [B] inverse kyoku step-count weights `1.0 / K` for unbiased TableValueHead & HL-Gauss
    const float* actor_active_mask, // [B] 0.0 on forced steps (`is_forced`), 1.0 on active steps
    const float* kl_active_mask,    // [B] 1.0 iff `!is_forced` (local analytical KL anchor)
    const float* ora_sp_nullable, // [B, 24, 34] optional for v2 Dual-Head Critic & online Aux anti-forgetting
    const float* ora_gl_nullable, // [B, 24]
    float clip_eps,
    float beta_kl,
    float entropy_bonus_coef,
    float oracle_critic_weight,   // alpha in [0, 1] for v2 Dual-Head Critic
    float base_lr,
    float max_grad_norm,
    float ema_decay,
    float* out_metrics9 // [pol_loss, val_loss, kl_div, ora_val_loss, grad_norm, pol_ent, clip_frac, tbl_val_loss, hlg_loss]
) {
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    eng->reset_sl_cuda_graph();
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);

    const bool has_ora = (ora_sp_nullable != nullptr && ora_gl_nullable != nullptr);
    const bool has_term_vdp = eng->is_v2 && (terminal_v_dp_nullable != nullptr);
    const bool has_kyoku_delta = eng->is_v2 && (kyoku_net_delta_nullable != nullptr);
    const bool has_kyoku_weights = eng->is_v2 && (kyoku_step_weights_nullable != nullptr);
    // Query VRAM capacity ONCE outside `CUDAGraph::capture_begin()`: GPUs with >= 28 GiB usable VRAM
    // (e.g. 32GB RTX 5090 / 96GB Blackwell G4 / 40-80GB A100) execute monolithic `1 x 1024` CUDAGraphs
    // without 2-way parameter re-reads, while <= 24 GiB GPUs (3090 Ti / L4) retain `2 x 512` micro-chunks.
    const bool large_vram_32g = eng->is_large_vram_device();

    auto run_rl_fwd_loss_bwd = [&](
        const torch::Tensor& t_sp,
        const torch::Tensor& t_gl,
        const torch::Tensor& t_dw,
        const torch::Tensor& t_rw,
        const torch::Tensor& t_mask,
        const torch::Tensor& t_act,
        const torch::Tensor& t_old_lp,
        const torch::Tensor& t_ref_lp,
        const torch::Tensor& t_adv,
        const torch::Tensor& t_raw_adv,
        const torch::Tensor& t_vdp,
        const torch::Tensor& t_active,
        const torch::Tensor& t_kl_active,
        const c10::optional<torch::Tensor>& t_osp,
        const c10::optional<torch::Tensor>& t_ogl,
        const c10::optional<torch::Tensor>& t_v2sp,
        const c10::optional<torch::Tensor>& t_v2gl,
        const c10::optional<torch::Tensor>& t_ev_tok,
        const c10::optional<torch::Tensor>& t_ev_len,
        const c10::optional<torch::Tensor>& t_tbl,
        const c10::optional<torch::Tensor>& t_term_opt,
        const c10::optional<torch::Tensor>& t_kdelta_opt,
        const c10::optional<torch::Tensor>& t_kweight_opt,
        const torch::Tensor& t_scalars4 // [clip_eps, beta_kl, entropy_bonus_coef, ora_active_flag]
    ) -> torch::Tensor {
        const int64_t total_B = t_sp.size(0);
        const int64_t n_chunks =
            (!large_vram_32g && total_B >= 768 && (total_B % 2 == 0)) ? 2 : 1;
        const int64_t sub_B = total_B / n_chunks;

        auto c_eps = t_scalars4.select(0, 0);
        auto b_kl = t_scalars4.select(0, 1);
        auto ent_coef = t_scalars4.select(0, 2);
        auto ora_flag = t_scalars4.select(0, 3);

        // Precompute exact global `[total_B]` normalization denominators so 2-way micro-accumulation
        // (`2 x 512` inside a single static CUDA Graph, cutting peak activation VRAM by ~7.5 GiB and
        // preventing Windows WDDM shared-VRAM PCIe paging!) is 100% mathematically identical to monolithic `total_B`!
        auto full_real_row = (t_active >= -0.25f).to(torch::kFloat32);
        auto full_act_mask = (t_active > 0.5f).to(torch::kFloat32);
        auto full_kl_mask = (t_kl_active > 0.5f).to(torch::kFloat32) * full_real_row;
        auto full_v_weight = torch::where(
            t_active > 0.5f,
            torch::ones_like(t_active),
            torch::where(t_active >= -0.25f, torch::full_like(t_active, 0.25f), torch::zeros_like(t_active))
        );
        auto active_denom = full_act_mask.sum().clamp_min(1.0f);
        auto kl_denom = full_kl_mask.sum().clamp_min(1.0f);
        auto v_denom = full_v_weight.sum().clamp_min(1.0f);
        auto full_kw = (eng->is_v2 && t_kweight_opt.has_value())
            ? (full_v_weight * t_kweight_opt.value().clamp_min(0.0f))
            : full_v_weight;
        auto kw_denom = full_kw.sum().clamp_min(1e-6f);
        auto aux_denom = full_real_row.sum().clamp_min(1.0f) * static_cast<float>(3 * kNumTiles);

        auto metrics_acc = torch::zeros({8}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        auto zero_f32 = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));

        for (int64_t ci = 0; ci < n_chunks; ++ci) {
            const int64_t off = ci * sub_B;
            const int64_t end = off + sub_B;
            const int64_t cur_B = sub_B;

            auto s_sp = (n_chunks == 1) ? t_sp : t_sp.slice(0, off, end);
            auto s_gl = (n_chunks == 1) ? t_gl : t_gl.slice(0, off, end);
            auto s_dw = (n_chunks == 1) ? t_dw : t_dw.slice(0, off, end);
            auto s_rw = (n_chunks == 1) ? t_rw : t_rw.slice(0, off, end);
            auto s_mask = (n_chunks == 1) ? t_mask : t_mask.slice(0, off, end);
            auto s_act = (n_chunks == 1) ? t_act : t_act.slice(0, off, end);
            auto s_old_lp = (n_chunks == 1) ? t_old_lp : t_old_lp.slice(0, off, end);
            auto s_ref_lp = (n_chunks == 1) ? t_ref_lp : t_ref_lp.slice(0, off, end);
            auto s_adv = (n_chunks == 1) ? t_adv : t_adv.slice(0, off, end);
            auto s_raw_adv = (n_chunks == 1) ? t_raw_adv : t_raw_adv.slice(0, off, end);
            auto s_vdp = (n_chunks == 1) ? t_vdp : t_vdp.slice(0, off, end);

            auto real_row = (n_chunks == 1) ? full_real_row : full_real_row.slice(0, off, end);
            auto act_mask = (n_chunks == 1) ? full_act_mask : full_act_mask.slice(0, off, end);
            auto kl_mask = (n_chunks == 1) ? full_kl_mask : full_kl_mask.slice(0, off, end);
            auto v_weight = (n_chunks == 1) ? full_v_weight : full_v_weight.slice(0, off, end);
            auto kw = (n_chunks == 1) ? full_kw : full_kw.slice(0, off, end);

            auto slice_opt = [&](const c10::optional<torch::Tensor>& opt) -> c10::optional<torch::Tensor> {
                if (!opt.has_value()) return c10::nullopt;
                return (n_chunks == 1) ? opt : c10::optional<torch::Tensor>(opt.value().slice(0, off, end));
            };
            auto s_osp = slice_opt(t_osp);
            auto s_ogl = slice_opt(t_ogl);
            auto s_v2sp = slice_opt(t_v2sp);
            auto s_v2gl = slice_opt(t_v2gl);
            auto s_ev_tok = slice_opt(t_ev_tok);
            auto s_ev_len = slice_opt(t_ev_len);
            auto s_tbl = slice_opt(t_tbl);
            auto s_term_opt = slice_opt(t_term_opt);
            auto s_kdelta_opt = slice_opt(t_kdelta_opt);

            auto fwd = eng->forward(
                s_sp, s_gl, s_dw, s_mask, s_osp, s_ogl,
                /*detach_adv_backbone=*/true, /*need_adv=*/true,
                s_v2sp, s_v2gl, s_ev_tok, s_ev_len, s_tbl
            );

            auto new_lp = fwd.masked_log_probs_fp32.gather(1, s_act).squeeze(1);
            auto ratio = torch::exp((new_lp - s_old_lp).clamp(-10.0f, 10.0f));
            auto surr1 = ratio * s_adv;
            auto ratio_clipped = torch::minimum(torch::maximum(ratio, 1.0f - c_eps), 1.0f + c_eps);
            auto surr2 = ratio_clipped * s_adv;
            auto pol_loss = -(torch::min(surr1, surr2) * act_mask).sum() / active_denom;

            auto s_lp = torch::where(s_mask, fwd.masked_log_probs_fp32, torch::zeros_like(s_ref_lp));
            auto r_lp = torch::where(s_mask, s_ref_lp, torch::zeros_like(s_ref_lp));
            auto kl_per_state = (fwd.probs_fp32 * (s_lp - r_lp)).sum(-1);
            auto kl_loss = (kl_per_state * kl_mask).sum() / kl_denom;

            auto ent_per_state_live = -(fwd.probs_fp32 * s_lp).sum(-1);
            auto pol_entropy_live = (ent_per_state_live * act_mask).sum() / active_denom;

            auto rms_w_sq = eng->is_v2
                ? s_rw.pow(2).mean(-1).clamp_min(0.0625f)
                : torch::ones_like(act_mask);
            auto target_u = (s_rw * s_vdp).sum(-1);
            auto pred_u = (s_rw * fwd.v_dp_fp32).sum(-1);
            auto per_pub_v = (fwd.v_dp_fp32 - s_vdp).pow(2).mean(-1) + 0.5f * (pred_u - target_u).pow(2) / rms_w_sq;
            auto pub_val_loss = (per_pub_v * v_weight).sum() / v_denom;

            torch::Tensor ora_val_loss = zero_f32;
            if (fwd.oracle_v_dp_fp32.has_value()) {
                auto pred_ora_u = (s_rw * fwd.oracle_v_dp_fp32.value()).sum(-1);
                auto per_ora_v = (fwd.oracle_v_dp_fp32.value() - s_vdp).pow(2).mean(-1) + 0.5f * (pred_ora_u - target_u).pow(2) / rms_w_sq;
                ora_val_loss = (per_ora_v * v_weight).sum() / v_denom;
            }

            torch::Tensor tbl_val_loss = zero_f32;
            torch::Tensor hlg_loss = zero_f32;
            if (eng->is_v2) {
                const auto& t_term_vdp = s_term_opt.has_value() ? s_term_opt.value() : s_vdp;
                auto term_u = (s_rw * t_term_vdp).sum(-1);
                auto pred_tbl_u = (s_rw * fwd.table_v_dp_fp32).sum(-1);
                auto per_tbl_v = (fwd.table_v_dp_fp32 - t_term_vdp).pow(2).mean(-1) + 0.5f * (pred_tbl_u - term_u).pow(2) / rms_w_sq;
                tbl_val_loss = (per_tbl_v * kw).sum() / kw_denom;

                if (s_kdelta_opt.has_value()) {
                    auto mu = s_kdelta_opt.value().clamp(kHlGaussMinPts, kHlGaussMaxPts);
                    const float inv_sqrt2_sig = 1.0f / (1.41421356f * kHlGaussSigmaPts);
                    auto cdfs = 0.5f * (1.0f + torch::erf((eng->hlg_edges_50.unsqueeze(0) - mu) * inv_sqrt2_sig));
                    auto ones_col = torch::ones({cur_B, 1}, cdfs.options());
                    auto zeros_col = torch::zeros({cur_B, 1}, cdfs.options());
                    auto cdf_hi = torch::cat({cdfs, ones_col}, 1);
                    auto cdf_lo = torch::cat({zeros_col, cdfs}, 1);
                    auto p_hlg = (cdf_hi - cdf_lo).clamp_min(0.0f);

                    auto pub_hlg_ce = -(p_hlg * torch::log_softmax(fwd.pub_hlg_logits_fp32, -1)).sum(-1);
                    hlg_loss = (pub_hlg_ce * kw).sum() / kw_denom;
                    if (fwd.ora_hlg_logits_fp32.has_value()) {
                        auto ora_hlg_ce = -(p_hlg * torch::log_softmax(fwd.ora_hlg_logits_fp32.value(), -1)).sum(-1);
                        hlg_loss = hlg_loss + (ora_hlg_ce * kw).sum() / kw_denom;
                    }
                }
            }

            torch::Tensor aux_online_loss = zero_f32;
            if (s_osp.has_value() && s_ogl.has_value()) {
                const auto& osp = s_osp.value();
                const auto& ogl = s_ogl.value();
                std::vector<torch::Tensor> own_vec, wait_vec;
                own_vec.reserve(3);
                wait_vec.reserve(3);
                for (int opp = 0; opp < 3; ++opp) {
                    own_vec.push_back(osp.select(1, 8 * opp + 0));
                    auto w_raw = osp.select(1, 8 * opp + 6);
                    auto not_furiten = (ogl.slice(1, 8 * opp + 5, 8 * opp + 8).sum(-1, /*keepdim=*/true) < 0.5f).to(torch::kFloat32);
                    wait_vec.push_back(w_raw * not_furiten);
                }
                auto t_own_gt = torch::stack(own_vec, 1);
                auto t_wait_gt = torch::stack(wait_vec, 1);
                auto wl_elem = F::binary_cross_entropy_with_logits(
                    fwd.wait_logits_fp32,
                    t_wait_gt,
                    F::BinaryCrossEntropyWithLogitsFuncOptions()
                        .pos_weight(eng->wait_pw_tensor)
                        .reduction(torch::kNone)
                );
                auto ol_elem = F::binary_cross_entropy_with_logits(
                    fwd.own_logits_fp32,
                    t_own_gt,
                    F::BinaryCrossEntropyWithLogitsFuncOptions().reduction(torch::kNone)
                );
                auto row_mask3 = real_row.view({cur_B, 1, 1});
                auto wl = (wl_elem * row_mask3).sum() / aux_denom;
                auto ol = (ol_elem * row_mask3).sum() / aux_denom;
                aux_online_loss = wl + 0.5f * ol;
            }

            auto pred_a_taken = fwd.adv_fp32.gather(1, s_act).squeeze(1);
            auto aux_adv_loss = (((pred_a_taken - s_raw_adv).pow(2) / rms_w_sq) * act_mask).sum() / active_denom;

            auto total_loss = pol_loss
                + b_kl * kl_loss
                + pub_val_loss
                + ora_flag * ora_val_loss
                + tbl_val_loss
                + 0.10f * hlg_loss
                + 0.25f * aux_adv_loss
                + 0.05f * aux_online_loss
                - ent_coef * pol_entropy_live;

            auto pol_entropy = pol_entropy_live.detach();
            auto clip_frac = ((torch::abs(ratio.detach() - 1.0f) > c_eps).to(torch::kFloat32) * act_mask).sum() / active_denom;

            total_loss.backward();
            metrics_acc = metrics_acc + torch::stack({
                pol_loss.detach(),
                pub_val_loss.detach(),
                kl_loss.detach(),
                ora_val_loss.detach(),
                pol_entropy,
                clip_frac.detach(),
                tbl_val_loss.detach(),
                hlg_loss.detach()
            });
        }
        return metrics_acc;
    };

    float host_scalars4[4] = {
        clip_eps,
        beta_kl,
        (entropy_bonus_coef > 0.0f) ? entropy_bonus_coef : 0.0f,
        (oracle_critic_weight > 0.0f) ? 1.0f : 0.0f
    };

#ifdef JANRI_HAS_CUDA_GRAPH
    const bool has_v2_sp = eng->is_v2 && (v2_sp_nullable != nullptr);
    const bool has_v2_gl = eng->is_v2 && (v2_gl_nullable != nullptr);
    const bool has_tbl = eng->is_v2 && (table_obs_nullable != nullptr);
    const bool has_ev = eng->is_v2 && (events_u32_nullable != nullptr && event_lens_nullable != nullptr);
    const bool allow_rl_graph = dev.is_cuda()
        && eng->replicas.empty()
        && !eng->rl_graph.capture_failed
        && (B >= 64)
        && (std::getenv("JANRI_DISABLE_CUDA_GRAPH") == nullptr);

    if (allow_rl_graph) {
        auto& gs = eng->rl_graph;
        const bool same_sig = gs.captured
            && gs.B == B
            && gs.has_ora == has_ora
            && gs.has_v2_sp == has_v2_sp
            && gs.has_v2_gl == has_v2_gl
            && gs.has_tbl == has_tbl
            && gs.has_ev == has_ev
            && gs.has_term_vdp == has_term_vdp
            && gs.has_kyoku_delta == has_kyoku_delta
            && gs.has_kyoku_weights == has_kyoku_weights;

        auto stage_and_enqueue_h2d = [&]() {
            auto copy_f32 = [](torch::Tensor& h_buf, torch::Tensor& g_buf, const float* src, size_t n_elems) {
                std::memcpy(h_buf.data_ptr<float>(), src, n_elems * sizeof(float));
                g_buf.copy_(h_buf, /*non_blocking=*/true);
            };
            const size_t b_sz = static_cast<size_t>(B);
            copy_f32(gs.h_sp, gs.g_sp, pub_sp, b_sz * 96 * 34);
            copy_f32(gs.h_gl, gs.g_gl, pub_gl, b_sz * 64);
            copy_f32(gs.h_dw, gs.g_dw, delta_w, b_sz * 4);
            copy_f32(gs.h_rw, gs.g_rw, rank_w, b_sz * 4);
            unpack_masks_u64_to_bool(legal_masks, B, gs.h_mask.data_ptr<bool>());
            gs.g_mask.copy_(gs.h_mask, /*non_blocking=*/true);
            std::memcpy(gs.h_act.data_ptr<int64_t>(), actions, b_sz * sizeof(int64_t));
            gs.g_act.copy_(gs.h_act, /*non_blocking=*/true);
            copy_f32(gs.h_old_lp, gs.g_old_lp, old_log_probs, b_sz);
            copy_f32(gs.h_ref_lp, gs.g_ref_lp, ref_log_probs, b_sz * kNumActions);
            copy_f32(gs.h_adv, gs.g_adv, advantages, b_sz);
            copy_f32(gs.h_raw_adv, gs.g_raw_adv, raw_advantages, b_sz);
            copy_f32(gs.h_vdp, gs.g_vdp, target_v_dp, b_sz * 4);
            copy_f32(gs.h_active, gs.g_active, actor_active_mask, b_sz);
            copy_f32(gs.h_kl_active, gs.g_kl_active, kl_active_mask, b_sz);
            copy_f32(gs.h_scalars4, gs.g_scalars4, host_scalars4, 4);
            if (has_ora) {
                copy_f32(gs.h_osp, gs.g_osp, ora_sp_nullable, b_sz * 24 * 34);
                copy_f32(gs.h_ogl, gs.g_ogl, ora_gl_nullable, b_sz * 24);
            }
            if (has_v2_sp) {
                copy_f32(gs.h_v2sp, gs.g_v2sp, v2_sp_nullable, b_sz * 24 * 34);
            }
            if (has_v2_gl) {
                copy_f32(gs.h_v2gl, gs.g_v2gl, v2_gl_nullable, b_sz * 32);
            }
            if (has_tbl) {
                copy_f32(gs.h_tbl, gs.g_tbl, table_obs_nullable, b_sz * 48);
            }
            if (has_ev) {
                std::memcpy(gs.h_ev_tok_i32.data_ptr<int32_t>(), events_u32_nullable, b_sz * kMaxEvents * sizeof(uint32_t));
                gs.g_ev_tok_i32.copy_(gs.h_ev_tok_i32, /*non_blocking=*/true);
                std::memcpy(gs.h_ev_len_u8.data_ptr<uint8_t>(), event_lens_nullable, b_sz * sizeof(uint8_t));
                gs.g_ev_len_u8.copy_(gs.h_ev_len_u8, /*non_blocking=*/true);
            }
            if (has_term_vdp) {
                copy_f32(gs.h_term_vdp, gs.g_term_vdp, terminal_v_dp_nullable, b_sz * 4);
            }
            if (has_kyoku_delta) {
                copy_f32(gs.h_kdelta, gs.g_kdelta, kyoku_net_delta_nullable, b_sz);
            }
            if (has_kyoku_weights) {
                copy_f32(gs.h_kweight, gs.g_kweight, kyoku_step_weights_nullable, b_sz);
            }
        };

        auto invoke_graph_body = [&]() -> torch::Tensor {
            c10::optional<torch::Tensor> osp_opt = has_ora ? c10::optional<torch::Tensor>(gs.g_osp) : c10::nullopt;
            c10::optional<torch::Tensor> ogl_opt = has_ora ? c10::optional<torch::Tensor>(gs.g_ogl) : c10::nullopt;
            c10::optional<torch::Tensor> v2sp_opt = has_v2_sp ? c10::optional<torch::Tensor>(gs.g_v2sp) : c10::nullopt;
            c10::optional<torch::Tensor> v2gl_opt = has_v2_gl ? c10::optional<torch::Tensor>(gs.g_v2gl) : c10::nullopt;
            c10::optional<torch::Tensor> tbl_opt = has_tbl ? c10::optional<torch::Tensor>(gs.g_tbl) : c10::nullopt;
            c10::optional<torch::Tensor> ev_tok_opt = c10::nullopt;
            c10::optional<torch::Tensor> ev_len_opt = c10::nullopt;
            if (has_ev) {
                ev_tok_opt = gs.g_ev_tok_i32.to(torch::kInt64);
                ev_len_opt = gs.g_ev_len_u8.to(torch::kInt64).clamp_max(kMaxEvents);
            }
            c10::optional<torch::Tensor> term_opt = has_term_vdp ? c10::optional<torch::Tensor>(gs.g_term_vdp) : c10::nullopt;
            c10::optional<torch::Tensor> kd_opt = has_kyoku_delta ? c10::optional<torch::Tensor>(gs.g_kdelta) : c10::nullopt;
            c10::optional<torch::Tensor> kw_opt = has_kyoku_weights ? c10::optional<torch::Tensor>(gs.g_kweight) : c10::nullopt;
            return run_rl_fwd_loss_bwd(
                gs.g_sp, gs.g_gl, gs.g_dw, gs.g_rw, gs.g_mask, gs.g_act,
                gs.g_old_lp, gs.g_ref_lp, gs.g_adv, gs.g_raw_adv, gs.g_vdp,
                gs.g_active, gs.g_kl_active, osp_opt, ogl_opt,
                v2sp_opt, v2gl_opt, ev_tok_opt, ev_len_opt, tbl_opt,
                term_opt, kd_opt, kw_opt, gs.g_scalars4
            );
        };

        if (!same_sig) {
            try {
                eng->reset_rl_cuda_graph();
                torch::cuda::synchronize(dev.index());
                c10::cuda::CUDACachingAllocator::emptyCache();
                gs.B = B;
                gs.has_ora = has_ora;
                gs.has_v2_sp = has_v2_sp;
                gs.has_v2_gl = has_v2_gl;
                gs.has_tbl = has_tbl;
                gs.has_ev = has_ev;
                gs.has_term_vdp = has_term_vdp;
                gs.has_kyoku_delta = has_kyoku_delta;
                gs.has_kyoku_weights = has_kyoku_weights;
                gs.stream = at::cuda::getStreamFromPool(false, dev.index());
                gs.graph = std::make_unique<at::cuda::CUDAGraph>();

                auto gf = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
                auto gb = torch::TensorOptions().dtype(torch::kBool).device(dev);
                auto gi64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
                auto gi32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
                auto gu8 = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

                auto hf = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU).pinned_memory(true);
                auto hb = torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU).pinned_memory(true);
                auto hi64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU).pinned_memory(true);
                auto hi32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU).pinned_memory(true);
                auto hu8 = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true);

                gs.g_sp = torch::empty({B, 96, 34}, gf);       gs.h_sp = torch::empty({B, 96, 34}, hf);
                gs.g_gl = torch::empty({B, 64}, gf);           gs.h_gl = torch::empty({B, 64}, hf);
                gs.g_dw = torch::empty({B, 4}, gf);            gs.h_dw = torch::empty({B, 4}, hf);
                gs.g_rw = torch::empty({B, 4}, gf);            gs.h_rw = torch::empty({B, 4}, hf);
                gs.g_mask = torch::empty({B, kNumActions}, gb);gs.h_mask = torch::empty({B, kNumActions}, hb);
                gs.g_act = torch::empty({B, 1}, gi64);         gs.h_act = torch::empty({B, 1}, hi64);
                gs.g_old_lp = torch::empty({B}, gf);           gs.h_old_lp = torch::empty({B}, hf);
                gs.g_ref_lp = torch::empty({B, kNumActions}, gf); gs.h_ref_lp = torch::empty({B, kNumActions}, hf);
                gs.g_adv = torch::empty({B}, gf);              gs.h_adv = torch::empty({B}, hf);
                gs.g_raw_adv = torch::empty({B}, gf);          gs.h_raw_adv = torch::empty({B}, hf);
                gs.g_vdp = torch::empty({B, 4}, gf);           gs.h_vdp = torch::empty({B, 4}, hf);
                gs.g_active = torch::empty({B}, gf);           gs.h_active = torch::empty({B}, hf);
                gs.g_kl_active = torch::empty({B}, gf);        gs.h_kl_active = torch::empty({B}, hf);
                gs.g_scalars4 = torch::empty({4}, gf);         gs.h_scalars4 = torch::empty({4}, hf);
                if (has_ora) {
                    gs.g_osp = torch::empty({B, 24, 34}, gf);  gs.h_osp = torch::empty({B, 24, 34}, hf);
                    gs.g_ogl = torch::empty({B, 24}, gf);      gs.h_ogl = torch::empty({B, 24}, hf);
                }
                if (has_v2_sp) {
                    gs.g_v2sp = torch::empty({B, 24, 34}, gf); gs.h_v2sp = torch::empty({B, 24, 34}, hf);
                }
                if (has_v2_gl) {
                    gs.g_v2gl = torch::empty({B, 32}, gf);     gs.h_v2gl = torch::empty({B, 32}, hf);
                }
                if (has_tbl) {
                    gs.g_tbl = torch::empty({B, 48}, gf);      gs.h_tbl = torch::empty({B, 48}, hf);
                }
                if (has_ev) {
                    gs.g_ev_tok_i32 = torch::empty({B, kMaxEvents}, gi32); gs.h_ev_tok_i32 = torch::empty({B, kMaxEvents}, hi32);
                    gs.g_ev_len_u8 = torch::empty({B}, gu8);               gs.h_ev_len_u8 = torch::empty({B}, hu8);
                }
                if (has_term_vdp) {
                    gs.g_term_vdp = torch::empty({B, 4}, gf);  gs.h_term_vdp = torch::empty({B, 4}, hf);
                }
                if (has_kyoku_delta) {
                    gs.g_kdelta = torch::empty({B, 1}, gf);    gs.h_kdelta = torch::empty({B, 1}, hf);
                }
                if (has_kyoku_weights) {
                    gs.g_kweight = torch::empty({B}, gf);      gs.h_kweight = torch::empty({B}, hf);
                }
                gs.g_metrics8 = torch::zeros({8}, gf);

                at::cuda::CUDAStreamGuard guard(gs.stream.value());
                stage_and_enqueue_h2d();

                for (int w = 0; w < 2; ++w) {
                    for (auto& p : eng->master_params) {
                        if (p.grad().defined()) {
                            p.grad().zero_();
                        }
                    }
                    auto tmp_m8 = invoke_graph_body();
                    (void)tmp_m8;
                }
                gs.stream.value().synchronize();
                c10::cuda::CUDACachingAllocator::emptyCache();

                {
                    std::vector<torch::Tensor> cap_grads;
                    cap_grads.reserve(eng->master_params.size());
                    for (auto& p : eng->master_params) {
                        if (p.grad().defined()) {
                            cap_grads.push_back(p.grad());
                        }
                    }
                    gs.graph->capture_begin();
                    if (!cap_grads.empty()) {
                        torch::_foreach_zero_(cap_grads);
                    }
                    auto m8 = invoke_graph_body();
                    gs.g_metrics8.copy_(m8);
                    gs.graph->capture_end();
                }
                gs.stream.value().synchronize();
                gs.captured = true;

                gs.graph->replay();
                float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay, /*keep_grad_buffers=*/true);
                auto packed_cpu = gs.g_metrics8.to(torch::kCPU);
                const float* p_ptr = packed_cpu.data_ptr<float>();
                out_metrics9[0] = p_ptr[0];
                out_metrics9[1] = p_ptr[1];
                out_metrics9[2] = p_ptr[2];
                out_metrics9[3] = p_ptr[3];
                out_metrics9[4] = gnorm;
                out_metrics9[5] = p_ptr[4];
                out_metrics9[6] = p_ptr[5];
                out_metrics9[7] = p_ptr[6];
                out_metrics9[8] = p_ptr[7];
                return;
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[janri-cuda-graph] RL graph capture fallback to eager: %s\n", e.what());
                eng->reset_rl_cuda_graph();
                eng->rl_graph.capture_failed = true;
                if (dev.is_cuda()) {
                    c10::cuda::CUDACachingAllocator::emptyCache();
                }
            }
        } else {
            // Fast steady-state RL CUDA Graph replay: async pinned H2D + 1 graph launch for all ~4,400 2-microbatch fwd/bwd kernels!
            at::cuda::CUDAStreamGuard guard(gs.stream.value());
            stage_and_enqueue_h2d();
            gs.graph->replay();
            float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay, /*keep_grad_buffers=*/true);
            auto packed_cpu = gs.g_metrics8.to(torch::kCPU);
            const float* p_ptr = packed_cpu.data_ptr<float>();
            out_metrics9[0] = p_ptr[0];
            out_metrics9[1] = p_ptr[1];
            out_metrics9[2] = p_ptr[2];
            out_metrics9[3] = p_ptr[3];
            out_metrics9[4] = gnorm;
            out_metrics9[5] = p_ptr[4];
            out_metrics9[6] = p_ptr[5];
            out_metrics9[7] = p_ptr[6];
            out_metrics9[8] = p_ptr[7];
            return;
        }
    }
    eng->reset_rl_cuda_graph();
#endif

    auto t_sp = torch::from_blob(const_cast<float*>(pub_sp), {B, 96, 34}, torch::kFloat32).to(dev);
    auto t_gl = torch::from_blob(const_cast<float*>(pub_gl), {B, 64}, torch::kFloat32).to(dev);
    auto t_dw = torch::from_blob(const_cast<float*>(delta_w), {B, 4}, torch::kFloat32).to(dev);
    auto t_rw = torch::from_blob(const_cast<float*>(rank_w), {B, 4}, torch::kFloat32).to(dev);
    auto t_mask = masks_u64_to_bool(legal_masks, B, dev);
    auto t_act = torch::from_blob(const_cast<int64_t*>(actions), {B, 1}, torch::kInt64).to(dev);
    auto t_old_lp = torch::from_blob(const_cast<float*>(old_log_probs), {B}, torch::kFloat32).to(dev);
    auto t_ref_lp = torch::from_blob(const_cast<float*>(ref_log_probs), {B, 46}, torch::kFloat32).to(dev);
    auto t_adv = torch::from_blob(const_cast<float*>(advantages), {B}, torch::kFloat32).to(dev);
    auto t_raw_adv = torch::from_blob(const_cast<float*>(raw_advantages), {B}, torch::kFloat32).to(dev);
    auto t_vdp = torch::from_blob(const_cast<float*>(target_v_dp), {B, 4}, torch::kFloat32).to(dev);
    auto t_active = torch::from_blob(const_cast<float*>(actor_active_mask), {B}, torch::kFloat32).to(dev);
    auto t_kl_active = torch::from_blob(const_cast<float*>(kl_active_mask), {B}, torch::kFloat32).to(dev);
    auto t_scalars4 = torch::from_blob(host_scalars4, {4}, torch::kFloat32).to(dev);

    c10::optional<torch::Tensor> t_osp = c10::nullopt;
    c10::optional<torch::Tensor> t_ogl = c10::nullopt;
    if (has_ora) {
        t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable), {B, 24, 34}, torch::kFloat32).to(dev);
        t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable), {B, 24}, torch::kFloat32).to(dev);
    }

    c10::optional<torch::Tensor> t_v2sp = c10::nullopt;
    c10::optional<torch::Tensor> t_v2gl = c10::nullopt;
    c10::optional<torch::Tensor> t_ev_tok = c10::nullopt;
    c10::optional<torch::Tensor> t_ev_len = c10::nullopt;
    c10::optional<torch::Tensor> t_tbl = c10::nullopt;
    c10::optional<torch::Tensor> t_term_opt = c10::nullopt;
    c10::optional<torch::Tensor> t_kd_opt = c10::nullopt;
    c10::optional<torch::Tensor> t_kw_opt = c10::nullopt;
    if (eng->is_v2) {
        if (v2_sp_nullable != nullptr) {
            t_v2sp = torch::from_blob(const_cast<float*>(v2_sp_nullable), {B, 24, 34}, torch::kFloat32).to(dev);
        }
        if (v2_gl_nullable != nullptr) {
            t_v2gl = torch::from_blob(const_cast<float*>(v2_gl_nullable), {B, 32}, torch::kFloat32).to(dev);
        }
        if (table_obs_nullable != nullptr) {
            t_tbl = torch::from_blob(const_cast<float*>(table_obs_nullable), {B, 48}, torch::kFloat32).to(dev);
        }
        if (events_u32_nullable != nullptr && event_lens_nullable != nullptr) {
            int64_t max_l = 0;
            for (int64_t i = 0; i < B; ++i) {
                int64_t li = static_cast<int64_t>(event_lens_nullable[i]);
                if (li > kMaxEvents) li = kMaxEvents;
                if (li > max_l) max_l = li;
            }
            if (max_l > 0) {
                t_ev_tok = torch::from_blob(
                    reinterpret_cast<int32_t*>(const_cast<uint32_t*>(events_u32_nullable)),
                    {B, kMaxEvents},
                    torch::kInt32
                ).slice(1, 0, max_l).contiguous().to(dev, torch::kInt64);
                t_ev_len = torch::from_blob(
                    const_cast<uint8_t*>(event_lens_nullable),
                    {B},
                    torch::kUInt8
                ).to(dev, torch::kInt64).clamp_max(kMaxEvents);
            }
        }
        if (has_term_vdp) {
            t_term_opt = torch::from_blob(const_cast<float*>(terminal_v_dp_nullable), {B, 4}, torch::kFloat32).to(dev);
        }
        if (has_kyoku_delta) {
            t_kd_opt = torch::from_blob(const_cast<float*>(kyoku_net_delta_nullable), {B, 1}, torch::kFloat32).to(dev);
        }
        if (has_kyoku_weights) {
            t_kw_opt = torch::from_blob(const_cast<float*>(kyoku_step_weights_nullable), {B}, torch::kFloat32).to(dev);
        }
    }

    for (auto& p : eng->master_params) {
        if (p.grad().defined()) {
            p.mutable_grad().reset();
        }
    }
    auto packed = run_rl_fwd_loss_bwd(
        t_sp, t_gl, t_dw, t_rw, t_mask, t_act,
        t_old_lp, t_ref_lp, t_adv, t_raw_adv, t_vdp,
        t_active, t_kl_active, t_osp, t_ogl,
        t_v2sp, t_v2gl, t_ev_tok, t_ev_len, t_tbl,
        t_term_opt, t_kd_opt, t_kw_opt, t_scalars4
    ).to(torch::kCPU);
    float gnorm = eng->step_adamw(base_lr, max_grad_norm, ema_decay);

    const float* p_ptr = packed.data_ptr<float>();
    out_metrics9[0] = p_ptr[0];
    out_metrics9[1] = p_ptr[1];
    out_metrics9[2] = p_ptr[2];
    out_metrics9[3] = p_ptr[3];
    out_metrics9[4] = gnorm;
    out_metrics9[5] = p_ptr[4];
    out_metrics9[6] = p_ptr[5];
    out_metrics9[7] = p_ptr[6];
    out_metrics9[8] = p_ptr[7];
}

} // extern "C"
