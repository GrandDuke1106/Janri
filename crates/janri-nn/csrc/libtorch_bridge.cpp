// C++20 libtorch (<torch/torch.h>) BF16/FP32 forward, autograd, and LLRD AdamW engine for Janri.
// Strict numerical invariant: all reductions (RMSNorm, QK-RMSNorm, Softmax, LogSoftmax, ValueHead mean-centering,
// and losses) execute in FP32 (`torch::kFloat32`), while matmuls/convs run in `BF16` (CUDA) or `FP32` (CPU).

#include <torch/torch.h>
#include <c10/core/DeviceGuard.h>
#ifdef JANRI_HAS_CUDA_ALLOCATOR
#include <c10/cuda/CUDACachingAllocator.h>
#endif
#ifdef JANRI_HAS_CUDA_GRAPH
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
#endif
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#ifdef _WIN32
extern "C" {
__declspec(dllimport) void* __stdcall LoadLibraryA(const char* lpLibFileName);
__declspec(dllimport) void* __stdcall LoadLibraryExA(
    const char* lpLibFileName,
    void* hFile,
    unsigned long dwFlags
);
}
#else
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
#ifdef _WIN32
    std::call_once(g_torch_cuda_dlopen_once, []() {
        constexpr unsigned long kLoadWithAlteredSearchPath = 0x00000008UL;
        if (LoadLibraryA("c10_cuda.dll") == nullptr) {
#ifdef JANRI_TORCH_LIB_DIR
            const std::string c10_path = std::string(JANRI_TORCH_LIB_DIR) + "/c10_cuda.dll";
            LoadLibraryExA(c10_path.c_str(), nullptr, kLoadWithAlteredSearchPath);
#endif
        }
        if (LoadLibraryA("torch_cuda.dll") == nullptr) {
#ifdef JANRI_TORCH_LIB_DIR
            const std::string tc_path = std::string(JANRI_TORCH_LIB_DIR) + "/torch_cuda.dll";
            LoadLibraryExA(tc_path.c_str(), nullptr, kLoadWithAlteredSearchPath);
#endif
        }
    });
#else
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
#ifndef _WIN32
        // Enable CUDA Driver Virtual-Memory expandable segments by default so variable sequence
        // lengths (`T` in `8..180`) across VRPO microbatches never fragment `CUDACachingAllocator`.
        setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True", 0);
#endif
        const char* omp = std::getenv("OMP_NUM_THREADS");
        const char* th = std::getenv("TORCH_NUM_THREADS");
        if ((omp == nullptr || omp[0] == '\0') && (th == nullptr || th[0] == '\0')) {
            at::set_num_threads(1);
        }
        at::globalContext().setAllowTF32CuBLAS(false);
        at::globalContext().setAllowTF32CuDNN(false);
        at::globalContext().setBenchmarkCuDNN(true);
    });
}

constexpr int kNumTiles = 34;
constexpr int kSeqLen = 35;
constexpr int kNumActions = 46;
constexpr int kNumGraphRels = 11;
constexpr int kV2Entities = 39;
constexpr int kV2MaxSlots = 76;
constexpr int kV2ContDim = 24;
constexpr int kV2CondInDim = 6;
constexpr int kV2ValDim = 5;
constexpr int kV2PerActionQ = 4 * kV2ValDim; // 20
constexpr int kV2TileActions = 680;
constexpr int kV2GlobalActions = 4;
constexpr int kNumV2Actions = 684;
constexpr int kV2EndingClasses = 8;
constexpr int kMaxRopePos = 2048;
constexpr float kV2EvalAlpha = 0.003f;
constexpr float kLnWaitPosWeight = 1.7917595f;

static thread_local std::string g_last_ffi_error;

#define JANRI_FFI_TRY \
    try {             \
        g_last_ffi_error.clear();

#define JANRI_FFI_CATCH_VOID(fn_name)                                              \
    } catch (const std::exception& e) {                                            \
        g_last_ffi_error = std::string("[" fn_name "] ") + e.what();               \
    } catch (...) {                                                                \
        g_last_ffi_error = "[" fn_name "] unknown C++ exception across FFI";       \
    }

#define JANRI_FFI_CATCH_RET(fn_name, ret_val)                                      \
    } catch (const std::exception& e) {                                            \
        g_last_ffi_error = std::string("[" fn_name "] ") + e.what();               \
        return (ret_val);                                                          \
    } catch (...) {                                                                \
        g_last_ffi_error = "[" fn_name "] unknown C++ exception across FFI";       \
        return (ret_val);                                                          \
    }

static const int64_t kFiveIdx[3] = {4, 13, 22};

// Process-wide TF32 is permanently disabled in `init_torch_threads_once()` (`BF16` Tensor Cores are
// used explicitly via `torch::kBFloat16` casts, while all `torch::kFloat32` operations—Muon
// Newton-Schulz, FP32 readouts/losses, and `--no-bf16` inference—remain true thread-safe IEEE FP32
// without cross-thread global-context flag races).
struct ScopedExactFp32Guard {
    explicit ScopedExactFp32Guard(bool /*enable_exact_fp32*/) {}
};

void build_static_indices(
    torch::Device dev,
    torch::Tensor& out_role_idx,
    torch::Tensor& out_rel_flat,
    torch::Tensor& out_five_idx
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
    out_five_idx = torch::from_blob(const_cast<int64_t*>(kFiveIdx), {3}, torch::kInt64).clone().to(dev);
}

int64_t compute_v2_spatial_rel_id(int i, int j) {
    if (i < 27 && j < 27) {
        int si = i / 9, sj = j / 9, ri = i % 9, rj = j % 9;
        if (si == sj) return (rj - ri) + 8;
        return (ri == rj) ? 17 : 18;
    } else if (i >= 27 && i < 34 && j >= 27 && j < 34) {
        if (i == j) return 19;
        if (i < 31 && j < 31) return 20;
        if (i >= 31 && j >= 31) return 21;
        return 22;
    } else if (i < 27 && j >= 27 && j < 34) {
        return 23;
    } else if (i >= 27 && i < 34 && j < 27) {
        return 24;
    } else if (i < 27 && j >= 34 && j < 38) {
        return 25 + (j - 34);
    } else if (i >= 34 && i < 38 && j < 27) {
        return 29 + (i - 34);
    } else if (i >= 27 && i < 34 && j >= 34 && j < 38) {
        return 33 + (j - 34);
    } else if (i >= 34 && i < 38 && j >= 27 && j < 34) {
        return 37 + (i - 34);
    } else if (i >= 34 && i < 38 && j >= 34 && j < 38) {
        return 41 + (i - 34) * 4 + (j - 34);
    } else if (i < 27 && j == 38) {
        return 57;
    } else if (i == 38 && j < 27) {
        return 58;
    } else if (i >= 27 && i < 34 && j == 38) {
        return 59;
    } else if (i == 38 && j >= 27 && j < 34) {
        return 60;
    } else if (i >= 34 && i < 38 && j == 38) {
        return 61 + (i - 34);
    } else if (i == 38 && j >= 34 && j < 38) {
        return 65 + (j - 34);
    }
    return 69;
}

void build_ftt_static_indices(
    torch::Device dev,
    int d_model,
    int oracle_dim,
    int num_players,
    int t_hd,
    int o_hd,
    float rope_base,
    torch::Tensor& out_key_roles_39,
    torch::Tensor& out_spatial_rel_1521,
    torch::Tensor& out_alpha_omega,
    torch::Tensor& out_ora_alpha_omega,
    torch::Tensor& out_active_rank_mask,
    torch::Tensor& out_active_pp_mask,
    torch::Tensor& out_aux_valid_mask,
    float& out_aux_active_elems,
    torch::Tensor& out_sanma_spatial_mask,
    torch::Tensor& out_rope_cos,
    torch::Tensor& out_rope_sin,
    torch::Tensor& out_ora_rope_cos,
    torch::Tensor& out_ora_rope_sin
) {
    int64_t roles[kV2Entities];
    for (int k = 0; k < kV2Entities; ++k) {
        if (k < 27) roles[k] = k % 9;
        else if (k < 34) roles[k] = 9 + (k - 27);
        else if (k < 38) roles[k] = 16 + (k - 34);
        else roles[k] = 20;
    }
    out_key_roles_39 = torch::from_blob(roles, {kV2Entities}, torch::kInt64).clone().to(dev);

    int64_t rels[kV2Entities * kV2Entities];
    for (int i = 0; i < kV2Entities; ++i) {
        for (int j = 0; j < kV2Entities; ++j) {
            rels[i * kV2Entities + j] = compute_v2_spatial_rel_id(i, j);
        }
    }
    out_spatial_rel_1521 = torch::from_blob(rels, {kV2Entities * kV2Entities}, torch::kInt64).clone().to(dev);

    auto make_alpha_omega = [&](int dim_cur, torch::Tensor& dst_om) {
        const int half_dim = std::max(1, dim_cur / 2);
        std::vector<float> alpha_om(static_cast<size_t>(half_dim));
        for (int i = 0; i < half_dim; ++i) {
            alpha_om[static_cast<size_t>(i)] =
                std::pow(10000.0f, -static_cast<float>(2 * i) / static_cast<float>(dim_cur));
        }
        dst_om = torch::from_blob(alpha_om.data(), {1, 1, half_dim}, torch::kFloat32).clone().to(dev);
    };
    make_alpha_omega(d_model, out_alpha_omega);
    make_alpha_omega(std::max(2, oracle_dim), out_ora_alpha_omega);

    const int p_cnt = (num_players == 3) ? 3 : 4;
    float rank_m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float pp_m[16];
    std::memset(pp_m, 0, sizeof(pp_m));
    for (int r = 0; r < p_cnt; ++r) {
        rank_m[r] = 1.0f;
        for (int rel = 0; rel < p_cnt; ++rel) {
            pp_m[rel * 4 + r] = 1.0f;
        }
    }
    out_active_rank_mask = torch::from_blob(rank_m, {4}, torch::kFloat32).clone().to(dev);
    out_active_pp_mask = torch::from_blob(pp_m, {4, 4}, torch::kFloat32).clone().to(dev);

    float aux_m[3 * kNumTiles];
    int aux_active_cnt = 0;
    for (int opp = 0; opp < 3; ++opp) {
        for (int t = 0; t < kNumTiles; ++t) {
            const bool valid = (p_cnt == 3)
                ? (opp < 2 && !(t >= 1 && t <= 7))
                : true;
            aux_m[opp * kNumTiles + t] = valid ? 1.0f : 0.0f;
            if (valid) ++aux_active_cnt;
        }
    }
    out_aux_valid_mask =
        torch::from_blob(aux_m, {1, 3, kNumTiles}, torch::kFloat32).clone().to(dev);
    out_aux_active_elems = static_cast<float>(std::max(1, aux_active_cnt));

    if (p_cnt == 3) {
        float sp_m[kV2Entities];
        for (int j = 0; j < kV2Entities; ++j) {
            sp_m[j] = ((j >= 1 && j <= 7) || j == 37) ? -1.0e9f : 0.0f;
        }
        out_sanma_spatial_mask =
            torch::from_blob(sp_m, {1, 1, 1, kV2Entities}, torch::kFloat32).clone().to(dev);
    } else {
        out_sanma_spatial_mask = torch::Tensor();
    }

    auto make_rope = [&](int hd_cur, torch::Tensor& dst_cos, torch::Tensor& dst_sin) {
        const int half_hd = std::max(1, hd_cur / 2);
        std::vector<float> r_cos(static_cast<size_t>(kMaxRopePos * half_hd));
        std::vector<float> r_sin(static_cast<size_t>(kMaxRopePos * half_hd));
        for (int pos = 0; pos < kMaxRopePos; ++pos) {
            for (int i = 0; i < half_hd; ++i) {
                float inv_f = std::pow(rope_base, -static_cast<float>(2 * i) / static_cast<float>(hd_cur));
                float theta = static_cast<float>(pos) * inv_f;
                r_cos[static_cast<size_t>(pos * half_hd + i)] = std::cos(theta);
                r_sin[static_cast<size_t>(pos * half_hd + i)] = std::sin(theta);
            }
        }
        dst_cos = torch::from_blob(r_cos.data(), {kMaxRopePos, half_hd}, torch::kFloat32).clone().to(dev);
        dst_sin = torch::from_blob(r_sin.data(), {kMaxRopePos, half_hd}, torch::kFloat32).clone().to(dev);
    };
    make_rope(t_hd, out_rope_cos, out_rope_sin);
    make_rope(std::max(2, o_hd), out_ora_rope_cos, out_ora_rope_sin);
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
    auto x32 = (x.scalar_type() == torch::kFloat32) ? x : x.to(torch::kFloat32);
    auto w32 = (weight_fp32.scalar_type() == torch::kFloat32)
        ? weight_fp32
        : weight_fp32.to(torch::kFloat32);
    auto normed = at::rms_norm(x32, {norm_dim}, w32, eps);
    if (gamma_add_fp32.has_value() && beta_add_fp32.has_value()) {
        normed = normed * (1.0f + gamma_add_fp32.value()) + beta_add_fp32.value();
    }
    return (normed.scalar_type() == out_dtype) ? normed : normed.to(out_dtype);
}

struct BlockHandles {
    int conv_norm_w, dw_w, honor_w, honor_sc, gg_w, gg_b, pw_w, ls_conv;
    int attn_norm_w, qw, kw, vw, ow, qn_w, kn_w, rel_bias, ls_attn;
    int ffn_norm_w, wg, wu, wd, ls_ffn;
};

struct FttSpatialHandles {
    int norm_w = -1, qkv_w = -1, qn_w = -1, kn_w = -1, rel_bias = -1, out_w = -1;
};

struct FttFfnHandles {
    int norm_w = -1, up_w = -1, down_w = -1;
};

struct FttTemporalHandles {
    int norm_w = -1, qkv_w = -1, qn_w = -1, kn_w = -1, out_w = -1;
};

struct FttBlockHandles {
    int cond_gb_w = -1;
    FttSpatialHandles pre_spatial;
    FttFfnHandles pre_ffn;
    FttTemporalHandles temporal;
    FttFfnHandles mid_ffn;
    FttSpatialHandles post_spatial;
    FttFfnHandles post_ffn;
};

struct FttOracleBlockHandles {
    int cond_gb_w = -1;
    FttSpatialHandles spatial;
    FttTemporalHandles temporal;
    FttFfnHandles ffn;
};

struct FttParamOptimMeta {
    bool is_actor = true;
    bool is_muon = false;
    bool use_wd = false;
    int64_t q_rows = 0;
    int64_t k_rows = 0;
    int64_t v_rows = 0;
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
    int ftt_temporal_heads = 6;
    int ftt_temporal_kv_heads = 2;
    int ftt_window = 128;
    float rope_base = 10000.0f;
    int oracle_layers = 6;
    int oracle_heads = 8;
    int oracle_temporal_heads = 6;
    int oracle_temporal_kv_heads = 2;
    int oracle_ffn_dim = 1536;
    int num_players = 4;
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
    std::vector<torch::Tensor> exp_avg;           // Allocated only when `is_train == true` (`Muon` momentum or `AdamW` m1)
    std::vector<torch::Tensor> exp_avg_sq;        // Allocated only when `is_train == true` (`AdamW` m2)
    std::vector<double> param_lr_mult;
    std::vector<double> param_wd;
    std::vector<int64_t> param_step;
    std::vector<FttParamOptimMeta> ftt_optim_meta;

    std::unordered_map<std::string, int> name_map;
    torch::Tensor role_idx_34;
    torch::Tensor rel_flat_1225;
    torch::Tensor five_idx_3;
    torch::Tensor wait_pw_tensor;

    // FTT static tensors & GPU-resident KV RingPool
    torch::Tensor ftt_key_roles_39;
    torch::Tensor ftt_spatial_rel_1521;
    torch::Tensor ftt_alpha_omega;
    torch::Tensor ftt_ora_alpha_omega;
    torch::Tensor ftt_active_rank_mask;
    torch::Tensor ftt_active_pp_mask;
    torch::Tensor ftt_aux_valid_mask;
    float ftt_aux_active_elems = 102.0f;
    torch::Tensor ftt_sanma_spatial_mask;
    torch::Tensor ftt_rope_cos;
    torch::Tensor ftt_rope_sin;
    torch::Tensor ftt_ora_rope_cos;
    torch::Tensor ftt_ora_rope_sin;

    int32_t ring_pool_max_slots = 0;
    int32_t ring_pool_ora_max_slots = 0;
    std::vector<int32_t> ring_pool_steps;
    std::vector<int32_t> ring_pool_ora_steps;
    std::vector<torch::Tensor> ring_pool_k; // [num_layers] of [max_slots, 39, H_kv, W, t_hd] in compute_dtype
    std::vector<torch::Tensor> ring_pool_v;
    std::vector<torch::Tensor> ring_pool_ora_k; // Lazy [oracle_layers] of [max_slots, 39, ora_H_kv, W, ohd]
    std::vector<torch::Tensor> ring_pool_ora_v;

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

    // Janri v2 FTT handles
    int ftt_cell_emb = -1, ftt_key_emb = -1;
    int ftt_ct_w = -1, ftt_ct_b = -1, ftt_cs_w = -1, ftt_cs_b = -1, ftt_cr_w = -1, ftt_cr_b = -1, ftt_in_nw = -1;
    int ftt_cond_fc1_w = -1;
    int ftt_critic_cond_fc1_w = -1;
    std::vector<FttBlockHandles> ftt_blocks;
    int ftt_out_nw = -1, ftt_out_gb_w = -1;
    int ftt_ro_tw = -1, ftt_ro_tb = -1, ftt_ro_gw = -1, ftt_ro_gb = -1;
    int ftt_pv_w1 = -1, ftt_pv_b1 = -1, ftt_pv_w2 = -1, ftt_pv_b2 = -1;
    int ftt_aux_tw1 = -1, ftt_aux_tb1 = -1, ftt_aux_tw2 = -1, ftt_aux_tb2 = -1;
    int ftt_aux_ew1 = -1, ftt_aux_eb1 = -1, ftt_aux_ew2 = -1, ftt_aux_eb2 = -1;
    int ftt_tbl_w1 = -1, ftt_tbl_b1 = -1, ftt_tbl_nw1 = -1, ftt_tbl_w2 = -1, ftt_tbl_b2 = -1, ftt_tbl_w3 = -1, ftt_tbl_b3 = -1;
    int ftt_qo_cell_emb = -1, ftt_qo_key_emb = -1;
    int ftt_qo_ct_w = -1, ftt_qo_ct_b = -1, ftt_qo_cs_w = -1, ftt_qo_cs_b = -1, ftt_qo_cr_w = -1, ftt_qo_cr_b = -1;
    int ftt_qo_ot_w = -1, ftt_qo_ot_b = -1, ftt_qo_os_w = -1, ftt_qo_in_nw = -1;
    int ftt_qo_cond_fc1_w = -1;
    std::vector<FttOracleBlockHandles> ftt_qo_blocks;
    int ftt_qo_onw = -1, ftt_qo_ogb_w = -1, ftt_qo_vw1 = -1, ftt_qo_vb1 = -1, ftt_qo_vw2 = -1, ftt_qo_vb2 = -1;
    int ftt_qo_atw = -1, ftt_qo_atb = -1, ftt_qo_agw = -1, ftt_qo_agb = -1;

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
                if (master_params[i].defined()) {
                    if (rep->master_params[i].defined()) {
                        rep->master_params[i].copy_(master_params[i].detach(), /*non_blocking=*/false);
                    }
                    if (!rep->bf16_infer_params.empty() && rep->bf16_infer_params[i].defined()) {
                        rep->bf16_infer_params[i].copy_(master_params[i].to(rep->compute_dtype));
                    }
                } else if (!bf16_infer_params.empty() && bf16_infer_params[i].defined()
                           && !rep->bf16_infer_params.empty() && rep->bf16_infer_params[i].defined()) {
                    rep->bf16_infer_params[i].copy_(bf16_infer_params[i].detach(), /*non_blocking=*/false);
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
        if (is_v2) {
            bind_ftt_handles();
            return;
        }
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
    }

    void bind_ftt_handles() {
        auto bind_sp = [this](const std::string& pfx, FttSpatialHandles& h) {
            h.norm_w = idx(pfx + ".norm.weight");
            h.qkv_w = idx(pfx + ".qkv.weight");
            h.qn_w = idx(pfx + ".q_norm.weight");
            h.kn_w = idx(pfx + ".k_norm.weight");
            h.rel_bias = idx(pfx + ".rel_bias");
            h.out_w = idx(pfx + ".output.weight");
        };
        auto bind_ffn = [this](const std::string& pfx, FttFfnHandles& h) {
            h.norm_w = idx(pfx + ".norm.weight");
            h.up_w = idx(pfx + ".up.weight");
            h.down_w = idx(pfx + ".down.weight");
        };

        ftt_cell_emb = idx("ftt.embed.cell");
        ftt_key_emb = idx("ftt.embed.key");
        ftt_ct_w = idx("ftt.embed.cont_tile.weight");
        ftt_ct_b = idx("ftt.embed.cont_tile.bias");
        ftt_cs_w = idx("ftt.embed.cont_seat.weight");
        ftt_cs_b = idx("ftt.embed.cont_seat.bias");
        ftt_cr_w = idx("ftt.embed.cont_reg.weight");
        ftt_cr_b = idx("ftt.embed.cont_reg.bias");
        ftt_in_nw = idx("ftt.embed.in_norm.weight");
        ftt_cond_fc1_w = idx("ftt.cond.fc1.weight");
        ftt_critic_cond_fc1_w = idx("ftt.critic_cond.fc1.weight");

        ftt_blocks.resize(num_layers);
        for (int l = 0; l < num_layers; ++l) {
            std::string bp = "ftt.blocks." + std::to_string(l);
            auto& b = ftt_blocks[static_cast<size_t>(l)];
            b.cond_gb_w = idx(bp + ".cond_gb.weight");
            bind_sp(bp + ".pre_spatial", b.pre_spatial);
            bind_ffn(bp + ".pre_ffn", b.pre_ffn);

            b.temporal.norm_w = idx(bp + ".temporal.norm.weight");
            b.temporal.qkv_w = idx(bp + ".temporal.qkv.weight");
            b.temporal.qn_w = idx(bp + ".temporal.q_norm.weight");
            b.temporal.kn_w = idx(bp + ".temporal.k_norm.weight");
            b.temporal.out_w = idx(bp + ".temporal.output.weight");

            bind_ffn(bp + ".mid_ffn", b.mid_ffn);
            bind_sp(bp + ".post_spatial", b.post_spatial);
            bind_ffn(bp + ".post_ffn", b.post_ffn);
        }

        ftt_out_nw = idx("ftt.output_norm.weight");
        ftt_out_gb_w = idx("ftt.output_cond_gb.weight");
        ftt_ro_tw = idx("ftt.readout.tile.weight");
        ftt_ro_tb = idx("ftt.readout.tile.bias");
        ftt_ro_gw = idx("ftt.readout.global.weight");
        ftt_ro_gb = idx("ftt.readout.global.bias");

        ftt_pv_w1 = idx("ftt.pub_value.fc1.weight");
        ftt_pv_b1 = idx("ftt.pub_value.fc1.bias");
        ftt_pv_w2 = idx("ftt.pub_value.fc2.weight");
        ftt_pv_b2 = idx("ftt.pub_value.fc2.bias");

        ftt_aux_tw1 = idx("ftt.aux.tile_fc1.weight");
        ftt_aux_tb1 = idx("ftt.aux.tile_fc1.bias");
        ftt_aux_tw2 = idx("ftt.aux.tile_fc2.weight");
        ftt_aux_tb2 = idx("ftt.aux.tile_fc2.bias");
        ftt_aux_ew1 = idx("ftt.aux.ending_fc1.weight");
        ftt_aux_eb1 = idx("ftt.aux.ending_fc1.bias");
        ftt_aux_ew2 = idx("ftt.aux.ending_fc2.weight");
        ftt_aux_eb2 = idx("ftt.aux.ending_fc2.bias");

        ftt_tbl_w1 = idx("ftt.table_value.fc1.weight");
        ftt_tbl_b1 = idx("ftt.table_value.fc1.bias");
        ftt_tbl_nw1 = idx("ftt.table_value.norm1.weight");
        ftt_tbl_w2 = idx("ftt.table_value.fc2.weight");
        ftt_tbl_b2 = idx("ftt.table_value.fc2.bias");
        ftt_tbl_w3 = idx("ftt.table_value.fc3.weight");
        ftt_tbl_b3 = idx("ftt.table_value.fc3.bias");

        if (has_oracle_critic) {
            ftt_qo_cell_emb = idx("ftt.q_oracle.embed.cell");
            ftt_qo_key_emb = idx("ftt.q_oracle.embed.key");
            ftt_qo_ct_w = idx("ftt.q_oracle.embed.cont_tile.weight");
            ftt_qo_ct_b = idx("ftt.q_oracle.embed.cont_tile.bias");
            ftt_qo_cs_w = idx("ftt.q_oracle.embed.cont_seat.weight");
            ftt_qo_cs_b = idx("ftt.q_oracle.embed.cont_seat.bias");
            ftt_qo_cr_w = idx("ftt.q_oracle.embed.cont_reg.weight");
            ftt_qo_cr_b = idx("ftt.q_oracle.embed.cont_reg.bias");
            ftt_qo_ot_w = idx("ftt.q_oracle.embed.ora_tile_proj.weight");
            ftt_qo_ot_b = idx("ftt.q_oracle.embed.ora_tile_proj.bias");
            ftt_qo_os_w = idx("ftt.q_oracle.embed.ora_seat_proj.weight");
            ftt_qo_in_nw = idx("ftt.q_oracle.embed.in_norm.weight");
            ftt_qo_cond_fc1_w = idx("ftt.q_oracle.cond.fc1.weight");

            ftt_qo_blocks.resize(oracle_layers);
            for (int ol = 0; ol < oracle_layers; ++ol) {
                std::string op = "ftt.q_oracle.blocks." + std::to_string(ol);
                auto& ob = ftt_qo_blocks[static_cast<size_t>(ol)];
                ob.cond_gb_w = idx(op + ".cond_gb.weight");
                bind_sp(op + ".spatial", ob.spatial);
                ob.temporal.norm_w = idx(op + ".temporal.norm.weight");
                ob.temporal.qkv_w = idx(op + ".temporal.qkv.weight");
                ob.temporal.qn_w = idx(op + ".temporal.q_norm.weight");
                ob.temporal.kn_w = idx(op + ".temporal.k_norm.weight");
                ob.temporal.out_w = idx(op + ".temporal.output.weight");
                bind_ffn(op + ".ffn", ob.ffn);
            }
            ftt_qo_onw = idx("ftt.q_oracle.out_norm.weight");
            ftt_qo_ogb_w = idx("ftt.q_oracle.out_cond_gb.weight");
            ftt_qo_vw1 = idx("ftt.q_oracle.v_fc1.weight");
            ftt_qo_vb1 = idx("ftt.q_oracle.v_fc1.bias");
            ftt_qo_vw2 = idx("ftt.q_oracle.v_fc2.weight");
            ftt_qo_vb2 = idx("ftt.q_oracle.v_fc2.bias");
            ftt_qo_atw = idx("ftt.q_oracle.a_tile.weight");
            ftt_qo_atb = idx("ftt.q_oracle.a_tile.bias");
            ftt_qo_agw = idx("ftt.q_oracle.a_global.weight");
            ftt_qo_agb = idx("ftt.q_oracle.a_global.bias");
        }

        // Classify parameters strictly into Muon (internal 2D FTT & Q_oracle block matrices ONLY, with wd)
        // vs AdamW (embeddings, norms/biases, conditioning/stems, and ALL readout heads including ftt.readout.*, forced wd = 0.0)
        const size_t n_p = master_params.size();
        ftt_optim_meta.assign(n_p, FttParamOptimMeta{});
        const int64_t s_dim = static_cast<int64_t>(num_heads) * static_cast<int64_t>(head_dim);
        const int64_t t_q = static_cast<int64_t>(ftt_temporal_heads) * static_cast<int64_t>(head_dim);
        const int64_t t_kv = static_cast<int64_t>(ftt_temporal_kv_heads) * static_cast<int64_t>(head_dim);
        const int64_t o_dim = static_cast<int64_t>(oracle_dim);
        const int64_t o_hd = o_dim / std::max<int64_t>(1, static_cast<int64_t>(oracle_heads));
        const int64_t os_dim = static_cast<int64_t>(oracle_heads) * o_hd;
        const int64_t ot_q = static_cast<int64_t>(oracle_temporal_heads) * o_hd;
        const int64_t ot_kv = static_cast<int64_t>(oracle_temporal_kv_heads) * o_hd;

        for (const auto& kv : name_map) {
            const std::string& nm = kv.first;
            const size_t pi = static_cast<size_t>(kv.second);
            auto& meta = ftt_optim_meta[pi];

            const bool is_critic_or_aux =
                (nm.rfind("ftt.critic_cond.", 0) == 0) ||
                (nm.rfind("ftt.pub_value.", 0) == 0) ||
                (nm.rfind("ftt.aux.", 0) == 0) ||
                (nm.rfind("ftt.table_value.", 0) == 0) ||
                (nm.rfind("ftt.q_oracle.", 0) == 0);
            meta.is_actor = !is_critic_or_aux;

            if (nm.rfind("ftt.blocks.", 0) == 0) {
                auto dot = nm.find('.', 11);
                if (dot != std::string::npos) {
                    std::string sub = nm.substr(dot + 1);
                    if (sub == "pre_spatial.qkv.weight" || sub == "post_spatial.qkv.weight") {
                        meta.is_muon = true;
                        meta.q_rows = s_dim;
                        meta.k_rows = s_dim;
                        meta.v_rows = s_dim;
                    } else if (sub == "temporal.qkv.weight") {
                        meta.is_muon = true;
                        meta.q_rows = t_q;
                        meta.k_rows = t_kv;
                        meta.v_rows = t_kv;
                    } else if (
                        sub == "pre_spatial.output.weight" ||
                        sub == "post_spatial.output.weight" ||
                        sub == "temporal.output.weight" ||
                        sub == "pre_ffn.up.weight" ||
                        sub == "pre_ffn.down.weight" ||
                        sub == "mid_ffn.up.weight" ||
                        sub == "mid_ffn.down.weight" ||
                        sub == "post_ffn.up.weight" ||
                        sub == "post_ffn.down.weight"
                    ) {
                        meta.is_muon = true;
                    }
                }
            } else if (nm.rfind("ftt.q_oracle.blocks.", 0) == 0) {
                auto dot = nm.find('.', 20);
                if (dot != std::string::npos) {
                    std::string sub = nm.substr(dot + 1);
                    if (sub == "spatial.qkv.weight") {
                        meta.is_muon = true;
                        meta.q_rows = os_dim;
                        meta.k_rows = os_dim;
                        meta.v_rows = os_dim;
                    } else if (sub == "temporal.qkv.weight") {
                        meta.is_muon = true;
                        meta.q_rows = ot_q;
                        meta.k_rows = ot_kv;
                        meta.v_rows = ot_kv;
                    } else if (
                        sub == "spatial.output.weight" ||
                        sub == "temporal.output.weight" ||
                        sub == "ffn.up.weight" ||
                        sub == "ffn.down.weight"
                    ) {
                        meta.is_muon = true;
                    }
                }
            }
            meta.use_wd = meta.is_muon;
        }
    }

    inline torch::Tensor ftt_center_ranks_1d(const torch::Tensor& raw4_fp32) const {
        const int p_cnt = (num_players == 3) ? 3 : 4;
        const float inv_p = 1.0f / static_cast<float>(p_cnt);
        auto x = raw4_fp32 * ftt_active_rank_mask;
        return (x - x.sum(-1, /*keepdim=*/true) * inv_p) * ftt_active_rank_mask;
    }

    inline torch::Tensor ftt_center_pp_2d(const torch::Tensor& raw_pp_fp32) const {
        const int p_cnt = (num_players == 3) ? 3 : 4;
        const float inv_p = 1.0f / static_cast<float>(p_cnt);
        auto x = raw_pp_fp32 * ftt_active_pp_mask;
        x = (x - x.sum(-1, /*keepdim=*/true) * inv_p) * ftt_active_pp_mask;
        x = (x - x.sum(-2, /*keepdim=*/true) * inv_p) * ftt_active_pp_mask;
        return x;
    }

    inline torch::Tensor ftt_center_rel_v5(const torch::Tensor& raw_v5_fp32) const {
        auto ranks4 = ftt_center_pp_2d(raw_v5_fp32.slice(-1, 0, 4));
        auto s4 = ftt_center_ranks_1d(raw_v5_fp32.select(-1, 4)).unsqueeze(-1);
        return torch::cat({ranks4, s4}, -1);
    }

    // Mark every tensor index read via `pf(...)` in V2 forward passes so non-`pf()`
    // `master_params` can be safely released on `!is_train && compute_dtype != kFloat32`.
    std::vector<uint8_t> ftt_collect_pf_mask() const {
        std::vector<uint8_t> m(master_params.size(), 0);
        auto mark = [&m](int i) {
            if (i >= 0 && static_cast<size_t>(i) < m.size()) {
                m[static_cast<size_t>(i)] = 1;
            }
        };
        mark(ftt_cell_emb);
        mark(ftt_key_emb);
        mark(ftt_ct_w); mark(ftt_ct_b);
        mark(ftt_cs_w); mark(ftt_cs_b);
        mark(ftt_cr_w); mark(ftt_cr_b);
        mark(ftt_in_nw);
        mark(ftt_cond_fc1_w);
        mark(ftt_critic_cond_fc1_w);
        for (const auto& blk : ftt_blocks) {
            mark(blk.cond_gb_w);
            mark(blk.pre_spatial.norm_w); mark(blk.pre_spatial.qn_w);
            mark(blk.pre_spatial.kn_w);   mark(blk.pre_spatial.rel_bias);
            mark(blk.pre_ffn.norm_w);
            mark(blk.temporal.norm_w); mark(blk.temporal.qn_w); mark(blk.temporal.kn_w);
            mark(blk.mid_ffn.norm_w);
            mark(blk.post_spatial.norm_w); mark(blk.post_spatial.qn_w);
            mark(blk.post_spatial.kn_w);   mark(blk.post_spatial.rel_bias);
            mark(blk.post_ffn.norm_w);
        }
        mark(ftt_out_nw); mark(ftt_out_gb_w);
        mark(ftt_ro_tw); mark(ftt_ro_tb);
        mark(ftt_ro_gw); mark(ftt_ro_gb);
        mark(ftt_tbl_nw1);
        if (has_oracle_critic) {
            mark(ftt_qo_cell_emb); mark(ftt_qo_key_emb);
            mark(ftt_qo_ct_w); mark(ftt_qo_ct_b);
            mark(ftt_qo_cs_w); mark(ftt_qo_cs_b);
            mark(ftt_qo_cr_w); mark(ftt_qo_cr_b);
            mark(ftt_qo_ot_w); mark(ftt_qo_ot_b);
            mark(ftt_qo_os_w); mark(ftt_qo_in_nw);
            mark(ftt_qo_cond_fc1_w);
            for (const auto& ob : ftt_qo_blocks) {
                mark(ob.cond_gb_w);
                mark(ob.spatial.norm_w); mark(ob.spatial.qn_w);
                mark(ob.spatial.kn_w);   mark(ob.spatial.rel_bias);
                mark(ob.temporal.norm_w); mark(ob.temporal.qn_w); mark(ob.temporal.kn_w);
                mark(ob.ffn.norm_w);
            }
            mark(ftt_qo_onw); mark(ftt_qo_ogb_w);
        }
        return m;
    }

    std::optional<torch::Tensor> ftt_make_seq_band_mask(int64_t T) const {
        if (T <= static_cast<int64_t>(ftt_window)) {
            return std::nullopt;
        }
        auto idx_t = torch::arange(T, torch::TensorOptions().dtype(torch::kInt64).device(device));
        auto diff = idx_t.unsqueeze(1) - idx_t.unsqueeze(0); // [T, T]: t - tau
        auto valid = (diff >= 0) & (diff < static_cast<int64_t>(ftt_window));
        auto opts = torch::TensorOptions().dtype(compute_dtype).device(device);
        auto z_bias = torch::zeros({1}, opts);
        auto neg_bias = torch::full({1}, static_cast<float>(-1e20f), opts);
        return torch::where(valid, z_bias, neg_bias).view({1, 1, T, T});
    }

    torch::Tensor forward_table_value(
        const torch::Tensor& table_obs_in,   // [B, 48] float32
        const torch::Tensor& critic_ec_in    // [B, cd] float32
    ) const {
        auto tin = torch::cat({table_obs_in, critic_ec_in}, -1).to(compute_dtype); // [B, 48 + cd]
        auto h1_raw = F::linear(tin, pc(ftt_tbl_w1), pc(ftt_tbl_b1));
        auto h1 = torch::silu(rmsnorm_fp32(h1_raw, pf(ftt_tbl_nw1), c10::nullopt, c10::nullopt, rms_eps, compute_dtype));
        auto h2 = torch::silu(F::linear(h1, pc(ftt_tbl_w2), pc(ftt_tbl_b2)));
        auto raw5 = F::linear(h2, pc(ftt_tbl_w3), pc(ftt_tbl_b3)).to(torch::kFloat32);
        auto ranks4 = ftt_center_ranks_1d(raw5.slice(-1, 0, 4));
        return torch::cat({ranks4, raw5.slice(-1, 4, 5)}, -1); // [B, 5]
    }

    // ========================================================================
    // Janri v2: Field-Time Transformer (FTT) + RingPool + Checkpointed Autograd
    // ========================================================================

    void ftt_ensure_ring_pool(int32_t min_slots) {
        TORCH_CHECK(is_v2, "ftt_ensure_ring_pool requires Janri v2 FTT engine");
        if (min_slots <= ring_pool_max_slots) {
            return;
        }
        torch::NoGradGuard no_grad;
        c10::OptionalDeviceGuard dev_guard(device);
        const int64_t new_cap = static_cast<int64_t>(min_slots);
        const int64_t h_kv = static_cast<int64_t>(ftt_temporal_kv_heads);
        const int64_t w_cap = static_cast<int64_t>(ftt_window);
        const int64_t t_hd = static_cast<int64_t>(head_dim);
        auto opts = torch::TensorOptions().dtype(compute_dtype).device(device);

        ring_pool_k.resize(static_cast<size_t>(num_layers));
        ring_pool_v.resize(static_cast<size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            const size_t ul = static_cast<size_t>(l);
            auto nk = torch::zeros({new_cap, kV2Entities, h_kv, w_cap, t_hd}, opts);
            if (ring_pool_max_slots > 0 && ring_pool_k[ul].defined()) {
                nk.slice(0, 0, ring_pool_max_slots).copy_(ring_pool_k[ul]);
            }
            ring_pool_k[ul] = std::move(nk);

            auto nv = torch::zeros({new_cap, kV2Entities, h_kv, w_cap, t_hd}, opts);
            if (ring_pool_max_slots > 0 && ring_pool_v[ul].defined()) {
                nv.slice(0, 0, ring_pool_max_slots).copy_(ring_pool_v[ul]);
            }
            ring_pool_v[ul] = std::move(nv);
        }
        ring_pool_steps.resize(static_cast<size_t>(min_slots), 0);
        ring_pool_max_slots = min_slots;
        if (ring_pool_ora_max_slots > 0 && ring_pool_ora_max_slots < min_slots) {
            ftt_ensure_ora_ring_pool(min_slots);
        }
    }

    void ftt_ensure_ora_ring_pool(int32_t min_slots) {
        TORCH_CHECK(is_v2 && has_oracle_critic, "ftt_ensure_ora_ring_pool requires Janri v2 with Q_oracle");
        const int32_t target_slots = std::max(min_slots, ring_pool_max_slots);
        if (target_slots <= ring_pool_ora_max_slots) {
            return;
        }
        torch::NoGradGuard no_grad;
        c10::OptionalDeviceGuard dev_guard(device);
        const int64_t new_cap = static_cast<int64_t>(target_slots);
        const int64_t oh_kv = static_cast<int64_t>(oracle_temporal_kv_heads);
        const int64_t w_cap = static_cast<int64_t>(ftt_window);
        const int64_t ohd = static_cast<int64_t>(oracle_dim / oracle_heads);
        auto opts = torch::TensorOptions().dtype(compute_dtype).device(device);

        ring_pool_ora_k.resize(static_cast<size_t>(oracle_layers));
        ring_pool_ora_v.resize(static_cast<size_t>(oracle_layers));
        for (int ol = 0; ol < oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto nk = torch::zeros({new_cap, kV2Entities, oh_kv, w_cap, ohd}, opts);
            if (ring_pool_ora_max_slots > 0 && ring_pool_ora_k[uol].defined()) {
                nk.slice(0, 0, ring_pool_ora_max_slots).copy_(ring_pool_ora_k[uol]);
            }
            ring_pool_ora_k[uol] = std::move(nk);

            auto nv = torch::zeros({new_cap, kV2Entities, oh_kv, w_cap, ohd}, opts);
            if (ring_pool_ora_max_slots > 0 && ring_pool_ora_v[uol].defined()) {
                nv.slice(0, 0, ring_pool_ora_max_slots).copy_(ring_pool_ora_v[uol]);
            }
            ring_pool_ora_v[uol] = std::move(nv);
        }
        ring_pool_ora_steps.resize(static_cast<size_t>(target_slots), 0);
        ring_pool_ora_max_slots = target_slots;
    }

    void ftt_clear_ring_pool() {
        torch::NoGradGuard no_grad;
        c10::OptionalDeviceGuard dev_guard(device);
        ring_pool_k.clear();
        ring_pool_v.clear();
        ring_pool_ora_k.clear();
        ring_pool_ora_v.clear();
        ring_pool_steps.clear();
        ring_pool_ora_steps.clear();
        ring_pool_max_slots = 0;
        ring_pool_ora_max_slots = 0;
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
        if (device.is_cuda()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
#endif
    }

    torch::Tensor ftt_compute_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_cond_fc1_w))); // [B, cd] FP32
    }

    torch::Tensor ftt_compute_critic_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_critic_cond_fc1_w))); // [B, cd] FP32
    }

    torch::Tensor ftt_compute_ora_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_qo_cond_fc1_w))); // [B, cd] FP32
    }

    torch::Tensor ftt_embed_frames(
        const torch::Tensor& cells_i16, // [N, 39, 76] int16
        const torch::Tensor& cont_f32,  // [N, 39, 16] float32
        const torch::Tensor& alphas_f32 // [N] float32
    ) const {
        const int64_t N = cells_i16.size(0);
        const int64_t D = d_model;
        const int64_t vocab_sz = pf(ftt_cell_emb).size(0);

        auto cell_pad = F::pad(pf(ftt_cell_emb), F::PadFuncOptions({0, 0, 0, 1})); // [V+1, D] FP32
        auto valid = (cells_i16 >= 0) & (cells_i16 < vocab_sz);
        auto idx_i32 = torch::where(
            valid,
            cells_i16.to(torch::kInt32),
            torch::full_like(cells_i16, static_cast<int32_t>(vocab_sz), torch::kInt32)
        );
        const int64_t M = N * kV2Entities;
        auto offsets = torch::arange(
            0,
            M * kV2MaxSlots,
            kV2MaxSlots,
            torch::TensorOptions().dtype(torch::kInt32).device(device)
        );
        auto cell_sum = std::get<0>(at::embedding_bag(
            cell_pad,
            idx_i32.reshape({M * kV2MaxSlots}),
            offsets,
            /*scale_grad_by_freq=*/false,
            /*mode=*/0,
            /*sparse=*/false,
            /*per_sample_weights=*/std::nullopt,
            /*include_last_offset=*/false,
            /*padding_idx=*/vocab_sz
        )).view({N, kV2Entities, D});

        auto key_e = F::embedding(ftt_key_roles_39, pf(ftt_key_emb)).unsqueeze(0); // [1, 39, D]
        auto c_tile = F::linear(cont_f32.slice(1, 0, 34), pf(ftt_ct_w), pf(ftt_ct_b));
        auto c_seat = F::linear(cont_f32.slice(1, 34, 38), pf(ftt_cs_w), pf(ftt_cs_b));
        auto c_reg  = F::linear(cont_f32.slice(1, 38, 39), pf(ftt_cr_w), pf(ftt_cr_b));
        auto cont_all = torch::cat({c_tile, c_seat, c_reg}, 1);

        auto raw = cell_sum + key_e + cont_all;
        auto normed = rmsnorm_fp32(raw, pf(ftt_in_nw), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

        // Mikiri log(alpha) norm-preserving rotation: theta_j = ln(alpha) * 10000^(-2j / D)
        auto safe_a = alphas_f32.clamp(1e-5f, 1.0f);
        auto u = torch::log(safe_a).view({N, 1, 1});
        auto theta = u * ftt_alpha_omega; // [N, 1, D/2]
        auto c = torch::cos(theta);
        auto s = torch::sin(theta);
        const int64_t half_d = D / 2;
        auto x0 = normed.slice(-1, 0, half_d);
        auto x1 = normed.slice(-1, half_d, D);
        auto rot = torch::cat({x0 * c - x1 * s, x0 * s + x1 * c}, -1);
        return rot; // Keep master residual stream `x` in exact FP32 across all 36 sublayers!
    }

    torch::Tensor ftt_spatial_mha_39(
        const torch::Tensor& x_n39d, // [N, 39, D_cur] FP32
        const FttSpatialHandles& h,
        int64_t n_heads,
        int64_t h_dim,
        const c10::optional<torch::Tensor>& ga_n1d,
        const c10::optional<torch::Tensor>& ba_n1d
    ) const {
        const int64_t N = x_n39d.size(0);
        const int64_t D_cur = x_n39d.size(2);
        const int64_t s_dim = n_heads * h_dim;

        auto u = rmsnorm_fp32(x_n39d, pf(h.norm_w), ga_n1d, ba_n1d, rms_eps, compute_dtype);
        auto qkv = F::linear(u, pc(h.qkv_w)).chunk(3, -1);
        auto q = rmsnorm_fp32(
            qkv[0].view({N, kV2Entities, n_heads, h_dim}),
            pf(h.qn_w),
            c10::nullopt,
            c10::nullopt,
            rms_eps,
            compute_dtype
        ).transpose(1, 2); // [N, H, 39, hd]
        auto k = rmsnorm_fp32(
            qkv[1].view({N, kV2Entities, n_heads, h_dim}),
            pf(h.kn_w),
            c10::nullopt,
            c10::nullopt,
            rms_eps,
            compute_dtype
        ).transpose(1, 2); // [N, H, 39, hd]
        auto v = qkv[2].view({N, kV2Entities, n_heads, h_dim}).transpose(1, 2);

        auto b_struct = F::embedding(ftt_spatial_rel_1521, pf(h.rel_bias).t().contiguous())
                            .transpose(0, 1)
                            .contiguous()
                            .view({1, n_heads, kV2Entities, kV2Entities})
                            .to(compute_dtype);
        if (num_players == 3 && ftt_sanma_spatial_mask.defined()) {
            b_struct = b_struct + ftt_sanma_spatial_mask.to(compute_dtype);
        }
        const double sc = 1.0 / std::sqrt(static_cast<double>(h_dim));
        auto attn = at::scaled_dot_product_attention(q, k, v, b_struct, 0.0, false, sc)
                        .transpose(1, 2)
                        .contiguous()
                        .view({N, kV2Entities, s_dim});
        auto out_proj = F::linear(attn, pc(h.out_w)).view({N, kV2Entities, D_cur});
        return x_n39d + ((out_proj.scalar_type() == torch::kFloat32) ? out_proj : out_proj.to(torch::kFloat32));
    }

    torch::Tensor ftt_relu2_ffn(
        const torch::Tensor& x,
        const FttFfnHandles& h,
        const c10::optional<torch::Tensor>& ga,
        const c10::optional<torch::Tensor>& ba
    ) const {
        auto u = rmsnorm_fp32(x, pf(h.norm_w), ga, ba, rms_eps, compute_dtype);
        auto hid32 = torch::relu(F::linear(u, pc(h.up_w))).to(torch::kFloat32);
        auto sq32 = hid32 * hid32; // Exact FP32 ReLU^2 activation square (`Mikiri` numerical spec)
        auto sq_in = (compute_dtype == torch::kFloat32) ? sq32 : sq32.to(compute_dtype);
        auto down_out = F::linear(sq_in, pc(h.down_w));
        return x + ((down_out.scalar_type() == torch::kFloat32) ? down_out : down_out.to(torch::kFloat32));
    }

    // Whole-kyoku causal sequence FTT block (`x_bt39d`: `[B, T, 39, D]`, `e_cond_fp32`: `[B, cd]`).
    torch::Tensor ftt_forward_block_seq(
        int layer_idx,
        const torch::Tensor& x_bt39d,
        const torch::Tensor& e_cond_fp32
    ) const {
        const auto& blk = ftt_blocks[static_cast<size_t>(layer_idx)];
        const int64_t B = x_bt39d.size(0);
        const int64_t T = x_bt39d.size(1);
        const int64_t D = d_model;
        const int64_t H_s = num_heads;
        const int64_t HD_s = head_dim;
        const int64_t H_q = ftt_temporal_heads;
        const int64_t H_kv = ftt_temporal_kv_heads;
        const int64_t T_hd = head_dim;
        const int64_t T_q = H_q * T_hd;
        const int64_t T_kv = H_kv * T_hd;

        auto gb = F::linear(e_cond_fp32, pf(blk.cond_gb_w)); // [B, 12*D] FP32
        auto gb_chunks = gb.chunk(12, -1);
        auto expand_bt = [&](const torch::Tensor& g_bd) -> torch::Tensor {
            return g_bd.view({B, 1, 1, D}).expand({B, T, 1, D}).reshape({B * T, 1, D});
        };
        auto view_bt = [&](const torch::Tensor& g_bd) -> torch::Tensor {
            return g_bd.view({B, 1, 1, D});
        };

        // 1. pre_spatial
        auto x = ftt_spatial_mha_39(
            x_bt39d.reshape({B * T, kV2Entities, D}),
            blk.pre_spatial,
            H_s,
            HD_s,
            expand_bt(gb_chunks[0]),
            expand_bt(gb_chunks[1])
        ).view({B, T, kV2Entities, D});

        // 2. pre_ffn
        x = ftt_relu2_ffn(x, blk.pre_ffn, view_bt(gb_chunks[2]), view_bt(gb_chunks[3]));

        // 3. temporal GQA (`is_causal = true`, `enable_gqa = true`)
        auto ut = rmsnorm_fp32(x, pf(blk.temporal.norm_w), view_bt(gb_chunks[4]), view_bt(gb_chunks[5]), rms_eps, compute_dtype);
        auto t_qkv = F::linear(ut, pc(blk.temporal.qkv_w)); // [B, T, 39, T_q + 2*T_kv]
        auto q_raw = t_qkv.slice(-1, 0, T_q).view({B, T, kV2Entities, H_q, T_hd});
        auto k_raw = t_qkv.slice(-1, T_q, T_q + T_kv).view({B, T, kV2Entities, H_kv, T_hd});
        auto v_cur = t_qkv.slice(-1, T_q + T_kv, T_q + 2 * T_kv).view({B, T, kV2Entities, H_kv, T_hd});

        auto q_norm = rmsnorm_fp32(q_raw, pf(blk.temporal.qn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);
        auto k_norm = rmsnorm_fp32(k_raw, pf(blk.temporal.kn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

        const int64_t half_hd = T_hd / 2;
        TORCH_CHECK(T <= kMaxRopePos, "FTT sequence length T=", T, " exceeds kMaxRopePos=", kMaxRopePos);
        auto r_cos = ftt_rope_cos.slice(0, 0, T).view({1, T, 1, 1, half_hd});
        auto r_sin = ftt_rope_sin.slice(0, 0, T).view({1, T, 1, 1, half_hd});
        auto apply_seq_rope = [&](const torch::Tensor& z) -> torch::Tensor {
            auto z0 = z.slice(-1, 0, half_hd);
            auto z1 = z.slice(-1, half_hd, T_hd);
            return torch::cat({z0 * r_cos - z1 * r_sin, z0 * r_sin + z1 * r_cos}, -1).to(compute_dtype);
        };
        auto q_rot = apply_seq_rope(q_norm).permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, H_q, T, T_hd});
        auto k_rot = apply_seq_rope(k_norm).permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, H_kv, T, T_hd});
        auto v_4d  = v_cur.permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, H_kv, T, T_hd});

        const double t_sc = 1.0 / std::sqrt(static_cast<double>(T_hd));
        auto band_mask = ftt_make_seq_band_mask(T);
        auto t_attn = at::scaled_dot_product_attention(
            q_rot, k_rot, v_4d,
            /*attn_mask=*/band_mask,
            /*dropout_p=*/0.0,
            /*is_causal=*/!band_mask.has_value(),
            /*scale=*/t_sc,
            /*enable_gqa=*/true
        ).view({B, kV2Entities, H_q, T, T_hd}).permute({0, 3, 1, 2, 4}).contiguous().view({B, T, kV2Entities, T_q});
        auto t_out = F::linear(t_attn, pc(blk.temporal.out_w));
        x = x + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

        // 4. mid_ffn
        x = ftt_relu2_ffn(x, blk.mid_ffn, view_bt(gb_chunks[6]), view_bt(gb_chunks[7]));

        // 5. post_spatial
        x = ftt_spatial_mha_39(
            x.reshape({B * T, kV2Entities, D}),
            blk.post_spatial,
            H_s,
            HD_s,
            expand_bt(gb_chunks[8]),
            expand_bt(gb_chunks[9])
        ).view({B, T, kV2Entities, D});

        // 6. post_ffn
        x = ftt_relu2_ffn(x, blk.post_ffn, view_bt(gb_chunks[10]), view_bt(gb_chunks[11]));
        return x;
    }

    // Stateful `T = 1` batched RingPool FTT forward (`x_b39d`: `[B, 39, D]`, `slot_ids`: `[B]`).
    torch::Tensor ftt_forward_ring_blocks(
        const torch::Tensor& x_in_b39d,
        const torch::Tensor& e_cond_fp32,
        const int32_t* slot_ids,
        int64_t B,
        bool commit
    ) {
        const int64_t H_s = num_heads;
        const int64_t HD_s = head_dim;
        const int64_t H_q = ftt_temporal_heads;
        const int64_t H_kv = ftt_temporal_kv_heads;
        const int64_t T_hd = head_dim;
        const int64_t T_q = H_q * T_hd;
        const int64_t T_kv = H_kv * T_hd;
        const int64_t W = ftt_window;
        const int64_t half_hd = T_hd / 2;

        std::vector<int64_t> h_slots(static_cast<size_t>(B));
        std::vector<int64_t> h_pos_rope(static_cast<size_t>(B));
        std::vector<int64_t> h_write(static_cast<size_t>(B));
        std::vector<int64_t> h_start(static_cast<size_t>(B));
        std::vector<int64_t> h_len(static_cast<size_t>(B));
        int64_t max_len = 1;
        bool uniform_len = true;

        for (int64_t b = 0; b < B; ++b) {
            const int32_t sid = slot_ids[b];
            TORCH_CHECK(sid >= 0 && sid < ring_pool_max_slots, "RingPool slot_id out of range: ", sid);
            const int64_t pos = static_cast<int64_t>(ring_pool_steps[static_cast<size_t>(sid)]);
            TORCH_CHECK(pos < kMaxRopePos, "RingPool step pos=", pos, " exceeds kMaxRopePos=", kMaxRopePos);
            const int64_t st = std::max<int64_t>(0, pos + 1 - W);
            const int64_t ln = pos + 1 - st;
            h_slots[static_cast<size_t>(b)] = sid;
            h_pos_rope[static_cast<size_t>(b)] = pos;
            h_write[static_cast<size_t>(b)] = pos % W;
            h_start[static_cast<size_t>(b)] = st;
            h_len[static_cast<size_t>(b)] = ln;
            if (ln > max_len) max_len = ln;
            if (b > 0 && ln != h_len[0]) uniform_len = false;
        }
        if (uniform_len && h_len[0] != max_len) uniform_len = false;

        auto i64_cpu = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        auto t_slots = torch::from_blob(h_slots.data(), {B}, i64_cpu).clone().to(device);
        auto t_pos_rope = torch::from_blob(h_pos_rope.data(), {B}, i64_cpu).clone().to(device);
        auto t_write = torch::from_blob(h_write.data(), {B}, i64_cpu).clone().to(device);
        auto t_start = torch::from_blob(h_start.data(), {B}, i64_cpu).clone().to(device);
        auto t_len = torch::from_blob(h_len.data(), {B}, i64_cpu).clone().to(device);

        auto r_cos = ftt_rope_cos.index_select(0, t_pos_rope).view({B, 1, 1, half_hd});
        auto r_sin = ftt_rope_sin.index_select(0, t_pos_rope).view({B, 1, 1, half_hd});

        auto j_grid = torch::arange(max_len, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0); // [1, max_len]
        auto ring_idx = (t_start.unsqueeze(1) + j_grid).remainder(W); // [B, max_len]
        auto gather_idx = ring_idx.view({B, 1, 1, max_len, 1}).expand({B, kV2Entities, H_kv, max_len, T_hd});
        auto w_idx = t_write.view({B, 1, 1, 1, 1}).expand({B, kV2Entities, H_kv, 1, T_hd});

        std::optional<torch::Tensor> attn_mask_opt = std::nullopt;
        if (!uniform_len) {
            auto valid_bool = (j_grid < t_len.unsqueeze(1)).view({B, 1, 1, 1, max_len});
            auto z_bias = torch::zeros({1}, torch::TensorOptions().dtype(compute_dtype).device(device));
            auto neg_bias = torch::full({1}, static_cast<float>(-1e9f), torch::TensorOptions().dtype(compute_dtype).device(device));
            attn_mask_opt = torch::where(valid_bool, z_bias, neg_bias).expand({B, kV2Entities, 1, 1, max_len}).reshape({B * kV2Entities, 1, 1, max_len});
        }

        auto x = x_in_b39d;
        const double t_sc = 1.0 / std::sqrt(static_cast<double>(T_hd));

        for (int l = 0; l < num_layers; ++l) {
            const auto& blk = ftt_blocks[static_cast<size_t>(l)];
            auto gb = F::linear(e_cond_fp32, pf(blk.cond_gb_w)).unsqueeze(1); // [B, 1, 12*D]
            auto gb_c = gb.chunk(12, -1);

            x = ftt_spatial_mha_39(x, blk.pre_spatial, H_s, HD_s, gb_c[0], gb_c[1]);
            x = ftt_relu2_ffn(x, blk.pre_ffn, gb_c[2], gb_c[3]);

            auto ut = rmsnorm_fp32(x, pf(blk.temporal.norm_w), gb_c[4], gb_c[5], rms_eps, compute_dtype);
            auto t_qkv = F::linear(ut, pc(blk.temporal.qkv_w)); // [B, 39, T_q + 2*T_kv]
            auto q_raw = t_qkv.slice(-1, 0, T_q).view({B, kV2Entities, H_q, T_hd});
            auto k_raw = t_qkv.slice(-1, T_q, T_q + T_kv).view({B, kV2Entities, H_kv, T_hd});
            auto v_cur = t_qkv.slice(-1, T_q + T_kv, T_q + 2 * T_kv).view({B, kV2Entities, H_kv, T_hd});

            auto q_norm = rmsnorm_fp32(q_raw, pf(blk.temporal.qn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);
            auto k_norm = rmsnorm_fp32(k_raw, pf(blk.temporal.kn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

            auto rot_fn = [&](const torch::Tensor& z) -> torch::Tensor {
                auto z0 = z.slice(-1, 0, half_hd);
                auto z1 = z.slice(-1, half_hd, T_hd);
                return torch::cat({z0 * r_cos - z1 * r_sin, z0 * r_sin + z1 * r_cos}, -1).to(compute_dtype);
            };
            auto q_rot = rot_fn(q_norm).unsqueeze(3).reshape({B * kV2Entities, H_q, 1, T_hd});
            auto k_rot = rot_fn(k_norm); // [B, 39, H_kv, T_hd]

            const size_t ul = static_cast<size_t>(l);
            auto sub_k = ring_pool_k[ul].index_select(0, t_slots); // [B, 39, H_kv, W, T_hd]
            auto sub_v = ring_pool_v[ul].index_select(0, t_slots);
            sub_k.scatter_(3, w_idx, k_rot.unsqueeze(3));
            sub_v.scatter_(3, w_idx, v_cur.unsqueeze(3));
            if (commit) {
                ring_pool_k[ul].index_copy_(0, t_slots, sub_k);
                ring_pool_v[ul].index_copy_(0, t_slots, sub_v);
            }

            auto k_hist = sub_k.gather(3, gather_idx).reshape({B * kV2Entities, H_kv, max_len, T_hd});
            auto v_hist = sub_v.gather(3, gather_idx).reshape({B * kV2Entities, H_kv, max_len, T_hd});

            auto t_attn = at::scaled_dot_product_attention(
                q_rot, k_hist, v_hist,
                attn_mask_opt,
                0.0,
                /*is_causal=*/false,
                /*scale=*/t_sc,
                /*enable_gqa=*/true
            ).view({B, kV2Entities, T_q});
            auto t_out = F::linear(t_attn, pc(blk.temporal.out_w));
            x = x + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

            x = ftt_relu2_ffn(x, blk.mid_ffn, gb_c[6], gb_c[7]);
            x = ftt_spatial_mha_39(x, blk.post_spatial, H_s, HD_s, gb_c[8], gb_c[9]);
            x = ftt_relu2_ffn(x, blk.post_ffn, gb_c[10], gb_c[11]);
        }

        return x;
    }

    struct FttReadoutTensors {
        torch::Tensor h_final;          // [N, 39, D] compute_dtype
        torch::Tensor logits32;         // [N, 684] FP32
        torch::Tensor log_probs32;      // [N, 684] FP32
        torch::Tensor probs32;          // [N, 684] FP32
        torch::Tensor pub_v_dp32;       // [N, 5] FP32 (hero 1D-centered ranks + hero seat-centered score)
        torch::Tensor pub_s_centered4;  // [N, 4] FP32 (all active seats double-masked zero-sum score)
        torch::Tensor wait_logits32;    // [N, 3, 34] FP32 (detached backbone!)
        torch::Tensor own_logits32;     // [N, 3, 34] FP32 (detached backbone!)
        torch::Tensor danger_logits32;  // [N, 3, 34] FP32 (detached backbone!)
        torch::Tensor ending_logits32;  // [N, 8] FP32 (detached backbone!)
    };

    FttReadoutTensors ftt_forward_readouts(
        const torch::Tensor& x_n39d,             // [N, 39, D]
        const torch::Tensor& actor_e_cond_fp32,  // [N, cd] FP32
        const torch::Tensor& critic_e_cond_fp32, // [N, cd] FP32 (empty if !include_pub_aux)
        const torch::Tensor& mask_n684_bool,     // [N, 684] bool
        bool include_pub_aux = true
    ) const {
        const int64_t N = x_n39d.size(0);
        const int64_t D = d_model;

        auto out_gb = F::linear(actor_e_cond_fp32, pf(ftt_out_gb_w)).unsqueeze(1).chunk(2, -1);
        auto h_final32 = rmsnorm_fp32(x_n39d, pf(ftt_out_nw), out_gb[0], out_gb[1], rms_eps, torch::kFloat32);

        auto tile_logits = F::linear(h_final32.slice(1, 0, 34), pf(ftt_ro_tw), pf(ftt_ro_tb))
                               .reshape({N, kV2TileActions});
        auto glob_logits = F::linear(h_final32.select(1, 38), pf(ftt_ro_gw), pf(ftt_ro_gb));
        auto logits32 = torch::cat({tile_logits, glob_logits}, -1);

        auto neg_inf = torch::full_like(logits32, -1e9f);
        auto masked_logits = torch::where(mask_n684_bool, logits32, neg_inf);
        auto max_l = std::get<0>(masked_logits.max(-1, /*keepdim=*/true));
        auto exp_l = torch::where(mask_n684_bool, torch::exp(masked_logits - max_l), torch::zeros_like(logits32));
        auto sum_exp = exp_l.sum(-1, /*keepdim=*/true).clamp_min(1e-30f);
        auto lse = max_l + torch::log(sum_exp);
        auto log_probs32 = torch::where(mask_n684_bool, logits32 - lse, neg_inf);
        auto probs32 = exp_l / sum_exp;

        if (!include_pub_aux) {
            torch::Tensor empty;
            return FttReadoutTensors{
                h_final32,
                logits32,
                log_probs32,
                probs32,
                empty,
                empty,
                empty,
                empty,
                empty,
                empty
            };
        }

        // Detached backbone `h_det`, while `critic_e_cond_fp32` keeps FULL autograd (NO .detach()!)
        auto h_det = (compute_dtype == torch::kFloat32) ? h_final32.detach() : h_final32.detach().to(compute_dtype);
        auto critic_ec = (critic_e_cond_fp32.scalar_type() == compute_dtype)
            ? critic_e_cond_fp32
            : critic_e_cond_fp32.to(compute_dtype);
        auto h_self_reg = torch::cat({h_det.select(1, 34), h_det.select(1, 38)}, -1); // [N, 2*D]

        // 4-seat shared readout: hero ranks [0..4] 1D-centered ONLY; score col [4] double-masked seat-centered across 0..P!
        auto h_seats4 = h_det.slice(1, 34, 38); // [N, 4, D]
        auto h_reg4 = h_det.select(1, 38).unsqueeze(1).expand({N, 4, D});
        auto ec4 = critic_ec.unsqueeze(1).expand({N, 4, cond_dim});
        auto pv_in4 = torch::cat({h_seats4, h_reg4, ec4}, -1); // [N, 4, 2*D + cd]
        auto pv_h4 = torch::silu(F::linear(pv_in4, pc(ftt_pv_w1), pc(ftt_pv_b1)));
        auto pv_raw4 = F::linear(pv_h4, pc(ftt_pv_w2), pc(ftt_pv_b2)).to(torch::kFloat32); // [N, 4, 5]

        auto pv_rank0 = ftt_center_ranks_1d(pv_raw4.select(1, 0).slice(-1, 0, 4)); // [N, 4]
        auto pub_s_centered4 = ftt_center_ranks_1d(pv_raw4.select(2, 4)); // [N, 4], double-masked across 0..P!
        auto pub_v_dp32 = torch::cat({pv_rank0, pub_s_centered4.slice(-1, 0, 1)}, -1); // [N, 5]

        auto reg_exp = h_det.select(1, 38).unsqueeze(1).expand({N, 34, D});
        auto aux_pair = torch::cat({h_det.slice(1, 0, 34), reg_exp}, -1); // [N, 34, 2*D]
        auto aux9 = F::linear(
            torch::silu(F::linear(aux_pair, pc(ftt_aux_tw1), pc(ftt_aux_tb1))),
            pc(ftt_aux_tw2),
            pc(ftt_aux_tb2)
        ).to(torch::kFloat32).transpose(1, 2).contiguous(); // [N, 9, 34]

        auto end_h = torch::silu(F::linear(h_self_reg, pc(ftt_aux_ew1), pc(ftt_aux_eb1)));
        auto ending_logits32 = F::linear(end_h, pc(ftt_aux_ew2), pc(ftt_aux_eb2)).to(torch::kFloat32);

        return FttReadoutTensors{
            h_final32,
            logits32,
            log_probs32,
            probs32,
            pub_v_dp32,
            pub_s_centered4,
            aux9.slice(1, 0, 3),
            aux9.slice(1, 3, 6),
            aux9.slice(1, 6, 9),
            ending_logits32
        };
    }

    struct FttOracleQTensors {
        torch::Tensor v_base32; // [N, 4_rel, 5] FP32
        torch::Tensor q_all32;  // [N, 684, 4_rel, 5] FP32 uniform-legal-mean Dueling Q_oracle
        torch::Tensor a_raw32;  // [N, 684, 4_rel, 5] FP32 centered raw advantages
    };

    // Independent `Q_oracle` Entity Stem + Non-Spoiler 72-ch / 24-dim Fusion + `in_norm` + Mikiri `log(alpha)` Rotation!
    torch::Tensor ftt_embed_q_oracle_frames(
        const torch::Tensor& cells_i16,     // [N, 39, 76] int16
        const torch::Tensor& cont_f32,      // [N, 39, 16] float32
        const torch::Tensor& alphas_f32,    // [N] float32
        const torch::Tensor& ora_sp_n72_34, // [N, 72, 34] float32
        const torch::Tensor& ora_gl_n72     // [N, 72] float32
    ) const {
        const int64_t N = cells_i16.size(0);
        const int64_t OD = oracle_dim;
        const int64_t vocab_sz = pf(ftt_qo_cell_emb).size(0);

        auto cell_pad = F::pad(pf(ftt_qo_cell_emb), F::PadFuncOptions({0, 0, 0, 1})); // [V+1, OD] FP32
        auto valid = (cells_i16 >= 0) & (cells_i16 < vocab_sz);
        auto idx_i32 = torch::where(
            valid,
            cells_i16.to(torch::kInt32),
            torch::full_like(cells_i16, static_cast<int32_t>(vocab_sz), torch::kInt32)
        );
        const int64_t M = N * kV2Entities;
        auto offsets = torch::arange(
            0,
            M * kV2MaxSlots,
            kV2MaxSlots,
            torch::TensorOptions().dtype(torch::kInt32).device(device)
        );
        auto cell_sum = std::get<0>(at::embedding_bag(
            cell_pad,
            idx_i32.reshape({M * kV2MaxSlots}),
            offsets,
            /*scale_grad_by_freq=*/false,
            /*mode=*/0,
            /*sparse=*/false,
            /*per_sample_weights=*/std::nullopt,
            /*include_last_offset=*/false,
            /*padding_idx=*/vocab_sz
        )).view({N, kV2Entities, OD});

        auto key_e = F::embedding(ftt_key_roles_39, pf(ftt_qo_key_emb)).unsqueeze(0); // [1, 39, OD]
        auto c_tile = F::linear(cont_f32.slice(1, 0, 34), pf(ftt_qo_ct_w), pf(ftt_qo_ct_b));
        auto c_seat = F::linear(cont_f32.slice(1, 34, 38), pf(ftt_qo_cs_w), pf(ftt_qo_cs_b));
        auto c_reg  = F::linear(cont_f32.slice(1, 38, 39), pf(ftt_qo_cr_w), pf(ftt_qo_cr_b));
        auto cont_all = torch::cat({c_tile, c_seat, c_reg}, 1);

        auto ora_t = ora_sp_n72_34.transpose(1, 2).contiguous(); // [N, 34, 72] FP32
        auto add_tile = F::linear(ora_t, pf(ftt_qo_ot_w), pf(ftt_qo_ot_b)); // [N, 34, OD]

        auto opp3_in = ora_gl_n72.view({N, 3, 24}); // [N, 3, 24] FP32
        if (num_players == 3) {
            // Explicitly zero dummy seat `rel = 3` (`opp_idx = 2`, entity 37) for 3-player Sanma!
            opp3_in = torch::cat({
                opp3_in.slice(1, 0, 2),
                torch::zeros({N, 1, 24}, opp3_in.options())
            }, 1);
        }
        auto add_opp3 = F::linear(opp3_in, pf(ftt_qo_os_w)); // [N, 3, OD], bias = false!
        if (num_players == 3) {
            add_opp3 = torch::cat({
                add_opp3.slice(1, 0, 2),
                torch::zeros({N, 1, OD}, add_opp3.options())
            }, 1);
        }
        auto zero_1 = torch::zeros({N, 1, OD}, add_tile.options());
        auto ora_all = torch::cat({add_tile, zero_1, add_opp3, zero_1}, 1); // [N, 39, OD]

        auto raw = cell_sum + key_e + cont_all + ora_all;
        auto normed = rmsnorm_fp32(raw, pf(ftt_qo_in_nw), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

        auto safe_a = alphas_f32.clamp(1e-5f, 1.0f);
        auto u = torch::log(safe_a).view({N, 1, 1});
        auto theta = u * ftt_ora_alpha_omega; // [N, 1, OD/2]
        auto c = torch::cos(theta);
        auto s = torch::sin(theta);
        const int64_t half_od = OD / 2;
        auto z0 = normed.slice(-1, 0, half_od);
        auto z1 = normed.slice(-1, half_od, OD);
        auto rot = torch::cat({z0 * c - z1 * s, z0 * s + z1 * c}, -1);
        return rot; // Keep `Q_oracle` residual stream `z` in exact FP32!
    }

    // Single 3-sublayer `Q_oracle` block on whole-kyoku sequence (`z_bt39od`: `[B, T, 39, OD]`, `ora_e_cond_fp32`: `[B, cd]`).
    torch::Tensor ftt_forward_q_oracle_block_seq(
        int ol,
        const torch::Tensor& z_bt39od,
        const torch::Tensor& ora_e_cond_fp32
    ) const {
        const auto& ob = ftt_qo_blocks[static_cast<size_t>(ol)];
        const int64_t B = z_bt39od.size(0);
        const int64_t T = z_bt39od.size(1);
        const int64_t BT = B * T;
        const int64_t OD = oracle_dim;
        const int64_t OH = oracle_heads;
        const int64_t OT_h = oracle_temporal_heads;
        const int64_t OH_kv = oracle_temporal_kv_heads;
        const int64_t OHD = OD / OH;
        const int64_t OT_q = OT_h * OHD;
        const int64_t OT_kv = OH_kv * OHD;
        const int64_t half_ohd = OHD / 2;
        TORCH_CHECK(T <= kMaxRopePos, "Q_oracle sequence length T=", T, " exceeds kMaxRopePos=", kMaxRopePos);
        const double ot_sc = 1.0 / std::sqrt(static_cast<double>(OHD));

        auto gb = F::linear(ora_e_cond_fp32, pf(ob.cond_gb_w)); // [B, 6*OD] FP32
        auto gb_chunks = gb.chunk(6, -1);
        auto expand_bt = [&](const torch::Tensor& g_bd) -> torch::Tensor {
            return g_bd.view({B, 1, 1, OD}).expand({B, T, 1, OD}).reshape({BT, 1, OD});
        };
        auto view_bt = [&](const torch::Tensor& g_bd) -> torch::Tensor {
            return g_bd.view({B, 1, 1, OD});
        };

        auto z = ftt_spatial_mha_39(
            z_bt39od.reshape({BT, kV2Entities, OD}),
            ob.spatial,
            OH,
            OHD,
            expand_bt(gb_chunks[0]),
            expand_bt(gb_chunks[1])
        ).view({B, T, kV2Entities, OD});

        auto ut = rmsnorm_fp32(z, pf(ob.temporal.norm_w), view_bt(gb_chunks[2]), view_bt(gb_chunks[3]), rms_eps, compute_dtype);
        auto t_qkv = F::linear(ut, pc(ob.temporal.qkv_w)); // [B, T, 39, OT_q + 2*OT_kv]
        auto q_raw = t_qkv.slice(-1, 0, OT_q).view({B, T, kV2Entities, OT_h, OHD});
        auto k_raw = t_qkv.slice(-1, OT_q, OT_q + OT_kv).view({B, T, kV2Entities, OH_kv, OHD});
        auto v_cur = t_qkv.slice(-1, OT_q + OT_kv, OT_q + 2 * OT_kv).view({B, T, kV2Entities, OH_kv, OHD});

        auto q_norm = rmsnorm_fp32(q_raw, pf(ob.temporal.qn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);
        auto k_norm = rmsnorm_fp32(k_raw, pf(ob.temporal.kn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

        auto r_cos = ftt_ora_rope_cos.slice(0, 0, T).view({1, T, 1, 1, half_ohd});
        auto r_sin = ftt_ora_rope_sin.slice(0, 0, T).view({1, T, 1, 1, half_ohd});
        auto apply_seq_rope = [&](const torch::Tensor& z_in) -> torch::Tensor {
            auto z0 = z_in.slice(-1, 0, half_ohd);
            auto z1 = z_in.slice(-1, half_ohd, OHD);
            return torch::cat({z0 * r_cos - z1 * r_sin, z0 * r_sin + z1 * r_cos}, -1).to(compute_dtype);
        };

        auto q_rot = apply_seq_rope(q_norm).permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, OT_h, T, OHD});
        auto k_rot = apply_seq_rope(k_norm).permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, OH_kv, T, OHD});
        auto v_4d  = v_cur.permute({0, 2, 3, 1, 4}).contiguous().view({B * kV2Entities, OH_kv, T, OHD});

        auto band_mask = ftt_make_seq_band_mask(T);
        auto t_attn = at::scaled_dot_product_attention(
            q_rot, k_rot, v_4d,
            /*attn_mask=*/band_mask,
            /*dropout_p=*/0.0,
            /*is_causal=*/!band_mask.has_value(),
            /*scale=*/ot_sc,
            /*enable_gqa=*/true
        ).view({B, kV2Entities, OT_h, T, OHD}).permute({0, 3, 1, 2, 4}).contiguous().view({B, T, kV2Entities, OT_q});
        auto t_out = F::linear(t_attn, pc(ob.temporal.out_w));
        z = z + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

        z = ftt_relu2_ffn(z, ob.ffn, view_bt(gb_chunks[4]), view_bt(gb_chunks[5]));
        return z;
    }

    FttOracleQTensors ftt_readout_q_oracle(
        const torch::Tensor& z_n39od,           // [N, 39, OD]
        const torch::Tensor& ora_e_cond_n_fp32, // [N, cd] FP32
        const torch::Tensor& mask_n684_bool     // [N, 684] bool
    ) const {
        const int64_t N = z_n39od.size(0);
        const int64_t OD = oracle_dim;

        auto out_gb = F::linear(ora_e_cond_n_fp32, pf(ftt_qo_ogb_w)).unsqueeze(1).chunk(2, -1);
        auto z_out = rmsnorm_fp32(z_n39od, pf(ftt_qo_onw), out_gb[0], out_gb[1], rms_eps, compute_dtype);

        auto z_seats = z_out.slice(1, 34, 38); // [N, 4_rel, OD]
        auto z_reg_exp = z_out.select(1, 38).unsqueeze(1).expand({N, 4, OD});
        auto ec_exp = ora_e_cond_n_fp32.to(compute_dtype).unsqueeze(1).expand({N, 4, cond_dim});
        auto v_in = torch::cat({z_seats, z_reg_exp, ec_exp}, -1); // [N, 4, 2*OD + cd]
        auto v_h = torch::silu(F::linear(v_in, pc(ftt_qo_vw1), pc(ftt_qo_vb1)));
        auto v_raw = F::linear(v_h, pc(ftt_qo_vw2), pc(ftt_qo_vb2)).to(torch::kFloat32); // [N, 4, 5]
        auto v_base32 = ftt_center_rel_v5(v_raw); // [N, 4_rel, 5]

        auto a_tiles = F::linear(z_out.slice(1, 0, 34), pc(ftt_qo_atw), pc(ftt_qo_atb))
                           .reshape({N, kV2TileActions, 4, kV2ValDim});
        auto a_glob  = F::linear(z_out.select(1, 38), pc(ftt_qo_agw), pc(ftt_qo_agb))
                           .reshape({N, kV2GlobalActions, 4, kV2ValDim});
        auto a_cat32 = torch::cat({a_tiles, a_glob}, 1).to(torch::kFloat32); // [N, 684, 4, 5]
        auto a_raw32 = ftt_center_rel_v5(a_cat32); // [N, 684, 4_rel, 5]

        // Policy-independent Uniform-Legal-Mean Dueling (zero Padding NaN via clamp_min(1.0f))
        auto mask4 = mask_n684_bool.unsqueeze(-1).unsqueeze(-1); // [N, 684, 1, 1]
        auto a_masked = torch::where(mask4, a_raw32, torch::zeros_like(a_raw32));
        auto legal_cnt = mask_n684_bool.to(torch::kFloat32).sum(1).clamp_min(1.0f).view({N, 1, 1, 1});
        auto a_mean = a_masked.sum(1, /*keepdim=*/true) / legal_cnt; // [N, 1, 4, 5]
        auto tilde_A = torch::where(mask4, a_masked - a_mean, torch::zeros_like(a_masked));
        auto q_all32 = v_base32.unsqueeze(1) + tilde_A;
        return FttOracleQTensors{v_base32, q_all32, a_raw32};
    }

    struct FttOracleQTakenTensors {
        torch::Tensor v_base32;      // [N, 4, 5] FP32
        torch::Tensor q_taken32;     // [N, 4, 5] FP32
        torch::Tensor legal_cnt_raw; // [N] FP32
        torch::Tensor a_l2_frame32;  // [N] FP32 (empty when `!need_a_l2`)
    };

    FttOracleQTakenTensors ftt_readout_q_oracle_taken(
        const torch::Tensor& z_n39od,           // [N, 39, OD]
        const torch::Tensor& ora_e_cond_n_fp32, // [N, cd] FP32
        const torch::Tensor& mask_n684_bool,    // [N, 684] bool
        const torch::Tensor& t_act_n1,          // [N, 1] int64
        int active_p,
        bool need_a_l2
    ) const {
        const int64_t N = z_n39od.size(0);
        const int64_t OD = oracle_dim;

        auto out_gb = F::linear(ora_e_cond_n_fp32, pf(ftt_qo_ogb_w)).unsqueeze(1).chunk(2, -1);
        auto z_out = rmsnorm_fp32(z_n39od, pf(ftt_qo_onw), out_gb[0], out_gb[1], rms_eps, compute_dtype);

        auto z_seats = z_out.slice(1, 34, 38);
        auto z_reg_exp = z_out.select(1, 38).unsqueeze(1).expand({N, 4, OD});
        auto ec_exp = ora_e_cond_n_fp32.to(compute_dtype).unsqueeze(1).expand({N, 4, cond_dim});
        auto v_in = torch::cat({z_seats, z_reg_exp, ec_exp}, -1);
        auto v_h = torch::silu(F::linear(v_in, pc(ftt_qo_vw1), pc(ftt_qo_vb1)));
        auto v_raw = F::linear(v_h, pc(ftt_qo_vw2), pc(ftt_qo_vb2)).to(torch::kFloat32);
        auto v_base32 = ftt_center_rel_v5(v_raw); // [N, 4, 5]

        auto a_tiles = F::linear(z_out.slice(1, 0, 34), pc(ftt_qo_atw), pc(ftt_qo_atb))
                           .reshape({N, kV2TileActions, 4, kV2ValDim});
        auto a_glob  = F::linear(z_out.select(1, 38), pc(ftt_qo_agw), pc(ftt_qo_agb))
                           .reshape({N, kV2GlobalActions, 4, kV2ValDim});
        auto a_cat32 = torch::cat({a_tiles, a_glob}, 1).to(torch::kFloat32);
        auto a_raw32 = ftt_center_rel_v5(a_cat32); // [N, 684, 4, 5]

        auto mask4 = mask_n684_bool.unsqueeze(-1).unsqueeze(-1);
        auto a_masked = torch::where(mask4, a_raw32, torch::zeros_like(a_raw32));
        auto legal_cnt_raw = mask_n684_bool.to(torch::kFloat32).sum(1); // [N]
        auto legal_cnt = legal_cnt_raw.clamp_min(1.0f).view({N, 1, 1, 1});
        auto a_mean = (a_masked.sum(1, /*keepdim=*/true) / legal_cnt).squeeze(1); // [N, 4, 5]
        auto act_idx5 = t_act_n1.view({N, 1, 1, 1}).expand({N, 1, 4, kV2ValDim});
        auto a_taken = a_masked.gather(1, act_idx5).squeeze(1); // [N, 4, 5]
        auto q_taken32 = v_base32 + (a_taken - a_mean);

        torch::Tensor a_l2;
        if (need_a_l2) {
            a_l2 = a_raw32.pow(2).sum({1, 2, 3}) / static_cast<float>(kNumV2Actions * active_p * (active_p + 1));
        }
        return FttOracleQTakenTensors{v_base32, q_taken32, legal_cnt_raw, a_l2};
    }

    struct FttOracleQEvalTensors {
        torch::Tensor v_pi32;        // [N, 4, 5] FP32 policy-expected value \bar{V}_pi
        torch::Tensor q_taken32;     // [N, 4, 5] FP32 executed Q_theta(s, a_t)
        torch::Tensor hero_q_adv684; // [N, 684] FP32 (empty if !proj5_n15.defined())
    };

    FttOracleQEvalTensors ftt_readout_q_oracle_eval(
        const torch::Tensor& z_n39od,
        const torch::Tensor& ora_e_cond_n_fp32,
        const torch::Tensor& mask_n684_bool,
        const torch::Tensor& pi_eval_n684,
        const torch::Tensor& t_act_n1,
        const torch::Tensor& proj5_n15
    ) const {
        const int64_t N = z_n39od.size(0);
        auto qo = ftt_readout_q_oracle(z_n39od, ora_e_cond_n_fp32, mask_n684_bool);
        auto tilde_A = qo.q_all32 - qo.v_base32.unsqueeze(1); // [N, 684, 4, 5] (0 on illegal!)
        auto pi_det = pi_eval_n684.detach().unsqueeze(1); // [N, 1, 684]
        auto a_pi_mean = torch::bmm(pi_det, tilde_A.reshape({N, kNumV2Actions, kV2PerActionQ}))
                             .view({N, 4, kV2ValDim});
        auto v_pi32 = qo.v_base32 + a_pi_mean;
        auto act_idx5 = t_act_n1.view({N, 1, 1, 1}).expand({N, 1, 4, kV2ValDim});
        auto q_taken32 = qo.q_all32.gather(1, act_idx5).squeeze(1);

        torch::Tensor hero_q_adv684;
        if (proj5_n15.defined()) {
            auto ta0 = tilde_A.select(2, 0); // [N, 684, 5]
            auto ta0_pi = a_pi_mean.select(1, 0).unsqueeze(1); // [N, 1, 5]
            auto q_diff0 = torch::where(mask_n684_bool.unsqueeze(-1), ta0 - ta0_pi, torch::zeros_like(ta0));
            hero_q_adv684 = (q_diff0 * proj5_n15).sum(-1); // [N, 684]
        }
        return FttOracleQEvalTensors{v_pi32, q_taken32, hero_q_adv684};
    }

    FttOracleQTakenTensors ftt_forward_q_oracle_seq_taken(
        int64_t B,
        int64_t T,
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32,
        const torch::Tensor& cond6_b_fp32,
        const torch::Tensor& ora_sp_bt72_34,
        const torch::Tensor& ora_gl_bt72,
        const torch::Tensor& mask_bt684_bool,
        const torch::Tensor& t_act_bt1,
        int active_p
    ) const {
        const int64_t BT = B * T;
        const int64_t OD = oracle_dim;
        auto ora_ec = ftt_compute_ora_e_cond(cond6_b_fp32);
        auto z = ftt_embed_q_oracle_frames(cells_i16, cont_f32, alphas_f32, ora_sp_bt72_34, ora_gl_bt72)
                     .view({B, T, kV2Entities, OD});
        for (int ol = 0; ol < oracle_layers; ++ol) {
            z = ftt_forward_q_oracle_block_seq(ol, z, ora_ec);
        }
        auto ora_ec_bt = ora_ec.unsqueeze(1).expand({B, T, cond_dim}).reshape({BT, cond_dim});
        return ftt_readout_q_oracle_taken(
            z.reshape({BT, kV2Entities, OD}),
            ora_ec_bt,
            mask_bt684_bool,
            t_act_bt1,
            active_p,
            /*need_a_l2=*/false
        );
    }

    FttOracleQEvalTensors ftt_forward_q_oracle_seq_eval(
        int64_t B,
        int64_t T,
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32,
        const torch::Tensor& cond6_b_fp32,
        const torch::Tensor& ora_sp_bt72_34,
        const torch::Tensor& ora_gl_bt72,
        const torch::Tensor& mask_bt684_bool,
        const torch::Tensor& pi_eval_bt684,
        const torch::Tensor& t_act_bt1,
        const torch::Tensor& proj5_bt15
    ) const {
        const int64_t BT = B * T;
        const int64_t OD = oracle_dim;
        auto ora_ec = ftt_compute_ora_e_cond(cond6_b_fp32);
        auto z = ftt_embed_q_oracle_frames(cells_i16, cont_f32, alphas_f32, ora_sp_bt72_34, ora_gl_bt72)
                     .view({B, T, kV2Entities, OD});
        for (int ol = 0; ol < oracle_layers; ++ol) {
            z = ftt_forward_q_oracle_block_seq(ol, z, ora_ec);
        }
        auto ora_ec_bt = ora_ec.unsqueeze(1).expand({B, T, cond_dim}).reshape({BT, cond_dim});
        return ftt_readout_q_oracle_eval(
            z.reshape({BT, kV2Entities, OD}),
            ora_ec_bt,
            mask_bt684_bool,
            pi_eval_bt684,
            t_act_bt1,
            proj5_bt15
        );
    }

    // Whole-kyoku causal sequence `Q_oracle` (`[B, T]`, `BT = B * T`, uncheckpointed `no_grad` / validation forward).
    FttOracleQTensors ftt_forward_q_oracle_seq(
        int64_t B,
        int64_t T,
        const torch::Tensor& cells_i16,      // [BT, 39, 76]
        const torch::Tensor& cont_f32,       // [BT, 39, 24]
        const torch::Tensor& alphas_f32,     // [BT]
        const torch::Tensor& cond6_b_fp32,   // [B, 6]
        const torch::Tensor& ora_sp_bt72_34, // [BT, 72, 34] FP32
        const torch::Tensor& ora_gl_bt72,    // [BT, 72] FP32
        const torch::Tensor& mask_bt684_bool // [BT, 684] bool
    ) const {
        const int64_t BT = B * T;
        const int64_t OD = oracle_dim;
        auto ora_ec = ftt_compute_ora_e_cond(cond6_b_fp32); // [B, cd]
        auto z = ftt_embed_q_oracle_frames(cells_i16, cont_f32, alphas_f32, ora_sp_bt72_34, ora_gl_bt72)
                     .view({B, T, kV2Entities, OD});
        for (int ol = 0; ol < oracle_layers; ++ol) {
            z = ftt_forward_q_oracle_block_seq(ol, z, ora_ec);
        }
        auto ora_ec_bt = ora_ec.unsqueeze(1).expand({B, T, cond_dim}).reshape({BT, cond_dim});
        return ftt_readout_q_oracle(z.reshape({BT, kV2Entities, OD}), ora_ec_bt, mask_bt684_bool);
    }

    // Stateful `T = 1` batched RingPool `Q_oracle` (used when `eval_ora == true` on `RingPool`).
    FttOracleQTensors ftt_forward_q_oracle_ring(
        const torch::Tensor& cells_i16,     // [B, 39, 76]
        const torch::Tensor& cont_f32,      // [B, 39, 24]
        const torch::Tensor& alphas_f32,    // [B]
        const torch::Tensor& cond6_fp32,    // [B, 6]
        const torch::Tensor& ora_sp_b72_34, // [B, 72, 34] FP32
        const torch::Tensor& ora_gl_b72,    // [B, 72] FP32
        const torch::Tensor& mask_b684_bool,// [B, 684] bool
        const int32_t* slot_ids,
        int64_t B,
        bool commit
    ) {
        const int64_t OD = oracle_dim;
        const int64_t OH = oracle_heads;
        const int64_t OT_h = oracle_temporal_heads;
        const int64_t OH_kv = oracle_temporal_kv_heads;
        const int64_t OHD = OD / OH;
        const int64_t OT_q = OT_h * OHD;
        const int64_t OT_kv = OH_kv * OHD;
        const int64_t W = ftt_window;
        const int64_t half_ohd = OHD / 2;
        const double ot_sc = 1.0 / std::sqrt(static_cast<double>(OHD));

        int32_t max_sid = 0;
        for (int64_t b = 0; b < B; ++b) {
            if (slot_ids[b] > max_sid) max_sid = slot_ids[b];
        }
        ftt_ensure_ora_ring_pool(max_sid + 1);

        std::vector<int64_t> h_slots(static_cast<size_t>(B));
        std::vector<int64_t> h_pos_rope(static_cast<size_t>(B));
        std::vector<int64_t> h_write(static_cast<size_t>(B));
        std::vector<int64_t> h_start(static_cast<size_t>(B));
        std::vector<int64_t> h_len(static_cast<size_t>(B));
        int64_t max_len = 1;
        bool uniform_len = true;

        for (int64_t b = 0; b < B; ++b) {
            const int32_t sid = slot_ids[b];
            const int64_t pos = static_cast<int64_t>(ring_pool_steps[static_cast<size_t>(sid)]);
            TORCH_CHECK(
                ring_pool_ora_steps[static_cast<size_t>(sid)] == ring_pool_steps[static_cast<size_t>(sid)],
                "Q_oracle RingPool step (", ring_pool_ora_steps[static_cast<size_t>(sid)],
                ") desynchronized from Actor RingPool step (", pos, ") on slot ", sid
            );
            TORCH_CHECK(pos < kMaxRopePos, "Q_oracle RingPool step pos=", pos, " exceeds kMaxRopePos=", kMaxRopePos);
            const int64_t st = std::max<int64_t>(0, pos + 1 - W);
            const int64_t ln = pos + 1 - st;
            h_slots[static_cast<size_t>(b)] = sid;
            h_pos_rope[static_cast<size_t>(b)] = pos;
            h_write[static_cast<size_t>(b)] = pos % W;
            h_start[static_cast<size_t>(b)] = st;
            h_len[static_cast<size_t>(b)] = ln;
            if (ln > max_len) max_len = ln;
            if (b > 0 && ln != h_len[0]) uniform_len = false;
        }
        if (uniform_len && h_len[0] != max_len) uniform_len = false;

        auto i64_cpu = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
        auto t_slots = torch::from_blob(h_slots.data(), {B}, i64_cpu).clone().to(device);
        auto t_pos_rope = torch::from_blob(h_pos_rope.data(), {B}, i64_cpu).clone().to(device);
        auto t_write = torch::from_blob(h_write.data(), {B}, i64_cpu).clone().to(device);
        auto t_start = torch::from_blob(h_start.data(), {B}, i64_cpu).clone().to(device);
        auto t_len = torch::from_blob(h_len.data(), {B}, i64_cpu).clone().to(device);

        auto r_cos = ftt_ora_rope_cos.index_select(0, t_pos_rope).view({B, 1, 1, half_ohd});
        auto r_sin = ftt_ora_rope_sin.index_select(0, t_pos_rope).view({B, 1, 1, half_ohd});

        auto j_grid = torch::arange(max_len, torch::TensorOptions().dtype(torch::kInt64).device(device)).unsqueeze(0);
        auto ring_idx = (t_start.unsqueeze(1) + j_grid).remainder(W);
        auto gather_idx = ring_idx.view({B, 1, 1, max_len, 1}).expand({B, kV2Entities, OH_kv, max_len, OHD});
        auto w_idx = t_write.view({B, 1, 1, 1, 1}).expand({B, kV2Entities, OH_kv, 1, OHD});

        std::optional<torch::Tensor> attn_mask_opt = std::nullopt;
        if (!uniform_len) {
            auto valid_bool = (j_grid < t_len.unsqueeze(1)).view({B, 1, 1, 1, max_len});
            auto z_bias = torch::zeros({1}, torch::TensorOptions().dtype(compute_dtype).device(device));
            auto neg_bias = torch::full({1}, static_cast<float>(-1e9f), torch::TensorOptions().dtype(compute_dtype).device(device));
            attn_mask_opt = torch::where(valid_bool, z_bias, neg_bias).expand({B, kV2Entities, 1, 1, max_len}).reshape({B * kV2Entities, 1, 1, max_len});
        }

        auto ora_ec = ftt_compute_ora_e_cond(cond6_fp32);
        auto z = ftt_embed_q_oracle_frames(cells_i16, cont_f32, alphas_f32, ora_sp_b72_34, ora_gl_b72);

        for (int ol = 0; ol < oracle_layers; ++ol) {
            const auto& ob = ftt_qo_blocks[static_cast<size_t>(ol)];
            auto gb = F::linear(ora_ec, pf(ob.cond_gb_w)).unsqueeze(1); // [B, 1, 6*OD]
            auto gb_c = gb.chunk(6, -1);

            z = ftt_spatial_mha_39(z, ob.spatial, OH, OHD, gb_c[0], gb_c[1]);

            auto ut = rmsnorm_fp32(z, pf(ob.temporal.norm_w), gb_c[2], gb_c[3], rms_eps, compute_dtype);
            auto t_qkv = F::linear(ut, pc(ob.temporal.qkv_w)); // [B, 39, OT_q + 2*OT_kv]
            auto q_raw = t_qkv.slice(-1, 0, OT_q).view({B, kV2Entities, OT_h, OHD});
            auto k_raw = t_qkv.slice(-1, OT_q, OT_q + OT_kv).view({B, kV2Entities, OH_kv, OHD});
            auto v_cur = t_qkv.slice(-1, OT_q + OT_kv, OT_q + 2 * OT_kv).view({B, kV2Entities, OH_kv, OHD});

            auto q_norm = rmsnorm_fp32(q_raw, pf(ob.temporal.qn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);
            auto k_norm = rmsnorm_fp32(k_raw, pf(ob.temporal.kn_w), c10::nullopt, c10::nullopt, rms_eps, torch::kFloat32);

            auto rot_fn = [&](const torch::Tensor& z_in) -> torch::Tensor {
                auto z0 = z_in.slice(-1, 0, half_ohd);
                auto z1 = z_in.slice(-1, half_ohd, OHD);
                return torch::cat({z0 * r_cos - z1 * r_sin, z0 * r_sin + z1 * r_cos}, -1).to(compute_dtype);
            };
            auto q_rot = rot_fn(q_norm).unsqueeze(3).reshape({B * kV2Entities, OT_h, 1, OHD});
            auto k_rot = rot_fn(k_norm);

            const size_t uol = static_cast<size_t>(ol);
            auto sub_k = ring_pool_ora_k[uol].index_select(0, t_slots);
            auto sub_v = ring_pool_ora_v[uol].index_select(0, t_slots);
            sub_k.scatter_(3, w_idx, k_rot.unsqueeze(3));
            sub_v.scatter_(3, w_idx, v_cur.unsqueeze(3));
            if (commit) {
                ring_pool_ora_k[uol].index_copy_(0, t_slots, sub_k);
                ring_pool_ora_v[uol].index_copy_(0, t_slots, sub_v);
            }

            auto k_hist = sub_k.gather(3, gather_idx).reshape({B * kV2Entities, OH_kv, max_len, OHD});
            auto v_hist = sub_v.gather(3, gather_idx).reshape({B * kV2Entities, OH_kv, max_len, OHD});

            auto t_attn = at::scaled_dot_product_attention(
                q_rot, k_hist, v_hist,
                attn_mask_opt,
                0.0,
                /*is_causal=*/false,
                /*scale=*/ot_sc,
                /*enable_gqa=*/true
            ).view({B, kV2Entities, OT_q});
            auto t_out = F::linear(t_attn, pc(ob.temporal.out_w));
            z = z + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

            z = ftt_relu2_ffn(z, ob.ffn, gb_c[4], gb_c[5]);
        }

        return ftt_readout_q_oracle(z, ora_ec, mask_b684_bool);
    }

    // Exact IEEE FP32 5-step Quintic Newton-Schulz (`cast_dtype = torch.float32`, `match_rms_adamw`).
    // Must run under `ScopedExactFp32Guard` so cuBLAS never truncates FP32 matmuls to 10-bit TF32!
    torch::Tensor newton_schulz_5_ortho(const torch::Tensor& g_2d_fp32) const {
        const int64_t rows = g_2d_fp32.size(0);
        const int64_t cols = g_2d_fp32.size(1);
        torch::Tensor x = (g_2d_fp32.scalar_type() == torch::kFloat32)
            ? g_2d_fp32
            : g_2d_fp32.to(torch::kFloat32);
        const bool tall = rows > cols;
        if (tall) {
            x = x.t();
        }
        x = x / (x.norm() + 1e-7f);
        for (int step = 0; step < 5; ++step) {
            auto a = torch::matmul(x, x.t());
            auto b = -4.7750f * a + 2.0315f * torch::matmul(a, a);
            x = 3.4445f * x + torch::matmul(b, x);
        }
        if (tall) {
            x = x.t();
        }
        const float scale = std::sqrt(static_cast<float>(std::max(rows, cols)))
                          * std::sqrt(1.0f / 19.0f);
        return x * scale;
    }

    void step_v2_muon_adamw(
        float muon_lr,
        float muon_critic_lr,
        float muon_momentum,
        float adamw_actor_lr,
        float adamw_critic_lr,
        float actor_wd,
        float critic_wd,
        float max_grad_norm,
        float* out_grad_norms2
    ) {
        TORCH_CHECK(is_train && is_v2, "step_v2_muon_adamw requires trainable Janri v2 FTT engine");
        torch::NoGradGuard no_grad;
        // Unconditionally disable TF32 on CUDA even when `compute_dtype == kBFloat16` so FP32 Muon is true IEEE FP32!
        ScopedExactFp32Guard fp32_guard(device.is_cuda());

        const size_t n_total = master_params.size();
        std::vector<size_t> actor_indices;
        std::vector<torch::Tensor> actor_grads;
        std::vector<size_t> critic_indices;
        std::vector<torch::Tensor> critic_grads;
        actor_indices.reserve(n_total);
        actor_grads.reserve(n_total);
        critic_indices.reserve(n_total);
        critic_grads.reserve(n_total);

        for (size_t i = 0; i < n_total; ++i) {
            auto& p = master_params[i];
            if (!p.grad().defined()) continue;
            const auto& meta = ftt_optim_meta[i];
            const float eff_lr = meta.is_actor
                ? (meta.is_muon ? muon_lr : adamw_actor_lr)
                : (meta.is_muon ? muon_critic_lr : adamw_critic_lr);
            if (eff_lr <= 0.0f) {
                p.mutable_grad().reset();
                continue;
            }
            if (p.grad().scalar_type() != torch::kFloat32) {
                p.mutable_grad() = p.grad().to(torch::kFloat32);
            }
            if (meta.is_actor) {
                actor_indices.push_back(i);
                actor_grads.push_back(p.grad());
            } else {
                critic_indices.push_back(i);
                critic_grads.push_back(p.grad());
            }
        }

        double actor_gnorm = 0.0;
        if (!actor_grads.empty()) {
            auto per_norms = torch::_foreach_norm(actor_grads, 2.0);
            double total_sq = torch::stack(per_norms).pow(2).sum().item<double>();
            actor_gnorm = std::sqrt(total_sq);
        }
        double critic_gnorm = 0.0;
        if (!critic_grads.empty()) {
            auto per_norms = torch::_foreach_norm(critic_grads, 2.0);
            double total_sq = torch::stack(per_norms).pow(2).sum().item<double>();
            critic_gnorm = std::sqrt(total_sq);
        }

        out_grad_norms2[0] = static_cast<float>(actor_gnorm);
        out_grad_norms2[1] = static_cast<float>(critic_gnorm);

        if (!std::isfinite(actor_gnorm) || !std::isfinite(critic_gnorm)) {
            for (auto& p : master_params) {
                if (p.grad().defined()) p.mutable_grad().reset();
            }
            return;
        }

        // Always clip Actor and Non-Actor gradient norms independently to `max_grad_norm`!
        if (!actor_grads.empty() && max_grad_norm > 0.0f && actor_gnorm > static_cast<double>(max_grad_norm)) {
            const double clip_coef = static_cast<double>(max_grad_norm) / (actor_gnorm + 1e-6);
            torch::_foreach_mul_(actor_grads, clip_coef);
        }
        if (!critic_grads.empty() && max_grad_norm > 0.0f && critic_gnorm > static_cast<double>(max_grad_norm)) {
            const double clip_coef = static_cast<double>(max_grad_norm) / (critic_gnorm + 1e-6);
            torch::_foreach_mul_(critic_grads, clip_coef);
        }

        const double beta1 = 0.9;
        const double beta2 = 0.999;

        auto apply_group_updates = [&](const std::vector<size_t>& indices, const std::vector<torch::Tensor>& grads) {
            for (size_t k = 0; k < indices.size(); ++k) {
                const size_t idx = indices[k];
                auto& p = master_params[idx];
                const auto& g = grads[k];
                const auto& meta = ftt_optim_meta[idx];
                param_step[idx] += 1;

                if (meta.is_muon) {
                    const float m_lr = meta.is_actor ? muon_lr : muon_critic_lr;
                    const float m_wd = meta.is_actor ? actor_wd : critic_wd;
                    if (m_wd > 0.0f) {
                        p.mul_(1.0f - m_lr * m_wd);
                    }
                    auto& mom = exp_avg[idx];
                    mom.mul_(muon_momentum).add_(g, 1.0f - muon_momentum);
                    auto g_nest = g.lerp(mom, muon_momentum);

                    torch::Tensor u_ortho;
                    if (meta.q_rows > 0) {
                        auto chunks = g_nest.split({meta.q_rows, meta.k_rows, meta.v_rows}, 0);
                        auto uq = newton_schulz_5_ortho(chunks[0]);
                        auto uk = newton_schulz_5_ortho(chunks[1]);
                        auto uv = newton_schulz_5_ortho(chunks[2]);
                        u_ortho = torch::cat({uq, uk, uv}, 0);
                    } else {
                        u_ortho = newton_schulz_5_ortho(g_nest);
                    }
                    p.add_(u_ortho, -m_lr);
                } else {
                    // Decoupled bias-corrected AdamW with STRICT `wd = 0.0`!
                    const double lr_i = static_cast<double>(meta.is_actor ? adamw_actor_lr : adamw_critic_lr);
                    auto& m1 = exp_avg[idx];
                    auto& m2 = exp_avg_sq[idx];
                    m1.mul_(beta1).add_(g, 1.0 - beta1);
                    m2.mul_(beta2).addcmul_(g, g, 1.0 - beta2);
                    const double step_d = static_cast<double>(param_step[idx]);
                    const double bc1 = 1.0 - std::pow(beta1, step_d);
                    const double bc2 = 1.0 - std::pow(beta2, step_d);
                    auto denom = (m2.sqrt() / std::sqrt(bc2)).add_(1e-8);
                    p.addcdiv_(m1, denom, -lr_i / bc1);
                }
                p.mutable_grad().reset();
            }
        };

        apply_group_updates(actor_indices, actor_grads);
        apply_group_updates(critic_indices, critic_grads);
        broadcast_params_to_replicas();
    }

    void update_v2_ema(float ema_decay, bool include_actor) {
        TORCH_CHECK(is_train && is_v2, "update_v2_ema requires trainable Janri v2 FTT engine");
        torch::NoGradGuard no_grad;
        if (ema_params.empty()) {
            return;
        }
        const size_t n_total = master_params.size();
        if (include_actor) {
            if (ema_decay > 0.0f && ema_decay < 1.0f) {
                torch::_foreach_mul_(ema_params, static_cast<double>(ema_decay));
                torch::_foreach_add_(ema_params, master_params, 1.0 - static_cast<double>(ema_decay));
            } else if (ema_decay <= 0.0f) {
                torch::_foreach_copy_(ema_params, master_params);
            }
        } else {
            for (size_t i = 0; i < n_total; ++i) {
                if (!ftt_optim_meta[i].is_actor) {
                    if (ema_decay > 0.0f && ema_decay < 1.0f) {
                        ema_params[i].mul_(static_cast<double>(ema_decay));
                        ema_params[i].add_(master_params[i], 1.0 - static_cast<double>(ema_decay));
                    } else if (ema_decay <= 0.0f) {
                        ema_params[i].copy_(master_params[i]);
                    }
                }
            }
        }
    }

    // ========================================================================
    // Janri v1: 46-Action Stateless Forward Pass
    // ========================================================================

    struct ForwardTensors {
        torch::Tensor logits_fp32;          // [B, 46]
        torch::Tensor masked_log_probs_fp32;// [B, 46]
        torch::Tensor probs_fp32;           // [B, 46]
        torch::Tensor v_dp_fp32;            // [B, 4] (zero-sum!)
        torch::Tensor adv_fp32;             // [B, 46] (policy-centered & EB-shrunk)
        torch::Tensor wait_logits_fp32;     // [B, 3, 34]
        torch::Tensor own_logits_fp32;      // [B, 3, 34]
    };

    ForwardTensors forward(
        const torch::Tensor& pub_sp_in,   // [B, 96, 34] float32
        const torch::Tensor& pub_gl_in,   // [B, 64] float32
        const torch::Tensor& delta_w_in,  // [B, 4] float32 (unused in v1)
        const torch::Tensor& legal_mask_bool, // [B, 46] bool
        const c10::optional<torch::Tensor>& ora_sp_in,
        const c10::optional<torch::Tensor>& ora_gl_in,
        bool detach_adv_backbone = false,
        bool need_adv = true
    ) const {
        (void)delta_w_in;
        (void)ora_sp_in;
        (void)ora_gl_in;
        TORCH_CHECK(!is_v2, "Janri v1 stateless forward() called on Janri v2 FTT engine");
        const int64_t B = pub_sp_in.size(0);
        const int64_t D = d_model;
        const int64_t H = num_heads;
        const int64_t HD = head_dim;

        // ---- 1. InputStem ----
        auto tiles_in = pub_sp_in.transpose(1, 2).contiguous().to(compute_dtype); // [B, 34, 96]
        auto role_e = F::embedding(role_idx_34, pf(stem_role_emb)).to(compute_dtype).unsqueeze(0); // [1, 34, D]
        auto tile_tok = F::linear(tiles_in, pc(stem_tp_w), pc(stem_tp_b)) + role_e;
        tile_tok = rmsnorm_fp32(tile_tok, pf(stem_tn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);

        auto g1 = torch::silu(F::linear(pub_gl_in.to(compute_dtype), pc(stem_g1_w), pc(stem_g1_b)));
        auto g2 = F::linear(g1, pc(stem_g2_w), pc(stem_g2_b)).unsqueeze(1); // [B, 1, D]
        auto glob_tok = rmsnorm_fp32(g2, pf(stem_gn_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);

        auto seq = torch::cat({tile_tok, glob_tok}, 1); // [B, 35, D]

        // ---- 2. 12 Backbone Blocks ----
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(HD));
        for (int l = 0; l < num_layers; ++l) {
            const auto& blk = blocks[l];

            // Sublayer A: SuitCleanConv(k=5) + HonorMixer + GlobalGate
            auto u = rmsnorm_fp32(seq, pf(blk.conv_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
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
            auto ua = rmsnorm_fp32(seq, pf(blk.attn_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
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
            auto uf = rmsnorm_fp32(seq, pf(blk.ffn_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype);
            auto gu_w = torch::cat({pc(blk.wg), pc(blk.wu)}, 0); // [2*ffn_dim, D]
            auto gu = F::linear(uf, gu_w).chunk(2, -1);
            auto ffn_mid = torch::silu(gu[0]) * gu[1];
            seq = seq + F::linear(ffn_mid, pc(blk.wd)) * pc(blk.ls_ffn).view({1, 1, D});
        }

        // ---- 3. Final Norm & MultiQueryPool (1024D) ----
        auto h_final = rmsnorm_fp32(seq, pf(final_norm_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype); // [B, 35, D]

        auto pk = F::linear(h_final, pc(pool_kw)).to(torch::kFloat32); // [B, 35, D]
        auto pv = F::linear(h_final, pc(pool_vw)); // [B, 35, PV]
        auto pq_scores = torch::matmul(pf(pool_q).unsqueeze(0), pk.transpose(1, 2)) / std::sqrt(static_cast<double>(D)); // [B, Q, 35]
        auto pq_weights = torch::softmax(pq_scores, -1).to(compute_dtype);
        auto pooled_q = torch::matmul(pq_weights, pv).reshape({B, num_pool_queries * pool_value_dim});
        auto concat_pool = torch::cat({pooled_q, h_final.select(1, 34)}, -1);
        auto p_raw = F::linear(concat_pool, pc(pool_ow), pc(pool_ob));
        auto h_pool = torch::silu(rmsnorm_fp32(p_raw, pf(pool_on_w), c10::nullopt, c10::nullopt, rms_eps, compute_dtype)); // [B, P]

        // ---- 4. Four Heads ----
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
        auto logits32 = torch::cat({slot_0_33, slot_34_36, slot_37_45}, -1).to(torch::kFloat32); // [B, 46]

        auto neg_inf = torch::full_like(logits32, -1e9f);
        auto masked_logits = torch::where(legal_mask_bool, logits32, neg_inf);
        auto max_l = std::get<0>(masked_logits.max(-1, /*keepdim=*/true));
        auto exp_l = torch::where(legal_mask_bool, torch::exp(masked_logits - max_l), torch::zeros_like(logits32));
        auto sum_exp = exp_l.sum(-1, /*keepdim=*/true).clamp_min(1e-30f);
        auto lse = max_l + torch::log(sum_exp);
        auto log_probs32 = torch::where(legal_mask_bool, logits32 - lse, neg_inf);
        auto probs32 = exp_l / sum_exp;

        auto v_raw = F::linear(torch::silu(F::linear(h_pool, pc(val_w1), pc(val_b1))), pc(val_w2), pc(val_b2)).to(torch::kFloat32);
        auto v_dp32 = v_raw - v_raw.mean(-1, /*keepdim=*/true);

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

        auto h_aux = F::linear(h_pool, pc(aux_ctx_w), pc(aux_ctx_b)).unsqueeze(1).expand({B, 34, D});
        auto aux_pair = torch::cat({h_tiles, h_aux}, -1);
        auto aux6 = F::linear(torch::silu(F::linear(aux_pair, pc(aux_w1), pc(aux_b1))), pc(aux_w2), pc(aux_b2))
                        .to(torch::kFloat32)
                        .transpose(1, 2)
                        .contiguous(); // [B, 6, 34]
        auto wait_logits = aux6.slice(1, 0, 3);
        auto own_logits = aux6.slice(1, 3, 6);

        return ForwardTensors{
            logits32,
            log_probs32,
            probs32,
            v_dp32,
            adv32,
            wait_logits,
            own_logits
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

inline void unpack_v2_masks_u64_to_bool(const uint64_t* masks11, int64_t N, bool* out_bool) {
    for (int64_t n = 0; n < N; ++n) {
        const uint64_t* words = masks11 + n * 11;
        bool* row = out_bool + n * kNumV2Actions;
        for (int a = 0; a < kNumV2Actions; ++a) {
            row[a] = ((words[a >> 6] >> (a & 63)) & 1ULL) != 0ULL;
        }
    }
}

torch::Tensor v2_masks_u64_to_bool(const uint64_t* masks11, int64_t N, torch::Device dev) {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)
    if (dev.is_cuda() && N > 0) {
        const auto* bytes_ptr = reinterpret_cast<const uint8_t*>(masks11);
        auto gpu_bytes = torch::from_blob(const_cast<uint8_t*>(bytes_ptr), {N, 88}, torch::kUInt8).to(dev);
        auto shifts = torch::arange(0, 8, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        auto bits = (gpu_bytes.unsqueeze(-1).bitwise_right_shift(shifts) & 1) != 0;
        return bits.reshape({N, 704}).slice(1, 0, kNumV2Actions).contiguous();
    }
#endif
    auto cpu_bool = torch::empty({N, kNumV2Actions}, torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
    unpack_v2_masks_u64_to_bool(masks11, N, cpu_bool.data_ptr<bool>());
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
    int32_t ftt_temporal_heads,
    int32_t ftt_temporal_kv_heads,
    int32_t ftt_window,
    float rope_base,
    int32_t oracle_layers,
    int32_t oracle_heads,
    int32_t oracle_temporal_heads,
    int32_t oracle_temporal_kv_heads,
    int32_t oracle_ffn_dim,
    float rms_eps,
    float eb_lambda_shrink,
    float wait_pos_weight,
    bool is_v2_flag,
    int32_t num_players,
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
    eng->ftt_temporal_heads = (ftt_temporal_heads > 0) ? ftt_temporal_heads : 6;
    eng->ftt_temporal_kv_heads = (ftt_temporal_kv_heads > 0) ? ftt_temporal_kv_heads : 2;
    eng->ftt_window = (ftt_window > 0) ? ftt_window : 128;
    eng->rope_base = (rope_base > 0.0f) ? rope_base : 10000.0f;
    eng->oracle_layers = (oracle_layers > 0) ? oracle_layers : 6;
    eng->oracle_heads = (oracle_heads > 0) ? oracle_heads : 8;
    eng->oracle_temporal_heads = (oracle_temporal_heads > 0) ? oracle_temporal_heads : 6;
    eng->oracle_temporal_kv_heads = (oracle_temporal_kv_heads > 0) ? oracle_temporal_kv_heads : 2;
    eng->oracle_ffn_dim = (oracle_ffn_dim > 0) ? oracle_ffn_dim : 1536;
    eng->num_players = (num_players == 3) ? 3 : 4;
    eng->rms_eps = rms_eps;
    eng->eb_lambda_shrink = eb_lambda_shrink;
    eng->wait_pos_weight = (wait_pos_weight > 1e-6f) ? static_cast<double>(wait_pos_weight) : 6.0;
    eng->ln_wait_pos_weight = static_cast<float>(std::log(eng->wait_pos_weight));
    eng->is_v2 = is_v2_flag;
    eng->has_oracle_critic = has_oracle_critic_flag;
    eng->is_train = is_train_flag;
    eng->device = target_device;
    eng->compute_dtype = (use_bf16_compute && target_device.is_cuda()) ? torch::kBFloat16 : torch::kFloat32;

    if (eng->is_v2) {
        const int o_hd = std::max(2, eng->oracle_dim / std::max(1, eng->oracle_heads));
        build_ftt_static_indices(
            eng->device,
            eng->d_model,
            eng->oracle_dim,
            eng->num_players,
            eng->head_dim,
            o_hd,
            eng->rope_base,
            eng->ftt_key_roles_39,
            eng->ftt_spatial_rel_1521,
            eng->ftt_alpha_omega,
            eng->ftt_ora_alpha_omega,
            eng->ftt_active_rank_mask,
            eng->ftt_active_pp_mask,
            eng->ftt_aux_valid_mask,
            eng->ftt_aux_active_elems,
            eng->ftt_sanma_spatial_mask,
            eng->ftt_rope_cos,
            eng->ftt_rope_sin,
            eng->ftt_ora_rope_cos,
            eng->ftt_ora_rope_sin
        );
    } else {
        build_static_indices(
            eng->device,
            eng->role_idx_34,
            eng->rel_flat_1225,
            eng->five_idx_3
        );
    }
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
        if (param_lr_mults != nullptr) {
            eng->param_lr_mult.assign(param_lr_mults, param_lr_mults + num_params);
        } else {
            eng->param_lr_mult.assign(num_params, 1.0);
        }
        if (param_wds != nullptr) {
            eng->param_wd.assign(param_wds, param_wds + num_params);
        } else {
            eng->param_wd.assign(num_params, 0.0);
        }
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
    // Safe post-`bind_handles()` VRAM slimming (§6.1):
    if (eng->is_v2) {
        if (eng->is_train && alloc_optim_ema) {
            for (size_t i = 0; i < eng->master_params.size(); ++i) {
                if (eng->ftt_optim_meta[i].is_muon) {
                    eng->exp_avg_sq[i] = torch::Tensor();
                }
            }
        } else if (!eng->is_train && eng->compute_dtype != torch::kFloat32) {
            auto pf_mask = eng->ftt_collect_pf_mask();
            for (size_t i = 0; i < eng->master_params.size(); ++i) {
                if (!pf_mask[i]) {
                    eng->master_params[i] = torch::Tensor();
                }
            }
        }
    }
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
    (void)v2_sp_nullable;
    (void)v2_gl_nullable;
    (void)events_u32_nullable;
    (void)event_lens_nullable;
    (void)table_obs_nullable;
    (void)ora_sp_nullable;
    (void)ora_gl_nullable;
    (void)out_ora_v_dp_nullable;
    if (sub_B <= 0) {
        return;
    }
    torch::NoGradGuard no_grad;
    c10::OptionalDeviceGuard dev_guard(eng->device);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && eng->device.is_cuda());
    auto dev = eng->device;

    auto t_sp = torch::from_blob(const_cast<float*>(pub_sp + offset * 96 * 34), {sub_B, 96, 34}, torch::kFloat32).to(dev);
    auto t_gl = torch::from_blob(const_cast<float*>(pub_gl + offset * 64), {sub_B, 64}, torch::kFloat32).to(dev);
    auto t_dw = torch::from_blob(const_cast<float*>(delta_w + offset * 4), {sub_B, 4}, torch::kFloat32).to(dev);
    auto t_mask = masks_u64_to_bool(legal_masks + offset, sub_B, dev);

    auto res = eng->forward(
        t_sp, t_gl, t_dw, t_mask, c10::nullopt, c10::nullopt,
        /*detach_adv_backbone=*/false, /*need_adv=*/true
    );
    auto wait_p = torch::sigmoid(res.wait_logits_fp32 - eng->ln_wait_pos_weight).reshape({sub_B, 102});
    auto own_p = torch::sigmoid(res.own_logits_fp32).reshape({sub_B, 102});

    std::vector<torch::Tensor> cat_parts;
    cat_parts.reserve(7);
    cat_parts.push_back(res.logits_fp32);
    cat_parts.push_back(res.masked_log_probs_fp32);
    cat_parts.push_back(res.probs_fp32);
    cat_parts.push_back(res.v_dp_fp32);
    cat_parts.push_back(res.adv_fp32);
    cat_parts.push_back(wait_p);
    cat_parts.push_back(own_p);

    auto cpu_pack = torch::cat(cat_parts, /*dim=*/1).to(torch::kCPU, torch::kFloat32).contiguous();
    const float* base_ptr = cpu_pack.data_ptr<float>();
    const int64_t row_stride = 392;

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
        std::memset(out_table_v_dp + dst * 4, 0, 4 * sizeof(float));
        out_kyoku_delta_ev[dst] = 0.0f;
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

int32_t janri_torch_take_last_error(char* out_buf, int32_t buf_cap) {
    if (g_last_ffi_error.empty()) {
        if (out_buf != nullptr && buf_cap > 0) {
            out_buf[0] = '\0';
        }
        return 0;
    }
    const size_t full_len = g_last_ffi_error.size();
    if (out_buf != nullptr && buf_cap > 0) {
        const size_t copy_len = std::min(full_len, static_cast<size_t>(buf_cap - 1));
        std::memcpy(out_buf, g_last_ffi_error.data(), copy_len);
        out_buf[copy_len] = '\0';
    }
    g_last_ffi_error.clear();
    return static_cast<int32_t>(std::min<size_t>(full_len, 2147483647ULL));
}

int32_t janri_torch_cuda_is_available() {
    JANRI_FFI_TRY
    if (is_cuda_env_disabled()) {
        return 0;
    }
    ensure_cuda_backend_loaded();
    return torch::cuda::is_available() ? 1 : 0;
    JANRI_FFI_CATCH_RET("janri_torch_cuda_is_available", 0)
}

int32_t janri_torch_cuda_device_count() {
    JANRI_FFI_TRY
    if (is_cuda_env_disabled()) {
        return 0;
    }
    ensure_cuda_backend_loaded();
    if (!torch::cuda::is_available()) {
        return 0;
    }
    return static_cast<int32_t>(torch::cuda::device_count());
    JANRI_FFI_CATCH_RET("janri_torch_cuda_device_count", 0)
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
    int32_t ftt_temporal_heads,
    int32_t ftt_temporal_kv_heads,
    int32_t ftt_window,
    float rope_base,
    int32_t oracle_layers,
    int32_t oracle_heads,
    int32_t oracle_temporal_heads,
    int32_t oracle_temporal_kv_heads,
    int32_t oracle_ffn_dim,
    float rms_eps,
    float eb_lambda_shrink,
    float wait_pos_weight,
    int32_t is_v2,
    int32_t num_players,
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
            ftt_temporal_heads,
            ftt_temporal_kv_heads,
            ftt_window,
            rope_base,
            oracle_layers,
            oracle_heads,
            oracle_temporal_heads,
            oracle_temporal_kv_heads,
            oracle_ffn_dim,
            rms_eps,
            eb_lambda_shrink,
            wait_pos_weight,
            is_v2_flag,
            num_players,
            has_ora_flag,
            num_params,
            param_names,
            param_data,
            param_shapes,
            param_ndims,
            param_lr_mults,
            param_wds
        );

        if (n_devs > 1 && !is_v2_flag) {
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
                    ftt_temporal_heads,
                    ftt_temporal_kv_heads,
                    ftt_window,
                    rope_base,
                    oracle_layers,
                    oracle_heads,
                    oracle_temporal_heads,
                    oracle_temporal_kv_heads,
                    oracle_ffn_dim,
                    rms_eps,
                    eb_lambda_shrink,
                    wait_pos_weight,
                    is_v2_flag,
                    num_players,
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
    } catch (const std::exception& e) {
        g_last_ffi_error = std::string("[janri_torch_create] ") + e.what();
        std::fprintf(stderr, "[janri_torch_create] exception: %s\n", e.what());
        return nullptr;
    } catch (...) {
        g_last_ffi_error = "[janri_torch_create] unknown C++ exception across FFI";
        return nullptr;
    }
}

void janri_torch_destroy(void* handle) {
    try {
        auto* eng = static_cast<TorchEngineImpl*>(handle);
        bool release_cuda_cache = false;
        torch::Device dev = torch::kCPU;
        if (eng != nullptr) {
            dev = eng->device;
            release_cuda_cache = dev.is_cuda() && (eng->ring_pool_max_slots > 0 || eng->is_v2);
            eng->ftt_clear_ring_pool();
            eng->reset_sl_cuda_graph();
            eng->reset_rl_cuda_graph();
            for (auto& rep : eng->replicas) {
                if (rep != nullptr) {
                    rep->ftt_clear_ring_pool();
                    rep->reset_sl_cuda_graph();
                    rep->reset_rl_cuda_graph();
                }
            }
            eng->replicas.clear();
        }
        delete eng;
#ifdef JANRI_HAS_CUDA_GRAPH
        if (release_cuda_cache) {
            c10::OptionalDeviceGuard dev_guard(dev);
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
#else
        (void)release_cuda_cache;
        (void)dev;
#endif
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[janri_torch_destroy] exception: %s\n", e.what());
    } catch (...) {
    }
}

void janri_torch_set_lr_mults(void* handle, const double* param_lr_mults, int32_t num_params) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    if (eng->is_train && static_cast<size_t>(num_params) == eng->master_params.size()) {
        eng->param_lr_mult.assign(param_lr_mults, param_lr_mults + num_params);
    }
    JANRI_FFI_CATCH_VOID("janri_torch_set_lr_mults")
}

void janri_torch_export_params(void* handle, float* const* out_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        const auto& src = eng->master_params[i].defined() ? eng->master_params[i] : eng->bf16_infer_params[i];
        auto cpu_t = src.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_ptrs[i], cpu_t.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
    }
    JANRI_FFI_CATCH_VOID("janri_torch_export_params")
}

void janri_torch_import_params(void* handle, const float* const* in_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto src = torch::from_blob(const_cast<float*>(in_ptrs[i]), {numels[i]}, torch::kFloat32);
        if (eng->master_params[i].defined()) {
            eng->master_params[i].view({numels[i]}).copy_(src.to(eng->device));
            if (!eng->bf16_infer_params.empty() && eng->bf16_infer_params[i].defined()) {
                eng->bf16_infer_params[i].copy_(eng->master_params[i].to(eng->compute_dtype));
            }
        } else if (!eng->bf16_infer_params.empty() && eng->bf16_infer_params[i].defined()) {
            eng->bf16_infer_params[i].view({numels[i]}).copy_(src.to(eng->device, eng->compute_dtype));
        }
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
    eng->broadcast_params_to_replicas();
    JANRI_FFI_CATCH_VOID("janri_torch_import_params")
}

void janri_torch_export_ema_params(void* handle, float* const* out_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    const auto& src_vec = eng->ema_params.empty() ? eng->master_params : eng->ema_params;
    for (size_t i = 0; i < src_vec.size(); ++i) {
        const auto& src = src_vec[i].defined() ? src_vec[i] : eng->bf16_infer_params[i];
        auto cpu_t = src.detach().to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_ptrs[i], cpu_t.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
    }
    JANRI_FFI_CATCH_VOID("janri_torch_export_ema_params")
}

void janri_torch_import_ema_params(void* handle, const float* const* in_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (eng->ema_params.empty()) {
        for (size_t i = 0; i < eng->master_params.size(); ++i) {
            auto src = torch::from_blob(const_cast<float*>(in_ptrs[i]), {numels[i]}, torch::kFloat32);
            if (eng->master_params[i].defined()) {
                eng->master_params[i].view({numels[i]}).copy_(src.to(eng->device));
                if (!eng->bf16_infer_params.empty() && eng->bf16_infer_params[i].defined()) {
                    eng->bf16_infer_params[i].copy_(eng->master_params[i].to(eng->compute_dtype));
                }
            } else if (!eng->bf16_infer_params.empty() && eng->bf16_infer_params[i].defined()) {
                eng->bf16_infer_params[i].view({numels[i]}).copy_(src.to(eng->device, eng->compute_dtype));
            }
        }
        if (eng->device.is_cuda()) {
            torch::cuda::synchronize(eng->device.index());
        }
        eng->broadcast_params_to_replicas();
        return;
    }
    for (size_t i = 0; i < eng->ema_params.size(); ++i) {
        auto src = torch::from_blob(const_cast<float*>(in_ptrs[i]), {numels[i]}, torch::kFloat32);
        eng->ema_params[i].view({numels[i]}).copy_(src.to(eng->device));
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
    JANRI_FFI_CATCH_VOID("janri_torch_import_ema_params")
}

void janri_torch_export_optim_state(
    void* handle,
    float* const* out_exp_avg,
    float* const* out_exp_avg_sq,
    int64_t* out_param_steps,
    const int64_t* numels
) {
    JANRI_FFI_TRY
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
        std::memcpy(out_exp_avg[i], m1.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
        if (eng->exp_avg_sq[i].defined()) {
            auto m2 = eng->exp_avg_sq[i].detach().to(torch::kCPU, torch::kFloat32).contiguous();
            std::memcpy(out_exp_avg_sq[i], m2.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
        } else {
            std::memset(out_exp_avg_sq[i], 0, static_cast<size_t>(numels[i]) * sizeof(float));
        }
        out_param_steps[i] = eng->param_step[i];
    }
    JANRI_FFI_CATCH_VOID("janri_torch_export_optim_state")
}

void janri_torch_import_optim_state(
    void* handle,
    const float* const* in_exp_avg,
    const float* const* in_exp_avg_sq,
    const int64_t* in_param_steps,
    const int64_t* numels
) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    if (!eng->is_train || eng->exp_avg.size() != eng->master_params.size()) {
        return;
    }
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto m1 = torch::from_blob(const_cast<float*>(in_exp_avg[i]), {numels[i]}, torch::kFloat32);
        eng->exp_avg[i].view({numels[i]}).copy_(m1.to(eng->device));
        if (eng->exp_avg_sq[i].defined()) {
            auto m2 = torch::from_blob(const_cast<float*>(in_exp_avg_sq[i]), {numels[i]}, torch::kFloat32);
            eng->exp_avg_sq[i].view({numels[i]}).copy_(m2.to(eng->device));
        }
        eng->param_step[i] = in_param_steps[i];
    }
    if (eng->device.is_cuda()) {
        torch::cuda::synchronize(eng->device.index());
    }
    JANRI_FFI_CATCH_VOID("janri_torch_import_optim_state")
}

void janri_torch_forward_table_values(
    void* handle,
    int64_t B,
    const float* table_obs,
    const float* cond6,
    float* out_table_v5
) {
    JANRI_FFI_TRY
    if (B <= 0) return;
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && eng->device.is_cuda());
    if (!eng->is_v2) {
        std::memset(out_table_v5, 0, static_cast<size_t>(B * kV2ValDim) * sizeof(float));
        return;
    }
    auto dev = eng->device;
    auto t_tbl = torch::from_blob(const_cast<float*>(table_obs), {B, 48}, torch::kFloat32).to(dev);
    auto t_c6 = torch::from_blob(const_cast<float*>(cond6), {B, kV2CondInDim}, torch::kFloat32).to(dev);
    auto critic_ec = eng->ftt_compute_critic_e_cond(t_c6);
    auto tv = eng->forward_table_value(t_tbl, critic_ec).to(torch::kCPU, torch::kFloat32).contiguous();
    std::memcpy(out_table_v5, tv.data_ptr<float>(), static_cast<size_t>(B * kV2ValDim) * sizeof(float));
    JANRI_FFI_CATCH_VOID("janri_torch_forward_table_values")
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
    JANRI_FFI_TRY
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
    std::vector<std::string> worker_errs(num_devs - 1);
    workers.reserve(num_devs - 1);
    for (size_t r = 0; r < eng->replicas.size(); ++r) {
        TorchEngineImpl* rep_ptr = eng->replicas[r].get();
        const auto [off, sub_b] = slices[r + 1];
        std::string* err_slot = &worker_errs[r];
        workers.emplace_back([=]() {
            try {
                forward_infer_slice_on_device(
                    rep_ptr, sub_b, off,
                    pub_sp, pub_gl, v2_sp_nullable, v2_gl_nullable,
                    events_u32_nullable, event_lens_nullable, table_obs_nullable,
                    delta_w, legal_masks, ora_sp_nullable, ora_gl_nullable,
                    out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
                    out_wait_probs, out_own_probs, out_table_v_dp, out_kyoku_delta_ev, out_ora_v_dp_nullable
                );
            } catch (const std::exception& e) {
                *err_slot = e.what();
            } catch (...) {
                *err_slot = "unknown worker exception";
            }
        });
    }

    std::string primary_err;
    try {
        forward_infer_slice_on_device(
            eng, slices[0].second, slices[0].first,
            pub_sp, pub_gl, v2_sp_nullable, v2_gl_nullable,
            events_u32_nullable, event_lens_nullable, table_obs_nullable,
            delta_w, legal_masks, ora_sp_nullable, ora_gl_nullable,
            out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
            out_wait_probs, out_own_probs, out_table_v_dp, out_kyoku_delta_ev, out_ora_v_dp_nullable
        );
    } catch (const std::exception& e) {
        primary_err = e.what();
    } catch (...) {
        primary_err = "unknown primary exception";
    }

    for (auto& th : workers) {
        th.join();
    }
    TORCH_CHECK(primary_err.empty(), primary_err);
    for (const auto& we : worker_errs) {
        TORCH_CHECK(we.empty(), we);
    }
    JANRI_FFI_CATCH_VOID("janri_torch_forward_infer")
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
    JANRI_FFI_TRY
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
    JANRI_FFI_CATCH_VOID("janri_torch_train_sl_step")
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
    JANRI_FFI_TRY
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
    JANRI_FFI_CATCH_VOID("janri_torch_train_mpo_step")
}

// Janri v1 KL-PPO online RL autograd step.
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
    const float* rank_w,
    const uint64_t* legal_masks,
    const int64_t* actions,
    const float* old_log_probs,
    const float* ref_log_probs,
    const float* advantages,
    const float* raw_advantages,
    const float* target_v_dp,
    const float* terminal_v_dp_nullable,
    const float* kyoku_net_delta_nullable,
    const float* kyoku_step_weights_nullable,
    const float* actor_active_mask,
    const float* kl_active_mask,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    float clip_eps,
    float beta_kl,
    float entropy_bonus_coef,
    float oracle_critic_weight,
    float base_lr,
    float max_grad_norm,
    float ema_decay,
    float* out_metrics9
) {
    JANRI_FFI_TRY
    (void)v2_sp_nullable;
    (void)v2_gl_nullable;
    (void)events_u32_nullable;
    (void)event_lens_nullable;
    (void)table_obs_nullable;
    (void)terminal_v_dp_nullable;
    (void)kyoku_net_delta_nullable;
    (void)kyoku_step_weights_nullable;
    (void)oracle_critic_weight;

    auto* eng = static_cast<TorchEngineImpl*>(handle);
    TORCH_CHECK(!eng->is_v2, "janri_torch_train_rl_step is for Janri v1; use janri_torch_v2_accum_seq_microbatch for Janri v2 FTT");
    eng->reset_sl_cuda_graph();
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);

    const bool has_ora = (ora_sp_nullable != nullptr && ora_gl_nullable != nullptr);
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
        const torch::Tensor& t_scalars4
    ) -> torch::Tensor {
        const int64_t total_B = t_sp.size(0);
        const int64_t n_chunks =
            (!large_vram_32g && total_B >= 768 && (total_B % 2 == 0)) ? 2 : 1;
        const int64_t sub_B = total_B / n_chunks;

        auto c_eps = t_scalars4.select(0, 0);
        auto b_kl = t_scalars4.select(0, 1);
        auto ent_coef = t_scalars4.select(0, 2);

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

            auto slice_opt = [&](const c10::optional<torch::Tensor>& opt) -> c10::optional<torch::Tensor> {
                if (!opt.has_value()) return c10::nullopt;
                return (n_chunks == 1) ? opt : c10::optional<torch::Tensor>(opt.value().slice(0, off, end));
            };
            auto s_osp = slice_opt(t_osp);
            auto s_ogl = slice_opt(t_ogl);

            auto fwd = eng->forward(
                s_sp, s_gl, s_dw, s_mask, s_osp, s_ogl,
                /*detach_adv_backbone=*/true, /*need_adv=*/true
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

            auto target_u = (s_rw * s_vdp).sum(-1);
            auto pred_u = (s_rw * fwd.v_dp_fp32).sum(-1);
            auto per_pub_v = (fwd.v_dp_fp32 - s_vdp).pow(2).mean(-1) + 0.5f * (pred_u - target_u).pow(2);
            auto pub_val_loss = (per_pub_v * v_weight).sum() / v_denom;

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
            auto aux_adv_loss = ((pred_a_taken - s_raw_adv).pow(2) * act_mask).sum() / active_denom;

            auto total_loss = pol_loss
                + b_kl * kl_loss
                + pub_val_loss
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
                zero_f32,
                pol_entropy,
                clip_frac.detach(),
                zero_f32,
                zero_f32
            });
        }
        return metrics_acc;
    };

    float host_scalars4[4] = {
        clip_eps,
        beta_kl,
        (entropy_bonus_coef > 0.0f) ? entropy_bonus_coef : 0.0f,
        0.0f
    };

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

    for (auto& p : eng->master_params) {
        if (p.grad().defined()) {
            p.mutable_grad().reset();
        }
    }
    auto packed = run_rl_fwd_loss_bwd(
        t_sp, t_gl, t_dw, t_rw, t_mask, t_act,
        t_old_lp, t_ref_lp, t_adv, t_raw_adv, t_vdp,
        t_active, t_kl_active, t_osp, t_ogl, t_scalars4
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
    JANRI_FFI_CATCH_VOID("janri_torch_train_rl_step")
}

// ============================================================================
// Janri v2 FTT Extern "C" FFI: GPU RingPool, Sequence Eval, Checkpointed
// Sequence Training Microbatch Accumulation, and Hybrid Muon + AdamW Step
// ============================================================================

void janri_torch_v2_pool_init(void* handle, int32_t max_slots) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    eng->ftt_ensure_ring_pool(max_slots);
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_init")
}

void janri_torch_v2_pool_clear(void* handle) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    eng->ftt_clear_ring_pool();
    for (auto& rep : eng->replicas) {
        if (rep != nullptr) {
            rep->ftt_clear_ring_pool();
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_clear")
}

void janri_torch_v2_pool_reset_slots(void* handle, const int32_t* slot_ids, int32_t num_slots) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    for (int32_t i = 0; i < num_slots; ++i) {
        const int32_t sid = slot_ids[i];
        if (sid >= 0 && sid < eng->ring_pool_max_slots) {
            eng->ring_pool_steps[static_cast<size_t>(sid)] = 0;
        }
        if (sid >= 0 && static_cast<size_t>(sid) < eng->ring_pool_ora_steps.size()) {
            eng->ring_pool_ora_steps[static_cast<size_t>(sid)] = 0;
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_reset_slots")
}

void janri_torch_v2_pool_clone_slots(
    void* handle,
    const int32_t* src_slots,
    const int32_t* dst_slots,
    int32_t num_pairs
) {
    JANRI_FFI_TRY
    if (num_pairs <= 0) return;
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);

    std::vector<int64_t> h_src(static_cast<size_t>(num_pairs));
    std::vector<int64_t> h_dst(static_cast<size_t>(num_pairs));
    int32_t max_sid = 0;
    std::vector<uint8_t> dst_seen(static_cast<size_t>(std::max<int32_t>(eng->ring_pool_max_slots, 1)), 0);
    for (int32_t i = 0; i < num_pairs; ++i) {
        const int32_t s = src_slots[i];
        const int32_t d = dst_slots[i];
        TORCH_CHECK(s >= 0 && s < eng->ring_pool_max_slots && d >= 0 && d < eng->ring_pool_max_slots, "clone_slots out of range");
        TORCH_CHECK(!dst_seen[static_cast<size_t>(d)], "clone_slots received duplicate dst_slot=", d);
        dst_seen[static_cast<size_t>(d)] = 1;
        h_src[static_cast<size_t>(i)] = s;
        h_dst[static_cast<size_t>(i)] = d;
        if (s > max_sid) max_sid = s;
        if (d > max_sid) max_sid = d;
        eng->ring_pool_steps[static_cast<size_t>(d)] = eng->ring_pool_steps[static_cast<size_t>(s)];
    }
    auto i64_cpu = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU);
    auto t_src = torch::from_blob(h_src.data(), {num_pairs}, i64_cpu).clone().to(eng->device);
    auto t_dst = torch::from_blob(h_dst.data(), {num_pairs}, i64_cpu).clone().to(eng->device);
    for (int l = 0; l < eng->num_layers; ++l) {
        const size_t ul = static_cast<size_t>(l);
        auto src_k = eng->ring_pool_k[ul].index_select(0, t_src);
        auto src_v = eng->ring_pool_v[ul].index_select(0, t_src);
        eng->ring_pool_k[ul].index_copy_(0, t_dst, src_k);
        eng->ring_pool_v[ul].index_copy_(0, t_dst, src_v);
    }
    if (eng->ring_pool_ora_max_slots > 0) {
        eng->ftt_ensure_ora_ring_pool(max_sid + 1);
        for (int32_t i = 0; i < num_pairs; ++i) {
            eng->ring_pool_ora_steps[static_cast<size_t>(dst_slots[i])] =
                eng->ring_pool_ora_steps[static_cast<size_t>(src_slots[i])];
        }
        for (int ol = 0; ol < eng->oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto src_ok = eng->ring_pool_ora_k[uol].index_select(0, t_src);
            auto src_ov = eng->ring_pool_ora_v[uol].index_select(0, t_src);
            eng->ring_pool_ora_k[uol].index_copy_(0, t_dst, src_ok);
            eng->ring_pool_ora_v[uol].index_copy_(0, t_dst, src_ov);
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_clone_slots")
}

void janri_torch_v2_pool_import_slot(
    void* handle,
    int32_t slot_id,
    int32_t total_steps,
    const float* in_k_f32,
    const float* in_v_f32,
    const float* in_ora_k_f32_nullable,
    const float* in_ora_v_f32_nullable
) {
    JANRI_FFI_TRY
    TORCH_CHECK(slot_id >= 0, "import_slot negative slot_id: ", slot_id);
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    eng->ftt_ensure_ring_pool(slot_id + 1);
    eng->ring_pool_steps[static_cast<size_t>(slot_id)] = total_steps;
    const bool has_in_ora = eng->has_oracle_critic
        && in_ora_k_f32_nullable != nullptr
        && in_ora_v_f32_nullable != nullptr;
    if (has_in_ora) {
        eng->ftt_ensure_ora_ring_pool(slot_id + 1);
        eng->ring_pool_ora_steps[static_cast<size_t>(slot_id)] = total_steps;
    } else if (static_cast<size_t>(slot_id) < eng->ring_pool_ora_steps.size()) {
        eng->ring_pool_ora_steps[static_cast<size_t>(slot_id)] = 0;
    }
    if (total_steps <= 0) {
        return;
    }
    const int64_t h_kv = eng->ftt_temporal_kv_heads;
    const int64_t w_cap = eng->ftt_window;
    const int64_t t_hd = eng->head_dim;
    const int64_t layer_numel = kV2Entities * h_kv * w_cap * t_hd;
    for (int l = 0; l < eng->num_layers; ++l) {
        const size_t ul = static_cast<size_t>(l);
        auto k_cpu = torch::from_blob(const_cast<float*>(in_k_f32 + l * layer_numel), {kV2Entities, h_kv, w_cap, t_hd}, torch::kFloat32);
        auto v_cpu = torch::from_blob(const_cast<float*>(in_v_f32 + l * layer_numel), {kV2Entities, h_kv, w_cap, t_hd}, torch::kFloat32);
        eng->ring_pool_k[ul].select(0, slot_id).copy_(k_cpu.to(eng->device, eng->compute_dtype));
        eng->ring_pool_v[ul].select(0, slot_id).copy_(v_cpu.to(eng->device, eng->compute_dtype));
    }
    if (has_in_ora) {
        const int64_t oh_kv = eng->oracle_temporal_kv_heads;
        const int64_t ohd = eng->oracle_dim / eng->oracle_heads;
        const int64_t ora_layer_numel = kV2Entities * oh_kv * w_cap * ohd;
        for (int ol = 0; ol < eng->oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto ok_cpu = torch::from_blob(const_cast<float*>(in_ora_k_f32_nullable + ol * ora_layer_numel), {kV2Entities, oh_kv, w_cap, ohd}, torch::kFloat32);
            auto ov_cpu = torch::from_blob(const_cast<float*>(in_ora_v_f32_nullable + ol * ora_layer_numel), {kV2Entities, oh_kv, w_cap, ohd}, torch::kFloat32);
            eng->ring_pool_ora_k[uol].select(0, slot_id).copy_(ok_cpu.to(eng->device, eng->compute_dtype));
            eng->ring_pool_ora_v[uol].select(0, slot_id).copy_(ov_cpu.to(eng->device, eng->compute_dtype));
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_import_slot")
}

int32_t janri_torch_v2_pool_export_slot(
    void* handle,
    int32_t slot_id,
    float* out_k_f32,
    float* out_v_f32,
    float* out_ora_k_f32_nullable,
    float* out_ora_v_f32_nullable
) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    TORCH_CHECK(slot_id >= 0 && slot_id < eng->ring_pool_max_slots, "export_slot out of range");
    const int32_t steps = eng->ring_pool_steps[static_cast<size_t>(slot_id)];
    const int64_t h_kv = eng->ftt_temporal_kv_heads;
    const int64_t w_cap = eng->ftt_window;
    const int64_t t_hd = eng->head_dim;
    const int64_t layer_numel = kV2Entities * h_kv * w_cap * t_hd;
    for (int l = 0; l < eng->num_layers; ++l) {
        const size_t ul = static_cast<size_t>(l);
        auto k_cpu = eng->ring_pool_k[ul].select(0, slot_id).to(torch::kCPU, torch::kFloat32).contiguous();
        auto v_cpu = eng->ring_pool_v[ul].select(0, slot_id).to(torch::kCPU, torch::kFloat32).contiguous();
        std::memcpy(out_k_f32 + l * layer_numel, k_cpu.data_ptr<float>(), static_cast<size_t>(layer_numel) * sizeof(float));
        std::memcpy(out_v_f32 + l * layer_numel, v_cpu.data_ptr<float>(), static_cast<size_t>(layer_numel) * sizeof(float));
    }
    if (eng->has_oracle_critic && eng->ring_pool_ora_max_slots > slot_id
        && out_ora_k_f32_nullable != nullptr && out_ora_v_f32_nullable != nullptr) {
        const int64_t oh_kv = eng->oracle_temporal_kv_heads;
        const int64_t ohd = eng->oracle_dim / eng->oracle_heads;
        const int64_t ora_layer_numel = kV2Entities * oh_kv * w_cap * ohd;
        for (int ol = 0; ol < eng->oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto ok_cpu = eng->ring_pool_ora_k[uol].select(0, slot_id).to(torch::kCPU, torch::kFloat32).contiguous();
            auto ov_cpu = eng->ring_pool_ora_v[uol].select(0, slot_id).to(torch::kCPU, torch::kFloat32).contiguous();
            std::memcpy(out_ora_k_f32_nullable + ol * ora_layer_numel, ok_cpu.data_ptr<float>(), static_cast<size_t>(ora_layer_numel) * sizeof(float));
            std::memcpy(out_ora_v_f32_nullable + ol * ora_layer_numel, ov_cpu.data_ptr<float>(), static_cast<size_t>(ora_layer_numel) * sizeof(float));
        }
    }
    return steps;
    JANRI_FFI_CATCH_RET("janri_torch_v2_pool_export_slot", -1)
}

void janri_torch_v2_pool_forward_batch(
    void* handle,
    int64_t B,
    const int32_t* slot_ids,
    int32_t commit,
    const int16_t* cells_i16,
    const float* cont_f32,
    const float* alphas_f32,
    const float* cond6_f32,
    const uint64_t* legal_masks_u64,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    float* out_logits684,
    float* out_log_probs684,
    float* out_probs684,
    float* out_v_dp5,
    float* out_wait102,
    float* out_own102,
    float* out_danger102,
    float* out_ending8,
    float* out_ora_v_base20_nullable,
    float* out_ora_q13680_nullable
) {
    JANRI_FFI_TRY
    if (B <= 0) return;
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && eng->device.is_cuda());
    auto dev = eng->device;

    int32_t max_sid = 0;
    for (int64_t b = 0; b < B; ++b) {
        const int32_t sid = slot_ids[b];
        TORCH_CHECK(sid >= 0, "v2_pool_forward_batch negative slot_id: ", sid);
        if (sid > max_sid) max_sid = sid;
    }
    if (commit != 0 && B > 1) {
        std::vector<uint8_t> seen(static_cast<size_t>(max_sid) + 1, 0);
        for (int64_t b = 0; b < B; ++b) {
            const size_t usid = static_cast<size_t>(slot_ids[b]);
            TORCH_CHECK(!seen[usid], "v2_pool_forward_batch(commit=true) received duplicate slot_id=", slot_ids[b]);
            seen[usid] = 1;
        }
    }
    eng->ftt_ensure_ring_pool(max_sid + 1);

    auto t_cells = torch::from_blob(const_cast<int16_t*>(cells_i16), {B, kV2Entities, kV2MaxSlots}, torch::kInt16).to(dev);
    auto t_cont  = torch::from_blob(const_cast<float*>(cont_f32), {B, kV2Entities, kV2ContDim}, torch::kFloat32).to(dev);
    auto t_alpha = torch::from_blob(const_cast<float*>(alphas_f32), {B}, torch::kFloat32).to(dev);
    auto t_c6    = torch::from_blob(const_cast<float*>(cond6_f32), {B, kV2CondInDim}, torch::kFloat32).to(dev);
    auto t_mask  = v2_masks_u64_to_bool(legal_masks_u64, B, dev);

    auto e_cond = eng->ftt_compute_e_cond(t_c6);
    auto critic_ec = eng->ftt_compute_critic_e_cond(t_c6);
    auto x0 = eng->ftt_embed_frames(t_cells, t_cont, t_alpha);
    auto x_top = eng->ftt_forward_ring_blocks(x0, e_cond, slot_ids, B, commit != 0);
    auto ro = eng->ftt_forward_readouts(x_top, e_cond, critic_ec, t_mask);

    auto wait_p   = torch::sigmoid(ro.wait_logits32 - eng->ln_wait_pos_weight).reshape({B, 102});
    auto own_p    = torch::sigmoid(ro.own_logits32).reshape({B, 102});
    auto danger_p = torch::sigmoid(ro.danger_logits32 - eng->ln_wait_pos_weight).reshape({B, 102});
    auto end_p    = torch::softmax(ro.ending_logits32, -1);

    const bool eval_ora = eng->has_oracle_critic
        && (ora_sp_nullable != nullptr)
        && (ora_gl_nullable != nullptr)
        && (out_ora_v_base20_nullable != nullptr)
        && (out_ora_q13680_nullable != nullptr);

    std::vector<torch::Tensor> pack_list;
    pack_list.reserve(eval_ora ? 10 : 8);
    pack_list.push_back(ro.logits32);
    pack_list.push_back(ro.log_probs32);
    pack_list.push_back(ro.probs32);
    pack_list.push_back(ro.pub_v_dp32);
    pack_list.push_back(wait_p);
    pack_list.push_back(own_p);
    pack_list.push_back(danger_p);
    pack_list.push_back(end_p);

    if (eval_ora) {
        auto t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable), {B, 72, 34}, torch::kFloat32).to(dev);
        auto t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable), {B, 72}, torch::kFloat32).to(dev);
        auto qo = eng->ftt_forward_q_oracle_ring(t_cells, t_cont, t_alpha, t_c6, t_osp, t_ogl, t_mask, slot_ids, B, commit != 0);
        pack_list.push_back(qo.v_base32.reshape({B, kV2PerActionQ}));
        pack_list.push_back(qo.q_all32.reshape({B, kNumV2Actions * kV2PerActionQ}));
    }
    if (commit != 0) {
        for (int64_t b = 0; b < B; ++b) {
            const size_t usid = static_cast<size_t>(slot_ids[b]);
            eng->ring_pool_steps[usid] += 1;
            if (eval_ora) {
                eng->ring_pool_ora_steps[usid] += 1;
            }
        }
    }

    auto cpu_pack = torch::cat(pack_list, /*dim=*/1).to(torch::kCPU, torch::kFloat32).contiguous();
    const float* base = cpu_pack.data_ptr<float>();
    const int64_t base_cols = 684 * 3 + kV2ValDim + 102 * 3 + 8; // 2371
    const int64_t ora_q_floats = kNumV2Actions * kV2PerActionQ;  // 13680
    const int64_t stride = eval_ora ? (base_cols + kV2PerActionQ + ora_q_floats) : base_cols;

    for (int64_t i = 0; i < B; ++i) {
        const float* r = base + i * stride;
        std::memcpy(out_logits684 + i * 684, r + 0, 684 * sizeof(float));
        std::memcpy(out_log_probs684 + i * 684, r + 684, 684 * sizeof(float));
        std::memcpy(out_probs684 + i * 684, r + 1368, 684 * sizeof(float));
        std::memcpy(out_v_dp5 + i * kV2ValDim, r + 2052, kV2ValDim * sizeof(float));
        std::memcpy(out_wait102 + i * 102, r + 2057, 102 * sizeof(float));
        std::memcpy(out_own102 + i * 102, r + 2159, 102 * sizeof(float));
        std::memcpy(out_danger102 + i * 102, r + 2261, 102 * sizeof(float));
        std::memcpy(out_ending8 + i * 8, r + 2363, 8 * sizeof(float));
        if (eval_ora) {
            std::memcpy(out_ora_v_base20_nullable + i * kV2PerActionQ, r + 2371, kV2PerActionQ * sizeof(float));
            std::memcpy(out_ora_q13680_nullable + i * ora_q_floats, r + 2391, ora_q_floats * sizeof(float));
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_forward_batch")
}

void janri_torch_v2_eval_sequences_no_grad(
    void* handle,
    int64_t B,
    int64_t T,
    const int16_t* cells_i16,
    const float* cont_f32,
    const float* alphas_f32,
    const float* cond6_f32,
    const float* reward_proj5_nullable,
    const uint64_t* legal_masks_u64,
    const int64_t* executed_actions,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    float* out_old_probs,
    float* out_exec_lp,
    float* out_entropies,
    float* out_v_base,
    float* out_q_exec,
    float* out_pub_v_dp,
    float* out_hero_q_adv684_nullable
) {
    JANRI_FFI_TRY
    if (B <= 0 || T <= 0) return;
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && eng->device.is_cuda());
    auto dev = eng->device;
    const int64_t BT = B * T;
    const int64_t D = eng->d_model;

    auto t_cells = torch::from_blob(const_cast<int16_t*>(cells_i16), {BT, kV2Entities, kV2MaxSlots}, torch::kInt16).to(dev);
    auto t_cont  = torch::from_blob(const_cast<float*>(cont_f32), {BT, kV2Entities, kV2ContDim}, torch::kFloat32).to(dev);
    auto t_alpha = torch::from_blob(const_cast<float*>(alphas_f32), {BT}, torch::kFloat32).to(dev);
    auto t_c6    = torch::from_blob(const_cast<float*>(cond6_f32), {B, kV2CondInDim}, torch::kFloat32).to(dev);
    auto t_mask  = v2_masks_u64_to_bool(legal_masks_u64, BT, dev);
    auto t_act   = torch::from_blob(const_cast<int64_t*>(executed_actions), {BT, 1}, torch::kInt64).to(dev).clamp(0, kNumV2Actions - 1);

    TorchEngineImpl::FttReadoutTensors ro;
    {
        auto e_cond = eng->ftt_compute_e_cond(t_c6);
        auto critic_ec = eng->ftt_compute_critic_e_cond(t_c6);
        auto x = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
        for (int l = 0; l < eng->num_layers; ++l) {
            x = eng->ftt_forward_block_seq(l, x, e_cond);
        }
        auto e_cond_bt = e_cond.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
        auto critic_ec_bt = critic_ec.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
        ro = eng->ftt_forward_readouts(x.reshape({BT, kV2Entities, D}), e_cond_bt, critic_ec_bt, t_mask);
        ro.h_final = torch::Tensor();
    }

    auto exec_lp = ro.log_probs32.gather(1, t_act); // [BT, 1]
    auto safe_lp = torch::where(t_mask, ro.log_probs32, torch::zeros_like(ro.log_probs32));
    auto ent = -(ro.probs32 * safe_lp).sum(-1, /*keepdim=*/true); // [BT, 1]

    const bool want_hero_q = (out_hero_q_adv684_nullable != nullptr) && (reward_proj5_nullable != nullptr);
    torch::Tensor v_base_bt;
    torch::Tensor q_exec_bt;
    torch::Tensor hero_q_bt;
    if (eng->has_oracle_critic && ora_sp_nullable != nullptr && ora_gl_nullable != nullptr) {
        auto t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable), {BT, 72, 34}, torch::kFloat32).to(dev);
        auto t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable), {BT, 72}, torch::kFloat32).to(dev);
        torch::Tensor proj5_bt15;
        if (want_hero_q) {
            auto p5_b = torch::from_blob(const_cast<float*>(reward_proj5_nullable), {B, kV2ValDim}, torch::kFloat32).to(dev);
            proj5_bt15 = p5_b.unsqueeze(1).expand({B, T, kV2ValDim}).reshape({BT, 1, kV2ValDim});
        }
        auto qo = eng->ftt_forward_q_oracle_seq_eval(
            B, T, t_cells, t_cont, t_alpha, t_c6, t_osp, t_ogl, t_mask, ro.probs32, t_act, proj5_bt15
        );
        v_base_bt = qo.v_pi32.reshape({BT, kV2PerActionQ});
        q_exec_bt = qo.q_taken32.reshape({BT, kV2PerActionQ});
        if (want_hero_q) {
            hero_q_bt = qo.hero_q_adv684;
        }
    } else {
        v_base_bt = torch::zeros({BT, kV2PerActionQ}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        q_exec_bt = v_base_bt;
        if (want_hero_q) {
            hero_q_bt = torch::zeros({BT, kNumV2Actions}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
        }
    }

    std::vector<torch::Tensor> parts = {ro.probs32, exec_lp, ent, v_base_bt, q_exec_bt, ro.pub_v_dp32};
    if (want_hero_q) {
        parts.push_back(hero_q_bt);
    }
    auto packed = torch::cat(parts, /*dim=*/1).to(torch::kCPU, torch::kFloat32).contiguous();
    const float* base = packed.data_ptr<float>();
    const int64_t base_stride = kNumV2Actions + 1 + 1 + kV2PerActionQ + kV2PerActionQ + kV2ValDim; // 731
    const int64_t stride = want_hero_q ? (base_stride + kNumV2Actions) : base_stride;
    for (int64_t i = 0; i < BT; ++i) {
        const float* r = base + i * stride;
        std::memcpy(out_old_probs + i * kNumV2Actions, r + 0, kNumV2Actions * sizeof(float));
        out_exec_lp[i] = r[684];
        out_entropies[i] = r[685];
        std::memcpy(out_v_base + i * kV2PerActionQ, r + 686, kV2PerActionQ * sizeof(float));
        std::memcpy(out_q_exec + i * kV2PerActionQ, r + 706, kV2PerActionQ * sizeof(float));
        std::memcpy(out_pub_v_dp + i * kV2ValDim, r + 726, kV2ValDim * sizeof(float));
        if (want_hero_q) {
            std::memcpy(out_hero_q_adv684_nullable + i * kNumV2Actions, r + base_stride, kNumV2Actions * sizeof(float));
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_eval_sequences_no_grad")
}

void janri_torch_v2_zero_grad(void* handle) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (auto& p : eng->master_params) {
        if (p.grad().defined()) {
            p.mutable_grad().reset();
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_zero_grad")
}

// Whole-kyoku sequence forward + loss + 4-mode (`JointSl / ActorOnly / CriticWithPubAux / CriticOnlyNoAux`)
// Reverse-Mode Per-Block Gradient Checkpointing backward accumulation with decoupled `b_tbl` and global denominators!
void janri_torch_v2_accum_seq_microbatch(
    void* handle,
    int64_t B,
    int64_t T,
    int64_t b_tbl,
    int32_t train_mode,
    int32_t use_checkpointing,
    const int16_t* cells_i16_nullable,
    const float* cont_f32_nullable,
    const float* alphas_f32_nullable,
    const float* cond6_f32_nullable,
    const float* table_obs_f32_nullable,
    const float* table_cond6_f32_nullable,
    const float* terminal_v5_f32_nullable,
    const uint64_t* legal_masks_u64_nullable,
    const int64_t* executed_actions_nullable,
    const float* valid_frame_mask_nullable,
    const float* actor_active_mask_nullable,
    const float* target_g20_nullable,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    const float* aux_wait_targets_nullable,
    const float* aux_own_targets_nullable,
    const float* aux_danger_targets_nullable,
    const int64_t* ending_targets_nullable,
    const float* target_policy_probs_nullable,
    const float* old_probs_nullable,
    const float* old_log_probs_nullable,
    const float* tilde_q_adv684_nullable,
    const float* tilde_residuals_nullable,
    const float* beh_corrs_nullable,
    float global_w_active,
    float global_n_valid_critic,
    float global_n_valid_pub_aux,
    float global_b_table,
    float reg_alpha,
    float q_loss_coef,
    float aux_loss_coef,
    float* out_metrics8
) {
    JANRI_FFI_TRY
    const bool has_seq = (B > 0 && T > 0);
    const bool has_tbl = (b_tbl > 0 && table_obs_f32_nullable != nullptr && table_cond6_f32_nullable != nullptr && terminal_v5_f32_nullable != nullptr);
    if (!has_seq && !has_tbl) {
        std::memset(out_metrics8, 0, 8 * sizeof(float));
        return;
    }

    auto* eng = static_cast<TorchEngineImpl*>(handle);
    TORCH_CHECK(eng->is_train && eng->is_v2, "janri_torch_v2_accum_seq_microbatch requires trainable Janri v2 FTT engine");
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && dev.is_cuda());

    const int64_t BT = has_seq ? (B * T) : 0;
    const int64_t D = eng->d_model;
    const int64_t OD = eng->oracle_dim;
    const int P = (eng->num_players == 3) ? 3 : 4;
    const bool ckpt = (use_checkpointing != 0);

    // 0: JointSl, 1: ActorOnly, 2: CriticWithPubAux, 3: CriticOnlyNoAux
    const bool train_actor = (train_mode == 0 || train_mode == 1);
    const bool train_critic = (train_mode != 1);
    const bool train_pub_aux = (train_mode == 0 || train_mode == 2);
    const bool run_actor_fwd = has_seq && (train_mode != 3);

    const float w_act_den = std::max(global_w_active, 1e-6f);
    const float n_val_critic_den = std::max(global_n_valid_critic, 1.0f);
    const float n_val_pub_aux_den = std::max(global_n_valid_pub_aux, 1.0f);
    const float b_tbl_den = std::max(global_b_table, 1.0f);

    auto zero_f32 = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));
    torch::Tensor pol_loss = zero_f32;
    torch::Tensor q_loss = zero_f32;
    torch::Tensor q_reg_loss = zero_f32;
    torch::Tensor pub_v_loss = zero_f32;
    torch::Tensor tbl_v_loss = zero_f32;
    torch::Tensor aux_loss = zero_f32;
    torch::Tensor pol_entropy = zero_f32;
    torch::Tensor clip_frac = zero_f32;
    torch::Tensor top1_acc = zero_f32;

    // Decoupled Scoreboard `TableValueHead` — full autograd through `ftt.critic_cond.fc1.weight` (NO NoGradGuard!)
    if (train_critic && has_tbl) {
        auto t_tbl = torch::from_blob(const_cast<float*>(table_obs_f32_nullable), {b_tbl, 48}, torch::kFloat32).to(dev);
        auto t_tbl_c6 = torch::from_blob(const_cast<float*>(table_cond6_f32_nullable), {b_tbl, kV2CondInDim}, torch::kFloat32).to(dev);
        auto t_term_v5 = torch::from_blob(const_cast<float*>(terminal_v5_f32_nullable), {b_tbl, kV2ValDim}, torch::kFloat32).to(dev);
        auto critic_ec_tbl = eng->ftt_compute_critic_e_cond(t_tbl_c6);
        auto pred_tbl_v5 = eng->forward_table_value(t_tbl, critic_ec_tbl);
        auto err_tbl = pred_tbl_v5 - t_term_v5;
        auto rank_sq = (err_tbl.slice(-1, 0, P) * eng->ftt_active_rank_mask.slice(-1, 0, P)).pow(2).sum(-1);
        auto score_sq = err_tbl.select(-1, 4).pow(2);
        tbl_v_loss = (0.5f * (rank_sq + 0.25f * score_sq)).sum() / b_tbl_den;
    }

    torch::Tensor t_cells;
    torch::Tensor t_cont;
    torch::Tensor t_alpha;
    torch::Tensor t_c6;
    torch::Tensor t_osp;
    torch::Tensor t_ogl;

    torch::Tensor e_cond_0;
    torch::Tensor x_0;
    torch::Tensor x_top;
    torch::Tensor e_cond_top;
    std::vector<torch::Tensor> block_inputs(static_cast<size_t>(eng->num_layers));

    torch::Tensor ora_e_cond_0;
    torch::Tensor z_0;
    torch::Tensor z_top;
    torch::Tensor ora_e_cond_top;
    std::vector<torch::Tensor> ora_block_inputs(static_cast<size_t>(eng->oracle_layers));
    bool ran_ora_fwd = false;

    if (has_seq) {
        t_cells = torch::from_blob(const_cast<int16_t*>(cells_i16_nullable), {BT, kV2Entities, kV2MaxSlots}, torch::kInt16).to(dev);
        t_cont  = torch::from_blob(const_cast<float*>(cont_f32_nullable), {BT, kV2Entities, kV2ContDim}, torch::kFloat32).to(dev);
        t_alpha = torch::from_blob(const_cast<float*>(alphas_f32_nullable), {BT}, torch::kFloat32).to(dev);
        t_c6    = torch::from_blob(const_cast<float*>(cond6_f32_nullable), {B, kV2CondInDim}, torch::kFloat32).to(dev);
        auto t_mask   = v2_masks_u64_to_bool(legal_masks_u64_nullable, BT, dev);
        auto t_act    = torch::from_blob(const_cast<int64_t*>(executed_actions_nullable), {BT, 1}, torch::kInt64).to(dev).clamp(0, kNumV2Actions - 1);
        auto t_valid  = torch::from_blob(const_cast<float*>(valid_frame_mask_nullable), {BT}, torch::kFloat32).to(dev);
        auto t_active = torch::from_blob(const_cast<float*>(actor_active_mask_nullable), {BT}, torch::kFloat32).to(dev) * t_valid;

        torch::Tensor t_g20;
        if (train_critic && target_g20_nullable != nullptr) {
            t_g20 = torch::from_blob(const_cast<float*>(target_g20_nullable), {BT, 4, kV2ValDim}, torch::kFloat32).to(dev);
        }

        TorchEngineImpl::FttReadoutTensors ro;
        if (run_actor_fwd) {
            torch::Tensor cur;
            if (!train_actor) {
                // `CriticWithPubAux` (`train_mode == 2`): run Actor 6-layer backbone strictly under `NoGradGuard`!
                torch::NoGradGuard ng;
                e_cond_0 = eng->ftt_compute_e_cond(t_c6);
                cur = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
                for (int l = 0; l < eng->num_layers; ++l) {
                    cur = eng->ftt_forward_block_seq(l, cur, e_cond_0);
                }
                x_top = cur.detach();
                e_cond_top = e_cond_0.detach();
            } else if (ckpt) {
                torch::Tensor ec_det;
                {
                    torch::NoGradGuard ng;
                    ec_det = eng->ftt_compute_e_cond(t_c6);
                    cur = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
                    for (int l = 0; l < eng->num_layers; ++l) {
                        block_inputs[static_cast<size_t>(l)] = cur;
                        cur = eng->ftt_forward_block_seq(l, cur, ec_det);
                    }
                }
                x_top = cur.detach().set_requires_grad(true);
                e_cond_top = ec_det.detach().set_requires_grad(true);
            } else {
                e_cond_0 = eng->ftt_compute_e_cond(t_c6);
                cur = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
                for (int l = 0; l < eng->num_layers; ++l) {
                    cur = eng->ftt_forward_block_seq(l, cur, e_cond_0);
                }
                x_top = cur;
                e_cond_top = e_cond_0;
            }

            auto e_cond_bt = e_cond_top.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            torch::Tensor critic_ec_bt;
            if (train_pub_aux) {
                // Always compute `critic_e_cond` OUTSIDE any `NoGradGuard` with full autograd!
                auto critic_ec_0 = eng->ftt_compute_critic_e_cond(t_c6);
                critic_ec_bt = critic_ec_0.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            }
            ro = eng->ftt_forward_readouts(x_top.reshape({BT, kV2Entities, D}), e_cond_bt, critic_ec_bt, t_mask, train_pub_aux);

            auto safe_lp = torch::where(t_mask, ro.log_probs32, torch::zeros_like(ro.log_probs32));
            auto ent_per_frame = -(ro.probs32.detach() * safe_lp.detach()).sum(-1);
            pol_entropy = (ent_per_frame * t_active).sum() / w_act_den;

            if (train_mode == 1) {
                // §5.2 Pearson chi^2 Public Trust-Region All-Action Doubly-Robust QRE-PG!
                TORCH_CHECK(
                    old_probs_nullable != nullptr
                        && old_log_probs_nullable != nullptr
                        && tilde_q_adv684_nullable != nullptr
                        && tilde_residuals_nullable != nullptr
                        && beh_corrs_nullable != nullptr,
                    "ActorOnly DR-VRPO microbatch requires old_probs, old_log_probs, tilde_q_adv684, tilde_residuals, and beh_corrs"
                );
                auto t_old_p = torch::from_blob(const_cast<float*>(old_probs_nullable), {BT, kNumV2Actions}, torch::kFloat32).to(dev);
                auto t_old_lp = torch::from_blob(const_cast<float*>(old_log_probs_nullable), {BT}, torch::kFloat32).to(dev);
                auto t_tilde_q = torch::from_blob(const_cast<float*>(tilde_q_adv684_nullable), {BT, kNumV2Actions}, torch::kFloat32).to(dev);
                auto t_tilde_res = torch::from_blob(const_cast<float*>(tilde_residuals_nullable), {BT}, torch::kFloat32).to(dev);
                auto t_beh_corr = torch::from_blob(const_cast<float*>(beh_corrs_nullable), {BT}, torch::kFloat32).to(dev);

                auto diff_p = torch::where(t_mask, ro.probs32 - t_old_p, torch::zeros_like(ro.probs32));
                auto denom_p = t_old_p.clamp_min(1e-8f);
                auto chi2_vec = (diff_p.pow(2) / denom_p).sum(-1); // 100% public obs o_t only!
                auto g_tr_bool = (chi2_vec <= 0.015f);
                auto g_tr = g_tr_bool.to(torch::kFloat32);

                auto dense_q = -(ro.probs32 * t_tilde_q).sum(-1);
                auto new_lp = ro.log_probs32.gather(1, t_act).squeeze(1);
                auto log_ratio = torch::clamp(new_lp - t_old_lp, -20.0f, 8.0f);
                auto ratio = torch::exp(log_ratio);
                auto res_term = -ratio * t_beh_corr * t_tilde_res;

                auto legal_cnt = t_mask.to(torch::kFloat32).sum(-1).clamp_min(1.0f);
                auto kl_unif_t = (ro.probs32 * safe_lp).sum(-1) + torch::log(legal_cnt);
                auto in_loss = dense_q + res_term + reg_alpha * kl_unif_t;

                auto ce_old = -(torch::where(t_mask, t_old_p * safe_lp, torch::zeros_like(ro.probs32))).sum(-1);
                auto out_loss = 0.25f * ce_old;

                auto frame_loss = torch::where(g_tr_bool, in_loss, out_loss);
                pol_loss = (frame_loss * t_active).sum() / w_act_den;
                clip_frac = ((1.0f - g_tr.detach()) * t_active).sum() / w_act_den;

                auto neg_inf = torch::full_like(t_old_p, -1e9f);
                auto o_top1 = torch::where(t_mask, t_old_p, neg_inf).argmax(-1);
                auto s_top1 = torch::where(t_mask, ro.log_probs32.detach(), neg_inf).argmax(-1);
                top1_acc = ((s_top1 == o_top1).to(torch::kFloat32) * t_active).sum() / w_act_den;
            } else if (target_policy_probs_nullable != nullptr) {
                auto t_tp = torch::from_blob(const_cast<float*>(target_policy_probs_nullable), {BT, kNumV2Actions}, torch::kFloat32).to(dev);
                if (train_actor) {
                    auto ce_per_frame = -(t_tp * safe_lp).sum(-1);
                    pol_loss = (ce_per_frame * t_active).sum() / w_act_den;
                }
                auto neg_inf = torch::full_like(t_tp, -1e9f);
                auto t_top1 = torch::where(t_mask, t_tp, neg_inf).argmax(-1);
                auto s_top1 = torch::where(t_mask, ro.log_probs32.detach(), neg_inf).argmax(-1);
                top1_acc = ((s_top1 == t_top1).to(torch::kFloat32) * t_active).sum() / w_act_den;
            } else {
                if (train_actor) {
                    auto ce_per_frame = -safe_lp.gather(1, t_act).squeeze(1);
                    pol_loss = (ce_per_frame * t_active).sum() / w_act_den;
                }
                auto neg_inf = torch::full_like(ro.log_probs32, -1e9f);
                auto s_top1 = torch::where(t_mask, ro.log_probs32.detach(), neg_inf).argmax(-1);
                top1_acc = ((s_top1 == t_act.squeeze(1)).to(torch::kFloat32) * t_active).sum() / w_act_den;
            }

            if (train_pub_aux && t_g20.defined()) {
                // Hero rank [0..P] + ALL active seats [0..P] centered score col [4] (full t_valid == 1.0!)
                auto err_rank0 = ro.pub_v_dp32.slice(-1, 0, P) - t_g20.select(1, 0).slice(-1, 0, P);
                auto err_score_all = ro.pub_s_centered4.slice(-1, 0, P) - t_g20.slice(1, 0, P).select(2, 4);
                auto pv_frame = 0.5f * (err_rank0.pow(2).sum(-1) + (0.25f / static_cast<float>(P)) * err_score_all.pow(2).sum(-1));
                pub_v_loss = (pv_frame * t_valid).sum() / n_val_pub_aux_den;
            }
            if (train_pub_aux
                && aux_wait_targets_nullable != nullptr
                && aux_own_targets_nullable != nullptr
                && aux_danger_targets_nullable != nullptr
                && ending_targets_nullable != nullptr) {
                auto t_wait   = torch::from_blob(const_cast<float*>(aux_wait_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
                auto t_own    = torch::from_blob(const_cast<float*>(aux_own_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
                auto t_danger = torch::from_blob(const_cast<float*>(aux_danger_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
                auto t_end_b  = torch::from_blob(const_cast<int64_t*>(ending_targets_nullable), {B, 1}, torch::kInt64).to(dev).clamp(0, kV2EndingClasses - 1);
                auto t_end_bt = t_end_b.expand({B, T}).reshape({BT});

                const float aux_tile_denom = n_val_pub_aux_den * eng->ftt_aux_active_elems;
                auto v_mask3 = t_valid.view({BT, 1, 1}) * eng->ftt_aux_valid_mask;
                auto wait_bce = (F::binary_cross_entropy_with_logits(
                    ro.wait_logits32, t_wait,
                    F::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(eng->wait_pw_tensor).reduction(torch::kNone)
                ) * v_mask3).sum() / aux_tile_denom;
                auto own_bce = (F::binary_cross_entropy_with_logits(
                    ro.own_logits32, t_own,
                    F::BinaryCrossEntropyWithLogitsFuncOptions().reduction(torch::kNone)
                ) * v_mask3).sum() / aux_tile_denom;
                auto danger_bce = (F::binary_cross_entropy_with_logits(
                    ro.danger_logits32, t_danger,
                    F::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(eng->wait_pw_tensor).reduction(torch::kNone)
                ) * v_mask3).sum() / aux_tile_denom;
                auto end_ce = (F::cross_entropy(
                    ro.ending_logits32, t_end_bt,
                    F::CrossEntropyFuncOptions().reduction(torch::kNone)
                ) * t_valid).sum() / n_val_pub_aux_den;
                aux_loss = wait_bce + 0.5f * own_bce + 0.5f * danger_bce + 0.25f * end_ce;
            }
        }

        // Independent 6-layer Whole-Table `Q_oracle` Forward + Per-Block Checkpointing + Unified w_score=0.25 L2!
        if (train_critic
            && eng->has_oracle_critic
            && ora_sp_nullable != nullptr
            && ora_gl_nullable != nullptr
            && t_g20.defined()) {
            t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable), {BT, 72, 34}, torch::kFloat32).to(dev);
            t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable), {BT, 72}, torch::kFloat32).to(dev);

            if (ckpt) {
                torch::Tensor oec_det;
                torch::Tensor z_cur;
                {
                    torch::NoGradGuard ng;
                    oec_det = eng->ftt_compute_ora_e_cond(t_c6);
                    z_cur = eng->ftt_embed_q_oracle_frames(t_cells, t_cont, t_alpha, t_osp, t_ogl).view({B, T, kV2Entities, OD});
                    for (int ol = 0; ol < eng->oracle_layers; ++ol) {
                        ora_block_inputs[static_cast<size_t>(ol)] = z_cur;
                        z_cur = eng->ftt_forward_q_oracle_block_seq(ol, z_cur, oec_det);
                    }
                }
                z_top = z_cur.detach().set_requires_grad(true);
                ora_e_cond_top = oec_det.detach().set_requires_grad(true);
            } else {
                ora_e_cond_0 = eng->ftt_compute_ora_e_cond(t_c6);
                auto z_cur = eng->ftt_embed_q_oracle_frames(t_cells, t_cont, t_alpha, t_osp, t_ogl).view({B, T, kV2Entities, OD});
                for (int ol = 0; ol < eng->oracle_layers; ++ol) {
                    z_cur = eng->ftt_forward_q_oracle_block_seq(ol, z_cur, ora_e_cond_0);
                }
                z_top = z_cur;
                ora_e_cond_top = ora_e_cond_0;
            }

            auto ora_ec_bt = ora_e_cond_top.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            auto qo = eng->ftt_readout_q_oracle_taken(
                z_top.reshape({BT, kV2Entities, OD}),
                ora_ec_bt,
                t_mask,
                t_act,
                P,
                /*need_a_l2=*/true
            );

            const float inv_2p = 0.5f / static_cast<float>(P);
            auto q_err = qo.q_taken32 - t_g20;
            auto v_err = qo.v_base32 - t_g20;
            auto q_mse_frame = inv_2p * (
                q_err.slice(1, 0, P).slice(2, 0, P).pow(2).sum({-2, -1})
                + 0.25f * q_err.slice(1, 0, P).select(2, 4).pow(2).sum(-1)
            );
            auto v_mse_frame = inv_2p * (
                v_err.slice(1, 0, P).slice(2, 0, P).pow(2).sum({-2, -1})
                + 0.25f * v_err.slice(1, 0, P).select(2, 4).pow(2).sum(-1)
            );

            auto forced_single_mask = t_valid * (qo.legal_cnt_raw == 1.0f).to(torch::kFloat32);
            q_loss = (q_mse_frame * t_active).sum() / w_act_den;
            auto passive_v_mse = (v_mse_frame * forced_single_mask).sum() / n_val_critic_den;
            auto a_l2_anchor = (qo.a_l2_frame32 * t_valid).sum() / n_val_critic_den;
            q_reg_loss = q_loss + 0.25f * passive_v_mse + 1e-4f * a_l2_anchor;
            ran_ora_fwd = true;
        }
    }

    auto total_loss = pol_loss + q_loss_coef * q_reg_loss + pub_v_loss + tbl_v_loss + aux_loss_coef * aux_loss;
    if (total_loss.requires_grad()) {
        total_loss.backward();
    }

    if (ran_ora_fwd && ckpt && (z_top.grad().defined() || ora_e_cond_top.grad().defined())) {
        torch::Tensor grad_z = z_top.grad().defined()
            ? z_top.grad().detach()
            : torch::zeros_like(z_top);
        torch::Tensor grad_oec = ora_e_cond_top.grad().defined()
            ? ora_e_cond_top.grad().detach()
            : torch::zeros_like(ora_e_cond_top);
        z_top = torch::Tensor();
        ora_e_cond_top = torch::Tensor();
        torch::Tensor oec_base;
        {
            torch::NoGradGuard ng;
            oec_base = eng->ftt_compute_ora_e_cond(t_c6);
        }
        for (int ol = eng->oracle_layers - 1; ol >= 0; --ol) {
            auto z_in = std::move(ora_block_inputs[static_cast<size_t>(ol)]).detach().set_requires_grad(true);
            auto oec_in = oec_base.detach().set_requires_grad(true);
            auto z_out = eng->ftt_forward_q_oracle_block_seq(ol, z_in, oec_in);
            z_out.backward(grad_z);
            grad_z = z_in.grad().detach();
            if (oec_in.grad().defined()) {
                grad_oec.add_(oec_in.grad());
            }
        }
        ora_e_cond_0 = eng->ftt_compute_ora_e_cond(t_c6);
        z_0 = eng->ftt_embed_q_oracle_frames(t_cells, t_cont, t_alpha, t_osp, t_ogl).view({B, T, kV2Entities, OD});
        torch::autograd::backward({z_0, ora_e_cond_0}, {grad_z, grad_oec});
        z_0 = torch::Tensor();
        ora_e_cond_0 = torch::Tensor();
    }

    if (train_actor && ckpt && has_seq && (x_top.grad().defined() || e_cond_top.grad().defined())) {
        torch::Tensor grad_x = x_top.grad().defined()
            ? x_top.grad().detach()
            : torch::zeros_like(x_top);
        torch::Tensor grad_ec = e_cond_top.grad().defined()
            ? e_cond_top.grad().detach()
            : torch::zeros_like(e_cond_top);
        x_top = torch::Tensor();
        e_cond_top = torch::Tensor();
        torch::Tensor ec_base;
        {
            torch::NoGradGuard ng;
            ec_base = eng->ftt_compute_e_cond(t_c6);
        }
        for (int l = eng->num_layers - 1; l >= 0; --l) {
            auto x_in = std::move(block_inputs[static_cast<size_t>(l)]).detach().set_requires_grad(true);
            auto ec_in = ec_base.detach().set_requires_grad(true);
            auto x_out = eng->ftt_forward_block_seq(l, x_in, ec_in);
            x_out.backward(grad_x);
            grad_x = x_in.grad().detach();
            if (ec_in.grad().defined()) {
                grad_ec.add_(ec_in.grad());
            }
        }
        e_cond_0 = eng->ftt_compute_e_cond(t_c6);
        x_0 = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
        torch::autograd::backward({x_0, e_cond_0}, {grad_x, grad_ec});
        x_0 = torch::Tensor();
        e_cond_0 = torch::Tensor();
    }

    auto m8 = torch::stack({
        pol_loss.detach(),
        q_loss.detach(),
        pub_v_loss.detach(),
        tbl_v_loss.detach(),
        aux_loss.detach(),
        pol_entropy.detach(),
        clip_frac.detach(),
        top1_acc.detach()
    }).to(torch::kCPU);
    std::memcpy(out_metrics8, m8.data_ptr<float>(), 8 * sizeof(float));
    JANRI_FFI_CATCH_VOID("janri_torch_v2_accum_seq_microbatch")
}

void janri_torch_v2_step_muon_adamw(
    void* handle,
    float muon_lr,
    float muon_critic_lr,
    float muon_momentum,
    float adamw_actor_lr,
    float adamw_critic_lr,
    float actor_wd,
    float critic_wd,
    float max_grad_norm,
    float* out_grad_norms2
) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    eng->step_v2_muon_adamw(
        muon_lr,
        muon_critic_lr,
        muon_momentum,
        adamw_actor_lr,
        adamw_critic_lr,
        actor_wd,
        critic_wd,
        max_grad_norm,
        out_grad_norms2
    );
    JANRI_FFI_CATCH_VOID("janri_torch_v2_step_muon_adamw")
}

void janri_torch_v2_update_ema(void* handle, float decay, int32_t include_actor) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    eng->update_v2_ema(decay, include_actor != 0);
    JANRI_FFI_CATCH_VOID("janri_torch_v2_update_ema")
}

void janri_torch_v2_export_grads(void* handle, float* const* out_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        const auto& g = eng->master_params[i].grad();
        if (g.defined()) {
            auto cpu_g = g.detach().to(torch::kCPU, torch::kFloat32).contiguous();
            std::memcpy(out_ptrs[i], cpu_g.data_ptr<float>(), static_cast<size_t>(numels[i]) * sizeof(float));
        } else {
            std::memset(out_ptrs[i], 0, static_cast<size_t>(numels[i]) * sizeof(float));
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_export_grads")
}

void janri_torch_v2_import_grads(void* handle, const float* const* in_ptrs, const int64_t* numels) {
    JANRI_FFI_TRY
    torch::NoGradGuard no_grad;
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    c10::OptionalDeviceGuard dev_guard(eng->device);
    for (size_t i = 0; i < eng->master_params.size(); ++i) {
        auto& p = eng->master_params[i];
        TORCH_CHECK(p.numel() == numels[i], "janri_torch_v2_import_grads numel mismatch at index ", i);
        auto g_cpu = torch::from_blob(const_cast<float*>(in_ptrs[i]), p.sizes(), torch::kFloat32);
        p.mutable_grad() = g_cpu.to(eng->device, torch::kFloat32).clone();
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_import_grads")
}

void janri_torch_v2_eval_seq_sl_no_grad(
    void* handle,
    int64_t B,
    int64_t T,
    int64_t b_tbl,
    const int16_t* cells_i16_nullable,
    const float* cont_f32_nullable,
    const float* alphas_f32_nullable,
    const float* cond6_f32_nullable,
    const float* table_obs_f32_nullable,
    const float* table_cond6_f32_nullable,
    const float* terminal_v5_f32_nullable,
    const uint64_t* legal_masks_u64_nullable,
    const int64_t* executed_actions_nullable,
    const float* valid_frame_mask_nullable,
    const float* actor_active_mask_nullable,
    const float* target_g20_nullable,
    const float* ora_sp_nullable,
    const float* ora_gl_nullable,
    const float* aux_wait_targets_nullable,
    const float* aux_own_targets_nullable,
    const float* aux_danger_targets_nullable,
    const int64_t* ending_targets_nullable,
    const float* target_policy_probs_nullable,
    float global_w_active,
    float global_n_valid,
    float global_b_table,
    int32_t use_ema,
    float* out_metrics8
) {
    JANRI_FFI_TRY
    const bool has_seq = (B > 0 && T > 0);
    const bool has_tbl = (b_tbl > 0 && table_obs_f32_nullable != nullptr && table_cond6_f32_nullable != nullptr && terminal_v5_f32_nullable != nullptr);
    if (!has_seq && !has_tbl) {
        std::memset(out_metrics8, 0, 8 * sizeof(float));
        return;
    }
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    TORCH_CHECK(eng->is_v2, "janri_torch_v2_eval_seq_sl_no_grad requires Janri v2 FTT engine");
    torch::NoGradGuard no_grad;
    auto dev = eng->device;
    c10::OptionalDeviceGuard dev_guard(dev);
    ScopedExactFp32Guard fp32_guard(eng->compute_dtype == torch::kFloat32 && dev.is_cuda());

    struct EmaParamSwapGuard {
        TorchEngineImpl* e;
        bool swapped;
        EmaParamSwapGuard(TorchEngineImpl* ptr, bool do_swap) : e(ptr), swapped(false) {
            if (do_swap && !e->ema_params.empty() && e->ema_params.size() == e->master_params.size()) {
                std::swap(e->master_params, e->ema_params);
                e->bind_handles();
                swapped = true;
            }
        }
        ~EmaParamSwapGuard() {
            if (swapped) {
                std::swap(e->master_params, e->ema_params);
                e->bind_handles();
            }
        }
    } swap_guard(eng, use_ema != 0);

    const int P = (eng->num_players == 3) ? 3 : 4;
    const float w_act_den = std::max(global_w_active, 1e-6f);
    const float n_val_den = std::max(global_n_valid, 1.0f);
    const float b_tbl_den = std::max(global_b_table, 1.0f);
    auto zero_f32 = torch::zeros({}, torch::TensorOptions().dtype(torch::kFloat32).device(dev));

    torch::Tensor pol_loss = zero_f32;
    torch::Tensor q_loss = zero_f32;
    torch::Tensor pub_v_loss = zero_f32;
    torch::Tensor tbl_v_loss = zero_f32;
    torch::Tensor aux_loss = zero_f32;
    torch::Tensor pol_entropy = zero_f32;
    torch::Tensor top1_acc = zero_f32;

    if (has_tbl) {
        auto t_tbl    = torch::from_blob(const_cast<float*>(table_obs_f32_nullable), {b_tbl, 48}, torch::kFloat32).to(dev);
        auto t_tbl_c6 = torch::from_blob(const_cast<float*>(table_cond6_f32_nullable), {b_tbl, kV2CondInDim}, torch::kFloat32).to(dev);
        auto t_term_v5 = torch::from_blob(const_cast<float*>(terminal_v5_f32_nullable), {b_tbl, kV2ValDim}, torch::kFloat32).to(dev);
        auto critic_ec_tbl = eng->ftt_compute_critic_e_cond(t_tbl_c6);
        auto pred_tbl_v5 = eng->forward_table_value(t_tbl, critic_ec_tbl);
        auto err_tbl = pred_tbl_v5 - t_term_v5;
        auto rank_sq = (err_tbl.slice(-1, 0, P) * eng->ftt_active_rank_mask.slice(-1, 0, P)).pow(2).sum(-1);
        auto score_sq = err_tbl.select(-1, 4).pow(2);
        tbl_v_loss = (0.5f * (rank_sq + 0.25f * score_sq)).sum() / b_tbl_den;
    }

    if (has_seq) {
        const int64_t BT = B * T;
        const int64_t D = eng->d_model;
        auto t_cells  = torch::from_blob(const_cast<int16_t*>(cells_i16_nullable), {BT, kV2Entities, kV2MaxSlots}, torch::kInt16).to(dev);
        auto t_cont   = torch::from_blob(const_cast<float*>(cont_f32_nullable), {BT, kV2Entities, kV2ContDim}, torch::kFloat32).to(dev);
        auto t_alpha  = torch::from_blob(const_cast<float*>(alphas_f32_nullable), {BT}, torch::kFloat32).to(dev);
        auto t_c6     = torch::from_blob(const_cast<float*>(cond6_f32_nullable), {B, kV2CondInDim}, torch::kFloat32).to(dev);
        auto t_mask   = v2_masks_u64_to_bool(legal_masks_u64_nullable, BT, dev);
        auto t_act    = torch::from_blob(const_cast<int64_t*>(executed_actions_nullable), {BT, 1}, torch::kInt64).to(dev).clamp(0, kNumV2Actions - 1);
        auto t_valid  = torch::from_blob(const_cast<float*>(valid_frame_mask_nullable), {BT}, torch::kFloat32).to(dev);
        auto t_active = torch::from_blob(const_cast<float*>(actor_active_mask_nullable), {BT}, torch::kFloat32).to(dev) * t_valid;

        TorchEngineImpl::FttReadoutTensors ro;
        {
            auto e_cond_0 = eng->ftt_compute_e_cond(t_c6);
            auto critic_ec_0 = eng->ftt_compute_critic_e_cond(t_c6);
            auto cur = eng->ftt_embed_frames(t_cells, t_cont, t_alpha).view({B, T, kV2Entities, D});
            for (int l = 0; l < eng->num_layers; ++l) {
                cur = eng->ftt_forward_block_seq(l, cur, e_cond_0);
            }
            auto e_cond_bt = e_cond_0.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            auto critic_ec_bt = critic_ec_0.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            ro = eng->ftt_forward_readouts(cur.reshape({BT, kV2Entities, D}), e_cond_bt, critic_ec_bt, t_mask);
            ro.h_final = torch::Tensor();
        }

        auto safe_lp = torch::where(t_mask, ro.log_probs32, torch::zeros_like(ro.log_probs32));
        auto ent_per_frame = -(ro.probs32 * safe_lp).sum(-1);
        pol_entropy = (ent_per_frame * t_active).sum() / w_act_den;

        if (target_policy_probs_nullable != nullptr) {
            auto t_tp = torch::from_blob(const_cast<float*>(target_policy_probs_nullable), {BT, kNumV2Actions}, torch::kFloat32).to(dev);
            auto ce_per_frame = -(t_tp * safe_lp).sum(-1);
            pol_loss = (ce_per_frame * t_active).sum() / w_act_den;
            auto neg_inf = torch::full_like(t_tp, -1e9f);
            auto t_top1 = torch::where(t_mask, t_tp, neg_inf).argmax(-1);
            auto s_top1 = torch::where(t_mask, ro.log_probs32, neg_inf).argmax(-1);
            top1_acc = ((s_top1 == t_top1).to(torch::kFloat32) * t_active).sum() / w_act_den;
        } else {
            auto ce_per_frame = -safe_lp.gather(1, t_act).squeeze(1);
            pol_loss = (ce_per_frame * t_active).sum() / w_act_den;
            auto neg_inf = torch::full_like(ro.log_probs32, -1e9f);
            auto s_top1 = torch::where(t_mask, ro.log_probs32, neg_inf).argmax(-1);
            top1_acc = ((s_top1 == t_act.squeeze(1)).to(torch::kFloat32) * t_active).sum() / w_act_den;
        }

        if (target_g20_nullable != nullptr) {
            auto t_g20 = torch::from_blob(const_cast<float*>(target_g20_nullable), {BT, 4, kV2ValDim}, torch::kFloat32).to(dev);
            auto err_rank0 = ro.pub_v_dp32.slice(-1, 0, P) - t_g20.select(1, 0).slice(-1, 0, P);
            auto err_score_all = ro.pub_s_centered4.slice(-1, 0, P) - t_g20.slice(1, 0, P).select(2, 4);
            auto pv_frame = 0.5f * (err_rank0.pow(2).sum(-1) + (0.25f / static_cast<float>(P)) * err_score_all.pow(2).sum(-1));
            pub_v_loss = (pv_frame * t_valid).sum() / n_val_den;

            if (eng->has_oracle_critic && ora_sp_nullable != nullptr && ora_gl_nullable != nullptr) {
                auto t_osp = torch::from_blob(const_cast<float*>(ora_sp_nullable), {BT, 72, 34}, torch::kFloat32).to(dev);
                auto t_ogl = torch::from_blob(const_cast<float*>(ora_gl_nullable), {BT, 72}, torch::kFloat32).to(dev);
                auto qo = eng->ftt_forward_q_oracle_seq_taken(
                    B, T, t_cells, t_cont, t_alpha, t_c6, t_osp, t_ogl, t_mask, t_act, P
                );
                const float inv_2p = 0.5f / static_cast<float>(P);
                auto q_err = qo.q_taken32 - t_g20;
                auto q_mse = inv_2p * (
                    q_err.slice(1, 0, P).slice(2, 0, P).pow(2).sum({-2, -1})
                    + 0.25f * q_err.slice(1, 0, P).select(2, 4).pow(2).sum(-1)
                );
                q_loss = (q_mse * t_active).sum() / w_act_den;
            }
        }

        if (aux_wait_targets_nullable != nullptr
            && aux_own_targets_nullable != nullptr
            && aux_danger_targets_nullable != nullptr
            && ending_targets_nullable != nullptr) {
            auto t_wait   = torch::from_blob(const_cast<float*>(aux_wait_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
            auto t_own    = torch::from_blob(const_cast<float*>(aux_own_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
            auto t_danger = torch::from_blob(const_cast<float*>(aux_danger_targets_nullable), {BT, 3, 34}, torch::kFloat32).to(dev);
            auto t_end_b  = torch::from_blob(const_cast<int64_t*>(ending_targets_nullable), {B, 1}, torch::kInt64).to(dev).clamp(0, kV2EndingClasses - 1);
            auto t_end_bt = t_end_b.expand({B, T}).reshape({BT});

            const float aux_tile_denom = n_val_den * eng->ftt_aux_active_elems;
            auto v_mask3 = t_valid.view({BT, 1, 1}) * eng->ftt_aux_valid_mask;
            auto wait_bce = (F::binary_cross_entropy_with_logits(
                ro.wait_logits32, t_wait,
                F::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(eng->wait_pw_tensor).reduction(torch::kNone)
            ) * v_mask3).sum() / aux_tile_denom;
            auto own_bce = (F::binary_cross_entropy_with_logits(
                ro.own_logits32, t_own,
                F::BinaryCrossEntropyWithLogitsFuncOptions().reduction(torch::kNone)
            ) * v_mask3).sum() / aux_tile_denom;
            auto danger_bce = (F::binary_cross_entropy_with_logits(
                ro.danger_logits32, t_danger,
                F::BinaryCrossEntropyWithLogitsFuncOptions().pos_weight(eng->wait_pw_tensor).reduction(torch::kNone)
            ) * v_mask3).sum() / aux_tile_denom;
            auto end_ce = (F::cross_entropy(
                ro.ending_logits32, t_end_bt,
                F::CrossEntropyFuncOptions().reduction(torch::kNone)
            ) * t_valid).sum() / n_val_den;
            aux_loss = wait_bce + 0.5f * own_bce + 0.5f * danger_bce + 0.25f * end_ce;
        }
    }

    auto m8 = torch::stack({
        pol_loss,
        q_loss,
        pub_v_loss,
        tbl_v_loss,
        aux_loss,
        pol_entropy,
        zero_f32,
        top1_acc
    }).to(torch::kCPU);
    std::memcpy(out_metrics8, m8.data_ptr<float>(), 8 * sizeof(float));
    JANRI_FFI_CATCH_VOID("janri_torch_v2_eval_seq_sl_no_grad")
}

void janri_torch_v2_sync_weights_from(void* dst_handle, void* src_handle) {
    JANRI_FFI_TRY
    if (dst_handle == src_handle) return;
    auto* dst = static_cast<TorchEngineImpl*>(dst_handle);
    auto* src = static_cast<TorchEngineImpl*>(src_handle);
    TORCH_CHECK(dst->master_params.size() == src->master_params.size(), "v2_sync_weights_from parameter count mismatch");
    torch::NoGradGuard no_grad;
    c10::OptionalDeviceGuard dev_guard(dst->device);
    for (size_t i = 0; i < dst->master_params.size(); ++i) {
        const auto& src_t = src->master_params[i].defined() ? src->master_params[i] : src->bf16_infer_params[i];
        if (dst->master_params[i].defined()) {
            dst->master_params[i].data().copy_(src_t.detach().to(dst->device, torch::kFloat32));
        }
        if (!dst->bf16_infer_params.empty() && dst->bf16_infer_params[i].defined()) {
            dst->bf16_infer_params[i].copy_(src_t.detach().to(dst->device, dst->compute_dtype));
        }
    }
    if (dst->device.is_cuda()) {
        torch::cuda::synchronize(dst->device.index());
    }
    dst->broadcast_params_to_replicas();
    JANRI_FFI_CATCH_VOID("janri_torch_v2_sync_weights_from")
}

void janri_torch_v2_add_grads_from(void* dst_handle, void* src_handle) {
    JANRI_FFI_TRY
    if (dst_handle == src_handle) return;
    auto* dst = static_cast<TorchEngineImpl*>(dst_handle);
    auto* src = static_cast<TorchEngineImpl*>(src_handle);
    TORCH_CHECK(dst->master_params.size() == src->master_params.size(), "v2_add_grads_from parameter count mismatch");
    torch::NoGradGuard no_grad;
    c10::OptionalDeviceGuard dev_guard(dst->device);
    for (size_t i = 0; i < dst->master_params.size(); ++i) {
        const auto& src_g = src->master_params[i].grad();
        if (!src_g.defined()) continue;
        auto g_on_dst = (src_g.device() == dst->device && src_g.scalar_type() == torch::kFloat32)
            ? src_g
            : src_g.to(dst->device, torch::kFloat32);
        auto& dst_g = dst->master_params[i].mutable_grad();
        if (dst_g.defined()) {
            dst_g.add_(g_on_dst);
        } else {
            dst_g = g_on_dst.clone();
        }
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_add_grads_from")
}

} // extern "C"
