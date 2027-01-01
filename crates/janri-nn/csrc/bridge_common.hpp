#pragma once
// C++20 libtorch (<torch/torch.h>) BF16/FP32 forward, autograd, and LLRD AdamW engine for Janri.
// Strict numerical invariant: all reductions (RMSNorm, QK-RMSNorm, Softmax, LogSoftmax, ValueHead mean-centering,
// and losses) execute in FP32 (`torch::kFloat32`), while matmuls/convs run in `BF16` (CUDA) or `FP32` (CPU).

#include <torch/torch.h>
#if __has_include(<torch/version.h>)
#include <torch/version.h>
#endif
#include <c10/core/DeviceGuard.h>
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
#include <c10/cuda/CUDACachingAllocator.h>
#elif defined(TORCH_VERSION_MAJOR) && \
    ((TORCH_VERSION_MAJOR > 2) || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 9)) && \
    __has_include(<c10/core/CachingDeviceAllocator.h>)
#include <c10/core/CachingDeviceAllocator.h>
#define JANRI_HAS_C10_DEVICE_ALLOCATOR 1
#endif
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
        // Bound allocator splitting and trigger proactive GC before WSL2/WDDM silently spills
        // variable-length (`T` in `8..180`) cached segments into PCIe-mapped shared system RAM.
        setenv("PYTORCH_ALLOC_CONF", "garbage_collection_threshold:0.58,max_split_size_mb:128", 0);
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
    torch::Tensor& out_sanma_action_mask,
    float& out_sanma_active_actions,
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

        // Exclude `2m..8m` (`tile in 1..=7`) and `Chi` families (`fam in 14..20`), keeping
        // `27 * 14 = 378` tile actions plus the `4` global actions `680..684` (`382` total).
        float act_m[kNumV2Actions];
        int act_cnt = 0;
        for (int a = 0; a < kNumV2Actions; ++a) {
            bool valid = true;
            if (a < kV2TileActions) {
                const int tile = a / 20;
                const int fam = a % 20;
                valid = !(tile >= 1 && tile <= 7) && (fam < 14);
            }
            act_m[a] = valid ? 1.0f : 0.0f;
            if (valid) ++act_cnt;
        }
        out_sanma_action_mask =
            torch::from_blob(act_m, {1, kNumV2Actions, 1, 1}, torch::kFloat32).clone().to(dev);
        out_sanma_active_actions = static_cast<float>(std::max(1, act_cnt));
    } else {
        out_sanma_spatial_mask = torch::Tensor();
        out_sanma_action_mask = torch::Tensor();
        out_sanma_active_actions = static_cast<float>(kNumV2Actions);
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
    torch::Tensor ftt_sanma_action_mask;
    float ftt_sanma_active_actions = 684.0f;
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

    void bind_handles();
    struct ForwardTensors {
        torch::Tensor logits_fp32;
        torch::Tensor masked_log_probs_fp32;
        torch::Tensor probs_fp32;
        torch::Tensor v_dp_fp32;
        torch::Tensor adv_fp32;
        torch::Tensor wait_logits_fp32;
        torch::Tensor own_logits_fp32;
    };
    ForwardTensors forward(
        const torch::Tensor& pub_sp_in,
        const torch::Tensor& pub_gl_in,
        const torch::Tensor& delta_w_in,
        const torch::Tensor& legal_mask_bool,
        const c10::optional<torch::Tensor>& ora_sp_in,
        const c10::optional<torch::Tensor>& ora_gl_in,
        bool detach_adv_backbone = false,
        bool need_adv = true
    ) const;
    float step_adamw(double base_lr, double max_grad_norm, double ema_decay, bool keep_grad_buffers = false);

    void bind_ftt_handles();
    inline torch::Tensor ftt_center_ranks_1d(const torch::Tensor& raw4_fp32) const;
    inline torch::Tensor ftt_center_pp_2d(const torch::Tensor& raw_pp_fp32) const;
    inline torch::Tensor ftt_center_rel_v5(const torch::Tensor& raw_v5_fp32) const;
    std::vector<uint8_t> ftt_collect_pf_mask() const;
    std::optional<torch::Tensor> ftt_make_seq_band_mask(int64_t T) const;
    torch::Tensor forward_table_value(
        const torch::Tensor& table_obs_in,
        const torch::Tensor& critic_ec_in
    ) const;
    void ftt_ensure_ring_pool(int32_t min_slots);
    void ftt_ensure_ora_ring_pool(int32_t min_slots);
    void ftt_clear_ring_pool();
    torch::Tensor ftt_compute_e_cond(const torch::Tensor& cond6_fp32) const;
    torch::Tensor ftt_compute_critic_e_cond(const torch::Tensor& cond6_fp32) const;
    torch::Tensor ftt_compute_ora_e_cond(const torch::Tensor& cond6_fp32) const;
    torch::Tensor ftt_embed_frames(
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32
    ) const;
    torch::Tensor ftt_spatial_mha_39(
        const torch::Tensor& x_n39d,
        const FttSpatialHandles& h,
        int64_t n_heads,
        int64_t h_dim,
        const c10::optional<torch::Tensor>& ga_n1d,
        const c10::optional<torch::Tensor>& ba_n1d
    ) const;
    torch::Tensor ftt_relu2_ffn(
        const torch::Tensor& x,
        const FttFfnHandles& h,
        const c10::optional<torch::Tensor>& ga,
        const c10::optional<torch::Tensor>& ba
    ) const;
    torch::Tensor ftt_forward_block_seq(
        int layer_idx,
        const torch::Tensor& x_bt39d,
        const torch::Tensor& e_cond_fp32
    ) const;
    torch::Tensor ftt_forward_ring_blocks(
        const torch::Tensor& x_in_b39d,
        const torch::Tensor& e_cond_fp32,
        const int32_t* slot_ids,
        int64_t B,
        bool commit
    );
    struct FttReadoutTensors {
        torch::Tensor h_final;
        torch::Tensor logits32;
        torch::Tensor log_probs32;
        torch::Tensor probs32;
        torch::Tensor pub_v_dp32;
        torch::Tensor pub_s_centered4;
        torch::Tensor wait_logits32;
        torch::Tensor own_logits32;
        torch::Tensor danger_logits32;
        torch::Tensor ending_logits32;
    };
    FttReadoutTensors ftt_forward_readouts(
        const torch::Tensor& x_n39d,
        const torch::Tensor& actor_e_cond_fp32,
        const torch::Tensor& critic_e_cond_fp32,
        const torch::Tensor& mask_n684_bool,
        bool include_pub_aux = true
    ) const;
    struct FttOracleQTensors {
        torch::Tensor v_base32;
        torch::Tensor q_all32;
        torch::Tensor a_raw32;
    };
    torch::Tensor ftt_embed_q_oracle_frames(
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32,
        const torch::Tensor& ora_sp_n72_34,
        const torch::Tensor& ora_gl_n72
    ) const;
    torch::Tensor ftt_forward_q_oracle_block_seq(
        int ol,
        const torch::Tensor& z_bt39od,
        const torch::Tensor& ora_e_cond_fp32
    ) const;
    FttOracleQTensors ftt_readout_q_oracle(
        const torch::Tensor& z_n39od,
        const torch::Tensor& ora_e_cond_n_fp32,
        const torch::Tensor& mask_n684_bool
    ) const;
    struct FttOracleQTakenTensors {
        torch::Tensor v_base32;
        torch::Tensor q_taken32;
        torch::Tensor legal_cnt_raw;
        torch::Tensor a_l2_frame32;
    };
    FttOracleQTakenTensors ftt_readout_q_oracle_taken(
        const torch::Tensor& z_n39od,
        const torch::Tensor& ora_e_cond_n_fp32,
        const torch::Tensor& mask_n684_bool,
        const torch::Tensor& t_act_n1,
        int active_p,
        bool need_a_l2
    ) const;
    struct FttOracleQEvalTensors {
        torch::Tensor v_pi32;
        torch::Tensor q_taken32;
        torch::Tensor hero_q_adv684;
    };
    FttOracleQEvalTensors ftt_readout_q_oracle_eval(
        const torch::Tensor& z_n39od,
        const torch::Tensor& ora_e_cond_n_fp32,
        const torch::Tensor& mask_n684_bool,
        const torch::Tensor& pi_eval_n684,
        const torch::Tensor& t_act_n1,
        const torch::Tensor& proj5_n15
    ) const;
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
    ) const;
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
    ) const;
    FttOracleQTensors ftt_forward_q_oracle_seq(
        int64_t B,
        int64_t T,
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32,
        const torch::Tensor& cond6_b_fp32,
        const torch::Tensor& ora_sp_bt72_34,
        const torch::Tensor& ora_gl_bt72,
        const torch::Tensor& mask_bt684_bool
    ) const;
    FttOracleQTensors ftt_forward_q_oracle_ring(
        const torch::Tensor& cells_i16,
        const torch::Tensor& cont_f32,
        const torch::Tensor& alphas_f32,
        const torch::Tensor& cond6_fp32,
        const torch::Tensor& ora_sp_b72_34,
        const torch::Tensor& ora_gl_b72,
        const torch::Tensor& mask_b684_bool,
        const int32_t* slot_ids,
        int64_t B,
        bool commit
    );
    torch::Tensor newton_schulz_5_ortho(const torch::Tensor& g_2d_fp32) const;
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
    );
    void update_v2_ema(float ema_decay, bool include_actor);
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

inline void empty_cuda_cache_if_available(const torch::Device& dev) {
    if (!dev.is_cuda()) {
        return;
    }
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
    c10::cuda::CUDACachingAllocator::emptyCache();
#elif defined(JANRI_HAS_C10_DEVICE_ALLOCATOR)
    try {
        if (auto* alloc = dynamic_cast<c10::DeviceAllocator*>(c10::GetAllocator(c10::kCUDA))) {
            if (alloc->initialized()) {
                alloc->emptyCache();
            }
        }
    } catch (...) {
    }
#endif
}

void configure_cuda_memory_fraction_once(torch::Device dev) {
    if (!dev.is_cuda()) {
        return;
    }
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
    static std::mutex s_frac_mu;
    static std::array<bool, 64> s_configured{};
    const int dev_idx = (dev.index() >= 0) ? static_cast<int>(dev.index()) : 0;
    if (dev_idx < 0 || dev_idx >= 64) {
        return;
    }
    std::lock_guard<std::mutex> lk(s_frac_mu);
    if (s_configured[static_cast<size_t>(dev_idx)]) {
        return;
    }
    s_configured[static_cast<size_t>(dev_idx)] = true;
    try {
        double frac = 0.0;
        if (const char* env_f = std::getenv("JANRI_CUDA_MEM_FRACTION")) {
            char* endp = nullptr;
            const double parsed = std::strtod(env_f, &endp);
            if (endp != env_f && parsed >= 0.10 && parsed <= 1.0) {
                frac = parsed;
            }
        }
        if (frac <= 0.0) {
#ifdef JANRI_HAS_CUDA_GRAPH
            c10::cuda::CUDAGuard guard(dev);
            size_t free_bytes = 0;
            size_t total_bytes = 0;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
                const double total_d = static_cast<double>(total_bytes);
                const double free_ratio = static_cast<double>(free_bytes) / total_d;
                frac = std::min(0.90, 0.92 * free_ratio);
            }
#endif
            if (frac < 0.25 || frac > 0.95) {
                frac = 0.82;
            }
        }
        c10::cuda::CUDACachingAllocator::setMemoryFraction(
            frac,
            static_cast<c10::DeviceIndex>(dev_idx)
        );
    } catch (...) {
    }
#endif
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
            eng->ftt_sanma_action_mask,
            eng->ftt_sanma_active_actions,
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
    configure_cuda_memory_fraction_once(eng->device);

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
    // Release unused optimizer/master buffers after `bind_handles()`.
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
        if (release_cuda_cache && dev.is_cuda()) {
            c10::OptionalDeviceGuard dev_guard(dev);
            empty_cuda_cache_if_available(dev);
        }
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


} // extern "C"
