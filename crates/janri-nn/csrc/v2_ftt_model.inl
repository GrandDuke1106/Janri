// Janri v2 Field-Time Transformer (FTT), Q_oracle, RingPool & Muon/AdamW implementation.
// Included solely by `libtorch_bridge.cpp` (unity build).

namespace {

void TorchEngineImpl::bind_ftt_handles() {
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

inline torch::Tensor TorchEngineImpl::ftt_center_ranks_1d(const torch::Tensor& raw4_fp32) const {
        const int p_cnt = (num_players == 3) ? 3 : 4;
        const float inv_p = 1.0f / static_cast<float>(p_cnt);
        auto x = raw4_fp32 * ftt_active_rank_mask;
        return (x - x.sum(-1, /*keepdim=*/true) * inv_p) * ftt_active_rank_mask;
    }

inline torch::Tensor TorchEngineImpl::ftt_center_pp_2d(const torch::Tensor& raw_pp_fp32) const {
        const int p_cnt = (num_players == 3) ? 3 : 4;
        const float inv_p = 1.0f / static_cast<float>(p_cnt);
        auto x = raw_pp_fp32 * ftt_active_pp_mask;
        x = (x - x.sum(-1, /*keepdim=*/true) * inv_p) * ftt_active_pp_mask;
        x = (x - x.sum(-2, /*keepdim=*/true) * inv_p) * ftt_active_pp_mask;
        return x;
    }

inline torch::Tensor TorchEngineImpl::ftt_center_rel_v5(const torch::Tensor& raw_v5_fp32) const {
        auto ranks4 = ftt_center_pp_2d(raw_v5_fp32.slice(-1, 0, 4));
        auto s4 = ftt_center_ranks_1d(raw_v5_fp32.select(-1, 4)).unsqueeze(-1);
        return torch::cat({ranks4, s4}, -1);
    }

    // Mark every tensor index read via `pf(...)` in V2 forward passes so non-`pf()`
    // `master_params` can be safely released on `!is_train && compute_dtype != kFloat32`.
std::vector<uint8_t> TorchEngineImpl::ftt_collect_pf_mask() const {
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

std::optional<torch::Tensor> TorchEngineImpl::ftt_make_seq_band_mask(int64_t T) const {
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

torch::Tensor TorchEngineImpl::forward_table_value(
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

void TorchEngineImpl::ftt_ensure_ring_pool(int32_t min_slots) {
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

        bool any_active = false;
        if (ring_pool_max_slots > 0) {
            const size_t check_n = std::min(
                static_cast<size_t>(ring_pool_max_slots),
                ring_pool_steps.size()
            );
            any_active = std::any_of(
                ring_pool_steps.begin(),
                ring_pool_steps.begin() + static_cast<std::ptrdiff_t>(check_n),
                [](int32_t s) { return s > 0; }
            );
        }
        if (!any_active && ring_pool_max_slots > 0) {
            ring_pool_k.clear();
            ring_pool_v.clear();
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
            if (device.is_cuda()) {
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
#endif
        }

        ring_pool_k.resize(static_cast<size_t>(num_layers));
        ring_pool_v.resize(static_cast<size_t>(num_layers));
        for (int l = 0; l < num_layers; ++l) {
            const size_t ul = static_cast<size_t>(l);
            auto nk = torch::zeros({new_cap, w_cap, kV2Entities, h_kv, t_hd}, opts);
            if (any_active && ring_pool_max_slots > 0 && ring_pool_k[ul].defined()) {
                nk.slice(0, 0, ring_pool_max_slots).copy_(ring_pool_k[ul]);
            }
            ring_pool_k[ul] = std::move(nk);

            auto nv = torch::zeros({new_cap, w_cap, kV2Entities, h_kv, t_hd}, opts);
            if (any_active && ring_pool_max_slots > 0 && ring_pool_v[ul].defined()) {
                nv.slice(0, 0, ring_pool_max_slots).copy_(ring_pool_v[ul]);
            }
            ring_pool_v[ul] = std::move(nv);
        }
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
        if (any_active && device.is_cuda()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
#endif
        ring_pool_steps.resize(static_cast<size_t>(min_slots), 0);
        ring_pool_max_slots = min_slots;
        if (ring_pool_ora_max_slots > 0 && ring_pool_ora_max_slots < min_slots) {
            ftt_ensure_ora_ring_pool(min_slots);
        }
    }

void TorchEngineImpl::ftt_ensure_ora_ring_pool(int32_t min_slots) {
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

        bool any_ora_active = false;
        if (ring_pool_ora_max_slots > 0) {
            const size_t check_n = std::min(
                static_cast<size_t>(ring_pool_ora_max_slots),
                ring_pool_ora_steps.size()
            );
            any_ora_active = std::any_of(
                ring_pool_ora_steps.begin(),
                ring_pool_ora_steps.begin() + static_cast<std::ptrdiff_t>(check_n),
                [](int32_t s) { return s > 0; }
            );
        }
        if (!any_ora_active && ring_pool_ora_max_slots > 0) {
            ring_pool_ora_k.clear();
            ring_pool_ora_v.clear();
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
            if (device.is_cuda()) {
                c10::cuda::CUDACachingAllocator::emptyCache();
            }
#endif
        }

        ring_pool_ora_k.resize(static_cast<size_t>(oracle_layers));
        ring_pool_ora_v.resize(static_cast<size_t>(oracle_layers));
        for (int ol = 0; ol < oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto nk = torch::zeros({new_cap, w_cap, kV2Entities, oh_kv, ohd}, opts);
            if (any_ora_active && ring_pool_ora_max_slots > 0 && ring_pool_ora_k[uol].defined()) {
                nk.slice(0, 0, ring_pool_ora_max_slots).copy_(ring_pool_ora_k[uol]);
            }
            ring_pool_ora_k[uol] = std::move(nk);

            auto nv = torch::zeros({new_cap, w_cap, kV2Entities, oh_kv, ohd}, opts);
            if (any_ora_active && ring_pool_ora_max_slots > 0 && ring_pool_ora_v[uol].defined()) {
                nv.slice(0, 0, ring_pool_ora_max_slots).copy_(ring_pool_ora_v[uol]);
            }
            ring_pool_ora_v[uol] = std::move(nv);
        }
#if defined(JANRI_HAS_CUDA_ALLOCATOR) || defined(JANRI_HAS_CUDA_GRAPH)
        if (any_ora_active && device.is_cuda()) {
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
#endif
        ring_pool_ora_steps.resize(static_cast<size_t>(target_slots), 0);
        ring_pool_ora_max_slots = target_slots;
    }

void TorchEngineImpl::ftt_clear_ring_pool() {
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

torch::Tensor TorchEngineImpl::ftt_compute_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_cond_fc1_w))); // [B, cd] FP32
    }

torch::Tensor TorchEngineImpl::ftt_compute_critic_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_critic_cond_fc1_w))); // [B, cd] FP32
    }

torch::Tensor TorchEngineImpl::ftt_compute_ora_e_cond(const torch::Tensor& cond6_fp32) const {
        return torch::silu(F::linear(cond6_fp32, pf(ftt_qo_cond_fc1_w))); // [B, cd] FP32
    }

torch::Tensor TorchEngineImpl::ftt_embed_frames(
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

torch::Tensor TorchEngineImpl::ftt_spatial_mha_39(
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

torch::Tensor TorchEngineImpl::ftt_relu2_ffn(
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
torch::Tensor TorchEngineImpl::ftt_forward_block_seq(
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
        const bool expand_gqa = band_mask.has_value() && (H_q != H_kv);
        if (expand_gqa) {
            const int64_t gqa_rep = H_q / H_kv;
            k_rot = k_rot.repeat_interleave(gqa_rep, 1);
            v_4d = v_4d.repeat_interleave(gqa_rep, 1);
        }
        auto t_attn = at::scaled_dot_product_attention(
            q_rot, k_rot, v_4d,
            /*attn_mask=*/band_mask,
            /*dropout_p=*/0.0,
            /*is_causal=*/!band_mask.has_value(),
            /*scale=*/t_sc,
            /*enable_gqa=*/!expand_gqa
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
torch::Tensor TorchEngineImpl::ftt_forward_ring_blocks(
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

        auto i64_dev = torch::TensorOptions().dtype(torch::kInt64).device(device);
        constexpr int64_t kRingTemporalChunk = 64;
        struct RingTemporalChunkPlan {
            int64_t s;
            int64_t e;
            int64_t bc;
            int64_t max_len;
            bool expand_gqa;
            torch::Tensor ring_1d;
            torch::Tensor local_write_1d;
            std::optional<torch::Tensor> attn_mask_opt;
        };
        std::vector<RingTemporalChunkPlan> chunks;
        chunks.reserve(static_cast<size_t>((B + kRingTemporalChunk - 1) / kRingTemporalChunk));
        auto z_bias_opt = torch::Tensor();
        auto neg_bias_opt = torch::Tensor();
        for (int64_t s = 0; s < B; s += kRingTemporalChunk) {
            const int64_t e = std::min<int64_t>(B, s + kRingTemporalChunk);
            const int64_t bc = e - s;
            int64_t sub_max_len = 1;
            bool sub_uniform_len = true;
            for (int64_t b = s; b < e; ++b) {
                const int64_t ln = h_len[static_cast<size_t>(b)];
                if (ln > sub_max_len) sub_max_len = ln;
                if (b > s && ln != h_len[static_cast<size_t>(s)]) sub_uniform_len = false;
            }
            if (sub_uniform_len && h_len[static_cast<size_t>(s)] != sub_max_len) {
                sub_uniform_len = false;
            }
            auto t_slots_sub = t_slots.slice(0, s, e);
            auto t_start_sub = t_start.slice(0, s, e);
            auto t_len_sub = t_len.slice(0, s, e);
            auto j_grid = torch::arange(sub_max_len, i64_dev).unsqueeze(0); // [1, sub_max_len]
            auto ring_idx = (t_start_sub.unsqueeze(1) + j_grid).remainder(W); // [bc, sub_max_len]
            auto ring_1d = (t_slots_sub.unsqueeze(1) * W + ring_idx).reshape({bc * sub_max_len});
            torch::Tensor local_write_1d;
            if (!commit) {
                // CRITICAL: use (t_len_sub - 1), NEVER (sub_max_len - 1), so shorter slots write at their own valid tail!
                local_write_1d = torch::arange(bc, i64_dev) * sub_max_len + (t_len_sub - 1);
            }
            std::optional<torch::Tensor> attn_mask_opt = std::nullopt;
            if (!sub_uniform_len) {
                if (!z_bias_opt.defined()) {
                    z_bias_opt = torch::zeros({1}, torch::TensorOptions().dtype(compute_dtype).device(device));
                    neg_bias_opt = torch::full({1}, static_cast<float>(-1e9f), torch::TensorOptions().dtype(compute_dtype).device(device));
                }
                auto valid_bool = (j_grid < t_len_sub.unsqueeze(1)).view({bc, 1, 1, 1, sub_max_len});
                attn_mask_opt = torch::where(valid_bool, z_bias_opt, neg_bias_opt)
                                    .expand({bc, kV2Entities, 1, 1, sub_max_len})
                                    .reshape({bc * kV2Entities, 1, 1, sub_max_len});
            }
            const bool expand_gqa = attn_mask_opt.has_value() && (H_q != H_kv);
            chunks.push_back(RingTemporalChunkPlan{
                s,
                e,
                bc,
                sub_max_len,
                expand_gqa,
                std::move(ring_1d),
                std::move(local_write_1d),
                std::move(attn_mask_opt)
            });
        }
        auto write_1d = t_slots * W + t_write; // [B]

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
            auto q_rot_b = rot_fn(q_norm).unsqueeze(3); // [B, 39, H_q, 1, T_hd]
            auto k_rot = rot_fn(k_norm); // [B, 39, H_kv, T_hd]

            const size_t ul = static_cast<size_t>(l);
            auto pool_k_flat = ring_pool_k[ul].view({ring_pool_max_slots * W, kV2Entities, H_kv, T_hd});
            auto pool_v_flat = ring_pool_v[ul].view({ring_pool_max_slots * W, kV2Entities, H_kv, T_hd});
            if (commit) {
                pool_k_flat.index_copy_(0, write_1d, k_rot);
                pool_v_flat.index_copy_(0, write_1d, v_cur);
            }

            torch::Tensor t_attn;
            if (chunks.size() > 1) {
                t_attn = torch::empty({B, kV2Entities, T_q}, q_rot_b.options());
            }
            const int64_t gqa_rep = H_q / H_kv;
            for (const auto& ck : chunks) {
                auto kh_buf = pool_k_flat.index_select(0, ck.ring_1d);
                auto vh_buf = pool_v_flat.index_select(0, ck.ring_1d);
                if (!commit) {
                    kh_buf.index_copy_(0, ck.local_write_1d, k_rot.slice(0, ck.s, ck.e));
                    vh_buf.index_copy_(0, ck.local_write_1d, v_cur.slice(0, ck.s, ck.e));
                }
                // CRITICAL: `.contiguous()` is mandatory after `.permute({0, 2, 3, 1, 4})` when `ck.max_len > 1`!
                auto k_hist = kh_buf.view({ck.bc, ck.max_len, kV2Entities, H_kv, T_hd})
                                  .permute({0, 2, 3, 1, 4})
                                  .contiguous()
                                  .view({ck.bc * kV2Entities, H_kv, ck.max_len, T_hd});
                auto v_hist = vh_buf.view({ck.bc, ck.max_len, kV2Entities, H_kv, T_hd})
                                  .permute({0, 2, 3, 1, 4})
                                  .contiguous()
                                  .view({ck.bc * kV2Entities, H_kv, ck.max_len, T_hd});
                if (ck.expand_gqa) {
                    k_hist = k_hist.repeat_interleave(gqa_rep, 1);
                    v_hist = v_hist.repeat_interleave(gqa_rep, 1);
                }
                auto q_rot_sub = q_rot_b.slice(0, ck.s, ck.e).reshape({ck.bc * kV2Entities, H_q, 1, T_hd});
                auto t_attn_sub = at::scaled_dot_product_attention(
                    q_rot_sub, k_hist, v_hist,
                    ck.attn_mask_opt,
                    0.0,
                    /*is_causal=*/false,
                    /*scale=*/t_sc,
                    /*enable_gqa=*/!ck.expand_gqa
                ).view({ck.bc, kV2Entities, T_q});
                if (chunks.size() == 1) {
                    t_attn = std::move(t_attn_sub);
                } else {
                    t_attn.slice(0, ck.s, ck.e).copy_(t_attn_sub);
                }
            }
            auto t_out = F::linear(t_attn, pc(blk.temporal.out_w));
            x = x + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

            x = ftt_relu2_ffn(x, blk.mid_ffn, gb_c[6], gb_c[7]);
            x = ftt_spatial_mha_39(x, blk.post_spatial, H_s, HD_s, gb_c[8], gb_c[9]);
            x = ftt_relu2_ffn(x, blk.post_ffn, gb_c[10], gb_c[11]);
        }

        return x;
    }

TorchEngineImpl::FttReadoutTensors TorchEngineImpl::ftt_forward_readouts(
        const torch::Tensor& x_n39d,             // [N, 39, D]
        const torch::Tensor& actor_e_cond_fp32,  // [N, cd] FP32
        const torch::Tensor& critic_e_cond_fp32, // [N, cd] FP32 (empty if !include_pub_aux)
        const torch::Tensor& mask_n684_bool,     // [N, 684] bool
        bool include_pub_aux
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

    // Independent `Q_oracle` Entity Stem + Non-Spoiler 72-ch / 24-dim Fusion + `in_norm` + Mikiri `log(alpha)` Rotation!
torch::Tensor TorchEngineImpl::ftt_embed_q_oracle_frames(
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
torch::Tensor TorchEngineImpl::ftt_forward_q_oracle_block_seq(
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
        const bool expand_gqa = band_mask.has_value() && (OT_h != OH_kv);
        if (expand_gqa) {
            const int64_t gqa_rep = OT_h / OH_kv;
            k_rot = k_rot.repeat_interleave(gqa_rep, 1);
            v_4d = v_4d.repeat_interleave(gqa_rep, 1);
        }
        auto t_attn = at::scaled_dot_product_attention(
            q_rot, k_rot, v_4d,
            /*attn_mask=*/band_mask,
            /*dropout_p=*/0.0,
            /*is_causal=*/!band_mask.has_value(),
            /*scale=*/ot_sc,
            /*enable_gqa=*/!expand_gqa
        ).view({B, kV2Entities, OT_h, T, OHD}).permute({0, 3, 1, 2, 4}).contiguous().view({B, T, kV2Entities, OT_q});
        auto t_out = F::linear(t_attn, pc(ob.temporal.out_w));
        z = z + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

        z = ftt_relu2_ffn(z, ob.ffn, view_bt(gb_chunks[4]), view_bt(gb_chunks[5]));
        return z;
    }

TorchEngineImpl::FttOracleQTensors TorchEngineImpl::ftt_readout_q_oracle(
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

TorchEngineImpl::FttOracleQTakenTensors TorchEngineImpl::ftt_readout_q_oracle_taken(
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

TorchEngineImpl::FttOracleQEvalTensors TorchEngineImpl::ftt_readout_q_oracle_eval(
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

TorchEngineImpl::FttOracleQTakenTensors TorchEngineImpl::ftt_forward_q_oracle_seq_taken(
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

TorchEngineImpl::FttOracleQEvalTensors TorchEngineImpl::ftt_forward_q_oracle_seq_eval(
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
[[maybe_unused]] TorchEngineImpl::FttOracleQTensors TorchEngineImpl::ftt_forward_q_oracle_seq(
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
TorchEngineImpl::FttOracleQTensors TorchEngineImpl::ftt_forward_q_oracle_ring(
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

        auto i64_dev = torch::TensorOptions().dtype(torch::kInt64).device(device);
        constexpr int64_t kRingTemporalChunk = 64;
        struct RingTemporalChunkPlan {
            int64_t s;
            int64_t e;
            int64_t bc;
            int64_t max_len;
            bool expand_gqa;
            torch::Tensor ring_1d;
            torch::Tensor local_write_1d;
            std::optional<torch::Tensor> attn_mask_opt;
        };
        std::vector<RingTemporalChunkPlan> chunks;
        chunks.reserve(static_cast<size_t>((B + kRingTemporalChunk - 1) / kRingTemporalChunk));
        auto z_bias_opt = torch::Tensor();
        auto neg_bias_opt = torch::Tensor();
        for (int64_t s = 0; s < B; s += kRingTemporalChunk) {
            const int64_t e = std::min<int64_t>(B, s + kRingTemporalChunk);
            const int64_t bc = e - s;
            int64_t sub_max_len = 1;
            bool sub_uniform_len = true;
            for (int64_t b = s; b < e; ++b) {
                const int64_t ln = h_len[static_cast<size_t>(b)];
                if (ln > sub_max_len) sub_max_len = ln;
                if (b > s && ln != h_len[static_cast<size_t>(s)]) sub_uniform_len = false;
            }
            if (sub_uniform_len && h_len[static_cast<size_t>(s)] != sub_max_len) {
                sub_uniform_len = false;
            }
            auto t_slots_sub = t_slots.slice(0, s, e);
            auto t_start_sub = t_start.slice(0, s, e);
            auto t_len_sub = t_len.slice(0, s, e);
            auto j_grid = torch::arange(sub_max_len, i64_dev).unsqueeze(0);
            auto ring_idx = (t_start_sub.unsqueeze(1) + j_grid).remainder(W);
            auto ring_1d = (t_slots_sub.unsqueeze(1) * W + ring_idx).reshape({bc * sub_max_len});
            torch::Tensor local_write_1d;
            if (!commit) {
                // CRITICAL: use (t_len_sub - 1), NEVER (sub_max_len - 1), so shorter slots write at their own valid tail!
                local_write_1d = torch::arange(bc, i64_dev) * sub_max_len + (t_len_sub - 1);
            }
            std::optional<torch::Tensor> attn_mask_opt = std::nullopt;
            if (!sub_uniform_len) {
                if (!z_bias_opt.defined()) {
                    z_bias_opt = torch::zeros({1}, torch::TensorOptions().dtype(compute_dtype).device(device));
                    neg_bias_opt = torch::full({1}, static_cast<float>(-1e9f), torch::TensorOptions().dtype(compute_dtype).device(device));
                }
                auto valid_bool = (j_grid < t_len_sub.unsqueeze(1)).view({bc, 1, 1, 1, sub_max_len});
                attn_mask_opt = torch::where(valid_bool, z_bias_opt, neg_bias_opt)
                                    .expand({bc, kV2Entities, 1, 1, sub_max_len})
                                    .reshape({bc * kV2Entities, 1, 1, sub_max_len});
            }
            const bool expand_gqa = attn_mask_opt.has_value() && (OT_h != OH_kv);
            chunks.push_back(RingTemporalChunkPlan{
                s,
                e,
                bc,
                sub_max_len,
                expand_gqa,
                std::move(ring_1d),
                std::move(local_write_1d),
                std::move(attn_mask_opt)
            });
        }
        auto write_1d = t_slots * W + t_write;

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
            auto q_rot_b = rot_fn(q_norm).unsqueeze(3); // [B, 39, OT_h, 1, OHD]
            auto k_rot = rot_fn(k_norm);

            const size_t uol = static_cast<size_t>(ol);
            auto pool_ok_flat = ring_pool_ora_k[uol].view({ring_pool_ora_max_slots * W, kV2Entities, OH_kv, OHD});
            auto pool_ov_flat = ring_pool_ora_v[uol].view({ring_pool_ora_max_slots * W, kV2Entities, OH_kv, OHD});
            if (commit) {
                pool_ok_flat.index_copy_(0, write_1d, k_rot);
                pool_ov_flat.index_copy_(0, write_1d, v_cur);
            }

            torch::Tensor t_attn;
            if (chunks.size() > 1) {
                t_attn = torch::empty({B, kV2Entities, OT_q}, q_rot_b.options());
            }
            const int64_t gqa_rep = OT_h / OH_kv;
            for (const auto& ck : chunks) {
                auto okh_buf = pool_ok_flat.index_select(0, ck.ring_1d);
                auto ovh_buf = pool_ov_flat.index_select(0, ck.ring_1d);
                if (!commit) {
                    okh_buf.index_copy_(0, ck.local_write_1d, k_rot.slice(0, ck.s, ck.e));
                    ovh_buf.index_copy_(0, ck.local_write_1d, v_cur.slice(0, ck.s, ck.e));
                }
                auto k_hist = okh_buf.view({ck.bc, ck.max_len, kV2Entities, OH_kv, OHD})
                                  .permute({0, 2, 3, 1, 4})
                                  .contiguous()
                                  .view({ck.bc * kV2Entities, OH_kv, ck.max_len, OHD});
                auto v_hist = ovh_buf.view({ck.bc, ck.max_len, kV2Entities, OH_kv, OHD})
                                  .permute({0, 2, 3, 1, 4})
                                  .contiguous()
                                  .view({ck.bc * kV2Entities, OH_kv, ck.max_len, OHD});
                if (ck.expand_gqa) {
                    k_hist = k_hist.repeat_interleave(gqa_rep, 1);
                    v_hist = v_hist.repeat_interleave(gqa_rep, 1);
                }
                auto q_rot_sub = q_rot_b.slice(0, ck.s, ck.e).reshape({ck.bc * kV2Entities, OT_h, 1, OHD});
                auto t_attn_sub = at::scaled_dot_product_attention(
                    q_rot_sub, k_hist, v_hist,
                    ck.attn_mask_opt,
                    0.0,
                    /*is_causal=*/false,
                    /*scale=*/ot_sc,
                    /*enable_gqa=*/!ck.expand_gqa
                ).view({ck.bc, kV2Entities, OT_q});
                if (chunks.size() == 1) {
                    t_attn = std::move(t_attn_sub);
                } else {
                    t_attn.slice(0, ck.s, ck.e).copy_(t_attn_sub);
                }
            }
            auto t_out = F::linear(t_attn, pc(ob.temporal.out_w));
            z = z + ((t_out.scalar_type() == torch::kFloat32) ? t_out : t_out.to(torch::kFloat32));

            z = ftt_relu2_ffn(z, ob.ffn, gb_c[4], gb_c[5]);
        }

        return ftt_readout_q_oracle(z, ora_ec, mask_b684_bool);
    }

    // Exact IEEE FP32 5-step Quintic Newton-Schulz (`cast_dtype = torch.float32`, `match_rms_adamw`).
    // Must run under `ScopedExactFp32Guard` so cuBLAS never truncates FP32 matmuls to 10-bit TF32!
torch::Tensor TorchEngineImpl::newton_schulz_5_ortho(const torch::Tensor& g_2d_fp32) const {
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

void TorchEngineImpl::step_v2_muon_adamw(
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

void TorchEngineImpl::update_v2_ema(float ema_decay, bool include_actor) {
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


} // namespace
