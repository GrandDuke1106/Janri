// Janri v2 FTT extern "C" FFI entry points.
// Included solely by `libtorch_bridge.cpp` (unity build).

extern "C" {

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
    const int32_t safe_steps = std::max<int32_t>(0, total_steps);
    eng->ring_pool_steps[static_cast<size_t>(slot_id)] = safe_steps;
    const bool has_in_ora = eng->has_oracle_critic
        && in_ora_k_f32_nullable != nullptr
        && in_ora_v_f32_nullable != nullptr;
    if (has_in_ora) {
        eng->ftt_ensure_ora_ring_pool(slot_id + 1);
        eng->ring_pool_ora_steps[static_cast<size_t>(slot_id)] = safe_steps;
    } else if (static_cast<size_t>(slot_id) < eng->ring_pool_ora_steps.size()) {
        eng->ring_pool_ora_steps[static_cast<size_t>(slot_id)] = 0;
    }
    if (safe_steps == 0) {
        for (int l = 0; l < eng->num_layers; ++l) {
            const size_t ul = static_cast<size_t>(l);
            eng->ring_pool_k[ul].select(0, slot_id).zero_();
            eng->ring_pool_v[ul].select(0, slot_id).zero_();
        }
        if (slot_id < eng->ring_pool_ora_max_slots) {
            for (int ol = 0; ol < eng->oracle_layers; ++ol) {
                const size_t uol = static_cast<size_t>(ol);
                eng->ring_pool_ora_k[uol].select(0, slot_id).zero_();
                eng->ring_pool_ora_v[uol].select(0, slot_id).zero_();
            }
        }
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
        eng->ring_pool_k[ul].select(0, slot_id).copy_(k_cpu.permute({2, 0, 1, 3}).contiguous().to(eng->device, eng->compute_dtype));
        eng->ring_pool_v[ul].select(0, slot_id).copy_(v_cpu.permute({2, 0, 1, 3}).contiguous().to(eng->device, eng->compute_dtype));
    }
    if (has_in_ora) {
        const int64_t oh_kv = eng->oracle_temporal_kv_heads;
        const int64_t ohd = eng->oracle_dim / eng->oracle_heads;
        const int64_t ora_layer_numel = kV2Entities * oh_kv * w_cap * ohd;
        for (int ol = 0; ol < eng->oracle_layers; ++ol) {
            const size_t uol = static_cast<size_t>(ol);
            auto ok_cpu = torch::from_blob(const_cast<float*>(in_ora_k_f32_nullable + ol * ora_layer_numel), {kV2Entities, oh_kv, w_cap, ohd}, torch::kFloat32);
            auto ov_cpu = torch::from_blob(const_cast<float*>(in_ora_v_f32_nullable + ol * ora_layer_numel), {kV2Entities, oh_kv, w_cap, ohd}, torch::kFloat32);
            eng->ring_pool_ora_k[uol].select(0, slot_id).copy_(ok_cpu.permute({2, 0, 1, 3}).contiguous().to(eng->device, eng->compute_dtype));
            eng->ring_pool_ora_v[uol].select(0, slot_id).copy_(ov_cpu.permute({2, 0, 1, 3}).contiguous().to(eng->device, eng->compute_dtype));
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
        auto k_cpu = eng->ring_pool_k[ul].select(0, slot_id).permute({1, 2, 0, 3}).to(torch::kCPU, torch::kFloat32).contiguous();
        auto v_cpu = eng->ring_pool_v[ul].select(0, slot_id).permute({1, 2, 0, 3}).to(torch::kCPU, torch::kFloat32).contiguous();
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
            auto ok_cpu = eng->ring_pool_ora_k[uol].select(0, slot_id).permute({1, 2, 0, 3}).to(torch::kCPU, torch::kFloat32).contiguous();
            auto ov_cpu = eng->ring_pool_ora_v[uol].select(0, slot_id).permute({1, 2, 0, 3}).to(torch::kCPU, torch::kFloat32).contiguous();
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

    auto wait_p3   = torch::sigmoid(ro.wait_logits32 - eng->ln_wait_pos_weight);
    auto own_p3    = torch::sigmoid(ro.own_logits32);
    auto danger_p3 = torch::sigmoid(ro.danger_logits32 - eng->ln_wait_pos_weight);
    if (eng->num_players == 3 && eng->ftt_aux_valid_mask.defined()) {
        wait_p3   = wait_p3 * eng->ftt_aux_valid_mask;
        own_p3    = own_p3 * eng->ftt_aux_valid_mask;
        danger_p3 = danger_p3 * eng->ftt_aux_valid_mask;
    }
    auto wait_p   = wait_p3.reshape({B, 102});
    auto own_p    = own_p3.reshape({B, 102});
    auto danger_p = danger_p3.reshape({B, 102});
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

void janri_torch_v2_pool_forward_policy_only_batch(
    void* handle,
    int64_t B,
    const int32_t* slot_ids,
    int32_t commit,
    const int16_t* cells_i16,
    const float* cont_f32,
    const float* alphas_f32,
    const float* cond6_f32,
    const uint64_t* legal_masks_u64,
    float* out_logits684,
    float* out_log_probs684,
    float* out_probs684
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
        TORCH_CHECK(sid >= 0, "v2_pool_forward_policy_only_batch negative slot_id: ", sid);
        if (sid > max_sid) max_sid = sid;
    }
    if (commit != 0 && B > 1) {
        std::vector<uint8_t> seen(static_cast<size_t>(max_sid) + 1, 0);
        for (int64_t b = 0; b < B; ++b) {
            const size_t usid = static_cast<size_t>(slot_ids[b]);
            TORCH_CHECK(!seen[usid], "v2_pool_forward_policy_only_batch(commit=true) received duplicate slot_id=", slot_ids[b]);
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
    auto x0 = eng->ftt_embed_frames(t_cells, t_cont, t_alpha);
    auto x_top = eng->ftt_forward_ring_blocks(x0, e_cond, slot_ids, B, commit != 0);
    auto ro = eng->ftt_forward_readouts(x_top, e_cond, torch::Tensor(), t_mask, /*include_pub_aux=*/false);

    if (commit != 0) {
        for (int64_t b = 0; b < B; ++b) {
            const size_t usid = static_cast<size_t>(slot_ids[b]);
            eng->ring_pool_steps[usid] += 1;
        }
    }

    auto cpu_pack = torch::cat({ro.logits32, ro.log_probs32, ro.probs32}, /*dim=*/1)
                        .to(torch::kCPU, torch::kFloat32)
                        .contiguous();
    const float* base = cpu_pack.data_ptr<float>();
    const int64_t stride = 684 * 3; // 2052
    for (int64_t i = 0; i < B; ++i) {
        const float* r = base + i * stride;
        std::memcpy(out_logits684 + i * 684, r + 0, 684 * sizeof(float));
        std::memcpy(out_log_probs684 + i * 684, r + 684, 684 * sizeof(float));
        std::memcpy(out_probs684 + i * 684, r + 1368, 684 * sizeof(float));
    }
    JANRI_FFI_CATCH_VOID("janri_torch_v2_pool_forward_policy_only_batch")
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

// Whole-kyoku sequence forward, loss, and 4-mode (`JointSl / ActorOnly / CriticWithPubAux / CriticOnlyNoAux`)
// per-block gradient-checkpointed backward accumulation with decoupled `b_tbl` and global denominators.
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
    const float* old_probs_nullable,
    const float* old_log_probs_nullable,
    const float* tilde_q_adv684_nullable,
    const float* tilde_residuals_nullable,
    const float* beh_corrs_nullable,
    float global_w_active,
    float global_n_valid_critic,
    float global_n_valid_pub_aux,
    float global_b_table,
    float inv_sigma,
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

    // Decoupled scoreboard `TableValueHead` with autograd through `ftt.critic_cond.fc1.weight`.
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
                // `CriticWithPubAux` (`train_mode == 2`): run Actor backbone under `NoGradGuard`.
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
                // Compute `critic_e_cond` outside any `NoGradGuard` so it receives gradients.
                auto critic_ec_0 = eng->ftt_compute_critic_e_cond(t_c6);
                critic_ec_bt = critic_ec_0.unsqueeze(1).expand({B, T, eng->cond_dim}).reshape({BT, eng->cond_dim});
            }
            ro = eng->ftt_forward_readouts(x_top.reshape({BT, kV2Entities, D}), e_cond_bt, critic_ec_bt, t_mask, train_pub_aux);

            auto safe_lp = torch::where(t_mask, ro.log_probs32, torch::zeros_like(ro.log_probs32));
            auto ent_per_frame = -(ro.probs32.detach() * safe_lp.detach()).sum(-1);
            pol_entropy = (ent_per_frame * t_active).sum() / w_act_den;

            if (train_mode == 1) {
                // Pearson chi^2 public trust-region all-action doubly-robust QRE-PG.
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
                auto chi2_vec = (diff_p.pow(2) / denom_p).sum(-1); // 100% public obs o_t only
                auto g_tr_bool = (chi2_vec <= 0.015f);
                auto g_tr = g_tr_bool.to(torch::kFloat32);

                auto dense_q = -(ro.probs32 * t_tilde_q).sum(-1);
                auto new_lp = ro.log_probs32.gather(1, t_act).squeeze(1);
                auto log_ratio = torch::clamp(new_lp - t_old_lp, -20.0f, 8.0f);
                auto ratio = torch::exp(log_ratio);
                auto res_term = -ratio * t_beh_corr * t_tilde_res;

                auto legal_cnt = t_mask.to(torch::kFloat32).sum(-1).clamp_min(1.0f);
                auto kl_unif_t = (ro.probs32 * safe_lp).sum(-1) + torch::log(legal_cnt);
                auto in_loss = dense_q + res_term + (inv_sigma * t_alpha) * kl_unif_t;

                auto ce_old = -(torch::where(t_mask, t_old_p * safe_lp, torch::zeros_like(ro.probs32))).sum(-1);
                auto out_loss = 0.25f * ce_old;

                auto frame_loss = torch::where(g_tr_bool, in_loss, out_loss);
                pol_loss = (frame_loss * t_active).sum() / w_act_den;
                clip_frac = ((1.0f - g_tr.detach()) * t_active).sum() / w_act_den;

                auto neg_inf = torch::full_like(t_old_p, -1e9f);
                auto o_top1 = torch::where(t_mask, t_old_p, neg_inf).argmax(-1);
                auto s_top1 = torch::where(t_mask, ro.log_probs32.detach(), neg_inf).argmax(-1);
                top1_acc = ((s_top1 == o_top1).to(torch::kFloat32) * t_active).sum() / w_act_den;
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
                // Hero rank [0..P] + all active seats [0..P] centered score col [4] (full t_valid == 1.0)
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

        // Independent 6-layer Whole-Table `Q_oracle` Forward + Per-Block Checkpointing + Unified w_score=0.25 L2.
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

        {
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

