// Janri v1 Spatial-Graph Transformer implementation & extern "C" FFI.
// Included solely by `libtorch_bridge.cpp` (unity build).

namespace {

void TorchEngineImpl::bind_handles() {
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


    // ========================================================================
    // Janri v1: 46-Action Stateless Forward Pass
    // ========================================================================

TorchEngineImpl::ForwardTensors TorchEngineImpl::forward(
        const torch::Tensor& pub_sp_in,   // [B, 96, 34] float32
        const torch::Tensor& pub_gl_in,   // [B, 64] float32
        const torch::Tensor& delta_w_in,  // [B, 4] float32 (unused in v1)
        const torch::Tensor& legal_mask_bool, // [B, 46] bool
        const c10::optional<torch::Tensor>& ora_sp_in,
        const c10::optional<torch::Tensor>& ora_gl_in,
        bool detach_adv_backbone,
        bool need_adv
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

float TorchEngineImpl::step_adamw(double base_lr, double max_grad_norm, double ema_decay, bool keep_grad_buffers) {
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

void forward_infer_slice_on_device(
    TorchEngineImpl* eng,
    int64_t sub_B,
    int64_t offset,
    const float* pub_sp,
    const float* pub_gl,
    const float* delta_w,
    const uint64_t* legal_masks,
    float* out_logits,
    float* out_log_probs,
    float* out_probs,
    float* out_v_dp,
    float* out_adv,
    float* out_wait_probs,
    float* out_own_probs
) {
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

void janri_torch_forward_infer(
    void* handle,
    int64_t B,
    const float* pub_sp,
    const float* pub_gl,
    const float* delta_w,
    const uint64_t* legal_masks,
    float* out_logits,
    float* out_log_probs,
    float* out_probs,
    float* out_v_dp,
    float* out_adv,
    float* out_wait_probs,
    float* out_own_probs
) {
    JANRI_FFI_TRY
    auto* eng = static_cast<TorchEngineImpl*>(handle);
    const size_t num_devs = 1 + eng->replicas.size();
    if (num_devs <= 1 || B < static_cast<int64_t>(num_devs) * 2) {
        forward_infer_slice_on_device(
            eng, B, 0,
            pub_sp, pub_gl, delta_w, legal_masks,
            out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
            out_wait_probs, out_own_probs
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
                    pub_sp, pub_gl, delta_w, legal_masks,
                    out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
                    out_wait_probs, out_own_probs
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
            pub_sp, pub_gl, delta_w, legal_masks,
            out_logits, out_log_probs, out_probs, out_v_dp, out_adv,
            out_wait_probs, out_own_probs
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


} // extern "C"
