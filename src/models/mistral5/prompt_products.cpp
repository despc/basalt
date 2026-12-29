#include "models/mistral5/prompt.hpp"
#include "models/mistral5/idle_kv_recycle.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mx8_dense.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/pass_plan.hpp"
#include "models/mistral5/prompt_peer_ping.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mx = basalt::prefill::mxfp8;

mx::Product PromptPath::one(const Mx8& m, const void* act, int rows) const {
    mx::Product p;
    p.base = m.w;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.n = 1;
    p.act = act;
    p.act_rows = rows;
    p.bounds = bounds1_;
    p.blk_off = blk1_;
    p.blocks = mx::max_blocks(rows, 1);
    return p;
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st, void* planes) {
    if (!planes) planes = y == w_->upd ? out_act_ : act_;
    if (x) mx::quantize_tokens(x, rows, m.K, m.K, planes, st);
    mx8_planes(m, planes, rows, y, st);
}

void PromptPath::gdp_input(const GdpWeights& g, const uint16_t* xa, int rows, float* proj, float* ab, int64_t ld,
                           cudaStream_t st) {
    // The decay records can reuse the MXFP8 planes once the input projection has read them.
    mx8_planes(g.in, xa + rows * g.in.K, rows, proj, st);
    gemm_xb(g.ab.w, g.ab.rows, g.ab.K, xa, rows, ab, ld, false, st);
}

void PromptPath::mx8_planes(const Mx8& m, const void* planes, int rows, float* y, cudaStream_t st) {
    const mx::DenseOut d{m.w, m.rows, y, m.rows};
    if (m.paired) {
        if (!mx::dense_paired_fits(m.K, d))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 weight did not fit dense_paired");
        mx::dense_paired(d, m.K, planes, rows, false, st);
        return;
    }
    if (mx::dense_fits(m.K, &d, 1)) {
        mx::dense(&d, 1, m.K, planes, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product p = one(m, planes, rows);
    p.dst = y;
    p.ld_dst = m.rows;
    mx::run(p, st);
}

void PromptPath::mlp(const Mx8& up, const Mx8& down, int rows, float* y, cudaStream_t st) {
    if (!up.paired && mx::dense_relu2_fits(up.K, up.w, up.rows, eb_.xq_h)) {
        mx::dense_relu2_mxfp8(up.w, up.rows, up.K, input_planes(), rows, m_.geo().clamp, eb_.xq_h, st);
    } else {
        plan_rows(rows, st);
        mx::Product u = one(up, input_planes(), rows);
        u.relu2_act = eb_.xq_h;   // H [rows][up.rows] in MXFP8 planes straight from the product
        u.relu2_rows = rows;
        u.relu2_cap = m_.geo().clamp;
        mx::run(u, st);
    }
    const mx::DenseOut dd{down.w, down.rows, y, down.rows};
    if (down.paired) {
        if (!mx::dense_paired_fits(down.K, dd))
            throw std::runtime_error("mistral5 prompt: paired MXFP8 down weight did not fit dense_paired");
        mx::dense_paired(dd, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    if (mx::dense_fits(down.K, &dd, 1)) {
        mx::dense(&dd, 1, down.K, eb_.xq_h, rows, false, st);
        return;
    }
    plan_rows(rows, st);
    mx::Product d = one(down, eb_.xq_h, rows);
    d.dst = y;
    d.ld_dst = down.rows;
    mx::run(d, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, act_, (int64_t) rows * K, st);
    gemm_xb(w, n_out, K, act_, rows, y, ld_y, false, st);
}

// y [rows][ld_y] (+)= x [rows][K] . w^T on the BF16 tensor cores, FP32 accumulation.
void PromptPath::gemm_xb(const uint16_t* w, int64_t n_out, int64_t K, const uint16_t* x, int rows, float* y, int64_t ld_y,
                         bool accumulate, cudaStream_t st) {
    const cublasHandle_t h = (cublasHandle_t) blas_;
    // after the stream, which resets a handle to the default pool this model's start shrinks (blas_own_workspaces)
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, beta = accumulate ? 1.0f : 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          x, CUDA_R_16BF, (int) K, &beta, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::route(const uint16_t* x_hi, const uint16_t* x_lo, int rows, const uint16_t* router, const float* bias,
                       const bk::RouterArgs& ra, const uint16_t* lat_down, float* rlog, int32_t* ids, float* rw,
                       float* lat, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int64_t E = g.n_embd;
    // A kernel's first load can wait for the copy stream. Submit the dense blocks first, then
    // stage the first layer alongside their execution and the router's products.
    if (first_pending_) {
        std::string err;
        if (!issue(0, rows, st, err)) throw std::runtime_error(err);
        first_pending_ = false;
    }
    gemm_xb(lat_down, g.n_latent, E, x_hi, rows, lat, g.n_latent, false, st);
    gemm_xb(router, g.n_expert, E, x_hi, rows, rlog, g.n_expert, false, st);
    gemm_xb(router, g.n_expert, E, x_lo, rows, rlog, g.n_expert, true, st);
    bk::router_select(rlog, bias, rows, ra, ids, rw, st);
}

size_t ExpertBufs::hidden_bytes(const Geometry& g, int rows) {
    return std::max(mx::act_bytes((int64_t) rows * g.n_used, g.n_ff_exp), mx::act_bytes(rows, g.n_ff));
}

void expert_products(const Geometry& g, const ExpertBufs& b, const unsigned long long* up_blobs,
                     const unsigned long long* dn_blobs, const void* xq_lat, int64_t lat_rows, const int32_t* ids, int rows,
                     int64_t max_pairs, float* out, cudaStream_t st, bool colmajor_down, bool down_sectors,
                     const float* rw) {
    const int NE = g.n_expert, LT = g.n_latent, F = g.n_ff_exp;
    bk::moe_sort(ids, rows, g.n_used, NE, b.sort_scr, b.bounds, b.tok, b.dst, nullptr, st);
    mx::plan_blocks_w4(b.bounds, NE, b.blk, st);
    mx::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
    up.blobs = up_blobs;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.act = xq_lat;
    up.act_rows = lat_rows;
    up.bounds = b.bounds;
    up.blk_off = b.blk;
    up.blocks = mx::max_blocks_w4(max_pairs, NE);
    up.ids = b.tok;
    up.w_mxfp4 = true;
    up.relu2_act = b.xq_h;   // the squared ReLU rounded to MXFP8 in the product's epilogue: H never lands in FP32
    up.relu2_rows = max_pairs;
    up.relu2_cap = g.clamp;
    mx::run(up, st);
    mx::Product dn = up;
    dn.relu2_act = nullptr;
    dn.colmajor_w4 = colmajor_down;
    dn.down_sectors = down_sectors;
    dn.blobs = dn_blobs;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.act = b.xq_h;
    dn.act_rows = max_pairs;
    dn.ids = nullptr;
    dn.dst_ids = b.dst;
    if (rw) {
        cudaMemsetAsync(out, 0, (size_t) rows * (size_t) LT * sizeof(float), st);
        dn.dst_tok = b.tok;
        dn.dst_weights = rw;
    }
    dn.dst = out;
    dn.ld_dst = LT;
    mx::run(dn, st);
}

void PromptPath::quantize_latent(const float* lat, int rows, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    mx::quantize_tokens(lat, rows, LT, LT, route_act_, st);
}

void PromptPath::peer_experts_run(int l, const float* lat, const int32_t* ids, const float* rw, int rows, float* out,
                                  cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent;
    const int64_t n_pairs = (int64_t) rows * k;
    core::ExpertTier* tier = m_.tier();
    const size_t n_peers = peer_shares_.size();

    if (cudaMemcpyAsync(peer_ids_h_, ids, (size_t) n_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaEventRecord(peer_ev_, st) != cudaSuccess || cudaEventSynchronize(peer_ev_) != cudaSuccess) {
        throw std::runtime_error("mistral5 prompt peer-compute: failed to read routing ids");
    }

    const int8_t* cmap = peer_card_map_.data() + (size_t) l * NE;
    int32_t cnt[512] = {};
    int32_t off[512] = {};
    for (int64_t p = 0; p < n_pairs; ++p) {
        const int32_t e = peer_ids_h_[p];
        if (e >= 0 && e < NE && cmap[e] >= 0) {
            ++cnt[e];
            peer_ids_local_h_[p] = -1;
        } else {
            peer_ids_local_h_[p] = e;
        }
    }
    int32_t cur = 0;
    for (int e = 0; e < NE; ++e) {
        off[e] = cur;
        cur += cnt[e];
        cnt[e] = 0;
    }
    for (int64_t p = 0; p < n_pairs; ++p) {
        const int32_t e = peer_ids_h_[p];
        if (e >= 0 && e < NE && cmap[e] >= 0) {
            const int32_t pos = off[e] + cnt[e]++;
            peer_tok_buf_[(size_t) pos] = (int32_t) (p / k);
            peer_pair_buf_[(size_t) pos] = (int32_t) p;
        }
    }

    std::vector<std::vector<prefill::PeerShare::Expert>> pex(n_peers);
    for (int e = 0; e < NE; ++e) {
        if (cnt[e] == 0) continue;
        const int c = cmap[e];
        prefill::PeerShare::Expert ex;
        ex.blob = tier->locate(l, e).peer;
        ex.on_peer = true;
        ex.tok = peer_tok_buf_.data() + off[e];
        ex.pair = peer_pair_buf_.data() + off[e];
        ex.n = cnt[e];
        pex[(size_t) c].push_back(ex);
    }

    if (cudaMemcpyAsync(peer_ids_d_, peer_ids_local_h_, (size_t) n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess)
        throw std::runtime_error("mistral5 prompt peer-compute: failed to upload local ids");

    const bk::NativeExpertLayout NL = bk::native_expert_layout(39, 39, LT, g.n_ff_exp);
    prefill::PeerShare::Layer PL;
    PL.gu_type = 39;
    PL.d_type = 39;
    PL.gateless = true;
    PL.zero_copy = true;
    PL.down_off = NL.down_off;
    PL.act_quant = [cap = g.clamp, F = g.n_ff_exp](const float* up, void* hq, const prefill::PeerShare::Launch& ln, void* s) {
        prefill::mmq::relu2_clamped_quantize(up, hq, 39, ln.rows, F, cap, s);
    };

    std::fill(peer_active_.begin(), peer_active_.end(), (uint8_t) 0);
    // Launch slowest peers (Volta) first so their transfers/kernels overlap with Blackwell peer and main GPU.
    for (size_t ci = n_peers; ci-- > 0;) {
        if (pex[ci].empty()) continue;
        peer_red_[ci].w_main = rw;
        peer_red_[ci].w_count = n_pairs;
        peer_red_[ci].acc_dst = out + (size_t) (ci + 1) * (size_t) rows * (size_t) LT;
        peer_red_[ci].force = true;
        peer_red_[ci].active = false;
        std::string serr;
        if (!peer_shares_[ci]->run(PL, lat, rows, pex[ci], nullptr, st, serr, &peer_red_[ci]))
            throw std::runtime_error("mistral5 prompt peer-compute: " + serr);
        peer_active_[ci] = 1;
    }

    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = tier && tier->fmt(l).sparse_down;
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, peer_ids_d_,
                    rows, n_pairs, out, st, colmajor_dn, tier && tier->fmt(l).down_sectors, rw);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

void PromptPath::peer_finish(int rows, float* out, const float* lat_norm, float eps, float* latn, cudaStream_t st) {
    const int LT = m_.geo().n_latent;
    const int64_t n = (int64_t) rows * LT;
    for (size_t c = 0; c < peer_shares_.size(); ++c) {
        if (!peer_active_[c]) continue;
        std::string serr;
        if (!peer_shares_[c]->join(st, serr))
            throw std::runtime_error("mistral5 prompt peer-compute join: " + serr);
        bk::add_inplace(out, out + (size_t) (c + 1) * (size_t) n, n, st);
        peer_active_[c] = 0;
    }
    bk::rms_norm_rows(out, lat_norm, rows, LT, eps, latn, st);
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st, bool lat_ready,
                         const float* rw) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert;
    if (!lat_ready) quantize_latent(lat, rows, st);
    if (peer_compute_ && rw != nullptr) return peer_experts_run(l, lat, ids, rw, rows, out, st);
    if (staging_ && routed_) return experts_routed(l, lat, ids, rows, out, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l % banks_], 0);
    const bool colmajor_dn = m_.tier() && m_.tier()->fmt(l).sparse_down;
    expert_products(g, eb_, reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE),
                    reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE), route_act_, rows, ids, rows,
                    (int64_t) rows * g.n_used, out, st, colmajor_dn, m_.tier() && m_.tier()->fmt(l).down_sectors);
    if (l == 0) pass_rows_ += rows;
    if (staging_ && !hold_ && l + 1 == g.n_moe && pass_timed_ && cudaEventRecord(pass_ev_[1], st) == cudaSuccess) timed_rows_ = pass_rows_;
    if (staging_ && !hold_) {
        cudaEventRecord(done_[l % banks_], st);   // only the last chunk releases the layer's staging
        // Let the first sort and products launch before another transfer can block their first use.
        if (l + 1 < g.n_moe) {
            std::string err;
            if (!issue(l + 1, rows, st, err)) throw std::runtime_error(err);
        }
    }
}

bool PromptPath::prepare_idx_panels(const SdsaCache& c, int64_t pos_end, const float* qf, int rows, int heads,
                                    uint32_t*& k_panels, float*& q_panels, cudaStream_t st) {
    k_panels = nullptr;
    q_panels = nullptr;
    const Geometry& g = m_.geo();
    const int n_panel = (rows / 32) * 32;
    if (!began_ || heads != 4 || g.idx_dim != kIdxDim || n_panel <= 0 || pos_end <= g.top_k || pos_end > INT32_MAX)
        return false;
    const auto align256_b = [](size_t b) { return (std::max<size_t>(b, 16) + 255) & ~(size_t) 255; };
    const size_t key_bytes = idx_panel_key_bytes((int) pos_end);
    const size_t key_aligned = align256_b(key_bytes);
    const size_t q_bytes = idx_panel_query_bytes(n_panel);
    const size_t go_bytes =
        (size_t) w_->R * (size_t) std::max<int64_t>(g.gdp.out_cols(), (int64_t) heads * g.idx_dim) * 4u;
    if (key_aligned + q_bytes > go_bytes) return false;
    // w_->go is dead once idx_prepare finishes, but verify qf does not overlap [w_->go, w_->go + go_bytes).
    const uintptr_t go0 = reinterpret_cast<uintptr_t>(w_->go), go1 = go0 + go_bytes;
    const uintptr_t qf0 = reinterpret_cast<uintptr_t>(qf);
    const uintptr_t qf1 = qf0 + (size_t) rows * (size_t) heads * (size_t) g.idx_dim * 4u;
    if (qf0 < go1 && qf1 > go0) return false;
    k_panels = reinterpret_cast<uint32_t*>(w_->go);
    q_panels = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(w_->go) + key_aligned);
    if (((uintptr_t) k_panels & 15u) != 0 || ((uintptr_t) q_panels & 15u) != 0 || ((uintptr_t) qf & 15u) != 0) {
        k_panels = nullptr;
        q_panels = nullptr;
        return false;
    }
    idx_panels(c, (int) pos_end, qf, n_panel, k_panels, q_panels, st);
    return true;
}

}  // namespace basalt::models::mistral5
