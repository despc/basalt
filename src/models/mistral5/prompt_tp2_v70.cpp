// src/models/mistral5/prompt_tp2_v70.cpp - (Lapilli, V100) TP=2 prompt prefill on two Volta GPUs using FP16 tensor cores
// (prefill::v70::direct_products, narrow_product, experts) and deterministic P2P/host FP32 all-reduce.
#include "models/mistral5/prompt.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/tp_prompt_coord.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/tp_allreduce.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/direct_product_v70.hpp"
#include "basalt/prefill/moe_v70.hpp"
#include "basalt/prefill/narrow_product_v70.hpp"
#include "models/mistral5/kernels/prefill_tp2_ops.hpp"
#include "models/mistral5/kernels/prompt_v70.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace v70 = basalt::prefill::v70;

namespace {

constexpr int kTypeMxfp4 = 39;
constexpr int kV70TpMaxChunk = 6144;
constexpr int kV70TpMinChunk = 256;
constexpr int64_t kScoreCapFloats = 16ll * 1024 * 1024;   // 64 MiB per card

[[noreturn]] void failed(const std::string& what) { throw std::runtime_error("mistral5 tp2 prompt (V100): " + what); }
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) failed(std::string(what) + ": " + cudaGetErrorString(e));
}

v70::DirectMatrix matrix_v70(const Mx8& m, void* y, float scale = 1.0f, float relu2_cap = 0.0f) {
    if (!m.v70) failed("an MXFP8 matrix is not in a V100's order");
    return {m.w, y, m.rows, m.rows, scale, m.top, relu2_cap};
}

void few_rows_v70(const Bf16& w, const uint16_t* x, int rows, float* y, int64_t ld, cudaStream_t st,
                  float scale = 1.0f, bool add = false) {
    constexpr int64_t kTile = 64;
    const int parts = w.rows % kTile == 0 && w.rows <= v70::kNarrowRows ? 1 : 2;
    const int64_t n = parts == 1 ? w.rows : (w.rows + 2 * kTile - 1) / (2 * kTile) * kTile, second = w.rows - n;
    if (second < 0 || (add && parts * n > w.rows))
        failed("no product by a bf16 matrix of " + std::to_string(w.rows) + " rows");
    const void* const ws[2] = {w.w, w.w + second * w.K};
    float* const ys[2] = {y, y + second};
    for (int p = 0; p < parts; ++p)
        if (!v70::narrow_takes(n, w.K, ld) || !v70::narrow_takes(v70::NarrowForm::BF16, x, ws[p], ys[p]))
            failed("no product by a bf16 matrix of " + std::to_string(w.rows) + " x " + std::to_string(w.K));
    v70::narrow_product(v70::NarrowForm::BF16, x, ws, ys, parts, rows, n, w.K, ld, st, scale, add);
}

struct V70Bump {
    uint8_t* base = nullptr;
    size_t at = 0;
    void* alloc(size_t bytes) {
        at = (at + 255) & ~(size_t) 255;
        void* p = base ? base + at : nullptr;
        at += bytes;
        return p;
    }
};

struct V70Rank {
    void* arena = nullptr;
    size_t arena_bytes = 0;

    float* streams = nullptr;     // [R][kStreams][E]
    float* xa = nullptr;          // [R][E]
    float* xf = nullptr;          // [R][E]
    float* xr = nullptr;          // [R][E]
    float* upd = nullptr;         // [R][E]
    float* proj = nullptr;        // [R][max(gdp_in, qkv, 2*E)]
    float* history = nullptr;     // gdp_conv_prompt history
    float* ab = nullptr;          // [R][lab]
    float* go = nullptr;          // [R][max(gdp_out, qd, E)]
    float* iq = nullptr;          // [R][H * idx_dim]
    float* qf = nullptr;          // [R][H * idx_dim]
    float* qw = nullptr;          // [R][H]
    float* kw = nullptr;          // [R][kwr]
    float* scores = nullptr;      // [kScoreCapFloats]
    int32_t* sel = nullptr;       // [R][top_k]
    void* top_scr = nullptr;      // idx_topk scratch
    float* rlog = nullptr;        // [R][NE]
    int32_t* ids = nullptr;       // [R][k]
    float* rw = nullptr;          // [R][k]
    int32_t* tok = nullptr;       // [R][k]
    int32_t* map = nullptr;       // [R][k]
    float* lat = nullptr;         // [R][LT]
    float* ex_rows = nullptr;     // [R * k][LT]
    uint16_t* x16 = nullptr;      // [R][max(2*E, qd, gdp_out)]
    uint16_t* h16 = nullptr;      // [R][max(n_ff, n_ff_exp)]
    uint16_t* lat16 = nullptr;    // [R][LT]
    uint16_t* lat16_half = nullptr; // [R][LT / 2]
    int32_t* io = nullptr;        // [2][R]

    // Host pinned lists for MoE routing on this rank's worker thread
    int32_t* h_ids = nullptr;     // [R * k]
    int32_t* h_tok = nullptr;     // [R * k]
    int32_t* h_map = nullptr;     // [R * k]
    cudaEvent_t chosen = nullptr;
    cudaEvent_t staged = nullptr;
    cudaEvent_t mtp_staged = nullptr;

    struct ExpertRun {
        const uint8_t* blob;
        int64_t first;
        int32_t n;
    };
    std::vector<ExpertRun> runs;
    std::vector<int64_t> next;
    v70::Group group;
    int64_t hidden_rows = 0;

    // 64-row zero-padded copies of b.gdp.ab (48 -> 64 rows) so narrow_product runs on FP16 tensor cores
    uint16_t* ab_pad_buf = nullptr;
    std::vector<Bf16> ab_pad;   // indexed by block index
};

template <class A>
void lay_v70_rank(const Mistral5Model& m, int R, V70Rank& rk, A&& a) {
    const Geometry& g = m.local_geo();
    const GdpShape& gs = g.gdp;
    const int64_t E = g.n_embd, LT = g.n_latent, NE = g.n_expert, k = g.n_used;
    const int64_t qd = (int64_t) g.n_head * g.head_dim;
    const int64_t gdp_in = gs.conv_cols() + gs.out_cols();
    const int64_t qkv_rows = qd + 2 * g.head_dim;
    const int64_t proj_cols = std::max({gdp_in, qkv_rows, 2 * E});
    const int64_t go_cols = std::max<int64_t>({(int64_t) gs.out_cols(), qd, E});
    const int64_t lab = (int64_t) gs.heads * (1 + gs.n) + (int64_t) gs.heads * gs.rec_n();
    const int64_t H = g.idx_heads, id = g.idx_dim, kwr = ((id + H + 15) / 16) * 16;
    const int64_t h16_cols = std::max<int64_t>(g.n_ff, g.n_ff_exp);
    const int64_t x16_cols = std::max<int64_t>({2 * E, qd, (int64_t) gs.out_cols()});

    auto f = [&](size_t n) { return static_cast<float*>(a(n * sizeof(float))); };
    auto i32 = [&](size_t n) { return static_cast<int32_t*>(a(n * sizeof(int32_t))); };
    auto u16 = [&](size_t n) { return static_cast<uint16_t*>(a(n * sizeof(uint16_t))); };

    rk.streams = f((size_t) R * kStreams * E);
    rk.xa = f((size_t) R * E);
    rk.xf = f((size_t) R * E);
    rk.xr = f((size_t) R * E);
    rk.upd = f((size_t) R * E);
    rk.proj = f((size_t) R * proj_cols);
    rk.history = f((size_t) gs.history_floats(R));
    rk.ab = f((size_t) R * lab);
    rk.go = f((size_t) R * go_cols);
    rk.iq = f((size_t) R * H * id);
    rk.qf = f((size_t) R * H * id);
    rk.qw = f((size_t) R * H);
    rk.kw = f((size_t) R * kwr);
    rk.scores = f((size_t) kScoreCapFloats);
    rk.sel = i32((size_t) R * g.top_k);
    rk.top_scr = a(std::max<size_t>(idx_topk_scratch_bytes(R, g.top_k, m.context()), 256));
    rk.rlog = f((size_t) R * NE);
    rk.ids = i32((size_t) R * k);
    rk.rw = f((size_t) R * k);
    rk.tok = i32((size_t) R * k);
    rk.map = i32((size_t) R * k);
    rk.lat = f((size_t) R * LT);
    rk.ex_rows = f((size_t) R * k * LT);
    rk.x16 = u16((size_t) R * x16_cols);
    rk.h16 = u16((size_t) R * h16_cols);
    rk.lat16 = u16((size_t) R * LT);
    rk.lat16_half = u16((size_t) R * (LT / 2));
    rk.io = i32((size_t) 2 * R);
    rk.hidden_rows = (int64_t) R * h16_cols / g.n_ff_exp;
}

}  // namespace

struct TpPromptV70 {
    V70Rank rk[2];
    int32_t* io_h = nullptr;      // [2 * kV70TpMaxChunk]
    int32_t* mtp_io_h = nullptr;  // [2 * verify_rows]
    int rows = 0;
    bool told = false;
};

void TpPromptPath::destroy_v70() {
    if (!v70_) return;
    TpWorker& worker = m_.tp_worker();
    auto free_rk = [](V70Rank& rk) {
        if (rk.arena) { cudaFree(rk.arena); rk.arena = nullptr; rk.arena_bytes = 0; }
        if (rk.ab_pad_buf) { cudaFree(rk.ab_pad_buf); rk.ab_pad_buf = nullptr; }
        rk.ab_pad.clear();
        if (rk.h_ids) { cudaFreeHost(rk.h_ids); rk.h_ids = rk.h_tok = rk.h_map = nullptr; }
        if (rk.chosen) { cudaEventDestroy(rk.chosen); rk.chosen = nullptr; }
        if (rk.staged) { cudaEventDestroy(rk.staged); rk.staged = nullptr; }
        if (rk.mtp_staged) { cudaEventDestroy(rk.mtp_staged); rk.mtp_staged = nullptr; }
    };
    worker.run_pair([&] { free_rk(v70_->rk[0]); }, [&] { free_rk(v70_->rk[1]); });
    bk::tp_sync_free(&m_.tp_pf(0));
    if (v70_->io_h) { cudaFreeHost(v70_->io_h); v70_->io_h = nullptr; }
    if (v70_->mtp_io_h) { cudaFreeHost(v70_->mtp_io_h); v70_->mtp_io_h = nullptr; }
    delete v70_;
    v70_ = nullptr;
    rows_ = 0;
    began_ = false;
}

bool TpPromptPath::begin_v70(int rows, bool& windows, std::string& err) {
    windows = false;
    TpExpertStore* ex = m_.tp_experts();
    const Geometry& g = m_.local_geo();
    // V100 TP=2 prefill assumes 100% resident experts across the two cards (no host staging).
    if (!ex || ex->ram_bytes() > 0 ||
        !v70::supported_gateless(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp, g.clamp)) {
        windows = true;
        return true;
    }
    const int want = std::min(kV70TpMaxChunk, std::max(kV70TpMinChunk, ((rows + 255) / 256) * 256));
    if (began_ && v70_ && v70_->rows >= std::min(rows, kV70TpMaxChunk)) return true;
    destroy_v70();

    TpWorker& worker = m_.tp_worker();
    bool s0 = false, s1 = false;
    worker.run_pair([&] { s0 = cudaStreamSynchronize(m_.stream(0)) == cudaSuccess; },
                    [&] { s1 = cudaStreamSynchronize(m_.stream(1)) == cudaSuccess; });
    if (!s0 || !s1 || !ex->prompt_begin(m_.stream(0), m_.stream(1), worker, err)) {
        if (err.empty()) err = "tensor-mode V100 prompt stream sync failed";
        return false;
    }
    worker.run_pair([&] { cudaStreamSynchronize(m_.stream(0)); }, [&] { cudaStreamSynchronize(m_.stream(1)); });

    int R = want;
    const uint64_t floor = ex->free_floor() + (64ull << 20);
    for (;;) {
        V70Bump b;
        V70Rank dummy;
        lay_v70_rank(m_, R, dummy, [&](size_t n) { return b.alloc(n); });
        const int sync_elems = (int) std::min<int64_t>((int64_t) R * g.n_latent, 1048576);
        const int64_t sl_elems = (int64_t) R * g.n_embd;
        const uint64_t need = (uint64_t) b.at + (uint64_t) sync_elems * 4 * 5 + (uint64_t) sl_elems * 6 + (32ull << 20);
        size_t f0 = 0, t0 = 0, f1 = 0, t1 = 0;
        worker.run_pair([&] { cudaMemGetInfo(&f0, &t0); }, [&] { cudaMemGetInfo(&f1, &t1); });
        if (f0 > floor + need && f1 > floor + need) break;
        if (R <= kV70TpMinChunk) {
            basalt::log::warn("basalt mistral5", "gpu-mode tensor (V100): insufficient VRAM for prompt chunks, using windows");
            windows = true;
            return true;
        }
        R = std::max(kV70TpMinChunk, R / 2);
    }

    v70_ = new TpPromptV70();
    v70_->rows = R;

    const int sync_elems = (int) std::min<int64_t>((int64_t) R * g.n_latent, 1048576);
    const int64_t sl_elems = (int64_t) R * g.n_embd;
    if (!bk::tp_sync_alloc(&m_.tp_pf(0), m_.device(0), m_.device(1), sync_elems, sl_elems, m_.tp_link(), err,
                           /*sliced_f32=*/true)) {
        destroy_v70();
        windows = true;
        return true;
    }

    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);

    bool ok0 = false, ok1 = false;
    auto alloc_rk = [&](int rank, V70Rank& rk) -> bool {
        V70Bump sz;
        lay_v70_rank(m_, R, rk, [&](size_t n) { return sz.alloc(n); });
        if (cudaMalloc(&rk.arena, sz.at) != cudaSuccess) { cudaGetLastError(); return false; }
        rk.arena_bytes = sz.at;
        V70Bump b{static_cast<uint8_t*>(rk.arena), 0};
        lay_v70_rank(m_, R, rk, [&](size_t n) { return b.alloc(n); });
        // Zero-pad b.gdp.ab (< 64 rows) to 64 rows once so narrow_product uses FP16 tensor cores
        const auto& blks = m_.blocks(rank);
        rk.ab_pad.assign(blks.size(), Bf16{});
        int n_pad = 0;
        for (const BlockWeights& bw : blks)
            if (bw.b.kind == Kind::Gdp && bw.gdp.ab.rows > 0 && bw.gdp.ab.rows < 64) ++n_pad;
        if (n_pad > 0) {
            const size_t one_elems = 64u * (size_t) g.n_embd;
            if (cudaMalloc(&rk.ab_pad_buf, (size_t) n_pad * one_elems * 2) == cudaSuccess) {
                cudaMemset(rk.ab_pad_buf, 0, (size_t) n_pad * one_elems * 2);
                int idx = 0;
                for (size_t bi = 0; bi < blks.size(); ++bi) {
                    const BlockWeights& bw = blks[bi];
                    if (bw.b.kind == Kind::Gdp && bw.gdp.ab.rows > 0 && bw.gdp.ab.rows < 64) {
                        uint16_t* dst = rk.ab_pad_buf + (size_t) idx++ * one_elems;
                        cudaMemcpy(dst, bw.gdp.ab.w, (size_t) bw.gdp.ab.rows * (size_t) bw.gdp.ab.K * 2,
                                   cudaMemcpyDeviceToDevice);
                        rk.ab_pad[bi] = Bf16{dst, 64, bw.gdp.ab.K};
                    }
                }
            } else {
                cudaGetLastError();
            }
        }
        const size_t pairs = (size_t) R * (size_t) g.n_used;
        if (cudaHostAlloc((void**) &rk.h_ids, pairs * 3 * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        rk.h_tok = rk.h_ids + pairs;
        rk.h_map = rk.h_tok + pairs;
        if (cudaEventCreateWithFlags(&rk.chosen, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&rk.staged, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&rk.mtp_staged, cudaEventDisableTiming) != cudaSuccess)
            return false;
        rk.next.resize((size_t) g.n_expert);
        rk.group.down_at = L.down_off;
        rk.group.gu_type = rk.group.d_type = kTypeMxfp4;
        rk.group.relu2_cap = g.clamp;
        rk.group.embd = g.n_latent;
        rk.group.ff = g.n_ff_exp;
        return true;
    };
    worker.run_pair([&] { ok0 = alloc_rk(0, v70_->rk[0]); }, [&] { ok1 = alloc_rk(1, v70_->rk[1]); });
    if (!ok0 || !ok1 ||
        cudaHostAlloc((void**) &v70_->io_h, (size_t) 2 * R * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &v70_->mtp_io_h, (size_t) 2 * m_.verify_rows() * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        destroy_v70();
        windows = true;
        return true;
    }

    rows_ = R;
    began_ = true;
    if (!v70_->told) {
        v70_->told = true;
        basalt::log::info("basalt mistral5", "tensor-mode prompt path (V100): chunks of %d rows, FP16 tensor cores, %.0f MiB/card",
                          R, (double) v70_->rk[0].arena_bytes / 1048576.0);
    }
    return true;
}

bool TpPromptPath::run_pass_v70(Session& sess, const int32_t* tokens, int& rows, int64_t pos0,
                                const std::function<bool()>& stop_fn, bool& windows, std::string& err) {
    if (!begin_v70(rows, windows, err)) return false;
    if (windows) return true;

    const int R = v70_->rows;
    const int nr = std::min(rows, R);
    rows = nr;

    const Geometry& g = m_.local_geo();
    const GdpShape& gs = g.gdp;
    const int E = g.n_embd, LT = g.n_latent, half_lt = LT / 2, k = g.n_used, NE = g.n_expert;
    const float eps = g.rms_eps;
    const int64_t kb = sess.keys_of(pos0 + nr - 1);
    const int vr = m_.verify_rows();
    const TpExpertStore* ex = m_.tp_experts();

    // Stage tokens & positions
    m_.tp_worker().run_pair([&] { cudaEventSynchronize(v70_->rk[0].staged); cudaEventSynchronize(v70_->rk[0].mtp_staged); },
                            [&] { cudaEventSynchronize(v70_->rk[1].staged); cudaEventSynchronize(v70_->rk[1].mtp_staged); });
    for (int i = 0; i < nr; ++i) {
        v70_->io_h[i] = tokens[i];
        v70_->io_h[R + i] = (int32_t) (pos0 + i);
    }
    v70_->mtp_io_h[0] = tokens[0];
    v70_->mtp_io_h[vr] = (int32_t) (pos0 - 1);

    auto stage_rank = [&](int r) {
        V70Rank& rk = v70_->rk[r];
        const cudaStream_t st = m_.stream(r);
        cudaMemcpyAsync(rk.io, v70_->io_h, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(rk.io + R, v70_->io_h + R, (size_t) nr * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(rk.staged, st);
        embed_streams(m_.embedding(), rk.io, nr, E, rk.streams, st);
    };
    m_.tp_worker().run_pair([&] { stage_rank(0); }, [&] { stage_rank(1); });

    auto run_rank = [&](int rank, const std::function<bool()>& sync_stop, std::string& er) -> bool {
        V70Rank& rk = v70_->rk[rank];
        const cudaStream_t st = m_.stream(rank);
        const bk::TpSync& sync = m_.tp_pf(rank);
        const auto& blocks = m_.blocks(rank);
        const auto& caches = rank == 0 ? sess.caches_ : sess.r1_.caches;
        float* rgs = rank == 0 ? sess.gs_ : sess.r1_.gs;
        float* rgconv = rank == 0 ? sess.gconv_ : sess.r1_.gconv;
        float* rh_last = rank == 0 ? sess.h_last_ : sess.r1_.h_last;
        const SdsaCache& mc = rank == 0 ? sess.mtp_cache_ : sess.r1_.mtp_cache;
        const int32_t* pos = rk.io + R;
        const bool prof = rank == 0 && std::getenv("BASALT_V70_PROF") && std::getenv("BASALT_V70_PROF")[0] == '1';
        double t_mlp = 0, t_gdp_gemm = 0, t_gdp_scan = 0, t_sdsa_gemm = 0, t_sdsa_attn = 0;
        double t_ar_attn = 0, t_route = 0, t_sh = 0, t_sort = 0, t_exp = 0, t_ar_lat = 0, t_ar_ffn = 0, t_mtp = 0;
        cudaEvent_t pe0 = nullptr, pe1 = nullptr;
        if (prof) {
            cudaEventCreate(&pe0);
            cudaEventCreate(&pe1);
        }
        auto pmark = [&](double& acc) {
            if (!prof) return;
            cudaEventRecord(pe1, st);
            cudaEventSynchronize(pe1);
            float ms = 0;
            cudaEventElapsedTime(&ms, pe0, pe1);
            acc += ms;
            cudaEventRecord(pe0, st);
        };
        if (prof) cudaEventRecord(pe0, st);

        try {
            const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
            const int64_t lab = abw + (int64_t) gs.heads * gs.rec_n();
            const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
            const int64_t qd = (int64_t) g.n_head * g.head_dim;
            const int H = g.idx_heads;
            const float head_scale = 1.0f / (std::sqrt((float) g.idx_dim) * std::sqrt((float) H));
            const float attn_scale = 1.0f / std::sqrt((float) g.head_dim);

            auto block_reads = [&](size_t idx, StreamRead (&rd)[2]) -> int {
                if (idx >= blocks.size()) {
                    rd[0] = {m_.readout(rank), m_.output_norm(rank), rk.xa, nullptr, nullptr, nullptr, nullptr};
                    return 1;
                }
                const BlockWeights& nb = blocks[idx];
                if (nb.b.kind == Kind::Mlp) {
                    rd[0] = {nb.ffn.read, nb.ffn_norm, rk.xf, nullptr, nullptr, nullptr, nullptr};
                    return 1;
                }
                if (nb.moe.layer >= 0) {
                    rd[0] = {nb.moe.read, nb.moe.norm, rk.xr, nullptr, nullptr, nullptr, nullptr};
                    rd[1] = {nb.attn.read, nb.attn_norm, rk.xa, nullptr, nullptr, nullptr, nullptr};
                    return 2;
                }
                rd[0] = {nb.attn.read, nb.attn_norm, rk.xa, nullptr, nullptr, nullptr, nullptr};
                return 1;
            };

            auto ar_stream_step = [&](const float* upd, const float* write, const float* retain,
                                      const StreamRead* rds, int nrd) {
                const bool use_fp8 = m_.tp_link() == bk::TpLink::P2P &&
                                     (!std::getenv("BASALT_V70_AR_BF16") || std::getenv("BASALT_V70_AR_BF16")[0] != '1') &&
                                     bk::tp_sliced_fp8_fits(sync, nr, E);
                auto slice_pf = [&](int r0, PfStreamRead (&sr)[2]) {
                    for (int j = 0; j < nrd; ++j) {
                        sr[j] = PfStreamRead{rds[j], nullptr};
                        if (rds[j].out) sr[j].out = rds[j].out + (size_t) r0 * E;
                    }
                };
                if (use_fp8) {
                    bk::TpSlicedFp8 sl = bk::tp_sliced_begin_fp8(upd, nr, E, sync, st);
                    for (int s = 0; s < sl.slices; ++s) {
                        int r0 = 0, sn = 0;
                        bk::tp_sliced_fp8_rows(sl, s, r0, sn);
                        const uint8_t *lc = nullptr, *ls = nullptr, *hc = nullptr, *hs = nullptr;
                        bk::tp_sliced_slice_fp8(sl, s, sync, st, lc, ls, hc, hs);
                        PfStreamRead sr[2];
                        slice_pf(r0, sr);
                        stream_step_fp8_halves_pf(rk.streams + (size_t) r0 * kStreams * E, lc, ls, hc, hs, write,
                                                  retain, g.max_forget, sr, nrd, eps, sn, E, st);
                    }
                    bk::tp_sliced_end_fp8(sl, sync, st);
                } else if (bk::tp_sliced_bf16_fits(sync, nr, E)) {
                    bk::TpSlicedBf16 sl = bk::tp_sliced_begin_bf16(upd, nr, E, sync, st);
                    for (int s = 0; s < sl.slices; ++s) {
                        int r0 = 0, sn = 0;
                        bk::tp_sliced_bf16_rows(sl, s, r0, sn);
                        const uint16_t *lo = nullptr, *hi = nullptr;
                        bk::tp_sliced_slice_bf16(sl, s, sync, st, lo, hi);
                        PfStreamRead sr[2];
                        slice_pf(r0, sr);
                        stream_step_bf16_halves_pf(rk.streams + (size_t) r0 * kStreams * E, lo, hi, write, retain,
                                                   g.max_forget, sr, nrd, eps, sn, E, st);
                    }
                    bk::tp_sliced_end_bf16(sl, sync, st);
                } else {
                    bk::tp_allreduce_f32(upd, rk.upd, nr * E, sync, st);
                    stream_step(rk.streams, rk.upd, nullptr, write, retain, g.max_forget, rds, nrd, eps, nr, E, st);
                }
            };

            // Initial read for block 0
            {
                StreamRead rd[2];
                const int nrd = block_reads(0, rd);
                stream_step(rk.streams, nullptr, nullptr, nullptr, nullptr, g.max_forget, rd, nrd, eps, nr, E, st);
            }

            for (size_t bi = 0; bi < blocks.size(); ++bi) {
                if (sync_stop()) { er = "cancelled"; return false; }
                const BlockWeights& b = blocks[bi];

                // ---- 0. Standalone Dense MLP block (layer 0 FFN) ----
                if (b.b.kind == Kind::Mlp) {
                    v70::rows_f16(rk.xf, rk.x16, (int64_t) nr * E, st);
                    const v70::DirectMatrix u = matrix_v70(b.up, rk.h16, 1.0f, g.clamp);
                    const v70::DirectMatrix d = matrix_v70(b.down, rk.upd, 1.0f / v70::kRelu2Times);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &u, 1, nr, b.up.K, st);
                    v70::direct_products(v70::Blocks::MXFP8, rk.h16, &d, 1, nr, b.down.K, st);
                    pmark(t_mlp);
                    StreamRead nrd[2];
                    const int nn = block_reads(bi + 1, nrd);
                    ar_stream_step(rk.upd, b.ffn.write, b.ffn.retain, nrd, nn);
                    pmark(t_ar_ffn);
                    continue;
                }

                // ---- 0b. Pre-route MoE before attention so D2H(ids) overlaps with GDP/SDSA + ar_attn ----
                const int64_t pairs = (int64_t) nr * k;
                if (b.moe.layer >= 0) {
                    const MoeWeights& mw = b.moe;
                    v70::rows_f16(rk.xr, rk.x16, (int64_t) nr * E, st);
                    few_rows_v70(mw.lat_down, rk.x16, nr, rk.lat, LT, st);
                    few_rows_v70(mw.router, rk.x16, nr, rk.rlog, NE, st);
                    rows_rest(rk.xr, rk.x16, (int64_t) nr * E, st);
                    few_rows_v70(mw.router, rk.x16, nr, rk.rlog, NE, st, 1.0f / kRestTimes, true);
                    bk::RouterArgs ra;
                    ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
                    bk::router_select(rk.rlog, mw.bias, nr, ra, rk.ids, rk.rw, st);
                    ck(cudaMemcpyAsync(rk.h_ids, rk.ids, (size_t) pairs * 4, cudaMemcpyDeviceToHost, st), "moe ids D2H");
                    ck(cudaEventRecord(rk.chosen, st), "moe chosen ev");
                    v70::rows_f16(rk.lat, rk.lat16, (int64_t) nr * LT, st);
                    pmark(t_route);
                }

                // ---- 1. Attention / Mixer (GDP or SDSA) ----
                if (b.b.kind == Kind::Gdp) {
                    const int64_t P = b.gdp.in.rows;
                    v70::rows_f16(rk.xa, rk.x16, (int64_t) nr * E, st);
                    const v70::DirectMatrix in_m = matrix_v70(b.gdp.in, rk.proj);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &in_m, 1, nr, E, st);
                    if (bi < rk.ab_pad.size() && rk.ab_pad[bi].w)
                        few_rows_v70(rk.ab_pad[bi], rk.x16, nr, rk.ab, lab, st);
                    else if (b.gdp.ab.rows >= 64) few_rows_v70(b.gdp.ab, rk.x16, nr, rk.ab, lab, st);
                    else bk::bf16_gemv_fp32_mmvf_multi(rk.xa, E, b.gdp.ab.w, rk.ab, lab, E, abw, nr, st);
                    pmark(t_gdp_gemm);

                    float* gst = rgs + (size_t) b.state * sf;
                    float* cst = rgconv + (size_t) b.state * (gs.conv - 1) * cc;
                    gdp_conv_prompt(rk.proj, P, b.gdp.conv, cst, nr, gs, rk.history, rk.ab, lab, b.gdp.a_log, b.gdp.dt_bias, st);
                    gdp_gram(rk.proj, P, rk.ab, lab, nr, gs, st);
                    gdp_scan_prompt(rk.proj, P, rk.ab, lab, gst, gst, nr, gs, rk.go, st);
                    gdp_gate_norm_f16(rk.go, rk.proj + cc, P, b.gdp.norm, eps, nr, gs, rk.x16, st);
                    pmark(t_gdp_scan);
                    const v70::DirectMatrix out_m = matrix_v70(b.gdp.out, rk.upd);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &out_m, 1, nr, b.gdp.out.K, st);
                    pmark(t_gdp_gemm);
                } else if (b.b.kind == Kind::Sdsa) {
                    const SdsaWeights& s = b.sdsa;
                    const SdsaCache& sc = caches[(size_t) b.state];
                    const int64_t ld = s.qkv.rows, kwr = s.idx_kw.rows;
                    v70::rows_f16(rk.xa, rk.x16, (int64_t) nr * E, st);
                    const v70::DirectMatrix qkv_m = matrix_v70(s.qkv, rk.proj);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &qkv_m, 1, nr, E, st);
                    few_rows_v70(s.idx_kw, rk.x16, nr, rk.kw, kwr, st);
                    bk::layernorm_rows(rk.xa, s.q_norm, s.q_norm_b, nr, E, g.idx_eps, rk.go, st);
                    v70::rows_f16(rk.go, rk.x16, (int64_t) nr * E, st);
                    const v70::DirectMatrix iq_m = matrix_v70(s.idx_q, rk.iq);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &iq_m, 1, nr, E, st);
                    pmark(t_sdsa_gemm);

                    kv_store(rk.proj + qd, rk.proj + qd + g.head_dim, ld, pos, nr, sc, st);
                    idx_prepare(rk.iq, rk.kw, kwr, s.k_norm, s.k_norm_b, g.idx_eps, pos, nr, H, head_scale, sc, rk.qf, rk.qw, st);

                    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(nr, kScoreCapFloats / std::max<int64_t>(kb, 1)));
                    for (int r0 = 0; r0 < nr; r0 += pass) {
                        const int n = std::min(pass, nr - r0);
                        idx_scores(rk.qf + (size_t) r0 * H * g.idx_dim, rk.qw + (size_t) r0 * H, pos + r0, n, H, g.top_k,
                                   sc, kb, rk.scores, kb, st);
                        idx_topk(rk.scores, kb, pos + r0, n, g.top_k, kb, rk.sel + (size_t) r0 * g.top_k, rk.top_scr, st);
                    }
                    sdsa_attend_rows(rk.proj, ld, pos, rk.sel, nr, g.n_head, g.top_k, attn_scale, sc, rk.go, st);
                    v70::rows_f16(rk.go, rk.x16, (int64_t) nr * qd, st);
                    pmark(t_sdsa_attn);
                    const v70::DirectMatrix out_m = matrix_v70(s.out, rk.upd);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &out_m, 1, nr, s.out.K, st);
                    pmark(t_sdsa_gemm);
                }

                // All-reduce mixer update and step residual streams
                if (b.moe.layer < 0) {
                    StreamRead nrd[2];
                    const int nn = block_reads(bi + 1, nrd);
                    ar_stream_step(rk.upd, b.attn.write, b.attn.retain, nrd, nn);
                    pmark(t_ar_attn);
                    continue;
                }
                {
                    const StreamRead ffn_rd{b.ffn.read, b.ffn_norm, rk.xf, nullptr, nullptr, nullptr, nullptr};
                    ar_stream_step(rk.upd, b.attn.write, b.attn.retain, &ffn_rd, 1);
                }
                pmark(t_ar_attn);

                // ---- 2. MoE (routed ids already D2H'd before attention; run shared + resident experts) ----
                {
                    const MoeWeights& mw = b.moe;
                    // 2b. Shared expert
                    v70::rows_f16(rk.xf, rk.x16, (int64_t) nr * E, st);
                    const v70::DirectMatrix su = matrix_v70(mw.sh_up, rk.h16, 1.0f, g.clamp);
                    const v70::DirectMatrix sd = matrix_v70(mw.sh_down, rk.upd, 1.0f / v70::kRelu2Times);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &su, 1, nr, mw.sh_up.K, st);
                    v70::direct_products(v70::Blocks::MXFP8, rk.h16, &sd, 1, nr, mw.sh_down.K, st);
                    pmark(t_sh);

                    // 2c. Group resident routed experts for this rank on CPU
                    const auto ts0 = std::chrono::steady_clock::now();
                    ck(cudaEventSynchronize(rk.chosen), "moe chosen sync");
                    std::fill(rk.next.begin(), rk.next.end(), 0);
                    for (int64_t p = 0; p < pairs; ++p) {
                        const int32_t e = rk.h_ids[p];
                        if (e < 0 || e >= NE) failed("router returned invalid expert " + std::to_string(e));
                        ++rk.next[(size_t) e];
                    }
                    rk.runs.clear();
                    int64_t mine = 0;
                    for (int e = 0; e < NE; ++e) {
                        const int64_t cnt = rk.next[(size_t) e];
                        if (cnt == 0) continue;
                        const uint8_t* dev = ex->resident_dev(rank, mw.layer, e);
                        if (!dev) { rk.next[(size_t) e] = -1; continue; }
                        rk.runs.push_back({dev, mine, (int32_t) cnt});
                        rk.next[(size_t) e] = mine;
                        mine += cnt;
                    }
                    for (int64_t p = 0, t = 0; t < nr; ++t) {
                        for (int j = 0; j < k; ++j, ++p) {
                            const int32_t e = rk.h_ids[p];
                            if (rk.next[(size_t) e] >= 0) {
                                const int64_t dst = rk.next[(size_t) e]++;
                                rk.h_tok[dst] = (int32_t) t;
                                rk.h_map[p] = (int32_t) dst;
                            } else {
                                rk.h_map[p] = -1;
                            }
                        }
                    }
                    if (mine > 0) ck(cudaMemcpyAsync(rk.tok, rk.h_tok, (size_t) mine * 4, cudaMemcpyHostToDevice, st), "moe tok H2D");
                    ck(cudaMemcpyAsync(rk.map, rk.h_map, (size_t) pairs * 4, cudaMemcpyHostToDevice, st), "moe map H2D");
                    if (prof) {
                        t_sort += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                        cudaEventRecord(pe0, st);
                    }

                    // 2d. Run resident experts on Volta FP16 tensor cores
                    int64_t held = 0;
                    auto launch_ex = [&] {
                        if (rk.group.n > 0) v70::experts(rk.group, rk.lat16, rk.tok, rk.h16, rk.ex_rows, st);
                        rk.group.n = 0;
                        held = 0;
                    };
                    for (const V70Rank::ExpertRun& run : rk.runs) {
                        if (rk.group.n == v70::kMaxExperts || held + run.n > rk.hidden_rows) launch_ex();
                        rk.group.add(run.blob, (int32_t) run.first, run.n);
                        held += run.n;
                    }
                    launch_ex();

                    // 2e. Partial latent sum -> sliced BF16 all-reduce -> k-sharded FP16 norm -> K-split lat_up into rk.upd
                    latent_sum(rk.ex_rows, rk.map, rk.rw, nr, k, LT, rk.lat, st);
                    pmark(t_exp);
                    if (bk::tp_sliced_bf16_fits(sync, nr, LT)) {
                        bk::TpSlicedBf16 lsl = bk::tp_sliced_begin_bf16(rk.lat, nr, LT, sync, st);
                        for (int s = 0; s < lsl.slices; ++s) {
                            int r0 = 0, sn = 0;
                            bk::tp_sliced_bf16_rows(lsl, s, r0, sn);
                            const uint16_t *lo = nullptr, *hi = nullptr;
                            bk::tp_sliced_slice_bf16(lsl, s, sync, st, lo, hi);
                            uint16_t* dst16 = rk.lat16_half + (size_t) r0 * half_lt;
                            rms_norm_bf16_halves_kshard_f16(lo, hi, mw.lat_norm, sn, LT, rank, eps, dst16, st);
                            few_rows_v70(mw.lat_up, dst16, sn, rk.upd + (size_t) r0 * E, E, st, 1.0f, /*add=*/true);
                        }
                        bk::tp_sliced_end_bf16(lsl, sync, st);
                    } else {
                        bk::tp_allreduce_f32(rk.lat, rk.lat, nr * LT, sync, st);
                        latent_norm_f16(rk.lat, nullptr, nr, LT, mw.lat_norm, eps, rk.lat16, st);
                        ck(cudaMemcpy2DAsync(rk.lat16_half, (size_t) half_lt * 2, rk.lat16 + rank * half_lt,
                                             (size_t) LT * 2, (size_t) half_lt * 2, (size_t) nr,
                                             cudaMemcpyDeviceToDevice, st),
                           "lat16 half slice");
                        few_rows_v70(mw.lat_up, rk.lat16_half, nr, rk.upd, E, st, 1.0f, /*add=*/true);
                    }
                    pmark(t_ar_lat);
                }

                // All-reduce FFN update and step streams -> read next block's inputs (or final readout)
                StreamRead nrd[2];
                const int nn = block_reads(bi + 1, nrd);
                ar_stream_step(rk.upd, b.ffn.write, b.ffn.retain, nrd, nn);
                pmark(t_ar_ffn);
            }

            // ---- 3. MTP cache history (local on each rank, zero sync) ----
            if (m_.mtp(rank)) {
                const MtpWeights& mt = *m_.mtp(rank);
                float* hn = rk.xa;
                if (pos0 > 0 && sess.mtp_next_ == pos0 - 1) {
                    Work& dw = rank == 0 ? sess.w_ : sess.r1_.w;
                    Drafts& ds = rank == 0 ? sess.ds_ : sess.r1_.ds;
                    cudaMemcpyAsync(ds.w.hn, rh_last, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                    if (!sess.mtp_history_tp2(rank, dw, 1, v70_->mtp_io_h, ds.w.hn, er)) return false;
                    cudaEventRecord(rk.mtp_staged, st);
                }
                if (nr > 1) {
                    const int mn = nr - 1;
                    const int64_t ld = mt.sdsa.qkv.rows, kwr = mt.sdsa.idx_kw.rows;
                    embed_rows(m_.embedding(), rk.io + 1, mn, E, rk.xr, st);
                    mtp_concat(rk.xr, hn, mt.enorm, mt.hnorm, eps, mn, E, rk.proj, st);
                    v70::rows_f16(rk.proj, rk.x16, (int64_t) mn * mt.eh.K, st);
                    const v70::DirectMatrix eh_m = matrix_v70(mt.eh, rk.upd);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &eh_m, 1, mn, mt.eh.K, st);
                    bk::rms_norm_rows(rk.upd, mt.attn_norm, mn, E, eps, rk.xf, st);
                    v70::rows_f16(rk.xf, rk.x16, (int64_t) mn * E, st);
                    const v70::DirectMatrix qkv_m = matrix_v70(mt.sdsa.qkv, rk.proj);
                    v70::direct_products(v70::Blocks::MXFP8, rk.x16, &qkv_m, 1, mn, E, st);
                    few_rows_v70(mt.sdsa.idx_kw, rk.x16, mn, rk.kw, kwr, st);
                    kv_store(rk.proj + qd, rk.proj + qd + g.head_dim, ld, pos, mn, mc, st);
                    idx_prepare(rk.iq, rk.kw, kwr, mt.sdsa.k_norm, mt.sdsa.k_norm_b, g.idx_eps, pos, mn, 0,
                                head_scale, mc, rk.qf, rk.qw, st);
                }
                cudaMemcpyAsync(rh_last, hn + (size_t) (nr - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, st);
                pmark(t_mtp);
            }
            if (prof) {
                const double tot = t_mlp + t_gdp_gemm + t_gdp_scan + t_sdsa_gemm + t_sdsa_attn + t_ar_attn + t_route + t_sh + t_sort + t_exp + t_ar_lat + t_ar_ffn + t_mtp;
                basalt::log::info("basalt prof",
                                  "v70 tp2 pf chunk nr=%d pos=%lld tot=%.1fms | mlp=%.1f gdp_gemm=%.1f gdp_scan=%.1f sdsa_gemm=%.1f sdsa_attn=%.1f ar_attn=%.1f route=%.1f sh=%.1f sort=%.1f exp=%.1f ar_lat=%.1f ar_ffn=%.1f mtp=%.1f",
                                  nr, (long long) pos0, tot, t_mlp, t_gdp_gemm, t_gdp_scan, t_sdsa_gemm, t_sdsa_attn, t_ar_attn, t_route, t_sh, t_sort, t_exp, t_ar_lat, t_ar_ffn, t_mtp);
                cudaEventDestroy(pe0);
                cudaEventDestroy(pe1);
            }
        } catch (const std::exception& e) {
            er = e.what();
            return false;
        }
        const cudaError_t ce = cudaGetLastError();
        if (ce != cudaSuccess) {
            er = std::string("CUDA: ") + cudaGetErrorString(ce);
            return false;
        }
        return true;
    };

    const bool ok = core::run_tp_prompt_pair(
        stop_fn,
        [&](std::function<void()> fn) { m_.tp_worker().launch(std::move(fn)); },
        [&] { m_.tp_worker().join(); },
        [&](const std::function<bool()>& ss, std::string& e0) { return run_rank(0, ss, e0); },
        [&](const std::function<bool()>& ss, std::string& e1) { return run_rank(1, ss, e1); },
        [] {},
        [&](int) { m_.tp_abort_all(); },
        [&](std::string& de) -> bool {
            bool d0 = false, d1 = false;
            m_.tp_worker().run_pair([&] { d0 = cudaDeviceSynchronize() == cudaSuccess; },
                                    [&] { d1 = cudaDeviceSynchronize() == cudaSuccess; });
            if (!d0 || !d1) de = "tensor-mode V100 prompt cancel drain failed";
            return d0 && d1;
        },
        err);

    if (!ok) {
        if (err != "cancelled" || m_.tp_timed_out_any()) m_.tp_recover_or_exit(2000);
        return false;
    }

    if (m_.mtp(0)) sess.mtp_next_ = pos0 + nr - 1;
    sess.win_pos_ = pos0 + nr;
    sess.win_rows_ = 0;
    return true;
}

}  // namespace basalt::models::mistral5
