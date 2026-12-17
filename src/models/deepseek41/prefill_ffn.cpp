// src/models/deepseek41/prefill_ffn.cpp - the routed and shared experts over a chunk of prompt tokens. With gpu-mode
// split one instance runs one card's layers: its buffers live on that device and it stages experts from that card's tier.
//
// Routed: the (token, slot) pairs of the chunk are grouped by expert; each expert's blob is staged once (copied from the
// VRAM tier or the pinned RAM tier, else read from the file) and runs over all its tokens on the MMQ products (gate/up,
// clamped SwiGLU, down). Staging of one launch overlaps the products of the previous one. A second card computes its own
// experts and a share of the RAM ones, read over its own link, beside the main card (prefill::PeerShare); in a short chunk
// the CPU also takes RAM experts with few rows. Their rows join the main card's before the weighted sum. Shared: the dense
// matvec over columns of up to eight tokens.
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/deepseek41/prefill_ffn.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/deepseek41/model.hpp"
#include "models/deepseek41/layer_ops.hpp"
#include "models/deepseek41/ops.hpp"
#include "models/deepseek41/prefill_plan.hpp"
#include "basalt/core/expert_tier.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <cstdio>
#include <thread>
#include <vector>

namespace basalt::models::deepseek41 {
namespace {

struct PrefillFfnProf {
    bool enabled = false;
    uint64_t calls[64]{}, main_exps[64]{}, peer_exps[64]{}, main_rows[64]{}, peer_rows[64]{};
    uint64_t us_plan[64]{}, us_main[64]{}, us_steal_d2h[64]{}, us_file_io[64]{}, us_wait_copy[64]{}, us_peer_join[64]{};
    uint64_t us_pcard[64][4]{};
    PrefillFfnProf() {
        const char* e = std::getenv("BASALT_DS_PROFILE");
        enabled = (e != nullptr && e[0] == '1');
    }
    ~PrefillFfnProf() {
        if (!enabled) return;
        uint64_t tot = 0;
        for (int i = 0; i < 64; ++i) tot += calls[i];
        if (!tot) return;
        std::fprintf(stderr, "\n=== BASALT_DS_PROFILE PREFILL FFN ===\n");
        std::fprintf(stderr, "Lyr   Calls  mExp  pExp    mRows    pRows | plan_ms main_ms d2h_ms file_ms peerJoin_ms (c0/c1/c2)\n");
        auto pr = [&](const char* nm, int a, int b) {
            uint64_t c=0, me=0, pe=0, mr=0, prw=0, upl=0, um=0, ud=0, uf=0, up=0, pc[4]={};
            for (int i = a; i < b && i < 64; ++i) {
                c += calls[i]; me += main_exps[i]; pe += peer_exps[i];
                mr += main_rows[i]; prw += peer_rows[i];
                upl += us_plan[i]; um += us_main[i]; ud += us_steal_d2h[i]; uf += us_file_io[i]; up += us_peer_join[i];
                for (int k = 0; k < 4; ++k) pc[k] += us_pcard[i][k];
            }
            if (!c) return;
            std::fprintf(stderr, "%-5s %5llu %5llu %5llu %8llu %8llu | %7.1f %7.1f %6.1f %7.1f %11.1f (%5.1f/%5.1f/%5.1f)\n",
                nm, (unsigned long long)c, (unsigned long long)(me/c), (unsigned long long)(pe/c),
                (unsigned long long)(mr/c), (unsigned long long)(prw/c),
                upl/1e3, um/1e3, ud/1e3, uf/1e3, up/1e3, pc[0]/1e3, pc[1]/1e3, pc[2]/1e3);
        };
        for (int i = 0; i < 40; ++i) {
            if (!calls[i]) continue;
            char nm[8]; std::snprintf(nm, sizeof nm, "L%02d", i);
            pr(nm, i, i + 1);
        }
        std::fprintf(stderr, "--- GROUPS ---\n");
        pr("0-3", 0, 4);
        pr("4-23", 4, 24);
        pr("24-39", 24, 40);
        pr("ALL", 0, 64);
        std::fflush(stderr);
    }
};
PrefillFfnProf& pf_prof() { static PrefillFfnProf p; return p; }

using prefillp::kStageExperts;
constexpr int kReadThreads = 8;     // concurrent blob reads
constexpr int kSharedRows = 1024;   // tokens per shared-expert sub-chunk
constexpr int kCpuRows = 8;         // a RAM expert with this few rows in a short chunk may stay on the CPU
constexpr int kNvfp4 = 40;          // ggml's NVFP4: its blob ends in the FP32 scale tail

// The scale tails of a launch's experts (NVFP4 only), either via per-expert device pointers or strided staging blobs.
basalt::prefill::mmq::ClampedTails clamped_tails_of(const ExpertLayer& el, const void* const* w_ptrs,
                                                    const uint8_t* blobs, const int32_t* bounds, int n) {
    basalt::prefill::mmq::ClampedTails t;
    if (el.gu_type != kNvfp4) return t;
    t.ptrs = reinterpret_cast<const uint8_t* const*>(w_ptrs);
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

ExpertTails tails_of(const ExpertLayer& el, const uint8_t* blobs, const int32_t* bounds, int n) {
    ExpertTails t;
    if (el.gu_type != kNvfp4) return t;
    t.blobs = blobs;
    t.stride = staged_stride(el);
    t.tail_off = el.blob_bytes - kernels::cpu::kNvfp4Tail;
    t.bounds = bounds;
    t.n = n;
    return t;
}

class Impl final : public PrefillFfn {
public:
    Impl(const DsModel& m, LayerOps& ops, int cap, int card)
        : m_(m), g_(m.geo()), ops_(ops), cap_(cap), device_(m.card_device(card)), tier_lo_(m.tier_lo(card)) {}
    ~Impl() override {
        core::OnDevice here(device_);
        stop_prefetch();
        if (copy_) cudaStreamSynchronize(copy_);
        if (ids_st_) cudaStreamSynchronize(ids_st_);
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventSynchronize(h_done_[i]);
        for (cudaEvent_t e : pf_events_) cudaEventDestroy(e);
        for (const auto& o : pf_out_) cudaEventDestroy(o.first);
        for (Stage& b : stage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (Stage& b : dstage_) {
            if (b.copied) cudaEventDestroy(b.copied);
            if (b.done) cudaEventDestroy(b.done);
        }
        for (int i = 0; i < 2; ++i)
            if (h_done_[i]) cudaEventDestroy(h_done_[i]);
        if (ids_ev_in_) cudaEventDestroy(ids_ev_in_);
        if (ids_ev_out_) cudaEventDestroy(ids_ev_out_);
        if (steal_done_) cudaEventDestroy(steal_done_);
        if (ids_st_) cudaStreamDestroy(ids_st_);
        if (copy_) cudaStreamDestroy(copy_);
        if (unbuf_fd_ >= 0) platform::close_fd(unbuf_fd_);
        for (void* p : dev_) cudaFree(p);
        for (void* p : pinned_) cudaFreeHost(p);
    }

    bool init(std::string& err) {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        for (const ExpertLayer& e : m_.pack().experts)
            if (!mmq::fits(e.gu_type, 2 * g_.n_ff_exp) || !mmq::fits(e.d_type, g_.n_embd)) {
                err = "deepseek41: the prompt MMQ path does not cover an expert format of this pack";
                return false;
            }
        // the host buffers were allocated with the tier, before it took the free RAM
        tier_tried_ = true;
        tier_ = ops_.expert_tier(err);
        if (!tier_) {
            if (err.empty()) err = "deepseek41: the prompt path needs the expert tier";
            return false;
        }
        PromptHost& host = m_.prompt_host();
        slot_ = host.slot;   // the products step from expert to expert in whole blocks of the layer's two formats
        const size_t K = (size_t) g_.n_used, n = (size_t) g_.n_embd;
        max_rows_ = prefillp::stage_rows(K, cap_);
        const size_t E = (size_t) cap_ * K, R = (size_t) max_rows_, ff = (size_t) g_.n_ff_exp;
        const size_t bnd_cap = 2 * (size_t) g_.n_expert + 16;
        // the largest q8 buffer either product reads; xq_tok_ holds the chunk's quantized inputs once per layer
        bool ok = dev(xq1_, mmq::q8_bytes((int64_t) R, g_.n_embd)) &&
                  dev(xq2_, mmq::q8_bytes((int64_t) R, g_.n_ff_exp)) &&
                  dev(xq_tok_, mmq::q8_bytes((int64_t) cap_, g_.n_embd));
        ok = ok && dev(gu_, R * 2 * ff * 4);
        ok = ok && dev(ident_, E * 4) && dev(rows_, E * n * 4) && dev(map_, E * 4) && dev(sbnd_, 8 * 4) &&
             dev(bnd_all_, bnd_cap * 4);
        ok = ok && pin(h_ids_, E * 4);
        for (int i = 0; i < 2; ++i) {
            ok = ok && pin(h_tok_[i], E * 4) && pin(h_map_[i], E * 4) && pin(h_bnd_[i], bnd_cap * 4) &&
                 cudaEventCreateWithFlags(&h_done_[i], cudaEventDisableTiming) == cudaSuccess;
        }
        for (int i = 0; i < 2; ++i) {
            Stage& b = stage_[i];
            b.host = host.stage[i];
            ok = ok && dev(b.blobs, slot_ * kStageExperts) && dev(b.tok, R * 4) &&
                 dev(b.w_gu, kStageExperts * sizeof(void*)) && dev(b.w_dn, kStageExperts * sizeof(void*)) &&
                 pin(b.h_w_gu, kStageExperts * sizeof(void*)) && pin(b.h_w_dn, kStageExperts * sizeof(void*)) &&
                 cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) == cudaSuccess;
        }
        ok = ok && cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaStreamCreateWithFlags(&ids_st_, cudaStreamNonBlocking) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_in_, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&ids_ev_out_, cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&steal_done_, cudaEventDisableTiming) == cudaSuccess;
        if (!ok) {
            err = "out of memory for the prefill expert buffers";
            return false;
        }
        if (host.ring && host.ring_pieces >= 48) {
            steal_cap_ = std::min(64, host.ring_pieces / 3);
            steal_buf_ = host.ring + (size_t) (host.ring_pieces - steal_cap_) * slot_;
        }
        unbuf_fd_ = platform::open_unbuffered(m_.experts_fd());
        mmq::iota(ident_, (int64_t) E, nullptr);
        cudaDeviceSynchronize();
        // every tile the products may pick, on each card that runs them: a tile's first launch in a long chunk would wait
        // for the expert copies queued on the card
        std::vector<std::pair<int, int64_t>> routed, all;
        auto add = [](std::vector<std::pair<int, int64_t>>& v, int t, int64_t rows) {
            if (std::find(v.begin(), v.end(), std::make_pair(t, rows)) == v.end()) v.emplace_back(t, rows);
        };
        for (const ExpertLayer& e : m_.pack().experts) {
            add(routed, e.gu_type, 2 * (int64_t) g_.n_ff_exp);
            add(routed, e.d_type, g_.n_embd);
        }
        all = routed;
        const int64_t nf = (int64_t) g_.n_ff_exp * std::max(g_.n_shared, 1);
        const std::pair<const char*, int64_t> shexp[] = {{"ffn_gate_shexp.weight", nf}, {"ffn_up_shexp.weight", nf},
                                                         {"ffn_down_shexp.weight", g_.n_embd}, {"engram_kv.weight", 5 * g_.n_embd}};
        for (int il = 0; il < g_.n_layers; ++il)
            for (const auto& [name, rows] : shexp)
                if (const DevTensor* t = m_.tensor(il, name); t && mmq::fits(t->type, rows)) add(all, t->type, rows);
        for (const auto& [t, rows] : all) mmq::load(t, rows);
        if (tier_->peer_share())   // every second card runs its block's prompt products
            for (const auto& p : tier_->peers()) {
                const core::OnDevice od(p->device());
                for (const auto& [t, rows] : routed) mmq::load(t, rows);
            }
        return true;
    }

    void chunk_layers(const std::vector<int>& tokens) override {
        core::OnDevice here(device_);
        if (ids_staged_layer_ >= 0) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        }
        run_layers_ = (int) tokens.size();
        layer_tokens_ = tokens;
    }

    void prepare_routed(int il, int T, const int32_t* ids, void* stream) override {
        core::OnDevice here(device_);
        cudaStream_t st = (cudaStream_t) stream;
        if (ids_staged_layer_ >= 0) cudaEventSynchronize(ids_ev_out_);
        cudaEventRecord(ids_ev_in_, st);
        cudaStreamWaitEvent(ids_st_, ids_ev_in_, 0);
        cudaMemcpyAsync(h_ids_, ids, (size_t) T * (size_t) g_.n_used * 4, cudaMemcpyDeviceToHost, ids_st_);
        cudaEventRecord(ids_ev_out_, ids_st_);
        ids_staged_layer_ = il;
        ids_staged_tokens_ = T;
        if (il == tier_lo_) {
            stop_prefetch();
            ahead_ = false;
            ahead_primed_ = true;
            if (tier_ && (int64_t) T * g_.n_used >= prefillp::kAheadPairs) {
                ahead_ = start_ahead();
                if (ahead_) {
                    const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
                    const int64_t target = std::min<int64_t>(prefillp::kAheadSlots, (int64_t) run_layers_ * G);
                    std::string ignored;
                    while (issued_ < target) {
                        if (!issue_next(ignored)) break;
                    }
                }
            } else if (tier_ && T >= 2048 && run_layers_ > 0) {
                start_file_ahead();
            }
        }
    }

    bool routed(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, void* stream,
                std::string& err) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        cudaStream_t st = (cudaStream_t) stream;
        if (!tier_ && !tier_tried_) {
            tier_tried_ = true;
            std::string terr;
            tier_ = ops_.expert_tier(terr);
            if (!tier_ && !terr.empty()) basalt::log::warn("basalt deepseek41", "prefill reads experts from the file (%s)", terr.c_str());
        }
        if (il == tier_lo_ && !ahead_primed_) {   // this card's first layer of the chunk: the read-ahead starts over
            stop_prefetch();
            ahead_ = false;
            if (tier_ && (int64_t) T * K >= prefillp::kAheadPairs) ahead_ = start_ahead();
            else if (tier_ && T >= 2048 && run_layers_ > 0) start_file_ahead();
        }
        ahead_primed_ = false;
        if (ahead_) return routed_ahead(il, T, x, ids, w, out, st, err);
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        std::vector<std::vector<int32_t>> by((size_t) g_.n_expert);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= g_.n_expert) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        std::vector<int> used;
        for (int e = 0; e < g_.n_expert; ++e)
            if (!by[(size_t) e].empty()) used.push_back(e);
        auto& pp = pf_prof();
        const bool prof = pp.enabled && il >= 0 && il < 64;
        using Clk = std::chrono::steady_clock;
        auto us_of = [](Clk::time_point a, Clk::time_point b) -> uint64_t {
            return (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
        };
        Clk::time_point t_plan0 = prof ? Clk::now() : Clk::time_point{};
        Share share;
        const size_t used_before = used.size();
        if (tier_ && !plan_share(il, T, x, by, used, share, map_h, stream, err)) return false;
        Clk::time_point t_main0 = prof ? Clk::now() : Clk::time_point{};
        uint64_t u_d2h = 0, u_file = 0;

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (!used.empty()) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        const int tl = il - tier_lo_;
        const bool use_pf_ring = pf_on_ && tl >= 0 && tl < (int) pf_idx_.size();
        // Partition `used` into non-peer (VRAM -> RAM -> ring/file) followed by stolen `from_peer` experts
        // (round-robined across Volta cards, heaviest first). All stolen D2Hs that fit in `steal_buf_` (top of
        // PromptHost::ring, up to 64 experts = 512 MiB pinned) are queued immediately at t=0 so both V100 PCIe 3.0
        // links stream continuously in the background while GPU0 computes all local/RAM/ring batches!
        size_t non_peer_end = used.size();
        if (tier_ && !used.empty()) {
            std::vector<int> dev_loc, pin_loc, ring_loc;
            const size_t np_cards = tier_->peers().size();
            std::vector<std::vector<int>> peer_loc(np_cards);
            bool any_from_peer = false;
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (src.dev) dev_loc.push_back(e);
                else if (src.pinned) pin_loc.push_back(e);
                else if (src.peer && src.peer_card >= 0 && (size_t) src.peer_card < np_cards) {
                    peer_loc[(size_t) src.peer_card].push_back(e);
                    any_from_peer = true;
                } else {
                    ring_loc.push_back(e);
                }
            }
            if (any_from_peer) {
                for (auto& pv : peer_loc) {
                    std::sort(pv.begin(), pv.end(), [&](int a, int b) {
                        return by[(size_t) a].size() > by[(size_t) b].size();
                    });
                }
                std::vector<int> reord;
                reord.reserve(used.size());
                reord.insert(reord.end(), dev_loc.begin(), dev_loc.end());
                reord.insert(reord.end(), pin_loc.begin(), pin_loc.end());
                reord.insert(reord.end(), ring_loc.begin(), ring_loc.end());
                non_peer_end = reord.size();
                size_t max_pv = 0;
                for (const auto& pv : peer_loc) max_pv = std::max(max_pv, pv.size());
                for (size_t k = 0; k < max_pv; ++k)
                    for (size_t c = 0; c < np_cards; ++c)
                        if (k < peer_loc[c].size()) reord.push_back(peer_loc[c][k]);
                used.swap(reord);
            }
        }

        // Pre-partition `used` into launch batches (keeping non-peer and stolen batches separate).
        struct BatchSpec {
            size_t b0;
            int nb;
            int64_t rows;
            int64_t max_rows;
            bool stolen_preissued = false;
            int steal_slot0 = -1;
            int64_t marks[4] = {-1, -1, -1, -1};
        };
        std::vector<BatchSpec> batches;
        auto push_range = [&](size_t start, size_t stop) {
            for (size_t b0 = start; b0 < stop;) {
                int nb = 0;
                int64_t rows = 0, max_rows = 0;
                while (b0 + (size_t) nb < stop && nb < kStageExperts) {
                    const int64_t c = (int64_t) by[(size_t) used[b0 + (size_t) nb]].size();
                    if (nb > 0 && rows + c > max_rows_) break;
                    rows += c;
                    max_rows = std::max(max_rows, c);
                    ++nb;
                }
                batches.push_back({b0, nb, rows, max_rows});
                b0 += (size_t) nb;
            }
        };
        push_range(0, non_peer_end);
        const size_t first_stolen_batch = batches.size();
        push_range(non_peer_end, used.size());

        // Kick off continuous full-layer D2H for all stolen batches fitting in `steal_buf_` right now!
        bool used_steal_buf = false;
        if (first_stolen_batch < batches.size() && steal_buf_ && steal_cap_ >= kStageExperts) {
            cudaEventSynchronize(steal_done_);
            const auto& ps = tier_->peers();
            int sslot = 0;
            for (size_t bi = first_stolen_batch; bi < batches.size(); ++bi) {
                BatchSpec& bs = batches[bi];
                if (sslot + bs.nb > steal_cap_) break;
                bs.stolen_preissued = true;
                bs.steal_slot0 = sslot;
                uint32_t touched = 0;
                for (int q = 0; q < bs.nb; ++q) {
                    const int e = used[bs.b0 + (size_t) q];
                    const core::ExpertTier::Source src = tier_->locate(tl, e);
                    if (src.peer && src.peer_card >= 0) {
                        ps[(size_t) src.peer_card]->copy_dev_to_host(
                            src.peer, steal_buf_ + slot_ * (size_t) (sslot + q), L.bytes);
                        touched |= (1u << src.peer_card);
                    }
                }
                for (size_t c = 0; c < ps.size() && c < 4; ++c) {
                    if (touched & (1u << c)) bs.marks[c] = ps[c]->mark_in();
                }
                sslot += bs.nb;
                used_steal_buf = true;
            }
        }

        struct PeerCopy { int q; int card; const uint8_t* ptr; };
        auto issue_peer_d2h = [&](const BatchSpec& bs, Stage& stg, std::vector<PeerCopy>& out_pc) -> uint32_t {
            out_pc.clear();
            uint32_t touched = 0;
            if (!tier_ || bs.stolen_preissued) return 0;
            const auto& ps = tier_->peers();
            for (int q = 0; q < bs.nb; ++q) {
                const int e = used[bs.b0 + (size_t) q];
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (!src.dev && !src.pinned && src.peer && src.peer_card >= 0) {
                    out_pc.push_back({q, (int) src.peer_card, src.peer});
                    ps[(size_t) src.peer_card]->copy_dev_to_host(src.peer, stg.host + slot_ * (size_t) q, L.bytes);
                    touched |= (1u << src.peer_card);
                }
            }
            return touched;
        };

        std::vector<PeerCopy> cur_peer, next_peer;
        uint32_t cur_touched = 0, next_touched = 0;
        if (!batches.empty() && !batches[0].stolen_preissued && non_peer_end == 0) {
            Stage& B0 = stage_[launch_ & 1];
            cudaEventSynchronize(B0.copied);
            cur_touched = issue_peer_d2h(batches[0], B0, cur_peer);
        }

        // the main card's rows first, in launch order; the second card's and the CPU's blocks after them
        int64_t pos = 0;
        size_t bnd_off = 0;
        for (size_t bi = 0; bi < batches.size(); ++bi) {
            const BatchSpec& bs = batches[bi];
            const size_t b0 = bs.b0;
            const int nb = bs.nb;
            const int64_t rows = bs.rows, max_rows = bs.max_rows;
            Stage& B = stage_[launch_++ & 1];
            if (bi > 0) {
                cur_peer.swap(next_peer);
                cur_touched = next_touched;
                next_touched = 0;
            }
            if (bs.stolen_preissued) {
                Clk::time_point td0 = prof ? Clk::now() : Clk::time_point{};
                const auto& ps = tier_->peers();
                for (size_t c = 0; c < ps.size() && c < 4; ++c) {
                    if (bs.marks[c] >= 0 && !ps[c]->read_until(bs.marks[c], err)) return false;
                }
                if (prof) u_d2h += us_of(td0, Clk::now());
            } else if (cur_touched) {
                Clk::time_point td0 = prof ? Clk::now() : Clk::time_point{};
                const auto& ps = tier_->peers();
                for (size_t c = 0; c < ps.size(); ++c) {
                    if ((cur_touched & (1u << c)) && !ps[c]->read_wait(err)) return false;
                }
                if (prof) u_d2h += us_of(td0, Clk::now());
            }
            // Fallback 1-batch-ahead D2H only for overflow stolen batches that didn't fit in `steal_buf_`.
            if (bi + 1 < batches.size() && bi + 1 >= first_stolen_batch && !batches[bi + 1].stolen_preissued) {
                Stage& Bnext = stage_[launch_ & 1];
                cudaEventSynchronize(Bnext.copied);
                next_touched = issue_peer_d2h(batches[bi + 1], Bnext, next_peer);
            }
            cudaStreamWaitEvent(copy_, B.done, 0);    // B.blobs device buffer is free
            std::vector<int> from_file;
            int64_t max_ring_seq = -1;
            for (int q = 0; q < nb; ++q) {
                const int e = used[b0 + (size_t) q];
                uint8_t* dst = B.blobs + staged_stride(el) * (size_t) q;
                core::ExpertTier::Source src;
                if (tier_) src = tier_->locate(tl, e);
                if (src.dev && zero_copy) {
                    B.h_w_gu[q] = src.dev;
                    B.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
                } else if (src.dev) {
                    cudaMemcpyAsync(dst, src.dev, L.bytes, cudaMemcpyDeviceToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else if (src.pinned) {
                    cudaMemcpyAsync(dst, src.pinned, L.bytes, cudaMemcpyHostToDevice, copy_);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else if (src.peer && src.peer_card >= 0) {
                    if (bs.stolen_preissued) {
                        cudaMemcpyAsync(dst, steal_buf_ + slot_ * (size_t) (bs.steal_slot0 + q), L.bytes,
                                        cudaMemcpyHostToDevice, copy_);
                    }
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else if (use_pf_ring && pf_idx_[(size_t) tl][(size_t) e] >= 0) {
                    const int64_t seq = pf_base_[(size_t) tl] + pf_idx_[(size_t) tl][(size_t) e];
                    if (seq > max_ring_seq) max_ring_seq = seq;
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                } else {
                    from_file.push_back(q);
                    B.h_w_gu[q] = dst;
                    B.h_w_dn[q] = dst + L.down_off;
                }
            }
            if (!cur_peer.empty()) {
                for (const PeerCopy& pc : cur_peer)
                    cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) pc.q, B.host + slot_ * (size_t) pc.q, L.bytes,
                                    cudaMemcpyHostToDevice, copy_);
            }
            if (max_ring_seq >= 0) {
                Clk::time_point tf0 = prof ? Clk::now() : Clk::time_point{};
                if (!wait_ready(max_ring_seq, err)) return false;
                if (prof) u_file += us_of(tf0, Clk::now());
                for (int q = 0; q < nb; ++q) {
                    const int e = used[b0 + (size_t) q];
                    const core::ExpertTier::Source src = tier_->locate(tl, e);
                    if (!src.dev && !src.pinned && !src.peer && pf_idx_[(size_t) tl][(size_t) e] >= 0) {
                        const int64_t seq = pf_base_[(size_t) tl] + pf_idx_[(size_t) tl][(size_t) e];
                        cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) q,
                                        ring_ + (size_t) (seq % ring_pieces_) * slot_, L.bytes, cudaMemcpyHostToDevice, copy_);
                    }
                }
            }
            if (!from_file.empty()) {
                Clk::time_point tf0 = prof ? Clk::now() : Clk::time_point{};
                std::atomic<bool> read_ok{true};
                std::atomic<size_t> next{0};
                auto worker = [&] {
                    for (size_t i; (i = next.fetch_add(1)) < from_file.size();) {
                        const int q = from_file[i];
                        const int e = used[b0 + (size_t) q];
                        const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes;
                        if (!pread_blob(B.host + slot_ * (size_t) q, L.bytes, off, false)) read_ok = false;
                    }
                };
                std::vector<std::thread> th;
                for (int i = 1; i < std::min<int>(kReadThreads, (int) from_file.size()); ++i) th.emplace_back(worker);
                worker();
                for (std::thread& t : th) t.join();
                if (!read_ok) {
                    err = "deepseek41: short read of an expert blob";
                    return false;
                }
                for (int q : from_file)
                    cudaMemcpyAsync(B.blobs + staged_stride(el) * (size_t) q, B.host + slot_ * (size_t) q, L.bytes,
                                    cudaMemcpyHostToDevice, copy_);
                if (prof) u_file += us_of(tf0, Clk::now());
            }
            if (zero_copy) {
                cudaMemcpyAsync(B.w_gu, B.h_w_gu, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
                cudaMemcpyAsync(B.w_dn, B.h_w_dn, (size_t) nb * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            }
            cudaEventRecord(B.copied, copy_);
            int32_t* const tok_h = h_tok_[buf] + pos;
            int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
            int32_t tok_n = 0;
            bnd_h[0] = 0;
            for (int q = 0; q < nb; ++q) {
                for (int32_t p : by[(size_t) used[b0 + (size_t) q]]) {
                    map_h[(size_t) p] = (int32_t) (pos + tok_n);
                    tok_h[tok_n++] = p / K;
                }
                bnd_h[q + 1] = tok_n;
            }
            cudaMemcpyAsync(B.tok, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
            int32_t* const bnd_d = bnd_all_ + bnd_off;
            cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (nb + 1) * 4, cudaMemcpyHostToDevice, st);
            bnd_off += (size_t) (nb + 1);
            cudaStreamWaitEvent(st, B.copied, 0);
            mmq::gather_q8(xq_tok_, T, B.tok, xq1_, rows, g_.n_embd, st);
            mmq::Product p;
            p.w = zero_copy ? nullptr : B.blobs;
            p.w_ptrs = zero_copy ? B.w_gu : nullptr;
            p.type = el.gu_type;
            p.w_rows = 2 * (int64_t) g_.n_ff_exp;
            p.w_cols = g_.n_embd;
            p.expert_bytes = staged_stride(el);
            p.n = nb;
            p.xq = xq1_;
            p.bounds = bnd_d;
            p.ids = ident_;
            p.total_rows = rows;
            p.max_rows = max_rows;
            p.dst = gu_;
            p.ld_dst = p.w_rows;
            ctx_.run(p, st);
            const mmq::ClampedTails tails = clamped_tails_of(el, zero_copy ? B.w_gu : nullptr, B.blobs, bnd_d, nb);
            mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
            mmq::Product d;
            d.w = zero_copy ? nullptr : (B.blobs + L.down_off);
            d.w_ptrs = zero_copy ? B.w_dn : nullptr;
            d.type = el.d_type;
            d.w_rows = g_.n_embd;
            d.w_cols = g_.n_ff_exp;
            d.expert_bytes = staged_stride(el);
            d.n = nb;
            d.xq = xq2_;
            d.bounds = bnd_d;
            d.ids = ident_ + pos;
            d.total_rows = rows;
            d.max_rows = max_rows;
            d.dst = rows_;
            d.ld_dst = g_.n_embd;
            ctx_.run(d, st);
            cudaEventRecord(B.done, st);
            pos += rows;
        }
        if (used_steal_buf) cudaEventRecord(steal_done_, copy_);
        // Release all ring pieces belonging to layer `tl` once its H2D copies on `copy_` complete.
        if (use_pf_ring && pf_base_[(size_t) tl + 1] > pf_base_[(size_t) tl]) {
            cudaEvent_t ev = nullptr;
            if (!pf_events_.empty()) {
                ev = pf_events_.back();
                pf_events_.pop_back();
            } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "deepseek41: cannot create a ring event";
                return false;
            }
            cudaEventRecord(ev, copy_);
            pf_out_.emplace_back(ev, pf_base_[(size_t) tl + 1]);
            release_done(false);
        }
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1)   // the pinned staging is shared: the card's DMA out
            cudaStreamSynchronize(copy_);                         // of it must end before the other card stages into it
        if (prof) cudaStreamSynchronize(st);
        Clk::time_point t_main1 = prof ? Clk::now() : Clk::time_point{};
        if (prof) {
            share.join();
            for (int c : share.peer_cards) {
                Clk::time_point tc0 = Clk::now();
                if (!tier_->share_at(c)->join(stream, err)) return false;
                cudaStreamSynchronize(st);
                if (c >= 0 && c < 4) pp.us_pcard[il][c] += us_of(tc0, Clk::now());
            }
            if (!share.pair.empty()) {
                const size_t nrows = share.pair.size(), n = (size_t) g_.n_embd;
                cudaMemcpyAsync(rows_ + (size_t) share.cpu_at * n, hrows_, nrows * n * 4, cudaMemcpyHostToDevice, st);
            }
            Clk::time_point t_join1 = Clk::now();
            pp.calls[il]++;
            pp.main_exps[il] += (uint64_t) used.size();
            pp.peer_exps[il] += (uint64_t) (used_before > used.size() ? used_before - used.size() : 0);
            pp.main_rows[il] += (uint64_t) pos;
            pp.peer_rows[il] += (uint64_t) ((int64_t) T * K > pos ? (int64_t) T * K - pos : 0);
            pp.us_plan[il] += us_of(t_plan0, t_main0);
            pp.us_main[il] += us_of(t_main0, t_main1);
            pp.us_steal_d2h[il] += u_d2h;
            pp.us_file_io[il] += u_file;
            pp.us_peer_join[il] += us_of(t_main1, t_join1);
        } else {
            if (!finish_share(share, stream, err)) return false;
        }
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        return true;
    }

    bool shared(int il, int T, const float* x, float* out, void* stream, std::string& err) override {
        core::OnDevice here(device_);
        auto Tn = [&](const char* s) { return m_.tensor(il, s); };
        const DevTensor *gt = Tn("ffn_gate_shexp.weight"), *up = Tn("ffn_up_shexp.weight"), *dn = Tn("ffn_down_shexp.weight");
        if (!gt || !up || !dn) {
            err = "deepseek41: layer " + std::to_string(il) + " lacks shared expert tensors";
            return false;
        }
        const int n = g_.n_embd, nf = g_.n_ff_exp * std::max(g_.n_shared, 1);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(gt->type, nf) || !mmq::fits(up->type, nf) || !mmq::fits(dn->type, n)) {
            err = "deepseek41: the prompt MMQ path does not cover a shared expert format of this pack";
            return false;
        }
        float* sg = gu_;
        float* su = gu_ + (size_t) kSharedRows * nf;
        // the three dense products over sub-chunks of kSharedRows tokens
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, gt->type, n, n, nc, stream);
            dense(gt, nf, n, xq1_, nc, sg, stream);
            if (up->type != gt->type) mmq::quantize(x + (size_t) t0 * n, nullptr, xq1_, up->type, n, n, nc, stream);
            dense(up, nf, n, xq1_, nc, su, stream);
            mmq::swiglu_clamped_quantize(sg, su, xq2_, dn->type, nc, nf, g_.clamp_shexp[(size_t) il], stream);
            dense(dn, n, nf, xq2_, nc, out + (size_t) t0 * n, stream);
        }
        return true;
    }

    bool dense_rows(const void* w, int type, int rows, int cols, const float* x, int T, float* out, void* stream) override {
        core::OnDevice here(device_);
        namespace mmq = basalt::prefill::mmq;
        if (!mmq::fits(type, rows) || mmq::q8_bytes(kSharedRows, cols) > mmq::q8_bytes(max_rows_, g_.n_embd)) return false;
        for (int t0 = 0; t0 < T; t0 += kSharedRows) {
            const int nc = std::min(kSharedRows, T - t0);
            const int32_t b[2] = {0, nc};
            put_words(b, sbnd_, 2, stream);
            mmq::quantize(x + (size_t) t0 * cols, nullptr, xq1_, type, cols, cols, nc, stream);
            basalt::prefill::mmq::Product p;
            p.w = w;
            p.type = type;
            p.w_rows = rows;
            p.w_cols = cols;
            p.expert_bytes = mmq::matrix_bytes(type, rows, cols);
            p.n = 1;
            p.xq = xq1_;
            p.bounds = sbnd_;
            p.ids = ident_;
            p.total_rows = nc;
            p.max_rows = nc;
            p.dst = out + (size_t) t0 * rows;
            p.ld_dst = rows;
            ctx_.run(p, stream);
        }
        return true;
    }

private:
    struct Share {
        std::vector<kernels::cpu::ExpertJobMulti> jobs;
        std::vector<int32_t> act_tokens, pair;   // tokens whose activations the CPU needs; each CPU row's (token, slot) pair
        int cpu_rows = 0;
        int64_t cpu_at = 0;                      // the CPU rows' first row in the layer's rows
        std::vector<int> peer_cards;             // peer card indices that took a share
        std::thread cpu_thread;
        void join() {
            if (cpu_thread.joinable()) cpu_thread.join();
        }
        ~Share() { join(); }
    };

    // A layer's formats and its clamped SwiGLU, for the second card.
    prefill::PeerShare::Layer share_layer(int il) const {
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        prefill::PeerShare::Layer sl;
        sl.gu_type = el.gu_type;
        sl.d_type = el.d_type;
        sl.blob_bytes = el.blob_bytes;
        sl.stride = staged_stride(el);
        sl.gu_stride = sl.stride;
        sl.down_off = L.down_off;
        sl.d_stride = sl.stride;
        const int n_ff = g_.n_ff_exp;
        const float limit = g_.clamp_exp[(size_t) il];
        sl.act = [n_ff, limit, el](const float* gu, float* h, const prefill::PeerShare::Launch& l, void* stream) {
            const ExpertTails tails = tails_of(el, l.stage + staged_stride(el) * (size_t) l.q0, l.bounds, l.n);
            swiglu_split_clamped(gu, h, l.rows, n_ff, limit, stream, &tails);
        };
        return sl;
    }

    // Starts peer card `card` on `peer` experts of layer `il` (its homes and any RAM ones it takes), rows by `by`;
    // its rows fill the layer's rows from `at` on. Returns that block's end in `end`.
    bool start_peer_card(int card, int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by,
                         const std::vector<int>& peer, int64_t at, int64_t& end, int32_t* map_h, void* stream,
                         std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        std::vector<std::vector<int32_t>> tok(peer.size());
        std::vector<prefill::PeerShare::Expert> ex;
        end = at;
        for (size_t i = 0; i < peer.size(); ++i) {
            const int e = peer[i];
            const core::ExpertTier::Source src = tier_->locate(tl, e);
            for (int32_t p : by[(size_t) e]) {
                tok[i].push_back(p / K);
                map_h[(size_t) p] = (int32_t) end++;
            }
            prefill::PeerShare::Expert x1;
            const bool is_on_this_peer = (src.peer != nullptr && src.peer_card == card);
            x1.blob = is_on_this_peer ? src.peer : src.pinned;
            x1.on_peer = is_on_this_peer;
            x1.tok = tok[i].data();
            x1.n = (int) tok[i].size();
            ex.push_back(x1);
        }
        return tier_->share_at(card)->run(share_layer(il), x, T, ex, rows_ + (size_t) at * (size_t) g_.n_embd, stream, err);
    }

    // The peer card(s)' experts of layer `il` in a long chunk start their staging before its routing.
    void prepare_peer(int il) {
        const int tl = il - tier_lo_;   // the tier's and this card's own layer index
        const int np = (int) tier_->shares().size();
        if (np == 0) return;
        const prefill::PeerShare::Layer sl = share_layer(il);
        for (int c = 0; c < np; ++c) {
            std::vector<prefill::PeerShare::Expert> ex;
            for (int e = 0; e < g_.n_expert; ++e) {
                if (on_peer_[(size_t) tl][(size_t) e] != c) continue;
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                prefill::PeerShare::Expert x1;
                const bool is_on_this_peer = (src.peer != nullptr && src.peer_card == c);
                x1.blob = is_on_this_peer ? src.peer : src.pinned;
                x1.on_peer = is_on_this_peer;
                ex.push_back(x1);
            }
            if (!ex.empty()) tier_->share_at(c)->prepare(sl, ex);
        }
    }

    // Of the RAM experts `ram` (highest ids first, `rows` each), how many the second card takes beside its own experts. In a
    // long chunk (`tokens` > 0) the main card's link reads ahead while the layer's attention runs. `layer` is the tier's.
    int peer_count(int layer, const std::vector<int64_t>& ram_rows, int64_t main_rows, double main_bytes, int64_t peer_rows,
                   int tokens = 0) const {
        return tier_->peer_take(layer, ram_rows, main_rows, main_bytes, peer_rows, tokens, prefillp::kPreRouteCycles);
    }

    bool share_buffers(std::string& err) {
        if (hrows_) return true;
        (void) err;
        const PromptHost& host = m_.prompt_host();
        hx_ = host.hx;
        hrows_ = host.hrows;
        act_ = host.act;
        return true;
    }

    // Takes out of `used` what the second card and the CPU compute, and starts them; the main card's bus carries the rest.
    bool plan_share(int il, int T, const float* x, const std::vector<std::vector<int32_t>>& by, std::vector<int>& used, Share& s,
                    int32_t* map_h, void* stream, std::string& err) {
        const int K = g_.n_used;
        const int tl = il - tier_lo_;   // the card's tier knows its layers from 0
        if ((int64_t) T * K >= prefillp::kAheadPairs) return true;
        int pinned = 0;
        for (int e : used) pinned += tier_->locate(tl, e).pinned != nullptr;
        if (pinned == 0 && !tier_->peer()) return true;
        if (!share_buffers(err)) return false;
        const size_t n = (size_t) g_.n_embd;
        std::vector<uint8_t> stays((size_t) g_.n_expert, 0);
        int rows = 0;
        // the CPU's: one-row experts, then two-row ones, only in genuinely short chunks (at large T copying
        // T * n_embd * 4 bytes of FP32 activations synchronously over PCIe costs ~5-7 ms/layer for a few rows!)
        std::vector<int32_t> tok_row((size_t) T, -1);
        if (T <= 512) {
        for (int c = 1; c <= kCpuRows; ++c) {
            for (int e : used) {
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                if (!src.pinned || (int) by[(size_t) e].size() != c || stays[(size_t) e]) continue;
                if (s.cpu_rows + c > pinned - (int) s.jobs.size() - 1 || rows + c > prefillp::kShareRows) break;
                kernels::cpu::ExpertJobMulti j;
                j.blob = src.pinned;
                j.nt = c;
                for (int i = 0; i < c; ++i) {
                    const int32_t p = by[(size_t) e][(size_t) i], t = p / K;
                    if (tok_row[(size_t) t] < 0) {
                        tok_row[(size_t) t] = (int32_t) s.act_tokens.size();
                        s.act_tokens.push_back(t);
                    }
                    j.nact[i] = act_ + (size_t) tok_row[(size_t) t] * kernels::cpu::kNativeActBytes;
                    j.out[i] = hrows_ + (size_t) rows * n;
                    s.pair.push_back(p);
                    ++rows;
                }
                s.jobs.push_back(j);
                stays[(size_t) e] = 1;
                s.cpu_rows += c;
            }
        }
        }
        // the peer card(s): their own resident experts, plus RAM experts to the fastest peer where that prices lower
        const int np = (int) tier_->shares().size();
        std::vector<std::vector<int>> peer_by_card((size_t) np);
        bool any_peer = false;
        if (np > 0) {
            const ExpertLayer& el = m_.pack().experts[(size_t) il];
            const int ram_card = tier_->sharded_peers() ? tier_->fast_peer_card() : tier_->peer_card_for(tl);
            std::vector<int> ram;
            int64_t main_rows = 0, fast_peer_rows = 0;
            double main_bytes = 0;
            for (int e : used) {
                if (stays[(size_t) e]) continue;
                const core::ExpertTier::Source src = tier_->locate(tl, e);
                const int64_t c = (int64_t) by[(size_t) e].size();
                if (src.peer && src.peer_card >= 0 && src.peer_card < np) {
                    peer_by_card[(size_t) src.peer_card].push_back(e);
                    if (src.peer_card == ram_card) fast_peer_rows += c;
                    any_peer = true;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += c;
                    if (!src.dev) main_bytes += (double) el.blob_bytes;
                }
            }
            static const int steal_pct = [] {
                const char* e = std::getenv("BASALT_PREFILL_STEAL_PCT");
                return (e && *e) ? std::atoi(e) : 90;
            }();
            if (tier_->sharded_peers() && steal_pct > 0 && T >= 1500) {
                // On large prefills, Volta peers are ~4-6x slower per row than RTX 5080/5070 Ti.
                // Steal the heaviest (most-rows) experts from each Volta peer back to RTX 5080, balancing remaining
                // rows across Volta cards to the smallest card's budget so V100-PCIe (101 exps) doesn't straggle
                // behind V100-SXM2 (81 exps).
                static const int64_t min_steal_rows = [] {
                    const char* e = std::getenv("BASALT_PREFILL_MIN_STEAL_ROWS");
                    return (e && *e) ? (int64_t) std::atoi(e) : 64;
                }();
                int64_t min_volta_rows = -1;
                for (int c = 0; c < np; ++c) {
                    if (c == ram_card || peer_by_card[(size_t) c].size() <= 1) continue;
                    int64_t tot_r = 0;
                    for (int e : peer_by_card[(size_t) c]) tot_r += (int64_t) by[(size_t) e].size();
                    if (min_volta_rows < 0 || tot_r < min_volta_rows) min_volta_rows = tot_r;
                }
                const int64_t keep_budget = min_volta_rows > 0 ? min_volta_rows * (100 - steal_pct) / 100 : 0;
                for (int c = 0; c < np; ++c) {
                    if (c == ram_card || peer_by_card[(size_t) c].size() <= 1) continue;
                    auto& vec = peer_by_card[(size_t) c];
                    int64_t tot_r = 0;
                    for (int e : vec) tot_r += (int64_t) by[(size_t) e].size();
                    const int64_t target_steal = std::max<int64_t>(0, tot_r - keep_budget);
                    std::sort(vec.begin(), vec.end(), [&](int a, int b) {
                        return by[(size_t) a].size() > by[(size_t) b].size();
                    });
                    size_t drop = 0;
                    int64_t stolen_r = 0;
                    while (drop + 1 < vec.size() && stolen_r < target_steal) {
                        const int e = vec[drop];
                        const int64_t cr = (int64_t) by[(size_t) e].size();
                        if (cr < min_steal_rows) break;   // only worth DMA-ing experts with enough rows to amortize PCIe transfer
                        stolen_r += cr;
                        main_rows += cr;
                        main_bytes += (double) el.blob_bytes;
                        ++drop;
                    }
                    if (drop > 0) {
                        vec.erase(vec.begin(), vec.begin() + (ptrdiff_t) drop);
                        std::sort(vec.begin(), vec.end());
                    }
                }
            }
            if (ram_card >= 0 && !ram.empty()) {
                std::reverse(ram.begin(), ram.end());   // the main card walks ids upward, the peer takes from the top
                std::vector<int64_t> ram_rows;
                for (int e : ram) ram_rows.push_back((int64_t) by[(size_t) e].size());
                int take = tier_->sharded_peers()
                               ? tier_->peer_take_card(ram_card, tl, ram_rows, main_rows, main_bytes, fast_peer_rows, 0,
                                                       prefillp::kPreRouteCycles)
                               : peer_count(tl, ram_rows, main_rows, main_bytes, fast_peer_rows);
                static const int ram_extra = [] {
                    const char* e = std::getenv("BASALT_PREFILL_RAM_EXTRA");
                    return (e && *e) ? std::atoi(e) : 20;
                }();
                if (ram_extra > 0 && T >= 1500) take = std::min<int>((int) ram.size(), take + ram_extra);
                if (take > 0) {
                    peer_by_card[(size_t) ram_card].insert(peer_by_card[(size_t) ram_card].end(), ram.begin(), ram.begin() + take);
                    any_peer = true;
                }
            }
            for (int c = 0; c < np; ++c)
                for (int e : peer_by_card[(size_t) c]) stays[(size_t) e] = 1;
        }
        if (rows == 0 && !any_peer) return true;
        used.erase(std::remove_if(used.begin(), used.end(), [&](int e) { return stays[(size_t) e] != 0; }), used.end());
        int64_t at = 0;
        for (int e : used) at += (int64_t) by[(size_t) e].size();
        static const bool share_peer_act = [] {
            const char* e = std::getenv("BASALT_SHARE_PEER_ACT");
            return !(e && e[0] == '0' && e[1] == 0);
        }();
        int primary_card = -1;
        if (share_peer_act && np > 1) {
            int active_cnt = 0;
            for (int c = 0; c < np; ++c) {
                if (!peer_by_card[(size_t) c].empty()) {
                    if (primary_card < 0) primary_card = c;
                    ++active_cnt;
                }
            }
            if (active_cnt > 1) {
                prefill::PeerShare* ps0 = tier_->share_at(primary_card);
                for (int c = 0; c < np; ++c) {
                    if (c == primary_card) continue;
                    ps0->wait_peer_activations_from(*tier_->share_at(c));
                    if (!peer_by_card[(size_t) c].empty()) {
                        tier_->share_at(c)->use_external_activations(ps0->host_activations(), ps0->activations_event());
                    }
                }
            }
        }
        for (int c = 0; c < np; ++c) {
            if (peer_by_card[(size_t) c].empty()) continue;
            if (!start_peer_card(c, il, T, x, by, peer_by_card[(size_t) c], at, at, map_h, stream, err)) return false;
            s.peer_cards.push_back(c);
        }
        s.cpu_at = at;
        for (size_t i = 0; i < s.pair.size(); ++i) map_h[(size_t) s.pair[i]] = (int32_t) (at + (int64_t) i);
        if (rows == 0) return true;
        if (cudaMemcpyAsync(hx_, x, (size_t) T * n * 4, cudaMemcpyDeviceToHost, ids_st_) != cudaSuccess ||
            cudaStreamSynchronize(ids_st_) != cudaSuccess) {
            err = "deepseek41: reading a short read's activations failed";
            return false;
        }
        s.cpu_thread = std::thread([this, tl, &s] {
            const kernels::cpu::NativeFmt& f = tier_->fmt(tl);
            for (size_t i = 0; i < s.act_tokens.size(); ++i)
                kernels::cpu::native_quant_act(f, hx_ + (size_t) s.act_tokens[i] * g_.n_embd, act_ + i * kernels::cpu::kNativeActBytes);
            tier_->pool()->run_split_multi_native(f, s.jobs.data(), (int) s.jobs.size());
        });
        return true;
    }

    // The rows of the CPU and the peer card(s) join the others'.
    bool finish_share(Share& s, void* stream, std::string& err) {
        s.join();
        for (int c : s.peer_cards)
            if (!tier_->share_at(c)->join(stream, err)) return false;
        if (s.pair.empty()) return true;
        const size_t rows = s.pair.size(), n = (size_t) g_.n_embd;
        cudaMemcpyAsync(rows_ + (size_t) s.cpu_at * n, hrows_, rows * n * 4, cudaMemcpyHostToDevice, (cudaStream_t) stream);
        return true;
    }

    // Which experts of each layer each peer card computes in a long chunk: its own resident experts, plus RAM experts
    // balanced onto the fastest peer card (RTX 5070 Ti in sharded mode) where that prices lower.
    void plan_peer() {
        const int nl = run_layers_, K = g_.n_used, NE = g_.n_expert;
        on_peer_.assign((size_t) nl, std::vector<int8_t>((size_t) NE, -1));
        const int np = (int) tier_->shares().size();
        if (np == 0) return;
        for (int l = 0; l < run_layers_; ++l) {
            const int64_t each = (int64_t) layer_tokens_[(size_t) l] * K / NE;
            const int ram_card = tier_->sharded_peers() ? tier_->fast_peer_card() : tier_->peer_card_for(l);
            std::vector<int> ram;
            int64_t main_rows = 0, fast_peer_rows = 0;
            double main_bytes = 0;
            for (int e = NE - 1; e >= 0; --e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.peer && src.peer_card >= 0 && src.peer_card < np) {
                    on_peer_[(size_t) l][(size_t) e] = src.peer_card;
                    if (src.peer_card == ram_card) fast_peer_rows += each;
                } else if (src.pinned) {
                    ram.push_back(e);
                } else {
                    main_rows += each;
                    if (!src.dev) main_bytes += (double) m_.pack().experts[(size_t) (tier_lo_ + l)].blob_bytes;
                }
            }
            if (ram_card >= 0 && !ram.empty()) {
                const int take = tier_->sharded_peers()
                                     ? tier_->peer_take_card(ram_card, l, std::vector<int64_t>(ram.size(), each), main_rows,
                                                             main_bytes, fast_peer_rows, layer_tokens_[(size_t) l],
                                                             prefillp::kPreRouteCycles)
                                     : peer_count(l, std::vector<int64_t>(ram.size(), each), main_rows, main_bytes, fast_peer_rows,
                                                  layer_tokens_[(size_t) l]);
                for (int i = 0; i < take; ++i) on_peer_[(size_t) l][(size_t) ram[(size_t) i]] = (int8_t) ram_card;
            }
        }
    }

    // Async SSD ring prefetcher for non-ahead `routed()` chunks (T >= 256): streams file-only experts into the
    // already-allocated pinned PromptHost::ring across all layers without consuming any extra GPU VRAM.
    bool start_file_ahead() {
        static const bool env_on = [] {
            const char* e = std::getenv("BASALT_PREFILL_SSD_AHEAD");
            return !(e && e[0] == '0' && e[1] == 0);
        }();
        if (!env_on || !tier_ || run_layers_ <= 0) return false;
        const PromptHost& host = m_.prompt_host();
        ring_ = host.ring;
        ring_pieces_ = host.ring_pieces - steal_cap_;
        if (!ring_ || ring_pieces_ < kStageExperts) return false;
        const int nl = run_layers_;
        pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
        pf_list_.assign((size_t) nl, {});
        pf_base_.assign((size_t) nl + 1, 0);
        for (int l = 0; l < nl; ++l) {
            for (int e = 0; e < g_.n_expert; ++e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.dev || src.pinned || src.peer) continue;
                pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
                pf_list_[(size_t) l].push_back(e);
            }
            pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
        }
        pf_on_ = false;
        if (pf_base_.back() == 0) return false;
        cudaStreamSynchronize(copy_);
        for (const auto& o : pf_out_) pf_events_.push_back(o.first);
        pf_out_.clear();
        pf_ready_ = 0;
        pf_released_ = 0;
        pf_failed_ = false;
        pf_stop_ = false;
        pf_on_ = true;
        pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
        return true;
    }

    // Brings the experts only the file holds, in the order the products take them, a ring's worth ahead of them into
    // the pinned ring. Piece `seq` of that order sits in ring slot seq % ring_pieces_; a slot is read again once the copy
    // out of it is done. The card's layers, in its order: l is the tier's index too.
    bool start_ahead() {
        const int nl = run_layers_;
        plan_peer();
        pf_idx_.assign((size_t) nl, std::vector<int32_t>((size_t) g_.n_expert, -1));
        pf_list_.assign((size_t) nl, {});
        pf_base_.assign((size_t) nl + 1, 0);
        for (int l = 0; l < nl; ++l) {
            for (int e = 0; e < g_.n_expert; ++e) {
                const core::ExpertTier::Source src = tier_->locate(l, e);
                if (src.dev || src.pinned || src.peer) continue;
                pf_idx_[(size_t) l][(size_t) e] = (int32_t) pf_list_[(size_t) l].size();
                pf_list_[(size_t) l].push_back(e);
            }
            pf_base_[(size_t) l + 1] = pf_base_[(size_t) l] + (int64_t) pf_list_[(size_t) l].size();
        }
        pf_on_ = false;
        const PromptHost& host = m_.prompt_host();
        ring_ = host.ring;
        ring_pieces_ = host.ring_pieces;
        if (pf_base_.back() > 0 && ring_pieces_ < kStageExperts) return false;   // a launch's pieces must fit at once
        if (!ahead_buffers()) return false;
        cudaStreamSynchronize(copy_);
        for (const auto& o : pf_out_) pf_events_.push_back(o.first);
        pf_out_.clear();
        pf_ready_ = 0;
        pf_released_ = 0;
        pf_failed_ = false;
        pf_stop_ = false;
        issued_ = consumed_ = 0;
        if (pf_base_.back() > 0) {
            pf_on_ = true;
            pf_th_ = std::thread([this] { prefetch_loop(run_layers_); });
        }
        prepare_peer(tier_lo_);
        return true;
    }

    // Hands the reader the slots whose copies are done: those already done, or with `wait_oldest` the oldest one too.
    void release_done(bool wait_oldest) {
        int64_t upto = -1;
        while (!pf_out_.empty()) {
            const auto [ev, end] = pf_out_.front();
            if (wait_oldest) {
                cudaEventSynchronize(ev);
                wait_oldest = false;
            } else if (cudaEventQuery(ev) != cudaSuccess) {
                break;
            }
            upto = end;
            pf_events_.push_back(ev);
            pf_out_.pop_front();
        }
        if (upto < 0) return;
        std::lock_guard<std::mutex> lk(pf_mu_);
        pf_released_ = upto;
        pf_cv_.notify_all();
    }

    // Waits until ring piece `seq` is read. While it waits, the slots of finished copies go back to the reader, which may
    // be waiting for one.
    bool wait_ready(int64_t seq, std::string& err) {
        for (;;) {
            release_done(false);
            {
                std::unique_lock<std::mutex> lk(pf_mu_);
                if (!pf_failed_ && pf_ready_ <= seq && pf_out_.empty())
                    pf_cv_.wait(lk, [&] { return pf_ready_ > seq || pf_failed_; });
                if (pf_failed_) {
                    err = "deepseek41: short read of an expert blob";
                    return false;
                }
                if (pf_ready_ > seq) return true;
            }
            release_done(true);
        }
    }

    bool ahead_buffers() {
        if (ahead_ready_) return true;
        const size_t E = (size_t) cap_ * g_.n_used;
        if (!tok_all_ && !dev(tok_all_, E * 4)) return false;
        for (Stage& b : dstage_) {
            if ((!b.blobs && !dev(b.blobs, slot_ * kStageExperts)) ||
                (!b.w_gu && !dev(b.w_gu, kStageExperts * sizeof(void*))) ||
                (!b.w_dn && !dev(b.w_dn, kStageExperts * sizeof(void*))) ||
                (!b.h_w_gu && !pin(b.h_w_gu, kStageExperts * sizeof(void*))) ||
                (!b.h_w_dn && !pin(b.h_w_dn, kStageExperts * sizeof(void*))) ||
                (!b.copied && cudaEventCreateWithFlags(&b.copied, cudaEventDisableTiming) != cudaSuccess) ||
                (!b.done && cudaEventCreateWithFlags(&b.done, cudaEventDisableTiming) != cudaSuccess))
                return false;
        }
        ahead_ready_ = true;
        return true;
    }

    // Starts the copies of the next group of experts (in layer order) into its slot; they depend on no routing. VRAM
    // experts execute in place via w_gu/w_dn pointer tables with no D2D copy; the second card's experts stay where they are.
    bool issue_next(std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int G = (g_.n_expert + kStageExperts - 1) / kStageExperts;
        const int l = (int) (issued_ / G), g = (int) (issued_ % G);   // the card's layer, in its order
        Stage& D = dstage_[issued_ % prefillp::kAheadSlots];
        const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        int64_t last = -1;   // the group's last ring piece
        if (pf_on_)
            for (int q = 0; q < kStageExperts && g * kStageExperts + q < g_.n_expert; ++q)
                if (const int32_t i = pf_idx_[(size_t) l][(size_t) (g * kStageExperts + q)]; i >= 0) last = pf_base_[(size_t) l] + i;
        if (last >= 0 && !wait_ready(last, err)) return false;
        cudaEventSynchronize(D.copied);
        cudaStreamWaitEvent(copy_, D.done, 0);
        int nq = 0;
        for (int q = 0; q < kStageExperts; ++q) {
            const int e = g * kStageExperts + q;
            if (e >= g_.n_expert) break;
            nq = q + 1;
            if (on_peer_[(size_t) l][(size_t) e] >= 0) {
                D.h_w_gu[q] = nullptr;
                D.h_w_dn[q] = nullptr;
                continue;
            }
            uint8_t* dst = D.blobs + staged_stride(el) * (size_t) q;
            const core::ExpertTier::Source src = tier_->locate(l, e);
            if (src.dev && zero_copy) {
                D.h_w_gu[q] = src.dev;
                D.h_w_dn[q] = (const uint8_t*) src.dev + L.down_off;
            } else if (src.dev) {
                cudaMemcpyAsync(dst, src.dev, el.blob_bytes, cudaMemcpyDeviceToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else if (src.pinned) {
                cudaMemcpyAsync(dst, src.pinned, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            } else {
                const int64_t seq = pf_base_[(size_t) l] + pf_idx_[(size_t) l][(size_t) e];
                cudaMemcpyAsync(dst, ring_ + (size_t) (seq % ring_pieces_) * slot_, el.blob_bytes, cudaMemcpyHostToDevice, copy_);
                D.h_w_gu[q] = dst;
                D.h_w_dn[q] = dst + L.down_off;
            }
        }
        if (zero_copy && nq > 0) {
            cudaMemcpyAsync(D.w_gu, D.h_w_gu, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
            cudaMemcpyAsync(D.w_dn, D.h_w_dn, (size_t) nq * sizeof(void*), cudaMemcpyHostToDevice, copy_);
        }
        cudaEventRecord(D.copied, copy_);
        if (last >= 0) {
            cudaEvent_t ev = nullptr;
            if (!pf_events_.empty()) {
                ev = pf_events_.back();
                pf_events_.pop_back();
            } else if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "deepseek41: cannot create a ring event";
                return false;
            }
            cudaEventRecord(ev, copy_);
            pf_out_.emplace_back(ev, last + 1);
        }
        ++issued_;
        return true;
    }

    // The routed experts of one layer for a long chunk: every group of experts is staged ahead of its products, across
    // layer boundaries, so the bus copies overlap the attention and the products of the layers before. The second card
    // computes its share beside them.
    bool routed_ahead(int il, int T, const float* x, const int32_t* ids, const float* w, float* out, cudaStream_t st,
                      std::string& err) {
        namespace mmq = basalt::prefill::mmq;
        const int K = g_.n_used, NE = g_.n_expert;
        const int G = (NE + kStageExperts - 1) / kStageExperts;
        const ExpertLayer& el = m_.pack().experts[(size_t) il];
        const kernels::NativeExpertLayout L = kernels::native_expert_layout(el.gu_type, el.d_type, g_.n_embd, g_.n_ff_exp);
        if (L.bytes != el.blob_bytes) {
            err = "deepseek41: layer " + std::to_string(il) + " expert blob size does not match the layout";
            return false;
        }
        if (ids_staged_layer_ == il && ids_staged_tokens_ == T) {
            cudaEventSynchronize(ids_ev_out_);
            ids_staged_layer_ = -1;
        } else {
            cudaStreamSynchronize(st);
            basalt::core::device_copy(h_ids_, ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost);
        }
        const int buf = il & 1;
        cudaEventSynchronize(h_done_[buf]);
        int32_t* const map_h = h_map_[buf];
        int32_t* const tok_h = h_tok_[buf];
        std::vector<std::vector<int32_t>> by((size_t) NE);   // pair = t * K + slot
        for (int e = 0; e < T * K; ++e) {
            if (h_ids_[e] < 0 || h_ids_[e] >= NE) {
                err = "deepseek41: router returned a bad expert id";
                return false;
            }
            by[(size_t) h_ids_[e]].push_back(e);
        }
        // the main card's rows first, expert by expert (the peer cards' experts take none here); each peer card's block
        // after them, in card order
        const std::vector<int8_t>& away = on_peer_[(size_t) (il - tier_lo_)];
        auto here = [&](int e) { return away[(size_t) e] >= 0 ? (int64_t) 0 : (int64_t) by[(size_t) e].size(); };
        const int np = (int) tier_->shares().size();
        int32_t tok_n = 0;
        std::vector<int64_t> start((size_t) NE + 1, 0);
        std::vector<std::vector<int>> peer_by_card((size_t) np);
        int peer_total_exps = 0;
        for (int e = 0; e < NE; ++e) {
            if (away[(size_t) e] >= 0 && away[(size_t) e] < np) {
                peer_by_card[(size_t) away[(size_t) e]].push_back(e);   // ascending order matches prepare_peer
                ++peer_total_exps;
            } else {
                for (int32_t p : by[(size_t) e]) {
                    map_h[(size_t) p] = tok_n;
                    tok_h[tok_n++] = p / K;
                }
            }
            start[(size_t) e + 1] = (int64_t) tok_n;
        }
        if (tok_n > 0) cudaMemcpyAsync(tok_all_, tok_h, (size_t) tok_n * 4, cudaMemcpyHostToDevice, st);
        int64_t end = (int64_t) tok_n;
        auto& pp = pf_prof();
        const bool prof = pp.enabled && il >= 0 && il < 64;
        using Clk = std::chrono::steady_clock;
        Clk::time_point tp0 = prof ? Clk::now() : Clk::time_point{};
        for (int c = 0; c < np; ++c) {
            if (peer_by_card[(size_t) c].empty()) continue;
            if (!start_peer_card(c, il, T, x, by, peer_by_card[(size_t) c], end, end, map_h, st, err)) return false;
        }
        if (il + 1 - tier_lo_ < run_layers_) prepare_peer(il + 1);

        const bool zero_copy = mmq::read_past_bytes(el.gu_type, g_.n_embd) == 0 &&
                               mmq::read_past_bytes(el.d_type, g_.n_ff_exp) == 0;
        if (tok_n > 0) mmq::quantize(x, nullptr, xq_tok_, el.gu_type, g_.n_embd, g_.n_embd, T, st);

        uint64_t copy_w_us = 0;
        size_t bnd_off = 0;
        for (int g = 0; g < G; ++g) {
            Clk::time_point tw0 = prof ? Clk::now() : Clk::time_point{};
            while (issued_ <= consumed_)
                if (!issue_next(err)) return false;
            if (prof) copy_w_us += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(Clk::now() - tw0).count();
            Stage& D = dstage_[consumed_ % prefillp::kAheadSlots];
            const int e0 = g * kStageExperts, e1 = std::min(NE, e0 + kStageExperts);
            cudaStreamWaitEvent(st, D.copied, 0);
            // sub-ranges of experts of at most max_rows_ rows (one range unless the routing is very skewed); an expert
            // without rows here inside a range takes no tile
            for (int q0 = e0; q0 < e1;) {
                if (here(q0) == 0) {
                    ++q0;
                    continue;
                }
                int q1 = q0, last = q0;
                int64_t rows = 0, max_rows = 0;
                while (q1 < e1 && (q1 == q0 || rows + here(q1) <= max_rows_)) {
                    rows += here(q1);
                    max_rows = std::max<int64_t>(max_rows, here(q1));
                    if (here(q1) > 0) last = q1;
                    ++q1;
                }
                q1 = last + 1;
                {
                    int32_t* const bnd_h = h_bnd_[buf] + bnd_off;
                    int32_t* const bnd_d = bnd_all_ + bnd_off;
                    for (int q = q0; q <= q1; ++q) bnd_h[q - q0] = (int32_t) (start[(size_t) q] - start[(size_t) q0]);
                    cudaMemcpyAsync(bnd_d, bnd_h, (size_t) (q1 - q0 + 1) * 4, cudaMemcpyHostToDevice, st);
                    bnd_off += (size_t) (q1 - q0 + 1);
                    const int32_t* tk = tok_all_ + start[(size_t) q0];
                    const int32_t* pr = ident_ + start[(size_t) q0];
                    uint8_t* blobs = D.blobs + staged_stride(el) * (size_t) (q0 - e0);
                    const void* const* w_gu = zero_copy ? (D.w_gu + (q0 - e0)) : nullptr;
                    const void* const* w_dn = zero_copy ? (D.w_dn + (q0 - e0)) : nullptr;
                    mmq::gather_q8(xq_tok_, T, tk, xq1_, rows, g_.n_embd, st);
                    mmq::Product p;
                    p.w = zero_copy ? nullptr : blobs;
                    p.w_ptrs = w_gu;
                    p.type = el.gu_type;
                    p.w_rows = 2 * (int64_t) g_.n_ff_exp;
                    p.w_cols = g_.n_embd;
                    p.expert_bytes = staged_stride(el);
                    p.n = q1 - q0;
                    p.xq = xq1_;
                    p.bounds = bnd_d;
                    p.ids = ident_;
                    p.total_rows = rows;
                    p.max_rows = max_rows;
                    p.dst = gu_;
                    p.ld_dst = p.w_rows;
                    ctx_.run(p, st);
                    const mmq::ClampedTails tails = clamped_tails_of(el, w_gu, blobs, bnd_d, q1 - q0);
                    mmq::swiglu_clamped_quantize(gu_, nullptr, xq2_, el.d_type, rows, g_.n_ff_exp, g_.clamp_exp[(size_t) il], st, &tails);
                    mmq::Product d;
                    d.w = zero_copy ? nullptr : (blobs + L.down_off);
                    d.w_ptrs = w_dn;
                    d.type = el.d_type;
                    d.w_rows = g_.n_embd;
                    d.w_cols = g_.n_ff_exp;
                    d.expert_bytes = staged_stride(el);
                    d.n = q1 - q0;
                    d.xq = xq2_;
                    d.bounds = bnd_d;
                    d.ids = pr;
                    d.total_rows = rows;
                    d.max_rows = max_rows;
                    d.dst = rows_;
                    d.ld_dst = g_.n_embd;
                    ctx_.run(d, st);
                }
                q0 = q1;
            }
            cudaEventRecord(D.done, st);
            ++consumed_;
            while (issued_ < std::min<int64_t>(consumed_ + prefillp::kAheadSlots, (int64_t) run_layers_ * G))
                if (!issue_next(err)) return false;
        }
        if (prof) cudaStreamSynchronize(st);
        Clk::time_point tp_main = prof ? Clk::now() : Clk::time_point{};
        for (int c = 0; c < np; ++c) {
            if (peer_by_card[(size_t) c].empty()) continue;
            if (!tier_->share_at(c)->join(st, err)) return false;
        }
        if (prof) {
            cudaStreamSynchronize(st);
            Clk::time_point tp_join = Clk::now();
            pp.calls[il]++;
            pp.main_exps[il] += (uint64_t) (NE - peer_total_exps);
            pp.peer_exps[il] += (uint64_t) peer_total_exps;
            pp.main_rows[il] += (uint64_t) tok_n;
            pp.peer_rows[il] += (uint64_t) (end - tok_n);
            pp.us_main[il] += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(tp_main - tp0).count();
            pp.us_wait_copy[il] += copy_w_us;
            pp.us_peer_join[il] += (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(tp_join - tp_main).count();
        }
        cudaMemcpyAsync(map_, map_h, (size_t) T * K * 4, cudaMemcpyHostToDevice, st);
        cudaEventRecord(h_done_[buf], st);
        weighted_sum_tokens(rows_, map_, w, T, K, g_.n_embd, out, st);
        if (m_.cards() > 1 && il == tier_lo_ + run_layers_ - 1) {   // the pinned ring is shared: this card leaves no
            stop_prefetch();                                       // read of it queued for the other card's turn
            cudaStreamSynchronize(copy_);
        }
        return true;
    }

    void stop_prefetch() {
        if (pf_th_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_stop_ = true;
            }
            pf_cv_.notify_all();
            pf_th_.join();
        }
        pf_on_ = false;
    }

    void prefetch_loop(int nl) {
        for (int l = 0; l < nl; ++l) {
            const ExpertLayer& el = m_.pack().experts[(size_t) (tier_lo_ + l)];
            const std::vector<int>& list = pf_list_[(size_t) l];
            for (size_t i0 = 0; i0 < list.size();) {
                const int64_t s0 = pf_base_[(size_t) l] + (int64_t) i0;
                int64_t room = 0;
                {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_.wait(lk, [&] { return pf_stop_ || s0 < pf_released_ + ring_pieces_; });
                    if (pf_stop_) return;
                    room = pf_released_ + ring_pieces_ - s0;
                }
                const size_t i1 = std::min(list.size(), i0 + (size_t) room);
                auto at = [&](size_t i) { return ring_ + (size_t) ((pf_base_[(size_t) l] + (int64_t) i) % ring_pieces_) * slot_; };
                std::atomic<bool> ok{true};
                std::atomic<size_t> next{i0};
                auto worker = [&] {
                    for (size_t i; (i = next.fetch_add(1)) < i1;) {
                        const uint64_t off = m_.pack().experts_range.offset + el.offset + (uint64_t) list[i] * el.blob_bytes;
                        if (!pread_blob(at(i), el.blob_bytes, off)) ok = false;
                    }
                };
                std::vector<std::thread> th;
                for (int i = 1; i < std::min<int>(kReadThreads, (int) (i1 - i0)); ++i) th.emplace_back(worker);
                worker();
                for (std::thread& t : th) t.join();
                std::lock_guard<std::mutex> lk(pf_mu_);
                if (!ok) pf_failed_ = true;
                pf_ready_ = pf_base_[(size_t) l] + (int64_t) i1;
                pf_cv_.notify_all();
                i0 = i1;
            }
        }
    }

    // y[nc][rows] = x . W^T over bounds {0, nc}
    void dense(const DevTensor* w, int rows, int cols, const void* xq, int nc, float* dst, void* stream) {
        basalt::prefill::mmq::Product p;
        p.w = w->ptr;
        p.type = w->type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = basalt::prefill::mmq::matrix_bytes(w->type, rows, cols);
        p.n = 1;
        p.xq = xq;
        p.bounds = sbnd_;
        p.ids = ident_;
        p.total_rows = nc;
        p.max_rows = nc;
        p.dst = dst;
        p.ld_dst = rows;
        ctx_.run(p, stream);
    }

    template <class P>
    bool dev(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaMalloc(&v, bytes) != cudaSuccess) return false;
        dev_.push_back(v);
        p = (P*) v;
        return true;
    }

    template <class P>
    bool pin(P*& p, size_t bytes) {
        void* v = nullptr;
        if (cudaHostAlloc(&v, bytes, cudaHostAllocPortable) != cudaSuccess) return false;
        pinned_.push_back(v);
        p = (P*) v;
        return true;
    }

    // Unbuffered O_DIRECT blob read (bypasses OS page cache for ~2x NVMe throughput when RAM is tight),
    // with per-thread 4K-aligned bounce buffer for unaligned offsets and buffered fallback.
    bool pread_blob(uint8_t* dst, size_t bytes, uint64_t off, bool unbuffered = true) const {
        if (unbuffered && unbuf_fd_ >= 0) {
            constexpr uint64_t kA = 4096;
            const uint64_t lo = off & ~(kA - 1);
            const uint64_t hi = (off + bytes + kA - 1) & ~(kA - 1);
            const size_t len = (size_t) (hi - lo);
            if (lo == off && len == bytes && (((uintptr_t) dst) & (kA - 1)) == 0) {
                if (platform::pread_all(unbuf_fd_, dst, len, lo)) return true;
            } else {
                struct Bounce {
                    uint8_t* p = nullptr;
                    size_t cap = 0;
                    ~Bounce() { if (p) platform::free_aligned(p); }
                    uint8_t* ensure(size_t need) {
                        if (need > cap) {
                            if (p) platform::free_aligned(p);
                            cap = (need + 65535) & ~size_t(65535);
                            p = (uint8_t*) platform::alloc_aligned(cap, 4096);
                        }
                        return p;
                    }
                };
                thread_local Bounce b;
                if (uint8_t* buf = b.ensure(len)) {
                    if (platform::pread_all(unbuf_fd_, buf, len, lo)) {
                        std::memcpy(dst, buf + (size_t) (off - lo), bytes);
                        return true;
                    }
                }
            }
        }
        return platform::pread_all(m_.experts_fd(), dst, bytes, off);
    }

    const DsModel& m_;
    int unbuf_fd_ = -1;
    const Geometry& g_;
    LayerOps& ops_;
    core::ExpertTier* tier_ = nullptr;
    bool tier_tried_ = false;
    struct Stage {
        uint8_t *blobs = nullptr, *host = nullptr;
        int32_t* tok = nullptr;
        const void **w_gu = nullptr, **w_dn = nullptr;
        const void **h_w_gu = nullptr, **h_w_dn = nullptr;
        cudaEvent_t copied = nullptr, done = nullptr;
    };
    Stage stage_[2];
    cudaStream_t copy_ = nullptr, ids_st_ = nullptr;
    cudaEvent_t ids_ev_in_ = nullptr, ids_ev_out_ = nullptr;
    int ids_staged_layer_ = -1, ids_staged_tokens_ = 0;
    uint64_t launch_ = 0;
    bool ahead_ = false, ahead_primed_ = false, ahead_ready_ = false;
    int run_layers_ = 0;
    std::vector<int> layer_tokens_;                 // [layer] the chunk's tokens through it
    std::vector<std::vector<int8_t>> on_peer_;      // [layer][expert] peer card index (-1: main card) in a long chunk
    int64_t issued_ = 0, consumed_ = 0;
    Stage dstage_[prefillp::kAheadSlots];
    int32_t *tok_all_ = nullptr, *bnd_all_ = nullptr;
    // read-ahead of the experts that only the file has
    std::thread pf_th_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    int64_t pf_ready_ = 0, pf_released_ = 0;   // ring pieces read; pieces whose copies are done
    bool pf_on_ = false, pf_stop_ = false, pf_failed_ = false;
    uint8_t* ring_ = nullptr;                  // the tier's PromptHost ring
    int64_t ring_pieces_ = 0;
    uint8_t* steal_buf_ = nullptr;             // top slice of PromptHost::ring reserved for continuous V100 steal D2H
    int steal_cap_ = 0;
    cudaEvent_t steal_done_ = nullptr;
    std::deque<std::pair<cudaEvent_t, int64_t>> pf_out_;   // copies out of the ring in flight: event, pieces done after it
    std::vector<cudaEvent_t> pf_events_;                  // events free for reuse
    std::vector<std::vector<int32_t>> pf_idx_;
    std::vector<std::vector<int>> pf_list_;
    std::vector<int64_t> pf_base_;             // [layer] the ring order's first piece of the layer
    int cap_;
    const int device_;    // the card this runs on (the main device with one card)
    const int tier_lo_;   // the global layer its tier's layer 0 covers: a tier call's index is il - tier_lo_
    int64_t max_rows_ = 0;               // (token, slot) rows one launch handles
    size_t slot_ = 0;
    std::vector<void*> dev_, pinned_;
    void *xq1_ = nullptr, *xq2_ = nullptr, *xq_tok_ = nullptr;
    int32_t *ident_ = nullptr, *sbnd_ = nullptr;
    float *gu_ = nullptr, *rows_ = nullptr;
    float *hx_ = nullptr, *hrows_ = nullptr;
    int32_t* map_ = nullptr;                 // [pair] the row of the layer's rows that holds it
    int32_t *h_ids_ = nullptr, *h_tok_[2] = {nullptr, nullptr}, *h_map_[2] = {nullptr, nullptr}, *h_bnd_[2] = {nullptr, nullptr};
    cudaEvent_t h_done_[2] = {nullptr, nullptr};
    uint8_t* act_ = nullptr;
    basalt::prefill::mmq::Context ctx_;
};

}  // namespace

std::unique_ptr<PrefillFfn> make_prefill_ffn(const DsModel& model, LayerOps& ops, int max_tokens, std::string& err,
                                             int card) {
    core::OnDevice here(model.card_device(card));   // the launch context binds to the card that runs the products
    auto p = std::make_unique<Impl>(model, ops, max_tokens, card);
    if (!p->init(err)) return nullptr;
    return p;
}

}  // namespace basalt::models::deepseek41
