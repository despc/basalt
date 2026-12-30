// src/models/mistral5/tp_experts_impl.hpp - Internal TpExpertStore::Impl definition (included only by tp_experts.cpp).
#pragma once
// One authoritative placement owner[l*NE+e] in {0(R0), 1(R1), 2(CPU)} generates all tables (moe_plan, ring, masks,
// doorbell snapshot). Dev1 CUDA calls run on TpWorker; dev0's on caller.
#include "models/mistral5/tp_experts.hpp"

#include "models/mistral5/tp_experts_sparse.hpp"
#include "models/mistral5/tp_worker.hpp"

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/tier_policy.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace tp_ex_detail {
// Admission constants (kAdmitUses, kVictimHalfLife, kAdmitMargin, kClaimsPerRow) are shared with ExpertTier in pack.hpp.
constexpr int kPromoteCap = 1024;   // a window's promotion claims at most
constexpr int64_t kSegBytes = 128ll << 20;   // the caches' segments: what a prompt borrows at a time
constexpr uint8_t kCpu = 2;
// The doorbell's thread spins this long after its last visit or window, then naps a step at a time until the next.
constexpr std::chrono::milliseconds kSpin{20}, kNap{1};

struct Copy { int32_t slot; int layer; const uint8_t* blob; uint64_t bytes; int swap_e = -1; int swap_victim = -1; int32_t swap_rs = -1; };   // a promotion's H2D copy (optional 2-way swap)

inline bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    if (err.empty()) err = std::string("mistral5 tensor-mode experts: ") + what + ": " + cudaGetErrorString(e);
    return false;
}
inline bool refuse(std::string& err, const std::string& why) { err = "mistral5 tensor-mode experts: " + why; return false; }
inline cudaError_t record(cudaEvent_t ev, cudaStream_t st) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    cudaStreamIsCapturing(st, &cs);
    return cudaEventRecordWithFlags(ev, st, cs == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault);
}
// Asymmetric 9/16 hotness skew toward GPU 1: GPU 0 also serves the CPU doorbell, the logits gather, sampling and the
// host sync.
inline int snake(int rr) {
    static constexpr uint16_t kMask = 0x55ADu;   // 9 bits set -> GPU 1 at {0,2,3,5,7,8,10,12,14}, GPU 0 at {1,4,6,9,11,13,15}
    return (kMask >> (rr & 15)) & 1;
}
}  // namespace tp_ex_detail

using namespace tp_ex_detail;

struct TpExpertStore::Impl {
    Config cfg;
    int NL = 0, NM = 0, NE = 0, k = 0, width = 0, rows_cap = 0, pairs = 0;
    bool mtp = false;
    int dev[2] = {0, 1};
    std::vector<int32_t> rank;          // [l * NE + r] -> the expert of hotness rank r (empty: natural order)
    std::vector<cpu::NativeFmt> fmt;    // [l]
    // the RAM tier: cold (non-VRAM-home) experts only, packed per layer
    std::vector<core::RamAllocation> ram;
    std::vector<core::RamPin> pins;
    std::vector<uint8_t> pinned;        // [l] the span is page-locked (async copies from it)
    std::vector<int32_t> ram_slot;      // [NL * NE] -> index inside ram[l], or -1 for VRAM-only experts
    struct SpillChunk {
        core::RamAllocation mem;
        core::RamPin pin;
        bool is_pinned = false;
        size_t live = 0;
    };
    struct SpillEntry {
        uint8_t* ptr = nullptr;
        size_t chunk_id = 0;
        bool is_pinned = false;
    };
    std::vector<std::unique_ptr<SpillChunk>> spill_chunks;
    std::unordered_map<size_t, SpillEntry> spill;            // transient pinned D2H backing during lend(), freed on reclaim()
    std::vector<int32_t> init_vram_slots[2];                 // VRAM slots assigned in open(), filled from file in attach()
    uint8_t* swap_buf[2] = {nullptr, nullptr};               // pinned staging for 2-way VRAM<->RAM promote swaps
    size_t swap_buf_cap[2] = {0, 0};
    uint64_t ram_total = 0;
    // the cards' caches: main MoE layers in cache[r] (0..main_slots-1) and MTP layer in mtp_cache[r] (main_slots..total-1)
    core::ExpertCache cache[2], mtp_cache[2];
    int64_t total_slots[2] = {0, 0}, main_slots[2] = {0, 0}, mtp_slots[2] = {0, 0};
    std::vector<std::vector<int32_t>> lslots[2];
    std::vector<int32_t> slot_layer[2], slot_exp[2];
    // the placement and the policy's counts
    std::vector<uint8_t> owner, on_gpu;   // on_gpu: the tables' snapshot (the doorbell's view), written by place() only
    std::vector<int32_t> slot;
    std::vector<uint16_t> looks, uses;
    std::vector<uint64_t> stamp;
    uint64_t tick = 0, token = 0, floor_bytes = 0, gen = 0, dirty_mask = ~0ull;
    bool shrunk[2] = {false, false}, inflight[2] = {false, false}, wait_copy[2] = {false, false};
    std::vector<std::pair<int, int>> evicted[2];   // (layer, expert) a lend took off each card
    std::vector<Copy> pending[2];
    // device tables (each rank's on its card; the ring table on dev0) and their pinned staging
    unsigned long long *d_tab[2] = {}, *h_tab[2] = {}, *d_ring = nullptr, *h_ring = nullptr;
    uint8_t *d_mask[2] = {}, *h_mask[2] = {};
    cudaEvent_t up_ev[2] = {};          // the last upload has read the staging
    cudaEvent_t copy_done_ev[2] = {};   // recorded on copy_st[r] after promotion H2D copies
    cudaEvent_t win_ev = nullptr;       // end of the last window on dev0 (doorbell rings done before mutating on_gpu)
    bool win_armed = false;
    // the windows' choices: device [NL][pairs] on dev0, two pinned host buffers (one being written, one to learn)
    int32_t* d_log = nullptr;
    int32_t* h_log[2] = {};
    int log_rows[2] = {0, 0}, log_last = -1;
    bool log_closed[2] = {false, false};
    uint64_t log_seq[2] = {0, 0}, log_next = 0;
    std::vector<uint8_t> kept[2], log_on[2];   // log_on: the snapshot the logged window ran with (its hits and misses)
    cudaEvent_t log_ev[2] = {};
    std::vector<cudaEvent_t> done_ev[2];
    cudaStream_t copy_st[2] = {};
    // the doorbell (rank 0): mapped bell, inputs [rows_cap][width], choices [pairs], the host's rows [pairs][width]
    MoeBell *bell = nullptr, *bell_dev = nullptr;
    uint32_t* seq = nullptr;
    float *x_m = nullptr, *x_dev = nullptr, *out_m = nullptr, *out_dev = nullptr;
    int32_t *ids_m = nullptr, *ids_dev = nullptr;
    uint8_t* acts = nullptr;
    size_t act_stride = 0;
    std::vector<uint8_t> quant;
    std::vector<int32_t> ids_snap;
    std::vector<cpu::ExpertJobMulti> jobs;
    std::vector<int> job_of;
    bool sparse_down_on = false;
    size_t down_off = 0, down_bytes = 0;
    std::unique_ptr<cpu::ExpertPool> pool;
    // optional peer GPUs holding the cold expert store (hybrid TP=2 + Peer mode; no RAM tier or CPU pool)
    std::vector<std::unique_ptr<core::PeerExperts>> peers;
    std::vector<int8_t> peer_card_map;      // [NL * NE] -> peer index (0..P-1) or -1
    std::vector<int32_t> peer_slot_map;     // [NL * NE] -> slot index on that peer or -1
    std::vector<int64_t> peer_slot_count;   // [P]
    std::vector<uint64_t> peer_byte_count;  // [P]
    kernels::NativeExpertLayout peer_layout{};
    std::vector<int32_t> peer_kind;         // [pairs] for peer card 0 (run on server thread)
    std::vector<uint8_t> peer_ran;          // [P]
    struct PeerWorker {
        int card = 0;
        std::vector<int32_t> kind;
        int layer = 0, rows = 0;
        std::atomic<uint64_t> go{0}, done{0};
        std::atomic<bool> stop{false}, napping{false};
        std::atomic<uint32_t> wakes{0};
        std::mutex nap_mu;
        std::condition_variable nap_cv;
        std::thread th;
    };
    std::vector<std::unique_ptr<PeerWorker>> peer_workers;  // dedicated persistent threads for peer cards c >= 1
    uint64_t peer_gen = 0;
    uint8_t* refill_bounce = nullptr;                       // persistent pinned portable [64 * slot_bytes] for peer refill
    std::thread server;
    std::atomic<bool> stop{false}, napping{false};
    std::atomic<uint32_t> wakes{0};
    std::mutex nap_mu;
    std::condition_variable nap_cv;
    mutable std::mutex err_mu;
    std::string error;
    std::atomic<int64_t> hits{0}, lookups{0}, offloaded{0};

    ~Impl() {
        if (server.joinable()) {
            std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
            stop.store(true, std::memory_order_seq_cst);
            { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_all(); }
            server.join();
        }
        for (auto& pw : peer_workers) {
            if (!pw) continue;
            pw->stop.store(true, std::memory_order_seq_cst);
            { std::lock_guard<std::mutex> lk(pw->nap_mu); pw->nap_cv.notify_all(); }
            if (pw->th.joinable()) pw->th.join();
        }
        peer_workers.clear();
        peers.clear();
        for (int r = 0; r < 2; ++r) {
            const core::OnDevice on(dev[r]);
            if (copy_st[r]) cudaStreamSynchronize(copy_st[r]), cudaStreamDestroy(copy_st[r]);
            for (cudaEvent_t e : done_ev[r]) if (e) cudaEventDestroy(e);
            for (cudaEvent_t e : {up_ev[r], copy_done_ev[r], log_ev[r], r == 0 ? win_ev : nullptr}) if (e) cudaEventDestroy(e);
            for (void* d : {(void*) d_tab[r], (void*) d_mask[r],
                            r == 0 ? (void*) d_ring : nullptr, r == 0 ? (void*) d_log : nullptr,
                            r == 0 ? (void*) seq : nullptr})
                if (d) cudaFree(d);
            cache[r].close();
            mtp_cache[r].close();
        }
        for (void* h : {(void*) h_tab[0], (void*) h_tab[1], (void*) h_ring, (void*) h_mask[0], (void*) h_mask[1],
                        (void*) h_log[0], (void*) h_log[1], (void*) bell, (void*) x_m, (void*) ids_m, (void*) out_m,
                        (void*) refill_bounce, (void*) swap_buf[0], (void*) swap_buf[1]})
            if (h) cudaFreeHost(h);
        if (acts) platform::free_aligned(acts);
        if (pins.size() == ram.size())
            for (size_t l = 0; l < ram.size(); ++l) core::unpin_ram(ram[l].data(), pins[l]);
        for (auto& sc : spill_chunks)
            if (sc) core::unpin_ram(sc->mem.data(), sc->pin);
        spill_chunks.clear();
        spill.clear();
    }

    size_t tab_n() const { return (size_t) NL * NE; }
    int ranked(int l, int r) const { return rank.empty() ? r : rank[(size_t) l * NE + r]; }
    uint64_t blob_bytes(int l) const { return cfg.layers[(size_t) l].blob_bytes; }
    const uint8_t* host_blob(int l, int e) const {
        const size_t idx = (size_t) l * NE + e;
        if (idx < ram_slot.size()) {
            const int32_t rs = ram_slot[idx];
            if (rs >= 0 && (size_t) l < ram.size())
                return ram[(size_t) l].data() + (size_t) rs * blob_bytes(l);
        }
        if (!spill.empty()) {
            if (auto it = spill.find(idx); it != spill.end()) return it->second.ptr;
        }
        return nullptr;
    }
    bool is_host_pinned(int l, int e) const {
        const size_t idx = (size_t) l * NE + e;
        if (idx < ram_slot.size() && ram_slot[idx] >= 0)
            return (size_t) l < pinned.size() && pinned[(size_t) l];
        if (!spill.empty()) {
            if (auto it = spill.find(idx); it != spill.end()) return it->second.is_pinned;
        }
        return false;
    }
    bool is_mtp_slot(int r, int32_t s) const { return mtp && s >= main_slots[r]; }
    bool live(int r, int32_t s) const {
        if (s < 0) return false;
        if (is_mtp_slot(r, s)) return mtp_cache[r].valid() && (s - main_slots[r]) < mtp_cache[r].slots();
        return cache[r].valid() && s < cache[r].slots();
    }
    uint8_t* slot_ptr(int r, int32_t s) {
        return is_mtp_slot(r, s) ? mtp_cache[r].device_slot(s - main_slots[r]) : cache[r].device_slot(s);
    }
    const uint8_t* slot_ptr(int r, int32_t s) const {
        return is_mtp_slot(r, s) ? mtp_cache[r].device_slot(s - main_slots[r]) : cache[r].device_slot(s);
    }

    template <class F>
    void on_rank(int r, TpWorker& worker, F&& f) {
        if (r == 0) { const core::OnDevice on(dev[0]); f(); }
        else worker.run(std::function<void()>(f));
    }

    void fail(const std::string& why) {
        { std::lock_guard<std::mutex> lk(err_mu); if (error.empty()) error = why; }
        basalt::log::error("basalt mistral5", "tensor-mode experts: %s", why.c_str());
        if (bell) std::atomic_ref<uint32_t>(bell->abort).store(1, std::memory_order_release);
    }
    uint64_t all_layers_mask() const { return NL < 64 ? ((1ull << NL) - 1ull) : ~0ull; }
    void assign(int l, int e, int r, int32_t s) { const size_t idx = (size_t) l * NE + e; owner[idx] = (uint8_t) r; slot[idx] = s; slot_exp[r][(size_t) s] = e; dirty_mask |= (1ull << l); ++gen; }
    void evict(int l, int e) { const size_t idx = (size_t) l * NE + e; if (owner[idx] == kCpu) return; slot_exp[owner[idx]][(size_t) slot[idx]] = -1; owner[idx] = kCpu; slot[idx] = -1; uses[idx] = 0; dirty_mask |= (1ull << l); ++gen; }

    // Incremental per-layer table rebuild (only layers in `mask`).
    void place(TpWorker& worker, uint64_t mask) {
        worker.run_pair(
            [&] {
                const core::OnDevice on(dev[0]);
                if (win_armed && win_ev) { (void) cudaEventSynchronize(win_ev); win_armed = false; }
                if (up_ev[0]) (void) cudaEventSynchronize(up_ev[0]);
            },
            [&] {
                if (up_ev[1]) (void) cudaEventSynchronize(up_ev[1]);
            });
        const size_t mtp_base = mtp ? (size_t) NM * NE : tab_n();
        int mtp_off = 0;
        for (int l = 0; l < NL; ++l) {
            if (((mask >> l) & 1ull) == 0) continue;
            const size_t base = (size_t) l * NE;
            for (int e = 0; e < NE; ++e) {
                const size_t idx = base + e;
                int o = owner[idx];
                if (o != kCpu && !live(o, slot[idx])) evict(l, e), o = kCpu;
                for (int r = 0; r < 2; ++r) h_tab[r][idx] = o == r ? (unsigned long long) slot_ptr(r, slot[idx]) : 0ull;
                h_ring[idx] = o != kCpu ? 1ull : 0ull;
                // draft_chain_tp2 never rings CPU for MTP experts, so Rank 0 claims only GPU 0 residents on MTP layer.
                h_mask[0][idx] = idx >= mtp_base ? (o == 0 ? 1 : 0) : (o != 1 ? 1 : 0);
                h_mask[1][idx] = o == 1 ? 1 : 0;
                on_gpu[idx] = o != kCpu ? 1 : 0;
                if (idx >= mtp_base && o == kCpu) ++mtp_off;
            }
        }
        if (mtp_off > 0 && !shrunk[0] && !shrunk[1])
            basalt::log::warn("basalt mistral5", "tensor-mode experts: %d/%d MTP experts off-card (skipped during drafting)", mtp_off, NE);
    }

    bool upload(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, uint64_t mask, bool bg_copy = false) {
        const int lim = bg_copy ? NM : NL;
        const size_t full_n = (size_t) lim * NE;
        const uint64_t all = bg_copy ? (NM < 64 ? ((1ull << NM) - 1ull) : ~0ull) : all_layers_mask();
        const bool full = (mask & all) == all || std::popcount(mask & all) >= 3;
        bool ok[2] = {true, true};
        std::string e[2];
        auto copy_rank = [&](int r, cudaStream_t st) {
            if (!bg_copy && wait_copy[r] && copy_done_ev[r])
                ok[r] = cuda_ok(cudaStreamWaitEvent(st, copy_done_ev[r], 0), "copy wait", e[r]);
            else if (bg_copy && !done_ev[r].empty() && done_ev[r].back())
                ok[r] = cuda_ok(cudaStreamWaitEvent(st, done_ev[r].back(), 0), "bg layer wait", e[r]);
            if (!ok[r]) return;
            if (full) {
                const size_t tb = full_n * sizeof(unsigned long long);
                ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r], h_tab[r], tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                        (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring, h_ring, tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                        cuda_ok(cudaMemcpyAsync(d_mask[r], h_mask[r], full_n, cudaMemcpyHostToDevice, st), "mask", e[r]);
            } else {
                const size_t row_tb = (size_t) NE * sizeof(unsigned long long);
                for (int l = 0; l < lim && ok[r]; ++l) {
                    if (((mask >> l) & 1ull) == 0) continue;
                    const size_t off = (size_t) l * NE;
                    ok[r] = cuda_ok(cudaMemcpyAsync(d_tab[r] + off, h_tab[r] + off, row_tb, cudaMemcpyHostToDevice, st), "table", e[r]) &&
                            (r != 0 || cuda_ok(cudaMemcpyAsync(d_ring + off, h_ring + off, row_tb, cudaMemcpyHostToDevice, st), "ring", e[r])) &&
                            cuda_ok(cudaMemcpyAsync(d_mask[r] + off, h_mask[r] + off, (size_t) NE, cudaMemcpyHostToDevice, st), "mask", e[r]);
                }
            }
            if (ok[r]) ok[r] = cuda_ok(cudaEventRecord(up_ev[r], st), "upload event", e[r]);
            if (ok[r] && bg_copy) ok[r] = cuda_ok(cudaEventRecord(copy_done_ev[r], st), "bg copy_done", e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); copy_rank(0, bg_copy ? copy_st[0] : st0); },
                        [&] { copy_rank(1, bg_copy ? copy_st[1] : st1); });
        if (ok[0] && ok[1]) {
            dirty_mask &= ~mask;
            if (bg_copy) inflight[0] = inflight[1] = wait_copy[0] = wait_copy[1] = true;
            else wait_copy[0] = wait_copy[1] = false;
            return true;
        }
        err = ok[0] ? e[1] : e[0];
        return false;
    }

    bool ready(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err, bool force) {
        const uint64_t mask = force ? all_layers_mask() : (dirty_mask & all_layers_mask());
        if (mask == 0 && !wait_copy[0] && !wait_copy[1]) return true;
        if (mask != 0) { place(worker, mask); return upload(st0, st1, worker, err, mask); }
        bool ok[2] = {true, true};
        std::string e[2];
        worker.run_pair(
            [&] { const core::OnDevice on(dev[0]); if (wait_copy[0] && copy_done_ev[0]) ok[0] = cuda_ok(cudaStreamWaitEvent(st0, copy_done_ev[0], 0), "copy wait", e[0]); },
            [&] { if (wait_copy[1] && copy_done_ev[1]) ok[1] = cuda_ok(cudaStreamWaitEvent(st1, copy_done_ev[1], 0), "copy wait", e[1]); });
        if (ok[0] && ok[1]) wait_copy[0] = wait_copy[1] = false; else err = ok[0] ? e[1] : e[0];
        return ok[0] && ok[1];
    }

    void settle(TpWorker& worker) {
        for (int r = 0; r < 2; ++r) {
            if (!inflight[r]) continue;
            cudaError_t ce = cudaSuccess;
            on_rank(r, worker, [&] { ce = cudaStreamSynchronize(copy_st[r]); });
            if (ce != cudaSuccess) fail("GPU " + std::to_string(dev[r]) + " expert copies: " + cudaGetErrorString(ce));
            inflight[r] = wait_copy[r] = false;
        }
    }

    void issue(TpWorker& worker) {
        if (pending[0].empty() && pending[1].empty()) return;
        auto issue_r = [&](int r) {
            if (pending[r].empty()) return;
            size_t n_swaps = 0;
            for (const Copy& c : pending[r]) if (c.swap_victim >= 0) ++n_swaps;
            if (n_swaps > swap_buf_cap[r]) {
                if (swap_buf[r]) { cudaFreeHost(swap_buf[r]); swap_buf[r] = nullptr; swap_buf_cap[r] = 0; }
                const size_t cap = std::max<size_t>(n_swaps, 32);
                if (cudaHostAlloc((void**) &swap_buf[r], cap * (size_t) cfg.slot_bytes, cudaHostAllocPortable) != cudaSuccess)
                    return fail("swap staging alloc failed");
                swap_buf_cap[r] = cap;
            }
            int last = -1;
            size_t si = 0;
            struct SwapDone { int layer; int new_e; int victim; int32_t rs; uint8_t* buf; uint64_t bytes; };
            std::vector<SwapDone> swaps;
            swaps.reserve(n_swaps);
            for (const Copy& c : pending[r]) {
                const int grp = c.layer / 4;
                cudaError_t ce = grp != last ? cudaStreamWaitEvent(copy_st[r], done_ev[r][(size_t) grp], 0) : cudaSuccess;
                last = grp;
                if (ce == cudaSuccess && c.swap_victim >= 0) {
                    uint8_t* sb = swap_buf[r] + (si++) * (size_t) cfg.slot_bytes;
                    ce = cudaMemcpyAsync(sb, slot_ptr(r, c.slot), (size_t) c.bytes, cudaMemcpyDeviceToHost, copy_st[r]);
                    if (ce == cudaSuccess)
                        ce = cudaMemcpyAsync(slot_ptr(r, c.slot), c.blob, (size_t) c.bytes, cudaMemcpyHostToDevice, copy_st[r]);
                    swaps.push_back({c.layer, c.swap_e, c.swap_victim, c.swap_rs, sb, c.bytes});
                } else if (ce == cudaSuccess) {
                    ce = cudaMemcpyAsync(slot_ptr(r, c.slot), c.blob, (size_t) c.bytes, cudaMemcpyHostToDevice, copy_st[r]);
                }
                if (ce != cudaSuccess) return fail(std::string("promotion copy: ") + cudaGetErrorString(ce));
            }
            if (!swaps.empty()) {
                if (const cudaError_t ce = cudaStreamSynchronize(copy_st[r]); ce != cudaSuccess)
                    return fail(std::string("swap sync: ") + cudaGetErrorString(ce));
                for (const SwapDone& sw : swaps) {
                    uint8_t* dst = ram[(size_t) sw.layer].data() + (size_t) sw.rs * sw.bytes;
                    std::memcpy(dst, sw.buf, (size_t) sw.bytes);
                    ram_slot[(size_t) sw.layer * NE + sw.victim] = sw.rs;
                    ram_slot[(size_t) sw.layer * NE + sw.new_e] = -1;
                }
            }
            if (const cudaError_t ce = cudaEventRecord(copy_done_ev[r], copy_st[r]); ce != cudaSuccess)
                return fail(std::string("copy done event: ") + cudaGetErrorString(ce));
            inflight[r] = wait_copy[r] = true;
            pending[r].clear();
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); issue_r(0); }, [&] { issue_r(1); });
    }

    // ---- the policy: lookups, recency and promotions ------------------------------------------------------------------

    // The live slot of layer l on card r a promotion takes: an empty one, else the coldest not used this pass.
    // Iterate in reverse (coldest depth first) so ties at looks==0, stamp==0 evict the coldest profile expert first.
    bool victim(int r, int l, uint64_t pass0, int32_t& vs, uint16_t& vl, uint64_t& vt, bool& empty) const {
        bool found = false;
        const auto& ls = lslots[r][(size_t) l];
        for (auto it = ls.rbegin(); it != ls.rend(); ++it) {
            const int32_t s = *it;
            if (!live(r, s)) continue;
            const int32_t x = slot_exp[r][(size_t) s];
            if (x < 0) {
                vs = s, vl = 0, vt = 0, empty = true;
                return true;
            }
            const size_t idx = (size_t) l * NE + x;
            if (stamp[idx] >= pass0) continue;
            if (!found || core::policy::yields_before(looks[idx], stamp[idx], vl, vt)) {
                vs = s, vl = looks[idx], vt = stamp[idx], empty = false;
                found = true;
            }
        }
        return found;
    }

    // Expert e of layer l (in RAM, earned its slot) onto the card with the colder victim (rank 1 on a tie).
    bool promote(int l, int e, uint64_t pass0, int max_per_card) {
        int32_t vs[2];
        uint16_t vl[2];
        uint64_t vt[2];
        bool em[2] = {false, false}, has[2];
        for (int r = 0; r < 2; ++r) has[r] = (int) pending[r].size() < max_per_card && victim(r, l, pass0, vs[r], vl[r], vt[r], em[r]);
        if (!has[0] && !has[1]) return false;
        int r = has[0] ? 0 : 1;
        if (has[0] && has[1]) r = em[0] != em[1] ? (em[0] ? 0 : 1) : (core::policy::yields_before(vl[0], vt[0], vl[1], vt[1]) ? 0 : 1);
        if (!em[r] && (int) looks[(size_t) l * NE + e] < (int) vl[r] + kAdmitMargin) return false;
        const size_t e_idx = (size_t) l * NE + e;
        const uint8_t* hb = host_blob(l, e);
        if (!hb) return false;
        const int32_t e_rs = e_idx < ram_slot.size() ? ram_slot[e_idx] : -1;
        int swap_v = -1;
        if (!em[r]) {
            const int v = slot_exp[r][(size_t) vs[r]];
            const size_t v_idx = (size_t) l * NE + v;
            const bool v_in_ram = v_idx < ram_slot.size() && ram_slot[v_idx] >= 0;
            if (!v_in_ram) {
                if (e_rs < 0) return false;   // cannot 2-way swap without a pinned RAM slot from e
                swap_v = v;
            }
            evict(l, v);
        }
        assign(l, e, r, vs[r]);
        pending[r].push_back(Copy{vs[r], l, hb, blob_bytes(l), e, swap_v, swap_v >= 0 ? e_rs : -1});
        return true;
    }

    // One closed window's kept rows through the counts: deduplicated per layer (matching ExpertTier::lookup/promote so
    // an expert seen on 2 rows of the same window does not immediately thrash a profile-seeded resident).
    void learn_one(int b) {
        const int rows = log_rows[b];
        int kept_n = 0;
        for (int r = 0; r < rows; ++r) kept_n += kept[b][(size_t) r] != 0;
        if (kept_n == 0) return;
        if (core::policy::crosses(token, (uint64_t) kept_n, (uint64_t) kVictimHalfLife))
            for (uint16_t& u : looks) u >>= 1;
        token += (uint64_t) kept_n;
        const uint64_t pass0 = tick + 1;
        int claims = 0;
        const int cap = std::min(kClaimsPerRow * std::max(kept_n, 1), kPromoteCap);
        const int per_card = std::max(1, (cap + 1) / 2);
        std::vector<int> uniq, cand;
        for (int l = 0; l < NM; ++l) {
            const int32_t* ids = h_log[b] + (size_t) l * pairs;
            uniq.clear();
            cand.clear();
            for (int r = 0; r < rows; ++r) {
                if (!kept[b][(size_t) r]) continue;
                ++tick;
                for (int j = 0; j < k; ++j) {
                    const int e = ids[r * k + j];
                    if (e < 0 || e >= NE) continue;
                    const size_t idx = (size_t) l * NE + e;
                    stamp[idx] = tick;
                    lookups.fetch_add(1, std::memory_order_relaxed);
                    (log_on[b][idx] ? hits : offloaded).fetch_add(1, std::memory_order_relaxed);
                    if (std::find(uniq.begin(), uniq.end(), e) == uniq.end()) uniq.push_back(e);
                }
            }
            for (const int e : uniq) {
                const size_t idx = (size_t) l * NE + e;
                core::policy::count_look(looks[idx]);
                if (peers.empty() && owner[idx] == kCpu && !cfg.diag_tier_frozen && pinned[(size_t) l] &&
                    core::policy::count_use(uses[idx], kAdmitUses))
                    cand.push_back(e);
            }
            for (const int e : cand)
                if (claims < cap && owner[(size_t) l * NE + e] == kCpu && promote(l, e, pass0, per_card)) ++claims;
        }
    }

    // The closed windows' logs, oldest first.
    void learn() {
        for (;;) {
            int b = -1;
            for (int i = 0; i < 2; ++i)
                if (log_closed[i] && log_rows[i] > 0 && (b < 0 || log_seq[i] < log_seq[b])) b = i;
            if (b < 0) return;
            if (const cudaError_t ce = cudaEventSynchronize(log_ev[b]); ce != cudaSuccess)
                return fail(std::string("choice log: ") + cudaGetErrorString(ce));
            learn_one(b);
            log_rows[b] = 0;
            log_closed[b] = false;
        }
    }

    void close_logs() {
        for (int b = 0; b < 2; ++b) log_closed[b] = log_rows[b] > 0;
    }

    // ---- the doorbell: rank 0's CPU pool (or peer GPUs) computes the pairs off R0/R1 ----------------------------------

    void peer_worker_loop(PeerWorker& pw) {
        auto* peer = peers[(size_t) pw.card].get();
        if (const cudaError_t ce = cudaSetDevice(peer->device()); ce != cudaSuccess) {
            fail(std::string("selecting peer worker: ") + cudaGetErrorString(ce));
            return;
        }
        uint64_t last = 0;
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = pw.wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            const uint64_t g = pw.go.load(std::memory_order_acquire);
            if (g != last) {
                last = g;
                std::string err;
                if (!peer->launch_layout(pw.layer, peer_layout, x_m, ids_m, pw.rows, k, pw.kind.data(), err, out_m) ||
                    !peer->finish(out_m, err)) {
                    fail("peer GPU " + std::to_string(peer->device()) + ": " + err);
                }
                pw.done.store(g, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                spins = 0;
                continue;
            }
            if (pw.stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = pw.wakes.load(std::memory_order_acquire); wk != seen) seen = wk, busy = now;
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(pw.nap_mu);
            pw.napping.store(true, std::memory_order_seq_cst);
            pw.nap_cv.wait_for(lk, kNap, [&] {
                return pw.wakes.load(std::memory_order_seq_cst) != seen || pw.stop.load(std::memory_order_relaxed) ||
                       pw.go.load(std::memory_order_acquire) != last;
            });
            pw.napping.store(false, std::memory_order_relaxed);
        }
    }

    void run(int layer, int rows) {
        const size_t base = (size_t) layer * NE;
        const int n_pairs = rows * k;
        if (!peers.empty()) {
            std::fill(peer_ran.begin(), peer_ran.end(), (uint8_t) 0);
            const uint64_t gen = !peer_workers.empty() ? ++peer_gen : 0;
            // Dispatch peer cards c >= 1 onto their dedicated spinning threads first (parallel across all peer GPUs).
            for (size_t ci = peers.size(); ci-- > 1;) {
                auto& pw = *peer_workers[ci - 1];
                bool any = false;
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = std::atomic_ref<int32_t>(ids_m[p]).load(std::memory_order_relaxed);
                    pw.kind[(size_t) p] =
                        (e >= 0 && e < NE && !on_gpu[base + e] && peer_card_map[base + e] == (int8_t) ci) ? 2 : 0;
                    any = any || pw.kind[(size_t) p] == 2;
                }
                if (!any) continue;
                pw.layer = layer;
                pw.rows = rows;
                pw.go.store(gen, std::memory_order_release);
                if (pw.napping.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(pw.nap_mu);
                    pw.nap_cv.notify_one();
                }
                peer_ran[ci] = 1;
            }
            // Peer card 0 runs on this thread (already permanently set to peers[0]->device()).
            {
                bool any = false;
                for (int p = 0; p < n_pairs; ++p) {
                    const int e = std::atomic_ref<int32_t>(ids_m[p]).load(std::memory_order_relaxed);
                    peer_kind[(size_t) p] =
                        (e >= 0 && e < NE && !on_gpu[base + e] && peer_card_map[base + e] == 0) ? 2 : 0;
                    any = any || peer_kind[(size_t) p] == 2;
                }
                if (any) {
                    std::string err;
                    if (!peers[0]->launch_layout(layer, peer_layout, x_m, ids_m, rows, k, peer_kind.data(), err, out_m)) {
                        fail("peer GPU " + std::to_string(peers[0]->device()) + ": " + err);
                    } else {
                        peer_ran[0] = 1;
                    }
                }
            }
            if (peer_ran[0]) {
                std::string err;
                if (!peers[0]->finish(out_m, err))
                    fail("peer GPU " + std::to_string(peers[0]->device()) + ": " + err);
            }
            for (size_t c = 1; c < peers.size(); ++c) {
                if (!peer_ran[c]) continue;
                auto& pw = *peer_workers[c - 1];
                while (pw.done.load(std::memory_order_acquire) != gen) basalt::platform::cpu_relax();
            }
            return;
        }
        for (int p = 0; p < n_pairs; ++p)
            ids_snap[(size_t) p] = std::atomic_ref<int32_t>(ids_m[p]).load(std::memory_order_relaxed);
        std::fill(job_of.begin(), job_of.end(), -1);
        std::fill(quant.begin(), quant.end(), 0);
        int nj = 0;
        for (int p = 0; p < n_pairs; ++p) {
            const int e = ids_snap[(size_t) p], r = p / k;
            if (e < 0 || e >= NE || on_gpu[base + e]) continue;
            const uint8_t* hb = host_blob(layer, e);
            if (!hb) continue;
            int& j = job_of[(size_t) e];
            if (j < 0 || jobs[(size_t) j].nt == cpu::MAXT) {
                j = nj++;
                jobs[(size_t) j] = cpu::ExpertJobMulti{};
                jobs[(size_t) j].blob = hb;
            }
            cpu::ExpertJobMulti& job = jobs[(size_t) j];
            job.nact[job.nt] = acts + (size_t) r * act_stride;
            job.out[job.nt++] = out_m + (size_t) p * width;
            quant[(size_t) r] = 1;
        }
        const cpu::NativeFmt& f = fmt[(size_t) layer];
        for (int r = 0; r < rows; ++r)
            if (quant[(size_t) r]) cpu::native_quant_act(f, x_m + (size_t) r * width, acts + (size_t) r * act_stride);
        if (nj > 0 && pool->start_split_multi_native(f, jobs.data(), nj)) pool->finish_split_multi_native();
    }

    void serve() {
        if (!peers.empty()) {
            if (const cudaError_t ce = cudaSetDevice(peers[0]->device()); ce != cudaSuccess) {
                fail(std::string("selecting peer GPU ") + std::to_string(peers[0]->device()) + ": " +
                     cudaGetErrorString(ce));
                return;
            }
        }
        std::atomic_ref<uint32_t> ring(bell->ring), ticket(bell->ticket), fin(bell->done);
        auto busy = std::chrono::steady_clock::now();
        uint32_t seen = wakes.load(std::memory_order_relaxed), spins = 0;
        for (;;) {
            if (const uint32_t w = ring.load(std::memory_order_acquire)) {
                const uint32_t visit = ticket.load(std::memory_order_relaxed);
                ring.store(0, std::memory_order_relaxed);
                const int layer = (int) (w >> 8 & 0xffu), rows = (int) (w >> 16);
                if (layer < NL && rows <= rows_cap) run(layer, rows);
                else fail("the doorbell rang for layer " + std::to_string(layer) + " with " + std::to_string(rows) + " rows");
                fin.store(visit, std::memory_order_release);
                busy = std::chrono::steady_clock::now();
                continue;
            }
            if (stop.load(std::memory_order_relaxed)) return;
            basalt::platform::cpu_relax();
            if ((++spins & 63u) != 0) continue;
            const auto now = std::chrono::steady_clock::now();
            if (const uint32_t wk = wakes.load(std::memory_order_acquire); wk != seen) seen = wk, busy = now;
            if (now - busy < kSpin) continue;
            std::unique_lock<std::mutex> lk(nap_mu);
            napping.store(true, std::memory_order_seq_cst);
            nap_cv.wait_for(lk, kNap, [&] { return wakes.load(std::memory_order_seq_cst) != seen || stop.load(std::memory_order_relaxed) || ring.load(std::memory_order_acquire) != 0; });
            napping.store(false, std::memory_order_relaxed);
        }
    }

    void wake() {
        wakes.fetch_add(1, std::memory_order_seq_cst);
        if (napping.load(std::memory_order_seq_cst)) { std::lock_guard<std::mutex> lk(nap_mu); nap_cv.notify_one(); }
        for (auto& pw : peer_workers) {
            if (!pw) continue;
            pw->wakes.fetch_add(1, std::memory_order_seq_cst);
            if (pw->napping.load(std::memory_order_seq_cst)) {
                std::lock_guard<std::mutex> lk(pw->nap_mu);
                pw->nap_cv.notify_one();
            }
        }
    }

    bool free_bytes(TpWorker& worker, uint64_t out[2]) {
        bool ok = true;
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] {
                size_t f = 0, t = 0;
                if (core::gpu_mem_info(&f, &t) != cudaSuccess) { cudaGetLastError(); ok = false; }
                out[r] = f;
            });
        return ok;
    }

    // Slots each card holds beside its fixed bytes, the reserve and the RAM tier's page tables; then the slot layout.
    bool size_caches(TpWorker& worker, std::string& err) {
        uint64_t fr[2];
        if (!free_bytes(worker, fr)) return refuse(err, "cannot read the cards' free memory");
        const uint64_t side = tp_cache_side_bytes(floor_bytes, ram_total, NL, NE, pairs);
        const uint64_t need[2] = {cfg.need_r0, cfg.need_r1};
        int64_t avail[2];
        for (int r = 0; r < 2; ++r) avail[r] = fr[r] > need[r] + side ? (int64_t) ((fr[r] - need[r] - side) / cfg.slot_bytes) : 0;
        const int fixed = cfg.diag_tier_vram;
        TpSlotSplit sp;
        if (cfg.expert_cache > 0) {
            if (!tp_exact_slots(sp, avail, NM, NE, mtp, cfg.expert_cache, fixed, fr[0] + fr[1], cfg.vram_reserve_mib, err))
                return false;
        } else {
            sp = tp_split_slots(avail, NM, NE, cfg.top_k, mtp, fixed, cfg.layer_weights);
            for (int r = 0; r < 2; ++r)
                if (sp.short_of[r] >= 0)
                    basalt::log::warn("basalt mistral5", "gpu-mode tensor experts: GPU %d holds %lld of the %lld asked a layer",
                                      dev[r], (long long) sp.short_of[r], (long long) (r == 0 ? (fixed + 1) / 2 : fixed / 2));
        }
        const int64_t* mtp_n = sp.mtp_n;
        std::vector<int64_t>* counts = sp.counts;
        const int64_t nm = std::max(NM, 1);
        // main layers depth-interleaved in cache[r] (0..main_slots-1); MTP layer in its own mtp_cache[r] (main_slots..total-1)
        for (int r = 0; r < 2; ++r) {
            int64_t maxd = 0, sum = 0;
            for (int64_t c : counts[r]) maxd = std::max(maxd, c), sum += c;
            main_slots[r] = sum;
            mtp_slots[r] = mtp_n[r];
            total_slots[r] = sum + mtp_n[r];
            lslots[r].assign((size_t) NL, {});
            slot_layer[r].assign((size_t) total_slots[r], -1);
            slot_exp[r].assign((size_t) total_slots[r], -1);
            int32_t s = 0;
            for (int64_t d = 0; d < maxd; ++d)
                for (int l = 0; l < NM; ++l)
                    if (d < counts[r][(size_t) l]) lslots[r][(size_t) l].push_back(s), slot_layer[r][(size_t) s++] = l;
            for (int64_t i = 0; i < mtp_n[r]; ++i) lslots[r][(size_t) NM].push_back(s), slot_layer[r][(size_t) s++] = NM;
        }
        for (int r = 0; r < 2; ++r) {
            bool ok = true;
            std::string e;
            on_rank(r, worker, [&] {
                if (main_slots[r] > 0) {
                    cache[r].set_segment_bytes(kSegBytes);
                    ok = cache[r].open(main_slots[r], NM, NE, (int64_t) cfg.slot_bytes, e);
                }
                if (ok && mtp && mtp_slots[r] > 0) {
                    mtp_cache[r].set_segment_bytes(kSegBytes);
                    ok = mtp_cache[r].open(mtp_slots[r], 1, NE, (int64_t) cfg.slot_bytes, e);
                }
            });
            if (!ok) return refuse(err, "GPU " + std::to_string(dev[r]) + " cache: " + e);
            basalt::log::info("basalt mistral5", "tensor-mode experts: GPU %d holds %lld slots (%.2f GiB), %lld a main layer on "
                              "average, %lld of the drafter's", dev[r], (long long) total_slots[r],
                              (double) total_slots[r] * cfg.slot_bytes / 1073741824.0, (long long) (main_slots[r] / nm),
                              (long long) mtp_n[r]);
        }
        return true;
    }

    // ---- lend / reclaim -----------------------------------------------------------------------------------------------

    // Plan host-side compaction moves (and transient pinned D2H spills for VRAM-only experts) for card r.
    void plan_compact(int r, int64_t keep_main, int64_t keep_mtp,
                      std::vector<std::pair<int32_t, int32_t>>& moves,
                      std::vector<std::tuple<int32_t, uint8_t*, uint64_t>>& spills) {
        moves.clear();
        spills.clear();
        struct PendingSpill { int32_t old_s; size_t idx; uint64_t bb; };
        std::vector<PendingSpill> need;
        for (int l = 0; l < NL; ++l) {
            const bool is_m = mtp && l == NM;
            const int64_t keep_lim = is_m ? (keep_mtp >= 0 ? main_slots[r] + keep_mtp : -1) : keep_main;
            if (keep_lim < 0) continue;
            std::vector<int32_t> keep_s, free_s;
            std::vector<int> res;
            for (const int32_t s : lslots[r][(size_t) l]) {
                if (s < keep_lim) keep_s.push_back(s);
                if (live(r, s) && slot_exp[r][(size_t) s] >= 0) res.push_back(slot_exp[r][(size_t) s]);
            }
            std::stable_sort(res.begin(), res.end(), [&](int a, int b) {
                const size_t ia = (size_t) l * NE + a, ib = (size_t) l * NE + b;
                // Keep VRAM-only experts (no RAM copy) in VRAM during lend() so 100K prefill does 0 D2H spills.
                const bool a_vram_only = ia < ram_slot.size() && ram_slot[ia] < 0;
                const bool b_vram_only = ib < ram_slot.size() && ram_slot[ib] < 0;
                if (a_vram_only != b_vram_only) return a_vram_only;
                return looks[ia] != looks[ib] ? looks[ia] > looks[ib] : stamp[ia] > stamp[ib];
            });
            const size_t n_keep = std::min(res.size(), keep_s.size());
            const uint64_t bb = blob_bytes(l);
            for (size_t i = n_keep; i < res.size(); ++i) {
                const int e = res[i];
                const size_t idx = (size_t) l * NE + e;
                if (!is_m && peers.empty() && idx < ram_slot.size() && ram_slot[idx] < 0 && spill.find(idx) == spill.end()) {
                    const int32_t old_s = slot[idx];
                    if (live(r, old_s)) need.push_back({old_s, idx, bb});
                }
                evicted[r].emplace_back(l, e);
                evict(l, e);
            }
            for (const int32_t s : keep_s)
                if (slot_exp[r][(size_t) s] < 0) free_s.push_back(s);
            size_t fi = 0;
            for (size_t i = 0; i < n_keep; ++i) {
                const int32_t from = slot[(size_t) l * NE + res[i]];
                if (from < keep_lim) continue;
                moves.emplace_back(from, free_s[fi]);
                slot_exp[r][(size_t) from] = -1;
                assign(l, res[i], r, free_s[fi++]);
            }
        }
        if (!need.empty()) {
            uint64_t total_b = 0;
            for (const auto& ps : need) total_b += ps.bb;
            auto sc = std::make_unique<SpillChunk>();
            const bool huge = !core::pin_reaches_cma(total_b);
            if (sc->mem.allocate(total_b, /*pinned=*/true, huge, /*all_devices=*/true)) {
                if (sc->mem.allocation_pinned()) {
                    sc->is_pinned = true;
                } else {
                    std::vector<core::RamAllocation> one;
                    // Register for fast async DMA if not already allocation-pinned
                    const cudaError_t re = cudaHostRegister(sc->mem.data(), sc->mem.bytes(), cudaHostRegisterPortable);
                    if (re == cudaSuccess) {
                        sc->pin.registered_bytes = sc->mem.bytes();
                        sc->is_pinned = true;
                    } else {
                        cudaGetLastError();
                    }
                }
                const size_t cid = spill_chunks.size();
                uint8_t* base = sc->mem.data();
                uint64_t off = 0;
                for (const auto& ps : need) {
                    spill[ps.idx] = SpillEntry{base + off, cid, sc->is_pinned};
                    spills.emplace_back(ps.old_s, base + off, ps.bb);
                    off += ps.bb;
                }
                sc->live = need.size();
                spill_chunks.push_back(std::move(sc));
            } else {
                fail("cannot allocate transient spill buffer (" + std::to_string(total_b >> 20) + " MiB)");
            }
        }
    }

    bool exec_compact_shrink(int r, int64_t keep_main_b, int64_t keep_mtp_b,
                             const std::vector<std::pair<int32_t, int32_t>>& moves,
                             const std::vector<std::tuple<int32_t, uint8_t*, uint64_t>>& spills) {
        bool ok = true;
        for (const auto& [from, dst_h, len] : spills) {
            if (cudaMemcpyAsync(dst_h, slot_ptr(r, from), (size_t) len, cudaMemcpyDeviceToHost, copy_st[r]) != cudaSuccess)
                ok = false;
        }
        if (!moves.empty()) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(moves.size()); srcs.reserve(moves.size()); lens.reserve(moves.size());
            for (const auto& [from, to] : moves)
                dsts.push_back(slot_ptr(r, to)), srcs.push_back(slot_ptr(r, from)), lens.push_back((size_t) cfg.slot_bytes);
            if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                for (size_t i = 0; i < dsts.size(); ++i)
                    ok = ok && cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyDeviceToDevice, copy_st[r]) == cudaSuccess;
        }
        if (!spills.empty() || !moves.empty()) {
            ok = cudaStreamSynchronize(copy_st[r]) == cudaSuccess && ok;
            if (!ok) fail("moving/spilling experts on GPU " + std::to_string(dev[r]) + " before a lend");
        }
        if (std::string e; ok && keep_mtp_b >= 0 && !mtp_cache[r].shrink(keep_mtp_b, e)) {
            basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d mtp lend: %s", dev[r], e.c_str()); ok = false;
        }
        if (std::string e; ok && keep_main_b >= 0 && !cache[r].shrink(keep_main_b, e)) {
            basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d lend: %s", dev[r], e.c_str()); ok = false;
        }
        shrunk[r] = true;
        return ok;
    }

    bool shrink_cache(int r, int64_t keep_bytes, TpWorker& worker) {
        bool ok = true; std::string e;
        on_rank(r, worker, [&] {
            if (mtp_cache[r].valid() && mtp_cache[r].segmented()) ok = mtp_cache[r].shrink(keep_bytes, e) && ok;
            if (cache[r].valid() && cache[r].segmented()) ok = cache[r].shrink(keep_bytes, e) && ok;
        });
        if (!ok) basalt::log::warn("basalt mistral5", "tensor-mode experts: GPU %d lend: %s", dev[r], e.c_str());
        shrunk[r] = true;
        return ok;
    }

    int32_t empty_slot(int r, int l) const {
        for (const int32_t s : lslots[r][(size_t) l]) if (live(r, s) && slot_exp[r][(size_t) s] < 0) return s;
        return -1;
    }

    bool refill(TpWorker& worker, std::string& err) {
        std::vector<int32_t> filled[2];
        auto put = [&](int r, int l, int e) {
            const int32_t s = empty_slot(r, l);
            if (s < 0) return false;
            assign(l, e, r, s); filled[r].push_back(s); return true;
        };
        for (int r = 0; r < 2; ++r) {
            std::vector<std::pair<int, int>> rem;
            for (const auto& [l, e] : evicted[r])
                if (owner[(size_t) l * NE + e] == kCpu && !put(r, l, e)) rem.emplace_back(l, e);
            evicted[r].swap(rem);
        }
        for (int l = 0; l < NL; ++l)
            for (int rr = 0; rr < NE; ++rr)
                if (const int e = ranked(l, rr); owner[(size_t) l * NE + e] == kCpu && !put(snake(rr), l, e)) put(1 - snake(rr), l, e);
        if (!fill(worker, filled, err)) return false;
        if (!spill.empty()) {
            for (int r = 0; r < 2; ++r)
                for (const int32_t s : filled[r]) {
                    const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                    if (x < 0) continue;
                    if (auto it = spill.find((size_t) l * NE + x); it != spill.end()) {
                        const size_t cid = it->second.chunk_id;
                        spill.erase(it);
                        if (cid < spill_chunks.size() && spill_chunks[cid] && spill_chunks[cid]->live > 0) {
                            if (--spill_chunks[cid]->live == 0) {
                                core::unpin_ram(spill_chunks[cid]->mem.data(), spill_chunks[cid]->pin);
                                spill_chunks[cid].reset();
                            }
                        }
                    }
                }
            if (spill.empty()) spill_chunks.clear();
        }
        return true;
    }

    bool fill(TpWorker& worker, const std::vector<int32_t> slots[2], std::string& err) {
        if (!peers.empty()) {
            constexpr size_t kPerRank = 32;
            if (!refill_bounce &&
                !cuda_ok(cudaHostAlloc((void**) &refill_bounce, 2 * kPerRank * (size_t) cfg.slot_bytes,
                                       cudaHostAllocPortable),
                         "peer refill bounce", err))
                return false;
            bool ok = true;
            std::string e;
            size_t idx[2] = {0, 0};
            int64_t filled_main[2] = {0, 0}, filled_mtp[2] = {0, 0};
            while ((idx[0] < slots[0].size() || idx[1] < slots[1].size()) && ok) {
                struct Item { int32_t s; uint64_t bb; uint8_t* buf; };
                std::vector<Item> batch[2];
                batch[0].reserve(kPerRank);
                batch[1].reserve(kPerRank);
                std::vector<uint8_t> used_peer(peers.size(), 0);
                for (int r = 0; r < 2 && ok; ++r) {
                    while (idx[r] < slots[r].size() && batch[r].size() < kPerRank) {
                        const int32_t s = slots[r][idx[r]++];
                        const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                        if (x < 0) continue;
                        const size_t flat = (size_t) l * NE + x;
                        const int c = peer_card_map[flat];
                        const int32_t ps = peer_slot_map[flat];
                        if (c < 0 || ps < 0) {
                            e = "missing peer backing for expert " + std::to_string(x) + " of layer " + std::to_string(l);
                            ok = false;
                            break;
                        }
                        const uint64_t bb = blob_bytes(l);
                        uint8_t* dst_h = refill_bounce + ((size_t) r * kPerRank + batch[r].size()) * (size_t) cfg.slot_bytes;
                        peers[(size_t) c]->slot_out(ps, dst_h, 0, bb);
                        used_peer[(size_t) c] = 1;
                        batch[r].push_back({s, bb, dst_h});
                        ++(is_mtp_slot(r, s) ? filled_mtp[r] : filled_main[r]);
                    }
                }
                if (!ok || (batch[0].empty() && batch[1].empty())) break;
                for (size_t c = 0; c < peers.size() && ok; ++c)
                    if (used_peer[c] && !peers[c]->read_wait(e)) ok = false;
                if (!ok) break;
                bool ok_r[2] = {true, true};
                std::string er[2];
                auto h2d = [&](int r) {
                    if (batch[r].empty()) return;
                    std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
                    dsts.reserve(batch[r].size()); srcs.reserve(batch[r].size()); lens.reserve(batch[r].size());
                    for (const Item& it : batch[r]) {
                        dsts.push_back(slot_ptr(r, it.s));
                        srcs.push_back(it.buf);
                        lens.push_back((size_t) it.bb);
                    }
                    if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                        for (size_t i = 0; i < dsts.size() && ok_r[r]; ++i)
                            ok_r[r] = cuda_ok(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, copy_st[r]),
                                              "peer refill H2D", er[r]);
                    if (ok_r[r]) ok_r[r] = cuda_ok(cudaStreamSynchronize(copy_st[r]), "peer refill sync", er[r]);
                };
                worker.run_pair([&] { const core::OnDevice on(dev[0]); h2d(0); }, [&] { h2d(1); });
                if (!ok_r[0] || !ok_r[1]) { ok = false; e = !ok_r[0] ? er[0] : er[1]; }
            }
            for (int r = 0; r < 2; ++r) {
                if (ok && filled_main[r] > 0) cache[r].note_filled(filled_main[r]);
                if (ok && filled_mtp[r] > 0) mtp_cache[r].note_filled(filled_mtp[r]);
            }
            if (!ok) return refuse(err, "peer refill: " + e);
            return true;
        }
        std::vector<int32_t> file_slots[2];
        bool ok[2] = {true, true}; std::string e[2];
        auto go = [&](int r) {
            std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
            dsts.reserve(slots[r].size()); srcs.reserve(slots[r].size()); lens.reserve(slots[r].size());
            int64_t batched_main = 0, batched_mtp = 0;
            for (const int32_t s : slots[r]) {
                const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                if (x < 0) continue;
                const uint8_t* hb = host_blob(l, x);
                if (!hb) {
                    file_slots[r].push_back(s);
                    continue;
                }
                const bool is_m = is_mtp_slot(r, s);
                if (is_host_pinned(l, x)) {
                    dsts.push_back(slot_ptr(r, s)), srcs.push_back(hb), lens.push_back((size_t) blob_bytes(l));
                    ++(is_m ? batched_mtp : batched_main);
                } else {
                    auto& c = is_m ? mtp_cache[r] : cache[r];
                    const int32_t ps = is_m ? (int32_t) (s - main_slots[r]) : s;
                    if (!(ok[r] = c.fill_slot_queued(ps, hb, e[r], (int64_t) blob_bytes(l)))) return;
                }
            }
            if (!dsts.empty()) {
                if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                    for (size_t i = 0; i < dsts.size() && ok[r]; ++i)
                        ok[r] = cuda_ok(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, copy_st[r]), "fill", e[r]);
                if (ok[r]) ok[r] = cuda_ok(cudaStreamSynchronize(copy_st[r]), "fill sync", e[r]);
                if (ok[r] && batched_main > 0) cache[r].note_filled(batched_main);
                if (ok[r] && batched_mtp > 0) mtp_cache[r].note_filled(batched_mtp);
            }
            if (ok[r] && cache[r].valid()) ok[r] = cache[r].sync_queued(e[r]);
            if (ok[r] && mtp_cache[r].valid()) ok[r] = mtp_cache[r].sync_queued(e[r]);
        };
        worker.run_pair([&] { const core::OnDevice on(dev[0]); go(0); }, [&] { go(1); });
        for (int r = 0; r < 2; ++r) if (!ok[r]) return refuse(err, "filling GPU " + std::to_string(dev[r]) + ": " + e[r]);
        // File-backed slots (e.g. MTP layer when omitted from the RAM tier): pread in small pinned batches, apply
        // col-major sparse_down permutation if active, and H2D in parallel across both cards (0 permanent RAM).
        if (!file_slots[0].empty() || !file_slots[1].empty()) {
            constexpr size_t kPerRank = 32;
            uint8_t* fbuf = nullptr;
            if (!cuda_ok(cudaHostAlloc((void**) &fbuf, 2 * kPerRank * (size_t) cfg.slot_bytes, cudaHostAllocPortable),
                         "file refill staging", err))
                return false;
            bool fok = true;
            std::string ferr;
            size_t idx[2] = {0, 0};
            int64_t f_main[2] = {0, 0}, f_mtp[2] = {0, 0};
            while ((idx[0] < file_slots[0].size() || idx[1] < file_slots[1].size()) && fok) {
                struct FItem { int32_t s; uint64_t bb; uint8_t* buf; };
                std::vector<FItem> batch[2];
                batch[0].reserve(kPerRank); batch[1].reserve(kPerRank);
                for (int r = 0; r < 2 && fok; ++r) {
                    while (idx[r] < file_slots[r].size() && batch[r].size() < kPerRank) {
                        const int32_t s = file_slots[r][idx[r]++];
                        const int l = slot_layer[r][(size_t) s], x = slot_exp[r][(size_t) s];
                        if (x < 0) continue;
                        const uint64_t bb = blob_bytes(l);
                        uint8_t* dst_h = fbuf + ((size_t) r * kPerRank + batch[r].size()) * (size_t) cfg.slot_bytes;
                        const uint64_t foff = cfg.experts_range.offset + cfg.layers[(size_t) l].offset + (uint64_t) x * bb;
                        if (!platform::pread_all(cfg.fd, dst_h, bb, foff)) {
                            ferr = "pread failed for expert " + std::to_string(x) + " of layer " + std::to_string(l);
                            fok = false;
                            break;
                        }
                        if (sparse_down_on)
                            kernels::cpu::mxfp4_permute_down_colmajor(dst_h + down_off, width, cfg.n_ff_exp);
                        batch[r].push_back({s, bb, dst_h});
                        ++(is_mtp_slot(r, s) ? f_mtp[r] : f_main[r]);
                    }
                }
                if (!fok || (batch[0].empty() && batch[1].empty())) break;
                bool ok_r[2] = {true, true};
                std::string er[2];
                auto h2d = [&](int r) {
                    if (batch[r].empty()) return;
                    std::vector<void*> dsts; std::vector<const void*> srcs; std::vector<size_t> lens;
                    dsts.reserve(batch[r].size()); srcs.reserve(batch[r].size()); lens.reserve(batch[r].size());
                    for (const FItem& it : batch[r]) {
                        dsts.push_back(slot_ptr(r, it.s)); srcs.push_back(it.buf); lens.push_back((size_t) it.bb);
                    }
                    if (!core::memcpy_batch_async(dsts, srcs, lens, copy_st[r]))
                        for (size_t i = 0; i < dsts.size() && ok_r[r]; ++i)
                            ok_r[r] = cuda_ok(cudaMemcpyAsync(dsts[i], srcs[i], lens[i], cudaMemcpyHostToDevice, copy_st[r]),
                                              "file refill H2D", er[r]);
                    if (ok_r[r]) ok_r[r] = cuda_ok(cudaStreamSynchronize(copy_st[r]), "file refill sync", er[r]);
                };
                worker.run_pair([&] { const core::OnDevice on(dev[0]); h2d(0); }, [&] { h2d(1); });
                if (!ok_r[0] || !ok_r[1]) { fok = false; ferr = !ok_r[0] ? er[0] : er[1]; }
            }
            cudaFreeHost(fbuf);
            for (int r = 0; r < 2; ++r) {
                if (fok && f_main[r] > 0) cache[r].note_filled(f_main[r]);
                if (fok && f_mtp[r] > 0) mtp_cache[r].note_filled(f_mtp[r]);
            }
            if (!fok) return refuse(err, "file refill: " + ferr);
        }
        return true;
    }

    // Tables, log, doorbell, streams and events; every host buffer portable (both cards' contexts read it).
    bool alloc_tables(TpWorker& worker, std::string& err) {
        const unsigned portable = cudaHostAllocPortable, mapped = cudaHostAllocMapped | cudaHostAllocPortable;
        const size_t tb = tab_n() * sizeof(unsigned long long), lb = (size_t) NL * pairs * sizeof(int32_t);
        const size_t xb = (size_t) rows_cap * width * sizeof(float), ob = (size_t) pairs * width * sizeof(float);
        struct Host { void** p; size_t bytes; unsigned flags; void** dev; };
        const Host hosts[] = {{(void**) &h_tab[0], tb, portable, nullptr},      {(void**) &h_tab[1], tb, portable, nullptr},
                              {(void**) &h_ring, tb, portable, nullptr},        {(void**) &h_mask[0], tab_n(), portable, nullptr},
                              {(void**) &h_mask[1], tab_n(), portable, nullptr}, {(void**) &h_log[0], lb, portable, nullptr},
                              {(void**) &h_log[1], lb, portable, nullptr},      {(void**) &bell, sizeof(MoeBell), mapped, (void**) &bell_dev},
                              {(void**) &x_m, xb, mapped, (void**) &x_dev},     {(void**) &ids_m, (size_t) pairs * 4, mapped, (void**) &ids_dev},
                              {(void**) &out_m, ob, mapped, (void**) &out_dev}};
        bool ok[2] = {true, true};
        std::string e[2];
        on_rank(0, worker, [&] {
            for (const Host& h : hosts)
                ok[0] = ok[0] && cuda_ok(cudaHostAlloc(h.p, h.bytes, h.flags), "pinned staging", e[0]) &&
                        (!h.dev || cuda_ok(cudaHostGetDevicePointer(h.dev, *h.p, 0), "mapped staging", e[0]));
            ok[0] = ok[0] && cuda_ok(cudaMalloc(&d_ring, tb), "ring table", e[0]) &&
                    cuda_ok(cudaMalloc(&d_log, lb), "choice log", e[0]) && cuda_ok(cudaMemset(d_log, 0xff, lb), "choice log", e[0]) &&
                    cuda_ok(cudaMalloc(&seq, sizeof(uint32_t)), "bell sequence", e[0]) &&
                    cuda_ok(cudaMemset(seq, 0, sizeof(uint32_t)), "bell sequence", e[0]);
            for (cudaEvent_t* ev : {&log_ev[0], &log_ev[1], &win_ev})
                ok[0] = ok[0] && cuda_ok(cudaEventCreateWithFlags(ev, cudaEventDisableTiming), "event", e[0]);
        });
        for (int r = 0; r < 2; ++r)
            on_rank(r, worker, [&] {
                ok[r] = ok[r] && cuda_ok(cudaMalloc(&d_tab[r], tb), "table", e[r]) &&
                        cuda_ok(cudaMalloc(&d_mask[r], tab_n()), "mask", e[r]) &&
                        cuda_ok(cudaStreamCreateWithFlags(&copy_st[r], cudaStreamNonBlocking), "copy stream", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&up_ev[r], cudaEventDisableTiming), "event", e[r]) &&
                        cuda_ok(cudaEventCreateWithFlags(&copy_done_ev[r], cudaEventDisableTiming), "copy event", e[r]);
                done_ev[r].assign((size_t) ((NM + 3) / 4), nullptr);   // 4-layer groups on the rank's own card
                for (cudaEvent_t& ev : done_ev[r])
                    ok[r] = ok[r] && cuda_ok(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "layer event", e[r]);
            });
        if (!ok[0] || !ok[1]) err = ok[0] ? e[1] : e[0];
        else *bell = MoeBell{};
        return ok[0] && ok[1];
    }
};

}  // namespace basalt::models::mistral5
