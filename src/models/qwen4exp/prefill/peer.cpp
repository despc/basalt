#include "basalt/core/gpu_mem_info.hpp"
#include <cstdlib>
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>
#include <memory>

namespace basalt::prefill {
using namespace detail;

void Prefill::set_ring_peer(core::PeerExperts* peer) {
    impl_->ring_peer = peer != nullptr && peer->valid() ? peer : nullptr;
}

void Prefill::set_ring_remote(const int32_t* res, const core::ExpertCache* cache, int device) {
    const bool on = res != nullptr && cache != nullptr && device >= 0;
    impl_->remote_res = on ? res : nullptr;
    impl_->remote_cache = on ? cache : nullptr;
    impl_->remote_dev = on ? device : -1;
}

void Prefill::set_peer_share(bool on) { impl_->peer_share = on; }
int64_t Prefill::peer_routed_rows_max() const { return impl_->pp ? impl_->pp->T_max : 0; }

void Prefill::set_stage(int64_t layer_begin, int64_t layer_end, Prefill* next) {
    if (layer_end < 0 && impl_->g != nullptr) layer_end = impl_->g->n_layers;   // after init: resolved here
    stage_lb_ = layer_begin;
    stage_le_ = layer_end;
    next_ = next;
    if (layer_begin == 0) {   // the first stage reads its tokens, not rows a stage before it left
        hand_in_ = nullptr;
        rows_in_place_ = false;
    }
}

// The peer card's prompt buffers for routed-only chunks of up to `Tp` tokens in groups of `G` rows: the shared
// transport's dimensions, in one place so that the tier's reserve and the allocation count the same bytes.
static PeerShare::Dims share_dims(int64_t Tp, int64_t G, const MmqPlan& mp, bool first) {
    PeerShare::Dims d;
    d.n_embd = N;
    d.n_ff = FF;
    d.group_bytes = peer_down_at(mp) + MMQ_GROUP * mp.d_max + MMQ_TAIL + MMQ_SCALES;
    d.act_bytes = mmq::q8_bytes(Tp, N);
    d.max_tokens = (int) Tp;
    d.max_rows = Tp * K;   // no row cap: only the row tables grow with it
    d.n_expert = (int) NE;
    d.launch_experts = MMQ_GROUP;
    d.launch_rows = G;
    // one group buffer, as many as its own gathers had: the group's gather follows the last group's products
    // Default: two group buffers, so the next group's gather runs during this group's products (with one, they run in
    // series: ~4 ms a layer on 2x V100); BASALT_PEER_STAGE_BUFS (1 to 3) sets the count
    static const int stage_bufs = [] {
        const char* e = std::getenv("BASALT_PEER_STAGE_BUFS");
        const int v = e != nullptr ? std::atoi(e) : 2;
        return v >= 1 && v <= 3 ? v : 2;
    }();
    d.stage_bufs = stage_bufs;
    d.bufs = 2;
    // the peer sums its rows per token (the MMQ share; the FP4 one keeps its rows); BASALT_PEER_COMBINE=0 keeps the rows
    // (and only their buffers), to compare
    static const bool combine_on = [] {
        const char* e = std::getenv("BASALT_PEER_COMBINE");
        return !(e != nullptr && e[0] == '0');
    }();
    // All peers combine their rows into FP16+scale sums; peer 0 writes bo on s_rows and further peers add into bo on join.
    d.combine = combine_on;
    d.combine_add = !first && d.combine;
    // the sums as FP16 rows with a power-of-two scale per row; BASALT_PEER_SUMS16=0 keeps them FP32
    static const bool sums16_on = [] {
        const char* e = std::getenv("BASALT_PEER_SUMS16");
        return !(e != nullptr && e[0] == '0');
    }();
    d.sums16 = d.combine && sums16_on;
    // a launch's rows summed in one kernel; BASALT_PEER_ACC_FUSED=0 keeps one kernel per expert
    static const bool acc_fused_on = [] {
        const char* e = std::getenv("BASALT_PEER_ACC_FUSED");
        return !(e != nullptr && e[0] == '0');
    }();
    d.acc_fused = d.combine && acc_fused_on;
    return d;
}

// The longest routed-only chunk peer card `dev` takes for chunks of up to `chunk` tokens: an NVFP4 pack's share on a
// card without FP4 tensor cores stops at kPeerNoFp4Rows, the main card's FP4 path being the faster past it.  (Lapilli, as
// v0.7) On two cards alike the peer takes every one (below stream_all_min()): the main card has no faster path.
static int64_t peer_tokens(int64_t chunk, int dev) {
    int major = 0;
    const bool no_fp4 = fp4_pack() && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        major < 10;
    return std::min<int64_t>({chunk, peer_alike() ? chunk : no_fp4 ? kPeerNoFp4Rows : kPeerSlowRows, stream_all_min() - 1});
}

uint64_t Prefill::peer_bytes(int64_t chunk, int peer_dev, bool first) {
    if (!mmq_plan().any) return 0;
    const int64_t Tp = peer_tokens(chunk, peer_dev);
    const int64_t G = std::min<int64_t>(Tp, 2048);
    return PeerShare::peer_bytes(share_dims(Tp, G, mmq_plan(), first));
}

bool Prefill::set_peers(const std::vector<core::PeerExperts*>& peers, std::string& err) {
    Impl& m = *impl_;
    m.pp.reset();
    if (!mmq_plan().any) { err = "prefill peer: needs the MMQ prompt path"; return false; }
    std::unique_ptr<PeerPrefill> first;
    for (auto* peer : peers) {
        if (!peer || !peer->valid()) continue;
        auto pp = std::make_unique<PeerPrefill>();
        pp->peer = peer;
        pp->T_max = peer_tokens(m.T_max, peer->device());
        pp->G = std::min<int64_t>(pp->T_max, 2048);   // cap launch_rows to keep peer scratch compact at T=4096
        int prim = 0;
        cudaGetDevice(&prim);
        pp->dev = peer->device();
        if (cudaDeviceGetAttribute(&pp->cc_major, cudaDevAttrComputeCapabilityMajor, pp->dev) != cudaSuccess) {
            cudaGetLastError();
            pp->cc_major = 0;
        }
        pp->share = std::make_unique<PeerShare>();
        std::string e2;
        const bool ok = pp->share->open(prim, pp->dev, share_dims(pp->T_max, pp->G, mmq_plan(), !first), e2);
        size_t fb = 0, tb = 0;
        {
            const core::OnDevice od(pp->dev);
            if (ok && !first && pp->cc_major >= 10 && MAXBLOB() > 0) {
                if (cudaMalloc(&pp->ram_tmp, (size_t) MAXBLOB()) != cudaSuccess) {
                    cudaGetLastError();
                    pp->ram_tmp = nullptr;
                }
            }
            basalt::core::gpu_mem_info(&fb, &tb);
        }
        if (!ok) {
            cudaGetLastError();
            err = "prefill peer GPU " + std::to_string(pp->dev) + ": " + e2;
            return false;
        }
        basalt::log::info("basalt prefill", "peer GPU %d computes its experts' rows of each prompt chunk up to %lld tokens, with "
                          "compact group buffers; %zu MiB left free on it", pp->dev, (long long) pp->T_max, fb >> 20);
        if (first) first->more.push_back(std::move(pp));
        else first = std::move(pp);
    }
    m.pp = std::move(first);
    return true;
}

}  // namespace basalt::prefill
