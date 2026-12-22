#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::peer_experts() {
    if (!use_mmq) return true;
    experts.peer0_ran = !peer_orders.empty() && !peer_orders[0].empty();
    // If early activations were disabled, still share one quantized host activation buffer across active peers.
    size_t primary_idx = peer_orders.size();
    size_t active_cnt = 0;
    for (size_t i = 0; i < peer_orders.size(); ++i)
        if (!peer_orders[i].empty()) {
            if (primary_idx == peer_orders.size()) primary_idx = i;
            ++active_cnt;
        }
    if (active_cnt > 1 && ppc != nullptr) {
        PeerShare* ps0 = ppc->at(primary_idx).share.get();
        for (size_t i = 0; i < peer_orders.size(); ++i) {
            if (i == primary_idx || peer_orders[i].empty()) continue;
            PeerShare* psi = ppc->at(i).share.get();
            ps0->wait_peer_activations_from(*psi);
            psi->use_external_activations(ps0->host_activations(), ps0->activations_event());
        }
    }
    for (size_t i = 0; i < peer_orders.size(); ++i)
        if (!peer_orders[i].empty() && !run_peer(ppc->at(i), peer_orders[i])) return false;
    return true;
}

bool Prefill::Run::Chunk::Experts::join_peers(std::string& error) {
    bool ok = true;
    for (auto* share : pending_peers) {
        std::string why;
        if (!share->join(m.cs, why) && ok) {
            error = why;
            ok = false;
        }
    }
    pending_peers.clear();
    return ok;
}

bool Prefill::Run::Chunk::Experts::Group::run_peer(PeerPrefill& P, const std::vector<int32_t>& ids) {
    const auto& f = lay.fmt[(size_t) l];
    std::vector<PeerShare::Expert> ex;
    PeerShare::Layer L;
    L.gu_type = mmq_gt;
    L.d_type = mmq_dt;
    L.up_type = mmq_ut;
    L.up_at = mmq_gb;
    const size_t n = ids.size();
    // groups of up to MMQ_GROUP experts and at most G rows, each one launch
    size_t g0 = 0;
    int64_t gr = 0;
    for (size_t j = 0; j < n; ++j) {
        const int32_t e = ids[j];
        const int64_t c = m.cnt[(size_t) e];
        PeerShare::Expert x;
        const bool on_peer = P.peer->has(l, e);
        x.blob = on_peer ? P.peer->slot_ptr(l, e) : m.src->blob(l, e);
        x.on_peer = on_peer;
        x.tok = src_h + m.off[(size_t) e];
        if (P.share->combines()) x.w = m.wrow_host.data() + m.off[(size_t) e];
        x.n = (int) c;
        x.group = j == 0 || j - g0 == (size_t) MMQ_GROUP || gr + c > P.G;
        if (x.group) {
            g0 = j;
            gr = 0;
        }
        gr += c;
        ex.push_back(x);
    }
    // a group's blobs out of the peer's slots into the MMQ layout of a group buffer (peer_down_at)
    const size_t gub = mmq_gub, gb = mmq_gb, ub = mmq_ub, db = mmq_db, down_at = peer_down_at(mmq_plan());
    const bool native = lay.native;
    const size_t up_off = f.up_off, down_off = f.down_off, tail = f.tail, bytes = f.bytes;
    L.gu_stride = gub;
    L.down_off = down_at;
    L.d_stride = db;
    uint8_t* ram_tmp = P.ram_tmp;
    L.stage = [=](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
        uint8_t* grp_d = grp + down_at;
        bool all_on_peer = native && blobs.size() <= (size_t) mmq::kGatherGroupMax;
        for (const auto& bp : blobs) all_on_peer = all_on_peer && bp.second;
        bool grouped_ok = false;
        if (all_on_peer && !blobs.empty()) {
            mmq::GatherGroup gg;
            gg.first = 0;
            gg.n = (int) blobs.size();
            for (size_t q = 0; q < blobs.size(); ++q) gg.blob[q] = blobs[q].first;
            grouped_ok = mmq::gather_native_group(gg, up_off, gb, down_off, db, grp, gub, grp_d, db, stream,
                                                  tail ? bytes - tail : 0, tail ? grp_scales(grp_d) : nullptr, ub);
        }
        if (!grouped_ok) {
            for (size_t q = 0; q < blobs.size(); ++q) {
                const uint8_t* bd = blobs[q].first;
                if (!blobs[q].second && ram_tmp != nullptr) {
                    cudaMemcpyAsync(ram_tmp, bd, bytes, cudaMemcpyHostToDevice, (cudaStream_t) stream);
                    bd = ram_tmp;
                }
                if (native)
                    mmq::gather_native(bd, bd + up_off, gb, bd + down_off, db, grp + q * gub, grp_d + q * db, stream,
                                       tail ? bd + bytes - tail : nullptr, grp_scales(grp_d) + 4 * q, ub);
                else
                    mmq::gather_q2(bd, grp + q * gub, grp_d + q * db, stream);
            }
        }
        cudaMemsetAsync(grp + blobs.size() * gub, 0, MMQ_TAIL, (cudaStream_t) stream);
        cudaMemsetAsync(grp_d + blobs.size() * db, 0, MMQ_TAIL, (cudaStream_t) stream);
    };
    L.act = [native, tail, down_at](const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
        const float* sc = native && tail ? grp_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0 : nullptr;
        mmq::swiglu(gu, h, lv.rows, FF, !native, stream, sc, lv.bounds, lv.n);
    };
    // with the sums, the peer's block of Dm stays unwritten and its sums land in bo (free until the combine)
    const bool sums = P.share->combines();
    const int64_t first = m.off[(size_t) ids.front()];
    const int64_t last = m.off[(size_t) ids.back()] + m.cnt[(size_t) ids.back()];
    if (sums) {
        if (!experts.peer_sum) {
            experts.peer_sum = true;
            experts.peer_sum_row0 = first;
            experts.peer_sum_rows = last - first;
        } else {
            const int64_t lo = std::min(experts.peer_sum_row0, first);
            const int64_t hi = std::max(experts.peer_sum_row0 + experts.peer_sum_rows, last);
            experts.peer_sum_row0 = lo;
            experts.peer_sum_rows = hi - lo;
        }
    }
    if (!P.share->run(L, m.mixed, (int) T, ex, sums ? m.bo : m.Dm + (size_t) first * N, m.cs, err)) return false;
    experts.pending_peers.push_back(P.share.get());
    return true;
}

}  // namespace basalt::prefill
