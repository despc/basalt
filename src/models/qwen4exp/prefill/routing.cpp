#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <string>
#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::moe(int64_t l, const core::LayerView& v) {
    if (g.dense()) {
        // ======================= a dense model's feed-forward =======================
        const core::WeightRef *wg = need(v, "ffn_gate.weight", err), *wu = need(v, "ffn_up.weight", err),
                              *wd = need(v, "ffn_down.weight", err);
        if (!wg || !wu || !wd) return false;
        if (!native_proj(m.gemm, wg, m.mixed_h, m.sgate, T, v.name("ffn_gate.weight"), err)) return false;
        if (!native_proj(m.gemm, wu, m.mixed_h, m.sup, T, v.name("ffn_up.weight"), err)) return false;
        swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs, g.n_ff);
        return native_proj(m.gemm, wd, m.sh_h, m.bo, T, v.name("ffn_down.weight"), err);
    }
    // ======================= MoE =======================
    const core::WeightRef *wr = need(v, "ffn_gate_inp.weight", err),
                          *wgi = need(v, "ffn_gate_inp_shexp.weight", err),
                          *wsg = need(v, "ffn_gate_shexp.weight", err),
                          *wsu = need(v, "ffn_up_shexp.weight", err),
                          *wsd = need(v, "ffn_down_shexp.weight", err);
    if (!wr || !wgi || !wsg || !wsu || !wsd) return false;
    if (!bf16_proj(m.gemm, wr, m.mixed_bf, m.logits, T, v.name("ffn_gate_inp.weight"), err)) return false;
    route(m.logits, m.ids, m.w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
    if (m.hist_on) route_count(m.ids, T * K, m.hist + l * m.g->n_expert, (int) m.g->n_expert, m.cs);
    if (!publish_route(l)) return false;
    if (ahead_n > 0 && l + 1 < LE) {   // the next layer's routing guessed (the logits are free again)
        const core::LayerView vn(*m.wt, l + 1);
        const core::WeightRef* wrn = vn.get("ffn_gate_inp.weight");
        std::string e2;
        if (wrn != nullptr && bf16_proj(m.gemm, wrn, m.mixed_bf, m.logits, T, vn.name("ffn_gate_inp.weight"), e2)) {
            route(m.logits, m.guess_ids, m.guess_w, T, m.g->n_expert, K, m.cs, m.g->norm_topk);
            copy_i32(m.guess_host_dev, m.guess_ids, T * K, m.cs);
            guess_for = l + 1;
        }
    }
    if (!shared_expert(v, wgi, wsg, wsu, wsd)) return false;
    Experts experts(*this, l);
    return experts.execute();
}

bool Prefill::Run::Chunk::Experts::Group::group() {
    // group the (token, k) pairs by expert on the host
    // (the sync below also orders this layer's writes of slot/src/bounds after the previous
    // layer's kernels that read them)
    if (grp_mapped) copy_i32(m.grp_dev, m.ids, T * K, m.cs);
    else cudaMemcpyAsync(m.ids_host.data(), m.ids, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
    // with the peer's sums, the routing weights come down too (the same sync), to weigh its rows
    const bool peer_sums = ppc && ppc->share && ppc->share->combines() && pre_mmq;
    if (peer_sums) cudaMemcpyAsync(m.w_host.data(), m.w, (size_t) T * K * 4, cudaMemcpyDeviceToHost, m.cs);
    // the peer's activations leave now, behind the routing's copy (which the host waits for below): they overlap that wait
    // and the grouping without delaying it (the same bytes PeerShare::run would send)
    if (ppc && ppc->share && !stream_all && use_mmq && pre_mmq && T < early_act_upmix_min())   // larger chunks send them after up_mix
        ppc->send_activations_all(mmq_gt, m.mixed, (int) T, m.cs);
    // CPU share (small chunks, experts with a host copy): the layer's activations go to the host on
    // their own stream while the routing is read
    if (!(cpu_late_on() ? cpu_mark() : cpu_download())) return false;   // cpu_late_on: copied later (cpu_download_late)
    // a stall here is the GPU (this layer's attention and router, or the previous layer's
    // work), not the host: the watchdog's report says so (only its text changes)
    core::progress_at("reading the prompt (batched): waiting for the GPU (attention, router) at layer",
                      l, p0);
    cudaStreamSynchronize(m.cs);
    core::progress_at("reading the prompt (batched): layer", l, p0);
    if (guess_for == l + 1) {   // the guessed rows per expert of the next layer
        m.guess_rows.assign((size_t) m.g->n_expert, 0);
        for (int64_t i = 0; i < T * K; ++i) {
            const int32_t e = m.guess_host[(size_t) i];
            if (e >= 0 && e < (int32_t) m.g->n_expert) ++m.guess_rows[(size_t) e];
        }
        m.guess_layer = l + 1;
    }
    std::fill(m.cnt.begin(), m.cnt.end(), 0);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        if (e < 0 || e >= m.g->n_expert) { err = "prefill: routed id out of range"; return false; }
        ++m.cnt[(size_t) e];
    }
    // multi-GPU: the rows of the experts the peer computes go last, as one block [rows_local, T*K)
    if (ppc && pre_mmq) {
        on_peer.assign((size_t) m.g->n_expert, 0);
        peer_orders.resize(1 + ppc->more.size());
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (!c || (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0)) continue;
            const size_t owner_id = ppc->owner(l, e, T);
            if (!owner_id) continue;
            on_peer[(size_t) e] = 1;
            peer_orders[owner_id - 1].push_back(e);
            rows_peer += c;
        }
        // Fast-peer RAM offload + Volta prefill steal: use idle Blackwell peer (cc >= 10) for heavy pinned RAM
        // experts and steal heavy pinned Volta experts so V100s and AVX-2 CPU are not the bottleneck.
        const size_t fast_idx = ppc->fast_peer_idx();
        if (fast_idx < peer_orders.size() && T <= ppc->at(fast_idx).T_max && m.src != nullptr) {
            // 1) Steal heavy pinned experts from slower Volta peers onto fast Blackwell peer / main GPU.
            static const int steal_pct = [] {
                const char* e = std::getenv("BASALT_PREFILL_STEAL_PCT");
                return (e && *e) ? std::atoi(e) : 65;
            }();
            if (steal_pct > 0 && T >= 512) {
                const int64_t min_rows = std::max<int64_t>(16, T / 80);
                for (size_t i = 0; i < peer_orders.size(); ++i) {
                    if (i == fast_idx) continue;
                    const int cc = ppc->at(i).cc_major;
                    if (cc <= 0 || cc >= 10 || peer_orders[i].size() <= 1) continue;
                    int64_t tot_r = 0;
                    std::vector<int32_t> cand;
                    for (int32_t e : peer_orders[i]) {
                        tot_r += m.cnt[(size_t) e];
                        if (m.cnt[(size_t) e] >= min_rows && m.src->pinned(l, e)) cand.push_back(e);
                    }
                    if (cand.empty()) continue;
                    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
                        return m.cnt[(size_t) a] > m.cnt[(size_t) b];
                    });
                    const int64_t target = tot_r * steal_pct / 100;
                    int64_t stolen = 0;
                    std::vector<uint8_t> dropped((size_t) m.g->n_expert, 0);
                    size_t toggle = 0;
                    for (int32_t e : cand) {
                        if (stolen >= target) break;
                        const int64_t c = m.cnt[(size_t) e];
                        dropped[(size_t) e] = 1;
                        stolen += c;
                        // 2:1 split between idle fast peer (0 extra return traffic via sums16) and main GPU
                        if ((toggle++ % 3) != 2) {
                            peer_orders[fast_idx].push_back(e);
                        } else {
                            on_peer[(size_t) e] = 0;
                            rows_peer -= c;
                        }
                    }
                    if (stolen > 0) {
                        auto& v = peer_orders[i];
                        v.erase(std::remove_if(v.begin(), v.end(), [&](int32_t e) { return dropped[(size_t) e] != 0; }),
                                v.end());
                    }
                }
            }
            // 2) Offload heaviest uncovered pinned RAM experts to the fast Blackwell peer (uses its own PCIe link
            //    and fixed-size sums16 return, reducing both AVX-2 CPU load and GPU0 streaming).
            static const int ram_pct = [] {
                const char* e = std::getenv("BASALT_PREFILL_FAST_RAM_PCT");
                return (e && *e) ? std::atoi(e) : 75;
            }();
            if (ram_pct > 0 && T >= 16) {
                std::vector<int32_t> ram;
                for (int32_t e = 0; e < m.g->n_expert; ++e) {
                    if (m.cnt[(size_t) e] == 0 || on_peer[(size_t) e]) continue;
                    if (m.host_res && m.cache && m.host_res[(size_t) l * m.g->n_expert + e] >= 0) continue;
                    if (m.src->pinned(l, e)) ram.push_back(e);
                }
                if (!ram.empty()) {
                    std::sort(ram.begin(), ram.end(), [&](int32_t a, int32_t b) {
                        return m.cnt[(size_t) a] > m.cnt[(size_t) b];
                    });
                    const size_t take = std::min(ram.size(), (ram.size() * (size_t) ram_pct + 99) / 100);
                    for (size_t j = 0; j < take; ++j) {
                        const int32_t e = ram[j];
                        on_peer[(size_t) e] = 1;
                        peer_orders[fast_idx].push_back(e);
                        rows_peer += m.cnt[(size_t) e];
                    }
                }
            }
            std::sort(peer_orders[fast_idx].begin(), peer_orders[fast_idx].end());
        }
        rows_local = T * K - rows_peer;
    }
    cpu_select();
    {
        int32_t r = 0;
        for (int32_t e = 0; e < m.g->n_expert; ++e)
            if ((on_peer.empty() || !on_peer[(size_t) e]) && (on_cpu.empty() || !on_cpu[(size_t) e])) {
                m.off[(size_t) e] = r;
                r += m.cnt[(size_t) e];
            }
        // Each peer writes a contiguous block in launch order before the CPU tail.
        for (const auto& ids : peer_orders)
            for (int32_t e : ids) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)   // the CPU's block, last
            if (on_cpu[(size_t) e]) { m.off[(size_t) e] = r; r += m.cnt[(size_t) e]; }
        m.off[(size_t) m.g->n_expert] = r;
    }
    std::vector<int32_t> fill(m.off.begin(), m.off.end() - 1);
    for (int64_t i = 0; i < T * K; ++i) {
        const int32_t e = ids_h[(size_t) i];
        const int32_t p = fill[(size_t) e]++;
        slot_h[(size_t) i] = p;
        src_h[(size_t) p] = (int32_t) (i / K);
    }
    if (peer_sums)   // each row's weight, in Dm's row order
        for (int64_t i = 0; i < T * K; ++i) m.wrow_host[(size_t) slot_h[(size_t) i]] = m.w_host[(size_t) i];
    if (grp_mapped) {
        copy_i32(m.slot_dev, m.grp_dev + m.grp_tk, T * K, m.cs);
        copy_i32(m.src_dev, m.grp_dev + 2 * m.grp_tk, T * K, m.cs);
    } else {
        cudaMemcpyAsync(m.slot_dev, m.slot_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
        cudaMemcpyAsync(m.src_dev, m.src_host.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, m.cs);
    }
    // the experts, in id order: resident ones from VRAM, the others through the staging ring
    for (int32_t e = 0; e < m.g->n_expert; ++e)
        if (m.cnt[(size_t) e] > 0 && (on_cpu.empty() || !on_cpu[(size_t) e]) &&
            (on_peer.empty() || !on_peer[(size_t) e])) order.push_back(e);
    // CPU share: the pool runs the CPU's experts while this thread stages and runs the GPU's; their
    return true;
}

}  // namespace basalt::prefill
