// src/models/mistral5/tp_experts.cpp - Dual-GPU TP=2 routed-expert store public lifecycle & tier methods.
#include "models/mistral5/tp_experts_impl.hpp"

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/expert_spill.hpp"
#include <iterator>

namespace basalt::models::mistral5 {

std::vector<float> tp_layer_slot_weights(int n_layers) {
    const int n = (int) std::size(kLayerSlotWeights);
    if (n_layers != n && n_layers != n - 1) return {};
    return std::vector<float>(std::begin(kLayerSlotWeights), std::begin(kLayerSlotWeights) + n_layers);
}

uint64_t tp_cache_side_bytes(uint64_t floor, uint64_t ram_total, int n_layers, int n_expert, int pairs) {
    return floor + core::pin_mapping_bytes(ram_total) + (uint64_t) n_layers * (uint64_t) n_expert * 10 +
           (uint64_t) n_layers * (uint64_t) pairs * 4;
}

TpSlotSplit tp_split_slots(const int64_t avail[2], int n_moe, int n_expert, int top_k, bool mtp, int fixed,
                           const std::vector<float>& weights) {
    TpSlotSplit sp;
    const int64_t NE = n_expert;
    // the drafter's layer: every expert, half on each card (in proportion to what they hold when they hold less)
    if (mtp && avail[0] + avail[1] > 0) {
        const int64_t all = std::min<int64_t>(NE, avail[0] + avail[1]), half = NE / 2;
        int64_t* m = sp.mtp_n;
        m[0] = avail[0] >= half && avail[1] >= NE - half ? half : std::min(avail[0], all * avail[0] / (avail[0] + avail[1]));
        m[1] = std::min(avail[1], all - m[0]);
        m[0] = std::min(avail[0], all - m[1]);
    }
    // the main layers: each card's room spread by the layer weights (a fixed count a layer split 50/50 when asked)
    std::vector<float> wts;
    if ((int) weights.size() >= n_moe) wts.assign(weights.begin(), weights.begin() + n_moe);
    const int64_t nm = std::max(n_moe, 1);
    for (int r = 0; r < 2; ++r) {
        const int64_t room = std::max<int64_t>(0, avail[r] - sp.mtp_n[r]);
        int64_t per = fixed >= 0 ? (r == 0 ? (fixed + 1) / 2 : fixed / 2) : room / nm;
        if (fixed >= 0 && per * nm > room) {
            sp.short_of[r] = room / nm;
            per = room / nm;
        }
        per = std::min<int64_t>(per, NE);
        sp.counts[r] = (wts.empty() || fixed >= 0) ? std::vector<int64_t>((size_t) n_moe, per)
                                                   : core::policy::layer_slots(per, wts, std::min<int64_t>(per, top_k), NE);
    }
    for (size_t l = 0; l < (size_t) n_moe; ++l)   // NE experts a layer across both cards at most
        while (sp.counts[0][l] + sp.counts[1][l] > NE) --sp.counts[sp.counts[0][l] > sp.counts[1][l] ? 0 : 1][l];
    return sp;
}

TpExpertStore::TpExpertStore() : impl_(std::make_unique<Impl>()) {}
TpExpertStore::~TpExpertStore() = default;

bool TpExpertStore::open(const Config& cfg, TpWorker& worker, core::LoadPlan& reads, std::string& err) {
    Impl& p = *impl_;
    p.cfg = cfg;
    p.NL = cfg.n_layers, p.NM = cfg.n_moe, p.NE = cfg.n_expert, p.k = cfg.top_k, p.width = cfg.n_latent;
    p.rows_cap = cfg.window_rows;
    p.pairs = p.rows_cap * p.k;
    p.mtp = p.NL == p.NM + 1;
    p.dev[0] = cfg.dev0, p.dev[1] = cfg.dev1;
    p.floor_bytes = (uint64_t) std::max(cfg.vram_reserve_mib, 0) << 20;
    uint64_t max_blob = 0;
    for (const ExpertLayer& el : cfg.layers) max_blob = std::max(max_blob, el.blob_bytes);
    if (p.NL <= 0 || p.NL > 64 || (p.NL != p.NM && !p.mtp) || (int) cfg.layers.size() != p.NL || p.NE <= 0 ||
        p.k <= 0 || p.k > 16 || p.rows_cap < kRows || p.rows_cap > kBatchCap || cfg.slot_bytes < max_blob ||
        !worker.active())
        return refuse(err, "the geometry or the worker does not fit the store");
    // the hotness order: the profile's ranking (its slice when the drafter's layer is left out), else natural order
    if (!cfg.expert_profile.empty()) {
        uint64_t bytes = 0;
        if (!platform::file_size(cfg.expert_profile, bytes))
            return refuse(err, "cannot read the expert profile " + cfg.expert_profile);
        const int total = cfg.profile_layers > 0 ? cfg.profile_layers : p.NL;
        std::vector<std::pair<int32_t, int32_t>> ranked;
        int64_t slots = 0;
        if (!core::read_expert_profile(core::FileRange{cfg.expert_profile, 0, bytes}, total, p.NE, ranked, slots, err) ||
            !core::build_expert_rank(ranked, total, cfg.profile_layers > 0 ? cfg.profile_layer_lo : 0, p.NL, p.NE, p.rank, err))
            return false;
    }
    const size_t tn = p.tab_n();
    p.owner.assign(tn, kCpu), p.on_gpu.assign(tn, 0), p.slot.assign(tn, -1);
    p.looks.assign(tn, 0), p.uses.assign(tn, 0), p.stamp.assign(tn, 0);
    for (int b = 0; b < 2; ++b) p.kept[b].assign((size_t) p.rows_cap, 0);
    p.quant.assign((size_t) p.rows_cap, 0);
    p.ids_snap.assign((size_t) p.pairs, -1);
    p.jobs.resize((size_t) p.pairs);
    p.job_of.assign((size_t) p.NE, -1);

    if (!cfg.peer_devs.empty()) {
        core::set_peer_portable(true);
        core::PeerExperts::set_capacity(p.pairs);
        p.ram_total = 0;
        p.pinned.assign((size_t) p.NL, 0);
        if (!p.size_caches(worker, err)) return false;

        const size_t P = cfg.peer_devs.size();
        p.peers.reserve(P);
        std::vector<int64_t> cap(P, 0);
        const uint64_t peer_reserve = 512ull << 20;
        for (size_t c = 0; c < P; ++c) {
            auto peer = std::make_unique<core::PeerExperts>();
            if (!peer->open_plain(cfg.peer_devs[c], p.NL, p.NE, p.width, cfg.n_ff_exp, /*rows=*/nullptr, err))
                return refuse(err, "peer GPU " + std::to_string(cfg.peer_devs[c]) + ": " + err);
            const uint64_t rm = peer->room();
            cap[c] = rm > peer_reserve ? (int64_t) ((rm - peer_reserve) / cfg.slot_bytes) : 0;
            p.peers.push_back(std::move(peer));
        }
        int64_t cap_sum = 0;
        for (int64_t c : cap) cap_sum += c;
        if (cap_sum < (int64_t) tn)
            return refuse(err, "peer GPUs hold " + std::to_string(cap_sum) + " expert slots, need " +
                                   std::to_string(tn) + " for hybrid tensor+peer mode");

        p.peer_card_map.assign(tn, (int8_t) -1);
        p.peer_slot_map.assign(tn, -1);
        std::vector<std::vector<int64_t>> p_slot_bytes(P);
        std::vector<std::vector<std::pair<int, int>>> p_assign(P);
        for (int l = 0; l < p.NL; ++l) {
            const int64_t bb = (int64_t) p.blob_bytes(l);
            for (int rr = 0; rr < p.NE; ++rr) {
                const int e = p.ranked(l, rr);
                size_t chosen = P;
                for (size_t off = 0; off < P; ++off) {
                    const size_t c = ((size_t) rr + off) % P;
                    if ((int64_t) p_slot_bytes[c].size() < cap[c]) { chosen = c; break; }
                }
                if (chosen == P) return refuse(err, "peer GPU slot assignment overflow");
                const int32_t ps = (int32_t) p_slot_bytes[chosen].size();
                p_slot_bytes[chosen].push_back(bb);
                p_assign[chosen].emplace_back(l, e);
                const size_t flat = (size_t) l * p.NE + e;
                p.peer_card_map[flat] = (int8_t) chosen;
                p.peer_slot_map[flat] = ps;
            }
        }
        p.peer_slot_count.assign(P, 0);
        p.peer_byte_count.assign(P, 0);
        const int file = reads.file_fd(cfg.fd);
        for (size_t c = 0; c < P; ++c) {
            if (!p.peers[c]->open_slots(p_slot_bytes[c], err))
                return refuse(err, "peer GPU " + std::to_string(cfg.peer_devs[c]) + " slots: " + err);
            p.peer_slot_count[c] = (int64_t) p_slot_bytes[c].size();
            for (size_t i = 0; i < p_assign[c].size(); ++i) {
                const auto [l, e] = p_assign[c][i];
                const uint64_t bb = p.blob_bytes(l);
                p.peers[c]->admit(l, e, (int32_t) i);
                p.peer_byte_count[c] += bb;
                core::LoadItem it;
                it.file = file;
                it.off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset + (uint64_t) e * bb;
                it.bytes = bb;
                it.dev = p.peers[c]->slot_ptr((int32_t) i);
                it.device = cfg.peer_devs[c];
                reads.add(it);
            }
            basalt::log::info("basalt mistral5", "tensor-mode peer GPU %d holds %lld experts (%.2f GiB)",
                              cfg.peer_devs[c], (long long) p.peer_slot_count[c],
                              (double) p.peer_byte_count[c] / 1073741824.0);
        }
        // Assign R0 & R1 hot experts now and stream them directly from the pack file alongside the peer loads.
        int64_t main_n[2] = {0, 0}, mtp_n[2] = {0, 0};
        for (int l = 0; l < p.NL; ++l) {
            const uint64_t bb = p.blob_bytes(l);
            size_t used[2] = {0, 0};
            for (int rr = 0; rr < p.NE; ++rr)
                for (const int r : {snake(rr), 1 - snake(rr)}) {
                    const std::vector<int32_t>& ls = p.lslots[r][(size_t) l];
                    if (used[r] >= ls.size()) continue;
                    const int e = p.ranked(l, rr);
                    const int32_t s = ls[used[r]++];
                    p.assign(l, e, r, s);
                    ++(p.is_mtp_slot(r, s) ? mtp_n[r] : main_n[r]);
                    core::LoadItem it;
                    it.file = file;
                    it.off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset + (uint64_t) e * bb;
                    it.bytes = bb;
                    it.dev = p.slot_ptr(r, s);
                    it.device = p.dev[r];
                    reads.add(it);
                    break;
                }
        }
        for (int r = 0; r < 2; ++r) {
            if (main_n[r] > 0) p.cache[r].note_filled(main_n[r]);
            if (mtp_n[r] > 0) p.mtp_cache[r].note_filled(mtp_n[r]);
        }
        p.peer_layout = kernels::native_expert_layout(cfg.layers[0].gu_type, cfg.layers[0].d_type, p.width, cfg.n_ff_exp);
        if (cfg.clamp > 0) kernels::native_expert_gateless(p.peer_layout, cfg.clamp);
        p.peer_kind.assign((size_t) p.pairs, 0);
        p.peer_ran.assign(P, 0);
        return true;
    }

    // the CPU pool and its formats
    p.act_stride = cpu::native_act_stride();
    for (const ExpertLayer& el : cfg.layers) {
        cpu::NativeFmt f;
        if (!cpu::native_fmt(el.gu_type, el.d_type, p.width, cfg.n_ff_exp, f, err)) return false;
        if (cfg.clamp > 0) cpu::native_fmt_gateless(f, cfg.clamp);
        p.act_stride = std::max(p.act_stride, f.act_bytes);
        p.fmt.push_back(f);
    }
    p.act_stride = (p.act_stride + 63) / 64 * 64;
    const cpu::PoolAffinity aff = cfg.pool_affinity_given ? cfg.pool_affinity : cpu::PoolAffinity::All;
    p.pool = std::make_unique<cpu::ExpertPool>(cpu::start_pool_workers(cfg.pool_workers, cfg.pool_affinity_given, aff), aff);
    // Size VRAM caches first so we know which experts live permanently in VRAM and skip allocating them in RAM.
    const int ram_nl = p.mtp ? p.NM : p.NL;
    p.ram_total = 0;
    if (!p.size_caches(worker, err)) return false;

    // Assign hot experts to VRAM slots on GPU 0 and GPU 1 (filled directly from file in attach()).
    p.init_vram_slots[0].clear();
    p.init_vram_slots[1].clear();
    for (int l = 0; l < p.NL; ++l) {
        size_t used[2] = {0, 0};
        for (int rr = 0; rr < p.NE; ++rr)
            for (const int r : {snake(rr), 1 - snake(rr)}) {
                const std::vector<int32_t>& ls = p.lslots[r][(size_t) l];
                if (used[r] >= ls.size()) continue;
                p.assign(l, p.ranked(l, rr), r, ls[used[r]]);
                p.init_vram_slots[r].push_back(ls[used[r]++]);
                break;
            }
    }

    // Allocate RAM tier for cold experts PLUS as much of the lendable VRAM tail (0..50% per layer) as fits in free host
    // RAM above --ram-reserve-mib (and --resident-budget-gib). Remaining VRAM slots are VRAM-only and use 2-way swaps.
    std::vector<uint64_t> layer_bb((size_t) ram_nl, 0);
    std::vector<int64_t> gpu_cnt[2];
    for (int r = 0; r < 2; ++r) gpu_cnt[r].assign((size_t) ram_nl, 0);
    for (int l = 0; l < ram_nl; ++l) {
        layer_bb[(size_t) l] = p.blob_bytes(l);
        for (int r = 0; r < 2; ++r) gpu_cnt[r][(size_t) l] = (int64_t) p.lslots[r][(size_t) l].size();
    }
    const uint64_t reserve = platform::ram_reserve();
    const uint64_t room = tp_ram_room(cfg.resident_budget, platform::pinnable_memory(), cfg.host_staging, reserve);
    std::vector<int64_t> backup[2];
    (void) tp_plan_ram_backup(ram_nl, p.NE, layer_bb, gpu_cnt, room, backup);

    p.ram_slot.assign(tn, -1);
    std::vector<uint8_t> need_ram(tn, 0);
    int64_t backup_slots = 0, vram_only_slots = 0;
    for (int l = 0; l < ram_nl; ++l) {
        for (int e = 0; e < p.NE; ++e) {
            const size_t idx = (size_t) l * p.NE + e;
            if (p.owner[idx] == kCpu) need_ram[idx] = 1;
        }
        for (int r = 0; r < 2; ++r) {
            const auto& ls = p.lslots[r][(size_t) l];
            const size_t n_bk = (size_t) std::min<int64_t>(backup[r][(size_t) l], (int64_t) ls.size());
            const size_t keep_vram_only = ls.size() - n_bk;
            vram_only_slots += (int64_t) keep_vram_only;
            backup_slots += (int64_t) n_bk;
            for (size_t i = keep_vram_only; i < ls.size(); ++i) {
                const int e = p.slot_exp[r][(size_t) ls[i]];
                if (e >= 0) need_ram[(size_t) l * p.NE + e] = 1;
            }
        }
    }
    std::vector<int> ram_count((size_t) ram_nl, 0);
    for (int l = 0; l < ram_nl; ++l) {
        int cnt = 0;
        for (int e = 0; e < p.NE; ++e) {
            const size_t idx = (size_t) l * p.NE + e;
            if (need_ram[idx]) p.ram_slot[idx] = cnt++;
        }
        ram_count[(size_t) l] = cnt;
        if (cnt > 0) p.ram_total += core::ram_padded(p.blob_bytes(l) * (uint64_t) cnt);
    }
    if (!tp_ram_fits(p.ram_total, cfg.resident_budget, platform::pinnable_memory(), cfg.host_staging,
                     reserve, err)) return false;
    basalt::log::info("basalt mistral5",
                      "tensor-mode RAM sizing: %.2f GiB pinned (%lld VRAM-only, %lld lendable-backed, ram-reserve=%llu MiB)",
                      (double) p.ram_total / 1073741824.0, (long long) vram_only_slots, (long long) backup_slots,
                      (unsigned long long) (reserve >> 20));
    const bool huge = !core::pin_reaches_cma(p.ram_total);
    p.ram.resize((size_t) ram_nl);
    const int file = reads.file_fd(cfg.fd);
    for (int l = 0; l < ram_nl; ++l) {
        const int cnt = ram_count[(size_t) l];
        if (cnt == 0) continue;
        const uint64_t bb = p.blob_bytes(l);
        const uint64_t span = bb * (uint64_t) cnt;
        if (!p.ram[(size_t) l].allocate(span, true, huge, /*all_devices=*/true))
            return refuse(err, "cannot allocate the RAM expert tier (" + std::to_string(p.ram_total >> 20) + " MiB)");
        // Since ram_slot increases monotonically with e, contiguous cold experts map to contiguous RAM & file ranges.
        int e = 0;
        while (e < p.NE) {
            const int32_t rs = p.ram_slot[(size_t) l * p.NE + e];
            if (rs < 0) { ++e; continue; }
            int e1 = e + 1;
            while (e1 < p.NE && p.ram_slot[(size_t) l * p.NE + e1] == rs + (e1 - e)) ++e1;
            core::LoadItem it;
            it.file = file;
            it.off = cfg.experts_range.offset + cfg.layers[(size_t) l].offset + (uint64_t) e * bb;
            it.bytes = (uint64_t) (e1 - e) * bb;
            it.host = p.ram[(size_t) l].data() + (uint64_t) rs * bb;
            reads.add(it);
            e = e1;
        }
    }
    reads.planned_ram_bytes += p.ram_total;
    return true;
}

bool TpExpertStore::attach(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (!p.peers.empty()) {
        if (!p.alloc_tables(worker, err)) return false;
        const uint64_t all = p.all_layers_mask();
        p.place(worker, all);
        if (!p.upload(nullptr, nullptr, worker, err, all)) return false;
        bool synced[2] = {true, true};
        for (int r = 0; r < 2; ++r) p.on_rank(r, worker, [&] { synced[r] = cudaStreamSynchronize(nullptr) == cudaSuccess; });
        if (!synced[0] || !synced[1]) return refuse(err, "the tables did not upload");
        for (size_t c = 1; c < p.peers.size(); ++c) {
            auto pw = std::make_unique<Impl::PeerWorker>();
            pw->card = (int) c;
            pw->kind.assign((size_t) p.pairs, 0);
            Impl::PeerWorker* raw = pw.get();
            pw->th = std::thread([&p, raw] { p.peer_worker_loop(*raw); });
            p.peer_workers.push_back(std::move(pw));
        }
        p.server = std::thread([&p] { p.serve(); });
        int64_t n[3] = {0, 0, 0};
        for (const uint8_t o : p.owner) ++n[o];
        uint64_t peer_bytes = 0;
        for (uint64_t b : p.peer_byte_count) peer_bytes += b;
        basalt::log::info("basalt mistral5",
                          "tensor-mode experts: %lld on GPU %d, %lld on GPU %d, %lld through rank 0's doorbell "
                          "(%zu peer GPU(s), %.1f GiB peer VRAM, 0.0 GiB RAM tier)",
                          (long long) n[0], p.dev[0], (long long) n[1], p.dev[1], (long long) n[2],
                          p.peers.size(), (double) peer_bytes / 1073741824.0);
        return true;
    }
    p.pins = core::pin_ram_spans(p.ram, /*mapped=*/false);
    p.pinned.assign((size_t) p.NL, 0);
    int unpinned = 0;
    for (size_t l = 0; l < p.ram.size(); ++l) {
        p.pinned[l] = l < p.pins.size() && (p.pins[l].registered_bytes > 0 || p.ram[l].allocation_pinned());
        unpinned += !p.pinned[l];
    }
    if (unpinned)
        basalt::log::warn("basalt mistral5", "tensor-mode experts: %d of %zu RAM layers not pinned (never promoted)", unpinned, p.ram.size());
    p.acts = (uint8_t*) platform::alloc_aligned(p.act_stride * (size_t) p.rows_cap, 64);
    if (!p.acts) return refuse(err, "cannot allocate the CPU activations");
    if (!p.alloc_tables(worker, err)) return false;
    std::vector<uint64_t> bbs((size_t) p.NL);
    for (int l = 0; l < p.NL; ++l) bbs[(size_t) l] = p.blob_bytes(l);
    p.sparse_down_on = tp_ex_sparse::enable_sparse_down((int) p.ram.size(), p.NE, p.width, p.cfg.n_ff_exp, bbs, p.ram, p.fmt,
                                                        p.down_off, p.down_bytes);
    if (!p.fill(worker, p.init_vram_slots, err)) return false;
    p.init_vram_slots[0].clear();
    p.init_vram_slots[1].clear();
    const uint64_t all = p.all_layers_mask();
    p.place(worker, all);
    if (!p.upload(nullptr, nullptr, worker, err, all)) return false;
    bool synced[2] = {true, true};
    for (int r = 0; r < 2; ++r) p.on_rank(r, worker, [&] { synced[r] = cudaStreamSynchronize(nullptr) == cudaSuccess; });
    if (!synced[0] || !synced[1]) return refuse(err, "the tables did not upload");
    p.server = std::thread([&p] { p.serve(); });
    int64_t n[3] = {0, 0, 0};
    for (const uint8_t o : p.owner) ++n[o];
    basalt::log::info("basalt mistral5", "tensor-mode experts: %lld on GPU %d, %lld on GPU %d, %lld through rank 0's doorbell "
                      "(%d pool workers, RAM tier %.1f GiB)", (long long) n[0], p.dev[0], (long long) n[1], p.dev[1],
                      (long long) n[2], p.pool->workers(), (double) p.ram_total / 1073741824.0);
    return true;
}

const unsigned long long* TpExpertStore::tab(int rank, int layer) const { return impl_->d_tab[rank & 1] + (size_t) layer * impl_->NE; }
const unsigned long long* TpExpertStore::ring_tab_r0(int layer) const { return impl_->d_ring + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::own_mask(int rank, int layer) const { return impl_->d_mask[rank & 1] + (size_t) layer * impl_->NE; }
const uint8_t* TpExpertStore::resident_dev(int rank, int l, int e) const {
    const Impl& p = *impl_;
    const size_t idx = (size_t) l * p.NE + e;
    return rank >= 0 && rank <= 1 && p.owner[idx] == rank ? p.slot_ptr(rank, p.slot[idx]) : nullptr;
}
const uint8_t* TpExpertStore::host_blob(int l, int e) const { return impl_->host_blob(l, e); }
bool TpExpertStore::host_pinned(int l, int e) const { return impl_->is_host_pinned(l, e); }
bool TpExpertStore::has_peers() const { return !impl_->peers.empty(); }
int TpExpertStore::peer_count() const { return (int) impl_->peers.size(); }
int TpExpertStore::peer_device(int card) const {
    return card >= 0 && (size_t) card < impl_->peers.size() ? impl_->peers[(size_t) card]->device() : -1;
}
int TpExpertStore::peer_card(int l, int e) const {
    const Impl& p = *impl_;
    const size_t idx = (size_t) l * p.NE + e;
    return idx < p.peer_card_map.size() ? (int) p.peer_card_map[idx] : -1;
}
const uint8_t* TpExpertStore::peer_blob(int l, int e) const {
    const Impl& p = *impl_;
    const size_t idx = (size_t) l * p.NE + e;
    if (idx >= p.peer_card_map.size()) return nullptr;
    const int c = p.peer_card_map[idx];
    const int32_t s = p.peer_slot_map[idx];
    return c >= 0 && s >= 0 ? p.peers[(size_t) c]->slot_ptr(s) : nullptr;
}

bool TpExpertStore::begin_window(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.wake();
    p.close_logs();   // the windows before have run: their logs may be learned
    return p.ready(st0, st1, worker, err, false);
}

void TpExpertStore::ring_r0(int l, int rows, const float* x, const int32_t* ids, cudaStream_t st0) {
    Impl& p = *impl_;
    moe_ring(ids, rows, p.k, ring_tab_r0(l), x, p.width, l, p.x_dev, p.ids_dev, p.bell_dev, p.seq, st0);
}

int32_t* TpExpertStore::choices_r0(int l) const { return impl_->d_log + (size_t) l * impl_->pairs; }

void TpExpertStore::mark_done(int rank, int l, cudaStream_t side) {
    Impl& p = *impl_;
    if (l < 0 || l >= p.NM || ((l + 1) % 4 != 0 && l + 1 < p.NM)) return;
    if (const cudaError_t ce = record(p.done_ev[rank & 1][(size_t) (l / 4)], side); ce != cudaSuccess)
        p.fail(std::string("rank ") + std::to_string(rank & 1) + " layer event: " + cudaGetErrorString(ce));
}

TpExpertStore::DoorbellR0 TpExpertStore::doorbell_r0() const { return {impl_->out_dev, impl_->bell_dev, impl_->seq}; }

void TpExpertStore::issue_copies(TpWorker& worker) { impl_->learn(); impl_->issue(worker); }

bool TpExpertStore::prepare_behind_draft(TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    const uint64_t main_mask = p.NM < 64 ? ((1ull << p.NM) - 1ull) : ~0ull;
    const uint64_t mask = p.dirty_mask & main_mask;
    if (mask == 0) return true;
    p.place(worker, mask);
    return p.upload(nullptr, nullptr, worker, err, mask, /*bg_copy=*/true);
}

void TpExpertStore::end_window_r0(int rows, cudaStream_t st0) {
    Impl& p = *impl_;
    // a free buffer, else the older one (its window's choices are dropped)
    const int b = p.log_rows[0] <= 0 ? 0 : p.log_rows[1] <= 0 ? 1 : (p.log_seq[0] < p.log_seq[1] ? 0 : 1);
    p.log_rows[b] = std::min(rows, p.rows_cap);
    p.log_closed[b] = false;
    p.log_seq[b] = ++p.log_next;
    p.log_last = b;
    std::fill(p.kept[b].begin(), p.kept[b].end(), (uint8_t) 0);
    p.log_on[b] = p.on_gpu;
    cudaError_t ce = cudaMemcpyAsync(p.h_log[b], p.d_log, (size_t) p.NL * p.pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, st0);
    if (ce == cudaSuccess) ce = record(p.log_ev[b], st0);
    if (ce == cudaSuccess) ce = record(p.win_ev, st0);
    if (ce == cudaSuccess) p.win_armed = true;
    if (ce != cudaSuccess) p.fail(std::string("choice log read-back: ") + cudaGetErrorString(ce));
}

void TpExpertStore::settle_rows(int row0, int kept) {
    Impl& p = *impl_;
    const int b = p.log_last;
    if (b < 0 || p.log_rows[b] <= 0) return;
    for (int r = std::max(row0, 0); r < row0 + kept && r < p.log_rows[b]; ++r) p.kept[b][(size_t) r] = 1;
}

bool TpExpertStore::prompt_begin(cudaStream_t st0, cudaStream_t st1, TpWorker& worker, std::string& err) {
    Impl& p = *impl_;
    if (failed(err)) return false;
    p.settle(worker); p.close_logs(); p.learn(); p.issue(worker); p.settle(worker);
    return !failed(err) && p.ready(st0, st1, worker, err, true);
}

bool TpExpertStore::lend(uint64_t need_r0, uint64_t need_r1, TpWorker& worker, bool allow_mtp) {
    Impl& p = *impl_;
    p.settle(worker);
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return false;
    const uint64_t need[2] = {need_r0, need_r1};
    int64_t keep_main[2] = {-1, -1}, keep_mtp[2] = {-1, -1};
    for (int r = 0; r < 2; ++r) {   // decided for both cards before either gives anything back
        const uint64_t want = need[r] + p.floor_bytes;
        if (need[r] == 0 || fr[r] >= want) continue;
        int64_t short_b = (int64_t) (want - fr[r]);
        if (allow_mtp && p.mtp_cache[r].valid() && p.mtp_cache[r].segmented() && p.mtp_cache[r].mapped_bytes() > 0) {
            const int64_t mm = p.mtp_cache[r].mapped_bytes();
            if (short_b <= mm) {
                keep_mtp[r] = p.mtp_cache[r].seg_start_below(mm - short_b + 1);
                if (keep_mtp[r] < 0) keep_mtp[r] = 0;
                short_b = 0;
            } else {
                keep_mtp[r] = 0;
                short_b -= mm;
            }
        }
        if (short_b > 0) {
            if (!p.cache[r].valid() || !p.cache[r].segmented() || short_b > p.cache[r].mapped_bytes()) return false;
            keep_main[r] = p.cache[r].seg_start_below(p.cache[r].mapped_bytes() - short_b + 1);
            if (keep_main[r] < 0) return false;
        }
    }
    std::vector<std::pair<int32_t, int32_t>> moves[2];
    std::vector<std::tuple<int32_t, uint8_t*, uint64_t>> spills[2];
    for (int r = 0; r < 2; ++r) {
        if (keep_main[r] >= 0 || keep_mtp[r] >= 0) {
            const int64_t km = keep_main[r] >= 0 ? p.cache[r].slots_after_shrink(keep_main[r]) : -1;
            const int64_t kt = keep_mtp[r] >= 0 ? p.mtp_cache[r].slots_after_shrink(keep_mtp[r]) : -1;
            p.plan_compact(r, km, kt, moves[r], spills[r]);
        }
    }
    bool ok0 = true, ok1 = true;
    worker.run_pair(
        [&] { const core::OnDevice on(p.dev[0]); if (keep_main[0] >= 0 || keep_mtp[0] >= 0) ok0 = p.exec_compact_shrink(0, keep_main[0], keep_mtp[0], moves[0], spills[0]); },
        [&] { if (keep_main[1] >= 0 || keep_mtp[1] >= 0) ok1 = p.exec_compact_shrink(1, keep_main[1], keep_mtp[1], moves[1], spills[1]); });
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    return ok0 && ok1;
}

void TpExpertStore::lend_all(TpWorker& worker) {
    Impl& p = *impl_;
    p.settle(worker);
    for (size_t idx = 0; idx < p.tab_n(); ++idx) {
        if (const uint8_t o = p.owner[idx]; o != kCpu) {
            p.evicted[o].emplace_back((int) (idx / p.NE), (int) (idx % p.NE));
            p.evict((int) (idx / p.NE), (int) (idx % p.NE));
        }
    }
    for (int r = 0; r < 2; ++r) {
        if ((p.cache[r].valid() && p.cache[r].segmented()) || (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented()))
            p.shrink_cache(r, 0, worker);
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
}

bool TpExpertStore::reclaim(TpWorker& worker, std::string& err, bool restore) {
    Impl& p = *impl_;
    p.settle(worker);
    uint64_t fr[2];
    if (!p.free_bytes(worker, fr)) return refuse(err, "cannot query free device memory for reclaim");
    int64_t gained[2] = {0, 0};
    auto grow_r = [&](int r) {
        const bool hm = p.mtp_cache[r].valid() && p.mtp_cache[r].segmented();
        const bool hc = p.cache[r].valid() && p.cache[r].segmented();
        if (!hm && !hc) return;
        const int64_t mm = hm ? p.mtp_cache[r].mapped_bytes() : 0, fm = hm ? p.mtp_cache[r].full_mapped_bytes() : 0;
        const int64_t mc = hc ? p.cache[r].mapped_bytes() : 0, fc = hc ? p.cache[r].full_mapped_bytes() : 0;
        const int64_t lent = (fm - mm) + (fc - mc);
        if (lent <= 0) { p.shrunk[r] = false; return; }
        int64_t room = fr[r] > p.floor_bytes ? (int64_t) (fr[r] - p.floor_bytes) : 0;
        std::string e;
        bool ok = true;
        if (hm && mm < fm && room > 0) {
            const bool all_m = room >= fm - mm;
            ok = p.mtp_cache[r].grow(all_m ? INT64_MAX : mm + room, e);
            const int64_t gm = p.mtp_cache[r].mapped_bytes() - mm;
            gained[r] += gm;
            room = std::max<int64_t>(0, room - gm);
        }
        if (ok && hc && mc < fc && room > 0) {
            const bool all_c = room >= fc - mc;
            ok = p.cache[r].grow(all_c ? INT64_MAX : mc + room, e);
            gained[r] += p.cache[r].mapped_bytes() - mc;
        }
        const bool all = (!hm || p.mtp_cache[r].mapped_bytes() >= fm) && (!hc || p.cache[r].mapped_bytes() >= fc);
        p.shrunk[r] = !all;
        // A grow that succeeds stops short only where the room ends (the KV cache keeps the rest): expected, not a warning.
        if (!ok || (gained[r] > 0 && !all))
            (ok ? basalt::log::info : basalt::log::warn)(
                "basalt mistral5", "GPU %d expert tier takes back %.2f of %.2f GiB lent (%lld MiB free)%s%s", p.dev[r],
                (double) gained[r] / 1073741824.0, (double) lent / 1073741824.0, (long long) (fr[r] >> 20),
                ok ? "" : ": ", e.c_str());
    };
    worker.run_pair([&] { const core::OnDevice on(p.dev[0]); grow_r(0); }, [&] { grow_r(1); });
    bool has_empty = false;
    if (restore && gained[0] + gained[1] == 0) {
        for (int r = 0; r < 2 && !has_empty; ++r)
            for (int l = 0; l < p.NL && !has_empty; ++l)
                if (p.empty_slot(r, l) >= 0) has_empty = true;
    }
    if (gained[0] + gained[1] == 0 && !has_empty) {
        if (!restore) { p.evicted[0].clear(); p.evicted[1].clear(); }
        return true;
    }
    p.dirty_mask = p.all_layers_mask();
    ++p.gen;
    if (restore) return p.refill(worker, err);
    p.evicted[0].clear();
    p.evicted[1].clear();
    return true;
}

void TpExpertStore::shrink(TpWorker& worker) { lend_all(worker); }

void TpExpertStore::grow(TpWorker& worker) {
    if (closed_wanted(0, 0) > 0) {
        if (std::string e; !reclaim(worker, e, true))
            basalt::log::error("basalt mistral5", "tensor-mode experts: %s", e.c_str());
    }
}

uint64_t TpExpertStore::closed_wanted(uint64_t free0, uint64_t free1) const {
    const Impl& p = *impl_;
    const uint64_t fr[2] = {free0, free1};
    uint64_t need = 0;
    for (int r = 0; r < 2; ++r) {
        int64_t gap = 0;
        if (p.cache[r].valid() && p.cache[r].segmented()) gap += p.cache[r].full_mapped_bytes() - p.cache[r].mapped_bytes();
        if (p.mtp_cache[r].valid() && p.mtp_cache[r].segmented()) gap += p.mtp_cache[r].full_mapped_bytes() - p.mtp_cache[r].mapped_bytes();
        if (gap > 0 && (uint64_t) gap + p.floor_bytes > fr[r])
            need = std::max(need, (uint64_t) gap + p.floor_bytes - fr[r]);
    }
    return need;
}

uint64_t TpExpertStore::generation() const { return impl_->gen; }
bool TpExpertStore::sparse_down() const { return impl_->sparse_down_on; }
size_t TpExpertStore::down_off() const { return impl_->down_off; }
bool TpExpertStore::off_card() const { return impl_->server.joinable(); }
bool TpExpertStore::frozen() const { return impl_->cfg.diag_tier_frozen; }
uint64_t TpExpertStore::free_floor() const { return impl_->floor_bytes; }

bool TpExpertStore::failed(std::string& err) const {
    std::lock_guard<std::mutex> lk(impl_->err_mu);
    if (impl_->error.empty()) return false;
    err = "mistral5: tensor-mode experts: " + impl_->error;
    return true;
}
int64_t TpExpertStore::gpu_slots(int rank) const {
    if (rank < 0) return gpu_slots(0) + gpu_slots(1);
    const Impl& p = *impl_;
    const int r = rank & 1;
    return (p.cache[r].valid() ? p.cache[r].slots() : 0) + (p.mtp_cache[r].valid() ? p.mtp_cache[r].slots() : 0);
}
uint64_t TpExpertStore::gpu_bytes(int rank) const {
    if (rank < 0) return gpu_bytes(0) + gpu_bytes(1);
    const Impl& p = *impl_;
    const int r = rank & 1;
    return (p.cache[r].valid() ? (uint64_t) p.cache[r].bytes() : 0) +
           (p.mtp_cache[r].valid() ? (uint64_t) p.mtp_cache[r].bytes() : 0);
}
uint64_t TpExpertStore::ram_bytes() const { return impl_->ram_total; }
int64_t TpExpertStore::hits() const { return impl_->hits.load(std::memory_order_relaxed); }
int64_t TpExpertStore::lookups() const { return impl_->lookups.load(std::memory_order_relaxed); }
int64_t TpExpertStore::offloaded() const { return impl_->offloaded.load(std::memory_order_relaxed); }
std::string TpExpertStore::info_words(const char* kv_str) const {
    // every routed expert lives in the shared RAM tier (or a card cache): nothing stays on the SSD
    const program::ExpertSpill spill{0, (int64_t) impl_->NL * impl_->NE, 0};
    std::string s = "expert_slots=" + std::to_string(gpu_slots(-1)) + " expert_slots_primary=" + std::to_string(gpu_slots(0)) +
                    " ram_experts_mib=" + std::to_string(ram_bytes() >> 20) + " " + program::spill_words(spill);
    return kv_str && *kv_str ? s + " " + kv_str : s;
}
std::vector<model::ModelSession::CardExperts> TpExpertStore::experts_by_card() const {
    std::vector<model::ModelSession::CardExperts> out = {
        {impl_->dev[0], gpu_slots(0), gpu_bytes(0)},
        {impl_->dev[1], gpu_slots(1), gpu_bytes(1)},
    };
    for (size_t c = 0; c < impl_->peers.size(); ++c)
        out.push_back({impl_->peers[c]->device(), impl_->peer_slot_count[c], impl_->peer_byte_count[c]});
    return out;
}

}  // namespace basalt::models::mistral5
