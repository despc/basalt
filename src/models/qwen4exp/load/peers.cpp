// src/models/qwen4exp/load/peers.cpp - see peers.hpp.
#include "peers.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>

namespace basalt::models::qwen4exp::engine_local {

void TierPeers::set_open(const Open& in) {
    in_ = in;
    outside_.clear();
    for (const auto& pr : *in.profile)
        if (in.main->slot_of(pr.first, pr.second) < 0) outside_.push_back(pr);
}

bool TierPeers::peer_card(size_t card, int device, std::string& err) {
    while (more_.size() + 2 <= card) more_.push_back(std::make_unique<basalt::core::PeerExperts>());
    return tier(card).prepare(device, *in_.src, in_.n_layers, in_.n_expert, in_.n_embd, in_.n_ff, err);
}

uint64_t TierPeers::peer_room(size_t card) const {
    const uint64_t free = tier(card).room(), keep = in_.keep ? in_.keep(card) : 0;
    return free > keep ? free - keep : 0;
}

basalt::model::PeerSpec TierPeers::peer_spec() const {
    basalt::model::PeerSpec s;
    s.deal = basalt::model::PeerDeal::Experts;
    for (const auto& pr : outside_) s.unit.push_back(basalt::core::PeerExperts::slot_bytes(pr.first));
    s.reserve = in_.reserve;
    if (in_.stages) {
        s.stage_layers = (int) in_.n_layers;
        s.stage_lo = 2;   // the first two layers stay on the main card
    }
    return s;
}

bool TierPeers::peer_place(const basalt::model::PeerPlacement& p, std::string& err) {
    int64_t held = in_.main->slots();
    const size_t n = p.held.size();
    // On mixed Blackwell+Volta peer tiers, assign the hottest peer experts to fast Blackwell peers (cc >= 10) first
    // so decode routes hit the fast peer far more often, then deal the remaining cooler experts evenly across Volta.
    std::vector<int> fast_cc(n, 0);
    bool has_fast = false, has_slow = false;
    for (size_t card = 1; card < n; ++card) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, tier(card).device()) == cudaSuccess) {
            fast_cc[card] = major;
            if (major >= 10) has_fast = true;
            else if (major > 0) has_slow = true;
        } else {
            cudaGetLastError();
        }
    }
    std::vector<std::vector<std::pair<int32_t, int32_t>>> picks(n);
    if (has_fast && has_slow) {
        std::vector<int64_t> cap(n, 0);
        for (size_t card = 1; card < n; ++card) cap[card] = p.held[card];
        std::vector<size_t> fast_cards, slow_cards;
        for (size_t card = 1; card < n; ++card)
            (fast_cc[card] >= 10 ? fast_cards : slow_cards).push_back(card);
        size_t fi = 0, si = 0;
        for (size_t j = 0; j < outside_.size() && j < p.owner.size(); ++j) {
            if (p.owner[j] <= 0) continue;
            size_t chosen = 0;
            for (size_t k = 0; k < fast_cards.size(); ++k) {
                const size_t c = fast_cards[(fi + k) % fast_cards.size()];
                if ((int64_t) picks[c].size() < cap[c]) { chosen = c; fi = (fi + k + 1) % fast_cards.size(); break; }
            }
            if (chosen == 0) {
                for (size_t k = 0; k < slow_cards.size(); ++k) {
                    const size_t c = slow_cards[(si + k) % slow_cards.size()];
                    if ((int64_t) picks[c].size() < cap[c]) { chosen = c; si = (si + k + 1) % slow_cards.size(); break; }
                }
            }
            if (chosen > 0) picks[chosen].push_back(outside_[j]);
        }
    } else {
        for (size_t j = 0; j < outside_.size() && j < p.owner.size(); ++j)
            if (p.owner[j] > 0 && (size_t) p.owner[j] < n) picks[(size_t) p.owner[j]].push_back(outside_[j]);
    }
    for (size_t card = 1; card < n; ++card) {
        basalt::core::PeerExperts& t = tier(card);
        if (!t.fill(picks[card], *in_.reads, err)) return false;
        in_.after->push_back([&t](std::string& e) { return t.verify_fill(e); });
        held += t.resident();
        basalt::log::info("basalt generate", "peer GPU %d: %lld experts, %.2f GiB (read in the start's pass)", t.device(),
                          (long long) t.resident(), t.gib());
    }
    basalt::log::info("basalt generate", "with the main card's %lld experts that is %lld of %lld on the GPUs",
                      (long long) in_.main->slots(), (long long) held, (long long) (in_.n_layers * in_.n_expert));
    return true;
}

std::string TierPeers::peer_main() const {
    char b[96];
    std::snprintf(b, sizeof b, "dense, KV, %lld experts (%.1f GiB)", (long long) in_.main->slots(), in_.main->gib());
    return b;
}

}  // namespace basalt::models::qwen4exp::engine_local
