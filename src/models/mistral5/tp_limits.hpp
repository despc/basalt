// Shared budget checks for the tensor planner and the live expert store.
#pragma once

#include "basalt/core/exact_slots.hpp"
#include "basalt/core/ram_load.hpp"

namespace basalt::models::mistral5 {

struct TpSlotSplit {
    std::vector<int64_t> counts[2];
    int64_t mtp_n[2] = {0, 0};
    int64_t short_of[2] = {-1, -1};
};

// An explicit count covers both cards and all active layers. Spread each rank's slots in layer
// order, starting the second rank where the first left off so their remainders never stack.
inline bool tp_exact_slots(TpSlotSplit& sp, const int64_t avail[2], int main, int experts, bool mtp, int count,
                           int diagnostic, uint64_t free_bytes, int reserve_mib, std::string& err) {
    const int64_t layers = (int64_t) main + (mtp ? 1 : 0);
    const int64_t fit = std::min(layers * experts, avail[0] + avail[1]);
    if (count > fit) {
        err = core::exact_slots_refusal(count, fit, "", free_bytes, reserve_mib);
        return false;
    }
    if (diagnostic >= 0) {
        err = "use either --expert-cache or --diag-tier-vram in tensor mode";
        return false;
    }
    const int64_t first = std::clamp(((int64_t) count + 1) / 2, std::max<int64_t>(0, count - avail[1]), avail[0]);
    for (int r = 0; r < 2; ++r) {
        const int64_t n = r == 0 ? first : count - first;
        const int64_t start = r == 0 ? 0 : first % layers;
        sp.counts[r].assign((size_t) main, n / layers);
        if (mtp) sp.mtp_n[r] = n / layers;
        for (int64_t i = 0; i < n % layers; ++i) {
            const auto layer = (size_t) ((start + i) % layers);
            if (layer == (size_t) main) ++sp.mtp_n[r];
            else ++sp.counts[r][layer];
        }
    }
    return true;
}

inline uint64_t tp_ram_room(uint64_t budget, uint64_t available, uint64_t pending, uint64_t reserve) {
    const uint64_t remaining = available > pending ? available - pending : 0;
    const uint64_t tracking = core::pin_tracking_bytes(pending);
    uint64_t room = remaining > tracking ? core::ram_tier_room(remaining - tracking, core::plan_reserve(reserve), true) : 0;
    if (budget && room > budget) room = budget;
    return room;
}

// Compute per-layer, per-rank count of colder VRAM slots to back in pinned RAM (0..100% of each rank's VRAM slots)
// using all available host RAM above --ram-reserve-mib (and --resident-budget-gib).
inline uint64_t tp_plan_ram_backup(int ram_nl, int n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                   const std::vector<int64_t> gpu_counts[2], uint64_t room,
                                   std::vector<int64_t> backup_out[2]) {
    for (int r = 0; r < 2; ++r) backup_out[r].assign((size_t) ram_nl, 0);
    std::vector<int64_t> cold((size_t) ram_nl, 0);
    uint64_t total = 0;
    int64_t cap_total = 0;
    for (int l = 0; l < ram_nl; ++l) {
        const int64_t g0 = l < (int) gpu_counts[0].size() ? gpu_counts[0][(size_t) l] : 0;
        const int64_t g1 = l < (int) gpu_counts[1].size() ? gpu_counts[1][(size_t) l] : 0;
        cold[(size_t) l] = std::max<int64_t>(0, (int64_t) n_expert - g0 - g1);
        if (cold[(size_t) l] > 0) total += core::ram_padded(layer_blob_bytes[(size_t) l] * (uint64_t) cold[(size_t) l]);
        cap_total += g0 + g1;
    }
    if (total >= room || cap_total <= 0) return total;
    for (;;) {
        bool added = false;
        for (int l = 0; l < ram_nl; ++l) {
            const uint64_t bb = layer_blob_bytes[(size_t) l];
            for (int r = 0; r < 2; ++r) {
                const int64_t lim = l < (int) gpu_counts[r].size() ? gpu_counts[r][(size_t) l] : 0;
                if (backup_out[r][(size_t) l] >= lim) continue;
                const int64_t cur_n = cold[(size_t) l] + backup_out[0][(size_t) l] + backup_out[1][(size_t) l];
                const uint64_t cur_b = cur_n > 0 ? core::ram_padded(bb * (uint64_t) cur_n) : 0;
                const uint64_t next_b = core::ram_padded(bb * (uint64_t) (cur_n + 1));
                const uint64_t delta = next_b - cur_b;
                if (total + delta > room) return total;
                total += delta;
                ++backup_out[r][(size_t) l];
                added = true;
            }
        }
        if (!added) break;
    }
    return total;
}

inline bool tp_ram_fits(uint64_t bytes, uint64_t budget, uint64_t available, uint64_t pending,
                        uint64_t reserve, std::string& err) {
    if (budget && bytes > budget) {
        err = "tensor mode needs " + std::to_string(bytes >> 20) + " MiB of expert RAM, above --resident-budget-gib";
        return false;
    }
    // Hold back driver tracking for pending pinned buffers as well as for the store itself.
    const uint64_t remaining = available > pending ? available - pending : 0;
    const uint64_t tracking = core::pin_tracking_bytes(pending);
    if (remaining <= tracking || bytes > core::ram_tier_room(remaining - tracking, core::plan_reserve(reserve), true)) {
        err = "tensor mode cannot pin the full expert store above the RAM reserve";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
