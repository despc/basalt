#include <string>
#include <cstdlib>
#include "gpu.hpp"

#include "basalt/core/card_link.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include "basalt/model/multi_gpu.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/program/options.hpp"

#include <cstdio>
#include <cuda_runtime.h>
#include <string>

namespace basalt::program::cli {

std::optional<int> select_gpus(CommonOptions& o, std::vector<GpuCard>& chosen_cards, const model::ModelAdapter* adapter) {
    namespace bp = basalt::program;
    bp::GpuSpec spec;
    bp::GpuMode mode = bp::GpuMode::One;
    std::string gerr;
    if (!bp::parse_gpu_spec(o.gpu, spec, gerr) || !bp::parse_gpu_mode(o.gpu_mode, mode, gerr)) {
        if (o.gpu_plan) {
            bp::GpuChoice bad;
            bad.error = gerr;
            std::printf("%s\n", bp::gpu_plan_json({}, bad).c_str());
        } else {
            basalt::log::error("basalt", "%s", gerr.c_str());
        }
        return 2;
    }
    bool known = false;
    const std::vector<bp::GpuCard> visible = bp::visible_gpus(known);
    // (Lapilli, as v0.7) two or more cards without gpu-mode: peer for a model whose peer cards hold its experts
    std::string default_note;
    if (adapter != nullptr) {
        const size_t named = spec.kind == bp::GpuSpec::Kind::List ? spec.list.size()
                             : spec.kind == bp::GpuSpec::Kind::All ? visible.size() : 1;
        const bp::GpuMode picked = bp::default_gpu_mode(mode, named, adapter->gpu_modes());
        if (picked != mode)
            default_note = "gpu-mode peer: the default with " + std::to_string(named) + " cards for " + o.model_name +
                           " (its experts on the cards after the main one, as Lapilli v0.7); gpu-mode sets it";
        mode = picked;
    }
    const auto modes = adapter ? adapter->gpu_modes() : bp::GpuModes{};
    bp::GpuChoice choice = bp::choose_gpus(spec, mode, o.gpu_share, visible, known, modes.mixed_peer);
    if (choice.error.empty() && adapter != nullptr) choice.error = bp::check_gpu_modes(choice, o.model_name, modes, visible);
    if (choice.error.empty() && !default_note.empty()) choice.notes.push_back(default_note);
    if (o.gpu_plan) {
        std::string lossy;
        for (const auto& f : o.lossy) lossy += (lossy.empty() ? "" : ",") + f.flag;
        std::printf("%s\n", bp::gpu_plan_json(visible, choice, o.arch, o.quality_flags, o.quality_window, o.plan_spec, o.max_context,
                                             o.model_name, lossy, o.community_kv).c_str());
        return choice.error.empty() ? 0 : 2;
    }
    if (!choice.error.empty()) { basalt::log::error("basalt", "%s", choice.error.c_str()); return 2; }
    for (const std::string& s : choice.notes) basalt::log::info("basalt", "%s", s.c_str());
    if (!choice.warning.empty()) basalt::log::warn("basalt", "%s", choice.warning.c_str());
    bp::apply_gpus(visible, choice.cards);
    int seen = 0;
    if (cudaGetDeviceCount(&seen) != cudaSuccess || seen < (int) choice.cards.size()) {
        basalt::log::error("basalt", "gpu %s: CUDA sees %d of the %zu GPUs chosen", o.gpu.empty() ? "0" : o.gpu.c_str(),
                           seen, choice.cards.size());
        return 2;
    }
    // (Lapilli, V100) A KV pool maps a slot's cells as its conversation grows, through the driver's virtual memory management.
    // Without it on the main card (a V100 under Windows) the pool would be held whole at once and counted again, so the
    // start runs as --kv-pool off, as Lapilli v0.11's sessions ran: each slot holds its whole context (a model whose caches
    // always sit in its pool holds them whole), and one slot serves unless --max-running asks for more.
    if (!basalt::core::vmm::supported() && !(adapter && adapter->uses_fixed_kv_pool())) {
        if (o.kv_pool || (o.max_running <= 0 && o.batch > 1))
            basalt::log::info("basalt", "no virtual memory management on this card: each slot holds its whole context (--kv-pool off)%s",
                              o.max_running <= 0 && o.batch > 1 ? ", one slot (--max-running sets more)" : "");
        o.kv_pool = false;
        if (o.max_running <= 0) o.batch = 0;
    }
    // the cards the load receives: with several, each one's free memory before anything is loaded; the shares as given
    basalt::model::GpuCards& gc = o.gpus;
    gc = {};
    gc.mode = choice.mode;
    gc.given = choice.shares;
    gc.diag_cut = o.diag_gpu_cut;
    gc.diag_same = o.diag_gpu_same;
    for (size_t d = 0; d < choice.cards.size(); ++d) {
        const int i = choice.cards[d];
        basalt::model::GpuCards::Card c;
        c.device = (int) d;
        c.info = (size_t) i < visible.size() ? visible[(size_t) i] : bp::GpuCard{};
        c.index = i;
        c.label = bp::gpu_label(visible, i);
        if (choice.cards.size() > 1) c.free = basalt::core::card_free_bytes((int) d);   // (one card: no context made here)
        gc.cards.push_back(c);
        chosen_cards.push_back(c.info);
    }
    int drv = 0, rt = 0;
    (void) cudaDriverGetVersion(&drv);
    (void) cudaRuntimeGetVersion(&rt);
    basalt::log::info("basalt", "system: %s, CUDA driver %d.%d / runtime %d.%d",
                      basalt::platform::host_os_name().c_str(),
                      drv / 1000, (drv % 1000) / 10, rt / 1000, (rt % 1000) / 10);
    basalt::log::info("basalt", "%s", basalt::model::gpu_start_line(gc).c_str());
    // An integrated GPU takes its memory from the system's: what the driver reports for it, beside the RAM the host has
    // and the reserve the planner keeps clear of that report.
    for (size_t d = 0; d < gc.cards.size(); ++d) {
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, (int) d) != cudaSuccess || integrated == 0) {
            (void) cudaGetLastError();
            continue;
        }
        int prev = 0;
        (void) cudaGetDevice(&prev);
        size_t free_b = 0, total_b = 0;
        const bool read = cudaSetDevice((int) d) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        const std::string why = read ? "" : cudaGetErrorString(cudaGetLastError());
        (void) cudaSetDevice(prev);
        if (!read) {
            basalt::log::warn("basalt", "gpu %zu is an integrated GPU and its memory is not readable: %s", d,
                              why.c_str());
            continue;
        }
        basalt::log::info("basalt", "gpu %zu is integrated: cudaMemGetInfo %llu MiB free of %llu MiB; host RAM %llu MiB available "
                                    "of %llu MiB; --vram-reserve-mib %d",
                          d, (unsigned long long) (free_b >> 20), (unsigned long long) (total_b >> 20),
                          (unsigned long long) (basalt::platform::available_memory() >> 20),
                          (unsigned long long) (basalt::platform::total_physical_memory() >> 20), o.vram_reserve_mib);
    }
    // a split hands a window's activations from one card to the next and a peer reads its experts device to device: both
    // want peer access, which every pair opts into once per process
    // (Lapilli) BASALT_PEER_NO_P2P=1 (or STRATA_PEER_NO_P2P=1, Strata's setting) leaves every pair without peer access, as
    // does the default as soon as a chosen card is a Volta (compute 7.x): direct copies between two V100s were found to
    // return wrong data. The copies then go the long way, through the host, as for a pair the driver refuses.
    // BASALT_PEER_NO_P2P=0 requests peer access anyway. enable_peer_access() itself keeps the same rule (card_link.cpp).
    if (gc.cards.size() > 1) {
        const char* why = "";
        if (basalt::core::peer_access_off((int) gc.cards.size(), &why)) {
            basalt::log::info("basalt", "peer access: off (%s)", why);
        } else {
            int tried = 0;
            const int pairs = basalt::core::enable_peer_access((int) gc.cards.size(), tried);
            if (tried > 0) basalt::log::info("basalt", "peer access: %d of %d ordered pairs enabled", pairs, tried);
        }
    }
    // Pre-allocate the 64-byte mapped wait-abort word on each chosen card before model loading claims VRAM/pinned RAM.
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (!have_prev) (void) cudaGetLastError();
    for (const auto& c : gc.cards) {
        if (cudaSetDevice(c.device) == cudaSuccess) (void) basalt::kernels::wait_abort_try_init();
        else (void) cudaGetLastError();
    }
    if (have_prev) (void) cudaSetDevice(prev);
    return std::nullopt;
}

}  // namespace basalt::program::cli
