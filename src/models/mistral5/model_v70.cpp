// src/models/mistral5/model_v70.cpp - (Lapilli, V100) what the model does to its weights once they are on a V100.
#include "models/mistral5/model.hpp"

#include "basalt/kernels/mx8_v70.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace basalt::models::mistral5 {

bool Mistral5Model::arrange_v70(int rank, std::string& err) {
    namespace v70 = basalt::kernels::mx8_v70;
    std::vector<Mx8*> all;
    const auto attention = [&](SdsaWeights& s) { all.insert(all.end(), {&s.qkv, &s.out, &s.idx_q}); };
    const auto experts = [&](MoeWeights& m) { all.insert(all.end(), {&m.sh_up, &m.sh_down}); };
    for (BlockWeights& b : blocks_[rank]) {
        all.insert(all.end(), {&b.gdp.in, &b.gdp.out, &b.up, &b.down});
        attention(b.sdsa);
        experts(b.moe);
    }
    all.push_back(&mtp_w_[rank].eh);
    attention(mtp_w_[rank].sdsa);
    experts(mtp_w_[rank].moe);
    all.push_back(&head_[rank]);
    all.push_back(&dhead_[rank]);
    all.erase(std::remove_if(all.begin(), all.end(), [](const Mx8* m) { return !m->w || m->v70; }), all.end());

    // the card is nearly full by now: a buffer of a fair size if it has one, else of the least
    size_t least = 0, most = 0;
    for (const Mx8* m : all) {
        least = std::max(least, v70::arrange_bytes(m->K));
        most = std::max(most, (size_t) (m->rows / v70::kRows * v70::group_bytes(m->K)) + 128);
    }
    size_t bytes = std::max(least, std::min(most, (size_t) 64 << 20));
    void* scratch = nullptr;
    while (cudaMalloc(&scratch, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        scratch = nullptr;
        if (bytes == least) {
            err = "out of device memory putting the MXFP8 matrices in a V100's order";
            return false;
        }
        bytes = std::max(least, bytes / 2);
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    for (Mx8* m : all) {
        ok = v70::arrange(const_cast<uint8_t*>(m->w), m->rows, m->K, scratch, bytes, err, &m->top);
        if (!ok) break;
        m->v70 = true;
    }
    cudaFree(scratch);
    if (ok)
        basalt::log::info("basalt mistral5", "%d MXFP8 matrices in a V100's order in %.0f ms", (int) all.size(),
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return ok;
}

}  // namespace basalt::models::mistral5
