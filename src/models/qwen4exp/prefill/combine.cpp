#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::finish() {
    if (cpu_fut.valid()) {   // CPU share: its rows into Dm's tail
        cudaEventRecord(m.cpu_gev[1], m.cs);   // after the GPU's expert work
        if (!cpu_fut.get()) {
            std::string ignored;
            (void) join_peers(ignored);
            err = "prefill: a CPU expert has no blob";
            return false;
        }
        cudaMemcpyAsync(m.Dm + (size_t) (T * K - rows_cpu) * N, m.cpu_rows, (size_t) rows_cpu * N * sizeof(float),
                        cudaMemcpyHostToDevice, m.cs);
        owner.stats_.experts_cpu += n_cpu;
        owner.stats_.cpu_share = m.cpu_share_now;
    }
    if (peer_sum && !peer0_ran) cudaMemsetAsync(m.bo, 0, (size_t) T * N * sizeof(float), m.cs);
    if (!join_peers(err)) return false;   // multi-GPU: the peer's rows are in Dm (or summed in bo)
    if (!(l == 0 && ple_on)) copy_ahead(l + 1);   // layer 1's upload of its PLE rows goes first
    if (peer_sum)   // (Lapilli) the peer's rows are its sums, already in bo
        moe_combine_peer(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, peer_sum_row0, peer_sum_row0 + peer_sum_rows, m.cs);
    else
        moe_combine(m.Dm, m.slot_dev, m.w, m.shared, m.sg, m.bo, T, K, m.cs);
    return true;
}

}  // namespace basalt::prefill
