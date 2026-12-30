// src/kernels/cuda/mx8_v70.cu - (Lapilli, V100) MXFP8 matrices on a V100 (mx8_v70.hpp): their order, the products of a decode window, and
// single rows of them.
#include "mx8_v70.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::kernels::mx8_v70 {
namespace {

constexpr int kCols = 16;                 // the columns of a launch
constexpr size_t kSmemMost = 96 * 1024;   // a V100's shared memory: a block's, and an SM's blocks'
constexpr int kStepBytes = 1024 + 128;    // of a tile's step in it
constexpr int kSms = 80;                  // a V100's SMs

// The warps of the busiest SM when `groups` groups go by blocks of `warps`.
constexpr int busiest(int groups, int warps) { return ((groups + warps - 1) / warps + kSms - 1) / kSms * warps; }

[[noreturn]] void refuse(const char* what, int64_t rows, int64_t K) {
    basalt::log::error("basalt", "MXFP8 on a V100: %s (%lld x %lld)", what, (long long) rows, (long long) K);
    std::exit(1);
}

using Fn = void (*)(const uint8_t*, const uint32_t*, float*, int, int, int, int64_t, int, const int*, const int*);
Fn kernel_for(int tiles, int warps) {
    if (tiles == 1) return warps == 4 ? product_kernel<1, 4, false> : product_kernel<1, 8, false>;
    return warps == 4 ? product_kernel<2, 4, false> : product_kernel<2, 8, false>;
}
constexpr Fn kListed = product_kernel<1, 4, true>;

std::atomic<int> forced_warps{0}, forced_held{0};

// The kernels' shared-memory opt-in, once a device.
void raise_smem(int64_t rows, int64_t K) {
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (raised[dev & 63].load(std::memory_order_acquire)) return;
    for (const Fn f : {kernel_for(1, 4), kernel_for(1, 8), kernel_for(2, 4), kernel_for(2, 8), kListed})
        if (cudaFuncSetAttribute((const void*) f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kSmemMost) != cudaSuccess)
            refuse("the shared-memory opt-in", rows, K);
    raised[dev & 63].store(true, std::memory_order_release);
}

}  // namespace

void force_plan(int warps, int held) {
    forced_warps.store(warps, std::memory_order_relaxed);
    forced_held.store(held, std::memory_order_relaxed);
}

bool arrange(uint8_t* w, int64_t rows, int64_t K, void* scratch, size_t bytes, std::string& err, int* top) {
    if (!w || !fits(rows, K) || !scratch || bytes < arrange_bytes(K) || (reinterpret_cast<uintptr_t>(scratch) & 127) != 0) {
        err = "an MXFP8 matrix of " + std::to_string(rows) + " x " + std::to_string(K) + " cannot be put in a V100's order";
        return false;
    }
    const int64_t gb = group_bytes(K), groups = rows / kRows;
    const int64_t at_once = std::min<int64_t>((int64_t) (bytes - 128) / gb, 1 << 20);
    auto* const seen = static_cast<unsigned*>(scratch);   // whether there was a wrong code, the largest scale; from the 128th byte, a turn's groups
    auto* const to = static_cast<uint8_t*>(scratch) + 128;
    unsigned got[2] = {};
    cudaError_t e = cudaMemset(seen, 0, sizeof got);
    for (int64_t g = 0; g < groups && e == cudaSuccess; g += at_once) {
        const int64_t n = std::min(at_once, groups - g);
        arrange_kernel<<<(unsigned) n, 256>>>(w + g * gb, to, (int) K, seen, seen + 1);
        e = cudaGetLastError();
        if (e == cudaSuccess) e = cudaMemcpy(w + g * gb, to, (size_t) (n * gb), cudaMemcpyDeviceToDevice);
    }
    if (e == cudaSuccess) e = cudaMemcpy(got, seen, sizeof got, cudaMemcpyDeviceToHost);
    if (e != cudaSuccess) {
        err = std::string("putting an MXFP8 matrix in a V100's order: ") + cudaGetErrorString(e);
        return false;
    }
    if (got[0]) {
        err = "an MXFP8 matrix of " + std::to_string(rows) + " x " + std::to_string(K) + " has a code that is not a number, or a scale of 2^127";
        return false;
    }
    if (top) *top = std::max(1, (int) got[1]);
    return true;
}

// The plan of a launch, as a V100 measured it (mx8_v70_parity --bench plans). Blocks of 8 warps, whose fill serves twice the rows of one of 4;
// blocks of 4 only for products of up to 8 columns that leave an SM a tenth less to do that way. Fills of 24 steps while an SM has three
// blocks to run or fewer, of 8 past that: a block then takes less shared memory, and an SM has more of them under way.
void mmvq(const uint8_t* w, const void* x_q8_1, float* y, int K, int rows, int64_t ld_y, int ncols, void* stream) {
    if (!fits(rows, K) || ncols < 1 || (reinterpret_cast<uintptr_t>(w) & 15) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0)
        refuse("a product", rows, K);
    raise_smem(rows, K);
    const int steps = K / kStep, groups = rows / kRows;
    for (int c0 = 0; c0 < ncols; c0 += kCols) {
        const int cols = std::min(kCols, ncols - c0), tiles = cols > 8 ? 2 : 1;
        int warps = forced_warps.load(std::memory_order_relaxed), held = forced_held.load(std::memory_order_relaxed);
        if (warps != 4 && warps != 8) warps = tiles == 1 && groups > 8 * kSms && busiest(groups, 4) * 10 <= busiest(groups, 8) * 9 ? 4 : 8;
        const int blocks = (groups + warps - 1) / warps, most = (int) (kSmemMost / (size_t) (kStepBytes * tiles)) & ~(kAhead - 1);
        if (held < kAhead || held > most) held = blocks > 3 * kSms ? 8 : 24;
        held = std::min(held, (steps + kAhead - 1) & ~(kAhead - 1));
        const size_t smem = (size_t) held * (size_t) tiles * kStepBytes;
        kernel_for(tiles, warps)<<<(unsigned) blocks, (unsigned) (warps * 32), smem, (cudaStream_t) stream>>>(
            w, static_cast<const uint32_t*>(x_q8_1) + (size_t) c0 * (size_t) (K / 32) * 9, y + (size_t) c0 * (size_t) ld_y, K, groups, cols,
            ld_y, held, nullptr, nullptr);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse(cudaGetErrorString(e), rows, K);
}

void mmvq_rows(const uint8_t* w, const void* x_q8_1, int K, const int* list, const int* count, int cap, float* y, void* stream) {
    if (!fits(kRows, K) || cap < 1 || (reinterpret_cast<uintptr_t>(w) & 15) != 0 || (reinterpret_cast<uintptr_t>(x_q8_1) & 3) != 0)
        refuse("a product of listed rows", cap, K);
    raise_smem(cap, K);
    const int steps = (K / kStep + kAhead - 1) & ~(kAhead - 1), held = std::min(steps, (int) (kSmemMost / 2 / kStepBytes) & ~(kAhead - 1));
    kListed<<<(unsigned) ((cap + 3) / 4), 4 * 32, (size_t) held * kStepBytes, (cudaStream_t) stream>>>(
        w, static_cast<const uint32_t*>(x_q8_1), y, K, cap, 1, 0, held, list, count);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse(cudaGetErrorString(e), cap, K);
}

void gather_rows(const uint8_t* from, const int32_t* ids, int64_t n, uint8_t* to, int64_t at, int64_t K, void* stream) {
    if (n <= 0) return;
    if (!fits(kRows, K) || at < 0) refuse("a copy of rows", n, K);
    gather_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(from, ids, to, at, (int) K);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse(cudaGetErrorString(e), n, K);
}

void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, bool striped, const int32_t* ids, int64_t n,
                     uint8_t* to, int64_t at, int64_t K, void* stream) {
    if (n <= 0) return;
    if (!fits(kRows, K) || at < 0) refuse("a TP=2 copy of rows", n, K);
    gather_tp2_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(h0, h1, r0, striped, ids, to, at, (int) K);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) refuse(cudaGetErrorString(e), n, K);
}

}  // namespace basalt::kernels::mx8_v70
