// src/kernels/cuda/mx8_v70.cuh - (Lapilli, V100) the kernels of mx8_v70.cu: a file of their own, so that a host program can run them too.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/kernels/mma884.cuh"
#include "basalt/kernels/mx8_v70.hpp"
#include "basalt/kernels/weight_load.cuh"

namespace basalt::kernels::mx8_v70 {
namespace {

constexpr int kAhead = 4;   // the steps whose weights are on their way

// Two fp16 a word, the first one low.
__device__ __forceinline__ unsigned mul2(unsigned a, unsigned b) {
    const __half2 h = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ unsigned add2(unsigned a, unsigned b) {
    const __half2 h = __hadd2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&h);
}
// Bytes 0 and 2 of four E4M3 codes (`w >> 8`: 1 and 3) as two halves, each exactly half its code's value.  A code's seven low bits in an fp16's
// place are 2^-8 of it; the product by 2^7 is there for the smallest codes, which would be subnormals: what a tensor core does with
// those is not specified (PTX ISA, mma: precision and rounding).
__device__ __forceinline__ unsigned weights(unsigned w) {
    const unsigned v = w & 0x00FF00FFu;
    return mul2((v + (v & 0x00800080u)) << 7, 0x58005800u);
}
// Bytes 0 and 2 of four int8 codes as two halves, exactly: the code + 128 in the low bits of 1536, less 1664.
__device__ __forceinline__ unsigned activations(unsigned x) { return add2((x & 0x00FF00FFu) ^ 0x66806680u, 0xE680E680u); }

// A decode window's product.  A warp takes the 8 rows of a group by T tiles of 8 columns, and its four 8 x 8 x 4 products a quarter each of a
// 128-value step: the k of a product are the 32 values under one scale.  Their sum starts at zero and goes to the row's total times both
// scales (what ggml does with these blocks); the four totals are added last, (0 + 1) + (2 + 3).  No sum depends on the columns, the block's warps
// nor the steps held.
// Shared memory: the activations of `held` steps in the weights' own order, [step][tile][half][lane] 16 codes, then
// [step][tile][quarter][2] four scales, as a lane's accumulators take them.
// LISTED: a warp takes the group of row list[its index] and writes that row's first column alone, for the first `count` rows; `groups` is the
// warps of the launch.
template <int T, int WARPS, bool LISTED>
__global__ void __launch_bounds__(WARPS * 32)
    product_kernel(const uint8_t* __restrict__ w, const uint32_t* __restrict__ xq, float* __restrict__ y, int K, int groups, int cols,
                   int64_t ld_y, int held, const int* __restrict__ list, const int* __restrict__ count) {
    extern __shared__ __align__(16) char smem[];
    constexpr int kThreads = WARPS * 32;
    const int tid = (int) threadIdx.x, lane = tid & 31, quarter = (lane >> 2) & 3, up = lane >> 4, steps = K / kStep;
    uint4* const xs = reinterpret_cast<uint4*>(smem);
    float4* const xd = reinterpret_cast<float4*>(smem + (size_t) held * T * 1024);
    const int g = (int) blockIdx.x * WARPS + (tid >> 5);
    const bool mine = g < (LISTED ? *count : groups);
    const int row = LISTED && mine ? list[g] : 0;
    const uint8_t* const group = w + (size_t) (LISTED ? row / kRows : mine ? g : groups - 1) * (size_t) group_bytes(K);
    const uint4* const wc = reinterpret_cast<const uint4*>(group) + lane;                                // a step: 64 of them
    const uint32_t* const wd = reinterpret_cast<const uint32_t*>(group + 8 * (size_t) K) + 2 * quarter + up;   // a step: 8
    uint4 c0[kAhead], c1[kAhead];
    uint32_t cd[kAhead];
#pragma unroll
    for (int j = 0; j < kAhead; ++j) {
        const int t = min(j, steps - 1);
        c0[j] = basalt::volta::ldg_weight(wc + 64 * t);
        c1[j] = basalt::volta::ldg_weight(wc + 64 * t + 32);
        cd[j] = __ldg(wd + 8 * t);
    }
    float total[T][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) total[t][i] = 0.0f;

#pragma unroll 1
    for (int s0 = 0; s0 < steps; s0 += held) {
        const int n = min(held, steps - s0);
        if (s0 > 0) __syncthreads();   // every warp is done with the steps before
        {   // q8_1 blocks: a word of scale, eight of codes.  A turn: four words of one, for one lane
            const int pieces = n * T * 64;
            constexpr int kAtOnce = 2;
#pragma unroll 1
            for (int e0 = tid; e0 < pieces; e0 += kAtOnce * kThreads) {
                uint4 v[kAtOnce];
#pragma unroll
                for (int j = 0; j < kAtOnce; ++j) {
                    const int e = e0 + j * kThreads, l = lane, st = e >> 6, c = 8 * (st % T) + (l & 3) + 4 * (l >> 4);
                    v[j] = make_uint4(0u, 0u, 0u, 0u);
                    if (e < pieces && c < cols) {
                        const uint32_t* const b = xq + ((size_t) c * (K / 32) + (size_t) (s0 + st / T) * 4 + quarter) * 9 + 1 + 4 * ((e >> 5) & 1);
                        v[j] = make_uint4(__ldg(b), __ldg(b + 1), __ldg(b + 2), __ldg(b + 3));
                    }
                }
#pragma unroll
                for (int j = 0; j < kAtOnce; ++j)
                    if (e0 + j * kThreads < pieces) xs[e0 + j * kThreads] = v[j];
            }
            float* const xf = reinterpret_cast<float*>(xd);
#pragma unroll 1
            for (int e = tid; e < n * T * 32; e += kThreads) {
                const int st = e >> 5, c = 8 * (st % T) + (e & 1) + 4 * ((e >> 1) & 1) + 2 * ((e >> 2) & 1);
                float d = 0.0f;
                if (c < cols) {
                    const uint32_t b = __ldg(xq + ((size_t) c * (K / 32) + (size_t) (s0 + st / T) * 4 + ((e >> 3) & 3)) * 9);
                    d = __low2float(*reinterpret_cast<const __half2*>(&b));
                }
                xf[e] = d;
            }
        }
        __syncthreads();
        if (!mine) continue;
#pragma unroll 1
        for (int s1 = 0; s1 < n; s1 += kAhead) {
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const int s = s1 + j;
                if (s >= n) break;
                const uint4 a0 = c0[j], a1 = c1[j];
                const uint32_t d = cd[j] >> (8 * (lane & 1));   // rows (lane & 1) and (lane & 1) + 2 of the lane's four
                const int next = min(s0 + s + kAhead, steps - 1);   // the last steps load the last one again: no branch
                c0[j] = basalt::volta::ldg_weight(wc + 64 * next);
                c1[j] = basalt::volta::ldg_weight(wc + 64 * next + 32);
                cd[j] = __ldg(wd + 8 * next);
                const unsigned a[16] = {weights(a0.x), weights(a0.x >> 8), weights(a0.y), weights(a0.y >> 8),
                                        weights(a0.z), weights(a0.z >> 8), weights(a0.w), weights(a0.w >> 8),
                                        weights(a1.x), weights(a1.x >> 8), weights(a1.y), weights(a1.y >> 8),
                                        weights(a1.z), weights(a1.z >> 8), weights(a1.w), weights(a1.w >> 8)};
                const float r0 = __uint_as_float((d & 255u) << 23), r1 = __uint_as_float(((d >> 16) & 255u) << 23);
#pragma unroll
                for (int t = 0; t < T; ++t) {
                    const uint4 x0 = xs[(s * T + t) * 64 + lane], x1 = xs[(s * T + t) * 64 + 32 + lane];
                    const float4 dx = xd[(s * T + t) * 8 + 2 * quarter + ((lane >> 1) & 1)];
                    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    mma884(acc, a[0], a[1], activations(x0.x), activations(x0.x >> 8));
                    mma884(acc, a[2], a[3], activations(x0.y), activations(x0.y >> 8));
                    mma884(acc, a[4], a[5], activations(x0.z), activations(x0.z >> 8));
                    mma884(acc, a[6], a[7], activations(x0.w), activations(x0.w >> 8));
                    mma884(acc, a[8], a[9], activations(x1.x), activations(x1.x >> 8));
                    mma884(acc, a[10], a[11], activations(x1.y), activations(x1.y >> 8));
                    mma884(acc, a[12], a[13], activations(x1.z), activations(x1.z >> 8));
                    mma884(acc, a[14], a[15], activations(x1.w), activations(x1.w >> 8));
                    const float dc[4] = {dx.x, dx.y, dx.z, dx.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        total[t][i] = __fmaf_rn(__fmul_rn((i & 2) ? r1 : r0, dc[(i & 1) + 2 * (i >> 2)]), acc[i], total[t][i]);
                }
            }
        }
    }
    if (!mine) return;
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = total[t][i];
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
            const int c = 8 * t + mma884_c_col(lane, i);
            if constexpr (LISTED) {
                if (quarter == 0 && c == 0 && mma884_c_row(lane, i) == row % kRows) y[g] = v;
            } else if (quarter == 0 && c < cols) {
                y[(size_t) c * (size_t) ld_y + (size_t) (8 * g + mma884_c_row(lane, i))] = v;
            }
        }
}

// A block: row ids[its index] of `from` to row `at` + its index of `to`, both in the products' order.
__global__ void gather_kernel(const uint8_t* __restrict__ from, const int32_t* __restrict__ ids, uint8_t* __restrict__ to, int64_t at, int K) {
    const int64_t a = ids[blockIdx.x], b = at + blockIdx.x;
    const uint8_t* const src = from + (size_t) (a / kRows) * (size_t) group_bytes(K);
    uint8_t* const dst = to + (size_t) (b / kRows) * (size_t) group_bytes(K);
    const int i = (int) (a % kRows), j = (int) (b % kRows), tid = (int) threadIdx.x, n = (int) blockDim.x;
    for (int k = tid * 16; k < K; k += n * 16)
        *reinterpret_cast<uint4*>(dst + codes_at(j, k)) = *reinterpret_cast<const uint4*>(src + codes_at(i, k));
    for (int k = tid * 32; k < K; k += n * 32) dst[scale_at(K, j, k)] = src[scale_at(K, i, k)];
}

__global__ void gather_tp2_kernel(const uint8_t* __restrict__ h0, const uint8_t* __restrict__ h1, int64_t r0, bool striped,
                                  const int32_t* __restrict__ ids, uint8_t* __restrict__ to, int64_t at, int K) {
    const int32_t id = ids[blockIdx.x];
    if (id < 0) return;
    const bool hi = striped ? ((id >> 7) & 1) != 0 : id >= r0;
    const int64_t a = striped ? (int64_t) (((id >> 8) << 7) | (id & 127)) : hi ? (int64_t) id - r0 : (int64_t) id;
    const int64_t b = at + blockIdx.x;
    const uint8_t* const src = (hi ? h1 : h0) + (size_t) (a / kRows) * (size_t) group_bytes(K);
    uint8_t* const dst = to + (size_t) (b / kRows) * (size_t) group_bytes(K);
    const int i = (int) (a % kRows), j = (int) (b % kRows), tid = (int) threadIdx.x, n = (int) blockDim.x;
    for (int k = tid * 16; k < K; k += n * 16)
        *reinterpret_cast<uint4*>(dst + codes_at(j, k)) = *reinterpret_cast<const uint4*>(src + codes_at(i, k));
    for (int k = tid * 32; k < K; k += n * 32) dst[scale_at(K, j, k)] = src[scale_at(K, i, k)];
}

// A block: one group of 8 rows from ggml's blocks (`src`) to the products' order (`dst`), at the same bytes of each.  `top`: raised to the largest
// of their scales' bytes.
__global__ void arrange_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int K, unsigned* __restrict__ bad, unsigned* __restrict__ top) {
    constexpr int kBlock = 132;
    const int steps = K / kStep, threads = (int) blockDim.x;
    const uint8_t* const from = src + (size_t) blockIdx.x * (size_t) group_bytes(K);
    uint8_t* const to = dst + (size_t) blockIdx.x * (size_t) group_bytes(K);
    unsigned wrong = 0, most = 0;
    for (int e = (int) threadIdx.x; e < steps * 64; e += threads) {   // 16 codes
        const int lane = e & 31, row = (lane & 3) + 4 * (lane >> 4), k = (e >> 6) * kStep + ((lane >> 2) & 3) * 32 + ((e >> 5) & 1) * 16;
        const uint32_t* const c =
            reinterpret_cast<const uint32_t*>(from + ((size_t) row * steps + (size_t) (k / kStep)) * kBlock + 4 + k % kStep);
        const uint4 v = make_uint4(c[0], c[1], c[2], c[3]);
        const auto nan = [](uint32_t x) { return ((x & 0x7F7F7F7Fu) + 0x01010101u) & 0x80808080u; };   // a byte 0x7F or 0xFF
        wrong |= nan(v.x) | nan(v.y) | nan(v.z) | nan(v.w);
        *reinterpret_cast<uint4*>(to + codes_at(row, k)) = v;
    }
    for (int e = (int) threadIdx.x; e < steps * 32; e += threads) {   // a scale
        const int row = e & 7, k = (e >> 3) * 32;
        const unsigned d = from[((size_t) row * steps + (size_t) (k / kStep)) * kBlock + (k / 32) % 4], b = d == 255u ? 0u : d + 1u;
        wrong |= d == 254u;
        most = max(most, b);
        to[scale_at(K, row, k)] = (uint8_t) b;
    }
    if (wrong) *bad = 1u;
    atomicMax(top, most);
}

}  // namespace
}  // namespace basalt::kernels::mx8_v70
