// include/basalt/kernels/mx8_v70.hpp - (Lapilli, V100) MXFP8 matrices on a V100: the order its kernels read them in, the products of a
// decode window, and single rows of them.
//
// ggml's MXFP8 (type 46) is blocks of 132 bytes, 4 UE8M0 scales then 128 E4M3 codes: no code of it starts on 16 bytes, the widest load
// of a V100.  So a matrix is put in another order once, in place, as many bytes in all: by groups of 8 rows, first the group's codes, 16 of a
// row for each lane of a warp (two loads of the warp take 128 values of the 8 rows), then its scales.  What reads such a matrix on a
// V100 reads this order.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#ifdef __CUDACC__
#define MX8_V70_HD __host__ __device__
#else
#define MX8_V70_HD
#endif

namespace basalt::kernels::mx8_v70 {

constexpr int kRows = 8;     // the rows of a group
constexpr int kStep = 128;   // the values of a row that a step of a product takes

/// Whether the order takes a matrix of this shape.
MX8_V70_HD constexpr bool fits(int64_t rows, int64_t K) { return rows > 0 && rows % kRows == 0 && K > 0 && K % kStep == 0; }

/// The bytes of a group: rows / 8 of them are the matrix.
MX8_V70_HD constexpr int64_t group_bytes(int64_t K) { return 8 * K + K / 4; }

/// Where the 16 codes k .. k + 15 (k a multiple of 16) of a group's row are, from the group's first byte: 16 aligned bytes.  By step of 128
/// values, half of a 32-value block, and lane: the row's four low lanes or its four high ones (rows 4 to 7), a block of 32 values each.
MX8_V70_HD constexpr int64_t codes_at(int row, int k) {
    return (int64_t) (k >> 7) * 1024 + ((k >> 4) & 1) * 512 + ((row & 3) + 4 * ((k >> 5) & 3) + 16 * (row >> 2)) * 16;
}

/// Where the scale of a row's 32 values k .. k + 31 is, from the group's first byte: one byte, the UE8M0 code + 1, or 0 for its NaN
/// (a block of zeros).  A code's half (what the tensor cores multiply) times the float of these bits as an exponent is the code's value times
/// the block's scale.
MX8_V70_HD constexpr int64_t scale_at(int64_t K, int row, int k) { return 8 * K + (k >> 7) * 32 + ((k >> 5) & 3) * 8 + row; }

/// Puts `w`, a matrix of rows x K in ggml's blocks on the current card, in the order above, in place.  `scratch`: `bytes` of the card's memory
/// (arrange_bytes(K) or more; more is faster), free again on return.  False, the reason in `err`: the matrix is then of no use.  A NaN code
/// and a scale of 2^127 have no place in this order: no model has any.  `top`: the largest of the matrix's scales' bytes, or 1
/// (prefill::v70::DirectMatrix).
bool arrange(uint8_t* w, int64_t rows, int64_t K, void* scratch, std::size_t bytes, std::string& err, int* top = nullptr);
constexpr std::size_t arrange_bytes(int64_t K) { return (std::size_t) group_bytes(K) + 128; }

/// y[c * ld_y + r] = row r of the arranged matrix `w` . column c, for `ncols` columns of q8_1 activations (native_quantize_q8_1's rows
/// of K values).  Each 32 values' dot in FP32 on the fp16 tensor cores, times both scales, one order of sums: a column's bits are the same
/// whatever the columns beside it.
void mmvq(const uint8_t* w, const void* x_q8_1, float* y, int K, int rows, int64_t ld_y, int ncols, void* stream);

/// Listed rows of it for one column: y[i] = the bits mmvq gives row list[i], for i < *count, which is at most `cap` (all three on the card).
void mmvq_rows(const uint8_t* w, const void* x_q8_1, int K, const int* list, const int* count, int cap, float* y, void* stream);

/// Rows ids[0 .. n) (on the card) of the arranged matrix `from` to rows at .. at + n of the arranged matrix `to`, both of K values a row.
void gather_rows(const uint8_t* from, const int32_t* ids, int64_t n, uint8_t* to, int64_t at, int64_t K, void* stream);

/// TP=2 variant of gather_rows: gathers arranged rows from vocab-sharded `(h0, h1)` (with `r0` rows on rank 0,
/// contiguous halves or 128-row `striped`) into `to` starting at row `at`.
void gather_rows_tp2(const uint8_t* h0, const uint8_t* h1, int64_t r0, bool striped, const int32_t* ids, int64_t n,
                     uint8_t* to, int64_t at, int64_t K, void* stream);

/// For the parity test and its --bench: warps a block (4 or 8; 0: the product's own) and steps held in shared memory at a time (a multiple of
/// 4; 0: its own).  The bits are the same.
void force_plan(int warps, int held);

}  // namespace basalt::kernels::mx8_v70
