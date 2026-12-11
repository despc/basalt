// include/basalt/core/cuda_cc.hpp - the one compute capability this build's kernels are compiled for.
//
// (Lapilli) 7.0: the V100, the only card Lapilli is for (upstream Basalt's 12.0 and 12.1 are Blackwell's). The build sets
// BASALT_CUDA_CC (cmake/target_arch.cmake) from CMAKE_CUDA_ARCHITECTURES; every "is this card ours" check reads these names,
// so no file spells the number.
#pragma once

#include <string>

#ifndef BASALT_CUDA_CC
#define BASALT_CUDA_CC 70   // (Lapilli) the V100
#endif

namespace basalt::core {

inline constexpr int kCudaCC = BASALT_CUDA_CC;          ///< 70 (Lapilli: the V100)
inline constexpr int kCudaCCMajor = kCudaCC / 10;
inline constexpr int kCudaCCMinor = kCudaCC % 10;

/// Whether a card of compute capability major.minor runs this build's main kernels.
inline constexpr bool cuda_cc_is_ours(int major, int minor) {
#ifdef BASALT_MIXED_CUDA
    if (major == 12 && minor == 0) return true;
#endif
    return major == kCudaCCMajor && minor == kCudaCCMinor;
}

/// "sm_70", for messages.
inline std::string cuda_cc_name() {
#ifdef BASALT_MIXED_CUDA
    return "sm_70 or sm_120";
#else
    return "sm_" + std::to_string(kCudaCC);
#endif
}
/// "7.0", for messages.
inline std::string cuda_cc_dotted() {
#ifdef BASALT_MIXED_CUDA
    return "7.0 or 12.0";
#else
    return std::to_string(kCudaCCMajor) + "." + std::to_string(kCudaCCMinor);
#endif
}

}  // namespace basalt::core
