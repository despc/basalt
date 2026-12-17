# cmake/target_arch.cmake - the two things a build is for: a CPU architecture and one GPU compute capability.
# Included right after project() by the root project and by the standalone tools/vision configuration.
#
#   BASALT_ARM64    ON when the target is Arm64: the CPU kernels are NEON. OFF on x86-64 (AVX2 / AVX-512).
#   BASALT_CUDA_CC  70 for a Volta build. BASALT_MIXED_CUDA additionally compiles sm_120 kernels on Linux.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(ARM64|arm64|aarch64)$" OR "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" MATCHES "^ARM64")
  set(BASALT_ARM64 ON)
else()
  set(BASALT_ARM64 OFF)
endif()

# _basalt_cuda_arch_default is set before project() when the caller named no architecture; compiler detection then
# fills in the default of nvcc itself, which is replaced here.
if(_basalt_cuda_arch_default)
  set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "CUDA architectures" FORCE)   # (Lapilli) the V100, on x86-64 and Arm64 alike
endif()

set(BASALT_CUDA_CC 70)
if(BASALT_MIXED_CUDA)
  if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^70(-real|-virtual)?;120(-real|-virtual)?$")
    message(FATAL_ERROR "BASALT_MIXED_CUDA requires Linux and CUDA architectures 70;120 (real or virtual)")
  endif()
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR "BASALT_MIXED_CUDA requires CUDA 12.8 or 12.9")
  endif()
  add_compile_definitions(BASALT_MIXED_CUDA=1)
elseif(NOT CMAKE_CUDA_ARCHITECTURES MATCHES "^70(-real|-virtual)?$")
  message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES must target sm_70 or use BASALT_MIXED_CUDA")
endif()
# the architecture of the targets that use the FP4 / block-scaled tensor-core instructions. (Lapilli) The V100 never launches
# them (the engine refuses any other card): CUDA 12.6 and 12.7 do not know sm_120a, so they build for sm_70 there (their
# Blackwell instructions sit behind __CUDA_ARCH__ guards); CUDA 12.8 and 12.9 build them for sm_120a, as Lapilli did before
if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
  set(BASALT_CUDA_ARCH_A "70")
else()
  if(BASALT_MIXED_CUDA)
    set(BASALT_CUDA_ARCH_A "70-real;120a-real")
  else()
    set(BASALT_CUDA_ARCH_A "120a-real")
  endif()
endif()
add_compile_definitions(BASALT_CUDA_CC=${BASALT_CUDA_CC})
if(BASALT_ARM64)
  include(${CMAKE_CURRENT_LIST_DIR}/arm64.cmake)
  basalt_arm64_global_flags()
  message(STATUS "basalt: Arm64, NEON CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
else()
  message(STATUS "basalt: x86-64, AVX2 / AVX-512 CPU kernels; CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
endif()
