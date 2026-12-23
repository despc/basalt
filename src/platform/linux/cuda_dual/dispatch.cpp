// Linux CUDA 12 interposer for a separately installed Volta driver stack.
#include <cuda_runtime_api.h>
#include <cublas_v2.h>
#include <cublasLt.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <unordered_map>
#include <sys/mman.h>

namespace {
[[noreturn]] void fail(const char* item) {
    const char* error = dlerror();
    std::fprintf(stderr, "basalt dual CUDA: %s%s%s\n", item, error ? ": " : "", error ? error : "");
    std::abort();
}

void* load(const char* path) {
    void* handle = dlopen(path, RTLD_LOCAL | RTLD_NOW);
    if (!handle) fail(path);
    return handle;
}

struct Stack {
    void* runtime;
    void* blas;
    void* blas_lt;
};

const Stack& stack(int index) {
    if (index == 0) {
        static const Stack rtx{load("libcudart.so.12"), load("libcublas.so.12"), load("libcublasLt.so.12")};
        return rtx;
    }
    static const Stack volta = [] {
        load("/opt/nvidia-v100/lib/libcvda.so.1");
        auto runtime = load("/opt/nvidia-v100/lib/libcvdart.so.12");
        auto blas_lt = load("/opt/nvidia-v100/lib/libcvblasLt.so.12");
        return Stack{runtime, load("/opt/nvidia-v100/lib/libcvblas.so.12"), blas_lt};
    }();
    return volta;
}

template <class Function>
Function find(int index, const char* name) {
    const auto& libs = stack(index);
    void* library = std::strncmp(name, "cublasLt", 8) == 0 ? libs.blas_lt
                  : std::strncmp(name, "cublas", 6) == 0 ? libs.blas : libs.runtime;
    auto function = reinterpret_cast<Function>(dlsym(library, name));
    if (!function) fail(name);
    return function;
}

// Key by API, not signature: several CUDA entry points have identical types.
// Resolve each stack on first use, including when a worker switches drivers.
template <auto Api>
auto cached(int index, const char* name) {
    if (index == 0) {
        static const auto fn = find<decltype(Api)>(0, name);
        return fn;
    }
    static const auto fn = find<decltype(Api)>(1, name);
    return fn;
}

// Keep the legacy Volta-first order unless the launcher selects RTX for dense work.
// Device ordinals must round-trip on both stacks, including on new worker threads.
int first_stack() {
    static const int first = [] {
        const char* rtx = std::getenv("BASALT_RTX_FIRST");
        return rtx && std::strcmp(rtx, "1") == 0 ? 0 : 1;
    }();
    return first;
}

thread_local int current_stack = first_stack();

template <class Function>
Function active(const char* name) { return find<Function>(current_stack, name); }

struct Device {
    int stack;
    int ordinal;
};

int count(int index) {
    int total = 0;
    const auto result = find<decltype(&cudaGetDeviceCount)>(index, "cudaGetDeviceCount")(&total);
    if (result != cudaSuccess) {
        std::fprintf(stderr, "basalt dual CUDA: device count for stack %d failed (%d)\n", index, result);
        std::abort();
    }
    return total;
}

int first_count() {
    static const int total = count(first_stack());
    return total;
}

Device device(int ordinal) {
    const int boundary = first_count();
    const int first = first_stack();
    return ordinal < boundary ? Device{first, ordinal} : Device{1 - first, ordinal - boundary};
}

struct Events {
    std::mutex mutex;
    std::unordered_map<cudaEvent_t, int> owners;
};

Events& events() {
    static Events state;
    return state;
}

int event_stack(cudaEvent_t event) {
    auto& state = events();
    const std::lock_guard lock(state.mutex);
    const auto it = state.owners.find(event);
    return it == state.owners.end() ? current_stack : it->second;
}

void track_event(cudaEvent_t event) {
    auto& state = events();
    const std::lock_guard lock(state.mutex);
    state.owners.emplace(event, current_stack);
}

using HostAllocations = std::unordered_map<void*, size_t>;
struct SharedHost {
    std::mutex mutex;
    HostAllocations allocations;
};

SharedHost& shared_host() {
    static SharedHost state;
    return state;
}
}  // namespace

extern "C" {

cudaError_t cudaGetDeviceCount(int* out) {
    if (!out) return cudaErrorInvalidValue;
    *out = first_count() + count(1 - first_stack());
    return cudaSuccess;
}

cudaError_t cudaGetDevice(int* out) {
    auto result = cached<&cudaGetDevice>(current_stack, "cudaGetDevice")(out);
    if (result == cudaSuccess && current_stack != first_stack()) *out += first_count();
    return result;
}

cudaError_t cudaSetDevice(int ordinal) {
    const auto card = device(ordinal);
    auto result = cached<&cudaSetDevice>(card.stack, "cudaSetDevice")(card.ordinal);
    if (result == cudaSuccess) current_stack = card.stack;
    return result;
}

cudaError_t cudaGetDeviceProperties_v2(cudaDeviceProp* out, int ordinal) {
    const auto card = device(ordinal);
    return find<decltype(&cudaGetDeviceProperties_v2)>(card.stack, "cudaGetDeviceProperties_v2")(out, card.ordinal);
}

cudaError_t cudaDeviceGetAttribute(int* out, cudaDeviceAttr attr, int ordinal) {
    const auto card = device(ordinal);
    return find<decltype(&cudaDeviceGetAttribute)>(card.stack, "cudaDeviceGetAttribute")(out, attr, card.ordinal);
}

cudaError_t cudaDeviceGetPCIBusId(char* out, int len, int ordinal) {
    const auto card = device(ordinal);
    return find<decltype(&cudaDeviceGetPCIBusId)>(card.stack, "cudaDeviceGetPCIBusId")(out, len, card.ordinal);
}

cudaError_t cudaInitDevice(int ordinal, unsigned int device_flags, unsigned int flags) {
    const auto card = device(ordinal);
    return find<decltype(&cudaInitDevice)>(card.stack, "cudaInitDevice")(card.ordinal, device_flags, flags);
}

cudaError_t cudaDeviceCanAccessPeer(int* out, int ordinal, int peer) {
    const auto from = device(ordinal);
    const auto to = device(peer);
    if (from.stack == to.stack)
        return find<decltype(&cudaDeviceCanAccessPeer)>(from.stack, "cudaDeviceCanAccessPeer")(out, from.ordinal, to.ordinal);
    *out = 0;
    return cudaSuccess;
}

cudaError_t cudaDeviceGetP2PAttribute(int* out, cudaDeviceP2PAttr attr, int ordinal, int peer) {
    const auto from = device(ordinal);
    const auto to = device(peer);
    if (from.stack == to.stack)
        return find<decltype(&cudaDeviceGetP2PAttribute)>(from.stack, "cudaDeviceGetP2PAttribute")(out, attr, from.ordinal, to.ordinal);
    *out = 0;
    return cudaSuccess;
}

cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags) {
    const auto card = device(peer);
    if (card.stack != current_stack) return cudaErrorPeerAccessUnsupported;
    return active<decltype(&cudaDeviceEnablePeerAccess)>("cudaDeviceEnablePeerAccess")(card.ordinal, flags);
}

cudaError_t cudaDeviceDisablePeerAccess(int peer) {
    const auto card = device(peer);
    if (card.stack != current_stack) return cudaErrorPeerAccessUnsupported;
    return active<decltype(&cudaDeviceDisablePeerAccess)>("cudaDeviceDisablePeerAccess")(card.ordinal);
}

cudaError_t cudaMemcpyPeer(void* dst, int dst_device, const void* src, int src_device, size_t size) {
    const auto from = device(src_device);
    const auto to = device(dst_device);
    if (from.stack != to.stack) return cudaErrorPeerAccessUnsupported;
    return find<decltype(&cudaMemcpyPeer)>(from.stack, "cudaMemcpyPeer")(dst, to.ordinal, src, from.ordinal, size);
}

cudaError_t cudaMemcpyPeerAsync(void* dst, int dst_device, const void* src, int src_device, size_t size, cudaStream_t stream) {
    const auto from = device(src_device);
    const auto to = device(dst_device);
    if (from.stack != to.stack) return cudaErrorPeerAccessUnsupported;
    return find<decltype(&cudaMemcpyPeerAsync)>(from.stack, "cudaMemcpyPeerAsync")(dst, to.ordinal, src, from.ordinal, size, stream);
}

// The engine caches driver entry points. Allocation APIs take stack-local device ordinals:
// expose the TMA descriptor encoder always, and the VMM entry points when RTX is stack 0 (ordinal 0 = GPU 0).
static bool allowed_driver_entry(const char* name) {
    if (std::strcmp(name, "cuTensorMapEncodeTiled") == 0) return true;
    if (first_stack() != 0) return false;
    return std::strcmp(name, "cuDeviceGet") == 0 ||
           std::strcmp(name, "cuDeviceGetAttribute") == 0 ||
           std::strcmp(name, "cuMemGetAllocationGranularity") == 0 ||
           std::strcmp(name, "cuMemAddressReserve") == 0 ||
           std::strcmp(name, "cuMemAddressFree") == 0 ||
           std::strcmp(name, "cuMemCreate") == 0 ||
           std::strcmp(name, "cuMemRelease") == 0 ||
           std::strcmp(name, "cuMemMap") == 0 ||
           std::strcmp(name, "cuMemUnmap") == 0 ||
           std::strcmp(name, "cuMemSetAccess") == 0 ||
           std::strcmp(name, "cuGetErrorName") == 0;
}

cudaError_t cudaGetDriverEntryPointByVersion(const char* name, void** out, unsigned int version, unsigned long long flags,
                                            cudaDriverEntryPointQueryResult* status) {
    if (allowed_driver_entry(name)) {
        const auto fn = find<decltype(&cudaGetDriverEntryPointByVersion)>(0, "cudaGetDriverEntryPointByVersion");
        return fn(name, out, version, flags, status);
    }
    if (out) *out = nullptr;
    if (status) *status = cudaDriverEntryPointSymbolNotFound;
    return cudaErrorNotSupported;
}

cudaError_t cudaGetDriverEntryPoint(const char* name, void** out, unsigned long long flags,
                                    cudaDriverEntryPointQueryResult* status) {
    if (allowed_driver_entry(name)) {
        const auto fn = find<decltype(&cudaGetDriverEntryPoint)>(0, "cudaGetDriverEntryPoint");
        return fn(name, out, flags, status);
    }
    if (out) *out = nullptr;
    if (status) *status = cudaDriverEntryPointSymbolNotFound;
    return cudaErrorNotSupported;
}

cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    auto register_in = [&](int index) {
        return find<decltype(&cudaHostRegister)>(index, "cudaHostRegister")(ptr, size, flags);
    };
    if (!(flags & cudaHostRegisterPortable)) return register_in(current_stack);
    auto result = register_in(0);
    if (result != cudaSuccess) return result;
    result = register_in(1);
    auto unregister_from = [&](int index) {
        find<decltype(&cudaHostUnregister)>(index, "cudaHostUnregister")(ptr);
    };
    if (result != cudaSuccess) {
        unregister_from(0);
        return result;
    }
    if (flags & cudaHostRegisterMapped) {
        for (int index : {0, 1}) {
            void* alias = nullptr;
            result = find<decltype(&cudaHostGetDevicePointer)>(index, "cudaHostGetDevicePointer")(&alias, ptr, 0);
            if (result != cudaSuccess || alias != ptr) {
                unregister_from(1);
                unregister_from(0);
                return result == cudaSuccess ? cudaErrorNotSupported : result;
            }
        }
    }
    return result;
}

cudaError_t cudaHostUnregister(void* ptr) {
    auto unregister_from = [&](int index) {
        return find<decltype(&cudaHostUnregister)>(index, "cudaHostUnregister")(ptr);
    };
    const auto current = unregister_from(current_stack);
    const auto other = unregister_from(1 - current_stack);
    return current == cudaErrorHostMemoryNotRegistered ? other : current;
}

cudaError_t cudaHostAlloc(void** out, size_t size, unsigned int flags) {
    if (!(flags & cudaHostAllocPortable))
        return active<decltype(&cudaHostAlloc)>("cudaHostAlloc")(out, size, flags);
    if (!out || !size) return cudaErrorInvalidValue;
    void* memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return cudaErrorMemoryAllocation;
    const auto result = cudaHostRegister(memory, size, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (result != cudaSuccess) {
        munmap(memory, size);
        return result;
    }
    auto& host = shared_host();
    {
        std::lock_guard lock(host.mutex);
        host.allocations.emplace(memory, size);
    }
    *out = memory;
    return cudaSuccess;
}

cudaError_t cudaMallocHost(void** out, size_t size) {
    return active<decltype(&cudaMallocHost)>("cudaMallocHost")(out, size);
}

cudaError_t cudaFreeHost(void* ptr) {
    auto& host = shared_host();
    size_t size = 0;
    {
        std::lock_guard lock(host.mutex);
        auto it = host.allocations.find(ptr);
        if (it != host.allocations.end()) {
            size = it->second;
            host.allocations.erase(it);
        }
    }
    if (!size) return active<decltype(&cudaFreeHost)>("cudaFreeHost")(ptr);
    const auto result = cudaHostUnregister(ptr);
    munmap(ptr, size);
    return result;
}

struct FatBinary {
    void** runtime[2];
};

void** __cudaRegisterFatBinary(void* image) {
    using Register = void** (*)(void*);
    return reinterpret_cast<void**>(new FatBinary{{find<Register>(0, "__cudaRegisterFatBinary")(image),
                                                   find<Register>(1, "__cudaRegisterFatBinary")(image)}});
}

void __cudaRegisterFatBinaryEnd(void** handle) {
    auto& binary = *reinterpret_cast<FatBinary*>(handle);
    for (int index : {0, 1})
        find<void (*)(void**)>(index, "__cudaRegisterFatBinaryEnd")(binary.runtime[index]);
}

void __cudaUnregisterFatBinary(void** handle) {
    auto* binary = reinterpret_cast<FatBinary*>(handle);
    for (int index : {0, 1})
        find<void (*)(void**)>(index, "__cudaUnregisterFatBinary")(binary->runtime[index]);
    delete binary;
}

void __cudaRegisterFunction(void** handle, const char* host, char* device_fun, const char* name, int limits,
                            uint3* tid, uint3* bid, dim3* block, dim3* grid, int* warp) {
    auto& binary = *reinterpret_cast<FatBinary*>(handle);
    for (int index : {0, 1})
        find<decltype(&__cudaRegisterFunction)>(index, "__cudaRegisterFunction")(
            binary.runtime[index], host, device_fun, name, limits, tid, bid, block, grid, warp);
}

void __cudaRegisterVar(void** handle, char* host, char* device_addr, const char* name,
                       int ext, size_t size, int constant, int global) {
    auto& binary = *reinterpret_cast<FatBinary*>(handle);
    for (int index : {0, 1})
        find<decltype(&__cudaRegisterVar)>(index, "__cudaRegisterVar")(
            binary.runtime[index], host, device_addr, name, ext, size, constant, global);
}

unsigned int __cudaPushCallConfiguration(dim3 grid, dim3 block, size_t shared, void* stream) {
    return cached<&__cudaPushCallConfiguration>(current_stack, "__cudaPushCallConfiguration")(grid, block, shared, stream);
}

cudaError_t __cudaPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, void* stream) {
    return cached<&__cudaPopCallConfiguration>(current_stack, "__cudaPopCallConfiguration")(grid, block, shared, stream);
}

#include "forward.inc"
}  // extern "C"
