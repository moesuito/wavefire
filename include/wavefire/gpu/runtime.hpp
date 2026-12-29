// include/wavefire/gpu/runtime.hpp - thin GPU runtime HAL (CUDA pass-through / AMD HIP mapping).
//
// On CUDA builds (!defined(WAVEFIRE_BACKEND_HIP)), this header is a zero-overhead pass-through to
// <cuda_runtime.h> (and optionally <cublas_v2.h> / <cublasLt.h> when WAVEFIRE_GPU_INCLUDE_BLAS is defined).
//
// On HIP builds (defined(WAVEFIRE_BACKEND_HIP)), it includes <hip/hip_runtime.h> and provides inline /
// alias mappings for the CUDA runtime types, constants, and functions used across Wavefire's host and
// portable device code.
#ifndef WAVEFIRE_GPU_RUNTIME_HPP
#define WAVEFIRE_GPU_RUNTIME_HPP


#include <hip/hip_runtime.h>
#if defined(__GNUC__) && !defined(__HIPCC__)
// HIP's host_defines.h defines __noinline__ and __forceinline__ for non-clang host
// compilers, which breaks GCC 16 libstdc++ attributes such as [[__gnu__::__noinline__]].
#undef __noinline__
#undef __forceinline__
#endif
#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#endif


#include "wavefire/gpu/host_alias.hpp"

#define CUDART_VERSION 12000
#ifndef CUDART_CB
#define CUDART_CB
#endif
#ifndef __grid_constant__
#define __grid_constant__
#endif

#include <cstddef>
#include <cstdint>

namespace wavefire::gpu {
inline constexpr bool kIsHip = true;
inline constexpr bool kIsCuda = false;
inline constexpr const char* kBackendName = "HIP";
}  // namespace wavefire::gpu

// ---- Core runtime types -------------------------------------------------------------------------
using cudaError_t             = hipError_t;
using cudaStream_t            = hipStream_t;
using cudaEvent_t             = hipEvent_t;
using cudaGraph_t             = hipGraph_t;
using cudaGraphExec_t         = hipGraphExec_t;
using cudaGraphNode_t         = hipGraphNode_t;
using cudaDeviceProp          = hipDeviceProp_t;
using cudaFuncAttributes      = hipFuncAttributes;
using cudaMemcpyKind          = hipMemcpyKind;
using cudaPointerAttributes   = hipPointerAttribute_t;
using cudaStreamCaptureMode   = hipStreamCaptureMode;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaDeviceAttr          = hipDeviceAttribute_t;

// ---- Error codes --------------------------------------------------------------------------------
inline constexpr cudaError_t cudaSuccess                       = hipSuccess;
inline constexpr cudaError_t cudaErrorMemoryAllocation         = hipErrorOutOfMemory;
inline constexpr cudaError_t cudaErrorInvalidValue             = hipErrorInvalidValue;
inline constexpr cudaError_t cudaErrorInvalidDevice            = hipErrorInvalidDevice;
inline constexpr cudaError_t cudaErrorNoDevice                 = hipErrorNoDevice;
inline constexpr cudaError_t cudaErrorUnknown                  = hipErrorUnknown;
inline constexpr cudaError_t cudaErrorNotReady                 = hipErrorNotReady;
inline constexpr cudaError_t cudaErrorPeerAccessAlreadyEnabled = hipErrorPeerAccessAlreadyEnabled;
inline constexpr cudaError_t cudaErrorNotSupported             = hipErrorNotSupported;
inline constexpr cudaError_t cudaErrorStreamCaptureUnsupported = hipErrorStreamCaptureUnsupported;
inline constexpr cudaError_t cudaErrorStreamCaptureInvalidated = hipErrorStreamCaptureInvalidated;
inline constexpr cudaError_t cudaErrorLaunchFailure            = hipErrorLaunchFailure;

// ---- Memcpy kinds -------------------------------------------------------------------------------
inline constexpr cudaMemcpyKind cudaMemcpyHostToHost     = hipMemcpyHostToHost;
inline constexpr cudaMemcpyKind cudaMemcpyHostToDevice   = hipMemcpyHostToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToHost   = hipMemcpyDeviceToHost;
inline constexpr cudaMemcpyKind cudaMemcpyDeviceToDevice = hipMemcpyDeviceToDevice;
inline constexpr cudaMemcpyKind cudaMemcpyDefault        = hipMemcpyDefault;

// ---- Memory / pointer types ---------------------------------------------------------------------
inline constexpr hipMemoryType cudaMemoryTypeUnregistered = hipMemoryTypeUnregistered;
inline constexpr hipMemoryType cudaMemoryTypeHost         = hipMemoryTypeHost;
inline constexpr hipMemoryType cudaMemoryTypeDevice       = hipMemoryTypeDevice;
inline constexpr hipMemoryType cudaMemoryTypeManaged      = hipMemoryTypeManaged;

// ---- Flags & attributes -------------------------------------------------------------------------
inline constexpr unsigned int cudaStreamDefault        = hipStreamDefault;
inline constexpr unsigned int cudaStreamNonBlocking    = hipStreamNonBlocking;
inline constexpr unsigned int cudaEventDefault         = hipEventDefault;
inline constexpr unsigned int cudaEventBlockingSync    = hipEventBlockingSync;
inline constexpr unsigned int cudaEventDisableTiming   = hipEventDisableTiming;
#ifdef hipEventWaitExternal
inline constexpr unsigned int cudaEventWaitExternal    = hipEventWaitExternal;
#else
inline constexpr unsigned int cudaEventWaitExternal    = 0u;
#endif
#ifdef hipEventRecordExternal
inline constexpr unsigned int cudaEventRecordExternal  = hipEventRecordExternal;
#else
inline constexpr unsigned int cudaEventRecordExternal  = 0u;
#endif

inline constexpr unsigned int cudaHostAllocDefault     = hipHostMallocDefault;
inline constexpr unsigned int cudaHostAllocPortable    = hipHostMallocPortable;
inline constexpr unsigned int cudaHostAllocMapped      = hipHostMallocMapped;

inline constexpr unsigned int cudaHostRegisterDefault  = hipHostRegisterDefault;
inline constexpr unsigned int cudaHostRegisterPortable = hipHostRegisterPortable;
inline constexpr unsigned int cudaHostRegisterMapped   = hipHostRegisterMapped;

inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeGlobal      = hipStreamCaptureModeGlobal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeThreadLocal = hipStreamCaptureModeThreadLocal;
inline constexpr cudaStreamCaptureMode cudaStreamCaptureModeRelaxed     = hipStreamCaptureModeRelaxed;

inline constexpr cudaDeviceAttr cudaDevAttrMultiProcessorCount    = hipDeviceAttributeMultiprocessorCount;
inline constexpr cudaDeviceAttr cudaDevAttrIntegrated             = hipDeviceAttributeIntegrated;
inline constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMajor = hipDeviceAttributeComputeCapabilityMajor;
inline constexpr cudaDeviceAttr cudaDevAttrComputeCapabilityMinor = hipDeviceAttributeComputeCapabilityMinor;
inline constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlock      = hipDeviceAttributeMaxSharedMemoryPerBlock;
inline constexpr cudaDeviceAttr cudaDevAttrMaxSharedMemoryPerBlockOptin = hipDeviceAttributeMaxSharedMemoryPerBlock;
inline constexpr cudaDeviceAttr cudaDevAttrWarpSize                     = hipDeviceAttributeWarpSize;
inline constexpr cudaDeviceAttr cudaDevAttrClockRate                    = hipDeviceAttributeClockRate;
inline constexpr cudaDeviceAttr cudaDevAttrMemoryClockRate              = hipDeviceAttributeMemoryClockRate;
inline constexpr cudaDeviceAttr cudaDevAttrGlobalMemoryBusWidth         = hipDeviceAttributeMemoryBusWidth;
inline constexpr cudaDeviceAttr cudaDevAttrL2CacheSize                  = hipDeviceAttributeL2CacheSize;
inline constexpr cudaDeviceAttr cudaDevAttrCooperativeLaunch            = hipDeviceAttributeCooperativeLaunch;

using cudaFuncAttribute = hipFuncAttribute;
inline constexpr cudaFuncAttribute cudaFuncAttributeMaxDynamicSharedMemorySize =
    hipFuncAttributeMaxDynamicSharedMemorySize;
inline constexpr cudaFuncAttribute cudaFuncAttributePreferredSharedMemoryCarveout =
    hipFuncAttributePreferredSharedMemoryCarveout;
inline constexpr int cudaSharedmemCarveoutMaxShared = 100;

inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusNone        = hipStreamCaptureStatusNone;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusActive      = hipStreamCaptureStatusActive;
inline constexpr cudaStreamCaptureStatus cudaStreamCaptureStatusInvalidated = hipStreamCaptureStatusInvalidated;

// ---- Error handling -----------------------------------------------------------------------------
inline const char* cudaGetErrorString(cudaError_t e) { return hipGetErrorString(e); }
inline cudaError_t cudaGetLastError()                { return hipGetLastError(); }
inline cudaError_t cudaPeekAtLastError()             { return hipPeekAtLastError(); }

// ---- Device management --------------------------------------------------------------------------
inline cudaError_t cudaGetDeviceCount(int* count) { return hipGetDeviceCount(count); }
inline cudaError_t cudaGetDevice(int* device)     { return hipGetDevice(device); }
inline cudaError_t cudaSetDevice(int device)      { return hipSetDevice(device); }
inline cudaError_t cudaDeviceSynchronize()        { return hipDeviceSynchronize(); }
inline cudaError_t cudaDriverGetVersion(int* v)   { return hipDriverGetVersion(v); }
inline cudaError_t cudaRuntimeGetVersion(int* v)  { return hipRuntimeGetVersion(v); }

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int device) {
    return hipGetDeviceProperties(prop, device);
}
inline cudaError_t cudaDeviceGetAttribute(int* value, cudaDeviceAttr attr, int device) {
    return hipDeviceGetAttribute(value, attr, device);
}
inline cudaError_t cudaDeviceGetPCIBusId(char* pciBusId, int len, int device) {
    return hipDeviceGetPCIBusId(pciBusId, len, device);
}
inline cudaError_t cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice) {
    return hipDeviceCanAccessPeer(canAccessPeer, device, peerDevice);
}
inline cudaError_t cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags) {
    return hipDeviceEnablePeerAccess(peerDevice, flags);
}
inline cudaError_t cudaDeviceGetStreamPriorityRange(int* leastPriority, int* greatestPriority) {
    return hipDeviceGetStreamPriorityRange(leastPriority, greatestPriority);
}
inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/ = 0, unsigned int /*flags*/ = 0) {
    int count = 0;
    const cudaError_t e = hipGetDeviceCount(&count);
    if (e != hipSuccess) return e;
    if (device < 0 || device >= count) return hipErrorInvalidDevice;
    return hipInit(0);
}

// ---- Memory management --------------------------------------------------------------------------
inline cudaError_t cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes) {
    return hipMemGetInfo(free_bytes, total_bytes);
}
inline cudaError_t cudaMalloc(void** devPtr, size_t size) {
    return hipMalloc(devPtr, size);
}
template <typename T>
inline cudaError_t cudaMalloc(T** devPtr, size_t size) {
    return hipMalloc(reinterpret_cast<void**>(devPtr), size);
}
inline cudaError_t cudaFree(void* devPtr) {
    return hipFree(devPtr);
}
inline cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
    return hipHostMalloc(pHost, size, flags);
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** pHost, size_t size, unsigned int flags) {
    return hipHostMalloc(reinterpret_cast<void**>(pHost), size, flags);
}
inline cudaError_t cudaMallocHost(void** ptr, size_t size) {
    return hipHostMalloc(ptr, size, hipHostMallocDefault);
}
template <typename T>
inline cudaError_t cudaMallocHost(T** ptr, size_t size) {
    return hipHostMalloc(reinterpret_cast<void**>(ptr), size, hipHostMallocDefault);
}
inline cudaError_t cudaFreeHost(void* ptr) {
    return hipHostFree(ptr);
}
inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
    const hipError_t e = hipHostRegister(ptr, size, flags);
#if WAVEFIRE_PLATFORM_WINDOWS
    if (e == hipSuccess) wavefire::gpu::HostAlias::get().added(ptr, size);
#endif
    return e;
}
inline cudaError_t cudaHostUnregister(void* ptr) {
    const hipError_t e = hipHostUnregister(ptr);
#if WAVEFIRE_PLATFORM_WINDOWS
    if (e == hipSuccess) wavefire::gpu::HostAlias::get().removed(ptr);
#endif
    return e;
}
inline cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
    return hipHostGetDevicePointer(pDevice, pHost, flags);
}
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** pDevice, void* pHost, unsigned int flags) {
    return hipHostGetDevicePointer(reinterpret_cast<void**>(pDevice), pHost, flags);
}
inline cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr) {
    return hipPointerGetAttributes(attributes, ptr);
}

// ---- Memory transfers & memset ------------------------------------------------------------------
#if WAVEFIRE_PLATFORM_WINDOWS
// Host memory whose address HIP mistakes for registered RAM (gpu/host_alias.hpp) is copied via a pinned buffer.
inline bool host_alias_reroute(const void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
    return count > 0 && (kind == hipMemcpyHostToDevice || kind == hipMemcpyDeviceToHost) &&
           wavefire::gpu::HostAlias::get().reroute(kind == hipMemcpyHostToDevice ? src : dst, count);
}
#endif
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind) {
#if WAVEFIRE_PLATFORM_WINDOWS
    if (host_alias_reroute(dst, src, count, kind)) {
        return wavefire::gpu::HostAlias::get().copy(dst, src, count, kind, nullptr);
    }
#endif
    return hipMemcpy(dst, src, count, kind);
}
inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count, cudaMemcpyKind kind,
                                   cudaStream_t stream = nullptr) {
#if WAVEFIRE_PLATFORM_WINDOWS
    if (host_alias_reroute(dst, src, count, kind)) {
        return wavefire::gpu::HostAlias::get().copy(dst, src, count, kind, stream);
    }
#endif
    return hipMemcpyAsync(dst, src, count, kind, stream);
}
inline cudaError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch,
                                size_t width, size_t height, cudaMemcpyKind kind) {
    return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}
inline cudaError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch,
                                     size_t width, size_t height, cudaMemcpyKind kind,
                                     cudaStream_t stream = nullptr) {
    return hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream);
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                                       size_t count, cudaStream_t stream = nullptr) {
    return hipMemcpyPeerAsync(dst, dstDevice, src, srcDevice, count, stream);
}
inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
    return hipMemset(devPtr, value, count);
}
inline cudaError_t cudaMemsetAsync(void* devPtr, int value, size_t count, cudaStream_t stream = nullptr) {
    return hipMemsetAsync(devPtr, value, count, stream);
}

// ---- Streams ------------------------------------------------------------------------------------
inline cudaError_t cudaStreamCreate(cudaStream_t* pStream) {
    return hipStreamCreate(pStream);
}
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* pStream, unsigned int flags) {
    return hipStreamCreateWithFlags(pStream, flags);
}
inline cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int priority) {
    // Avoid high-priority HSA queues (priority < 0) on HIP: on RDNA3 / ROCm 7.1,
    // creating a high-priority queue alongside normal compute queues leaves GFX
    // stuck at 100% utilization and max clock while idle.
    if (priority < 0) return hipStreamCreateWithFlags(pStream, flags);
    return hipStreamCreateWithPriority(pStream, flags, priority);
}
inline cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    return hipStreamDestroy(stream);
}
inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    return hipStreamSynchronize(stream);
}
inline cudaError_t cudaStreamQuery(cudaStream_t stream) {
    return hipStreamQuery(stream);
}
inline cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags = 0) {
    return hipStreamWaitEvent(stream, event, flags);
}

// ---- Events -------------------------------------------------------------------------------------
inline cudaError_t cudaEventCreate(cudaEvent_t* event) {
    return hipEventCreate(event);
}
inline cudaError_t cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags) {
    return hipEventCreateWithFlags(event, flags);
}
inline cudaError_t cudaEventDestroy(cudaEvent_t event) {
    return hipEventDestroy(event);
}
inline cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = nullptr) {
    return hipEventRecord(event, stream);
}
inline cudaError_t cudaEventRecordWithFlags(cudaEvent_t event, cudaStream_t stream = nullptr, unsigned int flags = 0) {
    return hipEventRecordWithFlags(event, stream, flags);
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    return hipEventSynchronize(event);
}
inline cudaError_t cudaEventQuery(cudaEvent_t event) {
    return hipEventQuery(event);
}
inline cudaError_t cudaEventElapsedTime(float* ms, cudaEvent_t start, cudaEvent_t end) {
    return hipEventElapsedTime(ms, start, end);
}

// ---- Graphs -------------------------------------------------------------------------------------
inline cudaError_t cudaStreamBeginCapture(cudaStream_t stream, cudaStreamCaptureMode mode) {
    return hipStreamBeginCapture(stream, mode);
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* pGraph) {
    return hipStreamEndCapture(stream, pGraph);
}
inline cudaError_t cudaStreamIsCapturing(cudaStream_t stream, cudaStreamCaptureStatus* pCaptureStatus) {
    return hipStreamIsCapturing(stream, pCaptureStatus);
}
inline cudaError_t cudaGraphGetNodes(cudaGraph_t graph, cudaGraphNode_t* nodes, size_t* numNodes) {
    return hipGraphGetNodes(graph, nodes, numNodes);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                        cudaGraphNode_t* pErrorNode, char* pLogBuffer, size_t bufferSize) {
    return hipGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* pGraphExec, cudaGraph_t graph,
                                        unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(pGraphExec, graph, flags);
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t graphExec, cudaStream_t stream) {
    return hipGraphLaunch(graphExec, stream);
}
inline cudaError_t cudaGraphExecDestroy(cudaGraphExec_t graphExec) {
    return hipGraphExecDestroy(graphExec);
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    return hipGraphDestroy(graph);
}

// ---- Kernel function attributes -----------------------------------------------------------------
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, const void* func) {
    return hipFuncGetAttributes(attr, func);
}
template <typename T>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, T* func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}
inline cudaError_t cudaFuncSetAttribute(const void* func, cudaFuncAttribute attr, int value) {
    return hipFuncSetAttribute(func, attr, value);
}
template <typename T>
inline cudaError_t cudaFuncSetAttribute(T* func, cudaFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename T>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, T* func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(numBlocks, reinterpret_cast<const void*>(func), blockSize,
                                                        dynamicSMemSize);
}
using cudaHostFn_t = hipHostFn_t;
inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
    return hipLaunchHostFunc(stream, fn, userData);
}

#if defined(__HIPCC__)
// ---- Device FP16 / BF16 / FP8 & cache-streaming load aliases ------------------------------------
using __nv_bfloat16       = __hip_bfloat16;
using __nv_bfloat162      = __hip_bfloat162;
using __nv_fp8_e4m3       = __hip_fp8_e4m3;
using __nv_fp8x2_e4m3     = __hip_fp8x2_e4m3;
using __nv_fp8x4_e4m3     = __hip_fp8x4_e4m3;
using __nv_fp8_storage_t   = __hip_fp8_storage_t;
using __nv_fp8x2_storage_t = __hip_fp8x2_storage_t;
using __nv_fp8x4_storage_t = __hip_fp8x4_storage_t;

inline constexpr __hip_fp8_interpretation_t __NV_E4M3      = __HIP_E4M3;
inline constexpr __hip_saturation_t         __NV_SATFINITE = __HIP_SATFINITE;

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __hip_saturation_t sat,
                                                                             __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float_to_fp8(x, sat, interp);
}
__host__ __device__ __forceinline__ __nv_fp8x2_storage_t __nv_cvt_float2_to_fp8x2(float2 x, __hip_saturation_t sat,
                                                                                  __hip_fp8_interpretation_t interp) {
    return __hip_cvt_float2_to_fp8x2(x, sat, interp);
}
__host__ __device__ __forceinline__ __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t x,
                                                                       __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8_to_halfraw(x, interp);
}
__host__ __device__ __forceinline__ __half2_raw __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t x,
                                                                           __hip_fp8_interpretation_t interp) {
    return __hip_cvt_fp8x2_to_halfraw2(x, interp);
}


template <typename T>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ T __ldcg(const T* ptr) {
    return *ptr;
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    uint32_t out = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int sa = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(a) >> (i * 8)) & 0xFFu));
        int sb = static_cast<int>(static_cast<int8_t>((static_cast<uint32_t>(b) >> (i * 8)) & 0xFFu));
        int d = sa - sb;
        if (d > 127) d = 127;
        else if (d < -128) d = -128;
        out |= (static_cast<uint32_t>(static_cast<uint8_t>(d)) << (i * 8));
    }
    return static_cast<int>(out);
}

__device__ __host__ inline __nv_bfloat16 __float2bfloat16_rn(float a) {
    return __float2bfloat16(a);
}

__device__ __host__ inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) {
    return __halves2bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}

__device__ __forceinline__ void __trap() {
    __builtin_trap();
}

__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (((a >> (i * 8)) & 0xffu) != ((b >> (i * 8)) & 0xffu)) r |= (0xffu << (i * 8));
    }
    return r;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    unsigned int r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int d = (((a >> (i * 8)) & 0xffu) - ((b >> (i * 8)) & 0xffu)) & 0xffu;
        r |= (d << (i * 8));
    }
    return r;
}

// ROCm HIP's *_sync warp primitives require a 64-bit mask (uint64_t), whereas CUDA code passes 32-bit 0xFFFFFFFFu.
// Promote any integer mask to uint64_t so all Wave32 kernels work unchanged.
namespace wavefire_hip_warp {
template <typename T>
__device__ __forceinline__ T shfl_sync(uint64_t mask, T var, int srcLane, int width = 32) {
    return ::__shfl_sync(mask, var, srcLane, width);
}
template <typename T>
__device__ __forceinline__ T shfl_down_sync(uint64_t mask, T var, unsigned int delta, int width = 32) {
    return ::__shfl_down_sync(mask, var, delta, width);
}
template <typename T>
__device__ __forceinline__ T shfl_up_sync(uint64_t mask, T var, unsigned int delta, int width = 32) {
    return ::__shfl_up_sync(mask, var, delta, width);
}
__device__ __forceinline__ uint32_t dpp_xor32(uint32_t bits, int laneMask) {
    const int x = static_cast<int>(bits);
    int r;
    if (laneMask == 1)       r = __builtin_amdgcn_update_dpp(x, x, 0xb1, 0xf, 0xf, true);
    else if (laneMask == 2)  r = __builtin_amdgcn_update_dpp(x, x, 0x4e, 0xf, 0xf, true);
    else if (laneMask == 4)  r = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xf, 0xf, true);
    else if (laneMask == 8)  r = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xf, 0xf, true);
    else {
        r = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, true);
        // Where the result is used only under a condition that differs between lanes, the compiler (HIP SDK 7.2) moves this
        // instruction into that branch, and a lane whose partner is outside it reads 0.  It never moves an asm into a branch,
        // so the result stays ready here.  It leaves the other shuffles (dpp, ds_bpermute) where they are written.
        asm("" : "+v"(r));
    }
    return static_cast<uint32_t>(r);
}
template <typename T>
__device__ __forceinline__ T shfl_xor_sync(uint64_t mask, T var, int laneMask, int width = 32) {
    if (warpSize == 32 && __builtin_constant_p(laneMask) && __builtin_constant_p(width) &&
        (width == 32 || width == 16 || width == 8 || width == 4 || width == 2) &&
        laneMask > 0 && laneMask < width &&
        (laneMask == 1 || laneMask == 2 || laneMask == 4 || laneMask == 8 || laneMask == 16)) {
        if constexpr (sizeof(T) == 4 && __is_trivially_copyable(T)) {
            uint32_t bits;
            __builtin_memcpy(&bits, &var, 4);
            bits = dpp_xor32(bits, laneMask);
            T out;
            __builtin_memcpy(&out, &bits, 4);
            return out;
        }
    }
    return ::__shfl_xor_sync(mask, var, laneMask, width);
}
__device__ __forceinline__ uint64_t ballot_sync(uint64_t mask, int predicate) {
    return ::__ballot_sync(mask, predicate);
}
__device__ __forceinline__ int any_sync(uint64_t mask, int predicate) {
    return ::__any_sync(mask, predicate);
}
__device__ __forceinline__ int all_sync(uint64_t mask, int predicate) {
    return ::__all_sync(mask, predicate);
}
template <typename T>
__device__ __forceinline__ uint64_t match_any_sync(uint64_t mask, T value) {
    return ::__match_any_sync(mask, value);
}
template <typename T>
__device__ __forceinline__ T reduce_add_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value += shfl_xor_sync(mask, value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_max_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const T other = shfl_xor_sync(mask, value, off, 32);
        value = other > value ? other : value;
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_min_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const T other = shfl_xor_sync(mask, value, off, 32);
        value = other < value ? other : value;
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_and_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value &= shfl_xor_sync(mask, value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_or_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value |= shfl_xor_sync(mask, value, off, 32);
    }
    return value;
}
template <typename T>
__device__ __forceinline__ T reduce_xor_sync(uint64_t mask, T value) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        value ^= shfl_xor_sync(mask, value, off, 32);
    }
    return value;
}
__device__ __forceinline__ void syncwarp(uint64_t = 0xFFFFFFFFull) {
    __builtin_amdgcn_wave_barrier();
}
// ROCm's __byte_perm lowers a runtime selector to a local byte[8] array promoted to 16 KiB LDS
// (ds_store_b64 + 8x ds_load_u8 per call). Expand the 4x3-bit PTX prmt selector into v_perm_b32's
// 4x8-bit byte selector so both constant and dynamic selectors emit native v_perm_b32 with 0 LDS.
__device__ __forceinline__ uint32_t byte_perm(uint32_t x, uint32_t y, uint32_t s) {
    const uint32_t sel = (s & 0x0007u)
                       | ((s & 0x0070u) << 4)
                       | ((s & 0x0700u) << 8)
                       | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}
}  // namespace wavefire_hip_warp

#undef __byte_perm
#define __byte_perm(x, y, s)        wavefire_hip_warp::byte_perm(static_cast<uint32_t>(x), static_cast<uint32_t>(y), static_cast<uint32_t>(s))

#define __shfl_sync(mask, ...)      wavefire_hip_warp::shfl_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_down_sync(mask, ...) wavefire_hip_warp::shfl_down_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_up_sync(mask, ...)   wavefire_hip_warp::shfl_up_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_xor_sync(mask, ...)  wavefire_hip_warp::shfl_xor_sync(static_cast<uint64_t>(mask), __VA_ARGS__)
#define __shfl_xor(var, ...)        wavefire_hip_warp::shfl_xor_sync(0xFFFFFFFFull, var, __VA_ARGS__)
#define __ballot_sync(mask, pred)   wavefire_hip_warp::ballot_sync(static_cast<uint64_t>(mask), (pred))
#define __any_sync(mask, pred)      wavefire_hip_warp::any_sync(static_cast<uint64_t>(mask), (pred))
#define __all_sync(mask, pred)      wavefire_hip_warp::all_sync(static_cast<uint64_t>(mask), (pred))
#define __match_any_sync(mask, val) wavefire_hip_warp::match_any_sync(static_cast<uint64_t>(mask), (val))
#define __reduce_add_sync(mask, v)  wavefire_hip_warp::reduce_add_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_max_sync(mask, v)  wavefire_hip_warp::reduce_max_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_min_sync(mask, v)  wavefire_hip_warp::reduce_min_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_and_sync(mask, v)  wavefire_hip_warp::reduce_and_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_or_sync(mask, v)   wavefire_hip_warp::reduce_or_sync(static_cast<uint64_t>(mask), (v))
#define __reduce_xor_sync(mask, v)  wavefire_hip_warp::reduce_xor_sync(static_cast<uint64_t>(mask), (v))
#define __syncwarp(...)             wavefire_hip_warp::syncwarp(__VA_ARGS__)


__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}
__device__ __forceinline__ uint32_t __dp4a(uint32_t a, uint32_t b, uint32_t c) {
    return static_cast<uint32_t>(__builtin_amdgcn_sudot4(false, static_cast<int>(a), false, static_cast<int>(b), static_cast<int>(c), false));
}
__device__ __forceinline__ __half2 __hmax2(__half2 a, __half2 b) {
    return __halves2half2(__hmax(__low2half(a), __low2half(b)), __hmax(__high2half(a), __high2half(b)));
}
__device__ __forceinline__ __half2 __hmin2(__half2 a, __half2 b) {
    return __halves2half2(__hmin(__low2half(a), __low2half(b)), __hmin(__high2half(a), __high2half(b)));
}
__device__ __forceinline__ void __nanosleep(unsigned int ns) {
    (void) ns;
    __builtin_amdgcn_s_sleep(1);
}
template <typename T>
__device__ __forceinline__ T __ldcv(const T* ptr) {
    return *ptr;
}
template <typename T>
__device__ __forceinline__ void __stcs(T* ptr, T val) {
    *ptr = val;
}
__device__ __forceinline__ float __fmaf_ru(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__device__ __forceinline__ float __fsub_rd(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float __fadd_ru(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ double __dmul_ru(double a, double b) { return __dmul_rn(a, b); }
__device__ __forceinline__ double __dadd_ru(double a, double b) { return __dadd_rn(a, b); }
__device__ __forceinline__ double __dsqrt_ru(double a) { return __dsqrt_rn(a); }
__device__ __forceinline__ int __vadd4(int a, int b) {
    const unsigned int ua = static_cast<unsigned int>(a);
    const unsigned int ub = static_cast<unsigned int>(b);
    const unsigned int b0 = ((ua & 0xFFu) + (ub & 0xFFu)) & 0xFFu;
    const unsigned int b1 = (((ua >> 8) & 0xFFu) + ((ub >> 8) & 0xFFu)) & 0xFFu;
    const unsigned int b2 = (((ua >> 16) & 0xFFu) + ((ub >> 16) & 0xFFu)) & 0xFFu;
    const unsigned int b3 = (((ua >> 24) & 0xFFu) + ((ub >> 24) & 0xFFu)) & 0xFFu;
    return static_cast<int>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
}
__device__ __forceinline__ unsigned int __vabs4(unsigned int a) {
    auto abs8 = [](unsigned int x) -> unsigned int {
        const int s = static_cast<int>(static_cast<signed char>(x & 0xFFu));
        return static_cast<unsigned int>(s < 0 ? -s : s) & 0xFFu;
    };
    return abs8(a) | (abs8(a >> 8) << 8) | (abs8(a >> 16) << 16) | (abs8(a >> 24) << 24);
}
__device__ __forceinline__ int __vabs4(int a) {
    return static_cast<int>(__vabs4(static_cast<unsigned int>(a)));
}
#endif  // __HIPCC__

#ifndef cudaLaunchKernel
#define cudaLaunchKernel hipLaunchKernel
#endif
#ifndef cudaLaunchCooperativeKernel
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#endif
#ifndef cudaLaunchConfig_t
#define cudaLaunchConfig_t hipLaunchConfig_t
#endif
#ifndef cudaLaunchAttribute
#define cudaLaunchAttribute hipLaunchAttribute
#endif
#ifndef cudaLaunchAttributeCooperative
#define cudaLaunchAttributeCooperative hipLaunchAttributeCooperative
#endif
#ifndef cudaLaunchAttributeClusterDimension
#define cudaLaunchAttributeClusterDimension hipLaunchAttributeClusterDimension
#endif
#ifndef cudaLaunchKernelEx
#define cudaLaunchKernelEx hipLaunchKernelEx
#endif
#ifndef cudaThreadExchangeStreamCaptureMode
#define cudaThreadExchangeStreamCaptureMode hipThreadExchangeStreamCaptureMode
#endif
#ifndef cudaMemset2DAsync
#define cudaMemset2DAsync hipMemset2DAsync
#endif
#ifndef cudaMemcpyPeer
#define cudaMemcpyPeer hipMemcpyPeer
#endif
#ifndef cudaGraphInstantiateFlagUseNodePriority
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority
#endif
#ifndef cudaGraphInstantiateWithFlags
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#endif
#ifndef cudaGraphUpload
#define cudaGraphUpload hipGraphUpload
#endif
#ifndef cudaGraphCreate
#define cudaGraphCreate hipGraphCreate
#endif
#ifndef cudaGraphAddChildGraphNode
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#endif
#ifndef cudaDevAttrAsyncEngineCount
#define cudaDevAttrAsyncEngineCount hipDeviceAttributeConcurrentKernels
#endif
#ifndef cudaDevAttrConcurrentKernels
#define cudaDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#endif
#ifndef cudaDeviceScheduleSpin
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#endif
#ifndef cudaDeviceMapHost
#define cudaDeviceMapHost hipDeviceMapHost
#endif
#ifndef cudaStreamLegacy
#define cudaStreamLegacy hipStreamLegacy
#endif
#ifndef cudaLimitStackSize
#define cudaLimitStackSize hipLimitStackSize
#endif
#ifndef cudaDeviceSetLimit
#define cudaDeviceSetLimit hipDeviceSetLimit
#endif
#ifndef cudaEventRecordDefault
#define cudaEventRecordDefault hipEventRecordDefault
#endif
#ifndef cudaDevAttrMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#endif
#ifndef cudaDevAttrReservedSharedMemoryPerBlock
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#endif
#ifndef cudaMemcpyToSymbol
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#endif

#endif  // WAVEFIRE_GPU_RUNTIME_HPP

// ---- Optional cuBLAS / cuBLASLt (outside main guard so late #define WAVEFIRE_GPU_INCLUDE_BLAS works) ----

#if defined(WAVEFIRE_GPU_INCLUDE_BLAS) && !defined(WAVEFIRE_GPU_RUNTIME_BLAS_HPP)
#define WAVEFIRE_GPU_RUNTIME_BLAS_HPP
#include <hipblaslt/hipblaslt.h>
using cublasStatus_t               = hipblasStatus_t;
using cublasLtHandle_t             = hipblasLtHandle_t;
using cublasLtMatmulDesc_t         = hipblasLtMatmulDesc_t;
using cublasLtMatrixLayout_t       = hipblasLtMatrixLayout_t;
using cublasLtMatmulAlgo_t         = hipblasLtMatmulAlgo_t;
using cublasLtMatmulPreference_t   = hipblasLtMatmulPreference_t;
using cublasLtMatmulHeuristicResult_t = hipblasLtMatmulHeuristicResult_t;
using cublasOperation_t            = hipblasOperation_t;
using cublasComputeType_t          = hipblasComputeType_t;
using cublasLtPointerMode_t        = hipblasLtPointerMode_t;
using cudaDataType_t               = hipDataType;

inline constexpr cublasStatus_t CUBLAS_STATUS_SUCCESS = HIPBLAS_STATUS_SUCCESS;
inline constexpr cublasOperation_t CUBLAS_OP_N        = HIPBLAS_OP_N;
inline constexpr cublasOperation_t CUBLAS_OP_T        = HIPBLAS_OP_T;
inline constexpr cublasComputeType_t CUBLAS_COMPUTE_32F = HIPBLAS_COMPUTE_32F;
inline constexpr cudaDataType_t CUDA_R_16F            = HIP_R_16F;
inline constexpr cudaDataType_t CUDA_R_16BF           = HIP_R_16BF;
inline constexpr cudaDataType_t CUDA_R_32F            = HIP_R_32F;
inline constexpr cudaDataType_t CUDA_R_8F_E4M3        = HIP_R_8F_E4M3;

inline constexpr hipblasLtMatmulDescAttributes_t CUBLASLT_MATMUL_DESC_TRANSA = HIPBLASLT_MATMUL_DESC_TRANSA;
inline constexpr hipblasLtMatmulDescAttributes_t CUBLASLT_MATMUL_DESC_TRANSB = HIPBLASLT_MATMUL_DESC_TRANSB;
inline constexpr hipblasLtMatmulDescAttributes_t CUBLASLT_MATMUL_DESC_POINTER_MODE = HIPBLASLT_MATMUL_DESC_POINTER_MODE;
inline constexpr hipblasLtPointerMode_t CUBLASLT_POINTER_MODE_DEVICE = HIPBLASLT_POINTER_MODE_DEVICE;
inline constexpr hipblasLtMatmulPreferenceAttributes_t CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES =
    HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES;

inline cublasStatus_t cublasLtCreate(cublasLtHandle_t* h)  { return hipblasLtCreate(h); }
inline cublasStatus_t cublasLtDestroy(cublasLtHandle_t h)  { return hipblasLtDestroy(h); }
#define cublasLtMatmulDescCreate          hipblasLtMatmulDescCreate
#define cublasLtMatmulDescDestroy         hipblasLtMatmulDescDestroy
#define cublasLtMatmulDescSetAttribute    hipblasLtMatmulDescSetAttribute
#define cublasLtMatrixLayoutCreate        hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy       hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulPreferenceCreate    hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy   hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic    hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul                    hipblasLtMatmul
#endif  // WAVEFIRE_GPU_RUNTIME_BLAS_HPP
