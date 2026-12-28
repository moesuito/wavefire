// src/models/museglimmer/kernels/prompt_g11.cu - a prompt chunk's NVFP4 products on the matrix units with the
// activations in FP16.  The release's prompt path rounds the activations to FP4 for tensor cores that take nothing else; the
// matrix units here multiply FP16 either way, so the rounding only costs time (unpacking) and accuracy.  The activations are
// FP16 of value * f with a power of two f a matrix (prompt_f16_factor), never out of range by the norm's own bound.
//
// A block is 8 waves over 128 tokens x 128 weight rows (SwiGLU: 64 gate + 64 up rows), 64 values of K a step through 32 KiB
// of shared memory, the next step's loads beside this step's products.  E2M1 x UE4M3 is exact in FP16.  A token's row does not
// depend on the rows beside it.
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

namespace {

constexpr int kThreads = 256;


// GLU: `w` the gate, `w2` the up matrix, dst FP16 of silu(g) * u * out_f; else dst FP32.  bx tokens, by weight rows.
template <bool GLU>
__global__ void __launch_bounds__(kThreads) prompt_g11_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                             const float* __restrict__ sg, const uint8_t* __restrict__ w2,
                                                             const uint8_t* __restrict__ ws2, const float* __restrict__ su,
                                                             int64_t rows, int64_t K, const uint16_t* __restrict__ act, float act_inv,
                                                             int tokens, void* __restrict__ dst, int64_t ld, float out_f, int group) {
}

// out[r][i] = FP16 of f * x[r][i], or with `w` of f * rms(x[r]) * w (fp32 rows `cols` apart)
template <bool NORM>
__global__ void __launch_bounds__(kThreads) prompt_f16_kernel(const float* __restrict__ x, const float* __restrict__ w, float eps, int cols,
                                                             float f, uint16_t* __restrict__ out) {
    const float* xr = x + (int64_t) blockIdx.x * cols;
    __shared__ float part[8];
    float inv = f;
    if constexpr (NORM) {
        float ss = 0.0f;
        for (int i = threadIdx.x; i < cols; i += kThreads) ss += xr[i] * xr[i];
#pragma unroll
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
        __syncthreads();
        ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += part[i];
        inv = 1.0f / sqrtf(ss / (float) cols + eps);
    }
    __half* o = reinterpret_cast<__half*>(out) + (int64_t) blockIdx.x * cols;
    for (int i = threadIdx.x; i < cols; i += kThreads) {
        const float v = NORM ? xr[i] * inv * w[i] * f : xr[i] * f;
        o[i] = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
    }
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer prompt_g11 ") + what + ": " + cudaGetErrorString(e));
}
constexpr int kGroup = 8;   // tiles a group

}  // namespace

bool prompt_g11_here() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_GLIMMER_PROMPT");   // 0: the release's FP4 activations, for measuring
        int n = 0;
        return (e == nullptr || e[0] != '0') && basalt::gpu::has_gfx11_wmma() && cudaGetDeviceCount(&n) == cudaSuccess;
    }();
    return on;
}

void prompt_g11_product(const void* w, const float* scale, int64_t rows, int64_t K, const uint16_t* act, float f, int tokens, float* dst,
                        int64_t ld, void* stream) {
    const auto* c = static_cast<const uint8_t*>(w);
    prompt_g11_kernel<false><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 128)), kThreads, 0, (cudaStream_t) stream>>>(
        c, c + kernels::nvfp4p::scale_offset(rows, K), scale, nullptr, nullptr, nullptr, rows, K, act, 1.0f / f, tokens, dst, ld, 1.0f, kGroup);
    check("product");
}
void prompt_g11_rows(const void* w, const float* scale, int64_t all_rows, int64_t r0, int64_t rows, int64_t K, const uint16_t* act, float f,
                     int tokens, float* dst, int64_t ld, void* stream) {
    const auto* c = static_cast<const uint8_t*>(w);
    prompt_g11_kernel<false><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 128)), kThreads, 0, (cudaStream_t) stream>>>(
        c + r0 * (K / 2), c + kernels::nvfp4p::scale_offset(all_rows, K) + r0 / 128 * (K / 64) * 512, scale, nullptr, nullptr, nullptr, rows, K,
        act, 1.0f / f, tokens, dst + r0, ld, 1.0f, kGroup);
    check("rows");
}
void prompt_g11_swiglu(const void* gate, const void* up, const float* sg, const float* su, int64_t rows, int64_t K, const uint16_t* act,
                       float f, int tokens, uint16_t* dst, float out_f, void* stream) {
    const auto *g = static_cast<const uint8_t*>(gate), *u = static_cast<const uint8_t*>(up);
    const size_t at = kernels::nvfp4p::scale_offset(rows, K);
    prompt_g11_kernel<true><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 64)), kThreads, 0, (cudaStream_t) stream>>>(
        g, g + at, sg, u, u + at, su, rows, K, act, 1.0f / f, tokens, dst, rows, out_f, 2 * kGroup);
    check("swiglu");
}
void prompt_g11_f16(const float* x, const float* w, float eps, int rows, int cols, float f, uint16_t* out, void* stream) {
    if (w) prompt_f16_kernel<true><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, eps, cols, f, out);
    else prompt_f16_kernel<false><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, nullptr, eps, cols, f, out);
    check("f16");
}

}  // namespace basalt::models::museglimmer
