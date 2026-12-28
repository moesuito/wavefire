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

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int kThreads = 256;

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
using v2h = _Float16 __attribute__((ext_vector_type(2)));

// eight E2M1 codes (nibble j = value j) as FP16 pairs in their order: every value's low byte is zero
__device__ __forceinline__ void codes8(uint32_t w, uint32_t* o) {
    constexpr uint32_t H1 = 0x46444240u, H0 = 0x3E3C3800u;
    const uint32_t he = __builtin_amdgcn_perm(H1, H0, w & 0x07070707u) | ((w << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(H1, H0, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
    o[0] = __builtin_amdgcn_perm(ho, he, 0x040C000Cu);
    o[1] = __builtin_amdgcn_perm(ho, he, 0x050C010Cu);
    o[2] = __builtin_amdgcn_perm(ho, he, 0x060C020Cu);
    o[3] = __builtin_amdgcn_perm(ho, he, 0x070C030Cu);
}
// sixteen values times 2^-8 of their UE4M3 scale (byte `i` of s)
__device__ __forceinline__ void unpack16(uint2 q, uint32_t s, uint4* o) {
    const uint32_t h = (s & 0x7Fu) << 7, h2 = h | (h << 16);
    v2h vs;
    __builtin_memcpy(&vs, &h2, 4);
    uint32_t c[8];
    codes8(q.x, c);
    codes8(q.y, c + 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v2h p;
        __builtin_memcpy(&p, c + i, 4);
        p = p * vs;
        __builtin_memcpy(c + i, &p, 4);
    }
    o[0] = make_uint4(c[0], c[1], c[2], c[3]);
    o[1] = make_uint4(c[4], c[5], c[6], c[7]);
}
__device__ __forceinline__ v16h row16(const uint4* row, int ks, int r) {   // rows are swizzled by 8 against bank conflicts
    uint4 v[2] = {row[(2 * ks) ^ (r & 7)], row[(2 * ks + 1) ^ (r & 7)]};
    v16h f;
    __builtin_memcpy(&f, v, 32);
    return f;
}
#endif

// GLU: `w` the gate, `w2` the up matrix, dst FP16 of silu(g) * u * out_f; else dst FP32.  bx tokens, by weight rows.
template <bool GLU>
__global__ void __launch_bounds__(kThreads) prompt_g11_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ ws,
                                                             const float* __restrict__ sg, const uint8_t* __restrict__ w2,
                                                             const uint8_t* __restrict__ ws2, const float* __restrict__ su,
                                                             int64_t rows, int64_t K, const uint16_t* __restrict__ act, float act_inv,
                                                             int tokens, void* __restrict__ dst, int64_t ld, float out_f, int group) {
#if defined(BASALT_HIP_GFX11)
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];
    constexpr int kRowsB = GLU ? 64 : 128;   // output rows a block
    // blocks in groups of `group` row tiles over all token tiles: neighbours share rows and tokens in the caches
    const int nx = (int) gridDim.x, ny = (int) gridDim.y, lin = (int) (blockIdx.y * gridDim.x + blockIdx.x);
    const int gi = lin / (group * nx), y0 = gi * group, gy = min(ny - y0, group), rem = lin - gi * group * nx;
    const int t0 = rem / gy * 128;
    const int64_t r0 = (int64_t) (y0 + rem % gy) * kRowsB;
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, l16 = lane & 15;
    const int wm = wave >> 1, wn = wave & 1;
    const int la = tid >> 2, sub = tid & 3, lb = la + 64;   // the two rows a lane carries, and its 16 of a step's 64 values
    // the rows' addresses: rows past the end read a real row and are not written
    const int ta = min(t0 + la, tokens - 1), tb = min(t0 + lb, tokens - 1);
    const uint16_t *pa = act + (int64_t) ta * K + 16 * sub, *pb = act + (int64_t) tb * K + 16 * sub;
    const auto of_codes = [&](int64_t r) { return r * (K / 2) + 8 * sub; };
    const auto of_scale = [&](int64_t r) { return (r >> 7) * (K / 64) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + sub; };
    const int64_t ra = r0 + la, rb = GLU ? ra : r0 + lb;
    const uint8_t *ca = w + of_codes(ra), *ka = ws + of_scale(ra);
    const uint8_t *cb = (GLU ? w2 : w) + of_codes(rb), *kb = (GLU ? ws2 : ws) + of_scale(rb);

    v8f acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint4 xa0, xa1, xb0, xb1;
    uint2 qa, qb;
    uint32_t za, zb;
    const auto load = [&](int k) {
        const uint4 *a = reinterpret_cast<const uint4*>(pa + 64 * k), *b = reinterpret_cast<const uint4*>(pb + 64 * k);
        xa0 = a[0], xa1 = a[1], xb0 = b[0], xb1 = b[1];
        qa = *reinterpret_cast<const uint2*>(ca + 32 * k), qb = *reinterpret_cast<const uint2*>(cb + 32 * k);
        za = ka[512 * k], zb = kb[512 * k];
    };
    const int nk = (int) (K / 64);
    load(0);
#pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        const int s0 = (2 * sub) ^ (la & 7), s1 = (2 * sub + 1) ^ (la & 7);   // lb & 7 is la & 7
        uint4 u[4];
        unpack16(qa, za, u);
        unpack16(qb, zb, u + 2);
        sa[la][s0] = xa0, sa[la][s1] = xa1, sa[lb][s0] = xb0, sa[lb][s1] = xb1;
        sw[la][s0] = u[0], sw[la][s1] = u[1], sw[lb][s0] = u[2], sw[lb][s1] = u[3];
        __syncthreads();
        if (k + 1 < nk) load(k + 1);
        const int ma = wm * 32 + l16, wr = wn * 64 + l16;   // GLU: wave parity 0 the gate's rows, 1 the up's: see below
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const v16h a0 = row16(sa[ma], ks, ma), a1 = row16(sa[ma + 16], ks, ma + 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                // GLU: a wave takes the same 32 rows of both matrices, so its lanes hold both factors
                const int r = GLU ? wn * 32 + (j & 1) * 16 + (j >> 1) * 64 + l16 : wr + j * 16;
                const v16h b = row16(sw[r], ks, r);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][j]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }
    const float fg = *sg * 256.0f * act_inv, fu = GLU ? *su * 256.0f * act_inv : 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int t = t0 + wm * 32 + i * 16 + 2 * m + (lane >> 4);
            if (t >= tokens) continue;
            if constexpr (GLU) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t r = r0 + wn * 32 + j * 16 + l16;
                    const float g = acc[i][j][m] * fg, v = g / (1.0f + expf(-g)) * (acc[i][j + 2][m] * fu) * out_f;
                    const __half h = __float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f));
                    reinterpret_cast<__half*>(dst)[t * ld + r] = h;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) reinterpret_cast<float*>(dst)[t * ld + r0 + wn * 64 + j * 16 + l16] = acc[i][j][m] * fg;
            }
        }
#endif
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
#endif

bool prompt_g11_here() {
#if defined(BASALT_BACKEND_HIP)
    static const bool on = [] {
        const char* e = std::getenv("BASALT_GLIMMER_PROMPT");   // 0: the release's FP4 activations, for measuring
        int n = 0;
        return (e == nullptr || e[0] != '0') && basalt::gpu::has_gfx11_wmma() && cudaGetDeviceCount(&n) == cudaSuccess;
    }();
    return on;
#else
    return false;
#endif
}

void prompt_g11_product(const void* w, const float* scale, int64_t rows, int64_t K, const uint16_t* act, float f, int tokens, float* dst,
                        int64_t ld, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const auto* c = static_cast<const uint8_t*>(w);
    prompt_g11_kernel<false><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 128)), kThreads, 0, (cudaStream_t) stream>>>(
        c, c + kernels::nvfp4p::scale_offset(rows, K), scale, nullptr, nullptr, nullptr, rows, K, act, 1.0f / f, tokens, dst, ld, 1.0f, kGroup);
    check("product");
#endif
}
void prompt_g11_rows(const void* w, const float* scale, int64_t all_rows, int64_t r0, int64_t rows, int64_t K, const uint16_t* act, float f,
                     int tokens, float* dst, int64_t ld, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const auto* c = static_cast<const uint8_t*>(w);
    prompt_g11_kernel<false><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 128)), kThreads, 0, (cudaStream_t) stream>>>(
        c + r0 * (K / 2), c + kernels::nvfp4p::scale_offset(all_rows, K) + r0 / 128 * (K / 64) * 512, scale, nullptr, nullptr, nullptr, rows, K,
        act, 1.0f / f, tokens, dst + r0, ld, 1.0f, kGroup);
    check("rows");
#endif
}
void prompt_g11_swiglu(const void* gate, const void* up, const float* sg, const float* su, int64_t rows, int64_t K, const uint16_t* act,
                       float f, int tokens, uint16_t* dst, float out_f, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    const auto *g = static_cast<const uint8_t*>(gate), *u = static_cast<const uint8_t*>(up);
    const size_t at = kernels::nvfp4p::scale_offset(rows, K);
    prompt_g11_kernel<true><<<dim3((unsigned) ((tokens + 127) / 128), (unsigned) (rows / 64)), kThreads, 0, (cudaStream_t) stream>>>(
        g, g + at, sg, u, u + at, su, rows, K, act, 1.0f / f, tokens, dst, rows, out_f, 2 * kGroup);
    check("swiglu");
#endif
}
void prompt_g11_f16(const float* x, const float* w, float eps, int rows, int cols, float f, uint16_t* out, void* stream) {
#if defined(BASALT_BACKEND_HIP)
    if (w) prompt_f16_kernel<true><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, eps, cols, f, out);
    else prompt_f16_kernel<false><<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, nullptr, eps, cols, f, out);
    check("f16");
#endif
}

}  // namespace basalt::models::museglimmer
