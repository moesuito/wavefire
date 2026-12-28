// src/models/qwen4exp/kernels/hc_fp8_mix.cu - the hyper-connection read of a verify window at the 2048-wide shape (hc_lr 256)
// as NInfer's FP8 gated-residual mix chain (Apache-2.0, see THIRD_PARTY_LICENSES), ported verbatim from ninfer
// src/ops/gated_residual/mix/fp8/rtx5090/{fused_prefill.cuh (combine_stream_encode), small.cuh (down_small,
// finish_small_down, grouped_up_kernel), shapes/fused_h2048.cu} and
// mix/fp8/kernel/output.cuh.  The stream route of a few tokens is Basalt's: NInfer's (small_mix.cuh) computes in BF16 on
// CUDA cores, so a token's bits would depend on its window's size.
//
// The matrices are the pack's hc_fp8 copies (E4M3 codes, one BF16 scale a row, rounded once from the checkpoint's BF16).
// The chain at m tokens:
//   m <= 2:   combine_stream_down (the encoded route's combine, codes, down product and SiLU in one kernel) +
//             grouped_up_kernel quantizing the rank vector itself: the same bits as the route below
//   m > 2:    combine_stream_encode (R', the norms, E4M3 codes per K segment, injection dots) + down_small (TMA) +
//             finish_small_down (silu, E4M3 rank vector) + the up product with the fused gate/mix epilogue:
//             grouped_up_kernel in tiles of 16 columns
// Every width takes the same K segments (16 a stream row) and the same up kernel: a token's bits do not depend on its
// window.
//
// Where Basalt's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace {

constexpr int kHipWidth = 2048;
constexpr int kHipStreams = 4;
constexpr int kHipTotal = kHipWidth * kHipStreams;   // 8192
constexpr int kHipRank = 256;
constexpr int kHipMaxCols = 512;
constexpr int kHipMaxParts = 16;
constexpr int kHipTileT = 8;
constexpr int kHipDownKSplit = 4;
constexpr int kHipDownKSplitGfx11 = 4;

struct HipQ81Block {
    half2 ds;
    std::int8_t qs[32];
};
static_assert(sizeof(HipQ81Block) == 36 && alignof(HipQ81Block) == 4);

struct HipFp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

struct HipScratch {
    std::uint16_t* xn;   // [kHipMaxCols][kHipTotal] BF16
    float* lo;           // [kHipMaxCols][kHipRank] FP32
    float* lo_part;      // [kHipDownKSplit][kHipMaxCols][kHipRank] FP32 (split-K WMMA)
    bool is_gfx12;
    bool is_gfx11;
};

std::mutex g_hip_mu;
std::unordered_map<const void*, HipFp8Copy> g_hip_copies;
HipScratch g_hip_scratch[64]{};

HipScratch ensure_hip_scratch() {
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) dev = 0;
    std::lock_guard<std::mutex> lock(g_hip_mu);
    if (g_hip_scratch[dev].xn == nullptr) {
        const size_t xn_bytes = (size_t) kHipMaxCols * kHipTotal * sizeof(std::uint16_t);
        const size_t lo_bytes = (size_t) kHipMaxCols * kHipRank * sizeof(float);
        constexpr int kMaxKSplit = kHipDownKSplitGfx11 > kHipDownKSplit ? kHipDownKSplitGfx11 : kHipDownKSplit;
        const size_t part_bytes = (size_t) kMaxKSplit * kHipMaxCols * kHipRank * sizeof(float);
        std::uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, xn_bytes + lo_bytes + part_bytes) != cudaSuccess || base == nullptr) {
            basalt::log::error("basalt", "hc_fp8_mix (HIP): failed to allocate %zu bytes scratch",
                               xn_bytes + lo_bytes + part_bytes);
            std::abort();
        }
        g_hip_scratch[dev].xn = reinterpret_cast<std::uint16_t*>(base);
        g_hip_scratch[dev].lo = reinterpret_cast<float*>(base + xn_bytes);
        g_hip_scratch[dev].lo_part = reinterpret_cast<float*>(base + xn_bytes + lo_bytes);
        hipDeviceProp_t prop{};
        const bool ok_prop = (hipGetDeviceProperties(&prop, dev) == hipSuccess);
        g_hip_scratch[dev].is_gfx12 = ok_prop && std::strncmp(prop.gcnArchName, "gfx12", 5) == 0;
        g_hip_scratch[dev].is_gfx11 = ok_prop && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }
    return g_hip_scratch[dev];
}

__device__ __forceinline__ float hip_bf16_to_f32(std::uint16_t b) {
    return __uint_as_float((std::uint32_t) b << 16);
}

__device__ __forceinline__ std::uint16_t hip_f32_to_bf16_rn(float f) {
    std::uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (std::uint16_t) (u >> 16);
}

__device__ __forceinline__ float hip_e4m3_to_f32(std::uint8_t c) {
    const std::uint32_t e = (c >> 3) & 0xfu;
    const std::uint32_t m = c & 0x7u;
    if (e == 0u) {
        const float v = (float) m * (1.0f / 512.0f);
        return (c & 0x80u) ? -v : v;
    }
    const std::uint32_t bits = ((std::uint32_t) (c & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define BASALT_HIP_HW_FP8 1
__device__ __forceinline__ void hip_e4m3x4_to_f32(std::uint32_t p, float& f0, float& f1, float& f2, float& f3) {
    const auto lo2 = __builtin_amdgcn_cvt_pk_f32_fp8(p, false);
    const auto hi2 = __builtin_amdgcn_cvt_pk_f32_fp8(p, true);
    f0 = lo2[0]; f1 = lo2[1]; f2 = hi2[0]; f3 = hi2[1];
}
#else
#define BASALT_HIP_HW_FP8 0
__device__ __forceinline__ float hip_e4m3_to_f32_alu(std::uint8_t c) {
    const std::uint32_t s = (std::uint32_t) (c & 0x80u) << 24;
    const std::uint32_t u = (std::uint32_t) (c & 0x7fu) << 20;
    const std::uint32_t norm = s | (0x3c000000u + u);
    const float sub = __uint_as_float(s | __float_as_uint(__uint_as_float(0x3c800000u | u) - 0.015625f));
    return (c & 0x78u) ? __uint_as_float(norm) : sub;
}
__device__ __forceinline__ std::uint16_t hip_e4m3_to_f16_bits(std::uint8_t c) {
    const std::uint32_t sign = (std::uint32_t) (c & 0x80u) << 8;
    const std::uint32_t e = (c >> 3) & 0xfu;
    const std::uint32_t m = c & 0x7u;
    if (e != 0u) return (std::uint16_t) (sign | ((e + 8u) << 10) | (m << 7));
    if (m == 0u) return (std::uint16_t) sign;
    const int lz = __clz(m) - 29;
    return (std::uint16_t) (sign | ((8u - (std::uint32_t) lz) << 10) | (((m << (lz + 1)) & 7u) << 7));
}
#endif

__device__ __forceinline__ float hip_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float hip_warp32_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

struct HipInputs {
    const float* R;
    float* R_out;
    const float* bo;
    const float* c_parts;
    const float* c_w;
    const float* c_shared;
    int c_k;
    const float* inj_prev;
    const float* w_norm;
    float eps;
    int T;
    int mode;   // 0 = None, 1 = Block, 2 = Parts
};

__global__ void __launch_bounds__(256)
hip_hc_combine_norm_kernel(HipInputs in, std::uint16_t* __restrict__ xn_out) {
    const int s = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const std::int64_t row = (std::int64_t) t * kHipStreams + s;
    const float gate = in.mode != 0 ? 2.0f * hip_sigmoid(in.inj_prev[row] * 0.25f) : 0.0f;

    float4 v0, v1;
    const float4* Rp = reinterpret_cast<const float4*>(in.R + row * kHipWidth);
    const int i0 = tid;
    const int i1 = tid + 256;
    v0 = Rp[i0];
    v1 = Rp[i1];
    if (in.mode == 1) {
        const float4* Bp = reinterpret_cast<const float4*>(in.bo + (std::int64_t) t * kHipWidth);
        const float4 b0 = Bp[i0], b1 = Bp[i1];
        v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
        v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
        v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
        v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
    } else if (in.mode == 2) {
        const float* pbase = in.c_parts + (std::int64_t) t * in.c_k * kHipWidth;
        const float* w = in.c_w + (std::int64_t) t * in.c_k;
        const float4* p0 = reinterpret_cast<const float4*>(pbase);
        float4 b0 = p0[i0], b1 = p0[i1];
        const float w0 = w[0];
        b0.x *= w0; b0.y *= w0; b0.z *= w0; b0.w *= w0;
        b1.x *= w0; b1.y *= w0; b1.z *= w0; b1.w *= w0;
        for (int j = 1; j < in.c_k; ++j) {
            const float wj = w[j];
            const float4* pj = reinterpret_cast<const float4*>(pbase + (std::int64_t) j * kHipWidth);
            const float4 c0 = pj[i0], c1 = pj[i1];
            b0.x = fmaf(c0.x, wj, b0.x); b0.y = fmaf(c0.y, wj, b0.y);
            b0.z = fmaf(c0.z, wj, b0.z); b0.w = fmaf(c0.w, wj, b0.w);
            b1.x = fmaf(c1.x, wj, b1.x); b1.y = fmaf(c1.y, wj, b1.y);
            b1.z = fmaf(c1.z, wj, b1.z); b1.w = fmaf(c1.w, wj, b1.w);
        }
        if (in.c_shared != nullptr) {
            const float4* sp = reinterpret_cast<const float4*>(in.c_shared + (std::int64_t) t * kHipWidth);
            const float4 s0 = sp[i0], s1 = sp[i1];
            b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
            b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
        }
        v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
        v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
        v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
        v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
    }
    if (in.mode != 0 && in.R_out != nullptr) {
        float4* Rop = reinterpret_cast<float4*>(in.R_out + row * kHipWidth);
        Rop[i0] = v0;
        Rop[i1] = v1;
    }

    float sum = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
              + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    sum = hip_warp32_sum(sum);
    __shared__ float s_wsum[8];
    if (lane == 0) s_wsum[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = lane < 8 ? s_wsum[lane] : 0.0f;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
        if (lane == 0) s_wsum[0] = rsqrtf(tot / (float) kHipWidth + in.eps);
    }
    __syncthreads();
    const float inv = s_wsum[0];

    const float4* Wp = reinterpret_cast<const float4*>(in.w_norm + (std::int64_t) s * kHipWidth);
    const float4 g0 = Wp[i0], g1 = Wp[i1];
    uint2* Xp = reinterpret_cast<uint2*>(xn_out + row * kHipWidth);
    uint2 o0, o1;
    o0.x = (std::uint32_t) hip_f32_to_bf16_rn(v0.x * inv * g0.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.y * inv * g0.y) << 16);
    o0.y = (std::uint32_t) hip_f32_to_bf16_rn(v0.z * inv * g0.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.w * inv * g0.w) << 16);
    o1.x = (std::uint32_t) hip_f32_to_bf16_rn(v1.x * inv * g1.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.y * inv * g1.y) << 16);
    o1.y = (std::uint32_t) hip_f32_to_bf16_rn(v1.z * inv * g1.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.w * inv * g1.w) << 16);
    Xp[i0] = o0;
    Xp[i1] = o1;
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_down_inject_fast_kernel(const std::uint16_t* __restrict__ xn,
                               const std::uint8_t* __restrict__ down_codes,
                               const std::uint16_t* __restrict__ down_scales,
                               const std::uint16_t* __restrict__ w_inject,
                               float* __restrict__ lo_out,
                               float* __restrict__ inject_out,
                               int T) {
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    __shared__ float s_wsum[kArr][8];
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int b = (int) blockIdx.x;

    float acc[kArr];
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) acc[ti] = 0.0f;

    if (b < kHipRank) {
        const int row = b;
        const uint4* w16 = reinterpret_cast<const uint4*>(down_codes + (std::size_t) row * kHipTotal);
        // 256 threads * 16 bytes = 4096 bytes/iter -> 2 iterations cover all 8192 bytes!
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int j = tid + it * 256;
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + j));
            const uint4 pk = make_uint4(pv[0], pv[1], pv[2], pv[3]);
            const std::uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
            float wf[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
                hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
            }
            const int k = j * 16;
#pragma unroll
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4* xp = reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                const uint4 x0 = xp[0];
                const uint4 x1 = xp[1];
                float a = acc[ti];
                a = fmaf(wf[0], hip_bf16_to_f32((std::uint16_t) (x0.x & 0xffffu)), a);
                a = fmaf(wf[1], hip_bf16_to_f32((std::uint16_t) (x0.x >> 16)), a);
                a = fmaf(wf[2], hip_bf16_to_f32((std::uint16_t) (x0.y & 0xffffu)), a);
                a = fmaf(wf[3], hip_bf16_to_f32((std::uint16_t) (x0.y >> 16)), a);
                a = fmaf(wf[4], hip_bf16_to_f32((std::uint16_t) (x0.z & 0xffffu)), a);
                a = fmaf(wf[5], hip_bf16_to_f32((std::uint16_t) (x0.z >> 16)), a);
                a = fmaf(wf[6], hip_bf16_to_f32((std::uint16_t) (x0.w & 0xffffu)), a);
                a = fmaf(wf[7], hip_bf16_to_f32((std::uint16_t) (x0.w >> 16)), a);
                a = fmaf(wf[8], hip_bf16_to_f32((std::uint16_t) (x1.x & 0xffffu)), a);
                a = fmaf(wf[9], hip_bf16_to_f32((std::uint16_t) (x1.x >> 16)), a);
                a = fmaf(wf[10], hip_bf16_to_f32((std::uint16_t) (x1.y & 0xffffu)), a);
                a = fmaf(wf[11], hip_bf16_to_f32((std::uint16_t) (x1.y >> 16)), a);
                a = fmaf(wf[12], hip_bf16_to_f32((std::uint16_t) (x1.z & 0xffffu)), a);
                a = fmaf(wf[13], hip_bf16_to_f32((std::uint16_t) (x1.z >> 16)), a);
                a = fmaf(wf[14], hip_bf16_to_f32((std::uint16_t) (x1.w & 0xffffu)), a);
                a = fmaf(wf[15], hip_bf16_to_f32((std::uint16_t) (x1.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            const float z = s * (hip_bf16_to_f32(down_scales[row]) * 0.25f);
            lo_out[(std::size_t) (t0 + tid) * kHipRank + row] = z * hip_sigmoid(z);
        }
    } else {
        const int row = b - kHipRank;
        if (w_inject == nullptr || row >= kHipStreams) return;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 256;
            const uint4 wp = w8[j];
            const float wf0 = hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu));
            const float wf1 = hip_bf16_to_f32((std::uint16_t) (wp.x >> 16));
            const float wf2 = hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu));
            const float wf3 = hip_bf16_to_f32((std::uint16_t) (wp.y >> 16));
            const float wf4 = hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu));
            const float wf5 = hip_bf16_to_f32((std::uint16_t) (wp.z >> 16));
            const float wf6 = hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu));
            const float wf7 = hip_bf16_to_f32((std::uint16_t) (wp.w >> 16));
            const int k = j * 8;
#pragma unroll
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4 xp = *reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                float a = acc[ti];
                a = fmaf(wf0, hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), a);
                a = fmaf(wf1, hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)), a);
                a = fmaf(wf2, hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), a);
                a = fmaf(wf3, hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)), a);
                a = fmaf(wf4, hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), a);
                a = fmaf(wf5, hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)), a);
                a = fmaf(wf6, hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), a);
                a = fmaf(wf7, hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            inject_out[(std::size_t) (t0 + tid) * kHipStreams + row] = s;
        }
    }
}

__device__ unsigned g_hip_q8_cnt[kHipWidth / 32];
__device__ unsigned g_hip_cn_done = 0u;
__device__ unsigned g_hip_dn_done = 0u;
__device__ unsigned g_hip_cn_exit = 0u;

// Fused T == 1 combine_norm + down_inject + up_mix (+ optional q8_1) persistent kernel for gfx11.
// Requires gridDim.x <= max_resident_blocks (checked on host before launch).
// Eliminates 2 kernel launches per HC transition (162 launches/token) and all q8_1 atomic fences.
__global__ void __launch_bounds__(256)
hip_hc_combine_down_inject_t1_kernel(HipInputs in,
                                     std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ down_scales,
                                     const std::uint16_t* __restrict__ w_inject,
                                     const std::uint8_t* __restrict__ up_codes,
                                     const std::uint16_t* __restrict__ up_scales,
                                     float* __restrict__ lo_out,
                                     float* __restrict__ inject_out,
                                     float* __restrict__ mixed_out,
                                     HipQ81Block* __restrict__ xq_out,
                                     int down_blocks) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_wsum[8];

    // Phase 0: blocks 0..3 run combine_norm for streams s = 0..3 (T == 1, t == 0).
    if ((int) blockIdx.x < kHipStreams) {
        const int s = (int) blockIdx.x;
        const std::int64_t row = s;
        const float gate = in.mode != 0 ? 2.0f * hip_sigmoid(in.inj_prev[row] * 0.25f) : 0.0f;

        const float4* Rp = reinterpret_cast<const float4*>(in.R + row * kHipWidth);
        const int i0 = tid;
        const int i1 = tid + 256;
        float4 v0 = Rp[i0];
        float4 v1 = Rp[i1];
        if (in.mode == 1) {
            const float4* Bp = reinterpret_cast<const float4*>(in.bo);
            const float4 b0 = Bp[i0], b1 = Bp[i1];
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        } else if (in.mode == 2) {
            const float* pbase = in.c_parts;
            const float* w = in.c_w;
            const float4* p0 = reinterpret_cast<const float4*>(pbase);
            float4 b0 = p0[i0], b1 = p0[i1];
            const float w0 = w[0];
            b0.x *= w0; b0.y *= w0; b0.z *= w0; b0.w *= w0;
            b1.x *= w0; b1.y *= w0; b1.z *= w0; b1.w *= w0;
            for (int j = 1; j < in.c_k; ++j) {
                const float wj = w[j];
                const float4* pj = reinterpret_cast<const float4*>(pbase + (std::int64_t) j * kHipWidth);
                const float4 c0 = pj[i0], c1 = pj[i1];
                b0.x = fmaf(c0.x, wj, b0.x); b0.y = fmaf(c0.y, wj, b0.y);
                b0.z = fmaf(c0.z, wj, b0.z); b0.w = fmaf(c0.w, wj, b0.w);
                b1.x = fmaf(c1.x, wj, b1.x); b1.y = fmaf(c1.y, wj, b1.y);
                b1.z = fmaf(c1.z, wj, b1.z); b1.w = fmaf(c1.w, wj, b1.w);
            }
            if (in.c_shared != nullptr) {
                const float4* sp = reinterpret_cast<const float4*>(in.c_shared);
                const float4 s0 = sp[i0], s1 = sp[i1];
                b0.x += s0.x; b0.y += s0.y; b0.z += s0.z; b0.w += s0.w;
                b1.x += s1.x; b1.y += s1.y; b1.z += s1.z; b1.w += s1.w;
            }
            v0.x = fmaf(b0.x, gate, v0.x); v0.y = fmaf(b0.y, gate, v0.y);
            v0.z = fmaf(b0.z, gate, v0.z); v0.w = fmaf(b0.w, gate, v0.w);
            v1.x = fmaf(b1.x, gate, v1.x); v1.y = fmaf(b1.y, gate, v1.y);
            v1.z = fmaf(b1.z, gate, v1.z); v1.w = fmaf(b1.w, gate, v1.w);
        }
        if (in.mode != 0 && in.R_out != nullptr) {
            float4* Rop = reinterpret_cast<float4*>(in.R_out + row * kHipWidth);
            Rop[i0] = v0;
            Rop[i1] = v1;
        }

        float sum = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                  + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        sum = hip_warp32_sum(sum);
        if (lane == 0) s_wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float tot = lane < 8 ? s_wsum[lane] : 0.0f;
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (lane == 0) s_wsum[0] = rsqrtf(tot / (float) kHipWidth + in.eps);
        }
        __syncthreads();
        const float inv = s_wsum[0];

        const float4* Wp = reinterpret_cast<const float4*>(in.w_norm + (std::int64_t) s * kHipWidth);
        const float4 g0 = Wp[i0], g1 = Wp[i1];
        uint2* Xp = reinterpret_cast<uint2*>(xn + row * kHipWidth);
        uint2 o0, o1;
        o0.x = (std::uint32_t) hip_f32_to_bf16_rn(v0.x * inv * g0.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.y * inv * g0.y) << 16);
        o0.y = (std::uint32_t) hip_f32_to_bf16_rn(v0.z * inv * g0.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v0.w * inv * g0.w) << 16);
        o1.x = (std::uint32_t) hip_f32_to_bf16_rn(v1.x * inv * g1.x) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.y * inv * g1.y) << 16);
        o1.y = (std::uint32_t) hip_f32_to_bf16_rn(v1.z * inv * g1.z) | ((std::uint32_t) hip_f32_to_bf16_rn(v1.w * inv * g1.w) << 16);
        Xp[i0] = o0;
        Xp[i1] = o1;

        __threadfence();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(&g_hip_cn_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    // Wait until all 4 streams have published xn (and LUT init is visible in this block).
    if (tid == 0) {
        while (__hip_atomic_load(&g_hip_cn_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < (unsigned) kHipStreams) {
        }
    }
    __syncthreads();

    // Hoist all 32 BF16 elements of xn owned by this thread once into registers.
    const uint4* xp0 = reinterpret_cast<const uint4*>(xn + tid * 16);
    const uint4* xp1 = reinterpret_cast<const uint4*>(xn + (tid + 256) * 16);
    const uint4 x0_0 = xp0[0], x1_0 = xp0[1];
    const uint4 x0_1 = xp1[0], x1_1 = xp1[1];

    // Phase 1: persistent loop over down_codes rows (0..255) and inject rows (256..259).
    for (int b = (int) blockIdx.x; b < down_blocks; b += (int) gridDim.x) {
        float acc = 0.0f;
        if (b < kHipRank) {
            const int row = b;
            const uint4* w16 = reinterpret_cast<const uint4*>(down_codes + (std::size_t) row * kHipTotal);
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv0 = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + tid));
            const v4u32 pv1 = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w16 + tid + 256));
            const uint4 pks[2] = {make_uint4(pv0[0], pv0[1], pv0[2], pv0[3]),
                                  make_uint4(pv1[0], pv1[1], pv1[2], pv1[3])};
            const uint4 xs0[2] = {x0_0, x0_1};
            const uint4 xs1[2] = {x1_0, x1_1};
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const std::uint32_t ws[4] = {pks[it].x, pks[it].y, pks[it].z, pks[it].w};
                float wf[16];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t p = ws[q];
                    hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
                }
                const uint4 x0 = xs0[it];
                const uint4 x1 = xs1[it];
                acc = fmaf(wf[0], hip_bf16_to_f32((std::uint16_t) (x0.x & 0xffffu)), acc);
                acc = fmaf(wf[1], hip_bf16_to_f32((std::uint16_t) (x0.x >> 16)), acc);
                acc = fmaf(wf[2], hip_bf16_to_f32((std::uint16_t) (x0.y & 0xffffu)), acc);
                acc = fmaf(wf[3], hip_bf16_to_f32((std::uint16_t) (x0.y >> 16)), acc);
                acc = fmaf(wf[4], hip_bf16_to_f32((std::uint16_t) (x0.z & 0xffffu)), acc);
                acc = fmaf(wf[5], hip_bf16_to_f32((std::uint16_t) (x0.z >> 16)), acc);
                acc = fmaf(wf[6], hip_bf16_to_f32((std::uint16_t) (x0.w & 0xffffu)), acc);
                acc = fmaf(wf[7], hip_bf16_to_f32((std::uint16_t) (x0.w >> 16)), acc);
                acc = fmaf(wf[8], hip_bf16_to_f32((std::uint16_t) (x1.x & 0xffffu)), acc);
                acc = fmaf(wf[9], hip_bf16_to_f32((std::uint16_t) (x1.x >> 16)), acc);
                acc = fmaf(wf[10], hip_bf16_to_f32((std::uint16_t) (x1.y & 0xffffu)), acc);
                acc = fmaf(wf[11], hip_bf16_to_f32((std::uint16_t) (x1.y >> 16)), acc);
                acc = fmaf(wf[12], hip_bf16_to_f32((std::uint16_t) (x1.z & 0xffffu)), acc);
                acc = fmaf(wf[13], hip_bf16_to_f32((std::uint16_t) (x1.z >> 16)), acc);
                acc = fmaf(wf[14], hip_bf16_to_f32((std::uint16_t) (x1.w & 0xffffu)), acc);
                acc = fmaf(wf[15], hip_bf16_to_f32((std::uint16_t) (x1.w >> 16)), acc);
            }
            const float ws = hip_warp32_sum(acc);
            if (lane == 0) s_wsum[warp] = ws;
            __syncthreads();
            if (tid == 0) {
                const float s = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                              + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
                const float z = s * (hip_bf16_to_f32(down_scales[row]) * 0.25f);
                lo_out[row] = z * hip_sigmoid(z);
            }
            __syncthreads();
        } else {
            const int row = b - kHipRank;
            if (w_inject != nullptr && row < kHipStreams) {
                const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
                for (int it = 0; it < 4; ++it) {
                    const int j = tid + it * 256;
                    const uint4 wp = w8[j];
                    const uint4 xp = *reinterpret_cast<const uint4*>(xn + j * 8);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.x >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.y >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.z >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)),     acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu)), hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), acc);
                    acc = fmaf(hip_bf16_to_f32((std::uint16_t) (wp.w >> 16)),     hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)),     acc);
                }
                const float ws = hip_warp32_sum(acc);
                if (lane == 0) s_wsum[warp] = ws;
                __syncthreads();
                if (tid == 0) {
                    const float s = s_wsum[0] + s_wsum[1] + s_wsum[2] + s_wsum[3]
                                  + s_wsum[4] + s_wsum[5] + s_wsum[6] + s_wsum[7];
                    inject_out[row] = s;
                }
                __syncthreads();
            }
        }
    }

    // Wait until all blocks finish Phase 1 (lo_out is complete in global memory).
    if (tid == 0) {
        __threadfence();
        __hip_atomic_fetch_add(&g_hip_dn_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        while (__hip_atomic_load(&g_hip_dn_done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < gridDim.x) {
        }
    }
    __syncthreads();

    // Phase 2: up_mix (+ optional q8_1) reusing s_e4m3_lut already in LDS.
    // 128 blocks x 16 columns keeps all 96 CUs active in parallel; pairs of 16-col blocks
    // coordinate once per 32-col q8_1 block when xq_out != nullptr.
    if ((int) blockIdx.x < (kHipWidth / 16)) {
        const int hw = tid >> 4;   // 0..15 = column within 16-col tile
        const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
        const int k = hl * 16;
        const float4* lp = reinterpret_cast<const float4*>(lo_out + k);
        const float4 ls[4] = {lp[0], lp[1], lp[2], lp[3]};
        __shared__ int s_do_q8;

        auto hw16_sum = [](float v) -> float {
            v += __shfl_xor_sync(0xffffffffu, v, 8);
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v;
        };

        for (int ib = (int) blockIdx.x; ib < (kHipWidth / 16); ib += (int) gridDim.x) {
            const int col = ib * 16 + hw;
            uint4 pks[kHipStreams];
#pragma unroll
            for (int s = 0; s < kHipStreams; ++s) {
                const int n = s * kHipWidth + col;
                using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
                const v4u32 pv = __builtin_nontemporal_load(
                    reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
                pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
            }
            float g[kHipStreams];
#pragma unroll
            for (int s = 0; s < kHipStreams; ++s) {
                const int n = s * kHipWidth + col;
                const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const std::uint32_t p = ws[q];
                    float wf0, wf1, wf2, wf3;
                    hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
                    a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
                    a = fmaf(wf1, ls[q].y, a);
                    a = fmaf(wf2, ls[q].z, a);
                    a = fmaf(wf3, ls[q].w, a);
                }
                const float sum = hw16_sum(a);
                if (hl == 0) {
                    const float scale = hip_bf16_to_f32(up_scales[n]);
                    const float x = hip_bf16_to_f32(xn[n]);
                    g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
                }
            }
            if (hl == 0) {
                mixed_out[col] = 0.25f * (((g[0] + g[1]) + g[2]) + g[3]);
            }
            if (xq_out != nullptr) {
                __threadfence();
                __syncthreads();
                const int qb = ib >> 1;
                if (tid == 0) {
                    const unsigned prev =
                        __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                    s_do_q8 = (prev == 1u) ? 1 : 0;
                    if (prev == 1u) {
                        __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                    }
                }
                __syncthreads();
                if (s_do_q8 && tid < 32) {
                    const volatile float* vm = mixed_out;
                    const float xi = vm[qb * 32 + tid];
                    float amax = fabsf(xi);
                    float sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(amax / 127.0f);
                    const std::int8_t q = q8_1_quant(xi, d, amax);
                    xq_out[qb].qs[tid] = q;
                    if (tid == 0) xq_out[qb].ds = q8_1_ds(d, sum);
                }
            }
        }
    }

    // Last block to exit resets all counters before the next launch begins.
    if (tid == 0) {
        if (__hip_atomic_fetch_add(&g_hip_cn_exit, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1u) {
            __hip_atomic_store(&g_hip_cn_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_hip_dn_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_hip_cn_exit, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ void __launch_bounds__(128)
hip_hc_up_mix_t1_q8_kernel(const std::uint16_t* __restrict__ xn,
                           const float* __restrict__ lo,
                           const std::uint8_t* __restrict__ up_codes,
                           const std::uint16_t* __restrict__ up_scales,
                           float* __restrict__ mixed_out,
                           HipQ81Block* __restrict__ xq_out) {
    // 256 blocks (COLS=8) x 128 threads (8 half-warps of 16 lanes) keeps all CUs busy;
    // the 4th block to finish each 32-column q8_1 block quantizes it in warp 0.
    constexpr int COLS = 8;
    const int tid = (int) threadIdx.x;
    const int hw = tid >> 4;   // 0..7 = column within block
    const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
    const int d0 = (int) blockIdx.x * COLS;
    const int k = hl * 16;

    auto hw16_sum = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };

    const float4* lp = reinterpret_cast<const float4*>(lo + k);
    const float4 ls[4] = {lp[0], lp[1], lp[2], lp[3]};

    uint4 pks[kHipStreams];
#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
        using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
        const v4u32 pv = __builtin_nontemporal_load(
            reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
        pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
    }

    float g[kHipStreams];
#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
        const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t p = ws[q];
            float wf0, wf1, wf2, wf3;
            hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
            a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
            a = fmaf(wf1, ls[q].y, a);
            a = fmaf(wf2, ls[q].z, a);
            a = fmaf(wf3, ls[q].w, a);
        }
        const float sum = hw16_sum(a);
        if (hl == 0) {
            const float scale = hip_bf16_to_f32(up_scales[n]);
            const float x = hip_bf16_to_f32(xn[n]);
            g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
        }
    }

    if (hl == 0) {
        mixed_out[d0 + hw] = 0.25f * (((g[0] + g[1]) + g[2]) + g[3]);
    }
    if (xq_out != nullptr) {
        __shared__ int s_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int ib = d0 >> 5;
            s_last = (atomicInc(&g_hip_q8_cnt[ib], 3u) == 3u) ? 1 : 0;
        }
        __syncthreads();
        if (s_last && tid < 32) {
            const int ib = d0 >> 5;
            const float xi = *reinterpret_cast<const volatile float*>(mixed_out + ib * 32 + tid);
            float amax = fabsf(xi);
            float sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const std::int8_t q = q8_1_quant(xi, d, amax);
            xq_out[ib].qs[tid] = q;
            if (tid == 0) xq_out[ib].ds = q8_1_ds(d, sum);
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(128)
hip_hc_up_mix_fast_kernel(const std::uint16_t* __restrict__ xn,
                          const float* __restrict__ lo,
                          const std::uint8_t* __restrict__ up_codes,
                          const std::uint16_t* __restrict__ up_scales,
                          float* __restrict__ mixed_out,
                          HipQ81Block* __restrict__ xq_out,
                          int T) {
    // 256 blocks (COLS=8) x 128 threads (8 half-warps of 16 lanes):
    // Each half-warp reads 16 lanes x 16 bytes (v4u32) = 256 bytes = 1 full row per load,
    // and owns 4 rows (one per stream s=0..3) for a single column dd = hw.
    constexpr int COLS = 8;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    __shared__ float s_g[kArr][kHipStreams][COLS];

    const int tid = (int) threadIdx.x;
    const int hw = tid >> 4;   // 0..7 = column dd
    const int hl = tid & 15;   // 0..15 = 16-byte chunk along kHipRank (256)
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int k = hl * 16;

    auto hw16_sum = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };


    if constexpr (NT == 1) {
        // Single-token decode: keep all 16 lo values in registers and issue all 4 stream rows'
        // v4u32 nontemporal loads concurrently (overlapping HBM latency with LUT init on gfx11).
        const float4* lp = reinterpret_cast<const float4*>(lo + (std::size_t) t0 * kHipRank + k);
        const float4 l0 = lp[0], l1 = lp[1], l2 = lp[2], l3 = lp[3];
        uint4 pks[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(
                reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
            pks[s] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
        }

        float g[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
            const std::uint32_t ws[4] = {pks[s].x, pks[s].y, pks[s].z, pks[s].w};
            const float4 ls[4] = {l0, l1, l2, l3};
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
                float wf0, wf1, wf2, wf3;
                hip_e4m3x4_to_f32(p, wf0, wf1, wf2, wf3);
                a = (q == 0) ? (wf0 * ls[0].x) : fmaf(wf0, ls[q].x, a);
                a = fmaf(wf1, ls[q].y, a);
                a = fmaf(wf2, ls[q].z, a);
                a = fmaf(wf3, ls[q].w, a);
            }
            const float sum = hw16_sum(a);
            if (hl == 0) {
                const float scale = hip_bf16_to_f32(up_scales[n]);
                const float x = hip_bf16_to_f32(xn[(std::size_t) t0 * kHipTotal + n]);
                g[s] = __fmul_rn(x, hip_sigmoid(sum * scale));
            }
        }
        // Zero __syncthreads(), zero s_g LDS! Half-warp hw owns all 4 streams of column d0 + hw!
        if (hl == 0) {
            const float out_sum = ((g[0] + g[1]) + g[2]) + g[3];
            mixed_out[(std::size_t) t0 * kHipWidth + d0 + hw] = 0.25f * out_sum;
        }
        return;
    }

    if constexpr (NT == 2) {
        const float4* lp0 = reinterpret_cast<const float4*>(lo + (std::size_t) t0 * kHipRank + k);
        const float4* lp1 = reinterpret_cast<const float4*>(lo + (std::size_t) (t0 + 1) * kHipRank + k);
        const float4 l0_0 = lp0[0], l0_1 = lp0[1], l0_2 = lp0[2], l0_3 = lp0[3];
        const float4 l1_0 = lp1[0], l1_1 = lp1[1], l1_2 = lp1[2], l1_3 = lp1[3];
        float g0[kHipStreams], g1[kHipStreams];
#pragma unroll
        for (int s = 0; s < kHipStreams; ++s) {
            const int n = s * kHipWidth + d0 + hw;
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 pv = __builtin_nontemporal_load(
                reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
            const std::uint32_t ws[4] = {pv[0], pv[1], pv[2], pv[3]};
            float wf[16];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const std::uint32_t p = ws[q];
                hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
            }
            const float scale = hip_bf16_to_f32(up_scales[n]);
            float a0 = wf[0] * l0_0.x;
            a0 = fmaf(wf[1], l0_0.y, a0);  a0 = fmaf(wf[2], l0_0.z, a0);  a0 = fmaf(wf[3], l0_0.w, a0);
            a0 = fmaf(wf[4], l0_1.x, a0);  a0 = fmaf(wf[5], l0_1.y, a0);  a0 = fmaf(wf[6], l0_1.z, a0);  a0 = fmaf(wf[7], l0_1.w, a0);
            a0 = fmaf(wf[8], l0_2.x, a0);  a0 = fmaf(wf[9], l0_2.y, a0);  a0 = fmaf(wf[10], l0_2.z, a0); a0 = fmaf(wf[11], l0_2.w, a0);
            a0 = fmaf(wf[12], l0_3.x, a0); a0 = fmaf(wf[13], l0_3.y, a0); a0 = fmaf(wf[14], l0_3.z, a0); a0 = fmaf(wf[15], l0_3.w, a0);
            const float sum0 = hw16_sum(a0);

            float a1 = wf[0] * l1_0.x;
            a1 = fmaf(wf[1], l1_0.y, a1);  a1 = fmaf(wf[2], l1_0.z, a1);  a1 = fmaf(wf[3], l1_0.w, a1);
            a1 = fmaf(wf[4], l1_1.x, a1);  a1 = fmaf(wf[5], l1_1.y, a1);  a1 = fmaf(wf[6], l1_1.z, a1);  a1 = fmaf(wf[7], l1_1.w, a1);
            a1 = fmaf(wf[8], l1_2.x, a1);  a1 = fmaf(wf[9], l1_2.y, a1);  a1 = fmaf(wf[10], l1_2.z, a1); a1 = fmaf(wf[11], l1_2.w, a1);
            a1 = fmaf(wf[12], l1_3.x, a1); a1 = fmaf(wf[13], l1_3.y, a1); a1 = fmaf(wf[14], l1_3.z, a1); a1 = fmaf(wf[15], l1_3.w, a1);
            const float sum1 = hw16_sum(a1);

            if (hl == 0) {
                const float x0 = hip_bf16_to_f32(xn[(std::size_t) t0 * kHipTotal + n]);
                const float x1 = hip_bf16_to_f32(xn[(std::size_t) (t0 + 1) * kHipTotal + n]);
                g0[s] = x0 * hip_sigmoid(sum0 * scale);
                g1[s] = x1 * hip_sigmoid(sum1 * scale);
            }
        }
        if (hl == 0) {
            mixed_out[(std::size_t) t0 * kHipWidth + d0 + hw] = 0.25f * (g0[0] + g0[1] + g0[2] + g0[3]);
            mixed_out[(std::size_t) (t0 + 1) * kHipWidth + d0 + hw] = 0.25f * (g1[0] + g1[1] + g1[2] + g1[3]);
        }
        if (xq_out != nullptr) {
            __shared__ int s_q8_last;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const unsigned qb = (unsigned) ((int) blockIdx.x >> 2);
                const unsigned prev =
                    __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_q8_last = (prev == 3u) ? 1 : 0;
                if (prev == 3u) {
                    __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (s_q8_last && tid < 2 * 32) {
                const int ti = tid >> 5;
                const int lane = tid & 31;
                const int q_col = (((int) blockIdx.x >> 2) << 5) + lane;
                const volatile float* vm = mixed_out + (std::size_t) (t0 + ti) * kHipWidth;
                const float xi = vm[q_col];
                float amax = fabsf(xi);
                float sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(amax / 127.0f);
                const std::int8_t q = q8_1_quant(xi, d, amax);
                HipQ81Block* dst = xq_out + (std::size_t) (t0 + ti) * (kHipWidth / 32) + ((int) blockIdx.x >> 2);
                dst->qs[lane] = q;
                if (lane == 0) dst->ds = q8_1_ds(d, sum);
            }
        }
        return;
    }

    __shared__ float s_lo[kArr][16][20];
    __shared__ std::uint16_t s_xn[kArr][kHipStreams][COLS];
    const int hl_st = tid >> 3;
    const int off_st = (tid & 7) << 1;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        const float2 v = reinterpret_cast<const float2*>(lo + (std::size_t) (t0 + ti) * kHipRank)[tid];
        s_lo[ti][hl_st][off_st + 0] = v.x;
        s_lo[ti][hl_st][off_st + 1] = v.y;
    }
    if constexpr (NT > 0) {
        for (int idx = tid; idx < nt * kHipStreams * COLS; idx += 128) {
            const int ti = idx >> 5;
            const int rem = idx & 31;
            s_xn[ti][rem >> 3][rem & 7] = xn[(std::size_t) (t0 + ti) * kHipTotal + (rem >> 3) * kHipWidth + d0 + (rem & 7)];
        }
    }
    __syncthreads();

#pragma unroll
    for (int s = 0; s < kHipStreams; ++s) {
        const int n = s * kHipWidth + d0 + hw;
        using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
        const v4u32 pv = __builtin_nontemporal_load(
            reinterpret_cast<const v4u32*>(up_codes + (std::size_t) n * kHipRank) + hl);
        const std::uint32_t ws[4] = {pv[0], pv[1], pv[2], pv[3]};
        float wf[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const std::uint32_t p = ws[q];
            hip_e4m3x4_to_f32(p, wf[q * 4 + 0], wf[q * 4 + 1], wf[q * 4 + 2], wf[q * 4 + 3]);
        }
        const float scale = hip_bf16_to_f32(up_scales[n]);
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float4* lp = reinterpret_cast<const float4*>(&s_lo[ti][hl][0]);
            const float4 l0 = lp[0], l1 = lp[1], l2 = lp[2], l3 = lp[3];
            float a = wf[0] * l0.x;
            a = fmaf(wf[1], l0.y, a);  a = fmaf(wf[2], l0.z, a);  a = fmaf(wf[3], l0.w, a);
            a = fmaf(wf[4], l1.x, a);  a = fmaf(wf[5], l1.y, a);  a = fmaf(wf[6], l1.z, a);  a = fmaf(wf[7], l1.w, a);
            a = fmaf(wf[8], l2.x, a);  a = fmaf(wf[9], l2.y, a);  a = fmaf(wf[10], l2.z, a); a = fmaf(wf[11], l2.w, a);
            a = fmaf(wf[12], l3.x, a); a = fmaf(wf[13], l3.y, a); a = fmaf(wf[14], l3.z, a); a = fmaf(wf[15], l3.w, a);
            const float sum = hw16_sum(a);
            if (hl == 0) {
                const float x = hip_bf16_to_f32(NT > 0 ? s_xn[ti][s][hw] : xn[(std::size_t) (t0 + ti) * kHipTotal + n]);
                s_g[ti][s][hw] = x * hip_sigmoid(sum * scale);
            }
        }
    }
    __syncthreads();

    if (tid < nt * COLS) {
        const int ti = tid >> 3;
        const int dd = tid & 7;
        const float sum = s_g[ti][0][dd] + s_g[ti][1][dd] + s_g[ti][2][dd] + s_g[ti][3][dd];
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + dd] = 0.25f * sum;
    }
    if constexpr (NT >= 2 && NT <= 8) {
        if (xq_out != nullptr) {
            __shared__ int s_q8_last;
            __threadfence();
            __syncthreads();
            const int qb = (int) blockIdx.x >> 2;
            if (tid == 0) {
                const unsigned prev =
                    __hip_atomic_fetch_add(&g_hip_q8_cnt[qb], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
                s_q8_last = (prev == 3u) ? 1 : 0;
                if (prev == 3u) {
                    __hip_atomic_store(&g_hip_q8_cnt[qb], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                }
            }
            __syncthreads();
            if (s_q8_last) {
                const int warp = tid >> 5;
                const int lane = tid & 31;
                for (int ti = warp; ti < nt; ti += 4) {
                    const volatile float* vm = mixed_out + (std::size_t) (t0 + ti) * kHipWidth;
                    const float xi = vm[qb * 32 + lane];
                    float amax = fabsf(xi);
                    float sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    }
                    const float d = q8_1_finite(amax / 127.0f);
                    const std::int8_t q = q8_1_quant(xi, d, amax);
                    HipQ81Block* dst = xq_out + (std::size_t) (t0 + ti) * (kHipWidth / 32) + qb;
                    dst->qs[lane] = q;
                    if (lane == 0) dst->ds = q8_1_ds(d, sum);
                }
            }
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ std::uint32_t hip_f32x2_to_bf16x2_exact(float f0, float f1) {
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
}
#endif

template <int NT>
__global__ void __launch_bounds__(256, 4)
hip_hc_down_inject_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ w_inject,
                                     float* __restrict__ lo_part,
                                     float* __restrict__ inject_out,
                                     int T) {
    using v8bf16 = short __attribute__((ext_vector_type(8)));
    using v8f32  = float __attribute__((ext_vector_type(8)));
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT ? (T - t0) : kHipTileT) : NT;
    const int b = (int) blockIdx.x;
    constexpr int kDownBlocks = (kHipRank / 16) * kHipDownKSplit;

    if (b < kDownBlocks) {
        __shared__ float s_part[8][kArr][16];
        const int row0 = (b / kHipDownKSplit) * 16;
        const int ks = b % kHipDownKSplit;
        constexpr int kWarpK = kHipTotal / (kHipDownKSplit * 8);
        const int l_row = lane & 15;
        const int l_hk = (lane >> 4) * 8;
        const int k_base = (ks * 8 + warp) * kWarpK;
        const std::uint8_t* wptr = down_codes + (std::size_t) (row0 + l_row) * kHipTotal + k_base + l_hk;
        const std::uint16_t* xptr =
            (l_row < nt) ? (xn + (std::size_t) (t0 + l_row) * kHipTotal + k_base + l_hk) : nullptr;
        v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int kk = 0; kk < kWarpK; kk += 16) {
            const std::uint64_t pk64 = __builtin_nontemporal_load(reinterpret_cast<const std::uint64_t*>(wptr + kk));
            const std::uint32_t pk_x = (std::uint32_t) pk64;
            const std::uint32_t pk_y = (std::uint32_t) (pk64 >> 32);
            const auto f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, false);
            const auto f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, true);
            const auto f45 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, false);
            const auto f67 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, true);
            std::uint32_t ab[4];
            ab[0] = hip_f32x2_to_bf16x2_exact(f01[0], f01[1]);
            ab[1] = hip_f32x2_to_bf16x2_exact(f23[0], f23[1]);
            ab[2] = hip_f32x2_to_bf16x2_exact(f45[0], f45[1]);
            ab[3] = hip_f32x2_to_bf16x2_exact(f67[0], f67[1]);
            v8bf16 va, vb;
            __builtin_memcpy(&va, ab, 16);
            uint4 xp = xptr ? *reinterpret_cast<const uint4*>(xptr + kk) : make_uint4(0u, 0u, 0u, 0u);
            __builtin_memcpy(&vb, &xp, 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
        }
        if (l_row < nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) s_part[warp][l_row][l_hk + i] = acc[i];
        }
        __syncthreads();
        if (tid < nt * 16) {
            const int ti = tid >> 4;
            const int dd = tid & 15;
            const float s = s_part[0][ti][dd] + s_part[1][ti][dd] + s_part[2][ti][dd] + s_part[3][ti][dd]
                          + s_part[4][ti][dd] + s_part[5][ti][dd] + s_part[6][ti][dd] + s_part[7][ti][dd];
            lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + (row0 + dd)] = s;
        }
    } else {
        __shared__ float s_wsum[kArr][8];
        const int row = b - kDownBlocks;
        if (w_inject == nullptr || row >= kHipStreams) return;
        float acc[kArr];
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) acc[ti] = 0.0f;
        const uint4* w8 = reinterpret_cast<const uint4*>(w_inject + (std::size_t) row * kHipTotal);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 256;
            const uint4 wp = w8[j];
            const float wf0 = hip_bf16_to_f32((std::uint16_t) (wp.x & 0xffffu));
            const float wf1 = hip_bf16_to_f32((std::uint16_t) (wp.x >> 16));
            const float wf2 = hip_bf16_to_f32((std::uint16_t) (wp.y & 0xffffu));
            const float wf3 = hip_bf16_to_f32((std::uint16_t) (wp.y >> 16));
            const float wf4 = hip_bf16_to_f32((std::uint16_t) (wp.z & 0xffffu));
            const float wf5 = hip_bf16_to_f32((std::uint16_t) (wp.z >> 16));
            const float wf6 = hip_bf16_to_f32((std::uint16_t) (wp.w & 0xffffu));
            const float wf7 = hip_bf16_to_f32((std::uint16_t) (wp.w >> 16));
            const int k = j * 8;
#pragma unroll
            for (int ti = 0; ti < kArr; ++ti) {
                if (NT == 0 && ti >= nt) break;
                const uint4 xp = *reinterpret_cast<const uint4*>(xn + (std::size_t) (t0 + ti) * kHipTotal + k);
                float a = acc[ti];
                a = fmaf(wf0, hip_bf16_to_f32((std::uint16_t) (xp.x & 0xffffu)), a);
                a = fmaf(wf1, hip_bf16_to_f32((std::uint16_t) (xp.x >> 16)), a);
                a = fmaf(wf2, hip_bf16_to_f32((std::uint16_t) (xp.y & 0xffffu)), a);
                a = fmaf(wf3, hip_bf16_to_f32((std::uint16_t) (xp.y >> 16)), a);
                a = fmaf(wf4, hip_bf16_to_f32((std::uint16_t) (xp.z & 0xffffu)), a);
                a = fmaf(wf5, hip_bf16_to_f32((std::uint16_t) (xp.z >> 16)), a);
                a = fmaf(wf6, hip_bf16_to_f32((std::uint16_t) (xp.w & 0xffffu)), a);
                a = fmaf(wf7, hip_bf16_to_f32((std::uint16_t) (xp.w >> 16)), a);
                acc[ti] = a;
            }
        }
#pragma unroll
        for (int ti = 0; ti < kArr; ++ti) {
            if (NT == 0 && ti >= nt) break;
            const float ws = hip_warp32_sum(acc[ti]);
            if (lane == 0) s_wsum[ti][warp] = ws;
        }
        __syncthreads();
        if (tid < nt) {
            const float s = s_wsum[tid][0] + s_wsum[tid][1] + s_wsum[tid][2] + s_wsum[tid][3]
                          + s_wsum[tid][4] + s_wsum[tid][5] + s_wsum[tid][6] + s_wsum[tid][7];
            inject_out[(std::size_t) (t0 + tid) * kHipStreams + row] = s;
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 4)
hip_hc_up_mix_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn,
                                const float* __restrict__ lo_part,
                                const std::uint16_t* __restrict__ down_scales,
                                const std::uint8_t* __restrict__ up_codes,
                                const std::uint16_t* __restrict__ up_scales,
                                float* __restrict__ mixed_out,
                                int T) {
    using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
    using v8f32 = float __attribute__((ext_vector_type(8)));
    constexpr int COLS = 16;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT;
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT;
    const int nt = (NT > 0) ? NT : min(kHipTileT, T - t0);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    __shared__ __align__(16) std::uint16_t s_lo_f16[kArr][kHipRank];
    __shared__ float s_part[kHipStreams][kArr][COLS];
    __shared__ float s_g[kArr][kHipStreams][COLS];

    const float dscale = hip_bf16_to_f32(down_scales[tid]) * 0.25f;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        float s = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kHipDownKSplit; ++ks) {
            s += lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + tid];
        }
        const float z = s * dscale;
        const __half h = __float2half_rn(z * hip_sigmoid(z));
        s_lo_f16[ti][tid] = __half_as_ushort(h);
    }
    __syncthreads();

    const int s = warp & 3;
    const int kh = warp >> 2;
    const std::uint8_t* wptr = up_codes + (std::size_t) (s * kHipWidth + d0 + l_row) * kHipRank + kh * 128 + l_hk;
    v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int kk = 0; kk < 128; kk += 16) {
        const std::uint64_t pk64 = __builtin_nontemporal_load(reinterpret_cast<const std::uint64_t*>(wptr + kk));
        const std::uint32_t pk_x = (std::uint32_t) pk64;
        const std::uint32_t pk_y = (std::uint32_t) (pk64 >> 32);
        const auto f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, false);
        const auto f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, true);
        const auto f45 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, false);
        const auto f67 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, true);
        __half2 h2[4];
        h2[0] = __floats2half2_rn(f01[0], f01[1]);
        h2[1] = __floats2half2_rn(f23[0], f23[1]);
        h2[2] = __floats2half2_rn(f45[0], f45[1]);
        h2[3] = __floats2half2_rn(f67[0], f67[1]);
        v8f16 va, vb;
        __builtin_memcpy(&va, h2, 16);
        uint4 lp = (l_row < nt)
                       ? *reinterpret_cast<const uint4*>(&s_lo_f16[l_row][kh * 128 + kk + l_hk])
                       : make_uint4(0u, 0u, 0u, 0u);
        __builtin_memcpy(&vb, &lp, 16);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
    }
    if (kh == 1 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) s_part[s][l_row][l_hk + i] = acc[i];
    }
    __syncthreads();
    if (kh == 0 && l_row < nt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dd = l_hk + i;
            const int n = s * kHipWidth + d0 + dd;
            const float sum = acc[i] + s_part[s][l_row][dd];
            const float scale = hip_bf16_to_f32(up_scales[n]);
            const float x = hip_bf16_to_f32(xn[(std::size_t) (t0 + l_row) * kHipTotal + n]);
            s_g[l_row][s][dd] = x * hip_sigmoid(sum * scale);
        }
    }
    __syncthreads();
    if (tid < nt * COLS) {
        const int ti = tid / COLS;
        const int dd = tid - ti * COLS;
        const float sum = s_g[ti][0][dd] + s_g[ti][1][dd] + s_g[ti][2][dd] + s_g[ti][3][dd];
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + dd] = 0.25f * sum;
    }
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_down_inject_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn,
                                     const std::uint8_t* __restrict__ down_codes,
                                     const std::uint16_t* __restrict__ w_inject,
                                     float* __restrict__ lo_part,
                                     float* __restrict__ inject_out,
                                     int T) {
    (void) xn; (void) down_codes; (void) w_inject; (void) lo_part; (void) inject_out; (void) T;
}

template <int NT>
__global__ void __launch_bounds__(256)
hip_hc_up_mix_wmma_gfx11_kernel(const std::uint16_t* __restrict__ xn,
                                const float* __restrict__ lo_part,
                                const std::uint16_t* __restrict__ down_scales,
                                const std::uint8_t* __restrict__ up_codes,
                                const std::uint16_t* __restrict__ up_scales,
                                float* __restrict__ mixed_out,
                                int T) {
    (void) xn; (void) lo_part; (void) down_scales; (void) up_codes; (void) up_scales; (void) mixed_out; (void) T;
}

template <int NT>
void launch_hip_down_up(const HipScratch& sc, const HipFp8Copy& down, const HipFp8Copy& up,
                        const HcFusedArgs& a, int n_tiles, cudaStream_t stream) {
    if (sc.is_gfx12) {
        const unsigned down_blocks =
            (unsigned) ((kHipRank / 16) * kHipDownKSplit + (a.w_inject != nullptr ? kHipStreams : 0));
        hip_hc_down_inject_wmma_gfx12_kernel<NT><<<dim3(down_blocks, (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
            sc.xn, down.codes, a.w_inject, sc.lo_part, a.w_inject != nullptr ? a.inject_out : nullptr, a.T);
        hip_hc_up_mix_wmma_gfx12_kernel<NT><<<dim3((unsigned) (kHipWidth / 16), (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
            sc.xn, sc.lo_part, down.scales, up.codes, up.scales, a.mixed, a.T);
        return;
    }
    // On gfx11, the SIMT fast kernels avoid 16x16x16 WMMA zero-column waste and
    // bank-conflicted LDS LUTs, while preserving bit-exact invariance across all T.
    (void) sc.is_gfx11;
    const unsigned down_blocks = (unsigned) (kHipRank + (a.w_inject != nullptr ? kHipStreams : 0));
    hip_hc_down_inject_fast_kernel<NT><<<dim3(down_blocks, (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
        sc.xn, down.codes, down.scales, a.w_inject, sc.lo, a.w_inject != nullptr ? a.inject_out : nullptr, a.T);
    if constexpr (NT == 1) {
        hip_hc_up_mix_t1_q8_kernel<<<dim3((unsigned) (kHipWidth / 8), 1u, 1u), dim3(128u), 0, stream>>>(
            sc.xn, sc.lo, up.codes, up.scales, a.mixed, reinterpret_cast<HipQ81Block*>(a.xq));
    } else {
        HipQ81Block* xq_ptr = (NT >= 2 && NT <= 8 && n_tiles == 1) ? reinterpret_cast<HipQ81Block*>(a.xq) : nullptr;
        hip_hc_up_mix_fast_kernel<NT><<<dim3((unsigned) (kHipWidth / 8), (unsigned) n_tiles, 1u), dim3(128u), 0, stream>>>(
            sc.xn, sc.lo, up.codes, up.scales, a.mixed, xq_ptr, a.T);
    }
}

}  // namespace

void hc_fp8_mix_register(const void* w, const std::uint8_t* codes, const std::uint16_t* scales) {
    (void) ensure_hip_scratch();
    std::lock_guard<std::mutex> lock(g_hip_mu);
    g_hip_copies[w] = HipFp8Copy{codes, scales};
}

bool hc_fp8_mix_has(const void* w) {
    std::lock_guard<std::mutex> lock(g_hip_mu);
    return g_hip_copies.count(w) != 0;
}

bool hc_fp8_mix_read(const HcFusedArgs& a, void* stream_) {
    HipFp8Copy down{}, up{};
    {
        std::lock_guard<std::mutex> lock(g_hip_mu);
        const auto d = g_hip_copies.find(a.w_down);
        const auto u = g_hip_copies.find(a.w_up);
        if (d == g_hip_copies.end() || u == g_hip_copies.end()) return false;
        down = d->second;
        up = u->second;
    }
    if (a.T < 1 || a.T > kHipMaxCols || a.n_embd != kHipWidth || (a.apply && a.inj_prev == nullptr) ||
        (a.c_parts != nullptr && (a.c_k < 1 || a.c_k > kHipMaxParts)) ||
        (a.w_inject != nullptr && a.inject_out == nullptr)) {
        basalt::log::error("basalt", "hc_fp8_mix (HIP): invalid read (%d tokens at width %d)", a.T, a.n_embd);
        std::abort();
    }
    const HipScratch sc = ensure_hip_scratch();
    const cudaStream_t stream = (cudaStream_t) stream_;
    HipInputs in{};
    in.R = a.R;
    in.R_out = a.R_out;
    in.bo = a.bo_prev;
    in.c_parts = a.c_parts;
    in.c_w = a.c_w;
    in.c_shared = a.c_shared;
    in.c_k = a.c_k;
    in.inj_prev = a.inj_prev;
    in.w_norm = a.w_norm;
    in.eps = a.eps;
    in.T = a.T;
    in.mode = !a.apply ? 0 : (a.c_parts != nullptr ? 2 : 1);

    (void) cudaGetLastError();
    const int n_tiles = (a.T + kHipTileT - 1) / kHipTileT;
    if (a.T == 1 && sc.is_gfx11) {
        static int fused_grid[64] = {};
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (dev >= 0 && dev < 64 && fused_grid[dev] == 0) {
            cudaDeviceProp prop{};
            int max_active = 0;
            if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
                cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_active, hip_hc_combine_down_inject_t1_kernel, 256, 0) == cudaSuccess &&
                max_active >= 1 && prop.multiProcessorCount >= kHipStreams) {
                const int cap = prop.multiProcessorCount * (max_active > 4 ? 4 : max_active);
                fused_grid[dev] = cap < (kHipRank + kHipStreams) ? cap : (kHipRank + kHipStreams);
            } else {
                fused_grid[dev] = -1;
            }
        }
        if (dev >= 0 && dev < 64 && fused_grid[dev] >= kHipStreams) {
            const int down_blocks = kHipRank + (a.w_inject != nullptr ? kHipStreams : 0);
            const unsigned g = (unsigned) (fused_grid[dev] < down_blocks ? fused_grid[dev] : down_blocks);
            hip_hc_combine_down_inject_t1_kernel<<<dim3(g, 1u, 1u), dim3(256u), 0, stream>>>(
                in, sc.xn, down.codes, down.scales, a.w_inject, up.codes, up.scales, sc.lo,
                a.w_inject != nullptr ? a.inject_out : nullptr, a.mixed,
                reinterpret_cast<HipQ81Block*>(a.xq), down_blocks);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    hip_hc_combine_norm_kernel<<<dim3(kHipStreams, (unsigned) a.T, 1u), dim3(256u), 0, stream>>>(in, sc.xn);
    switch (a.T) {
        case 1: launch_hip_down_up<1>(sc, down, up, a, n_tiles, stream); break;
        case 2: launch_hip_down_up<2>(sc, down, up, a, n_tiles, stream); break;
        case 3: launch_hip_down_up<3>(sc, down, up, a, n_tiles, stream); break;
        case 4: launch_hip_down_up<4>(sc, down, up, a, n_tiles, stream); break;
        case 5: launch_hip_down_up<5>(sc, down, up, a, n_tiles, stream); break;
        case 6: launch_hip_down_up<6>(sc, down, up, a, n_tiles, stream); break;
        case 7: launch_hip_down_up<7>(sc, down, up, a, n_tiles, stream); break;
        case 8: launch_hip_down_up<8>(sc, down, up, a, n_tiles, stream); break;
        default: launch_hip_down_up<0>(sc, down, up, a, n_tiles, stream); break;
    }
    if (a.xq != nullptr && (sc.is_gfx12 || a.T < 1 || a.T > 8)) native_quantize_q8_1(a.mixed, a.xq, a.n_embd, a.T, stream);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::kernels
