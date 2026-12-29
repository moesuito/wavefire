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
// Where Wavefire's state differs from NInfer's, only the loads and stores at the boundary change: the residual R and
// the block output are FP32 rows (the block output may be the routed experts' combine, formed here), the injection
// coefficients are carried raw (gate 2 sigmoid(inj / 4) applied where read), the norm gain is the FP32 (1 + w), the
// normalized rows the epilogues read are a BF16 copy the combine writes, and the mixed rows are FP32.
#include "wavefire/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "wavefire/gpu/runtime.hpp"
#include "wavefire/kernels/native_mmvq.hpp"
#include "wavefire/kernels/q8_1_finite.hpp"
#include "wavefire/log.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace wavefire::kernels {
namespace {

constexpr int kHipWidth = 2048;
constexpr int kHipStreams = 4;
constexpr int kHipTotal = kHipWidth * kHipStreams;   // 8192
constexpr int kHipRank = 256;
constexpr int kHipMaxCols = 512;
constexpr int kHipMaxParts = 16;
constexpr int kHipTileT12 = 16;   // RDNA 4: a product holds sixteen columns, so a window past eight tokens is still one tile
constexpr int kHipDownKSplit = 4;

struct HipFp8Copy {
    const std::uint8_t* codes;
    const std::uint16_t* scales;
};

struct HipScratch {
    std::uint16_t* xn;   // [kHipMaxCols][kHipTotal] BF16
    float* lo_part;      // [kHipDownKSplit][kHipMaxCols][kHipRank] FP32 (split-K WMMA)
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
        const size_t part_bytes = (size_t) kHipDownKSplit * kHipMaxCols * kHipRank * sizeof(float);
        std::uint8_t* base = nullptr;
        if (cudaMalloc((void**) &base, xn_bytes + part_bytes) != cudaSuccess || base == nullptr) {
            wavefire::log::error("wavefire", "hc_fp8_mix (HIP): failed to allocate %zu bytes scratch",
                               xn_bytes + part_bytes);
            std::abort();
        }
        g_hip_scratch[dev].xn = reinterpret_cast<std::uint16_t*>(base);
        g_hip_scratch[dev].lo_part = reinterpret_cast<float*>(base + xn_bytes);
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

__device__ unsigned g_hip_q8_cnt[kHipWidth / 32];
__device__ unsigned g_hip_cn_done = 0u;
__device__ unsigned g_hip_dn_done = 0u;
__device__ unsigned g_hip_cn_exit = 0u;

__device__ __forceinline__ std::uint32_t hip_f32x2_to_bf16x2_exact(float f0, float f1) {
    return (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xffff0000u);
}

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
    constexpr int kArr = (NT > 0) ? NT : kHipTileT12;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int t0 = (int) blockIdx.y * kHipTileT12;
    const int nt = (NT == 0) ? ((T - t0) < kHipTileT12 ? (T - t0) : kHipTileT12) : NT;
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
        asm volatile("" : : "v"(acc[0]));   // the products read every lane: keep them out of the branch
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

// a q8_1 block of 32 values: its scale and sum, then the codes
struct HipQ81Block {
    half2 ds;
    std::int8_t qs[32];
};
static_assert(sizeof(HipQ81Block) == 36 && alignof(HipQ81Block) == 4);

// The up product of 32 mixed features a block, the gates and the mix of the four streams, and the mixed rows' q8_1 blocks
// (native_quantize_q8_1's arithmetic) in the same launch.
template <int NT>
__global__ void __launch_bounds__(256, 4)
hip_hc_up_mix_wmma_gfx12_kernel(const std::uint16_t* __restrict__ xn,
                                const float* __restrict__ lo_part,
                                const std::uint16_t* __restrict__ down_scales,
                                const std::uint8_t* __restrict__ up_codes,
                                const std::uint16_t* __restrict__ up_scales,
                                float* __restrict__ mixed_out,
                                HipQ81Block* __restrict__ xq,
                                int T) {
    using v8f16 = _Float16 __attribute__((ext_vector_type(8)));
    using v8f32 = float __attribute__((ext_vector_type(8)));
    constexpr int COLS = 32, TILES = COLS / 16, STEPS = 8;
    constexpr int kArr = (NT > 0) ? NT : kHipTileT12;
    const int d0 = (int) blockIdx.x * COLS;
    const int t0 = (int) blockIdx.y * kHipTileT12;
    const int nt = (NT > 0) ? NT : min(kHipTileT12, T - t0);
    if (nt <= 0) return;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    __shared__ __align__(16) std::uint16_t s_lo_f16[kArr][kHipRank];
    __shared__ float s_part[kHipStreams][kArr][COLS];
    __shared__ float s_g[kArr][kHipStreams][COLS];

    // the block's weights are asked for first and arrive while the rank vectors are formed
    const int s = warp & 3;
    const int kh = warp >> 2;
    std::uint64_t pk[TILES][STEPS];
#pragma unroll
    for (int h = 0; h < TILES; ++h) {
        const std::uint8_t* wptr = up_codes + (std::size_t) (s * kHipWidth + d0 + h * 16 + l_row) * kHipRank + kh * 128 + l_hk;
#pragma unroll
        for (int i = 0; i < STEPS; ++i) pk[h][i] = __builtin_nontemporal_load(reinterpret_cast<const std::uint64_t*>(wptr + i * 16));
    }

    const float dscale = hip_bf16_to_f32(down_scales[tid]) * 0.25f;
#pragma unroll
    for (int ti = 0; ti < kArr; ++ti) {
        if (NT == 0 && ti >= nt) break;
        float sum = 0.0f;
#pragma unroll
        for (int ks = 0; ks < kHipDownKSplit; ++ks) {
            sum += lo_part[((std::size_t) ks * kHipMaxCols + (std::size_t) (t0 + ti)) * kHipRank + tid];
        }
        const float z = sum * dscale;
        const __half h = __float2half_rn(z * hip_sigmoid(z));
        s_lo_f16[ti][tid] = __half_as_ushort(h);
    }
    __syncthreads();

    v8f16 vb[STEPS];
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const uint4 lp = (l_row < nt) ? *reinterpret_cast<const uint4*>(&s_lo_f16[l_row][kh * 128 + i * 16 + l_hk])
                                      : make_uint4(0u, 0u, 0u, 0u);
        __builtin_memcpy(&vb[i], &lp, 16);
    }
    v8f32 acc[TILES];
#pragma unroll
    for (int h = 0; h < TILES; ++h) {
        acc[h] = v8f32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < STEPS; ++i) {
            const std::uint32_t pk_x = (std::uint32_t) pk[h][i];
            const std::uint32_t pk_y = (std::uint32_t) (pk[h][i] >> 32);
            const auto f01 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, false);
            const auto f23 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_x, true);
            const auto f45 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, false);
            const auto f67 = __builtin_amdgcn_cvt_pk_f32_fp8(pk_y, true);
            __half2 h2[4];
            h2[0] = __floats2half2_rn(f01[0], f01[1]);
            h2[1] = __floats2half2_rn(f23[0], f23[1]);
            h2[2] = __floats2half2_rn(f45[0], f45[1]);
            h2[3] = __floats2half2_rn(f67[0], f67[1]);
            v8f16 va;
            __builtin_memcpy(&va, h2, 16);
            acc[h] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb[i], acc[h]);
        }
        asm volatile("" : : "v"(acc[h][0]));   // the products read every lane: keep them out of the branches
    }
    if (kh == 1 && l_row < nt) {
#pragma unroll
        for (int h = 0; h < TILES; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) s_part[s][l_row][h * 16 + l_hk + i] = acc[h][i];
    }
    __syncthreads();
    if (kh == 0 && l_row < nt) {
#pragma unroll
        for (int h = 0; h < TILES; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dd = h * 16 + l_hk + i;
                const int n = s * kHipWidth + d0 + dd;
                const float sum = acc[h][i] + s_part[s][l_row][dd];
                const float scale = hip_bf16_to_f32(up_scales[n]);
                const float x = hip_bf16_to_f32(xn[(std::size_t) (t0 + l_row) * kHipTotal + n]);
                s_g[l_row][s][dd] = x * hip_sigmoid(sum * scale);
            }
    }
    __syncthreads();
    // a warp a token
    for (int ti = warp; ti < nt; ti += 8) {
        const float v = 0.25f * (s_g[ti][0][lane] + s_g[ti][1][lane] + s_g[ti][2][lane] + s_g[ti][3][lane]);
        mixed_out[(std::size_t) (t0 + ti) * kHipWidth + d0 + lane] = v;
        if (xq != nullptr) {
            float amax = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            float sum = hip_warp32_sum(v);
            asm volatile("" : "+v"(sum));   // a shuffle reads every lane: keep it out of lane 0's branch
            const float d = q8_1_finite(amax / 127.0f);
            HipQ81Block& y = xq[(std::size_t) (t0 + ti) * (kHipWidth / 32) + (std::size_t) (d0 / 32)];
            y.qs[lane] = q8_1_quant(v, d, amax);
            if (lane == 0) y.ds = q8_1_ds(d, sum);
        }
    }
}

template <int NT>
void launch_hip_down_up(const HipScratch& sc, const HipFp8Copy& down, const HipFp8Copy& up,
                        const HcFusedArgs& a, int n_tiles, cudaStream_t stream) {
    const unsigned down_blocks =
        (unsigned) ((kHipRank / 16) * kHipDownKSplit + (a.w_inject != nullptr ? kHipStreams : 0));
    hip_hc_down_inject_wmma_gfx12_kernel<NT><<<dim3(down_blocks, (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
        sc.xn, down.codes, a.w_inject, sc.lo_part, a.w_inject != nullptr ? a.inject_out : nullptr, a.T);
    hip_hc_up_mix_wmma_gfx12_kernel<NT><<<dim3((unsigned) (kHipWidth / 32), (unsigned) n_tiles, 1u), dim3(256u), 0, stream>>>(
        sc.xn, sc.lo_part, down.scales, up.codes, up.scales, a.mixed, reinterpret_cast<HipQ81Block*>(a.xq), a.T);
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
        wavefire::log::error("wavefire", "hc_fp8_mix (HIP): invalid read (%d tokens at width %d)", a.T, a.n_embd);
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
    const int n_tiles = (a.T + kHipTileT12 - 1) / kHipTileT12;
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
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace wavefire::kernels
