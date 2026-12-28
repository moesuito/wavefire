// src/prefill/q8_gemm.cu - see include/basalt/prefill/q8_gemm.hpp.
// Blackwell TMA + int8 tensor-core GEMM for block-32 Q8_0 matrices in planes:
// - Large shapes (>= 12 waves at 128x128): 16-warp unified 128x128 double-buffered TMA kernel (70 KiB SMEM, 128 regs, 0 spills).
// - Smaller / narrower shapes: 2-CTA/SM warp-specialized 64x64 TMA kernel (35 KiB SMEM, ldmatrix.x4 A & B, 0 spills).
// - Quantizer: vectorized 128-element warp quantizer (4 blocks of 32 floats per warp via float4/char4).
#include "basalt/prefill/q8_gemm.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>

namespace basalt::prefill::q8 {
namespace {

size_t pad16(size_t n) { return (n + 15) & ~size_t(15); }

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ rm, int64_t rows, int64_t nb,
                                        uint16_t* __restrict__ cm, int64_t ld) {
    const int64_t r = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t b = blockIdx.y;
    if (r >= ld || b >= nb) return;
    cm[b * ld + r] = (r < rows) ? rm[r * nb + b] : (uint16_t) 0;
}

template <int Kind>
__global__ void q8_quantize_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                   int8_t* __restrict__ codes, float* __restrict__ scales, int64_t sld) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (r >= rows || b >= nb) return;
    const int64_t idx = r * ld + b * 32 + lane;
    float v = 0.0f;
    if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[idx];
    else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[idx]);
    else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[idx]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax / 127.0f;
    const float inv = d > 0.0f ? 127.0f / amax : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * inv)));
    codes[r * cols + b * 32 + lane] = (int8_t) q;
    if (lane == 0) scales[b * sld + r] = d;
}

__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t cols,
                                 int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t, int64_t sld) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (b >= nb) return;
    if (r >= rows) {
        if (r < sld && lane == 0) scales_t[b * sld + r] = 0;
        return;
    }
    const uint8_t* blk = blocks + ((row0 + r) * nb + b) * 34;
    if (lane == 0) scales_t[b * sld + r] = *reinterpret_cast<const uint16_t*>(blk);
    codes[r * cols + b * 32 + lane] = reinterpret_cast<const int8_t*>(blk + 2)[lane];
}

using v2i32 = int32_t __attribute__((ext_vector_type(2)));
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 load_i8_16(
    const int8_t* __restrict__ src, int64_t gr, int64_t max_rows, int64_t gk, int64_t w_cols, bool fast_k) {
    if (gr >= max_rows) return make_uint4(0, 0, 0, 0);
    if (fast_k) return *reinterpret_cast<const uint4*>(src + gr * w_cols + gk);
    uint4 v = make_uint4(0, 0, 0, 0);
    int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        vp[j] = (gk + j < w_cols) ? src[gr * w_cols + gk + j] : (int8_t) 0;
    }
    return v;
}

__device__ __forceinline__ void store_q8_epi(
    float* __restrict__ dst, int64_t ld_dst, int epi, int64_t t, int64_t r, float v) {
    const int64_t idx = t * ld_dst + r;
    if (epi == (int) Epilogue::Store) dst[idx] = v;
    else if (epi == (int) Epilogue::Add) dst[idx] += v;
    else reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
}

// Dual-arch (gfx11 / gfx12) Wave32 INT8 WMMA block-32 Q8_0 GEMM.
// <64,64>:  128T (2x2 warps, 32x32/warp), BK=64.
// <128,64>: 256T (4x2 warps, 32x32/warp), BK=64.
// <128,128>: 256T (4x2 warps, 32x64/warp), BK=64, kGroupN=8 MALL swizzle, streamed nj to stay <=192 VGPRs.
template <int BM, int BN>
__global__ __launch_bounds__(BM * 2, (BM == 128 && BN == 128) ? 4 : 2) void q8_gemm_wmma_kernel(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ ws_t, int64_t w_rows, int64_t w_cols,
    int64_t w_sld, const int8_t* __restrict__ a, const float* __restrict__ as_t, int64_t rows, int64_t a_sld,
    float* __restrict__ dst, int64_t ld_dst, int epi) {
    constexpr int kThreads = BM * 2;  // 128 for BM=64, 256 for BM=128
    constexpr int kWn = BN / 32;      // 2 for BN=64 (32/warp), 4 for BN=128 (64/warp)
    // 72B stride = 18 banks -> zero bank conflicts for 16-row ds_read_b64 on gfx12.
    constexpr int kLdsStride = 72;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;  // 0..1 (BM=64) or 0..3 (BM=128)
    const int wn = warp & 1;   // 0..1

    int bx = (int) blockIdx.x;
    int by = (int) blockIdx.y;
    if constexpr (BM == 128 && BN == 128) {
        constexpr int kGroupN = 8;
        const int num_n = (int) gridDim.x;
        const int num_m = (int) gridDim.y;
        const int linear = by * num_n + bx;
        const int grp_tiles = kGroupN * num_m;
        const int grp = linear / grp_tiles;
        const int rem = linear - grp * grp_tiles;
        const int n_base = grp * kGroupN;
        const int n_width = min(kGroupN, num_n - n_base);
        by = rem / n_width;
        bx = n_base + (rem - by * n_width);
    }

    const int64_t m0 = (int64_t) by * BM;
    const int64_t n0 = (int64_t) bx * BN;

    alignas(16) __shared__ int8_t sa[BM][kLdsStride];
    alignas(16) __shared__ int8_t sw[BN][kLdsStride];
    alignas(16) __shared__ float s_as[2][BM];
    alignas(16) __shared__ float s_ws[2][BN];

    float acc[2][kWn][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < kWn; ++nj)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][nj][i] = 0.0f;

    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0 = (lane >> 4) * 8;

    // Prefetch K=64 tile into registers.
    auto prefetch_a = [&](int64_t k0, uint4& p0, uint4& p1) {
        const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
        const int c0 = tid;
        const int c1 = kThreads + tid;
        p0 = load_i8_16(a, m0 + (c0 >> 2), rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
        p1 = load_i8_16(a, m0 + (c1 >> 2), rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
    };
    auto prefetch_w = [&](int64_t k0, uint4& p0, uint4& p1) {
        const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
        if constexpr (BN == BM) {
            const int c0 = tid;
            const int c1 = kThreads + tid;
            p0 = load_i8_16(w, n0 + (c0 >> 2), w_rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
            p1 = load_i8_16(w, n0 + (c1 >> 2), w_rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
        } else {
            p0 = load_i8_16(w, n0 + (tid >> 2), w_rows, k0 + (tid & 3) * 16, w_cols, fast_k);
            p1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto store_a = [&](uint4 p0, uint4 p1) {
        const int c0 = tid;
        const int c1 = kThreads + tid;
        *reinterpret_cast<uint4*>(&sa[c0 >> 2][(c0 & 3) * 16]) = p0;
        *reinterpret_cast<uint4*>(&sa[c1 >> 2][(c1 & 3) * 16]) = p1;
    };
    auto store_w = [&](uint4 p0, uint4 p1) {
        if constexpr (BN == BM) {
            const int c0 = tid;
            const int c1 = kThreads + tid;
            *reinterpret_cast<uint4*>(&sw[c0 >> 2][(c0 & 3) * 16]) = p0;
            *reinterpret_cast<uint4*>(&sw[c1 >> 2][(c1 & 3) * 16]) = p1;
        } else {
            *reinterpret_cast<uint4*>(&sw[tid >> 2][(tid & 3) * 16]) = p0;
        }
    };

    uint4 pa0, pa1, pw0, pw1;
    prefetch_a(0, pa0, pa1);
    prefetch_w(0, pw0, pw1);

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        store_a(pa0, pa1);
        store_w(pw0, pw1);

        const int64_t b0 = k0 >> 5;
        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
        {
            const int kb_a = tid / BM;
            const int lm = tid - kb_a * BM;
            const int64_t gt = m0 + lm;
            s_as[kb_a][lm] = (kb_a < nkb && gt < rows) ? as_t[(b0 + kb_a) * a_sld + gt] : 0.0f;
        }
        if (tid < 2 * BN) {
            const int kb_w = tid / BN;
            const int ln = tid - kb_w * BN;
            const int64_t gr = n0 + ln;
            s_ws[kb_w][ln] = (kb_w < nkb && gr < w_rows)
                                 ? basalt::kernels::f32_from_f16(ws_t[(b0 + kb_w) * w_sld + gr])
                                 : 0.0f;
        }
        __syncthreads();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            prefetch_a(knext, pa0, pa1);
            prefetch_w(knext, pw0, pw1);
        }

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (kb == 1 && nkb < 2) break;
            if constexpr (kWn == 2) {
                v8i32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8i32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kb * 32 + kh * 16;
                    const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, d00, false);
                    d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, d01, false);
                    d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, d10, false);
                    d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, d11, false);
                }
                const float ws0 = s_ws[kb][wn * 32 + 0  + d_col];
                const float ws1 = s_ws[kb][wn * 32 + 16 + d_col];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int ri = d_r0 + i;
                    const float as0 = s_as[kb][wm * 32 + 0  + ri];
                    const float as1 = s_as[kb][wm * 32 + 16 + ri];
                    acc[0][0][i] = fmaf((float) d00[i], as0 * ws0, acc[0][0][i]);
                    acc[0][1][i] = fmaf((float) d01[i], as0 * ws1, acc[0][1][i]);
                    acc[1][0][i] = fmaf((float) d10[i], as1 * ws0, acc[1][0][i]);
                    acc[1][1][i] = fmaf((float) d11[i], as1 * ws1, acc[1][1][i]);
                }
            } else {
                // kWn == 4 (BN=128): hoist A fragments across nj=0..3 and stream d0/d1 to keep VGPRs low.
                const v2i32 a00 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 0  + l_hk]);
                const v2i32 a10 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 0  + l_hk]);
                const v2i32 a01 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][kb * 32 + 16 + l_hk]);
                const v2i32 a11 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][kb * 32 + 16 + l_hk]);
#pragma unroll
                for (int nj = 0; nj < kWn; ++nj) {
                    v8i32 d0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    v8i32 d1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    const int nr = wn * 64 + nj * 16;
                    const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[nr + l_row][kb * 32 + 0  + l_hk]);
                    const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[nr + l_row][kb * 32 + 16 + l_hk]);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a00, true, b0, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a10, true, b0, d1, false);
                    d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a01, true, b1, d0, false);
                    d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a11, true, b1, d1, false);
                    const float ws = s_ws[kb][nr + d_col];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int ri = d_r0 + i;
                        acc[0][nj][i] = fmaf((float) d0[i], s_as[kb][wm * 32 + 0  + ri] * ws, acc[0][nj][i]);
                        acc[1][nj][i] = fmaf((float) d1[i], s_as[kb][wm * 32 + 16 + ri] * ws, acc[1][nj][i]);
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < kWn; ++nj) {
        const int64_t r = n0 + wn * (kWn * 16) + nj * 16 + d_col;
        if (r >= w_rows) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (t < rows) {
                    store_q8_epi(dst, ld_dst, epi, t, r, acc[mi][nj][i]);
                }
            }
        }
    }
}

// Native gfx12 128x128x64 2-stage double-buffered INT8 WMMA kernel with kGroupN=8 MALL swizzle.
// 256 threads (4x2 warps -> 32x64 per warp), ~38 KiB LDS, 1 __syncthreads() per K=64 step.
__global__ __launch_bounds__(256) void q8_gemm_wmma_gfx12_kernel(
    const int8_t* __restrict__ w, const uint16_t* __restrict__ ws_t, int64_t w_rows, int64_t w_cols, int64_t w_sld,
    const int8_t* __restrict__ a, const float* __restrict__ as_t, int64_t rows, int64_t a_sld,
    float* __restrict__ dst, int64_t ld_dst, int epi) {
    constexpr int kGroupN = 8;
    const int gx = (int) gridDim.x;
    const int gy = (int) gridDim.y;
    const int linear = (int) blockIdx.y * gx + (int) blockIdx.x;
    const int group_size = kGroupN * gy;
    const int gid = linear / group_size;
    const int rem = linear - gid * group_size;
    const int n0_blk = gid * kGroupN;
    const int n_in_g = min(kGroupN, gx - n0_blk);
    const int bx = n0_blk + (rem % n_in_g);
    const int by = rem / n_in_g;

    const int64_t n0 = (int64_t) bx * 128;
    const int64_t m0 = (int64_t) by * 128;
    if (n0 >= w_rows || m0 >= rows) return;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;   // 0..3 -> 32 rows each
    const int wn = warp & 1;    // 0..1 -> 64 cols each
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    // Single-buffered LDS (19,456 B <= 32 KiB -> 2 WGs/CU on gfx12) with register prefetch overlapped with WMMA.
    alignas(16) __shared__ int8_t sa[128][68];
    alignas(16) __shared__ int8_t sw[128][68];
    alignas(16) __shared__ float  s_as[2][128];
    alignas(16) __shared__ float  s_ws[2][128];

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][nj][i] = 0.0f;

    const bool aligned_k = ((w_cols & 15) == 0);
    const int sc_kb = tid >> 7;
    const int sc_li = tid & 127;
    const int64_t sc_gt = m0 + sc_li;
    const int64_t sc_gr = n0 + sc_li;

    auto prefetch_tile = [&](int64_t k0, uint4& pa0, uint4& pa1, uint4& pw0, uint4& pw1, float& pas, float& pws) {
        const bool fast_k = (k0 + 64 <= w_cols) && aligned_k;
        const int c0 = tid;
        const int c1 = 256 + tid;
        pa0 = load_i8_16(a, m0 + (c0 >> 2), rows,   k0 + (c0 & 3) * 16, w_cols, fast_k);
        pa1 = load_i8_16(a, m0 + (c1 >> 2), rows,   k0 + (c1 & 3) * 16, w_cols, fast_k);
        pw0 = load_i8_16(w, n0 + (c0 >> 2), w_rows, k0 + (c0 & 3) * 16, w_cols, fast_k);
        pw1 = load_i8_16(w, n0 + (c1 >> 2), w_rows, k0 + (c1 & 3) * 16, w_cols, fast_k);
        const int64_t b0 = k0 >> 5;
        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
        pas = (sc_kb < nkb && sc_gt < rows) ? as_t[(b0 + sc_kb) * a_sld + sc_gt] : 0.0f;
        pws = (sc_kb < nkb && sc_gr < w_rows) ? basalt::kernels::f32_from_f16(ws_t[(b0 + sc_kb) * w_sld + sc_gr]) : 0.0f;
    };
    auto store_tile = [&](const uint4& pa0, const uint4& pa1, const uint4& pw0, const uint4& pw1, float pas, float pws) {
        const int c0 = tid;
        const int c1 = 256 + tid;
        *reinterpret_cast<uint4*>(&sa[c0 >> 2][(c0 & 3) * 16]) = pa0;
        *reinterpret_cast<uint4*>(&sa[c1 >> 2][(c1 & 3) * 16]) = pa1;
        *reinterpret_cast<uint4*>(&sw[c0 >> 2][(c0 & 3) * 16]) = pw0;
        *reinterpret_cast<uint4*>(&sw[c1 >> 2][(c1 & 3) * 16]) = pw1;
        s_as[sc_kb][sc_li] = pas;
        s_ws[sc_kb][sc_li] = pws;
    };

    uint4 pa0, pa1, pw0, pw1;
    float pas = 0.0f, pws = 0.0f;
    if (w_cols > 0) prefetch_tile(0, pa0, pa1, pw0, pw1, pas, pws);

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        store_tile(pa0, pa1, pw0, pw1, pas, pws);
        __syncthreads();
        const int64_t knext = k0 + 64;
        if (knext < w_cols) prefetch_tile(knext, pa0, pa1, pw0, pw1, pas, pws);

        const int nkb = (k0 + 32 < w_cols) ? 2 : 1;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            if (kb == 1 && nkb < 2) break;
            v8i32 d0[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
            v8i32 d1[4] = {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kb * 32 + kh * 16;
                const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const v2i32 b = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + nj * 16 + l_row][ks + l_hk]);
                    d0[nj] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b, d0[nj], false);
                    d1[nj] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b, d1[nj], false);
                }
            }
            float ws[4];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) ws[nj] = s_ws[kb][wn * 64 + nj * 16 + d_col];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float as0 = s_as[kb][wm * 32 + 0  + d_r0 + i];
                const float as1 = s_as[kb][wm * 32 + 16 + d_r0 + i];
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    acc[0][nj][i] = fmaf((float) d0[nj][i], as0 * ws[nj], acc[0][nj][i]);
                    acc[1][nj][i] = fmaf((float) d1[nj][i], as1 * ws[nj], acc[1][nj][i]);
                }
            }
        }
        if (knext < w_cols) __syncthreads();
    }

#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        if (r >= w_rows) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (t < rows) store_q8_epi(dst, ld_dst, epi, t, r, acc[mi][nj][i]);
            }
        }
    }
}

bool is_gfx12_device() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess && prop.major == 12) ? 1 : 0;
    return cached != 0;
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return pad16((size_t) rows * (size_t) cols) + (size_t)(cols / 32) * (size_t) act_scale_ld(rows) * sizeof(float);
}
float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + pad16((size_t) rows * (size_t) cols));
}
size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t)(cols / 32) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}
void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    const int64_t nb = cols / 32, ld = scale_plane_ld(rows);
    if (ld <= 0 || nb <= 0) return;
    dim3 grid((unsigned)((ld + 255) / 256), (unsigned) nb);
    transpose_scales_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(row_major, rows, nb, col_major, ld);
}
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t nb = cols / 32;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) rows);
    q8_quantize_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
}
void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    const int64_t nb = cols / 32;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) rows);
    if (bf16)
        q8_quantize_kernel<2><<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
    else
        q8_quantize_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, static_cast<int8_t*>(act), act_scales(act, rows, cols), act_scale_ld(rows));
}
void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t, void* stream) {
    const int64_t nb = cols / 32, sld = scale_plane_ld(rows);
    if (sld <= 0 || nb <= 0) return;
    dim3 grid((unsigned)((nb + 7) / 8), (unsigned) sld);
    from_q8_0_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, cols, codes, scales_t, sld);
}
void gemm(const int8_t* w, const uint16_t* w_scales_t, int64_t w_rows, int64_t w_cols, const void* act, int64_t rows,
          float* dst, int64_t ld_dst, Epilogue epi, void* stream) {
    if (rows <= 0 || w_rows <= 0) return;
    const auto* a = static_cast<const int8_t*>(act);
    const auto* as = reinterpret_cast<const float*>(reinterpret_cast<const uint8_t*>(act) + pad16((size_t) rows * (size_t) w_cols));
    const int64_t w_sld = scale_plane_ld(w_rows);
    const int64_t a_sld = act_scale_ld(rows);
    if (rows >= 128 && w_rows >= 128) {
        dim3 grid((unsigned)((w_rows + 127) / 128), (unsigned)((rows + 127) / 128));
        if (is_gfx12_device()) {
            q8_gemm_wmma_gfx12_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
        } else {
            q8_gemm_wmma_kernel<128, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(
                w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
        }
    } else if (rows >= 128) {
        dim3 grid((unsigned)((w_rows + 63) / 64), (unsigned)((rows + 127) / 128));
        q8_gemm_wmma_kernel<128, 64><<<grid, 256, 0, (cudaStream_t) stream>>>(
            w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
    } else {
        dim3 grid((unsigned)((w_rows + 63) / 64), (unsigned)((rows + 63) / 64));
        q8_gemm_wmma_kernel<64, 64><<<grid, 128, 0, (cudaStream_t) stream>>>(
            w, w_scales_t, w_rows, w_cols, w_sld, a, as, rows, a_sld, dst, ld_dst, (int) epi);
    }
}
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t rows, Epilogue epi, void* stream) {
    for (int i = 0; i < nseg; ++i)
        gemm(seg[i].w, seg[i].w_scales_t, seg[i].rows, w_cols, act, rows, seg[i].dst, seg[i].ld_dst, epi, stream);
}

}  // namespace basalt::prefill::q8
