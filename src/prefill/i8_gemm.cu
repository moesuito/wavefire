// src/prefill/i8_gemm.cu - see include/basalt/prefill/i8_gemm.hpp.
// Adapted from NInfer (Apache-2.0), src/ops/linear/kernels/fp8/fp8_a8_tma_mma.cuh, fp8_a8_mma_common.cuh and
// fp8_schedule.cuh (the row-scaled A8 TMA schedule): one producer warp streams 128-byte-swizzled TMA tiles of the
// activations and the weights through an mbarrier ring, the consumer warps ping-pong their ldmatrix fragments over the
// k32 steps of a stage and accumulate the whole K in registers; the token and row scales are applied once at the end.
// Here on the int8 mma (m16n8k32 s8, int32 accumulators: exact over any K the models have).
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/prefill/i8_rows.cuh"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/log.hpp"

#include <cmath>
#include <cstdlib>

namespace basalt::prefill::i8 {
namespace {

using v2i32 = int32_t __attribute__((ext_vector_type(2)));
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8i32 = int32_t __attribute__((ext_vector_type(8)));

size_t pad16(size_t n) { return (n + 15) & ~size_t(15); }

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int Kind>
__global__ void i8_quantize_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                   int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float amax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        amax = fmaxf(amax, fabsf(v));
    }
    amax = warp_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) sm[0] = amax;
    }
    __syncthreads();
    const float sc = row_scale(sm[0]);
    const float inv = row_inv(sm[0]);
    int8_t* cr = codes + r * cols;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (Kind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (Kind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        cr[c] = code(v, inv);
    }
    if (tid == 0) scales[r] = sc;
}

__device__ __forceinline__ void load_i8_tile_64(
    int8_t (&dst)[64][72], const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads load 64 rows x 64 bytes = 4096 bytes -> 2 x 16-byte chunks per thread.
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int chunk = p * 128 + tid;        // 0..255
        const int lr = chunk >> 2;              // 0..63
        const int lk = (chunk & 3) * 16;        // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        *reinterpret_cast<uint4*>(&dst[lr][lk]) = v;
    }
}

__device__ __forceinline__ void load_i8_tile_16(
    int8_t (&dst)[16][72], const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads load 16 rows x 64 bytes = 1024 bytes -> 8 bytes per thread (64 threads x 16B).
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
    if (tid < 64) {
        const int lr = tid >> 2;                // 0..15
        const int lk = (tid & 3) * 16;          // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        *reinterpret_cast<uint4*>(&dst[lr][lk]) = v;
    }
}

__device__ __forceinline__ void load_planes_tile_64(
    int8_t (&dst)[64][72], const uint8_t* __restrict__ wb, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 128 threads decode 64 rows x 2 blocks (32 bytes each) = 64x64 bytes in parallel.
    const int lr = tid >> 1;                    // 0..63
    const int hb = tid & 1;                     // 0..1
    const int64_t gr = row_base + lr;
    const int64_t gk = k0 + hb * 32;
    uint32_t* out32 = reinterpret_cast<uint32_t*>(&dst[lr][hb * 32]);
    if (gr < max_rows && gk < w_cols) {
        const int b = (int)(gk >> 5);
        const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
        basalt::kernels::i8p::Block blk;
        blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b, gr));
        blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b, gr));
        uint32_t q[8];
        basalt::kernels::i8p::codes(blk, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = q[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = 0;
    }
}

__device__ __forceinline__ void store_epilogue(
    void* __restrict__ dst, int64_t ld_dst, int epi, int64_t t, int64_t r, float v) {
    const int64_t idx = t * ld_dst + r;
    if (epi == (int) Epilogue::Store) reinterpret_cast<float*>(dst)[idx] = v;
    else if (epi == (int) Epilogue::Add) reinterpret_cast<float*>(dst)[idx] += v;
    else reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
}

// Native gfx1201 Wave32 INT8 WMMA v2 GEMM: BM=64, BN=64, BK=64, 4 warps (2x2), each warp computes 32x32.
template <bool Planes>
__global__ __launch_bounds__(128) void i8_gemm_wmma_64x64_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..1 (32 rows of M per warp)
    const int wn = warp & 1;       // 0..1 (32 cols of N per warp)

    const int64_t m0 = (int64_t) blockIdx.y * 64;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[64][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_64(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);

            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
        }
        __syncthreads();
    }

    // D layout: col = lane & 15, row = (lane >> 4) * 8 + i
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int nj = 0; nj < 2; ++nj) {
        const int64_t r = n0 + wn * 32 + nj * 16 + d_col;
        if (r >= w_rows) continue;
        const float ws = w_scales[r];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (t < tokens) {
                    const float v = (float) acc[mi][nj][i] * a_scales[t] * ws;
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
}

__device__ __forceinline__ void prefetch_i8_tile_128(
    uint4& v0, uint4& v1, const int8_t* __restrict__ src, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 256 threads load 128 rows x 64 bytes = 8192 bytes -> 2 x 16-byte chunks per thread.
    const bool fast_k = (k0 + 64 <= w_cols) && ((w_cols & 15) == 0);
    auto load_one = [&](int p) -> uint4 {
        const int chunk = p * 256 + tid;        // 0..511
        const int lr = chunk >> 2;              // 0..127
        const int lk = (chunk & 3) * 16;        // 0, 16, 32, 48
        const int64_t gr = row_base + lr;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (gr < max_rows) {
            if (fast_k) {
                v = *reinterpret_cast<const uint4*>(src + gr * w_cols + k0 + lk);
            } else {
                int8_t* vp = reinterpret_cast<int8_t*>(&v);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const int64_t gk = k0 + lk + j;
                    vp[j] = (gk < w_cols) ? src[gr * w_cols + gk] : 0;
                }
            }
        }
        return v;
    };
    v0 = load_one(0);
    v1 = load_one(1);
}


template <int Stride>
__device__ __forceinline__ void store_i8_tile_128(int8_t (&dst)[128][Stride], uint4 v0, uint4 v1, int tid) {
    const int c0 = tid;
    const int c1 = 256 + tid;
    *reinterpret_cast<uint4*>(&dst[c0 >> 2][(c0 & 3) * 16]) = v0;
    *reinterpret_cast<uint4*>(&dst[c1 >> 2][(c1 & 3) * 16]) = v1;
}

template <int Stride>
__device__ __forceinline__ void load_planes_tile_128(
    int8_t (&dst)[128][Stride], const uint8_t* __restrict__ wb, int64_t row_base, int64_t max_rows,
    int64_t k0, int64_t w_cols, int tid) {
    // 256 threads decode 128 rows x 2 blocks (32 bytes each) = 128x64 bytes in parallel.
    const int lr = tid >> 1;                    // 0..127
    const int hb = tid & 1;                     // 0..1
    const int64_t gr = row_base + lr;
    const int64_t gk = k0 + hb * 32;
    uint32_t* out32 = reinterpret_cast<uint32_t*>(&dst[lr][hb * 32]);
    if (gr < max_rows && gk < w_cols) {
        const int b = (int)(gk >> 5);
        const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
        basalt::kernels::i8p::Block blk;
        blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b, gr));
        blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b, gr));
        uint32_t q[8];
        basalt::kernels::i8p::codes(blk, q);
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = q[i];
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) out32[i] = 0;
    }
}

// High-throughput RDNA4/RDNA3 Wave32 INT8 WMMA GEMM: BM=128, BN=128, BK=64, 8 warps (4x2), each warp computes 32x64 (2x4 WMMA).
// Register-prefetches the next K tile while computing the current tile in 18 KiB LDS.
template <bool Planes>
__global__ __launch_bounds__(256) void i8_gemm_wmma_128x128_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..3 (32 rows of M per warp)
    const int wn = warp & 1;       // 0..1 (64 cols of N per warp)

    constexpr int kGrpM = 8;
    const int n_grid = (int) gridDim.x;
    const int m_grid = (int) gridDim.y;
    const int lin = (int) blockIdx.y * n_grid + (int) blockIdx.x;
    const int grp_sz = kGrpM * n_grid;
    const int grp_id = lin / grp_sz;
    const int first_m = grp_id * kGrpM;
    const int m_in_grp = min(m_grid - first_m, kGrpM);
    const int in_grp = lin % grp_sz;
    const int64_t m0 = (int64_t) (first_m + (in_grp % m_in_grp)) * 128;
    const int64_t n0 = (int64_t) (in_grp / m_in_grp) * 128;

    constexpr int kLdsStride = 72;
    alignas(16) __shared__ int8_t sa[128][kLdsStride];
    alignas(16) __shared__ int8_t sw[128][kLdsStride];

    v8i32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int l_row = lane & 15;
    const int l_hk = (lane >> 4) * 8;

    uint4 pa0, pa1, pw0, pw1;
    prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, 0, w_cols, tid);
    if constexpr (!Planes) {
        prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, 0, w_cols, tid);
    }

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        store_i8_tile_128(sa, pa0, pa1, tid);
        if constexpr (!Planes) {
            store_i8_tile_128(sw, pw0, pw1, tid);
        } else {
            load_planes_tile_128(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

        const int64_t knext = k0 + 64;
        if (knext < w_cols) {
            prefetch_i8_tile_128(pa0, pa1, a, m0, tokens, knext, w_cols, tid);
            if constexpr (!Planes) {
                prefetch_i8_tile_128(pw0, pw1, static_cast<const int8_t*>(w_raw), n0, w_rows, knext, w_cols, tid);
            }
        }

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
            const v2i32 a1 = *reinterpret_cast<const v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 0  + l_row][ks + l_hk]);
            const v2i32 b1 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 16 + l_row][ks + l_hk]);
            const v2i32 b2 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 32 + l_row][ks + l_hk]);
            const v2i32 b3 = *reinterpret_cast<const v2i32*>(&sw[wn * 64 + 48 + l_row][ks + l_hk]);

            __builtin_amdgcn_s_setprio(1);
            acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
            acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
            acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b2, acc[0][2], false);
            acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b3, acc[0][3], false);
            acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
            acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
            acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b2, acc[1][2], false);
            acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b3, acc[1][3], false);
            __builtin_amdgcn_s_setprio(0);
        }
        __syncthreads();
    }

    const int d_col = lane & 15;
    const int d_r0 = (lane >> 4) * 8;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (t >= tokens) continue;
            const float as = a_scales[t];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
                if (r < w_rows) {
                    const float v = (float) acc[mi][nj][i] * as * ws_arr[nj];
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
}

// Native gfx1201 Wave32 INT8 WMMA v3 GEMM (non-planes):
// - 16-byte XOR-swizzled [128][64] LDS (16 KiB -> 4 WG/WGP, 0 bank conflicts on ds_load_b128)
// - Pipelined ds_load_b128 (fetches 2 K-substeps per instruction) overlapped with WMMA & global prefetch
// - LDS-only barrier (s_wait_dscnt 0 + s_barrier)
__global__ __launch_bounds__(256, 4) void i8_gemm_wmma_128x128_gfx12_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    constexpr int kGroupN = 8;
    const int num_m = (int)((tokens + 127) >> 7);
    const int num_n = (int)((w_rows + 127) >> 7);
    const int pid = (int) blockIdx.x;
    const int tiles_per_group = kGroupN * num_m;
    const int grp = pid / tiles_per_group;
    const int first_n = grp * kGroupN;
    const int grp_n = min(num_n - first_n, kGroupN);
    const int in_grp = pid - grp * tiles_per_group;
    const int bn = first_n + (in_grp % grp_n);
    const int bm = in_grp / grp_n;

    const int64_t m0 = (int64_t) bm * 128;
    const int64_t n0 = (int64_t) bn * 128;

    alignas(16) __shared__ int8_t sa[128][64];
    alignas(16) __shared__ int8_t sw[128][64];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;      // 0..3 -> 32 M rows per warp
    const int wn = warp & 1;       // 0..1 -> 64 N rows per warp
    const int l_row = lane & 15;
    const int lh2 = (lane >> 4) * 2;  // 0 or 2

    const int load_r0 = tid >> 2;  // 0..63
    const int col16   = tid & 3;   // 0..3 -> ks = 0..3
    const int load_c  = col16 * 16;
    const int st_swz  = (load_r0 >> 1) & 3;
    const int sub8    = (col16 & 1) << 3;
    const int st_off0 = (((col16 >> 1) ^ st_swz) << 4) + sub8;
    const int st_off1 = (((2 + (col16 >> 1)) ^ st_swz) << 4) + sub8;

    const int64_t ga0 = m0 + load_r0;
    const int64_t ga1 = ga0 + 64;
    const int64_t gw0 = n0 + load_r0;
    const int64_t gw1 = gw0 + 64;
    const bool a0_ok = (ga0 < tokens);
    const bool a1_ok = (ga1 < tokens);
    const bool w0_ok = (gw0 < w_rows);
    const bool w1_ok = (gw1 < w_rows);

    const int8_t* pa0 = a + ga0 * w_cols + load_c;
    const int8_t* pa1 = a + ga1 * w_cols + load_c;
    const int8_t* pw0 = w + gw0 * w_cols + load_c;
    const int8_t* pw1 = w + gw1 * w_cols + load_c;

    const int a_r0 = wm * 32 + l_row;
    const int b_r0 = wn * 64 + l_row;
    const int a_swz = (a_r0 >> 1) & 3;
    const int b_swz = (b_r0 >> 1) & 3;
    const int a_off01 = ((lh2 + 0) ^ a_swz) << 4;
    const int a_off23 = ((lh2 + 1) ^ a_swz) << 4;
    const int b_off01 = ((lh2 + 0) ^ b_swz) << 4;
    const int b_off23 = ((lh2 + 1) ^ b_swz) << 4;

    v8i32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    auto store_lds = [&](uint4 va0, uint4 va1, uint4 vw0, uint4 vw1) {
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off0]) = make_uint2(va0.x, va0.y);
        *reinterpret_cast<uint2*>(&sa[load_r0     ][st_off1]) = make_uint2(va0.z, va0.w);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off0]) = make_uint2(va1.x, va1.y);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][st_off1]) = make_uint2(va1.z, va1.w);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off0]) = make_uint2(vw0.x, vw0.y);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][st_off1]) = make_uint2(vw0.z, vw0.w);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off0]) = make_uint2(vw1.x, vw1.y);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][st_off1]) = make_uint2(vw1.z, vw1.w);
    };

    auto wmma_step = [&](v2i32 a0, v2i32 a1, v2i32 b0, v2i32 b1, v2i32 b2, v2i32 b3) {
        acc[0][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc[0][0], false);
        acc[0][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, acc[0][1], false);
        acc[0][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b2, acc[0][2], false);
        acc[0][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b3, acc[0][3], false);
        acc[1][0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, acc[1][0], false);
        acc[1][1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, acc[1][1], false);
        acc[1][2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b2, acc[1][2], false);
        acc[1][3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b3, acc[1][3], false);
    };

    auto compute_tile = [&]() {
        const v4i32 A0_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off01]);
        const v4i32 A1_01 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off01]);
        const v4i32 B0_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off01]);
        const v4i32 B1_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off01]);
        const v4i32 B2_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off01]);
        const v4i32 B3_01 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off01]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[0], A0_01[1]}, v2i32{A1_01[0], A1_01[1]},
                  v2i32{B0_01[0], B0_01[1]}, v2i32{B1_01[0], B1_01[1]},
                  v2i32{B2_01[0], B2_01[1]}, v2i32{B3_01[0], B3_01[1]});

        const v4i32 A0_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0     ][a_off23]);
        const v4i32 A1_23 = *reinterpret_cast<const v4i32*>(&sa[a_r0 + 16][a_off23]);
        const v4i32 B0_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0     ][b_off23]);
        const v4i32 B1_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 16][b_off23]);
        const v4i32 B2_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 32][b_off23]);
        const v4i32 B3_23 = *reinterpret_cast<const v4i32*>(&sw[b_r0 + 48][b_off23]);
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_01[2], A0_01[3]}, v2i32{A1_01[2], A1_01[3]},
                  v2i32{B0_01[2], B0_01[3]}, v2i32{B1_01[2], B1_01[3]},
                  v2i32{B2_01[2], B2_01[3]}, v2i32{B3_01[2], B3_01[3]});
        __builtin_amdgcn_sched_barrier(0);

        wmma_step(v2i32{A0_23[0], A0_23[1]}, v2i32{A1_23[0], A1_23[1]},
                  v2i32{B0_23[0], B0_23[1]}, v2i32{B1_23[0], B1_23[1]},
                  v2i32{B2_23[0], B2_23[1]}, v2i32{B3_23[0], B3_23[1]});
        wmma_step(v2i32{A0_23[2], A0_23[3]}, v2i32{A1_23[2], A1_23[3]},
                  v2i32{B0_23[2], B0_23[3]}, v2i32{B1_23[2], B1_23[3]},
                  v2i32{B2_23[2], B2_23[3]}, v2i32{B3_23[2], B3_23[3]});
        __builtin_amdgcn_sched_barrier(0);
    };

    if (w_cols > 0) {
        const bool k0_ok = (load_c < w_cols);
        uint4 va0 = (a0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 va1 = (a1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pa1) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw0 = (w0_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw0) : make_uint4(0u, 0u, 0u, 0u);
        uint4 vw1 = (w1_ok && k0_ok) ? *reinterpret_cast<const uint4*>(pw1) : make_uint4(0u, 0u, 0u, 0u);
        store_lds(va0, va1, vw0, vw1);
        lds_sync();

        const int64_t k_main = (w_cols & ~63LL) - 64;
        const bool full_tile = (m0 + 128 <= tokens) && (n0 + 128 <= w_rows);
        if (full_tile) {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = *reinterpret_cast<const uint4*>(pa0 + kn);
                va1 = *reinterpret_cast<const uint4*>(pa1 + kn);
                vw0 = *reinterpret_cast<const uint4*>(pw0 + kn);
                vw1 = *reinterpret_cast<const uint4*>(pw1 + kn);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        } else {
            for (int64_t k0 = 0; k0 < k_main; k0 += 64) {
                const int64_t kn = k0 + 64;
                va0 = a0_ok ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                va1 = a1_ok ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw0 = w0_ok ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
                vw1 = w1_ok ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
                __builtin_amdgcn_sched_barrier(0);
                compute_tile();
                lds_sync();
                store_lds(va0, va1, vw0, vw1);
                lds_sync();
            }
        }
        compute_tile();
        if (w_cols & 63LL) {
            const int64_t kn = w_cols & ~63LL;
            const bool kn_ok = (kn + load_c < w_cols);
            va0 = (a0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            va1 = (a1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pa1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw0 = (w0_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw0 + kn) : make_uint4(0u, 0u, 0u, 0u);
            vw1 = (w1_ok && kn_ok) ? *reinterpret_cast<const uint4*>(pw1 + kn) : make_uint4(0u, 0u, 0u, 0u);
            lds_sync();
            store_lds(va0, va1, vw0, vw1);
            lds_sync();
            compute_tile();
        }
    }

    const int d_col = lane & 15;
    const int d_r0 = (lane >> 4) * 8;
    float ws_arr[4];
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
        ws_arr[nj] = (r < w_rows) ? w_scales[r] : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = m0 + wm * 32 + mi * 16 + d_r0 + i;
            if (t >= tokens) continue;
            const float as = a_scales[t];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t r = n0 + wn * 64 + nj * 16 + d_col;
                if (r < w_rows) {
                    const float v = (float) acc[mi][nj][i] * as * ws_arr[nj];
                    store_epilogue(dst, ld_dst, epi, t, r, v);
                }
            }
        }
    }
}

// Native gfx1201 Wave32 INT8 WMMA v2 GEMM for small M (tokens <= 16): BM=16, BN=64, BK=64, 4 warps (1x4).
template <bool Planes>
__global__ __launch_bounds__(128) void i8_gemm_wmma_16x64_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;     // 0..3 along N (16 cols each)
    const int lane = tid & 31;

    const int64_t m0 = (int64_t) blockIdx.y * 16;
    const int64_t n0 = (int64_t) blockIdx.x * 64;

    alignas(16) __shared__ int8_t sa[16][72];
    alignas(16) __shared__ int8_t sw[64][72];

    v8i32 acc = {0,0,0,0,0,0,0,0};

    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    for (int64_t k0 = 0; k0 < w_cols; k0 += 64) {
        load_i8_tile_16(sa, a, m0, tokens, k0, w_cols, tid);
        if constexpr (!Planes) {
            load_i8_tile_64(sw, static_cast<const int8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        } else {
            load_planes_tile_64(sw, static_cast<const uint8_t*>(w_raw), n0, w_rows, k0, w_cols, tid);
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const v2i32 a0 = *reinterpret_cast<const v2i32*>(&sa[l_row][ks + l_hk]);
            const v2i32 b0 = *reinterpret_cast<const v2i32*>(&sw[warp * 16 + l_row][ks + l_hk]);
            acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, acc, false);
        }
        __syncthreads();
    }

    const int64_t r = n0 + warp * 16 + (lane & 15);
    if (r >= w_rows) return;
    const float ws = w_scales[r];
    const int d_r0 = (lane >> 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int64_t t = m0 + d_r0 + i;
        if (t < tokens) {
            const float v = (float) acc[i] * a_scales[t] * ws;
            store_epilogue(dst, ld_dst, epi, t, r, v);
        }
    }
}

__global__ __launch_bounds__(256) void i8_gemm_hip_fallback_kernel(
    const void* __restrict__ w_raw, const float* __restrict__ w_scales, int64_t w_rows, int64_t w_cols, bool planes,
    const int8_t* __restrict__ a, const float* __restrict__ a_scales, int64_t tokens,
    void* __restrict__ dst, int64_t ld_dst, int epi) {
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int64_t r = (int64_t) blockIdx.x * 16 + tx;
    const int64_t t = (int64_t) blockIdx.y * 16 + ty;
    const auto* w = static_cast<const int8_t*>(w_raw);
    const auto* wb = static_cast<const uint8_t*>(w_raw);

    __shared__ int sa[16][8];
    __shared__ int sw[16][8];

    int acc = 0;
    const int lin = ty * 16 + tx;
    for (int64_t k0 = 0; k0 < w_cols; k0 += 32) {
        if (lin < 128) {
            const int lt = lin >> 3, lk = lin & 7;
            const int64_t gt = (int64_t) blockIdx.y * 16 + lt;
            sa[lt][lk] = (gt < tokens) ? reinterpret_cast<const int*>(a + gt * w_cols + k0)[lk] : 0;
        }
        if (!planes) {
            if (lin < 128) {
                const int lt = lin >> 3, lk = lin & 7;
                const int64_t gr = (int64_t) blockIdx.x * 16 + lt;
                sw[lt][lk] = (gr < w_rows) ? reinterpret_cast<const int*>(w + gr * w_cols + k0)[lk] : 0;
            }
        } else {
            if (lin < 16) {
                const int64_t gr = (int64_t) blockIdx.x * 16 + lin;
                if (gr < w_rows) {
                    const int b = (int)(k0 / 32);
                    const uint8_t* rowp = wb + gr * basalt::kernels::i8p::kRowBytes;
                    basalt::kernels::i8p::Block blk;
                    blk.hi4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::hi4_at(b, gr));
                    blk.lo4 = *reinterpret_cast<const uint4*>(rowp + basalt::kernels::i8p::lo4_at(b, gr));
                    uint32_t q[8];
                    basalt::kernels::i8p::codes(blk, q);
#pragma unroll
                    for (int lk = 0; lk < 8; ++lk) sw[lin][lk] = (int) q[lk];
                } else {
#pragma unroll
                    for (int lk = 0; lk < 8; ++lk) sw[lin][lk] = 0;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) acc = DP4A(sa[ty][kk], sw[tx][kk], acc);
        __syncthreads();
    }
    if (t >= tokens || r >= w_rows) return;
    const float v = (float) acc * a_scales[t] * w_scales[r];
    store_epilogue(dst, ld_dst, epi, t, r, v);
}

int rdna_i8_device_tier() {
    static int cached = -1;
    if (cached >= 0) return cached;
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        if (prop.major == 12) {
            cached = 2;
        } else if (prop.major == 11 || (prop.major == 10 && prop.minor >= 3)) {
            cached = 1;
        } else {
            cached = 0;
        }
    } else {
        cached = 0;
    }
    return cached;
}

}  // namespace

size_t plane_bytes(int64_t rows, int64_t cols) {
    return pad16((size_t) rows * (size_t) cols) + pad16((size_t) rows * sizeof(float));
}
float* plane_scales(void* plane, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(plane) + pad16((size_t) rows * (size_t) cols));
}
void quantize_into(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, int8_t* codes, float* scales, void* stream) {
    if (rows <= 0) return;
    if (in == In::F32) i8_quantize_kernel<0><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
    else if (in == In::F16) i8_quantize_kernel<1><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
    else i8_quantize_kernel<2><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, codes, scales);
}
void quantize(const void* x, In in, int64_t rows, int64_t cols, int64_t ld, void* plane, void* stream) {
    quantize_into(x, in, rows, cols, ld, static_cast<int8_t*>(plane), plane_scales(plane, rows, cols), stream);
}
Route route(const Segment*, int, int64_t, int64_t, Epilogue, size_t) {
    return Route{64, 64, 1, 0, 0, false};
}
void gemm_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream,
                    void*, size_t) {
    if (tokens <= 0) return;
    const auto* a = static_cast<const int8_t*>(act);
    const auto* as = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act) + pad16((size_t) tokens * (size_t) w_cols));
    const int tier = rdna_i8_device_tier();
    const bool has_rdna = tier >= 1;
    const bool is_gfx12 = tier >= 2;
    for (int i = 0; i < nseg; ++i) {
        if (seg[i].rows <= 0) continue;
        const float* ws = seg[i].scales ? seg[i].scales
            : reinterpret_cast<const float*>(static_cast<const uint8_t*>(seg[i].w) + pad16((size_t) seg[i].rows * (size_t) w_cols));
        if (has_rdna) {
            if (tokens <= 16) {
                dim3 grid((unsigned)((seg[i].rows + 63) / 64), (unsigned)((tokens + 15) / 16));
                if (seg[i].planes)
                    i8_gemm_wmma_16x64_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                else
                    i8_gemm_wmma_16x64_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
            } else if (tokens >= 128 && seg[i].rows >= 128 && (((seg[i].rows + 127) / 128) * ((tokens + 127) / 128) >= 128)) {
                if (seg[i].planes) {
                    dim3 grid((unsigned)((seg[i].rows + 127) / 128), (unsigned)((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                } else if (is_gfx12 && (w_cols & 15) == 0) {
                    const unsigned total_tiles = (unsigned)(((seg[i].rows + 127) / 128) * ((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_gfx12_kernel<<<total_tiles, 256, 0, (cudaStream_t) stream>>>(
                        static_cast<const int8_t*>(seg[i].w), ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                } else {
                    dim3 grid((unsigned)((seg[i].rows + 127) / 128), (unsigned)((tokens + 127) / 128));
                    i8_gemm_wmma_128x128_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                }
            } else {
                dim3 grid((unsigned)((seg[i].rows + 63) / 64), (unsigned)((tokens + 63) / 64));
                if (seg[i].planes)
                    i8_gemm_wmma_64x64_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
                else
                    i8_gemm_wmma_64x64_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(
                        seg[i].w, ws, seg[i].rows, w_cols, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
            }
        } else {
            dim3 grid((unsigned)((seg[i].rows + 15) / 16), (unsigned)((tokens + 15) / 16));
            i8_gemm_hip_fallback_kernel<<<grid, dim3(16, 16), 0, (cudaStream_t) stream>>>(
                seg[i].w, ws, seg[i].rows, w_cols, seg[i].planes, a, as, tokens, seg[i].dst, seg[i].ld_dst, (int) epi);
        }
    }
}
void gemv_segmented(const Segment* seg, int nseg, int64_t w_cols, const void* act, int64_t tokens, Epilogue epi, void* stream) {
    gemm_segmented(seg, nseg, w_cols, act, tokens, epi, stream);
}
void gemm(const void* w, int64_t w_rows, int64_t w_cols, const void* act, int64_t tokens, float* dst, int64_t ld_dst,
          Epilogue epi, void* stream) {
    Segment s{w, w_rows, dst, ld_dst, nullptr, false};
    gemm_segmented(&s, 1, w_cols, act, tokens, epi, stream);
}

}  // namespace basalt::prefill::i8
