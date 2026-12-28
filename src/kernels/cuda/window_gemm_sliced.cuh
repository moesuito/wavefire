// src/kernels/cuda/window_gemm_sliced.cuh - the decode window products against FP8 E4M3 matrices, K sliced across a
// block's warps (see include/basalt/kernels/window_gemm.hpp).  No kernel is instantiated here.
//
// A block owns 16 rows of one matrix over the whole K; its KW warps each take a fixed slice of every group of KW * 64 KB
// values (warp w: values w * 64 KB .. + 64 KB - 1 of the group), so there is no split across blocks, no workspace and
// no ticket.  The group's weights and the window's activation rows stream through ST shared-memory stages together
// (cp.async; the first stages' weights issued before the PDL wait, since they are constant).  Thread (g, c) of a warp
// holds weight rows g and g + 8 and activation column g of each 8-column tile; in each 64-value block of its slice it
// takes values 16c .. 16c + 15, step s's k-slots {2c, 2c+1} values 16c + 4s, +1 and {2c+8, 2c+9} values 16c + 4s + 2,
// +3, and multiplies the same values of its activation column, so the sums are plain dot products.  The warps' sums
// meet in shared memory and are added in warp order.  KW and KB depend on the call's shapes only, and the column tiles
// (NT) never meet: a column's bits are the same at any T and any NT.
//
// Adapts the layout of Infernix's fp8_a16_sliced_k_mma (Apache-2.0, by Ian Ranson and the Infernix contributors; see
// THIRD_PARTY_LICENSES): a 16-row block over the whole K, warps on fixed K slices, the activations staged beside the
// weights, the slices reduced in the block.
#pragma once

#include "window_gemm.cuh"

namespace basalt::kernels::wgemm::detail {

template <int KW, int KB, int NT, int ST>
struct SlicedCfg {
    static constexpr int kThreads = 32 * KW;
    static constexpr int kTileK = 64 * KB;           // values of a warp's slice per group
    static constexpr int kGroupK = KW * kTileK;      // values per group
    static constexpr int kCols = 8 * NT;             // activation rows a stage holds
    static constexpr int kWBytes = 16 * kGroupK;     // E4M3 weights per stage: [KW][16][kTileK]
    static constexpr int kABytes = kCols * kGroupK * 2;   // bf16 activations per stage: [KW][kCols][kTileK]
    static constexpr int kStage = kWBytes + kABytes;
    static constexpr int kPartStride = 20;           // floats per column of a warp's sums (16 rows, padded for banks)
    static constexpr int kPart = KW * kCols * kPartStride * 4;   // over the stages once the last group is read
    static constexpr int kSmem = kPart;
    static_assert(KW == 2 || KW == 4 || KW == 8, "window gemm: warps per block");
};

__device__ __forceinline__ uint16_t e4m3_to_bf16_exact(uint32_t b) {
    const uint32_t sign = (b & 0x80u) << 8;
    const uint32_t em   = b & 0x7Fu;
    if (em == 0u) return static_cast<uint16_t>(sign);
    if (em == 0x7Fu) return static_cast<uint16_t>(sign | 0x7FC0u);
    if (em >= 8u) {
        const uint32_t exp_f32   = (em >> 3) + 120u;
        const uint32_t mant_bf16 = (em & 7u) << 4;
        return static_cast<uint16_t>(sign | (exp_f32 << 7) | mant_bf16);
    }
    const uint32_t u = __float_as_uint(static_cast<float>(em) * 0.001953125f);
    return static_cast<uint16_t>(sign | (u >> 16));
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

template <int N> __device__ __forceinline__ void cp_async_ca(void* smem, const void* gmem) {
    if constexpr (N == 16) basalt::gpu::cp_sync_16(smem, gmem);
    else if constexpr (N == 8) basalt::gpu::cp_sync_8(smem, gmem);
    else basalt::gpu::cp_sync_4(smem, gmem);
}

// One block's 16 rows: tile `tile` of the call's tiles.
template <int KW, int KB, int NT, int ST>
__device__ __forceinline__ void sliced_stage(const Args& a, int tile, uint8_t* smem) {
    using C = SlicedCfg<KW, KB, NT, ST>;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    int mi = 0;
    while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * 16, rows = a.rows[mi], K = a.K;
    const uint8_t* W = a.w[mi];
    const int groups = (int) (K / C::kGroupK), T = a.T;

    using v8f32 = float __attribute__((ext_vector_type(8)));
    constexpr int kTBlocks = (C::kCols + 15) / 16;
    const int l_row = lane & 15;
    const int half  = lane >> 4;
    const int64_t wr = min(row0 + l_row, rows - 1);
    const uint8_t* W_row = W + wr * K;
    float* part = reinterpret_cast<float*>(smem);

    v8f32 acc[kTBlocks];
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) acc[tb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    using v8bf16 = short __attribute__((ext_vector_type(8)));
    using v2f32 = float __attribute__((ext_vector_type(2)));
    const int l_hk = half * 8;
    const uint16_t* act_col[kTBlocks];
    bool col_ok[kTBlocks];
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        col_ok[tb] = (col < T);
        act_col[tb] = col_ok[tb] ? (a.act + (int64_t) col * K) : nullptr;
    }
    for (int grp = 0; grp < groups; ++grp) {
        const int64_t k_base = (int64_t) grp * C::kGroupK + (int64_t) warp * C::kTileK;
#pragma unroll
        for (int b = 0; b < KB; ++b) {
            const int64_t kb_off = k_base + b * 64 + l_hk;
            const uint2 pk[4] = {
                *reinterpret_cast<const uint2*>(W_row + kb_off),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 16),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 32),
                *reinterpret_cast<const uint2*>(W_row + kb_off + 48),
            };
            if constexpr (kTBlocks == 1) {
                const uint4 xp[4] = {
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off)      : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 16) : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 32) : make_uint4(0u, 0u, 0u, 0u),
                    col_ok[0] ? *reinterpret_cast<const uint4*>(act_col[0] + kb_off + 48) : make_uint4(0u, 0u, 0u, 0u),
                };
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const v2f32 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, false);
                    const v2f32 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, true);
                    const v2f32 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, false);
                    const v2f32 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, true);
                    // E4M3->F32 has zero lower-20 mantissa bits (and quiet NaN 0x7FC00000); v_perm is exact BF16 RN.
                    const uint32_t bf[4] = {
                        __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f2[1]), __float_as_uint(f2[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f3[1]), __float_as_uint(f3[0]), 0x07060302u),
                    };
                    v8bf16 va, vb;
                    __builtin_memcpy(&va, bf, 16);
                    __builtin_memcpy(&vb, &xp[ks], 16);
                    acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc[0]);
                }
            } else {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int64_t k_off = kb_off + ks * 16;
                    const v2f32 f0 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, false);
                    const v2f32 f1 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].x, true);
                    const v2f32 f2 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, false);
                    const v2f32 f3 = __builtin_amdgcn_cvt_pk_f32_fp8(pk[ks].y, true);
                    const uint32_t bf[4] = {
                        __builtin_amdgcn_perm(__float_as_uint(f0[1]), __float_as_uint(f0[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f1[1]), __float_as_uint(f1[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f2[1]), __float_as_uint(f2[0]), 0x07060302u),
                        __builtin_amdgcn_perm(__float_as_uint(f3[1]), __float_as_uint(f3[0]), 0x07060302u),
                    };
                    v8bf16 va;
                    __builtin_memcpy(&va, bf, 16);
#pragma unroll
                    for (int tb = 0; tb < kTBlocks; ++tb) {
                        uint4 xp = col_ok[tb] ? *reinterpret_cast<const uint4*>(act_col[tb] + k_off)
                                              : make_uint4(0u, 0u, 0u, 0u);
                        v8bf16 vb;
                        __builtin_memcpy(&vb, &xp, 16);
                        acc[tb] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc[tb]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int tb = 0; tb < kTBlocks; ++tb) {
        const int col = tb * 16 + l_row;
        if (col < T) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part[(warp * C::kCols + col) * C::kPartStride + (l_hk + i)] = acc[tb][i];
            }
        }
    }
    __syncthreads();
    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
    const float* rsc = a.row_scales[mi];
    const int64_t ld = a.ld_y[mi];
    for (int e = threadIdx.x; e < T * 16; e += C::kThreads) {
        const int col = e >> 4, r = e & 15;
        float sum = part[col * C::kPartStride + r];
#pragma unroll
        for (int w = 1; w < KW; ++w) sum += part[(w * C::kCols + col) * C::kPartStride + r];
        const int64_t row = row0 + r;
        if (row >= rows) continue;
        const float scr = rsc ? rsc[row] : sc;
        if (a.epi == (int) Epilogue::AddBf16) {
            uint16_t* d16 = a.y16[mi] + col * ld + row;
            // the product rounded as Store leaves it (no fma into the add), then one add, one rounding
            const float cur = __uint_as_float(static_cast<uint32_t>(*d16) << 16);
            float prod = __fmul_rn(sum, scr);
            asm volatile("" : "+v"(prod));
            *d16 = f32_to_bf16_rn_bits(__fadd_rn(cur, prod));
            continue;
        }
        float* dst = a.y[mi] + col * ld + row;
        const float v = __fmul_rn(sum, scr);
        if (a.epi == (int) Epilogue::Add) *dst += v;
        else *dst = v;
    }
}

template <int KW, int KB, int NT, int ST>
__global__ __launch_bounds__((SlicedCfg<KW, KB, NT, ST>::kThreads)) void wgemm_sliced_kernel(const Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    sliced_stage<KW, KB, NT, ST>(a, blockIdx.x, smem);
}

}  // namespace basalt::kernels::wgemm::detail
