// src/kernels/cuda/fp8_gemm.cu - see include/wavefire/kernels/fp8_gemm.hpp.  NInfer's row-scaled A8 TMA GEMM and its
// activation quantizer (ninfer src/ops/linear/kernels/fp8/fp8_a8.cu, fp8_a8_tma_mma.cuh; Apache-2.0).
#include "wavefire/log.hpp"
#include "wavefire/kernels/fp8_gemm.hpp"
#include "wavefire/gpu/runtime.hpp"
#include "wavefire/kernels/bf16_bits.hpp"
#include "wavefire/gpu/hip_mma.cuh"
#include "wavefire/kernels/silu.cuh"

#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace wavefire::kernels {
namespace {

using fp8_v2i32 = int __attribute__((ext_vector_type(2)));
using fp8_v8f32 = float __attribute__((ext_vector_type(8)));


__device__ __forceinline__ void lds_sync_fp8_gfx12() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}

// Native RDNA4 (gfx12) 128x128x64 (Mode 0/1/3) and 128x64-pair x 64 (Mode 2 SwiGLU) double-buffered
// FP8 WMMA kernel: 256 threads (4x2 warps), 16 KiB XOR-swizzled LDS (4 WGs/CU, zero bank conflicts),
// LDS-only K-loop barriers, unbranched main K-loop, GROUP_N=8 L2 tile swizzle.
template <int Mode>
__global__ __launch_bounds__(256, 4) void fp8_a8_gemm_wmma_gfx12_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
    constexpr int BM = 128;
    constexpr int BN = (Mode == 2) ? 64 : 128;
    constexpr int BK = 64;
    constexpr int LDS_STRIDE = 64;
    constexpr int GROUP_N = 8;

    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int tiles_n = (int) gridDim.x;
    const int tiles_m = (int) gridDim.y;
    const int linear_id = (int) blockIdx.y * tiles_n + (int) blockIdx.x;
    const int group_size = tiles_m * GROUP_N;
    const int group_id = linear_id / group_size;
    const int first_n = group_id * GROUP_N;
    const int group_n = min(tiles_n - first_n, GROUP_N);
    const int in_group = linear_id % group_size;
    const int tile_m = in_group / group_n;
    const int tile_n = first_n + (in_group % group_n);

    const int m0 = tile_m * BM;
    const int n0 = tile_n * BN;

    alignas(16) __shared__ uint8_t sa[128][LDS_STRIDE];
    alignas(16) __shared__ uint8_t sw[128][LDS_STRIDE];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    const int load_r0 = tid >> 2;        // 0..63
    const int load_c  = (tid & 3) * 16;  // 0, 16, 32, 48

    const bool full_m = (m0 + BM <= tokens);
    const bool full_n = (n0 + BN <= out_rows);
    const bool full_tile = full_m && full_n;

    const uint8_t* x_base0 = x + (int64_t) (m0 + load_r0) * k + load_c;
    const uint8_t* x_base1 = x_base0 + (int64_t) 64 * k;
    const uint8_t* w_base0 = w + (int64_t) (n0 + load_r0) * k + load_c;
    const uint8_t* w_base1 = (Mode == 2)
        ? (w + (int64_t) (n0 + load_r0 + out_rows) * k + load_c)
        : (w_base0 + (int64_t) 64 * k);

    const int swz_ld = ((load_r0 >> 1) & 7) * 8;
    const int lc0 = load_c ^ swz_ld;
    const int lc1 = (load_c + 8) ^ swz_ld;
    auto store_tile = [&](const uint4& rx0, const uint4& rx1, const uint4& rw0, const uint4& rw1) {
        *reinterpret_cast<uint2*>(&sa[load_r0     ][lc0]) = make_uint2(rx0.x, rx0.y);
        *reinterpret_cast<uint2*>(&sa[load_r0     ][lc1]) = make_uint2(rx0.z, rx0.w);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][lc0]) = make_uint2(rx1.x, rx1.y);
        *reinterpret_cast<uint2*>(&sa[load_r0 + 64][lc1]) = make_uint2(rx1.z, rx1.w);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][lc0]) = make_uint2(rw0.x, rw0.y);
        *reinterpret_cast<uint2*>(&sw[load_r0     ][lc1]) = make_uint2(rw0.z, rw0.w);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][lc0]) = make_uint2(rw1.x, rw1.y);
        *reinterpret_cast<uint2*>(&sw[load_r0 + 64][lc1]) = make_uint2(rw1.z, rw1.w);
    };

    auto prefetch_edge = [&](int k0, uint4& rx0, uint4& rx1, uint4& rw0, uint4& rw1) {
        const bool k_ok = (k0 + load_c < k);
        const int gt0 = m0 + load_r0;
        const int gt1 = gt0 + 64;
        rx0 = (gt0 < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x_base0 + k0) : make_uint4(0, 0, 0, 0);
        rx1 = (gt1 < tokens && k_ok) ? *reinterpret_cast<const uint4*>(x_base1 + k0) : make_uint4(0, 0, 0, 0);
        if constexpr (Mode == 2) {
            const bool gr_ok = (n0 + load_r0 < out_rows) && k_ok;
            rw0 = gr_ok ? *reinterpret_cast<const uint4*>(w_base0 + k0) : make_uint4(0, 0, 0, 0);
            rw1 = gr_ok ? *reinterpret_cast<const uint4*>(w_base1 + k0) : make_uint4(0, 0, 0, 0);
        } else {
            const int gr0 = n0 + load_r0;
            const int gr1 = gr0 + 64;
            rw0 = (gr0 < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w_base0 + k0) : make_uint4(0, 0, 0, 0);
            rw1 = (gr1 < out_rows && k_ok) ? *reinterpret_cast<const uint4*>(w_base1 + k0) : make_uint4(0, 0, 0, 0);
        }
    };

    const int wm = warp >> 1;  // 0..3 -> 32 M-rows each
    const int wn = warp & 1;   // 0..1 -> 64 N-cols each (or 32 gate+32 up pairs for Mode 2)

    fp8_v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int swz_rd = ((l_row >> 1) & 7) * 8;
    auto compute_stage = [&]() {
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const int col = (ks + l_hk) ^ swz_rd;
            const fp8_v2i32 a0 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 0  + l_row][col]);
            const fp8_v2i32 a1 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 16 + l_row][col]);
            fp8_v2i32 b[4];
            if constexpr (Mode == 2) {
                // b[0..1] = gate (sw[wn*32..wn*32+31]), b[2..3] = up (sw[64+wn*32..64+wn*32+31])
                b[0] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 0  + l_row][col]);
                b[1] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 16 + l_row][col]);
                b[2] = *reinterpret_cast<const fp8_v2i32*>(&sw[64 + wn * 32 + 0  + l_row][col]);
                b[3] = *reinterpret_cast<const fp8_v2i32*>(&sw[64 + wn * 32 + 16 + l_row][col]);
            } else {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    b[nj] = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 64 + nj * 16 + l_row][col]);
                }
            }
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b[nj], acc[0][nj]);
                acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b[nj], acc[1][nj]);
            }
        }
    };

    const int n_tiles_k = (k + BK - 1) / BK;
    if (n_tiles_k > 0) {
        uint4 rx0, rx1, rw0, rw1;
        if (full_tile && (k & 63) == 0) {
            rx0 = *reinterpret_cast<const uint4*>(x_base0);
            rx1 = *reinterpret_cast<const uint4*>(x_base1);
            rw0 = *reinterpret_cast<const uint4*>(w_base0);
            rw1 = *reinterpret_cast<const uint4*>(w_base1);
            for (int kt = 1; kt < n_tiles_k; ++kt) {
                store_tile(rx0, rx1, rw0, rw1);
                lds_sync_fp8_gfx12();
                const int k0 = kt * BK;
                rx0 = *reinterpret_cast<const uint4*>(x_base0 + k0);
                rx1 = *reinterpret_cast<const uint4*>(x_base1 + k0);
                rw0 = *reinterpret_cast<const uint4*>(w_base0 + k0);
                rw1 = *reinterpret_cast<const uint4*>(w_base1 + k0);
                compute_stage();
                lds_sync_fp8_gfx12();
            }
            store_tile(rx0, rx1, rw0, rw1);
            lds_sync_fp8_gfx12();
            compute_stage();
        } else {
            prefetch_edge(0, rx0, rx1, rw0, rw1);
            for (int kt = 1; kt < n_tiles_k; ++kt) {
                store_tile(rx0, rx1, rw0, rw1);
                lds_sync_fp8_gfx12();
                prefetch_edge(kt * BK, rx0, rx1, rw0, rw1);
                compute_stage();
                lds_sync_fp8_gfx12();
            }
            store_tile(rx0, rx1, rw0, rw1);
            lds_sync_fp8_gfx12();
            compute_stage();
        }
    }

    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if constexpr (Mode == 2) {
        int gr_c[2];
        float sw_g[2], sw_u[2];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            gr_c[nj] = n0 + wn * 32 + nj * 16 + d_col;
            sw_g[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
            sw_u[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj] + out_rows]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sw_g[nj];
                        const float v1 = acc[mi][nj + 2][i] * sc_x * sw_u[nj];
                        reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + gr] =
                            bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
                    }
                }
            }
        }
    } else {
        int gr_c[4];
        float sc_w[4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            gr_c[nj] = n0 + wn * 64 + nj * 16 + d_col;
            sc_w[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
                const float bt = (Mode == 3) ? beta[gt] : 0.0f;
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sc_w[nj];
                        const int64_t idx = (int64_t) gt * out_rows + gr;
                        if constexpr (Mode == 0) {
                            reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                        } else if constexpr (Mode == 1) {
                            reinterpret_cast<float*>(y)[idx] = v0;
                        } else if constexpr (Mode == 3) {
                            const float loc = routed ? routed[idx] : 0.0f;
                            reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                        }
                    }
                }
            }
        }
    }
}

template <int Mode>
__global__ __launch_bounds__(128) void fp8_a8_gemm_wmma_kernel(
    const uint8_t* __restrict__ x, const float* __restrict__ xs,
    const uint8_t* __restrict__ w, const uint16_t* __restrict__ ws,
    int rows, int k, int tokens,
    void* __restrict__ y, const float* __restrict__ beta, const float* __restrict__ routed) {
    const int out_rows = (Mode == 2) ? (rows / 2) : rows;
    const int m0 = (int) blockIdx.y * 64;
    const int n0 = (int) blockIdx.x * ((Mode == 2) ? 32 : 64);

    alignas(16) __shared__ uint8_t sa[64][72];
    alignas(16) __shared__ uint8_t sw[64][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    const int load_r0 = tid >> 2;
    const int load_c  = (tid & 3) * 16;

    if constexpr (Mode == 2) {
        // 4 warps along M (16 rows each), 32 gate rows in sw[0..31], 32 up rows in sw[32..63].
        fp8_v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
        fp8_v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
        for (int k0 = 0; k0 < k; k0 += 64) {
            const bool k_ok = (k0 + load_c < k);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = load_r0 + p * 32;
                const int gt = m0 + lr;
                uint4 vx = {0, 0, 0, 0};
                if (gt < tokens && k_ok) {
                    vx = *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sa[lr][load_c]) = vx;

                const int gr = (p == 0) ? (n0 + load_r0) : (n0 + load_r0 + out_rows);
                const int gr_ok = (n0 + load_r0 < out_rows);
                uint4 vw = {0, 0, 0, 0};
                if (gr_ok && k_ok) {
                    vw = *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sw[lr][load_c]) = vw;
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v2i32 a0  = *reinterpret_cast<const fp8_v2i32*>(&sa[warp * 16 + l_row][ks + l_hk]);
                const fp8_v2i32 bg0 = *reinterpret_cast<const fp8_v2i32*>(&sw[0  + l_row][ks + l_hk]);
                const fp8_v2i32 bg1 = *reinterpret_cast<const fp8_v2i32*>(&sw[16 + l_row][ks + l_hk]);
                const fp8_v2i32 bu0 = *reinterpret_cast<const fp8_v2i32*>(&sw[32 + l_row][ks + l_hk]);
                const fp8_v2i32 bu1 = *reinterpret_cast<const fp8_v2i32*>(&sw[48 + l_row][ks + l_hk]);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, acc_g0);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, acc_g1);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, acc_u0);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, acc_u1);
            }
            __syncthreads();
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const int r0 = n0 + d_col, r1 = n0 + 16 + d_col;
        const float sw_g0 = (r0 < out_rows) ? f32_from_bf16(ws[r0]) : 0.0f;
        const float sw_u0 = (r0 < out_rows) ? f32_from_bf16(ws[r0 + out_rows]) : 0.0f;
        const float sw_g1 = (r1 < out_rows) ? f32_from_bf16(ws[r1]) : 0.0f;
        const float sw_u1 = (r1 < out_rows) ? f32_from_bf16(ws[r1 + out_rows]) : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gt = m0 + warp * 16 + d_r0 + i;
            if (gt >= tokens) continue;
            const float sc_x = xs[gt];
            if (r0 < out_rows) {
                const float v0 = acc_g0[i] * sc_x * sw_g0;
                const float v1 = acc_u0[i] * sc_x * sw_u0;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + r0] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
            if (r1 < out_rows) {
                const float v0 = acc_g1[i] * sc_x * sw_g1;
                const float v1 = acc_u1[i] * sc_x * sw_u1;
                reinterpret_cast<uint16_t*>(y)[(int64_t) gt * out_rows + r1] =
                    bf16_from_f32((v0 / (1.0f + expf(-v0))) * v1);
            }
        }
    } else {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        fp8_v8f32 acc[2][2] = {
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
        };
        for (int k0 = 0; k0 < k; k0 += 64) {
            const bool k_ok = (k0 + load_c < k);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int lr = load_r0 + p * 32;
                const int gt = m0 + lr;
                uint4 vx = {0, 0, 0, 0};
                if (gt < tokens && k_ok) {
                    vx = *reinterpret_cast<const uint4*>(x + (int64_t) gt * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sa[lr][load_c]) = vx;

                const int gr = n0 + lr;
                uint4 vw = {0, 0, 0, 0};
                if (gr < out_rows && k_ok) {
                    vw = *reinterpret_cast<const uint4*>(w + (int64_t) gr * k + k0 + load_c);
                }
                *reinterpret_cast<uint4*>(&sw[lr][load_c]) = vw;
            }
            __syncthreads();
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const fp8_v2i32 a0 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const fp8_v2i32 a1 = *reinterpret_cast<const fp8_v2i32*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                const fp8_v2i32 b0 = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                const fp8_v2i32 b1 = *reinterpret_cast<const fp8_v2i32*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, acc[1][1]);
            }
            __syncthreads();
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        float sc_w[2];
        int gr_c[2];
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
            gr_c[nj] = n0 + wn * 32 + nj * 16 + d_col;
            sc_w[nj] = (gr_c[nj] < out_rows) ? f32_from_bf16(ws[gr_c[nj]]) : 0.0f;
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gt = m0 + wm * 32 + mi * 16 + d_r0 + i;
                if (gt >= tokens) continue;
                const float sc_x = xs[gt];
                const float bt = (Mode == 3) ? beta[gt] : 0.0f;
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int gr = gr_c[nj];
                    if (gr < out_rows) {
                        const float v0 = acc[mi][nj][i] * sc_x * sc_w[nj];
                        const int64_t idx = (int64_t) gt * out_rows + gr;
                        if constexpr (Mode == 0) {
                            reinterpret_cast<uint16_t*>(y)[idx] = bf16_from_f32(v0);
                        } else if constexpr (Mode == 1) {
                            reinterpret_cast<float*>(y)[idx] = v0;
                        } else if constexpr (Mode == 3) {
                            const float loc = routed ? routed[idx] : 0.0f;
                            reinterpret_cast<float*>(y)[idx] = fmaf(bt, v0, loc);
                        }
                    }
                }
            }
        }
    }
}

void check_hip(const Fp8A8Gemm& g) {
    if (g.x == nullptr || g.x_scales == nullptr || g.w == nullptr || g.w_scales == nullptr || g.tokens <= 0 ||
        g.k % 32 != 0 || g.rows <= 0) {
        wavefire::log::error("wavefire", "fp8 gemm: invalid operands (rows %d, k %d, tokens %d)", g.rows, g.k, g.tokens);
        std::abort();
    }
}

}  // namespace

void fp8_a8_gemm_f32(const Fp8A8Gemm& g, float* y, void* stream) {
    check_hip(g);
    if (g.tokens >= 64 && g.rows >= 64) {
        const dim3 grid((g.rows + 127) / 128, (g.tokens + 127) / 128);
        fp8_a8_gemm_wmma_gfx12_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    } else {
        const dim3 grid((g.rows + 63) / 64, (g.tokens + 63) / 64);
        const int block = 128;
        fp8_a8_gemm_wmma_kernel<1><<<grid, block, 0, (cudaStream_t) stream>>>(
            g.x, g.x_scales, g.w, g.w_scales, g.rows, g.k, g.tokens, y, nullptr, nullptr);
    }
    if (cudaGetLastError() != cudaSuccess) { wavefire::log::error("wavefire", "fp8_a8_gemm_f32 failed"); std::abort(); }
}

}  // namespace wavefire::kernels
