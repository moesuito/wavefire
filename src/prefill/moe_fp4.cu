// src/prefill/moe_fp4.cu - see include/wavefire/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "wavefire/prefill/moe_fp4.hpp"

#include "wavefire/log.hpp"
#include "wavefire/gpu/runtime.hpp"
#include "wavefire/kernels/bf16_bits.hpp"
#include "wavefire/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace wavefire::prefill::fp4 {
namespace {

__device__ __forceinline__ float e2m1_lut(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15];
}
// The nearest E2M1 code, ties to the even one (BF16 rows over a 4-bit scale tie often), the value's own sign bit.
__device__ __forceinline__ uint8_t f32_to_e2m1(float v) {
    const float a = fabsf(v);
    const uint32_t c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.0f);
    return (uint8_t) ((__float_as_uint(v) >> 31) << 3 | c);
}
// A row's scale: its largest magnitude at the top of UE4M3 times E2M1. And its reciprocal, 0 where there is none.
__device__ __forceinline__ float row_scale(float amax) { return amax * (1.0f / (6.0f * 448.0f)); }
__device__ __forceinline__ float finite_inverse(float v) {
    const float r = v > 0.0f ? 1.0f / v : 0.0f;
    return r <= 3.402823466e38f ? r : 0.0f;
}
__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = uint32_t(b) & 0x7Fu;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t mant = u & 0x7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    if (exp == 15u && mant == 7u) return __uint_as_float(0x7FC00000u);
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}
__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    return __nv_cvt_float_to_fp8(fmaxf(0.0f, v), __NV_SATFINITE, __NV_E4M3) & 0x7fu;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}
__device__ __forceinline__ float eval_act(float g, float u, bool gelu, float cg, float cu, float lim, const float* tail) {
    const float sg = tail[0], su = tail[1], sd = tail[2];
    g *= sg;
    u *= su;
    float h;
    if (gelu) {
        h = gelu_tanh(g) * u;
    } else if (cg > 0.0f || cu > 0.0f) {
        const float gc = (cg > 0.0f) ? cg * tanhf(g / cg) : g;
        const float uc = (cu > 0.0f) ? cu * tanhf(u / cu) : u;
        h = (gc / (1.0f + expf(-g))) * uc;
    } else if (lim > 0.0f) {
        const float gc = fminf(g, lim);
        const float uc = fmaxf(-lim, fminf(lim, u));
        h = (gc / (1.0f + expf(-gc))) * (uc + 1.0f);
    } else {
        h = (g / (1.0f + expf(-g))) * u;
    }
    return h * sd;
}

// Flat row-major token planes: codes [rows][cols/2], then UE4M3 scales [rows][cols/16].
__host__ __device__ __forceinline__ size_t tok_scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols / 2 + 15) & ~size_t(15);
}

// Tile planes: each tile is 64 rows x cols values -> codes [64 * cols / 2] + scales [64 * cols / 16].
__host__ __device__ __forceinline__ size_t tile_stride_bytes(int64_t cols) {
    return (size_t) kTileTokens * ((size_t) cols / 2 + (size_t) cols / 16);
}

__global__ void plan_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    tile_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        acc += (cnt + kTileTokens - 1) / kTileTokens;
        tile_off[i + 1] = acc;
    }
}

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ tile_off,
                                   int32_t* __restrict__ blk_off) {
    if (threadIdx.x != 0) return;
    int32_t tacc = 0, bacc = 0;
    tile_off[0] = 0;
    blk_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        int32_t nt = (cnt + kTileTokens - 1) / kTileTokens;
        int32_t nb = (cnt + 2 * kTileTokens - 1) / (2 * kTileTokens);
        tacc += nt;
        bacc += nb;
        tile_off[i + 1] = tacc;
        blk_off[i + 1] = bacc;
    }
}

__global__ void rebase_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ out) {
    const int i = threadIdx.x;
    if (i <= n) out[i] = bounds[i] - bounds[0];
}

template <int InKind>  // 0=f32, 1=f16, 2=bf16
__global__ void quantize_tokens_kernel(const void* __restrict__ x, int64_t tokens, int64_t cols, int64_t ld,
                                       uint8_t* __restrict__ a4, float* __restrict__ gs, bool two) {
    const int64_t r = blockIdx.x;
    if (r >= tokens) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float rmax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
        else if constexpr (InKind == 1) v = wavefire::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = wavefire::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        rmax = fmaxf(rmax, fabsf(v));
    }
    rmax = warp_max(rmax);
    if (lane == 0) sm[warp] = rmax;
    __syncthreads();
    if (warp == 0) {
        rmax = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        rmax = warp_max(rmax);
        if (lane == 0) sm[0] = rmax;
    }
    __syncthreads();
    const float gscale = row_scale(sm[0]);
    if (tid == 0) gs[r] = gscale;
    const float inv_g = finite_inverse(gscale);
    const int64_t eff_cols = two ? 2 * cols : cols;
    uint8_t* codes = a4;
    uint8_t* scales = a4 + tok_scale_off(tokens, eff_cols);
    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int64_t c = g * 16 + j;
            float v = 0.0f;
            if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[r * ld + c];
            else if constexpr (InKind == 1) v = wavefire::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            else v = wavefire::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            vals[j] = v;
            gmax = fmaxf(gmax, fabsf(v));
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_g * (1.0f / 6.0f));
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = finite_inverse(s0);
        const int64_t g0 = two ? 2 * g : g;
        scales[r * (eff_cols / 16) + g0] = sb0;
        uint8_t* dst0 = codes + r * (eff_cols / 2) + g0 * 8;
        float rem[16];
        float rmax2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            dst0[j] = (uint8_t)((hi << 4) | lo);
            if (two) {
                rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
            }
        }
        if (two) {
            const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_g * (1.0f / 6.0f));
            const float s1 = ue4m3_to_f32(sb1) * gscale;
            const float inv1 = finite_inverse(s1);
            scales[r * (eff_cols / 16) + g0 + 1] = sb1;
            uint8_t* dst1 = codes + r * (eff_cols / 2) + (g0 + 1) * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                dst1[j] = (uint8_t)((hi << 4) | lo);
            }
        }
    }
}

__global__ void gather_tails_kernel(Product p, size_t tail_off, float* __restrict__ dst) {
    const int e = blockIdx.x;
    const int k = threadIdx.x;
    if (e >= p.n || k >= 4) return;
    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                        : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    dst[4 * e + k] = reinterpret_cast<const float*>(blob + tail_off)[k];
}

using v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int find_expert_for_tile(const int32_t* __restrict__ tile_off, int n, int32_t gtile) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= gtile) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

__device__ __forceinline__ uint32_t e2m1_pair_to_f16x2(uint32_t n0, uint32_t n1) {
    const uint32_t sel = ((n1 & 7u) << 24) | ((n0 & 7u) << 8);
    const uint32_t mag = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel);
    return mag | ((n0 & 8u) << 12) | ((n1 & 8u) << 28);
}

__device__ __forceinline__ _Float16 ue4m3_to_f16(uint8_t b) {
    const uint32_t u = uint32_t(b) & 0x7Fu;
    const uint32_t exp = u >> 3;
    const uint32_t mant = u & 7u;
    const uint16_t h = exp ? static_cast<uint16_t>(((exp + 8u) << 10) | (mant << 7))
                           : static_cast<uint16_t>(__builtin_amdgcn_perm(0x23222120u, 0x1E1C1800u, mant << 8));
    _Float16 out;
    __builtin_memcpy(&out, &h, 2);
    return out;
}

struct ActRaw { uint2 packed[2]; uint8_t sc[2]; bool valid[2]; };
struct WRaw   { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };

}  // namespace

size_t a4_bytes(int64_t rows, int64_t cols, int experts) {
    const int64_t max_tiles = (rows + kTileTokens - 1) / kTileTokens + experts;
    return (size_t) max_tiles * tile_stride_bytes(cols);
}
size_t scale_count(int64_t rows, int experts) {
    const int64_t max_tiles = (rows + kTileTokens - 1) / kTileTokens + experts;
    return (size_t) max_tiles * (size_t) kTileTokens;
}
void plan(const int32_t* bounds, int n, int32_t* tile_off, void* stream) {
    plan_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off);
}
void rebase(const int32_t* bounds, int n, int32_t* out, void* stream) {
    rebase_kernel<<<1, (unsigned)(n + 1), 0, (cudaStream_t) stream>>>(bounds, n, out);
}
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream) {
    plan_blocks_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off);
}
size_t token_bytes(int64_t tokens, int64_t cols) {
    return tok_scale_off(tokens, cols) + (size_t) tokens * (size_t)(cols / 16);
}
void quantize_tokens(const float* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream, bool two) {
    if (tokens <= 0) return;
    quantize_tokens_kernel<0><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, tokens, cols, ld, static_cast<uint8_t*>(a4), gs, two);
}
void quantize_tokens_f16(const uint16_t* x, int64_t tokens, int64_t cols, int64_t ld, void* a4, float* gs, void* stream) {
    if (tokens <= 0) return;
    quantize_tokens_kernel<1><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(
        x, tokens, cols, ld, static_cast<uint8_t*>(a4), gs, false);
}
template <int InKind, bool Two>
__global__ __launch_bounds__(128) void quantize_tiled_compact_kernel(
    const void* __restrict__ x, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
    uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols, int64_t ld) {
    const int32_t r0_all = bounds[0];
    const int32_t total_rows = bounds[n] - r0_all;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t ng = cols >> 4;
    const int64_t eff_cols = Two ? (2 * cols) : cols;
    const size_t t_stride = tile_stride_bytes(eff_cols);
    const size_t code_rb  = (size_t)(eff_cols >> 1);
    const size_t scale_rb = (size_t)(eff_cols >> 4);
    __shared__ float sm[4];

    for (int32_t r_idx = (int32_t) blockIdx.x; r_idx < total_rows; r_idx += (int32_t) gridDim.x) {
        const int32_t row = r0_all + r_idx;
        const int e = find_expert_for_tile(bounds, n, row);
        const int32_t local_r = row - bounds[e];
        const int32_t gtile = tile_off[e] + (local_r >> 6);
        const int32_t rt = local_r & 63;
        const int32_t src_r = ids ? ids[row] : row;

        uint8_t* tbase  = a4 + (size_t) gtile * t_stride;
        uint8_t* codes  = tbase + (size_t) rt * code_rb;
        uint8_t* scales = tbase + (size_t) kTileTokens * code_rb + (size_t) rt * scale_rb;

        if (ng <= 128) {
            float vals[16];
            float gmax = 0.0f;
            if (tid < ng) {
                const int64_t base_c = (int64_t) src_r * ld + (int64_t) tid * 16;
                if constexpr (InKind == 0) {
                    const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float4 p = xf[k];
                        vals[4 * k + 0] = p.x; vals[4 * k + 1] = p.y;
                        vals[4 * k + 2] = p.z; vals[4 * k + 3] = p.w;
                        gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                    }
                } else {
                    const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                    const uint4 p0 = x4[0], p1 = x4[1];
                    const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if constexpr (InKind == 1) {
                            vals[2 * k + 0] = wavefire::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = wavefire::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                        } else {
                            vals[2 * k + 0] = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                        }
                        gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
                    }
                }
            }
            float rmax = warp_max(gmax);
            if (lane == 0) sm[warp] = rmax;
            __syncthreads();
            if (warp == 0) {
                rmax = (lane < 4) ? sm[lane] : 0.0f;
                rmax = warp_max(rmax);
                if (lane == 0) sm[0] = rmax;
            }
            __syncthreads();
            const float gscale = row_scale(sm[0]);
            if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
            const float inv_g = finite_inverse(gscale);
            if (tid < ng) {
                const uint8_t sb0 = f32_to_ue4m3(gmax * inv_g * (1.0f / 6.0f));
                const float s0 = ue4m3_to_f32(sb0) * gscale;
                const float inv0 = finite_inverse(s0);
                const int64_t g0 = Two ? (2 * (int64_t) tid) : (int64_t) tid;
                scales[g0] = sb0;
                uint8_t b0[8];
                float rem[16];
                float rmax2 = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                    const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                    b0[j] = (uint8_t)((hi << 4) | lo);
                    if constexpr (Two) {
                        rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                        rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                        rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
                    }
                }
                uint2 pk0;
                __builtin_memcpy(&pk0, b0, 8);
                *reinterpret_cast<uint2*>(codes + g0 * 8) = pk0;
                if constexpr (Two) {
                    const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_g * (1.0f / 6.0f));
                    const float s1 = ue4m3_to_f32(sb1) * gscale;
                    const float inv1 = finite_inverse(s1);
                    scales[g0 + 1] = sb1;
                    uint8_t b1[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                        const uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                        b1[j] = (uint8_t)((hi << 4) | lo);
                    }
                    uint2 pk1;
                    __builtin_memcpy(&pk1, b1, 8);
                    *reinterpret_cast<uint2*>(codes + (g0 + 1) * 8) = pk1;
                }
            }
            __syncthreads();
            continue;
        }

        float rmax = 0.0f;
        for (int64_t g = tid; g < ng; g += 128) {
            const int64_t base_c = (int64_t) src_r * ld + g * 16;
            if constexpr (InKind == 0) {
                const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 p = xf[k];
                    rmax = fmaxf(rmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                }
            } else {
                const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                const uint4 p0 = x4[0], p1 = x4[1];
                const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float v0, v1;
                    if constexpr (InKind == 1) {
                        v0 = wavefire::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = wavefire::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        v0 = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                    }
                    rmax = fmaxf(rmax, fmaxf(fabsf(v0), fabsf(v1)));
                }
            }
        }
        rmax = warp_max(rmax);
        if (lane == 0) sm[warp] = rmax;
        __syncthreads();
        if (warp == 0) {
            rmax = (lane < 4) ? sm[lane] : 0.0f;
            rmax = warp_max(rmax);
            if (lane == 0) sm[0] = rmax;
        }
        __syncthreads();
        const float gscale = row_scale(sm[0]);
        if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
        const float inv_g = finite_inverse(gscale);

        for (int64_t g = tid; g < ng; g += 128) {
            float vals[16];
            float gmax = 0.0f;
            const int64_t base_c = (int64_t) src_r * ld + g * 16;
            if constexpr (InKind == 0) {
                const float4* xf = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + base_c);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float4 p = xf[k];
                    vals[4 * k + 0] = p.x; vals[4 * k + 1] = p.y;
                    vals[4 * k + 2] = p.z; vals[4 * k + 3] = p.w;
                    gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fmaxf(fabsf(p.z), fabsf(p.w))));
                }
            } else {
                const uint4* x4 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(x) + base_c);
                const uint4 p0 = x4[0], p1 = x4[1];
                const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if constexpr (InKind == 1) {
                        vals[2 * k + 0] = wavefire::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = wavefire::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        vals[2 * k + 0] = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = wavefire::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                    }
                    gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
                }
            }
            const uint8_t sb0 = f32_to_ue4m3(gmax * inv_g * (1.0f / 6.0f));
            const float s0 = ue4m3_to_f32(sb0) * gscale;
            const float inv0 = finite_inverse(s0);
            const int64_t g0 = Two ? (2 * g) : g;
            scales[g0] = sb0;
            uint8_t b0[8];
            float rem[16];
            float rmax2 = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                b0[j] = (uint8_t)((hi << 4) | lo);
                if constexpr (Two) {
                    rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                    rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                    rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
                }
            }
            uint2 pk0;
            __builtin_memcpy(&pk0, b0, 8);
            *reinterpret_cast<uint2*>(codes + g0 * 8) = pk0;
            if constexpr (Two) {
                const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_g * (1.0f / 6.0f));
                const float s1 = ue4m3_to_f32(sb1) * gscale;
                const float inv1 = finite_inverse(s1);
                scales[g0 + 1] = sb1;
                uint8_t b1[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                    const uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                    b1[j] = (uint8_t)((hi << 4) | lo);
                }
                uint2 pk1;
                __builtin_memcpy(&pk1, b1, 8);
                *reinterpret_cast<uint2*>(codes + (g0 + 1) * 8) = pk1;
            }
        }
        __syncthreads();
    }
}

void quantize(const float* x, const int32_t* ids, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
              float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream, bool two) {
    if (rows <= 0 || n <= 0) return;
    const unsigned grid = (unsigned) rows;
    if (two) {
        quantize_tiled_compact_kernel<0, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
            x, ids, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
    } else {
        quantize_tiled_compact_kernel<0, false><<<grid, 128, 0, (cudaStream_t) stream>>>(
            x, ids, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
    }
}
void quantize_f16(const uint16_t* x, const int32_t* bounds, const int32_t* tile_off, int n, void* a4,
                  float* gs, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    if (rows <= 0 || n <= 0) return;
    const unsigned grid = (unsigned) rows;
    quantize_tiled_compact_kernel<1, true><<<grid, 128, 0, (cudaStream_t) stream>>>(
        x, nullptr, bounds, tile_off, n, static_cast<uint8_t*>(a4), gs, cols, ld);
}

template <bool Two>
struct ActRaw256 {
    uint2 packed0;
    uint8_t sc0;
    bool valid;
};
template <>
struct ActRaw256<true> {
    uint2 packed0;
    uint2 packed1;
    uint8_t sc0;
    uint8_t sc1;
    bool valid;
};

__device__ __forceinline__ void dequant_e2m1_16(uint2 pk, uint8_t sb, v8f16& out0, v8f16& out1) {
    const _Float16 sc = ue4m3_to_f16(sb);
    const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
    const uint32_t w0 = pk.x, w1 = pk.y;
    uint32_t u0[4] = {
        e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 4) & 15u),
        e2m1_pair_to_f16x2((w0 >> 8) & 15u, (w0 >> 12) & 15u),
        e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 20) & 15u),
        e2m1_pair_to_f16x2((w0 >> 24) & 15u, w0 >> 28)
    };
    uint32_t u1[4] = {
        e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 4) & 15u),
        e2m1_pair_to_f16x2((w1 >> 8) & 15u, (w1 >> 12) & 15u),
        e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 20) & 15u),
        e2m1_pair_to_f16x2((w1 >> 24) & 15u, w1 >> 28)
    };
    v8f16 q0, q1;
    __builtin_memcpy(&q0, u0, 16);
    __builtin_memcpy(&q1, u1, 16);
    out0 = q0 * vsc;
    out1 = q1 * vsc;
}

__device__ __forceinline__ void load_w_raw_128_256(
    WRaw& r, const uint8_t* __restrict__ w0_base, int64_t n0, int64_t max_n,
    const uint8_t* __restrict__ w1_base, int64_t n1, int64_t max_n1, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (w1_base != nullptr) {
            if (lr < 64) {
                const int64_t gr = n0 + lr;
                if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
            } else {
                const int64_t gr = n1 + (lr - 64);
                if (gr < max_n1) wb = w1_base + gr * row_bytes + b * 36;
            }
        } else {
            const int64_t gr = n0 + lr;
            if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
        }
        r.valid[p] = (wb != nullptr);
        if (r.valid[p]) {
            r.sc[p] = wb[s];
            const uint8_t* wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<const uint32_t*>(wq);
            r.w1[p] = *reinterpret_cast<const uint32_t*>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_256(_Float16 (&sw)[128][72], const WRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sw[lr][s * 16];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst)     = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst + 8) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}

// 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=128, BN=128 (64 gate+64 up or 128 down), BK=32, 4x2 warps,
// hoisted row pointers, 2x weight reuse via blk_off, 20 KiB LDS (sa[128][40] + sw[128][40]) -> 3 WGs/CU on gfx11.
struct WRaw1 {
    uint32_t w0, w1;
    uint8_t sc;
    bool valid;
};

struct ActRawEx {
    uint2 packed0[2];
    uint2 packed1[2];
    uint8_t sc0[2];
    uint8_t sc1[2];
    bool valid[2];
};

struct ActRawEx256 {
    uint2 packed0;
    uint2 packed1;
    uint8_t sc0;
    uint8_t sc1;
    bool valid;
};

__device__ __forceinline__ void load_act_raw_64_ex_256(
    ActRawEx256& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile, bool two) {
    const int64_t eff_cols = two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols)) : nullptr;
    const int lr = tid >> 2;
    const int s  = tid & 3;
    r.valid = (lr < tile_rows);
    if (r.valid) {
        const int64_t g  = b * 4 + s;
        const int64_t g0 = two ? (2 * g) : g;
        const uint8_t* c_ptr;
        const uint8_t* s_ptr;
        if (tiled_src) {
            c_ptr = tbase + (size_t) lr * code_row_bytes + (size_t) g0 * 8;
            s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g0;
        } else {
            const int32_t tok = ids[row_base + lr];
            c_ptr = a_codes_base + (size_t) tok * code_row_bytes + (size_t) g0 * 8;
            s_ptr = a_scales_base + (size_t) tok * scale_row_bytes + (size_t) g0;
        }
        r.packed0 = *reinterpret_cast<const uint2*>(c_ptr);
        r.sc0     = s_ptr[0];
        if (two) {
            r.packed1 = *reinterpret_cast<const uint2*>(c_ptr + 8);
            r.sc1     = s_ptr[1];
        }
    }
}

__device__ __forceinline__ void store_act_tile_64_ex_256(_Float16 (&sa)[64][72], const ActRawEx256& r, int tid, bool two) {
    const int lr = tid >> 2;
    const int s  = tid & 3;
    _Float16* dst = &sa[lr][s * 16];
    if (r.valid) {
        v8f16 q0, q1;
        dequant_e2m1_16(r.packed0, r.sc0, q0, q1);
        if (two) {
            v8f16 r0, r1;
            dequant_e2m1_16(r.packed1, r.sc1, r0, r1);
            q0 = q0 + r0;
            q1 = q1 + r1;
        }
        *reinterpret_cast<v8f16*>(dst)     = q0;
        *reinterpret_cast<v8f16*>(dst + 8) = q1;
    } else {
        const v8f16 z = {0,0,0,0,0,0,0,0};
        *reinterpret_cast<v8f16*>(dst)     = z;
        *reinterpret_cast<v8f16*>(dst + 8) = z;
    }
}

struct WRaw128_256 { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };

using GBytePtr = const uint8_t __attribute__((address_space(1)))*;
using GU32Ptr  = const uint32_t __attribute__((address_space(1)))*;

__device__ __forceinline__ void load_w_raw_128_256(
    WRaw128_256& r, GBytePtr __restrict__ w0_base, GBytePtr __restrict__ w1_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + (lr < 64 ? lr : (lr - 64));
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            GBytePtr wb = (lr < 64 ? w0_base : w1_base) + gr * row_bytes + b * 36;
            r.sc[p] = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<GU32Ptr>(wq);
            r.w1[p] = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    }
}

__device__ __forceinline__ void load_w_raw_128_single_256(
    WRaw128_256& r, GBytePtr __restrict__ w0_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + lr;
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            GBytePtr wb = w0_base + gr * row_bytes + b * 36;
            r.sc[p] = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            r.w0[p] = *reinterpret_cast<GU32Ptr>(wq);
            r.w1[p] = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_256(_Float16 (&sw)[128][72], const WRaw128_256& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 256 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sw[lr][s * 16];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(w0 & 15u, (w0 >> 8) & 15u),
                e2m1_pair_to_f16x2((w0 >> 16) & 15u, (w0 >> 24) & 15u),
                e2m1_pair_to_f16x2(w1 & 15u, (w1 >> 8) & 15u),
                e2m1_pair_to_f16x2((w1 >> 16) & 15u, (w1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((w0 >> 4) & 15u, (w0 >> 12) & 15u),
                e2m1_pair_to_f16x2((w0 >> 20) & 15u, w0 >> 28),
                e2m1_pair_to_f16x2((w1 >> 4) & 15u, (w1 >> 12) & 15u),
                e2m1_pair_to_f16x2((w1 >> 20) & 15u, w1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dst)     = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst + 8) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst)     = z;
            *reinterpret_cast<v8f16*>(dst + 8) = z;
        }
    }
}




template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_wide_kernel(Product p) {
    int e = 0;
    int32_t local_r0 = 0;
    int32_t gtile = 0;
    if (p.tile_off != nullptr) {
        const int32_t t0 = p.tile_off[0];
        const int32_t total_tiles = p.tile_off[p.n] - t0;
        const int32_t tile_id = (int32_t) blockIdx.y;
        if (tile_id >= total_tiles) return;
        gtile = t0 + tile_id;
        e = find_expert_for_tile(p.tile_off, p.n, gtile);
        local_r0 = (gtile - p.tile_off[e]) * kTileTokens;
    } else {
        const int32_t b0 = p.blk_off[0];
        const int32_t total_blks = p.blk_off[p.n] - b0;
        const int32_t blk_id = (int32_t)(blockIdx.y >> 1);
        const int32_t half   = (int32_t)(blockIdx.y & 1);
        if (blk_id >= total_blks) return;
        const int32_t gblk = b0 + blk_id;
        e = find_expert_for_tile(p.blk_off, p.n, gblk);
        local_r0 = ((gblk - p.blk_off[e]) * 2 + half) * kTileTokens;
    }
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e]
                           : (uintptr_t)(p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    GBytePtr w = reinterpret_cast<GBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nblk = p.w_cols / 64;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = p.two ? (2 * p.w_cols) : p.w_cols;
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));

    alignas(16) __shared__ _Float16 sa[64][72];
    alignas(16) __shared__ _Float16 sw[128][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    ActRawEx256 ar; WRaw128_256 wr;
    if (nblk > 0) {
        load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, 0, tid, tiled_src, gtile, p.two);
        if constexpr (Swiglu)
            load_w_raw_128_256(wr, w, w + out_cols * row_bytes, n0, out_cols, row_bytes, 0, tid);
        else
            load_w_raw_128_single_256(wr, w, n0, out_cols, row_bytes, 0, tid);
        store_act_tile_64_ex_256(sa, ar, tid, p.two);
        store_w_tile_128_256(sw, wr, tid);
        __syncthreads();
    }

    if constexpr (Swiglu) {
        const int wm = warp >> 1;   // 0..3 -> 16 rows each
        const int wn = warp & 1;    // 0..1 -> 32 gate + 32 up cols each
        v8f32 acc_g[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        v8f32 acc_u[2] = {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}};
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile, p.two);
                load_w_raw_128_256(wr, w, w + out_cols * row_bytes, n0, out_cols, row_bytes, blk + 1, tid);
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const v8f16 bg = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    const v8f16 bu = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    acc_g[nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg, acc_g[nj]);
                    acc_u[nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu, acc_u[nj]);
                }
            }
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_64_ex_256(sa, ar, tid, p.two);
                store_w_tile_128_256(sw, wr, tid);
                __syncthreads();
            }
        }
        using GF32Ptr = const float __attribute__((address_space(1)))*;
        GF32Ptr tail = reinterpret_cast<GF32Ptr>(blob_u + p.tail_off);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 16 + (lane >> 4) * 8 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
            const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
                const int64_t o = n0 + wn * 32 + nj * 16 + l_row;
                if (o < out_cols) {
                    const float v = eval_act(acc_g[nj][i] * gscale, acc_u[nj][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, (const float*) tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = wavefire::kernels::f16_from_f32(v);
                    else p.dst[dst_row * p.ld_dst + o] = v;
                }
            }
        }
    } else {
        const int wm = warp >> 2;   // 0..1 -> 32 rows each
        const int wn = warp & 3;    // 0..3 -> 32 cols each
        v8f32 acc[2][2] = {
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
            { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
        };
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_act_raw_64_ex_256(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile, p.two);
                load_w_raw_128_single_256(wr, w, n0, out_cols, row_bytes, blk + 1, tid);
            }
#pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const v8f16 b = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + nj * 16 + l_row][ks + l_hk]);
                    acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                    acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                }
            }
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_64_ex_256(sa, ar, tid, p.two);
                store_w_tile_128_256(sw, wr, tid);
                __syncthreads();
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) {
                    const int64_t o = n0 + wn * 32 + nj * 16 + l_row;
                    if (o < out_cols) {
                        const float v = acc[mi][nj][i] * gscale;
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = wavefire::kernels::f16_from_f32(v);
                        else p.dst[dst_row * p.ld_dst + o] = v;
                    }
                }
            }
        }
    }
}


// Native gfx12 BM=128, BN=128, BK=32 FP16 WMMA kernel (256 threads = 4x2 warps, 16 KiB XOR-swizzled LDS).
// Doubles weight reuse (128 tokens/WG via blk_off), halves weight loads & dequant, hoists row pointers, and uses LDS-only barriers.
template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_128_gfx12_kernel(Product p) {
    const int32_t b0 = p.blk_off[0];
    const int32_t total_blks = p.blk_off[p.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;
    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(p.blk_off, p.n, gblk);
    const int32_t blk_in_e = gblk - p.blk_off[e];
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t row_base = r0 + blk_in_e * 128;
    const int32_t blk_rows = min(128, r1 - row_base);
    if (blk_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e]
                           : (uintptr_t)(p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(blob_u);
    GBytePtr w = reinterpret_cast<GBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nhalf = p.w_cols / 32;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));
    const int32_t gtile0 = tiled_src ? (p.tile_off[e] + blk_in_e * 2) : 0;

    // 16 KiB total LDS with 16-byte XOR swizzle ((row >> 1) & 3): 0 bank conflicts on ds_load_b128.
    alignas(16) __shared__ _Float16 sa[128][32];
    alignas(16) __shared__ _Float16 sw[128][32];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 64 weight cols each (32 gate + 32 up if Swiglu)
    const int l_row = lane & 15;
    const int l_half = lane >> 4;
    const int r_swz = (l_row >> 1) & 3;
    const int k_off0 = ((0 + l_half) ^ r_swz) * 8;
    const int k_off1 = ((2 + l_half) ^ r_swz) * 8;

    // Precompute per-thread activation and weight pointers for BK=32 (1 sub-block of 16 per thread).
    const int lr = tid >> 1;     // 0..127
    const int sl = tid & 1;      // 0..1 sub-block within K=32
    const int st_swz = (lr >> 1) & 3;
    const int st_off0 = ((sl * 2 + 0) ^ st_swz) * 8;
    const int st_off1 = ((sl * 2 + 1) ^ st_swz) * 8;
    const bool a_valid = (lr < blk_rows);
    const uint8_t* a_c_ptr = nullptr;
    const uint8_t* a_s_ptr = nullptr;
    if (a_valid) {
        const size_t sl_c = (size_t)(Two ? (2 * sl) : sl) * 8;
        const size_t sl_s = (size_t)(Two ? (2 * sl) : sl);
        if (tiled_src) {
            const int32_t gt = gtile0 + (lr >> 6);
            const int lrt = lr & 63;
            const uint8_t* tbase = base_a + (size_t) gt * tile_stride_bytes(eff_cols);
            a_c_ptr = tbase + (size_t) lrt * code_row_bytes + sl_c;
            a_s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lrt * scale_row_bytes + sl_s;
        } else {
            const int32_t tok = p.ids[row_base + lr];
            a_c_ptr = base_a  + (size_t) tok * code_row_bytes  + sl_c;
            a_s_ptr = base_as + (size_t) tok * scale_row_bytes + sl_s;
        }
    }

    const int64_t gr = Swiglu ? (n0 + (lr < 64 ? lr : (lr - 64))) : (n0 + lr);
    const bool w_valid = (gr < out_cols);
    GBytePtr w_row_ptr = nullptr;
    if (w_valid) {
        GBytePtr wb0 = (Swiglu && lr >= 64) ? (w + out_cols * row_bytes) : w;
        w_row_ptr = wb0 + gr * row_bytes;
    }

    constexpr size_t a_c_step = Two ? 32u : 16u;
    constexpr size_t a_s_step = Two ? 4u  : 2u;

    uint2 ap0{}, ap1{}; uint8_t as0 = 0, as1 = 0;
    uint32_t ww0 = 0, ww1 = 0; uint8_t ws0 = 0;

    auto prefetch = [&](int64_t hb) {
        if (a_valid) {
            const uint8_t* cp = a_c_ptr + (size_t) hb * a_c_step;
            const uint8_t* sp = a_s_ptr + (size_t) hb * a_s_step;
            ap0 = *reinterpret_cast<const uint2*>(cp);
            as0 = sp[0];
            if constexpr (Two) {
                ap1 = *reinterpret_cast<const uint2*>(cp + 8);
                as1 = sp[1];
            }
        }
        if (w_valid) {
            const int64_t blk = hb >> 1;
            const int s = (int)((hb & 1) * 2 + sl);
            GBytePtr wb = w_row_ptr + blk * 36;
            ws0 = wb[s];
            GBytePtr wq = wb + 4 + s * 8;
            ww0 = *reinterpret_cast<GU32Ptr>(wq);
            ww1 = *reinterpret_cast<GU32Ptr>(wq + 4);
        }
    };

    auto store_tiles = [&]() {
        _Float16* da0 = &sa[lr][st_off0];
        _Float16* da1 = &sa[lr][st_off1];
        if (a_valid) {
            v8f16 q0, q1;
            dequant_e2m1_16(ap0, as0, q0, q1);
            if constexpr (Two) {
                v8f16 r0, r1;
                dequant_e2m1_16(ap1, as1, r0, r1);
                q0 = q0 + r0;
                q1 = q1 + r1;
            }
            *reinterpret_cast<v8f16*>(da0) = q0;
            *reinterpret_cast<v8f16*>(da1) = q1;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(da0) = z;
            *reinterpret_cast<v8f16*>(da1) = z;
        }
        _Float16* dw0 = &sw[lr][st_off0];
        _Float16* dw1 = &sw[lr][st_off1];
        if (w_valid) {
            const _Float16 sc = ue4m3_to_f16(ws0);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            uint32_t u0[4] = {
                e2m1_pair_to_f16x2(ww0 & 15u, (ww0 >> 8) & 15u),
                e2m1_pair_to_f16x2((ww0 >> 16) & 15u, (ww0 >> 24) & 15u),
                e2m1_pair_to_f16x2(ww1 & 15u, (ww1 >> 8) & 15u),
                e2m1_pair_to_f16x2((ww1 >> 16) & 15u, (ww1 >> 24) & 15u)
            };
            uint32_t u1[4] = {
                e2m1_pair_to_f16x2((ww0 >> 4) & 15u, (ww0 >> 12) & 15u),
                e2m1_pair_to_f16x2((ww0 >> 20) & 15u, ww0 >> 28),
                e2m1_pair_to_f16x2((ww1 >> 4) & 15u, (ww1 >> 12) & 15u),
                e2m1_pair_to_f16x2((ww1 >> 20) & 15u, ww1 >> 28)
            };
            v8f16 q0, q1;
            __builtin_memcpy(&q0, u0, 16);
            __builtin_memcpy(&q1, u1, 16);
            *reinterpret_cast<v8f16*>(dw0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dw1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dw0) = z;
            *reinterpret_cast<v8f16*>(dw1) = z;
        }
    };

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    if (nhalf > 0) {
        prefetch(0);
        store_tiles();
        lds_sync();
    }

    if constexpr (Swiglu) {
        v8f32 acc_g[2][2] = {{{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}, {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}};
        v8f32 acc_u[2][2] = {{{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}, {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}};
        for (int64_t hb = 0; hb < nhalf; ++hb) {
            if (hb + 1 < nhalf) prefetch(hb + 1);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                const int k_off = (ks_i == 0) ? k_off0 : k_off1;
                const v8f16 a0  = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][k_off]);
                const v8f16 a1  = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][k_off]);
                const v8f16 bg0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][k_off]);
                const v8f16 bg1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][k_off]);
                const v8f16 bu0 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 0  + l_row][k_off]);
                const v8f16 bu1 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 16 + l_row][k_off]);
                acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g[0][0]);
                acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g[0][1]);
                acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg0, acc_g[1][0]);
                acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg1, acc_g[1][1]);
                acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u[0][0]);
                acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u[0][1]);
                acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu0, acc_u[1][0]);
                acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu1, acc_u[1][1]);
            }
            if (hb + 1 < nhalf) {
                lds_sync();
                store_tiles();
                lds_sync();
            }
        }
        const float* tail = p.tail_off ? reinterpret_cast<const float*>(blob + p.tail_off) : nullptr;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const int64_t o0 = n0 + wn * 32 + d_col;
        const int64_t o1 = n0 + wn * 32 + 16 + d_col;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = wm * 32 + mi * 16 + d_r0 + i;
                if (lr_out < blk_rows) {
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src ? p.gs[(int64_t)(gtile0 + (lr_out >> 6)) * kTileTokens + (lr_out & 63)]
                                                   : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                    if (o0 < out_cols) {
                        const float h = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale,
                                                 p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = wavefire::kernels::f16_from_f32(h);
                        else p.dst[dst_row * p.ld_dst + o0] = h;
                    }
                    if (o1 < out_cols) {
                        const float h = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale,
                                                 p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = wavefire::kernels::f16_from_f32(h);
                        else p.dst[dst_row * p.ld_dst + o1] = h;
                    }
                }
            }
        }
    } else {
        v8f32 acc[2][4] = {
            {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}},
            {{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0},{0,0,0,0,0,0,0,0}}
        };
        for (int64_t hb = 0; hb < nhalf; ++hb) {
            if (hb + 1 < nhalf) prefetch(hb + 1);
#pragma unroll
            for (int ks_i = 0; ks_i < 2; ++ks_i) {
                const int k_off = (ks_i == 0) ? k_off0 : k_off1;
                const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][k_off]);
                const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][k_off]);
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) {
                    const v8f16 b = *reinterpret_cast<const v8f16*>(&sw[wn * 64 + nj * 16 + l_row][k_off]);
                    acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                    acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                }
            }
            if (hb + 1 < nhalf) {
                lds_sync();
                store_tiles();
                lds_sync();
            }
        }
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr_out = wm * 32 + mi * 16 + d_r0 + i;
                if (lr_out < blk_rows) {
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src ? p.gs[(int64_t)(gtile0 + (lr_out >> 6)) * kTileTokens + (lr_out & 63)]
                                                   : p.gs[p.ids[row]];
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                        if (o < out_cols) {
                            const float v = acc[mi][nj][i] * gscale;
                            const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = wavefire::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
    }
}


void run(const Product& p, void* stream) {
    if (p.n <= 0) return;
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    if ((p.w_cols & 63) == 0 && (p.tile_off != nullptr || p.blk_off != nullptr)) {
        const unsigned max_tiles = p.blocks > 0
            ? (unsigned)(p.blocks * 2)
            : (unsigned)(((p.max_rows + kTileTokens - 1) / kTileTokens) * p.n);
        if (max_tiles > 0) {
            if (p.blk_off != nullptr && p.blocks > 0) {
                const unsigned max_blks = (unsigned) p.blocks;
                if (p.swiglu) {
                    dim3 grid((unsigned)((out_cols + 63) / 64), max_blks);
                    if (p.two) moe_fp4_run_wmma_128_gfx12_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    else moe_fp4_run_wmma_128_gfx12_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                } else {
                    dim3 grid((unsigned)((out_cols + 127) / 128), max_blks);
                    if (p.two) moe_fp4_run_wmma_128_gfx12_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    else moe_fp4_run_wmma_128_gfx12_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                }
            } else if (p.swiglu) {
                dim3 grid((unsigned)((out_cols + 63) / 64), max_tiles);
                moe_fp4_run_wmma_wide_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            } else {
                dim3 grid((unsigned)((out_cols + 127) / 128), max_tiles);
                moe_fp4_run_wmma_wide_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            }
            return;
        }
    }
    wavefire::log::error("wavefire", "prefill fp4: no kernel for this product (%lld columns, %d experts; it needs columns in whole "
                       "64s, the tile or block table and the row count)", (long long) p.w_cols, p.n);
    std::exit(1);
}
void gather_tails(const Product& p, size_t tail_off, float* dst, void* stream) {
    if (p.n <= 0) return;
    gather_tails_kernel<<<(unsigned) p.n, 4, 0, (cudaStream_t) stream>>>(p, tail_off, dst);
}
void run_experts(const Group& g, int i0, int n, void* stream) {
    const int64_t row0 = g.bounds_host[i0];
    const int64_t rows = g.bounds_host[i0 + n] - row0;
    if (rows <= 0) return;
    int64_t max_r = 0;
    for (int i = 0; i < n; ++i) max_r = std::max<int64_t>(max_r, g.bounds_host[i0 + i + 1] - g.bounds_host[i0 + i]);
    rebase(g.bounds_dev + i0, n, g.rel, stream);
    int dev = 0;
    (void) cudaGetDevice(&dev);
    static int32_t* s_blk_off[64] = {};
    int32_t* blk_off = nullptr;
    if (dev >= 0 && dev < 64 && n < 1024) {
        if (!s_blk_off[dev]) {
            (void) cudaMalloc(&s_blk_off[dev], 1024 * sizeof(int32_t));
        }
        blk_off = s_blk_off[dev];
    }
    if (blk_off) {
        plan_blocks(g.rel, n, g.toh, blk_off, stream);
    } else {
        plan(g.rel, n, g.toh, stream);
    }
    Product gu{};
    gu.n = n;
    for (int i = 0; i < n; ++i) gu.blob[i] = g.blob[i0 + i];
    gu.w_off = 0;
    gu.w_rows = 2 * g.ff;
    gu.w_cols = g.n_embd;
    gu.a4 = g.a4x;
    gu.gs = g.gsx;
    gu.bounds = g.rel;
    gu.tile_off = g.toh;
    gu.blk_off = blk_off;
    gu.dst = g.h;
    gu.ld_dst = g.ff;
    gu.max_rows = max_r;
    gu.swiglu = true;
    gu.ids = g.ids + row0;
    gu.tokens = g.tokens;
    gu.tail_off = g.tail_off;
    run(gu, stream);

    quantize(g.h, nullptr, g.rel, g.toh, n, g.a4h, g.gsh, g.ff, g.ff, max_r, stream, false);

    Product dn{};
    dn.n = n;
    for (int i = 0; i < n; ++i) dn.blob[i] = g.blob[i0 + i];
    dn.w_off = g.down_off;
    dn.w_rows = g.n_embd;
    dn.w_cols = g.ff;
    dn.a4 = g.a4h;
    dn.gs = g.gsh;
    dn.bounds = g.rel;
    dn.tile_off = g.toh;
    dn.blk_off = blk_off;
    dn.dst = g.dm + row0 * g.n_embd;
    dn.ld_dst = g.n_embd;
    dn.max_rows = max_r;
    run(dn, stream);
}
int run_length(const Group& g, int i0, int64_t row_cap) {
    int n = 1;
    const int64_t start = g.bounds_host[i0];
    while (i0 + n < g.n && g.bounds_host[i0 + n + 1] - start <= row_cap) ++n;
    return n;
}
int run_group(const Group& g, int64_t row_cap, void* stream) {
    int runs = 0;
    for (int i = 0; i < g.n;) {
        const int len = run_length(g, i, row_cap);
        run_experts(g, i, len, stream);
        i += len;
        ++runs;
    }
    return runs;
}
void warm() {}

}  // namespace wavefire::prefill::fp4
