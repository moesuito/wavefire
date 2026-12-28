// src/prefill/moe_fp4.cu - see include/basalt/prefill/moe_fp4.hpp.
// The block-scaled MMA wrapper and the tile structure (64-token tiles x 128 weight rows, eight warps, activation
// fragments through ldmatrix, scale registers per 64-wide K step) follow Infernix's grouped NVFP4 GEMM
// (src/ops/offloaded_sparse_moe/cuda/wide_expert.cuh, src/ops/common/mma.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/prefill/moe_fp4.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace basalt::prefill::fp4 {
namespace {

__device__ __forceinline__ float e2m1_lut(uint8_t nib) {
    static constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kLut[nib & 15];
}
__device__ __forceinline__ uint8_t f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t c;
    if (a < 0.25f) c = 0;
    else if (a < 0.75f) c = 1;
    else if (a < 1.25f) c = 2;
    else if (a < 1.75f) c = 3;
    else if (a < 2.5f) c = 4;
    else if (a < 3.5f) c = 5;
    else if (a < 5.0f) c = 6;
    else c = 7;
    return sign | c;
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
                                   int32_t* __restrict__ blk_off, int32_t* __restrict__ blk_gate) {
    if (threadIdx.x != 0) return;
    int32_t tacc = 0, bacc = 0;
    tile_off[0] = 0;
    blk_off[0] = 0;
    if (blk_gate) blk_gate[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        int32_t nt = (cnt + kTileTokens - 1) / kTileTokens;
        int32_t nb = (cnt + 2 * kTileTokens - 1) / (2 * kTileTokens);
        tacc += nt;
        bacc += nb;
        tile_off[i + 1] = tacc;
        blk_off[i + 1] = bacc;
        if (blk_gate) blk_gate[i + 1] = bacc;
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
        else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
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
    const float gscale = sm[0] / (6.0f * 448.0f);
    if (tid == 0) gs[r] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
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
            else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[r * ld + c]);
            vals[j] = v;
            gmax = fmaxf(gmax, fabsf(v));
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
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
            const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
            const float s1 = ue4m3_to_f32(sb1) * gscale;
            const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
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

template <int InKind>
__global__ void quantize_tiled_kernel(const void* __restrict__ x, const int32_t* __restrict__ ids,
                                      const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
                                      uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols, int64_t ld, bool two) {
    const int32_t r = bounds[0] + (int32_t) blockIdx.x;
    if (r >= bounds[n]) return;
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (bounds[mid] <= r) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t local_r = r - bounds[e];
    const int32_t src_r = ids ? ids[r] : r;
    const int32_t tile = tile_off[e] + (local_r / kTileTokens);
    const int32_t rt = local_r % kTileTokens;

    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float rmax = 0.0f;
    for (int64_t c = tid; c < cols; c += blockDim.x) {
        float v = 0.0f;
        if constexpr (InKind == 0) v = reinterpret_cast<const float*>(x)[(int64_t) src_r * ld + c];
        else if constexpr (InKind == 1) v = basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[(int64_t) src_r * ld + c]);
        else v = basalt::kernels::f32_from_bf16(reinterpret_cast<const uint16_t*>(x)[(int64_t) src_r * ld + c]);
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
    const float gscale = sm[0] / (6.0f * 448.0f);
    if (tid == 0) gs[(int64_t) tile * kTileTokens + rt] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    const int64_t eff_cols = two ? 2 * cols : cols;
    uint8_t* tbase = a4 + (size_t) tile * tile_stride_bytes(eff_cols);
    uint8_t* codes = tbase + (size_t) rt * (size_t)(eff_cols / 2);
    uint8_t* scales = tbase + (size_t) kTileTokens * (size_t)(eff_cols / 2) + (size_t) rt * (size_t)(eff_cols / 16);
    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
        if constexpr (InKind == 0) {
            const float* row_p = reinterpret_cast<const float*>(x) + (int64_t) src_r * ld + g * 16;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 q = *reinterpret_cast<const float4*>(row_p + k * 4);
                vals[k * 4 + 0] = q.x; vals[k * 4 + 1] = q.y; vals[k * 4 + 2] = q.z; vals[k * 4 + 3] = q.w;
                gmax = fmaxf(gmax, fmaxf(fmaxf(fabsf(q.x), fabsf(q.y)), fmaxf(fabsf(q.z), fabsf(q.w))));
            }
        } else if constexpr (InKind == 1) {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(x) + (int64_t) src_r * ld + g * 16;
            const uint4 q0 = *reinterpret_cast<const uint4*>(row_p);
            const uint4 q1 = *reinterpret_cast<const uint4*>(row_p + 8);
            const uint32_t u[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v0 = basalt::kernels::f32_from_f16((uint16_t)(u[k] & 0xFFFFu));
                const float v1 = basalt::kernels::f32_from_f16((uint16_t)(u[k] >> 16));
                vals[2 * k] = v0; vals[2 * k + 1] = v1;
                gmax = fmaxf(gmax, fmaxf(fabsf(v0), fabsf(v1)));
            }
        } else {
            const uint16_t* row_p = reinterpret_cast<const uint16_t*>(x) + (int64_t) src_r * ld + g * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float v = basalt::kernels::f32_from_bf16(row_p[j]);
                vals[j] = v;
                gmax = fmaxf(gmax, fabsf(v));
            }
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
        const int64_t g0 = two ? 2 * g : g;
        scales[g0] = sb0;
        float rem[16];
        float rmax2 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            codes[g0 * 8 + j] = (uint8_t)((hi << 4) | lo);
            if (two) {
                rem[2 * j]     = vals[2 * j]     - e2m1_lut(lo) * s0;
                rem[2 * j + 1] = vals[2 * j + 1] - e2m1_lut(hi) * s0;
                rmax2 = fmaxf(rmax2, fmaxf(fabsf(rem[2 * j]), fabsf(rem[2 * j + 1])));
            }
        }
        if (two) {
            const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
            const float s1 = ue4m3_to_f32(sb1) * gscale;
            const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
            scales[g0 + 1] = sb1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t lo = f32_to_e2m1(rem[2 * j] * inv1);
                uint8_t hi = f32_to_e2m1(rem[2 * j + 1] * inv1);
                codes[(g0 + 1) * 8 + j] = (uint8_t)((hi << 4) | lo);
            }
        }
    }
}

__device__ __forceinline__ float dot_nvfp4_row(const uint8_t* w_row_blocks, const uint8_t* a_codes,
                                               const uint8_t* a_scales, int64_t w_cols, bool two) {
    const int64_t nblk = w_cols / 64;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 36;
        const uint8_t* wd = wb;
        const uint8_t* wq = wb + 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float ws = ue4m3_to_f32(wd[s]);
            const int64_t g = b * 4 + s;
            const int64_t g0 = two ? 2 * g : g;
            const float as0 = ue4m3_to_f32(a_scales[g0]);
            const uint8_t* ac0 = a_codes + g0 * 8;
            float sub0 = 0.0f;
            float sub1 = 0.0f;
            const float as1 = two ? ue4m3_to_f32(a_scales[g0 + 1]) : 0.0f;
            const uint8_t* ac1 = two ? (a_codes + (g0 + 1) * 8) : nullptr;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                // ggml NVFP4: wq[8*s + j] holds value 16*s + j (low) and 16*s + j + 8 (high).
                const uint8_t wbyte = wq[8 * s + j];
                const float w_lo = e2m1_lut(wbyte & 15);
                const float w_hi = e2m1_lut(wbyte >> 4);
                // Activation byte k holds 2k (low) and 2k+1 (high).
                // Index j is in [0..7], index j+8 is in [8..15].
                const uint8_t ab_lo = ac0[j >> 1];
                const float a_lo = e2m1_lut((j & 1) ? (ab_lo >> 4) : (ab_lo & 15));
                const uint8_t ab_hi = ac0[(j + 8) >> 1];
                const float a_hi = e2m1_lut((j & 1) ? (ab_hi >> 4) : (ab_hi & 15));
                sub0 = fmaf(w_lo, a_lo, fmaf(w_hi, a_hi, sub0));
                if (two) {
                    const uint8_t ab1_lo = ac1[j >> 1];
                    const float a1_lo = e2m1_lut((j & 1) ? (ab1_lo >> 4) : (ab1_lo & 15));
                    const uint8_t ab1_hi = ac1[(j + 8) >> 1];
                    const float a1_hi = e2m1_lut((j & 1) ? (ab1_hi >> 4) : (ab1_hi & 15));
                    sub1 = fmaf(w_lo, a1_lo, fmaf(w_hi, a1_hi, sub1));
                }
            }
            sum = fmaf(sub0, ws * as0, sum);
            if (two) sum = fmaf(sub1, ws * as1, sum);
        }
    }
    return sum;
}

__global__ void moe_fp4_run_kernel(Product p) {
    const int e = blockIdx.z;
    if (e >= p.n) return;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;

    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_cols) return;

    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                        : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    const uint8_t* w = blob + p.w_off;
    const int64_t row_bytes = (p.w_cols / 64) * 36;

    const uint8_t* ac = nullptr;
    const uint8_t* as = nullptr;
    float gscale = 1.0f;
    const int64_t eff_cols = p.two ? 2 * p.w_cols : p.w_cols;
    if (p.ids && !p.tile_off) {
        const int32_t tok = p.ids[row];
        const auto* base_a = static_cast<const uint8_t*>(p.a4);
        ac = base_a + (size_t) tok * (size_t)(eff_cols / 2);
        as = base_a + tok_scale_off(p.tokens, eff_cols) + (size_t) tok * (size_t)(eff_cols / 16);
        gscale = p.gs[tok];
    } else {
        const int32_t tile = p.tile_off[e] + (local_r / kTileTokens);
        const int32_t rt = local_r % kTileTokens;
        const uint8_t* tbase = static_cast<const uint8_t*>(p.a4) + (size_t) tile * tile_stride_bytes(eff_cols);
        ac = tbase + (size_t) rt * (size_t)(eff_cols / 2);
        as = tbase + (size_t) kTileTokens * (size_t)(eff_cols / 2) + (size_t) rt * (size_t)(eff_cols / 16);
        gscale = p.gs[(int64_t) tile * kTileTokens + rt];
    }

    float out_val;
    if (p.swiglu) {
        const float g = dot_nvfp4_row(w + o * row_bytes, ac, as, p.w_cols, p.two) * gscale;
        const float u = dot_nvfp4_row(w + (o + out_cols) * row_bytes, ac, as, p.w_cols, p.two) * gscale;
        const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
        out_val = eval_act(g, u, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
    } else {
        out_val = dot_nvfp4_row(w + o * row_bytes, ac, as, p.w_cols, p.two) * gscale;
    }

    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(out_val);
    else p.dst[dst_row * p.ld_dst + o] = out_val;
}

__global__ void gather_tails_kernel(Product p, size_t tail_off, float* __restrict__ dst) {
    const int e = blockIdx.x;
    const int k = threadIdx.x;
    if (e >= p.n || k >= 4) return;
    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                        : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
    dst[4 * e + k] = reinterpret_cast<const float*>(blob + tail_off)[k];
}

__global__ void batch_gate_up_kernel(Batch b) {
    const int e = blockIdx.z;
    if (e >= b.n) return;
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= b.ff) return;

    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int32_t tok = b.ids[row];
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* ac = base_a + (size_t) tok * (size_t)(b.n_embd / 2);
    const uint8_t* as = base_a + tok_scale_off(b.tokens, b.n_embd) + (size_t) tok * (size_t)(b.n_embd / 16);
    const float gscale = b.gsx[tok];

    const float g = dot_nvfp4_row(blob + o * row_bytes, ac, as, b.n_embd, false) * gscale;
    const float u = dot_nvfp4_row(blob + (o + b.ff) * row_bytes, ac, as, b.n_embd, false) * gscale;
    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const float h = eval_act(g, u, false, 0.0f, 0.0f, 0.0f, tail);
    b.h_bf16[(int64_t) row * b.ff + o] = basalt::kernels::bf16_from_f32(h);
}

__global__ void batch_down_kernel(Batch b) {
    const int e = blockIdx.z;
    if (e >= b.n) return;
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r = blockIdx.y;
    const int32_t row = r0 + local_r;
    if (row >= r1) return;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= b.n_embd) return;

    const uint8_t* w = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int32_t tile = b.tile_off[e] + (local_r / kTileTokens);
    const int32_t rt = local_r % kTileTokens;
    const uint8_t* tbase = static_cast<const uint8_t*>(b.a4h) + (size_t) tile * tile_stride_bytes(b.ff);
    const uint8_t* ac = tbase + (size_t) rt * (size_t)(b.ff / 2);
    const uint8_t* as = tbase + (size_t) kTileTokens * (size_t)(b.ff / 2) + (size_t) rt * (size_t)(b.ff / 16);
    const float gscale = b.gsh[(int64_t) tile * kTileTokens + rt];
    const float v = dot_nvfp4_row(w + o * row_bytes, ac, as, b.ff, false) * gscale;
    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
    else b.dm[(int64_t) row * b.n_embd + o] = v;
}


using v8f16  = _Float16 __attribute__((ext_vector_type(8)));
using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float __attribute__((ext_vector_type(8)));

static bool is_wmma_device() {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    cudaDeviceProp prop{};
    cached = (cudaGetDeviceProperties(&prop, dev) == cudaSuccess &&
              (prop.major == 11 || prop.major == 12 || (prop.major == 10 && prop.minor >= 3))) ? 1 : 0;
    return cached != 0;
}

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

__device__ __forceinline__ void load_act_raw_64(
    ActRaw& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile) {
    const size_t code_row_bytes = (size_t)(cols >> 1);
    const size_t scale_row_bytes = (size_t)(cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(cols)) : nullptr;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        r.valid[p] = (lr < tile_rows);
        if (r.valid[p]) {
            const int64_t g = b * 4 + s;
            if (tiled_src) {
                r.packed[p] = *reinterpret_cast<const uint2*>(tbase + (size_t) lr * code_row_bytes + (size_t) g * 8);
                r.sc[p] = tbase[(size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g];
            } else {
                const int32_t tok = ids[row_base + lr];
                r.packed[p] = *reinterpret_cast<const uint2*>(a_codes_base + (size_t) tok * code_row_bytes + (size_t) g * 8);
                r.sc[p] = a_scales_base[(size_t) tok * scale_row_bytes + (size_t) g];
            }
        }
    }
}


__device__ __forceinline__ void store_act_tile_64(_Float16 (&sa)[64][64], const ActRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int c0 = (2 * s) ^ (lr & 7);
        const int c1 = (2 * s + 1) ^ (lr & 7);
        _Float16* dst0 = &sa[lr][c0 * 8];
        _Float16* dst1 = &sa[lr][c1 * 8];
        if (r.valid[p]) {
            const _Float16 sc = ue4m3_to_f16(r.sc[p]);
            const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
            const uint32_t w0 = r.packed[p].x, w1 = r.packed[p].y;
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
            *reinterpret_cast<v8f16*>(dst0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst0) = z;
            *reinterpret_cast<v8f16*>(dst1) = z;
        }
    }
}

__device__ __forceinline__ void load_w_raw_64(
    WRaw& r, const uint8_t* __restrict__ w0_base, int64_t n0, int64_t max_n,
    const uint8_t* __restrict__ w1_base, int64_t n1, int64_t max_n1, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (w1_base != nullptr) {
            if (lr < 32) {
                const int64_t gr = n0 + lr;
                if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
            } else {
                const int64_t gr = n1 + (lr - 32);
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

__device__ __forceinline__ void store_w_tile_64(_Float16 (&sw)[64][72], const WRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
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

struct WRaw128 { uint32_t w0[4]; uint32_t w1[4]; uint8_t sc[4]; bool valid[4]; };

__device__ __forceinline__ void load_w_raw_128(
    WRaw128& r, const uint8_t* __restrict__ w0_base, const uint8_t* __restrict__ w1_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const uint8_t* wb = nullptr;
        if (lr < 64) {
            const int64_t gr = n0 + lr;
            if (gr < max_n) wb = w0_base + gr * row_bytes + b * 36;
        } else {
            const int64_t gr = n0 + (lr - 64);
            if (gr < max_n) wb = w1_base + gr * row_bytes + b * 36;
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

__device__ __forceinline__ void store_w_tile_128(_Float16 (&sw)[128][64], const WRaw128& r, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int c0 = (2 * s) ^ (lr & 7);
        const int c1 = (2 * s + 1) ^ (lr & 7);
        _Float16* dst0 = &sw[lr][c0 * 8];
        _Float16* dst1 = &sw[lr][c1 * 8];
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
            *reinterpret_cast<v8f16*>(dst0) = q0 * vsc;
            *reinterpret_cast<v8f16*>(dst1) = q1 * vsc;
        } else {
            const v8f16 z = {0,0,0,0,0,0,0,0};
            *reinterpret_cast<v8f16*>(dst0) = z;
            *reinterpret_cast<v8f16*>(dst1) = z;
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
using v2i32_fp8 = int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float ue4m3_to_f32_fp8(uint8_t b) {
    return __builtin_amdgcn_cvt_f32_fp8(uint32_t(b) & 0x7Fu, 0);
}
__device__ __forceinline__ void lds_sync_gfx12() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}

__device__ __forceinline__ uint32_t e2m1_bytes_to_fp8x4(uint32_t bytes_lo4) {
    const uint32_t mag = __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, bytes_lo4 & 0x07070707u);
    const uint32_t sgn = (bytes_lo4 & 0x08080808u) << 4;
    return mag | sgn;
}

__device__ __forceinline__ uint2 e2m1_seq8_to_fp8x8(uint32_t w) {
    const uint32_t fe = e2m1_bytes_to_fp8x4(w);
    const uint32_t fo = e2m1_bytes_to_fp8x4(w >> 4);
    const uint32_t lo = __builtin_amdgcn_perm(fo, fe, 0x05010400u);
    const uint32_t hi = __builtin_amdgcn_perm(fo, fe, 0x07030602u);
    return make_uint2(lo, hi);
}

__device__ __forceinline__ void store_act_tile_64_fp8(
    uint8_t (&sa)[64][64], float (&sa_sc)[4][64], const ActRaw& r, int tid) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int swz = (lr >> 1) & 7;
        const int c0 = (2 * s) ^ swz;
        const int c1 = (2 * s + 1) ^ swz;
        if (r.valid[p]) {
            sa_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].x);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].y);
        } else {
            sa_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

__device__ __forceinline__ void store_w_tile_128_fp8(
    uint8_t (&sw)[128][64], float (&sw_sc)[4][128], const WRaw128& r, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int swz = (lr >> 1) & 7;
        const int c0 = (2 * s) ^ swz;
        const int c1 = (2 * s + 1) ^ swz;
        if (r.valid[p]) {
            sw_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0),
                e2m1_bytes_to_fp8x4(w1));
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0 >> 4),
                e2m1_bytes_to_fp8x4(w1 >> 4));
        } else {
            sw_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}
#endif

// Native gfx1201 FP16 WMMA v3 fused gate+up+SwiGLU: BM=64, BN_feat=64 (128 w_rows), BK=64, 4 warps (2x2).
// Halves global activation reads and boosts WMMA/LDS-load ratio from 0.80 to 1.33 while fitting 2 WGs/CU (27 KiB LDS).
__global__ __launch_bounds__(128) void batch_gate_up_wmma_kernel(Batch b) {
    const int32_t t0 = b.tile_off[0];
    const int32_t total_tiles = b.tile_off[b.n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(b.tile_off, b.n, gtile);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gtile - b.tile_off[e]) * kTileTokens;
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 64;
    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int64_t nblk = (int64_t) b.n_embd / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* base_as = base_a + tok_scale_off(b.tokens, b.n_embd);

    alignas(16) __shared__ uint8_t sa[64][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][64];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 (32 rows of M)
    const int wn = warp & 1;     // 0..1 (32 features of N)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;

    v8f32 acc_g[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    v8f32 acc_u[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    // Precompute per-thread activation and weight row base pointers once outside the K-loop.
    const size_t code_row_bytes = (size_t)(b.n_embd >> 1);
    const size_t scale_row_bytes = (size_t)(b.n_embd >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
    const int s_lane = tid & 3;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = (p * 128 + tid) >> 2;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const int32_t tok = b.ids[row_base + lr];
            a_code_p[p]  = base_a  + (size_t) tok * code_row_bytes  + (size_t) s_lane * 8;
            a_scale_p[p] = base_as + (size_t) tok * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }
    const uint8_t* up_base = blob + (int64_t) b.ff * row_bytes;
    const uint8_t* w_base_p[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = (p * 128 + tid) >> 2;
        const int64_t gr = n0 + (lr < 64 ? lr : lr - 64);
        w_base_p[p] = (gr < b.ff) ? ((lr < 64 ? blob : up_base) + gr * row_bytes) : nullptr;
    }

    auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            r.valid[p] = a_valid[p];
            if (a_valid[p]) {
                r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                r.sc[p] = a_scale_p[p][blk * 4];
            }
        }
    };
    auto load_w = [&](WRaw128& r, int64_t blk) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint8_t* wb = w_base_p[p];
            r.valid[p] = (wb != nullptr);
            if (wb != nullptr) {
                wb += blk * 36;
                r.sc[p] = wb[s_lane];
                const uint2 w2 = *reinterpret_cast<const uint2*>(wb + 4 + s_lane * 8);
                r.w0[p] = w2.x;
                r.w1[p] = w2.y;
            }
        }
    };

    ActRaw ar; WRaw128 wr;
    if (nblk > 0) {
        load_a(ar, 0);
        load_w(wr, 0);
        store_act_tile_64_fp8(sa, sa_sc, ar, tid);
        store_w_tile_128_fp8(sw, sw_sc, wr, tid);
        __syncthreads();
    }

    for (int64_t blk = 0; blk < nblk; ++blk) {
        if (blk + 1 < nblk) {
            load_a(ar, blk + 1);
            load_w(wr, blk + 1);
        }
        if (wm == 0 || tile_rows > 32) {
            const int swz = (l_row >> 1) & 7;
            const int d_col = lane & 15;
            const int d_r0  = (lane >> 4) * 8;
            const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = ((ks * 2 + l_c0) ^ swz) * 8;
                const v2i32_fp8 a0  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
                const v2i32_fp8 a1  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
                const v2i32_fp8 bg0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 0  + l_row][col]);
                const v2i32_fp8 bg1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 16 + l_row][col]);
                const v2i32_fp8 bu0 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 0  + l_row][col]);
                const v2i32_fp8 bu1 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 16 + l_row][col]);

                const float wsg0 = sw_sc[ks][wn * 32 + 0  + d_col];
                const float wsg1 = sw_sc[ks][wn * 32 + 16 + d_col];
                const float wsu0 = sw_sc[ks][64 + wn * 32 + 0  + d_col];
                const float wsu1 = sw_sc[ks][64 + wn * 32 + 16 + d_col];
                const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
                const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
                const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
                const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
                const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
                const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

                v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, z8);
                v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[0][0][i] = fmaf(t0[i], as0[i] * wsg0, acc_g[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[1][0][i] = fmaf(t1[i], as1[i] * wsg0, acc_g[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[0][1][i] = fmaf(t0[i], as0[i] * wsg1, acc_g[0][1][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_g[1][1][i] = fmaf(t1[i], as1[i] * wsg1, acc_g[1][1][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[0][0][i] = fmaf(t0[i], as0[i] * wsu0, acc_u[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[1][0][i] = fmaf(t1[i], as1[i] * wsu0, acc_u[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[0][1][i] = fmaf(t0[i], as0[i] * wsu1, acc_u[0][1][i]);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc_u[1][1][i] = fmaf(t1[i], as1[i] * wsu1, acc_u[1][1][i]);
            }
        }
        if (blk + 1 < nblk) {
            __syncthreads();
            store_act_tile_64_fp8(sa, sa_sc, ar, tid);
            store_w_tile_128_fp8(sw, sw_sc, wr, tid);
            __syncthreads();
        }
    }

    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
    const int64_t o0 = n0 + wn * 32 + d_col;
    const int64_t o1 = n0 + wn * 32 + 16 + d_col;

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr < tile_rows) {
                const int32_t row = row_base + lr;
                const float gscale = b.gsx[b.ids[row]];
                if (o0 < b.ff) {
                    const float h0 = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale, false, 0.0f, 0.0f, 0.0f, tail);
                    b.h_bf16[(int64_t) row * b.ff + o0] = basalt::kernels::bf16_from_f32(h0);
                }
                if (o1 < b.ff) {
                    const float h1 = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale, false, 0.0f, 0.0f, 0.0f, tail);
                    b.h_bf16[(int64_t) row * b.ff + o1] = basalt::kernels::bf16_from_f32(h1);
                }
            }
        }
    }
}

__device__ __forceinline__ void load_w_raw_128_single(
    WRaw128& r, const uint8_t* __restrict__ w0_base,
    int64_t n0, int64_t max_n, int64_t row_bytes, int64_t b, int tid) {
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        const int64_t gr = n0 + lr;
        r.valid[p] = (gr < max_n);
        if (r.valid[p]) {
            const uint8_t* wb = w0_base + gr * row_bytes + b * 36;
            r.sc[p] = wb[s];
            const uint2 w2 = *reinterpret_cast<const uint2*>(wb + 4 + s * 8);
            r.w0[p] = w2.x;
            r.w1[p] = w2.y;
        }
    }
}

// Native gfx1201 FP16 WMMA v3 down projection: BM=64, BN=128, BK=64, 4 warps (2x2), each warp computes 32x64.
// Halves a4h global reads and dequant work while fitting 2 WGs/CU (27 KiB LDS).
__global__ __launch_bounds__(128) void batch_down_wmma_kernel(Batch b) {
    const int32_t t0 = b.tile_off[0];
    const int32_t total_tiles = b.tile_off[b.n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(b.tile_off, b.n, gtile);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gtile - b.tile_off[e]) * kTileTokens;
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 128;
    const uint8_t* w = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int64_t nblk = (int64_t) b.ff / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4h);

    alignas(16) __shared__ uint8_t sa[64][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][64];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..1 (32 rows of M)
    const int wn = warp & 1;     // 0..1 (64 cols of N)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;

    v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0,0,0,0,0,0,0,0};

    ActRaw ar; WRaw128 wr;
    if (nblk > 0) {
        load_act_raw_64(ar, base_a, nullptr, nullptr, row_base, tile_rows, b.ff, 0, tid, true, gtile);
        load_w_raw_128_single(wr, w, n0, b.n_embd, row_bytes, 0, tid);
        store_act_tile_64_fp8(sa, sa_sc, ar, tid);
        store_w_tile_128_fp8(sw, sw_sc, wr, tid);
        __syncthreads();
    }

    for (int64_t blk = 0; blk < nblk; ++blk) {
        if (blk + 1 < nblk) {
            load_act_raw_64(ar, base_a, nullptr, nullptr, row_base, tile_rows, b.ff, blk + 1, tid, true, gtile);
            load_w_raw_128_single(wr, w, n0, b.n_embd, row_bytes, blk + 1, tid);
        }
        if (wm == 0 || tile_rows > 32) {
            const int swz = (l_row >> 1) & 7;
            const int d_col = lane & 15;
            const int d_r0  = (lane >> 4) * 8;
            const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col = ((ks * 2 + l_c0) ^ swz) * 8;
                const v2i32_fp8 a0 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
                const v2i32_fp8 a1 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
                const v2i32_fp8 b0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 0  + l_row][col]);
                const v2i32_fp8 b1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 16 + l_row][col]);
                const v2i32_fp8 b2 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 32 + l_row][col]);
                const v2i32_fp8 b3 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 48 + l_row][col]);

                const float ws0 = sw_sc[ks][wn * 64 + 0  + d_col];
                const float ws1 = sw_sc[ks][wn * 64 + 16 + d_col];
                const float ws2 = sw_sc[ks][wn * 64 + 32 + d_col];
                const float ws3 = sw_sc[ks][wn * 64 + 48 + d_col];
                const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
                const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
                const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
                const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
                const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
                const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

                v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, z8);
                v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][0][i] = fmaf(t0[i], as0[i] * ws0, acc[0][0][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][0][i] = fmaf(t1[i], as1[i] * ws0, acc[1][0][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][1][i] = fmaf(t0[i], as0[i] * ws1, acc[0][1][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b2, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][1][i] = fmaf(t1[i], as1[i] * ws1, acc[1][1][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b2, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][2][i] = fmaf(t0[i], as0[i] * ws2, acc[0][2][i]);
                t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b3, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][2][i] = fmaf(t1[i], as1[i] * ws2, acc[1][2][i]);
                t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b3, z8);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[0][3][i] = fmaf(t0[i], as0[i] * ws3, acc[0][3][i]);
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[1][3][i] = fmaf(t1[i], as1[i] * ws3, acc[1][3][i]);
            }
        }
        if (blk + 1 < nblk) {
            __syncthreads();
            store_act_tile_64_fp8(sa, sa_sc, ar, tid);
            store_w_tile_128_fp8(sw, sw_sc, wr, tid);
            __syncthreads();
        }
    }

    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = b.gsh[(int64_t) gtile * kTileTokens + lr];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                if (o < b.n_embd) {
                    const float v = acc[mi][nj][i] * gscale;
                    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
                    else b.dm[(int64_t) row * b.n_embd + o] = v;
                }
            }
        }
    }
}

struct WRaw64 { uint32_t w0[2]; uint32_t w1[2]; uint8_t sc[2]; bool valid[2]; };
#if defined(__gfx1200__) || defined(__gfx1201__)

template <bool FULL_M>
__device__ __forceinline__ void store_act_tile_128_fp8(
    uint8_t (&sa)[128][64], float (&sa_sc)[4][128], const ActRaw& r, int tid) {
    const int lr0 = tid >> 2;
    const int s   = tid & 3;
    const int swz = (lr0 >> 1) & 7;
    const int c0  = (2 * s) ^ swz;
    const int c1  = (2 * s + 1) ^ swz;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        if (FULL_M || r.valid[p]) {
            sa_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].x);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = e2m1_seq8_to_fp8x8(r.packed[p].y);
        } else {
            sa_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sa[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sa[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

template <bool FULL_N>
__device__ __forceinline__ void store_w_tile_128_256t_fp8(
    uint8_t (&sw)[128][64], float (&sw_sc)[4][128], const WRaw64& r, int tid) {
    const int lr0 = tid >> 2;
    const int s   = tid & 3;
    const int swz = (lr0 >> 1) & 7;
    const int c0  = (2 * s) ^ swz;
    const int c1  = (2 * s + 1) ^ swz;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        if (FULL_N || r.valid[p]) {
            sw_sc[s][lr] = ue4m3_to_f32_fp8(r.sc[p]);
            const uint32_t w0 = r.w0[p], w1 = r.w1[p];
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0),
                e2m1_bytes_to_fp8x4(w1));
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(
                e2m1_bytes_to_fp8x4(w0 >> 4),
                e2m1_bytes_to_fp8x4(w1 >> 4));
        } else {
            sw_sc[s][lr] = 0.0f;
            *reinterpret_cast<uint2*>(&sw[lr][c0 * 8]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&sw[lr][c1 * 8]) = make_uint2(0u, 0u);
        }
    }
}

#endif

// Native gfx12 BM=128, BN_feat=64 (128 w_rows), BK=64 FP8 WMMA fused gate+up+SwiGLU (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU).
// Doubles weight reuse across M, halves per-thread weight loads/VGPRs, eliminates inner-loop pointer checks, and pipelines scale products.
__global__ __launch_bounds__(256, 3) void batch_gate_up_wmma_128_gfx12_kernel(Batch b) {
    const int32_t b0 = b.blk_off[0];
    const int32_t total_blks = b.blk_off[b.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;

    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(b.blk_off, b.n, gblk);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_r0 = (gblk - b.blk_off[e]) * (2 * kTileTokens);
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 64;
    const uint8_t* blob = b.blob[e];
    const int64_t row_bytes = ((int64_t) b.n_embd / 64) * 36;
    const int64_t nblk = (int64_t) b.n_embd / 64;
    const auto* base_a = static_cast<const uint8_t*>(b.a4x);
    const uint8_t* base_as = base_a + tok_scale_off(b.tokens, b.n_embd);

    alignas(16) __shared__ uint8_t sa[128][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][128];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 (32 rows of M each -> 128 total)
    const int wn = warp & 1;     // 0..1 (32 features of N each -> 64 total)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;
    const int s_lane = tid & 3;
    const int lr0 = tid >> 2;    // 0..63

    v8f32 acc_g[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };
    v8f32 acc_u[2][2] = {
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
        { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
    };

    const size_t code_row_bytes = (size_t)(b.n_embd >> 1);
    const size_t scale_row_bytes = (size_t)(b.n_embd >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const int32_t tok = b.ids[row_base + lr];
            a_code_p[p]  = base_a  + (size_t) tok * code_row_bytes  + (size_t) s_lane * 8;
            a_scale_p[p] = base_as + (size_t) tok * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }

    const int64_t gr = n0 + lr0;
    const bool w_ok = (gr < b.ff);
    const int64_t up_stride = (int64_t) b.ff * row_bytes;
    const uint8_t* w_base = w_ok ? (blob + gr * row_bytes) : nullptr;
    const bool full_m = (tile_rows == 2 * kTileTokens);
    const bool full_n = (n0 + 64 <= b.ff);
    const bool warp_active = (wm * 32 < tile_rows);

    auto compute_k = [&]() {
        if (!warp_active) return;
        const int swz = (l_row >> 1) & 7;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = ((ks * 2 + l_c0) ^ swz) * 8;
            const v2i32_fp8 a0  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
            const v2i32_fp8 a1  = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
            const v2i32_fp8 bg0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 0  + l_row][col]);
            const v2i32_fp8 bg1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 32 + 16 + l_row][col]);
            const v2i32_fp8 bu0 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 0  + l_row][col]);
            const v2i32_fp8 bu1 = *reinterpret_cast<const v2i32_fp8*>(&sw[64 + wn * 32 + 16 + l_row][col]);

            const float wsg0 = sw_sc[ks][wn * 32 + 0  + d_col];
            const float wsg1 = sw_sc[ks][wn * 32 + 16 + d_col];
            const float wsu0 = sw_sc[ks][64 + wn * 32 + 0  + d_col];
            const float wsu1 = sw_sc[ks][64 + wn * 32 + 16 + d_col];
            const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
            const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
            const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
            const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
            const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
            const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

            float s0[8], s1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsg0;
            v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsg0;
            v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[0][0][i] = fmaf(t0[i], s0[i], acc_g[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsg1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bg1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[1][0][i] = fmaf(t1[i], s1[i], acc_g[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsg1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bg1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[0][1][i] = fmaf(t0[i], s0[i], acc_g[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsu0;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_g[1][1][i] = fmaf(t1[i], s1[i], acc_g[1][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsu0;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[0][0][i] = fmaf(t0[i], s0[i], acc_u[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * wsu1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, bu1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[1][0][i] = fmaf(t1[i], s1[i], acc_u[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * wsu1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, bu1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[0][1][i] = fmaf(t0[i], s0[i], acc_u[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc_u[1][1][i] = fmaf(t1[i], s1[i], acc_u[1][1][i]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    ActRaw ar; WRaw64 wr;
    if (full_m && full_n) {
        auto load_a_full = [&](ActRaw& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            r.packed[0] = *reinterpret_cast<const uint2*>(a_code_p[0] + (size_t) blk * 32);
            r.packed[1] = *reinterpret_cast<const uint2*>(a_code_p[1] + (size_t) blk * 32);
            r.sc[0] = a_scale_p[0][blk * 4];
            r.sc[1] = a_scale_p[1][blk * 4];
        };
        auto load_w_full = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            const uint8_t* wg = w_base + blk * 36;
            const uint8_t* wu = wg + up_stride;
            r.sc[0] = wg[s_lane];
            const uint2 g2 = *reinterpret_cast<const uint2*>(wg + 4 + s_lane * 8);
            r.w0[0] = g2.x; r.w1[0] = g2.y;
            r.sc[1] = wu[s_lane];
            const uint2 u2 = *reinterpret_cast<const uint2*>(wu + 4 + s_lane * 8);
            r.w0[1] = u2.x; r.w1[1] = u2.y;
        };
        if (nblk > 0) {
            load_a_full(ar, 0);
            load_w_full(wr, 0);
            store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
            lds_sync_gfx12();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a_full(ar, blk + 1);
                load_w_full(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                lds_sync_gfx12();
                store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
                lds_sync_gfx12();
            }
        }
    } else {
        auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                r.valid[p] = a_valid[p];
                if (a_valid[p]) {
                    r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                    r.sc[p] = a_scale_p[p][blk * 4];
                }
            }
        };
        auto load_w = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = w_ok; r.valid[1] = w_ok;
            if (w_ok) {
                const uint8_t* wg = w_base + blk * 36;
                const uint8_t* wu = wg + up_stride;
                r.sc[0] = wg[s_lane];
                const uint2 g2 = *reinterpret_cast<const uint2*>(wg + 4 + s_lane * 8);
                r.w0[0] = g2.x; r.w1[0] = g2.y;
                r.sc[1] = wu[s_lane];
                const uint2 u2 = *reinterpret_cast<const uint2*>(wu + 4 + s_lane * 8);
                r.w0[1] = u2.x; r.w1[1] = u2.y;
            }
        };
        if (nblk > 0) {
            load_a(ar, 0);
            load_w(wr, 0);
            store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
            __syncthreads();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a(ar, blk + 1);
                load_w(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
                __syncthreads();
            }
        }
    }

    if (!warp_active) return;
    const float* tail = reinterpret_cast<const float*>(blob + b.tail_off);
    const float sg = tail[0], su = tail[1], sd = tail[2];
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
    const int64_t o0 = n0 + wn * 32 + d_col;
    const int64_t o1 = n0 + wn * 32 + 16 + d_col;

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr < tile_rows) {
                const int32_t row = row_base + lr;
                const float gscale = b.gsx[b.ids[row]];
                const float gs_g = gscale * sg;
                const float gs_u = gscale * su;
                if (o0 < b.ff) {
                    const float g = acc_g[mi][0][i] * gs_g;
                    const float u = acc_u[mi][0][i] * gs_u;
                    const float h0 = (g / (1.0f + __expf(-g))) * u * sd;
                    b.h_bf16[(int64_t) row * b.ff + o0] = basalt::kernels::bf16_from_f32(h0);
                }
                if (o1 < b.ff) {
                    const float g = acc_g[mi][1][i] * gs_g;
                    const float u = acc_u[mi][1][i] * gs_u;
                    const float h1 = (g / (1.0f + __expf(-g))) * u * sd;
                    b.h_bf16[(int64_t) row * b.ff + o1] = basalt::kernels::bf16_from_f32(h1);
                }
            }
        }
    }
}

// Native gfx12 BM=128, BN=128, BK=64 FP8 WMMA down projection (256 threads = 4x2 warps, 20 KiB LDS -> 3 WGs/CU).
__global__ __launch_bounds__(256, 3) void batch_down_wmma_128_gfx12_kernel(Batch b) {
    const int32_t b0 = b.blk_off[0];
    const int32_t total_blks = b.blk_off[b.n] - b0;
    const int32_t blk_id = (int32_t) blockIdx.y;
    if (blk_id >= total_blks) return;

    const int32_t gblk = b0 + blk_id;
    const int e = find_expert_for_tile(b.blk_off, b.n, gblk);
    const int32_t r0 = b.bounds[e], r1 = b.bounds[e + 1];
    const int32_t local_blk = gblk - b.blk_off[e];
    const int32_t local_r0 = local_blk * (2 * kTileTokens);
    const int32_t row_base = r0 + local_r0;
    const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t n0 = (int64_t) blockIdx.x * 128;
    const uint8_t* down_base = b.blob[e] + b.down_off;
    const int64_t row_bytes = ((int64_t) b.ff / 64) * 36;
    const int64_t nblk = (int64_t) b.ff / 64;
    const int32_t gtile0 = b.tile_off[e] + 2 * local_blk;
    const size_t tile_stride = tile_stride_bytes(b.ff);
    const auto* base_a = static_cast<const uint8_t*>(b.a4h);

    alignas(16) __shared__ uint8_t sa[128][64];
    alignas(16) __shared__ uint8_t sw[128][64];
    alignas(16) __shared__ float sa_sc[4][128];
    alignas(16) __shared__ float sw_sc[4][128];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 (32 rows of M each -> 128 total)
    const int wn = warp & 1;     // 0..1 (64 cols of N each -> 128 total)
    const int l_row = lane & 15;
    const int l_c0  = lane >> 4;
    const int s_lane = tid & 3;
    const int lr0 = tid >> 2;    // 0..63

    v8f32 acc[2][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 4; ++nj)
            acc[mi][nj] = {0,0,0,0,0,0,0,0};

    const size_t code_row_bytes = (size_t)(b.ff >> 1);
    const size_t scale_row_bytes = (size_t)(b.ff >> 4);
    const uint8_t* a_code_p[2];
    const uint8_t* a_scale_p[2];
    bool a_valid[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = lr0 + p * 64;
        a_valid[p] = (lr < tile_rows);
        if (a_valid[p]) {
            const uint8_t* tbase = base_a + (size_t)(gtile0 + p) * tile_stride;
            a_code_p[p]  = tbase + (size_t) lr0 * code_row_bytes + (size_t) s_lane * 8;
            a_scale_p[p] = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr0 * scale_row_bytes + (size_t) s_lane;
        } else {
            a_code_p[p] = nullptr;
            a_scale_p[p] = nullptr;
        }
    }

    const int64_t gr0 = n0 + lr0;
    const int64_t gr1 = gr0 + 64;
    const bool w_ok0 = (gr0 < b.n_embd);
    const bool w_ok1 = (gr1 < b.n_embd);
    const int64_t w_stride64 = 64 * row_bytes;
    const uint8_t* w_base0 = w_ok0 ? (down_base + gr0 * row_bytes) : nullptr;
    const bool full_m = (tile_rows == 2 * kTileTokens);
    const bool full_n = (n0 + 128 <= b.n_embd);
    const bool warp_active = (wm * 32 < tile_rows);

    auto compute_k = [&]() {
        if (!warp_active) return;
        const int swz = (l_row >> 1) & 7;
        const int d_col = lane & 15;
        const int d_r0  = (lane >> 4) * 8;
        const v8f32 z8 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int col = ((ks * 2 + l_c0) ^ swz) * 8;
            const v2i32_fp8 a0 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 0  + l_row][col]);
            const v2i32_fp8 a1 = *reinterpret_cast<const v2i32_fp8*>(&sa[wm * 32 + 16 + l_row][col]);
            const v2i32_fp8 b0 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 0  + l_row][col]);
            const v2i32_fp8 b1 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 16 + l_row][col]);
            const v2i32_fp8 b2 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 32 + l_row][col]);
            const v2i32_fp8 b3 = *reinterpret_cast<const v2i32_fp8*>(&sw[wn * 64 + 48 + l_row][col]);

            const float ws0 = sw_sc[ks][wn * 64 + 0  + d_col];
            const float ws1 = sw_sc[ks][wn * 64 + 16 + d_col];
            const float ws2 = sw_sc[ks][wn * 64 + 32 + d_col];
            const float ws3 = sw_sc[ks][wn * 64 + 48 + d_col];
            const float4 as0a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0]);
            const float4 as0b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 0  + d_r0 + 4]);
            const float4 as1a = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0]);
            const float4 as1b = *reinterpret_cast<const float4*>(&sa_sc[ks][wm * 32 + 16 + d_r0 + 4]);
            const float as0[8] = {as0a.x, as0a.y, as0a.z, as0a.w, as0b.x, as0b.y, as0b.z, as0b.w};
            const float as1[8] = {as1a.x, as1a.y, as1a.z, as1a.w, as1b.x, as1b.y, as1b.z, as1b.w};

            float s0[8], s1[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws0;
            v8f32 t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws0;
            v8f32 t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][0][i] = fmaf(t0[i], s0[i], acc[0][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws1;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][0][i] = fmaf(t1[i], s1[i], acc[1][0][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws1;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][1][i] = fmaf(t0[i], s0[i], acc[0][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws2;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b2, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][1][i] = fmaf(t1[i], s1[i], acc[1][1][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws2;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b2, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][2][i] = fmaf(t0[i], s0[i], acc[0][2][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s0[i] = as0[i] * ws3;
            t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b3, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][2][i] = fmaf(t1[i], s1[i], acc[1][2][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) s1[i] = as1[i] * ws3;
            t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b3, z8);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[0][3][i] = fmaf(t0[i], s0[i], acc[0][3][i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[1][3][i] = fmaf(t1[i], s1[i], acc[1][3][i]);
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    ActRaw ar; WRaw64 wr;
    if (full_m && full_n) {
        auto load_a_full = [&](ActRaw& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            r.packed[0] = *reinterpret_cast<const uint2*>(a_code_p[0] + (size_t) blk * 32);
            r.packed[1] = *reinterpret_cast<const uint2*>(a_code_p[1] + (size_t) blk * 32);
            r.sc[0] = a_scale_p[0][blk * 4];
            r.sc[1] = a_scale_p[1][blk * 4];
        };
        auto load_w_full = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = true; r.valid[1] = true;
            const uint8_t* w0p = w_base0 + blk * 36;
            const uint8_t* w1p = w0p + w_stride64;
            r.sc[0] = w0p[s_lane];
            const uint2 d0 = *reinterpret_cast<const uint2*>(w0p + 4 + s_lane * 8);
            r.w0[0] = d0.x; r.w1[0] = d0.y;
            r.sc[1] = w1p[s_lane];
            const uint2 d1 = *reinterpret_cast<const uint2*>(w1p + 4 + s_lane * 8);
            r.w0[1] = d1.x; r.w1[1] = d1.y;
        };
        if (nblk > 0) {
            load_a_full(ar, 0);
            load_w_full(wr, 0);
            store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
            lds_sync_gfx12();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a_full(ar, blk + 1);
                load_w_full(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                lds_sync_gfx12();
                store_act_tile_128_fp8<true>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<true>(sw, sw_sc, wr, tid);
                lds_sync_gfx12();
            }
        }
    } else {
        auto load_a = [&](ActRaw& r, int64_t blk) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                r.valid[p] = a_valid[p];
                if (a_valid[p]) {
                    r.packed[p] = *reinterpret_cast<const uint2*>(a_code_p[p] + (size_t) blk * 32);
                    r.sc[p] = a_scale_p[p][blk * 4];
                }
            }
        };
        auto load_w = [&](WRaw64& r, int64_t blk) {
            r.valid[0] = w_ok0; r.valid[1] = w_ok1;
            if (w_ok0) {
                const uint8_t* w0p = w_base0 + blk * 36;
                r.sc[0] = w0p[s_lane];
                const uint2 d0 = *reinterpret_cast<const uint2*>(w0p + 4 + s_lane * 8);
                r.w0[0] = d0.x; r.w1[0] = d0.y;
            }
            if (w_ok1) {
                const uint8_t* w1p = down_base + gr1 * row_bytes + blk * 36;
                r.sc[1] = w1p[s_lane];
                const uint2 d1 = *reinterpret_cast<const uint2*>(w1p + 4 + s_lane * 8);
                r.w0[1] = d1.x; r.w1[1] = d1.y;
            }
        };
        if (nblk > 0) {
            load_a(ar, 0);
            load_w(wr, 0);
            store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
            store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
            __syncthreads();
        }
        for (int64_t blk = 0; blk < nblk; ++blk) {
            if (blk + 1 < nblk) {
                load_a(ar, blk + 1);
                load_w(wr, blk + 1);
            }
            compute_k();
            if (blk + 1 < nblk) {
                __syncthreads();
                store_act_tile_128_fp8<false>(sa, sa_sc, ar, tid);
                store_w_tile_128_256t_fp8<false>(sw, sw_sc, wr, tid);
                __syncthreads();
            }
        }
    }

    if (!warp_active) return;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = wm * 32 + mi * 16 + d_r0 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const float gscale = b.gsh[(int64_t)(gtile0 + (lr >> 6)) * kTileTokens + (lr & 63)];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int64_t o = n0 + wn * 64 + nj * 16 + d_col;
                if (o < b.n_embd) {
                    const float v = acc[mi][nj][i] * gscale;
                    if (b.dm16) b.dm16[(int64_t) row * b.n_embd + o] = basalt::kernels::bf16_from_f32(v);
                    else b.dm[(int64_t) row * b.n_embd + o] = v;
                }
            }
        }
    }
}

// Compact tile-indexed quantization for run_batch (eliminates millions of empty blocks).
__global__ __launch_bounds__(128) void quantize_tiled_batch_bf16_kernel(
    const uint16_t* __restrict__ x, const int32_t* __restrict__ bounds, const int32_t* __restrict__ tile_off, int n,
    uint8_t* __restrict__ a4, float* __restrict__ gs, int64_t cols) {
    const int32_t t0 = tile_off[0];
    const int32_t total_tiles = tile_off[n] - t0;
    const int32_t tile_id = (int32_t) blockIdx.y;
    if (tile_id >= total_tiles) return;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int32_t gtile = t0 + tile_id;
    const int e = find_expert_for_tile(tile_off, n, gtile);
    const int32_t r0 = bounds[e], r1 = bounds[e + 1];
    const int32_t rt = (int32_t) blockIdx.x * 4 + warp;   // 4 rows per 128-thread WG, 1 warp per row
    if (rt >= kTileTokens) return;
    const int32_t row = r0 + (gtile - tile_off[e]) * kTileTokens + rt;
    if (row >= r1) return;

    const int64_t ng = cols >> 4;
    const uint16_t* xr = x + (int64_t) row * cols;
    uint8_t* tbase = a4 + (size_t) gtile * tile_stride_bytes(cols);
    uint8_t* codes = tbase + (size_t) rt * (size_t)(cols >> 1);
    uint8_t* scales = tbase + (size_t) kTileTokens * (size_t)(cols >> 1) + (size_t) rt * (size_t)(cols >> 4);

    if (ng <= 32) {
        float vals[16];
        float gmax = 0.0f;
        if (lane < ng) {
            const uint4* x4 = reinterpret_cast<const uint4*>(xr + (int64_t) lane * 16);
            const uint4 p0 = x4[0], p1 = x4[1];
            const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
            }
        }
        const float rmax = warp_max(gmax);
        const float gscale = rmax / (6.0f * 448.0f);
        if (lane == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
        const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
        if (lane < ng) {
            const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
            const float s0 = ue4m3_to_f32(sb0) * gscale;
            const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
            scales[lane] = sb0;
            uint8_t bytes[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
                const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
                bytes[j] = (uint8_t)((hi << 4) | lo);
            }
            uint2 packed;
            __builtin_memcpy(&packed, bytes, 8);
            *reinterpret_cast<uint2*>(codes + (int64_t) lane * 8) = packed;
        }
        return;
    }

    float rmax = 0.0f;
    for (int64_t g = lane; g < ng; g += 32) {
        const uint4* x4 = reinterpret_cast<const uint4*>(xr + g * 16);
        const uint4 p0 = x4[0], p1 = x4[1];
        const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v0 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
            const float v1 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
            rmax = fmaxf(rmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
    }
    rmax = warp_max(rmax);
    const float gscale = rmax / (6.0f * 448.0f);
    if (lane == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    for (int64_t g = lane; g < ng; g += 32) {
        float vals[16];
        float gmax = 0.0f;
        const uint4* x4 = reinterpret_cast<const uint4*>(xr + g * 16);
        const uint4 p0 = x4[0], p1 = x4[1];
        const uint32_t words[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
            vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
            gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
        }
        const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
        const float s0 = ue4m3_to_f32(sb0) * gscale;
        const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
        scales[g] = sb0;
        uint8_t bytes[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = f32_to_e2m1(vals[2 * j] * inv0);
            const uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv0);
            bytes[j] = (uint8_t)((hi << 4) | lo);
        }
        uint2 packed;
        __builtin_memcpy(&packed, bytes, 8);
        *reinterpret_cast<uint2*>(codes + g * 8) = packed;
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
void plan_blocks(const int32_t* bounds, int n, int32_t* tile_off, int32_t* blk_off, void* stream, int32_t* blk_gate) {
    plan_blocks_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, tile_off, blk_off, blk_gate);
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
                            vals[2 * k + 0] = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                        } else {
                            vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                            vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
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
            const float gscale = sm[0] / (6.0f * 448.0f);
            if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
            const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;
            if (tid < ng) {
                const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
                const float s0 = ue4m3_to_f32(sb0) * gscale;
                const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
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
                    const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
                    const float s1 = ue4m3_to_f32(sb1) * gscale;
                    const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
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
                        v0 = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        v0 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        v1 = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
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
        const float gscale = sm[0] / (6.0f * 448.0f);
        if (tid == 0) gs[(int64_t) gtile * kTileTokens + rt] = gscale;
        const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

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
                        vals[2 * k + 0] = basalt::kernels::f32_from_f16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = basalt::kernels::f32_from_f16((uint16_t)(words[k] >> 16));
                    } else {
                        vals[2 * k + 0] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] & 0xFFFFu));
                        vals[2 * k + 1] = basalt::kernels::f32_from_bf16((uint16_t)(words[k] >> 16));
                    }
                    gmax = fmaxf(gmax, fmaxf(fabsf(vals[2 * k + 0]), fabsf(vals[2 * k + 1])));
                }
            }
            const uint8_t sb0 = f32_to_ue4m3(gmax * inv_6g);
            const float s0 = ue4m3_to_f32(sb0) * gscale;
            const float inv0 = (s0 > 0.0f) ? 1.0f / s0 : 0.0f;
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
                const uint8_t sb1 = f32_to_ue4m3(rmax2 * inv_6g);
                const float s1 = ue4m3_to_f32(sb1) * gscale;
                const float inv1 = (s1 > 0.0f) ? 1.0f / s1 : 0.0f;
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

template <bool Two>
__device__ __forceinline__ void load_act_raw_256(
    ActRaw256<Two>& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile) {
    const int64_t eff_cols = Two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const int lr = tid >> 2;
    const int s  = tid & 3;
    r.valid = (lr < tile_rows);
    if (r.valid) {
        const int64_t g  = b * 4 + s;
        const int64_t g0 = Two ? (2 * g) : g;
        const uint8_t* c_ptr;
        const uint8_t* s_ptr;
        if (tiled_src) {
            const uint8_t* tbase = a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols);
            c_ptr = tbase + (size_t) lr * code_row_bytes + (size_t) g0 * 8;
            s_ptr = tbase + (size_t) kTileTokens * code_row_bytes + (size_t) lr * scale_row_bytes + (size_t) g0;
        } else {
            const int32_t tok = ids[row_base + lr];
            c_ptr = a_codes_base + (size_t) tok * code_row_bytes + (size_t) g0 * 8;
            s_ptr = a_scales_base + (size_t) tok * scale_row_bytes + (size_t) g0;
        }
        r.packed0 = *reinterpret_cast<const uint2*>(c_ptr);
        r.sc0     = s_ptr[0];
        if constexpr (Two) {
            r.packed1 = *reinterpret_cast<const uint2*>(c_ptr + 8);
            r.sc1     = s_ptr[1];
        }
    }
}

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

template <bool Two>
__device__ __forceinline__ void store_act_tile_256(_Float16 (&sa)[64][72], const ActRaw256<Two>& r, int tid) {
    const int lr = tid >> 2;
    const int s  = tid & 3;
    _Float16* dst = &sa[lr][s * 16];
    if (r.valid) {
        v8f16 q0, q1;
        dequant_e2m1_16(r.packed0, r.sc0, q0, q1);
        if constexpr (Two) {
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

// 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=64, BN=64(swiglu)/128(down), BK=64, 2x A-reuse, zero scratch spill on gfx11.
template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_kernel(Product p) {
    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const int64_t row_bytes = (p.w_cols / 64) * 36;
    const int64_t nblk = p.w_cols / 64;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const uint8_t* base_as = tiled_src ? nullptr : (base_a + tok_scale_off(p.tokens, eff_cols));

    alignas(16) __shared__ _Float16 sa[64][72];
    alignas(16) __shared__ _Float16 sw[128][72];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;

    const int32_t total_work = (p.tile_off != nullptr)
        ? (p.tile_off[p.n] - p.tile_off[0])
        : ((p.blk_off[p.n] - p.blk_off[0]) * 2);

    for (int32_t work_id = (int32_t) blockIdx.y; work_id < total_work; work_id += (int32_t) gridDim.y) {
        int e = 0;
        int32_t local_r0 = 0;
        int32_t gtile = 0;
        if (p.tile_off != nullptr) {
            gtile = p.tile_off[0] + work_id;
            e = find_expert_for_tile(p.tile_off, p.n, gtile);
            local_r0 = (gtile - p.tile_off[e]) * kTileTokens;
        } else {
            const int32_t blk_id = work_id >> 1;
            const int32_t half   = work_id & 1;
            const int32_t gblk = p.blk_off[0] + blk_id;
            e = find_expert_for_tile(p.blk_off, p.n, gblk);
            local_r0 = ((gblk - p.blk_off[e]) * 2 + half) * kTileTokens;
        }
        const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
        const int32_t row_base = r0 + local_r0;
        const int32_t tile_rows = min((int32_t) kTileTokens, r1 - row_base);
        if (tile_rows <= 0) continue;

        const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                            : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]);
        const uint8_t* w = blob + p.w_off;

        ActRaw256<Two> ar; WRaw wr;
        if (nblk > 0) {
            load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, 0, tid, tiled_src, gtile);
            if constexpr (Swiglu)
                load_w_raw_128_256(wr, w, n0, out_cols, w + out_cols * row_bytes, n0, out_cols, row_bytes, 0, tid);
            else
                load_w_raw_128_256(wr, w, n0, out_cols, nullptr, 0, 0, row_bytes, 0, tid);
            store_act_tile_256<Two>(sa, ar, tid);
            store_w_tile_128_256(sw, wr, tid);
            __syncthreads();
        }

        if constexpr (Swiglu) {
            const int wm = warp >> 1;   // 0..3 (16 M rows each)
            const int wn = warp & 1;    // 0..1 (32 N features each)
            v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
            v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
            for (int64_t blk = 0; blk < nblk; ++blk) {
                if (blk + 1 < nblk) {
                    load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile);
                    load_w_raw_128_256(wr, w, n0, out_cols, w + out_cols * row_bytes, n0, out_cols, row_bytes, blk + 1, tid);
                }
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const v8f16 a0  = *reinterpret_cast<const v8f16*>(&sa[wm * 16 + l_row][ks + l_hk]);
                    const v8f16 bg0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 bg1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    const v8f16 bu0 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 bu1 = *reinterpret_cast<const v8f16*>(&sw[64 + wn * 32 + 16 + l_row][ks + l_hk]);
                    acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g0);
                    acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g1);
                    acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u0);
                    acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u1);
                }
                if (blk + 1 < nblk) {
                    __syncthreads();
                    store_act_tile_256<Two>(sa, ar, tid);
                    store_w_tile_128_256(sw, wr, tid);
                    __syncthreads();
                }
            }
            const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
            const int64_t o0 = n0 + wn * 32 + l_row;
            const int64_t o1 = n0 + wn * 32 + 16 + l_row;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = wm * 16 + (lane >> 4) * 8 + i;
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const float gscale = tiled_src ? p.gs[(int64_t) gtile * kTileTokens + lr] : p.gs[p.ids[row]];
                const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                if (o0 < out_cols) {
                    const float v0 = eval_act(acc_g0[i] * gscale, acc_u0[i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(v0);
                    else p.dst[dst_row * p.ld_dst + o0] = v0;
                }
                if (o1 < out_cols) {
                    const float v1 = eval_act(acc_g1[i] * gscale, acc_u1[i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(v1);
                    else p.dst[dst_row * p.ld_dst + o1] = v1;
                }
            }
        } else {
            const int wm = warp >> 2;   // 0..1 (32 M rows each)
            const int wn = warp & 3;    // 0..3 (32 N cols each)
            v8f32 acc[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
            for (int64_t blk = 0; blk < nblk; ++blk) {
                if (blk + 1 < nblk) {
                    load_act_raw_256<Two>(ar, base_a, base_as, p.ids, row_base, tile_rows, p.w_cols, blk + 1, tid, tiled_src, gtile);
                    load_w_raw_128_256(wr, w, n0, out_cols, nullptr, 0, 0, row_bytes, blk + 1, tid);
                }
#pragma unroll
                for (int ks = 0; ks < 64; ks += 16) {
                    const v8f16 a0 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 a1 = *reinterpret_cast<const v8f16*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v8f16 b0 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    const v8f16 b1 = *reinterpret_cast<const v8f16*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                    acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b0, acc[0][0]);
                    acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b1, acc[0][1]);
                    acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b0, acc[1][0]);
                    acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b1, acc[1][1]);
                }
                if (blk + 1 < nblk) {
                    __syncthreads();
                    store_act_tile_256<Two>(sa, ar, tid);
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
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 8-warp FP16 WMMA NVFP4 MoE GEMM: BM=128, BN=128 (64 gate+64 up or 128 down), BK=32, 4x2 warps,
// hoisted row pointers, 2x weight reuse via blk_off, 20 KiB LDS (sa[128][40] + sw[128][40]) -> 3 WGs/CU on gfx11.
struct WRaw1 {
    uint32_t w0, w1;
    uint8_t sc;
    bool valid;
};

__device__ __forceinline__ void dequant_w_e2m1_16(uint32_t w0, uint32_t w1, uint8_t sb, v8f16& out0, v8f16& out1) {
    const _Float16 sc = ue4m3_to_f16(sb);
    const v8f16 vsc = {sc, sc, sc, sc, sc, sc, sc, sc};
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
    out0 = q0 * vsc;
    out1 = q1 * vsc;
}

template <bool Swiglu, bool Two>
__global__ __launch_bounds__(256, 2) void moe_fp4_run_wmma_128_kernel(Product p) {
    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const int64_t nblk = p.w_cols / 64;   // number of BK=64 blocks
    const int64_t row_bytes = nblk * 36;
    const bool tiled_src = (p.ids == nullptr);
    const int64_t eff_cols = Two ? (2 * p.w_cols) : p.w_cols;
    const size_t t_stride = tile_stride_bytes(eff_cols);
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const auto* base_a = static_cast<const uint8_t*>(p.a4);
    const size_t base_as_off = tiled_src ? 0u : tok_scale_off(p.tokens, eff_cols);

    // Exact 32 KiB XOR-swizzled LDS (2 WG/CU, 0 bank conflicts).
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int l_row0 = tid >> 2;          // 0..63 (4 consecutive threads/row = 32B/64B coalesced)
    const int l_row1 = l_row0 + 64;       // 64..127
    const int l_sub  = tid & 3;           // 0..3 (16-elem scale group within BK=64)

    auto load_frag = [lane](const uint4* row_u4, int ks, int row_id) -> v8f16 {
        const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ (row_id & 7)];
        v8f16 f;
        __builtin_memcpy(&f, &v, 16);
        return f;
    };

    const int32_t total_blks = p.blk_off[p.n] - p.blk_off[0];
    for (int32_t blk_id = (int32_t) blockIdx.y; blk_id < total_blks; blk_id += (int32_t) gridDim.y) {
        const int32_t gblk = p.blk_off[0] + blk_id;
        const int e = find_expert_for_tile(p.blk_off, p.n, gblk);
        const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
        const int32_t local_blk = gblk - p.blk_off[e];
        const int32_t row_base = r0 + local_blk * (2 * kTileTokens);
        const int32_t tile_rows = min((int32_t)(2 * kTileTokens), r1 - row_base);
        if (tile_rows <= 0) continue;

        const int32_t gtile0 = tiled_src ? (p.tile_off[e] + local_blk * 2) : 0;
        const int32_t gtile1 = gtile0 + 1;

        using GPtr8 = const __attribute__((address_space(1))) uint8_t*;
        using GPtr32 = const __attribute__((address_space(1))) uint32_t*;
        const GPtr8 blob = (GPtr8)(uintptr_t)(
            p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e])
                    : (p.base ? (p.base + (size_t) e * p.stride) : p.blob[e]));
        const GPtr8 w = blob + p.w_off;

        const bool av0 = (l_row0 < tile_rows);
        const bool av1 = (l_row1 < tile_rows);
        const int32_t tok0 = (!tiled_src && av0) ? p.ids[row_base + l_row0] : 0;
        const int32_t tok1 = (!tiled_src && av1) ? p.ids[row_base + l_row1] : 0;

        const bool wv0 = (n0 + l_row0 < out_cols);
        const bool wv1 = Swiglu ? wv0 : (n0 + l_row1 < out_cols);
        const size_t w_row1_delta = (size_t)(Swiglu ? out_cols : 64) * (size_t) row_bytes;
        const GPtr8 w_base0 = w + (size_t)(n0 + l_row0) * (size_t) row_bytes;
        const size_t a_sub_c = Two ? (size_t)(l_sub * 16) : (size_t)(l_sub * 8);
        const size_t a_sub_s = Two ? (size_t)(l_sub * 2)  : (size_t) l_sub;
        // Hoist integer byte offsets off base_a (no nullable generic pointers -> global_load, 0 flat_load).
        const size_t tile_scale_off = (size_t) kTileTokens * code_row_bytes + (size_t) l_row0 * scale_row_bytes;
        const size_t a0_c_base = (tiled_src
            ? ((size_t) gtile0 * t_stride + (size_t) l_row0 * code_row_bytes)
            : ((size_t) tok0 * code_row_bytes)) + a_sub_c;
        const size_t a0_s_base = (tiled_src
            ? ((size_t) gtile0 * t_stride + tile_scale_off)
            : (base_as_off + (size_t) tok0 * scale_row_bytes)) + a_sub_s;
        const size_t a1_c_base = (tiled_src
            ? ((size_t) gtile1 * t_stride + (size_t) l_row0 * code_row_bytes)
            : ((size_t) tok1 * code_row_bytes)) + a_sub_c;
        const size_t a1_s_base = (tiled_src
            ? ((size_t) gtile1 * t_stride + tile_scale_off)
            : (base_as_off + (size_t) tok1 * scale_row_bytes)) + a_sub_s;

        struct ActRawMin {
            uint2 packed0;
            uint2 packed1;
            uint8_t sc0;
            uint8_t sc1;
        };
        struct WRawMin {
            uint32_t w0, w1;
            uint8_t sc;
        };

        auto load_a1 = [&](ActRawMin& ar, bool valid, int half, int32_t /*tok*/, uint32_t blk) {
            if (!valid) return;
            const size_t cp_off = (half ? a1_c_base : a0_c_base) + (size_t) blk * (Two ? 64u : 32u);
            const size_t sp_off = (half ? a1_s_base : a0_s_base) + (size_t) blk * (Two ? 8u : 4u);
            ar.packed0 = *reinterpret_cast<const uint2*>(base_a + cp_off);
            ar.sc0     = base_a[sp_off];
            if constexpr (Two) {
                ar.packed1 = *reinterpret_cast<const uint2*>(base_a + cp_off + 8);
                ar.sc1     = base_a[sp_off + 1];
            }
        };
        auto load_w1 = [&](WRawMin& wr, bool valid, int half, uint32_t blk) {
            if (!valid) return;
            const GPtr8 wb = (half ? (w_base0 + w_row1_delta) : w_base0) + (size_t) blk * 36u;
            wr.sc = wb[l_sub];
            const GPtr8 wq = wb + 4 + l_sub * 8;
            wr.w0 = *reinterpret_cast<GPtr32>(wq);
            wr.w1 = *reinterpret_cast<GPtr32>(wq + 4);
        };
        auto store_a_row = [l_sub](const ActRawMin& ar, bool valid, uint4* row_u4, int row_id) {
            const int swz = row_id & 7;
            if (valid) {
                v8f16 q0, q1;
                dequant_e2m1_16(ar.packed0, ar.sc0, q0, q1);
                if constexpr (Two) {
                    v8f16 r0, r1;
                    dequant_e2m1_16(ar.packed1, ar.sc1, r0, r1);
                    q0 = q0 + r0;
                    q1 = q1 + r1;
                }
                uint4 u0, u1;
                __builtin_memcpy(&u0, &q0, 16);
                __builtin_memcpy(&u1, &q1, 16);
                row_u4[(l_sub * 2) ^ swz]     = u0;
                row_u4[(l_sub * 2 + 1) ^ swz] = u1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                row_u4[(l_sub * 2) ^ swz]     = z;
                row_u4[(l_sub * 2 + 1) ^ swz] = z;
            }
        };
        auto store_w_row = [l_sub](const WRawMin& wr, bool valid, uint4* row_u4, int row_id) {
            const int swz = row_id & 7;
            if (valid) {
                v8f16 q0, q1;
                dequant_w_e2m1_16(wr.w0, wr.w1, wr.sc, q0, q1);
                uint4 u0, u1;
                __builtin_memcpy(&u0, &q0, 16);
                __builtin_memcpy(&u1, &q1, 16);
                row_u4[(l_sub * 2) ^ swz]     = u0;
                row_u4[(l_sub * 2 + 1) ^ swz] = u1;
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                row_u4[(l_sub * 2) ^ swz]     = z;
                row_u4[(l_sub * 2 + 1) ^ swz] = z;
            }
        };

        const uint32_t nblk_u = (uint32_t) nblk;
        ActRawMin ar0, ar1;
        WRawMin wr0, wr1;
        if (nblk_u > 0u) {
            load_a1(ar0, av0, 0, tok0, 0u);
            load_a1(ar1, av1, 1, tok1, 0u);
            load_w1(wr0, wv0, 0, 0u);
            load_w1(wr1, wv1, 1, 0u);
            store_a_row(ar0, av0, sa[l_row0], l_row0);
            store_a_row(ar1, av1, sa[l_row1], l_row1);
            store_w_row(wr0, wv0, sw[l_row0], l_row0);
            store_w_row(wr1, wv1, sw[l_row1], l_row1);
            __syncthreads();
        }

        const int wm = warp >> 1;   // 0..3 (32 M rows each = 2x16)
        const int wn = warp & 1;    // 0..1 (32 N features for Swiglu, 64 N cols for Down)

        if constexpr (Swiglu) {
            v8f32 acc_g[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
            v8f32 acc_u[2][2] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
                    const int ma0 = wm * 32 + 0  + l_row;
                    const int ma1 = wm * 32 + 16 + l_row;
                    const int wg0 = wn * 32 + 0  + l_row;
                    const int wg1 = wn * 32 + 16 + l_row;
                    const int wu0 = 64 + wg0;
                    const int wu1 = 64 + wg1;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const v8f16 a0  = load_frag(sa[ma0], ks, ma0);
                        const v8f16 a1  = load_frag(sa[ma1], ks, ma1);
                        const v8f16 bg0 = load_frag(sw[wg0], ks, wg0);
                        const v8f16 bg1 = load_frag(sw[wg1], ks, wg1);
                        acc_g[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg0, acc_g[0][0]);
                        acc_g[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bg1, acc_g[0][1]);
                        acc_g[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg0, acc_g[1][0]);
                        acc_g[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bg1, acc_g[1][1]);
                        const v8f16 bu0 = load_frag(sw[wu0], ks, wu0);
                        const v8f16 bu1 = load_frag(sw[wu1], ks, wu1);
                        acc_u[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu0, acc_u[0][0]);
                        acc_u[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, bu1, acc_u[0][1]);
                        acc_u[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu0, acc_u[1][0]);
                        acc_u[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, bu1, acc_u[1][1]);
                    }
                }
                if (blk + 1u < nblk_u) {
                    __syncthreads();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    __syncthreads();
                }
            }
            const float* tail = reinterpret_cast<const float*>(blob + p.tail_off);
            const int64_t o0 = n0 + wn * 32 + l_row;
            const int64_t o1 = n0 + wn * 32 + 16 + l_row;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
                    if (lr_out >= tile_rows) continue;
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src
                        ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                        : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
                    if (o0 < out_cols) {
                        const float v0 = eval_act(acc_g[mi][0][i] * gscale, acc_u[mi][0][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(v0);
                        else p.dst[dst_row * p.ld_dst + o0] = v0;
                    }
                    if (o1 < out_cols) {
                        const float v1 = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(v1);
                        else p.dst[dst_row * p.ld_dst + o1] = v1;
                    }
                }
            }
        } else {
            v8f32 acc[2][4] = {
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} },
                { {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0} }
            };
#pragma unroll 1
            for (uint32_t blk = 0u; blk < nblk_u; ++blk) {
                if (blk + 1u < nblk_u) {
                    load_a1(ar0, av0, 0, tok0, blk + 1u);
                    load_a1(ar1, av1, 1, tok1, blk + 1u);
                    load_w1(wr0, wv0, 0, blk + 1u);
                    load_w1(wr1, wv1, 1, blk + 1u);
                }
                if (wm * 32 < tile_rows) {
                    const int ma0 = wm * 32 + 0  + l_row;
                    const int ma1 = wm * 32 + 16 + l_row;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const v8f16 a0 = load_frag(sa[ma0], ks, ma0);
                        const v8f16 a1 = load_frag(sa[ma1], ks, ma1);
#pragma unroll
                        for (int nj = 0; nj < 4; ++nj) {
                            const int wr = wn * 64 + nj * 16 + l_row;
                            const v8f16 b = load_frag(sw[wr], ks, wr);
                            acc[0][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a0, b, acc[0][nj]);
                            acc[1][nj] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a1, b, acc[1][nj]);
                        }
                    }
                }
                if (blk + 1u < nblk_u) {
                    __syncthreads();
                    store_a_row(ar0, av0, sa[l_row0], l_row0);
                    store_a_row(ar1, av1, sa[l_row1], l_row1);
                    store_w_row(wr0, wv0, sw[l_row0], l_row0);
                    store_w_row(wr1, wv1, sw[l_row1], l_row1);
                    __syncthreads();
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr_out = wm * 32 + mi * 16 + (lane >> 4) * 8 + i;
                    if (lr_out >= tile_rows) continue;
                    const int32_t row = row_base + lr_out;
                    const float gscale = tiled_src
                        ? p.gs[(int64_t)((lr_out < 64) ? gtile0 : gtile1) * kTileTokens + (lr_out & 63)]
                        : p.gs[p.ids[row]];
                    const int64_t dst_row = p.dst_ids ? p.dst_ids[row] : row;
#pragma unroll
                    for (int nj = 0; nj < 4; ++nj) {
                        const int64_t o = n0 + wn * 64 + nj * 16 + l_row;
                        if (o < out_cols) {
                            const float v = acc[mi][nj][i] * gscale;
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
                            else p.dst[dst_row * p.ld_dst + o] = v;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}


struct ActRawEx {
    uint2 packed0[2];
    uint2 packed1[2];
    uint8_t sc0[2];
    uint8_t sc1[2];
    bool valid[2];
};

__device__ __forceinline__ void load_act_raw_64_ex(
    ActRawEx& r, const uint8_t* __restrict__ a_codes_base, const uint8_t* __restrict__ a_scales_base,
    const int32_t* __restrict__ ids, int32_t row_base, int32_t tile_rows, int64_t w_cols, int64_t b, int tid,
    bool tiled_src, int32_t gtile, bool two) {
    const int64_t eff_cols = two ? (2 * w_cols) : w_cols;
    const size_t code_row_bytes  = (size_t)(eff_cols >> 1);
    const size_t scale_row_bytes = (size_t)(eff_cols >> 4);
    const uint8_t* tbase = tiled_src ? (a_codes_base + (size_t) gtile * tile_stride_bytes(eff_cols)) : nullptr;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        r.valid[p] = (lr < tile_rows);
        if (r.valid[p]) {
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
            r.packed0[p] = *reinterpret_cast<const uint2*>(c_ptr);
            r.sc0[p]     = s_ptr[0];
            if (two) {
                r.packed1[p] = *reinterpret_cast<const uint2*>(c_ptr + 8);
                r.sc1[p]     = s_ptr[1];
            }
        }
    }
}

__device__ __forceinline__ void store_act_tile_64_ex(_Float16 (&sa)[64][72], const ActRawEx& r, int tid, bool two) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int sb = p * 128 + tid;
        const int lr = sb >> 2;
        const int s  = sb & 3;
        _Float16* dst = &sa[lr][s * 16];
        if (r.valid[p]) {
            v8f16 q0, q1;
            dequant_e2m1_16(r.packed0[p], r.sc0[p], q0, q1);
            if (two) {
                v8f16 r0, r1;
                dequant_e2m1_16(r.packed1[p], r.sc1[p], r0, r1);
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
}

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
                    const float v = eval_act(acc_g[nj][i] * gscale, acc_u[nj][i] * gscale, p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                    if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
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
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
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
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o0] = basalt::kernels::f16_from_f32(h);
                        else p.dst[dst_row * p.ld_dst + o0] = h;
                    }
                    if (o1 < out_cols) {
                        const float h = eval_act(acc_g[mi][1][i] * gscale, acc_u[mi][1][i] * gscale,
                                                 p.gelu, p.gate_softcap, p.up_softcap, p.swiglu_limit, tail);
                        if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o1] = basalt::kernels::f16_from_f32(h);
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
                            if (p.dst_f16) p.dst_f16[dst_row * p.ld_dst + o] = basalt::kernels::f16_from_f32(v);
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
    if (is_wmma_device() && (p.w_cols & 63) == 0 && (p.tile_off != nullptr || p.blk_off != nullptr)) {
        if (is_gfx12_device()) {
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
        } else {
            if (p.blk_off != nullptr) {
                const unsigned max_blks = p.blocks > 0
                    ? (unsigned) p.blocks
                    : (unsigned)((p.max_rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + p.n);
                if (max_blks > 0) {
                    if (p.swiglu) {
                        dim3 grid((unsigned)((out_cols + 63) / 64), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_128_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    } else {
                        dim3 grid((unsigned)((out_cols + 127) / 128), max_blks);
                        if (p.two) moe_fp4_run_wmma_128_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_128_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    }
                    return;
                }
            }
            if (p.tile_off != nullptr) {
                const unsigned max_tiles = p.blocks > 0
                    ? (unsigned)(p.blocks * 2)
                    : (unsigned)((p.max_rows + kTileTokens - 1) / kTileTokens + p.n);
                if (max_tiles > 0) {
                    if (p.swiglu) {
                        dim3 grid((unsigned)((out_cols + 63) / 64), max_tiles);
                        if (p.two) moe_fp4_run_wmma_kernel<true, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_kernel<true, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    } else {
                        dim3 grid((unsigned)((out_cols + 127) / 128), max_tiles);
                        if (p.two) moe_fp4_run_wmma_kernel<false, true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                        else       moe_fp4_run_wmma_kernel<false, false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
                    }
                    return;
                }
            }
        }
    }
    const int64_t max_r = p.max_rows > 0 ? p.max_rows : (p.blocks > 0 ? p.blocks * 2 * kTileTokens : 1);
    dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned) max_r, (unsigned) p.n);
    moe_fp4_run_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(p);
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
        plan_blocks(g.rel, n, g.toh, blk_off, stream, nullptr);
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
bool tma_fits(int n_embd, int ff) { return is_wmma_device() && (n_embd % 64 == 0) && (ff % 64 == 0); }
void run_batch(const Batch& b, void* stream) {
    if (b.n <= 0 || b.total_rows <= 0) return;
    if (is_wmma_device()) {
        const unsigned max_tiles = (unsigned)((b.total_rows + kTileTokens - 1) / kTileTokens + b.n);
        if (is_gfx12_device() && b.blk_off != nullptr) {
            const unsigned max_blks = (unsigned)((b.total_rows + 2 * kTileTokens - 1) / (2 * kTileTokens) + b.n);
            dim3 g_gu((unsigned)((b.ff + 63) / 64), max_blks);
            batch_gate_up_wmma_128_gfx12_kernel<<<g_gu, 256, 0, (cudaStream_t) stream>>>(b);
            dim3 g_q((unsigned)((kTileTokens + 3) / 4), max_tiles);
            quantize_tiled_batch_bf16_kernel<<<g_q, 128, 0, (cudaStream_t) stream>>>(
                b.h_bf16, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff);
            dim3 g_dn((unsigned)((b.n_embd + 127) / 128), max_blks);
            batch_down_wmma_128_gfx12_kernel<<<g_dn, 256, 0, (cudaStream_t) stream>>>(b);
            return;
        }
        dim3 g_gu((unsigned)((b.ff + 63) / 64), max_tiles);
        batch_gate_up_wmma_kernel<<<g_gu, 128, 0, (cudaStream_t) stream>>>(b);
        dim3 g_q((unsigned)((kTileTokens + 3) / 4), max_tiles);
        quantize_tiled_batch_bf16_kernel<<<g_q, 128, 0, (cudaStream_t) stream>>>(
            b.h_bf16, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff);
        dim3 g_dn((unsigned)((b.n_embd + 127) / 128), max_tiles);
        batch_down_wmma_kernel<<<g_dn, 128, 0, (cudaStream_t) stream>>>(b);
        return;
    }
    dim3 g_gu((unsigned)((b.ff + 127) / 128), (unsigned) b.total_rows, (unsigned) b.n);
    batch_gate_up_kernel<<<g_gu, 128, 0, (cudaStream_t) stream>>>(b);
    dim3 g_q((unsigned) b.total_rows, (unsigned) b.n);
    quantize_tiled_kernel<2><<<g_q, 256, 0, (cudaStream_t) stream>>>(
        b.h_bf16, nullptr, b.bounds, b.tile_off, b.n, static_cast<uint8_t*>(b.a4h), b.gsh, b.ff, b.ff, false);
    dim3 g_dn((unsigned)((b.n_embd + 127) / 128), (unsigned) b.total_rows, (unsigned) b.n);
    batch_down_kernel<<<g_dn, 128, 0, (cudaStream_t) stream>>>(b);
}
void warm() {}

}  // namespace basalt::prefill::fp4
