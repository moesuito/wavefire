// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/log.hpp"

#include "moe_mxfp8_w4_dispatch.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::prefill::mxfp8 {
namespace {

__host__ __device__ __forceinline__ size_t scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols + 15) & ~size_t(15);
}
__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return __uint_as_float(0x00400000u);  // 2^-127
    return __uint_as_float((uint32_t) e << 23);
}
__device__ __forceinline__ float ue8m0_to_f32_x256(uint8_t e) {
    // Returns ue8m0_to_f32(e) * 256.0f (2^8) to cancel the 2^-8 factor in e4m3x2_to_f16x2_2m8.
    const uint32_t eb = min((uint32_t) e + 8u, 255u);
    return __uint_as_float(eb << 23);
}
__device__ __forceinline__ uint8_t f32_to_ue8m0(float amax) {
    if (amax <= 0.0f) return 0;
    const float sc = amax / 448.0f;
    int exp = 0;
    float m = frexpf(sc, &exp);
    // sc = m * 2^exp, m in [0.5, 1). Ceil power of two: 2^exp if m > 0.5 else 2^(exp-1).
    int e = (m > 0.5f) ? exp : (exp - 1);
    int biased = e + 127;
    if (biased < 0) biased = 0;
    if (biased > 254) biased = 254;
    return (uint8_t) biased;
}
__device__ __forceinline__ uint8_t f32_to_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)(__builtin_amdgcn_cvt_pk_fp8_f32(v, 0.0f, 0u, false) & 0xFFu);
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint32_t sign = (uint32_t(b) & 0x80u) << 24;
    const uint32_t exp = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t mant = uint32_t(b) & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) return __uint_as_float(sign | 0x7FC00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}
__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
}

template <int BT>
__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off) {
    if (threadIdx.x != 0) return;
    int32_t acc = 0;
    blk_off[0] = 0;
    for (int i = 0; i < n; ++i) {
        int32_t cnt = bounds[i + 1] - bounds[i];
        acc += (cnt + BT - 1) / BT;
        blk_off[i + 1] = acc;
    }
}

template <bool IsF16>
__global__ void quantize_mxfp8_kernel(const void* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales) {
    const int64_t r = blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (r >= rows || b >= nb) return;
    const int64_t idx = r * ld + b * 32 + lane;
    const float v = IsF16 ? basalt::kernels::f32_from_f16(reinterpret_cast<const uint16_t*>(x)[idx])
                          : reinterpret_cast<const float*>(x)[idx];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t e = f32_to_ue8m0(amax);
    const float s = ue8m0_to_f32(e);
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    codes[r * cols + b * 32 + lane] = f32_to_e4m3(v * inv);
    if (lane == 0) scales[r * nb + b] = e;
}

__global__ void quantize_range_mxfp8_kernel(const float* __restrict__ x, int64_t cols, int64_t ld,
                                            uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                            const int32_t* __restrict__ first, const int32_t* __restrict__ end) {
    const int64_t r = (int64_t)(*first) + blockIdx.y;
    if (r >= (int64_t)(*end)) return;
    const int64_t b = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int64_t nb = cols / 32;
    if (b >= nb) return;
    const float v = x[r * ld + b * 32 + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const uint8_t e = f32_to_ue8m0(amax);
    const float s = ue8m0_to_f32(e);
    const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
    codes[r * cols + b * 32 + lane] = f32_to_e4m3(v * inv);
    if (lane == 0) scales[r * nb + b] = e;
}

__global__ void write_table_kernel(BlobTable t, unsigned long long* __restrict__ dst) {
    const int i = threadIdx.x;
    if (i < t.n) dst[i] = reinterpret_cast<unsigned long long>(t.blob[i]);
}

__device__ __forceinline__ float dot_mxfp8_row(const uint8_t* w_row_blocks, const uint8_t* ac,
                                               const uint8_t* as, int64_t w_cols) {
    const int64_t nblk = w_cols / 128;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 132;
        const uint8_t* wd = wb;
        const uint8_t* wq = wb + 4;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float scale = ue8m0_to_f32(wd[s]) * ue8m0_to_f32(as[b * 4 + s]);
            float sub = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j)
                sub = fmaf(e4m3_to_f32(wq[s * 32 + j]), e4m3_to_f32(ac[b * 128 + s * 32 + j]), sub);
            sum = fmaf(sub, scale, sum);
        }
    }
    return sum;
}

__device__ __forceinline__ float dot_mxfp4_row(const uint8_t* w_row_blocks, const uint8_t* ac,
                                               const uint8_t* as, int64_t w_cols) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const int64_t nblk = w_cols / 32;
    float sum = 0.0f;
    for (int64_t b = 0; b < nblk; ++b) {
        const uint8_t* wb = w_row_blocks + b * 17;
        const float scale = ue8m0_to_f32(wb[0]) * ue8m0_to_f32(as[b]);
        float sub = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = wb[1 + j];
            sub = fmaf(kE2M1[q & 0xFu], e4m3_to_f32(ac[b * 32 + j]), sub);
            sub = fmaf(kE2M1[q >> 4], e4m3_to_f32(ac[b * 32 + 16 + j]), sub);
        }
        sum = fmaf(sub, scale, sum);
    }
    return sum;
}

using v8f32   = float __attribute__((ext_vector_type(8)));
using v8bf16  = short __attribute__((ext_vector_type(8)));
using v16bf16 = short __attribute__((ext_vector_type(16)));

__device__ __forceinline__ float eval_mxfp8_swiglu(float g, float u, bool gelu, float cg, float cu) {
    if (gelu) return gelu_tanh(g) * u;
    if (cg > 0.0f || cu > 0.0f) {
        const float gc = cg > 0.0f ? cg * tanhf(g / cg) : g;
        const float uc = cu > 0.0f ? cu * tanhf(u / cu) : u;
        return (gc / (1.0f + expf(-g))) * uc;
    }
    return (g / (1.0f + expf(-g))) * u;
}

// Bit-exact 3-op E4M3 -> 2^-8 * FP16 for both normal (e>=1) and subnormal (e==0) values:
// placing each E4M3 byte in bits [15:8] / [31:24], (p & 0x80008000) | ((p >> 1) & 0x3F803F80)
// yields exact FP16 scaled by 2^-8; the 2^8 factor is folded into ue8m0_to_f32_x256(e).
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_2m8(uint32_t word, uint32_t sel) {
    const uint32_t p = __builtin_amdgcn_perm(0u, word, sel);
    return (p & 0x80008000u) | ((p >> 1) & 0x3F803F80u);
}

__device__ __forceinline__ uint32_t pack_2x_e4m3_scaled_bf16(uint32_t word, uint32_t sel, float s) {
    const uint32_t f16x2 = e4m3x2_to_f16x2_2m8(word, sel);
    using v2f16_t = _Float16 __attribute__((ext_vector_type(2)));
    v2f16_t h;
    __builtin_memcpy(&h, &f16x2, 4);
    const uint32_t lo = __float_as_uint((float) h[0] * s);
    const uint32_t hi = __float_as_uint((float) h[1] * s);
    return __builtin_amdgcn_perm(hi, lo, 0x07060302u);
}

struct MxRaw16 {
    uint4 w[2];
    float sc[2];
};

__device__ __forceinline__ void store_mx_tile_64_swz(uint4 (&sm)[64][8], const MxRaw16& r,
                                                     const bool valid[2], int tid) {
    const int q4 = tid & 3;
    const int base_lr = tid >> 2;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int lr = p * 32 + base_lr;
        const int swz = lr & 7;
        if (valid[p]) {
            const float s = r.sc[p];
            const uint4 u = r.w[p];
            const uint4 v0 = make_uint4(
                pack_2x_e4m3_scaled_bf16(u.x, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.x, 0x030C020Cu, s),
                pack_2x_e4m3_scaled_bf16(u.y, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.y, 0x030C020Cu, s));
            const uint4 v1 = make_uint4(
                pack_2x_e4m3_scaled_bf16(u.z, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.z, 0x030C020Cu, s),
                pack_2x_e4m3_scaled_bf16(u.w, 0x010C000Cu, s),
                pack_2x_e4m3_scaled_bf16(u.w, 0x030C020Cu, s));
            sm[lr][(q4 * 2) ^ swz]     = v0;
            sm[lr][(q4 * 2 + 1) ^ swz] = v1;
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            sm[lr][(q4 * 2) ^ swz]     = z;
            sm[lr][(q4 * 2 + 1) ^ swz] = z;
        }
    }
}

template <bool Swiglu>
__global__ __launch_bounds__(128, 4) void moe_mxfp8_run_wmma_kernel(Product p) {
    const int64_t blk_id = (int64_t)(blockIdx.y >> 1);
    const int64_t half   = (int64_t)(blockIdx.y & 1);
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + (local_blk * 2 + (int32_t) half) * 64;
    const int32_t tile_rows = min(64, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 32 : 64);
    const uintptr_t w_addr = (p.blobs ? (uintptr_t) p.blobs[e] : reinterpret_cast<uintptr_t>(p.base + (size_t) e * p.stride)) + p.w_off;
    const auto* w = reinterpret_cast<const uint8_t __attribute__((address_space(1)))*>(w_addr);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    // Exact 16 KiB XOR-8 swizzled LDS (up to 4 WG/CU, 0 bank conflicts).
    __shared__ __align__(16) uint4 sa[64][8];
    __shared__ __align__(16) uint4 sw[64][8];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int q4 = tid & 3;
    const int base_lr = tid >> 2;

    auto load_frag = [lane](const uint4* row_u4, int ks, int row_id) -> v8bf16 {
        const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ (row_id & 7)];
        v8bf16 f;
        __builtin_memcpy(&f, &v, 16);
        return f;
    };

    // Hoist integer byte offsets off global base pointers (no nullable generic pointers -> global_load, 0 flat_load).
    size_t a_c_off[2];
    size_t a_s_off[2];
    bool a_valid[2];
    size_t w_row_off[2];
    bool w_valid[2];
#pragma unroll
    for (int pr = 0; pr < 2; ++pr) {
        const int lr = pr * 32 + base_lr;
        a_valid[pr] = (lr < tile_rows);
        if (a_valid[pr]) {
            const int64_t ar_idx = p.ids ? (int64_t) p.ids[row_base + lr] : (int64_t)(row_base + lr);
            a_c_off[pr] = (size_t)(ar_idx * p.w_cols + q4 * 16);
            a_s_off[pr] = (size_t)(ar_idx * nb + (q4 >> 1));
        } else {
            a_c_off[pr] = 0u;
            a_s_off[pr] = 0u;
        }
        int64_t wrow;
        if constexpr (Swiglu) {
            const int64_t ch = n0 + base_lr;
            w_valid[pr] = (ch < out_cols);
            wrow = (pr == 0) ? ch : (out_cols + ch);
        } else {
            wrow = n0 + lr;
            w_valid[pr] = (wrow < out_cols);
        }
        w_row_off[pr] = w_valid[pr] ? (size_t)(wrow * row_bytes) : 0u;
    }

    auto load_act = [&](MxRaw16& r, int64_t sb) {
        const size_t coff = (size_t) sb * 64u;
        const size_t soff = (size_t) sb * 2u;
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            if (a_valid[pr]) {
                r.w[pr]  = *reinterpret_cast<const uint4*>(a_codes + a_c_off[pr] + coff);
                r.sc[pr] = ue8m0_to_f32_x256(a_scales[a_s_off[pr] + soff]);
            }
        }
    };
    auto load_w = [&](MxRaw16& r, int64_t sb) {
        const int64_t b = sb >> 1;
        const int64_t half_k = sb & 1;
        const size_t blk_off = (size_t) b * 132u;
        const size_t q_off = blk_off + 4u + (size_t) half_k * 64u + (size_t) q4 * 16u;
        const size_t s_off = blk_off + (size_t) half_k * 2u + (size_t)(q4 >> 1);
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            if (w_valid[pr]) {
                const auto* qp = reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(w + w_row_off[pr] + q_off);
                r.w[pr]  = make_uint4(qp[0], qp[1], qp[2], qp[3]);
                r.sc[pr] = ue8m0_to_f32_x256(w[w_row_off[pr] + s_off]);
            }
        }
    };

    MxRaw16 ar, wr;
    if (n_sub64 > 0) {
        load_act(ar, 0);
        load_w(wr, 0);
        store_mx_tile_64_swz(sa, ar, a_valid, tid);
        store_mx_tile_64_swz(sw, wr, w_valid, tid);
        __syncthreads();
    }

    if constexpr (Swiglu) {
        v8f32 acc_g0 = {0,0,0,0,0,0,0,0}, acc_g1 = {0,0,0,0,0,0,0,0};
        v8f32 acc_u0 = {0,0,0,0,0,0,0,0}, acc_u1 = {0,0,0,0,0,0,0,0};
        const int ma0 = warp * 16 + l_row;
        for (int64_t sb = 0; sb < n_sub64; ++sb) {
            if (sb + 1 < n_sub64) {
                load_act(ar, sb + 1);
                load_w(wr, sb + 1);
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const v8bf16 a0  = load_frag(sa[ma0], ks, ma0);
                const v8bf16 bg0 = load_frag(sw[0  + l_row], ks, 0  + l_row);
                const v8bf16 bg1 = load_frag(sw[16 + l_row], ks, 16 + l_row);
                const v8bf16 bu0 = load_frag(sw[32 + l_row], ks, 32 + l_row);
                const v8bf16 bu1 = load_frag(sw[48 + l_row], ks, 48 + l_row);
                acc_g0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bg0, acc_g0);
                acc_g1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bg1, acc_g1);
                acc_u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bu0, acc_u0);
                acc_u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, bu1, acc_u1);
            }
            if (sb + 1 < n_sub64) {
                __syncthreads();
                store_mx_tile_64_swz(sa, ar, a_valid, tid);
                store_mx_tile_64_swz(sw, wr, w_valid, tid);
                __syncthreads();
            }
        }
        const int d_col = lane & 15;
        const int d_r0 = (lane >> 4) * 8;
        const int64_t oc0 = n0 + d_col;
        const int64_t oc1 = n0 + 16 + d_col;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = warp * 16 + d_r0 + i;
            if (lr >= tile_rows) continue;
            const int32_t row = row_base + lr;
            const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
            if (oc0 < out_cols) {
                const float v0 = eval_mxfp8_swiglu(acc_g0[i], acc_u0[i], p.gelu, p.gate_softcap, p.up_softcap);
                if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc0] = basalt::kernels::f16_from_f32(v0);
                else p.dst[dr * p.ld_dst + oc0] = v0;
            }
            if (oc1 < out_cols) {
                const float v1 = eval_mxfp8_swiglu(acc_g1[i], acc_u1[i], p.gelu, p.gate_softcap, p.up_softcap);
                if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc1] = basalt::kernels::f16_from_f32(v1);
                else p.dst[dr * p.ld_dst + oc1] = v1;
            }
        }
    } else {
        const int wm = warp >> 1;
        const int wn = warp & 1;
        v8f32 acc[2][2] = {
            {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}},
            {{0,0,0,0,0,0,0,0}, {0,0,0,0,0,0,0,0}},
        };
        const int ma0 = wm * 32 + 0  + l_row;
        const int ma1 = wm * 32 + 16 + l_row;
        const int wb0 = wn * 32 + 0  + l_row;
        const int wb1 = wn * 32 + 16 + l_row;
        for (int64_t sb = 0; sb < n_sub64; ++sb) {
            if (sb + 1 < n_sub64) {
                load_act(ar, sb + 1);
                load_w(wr, sb + 1);
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const v8bf16 a0 = load_frag(sa[ma0], ks, ma0);
                const v8bf16 a1 = load_frag(sa[ma1], ks, ma1);
                const v8bf16 b0 = load_frag(sw[wb0], ks, wb0);
                const v8bf16 b1 = load_frag(sw[wb1], ks, wb1);
                acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc[0][0]);
                acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b1, acc[0][1]);
                acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b0, acc[1][0]);
                acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc[1][1]);
            }
            if (sb + 1 < n_sub64) {
                __syncthreads();
                store_mx_tile_64_swz(sa, ar, a_valid, tid);
                store_mx_tile_64_swz(sw, wr, w_valid, tid);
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
                const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    const int64_t oc = n0 + wn * 32 + ni * 16 + l_row;
                    if (oc < out_cols) {
                        const float v = acc[mi][ni][i];
                        if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                        else p.dst[dr * p.ld_dst + oc] = v;
                    }
                }
            }
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
using v2i32_mx = int __attribute__((ext_vector_type(2)));
#endif

// Native gfx12 FP8 WMMA MoE MXFP8 kernel:
// - 256 threads = 8 warps (2x4 over M x N)
// - BM=64 tokens, BK=64 (two 32-element MXFP8 blocks), BN_W=128 weight rows
//   - Swiglu=true : 64 output channels (64 gate + 64 up rows in sw[stage][0..63] / [64..127])
//   - Swiglu=false: 128 output channels (sw[stage][0..127])
// - Raw uint8_t E4M3 double-buffered LDS (~31 KiB -> 2 WGs/CU), 1 __syncthreads() per K=64 step
// - Native __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 (zero E4M3->F32->BF16 LUT)
using MXGBytePtr = const uint8_t __attribute__((address_space(1)))*;
using MXGU32Ptr  = const uint32_t __attribute__((address_space(1)))*;

template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_mxfp8_run_wmma_gfx12_kernel(Product p) {
    const int64_t blk_id = (int64_t)(blockIdx.y >> 1);
    const int64_t half   = (int64_t)(blockIdx.y & 1);
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + (local_blk * 2 + (int32_t) half) * 64;
    const int32_t tile_rows = min(64, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e] : (uintptr_t)(p.base + (size_t) e * p.stride);
    MXGBytePtr w = reinterpret_cast<MXGBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    alignas(16) __shared__ uint8_t sa[64][72];
    alignas(16) __shared__ uint8_t sw[128][72];
    alignas(16) __shared__ float   sa_sc[64][2];
    alignas(16) __shared__ float   sw_sc[128][2];
    alignas(16) __shared__ int32_t s_arow[64];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;  // 0..1 (32 tokens/warp)
    const int wn   = warp & 3;   // 0..3 (16 SwiGLU ch or 32 Down ch per warp)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if (tid < 64) {
        s_arow[tid] = (tid < tile_rows)
                          ? (p.ids ? p.ids[row_base + tid] : (row_base + tid))
                          : -1;
    }
    __syncthreads();

    // Load coordinates for this thread (256 threads = 64 rows x 4 uint4s)
    const int a_lr  = tid >> 2;  // 0..63
    const int q4    = tid & 3;   // 0..3
    const int sb_th = q4 >> 1;   // 0..1
    const int32_t arow = s_arow[a_lr];

    int64_t w_row0, w_row1;
    bool w_ok0, w_ok1;
    if constexpr (Swiglu) {
        const int64_t ch = n0 + a_lr;
        w_ok0  = ch < out_cols;
        w_row0 = ch;
        w_ok1  = w_ok0;
        w_row1 = out_cols + ch;
    } else {
        w_row0 = n0 + a_lr;
        w_ok0  = w_row0 < out_cols;
        w_row1 = n0 + 64 + a_lr;
        w_ok1  = w_row1 < out_cols;
    }
    MXGBytePtr wp0 = w_ok0 ? (w + w_row0 * row_bytes) : nullptr;
    MXGBytePtr wp1 = w_ok1 ? (w + w_row1 * row_bytes) : nullptr;

    auto prefetch_step = [&](int64_t sb, uint4& pa, float& pas, uint4& pw0, float& pws0, uint4& pw1, float& pws1) {
        if (arow >= 0) {
            pa = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas = ue8m0_to_f32(a_scales[(int64_t) arow * nb + sb * 2 + sb_th]);
        } else {
            pa = make_uint4(0u, 0u, 0u, 0u);
            pas = 0.0f;
        }
        const int64_t blk_off = (sb >> 1) * 132;
        const int64_t half_k  = sb & 1;
        const int64_t q_off   = blk_off + 4 + half_k * 64 + q4 * 16;
        const int64_t s_off   = blk_off + half_k * 2 + sb_th;
        if (wp0) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp0 + q_off);
            pw0 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws0 = ue8m0_to_f32(wp0[s_off]);
        } else {
            pw0 = make_uint4(0u, 0u, 0u, 0u);
            pws0 = 0.0f;
        }
        if (wp1) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp1 + q_off);
            pw1 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws1 = ue8m0_to_f32(wp1[s_off]);
        } else {
            pw1 = make_uint4(0u, 0u, 0u, 0u);
            pws1 = 0.0f;
        }
    };

    auto store_stage = [&](uint4 pa, float pas, uint4 pw0, float pws0, uint4 pw1, float pws1) {
        *reinterpret_cast<uint4*>(&sa[a_lr][q4 * 16])       = pa;
        *reinterpret_cast<uint4*>(&sw[a_lr][q4 * 16])       = pw0;
        *reinterpret_cast<uint4*>(&sw[64 + a_lr][q4 * 16])  = pw1;
        if ((q4 & 1) == 0) {
            sa_sc[a_lr][sb_th]       = pas;
            sw_sc[a_lr][sb_th]       = pws0;
            sw_sc[64 + a_lr][sb_th]  = pws1;
        }
    };

    float acc[2][2][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][ni][i] = 0.0f;

    uint4 pa, pw0, pw1;
    float pas = 0.0f, pws0 = 0.0f, pws1 = 0.0f;
    if (n_sub64 > 0) {
        prefetch_step(0, pa, pas, pw0, pws0, pw1, pws1);
        store_stage(pa, pas, pw0, pws0, pw1, pws1);
        __syncthreads();
    }

    for (int64_t sb = 0; sb < n_sub64; ++sb) {
        if (sb + 1 < n_sub64) {
            prefetch_step(sb + 1, pa, pas, pw0, pws0, pw1, pws1);
        }

#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            v8f32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int ks = kb * 32 + kh * 16;
                const v2i32_mx a0 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                const v2i32_mx a1 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                v2i32_mx b0, b1;
                if constexpr (Swiglu) {
                    b0 = *reinterpret_cast<const v2i32_mx*>(&sw[     wn * 16 + l_row][ks + l_hk]);
                    b1 = *reinterpret_cast<const v2i32_mx*>(&sw[64 + wn * 16 + l_row][ks + l_hk]);
                } else {
                    b0 = *reinterpret_cast<const v2i32_mx*>(&sw[wn * 32 + 0  + l_row][ks + l_hk]);
                    b1 = *reinterpret_cast<const v2i32_mx*>(&sw[wn * 32 + 16 + l_row][ks + l_hk]);
                }
                d00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, d00);
                d01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, d01);
                d10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, d10);
                d11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, d11);
            }
            float ws0, ws1;
            if constexpr (Swiglu) {
                ws0 = sw_sc[     wn * 16 + d_col][kb];
                ws1 = sw_sc[64 + wn * 16 + d_col][kb];
            } else {
                ws0 = sw_sc[wn * 32 + 0  + d_col][kb];
                ws1 = sw_sc[wn * 32 + 16 + d_col][kb];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float as0 = sa_sc[wm * 32 + 0  + d_r0 + i][kb];
                const float as1 = sa_sc[wm * 32 + 16 + d_r0 + i][kb];
                acc[0][0][i] = fmaf(d00[i], as0 * ws0, acc[0][0][i]);
                acc[0][1][i] = fmaf(d01[i], as0 * ws1, acc[0][1][i]);
                acc[1][0][i] = fmaf(d10[i], as1 * ws0, acc[1][0][i]);
                acc[1][1][i] = fmaf(d11[i], as1 * ws1, acc[1][1][i]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }

        if (sb + 1 < n_sub64) {
            __syncthreads();
            store_stage(pa, pas, pw0, pws0, pw1, pws1);
            __syncthreads();
        }
    }

    if constexpr (Swiglu) {
        const int64_t oc = n0 + wn * 16 + d_col;
        if (oc < out_cols) {
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = eval_mxfp8_swiglu(acc[mi][0][i], acc[mi][1][i], p.gelu, p.gate_softcap, p.up_softcap);
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    } else {
        const int64_t oc0 = n0 + wn * 32 + d_col;
        const int64_t oc1 = n0 + wn * 32 + 16 + d_col;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int lr = wm * 32 + mi * 16 + d_r0 + i;
                if (lr >= tile_rows) continue;
                const int32_t row = row_base + lr;
                const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                if (oc0 < out_cols) {
                    const float v0 = acc[mi][0][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc0] = basalt::kernels::f16_from_f32(v0);
                    else p.dst[dr * p.ld_dst + oc0] = v0;
                }
                if (oc1 < out_cols) {
                    const float v1 = acc[mi][1][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc1] = basalt::kernels::f16_from_f32(v1);
                    else p.dst[dr * p.ld_dst + oc1] = v1;
                }
            }
        }
    }
}


// Native gfx12 BM=128 FP8 WMMA MoE MXFP8 kernel:
// - 256 threads = 8 warps (4x2 over M x N: 32 tokens/warp, 32 SwiGLU ch or 64 Down ch per warp)
// - BM=128 tokens (1 full plan_blocks block -> halves expert weight VRAM reads vs BM=64!), BN_W=128, BK=64
// - Single-buffered LDS (19,968 B <= 32 KiB -> 2 WGs/CU) with register prefetch overlapped with WMMA
// - Processes 2 N-tiles at a time (d00/d01/d10/d11 = 32 VGPRs) to keep VGPR pressure low
template <bool Swiglu>
__global__ __launch_bounds__(256, 2) void moe_mxfp8_run_wmma_gfx12_128_kernel(Product p) {
    const int64_t blk_id = (int64_t) blockIdx.y;
    const int64_t total_blks = p.blk_off[p.n];
    if (blk_id >= total_blks) return;

    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk_id) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int32_t local_blk = (int32_t)(blk_id - p.blk_off[e]);
    const int32_t row_base = r0 + local_blk * 128;
    const int32_t tile_rows = min(128, r1 - row_base);
    if (tile_rows <= 0) return;

    const int64_t out_cols = Swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t n0 = (int64_t) blockIdx.x * (Swiglu ? 64 : 128);
    const uintptr_t blob_u = p.blobs ? (uintptr_t) p.blobs[e] : (uintptr_t)(p.base + (size_t) e * p.stride);
    MXGBytePtr w = reinterpret_cast<MXGBytePtr>(blob_u + p.w_off);
    const int64_t row_bytes = (p.w_cols / 128) * 132;
    const int64_t n_sub64 = p.w_cols / 64;
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;

    alignas(16) __shared__ uint8_t sa[128][68];
    alignas(16) __shared__ uint8_t sw[128][68];
    alignas(16) __shared__ float   sa_sc[128][2];
    alignas(16) __shared__ float   sw_sc[128][2];
    alignas(16) __shared__ int32_t s_arow[128];

    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;  // 0..3 (32 tokens/warp)
    const int wn   = warp & 1;   // 0..1 (32 SwiGLU ch or 64 Down ch per warp)
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;

    if (tid < 128) {
        s_arow[tid] = (tid < tile_rows)
                          ? (p.ids ? p.ids[row_base + tid] : (row_base + tid))
                          : -1;
    }
    __syncthreads();

    const int a_lr0 = tid >> 2;        // 0..63
    const int a_lr1 = 64 + a_lr0;      // 64..127
    const int q4    = tid & 3;         // 0..3
    const int sb_th = q4 >> 1;         // 0..1
    const int32_t arow0 = s_arow[a_lr0];
    const int32_t arow1 = s_arow[a_lr1];

    int64_t w_row0, w_row1;
    bool w_ok0, w_ok1;
    if constexpr (Swiglu) {
        const int64_t ch = n0 + a_lr0;
        w_ok0  = ch < out_cols;
        w_row0 = ch;
        w_ok1  = w_ok0;
        w_row1 = out_cols + ch;
    } else {
        w_row0 = n0 + a_lr0;
        w_ok0  = w_row0 < out_cols;
        w_row1 = n0 + 64 + a_lr0;
        w_ok1  = w_row1 < out_cols;
    }
    MXGBytePtr wp0 = w_ok0 ? (w + w_row0 * row_bytes) : nullptr;
    MXGBytePtr wp1 = w_ok1 ? (w + w_row1 * row_bytes) : nullptr;

    auto prefetch_step = [&](int64_t sb, uint4& pa0, float& pas0, uint4& pa1, float& pas1,
                             uint4& pw0, float& pws0, uint4& pw1, float& pws1) {
        if (arow0 >= 0) {
            pa0 = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow0 * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas0 = ue8m0_to_f32(a_scales[(int64_t) arow0 * nb + sb * 2 + sb_th]);
        } else {
            pa0 = make_uint4(0u, 0u, 0u, 0u);
            pas0 = 0.0f;
        }
        if (arow1 >= 0) {
            pa1 = *reinterpret_cast<const uint4*>(a_codes + (int64_t) arow1 * p.w_cols + sb * 64 + q4 * 16);
            if ((q4 & 1) == 0) pas1 = ue8m0_to_f32(a_scales[(int64_t) arow1 * nb + sb * 2 + sb_th]);
        } else {
            pa1 = make_uint4(0u, 0u, 0u, 0u);
            pas1 = 0.0f;
        }
        const int64_t blk_off = (sb >> 1) * 132;
        const int64_t half_k  = sb & 1;
        const int64_t q_off   = blk_off + 4 + half_k * 64 + q4 * 16;
        const int64_t s_off   = blk_off + half_k * 2 + sb_th;
        if (wp0) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp0 + q_off);
            pw0 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws0 = ue8m0_to_f32(wp0[s_off]);
        } else {
            pw0 = make_uint4(0u, 0u, 0u, 0u);
            pws0 = 0.0f;
        }
        if (wp1) {
            MXGU32Ptr qp = reinterpret_cast<MXGU32Ptr>(wp1 + q_off);
            pw1 = make_uint4(qp[0], qp[1], qp[2], qp[3]);
            if ((q4 & 1) == 0) pws1 = ue8m0_to_f32(wp1[s_off]);
        } else {
            pw1 = make_uint4(0u, 0u, 0u, 0u);
            pws1 = 0.0f;
        }
    };

    auto store_tile = [&](const uint4& pa0, float pas0, const uint4& pa1, float pas1,
                          const uint4& pw0, float pws0, const uint4& pw1, float pws1) {
        *reinterpret_cast<uint4*>(&sa[a_lr0][q4 * 16]) = pa0;
        *reinterpret_cast<uint4*>(&sa[a_lr1][q4 * 16]) = pa1;
        *reinterpret_cast<uint4*>(&sw[a_lr0][q4 * 16]) = pw0;
        *reinterpret_cast<uint4*>(&sw[a_lr1][q4 * 16]) = pw1;
        if ((q4 & 1) == 0) {
            sa_sc[a_lr0][sb_th] = pas0;
            sa_sc[a_lr1][sb_th] = pas1;
            sw_sc[a_lr0][sb_th] = pws0;
            sw_sc[a_lr1][sb_th] = pws1;
        }
    };

    float acc[2][4][8];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[mi][ni][i] = 0.0f;

    uint4 pa0, pa1, pw0, pw1;
    float pas0 = 0.0f, pas1 = 0.0f, pws0 = 0.0f, pws1 = 0.0f;
    if (n_sub64 > 0) prefetch_step(0, pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);

    for (int64_t sb = 0; sb < n_sub64; ++sb) {
        store_tile(pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);
        __syncthreads();
        if (sb + 1 < n_sub64) {
            prefetch_step(sb + 1, pa0, pas0, pa1, pas1, pw0, pws0, pw1, pws1);
        }

#pragma unroll 1
        for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                v8f32 d00 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d01 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d10 = {0, 0, 0, 0, 0, 0, 0, 0};
                v8f32 d11 = {0, 0, 0, 0, 0, 0, 0, 0};
                const int wr0 = Swiglu ? (     wn * 32 + np * 16) : (wn * 64 + np * 32 + 0);
                const int wr1 = Swiglu ? (64 + wn * 32 + np * 16) : (wn * 64 + np * 32 + 16);
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int ks = kb * 32 + kh * 16;
                    const v2i32_mx a0 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 0  + l_row][ks + l_hk]);
                    const v2i32_mx a1 = *reinterpret_cast<const v2i32_mx*>(&sa[wm * 32 + 16 + l_row][ks + l_hk]);
                    const v2i32_mx b0 = *reinterpret_cast<const v2i32_mx*>(&sw[wr0 + l_row][ks + l_hk]);
                    const v2i32_mx b1 = *reinterpret_cast<const v2i32_mx*>(&sw[wr1 + l_row][ks + l_hk]);
                    d00 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b0, d00);
                    d01 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, b1, d01);
                    d10 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b0, d10);
                    d11 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, b1, d11);
                }
                const float ws0 = sw_sc[wr0 + d_col][kb];
                const float ws1 = sw_sc[wr1 + d_col][kb];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float as0 = sa_sc[wm * 32 + 0  + d_r0 + i][kb];
                    const float as1 = sa_sc[wm * 32 + 16 + d_r0 + i][kb];
                    acc[0][np * 2 + 0][i] = fmaf(d00[i], as0 * ws0, acc[0][np * 2 + 0][i]);
                    acc[0][np * 2 + 1][i] = fmaf(d01[i], as0 * ws1, acc[0][np * 2 + 1][i]);
                    acc[1][np * 2 + 0][i] = fmaf(d10[i], as1 * ws0, acc[1][np * 2 + 0][i]);
                    acc[1][np * 2 + 1][i] = fmaf(d11[i], as1 * ws1, acc[1][np * 2 + 1][i]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (sb + 1 < n_sub64) __syncthreads();
    }

    if constexpr (Swiglu) {
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const int64_t oc = n0 + wn * 32 + np * 16 + d_col;
            if (oc >= out_cols) continue;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = eval_mxfp8_swiglu(acc[mi][np * 2 + 0][i], acc[mi][np * 2 + 1][i], p.gelu, p.gate_softcap, p.up_softcap);
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    } else {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
            const int64_t oc = n0 + wn * 64 + nj * 16 + d_col;
            if (oc >= out_cols) continue;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int lr = wm * 32 + mi * 16 + d_r0 + i;
                    if (lr >= tile_rows) continue;
                    const int32_t row = row_base + lr;
                    const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[row] : (int64_t) row;
                    const float v = acc[mi][nj][i];
                    if (p.dst_f16) p.dst_f16[dr * p.ld_dst + oc] = basalt::kernels::f16_from_f32(v);
                    else p.dst[dr * p.ld_dst + oc] = v;
                }
            }
        }
    }
}

// Native gfx12 FP8 WMMA kernel for the plain product of MXFP4 weights (W4A8) and for the squared-ReLU MXFP8 epilogue of
// MXFP4 and MXFP8 weights:
// - 128 threads = 4 warps, each 32 tokens x 32 weight rows; BM=32 tokens (3 or 4 tiles a block), BN=128, BK=64
// - every FP4 (E2M1) value is an exact E4M3 value, so the codes are widened while loading and the block scales are
//   applied to each 32-value partial sum, as the scalar kernel does
struct __attribute__((packed)) MXGPacked4 { uint32_t v[4]; };   // 16 bytes at any address
using MXGPacked4Ptr = const MXGPacked4 __attribute__((address_space(1)))*;
using detail::kGfx12Cols;
using detail::kGfx12Depth;
using detail::kGfx12Rows;

__device__ __forceinline__ uint32_t e2m1x4_to_e4m3x4(uint32_t q) {   // one code in the low nibble of each byte
    return __builtin_amdgcn_perm(0x4C484440u, 0x3C383000u, q & 0x07070707u) | ((q & 0x08080808u) << 4);
}

template <bool W4, bool Relu2>
__global__ __launch_bounds__(128) void moe_mx_run_wmma_gfx12_kernel(Product p) {
    constexpr int kBlock = W4 ? kBlockTokensW4 : kBlockTokens, kTiles = kBlock / kGfx12Rows;
    const int blk = (int) blockIdx.y / kTiles;
    if (blk >= p.blk_off[p.n]) return;
    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t row_base = p.bounds[e] + (blk - p.blk_off[e]) * kBlock + ((int) blockIdx.y % kTiles) * kGfx12Rows;
    const int32_t tile_rows = min(kGfx12Rows, p.bounds[e + 1] - row_base);
    if (tile_rows <= 0) return;

    alignas(16) __shared__ uint8_t sa[32][80];
    alignas(16) __shared__ uint8_t sw[128][80];
    __shared__ float sa_sc[32][2];
    __shared__ float sw_sc[128][2];

    const int tid = (int) threadIdx.x, wn = tid >> 5, lane = tid & 31;
    const int l_row = lane & 15, l_hk = (lane >> 4) * 8, d_r0 = (lane >> 4) * 8;
    const int64_t col0 = (int64_t) blockIdx.x * kGfx12Cols;
    const int64_t groups = p.w_cols / 32, steps = p.w_cols / kGfx12Depth;
    const uintptr_t blob = p.blobs ? (uintptr_t) p.blobs[e] : (uintptr_t) (p.base + (size_t) e * p.stride);
    MXGBytePtr w = reinterpret_cast<MXGBytePtr>(blob + p.w_off) + (col0 + tid) * (W4 ? groups * 17 : groups / 4 * 132);
    const int a_lr = tid >> 2, q4 = tid & 3;
    const bool a_ok = a_lr < tile_rows;
    const int64_t arow = a_ok ? (p.ids ? (int64_t) p.ids[row_base + a_lr] : (int64_t) (row_base + a_lr)) : 0;
    const auto* act = static_cast<const uint8_t*>(p.act);
    const uint8_t* ac = act + arow * p.w_cols;
    const uint8_t* as = act + scale_off(p.act_rows, p.w_cols) + arow * groups;

    uint4 pa, pw[W4 ? 2 : 4];
    float pas, pws[2];
    const auto fetch = [&](int64_t s) {
        pa = a_ok ? *reinterpret_cast<const uint4*>(ac + s * 64 + q4 * 16) : make_uint4(0u, 0u, 0u, 0u);
        pas = a_ok && (q4 & 1) == 0 ? ue8m0_to_f32(as[s * 2 + (q4 >> 1)]) : 0.0f;
        const auto load16 = [](MXGBytePtr at) {
            const auto* q = reinterpret_cast<MXGPacked4Ptr>(at);
            return make_uint4(q->v[0], q->v[1], q->v[2], q->v[3]);
        };
        if constexpr (W4) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                MXGBytePtr g = w + (s * 2 + k) * 17;
                pw[k] = load16(g + 1);
                pws[k] = ue8m0_to_f32(g[0]);
            }
        } else {
            MXGBytePtr g = w + (s >> 1) * 132;
#pragma unroll
            for (int j = 0; j < 4; ++j) pw[j] = load16(g + 4 + (s & 1) * 64 + j * 16);
            pws[0] = ue8m0_to_f32(g[(s & 1) * 2]);
            pws[1] = ue8m0_to_f32(g[(s & 1) * 2 + 1]);
        }
    };
    const auto store = [&] {
        *reinterpret_cast<uint4*>(&sa[a_lr][q4 * 16]) = pa;
        if ((q4 & 1) == 0) sa_sc[a_lr][q4 >> 1] = pas;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            sw_sc[tid][k] = pws[k];
            if constexpr (!W4) {
                *reinterpret_cast<uint4*>(&sw[tid][k * 32]) = pw[k * 2];
                *reinterpret_cast<uint4*>(&sw[tid][k * 32 + 16]) = pw[k * 2 + 1];
                continue;
            }
            // the low nibbles are values 0..15 of the group, the high ones 16..31
            const uint4 q = pw[k];
            *reinterpret_cast<uint4*>(&sw[tid][k * 32]) = make_uint4(e2m1x4_to_e4m3x4(q.x), e2m1x4_to_e4m3x4(q.y),
                                                                     e2m1x4_to_e4m3x4(q.z), e2m1x4_to_e4m3x4(q.w));
            *reinterpret_cast<uint4*>(&sw[tid][k * 32 + 16]) =
                make_uint4(e2m1x4_to_e4m3x4(q.x >> 4), e2m1x4_to_e4m3x4(q.y >> 4), e2m1x4_to_e4m3x4(q.z >> 4),
                           e2m1x4_to_e4m3x4(q.w >> 4));
        }
    };

    float acc[2][2][8] = {};
    fetch(0);
    store();
    __syncthreads();
    for (int64_t s = 0; s < steps; ++s) {
        if (s + 1 < steps) fetch(s + 1);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            v8f32 d[2][2] = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ks = k * 32 + h * 16 + l_hk;
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int n = 0; n < 2; ++n)
                        d[m][n] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                            *reinterpret_cast<const v2i32_mx*>(&sa[m * 16 + l_row][ks]),
                            *reinterpret_cast<const v2i32_mx*>(&sw[wn * 32 + n * 16 + l_row][ks]), d[m][n]);
            }
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                const float ws = sw_sc[wn * 32 + n * 16 + l_row][k];
#pragma unroll
                for (int m = 0; m < 2; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        acc[m][n][i] = fmaf(d[m][n][i], ws * sa_sc[m * 16 + d_r0 + i][k], acc[m][n][i]);
            }
        }
        if (s + 1 < steps) {
            __syncthreads();
            store();
            __syncthreads();
        }
    }

    const int64_t oc = col0 + wn * 32 + l_row;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int lr = m * 16 + d_r0 + i;
            const int64_t dr = lr < tile_rows ? (p.dst_ids ? (int64_t) p.dst_ids[row_base + lr] : (int64_t) (row_base + lr)) : -1;
            if constexpr (Relu2) {
                float h[2];
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const float v = fmaxf(p.relu2_cap * tanhf(acc[m][n][i] / p.relu2_cap), 0.0f);
                    h[n] = v * v;
                }
                // the 16 lanes of this half and their two columns are one 32-value MXFP8 group
                float amax = fmaxf(h[0], h[1]);
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
                if (dr < 0) continue;
                const uint8_t sc = f32_to_ue8m0(amax);
                const float inv = amax > 0.0f ? 1.0f / ue8m0_to_f32(sc) : 0.0f;
                auto* codes = static_cast<uint8_t*>(p.relu2_act);
                codes[dr * p.w_rows + oc] = f32_to_e4m3(h[0] * inv);
                codes[dr * p.w_rows + oc + 16] = f32_to_e4m3(h[1] * inv);
                if (l_row == 0) codes[scale_off(p.relu2_rows, p.w_rows) + dr * (p.w_rows / 32) + (oc >> 5)] = sc;
            } else if (dr >= 0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) p.dst[dr * p.ld_dst + oc + n * 16] = acc[m][n][i];
            }
        }
    }
}

struct __attribute__((packed)) PackedU32 {   // the codes of a 17-byte block start at any byte
    uint32_t u;
};

__device__ __forceinline__ uint32_t e2m1x4_to_f16hi(uint32_t nib) {   // four codes as the high bytes of their FP16 values
    return __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, nib & 0x07070707u) | ((nib & 0x08080808u) << 4);
}

#if defined(__HIP_DEVICE_COMPILE__)
__device__ __forceinline__ void r_load16(uint4& d, const uint8_t __attribute__((address_space(1)))* s) {
    const auto* q = reinterpret_cast<const uint32_t __attribute__((address_space(1)))*>(s);
    d = make_uint4(q[0], q[1], q[2], q[3]);
}
#endif

// gfx11 128 x 128 tile in FP16. Codes and scales become FP16 with bit operations and one packed multiply per pair
// (weights scaled by 2^8, sums by 2^-8 so the smallest codes stay exact). AF: FP16 rows [act_rows][w_cols] in act.
// R2: tanh as a rational function, scale and codes with bit operations. ALL: one matrix over consecutive rows.
template <bool W4, bool R2, bool AF, bool ALL>
__global__ __launch_bounds__(256, 2) void moe_mxfp8_run_tile16_kernel(Product p) {
    (void) p;
}
__global__ void rows_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
#pragma unroll
    for (int k = 0; k < 4; ++k)   // four values a thread
        if (const int64_t j = i + (int64_t) gridDim.x * 256 * k; j < n) y[j] = basalt::kernels::f16_from_f32(fminf(fmaxf(x[j], -65504.0f), 65504.0f));
}

bool is_gfx11_device() {
    static const bool v = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strncmp(prop.gcnArchName, "gfx11", 5) == 0;
    }();
    return v;
}

bool is_gfx12_device() {
    static const bool v = []() {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return false;
        return std::strstr(prop.gcnArchName, "gfx12") != nullptr;
    }();
    return v;
}


enum class WmmaTarget { none, gfx1101, gfx120x };

WmmaTarget current_wmma_target() {
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) return WmmaTarget::none;
    // The active device can change with peer work; cache only a successful query for this thread's last device.
    thread_local int last_device = -1;
    thread_local WmmaTarget target = WmmaTarget::none;
    if (device != last_device) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device) != cudaSuccess) return WmmaTarget::none;
        target = prop.warpSize != 32                        ? WmmaTarget::none
                 : detail::is_gfx1101_arch(prop.gcnArchName) ? WmmaTarget::gfx1101
                 : detail::is_gfx120x_arch(prop.gcnArchName) ? WmmaTarget::gfx120x
                                                             : WmmaTarget::none;
        last_device = device;
    }
    return target;
}

template <bool W4, bool Relu2>
void launch_gfx12(const Product& p, void* stream) {
    const int tiles = (W4 ? kBlockTokensW4 : kBlockTokens) / kGfx12Rows;
    const dim3 grid((unsigned)(p.w_rows / kGfx12Cols), (unsigned)(p.blocks * tiles));
    moe_mx_run_wmma_gfx12_kernel<W4, Relu2><<<grid, 128, 0, (cudaStream_t) stream>>>(p);
}

__global__ void moe_mxfp8_run_kernel(Product p) {
    const int64_t blk = blockIdx.y;
    const int64_t total_blks = p.blk_off[p.n];
    if (blk >= total_blks) return;
    // Binary search expert e with blk_off[e] <= blk < blk_off[e + 1].
    int lo = 0, hi = p.n - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (p.blk_off[mid] <= blk) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int32_t r0 = p.bounds[e], r1 = p.bounds[e + 1];
    const int64_t bt = p.w_mxfp4 ? kBlockTokensW4 : kBlockTokens;
    const int64_t local_blk = blk - p.blk_off[e];
    const int64_t row_base = r0 + local_blk * bt;
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    const int64_t o = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = threadIdx.x & 31;
    if (!p.relu2_act && o >= out_cols) return;

    const uint8_t* blob = p.blobs ? reinterpret_cast<const uint8_t*>(p.blobs[e]) : (p.base + (size_t) e * p.stride);
    const uint8_t* w = blob + p.w_off;
    const int64_t row_bytes = p.w_mxfp4 ? ((p.w_cols / 32) * 17) : ((p.w_cols / 128) * 132);
    const auto* a_codes = static_cast<const uint8_t*>(p.act);
    const auto* a_scales = a_codes + scale_off(p.act_rows, p.w_cols);
    const int64_t nb = p.w_cols / 32;
    auto* mx_codes = static_cast<uint8_t*>(p.relu2_act);
    auto* mx_scales = mx_codes ? (mx_codes + scale_off(p.relu2_rows, p.w_rows)) : nullptr;
    const int64_t mx_nb = p.w_rows / 32;

    for (int64_t r = row_base; r < row_base + bt && r < r1; ++r) {
        const int64_t ar = p.ids ? (int64_t) p.ids[r] : r;
        const uint8_t* ac = a_codes + ar * p.w_cols;
        const uint8_t* as = a_scales + ar * nb;
        float out_val = 0.0f;
        if (o < out_cols) {
            if (p.w_mxfp4) {
                out_val = dot_mxfp4_row(w + o * row_bytes, ac, as, p.w_cols);
            } else if (p.swiglu) {
                const float g = dot_mxfp8_row(w + o * row_bytes, ac, as, p.w_cols);
                const float u = dot_mxfp8_row(w + (o + out_cols) * row_bytes, ac, as, p.w_cols);
                if (p.gelu) out_val = gelu_tanh(g) * u;
                else if (p.gate_softcap > 0.0f || p.up_softcap > 0.0f) {
                    const float gc = p.gate_softcap > 0.0f ? p.gate_softcap * tanhf(g / p.gate_softcap) : g;
                    const float uc = p.up_softcap > 0.0f ? p.up_softcap * tanhf(u / p.up_softcap) : u;
                    out_val = (gc / (1.0f + expf(-g))) * uc;
                } else {
                    out_val = (g / (1.0f + expf(-g))) * u;
                }
            } else {
                out_val = dot_mxfp8_row(w + o * row_bytes, ac, as, p.w_cols);
            }
        }
        const int64_t dr = p.dst_ids ? (int64_t) p.dst_ids[r] : r;
        if (p.relu2_act) {
            const float cap = p.relu2_cap;
            const float v = (o < out_cols) ? fmaxf(cap * tanhf(out_val / cap), 0.0f) : 0.0f;
            const float h = v * v;
            float amax = fabsf(h);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            if (o < out_cols) {
                const uint8_t sc = f32_to_ue8m0(amax);
                const float s = ue8m0_to_f32(sc);
                const float inv = (amax > 0.0f) ? (1.0f / s) : 0.0f;
                mx_codes[dr * p.w_rows + o] = f32_to_e4m3(h * inv);
                if (lane == 0) mx_scales[dr * mx_nb + (o >> 5)] = sc;
            }
        } else {
            if (p.dst_f16) p.dst_f16[dr * p.ld_dst + o] = basalt::kernels::f16_from_f32(out_val);
            else p.dst[dr * p.ld_dst + o] = out_val;
        }
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (((size_t) rows * (size_t)(cols / 32) + 15) & ~size_t(15));
}
void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_kernel<kBlockTokens><<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
}
void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_kernel<kBlockTokensW4><<<1, 1, 0, (cudaStream_t) stream>>>(bounds, n, blk_off);
}
void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) rows);
    quantize_mxfp8_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, c, s);
}
void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) rows);
    quantize_mxfp8_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, cols, ld, c, s);
}
void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    auto* c = static_cast<uint8_t*>(act);
    auto* s = c + scale_off(act_rows, cols);
    dim3 grid((unsigned)((cols / 32 + 7) / 8), (unsigned) max_rows);
    quantize_range_mxfp8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, cols, ld, c, s, first, end);
}
void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    write_table_kernel<<<1, (unsigned) t.n, 0, (cudaStream_t) stream>>>(t, dst);
}
bool detail::try_run_w4_wmma(const Product& p, void* stream) {
    if (!p.prefer_w4_wmma || !p.w_mxfp4) return false;
    const WmmaTarget target = current_wmma_target();
    if (target == WmmaTarget::gfx120x && w4_wmma_eligible(p, kW4Gfx12)) {
        if (p.relu2_act) launch_gfx12<true, true>(p, stream);
        else launch_gfx12<true, false>(p, stream);
        return true;
    }
    return false;
}
bool detail::try_run_relu2_mx8_wmma(const Product& p, void* stream) {
    if (!relu2_mx8_wmma_eligible(p) || current_wmma_target() != WmmaTarget::gfx120x) return false;
    launch_gfx12<false, true>(p, stream);
    return true;
}
void detail::run_scalar(const Product& p, void* stream) {
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    dim3 grid((unsigned)((out_cols + 255) / 256), (unsigned) p.blocks);
    moe_mxfp8_run_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(p);
}
void run(const Product& p, void* stream) {
    if (p.n <= 0 || p.blocks <= 0) return;
    const bool tile16 = p.f16 && is_gfx11_device() && !p.swiglu &&
                        (p.w_cols & 63) == 0 && (p.w_rows & 127) == 0;
    if (tile16) {
        const dim3 grid((unsigned) (p.w_rows / 128), (unsigned) p.blocks);
        const auto go = [&](auto kernel) { kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(p); };
        const bool af = p.act_f16;
        const bool all = p.n == 1 && !p.ids && !p.dst_ids;
        if (p.w_mxfp4 && p.relu2_act && af) return go(moe_mxfp8_run_tile16_kernel<true, true, true, false>);
        if (p.w_mxfp4 && !p.relu2_act && !af) return go(moe_mxfp8_run_tile16_kernel<true, false, false, false>);
        if (!p.w_mxfp4 && all && p.relu2_act && af) return go(moe_mxfp8_run_tile16_kernel<false, true, true, true>);
        if (!p.w_mxfp4 && all && !p.relu2_act && !p.dst_f16)
            return af ? go(moe_mxfp8_run_tile16_kernel<false, false, true, true>)
                      : go(moe_mxfp8_run_tile16_kernel<false, false, false, true>);
    }
    if (p.act_f16) {
        basalt::log::error("basalt", "prefill mxfp8: no FP16 input for this product");
        std::exit(1);
    }
    if (p.w_mxfp4 || p.relu2_act != nullptr) {
        if (!detail::try_run_w4_wmma(p, stream) && !detail::try_run_relu2_mx8_wmma(p, stream))
            detail::run_scalar(p, stream);
        return;
    }
    const int64_t out_cols = p.swiglu ? (p.w_rows / 2) : p.w_rows;
    if (is_gfx12_device() && (p.w_cols & 127) == 0) {
        if (p.blocks > p.n) {
            if (p.swiglu) {
                dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned) p.blocks);
                moe_mxfp8_run_wmma_gfx12_128_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            } else {
                dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned) p.blocks);
                moe_mxfp8_run_wmma_gfx12_128_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            }
        } else {
            if (p.swiglu) {
                dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned)(p.blocks * 2));
                moe_mxfp8_run_wmma_gfx12_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            } else {
                dim3 grid((unsigned)((out_cols + 127) / 128), (unsigned)(p.blocks * 2));
                moe_mxfp8_run_wmma_gfx12_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(p);
            }
        }
        return;
    }
    if (p.swiglu) {
        dim3 grid((unsigned)((out_cols + 31) / 32), (unsigned)(p.blocks * 2));
        moe_mxfp8_run_wmma_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(p);
    } else {
        dim3 grid((unsigned)((out_cols + 63) / 64), (unsigned)(p.blocks * 2));
        moe_mxfp8_run_wmma_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(p);
    }
}

bool tile16_here() {
    static const bool on = [] {
        const char* e = std::getenv("BASALT_MISTRAL5_FP16_PREFILL");
        return is_gfx11_device() && !(e && e[0] == '0');
    }();
    return on;
}

void rows_f16(const float* x, int64_t n, void* act, void* stream) {
    if (n <= 0) return;
    rows_f16_kernel<<<(unsigned) ((n + 1023) / 1024), 256, 0, (cudaStream_t) stream>>>(x, static_cast<uint16_t*>(act), n);
}

}  // namespace basalt::prefill::mxfp8
