// src/prefill/fp4_dense.cu - see include/basalt/prefill/fp4_dense.hpp.
// The tile structure follows Infernix's nvfp4_a4_tma_kernel (src/ops/linear/nvfp4/nvfp4_a4_tma.cuh, nvfp4_schedule.cuh,
// src/ops/common/mbarrier.cuh, mma.cuh): TMA loads into a mbarrier full/empty pipeline, a producer warpgroup beside
// eight consumer warps (setmaxnreg), the block-scaled m16n8k64 MMA, 128 weight rows x 256 tokens x K 128 per stage,
// token tiles walking fastest so the CTAs that run together share a weight tile.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
//
// BF16 outputs (SwiGLU's H, the down product's residual add) leave through shared memory: once the K loop is over, the
// code stages' memory is the block's output tile, slabs of 64 rows x 256 tokens in the 128-byte swizzle (the eight
// tokens a warp instruction touches fall in different banks).  An Add's residual slabs come in by TMA (their lines
// asked for a few stages before the K loop ends), the consumers write their rounded values into the tile and TMA
// stores write it out, so no thread waits on a load or a store of its own; the tile's token scales are copied into
// shared memory at the block's start for the same reason.  FP32 outputs go straight from the accumulators.
#include "basalt/prefill/fp4_dense.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/silu.cuh"

#include <cmath>
#include <cstdlib>
#include <type_traits>

namespace basalt::prefill::fp4_dense {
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
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__host__ __device__ __forceinline__ size_t act_scale_off(int64_t rows, int64_t cols) {
    return ((size_t) rows * (size_t) cols / 2 + 15) & ~size_t(15);
}
__host__ __device__ __forceinline__ int64_t act_scale_idx(int64_t t, int64_t g, int64_t cols) {
    return ((t / 256) * (cols / 256) + g / 16) * 4096 + (t & 255) * 16 + (g & 15);
}

template <class T, bool UseRms, bool HasRowmax, bool StaticScale = false>
__global__ void fp4_quantize_kernel(const T* __restrict__ x, const float* __restrict__ w, float eps,
                                    const float* __restrict__ rowmax, int64_t rows, int64_t cols, int64_t ld,
                                    uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                    float* __restrict__ gs, T* __restrict__ xn) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const T* xr = x + r * ld;

    float inv_rms = 1.0f;
    if constexpr (UseRms) {
        float ss = 0.0f;
        for (int64_t c = tid; c < cols; c += blockDim.x) {
            float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            ss = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
            ss = warp_sum(ss);
            if (lane == 0) sm[0] = rsqrtf(ss / (float) cols + eps);
        }
        __syncthreads();
        inv_rms = sm[0];
    }

    float gscale = 0.0f;
    if constexpr (StaticScale) {
        gscale = *rowmax;
    } else {
        float rmax = 0.0f;
        if constexpr (HasRowmax) {
            rmax = rowmax[r];
        } else {
            for (int64_t c = tid; c < cols; c += blockDim.x) {
                float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
                if constexpr (UseRms) {
                    v = v * inv_rms * w[c];
                    if (xn) {
                        if constexpr (std::is_same_v<T, float>) xn[r * cols + c] = v;
                        else xn[r * cols + c] = basalt::kernels::bf16_from_f32(v);
                    }
                }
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
            rmax = sm[0];
        }
        gscale = rmax / (6.0f * 448.0f);
    }
    if (tid == 0) gs[r] = gscale;
    const float inv_6g = (gscale > 0.0f) ? 1.0f / (6.0f * gscale) : 0.0f;

    const int64_t ng = cols / 16;
    for (int64_t g = tid; g < ng; g += blockDim.x) {
        float vals[16];
        float gmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int64_t c = g * 16 + j;
            float v = std::is_same_v<T, float> ? (float) xr[c] : basalt::kernels::f32_from_bf16((uint16_t) xr[c]);
            if constexpr (UseRms) v = v * inv_rms * w[c];
            vals[j] = v;
            gmax = fmaxf(gmax, fabsf(v));
        }
        const uint8_t sb = f32_to_ue4m3(gmax * inv_6g);
        scales[act_scale_idx(r, g, cols)] = sb;
        const float s = ue4m3_to_f32(sb) * gscale;
        const float inv_s = (s > 0.0f) ? 1.0f / s : 0.0f;
        uint8_t* dst_c = codes + r * (cols / 2) + g * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[2 * j] * inv_s);
            uint8_t hi = f32_to_e2m1(vals[2 * j + 1] * inv_s);
            dst_c[j] = (uint8_t)((hi << 4) | lo);
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)
#define FP4_WMMA_GFX12 1
using fp4_frag = _Float16 __attribute__((ext_vector_type(8)));
#else
using fp4_frag = _Float16 __attribute__((ext_vector_type(16)));
#endif
using fp4_v8f32 = float __attribute__((ext_vector_type(8)));
using fp4_f16x2 = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ fp4_frag load_wmma_frag(const _Float16* row_ptr, int lane) {
    fp4_frag v;
    __builtin_memcpy(&v, row_ptr + (lane >> 4) * 8, 16);
    return v;
}

__device__ __forceinline__ void wmma_f16_16x16x16(fp4_v8f32& acc, fp4_frag va, fp4_frag vb) {
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(va, vb, acc);
}

__device__ __forceinline__ int wmma_m_row(int i, int lane) {
    return (lane >> 4) * 8 + i;
}

__device__ __forceinline__ fp4_f16x2 e2m1_pair_f16x2(uint32_t b) {
    // v_perm_b32 maps both 3-bit E2M1 magnitudes directly to FP16 high bytes (low bytes = 0x00 via sel=0x0C).
    const uint32_t sel = 0x000C000Cu | ((b & 0x07u) << 8) | ((b & 0x70u) << 20);
    const uint32_t pk = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, sel)
                      | ((b & 0x08u) << 12) | ((b & 0x80u) << 24);
    fp4_f16x2 res;
    __builtin_memcpy(&res, &pk, 4);
    return res;
}

__device__ __forceinline__ fp4_f16x2 ue4m3_to_f16x2_2m8(uint32_t s) {
    // Bit-exact 2-op unsigned E4M3 (0..0x7F, bias 7) -> 2^-8 * packed FP16x2 (bias 15).
    // Both normal and subnormal UE4M3 map identically; every E2M1 * (2^-8 * UE4M3) product
    // stays exact in IEEE FP16 (min nonzero 2^-18, max 10.5). Epilogue folds * 65536.0f.
    const uint32_t h  = (s & 0x7Fu) << 7;
    const uint32_t h2 = h | (h << 16);
    fp4_f16x2 res;
    __builtin_memcpy(&res, &h2, 4);
    return res;
}

__device__ __forceinline__ void unpack_fp4_16_to_f16_swz(uint64_t packed, uint8_t scale_bits, uint4* row_u4, int g_sub,
                                                         int row_id) {
    const fp4_f16x2 vs = ue4m3_to_f16x2_2m8(scale_bits);
    const uint32_t lo = static_cast<uint32_t>(packed);
    const uint32_t hi = static_cast<uint32_t>(packed >> 32);
    fp4_f16x2 out[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = i * 8;
        out[i]     = e2m1_pair_f16x2((lo >> s) & 0xFFu) * vs;
        out[4 + i] = e2m1_pair_f16x2((hi >> s) & 0xFFu) * vs;
    }
    uint4 v0, v1;
    __builtin_memcpy(&v0, out, 16);
    __builtin_memcpy(&v1, out + 4, 16);
    const int sw = row_id & 7;
    row_u4[(g_sub * 2) ^ sw]     = v0;
    row_u4[(g_sub * 2 + 1) ^ sw] = v1;
}

__device__ __forceinline__ void zero_16_f16_swz(uint4* row_u4, int g_sub, int row_id) {
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    const int sw = row_id & 7;
    row_u4[(g_sub * 2) ^ sw]     = z;
    row_u4[(g_sub * 2 + 1) ^ sw] = z;
}

__device__ __forceinline__ fp4_frag load_wmma_frag_swz(const uint4* row_u4, int ks, int row_id, int lane) {
    const int sw = row_id & 7;
    fp4_frag f;
    const uint4 v = row_u4[(ks * 2 + (lane >> 4)) ^ sw];
    __builtin_memcpy(&f, &v, 16);
    return f;
}

// Dual-arch (gfx11 / gfx12) FP16 WMMA NVFP4 GEMM:
// Every E2M1 x UE4M3 product is an exact normal FP16 value (max 2688, min nonzero 2^-10, <=5 mantissa bits).
// 256 threads (8 warps = 4x2), 128 tokens (BM) x 128 weight rows (BN), BK = 64 (4 scale groups) with register prefetch.
// LD_S = 64 (8 uint4s/row) with XOR-8 swizzle: exact 32 KiB LDS (2 blocks/CU), 100% bank-conflict-free ds_read_b128,
// 2x fewer __syncthreads(), and 4 consecutive threads/row (32B coalesced HBM loads).
template <int Mode>  // 0=f32 store, 1=f32 add, 2=bf16 store, 3=bf16 add
__global__ __launch_bounds__(256, 2) void fp4_product_hip_kernel(
    const uint8_t* __restrict__ w_codes, const uint8_t* __restrict__ w_scales, const float* __restrict__ w_scale,
    int64_t rows, int64_t K, const uint8_t* __restrict__ a_codes, const uint8_t* __restrict__ a_scales,
    const float* __restrict__ gs, int64_t tokens, void* __restrict__ dst, int64_t ld) {
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 sw[128][8];

    // Swizzle tile order in 8-wide row groups to maximize MALL/L2 reuse of A and W tiles.
    constexpr int kGroupY = 8;
    const int num_x = (int) gridDim.x;
    const int num_y = (int) gridDim.y;
    const int linear = (int) blockIdx.y * num_x + (int) blockIdx.x;
    const int group_size = kGroupY * num_x;
    const int group_id = linear / group_size;
    const int first_y = group_id * kGroupY;
    const int group_y = min(num_y - first_y, kGroupY);
    const int rem = linear - group_id * group_size;
    const int by = first_y + (rem % group_y);
    const int bx = rem / group_y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;   // wm = 0..3 (4x32=128), wn = 0..1 (2x64=128)
    const int64_t t0 = (int64_t) bx * 128;
    const int64_t r0 = (int64_t) by * 128;

    const int l_row0 = tid >> 2;          // 0..63 (4 threads per row = 32B coalesced)
    const int l_row1 = l_row0 + 64;       // 64..127
    const int l_sub  = tid & 3;           // 0..3 (scale group within BK=64)
    const int64_t gt0 = t0 + l_row0, gt1 = t0 + l_row1;
    const int64_t gr0 = r0 + l_row0, gr1 = r0 + l_row1;
    const bool vt0 = gt0 < tokens, vt1 = gt1 < tokens;
    const bool vr0 = gr0 < rows,   vr1 = gr1 < rows;
    const int64_t k_half = K >> 1;
    const int ng = (int)(K >> 4);
    const uint8_t* a_row0 = a_codes + gt0 * k_half;
    const uint8_t* a_row1 = a_codes + gt1 * k_half;
    const uint8_t* w_row0 = w_codes + gr0 * k_half;
    const uint8_t* w_row1 = w_codes + gr1 * k_half;
    const uint8_t* a_sc0 = a_scales + ((gt0 >> 8) * (K >> 8)) * 4096 + (gt0 & 255) * 16;
    const uint8_t* a_sc1 = a_scales + ((gt1 >> 8) * (K >> 8)) * 4096 + (gt1 & 255) * 16;
    const uint8_t* w_sc0 = w_scales + ((gr0 >> 7) * (K >> 6)) * 512 + (((gr0 & 31) * 4 + ((gr0 >> 5) & 3)) * 4);
    const uint8_t* w_sc1 = w_scales + ((gr1 >> 7) * (K >> 6)) * 512 + (((gr1 & 31) * 4 + ((gr1 >> 5) & 3)) * 4);

    fp4_v8f32 acc[2][4];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 4; ++tn)
            acc[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    uint64_t pa0 = 0, pa1 = 0, pw0 = 0, pw1 = 0;
    uint8_t sa0 = 0, sa1 = 0, sw0 = 0, sw1 = 0;
    auto prefetch = [&](int g0) {
        const int g = g0 + l_sub;
        if (g < ng) {
            const int64_t off = (int64_t)g * 8;
            const int a_si = (g >> 4) * 4096 + (g & 15);
            const int w_si = (g >> 2) * 512 + (g & 3);
            if (vt0) { pa0 = *reinterpret_cast<const uint64_t*>(a_row0 + off); sa0 = a_sc0[a_si]; }
            if (vt1) { pa1 = *reinterpret_cast<const uint64_t*>(a_row1 + off); sa1 = a_sc1[a_si]; }
            if (vr0) { pw0 = *reinterpret_cast<const uint64_t*>(w_row0 + off); sw0 = w_sc0[w_si]; }
            if (vr1) { pw1 = *reinterpret_cast<const uint64_t*>(w_row1 + off); sw1 = w_sc1[w_si]; }
        }
    };

    if (0 < ng) prefetch(0);
#pragma unroll 1
    for (int g0 = 0; g0 < ng; g0 += 4) {
        const bool valid_g = (g0 + l_sub) < ng;
        if (vt0 && valid_g) unpack_fp4_16_to_f16_swz(pa0, sa0, sa[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sa[l_row0], l_sub, l_row0);
        if (vt1 && valid_g) unpack_fp4_16_to_f16_swz(pa1, sa1, sa[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sa[l_row1], l_sub, l_row1);
        if (vr0 && valid_g) unpack_fp4_16_to_f16_swz(pw0, sw0, sw[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sw[l_row0], l_sub, l_row0);
        if (vr1 && valid_g) unpack_fp4_16_to_f16_swz(pw1, sw1, sw[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sw[l_row1], l_sub, l_row1);

        __syncthreads();
        if (g0 + 4 < ng) prefetch(g0 + 4);

        const int l16 = lane & 15;
        const int ma0 = wm * 32 + l16, ma1 = ma0 + 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const fp4_frag va0 = load_wmma_frag_swz(sa[ma0], ks, ma0, lane);
            const fp4_frag va1 = load_wmma_frag_swz(sa[ma1], ks, ma1, lane);
            const int wr0 = wn * 64 + l16;
            const int wr1 = wr0 + 16;
            const int wr2 = wr0 + 32;
            const int wr3 = wr0 + 48;
            fp4_frag vb0 = load_wmma_frag_swz(sw[wr0], ks, wr0, lane);
            fp4_frag vb1 = load_wmma_frag_swz(sw[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(acc[0][0], va0, vb0);
            wmma_f16_16x16x16(acc[1][0], va1, vb0);
            vb0 = load_wmma_frag_swz(sw[wr2], ks, wr2, lane);
            wmma_f16_16x16x16(acc[0][1], va0, vb1);
            wmma_f16_16x16x16(acc[1][1], va1, vb1);
            vb1 = load_wmma_frag_swz(sw[wr3], ks, wr3, lane);
            wmma_f16_16x16x16(acc[0][2], va0, vb0);
            wmma_f16_16x16x16(acc[1][2], va1, vb0);
            wmma_f16_16x16x16(acc[0][3], va0, vb1);
            wmma_f16_16x16x16(acc[1][3], va1, vb1);
        }
        if (g0 + 4 < ng) __syncthreads();
    }

    const float ws = (*w_scale) * 65536.0f;
    const int l16 = lane & 15;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = wm * 32 + tm * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + m_base + wmma_m_row(i, lane);
            if (t >= tokens) continue;
            const float scale = gs[t] * ws;
#pragma unroll
            for (int tn = 0; tn < 4; ++tn) {
                const int64_t r = r0 + wn * 64 + tn * 16 + l16;
                if (r >= rows) continue;
                const float v = acc[tm][tn][i] * scale;
                const int64_t idx = t * ld + r;
                if constexpr (Mode == 0) reinterpret_cast<float*>(dst)[idx] = v;
                else if constexpr (Mode == 1) reinterpret_cast<float*>(dst)[idx] += v;
                else if constexpr (Mode == 2) reinterpret_cast<uint16_t*>(dst)[idx] = basalt::kernels::bf16_from_f32(v);
                else {
                    auto* p = reinterpret_cast<uint16_t*>(dst) + idx;
                    *p = basalt::kernels::bf16_from_f32(basalt::kernels::f32_from_bf16(*p) + v);
                }
            }
        }
    }
}

template <bool OutF32 = false>
__global__ __launch_bounds__(256, 2) void fp4_swiglu_hip_kernel(
    const uint8_t* __restrict__ wg_c, const uint8_t* __restrict__ wg_s, const float* __restrict__ sg,
    const uint8_t* __restrict__ wu_c, const uint8_t* __restrict__ wu_s, const float* __restrict__ su,
    int64_t rows, int64_t K, const uint8_t* __restrict__ a_c, const uint8_t* __restrict__ a_s,
    const float* __restrict__ gs, int64_t tokens, void* __restrict__ dst, int64_t ld) {
    __shared__ __align__(16) uint4 sa[128][8];
    __shared__ __align__(16) uint4 swg[64][8];
    __shared__ __align__(16) uint4 swu[64][8];

    // Swizzle tile order in 8-wide row groups to maximize MALL/L2 reuse of A and W tiles.
    constexpr int kGroupY = 8;
    const int num_x = (int) gridDim.x;
    const int num_y = (int) gridDim.y;
    const int linear = (int) blockIdx.y * num_x + (int) blockIdx.x;
    const int group_size = kGroupY * num_x;
    const int group_id = linear / group_size;
    const int first_y = group_id * kGroupY;
    const int group_y = min(num_y - first_y, kGroupY);
    const int rem = linear - group_id * group_size;
    const int by = first_y + (rem % group_y);
    const int bx = rem / group_y;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;   // wm = 0..3 (4x32=128), wn = 0..1 (2x32=64)
    const int64_t t0 = (int64_t) bx * 128;
    const int64_t r0 = (int64_t) by * 64;

    const int l_row0 = tid >> 2;         // 0..63 (4 threads per row = 32B coalesced)
    const int l_row1 = l_row0 + 64;      // 64..127 for A
    const int l_sub  = tid & 3;          // 0..3 (scale group within BK=64)
    const int64_t gt0 = t0 + l_row0, gt1 = t0 + l_row1;
    const int64_t gr  = r0 + l_row0;
    const bool vt0 = gt0 < tokens, vt1 = gt1 < tokens;
    const bool vr  = gr < rows;
    const int64_t k_half = K >> 1;
    const int ng = (int)(K >> 4);
    const uint8_t* a_row0  = a_c  + gt0 * k_half;
    const uint8_t* a_row1  = a_c  + gt1 * k_half;
    const uint8_t* wg_row  = wg_c + gr  * k_half;
    const uint8_t* wu_row  = wu_c + gr  * k_half;
    const uint8_t* a_sc0   = a_s  + ((gt0 >> 8) * (K >> 8)) * 4096 + (gt0 & 255) * 16;
    const uint8_t* a_sc1   = a_s  + ((gt1 >> 8) * (K >> 8)) * 4096 + (gt1 & 255) * 16;
    const int64_t w_sc_off = ((gr >> 7) * (K >> 6)) * 512 + (((gr & 31) * 4 + ((gr >> 5) & 3)) * 4);
    const uint8_t* wg_sc   = wg_s + w_sc_off;
    const uint8_t* wu_sc   = wu_s + w_sc_off;

    fp4_v8f32 ag[2][2], au[2][2];
#pragma unroll
    for (int tm = 0; tm < 2; ++tm)
#pragma unroll
        for (int tn = 0; tn < 2; ++tn) {
            ag[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            au[tm][tn] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

    uint64_t pa0 = 0, pa1 = 0, pwg = 0, pwu = 0;
    uint8_t sa0 = 0, sa1 = 0, swg_s = 0, swu_s = 0;
    auto prefetch = [&](int g0) {
        const int g = g0 + l_sub;
        if (g < ng) {
            const int64_t off = (int64_t)g * 8;
            const int a_si = (g >> 4) * 4096 + (g & 15);
            const int w_si = (g >> 2) * 512 + (g & 3);
            if (vt0) { pa0 = *reinterpret_cast<const uint64_t*>(a_row0 + off); sa0 = a_sc0[a_si]; }
            if (vt1) { pa1 = *reinterpret_cast<const uint64_t*>(a_row1 + off); sa1 = a_sc1[a_si]; }
            if (vr) {
                pwg   = *reinterpret_cast<const uint64_t*>(wg_row + off);
                swg_s = wg_sc[w_si];
                pwu   = *reinterpret_cast<const uint64_t*>(wu_row + off);
                swu_s = wu_sc[w_si];
            }
        }
    };

    if (0 < ng) prefetch(0);
#pragma unroll 1
    for (int g0 = 0; g0 < ng; g0 += 4) {
        const bool valid_g = (g0 + l_sub) < ng;
        if (vt0 && valid_g) unpack_fp4_16_to_f16_swz(pa0, sa0, sa[l_row0], l_sub, l_row0);
        else zero_16_f16_swz(sa[l_row0], l_sub, l_row0);
        if (vt1 && valid_g) unpack_fp4_16_to_f16_swz(pa1, sa1, sa[l_row1], l_sub, l_row1);
        else zero_16_f16_swz(sa[l_row1], l_sub, l_row1);
        if (vr && valid_g) {
            unpack_fp4_16_to_f16_swz(pwg, swg_s, swg[l_row0], l_sub, l_row0);
            unpack_fp4_16_to_f16_swz(pwu, swu_s, swu[l_row0], l_sub, l_row0);
        } else {
            zero_16_f16_swz(swg[l_row0], l_sub, l_row0);
            zero_16_f16_swz(swu[l_row0], l_sub, l_row0);
        }

        __syncthreads();
        if (g0 + 4 < ng) prefetch(g0 + 4);

        const int l16 = lane & 15;
        const int ma0 = wm * 32 + l16, ma1 = ma0 + 16;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const fp4_frag va0 = load_wmma_frag_swz(sa[ma0], ks, ma0, lane);
            const fp4_frag va1 = load_wmma_frag_swz(sa[ma1], ks, ma1, lane);
            const int wr0 = wn * 32 + l16;
            const int wr1 = wr0 + 16;
            fp4_frag vb0 = load_wmma_frag_swz(swg[wr0], ks, wr0, lane);
            fp4_frag vb1 = load_wmma_frag_swz(swu[wr0], ks, wr0, lane);
            wmma_f16_16x16x16(ag[0][0], va0, vb0);
            wmma_f16_16x16x16(ag[1][0], va1, vb0);
            vb0 = load_wmma_frag_swz(swg[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(au[0][0], va0, vb1);
            wmma_f16_16x16x16(au[1][0], va1, vb1);
            vb1 = load_wmma_frag_swz(swu[wr1], ks, wr1, lane);
            wmma_f16_16x16x16(ag[0][1], va0, vb0);
            wmma_f16_16x16x16(ag[1][1], va1, vb0);
            wmma_f16_16x16x16(au[0][1], va0, vb1);
            wmma_f16_16x16x16(au[1][1], va1, vb1);
        }
        if (g0 + 4 < ng) __syncthreads();
    }

    const float wsg = (*sg) * 65536.0f, wsu = (*su) * 65536.0f;
    const int l16 = lane & 15;
#pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        const int m_base = wm * 32 + tm * 16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int64_t t = t0 + m_base + wmma_m_row(i, lane);
            if (t >= tokens) continue;
            const float gt_s = gs[t];
            const float scg = gt_s * wsg;
            const float scu = gt_s * wsu;
#pragma unroll
            for (int tn = 0; tn < 2; ++tn) {
                const int64_t r = r0 + wn * 32 + tn * 16 + l16;
                if (r >= rows) continue;
                const float gv = ag[tm][tn][i] * scg;
                const float uv = au[tm][tn][i] * scu;
                const float h = (gv / (1.0f + __expf(-gv))) * uv;
                if constexpr (OutF32) static_cast<float*>(dst)[t * ld + r] = h;
                else static_cast<uint16_t*>(dst)[t * ld + r] = basalt::kernels::bf16_from_f32(h);
            }
        }
    }
}

__global__ void row_amax_bf16_kernel(const uint16_t* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                     float* __restrict__ amax) {
    const int64_t r = blockIdx.x;
    if (r >= rows) return;
    __shared__ float sm[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint16_t* xr = x + r * ld;
    float m = 0.0f;
    if (((cols & 7) == 0) && ((((uintptr_t) xr) & 15u) == 0u)) {
        const uint4* x8 = reinterpret_cast<const uint4*>(xr);
        const int64_t cols8 = cols >> 3;
        uint32_t m_bits = 0u;
        for (int64_t c = tid; c < cols8; c += blockDim.x) {
            const uint4 v = x8[c];
            // BF16 magnitude ordering matches uint16_t bit ordering after clearing sign bits.
            const uint32_t a0 = v.x & 0x7FFF7FFFu;
            const uint32_t a1 = v.y & 0x7FFF7FFFu;
            const uint32_t a2 = v.z & 0x7FFF7FFFu;
            const uint32_t a3 = v.w & 0x7FFF7FFFu;
            m_bits = max(m_bits, max(max(a0 & 0xFFFFu, a0 >> 16), max(a1 & 0xFFFFu, a1 >> 16)));
            m_bits = max(m_bits, max(max(a2 & 0xFFFFu, a2 >> 16), max(a3 & 0xFFFFu, a3 >> 16)));
        }
        m = basalt::kernels::f32_from_bf16(static_cast<uint16_t>(m_bits));
    } else {
        for (int64_t c = tid; c < cols; c += blockDim.x)
            m = fmaxf(m, fabsf(basalt::kernels::f32_from_bf16(xr[c])));
    }
    m = warp_max(m);
    if (lane == 0) sm[warp] = m;
    __syncthreads();
    if (warp == 0) {
        m = (lane < (int)(blockDim.x >> 5)) ? sm[lane] : 0.0f;
        m = warp_max(m);
        if (lane == 0) amax[r] = m;
    }
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    const int64_t tiles = (rows + 255) / 256;
    return act_scale_off(rows, cols) + (size_t) tiles * (size_t)(cols / 256) * 4096;
}
void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, false, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, nullptr, rows, cols, ld, codes, scales, gs, nullptr);
}
void quantize_static(const float* x, int64_t rows, int64_t cols, int64_t ld, const float* input_scale, void* act, float* gs,
                     void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, false, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, input_scale, rows, cols, ld, codes, scales, gs, nullptr);
}
void rms_norm_quantize_static(const float* x, const float* w, float eps, int64_t rows, int64_t cols, const float* input_scale,
                              void* act, float* gs, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, true, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, input_scale, rows, cols, cols, codes, scales, gs, nullptr);
}
void quantize_amax(const uint16_t* x, const float* rowmax, int64_t rows, int64_t cols, int64_t ld, void* act, float* gs,
                   void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<uint16_t, false, true><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, nullptr, 0.0f, rowmax, rows, cols, ld, codes, scales, gs, nullptr);
}
void rms_norm_quantize(const float* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs, float* xn,
                       void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<float, true, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, nullptr, rows, cols, cols, codes, scales, gs, xn);
}
void rms_norm_quantize(const uint16_t* x, const float* w, float eps, int64_t rows, int64_t cols, void* act, float* gs,
                       uint16_t* xn, void* stream) {
    if (rows <= 0) return;
    auto* codes = static_cast<uint8_t*>(act);
    auto* scales = codes + act_scale_off(rows, cols);
    fp4_quantize_kernel<uint16_t, true, false><<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(
        x, w, eps, nullptr, rows, cols, cols, codes, scales, gs, xn);
}
void product(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
             int64_t tokens, float* dst, int64_t ld, bool add, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    if (add) fp4_product_hip_kernel<1><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
    else     fp4_product_hip_kernel<0><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void product_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                  int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    fp4_product_hip_kernel<2><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void product_add_bf16(const void* w, const float* w_scale, int64_t rows, int64_t K, const void* act, const float* gs,
                      int64_t tokens, uint16_t* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wc = static_cast<const uint8_t*>(w);
    const auto* ws = wc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 127) / 128));
    fp4_product_hip_kernel<3><<<grid, 256, 0, (cudaStream_t) stream>>>(wc, ws, w_scale, rows, K, ac, as, gs, tokens, dst, ld);
}
void swiglu(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
            const void* act, const float* gs, int64_t tokens, uint16_t* dst, int64_t ld, void* stream, float* amax) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wgc = static_cast<const uint8_t*>(w_gate);
    const auto* wgs = wgc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* wuc = static_cast<const uint8_t*>(w_up);
    const auto* wus = wuc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 63) / 64));
    fp4_swiglu_hip_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(
        wgc, wgs, s_gate, wuc, wus, s_up, rows, K, ac, as, gs, tokens, dst, ld);
    if (amax) row_amax_bf16_kernel<<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(dst, tokens, rows, ld, amax);
}
void swiglu_f32(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows, int64_t K,
                const void* act, const float* gs, int64_t tokens, float* dst, int64_t ld, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    const auto* wgc = static_cast<const uint8_t*>(w_gate);
    const auto* wgs = wgc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* wuc = static_cast<const uint8_t*>(w_up);
    const auto* wus = wuc + basalt::kernels::nvfp4p::scale_offset(rows, K);
    const auto* ac = static_cast<const uint8_t*>(act);
    const auto* as = ac + act_scale_off(tokens, K);
    dim3 grid((unsigned)((tokens + 127) / 128), (unsigned)((rows + 63) / 64));
    fp4_swiglu_hip_kernel<true><<<grid, 256, 0, (cudaStream_t) stream>>>(
        wgc, wgs, s_gate, wuc, wus, s_up, rows, K, ac, as, gs, tokens, dst, ld);
}
void swiglu_quantize_static(const void* w_gate, const void* w_up, const float* s_gate, const float* s_up, int64_t rows,
                            int64_t K, const void* act, const float* gs, int64_t tokens, const float* input_scale, void* out,
                            float* out_gs, void* stream) {
    if (tokens <= 0 || rows <= 0) return;
    float* tmp = nullptr;
    const size_t bytes = (size_t) tokens * (size_t) rows * sizeof(float);
    (void) hipMallocAsync(&tmp, bytes, (hipStream_t) stream);
    swiglu_f32(w_gate, w_up, s_gate, s_up, rows, K, act, gs, tokens, tmp, rows, stream);
    quantize_static(tmp, tokens, rows, rows, input_scale, out, out_gs, stream);
    (void) hipFreeAsync(tmp, (hipStream_t) stream);
}

}  // namespace basalt::prefill::fp4_dense
