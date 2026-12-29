// src/models/museglimmer/kernels/stq_prompt_mxfp8.cu - Blackwell sm_120 MXFP8 (kind::mxf8f6f4.m16n8k32) prompt path
// for Muse Glimmer's dense STQ-Trellis (PAIR1) projections:
//   - PAIR1 -> FP8 (E4M3 at one fixed scale) strip dequantization into existing aliased prompt scratch (0 B extra VRAM)
//   - Row-invariant 128x128x128 double-buffered cp.async.cg MXFP8 tensor-core GEMM (FP32 accum, full 4x Blackwell rate)
//     with fused output Hadamard-128 * svh epilogue reusing dead K-loop SMEM (zero extra global round-trip)
//   - Fused FP32 RMS norm + gate/up input Hadamard-128 + MXFP8 quantization (zero [M][E] normed FP32 write/read)
//   - SwiGLU + fused down input Hadamard-128 + MXFP8 quantization
#include "stq_prompt_internal.cuh"

#include "wavefire/models/museglimmer/kernels.hpp"

#include "wavefire/kernels/nvfp4_planes.hpp"
#include "wavefire/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace wavefire::models::museglimmer {
namespace stq_detail {
namespace {

namespace bk = wavefire::kernels;

constexpr int kMxBT = 128;
constexpr int kMxBR = 128;
constexpr int kMxBK = 128;
constexpr int kMxNS = 1;
constexpr int kMxThreads = 256;
constexpr int kMxStageCodes = kMxBT * kMxBK;                  // 16384 B
constexpr int kMxStageScales = kMxBT * 4;                     // 512 B (4 UE8M0 per row)
constexpr int kMxStageBytes = kMxStageCodes + kMxStageScales; // 16896 B
constexpr int kMxSmemBytes = kMxNS * 2 * kMxStageBytes;       // 33792 B (HIP, 2-half epilogue) / 67584 B (CUDA)
static_assert(kMxSmemBytes >= 64 * 128 * 4 + 2 * 128 * 4, "half-tile epilogue Hadamard staging must fit in K-loop LDS");

void check_cuda_mx(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}


__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    wavefire::gpu::ldmatrix_x4(r0, r1, r2, r3, p);
}

__device__ __forceinline__ float ue8m0_to_f32(uint32_t sb) {
    return sb == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(sb << 23);
}

__device__ __forceinline__ void ue8m0_from_amax(float amax, uint8_t& sb, float& inv) {
    sb = 0u;
    inv = 0.0f;
    if (amax > 0.0f) {
        const float ratio = amax * (1.0f / 448.0f);
        const uint32_t bits = __float_as_uint(ratio);
        int e = (int) ((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7FFFFFu) != 0u ? 1 : 0);
        if (e < -127) e = -127;
        if (e > 127) e = 127;
        sb = (uint8_t) (e + 127);
        inv = sb == 0u ? __uint_as_float(0x7F000000u) : __uint_as_float((uint32_t) (254 - sb) << 23);
    }
}

// Every PAIR1 weight is 0 or 2^-12 <= |w| < 4, at every rate. Times 2^6 they are E4M3's normal numbers, so one scale for all
// of them rounds each weight as a scale of its own block would: a power of two moves no mantissa bit.
constexpr float kWCode = 0x1p6f, kWScale = 0x1p-6f;

// ---- Stage 1a: the inputs' Hadamard-128 and E4M3 codes ----------------------------------------------------------------

__device__ __forceinline__ uint32_t e4m3x4(const float (&v)[4], float f) {
    return (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0] * f, v[1] * f), __NV_SATFINITE, __NV_E4M3) |
           (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2] * f, v[3] * f), __NV_SATFINITE, __NV_E4M3) << 16;
}

// A token a block: its row (first with a sublayer's normed output added to it in place, then normed, where asked), once or twice through suh and the Hadamard transform, in
// E4M3 under one power of two a token and matrix, which goes in front of the token's scales times the weights'. The row stays
// in registers, so its largest value is known before the first code is written: HELD Hadamard blocks a wave, a row of 1,024 HELD.
template <int HELD>
__global__ void __launch_bounds__(256) stq_prompt_in_e4m3_kernel(StqPromptRows in, const uint16_t* suh0, const uint16_t* suh1,
                                                                 uint8_t* codes, uint8_t* scales, int K, int M) {
    __shared__ float part[2][8];
    const int t = (int) blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K / kHad;
    const WaveHadamard had(lane);
    const auto wave_of = [](float v, auto op) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
        return v;
    };
    const auto most = [](float a, float b) { return fmaxf(a, b); };
    const auto at = [&](int h) { return ((size_t) (8 * h + warp) * kHad) + (size_t) (4 * lane); };
    const auto row_sum = [&](const float (&u)[HELD][4]) {   // the row's squares
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < HELD; ++h)
#pragma unroll
            for (int q = 0; q < 4; ++q) ss += u[h][q] * u[h][q];
        ss = wave_of(ss, [](float a, float b) { return a + b; });
        if (lane == 0) part[0][warp] = ss;
        __syncthreads();
        ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += part[0][i];
        __syncthreads();
        return ss;
    };
    const auto read = [&](const float* from, float (&u)[HELD][4]) {
#pragma unroll
        for (int h = 0; h < HELD; ++h) {
            const float4 b = 8 * h + warp < nb ? *reinterpret_cast<const float4*>(from + at(h)) : make_float4(0.f, 0.f, 0.f, 0.f);
            u[h][0] = b.x, u[h][1] = b.y, u[h][2] = b.z, u[h][3] = b.w;
        }
    };
    float v[HELD][4];
    const size_t row0 = (size_t) t * (size_t) K;
    if (in.bf16) {
#pragma unroll
        for (int h = 0; h < HELD; ++h) {
            const uint2 b = 8 * h + warp < nb ? *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(in.x) + row0 + at(h)) : make_uint2(0u, 0u);
            v[h][0] = __uint_as_float(b.x << 16), v[h][1] = __uint_as_float(b.x & 0xffff0000u);
            v[h][2] = __uint_as_float(b.y << 16), v[h][3] = __uint_as_float(b.y & 0xffff0000u);
        }
    } else {
        float* x = const_cast<float*>(static_cast<const float*>(in.x)) + row0;
        read(x, v);
        if (in.add) {
            float y[HELD][4], n[HELD][4];
            read(in.add + row0, y);
            read(in.add_norm, n);
            const float inv = 1.f / sqrtf(row_sum(y) / (float) K + in.add_eps);
#pragma unroll
            for (int h = 0; h < HELD; ++h) {
#pragma unroll
                for (int q = 0; q < 4; ++q) v[h][q] = fmaf(y[h][q] * inv, n[h][q], v[h][q]);
                if (8 * h + warp < nb) *reinterpret_cast<float4*>(x + at(h)) = make_float4(v[h][0], v[h][1], v[h][2], v[h][3]);
            }
        }
    }
    if (in.norm) {
        const float inv = 1.f / sqrtf(row_sum(v) / (float) K + in.eps);
#pragma unroll
        for (int h = 0; h < HELD; ++h) {
            if (8 * h + warp >= nb) continue;
            const float4 n = *reinterpret_cast<const float4*>(in.norm + at(h));
            v[h][0] *= inv * n.x, v[h][1] *= inv * n.y, v[h][2] *= inv * n.z, v[h][3] *= inv * n.w;
        }
    }
    for (int m = 0; m < (suh1 ? 2 : 1); ++m) {
        const uint16_t* suh = m == 0 ? suh0 : suh1;
        float u[HELD][4], mx = 0.f;
#pragma unroll
        for (int h = 0; h < HELD; ++h) {
            const uint2 b = 8 * h + warp < nb ? *reinterpret_cast<const uint2*>(suh + at(h)) : make_uint2(0u, 0u);
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&b.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
            u[h][0] = v[h][0] * lo.x, u[h][1] = v[h][1] * lo.y, u[h][2] = v[h][2] * hi.x, u[h][3] = v[h][3] * hi.y;
            had.quads(u[h]);
#pragma unroll
            for (int r = 0; r < 4; ++r) mx = fmaxf(mx, fabsf(u[h][r]));
        }
        mx = wave_of(mx * fabsf(had.last), most);
        if (lane == 0) part[m][warp] = mx;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = fmaxf(mx, part[m][i]);
        uint8_t sb;
        float inv;
        ue8m0_from_amax(mx, sb, inv);
        const size_t row = (size_t) m * (size_t) M + (size_t) t;
        const float f = had.last * inv;
#pragma unroll
        for (int h = 0; h < HELD; ++h)
            if (8 * h + warp < nb) *reinterpret_cast<uint32_t*>(codes + row * (size_t) K + at(h)) = e4m3x4(u[h], f);
        if (threadIdx.x == 0) *reinterpret_cast<float*>(scales + row * (size_t) (K >> 5)) = ue8m0_to_f32((uint32_t) sb) * kWScale;
        __syncthreads();
    }
}

// ---- Stage 1c: one scale a token ---------------------------------------------------------------------------------------

// Moves a token's codes from a scale each 32 values to its largest one, and leaves that scale, times the weights', as a float in
// front of the token's scales. The product then sums a whole row without scaling. A power of two moves no mantissa bit: only
// values under 2^-14 of the token's largest are rounded again, among E4M3's subnormals.
__global__ void __launch_bounds__(256) stq_prompt_token_scale_kernel(uint8_t* codes, uint8_t* scales, int K) {
    __shared__ int most[8];
    __shared__ int whole;
    const int tid = (int) threadIdx.x, ks = K >> 5;
    uint8_t* sr = scales + (size_t) blockIdx.x * (size_t) ks;
    uint32_t* cr = reinterpret_cast<uint32_t*>(codes + (size_t) blockIdx.x * (size_t) K);
    int e = 0;
    for (int i = tid; i < ks; i += 256) e = max(e, (int) sr[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, o));
    if ((tid & 31) == 0) most[tid >> 5] = e;
    __syncthreads();
    if (tid == 0) {
        int v = 0;
        for (int i = 0; i < 8; ++i) v = max(v, most[i]);
        whole = v;
    }
    __syncthreads();
    e = whole;
    for (int i = tid; i < K / 4; i += 256) {
        const int d = (int) sr[i >> 3] - e;
        if (d == 0) continue;
        const float f = d < -40 ? 0.f : __uint_as_float((uint32_t) (127 + d) << 23);
        const uint32_t w = cr[i];
        uint32_t to = 0;
#pragma unroll
        for (int p = 0; p < 32; p += 16) {
            const float2 v = __half22float2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w >> p), __NV_E4M3));
            to |= (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * f, v.y * f), __NV_SATFINITE, __NV_E4M3) << p;
        }
        cr[i] = to;
    }
    __syncthreads();   // every thread has read the scales
    if (tid == 0) *reinterpret_cast<float*>(sr) = ue8m0_to_f32((uint32_t) e) * kWScale;
}

// ---- Stage 2a: PAIR1 -> FP8 (E4M3) strip dequantization ---------------------------------------------------------------

struct DequantArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    uint8_t* w_codes;
    int K, row0, strip_rows, n, n_mat;
    uint32_t mult, mask0, mask1;
};

template<int N>
struct StaticDqPolicy {
    using LW = StaticPairWin<N>;
    static __device__ __forceinline__ LW make(int lane, int) { return LW(lane); }
    static __device__ __forceinline__ int rate_n(const DequantArgs&) { return N; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs&,
                                                uint32_t (&af)[4]) {
        lw.frag(w, af);
    }
};

template<int KIND>
struct DynDqPolicy {
    using LW = DynPairWin<KIND>;
    static __device__ __forceinline__ LW make(int lane, int n) { return LW(lane, n); }
    static __device__ __forceinline__ int rate_n(const DequantArgs& a) { return a.n; }
    static __device__ __forceinline__ void frag(const LW& lw, const uint32_t (&w)[LW::NW], const DequantArgs& a,
                                                uint32_t (&af)[4]) {
        lw.frag(w, a.mult, a.mask0, a.mask1, af);
    }
};

__device__ __forceinline__ void pack_fp8x2(uint32_t h, uint8_t* to) {
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h));
    *reinterpret_cast<uint16_t*>(to) =
        (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(f.x * kWCode, f.y * kWCode), __NV_SATFINITE, __NV_E4M3);
}

template<class Policy>
__global__ void __launch_bounds__(128) stq_dequant_pair1_mxfp8_kernel(DequantArgs a) {
    alignas(16) __shared__ uint8_t smem_w[4][16][32];   // 2 KiB
    // Wait for any prior strip's GEMM to finish reading w_pool before overwriting w_codes.
    bk::pdl_wait();
    using LW = typename Policy::LW;
    const int n = Policy::rate_n(a);
    const int W = n >> 1;
    const int tx = (int) threadIdx.x, warp = tx >> 5, lane = tx & 31;
    const int gid = lane >> 2, tig = lane & 3;
    const LW lw = Policy::make(lane, n);

    const int pb_strip = a.strip_rows / 32;
    const int m = (int) blockIdx.x / pb_strip;
    const int pb_local = (int) blockIdx.x % pb_strip;
    const int pb_global = (a.row0 >> 5) + pb_local;
    const int kt_n = a.K / 16;
    const int bk = 4 * (int) blockIdx.y + warp;
    const uint32_t* base = (m == 0 ? a.w0 : a.w1) + (size_t) pb_global * (size_t) kt_n * (size_t) n;
    const uint32_t* t0_base = base + (size_t) (2 * bk) * (size_t) n;
    const uint32_t* t1_base = base + (size_t) (2 * bk + 1) * (size_t) n;

    for (int bd = 0; bd < 2; ++bd) {
        const uint32_t* p0 = t0_base + bd * W;
        const uint32_t* p1 = t1_base + bd * W;
        uint32_t w0[LW::NW], af0[4], af1[4];
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p0 + lw.idx[j]);
        Policy::frag(lw, w0, a, af0);
#pragma unroll
        for (int j = 0; j < LW::NW; ++j) w0[j] = __ldg(p1 + lw.idx[j]);
        Policy::frag(lw, w0, a, af1);

#pragma unroll
        for (int g = 0; g < 2; ++g) {
            uint8_t* row = smem_w[warp][gid + 8 * g] + 2 * tig;
            pack_fp8x2(af0[g], row);
            pack_fp8x2(af0[g + 2], row + 8);
            pack_fp8x2(af1[g], row + 16);
            pack_fp8x2(af1[g + 2], row + 24);
        }
        __syncwarp();
        const int rl = lane >> 1, half16 = lane & 1;
        const size_t dst_row = (size_t) m * (size_t) a.strip_rows + (size_t) (32 * pb_local + 16 * bd + rl);
        *reinterpret_cast<uint4*>(a.w_codes + dst_row * (size_t) a.K + (size_t) bk * 32 + (size_t) half16 * 16) =
            *reinterpret_cast<const uint4*>(&smem_w[warp][rl][half16 * 16]);
        __syncwarp();
    }
    bk::pdl_launch_dependents();
}

// ---- An NVFP4 matrix on the same product (the drafter's context) --------------------------------------------------------

// A bf16 row in E4M3 under one power of two, which goes in front of the token's scales with the matrix's own.
__global__ void __launch_bounds__(256) bf16_rows_e4m3_kernel(const uint16_t* x, const float* scale, uint8_t* codes, uint8_t* scales,
                                                             int K) {
    __shared__ float most[8];
    const int tid = (int) threadIdx.x;
    const uint2* xr = reinterpret_cast<const uint2*>(x + (size_t) blockIdx.x * (size_t) K);
    const auto value = [](uint32_t b) { return make_float2(__uint_as_float(b << 16), __uint_as_float(b & 0xffff0000u)); };
    float mx = 0.f;
    for (int i = tid; i < K / 4; i += 256) {
        const uint2 v = xr[i];
        mx = fmaxf(mx, fmaxf(fmaxf(__uint_as_float((v.x << 16) & 0x7fffffffu), __uint_as_float(v.x & 0x7fff0000u)),
                             fmaxf(__uint_as_float((v.y << 16) & 0x7fffffffu), __uint_as_float(v.y & 0x7fff0000u))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if ((tid & 31) == 0) most[tid >> 5] = mx;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) mx = fmaxf(mx, most[i]);
    uint8_t sb;
    float inv;
    ue8m0_from_amax(mx, sb, inv);
    uint32_t* cr = reinterpret_cast<uint32_t*>(codes + (size_t) blockIdx.x * (size_t) K);
    for (int i = tid; i < K / 4; i += 256) {
        const uint2 v = xr[i];
        const float2 a = value(v.x), b = value(v.y);
        cr[i] = (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a.x * inv, a.y * inv), __NV_SATFINITE, __NV_E4M3) |
                (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(b.x * inv, b.y * inv), __NV_SATFINITE, __NV_E4M3) << 16;
    }
    if (tid == 0)
        *reinterpret_cast<float*>(scales + (size_t) blockIdx.x * (size_t) (K >> 5)) = ue8m0_to_f32((uint32_t) sb) * 8.f * (scale ? *scale : 1.f);
}

// NVFP4 rows in E4M3, over 8: a value is up to 6 times its scale, whose largest is E4M3's largest.
__global__ void __launch_bounds__(256) nvfp4_rows_e4m3_kernel(const uint8_t* planes, int64_t rows, int K, int row0, uint8_t* codes) {
    const int row = row0 + (int) blockIdx.x;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(planes + (size_t) row * (size_t) (K / 2));
    const uint8_t* sr = planes + bk::nvfp4p::scale_offset(rows, K);
    uint2* cr = reinterpret_cast<uint2*>(codes + (size_t) blockIdx.x * (size_t) K);
    for (int i = (int) threadIdx.x; i < K / 8; i += 256) {
        const uint32_t w = wr[i], sb = sr[bk::nvfp4p::scale_index(row, i >> 1, K)];
        const uint32_t e = sb >> 3 & 15u, m = sb & 7u;   // UE4M3, over 8
        const float s = e ? __uint_as_float((e + 117u) << 23 | m << 20) : (float) m * 0x1p-12f;
        uint32_t out[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t c = w >> (16 * h + 4 * j) & 15u, q = c & 7u;   // E2M1: 0, .5, 1, 1.5, 2, 3, 4, 6
                const float f = q < 2u ? (float) q * .5f : __uint_as_float((q >> 1) + 126u << 23 | (q & 1u) << 22);
                v[j] = (c & 8u ? -f : f) * s;
            }
            out[h] = (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[0], v[1]), __NV_SATFINITE, __NV_E4M3) |
                     (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v[2], v[3]), __NV_SATFINITE, __NV_E4M3) << 16;
        }
        cr[i] = make_uint2(out[0], out[1]);
    }
}

// ---- Stage 2b: Row-invariant MXFP8 (mxf8f6f4.m16n8k32) GEMM + fused output Hadamard-128 * svh epilogue ---------------

struct MxGemmArgs {
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const uint8_t* w_codes;
    const uint16_t* svh0;
    const uint16_t* svh1;
    float* out;
    int64_t ld_y;
    int K, M, row0, strip_rows, n_mat;
};

// The same product on RDNA 4: 128 tokens x 128 rows a block, 64 of K a step, 8 warps of 32 tokens x 64 rows (2 x 4 WMMA tiles).
// The codes lie in 64-byte rows whose halves hold the K halves of a WMMA operand, so one 16-byte read serves two steps, XORed
// by the row against bank conflicts. A row of the codes has one scale, so a tile sums all of K in FP32 and is scaled at the end.
constexpr int kG12Codes = 128 * 64;
union G12Lds {
    struct {
        uint8_t a[kG12Codes], w[kG12Codes];
    } k;
    float4 swap[256][4];   // the epilogue's
};

template <bool HALF>
__global__ void __launch_bounds__(256) stq_mxfp8_gemm_gfx12_kernel(const MxGemmArgs a) {
    using v4i32 = int32_t __attribute__((ext_vector_type(4)));
    using wavefire::gpu::wmma_v2i32;
    using wavefire::gpu::wmma_v8f32;
    alignas(16) __shared__ G12Lds sm;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;   // 32 tokens, 64 rows
    const int l_r = lane & 15, l_h = lane >> 4;

    const int n_tiles = a.strip_rows / 128;
    const int pid = (int) (blockIdx.y * gridDim.x + blockIdx.x), n_m = (int) gridDim.y;
    const int m = pid / n_m / n_tiles, block_n = pid / n_m % n_tiles, block_m = pid % n_m;
    const size_t w_row0 = (size_t) m * (size_t) a.strip_rows + (size_t) block_n * 128;
    const uint8_t* ac = a.a_codes + (size_t) m * (size_t) a.M * (size_t) a.K;
    const uint8_t* asc = a.a_scales + (size_t) m * (size_t) a.M * (size_t) (a.K >> 5);

    // a thread's part of a step: 16 bytes of K of rows r0 and r0 + 64
    const int r0 = tid >> 2, col = tid & 3;
    const int swz = (r0 >> 1) & 3, sub = (col & 1) << 3;
    const int st0 = (((col >> 1) ^ swz) << 4) + sub, st1 = (((2 + (col >> 1)) ^ swz) << 4) + sub;
    const int t0 = min(block_m * 128 + r0, a.M - 1), t1 = min(block_m * 128 + r0 + 64, a.M - 1);
    const uint8_t* pa0 = ac + (size_t) t0 * (size_t) a.K + col * 16;
    const uint8_t* pa1 = ac + (size_t) t1 * (size_t) a.K + col * 16;
    const uint8_t* pw0 = a.w_codes + (w_row0 + (size_t) r0) * (size_t) a.K + col * 16;
    const uint8_t* pw1 = pw0 + (size_t) 64 * (size_t) a.K;

    const int ar = wm * 32 + l_r, br = wn * 64 + l_r;
    const int a01 = ((l_h * 2) ^ ((ar >> 1) & 3)) << 4, a23 = ((l_h * 2 + 1) ^ ((ar >> 1) & 3)) << 4;
    const int b01 = ((l_h * 2) ^ ((br >> 1) & 3)) << 4, b23 = ((l_h * 2 + 1) ^ ((br >> 1) & 3)) << 4;

    wmma_v8f32 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0, 0, 0, 0, 0, 0, 0, 0};

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };
    auto store = [&](const uint4& a0, const uint4& a1, const uint4& w0, const uint4& w1) {
        *reinterpret_cast<uint2*>(&sm.k.a[r0 * 64 + st0]) = make_uint2(a0.x, a0.y);
        *reinterpret_cast<uint2*>(&sm.k.a[r0 * 64 + st1]) = make_uint2(a0.z, a0.w);
        *reinterpret_cast<uint2*>(&sm.k.a[(r0 + 64) * 64 + st0]) = make_uint2(a1.x, a1.y);
        *reinterpret_cast<uint2*>(&sm.k.a[(r0 + 64) * 64 + st1]) = make_uint2(a1.z, a1.w);
        *reinterpret_cast<uint2*>(&sm.k.w[r0 * 64 + st0]) = make_uint2(w0.x, w0.y);
        *reinterpret_cast<uint2*>(&sm.k.w[r0 * 64 + st1]) = make_uint2(w0.z, w0.w);
        *reinterpret_cast<uint2*>(&sm.k.w[(r0 + 64) * 64 + st0]) = make_uint2(w1.x, w1.y);
        *reinterpret_cast<uint2*>(&sm.k.w[(r0 + 64) * 64 + st1]) = make_uint2(w1.z, w1.w);
    };
    // 32 of K: both WMMA steps of every tile
    auto block = [&](const v4i32 (&A)[2], const v4i32 (&B)[4]) {
#pragma unroll
        for (int h = 0; h < 4; h += 2)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        wmma_v2i32{A[i][h], A[i][h + 1]}, wmma_v2i32{B[j][h], B[j][h + 1]}, acc[i][j]);
    };
    auto compute = [&]() {
        v4i32 A[2], B[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) A[i] = *reinterpret_cast<const v4i32*>(&sm.k.a[(ar + i * 16) * 64 + a01]);
#pragma unroll
        for (int j = 0; j < 4; ++j) B[j] = *reinterpret_cast<const v4i32*>(&sm.k.w[(br + j * 16) * 64 + b01]);
        block(A, B);
#pragma unroll
        for (int i = 0; i < 2; ++i) A[i] = *reinterpret_cast<const v4i32*>(&sm.k.a[(ar + i * 16) * 64 + a23]);
#pragma unroll
        for (int j = 0; j < 4; ++j) B[j] = *reinterpret_cast<const v4i32*>(&sm.k.w[(br + j * 16) * 64 + b23]);
        block(A, B);
    };

    uint4 a0 = *reinterpret_cast<const uint4*>(pa0), a1 = *reinterpret_cast<const uint4*>(pa1);
    uint4 w0 = *reinterpret_cast<const uint4*>(pw0), w1 = *reinterpret_cast<const uint4*>(pw1);
    store(a0, a1, w0, w1);
    lds_sync();
#pragma unroll 1
    for (int k = 64; k < a.K; k += 64) {   // the next step's loads run beside this one's products
        a0 = *reinterpret_cast<const uint4*>(pa0 + k), a1 = *reinterpret_cast<const uint4*>(pa1 + k);
        w0 = *reinterpret_cast<const uint4*>(pw0 + k), w1 = *reinterpret_cast<const uint4*>(pw1 + k);
        __builtin_amdgcn_sched_barrier(0);
        compute();
        lds_sync();
        store(a0, a1, w0, w1);
        lds_sync();
    }
    compute();
    __syncthreads();

    // the output's Hadamard-128 and svh: a lane holds a row's number in its own low bits, in j and in its wave's half, so all
    // but the last stage stay in registers, and that one swaps values with the block's other wave of the same tokens
    const uint16_t* svh_m = m == 0 ? a.svh0 : a.svh1;
    const float s1 = lane & 1 ? -1.f : 1.f, s2 = lane & 2 ? -1.f : 1.f, s4 = lane & 4 ? -1.f : 1.f, s8 = lane & 8 ? -1.f : 1.f;
    const float s64 = wn ? -1.f : 1.f, last = (__popc((unsigned) l_r) & 1 ? -1.f : 1.f) * 0.08838834764831845f;
    const int row = block_n * 128 + wn * 64 + l_r;
    float sv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) sv[j] = svh_m ? __half2float(__ushort_as_half(svh_m[a.row0 + row + j * 16])) * last : 1.f;
    const size_t om = (size_t) m * (size_t) a.M * (size_t) a.ld_y + (size_t) row;
    const int tok = block_m * 128 + wm * 32 + 8 * l_h;
#pragma unroll 1
    for (int q = 0; q < 4; ++q) {   // four tokens of a lane at a time, as many as the shared memory swaps
        const int i = q >> 1, r0 = (q & 1) * 4;
        float v[4][4];   // [token][j]
#pragma unroll
        for (int r = 0; r < 4; ++r) {
#pragma unroll
            for (int j = 0; j < 4; ++j) v[r][j] = q == 0 ? acc[0][j][r] : q == 1 ? acc[0][j][4 + r] : q == 2 ? acc[1][j][r] : acc[1][j][4 + r];
        }
        if (svh_m) {
            const auto lanes = [&](auto len, float s) {
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int j = 0; j < 4; ++j) v[r][j] = fmaf(WaveHadamard::other<decltype(len)::value>(v[r][j]), s, v[r][j]);
            };
            lanes(std::integral_constant<int, 1>{}, s1);
            lanes(std::integral_constant<int, 2>{}, s2);
            lanes(std::integral_constant<int, 4>{}, s4);
            lanes(std::integral_constant<int, 8>{}, s8);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float b0 = v[r][0] + v[r][1], b1 = v[r][0] - v[r][1], b2 = v[r][2] + v[r][3], b3 = v[r][2] - v[r][3];
                v[r][0] = b0 + b2, v[r][1] = b1 + b3, v[r][2] = b0 - b2, v[r][3] = b1 - b3;
                sm.swap[tid][r] = make_float4(v[r][0], v[r][1], v[r][2], v[r][3]);
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float4 o = sm.swap[tid ^ 32][r];
                v[r][0] = fmaf(v[r][0], s64, o.x), v[r][1] = fmaf(v[r][1], s64, o.y);
                v[r][2] = fmaf(v[r][2], s64, o.z), v[r][3] = fmaf(v[r][3], s64, o.w);
            }
            __syncthreads();
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int t = tok + i * 16 + r0 + r;
            if (t >= a.M) continue;
            const float f = *reinterpret_cast<const float*>(asc + (size_t) t * (size_t) (a.K >> 5));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t to = om + (size_t) t * (size_t) a.ld_y + (size_t) (j * 16);
                const float y = v[r][j] * sv[j] * f;
                if constexpr (HALF) reinterpret_cast<uint16_t*>(a.out)[to] = __half_as_ushort(__float2half_rn(fminf(fmaxf(y, -65504.f), 65504.f)));
                else a.out[to] = y;
            }
        }
    }
}

// ---- Stage 3: SwiGLU (inputs already Hadamard*svh from GEMM epilogue) + fused down Hadamard-128 + MXFP8 quant --------

// A token's strip a block, a Hadamard block a wave and turn; a scale each 32 codes (stq_prompt_token_scale_kernel follows).
__global__ void __launch_bounds__(256) stq_prompt_swiglu_strip_kernel(const uint16_t* g_in, const uint16_t* u_in, int row0,
                                                                      int strip_rows, int total_rows, const uint16_t* down_suh,
                                                                      uint8_t* down_codes, uint8_t* down_scales) {
    const int t = (int) blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const WaveHadamard had(lane);
#pragma unroll 1
    for (int b = warp; b < strip_rows / kHad; b += 8) {
        const size_t i = (size_t) b * kHad + (size_t) (4 * lane), s = (size_t) t * (size_t) strip_rows + i, r = (size_t) row0 + i;
        const auto halves = [](const uint16_t* p) {
            const uint2 b = *reinterpret_cast<const uint2*>(p);
            const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&b.x)), y = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
            return make_float4(x.x, x.y, y.x, y.y);
        };
        const float4 g4 = halves(g_in + s), u4 = halves(u_in + s);
        const uint2 h4 = *reinterpret_cast<const uint2*>(down_suh + r);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h4.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
        const float g[4] = {g4.x, g4.y, g4.z, g4.w}, u[4] = {u4.x, u4.y, u4.z, u4.w}, sv[4] = {lo.x, lo.y, hi.x, hi.y};
        float v[4], mx = 0.f;
#pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = g[q] / (1.0f + expf(-g[q])) * u[q] * sv[q];
        had.quads(v);
#pragma unroll
        for (int q = 0; q < 4; ++q) mx = fmaxf(mx, fabsf(v[q]));
        mx *= fabsf(had.last);
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        uint8_t sb;
        float inv;
        ue8m0_from_amax(mx, sb, inv);
        *reinterpret_cast<uint32_t*>(down_codes + (size_t) t * (size_t) total_rows + r) = e4m3x4(v, had.last * inv);
        if ((lane & 7) == 0) down_scales[(size_t) t * (size_t) (total_rows >> 5) + (r >> 5)] = sb;
    }
}

// ---- Host helpers: dynamic SMEM setup, pool carving, and launchers ---------------------------------------------------

size_t align256(size_t n) { return (n + 255u) & ~(size_t) 255u; }

void launch_dequant(const StqDenseMat& m0, const StqDenseMat* m1, uint8_t* w_codes,
                    int row0, int strip_rows, cudaStream_t st) {
    const PairRow pr = pair_row(m0.rate_n);
    DequantArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.w_codes = w_codes;
    a.K = (int) m0.K;
    a.row0 = row0;
    a.strip_rows = strip_rows;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    a.mult = pr.mult;
    a.mask0 = pr.mask0;
    a.mask1 = pair_mask1_rot3(pr);
    const dim3 grd((unsigned) (a.n_mat * (strip_rows / 32)), (unsigned) (a.K / kHad));
    const dim3 blk(128);
    switch (a.n) {
        case 32: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<32>>, grd, blk, 0, st, a); break;
        case 34: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<34>>, grd, blk, 0, st, a); break;
        case 36: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<36>>, grd, blk, 0, st, a); break;
        case 38: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<38>>, grd, blk, 0, st, a); break;
        case 40: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<40>>, grd, blk, 0, st, a); break;
        case 42: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<42>>, grd, blk, 0, st, a); break;
        case 44: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<44>>, grd, blk, 0, st, a); break;
        case 46: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<46>>, grd, blk, 0, st, a); break;
        case 48: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<48>>, grd, blk, 0, st, a); break;
        case 50: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<50>>, grd, blk, 0, st, a); break;
        case 52: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<52>>, grd, blk, 0, st, a); break;
        case 54: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<54>>, grd, blk, 0, st, a); break;
        case 56: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<56>>, grd, blk, 0, st, a); break;
        case 58: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<58>>, grd, blk, 0, st, a); break;
        case 60: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<60>>, grd, blk, 0, st, a); break;
        case 62: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<62>>, grd, blk, 0, st, a); break;
        case 64: bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<StaticDqPolicy<64>>, grd, blk, 0, st, a); break;
        default:
            if (a.n <= 42) bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<1>>, grd, blk, 0, st, a);
            else bk::launch_pdl(stq_dequant_pair1_mxfp8_kernel<DynDqPolicy<2>>, grd, blk, 0, st, a);
            break;
    }
    check_cuda_mx("stq_dequant_pair1_mxfp8");
}

void launch_mx_gemm(const uint8_t* a_codes, const uint8_t* a_scales, const uint8_t* w_codes,
                    const uint16_t* svh0, const uint16_t* svh1, float* out, int64_t ld_y,
                    int K, int M, int row0, int strip_rows, int n_mat, cudaStream_t st, bool half = false) {
    MxGemmArgs a{a_codes, a_scales, w_codes, svh0, svh1, out, ld_y, K, M, row0, strip_rows, n_mat};
    const dim3 grd((unsigned) (n_mat * (strip_rows / kMxBR)), (unsigned) ((M + kMxBT - 1) / kMxBT));
    const dim3 blk(kMxThreads);
    if (half) bk::launch_pdl(stq_mxfp8_gemm_gfx12_kernel<true>, grd, blk, 0, st, a);
    else bk::launch_pdl(stq_mxfp8_gemm_gfx12_kernel<false>, grd, blk, 0, st, a);
    check_cuda_mx("stq_mxfp8_gemm_gfx12");
}

void launch_token_scale(uint8_t* codes, uint8_t* scales, int K, int rows, cudaStream_t st) {
    bk::launch_pdl(stq_prompt_token_scale_kernel, dim3((unsigned) rows), dim3(256), 0, st, codes, scales, K);
    check_cuda_mx("stq_prompt_token_scale");
}

void launch_in(const StqPromptRows& in, const uint16_t* suh0, const uint16_t* suh1, uint8_t* codes, uint8_t* scales, int K, int M,
               cudaStream_t st) {
    const auto go = [&](auto kernel) {
        bk::launch_pdl(kernel, dim3((unsigned) M), dim3(256), 0, st, in, suh0, suh1, codes, scales, K, M);
    };
    if (K <= 8192) go(stq_prompt_in_e4m3_kernel<8>);
    else if (K <= 20480) go(stq_prompt_in_e4m3_kernel<20>);
    else throw std::invalid_argument("stq_prompt: a row wider than 20480");
    check_cuda_mx("stq_prompt_in");
}

int max_strip_rows_for(size_t free_bytes, int K, int n_mat, int cap_rows) {
    const size_t row_bytes = (size_t) n_mat * (size_t) K;
    if (free_bytes <= 512u || row_bytes == 0) return 0;
    const int fit = (int) ((free_bytes - 512u) / row_bytes);
    const int aligned = (fit / 128) * 128;
    return std::min(cap_rows, aligned);
}

void run_single_mxfp8_strips(const StqDenseMat& m, const uint8_t* a_codes, const uint8_t* a_scales,
                             uint8_t* w_pool, size_t w_pool_bytes, float* y, int64_t ld_y, int M, cudaStream_t st) {
    const int strip_max = max_strip_rows_for(w_pool_bytes, (int) m.K, 1, StqPromptScratch::kStripRows);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: weight strip pool too small");
    const int total = (int) m.rows;
    for (int r0 = 0; r0 < total; r0 += strip_max) {
        const int strip = std::min(strip_max, total - r0);
        uint8_t* w_codes = w_pool;
        launch_dequant(m, nullptr, w_codes, r0, strip, st);
        launch_mx_gemm(a_codes, a_scales, w_codes, m.svh, nullptr, y + r0, ld_y, (int) m.K, M, r0, strip, 1, st);
    }
}

void run_swiglu_mxfp8_impl(const StqDenseMat& gate, const StqDenseMat& up, const StqPromptRows& in, int M,
                           const uint16_t* down_suh, uint8_t* down_codes, uint8_t* down_scales,
                           uint8_t* a_codes, uint8_t* a_scales, uint8_t* w_pool, size_t w_pool_bytes,
                           const StqPromptScratch& sc, cudaStream_t st) {
    const int K = (int) gate.K;
    launch_in(in, gate.suh, up.suh, a_codes, a_scales, K, M, st);
    const int n_mat = (gate.rate_n == up.rate_n) ? 2 : 1;
    const int strip_max = max_strip_rows_for(w_pool_bytes, K, n_mat, StqPromptScratch::kStripRows);
    if (strip_max < 128) throw std::runtime_error("stq_prompt_mxfp8: gate/up weight strip pool too small");
    const int F = (int) gate.rows;
    for (int f0 = 0; f0 < F; f0 += strip_max) {
        const int strip = std::min(strip_max, F - f0);
        uint16_t* g_out = reinterpret_cast<uint16_t*>(sc.u_gu);   // FP16
        uint16_t* u_out = g_out + (size_t) M * (size_t) strip;
        if (n_mat == 2) {
            uint8_t* w_codes = w_pool;
            launch_dequant(gate, &up, w_codes, f0, strip, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, gate.svh, up.svh, sc.u_gu, strip, K, M, f0, strip, 2, st, true);
        } else {
            uint8_t* w_codes = w_pool;
            launch_dequant(gate, nullptr, w_codes, f0, strip, st);
            launch_mx_gemm(a_codes, a_scales, w_codes, gate.svh, nullptr, reinterpret_cast<float*>(g_out), strip, K, M, f0, strip, 1, st, true);
            launch_dequant(up, nullptr, w_codes, f0, strip, st);
            launch_mx_gemm(a_codes + (size_t) M * (size_t) K, a_scales + (size_t) M * (size_t) (K >> 5),
                           w_codes, up.svh, nullptr, reinterpret_cast<float*>(u_out), strip, K, M, f0, strip, 1, st, true);
        }
        bk::launch_pdl(stq_prompt_swiglu_strip_kernel, dim3((unsigned) M), dim3(256), 0, st, g_out, u_out, f0, strip, F, down_suh,
                       down_codes, down_scales);
        check_cuda_mx("stq_prompt_swiglu_strip");
    }
}

}  // namespace

void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const StqPromptRows& in, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = (m.K > sc.max_e) ? sc.mlp_pool_bytes : sc.attn_pool_bytes;
    const size_t a_codes_b = align256((size_t) M * (size_t) m.K);
    const size_t a_scales_b = align256((size_t) M * (size_t) (m.K >> 5));
    if (a_codes_b + a_scales_b >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_gemm: scratch pool too small");
    uint8_t* a_codes = pool;
    uint8_t* a_scales = pool + a_codes_b;
    uint8_t* w_pool = a_scales + a_scales_b;
    const size_t w_pool_bytes = pool_bytes - (a_codes_b + a_scales_b);
    launch_in(in, m.suh, nullptr, a_codes, a_scales, (int) m.K, M, st);
    run_single_mxfp8_strips(m, a_codes, a_scales, w_pool, w_pool_bytes, y, ld_y, M, st);
}

void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                          const StqPromptRows& in, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st) {
    uint8_t* pool = reinterpret_cast<uint8_t*>(sc.hi_in);
    const size_t pool_bytes = sc.mlp_pool_bytes;
    const size_t a_in_c = align256(2u * (size_t) M * (size_t) gate.K);
    const size_t a_in_s = align256(2u * (size_t) M * (size_t) (gate.K >> 5));
    const size_t a_dn_c = align256((size_t) M * (size_t) down.K);
    const size_t a_dn_s = align256((size_t) M * (size_t) (down.K >> 5));
    const size_t act_total = a_in_c + a_in_s + a_dn_c + a_dn_s;
    if (act_total >= pool_bytes) throw std::runtime_error("stq_prompt_mxfp8_mlp: scratch pool too small");
    uint8_t* a_in_codes = pool;
    uint8_t* a_in_scales = a_in_codes + a_in_c;
    uint8_t* a_dn_codes = a_in_scales + a_in_s;
    uint8_t* a_dn_scales = a_dn_codes + a_dn_c;
    uint8_t* w_pool = a_dn_scales + a_dn_s;
    const size_t w_pool_bytes = pool_bytes - act_total;

    run_swiglu_mxfp8_impl(gate, up, in, M, down.suh, a_dn_codes, a_dn_scales,
                          a_in_codes, a_in_scales, w_pool, w_pool_bytes, sc, st);
    launch_token_scale(a_dn_codes, a_dn_scales, (int) down.K, M, st);
    // After gate+up finishes, a_in_codes/a_in_scales are dead; w_pool after a_dn_scales still holds >= 64 MiB on 30B
    // (enough for a full 2048 x 19968 down strip = 40.2 MiB without moving a_dn).
    run_single_mxfp8_strips(down, a_dn_codes, a_dn_scales, w_pool, w_pool_bytes, y, ld_y, M, st);
}

}  // namespace stq_detail

bool stq_prompt_nvfp4_gemm(const uint8_t* planes, int64_t rows, int64_t K, const float* scale, const void* x, float* y, int64_t ld_y,
                           int M, const StqPromptScratch& sc, void* stream) {
    using namespace stq_detail;
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!sc.hi_in || rows % 128 || K % 256 || !wavefire::kernels::nvfp4p::fits(rows, K)) return false;
    uint8_t* a_codes = reinterpret_cast<uint8_t*>(sc.hi_in);
    uint8_t* a_scales = a_codes + align256((size_t) M * (size_t) K);
    uint8_t* w_codes = a_scales + align256((size_t) M * (size_t) (K >> 5));
    const size_t used = (size_t) (w_codes - a_codes);
    if (used >= sc.mlp_pool_bytes) return false;
    const int most = max_strip_rows_for(sc.mlp_pool_bytes - used, (int) K, 1, StqPromptScratch::kStripRows);
    if (most < 128) return false;
    bf16_rows_e4m3_kernel<<<(unsigned) M, 256, 0, st>>>(static_cast<const uint16_t*>(x), scale, a_codes, a_scales, (int) K);
    check_cuda_mx("bf16_rows_e4m3");
    for (int r0 = 0; r0 < (int) rows; r0 += most) {
        const int strip = std::min(most, (int) rows - r0);
        nvfp4_rows_e4m3_kernel<<<(unsigned) strip, 256, 0, st>>>(planes, rows, (int) K, r0, w_codes);
        check_cuda_mx("nvfp4_rows_e4m3");
        launch_mx_gemm(a_codes, a_scales, w_codes, nullptr, nullptr, y + r0, ld_y, (int) K, M, r0, strip, 1, st);
    }
    return true;
}

}  // namespace wavefire::models::museglimmer
