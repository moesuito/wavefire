// src/models/museglimmer/kernels/stq_dense.cu - dense STQ-Trellis (PAIR1) in Muse Glimmer's generation, T = 1..64: scratch
// carving, the input, output and SwiGLU stages, and the public calls. The product between them is in stq_decode.cu.
#include "wavefire/models/museglimmer/stq_dense.hpp"
#include "stq_dense_internal.cuh"
#include "stq_prompt_internal.cuh"

#include "wavefire/kernels/pdl.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace wavefire::models::museglimmer {
namespace {

namespace bk = wavefire::kernels;
using namespace stq_detail;

void check_cuda(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

struct Carve {
    uintptr_t base = 0;
    size_t at = 0;
    template<class T>
    T* take(size_t n) {
        at = (at + 255) & ~(size_t) 255;
        T* p = base ? reinterpret_cast<T*>(base + at) : nullptr;
        at += n * sizeof(T);
        return p;
    }
};

void carve_decode(Carve& c, StqDecodeScratch& s, int rows, int64_t max_k, int64_t max_out) {
    s.max_rows = rows;
    s.max_k = max_k;
    s.max_out = max_out;
    s.act_hi = c.take<uint16_t>((size_t) rows * (size_t) max_k);
    s.act_inv = c.take<float>((size_t) rows * (size_t) (max_k / kHad));
    s.inner_u = c.take<float>(2u * (size_t) rows * (size_t) max_out);
}

void carve_prompt(Carve& c, StqPromptScratch& s, int rows, int64_t max_e, int64_t max_f) {
    s.max_rows = rows;
    s.max_e = max_e;
    s.max_f = max_f;
    const auto al256 = [](size_t n) { return (n + 255u) & ~(size_t) 255u; };
    const size_t hi_in_bytes = 2u * (size_t) rows * (size_t) max_e * sizeof(uint16_t);
    const size_t hi_down_off = al256(hi_in_bytes);
    const size_t hi_down_bytes = (size_t) rows * (size_t) max_f * sizeof(uint16_t);
    const size_t fp16_pool = hi_down_off + hi_down_bytes;
    // Ensure standalone scratch (unit tests with small rows) also fits MXFP8 activations + >= 128-row weight strip.
    const size_t min_mx_attn = al256((size_t) rows * (size_t) max_e) + al256((size_t) rows * (size_t) (max_e >> 5)) +
                               al256(128u * (size_t) max_e) + al256(128u * (size_t) (max_e >> 5)) + 1024u;
    const size_t min_strip_k = std::max(2u * (size_t) max_e, (size_t) max_f);
    const size_t min_mx_mlp = al256(2u * (size_t) rows * (size_t) max_e) + al256(2u * (size_t) rows * (size_t) (max_e >> 5)) +
                              al256((size_t) rows * (size_t) max_f) + al256((size_t) rows * (size_t) (max_f >> 5)) +
                              al256(128u * min_strip_k) + al256(128u * (min_strip_k >> 5)) + 1024u;
    const size_t pool_bytes = std::max({fp16_pool, min_mx_attn, min_mx_mlp});
    uint8_t* pool = c.take<uint8_t>(pool_bytes);
    s.hi_in = pool ? reinterpret_cast<uint16_t*>(pool) : nullptr;
    s.hi_down = pool ? reinterpret_cast<uint16_t*>(pool + hi_down_off) : nullptr;
    s.attn_pool_bytes = pool_bytes;
    s.mlp_pool_bytes = pool_bytes;
    s.inv_in = c.take<float>(2u * (size_t) rows * (size_t) (max_e / kHad));
    s.inv_down = c.take<float>((size_t) rows * (size_t) (max_f / kHad));
    s.u_gu = c.take<float>(2u * (size_t) rows * (size_t) StqPromptScratch::kStripRows);
}

// ---- The transforms around a product: a Hadamard block of 128 a wave, four values a lane, in registers throughout ------

constexpr int kWaves = 8;   // the Hadamard blocks a group holds

// The groups of a transform over `n` values a row.
dim3 wave_grid(int64_t n, int rows) { return dim3((unsigned) ((n / kHad + kWaves - 1) / kWaves), (unsigned) rows); }

__device__ __forceinline__ void read4(const float* from, float (&v)[4]) {
    const float4 b = *reinterpret_cast<const float4*>(from);
    v[0] = b.x, v[1] = b.y, v[2] = b.z, v[3] = b.w;
}
// four signs (fp16) of a transform's diagonal
__device__ __forceinline__ void read4_half(const uint16_t* from, float (&v)[4]) {
    const uint2 b = *reinterpret_cast<const uint2*>(from);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&b.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
    v[0] = lo.x, v[1] = lo.y, v[2] = hi.x, v[3] = hi.y;
}

// The output Hadamard of the block at `u`, times svh.
__device__ __forceinline__ void hadamard_out(const WaveHadamard& had, const float* u, const uint16_t* svh, float (&v)[4]) {
    float sv[4];
    read4(u, v);
    read4_half(svh, sv);
    had.quads(v);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = v[q] * had.last * sv[q];
}

// v times suh through the input Hadamard into block `blk` of row t of a product's rows (split128_hi's layout and scale:
// the largest of the 128 to at most 64).  `blk` counts a second matrix's blocks after the first's.
__device__ __forceinline__ void hadamard_in(const WaveHadamard& had, int lane, float (&v)[4], const uint16_t* suh, __half* hi, float* inv,
                                            int blk, int t, int T) {
    float su[4];
    read4_half(suh, su);
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] *= su[q];
    had.quads(v);
    float mx = 0.f;
#pragma unroll
    for (int q = 0; q < 4; ++q) mx = fmaxf(mx, fabsf(v[q]));
    mx *= fabsf(had.last);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    const bool any = mx >= 0x1p-100f;
    const int ex = any ? (int) ((__float_as_uint(mx) >> 23) & 0xff) - 126 : 0;
    const float s = any ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) : 0.f;
    const __half2 lo = __floats2half2_rn(v[0] * had.last * s, v[1] * had.last * s);
    const __half2 up = __floats2half2_rn(v[2] * had.last * s, v[3] * had.last * s);
    const size_t kt = (size_t) blk * 8 + (size_t) (lane >> 2);
    *reinterpret_cast<uint2*>(hi + (kt * (size_t) T + (size_t) t) * 16 + (size_t) ((lane & 3) * 4)) =
        make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&up));
    if (lane == 0) inv[(size_t) blk * (size_t) T + (size_t) t] = any ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
}

// The rows' input Hadamard, for one matrix or for two of the same width.
__global__ void __launch_bounds__(kWaves * 32) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                                                   __half* hi, float* inv, int K, int T) {
    const int blk = (int) blockIdx.x * kWaves + (int) (threadIdx.x >> 5), lane = threadIdx.x & 31, nb = K / kHad;
    if (blk >= (suh1 ? 2 : 1) * nb) return;
    const int b = blk % nb;
    const size_t i = (size_t) b * kHad + (size_t) (4 * lane), at = (size_t) blockIdx.y * (size_t) K + i;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) v[q] = load_act(x, x_bf16, at + (size_t) q);
    hadamard_in(WaveHadamard(lane), lane, v, (blk < nb ? suh0 : suh1) + i, hi, inv, blk, (int) blockIdx.y, T);
}

// The rows' output Hadamard.
__global__ void __launch_bounds__(kWaves * 32) stq_dense_out_kernel(const float* u, const uint16_t* svh, float* y, int rows, int64_t ld_y) {
    const int blk = (int) blockIdx.x * kWaves + (int) (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= rows / kHad) return;
    const size_t t = blockIdx.y, i = (size_t) blk * kHad + (size_t) (4 * lane);
    float v[4];
    hadamard_out(WaveHadamard(lane), u + t * (size_t) rows + i, svh + i, v);
    *reinterpret_cast<float4*>(y + t * (size_t) ld_y + i) = make_float4(v[0], v[1], v[2], v[3]);
}

// The output Hadamards of gate and up, their SwiGLU, and that through the input Hadamard of `down_suh` for the next
// product, or into act_h (bf16) and y_f32.
__global__ void __launch_bounds__(kWaves * 32) stq_dense_swiglu_kernel(const float* ug, const float* uu, const uint16_t* svh_g,
                                                                       const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                                       const uint16_t* down_suh, __half* down_hi, float* down_inv, int rows) {
    const int blk = (int) blockIdx.x * kWaves + (int) (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= rows / kHad) return;
    const WaveHadamard had(lane);
    const size_t i = (size_t) blk * kHad + (size_t) (4 * lane), at = (size_t) blockIdx.y * (size_t) rows + i;
    float g[4], h[4];
    hadamard_out(had, ug + at, svh_g + i, g);
    hadamard_out(had, uu + at, svh_u + i, h);
#pragma unroll
    for (int q = 0; q < 4; ++q) h[q] = (g[q] / (1.0f + expf(-g[q]))) * h[q];
    if (act_h) {
#pragma unroll
        for (int q = 0; q < 4; ++q) act_h[at + (size_t) q] = __bfloat16_as_ushort(__float2bfloat16_rn(h[q]));
    }
    if (y_f32) *reinterpret_cast<float4*>(y_f32 + at) = make_float4(h[0], h[1], h[2], h[3]);
    if (down_suh) hadamard_in(had, lane, h, down_suh + i, down_hi, down_inv, blk, (int) blockIdx.y, (int) gridDim.y);
}

void launch_swiglu(const StqDenseMat& gate, const StqDenseMat& up, uint16_t* act_h, float* y_f32, const uint16_t* down_suh, int T,
                   const StqDecodeScratch& sc, cudaStream_t st) {
    stq_dense_swiglu_kernel<<<wave_grid(gate.rows, T), kWaves * 32, 0, st>>>(
        sc.inner_u, sc.inner_u + (size_t) T * (size_t) gate.rows, gate.svh, up.svh, act_h, y_f32, down_suh,
        reinterpret_cast<__half*>(sc.act_hi), sc.act_inv, (int) gate.rows);
    check_cuda("stq_dense_swiglu");
}

void launch_in(const StqDenseMat& m, const StqDenseMat* also, const void* x, bool x_bf16, int T, const StqDecodeScratch& sc, cudaStream_t st) {
    stq_dense_in_kernel<<<wave_grid((also ? 2 : 1) * m.K, T), kWaves * 32, 0, st>>>(x, x_bf16, m.suh, also ? also->suh : nullptr,
                                                                                   reinterpret_cast<__half*>(sc.act_hi), sc.act_inv, (int) m.K, T);
    check_cuda("stq_dense_in");
}

void launch_rows(const DenseRowsArgs& a, cudaStream_t st) {
    launch_decode(a, st);
    check_cuda("stq_decode");
}

void validate_mat(const StqDenseMat& m, int T, const StqDecodeScratch& sc) {
    if (!m.trellis || !m.suh || !m.svh) throw std::invalid_argument("stq_dense: null matrix pointer");
    if (m.rows <= 0 || m.K <= 0 || m.rows % kHad != 0 || m.K % kHad != 0)
        throw std::invalid_argument("stq_dense: shape not divisible by 128");
    if (m.rate_n < 24 || m.rate_n > 64 || (m.rate_n & 1))
        throw std::invalid_argument("stq_dense: invalid PAIR1 rate_n");
    if (T < 1 || T > 64 || T > sc.max_rows) throw std::invalid_argument("stq_dense: T outside 1..max_rows");
    if (m.K > sc.max_k || m.rows > sc.max_out) throw std::invalid_argument("stq_dense: scratch too small");
}

DenseRowsArgs make_rows_args(const StqDenseMat& m0, const StqDenseMat* m1, int T, const StqDecodeScratch&,
                             float* out_u, const __half* hi, const float* inv) {
    DenseRowsArgs a{};
    a.w0 = reinterpret_cast<const uint32_t*>(m0.trellis);
    a.w1 = m1 ? reinterpret_cast<const uint32_t*>(m1->trellis) : nullptr;
    a.hi = hi;
    a.inv = inv;
    a.out = out_u;
    a.K = (int) m0.K;
    a.rows = (int) m0.rows;
    a.T = T;
    a.n = m0.rate_n;
    a.n_mat = m1 ? 2 : 1;
    return a;
}

// ---- Between two products: one's output Hadamard, the residual, the norm and the next one's input ----------------------

constexpr int kCarryHeld = 8;   // Hadamard blocks a wave holds: rows up to 8,192 wide

struct CarryArgs {
    const float* u;
    const uint16_t* svh;
    float* x;
    const float* post;
    float eps_post;
    const float* norm;
    float eps;
    const uint16_t *suh0, *suh1;
    __half* hi;
    float* inv;
    int K;
};

// A row a block, in registers from the first read to the last write.
__global__ void __launch_bounds__(256) stq_dense_carry_kernel(CarryArgs a) {
    __shared__ float part[8];
    const int t = (int) blockIdx.x, T = (int) gridDim.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = a.K / kHad;
    const WaveHadamard had(lane);
    using Row = float[kCarryHeld][4];
    const auto at = [&](int h) { return (size_t) (8 * h + warp) * kHad + (size_t) (4 * lane); };
    const auto live = [&](int h) { return 8 * h + warp < nb; };
    const auto read = [&](const float* from, Row& v) {
#pragma unroll
        for (int h = 0; h < kCarryHeld; ++h) {
            const float4 b = live(h) ? *reinterpret_cast<const float4*>(from + at(h)) : make_float4(0.f, 0.f, 0.f, 0.f);
            v[h][0] = b.x, v[h][1] = b.y, v[h][2] = b.z, v[h][3] = b.w;
        }
    };
    const auto halves = [&](const uint16_t* from, int h) {
        const uint2 b = live(h) ? *reinterpret_cast<const uint2*>(from + at(h)) : make_uint2(0u, 0u);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&b.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&b.y));
        return make_float4(lo.x, lo.y, hi.x, hi.y);
    };
    const auto inv_rms = [&](const Row& v, float eps) {
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < kCarryHeld; ++h)
#pragma unroll
            for (int q = 0; q < 4; ++q) ss += v[h][q] * v[h][q];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) part[warp] = ss;
        __syncthreads();
        ss = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) ss += part[i];
        __syncthreads();
        return 1.f / sqrtf(ss / (float) a.K + eps);
    };
    Row y, x, w;
    read(a.u + (size_t) t * (size_t) a.K, y);
#pragma unroll
    for (int h = 0; h < kCarryHeld; ++h) {
        const float4 sv = halves(a.svh, h);
        had.quads(y[h]);
        y[h][0] *= had.last * sv.x, y[h][1] *= had.last * sv.y, y[h][2] *= had.last * sv.z, y[h][3] *= had.last * sv.w;
    }
    float* xr = a.x + (size_t) t * (size_t) a.K;
    read(xr, x);
    read(a.post, w);
    const float ip = inv_rms(y, a.eps_post);
#pragma unroll
    for (int h = 0; h < kCarryHeld; ++h) {
#pragma unroll
        for (int q = 0; q < 4; ++q) x[h][q] = fmaf(y[h][q] * ip, w[h][q], x[h][q]);
        if (live(h)) *reinterpret_cast<float4*>(xr + at(h)) = make_float4(x[h][0], x[h][1], x[h][2], x[h][3]);
    }
    read(a.norm, w);
    const float in = inv_rms(x, a.eps);
#pragma unroll
    for (int h = 0; h < kCarryHeld; ++h)
#pragma unroll
        for (int q = 0; q < 4; ++q) x[h][q] *= in * w[h][q];
    for (int m = 0; m < (a.suh1 ? 2 : 1); ++m) {
#pragma unroll
        for (int h = 0; h < kCarryHeld; ++h) {
            const float4 su = halves(m == 0 ? a.suh0 : a.suh1, h);
            float v[4] = {x[h][0] * su.x, x[h][1] * su.y, x[h][2] * su.z, x[h][3] * su.w};
            had.quads(v);
            float mx = 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) mx = fmaxf(mx, fabsf(v[q]));
            mx *= fabsf(had.last);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            if (!live(h)) continue;
            // split128_hi's scale: the largest of 128 to at most 64
            const bool any = mx >= 0x1p-100f;
            const int ex = any ? (int) ((__float_as_uint(mx) >> 23) & 0xff) - 126 : 0, blk = 8 * h + warp;
            const float s = any ? __uint_as_float((uint32_t) (127 + 6 - ex) << 23) * had.last : 0.f;
            const __half2 lo = __floats2half2_rn(v[0] * s, v[1] * s), hi = __floats2half2_rn(v[2] * s, v[3] * s);
            const size_t kt = (size_t) m * (size_t) (a.K >> 4) + (size_t) blk * 8 + (size_t) (lane >> 2);
            *reinterpret_cast<uint2*>(a.hi + (kt * (size_t) T + (size_t) t) * 16 + (size_t) ((lane & 3) * 4)) =
                make_uint2(*reinterpret_cast<const uint32_t*>(&lo), *reinterpret_cast<const uint32_t*>(&hi));
            if (lane == 0)
                a.inv[((size_t) m * (size_t) nb + (size_t) blk) * (size_t) T + (size_t) t] = any ? __uint_as_float((uint32_t) (127 + ex - 6) << 23) : 0.f;
        }
    }
}

void launch_gate_up(const StqDenseMat& gate, const StqDenseMat& up, int T, const StqDecodeScratch& sc, cudaStream_t st) {
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    // gate and up share a launch where they share the rate
    if (gate.rate_n == up.rate_n) {
        launch_rows(make_rows_args(gate, &up, T, sc, sc.inner_u, hi, sc.act_inv), st);
        return;
    }
    launch_rows(make_rows_args(gate, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    launch_rows(make_rows_args(up, nullptr, T, sc, sc.inner_u + (size_t) T * (size_t) gate.rows, hi + (size_t) T * (size_t) gate.K,
                               sc.act_inv + (size_t) T * (size_t) (gate.K / kHad)),
                st);
}

}  // namespace

size_t stq_decode_scratch_bytes(int rows, int64_t max_k, int64_t max_out) {
    Carve c;
    StqDecodeScratch s;
    carve_decode(c, s, rows, max_k, max_out);
    return c.at;
}

void stq_decode_scratch_init(StqDecodeScratch& s, void* base, int rows, int64_t max_k, int64_t max_out) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_decode(c, s, rows, max_k, max_out);
}

size_t stq_prompt_scratch_bytes(int rows, int64_t max_e, int64_t max_f) {
    Carve c;
    StqPromptScratch s;
    carve_prompt(c, s, rows, max_e, max_f);
    return c.at;
}

void stq_prompt_scratch_init(StqPromptScratch& s, void* base, int rows, int64_t max_e, int64_t max_f) {
    Carve c{reinterpret_cast<uintptr_t>(base), 0};
    carve_prompt(c, s, rows, max_e, max_f);
}

void stq_dense_prepare_device() {
    // cache the current device's SM count before a capture
    (void) current_device_sm_count();
}

void stq_dense_in(const StqDenseMat& m, const void* x, bool x_bf16, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    launch_in(m, nullptr, x, x_bf16, T, sc, static_cast<cudaStream_t>(stream));
}

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    stq_dense_in(m, x, x_bf16, T, sc, stream);
    stq_dense_gemm_prepped(m, y, ld_y, T, sc, stream);
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    launch_in(gate, &up, x, x_bf16, T, sc, st);
    launch_gate_up(gate, up, T, sc, st);
    launch_swiglu(gate, up, act_h, y_f32, nullptr, T, sc, st);
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up shape or scratch mismatch");
    launch_in(gate, &up, x, x_bf16, T, sc, static_cast<cudaStream_t>(stream));
    stq_dense_mlp_rows(gate, up, down, T, sc, stream);
    stq_dense_out(down, y, ld_y, T, sc, stream);
}

void stq_dense_rows(const StqDenseMat& m, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, reinterpret_cast<__half*>(sc.act_hi), sc.act_inv),
                static_cast<cudaStream_t>(stream));
}

void stq_dense_mlp_rows(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, int T, const StqDecodeScratch& sc,
                        void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp_rows: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    launch_gate_up(gate, up, T, sc, st);
    launch_swiglu(gate, up, nullptr, nullptr, down.suh, T, sc, st);
    stq_dense_rows(down, T, sc, stream);
}

void stq_dense_out(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    stq_dense_out_kernel<<<wave_grid(m.rows, T), kWaves * 32, 0, static_cast<cudaStream_t>(stream)>>>(sc.inner_u, m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out");
}

void stq_dense_carry(const StqDenseMat& from, float* x, const float* post, float eps_post, const float* norm, float eps,
                     const StqDenseMat& to, const StqDenseMat* also, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    if (from.rows != to.K || (also && also->K != to.K) || to.K > 8 * kCarryHeld * kHad || (also ? 2 : 1) * to.K > sc.max_k || T > sc.max_rows)
        throw std::invalid_argument("stq_dense_carry: shape or scratch mismatch");
    bk::launch_pdl(stq_dense_carry_kernel, dim3((unsigned) T), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   CarryArgs{sc.inner_u, from.svh, x, post, eps_post, norm, eps, to.suh, also ? also->suh : nullptr,
                             reinterpret_cast<__half*>(sc.act_hi), sc.act_inv, (int) to.K});
    check_cuda("stq_dense_carry");
}

void stq_dense_gemm_prepped(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc,
                            void* stream) {
    if (T <= 0) return;
    stq_dense_rows(m, T, sc, stream);
    stq_dense_out(m, y, ld_y, T, sc, stream);
}

}  // namespace wavefire::models::museglimmer
