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

// ---- Stage 1: input Hadamard-128 + per-128-block FP16 scaling (single matrix or dual gate+up) ------------------------

__device__ __forceinline__ void dense_in_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                               const void* x, bool x_bf16, const uint16_t* suh0, const uint16_t* suh1,
                                               __half* hi, float* inv, int K, int T) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int nb = K / kHad;
    const int m = (int) bx / nb, b = (int) bx % nb;
    const int t = (int) by, i = b * kHad + (int) tx;
    const uint16_t* suh = m == 0 ? suh0 : suh1;
    const float xv = load_act(x, x_bf16, (size_t) t * (size_t) K + (size_t) i);
    const float sv = __half2float(__ushort_as_half(suh[i]));
    const float v = fwht128(xv * sv, sm, (int) tx);
    split128_hi(v, smax, hi, inv, m, t, T, K, b, tx);
}

__global__ void __launch_bounds__(kHad) stq_dense_in_kernel(const void* x, bool x_bf16, const uint16_t* suh0,
                                                            const uint16_t* suh1, __half* hi, float* inv,
                                                            int K, int T) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_in_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, x, x_bf16, suh0, suh1, hi, inv, K, T);
}

// ---- Stage 3: output Hadamard-128 * svh (Store, SwiGLU, or fused SwiGLU + down input Hadamard/scale) -----------------

__device__ __forceinline__ void dense_out_stage(unsigned bx, unsigned by, unsigned tx, float* sm,
                                                const float* u, const uint16_t* svh, float* y, int rows, int64_t ld_y) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const float v = fwht128(u[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx);
    y[(size_t) t * (size_t) ld_y + (size_t) i] = v * __half2float(__ushort_as_half(svh[i]));
}

__global__ void __launch_bounds__(kHad) stq_dense_out_kernel(const float* u, const uint16_t* svh, float* y, int rows,
                                                             int64_t ld_y) {
    __shared__ float sm[kHad];
    dense_out_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, u, svh, y, rows, ld_y);
}

__device__ __forceinline__ void dense_swiglu_stage(unsigned bx, unsigned by, unsigned tx, float* sm, float* smax,
                                                   const float* ug, const float* uu, const uint16_t* svh_g,
                                                   const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                   const uint16_t* down_suh, __half* down_hi, float* down_inv,
                                                   int rows) {
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const int t = (int) by, i = (int) bx * kHad + (int) tx;
    const float gv = fwht128(ug[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx) * __half2float(__ushort_as_half(svh_g[i]));
    const float uv = fwht128(uu[(size_t) t * (size_t) rows + (size_t) i], sm, (int) tx) * __half2float(__ushort_as_half(svh_u[i]));
    const float h = (gv / (1.0f + expf(-gv))) * uv;
    if (act_h) act_h[(size_t) t * (size_t) rows + (size_t) i] = __bfloat16_as_ushort(__float2bfloat16_rn(h));
    if (y_f32) y_f32[(size_t) t * (size_t) rows + (size_t) i] = h;
    if (down_suh) {
        const float dv = fwht128(h * __half2float(__ushort_as_half(down_suh[i])), sm, (int) tx);
        split128_hi(dv, smax, down_hi, down_inv, 0, t, (int) gridDim.y, rows, (int) bx, tx);
    }
}

__global__ void __launch_bounds__(kHad) stq_dense_swiglu_kernel(const float* ug, const float* uu, const uint16_t* svh_g,
                                                                const uint16_t* svh_u, uint16_t* act_h, float* y_f32,
                                                                const uint16_t* down_suh, __half* down_hi,
                                                                float* down_inv, int rows) {
    __shared__ float sm[kHad];
    __shared__ float smax[4];
    dense_swiglu_stage(blockIdx.x, blockIdx.y, threadIdx.x, sm, smax, ug, uu, svh_g, svh_u, act_h, y_f32, down_suh,
                       down_hi, down_inv, rows);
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

void stq_dense_gemm(const StqDenseMat& m, const void* x, bool x_bf16, float* y, int64_t ld_y, int T,
                    const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (m.K / kHad), (unsigned) T), dim3(kHad), 0, st, x, x_bf16,
                   m.suh, m.suh, hi, sc.act_inv, (int) m.K, T);
    check_cuda("stq_dense_in");
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out");
}

void stq_dense_swiglu(const StqDenseMat& gate, const StqDenseMat& up, const void* x, bool x_bf16, uint16_t* act_h,
                      float* y_f32, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_swiglu: gate/up shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_gu");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    launch_gate_up(gate, up, T, sc, st);
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                   uu, gate.svh, up.svh, act_h, y_f32, nullptr, nullptr, nullptr, (int) gate.rows);
    check_cuda("stq_dense_swiglu");
}

void stq_dense_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down, const void* x, bool x_bf16,
                   float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    validate_mat(gate, T, sc);
    validate_mat(up, T, sc);
    validate_mat(down, T, sc);
    if (gate.rows != up.rows || gate.K != up.K || down.K != gate.rows || 2 * gate.K > sc.max_k)
        throw std::invalid_argument("stq_dense_mlp: gate/up/down shape or scratch mismatch");
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    bk::launch_pdl(stq_dense_in_kernel, dim3((unsigned) (2 * (gate.K / kHad)), (unsigned) T), dim3(kHad), 0, st, x,
                   x_bf16, gate.suh, up.suh, hi, sc.act_inv, (int) gate.K, T);
    check_cuda("stq_dense_in_mlp");
    float* ug = sc.inner_u;
    float* uu = sc.inner_u + (size_t) T * (size_t) gate.rows;
    launch_gate_up(gate, up, T, sc, st);
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, ug,
                   uu, gate.svh, up.svh, nullptr, nullptr, down.suh, hi, sc.act_inv, (int) gate.rows);
    check_cuda("stq_dense_swiglu_down_in");
    launch_rows(make_rows_args(down, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (down.rows / kHad), (unsigned) T), dim3(kHad), 0, st,
                   sc.inner_u, down.svh, y, (int) down.rows, ld_y);
    check_cuda("stq_dense_down_out");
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
    bk::launch_pdl(stq_dense_swiglu_kernel, dim3((unsigned) (gate.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   sc.inner_u + (size_t) T * (size_t) gate.rows, gate.svh, up.svh, nullptr, nullptr, down.suh,
                   reinterpret_cast<__half*>(sc.act_hi), sc.act_inv, (int) gate.rows);
    check_cuda("stq_dense_swiglu_down_in");
    stq_dense_rows(down, T, sc, stream);
}

void stq_dense_out(const StqDenseMat& m, float* y, int64_t ld_y, int T, const StqDecodeScratch& sc, void* stream) {
    if (T <= 0) return;
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, static_cast<cudaStream_t>(stream),
                   sc.inner_u, m.svh, y, (int) m.rows, ld_y);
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
    validate_mat(m, T, sc);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    __half* hi = reinterpret_cast<__half*>(sc.act_hi);
    launch_rows(make_rows_args(m, nullptr, T, sc, sc.inner_u, hi, sc.act_inv), st);
    bk::launch_pdl(stq_dense_out_kernel, dim3((unsigned) (m.rows / kHad), (unsigned) T), dim3(kHad), 0, st, sc.inner_u,
                   m.svh, y, (int) m.rows, ld_y);
    check_cuda("stq_dense_out_prepped");
}

}  // namespace wavefire::models::museglimmer
