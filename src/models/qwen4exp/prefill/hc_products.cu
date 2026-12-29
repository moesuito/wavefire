// src/models/qwen4exp/prefill/hc_products.cu - the two int8 products of a hyper-connection read over a prompt chunk, for a bottleneck of
// 256: the normed streams [T][D] down to it, through the SiLU, and up to the gates that mix the four streams into one row.
//   hc_down_q    a block has every row of the matrix, so the streams enter shared memory once, and a token's whole bottleneck,
//                so its int8 image is written there and then: no FP32 rows between the products.
//   hc_up_mix_q  128 tokens x 64 columns of all four streams a block; the mix is gr_mix_r's arithmetic.
// Both give the bits of the general path (i8::gemm, gr_silu_q, gr_up_mix_q).
#include "wavefire/kernels/sigmoid.cuh"
#include "wavefire/models/qwen4exp/prefill/kernels.hpp"
#include "wavefire/models/qwen4exp/shape.hpp"
#include "wavefire/kernels/bf16_bits.hpp"
#include "wavefire/log.hpp"
#include "wavefire/prefill/i8_rows.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace wavefire::prefill {
namespace {

using v2i = int32_t __attribute__((ext_vector_type(2)));
using v4i = int32_t __attribute__((ext_vector_type(4)));
using v8i = int32_t __attribute__((ext_vector_type(8)));
constexpr int HC = 4, LR = 256, kTokens = 128, kRows = 256, kThreads = 512;   // a wave for every 32 tokens x 64 rows

__device__ __forceinline__ void shared_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}

struct Tile {
    alignas(16) int8_t a[kTokens * 64], w[kRows * 64];
};
// The product of a block, 64 of K a step. `row_a(r)` and `row_w(r)`: where row r of the block's operands starts. A 64-byte row's
// 16-byte parts lie XORed by the row against bank conflicts. The wave's rows are first + 16 j, `stride` rows apart.
struct Lane {
    int tid, wave, wm, wn, l_r, l_h;
    __device__ __forceinline__ Lane() {
        tid = (int) threadIdx.x, wave = tid >> 5, wm = wave >> 2, wn = wave & 3, l_r = tid & 15, l_h = tid >> 4 & 1;
    }
};
template <typename A, typename W>
__device__ __forceinline__ void product(Tile& sm, const Lane& at, int K, A row_a, W row_w, int first, int stride, v8i (&acc)[2][4]) {
    const int row = at.tid >> 2, part = at.tid & 3, z = (row >> 1) & 3, sub = (part & 1) << 3;
    const int to0 = row * 64 + (((part >> 1) ^ z) << 4) + sub, to1 = row * 64 + (((2 + (part >> 1)) ^ z) << 4) + sub;
    const int8_t* pa = row_a(row) + part * 16;
    const int8_t* pw[2] = {row_w(row) + part * 16, row_w(row + 128) + part * 16};
    uint4 la, lw[2];
    const auto load = [&](int k) {
        la = *reinterpret_cast<const uint4*>(pa + k);
#pragma unroll
        for (int j = 0; j < 2; ++j) lw[j] = *reinterpret_cast<const uint4*>(pw[j] + k);
    };
    const auto store = [&] {
        const auto put = [&](int8_t* rows, const uint4& v) {
            *reinterpret_cast<uint2*>(rows + to0) = make_uint2(v.x, v.y);
            *reinterpret_cast<uint2*>(rows + to1) = make_uint2(v.z, v.w);
        };
        put(sm.a, la);
#pragma unroll
        for (int j = 0; j < 2; ++j) put(sm.w + j * 128 * 64, lw[j]);
    };
    const int lz = (at.l_r >> 1) & 3;   // 16 and 64 rows further the pattern is the same
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i >> 2][i & 3] = {0, 0, 0, 0, 0, 0, 0, 0};
    const auto half = [&](int p) {
        const int off = ((at.l_h * 2 + p) ^ lz) << 4;
        v4i a[2], b[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) a[i] = *reinterpret_cast<const v4i*>(sm.a + (at.wm * 32 + i * 16 + at.l_r) * 64 + off);
#pragma unroll
        for (int j = 0; j < 4; ++j) b[j] = *reinterpret_cast<const v4i*>(sm.w + (first + j * stride + at.l_r) * 64 + off);
#pragma unroll
        for (int h = 0; h < 4; h += 2)
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, v2i{a[i][h], a[i][h + 1]}, true, v2i{b[j][h], b[j][h + 1]}, acc[i][j], false);
    };
    load(0);
    store();
    shared_barrier();
#pragma unroll 1
    for (int k = 64;; k += 64) {   // the next step's loads run beside this one's products
        if (k < K) load(k);
        __builtin_amdgcn_sched_barrier(0);
        half(0);
        half(1);
        if (k >= K) break;
        shared_barrier();
        store();
        shared_barrier();
    }
}

__global__ void __launch_bounds__(kThreads) hc_down_q_kernel(const int8_t* __restrict__ xq, const float* __restrict__ xs, int D,
                                                             const int8_t* __restrict__ w, const float* __restrict__ ws,
                                                             int8_t* __restrict__ lq, float* __restrict__ ls, int T) {
    __shared__ Tile sm;
    __shared__ float top[kTokens][4];
    const Lane at;
    const int m0 = (int) blockIdx.x * kTokens;
    v8i acc[2][4];
    product(sm, at, D, [&](int r) { return xq + (size_t) min(m0 + r, T - 1) * (size_t) D; }, [&](int r) { return w + (size_t) r * (size_t) D; },
            at.wn * 64, 16, acc);
    float v[2][8][4], s[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = ws[at.wn * 64 + j * 16 + at.l_r];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = at.wm * 32 + i * 16 + at.l_h * 8 + r;
            const float as = xs[min(m0 + row, T - 1)];
            float mx = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = (float) acc[i][j][r] * as * s[j] / (float) HC;
                v[i][r][j] = kernels::f32_from_bf16(kernels::bf16_from_f32(kernels::silu(x)));
                mx = fmaxf(mx, fabsf(v[i][r][j]));
            }
#pragma unroll
            for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
            if (at.l_r == 0) top[row][at.wn] = mx;
        }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = at.wm * 32 + i * 16 + at.l_h * 8 + r, t = m0 + row;
            const float4 m4 = *reinterpret_cast<const float4*>(top[row]);
            const float mx = fmaxf(fmaxf(m4.x, m4.y), fmaxf(m4.z, m4.w)), inv = i8::row_inv(mx);
            if (t < T) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lq[(size_t) t * LR + at.wn * 64 + j * 16 + at.l_r] = i8::code(v[i][r][j], inv);
                if (at.wn == 0 && at.l_r == 0) ls[t] = i8::row_scale(mx);
            }
        }
}

template <bool F32, bool BF16>
__global__ void __launch_bounds__(kThreads) hc_up_mix_q_kernel(const int8_t* __restrict__ lq, const float* __restrict__ ls,
                                                               const int8_t* __restrict__ wq, const float* __restrict__ ws,
                                                               const uint16_t* __restrict__ R, const float* __restrict__ rs,
                                                               const float* __restrict__ w, float* __restrict__ mixed,
                                                               uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h, int T, int N) {
    constexpr int ND = kRows / HC;   // columns a block
    __shared__ Tile sm;
    const Lane at;
    const int m0 = (int) blockIdx.y * kTokens, d0 = (int) blockIdx.x * ND;
    v8i acc[2][4];   // [16 tokens][stream]
    product(sm, at, LR, [&](int r) { return lq + (size_t) min(m0 + r, T - 1) * LR; },
            [&](int r) { return wq + (size_t) ((r / ND) * N + d0 + r % ND) * LR; }, at.wn * 16, ND, acc);
    const int d = d0 + at.wn * 16 + at.l_r;
    float wv[HC], sw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) wv[c] = w[c * N + d], sw[c] = ws[c * N + d];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int t = m0 + at.wm * 32 + i * 16 + at.l_h * 8 + r;
            if (t >= T) continue;
            const float sa = ls[t];
            const float4 r4 = *reinterpret_cast<const float4*>(rs + (size_t) t * HC);
            const float rsc[HC] = {r4.x, r4.y, r4.z, r4.w};
            const uint16_t* row = R + (size_t) t * (size_t) (HC * N) + d;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float g = (float) acc[i][c][r] * sa * sw[c];
                s = fmaf(kernels::f32_from_bf16(row[c * N]) * rsc[c] * wv[c], kernels::sigmoid(g), s);
            }
            s /= (float) HC;
            const size_t to = (size_t) t * (size_t) N + d;
            if constexpr (F32) mixed[to] = s;
            if constexpr (BF16) mixed16[to] = kernels::bf16_from_f32(s);
            mixed_h[to] = __half_as_ushort(__float2half_rn(s));
        }
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        log::error("wavefire", "prefill %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool hc_products_fit() {
    const auto& s = models::qwen4exp::active_shape();
    return s.lr == LR && s.embd % (kRows / HC) == 0;
}
void hc_down_q(const int8_t* xq, const float* xs, const int8_t* w, const float* ws, int8_t* lq, float* ls, int64_t T, void* stream) {
    if (T <= 0) return;
    hc_down_q_kernel<<<(unsigned) ((T + kTokens - 1) / kTokens), kThreads, 0, (cudaStream_t) stream>>>(xq, xs, models::qwen4exp::active_shape().embd * HC, w, ws, lq,
                                                                                                      ls, (int) T);
    check("hc_down_q");
}
void hc_up_mix_q(const int8_t* lq, const float* ls, const int8_t* wq, const float* ws, const uint16_t* R, const float* rs, const float* w_norm,
                 float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    if (T <= 0) return;
    const int N = models::qwen4exp::active_shape().embd;
    const auto run = [&]<bool F32, bool BF16>() {
        hc_up_mix_q_kernel<F32, BF16><<<dim3((unsigned) (N * HC / kRows), (unsigned) ((T + kTokens - 1) / kTokens)), kThreads, 0, (cudaStream_t) stream>>>(
            lq, ls, wq, ws, R, rs, w_norm, mixed, mixed16, mixed_h, (int) T, N);
    };
    if (mixed) mixed16 ? run.template operator()<true, true>() : run.template operator()<true, false>();
    else mixed16 ? run.template operator()<false, true>() : run.template operator()<false, false>();
    check("hc_up_mix_q");
}

}  // namespace wavefire::prefill
