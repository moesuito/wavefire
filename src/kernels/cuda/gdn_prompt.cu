// src/kernels/cuda/gdn_prompt.cu - the prompt path's GDN (include/wavefire/kernels/gdn_prompt.hpp): gates, conv, and the
// gated delta rule in chunks of 16 tokens on the tensor cores.
// Per chunk and key head, gdn_prepare_kernel convolves q/k and builds the L2-normalized BF16 q/k packet, and per value
// head the within-chunk solve (I + L)^-1 diag(beta), the decayed q.k products and the cumulative decays;
// gdn_chunk_kernel then convolves the values and carries the FP32 state across the chunks: prediction K S and history
// Q S (TF32 / BF16 MMA), the residual through the solve, the output, and S = decay S + K^T diag(suffix) Delta.
// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "wavefire/kernels/sigmoid.cuh"
#include "wavefire/kernels/gdn_prompt.hpp"
#include "wavefire/prefill/i8_rows.cuh"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "wavefire/log.hpp"
#include "wavefire/core/diag.hpp"

namespace wavefire::kernels {
namespace {

constexpr int S = 128, HK = 16;
// the value-head counts this file runs, and the qkv channels they give
template <int HV> __host__ __device__ constexpr int conv_channels() { return 2 * HK * S + HV * S; }
constexpr int CK = 16;     // tokens per chunk
constexpr int NTH = 256;   // threads of the prepare kernel
constexpr float kLog2E = 1.4426950408889634f;

// q/k of one key head and chunk; shared by the key head's value heads
struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i).
struct alignas(256) Control {
    uint16_t solve[CK * CK], mqk[CK * CK];   // FP16, [row][column]
    float prefix[CK];   // exp(G_i)
    float suffix[CK];   // exp(G_last - G_i)
    uint32_t pad[32];
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 1280, "packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }

__device__ __forceinline__ float ex2(float x) { return exp2f(x); }
__device__ __forceinline__ uint16_t f16(float v) { return __half_as_ushort(__float2half_rn(v)); }
// Two finite values as BF16 in a word, to nearest even.
__device__ __forceinline__ uint32_t bf16_pair(float a, float b) {
    const uint32_t x = __float_as_uint(a), y = __float_as_uint(b);
    return __builtin_amdgcn_perm(y + 0x7fffu + (y >> 16 & 1u), x + 0x7fffu + (x >> 16 & 1u), 0x07060302u);
}
// FP32 or BF16 activations (a dense prompt chunk passes BF16 rows, a caller on the FP32 path FP32)
__device__ __forceinline__ float ld1(const float* p) { return *p; }
__device__ __forceinline__ float ld1(const __nv_bfloat16* p) { return __bfloat162float(*p); }

// The 4-tap causal conv + SiLU of one channel at token t from its inputs t-3 .. t (the history before the call's first
// token), rounded as the activations are stored: the conv runs inside the kernels that read its output.
__device__ __forceinline__ float round_as(float v, const float*) { return v; }
__device__ __forceinline__ float round_as(float v, const __nv_bfloat16*) { return __bfloat162float(__float2bfloat16_rn(v)); }
template <class In>
__device__ __forceinline__ float conv_silu(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return round_as(silu(s), (const In*) nullptr);
}

template <int G> struct PrepareShared {
    QkChunk qk;
    Control control[G];
    float gram[2][CK * CK];   // K K^T and Q K^T before the decays
    float prefix[G][CK];
    float beta[G][CK];
    alignas(16) float lower[G][CK * CK];
    float sumsq[NTH / 32][CK];   // the q (warps 0 .. 3) and k (4 .. 7) rows' squares, per warp
};

// Block (chunk, key head): a thread per q/k channel of the head for the conv and norm.  The q/k conv, norm and Gram
// products once per key head, then the control of each of its value heads (qh, qh + 16, ...).
template <class In, int HV>
__global__ void __launch_bounds__(NTH, 2) gdn_prepare_kernel(const float* __restrict__ hist, const In* __restrict__ qkv,
                                                             const float* __restrict__ conv_w,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float eps, int T,
                                                             QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
    constexpr int C = conv_channels<HV>(), G = HV / HK;
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = chunk * CK, length = min(CK, T - start);
    // the conv: thread = channel (q for warps 0 .. 3, k for 4 .. 7), sliding down the chunk's rows
    const int col = tid & (S - 1), ch = (tid < S ? 0 : HK * S) + qh * S + col;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    const auto input = [&](int t) { return t >= 0 ? ld1(qkv + (int64_t) t * C + ch) : hist[ch * 3 + t + 3]; };
    float x0 = input(start - 3), x1 = input(start - 2), x2 = input(start - 1), v[CK];
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        const float x = r < length ? ld1(qkv + (int64_t) (start + r) * C + ch) : 0.0f;
        v[r] = r < length ? conv_silu<In>(x0, x1, x2, x, w) : 0.0f;
        x0 = x1; x1 = x2; x2 = x;
    }
    // each row's L2 norm over the head's 128 channels: warp sums, then the four warps of q (k)
#pragma unroll
    for (int r = 0; r < CK; ++r) {
        float sq = v[r] * v[r];
            {
                const uint32_t u = __float_as_uint(sq);
                sq += __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
                sq += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sq), 0x168, 0xf, 0xf, true));
                sq += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sq), 0x164, 0xf, 0xf, true));
                sq += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sq), 0x162, 0xf, 0xf, true));
                sq += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sq), 0x161, 0xf, 0xf, true));
            }
        if (lane == 0) sm.sumsq[warp][r] = sq;
    }
    __syncthreads();
    {
        const int w0 = tid < S ? 0 : 4;
        __nv_bfloat16* dst = tid < S ? sm.qk.q : sm.qk.k;
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            const float inv = rsqrtf(sm.sumsq[w0][r] + sm.sumsq[w0 + 1][r] + sm.sumsq[w0 + 2][r] + sm.sumsq[w0 + 3][r] + eps);
            dst[vector_index(r, col)] = __float2bfloat16_rn(v[r] * inv);
        }
    }
    if (tid < 32)
#pragma unroll
        for (int j = 0; j < G; ++j) sm.control[j].pad[tid] = 0;
    __syncthreads();
    // Run three independent phases concurrently after sm.qk is ready (#4023):
    //   warps 0..1: K K^T and Q K^T into sm.gram
    //   warps 2..3 (first CK*G lanes): gate/beta loads and cumulative decays
    //   warps 4..7: stream sm.qk to qk_out
    const int chunks = (T + CK - 1) / CK;
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.qk.k : sm.qk.q;
        using v8bf16 = short __attribute__((ext_vector_type(8)));
        using v8f32  = float  __attribute__((ext_vector_type(8)));
        const int l_row = lane & 15;
        const int l_hk  = (lane >> 4) * 8;
        v8f32 acc = {0,0,0,0,0,0,0,0};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            const v8bf16 va = *reinterpret_cast<const v8bf16*>(a + vector_index(l_row, off + l_hk));
            const v8bf16 vb = *reinterpret_cast<const v8bf16*>(sm.qk.k + vector_index(l_row, off + l_hk));
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sm.gram[warp][(l_hk + i) * CK + l_row] = acc[i];
    } else if (tid < 64 + CK * G) {
        // the decays of value head qh + 16 j, lanes 16 j .. 16 j + 15
        const int dtid = tid - 64, dwarp = dtid >> 5;
        const int j = dtid / CK, i = dtid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * dwarp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        sm.control[j].prefix[i] = ex2(g * kLog2E);
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2((last - g) * kLog2E);
    } else if (tid >= 128) {
        uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.qk);
#pragma unroll
        for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
    }
    __syncthreads();
    for (int e = tid; e < G * CK * CK; e += NTH) {
        const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
        // no exponential above the diagonal: the gate sums can be large negatives
        const float decay = r >= c ? ex2((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E) : 0.0f;
        const float kk = r >= c ? sm.gram[0][r * CK + c] * decay : 0.0f;
        sm.lower[j][r * CK + c] = r > c ? sm.beta[j][r] * kk : 0.0f;
        sm.control[j].mqk[r * CK + c] = f16(r >= c ? sm.gram[1][r * CK + c] * decay : 0.0f);
    }
    __syncthreads();
    // forward substitution for (I + L)^-1, wave j for value head j: a lane has a column, so its earlier rows are its own registers.
    // Waves G..7 write what is ready of the packets meanwhile.
    constexpr int CW = (int) (sizeof(Control) / 16);
    constexpr int SW = (int) (sizeof(sm.control[0].solve) / 16);
    constexpr int TW = CW - SW;
    if (warp < G) {
        const int c = lane & 15;
        const float4* lower = reinterpret_cast<const float4*>(sm.lower[warp]);
        float x[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float v = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int q = 0; q * 4 < r; ++q) {
                const float4 l4 = lower[r * (CK / 4) + q];
                const float l[4] = {l4.x, l4.y, l4.z, l4.w};
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (q * 4 + j < r) v = fmaf(-l[j], x[q * 4 + j], v);
            }
            x[r] = v;
        }
        const float beta_c = sm.beta[warp][c];
        if (lane < 16)
#pragma unroll
            for (int r = 0; r < CK; ++r) sm.control[warp].solve[r * CK + c] = f16(x[r] * beta_c);
    } else {
        for (int e = tid - G * 32; e < G * TW; e += NTH - G * 32) {
            const int j = e / TW, w = SW + (e % TW);
            reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
                reinterpret_cast<const uint4*>(&sm.control[j])[w];
        }
    }
    __syncthreads();
    for (int e = tid; e < G * SW; e += NTH) {
        const int j = e / SW, w = e % SW;
        reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
            reinterpret_cast<const uint4*>(&sm.control[j])[w];
    }
}

// ---------------------------------------------------------------- the recurrence
// Block (value head): a wave for 16 of its columns, whose 128 key rows of the state stay in its matrix sums from the
// first chunk to the last. A lane holds one column and half the rows of every 16 x 16 product it takes part in, and that is how
// the next product wants them: from the prediction to the state's update nothing but the packets goes through shared memory.
//   pred  = K S, hist = Q S             BF16
//   delta = solve (v - prefix pred)     FP16, each column under a power of two
//   y     = prefix hist + mqk delta     FP16, the same
//   S     = decay S + K' (suffix delta) BF16
// The decays collect in one factor, S = s (st), so a chunk does not touch every value of the state for them.
template <class In> struct alignas(16) Stage {
    __nv_bfloat16 q[CK * S], k[CK * S];   // [token][dim], vector_index
    uint16_t kt[S * CK];                  // k turned: [dim][token]
    uint16_t solve[CK * CK], mqk[CK * CK];
    float prefix[CK], suffix[CK];
    In value[CK * S];                     // the head's conv inputs, [token][column], value_index
};
constexpr int kChunkThreads = 2 * S;
constexpr int kPacketVecs = 2 * CK * S * 2 / 16, kControlVecs = (2 * CK * CK * 2 + 2 * CK * 4) / 16;
// a wave's reads of 8 rows x its 16 columns spread over the banks
__device__ __forceinline__ int value_index(int row, int col) { return row * S + (col ^ ((row & 3) * 8)); }

template <class In, int HV>
__global__ void __launch_bounds__(kChunkThreads) gdn_chunk_kernel(
    float* __restrict__ state, const float* __restrict__ hist, const In* __restrict__ qkv,
    const float* __restrict__ conv_w, const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
    __nv_bfloat16* __restrict__ y, int T) {
    using v8b = short __attribute__((ext_vector_type(8)));
    using v8h = _Float16 __attribute__((ext_vector_type(8)));
    using v8f = float __attribute__((ext_vector_type(8)));
    static_assert(sizeof(In) == 2, "BF16 rows");
    constexpr int NT = kChunkThreads, MT = S / 16, C = conv_channels<HV>(), kVec = 8;   // values in 16 bytes
    constexpr int NQ = kPacketVecs / NT, NC = (kControlVecs + NT - 1) / NT, NV = CK * S / kVec / NT;
    static_assert(kPacketVecs % NT == 0 && NV * NT * kVec == CK * S, "a thread's share of a stage");
    __shared__ Stage<In> stage[2];
    const int tid = threadIdx.x, lane = tid & 31, l_col = lane & 15, half = (lane >> 4) * 8;
    const int head = blockIdx.x, col = (tid >> 5) * 16 + l_col, v_off = head * S + col;
    const int chunks = (T + CK - 1) / CK;
    const size_t rs = (size_t) HV * S;
    const auto shared_barrier = [] {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    v8f st[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) st[m][i] = state[(size_t) (m * 16 + half + i) * rs + v_off];
    float s = 1.f;
    const int ch = 2 * HK * S + v_off;
    const float4 wv = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float w[4] = {wv.x, wv.y, wv.z, wv.w};
    float h0 = hist[ch * 3 + 0], h1 = hist[ch * 3 + 1], h2 = hist[ch * 3 + 2];

    const uint4* from_qk = reinterpret_cast<const uint4*>(qk + (int64_t) (head % HK) * chunks);
    const uint4* from_ctl = reinterpret_cast<const uint4*>(ctl + (int64_t) head * chunks);
    const In* from_v = qkv + 2 * HK * S + head * S;
    uint4 rq[NQ], rc[NC], rv[NV];
    // No branch: at one, the compiler waits for the loads it finds in flight. What lies past the packet or the chunk's last
    // token is read from its last place and not used.
    const auto load = [&](int c) {
#pragma unroll
        for (int i = 0; i < NQ; ++i) rq[i] = from_qk[(size_t) c * (sizeof(QkChunk) / 16) + tid + i * NT];
#pragma unroll
        for (int i = 0; i < NC; ++i)
            rc[i] = from_ctl[(size_t) c * (sizeof(Control) / 16) + min(tid + i * NT, kControlVecs - 1)];
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int e = tid + i * NT, t = min(c * CK + e / (S / kVec), T - 1);
            rv[i] = *reinterpret_cast<const uint4*>(from_v + (int64_t) t * C + e % (S / kVec) * kVec);
        }
    };
    const auto store = [&](Stage<In>& sg) {
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            const int e = tid + i * NT;
            reinterpret_cast<uint4*>(sg.q)[e] = rq[i];   // q, then k
            if (e >= kPacketVecs / 2) {
                const int row = (e - kPacketVecs / 2) / (S / kVec), at = (e % (S / kVec)) * kVec ^ (row * 8 & (S - 1));   // vector_index undone
                const uint32_t v[4] = {rq[i].x, rq[i].y, rq[i].z, rq[i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sg.kt[(at + 2 * j) * CK + row] = (uint16_t) v[j];
                    sg.kt[(at + 2 * j + 1) * CK + row] = (uint16_t) (v[j] >> 16);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NC; ++i)
            reinterpret_cast<uint4*>(sg.solve)[min(tid + i * NT, kControlVecs - 1)] = rc[i];
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            const int e = tid + i * NT;
            *reinterpret_cast<uint4*>(sg.value + value_index(e / (S / kVec), e % (S / kVec) * kVec)) = rv[i];
        }
    };
    const auto bf16_of = [](const float (&v)[8]) {
        uint32_t u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = bf16_pair(v[2 * i], v[2 * i + 1]);
        v8b r;
        __builtin_memcpy(&r, u, 16);
        return r;
    };

    if (chunks > 0) {
        load(0);
        store(stage[0]);
        shared_barrier();
    }
#pragma unroll 1
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const Stage<In>& sg = stage[chunk & 1];
        load(min(chunk + 1, chunks - 1));   // beside this chunk's products
        __builtin_amdgcn_sched_barrier(0);
        v8f pred = {0, 0, 0, 0, 0, 0, 0, 0}, out = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float sv[8] = {st[m][0], st[m][1], st[m][2], st[m][3], st[m][4], st[m][5], st[m][6], st[m][7]};
            const v8b sb = bf16_of(sv);
            pred = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(*reinterpret_cast<const v8b*>(sg.k + vector_index(l_col, m * 16 + half)), sb, pred);
            out = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(*reinterpret_cast<const v8b*>(sg.q + vector_index(l_col, m * 16 + half)), sb, out);
        }
        // the values through the conv, less what the state says of them
        float x[11];
#pragma unroll
        for (int i = 0; i < 3; ++i) x[i] = half ? ld1(sg.value + value_index(5 + i, col)) : i == 0 ? h0 : i == 1 ? h1 : h2;
        float r[8], prefix[8], mx = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[3 + i] = ld1(sg.value + value_index(half + i, col));
            prefix[i] = sg.prefix[half + i] * s;
            const float v = conv_silu<In>(x[i], x[i + 1], x[i + 2], x[i + 3], w), in = min(max(T - chunk * CK - half - i, 0), 1);   // 0 past the end
            r[i] = in * v - prefix[i] * pred[i];
            mx = fmaxf(mx, fabsf(r[i]));
        }
        h0 = ld1(sg.value + value_index(13, col)), h1 = ld1(sg.value + value_index(14, col)), h2 = ld1(sg.value + value_index(15, col));
        // the column's largest value to [128, 256): FP16's range serves any size of them
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const uint32_t e = min(max(__float_as_uint(mx) >> 23, 8u), 240u);
        const float down = __uint_as_float((261u - e) << 23), up = __uint_as_float((e - 7u) << 23);
        const auto f16_of = [](const float (&v)[8], float f) {
            v8h h;
#pragma unroll
            for (int i = 0; i < 8; ++i) h[i] = (_Float16) (v[i] * f);
            return h;
        };
        const v8h solve = *reinterpret_cast<const v8h*>(sg.solve + l_col * CK + half), mqk = *reinterpret_cast<const v8h*>(sg.mqk + l_col * CK + half);
        const v8f d = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(solve, f16_of(r, down), v8f{0, 0, 0, 0, 0, 0, 0, 0});
        const float dv[8] = {d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] *= prefix[i] * down;
        out = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(mqk, f16_of(dv, 1.f), out);
        const float scale = up * 0.08838834764831845f;   // over the root of 128
        const bool whole = (chunk + 1) * CK <= T;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = chunk * CK + half + i;
            if (whole || t < T) reinterpret_cast<uint16_t*>(y)[((int64_t) t * HV + head) * S + col] = (uint16_t) bf16_pair(out[i] * scale, 0.f);
        }
        s *= sg.prefix[CK - 1];
        if (s < 0x1p-24f) {
#pragma unroll
            for (int m = 0; m < MT; ++m) st[m] *= s;
            s = 1.f;
        }
        const float back = up / s;
        float dk[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) dk[i] = dv[i] * (sg.suffix[half + i] * back);
        const v8b db = bf16_of(dk);
#pragma unroll
        for (int m = 0; m < MT; ++m)
            st[m] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(*reinterpret_cast<const v8b*>(sg.kt + (m * 16 + l_col) * CK + half), db, st[m]);
        store(stage[(chunk + 1) & 1]);
        shared_barrier();
    }
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < 8; ++i) state[(size_t) (m * 16 + half + i) * rs + v_off] = st[m][i] * s;
}

__device__ __forceinline__ float sigm(float x) { return wavefire::kernels::sigmoid(x); }

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads, for
// the out projection.  A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and l + 96; the sum of
// squares adds the four 32-column warp sums in order.  E4M3: rounded straight to E4M3, scale amax / 448 per token, codes
// v * (448 / amax) rounded to nearest even and saturated (prefill::fp8::quantize's rows, bitwise).  Bf16: rounded to
// BF16 (yn16) with the token's largest |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).  Half: into
// the FP16 copy (y16) and the FP32 rows (yn), either may be null.  I8: the token's row of an i8_gemm plane
// (prefill/i8_rows.cuh), the codes at codes + t * HV * S and the scale at scales[t].
enum class NormOut { E4M3, I8, Bf16, Half };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32) gdn_out_norm_token_kernel(const In* __restrict__ z,
                                                                            const float* __restrict__ gamma, float eps,
                                                                            const __nv_bfloat16* __restrict__ y,
                                                                            uint8_t* __restrict__ codes,
                                                                            float* __restrict__ scales,
                                                                            __nv_bfloat16* __restrict__ yn16,
                                                                            float* __restrict__ rowmax, uint16_t* __restrict__ y16,
                                                                            float* __restrict__ yn, GdnGate act) {
    constexpr bool Keep = Out == NormOut::E4M3 || Out == NormOut::I8;   // the values kept for a rounding by the token amax
    __shared__ float red[kNormWarps];
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t base = (size_t) t * HV * S + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];

            {
                const uint32_t u = __float_as_uint(sp);
                sp += __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
                sp += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sp), 0x168, 0xf, 0xf, true));
                sp += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sp), 0x164, 0xf, 0xf, true));
                sp += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sp), 0x162, 0xf, 0xf, true));
                sp += __uint_as_float(__builtin_amdgcn_update_dpp(0u, __float_as_uint(sp), 0x161, 0xf, 0xf, true));
            }
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) {
                    float f = val;
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        f = __bfloat162float(__float2bfloat16_rn(val));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    y16[base + col] = __half_as_ushort(__float2half_rn(f));
                }
                if (yn) yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val;   // I8: the FP16 rows' rounding
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                yn16[base + col] = bv;
                m = fmaxf(m, fabsf(__bfloat162float(bv)));
            }
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0) red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i) amax = fmaxf(amax, red[i]);
        if constexpr (Out == NormOut::I8) {
            if (threadIdx.x == 0) scales[t] = prefill::i8::row_scale(amax);
            const float q = prefill::i8::row_inv(amax);
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                int8_t* row = reinterpret_cast<int8_t*>(codes) + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k) row[lane + 32 * k] = prefill::i8::code(v[i][k], q);
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (threadIdx.x == 0) scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV) break;
                uint8_t* row = codes + (size_t) t * HV * S + (size_t) head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = (uint8_t) __nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
        }
    }
}

// ---------------------------------------------------------------- gates and conv
template <int HV>
__global__ void gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = sigmoid(ab[t * 2 * HV + HV + h]);
}
// the history after the chunk: its last three inputs (the older history where the chunk is shorter than 3)
template <class In, int HV>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const In* __restrict__ qkv, int64_t T) {
    constexpr int C = conv_channels<HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? ld1(qkv + t * C + c) : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        wavefire::log::error("wavefire", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}

}  // namespace

template <int HV> void gates_impl(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    if (T > 0) gdn_gates_kernel<HV><<<(unsigned) ((T * HV + 255) / 256), 256, 0, (cudaStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads) {
    if (v_heads == 32) gates_impl<32>(ab, dt, ssm_a, gate, beta, T, stream);
    else gates_impl<48>(ab, dt, ssm_a, gate, beta, T, stream);
}

uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    const int64_t chunks = (T + CK - 1) / CK;
    return (uint64_t) chunks * (HK * sizeof(QkChunk) + (uint64_t) v_heads * sizeof(Control));
}

namespace {
template <class In, int HV>
void recurrence_impl(float* state, float* history, const In* qkv, const float* conv_w, const float* gate,
                     const float* beta, const In* z, const float* gamma, float eps, void* work, __nv_bfloat16* y, uint16_t* y16,
                     int64_t T, void* stream, GdnGate act, float* yn, uint8_t* y8, float* y8_scale,
                     uint16_t* yn16 = nullptr, float* rowmax = nullptr, int8_t* yq = nullptr, float* yq_scale = nullptr) {
    // --exp gdn_slice=N: the tokens in slices whose packets and rows stay in the card's last cache from one kernel to the next, after
    // Basalt's commit 069d0379b; 0, the default, takes them whole. A multiple of a chunk.
    static const int64_t gate_n = (int64_t) core::exp_flag("gdn_slice", 0) / CK * CK;
    const int64_t all = T, slice = gate_n > 0 ? gate_n : all;
    for (int64_t t0 = 0; t0 < all; t0 += slice) {
        T = std::min(slice, all - t0);
        constexpr int C = conv_channels<HV>();
        const cudaStream_t s = (cudaStream_t) stream;
        if (t0 > 0) {
            qkv += slice * C, gate += slice * HV, beta += slice * HV, z += slice * HV * S, y += slice * HV * S;
            if (yq) yq += slice * HV * S, yq_scale += slice;
            if (y8) y8 += slice * HV * S, y8_scale += slice;
            if (yn16) yn16 += slice * HV * S;
            if (rowmax) rowmax += slice;
            if (y16) y16 += slice * HV * S;
            if (yn) yn += slice * HV * S;
        }
        const int chunks = (int) ((T + CK - 1) / CK);
        QkChunk* qk = static_cast<QkChunk*>(work);
        Control* ctl = reinterpret_cast<Control*>(qk + (int64_t) HK * chunks);
        gdn_prepare_kernel<In, HV><<<(unsigned) (HK * chunks), NTH, 0, s>>>(history, qkv, conv_w, gate, beta, eps, (int) T,
                                                                            qk, ctl);
        gdn_chunk_kernel<In, HV><<<HV, kChunkThreads, 0, s>>>(state, history, qkv, conv_w, qk, ctl, y, (int) T);
        // the history after the chunk, once both kernels have read the one before it
        gdn_conv_hist_kernel<In, HV><<<C / 128, 128, 0, s>>>(history, qkv, T);
        constexpr unsigned NT = kNormWarps * 32;
        if (yq)
            gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, reinterpret_cast<uint8_t*>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act);
        else if (y8)
            gdn_out_norm_token_kernel<In, NormOut::E4M3, HV><<<(unsigned) T, NT, 0, s>>>(z, gamma, eps, y, y8, y8_scale, nullptr,
                                                                                    nullptr, nullptr, nullptr, act);
        else if (yn16)
            gdn_out_norm_token_kernel<In, NormOut::Bf16, HV><<<(unsigned) T, NT, 0, s>>>(
                z, gamma, eps, y, nullptr, nullptr, reinterpret_cast<__nv_bfloat16*>(yn16), rowmax, nullptr, nullptr, act);
        else if (y16 || yn)
            gdn_out_norm_token_kernel<In, NormOut::Half, HV><<<(unsigned) T, NT, 0, s>>>(z, gamma, eps, y, nullptr, nullptr,
                                                                                    nullptr, nullptr, y16, yn, act);
    }
    check("gdn_recurrence");
}

}  // namespace

void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16, float* rowmax, int v_heads,
                         int8_t* yq, float* yq_scale, uint16_t* yh) {
    const auto* qb = reinterpret_cast<const __nv_bfloat16*>(qkv);
    const auto* zb = reinterpret_cast<const __nv_bfloat16*>(z);
    if (v_heads == 32)
        recurrence_impl<__nv_bfloat16, 32>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                           nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
    else
        recurrence_impl<__nv_bfloat16, 48>(state, history, qb, conv_w, gate, beta, zb, gamma, eps, work, static_cast<__nv_bfloat16*>(y), yh, T, stream, act,
                                           nullptr, y8, y8_scale, yn16, rowmax, yq, yq_scale);
}

void gdn_prompt_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, gdn_gates_kernel<32>);
    (void) cudaGetLastError();
}
}  // namespace wavefire::kernels
