// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on RDNA 4 (gfx12, wave32), in E4M3 on the 8-bit
// matrix instruction, which takes half the time and half the bytes of the fp16 one.
//
// A block takes one key/value head and a run of positions: its rows are (query head, position) pairs, head-major, 16 a wave.
// The block decodes each key and value once, to E4M3 in shared memory, for all its waves: 16 positions share one read of a
// global layer's cache, 8 of a window layer's. A wave scores 64 keys at a time and goes on with their softmax and values.
//   Queries        E4M3 with one power-of-two scale a row.
//   Probabilities  E4M3 of p x 256, p against the largest score so far. Under 2^-14 they are 0, in the sum as well.
//   Softmax        online, in fp32, base 2; the output is multiplied by sigmoid of its gate as it is stored.
// The runs of 64 keys sit on a fixed grid of positions, so a row's bits do not depend on the call's other rows.
#include "wavefire/kernels/pdl.hpp"
#include "wavefire/models/museglimmer/kernels.hpp"
#include "wavefire/gpu/hip_mma.cuh"
#include "kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace wavefire::models::museglimmer {
namespace {

namespace bk = wavefire::kernels;
using v2i32 = wavefire::gpu::wmma_v2i32;
using v4i32 = int32_t __attribute__((ext_vector_type(4)));
using v8f32 = float __attribute__((ext_vector_type(8)));
using v2u16 = uint16_t __attribute__((ext_vector_type(2)));
constexpr int HD = kHeadDim;
constexpr int KS = HD / 16;          // matrix instructions a run of dims takes
constexpr float kLog2e = 1.4426950408889634f;
constexpr int kRun = 64;             // keys a wave takes at a time
constexpr int kRunTiles = kRun / 16;
constexpr int kKeyStep = 144;        // bytes from key to key in shared memory: 128 and room against bank conflicts
constexpr int kValStep = kRun;       // bytes from dim to dim of a run's values

// WAVES waves of 16 rows and RUNS runs of keys a tile: every thread decodes four keys' 8 channels.
template<int WAVES, int RUNS>
constexpr size_t lds_bytes() {
    static_assert(RUNS * kRun * (HD / 8) == 4 * WAVES * 32);
    return (size_t) RUNS * (kRun * kKeyStep + HD * kValStep);
}

/// A run's values, dim-major: the 16-byte piece `p` of dim `d`. Piece 2 i + h holds keys 32 i + 8 h + 0..7 and then + 16, as the
/// matrix instruction's lanes take them, and is XORed by the dim so that neither a store's nor a load's lanes meet in a bank.
__device__ __forceinline__ int val_at(int d, int p) { return d * kValStep + ((p ^ (((d >> 1) ^ (d >> 3)) & 3)) << 4); }

/// Eight fp16 values as E4M3. Times 2^-8 an fp16 has the E4M3 number's bits seven places up, subnormals included.
__device__ __forceinline__ uint2 fp8_of_halves(const uint4& v) {
    const auto two = [](uint32_t h) {
        const __half2 t = __hmul2(*reinterpret_cast<const __half2*>(&h), __floats2half2_rn(0x1p-8f, 0x1p-8f));
        v2u16 b;
        __builtin_memcpy(&b, &t, 4);
        const v2u16 mag = __builtin_elementwise_min((v2u16) (b & (v2u16) 0x7fff), (v2u16) 0x3f00);   // at most 448
        b = (v2u16) (((v2u16) (mag + (v2u16) 0x40) >> (v2u16) 7) | ((v2u16) (b >> (v2u16) 8) & (v2u16) 0x80));
        uint32_t o;
        __builtin_memcpy(&o, &b, 4);
        return o;
    };
    return make_uint2(__builtin_amdgcn_perm(two(v.y), two(v.x), 0x06040200u), __builtin_amdgcn_perm(two(v.w), two(v.z), 0x06040200u));
}

struct PromptArgs {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    int big, split, small, cells;
};

/// Channels 8 c .. 8 c + 7 of head `h` in the cache row at `row`, as E4M3.
template<int KF>
__device__ __forceinline__ uint2 cell8(const uint8_t* row, int n_kv, int h, int c) {
    if constexpr (KF == (int) KvType::F16) {
        return fp8_of_halves(*reinterpret_cast<const uint4*>(row + (h * HD + 8 * c) * 2));
    } else if constexpr (KF == (int) KvType::F8) {
        return *reinterpret_cast<const uint2*>(row + h * HD + 8 * c);
    } else if constexpr (KF == (int) KvType::I8) {
        const uint2 w = *reinterpret_cast<const uint2*>(row + h * HD + 8 * c);
        const float sc = __half2float(*reinterpret_cast<const __half*>(row + n_kv * HD + (h * (HD / kKvGroup) + (8 * c) / kKvGroup) * 2));
        const auto at = [&](uint32_t u, int i) { return (float) (int8_t) (u >> (8 * i)) * sc; };
        __half2 v[4] = {__floats2half2_rn(at(w.x, 0), at(w.x, 1)), __floats2half2_rn(at(w.x, 2), at(w.x, 3)),
                        __floats2half2_rn(at(w.y, 0), at(w.y, 1)), __floats2half2_rn(at(w.y, 2), at(w.y, 3))};
        return fp8_of_halves(*reinterpret_cast<const uint4*>(v));
    } else {   // KvType::N4
        return kv4_decode8_fp8(*reinterpret_cast<const uint32_t*>(row + h * (HD / 2) + 4 * c),
                               row[n_kv * (HD / 2) + h * (HD / kKvGroup4) + c / 2]);
    }
}

template<int KF, int WAVES, int RUNS>
__global__ void __launch_bounds__(WAVES * 32, 2) attn_prompt_kernel(const PromptArgs a, int rows) {
    constexpr int NK = RUNS * kRun;
    extern __shared__ __align__(16) uint8_t sm[];
    uint8_t *keys = sm, *vals = sm + RUNS * kRun * kKeyStep;

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window, n_kv = sh.n_kv;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, r16 = lane & 15, half = lane >> 4;

    const int b = blockIdx.x, big = b < a.big, j_blk = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * WAVES / G : a.small;
    const int last = top - 1 - j_blk * per, first = max(0, top - (j_blk + 1) * per);
    const int P = last - first + 1;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const int cap = (int) a.kv.cap, kbase = kmin - kmin % cap;

    const int rr = wave * 16 + r16;
    const bool rok = rr < P * G;
    const int rrow = rok ? first + rr % P : last, rhead = h * G + (rok ? rr / P : 0);
    const int rhi = (int) a.pos0 + rrow, rlo = W > 0 ? max(0, rhi - W + 1) : 0;

    v2i32 qf[KS];
    float qs;   // what a product of codes is worth, in bits of the softmax's exponent
    {
        const float* q_row = a.q + ((size_t) rrow * sh.n_head + rhead) * HD + half * 8;
        float4 q[2 * KS];
        float mx = 0.f;
#pragma unroll
        for (int i = 0; i < 2 * KS; ++i) {
            const float4 v = *reinterpret_cast<const float4*>(q_row + (i >> 1) * 16 + (i & 1) * 4);
            q[i] = v;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const int e = mx >= 0x1p-100f ? (int) ((__float_as_uint(mx) >> 23) & 0xff) - 127 : 0;   // the largest goes to [128, 256)
        const float up = __uint_as_float((uint32_t) (127 + 7 - e) << 23);
        qs = __uint_as_float((uint32_t) (127 + e - 7) << 23) * kLog2e;
#pragma unroll
        for (int i = 0; i < 2 * KS; ++i) {
            const uint32_t lo = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(q[i].x * up, q[i].y * up), __NV_SATFINITE, __NV_E4M3);
            const uint32_t hi = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(q[i].z * up, q[i].w * up), __NV_SATFINITE, __NV_E4M3);
            qf[i >> 1][i & 1] = (int) (lo | hi << 16);
        }
    }

    const auto load_tile = [&](int tile) {
        const uint8_t *kp = static_cast<const uint8_t*>(a.kv.k), *vp = static_cast<const uint8_t*>(a.kv.v);
        const int c = tid & 15, j0 = (tid >> 4) * 4, run = j0 / kRun, j = j0 % kRun;
        int at = tile * NK - kbase + j0;   // a ring may wrap inside a tile, between two threads' keys
        at = at < 0 ? at + cap : at >= cap ? at - cap : at;
        uint2 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int64_t cell = at + u < a.cells ? at + u : 0;   // cells past the last are not backed; their keys are masked
            *reinterpret_cast<uint2*>(keys + (j0 + u) * kKeyStep + (c >> 2) * 32 + (c & 1) * 16 + ((c >> 1) & 1) * 8) =
                cell8<KF>(kp + cell * a.kv.cs, n_kv, h, c);
            v[u] = cell8<KF>(vp + cell * a.kv.vcs, n_kv, h, c);
        }
        const int g = j >> 3, p = (g >> 2) * 2 + (g & 1);
        uint8_t* to = vals + run * HD * kValStep + ((g >> 1) & 1) * 8 + (j & 4);
#pragma unroll
        for (int w = 0; w < 2; ++w) {   // four keys by four dims, turned
            const auto x = [&](int u) { return w ? v[u].y : v[u].x; };
            const uint32_t l01 = __builtin_amdgcn_perm(x(1), x(0), 0x05010400u), h01 = __builtin_amdgcn_perm(x(1), x(0), 0x07030602u);
            const uint32_t l23 = __builtin_amdgcn_perm(x(3), x(2), 0x05010400u), h23 = __builtin_amdgcn_perm(x(3), x(2), 0x07030602u);
            const int d = 8 * c + 4 * w;
            *reinterpret_cast<uint32_t*>(to + val_at(d + 0, p)) = __builtin_amdgcn_perm(l23, l01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(to + val_at(d + 1, p)) = __builtin_amdgcn_perm(l23, l01, 0x07060302u);
            *reinterpret_cast<uint32_t*>(to + val_at(d + 2, p)) = __builtin_amdgcn_perm(h23, h01, 0x05040100u);
            *reinterpret_cast<uint32_t*>(to + val_at(d + 3, p)) = __builtin_amdgcn_perm(h23, h01, 0x07060302u);
        }
    };
    const auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };
    const auto mul = [](const v4i32& x, int part, const v2i32& y, const v8f32& sum) {
        return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v2i32{x[2 * part], x[2 * part + 1]}, y, sum);
    };

    v8f32 o[KS];
#pragma unroll
    for (int d = 0; d < KS; ++d) o[d] = v8f32(0.f);
    float m = -INFINITY, l = 0.f;

    const int t0 = kmin / NK, t1 = kmax / NK;
#pragma unroll 1
    for (int tile = t0; tile <= t1; ++tile) {
        if (tile > t0) lds_sync();
        load_tile(tile);
        lds_sync();
#pragma unroll 1
        for (int run = 0; run < RUNS; ++run) {
            const int key0 = tile * NK + run * kRun;
            const uint8_t *kr = keys + (run * kRun + r16) * kKeyStep + half * 16, *vr = vals + run * HD * kValStep;
            v8f32 s[kRunTiles];
#pragma unroll
            for (int t = 0; t < kRunTiles; ++t) s[t] = v8f32(0.f);
#pragma unroll
            for (int d = 0; d < KS; d += 2) {
                v4i32 k[kRunTiles];
#pragma unroll
                for (int t = 0; t < kRunTiles; ++t) k[t] = *reinterpret_cast<const v4i32*>(kr + t * 16 * kKeyStep + d * 16);
#pragma unroll
                for (int part = 0; part < 2; ++part)
#pragma unroll
                    for (int t = 0; t < kRunTiles; ++t) s[t] = mul(k[t], part, qf[d + part], s[t]);
            }

            float mx = -INFINITY;
            // most runs of a long context lie inside every row's keys: no key of theirs is masked
            const bool inside = __all_sync(0xffffffffu, key0 >= rlo && key0 + kRun - 1 <= rhi);
#pragma unroll
            for (int t = 0; t < kRunTiles; ++t)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (!inside) {
                        const int key = key0 + t * 16 + half * 8 + i;
                        if (key < rlo || key > rhi) s[t][i] = -INFINITY;
                    }
                    mx = fmaxf(mx, s[t][i]);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16)) * qs;
            const bool active = mx != -INFINITY;
            if (!__any_sync(0xffffffffu, active)) continue;
            const float mn = active ? fmaxf(m, mx) : m;
            const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);

            // p x 2^-112 in fp32 has the bits of E4M3's p x 256, 20 places up
            v2i32 pf[kRunTiles];
            float sum = 0.f;
            const float off = active ? -112.f - mn : -INFINITY;
#pragma unroll
            for (int t = 0; t < kRunTiles; ++t)
#pragma unroll
                for (int w = 0; w < 2; ++w) {
                    uint32_t u[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        // the instruction alone: 0 for a masked key (-inf) and below 2^-126
                        const float p = __builtin_amdgcn_exp2f(fmaf(s[t][4 * w + i], qs, off));
                        sum += p;
                        u[i] = __float_as_uint(p);
                    }
                    const auto two = [](uint32_t x, uint32_t y) {
                        const uint32_t both = __builtin_amdgcn_perm(y, x, 0x07060302u);
                        v2u16 p;
                        __builtin_memcpy(&p, &both, 4);
                        p = (v2u16) ((v2u16) (p + (v2u16) 8) >> (v2u16) 4);
                        uint32_t out;
                        __builtin_memcpy(&out, &p, 4);
                        return out;
                    };
                    pf[t][w] = (int) __builtin_amdgcn_perm(two(u[2], u[3]), two(u[0], u[1]), 0x06040200u);
                }
            sum = (sum + __shfl_xor_sync(0xffffffffu, sum, 16)) * 0x1p112f;
            if (active) {
                l = l * corr + sum;
                m = mn;
            }
            if (__any_sync(0xffffffffu, corr != 1.f))
#pragma unroll
                for (int d = 0; d < KS; ++d)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[d][i] *= corr;
#pragma unroll
            for (int t = 0; t < kRunTiles; t += 2)
#pragma unroll
                for (int d4 = 0; d4 < KS; d4 += 4) {
                    v4i32 v[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const v4i32*>(vr + val_at((d4 + i) * 16 + r16, t + half));
#pragma unroll
                    for (int part = 0; part < 2; ++part)
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[d4 + i] = mul(v[i], part, pf[t + part], o[d4 + i]);
                }
        }
    }

    if (rok) {
        const float inv = 0x1p-8f / l;
        float* out = a.out + ((size_t) rrow * sh.n_head + rhead) * HD + half * 8;
        const float* gt = a.gate + (size_t) rrow * a.ld_gate + (size_t) rhead * HD + half * 8;
#pragma unroll
        for (int i = 0; i < 2 * KS; ++i) {
            const int at = (i >> 1) * 16 + (i & 1) * 4;
            const float4 g = *reinterpret_cast<const float4*>(gt + at);
            const v8f32& x = o[i >> 1];
            const auto gated = [&](int j, float y) { return x[4 * (i & 1) + j] * inv * (1.f / (1.f + expf(-y))); };
            *reinterpret_cast<float4*>(out + at) = make_float4(gated(0, g.x), gated(1, g.y), gated(2, g.z), gated(3, g.w));
        }
    }
}

/// The blocks of a call: whole ones as long as they fill every processor, the rest in smaller ones.
int shape(PromptArgs& a, int rows, int per) {
    int dev = 0, sms = 1;
    (void) cudaGetDevice(&dev);
    (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template<int KF, int WAVES, int RUNS>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    constexpr size_t lds = lds_bytes<WAVES, RUNS>();
    static_assert(lds <= 64 * 1024);
    const auto kernel = attn_prompt_kernel<KF, WAVES, RUNS>;
    const dim3 grid((unsigned) shape(a, rows, 16 * WAVES / G));
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lds);
    bk::launch_pdl(kernel, grid, dim3(WAVES * 32), lds, st, a, rows);
}

template<int KF>
void launch(PromptArgs a, int rows, int G, cudaStream_t st) {
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);
    if (a.kv.cs == 0) a.kv.cs = cb;
    if (a.kv.vcs == 0) a.kv.vcs = cb;
    a.cells = (int) std::min<int64_t>(a.kv.cap, a.pos0 + rows);
    // a window's rows each see other keys, so its blocks stay short
    if (a.sh.window > 0) launch<KF, 8, 1>(a, rows, G, st);
    else launch<KF, 16, 2>(a, rows, G, st);
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    const cudaStream_t st = (cudaStream_t) stream;
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || 128 % G || (p.sh.window > 0 && p.kv.cap % 4) ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    const PromptArgs a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, 0, 0, 0, 0};
    switch (p.kv_type) {
        case KvType::F16: launch<(int) KvType::F16>(a, rows, G, st); break;
        case KvType::F8: launch<(int) KvType::F8>(a, rows, G, st); break;
        case KvType::I8: launch<(int) KvType::I8>(a, rows, G, st); break;
        case KvType::N4: launch<(int) KvType::N4>(a, rows, G, st); break;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace wavefire::models::museglimmer
