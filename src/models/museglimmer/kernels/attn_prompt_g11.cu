// src/models/museglimmer/kernels/attn_prompt_g11.cu - a prompt chunk's attention over fp16 caches on the matrix units,
// after vision/attn_g11.cu.  A wave takes 16 rows of one query head over their keys, 16 at a step: the scores, their exponentials
// beside a running maximum, the values, all in registers.  A block's eight waves are eight heads of the same rows and read the same
// keys and values at about the same time.  Both come as tiles (tiles_k), written once a layer into memory the attention leaves idle:
// one KV head after another where all do not fit.  (Keys straight from the cache: 8 % slower at 92k than the ported attention.)
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int HD = 128, HT = HD / 16, kWaves = 8, kT = 16, kTile = kT * kT, G = 2;   // G tiles loaded ahead

struct Args {
    const float *q, *gate;
    const uint8_t *k, *v;        // the caches
    const uint16_t *kt, *vt;     // [heads][chunks][HT][16][16]
    float* out;
    int64_t pos0, ld_gate, cs, vcs, cap;
    int n_head, n_kv, window, rows, c0, chunks;
    int h0, heads;   // this pass's KV heads
};

// cells 16 c .. 16 c + 15 of chunk c0 + blockIdx.x: a key's 16 values together, a value's 16 cells together
__global__ void __launch_bounds__(256) tiles_k(const Args a) {
    const int c = blockIdx.x;
    const int64_t cell0 = (int64_t) (a.c0 + c) * kT % a.cap, end = a.pos0 + a.rows - (int64_t) (a.c0 + c) * kT;
    uint16_t* const kt = const_cast<uint16_t*>(a.kt);
    uint16_t* const vt = const_cast<uint16_t*>(a.vt);
    for (int j = threadIdx.x; j < a.heads * HD; j += blockDim.x) {
        const int h = j / HD, d = j % HD;
        const size_t at = (((size_t) h * a.chunks + c) * HT + d / kT) * kTile + (size_t) (d % kT) * kT;
        uint16_t x[16];
#pragma unroll
        for (int i = 0; i < kT; ++i) x[i] = i < end ? *(const uint16_t*) (a.v + (cell0 + i) * a.vcs + ((a.h0 + h) * HD + d) * 2) : (uint16_t) 0;
        uint4 two[2];
        __builtin_memcpy(two, x, 32);
        *reinterpret_cast<uint4*>(vt + at) = two[0], *reinterpret_cast<uint4*>(vt + at + 8) = two[1];
    }
    for (int j = threadIdx.x; j < a.heads * kT * 2 * HT; j += blockDim.x) {
        const int h = j / (kT * 2 * HT), r = j / (2 * HT) % kT, e = j % (2 * HT);
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (r < end) x = *reinterpret_cast<const uint4*>(a.k + (cell0 + r) * a.cs + (a.h0 + h) * HD * 2 + e * 16);
        *reinterpret_cast<uint4*>(kt + (((size_t) h * a.chunks + c) * HT + e / 2) * kTile + (size_t) r * kT + (e & 1) * 8) = x;
    }
}

#if defined(BASALT_HIP_GFX11)
typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef float v8f __attribute__((ext_vector_type(8)));
using v4u = unsigned __attribute__((ext_vector_type(4), aligned(4)));
using gv4 = const __attribute__((address_space(1))) v4u;
__device__ __forceinline__ v16h row16(const uint16_t* p) {
    v4u a[2];
    a[0] = *(gv4*) (uintptr_t) p;
    a[1] = *(gv4*) (uintptr_t) (p + 8);
    v16h r;
    __builtin_memcpy(&r, a, 32);
    return r;
}
__device__ __forceinline__ uint32_t pack_half(float lo, float hi) {
    const __half2 p = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}
__device__ __forceinline__ float other_half(float v) {   // the lane 16 away
    const uint32_t u = __float_as_uint(v);
    return __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
}
#endif

__global__ void __launch_bounds__(kWaves * 32) attn_prompt_g11_k(const Args a) {
#if defined(BASALT_HIP_GFX11)
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4;
    const int per = a.n_head / a.n_kv / kWaves, first = (int) blockIdx.x / per * kT, last = min(first + kT, a.rows) - 1;
    const int hk = blockIdx.y, head = (a.h0 + hk) * (a.n_head / a.n_kv) + (int) blockIdx.x % per * kWaves + wave;
    const int row = min(first + r, last);
    const int64_t hi = a.pos0 + row, lo = a.window > 0 ? max((int64_t) 0, hi - a.window + 1) : 0;
    const int64_t all_hi = a.pos0 + first, all_lo = a.window > 0 ? max((int64_t) 0, a.pos0 + last - a.window + 1) : 0;   // keys of every row
    const int c0 = (int) ((a.window > 0 ? max((int64_t) 0, all_hi - a.window + 1) : 0) >> 4), c1 = (int) ((a.pos0 + last) >> 4) + 1;
    const size_t base = (size_t) hk * a.chunks * HT * kTile;
    const uint16_t *kp = a.kt + base + r * kT, *vp = a.vt + base + r * kT;
    v16h q[HT];
    v8f o[HT];
    const float* qr = a.q + ((size_t) row * a.n_head + head) * HD;
#pragma unroll
    for (int t = 0; t < HT; ++t) {
        uint32_t w[8];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const float4 x = *reinterpret_cast<const float4*>(qr + t * 16 + 4 * u);
            w[2 * u] = pack_half(x.x, x.y), w[2 * u + 1] = pack_half(x.z, x.w);
        }
        __builtin_memcpy(&q[t], w, 32);
        o[t] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
    float mo = -1e30f, sum = 0.f;   // finite: a window's last rows have no key of their own in the first step
    const auto load = [&](int c, int t0, v16h* d) {   // tiles t0.. of chunk c: its keys' HT, then its values'
        const size_t at = (size_t) (c - a.c0) * HT * kTile;
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int t = t0 + i;
            if (t >= HT) d[i] = row16(vp + at + (t - HT) * kTile);
            else d[i] = row16(kp + at + t * kTile);
        }
        asm volatile("" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);   // else the scheduler moves the loads down to their product and every one waits
    };
    v16h cur[G];
    load(c0, 0, cur);
#pragma unroll 1
    for (int c = c0; c < c1; ++c) {
        const bool edge = (int64_t) c * kT + kT - 1 > all_hi || (int64_t) c * kT < all_lo;   // not every row's own keys
        v8f s = {0, 0, 0, 0, 0, 0, 0, 0};
        v16h p;
#pragma unroll
        for (int t0 = 0; t0 < 2 * HT; t0 += G) {
            v16h nxt[G];
            if (t0 + G < 2 * HT) load(c, t0 + G, nxt);
            else load(c + 1 < c1 ? c + 1 : c, 0, nxt);
            if (t0 == HT) {   // the scores are in: this lane has its row's keys 2 m + half
                if (edge) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int64_t key = (int64_t) c * kT + 2 * m + half;
                        s[m] = key >= lo && key <= hi ? s[m] : -INFINITY;
                    }
                }
                float mx = s[0];
#pragma unroll
                for (int m = 1; m < 8; ++m) mx = fmaxf(mx, s[m]);
                mx = fmaxf(mx, other_half(mx));
                if (mx > mo) {
                    const float f = __expf(mo - mx);
#pragma unroll
                    for (int t = 0; t < HT; ++t) o[t] *= f;
                    sum *= f, mo = mx;
                }
                uint32_t w[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float e = __expf(s[m] - mo), b = other_half(e);
                    sum += e;
                    w[m] = half ? pack_half(b, e) : pack_half(e, b);
                }
                __builtin_memcpy(&p, w, 32);
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const int t = t0 + i;
                if (t < HT) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], q[t], s);
                else o[t - HT] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], p, o[t - HT]);
            }
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < G; ++i) cur[i] = nxt[i];
        }
    }
    const float inv = 1.f / (sum + other_half(sum));
    if (first + r > last) return;
    float* y = a.out + ((size_t) row * a.n_head + head) * HD;
    const float* g = a.gate + (size_t) row * a.ld_gate + (size_t) head * HD;
#pragma unroll
    for (int t = 0; t < HT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const int d = t * kT + 2 * m + half;
            y[d] = o[t][m] * inv * (1.f / (1.f + expf(-g[d])));
        }
#endif
}

void go(const Args& a, cudaStream_t s) {
    tiles_k<<<a.chunks, 256, 0, s>>>(a);
    attn_prompt_g11_k<<<dim3((unsigned) ((a.rows + kT - 1) / kT * (a.n_head / a.n_kv / kWaves)), (unsigned) a.heads), kWaves * 32, 0, s>>>(a);
}

}  // namespace

bool attn_prompt_g11(const AttnPrompt& p, int rows, void* room, size_t room_bytes, void* stream) {
    static const int mode = [] { const char* e = std::getenv("BASALT_GLIMMER_PROMPT_ATTN"); return e ? std::atoi(e) : 1; }();   // 0: the ported attention, 2: one KV head at a time
    const LayerShape& sh = p.sh;
    if (mode == 0 || rows < 1 || p.kv_type != KvType::F16 || sh.hd != HD || sh.n_kv < 1 || sh.n_head / sh.n_kv % kWaves ||
        (p.kv.cap % kT && p.pos0 + rows > p.kv.cap) ||   // a ring turns at a whole chunk
        !basalt::gpu::has_gfx11_wmma())
        return false;
    Args a{};
    a.q = p.q, a.gate = p.gate, a.ld_gate = p.ld_gate, a.out = p.out, a.pos0 = p.pos0, a.rows = rows;
    a.k = static_cast<const uint8_t*>(p.kv.k), a.v = static_cast<const uint8_t*>(p.kv.v), a.cap = p.kv.cap;
    const int64_t cb = kv_cell_bytes(KvType::F16, sh.n_kv, HD);
    a.cs = p.kv.cs ? p.kv.cs : cb, a.vcs = p.kv.vcs ? p.kv.vcs : cb;
    a.n_head = sh.n_head, a.n_kv = sh.n_kv, a.window = sh.window;
    a.c0 = (int) ((sh.window > 0 ? std::max<int64_t>(0, p.pos0 - sh.window + 1) : 0) / kT);
    a.chunks = (int) ((p.pos0 + rows - 1) / kT) + 1 - a.c0;
    const size_t one = (size_t) a.chunks * HT * kTile * 2;   // a KV head's keys, or its values
    const int fit = (int) std::min<size_t>((size_t) (mode == 2 ? 1 : sh.n_kv), room_bytes / (2 * one));
    if (fit < 1) return false;
    for (a.h0 = 0; a.h0 < sh.n_kv; a.h0 += fit) {
        a.heads = std::min(fit, sh.n_kv - a.h0);
        a.kt = static_cast<const uint16_t*>(room), a.vt = a.kt + a.heads * (one / 2);
        go(a, (cudaStream_t) stream);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_g11: ") + cudaGetErrorString(e));
    return true;
}
#else
bool attn_prompt_g11(const AttnPrompt&, int, void*, size_t, void*) { return false; }
#endif

}  // namespace basalt::models::museglimmer

