// src/models/museglimmer/vision/attn_g11.cu - the encoder's attention on the matrix units, after
// src/kernels/cuda/bf16_mx_attn.cu, for heads of 96, fp16 rows and fp32 output, a picture's windows or the whole frame.  A wave takes
// 16 queries of a head over their window's keys: a step's 16 scores a query, their exponentials beside a running maximum, their
// values.  q, k and v come as tiles (launch_qkv_g11): row i in tile i / 16, for every window but the last holds whole tiles of rows.
#include "models/museglimmer/vision/kernels.hpp"

#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdlib>

namespace basalt::models::museglimmer::vision {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int HD = 96, HT = HD / 16, kWaves = 8, kT = 16, kTile = kT * kT, G = 2;   // G tiles loaded ahead

// qkv_k's rows into the tiles [heads][chunks][HT][16][16]: q and k a row's 16 values together, v a value's 16 rows.
__global__ void qkv_tiles_k(const float* g, const float* bias, const int32_t* order, const float* inv_freq, int gw, int r0, int chunks,
                            int heads, __half* q, __half* k, __half* v) {
    const int t = blockIdx.x, i = r0 + t, W = heads * HD, ch = i / kT, ir = i % kT;
    const int r = order[i], prow = r / gw, pcol = r % gw;
    const float* x = g + (size_t) t * 3 * W;
    const auto row = [&](int h, int d) { return (((size_t) h * chunks + ch) * HT + d / kT) * kTile + ir * kT + d % kT; };
    for (int j = threadIdx.x; j < 2 * heads * 48; j += blockDim.x) {
        const int part = j / (heads * 48), rem = j % (heads * 48), h = rem / 48, p = rem % 48;
        const int base = part * W + h * HD;
        const float a = x[base + p] + bias[base + p], bb = x[base + p + 48] + bias[base + p + 48];
        const float ang = (float) (p < 24 ? pcol + 1 : prow + 1) * inv_freq[p % 24];
        float sn, cs;
        sincosf(ang, &sn, &cs);
        __half* dst = part == 0 ? q : k;
        dst[row(h, p)] = __float2half_rn(a * cs - bb * sn);
        dst[row(h, p + 48)] = __float2half_rn(bb * cs + a * sn);
    }
    for (int j = threadIdx.x; j < W; j += blockDim.x) {
        const int h = j / HD, d = j % HD;
        v[(((size_t) h * chunks + ch) * HT + d / kT) * kTile + (d % kT) * kT + ir] = __float2half_rn(x[2 * W + j] + bias[2 * W + j]);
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

// Tile `tile` of queries reads key tiles [span[2 tile], span[2 tile + 1]).
__global__ void __launch_bounds__(kWaves * 32) vision_attn_g11_k(const uint16_t* __restrict__ qt, const uint16_t* __restrict__ kt,
                                                                 const uint16_t* __restrict__ vt, const int32_t* __restrict__ span,
                                                                 int n, int heads, float scale, float* __restrict__ out) {
#if defined(BASALT_HIP_GFX11)
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5), lane = threadIdx.x & 31, r = lane & 15, half = lane >> 4;
    const int tile = (int) blockIdx.x * kWaves + wave, h = blockIdx.y, chunks = (n + kT - 1) / kT;
    if (tile >= chunks) return;
    const int c0 = __builtin_amdgcn_readfirstlane(span[2 * tile]), c1 = __builtin_amdgcn_readfirstlane(span[2 * tile + 1]);
    const size_t head = (size_t) h * chunks * HT * kTile;
    const uint16_t *kp = kt + head + r * kT, *vp = vt + head + r * kT;
    v16h q[HT];
    v8f o[HT];
#pragma unroll
    for (int t = 0; t < HT; ++t) q[t] = row16(qt + head + ((size_t) tile * HT + t) * kTile + r * kT), o[t] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mo = -INFINITY, sum = 0.f;
    const auto load = [&](int c, int t0, v16h* d) {   // tiles t0.. of chunk c: its keys' HT, then its values'
#pragma unroll
        for (int i = 0; i < G; ++i) {
            const int t = t0 + i;
            d[i] = row16((t < HT ? kp : vp) + ((size_t) c * HT + (t < HT ? t : t - HT)) * kTile);
        }
        asm volatile("" ::: "memory");
    };
    v16h cur[G];
    load(c0, 0, cur);
#pragma unroll 1
    for (int c = c0; c < c1; ++c) {
        v8f s = {0, 0, 0, 0, 0, 0, 0, 0};
        v16h p;
#pragma unroll
        for (int t0 = 0; t0 < 2 * HT; t0 += G) {
            v16h nxt[G];
            if (t0 + G < 2 * HT) load(c, t0 + G, nxt);
            else load(c + 1 < c1 ? c + 1 : c, 0, nxt);
            if (t0 == HT) {   // the scores are in: this lane has its query's keys 2m + half
                float mx = -INFINITY, e[8];
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    e[m] = c * kT + 2 * m + half < n ? s[m] * scale : -INFINITY;
                    mx = fmaxf(mx, e[m]);
                }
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
                    const float a = __expf(e[m] - mo), b = other_half(a);
                    sum += a;
                    w[m] = half ? pack_half(b, a) : pack_half(a, b);
                }
                __builtin_memcpy(&p, w, 32);
            }
#pragma unroll
            for (int i = 0; i < G; ++i) {
                const int t = t0 + i;
                if (t < HT) s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], q[t], s);
                else o[t - HT] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(cur[i], p, o[t - HT]);
            }
#pragma unroll
            for (int i = 0; i < G; ++i) cur[i] = nxt[i];
        }
    }
    const float inv = 1.f / (sum + other_half(sum));
    const int row = tile * kT + r;
    if (row >= n) return;
    float* y = out + ((size_t) row * heads + h) * HD;
#pragma unroll
    for (int t = 0; t < HT; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) y[t * kT + 2 * m + half] = o[t][m] * inv;
#endif
}

}  // namespace

bool attention_g11_here() {
    static const bool yes = [] {
        const char* e = std::getenv("BASALT_GLIMMER_VISION");   // 0: the ported attention
        return !(e && e[0] == '0') && basalt::gpu::has_gfx11_wmma();
    }();
    return yes;
}

void launch_qkv_g11(const float* g, const float* bias, const int32_t* order, const float* inv_freq, int gw, int r0, int rows, int n,
                    int heads, uint16_t* q, uint16_t* k, uint16_t* v, cudaStream_t s) {
    if (rows > 0)
        qkv_tiles_k<<<rows, 256, 0, s>>>(g, bias, order, inv_freq, gw, r0, (n + kT - 1) / kT, heads, (__half*) q, (__half*) k, (__half*) v);
}

void launch_attention_g11(const uint16_t* q, const uint16_t* k, const uint16_t* v, const int32_t* span, int n, int heads, float* out,
                          cudaStream_t s) {
    if (n < 1) return;
    const int chunks = (n + kT - 1) / kT;
    vision_attn_g11_k<<<dim3((unsigned) ((chunks + kWaves - 1) / kWaves), (unsigned) heads), kWaves * 32, 0, s>>>(
        q, k, v, span, n, heads, 1.f / std::sqrt((float) HD), out);
}
#else
bool attention_g11_here() { return false; }
void launch_qkv_g11(const float*, const float*, const int32_t*, const float*, int, int, int, int, int, uint16_t*, uint16_t*, uint16_t*,
                    cudaStream_t) {}
void launch_attention_g11(const uint16_t*, const uint16_t*, const uint16_t*, const int32_t*, int, int, float*, cudaStream_t) {}
#endif

}  // namespace basalt::models::museglimmer::vision
