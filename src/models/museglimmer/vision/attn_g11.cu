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


// Tile `tile` of queries reads key tiles [span[2 tile], span[2 tile + 1]).
__global__ void __launch_bounds__(kWaves * 32) vision_attn_g11_k(const uint16_t* __restrict__ qt, const uint16_t* __restrict__ kt,
                                                                 const uint16_t* __restrict__ vt, const int32_t* __restrict__ span,
                                                                 int n, int heads, float scale, float* __restrict__ out) {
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

}  // namespace basalt::models::museglimmer::vision
