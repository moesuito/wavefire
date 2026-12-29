// src/vision/vision_kernels.cu - see vision_kernels.cuh.
#include "vision_kernels.cuh"
#include "wavefire/kernels/wave_matrix.cuh"

#include <cstdint>

namespace wavefire::vision {

namespace {

constexpr int E = 1152, H = 16, D = 72, DP = 80;   // the 1152-wide towers: 16 heads of 72, padded to 80
constexpr int BQ = 32;   // the queries a wave of the attention takes

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// bilinear source taps along one axis of the 48-entry table, align-corners
__device__ __forceinline__ void axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float) out_n / S;
    if (out_n > 1) sf = (float) (out_n - 1) / (S - 1);
    const float v = (float) i / sf;
    int a = (int) floorf(v), b = a + 1;
    a = max(0, min(a, S - 1));
    b = max(0, min(b, S - 1));
    d = fmaxf(0.0f, fminf(v - (float) a, 1.0f));
    i0 = a;
    i1 = b;
}

// merge-order row -> patch row and column
__device__ __forceinline__ void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

__global__ void embed_finish_k(float* x, const float* bias, const float* pos, int gx, int gy) {
    const int t = blockIdx.x, S = 48;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    axis_taps(gx, px, x0, x1, dx);
    axis_taps(gy, py, y0, y1, dy);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float a = pos[((size_t) y0 * S + x0) * E + c], b = pos[((size_t) y0 * S + x1) * E + c],
                    cc = pos[((size_t) y1 * S + x0) * E + c], d = pos[((size_t) y1 * S + x1) * E + c];
        const float pe = a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
        x[(size_t) t * E + c] += bias[c] + pe;
    }
}

__global__ void rope_table_k(float* tab, int n, int gx) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py, px;
    patch_pos(t, gx, py, px);
    const float ts = powf(10000.0f, -2.0f / 36);
    float th = (float) py;
    for (int j = 0; j < 36; ++j) {
        if (j == 18) th = (float) px;
        float s, c;
        sincosf(th, &s, &c);
        tab[((size_t) t * 36 + j) * 2] = c;
        tab[((size_t) t * 36 + j) * 2 + 1] = s;
        th *= ts;
    }
}

// one warp a row: W / 32 values a lane; bf16 out, or fp32 back into x
template <int W, bool InPlace>
__global__ void layernorm_k(float* x, const float* w, const float* b, __nv_bfloat16* y, int n, float eps) {
    constexpr int V = W / 32;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float* xr = x + (size_t) row * W;
    float v[V];
    float s = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { v[i] = xr[i * 32 + lane]; s += v[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    const float mean = s / W;
    float q = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
    const float inv = 1.0f / sqrtf(q / W + eps);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int c = i * 32 + lane;
        const float r = (v[i] - mean) * inv * w[c] + b[c];
        if constexpr (InPlace) xr[c] = r;
        else y[(size_t) row * W + c] = __float2bfloat16_rn(r);
    }
}

// one block a token: the 16 x 2 x 36 rotary pairs of q and k, then v
__global__ void qkv_epilogue_k(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n) {
    const int t = blockIdx.x;
    const float* r = g + (size_t) t * 3 * E;
    for (int i = threadIdx.x; i < 2 * H * 36; i += blockDim.x) {
        const int part = i / (H * 36), rem = i % (H * 36), hd = rem / 36, j = rem % 36;
        const int base = part * E + hd * D;
        const float a = r[base + j] + bias[base + j], b = r[base + j + 36] + bias[base + j + 36];
        const float c = rope[((size_t) t * 36 + j) * 2], s = rope[((size_t) t * 36 + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t) hd * n + t) * DP;
        dst[j] = __float2half_rn(a * c - b * s);
        dst[j + 36] = __float2half_rn(a * s + b * c);
    }
    for (int i = threadIdx.x; i < H * D; i += blockDim.x) {
        const int hd = i / D, d = i % D;
        v[((size_t) hd * n + t) * DP + d] = __float2half_rn(r[2 * E + i] + bias[2 * E + i]);
    }
}

// One head and 32 queries a wave, over all n keys (wave_matrix.cuh).
template <int HD, int HDP>
__global__ void __launch_bounds__(32) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K, const __half* __restrict__ V,
                                                  __nv_bfloat16* __restrict__ O, int n, int q_begin, int q_end, float scale_log2) {
    constexpr int QT = 2, KS = HDP / 16;
    const int h = blockIdx.y, q0 = q_begin + (int) blockIdx.x * 16 * QT, lane = threadIdx.x, at = (lane >> 4) * 8;
    const size_t head = (size_t) h * n * HDP;
    kernels::v8f o[QT][KS];
    kernels::attend_rows<HDP, QT>(Q + head, K + head, V + head, q0, q_end, 0, n, scale_log2, o);
#pragma unroll
    for (int j = 0; j < QT; ++j) {
        const int row = q0 + 16 * j + (lane & 15);
        if (row >= q_end) continue;
#pragma unroll
        for (int g = 0; g < KS; ++g) {
            if (g * 16 + at >= HD) continue;   // the padding
            __nv_bfloat162 y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) y[i] = __floats2bfloat162_rn(o[j][g][2 * i], o[j][g][2 * i + 1]);
            uint4 w;
            __builtin_memcpy(&w, y, 16);
            *reinterpret_cast<uint4*>(O + (size_t) (row - q_begin) * (H * HD) + (size_t) (h * HD + g * 16 + at)) = w;
        }
    }
}

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + bias[i % cols];
}
__global__ void bias_gelu_k(const float* g, const float* bias, __nv_bfloat16* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16_rn(gelu_tanh(g[i] + bias[i % cols]));
}
__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % cols];
}

inline unsigned blocks(size_t total, int per) { return (unsigned) ((total + per - 1) / per); }

}  // namespace

void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, cudaStream_t s) {
    embed_finish_k<<<n, 128, 0, s>>>(x, bias, pos_table, gx, gy);
}
void launch_rope_table(float* tab, int n, int gx, cudaStream_t s) { rope_table_k<<<blocks(n, 128), 128, 0, s>>>(tab, n, gx); }
void launch_layernorm(const float* x, const float* w, const float* b, __nv_bfloat16* y, int n, int cols, float eps,
                      cudaStream_t s) {
    float* xm = const_cast<float*>(x);   // read only: the in-place form is the other instance
    if (cols == 1024) layernorm_k<1024, false><<<blocks(n, 4), 128, 0, s>>>(xm, w, b, y, n, eps);
    else layernorm_k<E, false><<<blocks(n, 4), 128, 0, s>>>(xm, w, b, y, n, eps);
}
void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         cudaStream_t s) {
    qkv_epilogue_k<<<n, 256, 0, s>>>(g, bias, rope, q, k, v, n);
}
void launch_attention(const __half* q, const __half* k, const __half* v, __nv_bfloat16* out, int n, int q_begin, int q_end,
                      int head_dim, float scale_log2, cudaStream_t s) {
    const dim3 grid(blocks((size_t) (q_end - q_begin), BQ), H);
    if (head_dim == 64) attention_k<64, 64><<<grid, 32, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
    else attention_k<D, DP><<<grid, 32, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
}
void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, cudaStream_t s) {
    bias_residual_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, g, bias, (size_t) n * cols, cols);
}
void launch_bias_gelu(const float* g, const float* bias, __nv_bfloat16* y, int n, int cols, cudaStream_t s) {
    bias_gelu_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}
void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, cudaStream_t s) {
    bias_copy_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}

}  // namespace wavefire::vision
