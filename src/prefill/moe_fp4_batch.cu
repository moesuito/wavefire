// src/prefill/moe_fp4_batch.cu - the NVFP4 experts of a prompt on RDNA 4's 8-bit matrix instruction: a layer's rows grouped
// by expert on the card, up to 128 experts a launch, read where their blobs lie.
//   - the tokens in E4M3 (quantize_batch_tokens), one power of two a row
//   - gate and up with the SwiGLU at the end, its rows in E4M3 under a power of two each 32 values
//   - down
// NVFP4 has a scale each 16 values. Applied to the products, the scales take longer than the matrix instruction, so the weights
// take theirs on the way into shared memory, as E4M3: half of the E2M1 magnitudes are powers of two and stay exact, 1.5, 3 and 6
// round to 3 bits. That moves a weight by 2% of the rms. The activations keep 3 bits of mantissa where NVFP4 has one.
#include "wavefire/kernels/sigmoid.cuh"
#include "wavefire/prefill/moe_fp4.hpp"

#include "wavefire/kernels/bf16_bits.hpp"
#include "wavefire/kernels/f16_bits.hpp"
#include "wavefire/log.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstdlib>

namespace wavefire::prefill::fp4 {
namespace {

using v2i = int32_t __attribute__((ext_vector_type(2)));
using v4i = int32_t __attribute__((ext_vector_type(4)));
using v8f = float __attribute__((ext_vector_type(8)));

constexpr int kRows = kBatchBlockRows;   // rows of an expert a block
constexpr int kSegment = 32;             // SwiGLU values under one power of two
constexpr float kWeightScale = 8.f;      // E4M3 weights lie over 8: NVFP4 reaches 6 times E4M3's largest number

// The power of two that brings a largest magnitude to E4M3's range, as a biased exponent, and its inverse.
__device__ __forceinline__ uint32_t range_exponent(float amax) {
    const uint32_t b = __float_as_uint(amax * (1.f / 448.f));
    return min(254u, (b >> 23) + ((b & 0x7fffffu) != 0u ? 1u : 0u));
}
__device__ __forceinline__ float exponent_value(uint32_t e) { return __uint_as_float(e ? e << 23 : 0x00400000u); }
__device__ __forceinline__ float exponent_inverse(uint32_t e) { return e ? __uint_as_float((254u - e) << 23) : 0.f; }

__device__ __forceinline__ uint32_t e4m3x2(float a, float b) {
    return (uint32_t) (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ int expert_of_block(const int32_t* __restrict__ off, int n, int32_t block) {
    int lo = 0, hi = n - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (off[mid] <= block) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

// 16 NVFP4 weights in E4M3, over 8. The eight magnitudes times a scale differ by whole exponents but for 1.5 times the scale,
// which rounds to one of eight codes. Half of a scale under 2^-2 becomes a subnormal, off by 2^-7 where the largest is 336.
__device__ __forceinline__ uint4 weights_e4m3(uint32_t scale, uint2 w) {
    const uint32_t s = scale & 127u, one = s - 24u;
    const uint32_t half3 = (one & ~7u) + (0xBAA98764u >> (4u * (one & 7u)) & 15u);
    uint32_t lo = (one - 8u) << 8 | one << 16 | half3 << 24;                  // 0, 0.5, 1, 1.5
    uint32_t hi = (one | half3 << 8 | one << 16 | half3 << 24) + 0x10100808u;   // 2, 3, 4, 6
    if (s < 32u) lo = hi = 0u;   // below 1/3584 of the matrix's largest scale
    const auto four = [&](uint32_t c) { return __builtin_amdgcn_perm(hi, lo, c & 0x07070707u) | (c & 0x08080808u) << 4; };
    return make_uint4(four(w.x), four(w.y), four(w.x >> 4), four(w.y >> 4));
}

// Four E4M3 codes over 2^(down / 8), what falls below the smallest exponent to zero.
__device__ __forceinline__ uint32_t lower_e4m3x4(uint32_t x, uint32_t down) {
    const uint32_t t = ((x & 0x7f7f7f7fu) | 0x80808080u) - down * 0x01010101u, in = t & 0x80808080u;
    return (t & (in - (in >> 7))) | (x & 0x80808080u);
}

__device__ __forceinline__ void shared_barrier() {
    asm volatile("s_wait_dscnt 0" ::: "memory");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    asm volatile("" ::: "memory");
}

// 128 rows x 256 weight rows a block, 64 of K a step, a wave for every 32 x 128 (2 x 8 matrix instructions): larger blocks
// leave too few on the card at once. A 64-byte row's 16-byte parts lie XORed by the row against bank conflicts.
struct Tile {
    alignas(16) uint8_t a[kRows * 64], w[256 * 64];
};
struct Place {   // where a thread writes its 16 values of K, and where a lane reads its operands
    int row, col, to0, to1, a01, a23, b01, b23;
    __device__ __forceinline__ Place(int tid, int wm, int first_w_row) {
        row = tid >> 2, col = tid & 3;
        const int swz = (row >> 1) & 3, sub = (col & 1) << 3;
        to0 = row * 64 + (((col >> 1) ^ swz) << 4) + sub, to1 = row * 64 + (((2 + (col >> 1)) ^ swz) << 4) + sub;
        const int l_r = tid & 15, l_h = tid >> 4 & 1, ar = wm * 32 + l_r, br = first_w_row + l_r, z = (l_r >> 1) & 3;
        a01 = ar * 64 + (((l_h * 2) ^ z) << 4), a23 = ar * 64 + (((l_h * 2 + 1) ^ z) << 4);
        b01 = br * 64 + (((l_h * 2) ^ z) << 4), b23 = br * 64 + (((l_h * 2 + 1) ^ z) << 4);
    }
    __device__ __forceinline__ void put(uint8_t* rows, uint4 v) const {
        *reinterpret_cast<uint2*>(rows + to0) = make_uint2(v.x, v.y);
        *reinterpret_cast<uint2*>(rows + to1) = make_uint2(v.z, v.w);
    }
};
// Half a step's products: `w_row(j)` the j-th 16 weight rows of the wave, from its first.
template <typename Row>
__device__ __forceinline__ void half_step(const Tile& sm, int ao, int bo, Row w_row, v8f (&acc)[2][8]) {
    v4i A[2], B[8];
#pragma unroll
    for (int i = 0; i < 2; ++i) A[i] = *reinterpret_cast<const v4i*>(&sm.a[i * 1024 + ao]);
#pragma unroll
    for (int j = 0; j < 8; ++j) B[j] = *reinterpret_cast<const v4i*>(&sm.w[w_row(j) * 64 + bo]);
#pragma unroll
    for (int h = 0; h < 4; h += 2)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(v2i{A[i][h], A[i][h + 1]}, v2i{B[j][h], B[j][h + 1]}, acc[i][j]);
}

struct BlockRows {   // the rows of one expert a block computes
    int e = 0;
    int32_t first = 0, n = 0;
};
__device__ __forceinline__ BlockRows block_rows(const Batch& b, int block) {
    BlockRows r;
    const int32_t g = b.blk_off[0] + block;
    if (g >= b.blk_off[b.n]) return r;
    r.e = expert_of_block(b.blk_off, b.n, g);
    r.first = b.bounds[r.e] + (g - b.blk_off[r.e]) * kRows;
    r.n = min(kRows, b.bounds[r.e + 1] - r.first);
    return r;
}

// Gate and up of 128 features, SwiGLU, E4M3. A wave has 64 features of both matrices for 32 rows.
__global__ __launch_bounds__(256) void batch_gate_up_kernel(const Batch b) {
    const BlockRows at = block_rows(b, (int) blockIdx.y);
    if (at.n <= 0) return;
    __shared__ Tile sm;
    const int tid = (int) threadIdx.x, warp = tid >> 5, wm = warp >> 1, wn = warp & 1, l_r = tid & 15, l_h = tid >> 4 & 1;
    const Place pl(tid, wm, wn * 64);
    const auto w_row = [](int j) { return (j & 3) * 16 + (j >> 2) * 128; };
    const uint8_t* codes = static_cast<const uint8_t*>(b.x8);
    const uint32_t K = (uint32_t) b.n_embd, stride = K / 64 * 36, f0 = blockIdx.x * 128u;
    const uint8_t* oa[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) oa[j] = codes + (size_t) b.ids[at.first + min(pl.row + j * 64, at.n - 1)] * K + pl.col * 16;
    const uint8_t* wg = b.blob[at.e] + (size_t) (f0 + pl.row) * stride;
    const uint32_t up = (uint32_t) b.ff * stride, col = (uint32_t) pl.col;
    uint4 la[2];
    uint2 lw[4];
    uint32_t ls[4];
    const auto load = [&](uint32_t k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) la[j] = *reinterpret_cast<const uint4*>(oa[j] + k);
        const uint8_t* w = wg + k / 64 * 36;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* p = w + (size_t) ((j & 1) * 64 * stride + (j >> 1) * up);
            ls[j] = p[col];
            lw[j] = *reinterpret_cast<const uint2*>(p + 4 + col * 8);
        }
    };
    const auto store = [&] {
#pragma unroll
        for (int j = 0; j < 2; ++j) pl.put(sm.a + j * 64 * 64, la[j]);
#pragma unroll
        for (int j = 0; j < 4; ++j) pl.put(sm.w + j * 64 * 64, weights_e4m3(ls[j], lw[j]));
    };
    v8f acc[2][8];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i >> 3][i & 7] = {0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    shared_barrier();
#pragma unroll 1
    for (uint32_t k = 64;; k += 64) {   // the next step's loads run beside this one's products
        if (k < K) load(k);
        __builtin_amdgcn_sched_barrier(0);
        half_step(sm, pl.a01, pl.b01, w_row, acc);
        half_step(sm, pl.a23, pl.b23, w_row, acc);
        if (k >= K) break;
        shared_barrier();
        store();
        shared_barrier();
    }

    const float* tail = reinterpret_cast<const float*>(b.blob[at.e] + b.tail_off);
    const float sg = tail[0] * kWeightScale, su = tail[1] * tail[2] * kWeightScale;
    const uint32_t o = f0 + (uint32_t) (wn * 64 + l_r);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lr = wm * 32 + i * 16 + l_h * 8 + r;
            const int64_t row = at.first + min(lr, at.n - 1);   // every lane runs the reductions
            const float x = b.x_scale[b.ids[row]];
            float h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = acc[i][j][r] * (x * sg);
                h[j] = kernels::silu(g) * (acc[i][4 + j][r] * (x * su));
            }
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                float mx = fmaxf(fabsf(h[2 * s]), fabsf(h[2 * s + 1]));
#pragma unroll
                for (int d = 8; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
                const uint32_t e = range_exponent(mx);
                const float inv = exponent_inverse(e);
                const uint32_t c = e4m3x2(h[2 * s] * inv, h[2 * s + 1] * inv);
                if (lr < at.n) {
                    uint8_t* to = b.h8 + (size_t) row * (size_t) b.ff + o + s * kSegment;
                    to[0] = (uint8_t) c;
                    to[16] = (uint8_t) (c >> 8);
                    if (l_r == 0) b.h_exp[(size_t) row * (size_t) (b.ff / kSegment) + (o + s * kSegment) / kSegment] = (uint8_t) e;
                }
            }
        }
}

// Down, 256 features. A row's segments take its largest exponent on their way into shared memory.
__global__ __launch_bounds__(256) void batch_down_kernel(const Batch b) {
    const BlockRows at = block_rows(b, (int) blockIdx.y);
    if (at.n <= 0) return;
    __shared__ Tile sm;
    __shared__ uint8_t exps[kRows];
    const int tid = (int) threadIdx.x, warp = tid >> 5, wm = warp >> 1, wn = warp & 1, l_r = tid & 15, l_h = tid >> 4 & 1;
    const Place pl(tid, wm, wn * 128);
    const auto w_row = [](int j) { return j * 16; };
    const uint32_t K = (uint32_t) b.ff, stride = K / 64 * 36, f0 = blockIdx.x * 256u, n_seg = K / kSegment, col = (uint32_t) pl.col;
    const uint8_t *oa[2], *oe[2];
    uint32_t top[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const size_t row = (size_t) (at.first + min(pl.row + j * 64, at.n - 1));
        oa[j] = b.h8 + row * K + pl.col * 16;
        oe[j] = b.h_exp + row * n_seg;
        top[j] = 0u;
        for (uint32_t s = 0; s < n_seg; s += 4) {
            const uint32_t e = *reinterpret_cast<const uint32_t*>(oe[j] + s);
            top[j] = max(top[j], max(max(e & 255u, e >> 8 & 255u), max(e >> 16 & 255u, e >> 24)));
        }
        if (col == 0) exps[pl.row + j * 64] = (uint8_t) top[j];
    }
    const uint8_t* wd = b.blob[at.e] + b.down_off + (size_t) (f0 + pl.row) * stride;
    uint4 la[2];
    uint2 lw[4];
    uint32_t ls[4], le[2];
    const auto load = [&](uint32_t k) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            la[j] = *reinterpret_cast<const uint4*>(oa[j] + k);
            le[j] = oe[j][k / kSegment + (col >> 1)];
        }
        const uint8_t* w = wd + k / 64 * 36;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t* p = w + (size_t) (j * 64 * stride);
            ls[j] = p[col];
            lw[j] = *reinterpret_cast<const uint2*>(p + 4 + col * 8);
        }
    };
    const auto store = [&] {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t d = min(16u, top[j] - le[j]) * 8u;
            pl.put(sm.a + j * 64 * 64, make_uint4(lower_e4m3x4(la[j].x, d), lower_e4m3x4(la[j].y, d), lower_e4m3x4(la[j].z, d), lower_e4m3x4(la[j].w, d)));
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) pl.put(sm.w + j * 64 * 64, weights_e4m3(ls[j], lw[j]));
    };
    v8f acc[2][8];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i >> 3][i & 7] = {0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    shared_barrier();
#pragma unroll 1
    for (uint32_t k = 64;; k += 64) {
        if (k < K) load(k);
        __builtin_amdgcn_sched_barrier(0);
        half_step(sm, pl.a01, pl.b01, w_row, acc);
        half_step(sm, pl.a23, pl.b23, w_row, acc);
        if (k >= K) break;
        shared_barrier();
        store();
        shared_barrier();
    }

    const uint32_t o = f0 + (uint32_t) (wn * 128 + l_r);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int lr = wm * 32 + i * 16 + l_h * 8 + r;
            if (lr < at.n) {
                const float f = exponent_value(exps[lr]) * kWeightScale;
                const size_t to = (size_t) (at.first + lr) * (size_t) b.n_embd + o;
#pragma unroll
                for (int j = 0; j < 8; ++j) b.dm16[to + j * 16] = kernels::bf16_from_f32(acc[i][j][r] * f);
            }
        }
}

// A token a block: its largest value, then its codes. F16: FP16 rows, else FP32.
template <bool F16>
__global__ __launch_bounds__(256) void batch_tokens_kernel(const void* x, int cols, uint8_t* codes, float* scales) {
    __shared__ float part[8];
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const size_t row = (size_t) blockIdx.x * (size_t) cols;
    const auto read = [&](int i, float (&v)[4]) {
        if constexpr (F16) {
            const uint2 h = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x) + row + i);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h.x)), c = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
            v[0] = a.x, v[1] = a.y, v[2] = c.x, v[3] = c.y;
        } else {
            const float4 f = *reinterpret_cast<const float4*>(static_cast<const float*>(x) + row + i);
            v[0] = f.x, v[1] = f.y, v[2] = f.z, v[3] = f.w;
        }
    };
    float mx = 0.f, v[4];
    for (int i = tid * 4; i < cols; i += 1024) {
        read(i, v);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, d));
    if (lane == 0) part[warp] = mx;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < 8; ++w) mx = fmaxf(mx, part[w]);
    const uint32_t e = range_exponent(mx);
    const float inv = exponent_inverse(e);
    if (tid == 0) scales[blockIdx.x] = exponent_value(e);
    for (int i = tid * 4; i < cols; i += 1024) {
        read(i, v);
        *reinterpret_cast<uint32_t*>(codes + row + i) = e4m3x2(v[0] * inv, v[1] * inv) | e4m3x2(v[2] * inv, v[3] * inv) << 16;
    }
}

}  // namespace

bool batch_fits(int n_embd, int ff) { return n_embd % 256 == 0 && ff % 128 == 0; }
size_t batch_h_bytes(int64_t rows, int ff) { return (size_t) rows * (size_t) (ff + ff / kSegment); }

void quantize_batch_tokens(const float* x, int64_t tokens, int cols, uint8_t* codes, float* scales, void* stream) {
    if (tokens > 0) batch_tokens_kernel<false><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(x, cols, codes, scales);
}
void quantize_batch_tokens_f16(const uint16_t* x, int64_t tokens, int cols, uint8_t* codes, float* scales, void* stream) {
    if (tokens > 0) batch_tokens_kernel<true><<<(unsigned) tokens, 256, 0, (cudaStream_t) stream>>>(x, cols, codes, scales);
}

void run_batch(const Batch& in, void* stream) {
    if (in.n <= 0 || in.total_rows <= 0) return;
    if (in.blk_off == nullptr || !batch_fits(in.n_embd, in.ff)) {
        log::error("wavefire", "prefill fp4: an expert batch without its block table, or of %d x %d", in.n_embd, in.ff);
        std::exit(1);
    }
    Batch b = in;
    b.h_exp = b.h8 + (size_t) b.total_rows * (size_t) b.ff;
    const unsigned blocks = (unsigned) ((b.total_rows + kRows - 1) / kRows + b.n);
    batch_gate_up_kernel<<<dim3((unsigned) b.ff / 128, blocks), 256, 0, (cudaStream_t) stream>>>(b);
    batch_down_kernel<<<dim3((unsigned) b.n_embd / 256, blocks), 256, 0, (cudaStream_t) stream>>>(b);
}

}  // namespace wavefire::prefill::fp4
