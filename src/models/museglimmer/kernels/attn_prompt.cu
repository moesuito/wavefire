// src/models/museglimmer/kernels/attn_prompt.cu - a prompt chunk's attention on the fp16 tensor cores, flash style, the
// warps specialized: a producer stages each tile of keys and values with tensor copies (cp.async.bulk.tensor, a tile's
// rows in a few copies) into a ring of stages, an mbarrier a stage full and one a stage free, and 7 consumer warps compute
// without a block barrier a tile. A block takes the query heads of one key/value head over a run of positions: its rows
// are (head, position) pairs, head-major, 16 a warp. The keys of tile t + 1 are scored while tile t's softmax and values
// run. An int8 or E4M3 cache's raw rows come into a ring of their own and a helper warp converts them to fp16 tiles.
// The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values through
// ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT). The softmax is online, in fp32,
// base 2 (the hardware's ex2); a row's output is multiplied by sigmoid of its gate as it is stored.
#include "wavefire/kernels/pdl.hpp"
#include "wavefire/models/museglimmer/kernels.hpp"
#include "kv_fp4.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace wavefire::models::museglimmer {
namespace {

namespace bk = wavefire::kernels;
constexpr int HD = kHeadDim;
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ unsigned h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ float qmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
}
__device__ __forceinline__ float qsum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v + __shfl_xor_sync(0xffffffffu, v, 2);
}
struct alignas(64) MapArg {
    unsigned long long w[16];
};

// Native dual-transpose FlashAttention-2 prompt kernel for HIP (RDNA4/RDNA3 WMMA, RDNA2 fdot2).
// S^T = K * Q^T (M=16 keys, N=16 query rows, K=16 dims), O^T = V^T * P^T (M=16 dims, N=16 query rows, K=16 keys).
// Each warp owns 16 (head, pos) rows with lane & 15 = query row, so softmax needs only one xor-16 shuffle.
constexpr int kHipWarps = 4;   // RDNA 4: the value stores below lay four warps' keys out
constexpr int kHipThreads = kHipWarps * 32;
constexpr int kHipKeys = 32;
constexpr int kHipSub = kHipKeys / 16;
constexpr int kHipKLd = HD + 8;       // 136 halves, 16B-aligned
constexpr int kHipVLd = kHipKeys + 8; // 40 halves, 16B-aligned
constexpr size_t kHipSmemBytes = (size_t) (kHipKeys * kHipKLd + HD * kHipVLd) * 2; // 18,944 B

// RDNA 4: a tile's values lie dim-major in 64-byte rows, the 16-byte piece of keys 8 g .. 8 g + 7 of dim `d` here (in halves).
// Dims 8 apart, which one store writes, are neighbouring rows, and the piece is XORed by the dim: neither a store's nor a
// product's lanes meet in a bank.
__device__ __forceinline__ int hip_v_at(int d, int g) {
    const int c = d >> 3, e = d & 7;
    return (e * 16 + c) * kHipKeys + ((g ^ ((e ^ (c >> 1)) & 3)) << 3);
}

struct PromptArgsHip {
    const float* q;
    int64_t pos0;
    const float* gate;
    int64_t ld_gate;
    LayerShape sh;
    SegKv kv;
    float* out;
    int big, split, small, cells;
};

template <int KF>
__global__ void __launch_bounds__(kHipThreads, 2) attn_prompt_hip_kernel(const PromptArgsHip a, int rows) {
    using v8f32 = float __attribute__((ext_vector_type(8)));
    using vf16 = _Float16 __attribute__((ext_vector_type(8)));
    constexpr int KS = HD / 16;
    extern __shared__ __align__(16) uint8_t sm[];
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = Kt + kHipKeys * kHipKLd;

    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const int l_row = lane & 15, half = lane >> 4;

    const int b = blockIdx.x, n_kv = sh.n_kv, big = b < a.big, j_blk = big ? b / n_kv : (b - a.big) / n_kv;
    const int h = b % n_kv, top = big ? rows : a.split, per = big ? 16 * kHipWarps / G : a.small;
    const int last = top - 1 - j_blk * per, first = max(0, top - (j_blk + 1) * per);
    const int P = last - first + 1;
    const int kmax = (int) a.pos0 + last, kmin = W > 0 ? max(0, (int) a.pos0 + first - W + 1) : 0;
    const SegKv cache = a.kv;
    const int t0 = kmin / kHipKeys, t1 = kmax / kHipKeys;

    const int rr = wp * 16 + l_row;
    const bool rok = rr < P * G;
    const int rrow = rok ? first + rr % P : last;
    const int rhead = h * G + (rok ? rr / P : 0);
    const int rhi = (int) a.pos0 + rrow;
    const int rlo = W > 0 ? max(0, rhi - W + 1) : 0;

    // Load Q into WMMA B-fragments once per block.
    vf16 qf[KS];
    const float* q_row = a.q + ((size_t) rrow * sh.n_head + rhead) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        const float* qp = q_row + ks * 16 + half * 8;
        const float4 q0 = *reinterpret_cast<const float4*>(qp);
        const float4 q1 = *reinterpret_cast<const float4*>(qp + 4);
        __half2 qh[4] = {__floats2half2_rn(q0.x, q0.y), __floats2half2_rn(q0.z, q0.w),
                         __floats2half2_rn(q1.x, q1.y), __floats2half2_rn(q1.z, q1.w)};
        __builtin_memcpy(&qf[ks], qh, 16);
    }

    const int cap = (int) cache.cap, kbase = kmin - kmin % cap;
    const auto cell0 = [&](int tile) {
        const int c = tile * kHipKeys - kbase;
        return c >= cap ? c - cap : c;
    };

    const auto decode8 = [&](const uint8_t* base, int64_t stride, int cell, int c, bool ok) -> uint4 {
        if (!ok) return make_uint4(0u, 0u, 0u, 0u);
        const uint8_t* row_ptr = base + (int64_t) cell * stride;
        if constexpr (KF == (int) KvType::F16) {
            return *reinterpret_cast<const uint4*>(row_ptr + (int64_t) h * HD * 2 + 16 * c);
        } else if constexpr (KF == (int) KvType::F8) {
            const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            return *reinterpret_cast<const uint4*>(o2);
        } else if constexpr (KF == (int) KvType::I8) {
            const uint2 w2 = *reinterpret_cast<const uint2*>(row_ptr + (int64_t) h * HD + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            const __half sch = *reinterpret_cast<const __half*>(
                row_ptr + (int64_t) sh.n_kv * HD + (int64_t) (h * (HD / kKvGroup) + (8 * c) / kKvGroup) * 2);
            const float sc = __half2float(sch);
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned u = w[k >> 1] >> (16 * (k & 1));
                o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
            }
            return *reinterpret_cast<const uint4*>(o2);
        } else { // KvType::N4
            const uint32_t codes = *reinterpret_cast<const uint32_t*>(row_ptr + (int64_t) h * (HD / 2) + 4 * c);
            const uint8_t sc = *(row_ptr + (int64_t) sh.n_kv * (HD / 2) + (int64_t) h * (HD / kKvGroup4) + c / 2);
            return kv4_decode8(codes, sc);
        }
    };

    const auto load_tile = [&](int tile) {
        constexpr int per_row = HD / 8; // 16
        constexpr int kItems = kHipKeys * per_row / kHipThreads; // 4
        const int c0 = cell0(tile);
        const uint8_t* kbase_p = static_cast<const uint8_t*>(cache.k);
        const uint8_t* vbase_p = static_cast<const uint8_t*>(cache.v);
        // four keys in a row of one 8-dim piece: their values go out as 8 bytes a dim
        const int c = tid & 15, j0 = (tid >> 4) * kItems;
        uint4 vv[kItems];
#pragma unroll
        for (int u = 0; u < kItems; ++u) {
            const int cell = c0 + j0 + u;
            const bool ok = cell < a.cells;
            *reinterpret_cast<uint4*>(Kt + (size_t) (j0 + u) * kHipKLd + 8 * c) = decode8(kbase_p, cache.cs, cell, c, ok);
            vv[u] = decode8(vbase_p, cache.vcs, cell, c, ok);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t sel = (e & 1) ? 0x07060302u : 0x05040100u;
            const auto dims = [&](int u) { return reinterpret_cast<const uint32_t*>(&vv[u])[e >> 1]; };
            *reinterpret_cast<uint2*>(Vt + hip_v_at(8 * c + e, j0 >> 3) + (j0 & 4)) =
                make_uint2(__builtin_amdgcn_perm(dims(1), dims(0), sel), __builtin_amdgcn_perm(dims(3), dims(2), sel));
        }
    };

    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    v8f32 o[KS];
#pragma unroll
    for (int dt = 0; dt < KS; ++dt) o[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;

    for (int tile = t0; tile <= t1; ++tile) {
        if (tile > t0) lds_sync();
        load_tile(tile);
        lds_sync();

        v8f32 s[kHipSub];
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) s[sb] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
                const __half* kp = Kt + (size_t) (sb * 16 + l_row) * kHipKLd + ks * 16 + half * 8;
                const uint4 kv = *reinterpret_cast<const uint4*>(kp);
                vf16 kf;
                __builtin_memcpy(&kf, &kv, 16);
                s[sb] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf[ks], s[sb]);
            }
        }

        float mx = -INFINITY;
        // most tiles of a long context lie inside every row's keys: no key of theirs is masked
        const bool inside = __all_sync(0xffffffffu, tile * kHipKeys >= rlo && tile * kHipKeys + kHipKeys - 1 <= rhi);
        if (inside) {
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[sb][i] *= kLog2e;
                    mx = fmaxf(mx, s[sb][i]);
                }
        } else {
#pragma unroll
            for (int sb = 0; sb < kHipSub; ++sb) {
                const int ki0 = sb * 16 + half * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int key = tile * kHipKeys + ki0 + i;
                    const bool ok = key >= rlo && key <= rhi;
                    s[sb][i] = ok ? s[sb][i] * kLog2e : -INFINITY;
                    mx = fmaxf(mx, s[sb][i]);
                }
            }
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        vf16 pf[kHipSub];
        float sum = 0.f;
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                // the instruction alone: 0 for a masked key (-inf) and below 2^-126, which no sum with a 1 in it notices
                const float pv = active ? __builtin_amdgcn_exp2f(s[sb][i] - mn) : 0.f;
                sum += pv;
                pf[sb][i] = static_cast<_Float16>(__float2half_rn(pv));
            }
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
        }
        if (__any_sync(0xffffffffu, active && corr != 1.f)) {
            if (active && corr != 1.f) {
#pragma unroll
                for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
            }
        }
#pragma unroll
        for (int sb = 0; sb < kHipSub; ++sb) {
#pragma unroll
            for (int dt = 0; dt < KS; ++dt) {
                const int d_row = dt * 16 + l_row;
                const uint4 vv = *reinterpret_cast<const uint4*>(Vt + hip_v_at(d_row, 2 * sb + half));
                vf16 vf_a;
                __builtin_memcpy(&vf_a, &vv, 16);
                o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf_a, pf[sb], o[dt]);
            }
        }
    }

    if (rok) {
        const float inv = 1.f / l;
        float* out = a.out + ((size_t) rrow * sh.n_head + rhead) * HD;
        const float* gt = a.gate + (size_t) rrow * a.ld_gate + (size_t) rhead * HD;
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d0 = dt * 16 + half * 8;
            const float4 g0 = *reinterpret_cast<const float4*>(gt + d0);
            const float4 g1 = *reinterpret_cast<const float4*>(gt + d0 + 4);
            *reinterpret_cast<float4*>(out + d0) = make_float4(
                o[dt][0] * inv * (1.f / (1.f + expf(-g0.x))), o[dt][1] * inv * (1.f / (1.f + expf(-g0.y))),
                o[dt][2] * inv * (1.f / (1.f + expf(-g0.z))), o[dt][3] * inv * (1.f / (1.f + expf(-g0.w))));
            *reinterpret_cast<float4*>(out + d0 + 4) = make_float4(
                o[dt][4] * inv * (1.f / (1.f + expf(-g1.x))), o[dt][5] * inv * (1.f / (1.f + expf(-g1.y))),
                o[dt][6] * inv * (1.f / (1.f + expf(-g1.z))), o[dt][7] * inv * (1.f / (1.f + expf(-g1.w))));
        }
    }
}

int shape_hip(PromptArgsHip& a, int rows, int G) {
    int dev = 0, sms = 1;
    (void) cudaGetDevice(&dev);
    (void) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    const int n_kv = a.sh.n_kv, per = 16 * kHipWarps / G, full = n_kv * ((rows + per - 1) / per);
    const int big = full / sms * sms / n_kv * n_kv;
    const int covered = std::min(rows, big / n_kv * per);
    a.big = big, a.split = rows - covered;
    if (a.split == 0) return big;
    a.small = std::min(per, (a.split * n_kv + sms - 1) / sms);
    return big + n_kv * ((a.split + a.small - 1) / a.small);
}

template <int KF>
void launch_hip(PromptArgsHip a, int rows, int G, cudaStream_t st) {
    static_assert(kHipSmemBytes <= 64 * 1024, "fits in 64 KiB LDS");
    SegKv& kv = a.kv;
    const int64_t cb = kv_cell_bytes((KvType) KF, a.sh.n_kv, HD);
    if (kv.cs == 0) kv.cs = cb;
    if (kv.vcs == 0) kv.vcs = cb;
    if (a.sh.window > 0 && kv.cap % kHipKeys != 0)
        throw std::runtime_error("museglimmer attn_prompt: a ring of part tiles (ring_cells)");
    a.cells = (int) std::min<int64_t>(kv.cap, a.pos0 + rows);
    const dim3 grid((unsigned) shape_hip(a, rows, G));
    const auto kernel = attn_prompt_hip_kernel<KF>;
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kHipSmemBytes);
    bk::launch_pdl(kernel, grid, dim3(kHipThreads), kHipSmemBytes, st, a, rows);
}

}  // namespace

void attn_prompt(const AttnPrompt& p, int rows, void* stream) {
    if (rows <= 0) return;
    const int G = p.sh.n_kv > 0 ? p.sh.n_head / p.sh.n_kv : 0;
    const cudaStream_t st = (cudaStream_t) stream;
    constexpr int F16 = (int) KvType::F16, I8 = (int) KvType::I8, F8 = (int) KvType::F8, N4 = (int) KvType::N4;
    if (p.sh.hd != HD || G < 1 || p.sh.n_head % p.sh.n_kv || G > kMaxGroup || (16 * kHipWarps) % G ||
        p.sh.n_kv * (HD / kKvGroup) * 2 > 16 || p.sh.n_kv * (HD / kKvGroup4) > 16)
        throw std::invalid_argument("museglimmer attn_prompt: unsupported shape");
    PromptArgsHip a{p.q, p.pos0, p.gate, p.ld_gate, p.sh, p.kv, p.out, 0, 0, 0, 0};
    if (p.kv_type == KvType::F16) launch_hip<F16>(a, rows, G, st);
    else if (p.kv_type == KvType::I8) launch_hip<I8>(a, rows, G, st);
    else if (p.kv_type == KvType::N4) launch_hip<N4>(a, rows, G, st);
    else launch_hip<F8>(a, rows, G, st);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt: ") + cudaGetErrorString(e));
}

}  // namespace wavefire::models::museglimmer
