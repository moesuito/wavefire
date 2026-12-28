// src/models/museglimmer/kernels/attn_mma.cu - the decode attention's chunks (attn_split.cuh) on the fp16 tensor cores,
// flash style. Adapted from the gemma4 model's attn_mma.cu for one head width (128) and an fp16 cache whose keys are
// stored. The m16n8k16 fragment use (the scores' accumulators reused as the probabilities' A fragments, keys and values
// through ldmatrix) follows FlashAttention-2 as llama.cpp's fattn-mma-f16 lays it out (MIT).
//
// A block takes one chunk of one row's keys for the query heads of one key/value head: one group of 16 rows, the heads
// first (the rest padding), its result the chunk's unnormalized output with its max and sum. Keys stream in tiles of 16
// on a fixed grid of positions, the cache rows of the next tile loading while the current one is computed. The softmax
// is online, in fp32, base 2. (The prompt attention is attn_prompt.cu.)
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "wavefire/kernels/pdl.hpp"
#include "wavefire/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <string>

namespace wavefire::models::museglimmer {
namespace {

namespace bk = wavefire::kernels;

// What a launch reads: the decode rows at their own positions in their segments' caches, `out` the scratch
struct MmaArgs {
    const float* q = nullptr;
    const int32_t* pos = nullptr;
    LayerShape sh;
    KvSegs kv;
    KvType kv_type = KvType::F16;
    float* out = nullptr;
    const int32_t* tree = nullptr;   // decode: the rows' key tables (kernels.hpp kTreeSlots), or null
};

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kDecKeys = 16;               // keys a tile
constexpr int kDecRows = 4;                // a decode window's rows a block
constexpr float kLog2e = 1.4426950408889634f;
constexpr int HD = kHeadDim;

template <int RG, int kKeys>
struct Cfg {
    static constexpr int kThreads = RG * 32;
    static constexpr int kLd = HD + 8;               // a tile row in halves, padded: ldmatrix without bank conflicts
    static constexpr int kTile = 2 * kKeys * kLd * 2;   // bytes of a stage of fp16 key and value tiles
    // a stage of raw rows (an E4M3 or int8 cache): the keys' codes, the values' codes, then (int8) their scales
    static constexpr int kRawCodes = 2 * kKeys * HD, kRawScales = 2 * kKeys * (HD / kKvGroup) * 2;
    static constexpr int kRaw = kRawCodes + kRawScales;
    // a one-row decode block over an E4M3 or int8 cache reads its fragments from the raw rows (no fp16 tiles): rows padded
    // to kRowF bytes so a fragment's rows fall in different banks
    static constexpr int kRowF = HD + 16;
    static constexpr int kRawCodesF = 2 * kKeys * kRowF, kRawF = kRawCodesF + kRawScales;
    // two stages of tiles, then (an E4M3 or int8 cache) two stages of raw rows; `frag`: two stages of raw rows alone
    static constexpr size_t smem(bool direct, bool frag = false) {
        return frag ? 2 * (size_t) kRawF : 2 * (size_t) kTile + (direct ? 0 : 2 * (size_t) kRaw);
    }
};

// a kernel's raw stages: kFrag (a one-row block over an E4M3 or int8 cache) keeps raw rows alone, padded
template <int RG, int KF, int kKeys>
struct RawLayout {
    using C = Cfg<RG, kKeys>;
    static constexpr bool kFrag = RG == 1 && KF != (int) KvType::F16 && KF != (int) KvType::N4;
    static constexpr int kRow = kFrag ? C::kRowF : HD;   // a raw row's bytes
    static constexpr int kCodes = kFrag ? C::kRawCodesF : C::kRawCodes, kStage = kFrag ? C::kRawF : C::kRaw;
    static constexpr int kOff = kFrag ? 0 : 2 * C::kTile;   // the raw stages' offset
};

__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&h);
}

constexpr int kHipKLd = HD + 8;       // 136 halves, 16B-aligned
constexpr int kHipVLd = kDecKeys + 8; // 24 halves, 16B-aligned
constexpr size_t kHipSmemBytes = (size_t) (kDecKeys * kHipKLd + HD * kHipVLd) * 2; // 10,496 B

// RDNA 4: a tile's values lie dim-major in 32-byte rows, the 16-byte piece of keys 8 g .. 8 g + 7 of dim `d` here (in halves).
// Dims 8 apart, which one store writes, are neighbouring rows turned by the dim, and the piece is XORed by the row: neither
// a store's nor a product's lanes crowd a bank.
__device__ __forceinline__ int hip_v_at(int d, int g) {
    const int e = d & 7, row = ((d >> 3) + 2 * e) & 15;
    return (e * 16 + row) * kDecKeys + ((g ^ ((row >> 2) & 1)) << 3);
}

template <int RG, int KF>
__global__ void __launch_bounds__(RG * 32, 2) attn_mma_hip_kernel(MmaArgs a, int rows) {
    using v8f32 = float __attribute__((ext_vector_type(8)));
    using vf16 = _Float16 __attribute__((ext_vector_type(8)));
    constexpr int KS = HD / 16;
    constexpr int kThreads = RG * 32;
    extern __shared__ __align__(16) uint8_t sm[];
    __half* Kt = reinterpret_cast<__half*>(sm);
    __half* Vt = Kt + kDecKeys * kHipKLd;

    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int G = sh.n_head / sh.n_kv, W = sh.window;
    const int tid = threadIdx.x, lane = tid & 31, rg = tid >> 5;
    const int l_row = lane & 15, half = lane >> 4;

    const int r0 = (blockIdx.y / sh.n_kv) * RG;
    const int h = blockIdx.y % sh.n_kv, ch = blockIdx.x;
    int kmin = INT_MAX, kmax = -1, wlo = 0, whi = -1;
    for (int j = 0; j < RG && r0 + j < rows; ++j) {
        const Split sp = split_of(a.pos[r0 + j], W);
        if (ch >= sp.chunks) continue;
        const int lo = (int) (sp.lo + ch * sp.len), hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (j == rg) wlo = lo, whi = hi;
    }
    if (kmax < 0) return;
    const int r = r0 + rg < rows ? r0 + rg : r0;
    const bool wact = r0 + rg < rows && whi >= 0;
    const int wt0 = wlo / kDecKeys, wt1 = whi / kDecKeys;
    const SegKv cache = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, r) : 0];

    const bool rok = l_row < G;
    const int rrow = r;
    const int rhead = h * G + (rok ? l_row : 0);
    const int rlo = wlo, rhi = whi;
    const int t0 = kmin / kDecKeys, t1 = kmax / kDecKeys;

    // Two-term fp16 queries to preserve fp32 query precision.
    vf16 qf[KS], ql[KS];
    const float* q_ptr = a.q + ((size_t) rrow * sh.n_head + rhead) * HD;
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
        __half2 qh[4], qlo[4];
        if (rok) {
            const float* qp = q_ptr + ks * 16 + half * 8;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float2 v = *reinterpret_cast<const float2*>(qp + 2 * u);
                const __half2 hi = __floats2half2_rn(v.x, v.y);
                const float2 hv = __half22float2(hi);
                qh[u] = hi;
                qlo[u] = __floats2half2_rn(v.x - hv.x, v.y - hv.y);
            }
        } else {
            const __half2 z = __floats2half2_rn(0.f, 0.f);
            qh[0] = qh[1] = qh[2] = qh[3] = z;
            qlo[0] = qlo[1] = qlo[2] = qlo[3] = z;
        }
        __builtin_memcpy(&qf[ks], qh, 16);
        __builtin_memcpy(&ql[ks], qlo, 16);
    }

    const int32_t* tt = a.tree ? a.tree + (size_t) rrow * kTreeSlots : nullptr;
    const auto cell_of = [&](int key) { return tree_cell(tt, key) % cache.cap; };

    const auto decode8 = [&](const void* base, int64_t stride, int cell, int c, bool ok) -> uint4 {
        if (!ok) return make_uint4(0u, 0u, 0u, 0u);
        if constexpr (KF == (int) KvType::F16) {
            const __half* src = static_cast<const __half*>(base) + kv_elem(stride, cell, sh.n_kv, h, HD, 2) + 8 * c;
            return *reinterpret_cast<const uint4*>(src);
        } else if constexpr (KF == (int) KvType::F8) {
            const uint8_t* src = static_cast<const uint8_t*>(base) + kv_elem(stride, cell, sh.n_kv, h, HD, 1) + 8 * c;
            const uint2 w2 = *reinterpret_cast<const uint2*>(src);
            const unsigned w[2] = {w2.x, w2.y};
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k)
                o2[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
            return *reinterpret_cast<const uint4*>(o2);
        } else if constexpr (KF == (int) KvType::I8) {
            const uint8_t* bp = static_cast<const uint8_t*>(base);
            const uint2 w2 = *reinterpret_cast<const uint2*>(bp + kv_elem(stride, cell, sh.n_kv, h, HD, 1) + 8 * c);
            const unsigned w[2] = {w2.x, w2.y};
            const __half sch = *reinterpret_cast<const __half*>(
                bp + kv_elem(stride, cell, sh.n_kv, 0, HD, 1) + (int64_t) sh.n_kv * HD +
                (int64_t) (h * (HD / kKvGroup) + (8 * c) / kKvGroup) * 2);
            const float sc = __half2float(sch);
            __half2 o2[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const unsigned u = w[k >> 1] >> (16 * (k & 1));
                o2[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
            }
            return *reinterpret_cast<const uint4*>(o2);
        } else { // KvType::N4
            constexpr int64_t head_bytes = HD / 2;
            const uint8_t* bp = static_cast<const uint8_t*>(base);
            const uint32_t codes = *reinterpret_cast<const uint32_t*>(
                bp + kv_elem(stride, cell, sh.n_kv, h, (int) head_bytes, 1) + 4 * c);
            const uint8_t sc = *(bp + kv_elem(stride, cell, sh.n_kv, 0, (int) head_bytes, 1) +
                                 (int64_t) sh.n_kv * head_bytes + (int64_t) h * (HD / kKvGroup4) + c / 2);
            return kv4_decode8(codes, sc);
        }
    };

    // A thread's part of a tile (its keys in a row of one 8-dim piece), held as stored while the tile before it is worked
    // on, then decoded into shared memory.
    constexpr int kPart = kDecKeys * (HD / 8) / kThreads;
    constexpr bool kN4 = KF == (int) KvType::N4;
    using Held = std::conditional_t<kN4, uint2, uint4>;
    Held hk[kPart], hv[kPart];
    const auto take = [&](const void* base, int64_t stride, int cell, int c, bool ok) -> Held {
        if constexpr (kN4) {
            const uint8_t* bp = static_cast<const uint8_t*>(base) + kv_elem(stride, cell, sh.n_kv, 0, HD / 2, 1);
            const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(bp + (int64_t) h * (HD / 2) + 4 * c),
                                       *(bp + (int64_t) sh.n_kv * (HD / 2) + (int64_t) h * (HD / kKvGroup4) + c / 2));
            return ok ? v : make_uint2(0u, 0u);
        } else {
            return decode8(base, stride, cell, c, ok);
        }
    };
    const auto open = [&](const Held& v) -> uint4 {
        if constexpr (kN4) return kv4_decode8(v.x, (uint8_t) v.y);
        else return v;
    };
    const auto fetch_tile = [&](int tile) {
        const int c = tid & 15, j0 = (tid >> 4) * kPart;
#pragma unroll
        for (int u = 0; u < kPart; ++u) {
            const int key = tile * kDecKeys + j0 + u;
            const bool ok = key >= kmin && key <= kmax;
            const int cell = ok ? (int) cell_of(key) : 0;
            hk[u] = take(cache.k, cache.cs, cell, c, ok);
            hv[u] = take(cache.v, cache.vcs, cell, c, ok);
        }
    };
    const auto store_tile = [&](int) {
        const int c = tid & 15, j0 = (tid >> 4) * kPart;
        uint4 vv[kPart];
#pragma unroll
        for (int u = 0; u < kPart; ++u) {
            *reinterpret_cast<uint4*>(Kt + (size_t) (j0 + u) * kHipKLd + 8 * c) = open(hk[u]);
            vv[u] = open(hv[u]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {   // their values go out two keys a store at least
            const auto dims = [&](int u) { return reinterpret_cast<const uint32_t*>(&vv[u])[e >> 1]; };
            const uint32_t sel = (e & 1) ? 0x07060302u : 0x05040100u;
            if constexpr (kPart == 1) {
                Vt[hip_v_at(8 * c + e, j0 >> 3) + (j0 & 7)] = __ushort_as_half((uint16_t) ((e & 1) ? dims(0) >> 16 : dims(0)));
            } else {
#pragma unroll
                for (int u = 0; u < kPart; u += 2)
                    *reinterpret_cast<uint32_t*>(Vt + hip_v_at(8 * c + e, (j0 + u) >> 3) + ((j0 + u) & 7)) =
                        __builtin_amdgcn_perm(dims(u + 1), dims(u), sel);
            }
        }
    };

    const auto load_tile = [&](int tile) {
        constexpr int per_row = HD / 8; // 16
        constexpr int kItems = (kDecKeys * per_row) / kThreads; // 8 for RG=1, 2 for RG=4
        store_tile(tile);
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
        if (tile == t0) fetch_tile(tile);
        load_tile(tile);
        lds_sync();
        fetch_tile(min(tile + 1, t1));   // its loads run beside this tile's products
        __builtin_amdgcn_sched_barrier(0);
        if (!wact || tile < wt0 || tile > wt1) continue;

        v8f32 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const __half* kp = Kt + (size_t) l_row * kHipKLd + ks * 16 + half * 8;
            const uint4 kv = *reinterpret_cast<const uint4*>(kp);
            vf16 kf;
            __builtin_memcpy(&kf, &kv, 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf[ks], s);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, ql[ks], s);
        }

        float mx = -INFINITY;
        const int ki0 = half * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = tile * kDecKeys + ki0 + i;
            const bool ok = key >= rlo && key <= rhi;
            s[i] = ok ? s[i] * kLog2e : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) continue;
        const float mn = active ? fmaxf(m, mx) : m;
        const float corr = (!active || mn == -INFINITY) ? 1.f : exp2f(m - mn);
        vf16 pf;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // the instruction alone: 0 for a masked key (-inf) and below 2^-126, which no sum with a 1 in it notices
            const float pv = active ? __builtin_amdgcn_exp2f(s[i] - mn) : 0.f;
            sum += pv;
            pf[i] = static_cast<_Float16>(__float2half_rn(pv));
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        if (active) {
            l = l * corr + sum;
            m = mn;
            if (corr != 1.f) {
#pragma unroll
                for (int dt = 0; dt < KS; ++dt)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[dt][i] *= corr;
            }
        }
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d_row = dt * 16 + l_row;
            const uint4 vv = *reinterpret_cast<const uint4*>(Vt + hip_v_at(d_row, half));
            vf16 vf_a;
            __builtin_memcpy(&vf_a, &vv, 16);
            o[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf_a, pf, o[dt]);
        }
    }

    if (rok && wact) {
        const size_t at = ((size_t) rrow * sh.n_head + rhead) * kMaxChunks + ch;
        float* out = a.out + at * HD;
        if (half == 0)
            *reinterpret_cast<float2*>(a.out + part_ml(rows, sh.n_head) + 2 * at) = make_float2(m * 0.6931471805599453f, l);
#pragma unroll
        for (int dt = 0; dt < KS; ++dt) {
            const int d0 = dt * 16 + half * 8;
            *reinterpret_cast<float4*>(out + d0) = make_float4(o[dt][0], o[dt][1], o[dt][2], o[dt][3]);
            *reinterpret_cast<float4*>(out + d0 + 4) = make_float4(o[dt][4], o[dt][5], o[dt][6], o[dt][7]);
        }
    }
}

template <int RG, int KF>
void launch_kf(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    static_assert(kHipSmemBytes <= 64 * 1024, "fits in 64 KiB LDS");
    const auto kernel = attn_mma_hip_kernel<RG, KF>;
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kHipSmemBytes);
    bk::launch_pdl(kernel, grid, dim3(RG * 32), kHipSmemBytes, st, a, rows);
}

template <int RG>
void launch(const MmaArgs& a, int rows, dim3 grid, cudaStream_t st) {
    if (a.kv_type == KvType::N4) launch_kf<RG, (int) KvType::N4>(a, rows, grid, st);
    else if (a.kv_type == KvType::F8) launch_kf<RG, (int) KvType::F8>(a, rows, grid, st);
    else if (a.kv_type == KvType::I8) launch_kf<RG, (int) KvType::I8>(a, rows, grid, st);
    else launch_kf<RG, (int) KvType::F16>(a, rows, grid, st);
}

void check_shape(const LayerShape& sh) {
    const int G = sh.n_kv > 0 ? sh.n_head / sh.n_kv : 0;
    if (sh.hd != HD || G < 1 || sh.n_head % sh.n_kv || G > kMaxGroup || (G & (G - 1)) || sh.rot < 0 || sh.rot > sh.hd / 2)
        throw std::invalid_argument("museglimmer attention: unsupported shape");
}

}  // namespace

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    check_shape(d.sh);
    MmaArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.kv_type = d.kv_type, a.tree = d.tree;
    a.out = d.scratch;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    // a window's rows share their tiles: kDecRows rows of one segment a block (a tree's rows each read their own keys)
    const int rg = rows > 1 && !d.tree && d.kv.at.n == 0 ? kDecRows : 1;
    const dim3 grid((unsigned) chunk_bound(keys), (unsigned) ((rows + rg - 1) / rg * d.sh.n_kv));
    if (rg > 1) launch<kDecRows>(a, rows, grid, st);
    else launch<1>(a, rows, grid, st);
    check("attn_chunks");
}

}  // namespace wavefire::models::museglimmer
