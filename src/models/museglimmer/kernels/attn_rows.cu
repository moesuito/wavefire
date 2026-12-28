// src/models/museglimmer/kernels/attn_rows.cu - the decode attention's chunks (attn_split.cuh) on RDNA 4's matrix units.
//
// A block takes one chunk of up to 8 rows' keys for the query heads of one key/value head, a wave a row, and reads each key and
// value once for all of them.  A tree's rows (kernels.hpp kTreeSlots) share them too: the keys before the window are every row's
// own; the window's cells are loaded once at the end, each row picking its ancestors' among them.
//
// Keys and values go through shared memory in tiles of 16 keys on a fixed grid of positions, TILES of them between two waits;
// the next ones load into registers while a wave computes.  A row's sums run over its own chunk's tiles in order, so its bits depend
// on nothing beside it.  Scores take queries in two fp16 terms; sums and the online softmax are fp32, base 2.
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::museglimmer {

namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim, KS = HD / 16;
constexpr int kKLd = HD + 8;       // halves a key's row takes: the padding keeps a product's lanes off one bank
constexpr int kTail = 48;          // cells from the tile of a tree's first position on: 15 before it, its 32 nodes
constexpr int kTailLd = kTail + 8;
constexpr float kLog2E = 1.4426950408889634f;

struct RowsArgs {
    const float* q;
    const int32_t* pos;
    LayerShape sh;
    KvSegs kv;
    float* out;
    const int32_t* tree;
    int rows;
    int per;   // rows a block takes: RG, or 1 where each row has a cache of its own (the other waves only load)
};

// A tile's values lie dim-major in 32-byte rows; this is the 16-byte piece of keys 8 g .. 8 g + 7 of dim `d` (in halves).  Dims 8
// apart, which one store writes, are neighbouring rows turned by the dim, and the piece is XORed by the row: neither a store's
// nor a product's lanes crowd a bank.
__device__ __forceinline__ int value_at(int d, int g) {
    const int e = d & 7, row = ((d >> 3) + 2 * e) & 15;
    return (e * 16 + row) * 16 + ((g ^ ((row >> 2) & 1)) << 3);
}

// grid (chunks, rows / per * key/value heads)
template <int RG, int TILES, int KF, bool kTree>
__global__ void __launch_bounds__(RG * 32, 2) attn_rows_kernel(const RowsArgs a) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using v8f = float __attribute__((ext_vector_type(8)));
    using v8h = _Float16 __attribute__((ext_vector_type(8)));
    constexpr int kT = RG * 32, KEYS = 16 * TILES, PART = KEYS * 16 / kT;   // PART: a thread's pieces
    static_assert(PART >= 2 && PART % 2 == 0);
    __shared__ __align__(16) __half Kt[(kTree && KEYS < kTail ? kTail : KEYS) * kKLd];
    __shared__ __align__(16) __half Vt[(kTree && KEYS < kTailLd ? kTailLd : KEYS) * HD];
    bk::pdl_wait();
    bk::pdl_launch_dependents();
    const LayerShape sh = a.sh;
    const int GH = sh.n_head / sh.n_kv, tid = threadIdx.x, lane = tid & 31, rg = tid >> 5, row16 = lane & 15, half = lane >> 4;
    const int ch = blockIdx.x, r0 = (blockIdx.y / sh.n_kv) * a.per, h = blockIdx.y % sh.n_kv;
    int kmin = INT_MAX, kmax = -1, rlo = 0, rhi = -1;
    for (int j = 0; j < a.per && r0 + j < a.rows; ++j) {
        const Split sp = split_of(a.pos[r0 + j], sh.window);
        if (ch >= sp.chunks) continue;
        const int lo = (int) (sp.lo + ch * sp.len), hi = (int) min(sp.lo + (ch + 1) * sp.len, sp.lo + sp.n) - 1;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (j == rg) rlo = lo, rhi = hi;
    }
    if (kmax < 0) return;
    const bool mine = rhi >= rlo;
    const int row = rg < a.per && r0 + rg < a.rows ? r0 + rg : r0;
    const SegKv kv = a.kv.c[a.kv.at.n > 0 ? bk::seg_of(a.kv.at, row) : 0];
    const int32_t* tt = kTree ? a.tree + (size_t) row * kTreeSlots : nullptr;
    const int w0 = kTree ? tt[0] : INT_MAX, tw = w0 >> 4;                            // the window's first key and its tile
    const int t0 = kmin >> 4, t1 = kmax >> 4, te = min(t1, tw - 1), kend = min(kmax, te * 16 + 15);   // tiles t0 .. te: positions as they are
    const int m0 = rlo >> 4, m1 = rhi >> 4;                                       // this row's own
    const bool head_ok = row16 < GH;

    v8h qh[KS], ql[KS];
    {
        const float* qp = a.q + ((size_t) row * sh.n_head + h * GH + (head_ok ? row16 : 0)) * HD + half * 8;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const float4 x[2] = {reinterpret_cast<const float4*>(qp + ks * 16)[0], reinterpret_cast<const float4*>(qp + ks * 16)[1]};
            const float f[8] = {x[0].x, x[0].y, x[0].z, x[0].w, x[1].x, x[1].y, x[1].z, x[1].w};
            __half2 hi[4], lo[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                hi[u] = head_ok ? __floats2half2_rn(f[2 * u], f[2 * u + 1]) : __floats2half2_rn(0.f, 0.f);
                const float2 v = __half22float2(hi[u]);
                lo[u] = head_ok ? __floats2half2_rn(f[2 * u] - v.x, f[2 * u + 1] - v.y) : __floats2half2_rn(0.f, 0.f);
            }
            __builtin_memcpy(&qh[ks], hi, 16);
            __builtin_memcpy(&ql[ks], lo, 16);
        }
    }

    // channels 8 c .. 8 c + 7 of head h in a cell, as the cache holds them, and as fp16
    using Held = std::conditional_t<KF == (int) KvType::F16, uint4, std::conditional_t<KF == (int) KvType::N4, uint2, uint3>>;
    const auto take = [&](const void* base, int64_t stride, int cell, int c, bool ok) -> Held {
        const uint8_t* p = static_cast<const uint8_t*>(base) + (int64_t) (ok ? cell : 0) * stride;
        if constexpr (KF == (int) KvType::F16) {
            const uint4 v = *reinterpret_cast<const uint4*>(p + (h * HD + 8 * c) * 2);
            return ok ? v : make_uint4(0u, 0u, 0u, 0u);
        } else if constexpr (KF == (int) KvType::N4) {
            const uint2 v = make_uint2(*reinterpret_cast<const uint32_t*>(p + h * (HD / 2) + 4 * c), p[sh.n_kv * (HD / 2) + h * (HD / kKvGroup4) + c / 2]);
            return ok ? v : make_uint2(0u, 0u);
        } else {
            const uint2 w = *reinterpret_cast<const uint2*>(p + h * HD + 8 * c);
            uint32_t s = 0;
            if constexpr (KF == (int) KvType::I8) s = *reinterpret_cast<const uint16_t*>(p + sh.n_kv * HD + (h * (HD / kKvGroup) + 8 * c / kKvGroup) * 2);
            return ok ? make_uint3(w.x, w.y, s) : make_uint3(0u, 0u, 0u);
        }
    };
    const auto open = [&](const Held& v) -> uint4 {
        if constexpr (KF == (int) KvType::F16) return v;
        else if constexpr (KF == (int) KvType::N4) return kv4_decode8(v.x, (uint8_t) v.y);
        else {
            const uint32_t w[2] = {v.x, v.y};
            __half2 o[4];
            const float sc = __half2float(__ushort_as_half((unsigned short) v.z));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t u = w[k >> 1] >> (16 * (k & 1));
                if constexpr (KF == (int) KvType::F8) o[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) u, __NV_E4M3));
                else o[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
            }
            uint4 r;
            __builtin_memcpy(&r, o, 16);
            return r;
        }
    };
    const int64_t cs = kv.cs ? kv.cs : kv_cell_bytes((KvType) KF, sh.n_kv, HD), vcs = kv.vcs ? kv.vcs : kv_cell_bytes((KvType) KF, sh.n_kv, HD);
    const auto barrier = []() {   // shared memory alone: no wait for the loads in flight
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };

    // a thread's PART neighbouring keys of the KEYS from tile `tile`, in one piece of 8 channels
    Held hk[PART], hv[PART];
    const int c = tid & 15, j0 = (tid >> 4) * PART;
    static_assert(PART <= 8 && 8 % PART == 0);   // its keys share a tile and a half of one
    const int v0 = (j0 >> 4) * (16 * HD), g0 = (j0 & 15) >> 3, e0 = j0 & 7;
    const auto fetch = [&](int tile) {
        const uint32_t cap = (uint32_t) kv.cap, first = (uint32_t) (tile * 16) % cap;   // the cache's ring is whole tiles
#pragma unroll
        for (int u = 0; u < PART; ++u) {
            const int key = tile * 16 + j0 + u;
            uint32_t cell = first + (uint32_t) (j0 + u);
            cell = cell >= cap ? cell - cap : cell;
            const bool ok = key >= kmin && key <= kend;
            hk[u] = take(kv.k, cs, (int) cell, c, ok);
            hv[u] = take(kv.v, vcs, (int) cell, c, ok);
        }
    };
    const auto store = [&]() {
        uint4 vv[PART];
#pragma unroll
        for (int u = 0; u < PART; ++u) {
            *reinterpret_cast<uint4*>(Kt + (j0 + u) * kKLd + 8 * c) = open(hk[u]);
            vv[u] = open(hv[u]);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t sel = (e & 1) ? 0x07060302u : 0x05040100u;
#pragma unroll
            for (int u = 0; u < PART; u += 2)
                *reinterpret_cast<uint32_t*>(Vt + v0 + value_at(8 * c + e, g0) + e0 + u) =
                    __builtin_amdgcn_perm(reinterpret_cast<const uint32_t*>(&vv[u + 1])[e >> 1], reinterpret_cast<const uint32_t*>(&vv[u])[e >> 1], sel);
        }
    };

    v8f o[KS];
#pragma unroll
    for (int d = 0; d < KS; ++d) o[d] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m = -INFINITY, l = 0.f;
    // tile `tile` of this wave's row.  kLast: its keys sit at `place` among the tail's cells, else in slot `slot`.
    const auto work = [&](int tile, int slot, auto last) {
        constexpr bool kLast = decltype(last)::value;
        const auto place = [&](int k) {   // key k of the tile among the tail's cells, -1: not the row's
            const int key = tile * 16 + k;
            return key < rlo || key > rhi ? -1 : (int) tree_cell(tt, key) - tw * 16;
        };
        const int krow = kLast ? max(0, place(row16)) : slot * 16 + row16;
        v8f s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const uint4 u = *reinterpret_cast<const uint4*>(Kt + krow * kKLd + ks * 16 + half * 8);
            v8h k;
            __builtin_memcpy(&k, &u, 16);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k, qh[ks], s);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(k, ql[ks], s);
        }
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = tile * 16 + half * 8 + i;
            s[i] = key >= rlo && key <= rhi ? s[i] * kLog2E : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
        const bool active = mx != -INFINITY;
        if (!__any_sync(0xffffffffu, active)) return;
        const float mn = active ? fmaxf(m, mx) : m, corr = !active || mn == -INFINITY ? 1.f : exp2f(m - mn);
        v8h p;
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // the instruction alone: 0 for a masked key (-inf) and below 2^-126, which no sum with a 1 in it notices
            const float pv = active ? __builtin_amdgcn_exp2f(s[i] - mn) : 0.f;
            sum += pv;
            p[i] = static_cast<_Float16>(__float2half_rn(pv));
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        asm volatile("" : "+v"(sum));   // a shuffle reads every lane: keep it out of the branch
        if (active) {
            l = l * corr + sum;
            m = mn;
            if (corr != 1.f) {
#pragma unroll
                for (int d = 0; d < KS; ++d)
#pragma unroll
                    for (int i = 0; i < 8; ++i) o[d][i] *= corr;
            }
        }
        if constexpr (kLast) {
            int at[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) at[i] = place(half * 8 + i);
#pragma unroll
            for (int d = 0; d < KS; ++d) {
                uint16_t x[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) x[i] = at[i] < 0 ? (uint16_t) 0 : reinterpret_cast<const uint16_t*>(Vt)[(d * 16 + row16) * kTailLd + at[i]];
                v8h v;
                __builtin_memcpy(&v, x, 16);
                o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, p, o[d]);
            }
        } else {
#pragma unroll
            for (int d = 0; d < KS; ++d) {
                const uint4 u = *reinterpret_cast<const uint4*>(Vt + slot * (16 * HD) + value_at(d * 16 + row16, half));
                v8h v;
                __builtin_memcpy(&v, &u, 16);
                o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(v, p, o[d]);
            }
        }
    };

    if (t0 <= te) fetch(t0);
#pragma unroll 1
    for (int t = t0; t <= te; t += TILES) {
        if (t > t0) barrier();   // the tiles before are spent
        store();
        barrier();
        if (t + TILES <= te) fetch(t + TILES);   // their loads run beside these tiles' products
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll 1
        for (int u = 0; u < TILES; ++u)
            if (mine && t + u >= m0 && t + u <= min(m1, te)) work(t + u, u, std::false_type{});
    }
    if constexpr (kTree) if (t1 >= tw) {   // the window's own cells, and those before them in its first tile
        int cells = 0;   // up to the last cell a row of the block holds (its ancestors' come before it)
        for (int j = 0; j < a.per && r0 + j < a.rows; ++j)
            cells = max(cells, (int) tree_cell(a.tree + (size_t) (r0 + j) * kTreeSlots, a.pos[r0 + j]) - tw * 16 + 1);
        if (t0 <= te) barrier();
        for (int i = tid; i < cells * 16; i += kT) {
            const int j = i >> 4, cc = i & 15, cell = (int) ((int64_t) (tw * 16 + j) % kv.cap);
            *reinterpret_cast<uint4*>(Kt + j * kKLd + 8 * cc) = open(take(kv.k, cs, cell, cc, true));
            const uint4 v = open(take(kv.v, vcs, cell, cc, true));
#pragma unroll
            for (int e = 0; e < 8; ++e) reinterpret_cast<uint16_t*>(Vt)[(8 * cc + e) * kTailLd + j] = reinterpret_cast<const uint16_t*>(&v)[e];
        }
        barrier();
        for (int t = max(max(m0, tw), t0); mine && t <= m1; ++t) work(t, 0, std::true_type{});
    }
#pragma unroll
    for (int d = 0; d < KS; ++d) asm volatile("" : : "v"(o[d][0]));   // the products read every lane: keep them out of the branch
    if (!mine || !head_ok) return;
    const size_t at = ((size_t) row * sh.n_head + h * GH + row16) * kMaxChunks + ch;
    if (half == 0) *reinterpret_cast<float2*>(a.out + part_ml(a.rows, sh.n_head) + 2 * at) = make_float2(m * 0.6931471805599453f, l);
    float* out = a.out + at * HD + half * 8;
#pragma unroll
    for (int d = 0; d < KS; ++d) {
        *reinterpret_cast<float4*>(out + d * 16) = make_float4(o[d][0], o[d][1], o[d][2], o[d][3]);
        *reinterpret_cast<float4*>(out + d * 16 + 4) = make_float4(o[d][4], o[d][5], o[d][6], o[d][7]);
    }
#endif
}

bool rdna4() {   // the kernel is empty on any other card
    static const bool yes = [] {
        hipDeviceProp_t p{};
        int dev = 0;
        return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&p, dev) == hipSuccess && std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
    }();
    return yes;
}

template <int RG, int TILES, bool kTree>
auto kernel_of(KvType t) -> decltype(&attn_rows_kernel<RG, TILES, (int) KvType::N4, kTree>) {
    // only the variants whose registers hold everything exist: a wave for one row is NVFP4 without a tree, a tree over fp16 has one tile
    if constexpr (!(RG == 1 && kTree))
        if (t == KvType::N4) return attn_rows_kernel<RG, TILES, (int) KvType::N4, kTree>;
    if constexpr (RG > 1) {
        if (t == KvType::F8) return attn_rows_kernel<RG, TILES, (int) KvType::F8, kTree>;
        if (t == KvType::I8) return attn_rows_kernel<RG, TILES, (int) KvType::I8, kTree>;
        if constexpr (!kTree || TILES == 1)
            if (t == KvType::F16) return attn_rows_kernel<RG, TILES, (int) KvType::F16, kTree>;
    }
    throw std::invalid_argument("museglimmer attn_rows: no kernel for this cache and block");
}

}  // namespace

void attn_chunks(const Attn& d, int rows, cudaStream_t st) {
    const int G = d.sh.n_kv > 0 ? d.sh.n_head / d.sh.n_kv : 0;
    if (d.sh.hd != HD || G < 1 || d.sh.n_head % d.sh.n_kv || G > kMaxGroup || rows > 32)
        throw std::invalid_argument("museglimmer attn_rows: unsupported shape");
    if (!rdna4()) throw std::runtime_error("museglimmer attn_rows: needs an RDNA 4 card");
    RowsArgs a;
    a.q = d.q, a.pos = d.pos, a.sh = d.sh, a.kv = d.kv, a.out = d.scratch, a.tree = d.tree, a.rows = rows;
    const int64_t keys = d.sh.window > 0 && d.max_keys > d.sh.window ? d.sh.window : d.max_keys;
    const auto go = [&](auto rg, auto tiles) {
        constexpr int RG = decltype(rg)::value, TILES = decltype(tiles)::value;
        const auto kernel = d.tree ? kernel_of<RG, TILES, true>(d.kv_type) : kernel_of<RG, TILES, false>(d.kv_type);
        a.per = d.kv.at.n > 0 ? 1 : RG;
        bk::launch_pdl(kernel, dim3((unsigned) chunk_bound(keys), (unsigned) ((rows + a.per - 1) / a.per * d.sh.n_kv)), dim3(RG * 32), 0, st, a);
    };
    // Short chunks want few rows and tiles a block, which fills the card (a window layer, 16 rows: 66 us against 90 with 16 rows a
    // block).  Long ones want more, which waits less often (8 rows at 235,000 keys: 880 us with four tiles, 1,120 with one).  A row
    // alone takes a wave alone (235,000 keys: 365 us against 538 in a block of four), but only NVFP4 does so without scratch memory.
    using One = std::integral_constant<int, 1>;
    using Two = std::integral_constant<int, 2>;
    using Four = std::integral_constant<int, 4>;
    using Eight = std::integral_constant<int, 8>;
    if (d.sh.window == 0 && d.kv_type == KvType::N4 && !d.tree && (rows == 1 || d.kv.at.n > 0)) go(One{}, One{});
    else if (d.sh.window > 0 || rows == 1 || (d.tree && d.kv_type == KvType::F16)) go(Four{}, One{});   // a tree over fp16 spills with two tiles
    else if (rows <= 4 || d.kv.at.n > 0) go(Four{}, Two{});
    else go(Eight{}, Four{});
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("museglimmer attn_rows: ") + cudaGetErrorString(e));
}

}  // namespace basalt::models::museglimmer
