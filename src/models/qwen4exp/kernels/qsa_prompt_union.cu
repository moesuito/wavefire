// src/models/qwen4exp/kernels/qsa_prompt_union.cu - see include/wavefire/models/qwen4exp/kernels/qsa_prompt_attn.hpp.
//
// Query-tile block-union sparse GQA for the prompt path, adapted from NInfer (Apache-2.0, see THIRD_PARTY_LICENSES),
// src/ops/softmax_attention/qsa/sparse_gqa/rtx5090/block_union.cu (qsa_shared_kv) with its staging helpers
// (sparse_gqa/tile.cuh, cache.cuh) and softmax (sparse_gqa/compact.cuh). Eight adjacent queries share one CTA per KV
// head: the CTA walks the union of their selected 4-cell blocks once, each block carrying a byte of membership per
// cell (a bit per query), so K and V are staged once for the eight queries and every MMA column is a query head
// (QK = K * Q^T, PV = V^T * P). The union is built in ascending block order with a bitmap (deterministic) in place of
// NInfer's hash table. A tile whose union passes the cap (ULIMIT blocks, or less) takes NInfer's split-D kernel instead,
// per query.
#include "wavefire/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa.hpp"
#include "wavefire/log.hpp"
#include "wavefire/prefill/i8_rows.cuh"

#include "wavefire/gpu/runtime.hpp"
#include "wavefire/gpu/hip_mma.cuh"
#include "../../../kernels/cuda/fp4_cvt.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace wavefire::kernels {
namespace {

constexpr int UQ = 8;                 // queries per tile
constexpr int UHEADS = 8;             // query heads per KV head (the MMA's N)
constexpr int UWIN = 32768;           // blocks per bitmap window
constexpr int UWORDS = UWIN / 32;
constexpr int ULIMIT = 2048;          // the default cap: a wider union walks mostly masked keys (split-D instead)
constexpr int UCAP = ULIMIT;          // blocks a tile's union holds: the largest cap
constexpr int UFALLBACK = -1;         // UnionTile::count of a tile left to the split-D kernel

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell % 4) + query
};
struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[UCAP];
};

// The o-projection's int8 image of the gated rows (prefill/i8_rows.cuh), written in the epilogue in place of a
// quantize pass: a row (a query's n_head x 256 values) spans the KV heads' CTAs, so each CTA publishes its part's amax
// and the last of a row's CTAs to finish rounds the whole row (its other parts read back from L2). codes null: off.
struct RowQ {
    int8_t* codes;    // [n_q][n_head * 256]
    float* scales;    // [n_q]
    int* count;       // [n_q]: the row's CTAs that finished (zero at launch)
    float* pamax;     // [n_q][n_kv_heads]: each part's amax
};
// After the CTA stored its rows' FP16 values and each part's amax: true on the row's last CTA (all threads call it).
__device__ __forceinline__ bool rowq_last(const RowQ& rq, int key, int n_kv_heads) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(rq.count + key, 1) == n_kv_heads - 1;
    __syncthreads();
    if (last) __threadfence();
    return last;
}
// Row qi's codes and scale from its FP16 values in o16, by `nt` threads (`i` this one's index; the bits of i8::quantize
// over those values).
__device__ __forceinline__ void rowq_emit(const RowQ& rq, const uint16_t* o16, int qi, int n_kv_heads, int i, int nt) {
    const int K = n_kv_heads * 8 * 256;
    float amax = 0.0f;
    for (int h = 0; h < n_kv_heads; ++h) amax = fmaxf(amax, __ldcg(rq.pamax + (size_t) qi * n_kv_heads + h));
    const float inv = wavefire::prefill::i8::row_inv(amax);
    const uint16_t* row = o16 + (size_t) qi * K;
    int8_t* dst = rq.codes + (size_t) qi * K;
    for (int c = i * 8; c < K; c += nt * 8) {
        const uint4 u = __ldcg(reinterpret_cast<const uint4*>(row + c));
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        const float2 e = __half22float2(*reinterpret_cast<const __half2*>(&u.z));
        const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u.w));
        wavefire::prefill::i8::codes4(dst + c, a.x, a.y, b.x, b.y, inv);
        wavefire::prefill::i8::codes4(dst + c + 4, e.x, e.y, f.x, f.y, inv);
    }
    if (i == 0) rq.scales[qi] = wavefire::prefill::i8::row_scale(amax);
}

__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row & 7) << 3); }   // halves
__device__ __forceinline__ const void* saddr(const void* p) { return p; }
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
}
__device__ __forceinline__ void cp8(void* dst, const void* src) {
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(src);
}
__device__ __forceinline__ void cp4(void* dst, const void* src) {
    *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<const uint32_t*>(src);
}
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void cp_wait0() {}
__device__ __forceinline__ void ldsm_x2(unsigned& a, unsigned& b, const void* addr) {
    wavefire::gpu::ldmatrix_x2(a, b, addr);
}
__device__ __forceinline__ void ldsm_x4(unsigned* r, const void* addr) {
    wavefire::gpu::ldmatrix_x4(r[0], r[1], r[2], r[3], addr);
}
__device__ __forceinline__ void ldsm_x4_t(unsigned* r, const void* addr) {
    wavefire::gpu::ldmatrix_x4_trans(r[0], r[1], r[2], r[3], addr);
}
__device__ __forceinline__ void mma(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    wavefire::gpu::mma_m16n8k16_f32_f16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], b0, b1);
}
__device__ __forceinline__ float ex2(float x) { return exp2f(x); }
__device__ __forceinline__ unsigned pack_h2(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<unsigned*>(&h);
}
// two BF16 values in a word (low half first) as floats
__device__ __forceinline__ float bf_lo(unsigned w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf_hi(unsigned w) { return __uint_as_float(w & 0xffff0000u); }

// The KV forms these kernels read. NVFP4 rows are turned by the normalized 256-point Hadamard transform: the caller turns q
// the same way, and the epilogue turns the output back before the gate.
enum KvForm { KV_FP16 = 0, KV_INT8 = 1, KV_NVFP4 = 2 };
constexpr int NV4_ROW = 144;   // bytes: 8 blocks of two E4M3 scales and 16 code bytes, byte j dims j (low nibble) and 16 + j

/// Dims d .. d + 7 of an NVFP4 row as FP16 (exact: a code times its scale has 5 significant bits).
__device__ __forceinline__ uint4 nv4_values8(const uint8_t* row, int d) {
    using two_words = uint32_t __attribute__((ext_vector_type(2), aligned(2)));
    const uint8_t* block = row + (d >> 5) * 18;
    const int high = (d >> 4) & 1;
    const two_words w = *reinterpret_cast<const two_words*>(block + 2 + (d & 15));
    const uint32_t sb = block[high];
    // E4M3 (positive) to FP16: the exponent's bias grows by 8; a subnormal takes the multiplication
    const uint32_t e = sb >> 3 & 15u;
    const __half sc = e ? __ushort_as_half((uint16_t) (((e + 8u) << 10) | ((sb & 7u) << 7))) : __float2half_rn((float) (sb & 7u) * 0x1p-9f);
    const __half2 sc2 = __halves2half2(sc, sc), up = __floats2half2_rn(16384.f, 16384.f);
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t c = (j < 2 ? w.x : w.y) >> (16 * (j & 1) + 4 * high);
        const uint32_t n = (c & 0xfu) | (c & 0xf00u) << 8;   // two codes, one a half: E2M1 is an FP16's top bits, over 2^14
        const uint32_t b = (n & 0x00080008u) << 12 | (n & 0x00070007u) << 9;
        const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&b), up), sc2);
        out[j] = *reinterpret_cast<const uint32_t*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// ---- the union of a tile's selections: ascending blocks, a byte of membership per cell ----
__global__ void __launch_bounds__(256) union_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                                    int n_q, int cap, int limit, UnionTile* __restrict__ tiles,
                                                    int* __restrict__ part_done, int n_kv_heads) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int q = blockIdx.x * UQ + w;
    const int n = q < n_q ? __ldg(steps + (size_t) q * kStepCount + kStepWidth) : 0;
    const int32_t* my = ids + (size_t) q * cap;
    UnionTile& tile = tiles[blockIdx.x];
    if (part_done && t < n_kv_heads) part_done[(size_t) blockIdx.x * n_kv_heads + t] = 0;
    int hi = n > 0 ? __ldg(my + n - 1) >> 2 : -1;
    if (lane == 0) wmax[w] = hi;
    __syncthreads();
    hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);
    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();
        for (int i = lane; i < n; i += 32) {
            const int b = (__ldg(my + i) >> 2) - b0;
            if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        // exclusive scan of the words' bit counts: four words a thread
        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = i < nw ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();
        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += i < w ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {   // uniform across the block
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }
        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < UCAP) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();   // the entries are written (and visible to the block) before their memberships
        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i), b = (cell >> 2) - b0;
            if (b >= 0 && b < UWIN) {
                const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                if (r < UCAP) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
            }
        }
        base += total;
        __syncthreads();
    }
    const unsigned lv = __ballot_sync(0xffffffffu, n > 0);
    if (lane == 0) wsum[w] = lv != 0u;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0;
        for (int i = 0; i < 8; ++i) m |= (unsigned) wsum[i] << i;
        tile.count = min(base, UCAP);
        tile.live = m;
    }
}

// ---- the attention over a tile's union: one CTA per (tile, KV head), a warp per query ----
template <bool Q8>
struct UnionSmem {
    static constexpr int N = Q8 ? 64 : 32;   // keys a stage
    union {
        struct {
            // Q8: dec holds the decoded FP16 tile (K, then V); the packed slot behind it the next codes and scales.
            // FP16: K in dec[0, N*256), V in dec[N*256, 2*N*256).
            alignas(16) uint16_t dec[Q8 ? N * 256 : 2 * N * 256];
            alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
            alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
        } c;
        alignas(16) uint16_t queries[8 * UHEADS * 256];
    };
    int rows[N];
    unsigned mask[N / 4];
};

// ---- the attention over a tile's union: one CTA per (tile, KV head), a warp per query ----
constexpr int UTHREADS_GFX12 = 128;   // 4 warps/CTA, 2 queries per warp -> 100% full 16x16x16 WMMA (16 cols = 2 queries x 8 heads)
constexpr int UMIN_BLOCKS_GFX12 = 3;  // N=32 Q8 LDS is 16.2 KiB -> 3 WGs/CU = 12 full warps/CU (3 waves/SIMD)

template <bool Q8>
struct UnionSmemGfx12 {
    static constexpr int N = 32;             // 16.2 KiB LDS on RDNA4/RDNA3 FP16, 25 KiB on RDNA3 Q8
    int rows[N];
    unsigned mask[N / 4];
    struct {
        alignas(16) uint16_t dec[Q8 ? N * 256 : 2 * N * 256];
#if !defined(__gfx1200__) && !defined(__gfx1201__)
        alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
        alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
#endif
    } c;
};

typedef float wmma_v8f32_u __attribute__((ext_vector_type(8), aligned(4)));
struct UnionParts {
    float* state;   // [group][head][part][kPartFloats]
    int* done;      // [group][head]: finished CTAs (zeroed by union_kernel)
    int n;          // 1: off
};
constexpr int kPartRow = 16 * 8 + 2;            // a thread's acc, mx, sum
constexpr int kPartFloats = 128 * kPartRow;

template <int KV, bool GATE, bool BF>
__global__ void __launch_bounds__(UTHREADS_GFX12, KV != KV_FP16 ? UMIN_BLOCKS_GFX12 : 1)
    union_attn_gfx12_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                      int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                      uint16_t* __restrict__ o16, RowQ rq, UnionParts up) {
    constexpr bool Q8 = KV != KV_FP16;   // decoded into one FP16 tile, K then V
    using S = UnionSmemGfx12<Q8>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // RDNA3/4: 2 queries per warp (l_col 0..7 = query 2*warp, l_col 8..15 = query 2*warp+1) fills all 16 WMMA columns.
    using wmma_v8f16 = _Float16 __attribute__((ext_vector_type(8)));
    using wmma_v8f32 = float __attribute__((ext_vector_type(8)));
    const int l_col = lane & 15, l_half = lane >> 4;
    const int q_local = warp * 2 + (l_col >> 3);
    const int h_local = l_col & 7;
    const int qi = group * UQ + q_local;
    const bool live = qi < n_q && ((tile.live >> q_local) & 1u);
    const size_t q_row_base = (qi < n_q) ? (((size_t) qi * n_head + head * UHEADS + h_local) * 256) : 0;
    __syncthreads();

    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;
    const uint16_t* kh = p.k_pool;
    const uint16_t* vh = p.v_pool;

    // rows and membership of the stage starting at union key `start`: fetched a stage ahead into registers (the
    // union's entry, then the page table: dependent loads), published at the stage's turn
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    auto write_rows = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
    };
    auto stage_expand = [&](bool key) {
        if constexpr (KV == KV_NVFP4) {
            const uint8_t* pool = reinterpret_cast<const uint8_t*>(key ? p.k_q4 : p.v_q4);
            for (int i = t; i < N * 32; i += UTHREADS_GFX12) {
                const int row = i >> 5, d = (i & 31) << 3;
                const long long r = s.rows[row];
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) =
                    r >= 0 ? nv4_values8(pool + (size_t) r * NV4_ROW, d) : make_uint4(0, 0, 0, 0);
            }
        } else if constexpr (Q8) {
            const int8_t* codes = key ? kq : vq;
            const uint16_t* sc_ptr = key ? ksc : vsc;
            for (int i = t; i < N * 32; i += UTHREADS_GFX12) {
                const int row = i >> 5, d = (i & 31) << 3;
                const long long r = s.rows[row];
                uint4 res = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(codes + (size_t) r * 256 + d));
                    const __half sc0 = __ushort_as_half(__ldg(sc_ptr + (size_t) r * 4 + (d >> 6)));
                    const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                    const __half2 sc2 = __halves2half2(sc, sc);
                    unsigned out[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                        const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                        const unsigned bias = 0x64806480u;
                        const __half2 cc = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                   *reinterpret_cast<const __half2*>(&bias));
                        const __half2 v = __hmul2(cc, sc2);
                        out[j] = *reinterpret_cast<const unsigned*>(&v);
                    }
                    res = make_uint4(out[0], out[1], out[2], out[3]);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = res;
            }
        } else {
            const uint16_t* pool = key ? kh : vh;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
            for (int i = t; i < N * 32; i += UTHREADS_GFX12) {
                const int row = i >> 5, d = (i & 31) << 3;
                const long long r = s.rows[row];
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    (void) up;
    auto lds_sync = []() {
        asm volatile("s_wait_dscnt 0" ::: "memory");
        __builtin_amdgcn_s_barrier_signal(-1);
        __builtin_amdgcn_s_barrier_wait(-1);
        asm volatile("" ::: "memory");
    };
    wmma_v8f32 acc[16];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n] = {0, 0, 0, 0, 0, 0, 0, 0};
    float mx = -INFINITY, smx = 0.0f, sum = 0.0f;
    constexpr float scale = 1.4426950408889634f / 16.0f;
    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage_expand(true);
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        lds_sync();
        if constexpr (!Q8) stage_expand(false);
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x03030303u << (warp * 2))));
        wmma_v8f32 score[N / 16];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n] = mine ? wmma_v8f32{0, 0, 0, 0, 0, 0, 0, 0}
                            : wmma_v8f32{-INFINITY, -INFINITY, -INFINITY, -INFINITY,
                                         -INFINITY, -INFINITY, -INFINITY, -INFINITY};
        }
        if (mine) {
#pragma unroll 1
            for (int k = 0; k < 16; ++k) {
                const int d = k * 16 + l_half * 8;
                uint4 qv = make_uint4(0, 0, 0, 0);
                if (qi < n_q) {
                    const size_t at = q_row_base + d;
                    if constexpr (BF) {
                        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                        qv = make_uint4(pack_h2(bf_lo(r0.x), bf_hi(r0.x)), pack_h2(bf_lo(r0.y), bf_hi(r0.y)),
                                        pack_h2(bf_lo(r0.z), bf_hi(r0.z)), pack_h2(bf_lo(r0.w), bf_hi(r0.w)));
                    } else {
                        const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                        const float4 x0 = __ldg(src), y0 = __ldg(src + 1);
                        qv = make_uint4(pack_h2(x0.x, x0.y), pack_h2(x0.z, x0.w), pack_h2(y0.x, y0.y), pack_h2(y0.z, y0.w));
                    }
                }
                wmma_v8f16 qf;
                __builtin_memcpy(&qf, &qv, 16);
#pragma unroll
                for (int n = 0; n < N / 16; ++n) {
                    const int r = n * 16 + l_col;
                    const wmma_v8f16 kf = *reinterpret_cast<const wmma_v8f16*>(s.c.dec + r * 256 + swz(r, d));
                    score[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf, score[n]);
                }
            }
#pragma unroll
            for (int n = 0; n < N / 16; ++n) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = n * 16 + l_half * 8 + i;
                    if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + q_local)))) score[n][i] = -INFINITY;
                }
            }
        }
        if constexpr (Q8) {
            lds_sync();
            stage_expand(false);
        }
        lds_sync();
        if constexpr (Q8) {
            if (start + N < end) write_rows(ahead);
        } else if (start + N < end) {
            publish(ahead);
            stage_expand(true);
            ahead = fetch(start + 2 * N);
        }
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (mine) {
        float m = -INFINITY;
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) m = fmaxf(m, score[n][i]);
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 16));
        const float prev = mx;
        mx = fmaxf(mx, m);
        smx = mx == -INFINITY ? 0.0f : mx * scale;
        const float alpha = ex2(__fmaf_rn(prev, scale, -smx));
        wmma_v8f16 pf[N / 16];
        float ts = 0.0f;
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            wmma_v8f16 pv;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float pr = ex2(__fmaf_rn(score[n][i], scale, -smx));
                ts += pr;
                pv[i] = static_cast<_Float16>(pr);
            }
            pf[n] = pv;
        }
        sum = __fmaf_rn(sum, alpha, ts);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[n][i] *= alpha;
            const int d = n * 16 + l_col;
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                uint16_t vh[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = k * 16 + l_half * 8 + i;
                    vh[i] = vs[r * 256 + swz(r, d)];
                }
                wmma_v8f16 vf;
                __builtin_memcpy(&vf, vh, 16);
                acc[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf[k], acc[n]);
            }
        }
        }
        if constexpr (Q8) {
            if (start + N < end) {
                lds_sync();
                stage_expand(true);
                ahead = fetch(start + 2 * N);
            }
        }
    }
    float pmax = 0.0f;
    if (live) {
        const float l = sum + __shfl_xor_sync(0xffffffffu, sum, 16);
        float inv = l > 0.0f ? 1.0f / l : 0.0f;
        const int h = head * UHEADS + h_local;
        if constexpr (KV == KV_NVFP4) {   // turned back: dim 16 n + 8 l_half + i, all but l_half's bit in this lane's registers
            inv *= 0.0625f;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int len = 1; len < 8; len <<= 1)
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        if (!(i & len)) {
                            const float x = acc[n][i], y = acc[n][i + len];
                            acc[n][i] = x + y, acc[n][i + len] = x - y;
                        }
#pragma unroll
            for (int len = 1; len < 16; len <<= 1)
#pragma unroll
                for (int n = 0; n < 16; ++n)
                    if (!(n & len)) {
                        const wmma_v8f32 x = acc[n], y = acc[n + len];
                        acc[n] = x + y, acc[n + len] = x - y;
                    }
            const float sg = l_half ? -1.0f : 1.0f;
#pragma unroll
            for (int n = 0; n < 16; ++n)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[n][i] = fmaf(acc[n][i], sg, __shfl_xor_sync(0xffffffffu, acc[n][i], 16));
        }
#pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int d = n * 16 + l_half * 8;
            const size_t at = ((size_t) qi * n_head + h) * 256 + d;
            if constexpr (GATE) {
                const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                float g8[8];
                if constexpr (BF) {
                    const uint4 gw = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qfull) + gat);
                    g8[0] = bf_lo(gw.x); g8[1] = bf_hi(gw.x); g8[2] = bf_lo(gw.y); g8[3] = bf_hi(gw.y);
                    g8[4] = bf_lo(gw.z); g8[5] = bf_hi(gw.z); g8[6] = bf_lo(gw.w); g8[7] = bf_hi(gw.w);
                } else {
                    const float4* gp = reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat);
                    const float4 g0 = gp[0], g1 = gp[1];
                    g8[0] = g0.x; g8[1] = g0.y; g8[2] = g0.z; g8[3] = g0.w;
                    g8[4] = g1.x; g8[5] = g1.y; g8[6] = g1.z; g8[7] = g1.w;
                }
                uint16_t out8[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __half gx = __float2half_rn((acc[n][i] * inv) * (1.0f / (1.0f + expf(-g8[i]))));
                    pmax = fmaxf(pmax, fabsf(__half2float(gx)));
                    out8[i] = __half_as_ushort(gx);
                }
                *reinterpret_cast<uint4*>(o16 + at) = *reinterpret_cast<const uint4*>(out8);
            } else {
                float4 o0 = make_float4(acc[n][0] * inv, acc[n][1] * inv, acc[n][2] * inv, acc[n][3] * inv);
                float4 o1 = make_float4(acc[n][4] * inv, acc[n][5] * inv, acc[n][6] * inv, acc[n][7] * inv);
                float4* dst = reinterpret_cast<float4*>(attn + at);
                dst[0] = o0;
                dst[1] = o1;
            }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 4));
        pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 16));
        if ((lane == 0 || lane == 8) && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        const int sub_lane = h_local + l_half * 8;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, sub_lane, 16);
    }
}

// ---- split-D: a tile whose union passed the cap, one CTA per (query, KV head) over the query's own cells ----
// Adapted from NInfer's sparse_gqa/rtx5090/split_d.cuh (sparse_gqa_split_d_kernel, the block union's fallback): eight
// warps as four sequence warps (16 keys of a 64-key stage each) times two D warps (a half of the head dimension each).
// The D warps of a sequence warp add their partial logits through shared memory, then each accumulates its half of the
// value rows; the four sequence states merge at the end. Every MMA column is a query head (QK = K Q^T, PV = V^T P).
template <bool Q8>
struct SplitSmemC;

template <>
struct SplitSmemC<true> {
    static constexpr int N = 64;
    alignas(16) uint16_t dec[N * 256];
    alignas(16) uint8_t codes[N * 256];
    alignas(16) uint16_t scales[N * 4];
};

template <>
struct SplitSmemC<false> {
    static constexpr int N = 64;
    union {
        // HIP has 64 KiB LDS and synchronous cp16, so K and V share one 32 KiB stage buffer.
        alignas(16) uint16_t dec[N * 256];
        alignas(16) uint8_t codes[16];
        alignas(16) uint16_t scales[8];
    };
};

template <bool Q8>
struct SplitSmem {
    static constexpr int N = 64;
    union {
        SplitSmemC<Q8> c;
        alignas(16) uint16_t queries[UHEADS * 256];
        struct {
            alignas(16) float out[4 * UHEADS * 256];
            float mxs[4 * UHEADS], sums[4 * UHEADS];
        } fin;
    };
};
// INT8: two CTAs an SM (sm_120 has 100 KiB of shared memory an SM, 1 KiB of it reserved per CTA); the D warps' logits
// go through each warp's expired K slice (NInfer's ReuseKeyTile) to stay within it
static_assert(sizeof(SplitSmem<true>) + 64 <= 50176, "split-D INT8 shared memory past two CTAs an SM");

template <int KV, bool GATE, bool BF>
__global__ void __launch_bounds__(256, 2)
    split_d_kernel(const void* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                   const int32_t* __restrict__ steps, int cap, const UnionTile* __restrict__ tiles, int n_q,
                   int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                   uint16_t* __restrict__ o16, RowQ rq) {
    constexpr bool Q8 = KV == KV_INT8;   // NVFP4 decodes on its way in and stages as FP16
    using S = SplitSmem<Q8>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int qi = blockIdx.x, head = blockIdx.z;
    if (tiles[qi / UQ].count != UFALLBACK) return;
    const int end = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    if (end <= 0) return;
    const int32_t* my = ids + (size_t) qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int seq = warp >> 1, slice = warp & 1;
    const int n_head = n_kv_heads * UHEADS;

    for (int i = t; i < UHEADS * 32; i += 256) {
        const int h = i / 32, d = (i % 32) * 8;
        const size_t at = ((size_t) qi * n_head + head * UHEADS + h) * 256 + d;
        if constexpr (BF) {
            const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                           pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
        } else {
            const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
            const float4 x = __ldg(src), y = __ldg(src + 1);
            *reinterpret_cast<uint4*>(s.queries + h * 256 + swz(h, d)) =
                make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
        }
    }
    __syncthreads();
    unsigned qf[8][2];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int r = lane & 7, d = (slice * 8 + k) * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    // Each sequence-warp pair (warps 2·seq and 2·seq+1) owns its 16 keys end to end: it fetches their rows, stages and
    // decodes them, and runs QK and PV on them. The stage loop therefore syncs only the pair (a 64-thread named
    // barrier), never the CTA. Both warps hold the pair's rows (lane L: key L%16), so no rows go through shared memory.
    // immediate barrier ids: a register id makes the compiler reserve all sixteen, one CTA an SM
    const auto pair_sync = [&]() {
        __syncthreads();
    };
    const int first_key = seq * 16;
    // the stage's rows: the cell, then the page table (dependent loads), then the row. Each step is issued a stage
    // before the next needs it, so no warp waits on a load it has just issued.
    constexpr int kNoCell = -2147483647 - 1;   // a key past the end (a stored cell is never this)
    const auto load_cell = [&](int start) {
        const int key = start + first_key + (lane & 15);
        return key < end ? __ldg(my + key) : kNoCell;
    };
    const auto load_page = [&](int cell) { return cell != kNoCell ? __ldg(p.page_table + cell / page_size) : 0; };
    const auto make_row = [&](int cell, int page) {
        return cell != kNoCell ? (page * n_kv_heads + head) * page_size + (cell % page_size) : -1;
    };
    auto stage = [&](bool key, int rows) {
        if constexpr (Q8) {
            const int8_t* codes = key ? p.k_q : p.v_q;
            const uint16_t* sc = key ? p.k_scale : p.v_scale;
            // each D warp stages its own half's codes and scales: the half it decodes for K
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = j * 4 + (lane >> 3), c = slice * 8 + (lane & 7);
                const int r = __shfl_sync(0xffffffffu, rows, k);
                uint8_t* dst = s.c.codes + (first_key + k) * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (lane < 16) {
                uint16_t* dst = s.c.scales + (first_key + lane) * 4 + slice * 2;
                if (rows >= 0) cp4(dst, sc + (size_t) rows * 4 + slice * 2);
                else *reinterpret_cast<unsigned*>(dst) = 0u;
            }
        } else {
            constexpr bool kSharedKV = true;
            const uint16_t* pool = key ? p.k_pool : p.v_pool;
            uint16_t* base = s.c.dec + ((kSharedKV || key) ? 0 : N * 256);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int k = slice * 8 + j, row = first_key + k, d = lane * 8;
                const int r = __shfl_sync(0xffffffffu, rows, k);
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r < 0) *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
                else if constexpr (KV == KV_NVFP4)
                    *reinterpret_cast<uint4*>(dst) = nv4_values8(reinterpret_cast<const uint8_t*>(key ? p.k_q4 : p.v_q4) + (size_t) r * NV4_ROW, d);
                else cp16(dst, pool + (size_t) r * 256 + d);
            }
        }
    };
    // decodes one D half of the pair's 16 rows (the swizzle stays inside the half)
    auto expand = [&](int half) {
        if constexpr (Q8) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = first_key + j * 2 + (lane >> 4), d = half * 128 + (lane & 15) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                // a group saved before the write clamp holds inf: inf * 0 is a NaN, so the scale reads as 0
                const __half sc0 = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                const __half2 sc2 = __halves2half2(sc, sc);
                unsigned out[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
                    const unsigned b = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[i] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
        }
    };

    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;

    int cell0 = load_cell(0);
    int rows = make_row(cell0, load_page(cell0));
    stage(true, rows);
    cp_commit();
    int a_cell = load_cell(N);
    int a_page = load_page(a_cell);
    int c2 = load_cell(2 * N);
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        pair_sync();   // K arrived (and the previous stage's PV is done with the decoded tile)
        constexpr bool kSharedKV = !Q8;
        expand(slice);   // each D warp decodes the K half it staged and reads
        __syncwarp();   // ... and only then stages V's codes over that half
        if constexpr (!kSharedKV) {
            stage(false, rows);
            cp_commit();
        }
        float score[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned kf[4];
            const int r = first_key + (lane & 7) + ((lane >> 3) & 1) * 8;
            const int d = (slice * 8 + k) * 16 + (lane >> 4) * 8;
            ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
            mma(score, kf, qf[k][0], qf[k][1]);
        }
        // the partial logits into this warp's expired K slice (its 16 keys' rows, its half of the dimensions: no other
        // warp reads it, and the swizzle stays inside the half)
        __syncwarp();
        *reinterpret_cast<float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 + slice * 128 + (lane & 7) * 8) =
            make_float4(score[0], score[1], score[2], score[3]);
        cp_wait0();
        pair_sync();   // QK done with K in both warps, the partner's logits published, V arrived
        {
            const float4 x = *reinterpret_cast<const float4*>(s.c.dec + (first_key + (lane >> 3)) * 256 +
                                                              (slice ^ 1) * 128 + (lane & 7) * 8);
            // addition is commutative: both D warps hold the same logits
            score[0] += x.x; score[1] += x.y; score[2] += x.z; score[3] += x.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (start + first_key + gid + (j / 2) * 8 >= end) score[j] = -INFINITY;
        // each D warp decodes V into the partner's half: the only bytes of it still read are the partner's logits,
        // which this warp has just read
        __syncwarp();
        if constexpr (kSharedKV) {
            pair_sync();   // both warps done reading partner logits from s.c.dec before V overwrites it
            stage(false, rows);
        } else {
            expand(slice ^ 1);
        }
        pair_sync();   // V decoded/staged (and the K area's logits read before the next K lands)
        const uint16_t* vs = s.c.dec + ((Q8 || kSharedKV) ? 0 : N * 256);
        if constexpr (!kSharedKV) {
            if (start + N < end) {
                rows = make_row(a_cell, a_page);
                stage(true, rows);
                cp_commit();
                a_cell = c2;
                a_page = load_page(a_cell);
                c2 = load_cell(start + 3 * N);
            }
        }
        float m[2] = {fmaxf(score[0], score[2]), fmaxf(score[1], score[3])};
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[2];
        float ts[2] = {0.0f, 0.0f};
        {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
            unsigned vf[4];
            const int r = first_key + (lane & 7) + (lane >> 4) * 8;
            const int d = (slice * 8 + n) * 16 + ((lane >> 3) & 1) * 8;
            ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
            mma(acc[n], vf, pf[0], pf[1]);
        }
        if constexpr (kSharedKV) {
            if (start + N < end) {
                pair_sync();   // PV done reading V before next stage's K overwrites s.c.dec
                rows = make_row(a_cell, a_page);
                stage(true, rows);
                a_cell = c2;
                a_page = load_page(a_cell);
                c2 = load_cell(start + 3 * N);
            }
        }
    }
    cp_wait0();
    __syncthreads();
    // the sequence warps' states: unnormalized rows [seq][head][256], the log2 maximum and the sum per head
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        float l = sum[h];
#pragma unroll
        for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
        if (gid == 0 && slice == 0) {
            s.fin.mxs[seq * UHEADS + lid * 2 + h] = l > 0.0f ? smx[h] : -INFINITY;
            s.fin.sums[seq * UHEADS + lid * 2 + h] = l;
        }
    }
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            s.fin.out[(seq * UHEADS + lid * 2 + j % 2) * 256 + (slice * 8 + n) * 16 + gid + (j / 2) * 8] = acc[n][j];
    __syncthreads();
    float pmax = 0.0f;   // this thread's largest |stored value| (as FP16)
    {
        const int h = warp;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < 4; ++w) M = fmaxf(M, s.fin.mxs[w * UHEADS + h]);
        float wt[4], denom = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float mw = s.fin.mxs[w * UHEADS + h];
            wt[w] = mw == -INFINITY ? 0.0f : ex2(mw - M);
            denom = __fmaf_rn(wt[w], s.fin.sums[w * UHEADS + h], denom);
        }
        const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = 0.0f;
#pragma unroll
            for (int w = 0; w < 4; ++w) a = __fmaf_rn(wt[w], s.fin.out[(w * UHEADS + h) * 256 + lane * 8 + i], a);
            v[i] = a * inv;
        }
        if constexpr (KV == KV_NVFP4) {   // turned back: dim 8 lane + i
#pragma unroll
            for (int len = 1; len < 8; len <<= 1)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (!(i & len)) {
                        const float x = v[i], y = v[i + len];
                        v[i] = x + y, v[i + len] = x - y;
                    }
#pragma unroll
            for (int len = 1; len < 32; len <<= 1)
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = fmaf(v[i], lane & len ? -1.0f : 1.0f, __shfl_xor_sync(0xffffffffu, v[i], len));
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] *= 0.0625f;
        }
        const int hh = head * UHEADS + h;
        const size_t at = ((size_t) qi * n_head + hh) * 256 + lane * 8;
        if constexpr (GATE) {
            const size_t gat = ((size_t) qi * n_head + hh) * 512 + 256 + lane * 8;
            float gg[8];
            if constexpr (BF) {
                const uint4 r = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(qfull) + gat);
                const unsigned w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) { gg[2 * i] = bf_lo(w[i]); gg[2 * i + 1] = bf_hi(w[i]); }
            } else {
                const float4* g = reinterpret_cast<const float4*>(static_cast<const float*>(qfull) + gat);
                const float4 g0 = g[0], g1 = g[1];
                const float t8[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) gg[i] = t8[i];
            }
            unsigned short r16[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half g = __float2half_rn(v[i] * (1.0f / (1.0f + expf(-gg[i]))));
                pmax = fmaxf(pmax, fabsf(__half2float(g)));
                r16[i] = __half_as_ushort(g);
            }
            *reinterpret_cast<uint4*>(o16 + at) = *reinterpret_cast<const uint4*>(r16);
        } else {
            float4* dst = reinterpret_cast<float4*>(attn + at);
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        __shared__ float red[8];
        pmax = wavefire::prefill::i8::block_amax<256>(pmax, red);
        if (t == 0) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, qi, n_kv_heads)) return;
        rowq_emit(rq, o16, qi, n_kv_heads, t, 256);
    }
}

// The shared-memory opt-in of a kernel, once a device (it also loads the kernel: lazy loading takes tens of milliseconds
// at the first call, which qsa_prompt_union_warm moves to the start)
template <int KV, bool GATE, bool BF>
bool split_d_ready() {
    static std::atomic<bool> attr[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(split_d_kernel<KV, GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int) sizeof(SplitSmem<KV == KV_INT8>)) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}
template <bool Q8>
static int union_smem_gfx12_bytes() {
    return (int) sizeof(UnionSmemGfx12<Q8>);
}
template <int KV, bool GATE, bool BF>
bool union_attn_ready() {
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(union_attn_gfx12_kernel<KV, GATE, BF>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 union_smem_gfx12_bytes<KV != KV_FP16>()) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    return true;
}

template <int KV, bool GATE, bool BF>
bool launch_split_d(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                    const UnionTile* tiles, int64_t n_q, const QsaShapes& s, float* attn, const void* qf,
                    uint16_t* o16, RowQ rq, cudaStream_t st) {
    if (!split_d_ready<KV, GATE, BF>()) return false;
    const int bytes = (int) sizeof(SplitSmem<KV == KV_INT8>);
    // one KV head's pages stay resident across neighboring query CTAs (z is the head)
    split_d_kernel<KV, GATE, BF><<<dim3((unsigned) n_q, 1, (unsigned) s.n_head_kv), 256, bytes, st>>>(
        q, pools, ids, steps, (int) cap, tiles, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq);
    return true;
}

template <int KV, bool GATE, bool BF>
bool launch_attn(const void* q, const QsaAttnPools& pools, const UnionTile* tiles, int groups, int64_t n_q,
                 const QsaShapes& s, float* attn, const void* qf, uint16_t* o16, RowQ rq, UnionParts up, cudaStream_t st) {
    if (!union_attn_ready<KV, GATE, BF>()) return false;
    const int bytes = union_smem_gfx12_bytes<KV != KV_FP16>();
    union_attn_gfx12_kernel<KV, GATE, BF><<<dim3((unsigned) groups, (unsigned) s.n_head_kv, (unsigned) up.n), UTHREADS_GFX12, bytes, st>>>(
        q, pools, tiles, (int) n_q, (int) s.n_head_kv, (int) s.page_size, attn, qf, o16, rq, up);
    return true;
}

template <bool BF>
bool union_impl(const void* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const void* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    if (n_q <= 0) return true;
    if (s.head_dim != 256 || s.n_head != (int64_t) UHEADS * s.n_head_kv || s.idx_block != 4 || cap <= 0 || !ids ||
        !steps || !pools.page_table || cap > 4 * 513 || scratch == nullptr ||
        scratch_bytes < qsa_prompt_union_scratch_bytes(n_q) || (q_codes && (!q_full || !q_scales || s.n_head_kv > 8)))
        return false;
    const bool nv4 = pools.kv_fp4 && pools.k_q4 != nullptr && pools.v_q4 != nullptr;
    if (pools.k_q80 || pools.v_q51 || (!nv4 && (pools.k_q4 || pools.v_q4))) return false;
    const bool q8 = !nv4 && pools.k_q != nullptr;
    if (!nv4 && (q8 ? (!pools.v_q || !pools.k_scale || !pools.v_scale) : (!pools.k_pool || !pools.v_pool))) return false;
    cudaStream_t st = (cudaStream_t) stream;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(((uintptr_t) scratch + 255) & ~(uintptr_t) 255);
    const int groups = (int) ((n_q + UQ - 1) / UQ);
    RowQ rq{q_codes, q_scales, reinterpret_cast<int*>(tiles + groups), nullptr};
    rq.pamax = reinterpret_cast<float*>(rq.count + n_q);
    if (q_codes) cudaMemsetAsync(rq.count, 0, (size_t) n_q * sizeof(int), st);
    // the cap: WAVEFIRE_QSA_UNION_CAP (blocks, 1 .. ULIMIT) for a sweep, else ULIMIT; the output is deterministic for a cap
    static const int limit = [] {
        const char* e = std::getenv("WAVEFIRE_QSA_UNION_CAP");
        const int v = e ? std::atoi(e) : ULIMIT;
        return v < 1 ? 1 : v > ULIMIT ? ULIMIT : v;
    }();
    UnionParts up{nullptr, nullptr, 1};
    union_kernel<<<groups, 256, 0, st>>>(ids, steps, (int) n_q, (int) cap, limit, tiles, up.done, (int) s.n_head_kv);
    const bool gate = q_full != nullptr;
    bool ok;
    // the tiles within the cap walk their union; the wider ones take split-D, per query
    const auto run = [&]<int KV>() {
        return gate ? launch_attn<KV, true, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, up, st) &&
                          launch_split_d<KV, true, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st)
                    : launch_attn<KV, false, BF>(q, pools, tiles, groups, n_q, s, attn, q_full, out16, rq, up, st) &&
                          launch_split_d<KV, false, BF>(q, pools, ids, steps, cap, tiles, n_q, s, attn, q_full, out16, rq, st);
    };
    if (nv4) ok = run.template operator()<KV_NVFP4>();
    else if (q8) ok = run.template operator()<KV_INT8>();
    else ok = run.template operator()<KV_FP16>();
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        wavefire::log::error("wavefire", "qsa_prompt_attn_union: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return ok;
}

}  // namespace

void qsa_prompt_union_warm() {
    cudaFuncAttributes a;
    (void) cudaFuncGetAttributes(&a, union_kernel);
    (void) cudaGetLastError();
    // the int8 KV's gated kernels (the prompt's default): their first call otherwise loads them inside the first prompt
    (void) union_attn_ready<KV_INT8, true, true>();
    (void) split_d_ready<KV_INT8, true, true>();
}
uint64_t qsa_prompt_union_scratch_bytes(int64_t n_q) {
    // the tiles, then RowQ's per-row counters and part amaxes (up to 8 KV heads)
    return (uint64_t) ((n_q + UQ - 1) / UQ) * sizeof(UnionTile) + 256 + (uint64_t) n_q * (sizeof(int) + 8 * sizeof(float));
}

bool qsa_prompt_attn_union(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, const float* q_full, uint16_t* out16,
                           int64_t n_q, void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes,
                           float* q_scales) {
    return union_impl<false>(q, pools, ids, steps, cap, s, attn, q_full, out16, n_q, scratch, scratch_bytes, stream,
                             q_codes, q_scales);
}
bool qsa_prompt_attn_union_bf16(const uint16_t* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, const uint16_t* q_full, uint16_t* out16, int64_t n_q,
                                void* scratch, uint64_t scratch_bytes, void* stream, int8_t* q_codes, float* q_scales) {
    return union_impl<true>(q, pools, ids, steps, cap, s, nullptr, q_full, out16, n_q, scratch, scratch_bytes, stream,
                            q_codes, q_scales);
}

}  // namespace wavefire::kernels
