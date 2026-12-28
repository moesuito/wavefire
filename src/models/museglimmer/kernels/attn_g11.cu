// src/models/museglimmer/kernels/attn_g11.cu - the decode attention of one conversation's window on the matrix
// units.  a kernel of one row a block reads a tree window's keys once a row (16 rows: 16 times, 6 ms a global layer at 125,000 keys); here
// kRG rows share a block's keys, a tree's rows too: the keys before the window are every row's own, and the window's cells are
// loaded once, each row picking its ancestors' among them.
//
// A row's keys are cut into slices on a fixed grid of positions whose step follows from the row's own position, a slice into
// tiles of 16; the slices' unnormalized outputs are merged in their order.  So a row's bits depend on nothing beside it, and
// a tree's row has the bits of a window over its own path.  A = keys (row = lane & 15) x B = the 16 query heads of a key/value
// head (column = lane & 15), then A = the values' dims x B = the probabilities.  Queries, keys, values and probabilities are
// fp16 as in the prompt attention, sums and softmax fp32.
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::museglimmer {

#if defined(BASALT_BACKEND_HIP)
namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim, KS = HD / 16, G = 16;   // query heads a key/value head
constexpr int kKLd = HD + 8, kVLd = 32 + 8;          // halves a key's row and a value dim's 32 keys take in shared memory

struct G11 {
    const float* q;
    const int32_t* pos;
    const float* gate;
    int64_t ld_gate;
    SegKv kv;
    float* out;
    uint16_t* act;
    const int32_t* tree;
    int rows, n_kv, window, lb, n;   // lb: log2 of the shortest slice, n: slices a row has at most
};

// log2 of the keys a slice of a row at `pos` holds: at most 64 slices
__device__ __forceinline__ int slice_log(const G11& a, int pos) {
    return a.window > 0 ? a.lb : max(a.lb, 32 - __clz(pos) - 6);
}
// slice place `c` of the row: its first and last key, or an empty range.  A window's slices go round the places.
__device__ __forceinline__ void slice_of(const G11& a, int pos, int c, int& lo, int& hi) {
    const int lg = slice_log(a, pos), first = a.window > 0 && pos - a.window + 1 > 0 ? pos - a.window + 1 : 0;
    const int s0 = first >> lg, s = a.window > 0 ? s0 + (c - s0 % a.n + a.n) % a.n : c;
    lo = max(first, s << lg), hi = (int) min((int64_t) pos, (((int64_t) s + 1) << lg) - 1);
}

#if defined(BASALT_HIP_GFX11)
using v16h = _Float16 __attribute__((ext_vector_type(16)));
using v8f = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ uint32_t other_half(uint32_t u) {   // the lane 16 away
    return __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// channels 8 c .. + 7 of head h in cell `cell`, as fp16
template <int KF>
__device__ __forceinline__ uint4 channels(const void* base, int64_t cs, int64_t cell, int n_kv, int h, int c) {
    const uint8_t* p = static_cast<const uint8_t*>(base) + cell * cs;
    if constexpr (KF == (int) KvType::F16) return *reinterpret_cast<const uint4*>(p + (h * HD + 8 * c) * 2);
    if constexpr (KF == (int) KvType::N4)
        return kv4_decode8(*reinterpret_cast<const uint32_t*>(p + h * (HD / 2) + 4 * c), p[n_kv * (HD / 2) + h * (HD / kKvGroup4) + c / 2]);
    const uint2 w2 = *reinterpret_cast<const uint2*>(p + h * HD + 8 * c);
    const uint32_t w[2] = {w2.x, w2.y};
    __half2 o[4];
    if constexpr (KF == (int) KvType::F8) {
#pragma unroll
        for (int k = 0; k < 4; ++k) o[k] = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (w[k >> 1] >> (16 * (k & 1))), __NV_E4M3));
    } else {
        const float sc = __half2float(reinterpret_cast<const __half*>(p + n_kv * HD)[h * (HD / kKvGroup) + (8 * c) / kKvGroup]);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t u = w[k >> 1] >> (16 * (k & 1));
            o[k] = __floats2half2_rn((float) (int8_t) (u & 0xffu) * sc, (float) (int8_t) ((u >> 8) & 0xffu) * sc);
        }
    }
    uint4 r;
    __builtin_memcpy(&r, o, 16);
    return r;
}
#endif

// grid (rows / kRG, key/value heads, slices): a wave a row
template <int KF, int kRG>
__global__ void __launch_bounds__(kRG * 32) attn_g11_kernel(const G11 a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int kT = kRG * 32, NX = 2 * 512 / kT;   // threads, the 16-byte pieces of 32 keys and values a thread loads
    __shared__ __align__(16) __half Kt[32 * kKLd];
    __shared__ __align__(16) __half Vt[HD * kVLd];
    const int tid = threadIdx.x, lane = tid & 31, row16 = lane & 15, half = lane >> 4;
    const int rg = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int h = blockIdx.y, r0 = blockIdx.x * kRG;
    int kmin = 0x7fffffff, kmax = -1, rlo = 0, rhi = -1;
    for (int j = 0; j < kRG && r0 + j < a.rows; ++j) {
        int lo, hi;
        slice_of(a, a.pos[r0 + j], blockIdx.z, lo, hi);
        if (hi < lo) continue;
        kmin = min(kmin, lo), kmax = max(kmax, hi);
        if (j == rg) rlo = lo, rhi = hi;
    }
    if (kmax < 0) return;
    const bool mine = rhi >= rlo;
    const int row = r0 + (r0 + rg < a.rows ? rg : 0);
    const int32_t* tt = a.tree ? a.tree + (size_t) row * kTreeSlots : nullptr;
    const int w0 = tt ? tt[0] : 0x7fffffff, tw = w0 >> 4;   // the window's first key, the first tile that holds one
    const int t0 = kmin >> 4, t1 = kmax >> 4, te = min(t1, tw - 1);   // tiles t0 .. te: every row's own positions

    v16h qf[KS];
    {
        const float* qp = a.q + ((size_t) row * a.n_kv * G + h * G + row16) * HD;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            __half2 v[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float2 f = *reinterpret_cast<const float2*>(qp + ks * 16 + 2 * u);
                v[u] = __floats2half2_rn(f.x, f.y);
            }
            __builtin_memcpy(&qf[ks], v, 32);
        }
    }
    v8f o[KS];
#pragma unroll
    for (int d = 0; d < KS; ++d) o[d] = {0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY, l = 0.f;

    // 32 keys from `base`: thread t's 16-byte pieces t, t + 128, ... of the keys, then of the values (its places in the tiles)
    uint4 nx[NX];
    const auto fetch = [&](int base, int lo, int hi) {
#pragma unroll
        for (int u = 0; u < NX; ++u) {
            const int i = tid + u % (NX / 2) * kT, j = i >> 4, c = i & 15;
            const int64_t cell = (int64_t) min(max(base + j, lo), hi) % a.kv.cap;
            nx[u] = u < NX / 2 ? channels<KF>(a.kv.k, a.kv.cs, cell, a.n_kv, h, c) : channels<KF>(a.kv.v, a.kv.vcs, cell, a.n_kv, h, c);
        }
    };
    const auto put = [&]() {
#pragma unroll
        for (int u = 0; u < NX / 2; ++u) {
            const int i = tid + u * kT, j = i >> 4, c = i & 15;
            *reinterpret_cast<uint4*>(Kt + j * kKLd + 8 * c) = nx[u];
            __half v[8];
            __builtin_memcpy(v, &nx[NX / 2 + u], 16);
#pragma unroll
            for (int e = 0; e < 8; ++e) Vt[(8 * c + e) * kVLd + j] = v[e];
        }
    };
    // tile `tile` of this wave's row; slot: its place in shared memory, or (tail) the window's cells from tw * 16 on, looked up.  A key
    // that is not the row's has its value zeroed as well as its probability: the matrix unit rounds a pair a b + c 0 by c's exponent too,
    // and with a neighbour's value there a row's last bits hung on the rows beside it.
    const auto tile16 = [&](int tile, int slot, auto tail) {
        constexpr bool kTail = decltype(tail)::value;
        const auto place = [&](int k) {   // of the tile's key k in shared memory, -1: not the row's
            const int key = tile * 16 + k;
            return key < rlo || key > rhi ? -1 : (int) tree_cell(tt, key) - tw * 16;
        };
        int kr = slot * 16 + row16;
        if constexpr (kTail) kr = max(0, place(row16));
        v8f s = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
            const uint4* p = reinterpret_cast<const uint4*>(Kt + kr * kKLd + ks * 16);
            const uint4 two[2] = {p[0], p[1]};
            v16h kf;
            __builtin_memcpy(&kf, two, 32);
            s = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf, qf[ks], s);
        }
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = tile * 16 + half + 2 * i;
            s[i] = key >= rlo && key <= rhi ? s[i] * 1.4426950408889634f : -INFINITY;
            mx = fmaxf(mx, s[i]);
        }
        mx = fmaxf(mx, __uint_as_float(other_half(__float_as_uint(mx))));
        const float mn = fmaxf(m, mx), corr = m == -INFINITY ? 1.f : exp2f(m - mn);
        uint32_t p2[4];
        float sum = 0.f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float x = exp2f(s[2 * i] - mn), y = exp2f(s[2 * i + 1] - mn);
            sum += x, sum += y;
            p2[i] = pack2(x, y);
        }
        l = l * corr + (sum + __uint_as_float(other_half(__float_as_uint(sum))));
        m = mn;
        if (__any_sync(0xffffffffu, corr != 1.f)) {
#pragma unroll
            for (int d = 0; d < KS; ++d)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[d][i] *= corr;
        }
        if (!__any_sync(0xffffffffu, (p2[0] | p2[1] | p2[2] | p2[3]) != 0u)) return;   // nothing left of them in fp16
        uint32_t pw[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {   // even keys from the lower half's lanes, odd ones from the upper's
            const uint32_t z = other_half(p2[i]), ev = half ? z : p2[i], od = half ? p2[i] : z;
            pw[2 * i] = (ev & 0xffffu) | (od << 16), pw[2 * i + 1] = (ev >> 16) | (od & 0xffff0000u);
        }
        v16h pf;
        __builtin_memcpy(&pf, pw, 32);
        if constexpr (kTail) {
            int at[16];
#pragma unroll
            for (int k = 0; k < 16; ++k) at[k] = __builtin_amdgcn_readfirstlane(place(k));
#pragma unroll
            for (int d = 0; d < KS; ++d) {
                __half v[16];
#pragma unroll
                for (int k = 0; k < 16; ++k) v[k] = at[k] < 0 ? __ushort_as_half((unsigned short) 0) : Vt[(d * 16 + row16) * kVLd + at[k]];
                v16h vf;
                __builtin_memcpy(&vf, v, 32);
                o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o[d]);
                asm volatile("" : "+v"(o[d]));
            }
        } else {
            const uint32_t own = (0xffffu << max(0, rlo - tile * 16)) & (0xffffu >> max(0, tile * 16 + 15 - rhi));   // bit k: key k is the row's
            uint32_t keep[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                keep[i] = __builtin_amdgcn_readfirstlane((own >> (2 * i) & 1u ? 0xffffu : 0u) | (own >> (2 * i + 1) & 1u ? 0xffff0000u : 0u));
#pragma unroll
            for (int d = 0; d < KS; ++d) {
                const uint4* p = reinterpret_cast<const uint4*>(Vt + (d * 16 + row16) * kVLd + slot * 16);
                uint4 two[2] = {p[0], p[1]};
                two[0].x &= keep[0], two[0].y &= keep[1], two[0].z &= keep[2], two[0].w &= keep[3];
                two[1].x &= keep[4], two[1].y &= keep[5], two[1].z &= keep[6], two[1].w &= keep[7];
                v16h vf;
                __builtin_memcpy(&vf, two, 32);
                o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(vf, pf, o[d]);
                asm volatile("" : "+v"(o[d]));
            }
        }
    };
    const int m0 = rlo >> 4, m1 = rhi >> 4;   // this wave's tiles
    if (t0 <= te) fetch(t0 * 16, kmin, kmax);
#pragma unroll 1
    for (int t = t0; t <= te; t += 2) {
        put();
        if (t + 2 <= te) fetch(t * 16 + 32, kmin, kmax);
        __syncthreads();
#pragma unroll 1
        for (int u = 0; u < 2; ++u)
            if (mine && t + u >= m0 && t + u <= min(m1, te)) tile16(t + u, u, std::false_type{});
        __syncthreads();
    }
    if (t1 >= tw) {   // the window's own cells and those before them in the tile
        fetch(tw * 16, 0, w0 + a.rows - 1);
        put();
        __syncthreads();
#pragma unroll 1
        for (int t = max(max(m0, tw), t0); mine && t <= m1; ++t) tile16(t, 0, std::true_type{});
    }
    if (!mine) return;
    const size_t at = ((size_t) row * a.n_kv * G + h * G + row16) * a.n + blockIdx.z;
    if (!half) *reinterpret_cast<float2*>(a.out + (size_t) a.rows * a.n_kv * G * a.n * HD + 2 * at) = make_float2(m * 0.6931471805599453f, l);
    float* out = a.out + at * HD;
#pragma unroll
    for (int d = 0; d < KS; ++d)
#pragma unroll
        for (int i = 0; i < 8; ++i) out[d * 16 + half + 2 * i] = o[d][i];
#endif
}

// grid (rows * heads): a row's slices merged in the order of their keys, times sigmoid(gate), as the next product's bf16 rows
template <int N>
__global__ void __launch_bounds__(HD) attn_g11_merge_kernel(const G11 a) {
#if defined(BASALT_HIP_GFX11)
    __shared__ float wt[N];
    __shared__ float inv_l;
    const int H = a.n_kv * G, row = blockIdx.x / H, head = blockIdx.x % H, d = threadIdx.x;
    const int pos = a.pos[row], lg = slice_log(a, pos), first = a.window > 0 && pos - a.window + 1 > 0 ? pos - a.window + 1 : 0;
    const int s0 = first >> lg, n = (pos >> lg) - s0 + 1;
    const size_t at = ((size_t) row * H + head) * a.n;
    const float* part = a.out + at * HD;
    const float2* ml = reinterpret_cast<const float2*>(a.out + (size_t) a.rows * H * a.n * HD) + at;
    const auto place = [&](int c) { return (s0 + c) % a.n; };
    const float gt = a.gate[(size_t) row * a.ld_gate + (size_t) head * HD + d];
    float pv[N];
#pragma unroll
    for (int c = 0; c < N; ++c) pv[c] = c < n ? part[(size_t) place(c) * HD + d] : 0.f;
    if (d == 0) {
        float M = -INFINITY, L = 0.f;
        for (int c = 0; c < n; ++c) M = fmaxf(M, ml[place(c)].x);
        for (int c = 0; c < n; ++c) {
            const float2 v = ml[place(c)];
            const float w = expf(v.x - M);
            wt[c] = w;
            L += v.y * w;
        }
        inv_l = 1.0f / L;
    }
    __syncthreads();
    float A = 0.f;
#pragma unroll
    for (int c = 0; c < N; ++c)
        if (c < n) A += pv[c] * wt[c];
    a.act[((size_t) row * H + head) * HD + d] = bk::bf16_from_f32(A * inv_l * (1.0f / (1.0f + expf(-gt))));
#endif
}

}  // namespace

bool attn_g11(const Attn& d, int rows, cudaStream_t st) {
    static const char* off = std::getenv("BASALT_GLIMMER_ATTN");
    if (d.kv.at.n > 0 || d.stq_suh || d.sh.hd != HD || d.sh.n_head != d.sh.n_kv * G || (off && off[0] == '0') || !basalt::gpu::has_gfx11_wmma())
        return false;
    G11 a;
    a.q = d.q, a.pos = d.pos, a.gate = d.gate, a.ld_gate = d.ld_gate, a.kv = d.kv.c[0], a.out = d.scratch;
    a.act = static_cast<uint16_t*>(d.act), a.tree = d.tree, a.rows = rows, a.n_kv = d.sh.n_kv, a.window = d.sh.window;
    if (!a.kv.cs) a.kv.cs = kv_cell_bytes(d.kv_type, a.n_kv, HD);
    if (!a.kv.vcs) a.kv.vcs = kv_cell_bytes(d.kv_type, a.n_kv, HD);
    a.lb = 7;
    a.n = a.window > 0 ? (a.window >> a.lb) + 2 : (int) std::min<int64_t>(64, ((d.max_keys - 1) >> a.lb) + 1);
    if (a.n > kMaxChunks) return false;
    const auto go = [&](auto rg) {
        constexpr int RG = decltype(rg)::value;
        const auto kernel = d.kv_type == KvType::F16  ? attn_g11_kernel<(int) KvType::F16, RG>
                            : d.kv_type == KvType::N4 ? attn_g11_kernel<(int) KvType::N4, RG>
                            : d.kv_type == KvType::I8 ? attn_g11_kernel<(int) KvType::I8, RG>
                                                      : attn_g11_kernel<(int) KvType::F8, RG>;
        bk::launch_pdl(kernel, dim3((unsigned) (rows + RG - 1) / RG, (unsigned) a.n_kv, (unsigned) a.n), dim3(RG * 32), 0, st, a);
    };
    // more rows a block read the keys fewer times, fewer fill the card with short ones (16 rows: 741 against 969 us at 125,000
    // keys, 54 against 36 at 2,048)
    if (a.window == 0 && d.max_keys > 8192 && rows > 4) go(std::integral_constant<int, 8>{});
    else go(std::integral_constant<int, 4>{});
    const auto merge = a.n <= 10 ? attn_g11_merge_kernel<10> : a.n <= 18 ? attn_g11_merge_kernel<18> : a.n <= 32 ? attn_g11_merge_kernel<32> : attn_g11_merge_kernel<64>;
    bk::launch_pdl(merge, dim3((unsigned) (rows * d.sh.n_head)), dim3(HD), 0, st, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("museglimmer attn_g11: ") + cudaGetErrorString(e));
    return true;
}
#else
bool attn_g11(const Attn&, int, cudaStream_t) { return false; }
#endif

}  // namespace basalt::models::museglimmer
