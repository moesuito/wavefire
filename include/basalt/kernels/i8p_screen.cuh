// include/basalt/kernels/i8p_screen.cuh - the int8 head's screen (i8p.cuh: the upper nibbles of every row bound its score, the
// exact pass takes the rows the bound keeps) and the row products both passes share. For the kernels of i8p_head.cu and
// the drafters' head_topk.cu.
#pragma once

#include "basalt/gpu/runtime.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cstdint>

namespace basalt::kernels::i8p_screen {
namespace {

constexpr int WARP = 32, WPB = 8, NT = WARP * WPB;
constexpr int kCols = 8;            // the widest window the warp-a-row kernels take
constexpr int VHIST = 1024;         // bins per column of the disjoint-chunk maximum histogram
constexpr float VBIN = 8.0f;        // bins per logit unit, centred on zero
constexpr int VTARGET = 2048;       // target disjoint warp-chunk maxima in the histogram (independent of SM count)
// gfx11: a code's low nibble is spread evenly over 0..15 and does not depend on the activations (measured across full
// vocabulary rows: std 4.61, 5.93 in the widest row), so its share of a row's sum is 7.5 sum x with a spread of 4.61 |x|_2.
// On recorded windows that share over the spread is a unit normal (std 1.000, 5.5 the largest of 4e7).
// The screen's edges are that mean -+ 7 such spreads (a row of the list is lost once in 1e12) in place of the whole span
// 0..15 sum |x|, which keeps nearly every row of a 2048-wide head.
constexpr float kLowSpread = 7.0f * 4.61f;
constexpr int kListCap = 1024;      // rows per block of the exact pass over a list
constexpr int kI8pKeepMax = 64;     // maximum exact list length kept per column

struct VScratch {   // the screen's last block clears the histogram and the counter for the next call
    unsigned hist[kCols][VHIST];
    float thr[kCols];
    unsigned done;
};

// prefill/i8_gemm's epilogue (i8_value): the int32 sum, then the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) { return __fmul_rn(__fmul_rn((float) acc, sa), sw); }

// lane L's blocks of a row (L and L + 32): bits 4..7, and with Low bits 0..3
template <bool Low, bool Stream>
__device__ __forceinline__ void load_row(const uint8_t* __restrict__ w, int64_t r, int lane, i8p::Block (&b)[2]) {
    const uint8_t* row = w + r * i8p::kRowBytes;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int blk = lane + 32 * i;
        const uint4* h = reinterpret_cast<const uint4*>(row + i8p::hi4_at(blk, r));
        const uint4* l = reinterpret_cast<const uint4*>(row + i8p::lo4_at(blk, r));
        if constexpr (Stream) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(BASALT_HIP_GFX11)
            using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
            const v4u32 hv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(h));
            b[i].hi4 = make_uint4(hv[0], hv[1], hv[2], hv[3]);
            if constexpr (Low) {
                const v4u32 lv = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(l));
                b[i].lo4 = make_uint4(lv[0], lv[1], lv[2], lv[3]);
            }
#elif defined(BASALT_BACKEND_HIP) || defined(__HIPCC__)
            const uint32_t* h32 = reinterpret_cast<const uint32_t*>(h);
            b[i].hi4 = make_uint4(__builtin_nontemporal_load(h32 + 0), __builtin_nontemporal_load(h32 + 1),
                                  __builtin_nontemporal_load(h32 + 2), __builtin_nontemporal_load(h32 + 3));
            if constexpr (Low) {
                const uint32_t* l32 = reinterpret_cast<const uint32_t*>(l);
                b[i].lo4 = make_uint4(__builtin_nontemporal_load(l32 + 0), __builtin_nontemporal_load(l32 + 1),
                                      __builtin_nontemporal_load(l32 + 2), __builtin_nontemporal_load(l32 + 3));
            }
#else
            b[i].hi4 = __ldcs(h);
            if constexpr (Low) b[i].lo4 = __ldcs(l);
#endif
        } else {
            b[i].hi4 = __ldg(h);
            if constexpr (Low) b[i].lo4 = __ldg(l);
        }
    }
}

// the window's codes in shared memory, [column][half of a block][block]: lane L's reads of a block are contiguous.
// x is the launch before's output: plain loads (no __ldg), after the wait.
template <int NC>
__device__ __forceinline__ void load_x(const int8_t* x, int4 (&sx)[NC][2][i8p::kBlocks]) {
    for (int i = threadIdx.x; i < NC * 2 * i8p::kBlocks; i += blockDim.x) {
        const int j = i / (2 * i8p::kBlocks), h = (i / i8p::kBlocks) % 2, b = i % i8p::kBlocks;
        sx[j][h][b] = *reinterpret_cast<const int4*>(x + (size_t) j * i8p::kIn + 32 * b + 16 * h);
    }
}

// a block's eight words against the column's 32 codes of that block
__device__ __forceinline__ int dot_block(const uint32_t (&w)[8], int4 a, int4 e, int s) {
    s = __dp4a((int) w[0], a.x, s);
    s = __dp4a((int) w[1], a.y, s);
    s = __dp4a((int) w[2], a.z, s);
    s = __dp4a((int) w[3], a.w, s);
    s = __dp4a((int) w[4], e.x, s);
    s = __dp4a((int) w[5], e.y, s);
    s = __dp4a((int) w[6], e.z, s);
    return __dp4a((int) w[7], e.w, s);
}

#if defined(BASALT_HIP_GFX11)
// v[j] summed over the warp, for lane j alone (j < NC <= 8): each of the first three steps halves the columns a lane
// carries, so eight columns take 9 exchanges in place of 40.
template <int NC>
__device__ __forceinline__ int column_sum(const int (&v)[NC], int lane) {
    int a[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = j < NC ? v[j] : 0;
    constexpr int n0 = NC > 4 ? 8 : NC > 2 ? 4 : NC > 1 ? 2 : 1;
    int n = n0;
#pragma unroll
    for (int bit = 1; bit < 8; bit <<= 1) {
        if (bit < n0) {
            const bool up = (lane & bit) != 0;
#pragma unroll
            for (int j = 0; j < n / 2; ++j) {
                const int own = up ? a[2 * j + 1] : a[2 * j], other = up ? a[2 * j] : a[2 * j + 1];
                a[j] = own + __shfl_xor_sync(0xffffffffu, other, bit);
            }
            n /= 2;
        } else {
            a[0] += __shfl_xor_sync(0xffffffffu, a[0], bit);
        }
    }
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 8);
    a[0] += __shfl_xor_sync(0xffffffffu, a[0], 16);
    return a[0];
}
#endif

// The row's exact sums for NC columns, summed over the warp: lane j ends with s[j].
template <int NC>
__device__ __forceinline__ void row_sums(const i8p::Block (&b)[2], const int4 (&sx)[NC][2][i8p::kBlocks], int lane,
                                         int (&s)[NC]) {
    uint32_t q[2][8];
    i8p::codes(b[0], q[0]);
    i8p::codes(b[1], q[1]);
    int v[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        v[j] = dot_block(q[0], sx[j][0][lane], sx[j][1][lane], 0);
        v[j] = dot_block(q[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v[j]);
    }
#if defined(BASALT_HIP_GFX11)
    const int mine = column_sum<NC>(v, lane);
#pragma unroll
    for (int j = 0; j < NC; ++j) s[j] = mine;
#else
#pragma unroll
    for (int j = 0; j < NC; ++j) s[j] = __reduce_add_sync(0xffffffffu, v[j]);
#endif
}

// Flush one warp's disjoint chunk of rows' maximum lower edges into the histogram (lane j holds column j's).
template <int NC>
__device__ __forceinline__ void emit_max(float (&lmax)[NC], const int* bad, int lane, VScratch* vs) {
#pragma unroll
    for (int j = 0; j < NC; ++j) {
        if (lane == j && !bad[j] && lmax[j] > __int_as_float(0xff800000)) {
            const float m = fminf(fmaxf(lmax[j], -1000.0f), 1000.0f);
            const int bin = min(VHIST - 1, max(0, (int) floorf(m * VBIN) + VHIST / 2));
            atomicAdd(&vs->hist[j][bin], 1u);
        }
        lmax[j] = __int_as_float(0xff800000);
    }
}

// Every row's upper edge into y; each warp flushes disjoint row-chunk maximum lower edges to the histogram, and the last
// block turns the histogram into the columns' thresholds: the lower edge of the bin holding the K-th largest chunk
// maximum, at or below the K-th largest lower edge and so at or below the K-th largest exact logit.  Warps and chunks
// hold disjoint rows, so their maxima are K distinct rows' edges.
template <int NC>
__global__ void __launch_bounds__(NT) i8p_screen_kernel(const uint8_t* __restrict__ w, const float* __restrict__ sw,
                                                    const int8_t* x, const float* xs, float* __restrict__ y, int n_out,
                                                    const int* __restrict__ k, VScratch* __restrict__ vs,
                                                    const int32_t* __restrict__ ids, float spread, float spread_x) {
    __shared__ __align__(16) int4 sx[NC][2][i8p::kBlocks];
    __shared__ int off[NC][2];   // the sum's offsets of the lower and the upper edge: -128 sum x + 15 sum_{x<0|x>0} x
    __shared__ float sa[NC];
    __shared__ int bad[NC];
    __shared__ bool last;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int keep = __ldg(k);   // set before the launch
    const int row0 = blockIdx.x * WPB + warp, stride = gridDim.x * WPB;
    i8p::Block cur[2], nxt[2];
    const auto row_of = [&](int i) { return ids != nullptr ? max(__ldg(ids + i), 0) : i; };
    if (keep != 0 && row0 < n_out) load_row<false, true>(w, row_of(row0), lane, cur);   // constant
    pdl_wait();
    if (keep == 0) return;   // the exact pass takes every row
    load_x<NC>(x, sx);
    if (tid < NC) {
        sa[tid] = xs[tid];
        bad[tid] = (__float_as_uint(sa[tid]) & 0x7f800000u) == 0x7f800000u;   // not finite: every row exact
    }
    __syncthreads();
    // the column sums: a warp a column, lane L its blocks L and L + 32 (|x| <= 127)
    for (int j = warp; j < NC; j += WPB) {
        int sum = 0, sabs = 0;
#if defined(BASALT_HIP_GFX11)
        int sq = 0;
#endif
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int4 v = sx[j][h][lane + 32 * i];
                const int vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sum = __dp4a(vv[c], 0x01010101, sum);
#if defined(BASALT_HIP_GFX11)
                    sq = __dp4a(vv[c], vv[c], sq);
#endif
                    sabs = __dp4a((int) __vabs4((unsigned) vv[c]), 0x01010101, sabs);
                }
            }
        sum = __reduce_add_sync(0xffffffffu, sum);
        sabs = __reduce_add_sync(0xffffffffu, sabs);
        if (lane == 0) {   // sum_{x<0} x = (sum - sum |x|) / 2, sum_{x>0} x = (sum + sum |x|) / 2: both exact
            off[j][0] = -128 * sum + 15 * ((sum - sabs) / 2);
            off[j][1] = -128 * sum + 15 * ((sum + sabs) / 2);
        }
#if defined(BASALT_HIP_GFX11)
        sq = __reduce_add_sync(0xffffffffu, sq);
        if (lane == 0) {
            const float mid = -120.5f * (float) sum, wide = spread * sqrtf((float) sq + spread_x) + 1.0f;
            off[j][0] = max(off[j][0], (int) floorf(mid - wide));
            off[j][1] = min(off[j][1], (int) ceilf(mid + wide));
        }
#endif
    }
    __syncthreads();
    const int chunk = max(1, n_out / VTARGET);
    int sub_cnt = 0;
    float lmax[NC];
#pragma unroll
    for (int j = 0; j < NC; ++j) lmax[j] = __int_as_float(0xff800000);
    const int lo = lane < NC ? off[lane][0] : 0, hi = lane < NC ? off[lane][1] : 0;
    const float sal = lane < NC ? sa[lane] : 0.0f;
    for (int row = row0; row < n_out; row += stride) {
        if (row + stride < n_out) load_row<false, true>(w, row_of(row + stride), lane, nxt);
        uint32_t h[2][8];
        i8p::hi4(cur[0], h[0]);
        i8p::hi4(cur[1], h[1]);
        int c = 0, v[NC];   // lane j: column j's sum of (u >> 4) x
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            v[j] = dot_block(h[0], sx[j][0][lane], sx[j][1][lane], 0);
            v[j] = dot_block(h[1], sx[j][0][lane + 32], sx[j][1][lane + 32], v[j]);
        }
#if defined(BASALT_HIP_GFX11)
        c = column_sum<NC>(v, lane);
#else
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            v[j] = __reduce_add_sync(0xffffffffu, v[j]);
            if (lane == j) c = v[j];
        }
#endif
        if (lane < NC) {
            const bool none = ids != nullptr && __ldg(ids + row) < 0;   // a listed position without a row
            const float swr = __ldg(sw + row_of(row));
            y[(size_t) lane * n_out + row] = none ? __int_as_float(0xff800000) : i8_value(16 * c + hi, sal, swr);
            const float l = none ? __int_as_float(0xff800000) : i8_value(16 * c + lo, sal, swr);
#pragma unroll
            for (int j = 0; j < NC; ++j)
                if (lane == j) lmax[j] = fmaxf(lmax[j], l);
        }
        cur[0] = nxt[0];
        cur[1] = nxt[1];
        if (++sub_cnt == chunk) {
            emit_max<NC>(lmax, bad, lane, vs);
            sub_cnt = 0;
        }
    }
    if (sub_cnt > 0) emit_max<NC>(lmax, bad, lane, vs);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        last = atomicAdd(&vs->done, 1u) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const unsigned want = (unsigned) min(max(keep, 1), kI8pKeepMax);
    for (int c = warp; c < NC; c += WPB) {
        unsigned v[VHIST / 32], tot[VHIST / 32];   // lane l of row i: bin 32 i + l
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) v[i] = __ldcg(&vs->hist[c][i * 32 + lane]);
#pragma unroll
        for (int i = 0; i < VHIST / 32; ++i) tot[i] = __reduce_add_sync(0xffffffffu, v[i]);
        unsigned run = 0, row_v = 0;
        int rw = -1;
#pragma unroll
        for (int i = VHIST / 32 - 1; i >= 0; --i)
            if (rw < 0) {
                if (run + tot[i] >= want) { rw = i; row_v = v[i]; }
                else run += tot[i];
            }
        int bin = -1;
        if (rw >= 0) {
            unsigned suf = row_v;   // this bin's count and those of the bins above it in the row
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const unsigned u = __shfl_down_sync(0xffffffffu, suf, o);
                if (lane + o < 32) suf += u;
            }
            const unsigned m = __ballot_sync(0xffffffffu, run + suf >= want);
            bin = rw * 32 + 31 - __clz((int) m);
        }
        if (lane == 0)   // fewer than K maxima, the lowest bin, or a column without a finite scale: every row
            vs->thr[c] = bin > 0 && !bad[c] ? (float) (bin - VHIST / 2) / VBIN : __int_as_float(0xff800000);
        for (int i = lane; i < VHIST; i += 32) vs->hist[c][i] = 0u;
    }
    if (tid == 0) vs->done = 0u;
}

}  // namespace
}  // namespace basalt::kernels::i8p_screen
