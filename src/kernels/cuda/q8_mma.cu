// src/kernels/cuda/q8_mma.cu - see include/basalt/kernels/q8_mma.hpp.
//
// Adapted from NInfer (Neroued and contributors), Apache-2.0: src/ops/linear/kernels/q8/q8_a16_mma.cuh (q8_a16_mma_kernel),
// q8_schedule.cuh (Q8A16MmaSchedule) and the tile tables of src/ops/linear/split/q8/shapes/n6144_k2048.cu,
// src/ops/linear/swiglu/q8/shapes/n12288_k2048.cu and src/ops/dynamic_grouped_conv/add/add.cpp. The output here is FP32
// rows [token][row] in place of BF16, and the gate/up pair runs as two products.
#include "basalt/kernels/q8_mma.hpp"
#include "basalt/kernels/pdl.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"

#include <cstdint>
#include <cstring>

namespace basalt::kernels::q8mma {
namespace {
struct Segs {
    Seg s[kMaxSegs];
    int n;
};
using v8bf16 = short __attribute__((ext_vector_type(8)));
using v16bf16 = short __attribute__((ext_vector_type(16)));
using v8f32  = float  __attribute__((ext_vector_type(8)));
__device__ __forceinline__ float bf16_lo_f32(uint32_t pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_hi_f32(uint32_t pair) { return __uint_as_float(pair & 0xFFFF0000u); }
__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float v) {
    const uint32_t u = __float_as_uint(v);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ uint32_t pack_bf16_pair(float a, float b) {
    return static_cast<uint32_t>(f32_to_bf16_rn_bits(a)) |
           (static_cast<uint32_t>(f32_to_bf16_rn_bits(b)) << 16);
}
// Fast Wave32 vectorized GEMV for small token counts (T <= 8): 4 waves/block, 1 wave per output row.
// Coalesced 256B int8 loads (8 codes/lane) + coalesced 512B BF16 activation loads (8 bf16/lane), zero LDS, zero barriers.
template <int TCap>
__global__ void __launch_bounds__(128, 8)
q8_gemv_gfx12_kernel(const uint16_t* __restrict__ x, Segs segs, int k, int t_cnt) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grow = (int)blockIdx.x * 4 + warp;
    int si = 0;
    int rem = grow;
    while (si < segs.n && rem >= segs.s[si].rows) {
        rem -= segs.s[si].rows;
        ++si;
    }
    if (si >= segs.n) return;
    const Seg sg = segs.s[si];
    const int row = rem;
    const uint8_t* const codes_row = sg.codes + (int64_t)row * k;
    const uint16_t* const scales_row = reinterpret_cast<const uint16_t*>(sg.scales) + (int64_t)row * (k >> 5);
    const int grp_in_256 = lane >> 2;   // 0..7
    const int col_off = lane << 3;      // 0..248 (step 8)
    float acc[TCap];
#pragma unroll
    for (int t = 0; t < TCap; ++t) acc[t] = 0.0f;
    using v2u32 = unsigned int __attribute__((ext_vector_type(2)));
    using v2bf16 = short __attribute__((ext_vector_type(2)));
    v2u32 cv_cur = {};
    uint16_t s16_cur = 0;
    if (k > 0) {
        cv_cur = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(codes_row + col_off));
        s16_cur = scales_row[grp_in_256];
    }
    for (int kt = 0; kt < k; kt += 256) {
        v2u32 cv_nxt = {};
        uint16_t s16_nxt = 0;
        if (kt + 256 < k) {
            cv_nxt = __builtin_nontemporal_load(reinterpret_cast<const v2u32*>(codes_row + kt + 256 + col_off));
            s16_nxt = scales_row[((kt + 256) >> 5) + grp_in_256];
        }
        const v2u32 cv = cv_cur;
        const uint16_t s16 = s16_cur;
        cv_cur = cv_nxt;
        s16_cur = s16_nxt;
        const float sc = __half2float(*reinterpret_cast<const __half*>(&s16));
        const int32_t w0 = static_cast<int32_t>(cv[0]);
        const int32_t w1 = static_cast<int32_t>(cv[1]);
        // Every int8 value in [-128, 127] is exact in BF16 (top 16 bits of its IEEE-754 float).
        auto i8_pair_to_v2bf16 = [](int32_t a, int32_t b) -> v2bf16 {
            const float fa = static_cast<float>(a);
            const float fb = static_cast<float>(b);
            uint32_t ua, ub;
            __builtin_memcpy(&ua, &fa, 4);
            __builtin_memcpy(&ub, &fb, 4);
            const uint32_t pk = (ua >> 16) | (ub & 0xffff0000u);
            v2bf16 r;
            __builtin_memcpy(&r, &pk, 4);
            return r;
        };
        const v2bf16 wp0 = i8_pair_to_v2bf16((w0 << 24) >> 24, (w0 << 16) >> 24);
        const v2bf16 wp1 = i8_pair_to_v2bf16((w0 << 8)  >> 24,  w0        >> 24);
        const v2bf16 wp2 = i8_pair_to_v2bf16((w1 << 24) >> 24, (w1 << 16) >> 24);
        const v2bf16 wp3 = i8_pair_to_v2bf16((w1 << 8)  >> 24,  w1        >> 24);
#pragma unroll
        for (int t = 0; t < TCap; ++t) {
            if (t >= t_cnt) break;
            const int tr = t;
            const uint4 xv = *reinterpret_cast<const uint4*>(x + (int64_t)tr * k + kt + col_off);
            v2bf16 x0, x1, x2, x3;
            __builtin_memcpy(&x0, &xv.x, 4);
            __builtin_memcpy(&x1, &xv.y, 4);
            __builtin_memcpy(&x2, &xv.z, 4);
            __builtin_memcpy(&x3, &xv.w, 4);
            float dot = 0.0f;
            dot = __builtin_amdgcn_fdot2_f32_bf16(wp0, x0, dot, false);
            dot = __builtin_amdgcn_fdot2_f32_bf16(wp1, x1, dot, false);
            dot = __builtin_amdgcn_fdot2_f32_bf16(wp2, x2, dot, false);
            dot = __builtin_amdgcn_fdot2_f32_bf16(wp3, x3, dot, false);
            acc[t] = fmaf(dot, sc, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TCap; ++t) {
        if (t < t_cnt) {
            float v = acc[t];
            v += __shfl_xor(v, 16, 32);
            v += __shfl_xor(v, 8, 32);
            v += __shfl_xor(v, 4, 32);
            v += __shfl_xor(v, 2, 32);
            v += __shfl_xor(v, 1, 32);
            if (lane == 0) sg.y[(int64_t)t * sg.ld_y + row] = v;
        }
    }
}
// Native gfx1201 BF16 WMMA v2 kernel for T > 8:
// BM = 64 weight rows, BN_TILE in {16, 32, 64} tokens, BK = 64, 4 warps (128 threads).
// Passes A = sb (tokens), B = sa (weights) so output stores y[tok * ld_y + row] are 100% coalesced across lane&15.
template <int BN_TILE>
__global__ void __launch_bounds__(128, 2)
q8_wmma_gfx12_kernel(const uint16_t* __restrict__ x, Segs segs, int k, int t_cnt) {
    static_assert(BN_TILE == 16 || BN_TILE == 32 || BN_TILE == 64);
    constexpr int BM = 64;
    constexpr int BK = 64;
    constexpr int WN_T = (BN_TILE == 16) ? 1 : 2;
    constexpr int WM_R = (BN_TILE == 16) ? 4 : 2;
    constexpr int WT   = (BN_TILE == 64) ? 2 : 1;   // 16-token tiles per warp
    constexpr int WR   = (BN_TILE == 16) ? 1 : 2;   // 16-row tiles per warp
    int bx = (int)blockIdx.x;
    int si = 0;
    while (si < segs.n) {
        const int tiles = (segs.s[si].rows + BM - 1) / BM;
        if (bx < tiles) break;
        bx -= tiles;
        ++si;
    }
    if (si >= segs.n) return;
    const Seg sg = segs.s[si];
    const int row0 = bx * BM;
    const int tok0 = (int)blockIdx.y * BN_TILE;
    alignas(16) __shared__ __bf16 sa[BM][72];
    alignas(16) __shared__ __bf16 sb[BN_TILE][72];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp / WN_T;   // row-tile warp index
    const int wn = warp % WN_T;   // token-tile warp index
    const int l_row = lane & 15;
    const int l_hk  = (lane >> 4) * 8;
    v8f32 acc[WT][WR];
#pragma unroll
    for (int ti = 0; ti < WT; ++ti)
#pragma unroll
        for (int ri = 0; ri < WR; ++ri)
            acc[ti][ri] = {0, 0, 0, 0, 0, 0, 0, 0};
    const int r_base = tid >> 2;   // 0..31
    const int ch     = tid & 3;    // 0..3 (16 int8 codes each)
    const int grp    = ch >> 1;    // 0..1 (32-elem scale group)
    const int kg     = k >> 5;
    for (int kt = 0; kt < k; kt += BK) {
        // Cooperative coalesced load + dequant of 64x64 weights into sa[64][64]
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = r_base + p * 32;
            const int grow = row0 + r;
            uint4* dst = reinterpret_cast<uint4*>(&sa[r][ch * 16]);
            if (grow < sg.rows) {
                const uint4 c16 = *reinterpret_cast<const uint4*>(sg.codes + (int64_t)grow * k + kt + ch * 16);
                const uint16_t s16 = *reinterpret_cast<const uint16_t*>(sg.scales + ((int64_t)grow * kg + (kt >> 5) + grp) * 2);
                const float sc = __half2float(*reinterpret_cast<const __half*>(&s16));
                auto unpack4 = [&](uint32_t w) -> uint2 {
                    const int32_t iw = static_cast<int32_t>(w);
                    const float f0 = static_cast<float>((iw << 24) >> 24) * sc;
                    const float f1 = static_cast<float>((iw << 16) >> 24) * sc;
                    const float f2 = static_cast<float>((iw << 8)  >> 24) * sc;
                    const float f3 = static_cast<float>( iw        >> 24) * sc;
                    return make_uint2(pack_bf16_pair(f0, f1), pack_bf16_pair(f2, f3));
                };
                const uint2 p0 = unpack4(c16.x);
                const uint2 p1 = unpack4(c16.y);
                const uint2 p2 = unpack4(c16.z);
                const uint2 p3 = unpack4(c16.w);
                dst[0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
                dst[1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        // Cooperative coalesced load of BN_TILE x 64 BF16 activations into sb
        constexpr int n_u4 = BN_TILE * 8;
#pragma unroll
        for (int i = tid; i < n_u4; i += 128) {
            const int tr = i >> 3;
            const int c8 = (i & 7) << 3;
            uint4* dst = reinterpret_cast<uint4*>(&sb[tr][c8]);
            if (tok0 + tr < t_cnt)
                *dst = *reinterpret_cast<const uint4*>(x + (int64_t)(tok0 + tr) * k + kt + c8);
            else
                *dst = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            v8bf16 a_f[WT];
#pragma unroll
            for (int ti = 0; ti < WT; ++ti)
                a_f[ti] = *reinterpret_cast<const v8bf16*>(&sb[wn * (WT * 16) + ti * 16 + l_row][ks + l_hk]);
#pragma unroll
            for (int ri = 0; ri < WR; ++ri) {
                const v8bf16 b_f = *reinterpret_cast<const v8bf16*>(&sa[wm * (WR * 16) + ri * 16 + l_row][ks + l_hk]);
#pragma unroll
                for (int ti = 0; ti < WT; ++ti)
                    acc[ti][ri] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_f[ti], b_f, acc[ti][ri]);
            }
        }
        __syncthreads();
    }
    const int d_col = lane & 15;
    const int d_r0  = (lane >> 4) * 8;
#pragma unroll
    for (int ti = 0; ti < WT; ++ti) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = tok0 + wn * (WT * 16) + ti * 16 + d_r0 + i;
            if (tok >= t_cnt) continue;
            float* const yrow = sg.y + (int64_t)tok * sg.ld_y;
#pragma unroll
            for (int ri = 0; ri < WR; ++ri) {
                const int row = row0 + wm * (WR * 16) + ri * 16 + d_col;
                if (row < sg.rows) yrow[row] = acc[ti][ri][i];
            }
        }
    }
}
// RDNA 4, 2 to 16 tokens: a block takes 32 weight rows, a warp every eighth 128-column chunk of them.  The codes go from
// memory to registers (BF16 holds an int8 exactly), a group's 32 products are summed in FP32 and take their scale once, and
// the next chunk is read beside this one's products.  The warps' sums meet in shared memory; a row's bits do not depend on T.
__device__ __forceinline__ uint2 q8_codes_to_bf16(uint32_t w) {
    const int32_t v = (int32_t) w;
    const uint32_t a = __float_as_uint((float) ((v << 24) >> 24)), b = __float_as_uint((float) ((v << 16) >> 24)),
                   c = __float_as_uint((float) ((v << 8) >> 24)), d = __float_as_uint((float) (v >> 24));
    return make_uint2((a >> 16) | (b & 0xffff0000u), (c >> 16) | (d & 0xffff0000u));
}
constexpr int kStreamRows = 32;
__global__ void __launch_bounds__(256, 4) q8_stream_gfx12_kernel(const uint16_t* __restrict__ x, Segs segs, int k, int t_cnt) {
    using v4u32 = unsigned int __attribute__((ext_vector_type(4)));
    constexpr int kTiles = kStreamRows / 16, kWarps = 8;
    __shared__ float part[kWarps][kTiles][16][16];   // [warp][row tile][token][row]
    int bx = (int) blockIdx.x, si = 0;
    while (si < segs.n && bx >= (segs.s[si].rows + kStreamRows - 1) / kStreamRows) {
        bx -= (segs.s[si].rows + kStreamRows - 1) / kStreamRows;
        ++si;
    }
    if (si >= segs.n) return;
    const Seg sg = segs.s[si];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, l = lane & 15, half = lane >> 4;
    const int row0 = bx * kStreamRows, chunks = k / 128;
    struct Chunk { v4u32 w[kTiles][8]; uint2 s[kTiles]; };
    const auto load = [&](int c, Chunk& d) {
#pragma unroll
        for (int ri = 0; ri < kTiles; ++ri) {
            const int row = min(row0 + ri * 16 + l, sg.rows - 1);
            const uint8_t* const w = sg.codes + (int64_t) row * k + c * 128;
#pragma unroll
            for (int j = 0; j < 8; ++j) d.w[ri][j] = __builtin_nontemporal_load(reinterpret_cast<const v4u32*>(w + j * 16));
            d.s[ri] = *reinterpret_cast<const uint2*>(sg.scales + ((int64_t) row * (k >> 5) + c * 4) * 2);
        }
    };
    v8f32 acc[kTiles];
#pragma unroll
    for (int ri = 0; ri < kTiles; ++ri) acc[ri] = {0, 0, 0, 0, 0, 0, 0, 0};
    Chunk cur, nxt;
    if (warp < chunks) load(warp, cur);
#pragma unroll 1
    for (int c = warp; c < chunks; c += kWarps) {
        v8bf16 a[8] = {};
        if (l < t_cnt) {
            const uint16_t* const xr = x + (int64_t) l * k + c * 128 + half * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) a[j] = *reinterpret_cast<const v8bf16*>(xr + j * 16);
        }
        if (c + kWarps < chunks) load(c + kWarps, nxt);
#pragma unroll
        for (int ri = 0; ri < kTiles; ++ri)
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                v8f32 d = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const v4u32 w = cur.w[ri][2 * g + h];
                    const uint2 p = q8_codes_to_bf16(half ? w[2] : w[0]), q = q8_codes_to_bf16(half ? w[3] : w[1]);
                    const uint4 pq = make_uint4(p.x, p.y, q.x, q.y);
                    v8bf16 b;
                    __builtin_memcpy(&b, &pq, 16);
                    d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[2 * g + h], b, d);
                }
                const uint32_t sw = g < 2 ? cur.s[ri].x : cur.s[ri].y;
                const float sc = __half2float(__ushort_as_half((unsigned short) (sw >> (16 * (g & 1)))));
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ri][i] = fmaf(d[i], sc, acc[ri][i]);
            }
        cur = nxt;
    }
#pragma unroll
    for (int ri = 0; ri < kTiles; ++ri)
#pragma unroll
        for (int i = 0; i < 8; ++i) part[warp][ri][half * 8 + i][l] = acc[ri][i];
    __syncthreads();
    const int tok = tid >> 4, rr = tid & 15;
    if (tok >= t_cnt) return;
#pragma unroll
    for (int ri = 0; ri < kTiles; ++ri) {
        float v = part[0][ri][tok][rr];
#pragma unroll
        for (int w = 1; w < kWarps; ++w) v += part[w][ri][tok][rr];
        const int row = row0 + ri * 16 + rr;
        if (row < sg.rows) sg.y[(int64_t) tok * sg.ld_y + row] = v;
    }
}
struct Args {
    const Seg* segs;
    int n;
    int k;
    int t;
    const uint16_t* x;
    cudaStream_t s;
};
Segs pack_segs(const Args& a) {
    Segs p{};
    p.n = a.n;
    for (int i = 0; i < a.n; ++i) p.s[i] = a.segs[i];
    return p;
}
bool is_gfx12_device() {
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev >= 0 && dev < 16 && cached[dev] >= 0) return cached[dev] != 0;
    hipDeviceProp_t prop{};
    const bool g12 = (hipGetDeviceProperties(&prop, dev) == hipSuccess) &&
                     (std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 || std::strncmp(prop.gcnArchName, "gfx11", 5) == 0);
    if (dev >= 0 && dev < 16) cached[dev] = g12 ? 1 : 0;
    return g12;
}
bool is_rdna4_device() {
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (cached[dev] < 0) {
        hipDeviceProp_t prop{};
        cached[dev] = hipGetDeviceProperties(&prop, dev) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx120", 6) == 0;
    }
    return cached[dev] != 0;
}
void launch_stream(const Args& a) {
    int tiles = 0;
    for (int i = 0; i < a.n; ++i) tiles += (a.segs[i].rows + kStreamRows - 1) / kStreamRows;
    if (tiles <= 0) return;
    q8_stream_gfx12_kernel<<<tiles, 256, 0, a.s>>>(a.x, pack_segs(a), a.k, a.t);
}
template <int TCap>
void launch_gemv(const Args& a) {
    int total_rows = 0;
    for (int i = 0; i < a.n; ++i) total_rows += a.segs[i].rows;
    if (total_rows <= 0) return;
    const dim3 grid((total_rows + 3) / 4, 1, 1);
    q8_gemv_gfx12_kernel<TCap><<<grid, 128, 0, a.s>>>(a.x, pack_segs(a), a.k, a.t);
}
void launch_gemv_tiles(const Args& a) {
    int total_rows = 0;
    for (int i = 0; i < a.n; ++i) total_rows += a.segs[i].rows;
    if (total_rows <= 0) return;
    const dim3 grid((total_rows + 3) / 4, 1, 1);
    for (int t0 = 0; t0 < a.t; t0 += 8) {
        const int dt = (a.t - t0 < 8) ? (a.t - t0) : 8;
        Segs sg = pack_segs(a);
        for (int i = 0; i < sg.n; ++i) sg.s[i].y += (int64_t)t0 * sg.s[i].ld_y;
        const uint16_t* xt = a.x + (int64_t)t0 * a.k;
        if (dt <= 1) q8_gemv_gfx12_kernel<1><<<grid, 128, 0, a.s>>>(xt, sg, a.k, dt);
        else if (dt <= 2) q8_gemv_gfx12_kernel<2><<<grid, 128, 0, a.s>>>(xt, sg, a.k, dt);
        else if (dt <= 4) q8_gemv_gfx12_kernel<4><<<grid, 128, 0, a.s>>>(xt, sg, a.k, dt);
        else q8_gemv_gfx12_kernel<8><<<grid, 128, 0, a.s>>>(xt, sg, a.k, dt);
    }
}
template <int BN_TILE>
void launch_wmma(const Args& a) {
    int total_tiles = 0;
    for (int i = 0; i < a.n; ++i) total_tiles += (a.segs[i].rows + 63) / 64;
    if (total_tiles <= 0) return;
    const dim3 grid(total_tiles, (a.t + BN_TILE - 1) / BN_TILE, 1);
    q8_wmma_gfx12_kernel<BN_TILE><<<grid, 128, 0, a.s>>>(a.x, pack_segs(a), a.k, a.t);
}
}  // namespace
bool takes(Table, int64_t K, int T) {
    return K % 256 == 0 && K <= (1 << 20) && T >= 1;
}
void run(Table, const Seg* segs, int n, int64_t K, const uint16_t* x, int T, void* stream) {
    const Args a{segs, n, (int)K, T, x, (cudaStream_t)stream};
    if (T <= 1) return launch_gemv<1>(a);
    if (T <= 16 && is_rdna4_device()) return launch_stream(a);
    if (T <= 2) return launch_gemv<2>(a);
    if (T <= 4) return launch_gemv<4>(a);
    if (T <= 8) return launch_gemv<8>(a);
    if (!is_gfx12_device()) return launch_gemv_tiles(a);
    if (T <= 16) return launch_wmma<16>(a);
    if (T <= 32) return launch_wmma<32>(a);
    launch_wmma<64>(a);
}
}  // namespace basalt::kernels::q8mma
