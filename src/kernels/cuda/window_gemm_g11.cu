// src/kernels/cuda/window_gemm_g11.cu - the decode window's NVFP4 products for RDNA 3 (gfx11), at most 16 rows of
// activations a launch.  Only dense models use the window product; Qwen4 and Mistral have their own.
//
// A block is kWaves waves: SL slices of K for each of kWaves / SL parts of 16 kTiles matrix rows (SwiGLU: gate parts, then the same rows' up
// parts).  A wave reads the packed weights straight from VRAM into registers, always whole 128-byte lines (256 codes a row):
// with 32 bytes a row and step the lines open at once were twice the L2 and came from VRAM again (570 GB/s).  It turns the
// E2M1 codes to BF16 with byte permutes (no table) and multiplies with the matrix units: A = activations (row = lane & 15),
// B = weights (column = lane & 15), so a lane keeps its own matrix row's sums and applies the group's scale to a 16-value
// dot with one fused step a sum.  The slices' sums meet in shared memory in slice order.  The slices depend on the shapes
// alone: a row's bits are the same at any width.
#include "window_gemm_kernels.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/gfx11_wmma.hpp"

#include <algorithm>
#include <type_traits>

namespace basalt::kernels::wgemm::detail {

#if defined(BASALT_BACKEND_HIP)
namespace {

constexpr int kCols = 16;

struct G11Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int tile0[kMaxMatrices + 1];
    int n;
    int64_t K;
    int T, epi;
    const uint16_t* act;
    uint16_t* act_out;
};

#if defined(BASALT_HIP_GFX11)
// eight E2M1 codes (nibble j = value j) as BF16 pairs in the order (0,2) (4,6) (1,3) (5,7)
__device__ __forceinline__ void codes8(uint32_t w, uint32_t* o) {
    constexpr uint32_t H1 = 0x40404040u, H0 = 0x3F3F3F00u, L1 = 0xC0804000u, L0 = 0xC0800000u;
    const uint32_t se = w & 0x07070707u, so = (w >> 4) & 0x07070707u;
    const uint32_t he = __builtin_amdgcn_perm(H1, H0, se) | ((w << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(H1, H0, so) | (w & 0x80808080u);
    const uint32_t le = __builtin_amdgcn_perm(L1, L0, se), lo = __builtin_amdgcn_perm(L1, L0, so);
    o[0] = __builtin_amdgcn_perm(he, le, 0x05010400u);
    o[1] = __builtin_amdgcn_perm(he, le, 0x07030602u);
    o[2] = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
    o[3] = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
}
// the activations' values in the same order
__device__ __forceinline__ void order8(uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint32_t* o) {
    o[0] = __builtin_amdgcn_perm(b, a, 0x05040100u);
    o[1] = __builtin_amdgcn_perm(d, c, 0x05040100u);
    o[2] = __builtin_amdgcn_perm(b, a, 0x07060302u);
    o[3] = __builtin_amdgcn_perm(d, c, 0x07060302u);
}
// two UE4M3 scales (bytes 2 i, 2 i + 1) as FP16 of 2^-8 their value: exact, subnormals too; the epilogue multiplies by 256
__device__ __forceinline__ uint32_t scales2(uint32_t four, int i) {
    return __builtin_amdgcn_perm(0u, four, i ? 0x030C020Cu : 0x010C000Cu) >> 1;
}
__device__ __forceinline__ float half_of(uint32_t two, int i) {
    const __half2 h = *reinterpret_cast<const __half2*>(&two);
    return __half2float(i ? h.y : h.x);
}
#define GLOBAL_PTR(T) const __attribute__((address_space(1))) T*
#endif

template <bool GLU, int SL, int kTiles, int kWaves>
__global__ void __launch_bounds__(kWaves * 32) wgemm_g11_kernel(const G11Args a) {
#if defined(BASALT_HIP_GFX11)
    constexpr int kPartRows = 16 * kTiles, kParts = kWaves / SL, kOut = GLU ? kParts / 2 : kParts;   // parts of a block, parts of its output rows
    __shared__ float sums[kParts][SL][32][kTiles * 8];
    const int w8 = threadIdx.x >> 5, wave = w8 % SL, part = w8 / SL, lane = threadIdx.x & 31, l16 = lane & 15;
    int mi = 0;
    if constexpr (!GLU)
        while (mi + 1 < a.n && (int) blockIdx.x >= a.tile0[mi + 1]) ++mi;
    const int64_t rowb = (int64_t) ((int) blockIdx.x - (GLU ? 0 : a.tile0[mi])) * kPartRows * kOut;
    const int64_t row0 = rowb + (part % kOut) * kPartRows;
    const int mw = GLU ? part / kOut : mi;
    const int nk = (int) (a.K / 64), nl = (nk + 3) / 4;   // 64-value blocks, lines a row
    const int k0 = nl * wave / SL * 4, k1 = min(nl * (wave + 1) / SL * 4, nk);
    // one 32-bit offset a lane for all tiles
    GLOBAL_PTR(char) wb[kTiles];
    GLOBAL_PTR(char) sb[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) {
        const int64_t r = row0 + t * 16;
        wb[t] = (GLOBAL_PTR(char)) (a.w[mw] + r * (a.K / 2));
        sb[t] = (GLOBAL_PTR(char)) (a.sp[mw] + (r >> 7) * nk * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4);
    }
    const auto xb = (GLOBAL_PTR(char)) a.act;
    uint32_t wo = (uint32_t) l16 * (uint32_t) (a.K / 2) + 32u * k0, so = 16u * l16 + 512u * k0;
    uint32_t xo = (uint32_t) min(l16, a.T - 1) * (uint32_t) (2 * a.K) + 128u * k0;
    basalt::gpu::wmma_v8f32 acc[kTiles];
#pragma unroll
    for (int t = 0; t < kTiles; ++t) acc[t] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k = k0; k < k1; k += 4) {
        const int nb = min(4, k1 - k);
        uint4 w[4][kTiles][2];
        uint32_t s[4][kTiles];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t c = b < nb ? b : 0;   // a last line cut short: read again, not used
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                w[b][t][0] = *(GLOBAL_PTR(uint4)) (wb[t] + (wo + 32 * c));
                w[b][t][1] = *(GLOBAL_PTR(uint4)) (wb[t] + (wo + 32 * c + 16));
                s[b][t] = *(GLOBAL_PTR(uint32_t)) (sb[t] + (so + 512 * c));
            }
        }
        asm volatile("" ::: "memory");
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= nb) break;
            uint4 x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = *(GLOBAL_PTR(uint4)) (xb + (xo + 128 * b + 16 * i));
            asm volatile("" ::: "memory");
            uint32_t s2[kTiles][2];
#pragma unroll
            for (int t = 0; t < kTiles; ++t) s2[t][0] = scales2(s[b][t], 0), s2[t][1] = scales2(s[b][t], 1);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint32_t ua[8];
                order8(x[2 * g].x, x[2 * g].y, x[2 * g].z, x[2 * g].w, ua);
                order8(x[2 * g + 1].x, x[2 * g + 1].y, x[2 * g + 1].z, x[2 * g + 1].w, ua + 4);
                basalt::gpu::wmma_v16bf16 va;
                __builtin_memcpy(&va, ua, 32);
#pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    const uint4 q = w[b][t][g >> 1];
                    uint32_t ub[8];
                    codes8(g & 1 ? q.z : q.x, ub);
                    codes8(g & 1 ? q.w : q.y, ub + 4);
                    basalt::gpu::wmma_v16bf16 vb;
                    __builtin_memcpy(&vb, ub, 32);
                    const basalt::gpu::wmma_v8f32 zero = {0, 0, 0, 0, 0, 0, 0, 0};
                    const basalt::gpu::wmma_v8f32 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, zero);
                    const float sc = half_of(s2[t][g >> 1], g & 1);
#pragma unroll
                    for (int m = 0; m < 8; ++m) acc[t][m] = fmaf(d[m], sc, acc[t][m]);
                    asm volatile("" : "+v"(acc[t]));
                }
            }
        }
        wo += 128, so += 2048, xo += 512;
    }
#pragma unroll
    for (int t = 0; t < kTiles; ++t)
#pragma unroll
        for (int m = 0; m < 8; ++m) sums[part][wave][lane][t * 8 + m] = acc[t][m];
    __syncthreads();
    auto total = [&](int p, int l, int r) {
        float v = sums[p][0][l][r];
#pragma unroll
        for (int i = 1; i < SL; ++i) v += sums[p][i][l][r];
        return v * 256.0f;   // scales2
    };
    // the output rows: kOut parts of 32 lanes with 16 sums each
    const float sg = a.scale[mi] ? *a.scale[mi] : 1.0f, su = GLU && a.scale[1] ? *a.scale[1] : 1.0f;
#pragma unroll
    for (int f = threadIdx.x; f < kOut * kTiles * 256; f += kWaves * 32) {
        const int pt = f / (256 * kTiles), l = f / (8 * kTiles) % 32, r = f % (8 * kTiles), col = 2 * (r & 7) + (l >> 4);
        const int64_t row = rowb + pt * kPartRows + (r >> 3) * 16 + (l & 15);
        if (col >= a.T || row >= a.rows[mi]) continue;
        const float gv = __fmul_rn(total(pt, l, r), sg);
        if constexpr (GLU) {
            const float uv = total(pt + kOut, l, r) * su, hv = gv / (1.0f + expf(-gv)) * uv;
            if (a.y[0]) a.y[0][col * a.ld_y[0] + row] = hv;
            if (a.act_out) a.act_out[col * a.rows[0] + row] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
        } else {
            const int64_t at = col * a.ld_y[mi] + row;
            if (a.epi == (int) Epilogue::AddBf16) {
                uint16_t* d = a.y16[mi] + at;
                *d = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d)), gv)));
            } else if (a.epi == (int) Epilogue::Add) a.y[mi][at] = __fadd_rn(a.y[mi][at], gv);
            else a.y[mi][at] = gv;
        }
    }
#endif
}

}  // namespace

bool nvfp4_g11(const Call& c, const void* act, int T, void* stream) {
    const bool glu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 || c.K % 64 != 0 || c.K < 2048 || !basalt::gpu::has_gfx11_wmma()) return false;
    // slices, tiles a wave, waves a block: few long jobs for large matrices, short ones where the last blocks would run on an
    // empty card (Glimmer's down: 208 blocks on 192 places took two rounds)
    int64_t rows = 0;
    for (int i = 0; i < c.n; ++i) rows += c.m[i].rows;
    const int sl = glu ? 4 : rows >= 24576 ? 2 : rows >= 8192 ? 4 : 8, ti = glu || sl == 2 ? 2 : 1, wv = sl == 4 && !glu ? 4 : 8;
    const int out = wv / sl / (glu ? 2 : 1) * 16 * ti;   // output rows a block
    for (int t0 = 0; t0 < T; t0 += kCols) {
        G11Args a{};
        for (int i = 0; i < c.n; ++i) {
            a.w[i] = c.m[i].w;
            a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.K / 2);
            a.rows[i] = c.m[i].rows;
            a.scale[i] = c.m[i].scale;
            a.y[i] = c.m[i].y ? c.m[i].y + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.y16[i] = c.m[i].y16 ? c.m[i].y16 + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.ld_y[i] = c.m[i].ld_y;
            a.tile0[i + 1] = a.tile0[i] + (int) ((c.m[i].rows + out - 1) / out);
        }
        a.n = c.n;
        a.K = c.K;
        a.T = std::min(kCols, T - t0);
        a.epi = (int) c.epi;
        a.act = (const uint16_t*) act + (int64_t) t0 * c.K;
        a.act_out = c.act_out ? (uint16_t*) c.act_out + (int64_t) t0 * c.m[0].rows : nullptr;
        const unsigned grid = glu ? (unsigned) a.tile0[1] : (unsigned) a.tile0[c.n];
        const auto go = [&](auto g, auto s, auto t, auto w) {
            constexpr int W = decltype(w)::value;
            launch_pdl(wgemm_g11_kernel<decltype(g)::value, decltype(s)::value, decltype(t)::value, W>, dim3(grid), dim3(W * 32), 0,
                       (cudaStream_t) stream, a);
        };
        const std::integral_constant<int, 1> c1; const std::integral_constant<int, 2> c2; const std::integral_constant<int, 4> c4; const std::integral_constant<int, 8> c8;
        if (glu) go(std::true_type{}, c4, c2, c8);
        else if (sl == 2) go(std::false_type{}, c2, c2, c8);
        else if (sl == 4) go(std::false_type{}, c4, c1, c4);
        else go(std::false_type{}, c8, c1, c8);
    }
    return true;
}
#else
bool nvfp4_g11(const Call&, const void*, int, void*) { return false; }
#endif

}  // namespace basalt::kernels::wgemm::detail
