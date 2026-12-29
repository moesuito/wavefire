// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a SwiGLU
// pair, on RDNA 4's matrix units.
//
// A block is 8 waves: SL slices of K for each of 8 / SL parts of 16 matrix rows (SwiGLU: the gate's, then the same rows of up).
// A slice takes every SL-th 128-byte line (256 codes) of its rows.  Its weights go from memory to registers, the next line
// beside this one's products, with no shared memory and no wait on the way.  Sixteen E2M1 codes of a row share a scale: they
// become BF16 by byte permutes, unscaled, in a product whose columns are the matrix's rows, so a lane holds its own row's sums
// and applies the scale to the finished dot, one fused step a sum.  The slices' sums meet in shared memory in slice order.
// The slices follow from the matrices' shapes and a column's sums never meet another's: a row's bits are the same at any width.
#include "window_gemm_kernels.hpp"

#include "wavefire/gpu/runtime.hpp"
#include "wavefire/kernels/pdl.hpp"

#include <algorithm>
#include <type_traits>

namespace wavefire::kernels::wgemm::detail {
namespace {

constexpr int kWaves = 8, kLine = 4;   // 64-value groups a 128-byte line of codes holds
constexpr int kStreamCols = 32;        // rows of the window (columns of the product) a launch takes at most

struct StreamArgs {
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

#if defined(__HIP_DEVICE_COMPILE__)
using v8f = float __attribute__((ext_vector_type(8)));
using v8b = short __attribute__((ext_vector_type(8)));
using v4u = uint32_t __attribute__((ext_vector_type(4)));

// eight E2M1 codes (nibble j = value j) as BF16 pairs in the order (0,2) (4,6) (1,3) (5,7)
__device__ __forceinline__ v8b codes8(uint32_t w) {
    constexpr uint32_t H1 = 0x40404040u, H0 = 0x3F3F3F00u, L1 = 0xC0804000u, L0 = 0xC0800000u;
    const uint32_t se = w & 0x07070707u, so = (w >> 4) & 0x07070707u;
    const uint32_t he = __builtin_amdgcn_perm(H1, H0, se) | ((w << 4) & 0x80808080u);
    const uint32_t ho = __builtin_amdgcn_perm(H1, H0, so) | (w & 0x80808080u);
    const uint32_t le = __builtin_amdgcn_perm(L1, L0, se), lo = __builtin_amdgcn_perm(L1, L0, so);
    const uint32_t o[4] = {__builtin_amdgcn_perm(he, le, 0x05010400u), __builtin_amdgcn_perm(he, le, 0x07030602u),
                           __builtin_amdgcn_perm(ho, lo, 0x05010400u), __builtin_amdgcn_perm(ho, lo, 0x07030602u)};
    v8b v;
    __builtin_memcpy(&v, o, 16);
    return v;
}
// eight BF16 activations in the same order
__device__ __forceinline__ v8b order8(const v4u& x) {
    const uint32_t o[4] = {__builtin_amdgcn_perm(x[1], x[0], 0x05040100u), __builtin_amdgcn_perm(x[3], x[2], 0x05040100u),
                           __builtin_amdgcn_perm(x[1], x[0], 0x07060302u), __builtin_amdgcn_perm(x[3], x[2], 0x07060302u)};
    v8b v;
    __builtin_memcpy(&v, o, 16);
    return v;
}
// UE4M3 scale `i` of the four in `s` as fp32 of 2^-8 its value (its bits read as an fp16's; subnormals too): the sums' end
// multiplies by 256
__device__ __forceinline__ float scale_of(uint32_t s, int i) {
    return __half2float(__ushort_as_half((unsigned short) (((s >> (8 * i)) & 0xffu) << 7)));
}
__device__ __forceinline__ uint32_t other_half(uint32_t u) {   // the lane 16 away
    uint32_t v = __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false);
    asm volatile("" : "+v"(v));   // a shuffle reads every lane: keep it out of a branch
    return v;
}
#endif

template <bool GLU, int SL, int NC>
__global__ void __launch_bounds__(kWaves * 32) wgemm_stream_kernel(const StreamArgs a) {
#if defined(__HIP_DEVICE_COMPILE__)
    constexpr int kParts = kWaves / SL, kOut = GLU ? kParts / 2 : kParts;   // a block's parts, those of its output
    constexpr int kSums = NC * 8;   // a lane's
    __shared__ float sums[kParts][SL][32][kSums];
    const int tid = threadIdx.x, wave = (tid >> 5) % SL, part = (tid >> 5) / SL, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    int mi = 0;
    if constexpr (!GLU)
        while (mi + 1 < a.n && (int) blockIdx.x >= a.tile0[mi + 1]) ++mi;
    const int64_t row0 = (int64_t) ((int) blockIdx.x - (GLU ? 0 : a.tile0[mi])) * 16 * kOut;
    const int mw = GLU ? part / kOut : mi, nk = (int) (a.K / 64);
    const int64_t r = min(row0 + (part % kOut) * 16 + l16, a.rows[mw] - 1);   // rows past the last read the last (not written)
    const uint8_t* const wp = a.w[mw] + r * (a.K / 2) + 16 * half;
    const uint8_t* const sp = a.sp[mw] + (r >> 7) * nk * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4;
    const uint16_t* xp[NC];
    v8f acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        xp[c] = a.act + (int64_t) min(c * 16 + l16, a.T - 1) * a.K + 8 * half;
        acc[c] = v8f{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }
    v4u w[kLine];
    uint32_t s[kLine];
    const auto fetch = [&](int k) {   // the line from group k on: a lane takes 32 codes of each group of its row
#pragma unroll
        for (int b = 0; b < kLine; ++b) w[b] = *reinterpret_cast<const v4u*>(wp + (int64_t) (k + b) * 32);
#pragma unroll
        for (int b = 0; b < kLine; ++b) s[b] = *reinterpret_cast<const uint32_t*>(sp + (int64_t) (k + b) * 512);
    };
    if (wave * kLine < nk) fetch(wave * kLine);
    pdl_wait();   // the activations come from the kernel before
    pdl_launch_dependents();
#pragma unroll 1
    for (int k = wave * kLine; k < nk; k += kLine * SL) {
        v4u cw[kLine];
        uint32_t cs[kLine];
#pragma unroll
        for (int b = 0; b < kLine; ++b) cw[b] = w[b], cs[b] = s[b];
        if (k + kLine * SL < nk) fetch(k + kLine * SL);
#pragma unroll
        for (int b = 0; b < kLine; ++b) {
            // the group's codes 16 g .. 16 g + 7 belong in the lower lanes and the next eight in the upper: the halves swap words
            const uint32_t u0 = cw[b][0], u1 = cw[b][1], u2 = cw[b][2], u3 = cw[b][3];
            const uint32_t x = other_half(half ? u0 : u1), y = other_half(half ? u2 : u3);
            const uint32_t q[4] = {half ? x : u0, half ? y : u2, half ? u1 : x, half ? u3 : y};
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const v8b vb = codes8(q[g]);
                const float sc = scale_of(cs[b], g);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const v8b va = order8(*reinterpret_cast<const v4u*>(xp[c] + (int64_t) (k + b) * 64 + g * 16));
                    const v8f zero = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    const v8f d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(va, vb, zero);
#pragma unroll
                    for (int m = 0; m < 8; ++m) acc[c][m] = fmaf(d[m], sc, acc[c][m]);
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int m = 0; m < 8; ++m) sums[part][wave][lane][c * 8 + m] = acc[c][m];
    __syncthreads();
    const auto total = [&](int p, int l, int i) {
        float v = sums[p][0][l][i];
#pragma unroll
        for (int j = 1; j < SL; ++j) v += sums[p][j][l][i];
        return v * 256.0f;   // scale_of
    };
    // the output: kOut parts of 32 lanes with kSums sums each, shared out over the block
    const float sg = a.scale[mi] ? *a.scale[mi] : 1.0f, su = GLU && a.scale[1] ? *a.scale[1] : 1.0f;
#pragma unroll
    for (int f = tid; f < kOut * 32 * kSums; f += kWaves * 32) {
        const int pt = f / (32 * kSums), l = f / kSums % 32, i = f % kSums;
        const int col = i / 8 * 16 + (l >> 4) * 8 + (i & 7);
        const int64_t row = row0 + pt * 16 + (l & 15);
        if (col >= a.T || row >= a.rows[mi]) continue;
        const float gv = __fmul_rn(total(pt, l, i), sg);
        if constexpr (GLU) {
            const float uv = total(pt + kOut, l, i) * su, hv = gv / (1.0f + expf(-gv)) * uv;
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

template <bool GLU, int SL>
void launch(const StreamArgs& a, unsigned grid, cudaStream_t st) {
    launch_pdl(a.T <= 16 ? wgemm_stream_kernel<GLU, SL, 1> : wgemm_stream_kernel<GLU, SL, 2>, dim3(grid), dim3(kWaves * 32), 0, st, a);
}

}  // namespace

void nvfp4_gemm(const Call& c, const void* act, int T, void* stream) {
    const bool glu = c.epi == Epilogue::SwiGLU;
    int64_t rows = 0;
    for (int i = 0; i < c.n; ++i) rows += c.m[i].rows;
    // Slices of K, from the shapes alone: a small matrix in 8 fills the card, a large one has blocks enough in 4.
    const int sl = glu || rows >= 8192 ? 4 : 8, out = kWaves / sl / (glu ? 2 : 1) * 16;   // out: output rows a block
    StreamArgs a{};
    for (int i = 0; i < c.n; ++i) {
        a.w[i] = c.m[i].w;
        a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.K / 2);
        a.rows[i] = c.m[i].rows;
        a.scale[i] = c.m[i].scale;
        a.ld_y[i] = c.m[i].ld_y;
        a.tile0[i + 1] = a.tile0[i] + (int) ((c.m[i].rows + out - 1) / out);
    }
    a.n = c.n;
    a.K = c.K;
    a.epi = (int) c.epi;
    const unsigned grid = (unsigned) (glu ? a.tile0[1] : a.tile0[c.n]);
    for (int t0 = 0; t0 < T; t0 += kStreamCols) {
        a.T = std::min(kStreamCols, T - t0);
        a.act = (const uint16_t*) act + (int64_t) t0 * c.K;
        a.act_out = c.act_out ? (uint16_t*) c.act_out + (int64_t) t0 * c.m[0].rows : nullptr;
        for (int i = 0; i < c.n; ++i) {
            a.y[i] = c.m[i].y ? c.m[i].y + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.y16[i] = c.m[i].y16 ? c.m[i].y16 + (int64_t) t0 * c.m[i].ld_y : nullptr;
        }
        if (glu) launch<true, 4>(a, grid, (cudaStream_t) stream);
        else if (sl == 4) launch<false, 4>(a, grid, (cudaStream_t) stream);
        else launch<false, 8>(a, grid, (cudaStream_t) stream);
    }
}

}  // namespace wavefire::kernels::wgemm::detail
