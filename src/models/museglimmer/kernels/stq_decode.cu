// src/models/museglimmer/kernels/stq_decode.cu - generation's dense STQ-Trellis (PAIR1) product for T = 1..64, written for
// RDNA 4, and the word order the weights keep in the card's memory (stq_order_for_card).
//
// The weights go from memory straight to registers. A band of a tile (16 rows x 16 inputs, n / 2 words) is one number whose
// codes start at the top bit, so with its words reversed at the load each lane finds the four codes of its own part of the
// WMMA operand inside 16 bytes from a byte of its own, a fixed distance apart: no shared memory, no exchange between lanes.
// A 32-bit product costs this card four times any other operation; the code's product takes two 16-bit ones instead.
// The weights' common factor of 4096 joins the block's scale, which leaves every product exact.
//
// Every T runs the same split of the inputs over the waves, the same order of products and the same folds, so a row's bits do
// not depend on T or on its position.
#include "stq_dense_internal.cuh"

#include "wavefire/kernels/pdl.hpp"
#include "wavefire/models/museglimmer/stq_dense.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace wavefire::models::museglimmer {
namespace stq_detail {
namespace {

constexpr float kWeightScale = 4096.f;
constexpr int kAhead = 4;   // tiles whose reads leave together, while the four before them are multiplied

/// Where a lane's four codes lie: lane = row of the operand's 16 inputs' half. Code c ends n (c + 1) / 8 bits below the top.
template<int N>
struct LaneCodes {
    static constexpr int kBits = N * 16, kStep = N / 2;
    static constexpr bool kSecondWraps = (5 * N) / 8 < 16;   // n = 24: the row's second code crosses the top too
    int byte, sh;
    uint32_t keep, up, keep2, up2;
    __device__ __forceinline__ explicit LaneCodes(int lane) {
        const int c = 16 * (lane & 7) + 2 * ((lane >> 3) & 1) + (lane >> 4);
        const int end = ((c + 1) * N) >> 3, end2 = end + kStep, lo = kBits - (end + 3 * kStep);
        byte = lo >> 3;
        sh = lo & 7;
        keep = end < 16 ? (1u << end) - 1u : 0xffffffffu;
        up = end < 16 ? (uint32_t) end : 31u;
        keep2 = end2 < 16 ? (1u << end2) - 1u : 0xffffffffu;
        up2 = end2 < 16 ? (uint32_t) end2 : 31u;
    }
    /// The J-th code from the bottom in the low 16 bits; what lies above it stays.
    template<int J>
    __device__ __forceinline__ uint32_t code(const RawWord& r) const {
        constexpr int at = J * kStep, w = at >> 5, b = at & 31;
        if constexpr (J == 0) return r[0] >> sh;
        else if constexpr (w >= 3) return r[3] >> (b + sh);
        else if constexpr (b <= 24) return __builtin_amdgcn_alignbit(r[w + 1], r[w], (uint32_t) (b + sh));
        else return (uint32_t) ((((uint64_t) r[w + 1] << 32) | r[w]) >> (b + sh));
    }
};

/// A code's two weights in FP16, over kWeightScale.
template<int N>
__device__ __forceinline__ uint32_t code_weights(uint32_t code) {
    constexpr PairRow row = pair_row(N);
    constexpr uint32_t mask1 = pair_mask1_rot3(row);
    uint32_t high, p, w;
    asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]" : "=v"(high) : "v"(code), "s"(row.mult & 0xffff0000u));
    asm("v_mad_u32_u16 %0, %1, %2, %3" : "=v"(p) : "v"(code), "s"(row.mult), "v"(high));
    const uint32_t h0 = p & row.mask0, h1 = __builtin_amdgcn_alignbit(p, p, 29) & mask1;
    asm("v_fma_mixlo_f16 %0, %1, 1.0, %1 op_sel:[0,0,1] op_sel_hi:[1,0,1]" : "=v"(w) : "v"(h0));
    asm("v_fma_mixhi_f16 %0, %1, 1.0, %1 op_sel:[0,0,1] op_sel_hi:[1,0,1]" : "+v"(w) : "v"(h1));
    return w;
}

/// A band's operand from the lane's 16 bytes. The code that crosses the band's top goes on at its end, in the last lane's
/// first word.
template<int N>
__device__ __forceinline__ wavefire::gpu::wmma_v8f16 band_operand(const LaneCodes<N>& at, const RawWord& r) {
    const uint32_t last = __builtin_amdgcn_readlane(r[0], 31);
    uint32_t c0, c1 = at.template code<2>(r);
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(c0) : "v"(at.keep), "v"(at.template code<3>(r)), "v"(last << at.up));
    if constexpr (LaneCodes<N>::kSecondWraps)
        asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(c1) : "v"(at.keep2), "v"(c1), "v"(last << at.up2));
    const uint32_t w[4] = {code_weights<N>(c0), code_weights<N>(c1), code_weights<N>(at.template code<1>(r)),
                           code_weights<N>(at.template code<0>(r))};
    wavefire::gpu::wmma_v8f16 o;
    __builtin_memcpy(&o, w, 16);
    return o;
}

/// 32 outputs a block, NG x 16 rows, a quarter of the inputs a wave.
template<int N, int NG>
__global__ void __launch_bounds__(32 * kDecodeWarps, 6) stq_decode_kernel(DenseRowsArgs a) {
    constexpr int kRows = 16 * NG, kBand = N / 2;
    __shared__ float part[2][kDecodeWarps][kRows][16];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, l_r = lane & 15, l_h = lane >> 4;
    const int pbands = a.rows / 32, m = blockIdx.x / pbands, pb = blockIdx.x % pbands, tok0 = blockIdx.y * kRows;
    const int kt_n = a.K / 16, nb = a.K / kHad;
    const int b0 = __builtin_amdgcn_readfirstlane(warp * nb / kDecodeWarps);
    const int b1 = __builtin_amdgcn_readfirstlane((warp + 1) * nb / kDecodeWarps);
    const LaneCodes<N> at(lane);

    // the wave's place in scalar registers, the lane's in a 32-bit offset
    const size_t w_step = (size_t) N * 4, x_step = (size_t) a.T * 32;
    const char* w = reinterpret_cast<const char*>((m == 0 ? a.w0 : a.w1) + (size_t) pb * (size_t) kt_n * (size_t) N) +
                    (size_t) b0 * 8 * w_step;
    const char* x = reinterpret_cast<const char*>(a.hi) + ((size_t) m * (size_t) kt_n + (size_t) b0 * 8) * x_step;
    const char *w_end = w + (size_t) ((b1 - b0) * 8 - kAhead) * w_step, *x_end = x + (size_t) ((b1 - b0) * 8 - kAhead) * x_step;
    const float* inv_m = a.inv + (size_t) m * (size_t) nb * (size_t) a.T;
    const uint32_t w_off = (uint32_t) at.byte;
    int tok[NG];
    uint32_t x_off[NG];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        tok[g] = min(tok0 + 16 * g + l_r, a.T - 1);
        x_off[g] = (uint32_t) (tok[g] * 32 + l_h * 16);
    }

    float rh0[NG][8] = {}, rh1[NG][8] = {};
    if (b0 < b1) {
        using Unaligned = const RawWord __attribute__((aligned(1)));
        RawWord next_w[kAhead][2];
        uint4 next_x[kAhead][NG];
        auto fetch = [&] {
#pragma unroll
            for (int i = 0; i < kAhead; ++i) {
#pragma unroll
                for (int band = 0; band < 2; ++band)
                    next_w[i][band] = __builtin_nontemporal_load(
                        reinterpret_cast<Unaligned*>(w + (size_t) ((i * N + band * kBand) * 4) + (size_t) w_off));
#pragma unroll
                for (int g = 0; g < NG; ++g)
                    next_x[i][g] = *reinterpret_cast<const uint4*>(x + (size_t) i * x_step + (size_t) x_off[g]);
            }
        };
        fetch();
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            wavefire::gpu::wmma_v8f32 dh0[NG], dh1[NG];
#pragma unroll
            for (int g = 0; g < NG; ++g) dh0[g] = dh1[g] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int half = 0; half < 8 / kAhead; ++half) {
                RawWord cur_w[kAhead][2];
                uint4 cur_x[kAhead][NG];
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    cur_w[i][0] = next_w[i][0], cur_w[i][1] = next_w[i][1];
#pragma unroll
                    for (int g = 0; g < NG; ++g) cur_x[i][g] = next_x[i][g];
                }
                w = w < w_end ? w + kAhead * w_step : w_end;   // past the last, the last again
                x = x < x_end ? x + kAhead * x_step : x_end;
                fetch();
                __builtin_amdgcn_sched_barrier(0);   // the reads leave before the products, not between them
#pragma unroll
                for (int i = 0; i < kAhead; ++i) {
                    const auto o0 = band_operand(at, cur_w[i][0]);
#pragma unroll
                    for (int g = 0; g < NG; ++g) wmma_accum_gfx12(dh0[g], o0, cur_x[i][g]);
                    const auto o1 = band_operand(at, cur_w[i][1]);
#pragma unroll
                    for (int g = 0; g < NG; ++g) wmma_accum_gfx12(dh1[g], o1, cur_x[i][g]);
                }
            }
            const float* inv_b = inv_m + (size_t) b * (size_t) a.T;
#pragma unroll
            for (int g = 0; g < NG; ++g) fold_wmma_gfx12(rh0[g], rh1[g], dh0[g], dh1[g], inv_b[tok[g]] * kWeightScale);
        }
    }
    const int n_tok = min(kRows, a.T - tok0);
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const int row = 16 * g + l_r;
        if (row >= n_tok) continue;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            part[0][warp][row][l_h * 8 + r] = rh0[g][r];
            part[1][warp][row][l_h * 8 + r] = rh1[g][r];
        }
    }
    __syncthreads();
    float* out = a.out + (size_t) m * (size_t) a.T * (size_t) a.rows;
    for (int i = (int) threadIdx.x; i < 32 * n_tok; i += 32 * kDecodeWarps) {
        const int row = i >> 5, o = i & 31;
        float v = part[o >> 4][0][row][o & 15];
#pragma unroll
        for (int k = 1; k < kDecodeWarps; ++k) v += part[o >> 4][k][row][o & 15];
        out[(size_t) (tok0 + row) * (size_t) a.rows + 32 * pb + o] = v;
    }
}

template<int N>
void launch_rate(const DenseRowsArgs& a, cudaStream_t st) {
    if (a.n != N) {
        if constexpr (N < 64) return launch_rate<N + 2>(a, st);
        else throw std::invalid_argument("stq_decode: rate out of range");
    }
    const unsigned bands = (unsigned) (a.n_mat * (a.rows / 32));
    if (a.T <= 16) stq_decode_kernel<N, 1><<<dim3(bands), 32 * kDecodeWarps, 0, st>>>(a);
    else stq_decode_kernel<N, 2><<<dim3(bands, a.T <= 32 ? 1u : 2u), 32 * kDecodeWarps, 0, st>>>(a);
}

/// Reverses every band of `half` words in place: a block takes one word pair of 256 bands.
__global__ void reverse_bands_kernel(uint32_t* w, uint32_t bands, uint32_t half) {
    const uint32_t band = blockIdx.x * 256u + threadIdx.x;
    if (band >= bands) return;
    uint32_t* b = w + (size_t) band * half;
    for (uint32_t i = 0; i < half / 2; ++i) {
        const uint32_t lo = b[i], hi = b[half - 1 - i];
        b[i] = hi, b[half - 1 - i] = lo;
    }
}

}  // namespace

void launch_decode(const DenseRowsArgs& a, cudaStream_t st) {
    (void) wavefire::kernels::pdl_consume_plain();
    launch_rate<24>(a, st);
}

}  // namespace stq_detail

void stq_order_for_card(uint8_t* trellis, int64_t rows, int64_t K, int rate_n, void* stream) {
    const uint32_t bands = (uint32_t) ((rows / 16) * (K / 16));
    stq_detail::reverse_bands_kernel<<<(bands + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint32_t*>(trellis), bands, (uint32_t) (rate_n / 2));
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("museglimmer: cannot order the weights for the card");
}

}  // namespace wavefire::models::museglimmer
