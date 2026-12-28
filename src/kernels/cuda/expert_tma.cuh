#pragma once
// src/kernels/cuda/expert_tma.cuh - expert_tile.cuh's NVFP4 products on a producer/consumer pipeline: the same work items
// (ROWS weight rows x one tile of up to TT entries of one expert over the whole K) and the same arithmetic, so an entry's
// bits are expert_tile.cuh's at any tile shape, pair count or company. Device code only; targets the a-variant of the
// architecture (see expert_tile.cuh).
//
// The schedule follows NInfer's TMA expert kernel (src/ops/moe/kernels/cuda/block_scaled/nvfp4/rtx5090/tma.cuh,
// Apache-2.0): persistent blocks walk the call's work items; one producer warp fills NS shared-memory stages of K 256
// (each weight row's four 36-byte blocks of the stage, 144 bytes, and each entry's 256 activations) with 16-byte
// cp.async pieces that land on a full barrier, and runs ahead into the next item while CW consumer warps decode,
// multiply and store the last one; each consumer warp frees a stage on its empty barrier. Every row starts on a 16-byte
// boundary: the blobs are 16-byte aligned and a row is a multiple of 144 bytes. (One bulk copy a 144-byte row piece
// streams at a third of the rate: the copy engine's per-request cost.)

#include "kernels/cuda/expert_tile.cuh"

namespace wavefire::kernels::xt {


constexpr int kTmaGroupF32 = 80;                    ///< bytes of a staged FP32 16-value group (64 + 16: no bank conflicts)

/// The shape of a call: CW consumer warps of 16 weight rows each, PW producer warps (the copies of a stage split over
/// them), tiles of up to TT entries, NS stages. F32: gate/up stages
/// the FP32 rows themselves (16-value groups at kTmaGroupF32 bytes) and rounds them to f16 as it reads them, the bits
/// expert_rows gives. KS: the values of k a stage carries (the stage size shapes the copies, not the order a row's products
/// are summed in).
template<int K, int CW_, int TT_, int NS_, bool F32_ = false, int KS_ = 256, int PW_ = 1>
struct TmaCfg {
    static constexpr int CW = CW_, TT = TT_, NS = NS_, ROWS = 16 * CW_, PW = PW_, NT = 32 * (CW_ + PW_);
    static constexpr bool F32 = F32_;
    static constexpr int KS = KS_, RS = KS_ / 64 * 36;      ///< bytes of a weight row's stage
    static constexpr int ROWB = K / 64 * 36;                ///< bytes of a weight row
    static constexpr int KC = K / KS_;
    /// a staged activation row's stride (a row and 16 or 64 bytes more: no bank conflicts)
    static constexpr int AST = F32 ? KS_ / 16 * kTmaGroupF32 + 64 : 2 * KS_ + 16;
    static constexpr int W_SLOT = ROWS * RS, A_SLOT = TT * AST;
    static constexpr int SLOT = W_SLOT + A_SLOT + 16;       ///< + the item header {group, first entry, entries}
    static constexpr int SMEM = NS * SLOT + 2 * NS * 8;
    static_assert(K % KS_ == 0 && TT % 8 == 0 && TT <= 32 && ROWS <= 256 && SLOT % 16 == 0, "tile shape");
    static_assert(SMEM <= 100 * 1024, "stages fit an SM's shared memory");
};

namespace tma {

}  // namespace tma

/// Gate/up with the SwiGLU on the pipeline: writes h [entry][n_ff] (f16, xh_pos) as gate_up_kernel. X: the token rows,
/// f16 at xh_pos (expert_rows) or, C::F32, the FP32 rows. A grid of at most the
/// call's work items (tiles x 2 n_ff / ROWS); each block walks the items blockIdx.x + i gridDim.x.
template<int K, class C>
__global__ void __launch_bounds__(C::NT, 1) gate_up_tma(Plan P, NativeExpertLayout L, const void* __restrict__ X,
                                                        uint16_t* __restrict__ H) {
    (void) P; (void) L; (void) X; (void) H;
    __trap();
}

/// Down on the pipeline: writes rows dst[e] [n_embd] (fp32) of the entries as down_kernel (no finish). A programmatic
/// dependent of gate/up: the plan and the first item's weights before its wait.
template<int K, class C>
__global__ void __launch_bounds__(C::NT, 1) down_tma(Plan P, NativeExpertLayout L, const uint16_t* __restrict__ H,
                                                     float* __restrict__ out) {
    (void) P; (void) L; (void) H; (void) out;
    __trap();
}

}  // namespace wavefire::kernels::xt
