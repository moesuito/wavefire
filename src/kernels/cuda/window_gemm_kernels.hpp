// src/kernels/cuda/window_gemm_kernels.hpp - the decode window products' kernel instantiations, one .cu per format.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#pragma once

#include "window_gemm.cuh"

namespace wavefire::kernels::wgemm::detail {

/// The kernel for windows of up to 8 (nt 1), 16 (nt 2), 32 (nt 4) or 64 (nt 8: two warps a row tile, four tiles each) rows.  Every nt of a kind has the same block shape;
/// F8 with kw warps on K slices (window_gemm_sliced.cuh).
const Kernel& f8(int kw, int nt);
const Kernel& bf16(int nt);
const Kernel& q8(int nt);
/// The whole call against NVFP4 matrices, SwiGLU pairs too: its own kernel, no workspace (window_gemm_nvfp4.cu).
void nvfp4_gemm(const Call& c, const void* act, int T, void* stream);
constexpr int kNvfp4Chunk = 256;   // K is a multiple: a row's 128-byte line of codes

template <int F, int RS, int NM, int CH, int ST, int NT, int MW, int CS = 1> Kernel make_kernel() {
    using C = Cfg<F, RS, NM, CH, ST>;
    Kernel k;
    k.fn = wgemm_kernel<F, RS, NM, CH, ST, NT, MW, CS>;
    k.threads = C::kThreads * CS / MW;
    k.smem = C::kSmem;
    k.rs = RS;
    k.ch = CH;
    k.nm = NM;
    return k;
}

}  // namespace wavefire::kernels::wgemm::detail
