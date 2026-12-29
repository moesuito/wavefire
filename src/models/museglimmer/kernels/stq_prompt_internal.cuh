// src/models/museglimmer/kernels/stq_prompt_internal.cuh - internal declarations shared between stq_prompt.cu
// (FP16->FP32 / FP16->FP16 prompt GEMMs and mode dispatch) and stq_prompt_mxfp8.cu (Blackwell mxf8f6f4 MXFP8 prompt).
#pragma once

#include "wavefire/models/museglimmer/stq_dense.hpp"
#include "stq_pair_common.cuh"

#include <cuda_runtime.h>

#include <cstdint>

namespace wavefire::models::museglimmer::stq_detail {

/// Single-matrix MXFP8 prompt GEMM: y[M][ld_y] = (W * x)^T with fused output Hadamard-128 * svh epilogue.
void stq_prompt_mxfp8_gemm(const StqDenseMat& m, const StqPromptRows& in, float* y, int64_t ld_y, int M,
                           const StqPromptScratch& sc, cudaStream_t st);

/// Fused dense STQ prompt MLP using MXFP8 (mxf8f6f4).
void stq_prompt_mxfp8_mlp(const StqDenseMat& gate, const StqDenseMat& up, const StqDenseMat& down,
                          const StqPromptRows& in, float* y, int64_t ld_y, int M,
                          const StqPromptScratch& sc, cudaStream_t st);

}  // namespace wavefire::models::museglimmer::stq_detail
