// include/wavefire/kernels/gdn_prompt.hpp - the gated delta-net (GDN) layer of a prompt chunk, between its projections.
//
// T tokens at a time, row-major with the token as the slow index.  The geometry is the GDN of the Qwen hybrid models:
// state size 128, 16 key heads, 48 value heads, 4 conv taps (gdn_prompt_supported checks a model's).  The recurrence
// runs in 16-token chunks on the tensor cores; see src/kernels/cuda/gdn_prompt.cu.
#pragma once

#include "wavefire/kernels/gdn_window.hpp"

#include <cstdint>

namespace wavefire::kernels {

/// gate[t,h] = softplus(ab[t,h] + dt[h]) * ssm_a[h];  beta[t,h] = sigmoid(ab[t, 48 + h])  (ab: [T, 96])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream, int v_heads = 48);
/// The bytes of scratch gdn_recurrence needs for T tokens.
uint64_t gdn_work_bytes(int64_t T, int v_heads = 48);
/// As gdn_recurrence, of BF16 qkv and z (the prompt chunk's activations; the history stays FP32), the closing norm
/// straight to E4M3 (y8, y8_scale), or as the rows of an i8_gemm plane (yq, yq_scale: codes [T][v_heads * 128], scales
/// [T]), or else rounded to BF16 (yn16) with each token's largest |value| as stored (rowmax, for
/// fp4_dense::quantize_amax). The native FP16 product instead takes that same BF16 rounding converted
/// to finite-range FP16 (yh), with no intermediate row or maximum.
void gdn_recurrence_bf16(float* state, float* history, const uint16_t* qkv, const float* conv_w, const float* gate,
                         const float* beta, const uint16_t* z, const float* gamma, float eps, void* work, void* y, int64_t T,
                         void* stream, GdnGate act, uint8_t* y8, float* y8_scale, uint16_t* yn16 = nullptr,
                         float* rowmax = nullptr, int v_heads = 48, int8_t* yq = nullptr, float* yq_scale = nullptr,
                         uint16_t* yh = nullptr);

/// Loads this file's kernels now (their first launch otherwise loads them, milliseconds, inside the first prompt).
void gdn_prompt_warm();
}  // namespace wavefire::kernels
