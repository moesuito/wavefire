// SPDX-License-Identifier: MIT
// IEEE-expf fused SwiGLU + block_q8_1_mmq quantization (compiled without -use_fast_math so expf and division match
// standalone IEEE SwiGLU bit-for-bit, while using __fdividef for the q8_1 scale to match quantize_mmq_q8_1 bit-for-bit).
#include "quantize.cuh"
#include "wavefire/kernels/q8_1_finite.hpp"
#include <cstdint>
#include <type_traits>

namespace {

}  // namespace

