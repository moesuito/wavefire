// include/wavefire/kernels/sigmoid.cuh - the logistic function and the SiLU of a value in a register. The card's reciprocal is within
// one unit in the last place of FP32 and one instruction; the division operator is correctly rounded and takes ten.
#pragma once

#include "wavefire/gpu/runtime.hpp"

namespace wavefire::kernels {

__device__ __forceinline__ float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

}  // namespace wavefire::kernels
