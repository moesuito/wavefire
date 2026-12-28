// src/models/qwen4exp/kernels/fused_gdn.cu - see include/wavefire/models/qwen4exp/kernels/fused_gdn.hpp.
#include "wavefire/models/qwen4exp/kernels/fused_gdn.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include "wavefire/log.hpp"

namespace wavefire::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

}  // namespace

}  // namespace wavefire::kernels
