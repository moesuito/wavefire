// src/models/qwen4exp/kernels/fused_gdn.cu - see include/basalt/models/qwen4exp/kernels/fused_gdn.hpp.
#include "basalt/models/qwen4exp/kernels/fused_gdn.hpp"

#include "basalt/gpu/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread

}  // namespace

}  // namespace basalt::kernels
