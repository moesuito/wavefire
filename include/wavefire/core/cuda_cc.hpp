// include/wavefire/core/cuda_cc.hpp - the GPU target architecture this build's kernels are compiled for.
#pragma once

#include <string>

#ifndef WAVEFIRE_HIP_ARCHES_STR
#define WAVEFIRE_HIP_ARCHES_STR "gfx1200;gfx1201"
#endif

namespace wavefire::core {

/// Whether a card of compute capability major.minor runs this build's kernels: RDNA 4 is 12.x.
inline constexpr bool cuda_cc_is_ours(int major, int) { return major == 12; }

/// "gfx1200;gfx1201", for messages.
inline std::string cuda_cc_name() { return WAVEFIRE_HIP_ARCHES_STR; }

}  // namespace wavefire::core
