// include/wavefire/kernels/dp4a.hpp - the byte-wise dot product and the doorbell pause the kernels share.
#pragma once

#include <cstdint>
#include "wavefire/gpu/runtime.hpp"

// RDNA 2 (gfx103x) implements v_dot4_i32_i8 via sdot4; RDNA 3 (gfx11xx) and RDNA 4 (gfx12xx) use sudot4.
#define DP4A(a, b, c) __builtin_amdgcn_sudot4(true, (a), true, (b), (c), false)

/// Yield the thread while a doorbell flag is being polled.  The length of the pause is a backoff hint, not a
/// contract.
__device__ __forceinline__ void spin_pause() {
    __builtin_amdgcn_s_sleep(2);
}
