#pragma once

#include "wavefire/kernels/dp4a.hpp"

#include "wavefire/gpu/runtime.hpp"

namespace wavefire::kernels {

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

}  // namespace wavefire::kernels
