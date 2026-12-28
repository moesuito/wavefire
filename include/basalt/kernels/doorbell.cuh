#pragma once

#include "basalt/kernels/dp4a.hpp"

#include "basalt/gpu/runtime.hpp"

namespace basalt::kernels {

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
    __hip_atomic_store(word, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
    __hip_atomic_store(word, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_acquire(flag) == want) {
            return true;
        }
        spin_pause();
    }
}

}  // namespace basalt::kernels
