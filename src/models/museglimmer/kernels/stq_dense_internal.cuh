// src/models/museglimmer/kernels/stq_dense_internal.cuh - what generation's stages (stq_dense.cu) and its product
// (stq_decode.cu) share.
#pragma once

#include "stq_pair_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace wavefire::models::museglimmer::stq_detail {

constexpr int kDecodeWarps = 4;

/// Cached SM count of the current CUDA device (lock-free, safe inside CUDA Graph capture).
inline int current_device_sm_count() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) return 70;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n <= 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
            n = attr;
            cache[dev].store(n, std::memory_order_relaxed);
        } else {
            n = 70;
        }
    }
    return n;
}

/// The product's operands: one matrix, or two of one shape and rate side by side.
struct DenseRowsArgs {
    const uint32_t* w0;
    const uint32_t* w1;
    const __half* hi;
    const float* inv;
    float* out;
    int K, rows, T, n, n_mat;
};

/// The product for T = 1..64 (stq_decode.cu).
void launch_decode(const DenseRowsArgs& a, cudaStream_t st);

}  // namespace wavefire::models::museglimmer::stq_detail
