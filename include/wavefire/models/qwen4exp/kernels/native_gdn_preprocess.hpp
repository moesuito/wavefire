#pragma once
#include <cstdint>

namespace wavefire::kernels {

// Pinned CUDA GDN preprocessing, called by the layer and by direct callers.
// Require a nonnull ordered stream, finite inputs, and four-byte aligned spans.
// No function allocates or synchronizes. All pointers are caller-owned.

} // namespace wavefire::kernels
