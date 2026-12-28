// include/basalt/kernels/pdl.hpp - programmatic dependent launch.
//
// A kernel started through launch_pdl inside a PdlScope may begin while the kernel before it on the stream is still
// finishing.  Every such kernel calls pdl_wait() on every path before it reads memory an earlier kernel writes and
// before it writes anything (only constant data such as weights may be read before it): pdl_wait() returns once the
// kernels before it on the stream have completed and their writes are visible, so the results are those of the plain
// launch.  Only the launch overlaps.
//
// launch_pdl is the plain <<<>>> launch outside a PdlScope, on HIP, before CUDA 12.3, and on a device or a kernel
// build below compute capability 9.0 (where pdl_wait() compiles to nothing).  pdl_wait() in a kernel launched the
// plain way returns at once.
#pragma once

namespace basalt::kernels {

inline constexpr bool pdl_requested() { return false; }
inline constexpr bool pdl2_requested() { return false; }

struct PdlState {
    bool on = false;
    int plain = 0;   // launches still to go the plain way
};
inline PdlState& pdl_state() {
    thread_local PdlState s;
    return s;
}
/// Launches this thread made with the attribute (the caller resets it).
inline long& pdl_count() {
    thread_local long n = 0;
    return n;
}

/// The launch_pdl calls of this thread while it lives may use the attribute; `first_plain`: the first one does not
/// (it follows something other than a kernel of this kind: a copy, a wait, another stream).
class PdlScope {
public:
    explicit PdlScope(bool on, bool first_plain = false) : prev_(pdl_state()) {
        pdl_state().on = on && pdl_requested();
        pdl_state().plain = first_plain ? 1 : 0;
    }
    ~PdlScope() { pdl_state() = prev_; }
    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;

private:
    PdlState prev_;
};

}  // namespace basalt::kernels

#include "basalt/gpu/runtime.hpp"

namespace basalt::kernels {

#if defined(__HIPCC__)
__device__ __forceinline__ void pdl_wait() {}
__device__ __forceinline__ void pdl_launch_dependents() {}
#endif

inline bool pdl_launch_wanted() { return false; }
inline bool pdl_consume_plain() { return false; }

#if defined(__HIPCC__)
template <typename... KArgs, typename... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    kernel<<<grid, block, smem, stream>>>(args...);
}
#endif

}  // namespace basalt::kernels

