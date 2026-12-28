#pragma once
// include/basalt/gpu/gfx11_wmma.hpp - whether this device runs the kernels written for gfx11's matrix units.
#if defined(__HIPCC__) || defined(BASALT_BACKEND_HIP)
#include "basalt/gpu/runtime.hpp"

#include <string>

namespace basalt::gpu {
inline bool has_gfx11_wmma() {
    static const bool yes = [] {
        int d = 0;
        hipDeviceProp_t p;
        return hipGetDevice(&d) == hipSuccess && hipGetDeviceProperties(&p, d) == hipSuccess && std::string(p.gcnArchName).rfind("gfx11", 0) == 0;
    }();
    return yes;
}
}  // namespace basalt::gpu
#endif
