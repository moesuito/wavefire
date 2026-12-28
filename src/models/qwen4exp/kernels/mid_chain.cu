// src/models/qwen4exp/kernels/mid_chain.cu - see include/basalt/models/qwen4exp/kernels/mid_chain.hpp.
//
// Its own translation unit: the device code of dense_tc.cu / gdn_window.cu / hc_fused.cu (and the helpers of
// attn_chain_kernel.cuh's phase code) without their host sides.  Built WITHOUT fast math, like them.
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#ifdef MID_VARIANT
#define MID_FN(x) x##_a3b
#else
#define MID_FN(x) x
#endif
namespace basalt::kernels {
void MID_FN(mid_chain_init)() {}
#ifndef MID_VARIANT
int mid_chain_ring_slots(int, int, int) { return 0; }
bool mid_chain_out_exact(int, const void*, int, int) { return false; }
#endif
bool MID_FN(mid_chain_supported)(const MidChainArgs&) { return false; }
void MID_FN(mid_chain)(const MidChainArgs&, void*) {
    basalt::log::error("basalt", "mid_chain: Hopper-only persistent chain is not supported on HIP");
    std::exit(1);
}
}  // namespace basalt::kernels
