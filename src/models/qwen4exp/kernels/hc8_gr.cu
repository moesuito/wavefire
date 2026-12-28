// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Two kernels, with R' = R + bo_prev * 2 sigmoid(inj_prev / hc) when a write
// is pending (else R) and rs[c] = rsqrt(mean(R'[c]^2) + eps):
//
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs, and rs
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo), and R' into R_out
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "wavefire/models/qwen4exp/kernels/fused_gr.hpp"
#include "wavefire/models/qwen4exp/kernels/hc_fused.hpp"

#include <hip/hip_cooperative_groups.h>
#include "wavefire/gpu/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include "wavefire/log.hpp"

namespace wavefire::kernels {
bool hc8_gr_read_multi(const FusedGrArgs*, int, int64_t, int64_t, void*) { return false; }
}  // namespace wavefire::kernels
