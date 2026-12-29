// src/models/qwen4exp/kernels/qsa_decode_attn.cu - see include/wavefire/models/qwen4exp/kernels/qsa_decode_attn.hpp.
#include "wavefire/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q8.hpp"
#include "wavefire/kernels/packed_byte.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q4.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_seg.hpp"
#include "wavefire/kernels/kv_fp4.cuh"
#include "wavefire/kernels/q8_1_fm.cuh"
#include "fwht256.cuh"

#include "wavefire/gpu/runtime.hpp"

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include "wavefire/log.hpp"

#include "wavefire/models/qwen4exp/shape.hpp"

namespace wavefire::kernels {
using models::qwen4exp::kFlash;
using models::qwen4exp::kMoe;
using models::qwen4exp::kMoeShape;
using models::qwen4exp::kA3b;
using models::qwen4exp::kA3bShape;
using models::qwen4exp::kShapeCount;
using models::qwen4exp::shape_index;
static_assert(kShapeCount == 3, "each shape runs a copy of this file's code below (its own or one of the same width) and has a case in each entry point");

// the code once for each width it holds: Flash-Next's copy is the code it always had
#define Q4_NS q4_flash
#define Q4_SHAPE kFlash
#define Q4_STAGED 0
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#undef Q4_STAGED
#define Q4_NS q4_moe
#define Q4_SHAPE kMoe
#define Q4_STAGED 1   // 8 query heads per key head
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
#undef Q4_STAGED
// Qwen4-35B-A3B's query heads is Qwen4-MoE's: it runs that copy
static_assert(kA3b.heads == kMoe.heads, "the copy kA3bShape dispatches to has its query heads");

// the entry points, to the active shape's copy
void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream, const float* q_full, float* attn_gated, void* xq, bool rotated) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotated); break;
        case kA3bShape: q4_moe::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotated); break;
        default: q4_flash::qsa_decode_attn_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, stream, q_full, attn_gated, xq, rotated);
    }
}
void qsa_decode_attn_seg_k8v5(const float* q, const QsaSegTable& t, const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_decode_attn_seg_k8v5(q, t, ids, steps, cap, s, scratch, attn, n_q, stream); break;
        case kA3bShape: q4_moe::qsa_decode_attn_seg_k8v5(q, t, ids, steps, cap, s, scratch, attn, n_q, stream); break;
        default: q4_flash::qsa_decode_attn_seg_k8v5(q, t, ids, steps, cap, s, scratch, attn, n_q, stream);
    }
}
uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    switch (shape_index()) {
        case kMoeShape: return q4_moe::qsa_decode_attn_scratch_floats(cap, s);
        case kA3bShape: return q4_moe::qsa_decode_attn_scratch_floats(cap, s);
        default: return q4_flash::qsa_decode_attn_scratch_floats(cap, s);
    }
}
void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step, int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    switch (shape_index()) {
        case kMoeShape: q4_moe::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream); break;
        case kA3bShape: q4_moe::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream); break;
        default: q4_flash::qsa_decode_attn_step(q, pools, ids, step, cap, s, scratch, attn, stream);
    }
}

}  // namespace wavefire::kernels
