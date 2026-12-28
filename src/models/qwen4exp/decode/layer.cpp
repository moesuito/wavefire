
// src/models/qwen4exp/decode/layer.cpp - the GDN layer, composed.  See the header for the operation order and its traps.
#include "wavefire/core/device_copy.hpp"
#include "wavefire/models/qwen4exp/decode/layer.hpp"
#include "wavefire/models/qwen4exp/decode/native_head.hpp"
#include "wavefire/models/qwen4exp/decode/kv_arena.hpp"
#include "wavefire/kernels/bf16_bits.hpp"
#include "wavefire/kernels/bf16_gemv.hpp"
#include "wavefire/kernels/elementwise.hpp"
#include "wavefire/models/qwen4exp/kernels/gdn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q4.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q8.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_disk.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "wavefire/kernels/quantize_act.hpp"
#include "wavefire/models/qwen4exp/kernels/rope.hpp"
#include "wavefire/models/qwen4exp/kernels/router_top10.hpp"
#include "wavefire/models/qwen4exp/kernels/s2_gemv_q8.hpp"
#include "wavefire/models/qwen4exp/kernels/s_gemv.hpp"
#include "wavefire/models/qwen4exp/kernels/shared_expert.hpp"
#include "wavefire/kernels/native_mmvq.hpp"
#include "wavefire/models/qwen4exp/kernels/native_moe.hpp"
#include "wavefire/models/qwen4exp/kernels/native_gdn.hpp"
#include "wavefire/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
#include "wavefire/models/qwen4exp/kernels/native_router.hpp"
#include "wavefire/models/qwen4exp/kernels/native_qsa.hpp"
#include "wavefire/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "wavefire/models/qwen4exp/kernels/mrope.hpp"
#include "wavefire/models/qwen4exp/kernels/native_rope.hpp"
#include "wavefire/models/qwen4exp/kernels/fused_gr.hpp"
#include "wavefire/models/qwen4exp/kernels/cvec.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/fused_gdn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_select.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include "wavefire/gpu/runtime.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>
#include "wavefire/log.hpp"
namespace wavefire::core {
namespace { bool g_shared_early = true; bool g_fused_gr = false; }
namespace {constexpr int Q8K_BYTES_PER_BLOCK = 292;
constexpr int Q8K_ELEMS_PER_BLOCK = 256;
constexpr float RMS_EPS = 1e-6f;
const std::string EMBEDDING_NAME = "token_embd.weight";
// qwen4exp.attention.layer_norm_rms_epsilon, used for BOTH norms here
/// A Q8_K buffer needs `n` a multiple of 256 and `n/256` blocks of 292 bytes.
uint64_t q8k_bytes(int64_t n) { return (uint64_t) (n / Q8K_ELEMS_PER_BLOCK) * Q8K_BYTES_PER_BLOCK; }
/// `s_gemv_q8k` takes the canonical-form attributes; a `WeightRef` carries them, and a tensor that is NOT
/// quantized has none.  Returns false and names the tensor rather than building a form out of zeroes - which
/// would decode every code as `0 + bias` and produce a perfectly finite wrong answer.
bool sform_of(const WeightRef& r, wavefire::kernels::SForm& f, const std::string& name, std::string& err) {    if (!r.quantized()) {        err = name + " is not a quantized tensor, so it has no S-form";        return false;    }    f.code_bits = r.code_bits;    f.code_bias = r.code_bias;    f.group_elems = r.group_elems;    f.codebook = r.codebook_iq4nl ? wavefire::kernels::Codebook::Iq4Nl : wavefire::kernels::Codebook::Affine;    f.has_offset = r.has_offset;    f.act_kind = r.act_kind;
// carried, not derived - see the note on `SForm::act_kind`
return true;}
/// The three canonical planes of a quantized tensor, located INSIDE the loaded region.
//
//
// **THE SIZES ARE NOT RE-DERIVED HERE.**  Computing `scales_bytes = n_out * n_groups * sizeof(float)` would assume
/// 4 bytes per scale for every tensor, but tensors holding fp16 scales in the file (all Q2_0 expert tensors, plus
/// Q4_0, Q5_0, Q8_0 and IQ4_NL) would then get a plane TWICE the real one.  The loader widens fp16 scales to f32
/// on the way into the arena and records the resulting plane sizes in the `WeightRef`, so this function reads what
/// was loaded.  The redundancy is deliberate: the sizes come from ONE place (the index, checked against the span by
/// the loader), and this function only checks that they describe the tensor it was given.
//
//
// **THE PLANE KEY IS `offsets`, NOT `mins`.**  A tool that looks for `mins` omits the offset plane of the Q4_K/Q5_K
/// tensors, so the arena is sized without it AND the bytes are never copied.  This function refuses rather than
/// guessing.
struct Planes {    const uint8_t* codes = nullptr;    const float* scales = nullptr;    const float* offset = nullptr;
///< null when the form has none
};
bool plane_ptrs(const WeightRef& r, const std::string& name, Planes& out, std::string& err) {
// S2, S4 AND S8 ALL SPLIT THE SAME WAY.  The plane LOCATION does not depend on the code width - the three sizes come
// from the index and are checked against the tensor below - so the guard is here to catch a tensor that is not
// quantized at all, not to pick a decoder.  WHICH KERNEL reads the planes is the caller's choice and the two differ: an
// S2 tensor's activation contract is Q8_0 (`s2_gemv_q8`) while a K-quant's is Q8_K (`s_gemv_q8k`).
if (r.code_bits != 2 && r.code_bits != 4 && r.code_bits != 8) {        err = name + ": code_bits " + std::to_string(r.code_bits) + " is not an S2/S4/S8 form";        return false;    }    const uint64_t end = r.codes_bytes + r.scales_bytes + r.offset_bytes;    if (r.codes_bytes == 0 || r.scales_bytes == 0 || end != r.bytes) {        char buf[320];        std::snprintf(buf, sizeof buf,                      "%s: the planes add up to %llu B but the tensor is %llu B (codes %llu, scales %llu, "                      "offsets %llu) - what the loader recorded is not the layout that was loaded",                      name.c_str(), (unsigned long long) end, (unsigned long long) r.bytes,                      (unsigned long long) r.codes_bytes, (unsigned long long) r.scales_bytes,                      (unsigned long long) r.offset_bytes);        err = buf;        return false;    }    if (r.has_offset != (r.offset_bytes != 0)) {        err = name + ": has_offset is " + std::to_string(r.has_offset ? 1 : 0) + " but the offset plane is " +              std::to_string(r.offset_bytes) + " B";        return false;    }    const uint8_t* base = (const uint8_t*) r.data;    out.codes = base;    out.scales = (const float*) (base + r.codes_bytes);    out.offset = r.offset_bytes ? (const float*) (base + r.codes_bytes + r.scales_bytes) : nullptr;    return true;}
constexpr int TPR = 32;

void project_bf16(const float* x, const uint16_t* weights, float* out, int64_t n_in, int64_t n_out, void* stream) {
    wavefire::kernels::bf16_gemv_fp32_mmvf(x, weights, out, n_in, n_out, stream);
}
// The doorbell ring kernel lives in src/kernels/cuda/elementwise.cu; this file is HOST code.
//
// WHICH ACTIVATION A QUANTIZED WEIGHT WANTS is a property of the **TENSOR**, not of its role: the same name is
// quantized per LAYER (attn_qkv: IQ4_XS, Q3_K, Q2_0, Q4_K; attn_gate: Q3_K, IQ4_XS, Q4_K, Q2_0; attn_q: Q3_K,
// IQ4_XS, Q2_0), and the activation contract fixes the rule per TYPE:
//
//     code_bits == 2           ->  Q8_0,  via `quantize_q8_0` + `s2_gemv_q8`
//     anything else quantized  ->  Q8_K,  via `quantize_q8_K` + `s_gemv_q8k_split`
//
// Getting it wrong is worth a percent on the GEMV - a plausible vector, not a broken one.  `s_gemv_q8k`'s own guard
// catches it (`code_bits 2 has no Q8_K contract`).
//
// `x80` and `xq8k` are the two quantized images of the SAME activation; a caller produces both once and this
// picks.  Producing only the one it thinks it needs is how the assumption gets baked in.
bool gemv_quantized(const WeightRef& w, const Planes& p, const wavefire::kernels::SForm& f, const uint8_t* x80, const uint8_t* xq8k,                    float* y, int64_t n_in, int64_t n_out, const std::string& name, void* stream,                    std::string& err, const float* x_f32 = nullptr, bool x_q8_1_ready = false) {
    using namespace wavefire::kernels;
    if (w.native_data) {
        if (!x_f32 || !w.native_q8_1 || !stream || n_in != w.ne0 || n_out != w.ne1) {
            err = name + ": native projection requires matching FP32 input and session scratch";
            return false;
        }
        try {
            // a caller whose previous native projection quantized the SAME x into the shared scratch, with no native
            // projection in between, passes x_q8_1_ready and the quantize is skipped.
            if (!x_q8_1_ready) native_quantize_q8_1(x_f32, w.native_q8_1, (int) n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, y,
                        (int) n_in, (int) n_out, 1, stream);
        } catch (const std::exception& error) {
            err = name + ": " + error.what();
            return false;
        }
        return true;
    }
    if ((w.code_bits == 2 || !w.wants_q8k()) ? !x80 : !xq8k) {
        err = name + ": missing canonical quantized activation";
        return false;
    }
    if (w.code_bits == 2) {
// S2 carries no offset plane and no SForm: its attributes are fixed (2 bits, group 64, bias -1), which
// is why `s2_gemv_q8` takes neither.
if (w.has_offset || p.offset != nullptr) {            err = name + ": an S2 form must have no offset plane";            return false;        }        if (w.group_elems != 64 || w.code_bias != -1) {            err = name + ": an S2 form must be group 64 with bias -1, this one is group " +                  std::to_string(w.group_elems) + " with bias " + std::to_string(w.code_bias);            return false;        }        s2_gemv_q8(x80, p.codes, p.scales, y, n_in, n_out, TPR, stream);        return true;    }
// **A LEGACY 4/8-BIT FORM WANTS Q8_0, NOT Q8_K, AND `code_bits` CANNOT TELL YOU WHICH.**  Every legacy tensor in
// this pack apart from `ffn_down_shexp` is Q2_0, whose attributes happen to be S2's, but Q5_0 and Q5_K are both 8-bit
// with bias -16 and differ only in `has_offset`, and IQ4_NL and IQ4_XS differ in NOTHING the S-form carries.  The
// kind therefore comes from the manifest's `source_type`, through the index.
if (!w.wants_q8k()) {        s_gemv_q8_0_split(x80, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);        return true;    }    s_gemv_q8k_split(xq8k, p.codes, p.scales, p.offset, y, n_in, n_out, f, stream);    return true;}}
// namespace
namespace { bool g_kv_int8 = false, g_kv_q4 = false, g_kv_fp4 = false, g_kv_hybrid = false, g_kv_k8v5 = false; }
void qsa_set_kv_int8(bool enabled) { g_kv_int8 = enabled; }
bool qsa_kv_int8() { return g_kv_int8; }
void qsa_set_kv_q4(bool enabled) { g_kv_q4 = enabled; }
void qsa_set_kv_fp4(bool enabled) { g_kv_fp4 = enabled; }
void qsa_set_kv_hybrid(bool enabled) { g_kv_hybrid = enabled; }
bool qsa_kv_hybrid() { return g_kv_hybrid; }
void qsa_set_kv_k8v5(bool enabled) { g_kv_k8v5 = enabled; }
bool qsa_kv_k8v5() { return g_kv_k8v5; }
uint64_t gdn_buffers_bytes(const ModelGeometry& g) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd),
// x_q8k
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
(uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) C * 4,
// qkv
(uint64_t) C * 4,
// conv_out
(uint64_t) C * 4,
// h
(uint64_t) g.ssm_v_heads * 4,
// alpha
(uint64_t) g.ssm_v_heads * 4,
// beta
(uint64_t) g.ssm_v_heads * 4,
// gate
(uint64_t) g.ssm_v_heads * g.ssm_state_size * 4,
// o
(uint64_t) V * 4,
// z
(uint64_t) V * 4,
// y
q8k_bytes(V),
// y_q8k
(uint64_t) (V / 32) * 34,
// y_q8_0
(uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4,
// state
(uint64_t) C * (g.ssm_d_conv - 1) * 4,
// conv_state
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t gdn_buffers_init(const ModelGeometry& g, void* base, GdnBuffers& b) {    const int64_t C = g.ssm_conv_channels;    const int64_t V = g.ssm_value_dim;    const uint64_t parts[] = {        q8k_bytes(g.n_embd), (uint64_t) (g.n_embd / 32) * 34, (uint64_t) g.n_embd * 2, (uint64_t) C * 4,        (uint64_t) C * 4, (uint64_t) C * 4,        (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4, (uint64_t) g.ssm_v_heads * 4,        (uint64_t) g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) V * 4, (uint64_t) V * 4, q8k_bytes(V),        (uint64_t) (V / 32) * 34,        (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size * 4, (uint64_t) C * (g.ssm_d_conv - 1) * 4,    };    uint8_t* p = (uint8_t*) base;    void* ptr[16];    uint64_t total = 0;    for (int i = 0; i < 16; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_q8k = (uint8_t*) ptr[0];    b.x_q8_0 = (uint8_t*) ptr[1];    b.x_bf16 = (uint16_t*) ptr[2];    b.qkv = (float*) ptr[3];    b.conv_out = (float*) ptr[4];    b.h = (float*) ptr[5];    b.alpha = (float*) ptr[6];    b.beta = (float*) ptr[7];    b.gate = (float*) ptr[8];    b.o = (float*) ptr[9];    b.z = (float*) ptr[10];    b.y = (float*) ptr[11];    b.y_q8k = (uint8_t*) ptr[12];    b.y_q8_0 = (uint8_t*) ptr[13];    b.state = (float*) ptr[14];    b.conv_state = (float*) ptr[15];    return total;}
// ================================ the MoE block ================================
uint64_t moe_buffers_bytes(const ModelGeometry& g, int64_t k) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2,
// x_bf16
(uint64_t) g.n_embd * 2,
// x_f16
(uint64_t) g.n_expert * 4,
// logits
(uint64_t) k * 4,
// ids (int32)
(uint64_t) k * 4,
// weights
(uint64_t) g.n_embd * 4,
// shared
wavefire::kernels::shared_expert_scratch_bytes(g.n_ff),
// the shared expert's own scratch
(uint64_t) (g.n_embd / 32) * 34,
// x_q8_0
q8k_bytes(g.n_embd),
// x_q8k
(uint64_t) g.n_ff * 4,
// dense_gate
(uint64_t) g.n_ff * 4,
// dense_up
wavefire::kernels::native_q8_1_bytes((int) g.n_embd, 1),
// dense_q8_1
};    uint64_t total = 0;    for (uint64_t v : parts) total += (v + 15) & ~(uint64_t) 15;    return total;}
uint64_t moe_buffers_init(const ModelGeometry& g, int64_t k, void* base, MoEBuffers& b) {    const uint64_t parts[] = {        (uint64_t) g.n_embd * 2, (uint64_t) g.n_embd * 2, (uint64_t) g.n_expert * 4,        (uint64_t) k * 4, (uint64_t) k * 4, (uint64_t) g.n_embd * 4,        wavefire::kernels::shared_expert_scratch_bytes(g.n_ff),        (uint64_t) (g.n_embd / 32) * 34, q8k_bytes(g.n_embd),        (uint64_t) g.n_ff * 4, (uint64_t) g.n_ff * 4, wavefire::kernels::native_q8_1_bytes((int) g.n_embd, 1),    };    uint8_t* p = (uint8_t*) base;    void* ptr[12];    uint64_t total = 0;    for (int i = 0; i < 12; ++i) {        ptr[i] = p;        const uint64_t al = (parts[i] + 15) & ~(uint64_t) 15;        p += al;        total += al;    }    b.x_bf16 = (uint16_t*) ptr[0];    b.x_f16 = (uint16_t*) ptr[1];    b.logits = (float*) ptr[2];    b.ids = (int*) ptr[3];    b.weights = (float*) ptr[4];    b.shared = (float*) ptr[5];    b.sh_scratch = (float*) ptr[6];    b.x_q8_0 = (uint8_t*) ptr[7];    b.x_q8k = (uint8_t*) ptr[8];    b.dense_gate = (float*) ptr[9];    b.dense_up = (float*) ptr[10];    b.dense_q8_1 = (uint8_t*) ptr[11];    return total;}
bool moe_route(const WeightTable& tables, const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b,               const float* x, void* stream, std::string& err, const Doorbell* db) {    if (g.dense()) return true;        using namespace wavefire::kernels;    const LayerView v(tables, layer);    const WeightRef* w_router = v.get("ffn_gate_inp.weight");    if (w_router == nullptr) { err = v.name("ffn_gate_inp.weight") + " is missing"; return false; }    if (k < 1 || k > 64) { err = "moe_route: k must be 1..64"; return false; }
// ---- the router's activation.  The router's weight is BF16 and that is the one the Python reference singles out.
// ---- logits = ffn_gate_inp @ x.  The weight is BF16, so this is the BF16 MMVF and not `s_gemv`; using the fp16
// activation here instead is an error that flips a selection.
project_bf16(x, (const uint16_t*) w_router->data, b.logits, g.n_embd, g.n_expert, stream);
// ---- routing: softmax over ALL experts, stable descending argsort with ties by index, gather, renormalise
// the native fused router is built for 512 or 256 experts and 10 or 8 picks; anything else takes the generic top-k kernel
if (native_router_supported(g.n_expert, k) && g.norm_topk) {
    try { native_router(b.logits, b.ids, b.weights, (int) g.n_expert, (int) k, stream); }
    catch (const std::exception& error) { err = v.name("router") + ": " + error.what(); return false; }
} else router_top10(b.logits, 1, (int) g.n_expert, (int) k, b.ids, b.weights, stream, g.norm_topk);
// ---- THE DOORBELL, AND IT IS THE WHOLE POINT OF THE PROTOCOL.  The routed experts' INPUT (`x`) and the miss list
// (`ids`, `weights`) are published to the host HERE, before anything that depends on them, so a CPU pool can start
// on them while the GPU keeps working.  Both the copy and the ring are captured into `G[l]` like anything else - a
// kernel writing mapped pinned memory, which the host sees early in the graph.
if (db != nullptr) {
    wavefire::kernels::doorbell_publish(x, b.ids, b.weights, g.n_embd, k, db->d_x_f, db->d_ids, db->d_weights, db->d_seq,
                                      stream);
}
return true;}
bool moe_combine_parts(const ModelGeometry& g, int64_t layer, int64_t k, const MoEBuffers& b, const float* parts,
                       float* out, void* stream, std::string& err) {
    using namespace wavefire::kernels;
    if (k < 1 || k > 64) { err = "moe_finish: k must be 1..64"; return false; }
    // ---- the combination: sum of w[i] * parts[i], plus the shared output ADDED PLAIN.
//
// **`parts` IS COMBINED WITH `b.weights`, WHICH `moe_route` WROTE FOR *THIS* LAYER.**  That is the whole
// reason this is a separate function: a caller that passes the previous layer's expert vectors gets
// `sum_j w_l[j] * expert_{ids_{l-1},j}(x_{l-1})`, which is finite, fluent and not the model.
try {
    native_moe_combine(parts, b.weights, b.shared, out, g.n_embd, k, stream);
} catch (const std::exception& error) {
    err = "blk." + std::to_string(layer) + ".moe_combine" + ": " + error.what();
    return false;
}
return true;}
bool layer_verify_compatible(std::string& why) {
    // the verify window reproduces exactly this configuration's per-token arithmetic.
    if (!g_fused_gr) {
        why = "the fused hyper-connection read is off";
        return false;
    }
    return true;
}
void layer_set_fused_gr(bool enabled) { g_fused_gr = enabled; }
void layer_set_shared_early(bool enabled) { g_shared_early = enabled; }
// ================================ the QSA mixer ================================
using wavefire::kernels::QsaShapes;
/// The geometry the QSA kernels want, from the one place that defines it.  `ModelGeometry` carries the widths
/// the LAYOUT needs; `QsaShapes` adds `n_rot`, `idx_block` and `idx_top_k`, which are kernel contracts.
QsaShapes qsa_shapes(const ModelGeometry& g) {    QsaShapes s = wavefire::kernels::qsa_real_shapes();    s.n_head = g.n_head;    s.n_head_kv = g.n_head_kv;    s.head_dim = g.head_dim;    s.idx_n_head = g.idx_q_heads;    s.idx_dim = g.idx_key_dim; s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;    return s;}
namespace {using wavefire::kernels::QsaIndexerBuffers;
uint64_t align_up16(uint64_t n) { return (n + 15) & ~15ull; }
/// One cursor over an arena, so every region is 16-byte aligned without a list of hand-added offsets.
struct Cursor {    uint8_t* p;    uint64_t used = 0;    template <typename T>    T* take(uint64_t count) {        T* r = (T*) (p + used);        used = align_up16(used + count * sizeof(T));        return r;    }    uint8_t* take_bytes(uint64_t n) {        uint8_t* r = p + used;        used = align_up16(used + n);        return r;    }};
// `TPR` and `gemv_quantized` live in the FIRST anonymous namespace, above, because `gdn_layer` needs the
// dispatch too and the two must not be able to drift.
}
// namespace
namespace {
// KV streaming: 0 keeps every cell in VRAM.
int64_t g_kv_resident = 0;
uint64_t g_kv_host_bytes = 0;
std::string g_kv_disk_dir;
// the elastic KV's floor (0: off)
int64_t g_kv_elastic = 0;
bool g_kv_lazy = false;
QsaKvGroup* g_kv_group = nullptr;

/// How one state holds its K/V: `mode` as in QsaState::kv_mode, `slots` VRAM pages of `pages` logical ones.
struct KvPlan {
    int mode = 0;
    int64_t pages = 0, slots = 0, pooled_rows = 0;
};
KvPlan kv_plan(const QsaShapes& s, int64_t max_cells, int64_t ring_cells) {
    KvPlan p;
    p.pages = (max_cells + s.page_size - 1) / s.page_size;
    p.slots = p.pages;
    p.pooled_rows = max_cells / s.idx_block + 2;
    if (g_kv_resident <= 0 || ring_cells < 0) return p;   // ring_cells < 0: always fully resident
    if (ring_cells > 0) {
        const int64_t r = (ring_cells + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 2; p.slots = r; p.pooled_rows = 2; }   // the drafter has no indexer
    } else {
        const int64_t r = (std::max(g_kv_resident, qsa_kv_resident_min()) + s.page_size - 1) / s.page_size;
        if (r < p.pages) { p.mode = 1; p.slots = r; }
    }
    return p;
}
// A state is elastic when the process asks for it and its K/V is whole in VRAM: the K/V pools, the indexer's pooled
// keys and the rope tables then live in the state's arena, backed by prefix.  The pooled keys are one row per
// idx_block cells, so they page with the K/V only when a page holds a whole number of rows.
bool kv_elastic_state(const QsaShapes& s, const KvPlan& p) {
    return g_kv_elastic > 0 && p.mode == 0 && s.idx_block > 0 && s.page_size % s.idx_block == 0;
}
// A whole-in-VRAM state's page table is the identity (logical page p at p * page_mul) and nothing writes it: one table per
// (device, pages, multiplier) serves every such state of the process, so a session's layers and all its slots read one
// table and a long context does not cost a table per layer of every slot.  Null when the device has no memory for it.
int32_t* identity_page_table(int64_t pages, int64_t mul) {
    static std::mutex mu;
    static std::map<std::tuple<int, int64_t, int64_t>, int32_t*> tables;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const std::lock_guard<std::mutex> lock(mu);
    int32_t*& t = tables[{dev, pages, mul}];
    if (t != nullptr) return t;
    std::vector<int32_t> tab((size_t) pages);
    for (int64_t i = 0; i < pages; ++i) tab[(size_t) i] = (int32_t) (i * mul);
    if (cudaMalloc((void**) &t, std::max<size_t>(tab.size() * 4, 4)) != cudaSuccess) {
        (void) cudaGetLastError();
        t = nullptr;
        return nullptr;
    }
    wavefire::core::device_copy(t, tab.data(), tab.size() * 4, cudaMemcpyHostToDevice);
    return t;
}
uint64_t kv_pool_bytes(const QsaShapes& s, int64_t pages, bool k8v5, bool hybrid, bool int8) {
    if (k8v5) {   // K8V5: the rotated Q8_0 K blocks plus the rotated Q5_1 V blocks (kv_k8v5.hpp)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * wavefire::kernels::kv_k8v5_bytes_per_head((int) s.head_dim) + 64;
    }
    if (hybrid) {   // K8V4: the INT8 K half (codes + scales) plus the Q4_0 V half (kv_q4.hpp's rotation)
        const uint64_t rows = (uint64_t) pages * s.page_size * s.n_head_kv;
        return rows * (uint64_t) s.head_dim + rows * (uint64_t) (s.head_dim / wavefire::kernels::KV_Q8_GROUP) * 2 +
               rows * wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim) + 64;
    }
    if (g_kv_q4) return (uint64_t) pages * s.page_size * wavefire::kernels::kv_q4_bytes_per_cell(s) + 64;
    return int8 ? (uint64_t) pages * s.page_size * wavefire::kernels::kv_q8_bytes_per_cell(s) + 64
                : (uint64_t) pages * s.n_head_kv * s.page_size * s.head_dim * 2 * 2;
}
}  // namespace

void qsa_set_kv_resident(int64_t cells) { g_kv_resident = cells > 0 ? cells : 0; }
int64_t qsa_kv_resident() { return g_kv_resident; }
void qsa_set_kv_disk_dir(const std::string& dir) { g_kv_disk_dir = dir; }
const std::string& qsa_kv_disk_dir() { return g_kv_disk_dir; }
int64_t qsa_kv_resident_min() { return 20480; }
uint64_t qsa_kv_host_bytes() { return g_kv_host_bytes; }

uint64_t qsa_state_bytes(const ModelGeometry& g, int64_t max_cells, bool with_rope, int64_t ring_cells) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    uint64_t n = 0;
    const bool elastic = kv_elastic_state(s, p);   // elastic: pools, pooled keys and rope live in their own ranges
    if (!elastic)
        n += kv_pool_bytes(s, p.slots, g_kv_k8v5 && ring_cells <= 0, g_kv_hybrid && ring_cells <= 0,
                           g_kv_int8 || g_kv_hybrid) + 4 * 16;   // K/V pools (the VRAM slots)
    if (p.mode != 0) n += (uint64_t) p.pages * 4;                              // page_table (whole: the shared identity)
    if (p.mode == 1) n += wavefire::kernels::kv_stream_map_bytes(p.slots) + 6 * 16;   // the residency map
    n += (uint64_t) (s.idx_block - 1) * s.idx_dim * 4;                         // tail
    n += (uint64_t) s.idx_dim * 4;                                             // dead
    if (!elastic) n += (uint64_t) p.pooled_rows * s.idx_dim * 4;               // pooled
    n += 16;                                                                   // block_pos
    if (with_rope && !elastic) n += (uint64_t) max_cells * (s.n_rot / 2) * 4 * 2;   // cos + sin tables
    n += wavefire::kernels::qsa_step_bytes();                                    // counts
    n += (uint64_t) s.n_head * 4;                                              // pos_dev
    return align_up16(n) + 256;
}

uint64_t qsa_state_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st,
                        const QsaState* share_rope, int64_t ring_cells,
                        wavefire::kernels::KvDiskBacking* kv_disk, int kv_disk_layer) {
    const QsaShapes s = qsa_shapes(g);
    const KvPlan p = kv_plan(s, max_cells, ring_cells);
    const int64_t pages = p.pages;
    Cursor c{(uint8_t*) base};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    // Hybrid K8V4, main layers only (the drafter's state is created with the globals toggled to INT8 -
    // core/mtp/load.cpp). Streamed mode is refused outright; program/cli/options.cpp validates it too, this is the backstop.
    if (g_kv_hybrid && ring_cells <= 0) {
        if (p.mode == 1) {
            wavefire::log::error("wavefire", "hybrid K8V4 KV does not support --kv-resident streaming");
            return 0;
        }
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    // K8V5, main layers only (the drafter's state is created with the global off and INT8 on - mtp/load.cpp).
    if (g_kv_k8v5) {
        if (ring_cells > 0) {
            wavefire::log::error("wavefire", "K8V5 KV does not support a KV ring");
            return 0;
        }
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;   // K8V4 rotates only V (below); K8V5 rotates K, V and Q
    st.kv_mode = p.mode;
    st.n_slots = p.slots;
    const uint64_t rows = (uint64_t) p.slots * s.n_head_kv * s.page_size;   // VRAM rows: the slots
    const uint64_t q4_row = wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = wavefire::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = wavefire::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    st.kv_arena = nullptr;
    std::vector<uint8_t> rope_cos_host, rope_sin_host;   // the rope table, kept to fill the arena as it grows
    const bool elastic = kv_elastic_state(s, p);
    if (elastic) {
        // the same arrays, each in its own reserved range: per page, the row bytes of each array
        const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
        const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / wavefire::kernels::KV_Q8_GROUP) * 2;
        std::vector<uint64_t> page_bytes;
        if (st.kv_hybrid) page_bytes = {code, scale, pr * q4_row};
        else if (st.kv_k8v5) page_bytes = {pr * k80_row, pr * q51_row};
        else if (st.kv_q4) page_bytes = {pr * q4_row, pr * q4_row};
        else if (st.kv_int8) page_bytes = {code, code, scale, scale};
        else page_bytes = {code * 2, code * 2};
        const size_t n_kv = page_bytes.size();
        const std::vector<uint64_t> kv_pb = page_bytes;
        // the pool arrays of a session's states share one range when they interleave evenly: every size of page takes the
        // same number of tenants (the page table's multiplier), array i of the state tenant t of its size's group
        std::string err;
        std::vector<int> tenant(n_kv, -1);   // the array's group (index into group->page_bytes), when grouped
        std::vector<int64_t> tenant_at(n_kv, 0);
        QsaKvGroup* grp = g_kv_group;
        if (grp != nullptr && !grp->refused && grp->layers > 0 && p.mode == 0 && ring_cells <= 0) {
            if (grp->arena == nullptr) {
                std::vector<uint64_t> sizes;
                std::vector<int64_t> per;
                for (uint64_t b : kv_pb) {
                    size_t gi = 0;
                    while (gi < sizes.size() && sizes[gi] != b) ++gi;
                    if (gi == sizes.size()) { sizes.push_back(b); per.push_back(0); }
                    ++per[gi];
                }
                bool even = true;
                for (int64_t n : per) even = even && n == per[0];
                if (!even) grp->refused = true;
                else {
                    std::vector<uint64_t> stride;
                    for (uint64_t b : sizes) stride.push_back(b * (uint64_t) (grp->layers * per[0]));
                    std::vector<uint64_t> tails(stride.size(), 0);
                    // the layers' pooled indexer keys, a row of each layer every page (two spare rows of each past the last)
                    const bool pooled_rows = s.page_size == s.idx_block;
                    if (pooled_rows) {
                        const uint64_t prow = (uint64_t) s.idx_dim * 4 * (uint64_t) grp->layers;
                        stride.push_back(prow);
                        tails.push_back(2 * prow);
                    }
                    KvArena* ga = new KvArena();
                    if (!ga->open(stride, pages, s.page_size, err, tails)) {
                        wavefire::log::error("wavefire", "elastic KV: %s", err.c_str());
                        delete ga;
                        return 0;
                    }
                    ga->set_extent_cells(g_kv_elastic);
                    grp->arena = ga;
                    grp->mul = grp->layers * per[0];
                    grp->page_bytes = sizes;
                    grp->taken.assign(sizes.size(), 0);
                    grp->pooled = pooled_rows ? (int) sizes.size() : -1;
                    grp->pooled_taken = 0;
                }
            }
            if (!grp->refused) {
                std::vector<int64_t> now = grp->taken;
                bool fits = true;
                for (size_t i = 0; i < n_kv; ++i) {
                    size_t gi = 0;
                    while (gi < grp->page_bytes.size() && grp->page_bytes[gi] != kv_pb[i]) ++gi;
                    if (gi == grp->page_bytes.size() || now[gi] >= grp->mul) { fits = false; break; }
                    tenant[i] = (int) gi;
                    tenant_at[i] = now[gi]++;
                }
                if (!fits) {
                    wavefire::log::error("wavefire", "elastic KV: a state's pool arrays do not fit the session's shared range");
                    return 0;
                }
                grp->taken = now;
            }
        }
        const bool grouped = grp != nullptr && !grp->refused && grp->arena != nullptr && tenant[0] >= 0;
        // the indexer's pooled keys (one row per idx_block cells, two spare rows past the last block): a tenant of the
        // group's interleaved range, or this state's own; then, for the state that owns the rope table, its cos and sin rows
        const uint64_t row = (uint64_t) s.idx_dim * 4, rope_row = (uint64_t) (s.n_rot / 2) * 4;
        const bool pooled_grouped = grouped && grp->pooled >= 0;
        if (pooled_grouped && grp->pooled_taken >= grp->layers) {
            wavefire::log::error("wavefire", "elastic KV: a state's pooled keys do not fit the session's shared range");
            return 0;
        }
        const int64_t pooled_tenant = pooled_grouped ? grp->pooled_taken++ : -1;
        if (grouped) page_bytes.clear();   // the pool arrays are the group's; this state's own ranges are the rest
        const size_t n_own = grouped ? 0 : n_kv;
        std::vector<uint64_t> tails(page_bytes.size(), 0);
        if (!pooled_grouped) {
            page_bytes.push_back((uint64_t) (s.page_size / s.idx_block) * row);
            tails.push_back(2 * row);
        }
        const size_t rope_at = page_bytes.size();   // the cos array (sin follows), when this state owns the table
        if (share_rope == nullptr) {
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            page_bytes.push_back((uint64_t) s.page_size * rope_row);
            tails.resize(page_bytes.size(), 0);
        }
        // the table is built on the host (as below) and kept by the arena, which fills each page it maps from it
        if (share_rope == nullptr) {
            rope_cos_host.resize((size_t) max_cells * rope_row);
            rope_sin_host.resize((size_t) max_cells * rope_row);
            wavefire::kernels::build_rope_table((int) s.n_rot, wavefire::kernels::rope_scaling(), (int) max_cells,
                                              (float*) rope_cos_host.data(), (float*) rope_sin_host.data());
        }
        // a state whose arrays are all the group's has no range of its own
        KvArena* a = page_bytes.empty() ? nullptr : new KvArena();
        if (a != nullptr && !a->open(page_bytes, pages, s.page_size, err, tails)) {
            wavefire::log::error("wavefire", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (share_rope == nullptr) {
            a->set_contents(rope_at, std::move(rope_cos_host));
            a->set_contents(rope_at + 1, std::move(rope_sin_host));
        }
        // mapped on the floor's grid: a deep request's pages go back to a shallower one, or to a streamed slot pool
        if (a != nullptr) a->set_extent_cells(g_kv_elastic);
        if (a != nullptr && !g_kv_lazy && !a->map(std::min(g_kv_elastic, max_cells), err)) {
            wavefire::log::error("wavefire", "elastic KV: %s", err.c_str());
            delete a;
            return 0;
        }
        if (grouped) {
            st.kv_group = grp->arena;
            st.page_mul = grp->mul;
            if (!g_kv_lazy && !grp->arena->map(std::min(g_kv_elastic, max_cells), err)) {
                wavefire::log::error("wavefire", "elastic KV: %s", err.c_str());
                delete a;
                return 0;
            }
        }
        // array i of the pool arrays: this state's own range, or its tenant of the group's
        const auto pool_array = [&](size_t i) -> uint8_t* {
            return grouped ? grp->arena->array((size_t) tenant[i]) + (uint64_t) tenant_at[i] * kv_pb[i] : a->array(i);
        };
        st.kv_arena = a;
        if (pooled_grouped) {
            st.idx_pooled = (float*) (grp->arena->array((size_t) grp->pooled) + (uint64_t) pooled_tenant * row);
            st.idx_pooled_stride = s.idx_dim * grp->layers;
        } else {
            st.idx_pooled = (float*) a->array(n_own);
            st.idx_pooled_stride = s.idx_dim;
        }
        if (share_rope == nullptr) {
            st.cos_tab = (float*) a->array(rope_at);
            st.sin_tab = (float*) a->array(rope_at + 1);
        }
        if (st.kv_hybrid) {
            st.k_q = (int8_t*) pool_array(0); st.k_scale = (uint16_t*) pool_array(1); st.v_q4 = pool_array(2);
        } else if (st.kv_k8v5) {
            st.k_q80 = pool_array(0); st.v_q51 = pool_array(1);
        } else if (st.kv_q4) {
            st.k_q4 = pool_array(0); st.v_q4 = pool_array(1);
        } else if (st.kv_int8) {
            st.k_q = (int8_t*) pool_array(0); st.v_q = (int8_t*) pool_array(1);
            st.k_scale = (uint16_t*) pool_array(2); st.v_scale = (uint16_t*) pool_array(3);
        } else {
            st.k_pool = (uint16_t*) pool_array(0); st.v_pool = (uint16_t*) pool_array(1);
        }
    } else if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_k8v5) {
        st.k_q80 = c.take<uint8_t>(rows * k80_row);
        st.v_q51 = c.take<uint8_t>(rows * q51_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {   // st, not the global: the drafter's ring is INT8 under --kv k8v4 too
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(rows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
        st.v_scale = c.take<uint16_t>(rows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = p.mode == 0 ? identity_page_table(pages, st.page_mul) : c.take<int32_t>((uint64_t) pages);
    if (st.page_table == nullptr) {
        wavefire::log::error("wavefire", "QSA state: no device memory for the %lld-page table", (long long) pages);
        qsa_state_release(st);
        return 0;
    }
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map = wavefire::kernels::KvStreamMap{};
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = p.slots;
    if (p.mode == 1) {
        st.map.slot_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_stamp = c.take<int32_t>((uint64_t) p.slots);
        st.map.slot_ref = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_block = c.take<int32_t>((uint64_t) p.slots);
        st.map.miss_slot = c.take<int32_t>((uint64_t) p.slots);
        st.map.ctl = c.take<int32_t>((uint64_t) wavefire::kernels::kKvCtlInts);
    }
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = p.pooled_rows;
    if (!elastic) {
        st.idx_pooled = c.take<float>((uint64_t) p.pooled_rows * s.idx_dim);
        st.idx_pooled_stride = s.idx_dim;
    }
    st.idx_block_pos = c.take<int32_t>(1);
    if (share_rope != nullptr) {
        st.cos_tab = share_rope->cos_tab;
        st.sin_tab = share_rope->sin_tab;
    } else if (!elastic) {
        st.cos_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
        st.sin_tab = c.take<float>((uint64_t) max_cells * (s.n_rot / 2));
    }
    st.step = c.take<int32_t>((uint64_t) wavefire::kernels::kStepCount);
    st.pos_dev = c.take<int32_t>((uint64_t) s.n_head);
    // the pinned staging the uploads copy FROM - see the note on `host_step` in the header
    if (cudaHostAlloc((void**) &st.host_step, wavefire::kernels::qsa_step_bytes(),
                      cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostAlloc((void**) &st.host_pos, (size_t) s.n_head * 4, cudaHostAllocMapped | cudaHostAllocPortable) !=
            cudaSuccess) {
        qsa_state_release(st);
        return 0;   // the caller sees a zero byte count; a half-built state is worse than none
    }
    // KV streaming: the authoritative K/V of every cell, pinned and device-mapped, in the identity layout
    // (or a circular RAM ring when disk-backed INT8 KV is enabled).
    st.host = wavefire::kernels::KvHostPools{};
    st.kv_disk = nullptr;
    st.kv_disk_layer = -1;
    if (p.mode != 0) {
        const bool disk_mode = (p.mode == 1 && kv_disk != nullptr && st.kv_int8 && !st.kv_q4 && !st.kv_hybrid && !st.kv_k8v5);
        const int64_t host_blocks = disk_mode ? kv_disk->ring_blocks() : pages;
        const uint64_t hrows = (uint64_t) host_blocks * s.n_head_kv * s.page_size;
        const uint64_t bytes = (uint64_t) host_blocks * wavefire::kernels::kv_block_bytes(s, qsa_kv_format(st)) + 4 * 256;
        uint8_t* h = nullptr;
        uint8_t* d = nullptr;
        if (cudaHostAlloc((void**) &h, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer((void**) &d, h, 0) != cudaSuccess) {
            if (h != nullptr) cudaFreeHost(h);
            qsa_state_release(st);
            // the driver may pin only a small amount of host memory in all, which is less than a long context of
            // 8-bit KV needs
            if (p.mode == 1) wavefire::log::error("wavefire", "KV streaming: cannot pin %.2f GiB of RAM for a layer's KV copy "
                                 "(%.2f GiB pinned so far) - lower the context, or run without --kv-resident)", (double) bytes / 1073741824.0,
                                 (double) g_kv_host_bytes / 1073741824.0);
            return 0;
        }
        st.host_pinned = h;
        st.host_pinned_bytes = bytes;
        g_kv_host_bytes += bytes;
        Cursor hc{d};
        if (st.kv_k8v5) {
            st.host.k_q80 = hc.take<uint8_t>(hrows * k80_row);
            st.host.v_q51 = hc.take<uint8_t>(hrows * q51_row);
        } else if (st.kv_q4) {
            st.host.k_q4 = hc.take<uint8_t>(hrows * q4_row);
            st.host.v_q4 = hc.take<uint8_t>(hrows * q4_row);
        } else if (st.kv_int8) {
            st.host.k_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.v_q = hc.take<int8_t>(hrows * s.head_dim);
            st.host.k_scale = hc.take<uint16_t>(hrows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
            st.host.v_scale = hc.take<uint16_t>(hrows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
            if (disk_mode) {
                st.host.ring_blocks = host_blocks;
                Cursor hh{h};
                int8_t* h_kq = hh.take<int8_t>(hrows * s.head_dim);
                int8_t* h_vq = hh.take<int8_t>(hrows * s.head_dim);
                uint16_t* h_ks = hh.take<uint16_t>(hrows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
                uint16_t* h_vs = hh.take<uint16_t>(hrows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP));
                std::string kerr;
                if (!kv_disk->register_layer(kv_disk_layer, h_kq, h_vq, h_ks, h_vs, kerr)) {
                    wavefire::log::error("wavefire", "kv_disk: register_layer(%d): %s", kv_disk_layer, kerr.c_str());
                    qsa_state_release(st);
                    return 0;
                }
                st.kv_disk = kv_disk;
                st.kv_disk_layer = kv_disk_layer;
            }
        } else {
            st.host.k_pool = hc.take<uint16_t>(hrows * s.head_dim);
            st.host.v_pool = hc.take<uint16_t>(hrows * s.head_dim);
        }
    }
    // THE ROPE TABLE IS BUILT ON THE HOST IN FLOAT64 and uploaded once, because the reference computes its
    // frequencies in float64 and reproducing that on device means double-precision `pow`/`cos` that need not
    // agree with the host's libm.  A table shorter than the sequence would have the rotation read past it.
    // The process's rope scaling (none by default) is INSIDE the table - the rotation kernels cannot tell.
    if (share_rope == nullptr) {
        if (!elastic) {   // an elastic state's arena is filled from the table as it maps
            std::vector<float> hc((size_t) max_cells * (s.n_rot / 2)), hs((size_t) max_cells * (s.n_rot / 2));
            wavefire::kernels::build_rope_table((int) s.n_rot, wavefire::kernels::rope_scaling(), (int) max_cells,
                                              hc.data(), hs.data());
            wavefire::core::device_copy(st.cos_tab, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice);
            wavefire::core::device_copy(st.sin_tab, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        }
        st.owns_rope = true;
        if (s.n_rot == 64)   // the native and prompt-path rope kernels read it (mrope.hpp)
            wavefire::kernels::rope_table_set(st.cos_tab, st.sin_tab, (int) max_cells, wavefire::kernels::rope_scaling());
    }
    // a whole state's page table is the shared IDENTITY (identity_page_table), the simplest legal mapping; a streamed
    // state starts with nothing resident, a ring at `block % n_slots`.
    if (p.mode == 1) {
        wavefire::kernels::kv_stream_reset(st.map, nullptr);
    } else if (p.mode == 2) {
        wavefire::kernels::kv_ring_table(st.page_table, pages, p.slots, nullptr);
    }
    cudaDeviceSynchronize();
    return c.used;
}

void qsa_set_kv_elastic(int64_t floor_cells) { g_kv_elastic = floor_cells > 0 ? floor_cells : 0; }
int64_t qsa_kv_elastic() { return g_kv_elastic; }
void qsa_set_kv_lazy(bool lazy) { g_kv_lazy = lazy; }
void qsa_set_kv_group(QsaKvGroup* group) { g_kv_group = group; }

void qsa_state_release(QsaState& st) {
    delete st.kv_arena;
    st.kv_arena = nullptr;
    if (st.host_step != nullptr) { cudaFreeHost(st.host_step); st.host_step = nullptr; }
    if (st.host_pos != nullptr) { cudaFreeHost(st.host_pos); st.host_pos = nullptr; }
    if (st.host_pinned != nullptr) {
        cudaFreeHost(st.host_pinned);
        st.host_pinned = nullptr;
        if (g_kv_host_bytes >= st.host_pinned_bytes) g_kv_host_bytes -= st.host_pinned_bytes;
        else g_kv_host_bytes = 0;
        st.host_pinned_bytes = 0;
        st.host = wavefire::kernels::KvHostPools{};
    }
}

void qsa_state_zero(const QsaState& st, const ModelGeometry& g, void* stream) {
    const QsaShapes s = qsa_shapes(g);
    cudaStream_t cs = (cudaStream_t) stream;
    // elastic: only the backed pages (the rest has no memory; mapping more zeroes it)
    const int64_t pages = st.kv_group != nullptr ? st.kv_group->cells() / s.page_size
                        : st.kv_arena != nullptr ? st.kv_arena->cells() / s.page_size : st.n_slots;
    const size_t rows = (size_t) pages * s.n_head_kv * s.page_size;
    // an array of `row` bytes a row: contiguous, or a tenant of the session's range (one page's bytes every page_mul pages')
    const auto clear = [&](void* at, size_t row) {
        if (st.page_mul > 1 && st.kv_group != nullptr)
            cudaMemset2DAsync(at, (size_t) st.page_mul * s.n_head_kv * s.page_size * row, 0, (size_t) s.n_head_kv * s.page_size * row,
                              (size_t) pages, cs);
        else cudaMemsetAsync(at, 0, rows * row, cs);
    };
    if (st.kv_hybrid) {
        clear(st.k_q, s.head_dim);
        clear(st.k_scale, s.head_dim / wavefire::kernels::KV_Q8_GROUP * 2);
        clear(st.v_q4, wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_k8v5) {
        clear(st.k_q80, wavefire::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim));
        clear(st.v_q51, wavefire::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim));
    } else if (st.kv_q4) {
        clear(st.k_q4, wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim));
        clear(st.v_q4, wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim));
    } else if (st.kv_int8) {
        clear(st.k_q, s.head_dim);
        clear(st.v_q, s.head_dim);
        clear(st.k_scale, s.head_dim / wavefire::kernels::KV_Q8_GROUP * 2);
        clear(st.v_scale, s.head_dim / wavefire::kernels::KV_Q8_GROUP * 2);
    } else {
        clear(st.k_pool, s.head_dim * 2);
        clear(st.v_pool, s.head_dim * 2);
    }
    // A streamed state starts over with nothing resident. Its host copy is not cleared (GBs over PCIe per new
    // conversation): no reader names a cell before this sequence has written it, and a block copied in whole
    // carries the unwritten cells past the end, which nothing reads.
    if (st.kv_mode == 1) wavefire::kernels::kv_stream_reset(st.map, stream);
    if (st.kv_disk != nullptr) st.kv_disk->rewind_blocks(st.kv_disk_layer, 0);
    cudaMemsetAsync(st.idx_tail, 0, (size_t) (s.idx_block - 1) * s.idx_dim * 4, cs);
    cudaMemsetAsync(st.idx_dead, 0, (size_t) s.idx_dim * 4, cs);
    // elastic: the pooled rows of the backed pages and the spare rows past them (mapping more zeroes the rest)
    const KvArena* pooled_in = st.idx_pooled_stride != s.idx_dim ? st.kv_group : st.kv_arena;   // the range backing them
    const int64_t pooled_rows =
        pooled_in != nullptr ? std::min(st.idx_pooled_rows, pooled_in->cells() / s.idx_block + 2) : st.idx_pooled_rows;
    cudaMemset2DAsync(st.idx_pooled, (size_t) st.idx_pooled_stride * 4, 0, (size_t) s.idx_dim * 4, (size_t) pooled_rows, cs);
}

namespace {
// The prompt-time state's layout, the pool part as qsa_state_init's whole-in-VRAM one
uint64_t qsa_prompt_layout(const ModelGeometry& g, int64_t max_cells, uint8_t* base, QsaState& st) {
    const QsaShapes s = qsa_shapes(g);
    const int64_t pages = (max_cells + s.page_size - 1) / s.page_size;
    Cursor c{base};
    st = QsaState{};
    st.kv_int8 = g_kv_int8 && !g_kv_q4;
    st.kv_q4 = g_kv_q4;
    st.kv_fp4 = g_kv_q4 && g_kv_fp4;
    if (g_kv_hybrid) {
        st.kv_hybrid = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    if (g_kv_k8v5) {
        st.kv_k8v5 = true;
        st.kv_int8 = false;
        st.kv_q4 = false;
    }
    st.kv_rot = st.kv_q4 || st.kv_k8v5;
    st.kv_mode = 0;
    st.n_slots = pages;
    const uint64_t rows = (uint64_t) pages * s.n_head_kv * s.page_size;
    const uint64_t q4_row = wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80_row = wavefire::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51_row = wavefire::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    const uint64_t scales = rows * (s.head_dim / wavefire::kernels::KV_Q8_GROUP);
    if (st.kv_hybrid) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_k8v5) {
        st.k_q80 = c.take<uint8_t>(rows * k80_row);
        st.v_q51 = c.take<uint8_t>(rows * q51_row);
    } else if (st.kv_q4) {
        st.k_q4 = c.take<uint8_t>(rows * q4_row);
        st.v_q4 = c.take<uint8_t>(rows * q4_row);
    } else if (st.kv_int8) {
        st.k_q = c.take<int8_t>(rows * s.head_dim);
        st.v_q = c.take<int8_t>(rows * s.head_dim);
        st.k_scale = c.take<uint16_t>(scales);
        st.v_scale = c.take<uint16_t>(scales);
    } else {
        st.k_pool = c.take<uint16_t>(rows * s.head_dim);
        st.v_pool = c.take<uint16_t>(rows * s.head_dim);
    }
    st.page_table = c.take<int32_t>((uint64_t) pages);
    st.n_pages = pages;
    st.max_cells = max_cells;
    st.map.page_table = st.page_table;
    st.map.n_blocks = pages;
    st.map.n_slots = pages;
    st.idx_tail = c.take<float>((uint64_t) (s.idx_block - 1) * s.idx_dim);
    st.idx_dead = c.take<float>((uint64_t) s.idx_dim);
    st.idx_pooled_rows = max_cells / s.idx_block + 2;
    st.idx_pooled = c.take<float>((uint64_t) st.idx_pooled_rows * s.idx_dim);
    st.idx_pooled_stride = s.idx_dim;
    st.idx_block_pos = c.take<int32_t>(1);
    return c.used;
}
}  // namespace

uint64_t qsa_prompt_state_bytes(const ModelGeometry& g, int64_t max_cells) {
    QsaState st;
    return align_up16(qsa_prompt_layout(g, max_cells, reinterpret_cast<uint8_t*>(uint64_t{1} << 20), st)) + 256;
}

uint64_t qsa_prompt_state_carve(const ModelGeometry& g, int64_t max_cells, void* base, QsaState& st) {
    return qsa_prompt_layout(g, max_cells, (uint8_t*) base, st);
}

void qsa_prompt_state_clear(const QsaState& st, const ModelGeometry& g, void* stream) {
    qsa_state_zero(st, g, stream);
    wavefire::kernels::kv_ring_table(st.page_table, st.n_pages, st.n_slots, stream);   // n_slots == n_pages: the identity
}

bool qsa_state_copy_cells(QsaState& dst, const QsaState& src, const ModelGeometry& g, int64_t cell0, int64_t cell1,
                          const DeviceCopy& copy, std::string& err, const DeviceCopy2D& copy_2d) {
    const QsaShapes s = qsa_shapes(g);
    if (dst.kv_mode == 2 || src.kv_mode == 2 || (dst.kv_mode == 1 && !dst.host.present()) ||
        (src.kv_mode == 1 && !src.host.present()) || dst.kv_int8 != src.kv_int8 || dst.kv_q4 != src.kv_q4 ||
        dst.kv_hybrid != src.kv_hybrid || dst.kv_k8v5 != src.kv_k8v5) {
        err = "a QSA state copy needs two states of one format, each whole in VRAM or streamed";
        return false;
    }
    if (cell0 < 0 || cell1 < cell0 || cell1 > dst.max_cells || cell1 > src.max_cells) {
        err = "a QSA state copy past a state's cells";
        return false;
    }
    if (cell1 == cell0) return true;
    // the pools, page by page: each array holds a page's rows (kv heads x page cells) back to back
    const uint64_t pr = (uint64_t) s.n_head_kv * s.page_size;
    const uint64_t code = pr * s.head_dim, scale = pr * (s.head_dim / wavefire::kernels::KV_Q8_GROUP) * 2;
    const uint64_t q4 = pr * wavefire::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const uint64_t k80 = pr * wavefire::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim);
    const uint64_t q51 = pr * wavefire::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim);
    // a streamed state's cells are its host copy, which has the identity layout of a whole pool; a non-streamed
    // elastic grouped state (QsaKvGroup, page_mul > 1) stores logical page p at offset p * page_mul * page_bytes
    const bool dh = dst.kv_mode == 1, sh = src.kv_mode == 1;
    const uint64_t dst_mul = (!dh && dst.page_mul > 1 && dst.kv_group != nullptr) ? (uint64_t) dst.page_mul : 1;
    const uint64_t src_mul = (!sh && src.page_mul > 1 && src.kv_group != nullptr) ? (uint64_t) src.page_mul : 1;
    struct Arr { void* d; const void* s; uint64_t page; };
    std::vector<Arr> arrs;
    if (src.kv_hybrid) arrs = {{dst.k_q, src.k_q, code}, {dst.k_scale, src.k_scale, scale}, {dst.v_q4, src.v_q4, q4}};
    else if (src.kv_k8v5)
        arrs = {{dh ? dst.host.k_q80 : dst.k_q80, sh ? src.host.k_q80 : src.k_q80, k80},
                {dh ? dst.host.v_q51 : dst.v_q51, sh ? src.host.v_q51 : src.v_q51, q51}};
    else if (src.kv_q4)
        arrs = {{dh ? dst.host.k_q4 : dst.k_q4, sh ? src.host.k_q4 : src.k_q4, q4},
                {dh ? dst.host.v_q4 : dst.v_q4, sh ? src.host.v_q4 : src.v_q4, q4}};
    else if (src.kv_int8)
        arrs = {{dh ? dst.host.k_q : dst.k_q, sh ? src.host.k_q : src.k_q, code},
                {dh ? dst.host.v_q : dst.v_q, sh ? src.host.v_q : src.v_q, code},
                {dh ? dst.host.k_scale : dst.k_scale, sh ? src.host.k_scale : src.k_scale, scale},
                {dh ? dst.host.v_scale : dst.v_scale, sh ? src.host.v_scale : src.v_scale, scale}};
    else
        arrs = {{dh ? dst.host.k_pool : dst.k_pool, sh ? src.host.k_pool : src.k_pool, code * 2},
                {dh ? dst.host.v_pool : dst.v_pool, sh ? src.host.v_pool : src.v_pool, code * 2}};
    const int64_t p0 = cell0 / s.page_size, p1 = (cell1 + s.page_size - 1) / s.page_size;
    bool ok = true;
    for (const Arr& a : arrs) {
        const size_t dst_pitch = (size_t) (a.page * dst_mul);
        const size_t src_pitch = (size_t) (a.page * src_mul);
        uint8_t* dp = (uint8_t*) a.d + (size_t) p0 * dst_pitch;
        const uint8_t* sp = (const uint8_t*) a.s + (size_t) p0 * src_pitch;
        if (dst_mul == 1 && src_mul == 1) {
            ok = ok && copy(dp, sp, (uint64_t) (p1 - p0) * a.page);
        } else if (copy_2d) {
            ok = ok && copy_2d(dp, dst_pitch, sp, src_pitch, (size_t) a.page, (size_t) (p1 - p0));
        } else {
            for (int64_t p = 0; ok && p < p1 - p0; ++p)
                ok = copy(dp + (size_t) p * dst_pitch, sp + (size_t) p * src_pitch, a.page);
        }
    }
    // the pooled keys of the blocks the cells reach and the spare row after them, the tail, the spare, the block position
    const uint64_t row = (uint64_t) s.idx_dim * 4;
    const int64_t r0 = cell0 / s.idx_block;
    const int64_t r1 = std::min<int64_t>({cell1 / s.idx_block + 2, dst.idx_pooled_rows, src.idx_pooled_rows});
    if (r1 > r0) {
        float* dp = dst.idx_pooled + (size_t) r0 * dst.idx_pooled_stride;
        const float* sp = src.idx_pooled + (size_t) r0 * src.idx_pooled_stride;
        const size_t dpitch = (size_t) dst.idx_pooled_stride * 4, spitch = (size_t) src.idx_pooled_stride * 4;
        if (dpitch == row && spitch == row) ok = ok && copy(dp, sp, (uint64_t) (r1 - r0) * row);
        else if (copy_2d) ok = ok && copy_2d(dp, dpitch, sp, spitch, (size_t) row, (size_t) (r1 - r0));
        else
            for (int64_t r = 0; ok && r < r1 - r0; ++r)
                ok = copy((uint8_t*) dp + (size_t) r * dpitch, (const uint8_t*) sp + (size_t) r * spitch, row);
    }
    ok = ok && copy(dst.idx_tail, src.idx_tail, (uint64_t) (s.idx_block - 1) * row) &&
         copy(dst.idx_dead, src.idx_dead, row) && copy(dst.idx_block_pos, src.idx_block_pos, 4);
    if (!ok) err = "a QSA state copy could not be queued";
    return ok;
}

wavefire::kernels::QsaAttnPools qsa_attn_pools(const QsaState& st) {
    wavefire::kernels::QsaAttnPools pools;
    pools.page_table = st.page_table;
    if (st.kv_hybrid) { pools.k_q = st.k_q; pools.k_scale = st.k_scale; pools.v_q4 = st.v_q4; }
    else if (st.kv_k8v5) { pools.k_q80 = st.k_q80; pools.v_q51 = st.v_q51; }
    else if (st.kv_q4) { pools.k_q4 = st.k_q4; pools.v_q4 = st.v_q4; pools.kv_fp4 = st.kv_fp4; }
    else if (st.kv_int8) { pools.k_q = st.k_q; pools.v_q = st.v_q; pools.k_scale = st.k_scale; pools.v_scale = st.v_scale; }
    else { pools.k_pool = st.k_pool; pools.v_pool = st.v_pool; }
    return pools;
}

void qsa_kv_resolve(const QsaState& st, const ModelGeometry& g, const int32_t* ids, const int32_t* steps, int64_t n_q,
                    int64_t cap, void* stream) {
    if (st.kv_mode != 1) return;
    if (st.kv_disk != nullptr) {
        wavefire::kernels::kv_stream_resolve_disk(st.map, qsa_attn_pools(st), st.host,
                                                st.kv_disk->dev_for_layer(st.kv_disk_layer), st.kv_disk_layer, ids,
                                                steps, n_q, cap, qsa_shapes(g), stream);
        return;
    }
    wavefire::kernels::kv_stream_resolve(st.map, qsa_attn_pools(st), st.host, qsa_kv_format(st), ids, steps, n_q, cap,
                                       qsa_shapes(g), stream);
}

uint64_t qsa_buffers_bytes(const ModelGeometry& g, int64_t max_cells) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = wavefire::kernels::qsa_selection_width(wavefire::kernels::kTopkMaxCells, s);    uint64_t n = 0;    n += (uint64_t) q8k_bytes(g.n_embd);    n += (uint64_t) (g.n_embd / 32) * 34;
// block_q8_0
n += (uint64_t) g.n_embd * 2;    n += (uint64_t) g.n_head * 2 * g.head_dim * 4;    n += (uint64_t) g.n_head * g.head_dim * 4;    n += (uint64_t) g.n_head_kv * g.head_dim * 4 * 2;    n += (uint64_t) g.idx_key_dim * 4;    n += (uint64_t) g.idx_q_heads * g.idx_key_dim * 4;    n += (uint64_t) max_cells * 4;    n += (uint64_t) cap * 4;    n += (uint64_t) cap * g.n_head_kv * g.head_dim * 2 * 2;    n += (uint64_t) g.n_head * g.head_dim * 4;
// attn
n += (uint64_t) g.n_head * g.head_dim * 2;
// attn16
n += (uint64_t) g.n_head * g.head_dim * 4;
// attn32
n += (uint64_t) q8k_bytes(g.n_head * g.head_dim);
// attn_q8k
n += wavefire::kernels::qsa_decode_attn_scratch_floats(cap, s) * 4 + 16;
// attn_scratch
return align_up16(n) + 256;}
uint64_t qsa_buffers_init(const ModelGeometry& g, int64_t max_cells, void* base, QsaBuffers& b) {    const QsaShapes s = qsa_shapes(g);    const int64_t cap = wavefire::kernels::qsa_selection_width(wavefire::kernels::kTopkMaxCells, s);    Cursor c{(uint8_t*) base};    b.x_q8k = c.take_bytes(q8k_bytes(g.n_embd));    b.x_q8_0 = c.take_bytes((uint64_t) (g.n_embd / 32) * 34);    b.x_bf16 = c.take<uint16_t>((uint64_t) g.n_embd);    b.q_full = c.take<float>((uint64_t) g.n_head * 2 * g.head_dim);    b.qcur = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.kcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.vcur = c.take<float>((uint64_t) g.n_head_kv * g.head_dim);    b.idx_raw = c.take<float>((uint64_t) g.idx_key_dim);    b.q_idx = c.take<float>((uint64_t) g.idx_q_heads * g.idx_key_dim);    b.cell_scores = c.take<float>((uint64_t) max_cells);    b.ids = c.take<int32_t>((uint64_t) cap);    b.k_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.v_scratch = c.take<uint16_t>((uint64_t) cap * g.n_head_kv * g.head_dim);    b.attn = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn16 = c.take<uint16_t>((uint64_t) g.n_head * g.head_dim);    b.attn32 = c.take<float>((uint64_t) g.n_head * g.head_dim);    b.attn_q8k = c.take_bytes(q8k_bytes(g.n_head * g.head_dim));    b.attn_scratch = c.take<float>(wavefire::kernels::qsa_decode_attn_scratch_floats(cap, s));    return c.used;}
// ================================ PER-STAGE TIMING, DEBUG ONLY ================================
//
// Event pairs are recorded per (layer, stage) and read once at the end, so **NOTHING IS SYNCHRONISED DURING THE
// RUN** and the measurement does not perturb what it measures: a per-stage `cudaEventSynchronize` would serialise
// the pipeline and report the serialised time.
//
// **IT CANNOT BE USED WITH CAPTURED GRAPHS.**  An event record inside a stream capture is silently dropped, so this
// is gated on the `--no-capture` path where the layers are ordinary launches.
constexpr int STAGE_SLOTS = 20;

struct StageTimer {
    bool on = false;
    cudaEvent_t a[64][STAGE_SLOTS] = {};
    cudaEvent_t b[64][STAGE_SLOTS] = {};
    const char* names[STAGE_SLOTS] = {};
    int nslots = 0;
};

static StageTimer g_st;

bool stage_timing_enable() {
    if (g_st.on) return true;
    for (int l = 0; l < 64; ++l) {
        for (int s = 0; s < STAGE_SLOTS; ++s) {
            if (cudaEventCreate(&g_st.a[l][s]) != cudaSuccess) return false;
            if (cudaEventCreate(&g_st.b[l][s]) != cudaSuccess) return false;
        }
    }
    g_st.on = true;
    return true;
}

void stage_timing_name(int slot, const char* name) {
    if (slot >= 0 && slot < STAGE_SLOTS) {
        g_st.names[slot] = name;
        if (slot + 1 > g_st.nslots) g_st.nslots = slot + 1;
    }
}

void stage_timing_report(int64_t n_layers) {
    if (!g_st.on) return;
    cudaDeviceSynchronize();
    double tot[STAGE_SLOTS] = {};
    for (int s = 0; s < g_st.nslots; ++s) {
        for (int64_t l = 0; l < n_layers && l < 64; ++l) {
            float ms = 0.0f;
            if (cudaEventElapsedTime(&ms, g_st.a[l][s], g_st.b[l][s]) == cudaSuccess) tot[s] += (double) ms;
        }
    }
    double sum = 0;
    for (int s = 0; s < g_st.nslots; ++s) sum += tot[s];
    wavefire::log::raw("\nper-stage GPU time, summed over %lld layers (one token):\n", (long long) n_layers);
    for (int s = 0; s < g_st.nslots; ++s) {
        wavefire::log::raw("  %-22s %8.3f ms/token   %6.3f ms/layer   %5.1f%%\n",
                     g_st.names[s] ? g_st.names[s] : "(unnamed)", tot[s], tot[s] / (double) n_layers,
                     sum > 0 ? 100.0 * tot[s] / sum : 0.0);
    }
    wavefire::log::raw("  %-22s %8.3f ms/token\n", "sum of stages", sum);
    // ---- THE PER-LAYER SPLIT, because the attention block is 55% of the token and the engine mixes two
    // entirely different attention implementations: GDN on 36 layers and QSA on the twelve where
    // `full_attention_interval` divides the index.  A single total cannot say which one is expensive, and the
    // two have nothing in common to optimise.
    wavefire::log::raw("\nper-layer, the attention block (ms).  A `*` marks a QSA layer:\n");
    double gdn = 0, qsa = 0;
    int ng = 0, nq = 0;
    for (int64_t l = 0; l < n_layers && l < 64; ++l) {
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, g_st.a[l][1], g_st.b[l][1]) != cudaSuccess) continue;
        const bool is_qsa = (l % 4) == 3;
        if (is_qsa) { qsa += ms; ++nq; } else { gdn += ms; ++ng; }
        wavefire::log::raw("  %s%2lld %7.3f%s", is_qsa ? "*" : " ", (long long) l, (double) ms,
                     ((l + 1) % 8 == 0) ? "\n" : "");
    }
    wavefire::log::raw("\n  GDN: %d layers, %.3f ms total, %.4f ms/layer\n", ng, gdn, ng ? gdn / ng : 0.0);
    wavefire::log::raw("  QSA: %d layers, %.3f ms total, %.4f ms/layer\n", nq, qsa, nq ? qsa / nq : 0.0);
}

// ================================ THE DOORBELL ================================
namespace {}
// namespace
uint64_t doorbell_init(const ModelGeometry& g, int64_t k, Doorbell& db) {    db.n_embd = g.n_embd;    db.k = k;    uint64_t bytes = 0;
// ONE region per field, each MAPPED PINNED, so the device and the host have different pointers to the same
// bytes and no copy is needed to publish them.
auto alloc = [&](size_t n, void** h, void** d, const char* what) {        if (cudaHostAlloc(h, n, cudaHostAllocMapped) != cudaSuccess) {            wavefire::log::error("wavefire", "doorbell_init: cudaHostAlloc(%s) failed", what);            return false;        }        if (cudaHostGetDevicePointer(d, *h, 0) != cudaSuccess) {            wavefire::log::error("wavefire", "doorbell_init: cudaHostGetDevicePointer(%s) failed", what);            return false;        }        std::memset(*h, 0, n);        bytes += n;        return true;    };    if (!alloc((size_t) g.n_embd * 4, (void**) &db.h_x_f, (void**) &db.d_x_f, "x_f")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_ids, (void**) &db.d_ids, "ids")) return 0;    if (!alloc((size_t) k * 4, (void**) &db.h_weights, (void**) &db.d_weights, "weights")) return 0;    if (!alloc(4, (void**) &db.h_seq, (void**) &db.d_seq, "seq")) return 0;    if (!alloc(4, (void**) &db.h_flag, (void**) &db.d_flag, "flag")) return 0;    return bytes;}
void doorbell_free(Doorbell& db) {    if (db.h_x_f) cudaFreeHost(db.h_x_f);    if (db.h_ids) cudaFreeHost(db.h_ids);    if (db.h_weights) cudaFreeHost(db.h_weights);    if (db.h_seq) cudaFreeHost(db.h_seq);    if (db.h_flag) cudaFreeHost(db.h_flag);    db = Doorbell{};}
void doorbell_reset(const Doorbell& db) {
    if (db.h_seq) *db.h_seq = 0;
    if (db.h_flag) *(volatile uint32_t*) db.h_flag = 0;
}
// ================================ THE TWO ENDS OF A TOKEN ================================
bool embed_row(const WeightTable& tables, const ModelGeometry& g, int64_t token, float* out_dev,
               void* stream, std::string& err) {
    if (const NativeEmbed* ne = native_embed()) {   // the GGUF-form table (IQ model files)
        if (token < 0 || out_dev == nullptr) { err = "embed_row: invalid token or output"; return false; }
        ne->gather_one(token, out_dev, stream);
        return true;
    }
    const WeightRef* w = tables.find(EMBEDDING_NAME);
    if (w == nullptr) { err = "token_embd.weight is missing"; return false; }
    if (w->code_bits != 2 && w->code_bits != 4 && w->code_bits != 8) {
        err = "embed_row: token_embd.weight is not an S2/S4/S8 tensor";
        return false;
    }
    if (w->codebook_iq4nl) {
        err = "embed_row: an IQ4NL embedding is not supported";
        return false;
    }
    if (w->data == nullptr || out_dev == nullptr || w->ne0 <= 0 || w->ne1 <= 0 ||
        w->ne0 != g.n_embd || w->group_elems <= 0 ||
        w->ne0 % w->group_elems != 0 || w->ne0 % (8 / w->code_bits) != 0) {
        err = "embed_row: invalid embedding pointers, dimensions or group size";
        return false;
    }
    if (token < 0 || token >= w->ne1) {
        err = "embed_row: token " + std::to_string(token) + " is outside 0.." + std::to_string(w->ne1 - 1);
        return false;
    }

    const uint64_t row_codes = (uint64_t) (w->ne0 / (8 / w->code_bits));
    const uint64_t row_groups = (uint64_t) (w->ne0 / w->group_elems);
    const uint64_t rows = (uint64_t) w->ne1;
    // Division-based checks avoid overflow in rows * row_bytes and reject partial
    // code/group rows before any device pointer arithmetic.
    if (w->codes_bytes > w->bytes || w->scales_bytes > w->bytes - w->codes_bytes ||
        w->offset_bytes != w->bytes - w->codes_bytes - w->scales_bytes ||
        w->codes_bytes % row_codes != 0 || w->codes_bytes / row_codes != rows ||
        w->codes_bytes % alignof(float) != 0 || w->scales_bytes % sizeof(float) != 0 ||
        (w->scales_bytes / sizeof(float)) % row_groups != 0 ||
        (w->scales_bytes / sizeof(float)) / row_groups != rows ||
        w->has_offset != (w->offset_bytes != 0) ||
        (w->has_offset && w->offset_bytes != w->scales_bytes)) {
        err = "embed_row: embedding planes do not match the loaded tensor shape";
        return false;
    }

    const auto* codes = static_cast<const uint8_t*>(w->data);
    const auto* scales = reinterpret_cast<const float*>(codes + w->codes_bytes);
    const auto* offsets = w->has_offset ? reinterpret_cast<const float*>(codes + w->codes_bytes + w->scales_bytes)
                                       : nullptr;
    const uint64_t group_offset = (uint64_t) token * row_groups;
    wavefire::kernels::embedding_gather(codes + (uint64_t) token * row_codes, scales + group_offset,
                                       offsets ? offsets + group_offset : nullptr, w->ne0,
                                       w->code_bits, w->code_bias, w->group_elems, out_dev, stream);
    return true;
}
bool lm_head_mix(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
                 void* stream, std::string& err) {
    const WeightRef* wn = tables.find("output_hc_norm.weight");
    const WeightRef* wd = tables.find("output_hc_down.weight");
    const WeightRef* wu = tables.find("output_hc_up.weight");
    if (!wn || !wd || !wu) {
        err = "lm_head: an output_hc_* weight is missing";
        return false;
    }
    // (the 2048-wide shape's down and up matrices are FP8 rows, gr_read reads them through hc_fp8)
    const auto mix_form = [](const WeightRef* w) { return w->kind == WeightKind::Bf16InF32 || w->fp8_scales != nullptr; };
    if (wn->kind != WeightKind::F32 || !mix_form(wd) || !mix_form(wu)) {
        err = "lm_head: the output_hc_* weights have the wrong engine forms";
        return false;
    }
    const wavefire::kernels::GrShapes gs{g.n_embd, g.hc, g.hc_lr};
    wavefire::kernels::gr_read(bb.R, (const float*) wn->data, (const uint16_t*) wd->data,
                            (const uint16_t*) wu->data, nullptr, RMS_EPS, gs, bb.gr,
                            bb.mixed, bb.inject, stream);
    return true;
}

bool lm_head(const WeightTable& tables, const ModelGeometry& g, const BlockBuffers& bb,
             float* logits, void* stream, std::string& err) {
    const WeightRef* wo = tables.find("output.weight");
    if (!wo) { err = "output.weight is missing"; return false; }
    wavefire::kernels::SForm form;
    Planes planes;
    if (!sform_of(*wo, form, "output.weight", err) ||
        !plane_ptrs(*wo, "output.weight", planes, err)) return false;
    if (g.n_embd % Q8K_ELEMS_PER_BLOCK != 0) {
        err = "lm_head: n_embd is not a multiple of 256";
        return false;
    }
    if (!lm_head_mix(tables, g, bb, stream, err)) return false;
    wavefire::kernels::quantize_q8_K(bb.mixed, bb.head_q8k, g.n_embd, stream);
    return gemv_quantized(*wo, planes, form, bb.head_q8k, bb.head_q8k, logits,
                          g.n_embd, wo->ne1, "output.weight", stream, err);
}
// ================================ ONE WHOLE BLOCK ================================
uint64_t block_buffers_bytes(const ModelGeometry& g) {    const wavefire::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    uint64_t n = 0;    n += (uint64_t) g.hc * g.n_embd * 4;
// R
n += (uint64_t) g.n_embd * 4;
// mixed
n += (uint64_t) g.n_embd * 4;
// block_out
n += (uint64_t) g.hc * 4;
// inject
n += (uint64_t) g.hc * 4 * 2 + 32;
// inject2, gr_rs
n += q8k_bytes(g.n_embd);
// head_q8k
n += wavefire::kernels::gr_workspace_bytes(s);    return align_up16(n) + 256;}
uint64_t block_buffers_init(const ModelGeometry& g, void* base, BlockBuffers& b) {    const wavefire::kernels::GrShapes s{g.n_embd, g.hc, g.hc_lr};    Cursor c{(uint8_t*) base};    b.R = c.take<float>((uint64_t) g.hc * g.n_embd);    b.mixed = c.take<float>((uint64_t) g.n_embd);    b.block_out = c.take<float>((uint64_t) g.n_embd);    b.inject = c.take<float>((uint64_t) g.hc);    b.inject2 = c.take<float>((uint64_t) g.hc);    b.gr_rs = c.take<float>((uint64_t) g.hc);    b.head_q8k = c.take_bytes(q8k_bytes(g.n_embd));    uint8_t* grw = c.take_bytes(wavefire::kernels::gr_workspace_bytes(s));    wavefire::kernels::gr_workspace_init(s, grw, b.gr);    return c.used;}

uint64_t ple_run_scratch_bytes() {
    // Internal workspace followed by a disjoint normalized export used for the next history row.
    return wavefire::kernels::ple_block_scratch_bytes() + wavefire::kernels::ple_hc_dim() * sizeof(float);
}

}  // namespace wavefire::core
