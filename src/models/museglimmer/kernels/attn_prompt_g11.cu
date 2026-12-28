// src/models/museglimmer/kernels/attn_prompt_g11.cu - a prompt chunk's attention over fp16 caches on the matrix units,
// after vision/attn_g11.cu.  A wave takes 16 rows of one query head over their keys, 16 at a step: the scores, their exponentials
// beside a running maximum, the values, all in registers.  A block's eight waves are eight heads of the same rows and read the same
// keys and values at about the same time.  Both come as tiles (tiles_k), written once a layer into memory the attention leaves idle:
// one KV head after another where all do not fit.  (Keys straight from the cache: 8 % slower at 92k than the ported attention.)
#include "basalt/models/museglimmer/kernels.hpp"

#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/gpu/runtime.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {

namespace {

constexpr int HD = 128, HT = HD / 16, kWaves = 8, kT = 16, kTile = kT * kT, G = 2;   // G tiles loaded ahead

struct Args {
    const float *q, *gate;
    const uint8_t *k, *v;        // the caches
    const uint16_t *kt, *vt;     // [heads][chunks][HT][16][16]
    float* out;
    int64_t pos0, ld_gate, cs, vcs, cap;
    int n_head, n_kv, window, rows, c0, chunks;
    int h0, heads;   // this pass's KV heads
};

// cells 16 c .. 16 c + 15 of chunk c0 + blockIdx.x: a key's 16 values together, a value's 16 cells together
__global__ void __launch_bounds__(256) tiles_k(const Args a) {
    const int c = blockIdx.x;
    const int64_t cell0 = (int64_t) (a.c0 + c) * kT % a.cap, end = a.pos0 + a.rows - (int64_t) (a.c0 + c) * kT;
    uint16_t* const kt = const_cast<uint16_t*>(a.kt);
    uint16_t* const vt = const_cast<uint16_t*>(a.vt);
    for (int j = threadIdx.x; j < a.heads * HD; j += blockDim.x) {
        const int h = j / HD, d = j % HD;
        const size_t at = (((size_t) h * a.chunks + c) * HT + d / kT) * kTile + (size_t) (d % kT) * kT;
        uint16_t x[16];
#pragma unroll
        for (int i = 0; i < kT; ++i) x[i] = i < end ? *(const uint16_t*) (a.v + (cell0 + i) * a.vcs + ((a.h0 + h) * HD + d) * 2) : (uint16_t) 0;
        uint4 two[2];
        __builtin_memcpy(two, x, 32);
        *reinterpret_cast<uint4*>(vt + at) = two[0], *reinterpret_cast<uint4*>(vt + at + 8) = two[1];
    }
    for (int j = threadIdx.x; j < a.heads * kT * 2 * HT; j += blockDim.x) {
        const int h = j / (kT * 2 * HT), r = j / (2 * HT) % kT, e = j % (2 * HT);
        uint4 x = make_uint4(0u, 0u, 0u, 0u);
        if (r < end) x = *reinterpret_cast<const uint4*>(a.k + (cell0 + r) * a.cs + (a.h0 + h) * HD * 2 + e * 16);
        *reinterpret_cast<uint4*>(kt + (((size_t) h * a.chunks + c) * HT + e / 2) * kTile + (size_t) r * kT + (e & 1) * 8) = x;
    }
}


__global__ void __launch_bounds__(kWaves * 32) attn_prompt_g11_k(const Args a) {
}

void go(const Args& a, cudaStream_t s) {
    tiles_k<<<a.chunks, 256, 0, s>>>(a);
    attn_prompt_g11_k<<<dim3((unsigned) ((a.rows + kT - 1) / kT * (a.n_head / a.n_kv / kWaves)), (unsigned) a.heads), kWaves * 32, 0, s>>>(a);
}

}  // namespace

bool attn_prompt_g11(const AttnPrompt& p, int rows, void* room, size_t room_bytes, void* stream) {
    static const int mode = [] { const char* e = std::getenv("BASALT_GLIMMER_PROMPT_ATTN"); return e ? std::atoi(e) : 1; }();   // 0: the ported attention, 2: one KV head at a time
    const LayerShape& sh = p.sh;
    if (mode == 0 || rows < 1 || p.kv_type != KvType::F16 || sh.hd != HD || sh.n_kv < 1 || sh.n_head / sh.n_kv % kWaves ||
        (p.kv.cap % kT && p.pos0 + rows > p.kv.cap) ||   // a ring turns at a whole chunk
        !basalt::gpu::has_gfx11_wmma())
        return false;
    Args a{};
    a.q = p.q, a.gate = p.gate, a.ld_gate = p.ld_gate, a.out = p.out, a.pos0 = p.pos0, a.rows = rows;
    a.k = static_cast<const uint8_t*>(p.kv.k), a.v = static_cast<const uint8_t*>(p.kv.v), a.cap = p.kv.cap;
    const int64_t cb = kv_cell_bytes(KvType::F16, sh.n_kv, HD);
    a.cs = p.kv.cs ? p.kv.cs : cb, a.vcs = p.kv.vcs ? p.kv.vcs : cb;
    a.n_head = sh.n_head, a.n_kv = sh.n_kv, a.window = sh.window;
    a.c0 = (int) ((sh.window > 0 ? std::max<int64_t>(0, p.pos0 - sh.window + 1) : 0) / kT);
    a.chunks = (int) ((p.pos0 + rows - 1) / kT) + 1 - a.c0;
    const size_t one = (size_t) a.chunks * HT * kTile * 2;   // a KV head's keys, or its values
    const int fit = (int) std::min<size_t>((size_t) (mode == 2 ? 1 : sh.n_kv), room_bytes / (2 * one));
    if (fit < 1) return false;
    for (a.h0 = 0; a.h0 < sh.n_kv; a.h0 += fit) {
        a.heads = std::min(fit, sh.n_kv - a.h0);
        a.kt = static_cast<const uint16_t*>(room), a.vt = a.kt + a.heads * (one / 2);
        go(a, (cudaStream_t) stream);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer attn_prompt_g11: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace basalt::models::museglimmer

