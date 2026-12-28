// src/models/museglimmer/kernels/attn_g11.cu - the decode attention of one conversation's window on the matrix
// units.  attn_mma.cu reads a tree window's keys once a row (16 rows: 16 times, 6 ms a global layer at 125,000 keys); here
// kRG rows share a block's keys, a tree's rows too: the keys before the window are every row's own, and the window's cells are
// loaded once, each row picking its ancestors' among them.
//
// A row's keys are cut into slices on a fixed grid of positions whose step follows from the row's own position, a slice into
// tiles of 16; the slices' unnormalized outputs are merged in their order.  So a row's bits depend on nothing beside it, and
// a tree's row has the bits of a window over its own path.  A = keys (row = lane & 15) x B = the 16 query heads of a key/value
// head (column = lane & 15), then A = the values' dims x B = the probabilities.  Queries, keys, values and probabilities are
// fp16 as in the prompt attention, sums and softmax fp32.
#include "attn_split.cuh"
#include "kv_fp4.cuh"
#include "basalt/gpu/gfx11_wmma.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace basalt::models::museglimmer {

namespace {

namespace bk = basalt::kernels;

constexpr int HD = kHeadDim, KS = HD / 16, G = 16;   // query heads a key/value head
constexpr int kKLd = HD + 8, kVLd = 32 + 8;          // halves a key's row and a value dim's 32 keys take in shared memory

struct G11 {
    const float* q;
    const int32_t* pos;
    const float* gate;
    int64_t ld_gate;
    SegKv kv;
    float* out;
    uint16_t* act;
    const int32_t* tree;
    int rows, n_kv, window, lb, n;   // lb: log2 of the shortest slice, n: slices a row has at most
};

// log2 of the keys a slice of a row at `pos` holds: at most 64 slices
__device__ __forceinline__ int slice_log(const G11& a, int pos) {
    return a.window > 0 ? a.lb : max(a.lb, 32 - __clz(pos) - 6);
}
// slice place `c` of the row: its first and last key, or an empty range.  A window's slices go round the places.
__device__ __forceinline__ void slice_of(const G11& a, int pos, int c, int& lo, int& hi) {
    const int lg = slice_log(a, pos), first = a.window > 0 && pos - a.window + 1 > 0 ? pos - a.window + 1 : 0;
    const int s0 = first >> lg, s = a.window > 0 ? s0 + (c - s0 % a.n + a.n) % a.n : c;
    lo = max(first, s << lg), hi = (int) min((int64_t) pos, (((int64_t) s + 1) << lg) - 1);
}


// grid (rows / kRG, key/value heads, slices): a wave a row
template <int KF, int kRG>
__global__ void __launch_bounds__(kRG * 32) attn_g11_kernel(const G11 a) {
}

// grid (rows * heads): a row's slices merged in the order of their keys, times sigmoid(gate), as the next product's bf16 rows
template <int N>
__global__ void __launch_bounds__(HD) attn_g11_merge_kernel(const G11 a) {
}

}  // namespace

bool attn_g11(const Attn& d, int rows, cudaStream_t st) {
    static const char* off = std::getenv("BASALT_GLIMMER_ATTN");
    if (d.kv.at.n > 0 || d.stq_suh || d.sh.hd != HD || d.sh.n_head != d.sh.n_kv * G || (off && off[0] == '0') || !basalt::gpu::has_gfx11_wmma())
        return false;
    G11 a;
    a.q = d.q, a.pos = d.pos, a.gate = d.gate, a.ld_gate = d.ld_gate, a.kv = d.kv.c[0], a.out = d.scratch;
    a.act = static_cast<uint16_t*>(d.act), a.tree = d.tree, a.rows = rows, a.n_kv = d.sh.n_kv, a.window = d.sh.window;
    if (!a.kv.cs) a.kv.cs = kv_cell_bytes(d.kv_type, a.n_kv, HD);
    if (!a.kv.vcs) a.kv.vcs = kv_cell_bytes(d.kv_type, a.n_kv, HD);
    a.lb = 7;
    a.n = a.window > 0 ? (a.window >> a.lb) + 2 : (int) std::min<int64_t>(64, ((d.max_keys - 1) >> a.lb) + 1);
    if (a.n > kMaxChunks) return false;
    const auto go = [&](auto rg) {
        constexpr int RG = decltype(rg)::value;
        const auto kernel = d.kv_type == KvType::F16  ? attn_g11_kernel<(int) KvType::F16, RG>
                            : d.kv_type == KvType::N4 ? attn_g11_kernel<(int) KvType::N4, RG>
                            : d.kv_type == KvType::I8 ? attn_g11_kernel<(int) KvType::I8, RG>
                                                      : attn_g11_kernel<(int) KvType::F8, RG>;
        bk::launch_pdl(kernel, dim3((unsigned) (rows + RG - 1) / RG, (unsigned) a.n_kv, (unsigned) a.n), dim3(RG * 32), 0, st, a);
    };
    // more rows a block read the keys fewer times, fewer fill the card with short ones (16 rows: 741 against 969 us at 125,000
    // keys, 54 against 36 at 2,048)
    if (a.window == 0 && d.max_keys > 8192 && rows > 4) go(std::integral_constant<int, 8>{});
    else go(std::integral_constant<int, 4>{});
    const auto merge = a.n <= 10 ? attn_g11_merge_kernel<10> : a.n <= 18 ? attn_g11_merge_kernel<18> : a.n <= 32 ? attn_g11_merge_kernel<32> : attn_g11_merge_kernel<64>;
    bk::launch_pdl(merge, dim3((unsigned) (rows * d.sh.n_head)), dim3(HD), 0, st, a);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(std::string("museglimmer attn_g11: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace basalt::models::museglimmer
