// src/kernels/cuda/window_gemm_g11.cu - the decode window's NVFP4 products for RDNA 3 (gfx11), at most 16 rows of
// activations a launch.  Only dense models use the window product; Qwen4 and Mistral have their own.
//
// A block is kWaves waves: SL slices of K for each of kWaves / SL parts of 16 kTiles matrix rows (SwiGLU: gate parts, then the same rows' up
// parts).  A wave reads the packed weights straight from VRAM into registers, always whole 128-byte lines (256 codes a row):
// with 32 bytes a row and step the lines open at once were twice the L2 and came from VRAM again (570 GB/s).  It turns the
// E2M1 codes to BF16 with byte permutes (no table) and multiplies with the matrix units: A = activations (row = lane & 15),
// B = weights (column = lane & 15), so a lane keeps its own matrix row's sums and applies the group's scale to a 16-value
// dot with one fused step a sum.  The slices' sums meet in shared memory in slice order.  The slices depend on the shapes
// alone: a row's bits are the same at any width.
#include "window_gemm_kernels.hpp"

#include "basalt/gpu/runtime.hpp"
#include "basalt/gpu/hip_mma.cuh"
#include "basalt/gpu/gfx11_wmma.hpp"

#include <algorithm>
#include <type_traits>

namespace basalt::kernels::wgemm::detail {

namespace {

constexpr int kCols = 16;

struct G11Args {
    const uint8_t* w[kMaxMatrices];
    const uint8_t* sp[kMaxMatrices];
    int64_t rows[kMaxMatrices];
    const float* scale[kMaxMatrices];
    float* y[kMaxMatrices];
    uint16_t* y16[kMaxMatrices];
    int64_t ld_y[kMaxMatrices];
    int tile0[kMaxMatrices + 1];
    int n;
    int64_t K;
    int T, epi;
    const uint16_t* act;
    uint16_t* act_out;
};


template <bool GLU, int SL, int kTiles, int kWaves>
__global__ void __launch_bounds__(kWaves * 32) wgemm_g11_kernel(const G11Args a) {
}

}  // namespace

bool nvfp4_g11(const Call& c, const void* act, int T, void* stream) {
    const bool glu = c.epi == Epilogue::SwiGLU;
    if (c.fmt != Format::Nvfp4 || c.K % 64 != 0 || c.K < 2048 || !basalt::gpu::has_gfx11_wmma()) return false;
    // slices, tiles a wave, waves a block: few long jobs for large matrices, short ones where the last blocks would run on an
    // empty card (Glimmer's down: 208 blocks on 192 places took two rounds)
    int64_t rows = 0;
    for (int i = 0; i < c.n; ++i) rows += c.m[i].rows;
    const int sl = glu ? 4 : rows >= 24576 ? 2 : rows >= 8192 ? 4 : 8, ti = glu || sl == 2 ? 2 : 1, wv = sl == 4 && !glu ? 4 : 8;
    const int out = wv / sl / (glu ? 2 : 1) * 16 * ti;   // output rows a block
    for (int t0 = 0; t0 < T; t0 += kCols) {
        G11Args a{};
        for (int i = 0; i < c.n; ++i) {
            a.w[i] = c.m[i].w;
            a.sp[i] = c.m[i].scales ? c.m[i].scales : c.m[i].w + c.m[i].rows * (c.K / 2);
            a.rows[i] = c.m[i].rows;
            a.scale[i] = c.m[i].scale;
            a.y[i] = c.m[i].y ? c.m[i].y + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.y16[i] = c.m[i].y16 ? c.m[i].y16 + (int64_t) t0 * c.m[i].ld_y : nullptr;
            a.ld_y[i] = c.m[i].ld_y;
            a.tile0[i + 1] = a.tile0[i] + (int) ((c.m[i].rows + out - 1) / out);
        }
        a.n = c.n;
        a.K = c.K;
        a.T = std::min(kCols, T - t0);
        a.epi = (int) c.epi;
        a.act = (const uint16_t*) act + (int64_t) t0 * c.K;
        a.act_out = c.act_out ? (uint16_t*) c.act_out + (int64_t) t0 * c.m[0].rows : nullptr;
        const unsigned grid = glu ? (unsigned) a.tile0[1] : (unsigned) a.tile0[c.n];
        const auto go = [&](auto g, auto s, auto t, auto w) {
            constexpr int W = decltype(w)::value;
            launch_pdl(wgemm_g11_kernel<decltype(g)::value, decltype(s)::value, decltype(t)::value, W>, dim3(grid), dim3(W * 32), 0,
                       (cudaStream_t) stream, a);
        };
        const std::integral_constant<int, 1> c1; const std::integral_constant<int, 2> c2; const std::integral_constant<int, 4> c4; const std::integral_constant<int, 8> c8;
        if (glu) go(std::true_type{}, c4, c2, c8);
        else if (sl == 2) go(std::false_type{}, c2, c2, c8);
        else if (sl == 4) go(std::false_type{}, c4, c1, c4);
        else go(std::false_type{}, c8, c1, c8);
    }
    return true;
}

}  // namespace basalt::kernels::wgemm::detail
