// tests/kernels/fp4_dst_ids_test.cpp - regression test for wavefire::prefill::fp4::run dst_ids row scatter
// across both swiglu=true and swiglu=false paths, small-M and WMMA-tile row counts, and representative (N, K) shapes.
#include "wavefire/ggml/ggml.h"
#include "wavefire/gpu/runtime.hpp"
#include "wavefire/prefill/moe_fp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fp4 = wavefire::prefill::fp4;

constexpr float kSentinel = 1337.25f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t bytes) { ck(cudaMalloc(&p, std::max<size_t>(bytes, 16)), "cudaMalloc"); }
    ~Dev() { (void) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return static_cast<T*>(p); }
};

template <typename T> void upload(const Dev& d, const std::vector<T>& v) {
    if (!v.empty()) {
        ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    }
}

template <typename T> std::vector<T> download(const Dev& d, size_t count) {
    std::vector<T> out(count);
    if (count > 0) {
        ck(cudaMemcpy(out.data(), d.p, count * sizeof(T), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    }
    return out;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

void run_case(int M, int N, int K, bool swiglu, std::mt19937& rng) {
    constexpr int kExperts = 2;
    const int64_t w_rows = swiglu ? (int64_t) 2 * N : (int64_t) N;
    const size_t row_bytes = (size_t) (K / 64) * 36;
    const size_t tail_off = (size_t) w_rows * row_bytes;
    const size_t stride = align_up(tail_off + 16, 256);

    // Pack kExperts synthetic NVFP4 weight blobs + tails.
    const auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    std::vector<uint8_t> blobs((size_t) kExperts * stride, 0);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ts(0.01f, 0.05f);
    std::vector<float> row_f(K);
    for (int e = 0; e < kExperts; ++e) {
        uint8_t* b = blobs.data() + (size_t) e * stride;
        for (int64_t r = 0; r < w_rows; ++r) {
            for (int c = 0; c < K; ++c) row_f[c] = nd(rng);
            tr->from_float_ref(row_f.data(), b + (size_t) r * row_bytes, K);
        }
        const float tail[4] = {ts(rng), ts(rng), ts(rng), 0.0f};
        std::memcpy(b + tail_off, tail, sizeof(tail));
    }

    // Split M rows across kExperts experts.
    std::vector<int32_t> bounds_h = {0, (M + 1) / 2, M};
    const int64_t max_rows = std::max(bounds_h[1] - bounds_h[0], bounds_h[2] - bounds_h[1]);
    const int64_t blocks = fp4::max_blocks(M, kExperts);

    // Input activations: M rows of K floats.
    std::vector<float> x_h((size_t) M * K);
    for (float& v : x_h) v = nd(rng);

    // Token indices for swiglu=true (permuted token lookup).
    std::vector<int32_t> ids_h(M);
    std::iota(ids_h.begin(), ids_h.end(), 0);
    std::shuffle(ids_h.begin(), ids_h.end(), rng);

    // Permuted dst_ids into a larger output buffer [total_dst_rows, N] with untouched sentinel rows.
    const int total_dst_rows = 2 * M + 17;
    std::vector<int32_t> perm_pool(total_dst_rows);
    std::iota(perm_pool.begin(), perm_pool.end(), 0);
    std::shuffle(perm_pool.begin(), perm_pool.end(), rng);
    std::vector<int32_t> dst_ids_h(perm_pool.begin(), perm_pool.begin() + M);

    std::vector<uint8_t> is_target(total_dst_rows, 0);
    for (int32_t d : dst_ids_h) is_target[d] = 1;

    Dev d_blobs(blobs.size());
    Dev d_bounds(bounds_h.size() * sizeof(int32_t));
    Dev d_tile_off((kExperts + 1) * sizeof(int32_t));
    Dev d_blk_off((kExperts + 1) * sizeof(int32_t));
    Dev d_x(x_h.size() * sizeof(float));
    Dev d_ids(ids_h.size() * sizeof(int32_t));
    Dev d_dst_ids(dst_ids_h.size() * sizeof(int32_t));

    upload(d_blobs, blobs);
    upload(d_bounds, bounds_h);
    upload(d_x, x_h);
    upload(d_ids, ids_h);
    upload(d_dst_ids, dst_ids_h);

    const size_t a4_sz = swiglu ? fp4::token_bytes(M, K) : fp4::a4_bytes(M, K, kExperts);
    const size_t gs_cnt = swiglu ? (size_t) M : fp4::scale_count(M, kExperts);
    Dev d_a4(a4_sz);
    Dev d_gs(gs_cnt * sizeof(float));

    fp4::plan_blocks(d_bounds.as<int32_t>(), kExperts, d_tile_off.as<int32_t>(), d_blk_off.as<int32_t>(), nullptr);
    if (swiglu) {
        fp4::quantize_tokens(d_x.as<float>(), M, K, K, d_a4.p, d_gs.as<float>(), nullptr);
    } else {
        fp4::quantize(d_x.as<float>(), nullptr, d_bounds.as<int32_t>(), d_tile_off.as<int32_t>(), kExperts,
                      d_a4.p, d_gs.as<float>(), K, K, max_rows, nullptr);
    }

    // 1. Baseline: dst_ids = nullptr into [M, N].
    std::vector<float> base_init((size_t) M * N, kSentinel);
    Dev d_base(base_init.size() * sizeof(float));
    upload(d_base, base_init);

    fp4::Product p{};
    p.n = kExperts;
    p.base = d_blobs.as<uint8_t>();
    p.stride = stride;
    p.w_off = 0;
    p.w_rows = w_rows;
    p.w_cols = K;
    p.a4 = d_a4.p;
    p.gs = d_gs.as<float>();
    p.bounds = d_bounds.as<int32_t>();
    p.tile_off = d_tile_off.as<int32_t>();
    p.blk_off = d_blk_off.as<int32_t>();
    p.blocks = blocks;
    p.max_rows = max_rows;
    p.ld_dst = N;
    p.swiglu = swiglu;
    p.ids = swiglu ? d_ids.as<int32_t>() : nullptr;
    p.tokens = swiglu ? M : 0;
    p.tail_off = tail_off;
    p.dst = d_base.as<float>();
    p.dst_ids = nullptr;

    fp4::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "baseline run");
    const std::vector<float> baseline = download<float>(d_base, (size_t) M * N);

    // 2. Scattered: dst_ids != nullptr into [total_dst_rows, N] initialized with kSentinel.
    std::vector<float> scat_init((size_t) total_dst_rows * N, kSentinel);
    Dev d_scat(scat_init.size() * sizeof(float));
    upload(d_scat, scat_init);

    p.dst = d_scat.as<float>();
    p.dst_ids = d_dst_ids.as<int32_t>();

    fp4::run(p, nullptr);
    ck(cudaDeviceSynchronize(), "scattered run");
    const std::vector<float> scattered = download<float>(d_scat, (size_t) total_dst_rows * N);

    // Verify scattered rows match baseline bitwise and are finite.
    for (int r = 0; r < M; ++r) {
        const int32_t dr = dst_ids_h[r];
        for (int c = 0; c < N; ++c) {
            const float b_val = baseline[(size_t) r * N + c];
            const float s_val = scattered[(size_t) dr * N + c];
            if (!std::isfinite(b_val) || !same_bits(b_val, s_val)) {
                std::fprintf(stderr,
                             "FAIL (M=%d N=%d K=%d swiglu=%d) row %d -> dst %d col %d: base=%g scat=%g\n",
                             M, N, K, (int) swiglu, r, dr, c, b_val, s_val);
                throw std::runtime_error("scattered row mismatch");
            }
        }
    }

    // Verify untouched sentinel rows were not overwritten.
    for (int d = 0; d < total_dst_rows; ++d) {
        if (is_target[d]) continue;
        for (int c = 0; c < N; ++c) {
            const float s_val = scattered[(size_t) d * N + c];
            if (!same_bits(s_val, kSentinel)) {
                std::fprintf(stderr,
                             "FAIL (M=%d N=%d K=%d swiglu=%d) sentinel row %d col %d overwritten: got=%g\n",
                             M, N, K, (int) swiglu, d, c, s_val);
                throw std::runtime_error("sentinel row overwritten");
            }
        }
    }
}

}  // namespace

int main() try {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::puts("no GPU device: skipped");
        return 77;
    }

    std::mt19937 rng(42);
    const int Ms[] = {1, 17, 64, 130};
    const int shapes[][2] = {{256, 256}, {512, 512}};
    for (const auto& nk : shapes) {
        for (int M : Ms) {
            run_case(M, nk[0], nk[1], false, rng);
            run_case(M, nk[0], nk[1], true, rng);
        }
    }
    std::puts("fp4_dst_ids_test passed");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "fp4_dst_ids_test failed: %s\n", e.what());
    return 1;
}
