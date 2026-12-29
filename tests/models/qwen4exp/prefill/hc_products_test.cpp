// tests/models/qwen4exp/prefill/hc_products_test.cpp - the hyper-connections' int8 products of a prompt chunk (hc_down_q, hc_up_mix_q)
// against the general path they stand in for (i8::gemm, gr_silu_q and gr_up_mix_q in gr_up_mix_q): the bottleneck's codes and scales
// and the mixed rows in FP32, BF16 and FP16, bitwise, and nothing past the last token. --bench: both paths' time. Exit 77 without a GPU.
#include "wavefire/models/qwen4exp/prefill/kernels.hpp"
#include "wavefire/models/qwen4exp/shape.hpp"
#include "wavefire/prefill/i8_gemm.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace P = wavefire::prefill;
constexpr int64_t N = 2048, D = 4 * N, LR = 256;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "hc_products_test: %s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}
template <typename T> T* make(size_t n, int fill = 0xA5) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, fill, n * sizeof(T)), "memset");
    return p;
}
template <typename T> T* up(const std::vector<T>& v) {
    T* p = make<T>(v.size());
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <typename T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    wavefire::models::qwen4exp::active_shape_index_ref() = wavefire::models::qwen4exp::kA3bShape;
    if (!P::hc_products_fit()) return std::printf("FAIL: the shape does not fit\n"), 1;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const int64_t TM = bench ? (argc > 2 ? std::atoll(argv[2]) : 16669) : 5000;
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto bytes = [&](int64_t n) { std::vector<int8_t> v((size_t) n); uint32_t x = rng(); for (auto& b : v) x = x * 1664525u + 1013904223u, b = (int8_t) (std::max(1u, x >> 24) - 128); return v; };
    const auto floats = [&](int64_t n, float s, float m) { std::vector<float> v((size_t) n); for (auto& f : v) f = m + s * nd(rng); return v; };
    std::vector<uint16_t> r((size_t) (TM * D));
    for (size_t i = 0; i < r.size(); ++i) { static uint32_t x = 7; x = x * 1664525u + 1013904223u; r[i] = (uint16_t) ((x >> 16 & 0x80ffu) | (0x78u + (x >> 28 & 7u)) << 7); }
    const std::vector<int8_t> xq = bytes(TM * D);
    const int8_t *wd = up(bytes(LR * D)), *wu = up(bytes(D * LR));
    const float *sd = up(floats(LR, 2e-5f, 1e-4f)), *su = up(floats(D, 2e-4f, 1e-3f)), *wn = up(floats(D, .3f, 1.f)), *rs = up(floats(TM * 4, .2f, 1.f));
    const std::vector<float> xs = floats(TM, .002f, .02f);
    const uint16_t* R = up(r);
    int failures = 0;
    for (const int64_t T : bench ? std::vector<int64_t>{TM} : std::vector<int64_t>{1, 100, 128, 129, 1000, 5000}) {
        int8_t* plane = make<int8_t>((size_t) P::i8::plane_bytes(T, D));
        ck(cudaMemcpy(plane, xq.data(), (size_t) (T * D), cudaMemcpyHostToDevice), "x");
        float* psc = P::i8::plane_scales(plane, T, D);
        ck(cudaMemcpy(psc, xs.data(), (size_t) T * 4, cudaMemcpyHostToDevice), "xs");
        float* lo = make<float>((size_t) (T * LR));
        int8_t *lqa = make<int8_t>((size_t) (T * LR)), *lqb = make<int8_t>((size_t) ((T + 1) * LR));
        float *lsa = make<float>((size_t) T), *lsb = make<float>((size_t) T + 1), *fa = make<float>((size_t) (T * N)), *fb = make<float>((size_t) ((T + 1) * N));
        uint16_t *ba = make<uint16_t>((size_t) (T * N)), *bb = make<uint16_t>((size_t) ((T + 1) * N)), *ha = make<uint16_t>((size_t) (T * N)), *hb = make<uint16_t>((size_t) ((T + 1) * N));
        P::i8::Segment seg{wd, LR, lo, LR, sd, false};
        const auto was = [&] {
            P::i8::gemm_segmented(&seg, 1, D, plane, T, P::i8::Epilogue::Store, nullptr);
        };
        const auto was_mix = [&] { P::gr_up_mix_q(lo, lqa, lsa, wu, su, R, rs, wn, bench ? nullptr : fa, ba, ha, T, nullptr); };   // the engine wants no FP32 rows
        const auto now = [&] { P::hc_down_q(plane, psc, wd, sd, lqb, lsb, T, nullptr); };
        const auto now_mix = [&] { P::hc_up_mix_q(lqb, lsb, wu, su, R, rs, wn, bench ? nullptr : fb, bb, hb, T, nullptr); };
        if (bench) {
            const auto time = [&](const char* what, auto f) {
                f();
                ck(cudaDeviceSynchronize(), "warm");
                const auto t0 = std::chrono::steady_clock::now();
                const int reps = (int) (40 * 16669 / T);
                for (int i = 0; i < reps; ++i) f();
                ck(cudaDeviceSynchronize(), "bench");
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
                std::printf("%-28s %6.0f us, %5.2f us a hundred tokens, %5.1f TFLOP/s\n", what, us, us * 100 / (double) T, 2. * (double) (T * D * LR) / us * 1e-6);
            };
            time("down, general", was), time("SiLU, up and mix, general", was_mix), time("down and SiLU", now), time("up and mix", now_mix);
            continue;
        }
        was(), was_mix(), now(), now_mix();
        ck(cudaDeviceSynchronize(), "run");
        const auto same = [&](const char* what, const auto* a, const auto* b, size_t n, size_t guard) {
            const auto x = down(a, n), y = down(b, n + guard);
            size_t off = 0;
            for (size_t i = 0; i < n; ++i) off += std::memcmp(&x[i], &y[i], sizeof x[0]) != 0;
            bool kept = true;
            for (size_t i = n * sizeof x[0]; i < y.size() * sizeof x[0]; ++i) kept = kept && reinterpret_cast<const uint8_t*>(y.data())[i] == 0xA5;
            if (off || !kept) ++failures, std::printf("FAIL %lld tokens, %s: %zu of %zu differ%s\n", (long long) T, what, off, n, kept ? "" : ", and a write past the end");
        };
        same("bottleneck codes", lqa, lqb, (size_t) (T * LR), (size_t) LR), same("bottleneck scales", lsa, lsb, (size_t) T, 1);
        same("FP32 rows", fa, fb, (size_t) (T * N), (size_t) N), same("BF16 rows", ba, bb, (size_t) (T * N), (size_t) N), same("FP16 rows", ha, hb, (size_t) (T * N), (size_t) N);
        std::printf("%lld tokens compared\n", (long long) T);
        for (void* p : {(void*) plane, (void*) lo, (void*) lqa, (void*) lqb, (void*) lsa, (void*) lsb, (void*) fa, (void*) fb, (void*) ba, (void*) bb, (void*) ha, (void*) hb}) cudaFree(p);
    }
    if (!bench) std::printf(failures ? "%d failures\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
