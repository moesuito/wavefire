// tests/models/qwen4exp/kernels/mmvf_multi_parity.cpp - the multi-token BF16 MMVF launches (one weight, and two weights as a
// pair) against one single-row bf16_gemv_fp32_mmvf call per output row and token, bitwise, over the window widths a batch
// window reaches; the widest windows' time per launch is printed.  Qwen4-35B-A3B's router with the shared expert's gate as
// its last row (256 + 1 rows of 2048) is also checked against double at 1 to 64 tokens; --router times just that.
//   mmvf_multi_parity [iters | --router]
#include "wavefire/kernels/bf16_gemv.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = wavefire::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
uint16_t f2bf16(float f) { uint32_t u; std::memcpy(&u, &f, 4); return uint16_t(u >> 16); }
template <typename T> std::vector<T> down(const T* d, size_t n) {
    ck(cudaDeviceSynchronize(), "sync");
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "down");
    return h;
}
size_t ndiff(const std::vector<float>& a, const std::vector<float>& b) {
    size_t c = 0;
    for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], 4) != 0;
    return c;
}
// the router's launch: every width's bits are the one-token call's, and its values double's
int router(bool bench) {
    constexpr int N = 2048, E = 256, TM = 64;
    std::mt19937 rng(9);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> w((size_t) (E + 1) * N);
    for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
    std::vector<float> x((size_t) TM * N);
    for (auto& v : x) v = nd(rng);
    uint16_t* dw = dalloc<uint16_t>(w.size());
    float *dx = dalloc<float>(x.size()), *y = dalloc<float>((size_t) (TM + 1) * E), *g = dalloc<float>(TM + 1);
    ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
    ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
    cudaStream_t s = nullptr;
    ck(cudaStreamCreate(&s), "stream");
    const auto run = [&](const float* in, int T) { k::bf16_gemv_fp32_mmvf_pair(in, N, dw, y, E, E, dw + (size_t) E * N, g, 1, 1, N, T, s); };
    if (bench) {
        for (int T : {1, 2, 4, 5, 6, 8, 9, 10, 12, 16, 17, 32, 64}) {
            double best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 500; ++i) run(dx, T);
                ck(cudaStreamSynchronize(s), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 500);
            }
            std::printf("router T %2d: %.1f us\n", T, best);
        }
        return 0;
    }
    std::vector<float> one_y, one_g;
    double worst = 0;
    for (int t = 0; t < TM; ++t) {
        run(dx + (size_t) t * N, 1);
        ck(cudaStreamSynchronize(s), "one token");
        const std::vector<float> a = down(y, E), b = down(g, 1);
        one_y.insert(one_y.end(), a.begin(), a.end());
        one_g.push_back(b[0]);
        for (int e = 0; e <= E; ++e) {
            double sum = 0;
            for (int i = 0; i < N; ++i) {
                const uint32_t u = (uint32_t) w[(size_t) e * N + i] << 16;
                float f;
                std::memcpy(&f, &u, 4);
                sum += (double) f * x[(size_t) t * N + i];
            }
            const double d = std::fabs((e < E ? a[e] : b[0]) - sum);
            if (!(d <= worst)) worst = d;
        }
    }
    int bad = !(worst < 1e-5);   // the sums are about 2.3
    std::printf("router against double: worst error %.3g\n", worst);
    for (int T = 1; T <= TM; ++T) {
        ck(cudaMemset(y, 0xff, (size_t) (TM + 1) * E * 4), "clear");
        ck(cudaMemset(g, 0xff, (size_t) (TM + 1) * 4), "clear");
        run(dx, T);
        ck(cudaStreamSynchronize(s), "a window");
        const std::vector<float> a = down(y, (size_t) (TM + 1) * E), b = down(g, TM + 1);
        const bool same = std::memcmp(a.data(), one_y.data(), (size_t) T * E * 4) == 0 && std::memcmp(b.data(), one_g.data(), (size_t) T * 4) == 0;
        const bool past = !std::isnan(a[(size_t) T * E]) || !std::isnan(b[T]);
        if (!same || past) { std::printf("router T %d: %s\n", T, past ? "wrote past the window" : "bits differ from one token's"); ++bad; }
    }
    return bad;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--router") == 0) return router(true);
    const int iters = argc > 1 ? std::atoi(argv[1]) : 50;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int max_tok = 256;
    int bad = router(false);
    for (const int n_in : {2048, 4096, 512}) {
        for (const int n_out : {32, 128, 257, 512, 2048}) {
            std::vector<uint16_t> w((size_t) n_out * n_in);
            for (auto& v : w) v = f2bf16(nd(rng) * 0.05f);
            std::vector<float> x((size_t) max_tok * n_in);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw = dalloc<uint16_t>(w.size());
            float* dx = dalloc<float>(x.size());
            float *dy = dalloc<float>((size_t) max_tok * n_out), *dref = dalloc<float>((size_t) max_tok * n_out);
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < max_tok; ++t) k::bf16_gemv_fp32_mmvf(dx + (size_t) t * n_in, dw, dref + (size_t) t * n_out, n_in, n_out, nullptr);
            const std::vector<float> ref = down(dref, (size_t) max_tok * n_out);
            for (const int n_tok : {1, 2, 3, 4, 5, 7, 8, 9, 16, 17, 31, 32, 33, 64, 100, 240, 256}) {
                ck(cudaMemset(dy, 0, (size_t) max_tok * n_out * 4), "clr");
                k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                std::vector<float> got = down(dy, (size_t) max_tok * n_out);
                std::vector<float> want(ref.begin(), ref.begin() + (size_t) n_tok * n_out);
                got.resize(want.size());
                const size_t d = ndiff(got, want);
                if (d) { std::printf("multi n_in %d n_out %d n_tok %d: %zu outputs differ\n", n_in, n_out, n_tok, d); ++bad; }
                if (n_out >= 2) {   // the same weight as two halves of a pair
                    const int n0 = n_out / 2, n1 = n_out - n0;
                    float *y0 = dalloc<float>((size_t) max_tok * n0), *y1 = dalloc<float>((size_t) max_tok * n1);
                    k::bf16_gemv_fp32_mmvf_pair(dx, n_in, dw, y0, n0, n0, dw + (size_t) n0 * n_in, y1, n1, n1, n_in, n_tok, nullptr);
                    const std::vector<float> g0 = down(y0, (size_t) n_tok * n0), g1 = down(y1, (size_t) n_tok * n1);
                    size_t dp = 0;
                    for (int t = 0; t < n_tok; ++t) {
                        dp += std::memcmp(&g0[(size_t) t * n0], &ref[(size_t) t * n_out], (size_t) n0 * 4) != 0;
                        dp += std::memcmp(&g1[(size_t) t * n1], &ref[(size_t) t * n_out + n0], (size_t) n1 * 4) != 0;
                    }
                    if (dp) { std::printf("pair n_in %d n_out %d n_tok %d: %zu rows differ\n", n_in, n_out, n_tok, dp); ++bad; }
                    cudaFree(y0); cudaFree(y1);
                }
            }
            if (n_in == 2048 && (n_out == 128 || n_out == 512)) {
                cudaEvent_t a, b;
                cudaEventCreate(&a); cudaEventCreate(&b);
                for (const int n_tok : {64, 240}) {
                    cudaEventRecord(a);
                    for (int i = 0; i < iters; ++i) k::bf16_gemv_fp32_mmvf_multi(dx, n_in, dw, dy, n_out, n_in, n_out, n_tok, nullptr);
                    cudaEventRecord(b);
                    cudaEventSynchronize(b);
                    float ms = 0;
                    cudaEventElapsedTime(&ms, a, b);
                    std::printf("multi n_in %d n_out %d n_tok %d: %.1f us\n", n_in, n_out, n_tok, 1000.0 * ms / iters);
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy); cudaFree(dref);
        }
    }
    std::printf(bad ? "FAILED\n" : "PASSED\n");
    return bad ? 1 : 0;
}
