// tests/models/qwen4exp/kernels/router_select_parity.cpp - the router's selection of a decode window (native_router_multi) at
// Qwen4-35B-A3B's 256 experts and 8 picks: softmax, the eight largest and their weights renormalised to sum to one, against
// double, for windows of 1 to 40 tokens.  A token's picks and bits must not depend on the window, equal logits go to the lower
// expert, and nothing is written past the window.
//   router_select_parity [--bench]
#include "wavefire/models/qwen4exp/kernels/native_router.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace wavefire::kernels;

namespace {

constexpr int E = 256, K = 8, TM = 40;
int fails = 0;

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void report(bool ok, const char* what, double v) {
    fails += !ok;
    std::printf("%s %s: %.3g\n", ok ? "ok  " : "FAIL", what, v);
}
template <class T>
T* up(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> logits((size_t) TM * E);
    for (int t = 0; t < TM; ++t)
        for (int e = 0; e < E; ++e) {
            float& v = logits[(size_t) t * E + e];
            v = nd(rng) * (t % 4 == 1 ? 12.f : 2.f);              // sharp and flat rows
            if (t % 4 == 2) v = std::round(v);                    // many equal logits, at the cut as well
            if (t % 4 == 3) v = v * 0.01f + 60.f;                 // nearly flat, far from zero
        }
    for (int e = 0; e < E; ++e) logits[(size_t) 6 * E + e] = 1.f;   // all equal: experts 0 to 7
    float *dl = up(logits), *dw = up(std::vector<float>((size_t) TM * K));
    int32_t* di = up(std::vector<int32_t>((size_t) TM * K));
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");

    if (argc > 1 && std::string(argv[1]) == "--bench") {
        for (const int T : {1, 2, 4, 8, 9, 16, 32}) {
            double best = 1e9;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 1000; ++i) native_router_multi(dl, di, dw, T, E, K, s, true);
                check(cudaStreamSynchronize(s), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 1000);
            }
            std::printf("T %2d: %.1f us\n", T, best);
        }
        return 0;
    }

    // the double reference; a pick counts as right when its probability is the reference's at that place
    std::vector<double> prob((size_t) TM * E), want((size_t) TM * K);
    std::vector<int> pick((size_t) TM * K);
    for (int t = 0; t < TM; ++t) {
        const float* l = &logits[(size_t) t * E];
        const double top = *std::max_element(l, l + E);
        double z = 0;
        for (int e = 0; e < E; ++e) z += std::exp(l[e] - top);
        for (int e = 0; e < E; ++e) prob[(size_t) t * E + e] = std::exp(l[e] - top) / z;
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return l[a] > l[b]; });
        double sum = 0;
        for (int k = 0; k < K; ++k) sum += prob[(size_t) t * E + order[(size_t) k]];
        for (int k = 0; k < K; ++k) {
            pick[(size_t) t * K + k] = order[(size_t) k];
            want[(size_t) t * K + k] = prob[(size_t) t * E + order[(size_t) k]] / sum;
        }
    }
    std::vector<int32_t> one_i((size_t) TM * K);
    std::vector<float> one_w((size_t) TM * K);
    for (int t = 0; t < TM; ++t) {   // each token alone
        native_router_multi(dl + (size_t) t * E, di, dw, 1, E, K, s, true);
        check(cudaStreamSynchronize(s), "a token alone");
        const auto i = down(di, K);
        const auto w = down(dw, K);
        std::copy(i.begin(), i.end(), one_i.begin() + (size_t) t * K), std::copy(w.begin(), w.end(), one_w.begin() + (size_t) t * K);
    }
    long wrong = 0, moved = 0, past = 0;
    double abs_e = 0, rel_e = 0;
    for (int T = 1; T <= TM; ++T) {
        check(cudaMemset(di, 0xff, (size_t) TM * K * 4), "memset");
        check(cudaMemset(dw, 0xff, (size_t) TM * K * 4), "memset");
        native_router_multi(dl, di, dw, T, E, K, s, true);
        check(cudaStreamSynchronize(s), "a window");
        const auto i = down(di, (size_t) TM * K);
        const auto w = down(dw, (size_t) TM * K);
        for (size_t j = 0; j < (size_t) T * K; ++j) {
            wrong += i[j] != pick[j];
            const double e = std::fabs(w[j] - want[j]);
            if (!(e <= abs_e)) abs_e = e;
            if (!(e / want[j] <= rel_e)) rel_e = e / want[j];
        }
        moved += std::memcmp(i.data(), one_i.data(), (size_t) T * K * 4) != 0 || std::memcmp(w.data(), one_w.data(), (size_t) T * K * 4) != 0;
        for (size_t j = (size_t) T * K; j < i.size(); ++j) past += i[j] != -1 || !std::isnan(w[j]);
    }
    report(wrong == 0, "picks that are not the double reference's", (double) wrong);
    report(abs_e < 1e-6, "weights against double, worst absolute error", abs_e);
    report(rel_e < 1e-5, "weights against double, worst relative error", rel_e);   // 256 terms summed in FP32
    report(moved == 0, "windows whose tokens are not the bits they have alone", (double) moved);
    report(past == 0, "entries written past the window", (double) past);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
