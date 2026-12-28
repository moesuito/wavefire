// tests/kernels/q8_mma_parity.cpp - q8_mma.hpp's products against a double reference at a drafter's shapes, at every window
// width up to 16 and past it.  A row's bits must not depend on its place among the segments.
//   build/q8_mma_parity [--bench]     (--bench: us per call and GB/s of the weights, L2-cold)
#include "wavefire/kernels/q8_mma.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace q8mma = wavefire::kernels::q8mma;

namespace {

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double from_f16(uint16_t h) { return std::ldexp(1024 + (h & 1023), ((h >> 10) & 31) - 25); }   // normal and positive

struct Shape {
    const char* name;
    int K;
    std::vector<int> rows;
    q8mma::Table table;
};

struct Weights {
    std::vector<uint8_t> bytes;
    std::vector<size_t> at;   // each segment's codes, its scales behind them
};

Weights make_weights(const Shape& sh, std::mt19937& rng) {
    Weights w;
    for (const int rows : sh.rows) {
        const size_t codes = (size_t) rows * sh.K, groups = codes / 32, o = w.bytes.size();
        w.at.push_back(o);
        w.bytes.resize(o + codes + groups * 2);
        for (size_t i = 0; i < codes; ++i) w.bytes[o + i] = (uint8_t) rng();
        for (size_t i = 0; i < groups; ++i) {
            const uint16_t s = (uint16_t) (0x0C00 + (rng() & 0x3ff));
            std::memcpy(&w.bytes[o + codes + i * 2], &s, 2);
        }
        w.bytes.resize((w.bytes.size() + 255) / 256 * 256);
    }
    return w;
}

void launch(const Shape& sh, const Weights& w, const uint8_t* dw, const uint16_t* dx, float* y, int T, cudaStream_t s) {
    std::vector<q8mma::Seg> seg;
    int total = 0;
    for (const int r : sh.rows) total += r;
    for (size_t i = 0; i < sh.rows.size(); ++i) {
        const uint8_t* c = dw + w.at[i];
        seg.push_back({c, c + (size_t) sh.rows[i] * sh.K, sh.rows[i], y, total});
        y += sh.rows[i];
    }
    q8mma::run(sh.table, seg.data(), (int) seg.size(), sh.K, dx, T, s);
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    const std::vector<Shape> shapes = {{"gate+up", 2048, {6144, 6144}, q8mma::Table::SwiGLU},
                                       {"down", 6144, {2048}, q8mma::Table::Projection},
                                       {"q+k+v", 2048, {2048, 256, 256}, q8mma::Table::Split},
                                       {"conv", 2048, {512}, q8mma::Table::Projection},
                                       {"odd rows", 512, {40, 24}, q8mma::Table::Projection}};
    constexpr int kTokens = 40;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    cudaStream_t s = nullptr;
    if (cudaStreamCreate(&s) != cudaSuccess) return 1;
    int fails = 0;
    for (const Shape& sh : shapes) {
        if (!q8mma::takes(sh.table, sh.K, 8)) {
            std::printf("skip %s: the shape is not taken here\n", sh.name);
            continue;
        }
        const Weights w = make_weights(sh, rng);
        const int copies = bench ? (int) std::max<size_t>(6, ((size_t) 300 << 20) / w.bytes.size()) : 1;
        int total = 0;
        for (const int r : sh.rows) total += r;
        uint8_t* dw = nullptr;
        uint16_t* dx = nullptr;
        float* y = nullptr;
        cudaMalloc(&dw, w.bytes.size() * (size_t) copies);
        for (int c = 0; c < copies; ++c)
            cudaMemcpy(dw + w.bytes.size() * (size_t) c, w.bytes.data(), w.bytes.size(), cudaMemcpyHostToDevice);
        std::vector<uint16_t> x((size_t) kTokens * sh.K);
        for (auto& v : x) v = to_bf16(nd(rng));
        cudaMalloc(&dx, x.size() * 2);
        cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&y, (size_t) kTokens * total * 4);
        std::vector<float> got((size_t) kTokens * total);
        double worst = 0;
        bool untouched = true;
        for (const int T : {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 32, kTokens}) {
            cudaMemset(y, 0xff, got.size() * 4);
            launch(sh, w, dw, dx, y, T, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
            int row0 = 0;
            for (size_t i = 0; i < sh.rows.size(); ++i) {
                const uint8_t* c = w.bytes.data() + w.at[i];
                for (int r = 0; r < sh.rows[i]; r += sh.rows[i] > 64 ? 61 : 1) {
                    for (int t = 0; t < T; ++t) {
                        double sum = 0, mag = 0;
                        for (int k = 0; k < sh.K; ++k) {
                            uint16_t sc;
                            std::memcpy(&sc, c + (size_t) sh.rows[i] * sh.K + ((size_t) r * (sh.K / 32) + k / 32) * 2, 2);
                            const double p = (double) (int8_t) c[(size_t) r * sh.K + k] * from_f16(sc) * from_bf16(x[(size_t) t * sh.K + k]);
                            sum += p;
                            mag += std::fabs(p);
                        }
                        const double e = std::fabs(got[(size_t) t * total + row0 + r] - sum) / mag;
                        worst = std::max(worst, std::isfinite(e) ? e : 1.0);
                    }
                }
                row0 += sh.rows[i];
            }
            for (size_t i = (size_t) T * total; i < got.size(); ++i) {   // no token past the window is written
                uint32_t u;
                std::memcpy(&u, &got[i], 4);
                untouched = untouched && u == 0xffffffffu;
            }
        }
        const bool ok = worst < 5e-4 && untouched;   // wide tiles round code x scale to BF16
        fails += !ok;
        std::printf("%s %-9s K %d: max |err| / sum |w x| %.2e, rows past the window %s\n", ok ? "ok  " : "FAIL", sh.name, sh.K, worst,
                    untouched ? "untouched" : "WRITTEN");
        for (const int T : bench ? std::vector<int>{1, 3, 8, 9, 16, 32} : std::vector<int>{}) {
            double best = 1e30;
            for (int rep = 0; rep < 7; ++rep) {
                cudaStreamSynchronize(s);
                const auto t0 = std::chrono::steady_clock::now();
                for (int c = 0; c < copies; ++c) launch(sh, w, dw + w.bytes.size() * (size_t) c, dx, y, T, s);
                cudaStreamSynchronize(s);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / copies);
            }
            std::printf("     T %2d  %8.1f us  %5.0f GB/s\n", T, best, (double) w.bytes.size() / best / 1e3);
        }
        cudaFree(dw);
        cudaFree(dx);
        cudaFree(y);
    }
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
