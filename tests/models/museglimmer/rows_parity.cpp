// tests/models/museglimmer/rows_parity.cpp - Muse Glimmer's kernels around the layers, at the model's 6,656 columns: the
// embedding (NVFP4 rows, with and without their norm), the head's soft cap, a tree window's kept cells moved into place, and
// the prompt path's drafter product (bf16_gemm_scaled_nvfp4).  Against double, or byte for byte where nothing is computed; a
// row's bits must not depend on the rows beside it, and nothing is written past the end.
//   museglimmer_rows_parity [--bench]
#include "wavefire/kernels/nvfp4_planes.hpp"
#include "wavefire/models/museglimmer/kernels.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace mg = wavefire::models::museglimmer;
namespace np = wavefire::kernels::nvfp4p;

namespace {

constexpr int E = 6656;
int fails = 0;
cudaStream_t S = nullptr;
std::mt19937 rng(31);
std::normal_distribution<float> nd(0.f, 1.f);

void ck(cudaError_t e, const char* what) {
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
    ck(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    ck(cudaStreamSynchronize(S), "sync");
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
void clear(void* p, size_t bytes) { ck(cudaMemset(p, 0xff, bytes), "clear"); }
long numbers(const std::vector<float>& v, size_t from) {   // values written from `from` on: the fill is a NaN
    long n = 0;
    for (size_t i = from; i < v.size(); ++i) n += !std::isnan(v[i]);
    return n;
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
void time_us(const char* what, const std::function<void()>& f) {
    double best = 1e9;
    for (int rep = 0; rep < 6; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) f();
        ck(cudaStreamSynchronize(S), "bench");
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
    }
    std::printf("     %-44s %8.1f us\n", what, best);
}

struct Planes {   // an NVFP4 matrix of random codes and scales, on the host in double as well
    int rows, K;
    std::vector<uint8_t> b;
    Planes(int r, int k) : rows(r), K(k), b(np::bytes(r, k)) {
        const size_t codes = np::scale_offset(r, k);
        for (size_t i = 0; i < codes; ++i) b[i] = (uint8_t) rng();
        for (size_t i = codes; i < b.size(); ++i) b[i] = (uint8_t) (rng() % 0x70);   // from 0 and the subnormals to 240
    }
    double at(int r, int c) const {
        static const double mag[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
        const unsigned q = (b[(size_t) r * (K / 2) + c / 2] >> (4 * (c & 1))) & 15, s = b[np::scale_offset(rows, K) + np::scale_index(r, c / 16, K)];
        const double sc = s < 8 ? s / 512.0 : std::ldexp(8 + (s & 7), (int) (s >> 3) - 10);
        return (q & 8 ? -1 : 1) * mag[q & 7] * sc;
    }
};

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    ck(cudaStreamCreate(&S), "stream");
    constexpr int TM = 17;

    {   // ---- the embedding
        const Planes table(1024, E);
        const float scale = 0.0123f, eps = 1e-5f;
        const auto* dt = up(table.b);
        const float* ds = up(std::vector<float>{scale});
        std::vector<int32_t> tok(TM);
        for (auto& t : tok) t = (int32_t) (rng() % table.rows);
        tok[3] = 0, tok[4] = table.rows - 1, tok[5] = 127, tok[6] = 128;
        const int32_t* dk = up(tok);
        float* out = up(std::vector<float>((size_t) (TM + 1) * E));
        for (const bool norm : {true, false}) {
            std::vector<double> want((size_t) TM * E);
            for (int t = 0; t < TM; ++t) {
                double ss = 0;
                for (int c = 0; c < E; ++c) {
                    const double v = table.at(tok[t], c) * scale;
                    want[(size_t) t * E + c] = v, ss += v * v;
                }
                if (norm)
                    for (int c = 0; c < E; ++c) want[(size_t) t * E + c] /= std::sqrt(ss / E + eps);
            }
            std::vector<float> alone((size_t) TM * E);
            for (int t = 0; t < TM; ++t) {
                mg::embed_rows(dt, ds, table.rows, dk + t, 1, E, eps, out, S, norm);
                const auto o = down(out, E);
                std::copy(o.begin(), o.end(), alone.begin() + (size_t) t * E);
            }
            double e = 0;
            long moved = 0, past = 0;
            for (int T = 1; T <= TM; ++T) {
                clear(out, (size_t) (TM + 1) * E * 4);
                mg::embed_rows(dt, ds, table.rows, dk, T, E, eps, out, S, norm);
                const auto o = down(out, (size_t) (TM + 1) * E);
                for (size_t i = 0; i < (size_t) T * E; ++i) {
                    const double d = std::fabs(o[i] - want[i]) / std::max(std::fabs(want[i]), 1e-12);
                    if (!(d <= e)) e = d;
                }
                moved += std::memcmp(o.data(), alone.data(), (size_t) T * E * 4) != 0;
                past += numbers(o, (size_t) T * E);
            }
            report(e < 1e-6, norm ? "embedding with its norm against double, worst relative error" : "embedding as stored against double, worst relative error", e);
            report(moved + past == 0, "embedding, windows of 1 to 17 rows that move a bit or write past the end", (double) (moved + past));
        }
        if (bench) time_us("embedding, 16 rows", [&] { mg::embed_rows(dt, ds, table.rows, dk, 16, E, eps, out, S, true); });
    }
    {   // ---- the head's soft cap: the padding rows of the head left out
        constexpr int V = 202048, LD = 202112;
        const float mult = 0.13f, cap = 30.f;
        std::vector<float> in((size_t) TM * LD);
        for (auto& v : in) v = nd(rng) * 120.f;
        const float* di = up(in);
        float* out = up(std::vector<float>((size_t) (TM + 1) * V));
        double e = 0;
        long past = 0, moved = 0;
        std::vector<float> widest;
        for (const int T : {TM, 1, 7, 16}) {
            clear(out, (size_t) (TM + 1) * V * 4);
            mg::softcap_rows(di, LD, T, V, mult, cap, out, S);
            const auto o = down(out, (size_t) (TM + 1) * V);
            if (widest.empty()) widest = o;
            for (int t = 0; t < T; ++t)
                for (int i = 0; i < V; ++i) {
                    const double want = cap * std::tanh((double) in[(size_t) t * LD + i] * mult / cap), d = std::fabs(o[(size_t) t * V + i] - want) / std::max(1.0, std::fabs(want));
                    if (!(d <= e)) e = d;
                }
            moved += std::memcmp(o.data(), widest.data(), (size_t) T * V * 4) != 0;
            past += numbers(o, (size_t) T * V);
        }
        report(e < 5e-7, "soft cap against double, worst error", e);
        report(moved + past == 0, "soft cap, windows that move a bit or write past the end", (double) (moved + past));
        if (bench) time_us("soft cap, 16 rows", [&] { mg::softcap_rows(di, LD, 16, V, mult, cap, out, S); });
    }
    {   // ---- a tree's kept path: a ring that wraps inside the window and a cache whose cells lie apart
        constexpr int CB = 288, CAP = 64, STRIDE = 512, LAYERS = 3;
        mg::TreeCompact t;
        const int path[] = {0, 1, 3, 4, 9, 15};
        t.n = LAYERS, t.len = 6, t.w0 = 1000 * CAP + CAP - 5;
        std::copy(std::begin(path), std::end(path), t.path);
        std::vector<std::vector<uint8_t>> host;
        std::vector<uint8_t*> dev;
        for (int l = 0; l < LAYERS; ++l) {
            const size_t st = l == 2 ? STRIDE : CB;
            for (int kv = 0; kv < 2; ++kv) {
                std::vector<uint8_t> h(st * CAP);
                for (auto& b : h) b = (uint8_t) rng();
                dev.push_back(up(h)), host.push_back(h);
            }
            t.c[l] = {dev[(size_t) l * 2], dev[(size_t) l * 2 + 1], CAP, l == 2 ? STRIDE : 0, l == 2 ? STRIDE : 0};
            t.cell_bytes[l] = CB;
        }
        mg::tree_compact(t, S);
        long wrong = 0;
        for (size_t j = 0; j < host.size(); ++j) {
            const size_t st = j / 2 == 2 ? STRIDE : CB;
            for (int k = 1; k < t.len; ++k)
                std::memmove(&host[j][(size_t) ((t.w0 + k) % CAP) * st], &host[j][(size_t) ((t.w0 + path[k]) % CAP) * st], CB);
            const auto g = down(dev[j], host[j].size());
            for (size_t i = 0; i < g.size(); ++i) wrong += g[i] != host[j][i];
        }
        report(wrong == 0, "tree's kept cells, bytes that are not the copies in order", (double) wrong);
    }
    {   // ---- the drafter's product in the prompt path: q, k or v of the drafter, and a slice of its fc
        for (const auto& [cols, K] : {std::pair{4096, E}, std::pair{1024, E}, std::pair{128, 192}}) {
            const Planes w(cols, K);
            const float scale = 0.0071f;
            const auto* dw = up(w.b);
            const float* ds = up(std::vector<float>{scale});
            constexpr int M = 1024;
            std::vector<uint16_t> x((size_t) M * K);
            for (auto& v : x) {
                const float f = nd(rng);
                uint32_t u;
                std::memcpy(&u, &f, 4);
                v = (uint16_t) (u >> 16);
            }
            const auto* dx = up(x);
            const int ld = cols + 64;
            float* y = up(std::vector<float>((size_t) (M + 1) * ld));
            const auto run = [&](int rows) {
                clear(y, (size_t) (M + 1) * ld * 4);
                if (!mg::bf16_gemm_scaled_nvfp4(rows, cols, K, ds, dw, dx, y, ld, S)) report(false, "the drafter's product refused its shape", cols);
                return down(y, (size_t) (M + 1) * ld);
            };
            const auto all = run(M);
            double e = 0, mag = 0;
            std::vector<double> wr((size_t) K);
            for (int c = 0; c < cols; c += cols / 128 + 1) {
                for (int k = 0; k < K; ++k) wr[(size_t) k] = w.at(c, k);
                for (int r = 0; r < M; r += 13) {
                    double sum = 0, a = 0;
                    for (int k = 0; k < K; ++k) {
                        const double p = wr[(size_t) k] * from_bf16(x[(size_t) r * K + k]);
                        sum += p, a += std::fabs(p);
                    }
                    const double d = std::fabs(all[(size_t) r * ld + c] - sum * scale) / (a * scale);
                    if (!(d <= e)) e = d;
                    mag = std::max(mag, a * scale);
                }
            }
            long moved = 0, past = 0;
            for (const int rows : {1, 2, 17, 63, 64, 65, 500}) {
                const auto o = run(rows);
                for (int r = 0; r < rows; ++r) moved += std::memcmp(&o[(size_t) r * ld], &all[(size_t) r * ld], (size_t) cols * 4) != 0;
                for (int r = 0; r < rows; ++r)
                    for (int c = cols; c < ld; ++c) past += !std::isnan(o[(size_t) r * ld + c]);
                past += numbers(o, (size_t) rows * ld);
            }
            std::printf("     drafter product %d x %d\n", cols, K);
            report(e < 1e-6, "product against double, worst error over the sum of |terms|", e);
            report(moved == 0, "product, rows that move with the chunk's size", (double) moved);
            report(past == 0, "product, values written past a row or the chunk", (double) past);
            if (bench) time_us("1,024 rows", [&] { mg::bf16_gemm_scaled_nvfp4(M, cols, K, ds, dw, dx, y, ld, S); });
        }
    }
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
