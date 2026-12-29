// tests/models/qwen4exp/kernels/shared_expert_i8_parity.cpp - the decode window's shared expert (shared_expert_multi) with int8
// rows at Qwen4-35B-A3B's shape, windows of 1 to 40 tokens (one conversation has at most 17, several together have more):
// gate, up and the gated output against a double reference that quantizes the middle itself, and every token's bits against
// the token alone.  --bench times the widths.
#include "wavefire/kernels/native_mmvq.hpp"
#include "wavefire/models/qwen4exp/kernels/shared_expert.hpp"

#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace wavefire::kernels;

namespace {

constexpr int N = 2048, F = 512, TM = 40, QB = 36;   // QB: a q8_1 block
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
float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (1024 + m), e - 25);
    return h & 0x8000 ? -v : v;
}
uint16_t float_to_half(float f) {   // positive normals, to nearest even: the quantizer's steps
    int e;
    const double m = std::frexp((double) f, &e);   // f = m 2^e, m in [0.5, 1)
    long q = std::lrint(m * 2048.0);
    if (q == 2048) q = 1024, ++e;
    return (uint16_t) (((e + 14) << 10) | (q - 1024));
}
template <class T>
T* up(const std::vector<T>& v) {
    T* p = nullptr;
    check(cudaMalloc(&p, v.size() * sizeof(T)), "malloc");
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
std::vector<float> down(const float* p, size_t n) {
    std::vector<float> v(n);
    check(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost), "download");
    return v;
}

struct Rows {   // int8 rows, then a scale a row
    std::vector<int8_t> q;
    std::vector<float> s;
    void* dev;
};
Rows rows(int n_in, int n_out, float scale, std::mt19937& rng) {
    Rows r;
    std::uniform_int_distribution<int> d(-127, 127);
    std::uniform_real_distribution<float> u(0.5f, 1.5f);
    r.q.resize((size_t) n_in * n_out), r.s.resize(n_out);
    for (auto& v : r.q) v = (int8_t) d(rng);
    for (auto& v : r.s) v = u(rng) * scale;
    std::vector<uint8_t> b(r.q.size() + r.s.size() * 4);
    std::memcpy(b.data(), r.q.data(), r.q.size());
    std::memcpy(b.data() + r.q.size(), r.s.data(), r.s.size() * 4);
    r.dev = up(b);
    return r;
}
std::vector<double> mul(const Rows& w, const std::vector<int8_t>& q, const std::vector<double>& d, int n_in, int n_out) {
    std::vector<double> y((size_t) TM * n_out);
    for (int t = 0; t < TM; ++t)
        for (int o = 0; o < n_out; ++o) {
            double a = 0;
            for (int b = 0; b < n_in / 32; ++b) {
                int v = 0;
                for (int i = b * 32; i < b * 32 + 32; ++i) v += w.q[(size_t) o * n_in + i] * q[(size_t) t * n_in + i];
                a += d[(size_t) t * (n_in / 32) + b] * v;
            }
            y[(size_t) t * n_out + o] = a * w.s[o];
        }
    return y;
}
double worst(const std::vector<float>& got, const std::vector<double>& want, size_t n) {   // against the values' own size
    double rms = 0, e = 0;
    for (size_t i = 0; i < n; ++i) rms += want[i] * want[i];
    rms = std::sqrt(rms / (double) n);
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs(got[i] - want[i]) / rms;
        if (!(d <= e)) e = d;
    }
    return e;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);
    const Rows wg = rows(N, F, 4e-4f, rng), wu = rows(N, F, 4e-4f, rng), wd = rows(F, N, 4e-4f, rng);
    std::vector<float> x((size_t) TM * N), g(TM);
    for (auto& v : x) v = nd(rng);
    for (auto& v : g) v = nd(rng);
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    float *dx = up(x), *dg = up(g), *gate = up(std::vector<float>((size_t) TM * F)), *upp = up(std::vector<float>((size_t) TM * F)),
          *out = up(std::vector<float>((size_t) TM * N));
    uint8_t* q81 = up(std::vector<uint8_t>((size_t) TM * N / 32 * QB));
    NativeSharedWeights nw{};
    nw.gate_type = nw.up_type = nw.down_type = kNativeI8Row;
    nw.gate_data = wg.dev, nw.up_data = wu.dev, nw.down_data = wd.dev, nw.q8_1 = q81;
    const auto run = [&](int T) { shared_expert_multi(T, dx, nw, nullptr, gate, upp, dg, out, N, F, s, nullptr); };

    if (bench) {
        run(TM);
        check(cudaStreamSynchronize(s), "warm up");
        for (int T : {1, 2, 4, 6, 8, 9, 10, 12, 14, 16, 17, 24, 32, 40}) {
            double best = 1e9;
            for (int rep = 0; rep < 5; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 400; ++i) run(T);
                check(cudaStreamSynchronize(s), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 400);
            }
            std::printf("T %2d: %.1f us with x's quantization\n", T, best);
        }
        return 0;
    }

    uint8_t* xrows = up(std::vector<uint8_t>((size_t) TM * N / 32 * QB));   // apart: a window may reuse nw.q8_1 for its middle
    native_quantize_q8_1(dx, xrows, N, TM, s);
    run(TM);
    check(cudaStreamSynchronize(s), "the widest window");
    std::vector<uint8_t> qb((size_t) TM * N / 32 * QB);
    check(cudaMemcpy(qb.data(), xrows, qb.size(), cudaMemcpyDeviceToHost), "download");
    std::vector<int8_t> xq((size_t) TM * N);
    std::vector<double> xd((size_t) TM * N / 32);
    for (size_t b = 0; b < xd.size(); ++b) {
        uint16_t h;
        std::memcpy(&h, &qb[b * QB], 2);
        xd[b] = half_to_float(h);
        std::memcpy(&xq[b * 32], &qb[b * QB + 4], 32);
    }
    const auto rg = mul(wg, xq, xd, N, F), ru = mul(wu, xq, xd, N, F);
    // each token alone; the middle is quantized from the device's own gate and up, so that one step's rounding does not count
    std::vector<float> fg((size_t) TM * F), fu(fg.size()), fo((size_t) TM * N);
    float *ax = up(std::vector<float>(N)), *ag = up(std::vector<float>(1));
    for (int t = 0; t < TM; ++t) {
        check(cudaMemcpy(ax, &x[(size_t) t * N], N * 4, cudaMemcpyHostToDevice), "upload");
        check(cudaMemcpy(ag, &g[t], 4, cudaMemcpyHostToDevice), "upload");
        shared_expert_multi(1, ax, nw, nullptr, gate, upp, ag, out, N, F, s, nullptr);
        check(cudaStreamSynchronize(s), "a token alone");
        const auto a = down(gate, F), b = down(upp, F), o = down(out, N);
        std::copy(a.begin(), a.end(), fg.begin() + (size_t) t * F), std::copy(b.begin(), b.end(), fu.begin() + (size_t) t * F);
        std::copy(o.begin(), o.end(), fo.begin() + (size_t) t * N);
    }
    std::vector<int8_t> mq((size_t) TM * F);
    std::vector<double> md((size_t) TM * F / 32);
    for (size_t b = 0; b < md.size(); ++b) {
        float v[32], a = 0;
        for (int i = 0; i < 32; ++i) {
            const float gi = fg[b * 32 + i];
            v[i] = gi / (1.0f + std::exp(-gi)) * fu[b * 32 + i];
            a = std::max(a, std::fabs(v[i]));
        }
        md[b] = half_to_float(float_to_half(a / 127.0f));
        for (int i = 0; i < 32; ++i) mq[b * 32 + i] = (int8_t) std::max(-127L, std::min(127L, std::lrint(v[i] * (127.0f / a))));
    }
    auto ro = mul(wd, mq, md, F, N);
    for (int t = 0; t < TM; ++t)
        for (int o = 0; o < N; ++o) ro[(size_t) t * N + o] /= 1.0 + std::exp(-(double) g[t]);

    double eg = 0, eu = 0, eo = 0;
    long moved[2] = {}, past = 0;   // [past 16 rows]
    double off = 0;
    for (int T = TM; T >= 1; T -= T > 33 ? 7 : T == 33 ? 1 : T > 24 ? 8 : T > 18 ? 6 : 1) {   // 40, 33, 32, 24, 18, 17, .. 1
        check(cudaMemset(out, 0xff, (size_t) TM * N * 4), "memset");
        check(cudaMemset(gate, 0xff, (size_t) TM * F * 4), "memset");
        run(T);
        check(cudaStreamSynchronize(s), "a window");
        const auto a = down(gate, (size_t) TM * F), b = down(upp, (size_t) TM * F), o = down(out, (size_t) TM * N);
        eg = std::max(eg, worst(a, rg, (size_t) T * F)), eu = std::max(eu, worst(b, ru, (size_t) T * F)), eo = std::max(eo, worst(o, ro, (size_t) T * N));
        long d = 0;
        for (size_t i = 0; i < (size_t) T * F; ++i) d += std::memcmp(&a[i], &fg[i], 4) != 0 || std::memcmp(&b[i], &fu[i], 4) != 0;
        for (size_t i = 0; i < (size_t) T * N; ++i) {
            d += std::memcmp(&o[i], &fo[i], 4) != 0;
            off = std::max(off, (double) std::fabs(o[i] - fo[i]));
        }
        if (d != 0) std::printf("     T %d: %ld of %ld values are not the token's alone\n", T, d, (long) T * (F + N));
        moved[T > 16] += d != 0;
        for (size_t i = (size_t) T * N; i < o.size(); ++i) past += !std::isnan(o[i]);
    }
    report(eg < 1e-5, "gate against double, worst error over the rms", eg);
    report(eu < 1e-5, "up against double, worst error over the rms", eu);
    report(eo < 2e-3, "output against double, worst error over the rms", eo);
    report(moved[0] == 0, "windows of 1 to 16 rows whose tokens are not the bits they have alone", (double) moved[0]);
    report(moved[1] == 0, "windows past 16 rows whose tokens are not the bits they have alone", (double) moved[1]);
    if (off > 0) std::printf("     the output moves by %.3g at most\n", off);
    report(past == 0, "values written past the window", (double) past);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
