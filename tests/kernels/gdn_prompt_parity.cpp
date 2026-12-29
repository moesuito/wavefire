// tests/kernels/gdn_prompt_parity.cpp - a prompt chunk's gated delta-net recurrence (gdn_recurrence_bf16) against the recurrence
// written out token by token in double: the conv and its history, the L2 norm of q and k, S <- g S + k' beta (v - k g S), y = q S.
// Checked: the rows before the closing norm, the state and the history after the chunk, and the closing norm's int8 rows, at
// lengths on and off the kernel's grid of 16 tokens; and that a prompt cut in two gives what it gives whole.
// --bench [tokens]: the time of a call. Exit 77 without a GPU.
#include "wavefire/kernels/gdn_prompt.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {
namespace k = wavefire::kernels;
constexpr int S = 128, HK = 16;
constexpr float EPS = 1e-6f;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::fprintf(stderr, "gdn_prompt_parity: %s: %s\n", what, cudaGetErrorString(e)), std::exit(1);
}
template <typename T> T* up(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc((void**) &p, v.size() * sizeof(T) + 16), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <typename T> std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
float bf(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

struct Case {
    int T, HV, C;
    std::vector<float> state, hist, conv, gate, beta, gamma;
    std::vector<uint16_t> qkv, z;
};
Case make(int T, int HV) {
    Case c{T, HV, 2 * HK * S + HV * S, {}, {}, {}, {}, {}, {}, {}, {}};
    std::mt19937 rng(17 + (unsigned) T);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> u(0.f, 1.f);
    const auto fill = [&](std::vector<float>& v, size_t n, auto f) { v.resize(n); for (auto& x : v) x = f(); };
    fill(c.state, (size_t) HV * S * S, [&] { return nd(rng) * .3f; });
    fill(c.hist, (size_t) c.C * 3, [&] { return nd(rng); });
    fill(c.conv, (size_t) c.C * 4, [&] { return nd(rng) * .4f + .1f; });
    fill(c.gate, (size_t) T * HV, [&] { return -.12f * u(rng) * u(rng); });   // softplus times a negative a: the log of a decay
    fill(c.beta, (size_t) T * HV, [&] { return .05f + .9f * u(rng); });
    fill(c.gamma, (size_t) S, [&] { return .5f + u(rng); });
    std::vector<uint16_t> pool(1 << 20);
    for (auto& x : pool) x = to_bf(nd(rng));
    c.qkv.resize((size_t) T * c.C), c.z.resize((size_t) T * HV * S);
    for (size_t i = 0; i < c.qkv.size(); ++i) c.qkv[i] = pool[(i * 7 + i / pool.size()) & (pool.size() - 1)];
    for (size_t i = 0; i < c.z.size(); ++i) c.z[i] = pool[(i * 5 + 3) & (pool.size() - 1)];
    return c;
}

struct Out {
    std::vector<uint16_t> y;
    std::vector<float> state, hist, scale;
    std::vector<int8_t> codes;
    double us = 0;
};
// The chunk in the pieces `cut` gives, one after the other.
Out run(const Case& c, const std::vector<int>& cut, int reps = 0) {
    const size_t n = (size_t) c.T * c.HV * S;
    float *st = up(c.state), *hi = up(c.hist), *cw = up(c.conv), *g = up(c.gate), *b = up(c.beta), *ga = up(c.gamma);
    uint16_t *q = up(c.qkv), *z = up(c.z);
    uint16_t* y = nullptr;
    int8_t* codes = nullptr;
    float* sc = nullptr;
    void* work = nullptr;
    ck(cudaMalloc((void**) &y, n * 2), "malloc");
    ck(cudaMalloc((void**) &codes, n), "malloc");
    ck(cudaMalloc((void**) &sc, (size_t) c.T * 4), "malloc");
    ck(cudaMalloc(&work, k::gdn_work_bytes(c.T, c.HV)), "malloc");
    const auto call = [&](int t0, int t) {
        k::gdn_recurrence_bf16(st, hi, q + (size_t) t0 * c.C, cw, g + (size_t) t0 * c.HV, b + (size_t) t0 * c.HV, z + (size_t) t0 * c.HV * S, ga, EPS, work,
                               y + (size_t) t0 * c.HV * S, t, nullptr, k::GdnGate::Silu, nullptr, nullptr, nullptr, nullptr, c.HV,
                               codes + (size_t) t0 * c.HV * S, sc + t0);
    };
    Out o;
    int at = 0;
    for (const int t : cut) call(at, t), at += t;
    ck(cudaDeviceSynchronize(), "run");
    if (reps > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) call(0, c.T);
        ck(cudaDeviceSynchronize(), "bench");
        o.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    } else {
        o.y = down(y, n), o.state = down(st, c.state.size()), o.hist = down(hi, c.hist.size()), o.codes = down(codes, n), o.scale = down(sc, (size_t) c.T);
    }
    for (void* p : {(void*) st, (void*) hi, (void*) cw, (void*) g, (void*) b, (void*) ga, (void*) q, (void*) z, (void*) y, (void*) codes, (void*) sc, work}) cudaFree(p);
    return o;
}

struct Ref {
    std::vector<double> y, state;
};
Ref reference(const Case& c) {
    Ref r{std::vector<double>((size_t) c.T * c.HV * S), std::vector<double>(c.state.begin(), c.state.end())};
    const auto conv = [&](int t, int ch) {
        double s = 0;
        for (int i = 0; i < 4; ++i) {
            const int at = t - 3 + i;
            s += (double) c.conv[(size_t) ch * 4 + (size_t) i] * (at >= 0 ? bf(c.qkv[(size_t) at * c.C + (size_t) ch]) : c.hist[(size_t) (ch * 3 + at + 3)]);
        }
        return s / (1 + std::exp(-s));
    };
    std::vector<std::thread> th;
    for (int w = 0; w < 16; ++w)
        th.emplace_back([&, w] {
            for (int h = w; h < c.HV; h += 16) {
                double q[S], kk[S], v[S], p[S];
                const auto st = [&](int i, int j) -> double& { return r.state[((size_t) i * c.HV + (size_t) h) * S + (size_t) j]; };
                for (int t = 0; t < c.T; ++t) {
                    double nq = EPS, nk = EPS;
                    for (int i = 0; i < S; ++i) {
                        q[i] = conv(t, h % HK * S + i), kk[i] = conv(t, HK * S + h % HK * S + i), v[i] = conv(t, 2 * HK * S + h * S + i);
                        nq += q[i] * q[i], nk += kk[i] * kk[i];
                    }
                    const double g = std::exp((double) c.gate[(size_t) t * c.HV + (size_t) h]), be = c.beta[(size_t) t * c.HV + (size_t) h];
                    std::fill(p, p + S, 0.);
                    for (int i = 0; i < S; ++i) {
                        q[i] /= std::sqrt(nq), kk[i] /= std::sqrt(nk);
                        for (int j = 0; j < S; ++j) p[j] += kk[i] * (st(i, j) *= g);
                    }
                    double* y = &r.y[((size_t) t * c.HV + (size_t) h) * S];
                    for (int i = 0; i < S; ++i)
                        for (int j = 0; j < S; ++j) y[j] += q[i] * (st(i, j) += kk[i] * be * (v[j] - p[j]));
                    for (int j = 0; j < S; ++j) y[j] /= std::sqrt((double) S);
                }
            }
        });
    for (auto& t : th) t.join();
    return r;
}
template <typename A, typename F> double off(const std::vector<A>& a, const std::vector<double>& b, F f) {
    double e = 0, n = 0;
    for (size_t i = 0; i < b.size(); ++i) e += std::pow(f(a[i]) - b[i], 2), n += b[i] * b[i];
    return std::sqrt(e / n);
}

int failures = 0;
void check(int T, int HV, const std::vector<int>& cut) {
    const Case c = make(T, HV);
    const Out o = run(c, cut);
    const Ref r = reference(c);
    const double ey = off(o.y, r.y, [](uint16_t x) { return (double) bf(x); }), es = off(o.state, r.state, [](float x) { return (double) x; });
    bool hist = true;
    for (int ch = 0; ch < c.C; ++ch)
        for (int i = 0; i < 3; ++i) {
            const int t = T - 3 + i;
            hist = hist && o.hist[(size_t) (ch * 3 + i)] == (t >= 0 ? bf(c.qkv[(size_t) t * c.C + (size_t) ch]) : c.hist[(size_t) (ch * 3 + t + 3)]);
        }
    double e8 = 0;   // the closing norm of the rows the card wrote: each head over its rms, gamma, silu(z); in steps of the int8 row
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < HV; ++h) {
            const size_t at = ((size_t) t * HV + (size_t) h) * S;
            double ss = 0;
            for (int j = 0; j < S; ++j) ss += std::pow((double) bf(o.y[at + (size_t) j]), 2);
            for (int j = 0; j < S; ++j) {
                const double zv = bf(c.z[at + (size_t) j]), w = bf(o.y[at + (size_t) j]) / std::sqrt(ss / S + EPS) * c.gamma[(size_t) j] * zv / (1 + std::exp(-zv));
                e8 = std::max(e8, std::fabs(o.codes[at + (size_t) j] - w / o.scale[(size_t) t]));
            }
        }
    const bool ok = ey < 6e-3 && es < 6e-3 && hist && e8 < .77;
    failures += !ok;
    std::printf("%s %5d tokens, %d value heads, %d calls: rows %.2e, state %.2e of the rms from double, history %s, int8 rows within %.3f steps\n", ok ? "ok  " : "FAIL", T, HV,
                (int) cut.size(), ey, es, hist ? "exact" : "WRONG", e8);
}

}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const Case c = make(argc > 2 ? std::atoi(argv[2]) : 16384, 32);
        std::printf("%d tokens, 32 value heads: %.0f us a call\n", c.T, run(c, {c.T}, 30).us);
        return 0;
    }
    for (const int HV : {32, 48}) {
        for (const int T : {1, 2, 15, 16, 17, 160, 1000}) check(T, HV, {T});
        check(1000, HV, {1, 330, 2, 667});
    }
    std::printf(failures ? "%d failures\n" : "all ok\n", failures);
    return failures ? 1 : 0;
}
