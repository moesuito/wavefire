// tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp - the FP8 hyper-connection read (hc_fp8_mix_read) at its 2048-wide
// shape on random E4M3 copies: every token's outputs (R_out, mixed, inject_out and mixed's q8_1 rows) have the same bits
// at every window width 1..16 as in the widest window, with the block output given as a row and as the routed experts'
// parts; the widest window is also checked against double.  Prints a checksum of all outputs, so two builds compare by
// it.  --bench times the read a decode window makes.
//
//     build/hc_fp8_mix_parity [--bench]
#include "wavefire/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <wavefire/gpu/runtime.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace K = wavefire::kernels;

namespace {
constexpr int H = 2048, S = 4, KT = H * S, R = 256, TM = 16, CK = 3, QB = 36;   // QB: a q8_1 block

template <class V>
V* upload(const std::vector<V>& v) {
    V* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(V));
    cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return d;
}

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Out {
    std::vector<float> r, mixed, inj;
    std::vector<uint8_t> xq;
};

float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double e4m3(uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    const double v = e == 0 ? std::ldexp(m, -9) : std::ldexp(8 + m, e - 10);
    return c & 0x80 ? -v : v;
}
double half(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h & 0x8000 ? -1 : 1) * (e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25));
}
double to_half(double x) {   // a normal value to fp16's eleven bits, to nearest even
    int e;
    const double m = std::frexp(x, &e);
    return std::ldexp(std::nearbyint(std::ldexp(m, 11)), e - 11);
}
double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }
}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    std::mt19937 rng(7u);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& b : c) b = (uint8_t) (rng() & 0x7f) % 0x78 | ((rng() & 1) << 7);   // finite E4M3 codes
        return c;
    };
    auto scales = [&](size_t n) {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = bf16(0.002f + 0.001f * (rng() % 8));
        return s;
    };
    auto floats = [&](size_t n, float sd) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * sd;
        return v;
    };
    const std::vector<uint8_t> dc = codes((size_t) R * KT), uc = codes((size_t) KT * R);
    const std::vector<uint16_t> ds = scales(R), us = scales(KT);
    uint8_t *d_dc = upload(dc), *d_uc = upload(uc);
    uint16_t *d_ds = upload(ds), *d_us = upload(us);
    // the registry keys copies by the BF16 matrices' addresses: two distinct tokens
    uint16_t *w_down = nullptr, *w_up = nullptr;
    cudaMalloc(&w_down, 256);
    cudaMalloc(&w_up, 256);
    K::hc_fp8_mix_register(w_down, d_dc, d_ds);
    K::hc_fp8_mix_register(w_up, d_uc, d_us);
    std::vector<uint16_t> wi((size_t) S * KT);
    for (auto& v : wi) v = bf16(nd(rng) * 0.02f);
    const std::vector<float> Rin = floats((size_t) TM * KT, 1.f), bo = floats((size_t) TM * H, 1.f),
                             parts = floats((size_t) TM * CK * H, 1.f), cw = floats((size_t) TM * CK, 0.5f),
                             sh = floats((size_t) TM * H, 1.f), inj = floats((size_t) TM * S, 1.f);
    std::vector<float> gain(KT);
    for (auto& g : gain) g = 1.f + nd(rng) * 0.1f;
    float *d_R = upload(Rin), *d_bo = upload(bo), *d_parts = upload(parts), *d_cw = upload(cw), *d_sh = upload(sh),
          *d_inj = upload(inj), *d_gain = upload(gain);
    uint16_t* d_wi = upload(wi);
    float *d_Ro = nullptr, *d_mixed = nullptr, *d_io = nullptr;
    cudaMalloc(&d_Ro, (size_t) TM * KT * 4);
    cudaMalloc(&d_mixed, (size_t) TM * H * 4);
    cudaMalloc(&d_io, (size_t) TM * S * 4);
    uint8_t* d_xq = nullptr;
    cudaMalloc(&d_xq, (size_t) TM * H / 32 * QB);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);

    auto args = [&](int T, int mode, bool inject) {
        K::HcFusedArgs a;
        a.T = T;
        a.n_embd = H;
        a.R = d_R;
        a.R_out = d_Ro;
        a.apply = mode != 0;
        a.bo_prev = mode == 1 ? d_bo : nullptr;
        a.c_parts = mode == 2 ? d_parts : nullptr;
        a.c_w = mode == 2 ? d_cw : nullptr;
        a.c_shared = mode == 2 ? d_sh : nullptr;
        a.c_k = mode == 2 ? CK : 0;
        a.inj_prev = mode != 0 ? d_inj : nullptr;
        a.w_norm = d_gain;
        a.w_down = w_down;
        a.w_up = w_up;
        a.w_inject = inject ? d_wi : nullptr;
        a.inject_out = inject ? d_io : nullptr;
        a.mixed = d_mixed;
        a.xq = d_xq;
        return a;
    };
    if (bench) {
        for (int T : {1, 2, 4, 6, 8, 9, 12, 16}) {
            const K::HcFusedArgs a = args(T, 1, true);
            double best = 1e9;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 300; ++i) K::hc_fp8_mix_read(a, st);
                cudaStreamSynchronize(st);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 300);
            }
            std::printf("T %2d: %.1f us\n", T, best);
        }
        return 0;
    }
    auto run = [&](int T, int mode, bool inject) {
        const K::HcFusedArgs a = args(T, mode, inject);
        cudaMemset(d_Ro, 0, (size_t) TM * KT * 4);
        cudaMemset(d_mixed, 0, (size_t) TM * H * 4);
        cudaMemset(d_io, 0, (size_t) TM * S * 4);
        cudaMemset(d_xq, 0xff, (size_t) TM * H / 32 * QB);
        if (!K::hc_fp8_mix_read(a, st)) {
            std::printf("hc_fp8_mix_parity: no copy\n");
            std::exit(1);
        }
        cudaDeviceSynchronize();
        Out o;
        o.r.resize((size_t) TM * KT);
        o.mixed.resize((size_t) TM * H);
        o.inj.resize((size_t) TM * S);
        cudaMemcpy(o.r.data(), d_Ro, o.r.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.mixed.data(), d_mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.inj.data(), d_io, o.inj.size() * 4, cudaMemcpyDeviceToHost);
        o.xq.resize((size_t) TM * H / 32 * QB);
        cudaMemcpy(o.xq.data(), d_xq, o.xq.size(), cudaMemcpyDeviceToHost);
        return o;
    };
    uint64_t sum = 1469598103934665603ull;
    auto mix = [&](const std::vector<float>& v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            sum = (sum ^ u) * 1099511628211ull;
        }
    };
    // the widest window against double: the norm's rows rounded to BF16 and the low-rank rows to half as the kernel does
    double e_mixed = 0, e_inj = 0, e_xq = 0;
    auto against_double = [&](const Out& o, int mode, bool inject) {
        std::vector<double> dw((size_t) R * KT), uw((size_t) KT * R);
        for (size_t i = 0; i < dw.size(); ++i) dw[i] = e4m3(dc[i]), uw[i] = e4m3(uc[i]);
        for (const int t : {0, 7, 8, TM - 1}) {
            std::vector<double> x((size_t) KT), want((size_t) H, 0.0);
            for (int s = 0; s < S; ++s) {
                const double g = mode == 0 ? 0.0 : 2.0 * sigmoid(inj[(size_t) t * S + s] * 0.25);
                double ss = 0;
                for (int i = 0; i < H; ++i) {
                    double b = mode == 1 ? bo[(size_t) t * H + i] : 0.0;
                    if (mode == 2) {
                        for (int j = 0; j < CK; ++j) b += (double) cw[(size_t) t * CK + j] * parts[((size_t) t * CK + j) * H + i];
                        b += sh[(size_t) t * H + i];
                    }
                    double& v = x[(size_t) s * H + i];
                    v = Rin[(size_t) t * KT + s * H + i] + g * b;
                    ss += v * v;
                }
                const double inv = 1.0 / std::sqrt(ss / H + 1e-6);
                for (int i = 0; i < H; ++i) {
                    double& v = x[(size_t) s * H + i];
                    v = from_bf16(bf16((float) (v * inv * gain[(size_t) s * H + i])));
                }
            }
            std::vector<double> lo((size_t) R);
            for (int d = 0; d < R; ++d) {
                double a = 0;
                for (int k = 0; k < KT; ++k) a += dw[(size_t) d * KT + k] * x[k];
                a *= from_bf16(ds[d]) * 0.25;
                lo[d] = to_half(a * sigmoid(a));
            }
            for (int k = 0; k < KT; ++k) {
                double a = 0;
                for (int d = 0; d < R; ++d) a += uw[(size_t) k * R + d] * lo[d];
                want[k % H] += 0.25 * x[k] * sigmoid(a * from_bf16(us[k]));
            }
            double rms = 0;
            for (double v : want) rms += v * v;
            rms = std::sqrt(rms / H);
            for (int i = 0; i < H; ++i) {
                const double e = std::fabs(o.mixed[(size_t) t * H + i] - want[i]) / rms;
                if (!(e <= e_mixed)) e_mixed = e;
                const uint8_t* q = &o.xq[((size_t) t * H + i) / 32 * QB];
                uint16_t h;
                std::memcpy(&h, q, 2);
                const double f = std::fabs((int8_t) q[4 + i % 32] - o.mixed[(size_t) t * H + i] / half(h));   // in steps: 0.5 is rounding
                if (!(f <= e_xq)) e_xq = f;
            }
            for (int s = 0; inject && s < S; ++s) {
                double a = 0;
                for (int k = 0; k < KT; ++k) a += (double) from_bf16(wi[(size_t) s * KT + k]) * x[k];
                const double e = std::fabs(o.inj[(size_t) t * S + s] - a);
                if (!(e <= e_inj)) e_inj = e;
            }
        }
    };
    int bad = 0;
    for (int mode = 0; mode < 3; ++mode)
        for (int inject = 0; inject < 2; ++inject) {
            const Out wide = run(TM, mode, inject != 0);
            against_double(wide, mode, inject != 0);
            for (int T = 1; T <= TM; ++T) {
                const Out o = run(T, mode, inject != 0);
                mix(o.r, (size_t) T * KT);
                mix(o.mixed, (size_t) T * H);
                if (inject) mix(o.inj, (size_t) T * S);
                for (size_t i = 0; i < (size_t) T * H / 32 * QB; ++i) sum = (sum ^ o.xq[i]) * 1099511628211ull;
                for (size_t i = (size_t) T * H / 32 * QB; i < o.xq.size(); ++i) bad += o.xq[i] != 0xff;   // past the window
                for (int t = 0; t < T; ++t) {
                    bad += std::memcmp(&o.r[(size_t) t * KT], &wide.r[(size_t) t * KT], KT * 4) != 0;
                    bad += std::memcmp(&o.mixed[(size_t) t * H], &wide.mixed[(size_t) t * H], H * 4) != 0;
                    bad += std::memcmp(&o.xq[(size_t) t * H / 32 * QB], &wide.xq[(size_t) t * H / 32 * QB], H / 32 * QB) != 0;
                    if (inject) bad += std::memcmp(&o.inj[(size_t) t * S], &wide.inj[(size_t) t * S], S * 4) != 0;
                }
            }
        }
    std::printf("hc_fp8_mix_parity: %d window/token mismatches (must be 0), checksum %016llx\n", bad,
                (unsigned long long) sum);
    // an int8 step is rounded to fp16 after the codes are taken, which moves the largest codes by up to 0.06 of a step
    const bool close = e_mixed < 5e-3 && e_inj < 1e-3 && e_xq < 0.57;
    std::printf("against double: mixed %.3g of the rms, inject %.3g, int8 rows %.4f steps%s\n", e_mixed, e_inj, e_xq,
                close ? "" : " - TOO FAR");
    return bad == 0 && close ? 0 : 1;
}
