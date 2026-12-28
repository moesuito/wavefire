// tests/kernels/dflash2_ops_parity.cpp - what a DFlash 2 block runs between its matrix products, at the two drafters' shapes
// (Qwen4-35B-A3B: 2048 wide, 16 / 2 heads, blocks of 8, causal; Muse Glimmer 1.5: 6656 wide, 32 / 8 heads, blocks of 16),
// with the arguments the drafters pass: the grouped convolution in its three forms, SwiGLU, the query and key preparation and
// the window attention.  Everything against double, on one block and on several conversations' blocks in one call; a block's
// bits must not depend on the blocks beside it, and nothing is written past the end.
//   dflash2_ops_parity [--bench]
#include "wavefire/kernels/dense_ops.hpp"
#include "wavefire/kernels/gqa_attn.hpp"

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

using namespace wavefire::kernels;

namespace {

int fails = 0;
bool bench = false;
cudaStream_t S = nullptr;
std::mt19937 rng(23);

void check(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void report(bool ok, const std::string& what, double v) {
    fails += !ok;
    std::printf("%s %s: %.3g\n", ok ? "ok  " : "FAIL", what.c_str(), v);
}
std::vector<float> randn(size_t n, float s) {
    std::normal_distribution<float> nd(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = nd(rng);
    return v;
}
std::vector<void*> owned;
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    check(cudaMalloc(&p, n * sizeof(T)), "malloc");
    owned.push_back(p);
    return p;
}
template <class T>
T* up(const std::vector<T>& v) {
    T* p = dev<T>(v.size());
    check(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    check(cudaStreamSynchronize(S), "sync");
    std::vector<T> v(n);
    check(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
void clear(void* p, size_t bytes) { check(cudaMemset(p, 0xff, bytes), "clear"); }
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
double from_f16(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    return (h & 0x8000 ? -1.0 : 1.0) * (e == 0 ? std::ldexp(m, -24) : std::ldexp(1024 + m, e - 25));
}
struct Err {   // over the values' own size
    double e = 0, ss = 0;
    size_t n = 0;
    void add(double got, double want) {
        const double d = std::fabs(got - want);
        if (!(d <= e)) e = d;
        ss += want * want, ++n;
    }
    double rel() const { return e / std::sqrt(ss / (double) n); }
};
void time_us(const char* what, const std::function<void()>& f) {
    double best = 1e9;
    for (int rep = 0; rep < 6; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 300; ++i) f();
        check(cudaStreamSynchronize(S), "bench");
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 300);
    }
    std::printf("     %-34s %6.1f us\n", what, best);
}

struct Shape {
    const char* name;
    int N, heads, kv, ff, block;
    bool causal, wide;   // wide: the attention layout that does not depend on the other blocks, even for one block
    double theta;
};
constexpr int HD = 128, G = 16, W = 2048;

void run(const Shape& sh, int blocks) {
    const int B = sh.block, T = B * blocks, N = sh.N, groups = N / G, LD = 4 * groups, F = sh.ff, H = sh.heads, KV = sh.kv;
    const std::string tag = std::string(sh.name) + ", " + std::to_string(blocks) + (blocks > 1 ? " blocks: " : " block: ");
    WindowSegs segs;
    segs.n = blocks;
    for (int k = 0; k <= blocks; ++k) segs.row0[k] = k * B;

    // ---- the convolution: base and dynamic taps on a row and the row before it in the same block
    const auto x = randn((size_t) T * N, 1.f), dyn = randn((size_t) T * LD, 0.3f), base = randn((size_t) 2 * N, 0.5f), r0 = randn((size_t) T * N, 1.f);
    const float *dx = up(x), *dd = up(dyn), *db = up(base);
    const size_t n = (size_t) T * N;
    float *y = dev<float>(n + N), *res = dev<float>(n + N);
    uint16_t* y16 = dev<uint16_t>(n + N);
    clear(y, (n + N) * 4), clear(y16, (n + N) * 2), clear(res, (n + N) * 4);
    check(cudaMemcpy(res, r0.data(), n * 4, cudaMemcpyHostToDevice), "upload");
    const float* dyn2 = dd + 2 * groups;   // the block's second convolution reads the second half of the taps
    dyn_conv2(dx, dyn2, LD, db, y, T, N, G, S, &segs);
    dyn_conv2_add(dx, dyn2, LD, db, res, T, N, G, S, &segs);
    dyn_conv2_bf16(dx, dyn2, LD, db, y16, T, N, G, S, &segs);
    {
        const auto a = down(y, n + N), b = down(res, n + N);
        const auto c = down(y16, n + N);
        Err e;
        long add = 0, half = 0, past = 0;
        for (int t = 0; t < T; ++t)
            for (int i = 0; i < N; ++i) {
                const float* dr = &dyn[(size_t) t * LD + 2 * groups];
                const size_t at = (size_t) t * N + i;
                double v = ((double) base[(size_t) i] + dr[i / G]) * x[at];
                if (t % B) v += ((double) base[(size_t) N + i] + dr[groups + i / G]) * x[at - N];
                e.add(a[at], v);
                add += std::fabs(b[at] - ((double) r0[at] + v)) > 1e-6 * (1 + std::fabs(r0[at]) + std::fabs(v));
                half += c[at] != to_bf16(a[at]);
            }
        for (size_t i = n; i < n + N; ++i) past += !std::isnan(a[i]) + !std::isnan(b[i]) + (c[i] != 0xffff);
        report(e.rel() < 2e-6, tag + "convolution against double, worst error over the rms", e.rel());
        report(add == 0, tag + "convolution added to the residual, values off", (double) add);
        report(half == 0, tag + "convolution's BF16 rows that are not its FP32 rows rounded", (double) half);
        report(past == 0, tag + "convolution, values written past the end", (double) past);
        long moved = 0;
        for (int k = 0; k < blocks; ++k) {   // each block alone
            WindowSegs one;
            one.n = 1, one.row0[1] = B;
            dyn_conv2_bf16(dx + (size_t) k * B * N, dyn2 + (size_t) k * B * LD, LD, db, y16, B, N, G, S, &one);
            const auto o = down(y16, (size_t) B * N);
            moved += std::memcmp(o.data(), &c[(size_t) k * B * N], o.size() * 2) != 0;
        }
        report(moved == 0, tag + "convolution, blocks that are not the bits they have alone", (double) moved);
    }

    // ---- SwiGLU into BF16 rows
    const auto g = randn((size_t) T * F, 2.f), u = randn((size_t) T * F, 1.f);
    const float *dg = up(g), *du = up(u);
    uint16_t* h16 = dev<uint16_t>((size_t) (T + 1) * F);
    clear(h16, (size_t) (T + 1) * F * 2);
    swiglu_bf16(dg, du, h16, T, F, F, S);
    {
        const auto h = down(h16, (size_t) (T + 1) * F);
        double e = 0;
        long past = 0;
        for (size_t i = 0; i < (size_t) T * F; ++i) {
            const double want = g[i] / (1.0 + std::exp(-(double) g[i])) * u[i], d = std::fabs(from_bf16(h[i]) - want) / std::max(std::fabs(want), 1e-30);
            if (!(d <= e)) e = d;
        }
        for (size_t i = (size_t) T * F; i < h.size(); ++i) past += h[i] != 0xffff;
        report(e < 0.00392, tag + "SwiGLU against double, worst relative error (BF16 rounds by 0.0039)", e);
        report(past == 0, tag + "SwiGLU, values written past the end", (double) past);
    }

    // ---- queries and keys: a norm a head, the rotation, and K and V as FP16 in each conversation's ring
    const int cap = W + 2 * B;
    RopeSpec rope;
    rope.rot = HD;
    rope.theta = (float) sh.theta;
    const size_t cell = (size_t) KV * HD;
    const auto q = randn((size_t) T * H * HD, 3.f), k = randn((size_t) T * cell, 3.f), v = randn((size_t) T * cell, 1.f);
    auto qn = randn(HD, 0.1f), kn = randn(HD, 0.1f);
    for (auto* w : {&qn, &kn})
        for (auto& z : *w) z += 1.f;
    std::vector<int32_t> start((size_t) blocks), pos3((size_t) T * 3);   // a short context, a full window and rings that wrap inside the block
    const int32_t starts[] = {40, 5000, cap * 3 - B / 2, 130000, 1, cap - 1, 2047, 9000};
    for (int b = 0; b < blocks; ++b) {
        start[(size_t) b] = starts[(b + (blocks == 1)) % 8];
        for (int t = 0; t < B; ++t)
            for (int a = 0; a < 3; ++a) pos3[(size_t) (b * B + t) * 3 + a] = start[(size_t) b] + t;
    }
    std::vector<uint16_t> ring((size_t) cap * cell * 2 * blocks);
    for (auto& z : ring) z = (uint16_t) ((rng() & 0x83ff) | ((12 + rng() % 4) << 10));   // +-0.125 to 2
    uint16_t* dring = up(ring);
    const float *dq = up(q), *dk = up(k), *dv = up(v), *dqn = up(qn), *dkn = up(kn);
    const int32_t* dpos = up(pos3);
    float* qo = dev<float>((size_t) (T + 1) * H * HD);
    clear(qo, (size_t) (T + 1) * H * HD * 4);
    const auto kc = [&](int b) { return dring + (size_t) b * 2 * cap * cell; };
    PrepSegs ps;
    ps.n = blocks;
    for (int b = 0; b <= blocks; ++b) ps.row0[b] = b * B;
    for (int b = 0; b < blocks; ++b) ps.kc[b] = kc(b), ps.vc[b] = kc(b) + (size_t) cap * cell, ps.cell0[b] = dpos + (size_t) b * B * 3;
    const auto prepare = [&] { attn_qk_prepare_segs(dq, dk, dv, dqn, dkn, 1e-6f, rope, dpos, H, KV, qo, ps, S, HD, false, cap); };
    prepare();
    auto want_ring = std::vector<double>(ring.size());
    for (size_t i = 0; i < ring.size(); ++i) want_ring[i] = from_f16(ring[i]);
    {
        const auto got = down(qo, (size_t) (T + 1) * H * HD);
        const auto gr = down(dring, ring.size());
        const auto turned = [&](const float* z, const std::vector<float>& w, int32_t p) {
            double ss = 0, o[HD];
            for (int d = 0; d < HD; ++d) ss += (double) z[d] * z[d];
            const double inv = 1.0 / std::sqrt(ss / HD + 1e-6);
            for (int d = 0; d < HD; ++d) o[d] = z[d] * inv * w[(size_t) d];
            std::vector<double> r(HD);
            for (int i = 0; i < HD / 2; ++i) {
                const double a = p * (double) (float) std::pow((double) rope.theta, -2.0 * i / HD), c = std::cos(a), s = std::sin(a);
                r[(size_t) i] = o[i] * c - o[i + HD / 2] * s, r[(size_t) i + HD / 2] = o[i + HD / 2] * c + o[i] * s;
            }
            return r;
        };
        double eq = 0, ek = 0;
        long bad_v = 0, touched = 0, past = 0;
        std::vector<char> written(ring.size(), 0);
        for (int t = 0; t < T; ++t) {
            const int b = t / B;
            const int32_t p = start[(size_t) b] + t % B;
            // an angle of p radians is a float: its rounding alone is p * 6e-8
            const double room = 1.0 + p * 0.2;
            for (int j = 0; j < H; ++j) {
                const auto r = turned(&q[((size_t) t * H + j) * HD], qn, p);
                for (int d = 0; d < HD; ++d) eq = std::max(eq, std::fabs(got[((size_t) t * H + j) * HD + d] - r[(size_t) d]) / room);
            }
            const size_t row = (size_t) b * 2 * cap * cell + (size_t) (p % cap) * cell;
            for (int j = 0; j < KV; ++j) {
                const auto r = turned(&k[((size_t) t * KV + j) * HD], kn, p);
                for (int d = 0; d < HD; ++d) {
                    const size_t ak = row + (size_t) j * HD + d, av = ak + (size_t) cap * cell;
                    ek = std::max(ek, std::max(0.0, std::fabs(from_f16(gr[ak]) - r[(size_t) d]) - std::fabs(r[(size_t) d]) * 0.00049) / room);
                    const double vv = v[((size_t) t * KV + j) * HD + d];
                    bad_v += std::fabs(from_f16(gr[av]) - vv) > std::fabs(vv) * 0.00049 + 3e-8;
                    written[ak] = written[av] = 1;
                    want_ring[ak] = from_f16(gr[ak]), want_ring[av] = from_f16(gr[av]);
                }
            }
        }
        for (size_t i = 0; i < ring.size(); ++i) touched += !written[i] && gr[i] != ring[i];
        for (size_t i = (size_t) T * H * HD; i < got.size(); ++i) past += !std::isnan(got[i]);
        report(eq < 2e-6, tag + "queries against double, worst error over 1 + position / 5", eq);
        report(ek < 2e-6, tag + "keys against double past FP16's rounding, likewise", ek);
        report(bad_v == 0, tag + "values that are not theirs rounded to FP16", (double) bad_v);
        report(touched + past == 0, tag + "cells or rows written outside the block", (double) (touched + past));
    }

    // ---- the attention over each ring, the block's own rows included
    const int64_t cells = cap;
    float* scr = dev<float>(gqa_decode_scratch_floats(cells + B, T, H, HD));
    float* out = dev<float>((size_t) (T + 1) * H * HD);
    uint16_t* out16 = dev<uint16_t>((size_t) (T + 1) * H * HD);
    std::vector<GqaWindowSeg> gs((size_t) blocks);
    for (int b = 0; b < blocks; ++b) {
        GqaWindowSeg& a = gs[(size_t) b];
        a.k_cache = kc(b), a.v_cache = kc(b) + (size_t) cap * cell;
        a.pos0 = start[(size_t) b], a.T = B, a.hi = a.pos0 + B, a.window = W, a.cap = cap, a.causal = sh.causal;
    }
    const bool wide = sh.wide || blocks > 1;   // as the drafters ask
    const auto attend = [&](const GqaWindowSeg* s, int count, const float* qq) {
        gqa_window_attn_segs(qq, H, KV, HD, s, count, scr, cells, out, S, wide, out16);
    };
    clear(out, (size_t) (T + 1) * H * HD * 4), clear(out16, (size_t) (T + 1) * H * HD * 2);
    attend(gs.data(), blocks, qo);
    {
        const auto got = down(out, (size_t) (T + 1) * H * HD), qv = down(qo, (size_t) T * H * HD);
        const auto got16 = down(out16, (size_t) (T + 1) * H * HD);
        Err e;
        long half = 0, past = 0, moved = 0;
        for (int t = 0; t < T; ++t) {
            const int b = t / B;
            const int64_t p = start[(size_t) b] + t % B, lo = std::max<int64_t>(0, p - W + 1), hi = sh.causal ? p + 1 : start[(size_t) b] + B;
            const double *ks = &want_ring[(size_t) b * 2 * cap * cell], *vs = ks + (size_t) cap * cell;
            for (int j = 0; j < H; j += H / 8) {
                const int kh = j / (H / KV);
                const float* qr = &qv[((size_t) t * H + j) * HD];
                std::vector<double> sc((size_t) (hi - lo));
                double top = -1e300, z = 0, o[HD] = {};
                for (int64_t c = lo; c < hi; ++c) {
                    const double* kr = ks + ((size_t) (c % cap) * KV + kh) * HD;
                    double dot = 0;
                    for (int d = 0; d < HD; ++d) dot += qr[d] * kr[d];
                    sc[(size_t) (c - lo)] = dot / std::sqrt((double) HD);
                    top = std::max(top, sc[(size_t) (c - lo)]);
                }
                for (int64_t c = lo; c < hi; ++c) {
                    const double w = std::exp(sc[(size_t) (c - lo)] - top), *vr = vs + ((size_t) (c % cap) * KV + kh) * HD;
                    z += w;
                    for (int d = 0; d < HD; ++d) o[d] += w * vr[d];
                }
                for (int d = 0; d < HD; ++d) e.add(got[((size_t) t * H + j) * HD + d], o[d] / z);
            }
        }
        for (size_t i = 0; i < (size_t) T * H * HD; ++i) half += got16[i] != to_bf16(got[i]);
        for (size_t i = (size_t) T * H * HD; i < got.size(); ++i) past += !std::isnan(got[i]) + (got16[i] != 0xffff);
        for (int b = 0; b < blocks; ++b) {
            attend(&gs[(size_t) b], 1, qo + (size_t) b * B * H * HD);
            const auto o = down(out, (size_t) B * H * HD);
            moved += std::memcmp(o.data(), &got[(size_t) b * B * H * HD], o.size() * 4) != 0;
        }
        report(e.rel() < 5e-3, tag + "attention against double, worst error over the rms", e.rel());   // FP16 weights in P V
        report(half == 0, tag + "attention's BF16 rows that are not its FP32 rows rounded", (double) half);
        report(moved == 0, tag + "attention, blocks that are not the bits they have alone", (double) moved);
        report(past == 0, tag + "attention, values written past the end", (double) past);
    }
    if (bench) {
        time_us("convolution, BF16 rows", [&] { dyn_conv2_bf16(dx, dyn2, LD, db, y16, T, N, G, S, &segs); });
        time_us("convolution, added", [&] { dyn_conv2_add(dx, dyn2, LD, db, res, T, N, G, S, &segs); });
        time_us("SwiGLU", [&] { swiglu_bf16(dg, du, h16, T, F, F, S); });
        time_us("queries and keys", prepare);
        time_us("attention", [&] { attend(gs.data(), blocks, qo); });
    }
    for (void* p : owned) cudaFree(p);
    owned.clear();
}

}  // namespace

int main(int argc, char** argv) {
    bench = argc > 1 && std::string(argv[1]) == "--bench";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    check(cudaStreamCreate(&S), "stream");
    gqa_warmup();
    for (const Shape& sh : {Shape{"Qwen4", 2048, 16, 2, 6144, 8, true, false, 1e7}, Shape{"Muse", 6656, 32, 8, 19968, 16, false, true, 5e5}})
        for (const int blocks : {1, 2, 5}) run(sh, blocks);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
