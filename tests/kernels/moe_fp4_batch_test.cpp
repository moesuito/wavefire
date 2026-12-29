// tests/kernels/moe_fp4_batch_test.cpp - a prompt's NVFP4 experts (fp4::run_batch) at the widths of Qwen4-35B-A3B, 256 experts in
// batches of at most fp4::kMaxBatch. Synthetic experts: every code, scales from 2^-6 to 2^8. Each check fails the test:
//   - the blocks of plan_blocks against a count;
//   - the tokens' codes and scales, bitwise, against E4M3 to nearest even under the row's power of two;
//   - the SwiGLU rows against double on those codes, within E4M3's rounding;
//   - the down rows against double on the SwiGLU rows the card wrote, within BF16's;
//   - a zero token gives zero rows, and nothing is written past the last row;
//   - a token's rows are the same bits when a second routing moves them to other blocks, neighbours and batches.
// It also prints how far the output is from the same experts without any rounding of the activations, beside NVFP4 activations.
// --bench: a 16,739-token layer, us. Exit 77 without a GPU.
#include "wavefire/prefill/moe_fp4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
namespace fp4 = wavefire::prefill::fp4;

constexpr int N = 2048, FF = 512, E = 256, TOPK = 8, SEG = 32;
constexpr size_t GU_ROW = (size_t) N / 64 * 36, D_ROW = (size_t) FF / 64 * 36;
constexpr size_t UP_OFF = GU_ROW * FF, DOWN_OFF = 2 * UP_OFF, TAIL_OFF = DOWN_OFF + D_ROW * N;
constexpr size_t STRIDE = (TAIL_OFF + 16 + 255) / 256 * 256;
constexpr int64_t GUARD = 64;   // rows past the last that must stay untouched

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_fp4_batch_test: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, std::max<size_t>(n, 16)), "cudaMalloc"); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};
template <typename T> void up(const Dev& d, const std::vector<T>& v) {
    ck(cudaMemcpy(d.p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template <typename T> std::vector<T> down(const Dev& d, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), d.p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}

template <typename F> void parallel(int n, F f) {
    const int nt = (int) std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t)
        th.emplace_back([&, t] { for (int i = t; i < n; i += nt) f(i); });
    for (auto& x : th) x.join();
}

int failures = 0;
std::mutex fail_mu;
void fail(const std::string& what) {
    std::lock_guard<std::mutex> lk(fail_mu);
    if (++failures <= 20) std::printf("  FAIL %s\n", what.c_str());
}

float bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// E4M3: a magnitude code's value, and the nearest code, ties to the even one, at most 448.
float e4m3_value(int c) {
    const int e = c >> 3, m = c & 7;
    return e == 0 ? std::ldexp((float) m, -9) : std::ldexp(1.f + (float) m / 8.f, e - 7);
}
float e4m3_signed(uint8_t c) { return c & 128 ? -e4m3_value(c & 127) : e4m3_value(c); }
int e4m3_code(float v) {
    static const std::array<float, 127> tab = [] {
        std::array<float, 127> t{};
        for (int c = 0; c < 127; ++c) t[(size_t) c] = e4m3_value(c);
        return t;
    }();
    if (v >= 448.f) return 126;
    const int hi = (int) (std::lower_bound(tab.begin(), tab.end(), v) - tab.begin());
    if (hi == 0 || tab[(size_t) hi] == v) return hi;
    const float mid = .5f * (tab[(size_t) hi - 1] + tab[(size_t) hi]);
    return v < mid ? hi - 1 : v > mid ? hi : hi & 1 ? hi - 1 : hi;
}
constexpr float kE2m1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// The exponent that brings a largest magnitude to 448 or less.
int range_exponent(float amax) {
    int e = 0;
    if (amax > 0.f) (void) std::frexp(amax / 448.f, &e), e -= std::ldexp(.5f, e) == amax / 448.f ? 1 : 0;
    return e;
}

// A row the way NVFP4 would round it (a UE4M3 scale each 16 values, E2M1 codes), for the comparison of precision.
std::vector<double> nvfp4_row(const double* x, int n) {
    std::vector<double> q((size_t) n);
    double amax = 0;
    for (int i = 0; i < n; ++i) amax = std::max(amax, std::fabs(x[i]));
    const double g = amax / (6 * 448);
    for (int b = 0; b < n && g > 0; b += 16) {
        double m = 0;
        for (int j = 0; j < 16; ++j) m = std::max(m, std::fabs(x[b + j]));
        const double s = e4m3_value(e4m3_code((float) (m / g / 6))) * g;
        for (int j = 0; j < 16 && s > 0; ++j) {
            const double a = std::fabs(x[b + j]) / s;
            int c = 0;
            while (c < 7 && a > .5 * (kE2m1[c] + kE2m1[c + 1])) ++c;
            q[(size_t) (b + j)] = std::copysign(kE2m1[c] * s, x[b + j]);
        }
    }
    return q;
}

// 256 expert blobs [gate | up | down | 16-byte tail {s_gate, s_up, s_down, 0}], STRIDE bytes apart
std::vector<uint8_t> make_blobs(uint32_t seed) {
    std::vector<uint8_t> b((size_t) E * STRIDE, 0);
    parallel(E, [&](int e) {
        std::mt19937 rng(seed + (uint32_t) e);
        uint8_t* p = b.data() + (size_t) e * STRIDE;
        auto fill = [&](uint8_t* dst, size_t bytes) {   // per 64 values: 4 UE4M3 scales (2^-6 to 2^8), 32 code bytes
            for (size_t o = 0; o < bytes; o += 36) {
                for (int s = 0; s < 4; ++s) {
                    const uint32_t ex = 1u + rng() % 14u, m = rng() % 8u;
                    dst[o + (size_t) s] = (uint8_t) (ex << 3 | m);
                }
                for (int c = 4; c < 36; ++c) dst[o + (size_t) c] = (uint8_t) rng();
            }
        };
        fill(p, DOWN_OFF);
        fill(p + DOWN_OFF, D_ROW * N);
        std::uniform_real_distribution<float> ts(1e-5f, 1e-4f);
        float tail[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < 3; ++i) tail[i] = ts(rng);
        std::memcpy(p + TAIL_OFF, tail, 16);
    });
    return b;
}

struct Routing {
    int T = 0;
    std::vector<int32_t> bounds, ids;   // E + 1 row bounds; row -> token
    std::vector<int> batches;           // experts a batch, in order
    int64_t rows() const { return bounds[(size_t) E]; }
};
Routing from_lists(int T, const std::vector<std::vector<int32_t>>& lists, std::vector<int> batches) {
    Routing r;
    r.T = T;
    r.batches = std::move(batches);
    r.bounds.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) {
        r.bounds[(size_t) e + 1] = r.bounds[(size_t) e] + (int32_t) lists[(size_t) e].size();
        r.ids.insert(r.ids.end(), lists[(size_t) e].begin(), lists[(size_t) e].end());
    }
    return r;
}

// tokens drawn from a normal times 2^U(-6, 3) per 16 values; token 0 is zero, token 1 has every other block zero,
// token 2 is small with one large block, token 3 is large
std::vector<float> make_tokens(int T, std::mt19937& rng) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ex(-6.0f, 3.0f);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < N; c += 16) {
            const float m = std::exp2(ex(rng));
            for (int j = 0; j < 16; ++j) x[(size_t) t * N + (size_t) (c + j)] = nd(rng) * m;
        }
    std::fill(x.begin(), x.begin() + N, 0.0f);
    for (int c = 0; c < N; c += 32) std::fill(x.begin() + N + c, x.begin() + N + c + 16, 0.0f);
    for (int c = 0; c < N; ++c) x[(size_t) 2 * N + (size_t) c] *= c / 16 == 5 ? 1e3f : 1e-6f;
    for (int c = 0; c < N; ++c) x[(size_t) 3 * N + (size_t) c] *= 1e4f;
    return x;
}

// Edge counts at named experts (empty, one row, tile and block boundaries, the batch boundary), small ones elsewhere.
// Every expert of four or more rows reads tokens 0-3.  `moved`: each expert's rows reversed and rotated, other batches.
std::vector<std::vector<int32_t>> edge_lists(int T, std::mt19937& rng) {
    std::vector<int> cnt((size_t) E);
    for (int e = 0; e < E; ++e) cnt[(size_t) e] = (int) (rng() % 41u);
    const int named[][2] = {{0, 0},     {1, 1},     {2, 2},     {3, 63},    {4, 64},    {5, 65},    {6, 191},
                            {7, 192},   {8, 193},   {9, 383},   {10, 384},  {11, 385},  {126, 400}, {127, 577},
                            {128, 0},   {129, 1200}, {130, 129}, {254, 128}, {255, 191}};
    for (const auto& nc : named) cnt[(size_t) nc[0]] = std::min(nc[1], T);
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<int32_t> pool((size_t) T);
    for (int e = 0; e < E; ++e) {
        const int c = cnt[(size_t) e];
        std::vector<int32_t>& l = lists[(size_t) e];
        for (int t = 0; t < std::min(c, 4); ++t) l.push_back(t);
        for (int t = 0; t < T; ++t) pool[(size_t) t] = t;
        for (int i = 4; i < c; ++i) {   // a partial shuffle of tokens 4..T-1
            const int k = i + (int) (rng() % (uint32_t) (T - i));
            std::swap(pool[(size_t) i], pool[(size_t) k]);
            l.push_back(pool[(size_t) i]);
        }
        std::sort(l.begin(), l.end());
    }
    return lists;
}
std::vector<std::vector<int32_t>> moved(std::vector<std::vector<int32_t>> lists) {
    for (auto& l : lists) {
        std::reverse(l.begin(), l.end());
        if (!l.empty()) std::rotate(l.begin(), l.begin() + (std::ptrdiff_t) (l.size() / 3), l.end());
    }
    return lists;
}

// the read: each token's top 8 of 256 experts by weighted random keys (expert weights e^(0.6 N)), rows in token order
Routing read_routing(int T, std::mt19937& rng) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> u(1e-12, 1.0);
    std::vector<double> w((size_t) E);
    for (auto& v : w) v = std::exp(0.6 * nd(rng));
    std::vector<std::vector<int32_t>> lists((size_t) E);
    std::vector<std::pair<double, int>> key((size_t) E);
    for (int t = 0; t < T; ++t) {
        for (int e = 0; e < E; ++e) key[(size_t) e] = {std::log(u(rng)) / w[(size_t) e], e};
        std::partial_sort(key.begin(), key.begin() + TOPK, key.end(), [](auto a, auto b) { return a.first > b.first; });
        for (int k = 0; k < TOPK; ++k) lists[(size_t) key[(size_t) k].second].push_back(t);
    }
    return from_lists(T, lists, {fp4::kMaxBatch, E - fp4::kMaxBatch});
}

// `rows` NVFP4 rows of `cols` values as they are, or as the kernels read them: E4M3 over 8, a scale under 2^-3 as zero. Half of
// a scale under 2^-2 takes the code 8 below the scale's, a subnormal one: off by 2^-7 where the largest weight is 336.
std::vector<float> weights(const uint8_t* p, int rows, int cols, bool as_read) {
    std::vector<float> w((size_t) rows * (size_t) cols);
    for (size_t b = 0; b < w.size() / 64; ++b)
        for (int i = 0; i < 64; ++i) {
            const uint8_t* q = p + b * 36;
            const int sb = q[i / 16] & 127, c = q[4 + i / 16 * 8 + (i & 7)] >> (i & 8 ? 4 : 0) & 15;
            float v = e4m3_value(sb) * kE2m1[c & 7];
            if (as_read) v = sb < 32 ? 0.f : (c & 7) == 1 ? e4m3_value(sb - 32) * 8.f : e4m3_value(e4m3_code(v / 8.f)) * 8.f;
            w[b * 64 + (size_t) i] = c & 8 ? -v : v;
        }
    return w;
}

struct Run {
    std::vector<int32_t> blk_off;
    std::vector<uint8_t> x8, h8, h_exp;
    std::vector<float> x_scale;
    std::vector<uint16_t> out;
    bool guard_ok = true;
    double us = 0;
};

Run run_layer(const Routing& R, const Dev& x, const Dev& blobs, int reps = 0) {
    const int64_t rows = R.rows();
    const size_t hb = fp4::batch_h_bytes(rows, FF);
    Dev bounds(((size_t) E + 1) * 4), ids((size_t) rows * 4), x8((size_t) R.T * N), xs((size_t) R.T * 4), h(hb + 4096);
    Dev tile_off(((size_t) E + 1) * 4), blk_off(((size_t) E + 1) * 4), out((size_t) (rows + GUARD) * N * 2);
    up(bounds, R.bounds);
    up(ids, R.ids);
    ck(cudaMemset(h.p, 0xA5, hb + 4096), "memset h");
    ck(cudaMemset(out.p, 0xA5, (size_t) (rows + GUARD) * N * 2), "memset out");
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    const auto layer = [&] {
        fp4::quantize_batch_tokens(x.as<float>(), R.T, N, x8.as<uint8_t>(), xs.as<float>(), s);
        fp4::plan_blocks(bounds.as<int32_t>(), E, tile_off.as<int32_t>(), blk_off.as<int32_t>(), s);
        int e0 = 0;
        for (const int n : R.batches) {
            fp4::Batch b;
            b.n = n;
            for (int i = 0; i < n; ++i) b.blob[i] = blobs.as<uint8_t>() + (size_t) (e0 + i) * STRIDE;
            b.bounds = bounds.as<int32_t>() + e0;
            b.blk_off = blk_off.as<int32_t>() + e0;
            b.ids = ids.as<int32_t>();
            b.x8 = x8.as<uint8_t>();
            b.x_scale = xs.as<float>();
            b.total_rows = rows;
            b.down_off = DOWN_OFF;
            b.tail_off = TAIL_OFF;
            b.h8 = h.as<uint8_t>();
            b.dm16 = out.as<uint16_t>();
            b.n_embd = N;
            b.ff = FF;
            fp4::run_batch(b, s);
            e0 += n;
        }
    };
    Run r;
    layer();
    ck(cudaStreamSynchronize(s), "layer");
    if (reps > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < reps; ++i) layer();
        ck(cudaStreamSynchronize(s), "timed layers");
        r.us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    }
    ck(cudaStreamDestroy(s), "stream");
    r.blk_off = down<int32_t>(blk_off, (size_t) E + 1);
    r.x8 = down<uint8_t>(x8, (size_t) R.T * N);
    r.x_scale = down<float>(xs, (size_t) R.T);
    std::vector<uint8_t> hh = down<uint8_t>(h, hb + 4096);
    for (size_t i = hb; i < hh.size(); ++i) r.guard_ok = r.guard_ok && hh[i] == 0xA5u;
    r.h8.assign(hh.begin(), hh.begin() + (std::ptrdiff_t) (rows * FF));
    r.h_exp.assign(hh.begin() + (std::ptrdiff_t) (rows * FF), hh.begin() + (std::ptrdiff_t) hb);
    r.out = down<uint16_t>(out, (size_t) (rows + GUARD) * N);
    for (size_t i = (size_t) rows * N; i < r.out.size(); ++i) r.guard_ok = r.guard_ok && r.out[i] == 0xA5A5u;
    r.out.resize((size_t) rows * N);
    return r;
}

void check_plan(const char* name, const Routing& R, const Run& r) {
    int32_t b = 0;
    for (int e = 0; e <= E; ++e) {
        if (r.blk_off[(size_t) e] != b) return fail(std::string(name) + ": the first block of expert " + std::to_string(e));
        if (e < E) b += (R.bounds[(size_t) e + 1] - R.bounds[(size_t) e] + fp4::kBatchBlockRows - 1) / fp4::kBatchBlockRows;
    }
}

void check_tokens(const char* name, const Routing& R, const std::vector<float>& x, const Run& r) {
    std::atomic<int> bad{0};
    parallel(R.T, [&](int t) {
        const float* xr = x.data() + (size_t) t * N;
        float amax = 0.f;
        for (int i = 0; i < N; ++i) amax = std::max(amax, std::fabs(xr[i]));
        const int e = range_exponent(amax);
        bool ok = amax == 0.f || r.x_scale[(size_t) t] == std::ldexp(1.f, e);
        for (int i = 0; i < N; ++i) {
            const int c = amax == 0.f ? 0 : e4m3_code(std::fabs(std::ldexp(xr[i], -e)));
            ok = ok && (r.x8[(size_t) t * N + (size_t) i] & 127) == c && (c == 0 || (r.x8[(size_t) t * N + (size_t) i] >> 7 != 0) == (xr[i] < 0.f));
        }
        if (!ok && bad.fetch_add(1) == 0) fail(std::string(name) + ": the codes of token " + std::to_string(t));
    });
    std::printf("  %s: %d tokens, codes and scales bitwise -> %s\n", name, R.T, bad.load() ? "FAIL" : "ok");
}

// Every row, or a sample of them, of the two products against double; and the precision of the whole, activations unrounded.
void check_products(const char* name, const Routing& R, const std::vector<float>& x, const std::vector<uint8_t>& blobs, const Run& r, bool sample) {
    std::atomic<int64_t> checked{0}, bad_h{0}, bad_d{0};
    std::mutex mu;
    double worst_h = 0, worst_d = 0, far8 = 0, far4 = 0, norm = 0;
    parallel(E, [&](int e) {
        const int32_t r0 = R.bounds[(size_t) e], r1 = R.bounds[(size_t) e + 1];
        if (r1 == r0) return;
        const uint8_t* blob = blobs.data() + (size_t) e * STRIDE;
        const std::vector<float> gu = weights(blob, 2 * FF, N, true), dn = weights(blob + DOWN_OFF, N, FF, true);
        const std::vector<float> gu0 = weights(blob, 2 * FF, N, false), dn0 = weights(blob + DOWN_OFF, N, FF, false);
        float tail[4];
        std::memcpy(tail, blob + TAIL_OFF, 16);
        const auto swiglu = [&](const std::vector<float>& w, const std::vector<double>& in) {
            std::vector<double> h((size_t) FF);
            for (int f = 0; f < FF; ++f) {
                double g = 0, u = 0;
                for (int k = 0; k < N; ++k) {
                    g += (double) w[(size_t) f * N + (size_t) k] * in[(size_t) k];
                    u += (double) w[(size_t) (FF + f) * N + (size_t) k] * in[(size_t) k];
                }
                g *= tail[0];
                h[(size_t) f] = g / (1 + std::exp(-g)) * u * tail[1] * tail[2];
            }
            return h;
        };
        const auto lower = [&](const std::vector<float>& w, const std::vector<double>& h) {
            std::vector<double> o((size_t) N);
            for (int n = 0; n < N; ++n)
                for (int f = 0; f < FF; ++f) o[(size_t) n] += (double) w[(size_t) n * FF + (size_t) f] * h[(size_t) f];
            return o;
        };
        double wh = 0, wd = 0, f8 = 0, f4 = 0, nn = 0;
        int seen = 0;
        for (int32_t row = r0; row < r1; ++row) {
            if (sample && row != r0 && row != r1 - 1 && row % 197 != 0) continue;
            ++checked;
            const int32_t t = R.ids[(size_t) row];
            std::vector<double> in((size_t) N), h((size_t) FF);
            for (int k = 0; k < N; ++k) in[(size_t) k] = (double) e4m3_signed(r.x8[(size_t) t * N + (size_t) k]) * r.x_scale[(size_t) t];
            const std::vector<double> ref = swiglu(gu, in);
            bool ok = true;
            for (int s = 0; s < FF; s += SEG) {
                double top = 0;
                for (int f = s; f < s + SEG; ++f) top = std::max(top, std::fabs(ref[(size_t) f]));
                const double scale = std::ldexp(1., (int) r.h_exp[(size_t) row * (FF / SEG) + (size_t) (s / SEG)] - 127);
                for (int f = s; f < s + SEG; ++f) {
                    h[(size_t) f] = e4m3_signed(r.h8[(size_t) row * FF + (size_t) f]) * scale;
                    const double d = std::fabs(h[(size_t) f] - ref[(size_t) f]);
                    ok = ok && d <= (1. / 16 + 1e-4) * std::fabs(ref[(size_t) f]) + 1e-4 * top;
                    if (top > 0) wh = std::max(wh, d / top);
                }
            }
            if (!ok && bad_h.fetch_add(1) == 0) fail(std::string(name) + ": the SwiGLU of row " + std::to_string(row) + ", expert " + std::to_string(e));
            const std::vector<double> want = lower(dn, h);
            double top = 0;
            for (const double v : want) top = std::max(top, std::fabs(v));
            ok = true;
            for (int n = 0; n < N; ++n) {
                const double d = std::fabs((double) bf16(r.out[(size_t) row * N + (size_t) n]) - want[(size_t) n]);
                ok = ok && d <= 0.004 * std::fabs(want[(size_t) n]) + 1e-3 * top;
                if (top > 0) wd = std::max(wd, d / top);
            }
            if (!ok && bad_d.fetch_add(1) == 0) fail(std::string(name) + ": the output of row " + std::to_string(row) + ", expert " + std::to_string(e));
            if (sample && ++seen <= 2 && t > 3) {
                std::vector<double> raw((size_t) N);
                for (int k = 0; k < N; ++k) raw[(size_t) k] = x[(size_t) t * N + (size_t) k];
                const std::vector<double> exact = lower(dn0, swiglu(gu0, raw));
                const std::vector<double> h4 = swiglu(gu0, nvfp4_row(raw.data(), N)), o4 = lower(dn0, nvfp4_row(h4.data(), FF));
                double a = 0, b = 0, q = 0;
                for (int n = 0; n < N; ++n) {
                    a += std::pow(bf16(r.out[(size_t) row * N + (size_t) n]) - exact[(size_t) n], 2);
                    b += std::pow(o4[(size_t) n] - exact[(size_t) n], 2);
                    q += exact[(size_t) n] * exact[(size_t) n];
                }
                if (q > 0) f8 += a / q, f4 += b / q, nn += 1;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        worst_h = std::max(worst_h, wh), worst_d = std::max(worst_d, wd), far8 += f8, far4 += f4, norm += nn;
    });
    std::printf("  %s: %lld rows, worst error over the largest value: SwiGLU %.2e, output %.2e -> %s\n", name, (long long) checked.load(),
                worst_h, worst_d, bad_h || bad_d ? "FAIL" : "ok");
    if (norm > 0) std::printf("  %s: from the same experts without rounding: %.4f of the rms; with NVFP4 activations %.4f\n", name, std::sqrt(far8 / norm), std::sqrt(far4 / norm));
}

void check_zero_and_guard(const char* name, const Routing& R, const Run& r) {
    bool zero = true;
    for (int64_t row = 0; row < R.rows(); ++row)
        if (R.ids[(size_t) row] == 0)
            for (int n = 0; n < N; ++n) zero = zero && bf16(r.out[(size_t) row * N + (size_t) n]) == 0.f;
    if (!zero) fail(std::string(name) + ": the zero token's rows are not zero");
    if (!r.guard_ok) fail(std::string(name) + ": a write past the last row");
}

void check_moved(const Routing& A, const Run& a, const Routing& B, const Run& b) {
    int64_t n = 0, bad = 0;
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> at((size_t) A.T, -1);
        for (int32_t row = B.bounds[(size_t) e]; row < B.bounds[(size_t) e + 1]; ++row) at[(size_t) B.ids[(size_t) row]] = row;
        for (int32_t row = A.bounds[(size_t) e]; row < A.bounds[(size_t) e + 1]; ++row, ++n) {
            const int32_t o = at[(size_t) A.ids[(size_t) row]];
            if (o < 0 || std::memcmp(&a.out[(size_t) row * N], &b.out[(size_t) o * N], N * 2) != 0) ++bad;
        }
    }
    if (bad) fail("moved: " + std::to_string(bad) + " rows differ under the second routing");
    std::printf("  moved: %lld rows in other blocks, neighbours and batches, bitwise -> %s\n", (long long) n, bad ? "FAIL" : "ok");
}

}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) return 77;
    const std::vector<uint8_t> blobs = make_blobs(7);
    Dev dblobs(blobs.size());
    up(dblobs, blobs);
    std::mt19937 rng(5);
    const int TR = 16739, TE = 1200;
    const Routing read = read_routing(TR, rng);
    const std::vector<float> xr = make_tokens(TR, rng);
    Dev dxr(xr.size() * 4);
    up(dxr, xr);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        const Run r = run_layer(read, dxr, dblobs, 40);
        std::printf("%d tokens x top %d over %d experts, %lld rows: %.0f us a layer, %.1f TFLOP/s\n", TR, TOPK, E, (long long) read.rows(), r.us,
                    2. * (double) read.rows() * 3 * N * FF / r.us * 1e-6);
        return 0;
    }
    const std::vector<float> xe = make_tokens(TE, rng);
    Dev dxe(xe.size() * 4);
    up(dxe, xe);
    const auto lists = edge_lists(TE, rng);
    const Routing ea = from_lists(TE, lists, {fp4::kMaxBatch, E - fp4::kMaxBatch});
    const Routing eb = from_lists(TE, moved(lists), {37, fp4::kMaxBatch, E - 37 - fp4::kMaxBatch});
    const Run a = run_layer(ea, dxe, dblobs), b = run_layer(eb, dxe, dblobs), r = run_layer(read, dxr, dblobs);
    check_plan("edges", ea, a);
    check_tokens("edges", ea, xe, a);
    check_products("edges", ea, xe, blobs, a, false);
    check_zero_and_guard("edges", ea, a);
    check_moved(ea, a, eb, b);
    check_plan("read", read, r);
    check_tokens("read", read, xr, r);
    check_products("read", read, xr, blobs, r, true);
    check_zero_and_guard("read", read, r);
    std::printf(failures ? "moe_fp4_batch_test: %d failures\n" : "moe_fp4_batch_test: all ok\n", failures);
    return failures ? 1 : 0;
}
