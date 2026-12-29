// tests/models/qwen4exp/kernels/gdn_dec_hip_parity.cpp - the decode window's GDN recurrence (gdn_dec_hip.hpp) against a double
// reference at Qwen4-35B-A3B's shape: the conv rows, the gates and the quantized output of every window of 1 to 16 tokens,
// and the state a single token writes back.  A token's bits must not depend on how many follow it.  Then a batch window's
// recurrence (dec_gdn_gates and dec_gdn_rec_seg_split, as record_gdn.cpp calls them): conversations of 1 to 8 rows side by
// side, each from its own state, against the same reference and against the bits the conversation gets alone.
//   gdn_dec_hip_parity [--bench]
#include "wavefire/kernels/gdn_window.hpp"
#include "wavefire/models/qwen4exp/kernels/gdn_dec_hip.hpp"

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

constexpr int S = 128, N = 2048, HK = 16, HV = 32, C = (2 * HK + HV) * S, ZV = HV * S, TM = 16, QB = 36;   // QB: a q8_1 block
constexpr float EPS = 1e-6f;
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
float bf(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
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

struct Reference {
    std::vector<double> h, gate, beta, y, state;   // state: after the first token
};

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const auto normal = [&](size_t n, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * s;
        return v;
    };
    std::vector<float> state = normal((size_t) S * HV * S + (size_t) C * 3, 0.2f), qkv = normal((size_t) TM * C, 1.f), cw = normal((size_t) C * 4, 0.5f),
                       x = normal((size_t) TM * N, 1.f), dt = normal(HV, 1.f), z = normal((size_t) TM * ZV, 1.f), gamma = normal(S, 0.2f), ssm(HV);
    for (auto& g : gamma) g += 1.f;
    for (auto& a : ssm) a = -0.02f - 0.5f * ud(rng);
    std::vector<uint16_t> wa((size_t) HV * N), wb(wa.size());
    for (auto* w : {&wa, &wb})
        for (auto& v : *w) {
            const float f = nd(rng) * 0.02f;
            uint32_t u;
            std::memcpy(&u, &f, 4);
            v = (uint16_t) (u >> 16);
        }

    Reference r;
    r.h.resize((size_t) TM * C), r.gate.resize((size_t) TM * HV), r.beta.resize((size_t) TM * HV), r.y.resize((size_t) TM * ZV);
    const float* hist = state.data() + (size_t) S * HV * S;
    std::vector<double> st(state.begin(), state.begin() + (size_t) S * HV * S);
    for (int t = 0; t < TM; ++t) {
        double* ht = &r.h[(size_t) t * C];
        for (int c = 0; c < C; ++c) {
            double sum = 0;
            for (int j = 0; j < 4; ++j) {
                const int at = t + j;
                sum += (at < 3 ? hist[c * 3 + at] : qkv[(size_t) (at - 3) * C + c]) * (double) cw[(size_t) c * 4 + j];
            }
            ht[c] = sum / (1.0 + std::exp(-sum));
        }
        for (int hd = 0; hd < 2 * HK; ++hd) {
            double ss = 0;
            for (int i = 0; i < S; ++i) ss += ht[hd * S + i] * ht[hd * S + i];
            for (int i = 0; i < S; ++i) ht[hd * S + i] /= std::sqrt(ss + EPS);
        }
        for (int hd = 0; hd < HV; ++hd) {
            double u = 0, v = 0;
            for (int k = 0; k < N; ++k) {
                u += (double) bf(wa[(size_t) hd * N + k]) * x[(size_t) t * N + k];
                v += (double) bf(wb[(size_t) hd * N + k]) * x[(size_t) t * N + k];
            }
            const double al = std::log1p(std::exp(u + dt[hd])) * ssm[hd], be = 1.0 / (1.0 + std::exp(-v)), g = std::exp(al);
            r.gate[(size_t) t * HV + hd] = al;
            r.beta[(size_t) t * HV + hd] = be;
            const double *q = ht + (hd % HK) * S, *k = ht + (HK + hd % HK) * S, *val = ht + (2 * HK + hd) * S;
            double o[S], ss = 0;
            for (int j = 0; j < S; ++j) {
                double kv = 0;
                for (int i = 0; i < S; ++i) kv += st[((size_t) i * HV + hd) * S + j] * k[i];
                const double delta = (val[j] - g * kv) * be;
                o[j] = 0;
                for (int i = 0; i < S; ++i) {
                    double& c = st[((size_t) i * HV + hd) * S + j];
                    c = g * c + k[i] * delta;
                    o[j] += c * q[i];
                }
                o[j] /= std::sqrt((double) S);
                ss += o[j] * o[j];
            }
            for (int j = 0; j < S; ++j)
                r.y[(size_t) t * ZV + hd * S + j] = o[j] / std::sqrt(ss / S + EPS) * gamma[j] / (1.0 + std::exp(-(double) z[(size_t) t * ZV + hd * S + j]));
        }
        if (t == 0) r.state = st;
    }

    DecRecArgs a;
    float* dstate = up(state);
    a.state = dstate, a.qkv = up(qkv), a.conv_w = up(cw), a.x = up(x), a.w_alpha = up(wa), a.w_beta = up(wb), a.dt = up(dt), a.ssm_a = up(ssm);
    a.z = up(z), a.gamma = up(gamma), a.C = C, a.n_embd = N, a.h_k = HK, a.h_v = HV, a.eps = EPS, a.gate_act = GdnGate::Sigmoid;
    float *h = up(std::vector<float>((size_t) TM * C)), *gate = up(std::vector<float>((size_t) TM * HV)), *beta = up(std::vector<float>((size_t) TM * HV));
    uint8_t* yq = up(std::vector<uint8_t>((size_t) TM * ZV / 32 * QB));
    a.h = h, a.gate = gate, a.beta = beta, a.yq = yq;
    cudaStream_t s = nullptr;
    check(cudaStreamCreate(&s), "stream");
    if (!dec_gdn_rec_hip_supported(a, 1)) {
        std::printf("skip: the kernel does not take this shape here\n");
        return 77;
    }
    report(!dec_gdn_rec_hip_supported(a, TM + 1), "17 tokens are refused", TM + 1);

    std::vector<float> h1, g1, b1;
    std::vector<uint8_t> y1;
    double eh = 0, eg = 0, ey = 0;
    long moved = 0, written = 0;
    for (int T = TM; T >= 1; --T) {   // the widest first: the narrower ones compare with it
        check(cudaMemset(h, 0xff, (size_t) TM * C * 4), "memset");
        check(cudaMemset(yq, 0xff, (size_t) TM * ZV / 32 * QB), "memset");
        dec_gdn_rec_hip(a, T, s);
        check(cudaStreamSynchronize(s), "the recurrence");
        const auto gh = down(h, (size_t) TM * C), gg = down(gate, (size_t) TM * HV), gb = down(beta, (size_t) TM * HV);
        const auto gy = down(yq, (size_t) TM * ZV / 32 * QB);
        if (T == TM) h1 = gh, g1 = gg, b1 = gb, y1 = gy;
        for (size_t i = 0; i < (size_t) T * C; ++i) eh = std::max(eh, std::fabs(gh[i] - r.h[i]) / std::max(1.0, std::fabs(r.h[i])));
        for (size_t i = 0; i < (size_t) T * HV; ++i)
            eg = std::max({eg, std::fabs(gg[i] - r.gate[i]) / std::max(1.0, std::fabs(r.gate[i])), std::fabs(gb[i] - r.beta[i])});
        for (size_t b = 0; b < (size_t) T * ZV / 32; ++b) {   // in steps of the block: rounding alone gives 0.5
            uint16_t d;
            std::memcpy(&d, &gy[b * QB], 2);
            const double step = half_to_float(d);
            for (int i = 0; i < 32; ++i) ey = std::max(ey, std::fabs((int8_t) gy[b * QB + 4 + i] - r.y[b * 32 + i] / step));
        }
        long dh = 0, dg = 0, dy = 0;
        for (size_t i = 0; i < (size_t) T * C; ++i) dh += std::memcmp(&gh[i], &h1[i], 4) != 0;
        for (size_t i = 0; i < (size_t) T * HV; ++i) dg += std::memcmp(&gg[i], &g1[i], 4) != 0 || std::memcmp(&gb[i], &b1[i], 4) != 0;
        for (size_t i = 0; i < (size_t) T * ZV / 32 * QB; ++i) dy += gy[i] != y1[i];
        if (dh + dg + dy != 0) std::printf("     T %d: %ld conv values, %ld gates, %ld output bytes differ\n", T, dh, dg, dy);
        moved += dh + dg + dy != 0;
        for (size_t i = (size_t) T * ZV / 32 * QB; i < gy.size(); ++i) written += gy[i] != 0xff;
    }
    report(eh < 2e-5, "conv rows against double, worst error", eh);
    report(eg < 2e-5, "gates against double, worst error", eg);
    report(ey < 0.75, "output against double, worst error in quantization steps", ey);
    report(moved == 0, "windows whose tokens differ from the 16-token window's", (double) moved);
    report(written == 0, "output bytes written past the window", (double) written);
    report(std::memcmp(down(dstate, state.size()).data(), state.data(), state.size() * 4) == 0, "a window leaves the state alone", 0);

    a.single_in_place = true;
    dec_gdn_rec_hip(a, 1, s);
    check(cudaStreamSynchronize(s), "the single token");
    const auto after = down(dstate, state.size());
    double es = 0;
    for (size_t i = 0; i < r.state.size(); ++i) es = std::max(es, std::fabs(after[i] - r.state[i]));
    report(es < 2e-5, "a single token's state against double, worst error", es);
    bool hist_ok = true;
    for (int c = 0; c < C; ++c) {
        const float* w = &after[(size_t) S * HV * S + c * 3];
        hist_ok = hist_ok && w[0] == hist[c * 3 + 1] && w[1] == hist[c * 3 + 2] && w[2] == qkv[c];
    }
    report(hist_ok, "a single token's conv history", 0);

    // ---- a batch window: each conversation (segment) starts from its own copy of the state and holds tokens 0 .. n - 1
    a.single_in_place = true;   // a one-row segment leaves its state after the row, as in the engine
    const size_t SF = state.size();
    const std::vector<std::vector<int>> mixes = {{1}, {8}, {1, 1}, {3, 5}, {8, 8}, {1, 8, 2, 7}, {6, 4, 8, 3, 1, 5}, {8, 8, 8, 8, 8, 8, 8, 8}};
    int rows_max = 0, segs_max = 0;
    for (const auto& m : mixes) {
        int n = 0;
        for (const int k : m) n += k;
        rows_max = std::max(rows_max, n), segs_max = std::max(segs_max, (int) m.size());
    }
    const int cap = rows_max + 1;   // a row past the widest window
    const auto dev = [&](size_t n) { return up(std::vector<float>(n)); };
    float *bstate = dev(SF * segs_max), *bqkv = dev((size_t) cap * C), *bx = dev((size_t) cap * N), *bz = dev((size_t) cap * ZV), *bh = dev((size_t) cap * C),
          *bo = dev((size_t) cap * ZV), *bgab = dev((size_t) cap * HV * 2), *bgate = dev((size_t) cap * HV), *bbeta = dev((size_t) cap * HV);
    uint8_t* byq = up(std::vector<uint8_t>((size_t) cap * ZV / 32 * QB));
    SegRow* drows = nullptr;
    check(cudaMalloc(&drows, segs_max * sizeof(SegRow)), "malloc");
    DecRecArgs b = a;
    b.state = bstate, b.qkv = bqkv, b.x = bx, b.z = bz, b.h = bh, b.o = bo, b.gate = bgate, b.beta = bbeta, b.yq = byq;
    const auto batch = [&](int segs, int n, int longest) {   // the engine passes the window's rows, eight at most, as the longest segment
        dec_gdn_gates(b, n, bgab, s);
        dec_gdn_rec_seg_split(b, drows, 0, segs, std::min(n, longest), n, s, nullptr, 0, 0, bgab);
    };
    const auto load = [&](const std::vector<int>& m) {
        std::vector<SegRow> rows(m.size());
        int r0 = 0;
        for (size_t k = 0; k < m.size(); ++k) {
            const int n = m[k];
            check(cudaMemcpy(bstate + k * SF, state.data(), SF * 4, cudaMemcpyHostToDevice), "state");
            check(cudaMemcpy(bqkv + (size_t) r0 * C, qkv.data(), (size_t) n * C * 4, cudaMemcpyHostToDevice), "qkv");
            check(cudaMemcpy(bx + (size_t) r0 * N, x.data(), (size_t) n * N * 4, cudaMemcpyHostToDevice), "x");
            check(cudaMemcpy(bz + (size_t) r0 * ZV, z.data(), (size_t) n * ZV * 4, cudaMemcpyHostToDevice), "z");
            rows[k] = SegRow{bstate + k * SF, r0, 0, n, 0, (int32_t) k, 0, nullptr};
            r0 += n;
        }
        check(cudaMemcpy(drows, rows.data(), rows.size() * sizeof(SegRow), cudaMemcpyHostToDevice), "rows");
        return r0;
    };
    if (bench) {
        for (const int k : {1, 2, 4, 8}) {
            const std::vector<int> m((size_t) k, 8);
            const int n = load(m);
            double best = 1e9;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) batch(k, n, 8);
                check(cudaStreamSynchronize(s), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
            }
            std::printf("     %d conversations of 8 rows: %.1f us\n", k, best);
        }
        a.single_in_place = false;
        for (const int T : {1, 2, 4, 8, 9, 12, 16}) {
            double best = 1e9;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i) dec_gdn_rec_hip(a, T, s);
                check(cudaStreamSynchronize(s), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200);
            }
            std::printf("     one conversation of %d rows: %.1f us\n", T, best);
        }
        return fails != 0;
    }
    double bh_e = 0, bg_e = 0, by_e = 0, bs_e = 0, off_h = 0, off_y = 0;
    long other = 0, among = 0, bytes = 0, past = 0;
    std::vector<float> first_h;
    std::vector<uint8_t> first_y;   // the eight rows of the lone batch segment
    for (const auto& m : mixes) {
        const int n = load(m);
        check(cudaMemset(byq, 0xff, (size_t) cap * ZV / 32 * QB), "memset");
        check(cudaMemset(bh, 0xff, (size_t) cap * C * 4), "memset");
        batch((int) m.size(), n, 8);
        check(cudaStreamSynchronize(s), "the batch window");
        const auto gh = down(bh, (size_t) cap * C), gab = down(bgab, (size_t) n * HV * 2);
        const auto gy = down(byq, (size_t) cap * ZV / 32 * QB);
        if (m.size() == 1 && m[0] == 8) first_h = gh, first_y = gy;
        int r0 = 0;
        for (size_t k = 0; k < m.size(); r0 += m[k++])
            for (int t = 0; t < m[k]; ++t) {
                const float *hr = &gh[(size_t) (r0 + t) * C], *alone = &h1[(size_t) t * C];
                const uint8_t *yr = &gy[(size_t) (r0 + t) * ZV / 32 * QB], *ya = &y1[(size_t) t * ZV / 32 * QB];
                for (int c = 0; c < C; ++c) {
                    const double want = r.h[(size_t) t * C + c];
                    bh_e = std::max(bh_e, std::fabs(hr[c] - want) / std::max(1.0, std::fabs(want)));
                    off_h = std::max(off_h, (double) std::fabs(hr[c] - alone[c]));
                }
                for (int hd = 0; hd < HV; ++hd) {
                    const double al = r.gate[(size_t) t * HV + hd], be = r.beta[(size_t) t * HV + hd];
                    bg_e = std::max({bg_e, std::fabs(gab[(size_t) (r0 + t) * HV + hd] - al) / std::max(1.0, std::fabs(al)),
                                     std::fabs(gab[(size_t) (n + r0 + t) * HV + hd] - be)});
                }
                for (int bl = 0; bl < ZV / 32; ++bl) {
                    uint16_t d;
                    std::memcpy(&d, yr + (size_t) bl * QB, 2);
                    const double step = half_to_float(d);
                    for (int i = 0; i < 32; ++i) by_e = std::max(by_e, std::fabs((int8_t) yr[bl * QB + 4 + i] - r.y[(size_t) t * ZV + bl * 32 + i] / step));
                }
                const bool same = std::memcmp(hr, alone, C * 4) == 0 && std::memcmp(yr, ya, ZV / 32 * QB) == 0;
                other += !same;
                for (int i = 0; i < ZV / 32 * QB; ++i) bytes += yr[i] != ya[i];
                for (int i = 0; i < ZV; ++i) off_y = std::max(off_y, (double) std::abs((int8_t) yr[i / 32 * QB + 4 + i % 32] - (int8_t) ya[i / 32 * QB + 4 + i % 32]));
                if (!first_h.empty())
                    among += std::memcmp(hr, &first_h[(size_t) t * C], C * 4) != 0 || std::memcmp(yr, &first_y[(size_t) t * ZV / 32 * QB], ZV / 32 * QB) != 0;
            }
        for (size_t i = (size_t) n * ZV / 32 * QB; i < gy.size(); ++i) past += gy[i] != 0xff;
        for (size_t k = 0; k < m.size(); ++k) {
            const auto st1 = down(bstate + k * SF, SF);
            if (m[k] > 1) past += std::memcmp(st1.data(), state.data(), SF * 4) != 0;
            else
                for (size_t i = 0; i < r.state.size(); ++i) bs_e = std::max(bs_e, std::fabs(st1[i] - r.state[i]));
        }
    }
    report(bh_e < 2e-5, "batch: conv rows against double, worst error", bh_e);
    report(bg_e < 2e-5, "batch: gates against double, worst error", bg_e);
    report(by_e < 0.75, "batch: output against double, worst error in quantization steps", by_e);
    report(bs_e < 2e-5, "batch: a one-row conversation's state against double, worst error", bs_e);
    report(past == 0, "batch: bytes written past the window or into a longer conversation's state", (double) past);
    report(among == 0, "batch: rows that differ with the conversations beside them", (double) among);
    report(other == 0, "batch: rows that differ from the same conversation alone", (double) other);
    if (other) std::printf("     %ld output bytes differ, by %g steps at most; conv rows by %.3g at most\n", bytes, off_y, off_h);
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
