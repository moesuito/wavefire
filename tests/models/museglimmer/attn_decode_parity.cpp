// tests/models/museglimmer/attn_decode_parity.cpp - the decode window's attention (attn_decode) in the four K/V formats: a
// sliding-window layer (window 2048, ring of 3072 cells) before, across and past its window and its ring's end, and a global
// layer.  A plain window's rows have the bits of windows of one row, and a tree's rows (DFlash 2: random parents) those of a
// plain window over the row's own path; the sums are checked against double.  Prints a checksum of every output, so two
// builds compare by it.  --bench times windows by depth.  Exits 77 without a GPU.
#include "wavefire/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

namespace mg = wavefire::models::museglimmer;

namespace {

constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV, CH = 64;   // CH: chunks a row (attn_split.cuh)
int g_failures = 0;
uint64_t g_sum = 1469598103934665603ull;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}
void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("FAIL %s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
template <class T>
T* dev(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}
template <class T>
void up(T* d, const std::vector<T>& v) { ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }

const char* name(mg::KvType t) { return t == mg::KvType::F16 ? "fp16" : t == mg::KvType::F8 ? "fp8" : t == mg::KvType::I8 ? "int8" : "nvfp4"; }

// one cell's bytes and values, random in the format's own codes
void cell(mg::KvType t, std::mt19937& rng, uint8_t* out, float* val) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::memset(out, 0, (size_t) mg::kv_cell_bytes(t, KV, HD));
    for (int i = 0; i < KV * HD; ++i) {
        const int h = i / HD, c = i % HD;
        if (t == mg::KvType::F16) {
            const __half v = __float2half_rn(nd(rng));
            std::memcpy(out + i * 2, &v, 2);
            val[i] = __half2float(v);
        } else if (t == mg::KvType::F8) {   // E4M3, values up to 3.75
            const uint32_t e = 4 + rng() % 5, m = rng() % 8, s = rng() & 1;
            out[i] = (uint8_t) (s << 7 | e << 3 | m);
            val[i] = (s ? -1.f : 1.f) * std::ldexp((float) (8 + m), (int) e - 10);
        } else if (t == mg::KvType::I8) {
            const int g = h * (HD / mg::kKvGroup) + c / mg::kKvGroup;
            const __half sc = __float2half_rn((4 + g) / 256.f);
            if (c % mg::kKvGroup == 0) std::memcpy(out + KV * HD + g * 2, &sc, 2);
            const int q = std::clamp((int) std::lround(nd(rng) / __half2float(sc)), -127, 127);
            out[i] = (uint8_t) (int8_t) q;
            val[i] = (float) q * __half2float(sc);
        } else {   // E2M1 codes, an E4M3 scale a group of 16
            static const float mag[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
            uint8_t& sb = out[KV * (HD / 2) + h * (HD / mg::kKvGroup4) + c / mg::kKvGroup4];
            if (c % mg::kKvGroup4 == 0) sb = (uint8_t) ((5 + rng() % 2) << 3 | rng() % 8);
            const uint32_t q = rng() & 15;
            out[h * (HD / 2) + c / 2] |= (uint8_t) (q << (4 * (c & 1)));
            val[i] = (q & 8 ? -1.f : 1.f) * mag[q & 7] * std::ldexp((float) (8 + (sb & 7)), (sb >> 3) - 10);
        }
    }
}

void mix(const std::vector<uint16_t>& v);

struct Layer {
    mg::KvType type;
    int window;
    int64_t cap, stride;
    std::vector<uint8_t> kb, vb;   // the cells of positions 0 .. n - 1, whatever the ring holds
    std::vector<float> kf, vf;
    uint8_t *dk, *dv;
    float *dq, *dgate, *scratch;
    uint16_t* act;
    int32_t *dpos, *dtree;
    std::vector<float> q, gate;
    int most;

    Layer(mg::KvType t, int w, int64_t c, int64_t n, int rows, std::mt19937& rng, double q_std) : type(t), window(w), cap(c), most(rows) {
        stride = mg::kv_cell_bytes(t, KV, HD);
        kb.resize((size_t) (n * stride)), vb.resize(kb.size()), kf.resize((size_t) n * KV * HD), vf.resize(kf.size());
        for (int64_t p = 0; p < n; ++p) {
            cell(t, rng, &kb[(size_t) (p * stride)], &kf[(size_t) p * KV * HD]);
            cell(t, rng, &vb[(size_t) (p * stride)], &vf[(size_t) p * KV * HD]);
        }
        dk = dev<uint8_t>((size_t) (cap * stride)), dv = dev<uint8_t>((size_t) (cap * stride));
        dq = dev<float>((size_t) rows * H * HD), dgate = dev<float>((size_t) rows * H * HD), act = dev<uint16_t>((size_t) rows * H * HD);
        scratch = dev<float>(mg::attn_scratch_floats(rows, H, HD));
        dpos = dev<int32_t>((size_t) rows), dtree = dev<int32_t>((size_t) rows * mg::kTreeSlots);
        std::normal_distribution<float> nd(0.f, 1.f);
        q.resize((size_t) rows * H * HD), gate.resize(q.size());
        for (auto& x : q) x = (float) (nd(rng) * q_std);
        for (auto& x : gate) x = nd(rng);
    }
    ~Layer() {
        for (void* p : {(void*) dk, (void*) dv, (void*) dq, (void*) dgate, (void*) act, (void*) scratch, (void*) dpos, (void*) dtree}) cudaFree(p);
    }
    // the ring as the positions up to `last` leave it, position p's cell taken from src(p)
    template <class F>
    void fill(int64_t last, F src) {
        std::vector<uint8_t> k((size_t) (cap * stride)), v(k.size());
        for (int64_t p = std::max<int64_t>(0, last + 1 - cap); p <= last; ++p) {
            std::memcpy(&k[(size_t) ((p % cap) * stride)], &kb[(size_t) (src(p) * stride)], (size_t) stride);
            std::memcpy(&v[(size_t) ((p % cap) * stride)], &vb[(size_t) (src(p) * stride)], (size_t) stride);
        }
        up(dk, k), up(dv, v);
    }
    // the outputs and the merged FP32 sums of rows at `pos` with queries first .. of q; bits: act, then the scratch's own sums
    std::vector<uint16_t> run(const std::vector<int32_t>& pos, int first, const std::vector<int32_t>* tree, std::vector<double>* sums = nullptr) {
        const int rows = (int) pos.size();
        up(dpos, pos);
        ck(cudaMemcpy(dq, q.data() + (size_t) first * H * HD, (size_t) rows * H * HD * 4, cudaMemcpyHostToDevice), "q");
        ck(cudaMemcpy(dgate, gate.data() + (size_t) first * H * HD, (size_t) rows * H * HD * 4, cudaMemcpyHostToDevice), "gate");
        if (tree) up(dtree, *tree);
        mg::Attn a;
        a.q = dq, a.pos = dpos, a.gate = dgate, a.ld_gate = (int64_t) H * HD, a.kv_type = type, a.scratch = scratch, a.act = act;
        a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
        a.kv.c[0].k = dk, a.kv.c[0].v = dv, a.kv.c[0].cap = cap, a.kv.c[0].cs = a.kv.c[0].vcs = stride;
        a.max_keys = *std::max_element(pos.begin(), pos.end()) + 1;
        a.tree = tree ? dtree : nullptr;
        mg::attn_decode(a, rows, nullptr);
        ck(cudaDeviceSynchronize(), "attn_decode");
        std::vector<uint16_t> o((size_t) rows * H * HD);
        ck(cudaMemcpy(o.data(), act, o.size() * 2, cudaMemcpyDeviceToHost), "download");
        if (sums) {   // the chunks' sums as the merge weighs them
            std::vector<float> s(mg::attn_scratch_floats(rows, H, HD));
            ck(cudaMemcpy(s.data(), scratch, s.size() * 4, cudaMemcpyDeviceToHost), "download");
            const float* ml = s.data() + (size_t) rows * H * CH * HD;
            sums->assign(o.size(), 0.0);
            for (int r = 0; r < rows; ++r) {
                const int64_t lo = window > 0 && pos[r] - window + 1 > 0 ? pos[r] - window + 1 : 0, n = pos[r] - lo + 1;
                const int64_t l0 = (n + CH - 1) / CH, len = l0 < 16 ? 16 : (l0 + 31) / 32 * 32;
                const int chunks = (int) ((n + len - 1) / len);
                for (int h = 0; h < H; ++h) {
                    const size_t at = ((size_t) r * H + h) * CH;
                    double M = -INFINITY, L = 0;
                    for (int c = 0; c < chunks; ++c) M = std::max(M, (double) ml[2 * (at + c)]);
                    for (int c = 0; c < chunks; ++c) L += ml[2 * (at + c) + 1] * std::exp(ml[2 * (at + c)] - M);
                    for (int c = 0; c < chunks; ++c)
                        for (int d = 0; d < HD; ++d)
                            (*sums)[((size_t) r * H + h) * HD + d] += s[(at + c) * HD + d] * std::exp(ml[2 * (at + c)] - M) / L;
                }
            }
        }
        return o;
    }
    // the attention of query row `row` at position p in double, position k's cell from src(k)
    template <class F>
    double worst(const double* got, int row, int64_t p, F src) const {
        double e = 0;
        const int64_t lo = window > 0 && p - window + 1 > 0 ? p - window + 1 : 0;
        for (int h = 0; h < H; h += 5) {
            std::vector<double> s((size_t) (p - lo + 1)), o((size_t) HD, 0.0);
            double M = -INFINITY, L = 0;
            for (int64_t k = lo; k <= p; ++k) {
                double a = 0;
                const float *kp = &kf[((size_t) src(k) * KV + h / G) * HD], *qp = &q[((size_t) row * H + h) * HD];
                for (int d = 0; d < HD; ++d) a += (double) kp[d] * qp[d];
                s[(size_t) (k - lo)] = a, M = std::max(M, a);
            }
            for (double& x : s) x = std::exp(x - M), L += x;
            for (int64_t k = lo; k <= p; ++k)
                for (int d = 0; d < HD; ++d) o[d] += s[(size_t) (k - lo)] / L * vf[((size_t) src(k) * KV + h / G) * HD + d];
            for (int d = 0; d < HD; ++d) {
                const double x = std::fabs(o[d] - got[(size_t) h * HD + d]);
                if (!(x <= e)) e = x;
            }
        }
        return e;
    }
};

// rows of two conversations in one call, the first `na` of `a`'s and the rest `b`'s, each at its own positions
std::vector<uint16_t> batch(Layer& a, Layer& b, int na, int nb, int64_t pa, int64_t pb, int times = 1) {
    const int rows = na + nb;
    std::vector<int32_t> pos;
    for (int r = 0; r < rows; ++r) pos.push_back((int32_t) (r < na ? pa + r : pb + r - na));
    up(a.dpos, pos);
    for (const bool gate : {false, true}) {
        const std::vector<float>&va = gate ? a.gate : a.q, &vb = gate ? b.gate : b.q;
        float* d = gate ? a.dgate : a.dq;
        ck(cudaMemcpy(d, va.data(), (size_t) na * H * HD * 4, cudaMemcpyHostToDevice), "rows");
        ck(cudaMemcpy(d + (size_t) na * H * HD, vb.data(), (size_t) nb * H * HD * 4, cudaMemcpyHostToDevice), "rows");
    }
    mg::Attn t;
    t.q = a.dq, t.pos = a.dpos, t.gate = a.dgate, t.ld_gate = (int64_t) H * HD, t.kv_type = a.type, t.scratch = a.scratch, t.act = a.act;
    t.sh.n_head = H, t.sh.n_kv = KV, t.sh.rot = 0, t.sh.window = a.window;
    t.kv.at.n = 2, t.kv.at.row0[0] = 0, t.kv.at.row0[1] = na, t.kv.at.row0[2] = rows;
    Layer* const both[2] = {&a, &b};
    for (int i = 0; i < 2; ++i) t.kv.c[i].k = both[i]->dk, t.kv.c[i].v = both[i]->dv, t.kv.c[i].cap = both[i]->cap, t.kv.c[i].cs = t.kv.c[i].vcs = a.stride;
    t.max_keys = *std::max_element(pos.begin(), pos.end()) + 1;
    for (int i = 0; i < times; ++i) mg::attn_decode(t, rows, nullptr);
    ck(cudaDeviceSynchronize(), "attn_decode");
    std::vector<uint16_t> o((size_t) rows * H * HD);
    ck(cudaMemcpy(o.data(), a.act, o.size() * 2, cudaMemcpyDeviceToHost), "download");
    return o;
}

void two_conversations(mg::KvType type, int window, int64_t cap, std::mt19937& rng) {
    Layer a(type, window, cap, 2100, 16, rng, 0.25), b(type, window, cap, 900, 16, rng, 0.25);
    const auto self = [](int64_t p) { return p; };
    a.fill(2015, self), b.fill(815, self);
    long bad = 0;
    for (const auto& [na, nb] : {std::pair{1, 1}, std::pair{8, 8}, std::pair{3, 13}, std::pair{11, 2}}) {
        const auto o = batch(a, b, na, nb, 2000, 800);
        mix(o);
        for (int r = 0; r < na + nb; ++r) {
            const auto want = r < na ? a.run({2000 + r}, r, nullptr) : b.run({800 + r - na}, r - na, nullptr);
            bad += std::memcmp(&o[(size_t) r * H * HD], want.data(), (size_t) H * HD * 2) != 0;
        }
    }
    char t[160];
    std::snprintf(t, sizeof t, "%s, %s layer: two conversations' rows have their own bits (%ld differ)", name(type), window > 0 ? "window" : "global", bad);
    check(bad == 0, t);
}

void mix(const std::vector<uint16_t>& v) {
    for (uint16_t x : v) g_sum = (g_sum ^ x) * 1099511628211ull;
}

void layer(mg::KvType type, int window, int64_t cap, const std::vector<int64_t>& starts, double q_std, std::mt19937& rng) {
    constexpr int R = 16;
    Layer L(type, window, cap, starts.back() + R, R, rng, q_std);
    const std::string what = std::string(name(type)) + (window > 0 ? ", window layer" : ", global layer");
    const auto self = [](int64_t p) { return p; };
    long plain_bad = 0, tree_bad = 0, trees = 0;
    double e_plain = 0, e_tree = 0;
    for (const int64_t w0 : starts) {
        L.fill(w0 + R - 1, self);
        std::vector<std::vector<uint16_t>> one;
        for (int r = 0; r < R; ++r) one.push_back(L.run({(int32_t) (w0 + r)}, r, nullptr));
        for (int rows : {1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16}) {
            std::vector<int32_t> pos;
            for (int r = 0; r < rows; ++r) pos.push_back((int32_t) (w0 + r));
            std::vector<double> sums;
            const auto o = L.run(pos, 0, nullptr, &sums);
            mix(o);
            for (int r = 0; r < rows; ++r) plain_bad += std::memcmp(&o[(size_t) r * H * HD], one[(size_t) r].data(), (size_t) H * HD * 2) != 0;
            if (rows == R || rows == 1) e_plain = std::max({e_plain, L.worst(sums.data(), 0, w0, self), L.worst(&sums[(size_t) (rows - 1) * H * HD], rows - 1, w0 + rows - 1, self)});
        }
        for (int k = 0; k < 6; ++k) {   // node t's k and v lie in the cell of position w0 + t
            const int N = k == 0 ? 2 : k == 1 ? R : 2 + (int) (rng() % (R - 1));
            std::vector<int> par(N, -1), dep(N, 0);
            for (int t = 1; t < N; ++t) par[t] = k == 1 ? (int) (rng() % 2 ? t - 1 : 0) : (int) (rng() % t), dep[t] = dep[par[t]] + 1;
            std::vector<int32_t> pos, tab((size_t) N * mg::kTreeSlots, 0);
            for (int t = 0; t < N; ++t) {
                pos.push_back((int32_t) (w0 + dep[t]));
                tab[(size_t) t * mg::kTreeSlots] = (int32_t) w0;
                for (int u = t; u >= 0; u = par[u]) tab[(size_t) t * mg::kTreeSlots + 1 + dep[u]] = (int32_t) (w0 + u);
            }
            L.fill(w0 + R - 1, self);
            std::vector<double> sums;
            const auto o = L.run(pos, 0, &tab, &sums);
            mix(o);
            ++trees;
            for (int t = 0; t < N; ++t) {
                const auto path = [&](int64_t p) { return p < w0 || p > w0 + dep[t] ? p : (int64_t) tab[(size_t) t * mg::kTreeSlots + 1 + (size_t) (p - w0)]; };
                L.fill(w0 + dep[t], path);
                const auto want = L.run({pos[(size_t) t]}, t, nullptr);
                tree_bad += std::memcmp(&o[(size_t) t * H * HD], want.data(), (size_t) H * HD * 2) != 0;
                if (t == N - 1) e_tree = std::max(e_tree, L.worst(&sums[(size_t) t * H * HD], t, pos[(size_t) t], path));
            }
        }
    }
    char b[200];
    std::snprintf(b, sizeof b, "%s: a window's rows have one row's bits (%ld differ)", what.c_str(), plain_bad);
    check(plain_bad == 0, b);
    std::snprintf(b, sizeof b, "%s: %ld trees' rows have their own path's bits (%ld differ)", what.c_str(), trees, tree_bad);
    check(tree_bad == 0, b);
    std::snprintf(b, sizeof b, "%s: against double, worst error %.2g plain, %.2g tree", what.c_str(), e_plain, e_tree);
    check(e_plain < 4e-3 && e_tree < 4e-3, b);
}

void bench() {
    constexpr int R = 16;
    std::mt19937 rng(1);
    for (const auto& [type, window, keys] : {std::tuple{mg::KvType::N4, 0, (int64_t) 8192}, std::tuple{mg::KvType::N4, 0, (int64_t) 60000}, std::tuple{mg::KvType::F16, 2048, (int64_t) 8192}}) {
        const int64_t cap = window > 0 ? 3072 : keys + R;
        Layer a(type, window, cap, 1, R, rng, 0.25), b(type, window, cap, 1, R, rng, 0.25);
        for (const int each : {1, 8}) {
            batch(a, b, each, each, keys - R, keys - R);
            double best = 1e9;
            for (int rep = 0; rep < 4; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                batch(a, b, each, each, keys - R, keys - R, 60);
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 60);
            }
            std::printf("%s keys %6lld rows %2d batch: %.0f us\n", name(type), (long long) (window > 0 ? window : keys), 2 * each, best);
        }
    }
    for (const auto& [type, window] : {std::pair{mg::KvType::N4, 0}, std::pair{mg::KvType::F16, 2048}}) {
        for (const int64_t keys : window > 0 ? std::vector<int64_t>{8192} : std::vector<int64_t>{1024, 8192, 16384, 32768, 60000, 90000, 125000, 235000}) {
            const int64_t cap = window > 0 ? 3072 : keys + R;
            Layer L(type, window, cap, 1, R, rng, 0.25);   // the cells are zero: the time does not hang on them
            for (const int rows : {1, 4, 8, 16})
                for (const bool tree : {false, true}) {
                    if (tree && rows == 1) continue;
                    std::vector<int32_t> pos, tab((size_t) rows * mg::kTreeSlots, 0);
                    for (int t = 0; t < rows; ++t) {   // a tree: three branches from the root
                        const int d = tree ? (t + 2) / 3 : t;
                        pos.push_back((int32_t) (keys - R + d));
                        tab[(size_t) t * mg::kTreeSlots] = (int32_t) (keys - R);
                        for (int u = t, e = d; e >= 0; --e, u = std::max(0, u - 3)) tab[(size_t) t * mg::kTreeSlots + 1 + e] = (int32_t) (keys - R + u);
                    }
                    L.run(pos, 0, tree ? &tab : nullptr);
                    mg::Attn a;
                    a.q = L.dq, a.pos = L.dpos, a.gate = L.dgate, a.ld_gate = (int64_t) H * HD, a.kv_type = type, a.scratch = L.scratch, a.act = L.act;
                    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
                    a.kv.c[0].k = L.dk, a.kv.c[0].v = L.dv, a.kv.c[0].cap = cap, a.kv.c[0].cs = a.kv.c[0].vcs = L.stride;
                    a.max_keys = keys, a.tree = tree ? L.dtree : nullptr;
                    double best = 1e9;
                    const int it = keys > 50000 ? 12 : 100;
                    for (int rep = 0; rep < 4; ++rep) {
                        const auto t0 = std::chrono::steady_clock::now();
                        for (int i = 0; i < it; ++i) mg::attn_decode(a, rows, nullptr);
                        cudaDeviceSynchronize();
                        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / it);
                    }
                    std::printf("%s keys %6lld rows %2d %s: %.0f us\n", name(type), (long long) (window > 0 ? window : keys), rows, tree ? "tree " : "plain", best);
                }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    std::mt19937 rng(21);
    for (const mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) {
        layer(t, 2048, 3072, {0, 9, 2030, 2047, 3066, 5000}, 0.25, rng);
        layer(t, 0, 4200, {0, 100, 1023, 4170}, 0.25, rng);
        layer(t, 0, 600, {500}, 0.6, rng);
    }
    for (const mg::KvType t : {mg::KvType::F16, mg::KvType::F8, mg::KvType::I8, mg::KvType::N4}) two_conversations(t, 0, 4200, rng);
    two_conversations(mg::KvType::F16, 2048, 3072, rng);
    layer(mg::KvType::N4, 0, 66000, {65700}, 0.25, rng);   // deep enough for the widest blocks
    std::printf("checksum %016llx\n%s\n", (unsigned long long) g_sum, g_failures ? "FAILED" : "all ok");
    return g_failures != 0;
}
