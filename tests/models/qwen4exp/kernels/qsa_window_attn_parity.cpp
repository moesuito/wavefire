// tests/models/qwen4exp/kernels/qsa_window_attn_parity.cpp - a decode window's sparse attention over an NVFP4 cache at
// Qwen4-35B-A3B's shape, by the calls record_qsa.cpp makes: one conversation (qsa_decode_attn_batch, the Hadamard turn back,
// native_qsa_gate_apply) at 1 to 17 rows, and several conversations in one window (qsa_dec_attn_seg).  Both against double over
// the decoded cache, with short contexts (every cell), full selections of 2,051 cells and pages out of the pool.  A row's bits
// must not depend on the rows beside it, and nothing is written past the window.
//   qsa_window_attn_parity [--bench]
#include "nvfp4_oracle.hpp"
#include "wavefire/kernels/f16_bits.hpp"
#include "wavefire/kernels/native_mmvq.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q4.hpp"
#include "wavefire/kernels/native_mmvq.hpp"
#include "wavefire/models/qwen4exp/kernels/native_qsa.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_seg.hpp"
#include "wavefire/models/qwen4exp/shape.hpp"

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
#include <utility>
#include <vector>

namespace k = wavefire::kernels;

namespace {

constexpr int NH = 16, NKV = 2, HD = 256, P = 4, CELLS = 8192, PAGES = CELLS / P, SLOTS = 6, TM = 17;
constexpr size_t kRow = (size_t) NH * HD;
int fails = 0;

void ck(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    std::printf("%s: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
}
void report(bool ok, const std::string& what, double v) {
    fails += !ok;
    std::printf("%s %s: %.3g\n", ok ? "ok  " : "FAIL", what.c_str(), v);
}
template <class T>
T* up(const std::vector<T>& v) {
    T* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(T) + 256), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return p;
}
template <class T>
std::vector<T> down(const T* p, size_t n) {
    std::vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
    return v;
}
struct Slot {
    std::vector<k::block_q4_0> kb, vb;   // [page][kv head][page cell][8 blocks]
    std::vector<float> kf, vf;           // the same decoded (exact in FP32), a row of HD values a cell and head
    std::vector<int32_t> table;
    size_t row(int cell, int head) const { return (((size_t) table[(size_t) (cell / P)] * NKV + head) * P + cell % P) * HD; }
};

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    namespace q4 = wavefire::models::qwen4exp;
    q4::active_shape_index_ref() = q4::kA3bShape;
    k::QsaShapes s;
    s.n_head = NH, s.n_head_kv = NKV, s.head_dim = HD, s.n_rot = 64, s.idx_n_head = 4, s.idx_dim = q4::kA3b.idx_dim, s.idx_block = 4;
    s.idx_top_k = 2048, s.page_size = P;
    const int cap = (int) k::qsa_selection_width(k::kTopkMaxCells, s);
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.f, 1.f);

    std::vector<Slot> slots(SLOTS);
    std::vector<k::QsaSegSlot> hs(SLOTS);
    std::vector<k::QsaAttnPools> pools(SLOTS);
    for (int i = 0; i < SLOTS; ++i) {
        Slot& sl = slots[(size_t) i];
        for (auto* pool : {&sl.kb, &sl.vb}) {
            pool->resize((size_t) CELLS * NKV * 8);
            float x[32];
            for (auto& b : *pool) {
                for (auto& v : x) v = nd(rng) * (rng() % 16 == 0 ? 4.f : 1.f);
                nvfp4::block_from_values(x, b);
            }
        }
        for (auto [blocks, values] : {std::pair{&sl.kb, &sl.kf}, std::pair{&sl.vb, &sl.vf}}) {
            values->resize(blocks->size() * 32);
            for (size_t v = 0; v < values->size(); ++v) (*values)[v] = (float) nvfp4::value_of((*blocks)[v / 32], (int) (v % 32));
        }
        sl.table.resize(PAGES);
        std::iota(sl.table.begin(), sl.table.end(), 0);
        std::shuffle(sl.table.begin(), sl.table.end(), rng);
        for (int p = 7 + i; p < PAGES; p += 97) sl.table[(size_t) p] = -1;   // out of the pool: its cells take no part
        k::QsaSegSlot& h = hs[(size_t) i];
        h.k_q4 = reinterpret_cast<uint8_t*>(up(sl.kb)), h.v_q4 = reinterpret_cast<uint8_t*>(up(sl.vb));
        h.kv_fp4 = true, h.page_table = up(sl.table), h.max_cells = CELLS;
        pools[(size_t) i] = h.pools();
    }
    const auto* d_slots = up(hs);
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs), "stream");

    const int RM = 32;   // rows of the widest window here
    float *q = up(std::vector<float>(RM * kRow)), *qfull = up(std::vector<float>(RM * kRow * 2)), *attn = up(std::vector<float>((RM + 1) * kRow)),
          *gated = up(std::vector<float>((RM + 1) * kRow)),
          *scr = up(std::vector<float>((size_t) k::qsa_decode_attn_scratch_floats(cap, s) * RM));
    int32_t *ids = up(std::vector<int32_t>((size_t) RM * cap)), *steps = up(std::vector<int32_t>((size_t) RM * k::kStepCount));
    uint8_t* xq = up(std::vector<uint8_t>((RM + 1) * kRow / 32 * 36));
    auto *d_rows = up(std::vector<k::QsaSeg>(k::kQsaSegMaxRows)), *d_segs = up(std::vector<k::QsaSeg>(k::kQsaSegMaxRows));

    std::vector<float> hq, hg;
    std::vector<double> want;   // the gated output
    std::vector<k::QsaSeg> rows, segs;
    // the inputs of a window and its reference: segment j holds len[j] rows from about cell ctx on
    const auto fill = [&](const std::vector<int>& len, int ctx) {
        std::vector<int32_t> hid((size_t) RM * cap, 0), st((size_t) RM * k::kStepCount, 0);
        rows.assign(k::kQsaSegMaxRows, {}), segs.assign(k::kQsaSegMaxRows, k::QsaSeg{-1, 0, 0, 0});
        hq.assign(RM * kRow, 0.f), hg.assign(RM * kRow * 2, 0.f), want.assign(RM * kRow, 0.0);
        for (auto& v : hq) v = nd(rng) * 1.5f;
        for (auto& v : hg) v = nd(rng);
        int R = 0;
        for (int j = 0; j < (int) len.size(); ++j) {
            segs[(size_t) j] = {j, R, len[(size_t) j], 0};
            const int first = R, p0 = ctx + 3 * j;
            for (int t = 0; t < len[(size_t) j]; ++t, ++R) {
                rows[(size_t) R] = {j, first, len[(size_t) j], 0};
                const int p = p0 + t;
                k::qsa_step_fill(st.data() + R * k::kStepCount, p, s);
                const int w = st[(size_t) R * k::kStepCount + k::kStepWidth];
                std::vector<int> cells;
                if (w == p + 1) {
                    cells.resize((size_t) w);
                    std::iota(cells.begin(), cells.end(), 0);
                } else {   // 512 whole blocks and the tail block, ascending
                    std::vector<int> b((size_t) ((p + 1) / 4));
                    std::iota(b.begin(), b.end(), 0);
                    std::shuffle(b.begin(), b.end(), rng);
                    for (int i = 0; i < 512; ++i)
                        for (int c = 0; c < 4; ++c) cells.push_back(b[(size_t) i] * 4 + c);
                    for (int c = (p + 1) / 4 * 4; c <= p; ++c) cells.push_back(c);
                    std::sort(cells.begin(), cells.end());
                    cells.resize((size_t) w);
                }
                std::copy(cells.begin(), cells.end(), hid.begin() + (size_t) R * cap);
                const Slot& sl = slots[(size_t) j];
                for (int h = 0; h < NH; ++h) {
                    const float* qr = &hq[R * kRow + (size_t) h * HD];
                    std::vector<double> sc(cells.size(), -1e300);
                    double top = -1e300, z = 0, o[HD] = {};
                    for (size_t i = 0; i < cells.size(); ++i) {
                        if (sl.table[(size_t) (cells[i] / P)] < 0) continue;
                        const float* kr = &sl.kf[sl.row(cells[i], h / (NH / NKV))];
                        double dot = 0;
                        for (int d = 0; d < HD; ++d) dot += (double) qr[d] * kr[d];
                        sc[i] = dot / 16.0, top = std::max(top, sc[i]);
                    }
                    for (size_t i = 0; i < cells.size(); ++i) {
                        if (sl.table[(size_t) (cells[i] / P)] < 0) continue;
                        const double e = std::exp(sc[i] - top);
                        const float* vr = &sl.vf[sl.row(cells[i], h / (NH / NKV))];
                        z += e;
                        for (int d = 0; d < HD; ++d) o[d] += e * vr[d];
                    }
                    for (int m = 1; m < HD; m <<= 1)   // the values are stored turned: turn the output back
                        for (int d = 0; d < HD; ++d)
                            if ((d & m) == 0) {
                                const double a = o[d], b = o[d | m];
                                o[d] = a + b, o[d | m] = a - b;
                            }
                    for (int d = 0; d < HD; ++d)
                        want[R * kRow + (size_t) h * HD + d] = o[d] / 16.0 / z / (1.0 + std::exp(-(double) hg[((size_t) R * NH + h) * 2 * HD + HD + d]));
                }
            }
        }
        const auto put = [&](auto* d, const auto& h) { ck(cudaMemcpy(d, h.data(), h.size() * sizeof(h[0]), cudaMemcpyHostToDevice), "upload"); };
        put(q, hq), put(qfull, hg), put(ids, hid), put(steps, st), put(d_rows, rows), put(d_segs, segs);
        return R;
    };
    const auto solo = [&](int r0, int T, int slot) {   // rows r0 .. of the window as one conversation's
        k::qsa_decode_attn_batch(q + r0 * kRow, pools[(size_t) slot], ids + (size_t) r0 * cap, steps + r0 * k::kStepCount, cap, s, scr, attn, T, cs);
        k::fwht256_inplace_cuda(attn, (int64_t) T * NH, cs);
        k::native_qsa_gate_apply(attn, qfull + r0 * kRow * 2, gated, T * NH, HD, cs);
    };
    const auto merged = [&](int T, float* to, uint8_t* rows8) {   // the same in the merge's own launch, as a window runs it
        k::qsa_decode_attn_batch(q, pools[0], ids, steps, cap, s, scr, attn, T, cs, qfull, to, rows8, true);
    };
    const auto together = [&](int R) {
        const k::QsaSegTable t{d_slots, d_rows, d_segs, R, R};
        k::qsa_dec_attn_seg(q, t, 6, ids, steps, cap, s, scr, attn, R, cs, qfull, gated, xq, true);
    };
    const auto clear = [&] { ck(cudaMemset(attn, 0xff, (RM + 1) * kRow * 4), "clear"), ck(cudaMemset(gated, 0xff, (RM + 1) * kRow * 4), "clear"); };
    const auto error = [&](const std::vector<float>& got, int R) {   // the worst error over the rms
        double e = 0, ss = 0;
        for (size_t i = 0; i < R * kRow; ++i) {
            const double d = std::fabs(got[i] - want[i]);
            if (!(d <= e)) e = d;
            ss += want[i] * want[i];
        }
        return e / std::sqrt(ss / (double) (R * kRow));
    };

    if (argc > 1 && std::string(argv[1]) == "--bench") {
        const auto time = [&](const char* what, int n, auto&& f) {
            double best = 1e9;
            for (int rep = 0; rep < 6; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 100; ++i) f();
                ck(cudaStreamSynchronize(cs), "bench");
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 100);
            }
            std::printf("%s, %2d rows: %6.1f us\n", what, n, best);
        };
        fill({TM}, 5000);
        for (const int T : {1, 2, 4, 8, 9, 12, 16}) time("one conversation, 2,051 cells", T, [&] { solo(0, T, 0); });
        for (const int T : {1, 2, 4, 8, 9, 12, 16}) time("the same, all in the merge", T, [&] { merged(T, gated, xq); });
        for (const auto& len : {std::vector<int>{8, 8}, std::vector<int>{8, 8, 8, 8}}) {
            const int R = fill(len, 5000);
            time("several conversations, 2,051 cells", R, [&] { together(R); });
        }
        return 0;
    }
    for (const int ctx : {40, 1700, 2042, 5000}) {
        const std::string tag = "context " + std::to_string(ctx) + ", ";
        const int R = fill({TM}, ctx);
        std::vector<float> alone(TM * kRow);
        for (int r = 0; r < TM; ++r) {
            solo(r, 1, 0);
            ck(cudaStreamSynchronize(cs), "a row alone");
            const auto o = down(gated, kRow);
            std::copy(o.begin(), o.end(), alone.begin() + r * kRow);
        }
        double e = 0;
        long moved = 0, past = 0, apart = 0, apart8 = 0;
        for (int T = 1; T <= R; ++T) {
            clear();
            solo(0, T, 0);
            ck(cudaStreamSynchronize(cs), "a window");
            const auto o = down(gated, (RM + 1) * kRow);
            e = std::max(e, error(o, T));
            moved += std::memcmp(o.data(), alone.data(), T * kRow * 4) != 0;
            k::native_quantize_q8_1(gated, xq, (int) kRow, T, cs);
            ck(cudaStreamSynchronize(cs), "a window's q8_1 rows");
            const auto o8 = down(xq, (size_t) T * kRow / 32 * 36);
            clear();
            merged(T, gated, xq);
            ck(cudaStreamSynchronize(cs), "a window, all in the merge");
            const auto m = down(gated, (RM + 1) * kRow);
            const auto m8 = down(xq, (size_t) T * kRow / 32 * 36);
            apart += std::memcmp(o.data(), m.data(), o.size() * 4) != 0;
            apart8 += std::memcmp(o8.data(), m8.data(), o8.size()) != 0;
            for (size_t i = T * kRow; i < o.size(); ++i) past += !std::isnan(o[i]);
        }
        report(e < 1e-5, tag + "one conversation against double, worst error over the rms", e);
        report(moved == 0, tag + "windows of 1 to 17 rows that are not the bits of the rows alone", (double) moved);
        report(apart == 0, tag + "windows whose merge does not give the bits of the launches after it", (double) apart);
        report(apart8 == 0, tag + "windows whose merge does not give the q8_1 rows of their launch", (double) apart8);
        report(past == 0, tag + "values written past the window", (double) past);

        const int RB = fill({4, 1, 8, 2, 3, 8}, ctx);
        clear();
        together(RB);
        ck(cudaStreamSynchronize(cs), "several conversations");
        const auto b = down(gated, (RM + 1) * kRow);
        const double eb = error(b, RB);
        past = 0;
        for (size_t i = RB * kRow; i < b.size(); ++i) past += !std::isnan(b[i]);
        long other = 0;
        double off = 0;
        for (int r = 0; r < RB; ++r) {   // the same rows by the kernels a lone conversation takes
            solo(r, 1, rows[(size_t) r].slot);
            ck(cudaStreamSynchronize(cs), "a row alone");
            const auto o = down(gated, kRow);
            other += std::memcmp(o.data(), &b[r * kRow], kRow * 4) != 0;
            for (size_t i = 0; i < kRow; ++i) off = std::max(off, (double) std::fabs(o[i] - b[r * kRow + i]));
        }
        report(eb < 5e-3, tag + "several conversations against double, worst error over the rms", eb);
        report(past == 0, tag + "several conversations, values written past the window", (double) past);
        std::printf("     %ld of %d rows are not the bits the conversation gets alone (by %.3g at most)\n", other, RB, off);
    }
    std::printf("%s\n", fails ? "FAILED" : "all ok");
    return fails != 0;
}
