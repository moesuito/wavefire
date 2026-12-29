// tests/models/qwen4exp/kernels/qsa_prompt_attn_parity.cpp - the tensor-core prompt attention (qsa_prompt_attn.hpp)
// against the FP32 kernel it replaces (`qsa_decode_attn_batch`) and an FP64 host reference (GPU, synthetic, no model), at
// Qwen4-35B-A3B's 16 query heads.  NVFP4 comes first: it is the cache the engine runs with, by the gated entry.
//
// Int8, FP16 and Q4_0 pools with random codes, scales and queries; selections shaped like the prompt path's (the 2,051
// widest, a recent window plus older cells that drift slowly from one query to the next, so neighbours share most
// of them as they do in a real prompt; short contexts take every cell). Checks:
//   1. against FP64, the new kernel's error is no larger than a small multiple of the old kernel's (both FP32 math);
//      int8 and fp16 KV take FP16 q and p (FP32 accumulation) and are bounded at 1.5e-3 of the output scale instead;
//   2. the new and old outputs agree to a relative 1e-4 of the output scale (int8 and fp16 KV: 2e-3);
//   3. a query's output is bitwise the same when it is computed in a different batch at a different position (nine
//      sub-batches: off the tile grid, a batch of one, the chunk's tail);
//   4. int8, fp16 and NVFP4 KV: the gated entry (`qsa_prompt_attn_gated`) is bitwise the unfused sequence - for
//      NVFP4 rotate q, the warp kernel on the rotated copy, rotate the output back, `gate_attn` - and for NVFP4
//      both sides are timed;
//   5. int8: the union prompt kernel reads a group stored with an inf scale as zero - every output value finite;
// then times both over a prompt chunk (the old one in batches of 32, as src/models/qwen4exp/prefill/qsa.cpp calls it).
// NVFP4 KV runs once per case on the v3 warp kernel with int8/fp16's thresholds (vs FP64 <= 1.5e-3 x scale,
// new vs old <= 2e-3 x scale). It takes batch independence bitwise and prints its output hash; the other
// formats' hashes must not move.
// Non-finite outputs are a FAIL, not samples the max() comparisons would silently skip (std::max(a, NaN) keeps
// a): every kernel output - the fp32 buffers, the sub-batch copies and the gated FP16 buffers - is counted, and
// any non-finite value fails the case. The self-test hook below (WAVEFIRE_PARITY_MUTATE_NAN_Q) poisons one query's
// input so the kernels produce NaN on purpose: the case must FAIL, where the max() comparisons alone would pass
// it (both sides NaN, every difference NaN, memcmp sees identical bits).
// Usage: qsa_prompt_attn_parity [context=32768] [queries=2048] [reps=5]
#include "wavefire/models/qwen4exp/kernels/qsa.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/qsa_prompt_attn.hpp"
#include "wavefire/models/qwen4exp/kernels/kv_q4.hpp"
#include "wavefire/models/qwen4exp/prefill/kernels.hpp"
#include "wavefire/models/qwen4exp/shape.hpp"
#include "nvfp4_oracle.hpp"


#include "wavefire/gpu/runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace k = wavefire::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* up(const std::vector<T>& h) {
    T* d = nullptr;
    ck(cudaMalloc(&d, h.size() * sizeof(T) + 64), "malloc");
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
float h2f(uint16_t b) { return wavefire::kernels::f32_from_f16(b); }
// The nearest E4M3 number, ties to the even one, at most 448.
double e4m3(double v) {
    const double a = std::fabs(v);
    if (a == 0) return 0;
    int e = 0;
    (void) std::frexp(a, &e);   // a = f 2^e, f in [0.5, 1): 4 significant bits, the smallest step 2^-9
    const double step = std::ldexp(1.0, std::max(e - 4, -9));
    return std::copysign(std::min(std::nearbyint(a / step) * step, 448.0), v);
}
uint16_t f2h(float f) { return wavefire::kernels::f16_from_f32(f); }

// 64-bit FNV-1a over the buffer's bytes: the output must survive kernel changes bit-identically
uint64_t fnv1a(const void* p, size_t bytes) {
    const unsigned char* b = (const unsigned char*) p;
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= b[i];
        h *= 0x100000001b3ull;
    }
    return h;
}

int run(int fmt, int64_t ctx, int64_t nq, int reps) {
    // fmt 1 int8, 0 fp16, 2 q4_0, 3 NVFP4
    if (fmt == 2 || fmt == 3) {   // Q4_0 and NVFP4 KV need int8 tensor cores: without them the dispatcher keeps the old kernel
        int dev = 0, major = 0;
        ck(cudaGetDevice(&dev), "device");
        ck(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev), "cc");
        if (major < 8) {
            std::printf("SKIP %s ctx %lld: the tensor-core kernel needs int8 tensor cores (this device: compute capability major %d)\n",
                        fmt == 3 ? "nvfp4" : "q4_0",
                        (long long) ctx, major);
            return 0;
        }
    }
    k::QsaShapes s = k::qsa_real_shapes();
    s.n_head = wavefire::models::qwen4exp::kA3b.heads;
    s.idx_dim = wavefire::models::qwen4exp::kA3b.idx_dim;
    const int64_t HD = s.head_dim, NKV = s.n_head_kv, NH = s.n_head, PS = s.page_size;
    const int64_t pages = (ctx + PS - 1) / PS, rows = pages * NKV * PS;
    std::mt19937 rng(1234 + fmt);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_int_distribution<int> code(-127, 127);
    std::uniform_real_distribution<float> sc(0.005f, 0.03f);
    // pools; page table a shuffled permutation (the readers must follow it)
    std::vector<int8_t> kq, vq;
    std::vector<uint16_t> ks, vs, kh, vh;
    std::vector<uint8_t> k4, v4;   // q4_0 / NVFP4: 8 blocks of 18 bytes per row (kv_q4.hpp)
    std::vector<k::block_q4_0> kf4, vf4;   // NVFP4: the same slots holding valid blocks (nvfp4_oracle.hpp)
    constexpr int64_t B4 = 18, ROW4 = 8 * B4;
    if (fmt == 2 || fmt == 3) {
        std::uniform_int_distribution<int> byte(0, 255);
        // the scales as a q4_0 pool holds them: signed (ggml's d = max / -8) and spread over two decades, so a chunk's
        // cells mix signs and magnitudes (a positive-only bound on them overflowed FP16 on real K/V)
        std::uniform_real_distribution<float> lg(std::log(0.01f), std::log(1.0f));
        auto sc4 = [&](std::mt19937& r) { return std::exp(lg(r)) * (byte(r) & 1 ? -1.0f : 1.0f); };
        if (fmt == 3) {   // NVFP4: random normals packed with the encoder the append kernels use, so the pools hold
                          // what a real run would (nvfp4_oracle.hpp mirrors kv4_group_scale / kv4_group_code)
            kf4.resize(rows * 8); vf4.resize(rows * 8);
            std::vector<float> vals(32);
            for (auto* pool : {&kf4, &vf4})
                for (auto& b : *pool) {
                    for (auto& x : vals) x = nd(rng) * 1.5f;
                    nvfp4::block_from_values(vals.data(), b);
                }
        }
        k4.resize(rows * ROW4); v4.resize(rows * ROW4);
        for (auto* pool : {&k4, &v4})
            for (int64_t b = 0; b < rows * 8; ++b) {
                const uint16_t d = f2h(sc4(rng));
                std::memcpy(pool->data() + b * B4, &d, 2);
                for (int j = 0; j < 16; ++j) (*pool)[b * B4 + 2 + j] = (uint8_t) byte(rng);
            }
    } else if (fmt == 1) {
        kq.resize(rows * HD); vq.resize(rows * HD); ks.resize(rows * 4); vs.resize(rows * 4);
        for (auto& x : kq) x = (int8_t) code(rng);
        for (auto& x : vq) x = (int8_t) code(rng);
        for (auto& x : ks) x = f2h(sc(rng));
        for (auto& x : vs) x = f2h(sc(rng));
    } else {
        kh.resize(rows * HD); vh.resize(rows * HD);
        for (auto& x : kh) x = f2h(nd(rng) * 1.5f);
        for (auto& x : vh) x = f2h(nd(rng));
    }
    std::vector<int32_t> table(pages);
    for (int64_t i = 0; i < pages; ++i) table[i] = (int32_t) i;
    std::shuffle(table.begin(), table.end(), rng);
    // queries at positions ctx - nq .. ctx - 1
    const int64_t cap = k::qsa_selection_width(ctx, s);
    std::vector<int32_t> ids((size_t) (nq * cap), 0), steps((size_t) (nq * k::kStepCount), 0);
    std::vector<float> q((size_t) (nq * NH * HD));
    for (auto& x : q) x = nd(rng) * 2.0f;
    // mutation self-test (WAVEFIRE_PARITY_MUTATE_NAN_Q): one poisoned query reaches every kernel input path - the
    // max-prescale skips it (fmaxf ignores NaN), the products stay NaN, and the outputs come back non-finite.
    // The finite checks below must FAIL this run; without them it PASSES (see the header note).
    if (std::getenv("WAVEFIRE_PARITY_MUTATE_NAN_Q") != nullptr) q[0] = std::numeric_limits<float>::quiet_NaN();
    std::vector<int32_t> old_cells;
    for (int64_t i = 0; i < nq; ++i) {
        const int64_t pos = ctx - nq + i, nkv = pos + 1;
        const int64_t w = k::qsa_selection_width(nkv, s);
        int32_t* sel = ids.data() + i * cap;
        steps[i * k::kStepCount + k::kStepWidth] = (int32_t) w;
        if (w == nkv) {
            for (int64_t c = 0; c < w; ++c) sel[c] = (int32_t) c;
            continue;
        }
        const int64_t recent = 512, older = w - recent;
        if ((int64_t) old_cells.size() != older) {   // the older cells: a set that drifts ~3% per query
            std::vector<int32_t> all((size_t) (nkv - recent));
            for (int64_t c = 0; c < nkv - recent; ++c) all[c] = (int32_t) c;
            std::shuffle(all.begin(), all.end(), rng);
            old_cells.assign(all.begin(), all.begin() + older);
        } else {
            std::uniform_int_distribution<int64_t> pick(0, older - 1), any(0, nkv - recent - 1);
            for (int r = 0; r < older / 32; ++r) {
                const int32_t c = (int32_t) any(rng);
                if (std::find(old_cells.begin(), old_cells.end(), c) == old_cells.end()) old_cells[pick(rng)] = c;
            }
        }
        std::vector<int32_t> v(old_cells);
        for (int64_t c = nkv - recent; c < nkv; ++c) v.push_back((int32_t) c);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), sel);
    }
    k::QsaAttnPools pl;
    if (fmt == 2) { pl.k_q4 = up(k4); pl.v_q4 = up(v4); }
    else if (fmt == 3) {
        pl.k_q4 = reinterpret_cast<uint8_t*>(up(kf4));
        pl.v_q4 = reinterpret_cast<uint8_t*>(up(vf4));
        pl.kv_fp4 = true;
    }
    else if (fmt == 1) { pl.k_q = up(kq); pl.v_q = up(vq); pl.k_scale = up(ks); pl.v_scale = up(vs); }
    else { pl.k_pool = up(kh); pl.v_pool = up(vh); }
    // a q4_0 value: block d / 32 of the row, element j = d % 32 in the low nibble of byte j (j < 16), else the high
    // nibble of byte j - 16, minus 8, times the block's scale
    auto q4v = [&](const std::vector<uint8_t>& pool, int64_t row, int64_t d) {
        const uint8_t* blk = pool.data() + row * ROW4 + (d / 32) * B4;
        uint16_t sc;
        std::memcpy(&sc, blk, 2);
        const int j = (int) (d % 32);
        const int code = j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4);
        return (double) (code - 8) * h2f(sc);
    };
    // an NVFP4 value: decoded the way a reader does (nvfp4_oracle.hpp value_of, mirroring the gather/attention decode)
    auto f4v = [&](const std::vector<k::block_q4_0>& pool, int64_t row, int64_t d) {
        return nvfp4::value_of(pool[row * 8 + d / 32], (int) (d % 32));
    };
    pl.page_table = up(table);
    const int32_t* d_ids = up(ids);
    const int32_t* d_steps = up(steps);
    const float* d_q = up(q);
    float *d_old = nullptr, *d_new = nullptr, *scratch = nullptr;
    const int64_t batch = 32;
    ck(cudaMalloc(&d_old, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&d_new, nq * NH * HD * 4), "malloc");
    ck(cudaMalloc(&scratch, batch * k::qsa_decode_attn_scratch_floats(cap, s) * 4), "malloc");
    auto old_run = [&]() {
        for (int64_t t0 = 0; t0 < nq; t0 += batch)
            k::qsa_decode_attn_batch(d_q + t0 * NH * HD, pl, d_ids + t0 * cap, d_steps + t0 * k::kStepCount, cap, s,
                                     scratch, d_old + t0 * NH * HD, std::min(batch, nq - t0), nullptr);
    };
    // FP16 has no kernel of one query a block on RDNA 4: the exact kernel stands in for it, and the union kernel is what is tested
    const bool alone = fmt != 0;
    auto new_run = [&]() {
        if (!alone) {
            old_run();
            ck(cudaMemcpy(d_new, d_old, nq * NH * HD * 4, cudaMemcpyDeviceToDevice), "stand-in");
            return;
        }
        if (!k::qsa_prompt_attn_batch(d_q, pl, d_ids, d_steps, cap, s, d_new, nq, nullptr)) {
            std::printf("FAIL: qsa_prompt_attn_batch refused the pools (format %d)\n", fmt);
            std::exit(1);
        }
    };
    old_run();
    new_run();
    ck(cudaDeviceSynchronize(), "run");
    std::vector<float> o((size_t) (nq * NH * HD)), nw(o.size());
    ck(cudaMemcpy(o.data(), d_old, o.size() * 4, cudaMemcpyDeviceToHost), "down");
    ck(cudaMemcpy(nw.data(), d_new, nw.size() * 4, cudaMemcpyDeviceToHost), "down");
    // a non-finite kernel output fails the case: the max() comparisons below would silently skip it
    const auto nonfinite = [](const std::vector<float>& v) {
        size_t k = 0;
        for (float x : v) k += std::isfinite(x) ? 0 : 1;
        return k;
    };
    const size_t bad_new = nonfinite(nw), bad_old = nonfinite(o);
    // 1. FP64 reference on a sample of queries
    double err_old = 0, err_new = 0, ref_scale = 0;
    std::vector<std::pair<size_t, double>> refs;   // the reference's values by their place in the output
    // NVFP4: the same sums with what the union kernel rounds to E4M3: the query's row under a power of two, keys, values, and
    // the probabilities times 256 against the largest
    std::vector<double> refs8;
    for (int64_t i = 0; i < nq; i += std::max<int64_t>(1, nq / 16)) {
        const int64_t w = steps[i * k::kStepCount + k::kStepWidth];
        const int32_t* sel = ids.data() + i * cap;
        for (int64_t h = 0; h < NH; ++h) {
            const int64_t kvh = h / (NH / NKV);
            std::vector<double> sco((size_t) w);
            double mx = -1e300;
            for (int64_t c = 0; c < w; ++c) {
                const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                double a = 0;
                for (int64_t d = 0; d < HD; ++d) {
                    const double kv = fmt == 3 ? f4v(kf4, row, d)
                                      : fmt == 2 ? q4v(k4, row, d)
                                      : fmt == 1 ? (double) kq[row * HD + d] * h2f(ks[row * 4 + d / 64]) : h2f(kh[row * HD + d]);
                    a += (double) q[(i * NH + h) * HD + d] * kv;
                }
                sco[c] = a / 16.0;
                mx = std::max(mx, sco[c]);
            }
            double l = 0;
            for (auto& x : sco) { x = std::exp(x - mx); l += x; }
            std::vector<double> a8((size_t) HD), s8((size_t) (fmt == 3 ? w : 0));
            double l8 = 0;
            if (fmt == 3) {
                const float* qr = q.data() + (i * NH + h) * HD;
                double top = 0, m8 = -1e300;
                for (int64_t d = 0; d < HD; ++d) top = std::max(top, (double) std::fabs(qr[d]));
                int e = 0;
                (void) std::frexp(top, &e);
                const double up = std::ldexp(1.0, 8 - e);   // the largest to [128, 256)
                std::vector<double> q8((size_t) HD);
                for (int64_t d = 0; d < HD; ++d) q8[(size_t) d] = e4m3(qr[d] * up) / up;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    double a = 0;
                    for (int64_t d = 0; d < HD; ++d) a += q8[(size_t) d] * e4m3(f4v(kf4, row, d));
                    s8[(size_t) c] = a / 16.0;
                    m8 = std::max(m8, s8[(size_t) c]);
                }
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double p = std::exp(s8[(size_t) c] - m8), p8 = e4m3(p * 256) / 256;
                    l8 += p >= std::ldexp(1.0, -14) ? p : 0;
                    for (int64_t d = 0; d < HD; ++d) a8[(size_t) d] += p8 * e4m3(f4v(vf4, row, d));
                }
            }
            for (int64_t d = 0; d < HD; ++d) {
                double a = 0;
                for (int64_t c = 0; c < w; ++c) {
                    const int64_t cell = sel[c], row = ((int64_t) table[cell / PS] * NKV + kvh) * PS + cell % PS;
                    const double vv = fmt == 3 ? f4v(vf4, row, d)
                                      : fmt == 2 ? q4v(v4, row, d)
                                      : fmt == 1 ? (double) vq[row * HD + d] * h2f(vs[row * 4 + d / 64]) : h2f(vh[row * HD + d]);
                    a += sco[c] * vv;
                }
                const double r = a / l;
                const size_t at = (size_t) ((i * NH + h) * HD + d);
                ref_scale = std::max(ref_scale, std::fabs(r));
                refs.emplace_back(at, r);
                if (fmt == 3) refs8.push_back(a8[(size_t) d] / l8);
                err_old = std::max(err_old, std::fabs(o[at] - r));
                err_new = std::max(err_new, std::fabs(nw[at] - r));
            }
        }
    }
    // 2. new vs old everywhere
    double diff = 0, scale = 0;
    for (size_t i = 0; i < o.size(); ++i) {
        diff = std::max(diff, (double) std::fabs(o[i] - nw[i]));
        scale = std::max(scale, (double) std::fabs(o[i]));
    }
    // 3. speed
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    float ms_old = 0, ms_new = 0;
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) old_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_old, e0, e1);
    cudaEventRecord(e0);
    for (int r = 0; r < reps; ++r) new_run();
    cudaEventRecord(e1);
    ck(cudaEventSynchronize(e1), "time");
    cudaEventElapsedTime(&ms_new, e0, e1);
    // 3. batch independence: queries [at, at + m) computed as their own batch, at offsets off the kernel's tile
    // grid, a batch of one, and the chunk's tail
    bool same = true;
    const int64_t subs[][2] = {{5, 37}, {1, 1}, {3, 1}, {7, 13}, {17, 16}, {nq / 2 + 1, 65}, {nq - 7, 7}, {nq - 1, 1}, {0, 129}};
    for (const auto& sb : subs) {
        const int64_t at = sb[0], m = std::min<int64_t>(sb[1], nq - at);
        if (at < 0 || m <= 0 || !alone) continue;
        float* d_sub = nullptr;
        ck(cudaMalloc(&d_sub, m * NH * HD * 4), "malloc");
        if (!k::qsa_prompt_attn_batch(d_q + at * NH * HD, pl, d_ids + at * cap, d_steps + at * k::kStepCount, cap, s, d_sub,
                                      m, nullptr))
            std::exit(2);
        std::vector<float> sub((size_t) (m * NH * HD));
        ck(cudaMemcpy(sub.data(), d_sub, sub.size() * 4, cudaMemcpyDeviceToHost), "down");
        const size_t bad_sub = nonfinite(sub);
        const bool eq = std::memcmp(sub.data(), nw.data() + at * NH * HD, sub.size() * 4) == 0 && bad_sub == 0;
        if (!eq) std::printf("  batch of %lld queries from %lld differs from the full chunk%s\n", (long long) m,
                             (long long) at, bad_sub ? " (non-finite values)" : "");
        same &= eq;
        cudaFree(d_sub);
    }
    // 4. the gate fused into the epilogue. int8 and fp16: the gated entry against the kernel's fp32 output plus
    // gate_attn. NVFP4: the gated entry takes the UNROTATED q and rotates q and the output itself, so it runs
    // against the whole unfused sequence, and both sides are timed.
    bool gate_same = true;
    if (fmt == 1 || fmt == 3) {
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        for (auto& x : qf) x = 3.0f * nd(rng);
        const float* d_qf = up(qf);
        uint16_t *d_a = nullptr, *d_b = nullptr;
        ck(cudaMalloc(&d_a, nq * NH * HD * 2), "malloc");
        ck(cudaMalloc(&d_b, nq * NH * HD * 2), "malloc");
        float *d_qr = nullptr, *d_at = nullptr;   // NVFP4: the rotated q and the attention's fp32 output
        if (fmt == 3) {
            ck(cudaMalloc(&d_qr, nq * NH * HD * 4), "malloc");
            ck(cudaMalloc(&d_at, nq * NH * HD * 4), "malloc");
        }
        auto fused_run = [&]() {
            if (!k::qsa_prompt_attn_gated(d_q, pl, d_ids, d_steps, cap, s, d_qf, d_a, nq, nullptr)) {
                std::fprintf(stderr, "qsa_prompt_attn_gated refused the pools\n");
                std::exit(2);
            }
        };
        auto ref_run = [&]() {
            if (fmt == 3) {   // rotate q, run the kernel on the rotated copy, rotate the output back, gate
                k::fwht256_cuda(d_q, d_qr, nq * NH, nullptr);
                if (!k::qsa_prompt_attn_batch(d_qr, pl, d_ids, d_steps, cap, s, d_at, nq, nullptr)) {
                    std::fprintf(stderr, "qsa_prompt_attn_batch refused the pools\n");
                    std::exit(2);
                }
                k::fwht256_inplace_cuda(d_at, nq * NH, nullptr);
                wavefire::prefill::gate_attn(d_at, d_qf, d_b, nq, nullptr);
            } else {
                wavefire::prefill::gate_attn(d_new, d_qf, d_b, nq, nullptr);
            }
        };
        fused_run();
        ref_run();
        std::vector<uint16_t> ga((size_t) (nq * NH * HD)), gb(ga.size());
        ck(cudaMemcpy(ga.data(), d_a, ga.size() * 2, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(gb.data(), d_b, gb.size() * 2, cudaMemcpyDeviceToHost), "down");
        const auto nonfinite16 = [](const std::vector<uint16_t>& v) {
            size_t k = 0;
            for (uint16_t b : v) k += std::isfinite(h2f(b)) ? 0 : 1;
            return k;
        };
        const size_t bad_ga = nonfinite16(ga), bad_gb = nonfinite16(gb);
        const bool eq = ga == gb && bad_ga == 0 && bad_gb == 0;
        if (!eq) std::printf("  the gated entry differs from attention + gate_attn%s\n",
                             bad_ga || bad_gb ? " (non-finite values)" : "");
        gate_same = eq;
        if (fmt == 3) {   // reps of each, interleaved, so any other load on the GPU hits both sides alike
            cudaEvent_t g0, g1;
            cudaEventCreate(&g0);
            cudaEventCreate(&g1);
            float t_ref = 0.0f, t_fused = 0.0f;
            for (int r = 0; r < reps; ++r) {
                cudaEventRecord(g0);
                ref_run();
                cudaEventRecord(g1);
                ck(cudaEventSynchronize(g1), "time");
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, g0, g1);
                t_ref += ms;
                cudaEventRecord(g0);
                fused_run();
                cudaEventRecord(g1);
                ck(cudaEventSynchronize(g1), "time");
                cudaEventElapsedTime(&ms, g0, g1);
                t_fused += ms;
            }
            std::printf("nvfp4 gate: unfused %.3f ms, fused %.3f ms per chunk\n", t_ref / (float) reps, t_fused / (float) reps);
            cudaEventDestroy(g0);
            cudaEventDestroy(g1);
        }
        cudaFree((void*) d_qf); cudaFree(d_a); cudaFree(d_b); cudaFree(d_qr); cudaFree(d_at);
    }
    // 5. int8: the union prompt kernel (the fast path for the 16-query-head shapes) must read a group stored with
    //    an inf scale as zero, not as 0 * inf = NaN. The union takes 16 query heads over 2 KV heads and refuses
    //    other geometries, so the check runs on that shape (the default shapes are Flash-Next's, 24 heads).
    //    Poison one selected cell's K and V scales, run the union kernel, and require every output value finite.
    bool union_ok = true;
    // 6. NVFP4, int8 and FP16: the union kernel, which the engine takes. For NVFP4 it turns its output back from the space of the
    //    stored keys, so the same turn again compares it with the reference; the gated entry is gate_attn over its rows.
    if (NH == 16 && fmt != 2) {
        const uint64_t us_bytes = k::qsa_prompt_union_scratch_bytes(nq);
        float *d_un = nullptr, *d_qf = nullptr;
        uint16_t *d_g = nullptr, *d_w = nullptr;
        void* d_us = nullptr;
        ck(cudaMalloc(&d_un, nq * NH * HD * 4), "malloc");
        ck(cudaMalloc(&d_g, nq * NH * HD * 2), "malloc");
        ck(cudaMalloc(&d_w, nq * NH * HD * 2), "malloc");
        ck(cudaMalloc(&d_us, us_bytes), "malloc");
        std::vector<float> qf((size_t) (nq * NH * 2 * HD));
        for (auto& x : qf) x = 3.0f * nd(rng);
        d_qf = const_cast<float*>(up(qf));
        const auto fail = [&](const char* what) { std::printf("  the union kernel %s\n", what), union_ok = false; };
        if (!k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, d_un, nullptr, nullptr, nq, d_us, us_bytes, nullptr) ||
            !k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, nullptr, d_qf, d_g, nq, d_us, us_bytes, nullptr))
            fail("refused the pools");
        ck(cudaDeviceSynchronize(), "union");
        const int32_t* tiles = static_cast<const int32_t*>((void*) (((uintptr_t) d_us + 255) & ~(uintptr_t) 255));
        wavefire::prefill::gate_attn(d_un, d_qf, d_w, nq, nullptr);
        if (fmt == 3) k::fwht256_inplace_cuda(d_un, nq * NH, nullptr);
        std::vector<float> un((size_t) (nq * NH * HD));
        std::vector<uint16_t> g(un.size()), w(un.size());
        ck(cudaMemcpy(un.data(), d_un, un.size() * 4, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(g.data(), d_g, g.size() * 2, cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(w.data(), d_w, w.size() * 2, cudaMemcpyDeviceToHost), "down");
        double e_ref = 0, e_new = 0;
        for (const auto& [at, v] : refs) e_ref = std::max(e_ref, std::fabs(un[at] - v));
        double e2 = 0, n2 = 0;
        for (size_t i = 0; i < un.size(); ++i) {
            const double d = un[i] - nw[i];
            e_new = std::max(e_new, std::fabs(d)), e2 += d * d, n2 += (double) nw[i] * nw[i];
        }
        const double rel = std::sqrt(e2 / std::max(n2, 1e-300));
        double own = 0;   // rel: from the exact sums; own: from the ones with its roundings
        if (fmt == 3) {
            double d2 = 0, r2 = 0;
            for (size_t i = 0; i < refs.size(); ++i) d2 += std::pow(un[refs[i].first] - refs8[i], 2), r2 += refs8[i] * refs8[i];
            own = std::sqrt(d2 / r2);
        }
        const size_t bad = nonfinite(un);
        long wide = 0;   // tiles whose union passed the cap: their queries take the kernel of one query a block
        const int64_t groups = (nq + 7) / 8, tile_bytes = (int64_t) (us_bytes - 256 - (uint64_t) nq * 36) / groups;
        for (int64_t t = 0; t < groups; ++t) {
            int32_t count = 0;
            ck(cudaMemcpy(&count, (const char*) tiles + t * tile_bytes, 4, cudaMemcpyDeviceToHost), "down");
            wide += count < 0;
        }
        // the rows as int8 for the next product: each under the scale of its largest value, every code the nearest
        int8_t* d_c = nullptr;
        float* d_sc = nullptr;
        ck(cudaMalloc(&d_c, nq * NH * HD), "malloc");
        ck(cudaMalloc(&d_sc, nq * 4), "malloc");
        (void) k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, nullptr, d_qf, d_g, nq, d_us, us_bytes, nullptr, d_c, d_sc);
        std::vector<int8_t> codes((size_t) (nq * NH * HD));
        std::vector<float> scales((size_t) nq);
        ck(cudaMemcpy(codes.data(), d_c, codes.size(), cudaMemcpyDeviceToHost), "down");
        ck(cudaMemcpy(scales.data(), d_sc, scales.size() * 4, cudaMemcpyDeviceToHost), "down");
        long rows_off = 0;
        for (int64_t i = 0; i < nq; ++i) {
            const size_t at = (size_t) (i * NH * HD), n = (size_t) (NH * HD);
            double most = 0, off = 0;
            int top = 0;
            for (size_t j = at; j < at + n; ++j) {
                most = std::max(most, std::fabs((double) h2f(g[j])));
                off = std::max(off, std::fabs((double) codes[j] * scales[(size_t) i] - (double) h2f(g[j])));
                top = std::max(top, std::abs((int) codes[j]));
            }
            rows_off += top != 127 || std::fabs(scales[(size_t) i] * 127.0 / most - 1.0) > 1e-5 || off > 0.501 * scales[(size_t) i];
        }
        if (rows_off) std::printf("  %ld of %lld rows have the wrong int8 scale or codes\n", rows_off, (long long) nq), fail("writes wrong int8 rows");
        cudaFree(d_c);
        cudaFree(d_sc);
        cudaEvent_t u0, u1;
        cudaEventCreate(&u0);
        cudaEventCreate(&u1);
        float ms = 0.f;
        cudaEventRecord(u0);
        for (int r = 0; r < reps; ++r)
            (void) k::qsa_prompt_attn_union(d_q, pl, d_ids, d_steps, cap, s, nullptr, d_qf, d_g, nq, d_us, us_bytes, nullptr);
        cudaEventRecord(u1);
        ck(cudaEventSynchronize(u1), "time");
        cudaEventElapsedTime(&ms, u0, u1);
        // over an NVFP4 cache it works in E4M3: held to the double sums with the same roundings, but
        // for the probabilities, which it rounds against the largest score so far and not the largest of all
        if (bad || (fmt == 3 ? own > 0.015 || rel > 0.12 : e_ref > 2e-3 * ref_scale || e_new > 3e-3 * scale)) fail("is off the reference");
        if (g != w) fail("gates its rows other than gate_attn");
        std::printf("%s the union kernel: vs FP64 %.3g, vs the kernel of one query a block %.3g, rms %.4f of the output's, %.4f with its own roundings; %ld of %lld tiles too wide; %.3f ms per chunk\n",
                    union_ok ? "ok  " : "FAIL", e_ref, e_new, rel, own, wide, (long long) groups, ms / (float) reps);
        for (void* x : {(void*) d_un, (void*) d_g, (void*) d_w, (void*) d_qf, d_us}) cudaFree(x);
    }
    if (fmt == 1) {
        k::QsaShapes us = s;
        us.n_head = 16;
        std::vector<float> uq((size_t) nq * us.n_head * HD);
        for (auto& x : uq) x = nd(rng) * 2.0f;
        const float* d_uq = up(uq);
        const int32_t cell = ids[0];   // query 0's first selected cell: in tile 0's union, KV head 0
        const int64_t row = ((int64_t) table[cell / PS] * NKV + 0) * PS + cell % PS;
        const uint16_t inf_scale = 0x7C00;
        ck(cudaMemcpy((char*) pl.k_scale + row * 4 * 2, &inf_scale, 2, cudaMemcpyHostToDevice), "poison k scale");
        ck(cudaMemcpy((char*) pl.v_scale + row * 4 * 2, &inf_scale, 2, cudaMemcpyHostToDevice), "poison v scale");
        float* d_union = nullptr;
        ck(cudaMalloc(&d_union, (size_t) nq * us.n_head * HD * 4), "malloc");
        void* d_uscratch = nullptr;
        const uint64_t uscratch = k::qsa_prompt_union_scratch_bytes(nq);
        ck(cudaMalloc(&d_uscratch, uscratch), "malloc");
        if (!k::qsa_prompt_attn_union(d_uq, pl, d_ids, d_steps, cap, us, d_union, nullptr, nullptr, nq, d_uscratch,
                                      uscratch, nullptr)) {
            std::fprintf(stderr, "qsa_prompt_attn_union refused the pools\n");
            std::exit(2);
        }
        ck(cudaDeviceSynchronize(), "union");
        std::vector<float> un((size_t) nq * us.n_head * HD);
        ck(cudaMemcpy(un.data(), d_union, un.size() * 4, cudaMemcpyDeviceToHost), "down");
        long badu = 0;
        for (float f : un) badu += std::isfinite(f) ? 0 : 1;
        if (badu) {
            std::printf("  the union kernel read %ld non-finite value(s) from a poisoned group\n", badu);
            union_ok = false;
        }
        cudaFree((void*) d_uq);
        cudaFree(d_union);
        cudaFree(d_uscratch);
    }
    const bool tc_bounds = fmt != 2;   // int8, fp16 and NVFP4 take the tensor-core bounds, q4_0 the looser 4-bit ones
    const bool ok1 = tc_bounds ? err_new <= 1.5e-3 * ref_scale : err_new <= std::max(4.0 * err_old, 1e-6 * ref_scale);
    const bool ok2 = (tc_bounds ? diff <= 2e-3 * scale : diff <= 1e-4 * scale) && same && gate_same;
    const bool okf = bad_new == 0 && bad_old == 0;   // every output sample must be finite to mean anything
    const uint64_t hash = fnv1a(nw.data(), nw.size() * sizeof(float));
    const char* name = fmt == 3 ? "nvfp4" : fmt == 2 ? "q4_0" : fmt == 1 ? "int8" : "fp16";
    std::printf("%s %s ctx %lld, %lld queries: vs FP64 old %.3g new %.3g (output scale %.3g); new vs old %.3g (%.2g of "
                "scale); batch-independent %s; %.3f -> %.3f ms per chunk (%.2fx) hash 0x%016llx%s\n",
                ok1 && ok2 && okf ? "PASS" : "FAIL", name,
                (long long) ctx, (long long) nq, err_old,
                err_new, ref_scale, diff, diff / scale, same ? "yes" : "NO", ms_old / reps, ms_new / reps, ms_old / ms_new,
                (unsigned long long) hash,
                bad_new || bad_old ? " NON-FINITE OUTPUT" : "");
    if (bad_new || bad_old)
        std::printf("  %zu non-finite new-kernel values, %zu old-kernel (a non-finite output is a failure, the "
                    "error maxima cannot see it)\n", bad_new, bad_old);
    cudaFree((void*) d_ids); cudaFree((void*) d_steps); cudaFree((void*) d_q); cudaFree(d_old); cudaFree(d_new);
    cudaFree(scratch);
    cudaFree((void*) pl.k_q); cudaFree((void*) pl.v_q); cudaFree((void*) pl.k_scale); cudaFree((void*) pl.v_scale);
    cudaFree((void*) pl.k_pool); cudaFree((void*) pl.v_pool); cudaFree((void*) pl.page_table);
    cudaFree((void*) pl.k_q4); cudaFree((void*) pl.v_q4);
    return ok1 && ok2 && okf && union_ok ? 0 : 1;
}
}  // namespace

int main(int argc, char** argv) {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int64_t ctx = argc > 1 ? std::atoll(argv[1]) : 32768;
    const int64_t nq = argc > 2 ? std::atoll(argv[2]) : 2048;
    const int reps = argc > 3 ? std::atoi(argv[3]) : 5;
    wavefire::models::qwen4exp::active_shape_index_ref() = wavefire::models::qwen4exp::kA3bShape;
    int fails = 0;
    fails += run(3, ctx, nq, reps);   // NVFP4
    fails += run(3, 1500, std::min<int64_t>(nq, 1500), reps);   // short context: the selection is every cell
    fails += run(3, 2100, std::min<int64_t>(nq, 256), reps);    // the identity-to-sparse edge
    fails += run(1, ctx, nq, reps);   // int8
    fails += run(1, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(1, 2100, std::min<int64_t>(nq, 256), reps);
    fails += run(3, 6000, std::min<int64_t>(nq, 512), reps);    // unions of a middling width
    fails += run(0, ctx, nq, reps);   // FP16
    fails += run(0, 1500, std::min<int64_t>(nq, 1500), reps);
    fails += run(0, 2100, std::min<int64_t>(nq, 256), reps);
    std::printf("FAILURES: %d\n", fails);
    return fails;
}
