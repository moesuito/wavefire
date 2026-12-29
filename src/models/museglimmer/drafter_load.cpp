// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' BF16 kernel projections rounded to NVFP4 (a quarter of the reads and of the memory;
// only drafts depend on them), the selector BF16 as stored, the norms' and base kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "wavefire/core/device_copy.hpp"
#include "wavefire/core/loader.hpp"
#include "wavefire/kernels/nvfp4_planes.hpp"
#include "wavefire/log.hpp"
#include "wavefire/platform/file.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

namespace wavefire::models::museglimmer {
namespace {
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

// A BF16 matrix rounded to NVFP4 planes: a scale of the matrix, a UE4M3 one for 16 values of a row, codes in E2M1.
bool MuseGlimmerModel::nvfp4_of_bf16(const std::string& name, int64_t rows, int64_t cols, Mat& m, std::string& err) {
    namespace np = kernels::nvfp4p;
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows || !np::fits(rows, cols)) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return false;
    }
    std::vector<uint16_t> raw((size_t) (rows * cols));
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return false;
    }
    const auto value = [&](int64_t r, int64_t k) {
        const uint32_t u = (uint32_t) raw[(size_t) (r * cols + k)] << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    };
    uint16_t top = 0;
    for (const uint16_t v : raw) top = std::max<uint16_t>(top, v & 0x7fff);
    const uint32_t tb = (uint32_t) top << 16;
    float scale;
    std::memcpy(&scale, &tb, 4);
    scale = scale > 0.f ? scale / (6.f * 448.f) : 1.f;
    std::vector<uint8_t> planes(np::bytes(rows, cols), 0);
    const size_t scales = np::scale_offset(rows, cols);
    const auto some = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r)
            for (int64_t g = 0; g < cols / 16; ++g) {
                float most = 0.f;
                for (int k = 0; k < 16; ++k) most = std::max(most, std::fabs(value(r, g * 16 + k)));
                const float want = most / (6.f * scale);   // at most 448
                int e = 0;
                uint8_t sb = 0;
                float got = 0.f;
                if (want >= 0x1p-6f) {
                    std::frexp(want, &e);
                    int q = (int) std::lround(std::ldexp(want, 4 - e));   // 8 .. 16 eighths of 2^(e - 1)
                    if (q == 16) q = 8, ++e;
                    sb = (uint8_t) std::min(((e + 6) << 3) | (q & 7), 126);
                    got = std::ldexp((float) (8 + (sb & 7)), (sb >> 3) - 10);
                } else {
                    sb = (uint8_t) std::lround(want * 512.f);
                    got = (float) sb / 512.f;
                }
                planes[scales + (size_t) np::scale_index(r, g, cols)] = sb;
                if (got == 0.f) continue;
                for (int k = 0; k < 16; ++k) {
                    const float v = value(r, g * 16 + k), a = std::fabs(v) / (got * scale);
                    const int code = a < .25f ? 0 : a < .75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.f ? 6 : 7;
                    planes[(size_t) (r * (cols / 2) + g * 8 + k / 2)] |= (uint8_t) ((code | (v < 0.f ? 8 : 0)) << (4 * (k & 1)));
                }
            }
    };
    std::vector<std::thread> pool;
    const int64_t n = std::clamp<int64_t>((int64_t) std::thread::hardware_concurrency() / 2, 1, 8), per = (rows + n - 1) / n;
    for (int64_t i = 0; i < n; ++i) pool.emplace_back(some, std::min(rows, i * per), std::min(rows, (i + 1) * per));
    for (std::thread& th : pool) th.join();
    void* p = device_buf(planes.size());
    float* sp = (float*) device_buf(4);
    if (!p || !sp || core::device_copy(p, planes.data(), planes.size(), cudaMemcpyHostToDevice) != cudaSuccess ||
        core::device_copy(sp, &scale, 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return false;
    }
    m.w = static_cast<const uint8_t*>(p), m.rows = rows, m.K = cols, m.scale = sp;
    weight_bytes_ += planes.size();
    return true;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
            !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
            !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
            !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err))
            return false;
        if (!nvfp4_of_bf16(b + "attn_conv.weight", dyn, E, L.conv_a, err) || !nvfp4_of_bf16(b + "ffn_conv.weight", dyn, E, L.conv_f, err) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    wavefire::log::info("wavefire museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card",
                      d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

}  // namespace wavefire::models::museglimmer
