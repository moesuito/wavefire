// tests/models/museglimmer/window_bits_test.cpp - the same 16 tokens at the same positions cut into different decode windows leave
// the same logits after every row, bit for bit, so a greedy reply does not hang on how many drafts its windows took.  After a
// prompt of 3,000 tokens, and again deep in the context.  Needs a Muse Glimmer pack (argument or WAVEFIRE_MUSEGLIMMER_PACK) and a
// GPU; exits 77 without either.
#include "models/museglimmer/adapter.hpp"

#include "wavefire/program/options.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

using namespace wavefire;

namespace {

int g_failures = 0;
void need(const model::Result& e, const char* what) {
    if (!e.ok()) {
        std::fprintf(stderr, "%s: %s\n", what, e.message.c_str());
        std::exit(1);
    }
}
int32_t token_at(int64_t i) { return 1000 + (int32_t) ((i * 7919) % 100000); }

// the logits after each window of `cut` over the 16 tokens at `at`, by the row they follow
std::map<int, std::vector<float>> windows(model::ModelSession& s, int vocab, int64_t at, const std::vector<int>& cut) {
    std::map<int, std::vector<float>> out;
    int32_t tok[16], picks[16];
    for (int i = 0; i < 16; ++i) tok[i] = token_at(at + i);
    int row = 0;
    for (const int n : cut) {
        std::vector<float> l((size_t) vocab);
        model::DecodeRequest r;
        r.tokens = tok + row, r.n_tokens = n, r.pos = at + row, r.row_tokens = picks, r.logits = l.data();
        need(s.decode_window(r), "decode");
        row += n;
        out[row - 1] = std::move(l);
    }
    return out;
}

void at_depth(model::ModelSession& s, int vocab, int64_t at, const char* where) {
    const std::vector<int> ones(16, 1);
    const auto base = windows(s, vocab, at, ones);
    for (const std::vector<int>& cut : {ones, std::vector<int>{16}, {8, 8}, {9, 7}, {2, 14}, {3, 13}, {4, 12}, {5, 5, 6}, {7, 9}, {1, 15}, {10, 6}}) {
        std::string name;
        for (int n : cut) name += (name.empty() ? "" : "+") + std::to_string(n);
        if (cut == ones) name = "ones again";
        long bad = 0;
        double most = 0;
        std::string rows;
        for (const auto& [row, l] : windows(s, vocab, at, cut)) {
            const std::vector<float>& b = base.at(row);
            long d = 0;
            for (size_t i = 0; i < l.size(); ++i) {
                if (std::memcmp(&l[i], &b[i], 4) == 0) continue;
                ++d;
                most = std::max(most, (double) std::fabs(l[i] - b[i]));
            }
            if (d) rows += " " + std::to_string(row);
            bad += d;
        }
        std::printf("%s %s, windows of %s: %ld logits differ from one-row windows'", bad ? "FAIL" : "ok  ", where, name.c_str(), bad);
        if (bad) std::printf(" (rows%s, by up to %.3g)", rows.c_str(), most);
        std::printf("\n");
        g_failures += bad != 0;
    }
}

}  // namespace

int main(int argc, char** argv) {
    const char* env = std::getenv("WAVEFIRE_MUSEGLIMMER_PACK");
    const std::string pack = argc > 1 ? argv[1] : env ? env : "";
    int devices = 0;
    if (pack.empty() || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no Muse Glimmer pack (argument or WAVEFIRE_MUSEGLIMMER_PACK) or no GPU\n");
        return 77;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::museglimmer::make_adapter();
    model::LoadRequest req;
    req.paths = {pack};
    req.max_context = 131072;
    req.sessions = 1;
    req.kv = "nvfp4";
    model::Started started;
    need(a->start(req, started), "start");
    model::ModelSession& s = *started.sessions.front();
    need(s.prepare(), "prepare");
    need(s.kv_back(131072), "kv_back");
    const int vocab = (int) started.model->desc().n_vocab;
    std::vector<int32_t> prompt(3000);
    for (const int64_t from : {(int64_t) 0, (int64_t) 120000}) {
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = token_at(from + (int64_t) i);
        model::PrefillRequest p;
        p.tokens = prompt.data(), p.n_tokens = p.total_tokens = (int) prompt.size(), p.pos = from;
        need(s.prefill_chunk(p), "prefill");
        at_depth(s, vocab, from + (int64_t) prompt.size(), from ? "deep" : "after 3,000 tokens");
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
