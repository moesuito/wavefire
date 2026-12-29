// tests/models/museglimmer/window_bits_test.cpp - the same 16 tokens at the same positions cut into different decode windows leave
// the same logits after every row, bit for bit, so a greedy reply does not hang on how many drafts its windows took.  After a
// prompt of 3,000 tokens, and again deep in the context.  Needs a Muse Glimmer pack (argument or WAVEFIRE_MUSEGLIMMER_PACK) and a
// GPU; exits 77 without either.
// Then a greedy reply to a real prompt, one row a window, and again through the drafter's paths and its trees, whose windows hold
// drafts that turn out wrong: every window's kept rows leave the logits the one-row windows left.
#include "models/museglimmer/adapter.hpp"
#include "models/museglimmer/drafter.hpp"

#include "wavefire/kernels/sampler.hpp"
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
// data/bench/museglimmer/conv.ids: a chat turn that asks for about 600 words
const std::vector<int32_t> kPrompt = {200000, 200022, 15651, 200023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29328, 618,
    24227, 101712, 17553, 71234, 368, 111198, 67059, 38, 220, 837, 34, 25, 2974, 25, 1675, 1574, 34956, 300, 9762, 38, 220, 36,
    1574, 7533, 290, 10116, 41712, 393, 1789, 3623, 4568, 25, 392, 2540, 1217, 1566, 35538, 341, 7935, 14479, 335, 25, 392,
    13929, 811, 1217, 1941, 130639, 26001, 18870, 2467, 290, 43910, 917, 6639, 6050, 24, 4414, 12485, 4298, 328, 290, 1941,
    3020, 537, 1867, 7935, 13915, 335, 25, 392, 1556, 1217, 12485, 511, 1352, 290, 43910, 4651, 24, 2203, 486, 262, 13544, 3495,
    537, 113026, 4097, 511, 110118, 393, 290, 46103, 22383, 39, 641, 702, 1161, 393, 853, 55985, 18870, 537, 10453, 20276, 1574,
    15, 14757, 73965, 38, 392, 2540, 706, 392, 13929, 811, 706, 392, 1556, 4205, 200008, 200022, 1556, 200023, 51015, 1659, 262,
    410, 61933, 55738, 610, 315, 186875, 7970, 24, 517, 262, 14065, 3234, 323, 1789, 26, 15671, 220, 5839, 6631, 26, 200008,
    200022, 140680};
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

void read(model::ModelSession& s, const std::vector<int32_t>& prompt, int64_t from) {
    model::PrefillRequest p;
    p.tokens = prompt.data(), p.n_tokens = p.total_tokens = (int) prompt.size(), p.pos = from;
    need(s.prefill_chunk(p), "prefill");
}

void through_drafts(model::ModelSession& s, int vocab, const std::vector<int32_t>& prompt, int64_t from, int kReply, bool draw, const char* where) {
    kernels::SamplerParams sp;   // the draw of a token hangs on its place in the reply alone
    sp.temperature = 1.f, sp.top_k = 64, sp.top_p = 0.95f, sp.seed = 7;
    read(s, prompt, from);
    const int64_t P = from + (int64_t) prompt.size();
    std::vector<int32_t> plain;   // plain[i]: the pick after position P - 1 + i
    std::vector<std::vector<float>> logits((size_t) kReply);
    int32_t tok = prompt.back();
    for (int i = 0; i < kReply; ++i) {
        logits[(size_t) i].resize((size_t) vocab);
        int32_t pick = 0;
        model::DecodeRequest r;
        r.tokens = &tok, r.n_tokens = 1, r.pos = P - 1 + i, r.row_tokens = &pick, r.logits = logits[(size_t) i].data();
        if (draw) sp.counter = (uint64_t) i, r.sampling = &sp;
        need(s.decode_window(r), "decode");
        plain.push_back(tok = pick);
    }
    std::vector<float> l((size_t) vocab);
    for (const bool tree : {false, true}) {
        models::museglimmer::draft_trees() = tree;
        read(s, prompt, from);   // the drafter's rings from the prompt on again
        long windows = 0, trees = 0, bad = 0, kept = 0;
        std::string first;
        int32_t anchor = prompt.back();
        for (int at = 0; at + 17 < kReply;) {   // the anchor stands at position P - 1 + at
            int32_t w[16] = {anchor}, picks[16] = {};
            float conf[16] = {};
            int n = 0;
            need(s.draft_begin(anchor, P - 1 + at, 15), "draft_begin");
            need(s.draft_end(w + 1, conf, 15, n, {}), "draft_end");
            const bool offered = n > 0 && conf[0] > 1.5f;
            if (!offered) n = std::min(n, 1 + (int) (windows * 5 % 15));   // paths of every length
            int took = -1;
            model::DecodeRequest r;
            r.tokens = w, r.n_tokens = n + 1, r.pos = P - 1 + at, r.row_tokens = picks, r.logits = l.data();
            if (offered) r.tree_accepted = &took;
            if (draw) sp.counter = (uint64_t) at, r.sampling = &sp;
            need(s.decode_window(r), "decode");
            int a = 0;
            if (took >= 0) a = took, ++trees;   // the kept path's picks and its last row's logits
            else {
                while (a < n && picks[a] == w[a + 1]) ++a;
                if (a < n) {   // the last kept row's logits: its window once more, without the wrong drafts
                    r.n_tokens = a + 1;
                    need(s.decode_window(r), "decode");
                }
            }
            const std::vector<float>& want = logits[(size_t) (at + a)];
            long d = 0;
            double most = 0;
            for (int i = 0; i < vocab; ++i)
                if (std::memcmp(&l[(size_t) i], &want[(size_t) i], 4)) ++d, most = std::max(most, (double) std::fabs(l[(size_t) i] - want[(size_t) i]));
            bool same = d == 0;
            for (int i = 0; i <= a; ++i) same = same && picks[i] == plain[(size_t) (at + i)];
            if (std::getenv("DBG") && !same) { std::printf("  window %ld pos %d kept %d logits off %ld max %g picks", windows, (int) (P - 1 + at), a, d, most); for (int i = 0; i <= a; ++i) std::printf(" %d%s", picks[i], picks[i] == plain[(size_t) (at + i)] ? "" : "!"); std::printf("\n"); }
            if (!same && first.empty())
                first = "first at window " + std::to_string(windows) + ", position " + std::to_string(P - 1 + at) + ", " + std::to_string(n + 1) +
                        " rows, " + std::to_string(a) + " drafts kept, logits off by up to " + std::to_string(most);
            bad += !same;
            ++windows, kept += a + 1;
            at += a + 1;
            anchor = plain[(size_t) (at - 1)];
        }
        std::printf("%s %s, a reply through %s: %ld windows (%ld trees), %.2f tokens each, %ld with other logits %s\n", bad ? "FAIL" : "ok  ", where,
                    tree ? "trees" : "paths", windows, trees, (double) kept / (double) windows, bad, first.c_str());
        g_failures += bad != 0;
        if (kept <= windows || (trees > 0) != tree) {
            std::printf("FAIL %s: no draft was kept, or no tree verified\n", where);
            ++g_failures;
        }
    }
    models::museglimmer::draft_trees() = false;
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
    req.draft = true, req.spec = 16;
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
    through_drafts(s, vocab, kPrompt, 0, 300, false, "a short prompt");
    through_drafts(s, vocab, kPrompt, 0, 400, true, "a short prompt, tokens drawn");
    through_drafts(s, vocab, kPrompt, 120000, 100, true, "the same deep");
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
