#include "stage_times.hpp"

#include "wavefire/core/device_copy.hpp"
#include "wavefire/core/diag.hpp"
#include "wavefire/kernels/elementwise.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>

namespace wavefire::prefill::detail {

StageTimes::~StageTimes() {
    if (dev_ != nullptr) cudaFree(dev_);
}

void StageTimes::put(const char* stage, cudaStream_t s) {
    if (!core::diagnostics().profile || names_.size() >= (size_t) kMarks) return;
    if (dev_ == nullptr && cudaMalloc((void**) &dev_, kMarks * sizeof *dev_) != cudaSuccess) {
        (void) cudaGetLastError();
        dev_ = nullptr;
        return;
    }
    kernels::gpu_stamp(dev_, (int) names_.size(), s);
    names_.push_back(stage);
}

std::string StageTimes::take() {
    if (names_.empty()) return {};
    std::vector<unsigned long long> t(names_.size());
    const bool ok = core::device_copy(t.data(), dev_, t.size() * sizeof t[0], cudaMemcpyDeviceToHost) == cudaSuccess;
    constexpr double kTicksPerMs = 1e5;   // the card's 100 MHz clock
    std::vector<std::pair<const char*, double>> sum;
    for (size_t i = 1; ok && i < t.size(); ++i) {
        if (names_[i] == nullptr) continue;
        auto it = std::find_if(sum.begin(), sum.end(), [&](const auto& p) { return std::strcmp(p.first, names_[i]) == 0; });
        if (it == sum.end()) it = sum.insert(sum.end(), {names_[i], 0.0});
        it->second += (double) (t[i] - t[i - 1]) / kTicksPerMs;
    }
    names_.clear();
    std::sort(sum.begin(), sum.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::string out;
    for (const auto& [name, ms] : sum) {
        char b[96];
        std::snprintf(b, sizeof b, "%s%s %.1f", out.empty() ? "" : ", ", name, ms);
        out += b;
    }
    return out;
}

}  // namespace wavefire::prefill::detail
