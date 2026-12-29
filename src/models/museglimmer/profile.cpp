// src/models/museglimmer/profile.cpp - see profile.hpp.
#include "models/museglimmer/profile.hpp"

#include "wavefire/core/device_copy.hpp"
#include "wavefire/gpu/runtime.hpp"
#include "wavefire/kernels/elementwise.hpp"
#include "wavefire/log.hpp"

#include <cstdio>

namespace wavefire::models::museglimmer {

void StageSums::add(const char* name, double ms) {
    for (auto& [n, sum] : sums_)
        if (n == name) {
            sum += ms;
            return;
        }
    sums_.emplace_back(name, ms);
}

std::string StageSums::take(int rounds) {
    std::string out;
    char b[96];
    double total = 0;
    for (const auto& [name, ms] : sums_) {
        std::snprintf(b, sizeof b, "%s %.3f, ", name.c_str(), ms / rounds);
        out += b;
        total += ms;
    }
    std::snprintf(b, sizeof b, "total %.3f", total / rounds);
    sums_.clear();
    return out + b;
}

RoundProfile::~RoundProfile() {
    if (dev_) cudaFree(dev_);
}

bool RoundProfile::init(int device, std::string& err) {
    const size_t bytes = (size_t) kParts * kMarks * sizeof(unsigned long long);
    if (cudaMalloc((void**) &dev_, bytes) != cudaSuccess || cudaMemset(dev_, 0, bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for --profile's stamps";
        return false;
    }
    read_.assign((size_t) kParts * kMarks, 0);
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, device) != hipSuccess || khz <= 0) khz = 100000;
    ms_per_tick_ = 1.0 / khz;
    return true;
}

void RoundProfile::start(Part p, cudaStream_t s) {
    part_ = p;
    names_[p].clear();
    kernels::gpu_stamp(dev_ + (size_t) p * kMarks, 0, s);
}

void RoundProfile::mark(const char* name, cudaStream_t s) {
    std::vector<const char*>& names = names_[part_];
    if ((int) names.size() + 1 >= kMarks) return;
    names.push_back(name);
    kernels::gpu_stamp(dev_ + (size_t) part_ * kMarks, (int) names.size(), s);
}

void RoundProfile::round() {
    if (names_[Window].empty()) return;
    if (core::device_copy(read_.data(), dev_, read_.size() * sizeof read_[0], cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    const auto add = [&](StageSums& to, const char* name, unsigned long long from, unsigned long long at) {
        if (from != 0 && at > from) to.add(name, (double) (at - from) * ms_per_tick_);
    };
    static constexpr const char* kIdle[kParts] = {"[card waits for the window]", "[card waits for the picks' launch]",
                                                  "[card waits for the drafter]"};
    unsigned long long prev = draft_end_;
    for (int p = 0; p < kParts; ++p) {
        if (names_[p].empty()) continue;
        const unsigned long long* t = read_.data() + (size_t) p * kMarks;
        add(gpu_, kIdle[p], prev, t[0]);
        for (size_t i = 0; i < names_[p].size(); ++i) add(gpu_, names_[p][i], t[i], t[i + 1]);
        prev = t[names_[p].size()];
    }
    draft_end_ = prev;
    if (++rounds_ < kRounds) return;
    log::info("wavefire profile", "museglimmer, ms a round over %d rounds, on the card: %s", rounds_, gpu_.take(rounds_).c_str());
    log::info("wavefire profile", "museglimmer, ms a round over %d rounds, on the host: %s", rounds_, host_.take(rounds_).c_str());
    rounds_ = 0;
}

}  // namespace wavefire::models::museglimmer
