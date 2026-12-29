#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace wavefire::prefill::detail {

/// --profile: where a prompt's time on the card goes. mark() puts a stamp on the compute stream after a stage's work, so
/// nothing waits for it, and a stage's time is what passed since the stamp before: its kernels and what they waited for.
class StageTimes {
public:
    ~StageTimes();
    /// The stream reached a point no stage is charged for: the start of a chunk.
    void start(cudaStream_t s) { put(nullptr, s); }
    /// `stage` (a literal) ended here.
    void mark(const char* stage, cudaStream_t s) { put(stage, s); }
    /// The times by stage since the last call, largest first, after the stream has finished; empty without stamps.
    std::string take();

private:
    static constexpr int kMarks = 16384;
    void put(const char* stage, cudaStream_t s);
    unsigned long long* dev_ = nullptr;
    std::vector<const char*> names_;
};

}  // namespace wavefire::prefill::detail
