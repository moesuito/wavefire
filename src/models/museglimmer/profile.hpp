// src/models/museglimmer/profile.hpp - --profile: where a lone conversation's round goes, by GPU time stamps.
//
// A round is a window's graph, what follows it (the picks, the kept rows, the drafter's context) and the next block's
// drafts. Each part starts with a stamp and ends every stage with one, a one-thread kernel that writes the card's clock.
// The time between two parts is the card waiting for the host. A stamp costs a launch, so a round is slower than without
// them: for shares, not for A/B timing.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace wavefire::models::museglimmer {

/// Stage times by name, in the order the stages first came.
class StageSums {
public:
    void add(const char* name, double ms);
    /// "name 1.23 name 0.45 ...", each over `rounds`; the sums start again.
    std::string take(int rounds);

private:
    std::vector<std::pair<std::string, double>> sums_;
};

class RoundProfile {
public:
    enum Part { Window, After, Draft, kParts };
    static constexpr int kMarks = 1024;    ///< a part's stamps at most; later ones are dropped
    static constexpr int kRounds = 100;    ///< a report every so many rounds

    ~RoundProfile();
    bool init(int device, std::string& err);
    /// The first stamp of a part. The window's marks are captured in its graph: a replay writes the same slots.
    void start(Part p, cudaStream_t s);
    /// The end of a stage of the part begun last.
    void mark(const char* name, cudaStream_t s);
    void host(const char* name, double ms) { host_.add(name, ms); }
    /// Every stamp of the round has landed: adds them up, and logs a report when it is due.
    void round();

private:
    unsigned long long* dev_ = nullptr;
    std::vector<unsigned long long> read_;
    std::vector<const char*> names_[kParts];   // stage i ends at the part's stamp i + 1
    Part part_ = Window;
    double ms_per_tick_ = 0;
    unsigned long long draft_end_ = 0;         // the last round's
    int rounds_ = 0;
    StageSums gpu_, host_;
};

}  // namespace wavefire::models::museglimmer
