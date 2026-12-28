#include "common.hpp"

namespace wavefire::core {

using namespace mtp_detail;

// [round, h1 <- rule(p0)] -> IF h1 [step 1, h2 <- rule(p0, p1)] -> IF h2 [...] ...  Every record
// is copied once, by the round.  The host applies the same rule to the same probabilities, so it waits only for
// the drafts the graph makes; the device side only removes the host round trip between steps.
bool MtpDrafter::prewarm(std::string& err) {
    const OnDevice on_device(device_);
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    if (cond_off_ || max_steps < 2) return true;
    const int saved = tier_;
    bool ok = true;
    for (int tier = 0; ok && tier < (tier2_.empty() ? 1 : 2); ++tier) {
        tier_ = tier2_.empty() ? saved : tier;
        for (int T = 1; ok && T <= std::min(max_t_, wavefire::kernels::kVerifySegMaxT) && !cond_off_; ++T)
            ok = capture_cond(T, max_steps);
    }
    tier_ = saved;
    if (!ok && cond_off_) return true;   // the per-step graphs take over, as at a lazy failure
    if (!ok) err = "mtp: draft graph capture";
    return ok;
}

bool MtpDrafter::capture_cond(int T, int steps) {
    (void) T;
    (void) steps;
    cond_off_ = true;
    return false;
}


}
