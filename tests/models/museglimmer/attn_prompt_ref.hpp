#pragma once
// tests/models/museglimmer/attn_prompt_ref.hpp - the prompt attention's method in double: queries, keys and values in
// E4M3, a softmax over runs of 64 keys against the largest score so far, probabilities rounded to E4M3 of p x 256.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace wavefire::tests {

/// To the nearest E4M3 number, ties to even, at most 448.
inline double e4m3(double x) {
    const double a = std::fabs(x);
    if (a == 0) return 0;
    const double ulp = std::ldexp(1.0, std::max(std::ilogb(a), -6) - 3);
    return std::copysign(std::min(std::nearbyint(a / ulp) * ulp, 448.0), x);
}

/// The same with ties away from zero, as the kernel rounds an fp16 or int8 cache's values.
inline double e4m3_up(double x) {
    const double a = std::fabs(x);
    if (a == 0) return 0;
    const double ulp = std::ldexp(1.0, std::max(std::ilogb(a), -6) - 3);
    return std::copysign(std::min(std::floor(a / ulp + 0.5) * ulp, 448.0), x);
}

/// One row of a head: `q` [hd] over keys lo .. hi, key j's channels at k(j) and v(j), rounded already; the output before the gate.
template<class K, class V>
std::vector<double> attn_prompt_ref(const float* q, int hd, int64_t lo, int64_t hi, K&& k, V&& v) {
    double top = 0;
    for (int i = 0; i < hd; ++i) top = std::max(top, (double) std::fabs(q[i]));
    const double up = std::ldexp(1.0, 7 - (top > 0 ? std::ilogb(top) : 0));
    std::vector<double> qr((size_t) hd), o((size_t) hd, 0.0), s;
    for (int i = 0; i < hd; ++i) qr[(size_t) i] = e4m3(q[i] * up) / up;
    double m = -INFINITY, l = 0;
    for (int64_t at = lo; at <= hi;) {
        const int64_t end = std::min(hi, (at / 64 + 1) * 64 - 1);
        s.clear();
        double most = -INFINITY;
        for (int64_t j = at; j <= end; ++j) {
            const auto kr = k(j);
            double d = 0;
            for (int i = 0; i < hd; ++i) d += qr[(size_t) i] * kr[i];
            s.push_back(d);
            most = std::max(most, d);
        }
        const double next = std::max(m, most), keep = std::exp(m - next);
        l *= keep;
        for (double& x : o) x *= keep;
        for (int64_t j = at; j <= end; ++j) {
            const double p = std::exp(s[(size_t) (j - at)] - next);
            if (p < 0x1p-14) continue;
            l += p;
            const double pr = e4m3(p * 256) / 256;
            const auto vr = v(j);
            for (int i = 0; i < hd; ++i) o[(size_t) i] += pr * vr[i];
        }
        m = next;
        at = end + 1;
    }
    for (double& x : o) x /= l;
    return o;
}

}  // namespace wavefire::tests
