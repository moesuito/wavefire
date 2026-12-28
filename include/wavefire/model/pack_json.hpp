// wavefire/model/pack_json.hpp - the small readers every model's pack shares: a meta JSON array as a vector (a missing or
// non-array node reads as empty), a number with its default, a long integer array out of the meta's raw text, and the
// layer a tensor's name says.
#pragma once

#include "wavefire/core/model_file.hpp"

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace wavefire::model::pack_json {

inline std::vector<bool> bools(const core::Json* j) {
    std::vector<bool> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back(x.is_number() ? x.num() != 0 : x.b);
    return v;
}

inline std::vector<int> ints(const core::Json* j) {
    std::vector<int> v;
    if (j && j->is_array())
        for (const core::Json& x : j->items) v.push_back((int) x.num());
    return v;
}

/// The integers of the array `key` names, read from the meta's raw `text`: the meta parser keeps only the head of long
/// arrays, and a table with an entry per vocabulary id is longer. False when the array is missing, empty or malformed.
inline bool int_array(const std::string& text, const char* key, std::vector<int32_t>& out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = text.find(needle);
    if (p == std::string::npos) return false;
    p = text.find('[', p);
    if (p == std::string::npos) return false;
    ++p;
    out.clear();
    const char* s = text.c_str();
    while (p < text.size()) {
        while (p < text.size() && (s[p] == ' ' || s[p] == ',' || s[p] == '\n')) ++p;
        if (p >= text.size() || s[p] == ']') break;
        char* end = nullptr;
        const long long v = std::strtoll(s + p, &end, 10);
        if (end == s + p) return false;
        out.push_back((int32_t) v);
        p = (size_t) (end - s);
    }
    return !out.empty();
}

}  // namespace wavefire::model::pack_json
