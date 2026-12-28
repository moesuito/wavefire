// include/wavefire/log.hpp: the line each level renders. The writes themselves are one call each to stderr.
#include "wavefire/log.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void is(const std::string& got, const std::string& want, const char* what) {
    const bool ok = got == want;
    std::printf("log %-52s %s\n", what, ok ? "ok" : "FAILED   <-- WRONG");
    if (!ok) {
        std::printf("   got  %s\n   want %s\n", got.c_str(), want.c_str());
        ++failures;
    }
}

}  // namespace

int main() {
    using wavefire::log::Level;
    using wavefire::log::render;
    is(render(Level::info, "wavefire generate", "session is up (engine %s)", "1.2"),
       "wavefire generate: session is up (engine 1.2)\n", "info keeps the tag and has no marker");
    is(render(Level::warning, "wavefire serve", "RAM %d MiB low", 512), "wavefire serve: warning: RAM 512 MiB low\n",
       "warning marker after the tag");
    is(render(Level::error, "wavefire generate", "cannot open %s", "x.basalt"),
       "wavefire generate: error: cannot open x.basalt\n", "error marker after the tag");
    is(render(Level::error, "wavefire", "kernel: %s", "bad"), "wavefire: error: kernel: bad\n", "a line of no area");
    is(render(Level::warning, "wavefire-bench", "NVML is unavailable"), "wavefire-bench: warning: NVML is unavailable\n",
       "a tool's own tag");
    is(render(Level::info, "wavefire load", "plan %s%s %llu", "copy ", "cuda1", 4096ull),
       "wavefire load: plan copy cuda1 4096\n", "a parsed progress line is unchanged");
    is(render(Level::info, "wavefire serve", "%.0f%% of %lld", 12.0, 7ll), "wavefire serve: 12% of 7\n", "percent signs");
    is(render(Level::info, "wavefire", "%s", ""), "wavefire: \n", "an empty message");
    const std::string longer(1500, 'x');
    is(render(Level::error, "wavefire generate", "%s", longer.c_str()), "wavefire generate: error: " + longer + "\n",
       "a message longer than the first buffer");
    is(render(Level::info, "wavefire serve", "two\nlines"), "wavefire serve: two\nlines\n", "an inner newline is kept");
    is(wavefire::log::line(Level::warning, "wavefire mtp", "text"), "wavefire mtp: warning: text", "line() has no newline");

    // parse() reads back what render() wrote, and the older forms
    const auto parsed = [](const std::string& l) {
        wavefire::log::Parsed p;
        if (!wavefire::log::parse(l, p)) return std::string("not a log line");
        return std::string(p.level == Level::error ? "error" : p.level == Level::warning ? "warning" : "info") + "|" +
               p.tag + "|" + p.text;
    };
    is(parsed("wavefire generate: error: no GPU"), "error|wavefire generate|no GPU", "parse: error");
    is(parsed("wavefire serve: warning: low RAM"), "warning|wavefire serve|low RAM", "parse: warning");
    is(parsed("wavefire load: cuda0 1 2"), "info|wavefire load|cuda0 1 2", "parse: info");
    is(parsed("wavefire: error: kernel: bad"), "error|wavefire|kernel: bad", "parse: no area");
    is(parsed("wavefire-bench: warning: NVML"), "warning|wavefire-bench|NVML", "parse: a tool's tag");
    is(parsed("wavefire error: old form"), "error|wavefire|old form", "parse: older error form");
    is(parsed("wavefire warning: old form"), "warning|wavefire|old form", "parse: older warning form");
    is(parsed("wavefire serve: no error here"), "info|wavefire serve|no error here", "parse: the word error is no marker");
    is(parsed("CUDA error: out of memory"), "not a log line", "parse: a line of another writer");
    is(parsed("wavefire (ms/window): x"), "not a log line", "parse: odd characters in the tag");
    return failures == 0 ? 0 : 1;
}
