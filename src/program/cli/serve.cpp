#include "serve.hpp"

#include "wavefire/log.hpp"
#include "wavefire/platform/file.hpp"
#include "wavefire/platform/process.hpp"
#include "wavefire/platform/system.hpp"

#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace wavefire::program::cli {

/// `wavefire serve --config FILE` or `wavefire serve MODEL.caldera [--python PY] [server args...]`: runs the Python server
/// over this binary.  The server gets `--engine-bin` and the arguments with their model and config paths made absolute;
/// a MODEL.caldera (or MODEL.basalt) argument stands for `--model MODEL.caldera`.
/// Only returns on failure.
int serve_subcommand(int argc, char** argv) {
    std::string python;
    std::vector<std::string> extra;
    bool have_model = false;
    // the working directory changes below: the paths the server reads must not depend on it
    auto absolute = [](const std::string& path) {
        std::string real;
        if (!wavefire::platform::absolute_path(path, real)) {
            wavefire::log::error("wavefire serve", "cannot open %s", path.c_str());
            std::exit(1);
        }
        return real;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) { wavefire::log::error("wavefire serve", "%s needs a value", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        // the `--config=FILE` and `--model=FILE` spellings take the same path handling as the two-word forms
        auto joined = [&](const char* flag) -> const char* {
            const size_t n = std::strlen(flag);
            return a.size() > n && a.compare(0, n, flag) == 0 && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        if (const char* v = joined("--model")) { extra.insert(extra.end(), {"--model", absolute(v)}); have_model = true; }
        else if (const char* v = joined("--config")) extra.insert(extra.end(), {"--config", absolute(v)});
        else if (a == "--python") python = value();
        else if (a == "--model") { extra.insert(extra.end(), {a, absolute(value())}); have_model = true; }
        else if (a == "--config") extra.insert(extra.end(), {a, absolute(value())});
        // only the first argument can be MODEL.caldera / MODEL.basalt; a later bare word is the value of the option before it
        else if (i == 2 && !have_model && !a.empty() && a[0] != '-') { extra.insert(extra.end(), {"--model", absolute(a)}); have_model = true; }
        else extra.push_back(a);
    }
    if (extra.empty()) {
        wavefire::log::error("wavefire", "usage: wavefire serve --config FILE | MODEL.caldera [--python PY] [server args...]");
        return 2;
    }
    const std::string exe = wavefire::platform::module_path();
    if (exe.empty()) { wavefire::log::error("wavefire serve", "cannot find this binary"); return 1; }
    const std::string src_dir = wavefire::platform::install_root();
    if (src_dir.empty()) { wavefire::log::error("wavefire serve", "cannot find the directory above this binary"); return 1; }
    if (python.empty()) python = wavefire::platform::python_interpreter(src_dir);
    if (wavefire::platform::set_working_dir(src_dir) != 0) {
        wavefire::log::error("wavefire serve", "cannot enter %s", src_dir.c_str());
        return 1;
    }
    std::vector<std::string> args = {python, "-m", "serve.server", "--engine-bin", exe};
    args.insert(args.end(), extra.begin(), extra.end());
    // Does not return when it works. Windows has no exec, so this process waits for the server and ends with the
    // server's exit code. Reaching the line below means the server never started, and errno says why.
    wavefire::platform::exec_replacing(args);
    wavefire::log::error("wavefire serve", "cannot run %s: %s", python.c_str(), std::strerror(errno));
    return 1;
}

}  // namespace wavefire::program::cli
