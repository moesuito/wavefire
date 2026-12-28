#pragma once

#include <optional>
#include <string>

namespace wavefire::program { struct CommonOptions; }
namespace wavefire::model { class ModelAdapter; }

namespace wavefire::program::cli {

// An exit code for help or an invalid argument; otherwise startup can continue.
std::optional<int> parse_options(int argc, char** argv, CommonOptions& o, const model::ModelAdapter* adapter);

}  // namespace wavefire::program::cli
