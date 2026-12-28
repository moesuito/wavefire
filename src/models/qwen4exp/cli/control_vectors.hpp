// Load the control-vector files selected by the CLI.
#pragma once

#include "wavefire/models/qwen4exp/shared_names.hpp"
#include <string>

namespace wavefire::core {
struct ModelGeometry;
}

namespace wavefire::models::qwen4exp {
struct Options;
}

namespace wavefire::models::qwen4exp::cli {

bool load_control_vectors(const Options& o, const wavefire::core::ModelGeometry& g, std::string& summary,
                          std::string& error);

}  // namespace wavefire::models::qwen4exp::cli
