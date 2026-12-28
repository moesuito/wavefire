#pragma once

#include "wavefire/model/adapter.hpp"
#include "wavefire/program/options.hpp"

namespace wavefire::program::generate {

/// A model served through its sessions, to its exit code.
int run_session_model(wavefire::program::CommonOptions& o, const wavefire::model::ModelAdapter& adapter);

}  // namespace wavefire::program::generate
