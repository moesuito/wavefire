// src/program/serve/session_engine.hpp - serving a model that offers only a ModelSession.
#pragma once

#include "request.hpp"
#include "wavefire/model/adapter.hpp"

namespace wavefire::program::serve {

/// Serves until QUIT or stdin closes; returns the process exit code.
int run_session(CommonOptions& o, wavefire::core::ModelFile& file, const wavefire::model::ModelAdapter& adapter,
                wavefire::model::Started& started);

}  // namespace wavefire::program::serve
