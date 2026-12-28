// src/models/museglimmer/adapter.hpp - the Muse Glimmer adapter contract: the factory the engine's model registry calls.
// adapter.cpp holds what the model says about its tokenizer, tool grammar, caches and drafter.
#pragma once

#include "wavefire/model/adapter.hpp"

#include <memory>

namespace wavefire::models::museglimmer {

std::unique_ptr<model::ModelAdapter> make_adapter();

}  // namespace wavefire::models::museglimmer
