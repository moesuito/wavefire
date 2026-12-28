#include "wavefire/models/builtin.hpp"

#include "wavefire/model/adapter.hpp"

#include <memory>

// One WAVEFIRE_BUILT_MODEL(<arch>) line per model in WAVEFIRE_MODELS, written by cmake/models.cmake. Each model's adapter
// factory is wavefire::models::<arch>::make_adapter(), declared here so the model's headers stay out of this file.
namespace wavefire::models {
#define WAVEFIRE_BUILT_MODEL(arch) \
    namespace arch { std::unique_ptr<model::ModelAdapter> make_adapter(); }
#include "builtin_models.inc"
#undef WAVEFIRE_BUILT_MODEL

void register_builtin_models() {
    register_model_table();
#define WAVEFIRE_BUILT_MODEL(arch) \
    if (model::find_adapter(#arch) == nullptr) model::register_adapter(arch::make_adapter());
#include "builtin_models.inc"
#undef WAVEFIRE_BUILT_MODEL
}

}  // namespace wavefire::models
