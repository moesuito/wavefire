#include "run.hpp"
#include "session_model.hpp"
#include "../cli/gpu.hpp"
#include "../cli/startup.hpp"

#include "wavefire/log.hpp"
#include "wavefire/model/adapter.hpp"
#include "wavefire/models/builtin.hpp"
#include "wavefire/program/gpu_select.hpp"
#include "wavefire/program/options.hpp"

#include <memory>
#include <optional>
#include <vector>

namespace wavefire::program::generate {

namespace cli = wavefire::program::cli;

int run(int argc, char** argv) {
    wavefire::models::register_builtin_models();
    std::unique_ptr<wavefire::program::CommonOptions> options;
    const wavefire::model::ModelAdapter* adapter = nullptr;
    if (const auto code = cli::start(argc, argv, options, adapter)) return *code;
    wavefire::program::CommonOptions& common = *options;
    // ---- the GPUs: chosen before any CUDA call, which then sees only them, the main card as device 0
    std::vector<wavefire::program::GpuCard> chosen_cards;
    if (const auto code = cli::select_gpus(common, chosen_cards, adapter)) return *code;
    // ---- where every loader reads from: the sections of the .basalt file
    if (const auto code = cli::prepare_model_process(common)) return *code;
    if (adapter == nullptr) {
        wavefire::log::error("wavefire generate", "--model FILE.caldera (or FILE.basalt) is required");
        return 2;
    }
    if (const std::optional<int> code = adapter->run(common, chosen_cards)) return *code;
    return run_session_model(common, *adapter);
}

}
