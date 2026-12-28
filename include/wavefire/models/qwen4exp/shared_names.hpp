// include/wavefire/models/qwen4exp/shared_names.hpp - this model's namespaces see the shared server's and tools' names.
#pragma once

namespace wavefire::program {
namespace cli {}
namespace serve {}
namespace tokenizer {}
}  // namespace wavefire::program

namespace wavefire::models::qwen4exp {
using namespace wavefire::program;
namespace cli { using namespace wavefire::program::cli; }
namespace serve { using namespace wavefire::program::serve; }
namespace tokenizer { using namespace wavefire::program::tokenizer; }
}  // namespace wavefire::models::qwen4exp
