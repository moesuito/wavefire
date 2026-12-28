# Building and testing

The build commands are in the [README](../README.md). Windows: [platforms](platforms.md).

## What is in the repository

- `src/`, `include/`: the engine (`wavefire` / `wavefire`, `wavefire-bench` / `wavefire-bench`, `wavefire-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality suite (`quality_suite/`), the wikitext KLD gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Wavefire uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/wavefire/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## The generator

Build with Ninja (`-G Ninja`; `ninja-build` on Debian and Ubuntu). `cmake --build build` then runs one compile a CPU thread
(Ninja's default; `-j <n>` sets another number), and a compile starts as soon as a thread is free: the libraries compile side by
side.

With Unix Makefiles, what CMake picks on Linux when `-G` is left out, a library's sources wait until every library it links is
built, so threads sit idle: the same all-models build takes about a third longer at the same `-j`. There `cmake --build build -j`
without a number puts no limit on the compiles that run at once, and the build can use more memory than the machine has (a
compile takes up to about 1 GB); give the number, as in `cmake --build build -j 16`.

The generator is fixed when a build folder is first configured: to change it, configure into a new folder or delete the old one.

## Building only some models

`-DWAVEFIRE_MODELS=<ids>` is a semicolon list of architecture ids, or `all`, which builds every model, including any added later. The option is required: a configure that leaves it out stops and says so. A model left out is not compiled at
all: its sources, its kernels and its tests are skipped.

| Model | Id |
| --- | --- |
| Qwen4-35B-A3B | `qwen4exp` |
| Muse Glimmer 1.5 | `museglimmer` |

```sh
cmake -S . -B build -DWAVEFIRE_MODELS=qwen4exp                  # Qwen4-35B-A3B only
cmake -S . -B build "-DWAVEFIRE_MODELS=qwen4exp;museglimmer"    # a list; quote the semicolon
```

For single-configuration generators, Wavefire defaults to `Release` when no build type is set. Pass `-DCMAKE_BUILD_TYPE=Debug` to build with debug settings.

An unknown id, an empty value or no value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'museglimmer', a Wavefire model this build left out (built with WAVEFIRE_MODELS=qwen4exp); rebuild with cmake
-DWAVEFIRE_MODELS="qwen4exp;museglimmer" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DWAVEFIRE_MODELS=all` goes back to every
model).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU (`ctest -L gpu`). Those labelled `untried` came from the CUDA build and have not run on a Radeon yet. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DWAVEFIRE_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`wavefire-bench` (and `wavefire-bench`) reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
