<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wavefire-logo-dark.svg">
    <img src="assets/wavefire-logo-light.svg" alt="Wavefire" height="110">
  </picture>
</p>

<p align="center"><b>A local LLM inference engine written for RDNA 4.</b></p>

Wavefire runs large language models on a single Radeon RX 9000 card, with a built-in web UI and an OpenAI- and Anthropic-compatible API. Its GPU kernels are written for RDNA 4 and measured on it, one at a time. We support what we test, and little else.

> **Early days.** Things change often.

## Models

| Model | Kind |
| --- | --- |
| **Qwen4-35B-A3B** | Mixture of experts. Runs with part of the model in RAM. |
| **Muse Glimmer 1.5 30B** | Dense |

Both use DFlash 2 speculative drafting and contexts up to 262K tokens. More models will follow once these two are as fast as we can make them.

## Speed

Tokens per second on an RX 9060 XT 16 GB:

| Model | Reading a prompt | Code | Conversation | Structured text |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B, NVFP4 | 6,350 | 171 | 120 | 295 |
| Muse Glimmer 1.5 30B, 3-bit | 1,570 | 138 | 75 | 295 |

Measured as you would run it: a context of 262K tokens, vision on (`--vision dynamic`) and the KV cache in NVFP4. Qwen4 also has `--ple-io ram`. Each number is the mean of three runs.

- **Machine:** Windows 11, 64 GB of dual-channel DDR4-2933, VRAM at 2,800 MHz (about 2,500 stock). 29 December 2026.
- **Reading a prompt:** 5K tokens, about what a coding agent sends first, timed to the first token of the reply.
- **Code:** a web page in one HTML file, the first 4,096 tokens.
- **Structured text:** a JSON list of 200 numbered items, the best case for drafting.

Every run is in the [changelog](CHANGELOG.md).

## Requirements

- A Radeon RX 9000 card
- Windows 11 and the [AMD HIP SDK](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) 7.2
- 32 GB of RAM for Qwen4 on a 16 GB card. With 64 GB and `--ple-io ram`, replies to long prompts end about a quarter sooner

Linux builds, but nobody here tests it.

## Build and run

With Visual Studio 2022 Build Tools, CMake 3.30+, Ninja and Python 3, from an x64 Native Tools prompt where `HIP_PATH` points at the SDK:

```bat
git clone https://github.com/moesuito/wavefire.git
cd wavefire
set PATH=%HIP_PATH%\bin;%PATH%
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DWAVEFIRE_BACKEND=HIP ^
  -DWAVEFIRE_MODELS="museglimmer;qwen4exp" -DWAVEFIRE_HIP_ARCHES=gfx1200 ^
  -DCMAKE_C_COMPILER="%HIP_PATH%/bin/clang.exe" -DCMAKE_CXX_COMPILER="%HIP_PATH%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%HIP_PATH%/bin/clang++.exe" -DCMAKE_PREFIX_PATH="%HIP_PATH%"
cmake --build build --target wavefire wavefire-bench
```

`gfx1200` is the RX 9060 series. Use `gfx1201` for the RX 9070 series. Then start the server and open `http://127.0.0.1:8080`:

```bat
bin\wavefire.exe serve path\to\model.basalt --kv nvfp4 --max-context 262144 --port 8080
```

More in [building](docs/building.md) and [running](docs/running.md).

## The project

- [Roadmap](ROADMAP.md): what we are working on
- [Changelog](CHANGELOG.md): what changed, with numbers
- [Experiments](EXPERIMENTS.md): what we tried that did not work, and why
- [Contributing](CONTRIBUTING.md): how to help, and what a pull request needs

## Credits

Wavefire starts from [Caldera](https://github.com/yassinsolim/caldera) by yassinsolim, the AMD port of [Basalt](https://github.com/jesdga95/basalt) by Jesús Gulfo, which grew from [Strata](https://github.com/Niko1221/Strata) by Niko1221. It also builds on [NInfer](https://github.com/Neroued/ninfer), [Infernix](https://github.com/Wallawalla47/Infernix), [ExLlamaV3](https://github.com/turboderp-org/exllamav3), [Project Maya](https://github.com/mw00/project-maya) and [llama.cpp](https://github.com/ggml-org/llama.cpp). Their commits, names and [licenses](THIRD_PARTY_LICENSES) stay with the code. Thank you.

[MIT license](LICENSE). Not affiliated with AMD.
