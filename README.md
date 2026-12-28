<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wavefire-logo-dark.svg">
    <img src="assets/wavefire-logo-light.svg" alt="Wavefire" height="110">
  </picture>
</p>

<p align="center"><b>A local LLM inference engine written for RDNA 4.</b><br>Windows first, dense and mixture-of-experts models, one Radeon card.</p>

Wavefire runs large language models on a single Radeon RX 9000 card and serves them through an OpenAI- and Anthropic-compatible API with a built-in web UI. Its goal is narrow: make each model run as fast as an RDNA 4 card allows, with kernels written for that hardware rather than translated from another vendor's.

It starts from [Caldera](https://github.com/yassinsolim/caldera), the AMD port of [Basalt](https://github.com/jesdga95/basalt). The server, the pack format, the model code and many kernels come from them ([credits](#credits)). What Wavefire changes is the kernels, one at a time, each with a parity test and a measurement. The plan is in the [roadmap](ROADMAP.md).

> **Status: early.** Developed and measured on one machine. The programs are still called `basalt` and `basalt-bench`, and packs are `.basalt` files.

## Hardware

| Radeon | Target | State |
| --- | --- | --- |
| RX 9060 XT 16 GB | `gfx1200` | The development card. Every number below comes from it. |
| RX 9070, RX 9070 XT, AI PRO R9700 | `gfx1201` | Same RDNA 4 kernels. They compile for it; we have no card to run them on. |
| RDNA 3 and RDNA 2 | `gfx11xx`, `gfx103x` | Code inherited from Caldera, not tested here. [Looking for maintainers](ROADMAP.md#rdna-3-and-rdna-2-help-wanted). |

Windows 11 with the AMD HIP SDK 7.2 is what we test. The Linux code paths are inherited and kept, not tested here.

## Speed

RX 9060 XT 16 GB, Windows 11, HIP SDK 7.2, Ryzen 7 5700X, 32 GB DDR4-3800. **The card's VRAM is overclocked to 2,800 MHz** (about 2,500 stock), so expect a little less at stock clocks. Tokens per second from `basalt-bench` with DFlash 2 drafting and an NVFP4 K/V cache:

| Model | Prompt, 16K | Conversation | Structured text | Prose |
| --- | ---: | ---: | ---: | ---: |
| Muse Glimmer 1.5 30B, dense, about 3 bits (STQ) | 855 | 48 | 219 | 34 |
| Qwen4-35B-A3B, mixture of experts, NVFP4 | 2,200 to 2,580 | 101 to 111 | 240 to 247 | 89 to 92 |

Qwen4 is larger than the card: about half of its experts sit in VRAM and the rest in RAM. Its row is the range of two repetitions, with 5% of the experts on the SSD. Its speed drops when RAM runs short and experts are read from the SSD.

What native kernels have been worth so far, against the code they replaced:

| Kernel | Before | After |
| --- | ---: | ---: |
| Qwen4 int8 projections, 9 tokens | 324 us | 52 us |
| Qwen4 output head, 9 tokens | 4.63 ms | 1.57 ms |
| DFlash 2 short-list search, 8 rows | 848 us | 281 us |
| DFlash 2 MLP pair, 8 rows | 199 us | 93 us |
| Muse Glimmer prompt attention at 64K, per layer | 59.4 ms | 30.0 ms |

`docs/benchmarks` and `docs/community` hold Caldera's and Basalt's measurements on other hardware. They are not Wavefire's.

## Build on Windows

You need an RX 9000 card, Visual Studio 2022 Build Tools (C++), the [AMD HIP SDK](https://www.amd.com/en/developer/resources/rocm-hub/hip-sdk.html) 7.2, CMake 3.30+, Ninja and Python 3. From an x64 Native Tools prompt, with `HIP_PATH` pointing at the SDK:

```bat
git clone https://github.com/moesuito/wavefire.git
cd wavefire
set PATH=%HIP_PATH%\bin;%PATH%
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBASALT_BACKEND=HIP ^
  -DBASALT_MODELS="museglimmer;qwen4exp" -DBASALT_HIP_ARCHES=gfx1200 ^
  -DCMAKE_C_COMPILER="%HIP_PATH%/bin/clang.exe" -DCMAKE_CXX_COMPILER="%HIP_PATH%/bin/clang++.exe" ^
  -DCMAKE_HIP_COMPILER="%HIP_PATH%/bin/clang++.exe" -DCMAKE_PREFIX_PATH="%HIP_PATH%"
cmake --build build --target basalt basalt-bench
```

Use `-DBASALT_HIP_ARCHES=gfx1201` for the RX 9070 series. The programs land in `bin`. Then:

```bat
bin\basalt.exe serve path\to\Qwen4-35B-A3B-NVFP4.basalt --kv nvfp4 --max-context 262144 --port 8080
```

Open `http://127.0.0.1:8080` for the web UI, or point a client at `/v1`. If a source build fails at start with `Couldn't create blit kernels!`, run it from `%HIP_PATH%\bin` ([ROCm/TheRock#10710](https://github.com/ROCm/TheRock/issues/10710)).

More: [building](docs/building.md), [running and the API](docs/running.md), [platforms](docs/platforms.md), [pack format](docs/model-file.md).

## Models

| Model | Kind | State |
| --- | --- | --- |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | Mixture of experts | In focus now |
| Muse Glimmer 1.5 30B | Dense | Main kernels done for STQ packs |
| Gemma 4, Inkling 2, Qwen3.8, Mistral 5, GLM, DeepSeek, Hy4, ERNIE | Both | Inherited code, not tested here ([models](docs/models/index.md)) |

## Records

[CHANGELOG.md](CHANGELOG.md) says what changed, with the measurements. [EXPERIMENTS.md](EXPERIMENTS.md) says what we tried that did not work, and why.

## Contributing

Runs on an RX 9070 or 9070 XT, bug reports with a log, and native kernels are all useful. [CONTRIBUTING.md](CONTRIBUTING.md) has the rules; the short version is that a kernel comes with a parity test and a before-and-after measurement, and one that does not win is not merged.

## Credits

Wavefire exists because of other people's work, and its history keeps their commits and names.

- **[Caldera](https://github.com/yassinsolim/caldera)** by yassinsolim and contributors (MIT): the AMD ROCm/HIP port this project starts from.
- **[Basalt](https://github.com/jesdga95/basalt)** by Jesús Gulfo and contributors (MIT): the engine, the pack format, the server and the model code.
- **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and contributors (MIT): the project Basalt grew from.
- **[Infernix](https://github.com/Wallawalla47/Infernix)** (Apache-2.0) and **[NInfer](https://github.com/Neroued/ninfer)** by Neroued and contributors (Apache-2.0): adapted kernels and designs.
- **[ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)** (MIT): quantization formats and foundations.
- **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** and **[Project Maya](https://github.com/mw00/project-maya)**: the EXL3 weight format and code that came through Strata.

Models and packs belong to their authors under the licenses on their model cards. Full notices: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).

## License

MIT, see [LICENSE](LICENSE). Wavefire is an independent project, not affiliated with or endorsed by AMD.
