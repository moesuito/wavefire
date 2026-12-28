# Changelog

What changed for someone who runs or builds Wavefire, newest first. Each entry names the measurement behind it. What was tried and did not work is in [EXPERIMENTS.md](EXPERIMENTS.md).

Speeds are from an RX 9060 XT 16 GB with VRAM at 2,800 MHz (about 2,500 stock), Windows 11, HIP SDK 7.2.

## Unreleased

### Added

- A new web UI: Wavefire's look in dark and light, speed charts, draft acceptance, context, VRAM and RAM always in view, and a chat that opens beside the console with coloured code and each reply's figures.
- [docs/kernel-audit.md](docs/kernel-audit.md): which kernels an RDNA 4 card really runs, what is wrong with them, and what to rewrite first.

### Fixed

- The draft tree's search could take candidates that do not fit and give them a probability of 8. The compiler had moved a lane shuffle into a branch, where it reads 0 from the lanes outside it. The shuffle now stays in place in every kernel, which also covers reading a Qwen4 prompt with an FP16 or int8 cache.
- DFlash 2 proposed wrong tokens when five or more conversations drafted at once: past 24 columns the short-list search read the output head in a layout it no longer has. Replies stayed right, only slower. `head_topk_parity` passes now, from 15,360 failures.
- Qwen4: a token's stored state could differ in its last bits with the size of the window it ran in. The kernel had no parity test on Radeon; it has one now (`gdn_dec_hip_parity`).
- **Muse Glimmer answered garbage on RDNA 4** from the first public commit (d7370b663) until this fix. A change for RDNA 3, merged from Caldera, altered a kernel both generations shared. The parity test catches it; it had not been run after that merge.
- Muse Glimmer's W4A4 attention test no longer runs on STQ packs, where it reset the display driver.
- A resumed reply no longer reads its whole prompt again (235K tokens took 7 minutes). Merged into Caldera too.
- DFlash 2 keeps its context when a conversation goes back to a checkpoint. Merged into Caldera too.

### Changed

- Pillow 13.0.0 and pypdf 7.4.2, which close known security holes in reading images and PDFs. Run `pip install -r requirements.txt` again.

### Faster: Qwen4-35B-A3B

- Projections, output head and drafter kernels past eight tokens. Structured text went from 201 to 240-247 tokens/s, and eight conversation and prose replies together from 94 to 98 before the output head's change.
  - int8 projections at 9 tokens: 324 to 52 us.
  - Output head at 9 tokens: 4.63 to 1.57 ms.
  - Hyper-connection reads take 9 to 16 tokens in one tile: structured text 233 to 240 tokens/s, the mean of two alternating runs each.
  - GDN recurrence for 9 to 16 tokens in one kernel: 1.29 to 0.89 ms of a structured-text window.
  - Shared expert for 9 to 16 tokens: 65 to 27 us at 9, and 1.69 to 1.21 ms of the average structured-text window. End to end it is within the noise (251.9 to 252.3 tokens/s, the mean of two alternating runs each). A token's bits no longer change past eight tokens; `shared_expert_i8_parity` is new and checks it.
  - Router: a native product reads each weight and each activation once. 20.5 to 9.8 us a layer at 8 tokens, 42 to 14 at 9, 153 to 40 at 64; the router's stage goes from 3.00 to 2.50 ms of a structured-text window. Structured text went from 257.8 to 263.6 tokens/s and conversation from 101.6 to 102.5, the mean of two alternating runs each; the conversation figure is within the noise.
  - DFlash 2 short-list search, 8 rows: 848 to 281 us. Its MLP pair: 199 to 93 us. Draft acceptance is unchanged (62.8% and 63.1%).

### Faster: Muse Glimmer 1.5 30B (STQ)

- Prompt at 16K tokens: 595 to 855 tokens/s. Generation: conversation 41 to 48, structured text 188 to 219, prose 29.5 to 34. Replies are word for word the same. Merged into Caldera too.

### Project

- **The engine now holds only what we test: RDNA 4 cards and two models, Qwen4-35B-A3B and Muse Glimmer 1.5.** The other models, the kernels for RDNA 2, 3 and 3.5, the CUDA build and the image and speech code are gone. The compiled kernels were compared before and after for `gfx1200` and `gfx1201`: they are the same, except that the compiler orders the unchanged int8 head kernel differently. The full tree is on the branch `archive/caldera-base`. Builds now default to `gfx1200;gfx1201` and refuse other targets, and the presets for other cards are gone (`hip-release` builds RDNA 4).
- **The programs are called `wavefire` now.** What to change on your side:
  - Programs: `basalt`, `basalt-bench`, `basalt-gguf` and the others are `wavefire`, `wavefire-bench`, `wavefire-gguf`.
  - Build options: `-DBASALT_BACKEND`, `-DBASALT_MODELS` and `-DBASALT_HIP_ARCHES` start with `WAVEFIRE_`. Configure in an empty build folder.
  - Test variables such as `BASALT_MUSEGLIMMER_PACK` start with `WAVEFIRE_` too.
  - Files: `basalt_config.json` is `wavefire_config.json`, trace files start with `wavefire-trace-`, and `score.py` takes `--wavefire*` instead of `--basalt*`.
  - Cache: `~/.cache/wavefire`. When only `~/.cache/basalt` exists, the server goes on using it, so saved conversations are found; rename the folder when you like.
  - Unchanged: `.basalt` and `.caldera` packs, the HTTP API, the `basalt_*` metric names and what the web UI keeps in the browser.
- Wavefire starts as its own project from Caldera c79dff0b5, with a roadmap, a contribution guide and CI for RDNA 4.

### Known problems

- A Muse Glimmer decode window at 235K tokens of context takes 179 ms, more than its kernels explain.
- Opening a browser while a model runs can push part of it out of VRAM. Speed then stays low until the server restarts.
- On a PC with 32 GB of RAM, a start that page-locks more than about 10 GB of experts usually fails with error 719.
