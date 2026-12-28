# Changelog

What changed for someone who runs or builds Wavefire, newest first. Each entry names the measurement behind it. What was tried and did not work is in [EXPERIMENTS.md](EXPERIMENTS.md).

Speeds are from an RX 9060 XT 16 GB with VRAM at 2,800 MHz (about 2,500 stock), Windows 11, HIP SDK 7.2.

## Unreleased

### Fixed

- **Muse Glimmer answered garbage on RDNA 4** from the first public commit (d7370b663) until this fix. A change for RDNA 3, merged from Caldera, altered a kernel both generations shared. The parity test catches it; it had not been run after that merge.
- Muse Glimmer's W4A4 attention test no longer runs on STQ packs, where it reset the display driver.
- A resumed reply no longer reads its whole prompt again (235K tokens took 7 minutes). Merged into Caldera too.
- DFlash 2 keeps its context when a conversation goes back to a checkpoint. Merged into Caldera too.

### Faster: Qwen4-35B-A3B

- Projections, output head and drafter kernels past eight tokens. Structured text went from 201 to 240-247 tokens/s, and eight conversation and prose replies together from 94 to 98 before the output head's change.
  - int8 projections at 9 tokens: 324 to 52 us.
  - Output head at 9 tokens: 4.63 to 1.57 ms.
  - DFlash 2 short-list search, 8 rows: 848 to 281 us. Its MLP pair: 199 to 93 us. Draft acceptance is unchanged (62.8% and 63.1%).

### Faster: Muse Glimmer 1.5 30B (STQ)

- Prompt at 16K tokens: 595 to 855 tokens/s. Generation: conversation 41 to 48, structured text 188 to 219, prose 29.5 to 34. Replies are word for word the same. Merged into Caldera too.

### Project

- **The engine now holds only what we test: RDNA 4 cards and two models, Qwen4-35B-A3B and Muse Glimmer 1.5.** The other models, the kernels for RDNA 2, 3 and 3.5, the CUDA build and the image and speech code are gone. The compiled kernels were compared before and after for `gfx1200` and `gfx1201`: they are the same, except that the compiler orders the unchanged int8 head kernel differently. The full tree is on the branch `archive/caldera-base`. Builds now default to `gfx1200;gfx1201` and refuse other targets, and the presets for other cards are gone (`hip-release` builds RDNA 4).
- Wavefire starts as its own project from Caldera c79dff0b5, with a roadmap, a contribution guide and CI for RDNA 4.

### Known problems

- With five or more conversations at once, DFlash 2 drafts are wrong. Replies stay right but slower ([#4](https://github.com/moesuito/wavefire/issues/4)).
- A Muse Glimmer decode window at 235K tokens of context takes 179 ms, more than its kernels explain.
- Opening a browser while a model runs can push part of it out of VRAM. Speed then stays low until the server restarts.
- On a PC with 32 GB of RAM, a start that page-locks more than about 10 GB of experts usually fails with error 719.
