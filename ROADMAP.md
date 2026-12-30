# Roadmap

Wavefire's work is to replace kernels that were translated from CUDA with kernels written for RDNA 4. This page says what that means, what is left, and in which order.

## What a native kernel is

The engine already compiles as HIP everywhere. The difference is in how a kernel uses the card. The table is the short version; [CONTRIBUTING.md](CONTRIBUTING.md#what-a-native-kernel-is) has the definition a reviewer checks.

| Translated | Native |
| --- | --- |
| NVIDIA's 16 x 8 matrix products, rebuilt from RDNA 4's 16 x 16 ones with cross-lane shuffles | RDNA 4's 16 x 16 x 16 products as they are, all sixteen columns used |
| Weights staged in shared memory, then read back | Weights from memory straight to registers |
| Shared-memory layouts for NVIDIA's banks | Rows spread over the LDS banks |
| Block sizes and window limits tuned on an RTX 5090 | Sizes measured on an RDNA 4 card |

The measure is simple. Most of a decode window goes into reading weights, so a kernel should read them near the card's memory speed: about 330 GB/s on an RX 9060 XT with VRAM at 2,800 MHz. One that reads at 130 has work left.

## Rules

1. Measure first. A kernel is picked by the time it takes in a real window, not by how its code looks.
2. A new kernel has the [parity test](CONTRIBUTING.md#which-tests-a-change-needs) of its kind, on the path the engine takes and at every width.
3. It has a before-and-after timing: alone, its stage, and the engine.
4. If it does not win, it is not merged. If it wins, the old RDNA 4 path is deleted.

## Now: Qwen4-35B-A3B

GPU time of a decode window, and what is left to do:

- [x] int8 projections past 8 tokens
- [x] Output head past 8 tokens
- [x] DFlash 2: Q8 products and the short-list search
- [ ] Hyper-connection reads: four launches a read, eighty reads a window, and a step at 9 tokens (`hc_fp8_mix.cu`)
- [ ] Router, shared expert and GDN recurrence past 8 tokens (`native_router.cu`, `shared_expert.cu`, `gdn_dec_hip.cu`)
- [ ] DFlash 2 attention (`gqa_attn.cu`)
- [ ] Sparse attention: decode, prompt and block selection (`qsa_*`)
- [ ] Prompt path of the experts (`prefill/`, `moe_fp4.cu`)
- [ ] Short prompts, 50 to 500 new tokens, which take 1 to 2 seconds today
- [ ] Try small latency-bound kernels on a second compute queue beside the window

## Muse Glimmer 1.5

- [x] STQ prompt and decode products, prompt and decode attention, NVFP4 head and drafter products
- [ ] Decode past 200K tokens of context, where a window takes longer than its kernels explain
- [ ] Vision encoder (`museglimmer/vision/kernels.cu`)

## Memory on Windows

- [ ] Count Windows' own VRAM budget when sizing the expert cache, so opening a browser does not push the model into shared memory
- [ ] Come back to full speed after such a push without a restart
- [ ] Stay under Windows' limit for page-locked RAM, past which a start fails with error 719
- [ ] Keep the experts off the SSD whenever RAM allows

## Kernels still built on NVIDIA's products

"Both" means the file already has a native path beside them, which may not cover every size.

| Area | Translated only | Both |
| --- | --- | --- |
| Qwen4 | `q80_vhead.cu`, `qsa_dec_attn_body.inc`, `qsa_prompt_attn_body.inc`, `moe_fused.cu`, `moe_fused_iq.cu` | `dense_sk.cu`, `qsa_prompt_union.cu`, `qsa_select.cu` |
| Muse Glimmer | `vision/kernels.cu` | `stq_pair_common.cuh` |
| Shared kernels | `dense_ops.cu`, `iq_kernels.cu`, `mx_mma.cuh`, `native_mmvq_wide_common.cuh`, `nvfp4_grouped_mma.cuh`, `q6k_vhead.cu`, `q80_screen.cu`, `vision_kernels.cu` | `exl3_kernels.cu`, `expert_tile.cuh`, `gdn_prompt.cu`, `gqa_attn.cu`, `head_topk.cu`, `native_mmvq.cu`, `window_gemm.cuh` |
| Shared prompt path | `mmq/mma.cuh` | |

The list comes from searching the source for those products, so it misses kernels that are slow for other reasons, and some entries are paths RDNA 4 never takes.

## Other models

The engine supports the two models we run and test. Basalt and Caldera support more, and their code as we received it is on the branch `archive/caldera-base`. A model comes back when someone wants to run it here and can test it, starting from that branch.

## The project itself

- [x] Rename the programs, with the old names kept in packs and in what clients read
- [ ] CI that builds for HIP on Windows
- [ ] A release with a ready Windows build
- [ ] A desktop app, settings on the screen, a model manager and an installer: [the plan](docs/desktop/README.md)
- [x] Remove the CUDA build, the other cards and the models we do not test
- [ ] Give the GPU calls their HIP names; they still go through a shim that spells them `cuda*`

## RDNA 3 and RDNA 2: help wanted

We have no such card, so we cannot test or tune for them, and a change for one once broke RDNA 4. Their kernels are no longer in the tree. Support returns when someone who owns the card maintains it: the inherited code is on the branch `archive/caldera-base`, and a first contribution can be as small as running its parity tests and a benchmark there and posting the result in an issue.
