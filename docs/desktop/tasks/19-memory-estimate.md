# 19. Estimate VRAM and RAM before loading

Stage 4, Models. Issue [#85](https://github.com/moesuito/wavefire/issues/85). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

Before a model is loaded, or even downloaded, show how much VRAM and RAM it needs with the chosen settings, and whether it fits.

## What is there today

- The engine has a dry run of a start (`include/wavefire/model/memory_plan.hpp`, `src/model/memory_plan.cpp`) that places every byte without loading anything and finds the largest context that fits. **Nothing calls it today:** `--gpu-plan` prints no memory section.
- It reads only the pack's header, metadata and index, "so it runs on a pack whose weight sections are holes". That is what lets it judge a model that is not downloaded.
- Muse Glimmer has its planner (`museglimmer::plan_memory`). Qwen4 has none.

## Steps

1. Connect the dry run to `--gpu-plan`.
2. Write Qwen4's: experts on the card, experts in RAM, the n-gram table in RAM or on disk, the KV cache and the pictures.
3. Let the free memory be given, to ask about another card.
4. Serve it: `POST /api/estimate` with a model and settings.
5. Draw it as one bar for VRAM and one for RAM, split by weights, context, vision and reserve, changing as the person moves the context.

## Done when

- [ ] Within 5% of what a real start uses, on both models, at 64K, 262K and 400K of context, with vision on and off
- [ ] The largest context it names starts, and a larger one is refused
- [ ] An answer in under a second

## Notes

- Measured on 29 December 2026 to check against: Qwen4's KV cache is 1.78 GiB at 262K and 2.64 GiB at 393K; Muse needs 1,195 MiB for a conversation at 262K, 1,663 at 393K and 2,131 at 524K.
