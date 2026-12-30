# 20. Set each model up for the machine

Stage 4, Models. Issue [#86](https://github.com/moesuito/wavefire/issues/86). [The plan](../README.md).

**Needs first:** [18 Know the machine](18-hardware-detection.md), [19 Estimate VRAM and RAM before loading](19-memory-estimate.md).

## Goal

With no choice made, each model starts with settings that suit the card and the RAM. Everything can still be changed by hand.

## What is there today

- What is known, on an RX 9060 XT 16 GB: both models run with 409,600 tokens of context, vision and an NVFP4 cache, tested full. Qwen4 with 64 GB of RAM also takes `ple-io ram`.
- What is expected and not measured: with 8 GB of VRAM only Qwen4, resting on the RAM; with 32 GB, Qwen4 whole on the card and Muse in its 18 GB NVFP4 version.

## Steps

1. Choose from the estimate of task 19, not from a table of cards: the largest context that leaves a safe margin, then speed.
2. Leave real room for the desktop. 524K started on Muse with only 0.35 GB to spare, and that is too little.
3. Say in one sentence why each value was chosen.
4. Offer three aims: balanced, longest context, fastest.
5. Choose again when the hardware changes, without touching what the person set by hand.
6. Mark results as measured or estimated.

## Done when

- [ ] On this machine it chooses what we chose by hand, or something measured to be better
- [ ] With the free VRAM limited to 8 and 12 GB by a larger reserve, it chooses settings that start
- [ ] A person who changed one value keeps it after an update

## Notes

- Limiting VRAM is done with `--vram-reserve-mib`. Do not fill the card to test: it froze the desktop once.
