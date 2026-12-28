# Precision

What a model computes in and what each rounding costs. The method is shared: the [quality suite](quality-suite.md).

- [Qwen4-35B-A3B](qwen4-35b-a3b.md): the pack's per-part formats, decode and prompt roundings, and quality against its BF16
  reference by kind.
- [Calibrated NVFP4 packs](calibrated-nvfp4.md): routed experts rounded against their inputs' statistics (weighted scales, GPTQ error
  feedback, on the GPU), how to build one, and what it buys Qwen4-35B-A3B.
- [Qwen3.8-Flash-Next](qwen38-flash-next.md): the engine Qwen4-35B-A3B shares: stages, prefill, the measured costs, drafting and the lossy
  flags. The model itself is not tested here.
- [EXL3 packs](exl3.md): the expert format, kernel parity, and measured quality and speed.
- [How quality is measured](quality.md): the suite in brief, the lossy routing flags, greedy identity and wikitext KLD.
- [Quality suite](quality-suite.md): a stored BF16 reference on chat conversations, scored by KLD, top-1 and PPL ratio with
  conversation-bootstrap error bars, paired A/B and a smoke slice.

The numbers on these pages were measured by Basalt on other hardware.
