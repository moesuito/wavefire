# Models

A model is one `.basalt` file. The server reads the architecture from the file and picks the chat format, tool syntax and thinking
switch. Several models can share one address ([router](../configuration/models.md)). [models.json](models.json) lists them for programs to read.

These are the models this project tests. Code for the others that Caldera runs is on the branch `archive/caldera-base`.

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `museglimmer` |
| Kind | mixture of experts: 40 layers (30 GDN, 10 QSA); 256 experts a layer, top-8, plus one shared | dense |
| Packs | `Qwen4-35B-A3B-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), built from Qwen's BF16 checkpoint ([model file](../model-file/qwen4-35b-a3b.md)); STQ experts | STQ (about 3 bits, fits a 16 GB card) and NVFP4 (needs more VRAM; not run here) |
| Context | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 262,144 |
| Drafting | DFlash 2 block drafter in the pack, on; the pack's MTP drafter with `--drafter mtp`; `--spec` default 8 | DFlash 2 block drafter in the pack, on; `--spec` default its block (16) |
| Chat, tools, thinking | yes; `<tool_call>` tools, Qwen's own encoder | yes; `<atem:function_calls>` tools |
| Images | `--vision dynamic` | `--vision dynamic` |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | with images, and FFmpeg on the machine |
| `--kv` | fp16 (default), int8, nvfp4; q4_0, k8v4 and k8v5 are accepted and not measured | fp16 (default), fp8, int8, nvfp4 |
| Several cards | `peer` up to 4, `split` up to 8; untested here ([GPUs](../configuration/gpus.md)) | `split` up to 8; untested here |
| Parallel slots | up to 64 (`--max-running`, default 1); each slot drafts | up to 64 (`--max-running`, default 1); each slot drafts |
| Guide | [guide](qwen4-35b-a3b.md), [precision](../precision/qwen4-35b-a3b.md) | none yet |

The `qwen4exp` engine also holds the shapes of Qwen3.8-Flash-Next, the model it was written for. That model is not tested here; its
[guide](qwen38-flash-next.md) stays because the Qwen4 pages build on it.
