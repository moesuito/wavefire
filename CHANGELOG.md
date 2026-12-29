# Changelog

What changed for someone who runs or builds Wavefire, newest first. Each entry names the measurement behind it. What was tried and did not work is in [EXPERIMENTS.md](EXPERIMENTS.md).

Speeds are from an RX 9060 XT 16 GB with VRAM at 2,800 MHz (about 2,500 stock), Windows 11, HIP SDK 7.2.

## Unreleased

Where both models are on the evening of 29 December 2026, tokens/s, three runs each, with a context of 262K, vision on and the KV cache in NVFP4. The README has the means:

| | Prompt of 5K | Prompt of 8K | Prompt of 16K | Code | Conversation | Structured text |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 6,538, 6,259, 6,260 | 6,860, 6,908, 6,917 | 7,127, 7,059, 7,114 | 173, 176, 164 | 119, 119, 122 | 295, 297, 294 |
| Muse Glimmer 1.5 30B | 1,584, 1,559, 1,561 | 1,599, 1,596, 1,590 | 1,625, 1,637, 1,629 | 146, 134, 134 | 73.7, 74.0, 76.0 | 295, 295, 294 |

- **Setup:** 64 GB of dual-channel DDR4-2933, `--vram-reserve-mib 1536`, Qwen4 with `--ple-io ram --ram-reserve-mib 6144`. Prompts are timed to the first token of the reply. The runs of the other tests are seeds 1 to 3.
- **Against 65K of context without vision:** Muse Glimmer is the same. Qwen4 is 3 to 7% slower: the longer context leaves room for 5,369 experts on the card instead of 5,681. It wrote code at 179, conversation at 124 and structured text at 305, and read 16K tokens at 7,600.
- **One run was repeated.** Qwen4's first run of seed 1 took 14 to 29% longer a window (code 138, structured text 229). The same command gave 173 and 295 later. The cause was not found; the settings and the experts on the card were the same.

### Added

- `wavefire-bench -t code`: how fast a model writes code, here a web page in one HTML file, 4,096 tokens at temperature 0.6. Drafts are right more often than in conversation: a window keeps 7.1 to 7.8 tokens with Muse Glimmer and 4.1 to 4.3 with Qwen4. It is not in the default set, so older results stay comparable.
- `--profile` shows the hyper-connections of a prompt in three stages: read, down and mix.
- `--profile` logs where a prompt's time on the card goes, by stage, with the waits for expert copies apart. The stamps are taken by the card, so nothing waits for them.
- Thinking that writes the same passage for the third time ends, and the model answers (`--thinking-loop-tokens`, on by default). Replayed over 1,425 saved thinking blocks (3.8 million tokens with copies), it ends 5 of Muse Glimmer and 7 of Qwen4. Eleven of the twelve wrote at most 25 new tokens after that point and the other 492 of 5,274. One loop of 10,751 tokens would have ended at 3,614. Two short Muse Glimmer loops, stopped by hand within 1,700 tokens, are too young for it.
- The server log says so when an agent makes the same call with the same result three turns in a row.
- A new web UI: Wavefire's look in dark and light, speed charts, draft acceptance, context, VRAM and RAM always in view, and a chat that opens beside the console with coloured code and each reply's figures.
- [docs/kernel-audit.md](docs/kernel-audit.md): which kernels an RDNA 4 card really runs, what is wrong with them, and what to rewrite first.
- `--profile` works with Muse Glimmer too: every 100 rounds of a lone conversation the log has the card's time in each stage of the window, the picks and the drafter, and what the card waited for.

### Fixed

- **Muse Glimmer: large pictures no longer crawl after several others.** A 2048 x 2048 picture as the seventh in a row took 40 s, now 6.5 ([#54](https://github.com/moesuito/wavefire/issues/54)).
  - For each request the engine gave back the prompt path's buffers and allocated a block of another size for the picture. AMD's runtime keeps blocks it is given back, so they piled up until Windows moved about 0.7 GB of ours to shared memory. With the runtime's cache off (`GPU_RESOURCE_CACHE_SIZE=0`) the old engine took 6.7 s.
  - Prompts and pictures share one allocation now, made at the start. The card stays at 13.2 GB through the seven pictures, where it reached 14.5. That room was left free before, so the context does not shrink.
- **Muse Glimmer: pictures stand between the model's own markers,** `<|image_start|>` and `<|image_end|>`. The server had left them out since the dialect was brought over, so the model saw only a picture's rows. Two pictures with no text between them were refused with an error 500, and now work.
- Muse Glimmer can make several tool calls in one turn. The grammar ended the reply after the first one, so an agent paid one more round trip for each: asked for two at once, 0 of 16 replies made both calls before and 16 of 16 do now.
- Muse Glimmer's tool calls: a reply can no longer get stuck inside a parameter whose closing tag lost its colon, a tag that breaks off no longer slips past the grammar, a call quoted in the thinking stays text, and with tools offered every message names its recipient. In Basalt's test the last one ended the loops that followed a message without a recipient, 13 in 256 requests. The grammar module is now Basalt's of December 2026 (e324fdc3f) with our limits against hostile schemas on top, which also brings its fixes to Qwen4's calls.
- Muse Glimmer thinks before it answers in a JSON format, and `tool_choice: "required"` holds the call from its header on.
- The thinking limit cuts at the same token whatever the draft window. Muse Glimmer's replies start with a header, so the limit was only checked at the end of a window and moved with it.
- A lane shuffle could read zeros where its result was used under a condition, in any kernel of either model (one of them the draft tree's search). An empty `asm` in the shared helper keeps it in place. Qwen4's speed is unchanged.
- Muse Glimmer read a whole conversation again when the date changed, about 5 minutes at 200K tokens, because its template writes the date near the start of the prompt. A conversation keeps the date it started with now, across restarts too, and `chat_template_kwargs.current_date`, which the server ignored, sets another. Tested with the mock engine: the prompt's start stays identical over midnight ([#37](https://github.com/moesuito/wavefire/issues/37), from Basalt).
- DFlash 2 proposed wrong tokens when five or more conversations drafted at once: past 24 columns the short-list search read the output head in a layout it no longer has. Replies stayed right, only slower. `head_topk_parity` passes now, from 15,360 failures.
- Qwen4: a token's stored state could differ in its last bits with the size of the window it ran in. The kernel had no parity test on Radeon; it has one now (`gdn_dec_hip_parity`).
- **Muse Glimmer answered garbage on RDNA 4** from the first public commit (d7370b663) until this fix. A change for RDNA 3, merged from Caldera, altered a kernel both generations shared. The parity test catches it; it had not been run after that merge.
- Muse Glimmer's W4A4 attention test no longer runs on STQ packs, where it reset the display driver.
- A resumed reply no longer reads its whole prompt again (235K tokens took 7 minutes). Merged into Caldera too.
- DFlash 2 keeps its context when a conversation goes back to a checkpoint. Merged into Caldera too.

### Changed

- Pillow 13.0.0 and pypdf 7.4.2, which close known security holes in reading images and PDFs. Run `pip install -r requirements.txt` again.

### Faster: pictures, both models

- **The image encoders' attention is native.** It was translated CUDA with up to 3.4 KB of scratch a lane, and its time grows with the square of the picture's size. A wave now takes one head for 16 or 32 patches, which are the matrix instruction's columns. Encoder time, one run each, seconds:

  | Picture | Qwen4 before | now | Muse Glimmer before | now |
  | --- | ---: | ---: | ---: | ---: |
  | 512 x 512 | 0.34 | 0.05 | 0.62 | 0.23 |
  | 1024 x 1024 | 5.1 | 0.19 | 4.0 | 0.85 |
  | 1920 x 1080 | 18.7 | 0.76 | | |
  | 2048 x 2048 | 78 | 1.5 | 50 | see below |

  - Checked against double. Qwen4's embeddings of four pictures differ from the old ones by 0.7 to 0.8% of their norm, from rounding.
  - Muse Glimmer's largest picture still takes 13 s when it follows several others, because part of its memory leaves the card ([#54](https://github.com/moesuito/wavefire/issues/54)).
- **Qwen4 starts with vision in 38 s instead of 117.** The start encoded a 2048 x 2048 picture to load AMD's matrix library, which a small picture does as well: 80 s to 1.7.

### Faster: Qwen4-35B-A3B

- **GDN's recurrence takes 60% of its time in a prompt:** 268 to 160 ms at 16K tokens. The first token after 16K tokens comes after 2.20 s instead of 2.31, after 33K 4.45 instead of 4.67, two runs each.
  - The 16 x 16 solve of each 16 tokens, and the products after it, were fused multiply-adds with three trips through shared memory. A lane already holds what the matrix instruction wants there, so they are two of them. A block takes a whole value head, where a cost model of an RTX 5090 chose the width before.
  - The packets' triangular solve stays in registers. A call of 16,384 tokens: 10.8 to 7.4 ms.
  - Nothing tested this kernel. `gdn_prompt_parity` compares it with the recurrence written out in double: rows and state are as far from it as before.
- **Sigmoids on the prompt path take the card's reciprocal** instead of a correctly rounded division, one instruction for ten. The value is within one unit in the last place of FP32 and is rounded to 16 bits after. Part of the times above.
- **The hyper-connections' int8 products have kernels of their own** where the bottleneck is 256 wide. Alone they are 27% and 21% faster with the same bits, and the FP32 rows between them are gone. On the RX 9060 XT the engine does not get faster by it: these stages wait for the memory.
- **The sparse attention of a prompt takes 40% of its time.** 16K tokens: 2.77 to 2.31 s from the request to the first token, 33K: 5.8 to 4.7, two runs each. Its stage went from 746 to 281 ms at 16K and from 1,844 to 729 at 33K. A call of 2,048 queries over 32K cells: 20.7 to 9.1 ms.
  - With an NVFP4 cache it works in E4M3 on the 8-bit matrix instruction, as Muse Glimmer's prompt attention does. The queries fit in registers that way. Before, they were read from memory again for every 32 keys, four times as many bytes as the keys.
  - With int8 and FP16 caches it stays in FP16. The values are turned on their way into shared memory, and a stage's loads run beside the products of the one before: 15% faster with int8, 2 times with FP16, the same bits.
  - Together with the experts' change it does not cost precision that could be measured. Seven more pieces of real text, 6,944 tokens scored after prompts of 3,071: a mean KL divergence of 0.0146 from a run that never used the prompt path, 0.0156 before both changes. It was lower or equal in all seven, 0.0010 +- 0.0004 on average.
- **The experts of a prompt are read at twice the speed.** 16K tokens: 3.25 to 2.77 s from the request to the first token, 33K: 6.8 to 5.8, two runs each. A layer of 16,739 tokens takes 13.6 ms instead of 26.9 in the kernels' own test, 62 TFLOP/s instead of 31.
  - NVFP4 has a scale each 16 values, for the weights and, until now, for what they were multiplied by. Applying them took longer than the matrix instruction. The activations are 8-bit now with one scale a row, and the weights take their scales on the way into shared memory.
  - It is also closer to the exact result: 0.065 of the rms from the same experts without any rounding, where it was 0.165 (synthetic weights). On four pieces of real text, 1,024 tokens scored after a prompt of 3,071, the KL divergence from a run that never used the prompt path went from 0.483, 0.0167, 0.0149 and 0.0132 to 0.470, 0.0145, 0.0141 and 0.0113. The first piece is close to random text.
  - The replies to a prompt of 2,048 tokens or more change with this, because the numbers do.
- **Prompts of up to 16K tokens start a reply up to a third sooner.** A prompt sends its experts to the card in thousands of 1.77 MB copies, and the engine put an event after each. Under Windows an event ends a run of the card's copy engine, about 80 us each time, which kept PCIe 4.0 x16 at 12 GB/s of its 28. Up to 16 copies share an event now. 64 GB of RAM, `--ple-io ram`, two runs each, seconds from the request to the first token:

  | Prompt | Before | Now |
  | --- | ---: | ---: |
  | 512 tokens | 0.80, 0.74 | 0.58, 0.59 |
  | 2K | 0.88, 0.87 | 0.55, 0.55 |
  | 8K | 2.52, 2.53 | 1.62, 1.64 |
  | 16K | 4.01, 4.01 | 3.25, 3.31 |
  | 33K | 7.03, 7.01 | 6.78, 6.87 |

  - Same bits: ten prompts of 164 to 17,898 tokens give the same replies and the same 600 log probabilities as before, with `--adapt-swaps 0` on both sides. With swaps on, either version differs from itself between runs, because the CPU rounds an expert differently from the card.
  - From 8K tokens on, the card no longer waits for a copy. What is left is arithmetic and memory.
- **What 64 GB of RAM give Qwen4 on a 16 GB card.** The test PC went from 2 x 16 GB of DDR4-3800 to 4 x 16 GB of DDR4-2933, whose copy speed is 35 GB/s instead of 46. Through the server, one run each, seconds:

  | | 32 GB | 64 GB | 64 GB, `--ple-io ram` |
  | --- | ---: | ---: | ---: |
  | First token after 16K | 4.9 | 5.1 | 3.8 |
  | First token after 31K | 8.6 | 8.7 | 6.5 |
  | 500 tokens after 16K | 10.3 | 9.4 | 8.0 |
  | 500 tokens after 31K | 15.0 | 12.7 | 10.3 |
  | The turn right after 21K | 2.0 | 0.8 | 1.0 |

  - Every expert a prompt displaces has a copy in RAM now, 4,809 of 4,809 where it was 943. They are back in 0.2 s instead of 2 to 5.
  - Writing stays where it was, slower RAM or not: structured text at 306 tokens/s against 307.
  - **Check the card's PCIe link.** After the memory was changed the card ran at 4.0 x8 for a while. The first token after 31K took 6.9 s instead of 6.5 and structured text fell to 300 tokens/s, and nothing warned about it. The engine log's `PCIe probe` line shows it: about 28 GB/s at 4.0 x16, 14 at x8.
- **Structured text is written 6% faster:** 291 to 309 tokens/s, two runs each by turns. Conversation is within the noise, 121.0 to 122.2 tokens/s over five texts (harmonic means): the attention rounds differently, so the texts differ. A window takes 1 to 3% less.
  - The attention over an NVFP4 cache runs on the matrix units, and the four launches after its chunks are one: a call of 9 tokens over 2,051 cells takes 44 us instead of 154. Its error against double stays under 0.001% of the rms.
  - DFlash 2's attention is the kernel described under Muse Glimmer.
- **The first token no longer waits for the SSD after a long prompt.** Experts that gave their VRAM to the prompt come back while the reply is written, those without a copy in RAM read from the file, the most used first. On 32 GB of RAM, two runs each: 6.6 and 6.9 s to 4.9 and 4.9 s after 16K tokens, 12.6 and 12.6 to 8.6 and 8.6 after 31K. The first 500 tokens end sooner too: 11.1 to 10.1-10.3 s, and 16.7-16.8 to 15.0-15.8. The first seconds of a reply are slower than the rest. A prompt that arrives in the meantime does not wait for the return either: what is still missing comes back after it.
- **Prompts with an NVFP4 cache are read up to twice as fast.** One run each on 32 GB of RAM, from the request to the first token: 8K 1,409 to 1,699 tokens/s, 16K 1,785 to 2,717, 33K 1,848 to 2,949. Without the experts' return from the SSD at the end, 16K goes from 2,519 to 4,893.
  - The sparse attention took 4.3 of the 6.5 seconds of a 16K prompt. With this cache every query read its keys alone. Eight queries now share a read, as they did with int8 and FP16 caches: a call of 2,048 queries over 32K cells takes 13 ms instead of 53. The error against double is the old kernel's.
  - What is left is mostly memory. A prompt borrows VRAM from the experts, and those that have no copy in RAM come back from the SSD: 1.7 s after 16K tokens and 3.8 after 33K on the test machine.
- Generation: a window takes 1.2 to 1.3 ms less at the same length, 5 to 6% in conversation and prose, because each of its 81 hyper-connection reads is one launch shorter. Same bits.
- DFlash 2 keeps slightly longer windows. Over four texts each, harmonic means: conversation 112.5 to 116.5 tokens/s, prose 93.9 to 98.9. A single text can still go either way by 5%.
- Projections, output head and drafter kernels past eight tokens. Structured text went from 201 to 240-247 tokens/s, and eight conversation and prose replies together from 94 to 98 before the output head's change.
  - int8 projections at 9 tokens: 324 to 52 us.
  - Output head at 9 tokens: 4.63 to 1.57 ms.
  - Hyper-connection reads take 9 to 16 tokens in one tile: structured text 233 to 240 tokens/s, the mean of two alternating runs each.
  - GDN recurrence for 9 to 16 tokens in one kernel: 1.29 to 0.89 ms of a structured-text window.
  - Shared expert for 9 to 16 tokens: 65 to 27 us at 9, and 1.69 to 1.21 ms of the average structured-text window. End to end it is within the noise (251.9 to 252.3 tokens/s, the mean of two alternating runs each). A token's bits no longer change past eight tokens; `shared_expert_i8_parity` is new and checks it.
  - Router: a native product reads each weight and each activation once. 20.5 to 9.8 us a layer at 8 tokens, 42 to 14 at 9, 153 to 40 at 64; the router's stage goes from 3.00 to 2.50 ms of a structured-text window. Structured text went from 257.8 to 263.6 tokens/s and conversation from 101.6 to 102.5, the mean of two alternating runs each; the conversation figure is within the noise.
  - The router's product no longer uses scratch memory: 9.8 to 7.9 us at 8 tokens, 14.2 to 11.6 at 9. Kernel only, not measured in the engine.
  - DFlash 2 short-list search, 8 rows: 848 to 281 us. Its MLP pair: 199 to 93 us. Draft acceptance is unchanged (62.8% and 63.1%).

### Faster: Muse Glimmer 1.5 30B (STQ)

- DFlash 2's attention is a native kernel. A wave takes one query head for the block's 16 rows, which are the matrix instruction's 16 columns: 45 us a layer instead of about 270. With the change below, conversation goes from 72.2 to 73.8 tokens/s and structured text from 285 to 295, two runs each by turns.
- A round takes 1.0 ms less, 53.8 to 52.8 ms in conversation. The Hadamard transforms around a window's products run inside one wave each, without barriers or shared memory, and the attention's preparation takes the output of its product directly. Two runs each: conversation 71.0 and 72.4 to 72.4 and 73.4 tokens/s; structured text, one run, 285 to 288. Same bits.
- **Replies are written 17 to 49% faster:** conversation 48.0 to 71.6 tokens/s, prose 37.1 to 52.5, structured text 235 to 276. Two runs each, by turns. At 100K tokens of context, one run each, 48.6 to 53.5 and 42.0 to 44.8 from the tree alone.
  - DFlash 2 verifies a tree of drafts again, now that the tree is right. The compiler had moved a lane shuffle into a branch, and the search took wrong nodes. The fixed tree keeps 3.97 tokens a window in conversation, where the likeliest path keeps 3.02. `--draft-tree` is gone, a lone conversation always takes the tree.
  - The product of the STQ weights is a new kernel. The weights go from memory straight to registers, and a slow 32-bit multiplication became two fast ones. The 52 layers' products take 35 ms a window instead of 49.
  - Four small steps between two products run in one launch, twice a layer, and the drafter's convolutions are NVFP4: a window goes from 54.7 to 53.2 ms.
  - Replies are the same, to the last bit of every token's probability, with the tree, with the path and without drafts (2,181 drawn tokens).
- **Prompts are read 26 to 33% faster:** 1,206 to 1,516 tokens/s at 4K, 1,238 to 1,600 at 8K, 1,229 to 1,628 at 16K, two runs each by turns. One run each: 1,507 at 64K, 1,341 at 128K and 1,129 at 232K.
  - The Hadamard transforms around each product run inside one wave, with no barrier. A sublayer's output is added, normed and transformed as the next product reads it.
  - The product works in blocks of 128 tokens by 256 rows, so what it writes to shared memory serves twice the work.
  - The drafter's context takes the 8-bit product too. Its weights were decoded once for every 64 tokens.
  - Quality is where it was. With an NVFP4 cache, 960 next tokens against the FP16 prompt path: KLD 0.0093 +- 0.0008, from 0.0095 +- 0.0009; perplexity 5.005, from 5.033, and 4.998 for the FP16 path.
- Long prompts are read faster still: 1,064 to 1,207 tokens/s at 64K and 885 to 1,095 at 128K, one run each.
  - The prompt attention is a new kernel for RDNA 4. It works in E4M3 on the 8-bit matrix instruction, and 16 positions share one read of the K/V cache where 4 did. A global layer at 61K keys, 2,048 rows: 62.2 to 29.4 ms.
  - Queries, keys, values and probabilities are rounded to 8 bits. With an NVFP4 cache, 960 next tokens of docs and code against the FP16 prompt path: KLD 0.0090 +- 0.0006, from 0.0095 +- 0.0009; perplexity 5.011, from 5.033, and 4.998 for the FP16 path. With an FP16 cache the KLD goes from 0.0022 to 0.0049 +- 0.0012 at the same perplexity.
- Prompts are read about 40% faster: 863 to 1,218 tokens/s at 4K, 884 to 1,244 at 8K, 884 to 1,232 at 16K, two runs each by turns. 64K went from 788 to 1,064, one run each, and 128K is read at 885.
  - The product of weights and activations spent more instructions on scales than on the matrix unit. The weights now share one scale, which changes no bit and gave 15%. The activations have one scale a token instead of one every 32 values, which gave another 21%.
  - The second change moves the last bits of the sums. Against the FP16 prompt path, over 960 next tokens of docs and code: KLD 0.00215 +- 0.00030, from 0.00229 +- 0.00038. Perplexity 4.985, from 4.994, and 4.998 for the FP16 path.
- Replies are written about 8% faster: conversation 44.5 to 48.2 tokens/s, structured text 218.9 to 235.6, prose 34.6 to 37.7. Two runs each, by turns.
  - The drafter's NVFP4 matrices and the output head go through a kernel written for RDNA 4. A window takes about 5 ms less (63.7 to 58.6 ms in conversation). Qwen4's drafter shares it and stays at the same speed.
- A native attention kernel for generation at depth. Up to 8 rows share one read of the K/V cache, where a window took one read for every 4 rows and a draft tree one for each row.
  - One prompt at 235K tokens, two runs each: a round takes 86.0 to 82.4 ms at temperature 0 and 84.7 to 81.8 at 1.0, about 4% less. At 60K it is within the noise (71.4 to 71.7 ms). With a draft tree, 177.7 to 94.4 ms at 235K. Tokens a second are not given: the old kernel alone went from 59.4 to 68.9 between its two runs, because the drafter kept more tokens a round.
  - A global layer at 235K: 2,160 to 1,680 us for 16 rows, 512 to 349 for one row, 10,250 to 1,950 for a tree of 16. Two conversations at 60K: 1,900 to 1,150.
  - The translated kernel is gone. Below 12,000 keys, or 24,000 with 2 to 4 rows, it was up to 9 us a global layer faster on a window's rows, about 0.1 ms of a 64 ms window. Replies have the same bits.
- Prompts are read in chunks of 2,048 tokens instead of 1,024 where every conversation's whole context and the VRAM reserve still fit beside them, about 250 MiB more. The start logs which one it took. 4K tokens: 802 to 830 tokens/s, 8K: 846 to 877, 16K: 846 to 876, the mean of four runs each. Not with `--kv-pool`, which keeps 1,024.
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
