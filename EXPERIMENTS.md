# Experiments

What we tried, above all what did not work, and why. Read it before you start on something, and add to it when you finish. A failed attempt with numbers saves the next person a day, so it is as welcome as a fast kernel.

## How to add one

Newest first within its section, in this form. Keep the numbers even when they are disappointing.

```
### Short name of the idea
- **Result:** no gain / slower / wrong output / refuted / works, not worth it
- **Idea:** what should have got better, and why you thought so
- **Test:** what you ran, on which card and commit
- **Numbers:** before and after
- **Why it failed:** what you know, and what you only suspect
- **Try again if:** what would have to change
```

"It did not work" without a number does not count. If you do not know why it failed, write that.

All entries below: RX 9060 XT 16 GB (gfx1200), VRAM at 2,800 MHz, Windows 11, HIP SDK 7.2, December 2026.

## Did not work

### Ways to a faster Muse Glimmer attention that lost
- **Result:** slower, or no gain
- **Idea:** one read of the K/V cache for all 16 rows of a window, more waves on the card at once, and no shared memory reserved for trees that are not there.
- **Test:** `museglimmer_attn_decode_parity --bench`, NVFP4 cache, 1,024 to 235,000 keys.
- **Numbers:** 16 rows a block: 90 us against 66 with 4 rows a block on a window layer. Holding the kernel to 192 registers so that 8 waves fit a SIMD: 843 to 900 us against 620 for 4 rows at 235,000 keys, from spills.
- **Why it failed:** at 16 rows the arithmetic takes the time, not the reads: some 1.2 TFLOP a window at 235,000 tokens. What helped was more tiles between two waits, and exactly as much shared memory as a call needs.
- **Try again if:** the queries' second fp16 term can go, which is a third of the products. That changes the output's bits and needs the quality suite.

### Draft trees for Muse Glimmer on RDNA 4
- **Result:** works, not worth it
- **Idea:** DFlash 2 can verify a tree of drafts instead of the likeliest path, which should keep more tokens a window. It was the default until December 2026.
- **Test:** the server with trees and with paths by turns, same prompts and seeds: five short prompts at temperature 0 and 1.0, then three prompts each at 60K and 125K.
- **Numbers:** short prompts keep 3.48 tokens a window with a tree and 3.30 without, but a window takes 70.2 ms against 64.3. At 125K a window takes 129 to 142 ms against 72 to 76.
- **Why it failed:** a tree marks every draft with the placeholder chance 2, so the policy always takes all 16 nodes. A path carries real chances and is cut to about 7 to 10 rows. The attention also read the K/V cache once for each row of a tree, 16 times a window. The native attention (`attn_rows.cu`) no longer does, and paths still win: a window takes 78 ms against 71.4 at 60K, 94.4 to 96 against 82 at 235K. One prompt, two runs.
- **Try again if:** the tree's nodes carry their real chances (`DraftTree::edge_p`), and `candidate_tree` picks the best nodes: it was found to pick wrong ones on this card, which weakened the trees in this test.

### Nontemporal loads for gfx1200 in the GDN recurrence
- **Result:** no gain
- **Idea:** four `#if` lines in `gdn_dec_hip.cu` and `verify_kernels.cu` name gfx1201 and leave gfx1200 out, so our card might be on a slower path.
- **Test:** Qwen4 NVFP4, two alternating runs each and a stage profile.
- **Numbers:** the stage took 1.12 ms without and 1.11 with. Structured text: 225.5 and 224.9 tokens/s without, 225.1 and 224.8 with.
- **Why it failed:** the state is read and written once a window, so the cache hint has nothing to save (suspected).
- **Try again if:** the recurrence stops fitting in the cache.

### Smaller or larger draft windows for Qwen4
- **Result:** no gain
- **Idea:** several kernels slow down past eight rows, so limiting a window to eight might win.
- **Test:** `--spec 7`, `8` and `9`, one run each.
- **Numbers:** conversation 106.0, 102.9, 103.0; structured 234.9, 237.1, 234.2; prose 89.6, 94.1, 93.6 tokens/s.
- **Why it failed:** what a shorter window saves, it loses in accepted tokens.
- **Try again if:** acceptance or the kernels past eight rows change a lot.

### The n-gram table of Qwen4 in RAM, on 32 GB
- **Result:** slower
- **Idea:** the table is read from the SSD every window (1.4 ms at 3 tokens, 3.2 at 9), and RAM would be instant.
- **Test:** `--ple-io ram` against `direct`, fresh text, two runs each.
- **Numbers:** conversation 53 against 78-81 tokens/s, prose 68-70 against 81-83.
- **Why it failed:** the table takes 10.7 GiB and left RAM for 1.9 GiB of experts instead of 5.6. The rest came from the SSD, which costs far more.
- **Try again if:** the PC has 64 GB.

### The wide output head past 32 columns
- **Result:** slower there, so it stops at 32
- **Idea:** use the new WMMA head at every width.
- **Test:** `i8p_head_parity --bench`.
- **Numbers:** 64 columns: 6.55 ms against 4.78 for the prompt path's product. 24 columns: 3.16 against 4.22.
- **Why it failed:** it reads the weights again for every 16 columns.
- **Try again if:** a tile holds more columns.

### One product for Muse Glimmer's gate and up matrices of different rates
- **Result:** no gain
- **Idea:** 36 of 52 layers have different rates and run as two products; Basalt merges them.
- **Test:** ABBA, prompt and generation.
- **Numbers:** 573.5 against 573.5 tokens/s, 81.6 ms a window in both.
- **Why it failed:** not known. The merged product reads the same bytes and does the same arithmetic.
- **Try again if:** the prompt kernel becomes bound by launches rather than by work.

### Prefetching the next key tile in Muse Glimmer's prompt attention
- **Result:** no gain
- **Idea:** the same trick made the decode attention faster.
- **Numbers:** none kept, which is a gap: we only noted no gain and registers spilled to memory.
- **Why it failed:** the prompt kernel already uses most of its registers, so the prefetch spilled.
- **Try again if:** the kernel needs fewer registers.

### Other loops for Muse Glimmer's prompt product
- **Result:** no gain worth the code, once the scales had left the loop
- **Idea:** the loop waits at two barriers a step, or for memory, or for shared memory that the weights need not go through.
- **Test:** a standalone copy of the kernels, 2,048 tokens, 19,968 x 6,656 and 6,656 x 19,968, three runs each. All gave the same bits as the kernel now in the engine.
- **Numbers:** TFLOP/s of the product, gate then down: today's loop 98 to 106 and 101 to 105. Shared memory in two halves with one barrier a step: 111 and 107. 64 tokens by 256 rows with the weights read straight into registers: 102 and 104. The same with nontemporal loads: 83 and 77. Strips of 512 and 256 rows instead of 2,048: 6 to 40% slower.
- **Why it failed:** the card is at its power limit in all of them, about 182 W, and its clock falls from 2,984 MHz in a loop of matrix instructions alone to 2,601. Reading the same tiles from cache all the time changes nothing, so memory bandwidth is not the limit. The matrix instruction alone reaches 180 to 194 TFLOP/s.
- **Try again if:** a loop moves clearly fewer bytes for each product, such as 4-bit weights, or the power limit changes.

### Scaling STQ weights at the end of the sum
- **Result:** wrong output
- **Idea:** move a factor of 4,096 out of the inner loop.
- **Test:** `museglimmer_stq_dense_parity`.
- **Why it failed:** the output bits changed, because the sums round differently.
- **Try again if:** never for a drop-in kernel. It would need the quality suite.

## Suspicions that measurement refuted

### Muse Glimmer's slow windows at 235K come from outside the kernels
- **Result:** refuted
- **Idea:** the kernels timed alone predicted about 104 ms a window and the server took 179, so something in the server had to cost the rest.
- **Test:** the server at 235K with the prompt's reading skipped, timing each call inside a round.
- **Numbers:** the window call itself took the time: 207 ms with a 16-node tree, 66 to 82 ms with a path. Work outside the calls was small.
- **Why it failed:** the prediction had timed a "tree window" of 92 ms whose drafts came from an empty cache. We did not log its size; it was probably a small tree.

### The GPU waits for the CPU's experts in Qwen4
- **Result:** refuted
- **Idea:** Brilliance computes experts that do not fit in VRAM on the GPU, over PCIe. Ours go to the CPU, so that wait might explain the time.
- **Test:** `--wait-stats` with a clock-tick correction, since the counter reports 10 ns ticks as 1 ns.
- **Numbers:** about 0.2 to 0.4 ms of a 21 ms window.
- **Why it failed:** only about one expert a layer goes to the CPU, and it runs beside the GPU's own.
- **Try again if:** far fewer experts fit in VRAM.

### Windows delays the end of a window
- **Result:** refuted for our case
- **Idea:** ROCm has an open bug where graph launches on Windows finish late (ROCm/rocm-systems#15521).
- **Test:** a timeline of the window on the host.
- **Numbers:** the window's end was seen about 2 ms after the last layer rang, which is what the last experts and the output head take.
- **Try again if:** the driver or the way we launch changes.

### The first windows of a new width are slow because their graph is captured
- **Result:** refuted
- **Test:** timed the first and later windows of each width in Muse Glimmer.
- **Numbers:** the same cost. We did not keep the figures.

## Open questions

- **Qwen4 varies between runs:** the same structured text once ran at 161 tokens/s and later at 201. Rows of the n-gram table that the SSD had not served recently are the suspect, not proven.
- **After VRAM pressure:** when another program takes VRAM and gives it back, about 640 MB of ours stayed in shared memory. Seen once, not repeated.

## Worked

Changes that won are in the [changelog](CHANGELOG.md), with their numbers in the commit.

### 2,048-token prompt chunks for Muse Glimmer
- **Result:** worked at the second look
- **Idea:** bigger chunks use the matrix cores better.
- **Numbers:** about 3% at 8K and 16K when first tried, 3.5 to 3.7% at 4K, 8K and 16K when measured again.
- **Why it was dropped at first:** we feared for the VRAM a long context needs. Worked out, it is about 250 MiB, and a 262K NVFP4 context leaves some 3 GB free on a 16 GB card. Now the start takes it when it fits.
