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

### A softer or sharper draft tree for Muse Glimmer
- **Result:** no gain
- **Idea:** the temperature over the tree's scores was picked while a compiler fault made the tree take wrong nodes, so another value might fit the right ones.
- **Test:** conversation and prose of the benchmark at 1.0, 1.3, 1.67 (today's) and 2.2, one run each, same seed.
- **Numbers:** conversation 3.82, 3.89, 3.97 and 3.82 tokens a window; prose 2.78, 2.84, 2.90 and 2.82.
- **Why it failed:** 1.67 is at the top of the curve already.
- **Try again if:** the drafter changes.

### Other shapes of Muse Glimmer's generation product
- **Result:** slower, or no gain
- **Idea:** with the weights read straight to registers, fewer registers would let more waves share a SIMD, a ring of tiles would read later, and whole-number products take half the cycles of FP16 ones.
- **Test:** the kernel alone at 3 bits a weight and 16 rows, the 52 layers' products in ms, same bits required. Today's: 35 to 36.
- **Numbers:** 192 registers 45 to 47, 168 registers 49.7, 136 registers 56.8. A ring of 2 or 4 tiles 60. Reads 2 tiles ahead 49.6, 8 ahead 56.7. INT8 products 36.9 against 38.0 in FP16, before the common factor left the loop, which gave more. Weights always from the cache: 37 to 38, so memory does not hold the kernel back.
- **Why it failed:** the loop is arithmetic: about 610 vector instructions and 16 matrix products of 16 cycles for 4,096 weights. An order that puts an instruction right behind the one it needs costs up to 30%, and tighter registers lead the compiler to such orders. INT8 gives its cycles back to rounding and packing.
- **Try again if:** the instructions change. Waves of 64 lanes were tried, see below.

### Measured round costs for Qwen4's DFlash 2 windows
- **Result:** slower
- **Idea:** Qwen4 cuts a window where the drafts' joint chance falls under a fixed threshold. The rule that weighs measured costs, which other models use, should do better.
- **Test:** conversation, prose and structured text, one run each.
- **Numbers:** 98.3, 91.1 and 270.7 tokens/s, against 111.6, 98.0 and about 279 with the threshold. Windows grew from 3.3 to 6.9 tokens in conversation.
- **Why it failed:** not looked into. The rule took far more drafts than were accepted.
- **Try again if:** its calibration of the drafter's stated chances is checked on Qwen4.

### Waves of 64 lanes for Muse Glimmer's generation product
- **Result:** no gain
- **Idea:** the FP16 sums of the weights run in half the time in a wave of 64 lanes, which is 128 of the loop's 610 vector instructions.
- **Test:** the product alone at 3 bits a weight and 16 rows, the 52 layers in ms, two rounds by turns. The 64-lane version did the same work but its output was not made to match.
- **Numbers:** 36.6 and 36.6 against 35.0 to 35.2.
- **Why it failed:** not looked into. The other instructions take as long per lane, and a lane holds half as many weights.
- **Try again if:** a later compiler or driver treats these waves differently.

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
- **Tried again with 64 GB:** it wins on new long prompts and changes nothing in writing. The numbers are in the [changelog](CHANGELOG.md).

### The wide output head past 32 columns
- **Result:** slower there, so it stops at 32
- **Idea:** use the new WMMA head at every width.
- **Test:** `i8p_head_parity --bench`.
- **Numbers:** 64 columns: 6.55 ms against 4.78 for the prompt path's product. 24 columns: 3.16 against 4.22.
- **Why it failed:** it reads the weights again for every 16 columns.
- **Try again if:** a tile holds more columns.

### Slices of the prompt in the Infinity Cache, for Qwen4
- **Result:** slower
- **Idea:** the last cache reads at about 1,000 GB/s up to 32 MB where the memory gives 353. Basalt cuts GDN's prompt recurrence so that a slice's packets and rows stay in the L2 from one kernel to the next (commit `069d0379b`). The same for the hyper-connections, whose streams are read twice.
- **Test:** `gdn_prompt_parity --bench` at 16,384 tokens, two rounds, with and without one place for all slices' rows. The hyper-connections in the engine, `--profile` at 16K tokens.
- **Numbers:** recurrence whole 7.55 ms; slices of 160 tokens (8 MB) 9.5, 304 (16 MB) 8.6, 448 (24 MB) 8.2, 1,024 7.8, 4,096 7.6. One place for the rows changes nothing. Hyper-connections whole 518 ms; slices of 2,048 tokens 525, 1,024 523, 512 607.
- **Why it failed:** neither waits for memory where the slices would help. The recurrence takes as long with its loads from a few cached chunks. A slice costs it 19 us to start and to end. The hyper-connections' read is bound by memory, but it is the first to touch its rows; the two products after it are bound by their own work, and short slices push one of them onto a slower kernel.
- **Try again if:** those products get so fast that they wait for the streams.

### A wider int8 product for Qwen4's prompt projections
- **Result:** slower, or no gain
- **Idea:** 128 tokens by 256 weight rows refill shared memory less often for each product than today's 128 by 128. That won 14% for Muse Glimmer.
- **Test:** `i8_gemm_epilogue_test --bench`, the int8 products of a 16,739-token prompt.
- **Numbers:** today 544 ms. With 8 waves of 32 x 128 a block 654, with 16 waves of 32 x 64 it is 550.
- **Why it failed:** a wave of 32 x 128 takes 246 registers, so one block fits on a compute unit where two did. With 16 waves the products only do as well as before.
- **How far the card goes:** the matrix instruction alone reaches 168 TFLOP/s in FP8 and 194 in INT8 on random operands, 149 and 152 with the operands read from shared memory, and 105 and 114 when shared memory is refilled from the cache for every 64 values, as a product has to. FP16: 99, 79 and 42. With zeros for operands the first two come out higher, 186 and 187 in FP8. The projections run at 82 to 100.

### Qwen4's prompt attention in FP16, with the queries closer
- **Result:** slower
- **Idea:** the queries are read again for every 32 keys, which is most of the traffic. Keep them in registers or in shared memory.
- **Test:** `qsa_prompt_attn_parity`, 2,048 queries over 32K cells, NVFP4 cache.
- **Numbers:** 17.3 ms with the queries read each time. In registers 27.4, in shared memory 30.6, read two or four steps ahead 18.5 and 19.1.
- **Why it failed:** in FP16 they need 64 registers beside the 128 of the sums, so 784 bytes went to scratch memory. In shared memory they take 32 KB, and one block fits on a compute unit instead of three.
- **What worked:** E4M3, which halves both: 9.1 ms.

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

### More shapes of Muse Glimmer's prompt product
- **Result:** slower, or no gain
- **Idea:** writing operands to shared memory takes a fifth of the product's time, so larger blocks, longer steps or fewer registers might win more than 128 tokens by 256 rows does.
- **Test:** the product alone, the 52 layers in ms for 2,048 tokens, best of four interleaved rounds. Today's, 128 x 256 with 32 x 128 a wave: 859 to 877. Before it, 128 x 128: 974 to 1,032.
- **Numbers:** 256 x 256: 1,065. The same without the output's Hadamard at its end: 820. 256 x 128: 891 to 900. Steps of 128 of K instead of 64: 958. A limit of 216 registers 924, of 192 registers 1,780. In the engine, 256 x 256 with 64 x 64 a wave: 1,462 tokens/s where 128 x 128 gave 1,520.
- **Why it failed:** a block of 16 waves leaves room for one block a processor, which idles while the block waits at its end. Below 220 registers the loop spills.
- **Try again if:** the end of the product moves to a kernel of its own at no cost in traffic.

### A flat prior for the cost of a row in the window rule
- **Result:** works, not worth it
- **Idea:** the rule guesses that a row adds 14% to a window where every weight is on the card. On this card it adds 0.5%, so windows might be too short.
- **Test:** Muse Glimmer verifying paths, conversation and prose, one run each with the same text; then `spec_tests`.
- **Numbers:** 55.0 to 55.9 and 41.9 to 42.1 tokens/s.
- **Why it failed:** with a flat guess the rule never tries a shorter window where rows are dear, which two of its tests check. A lone conversation takes the tree and all 16 rows anyway.
- **Try again if:** a model that verifies paths with every weight on the card needs it, together with a way to try shorter windows.

### Waiting for the most used experts before Qwen4's first token
- **Result:** slower
- **Idea:** when experts come back from the SSD while the reply starts, the first windows might crawl, so hold the first one until the experts behind most of the prompt's routes are back.
- **Test:** the server on 32 GB of RAM, 500 tokens after 16K and 31K, one run for each share of the routes: 0, 0.5, 0.9 and 0.98.
- **Numbers:** first token after 16K at 4.9, 5.2, 5.8 and 6.7 s; after 31K at 8.6, 9.2, 10.8 and 12.5 s. All 500 tokens after 16K at 10.3, 10.6, 10.4 and 11.2 s; after 31K at 15.8, 15.8, 16.0 and 17.0 s.
- **Why it failed:** the CPU computes a missing expert from the mapped file well enough that a window during the return costs less than waiting.
- **Try again if:** the CPU is much weaker, or the drive much slower.

### Skipping runs of keys with no weight in Muse Glimmer's prompt attention
- **Result:** no gain
- **Idea:** where all 64 keys of a run are under 2^-14 of a row's best, the probabilities are 0 and half the products can go, with the same bits.
- **Test:** the engine at 8K and 64K of real text, one run each.
- **Numbers:** 1,618 and 1,618 tokens/s at 8K; 1,504 and 1,505 at 64K.
- **Why it failed:** a wave holds 16 rows, and one of them nearly always gives some key of the run a little weight.
- **Try again if:** rows with the same taste in keys can share a wave.

### Wider or narrower strips of Muse Glimmer's gate and up
- **Result:** no gain
- **Idea:** 4,096 rows a strip halve the launches, 1,024 fit the cache better than 2,048.
- **Test:** the engine at 8K and 16K, by turns.
- **Numbers:** at 16K 1,525 with 4,096 rows, 1,521 with 2,048 and 1,484 with 1,024.
- **Why it failed:** 2,048 rows already stay in the cache with FP16 outputs, and narrower strips add launches.
- **Try again if:** the card's cache or the scratch changes.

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
- **After VRAM pressure:** when another program takes VRAM and gives it back, about 640 MB of ours stayed in shared memory. Seen once, not repeated. A suspect since: AMD's runtime keeps the blocks a program frees, which did the same to Muse Glimmer's pictures until they stopped being allocated each time.

## Worked

Changes that won are in the [changelog](CHANGELOG.md), with their numbers in the commit.

### 2,048-token prompt chunks for Muse Glimmer
- **Result:** worked at the second look
- **Idea:** bigger chunks use the matrix cores better.
- **Numbers:** about 3% at 8K and 16K when first tried, 3.5 to 3.7% at 4K, 8K and 16K when measured again.
- **Why it was dropped at first:** we feared for the VRAM a long context needs. Worked out, it is about 250 MiB, and a 262K NVFP4 context leaves some 3 GB free on a 16 GB card. Now the start takes it when it fits.
