# Kernel audit for RDNA 4

Which kernels an RX 9060 XT really runs, which are worth keeping, and which can go. Read at commit `d7370b663`, by reading the code and compiling it. Nothing here was run on the card.

**Scope:** gfx1200 and gfx1201, Qwen4-35B-A3B (`qwen4exp`) and Muse Glimmer 1.5 (`museglimmer`), and the shared kernels these two reach. Other models and generations are left out.

**How to read the numbers**

- **Measured** numbers come from the project's earlier runs on an RX 9060 XT (VRAM at 2,800 MHz), mostly at `62eab30b5`. The stage profile is older than the fixes to the int8 projections, the output head and DFlash 2.
- **Estimate** means arithmetic: bytes read divided by 330 GB/s, or a measured time minus that floor. A "ceiling" is the most a change could save, not what it will save.
- **Compiled** numbers are clang output for gfx1200 at `-O3` (HIP SDK 7.2): `v` = VGPRs, `scr` = bytes of scratch per lane, `moves` = cross-lane moves in the code (static count, not executed count).
- Line numbers are at the base commit. "Wide" is a window of 9 rows or more.
- `EXPERIMENTS.md` was read. Nothing it lists as refuted is proposed here.

The Qwen4 path described is this PC's: one card, NVFP4 experts partly in VRAM, int8 dense projections, FP8 hyper-connections, int8 head, `--kv nvfp4`. The engine log of that setup says `the MoE tail planned on the device`, which decides several rows below.

## 1. Possible correctness bugs

### 1.1 `topk_mma_kernel` decodes an old weight layout
- **Where:** `src/kernels/cuda/head_topk.cu`, `stage_codes` (202) and `decode_codes` (217-230). Reached with more than 24 columns, or rows that are not a multiple of 128 (`sliced`, 994; `launch_mma`, 1047-1051).
- **Why:** it reads each 128-byte tile as nibbles, bits 6-7 and bits 0-1 (`q80p::codes`). The head is now packed as upper and lower nibble planes, contiguous in 1,024-byte runs on gfx12 (`i8p.cuh`). The two other kernels in the file use `i8p::hi4_at`, `lo4_at` and `codes`. This one was not updated.
- **This explains** the known "wrong past 24 rows". It is not a WMMA problem.
- **Confirm:** `head_topk_parity` at 25, 32 and 64 columns, before and after switching to the `i8p` helpers.
- **Sure:** very (code). One DFlash 2 window has at most 16 rows, so it needs a batch of several to show.

### 1.2 The Muse prompt attention at the base commit
- **Where:** `src/models/museglimmer/kernels/attn_prompt.cu:69`, `kHipWarps = 8`.
- **Why:** raised from 4 for RDNA 3 in `42053e3eb`; the RDNA 4 value stores are laid out for four warps. **Already fixed** on `wavefire` in `20791d112`. Any branch cut before that commit still has it.
- **Confirm:** `museglimmer_attn_parity`.

### 1.3 GDN recurrence: an RDNA 3 commit changed RDNA 4 arithmetic
- **Where:** `src/models/qwen4exp/kernels/gdn_dec_hip.cu:29-46`, from `9735947db`.
- **Why:** `sigmoid_of` guards the approximate reciprocal for gfx11, but its callers changed for everybody: SiLU was `sum / (1 + exp(-sum))` and is now `sum * (1 / (1 + exp(-sum)))`. That rounds twice. The kernel for 9 rows and more (`gdn_window.cu:76, 89, 196`) still divides once. So a row's last bit can depend on whether its window had 8 rows or 9.
- **Effect:** at most rounding noise, but the engine promises that a row's bits do not depend on the window.
- **Confirm:** `dec_gdn_parity` comparing the same rows at T = 8 and T = 9. It may already have differed before that commit; test the parent too.
- **Sure:** that the arithmetic changed, very (diff and assembly). That it shows in output, no.

### 1.4 A WMMA the compiler moved into a branch
- **Where:** `block_scores_bf16_kernel`, `src/models/qwen4exp/kernels/qsa_select.cu:458-480`.
- **Why:** the results are used only under `if (b < max_blocks)`, and `b` depends on the lane. In the compiled code the first tile's 8 WMMAs run after `v_cmpx`, with some lanes off. Their operands were loaded with all lanes on, so it is only wrong if the hardware ignores the registers of lanes that are off. Our earlier int8 failures (exactly `(16 - T) / 16` of the values wrong) suggest it does.
- **When:** only in the last tile, if `max_blocks` is not a multiple of 16. At 262K cells it is 65,538, so near a full context.
- **Confirm:** `qsa_scores_parity` with such a `max_blocks` and queries that reach the last blocks.
- **Fix:** the empty `asm` on the accumulator, as in the newer kernels. Safe to add without waiting.
- **Sure:** very that it is moved; not that it gives wrong output.

### 1.5 Unguarded WMMA the compiler does not move today
Results used only under a lane-dependent condition, with no guard. HIP SDK 7.2 leaves these in place. Another compiler version may not. Add the guard when the file is next touched.
- `hc_fp8_mix.cu:1171` and `1290` (`l_row < nt`)
- `dense_sk_q8.cu`, `dense_sk_q8_wmma_hip_kernel`
- `gqa_attn.cu`, `decode_mma_kernel`

Every other WMMA under a branch that was found in the two models' kernels sits under a condition that is the same for the whole wave, which is safe.

### 1.6 Constants shared between generations without a guard
Not bugs today. Each would break or slow RDNA 4 if someone tuned it for another card, as in 1.2. Removing the other generations removes the risk; until then, add `static_assert`s.

| Constant | Where | What depends on it on RDNA 4 |
| --- | --- | --- |
| `kHipWarps`, `kHipKeys`, `kHipSub` | `attn_prompt.cu:69-75` | the layout in `hip_v_at` (81-82) |
| `kDecKeys`, `kDecRows` | `attn_mma.cu:46-47` | `hip_v_at` (95-101) assumes 16 keys |
| `kHipTileT`, `kHipDownKSplit` | `hc_fp8_mix.cu:45-46` | tile and scratch sizes |
| `UnionSmemGfx12` | `qsa_prompt_union.cu:2756` | host size differs from the device's: see below |

`union_smem_gfx12_bytes` runs on the host, where `__gfx1200__` is not defined. `sizeof` therefore counts arrays that the device layout drops: 24,992 bytes instead of about 16,500 for int8 KV. It asks for too much LDS, not too little, so it only costs occupancy.

**Coverage:** the three newest commits made for other generations were compiled against their parents (`42053e3eb`, `9735947db`, `b39fb5ef1`). They also changed the gfx1200 code of `topk_mma_kernel`, `topk_sliced_kernel`, `attn_chunk_kernel` and `moe_mx_run_wmma_gfx12_kernel`. What changed in these four was not traced, so run their parity tests. The older commits, more than 35, were not compared.

### 1.7 Module-wide scratch
`g_hip_shexp_h` (`shared_expert.cu:292`), `g_hip_scratch` (`hc_fp8_mix.cu:70`) and `g_gdn_key_done` (`gdn_dec_hip.cu:27`) are one per device. Two windows running at once on two streams would overwrite each other. No such case was found. Check it before trying the roadmap's second compute queue.

## 2. The 15 changes most worth making

Savings are **estimates** unless marked measured. The ceilings overlap, so do not add them up. Every change also needs an engine run, alternating before and after.

| # | Change | Expected effect | Effort | Test |
| --- | --- | --- | --- | --- |
| 1 | **Muse STQ decode:** read the trellis words straight to registers | done: 49 to 35 ms of products a window | large | `museglimmer_stq_dense_parity` |
| 2 | **Muse decode attention:** 8 or 16 rows a block, not 4 | large at depth, small in short chats | medium | `museglimmer_attn_parity` |
| 3 | **Qwen4 hyper-connection reads:** 16 columns a tile, then fewer launches | 0.8 ms from 9 rows; ceiling 1.6 ms more at any width | medium | `hc_fp8_mix_parity` |
| 4 | **Qwen4 decode attention (QSA), NVFP4 KV** | done: 154 to 44 us a call of 9 rows | small, then medium | `kv_nvfp4_parity`, `qsa_dec_attn_parity` |
| 5 | **Qwen4 router:** no spill at 5-8 rows, one weight read from 9 | ceiling 0.9 ms | medium | `mmvf_multi_parity` |
| 6 | **Qwen4 shared expert past 8 rows** | ceiling 1.1 ms wide | medium | `shared_expert_parity` |
| 7 | **Qwen4 prompt attention, NVFP4 KV:** native union kernel | done: 4.3 of 6.5 s of a 16K prompt, now 0.28 | medium | `qsa_prompt_attn_parity` |
| 8 | **GDN recurrence past 8 rows** | up to 0.5 ms wide | medium | `dec_gdn_parity` |
| 9 | **DFlash 2 attention** | done: about 270 to 45 us a layer in Muse Glimmer | medium | `gqa_window_parity` |
| 10 | **Qwen4: drop the second int8 copy of the FFN input** | done with item 3: written in the read's own launch | small | `shared_expert_parity` |
| 11 | **`head_topk`:** fix past 24 columns, stream 17-24 | correctness for batches | small | `head_topk_parity` |
| 12 | **Muse one-row attention:** remove the spill | plain decoding and trees | medium | `museglimmer_attn_parity` |
| 13 | **Muse NVFP4 decode products:** 16 columns, no spill | none left: the head reads at 329 GB/s, 2.29 ms | medium | `window_gemm_parity` |
| 14 | **Union attention:** spills, `split_d_kernel`, LDS size | only with int8 or FP16 KV | medium | `qsa_prompt_attn_parity` |
| 15 | **Muse vision attention:** native products | done, with Qwen4's: 50 times faster at the largest size | large | `museglimmer_vision_kernels_test` |

Notes for each:

1. The dense products take 48.8 ms at 16 rows (measured). About 10.7 GB read is 32 ms. `stq_dense_ws16_kernel` stages words in LDS, reads them back, and packs them through LDS again. Block sizes come from the RTX 5090.
2. `kDecRows = 4` (`attn_mma.cu:47`), so 16 rows read K and V four times. At 262K deep the attention takes 34.6 ms with NVFP4 KV (measured). L2 may already hide part of the repeats.
3. `kHipTileT = 8` (`hc_fp8_mix.cu:45`), though a WMMA has 16 columns. One read takes about 33 us up to 8 rows and 43 from 9 (measured), and there are 81 a window. The weights need 12.8 us. The down and up steps each take about twice their floor. Norm, down, up and quantise are four launches.
4. First step: let gfx12 take `qsa_g11_chunk_kernel` and `qsa_g11_merge_kernel`. They already compile for gfx1200 without scratch and are held back only by `prop.major == 11` (`qsa_dec_gfx11.inc:223`). Then write one kernel that also does the rotation, gate and quantise. The stage is 179 us a layer in wide windows (measured) against about 32 for the bytes. It has not been shown that the RDNA 3 kernel is faster here.
5. `bf16_f32_mmvf_pair_kernel<256,8,4>` takes 5 to 8 rows with 400 bytes of scratch. From 9 rows two tiles read the weights twice. Router, selection and planning are three launches. After the hyper-connection read, about 25-29 us a layer remain (measured stage minus measured read); the weights need 3.2.
6. Past 8 rows it falls to one general product per matrix, staged in LDS, plus separate SwiGLU and scale launches. The stage is 38 us a layer wide and 24 narrow (measured). The weights need 9.5.
7. RDNA 4 runs `prompt_attn_warp_kernel<2,1>`: 255 VGPRs and 1,305 moves. `union_attn_gfx12_kernel<1,0,0,1>` is native but **no caller reaches it on any card**: both calls in `prefill/qsa.cpp:306, 313` need unrotated KV, and pass a gate the NVFP4 case refuses (`qsa_prompt_union.cu:2845`). So opening the gfx11 check is not enough. It needs a call with rotated q, then the rotation back and the gate. It also has 192 bytes of scratch.
8. The stage goes from 20 us a layer narrow to 38 wide (measured); part of that is simply more rows. From 9 rows `rec_split_kernel` and `rec_norm_kernel` replace one fused kernel.
9. `decode_mma_kernel` rebuilds NVIDIA's products: 620 to 1,036 moves and 80 bytes of scratch. The time grows with context.
10. `dm_route_kernel` writes the int8 rows of the FFN input to `nat_xq_`. The read before it also writes them to `xq_` in a launch of its own (2.4-2.7 us, measured), 40 times a window. Let the shared expert read `nat_xq_`, as the `route_planned` path already does (`record_layer.cpp:552-554`). First check that both launches write the same bytes.
11. See 1.1. `topk_sliced_kernel<24>` still has 360 moves.
12. `attn_mma_hip_kernel<1,KF>` uses 256 VGPRs and 88 to 240 bytes of scratch.
13. `wgemm_kernel<1,...,8,...>` spills 32 to 48 bytes. The head reads at 218 GB/s at 16 rows (3.46 ms, measured).
14. `union_attn_gfx12_kernel` had 180 to 676 bytes of scratch until it was replaced in December 2026. `split_d_kernel` has about 1,140 moves.
15. `attention_k` has 5,760 moves, 752 bytes of scratch and 20,376 instructions.

**The step from 8 to 9 rows.** A Qwen4 window takes 25.8-28 ms at 8 rows and 31.7 at 9 (measured). The hyper-connection reads explain about 0.8 ms. Items 5, 6 and 8 are the other kernels that change path there. One more row also routes to more experts. The split between these is not known.

## 3. Kernels by family

Verdicts: **keep**, **adapt** (change part of it), **rewrite**.

**Corrections from a trace.** The tables below were read from the code. On 28 December 2026 the kernels the engine launches were logged with both of our packs ([how](../tests/kernels.md#how-to-trace-it-yourself)). Where the two disagree, the trace is right:

- **NVFP4 prompt (`fp4_dense.cu`), Muse Glimmer:** never launched. All text products of our pack are STQ, so its prompt runs `stq_mxfp8_gemm_gfx12_kernel` only. `fp4_dense.cu` needs a pack with NVFP4 text matrices.
- **GDN recurrence in batch windows, Qwen4:** missing from the table. Several conversations together run `gates_kernel`, `seg_conv_kernel`, `rec_split_seg_kernel` and `rec_norm_kernel`, not the fused kernel.
- **GDN recurrence, 9-16 rows, Qwen4:** one conversation now runs `rec_fused_hip_kernel<16,8>` there, not `rec_split_kernel`.
- **Router product, Qwen4:** now `bf16_f32_mmvf_pair_x2048_kernel` at every width. The compiled kernel has 144 bytes of scratch in all three widths.
- **Shared expert, 9-16 rows, Qwen4:** now the same three kernels as at 1-8 rows. `native_q8p_chain_kernel` runs from 17 rows.
- **QSA attention with int8 or FP16 KV, FP16 products, K-quant experts:** not launched with `--kv nvfp4` and our packs, except `f16_wmma_gfx11_kernel`, six times in a 4K prompt's run.

### Qwen4 decode

| Family | What gfx1200 runs | Verdict | Reason and evidence | Sure |
| --- | --- | --- | --- | --- |
| int8 projections (`dense_sk.cu`) | 1 row `dense_sk_t1_direct`; 2-8 `dense_sk_wmma_gfx12_32`; 9+ tiles of 16 | keep | 52-75 us, near the floor | high |
| Hyper-connection read (`hc_fp8_mix.cu:1171, 1290`) | norm, down, up, quantise; tiles of 8 | adapt | item 3. v163 / v65, no scratch | high |
| GDN recurrence, 1-8 rows (`gdn_dec_hip.cu:61`) | `rec_fused_hip_kernel` | keep | one launch. See 1.3 | medium |
| GDN recurrence, 9-16 | `rec_split_kernel<16,8>` + `rec_norm_kernel` | adapt | item 8. v160, scr 28 | medium |
| GDN recurrence, 17+ | `rec_split_tree32_kernel<8>` | keep | rare widths | low |
| Router product (`native_bf16.cu:263`) | `bf16_f32_mmvf_pair_kernel<256,..>` | rewrite | item 5 | high |
| Router selection | `route<8,8,1>`, then `dm_route_kernel` | adapt | fold into the product. No scratch | medium |
| Fused router (`native_router.cu`) | not reached: needs every expert in VRAM (`record_layer.cpp:390`) | keep | right for a bigger card | high |
| Shared expert, 1-8 rows (`shared_expert.cu`) | `native_i8row_gemv`, `hip_swiglu_q8`, `hip_i8row_down_q8_scale` | keep | three launches could be one | medium |
| Shared expert, 9+ | `native_q8p_chain_kernel` per matrix | rewrite | item 6 | medium |
| Routed experts (`iq_kernels.cu`) | `native_gu_multi<40,0,128>`, `swiglu_q8_1_entries`, `native_down_sub8<40,_,32>` | keep | biggest stage, no scratch. 1.77 MB an expert is 5.4 us; see section 5 | low |
| Expert combine (`native_moe.cu`) | `dm_combine4_kernel<10,..>` | keep | small | medium |
| QSA block scores and top-k | `block_scores_*`, `qsa_block_topk_part` | keep | needs the guard of 1.4 | medium |
| QSA attention (`qsa_decode_matrix.inc`) | `attn_matrix_chunk_kernel`, `attn_merge_kernel` | native | item 4, rewritten in December 2026 | high |
| QSA attention, batch windows | `verify_attn` | rewrite | scr 208, 1,224 moves | medium |
| Output head (`i8p_head.cu`) | 1-8 `i8p_rows`; 9-32 `i8p_wide_gfx12`; 33+ `i8_gemm` | keep | 1.57 ms at 9 against 1.54 | high |
| Int8 products of DFlash 2 (`q8_mma.cu`) | `q8_stream_gfx12_kernel` | keep | reference design | high |
| DFlash 2 short list (`head_topk.cu`) | 1-16 `topk_stream_gfx12`; 17-24 `topk_sliced<24>`; 25+ `topk_mma` | keep / adapt / rewrite | items 11 and 1.1 | high |
| DFlash 2 attention (`gqa_drafter_rows.cuh`) | `drafter_rows_kernel`, `decode_merge_kernel` | native | item 9, rewritten in December 2026 | high |
| PLE products | `bf16_f32_mmvf_x2048`, `multi<..,8,4>` | adapt | scr 144 and 272 | medium |
| Sampler (`sampler.cu`) | candidate kernels | keep | scr 592-1,168, but a small share | low |
| Launch count | roughly 20-25 a layer | adapt | an empty stage costs 2.3-2.7 us (measured) | medium |

### Qwen4 prompt path

| Family | What gfx1200 runs | Verdict | Reason and evidence | Sure |
| --- | --- | --- | --- | --- |
| Experts, NVFP4 (`moe_fp4_batch.cu`) | `batch_gate_up`, `batch_down`, `batch_tokens` | native | rewritten in December 2026: 62 TFLOP/s, 31 before | high |
| Experts, grouped (`moe_fp4.cu:4067`) | `moe_fp4_run_wmma_128_gfx12`, `_wide` | keep | native, no scratch | high |
| int8 products (`i8_gemm.cu`) | up to 16 tokens `16x64`; big `128x128_gfx12`; else `64x64` | keep | native, no scratch | high |
| FP16 / BF16 products (`prefill/gemm.cu:1151`) | `f16_wmma_gfx11_kernel` despite the name | adapt | rename; drop the `!is12` branches | high |
| FP8 products (`fp8_gemm.cu`) | 64+ tokens and rows `fp8_a8_gemm_wmma_gfx12`; less `fp8_a8_gemm_wmma` | keep | the small one has scr 48; short prompts only | medium |
| Hyper-connection mix (`kernels_body.inc:444`) | `gr_up_mix_kernel`, `gr_up_mix_q_kernel` | adapt | native, but waits for each load | medium |
| GDN recurrence (`gdn_prompt.cu`) | `gdn_chunk_coop_gfx12_kernel`, stripe 64 | keep | no scratch at 64. Costs in `kStripes` (2076) are the RTX 5090's; by them this card picks 64 | medium |
| QSA attention, NVFP4 KV | `union_attn_nvfp4_kernel`, `split_d_kernel` | native / adapt | item 7, in E4M3 since 29 December 2026. The fallback for wide unions is still adapted | high |
| QSA attention, int8 / FP16 KV | `union_attn_kernel`, `split_d_kernel` | native / adapt | item 14 is done: no scratch. The fallback is still adapted | high |

### Muse Glimmer 1.5

| Family | What gfx1200 runs | Verdict | Reason and evidence | Sure |
| --- | --- | --- | --- | --- |
| STQ decode (`stq_decode.cu`) | `stq_decode_kernel<N, 1>` to 16 rows, `<N, 2>` past them | native | item 1, rewritten in December 2026 | high |
| STQ transforms | `stq_dense_in`, `_out`, `_swiglu` | native | rewritten in December 2026, no scratch, no barrier | high |
| NVFP4 decode and head (`window_gemm*.cu`) | `wgemm_kernel<1,..>`; 8, 16, 32 or more columns | adapt | item 13. No sm_120 path left | medium |
| Decode attention (`attn_mma.cu`) | `attn_mma_hip_kernel<4,KF>`; one-row `<1,KF>` | adapt | items 2 and 12. Four-row: v229-239, no scratch | high |
| Attention merge (`attn.cu:195`) | `attn_merge_kernel` | keep | v17 | medium |
| STQ prompt (`stq_prompt_mxfp8.cu`) | `stq_prompt_product_kernel`, `stq_prompt_in_e4m3_kernel`, `stq_prompt_swiglu_strip_kernel` | native | rewritten in December 2026, no scratch | high |
| NVFP4 prompt (`fp4_dense.cu`) | `fp4_product_hip`, `fp4_swiglu_hip` | keep | v180-186, no scratch, no moves | high |
| Prompt attention (`attn_prompt.cu`) | `attn_prompt_hip_kernel` | keep | with four warps v221, no scratch. See 1.2 | high |
| Drafter prompt (`stq_prompt_mxfp8.cu`) | `stq_prompt_nvfp4_gemm`; `bf16_gemm_scaled_nvfp4_gfx12` for packs without STQ | native | on the 8-bit product since December 2026 | high |
| Vision attention (`vision/kernels.cu`) | `attention_k` | native | item 15, rewritten in December 2026 | high |

The shared encoder in `src/vision` was compiled but its dispatch was not traced. Its `attention_k` had 2,976 to 3,440 bytes of scratch until it was rewritten in December 2026.

## 4. Code nothing on RDNA 4 reaches

**Method:** the sources were preprocessed as a gfx1200 HIP build, with the other model folders, `dense`, `diffusion` and `audio` left out. From every name used in a `.cpp`, names were followed through function bodies. A kernel no chain reaches is listed. This errs towards calling code live, so the lists may be incomplete. Tests were not counted as users: several entries still have a parity test that must go with them. Build after each group. Where a list removes the last fallback of a dispatcher, leave a clear error in its place, not a silent return.

### 4.1 Remove: another GPU generation

| File | Kernels | Dispatch evidence |
| --- | --- | --- |
| `museglimmer/kernels/attn_g11.cu` | whole file | `attn_g11` returns false off gfx11; called in `attn.cu` `attn_decode` |
| `museglimmer/kernels/attn_prompt_g11.cu` | whole file | needs `mx_`, `prompt.cpp:324` |
| `museglimmer/kernels/prompt_g11.cu` | whole file | `prompt_g11_here` |
| `museglimmer/vision/attn_g11.cu` | whole file | `attention_g11_here`, `encoder.cpp:425, 534` |
| `kernels/cuda/window_gemm_g11.cu` | whole file | `nvfp4_g11`, `window_gemm.cu:433` |
| `kernels/cuda/head_topk.cu` | `draft_round_kernel`, `draft_score_kernel`, `draft_best_kernel` | `run_draft`, gfx11 only |
| `include/wavefire/kernels/i8p_screen.cuh` | `i8p_screen_kernel` | gfx12 skips the screen in `i8p_head.cu` |
| `kernels/cuda/native_mmvq.cu` | `native_q8p_chain_gfx11_small_kernel` | empty on gfx1200 |
| `kernels/cuda/fp8_gemm.cu` | `fp8_a8_gemm_wmma_gfx11_128_kernel`, `fp8_a8_gemm_hip_kernel` | 1184, 1207, 1249 need gfx11; the second is for cards without WMMA |
| `qwen4exp/kernels/hc_fp8_mix.cu` | `*_fast_kernel`, `*_wmma_gfx11_kernel`, `*_t1_kernel`, `*_t1_q8_kernel` | `sc.is_gfx12` first; 1706 needs gfx11 |
| `qwen4exp/kernels/gdn_dec_hip.cu` | `rec_fused_gfx11_kernel` | `gdn_g11_on`, 570 |
| `qwen4exp/kernels/dense_sk.cu` | `dense_sk_wmma_gfx11_kernel`, `dense_sk_wmma_gfx11_32_kernel` | gfx11 launchers |
| `qwen4exp/kernels/shared_expert.cu` | `hip_i8row_shexp_t1_kernel` | 729 needs gfx11 |
| `qwen4exp/kernels/qsa_prompt_union.cu` | `union_attn_gfx103_kernel`, `union_attn_kernel` | `qsa_union_is_gfx12` true on gfx12 |
| `qwen4exp/prefill/gemm.cu` | `f16_vdot2_gfx103*`, `f16_tiled_gfx103*`, `f16_fallback_gfx103_kernel`; branches with `!is12` in `launch_wmma_gfx11` | 2448 needs gfx103; 1183, 1190, 1199 |
| `prefill/fp8_gemm.cu` | `fp8_gemm_vdot2_128_gfx103_kernel`, `fp8_gemm_wmma_128_gfx11_kernel` | `wmma_arch` 10 and 11, 1369 and 1375 |
| `prefill/i8_gemm.cu` | `i8_gemm_hip_fallback_kernel` | needs a card without WMMA |
| `prefill/moe_fp4.cu` | `moe_fp4_run_wmma_128_kernel`, `moe_fp4_run_wmma_kernel`, `moe_fp4_run_kernel`, `batch_gate_up_wmma_kernel`, `batch_down_wmma_kernel`, `batch_gate_up_kernel`, `batch_down_kernel`, `quantize_tiled_kernel` | gfx12 returns first, 4070-4094, when `K % 64` is 0 and a tile or block table is given; `run_batch` gets `blk_off` from `expert_fp4.cpp:56` |
| `prefill/moe_mxfp8.cu` | `moe_mxfp8_run_tile16_kernel` | `tile16` needs gfx11, 1703 |

**Do not remove by name.** These say gfx11 and run on RDNA 4: `f16_wmma_gfx11_kernel`, `f16_wmma_gfx11_splitk_kernel` and `f16_wmma_gfx11_grouped_kernel` (`prefill/gemm.cu`), and `hip_router_bf16_pair_plan_multi_gfx11_kernel` (`native_router.cu:1237`, when every expert is resident). Rename them. Keep `qsa_dec_gfx11.inc` until item 4 is decided.

### 4.2 Remove: NVIDIA only
HIP never selects these, whatever the card.

| File | Kernels | Dispatch evidence |
| --- | --- | --- |
| `qwen4exp/kernels/mid_chain.cu` | whole file | `mid_chain_supported` returns false on HIP, line 20 |
| `qwen4exp/kernels/hc_fused.cu` | the fused read; `hc8_quant_kernel` | HIP goes to `hc_fp8_mix.cu`. Keep the `hc8_*` views that other files call |
| `kernels/cuda/moe_tile.cu`, `expert_tma.cuh` | all tile kernels | `tile_format` returns 0 on HIP, `expert_resources.cpp:40`. Remove the calls in `record_moe.cpp:85-86` too. `expert_tile.cuh` is also included by the peer code (`dec_moe_tile.cuh`) |
| `qwen4exp/kernels/dec_moe.cu*` | `dm_glue_gu_kernel`, `dm_glue_gu1_kernel`, `dm_gu_kernel` | glue needs `sh_fork`, false on HIP, `record_layer.cpp:318, 325` |
| same | `dm_vram_kernel` | `dm_->vram` is only ever -1, `expert_resources.cpp:135` |
| `qwen4exp/kernels/verify_kernels.cu` | `gdn_commit_lazy_kernel`, `mtp_draft_cond_kernel` | `lazy_on` returns false on HIP, `commit.cpp:61`; the second has no launch in a HIP build |
| `qwen4exp/kernels/dense_tc.cu` | the body under `!HIP` | the HIP build uses `dense_sk` |
| `qwen4exp/kernels/dense_sk_q8.cu` | `dense_sk_q8_mma_kernel` | HIP uses `dense_sk_q8_wmma_hip_kernel` |
| `kernels/cuda/gdn_window.cu` | `rec_kernel`, `rec_seg_kernel`, `rec_tree32_kernel` | HIP takes the `rec_split_*` ones, 1100-1118 |
| `kernels/cuda/gdn_prompt.cu` | `gdn_chunk_kernel`, `gdn_chunk_gfx12_kernel` | HIP skips stripe 8; `g12` is 3 on gfx12 and never 1, 2119-2135 |
| `museglimmer/kernels/stq_prompt_mxfp8.cu` | `stq_mxfp8_gemm_kernel` | gfx12 returns first in `launch_mx_gemm` |

### 4.3 Remove: no caller for these two models
Most were called only by models that are leaving, or by nobody.

| File | Kernels (or host function) |
| --- | --- |
| `kernels/cuda/mhc.cu`, `mhc_plain.cu` | whole files (DeepSeek, GLM, Hy4) |
| `kernels/cuda/router.cu` | whole file (Ernie, Inkling, Gemma, DeepSeek) |
| `kernels/cuda/bf16_gemv.cu` | whole file, no caller |
| `kernels/cuda/expert_plan.cu` | `sort_count`, `sort_scan`, `sort_scatter` (`moe_sort`) |
| `kernels/cuda/dense_ops.cu` | `attn_gate_token`, `bf16_rows_dot`, `bf16_rows_dot_tiles`, `compact_tree_kv`, `compact_tree_rec`, `dequant_q8_1_rows`, `f32_rows_dot`, `f32_rows_dot_cpasync`, `gdn_gating_proj`, `rms_norm_rows`, `rms_norm_rows_bf16`, `scale_values`, `swiglu_clamped`, `to_f32`, `tree_verify_sample` |
| `kernels/cuda/elementwise.cu` | `add_row_bias`, `add_row_bias_bf16`, `copy_i32x3_from_mapped`, `doorbell_publish_value`, `gdn_gate`, `rms_norm_weighted`, `scale`, `silu` |
| `kernels/cuda/row_norm.cu` | `hc_pre_rms_norm`, `layernorm_affine_rows`, `layernorm_rows`, `rms_norm_rows` |
| `kernels/cuda/gqa_attn.cu` | `kv4_to_int8`, `kv8_rotate_rows`, `prompt_i8`, `prompt_i8_merge`, `prompt_k8v5`, `prompt_f16` |
| `kernels/cuda/native_mmvq.cu` | `native_mmvq_multi_seg`, `native_q80_mma_seg`, `native_small_q80_heads`, `native_small_q80_seg` |
| `kernels/cuda/native_mmvq_mx.cu` | `mx_mmvq_grouped`, `mx_mmvq_pair` |
| `kernels/cuda/` others | `gdn_conv_commit` (`gdn_commit.cu`), `gated_mlp_plan` (`iq_kernels.cu`), `exl3_pair_rows_v8` (`exl3_kernels.cu`), `router` (`moe_ffn.cu`), `from_blocks`, `to_blocks` (`nvfp4_planes.cu`), `dequant_q8_0`, `dequant_q8_K` (`quantize_act.cu`), `fp8_a8_quantize_hip` (`fp8_gemm.cu`), `sampler_greedy_cluster`, `sampler_greedy_top_prob_cluster` (`sampler.cu`) |
| `prefill/` | `gather_tails` (`moe_fp4.cu`), `rows_f16` (`moe_mxfp8.cu`), `transpose_scales` (`q8_gemm.cu`), `fp8_gelu_mul_quantize`, `fp8_gelu_mul_quantize_reg_gfx12` (`fp8_gemm.cu`), both `swiglu_clamped_quantize*` (`mmq/`) |
| `qwen4exp/kernels/` | `pk_moe.cu`, `rope.cu` and `gdn.cu` whole; `s_gemv`, `s_gemv_q8k`, `s_gemv_split` (`s_gemv.cu`; its `q8_0_split` and `q8k_split` entries have callers); `qsa_gate_apply`, `topk` (`qsa.cu`); `dense_steps`, `ident_hits`, `word_copy_list` (`verify_kernels.cu`); `dm_test` (`dec_moe_kernels.cuh`) |
| `qwen4exp/prefill/kernels_body.inc` | `copy_f4`, `gr_mix`, `gr_norm`, `split_q` |
| `museglimmer/kernels/glue.cu` | `bf16_gemm_scaled_gfx12`; its NVFP4 sibling is used |
| `museglimmer/kernels/stq_prompt.cu` | `stq_prompt_gemm`, `stq_prompt_in`, `stq_prompt_norm_fp16_in`, `stq_prompt_out_inplace`, `stq_prompt_swiglu_strip`: only the FP16 and hybrid modes, which only `stq_prompt_parity` sets. Keep them if the test needs a reference |
| `vision/encoder_cuda.cu` | `probe` |

### 4.4 Separate: other shapes inside Qwen4 code
The A3B shape is `kA3b` (2048 wide, index 2) in `qwen4exp/shape.hpp`. The others are `kFlash` (Qwen3.8-Flash-Next, 2560) and `kMoe` (2048).

**The namespaces mislead.** Do not delete `q4_flash` or `q4_moe` whole: A3B borrows from both.

| File | A3B uses | Can go |
| --- | --- | --- |
| `qsa_decode_attn.cu`, `qsa_dec_attn.cu`, `qsa_prompt_attn.cu` | `q4_moe` | the `q4_flash` copy |
| `qsa_dec_fused.cu`, `native_qsa_indexer.cu` | `q4_flash` | the `q4_moe` copy |
| `fused_gr.cu` | `q4_a3b`, only for reads that are not FP8 | `q4_flash`, `q4_moe` |
| `prefill/kernels.cu` | `prefill_a3b` | `prefill_flash`, `prefill_moe` |

Kernels and sizes only the other shapes use:

- `dense_sk.cu`: `launch_ch<5>`, `<6>`, `<12>` (inputs 2560, 3072, 6144), 1488-1501. A3B uses 2048 and 4096.
- `gdn_dec_hip.cu:576-582`: `NJ` 10, 14 and 16. A3B is 8.
- `gdn_window.cu`: `NJ` 20 (5120 wide), 1100.
- `gdn_prompt.cu`: every `HV` 48 instance. A3B has 32 value heads.
- `qsa_mid.cu`: `qproj_half_kernel`; `N == 2560` in `record_qsa.cpp:95`.
- `qsa_select_wide.cu`: whole file, indexer width 256 (`kMoe`). A3B has 128.
- `router_top10.cu`, `route_prior`: 512 experts, top 10. A3B has 256, top 8.
- `native_router.cu`: `hip_router_bf16_pair_plan_multi_kernel`, taken only when the input is not 2048 wide (1237).
- `dec_moe_host.cuh:254`: the 640-wide expert mixes.
- `native_ple_postops.cu:58`: `ple_wide`.
- `record_layer.cpp:241` and `decode/mtp/head.cpp:19`: `N == 2560` branches.

### 4.5 Your decision: supported, but not used on this PC
Reachable, so not dead.

- **Several GPUs:** `dec_moe_peer*`, `dm_peer_kernel`, `dm_mix_*`, `peer*.cpp`, layer splits.
- **Other weight formats of the same model:** K-quant and Q8_0 experts and heads (`q5k_head.cu`, `q6k_head.cu`, `q80_vhead.cu`, `q80_proxy.cu`, `native_mmvq*`, `mmq/`, `s2_*`), MXFP8 (`moe_mxfp8.cu`), STQ experts (`exl3_kernels.cu`).
- **Other KV formats:** `kv_q8.cu`, `kv_k8v5.cu`, the Q4_0 modes.
- **Gfx1201 only:** GDN prompt stripe 32. By the cost table a card with 56 compute units picks it.

## 5. What needs the card

1. Whether a WMMA with lanes off reads their registers (1.4). A ten-line kernel settles it.
2. Whether 1.3 changes any bit, and whether it already did before that commit.
3. How much of the 8 to 9 row step belongs to each kernel. Run the stage profile at exactly 8 and 9 rows on current code.
4. Whether the routed experts are near their floor. Wide windows spend about 225 us a layer there (measured), which would be the reading time of about 42 experts. The number of distinct experts per layer was not recorded. If it is much lower, this moves near the top of the list, since it is the largest stage.
5. The time of the Qwen4 prompt attention. No stage number exists, so item 7 may belong higher or lower.
6. Whether `qsa_g11_*` beats the current decode attention on RDNA 4.
7. How often L2 serves the repeated K and V reads in Muse (item 2).
8. Why Muse takes 179 ms a window at 235K when about 104 was predicted. Nothing read here explains it.
9. Real occupancy. LDS and VGPR numbers give a bound, not what the scheduler does.
10. The true cost of a launch. The 2.3-2.7 us is an empty stage with its time stamp.
11. Stripe costs of the GDN prompt kernel on RDNA 4.

No code of another engine was opened for this audit.
