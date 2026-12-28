# Which test covers which kernel

For each kernel family the engine runs on RDNA 4: the kernel it launches, the test that launches the same one, and whether that test is enough. What "enough" means is in [CONTRIBUTING.md](../CONTRIBUTING.md#which-tests-a-change-needs): a double reference, every width, the same bits at every width, nothing written past the end.

**Verdicts**

- **covered**: a test launches the engine's kernel at our shapes and widths and checks all of that.
- **partly**: it launches it, but a width, the reference or the bits are missing.
- **not covered**: no test launches it, or only at another model's shape.

## How to trace it yourself

Do not trust names: a test can carry a kernel's name and run another one. The HIP runtime prints every kernel it launches. Set two variables and read the program's error output:

```sh
AMD_LOG_LEVEL=3 AMD_LOG_MASK=128 build/q8_mma_parity 2> trace.txt
grep -o "kernel : .*" trace.txt | sort | uniq -c
```

The mask is decimal: `0x80` is read as 0 and prints nothing. The names are mangled and end with the template arguments, so two instances of one kernel can be told apart. For the engine, run `wavefire-bench` with the same variables and look in `engine.log` of its `--logs` folder:

```sh
AMD_LOG_LEVEL=3 AMD_LOG_MASK=128 wavefire-bench --model PACK -t conv,struct -p 4096 --seed 1 --logs trace -o json -- --kv nvfp4
```

A second engine run with several conversations at once shows the batch windows: `tools/batch_identity.py ENGINE --model PACK --slots 4 --tokens 48`.

The trace says which kernel ran, not with which settings: two caches can go through one kernel with a flag. Read the test's arguments too.

## Where this table comes from

Traced on 28 December 2026 on an RX 9060 XT, engine `fb8fc0184`, with Qwen4-35B-A3B (NVFP4) and Muse Glimmer 1.5 (STQ): a conversation, a structured text and a 4K prompt for each, then four conversations at once. Conversations at great depth, images, several cards and other cache or weight formats were not traced. Of the tests marked `untried` in CMake, 15 were traced and the others not yet, so a "not covered" below may change to "partly" when they run.

Qwen4 drafts at most 10 tokens by default, so one conversation's windows hold 1 to 11 rows; several conversations share windows of up to 256. Muse Glimmer's windows hold up to 16.

## Qwen4-35B-A3B, decode window

| Family | Kernel on gfx1200 | Test | Widths tested | Verdict |
| --- | --- | --- | --- | --- |
| int8 projections | `dense_sk_t1_direct`, `dense_sk_wmma_gfx12_32`, `dense_sk_wmma_gfx12` | `dense_tc_parity` | 1-40 | partly: int8 rows are compared with another kernel, not with double, and the test stops before the paired projections the engine uses |
| Hyper-connection read | `hip_hc_combine_norm`, `hip_hc_down_inject_wmma_gfx12`, `hip_hc_up_mix_wmma_gfx12` | `hc_fp8_mix_parity` | 1-8 | partly: no reference, and the instance for 9 rows and more never runs, a third of the launches |
| GDN recurrence, one conversation | `rec_fused_hip` | `gdn_dec_hip_parity` | 1-16 | covered |
| GDN recurrence, batch window | `gates`, `seg_conv`, `rec_split_seg`, `rec_norm` | `gdn_dec_hip_parity` | 1-8 rows a conversation, up to 8 conversations | covered. It fails: right against double, but not the bits a conversation has alone |
| GDN commit | `gdn_commit_begin`, `_finish`, `_layers_dyn`, `_layers_seg` | none at our shape | | not covered |
| Router product | `bf16_f32_mmvf_pair_x2048` | `mmvf_multi_parity` | 1-64 | covered |
| Router selection | `route<8,8,1>` | `router_select_parity` | 1-40 | covered |
| Experts, their plan and their sum | `dm_route`, `native_gu_multi<40>`, `swiglu_q8_1_entries_pdl`, `native_down_sub8<40>`, `dm_combine4` | `dec_moe_parity --a3b` | 1-32 | covered |
| Shared expert | `native_i8row_gemv`, `hip_swiglu_q8`, `hip_i8row_down_q8_scale` | `shared_expert_i8_parity` | 1-16 | covered |
| Shared expert past 16 rows | `native_q8p_chain` | `shared_expert_i8_parity` | 17-40 | covered. It fails: right against double, but the sum's order gives other bits than at 1-16 rows |
| Keys, values and query of the attention | `kv_post`, `q_post`; `kv_post_seg` in a batch | `qsa_dec_fused_parity` | 1-8 | partly: it runs an int8 cache, the engine an NVFP4 one through the same kernel. `kv_post_seg` never runs |
| Block scores | `block_scores_rg`, `block_scores`, `block_scores_seg` | `qsa_scores_parity` | 1-8 | partly: not past 8 rows |
| Block top-k | `block_topk_reg` | `qsa_topk_parity`, `qsa_scores_parity` | | covered |
| Attention, NVFP4 cache | `attn_chunk`, `attn_merge`, `fwht256`, `gate` | `qsa_verify_attn_parity` | 1 | partly: only one-row calls, as a reference for another kernel |
| Attention, batch window | `verify_attn`, `verify_attn_merge` | `qsa_verify_attn_parity` | up to 64 rows | partly: compared with an FP32 kernel, not with double |
| N-gram embedding (PLE) | `ple_win_rows`, `ple_win_conv`, `ple_hist_seg` | `ple_win_parity` | 1-7 | not covered: the test runs another model's shape, so other instances |
| Output head | `i8p_rows`, `i8p_wide_gfx12` | `i8p_head_parity` | 1-8 and past | covered, against the exact integer product |
| Sampler | `sampler_greedy`, `sampler_sort` | `sampler_parity` | | partly: its checks passed; how they map to our settings was not read |
| Token rows, flags and copies | `embed_rows`, `copy_*`, `wait_flag_ge`, `broadcast_streams`, `dm_table_put` | none traced | | not covered |

## DFlash 2 drafter, both models

| Family | Kernel on gfx1200 | Test | Widths tested | Verdict |
| --- | --- | --- | --- | --- |
| int8 products (Qwen4) | `q8_gemv_gfx12`, `q8_stream_gfx12`, `q8_wmma_gfx12` | `q8_mma_parity` | 1-40 | partly: against double, but bits across widths are not compared, although its header says so |
| NVFP4 products | `wgemm` | `window_gemm_parity` | 1-16 | covered |
| Convolution, SwiGLU, queries and keys | `dyn_conv2`, `swiglu_bf16`, `attn_qk_prepare<128>` | `dflash2_ops_parity` | one block, 2 and 5 | covered, but the queries' and keys' bits are not compared across blocks |
| Attention | `decode_mma<128>`, `decode_merge<128>` | `dflash2_ops_parity` | one block, 2 and 5 | covered |
| Short list of the head (Qwen4) | `topk_stream_gfx12`, `reduce`, `final_merge` | `head_topk_parity` | 1-128 | covered |
| Likeliest path | `candidate_pairs`, `candidate_walk`, `candidate_path` | `dense_ops_parity` | one block | covered |
| Draft tree (Muse Glimmer) | `candidate_tree` | `dense_ops_parity` | 32 nodes | covered. It fails: a shuffle moved into a branch makes it take wrong candidates |
| Log-probabilities (Muse Glimmer) | `chunk`, `merge` | `logprobs_parity`, not run yet | | not covered |

## Qwen4-35B-A3B, prompt path

| Family | Kernel on gfx1200 | Test | Verdict |
| --- | --- | --- | --- |
| int8 products | `i8_gemm_wmma_64x64`, `i8_gemm_wmma_128x128_gfx12` | `i8_gemm_epilogue_test` | covered |
| Experts, NVFP4 | `batch_gate_up_wmma_128_gfx12`, `batch_down_wmma_128_gfx12`, `moe_fp4_run_wmma_wide` | `moe_fp4_tma_test` and `prefill_fp4_test`, not run yet | not covered |
| Hyper-connection read and mix | `hc_read`, `gr_silu_q`, `gr_up_mix_q`, `fp8_a8_gemm_wmma_gfx12` | `prefill_hc_up_mix_test`, not run yet; `fp8_a8_gemm_test` skips itself | not covered |
| GDN recurrence | `gdn_prepare`, `gdn_chunk_coop_gfx12`, `gdn_conv_hist`, `gdn_out_norm_token` | none traced | not covered |
| Attention, NVFP4 cache | `prompt_attn_warp<2,1>` | `qsa_prompt_attn_parity` | not covered: the test ends at an FP16 cache, which this card declines, before it gets to NVFP4 |
| Attention, FP16 cache (the default) or int8 | `union_attn_gfx12`, `split_d` | `qsa_prompt_attn_parity` | not covered: only int8 runs, and the test asks that values are finite, not right. Read from the code, not traced in the engine. See below |
| Block scores and top-k | `block_scores_bf16`, `block_scores_tail`, `partition`, `count`, `scan`, `place` | `qsa_topk_parity` for `partition` | partly |
| Cache append and block keys | `kv_append_q4_batch`, `append_first`, `append_blocks`, `append_tail` | `kv_nvfp4_parity`, not run yet | not covered |

## Muse Glimmer 1.5 (STQ)

| Family | Kernel on gfx1200 | Test | Widths tested | Verdict |
| --- | --- | --- | --- | --- |
| STQ products, 1-8 rows | `stq_dense_t8` | `museglimmer_stq_dense_parity` | 1, 2, 4, 5, 8 | covered, at all 21 rates |
| STQ products, 9-16 rows | `stq_dense_ws16` | `museglimmer_stq_dense_parity` | 9, 16 | partly: each rate is an instance of its own, and nine of the thirteen the pack uses never run |
| STQ transforms | `stq_dense_in`, `_out`, `_swiglu` | `museglimmer_stq_dense_parity` | 1-64 | covered |
| Decode attention | `attn_mma_hip`, `attn_merge` | `museglimmer_kv_nvfp4_parity`, `museglimmer_glue_parity` | | partly: no double reference in decode |
| Queries, keys and values | `prep` | `museglimmer_kv_nvfp4_parity` | | covered |
| Norms and residual | `add_norm`, `add_norm_pack`, `ffn_end` | `museglimmer_glue_parity` | windows and a prompt chunk | covered, against plain loops |
| Head | `wgemm`, `softcap` | `window_gemm_parity` for `wgemm` | 1-16 | partly: `softcap` never runs |
| Embedding, a tree's kept cells | `embed`, `tree_compact` | none | | not covered |
| STQ prompt products | `stq_dequant_pair1_mxfp8`, `stq_mxfp8_gemm_gfx12` | `museglimmer_stq_prompt_parity` | 1-2,048 | covered |
| Prompt attention | `attn_prompt_hip` | `museglimmer_attn_parity`, `museglimmer_kv_nvfp4_parity` | | covered |
| Drafter's prompt product | `bf16_gemm_scaled_nvfp4_gfx12` | none | | not covered |
| Vision attention | `attention_k` | `museglimmer_vision_kernels` | | not covered: the test runs only the embedding and the pooling |

## Kernels a shuffle can leave with a wrong value

The compiler can move `v_permlanex16` (a warp shuffle at distance 16) into a branch that only some lanes take. A lane whose partner is outside the branch then reads 0. All kernels were built twice for gfx1200, as they are and with that one shuffle held in place, and the machine code compared: it moved in 37 of them. A wrong value can only come out where the two lanes of a pair can disagree about the branch.

| Kernel | Where it moved | Wrong value possible |
| --- | --- | --- |
| `candidate_tree` | the pick of the next candidate | **yes**, seen: `dense_ops_parity` fails. It changes drafts, which the model still checks |
| `split_d` (8 variants) | the sum of a head's probabilities, used by lanes 0-3 only | **yes**, from the machine code: half of the sum is missing. Not measured |
| `union_attn_gfx12` (4 variants) | a row's largest value, used by lanes 0 and 8 only | **yes**, from the machine code, where the row goes on as int8: half of the channels are not looked at. Not measured |
| `route_prior` | the sorting step | not settled. It runs only with the opt-in routing option |
| `attn_mma_hip`, `prep`, `expert`, `native_kernel` of the K-quant prompt, `prompt_i8` | inside a condition both lanes of a pair share | no |

`split_d` and `union_attn_gfx12` read a Qwen4 prompt with an FP16 or int8 cache. With `--kv nvfp4` the engine does not launch them.
