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

## Known failures

Each is a broken promise about bits or a loss of precision where several conversations share a window. One conversation at a time is not affected.

| Test | What it finds | Issue |
| --- | --- | --- |
| `shared_expert_i8_parity`, `q8_gemm_test` | past 16 rows the shared expert sums in another order | [#8](https://github.com/moesuito/wavefire/issues/8) |
| `gdn_dec_hip_parity`, `dec_gdn_parity` | the GDN recurrence of a batch window differs in its last bit | [#8](https://github.com/moesuito/wavefire/issues/8) |
| `qsa_window_attn_parity` | the attention of a batch window is 0.4% to 0.6% of the rms off double | [#23](https://github.com/moesuito/wavefire/issues/23) |

## Where this table comes from

Updated on 29 December for the kernels that changed since; the rest is as traced then.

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
| Attention, NVFP4 cache | `attn_matrix_chunk`, `attn_merge` | `qsa_window_attn_parity` | 1-17 | covered |
| Attention, batch window | `verify_attn`, `verify_attn_merge` | `qsa_window_attn_parity` | up to 17 rows | covered. It fails: 0.4% to 0.6% of the rms off double, and not the bits a conversation has alone |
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
| Attention | `drafter_rows`, `decode_merge<128>` | `dflash2_ops_parity`, `gqa_window_parity` | one block, 2, 5 and 16 | covered |
| Short list of the head (Qwen4) | `topk_stream_gfx12`, `reduce`, `final_merge` | `head_topk_parity` | 1-128 | covered |
| Likeliest path | `candidate_pairs`, `candidate_walk`, `candidate_path` | `dense_ops_parity` | one block | covered |
| Draft tree (Muse Glimmer) | `candidate_tree` | `dense_ops_parity` | 32 nodes | covered |
| Log-probabilities (Muse Glimmer) | `chunk`, `merge` | `logprobs_parity`, not run yet | | not covered |

## Qwen4-35B-A3B, prompt path

| Family | Kernel on gfx1200 | Test | Verdict |
| --- | --- | --- | --- |
| int8 products | `i8_gemm_wmma_64x64`, `i8_gemm_wmma_128x128_gfx12` | `i8_gemm_epilogue_test` | covered |
| Experts, NVFP4 | `batch_gate_up`, `batch_down`, `batch_tokens` | `moe_fp4_batch_test` | covered |
| Experts, NVFP4, prompts under 2,048 tokens | `moe_fp4_run_wmma_wide`, `moe_fp4_run_wmma_128_gfx12` | `prefill_fp4_test`, which expects another byte order and width | not covered |
| Hyper-connection read and mix | `hc_read`, `hc_down_q`, `hc_up_mix_q`; other bottlenecks `gr_silu_q`, `gr_up_mix_q`; FP8 packs `fp8_a8_gemm_wmma_gfx12` | `hc_products_test`, `prefill_hc_up_mix_test`; `fp8_a8_gemm_test` skips itself | the products bitwise against the general path; the read not covered |
| GDN recurrence | `gdn_prepare`, `gdn_chunk`, `gdn_conv_hist`, `gdn_out_norm_token` | `gdn_prompt_parity` | covered, against double |
| Attention, NVFP4 cache | `union_attn_nvfp4`, `split_d` | `qsa_prompt_attn_parity` | covered, against double |
| Attention, FP16 cache (the default) or int8 | `union_attn`, `split_d` | `qsa_prompt_attn_parity` | covered, against double |
| Block scores and top-k | `block_scores_bf16`, `block_scores_tail`, `partition`, `count`, `scan`, `place` | `qsa_topk_parity` for `partition` | partly |
| Cache append and block keys | `kv_append_q4_batch`, `append_first`, `append_blocks`, `append_tail` | `kv_nvfp4_parity`, not run yet | not covered |

## Muse Glimmer 1.5 (STQ)

| Family | Kernel on gfx1200 | Test | Widths tested | Verdict |
| --- | --- | --- | --- | --- |
| STQ products and transforms of a window | `stq_decode`, `stq_dense_carry`, `stq_dense_in`, `_out`, `_swiglu` | `museglimmer_stq_dense_parity` | 1-16 | covered, at every rate of the pack |
| Decode attention | `attn_rows` | `museglimmer_attn_decode_parity`, `museglimmer_kv_nvfp4_parity` | 1-16 | covered |
| Queries, keys and values | `prep` | `museglimmer_kv_nvfp4_parity` | | covered |
| Norms and residual | `add_norm`, `add_norm_pack`, `ffn_end` | `museglimmer_glue_parity` | windows and a prompt chunk | covered, against plain loops |
| Head | `wgemm`, `softcap` | `window_gemm_parity`, `museglimmer_rows_parity` | 1-16 | covered |
| Embedding, a tree's kept cells | `embed`, `tree_compact` | `museglimmer_rows_parity` | 1-16 | covered |
| STQ prompt products | `stq_prompt_in_e4m3`, `stq_prompt_product`, `stq_prompt_swiglu_strip`, `stq_prompt_nvfp4_gemm` | `museglimmer_stq_prompt_parity` | 1-2,048 | covered |
| Prompt attention | `attn_prompt_hip` | `museglimmer_attn_parity`, `museglimmer_kv_nvfp4_parity` | | covered |
| Drafter's prompt product | `bf16_gemm_scaled_nvfp4_gfx12` | `museglimmer_rows_parity` | | covered |
| Vision attention | `attention_k` | `museglimmer_vision_kernels` | | not covered: the test runs only the embedding and the pooling |

## Kernels a shuffle can leave with a wrong value

Fixed on 29 December: the shared helper in `gpu/runtime.hpp` keeps every distance-16 shuffle in place, and `dense_ops_parity` passes. Before that the compiler could move one into a branch that only some lanes take, and a lane whose partner was outside read 0.
