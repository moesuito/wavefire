# Contributing to Wavefire

Wavefire is a local LLM inference engine for RDNA 4, Windows first. Speed claims are the product here, so evidence matters more than anything else. What to work on is in [ROADMAP.md](ROADMAP.md).

**The short version**

1. Understand what you are proposing and say it in your own words.
2. Test it, and show the output.
3. Say what you did not test.
4. One topic per pull request.

## No AI slop

Using AI is fine. We do it every day, and our commits say so. What we do not take is work nobody understood or checked.

You do not have to be a programmer, or to know every line of a kernel. You do have to know what you asked for, what changed because of it, and how you know it works. Before you open a pull request, be able to answer these without a model's help:

- What was wrong or slow, and how did you notice?
- What is different now for someone who runs the engine?
- What did you run to check it, on which card, and what came out?
- What did you not check, and what could still break?

Say in the pull request if AI wrote a good part of it. That does not count against you. You are responsible for all of it either way.

**We close these without a full review:**

- The author cannot explain the change, or answers questions with pasted model output they did not check.
- A speed or quality claim without the command and its output.
- Numbers, logs or test results that were not really produced. This one also ends the conversation about future pull requests.
- A test weakened, skipped or deleted so that a change passes.
- Large rewrites, renames or reformatting that nobody asked for.
- Several unrelated changes in one pull request, or work that another open pull request already does.

A small, tested, plainly explained fix from a first-time contributor is worth more than a thousand unexplained lines.

## Which tests a change needs

These come from Basalt and Caldera, and we keep them because they catch real mistakes.

| Your change | What it needs |
| --- | --- |
| A new or changed kernel | Parity test, microbenchmark, end-to-end benchmark |
| Engine code outside the kernels | The CPU tests, and the end-to-end benchmark if it can touch speed |
| Anything that changes the numbers a model computes | The above and the quality suite |
| Python server, tools or converters | Their tests, with a new case for what you fixed |
| A new default or limit | A measurement on an RDNA 4 card that justifies it |
| Documentation | That the commands you wrote work |

**Parity.** A kernel of the decode window or the prompt path is compared with a double-precision reference on the CPU, on random data and at the model's real sizes. The kernel it replaces can be a second reference, never the only one: both may be wrong. The test Which test covers which kernel is in [docs/kernel-tests.md](docs/kernel-tests.md): update it with the kernel.

- calls the function the engine calls, with the arguments that lead to the same kernel on RDNA 4. Trace the dispatch: two tests carried a kernel's name while running another one;
- covers every width the engine can send it, and one past each limit where the kernel changes;
- checks that a token's bits are the same at every width and in every place of the window;
- checks that nothing is written past the end;
- reports the largest absolute and relative error, and says why its limit is what it is;
- has a `--bench` mode for the microbenchmark.

```sh
ctest --test-dir build -R q8_mma_parity --output-on-failure
```

**Microbenchmark.** Time per call and GB/s of weights read, before and after, at each width. On an RX 9060 XT a good kernel reads weights at about 300 GB/s. For a decode kernel, add the time of its stage in the engine.

**End to end.** `wavefire-bench` with the old and the new build in ABBA order (old, new, new, old), in one session, with nothing else using the card:

```sh
wavefire-bench --model PACK --engine build-old/bin/wavefire -p 4096,16384 -t conv,struct,prose --seed 1 -- --kv nvfp4
```

Report all four runs. Sampled text can take another path after a change, so compare milliseconds per window as well as tokens per second.

**Quality.** If the arithmetic is unchanged, greedy output must be identical to the old build's. If it changed, run the [quality suite](docs/precision/quality-suite.md): mean KLD, top-1 agreement and PPL ratio with error bars.

**Conditions.** Card, driver, HIP SDK version, OS, power limit and memory clock. Say so if the card is overclocked.

If you cannot run something, for example because you own no RDNA 4 card, say which test is missing. We may run it for you. A missing test you tell us about is fine; one we have to discover is not.

## What a native kernel is

Every kernel here is to be written for RDNA 4. Compiling as HIP is not enough: a kernel is native when the answer to each of these is yes. A "no" needs a reason, with a number, in the commit.

1. **Wave32.** It is built for waves of 32 lanes, and no step stands in for an instruction or a warp layout of another card.
2. **Real matrix products.** Products of int8, FP8, FP16 or BF16 rows use WMMA in its own 16 x 16 x 16 shape, with all sixteen columns doing work when the window has them. Nothing from the `ldmatrix` and `m16n8` helpers of `gpu/hip_mma.cuh`, and no lane shuffles that cut or join tiles. One token, or FP32 activations, may use dot products or multiply-adds on plain registers: a WMMA has no FP32 input.
3. **Weights are read once a tile, straight to registers.** Shared memory holds weights only when several waves of the block use the same ones, as in the prompt products, and then with rows spread over the LDS banks.
4. **Sizes measured on RDNA 4.** Rows a block, tile width, unrolling, shared memory and the widths where one kernel hands over to the next come from a measurement on such a card, not from the kernel it replaces.
5. **No scratch memory.** `ScratchSize` is 0 for every variant the engine launches. Add `-Rpass-analysis=kernel-resource-usage` to the compile command to see it, with the registers and the LDS. A local array indexed by lane is enough to cause it.
6. **Guarded products and shuffles.** See [rules for code](#rules-for-code).
7. **Few launches.** An empty launch costs about 2.5 us, and a stage runs in every layer. Steps that only pass rows to each other are one kernel.
8. **It reads at the card's speed.** The weights per second of the microbenchmark, or the reason they cannot get there.

`q8_stream_gfx12_kernel` (`q8_mma.cu`) and `i8p_wide_gfx12_kernel` (`i8p_head.cu`) are the ones to copy for a decode window, and `stq_mxfp8_gemm_gfx12_kernel` (`stq_prompt_mxfp8.cu`) for a prompt.

## Write it down

Two files are part of every change:

- **[CHANGELOG.md](CHANGELOG.md)**: a line under "Unreleased" for anything a user or builder would notice, with the number behind it.
- **[EXPERIMENTS.md](EXPERIMENTS.md)**: anything you tried that did not work, with what you ran, the numbers and the reason. Look there before you start, too.

A pull request that only adds a well-measured failed experiment is a good pull request.

## Rules for code

- **One fast path.** A change that wins replaces the old path. One that does not win is not merged. No tuning flags for users and no alternative kernels picked by hand.
- **Native kernels.** A new or rewritten kernel meets [the definition above](#what-a-native-kernel-is).
- **Guard matrix products and lane shuffles.** They read other lanes. When a result is used only under a condition that differs between lanes, the compiler may move the instruction into that branch: a matrix product then reads garbage from the lanes outside it, and a shuffle reads 0. An empty `asm` on the result keeps it where it is. It happened to int8 products and to the draft tree's search.
- **Decode comes first.** A faster prompt must not slow down generation.
- **Test after every merge.** Code merged from another engine gets the full parity set of every model it touches before it reaches `main`. Skipping that once shipped a broken model.
- **Shared code knows no model.** A model's own code stays in `src/models/<model>`, and a change for one model leaves the others' output and speed alone. See [adding a model](docs/architecture/adding-a-model.md).
- **Platform code stays in the platform layer**, with a Windows and a Linux body. We test Windows; the Linux code is kept, built by CI and untested. See [platforms](docs/platforms.md).
- **No shims, no dead code, no environment variables that change behaviour.** Remove what you replace.
- **Log through `log.hpp`** with the right level: a warning is a degraded path, an error is a failure.
- Comments and docs are short and say why. No private paths, host names or personal settings.

CI checks part of this on every pull request: the source rules, the Python tests, and a build for both RDNA 4 targets. It has no Radeon, so it cannot run a kernel. Green CI does not replace your own run.

## Opening a pull request

1. For anything large, open an issue first, so that two people do not build the same thing.
2. Search open issues and pull requests.
3. Branch from `main`. Keep commits small, each one building, with titles like `area: what it does`.
4. Fill in the template. Write "not applicable" and why where a section does not fit.
5. Work ported from another project names its authors in `Co-Authored-By` lines and respects its license. We take MIT, Apache-2.0, BSD and similar. We cannot take code whose license adds restrictions on who may use it.
6. Expect questions. They are how we review, not a sign that something is wrong.

## Other ways to help

- **Run it on an RX 9070, 9070 XT or R9700** and post the parity tests and a benchmark. We have only an RX 9060 XT.
- **Report a bug** with the engine log, the command and what you expected.
- **RDNA 3 and RDNA 2** need an owner: we have no such card, and their code left the tree. Support returns when someone with the card maintains it, starting from the branch `archive/caldera-base`. See the [roadmap](ROADMAP.md#rdna-3-and-rdna-2-help-wanted).
- **Ask or suggest** in [Discussions](https://github.com/moesuito/wavefire/discussions).

Be decent to each other: [code of conduct](CODE_OF_CONDUCT.md). Security problems go through [SECURITY.md](SECURITY.md), not a public issue.

By contributing you agree that your work is licensed under the project's [MIT license](LICENSE).
