# AGENTS.md

Wavefire is a local inference engine for RDNA 4 Radeon cards, Windows first, started from Caldera, the AMD port of Basalt. A model
runs on one card, with system RAM holding what a mixture-of-experts model does not fit. The C++/HIP engine is in `src/` and
`include/` (many files keep their CUDA names and spelling and compile as HIP), each model's own code under
`src/models/<model>`, and the Python server with an OpenAI- and Anthropic-compatible API is in `serve/`. What is being replaced,
and in which order: [ROADMAP.md](ROADMAP.md).

## Rules

[CONTRIBUTING.md](CONTRIBUTING.md) is the project's rulebook and applies to agents in full: scope, platform and model layering, one fast path, what every change must include, benchmark hygiene, commits and docs. The rules below are only for agents.

- **Design the end state first.** Before writing code, design the architecture properly and read similar code. If a model already implements the feature, reuse that logic or make it shared. Do not propose features or improvements before testing them and checking the architecture.
- **Flag odd numbers.** Sanity-check every result before reporting it (size against speed, run-to-run spread, earlier numbers) and report anything odd with its suspected cause.
- **Read before answering.** Check the code, docs and existing results before stating a fact about Wavefire.
- **Prevent duplicate PRs and require evidence.** Before proposing or opening a PR, check open issues and PRs for the same work. Don’t claim ABBA or KLD validation is complete unless the underlying run evidence is available, verifiable, and tied to the candidate and baseline revisions.
- **No amends, no force-pushes.** Always make new commits.
- **PR merges.** Use rebase and merge so commit messages keep their titles (prefer rebase and merge for larger commits; squash is fine for smaller commits).
- **Don't push or publish anywhere** (GitHub, HF, any remote) without the user's approval.
- **Don't write tools nobody asked for.**
