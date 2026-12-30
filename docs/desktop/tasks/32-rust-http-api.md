# 32. Rust: the OpenAI and Anthropic APIs

Stage 6, Server in Rust. Issue [#98](https://github.com/moesuito/wavefire/issues/98). [The plan](../README.md).

**Needs first:** [30 Rust: talk to the engine](30-rust-engine-client.md), [31 Rust: prompts, thinking and tool calls](31-rust-prompts-and-parsers.md).

## Goal

The HTTP server with the APIs that agents use.

## Steps

1. OpenAI Chat, Responses and Completions, Anthropic Messages, models, tokens and health.
2. Streaming, keep-alives, and a client that leaves.
3. Keys, the `Host` check, cross-origin rules and body limits, as `serve/security.py`.
4. Serve the web UI.

## Done when

- [ ] It passes task 29 for these routes
- [ ] OpenCode, Pi and Claude Code do a real task with tools through it
- [ ] 200 open connections do not raise its RAM past a set limit
