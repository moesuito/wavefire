# 29. Write down what the server does

Stage 6, Server in Rust. Issue [#95](https://github.com/moesuito/wavefire/issues/95). [The plan](../README.md).

**Needs first:** [02 Remove the chat from the web UI](02-web-ui-without-chat.md).

## Goal

A set of recorded requests and answers that any server must reproduce, so that the Rust one can be compared with the Python one.

## What is there today

- The Python server is about 22,000 lines with 34,000 lines of tests. Most of its value is in small rules learned from real clients.

## Steps

1. Record requests with made-up content, never a real conversation, and the engine's lines for them.
2. Cover OpenAI Chat, Responses and Completions, Anthropic Messages, the control routes, the state stream, errors and cut connections.
3. Cover OpenCode, Pi, Claude Code and the official OpenAI and Anthropic libraries.
4. Write a runner that plays them against any address and compares the answers, streams included.
5. Use the mock engine, so that it runs in CI without a card.

## Done when

- [ ] The Python server passes all of it
- [ ] Breaking a rule on purpose makes a test fail
- [ ] It runs in CI in under five minutes
