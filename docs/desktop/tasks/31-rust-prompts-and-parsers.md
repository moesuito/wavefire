# 31. Rust: prompts, thinking and tool calls

Stage 6, Server in Rust. Issue [#97](https://github.com/moesuito/wavefire/issues/97). [The plan](../README.md).

**Needs first:** [29 Write down what the server does](29-server-contract-tests.md).

## Goal

Turn messages into each model's prompt, and its reply back into text, thinking and tool calls.

## What is there today

- The riskiest piece: an error here shows as a worse model, not as a crash. The reference is `serve/frontend.py` and `serve/models/`.
- The chat templates are Jinja. A pack may bring its own.

## Steps

1. Render the templates with a Rust Jinja that has a sandbox and limits.
2. Port the parsers of both models, the grammars of tool calls and the JSON formats.
3. Port the guard against repeated thinking.
4. Compare with Python on a large set of made-up conversations.

## Done when

- [ ] The prompt is the same byte for byte in every case
- [ ] The reply's events are the same for every way of cutting the stream
- [ ] Fuzzing finds no crash
