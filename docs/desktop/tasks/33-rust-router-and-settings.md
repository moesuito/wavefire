# 33. Rust: models, settings and state

Stage 6, Server in Rust. Issue [#99](https://github.com/moesuito/wavefire/issues/99). [The plan](../README.md).

**Needs first:** [32 Rust: the OpenAI and Anthropic APIs](32-rust-http-api.md).

## Goal

What manages the models and feeds both screens.

## What is there today

- The reference is `serve/router.py`, the settings of stage 2, `serve/monitor.py`, `serve/util/telemetry.py` and the downloads of task 23.

## Steps

1. The queue, the change of model, idle unload and restart of the engine.
2. Settings, estimates and downloads.
3. The state stream, the logs, the requests monitor, the hardware figures and `/metrics`.

## Done when

- [ ] It passes task 29 for these routes
- [ ] Both screens work against it unchanged
- [ ] The two-model session of 29 December (load, change, idle, unload, a conversation kept across them) gives the same results
