# 30. Rust: talk to the engine

Stage 6, Server in Rust. Issue [#96](https://github.com/moesuito/wavefire/issues/96). [The plan](../README.md).

**Needs first:** [29 Write down what the server does](29-server-contract-tests.md).

## Goal

A Rust crate that starts the engine, speaks its protocol and watches over it.

## What is there today

- The engine takes commands and answers in lines of text (`GEN`, `GENT`, `GENI`, `ENC`, `READY`, `INFO`...). The reference is `serve/engine/process.py` and `src/program/serve/protocol.cpp`.
- The engine can turn text into tokens itself (`GENT`), so Rust may not need a tokenizer.

## Steps

1. Start, stop, sleep and restart, with the limits and the watchdogs of today.
2. Requests, streaming, stopping, slots and the prompt cache.
3. The engine's log and its figures.

## Done when

- [ ] It passes the recorded engine sessions of task 29
- [ ] A killed engine, a stuck one and one that will not start are each handled as today
- [ ] It is used by a small program that writes a reply with both models
