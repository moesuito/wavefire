# 34. Rust: pictures, documents and the optional APIs

Stage 6, Server in Rust. Issue [#100](https://github.com/moesuito/wavefire/issues/100). [The plan](../README.md).

**Needs first:** [32 Rust: the OpenAI and Anthropic APIs](32-rust-http-api.md).

## Goal

The inputs that are not plain text.

## What is there today

- The reference is `serve/engine/image_source.py`, `serve/engine/vision.py`, `serve/api/documents.py`, `audio.py` and the Kobold routes.

## Steps

1. Pictures from data, addresses and files, under the same access rules.
2. PDF, Office and text files, with limits on size and pages.
3. The audio and Kobold APIs behind their switches.
4. Read files in a way that a hostile one cannot take the server down.

## Done when

- [ ] It passes task 29 for these routes
- [ ] A set of PDFs gives the same text as today, or better, compared page by page
- [ ] Damaged and hostile files are refused without a crash
