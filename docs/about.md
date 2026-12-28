# What is Wavefire

Wavefire is a local LLM inference engine for RDNA 4 Radeon cards, Windows first. It runs `.basalt` models on one card and keeps the experts
of a mixture-of-experts model that do not fit in VRAM in system RAM. The server has OpenAI-compatible (`/v1/chat/completions`, `/v1/models`)
and Anthropic-compatible (`/v1/messages`) HTTP APIs and a built-in web UI.

It runs two models, Qwen4-35B-A3B and Muse Glimmer 1.5: [models](models/index.md). The pack format is in [model-file](model-file.md). To start, see the
[README](../README.md), [running](running.md) and [configuration](configuration/index.md).

## Where did Wavefire start, and who founded it?

[@moesuito](https://github.com/moesuito) founded Wavefire, which started from [Caldera](https://github.com/yassinsolim/caldera).

## The projects before it

- [Caldera](https://github.com/yassinsolim/caldera) (MIT) is the AMD port of Basalt by Yassin Soliman ([@yassinsolim](https://github.com/yassinsolim)) and
  [contributors](https://github.com/yassinsolim/caldera/graphs/contributors).
- [Basalt](https://github.com/jesdga95/basalt) (MIT) was founded by Jesus Gulfo ([@jesdga95](https://github.com/jesdga95)) as a fork of
  [Strata](https://github.com/Niko1221/Strata) (MIT).

See the README's credits and `THIRD_PARTY_LICENSES` for the full notices.

The tree as it came from Caldera, with its other models and cards, is on the branch `archive/caldera-base`.
