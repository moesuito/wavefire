# 07. Switches for the audio and Kobold APIs

Stage 2, Server ready for a UI. Issue [#73](https://github.com/moesuito/wavefire/issues/73). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

The audio and KoboldCpp APIs stay in the project, off by default, each with a switch.

## What is there today

- `/v1/audio/*` needs a speech model, and neither of our two models speaks. It stays ready for one that does.
- The KoboldCpp routes (`/api/v1/generate`, `/api/extra/*`) serve writing and role-play programs. Someone may use them.
- The OpenAI, Anthropic, document and image inputs are always on.

## Steps

1. Add the two switches to the settings.
2. A route that is off answers 404 with a sentence that names the switch.
3. Do not load the code of an API that is off.

## Done when

- [ ] Both are off after a fresh install
- [ ] Each works after its switch is turned on, without restarting the engine
- [ ] The tests of both APIs still run
