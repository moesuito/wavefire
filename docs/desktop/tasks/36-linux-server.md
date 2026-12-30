# 36. The server on Linux, without a screen

Stage 7, Linux. Issue [#102](https://github.com/moesuito/wavefire/issues/102). [The plan](../README.md).

**Needs first:** [08 Every setting in the web UI](08-web-ui-settings.md), [35 One program: the server moves into the app](35-remove-python.md).

## Goal

A Linux machine with an RDNA 4 card and no screen runs the server and is managed from the web UI.

## What is there today

- The Linux code is kept and built by CI, and nobody here has run it. The build with ROCm 7.2 needs a machine to test on.

## Steps

1. Run the parity tests and the benchmark on such a machine.
2. Run it as `wavefire --headless`, built without the parts that need a desktop.
3. Package it for the common distributions, with a service that starts with the system.
4. First set-up from another computer: how the first key is given.
5. Hardware figures from the system files.
6. Measure sleep and parked models, which only Linux has.

## Done when

- [ ] Both models pass their parity tests on Linux
- [ ] A person installs it over SSH and does the rest in the browser
- [ ] `docs/platforms.md` says it is tested, and on which machine

## Notes

- Needs an RDNA 4 card under Linux. Ours runs Windows.
