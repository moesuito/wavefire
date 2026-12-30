# 04. Apply a setting by restarting only the engine

Stage 2, Server ready for a UI. Issue [#70](https://github.com/moesuito/wavefire/issues/70). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

A change that the engine reads at its start is applied without closing the server: requests wait, the engine starts again with the new options, and the pages stay connected.

## What is there today

- The router can already unload and load a model (`serve/router.py`), but always with the options read when the server started.
- Vision is the example to get right: `--vision` is an engine start flag, so turning pictures on means a new engine process.

## Steps

1. Build the engine's command from the live settings at each load.
2. Add "apply now" and "apply at the next load". Applying waits for running requests or stops them, as the person chooses.
3. Keep the conversations: write them to disk before the restart when the disk cache is on, and say so when it is off.
4. If the engine refuses the new options, go back to the last ones that worked and show the reason.
5. Show the phases in the state stream: waiting, stopping, loading with a percentage, ready, failed.

## Done when

- [ ] Vision, context, KV format and reserve change from the API with the server up, on both models
- [ ] A request sent during the change waits and is answered
- [ ] A refused option brings the old engine back and says why
- [ ] A 12K-token conversation continues after the change without being read again, with the disk cache on
- [ ] No page loses its connection
