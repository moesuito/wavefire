# 11. The Console view

Stage 3, Desktop app. Issue [#77](https://github.com/moesuito/wavefire/issues/77). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md).

## Goal

The main screen of the web UI, drawn natively and equal to it.

## What is there today

- `serve/web/app.js` and `app.css` are the reference: the charts, the heat scale, the expert map with its lookups, the idle animation and the four meters.

## Steps

1. Decode and prefill with their 60-second charts and the hover values.
2. The expert map: tiers, heat, sparks and the key; and the weight map of a dense model.
3. The start screen with no model, and the progress of a load.
4. The meters: drafting, context, VRAM and RAM.
5. Draw only when something changed, and nothing at all while the window is hidden.

## Done when

- [ ] Side by side with the web UI, the same moment shows the same figures and the same look
- [ ] A model loads with the window still answering at full speed
- [ ] Idle, the window uses no measurable GPU time
- [ ] The numbers of task 01 still hold
