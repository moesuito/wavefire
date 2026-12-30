# 01. Prototype of the Console in GPUI

Stage 1, Prototype. Issue [#67](https://github.com/moesuito/wavefire/issues/67). [The plan](../README.md).

**Needs first:** nothing.

## Goal

Find out whether GPUI can redraw our Console as it is, and what it costs in RAM, VRAM and GPU time, before anything else is built on it.

## What is there today

- The page today is HTML, SVG and one canvas. It uses no blur and no blend modes: squares, polylines, bars, tables, rounded corners and two small animations.
- Measured on 29 December 2026 with no model loaded: the Python server holds 428 MB of RAM, and Edge's GPU process 282 MB of VRAM, shared by all its tabs.
- Two GPUI limits are known on Windows: a new `Application` a window session leaks memory ([gpui 515](https://github.com/zed-industries/gpui/issues/515)), and variable fonts draw only their named weights ([gpui 420](https://github.com/zed-industries/gpui/issues/420)). Our Geist files are variable.

## Steps

1. Create a throwaway Rust program with `gpui` and `gpui_platform`, both pinned to one release.
2. Draw the Console: top bar, decode and prefill charts, the expert map of 576 cells with its heat, the idle animation with the flame, the four meters and the Requests tab.
3. Feed it from a running server: `GET /api/state/stream`.
4. Close and reopen the window 50 times with one `Application` kept alive, and with a tray icon from a separate crate.
5. Measure RAM, VRAM and GPU use with the window open and idle, open during a reply, minimised, and closed. Measure the same page in Edge for comparison.
6. Measure the engine's speed with the window open and closed: `wavefire-bench -t conv,code`, both models.

## Done when

- [ ] A screenshot of the prototype beside the web page, in dark and light, at 100% and 150% scaling
- [ ] A table with the measurements above, for the app and for Edge
- [ ] Targets met, or changed here with a reason: under 150 MB of RAM and 100 MB of VRAM with the window open; under 50 MB of RAM and no VRAM with it closed; no measurable loss in tokens/s
- [ ] Closing and reopening the window does not grow memory
- [ ] A written decision: GPUI, or the next candidate (Slint, then Qt)

## Notes

- The targets are goals, not measurements.
- The code is thrown away. Task 09 starts clean with what was learned.
