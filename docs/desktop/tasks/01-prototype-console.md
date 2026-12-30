# 01. Prototype of the Console in Slint

Stage 1, Prototype. Issue [#67](https://github.com/moesuito/wavefire/issues/67). [The plan](../README.md).

**Needs first:** nothing.

## Goal

Find out whether Slint can redraw our Console as it is, and what it costs in RAM, VRAM and GPU time, before anything else is built on it.

## What is there today

- The page today is HTML, SVG and one canvas. It uses no blur and no blend modes: squares, polylines, bars, tables, rounded corners and two small animations.
- Measured on 29 December 2026 with no model loaded: the Python server holds 428 MB of RAM, and Edge's GPU process 282 MB of VRAM, shared by all its tabs.
- Slint draws in several ways: Skia (Direct3D), FemtoVG (OpenGL or Direct3D) and the processor alone. The last one uses no VRAM, but its text is limited to western scripts, and the Requests view shows text in any language.
- The two places where Slint may fall short are the expert map with its moving heat, and very long text.

## Steps

1. Create a throwaway Rust program with one pinned release of Slint.
2. Draw the Console: top bar, decode and prefill charts, the expert map of 576 cells with its heat, the idle animation with the flame, the four meters and the Requests tab.
3. Draw one request of 400K tokens in the Requests view: open it, scroll it, select and copy a part, with Portuguese, Chinese and code in it.
4. Feed it from a running server: `GET /api/state/stream`.
5. Close and reopen the window 50 times with the program alive in the tray.
6. Measure RAM, VRAM and GPU use with the window open and idle, open during a reply, minimised, and closed, with each way of drawing. Measure the same page in Edge for comparison.
7. Measure the engine's speed with the window open and closed: `wavefire-bench -t conv,code`, both models.

## Done when

- [ ] A screenshot of the prototype beside the web page, in dark and light, at 100% and 150% scaling
- [ ] A table with the measurements above, for each way of drawing and for Edge
- [ ] Targets met, or changed here with a reason: under 150 MB of RAM and 100 MB of VRAM with the window open; under 50 MB of RAM and no VRAM with it closed; no measurable loss in tokens/s
- [ ] The long request scrolls without a stutter
- [ ] Closing and reopening the window does not grow memory
- [ ] A written decision: Slint and its way of drawing, or GPUI with the same tests

## Notes

- The targets are goals, not measurements. The program's 50 MB are the app's alone, without the server.
- The code is thrown away. Task 09 starts clean with what was learned.
