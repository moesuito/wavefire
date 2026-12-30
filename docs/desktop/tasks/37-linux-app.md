# 37. The app on Linux

Stage 7, Linux. Issue [#103](https://github.com/moesuito/wavefire/issues/103). [The plan](../README.md).

**Needs first:** [16 Tray, start with Windows, one window](16-app-background.md), [36 The server on Linux, without a screen](36-linux-server.md).

## Goal

The same app on Linux desktops.

## What is there today

- Slint runs on Linux under Wayland and X11, and its tray icon works where the desktop has a tray.

## Steps

1. Build and test under Wayland and X11.
2. The tray on the common desktops, and what to do where there is none.
3. Package it as one or two common formats.

## Done when

- [ ] The checks of tasks 11 to 16 pass on one Wayland and one X11 desktop
- [ ] The cost with the window closed is measured, and written here
