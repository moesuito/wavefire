# 35. Switch over and remove Python

Stage 6, Server in Rust. Issue [#101](https://github.com/moesuito/wavefire/issues/101). [The plan](../README.md).

**Needs first:** [33 Rust: models, settings and state](33-rust-router-and-settings.md), [34 Rust: pictures, documents and the optional APIs](34-rust-media.md), [28 Releases and updates](28-updates-and-releases.md).

## Goal

The Rust server takes the place of the Python one, under the same name, `wavefire-server.exe`.

## Steps

1. Run both for a while: Rust by default, Python by choice.
2. Keep it a program of its own: a child of the app on a desktop, alone on a machine without a screen.
3. Compare RAM, start time and speed with the Python server.
4. Remove `serve/`, its packed version and its CI steps.
5. Update the documentation and the installer.

## Done when

- [ ] All of task 29 passes, and a week of the maintainer's real use brings no regression
- [ ] RAM and start time are written here beside Python's
- [ ] Tokens per second are the same or better
- [ ] No Python is needed to run Wavefire. The converters and test tools may keep it
