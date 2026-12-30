# 35. One program: the server moves into the app

Stage 6, Server in Rust. Issue [#101](https://github.com/moesuito/wavefire/issues/101). [The plan](../README.md).

**Needs first:** [10 The app and the server are one thing](10-app-runs-the-server.md), [33 Rust: models, settings and state](33-rust-router-and-settings.md), [34 Rust: pictures, documents and the optional APIs](34-rust-media.md), [28 Releases and updates](28-updates-and-releases.md).

## Goal

The Rust server takes the place of the Python one inside `wavefire.exe`, and Python leaves.

## What is there today

- From here there are two programs: `wavefire.exe`, with the window, the tray and the server, and `wavefire-engine.exe`.
- A window that fails now takes the API with it, so the drawing must not be able to stop the server for long: they run on different threads and share no locks.

## Steps

1. Run both servers for a while: Rust by default, Python by choice.
2. Replace the child process of task 10 with the server inside the program.
3. Add `wavefire --headless`: the server and the web UI, with no window, no tray and no need of a screen.
4. Compare RAM, start time and speed with the Python server.
5. Remove `serve/`, `wavefire-server.exe` and the CI steps of both.
6. Update the documentation and the installer.

## Done when

- [ ] All of task 29 passes, and a week of the maintainer's real use brings no regression
- [ ] Task Manager shows `wavefire.exe`, and `wavefire-engine.exe` only while a model is loaded
- [ ] `wavefire --headless` does everything through the web UI
- [ ] A window kept busy on purpose does not delay a reply
- [ ] RAM and start time are written here beside Python's
- [ ] Tokens per second are the same or better
- [ ] No Python is needed to run Wavefire. The converters and test tools may keep it
