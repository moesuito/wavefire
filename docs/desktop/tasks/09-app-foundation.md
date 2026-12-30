# 09. Foundation of the app

Stage 3, Desktop app. Issue [#75](https://github.com/moesuito/wavefire/issues/75). [The plan](../README.md).

**Needs first:** [01 Prototype of the Console in Slint](01-prototype-console.md), [38 Give the server its own program name](38-program-names.md).

## Goal

A Rust workspace that builds `wavefire.exe`, with a window, our look, and a connection to the server, built by CI.

## What is there today

- Starts clean after the prototype's decision (task 01).

## Steps

1. Create `app/` with separate crates: the server's client, the state, the drawing and the program.
2. Bring over the design: colours, sizes, both themes, Geist and Geist Mono in fixed weights, the icons.
3. Write the client for `/api/state/stream`, the logs and the requests, with reconnection.
4. Keep all network and file work off the drawing thread.
5. Pin Slint and check licences and advisories in CI. Slint's royalty-free licence asks for a visible credit: put its `AboutSlint` in the About screen.
6. Add picture tests of the components.

## Done when

- [ ] The window opens in both themes and follows Windows' choice
- [ ] It reconnects by itself after the server restarts
- [ ] A slow or stopped server never freezes the window, checked by a test
- [ ] CI builds it for Windows on every pull request
- [ ] `docs/building.md` says how to build it
