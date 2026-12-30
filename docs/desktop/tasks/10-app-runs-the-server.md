# 10. The app starts and watches the server

Stage 3, Desktop app. Issue [#76](https://github.com/moesuito/wavefire/issues/76). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md), [04 Apply a setting by restarting only the engine](04-engine-restart.md).

## Goal

Opening the app is enough: it starts the server, or joins the one already running, and recovers from a crash.

## What is there today

- The engine stays a process of its own. If a kernel or the driver fails, the app and the API stay up and can say what happened.

## Steps

1. Find a server that is already running and join it.
2. Start one hidden, without a console window, and read its log.
3. Start again after a crash, with a limit, and show the last error.
4. Tie the processes together, so that none is left behind when the app is killed.
5. Manage a server on another machine too: address and key.
6. On quitting, end running requests in order and write conversations to disk.

## Done when

- [ ] Killing the engine, the server or the app leaves no process and no VRAM in use
- [ ] A crashed engine is back without the person doing anything
- [ ] Two copies of the app never start two servers
- [ ] The app manages a server on another computer
