# 10. The app starts and watches the server

Stage 3, Desktop app. Issue [#76](https://github.com/moesuito/wavefire/issues/76). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md), [04 Apply a setting by restarting only the engine](04-engine-restart.md), [38 Give the server its own program name](38-program-names.md).

## Goal

Opening the app is enough. It starts `wavefire-server.exe` as its own child process, watches it, and ends it when the app quits.

## What is there today

- On a desktop the server lives as long as the app: `wavefire.exe` owns it. Closing the window is not quitting: the app stays in the tray and the server goes on (task 16).
- A machine without a screen runs `wavefire-server` alone, with no app. The server must never need the app.
- The engine stays a process of its own, under the server. If a kernel or the driver fails, the app and the API stay up and can say what happened.

## Steps

1. Start the server hidden, without a console window, and read its log.
2. If one is already running that the app did not start, ask: use it, or leave. The app never ends a server that it did not start.
3. Start again after a crash, with a limit, and show the last error.
4. Tie the three processes together with a Windows job object, so that none is left behind when the app is killed.
5. Manage a server on another machine too: address and key.
6. On quitting, end running requests in order and write conversations to disk.

## Done when

- [ ] Killing the engine, the server or the app leaves no process and no VRAM in use
- [ ] A crashed engine is back without the person doing anything
- [ ] Two copies of the app never start two servers
- [ ] The app manages a server on another computer
