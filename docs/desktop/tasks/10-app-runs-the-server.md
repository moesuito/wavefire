# 10. The app and the server are one thing

Stage 3, Desktop app. Issue [#76](https://github.com/moesuito/wavefire/issues/76). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md), [04 Apply a setting by restarting only the engine](04-engine-restart.md), [38 Give the server its own program name](38-program-names.md).

## Goal

Opening the app starts the server, and quitting it ends the server. A person never sees two programs.

## What is there today

- The decision is one program: `wavefire.exe` holds the window, the tray and the server. That is complete when the server is in Rust (task 35).
- Until then the server is Python, so the app runs `wavefire-server.exe` as a hidden child process that lives and dies with it.
- Closing the window is not quitting: the app stays in the tray, and the API goes on (task 16).
- The engine stays a process of its own in both cases. If a kernel or the driver fails, the app and the API stay up and can say what happened, and ending the engine gives back all of its VRAM.

## Steps

1. Keep the app's side of the server behind one small interface, so that the child process can later become a part of the program without touching the screens.
2. Start the child without a console window, and read its log.
3. If the child stops by itself, start it again, with a limit, and show the last error.
4. Tie the processes together with a Windows job object, so that none is left behind when the app is killed.
5. If another server already uses the port, say which program it is and offer another port.
6. Manage a server on another machine too: address and key.
7. On quitting, end running requests in order and write conversations to disk.

## Done when

- [ ] Quitting or killing the app leaves no process and no VRAM in use
- [ ] A crashed engine is back without the person doing anything
- [ ] Opening the app twice never starts two servers
- [ ] The app manages a server on another computer
