# 26. Ship the Python server as a program

Stage 5, Installer. Issue [#92](https://github.com/moesuito/wavefire/issues/92). [The plan](../README.md).

**Needs first:** [02 Remove the chat from the web UI](02-web-ui-without-chat.md), [38 Give the server its own program name](38-program-names.md).

## Goal

Nobody has to install Python.

## What is there today

- `wavefire serve` looks for Python 3.12 or newer on the computer and starts `serve.server` with it (`src/program/cli/serve.cpp`).
- This is a bridge until stage 6, when the server moves into `wavefire.exe` and `wavefire-server.exe` goes away. It makes the install simple; it does not lower the 428 MB of RAM.

## Steps

1. The packed server is `wavefire-server.exe`, and the engine becomes `wavefire-engine.exe`. Until here one file was both.
2. Compare a private copy of Python inside the program's folder with a packed executable: size, start time, false alarms from antivirus programs.
3. Take the simpler one that passes.
4. Find what holds the 428 MB, and drop what is easy to drop.

## Done when

- [ ] The server starts on a clean Windows 11 without Python
- [ ] Windows Defender does not complain
- [ ] The server's tests pass against the packed version
- [ ] Task Manager shows three names, each once: `wavefire.exe`, `wavefire-server.exe`, `wavefire-engine.exe`
- [ ] Start time and RAM are written here, beside today's
