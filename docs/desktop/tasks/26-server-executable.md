# 26. Ship the Python server as a program

Stage 5, Installer. Issue [#92](https://github.com/moesuito/wavefire/issues/92). [The plan](../README.md).

**Needs first:** [02 Remove the chat from the web UI](02-web-ui-without-chat.md).

## Goal

Nobody has to install Python.

## What is there today

- `wavefire serve` looks for Python 3.12 or newer on the computer and starts `serve.server` with it (`src/program/cli/serve.cpp`).
- This is a bridge until stage 6. It makes the install simple; it does not lower the 428 MB of RAM.

## Steps

1. Compare a private copy of Python inside the program's folder with a packed executable: size, start time, false alarms from antivirus programs.
2. Take the simpler one that passes.
3. Find what holds the 428 MB, and drop what is easy to drop.

## Done when

- [ ] The server starts on a clean Windows 11 without Python
- [ ] Windows Defender does not complain
- [ ] The server's tests pass against the packed version
- [ ] Start time and RAM are written here, beside today's
