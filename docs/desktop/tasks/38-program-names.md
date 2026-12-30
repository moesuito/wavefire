# 38. Give the server its own program name

Stage 2, Server ready for a UI. Issue [#105](https://github.com/moesuito/wavefire/issues/105). [The plan](../README.md).

**Needs first:** nothing.

## Goal

`wavefire.exe` becomes free for the app. The program that has this name today becomes `wavefire-server.exe`.

## What is there today

- One file plays two parts today: `wavefire.exe serve` starts the Python server, and the server starts the same file again with `--serve` as the engine. Task Manager shows two `wavefire.exe` and one `python.exe`.
- The name is written in `CMakeLists.txt`, `scripts/install.ps1`, `scripts/install.sh`, the `Dockerfile` and about fifteen pages of documentation.
- The server reads the engine's log by its first word, as in `wavefire load:` (`serve/engine/progress.py`). That word is not the program's name and must not change.

## Steps

1. Rename the target and what it builds: `wavefire-server.exe` on Windows, `wavefire-server` on Linux. The other tools keep their names.
2. Update the scripts, the container, the examples, the documentation and the tests.
3. Leave no second copy under the old name: a person who types `wavefire serve` finds the new command in the changelog and in the release notes.
4. Update the installed copy and its launcher together.

## Done when

- [ ] Nothing builds, installs or documents a `wavefire.exe`
- [ ] Both models load and answer through `wavefire-server.exe serve`, and `wavefire-bench` finds the engine by itself
- [ ] The CI, the server's tests and the tools' tests pass
- [ ] The changelog says what to change in a script

## Notes

- The engine gets a name of its own, `wavefire-engine.exe`, when the Python server is packed into a program: task 26. In the end the server lives in `wavefire.exe` and the name `wavefire-server.exe` goes away: task 35.
