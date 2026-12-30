# 28. Releases and updates

Stage 5, Installer. Issue [#94](https://github.com/moesuito/wavefire/issues/94). [The plan](../README.md).

**Needs first:** [27 Windows installer](27-windows-installer.md).

## Goal

A release is built the same way each time, and the app can bring itself up to date.

## What is there today

- The CI builds on Linux only, and the roadmap already asks for a Windows build.
- Without a code signing certificate Windows shows a warning on the installer. A certificate costs money every year, so it is the maintainer's decision.

## Steps

1. Build the engine, the server and the app for Windows in CI.
2. Publish the installer with its hash and the notes from the changelog.
3. Tell the person about a new version, download it when asked, and install it when nothing runs.
4. Go back to the version before if the new one does not start.
5. Send nothing about the person. Checking for a version is a plain download that can be turned off.

## Done when

- [ ] An update from one version to the next keeps settings, models and conversations
- [ ] A broken update goes back by itself
- [ ] A person on a tag can build the same files

## Notes

- No release is published without the maintainer's approval.
