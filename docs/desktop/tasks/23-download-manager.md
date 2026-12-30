# 23. Download, check and store models

Stage 4, Models. Issue [#89](https://github.com/moesuito/wavefire/issues/89). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

Downloads that survive a closed app and a dropped connection, into a folder the person chooses.

## Steps

1. Choose the folder at the first start and in the settings, with the free space of each disk.
2. Check the space before starting, with room for the disk cache of conversations.
3. Several connections, pause, resume and a speed limit. Go on after a restart.
4. Check the hash of each section, and only then offer the model.
5. Add a file that is already on the computer without copying it.
6. Delete a model, and move the folder.
7. The server does the work, so the web UI can start a download on a machine without a screen.

## Done when

- [ ] A download cut in the middle ends with the right hash after a restart of the computer
- [ ] A full disk stops with a clear message and leaves nothing broken
- [ ] A damaged file is found and only its bad part is fetched again
- [ ] Replies do not slow down by more than 3% during a download
