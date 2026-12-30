# 16. Tray, start with Windows, one window

Stage 3, Desktop app. Issue [#82](https://github.com/moesuito/wavefire/issues/82). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md), [10 The app and the server are one thing](10-app-runs-the-server.md).

## Goal

Wavefire stays in the background and out of the way.

## What is there today

- Closing the window must free its RAM and VRAM: that is the reason to leave the browser. Slint has a tray icon of its own, `SystemTrayIcon`.
- Quitting is only in the tray menu, and it ends the server and the engine too.

## Steps

1. Closing the window keeps the app in the tray and the server running. Quit, in the tray menu, ends both.
2. The tray shows the state and offers: open, load or unload a model, copy the API address, open the web UI, quit.
3. Start with Windows, off by default and hidden when on.
4. A second start shows the window that is already open.
5. Notices for what needs the person: a model that failed to load, a download that ended.

## Done when

- [ ] With the window closed, no VRAM is held by the app and the RAM is within the target of task 01
- [ ] Requests are answered with the window closed
- [ ] The icon is back after Explorer restarts
- [ ] Starting with Windows works after a restart of the machine
