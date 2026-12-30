# 15. Settings in the app

Stage 3, Desktop app. Issue [#81](https://github.com/moesuito/wavefire/issues/81). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md), [04 Apply a setting by restarting only the engine](04-engine-restart.md), [05 API address and key from the UI](05-api-access.md), [06 Choose who can reach the server](06-network-access.md), [09 Foundation of the app](09-app-foundation.md), [10 The app starts and watches the server](10-app-runs-the-server.md).

## Goal

The same settings as the web UI, from the same schema.

## What is there today

- No option is written twice. Both screens draw what `/api/settings/schema` says, so a new option appears in both.

## Steps

1. Draw each kind of option: switch, number with limits, list, path with a folder picker, key.
2. API and network first: address, key and copy buttons on one screen.
3. Show the cost of a change before it is applied, and the memory it needs once task 19 is done.
4. App-only options in their own group: start with Windows, close to the tray, theme, language.

## Done when

- [ ] Every option of the schema can be changed in the app
- [ ] A change made in the app shows in the web UI at once, and the other way round
- [ ] Turning vision on works from here, on a loaded model
