# 08. Every setting in the web UI

Stage 2, Server ready for a UI. Issue [#74](https://github.com/moesuito/wavefire/issues/74). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md), [04 Apply a setting by restarting only the engine](04-engine-restart.md), [05 API address and key from the UI](05-api-access.md), [06 Choose who can reach the server](06-network-access.md), [07 Switches for the audio and Kobold APIs](07-optional-apis.md).

## Goal

The web UI can do all that the app will do, so a machine without a screen is managed from a browser.

## What is there today

- The web UI is on by default. Closed, it costs nothing: it is about 1 MB of files, drawn on the visitor's machine.
- Today it can load, unload and choose a model, and nothing else.

## Steps

1. Add a Settings view drawn from the schema of task 03: API, network, models, memory, vision, thinking and sampling, conversations, optional APIs.
2. Basic options first, advanced ones folded, and a search.
3. Mark what differs from automatic, and what a change will cost, before it is applied.
4. One model's settings and the settings for all are separate.
5. Keep the look of the Console.

## Done when

- [ ] Every option in the schema can be changed from the page
- [ ] The page works with a keyboard and at phone width
- [ ] A change made in one window shows in the others
- [ ] A server with no screen can be set up from another computer from start to finish
