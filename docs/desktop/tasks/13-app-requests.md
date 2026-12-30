# 13. The Requests view

Stage 3, Desktop app. Issue [#79](https://github.com/moesuito/wavefire/issues/79). [The plan](../README.md).

**Needs first:** [09 Foundation of the app](09-app-foundation.md).

## Goal

The full view of each request, with its prompt, reply, tools and raw data.

## What is there today

- The reference is `serve/web/monitor.js`.
- It shows the text of conversations. It is kept in the server's memory and is lost when the server stops, as today.

## Steps

1. The list with search and filters.
2. The page of a request with its tabs, live while it runs.
3. Copy, clear all, and the keys `j`, `k`, `1` to `4` and `c`.
4. Very long prompts open at once: draw only what is visible. Task 01 says how, since this is the hardest screen for Slint.

## Done when

- [ ] Everything the web view shows is there
- [ ] A request of 400K tokens opens without freezing the window
- [ ] Nothing of a conversation is written to disk by the app
