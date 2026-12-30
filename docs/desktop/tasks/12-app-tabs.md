# 12. The Requests, Stats, Slots, Hardware and Logs tabs

Stage 3, Desktop app. Issue [#78](https://github.com/moesuito/wavefire/issues/78). [The plan](../README.md).

**Needs first:** [11 The Console view](11-app-console.md).

## Goal

The five tabs under the Console.

## What is there today

- The hardware figures come from the server (ADLX on Windows), so the app reads no sensor itself.

## Steps

1. Requests: the queue and the recent ones, with their timings and cache hits.
2. Stats: tokens, records, the conversation cache and the prices.
3. Slots, Hardware with its charts, and Logs with levels, search, copy and "jump to latest".
4. Lists that draw only the visible rows.
5. The keyboard shortcuts of the web UI.

## Done when

- [ ] Each tab shows what the web UI shows
- [ ] 100,000 log lines scroll without a stutter and without growing the memory past a set limit
