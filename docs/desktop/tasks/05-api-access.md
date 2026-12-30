# 05. API address and key from the UI

Stage 2, Server ready for a UI. Issue [#71](https://github.com/moesuito/wavefire/issues/71). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

A person sees the address and the key to paste into a client, and chooses the kind of key.

## What is there today

- The key is a start flag today (`--api-key`, `--api-key-file`) and is refused in the settings file. The web UI already has a locked screen that asks for it (`serve/web/lock.js`).

## Steps

1. Three choices: a key the server generates, a key the person types, or no key.
2. Show the addresses for OpenAI and Anthropic clients, the model names, and buttons to copy each.
3. Show the key hidden, with buttons to reveal, copy and replace it.
4. Give ready snippets for common clients, such as OpenCode, Pi and Claude Code.
5. Keep the key out of the settings file, the process list and the logs. On Windows protect it with the user's account (DPAPI).
6. Replacing a key takes effect at once, without restarting the engine.

## Done when

- [ ] Each choice works from the API without a restart
- [ ] The old key stops working the moment it is replaced
- [ ] The key is in no log, no command line and no plain settings file
- [ ] A copied snippet works in a client as it is
