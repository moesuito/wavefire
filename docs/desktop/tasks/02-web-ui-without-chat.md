# 02. Remove the chat from the web UI

Stage 2, Server ready for a UI. Issue [#68](https://github.com/moesuito/wavefire/issues/68). [The plan](../README.md).

**Needs first:** nothing.

## Goal

The web UI keeps the Console and the Requests view and loses the chat, completely.

## What is there today

- The chat is `serve/web/chat.js` with its Markdown reader `marked.js`, the Chat button in `topbar.js`, 43 `chat.*` strings a language, and a search over the manual that only the chat used (`serve/docs_api.py`, `/api/docs/search`, `/api/docs/read`, `/api/salty/config`).
- Reading documents that agents send (`serve/api/documents.py`) is another feature and stays.
- The Share card stays, with both of its looks.

## Steps

1. Delete the files, the routes, the strings and the tests above; check first that no other view uses `marked.js`.
2. Remove the chat's keys from `shell.js`, `monitor.js` and `app.css`.
3. Replace "Support Basalt" in the footer: it names another project and asks for money for it.
4. Update `docs/running.md`.

## Done when

- [ ] No file, route, string or style of the chat is left
- [ ] `/v1/chat/completions` and every other API answer as before
- [ ] A PDF sent by an agent is still read
- [ ] The web UI tests pass, and the page opens without console errors
