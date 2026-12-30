# 17. Portuguese and English

Stage 3, Desktop app. Issue [#83](https://github.com/moesuito/wavefire/issues/83). [The plan](../README.md).

**Needs first:** [02 Remove the chat from the web UI](02-web-ui-without-chat.md), [09 Foundation of the app](09-app-foundation.md).

## Goal

Both screens speak Portuguese and English, from one set of strings.

## What is there today

- The web UI has English, Spanish, Italian, Russian and Chinese in `serve/web/i18n-*.js`, and no Portuguese.

## Steps

1. Move the strings to files that the web UI and the app both read.
2. Write Brazilian Portuguese for everything, the settings' explanations included.
3. Keep the languages that exist. A missing string falls back to English.
4. Follow the system's language, with a choice in the settings.

## Done when

- [ ] No text is written in the code of either screen
- [ ] A test fails when a string is missing in Portuguese or English
- [ ] A native speaker has read the Portuguese in place
