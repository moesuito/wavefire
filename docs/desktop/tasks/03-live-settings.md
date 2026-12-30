# 03. Settings that live in the server, not in start flags

Stage 2, Server ready for a UI. Issue [#69](https://github.com/moesuito/wavefire/issues/69). [The plan](../README.md).

**Needs first:** nothing.

## Goal

Every option a person can set today with a flag or in `wavefire.json` can be read and changed while the server runs, through one API that the app and the web UI share.

## What is there today

- Today an option is decided once, at the start. `docs/configuration/index.md` lists 116 of them: about 60 are the engine's, 25 the server's and the rest a model entry's.
- Some of the listed options belong to models that were removed ("Flash-Next only"). The engine names the flags it accepts with `--list-flags`.
- `serve/config.py` already checks a file and says what is wrong with it. That code is the base.

## Steps

1. Write one schema of the options: name, type, limits, default, unit, group, a plain explanation, which model it applies to, whether it is basic or advanced, and what a change costs.
2. Three costs: **at once** (sampling defaults, thinking limits, idle time, keys, prices), **engine restart** (context, KV format, vision, drafting, VRAM and RAM reserve, n-gram table in RAM), **listener restart** (address and port).
3. Add `GET /api/settings`, `GET /api/settings/schema` and `PATCH /api/settings`. A change is checked whole before any of it is saved, and the answer says what it will cost.
4. Keep a value's origin: automatic, set by the person, or fixed by the command line. "Back to automatic" clears one value.
5. Save to one file with an atomic write and a copy of the last good one.
6. Changing settings from another machine needs the API key. Without a key it is refused, as the control routes do today.

## Done when

- [ ] Every option the engine and the server accept is in the schema, checked by a test against `--list-flags`
- [ ] Removed options are gone from the schema and from the documentation
- [ ] A wrong value is refused with the reason, and nothing is saved
- [ ] The file written by the API starts the server on the command line too
- [ ] A crash in the middle of a save leaves a file that opens

## Notes

- The command line keeps working and wins over the file, as today.
