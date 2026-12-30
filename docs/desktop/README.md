# Wavefire for the desktop: the plan

Wavefire becomes a program that a person downloads, installs and uses, with no Python, no SDK and no command line. The engine does not change. What changes is all that stands above it.

Written on 29 December 2026. Nothing here is built yet.

## What it will be

- **A Windows app**, written in Rust and drawn by the graphics card, with the look of today's Console. It lives in the tray, can start with Windows, and gives its memory back when the window closes.
- **The API** that agents use, as today: OpenAI and Anthropic, for any client.
- **The web UI**, always on by default, with everything the app has. A machine without a screen is managed from it.
- **Models** found, judged, downloaded and set up from the screen, with the settings chosen for the machine and open to change by hand.
- **RDNA 4 only.** On another card it says so and stops.

## How it fits together

| Part | Program at the end | What it does | Today | At the end |
| --- | --- | --- | --- | --- |
| App | `wavefire.exe` | A screen for the server, the tray | Does not exist | Rust with GPUI |
| Server | `wavefire-server.exe` | API, models, settings, downloads, hardware figures | Python, about 22,000 lines, started by `wavefire.exe` | Rust |
| Engine | `wavefire-engine.exe` | Runs the model | C++ and HIP, also `wavefire.exe` | The same |
| Web UI | files of the server | A screen for the server | HTML and JavaScript | The same, without the chat and with the settings |

Each is the parent of the next: the app starts the server, and the server starts the engine. On a desktop the server runs while the app is open, and the tray counts as open. On a machine without a screen the server runs alone.

Three rules follow from this:

1. **Both screens are thin.** What a screen can do is an action of the server's API. Neither has rules of its own, so the two cannot disagree.
2. **The engine stays apart.** It can fail or restart, and the app and the API stay up. The server never needs the app.
3. **The screen never waits.** Loading, downloading and network work happen away from the drawing.

## The largest change underneath

Today almost everything is decided by flags at the start: context, vision, drafting, memory, the API key, the network. A program with settings needs a server that keeps them, checks them, says what a change costs, and restarts only the engine when it must. That is [task 03](tasks/03-live-settings.md) and [task 04](tasks/04-engine-restart.md), and most of the plan rests on them.

## Decisions

| Question | Decision | Why |
| --- | --- | --- |
| Language | Rust | Light, native, no runtime to install |
| Interface | GPUI, confirmed or not by the prototype | Pure Rust, drawn with Direct3D 11, runs on Windows and Linux, Apache-2.0, in use by Zed. It is not at 1.0 yet, so its version is pinned |
| Looked at and left | Slint, Qt, Rune | Slint is steadier but has fewer ready parts for a screen like ours. Qt mixes two languages and makes a bigger install. Rune, OpenCode's framework, began in October 2026 and is a pre-release |
| Order | The app first, over the Python server; then Rust, piece by piece | It is useful much sooner, and the old server is there to compare with |
| Chat | Removed from both | Chat programs do it better |
| Kept | Reading documents, the Share card, Bench, the requests monitor | |
| Kept, off by default | The audio and Kobold APIs | No cost when off, and someone may need them |
| Network | This computer only by default; one switch for the local network | |
| API key | Generated, typed, or none, chosen on the screen | |
| Models | Our tested list on top; then what is found on Hugging Face and fits | |
| Languages | Portuguese and English, beside the ones the web UI has | |
| Programs | `wavefire.exe` is the app; `wavefire-server.exe` is its child process | One thing to open and to close, and nothing left running behind it |
| Place | This repository, MIT like the rest | |

## What Rust will and will not give

It gives less RAM, a faster start and a simple install. It gives **no more tokens a second**: the engine does that work, and it is C++ already.

Measured on 29 December 2026, with no model loaded: the Python server holds 428 MB of RAM. Edge's GPU process holds 282 MB of VRAM, shared by all its tabs. What the native app holds is not known until [task 01](tasks/01-prototype-console.md) measures it.

## Tasks

A task is one issue and one file. The file has the details; the issue has the talk and the state.

### 1. Prototype

Prove the interface before betting on it.

| Task | Needs first | Issue |
| --- | --- | --- |
| [01 Prototype of the Console in GPUI](tasks/01-prototype-console.md) | - | [#67](https://github.com/moesuito/wavefire/issues/67) |

### 2. Server ready for a UI

Every setting changes from a screen, not from a start flag.

| Task | Needs first | Issue |
| --- | --- | --- |
| [02 Remove the chat from the web UI](tasks/02-web-ui-without-chat.md) | - | [#68](https://github.com/moesuito/wavefire/issues/68) |
| [03 Settings that live in the server, not in start flags](tasks/03-live-settings.md) | - | [#69](https://github.com/moesuito/wavefire/issues/69) |
| [04 Apply a setting by restarting only the engine](tasks/04-engine-restart.md) | 03 | [#70](https://github.com/moesuito/wavefire/issues/70) |
| [05 API address and key from the UI](tasks/05-api-access.md) | 03 | [#71](https://github.com/moesuito/wavefire/issues/71) |
| [06 Choose who can reach the server](tasks/06-network-access.md) | 03, 05 | [#72](https://github.com/moesuito/wavefire/issues/72) |
| [07 Switches for the audio and Kobold APIs](tasks/07-optional-apis.md) | 03 | [#73](https://github.com/moesuito/wavefire/issues/73) |
| [08 Every setting in the web UI](tasks/08-web-ui-settings.md) | 03, 04, 05, 06, 07 | [#74](https://github.com/moesuito/wavefire/issues/74) |
| [38 Give the server its own program name](tasks/38-program-names.md) | - | [#105](https://github.com/moesuito/wavefire/issues/105) |

### 3. Desktop app

The console as a native Windows program.

| Task | Needs first | Issue |
| --- | --- | --- |
| [09 Foundation of the app](tasks/09-app-foundation.md) | 01, 38 | [#75](https://github.com/moesuito/wavefire/issues/75) |
| [10 The app starts and watches the server](tasks/10-app-runs-the-server.md) | 09, 04, 38 | [#76](https://github.com/moesuito/wavefire/issues/76) |
| [11 The Console view](tasks/11-app-console.md) | 09 | [#77](https://github.com/moesuito/wavefire/issues/77) |
| [12 The Requests, Stats, Slots, Hardware and Logs tabs](tasks/12-app-tabs.md) | 11 | [#78](https://github.com/moesuito/wavefire/issues/78) |
| [13 The Requests view](tasks/13-app-requests.md) | 09 | [#79](https://github.com/moesuito/wavefire/issues/79) |
| [14 Top bar: models, theme, Share and Bench](tasks/14-app-top-bar.md) | 11 | [#80](https://github.com/moesuito/wavefire/issues/80) |
| [15 Settings in the app](tasks/15-app-settings.md) | 03, 04, 05, 06, 09, 10 | [#81](https://github.com/moesuito/wavefire/issues/81) |
| [16 Tray, start with Windows, one window](tasks/16-app-background.md) | 09, 10 | [#82](https://github.com/moesuito/wavefire/issues/82) |
| [17 Portuguese and English](tasks/17-languages.md) | 02, 09 | [#83](https://github.com/moesuito/wavefire/issues/83) |

### 4. Models

Find, judge, download and set up a model without reading documentation.

| Task | Needs first | Issue |
| --- | --- | --- |
| [18 Know the machine](tasks/18-hardware-detection.md) | 03 | [#84](https://github.com/moesuito/wavefire/issues/84) |
| [19 Estimate VRAM and RAM before loading](tasks/19-memory-estimate.md) | 03 | [#85](https://github.com/moesuito/wavefire/issues/85) |
| [20 Set each model up for the machine](tasks/20-automatic-settings.md) | 18, 19 | [#86](https://github.com/moesuito/wavefire/issues/86) |
| [21 The list of recommended models](tasks/21-model-catalogue.md) | - | [#87](https://github.com/moesuito/wavefire/issues/87) |
| [22 Search Hugging Face for compatible models](tasks/22-hugging-face-search.md) | 19, 21 | [#88](https://github.com/moesuito/wavefire/issues/88) |
| [23 Download, check and store models](tasks/23-download-manager.md) | 03 | [#89](https://github.com/moesuito/wavefire/issues/89) |
| [24 The Models screens](tasks/24-models-screens.md) | 08, 15, 20, 21, 22, 23 | [#90](https://github.com/moesuito/wavefire/issues/90) |

### 5. Installer

One file to install, nothing else to set up.

| Task | Needs first | Issue |
| --- | --- | --- |
| [25 Run without the HIP SDK](tasks/25-engine-libraries.md) | - | [#91](https://github.com/moesuito/wavefire/issues/91) |
| [26 Ship the Python server as a program](tasks/26-server-executable.md) | 02, 38 | [#92](https://github.com/moesuito/wavefire/issues/92) |
| [27 Windows installer](tasks/27-windows-installer.md) | 16, 24, 25, 26 | [#93](https://github.com/moesuito/wavefire/issues/93) |
| [28 Releases and updates](tasks/28-updates-and-releases.md) | 27 | [#94](https://github.com/moesuito/wavefire/issues/94) |

### 6. Server in Rust

Replace Python piece by piece, with the old server as the reference.

| Task | Needs first | Issue |
| --- | --- | --- |
| [29 Write down what the server does](tasks/29-server-contract-tests.md) | 02 | [#95](https://github.com/moesuito/wavefire/issues/95) |
| [30 Rust: talk to the engine](tasks/30-rust-engine-client.md) | 29 | [#96](https://github.com/moesuito/wavefire/issues/96) |
| [31 Rust: prompts, thinking and tool calls](tasks/31-rust-prompts-and-parsers.md) | 29 | [#97](https://github.com/moesuito/wavefire/issues/97) |
| [32 Rust: the OpenAI and Anthropic APIs](tasks/32-rust-http-api.md) | 30, 31 | [#98](https://github.com/moesuito/wavefire/issues/98) |
| [33 Rust: models, settings and state](tasks/33-rust-router-and-settings.md) | 32 | [#99](https://github.com/moesuito/wavefire/issues/99) |
| [34 Rust: pictures, documents and the optional APIs](tasks/34-rust-media.md) | 32 | [#100](https://github.com/moesuito/wavefire/issues/100) |
| [35 Switch over and remove Python](tasks/35-remove-python.md) | 33, 34, 28 | [#101](https://github.com/moesuito/wavefire/issues/101) |

### 7. Linux

The same server without a screen, then the same app.

| Task | Needs first | Issue |
| --- | --- | --- |
| [36 The server on Linux, without a screen](tasks/36-linux-server.md) | 08, 35 | [#102](https://github.com/moesuito/wavefire/issues/102) |
| [37 The app on Linux](tasks/37-linux-app.md) | 16, 36 | [#103](https://github.com/moesuito/wavefire/issues/103) |

## Order

- **01** comes first and can change the plan.
- **02 to 08, and 38,** do not depend on it. 38 frees the name `wavefire.exe` and comes before the app. They improve the web UI now, whatever the app is made of.
- **21 and 25** can start at any time.
- After stage 3 the app can be used here, with Python installed. After stage 5 anyone can install it.

## Risks

| Risk | What we do |
| --- | --- |
| GPUI is young and can break between versions | Prototype first, pin the version, keep our drawing in one crate |
| The Rust server behaves differently with some client | Record what the old one does first (29), and compare every piece with it |
| We own one card, an RX 9060 XT 16 GB | Label other settings as estimates, and ask owners to run them (issues 3 and 60) |
| A pack from a stranger is badly made or hostile | Read the header with care, run templates in a sandbox, check hashes, label it as not tested |
| The window takes VRAM from the model | Measure it (01), free it when closed (16) |
| Windows warns about an unsigned installer | A certificate, if the maintainer decides to pay for one (28) |

## Open questions

These are the maintainer's to decide, and none stops the first stages:

- A code signing certificate, which costs money every year.
- When the installer is published. The first one is only for testing.
- Whether the web UI is redrawn with GPUI one day. GPUI also runs in browsers, so one code could make both screens. The page we have is lighter and ready, so it stays for now.
