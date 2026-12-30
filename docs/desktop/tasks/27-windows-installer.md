# 27. Windows installer

Stage 5, Installer. Issue [#93](https://github.com/moesuito/wavefire/issues/93). [The plan](../README.md).

**Needs first:** [16 Tray, start with Windows, one window](16-app-background.md), [24 The Models screens](24-models-screens.md), [25 Run without the HIP SDK](25-engine-libraries.md), [26 Ship the Python server as a program](26-server-executable.md).

## Goal

One file that installs everything, and removes it cleanly.

## Steps

1. Compare Inno Setup, WiX and MSIX. Look at the tray, the start with Windows, the firewall rule and an install without administrator rights.
2. Check the card and the driver before copying (task 18), and explain a refusal.
3. Choices: folder, start with Windows, desktop icon. The models' folder is chosen in the app.
4. Icon, name, version and licences.
5. Uninstalling asks about the models and the settings, and keeps them by default.

## Done when

- [ ] On a clean Windows 11 with an RDNA 4 card, the installer leads to an answer from a model with nothing else installed
- [ ] On a computer without one, it says so and leaves nothing behind
- [ ] Installing over an older version keeps settings and models
- [ ] Nothing is left after uninstalling, apart from what the person kept

## Notes

- The first installer is for the maintainer to test. Publishing it is a separate decision.
