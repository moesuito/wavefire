# 06. Choose who can reach the server

Stage 2, Server ready for a UI. Issue [#72](https://github.com/moesuito/wavefire/issues/72). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md), [05 API address and key from the UI](05-api-access.md).

## Goal

By default only this computer reaches the server. One switch opens it to the local network.

## What is there today

- The server already takes `--host`, checks the `Host` header and warns when it is open without a key (`serve/security.py`).
- Running the server on one computer and programming on another is a common way to use it, so this must be easy.

## Steps

1. Two choices: this computer only (default), or the local network. The port can be changed.
2. Move the listener without ending the process.
3. When it is open, show the address to use from another machine, for each network the computer is on.
4. Opening it proposes a key. Going on without one is allowed after a clear warning.
5. Handle the Windows firewall: say whether it blocks the port, and add the rule with the person's permission.
6. Report a port that is taken, with the program that holds it.

## Done when

- [ ] A fresh start answers only on this computer
- [ ] Another computer on the network works after the switch, with the address as shown
- [ ] Turning it off closes the port to the network at once
- [ ] Opening it without a key shows the warning and needs a confirmation
