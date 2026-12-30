# 18. Know the machine

Stage 4, Models. Issue [#84](https://github.com/moesuito/wavefire/issues/84). [The plan](../README.md).

**Needs first:** [03 Settings that live in the server, not in start flags](03-live-settings.md).

## Goal

The program knows the card, its memory, the RAM and the disks, and says clearly when it cannot run.

## What is there today

- Wavefire runs only on RDNA 4: gfx1200 (RX 9060 family) and gfx1201 (RX 9070 family, R9700).
- Cards found so far: RX 9060 8 GB; RX 9060 XT 8 and 16 GB; RX 9070 GRE 12 and 16 GB; RX 9070 and 9070 XT 16 GB; Radeon AI PRO R9700 32 GB. The RX 9050 is reported with 8 GB.

## Steps

1. Decide by the chip the driver reports and the VRAM it has, never by a list of names.
2. Read the driver's version and whether the HIP runtime it installs is new enough.
3. Read the RAM, the memory limit Windows sets for page-locked RAM, the free disk space and the PCIe link.
4. On another card, open and explain: which cards work, and which one was found.
5. With several cards, use the RDNA 4 one.

## Done when

- [ ] Right on this machine, and in tests with made-up answers for each card above
- [ ] An unsupported card gives a screen that explains it, not an error
- [ ] An old driver is named, with where to get a new one

## Notes

- We own one card, an RX 9060 XT 16 GB. The others are tested only with made-up answers until someone runs it: see issues 3 and 60.
