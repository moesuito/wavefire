# 21. The list of recommended models

Stage 4, Models. Issue [#87](https://github.com/moesuito/wavefire/issues/87). [The plan](../README.md).

**Needs first:** nothing.

## Goal

A short list, chosen and tested by us, at the top: the standard and the Uncensored version of each model.

## What is there today

- Found on Hugging Face in December 2026: Qwen4 NVFP4 at 32.0 GiB, standard and uncensored; Muse in STQ from 10.9 to 15.3 GiB and in NVFP4 at 18.0 GiB, standard and uncensored.
- The pack we run for Muse is `Uncensored-RCO-IQ3_S-STQ-DFlashBF16` at 12.9 GiB. A standard version of the same size has to be chosen and tested.

## Steps

1. Write the list as a file with: repository, revision, file, size, hash, licence, author, version, for which memory sizes, and the date we tested it.
2. Pin the revision, so that a file changed later is not taken for the one we tested.
3. Test each entry: it loads, writes well, calls tools, reads a picture, and passes the quality suite.
4. Fetch a newer list from our repository, and work offline with the one installed.
5. Say plainly what Uncensored means before the first download of one.

## Done when

- [ ] Each entry has its test results in the repository
- [ ] A file that differs from its hash is refused
- [ ] The app shows the list without a network connection

## Notes

- Testing a pack means downloading it. Ask the maintainer first.
