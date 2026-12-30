# 22. Search Hugging Face for compatible models

Stage 4, Models. Issue [#88](https://github.com/moesuito/wavefire/issues/88). [The plan](../README.md).

**Needs first:** [19 Estimate VRAM and RAM before loading](19-memory-estimate.md), [21 The list of recommended models](21-model-catalogue.md).

## Goal

Find other packs of our two models, and judge each one before it is downloaded.

## What is there today

- Tried on 29 December 2026 on three packs: reading 9 to 23 MB of a file of 18 to 30 GB, in about 3.5 seconds, gives the model, the format version, the size and the sections with their hashes. The tensors' types are in the same metadata.

## Steps

1. Search for `.basalt` and `.caldera` files of the two models.
2. Read only the header, the metadata and the index with range requests, and keep the answer by revision.
3. Sort into four groups: **recommended** (task 21), **compatible** (the engine reads it and it fits; "not tested by us"), **not recommended** (it does not fit well; say why, and allow the download), **incompatible** (hidden).
4. Judge the fit with task 19, on a stand-in for the pack that has its header and index only.
5. Show author, licence, downloads and date.

## Done when

- [ ] A GGUF file, another model and an old format version are never offered
- [ ] "Not recommended" names the numbers, such as "needs 18 GB of VRAM, you have 16"
- [ ] Muse on an 8 GB card is not recommended and can still be downloaded
- [ ] A search with 50 results costs no more than a set amount of data

## Notes

- Compatible means it opens, not that it answers well. The label must say so.
- A pack from a stranger is untrusted data. Its chat template runs in Jinja's sandbox today; keep that, and fuzz the header reader.
