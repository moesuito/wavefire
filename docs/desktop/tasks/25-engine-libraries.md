# 25. Run without the HIP SDK

Stage 5, Installer. Issue [#91](https://github.com/moesuito/wavefire/issues/91). [The plan](../README.md).

**Needs first:** nothing.

## Goal

The engine runs on a computer that has only AMD's graphics driver.

## What is there today

- `wavefire.exe` (88 MB) loads `amdhip64_7.dll`, `hipblas.dll`, `hipblaslt.dll` and the Visual C++ runtime. The driver installs `amdhip64_7.dll` in System32. The two hipBLAS files come from the SDK.
- hipBLASLt also needs its kernels: about 330 MB for gfx1200 and 220 MB for gfx1201. rocBLAS has a folder of 356 MB of its own.
- Our code still calls it in `prefill/gemm.cu`, `museglimmer/split_blas.cpp` and `src/vision/encoder_cuda.cu`.

## Steps

1. Find which of those calls the two models still reach on one card.
2. Replace them with our own kernels where that is reasonable, and drop the libraries.
3. If one has to stay, ship only the files it opens, with AMD's MIT licence text.
4. Test with the driver's own `amdhip64_7.dll` and find the oldest driver that works.

## Done when

- [ ] Both models run on a clean Windows 11 with only the driver
- [ ] Both parity sets pass, and the speed is unchanged
- [ ] The size of what is shipped is written here

## Notes

- A kernel change needs its parity test, microbenchmark and end-to-end run: see CONTRIBUTING.md.
