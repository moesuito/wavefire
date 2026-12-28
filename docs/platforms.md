# Platforms

The engine runs on RDNA 4 Radeon cards: `gfx1200` (RX 9060 series) and `gfx1201` (RX 9070 series, AI PRO R9700). The start refuses any
other card.

| | Windows | Linux |
| --- | --- | --- |
| State | Developed, tested and measured here, on an RX 9060 XT | Untested. The code is kept, and CI builds it and runs the CPU tests |
| OS | Windows 11 x64, AVX2 (AVX-512 used when present) | x86-64, AVX2 (AVX-512 used when present) |
| GPU software | AMD HIP SDK 7.2 | ROCm 7.2 (what CI builds with) |
| Compiler, build | the HIP SDK's clang, Visual Studio 2022 Build Tools, CMake 3.30+, Ninja | ROCm's clang, CMake 3.30+, Ninja |
| Python | 3.12+ | 3.12+ |

`gfx1201` is compiled and has not been run here.

## Container image

`Dockerfile` builds the engine, the server and the server's venv into one Linux image on a ROCm base. It is untested. Building it needs no GPU.

```sh
docker build -t wavefire .
docker run --rm --device=/dev/kfd --device=/dev/dri \
    -v "$PWD/appdata/wavefire:/data" -v "$PWD/models:/models" -p 8080:8080 wavefire
```

`/data` holds `wavefire_config.json` (v2; `tools/migrations/config_v1_to_v2.py` converts an older file) and takes the server's
folder per model under `~/.cache/wavefire`, where `HOME` points: its engine log and, when the conversation disk tier is on, that
tier. The packs go on `/models` and the config names them by their mount path (`/models/<pack>.basalt`). The entrypoint is
`wavefire serve --config /data/wavefire_config.json --host 0.0.0.0` and arguments after the image name follow it (`--api-key KEY`).

## Platform code

OS code lives only behind the platform layer: [platform code](architecture/platform-code.md).

## FFmpeg for video

Video input loads FFmpeg's shared libraries at run time (libavformat, libavcodec, libavutil and libswscale of release 6, 7, 8 or 9;
the release archives do not include them). Linux: the distribution's runtime packages (`libavformat62` and its siblings on Ubuntu 26.04, `libavformat60`
on 24.04), found by the system loader. Windows: a shared FFmpeg build (`avformat-62.dll` for 8, `avformat-63.dll` for 9, and the rest, from gyan.dev or BtbN) beside
`wavefire.exe` or in a `PATH` directory; the current directory is never searched. Without them video is off and the server says why.
Frames decode on the CPU.

## Windows limitations

- Portable host registrations stay within the visible adapters' DXGI non-local allowances, leaving driver headroom.
  Whole-expert slices retain their own device aliases; the unregistered tail is locked in the working set.
  Allocation-backed pins stay in RAM across SLEEP/WAKE; the expert caches can still return their VRAM.
- The driver charges every GPU allocation and all page-locked RAM to the commit charge (RAM plus page file), so a model
  with experts in RAM can need more commit than it uses RAM. A load that cannot pin its memory says how much commit was
  free; when that is near zero, a larger page file lets it load.
- Large pages need "Lock pages in memory" (Administrators). Without it the engine uses 4 KiB pages and says so at start.
- No shared arena files and no cgroup limits. `--ple-io direct` reads through the file cache.
- `wavefire serve` runs the Python server as a child.
- A display-attached GPU can hit the driver's timeout (TDR). Raise `TdrDelay` under `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers`.
- A card that drives the desktop has VRAM that moves between starts, so greedy output can differ run to run. Pin `expert-cache` and raise
  `vram-reserve-mib` for reproducible output.
- CI has no card, so it never runs a `gpu`-labelled test.

## Building on Windows

The commands are in the [README](../README.md). To build the tests too, add `-DBUILD_TESTING=ON`; then

```bat
ctest --test-dir build -L cpu -j 8 --output-on-failure
```

The executables land in `bin/` whatever the generator is. `-DWAVEFIRE_MODELS` is required: `all`, or the ids of the models you want
([building](building.md#building-only-some-models)). If tests fail to create fixtures, point `TEMP` and `TMP` into the build tree.
