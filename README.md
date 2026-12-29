![llama.cpp Portable Launcher for Windows](images/llama-cpp.webp)

<p align="right">
  🌐 <b>EN</b> |
  <a href="./README_tw.md"><b>漢</b></a>
</p>

# llama.cpp Portable Launcher for Windows

Double-click `start.bat` and chat with a local LLM in your browser. On the first run the launcher **detects your hardware, downloads the matching official [llama.cpp](https://github.com/ggml-org/llama.cpp) build** (CUDA 13 / CUDA 12 / Vulkan / CPU) into the same folder, and starts the server. Nothing to install: no CUDA Toolkit, CMake, Git or winget.

> **Requirements:** Windows 11 x64 (Windows 10 x64 should also work but is untested), Windows PowerShell 5.1 (built in), an internet connection for the first run, and at least one `.gguf` model.

## Quick start

1. Download this repository (Code -> Download ZIP) and unzip it anywhere.
2. Put your model in `models\` (see `models\README.txt`).
3. Double-click **`start.bat`**. Your browser opens automatically; pick the model from the drop-down at the top-left.

## What you get

- Automatic backend selection from your GPU and NVIDIA driver version
- Everything stays in one folder: copy it to another PC and it re-detects the hardware
- Router mode: switch models from the Web UI without restarting
- Sensible defaults for context, KV cache and GPU offload based on your VRAM
- Optional per-model settings via `presets.ini` (auto-generated on first launch if missing)

## Updating

Double-click **`update.bat`** to update the installed runtime to the latest official release. It compares the installed release in `runtime\<backend>\runtime-info.json` with the newest release for your hardware, downloads and verifies it first, then swaps it in — a failed download never leaves you with no runtime. If it is already up to date, nothing is downloaded. Downloads use `curl.exe` (built into Windows 11) with 16 parallel Range requests per file (32 connections in total when a CUDA runtime is also downloaded), with a progress bar showing MB, percent, speed and ETA; if `curl.exe` is missing, it falls back to a single-threaded download. Launching with `start.bat` never checks for updates, so it also works offline. Note: `update.bat` is not shipped in the source tree — `start.bat` generates it in the package root on first launch.

## Documentation

- Setup Guide: [EN](docs/setup.md) | [漢](docs/setup_tw.md)
- Model folder layout (vision models, presets.ini): [EN](docs/Vision_Multimodal_Setup.md) | [漢](docs/Vision_Multimodal_Setup_tw.md)
- Blog Post: [EN](https://renvder.com/en/blog/llama-cpp-windows-one-click-setup/) | [漢](https://renvder.com/blog/llama-cpp-windows-one-click-setup/)

## Notes

- The server listens on `127.0.0.1` only. Do not expose llama.cpp router mode to untrusted networks.
- The launcher downloads binaries from the official [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and checks their SHA-256 when GitHub provides it. llama.cpp is not bundled in this repository.
- Models are not included. Follow each model's own license.
- This project is not affiliated with the llama.cpp project.

## License

[MIT](LICENSE)
## presets.ini (auto-generated)

If `presets.ini` does not exist next to `start.bat`, the launcher generates it once — at first install, after an update, or on the next launch — from the detected hardware (GPU, VRAM, RAM, pagefile, CUDA backend) and the models in `models\`. Per-model `ctx-size` is a fixed number measured by llama.cpp's own `llama-fit-params` tool for that GPU and model, with the `mmproj` file size added to the fit reserve (auto-fit does not count `mmproj` VRAM). The fit is asked for the VRAM-tier context first (32768 on the 16 GB tier), so a big MoE model offloads expert weights to system RAM (`override-tensor` / `n-gpu-layers` lines in `presets.ini`) instead of shrinking the context to fit's 4096 floor; the target only steps down (16384, 8192) if even that cannot fit. The result never exceeds the VRAM-tier cap. Sampling comes from the model family's official table (Qwen3 non-thinking: temp 0.7, top-p 0.8, top-k 20, min-p 0, presence-penalty 1.5); unknown families get no sampling lines. While nothing changes, launching never recalculates it, and you can edit it freely. If a `model` / `mmproj` path in the file no longer exists, or the `.gguf` files in `models\` are added, removed or replaced, the launcher saves the old file as `presets.ini.bak` and generates a new one automatically. Delete the `; models-signature:` line to turn off the change check (a missing path still triggers regeneration). After changing hardware, delete `presets.ini` to regenerate it.
## v1.3.1

Fixed: auto-generated `presets.ini` always fell back to the VRAM-tier context (32768 on 16 GB cards) instead of the measured value. The `llama-fit-params` call wrote its log line to stderr, which aborted the call under the script's `$ErrorActionPreference = "Stop"`. It now runs under `Continue`, so the measured `ctx-size` is used.

## v1.3.2

Added: `presets.ini` now follows your models. On every launch the launcher checks the auto-generated file: if a `model` / `mmproj` path in it no longer exists, or the `.gguf` files in `models\` were added, removed or replaced (tracked by a `models-signature` line in the file header), the old file is saved as `presets.ini.bak` and a new one is generated with the same rules as before (measured `ctx-size`, family sampling table). No more deleting `presets.ini` by hand after swapping models. A hand-written file without the signature line is only checked for missing paths.

Note: a `presets.ini` generated by an older version has no signature line, so it is only checked for missing paths until it is regenerated once.

## DSpark speculative decoding (experimental)

Inkling-2-Mini can use a DSpark drafter (llama.cpp PR #32218, merged upstream). Put the main model and the mainline `dspark-*` drafter (both renamed from `.gguf_file` to `.gguf`) under `models\\`. The launcher moves the drafter to `models\\_drafters\\` (so llama.cpp never pairs it by itself), checks that your llama.cpp build can read it, and measures once per model, GPU and llama.cpp build: no DSpark versus n-max 2 and 3, on English writing, Chinese writing and code. It then writes one of three results to `presets.ini`: DSpark on (faster on all three), the normal entry plus an extra `<model>-dspark` entry (faster on code only), or no DSpark. Results are cached in `dspark-tune.json`; a repeat launch does not measure again. If DSpark cannot be used, the model loads normally without it. Speed depends on your GPU, the model quantization and the output language, so it can be slower than plain decoding on long free-form text. Set `$DSPARK = "off"` at the top of `llama-oneclick.ps1` to turn it off. If the official build cannot use DSpark yet, you can drop a self-built `llama-server.exe` (with its DLLs) into `runtime\\dspark\\` (or `runtime\\dspark-<backend>\\`, e.g. `runtime\\dspark-cuda13\\`); the launcher tries it before the official runtime.

## v1.3.3

Added: DSpark speculative decoding for Inkling-2-Mini (mainline GGUF plus `dspark-*` drafter). The launcher finds the drafter, keeps it in `models\\_drafters\\`, checks that the runtime can read it, runs a one-time measurement (English writing, Chinese writing, code; n-max 2 and 3) and writes the result into `presets.ini`: on, an extra `-dspark` entry, or off. Results are cached in `dspark-tune.json`. Inkling-2-Mini gets its recommended sampling (temp 1.0, top-p 1.0, top-k 0, min-p 0). If DSpark cannot be used, the model still loads normally. Needs a llama.cpp build that includes the DSpark merge; `update.bat` also checks this.

Added: `presets.ini` is regenerated when the GPU, backend or llama.cpp build changes (new `env-signature` line), so a copied package no longer keeps another machine's measured `ctx-size`. A `presets.ini` from an older launcher is regenerated once.

Fixed: `update.bat` could stop with an error right after a successful runtime update, because it called a function that was not defined yet.

Fixed: with both Q8_0 and BF16 drafters present, the launcher could pick the BF16 drafter; it now prefers Q8_0 (the recommended drafter), then the smallest file. The DSpark tune cache and the `presets.ini` signature now include the n-max candidates and the speed threshold, so changing them re-measures instead of reusing an old result.

Note: tested on one machine (RTX 4080 SUPER, CUDA 13, llama.cpp b12760). Vulkan, CPU, AMD and Intel paths are unchanged but not retested.

## v1.3.4

Fixed: after updating llama.cpp, `presets.ini` could be regenerated with an unusable `ctx-size` (observed: Inkling-2-Mini at 72704 on a 16 GB card), stalling generation until the web UI dropped the connection (`Failed to read connection` in the terminal). The fitted context is now capped at the VRAM-tier value and the fit reserve was raised from 1 GB to 2 GB. `presets.ini` is regenerated once on the first launch with this version (old file kept as `presets.ini.bak`), so an oversized `ctx-size` written by v1.3.3 is replaced automatically.

Note: tested on one machine (RTX 4080 SUPER, CUDA 13). Other backends are unchanged.

## v1.3.5

Fixed: big MoE models (observed: Gemma 4 26B A4B IQ4_XS + mmproj on a 16 GB card) got `ctx-size = 4096` in the auto-generated `presets.ini`. llama.cpp's fit shrinks the context to its 4096 floor before offloading weights, and the launcher only kept the ctx number, discarding the expert-offload placement fit had chosen. The launcher now asks fit for the VRAM-tier context (32768 on 16 GB) so experts/layers move to system RAM instead, pins that placement in `presets.ini` (`n-gpu-layers`, `override-tensor`), measures drafters with the same placement, and only steps the target down (16384, 8192) when it cannot fit. `presets.ini` is regenerated once on the first launch with this build (old file kept as `presets.ini.bak`), replacing a 4096 ctx automatically.

Added: MTP speculative decoding (e.g. Gemma 4 with an `mtp-*` drafter). Put the main model, its `mmproj` (vision models) and the `mtp-*` drafter in the same model folder. The launcher moves the drafter to `models\\_drafters\\` (so llama.cpp never pairs it by itself), checks that your llama.cpp build supports `draft-mtp` and can read the drafter, and measures once per model, GPU and llama.cpp build: no MTP versus n-max 3 and 4, on English writing, Chinese writing and code. It then writes one of three results to `presets.ini` (`spec-type = draft-mtp`, `spec-draft-model`, `spec-draft-n-max`): MTP on (faster on all three), the normal entry plus an extra `<model>-mtp` entry (faster on code only), or no MTP. Results are cached in `dspark-tune.json`; a repeat launch does not measure again. If MTP cannot be used, the model loads normally without it and other models are unaffected. Set `$MTP = "off"` at the top of `llama-oneclick.ps1` to turn it off. `presets.ini` is regenerated once on the first launch with this version (old file kept as `presets.ini.bak`).

Added: automatic speculative-decoding discovery. The launcher no longer hard-codes the type list: at startup it parses the runtime's own `--help` for the `--spec-type` values this build supports, scans `models\` for drafter files (known prefixes such as `dflash-*`/`eagle3-*`/`draft-*`, the same convention for any future `draft-<type>`, plus suspected drafters named with a draft/drafter/assistant marker), pairs each with its main model, probes that the runtime can load it, measures it once, and enables it only where it measures faster; anything unusable degrades to no drafter for that model only. When upstream ships a new speculative type, running `update.bat` is enough — no launcher change is needed. `ngram-*` types need no drafter file and are reported but not enabled automatically. Set `$SPEC_AUTO = "off"` at the top of `llama-oneclick.ps1` to disable discovery beyond DSpark/MTP.

Note: not yet tested on real hardware; please report the auto-tune numbers from the first launch.
