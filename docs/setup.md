<p align="right">
  🌐 <b>EN</b> |
  <a href="./setup_tw.md"><b>漢</b></a>
</p>

# llama.cpp Windows One-Click Setup Guide

Run local LLMs on any Windows 11 x64 PC with just a **launcher and your models**. **On the first run, the launcher detects your hardware, picks the right official llama.cpp Windows build, installs it, and starts the server.** After that, it reuses the local runtime.

> **Works with:** Windows 11 x64 (Windows 10 x64 should also work but is untested), Windows PowerShell 5.1+
> **You need:** `start.bat`, `llama-oneclick.ps1`, and at least one `.gguf` model
> **You don't need:** CUDA Toolkit, CMake, Git, winget, or a separate llama.cpp install

---

## Folder Structure

Put everything in the **same folder as the launcher**. The location doesn't matter:

```text
<launcher folder>\
├─ start.bat                 ← Double-click to start
├─ llama-oneclick.ps1        ← Main launcher
├─ presets.ini               ← Auto-generated if missing; your own per-model settings (not committed to Git)
├─ runtime\                  ← Created automatically
│  ├─ cuda13\
│  ├─ cuda12\
│  ├─ vulkan\
│  └─ cpu\
└─ models\
   └─ MyModel\               ← Model folder
      ├─ MyModel-Q4_K_M.gguf
      └─ mmproj-F16.gguf     ← Optional: multimodal projector
```

You don't need to create `runtime\` yourself. On the first run, the launcher creates it and installs a llama.cpp build if none is available.

You can copy the whole folder to another Windows PC. The launcher rechecks the hardware and installs a different backend if needed.

---

## Quick Setup

### 1. Put the files in one folder

Keep `start.bat`, `llama-oneclick.ps1`, and `presets.ini` (if you use it) together.

Put your models in `models\`. See "Adding Models" below.

### 2. First run: automatic llama.cpp install

**You no longer need to create `install-llama.ps1`.**

Just double-click:

```text
start.bat
```

The launcher will:

1. Check that Windows is x64.
2. Detect NVIDIA, AMD, or Intel GPUs.
3. Read the NVIDIA driver version, if applicable.
4. Choose CUDA 13, CUDA 12, Vulkan, or CPU.
5. Look for a suitable local llama.cpp runtime.
6. If it finds none, search the official `ggml-org/llama.cpp` GitHub Releases for the newest Windows x64 build that fits.
7. Download the matching CUDA runtime DLLs for CUDA builds.
8. Install everything under the local `runtime\` folder.
9. Verify `llama-server.exe`.
10. Start the server.

The official project currently publishes Windows x64 builds for CPU, CUDA 12, CUDA 13, Vulkan, and other backends. CUDA builds ship with their runtime DLLs as separate assets. The launcher checks the actual release assets rather than assuming the latest stable tag includes every Windows binary.

### Hardware selection

| Detected hardware | Backend | Notes |
|---|---|---|
| NVIDIA, driver R580 or newer | CUDA 13 | Preferred CUDA backend |
| NVIDIA, driver R525–R579 | CUDA 12 | Uses CUDA 12 |
| NVIDIA, driver below R525 | Vulkan | Driver too old for CUDA |
| AMD Radeon | Vulkan | Windows GPU backend |
| Intel Arc | Vulkan | Windows GPU backend |
| No supported GPU | CPU | CPU backend |

On an NVIDIA system the console shows something like:

```text
GPU          : <your GPU>
VRAM         : <size> GB
NVIDIA driver: <driver version>
Selected     : NVIDIA CUDA 13
```

### What happens on later runs?

If this file already exists:

```text
runtime\<selected backend>\llama-server.exe
```

the launcher uses it and skips the download.

The flow looks like this:

```text
No llama.cpp
    ↓
Detect hardware
    ↓
Choose backend
    ↓
Download
    ↓
Install
    ↓
Start

Suitable llama.cpp already installed
    ↓
Start directly
```

---

### 3. Adding Models

llama.cpp router mode scans a local model directory using `--models-dir`. The official server supports single-file GGUF models, multi-shard GGUF models, and multimodal models with `mmproj` files in a subfolder.

- **Single-file model:** Put the `.gguf` directly in `models\`.
- **Multimodal model:** Put the model and `mmproj*.gguf` together in `models\<model name>\`.
- **Multi-shard model:** Keep all the `-00001-of-xxxxx.gguf`, `-00002-of-xxxxx.gguf`, etc. files in one model folder.
- The projector filename must start with `mmproj`.
- Don't nest models in extra subfolders, or the router may not recognize them.

Example:

```text
models\
├─ Qwen3-14B-Q4_K_M.gguf     ← loads, but gets no auto-generated presets.ini entry
│
├─ Gemma-3-12B\
│  ├─ Gemma-3-12B-Q4_K_M.gguf
│  └─ mmproj-F16.gguf
│
└─ Kimi-K2\
   ├─ Kimi-K2-00001-of-00006.gguf
   ├─ Kimi-K2-00002-of-00006.gguf
   ├─ Kimi-K2-00003-of-00006.gguf
   ├─ Kimi-K2-00004-of-00006.gguf
   ├─ Kimi-K2-00005-of-00006.gguf
   └─ Kimi-K2-00006-of-00006.gguf
```

> **Recommended: give every model its own folder**, even single-file text models. A model loose in `models\` loads fine in the router, but the launcher's auto-generated `presets.ini` only scans subfolders, so it gets no measured `ctx-size` and no sampling settings. Vision models need their own folder anyway to pair with `mmproj`. Details: [Model folder layout](Vision_Multimodal_Setup.md).

A model doesn't have to fit entirely in VRAM. llama.cpp can offload part of it to system RAM, but that usually slows things down.

### DSpark speculative decoding (Inkling-2-Mini only, experimental)

Inkling-2-Mini can use a DSpark drafter to generate faster. It is an optional add-on: the model works fine without it.

1. Download the main model and the drafter from the `Mainline_Support` folder of [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support): the model file (e.g. `Inkling-2-Mini-UD-IQ3_XXS.gguf_file`) and `dspark-Inkling-2-Mini-Q8_0.gguf_file` (the Q8_0 drafter is the recommended one; a BF16 drafter is also available).
2. Rename both files from `.gguf_file` to `.gguf`.
3. Put them in the model folder, e.g. `models\Inkling-2-Mini\`. On the next start, the launcher moves the drafter to `models\_drafters\` (so llama.cpp never pairs it by itself), checks that the installed llama.cpp build can read it, and measures once whether DSpark is actually faster on this GPU (English writing, Chinese writing, code; n-max 2 and 3). The result is written into `presets.ini` and cached in `dspark-tune.json`.
4. Needs a llama.cpp build that includes DSpark support (b12720 or newer; `update.bat` checks this). If the official build cannot use it yet, you can put a self-built `llama-server.exe` (with its DLLs) into `runtime\dspark\` and the launcher will use it.

If DSpark is not faster on your setup, or the build cannot use it, the model still loads normally, just without speculative decoding. Set `$DSPARK = "off"` at the top of `llama-oneclick.ps1` to turn it off.

### MTP speculative decoding (e.g. Gemma 4, experimental)

Models with an MTP drafter (e.g. Gemma 4 26B A4B with `mtp-gemma-4-26B-A4B-it.gguf`) can generate faster with it. It is an optional add-on: the model works fine without it.

1. Download the main model, the `mmproj` file (vision models) and the `mtp-*` drafter from the model page.
2. Put all of them in the model folder, e.g. `models\gemma-4-26B-A4B-it\`. On the next start, the launcher moves the drafter to `models\_drafters\` (so llama.cpp never pairs it by itself), checks that the installed llama.cpp build supports `draft-mtp` and can read the drafter, and measures once whether MTP is actually faster on this GPU (English writing, Chinese writing, code; n-max 3 and 4). The result is written into `presets.ini` and cached in `dspark-tune.json`.
3. Needs a llama.cpp build that includes MTP support; run `update.bat` if the launcher says MTP is not enabled.

If MTP is not faster on your setup, or the build cannot use it, the model still loads normally, just without speculative decoding. Set `$MTP = "off"` at the top of `llama-oneclick.ps1` to turn it off.

### Other speculative types (automatic discovery)

You do not need a new launcher version when llama.cpp adds a speculative type. At startup the launcher reads the `--spec-type` values from the runtime's own `--help`, looks in `models\` for matching drafter files (e.g. `dflash-*`, `eagle3-*`, or the same naming convention for a future type), pairs them with their main model, checks the runtime can load them, measures once, and enables them only where they measure faster. Put the drafter in the main model's folder like the MTP drafter above, run `update.bat` to get the newest runtime, and start normally. `ngram-*` types need no drafter file; they are reported in the log but not enabled automatically. Set `$SPEC_AUTO = "off"` at the top of `llama-oneclick.ps1` to turn discovery off.

---

### 4. Optional: `presets.ini`

If `presets.ini` is missing, the launcher generates it automatically (see below) — you do not need to write one by hand.

Use it to set per-model context size, sampling, or other llama.cpp options. Keep it next to `start.bat`.

How the auto-generated file is made: the launcher scans `models\` (one section per folder, `mmproj` paired automatically), asks llama.cpp's own `llama-fit-params` tool for the VRAM-tier context (32768 on the 16 GB tier) on this GPU, adds the `mmproj` file size to the fit reserve (auto-fit does not count `mmproj` VRAM), and writes the resulting fixed `ctx-size` plus the weight placement fit chose (`n-gpu-layers`, and `override-tensor` moving MoE experts to system RAM when needed) — asking for the tier context first stops fit from shrinking a big MoE model to its 4096 floor. The target only steps down (16384, 8192) if it cannot fit even with offload. Sampling comes from the model family's official table (Qwen3 non-thinking: temp 0.7, top-p 0.8, top-k 20, min-p 0, presence-penalty 1.5). The file is generated once — on first install, after an update, or on the next launch — and not recalculated while your models stay the same, so you can edit it freely. If a `model` / `mmproj` path in it no longer exists, or the `.gguf` files in `models\` are added, removed or replaced, the launcher saves the old file as `presets.ini.bak` and generates a new one (the header has a `; models-signature:` line used for this; delete that line to turn off the change check). After changing hardware, delete `presets.ini` to regenerate it.

One folder per model: the generator scans subfolders of `models\`, one section per folder. It picks the largest non-`mmproj` `.gguf` in each folder as the model, so do not put two different models (or two quantizations of the same model) in one folder, and do not place a model file directly under `models\` — it will not be picked up. Your own `presets.ini` is listed in `.gitignore`, so it is never committed.

The launcher uses:

```text
models-dir    → models\
models-preset → presets.ini
```

llama.cpp presets use INI syntax. Command-line options override model-specific settings, which override the global `[*]` section.

Use **relative paths** to keep the folder portable:

```ini
version = 1

[*]
ctx-size = 0

[MyModel]
model = ./models/MyModel/MyModel-Q4_K_M.gguf
mmproj = ./models/MyModel/mmproj-F16.gguf
ctx-size = 32768
temp = 0.7
top-p = 0.8
top-k = 20
min-p = 0
presence-penalty = 1.5
```

Notes:

- `[MyModel]` should match the model name the llama.cpp router shows.
- Every model section should have a `model =` line (plus `mmproj =` for vision models). Without it, the model may fail to load or may not show up in the Web UI.
- `model` and `mmproj` can use relative paths. They are resolved from the launcher folder, which the launcher sets as its working directory.
- Use forward slashes (`/`) in paths to avoid escape-character problems.
- `ctx-size = 0` leaves the choice to llama.cpp.
- With 16 GB or more of VRAM, the launcher usually doesn't override the context size from the command line. It leaves that to `presets.ini`. The `ctx-size` in an auto-generated `presets.ini` is a fixed measured number, so `--fit` leaves it alone at launch; a `ctx-size = 0` in the `[*]` section means "let llama.cpp decide".
- With less than 16 GB of VRAM or RAM, the launcher uses a more conservative context size so it doesn't fill up memory right away.

---

### 5. Start llama.cpp

Double-click:

```text
start.bat
```

The launcher tries this port first:

```text
8080
```

If 8080 is in use or reserved by Windows, it tries these in order:

```text
8090
8081
8188
11434
18080
```

Your browser opens automatically to:

```text
http://127.0.0.1:<actual port>
```

Pick a model from the dropdown in the upper-left corner of the Web UI.

Router mode loads and unloads models on the fly, so you usually don't need to restart the server to switch models.

---

## What the Launcher Does

- Detects your GPU, VRAM, RAM, and CPU core count.
- Reads the NVIDIA driver version and picks CUDA 13 or CUDA 12.
- Uses Vulkan for AMD and Intel Arc.
- Falls back to CPU when no supported GPU is available.
- On the first run, finds the matching Windows x64 build in the official `ggml-org/llama.cpp` Releases.
- Downloads the matching CUDA runtime DLLs for CUDA builds.
- Verifies the SHA-256 of each download when GitHub provides it.
- Installs all runtime files under the local `runtime\` folder.
- Doesn't use winget or require the CUDA Toolkit.
- Reuses an existing suitable runtime instead of downloading it again.
- Rechecks the hardware when you move to another PC.
- Scans `models\` automatically.
- Uses router mode with `--models-dir` and `--models-preset`.
- Picks an available port automatically.
- Adjusts context, KV cache, and batch settings to match your VRAM tier.
- Prefers llama.cpp's `--fit` for GPU memory allocation.
- Enables Flash Attention when supported.
- Uses q8_0 KV-cache quantization when appropriate.
- Uses `--jinja` to apply the model's built-in chat template.
- Turns thinking off by default. To turn it on, change `$THINKING = "off"` to `"on"` at the top of the script.
- Sets the default maximum generation length to `$MAX_PREDICT = 16384`.
- Opens the Web UI automatically.

---

## Adjusting Context Length

A larger context lets the model handle more text at once, but the KV cache uses more VRAM.

### Method 1: `presets.ini`

First check the auto-generated value: it is the context `llama-fit-params` measured for your GPU and model, capped at the VRAM-tier value. If you changed models, the launcher regenerates it automatically on the next start (old file saved as `presets.ini.bak`). If you changed hardware, delete `presets.ini` and restart the launcher to regenerate it.

If you want a different trade-off (for example a smaller context to leave VRAM for other apps), edit the `ctx-size` in your model's section by hand:

```ini
[MyModel]
model = ./models/MyModel/MyModel-Q4_K_M.gguf
ctx-size = 32768
```

Try these values in order:

```text
16384
32768
49152
65536
```

Restart the launcher after each change.

### Method 2: Check NVIDIA VRAM usage

```powershell
nvidia-smi --query-gpu=memory.used,memory.total --format=csv
```

For non-NVIDIA GPUs, use:

```text
Task Manager → Performance → GPU
```

If a larger context pushes VRAM close to full or noticeably slows generation, go back to the previous value.

With 16 GB or more of VRAM the launcher does not force a context size from the command line: it comes from `presets.ini` — auto-generated with the measured value capped at the VRAM tier, unless you edited it — or, if unset, from llama.cpp's `--fit`. The practical limit depends on model size, KV cache, other GPU workloads, and `--fit`.

---

## Common Issues

| Symptom | Fix |
|---|---|
| llama.cpp starts downloading on the first run | Normal. The launcher is installing the official Windows build for your hardware |
| `Selected : NVIDIA CUDA 13` | Normal. Your NVIDIA driver meets the CUDA 13 requirement |
| `No suitable local llama.cpp runtime found.` | Normal on the first run. The launcher will download the runtime it needs |
| No Windows x64 build found | The launcher checks the latest 100 official releases. If none has a matching build, it stops with an error |
| No models in the Web UI | Check the `models\` layout and make sure the GGUF and mmproj files are in the right folders |
| A model shows up but won't load | Check the `presets.ini` section name and the `model`/`mmproj` paths. To test without presets, temporarily rename it to `presets.ini.bak` |
| `Executable` points to `runtime\cuda13\llama-server.exe` | Correct for NVIDIA CUDA 13 |
| `Executable` points to `runtime\vulkan\llama-server.exe` | Correct for Vulkan mode |
| Generation is slow | The model may be spilling into system RAM. Try a smaller quantization or a lower context size |
| Port 8080 won't work | The launcher picks another port. Use the URL shown in the console |
| You want to update llama.cpp | Double-click `update.bat` (it checks the installed release first; already up to date means nothing is downloaded) |
| No internet / GitHub is blocked on the first run | Download the main zip (plus the `cudart` zip for CUDA builds) manually from the llama.cpp Releases page and extract both into `runtime\<backend>\` (e.g. `runtime\cuda13\`). The launcher will use them |
| Moving to a new PC | Copy the whole folder. On the first run, the launcher detects the new hardware and installs the right backend |

---

## Portable Use

The idea is to keep these together as one portable folder:

```text
start.bat
llama-oneclick.ps1
presets.ini
models\
runtime\
```

For example, you can move:

```text
C:\Tools\llama\
```

to:

```text
D:\AI\llama\
```

or copy it to another Windows 11 PC.

If `presets.ini` uses relative paths, you don't need to reorganize your models or rewrite any paths.

The launcher uses its own folder as the working directory and keeps the runtime under `runtime\`.

If the new PC has a different GPU, NVIDIA driver, or backend, the launcher detects that and installs the right runtime automatically.

That's the main advantage of this setup: **the llama.cpp runtime travels with the folder instead of being tied to a system-wide install.**
