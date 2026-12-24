# Prism5 Bring-Your-Own (BYO) Neural Upscaler Setup Guide

Prism5 is **100% Bring-Your-Own (BYO)** for neural upscaling: the repository and `prism5.elf` ship **zero** AMD or NVIDIA weight blobs, HLSL files, LUT tables, or proprietary DLLs. You prepare packs locally on your own computer with Prism5's pure Python 3 standard-library scripts (zero `pip` packages required) and upload them to your PS5 via the browser UI (`http://<ps5-ip>:8787`) **Pack Manager** or FTP (`/data/prism5/backends/<slot>/`).

---

## Compatibility & Footprint Matrix

| Upscaler Pack | Web UI / FTP Slot | Packer & Upload OS | GPU Needed to Prepare? | Pack Size | PS5 VRAM Footprint |
|---|---|---|---|---|---|
| **AMD FSR 4 INT8** (`FSR4P501`, 14-pass Wave32 FP16-PkFMA) | `fsr4_full` (Ultra) or `fsr31_sharp` (Sharp) | **Windows (PowerShell)**, **Linux / Bazzite / SteamOS**, **macOS** (Python 3 stdlib only, zero `pip`) | **No** — CPU + Python 3 only (no GPU, no Windows-only tools, no PSWloader needed) | `129 KiB` (`131,936 B`) | `~152 MiB @ 1440p` / `~337 MiB @ 4K` |
| **DLSS 4 Preset K** (`dlss_k` / `countervolts/d4r` RDNA2 Swin Transformer) | `dlss_k` | Step 1 (`k-model` creation): **Linux / Bazzite** (or Distrobox)<br>Step 2 (pack / upload): **Windows, Linux / Bazzite, macOS** | **Step 1 only:** Linux + NVIDIA CUDA or AMD ROCm + ZLUDA via upstream `countervolts/d4r` (Windows-only / PSWloader cannot run ROCm/CUDA conversion).<br>**Step 2:** No GPU needed. | `~4.13 MiB` (`4,227 KiB`) | `~217 MiB @ 1440p` / `~471 MiB @ 4K` |
| **DLSS Preset E** (`dlss_e` / Custom ML v2 24-step CNN) | `dlss_e` | **Windows (PowerShell)**, **Linux / Bazzite / SteamOS**, **macOS** (Python 3 stdlib only, zero `pip`) | **No** — Python 3 only (requires user-supplied `.safetensors`, `.npy` directory, or raw FP16 weights) | `~429 KiB` (user model dependent) | User model dependent (`~208 MiB @ 1440p` default) |

> **Recommendation:** Start with **AMD FSR 4 INT8 (`fsr4_full`)** — it needs only Python 3 + 2 tiny MIT files (`~585 KiB` download), packs in under 1 second on any OS with zero GPU requirement, and has the lowest PS5 VRAM footprint of all neural upscalers.

---

## 1. AMD FSR 4 INT8 (`129 KiB` `FSR4P501` — Recommended & Easiest)

You do **not** need to clone the full AMD FidelityFX-SDK repository. You only need **2 files** (`initializers.bin` ~89 KB + `passes_1080.hlsl` ~496 KB, ~585 KB total) from the public MIT commit `01446e6a74888bf349652fcf2cbf5f642d30c2bf` plus `scripts/pack_fsr4_byo.py` from Prism5.

> **Resolution note:** `passes_1080.hlsl` and `passes_2160.hlsl` contain **bit-identical weights**, so a pack built from `passes_1080.hlsl` works cleanly at every PS5 output resolution (`1080p`, `1440p`, `4K`, and DRS).

### Available Presets

You can pick any of the 6 MIT `fsr4_model_v07_i8_*` presets by changing the folder name in the download URL:

| Preset | Upstream Folder Name | `--preset` Flag | Notes |
|---|---|---|---|
| **Quality** *(recommended)* | `fsr4_model_v07_i8_quality` | `quality` | Best all-around sharpness and stability |
| **Balanced** | `fsr4_model_v07_i8_balanced` | `balanced` | Tuned for ~59% render scale |
| **Performance** | `fsr4_model_v07_i8_performance` | `performance` | Tuned for ~50% render scale |
| **Native AA** | `fsr4_model_v07_i8_native` | `native` | Full-resolution neural anti-aliasing |
| **DRS** | `fsr4_model_v07_i8_drs` | `drs` | Dynamic resolution scaling titles |
| **Ultra Performance** | `fsr4_model_v07_i8_ultraperf` | `ultra_perf` *(or auto-detected)* | Tuned for ~33% render scale |

### Step 1A — Download & Pack on Linux / Bazzite / SteamOS / macOS (`bash` / `zsh`)

Run from the root of your Prism5 checkout (or place `pack_fsr4_byo.py` in your working folder):

```bash
# 1. Download ONLY the 2 required MIT files (~585 KB total; change 'quality' for another preset)
PRESET_DIR="fsr4_model_v07_i8_quality"
BASE_URL="https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/01446e6a74888bf349652fcf2cbf5f642d30c2bf/Kits/FidelityFX/upscalers/fsr4/internal/shaders/${PRESET_DIR}"

mkdir -p "./${PRESET_DIR}"
curl -fL "${BASE_URL}/initializers.bin" -o "./${PRESET_DIR}/initializers.bin"
curl -fL "${BASE_URL}/passes_1080.hlsl" -o "./${PRESET_DIR}/passes_1080.hlsl"

# 2. Pack into a 129 KiB FSR4P501 pack (writes ./fsr4_full/weights.bin + manifest.ini)
python3 scripts/pack_fsr4_byo.py --fsr4-dir "./${PRESET_DIR}" --preset quality --out ./fsr4_full
```

*(For `fsr4_model_v07_i8_ultraperf`, pass `--preset ultra_perf` or omit `--preset` to auto-detect from the folder name.)*

### Step 1B — Download & Pack on Windows (`PowerShell`)

Requires standard Python 3 (`python` from python.org or Microsoft Store — no `pip`, no GPU, no WSL required):

```powershell
# 1. Download ONLY the 2 required MIT files (~585 KB total; change 'quality' for another preset)
$PresetDir = "fsr4_model_v07_i8_quality"
$BaseUrl = "https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/01446e6a74888bf349652fcf2cbf5f642d30c2bf/Kits/FidelityFX/upscalers/fsr4/internal/shaders/$PresetDir"

New-Item -ItemType Directory -Force -Path ".\$PresetDir" | Out-Null
Invoke-WebRequest -Uri "$BaseUrl/initializers.bin" -OutFile ".\$PresetDir\initializers.bin"
Invoke-WebRequest -Uri "$BaseUrl/passes_1080.hlsl" -OutFile ".\$PresetDir\passes_1080.hlsl"

# (Alternative using built-in Windows curl.exe:)
# curl.exe -fL "$BaseUrl/initializers.bin" -o ".\$PresetDir\initializers.bin"
# curl.exe -fL "$BaseUrl/passes_1080.hlsl" -o ".\$PresetDir\passes_1080.hlsl"

# 2. Pack into a 129 KiB FSR4P501 pack (writes .\fsr4_full\weights.bin + manifest.ini)
python scripts\pack_fsr4_byo.py --fsr4-dir ".\$PresetDir" --preset quality --out .\fsr4_full
```

You should see:
`[OK] Wrote fsr4_full/weights.bin (131936 B) + manifest.ini [preset=quality, ...]`

### Step 2 — Upload & Enable on PS5

#### Option A — Browser Web UI (1-Click Upload, Recommended)

1. Open `http://<ps5-ip>:8787` (fallback port `8788`) from your PC, phone, or PS5 browser.
2. Go to the **Upscaler & FG** tab and click **FSR 3.1.6 Ultra** (`fsr4_full`) — or **FSR 3.1.6 Sharp** (`fsr31_sharp`) if you want a second preset slot.
3. Click **Upload FSR 4 INT8 Pack (129 KiB)** to open the BYO Pack Manager with Pack ID pre-filled (`fsr4_full`).
4. Click **Choose & Upload Files** and select `./fsr4_full/weights.bin` (`131,936 B` / `129 KiB`). Prism5 automatically detects the `FSR4P501` header and auto-generates `manifest.ini` for you.
5. Confirm the status pill switches to **Ready: FSR 4 INT8**.
6. Click **Apply & Save Live**. Once the game is running and dispatching frames, confirm the active upscaler badge changes to **FSR 4 INT8 (BYO)** (and pill shows **Active: FSR 4 INT8**).

#### Option B — Manual FTP Upload

Copy both `weights.bin` and `manifest.ini` from `./fsr4_full/` into:

- `/data/prism5/backends/fsr4_full/` (for the **FSR 3.1.6 Ultra** slot), and/or
- `/data/prism5/backends/fsr31_sharp/` (for the **FSR 3.1.6 Sharp** slot — e.g. a second preset like `performance` or `balanced`)

Then click **Refresh Packs** in `:8787`, select the slot, and click **Apply & Save Live**.

---

## 2. DLSS 4 Preset K (`dlss_k` via `countervolts/d4r`)

Prism5 includes a clean-room RDNA2 Vulkan 1.1 Wave32 Swin Transformer engine (`opti_d4rk_*`) compatible with `countervolts/d4r` Preset K `k-model` files. No NVIDIA binaries, weights, or LUTs are shipped in Prism5.

### Step 1 — Prepare `k-model` Locally (Linux / Bazzite + CUDA or ROCm/ZLUDA)

1. Follow upstream [`countervolts/d4r`](https://github.com/countervolts/d4r) on a **Linux PC or Bazzite / SteamOS (Distrobox)** equipped with either:
   - an **NVIDIA GPU (CUDA)**, or
   - an **AMD GPU (ROCm + ZLUDA)**.
   > **Platform limitation:** Windows-only environments and PSWloader **cannot** run the ROCm/CUDA conversion toolchain required for Step 1. Once Step 1 produces your local `k-model/` folder, Step 2 works on any OS (Windows, Linux/Bazzite, or macOS).
2. Using your own locally obtained files, generate the `k-model/` directory containing these 3 files:
   - `offsets.bin` (`4,768 B`)
   - `weights.bin`
   - `lut.bin`

### Step 2 — Upload or Pack (Any OS: Windows, Linux/Bazzite, macOS)

#### Option A — Direct Raw 3-File Upload in `:8787` (Easiest)

1. Open `http://<ps5-ip>:8787` -> **Upscaler & FG** -> click **DLSS (BYO)** -> select **Preset K · d4r Transformer** (`dlss_k`).
2. Click **Upload Pack in BYO Manager** (Pack ID auto-fills to `dlss_k`).
3. Click **Choose & Upload Files** and select all 3 raw files (`offsets.bin`, `weights.bin`, `lut.bin`) at once — or copy all 3 via FTP to `/data/prism5/backends/dlss_k/`.

#### Option B — Pack into a Single `D4RKP501` Container (`weights.bin` + `manifest.ini`)

**Linux / Bazzite / macOS (`bash` / `zsh`):**

```bash
python3 scripts/pack_dlss_byo.py --preset k --d4r-model /path/to/k-model --out ./dlss_k
```

**Windows (`PowerShell`):**

```powershell
python scripts\pack_dlss_byo.py --preset k --d4r-model C:\path\to\k-model --out .\dlss_k
```

Then upload `./dlss_k/manifest.ini` + `./dlss_k/weights.bin` in `:8787` under Pack ID `dlss_k` (or copy via FTP to `/data/prism5/backends/dlss_k/`).

### Step 3 — Activate on PS5

In `:8787` -> **Upscaler & FG**, select **DLSS (BYO)** -> **Preset K · d4r Transformer**, then click **Apply & Save Live**.

> **Base PS5 Performance & VRAM Note:** Preset K (`dlss_k`) is a full 11-layer RDNA2 Swin Transformer taking **`~18–24 ms @ 4K`** (`~9–12 ms @ 1440p`) and **`~217 MiB @ 1440p` / `~471 MiB @ 4K`** of VRAM. On memory-tight Base PS5 titles, Prism5 automatically falls back to built-in **FSR 3.1.6** rather than crashing if Direct Memory is insufficient.

---

## 3. DLSS Preset E (`dlss_e` — Custom ML v2 CNN)

Preset E uses Prism5's lightweight 24-step Wave32 CNN encoder-decoder (`cnn_e`), designed for lower Base PS5 frame times (`~4–9 ms`). You supply your own compatible weights in `.safetensors`, `.npy` directory (`--npy-dir`), or raw little-endian FP16 (`--raw-fp16`) format.

### Step 1 — Pack Locally (Any OS, Python 3 Stdlib Only)

**Linux / Bazzite / macOS (`bash` / `zsh`):**

```bash
# From a .safetensors checkpoint (F16 / F32 / BF16 -> packed FP16):
python3 scripts/pack_dlss_byo.py --preset e --safetensors /path/to/model.safetensors --out ./dlss_e

# Alternative inputs:
# python3 scripts/pack_dlss_byo.py --preset e --npy-dir /path/to/npy_tensors --out ./dlss_e
# python3 scripts/pack_dlss_byo.py --preset e --raw-fp16 /path/to/weights_fp16.bin --out ./dlss_e
```

**Windows (`PowerShell`):**

```powershell
# From a .safetensors checkpoint (F16 / F32 / BF16 -> packed FP16):
python scripts\pack_dlss_byo.py --preset e --safetensors C:\path\to\model.safetensors --out .\dlss_e

# Alternative inputs:
# python scripts\pack_dlss_byo.py --preset e --npy-dir C:\path\to\npy_tensors --out .\dlss_e
# python scripts\pack_dlss_byo.py --preset e --raw-fp16 C:\path\to\weights_fp16.bin --out .\dlss_e
```

*(Optional: adjust `--max-render-w` / `--max-render-h` if your target game renders above `1280x720` internal resolution.)*

### Step 2 — Upload & Activate on PS5

1. Open `http://<ps5-ip>:8787` -> **Upscaler & FG** -> **DLSS (BYO)** -> **Preset E · CNN (Fast)**.
2. Click **Upload Pack in BYO Manager** (Pack ID `dlss_e`), then upload both `manifest.ini` and `weights.bin` (or copy via FTP to `/data/prism5/backends/dlss_e/`).
3. Click **Apply & Save Live**.

---

## 4. Verification, FTP Paths & Troubleshooting

### Verify Packs Offline Before Uploading (`--inspect`)

Validate headers, FNV-1a / tensor bounds, manifest syntax, and Base PS5 VRAM estimates before transferring anything to the console:

```bash
# Verify a packed AMD FSR 4 INT8 weights.bin (checks FSR4P501 header, 14 passes, FNV-1a checksum):
python3 scripts/pack_fsr4_byo.py --inspect ./fsr4_full/weights.bin

# Verify a DLSS Preset K pack directory (packed D4RKP501 or raw 3-file k-model):
python3 scripts/pack_dlss_byo.py --inspect ./dlss_k

# Verify a DLSS Preset E pack directory:
python3 scripts/pack_dlss_byo.py --inspect ./dlss_e
```

### Zero-Weight Self-Tests (No AMD/NVIDIA Files Needed)

Confirm your local Python 3 environment and packer scripts work end-to-end without downloading any external model files:

```bash
python3 scripts/pack_fsr4_byo.py --synth --dry-run
python3 scripts/pack_dlss_byo.py --preset k --d4r-synth --dry-run
python3 scripts/pack_dlss_byo.py --preset e --dry-run
```

*(On Windows PowerShell, replace `python3` with `python` and `/` with `\`.)*

### PS5 FTP Directory Layout

| Slot / Upscaler | PS5 Path | Expected Files |
|---|---|---|
| FSR 4 INT8 (Ultra slot) | `/data/prism5/backends/fsr4_full/` | `weights.bin` (`131,936 B`) + `manifest.ini` |
| FSR 4 INT8 (Sharp slot) | `/data/prism5/backends/fsr31_sharp/` | `weights.bin` (`131,936 B`) + `manifest.ini` |
| DLSS Preset K (`d4r`) | `/data/prism5/backends/dlss_k/` | `offsets.bin` + `weights.bin` + `lut.bin` *(raw)* **or** `manifest.ini` + `weights.bin` *(packed)* |
| DLSS Preset E (CNN) | `/data/prism5/backends/dlss_e/` | `manifest.ini` + `weights.bin` |

### Troubleshooting

- **Base PS5 Direct Memory (DMEM) is tight (e.g. heavy open-world titles):**
  - Test **FSR 4 INT8** or **DLSS (BYO)** with **Frame Generation = OFF** first so the GPU module has maximum free DMEM for pipeline compilation and intermediate neural buffers.
  - Keep **Auto-Disable FG on Low Base PS5 VRAM** enabled. If free DMEM is too low for a neural pack, Prism5 automatically falls back to built-in **FSR 3.1.6** rather than crashing the game.
- **Instant recovery to native game upscaling:**
  - Click **Safe Reset (OFF)** in the top bar of `http://<ps5-ip>:8787` at any time to immediately switch both the upscaler and Frame Generation back to `OFF` (original game pass-through).
- **Inspecting pack load status or filing a bug report:**
  - Open the **Logs & Report** tab in `:8787` to view per-stage pack loader messages (validation, pipeline compilation, VRAM allocation, or fallback reason).
  - Click **Download Report (.json)** to save `prism5-report.json` with full hardware, DMEM, backend, and log diagnostics.
