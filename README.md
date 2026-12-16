# Prism5

[![Discord](https://img.shields.io/badge/Discord-Join%20for%20Test%20Builds%20%26%20Progress-5865F2?logo=discord&logoColor=white)](https://discord.gg/Gv3dtgbc8)

Universal upscaler and open-source frame-generation bridge for jailbroken PlayStation 5 and PS5 Pro consoles.

> **Pre-Release Notice:** Prism5 is currently under active closed pre-release development and hardware testing. Full source code and standalone `prism5.elf` releases will be published publicly here under **GPL-3.0-or-later** once testing is complete.
>
> **Community & Test Builds:** Join our **[Discord server](https://discord.gg/Gv3dtgbc8)** to follow test builds, development updates, and live hardware test results.

## Planned Features

- **Single standalone `prism5.elf`** — resident daemon for Base PS5 and PS5 Pro with an embedded `libps5vk` in-process GPU module, game profiles, and zero proprietary binaries.
- **Universal game adapters** — external/embedded INI game profiles, `libScePssr.sprx` GOT hooking on PS5 Pro, AMD FSR 2.x/3.x signature scanning, Unreal Engine 4/5 `IConsoleManager` DRS control, and read-only DCB/PM4 auto-probing.
- **Live upscaler switching** — switch between `OFF`, **AMD FSR 3.1**, **FSR4-SOLIZ LITE**, **FSR 4.1.2**, **Sony PSSR** (PS5 Pro), and bring-your-own **Custom ML v2** Vulkan FP16 compute packs (`/data/prism5/backends/`) plus **RCAS** sharpening.
- **Open-source Frame Generation** — **AMD FSR 3.1 FG** and **MOTION** frame generation with HDMI flip pacing, 120 Hz display negotiation, HUD protection, and Anti-Lag — 100% open source (`MIT` / `GPL-3.0`), with zero `Lossless.dll` or Windows binaries.
- **LAN & console browser UI (`:8787`)** — live FPS/GPU telemetry, one-click **Safe Reset (OFF)**, DRS scaling sliders, profile management, and diagnostic reports.
- **Hardware stability guards** — automatic Base PS5 vs PS5 Pro memory detection, `-1 GiB` memory diet and OOM fallback cascade, Rest Mode GPU fence draining, and byte-verified runtime patching.

## Credits

Prism5 builds on the work of the open-source PS5 homebrew and graphics community:

- **Mihawk-99** — `libps5vk` / `PS5_Mesa` (`GPL-3.0`)
- **[windystrife](https://github.com/windystrife/ps5-vicefx)** — `ps5-vicefx` (`GPL-3.0`)
- **[Swordpdf & contributors](https://github.com/Swordpdf/ps5-mvfg)** — `ps5-mvfg` (`GPL-3.0`)
- **[Lilpez & melon0918](https://github.com/Lilpez/LPZ-Framegen)** — `LPZ-Framegen` (`GPL-3.0`)
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`)
- **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`)
- **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** & **Mesa / Khronos Group**

## License

Planned public release under **GPL-3.0-or-later**. Ships zero proprietary or Windows binaries (no `Lossless.dll`, no Sony SDK blobs, no NVIDIA binaries).
