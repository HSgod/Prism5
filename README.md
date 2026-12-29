<p align="center">
  <img src="docs/banner.jpg" alt="Prism5 — Universal PS5 Upscaler &amp; Frame Generation" width="100%">
</p>

<p align="center">
  <a href="https://discord.gg/Gv3dtgbc8"><img src="https://img.shields.io/badge/Discord-Join%20for%20Test%20Builds%20%26%20Progress-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://ko-fi.com/hsgod"><img src="https://img.shields.io/badge/Ko--fi-Support%20Prism5-FF5E5B?logo=kofi&amp;logoColor=white" alt="Support Prism5 on Ko-fi"></a>
</p>

Universal upscaler and open-source frame-generation bridge for jailbroken PlayStation 5 and PS5 Pro consoles. Ships as a single standalone `prism5.elf` containing the resident daemon, an embedded in-process `libps5vk` GPU module, and a `:8787` browser configurator — with zero proprietary or Windows binaries.

> ❗ **[Prism5 v0.2.0 Public Alpha](https://github.com/HSgod/Prism5/releases/tag/v0.2.0-alpha.8368aac)** · Build `8368aac`. Save your progress before testing. See [known issues](KNOWN_ISSUES.md) and [Discord](https://discord.gg/Gv3dtgbc8) for compatibility reports.

## Quick start

1. Download `prism5-8368aac.elf` from the release assets. Run it with Payload Manager before launching the game.
2. On the same trusted local network, open `http://<PS5-IP>:8787`. Keep this port off the public internet.
3. Start with the upscaler off and FSR 3.1 FG at 2x. Press **Apply** and check **Real** and **Gen** during gameplay. **Safe Reset (OFF)** disables the effects.
4. See [model setup](SETUP.md) and [LSFG 4 pack requirements](docs/LSFG4.md) for optional packs.

## Features

- **Upscaling Technologies:** Built-in **AMD FSR 3.1.6**, **FSR 3.1.6 Sharp**, **Sony PSSR** (PS5 Pro), clean-room **AMD FSR 4 INT8** (`FSR4P501`, BYO weights), **DLSS Preset E** (CNN, BYO weights), **DLSS Preset K** (`d4r` RDNA2 Vulkan 1.1 Transformer, BYO weights), and pluggable **Custom ML v2** (`manifest.ini` + `weights.bin`), plus **RCAS** sharpening, **Color Grading**, and **Split-Screen Compare**.
- **FSR 4 INT8** supports full-resolution reconstruction or optional **1800p reconstruction** for 4K output. Shader optimizations for base PS5 run automatically. The **Optimized** execution mode additionally skips padded subpixels for output dimensions that are not multiples of eight.
- **Frame Generation Technologies:** Universal 4K HDR `x2`/`x3` **AMD FSR 3.1 Optical Flow + Frame Interpolation** (`480x270` flow refinement, automatic HUD/UI protection, Anti-Lag, 120 Hz VRR pacing, `Force 120 Hz` with `sceVideoOutConfigureOutput` guard) and conditional 3D motion-vector + depth **MOTION FG** (`x2`), plus ViceTuner co-existence.
- **Low Latency** skips late generated frames sooner. **Adaptive FG** starts at `x2` and adjusts the multiplier at 120 Hz. Both options apply to FSR 3.1 FG.
- **Lossless Scaling Frame Generation 4 (LSFG 4)** generates frames at `x2` or `x3` from two completed game frames, independently of the upscaler. Use a 1080p, 1440p or 4K pack matching the game buffer (25% to 100% Flow Scale) at `/data/prism5/lsfg4.ngp`. Build the pack with [Swordpdf's builder](https://swordpdf.github.io/ps5-fgng/builder/) using your own copy of Lossless Scaling. HUD Protection is unavailable in this mode.
- **Zero-INI Engine & PM4 Auto-Detection:** Automatic title/engine discovery (`UE5`, `UE4`, `RAGE9`, `REEngine`, etc.) via `param.json`, XOM-safe VMA scanning, universal `dynsec` PLTGOT hooking (`pssr_got`, `fsr2_sigscan`, `ue_cvar` DRS), and cached live RDNA2 PM4/DCB Auto-Probe & UE5 TSR splicing (`ACB` strictly read-only).
- **Game compatibility profiles** automatically apply targeted rules by title ID, game version and console model. Other games keep the default auto-detection path.
- **PS5 Base & Pro Runtime Safety:** Adaptive Base (~12.15 GiB) vs Pro (~13.33 GiB) Direct Memory budgeting, automatic `-1 GiB` memory diet, graceful OOM fallback, Rest-Mode GPU drain, and byte-verified patching (tested live through FW 13.60). The build toolchain also supports FW 14.00, 14.10, 14.20, 14.22, 14.23, 14.40 and 14.42. Hardware validation for these versions is pending.

## Building and contributing

See [build instructions](CONTRIBUTING.md), [game profiles](GAME_SUPPORT.md) and [firmware coverage](docs/FW14.md). We welcome fixes, new profiles and compatibility reports.

## Credits

Prism5 (`GPL-3.0-or-later`) builds on **[HSgod/ViceTuner](https://github.com/HSgod/ViceTuner)** (`GPL-3.0-or-later`, clean-room FSR 3.1.6 & BYO FSR 4 INT8 pipelines, 120 Hz FG pacer, `PT_SCE_RELRO` loader, and scanout co-existence) together with open-source PS5 homebrew and graphics projects:

- **Douglas Fernandes da Silva** for the game compatibility patches, FSR 3.1 FG image improvements and PS5 testing that informed build 5783246.
- **Mihawk-99** (`libps5vk` / `PS5_Mesa`, `GPL-3.0`) for the PS5 Vulkan 1.1 / PM4 compute driver, and **BlackBearReloaded** (`ps5-native-tool`, `GPL-3.0`) for SCE dynamic module linking.
- **[windystrife (`ps5-vicefx`)](https://github.com/windystrife/ps5-vicefx)** (`GPL-3.0`) for PM4 `WAIT_REG_MEM` safety walking, inline DCB ring / Auto-Probe patterns, flip-pacer / HDR10 patterns, and SCE ELF64 loader/prebuilt archive patterns.
- **[Swordpdf & contributors (`ps5-mvfg`)](https://github.com/Swordpdf/ps5-fgng/tree/v0.9)** (`GPL-3.0`) for resident payload architecture, Base/Pro Direct Memory detection, `-1 GiB` diet, `MOTION` FG, and Anti-Lag pacing; **[Lilpez & melon0918 (`LPZ-Framegen`)](https://github.com/Lilpez/LPZ-Framegen)** (`GPL-3.0`) for Rest-Mode safety guards and `.eh_frame` code-cave allocation.
- **[Swordpdf and the FGNG contributors](https://github.com/Swordpdf/ps5-fgng/tree/818e3108fc49ed38324f4fdb3623a7db08ff30a0)** (`GPL-3.0-or-later`) for the graph pack format, GPU command generation, runtime and browser builder used by the experimental LSFG 4 integration.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`) for FSR 3.1.6 / FSR 3.1 Optical Flow & Frame Interpolation, RCAS, and clean-room FSR 4 INT8 U-Net architecture (BYO weights only).
- **[countervolts (`d4r`)](https://github.com/countervolts/d4r)** (`GPL-3.0-only`) for the Preset K RDNA2 Vulkan 1.1 Transformer engine (BYO weights only), **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`) for Wave32 software-MMA Custom ML inspiration, and **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** (`GPL-3.0`) / **Mesa** (`MIT`) / **Khronos Group** (`Apache-2.0`) for SDK, Vulkan, and GFX10/PM4 headers.

[FGNG source and modifications](third_party/ps5-fgng/README.md) · [GPU dependencies](third_party/ps5vk/README.md) · [Shader provenance](third_party/shaders/README.md)

## License

Released under **GPL-3.0-or-later**. Ships zero proprietary or Windows binaries (no `Lossless.dll`, no Sony SDK blobs, no NVIDIA binaries, no bundled weights).
