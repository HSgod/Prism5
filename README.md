<p align="center">
  <img src="docs/banner.jpg" alt="Prism5 — Universal PS5 Upscaler &amp; Frame Generation" width="100%">
</p>

<p align="center">
  <a href="https://discord.gg/HBsVrm6kc"><img src="https://img.shields.io/badge/Discord-Join%20for%20Test%20Builds%20%26%20Progress-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://ko-fi.com/hsgod"><img src="https://img.shields.io/badge/Ko--fi-Support%20Prism5-FF5E5B?logo=kofi&amp;logoColor=white" alt="Support Prism5 on Ko-fi"></a>
</p>

Prism5 adds upscaling and frame generation to compatible games on jailbroken PS5 and PS5 Pro consoles. Load one ELF and adjust settings from a phone or computer on the same network.

> ? **[Download Prism5 v0.2.0 Alpha](https://github.com/HSgod/Prism5/releases/tag/v0.2.0-alpha.8368aac)** ? Save your progress before testing. Compatibility varies by game version, console and graphics mode. Check [known issues](KNOWN_ISSUES.md) and [game support](GAME_SUPPORT.md).

## Quick start

1. Download the `.elf` asset from the release above. Load it with Payload Manager before launching your game.
2. Open `http://<PS5-IP>:8787` on your local network. Keep the port off the public internet.
3. Leave **Upscaler** and **Frame Generation** off until you can control your character. Select **FSR 3.1 FG** and **2x**, then press **Apply**. This works without an extra model pack.
4. Check **Real** and **Gen** during gameplay. **Real** counts frames rendered by the game. **Gen** counts additional frames presented by Prism5. If **Gen** stays at zero, check the status message. **Safe Reset (OFF)** turns effects off.

## Choosing a mode

| Goal | Start with | Requirements and limits |
| --- | --- | --- |
| Smoother motion | FSR 3.1 FG at 2x | Try 3x on a 120 Hz display when the game has enough buffers. Anti-Lag and HUD Protection are available. |
| Frame generation from completed frames | LSFG 4 at 2x or 3x | Requires a matching pack. Works independently of the upscaler. HUD Protection is unavailable. |
| Frame generation using game motion vectors | MOTION at 2x | Requires a compatible game profile, motion vectors and depth. |
| Sharper image | FSR 3.1.6 or FSR 3.1.6 Sharp | Built in. Requires a compatible upscaling pass in the game. |
| Native PSSR | PSSR | PS5 Pro and a game with a compatible PSSR implementation. |
| Model-based upscaling | FSR 4 INT8 or DLSS Preset E / K | Supply your own weights. Check GPU timing because these modes can lower the game's frame rate. |

**LSFG 4 setup.** Build a pack with [Swordpdf's builder](https://swordpdf.github.io/ps5-fgng/builder/) using your copy of Lossless Scaling. Match the game's presentation buffer to 1080p, 1440p or 4K. Flow Scale (25?100%) controls motion estimation. Copy the file to `/data/prism5/lsfg4.ngp` and restart the game. See [pack requirements](docs/LSFG4.md).

**Advanced controls.** FSR 3.1 FG offers Low Latency and Adaptive FG at 120 Hz. FSR 4 supports 1800p reconstruction for 4K output. Use split comparison to check image quality. See [model setup and Custom ML](SETUP.md), [FSR 4](docs/FSR4.md) and [firmware coverage](docs/FW14.md).

## Source changes since v0.2.0 Alpha

The following changes are on `main` and are not included in the download above.

- [Silent Hill 2 and FSR 4](https://github.com/HSgod/Prism5/pull/6) ? Improved selection of the 4K output in Silent Hill 2 on base PS5 (`PPSA08709`, `01.007.000`). Updated FSR 4 memory estimates and split comparison for 1800p reconstruction.
- [FSR 3.1.6 shader changes](https://github.com/HSgod/Prism5/pull/7) ? Reduced register pressure in the upscaling and RCAS sharpening shaders.

HelixSR and QSSR are under investigation. Neither is available as a playable upscaler in this release.

## Building and contributing

See the [build instructions](CONTRIBUTING.md) and [game profiles](GAME_SUPPORT.md). Contributions and compatibility reports are welcome.

To report a problem, download **Report (.json)** while the game is still running. Include the game version, console model, firmware, graphics mode and steps to reproduce it. Review the report before sharing it on [Discord](https://discord.gg/HBsVrm6kc) or [GitHub Issues](https://github.com/HSgod/Prism5/issues).

## Credits

Prism5 (`GPL-3.0-or-later`) builds on **[HSgod/ViceTuner](https://github.com/HSgod/ViceTuner)** (`GPL-3.0-or-later`, clean-room FSR 3.1.6 & BYO FSR 4 INT8 pipelines, 120 Hz FG pacer, `PT_SCE_RELRO` loader, and scanout co-existence) together with open-source PS5 homebrew and graphics projects:

- **[Kuankuan Yang (fndmyyy)](https://github.com/fndmyyy)** for the Silent Hill 2 and FSR 4 changes in [#6](https://github.com/HSgod/Prism5/pull/6).
- **[Mateus Giordani](https://github.com/mateusgiordani)** for the FSR 3.1.6 and RCAS optimizations in [#7](https://github.com/HSgod/Prism5/pull/7).
- **Douglas Fernandes da Silva** for the game compatibility patches, FSR 3.1 FG image improvements and PS5 testing that informed the public alpha.
- **Mihawk-99** (`libps5vk` / `PS5_Mesa`, `GPL-3.0`) for the PS5 Vulkan 1.1 / PM4 compute driver, and **BlackBearReloaded** (`ps5-native-tool`, `GPL-3.0`) for SCE dynamic module linking.
- **[windystrife (`ps5-vicefx`)](https://github.com/windystrife/ps5-vicefx)** (`GPL-3.0`) for PM4 `WAIT_REG_MEM` safety walking, inline DCB ring / Auto-Probe patterns, flip-pacer / HDR10 patterns, and SCE ELF64 loader/prebuilt archive patterns.
- **[Swordpdf & contributors (`ps5-mvfg`)](https://github.com/Swordpdf/ps5-fgng/tree/v0.9)** (`GPL-3.0`) for resident payload architecture, Base/Pro Direct Memory detection, `-1 GiB` diet, `MOTION` FG, and Anti-Lag pacing; **[Lilpez & melon0918 (`LPZ-Framegen`)](https://github.com/Lilpez/LPZ-Framegen)** (`GPL-3.0`) for Rest-Mode safety guards and `.eh_frame` code-cave allocation.
- **[Swordpdf and the FGNG contributors](https://github.com/Swordpdf/ps5-fgng/tree/818e3108fc49ed38324f4fdb3623a7db08ff30a0)** (`GPL-3.0-or-later`) for the graph pack format, GPU command generation, runtime and browser builder used by the experimental LSFG 4 integration.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`) for FSR 3.1.6 / FSR 3.1 Optical Flow & Frame Interpolation, RCAS, and clean-room FSR 4 INT8 U-Net architecture (BYO weights only).
- **[countervolts (`d4r`)](https://github.com/countervolts/d4r)** (`GPL-3.0-only`) for the Preset K RDNA2 Vulkan 1.1 Transformer engine (BYO weights only), **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`) for Wave32 software-MMA Custom ML inspiration, and **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** (`GPL-3.0`) / **Mesa** (`MIT`) / **Khronos Group** (`Apache-2.0`) for SDK, Vulkan, and GFX10/PM4 headers.

[FGNG source and modifications](third_party/ps5-fgng/README.md) · [GPU dependencies](third_party/ps5vk/README.md) · [Shader provenance](third_party/shaders/README.md)

## License

Released under **GPL-3.0-or-later**. Ships zero proprietary or Windows binaries (no `Lossless.dll`, no Sony SDK blobs, no NVIDIA binaries, no bundled weights).
