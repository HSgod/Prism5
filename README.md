<p align="center">
  <img src="docs/banner.jpg" alt="Prism5 — Upscaling and frame generation for PS5 and PS5 Pro" width="100%">
</p>

<p align="center">
  <a href="https://discord.gg/Gv3dtgbc8"><img src="https://img.shields.io/badge/Discord-Join%20for%20Test%20Builds%20%26%20Progress-5865F2?logo=discord&amp;logoColor=white" alt="Join the Prism5 Discord for test builds and updates"></a>
  <a href="https://ko-fi.com/hsgod"><img src="https://img.shields.io/badge/Ko--fi-Support%20Prism5-FF5E5B?logo=kofi&amp;logoColor=white" alt="Support Prism5 on Ko-fi"></a>
</p>

**Prism5** brings upscaling and frame generation to jailbroken PS5 and PS5 Pro consoles. Run one ELF, launch a game and tune the image from a phone or PC. You can try frame generation while keeping the game's original rendering settings.

> **Current alpha** · Get test builds in [Discord announcements](https://discord.gg/Gv3dtgbc8). Check **#games-list** for community results. A game can support frame generation even when upscaling has issues.
>
> **Planned public alpha 0.2.0** · We plan to publish the source code and a standalone ELF here after compatibility testing. Public downloads and source contributions will open with that release.

## Quick start

1. Download the versioned `prism5-<build>.elf` from Discord. Keep the filename so you can identify the build later.
2. Run the ELF with Payload Manager on your console, then launch the game.
3. On the same local network, open `http://<PS5-IP>:8787` in a browser. Use the port shown by Prism5 if it differs.
4. For a first test, leave **Upscaler** off, select **FSR 3.1 FG** at **2x** and press **Apply**. Check **Real** and **Gen** during gameplay. Use **Safe Reset (OFF)** to turn the effects off.

## Features in the Discord alpha

| Feature | What you can do |
| --- | --- |
| Frame generation | Try **FSR 3.1 FG** at 2x or 3x using optical flow. **MOTION** at 2x appears with compatible game profiles that supply motion vectors and depth. |
| Frame pacing | Tune **Anti-Lag**, **HUD Protection** and **Force 120 Hz**. FSR FG also offers **Low Latency** and experimental **Adaptive FG** at 120 Hz. |
| Upscaling | Choose **FSR 3.1.6**, **FSR 3.1.6 Sharp** or **FSR 4**. Native **PSSR** requires a PS5 Pro and a compatible game. |
| Model packs | Supply your own compatible weights for **FSR 4 INT8** or **DLSS (BYO) Preset E / K**. Custom ML v2 packs use `manifest.ini` and `weights.bin`. |
| Image controls | Adjust RCAS sharpening and color grading, or use split-screen comparison. Experimental **1800p reconstruction** targets 4K output with FSR 4 INT8. |
| Game profiles | Prism5 detects the title automatically. Compatibility rules can target a particular game version and console model. Most players can start without editing an INI file. |
| Memory and Rest Mode | Prism5 adjusts its memory budget for PS5 and PS5 Pro, can fall back to original frames when memory runs low and pauses GPU work for Rest Mode. |
| Diagnostics | Check active modes, frame times, memory and generated frames in the Web UI. **Run Frame Probe** is an optional diagnostic tool. |

**Reading the FPS counter** · 30 Real + 30 Gen means 60 displayed frames per second. The game still renders 30. Compare Real FPS with effects off in the same scene, especially if controls feel slower. A 120 Hz display alone does not guarantee 120 FPS.

## In development for 0.2.0

- **LSFG 4** · An optional 2x/3x generator that uses finished game frames independently of the upscaler. The initial integration accepts a 3840 × 2160 game buffer and the 50% flow pack (`lsfg4.ngp`) made with [Swordpdf's builder](https://swordpdf.github.io/ps5-fgng/builder/) from your own copy of Lossless Scaling. HUD Protection is unavailable in this mode. Console testing is pending.
- **FSR 4 INT8 on base PS5** · Shader changes target lower GPU cost while preserving image quality. Performance gains still need measurements on hardware.
- **Firmware 14.xx** · Build support is being tested for 14.00, 14.10, 14.20, 14.22, 14.23, 14.40 and 14.42. Gameplay compatibility needs separate confirmation on each firmware.

## Help us test more games

Share successful sessions in **#games-working** and problems in **#bugreports** on [Discord](https://discord.gg/Gv3dtgbc8). Include your console model, firmware, game version, ELF filename and display refresh rate. Tell us which features worked during gameplay and what changed when you turned them off.

For a freeze or crash, save **Report (.json)** before retrying if the Web UI is still available. Review it for private information before sharing. Leave out game files, DLLs, model weights and generated packs.

## Credits

Prism5 (`GPL-3.0-or-later`) builds on **[HSgod/ViceTuner](https://github.com/HSgod/ViceTuner)** (`GPL-3.0-or-later`, clean-room FSR 3.1.6 & BYO FSR 4 INT8 pipelines, 120 Hz FG pacer, `PT_SCE_RELRO` loader, and scanout co-existence) together with open-source PS5 homebrew and graphics projects.

- **Mihawk-99** (`libps5vk` / `PS5_Mesa`, `GPL-3.0`) for the PS5 Vulkan 1.1 / PM4 compute driver, and **BlackBearReloaded** (`ps5-native-tool`, `GPL-3.0`) for SCE dynamic module linking.
- **[windystrife (`ps5-vicefx`)](https://github.com/windystrife/ps5-vicefx)** (`GPL-3.0`) for PM4 `WAIT_REG_MEM` safety walking, inline DCB ring / Auto-Probe patterns, flip-pacer / HDR10 patterns, and SCE ELF64 loader/prebuilt archive patterns.
- **[Swordpdf & contributors (`ps5-mvfg`)](https://github.com/Swordpdf/ps5-fgng/tree/v0.9)** (`GPL-3.0`) for resident payload architecture, Base/Pro Direct Memory detection, `-1 GiB` diet, `MOTION` FG, and Anti-Lag pacing.
- **[Lilpez & melon0918 (`LPZ-Framegen`)](https://github.com/Lilpez/LPZ-Framegen)** (`GPL-3.0`) for Rest-Mode safety guards and `.eh_frame` code-cave allocation.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`) for FSR 3.1.6 / FSR 3.1 Optical Flow & Frame Interpolation, RCAS, and clean-room FSR 4 INT8 U-Net architecture (BYO weights only).
- **[countervolts (`d4r`)](https://github.com/countervolts/d4r)** (`GPL-3.0-only`) for the Preset K RDNA2 Vulkan 1.1 Transformer engine (BYO weights only), **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`) for Wave32 software-MMA Custom ML inspiration, and **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** (`GPL-3.0`) / **Mesa** (`MIT`) / **Khronos Group** (`Apache-2.0`) for SDK, Vulkan, and GFX10/PM4 headers.
- **[Swordpdf and the FGNG contributors](https://github.com/Swordpdf/ps5-fgng/tree/818e3108fc49ed38324f4fdb3623a7db08ff30a0)** (`GPL-3.0-or-later`) for the graph pack format, GPU command generation, runtime and browser builder used by the experimental LSFG 4 integration.

## License

Planned public release under **GPL-3.0-or-later**. Ships zero proprietary or Windows binaries (no `Lossless.dll`, no Sony SDK blobs, no NVIDIA binaries, no bundled weights).
