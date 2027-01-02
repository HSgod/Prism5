<p align="center">
  <img src="docs/banner.jpg" alt="Prism5 — Universal PS5 Upscaler &amp; Frame Generation" width="100%">
</p>

<p align="center">
  <a href="https://discord.gg/HBsVrm6kc"><img src="https://img.shields.io/badge/Discord-Join%20for%20Test%20Builds%20%26%20Progress-5865F2?logo=discord&logoColor=white" alt="Discord"></a>
  <a href="https://ko-fi.com/hsgod"><img src="https://img.shields.io/badge/Ko--fi-Support%20Prism5-FF5E5B?logo=kofi&amp;logoColor=white" alt="Support Prism5 on Ko-fi"></a>
</p>

Prism5 brings frame generation and upscaling to compatible games on jailbroken PS5 and PS5 Pro consoles. Control both from a phone or computer while you play. You can keep the game's original image and turn on frame generation alone.

**[Download Prism5](https://github.com/HSgod/Prism5/releases)** &nbsp; / &nbsp; [Game support](GAME_SUPPORT.md) &nbsp; / &nbsp; [Known issues](KNOWN_ISSUES.md)

## Quick start

1. Download the `.elf` file from [Releases](https://github.com/HSgod/Prism5/releases) and load it with Payload Manager before starting your game.
2. On the same local network, open `http://<PS5-IP>:8787` in your browser. Keep this port off the public internet.
3. Start the game with both effects off. Once you can control your character, choose **FSR 3.1 FG**, select **2x** and press **Apply**. No extra files are required.

The dashboard shows the frame rate from the game (**Real**) and the extra frames Prism5 presents (**Gen**). If **Gen** stays at zero, check the status message. **Safe Reset (OFF)** turns both effects off.

## Frame generation

At **2x**, Prism5 aims to display one extra frame between each pair of game frames. At **3x**, it aims for two. Try 3x on a 120 Hz display if the game has enough free buffers.

- **FSR 3.1 FG** estimates motion from the image. HUD Protection helps keep interface elements stable. Anti-Lag and Low Latency help manage late frames. Adaptive FG can adjust the multiplier at 120 Hz.
- **LSFG 4** works with two completed game frames and runs independently of the upscaler. It supports 2x and 3x with a matching [LSFG pack](docs/LSFG4.md). HUD Protection is unavailable in this mode.
- **MOTION** uses the game's motion vectors and depth data to generate frames at 2x. It requires a compatible game profile.

<details>
<summary>Set up LSFG 4</summary>

Use your copy of Lossless Scaling with [Swordpdf's pack builder](https://swordpdf.github.io/ps5-fgng/builder/). Choose 1080p, 1440p or 4K to match the game's presentation buffer. This can differ from your display resolution. Flow Scale (25% to 100%) controls the resolution used to estimate motion.

Copy the pack to `/data/prism5/lsfg4.ngp` and restart the game.

</details>

## Upscaling

- **FSR 3.1.6** is built in. Choose **FSR 3.1.6 Sharp** if you prefer stronger sharpening.
- **PSSR** uses the game's native PSSR implementation on PS5 Pro, where available.
- **FSR 4 INT8** supports full-resolution reconstruction and an optional 1800p mode for 4K output. See the [FSR 4 guide](docs/FSR4.md).
- **DLSS Presets E and K** use separate model packs. See [model setup](SETUP.md) for the required files and Custom ML options.

FSR 4 and DLSS require your own model weights. Use **Split Compare** to inspect image quality and **GPU Timing** to check how much time the upscaler takes per frame.

## Game compatibility

Prism5 detects the game and selects a profile based on the title ID, game version and console model. Available effects can vary with the game's graphics mode. Save your progress before testing an unfamiliar setup.

[Game profiles](GAME_SUPPORT.md) &nbsp; / &nbsp; [Firmware coverage](docs/FW14.md)

## Building and contributing

We welcome new game profiles, fixes and compatibility reports. See the [build and contribution guide](CONTRIBUTING.md) to get started.

To report a problem, download **Report (.json)** while the game is still running. Include the game version, console model, firmware, graphics mode and steps to reproduce it. Review the report before sharing it on [Discord](https://discord.gg/HBsVrm6kc) or [GitHub Issues](https://github.com/HSgod/Prism5/issues).

## Credits

Prism5 (`GPL-3.0-or-later`) builds on **[HSgod/ViceTuner](https://github.com/HSgod/ViceTuner)** (`GPL-3.0-or-later`, clean-room FSR 3.1.6 & BYO FSR 4 INT8 pipelines, 120 Hz FG pacer, `PT_SCE_RELRO` loader, and scanout co-existence) together with open-source PS5 homebrew and graphics projects:

- **[Kuankuan Yang (fndmyyy)](https://github.com/fndmyyy)** for [Silent Hill 2 support and FSR 4 memory management](https://github.com/HSgod/Prism5/pull/6).
- **[Mateus Giordani](https://github.com/mateusgiordani)** for [FSR 3.1.6 and RCAS shader optimizations](https://github.com/HSgod/Prism5/pull/7).
- **Douglas Fernandes da Silva** for the game compatibility patches, FSR 3.1 FG image improvements and PS5 testing.
- **Mihawk-99** (`libps5vk` / `PS5_Mesa`, `GPL-3.0`) for the PS5 Vulkan 1.1 / PM4 compute driver, and **BlackBearReloaded** (`ps5-native-tool`, `GPL-3.0`) for SCE dynamic module linking.
- **[windystrife (`ps5-vicefx`)](https://github.com/windystrife/ps5-vicefx)** (`GPL-3.0`) for PM4 `WAIT_REG_MEM` safety walking, inline DCB ring / Auto-Probe patterns, flip-pacer / HDR10 patterns, and SCE ELF64 loader/prebuilt archive patterns.
- **[Swordpdf & contributors (`ps5-mvfg`)](https://github.com/Swordpdf/ps5-fgng/tree/v0.9)** (`GPL-3.0`) for resident payload architecture, Base/Pro Direct Memory detection, `-1 GiB` diet, `MOTION` FG, and Anti-Lag pacing; **[Lilpez & melon0918 (`LPZ-Framegen`)](https://github.com/Lilpez/LPZ-Framegen)** (`GPL-3.0`) for Rest-Mode safety guards and `.eh_frame` code-cave allocation.
- **[Swordpdf and the FGNG contributors](https://github.com/Swordpdf/ps5-fgng/tree/818e3108fc49ed38324f4fdb3623a7db08ff30a0)** (`GPL-3.0-or-later`) for the graph pack format, GPU command generation, runtime and browser builder used by the experimental LSFG 4 integration.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`) for FSR 3.1.6 / FSR 3.1 Optical Flow & Frame Interpolation, RCAS, and clean-room FSR 4 INT8 U-Net architecture (BYO weights only).
- **[countervolts (`d4r`)](https://github.com/countervolts/d4r)** (`GPL-3.0-only`) for the Preset K RDNA2 Vulkan 1.1 Transformer engine (BYO weights only), **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`) for Wave32 software-MMA Custom ML inspiration, and **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** (`GPL-3.0`) / **Mesa** (`MIT`) / **Khronos Group** (`Apache-2.0`) for SDK, Vulkan, and GFX10/PM4 headers.

[FGNG source and modifications](third_party/ps5-fgng/README.md) · [GPU dependencies](third_party/ps5vk/README.md) · [Shader provenance](third_party/shaders/README.md)

## License

Released under **GPL-3.0-or-later**. Ships zero proprietary or Windows binaries (no `Lossless.dll`, no Sony SDK blobs, no NVIDIA binaries, no bundled weights).
