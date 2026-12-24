# Prism5 credits



Prism5 (`GPL-3.0-or-later`) builds on **[HSgod/ViceTuner](https://github.com/HSgod/ViceTuner)** (`GPL-3.0-or-later`, clean-room FSR 3.1.6 & BYO FSR 4 INT8 pipelines, 120 Hz FG pacer, `PT_SCE_RELRO` loader, and scanout co-existence) together with open-source PS5 homebrew and graphics projects:

- **Mihawk-99** (`libps5vk` / `PS5_Mesa`, `GPL-3.0`) for the PS5 Vulkan 1.1 / PM4 compute driver, and **BlackBearReloaded** (`ps5-native-tool`, `GPL-3.0`) for SCE dynamic module linking.
- **[windystrife (`ps5-vicefx`)](https://github.com/windystrife/ps5-vicefx)** (`GPL-3.0`) for PM4 `WAIT_REG_MEM` safety walking, inline DCB ring / Auto-Probe patterns, flip-pacer / HDR10 patterns, and SCE ELF64 loader/prebuilt archive patterns.
- **[Swordpdf & contributors (`ps5-mvfg`)](https://github.com/Swordpdf/ps5-fgng/tree/v0.9)** (`GPL-3.0`) for resident payload architecture, Base/Pro Direct Memory detection, `-1 GiB` diet, `MOTION` FG, and Anti-Lag pacing; **[Lilpez & melon0918 (`LPZ-Framegen`)](https://github.com/Lilpez/LPZ-Framegen)** (`GPL-3.0`) for Rest-Mode safety guards and `.eh_frame` code-cave allocation.
- **[Swordpdf and the FGNG contributors](https://github.com/Swordpdf/ps5-fgng/tree/818e3108fc49ed38324f4fdb3623a7db08ff30a0)** (`GPL-3.0-or-later`) for the graph pack format, GPU command generation, runtime and browser builder used by the experimental LSFG 4 integration.
- **[AMD FidelityFX SDK](https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK)** (`MIT`) for FSR 3.1.6 / FSR 3.1 Optical Flow & Frame Interpolation, RCAS, and clean-room FSR 4 INT8 U-Net architecture (BYO weights only).
- **[countervolts (`d4r`)](https://github.com/countervolts/d4r)** (`GPL-3.0-only`) for the Preset K RDNA2 Vulkan 1.1 Transformer engine (BYO weights only), **[FireBurn (`UniversalScalers-Vulkan`)](https://github.com/FireBurn/UniversalScalers-Vulkan)** (`MIT`) for Wave32 software-MMA Custom ML inspiration, and **[ps5-payload-dev](https://github.com/ps5-payload-dev/sdk)** (`GPL-3.0`) / **Mesa** (`MIT`) / **Khronos Group** (`Apache-2.0`) for SDK, Vulkan, and GFX10/PM4 headers.



[FGNG source and modifications](third_party/ps5-fgng/README.md) · [GPU dependencies](third_party/ps5vk/README.md) · [Shader provenance](third_party/shaders/README.md)
