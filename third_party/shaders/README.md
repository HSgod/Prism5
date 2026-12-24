# Open-Source Compute Shaders (`third_party/shaders/`)

All shaders in this directory are 100% open-source (MIT / GPL-3.0-or-later), game-agnostic, pure FP32 (`wave32`-safe for `libpsbc` / AMD RDNA 2 on PS5), and contain zero proprietary binaries or `Lossless.dll` code.

| Shader | License | Attribution | Purpose |
|---|---|---|---|
| `opti_exp.comp` | `GPL-3.0-or-later` | Adapted from `windystrife/ps5-vicefx` (`f4_exp.comp`) | Single-workgroup GPU auto-exposure (smooth log-domain + stepped mode, zero `OpIsNan`/`OpIsInf`) |
| `opti_rcas.comp` | `GPL-3.0-or-later` (with MIT FidelityFX RCAS) | AMD FidelityFX SDK 2.4.0 (`7539ae8b`, MIT) & `windystrife/ps5-vicefx` (`f4_rcas.comp`) | Robust Contrast Adaptive Sharpening (RCAS, FSR 3.1.5+ non-negative clamp) + optional color grade + Split-Screen Compare |
| `opti_fsr31_prepare.comp` | `MIT` | AMD FidelityFX SDK 2.4.0 FSR 3.1.6 (`7539ae8b`, MIT) | Pass 1: DRS-safe normalized prep grid, streaming 3x3 reversed-Z depth MV dilation, perceptual luma & thin-feature confidence |
| `opti_fsr31_reactivity.comp` | `MIT` | AMD FidelityFX SDK 2.4.0 FSR 3.1.6 (`7539ae8b`, MIT) | Pass 2: 2x2 depth disocclusion, 4-tap MV divergence reactivity, multi-frame luma instability anti-shimmer & `UpdateAccumulation` |
| `opti_fsr31_upscale.comp` | `MIT` | AMD FidelityFX SDK 2.4.0 FSR 3.1.6 (`7539ae8b`, MIT) | Pass 3: 5-tap Catmull-Rom history, ratio-aware `Lanczos2ApproxSq` + deringing, anisotropic YCoCg ellipsoid rectification & thin-feature lock |
| `opti_fg_of_luma.comp` | `MIT` | AMD FidelityFX SDK Optical Flow (`7539ae8b`, MIT) via `Swordpdf/ps5-mvfg` | 480x270 `R8_UINT` perceptual luma pass for FSR 3.1 Optical Flow |
| `opti_fg_motion.comp` | `GPL-3.0-or-later` | Adapted from `Swordpdf/ps5-mvfg` | Universal bidirectional MV + depth frame interpolation with generic HUD protection |

## Compilation

Compiled automatically during CI (`scripts/build_shaders.sh`) via:
```bash
glslangValidator -V --target-env vulkan1.1 <shader.comp> -o <shader.spv>
spirv-val --target-env vulkan1.1 <shader.spv>
```
