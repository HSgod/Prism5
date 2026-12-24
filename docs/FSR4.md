# FSR 4 INT8: Base PS5 optimization notes

This document tracks the clean-room FSR 4 INT8 (`FSR4P501` / `fsr4_i8`) path.
No model weights, operators, presets, UI options, or output semantics are changed
by these optimizations; existing config/API flags (`fsr_int8_optimized`,
`reconstruct_1800`, exposure, RCAS, FG) are preserved. `fsr_int8_optimized`
(UBO `_reserved_fsr` bit 0) now only gates the remaining padded-subpixel CT2D
skip described below, because the reset and padded-cell optimizations are
unconditional.

## Changes in the optimization cycle

1. **P0 PRE (`opti_fsr4i8_pre.comp`)**
   - The 2x2 input-upscale loop and 3x3 depth-dilation loop are expanded in the
     exact original tap/accumulation order, with the uniform `use_lds` branch
     moved outside the tap sequence. This removes per-tap loop control and
     uniform branch checks while preserving arithmetic order.
   - On history reset (`ubo.reset != 0`) the previous history is not used, so
     depth/MV reads are skipped for all modes (not only the optional optimized
     mode). Output is identical: history starts from the current upscaled color.
   - Padded cells exit after the cooperative-load barrier (all barriers complete;
     padded cells have no stores).

2. **P13 POST (`opti_fsr4i8_post.comp`)**
   - The 3x3 anisotropic Gaussian loop now has separate LDS-color and full-
     precision fallback branches instead of checking `use_lds_color` on every
     tap. Tap order and expressions are unchanged.
   - Padded cells exit after the final shared-memory barrier, before the CT2D
     and Gaussian work; all output lanes remain unchanged. This replaces the
     previous cell-level use of `fsr_int8_optimized`.
   - **Remaining scope of `fsr_int8_optimized`:** the flag only controls the
     early skip of the two CT2D 16->8 `mac8_contig` blocks for padded subpixels
     (`px >= out_w || py >= out_h`) in the 2x2 output loop. After the always-on
     cell exit, this is reachable only when output width or height is not a
     multiple of 8, because the engine pads to `w_pad`/`h_pad` multiples of 8
     (`2*w1 = w_pad`, `2*h1 = h_pad`). Standard outputs (1920x1080, 2560x1440,
     3200x1800, 3840x2160) have no padded subpixels, so the flag is a no-op
     there; even DRS targets such as 1366x768 (1536 padded subpixels) and
     1600x900 (6400 padded subpixels) do exercise it. Off = Standard still
     computes those subpixels and then skips their stores; On = Optimized skips
     the CT2D MAC work too. The host test locks this reachability math.

3. **FNB / FNB_CT2D (`opti_fsr4i8_fnb.comp`, `opti_fsr4i8_fnb_ct2d.comp`)**
   - Residual low-half scratch reads are deferred until Stage 3, shortening their
     VGPR live range across the Stage 2 expand loop.
   - For C=32 the 16 activation uints per lane are placed at `s_buf[512..1023]`,
     disjoint from the C=32 halo (`s_buf[0..479]`). The Stage 2/3 barrier is
     therefore skipped for C=32; C=64 still reuses the halo region and keeps the
     barrier.
   - For C=32, Stage 2 pre-unpacks the two 16-channel inputs from INT8 to FP16
     once per lane instead of repeating the conversion in every activation
     group (4 groups); the weight/accumulation order is unchanged.
   - Stage 3 computes two 16-channel output groups per pass and shares each
     LDS u8 load/decode between them. Each output filter receives the same
     operands in the same k-order as before (bit-identical accumulation order);
     this trades 16 additional accumulator VGPRs for half the LDS decode work.
     C=32 and C=64 weight/bias/residual slot mapping is covered by a host test.

4. **RCAS 1800p double scaling (`third_party/shaders/opti_rcas.comp`)**
   - The optional 1800p-to-2160p reconstruction branch now cooperatively caches
     the workgroup's bounded (`<=10x10`, at most 200 uint = 800 B) packed-RGBA16F
     history patch in LDS. Each 8x8 workgroup previously issued up to 1024
     `texelFetch` loads; the cache loads at most 100 patch texels once.
   - History images are RGBA16F, so pack/unpack is exact for finite values; the
     direct 4x4 Catmull-Rom fallback and all normal RCAS/sharpening/grade/split
     paths are unchanged. The 1800p path is optimized, not globally skipped.

5. **Backend (`src/gpu/backends_upscale.c`)**
   - `opti_exp.comp` is omitted (dispatch and its inter-pass barrier) only for
     FSR4 with fixed exposure and color grade disabled; in that configuration
     no shader reads `exp_img`. Auto/step/game exposure, color grade, ML, D3RK,
     and FSR 3.1 behavior are unchanged.
   - `opti_gpu_fsr4i8_exp_pass_needed()` exposes the exact decision for host tests.

## Host validation

- Shaders compiled and validated locally with glslang 16.7.0 (`GLSL -> SPIR-V
  Vulkan 1.1`, `--spirv-val`) including `opti_fsr4i8_*` and `opti_rcas.comp`.
  Static `-Os` SPIR-V loop count for PRE drops 6 -> 2 (the two rewritten tap
  loops are gone); RCAS gains one barrier for the cooperative LDS patch.
  Pre-`spirv-opt` SPIR-V sizes (bytes): PRE 37848 -> 47888, POST 62148 ->
  63284, FNB 100312 -> 126692, FNB_CT2D 154336 -> 180112, RCAS 26920 -> 32140
  (`spirv-opt -Os --strip-debug` runs in CI; these are not post-opt sizes).
- Host tests (`tests/host/test_custom_ml_v2.c`):
  - `test_fsr4i8_shader_opt_equivalence`: CPU reference checks that the P0
    4-tap hoisted/unrolled expression matches the loop reference bit-for-bit;
    all 480x270 RCAS 1800p workgroups fit the 10x10 LDS patch, cached 4x4
    Catmull-Rom matches direct `texelFetch` bit-for-bit on edge/corner/center
    workgroups; FNB Stage 3 paired-output weight/bias/residual slot mapping
    matches the old 16-channel loop for C=32 and C=64.
  - `test_fsr4i8_engine_and_byo_packer`: existing engine/packer/backend checks,
    fixed/auto/game exposure pass-helper checks, and combined FSR4-i8 +
    FG OFF/x2/x3 toggle checks (upscaler state/build ID stay live while FG is
    off, x2, x3, and off again).
  - `test_fsr4_recon_1800_slot_guard`: existing 1800p boundary/slot checks.
- Local validation was Windows host using Zig and a focused harness; Linux
  `-Wall -Wextra -Werror` object compilation of changed sources/tests passes.
  No host frame-time measurement is claimed.

## PS5 results

- Proper A/B comparison for measurements is the branch's direct parent
  `fc4b3c5` vs this branch (same base). The owner's SH2 run on `e4da146`
  (24.47 real FPS, 11.625 ms upscaler, 1.641 ms FG, 14 stages) is historical
  context only, not the parent baseline.
- This optimization cycle has **not** been benchmarked on PS5 hardware yet.
  Host static/equivalence results are separate from device results; no FPS or
  millisecond claim is made for the new build. Console measurements are needed
  for SH2 Base (`fc4b3c5` vs this branch) on both normal 4K output and
  `reconstruct_1800`, with exposure fixed/auto, RCAS off/on, and FG OFF/x2/x3.
- Watch specifically for the paired FNB Stage 3 accumulator register pressure
  (VGPR occupancy) and confirm image equality against the reference build on
  Base PS5 before treating it as a win. The RCAS 1800p LDS cache and P0/POST
  branch/loop changes preserve output order; verify edge/corner pixels and
  history-reset frames on hardware.
