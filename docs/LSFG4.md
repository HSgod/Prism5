# Optional LSFG 4 generator (verified graph packs)

Prism5 contains an optional, explicit **LSFG 4** frame-generation mode (`fg_mode = lsfg4`).
It does not bundle, download, or upload any Lossless Scaling binary, shader, or pack.
The user supplies one graph pack at:

```
/data/prism5/lsfg4.ngp
```

The pack is selected automatically from that path by SHA-256. There is no Flow Scale
slider or pack selector, and Prism5 never changes the game's resolution to make a pack
fit. The mode is independent of the active upscaler, motion vectors, and depth. It
consumes only the two ready post-tonemap swapchain frames, so it works with OFF,
FSR 3.1, FSR 4 INT8, PSSR, and any other scaler, and does not require a title profile
or 3D MV capture.

## Verified pack table and provenance

The local allow-list contains **228 verified packs**: 76 SHA-256 entries for each graph
frame size **3840x2160, 2560x1440, and 1920x1080**, covering every whole **Flow Scale
from 25% through 100%**. The table stores only the SHA-256, graph dimensions, and Flow
Scale; it contains no pack, DLL, or shader bytes and performs no network access at
runtime.

Pinned source:

- Manifest: <https://swordpdf.github.io/ps5-fgng/builder/lsfg4-data.js>
- Manifest SHA-256 (pinned 2026-12-29):
  `59adf06422deda24ea4cbc32c85ba2af96ba1cd56e2811da94939dc14e9eef79`
- Builder kit: `fgng-lsfg4-kit-2 (FGNG 1.0.0 release), with 2560x1440, 1920x1080
  and more flow scales added`
- Expected `Lossless.dll` build: Lossless Scaling with LSFG 4.0 from Steam,
  December 2026, file version 3.3.0.0, SHA-256
  `91bf76c28891de37b93ebf34c21b4f195da518a0a6f69e9f5dd642e04bb0d540`
- Builder/runner source: <https://github.com/Swordpdf/ps5-fgng>
  (`main` `d0417f5a06980b3cebbaa4f03237d4f064930f72` / `lsfg4`
  `818e3108fc49ed38324f4fdb3623a7db08ff30a0`), **GPL-3.0-or-later**.
  The generated Prism5 table is in `src/gpu/fg_lsfg4_packs.h` and retains the
  Swordpdf attribution, SPDX license, manifest pin, and kit/DLL provenance.

The pack is created locally by the user from their own Lossless Scaling installation
with Swordpdf's GPL-3.0-or-later `ps5-fgng` pack builder. The builder kit,
`Lossless.dll`, `.ngp` packs, and proprietary shader files must not be committed to
this repository or uploaded by CI. See `third_party/ps5-fgng/README.md` for runner
provenance, GPL-3.0-or-later attribution, modifications, and complete-source notes.

## Validation and fail-closed behavior

Validation order is fail-closed and happens before any GPU-visible work allocation:

1. File size limit (640 KiB), then SHA-256 lookup in the 228-entry local table. An
   unknown digest is reported as `unknown pack` (hash not verified), not as a size or
   memory failure. A known digest supplies the expected graph dimensions and Flow
   Scale automatically.
2. Pack header magic and dimensions must match the table entry; mismatches report the
   pack and game-buffer dimensions distinctly. `ng_graph_check` validates structure,
   checksum, shader files, bindings, roles, lists, and limits.
3. `ng_graph_open` lays out the graph for the pack's own frame size with two added-frame
   slots. The 16 MiB fixed-part cap and 32,768-word generated-block limit remain in
   force.
4. Direct-Memory headroom is checked against **actual graph work-image bytes + a
   64 MiB reserve for the game** before work allocation. Insufficient memory reports
   `out of memory: need ... MiB, free ... MiB`; allocation failures remain a separate
   reason.
5. Fixed graph memory is allocated in the pack shaders' 32-bit address range; work
   images are allocated, cleared, flushed, and placed with the fixed part. For the
   verified pack shape (`address32_hi = 2`) the fixed part requests
   `[0x200020000, 0x300000000)`; the PS5 module scans free VA holes there and maps with
   hinted `MAP_FIXED|NO_OVERWRITE` (`0x90`) or an advisory hint, validates the returned
   range, unmaps wrong-range results, and varies physical alignment/type instead of
   repeating the same failing mapping.

Missing, unreadable, oversized, unknown, malformed, wrong-size, out-of-reach, or
out-of-memory packs leave the original game frames untouched and report a clear reason
in the module log and degradation status. Error status strings are kept concise enough
to survive the 96-byte degradation buffer together with the
`; original frames preserved` suffix, so the Web UI no longer shows a truncated
`use the verified ;` message and can distinguish unknown pack, dimension mismatch, and
OOM. There is no automatic fallback to, or swap with, another generator; existing
OFF/FSR 3.1 FG/MOTION modes remain unchanged.

## Supported settings and game-buffer matching

- Automatic resolution/Flow Scale identification: one file at
  `/data/prism5/lsfg4.ngp` is hashed once when the LSFG 4 generator initializes. Its
  table entry determines the graph frame size (1080p, 1440p, or 4K) and Flow Scale.
  Replacing the file requires generator re-init or game relaunch; it is not hot-swapped
  per frame.
- **Game-buffer compatibility:** a graph runs only when its verified graph dimensions
  match the actual game swapchain buffer dimensions. Prism5 resolves game buffer
  dimensions from the registered game buffer attribute (with VA-stride fallback only
  for legacy/mock paths) and deliberately does **not** use the monitor/VideoOut output
  resolution as the graph size. A 1080p or 1440p game buffer can therefore run its
  matching graph on a 4K display, and Prism5 never changes the game's resolution.
- Resolution changes are fail-closed: while the loaded graph size differs from the
  latest game buffer, no generated frames are built or presented; original frames
  continue and the degradation reason names both sizes. History restarts when the
  buffer matches the loaded graph again (or after generator re-init/relaunch with a
  different pack).
- x2 and x3 (`fg_multiplier = 2` or `3`). x3 requires at least 4 owned scanout buffers
  and a 100+ Hz display path, matching the existing x3 pacing gate; otherwise x2 is
  used.
- `fg_antilag` / Low Latency pacing remains the existing flip-pacer Anti-Lag path.
- `fg_hud_protect` is **explicitly unsupported for LSFG 4** and shown disabled in the
  Web UI with a warning: the verified LSFG 4 packs have **no UI masks**, so
  HUD/minimap are part of the finished frame the pack moves. The saved HUD Protection
  value is preserved for other generators (OFF/FSR 3.1 FG/MOTION). Prism5 logs the
  limitation, reports it in the degradation status, does not rewrite pack shaders, and
  does not silently substitute another generator.
- No Flow Scale UI option is exposed: Flow Scale is fixed by the verified pack hash.
- No automatic resolution change is performed.

## History reset and format changes

Graph history is restarted on:

- camera cut / scene reset (`opti_flip_pacer_notify_camera_cut` / `inputs->reset`),
- HDR<->SDR format change,
- swapchain re-registration / resolution change,
- a missed frame or an unconsumed graph step,
- mode pause/resume, teardown, or backend re-init.

The first graph frame after a restart runs only the REAL history list and never presents
an unwritten added frame. HDR10 and SDR swapchain descriptors are passed with their real
format; HDR output remains a hardware-validation item.

## Command buffer / memory design

- Existing generated-block limit `OPTI_FLIP_FG_MAX_WORDS` remains **8192**; the shared
  pipeline scratch, fixed pacer arrays, and legacy modes are not enlarged.
- LSFG 4 has its own lazily allocated CPU shadow storage (`OPTI_FLIP_LSFG_MAX_WORDS =
  32768`, enough for FGNG's 22,072-word 4K x3 frame) and a dedicated larger staging slot
  only for LSFG 4. Graph internal barriers use their own monotonic fixed-part fence;
  only the prepended opening barrier is restamped per flip.
- The flip pacer resolves the game buffer dimensions from the game buffer attribute, not
  the monitor output mode, and builds swapchain/scanout descriptors for that size.
- Progress is driven exclusively by a monotonic real-game-flip counter from the Flip
  Pacer (both AGC and VideoOut paths); worker ticks, scaler frame callbacks, and generated
  flips never advance the graph. Repeated worker ticks without a real flip keep the same
  token and do not advance history or invalidate the prepared blocks.
- Block handoff uses explicit generations. A real-flip hook claims the published LSFG
  generation at entry before advancing the token; the worker never clears `swap_fg_ready`
  or rewrites slots while a generation is published, claimed, being read, or draining a
  VideoOut submit. It defers without spinning or blocking the hook, then publishes the next
  generation with its own ID and matching per-slot tags. Retirement is generation-specific:
  AGC retires in the hook (including early passthrough paths), while VideoOut transfers the
  claim to the submitted ring slot and the Present Worker retires it after submit or
  failure. A late retire therefore cannot clear a newer generation, and a tick that runs
  during a hook can neither wipe the block that hook needs nor have its fresh block consumed
  by that same hook.
- Every real flip builds bounded PM4 variants for the swapchain-buffer/rotation matrix
  from one logical graph-state advance; warmup (`adds=0`) is still injected/consumed as a
  real step so the following x2/x3 step continues history without a restart. Per-frame
  blocks are single-use and fall back to original frames if the game's present DCB has
  insufficient room.
- Work images are Direct Memory cleared and flushed before first use. Teardown drains the
  GPU, clears pacer blocks, destroys the graph (and unmaps/releases work images, fixed
  part, and file buffer) before rest-mode/module exit. Phase 1 initialization reads the
  pack only on the worker path; hot render-thread callbacks remain lock-free.
- The pipeline scheduler uses the verified pack's **actual** memory requirement before
  every start/downgrade/OOM decision: raw graph fixed part aligned up to 64 KiB plus raw
  work-image bytes aligned up to 64 KiB (so e.g. a 1080p pack, a 4K 50% pack, and a high
  Flow Scale pack have different thresholds). The CPU-only probe runs `ng_graph_check` /
  `ng_graph_open` on the verified bytes, never allocates GPU memory, and caches the
  result per path; normal worker ticks perform no pack-file I/O. A failed/unavailable
  probe retains the conservative 68 MiB fallback only for safe fail-closed behavior.
- Running LSFG graph memory is credited once against the scheduler's own-memory
  accounting so live free-DMEM probes do not count the same fixed+work allocation twice;
  pacer scanout/Vulkan credits remain separate. Switching away from LSFG or destroying
  the generator invalidates the cached pack layout, so the next re-init probes a changed
  `/data/prism5/lsfg4.ngp` once and applies its new threshold. The loader's live check
  still requires actual aligned work bytes + 64 MiB game reserve before allocation, and
  higher-flow or larger variants that do not fit remain fail-closed with original frames.

## Validation status: hashes vs hardware

Host tests validate the **228-entry table completeness** against the pinned manifest
digest, all known entry metadata (dimensions and Flow Scale), lookup/mutation rejection,
synthetic valid/invalid loads across all three graph sizes, 4K 50% regression, wrong-size
and unknown-pack reasons, OOM/headroom and allocation-failure cleanup, game-buffer
mismatch/resolution-change fail-closed behavior, monitor-resolution independence,
actual aligned fixed+work budget probes and cache hits, scheduler threshold decisions
(smaller and larger/high-memory packs, high/low DMEM, no double-counting of running
graph memory, pack change + re-init), and existing PB0 x2/x3 paths. Host tests use
synthetic packs only; no real `.ngp` pack, `Lossless.dll`, or shader binary is in the
repository or CI.

This is **not** hardware validation. The upstream builder states that only the 4K packs
at Flow Scale 25%, 33%, and 50% have run on PS5 Base/Pro; the other 1440p/1080p and
higher-Flow-Scale variants are hash-verified and checked on PC there, and remain
console-validation items here. Before any console claim, test on both PS5 Base and PS5
Pro: a valid pack for each resolution and representative Flow Scales (including 4K 50%
regression), matching the real game buffer on a 4K display (1080p/1440p game buffers),
resolution changes with originals preserved and recovery, fixed mapping inside
`address32_hi=2` while game VMAs fill the window, x2/x3, OFF/FSR/PSSR scaler
combinations, HUD Protection UI/limitation (known pack limitation), Anti-Lag, scene
cuts/teleport, HDR toggle, DMEM pressure/OOM (higher Flow Scales), game present-DCB
room, stale/menu cursor resets, non-AGC VideoOut flip path, pause/rest mode, and
teardown/relaunch without leaks or GPU faults. No FPS promise is made from host tests.
