# ps5-fgng graph-pack sources (vendored subset)

These files are the graph-pack reader/runner used by Prism5's optional LSFG 4
frame generator. They are copied from **Swordpdf/ps5-fgng**, branch `lsfg4`,
commit `818e3108fc49ed38324f4fdb3623a7db08ff30a0` (2026-12-19, “Merge FGNG
main (links to ps5-fgng) into the LSFG 4 line”). The pack builder investigated
for this integration is `d0417f5a06980b3cebbaa4f03237d4f064930f72` on branch
`main` of the same repository.

- Upstream: <https://github.com/Swordpdf/ps5-fgng>
- Author: Swordpdf <201261494+Swordpdf@users.noreply.github.com>
- License: GPL-3.0-or-later (see the SPDX header in every file). Prism5 is also
  GPL-3.0-or-later (`LICENSE`), so the merged work remains under GPL-3.0-or-later.
- Verified pack table: `src/gpu/fg_lsfg4_packs.h` is derived from Swordpdf's
  public GPL-3.0-or-later LSFG 4 builder manifest
  <https://swordpdf.github.io/ps5-fgng/builder/lsfg4-data.js> (manifest SHA-256
  `59adf06422deda24ea4cbc32c85ba2af96ba1cd56e2811da94939dc14e9eef79`,
  pinned 2026-12-29; kit `fgng-lsfg4-kit-2`, FGNG 1.0.0 release, builder
  `main` `d0417f5a06980b3cebbaa4f03237d4f064930f72`). It contains 228 local
  SHA-256 entries (3840x2160, 2560x1440, 1920x1080 x Flow Scale 25-100%) with
  dimensions and Flow Scale only; it is not fetched or updated at runtime and
  retains Swordpdf GPL-3.0-or-later credits.
- No Lossless Scaling DLL, NGP pack, shader binary, or other proprietary file is
  stored here. Users create a pack locally from their own copy of Lossless
  Scaling; Prism5 validates its SHA-256 against the local static allow-list and
  never ships or uploads a pack.

## Files and modifications

| File | Source | Modifications |
| --- | --- | --- |
| `common/ng_pack.h` | `common/ng_pack.h` | none |
| `common/ng_shader_file.h` | `common/ng_shader_file.h` | none |
| `gpu/ng_gpu.h` | `gpu/ng_gpu.h` | none |
| `gpu/ng_gpu_words.c` | `gpu/ng_gpu_words.c` | none |
| `gpu/ng_graph.c` | `gpu/ng_graph.c` | none |
| `gpu/ng_graph.h` | `gpu/ng_graph.h` | `NG_GRAPH_RING_MAX` raised from 8 to 64 for per-frame candidate ring places; comment added |

The Prism5-side integration lives in `src/gpu/fg_lsfg4.c/.h`,
`src/gpu/fg_lsfg4_packs.h` (local manifest-derived hash table), `src/core/sha256.c/.h`,
`src/gpu/backends_fg.c`, `src/gpu/gpu_pipeline.c`, and `src/gpu/flip_pacer.c`.

## Build and complete corresponding source

The graph-pack runner is compiled directly from these sources into the host
tests and the PS5 in-process module by the repository `Makefile` and
`scripts/build_module.sh`. All source needed to build the combined work is in
this repository, with the full GPL-3.0 license text in `LICENSE`. To rebuild
from upstream, the same files are available at the upstream URL above under the
same commit and license. Build instructions for Prism5 (`make test`, `make
host`, `make ps5`) are in the top-level `README.md`/`Makefile`.
