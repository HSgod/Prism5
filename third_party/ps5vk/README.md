# libps5vk Interface Reference (`third_party/ps5vk/`)

- **License:** `GPL-3.0-or-later`
- **Upstream Authors:**
  - `Mihawk-99` — `libps5vk` PS5 Vulkan compute/graphics driver (derived from Mesa, MIT)
  - `Swordpdf` — `ps5-mvfg` (`https://github.com/Swordpdf/ps5-mvfg`, commit `13e23e1`), inline PM4 DCB builder & raw 8-dword GFX10 T# descriptor view overrides (`ps5vk_ps5_set_raw_view`, `ps5vk_ps5_build_inline`)
  - `windystrife` — `ps5-vicefx` (`https://github.com/windystrife/ps5-vicefx`, commit `6ef7e96`), FSR4 inline chain & direct-memory budgeting

## Why Prebuilt Archives Are Not Committed Here

The prebuilt `libps5vk` static archives (`libps5vk.ps5.a`, `libpsbc_driver.ps5.a`, `libpsbc_support.ps5.a`, `libvk_runtime.ps5.a`) total ~45 MiB. To keep this repository clean and lightweight, only the GPL-3.0 C ABI header (`ps5vk_opti.h`) is vendored in git.

When linking a full in-game Vulkan compute module in CI (GitHub Actions), the workflow can fetch `driver/prebuilt/` directly from `windystrife/ps5-vicefx` (`6ef7e96`) or `Swordpdf/ps5-mvfg` (`13e23e1`) at build time, with zero proprietary binaries and zero `Lossless.dll`.
