# Prism5 architecture

- [Loader](src/loader) identifies the game and manages session lifetime. [Core](src/core) provides configuration and shared state.
- [Profiles](profiles) scope game-specific behavior. [Adapters](src/adapters) identify available rendering inputs.
- [Module](src/module) coordinates the active session. [GPU pipeline](src/gpu/gpu_pipeline.c) selects backends and manages memory. [Flip pacer](src/gpu/flip_pacer.c) schedules presentation.
- [Web UI](web) is embedded in the ELF and served by the [HTTP server](src/webui). Regenerate assets with `make embed` after edits.
- [Tests](tests) cover host behavior and simulated render paths. Verify timing and image quality separately on hardware.
