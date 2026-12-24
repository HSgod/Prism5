# Adding game compatibility

Start with the default profile. Compare the same scene with effects off, then FG only, then upscaling only. Record real and generated FPS separately. Include the title ID, game version, console model, firmware, display refresh rate and Prism5 build.

For a reproducible title-specific issue, follow the [compatibility rules](profiles/compat/README.md). The [Wukong example](profiles/compat/PPSA23226-01.000.021-base.ini) limits a pacing preference to one version and console. Only set keys backed by test results. Run `make embed`, `make check-embed` and `make test`. Confirm that other versions and models retain their original selection. Retest after a game restart and a game switch.
