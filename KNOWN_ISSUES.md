# Prism5 0.2.0-alpha · 5783246

🟠 **Known issues** | `5783246`

- **GTA VI 01.003.001** can still show 1 MiB free and remain in standby. The ViceTuner crash needs a console retest. Yellow artifacts in focus mode and uneven 3x pacing may persist.
- **Wukong** can still remain in standby with an existing `.nodiet` safety lock. This build preserves those locks. Stutter and camera blur remain open.
- **Horizon** may need a game restart when switching between FSR FG and LSFG. **Yōtei** support is limited to the Base version listed above, with upscaling off. Neither game has a guaranteed 60 FPS.
- **Phantom Blade Zero Pro** may freeze on Continue or hit a GPU timeout. **Crimson Desert** may still need one HDR/SDR toggle to start FG. **AC Shadows** may lose audio. Try launching with FG and upscaling off, then enable FG in gameplay.
- **LSFG 4** requires your own supported 3840×2160, 50% flow pack at `/data/prism5/lsfg4.ngp`. HUD Protection is unavailable. Ghosting can occur. 3x needs enough display buffers and a high refresh rate.
- **Silent Hill 2** may stutter. **Cyberpunk 2077** and **GT7** may show artifacts. **007 First Light** stays in standby with FP16 buffers. **Fatal Frame II** may run short of memory. **Dawnwalker** upscaling and **Uncharted** blur with 4K TAA remain open.

Save the diagnostic report before restarting. Include the build, game version, console model, firmware and display settings. Remove private details first.
