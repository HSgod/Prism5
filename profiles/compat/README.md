# Presentation compatibility rules

Players need only prism5.elf. The loader chooses one rule at game attachment.
These files never replace adapter profiles, memory patches or player settings.

Run `make embed` after editing and commit the regenerated table. The PS5 build
also runs this step. File names in this directory are for maintainers. Selectors
come from the fields. Use separate files for different versions or models.
Duplicate selectors fail the build.

## Testing a rule

Copy one complete file to `/data/prism5/profiles/compat/<TitleID>.ini`.
Create the compat directory only for testing. Use the actual ID inside the file.
Close the game fully and start it again. Check the compat log for the title,
game version, selected rule, revision, source and switches. Remove the test file
and restart the game to restore built-in selection. A running session retains
its original decision. Keep the ELF unchanged for A/B tests.

Use the exact field order below, ASCII, LF or CRLF, no spaces, comments,
extra fields or blank lines. This example disables the Wukong guard for a
controlled comparison on Base only.

```ini
[compat]
id=PPSA23226
version=*
model=base
revision=2
native60=0
wait_swap=0
defer120=0
prefer60=0
```

- version is the exact game version (e.g. 01.003.001) or *. An unknown
  version matches only *. The loader reads the actual version from param.json.
- model is base, pro or any. Unknown hardware matches only any.
- revision is 1 through 99999. It identifies a test and allows deliberate rollback.
- native60 holds FG presentation after repeated native 60 FPS samples on measured
  60 Hz with no generated frames. It does not detect an active 30 + 30 session.
- wait_swap defers a cold FG allocation until the game registers buffers.
- prefer60 preserves rate 1 at verified 120 Hz x2 after a slow sample.
  The Wukong 01.000.021 Base test uses this. For a direct A/B comparison
  copy that exact rule, change only prefer60 to 0 and increase revision.
- defer120 skips early Force 120 Hz when known free memory is at most 96 MiB.

An optional final field selects one guard. Use guard=none to remove it.
- guard=native_pssr keeps native PSSR and bypasses Prism5 sharpening, grading
  and split comparison while PSSR is selected.
- guard=half_mv maps FSR 4 motion lookups onto a verified half-size grid.
- guard=scale_view checks FSR color and output bounds and resets temporal history on large input changes.
- guard=final_display keeps a sub-display intermediate splice target native when the same submit carries a display-resolution 2D-array output pass (reported UE5 TSR chain).
- guard=empty_present includes scale_view and permits native initialization of a completely empty presentation buffer for FSR FG x2. Partial buffers remain ineligible.
- guard=gta_x3 keeps the three-refresh interval for GTA VI x3 at verified 120 Hz when rate 1 is requested. Explicit 30 FPS requests still win.
- guard=fg_first gives FSR 3.1 FG x2 the first presentation before starting
  FSR 3.1 scaling, bounded by 900 hooks or 15 seconds.

A valid test file wins. Invalid or mismatched files fall back to embedded rules.
Embedded priority is title, explicit engine from the adapter profile, then default.
Within a group exact version wins, then exact model. Rules do not merge.
Engine selectors (e.g. engine:UE5) are embedded only. No engine-wide changes ship
with this table. Keep the default neutral. New algorithms still require an ELF build.
