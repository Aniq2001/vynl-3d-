# Autumn Theme and Livelier Festive Themes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An Autumn theme (falling leaves, maple branch and tree, November on the calendar), and every festive theme reacting to the mouse, clickable decorations with small effects, a welcome flourish, depth and wind, glows and bigger props.

**Architecture:** All in the existing festive machinery: `ui/festive.py` (falling things, wind, gusts, pointer, clock, lights/beads overlays, retheme), `ui/festive_art.py` (kinds, swing/glow in `paint`), `ui/festive_stage.py` (stage hover/click/bursts, props), `ui/appearance.py` (Autumn preset, `leaves` flag), `ui/theme_studio.py`, `ui/festive_calendar.py`.

**Tech Stack:** Python 3.13, PySide6 QPainter, pytest (offscreen), the app self-test on the hidden desktop.

**Spec:** `docs/superpowers/specs/2026-12-09-autumn-and-lively-festive-design.md`

## Global Constraints
- Nothing on the 3D view; the 3D view never renders for any of it; Qt painting only, at most the clock's 20 fps.
- Animations off / Low graphics / app in the back: nothing moves or reacts, clicks fall through as today.
- Only a decoration takes a click; controls are never covered by a click target. No app-wide event filter.
- Old theme files without `leaves` load as before (off). Khubaib keeps his polo in Autumn (`outfit=""`).
- CRLF files (appearance.py, selftest_more.py, conftest, gui.py) edited keeping CRLF; other sessions edit this repo; auto-sync commits.

## Review Focus
1. A click on a control next to a decoration still reaches the control (hit targets are the items' boxes, which sit clear of controls). Test: Task 3 `test_clicks_off_the_items_pass_through`.
2. Animations off: hovering and clicking do nothing and clicks pass through. Test: Task 3 `test_no_reactions_without_motion`.
3. Effects end: after a burst or welcome, the stage's dirty region empties and nothing keeps repainting. Test: Task 3 `test_bursts_end`.
4. Partial repaints within a frame draw the same falling things with wind, gusts and the pointer applied (frame time + pointer captured per tick). Test: Task 2 `test_pointer_and_wind_are_per_frame`.
5. Bigger props still fit the status row and never overlap the size grip or messages (self-test props check). Test: Task 5 + self-test `check_festive_themes_dress_the_window`.

---

### Task 1: Autumn theme

**Files:** `ui/festive.py`, `ui/festive_art.py`, `ui/festive_stage.py`, `ui/appearance.py`, `ui/theme_studio.py`, `ui/festive_calendar.py`, `ui/theme_picker.py` (tooltip), `selftest_more.py` (calendar check); tests `test_ui_festive.py`, `test_ui_festive_art.py`, `test_ui_appearance.py`, `test_ui_theme_studio.py`, `test_ui_theme_picker.py`, `test_festive_calendar.py`.

**Produces:** `festive.leaves(w, h, t, density=1.0) -> list[(x, y, size, angle, flutter, tone)]`, `festive.paint_leaves(p, area, origin, window, t, light)`, `LEAF_AREA = 13500`, `LEAF_TONES` (red, orange, gold, brown), `FALLING = ("snow", "petals", "leaves")`; art kinds `maple_branch` (hanging, moving) and `maple_tree` (ground, moving); `HANGING["autumn"] = ("maple_branch", "maple_branch")`, `GROUND["autumn"] = ("maple_tree",)`; `Theme.leaves: bool = False` in `_FLAGS`; preset `autumn` (light base, burnt-orange accent, `leaves=True`, `decor="autumn"`, `outfit=""`), last in `FESTIVE_ORDER`, `"autumn"` in `DECORS`; studio extra `("leaves", "Falling leaves", ...)` and decor `("autumn", "Autumn: maple branches and a maple tree")`; `festive_calendar.FIXED` + `("autumn", 11, 1)`.

- [ ] Tests first: leaves deterministic, fall and turn, count scales with area, show on light and dark, the clock serves leaves; `maple_branch`/`maple_tree` mostly autumn colours (red/orange/gold: r > 150, r > b + 60); `autumn` preset readable, `leaves` round-trip, old file -> off; studio "Falling leaves" extra and "Autumn" decor; picker's festive swatches end with Sakura, Autumn; calendar: 15 Nov 2027 -> "autumn", festival_days includes ("autumn", 1 Nov).
- [ ] Run: RED. Implement. Run: GREEN (`python -m pytest tests/test_ui_festive.py tests/test_ui_festive_art.py tests/test_ui_appearance.py tests/test_ui_theme_studio.py tests/test_ui_theme_picker.py tests/test_festive_calendar.py -q -p no:cacheprovider`).

### Task 2: Falling things: depth, wind, gusts, flurry, pointer

**Files:** `ui/festive.py`, `ui/windowglass.py` (dialog pointer); test `test_ui_festive.py`.

**Produces:** `FestiveClock.pointer() -> QPoint | None` (global position captured with the frame time on each tick/start/stop; None while stopped); `wind_x(t) -> float` (gentle, smooth, bounded about +-60 px drift, no jumps); `gust(now, strength=1.0)` and `flurry(now)` (module state; a gust moves every falling thing sideways smoothly over ~1.6 s; a flurry doubles the snow for ~2 s, fading in and out); `push(x, y, px, py) -> (dx, dy)` (zero beyond `SWIRL_R = 70` px, strongest near, partly sideways so they swirl); `paint_falling(p, area, origin, window, pointer=None)` where *pointer* is in window coordinates; `paint_window` / `paint_card` / `paint_dialog` pass the window's pointer. Depth from size (nearer = bigger) scales wind and gust; snow gains a few soft near flakes (radius 4-5.5, soft edge) and the back flakes are fainter.

- [ ] Tests first: `test_wind_is_smooth_and_bounded` (|wind_x(t+0.05) - wind_x(t)| < 3, |wind_x| <= 60 over 0..600 s); `test_a_gust_moves_them_sideways_and_settles` (offset grows then stops changing after its time); `test_push_moves_things_away_from_the_pointer` (zero at 2R; away and partly sideways near); `test_pointer_and_wind_are_per_frame` (stopped clock: same picture at two real times even with a pointer; pointer None when stopped); `test_flurry_adds_snow_then_ends`; `test_near_flakes_are_bigger_and_softer`.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive.py tests/test_ui_windowglass.py -q -p no:cacheprovider`).

### Task 3: Decorations swing and take clicks; per-theme effects

**Files:** `ui/festive_art.py`, `ui/festive_stage.py`, `ui/festive.py` (LightsStrip chase, BeadStrip shimmer, retheme registration); tests `test_ui_festive_stage.py`, `test_ui_festive_art.py`, `test_ui_festive.py`.

**Produces:** `art.paint(p, kind, rect, t, swing=0.0, glow=False)` (extra swing degrees about the hang point, ground kinds wobble about their foot; the clip widens by `art.reach(kind, rect, swing)`); `SWING_DEG = 12`; stage: `poke(i, now, direction)`, `click_at(pos: QPoint) -> bool` (stage coordinates; True when on an item: burst + theme effect), `burst(style, centre: QPointF, now)`, `effects_region(now) -> QRegion`, items placed with swing room; hover read each tick from the clock's pointer; clicks via event filters on the top bar, the rows and their container widgets (not leaves), taking press/double-click/release only inside an item's box and only while motion is on; props: own mouse (tracking for hover wobble, press = effect), `poke`/`click_at` the same way; `LightsStrip.chase(now)`, `BeadStrip.shimmer(now)`; effect per decor: cny gold sparks, raya gold sparkles, gawai bead shimmer (+ sparkles), halloween glow + bats now, christmas sparkles + light chase, sakura petal gust, autumn leaf gust. `EFFECT_S = 1.4`.

- [ ] Tests first: `test_swing_tilts_a_hanging_item` (pixels differ, all inside reach); `test_hover_pokes_an_item`; `test_click_on_an_item_bursts` (each decor's style); `test_clicks_off_the_items_pass_through` (click_at False off items; event filter returns False for a press over a control); `test_no_reactions_without_motion`; `test_bursts_end` (effects_region empty after EFFECT_S); `test_halloween_click_lets_the_bats_out`; `test_lights_chase_and_beads_shimmer_then_stop`; `test_props_take_clicks`.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive_stage.py tests/test_ui_festive_art.py tests/test_ui_festive.py -q -p no:cacheprovider`).

### Task 4: Welcome flourish

**Files:** `ui/festive.py` (retheme), `ui/festive_stage.py`; test `test_ui_festive.py`.

**Produces:** `FestiveStage.welcome(now)` (bursts at every hanging item; CNY fireworks in the free spans with the dragon; Halloween bats now) and, from `retheme` when the theme's name changes to one with a decor (picked or by the calendar): the stage's welcome, `gust` for petals/leaves themes, `flurry` + light chase for snow themes, bead shimmer for Gawai. Not on a plain re-theme of the same theme, never with motion off.

- [ ] Tests first: `test_welcome_plays_once_per_theme_change` (fake window: switching to cny starts bursts; retheme again: none new); `test_no_welcome_without_motion`.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive.py tests/test_ui_festive_stage.py -q -p no:cacheprovider`).

### Task 5: Glow on dark backdrops; bigger, more detailed props

**Files:** `ui/festive_art.py`, `ui/festive_stage.py`, `ui/festive.py` (bulb glow); tests `test_ui_festive_art.py`, `test_ui_festive_stage.py`.

**Produces:** `art.GLOWS` (kind -> (cx, cy, radius, colour) in natural units, for lantern, jack_lantern, pelita, jack); `paint(..., glow=True)` draws a soft pulsing glow behind those; the stage and props pass `glow` when the backdrop is dark; bulbs glow stronger on dark; `PROP_HEIGHT = 28`; props gain details (highlights, leaves on oranges, gold pattern on the red packet, ornaments and a star on the tree, ribbons on the gifts, pattern on the tajau).

- [ ] Tests first: `test_glow_shows_round_lanterns_on_dark` (glow pixels outside the body only with glow=True); `test_props_fill_the_row` (props height 28).
- [ ] RED, implement, GREEN; then the whole suite; then the hidden-desktop festive checks + a new self-test check `check_festive_decorations_take_clicks_safely` (click a lantern: burst, nothing else happens; click the control beside it: it works; animations off: click falls through) and pictures with `tools/festive_shots.py`.

### Task 6: Halloween ghosts (asked by the user during the build)

**Files:** `ui/festive.py`, `ui/appearance.py`, `ui/theme_studio.py`; tests `test_ui_festive.py`, `test_ui_appearance.py`, `test_ui_theme_studio.py`.

**Produces:** `Theme.ghosts: bool = False` in `_FLAGS`; Halloween preset `ghosts=True`; `FALLING` + `"ghosts"`; `festive.ghosts(w, h, t) -> list[(x, y, size, alpha, tilt)]` (each in a cycle of its own: fade in, drift up and sideways, fade out, a gap, then somewhere else; alpha 0 in the gap); `paint_ghosts(p, area, origin, window, t, light, pointer=None)` (near the pointer a ghost is fainter: shy); studio extra `("ghosts", "Ghosts", ...)`.

- [ ] Tests first: ghosts fade in and out (one ghost's alpha over its cycle rises from 0, holds, falls to 0; it reappears elsewhere next cycle); deterministic per time; count scales with area; shy near the pointer; visible on dark; Halloween preset has ghosts, no other preset; round trip and old files off; studio extra.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive.py tests/test_ui_appearance.py tests/test_ui_theme_studio.py -q -p no:cacheprovider`).

### Task 7: Raya rising pelita lights (user picked 12-09)

**Files:** `ui/festive.py`, `ui/appearance.py`, `ui/theme_studio.py`; tests `test_ui_festive.py`, `test_ui_appearance.py`, `test_ui_theme_studio.py`.

**Produces:** `Theme.rising_lights: bool = False` in `_FLAGS`; Raya preset on; `FALLING` + `"rising_lights"`; `festive.rising_lights(w, h, t) -> list[(x, y, radius, alpha)]` (rise 10-24 px/s, wobble sideways, alpha 0 at the bottom edge rising to full and back to 0 near the top, flicker); `paint_rising_lights(p, area, origin, window, t, light, pointer=None)` (warm glow dot, amber core on light backdrops; pushed by the pointer and drifted like snow); studio extra `("rising_lights", "Rising lights", ...)`.

- [ ] Tests first: they rise (y falls over time for most), fade at both ends, deterministic, count scales with area, show on light and dark, pointer pushes them, the clock serves them, Raya preset only, round trip / old files off, studio extra.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive.py tests/test_ui_appearance.py tests/test_ui_theme_studio.py -q -p no:cacheprovider`).

### Task 8: Raya ketupat string that spins; songket trim

**Files:** `ui/festive_art.py`, `ui/festive_stage.py`, `ui/festive.py`, `ui/theme_studio.py` (decor text); tests `test_ui_festive_art.py`, `test_ui_festive_stage.py`, `test_ui_festive.py`.

**Produces:** art kinds `ketupat_small` (smaller, longer string) and `ketupat_big` (bigger, shorter string) in `_HANGING`/`MOVING`; `HANGING["raya"] = ("ketupat_small", "ketupat_big", "ketupat")`; `art.TWIRLS` (the ketupat kinds) and `paint(..., twirl=1.0)` (x-scale about the item's middle); `FestiveStage.twirl_at(i, now) -> float` (cos of a slowing 2-turn spin over `TWIRL_S = 1.6`, 1.0 otherwise) set by a click on a ketupat and by the welcome; `SongketStrip` overlay (property "songket", 5 px, gold motif drawn once per size) on the top bar for Raya, placed by `follow` like the beads.

- [ ] Tests first: Raya hangs three ketupat of different sizes; a click on one spins it (twirl_at goes negative then back to 1.0 by TWIRL_S) and bursts sparkles; twirl narrows the drawing; the songket strip shows for Raya only and draws gold.
- [ ] RED, implement, GREEN (`python -m pytest tests/test_ui_festive_art.py tests/test_ui_festive_stage.py tests/test_ui_festive.py -q -p no:cacheprovider`).

### Task 9: Gawai hornbill feathers

**Files:** `ui/festive.py`, `ui/appearance.py`, `ui/theme_studio.py`; tests as Task 7.

**Produces:** `Theme.feathers: bool = False` in `_FLAGS`; Gawai preset on; `FALLING` + `"feathers"`; `festive.feathers(w, h, t) -> list[(x, y, size, angle, tone)]` (fall 12-22 px/s, rock +-35 deg like a pendulum, size 14-22); `paint_feathers(...)` (white feathers with a black band, black ones with a light rim on dark backdrops; quill line); studio extra `("feathers", "Falling feathers", ...)`.

- [ ] Tests first: they fall and rock, deterministic, count, show on dark and light, Gawai preset only, round trip, studio extra, the clock serves them.
- [ ] RED, implement, GREEN.

### Task 10: Gawai tassels, sape, gliding hornbill

**Files:** `ui/festive_art.py`, `ui/festive_stage.py`, `ui/theme_studio.py`; tests `test_ui_festive_art.py`, `test_ui_festive_stage.py`.

**Produces:** art kinds `tassel` (hanging, MOVING), `sape` (ground; strings shimmer by how far it is swung: `paint` passes `abs(swing)` to it), `hornbill` (flyer, MOVING, flapping); `HANGING["gawai"] = ("tassel", "tassel", "tassel")`; `GROUND["gawai"] = ("rice", "sape", "tajau")`; `FLYERS["gawai"] = ("hornbill",)`; flyer sizes per kind; a click on a Gawai item: sparkles + bead shimmer + the hornbill out; the welcome lets it out too.

- [ ] Tests first: Gawai hangs tassels; a click on a tassel lets the hornbill out (flyer_rects not empty within the pass) and shimmers the beads; the hornbill is drawn; the sape's strings change when swung; Gawai props include the sape.
- [ ] RED, implement, GREEN; then the whole suite, the hidden-desktop festive checks, pictures, the final review of Tasks 7-10.
