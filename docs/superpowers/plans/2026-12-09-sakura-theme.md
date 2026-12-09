# Sakura Theme Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A "Sakura" window theme: pink petals falling where Christmas snow falls, a blossom branch hanging from the top bar, a sakura tree in the status row.

**Architecture:** A `petals` theme switch beside `snow`, drawn by `ui/festive.py`'s clock and paint hooks; two new drawn-in-code kinds in `ui/festive_art.py` placed by `ui/festive_stage.py`'s `HANGING` / `GROUND`; a `sakura` preset in `ui/appearance.py`; Theme studio extras/decor choices.

**Tech Stack:** Python 3.13, PySide6 QPainter, pytest (offscreen), the app self-test on the hidden desktop.

**Spec:** `docs/superpowers/specs/2026-12-09-sakura-theme-design.md`

## Global Constraints
- Petals never on the 3D view; Qt only (the 3D view never renders for them); still when animations are off / Low graphics.
- Not on the festive calendar (`ui/festive_calendar.py` untouched). Khubaib keeps his polo (`outfit=""`).
- Old theme files without `petals` load as before (petals off).
- CRLF files (appearance.py, conftest) edited with the Edit tool; other sessions edit this repo; auto-sync commits.

## Review Focus
1. A dark own theme with petals switched on in the studio: petals stay visible (a darker rim on light backdrops, as the snow has). Test: Task 1 `test_petals_show_on_light_and_dark`.
2. The petal list is cached per frame like the flakes (one list per window size and time). Test: Task 1 `test_petals_are_the_same_for_the_same_time`.
3. A window with Sakura minimized / animations off: the clock stops (petals counted as motion only via `wants_motion`). Test: Task 1 `test_the_clock_serves_petals`.
4. Every festive self-test check (stage in free space, props in the status row, mirrored, small window) now also runs for Sakura — via `FESTIVE_ORDER`.
5. A shared community theme preset with `petals` round-trips (preset_use schema reads `_FLAGS`). Test: Task 3 `test_petals_round_trip_in_theme_files`.

---

### Task 1: Falling petals

**Files:** Modify `postterra_sketchmapper/ui/festive.py`, `postterra_sketchmapper/ui/appearance.py` (Theme field `petals: bool = False` after `snow`, `_FLAGS` gets `"petals"`). Test: `tests/test_ui_festive.py` (append).

**Interfaces — produces:** `festive.petals(width, height, t, density=1.0) -> list[tuple[x, y, size, angle_deg, flutter, tone]]` (same arguments, same list; most petals lower at t+0.1; count scales with area); `festive.paint_petals(p, area, origin, window, t, light)`; `paint_window` / `paint_card` / `paint_dialog` draw petals when `t.petals`; `wants_motion` counts `petals`; `FestiveClock.register(..., needs=)` accepts a tuple of switch names (served when any is on); `retheme` registers the window and cards with `needs=("snow", "petals")`.

- [ ] Step 1: failing tests `test_petals_are_the_same_for_the_same_time`, `test_petals_fall_and_turn` (y grows for > 90 %, angle changes), `test_petal_count_scales_with_area`, `test_petals_show_on_light_and_dark` (painted on a white and a black image: pink pixels present on both), `test_the_clock_serves_petals` (`wants_motion(replace(light, petals=True))` and `_serves` with a tuple).
- [ ] Step 2: run `python -m pytest tests/test_ui_festive.py -q -p no:cacheprovider` → FAIL (no `petals`).
- [ ] Step 3: implement.
- [ ] Step 4: same command → PASS.

### Task 2: Blossom branch and sakura tree

**Files:** Modify `postterra_sketchmapper/ui/festive_art.py` (`KINDS`, `MOVING`, `SIZES`, `_HANGING`/`_GROUND`, painters), `postterra_sketchmapper/ui/festive_stage.py` (`HANGING["sakura"] = ("blossom_branch", "blossom_branch")`, `GROUND["sakura"] = ("sakura_tree",)`). Test: `tests/test_ui_festive_art.py` (parametrized tests pick up the kinds; append `test_sakura_is_pink`).

- [ ] Step 1: failing test `test_sakura_is_pink` (most opaque pixels of both kinds' blossoms pink: r > 200, r > g + 30, b > g) and `"blossom_branch" in art.MOVING`.
- [ ] Step 2: run `python -m pytest tests/test_ui_festive_art.py -q -p no:cacheprovider` → FAIL.
- [ ] Step 3: implement (branch hangs from the top and sways; tree stands on the bottom, crown sways a little).
- [ ] Step 4: same command → PASS.

### Task 3: The Sakura preset, studio and picker

**Files:** Modify `ui/appearance.py` (`DECORS` + `"sakura"`, `FESTIVE_ORDER` + `"sakura"`, preset `"sakura"`: base light, pink accent, `petals=True`, `decor="sakura"`, `outfit=""`), `ui/theme_studio.py` (`EXTRAS` + `("petals", "Falling petals", …)`, `DECOR_CHOICES` + `("sakura", "Sakura: blossom branch and tree")`). Tests: `tests/test_ui_appearance.py` (update `test_festive_presets` order; add `test_sakura_preset` and `test_petals_round_trip_in_theme_files`), `tests/test_ui_theme_studio.py` (`test_falling_petals_is_an_extra`).

- [ ] Step 1: failing tests: `ap.preset("sakura")` is readable, light base, `petals` and `decor == "sakura"`, `outfit == ""`, last in `FESTIVE_ORDER`; `from_json(to_json(replace(preset("ocean"), petals=True, name="Mine", builtin=False)))` keeps `petals`; an old file without `petals` loads with it off; the studio has a `Falling petals` check box that sets `petals`.
- [ ] Step 2: run `python -m pytest tests/test_ui_appearance.py tests/test_ui_theme_studio.py -q -p no:cacheprovider` → FAIL.
- [ ] Step 3: implement.
- [ ] Step 4: same command, then the whole suite → PASS.
- [ ] Step 5: hidden desktop: `festive_check.py` with `check_khubaib_wears_the_theme check_festive_themes_dress_the_window` → OK; `tools/festive_shots.py` pictures of Sakura for the user; full self-test → exit 0.
