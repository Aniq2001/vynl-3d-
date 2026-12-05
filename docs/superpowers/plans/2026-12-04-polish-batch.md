# Polish batch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add eight polish items to PostTerra SketchMapper:
- a start-up card;
- a high-contrast theme;
- optional sounds;
- an architectural plan look;
- a before/after slider in Present;
- smooth orbiting on huge scenes;
- a map or aerial photo under the design, opening by itself like SketchUp;
- an easier way than SketchUp's to put the design on the map: find the place, then slide and turn the map under the buildings;
- stickers shown on a real photo;
- files in and out made easy: import and export GDB, SLPK, KMZ, OBJ and DAE from one place, with the design's place read from the file.

**Architecture:** Each item gets its own small module wherever the logic can be tested without the window:
- `ui/splash.py`, `ui/sounds.py`, `ui/compare.py`, `ui/lod.py`, `osm.py`, `photo_ground.py`, `place_search.py`, `ui/place_bar.py`, `photo_wrap.py`, `ui/photo_wrap_dialog.py`, `gis_import.py`, `slpk_import.py`, `kmz_import.py`, `ui/gis_import_dialog.py`, `ui/export_dialog.py`;
- additions to `plan.py` and `ui/theme.py`;
- one small addition to Anthony's `geo.py`: a map turn (`Location.rotation`), which old files load without.

`gui.py` changes are thin wiring: menu items, hooks, actors. That keeps each item's diff contained, because Anthony pushes often.

**Tech Stack:** Python 3.13, PySide6 (incl. QtMultimedia), PyVista/VTK 9, numpy, shapely, pyproj, Pillow 11, urllib from the standard library.

**Spec:** `docs/superpowers/specs/2026-12-04-polish-batch-design.md`

## Global Constraints

- No new pip packages. Pillow, numpy, shapely and pyproj are already required.
- Commands:
  - Tests: `python -m pytest -p no:anyio -q`.
  - Self-test: `POSTTERRA_HOME=<scratch> python -X faulthandler -u -m postterra_sketchmapper --selftest <png>`, which prints `more checks: N OK (...)`.
- Tests and the self-test never touch real settings: use the `POSTTERRA_HOME` fixture or env.
- Tests and the self-test make **no network calls**. OSM code takes an `opener` argument, and tests pass a fake.
- OSM tile use:
  - a User-Agent naming the app;
  - "© OpenStreetMap contributors" shown whenever the map is on screen;
  - tiles cached on disk and re-used;
  - no bulk or ahead-of-time downloading, at most 64 tiles per view;
  - tiles fetched only for a design with a Location, while the map switch is on. It's on by default: the map opens by
    itself, like SketchUp.
- The User-Agent is exactly `PostTerra-SketchMapper/<version>`. The version is read with `importlib.metadata.version("postterra-sketchmapper")`, falling back to `"0.1.0"`. No other personal data goes in any request.
- Sounds are made by the app. There are no downloaded assets, and they're **off by default**.
- Scripted edits use `encoding="utf-8"` and keep LF endings. Multi-line Python goes in parentheses, never backslash continuations.
- Qt/VTK rules:
  - Never change widgets inside a VTK render callback: defer with `QTimer.singleShot(0, …)`.
  - Stop animations with `motion.stop()`, and check them with `motion.is_running()`.
- Window pictures come only from `win.grab()` or `dlg.grab()`, or offscreen renders. Never capture the desktop.
- Work on `main`. **Commit only when the user says so, and never push without being asked.** Each task's last step says what to stage, so items can be committed one by one.
- When a commit is allowed, end its message with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **The map opening by itself must never fetch when it shouldn't:**
   - with no Location;
   - with the switch off;
   - on every small edit (only when the design outgrows the mapped area, after a 1 s pause);
   - in tests or the self-test, where `selftest()` installs a fake tile opener before any check runs, so Anthony's
     Location checks can't reach the network.

   Tests: Task 7 `test_the_map_is_fetched_again_only_when_the_design_outgrows_it`, and the opener-call counts in
   `check_the_map_opens_by_itself_under_the_design`.
2. **The map opening while offline with an empty cache:**
   - the UI stays responsive, because the fetch runs in `run_task`;
   - the message says the map couldn't be reached;
   - the switch goes back off, and no grey slab is left under the design.

   Test: Task 7 `test_offline_with_nothing_cached_gives_no_map`.
3. **Editing while Compare is on** (undo, delete a building, move a sticker): the left side's plain copies follow, and nothing stale stays on the left. Test: Task 5 self-test check `check_compare_follows_edits_and_theme`.
4. **Stickers on a photo for a wall with no stickers:** the window says "This wall has no stickers", and Add/Save stay disabled, so no blank picture is saved. Test: Task 8 `test_a_wall_without_stickers_says_so`.
5. **A file from another place:** importing a GDB, SLPK or KMZ into a design that already has a different place. The file lands at its true position, and the status says how far it is from the design, so a wrong file is noticed. Test: Task 10 `test_a_file_far_from_the_design_says_how_far`.

---

### Task 1: Start-up card (item 34)

**Files:**
- Create: `postterra_sketchmapper/ui/splash.py`
- Modify: `postterra_sketchmapper/__main__.py`, `postterra_sketchmapper/gui.py` (`main()` at ~5093)
- Test: `tests/test_ui_splash.py`

**Interfaces:**
- Produces:
  - `wants_card(argv: list[str]) -> bool`
  - `StartCard(theme_name: str, animate: bool, parent=None)`, with:
    - `.title: QLabel` (objectName `StartCardTitle`);
    - `.fill: QColor`;
    - `shine` (a Qt float property, -1 = no shine);
    - `show_card()`;
    - `finish(window: QWidget) -> None`.
  - `show_start_card() -> StartCard`, which creates the QApplication if needed and applies `th.apply_theme(app, store.theme())`.
  - `MIN_SHOW_MS = 600`.
  - `gui.main(argv=None, start_card=None) -> int`
- `splash.py` imports only PySide6, `ui.theme`, `ui.store` and `ui.motion`. It must never import vtk, pyvista or gui.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_card_module_loads_without_the_3d_libraries():
    out = subprocess.run([sys.executable, "-c", "import sys; import postterra_sketchmapper.ui.splash; "
                          "print([m for m in ('vtk','pyvista','postterra_sketchmapper.gui') if m in sys.modules])"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"

def test_no_card_for_the_selftest():
    assert wants_card(["x", "--selftest", "a.png"]) is False and wants_card(["x"]) is True

def test_the_card_names_the_app_and_follows_the_theme(qapp):
    card = StartCard("dark", animate=False)
    assert card.title.text() == "PostTerra SketchMapper"
    assert card.fill == th.qcolor(th.PALETTES["dark"]["glass_strong"])

def test_with_animations_off_there_is_no_shine(qapp):
    card = StartCard("light", animate=False); card.show_card()
    assert card.shine == -1 and not motion.is_running(card, b"shine")

def test_with_animations_on_the_shine_sweeps(qapp):
    motion.set_enabled(True, remember=False)
    card = StartCard("light", animate=True); card.show_card()
    assert motion.is_running(card, b"shine")

def test_the_card_stays_up_at_least_the_minimum_time(qapp):
    card = StartCard("light", animate=False); card.show_card()
    win = QtWidgets.QWidget(); win.show()
    card.finish(win)
    assert card.isVisible()
    QtTest.QTest.qWait(MIN_SHOW_MS + 150)
    assert not card.isVisible()
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_splash.py`
Expected: FAIL with `ModuleNotFoundError: postterra_sketchmapper.ui.splash`

- [ ] **Step 3: Implement `ui/splash.py`**

- **The card:** frameless, `Qt.SplashScreen | Qt.FramelessWindowHint`, a translucent background, 360×200 logical px, centred on the primary screen.
  - It paints a rounded rect (radius 22) filled with `glass_strong` and edged with `glass_edge`.
  - It shows the `icons/app.ico` pixmap at 64 px, the title, and a muted line "Loading the 3D engine…".
- **The shine:** a 30° diagonal white gradient band at 22% alpha, drawn at x = `shine` × (width + band) − band.
- **Animation:** `show_card()` animates `shine` from 0 to 1 over 1400 ms and loops while visible, only when `animate` is true. It also fades `windowOpacity` 0 → 1 over 180 ms.
- **`finish(win)`:**
  - waits until `MIN_SHOW_MS` has passed since `show_card`;
  - fades the card's opacity to 0 over 220 ms when animating, else hides at once;
  - then `close()` and `deleteLater()`.

- [ ] **Step 4: Wire it in**

- `__main__.py`:

  ```python
  card = show_start_card() if wants_card(sys.argv) else None
  from .gui import main
  raise SystemExit(main(start_card=card))
  ```

  The splash import comes first.
- `gui.main` gains `start_card=None`. After `win.show()` it calls:
  - `motion.fade_in(win)` when `motion.enabled()`;
  - `start_card.finish(win)` when a card was given.

- [ ] **Step 5: Run the tests and the self-test**

Run: `python -m pytest -p no:anyio -q tests/test_ui_splash.py`, then the self-test command.
Expected: all PASS, and the self-test prints its OK line, with no card shown for `--selftest`.

- [ ] **Step 6: Picture and stage**

Grab `card.grab()` in light, dark and (after Task 2) contrast into the scratchpad, and look at them. Stage `ui/splash.py`, `__main__.py`, the `gui.py` main hunk and the test. Commit only when the user says so: "Start-up card: a glass card with a soft shine while the 3D engine loads".

---

### Task 2: High-contrast theme (item 31)

**Files:**
- Modify:
  - `ui/theme.py`: `PALETTES`, `VIEW_STYLES`, `_name`, `stylesheet`, `apply_theme`;
  - `ui/store.py:81-89`;
  - `gui.py`: `set_theme` at ~730, the toggle at ~1332, the View menu at ~1387;
  - `ui/topbar.py:182-188`, `ui/library_panel.py:259`, `ui/present.py:210`, `ui/viewbar.py:51`;
  - `selftest_more.py`.
- Test: `tests/test_ui_theme.py`, `tests/test_ui_store.py`

**Interfaces:**
- Produces:
  - `th.THEMES = ("light", "dark", "contrast")`;
  - `th.palette(name) -> dict`;
  - `th.is_glass(name) -> bool` (False only for contrast);
  - a new palette key `on_accent`, the text colour on accent fills: `"#ffffff"` for light and dark, `"#000000"` for contrast;
  - `store.theme()` returns one of THEMES;
  - `MainWindow.theme_actions: dict[str, QAction]`.
- Every `PALETTES["dark" if … else "light"]` becomes `th.palette(theme_name)`.
- **Contrast values:**

  | Key | Value |
  |---|---|
  | bg, panel, field, backdrop | `#000000` |
  | text | `#ffffff` |
  | muted | `#e0e0e0` |
  | line | `#ffffff` |
  | accent, accent_hover, accent_top | `#ffd400` |
  | accent_soft | `#3a3000` |
  | accent_text | `#ffd400` |
  | ok | `#003a00` |
  | ok_text | `#7dff7d` |
  | chip | `#000000` |
  | every `glass*` key | solid, alpha 100% |
  | blobs | `()` |

- **Contrast ViewStyle:**

  | Field | Value |
  |---|---|
  | bg, bg_top, plan_bg, sky_top, sky_bottom | `#000000` |
  | ground | `#1e1e1e` |
  | grid | `#6a6a6a` |
  | label_text | `#ffffff` |
  | label_bg | `#000000` |
  | outline, highlight | `#ffd400` |
  | plan_fill | `#1a1a1a` |
  | plan_line | `#ffffff` |
  | plan_grid | `#2a2a2a` |

- [ ] **Step 1: Write the failing tests**

```python
def _ratio(a, b):  # WCAG contrast ratio of two "#rrggbb"
    ...

def test_contrast_is_a_theme_of_its_own():
    assert "contrast" in th.THEMES and th.view_style("contrast").bg == "#000000"
    assert th.palette("contrast")["accent"] == "#ffd400" and th.palette("nonsense") is th.PALETTES["light"]

def test_contrast_text_reads_at_7_to_1_or_better():
    p = th.palette("contrast")
    for fg in ("text", "muted", "accent"):
        assert _ratio(p[fg], p["panel"]) >= 7
    assert _ratio(p["on_accent"], p["accent"]) >= 7

def test_contrast_has_no_see_through_glass_and_a_plain_backdrop(qapp):
    p = th.palette("contrast")
    assert all(th.qcolor(v).alpha() == 255 for k, v in p.items() if k.startswith("glass"))
    img = th.backdrop("contrast", QtCore.QSize(64, 40))
    assert img.pixelColor(0, 0) == img.pixelColor(63, 39) == QtGui.QColor("#000000")
    assert th.is_glass("light") and not th.is_glass("contrast")

def test_the_contrast_stylesheet_adds_bold_text_thick_borders_and_a_yellow_focus():
    qss, dark = th.stylesheet("contrast"), th.stylesheet("dark")
    assert "font-weight: 600" in qss and "font-weight: 600" not in dark
    assert ":focus" in qss and "2px solid #ffd400" in qss

# tests/test_ui_store.py
def test_the_theme_choice_includes_high_contrast(tmp_home):
    store.set_theme("contrast"); assert store.theme() == "contrast"
    store.set_theme("purple"); assert store.theme() == "light"
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_theme.py tests/test_ui_store.py`
Expected: FAIL on `THEMES` / `palette` missing.

- [ ] **Step 3: Implement it in theme.py and store.py**

- `_name(name)` returns name if it's in THEMES, else "light".
- `stylesheet(name)` appends `_CONTRAST_QSS.substitute(p)` for contrast only, which adds:
  - `* { font-weight: 600; }`;
  - 2 px borders in `$line` on buttons, fields, lists, combos and tabs;
  - a `2px solid $accent` border on `:focus` for buttons, tool buttons, fields, lists and combos;
  - selected items `background: $accent; color: $on_accent`.
- `apply_theme` uses `p["on_accent"]` for `HighlightedText`.
- `store.theme()` and `store.set_theme()` accept all of THEMES.

- [ ] **Step 4: Wire the window**

- `gui.set_theme`:
  - uses `th._name(name)`;
  - sets the GlassBackdrop instance's `.enabled = th.is_glass(name)`;
  - checks `self.theme_actions[name]`.
- The top-bar toggle becomes `"light" if self.theme_name != "light" else "dark"`.
- `topbar.retint` shows the sun icon and the "Light" text whenever the theme isn't light.
- The View menu gets a "Theme" submenu with an exclusive QActionGroup: "Light", "Dark", "High contrast".
- Replace the four `PALETTES[...]` lookups with `th.palette(name)`.
- `selftest_more.py` gets a new check `check_high_contrast_is_solid_and_saved`:
  - `set_theme("contrast")`;
  - `store.theme() == "contrast"`;
  - the plotter background is black;
  - `theme_actions["contrast"].isChecked()`;
  - `set_theme("light")` puts everything back.

  Add it to `CHECKS`.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS, and the self-test count is one higher.

- [ ] **Step 6: Picture and stage**

Take `win.grab()` in contrast on Start, in Select with a building, and in Present, and look for any unreadable text. Stage it. Commit only on request: "High-contrast theme: View → Theme → High contrast".

---

### Task 3: Sounds (item 33)

**Files:**
- Create: `postterra_sketchmapper/ui/sounds.py`
- Modify:
  - `ui/store.py`: `sounds()` and `set_sounds()`;
  - `gui.py`: `__init__` (`self.sounds`), the View menu, `error()` at ~1665, `run_task` at ~1640;
  - `ui/cadtools.py`: `_show_marker` at ~578.
- Test: `tests/test_ui_sounds.py`

**Interfaces:**
- Produces:
  - `KINDS = ("tick", "chime", "error")`, `VOLUME = 0.35`, `MIN_GAP_S = 0.08`, `RATE = 44100`;
  - `tone_wav(kind: str) -> bytes`, a mono 16-bit WAV;
  - `ensure_files() -> dict[str, Path]`, written once to `store.app_data_dir() / "sounds"`;
  - `Sounds(parent=None)`, with:
    - `.enabled: bool`;
    - `set_enabled(on: bool)`, which saves;
    - `play(kind) -> bool` (True when it was asked to play);
    - `._clock` (a callable, `time.monotonic` by default).
- **The sounds:**
  - **tick:** 1800 Hz, 25 ms;
  - **chime:** 660 Hz then 880 Hz, 150 ms each, the second starting at 110 ms;
  - **error:** 220 Hz, 180 ms.
- **Shape:** 3 ms attack, exponential decay, peak 0.45 of full scale.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("kind,longest", [("tick", .05), ("chime", .5), ("error", .25)])
def test_each_sound_is_a_short_quiet_wav_without_clicks(kind, longest):
    w = wave.open(io.BytesIO(tone_wav(kind)))
    assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 44100)
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2") / 32767
    assert len(a) / 44100 <= longest and np.abs(a).max() <= 0.5
    assert abs(a[0]) < 0.02 and abs(a[-1]) < 0.02

def test_the_sound_files_are_written_once_into_the_app_folder(tmp_home):
    paths = ensure_files(); first = {k: p.stat().st_mtime_ns for k, p in paths.items()}
    assert set(paths) == set(KINDS) and all(p.parent == store.app_data_dir() / "sounds" for p in paths.values())
    ensure_files(); assert first == {k: p.stat().st_mtime_ns for k, p in paths.items()}

def test_sounds_are_off_until_switched_on(qapp, tmp_home):
    s = Sounds(); assert s.play("tick") is False
    s.set_enabled(True); assert store.sounds() is True and s.play("tick") is True

def test_a_sound_plays_at_most_once_every_80_ms(qapp, tmp_home):
    s = Sounds(); s.set_enabled(True); t = [0.0]; s._clock = lambda: t[0]
    assert s.play("tick"); t[0] = 0.05; assert not s.play("chime"); t[0] = 0.09; assert s.play("chime")

def test_play_never_raises_when_the_sound_cannot_load(qapp, tmp_home, monkeypatch):
    s = Sounds(); s.set_enabled(True)
    monkeypatch.setattr(sounds, "ensure_files", lambda: (_ for _ in ()).throw(OSError("disk full")))
    assert s.play("error") is False
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_sounds.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ui/sounds.py` and the store flags**

- `store.sounds()` defaults to False.
- `Sounds` makes one `QSoundEffect` per kind on first play, with `setVolume(VOLUME)`.
- Any exception while loading or playing is caught: the sound returns False and is marked broken for the session.

- [ ] **Step 4: Hook the three moments**

- **tick:** in `_show_marker`, after a changed key with `snap is not None`, call `self.sounds.play("tick")` (CadTools is mixed into MainWindow).
- **chime:** in `run_task`, note `time.monotonic()` at the start. In `finish`, play "chime" if more than 1.0 s has passed. In the synchronous branch, never.
- **error:** `error()` plays "error".
- The View menu gets a checkable "Sounds" item, bound to `self.sounds.set_enabled`.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS, and sounds stay off in the self-test.

- [ ] **Step 6: Stage**

Stage it. Commit only on request: "Optional sounds: a tick on snaps, a chime after long jobs, a low tone on errors (off by default)".

---

### Task 4: Architectural plan look (item 7)

**Files:**
- Modify:
  - `postterra_sketchmapper/plan.py`: new functions and a `PlanGeometry.dimensions` field;
  - `gui.py`: `_plan_props` at ~2229, `_plan_overlay` and `_update_plan_overlay` at ~2304, the Show menu;
  - `ui/store.py`: `arch_plan()` (default True) and `set_arch_plan()`.
- Test: `tests/test_plan.py`

**Interfaces:**
- Produces, in plan.py:
  - `hatch_lines(rings: list[tuple[np.ndarray, list[np.ndarray]]], spacing: float, max_lines: int = 20000) -> list[tuple[np.ndarray, np.ndarray]]`
    - *rings* is a list of (exterior XY, [hole XY]);
    - lines run at 45°;
    - spacing doubles until the count is ≤ max_lines.
  - `@dataclass Dimension`, with fields:
    - `line: tuple[np.ndarray, np.ndarray]`;
    - `extensions: list[tuple[np.ndarray, np.ndarray]]`;
    - `ticks: list[tuple[np.ndarray, np.ndarray]]`;
    - `label_pos: np.ndarray`;
    - `text: str`.
  - `dimension_lines(polygon, walls, offset: float) -> list[Dimension]`
    - one per wall, from the wall's first point to its last;
    - offset outward (the walls are from `building_walls`, counter-clockwise exterior, so outward = (dy, −dx)/len);
    - ticks are 45° strokes `offset * 0.35` long through each end;
    - extensions run from the wall end to just past the line;
    - the text is `length_label(length)`.
  - `PlanGeometry.dimensions: list[tuple[int, Dimension]]` (building id, dimension), filled by `plan_geometry` for the same walls it labels. It takes a new keyword `dim_offset: float = 1.0`.
  - `scale_bar_blocks(length_px: float, n: int = 4) -> list[tuple[float, float, bool]]` returns (x0, x1, filled) blocks starting at 0.
  - `north_arrow(cx: float, cy: float, size: float) -> tuple[np.ndarray, np.ndarray]` returns the filled left half and the outlined right half, as triangles. The tip is at (cx, cy + size/2).

- [ ] **Step 1: Write the failing tests**

```python
def _square_with_hole():
    return np.array([[0,0],[10,0],[10,10],[0,10],[0,0]], float), [np.array([[4,4],[6,4],[6,6],[4,6],[4,4]], float)]

def test_hatch_lines_stay_inside_the_footprint_and_out_of_courtyards():
    ext, holes = _square_with_hole(); poly = Polygon(ext, holes)
    segs = hatch_lines([(ext, holes)], 1.0)
    for a, b in segs:
        mid = Point((a + b) / 2)
        assert poly.buffer(1e-6).contains(mid) and abs(abs(b[0]-a[0]) - abs(b[1]-a[1])) < 1e-6

def test_hatch_lines_are_the_asked_spacing_apart():
    ext = np.array([[0,0],[10,0],[10,10],[0,10],[0,0]], float)
    assert 13 <= len(hatch_lines([(ext, [])], 1.0)) <= 15  # 20/√2 ≈ 14.1 diagonal span

def test_a_huge_site_is_hatched_with_at_most_the_line_cap():
    rings = [(np.array([[x,0],[x+10,0],[x+10,10],[x,10],[x,0]], float), []) for x in range(0, 20000, 20)]
    assert len(hatch_lines(rings, 0.01)) <= 20000

def test_dimension_lines_sit_outside_the_wall_with_ticks_at_both_ends():
    poly = box(0, 0, 12, 5); dims = dimension_lines(poly, building_walls(poly), offset=1.0)
    bottom = next(d for d in dims if d.text == length_label(12.0))
    (a, b) = bottom.line
    assert np.allclose(sorted([a[1], b[1]]), [-1, -1]) and np.allclose(sorted([a[0], b[0]]), [0, 12])
    assert len(bottom.ticks) == 2 and bottom.label_pos[1] < -1

def test_plan_geometry_gives_dimensions_for_the_selected_building_only():
    # two buildings, one selected: every dimension's building id is the selected one, 4 for a rectangle
    ...

def test_scale_bar_alternates_black_and_white_blocks():
    assert scale_bar_blocks(200, 4) == [(0, 50, True), (50, 100, False), (100, 150, True), (150, 200, False)]

def test_the_north_arrow_is_half_filled():
    filled, outline = north_arrow(100, 100, 20)
    assert np.allclose(filled.max(axis=0)[1], 110) and filled[:, 0].max() <= 100 + 1e-9 and outline[:, 0].min() >= 100 - 1e-9
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_plan.py`
Expected: FAIL on `ImportError` (`hatch_lines`).

- [ ] **Step 3: Implement the plan.py functions**

`hatch_lines` builds a shapely `MultiLineString` of 45° lines over the union's bounds, intersects it with each ring's Polygon, and returns the pieces as segment pairs.

- [ ] **Step 4: Draw them in the plan views when `store.arch_plan()` is on**

- In `_plan_props`:
  - `mpp = 2 * cam.GetParallelScale() / max(h, 1)`, taken from the plan view's camera;
  - hatch spacing = `max(12 * mpp, 0.2)`;
  - hatching is drawn as 1 px lines in `plan_line` at 45% opacity, above the fills and below the outlines;
  - the outline width goes 2 → 3 (selected: 3 → 4);
  - `g.labels` is replaced by `g.dimensions` drawn as 1 px lines, with the label text actors at `label_pos`;
  - `dim_offset = 18 * mpp`.
- In `_plan_overlay` / `_update_plan_overlay`:
  - the bar becomes filled quads for the `filled` blocks plus an outline rectangle, with "0" under the left end and `f"{length:g} m"` under the right end;
  - the north arrow becomes a filled polygon plus an outline from `north_arrow(nx, h - 56, 26)`, with "N" above.
- The Show menu gets a checkable "Architectural plan" item, bound to `store.set_arch_plan`, which calls `render_plan()`.
- With it off, the plan draws exactly as today.

- [ ] **Step 5: Add a self-test check, then run everything**

Add `check_the_plan_has_hatching_and_dimensions` to `selftest_more.CHECKS`. It selects a building in Plan + 3D and asserts that `len(win._plan_props(g, blds))` with arch on is greater than with arch off.

Run: the full test suite, then the self-test.
Expected: all PASS.

- [ ] **Step 6: Picture and stage**

Grab Plan views in light, dark and contrast. Stage it. Commit only on request: "Architectural plan look: hatching, dimension lines, a striped scale bar and a north arrow".

---

### Task 5: Before/after slider in Present (item 18)

**Files:**
- Create: `postterra_sketchmapper/ui/compare.py`
- Modify:
  - `ui/present.py`: lines 127-129, 154, 173, 198;
  - `gui.py`: wiring at ~472, `set_before` at ~605, `leave_present` at ~551, `render_model` at ~1870, `set_theme`;
  - `tests/test_ui_widgets.py`, wherever it uses `before_after` or `beforeToggled`;
  - `selftest_more.py`.
- Test: `tests/test_ui_compare.py`

**Interfaces:**
- Produces, in compare.py:
  - `window_center_shift(s: float) -> float`, which returns `1 - 1/s`.
  - `CompareSplit(plotter, build_actors: Callable[[], list])`, with:
    - `.active`, `.split`, `.renderer`;
    - `start(s=0.5)`, `set_split(s)` (clamped to 0.05..0.95), `rebuild()`, `set_background(bottom_rgb, top_rgb)`, `stop()`.
  - `CompareHandle(view: QWidget)`, with `moved = Signal(float)` and `set_split(s)`.
- Produces, in present.py:
  - `PresentOverlay.lookChanged = Signal(str)`, emitting "before", "compare" or "after";
  - `set_look(look: str)`;
  - the toggle is `Segmented(["Before", "Compare", "After"])`;
  - `beforeToggled` and `set_before` are removed.
- Produces, in gui: `MainWindow.set_look(look: str)`. The old `set_before(on)` stays and is called by `set_look`.
- **Split mechanics:**
  - the compare renderer sits on layer 1 (`ren_win.SetNumberOfLayers(2)`), with viewport (0, 0, s, 1);
  - `PreserveColorBuffer(0)`, `PreserveDepthBuffer(0)`, `InteractiveOff()`;
  - it shares the main renderer's light collection;
  - an observer on the main renderer's `StartEvent` copies the camera every frame:
    - position, focal point, view up, view angle, parallel flag, parallel scale and clipping range;
    - then `SetWindowCenter(window_center_shift(s), 0)`.
- **Left-side content:**
  - the main window's shared actors named `ground`, `grid` and `points`, when they exist;
  - plus fresh `pv.Actor`s built from `project.model_objects(hidden=…, plain=True, hidden_models=…)`, using `poly_mesh`, `_style_colour(o)` and `_style_actor`;
  - no sticker actors.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_window_centre_shift():
    assert window_center_shift(0.5) == -1.0 and window_center_shift(0.25) == -3.0 and window_center_shift(1.0) == 0.0

@pytest.mark.parametrize("parallel", [False, True])
def test_the_left_part_matches_the_full_picture_pixel_for_pixel(parallel):
    pl = pv.Plotter(off_screen=True, window_size=(400, 300)); pl.set_background("black")
    cube = pv.Cube(center=(0.3, 0, 0)); pl.add_mesh(cube, color="blue", lighting=False)
    pl.camera_position = [(4, -5, 3), (0, 0, 0), (0, 0, 1)]
    if parallel: pl.enable_parallel_projection()
    full = pl.screenshot(return_img=True)[..., :3].any(axis=2)
    split = CompareSplit(pl, lambda: [pv.Actor(mapper=pv.DataSetMapper(cube))])
    split.start(0.5); split.renderer.SetBackground(0, 0, 0)
    left = pl.screenshot(return_img=True)[:, :198, :3].any(axis=2)
    assert (left == full[:, :198]).mean() > 0.995

def test_the_split_follows_the_camera_each_frame(): ...  # azimuth 40°, render, same mask comparison
def test_stopping_removes_the_second_renderer():
    # the number of renderers is back to what it was, and the number of layers too
    ...

def test_the_handle_drags_the_line_and_stays_inside_the_view(qapp):
    view = QtWidgets.QWidget(); view.resize(400, 300); h = CompareHandle(view); got = []
    h.moved.connect(got.append); h.set_split(0.5)
    QTest.mousePress(h, Qt.LeftButton, pos=h.rect().center()); QTest.mouseMove(h, QPoint(100 + h.width()//2, 150))
    QTest.mouseRelease(h, Qt.LeftButton); assert got[-1] == pytest.approx(0.75, abs=0.02)
    # a drag far past the right edge clamps to 0.95

def test_present_offers_before_compare_after(qapp):  # tests/test_ui_widgets.py, replacing the Before/After test
    # bar labels are the three words; clicking "Compare" emits lookChanged("compare"); set_look("before") checks index 0
    ...
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_compare.py tests/test_ui_widgets.py`
Expected: FAIL on the missing `compare` module and the 3-way toggle.

- [ ] **Step 3: Implement compare.py and present.py**

The handle:
- is a child of the view, 28 px wide and full height;
- paints a 2 px white line with a 1 px dark edge and a 26 px round glass knob in the middle, holding a ◂▸ glyph;
- uses `Qt.SplitHCursor`;
- emits `moved(x_centre / view.width())` while dragging;
- re-places itself on the view's resize (event filter).

- [ ] **Step 4: Wire the window**

- `set_look(look)`:
  - **"compare":** `set_before(False)`, then `self.compare.start(0.5)` with the theme's sky colours via `set_background`, then show the handle;
  - **otherwise:** stop the compare, hide the handle, then `set_before(look == "before")`.
- `render_model` calls `self.compare.rebuild()` when it's active.
- `set_theme` updates its background.
- `leave_present` calls `stop()`.
- Add `check_compare_follows_edits_and_theme` to the self-test. It:
  1. enters Present and chooses Compare;
  2. asserts the compare renderer exists and its prop count equals the plain model count + shared actors;
  3. deletes a building, and asserts the count drops by one;
  4. switches theme, and asserts the compare background equals the new `sky_bottom`;
  5. leaves Present, and asserts the renderer is gone.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS.

- [ ] **Step 6: Picture and stage**

Grab Present with Compare at s = 0.4, with the turntable on for one step. Check that the line sits where the knob is, and that the stickers show only on the right. Stage it. Commit only on request: "Present: a Before | Compare | After slider".

---

### Task 6: Smooth on huge scenes (item 36)

**Files:**
- Create: `postterra_sketchmapper/ui/lod.py`, `tools/bench_orbit.py`
- Modify: `gui.py`: `_setup_plotter` (create `self.lod`), `render_points` at ~1835, `render_model` at ~1870.
- Test: `tests/test_lod.py`

**Interfaces:**
- Produces:
  - `LIGHT_POINTS = 300_000`, `BIG_MODEL_TRIS = 200_000`, `MODEL_KEEP = 0.15`, `RESTORE_MS = 250`.
  - `light_points(mesh: pv.PolyData, n=LIGHT_POINTS) -> pv.PolyData`
    - an rng(0) subset with point arrays sliced;
    - returns *mesh* itself when it has ≤ n points.
  - `light_mesh(mesh: pv.PolyData, keep=MODEL_KEEP) -> pv.PolyData`
    - uses `vtkQuadricDecimation` with TargetReduction `1 - keep`, VolumePreservation on, AttributeErrorMetric on and TCoordsAttribute on.
  - `LevelOfDetail(interactor, render: Callable[[], None])`, with:
    - `register(key: str, actor, make_light: Callable)`;
    - `forget(prefix: str)`;
    - `is_light() -> bool`;
    - `light_copy(key) -> pv.PolyData | None`;
    - `.built: int` (a counter, for tests).
- **Rules:**
  - Light copies are built in `QThreadPool` from a `copy(deep=True)` taken on the main thread. They're cached by `(key, id(full), full.n_points, full.n_cells)`, and registering the same data again builds nothing.
  - **StartInteractionEvent:** cancel the restore timer and swap every ready light copy into its actor's mapper.
  - **EndInteractionEvent:** start the RESTORE_MS single-shot, which swaps the full meshes back and calls `render()`. Wheel zoom sends Start/End on every tick, and the timer keeps it light between ticks.
  - The turntable sends no interaction events, so it keeps full detail.

- [ ] **Step 1: Write the failing tests**

```python
def test_light_points_keep_300k_points_and_their_colours():
    cloud = pv.PolyData(np.random.default_rng(1).random((1_000_000, 3))); cloud["RGB"] = np.zeros((1_000_000, 3), np.uint8)
    lite = light_points(cloud); assert lite.n_points == 300_000 and lite["RGB"].shape == (300_000, 3)

def test_a_small_cloud_is_left_as_it_is():
    cloud = pv.PolyData(np.zeros((1000, 3))); assert light_points(cloud) is cloud

def test_a_big_model_is_cut_to_about_15_percent():
    s = pv.Sphere(theta_resolution=500, phi_resolution=500); lite = light_mesh(s)
    assert 0.10 * s.n_cells <= lite.n_cells <= 0.20 * s.n_cells and np.allclose(lite.bounds, s.bounds, atol=0.01)

def test_a_textured_model_keeps_its_texture_coordinates():
    s = pv.Sphere(theta_resolution=300, phi_resolution=300).texture_map_to_sphere(inplace=False)
    assert light_mesh(s).active_texture_coordinates is not None

def test_the_light_copy_shows_while_the_camera_moves_and_full_detail_returns(qapp):
    iren = vtk.vtkRenderWindowInteractor(); cloud = pv.PolyData(np.random.default_rng(2).random((400_000, 3)))
    actor = pv.Actor(mapper=pv.DataSetMapper(cloud)); lod = LevelOfDetail(iren, render=lambda: None)
    lod.register("points", actor, light_points); _wait_until(lambda: lod.light_copy("points") is not None)
    iren.InvokeEvent("StartInteractionEvent"); assert actor.mapper.GetInput().GetNumberOfPoints() == 300_000
    iren.InvokeEvent("EndInteractionEvent"); QTest.qWait(RESTORE_MS + 100)
    assert actor.mapper.GetInput().GetNumberOfPoints() == 400_000 and not lod.is_light()

def test_light_copies_are_made_once_per_change(qapp): ...  # register the same mesh twice → lod.built == 1
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_lod.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `ui/lod.py`**

- [ ] **Step 4: Measure, then wire the window**

1. Write `tools/bench_orbit.py`. It runs offscreen at 1280×800 on a synthetic scene: 3 M random points with RGB, plus 4 spheres of about 500 k triangles each, one textured. It times 60 frames of `camera.Azimuth(3)` + render, full and then light, and prints:
   - `full: X ms/frame, light: Y ms/frame`;
   - `light copies built in Z s`.
2. Run it **before** wiring, and note the numbers.
3. Wire it in:
   - `render_points` calls `self.lod.forget("points")`, then registers `"points"` when the cloud has more than LIGHT_POINTS points;
   - `render_model` calls `forget("model_")`, then registers `f"model_{i}"` for each mesh with more than BIG_MODEL_TRIS cells.
4. Add `check_the_view_goes_light_while_the_camera_moves` to the self-test. It loads a 1 M-point synthetic cloud, waits for its light copy, and then:
   - drags with `QTest` on `plotter.interactor` with the orbit button (the left button, as `_setup_plotter`'s style uses), and asserts `lod.is_light()` mid-drag;
   - releases and waits 400 ms, and asserts `not is_light()`;
   - runs one `_turn_step()` without a drag, and asserts it isn't light.

- [ ] **Step 5: Run the tests, self-test and bench**

Run: the full test suite, the self-test, then `python tools/bench_orbit.py`.
Expected: all PASS, and the bench's light ms/frame is clearly lower than full. Put the before and after numbers in the commit message.

- [ ] **Step 6: Stage**

Stage it. Commit only on request: "Smooth orbiting on huge scenes: light copies while the camera moves (full X → light Y ms/frame)".

---

### Task 7: Map under the design: OpenStreetMap and your own photo (item 11)

**Files:**
- Create:
  - `postterra_sketchmapper/osm.py` (no Qt);
  - `postterra_sketchmapper/photo_ground.py` (no Qt);
  - `postterra_sketchmapper/ui/maplayer.py`, the window side mixed into MainWindow like `MapTools`.
- Modify:
  - `gui.py`: the Show menu, the ☰ File menu, `render_ground` (hide the grid while the map is on), the mixin list, `set_theme` (recolour the credit), the end of `render_model` (call `map_follow()`), `selftest()` (install a fake tile opener before any check);
  - `ui/maptools.py`: call `self.map_follow()` after the Location… window is OK'd;
  - `ui/store.py`: `map_on()` (default True) and `set_map_on()`;
  - `project.py`: `add_photo_ground`.
- Test: `tests/test_osm.py`, `tests/test_photo_ground.py`

**Interfaces:**
- Produces, in osm.py:
  - `TILE = 256`, `MAX_TILES = 64`, `MAX_ZOOM = 19`;
  - `TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"`;
  - `CREDIT = "© OpenStreetMap contributors"`;
  - `USER_AGENT`;
  - `class MapOffline(Exception)`.
  - `lonlat_to_pixel(lon, lat, z) -> tuple[float, float]`, in global Web Mercator pixels.
  - `metres_per_pixel(lat, z) -> float`, which is `156543.03392 * cos(lat) / 2**z`.
  - `pick_zoom(lon0, lat0, lon1, lat1) -> int`: the largest z ≤ MAX_ZOOM with `metres_per_pixel ≥ 0.3` whose tile count is ≤ MAX_TILES.
  - `design_area(bounds_xy: tuple[float, float, float, float]) -> tuple[float, float, float, float]`: local xmin, ymin, xmax, ymax with a margin of `max(40, 0.3 * size)` per axis.
  - `needs_refetch(mapped_xy, design_xy) -> bool`: True when nothing is mapped yet, or when the design's bounds reach outside the mapped area.
  - `TileCache(root: Path)`, with `.path(z, x, y)`, `.get(z, x, y) -> bytes | None` and `.put(z, x, y, data)`.
  - `fetch_tile(z, x, y, cache, opener=urllib.request.urlopen, timeout=10) -> bytes`. Its only header is the User-Agent, and it raises MapOffline on `URLError` or `OSError`.
  - `map_image(frame: GeoFrame, area_xy, cache, opener=…) -> MapImage`.
  - `@dataclass MapImage`, with fields `image: PIL.Image`, `origin_px: tuple[float, float]`, `z: int`, `missing: int` and `offline: bool`. Missing tiles are filled `#dddddd`. `offline` means at least one fetch failed.
  - `drape_mesh(frame, area_xy, m: MapImage, z_height: float, n: int = 33) -> pv.PolyData`
    - an n×n grid over area_xy;
    - per-vertex `(u, v)`, computed as `(px - ox) / W` and `1 - (py - oy) / H` from `lonlat_to_pixel(frame.lonlat(...))`.
- Produces, in photo_ground.py:
  - `WORLD_EXTS = {".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw", ".tif": ".tfw", ".tiff": ".tfw"}`, plus `.wld` for any photo.
  - `read_world_file(image_path) -> tuple[float, …] | None`, the six numbers A D B E C F.
  - `world_corners(wf, width, height) -> np.ndarray (4, 2)` in the order UL, UR, LR, LL, at pixel **edges** (±0.5).
  - `ground_part(image: np.ndarray, corners_local: np.ndarray (4,2)) -> MeshPart`: 2 triangles with uv, UL→(0,1), UR→(1,1), LR→(1,0), LL→(0,0).
- Produces, in the window: `MainWindow.map_follow()`. When the switch is on and the design has a Location, it starts a 1 s single-shot. On timeout, if `needs_refetch(...)` is true or the Location changed since the last map, it fetches. Otherwise it does nothing, and it never shows a message by itself.
- Produces, in project.py: `add_photo_ground(image_path, corners=None) -> ModelObject` (one undo step).
  - **With corners**, given in world coordinates, the photo is placed at `corners - offset[:2]` and stands on `ground_z() + 0.005`.
  - **Without corners**, it's centred on the design's bounds and sized so its longest side is `1.3 ×` the design's longest side (20 m when the scene is empty).
  - Either way it's stored as a ModelObject named after the photo, so it's saved inside the project file the way models already are, and Move, Rotate, Scale, layers and Lock work on it.

- [ ] **Step 1: Write the failing tests**

```python
def test_web_mercator_pixels_match_known_tiles():
    assert lonlat_to_pixel(0, 0, 1) == pytest.approx((256, 256))
    x, y = lonlat_to_pixel(-0.1276, 51.5072, 10); assert (int(x // 256), int(y // 256)) == (511, 340)

def test_the_zoom_gives_about_half_a_metre_and_at_most_64_tiles():
    assert pick_zoom(101.70, 3.15, 101.7011, 3.1508) == 18          # ~120 × 90 m in Kuala Lumpur: 0.6 m/px
    z = pick_zoom(101.6, 3.0, 101.8, 3.2); assert _tile_count(z, 101.6, 3.0, 101.8, 3.2) <= 64

def test_the_area_has_a_margin_of_40m_or_30_percent():
    assert design_area((0, 0, 10, 10)) == (-40, -40, 50, 50)
    assert design_area((0, 0, 1000, 500)) == (-300, -150, 1300, 650)

def test_tiles_come_from_the_cache_without_the_network(tmp_path):
    c = TileCache(tmp_path); c.put(18, 1, 2, b"png")
    assert fetch_tile(18, 1, 2, c, opener=_never) == b"png"

def test_a_fetch_sends_only_the_app_name(tmp_path):
    seen = []; fetch_tile(18, 1, 2, TileCache(tmp_path), opener=_recording(seen))
    req = seen[0]; assert req.full_url == "https://tile.openstreetmap.org/18/1/2.png"
    assert dict(req.header_items()) == {"User-agent": USER_AGENT} and USER_AGENT.startswith("PostTerra-SketchMapper/")

def test_offline_raises_map_offline(tmp_path):
    with pytest.raises(MapOffline): fetch_tile(18, 1, 2, TileCache(tmp_path), opener=_offline)

def test_the_map_is_fetched_again_only_when_the_design_outgrows_it():
    mapped = design_area((0, 0, 20, 10))
    assert needs_refetch(None, (0, 0, 20, 10)) and not needs_refetch(mapped, (2, 2, 25, 12))
    assert needs_refetch(mapped, (0, 0, 200, 10))

def test_offline_with_nothing_cached_gives_no_map(tmp_path):
    m = map_image(_frame(), (0, 0, 50, 50), TileCache(tmp_path), opener=_offline)
    assert m.offline and m.missing == _tiles_needed(m)          # the window shows the message and no map

def test_the_texture_follows_a_turned_map_grid():
    # frame with EPSG 32647 far from the central meridian (grid north ≠ true north): the uv corners are not
    # an axis-aligned rectangle, and each vertex's uv equals the independently computed pixel ratio
    ...

# tests/test_photo_ground.py
@pytest.mark.parametrize("img,side", [("a.jpg", "a.jgw"), ("a.png", "a.pgw"), ("a.tif", "a.tfw"), ("a.jpg", "a.wld")])
def test_a_world_file_next_to_the_photo_is_found(tmp_path, img, side): ...

def test_world_corners_use_pixel_edges_not_centres():
    wf = (0.5, 0.0, 0.0, -0.5, 1000.25, 1999.75)
    assert np.allclose(world_corners(wf, 100, 50), [[1000, 2000], [1050, 2000], [1050, 1975], [1000, 1975]])

def test_a_photo_with_a_world_file_lands_at_its_place_minus_the_offset(tmp_path): ...  # offset (1000,1900,0) → x 0..50, y 75..100
def test_a_plain_photo_lies_under_the_design_centre_sized_to_the_design(tmp_path): ...
def test_the_photo_ground_survives_save_and_open(tmp_path): ...  # same bounds and image size after Project.open
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_osm.py tests/test_photo_ground.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement osm.py, photo_ground.py and `Project.add_photo_ground`**

The tile cache goes in `store.app_data_dir() / "tiles"`, which the window passes in. osm.py itself has no Qt or store import.

- [ ] **Step 4: Wire the window (`ui/maplayer.py`)**

- **The map opens by itself, like SketchUp:** `map_follow()` runs at the end of `render_model()`, which covers opening a project and imports, and after Location… is OK'd. A design with a Location gets its map with no extra step.
- **"Map under the design"** is checkable, in the Show menu. It's on by default, and the choice is saved via `store.set_map_on`.
  - Choosing it on a design with **no Location** shows a message with a "Put the design on the map…" button (Task 8) and a "Location…" button that runs `self.location_dialog().exec()`.
  - **Fetching:** `run_task("Getting the map…", fn, on_done)`. `fn` builds the MapImage and the drape mesh, at `ground_z() + 0.01`.
  - **`on_done`:**
    - adds actor `osm_map` with `texture=pv.Texture(np.asarray(image))`, `lighting=False` and `pickable=False`;
    - hides the `grid` actor;
    - shows the credit;
    - with `offline` and `missing > 0`, shows the status message "Couldn't reach OpenStreetMap: showing the map pieces saved earlier."
    - with every tile missing, adds no actor, unchecks the switch, and shows the message "Couldn't reach OpenStreetMap, and no map of this place is saved yet."
  - **Unchecking** removes the actor and the credit, shows the grid again, and stops `map_follow()` from fetching.
- **The credit** is a `vtkTextActor` with `CREDIT` at font 10:
  - label text colour, on `label_bg` at 0.75 opacity;
  - right-justified at viewport x = `0.86·w − 6`, y = 6, so it sits left of the axes widget;
  - repositioned on the main renderer's StartEvent;
  - recoloured in `set_theme`.
- **"Put an aerial photo under the design…"** is in the Show menu and the ☰ File menu.
  - It opens a file dialog for the image kinds.
  - With a world file, the photo goes in exactly, and the status says "Placed by its world file".
  - Otherwise it's placed at the design's centre, and the status says "Move, rotate and scale it to line it up, then Lock its layer".
  - Then `render_model()`.
- `selftest()` sets `win._map_opener` to a fake before any check runs. The fake serves one generated PNG and counts its calls, so no check (Anthony's Location checks included) can reach the network.
- Add `check_the_map_opens_by_itself_under_the_design` to the self-test:
  - set a Location with `project.set_location(lat=…, lon=…)` and `render_model()`, without touching the switch; then wait 1.2 s;
  - assert the `osm_map` actor and the credit are visible and the grid is hidden;
  - add a building 500 m away and wait 1.2 s, and assert the opener was called again; nudge a building by 1 m, and assert it wasn't;
  - switch theme, and assert the credit colour changed;
  - switch the map off, and assert the grid is back;
  - add a photo without a world file, and assert a model named after it exists under the design centre.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS, with no network access. A socket guard in the self-test check catches any real connection.

- [ ] **Step 6: Try it live (user-visible, needs network)**

Run the app on a design with a Location, and check:
- the map appears under the buildings by itself;
- the credit shows;
- the cache folder has ≤ 64 tiles.

Stage it. Commit only on request: "Map under the design: OpenStreetMap street map or your own aerial photo".

---

### Task 8: Put the design on the map, the easy way (item 11, asked for on 2026-12-04)

Easier than SketchUp:
- no area to select and nothing to pin: the map arrives under the design already;
- the building never moves: you slide and turn the **map** under it until it lines up.

**Files:**
- Create:
  - `postterra_sketchmapper/place_search.py` (no Qt);
  - `postterra_sketchmapper/ui/place_bar.py`.
- Modify:
  - `postterra_sketchmapper/geo.py` (Anthony's): `Location.rotation`, plus its use in `GeoFrame` for lat/lon locations only;
  - `ui/maplayer.py`: map drag and turn;
  - `gui.py`: the menu items, and a button on the Export page next to Location….
- Test: `tests/test_place_search.py`, `tests/test_geo_rotation.py`, `tests/test_ui_place_bar.py`

**Interfaces:**
- Produces, in place_search.py:
  - `parse_place(text) -> tuple[float, float] | None`: (lat, lon) from "3.139, 101.687", "3.139 101.687", or a Google Maps link (`@lat,lon,` or `?q=lat,lon`). Offline. None when the text is an address.
  - `search(text, opener=urllib.request.urlopen, limit=5) -> list[Place]`:
    - `@dataclass Place(name: str, lat: float, lon: float)`;
    - fetches `https://nominatim.openstreetmap.org/search?format=jsonv2&limit=5&q=<text>`;
    - the only header is the User-Agent;
    - at most 1 request per second (a module-level clock);
    - raises `MapOffline` when offline.
  - `origin_for(place_lat, place_lon, centre_xy, rotation=0.0) -> tuple[float, float]`: the lat/lon of local (0, 0) such that the design's centre sits on the place.
- Produces, in geo.py:
  - `Location.rotation: float = 0.0`, in degrees clockwise from true north to the design's +Y;
  - `to_dict()` writes it only when it's non-zero, and the loader reads it with a default of 0, so old files are unchanged;
  - `GeoFrame` rotates local XY before the lat/lon transform: `E = x·cosθ + y·sinθ`, `N = −x·sinθ + y·cosθ`;
  - EPSG locations ignore rotation, because they're already exact.
- Produces, in place_bar.py: `PlaceBar(opener=urllib.request.urlopen, parent=None)`, a QWidget glass bar across the top of the 3D view, with:
  - `.field: QLineEdit`, placeholder "Find a place: an address, “lat, lon” or a Google Maps link";
  - `.results: QListWidget` (hidden when there's 0 or 1 result);
  - `.done_btn`, `.note: QLabel`;
  - signals `placeChosen(float lat, float lon)` and `finished()`.
- Produces, in the window: `MainWindow.start_placing()` and `MainWindow.finish_placing()`.

- [ ] **Step 1: Write the failing tests**

```python
def test_coordinates_and_google_maps_links_are_read_without_the_network():
    assert parse_place("3.139, 101.687") == (3.139, 101.687) and parse_place("3.139 101.687") == (3.139, 101.687)
    assert parse_place("https://www.google.com/maps/place/X/@3.1390,101.6869,17z") == (3.139, 101.6869)
    assert parse_place("Jalan Ampang, Kuala Lumpur") is None and parse_place("95, 200") is None

def test_a_search_sends_the_words_and_the_app_name_only():
    seen = []; search("Jalan Ampang", opener=_recording(seen, [{"display_name": "A", "lat": "3.1", "lon": "101.7"}]))
    url = seen[0].full_url; assert url.startswith("https://nominatim.openstreetmap.org/search?") and "Jalan+Ampang" in url
    assert dict(seen[0].header_items()) == {"User-agent": USER_AGENT}

def test_searches_are_at_most_one_a_second(monkeypatch): ...  # two quick searches: the second waits ≥ 1 s (fake clock/sleep)

def test_the_design_centre_lands_on_the_place():
    lat0, lon0 = origin_for(3.139, 101.687, (50.0, 20.0))
    f = GeoFrame(Location(lat=lat0, lon=lon0)); lon, lat, _ = f.lonlat([[50, 20, 0]])[0]
    assert (lat, lon) == pytest.approx((3.139, 101.687), abs=1e-7)

# tests/test_geo_rotation.py
def test_a_turned_location_turns_the_north_arrow():
    assert GeoFrame(Location(lat=3.1, lon=101.7, rotation=30)).north_azimuth((0, 0)) == pytest.approx(30, abs=0.01)

def test_rotation_is_saved_only_when_set_and_old_files_still_load():
    assert "rotation" not in Location(lat=1, lon=2).to_dict() and Location(lat=1, lon=2, rotation=5).to_dict()["rotation"] == 5
    # the loader given {"lat": 1, "lon": 2} → rotation 0

def test_an_epsg_location_ignores_rotation(): ...  # same lonlat with rotation 0 and 30

# tests/test_ui_place_bar.py
def test_pasting_coordinates_places_at_once_without_searching(qapp):
    bar = PlaceBar(opener=_never); got = []; bar.placeChosen.connect(lambda a, b: got.append((a, b)))
    bar.field.setText("3.139, 101.687"); QTest.keyClick(bar.field, Qt.Key_Return); assert got == [(3.139, 101.687)]
def test_several_results_are_listed_and_one_click_places(qapp): ...
def test_offline_search_says_to_paste_coordinates(qapp): ...  # note mentions "lat, lon"
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_place_search.py tests/test_geo_rotation.py tests/test_ui_place_bar.py`
Expected: FAIL with `ModuleNotFoundError` / `TypeError` (no `rotation`).

- [ ] **Step 3: Implement place_search.py, Location.rotation and PlaceBar**

Searching runs through `run_task`, so the window never waits on the network. Credit "Search © OpenStreetMap contributors" in the bar's note.

- [ ] **Step 4: The placing flow in the window**

1. **Starting:** "Put the design on the map…" is in the ☰ File menu and the Show menu, and is a button on the Export page next to Location….
   - It turns the map on and shows the PlaceBar.
   - It moves the camera to look straight down at the design (keeping the 3D view).
   - The status says "Find the place, then drag the map to line it up. The buildings stay where they are."
2. **`placeChosen(lat, lon)`:**
   - `project.checkpoint()` once per placing session;
   - `project.set_location(lat=…, lon=…)` with the `origin_for` result and rotation 0;
   - `map_follow()` without the 1 s wait.
3. **While the bar is open:**
   - a left drag that starts on the map (not on a building) **slides the map**;
   - a drag on the round **turn handle** (a glass knob 40 px outside the map's top edge) **turns it** about the design centre;
   - the wheel zooms as usual.

   **During the drag:**
   - only the map actor's user transform changes, so it stays smooth;
   - the Location doesn't change yet.

   **On release:**
   - the drag is converted into a new origin and rotation (sliding the map by d moves the origin by −d; turning it by α adds −α to the rotation);
   - `set_location` is called;
   - the drape is rebuilt.

   Tiles are fetched only when `needs_refetch` says the design left the mapped area.
4. **"Done", or Esc:**
   - hides the bar and keeps the Location;
   - the whole session is one undo step;
   - the status says "Placed on the map: <lat, lon>, turned <θ>°".
5. **An EPSG location** is already exact. "Put the design on the map…" then says so and offers to switch to a lat/lon place, which needs a Yes.

Self-test check `check_putting_the_design_on_the_map_moves_only_the_map`. It uses the fake tile opener and coordinates, so there's no search.
1. Record every building's polygon bounds.
2. `start_placing()`, then paste "3.139, 101.687".
3. Simulate a slide of the map by (10, 0) m with the window's `_map_drag_end(dx, dy, dangle)`, then a turn of 15°.
4. Assert:
   - the building bounds are unchanged;
   - the Location's rotation is −15 ± 0.01;
   - the design centre's lat/lon moved about 10 m west;
   - one undo restores no Location.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS, with no network access.

- [ ] **Step 6: Try it live (needs network)**

1. Search a real address.
2. Check that the map appears under the buildings by itself.
3. Drag and turn the map until a road lines up.
4. Export a KMZ, open it in Google Earth (if installed), and check the buildings sit on the same spot.

Stage it. Commit only on request: "Put the design on the map: find the place, slide and turn the map under the buildings".

---

### Task 9: Stickers on a real photo (item 20)

**Files:**
- Create:
  - `postterra_sketchmapper/photo_wrap.py` (no Qt);
  - `postterra_sketchmapper/ui/photo_wrap_dialog.py`.
- Modify: `gui.py`, adding "Stickers on a photo…" to the ☰ File menu and a button on the Present/Export page next to the existing export buttons.
- Test: `tests/test_photo_wrap.py`, `tests/test_ui_photo_wrap.py`

**Interfaces:**
- Produces, in photo_wrap.py:
  - `perspective_coeffs(src_quad, dst_quad) -> tuple[float, ...]`: the 8 PIL PERSPECTIVE coefficients that map **dst** (output) pixels to **src** pixels.
  - `@dataclass WallFrame`, with fields `origin`, `u` (unit XY along the wall), `n` (outward), `length`, `base_z` and `top_z`.
  - `wall_frame(building, wall_index) -> WallFrame`
    - built on the chord from the wall's first point to its last;
    - `top_z = max(roof_z, top_z or roof_z)`.
  - `wall_stickers(project, building_id, wall_index) -> list`: stickers whose decal has cells within 0.10 m of the wall plane and inside 0 ≤ u ≤ length.
  - `wall_sticker_image(project, building_id, wall_index, px_per_m=100, max_px=4096) -> PIL.Image (RGBA)`
    - an offscreen pyvista Plotter rendering only the clipped decal cells, with their textures and `lighting=False`;
    - parallel camera looking along −n, view up z;
    - window `(length, top−base) × px_per_m`, scaled down to fit max_px;
    - `screenshot(transparent_background=True)`.
  - `place_on_photo(photo: PIL.Image, sticker: PIL.Image, corners_px: list[tuple[float, float]], blend: float = 0.15) -> PIL.Image`
    - the corners are BL, BR, TR, TL;
    - per pixel: `out = photo·(1−a) + (s·(1−blend) + s·photo/255·blend)·a`.
- Produces, in the dialog: `PhotoWrapDialog(project, building_id=None, wall_index=None, parent=None)`, with:
  - `.canvas: PhotoCanvas`, with `set_photo(QImage)`, `corners() -> list[QPointF]` (photo px), `set_corners(list)` and `cornersChanged`;
  - `.building`, `.wall` (QComboBox), `.add_btn`, `.save_btn`, `.note: QLabel`;
  - `load_photo(path)`, `result() -> PIL.Image`, `add_wall()`, `save(path)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_perspective_coeffs_map_the_corners():
    src = [(0, 100), (200, 100), (200, 0), (0, 0)]; dst = [(50, 280), (350, 260), (330, 40), (70, 60)]
    a, b, c, d, e, f, g, h = perspective_coeffs(src, dst)
    for (x, y), (sx, sy) in zip(dst, src):
        w = g * x + h * y + 1
        assert ((a*x + b*y + c) / w, (d*x + e*y + f) / w) == pytest.approx((sx, sy), abs=1e-6)

def test_a_red_wall_picture_lands_inside_the_four_corners():
    photo = Image.new("RGB", (400, 300), (128, 128, 128)); red = Image.new("RGBA", (200, 100), (255, 0, 0, 255))
    out = place_on_photo(photo, red, [(50, 280), (350, 260), (330, 40), (70, 60)])
    assert out.getpixel((200, 160))[0] > 200 and out.getpixel((10, 10)) == (128, 128, 128)

def test_the_photo_light_shows_through_slightly():
    photo = Image.new("RGB", (100, 100), (0, 0, 0)); red = Image.new("RGBA", (10, 10), (255, 0, 0, 255))
    out = place_on_photo(photo, red, [(0, 100), (100, 100), (100, 0), (0, 0)])
    assert out.getpixel((50, 50))[0] == pytest.approx(217, abs=3)

def test_clear_parts_of_the_sticker_picture_leave_the_photo_alone(): ...

def test_the_wall_picture_shows_the_wall_stickers_from_base_to_roof():
    # Project with box(0,0,10,6) building base 0 roof 5, a 4 m red sticker centred on the y=0 wall
    img = wall_sticker_image(prj, bid, 0, px_per_m=20)
    assert img.size == (200, 100) and img.getpixel((100, 50))[3] > 200 and img.getpixel((5, 5))[3] == 0

def test_a_sticker_round_the_corner_is_cut_at_the_wall_edge(): ...  # sticker centred on the corner: right half alpha 0 past u = length

# tests/test_ui_photo_wrap.py
def test_the_handles_start_as_a_rectangle_in_the_middle(qapp): ...  # corners at 25/75 % × 30/80 % of the photo
def test_a_wall_without_stickers_says_so(qapp):
    dlg = PhotoWrapDialog(_project_with_plain_wall()); dlg.load_photo(_photo())
    assert "no stickers" in dlg.note.text() and not dlg.add_btn.isEnabled() and not dlg.save_btn.isEnabled()
def test_add_another_wall_keeps_the_earlier_one(qapp): ...  # two walls placed in different quads: both coloured in result()
def test_the_window_saves_jpg_and_png(qapp, tmp_path): ...  # files open with PIL, size = photo size, JPG is RGB
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_photo_wrap.py tests/test_ui_photo_wrap.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement photo_wrap.py**

`perspective_coeffs` solves the 8×8 linear system with `np.linalg.solve`. `place_on_photo` warps with `sticker.transform(photo.size, Image.PERSPECTIVE, coeffs, Image.BICUBIC)` and blends in numpy.

- [ ] **Step 4: Implement the dialog and wire it in**

- **PhotoCanvas** paints the current `result()` scaled to fit, plus 4 round handles (labels BL, BR, TR, TL) joined by a 1 px accent outline. The handles can be dragged, and `cornersChanged` fires on release and, throttled to 60 ms, while dragging.
- **The wall's sticker picture** is cached per (building, wall) and re-rendered only when the wall changes.
- **`add_wall()`** freezes the current wall's warped layer into the base image, and the handles reset to the middle rectangle for the next wall.
- **Saving:** "Save picture…" opens a file dialog, PNG or JPG; JPG is saved as RGB at quality 92.
- **The default wall** is `win.selected_wall` when one is chosen, else the first wall with stickers.
- **Self-test:** add `check_stickers_on_a_photo_window_opens_on_the_chosen_wall`. It opens the dialog non-modally, loads a generated photo, asserts `result().size` equals the photo size, and closes it.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS.

- [ ] **Step 6: Picture and stage**

Take `dlg.grab()` with a generated house-front photo and a sticker wall placed, and look at it. Stage it. Commit only on request: "Stickers on a photo: see a wall's stickers on a real photo of the building".

---

### Task 10: Read GDB, SLPK and KMZ (files in and out, part 1)

**Files:**
- Create (all without Qt):
  - `postterra_sketchmapper/gis_import.py`;
  - `postterra_sketchmapper/slpk_import.py`;
  - `postterra_sketchmapper/kmz_import.py`.
- Modify:
  - `postterra_sketchmapper/geo.py`: `GeoFrame.to_local`;
  - `postterra_sketchmapper/project.py`: `import_geo`.
- Test: `tests/test_gis_import.py`, `tests/test_slpk_import.py`, `tests/test_kmz_import.py`, `tests/test_geo_rotation.py` (to_local)

**Interfaces:**
- Produces, in geo.py: `GeoFrame.to_local(xyz, crs="EPSG:4326") -> np.ndarray (N, 3)`.
  - It's the inverse of `projected` and `lonlat`, including Task 8's rotation.
  - Heights: an ellipsoidal or sea-level height h becomes `h - z_shift`, the same rule `lonlat` uses in reverse.
- Produces, in gis_import.py:
  - `wkb_triangles(wkb: bytes) -> np.ndarray (N, 3, 3)`.
    - It accepts Polygon, MultiPolygon, GeometryCollection, PolyhedralSurface, TIN and Triangle, with Z either as ISO (+1000) or as the EWKB flag `0x80000000`, in either byte order.
    - Faces with more than 3 points are triangulated in their own plane: Newell normal, then project to 2D, then `shapely.constrained_delaunay_triangles`.
  - `resolve_gdb(path) -> str`: a GDAL path for a `.gdb` folder, a `.gdb.zip` (`/vsizip/…`), a folder holding exactly one `.gdb`, or any file inside a `.gdb`. Raises ValueError "No geodatabase in …".
  - `@dataclass GdbLayer`, with fields:
    - `name: str`;
    - `kind: str`, one of "polygons", "solids", "lines", "points" or "table";
    - `count: int`;
    - `epsg: int | None`;
    - `height_field: str | None`;
    - `ours: bool` (True for our own export's layer names and fields);
    - `triangles: int` (for solids).
  - `read_gdb_layers(path) -> list[GdbLayer]`.
    - It first registers pyogrio's missing "Unknown Z" type with `pyogrio._geometry.GEOMETRY_TYPES.setdefault(-2147483648, "Unknown Z")`.
    - If that table is gone in a later pyogrio, it raises ValueError "This geodatabase needs an update of pyogrio".
  - `HEIGHT_FIELDS`, matched case-insensitively in this order: `height`, `height_m`, `bldg_height`, `bldgheight`, `measuredheight`, `roof_height`, `hoehe`. Then the pair `BaseZ`/`RoofZ` (our own).
  - `read_gdb(path, layers: list[str]) -> GisData`, with fields:
    - `epsg`;
    - `footprints: list[Footprint(name, rings_real: list[np.ndarray], base: float | None, roof: float | None, layer: str)]`;
    - `meshes: list[(name, layer, triangles_real (N, 3, 3))]`.
- Produces, in slpk_import.py: `read_slpk(path) -> SlpkData(wkid: int, parts: list[MeshPart])`.
  - Vertex coordinates are real: lon/lat/h for 4326, else projected.
  - It reads only the leaves: nodes with no children, from `nodepages/*.json.gz` or from the older `nodes/*/3dNodeIndexDocument.json.gz` tree.
  - Geometry follows `store.defaultGeometrySchema`: header, then the `ordering` attributes. Positions are offsets from the node's centre.
  - JPG/PNG textures come in. A node with only DDS/KTX2 textures comes in without one, and `SlpkData.notes` says so.
  - It raises ValueError "This package's shapes are Draco-compressed, which this app can't read yet" when there's no plain buffer.
- Produces, in kmz_import.py: `read_kmz(path, workdir: Path) -> KmzData`, with fields:
  - `models: list[KmzModel(dae: Path, lon, lat, alt, heading, scale: tuple, alt_mode: str)]`;
  - `polygons: list[KmlPolygon(name, outer_lonlat, holes_lonlat, top: float | None, extruded: bool, alt_mode)]`.
  - KML is parsed namespace-agnostically with `xml.etree`.
  - Members are extracted into *workdir* only when their resolved path stays inside it (zip-slip guard).
- Produces, in project.py: `import_geo(path, layers=None) -> GeoImport(buildings: list, models: list, placed: str, distance_m: float | None)` (one undo step).
  - **Where things land:**
    - If the design has no Location, it takes the file's: the EPSG for GDB, or for SLPK and KMZ the lat/lon of the data's centre. When a projected file is more than 1000 m from the origin, it moves near the origin with `offset` = its rounded centre, as `import_dxf` does.
    - If the design has a Location, everything goes through `geo_frame().to_local(...)`.
  - **What becomes what:**
    - footprints become Buildings: base = `base` or `ground_z`, roof = `roof` or base + 6 m;
    - meshes, SLPK parts and KMZ models (loaded with `loaders.load_mesh(dae)`, then turned by −heading, scaled and placed) become ModelObjects named after the file or layer;
    - KMZ polygons become buildings when they're extruded or have a top height.
  - **The `placed` text:** "at its real place (EPSG:32649 WGS 84 / UTM zone 49N)" or "set the design's place from the file".
  - **`distance_m`:** the distance from the old design centre to the new data's centre, when the design already had content.

- [ ] **Step 1: Write the failing tests**

Tests build their own files. The `D:\` samples are only for the live try in Task 11.

```python
def test_tin_and_polyhedral_wkb_become_triangles():
    tri = [(0,0,0),(1,0,0),(0,1,0),(0,0,0)]
    for order in ("<", ">"):
        for code in (1016, 0x80000000 | 16):
            tris = wkb_triangles(_wkb_tin([tri, tri], order, code)); assert tris.shape == (2, 3, 3)

def test_a_square_wall_face_is_cut_into_two_triangles_in_its_own_plane():
    tris = wkb_triangles(_wkb_polygon_z([(0,0,0),(4,0,0),(4,0,3),(0,0,3),(0,0,0)]))
    assert tris.shape == (2, 3, 3) and np.allclose(tris[..., 1], 0) and np.isclose(_area(tris), 12)

def test_our_own_gdb_export_comes_back_as_buildings(tmp_path):
    prj = _georeferenced_project()            # EPSG 32649, offset (450000, 170000, 0), 2 buildings + 1 model
    prj.export_map(tmp_path / "x.gdb")
    layers = {l.name: l for l in read_gdb_layers(tmp_path / "x.gdb")}
    assert layers["Footprints"].kind == "polygons" and layers["Footprints"].ours and layers["Models3D"].kind == "solids"
    new = Project(); r = new.import_geo(tmp_path / "x.gdb", ["Footprints", "Models3D"])
    assert len(r.buildings) == 2 and len(r.models) == 1 and new.location.epsg == 32649
    assert np.allclose(_real_bounds(new), _real_bounds(prj), atol=0.01)

def test_a_zipped_or_nested_geodatabase_is_found(tmp_path): ...  # .gdb.zip, folder/inner.gdb, a file inside x.gdb
def test_a_file_far_from_the_design_says_how_far(tmp_path): ...  # design placed 5 km away → r.distance_m ≈ 5000

def test_our_own_slpk_comes_back_with_its_texture(tmp_path):
    prj = _georeferenced_project(textured=True); prj.export_map(tmp_path / "x.slpk")
    d = read_slpk(tmp_path / "x.slpk"); assert d.wkid == 4326 and any(p.image is not None for p in d.parts)

def test_only_the_most_detailed_level_is_read(tmp_path):
    path = _make_integrated_mesh_slpk(tmp_path, coarse_tris=2, leaf_tris=[8, 8])   # test helper writes nodepages
    assert sum(len(p.faces) for p in read_slpk(path).parts) == 16

def test_a_draco_only_package_says_what_it_needs(tmp_path): ...

def test_our_own_kmz_comes_back_at_its_place(tmp_path):
    prj = _latlon_project(3.1390, 101.6869); prj.export_map(tmp_path / "x.kmz")
    d = read_kmz(tmp_path / "x.kmz", tmp_path / "w")
    assert d.models and d.models[0].lat == pytest.approx(3.1390, abs=1e-5) and len(d.polygons) == len(prj.buildings)

def test_a_kmz_cannot_write_outside_its_folder(tmp_path):
    bad = _zip(tmp_path / "bad.kmz", {"doc.kml": _KML, "../evil.dae": b"x"})
    read_kmz(bad, tmp_path / "w"); assert not (tmp_path / "evil.dae").exists()

def test_an_extruded_kml_polygon_becomes_a_building(tmp_path): ...  # relativeToGround, extrude 1, top 12 m → height 12

# tests/test_geo_rotation.py
@pytest.mark.parametrize("loc", [Location(epsg=32649), Location(lat=3.1, lon=101.7, rotation=20)])
def test_to_local_undoes_projected_and_lonlat(loc): ...  # random local points → lonlat → to_local ≈ the same (1 mm)
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_gis_import.py tests/test_slpk_import.py tests/test_kmz_import.py tests/test_geo_rotation.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the three readers, `GeoFrame.to_local` and `Project.import_geo`**

- [ ] **Step 4: Run the tests again**

Run: the same command.
Expected: all PASS.

- [ ] **Step 5: Check against your own files, read-only**

Write a scratchpad script, kept outside the repo, that reads each sample and prints its layers, counts, triangle counts, EPSG and real-world bounds. The samples:
- `D:\GDB FILES\*.gdb` and `*.gdb.zip`;
- the nested `3D model - McDougallHall 1.gdb`;
- `D:\generated folder aniq\*\postterra_*_3d.gdb`;
- `D:\*.slpk`.

Expected: every file reads, and the bounds are building-sized (tens of metres) near Kuching (UTM 49N, x ≈ 450 000 to 460 000).

Stage it, with nothing from `D:\`. Commit only on request: "Read GDB, SLPK and KMZ: geodatabases (incl. ArcGIS MultiPatch), scene layer packages and Google Earth files".

---

### Task 11: Import them from Open, drag-and-drop and recent files (files in and out, part 2)

**Files:**
- Create: `postterra_sketchmapper/ui/gis_import_dialog.py`
- Modify:
  - `gui.py`:
    - `GEO_EXTS` next to `DRAWING_EXTS` at ~70;
    - `_ALL_GLOBS` / `OPEN_FILTER` at ~71;
    - `open_data` at ~1806;
    - `dropEvent` at ~4590 (accept folders);
    - the ☰ File menu;
    - the Start page button list;
  - `selftest_more.py`.
- Test: `tests/test_ui_gis_import_dialog.py`

**Interfaces:**
- Consumes: Task 10's `read_gdb_layers`, `resolve_gdb` and `Project.import_geo`.
- Produces:
  - `GEO_EXTS = {".kmz", ".slpk", ".gdb"}`. `.gdb.zip` is matched by name, and so are folders that are or hold a `.gdb`.
  - `GisImportDialog(layers: list[GdbLayer], source_name: str, parent=None)`, with:
    - `.layer_list` (checkable, UserRole = layer name);
    - `.note: QLabel`;
    - `.ok_button`;
    - `chosen_layers() -> list[str]`.
  - `MainWindow.import_geo_file(path)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_our_own_export_ticks_the_footprints_and_leaves_the_3d_copies(qapp):
    dlg = GisImportDialog([_layer("Footprints", "polygons", 3, ours=True), _layer("Buildings3D", "solids", 3, ours=True),
                           _layer("Outlines3D", "lines", 3, ours=True), _layer("Models3D", "solids", 1, ours=True)], "x.gdb")
    assert dlg.chosen_layers() == ["Footprints", "Models3D"] and dlg.ok_button.text() == "Import 3 buildings and 1 model"

def test_a_multipatch_geodatabase_says_its_models_come_in_grey(qapp):
    dlg = GisImportDialog([_layer("Model", "solids", 1, triangles=412_000)], "Tea House.gdb")
    assert dlg.chosen_layers() == ["Model"] and "without their textures" in dlg.note.text()
    assert "412,000 triangles" in dlg.layer_list.item(0).text()

def test_nothing_ticked_disables_import(qapp): ...
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_gis_import_dialog.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the dialog**

- It follows `ui/dxf_dialog.py`.
- Each row's text is "NAME · N outlines, height from FIELD", "· N models, T triangles", or "· lines, not imported".
- Lines, points and tables are listed but unticked.
- Its default ticks:
  - polygons with a height field;
  - solids that aren't our own `Buildings3D`;
  - our own `Footprints`.

- [ ] **Step 4: Wire the window**

- **`open_data`:**
  - a folder, a `.gdb.zip`, or a file inside a `.gdb` folder goes to `import_geo_file` (resolved with `resolve_gdb`);
  - `.slpk` and `.kmz` go there too.
- **`import_geo_file(path)`:**
  - **GDB:** read the layers (`run_task("Reading the geodatabase…")`), then show `GisImportDialog`, then `run_task("Importing…", lambda: project.import_geo(path, layers))`.
  - **SLPK and KMZ:** straight to `run_task`.
  - **`on_done`:**
    - `_rebuild`/`render_model`;
    - fit the view to the new things;
    - `add_recent_file(path)`;
    - status "Imported 2 buildings and 1 model from X, {placed} (Ctrl+Z to undo)";
    - when `distance_m > 2000`, add " · {d:.1f} km from the rest of the design".
- **The Open filter** gains "Maps and ArcGIS (*.kmz *.slpk *.gdb.zip gdb *.gdbtable)". Picking the `gdb` file or any `.gdbtable` inside a `.gdb` folder opens that folder.
- **The ☰ File menu** gets "Import a geodatabase folder (.gdb)…", using `getExistingDirectory`.
- **The Start page** gets "Import from ArcGIS or Google Earth (GDB, SLPK, KMZ)…".
- **Drag-and-drop** accepts folders that are or hold a `.gdb`.
- **Self-test:** add `check_gdb_slpk_and_kmz_come_in_at_their_place`. It:
  1. exports the self-test scene to all three in a temp folder;
  2. makes a new scene and imports each, answering the GDB window with `QTimer.singleShot(300, …)` as the DXF check does;
  3. asserts the building and model counts, that `location.is_set`, and that one undo per import empties the scene again.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS.

- [ ] **Step 6: Try it with your files (read-only)**

Open `D:\GDB FILES\3D model - English Tea House.gdb.zip`, the nested McDougall Hall folder and `D:\12.Benson Seafood Centre.slpk` in the app. Check that each lands with the map under it (Task 7), and grab a picture of each. Stage it. Commit only on request: "Import GDB, SLPK and KMZ from Open and drag-and-drop; the file sets the design's place".

---

### Task 12: One Export window for OBJ, DAE, KMZ, GDB and SLPK (files in and out, part 3)

**Files:**
- Create: `postterra_sketchmapper/ui/export_dialog.py`
- Modify:
  - `gui.py`: the ☰ File menu "Export…" (Ctrl+E, if it's free; check the shortcuts first), a first button on the Export page, and `export_all`;
  - `ui/store.py`: `export_choice()` and `set_export_choice(d)`;
  - `selftest_more.py`.
- Test: `tests/test_ui_export_dialog.py`

**Interfaces:**
- Consumes:
  - `Project.export_3d(path, georeferenced=False)` (project.py:1645) for OBJ and DAE;
  - `Project.export_map(path, overwrite=True)` for KMZ, GDB and SLPK;
  - Task 8's `MainWindow.start_placing()`;
  - `MapTools.ask_location()`.
- Produces:
  - `EXPORT_KINDS = (".obj", ".dae", ".kmz", ".gdb", ".slpk")`, and `MAP_KINDS = {".kmz", ".gdb", ".slpk"}`.
  - `ExportDialog(project, parent=None)`, with:
    - `.formats: dict[str, QCheckBox]`;
    - `.folder: QLineEdit`, `.choose_btn`, `.name: QLineEdit`;
    - `.zip_gdb: QCheckBox` (default on);
    - `.real_coords: QCheckBox`, "OBJ and DAE in real-world coordinates", shown only when `project.offset` isn't zero;
    - `.place_note: QLabel`, `.place_btn`, `.type_btn`;
    - `.replace_note: QLabel`, `.export_btn`;
    - `targets() -> list[Path]`, `choice() -> dict`, `refresh()`.
  - `MainWindow.export_all(choice: dict) -> None`, which writes every target in one `run_task` and then offers "Show in folder".
  - The geodatabase zip is `<name>.gdb.zip` with `<name>.gdb/` at its top, so it unzips to one `.gdb` folder.

- [ ] **Step 1: Write the failing tests**

```python
def test_targets_name_every_file(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".obj", ".gdb"), name="house")
    assert dlg.targets() == [tmp_path / "house.obj", tmp_path / "house.gdb", tmp_path / "house.gdb.zip"]

def test_map_formats_ask_for_the_place_in_the_window_not_in_a_popup(qapp, tmp_path):
    dlg = _dialog(tmp_path, ticks=(".gdb",), located=False)
    assert dlg.place_note.isVisibleTo(dlg) and not dlg.export_btn.isEnabled()
    dlg.formats[".gdb"].setChecked(False); dlg.formats[".obj"].setChecked(True); dlg.refresh()
    assert not dlg.place_note.isVisibleTo(dlg) and dlg.export_btn.isEnabled() and dlg.export_btn.text() == "Export 1 file"

def test_the_files_that_will_be_replaced_are_listed(qapp, tmp_path):
    (tmp_path / "house.obj").write_text("x"); dlg = _dialog(tmp_path, ticks=(".obj",), name="house")
    assert "house.obj" in dlg.replace_note.text() and dlg.export_btn.text() == "Replace and export 1 file"

def test_the_choice_is_remembered(qapp, tmp_home, tmp_path): ...  # ticks + folder come back in a new dialog
def test_the_geodatabase_zip_unzips_to_one_gdb_folder(qapp, tmp_path): ...  # export_all synchronously; zip names start "house.gdb/"
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest -p no:anyio -q tests/test_ui_export_dialog.py`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the dialog and `export_all`**

- **The place note:** while a map format is ticked and the design has no Location, the note says "KMZ, GDB and SLPK need to know where the design is on Earth." Two buttons sit next to it:
  - "Put the design on the map…" closes the window and starts placing; the window reopens with the same ticks on Done;
  - "Type it instead…" runs `ask_location()`, then `refresh()`.
- **The Export button** says "Export N files", or "Replace and export N files" when the replace note lists anything.
- **Writing:** existing targets are replaced (`overwrite=True`). Export runs OBJ, DAE, KMZ, GDB, zip, then SLPK, and on the first error stops with that format named.

- [ ] **Step 4: Self-test**

Add `check_one_export_window_writes_every_ticked_format`. It ticks all five plus the zip for the self-test scene (which has a Location), calls `export_all` synchronously into a temp folder, and asserts six non-empty outputs, the `.gdb` being a folder.

- [ ] **Step 5: Run the tests and the self-test**

Run: the full test suite, then the self-test.
Expected: all PASS.

- [ ] **Step 6: Round trip, and stage**

In the app, export the self-test scene to all five, then import each back (Task 11), and grab pictures. Stage it. Commit only on request: "One Export window: OBJ, DAE, KMZ, GDB (and a zip to send) and SLPK in one go".

---

## Finish

- [ ] **Full verification:** run the full test suite, then the self-test. Expected: all pass, with the self-test count at 13 + 9 = 22 OK.
- [ ] **Window pictures** (grab only), each item in light and contrast: send the user the best few.
- [ ] **Final whole-branch review** by a fresh reviewer on the most capable model, given this plan, the spec, the Review Focus and the ledger rulings.
- [ ] **Report:** the bench numbers, rulings, deferred minors, and the list of what to stage per item. Then ask whether to commit and push.
