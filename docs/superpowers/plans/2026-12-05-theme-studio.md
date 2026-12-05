# Theme studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** People pick a preset theme (Light, Dark, Christmas, Ocean, Forest, Sunset, Lavender, Graphite) or make and keep their own. Each theme sets the colours, glass, roundness, font and festive extras of SketchMapper's UI. A separate Layout part sets mirror, spacing, icon size and tool names.

**Architecture:**
- A `Theme` dataclass in `ui/appearance.py`. It produces the full palette that `ui/theme.py` hands to the stylesheet, backdrop and glass painters. Every `PALETTES[...]` read goes through `th.palette()`.
- Glass style, see-through, blur and roundness are applied centrally: in `paint_glass` / `paint_liquid_glass` / `GlassBackdrop` / `windowglass`.
- Extras live in `ui/festive.py`: one 20 fps clock, drawn by Qt only.
- The Theme studio (`ui/theme_studio.py`) edits the active theme live, and the top-bar picker (`ui/theme_picker.py`) switches themes.

**Tech Stack:** Python 3, PySide6 6.12, PyVista/VTK 9.7 (untouched by themes), pytest (offscreen).

**Spec:** `docs/superpowers/specs/2026-12-05-design-studio-design.md`

## Global Constraints

- **UI only:** a theme never changes the 3D view (sky, ground, grid) or buildings. `th.view_style(name)` keeps following the base light/dark exactly as today.
- **Light/Dark presets match today exactly:** they reproduce today's `PALETTES["light"|"dark"]` in every key. Also: roundness 1.0 = today's radii, blur 1.0 = today's blur, see-through 100 = today's glass.
- **On-screen words:** "theme", "Theme studio…", "Customize theme…", "My themes", "Preset themes". Never "design" alone, because ☰ has *Designs…* (buildings) and the top bar has *Design | Present*. Shared file extension: `.pttheme`.
- **Extras limits:**
  - at most 20 frames a second (50 ms timer);
  - never make VTK render;
  - stopped when `motion.enabled()` is False, the window is minimised, or the app is not active.
- **Event filters:** no new Python `eventFilter` on child widgets (crash at GC teardown). Only the existing `GlassBackdrop` / `WindowGlass` filters may paint. Use Qt attributes (`WA_TransparentForMouseEvents`, `WA_NoMousePropagation`).
- **`gui.py` is shared:** other sessions edit it at the same time. Re-read the lines before every edit and keep edits small.
- **Commits:** the repo auto-syncs commits every ~5 min, so make no manual commits.
- **Running things:**
  - Run tests from `C:\Users\User\Documents\Vynl 3D` with `python -u -X faulthandler -m pytest <file> -q`, and check the exit code.
  - Window checks run in `gui.selftest` or scratch scripts on the hidden desktop only (`hidden_desktop.py` in the scratchpad). Never pop a visible window.
  - One heavy job at a time: a full pytest run or the selftest counts.
- **Existing tests stay green:** `tests/test_ui_theme.py`, `test_ui_glass.py`, `test_ui_windowglass.py`, `test_ui_mappicker.py`, `test_ui_menupanel.py`, `test_ui_store.py`.

## Review Focus

1. **Hand-edited or old `.pttheme` / own-theme JSON:** missing keys, wrong types, or colours like `"red"`, `"#12"`, `null`. It must load with fallback values and never crash at start. *(Task 1: `test_bad_values_are_clamped_or_fall_back`)*
2. **The saved active theme was deleted or renamed outside the app, or the themes folder is unreadable:** start in Light or Dark (from the old `theme` setting) with no error. *(Task 4: `test_load_active_falls_back_when_the_saved_theme_is_gone`)*
3. **Awkward names:**
   - names illegal on Windows (`a<b>:c?`, `CON`, a trailing dot) or duplicates;
   - each must get a safe, unique file while the list shows the name as typed. *(Task 1: `test_names_with_illegal_characters_and_duplicates`)*
4. **Extremes:**
   - roundness 0, see-through 0, font size 12, or text colour = panel colour;
   - the app stays usable, the warning shows, and Reset / Undo changes restore. *(Task 2: `test_stylesheet_at_the_extremes`; Task 7: `test_readability_warning_shows_for_low_contrast`)*
5. **Many quick switches while snow runs:** there is only one clock and one timer, and the backdrop caches stay bounded. *(Task 2: `test_backdrop_cache_stays_small`; Task 6: `test_one_clock_for_many_switches`)*

---

### Task 1: Theme data, presets and files

**Files:**
- Create: `postterra_sketchmapper/ui/appearance.py`
- Test: `tests/test_ui_appearance.py`

**Interfaces:**
- Consumes: `theme.PALETTES`, `theme.qcolor`, `store.app_data_dir()`.
- Produces:
  - `@dataclass class Theme`, with these fields, defaults and clamps:
    - `name: str`, `base: str` ("light"|"dark");
    - `builtin: bool = False`, `preset: str = ""` (the preset id it came from);
    - colours, each a `"#rrggbb"` string: `accent`, `highlight`, `text`, `muted`, `panel`, `backdrop`, and `blobs: tuple[str, str, str, str]`;
    - glass: `see_through: int = 100` (0..100), `blur: float = 1.0` (0.5..2.0), `glass_style: str = "liquid"` (liquid|frosted|solid);
    - `roundness: float = 1.0` (0.0..2.0);
    - `font_family: str = "Segoe UI"`, `font_size: float = 9.0` (8..12);
    - extras: `snow`, `lights`, `snow_caps`, `star`, all `bool = False`.
  - `PRESET_ORDER = ("light", "dark", "christmas", "ocean", "forest", "sunset", "lavender", "graphite")`
  - `preset(pid: str) -> Theme`: a fresh copy, with `builtin=True` and `preset=pid`.
  - `palette_for(t: Theme) -> dict`: every key of `PALETTES[t.base]`, plus `"highlight"`.
  - `theme_key(t: Theme) -> str`
  - JSON:
    - `to_json(t) -> dict` (it carries `"postterra_theme": 1`);
    - `from_json(data, fallback: Theme | None = None) -> Theme`;
    - `class ThemeFileError(ValueError)`.
  - Files on disk:
    - `themes_dir() -> Path` (`app_data_dir()/"themes"`);
    - `own_themes() -> list[Theme]`, `save_theme(t)`, `delete_theme(name)`, `rename_theme(t, new_name) -> Theme`;
    - `unique_name(wanted) -> str`, `safe_file_name(name) -> str`;
    - `export_theme(t, path)`, `import_theme(path) -> Theme`;
    - `editable_copy(t) -> Theme`.
  - Readability: `contrast(a: str, b: str) -> float` (WCAG ratio) and `readable(t) -> bool` (`contrast(text, panel) >= 4.5`).

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_appearance.py`:

```python
from dataclasses import replace
import pytest
from postterra_sketchmapper.ui import appearance as ap, theme

def test_light_and_dark_presets_give_todays_palettes():
    for base in ("light", "dark"):
        p = ap.palette_for(ap.preset(base))
        assert all(p[k] == v for k, v in theme.PALETTES[base].items())

def test_every_preset_is_complete_and_readable():
    keys = set(theme.PALETTES["light"]) | {"highlight"}
    for pid in ap.PRESET_ORDER:
        t = ap.preset(pid)
        assert t.builtin and t.preset == pid and keys <= set(ap.palette_for(t)) and ap.readable(t), pid

def test_christmas_preset():
    t = ap.preset("christmas")
    assert t.base == "dark" and t.snow and t.lights and t.snow_caps and t.star and t.name == "Christmas"

def test_graphite_is_solid():
    assert ap.preset("graphite").glass_style == "solid"

def test_changed_accent_changes_the_accent_family_only():
    base = ap.palette_for(ap.preset("light"))
    p = ap.palette_for(replace(ap.preset("light"), accent="#c0392b"))
    assert p["accent"] == "#c0392b" and p["accent_hover"] != base["accent_hover"] and p["accent_soft"] != base["accent_soft"]
    assert p["panel"] == base["panel"] and p["glass"] == base["glass"] and p["text"] == base["text"]

def test_see_through_zero_makes_glass_nearly_opaque():
    p = ap.palette_for(replace(ap.preset("light"), see_through=0))
    assert theme.qcolor(p["glass"]).alphaF() >= 0.95

def test_json_round_trip():
    t = replace(ap.preset("christmas"), name="Mine", builtin=False, roundness=1.5)
    assert ap.from_json(ap.to_json(t)) == t

def test_bad_values_are_clamped_or_fall_back():
    fb = ap.preset("light")
    t = ap.from_json({"postterra_theme": 1, "name": "X", "roundness": 9, "font_size": 30, "see_through": -4,
                      "accent": "red-ish", "text": None, "glass_style": "wobbly", "blobs": ["#fff"], "base": 3,
                      "snow": "yes", "zzz": 1}, fallback=fb)
    assert (t.roundness, t.font_size, t.see_through) == (2.0, 12.0, 0)
    assert t.accent == fb.accent and t.text == fb.text and t.blobs == fb.blobs
    assert t.glass_style == "liquid" and t.base == "light" and t.builtin is False

def test_not_a_theme_file_is_refused(tmp_path):
    for text in ("[1, 2]", '{"name": "x"}', "not json"):
        f = tmp_path / "t.pttheme"
        f.write_text(text, encoding="utf-8")
        with pytest.raises(ap.ThemeFileError):
            ap.import_theme(f)

def test_own_themes_saved_listed_renamed_deleted():
    t = replace(ap.preset("ocean"), name="Sea", builtin=False)
    ap.save_theme(t)
    assert [x.name for x in ap.own_themes()] == ["Sea"]
    r = ap.rename_theme(t, "Deep sea")
    assert [x.name for x in ap.own_themes()] == ["Deep sea"] and r.name == "Deep sea"
    ap.delete_theme("Deep sea")
    assert ap.own_themes() == []

def test_names_with_illegal_characters_and_duplicates():
    for n in ("a<b>:c?", "CON", "dot."):
        ap.save_theme(replace(ap.preset("light"), name=n, builtin=False))
    files = list(ap.themes_dir().glob("*.pttheme"))
    assert len(files) == 3 and all(f.parent == ap.themes_dir() for f in files)
    assert sorted(x.name for x in ap.own_themes()) == sorted(["a<b>:c?", "CON", "dot."])
    assert ap.unique_name("CON") == "CON 2" and ap.unique_name("New") == "New"

def test_editable_copy_of_a_preset_is_saved_once():
    c = ap.editable_copy(ap.preset("christmas"))
    assert c.name == "Christmas (my copy)" and not c.builtin and c.preset == "christmas"
    assert [x.name for x in ap.own_themes()] == ["Christmas (my copy)"]
    assert ap.editable_copy(ap.preset("christmas")).name == "Christmas (my copy) 2"
    assert ap.preset("christmas").builtin  # the preset itself is untouched

def test_export_and_import(tmp_path):
    t = replace(ap.preset("sunset"), name="Warm", builtin=False)
    ap.export_theme(t, tmp_path / "warm.pttheme")
    ap.save_theme(t)
    got = ap.import_theme(tmp_path / "warm.pttheme")
    assert got.name == "Warm 2" and got.accent == t.accent and not got.builtin

def test_unreadable_files_are_skipped():
    ap.themes_dir().mkdir(parents=True, exist_ok=True)
    (ap.themes_dir() / "junk.pttheme").write_text("{{{", encoding="utf-8")
    assert ap.own_themes() == []

def test_contrast():
    assert ap.contrast("#000000", "#ffffff") == pytest.approx(21.0, abs=0.01)
    assert ap.contrast("#777777", "#777777") == pytest.approx(1.0)
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_appearance.py -q`. Expected: FAIL (`ImportError: cannot import name 'appearance'`).
- [ ] **Step 3: Implement `ui/appearance.py`.**
  - **Light/Dark presets:** take their colours straight from `PALETTES` (highlight = `accent_top`).
  - **The six other presets:** use the looks in the spec table:
    - Christmas: dark base, pine-green panel `#0f2a1e`, red accent `#d93a3a`, gold highlight `#f2c14e`, blobs red/green/gold/white, snow + lights + snow_caps + star;
    - Graphite: solid, roundness 0.5;
    - the rest: the builder's colours.
  - **`palette_for`:** starts from `PALETTES[base]` and changes a key family only when its source differs from that base:
    - accent → `accent_hover` (12 % darker on light, 12 % lighter on dark), `accent_text` (35 % darker on light, 45 % lighter on dark), `accent_top` (20 % lighter), and `accent_soft` (accent mixed into the panel: 12 % on light, 30 % on dark);
    - panel → `bg`, `field`, `chip` (6 % toward text), `line` (18 % toward text), and `glass` / `glass_strong` / `glass_hover` (the panel's RGB with the base's alphas);
    - see-through `s` < 100 → each glass alpha becomes `a + (1 - s/100) * (0.96 - a)`.
  - **Files:** one JSON per theme: `themes_dir()/<safe_file_name(name)>.pttheme`.
    - `safe_file_name` replaces `<>:"/\|?*`, strips trailing dots and spaces, and suffixes Windows reserved names (`CON`, `PRN`, `AUX`, `NUL`, `COM1-9`, `LPT1-9`) with `_`.
    - The name inside the JSON is the one shown.
- [ ] **Step 4: Run the tests and confirm they pass.** Same command. Expected: all pass, exit code 0.

### Task 2: The theme pipeline uses the active theme

**Files:**
- Modify: `postterra_sketchmapper/ui/theme.py` (`_QSS` font/radius slots, `stylesheet`, `backdrop`, `_backdrop_base`, `apply_theme`, new active-theme functions)
- Modify the palette reads, each to `th.palette(...)`:

  | File | Lines |
  |---|---|
  | `gui.py` | 536, 826, 1667, 1776, 2452, 4234 |
  | `ui/library_panel.py` | 259 |
  | `ui/mappicker.py` | 714 |
  | `ui/menupanel.py` | 342, 400, 444 (the backdrop comparison becomes `th.active().base`) |
  | `ui/present.py` | 210 |
  | `ui/topbar.py` | 61, 222 |
  | `ui/tray.py` | 222 |
  | `ui/viewbar.py` | 51 |
  | `ui/windowglass.py` | 61, 119, 258, and the `sheet_pictures` key at 170 |

- Test: `tests/test_ui_theme.py` (add)

**Interfaces:**
- Consumes: `appearance.Theme`, `preset`, `palette_for`, `theme_key` (import `appearance` lazily inside the functions, to avoid a circular import).
- Produces, in `ui/theme.py`:
  - `set_active(t: Theme) -> None` and `active() -> Theme` (the default is `preset("light")`);
  - `palette(name: str | None = None) -> dict`:
    - returns the active theme's palette when `name` is None or equals `active().base`;
    - otherwise returns `palette_for(preset(_name(name)))`;
  - `theme_key() -> str`;
  - `roundness() -> float`, `radius(r: float) -> float` (`r * roundness()`), `blur_scale() -> float`, `glass_style() -> str`, `see_through() -> float` (0..1);
  - `stylesheet(what: str | Theme) -> str`: a str means that base's preset;
  - `apply(app, t: Theme) -> None`:
    - sets the active theme;
    - sets `app.setProperty("ptTheme", t.base)`, the palette and the stylesheet;
    - calls `windowglass.install(app, t.base)` and `WindowGlass.restyle()`.
  - `apply_theme(app, name)` becomes `apply(app, preset(_name(name)))`;
  - `backdrop(name, size)` draws `palette(name)`'s backdrop and blobs, with the cache keyed by that palette's key.
- Produces, in `ui/windowglass.py`: `WindowGlass.restyle() -> None`, which clears `_sheets` and repaints the visible dialogs.

- [ ] **Step 1: Write the failing tests** (added to `tests/test_ui_theme.py`):

```python
import re
from dataclasses import replace
from pathlib import Path
from postterra_sketchmapper.ui import appearance as ap

PKG = Path(theme.__file__).resolve().parent.parent

def test_no_direct_palette_reads_left():
    bad = [f"{p.relative_to(PKG)}:{i}" for p in PKG.rglob("*.py") if p.name not in ("theme.py", "appearance.py")
           for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if "PALETTES[" in line]
    assert bad == []

def test_preset_stylesheet_is_todays():
    assert theme.stylesheet(ap.preset("dark")) == theme.stylesheet("dark")
    assert "border-radius: 16px" in theme.stylesheet("light") and 'font-family: "Segoe UI"' in theme.stylesheet("light")

def test_stylesheet_at_the_extremes():
    qss = theme.stylesheet(replace(ap.preset("light"), font_family="Comic Sans MS", font_size=12, roundness=0.0))
    assert 'font-family: "Comic Sans MS"' in qss and "font-size: 12pt" in qss
    assert not re.search(r"radius: [1-9]", qss)

def test_palette_follows_the_active_theme():
    try:
        theme.set_active(ap.preset("christmas"))
        assert theme.palette()["accent"] == ap.preset("christmas").accent
        assert theme.palette("dark")["accent"] == ap.preset("christmas").accent  # same base: the active one
        assert theme.palette("light") == ap.palette_for(ap.preset("light"))
    finally:
        theme.set_active(ap.preset("light"))

def test_backdrop_cache_stays_small(qapp):
    from PySide6 import QtCore
    try:
        for pid in ap.PRESET_ORDER:
            theme.set_active(ap.preset(pid))
            for w in (300, 400, 500):
                theme.backdrop(None, QtCore.QSize(w, 200))
        assert len(theme._backdrops) <= 6
    finally:
        theme.set_active(ap.preset("light"))
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_theme.py -q`. Expected: FAIL on the new tests.
- [ ] **Step 3: Implement.**
  - The template gets `$font_family` and `$font_size`.
  - `stylesheet` post-processes the substituted text:
    - every `radius: Npx` becomes `round(N * roundness)px`;
    - each other `font-size: Xpt|px` scales by `font_size / 9`.
  - Then replace each listed `PALETTES[...]` read with `th.palette(...)`, passing the same name argument.
- [ ] **Step 4: Run the tests and confirm they pass.** Run `python -u -X faulthandler -m pytest tests/test_ui_theme.py tests/test_ui_windowglass.py tests/test_ui_menupanel.py tests/test_ui_mappicker.py -q`. Expected: exit 0.

### Task 3: Glass follows the theme

**Files:**
- Modify: `postterra_sketchmapper/ui/glass.py` (`paint_glass`, `paint_liquid_glass`, `GlassBackdrop.eventFilter` / `_read`, new `restyle`)
- Modify: `ui/windowglass.py` (dialog and popup radius and blur)
- Modify: `ui/floatpanel.py` (grip uses `th.radius(RADIUS)`)
- Modify: `ui/menupanel.py` (`_Sheet` radius `th.radius(14)`)
- Modify: `ui/mappicker.py` (`_glass` radius through `th.radius`)
- Test: `tests/test_ui_glass.py`, `tests/test_ui_windowglass.py` (add)

**Interfaces:**
- Consumes: `th.glass_style()`, `th.see_through()`, `th.blur_scale()`, `th.radius()`.
- Produces: `GlassBackdrop.restyle() -> None`. It forgets every item's pictures (`raw` / `blur` / `lens` / `rr` = None). Unless the style is solid it calls `self._plotter.render()` once, then updates the widgets.

**Rules, all applied inside the painters so every glass surface follows:**
- **Solid:** ignore the pictures and fill the panel colour at alpha 255 with the sheen. `GlassBackdrop._read` returns before `read_pixels`.
- **Frosted:** `paint_liquid_glass` skips the lens band, and `GlassBackdrop` blurs its "liquid" items like "frost".
- **See-through `s` < 1:** after the picture, fill the path with the panel colour at alpha `round((1 - s) * 235)`.
- **Blur:** every blur radius is multiplied by `blur_scale()`.
- **Radius:** `paint_glass` / `paint_liquid_glass` apply `th.radius()` to the radius they are given (callers keep passing today's radius). Other radius uses (the floatpanel grip, menupanel / mappicker masks and hit areas, windowglass popup masks) call `th.radius()` themselves.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_ui_glass.py
from dataclasses import replace
from PySide6 import QtCore, QtGui
from postterra_sketchmapper.ui import appearance as ap, glass, theme

def _paint(t, deep_colour="#ff0000", size=120):
    theme.set_active(t)
    try:
        img = QtGui.QImage(size, size, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        deep = QtGui.QImage(size, size, QtGui.QImage.Format_RGB888)
        deep.fill(QtGui.QColor(deep_colour))
        p = QtGui.QPainter(img)
        glass.paint_liquid_glass(p, QtCore.QRectF(0, 0, size, size), 20, deep, deep, theme.palette())
        p.end()
        return img
    finally:
        theme.set_active(ap.preset("light"))

def _dist(c, hexcol):
    q = QtGui.QColor(hexcol)
    return abs(c.red() - q.red()) + abs(c.green() - q.green()) + abs(c.blue() - q.blue())

def test_solid_glass_ignores_the_picture(qapp):
    t = replace(ap.preset("light"), glass_style="solid")
    assert _dist(_paint(t).pixelColor(60, 60), ap.palette_for(t)["panel"]) < 30

def test_see_through_zero_hides_the_picture(qapp):
    t = replace(ap.preset("light"), see_through=0)
    assert _dist(_paint(t).pixelColor(60, 60), ap.palette_for(t)["panel"]) < 60

def test_roundness_zero_paints_square_corners(qapp):
    assert _paint(replace(ap.preset("light"), roundness=0.0)).pixelColor(1, 1).alpha() > 200
    assert _paint(ap.preset("light")).pixelColor(1, 1).alpha() == 0

# tests/test_ui_windowglass.py
def test_sheet_pictures_follow_the_theme(glassy):
    size = QtCore.QSize(300, 200)
    a = glassy.sheet_pictures(size)[0]
    theme.set_active(ap.preset("christmas"))
    try:
        b = glassy.sheet_pictures(size)[0]
        assert a.pixelColor(150, 100) != b.pixelColor(150, 100)
    finally:
        theme.set_active(ap.preset("light"))
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_glass.py tests/test_ui_windowglass.py -q`. Expected: FAIL on the new tests.
- [ ] **Step 3: Implement the rules above.**
- [ ] **Step 4: Run the tests and confirm they pass.** Same command, plus `tests/test_ui_menupanel.py tests/test_ui_mappicker.py`. Expected: exit 0.

### Task 4: The window wears the chosen theme; the picker

**Files:**
- Modify: `postterra_sketchmapper/ui/appearance.py`:
  - add `load_active() -> Theme` and `save_active(t: Theme) -> None`;
  - the setting is `"ui_theme"`: `"preset:<id>"` or `"own:<name>"`.
- Create: `postterra_sketchmapper/ui/theme_picker.py`
- Modify: `postterra_sketchmapper/ui/topbar.py`, the theme button:
  - icon `palette`, tooltip "Themes: pick a theme or make your own";
  - it still emits `themeToggled`.
- Modify: `postterra_sketchmapper/gui.py`:
  - `set_theme` (around 811): body moves into `apply_ui_theme`;
  - top bar connect (around 1457);
  - start-up;
  - ☰ › View: "Theme studio…", next to "Panels" (around 1548);
  - `selftest`: a new "themes" section.
- Test: `tests/test_ui_appearance.py` (add), `tests/test_ui_theme_picker.py` (new)

**Interfaces:**
- Consumes: Tasks 1–3, plus `GlassBackdrop.restyle`, `WindowGlass.restyle`.
- Produces:
  - `MainWindow.apply_ui_theme(t: Theme) -> None`:
    - calls `th.apply`;
    - sets `theme_name = t.base` and `view_style = th.view_style(t.base)`;
    - does every retint `set_theme` does today, then `self.glass.restyle()`;
    - calls `festive.retheme(self)` (a no-op until Task 6);
    - calls `appearance.save_active(t)` and `store.set_theme(t.base)`.
  - `MainWindow.set_theme(name)` calls `apply_ui_theme(appearance.preset(name))`.
  - `MainWindow.show_theme_picker() -> None` and `MainWindow.open_theme_studio() -> None` (a stub until Task 7).
  - `theme_picker.swatch_icon(t: Theme, size: QSize = QSize(56, 36)) -> QIcon`: the backdrop with blobs, a glass card, and an accent dot.
  - `class ThemePicker(QtWidgets.QMenu)`:
    - created as `ThemePicker(parent, current: Theme)`;
    - signals `chosen(object)` (a Theme) and `studioWanted()`;
    - a grid of swatch `QToolButton`s with `objectName` `"swatch:<name>"`: presets first, then own themes;
    - a final action "Customize theme…".
  - At start-up, `MainWindow.__init__` uses `appearance.load_active()` where it used `store.theme()`.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_ui_appearance.py
def test_load_active_migrates_the_old_theme_setting():
    from postterra_sketchmapper.ui import store
    store.set_theme("dark")
    assert ap.load_active().name == "Dark"

def test_load_active_falls_back_when_the_saved_theme_is_gone():
    from postterra_sketchmapper.ui import store
    t = replace(ap.preset("forest"), name="Moss", builtin=False)
    ap.save_theme(t); ap.save_active(t)
    assert ap.load_active().name == "Moss"
    ap.delete_theme("Moss"); store.set_theme("light")
    assert ap.load_active().name == "Light"

def test_saved_preset_is_loaded():
    ap.save_active(ap.preset("christmas"))
    assert ap.load_active() == ap.preset("christmas")

# tests/test_ui_theme_picker.py
from dataclasses import replace
from PySide6 import QtWidgets
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui.theme_picker import ThemePicker

def test_picker_lists_presets_then_own_themes(qapp):
    ap.save_theme(replace(ap.preset("ocean"), name="Sea", builtin=False))
    names = [b.objectName() for b in ThemePicker(None, ap.preset("light")).findChildren(QtWidgets.QToolButton)
             if b.objectName().startswith("swatch:")]
    assert names == [f"swatch:{ap.preset(p).name}" for p in ap.PRESET_ORDER] + ["swatch:Sea"]

def test_clicking_a_swatch_chooses_it(qapp):
    m = ThemePicker(None, ap.preset("light")); got = []
    m.chosen.connect(got.append)
    m.findChild(QtWidgets.QToolButton, "swatch:Christmas").click()
    assert got == [ap.preset("christmas")]

def test_customize_asks_for_the_studio(qapp):
    m = ThemePicker(None, ap.preset("light")); got = []
    m.studioWanted.connect(lambda: got.append(1))
    next(a for a in m.actions() if a.text() == "Customize theme…").trigger()
    assert got == [1]
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_appearance.py tests/test_ui_theme_picker.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.** The existing per-call `store.theme()` reads stay valid, because `store.set_theme(base)` is still written.
- [ ] **Step 4: Run the tests and confirm they pass.** Same command. Expected: exit 0.
- [ ] **Step 5: Add a `selftest` "themes" section in `gui.py`.**
  - For every preset id:
    - call `win.apply_ui_theme(ap.preset(pid))`;
    - assert `th.palette()["accent"] == ap.preset(pid).accent`;
    - assert the renderer background is `th.view_style(base).bg` (UI only).
  - Open the picker from `top_bar.theme_btn`, then close it.
  - End on Light.
  - Print `"themes: 8 presets applied, picker OK"`.
- [ ] **Step 6: Run the selftest on the hidden desktop and check it.** Run `python -u -X faulthandler -m postterra_sketchmapper --selftest out.png` through `hidden_desktop.py`. Expected: exit 0, and the log contains `themes: 8 presets applied, picker OK`.

### Task 5: Layout settings: mirror, spacing, icon size

**Files:**
- Modify: `postterra_sketchmapper/ui/store.py`: add `ui_layout() -> dict` and `set_ui_layout(**changes) -> None`.
  - Keys `layout/mirror`, `layout/spacing`, `layout/icons`.
  - Defaults `{"mirror": False, "spacing": "normal", "icons": "normal"}`; bad values give the defaults.
- Modify: `postterra_sketchmapper/ui/floatpanel.py`:
  - `SPACING = {"compact": (6, 6), "normal": (12, 10), "roomy": (20, 16)}` (margin, gap);
  - `set_spacing(name: str) -> None`;
  - `place_panels` reads the current values.
- Modify: `postterra_sketchmapper/ui/toolrail.py`:
  - `ICON_SIZES = {"small": (16, 18), "normal": (20, 22), "large": (24, 28)}` (icons only, with names);
  - `ToolRail.set_icon_size(name: str) -> None`;
  - icon-only buttons are `icon + 20` by `icon + 14`.
- Modify: `postterra_sketchmapper/ui/tray.py`: the tray card's side follows the tray rail's area.
- Modify: `postterra_sketchmapper/gui.py`:
  - add `apply_ui_layout(layout: dict) -> None` and `ui_layout() -> dict`;
  - the start-up call.
- Test: `tests/test_ui_store.py`, `tests/test_ui_widgets.py` (add)

**Interfaces:**
- Produces `MainWindow.apply_ui_layout(layout)`. It does three things:
  - **Mirror on:** `rail_bar` goes to `RightToolBarArea` and `tray_bar` to `LeftToolBarArea` (`removeToolBar` + `addToolBar` + `show`). `tray_dock` goes to the tray rail's side, and `scene_dock` / `dock` flip their sides once per change of `mirror`.
  - **Spacing and icons:** calls `floatpanel.set_spacing`, then `rail` / `tray_rail.set_icon_size`, then `_queue_place_panels()`.
  - **Saves** with `store.set_ui_layout(**layout)`.
- Tool names stay on `store.rail_labels` and the existing View action. The studio drives that same action.

- [ ] **Step 1: Write the failing tests.**

```python
# tests/test_ui_store.py
def test_ui_layout_defaults_and_bad_values():
    assert store.ui_layout() == {"mirror": False, "spacing": "normal", "icons": "normal"}
    store.set_ui_layout(mirror=True, spacing="roomy", icons="huge")
    assert store.ui_layout() == {"mirror": True, "spacing": "roomy", "icons": "normal"}

# tests/test_ui_widgets.py
def test_spacing_moves_the_cards(qapp):
    from PySide6 import QtCore, QtWidgets
    from postterra_sketchmapper.ui import floatpanel
    host = QtWidgets.QWidget(); host.resize(800, 600)
    card = floatpanel.FloatPanel("A", host, "left"); card.show()
    try:
        floatpanel.set_spacing("roomy")
        floatpanel.place_panels([card], QtCore.QRect(0, 0, 800, 600))
        assert card.geometry().left() == 20 and card.geometry().top() == 20
    finally:
        floatpanel.set_spacing("normal")

def test_rail_icon_size(qapp):
    from PySide6 import QtGui
    from postterra_sketchmapper.ui.toolrail import ToolRail
    rail = ToolRail([QtGui.QAction("A")])
    rail.set_icon_size("large")
    assert rail.buttons()[0].iconSize().width() == 24
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_store.py tests/test_ui_widgets.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests and confirm they pass.** Same command. Expected: exit 0.
- [ ] **Step 5: Add a selftest step.** With `apply_ui_layout({"mirror": True, ...})`, assert:
  - `win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea`;
  - `win.tray_dock.side == "left"`;
  - mirror off puts everything back.

  Print `"layout: mirror, spacing, icons OK"`. Run it on the hidden desktop. Expected: exit 0, and the line is printed.

### Task 6: Christmas extras: snow, lights, snow caps, star

**Files:**
- Create: `postterra_sketchmapper/ui/festive.py`
- Modify these places:

  | File | Change |
  |---|---|
  | `gui.py` | `paintEvent` (around 390): snow behind the frame |
  | `ui/glass.py` | `GlassBackdrop.eventFilter` paint: snow and the cap on the cards, after the glass, under the children |
  | `ui/windowglass.py` | `_paint_dialog`: snow on the sheet |
  | `ui/topbar.py` | add `TopBar.set_star(on: bool)`: a "★" `QLabel` in `highlight`, before `AppName` |

- Test: `tests/test_ui_festive.py`

**Interfaces:**
- Consumes `th.active()` (`snow`, `lights`, `snow_caps`, `star`), `th.palette()["highlight"]` and `motion.enabled()`.
- `flakes(width: int, height: int, t: float, density: float = 1.0) -> list[tuple[float, float, float, float]]`:
  - returns `(x, y, radius, alpha)` in window coordinates, deterministic for the same arguments;
  - count = `int(width * height / 9000 * density)`;
  - flake *i* is seeded from *i*:
    - speed 18–40 px/s, radius 1.2–3.2;
    - sideways sway 6–14 px with a 3–7 s period;
    - `y = (y0 + speed * t) % (height + 10) - 5`.
- `paint_snow(p: QPainter, area: QRect, origin: QPoint, window: QSize, t: float, light: bool) -> None`:
  - draws only the flakes inside `area`;
  - `origin` is `area`'s top-left in window coordinates;
  - flakes are white; on light themes they get a faint `#9fb3c8` outline.
- `paint_snow_cap(p: QPainter, rect: QRectF, radius: float) -> None`: a soft white wavy rim 7 px deep along `rect`'s top edge, inside the rounded corners.
- `class FestiveClock(QObject)`, one per app via `clock() -> FestiveClock`:
  - `register(w: QWidget, region: Callable[[], QRegion] | None = None)` and `unregister(w)`;
  - `time() -> float`, `running() -> bool`, `sync() -> None` (starts or stops the 50 ms timer);
  - `_active() -> bool` is the hook tests monkeypatch.
  - It runs only when all of these hold:
    - snow or lights is on;
    - `motion.enabled()`;
    - `_active()`, meaning the application is active and the top window is not minimised;
    - a registered widget is visible.
  - Each tick calls `w.update(region())`, or `w.update()` when there is no region.
- `class LightsStrip(QWidget)`:
  - a mouse-transparent child of `top_bar_holder`, 10 px high along its bottom edge;
  - a bulb every 34 px, cycling `#e5484d`, `#30a46c`, `#ffc53d`, `#4ea8ff`, on a wire of `muted`;
  - bulb *i*'s brightness is `0.55 + 0.45 * sin(t * 2.2 + i * 1.7)`.
- `class SnowCap(QWidget)`: a mouse-transparent overlay on the top edge of a target widget (`top_bar_holder`, the command bar). It paints `paint_snow_cap`.
- `retheme(win) -> None`:
  - creates, shows or hides the strip, caps and star for `win` from `th.active()`;
  - registers `win` with region = window rect minus the 3D view widget's rect (so VTK never repaints);
  - registers the glass cards and visible dialogs;
  - calls `clock().sync()`.

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_festive.py`:

```python
from PySide6 import QtCore, QtGui, QtWidgets
from postterra_sketchmapper.ui import appearance as ap, festive, theme

def test_flakes_are_the_same_for_the_same_time():
    assert festive.flakes(800, 600, 3.0) == festive.flakes(800, 600, 3.0)

def test_flakes_fall():
    a, b = festive.flakes(800, 600, 3.0), festive.flakes(800, 600, 3.1)
    assert sum(1 for p, q in zip(a, b) if q[1] > p[1]) > 0.9 * len(a)

def test_flake_count_scales_with_area():
    assert len(festive.flakes(900, 900, 0)) == 90 and len(festive.flakes(900, 900, 0, density=2)) == 180

def test_clock_runs_only_with_snow_and_motion(qapp, monkeypatch):
    from postterra_sketchmapper.ui import motion
    c = festive.clock(); w = QtWidgets.QWidget(); w.show()
    monkeypatch.setattr(c, "_active", lambda: True)
    try:
        theme.set_active(ap.preset("christmas")); c.register(w)
        monkeypatch.setattr(motion, "enabled", lambda: False); c.sync(); assert not c.running()
        monkeypatch.setattr(motion, "enabled", lambda: True); c.sync(); assert c.running()
        theme.set_active(ap.preset("light")); c.sync(); assert not c.running()
    finally:
        c.unregister(w); theme.set_active(ap.preset("light")); c.sync()

def test_one_clock_for_many_switches(qapp):
    for pid in ap.PRESET_ORDER * 3:
        theme.set_active(ap.preset(pid)); festive.clock().sync()
    assert festive.clock() is festive.clock() and len(festive.clock().findChildren(QtCore.QTimer)) == 1
    theme.set_active(ap.preset("light")); festive.clock().sync()

def test_lights_strip_paints_bulbs(qapp):
    host = QtWidgets.QWidget(); host.resize(400, 40)
    s = festive.LightsStrip(host); s.setGeometry(0, 30, 400, 10)
    img = s.grab().toImage()
    px = [img.pixelColor(x, y) for x in range(400) for y in range(10)]
    assert any(c.red() > c.green() + 60 and c.red() > c.blue() + 60 for c in px)  # a red bulb, however dim
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_festive.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `ui/festive.py` and the four hooks.**
- [ ] **Step 4: Run the tests and confirm they pass.** Same command. Expected: exit 0.
- [ ] **Step 5: Add a selftest step for Christmas.** Apply `ap.preset("christmas")`, then assert:
  - `festive.clock().running()`;
  - the lights strip is visible;
  - the star is visible;
  - the render-window `EndEvent` count is unchanged over 0.6 s of `processEvents` (snow never renders VTK).

  Then go back to Light and assert the clock stopped. Print `"christmas: snow, lights, caps, star; no 3D renders OK"`. Run it on the hidden desktop. Expected: exit 0, and the line is printed.

### Task 7: Theme studio window

**Files:**
- Create: `postterra_sketchmapper/ui/theme_studio.py`
- Modify: `postterra_sketchmapper/gui.py`: `open_theme_studio()` opens a single non-modal `ThemeStudio`, which is raised if it is already open.
- Test: `tests/test_ui_theme_studio.py`

**Interfaces:**
- `ThemeStudio(parent, apply: Callable[[Theme], None], get_layout: Callable[[], dict], set_layout: Callable[[dict], None], current: Theme)`:
  - `QDialog`, title "Theme studio";
  - `get_layout`'s dict holds `mirror`, `spacing`, `icons` and `tool_names`.
- Widgets:
  - **`self.list`:** a `QListWidget`.
    - Its header items ("Preset themes" and "My themes") are not selectable.
    - Theme items carry the `Theme` in `Qt.UserRole` and show a `swatch_icon`.
  - **`self.tabs`:** a `QTabWidget` with these sections:

    | Section | Controls |
    |---|---|
    | Colours | colour buttons `field_accent`, `field_highlight`, `field_text`, `field_muted`, `field_panel`, `field_backdrop`, `field_blob1`..`field_blob4`; each opens `QColorDialog` |
    | Glass & shape | `field_see_through` slider 0–100; `field_blur` slider 50–200 (%); `field_glass_style` combo Liquid / Frosted / Solid; `field_roundness` slider 0–200 (%) |
    | Text | `field_font_family` `QFontComboBox`; `field_font_size` `QDoubleSpinBox` 8–12, step 0.5 |
    | Layout | `layout_mirror` checkbox; `layout_spacing` combo; `layout_icons` combo; `layout_tool_names` checkbox |
    | Extras | `field_snow`, `field_lights`, `field_snow_caps`, `field_star` checkboxes |

  - **`self.warning`:** a `QLabel`. When `not readable`, it says *"Text may be hard to read on these panels (contrast 2.1 : 1)."* with the ratio to 1 decimal.
  - **Buttons:** Duplicate, Rename…, Delete, Export…, Import…, Reset, Undo changes, Close.
- Methods:
  - `set_value(field: str, value) -> None`: what each control calls, and what the tests drive.
  - `flush() -> None`: saves now.
  - `current: Theme`.
- Behaviour:
  - **Opening the studio applies nothing:** the start item is selected with signals blocked.
  - **First change to a builtin:** `current = appearance.editable_copy(current)`. The copy is added to the list, selected, and remembered in `self._made`.
  - **Every change:** sets the field with `dataclasses.replace`, calls `apply(current)`, and restarts a 400 ms single-shot timer that calls `appearance.save_theme(current)`.
  - **Selecting a list item** calls `apply` on that theme. It makes no copy.
  - **Undo changes:**
    - calls `apply(start theme)` and `set_layout(start layout)`;
    - deletes every name in `self._made`;
    - refreshes the list.
  - **Reset:** the fields come from `appearance.preset(current.preset)`, keeping `name` and `builtin=False`. It is disabled when `current.preset == ""` or the theme is builtin.
  - **Delete / Rename:** disabled for builtins. Deleting the active theme applies `preset(current.preset or current.base)`.
  - **Import:** a `ThemeFileError` shows `QMessageBox.warning(self, "Import theme", "<file> is not a SketchMapper theme.")`.
  - **Layout controls** call `set_layout` with the changed key. They never touch the theme.

- [ ] **Step 1: Write the failing tests** in `tests/test_ui_theme_studio.py`:

```python
from PySide6 import QtWidgets
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui.theme_studio import ThemeStudio

LAYOUT = {"mirror": False, "spacing": "normal", "icons": "normal", "tool_names": False}

def _studio(start="christmas"):
    applied, layouts = [], []
    s = ThemeStudio(None, applied.append, lambda: dict(LAYOUT), layouts.append, ap.preset(start))
    return s, applied, layouts

def test_editing_a_preset_makes_and_saves_a_copy(qapp):
    s, applied, _ = _studio()
    s.set_value("accent", "#ff0000"); s.flush()
    assert applied[-1].name == "Christmas (my copy)" and applied[-1].accent == "#ff0000"
    assert [t.name for t in ap.own_themes()] == ["Christmas (my copy)"]
    assert ap.preset("christmas").accent != "#ff0000"

def test_undo_changes_restores_and_removes_copies(qapp):
    s, applied, layouts = _studio()
    s.set_value("roundness", 0.0); s.findChild(QtWidgets.QCheckBox, "layout_mirror").setChecked(True)
    s.findChild(QtWidgets.QPushButton, "undo_changes").click()
    assert applied[-1] == ap.preset("christmas") and layouts[-1] == LAYOUT and ap.own_themes() == []

def test_selecting_a_preset_applies_it_without_a_copy(qapp):
    s, applied, _ = _studio("light")
    item = next(s.list.item(i) for i in range(s.list.count()) if s.list.item(i).text() == "Ocean")
    s.list.setCurrentItem(item)
    assert applied[-1] == ap.preset("ocean") and ap.own_themes() == []

def test_readability_warning_shows_for_low_contrast(qapp):
    s, _, _ = _studio("light")
    assert not s.warning.isVisibleTo(s)
    s.set_value("text", ap.preset("light").panel)
    assert s.warning.isVisibleTo(s) and "hard to read" in s.warning.text()

def test_delete_and_rename_are_off_for_presets(qapp):
    s, _, _ = _studio("dark")
    assert not s.findChild(QtWidgets.QPushButton, "delete").isEnabled()
    assert not s.findChild(QtWidgets.QPushButton, "rename").isEnabled()

def test_import_of_a_bad_file_says_so(qapp, tmp_path, monkeypatch):
    bad = tmp_path / "x.pttheme"; bad.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (str(bad), ""))
    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    s, _, _ = _studio("light")
    s.findChild(QtWidgets.QPushButton, "import").click()
    assert said and "not a SketchMapper theme" in said[0]

def test_layout_controls_only_change_the_layout(qapp):
    s, applied, layouts = _studio("light")
    s.findChild(QtWidgets.QComboBox, "layout_spacing").setCurrentText("Roomy")
    assert layouts[-1]["spacing"] == "roomy" and applied == []
```

- [ ] **Step 2: Run the tests and confirm they fail.** Run `python -u -X faulthandler -m pytest tests/test_ui_theme_studio.py -q`. Expected: FAIL.
- [ ] **Step 3: Implement `ui/theme_studio.py`.**
  - Set the button object names: `duplicate`, `rename`, `delete`, `export`, `import`, `reset`, `undo_changes`, `close`.
  - Spacing combo items: Compact / Normal / Roomy. Icons combo items: Small / Normal / Large.
- [ ] **Step 4: Run the tests and confirm they pass.** Same command. Expected: exit 0.
- [ ] **Step 5: Add a selftest step for the studio.**
  - `win.open_theme_studio()` opens it.
  - `set_value("accent", "#aa3366")` changes `th.palette()["accent"]`.
  - Undo changes restores it.
  - Closing it leaves the app on the start theme.

  Print `"theme studio: live edit + undo OK"`. Run it on the hidden desktop. Expected: exit 0, and the line is printed.

### Task 8: Pictures, README, memory, full check

**Files:**
- Create the scratch script `C:\Users\User\AppData\Local\Temp\claude\s\259595635046\scratchpad\themeshots.py`, based on `dlgshots.py`.
- Modify: `README.md` (a Themes bullet and the code list entries).
- Modify the memory file `sketchmapper-app.md`.

- [ ] **Step 1: Take the pictures on the hidden desktop.** Run `themeshots.py` through `hidden_desktop.py`. It saves:
  - the main window under each of the 8 presets;
  - the picker open;
  - the studio open on "Christmas (my copy)";
  - a message box in Christmas.

  Expected: 11 PNGs and a log with no `FAILED`.
- [ ] **Step 2: Look at every picture.**
  - Text is readable.
  - Snow shows only on the UI parts.
  - The 3D view is the same in Light and Ocean (both light base).
- [ ] **Step 3: Run the full tests.** Run `python -u -X faulthandler -m pytest -q`. Expected: exit 0, no failures.
- [ ] **Step 4: Run the whole selftest on the hidden desktop.** Expected: exit 0.
- [ ] **Step 5: Start and quit the real app on the hidden desktop.**
  - First with Christmas active, then with Graphite.
  - Expected: exit code 0 both times.
- [ ] **Step 6: Update the README and memory, and send the user the pictures.**
