# PostTerra SketchMapper UI Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the PostTerra SketchMapper window as the approved "Sticker studio" mix (A + B + C + E + F): light/dark themes, a
step bar, a tool rail, a sticker library, Scene + properties on the right, Plan + 3D with a wall bar, Present mode,
and sticker handles in 3D.

**Architecture:** The new widgets live in a new `postterra_sketchmapper/ui/` package. The geometry and storage logic that needs no
window goes in plain modules (`steps.py`, `walls.py`, `plan.py`, `handles.py`, `library.py`) with unit tests.
`MainWindow` in `postterra_sketchmapper/gui.py` keeps its logic and every public attribute name; only its build and wiring code
changes. There are 7 phases, each of which leaves `main` working and is pushed when it is done.

**Tech Stack:** Python 3.10+, PySide6 (QtWidgets, QtSvg), PyVista / pyvistaqt / VTK, shapely, numpy, PIL, pytest.

**Spec:** `docs/superpowers/specs/2026-12-03-ui-redesign-design.md` (mockups in
`docs/superpowers/specs/2026-12-03-ui-redesign/`).

## Global Constraints

**Workflow**
- Work on `main`. Commit after every task.
- Push after every phase:
  1. `git fetch`
  2. `git rebase -X ignore-cr-at-eol origin/main` (resolve conflicts by keeping both sides)
  3. `python -m pytest -p no:anyio`
  4. push at once
  5. also `git push mine main` if a remote called `mine` exists
- Anthony's auto-sync pushes to `main` every few minutes, so check pulled `.py` files for NUL bytes.

**Names and tabs**
- Keep these `MainWindow` attribute names and types:
  - `tabs`, `bld_list`, `placed_list`, `lib_list`
  - `s_w`, `s_h`, `s_rot`, `s_op`, `s_lock`
  - `t_scope`, `t_target`, `t_source`
  - `snap`, `new_h`, `sun_on`, `sun_time`, `sun_info`
  - `show_outlines`, `show_points`
  - `undo_act`, `redo_act`, `delete_act`, `tool_actions`, `mode_buttons`
  - `scene_tree`, `scene_dock`, `dock`, `order`, `main_view`, `info`, `georef`
  - methods `set_mode`, `set_view_count`, `move_view`, `set_panel_side`, `swap_panels`, `delete_selection`,
    `open_data`, `open_project`
- `tabs` stays a `QTabWidget` with its tab bar hidden. Page indexes: 0 Open file, 1 Buildings, 2 Stickers,
  3 Export. The self-test check `win.tabs.currentIndex() == 2` after opening an outline BIN must still pass.

**Theme**
- Light (default) / Dark palettes, exactly as in spec section 4.2:

  | Role | Light | Dark |
  |---|---|---|
  | bg | `#ffffff` | `#16181d` |
  | panel | `#fafaf8` | `#1c1f26` |
  | line | `#D3D1C7` | `#2c313a` |
  | text | `#2C2C2A` | `#e4e6ea` |
  | muted | `#6b6a65` | `#8b919a` |
  | accent | `#185FA5` | `#378ADD` |
  | accent_soft / accent_text | `#E6F1FB` / `#0C447C` | `#2d3d55` / `#9cc6f0` |
  | ok / ok_text | `#EAF3DE` / `#27500A` | `#1f3a24` / `#97C459` |

- 3D background: light is a gradient from `#eef1f4` to `#fbfcfd`; dark is `#1d2127` → `#465061`.
- Qt style "Fusion" plus the theme stylesheet. Font "Segoe UI".

**Icons**
- Tabler icons (MIT) as SVG files in `postterra_sketchmapper/icons/`, with `postterra_sketchmapper/icons/LICENSE-tabler.txt`.
- Downloading them needs the user's OK first. If a file is missing, show text only.

**Tests and dependencies**
- No new pip dependencies.
- Tests and the self-test never touch the real profile: the environment variable `POSTTERRA_HOME` points settings and
  library storage at a temporary folder.
- `python -m pytest -p no:anyio` must pass after every task.
- `python -m postterra_sketchmapper --selftest <png>` must pass at the end of every phase. Its modelling part was already flaky
  before this work, about 1 run in 3; re-run once before treating a failure as new.

**Behaviour that must not change**
- The Delete key still runs `delete_selection` unchanged.
- Every current shortcut keeps working.

## Review Focus

These are the five input classes or failure modes most likely to bite a real user. Each one has a test in the task
that owns the code.

1. **Long names.** Long building or file names (Cloud Mapper names, "Building 1 tower 1 …") must be shortened with
   "…" and a tooltip in the tree, wall bar, top bar and title card, never pushing the layout wider. *Task 3 (`elide`).*
2. **Mesh-only or empty files.** For a mesh-only file (no outlines) or a file whose lines make no buildings:
   - the Buildings card explains it;
   - the wall bar is hidden;
   - the Plan view is empty without errors;
   - Before / After only hides stickers.

   *Tasks 4, 11, 13 and 14.*
3. **Big scenes.** Hundreds of buildings with 50-corner outlines must not make selection or plan redraw slow:
   walls for 500 × 50-gons in under 0.5 s. *Task 10.*
4. **Opening a file while in Present mode or the Plan view.** Present mode is left first, and the plan redraws for
   the new data. *Tasks 12 and 15, self-test.*
5. **Switching theme with a split view and a selection showing.** Every renderer, the plan colours, labels and the
   status chip update straight away. *Task 12, self-test.*

---

## Phase 1: Theme and frame

### Task 1: Settings store (`postterra_sketchmapper/ui/store.py`)

**Files:**
- Create: `postterra_sketchmapper/ui/__init__.py` (empty) and `postterra_sketchmapper/ui/store.py`
- Test: `tests/test_ui_store.py`

**Interfaces:**
- Produces:
  - `settings() -> QtCore.QSettings`
  - `app_data_dir() -> pathlib.Path`
  - `theme() -> str` (`"light"` | `"dark"`) and `set_theme(name: str) -> None`
  - `recent_files() -> list[str]` and `add_recent_file(path: str) -> None`
- Behaviour:
  - When `POSTTERRA_HOME` is set, `settings()` is `QSettings(<home>/settings.ini, IniFormat)` and `app_data_dir()` is
    `<home>/data`.
  - Otherwise `settings()` is `QSettings("PostTerra", "PostTerra SketchMapper")` and `app_data_dir()` is
    `QStandardPaths.AppDataLocation`.
  - The directory is created on first use.

- [ ] **Step 1: Write the failing tests**

```python
def test_home_override_keeps_settings_and_data_out_of_the_real_profile(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper.ui import store
    s = store.settings(); s.setValue("probe", 1); s.sync()
    assert (tmp_path / "settings.ini").exists()
    assert store.app_data_dir() == tmp_path / "data" and (tmp_path / "data").is_dir()

def test_theme_defaults_to_light_and_is_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper.ui import store
    assert store.theme() == "light"
    store.set_theme("dark")
    assert store.theme() == "dark"

def test_recent_files_newest_first_without_duplicates_and_at_most_8(tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper.ui import store
    for i in range(10):
        store.add_recent_file(f"C:/x/f{i}.bin")
    store.add_recent_file("C:/x/f3.bin")
    r = store.recent_files()
    assert r[0].endswith("f3.bin") and len(r) == 8 and len(set(r)) == 8
```

- [ ] **Step 2: Run them and see them fail.** Run `python -m pytest -p no:anyio tests/test_ui_store.py -v`.
  Expected: FAIL with `ModuleNotFoundError: postterra_sketchmapper.ui`.
- [ ] **Step 3: Implement `store.py` with the interfaces above.**
  - `theme()` returns `"light"` for anything other than `"dark"`.
  - Recent paths are stored as a list under the key `recent`.
- [ ] **Step 4: Run them and see them pass.** Run the same command. Expected: 3 passed.
- [ ] **Step 5: Commit.** `git add postterra_sketchmapper/ui tests/test_ui_store.py`, then
  `git commit -m "Add the UI settings store (theme, recent files, test-safe home folder)"`

### Task 2: Theme and icons (`postterra_sketchmapper/ui/theme.py`, `postterra_sketchmapper/icons/`)

**Files:**
- Create: `postterra_sketchmapper/ui/theme.py` and `postterra_sketchmapper/icons/*.svg` + `postterra_sketchmapper/icons/LICENSE-tabler.txt`
- Test: `tests/test_ui_theme.py`

**Interfaces:**
- Produces:
  - `PALETTES: dict[str, dict[str, str]]`, keyed `light` / `dark`, with the role names from Global Constraints:
    `bg panel line text muted accent accent_soft accent_text ok ok_text`
  - `ViewStyle` (dataclass) with these fields, all hex strings:
    - `bg`, `bg_top`
    - `ground`, `grid`
    - `label_text`, `label_bg`
    - `outline`, `highlight`
    - `plan_fill`, `plan_line`, `plan_grid`
    - `sky_top`, `sky_bottom`
  - `view_style(name: str) -> ViewStyle`
  - `stylesheet(name: str) -> str`
  - `apply_theme(app: QApplication, name: str) -> None`, which sets the Fusion style and the stylesheet
  - `icon(name: str, color: str, size: int = 24) -> QIcon`
  - `TOOL_ICONS: dict[str, str]`
  - `readable_outline_rgb(rgb: tuple[int, int, int], theme: str) -> tuple[int, int, int]`
- The icon names (Tabler outline set):
  - menu-2, pointer, square, polygon, arrow-autofit-height, arrows-move, rotate-clockwise, ruler-measure
  - bucket, sticker, drag-drop, sun, moon, arrow-back-up, arrow-forward-up, download
  - search, upload, typography, adjustments, chevron-right, chevron-down, arrow-right, trash, eye, eye-off
  - cube, focus-2, rotate-360, camera, maximize, hand-click, circle-check, folder-open, file-plus, sparkles
  - player-play, presentation
- `TOOL_ICONS`:

  | Mode | Icon |
  |---|---|
  | select | pointer |
  | rect | square |
  | poly | polygon |
  | pushpull | arrow-autofit-height |
  | movebld | arrows-move |
  | rotatebld | rotate-clockwise |
  | tape | ruler-measure |
  | paint | bucket |
  | place | sticker |
  | move | drag-drop |

- [ ] **Step 1: Ask the user's OK** to download the listed SVGs and the licence from
  `https://unpkg.com/@tabler/icons@3.19.0/icons/outline/<name>.svg` and
  `https://unpkg.com/@tabler/icons@3.19.0/LICENSE`. State the total size (about 30 small files, under 50 KB).
  Download them into `postterra_sketchmapper/icons/` only after the user says yes. Without a yes, skip the icons; the code below
  falls back to text.
- [ ] **Step 2: Write the failing tests**

```python
import os; os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from postterra_sketchmapper.ui import theme

def test_palettes_have_the_spec_colours():
    assert theme.PALETTES["light"]["accent"] == "#185FA5" and theme.PALETTES["dark"]["accent"] == "#378ADD"
    assert theme.PALETTES["light"]["bg"] == "#ffffff" and theme.PALETTES["dark"]["bg"] == "#16181d"

def test_stylesheet_uses_the_theme_colours():
    qss = theme.stylesheet("dark")
    assert "#16181d" in qss and "#378ADD" in qss and "#185FA5" not in qss

def test_light_theme_darkens_only_too_light_outline_colours():
    y = theme.readable_outline_rgb((255, 255, 0), "light")
    assert y != (255, 255, 0) and (0.2126 * y[0] + 0.7152 * y[1] + 0.0722 * y[2]) / 255 <= 0.6
    assert theme.readable_outline_rgb((200, 30, 30), "light") == (200, 30, 30)
    assert theme.readable_outline_rgb((255, 255, 0), "dark") == (255, 255, 0)

def test_icons_are_tinted_and_a_missing_icon_gives_a_null_icon(qapp):
    assert theme.icon("no-such-icon", "#000000").isNull()
    if (theme.ICON_DIR / "pointer.svg").exists():
        assert not theme.icon("pointer", "#185FA5").isNull()

def test_every_tool_has_an_icon_name():
    from postterra_sketchmapper.gui import TOOLS
    assert {mode for mode, *_ in TOOLS} <= set(theme.TOOL_ICONS)
```

  Put a session-scoped `qapp` fixture that creates or reuses a `QApplication` in `tests/conftest.py`, with
  `QT_QPA_PLATFORM=offscreen` set before the import.
- [ ] **Step 3: Run them and see them fail.** Run `python -m pytest -p no:anyio tests/test_ui_theme.py -v`.
  Expected: FAIL (no module).
- [ ] **Step 4: Implement `theme.py`.**
  - `icon` replaces `currentColor` in the SVG text with the colour, renders it with `QSvgRenderer` into a 2×
    `QPixmap`, and returns a `QIcon`. A missing file gives `QIcon()`.
  - `readable_outline_rgb` scales the RGB down to luminance 0.6 when the luminance is above 0.75, in the light theme
    only.
  - The stylesheet covers:
    - `QMainWindow`, `QDockWidget` and its title, `QToolButton` (checked = `accent_soft` / `accent_text`),
      `QPushButton`, `QPushButton[primary="true"]` (accent background, white text), `QLineEdit`, `QComboBox`,
      spin boxes, `QTreeWidget`, `QListWidget`, `QScrollArea`, `QMenu`, `QStatusBar`, `QSlider`;
    - the object names used by later tasks: `#TopBar`, `#ToolRail`, `#HintCard`, `#OkCard`, `#StatusChip`,
      `#WallBar`, `#ViewBar`, `#PresentBar`, `#TitleCard`.
- [ ] **Step 5: Run them and see them pass.** Expected: 5 passed.
- [ ] **Step 6: Commit.** `git add postterra_sketchmapper/ui/theme.py postterra_sketchmapper/icons tests/test_ui_theme.py tests/conftest.py`, then
  `git commit -m "Add light/dark themes and Tabler icons"`

### Task 3: Frame widgets (`postterra_sketchmapper/ui/widgets.py`, `topbar.py`, `toolrail.py`)

**Files:**
- Create: `postterra_sketchmapper/ui/widgets.py`, `postterra_sketchmapper/ui/topbar.py`, `postterra_sketchmapper/ui/toolrail.py`
- Test: `tests/test_ui_widgets.py`

**Interfaces:**
- Produces in `widgets.py`:
  - `elide(text: str, max_chars: int) -> str`
  - `Segmented(QWidget)`: `Segmented(labels: list[str])`, `index() -> int`, `set_index(i: int)` (no signal),
    signal `changed(int)`
  - `Fold(QWidget)`: `Fold(title: str, content: QWidget, open: bool = False)`, `is_open() -> bool`,
    `set_open(bool)`
  - `HintCard(QFrame)`: object name `HintCard`, `set_text(str)`
  - `OkCard(QFrame)`: object name `OkCard`, `set_text(text: str, kind: str)` where kind is `"ok"` or `"todo"`
- Produces in `topbar.py`:
  - `StepBar(QWidget)`: `StepBar(names: list[str])`, `set_state(done: set[int], current: int | None)`,
    `step_state(i) -> str` (`"done"` | `"current"` | `"todo"`), signal `stepClicked(int)`
  - `TopBar(QWidget)`: object name `TopBar`
    - constructor: `TopBar(menu: QMenu, undo: QAction, redo: QAction, steps: list[str])`
    - attribute `step_bar`
    - methods `set_file_name(str)`, `set_present(bool)`
    - signals `presentToggled(bool)`, `themeToggled()`, `exportClicked()`
- Produces in `toolrail.py`:
  - `ToolRail(QWidget)`: object name `ToolRail`
    - constructor: `ToolRail(actions: list[QAction | None], bottom: list[QAction])`, where `None` is a separator
    - `buttons() -> list[QToolButton]`
    - `retint(color: str, active: str)`, which re-colours the icons after a theme switch
    - each button uses `setDefaultAction`, `Qt.ToolButtonTextUnderIcon`, and a fixed width of 64

- [ ] **Step 1: Write the failing tests**

```python
def test_elide_keeps_short_names_and_shortens_long_ones():
    assert elide("Building 1", 20) == "Building 1"
    s = elide("Building 1 tower with a very long Cloud Mapper name", 20)
    assert len(s) == 20 and s.endswith("…")

def test_segmented_reports_clicks_and_set_index_is_silent(qapp):
    seg, got = Segmented(["3D", "Plan + 3D", "3 views"]), []
    seg.changed.connect(got.append)
    seg.set_index(1)
    assert seg.index() == 1 and got == []
    seg._buttons[2].click()
    assert seg.index() == 2 and got == [2]

def test_fold_starts_closed_and_opens(qapp):
    f = Fold("Advanced", QtWidgets.QLabel("x"))
    assert not f.is_open()
    f.set_open(True)
    assert f.is_open()

def test_step_bar_states_and_clicks(qapp):
    bar, got = StepBar(["Open file", "Buildings", "Stickers", "Export"]), []
    bar.stepClicked.connect(got.append)
    bar.set_state({0, 1}, 2)
    assert [bar.step_state(i) for i in range(4)] == ["done", "done", "current", "todo"]
    bar._buttons[3].click()
    assert got == [3]

def test_tool_rail_has_one_button_per_action_with_words_under_icons(qapp):
    acts = [QtGui.QAction(t) for t in ("Select", "Rectangle", "Paint")]
    rail = ToolRail([acts[0], acts[1], None, acts[2]], bottom=[QtGui.QAction("Sun")])
    texts = [b.text() for b in rail.buttons()]
    assert texts == ["Select", "Rectangle", "Paint", "Sun"]
    assert all(b.toolButtonStyle() == Qt.ToolButtonTextUnderIcon for b in rail.buttons())
```

- [ ] **Step 2: Run them and see them fail.** Run `python -m pytest -p no:anyio tests/test_ui_widgets.py -v`.
  Expected: FAIL (imports).
- [ ] **Step 3: Implement the widgets.**
  - `Segmented` keeps its `QToolButton`s in `_buttons`, all checkable and exclusive.
  - `StepBar` keeps its buttons in `_buttons`. Each one shows a circle and a label: done shows ✓ in the `ok` colours,
    current shows the number in the accent colour, todo shows the number in muted grey. Separator lines go between
    the steps.
  - `TopBar` lays out, from left to right:
    - ☰ (`QToolButton` with `menu`, popup mode instant)
    - "PostTerra SketchMapper" in bold, then the file name in muted text (elided to 40 characters, full name as the tooltip)
    - stretch, `step_bar`, stretch
    - undo and redo tool buttons (icon only)
    - a `Segmented(["Design", "Present"])`
    - the theme button (moon icon in light, sun icon in dark)
    - the Export `QPushButton` with property `primary="true"`
- [ ] **Step 4: Run them and see them pass.** Expected: 6 passed.
- [ ] **Step 5: Commit.** `git commit -m "Add top bar, step bar, tool rail and small UI widgets"`

### Task 4: Step state (`postterra_sketchmapper/steps.py`)

**Files:**
- Create: `postterra_sketchmapper/steps.py`
- Test: `tests/test_steps.py`

**Interfaces:**
- Produces:
  - `STEPS = ("Open file", "Buildings", "Stickers", "Export")`
  - `done_steps(project) -> set[int]`
  - `buildings_summary(project) -> tuple[str, str]`, returning `(text, kind)` with kind `"ok"` or `"todo"`
- Rules:
  - Step 0 is done if `project.data is not None or project.building_mesh is not None`.
  - Step 1 is done if `(project.buildings and project.building_mesh is not None) or project.mesh_data is not None`.
  - Step 2 is done if there are stickers, or `textures`, or `building_textures`.
  - Step 3 is never done.

- [ ] **Step 1: Write the failing tests.** Use the `scene` fixture pattern from `tests/test_scene_tree.py`
  (`Project().new_scene()` + `add_building(box(...), height=...)`) and `load_file("tests/demo_outlines.bin")` /
  `load_file("tests/demo_buildings.obj")` with `prj.set_data(data, path)`.

```python
def test_fresh_project_has_nothing_done():          assert done_steps(Project()) == set()
def test_empty_scene_ticks_open_file():             # prj.new_scene()
    assert done_steps(prj) == {0}
def test_blocks_tick_buildings():                   # + add_building(box(0, 0, 10, 6), height=8)
    assert done_steps(prj) == {0, 1}
def test_a_sticker_ticks_stickers():                # + add_sticker(...)
    assert done_steps(prj) == {0, 1, 2}
def test_a_material_alone_ticks_stickers():         # + set_surface_texture("walls", img(), 2.0)
    assert 2 in done_steps(prj)
def test_summary_for_an_outline_file():
    assert buildings_summary(prj) == ("4 buildings read from the file · Cloud Mapper outlines", "ok")
def test_summary_for_one_drawn_building():          assert buildings_summary(prj) == ("1 building", "ok")
def test_summary_without_data():
    assert buildings_summary(Project()) == ("Open a file or start an empty scene first.", "todo")
def test_summary_for_a_mesh_without_buildings():    # demo_buildings.obj loaded, nothing extracted
    assert buildings_summary(prj) == ("No buildings yet: Find outlines, or put stickers straight on the mesh.", "todo")
```

  First check the demo outline file's real layout name, which is `data.layout`; use that value in the expected text.

- [ ] **Step 2: Run them and see them fail.** Run `python -m pytest -p no:anyio tests/test_steps.py -v`.
- [ ] **Step 3: Implement `steps.py`.** The texts for the other cases:
  - a point cloud with no buildings: `"No buildings yet: Find outlines."`
  - an outline file whose lines made no buildings: `"No buildings could be made from the lines in this file."`
    with kind `"todo"`
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "Add step state and buildings summary for the step bar"`

### Task 5: Wire the frame into `MainWindow`

**Files:**
- Modify: `postterra_sketchmapper/gui.py`:
  - `__init__` (around lines 284–355)
  - `_setup_plotter` (around line 363)
  - `_build_panel` (around line 394)
  - `_build_toolbar` (around line 722)
  - `_build_menu` (around line 771)
  - `_hint` (around line 829)
  - `_new_view_renderer` and `render_ground`
  - `_render_dimensions`, `render_outlines`
  - `selftest`, `main`
- Create: `tools/ui_screens.py`, a script that saves light and dark screenshots of each step and of Present mode
  into a folder, for comparison with the mockups

**Interfaces:**
- Consumes: Tasks 1–4.
- Produces on `MainWindow`:
  - `top_bar: TopBar`, `rail: ToolRail`
  - `set_theme(name: str) -> None`, `theme_name: str`
  - `go_to_step(i: int) -> None`
  - `refresh_steps() -> None`, called from `_sync_enabled`
  - `drawing_box: QGroupBox`, which holds `snap` and `new_h`
  - `sun_act: QAction`, checkable

**Steps**
- [ ] **Step 1: Build the frame in `MainWindow`.**
  - **Menu and top bar.** `_build_menu` fills a `QMenu` (☰) instead of `menuBar()`: the same File / Edit / Tools /
    View / Help sub-menus. Then `self.menuBar().hide()`. Every action is also added with `self.addAction(...)` so
    its shortcut works. `TopBar` goes on top as a `QToolBar` holding the widget (not movable, no handle).
  - **Tool rail.** `_build_toolbar` keeps creating `undo_act`, `redo_act`, `delete_act` and `tool_actions` exactly as
    now, then builds a `ToolRail` from the `TOOLS` order, with separators after `tape` and `paint`, and `sun_act` at
    the bottom. The rail goes in a left `QToolBar` (`Qt.LeftToolBarArea`, not movable).
  - **Drawing box.** `snap` and `new_h` move into a `QGroupBox("Drawing")` called `drawing_box`, added at the
    bottom of the Scene dock.
  - **Tabs.** `tabs.tabBar().hide()`. Step clicks call `go_to_step`. The Sun page stays as tab index 4 for now;
    `sun_act` switches to it, and the step bar then shows no current step.
  - **Export button.** `exportClicked` calls `go_to_step(3)`.
  - **Theme.** `set_theme` does all of this:
    - calls `apply_theme`;
    - recolours the plotter and every extra view renderer from `view_style()`, by making `_new_view_renderer` read
      `self.view_style`;
    - recolours the ground and grid in `render_ground`;
    - uses `label_text` / `label_bg` for the `_render_dimensions` labels;
    - sets the default outline colour to `view_style.outline` (instead of `#ffd21f`) and the highlight colour to
      `view_style.highlight`;
    - passes saved outline colours through `readable_outline_rgb`;
    - re-tints the rail and top bar icons;
    - saves the theme with `store.set_theme`.

    `main()` and `selftest()` apply `store.theme()` before the window is shown.
  - **Hints.** `_hint` no longer draws the 3D overlay text; it only writes to the status bar. (The status chip comes
    in Task 12.)
  - **Step bar sync.** `tabs.currentChanged` calls `refresh_steps()`, so the automatic page changes in
    `_data_loaded` / `build_3d` move the step bar too.
  - **File name.** `_data_loaded`, `_project_opened` and `new_scene` call `top_bar.set_file_name(...)` and
    `store.add_recent_file(path)` (the latter for real files only).
- [ ] **Step 2: Update the self-test.**
  - At the very start of `selftest`: `os.environ["POSTTERRA_HOME"] = str(Path(tempfile.mkdtemp(prefix="postterra_home_")))`.
  - Undo / Redo / Delete are now found as the same `QAction` objects through `win.undo_act` etc., not on the
    `"tools"` toolbar.
  - Add these checks:
    - after opening the outline BIN: `win.tabs.tabBar().isHidden()` and
      `win.top_bar.step_bar.step_state(2) == "current"`;
    - `len(win.rail.buttons()) == len(TOOLS) + 1`;
    - after `win.set_theme("dark")`, `win.plotter.renderer.GetBackground()` matches `#1d2127`; then go back to light.
- [ ] **Step 3: Run the tests and the self-test.**
  - `python -m pytest -p no:anyio`: all pass.
  - `python -m postterra_sketchmapper --selftest %TEMP%\postterra_phase1.png`: exit code 0.
- [ ] **Step 4: Compare with the mockups.** Run `python tools/ui_screens.py %TEMP%\postterra_screens` and compare the
  light and dark screenshots with mockups 1 and 2. Check that the top bar, rail and colours match, and that there is
  no white-on-white text.
- [ ] **Step 5: Commit, then push phase 1** as described in Global Constraints. Commit message:
  `git commit -m "New look, part 1: light/dark theme, top bar with steps, tool rail"`

## Phase 2: Step pages

### Task 6: Regroup the four step pages

**Files:**
- Modify: `postterra_sketchmapper/gui.py`: `_data_tab`, `_outline_tab`, `_sticker_tab`, `_export_tab`, `_data_loaded`,
  `_sync_enabled`, `_building_selection_changed`
- Test: the self-test additions below. The pure parts are already tested in Task 4.

**Interfaces:**
- Consumes: `Fold`, `HintCard`, `OkCard`, `buildings_summary`, `done_steps`, `store.recent_files`.
- Produces on `MainWindow`:
  - `recent_list: QListWidget`
  - `summary_card: OkCard`
  - `find_btn: QPushButton` (this is the old `extract_btn`; keep `extract_btn` as an alias)
  - `bld_name: QLineEdit`
  - `step_hints: dict[int, HintCard]`
  - `next_buttons: dict[int, QPushButton]`

**Steps**
- [ ] **Step 1: Rebuild the pages** as in spec section 4.4, reusing the existing widget objects:
  - **Open file:**
    - a primary "Open file…" button and "New empty scene";
    - "Generate demo files";
    - "Recent files" (`recent_list`, showing names, with the full path as the tooltip; missing files are skipped;
      a click calls `open_data` / `open_project`);
    - `info` inside a card;
    - `Fold("Advanced", …)` holding the Import options and Point display groups.
  - **Buildings:**
    - `summary_card`;
    - "Selected building": `bld_name` (Enter renames via `project.rename_building`), `bld_height` + `set_h`, and
      Delete / Hide (`set_building_hidden`);
    - `build_btn` (its text becomes "Rebuild 3D blocks" when blocks exist), `unbuild_btn`, `show_outlines`;
    - `find_btn`, visible only when `project.points_data is not None or project.mesh_data is not None`;
    - `Fold("Advanced: find outlines in a scan", …)` holding `pc_group` and `mesh_group`;
    - `bld_list`, kept in the layout but hidden.
  - **Stickers:**
    - the current library group (replaced in Phase 4);
    - the hint card;
    - `Fold("Surface material (brick, glass…)", …)` holding the Surface material group;
    - `mode_buttons`, hidden;
    - "Sticker size" and "Placed stickers": leave them as they are for now (they move in Phase 3).
  - **Export:** each group as a card, with `georef` in the 3D card.
  - **End of each page:** a `HintCard` (text from `STEP_HINTS`, see below) and a primary "Next: … →" button that
    calls `go_to_step(i + 1)`. Export has none.
  - **Hint text:**
    - step 0: "start";
    - step 1: "outlines" when there are buildings, otherwise "loaded";
    - step 2: "Pick a sticker, then click a wall to place it." When a library item is current: "Now click a wall to
      place <name>. Drag its corners to resize."
  - **Labels for the new layout.** Update the `STEP_HINTS` texts that point at tabs so they match the new layout:
    "Outlines tab" becomes "Buildings step", and "Stickers tab" becomes "Stickers step".
  - **Refreshing.** `_sync_enabled` calls `refresh_steps()`, which updates the step bar ticks, `summary_card`, the
    visibility of `find_btn` and the hint card texts.
- [ ] **Step 2: Add self-test checks.**
  - After opening the LAS file: `win.find_btn.isVisibleTo(win)` is true.
  - After opening the outline BIN:
    - `not win.find_btn.isVisibleTo(win)`;
    - `win.summary_card` text starts with `"4 buildings"`;
    - `win.recent_list.count() >= 1`.
- [ ] **Step 3: Run pytest and the self-test, then compare the screenshots with mockup 3.** Expected: all pass.
- [ ] **Step 4: Commit, then push phase 2.** Commit message:
  `git commit -m "New look, part 2: step pages with Advanced fold-outs, hints and recent files"`

## Phase 3: Right panel

### Task 7: Scene + properties dock

**Files:**
- Create: `postterra_sketchmapper/ui/rightpanel.py`
- Modify: `postterra_sketchmapper/gui.py`: `_build_scene_dock`, `_build_panel` (default dock sides), `_placed_changed`,
  `_building_selection_changed`, `set_mode`, `sun_act` handling, `_sun_tab`
- Test: `tests/test_ui_widgets.py` (add to it)

**Interfaces:**
- Produces:
  - `visible_sections(sticker_selected: bool, buildings_selected: int, mode: str, sun_open: bool) -> list[str]`,
    with values in the order `["sticker", "building", "drawing", "sun"]`
  - `RightPanel(QWidget)`: `RightPanel(tree_box: QWidget, sections: dict[str, QWidget])`,
    `show_sections(names: list[str])`
  - `MainWindow.sticker_box`, `building_box`, `sun_box` (`QGroupBox`), and `s_rot_slider: QSlider`
- The `"drawing"` section is shown for these modes: `{"rect", "poly", "pushpull", "movebld", "rotatebld"}`.

- [ ] **Step 1: Write the failing test**

```python
def test_sections_follow_selection_tool_and_sun():
    assert visible_sections(False, 0, "select", False) == []
    assert visible_sections(True, 0, "select", False) == ["sticker"]
    assert visible_sections(False, 2, "select", False) == ["building"]
    assert visible_sections(True, 1, "rect", True) == ["sticker", "building", "drawing", "sun"]
    assert visible_sections(False, 0, "paint", False) == []
```

- [ ] **Step 2: Run it and see it fail.**
- [ ] **Step 3: Implement `visible_sections` and `RightPanel`, then wire them in.**
  - **Dock sides.** `dock` goes to the left and `scene_dock` to the right by default.
  - **Selected sticker** (`sticker_box`): a thumbnail (`thumb_icon(st.image, 48)`), the name, "where" text (the
    building name for now; Task 13 adds the wall name), `s_w`, `s_h`, `s_lock`, and `s_rot` paired with
    `s_rot_slider` (−180..180, two-way synced with `blockSignals`), `s_op`, and a "Delete sticker" button.
  - **Selected building** (`building_box`): area, height, walls (the number of exterior edges for now; Task 13 uses
    wall groups), ground (`base_z` + `project.offset[2]`), the wall and roof material names (from `scene_outline`),
    and a Delete button.
  - **Drawing:** `drawing_box` from Task 5.
  - **Sun** (`sun_box`): the widgets of the old Sun tab, moved here. Remove tab index 4. `sun_act` toggles the
    section and sets `sun_on` to match.
  - **Refreshing.** Call `RightPanel.show_sections(visible_sections(...))` from `_placed_changed`,
    `_building_selection_changed`, `set_mode` and the `sun_act` toggle.
  - **Old Stickers-page groups.** Remove "Sticker size" from the Stickers page, because its widgets now live in
    `sticker_box`. Hide "Placed stickers"; `placed_list` stays as the internal model.
- [ ] **Step 4: Add self-test checks.**
  - After placing the first sticker: `win.sticker_box.isVisibleTo(win)`.
  - After `win.set_mode("rect")`: `win.drawing_box.isVisibleTo(win)`.
  - The existing sun checks still pass after `win.sun_act.trigger()`.
- [ ] **Step 5: Run pytest and the self-test, then compare the screenshots with mockup 1** (the right side).
- [ ] **Step 6: Commit, then push phase 3.** Commit message:
  `git commit -m "New look, part 3: Scene and properties panel on the right, Sun section"`

## Phase 4: Sticker library

### Task 8: Library store (`postterra_sketchmapper/library.py`)

**Files:**
- Create: `postterra_sketchmapper/library.py`
- Test: `tests/test_library.py`

**Interfaces:**
- Produces:
  - `CATEGORIES = ("Logos", "Text", "Signs", "Patterns")`
  - `LibraryItem` (dataclass): `name: str`, `category: str`, `path: Path`, and the property `image -> np.ndarray`
    (RGBA, loaded lazily and cached)
  - `StickerLibrary(root: Path)`, whose files live in `root/<category>/<name>.png`:
    - `items(category: str | None = None, query: str = "") -> list[LibraryItem]`, sorted by category order, then
      name
    - `add(name, image, category) -> LibraryItem`
    - `rename(item, name) -> LibraryItem`
    - `move(item, category) -> LibraryItem`
    - `remove(item)`
    - `ensure_starters() -> int`, which returns how many were created
- Starters (created once; the marker file is `root/.starters_done`):

  | Name | Category | Look |
  |---|---|---|
  | OPEN | Signs | white text on `#D4537E` |
  | SALE | Signs | white text on `#EF9F27` |
  | WELCOME | Text | white text, transparent background |
  | PostTerra | Logos | white text on `#E24B4A` |
  | Arrow | Signs | white arrow on `#7F77DD` |
  | Stripes | Patterns | diagonal `#378ADD` / white stripes |

  The text ones use `texturing.text_image`; the arrow and stripes are drawn with PIL.

- [ ] **Step 1: Write the failing tests**

```python
def test_added_stickers_are_kept_on_disk(tmp_path):
    lib = StickerLibrary(tmp_path)
    lib.add("PostTerra", red_img(40, 20), "Logos")
    again = StickerLibrary(tmp_path).items()
    assert [(i.name, i.category) for i in again] == [("PostTerra", "Logos")] and again[0].image.shape == (20, 40, 4)

def test_rename_move_remove(tmp_path):
    lib = StickerLibrary(tmp_path); it = lib.add("a", red_img(), "Logos")
    it = lib.rename(it, "b"); it = lib.move(it, "Signs")
    assert [(i.name, i.category) for i in lib.items()] == [("b", "Signs")] and it.path.exists()
    lib.remove(it)
    assert lib.items() == [] and not it.path.exists()

def test_same_name_gets_a_number(tmp_path):
    lib = StickerLibrary(tmp_path); lib.add("logo", red_img(), "Logos"); lib.add("logo", red_img(), "Logos")
    assert sorted(i.name for i in lib.items()) == ["logo", "logo (2)"]

def test_unsafe_names_stay_inside_the_category_folder(tmp_path):
    it = StickerLibrary(tmp_path).add("a/b:c*?", red_img(), "Text")
    assert it.path.parent == tmp_path / "Text"

def test_filter_by_category_and_search(tmp_path):
    lib = StickerLibrary(tmp_path); lib.ensure_starters()
    assert {i.name for i in lib.items("Signs")} == {"OPEN", "SALE", "Arrow"}
    assert [i.name for i in lib.items(query="sa")] == ["SALE"]

def test_starters_are_made_once(tmp_path):
    lib = StickerLibrary(tmp_path)
    assert lib.ensure_starters() == 6 and lib.ensure_starters() == 0
    lib.remove(lib.items("Logos")[0])
    assert StickerLibrary(tmp_path).ensure_starters() == 0 and len(lib.items()) == 5
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `library.py`.** File names: replace any character in `\/:*?"<>|` with `_`. The displayed
  name is the file stem.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "Add a sticker library that is kept between sessions, with starter stickers"`

### Task 9: Library panel (Canva-style) wired into the Stickers step

**Files:**
- Create: `postterra_sketchmapper/ui/library_panel.py`
- Modify: `postterra_sketchmapper/gui.py`: `_sticker_tab`, `add_library_image`, `add_library_images`, `add_text_sticker`,
  `remove_library_item`, `_library_changed`, `_place_sticker`, `dropEvent`
- Test: `tests/test_ui_widgets.py` (add to it)

**Interfaces:**
- Consumes: `StickerLibrary`, `CATEGORIES`, `Segmented`, `HintCard`.
- Produces:
  - `LibraryPanel(QWidget)`: `LibraryPanel(store: StickerLibrary, grid: QListWidget)`
    - `category() -> str | None` (None = All), `query() -> str`
    - `refresh()`, `select(item: LibraryItem)`, `shown() -> list[LibraryItem]`
    - signals: `picked(LibraryItem)`, `uploadClicked()`, `textClicked()`
  - `MainWindow.sticker_store: StickerLibrary`, `library_panel: LibraryPanel`
  - `MainWindow.library` becomes a list of `{"name", "image"}` dicts for the items currently shown, in grid order.
    `_place_sticker` keeps reading `self.library[self.lib_list.currentRow()]`.

- [ ] **Step 1: Write the failing test**

```python
def test_library_panel_filters_and_reports_picks(qapp, tmp_path):
    store = StickerLibrary(tmp_path); store.ensure_starters()
    grid, picked = QtWidgets.QListWidget(), []
    panel = LibraryPanel(store, grid); panel.picked.connect(picked.append)
    assert grid.count() == 6
    panel._search.setText("sa")
    assert [i.name for i in panel.shown()] == ["SALE"] and grid.count() == 1
    panel._search.setText(""); panel._chips.set_index(3)  # Signs
    panel._chips.changed.emit(3)
    assert {i.name for i in panel.shown()} == {"OPEN", "SALE", "Arrow"}
    grid.setCurrentRow(0)
    assert picked and picked[-1].category == "Signs"
```

  Chip order: All, Logos, Text, Signs, Patterns, so index 3 is Signs.
- [ ] **Step 2: Run it and see it fail.**
- [ ] **Step 3: Build the panel and wire it in.**
  - **Layout:** a search `QLineEdit` (`_search`), a `Segmented` of category chips (`_chips`), the grid (`lib_list`
    in icon mode, 3 columns, 72 px icons), "Upload image" and "Add text" buttons, and the hint card underneath.
  - **Right-click menu** on a tile: Rename… (`QInputDialog`), Move to category ▸, Remove from library.
  - **Library on disk.** `MainWindow` creates `StickerLibrary(store.app_data_dir() / "stickers")`, calls
    `ensure_starters()` once, and keeps `self.library` in step with `panel.shown()`.
  - **Adding.** `add_library_image(name, image)` saves to the selected category (Logos when All is selected), or
    Text for `add_text_sticker`. It then selects the new item and keeps the current behaviour: `set_mode("place")`
    and clearing `placed_list`.
  - **Picking.** `picked` calls `set_mode("place")` and updates the hint card to
    "Now click a wall to place <name>. Drag its corners to resize."
  - **Removing.** `remove_library_item` removes the current item from the store.
  - **Optional:** dragging a tile onto the 3D view places it at the drop point, using `_surface_hit` on the mapped
    coordinates. Do it only if it fits in about 30 lines; otherwise skip it.
- [ ] **Step 4: Update the self-test.** `add_library_image` still works and selects the new item. Add a check that
  `win.lib_list.count() >= 6` at start-up, because the starters are there.
- [ ] **Step 5: Run pytest and the self-test, then compare the screenshots with mockup 1** (left side).
- [ ] **Step 6: Commit, then push phase 4.** Commit message:
  `git commit -m "New look, part 4: sticker library with search, categories, upload and text"`

## Phase 5: Views and wall bar

### Task 10: Wall grouping and naming (`postterra_sketchmapper/walls.py`)

**Files:**
- Create: `postterra_sketchmapper/walls.py`
- Test: `tests/test_walls.py`

**Interfaces:**
- Produces:
  - `ROOF = -1`
  - `DIRECTIONS = ("North", "North-east", "East", "South-east", "South", "South-west", "West", "North-west")`
  - `Wall` (dataclass):
    - `index: int`, `name: str`, `direction: int` (0–7, or −1 for the courtyard), `length: float`
    - `segments: list[tuple[np.ndarray, np.ndarray]]` (XY start and end)
    - `normal: np.ndarray` (XY unit, pointing away from the solid; the mean of its segments)
    - `courtyard: bool`
  - `building_walls(polygon: Polygon) -> list[Wall]`
  - `sticker_wall(walls: list[Wall], center, normal, tol: float = 1.0) -> int | None`
  - `wall_counts(walls, stickers_on_building: list) -> dict[int, int]`, with keys being wall index or `ROOF`
- Algorithm:
  1. Orient the polygon with `shapely.geometry.polygon.orient(poly, 1.0)`, so the exterior is CCW and the holes are
     CW.
  2. Start the exterior ring at its lowest, then leftmost, vertex.
  3. The edge outward normal is `(dy, -dx) / len`.
  4. The bearing is `degrees(atan2(nx, ny)) % 360`, and `direction = int((bearing + 22.5) // 45) % 8`.
  5. Merge consecutive exterior edges with the same direction, including the wrap from the last edge to the first.
  6. Name a wall `f"{DIRECTIONS[d]} wall"`, and add ` 1`, ` 2`, … in ring order when a direction occurs more than
     once.
  7. Order the result by direction (0..7), then ring order, and put one combined `"Courtyard"` wall last (all
     interior edges) if there are holes.
  8. Set `index` to the position in that list.
  9. `sticker_wall`:
     - returns `ROOF` when `normal[2] > 0.7`;
     - otherwise returns the wall that has the nearest segment to `center[:2]`, provided that segment is within
       `tol` and its normal has a dot product above 0.7 with the sticker's normalised XY normal;
     - otherwise returns `None`.

- [ ] **Step 1: Write the failing tests**

```python
def test_rectangle_walls_face_the_four_directions():
    ws = building_walls(box(0, 0, 10, 6))
    assert [w.name for w in ws] == ["North wall", "East wall", "South wall", "West wall"]
    assert [round(w.length, 6) for w in ws] == [10, 6, 10, 6]

def test_l_shape_numbers_walls_that_face_the_same_way():
    ws = building_walls(Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]))
    assert sorted(w.name for w in ws) == sorted(["North wall 1", "North wall 2", "East wall 1", "East wall 2",
                                                  "South wall", "West wall"])

def test_courtyard_is_one_wall_at_the_end():
    ws = building_walls(box(0, 0, 20, 20).difference(box(5, 5, 15, 15)))
    assert len(ws) == 5 and ws[-1].name == "Courtyard" and ws[-1].courtyard and round(ws[-1].length) == 40

def test_round_building_merges_into_eight_walls():
    ws = building_walls(Point(0, 0).buffer(10, 8))  # 32 edges
    assert [w.name for w in ws] == [f"{d} wall" for d in DIRECTIONS]

def test_diagonal_square():
    ws = building_walls(affinity.rotate(box(0, 0, 10, 10), 45))
    assert {w.name for w in ws} == {"North-east wall", "South-east wall", "South-west wall", "North-west wall"}

def test_sticker_is_on_the_wall_it_faces():
    ws = building_walls(box(0, 0, 10, 6)); south = [w.index for w in ws if w.name == "South wall"][0]
    assert sticker_wall(ws, (5, 0, 4), (0, -1, 0)) == south
    assert sticker_wall(ws, (5, 3, 8), (0, 0, 1)) == ROOF
    assert sticker_wall(ws, (50, 50, 4), (0, -1, 0)) is None
    assert sticker_wall(ws, (5, 0, 4), (0, 1, 0)) is None  # faces into the building

def test_many_big_buildings_are_fast():
    polys = [Point(i * 30, 0).buffer(10, 12) for i in range(500)]  # 48 edges each
    t = time.perf_counter(); [building_walls(p) for p in polys]
    assert time.perf_counter() - t < 0.5
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `walls.py`.** Use plain numpy over the ring coordinates; don't build a shapely object per
  edge.
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "Name building walls by the direction they face"`

### Task 11: Plan geometry (`postterra_sketchmapper/plan.py`)

**Files:**
- Create: `postterra_sketchmapper/plan.py`
- Test: `tests/test_plan.py`

**Interfaces:**
- Consumes: `building_walls`, `sticker_wall`, `ROOF` (Task 10).
- Produces:
  - `main_color(image: np.ndarray) -> tuple[int, int, int]`: the mean RGB of the pixels with alpha above 128, or
    `(128, 128, 128)` when there are none
  - `scale_bar_length(view_width_m: float) -> float`: the largest value in
    `(0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)` that is no more than a quarter of the width (minimum 0.5)
  - `length_label(m: float) -> str`: `f"{m:.0f} m"` when `m >= 10`, otherwise `f"{m:.1f} m"`
  - `PlanGeometry` (dataclass):
    - `footprints: list[tuple[int, np.ndarray, list[np.ndarray]]]`: (building id, exterior XY, list of hole XY)
    - `marks: list[tuple[int, np.ndarray, np.ndarray, tuple]]`: (sticker index, p0, p1, rgb), a bar along the wall
    - `roof_marks: list[tuple[int, np.ndarray, float, tuple]]`: (sticker index, centre XY, size, rgb)
    - `labels: list[tuple[np.ndarray, str]]`
    - `selected: set[int]`
  - `plan_geometry(buildings, stickers, selected_ids: set[int], selected_wall: tuple[int, int] | None) -> PlanGeometry`.
    `selected_wall` is `(building_id, wall_index)`.
- Marks: project the sticker centre onto its wall's nearest segment, and give the bar a length of
  `min(sticker.width, segment length)`, centred there. A roof sticker gets a square of side `min(width, height)` at
  the centre's XY.
- Labels: for each wall of a selected building, `length_label(wall.length)` at the midpoint of its longest segment,
  offset 1.2 m along its normal. For the selected wall, `f"{wall.name} · {length_label(wall.length)}"`.

- [ ] **Step 1: Write the failing tests**

```python
def test_sticker_mark_sits_on_the_south_edge(scene):           # box(0, 0, 10, 6), sticker at (5, 0, 4), width 2, red
    g = plan_geometry(prj.buildings, prj.stickers, set(), None)
    (_i, p0, p1, rgb), = g.marks
    assert np.allclose(sorted([p0[0], p1[0]]), [4, 6]) and np.allclose([p0[1], p1[1]], [0, 0]) and rgb == (255, 0, 0)

def test_selected_building_gets_wall_lengths_and_the_selected_wall_its_name(scene):
    g = plan_geometry(prj.buildings, prj.stickers, {a.id}, (a.id, south_index))
    texts = [t for _p, t in g.labels]
    assert texts.count("10 m") == 1 and texts.count("6.0 m") == 2 and "South wall · 10 m" in texts

def test_roof_sticker_is_a_square(scene):                      # sticker with normal (0, 0, 1) at (5, 3, 8), w=2, h=1
    assert len(plan_geometry(...).roof_marks) == 1 and plan_geometry(...).roof_marks[0][2] == 1.0

def test_empty_scene_gives_an_empty_plan():
    g = plan_geometry([], [], set(), None)
    assert g.footprints == [] and g.marks == [] and g.labels == []

def test_scale_bar_and_labels():
    assert scale_bar_length(100) == 20 and scale_bar_length(30) == 5 and scale_bar_length(1) == 0.5
    assert length_label(22.04) == "22 m" and length_label(6.04) == "6.0 m"

def test_main_colour_ignores_transparent_pixels():
    img = np.zeros((4, 4, 4), np.uint8); img[:2, :, :] = (255, 0, 0, 255)  # bottom half transparent black
    assert main_color(img) == (255, 0, 0)
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `plan.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "Compute the plan drawing: footprints, sticker marks, wall labels, scale"`

### Task 12: Plan view, view bar and status chip in the GUI

**Files:**
- Modify: `postterra_sketchmapper/gui.py`:
  - `_View` (add `own_props: list`), and a new method `MainWindow._is_plan(view) -> bool`
    (`view is not self.main_view and view.kind == "Top"`)
  - `_sync_view_props`, `_build_view_bar`, `set_view_count`
  - `click_at`, `_hint`
  - `render_outlines`, `render_stickers`, `_after_model_change`
- Create: `postterra_sketchmapper/ui/viewbar.py` (`ViewBar` with `Segmented(["3D", "Plan + 3D", "3 views"])`, Fit, and a Show ▾ menu)

**Interfaces:**
- Consumes: `plan_geometry`, `scale_bar_length`, `view_style`, `building_walls`.
- Produces on `MainWindow`:
  - `render_plan() -> None`: rebuilds the plan actors in every plan view
  - `selected_wall: tuple[int, int] | None`
  - `set_status_chip(text: str) -> None`
  - `view_bar_widget: ViewBar`

**Steps**
- [ ] **Step 1: `_sync_view_props`.**
  - Never remove props listed in `view.own_props`.
  - For plan views, copy only the points actor, and only when it is visible. Model, sticker, outline, highlight,
    dims, ground and grid actors are not copied.
- [ ] **Step 2: `render_plan`.** For each plan view, remove its `own_props`, then add these actors:
  - filled footprints: `plan_fill`, or `accent_soft` for selected buildings, drawn with `triangulate_polygon` at
    `base_z + 0.02`;
  - outlines: `plan_line`, or `accent` with width 3 for selected buildings;
  - sticker bars: width 6, in the sticker colour;
  - roof squares;
  - labels: `vtkBillboardTextActor3D`, or point labels in that renderer, with `label_text` / `label_bg`;
  - a light grid: `plan_grid`, at 1 / 5 / 10 m spacing chosen from the view extent;
  - north arrow and scale bar: `vtkTextActor` / `vtkActor2D` in the view's lower-left and upper-right, recomputed
    from the camera's parallel scale on every `StartEvent` (the hook `_sync_view_props` already uses).

  Call `render_plan` from `render_outlines`, `render_stickers`, `_after_model_change`, `set_theme`,
  `set_view_count` and `_set_view_kind`.
- [ ] **Step 3: The view bar** replaces the single row of per-view combos.
  - `Segmented` index changes map to: 0 → `set_view_count(1)`; 1 → `set_view_count(2)` with the extra view set to
    kind Top and placed on the left (`order = [plan, main]`); 2 → `set_view_count(3)` with views Plan, 3D, Front.
  - The per-view headers (combo, ◀ ▶, Fit) stay, in a thin row under the view bar. In the combos, `"Top"` is shown
    as `"Plan (top)"`; the data value stays `"Top"`.
  - Show ▾ toggles `show_points`, `show_outlines`, `show_ground`, and measurements (`clear_measurements` /
    re-render).
  - Ctrl+1 / 2 / 3 keep the segmented control in sync.
- [ ] **Step 4: Clicking in a plan view** (in `click_at`, when `_renderer_at(x, y)` is a plan view).
  - **Select mode.** Take `_ground_point(x, y)`. A wall segment within `8 * metres_per_pixel` selects that building
    and sets `selected_wall`. Otherwise, a building whose polygon `contains` the point is selected with
    `_select_building(bid, toggle=ctrl)`.
  - **`rect`, `poly`, `tape`, `movebld`, `rotatebld`** keep the current code path.
  - **`pushpull`, `paint`, `place` and `move`** call `_hint("Use the 3D view for this tool")` and return False.
- [ ] **Step 5: Status chip.** `set_status_chip(text)` draws a `vtkTextActor` in the main view's lower-left with a
  background box (`label_bg`, opacity 0.9, frame in the `line` colour, padding 6). From now on `_hint(text)` sets the
  chip instead of the status bar, with "→" replaced by ">". The status bar keeps the other messages. When a sticker is selected the chip shows
  `"<name> on the <wall name lower-case> · <w> × <h> m · drag corners to resize"`; for a selected building,
  `"<name> · <area> m² · <height> m high · <n> walls"`.
- [ ] **Step 6: Add self-test checks.**
  - `win.view_bar_widget` index 1 → `len(win.order) == 2` and `win._is_plan(win.order[0])`.
  - After selecting building 1 in the plan by a click at its centroid (use `_world_to_display` with the plan
    renderer), `win._selected_building_ids() == [id]`.
  - The plan view's own props are not empty.
  - After `set_theme("dark")` with the plan shown, the plan renderer background is the dark `bg`.
  - Opening the LAS file afterwards redraws the plan without errors.
- [ ] **Step 7: Run pytest and the self-test, then compare the screenshots with mockup 1** (centre).
- [ ] **Step 8: Commit.** `git commit -m "Plan view drawn like a plan, view bar, status chip"`

### Task 13: Wall bar

**Files:**
- Create: `postterra_sketchmapper/ui/wallbar.py`
- Modify: `postterra_sketchmapper/gui.py`: the central layout (under the views), `_building_selection_changed`,
  `_placed_changed`, `sticker_box` "where" text, `building_box` walls count
- Test: `tests/test_ui_widgets.py` (add to it)

**Interfaces:**
- Consumes: `building_walls`, `sticker_wall`, `wall_counts`, `ROOF`, `elide`.
- Produces:
  - `WallBar(QWidget)`: object name `WallBar`
    - `show_building(name: str, walls: list[Wall], counts: dict[int, int], selected: int | None)`
    - `show_tip(text: str)`
    - signal `wallClicked(int)`, where `ROOF` means the roof
    - placed in a horizontal `QScrollArea`
  - `MainWindow.wall_bar: WallBar`
  - `MainWindow.focus_wall(bid: int, index: int) -> None`

- [ ] **Step 1: Write the failing test**

```python
def test_wall_bar_lists_walls_with_sticker_counts_and_the_roof(qapp):
    ws = building_walls(box(0, 0, 10, 6)); bar, got = WallBar(), []
    bar.wallClicked.connect(got.append)
    bar.show_building("A very long building name from Cloud Mapper", ws, {2: 1}, selected=2)
    texts = [b.text() for b in bar.chips()]
    assert texts == ["North wall", "East wall", "South wall · 1 sticker", "West wall", "Roof"]
    bar.chips()[-1].click()
    assert got == [ROOF]
```

- [ ] **Step 2: Run it and see it fail.**
- [ ] **Step 3: Implement `WallBar` and wire it in.**
  - **What it shows.**
    - It shows the building of the single selected building, or of the selected sticker (`sticker.building_id`).
    - When no building is selected, it shows the tip "Select a building to see its walls."
    - It is hidden when `project.buildings` is empty.
    - The label is `elide(name, 24)` + ":".
  - **Clicking a chip** calls `focus_wall`:
    - **Camera:** the focal point is the wall's longest segment midpoint at mid-height. The position is the focal
      point + normal × `max(wall.length, height) * 1.6` + z `0.25 * height`, with view up (0, 0, 1), in the main
      view only.
    - **Highlight:** a `"wallflash"` line actor along the wall's segments at `base_z` and `roof_z`, in the accent
      colour at width 6, removed after 700 ms by a single-shot `QTimer`.
    - **State:** set `selected_wall`, then call `render_plan()`.
    - **Roof:** the camera looks straight down at the building.
  - **Using wall names elsewhere.** The "where" text in `sticker_box` becomes
    `"<building> · <wall name lower-case>"`. `building_box` shows the number of walls as `len(walls)`.
- [ ] **Step 4: Add self-test checks.**
  - Clicking the "South wall" chip of a selected building changes the camera position, and `win.selected_wall[1]` is
    that wall.
  - After opening the demo `.obj` (a mesh with no buildings), `not win.wall_bar.isVisibleTo(win)`.
- [ ] **Step 5: Run pytest and the self-test, then compare the screenshots with mockup 1** (bottom).
- [ ] **Step 6: Commit, then push phase 5.** Commit message:
  `git commit -m "New look, part 5: Plan + 3D views and the wall bar"`

## Phase 6: Present mode

### Task 14: Project title and plain model objects

**Files:**
- Modify: `postterra_sketchmapper/project.py`: `Project.__init__`, `save`, `open`, `model_objects`, `_building_mesh_objects`
- Test: `tests/test_project.py` (add to it)

**Interfaces:**
- Produces:
  - `Project.title: str` (default `""`)
  - `Project.display_title -> str`: `title`, otherwise `Path(source).stem`, otherwise `"Untitled design"`
  - `Project.model_objects(hidden=None, plain: bool = False)`: with `plain`, buildings get their plain wall and roof
    colours instead of surface textures; an imported mesh keeps its own textures
- `save` writes the key `"title"`; `open` reads `doc.get("title", "")`.

- [ ] **Step 1: Write the failing tests**

```python
def test_title_is_saved_and_old_files_still_open(tmp_path, scene):
    prj.title = "St Peter Church"; prj.save(tmp_path / "a.vynl")
    assert Project.open(tmp_path / "a.vynl").title == "St Peter Church"
    prj.title = ""; prj.save(tmp_path / "b.vynl")  # also: rewrite project.json without the key → title ""

def test_display_title_falls_back_to_the_file_name():
    p = Project(); assert p.display_title == "Untitled design"
    p.source = "C:/data/St Peter outline.bin"; assert p.display_title == "St Peter outline"

def test_plain_objects_drop_surface_textures(scene):
    prj.set_surface_texture("walls", img(), 2.0)
    assert any(o.image is not None for o in prj.model_objects())
    assert all(o.image is None for o in prj.model_objects(plain=True))

def test_plain_leaves_an_imported_mesh_alone():  # demo_buildings.obj loaded with set_data, no buildings
    assert [o.image is None for o in prj.model_objects(plain=True)] == [o.image is None for o in prj.model_objects()]
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement the changes in `project.py`.**
- [ ] **Step 4: Run them and see them pass.** Also run the whole suite.
- [ ] **Step 5: Commit.** `git commit -m "Project title for Present mode; plain model objects for Before"`

### Task 15: Present mode

**Files:**
- Create: `postterra_sketchmapper/ui/present.py`
- Modify: `postterra_sketchmapper/gui.py`: `render_model` (honours `self._before`), `render_stickers` (skipped while
  `self._before`), the `keyPressEvent` / shortcuts, the `TopBar.presentToggled` wiring, `open_data`, `open_project`,
  `new_scene` (leave Present first)

**Interfaces:**
- Consumes: `TopBar.set_present`, `Project.display_title`, `Project.model_objects(plain=...)`, `view_style().sky_*`.
- Produces:
  - `PresentOverlay(QWidget)` with:
    - `title_card` (`QLabel` title + date; double-click → `QLineEdit` editing; signal `titleEdited(str)`)
    - `bar` with buttons `turn_btn` (checkable), `before_after: Segmented(["Before", "After"])`, `sun_slider`
      (same range as `sun_time`), `save_btn`, `full_btn`
  - On `MainWindow`:
    - `enter_present()`, `leave_present()`, `is_presenting: bool`
    - `set_before(on: bool)`, `_before: bool`
    - `_present_state: dict`, which saves panel visibility, `order` kinds, camera, `sun_on`, `sun_time` and
      fullscreen

**Steps**
- [ ] **Step 1: Find out where the overlay can go.** Create a child `QWidget` of the plotter's interactor's parent,
  `raise_()` it over the interactor, and check with `win.grab()` that it is visible on Windows.
  - If it is visible, use floating overlays, as in the mockup.
  - If the native GL window hides it, put the title card and the bar in a header and footer strip above and below
    the 3D view, with the same colours.

  Record which one was used in the commit message.
- [ ] **Step 2: `enter_present()`.**
  - Save the state.
  - Hide the rail, both docks, the view bar, the per-view headers, the wall bar and the step bar.
  - Call `set_view_count(1)`.
  - Set a sky gradient background (`sky_bottom` → `sky_top`).
  - Set `click_mode = "present"`; `click_at` returns False for it, so orbit and zoom still work.
  - Show the overlay with `project.display_title` and today's date in the format `"Vinyl design · 3 December 2026"`.
  - Call `top_bar.set_present(True)`.
- [ ] **Step 3: `leave_present()`** restores everything from `_present_state`, including the split views and their
  kinds, the camera, the sun, the previous tool, and full-screen off.
- [ ] **Step 4: The controls.**
  - **Turn around:** a `QTimer` at 30 ms calls `camera.Azimuth(0.4)` and renders.
  - **Before | After:** calls `set_before`, which re-renders the model with `plain=True` and hides the sticker
    actors.
  - **Sun slider:** sets `sun_time` and turns `sun_on` on.
  - **Save picture:** `_save_path(...)` → `plotter.screenshot(path)`. A floating Qt overlay is not part of the VTK
    image, so nothing needs hiding.
  - **Full screen:** `showFullScreen()` / `showNormal()`.
  - **Keys:** F5 toggles Present. Esc leaves full screen first, then Present.
  - **Title edits:** `titleEdited` sets `project.title`.
- [ ] **Step 5: Leave Present before loading.** `open_data`, `open_project` and `new_scene` call `leave_present()`
  first when `is_presenting`.
- [ ] **Step 6: Add self-test checks.**
  - `win.enter_present()`: the docks are hidden and `len(win.order) == 1`.
  - `set_before(True)`: no sticker actors are visible.
  - `win.leave_present()`: the docks are visible, the earlier `len(order)` is back, and the stickers are visible.
  - Enter Present, then open the outline BIN: `not win.is_presenting`.
- [ ] **Step 7: Run pytest and the self-test, then compare the screenshots with mockup 4.**
- [ ] **Step 8: Commit, then push phase 6.** Commit message:
  `git commit -m "New look, part 6: Present mode for showing designs to customers"`

## Phase 7: Sticker handles in 3D

### Task 16: Handle geometry (`postterra_sketchmapper/handles.py`)

**Files:**
- Create: `postterra_sketchmapper/handles.py`
- Test: `tests/test_handles.py`

**Interfaces:**
- Consumes: `texturing.decal_frame(normal, rotation_deg) -> (right, up, normal)`.
- Produces:
  - `sticker_handles(center, normal, width, height, rotation) -> tuple[np.ndarray, np.ndarray]`: returns the 4×3
    corners (in the order bottom-left, bottom-right, top-right, top-left) and the 3-vector of the rotate handle at
    `center + up * (height / 2 + max(0.3, 0.25 * height))`
  - `resize_from_point(center, normal, rotation, point, aspect: float | None) -> tuple[float, float]`:
    `width = 2|d·right|` and `height = 2|d·up|`, each at least 0.05. With `aspect` (height / width), the dimension
    the point moved along more decides the other one.
  - `rotation_from_point(center, normal, point) -> float`: the rotation, in degrees within (−180, 180], whose up
    axis points from the centre towards the point

- [ ] **Step 1: Write the failing tests**

```python
def test_corners_of_an_upright_sticker_on_a_south_wall():
    corners, rot = sticker_handles((0, 0, 0), (0, -1, 0), 4, 2, 0)
    assert np.allclose(sorted(set(np.round(corners[:, 0], 6))), [-2, 2]) and np.allclose(corners[:, 1], 0)
    assert np.allclose(sorted(set(np.round(corners[:, 2], 6))), [-1, 1]) and np.allclose(rot, (0, 0, 1.5))

def test_resize_from_a_dragged_corner():
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (3, 0, 0.5), None), (6, 1))
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (3, 0, 0.5), 0.5), (6, 3))
    assert np.allclose(resize_from_point((0, 0, 0), (0, -1, 0), 0, (0, 0, 0), None), (0.05, 0.05))

@pytest.mark.parametrize("r", [-90, 0, 30, 135])
def test_rotation_follows_the_handle(r):
    up = decal_frame((0, -1, 0), r)[1]
    assert rotation_from_point((0, 0, 0), (0, -1, 0), up * 2) == pytest.approx(r, abs=1e-6)
```

- [ ] **Step 2: Run them and see them fail.**
- [ ] **Step 3: Implement `handles.py`.**
- [ ] **Step 4: Run them and see them pass.**
- [ ] **Step 5: Commit.** `git commit -m "Sticker handle geometry: corners, resize and rotate from a point"`

### Task 17: Handles in the 3D view

**Files:**
- Modify: `postterra_sketchmapper/gui.py`:
  - `_placed_changed`, `_render_sticker` (redraw the handles of the current sticker)
  - `_on_left_press`, `_on_mouse_move`, `_on_left_release`, `_end_drag`
  - `set_theme`

**Interfaces:**
- Consumes: Task 16 functions, `_world_to_display`, `_display_ray`, `ray_plane` maths (sticker plane through
  `st.center` with `st.normal`), `project.checkpoint()`, and `project.update_sticker(st, checkpoint=False, ...)`.
- Produces:
  - `MainWindow.render_handles() -> None`
  - `MainWindow._handle_at(x, y) -> int | None`: 0–3 are the corners, 4 is rotate, and None means no handle within
    8 px. It uses display-space distance, not VTK picking.

**Steps**
- [ ] **Step 1: `render_handles`.** When `click_mode == "select"` and a sticker is current, draw (main view only;
  plan views don't copy these, so add them to the skip list in `_sync_view_props`):
  - the sticker outline as a line actor in the accent colour;
  - the 4 corners and the rotate handle as a points actor (`render_points_as_spheres`, `point_size=11`, white with
    an accent edge) plus a stem line.

  Otherwise remove them.
- [ ] **Step 2: Dragging.**
  - **Press:** in `_on_left_press`, before the sticker and model picking, a handle hit starts
    `self._drag = {"kind": "handle", "st": st, "handle": i}` and calls `project.checkpoint()` once. This also stops
    the camera from orbiting, using the same mechanism as the sticker drag.
  - **Move:** `_drag_update` for kind `"handle"` intersects the mouse ray with the sticker plane, then calls
    `resize_from_point` (with `aspect` when `s_lock` is on) or `rotation_from_point`. It applies the result with
    `project.update_sticker(st, checkpoint=False, width=…, height=…, rotation=…)`, updates `s_w` / `s_h` / `s_rot` /
    `s_rot_slider` with `blockSignals`, and calls `_render_sticker(st)` and `render_handles()`.
  - **Middle of the sticker:** pressing there in Select mode starts the existing sticker drag
    (`_begin_sticker_drag`).
- [ ] **Step 3: Add self-test checks.**
  - Select the placed sticker and drag its top-right corner outwards by 30 px (use `_world_to_display` of corner 2):
    `st.width` grows, and one `win.undo()` brings it back.
  - Drag the rotate handle 90° around: `abs(st.rotation)` is about 90 ± 10.
- [ ] **Step 4: Run pytest and the self-test** (twice if the modelling part is flaky), then compare the screenshots
  with mockup 1 (the handles).
- [ ] **Step 5: Commit, then push phase 7.** Commit message:
  `git commit -m "New look, part 7: drag sticker corners to resize and the top handle to rotate"`

### Task 18: README and quick guide

**Files:**
- Modify: `README.md` (Workflow table → the 4 steps; Modelling toolbar → tool rail; Scene tree and split view section
  → right panel, Plan + 3D, wall bar; new sections for themes, the sticker library and Present mode)
- Modify: `postterra_sketchmapper/gui.py` `show_guide` text

**Steps**
- [ ] **Step 1: Rewrite the affected README sections and the quick guide** for the new layout. Keep every shortcut
  listed, and update the test count.
- [ ] **Step 2: Run `python -m pytest -p no:anyio`.** Expected: all pass. Put the printed count into the README.
- [ ] **Step 3: Commit, then push.** Commit message:
  `git commit -m "README and quick guide for the new look"`
