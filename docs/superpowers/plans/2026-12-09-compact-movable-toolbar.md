# Compact, Movable Tool Bar and "Find a tool" Box: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the tool rails smaller and tighter, let the tool bar be dragged to any edge or floated, and put a "Find a tool…" box on the top bar.

**Architecture:**
- **`ToolRail`** gets smaller sizes and learns to lie down: one row, or two when space runs short.
- **A `RailBar(QToolBar)` subclass** carries it. It is movable and floatable, draws a grip, and offers a right-click place menu. The main window places it, remembers its edge in `store`, and keeps it on its own row under the top bar.
- **A new `ui/toolfinder.py`** collects every tool and menu command, ranks them against typed words, and shows the matches in a popup that never takes the keyboard. The `TopBar` hosts it just left of the panel buttons.

**Tech Stack:** Python 3.13, PySide6 widgets, pytest with the offscreen Qt platform (`tests/conftest.py`).

**Spec:** `docs/superpowers/specs/2026-12-09-compact-movable-toolbar-design.md`

## Global Constraints

- **Icons-only sizes:** small 14, normal (default) 16, large 24. The button box is the icon + 12 wide and the icon + 10 tall. Grid spacing 1, margins 3 (sides) and 5 (ends).
- **Corners:** the rail's glass radius is 12 px, the buttons' 7 px.
- **Tool names under icons** (`set_labels(True)`) keep today's sizes: named icons small 18, normal 22, large 28, and button width 42 + the icon.
- **Copy, verbatim:**
  - The box placeholder: `Find a tool…`.
  - The places: `Left`, `Top`, `Right`, `Bottom`.
  - The where labels come from the ☰ section names (`File`, `Edit`, `Tools`, `View`…), plus `Tool` and `Panel` for the extras.
- **Ctrl+K and Shift+S** focus the find box. The ☰ panel keeps its own search.
- **The store key** is `layout/rail_place`, holding one of `left`, `top`, `right`, `bottom`. Keep it out of `store.ui_layout()`: `tests/test_ui_store.py` pins that dict's keys.
- **Line endings:** `gui.py`, `ui/toolrail.py`, `ui/topbar.py`, `ui/store.py`, `ui/theme.py` and `ui/menupanel.py` are CRLF, so edits keep CRLF. New files are LF.
- **Files not to touch:** `solid.py`, `project.py`, `wallcut.py`, `ui/cuttools.py`.
- **No hand commits:** the project's auto-sync commits every few minutes. A task's "commit" step is checking `git status` to confirm the files are tracked.
- **GUI pictures** come only from the hidden desktop (scratch `hidden_desktop.py`); never open a visible window.
- **Test command:** `python -m pytest <files> -q -p no:cacheprovider`, run in `C:\Users\User\Documents\PostTerra SketchMapper`.

## Review Focus

1. **A 1366 px wide window with the bar on top:** every tool button is visible (two rows if needed) and the top bar is not squeezed. Pinned by `test_a_1366_window_shows_every_tool_on_top` (Task 4).
2. **Typing in the find box:** a letter that is also a tool shortcut (R, L, Space) must type, not switch tools. Pinned by `test_typing_in_the_find_box_never_fires_tool_keys` (Task 6).
3. **No matches:** an empty or unmatched search shows one greyed "Nothing called “…”" row, and Enter does nothing. Pinned by `test_no_match_shows_a_greyed_row_and_enter_does_nothing` (Task 5).
4. **Leaving Present** puts a top bar back on top, lying down. Pinned by `test_present_and_back_keeps_the_bar_on_top` (Task 4).
5. **Tool names under the icons while the bar lies down** must still fit (two rows), with no button cut off. Pinned by `test_words_under_icons_still_fit_lying_down` (Task 2).

---

### Task 1: Compact sizes

**Files:**
- Modify: `postterra_sketchmapper/ui/toolrail.py` (`ICON_SIZES`, `__init__` margins and spacing, `_style_button`)
- Modify: `postterra_sketchmapper/ui/theme.py:361-362` (radius 18 to 12 on `#ToolRail`, 10 to 7 on its buttons)
- Test: `tests/test_ui_toolrail_compact.py` (new). Use the `rail` fixture pattern from `tests/test_ui_toolrail_small_screens.py`: 19 tools in three groups plus a Sun.

**Interfaces:**
- Produces: `ICON_SIZES = {"small": (14, 18), "normal": (16, 22), "large": (24, 28)}`, as `(icons only, with names)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_normal_icons_are_16_in_a_28_by_26_button(rail):
    r, _ = rail
    b = r.buttons()[0]
    assert b.iconSize() == QtCore.QSize(16, 16) and b.size() == QtCore.QSize(28, 26)

def test_small_is_14_and_large_stays_24(rail):
    r, _ = rail
    r.set_icon_size("small"); assert r.buttons()[0].iconSize().width() == 14 and r.buttons()[0].width() == 26
    r.set_icon_size("large"); assert r.buttons()[0].iconSize().width() == 24 and r.buttons()[0].height() == 34

def test_the_rail_is_narrow_with_normal_icons(rail):
    r, _ = rail
    _settle()
    assert r._sizes[1].width() <= 36  # was 48

def test_rail_corners_are_tighter():
    css = th._QSS.template
    assert "#ToolRail { background: $glass; border: 1px solid $glass_edge; border-radius: 12px; }" in css
    assert "border-radius: 7px" in css.split("#ToolRail QToolButton {")[1].split("}")[0]
```

- [ ] **Step 2: Run them and watch them fail**

Run: `python -m pytest tests/test_ui_toolrail_compact.py -q -p no:cacheprovider`
Expected: 4 failed (the icon is 20 and the button 40 × 34, the width is 48, the radius is 18).

- [ ] **Step 3: Implement the new sizes and radii**

Change `ICON_SIZES`, set the grid margins to `(3, 5, 3, 5)` and the spacing to `1`, and make the icons-only branch of `_style_button` call `b.setFixedSize(alone + 12, alone + 10)`. Set the radii in theme.py.

- [ ] **Step 4: Run these tests and the existing rail tests**

Run: `python -m pytest tests/test_ui_toolrail_compact.py tests/test_ui_toolrail_small_screens.py tests/test_ui_widgets.py tests/test_ui_motion.py -q -p no:cacheprovider`
Expected: all pass. If `test_ui_widgets.py` pins the old pixel sizes, update those numbers to the new spec values and say so in the ledger.

- [ ] **Step 5: Confirm the files are tracked:** `git status --short postterra_sketchmapper/ui tests`

### Task 2: The rail lies down

**Files:**
- Modify: `postterra_sketchmapper/ui/toolrail.py` (`_flow`, `_measure`, `_fit`, `minimumSizeHint`; the lines)
- Test: `tests/test_ui_toolrail_compact.py`

**Interfaces:**
- Produces:
  - `ToolRail.set_orientation(o: Qt.Orientation) -> None`
  - `ToolRail.orientation() -> Qt.Orientation`, defaulting to `Qt.Vertical`
  - `ToolRail.lanes() -> int`: 1 or 2, the columns standing or the rows lying
  - `columns()` stays as an alias of `lanes()` for the existing callers.
- **Lying-down layout:** each group goes left to right with a 1 px wide vertical line between groups, a stretch column, and then the bottom buttons (Sun) at the far end. `_sizes[1]` and `_sizes[2]` mean one or two lanes in the current orientation. `_fit` compares width when lying and height when standing. `minimumSizeHint` lying is `(_sizes[2].width(), _sizes[lanes].height())`.

- [ ] **Step 1: Write the failing tests** (the host is `resize(1600, 300)` for lying)

```python
def test_lying_down_puts_every_button_in_one_row(rail):
    r, _ = rail
    r.set_orientation(Qt.Horizontal); r.resize(r._sizes[1].width() + 10, r._sizes[1].height()); _settle()
    tools = r.buttons()[:-1]
    assert r.lanes() == 1 and len({b.y() for b in tools}) == 1
    assert [b.x() for b in tools] == sorted(b.x() for b in tools)
    assert r.buttons()[-1].x() > tools[-1].x()  # the Sun at the far end

def test_the_lines_stand_up_when_the_rail_lies_down(rail):
    r, _ = rail
    r.set_orientation(Qt.Horizontal); _settle()
    assert all(l.width() == 1 and l.height() > 10 for l in r._lines)

def test_a_narrow_space_gets_two_rows(rail):
    r, _ = rail
    r.set_orientation(Qt.Horizontal); _settle()
    r.resize(r._sizes[1].width() - 60, r._sizes[2].height()); _settle()
    assert r.lanes() == 2 and max(b.geometry().right() for b in r.buttons()) <= r.width()

def test_standing_up_again_gives_one_column(rail):
    r, _ = rail
    r.set_orientation(Qt.Horizontal); _settle(); r.set_orientation(Qt.Vertical)
    r.resize(r._sizes[1].width(), r._sizes[1].height() + 20); _settle()
    assert r.orientation() == Qt.Vertical and len({b.x() for b in r.buttons()[:-1]}) == 1

def test_the_pill_follows_the_tool_lying_down(rail):
    r, tools = rail
    tools[9].setChecked(True); r.set_orientation(Qt.Horizontal); _settle(); r.pill.snap()
    assert r.pill.widget.geometry() == r.buttons()[9].geometry()

def test_words_under_icons_still_fit_lying_down(rail):
    r, _ = rail
    r.set_labels(True); r.set_orientation(Qt.Horizontal); _settle()
    r.resize(1000, r._sizes[2].height()); _settle()
    assert max(b.geometry().right() for b in r.buttons()) <= r.width()
```

- [ ] **Step 2: Run them and watch them fail.** Expected: `AttributeError: 'ToolRail' object has no attribute 'set_orientation'`.
- [ ] **Step 3: Implement the orientation in `_flow` and `_measure`.** Keep the "never delete a layout" rule from `_flow`'s docstring: widgets move within the one grid.
- [ ] **Step 4: Run Task 1's test command.** Expected: all pass.
- [ ] **Step 5: Confirm the files are tracked.**

### Task 3: `RailBar` and the stored place

**Files:**
- Modify: `postterra_sketchmapper/ui/toolrail.py` (new `RailBar` class)
- Modify: `postterra_sketchmapper/ui/store.py` (new `rail_place` and `set_rail_place`)
- Modify: `postterra_sketchmapper/ui/theme.py:273-274` (the `RailHolder` padding by `place` property; `::handle` sized 10 px)
- Test: `tests/test_ui_toolrail_compact.py`, `tests/test_ui_store.py`

**Interfaces:**
- Produces:
  - **`class RailBar(QtWidgets.QToolBar)`:**
    - Constructor `RailBar(title: str, rail: ToolRail, parent=None)`.
    - Object name `"RailHolder"`. Movable, floatable, `allowedAreas = Qt.AllToolBarAreas`, toggle view action hidden.
    - `orientationChanged` sets `rail.set_orientation`.
    - `placeWanted = Signal(str)`.
    - `place_menu() -> QMenu`: four actions "Left", "Top", "Right", "Bottom", each emitting `placeWanted` with the lower-case word. `contextMenuEvent` pops it.
    - `grip_rect() -> QRect`: the style's `SE_ToolBarHandle` rect.
    - `paintEvent` draws six dots (2 × 3, 2 px, the palette's muted colour, set by `retint_grip(color: str)`) centred in `grip_rect()`.
    - `set_place(place: str)` sets the `place` property and re-polishes, for the padding.
  - **`store.rail_place() -> str | None`:** `None` until set; anything not in the four places reads as `None`.
  - **`store.set_rail_place(place: str) -> None`:** ignores unknown words.

- [ ] **Step 1: Write the failing tests**

```python
def test_rail_bar_moves_floats_and_docks_anywhere(rail):
    r, _ = rail
    bar = RailBar("Tools", r)
    assert bar.isMovable() and bar.isFloatable() and bar.allowedAreas() == Qt.AllToolBarAreas

def test_rail_bar_lays_its_rail_down_with_it(rail):
    r, _ = rail
    bar = RailBar("Tools", r)
    bar.orientationChanged.emit(Qt.Horizontal)
    assert r.orientation() == Qt.Horizontal

def test_the_place_menu_offers_four_edges(rail):
    r, _ = rail
    bar, got = RailBar("Tools", r), []
    bar.placeWanted.connect(got.append)
    menu = bar.place_menu()
    assert [a.text() for a in menu.actions()] == ["Left", "Top", "Right", "Bottom"]
    menu.actions()[1].trigger()
    assert got == ["top"]

def test_the_grip_is_drawn_outside_the_rail(rail):
    r, _ = rail
    win = QtWidgets.QMainWindow(); bar = RailBar("Tools", r); win.addToolBar(Qt.LeftToolBarArea, bar)
    win.resize(400, 900); win.show(); _settle()
    g = bar.grip_rect()
    assert not g.isEmpty() and not g.intersects(r.geometry())
    img = bar.grab().toImage()
    assert any(img.pixelColor(x, y).alpha() > 0 for x in range(g.left(), g.right()) for y in range(g.top(), g.bottom()))
    win.close()
```

In `tests/test_ui_store.py`:

```python
def test_the_rail_place_is_kept():
    assert store.rail_place() is None
    store.set_rail_place("top"); assert store.rail_place() == "top"
    store.set_rail_place("sideways"); assert store.rail_place() == "top"
```

- [ ] **Step 2: Run them and watch them fail.** Expected: `ImportError: cannot import name 'RailBar'`, and `AttributeError` for `rail_place`.
- [ ] **Step 3: Implement `RailBar`, the store functions and the QSS.** The QSS by place: left `6px 0 6px 6px`; right `6px 6px 6px 0`; top `4px 6px 0 6px`; bottom `0 6px 4px 6px`. Also add `QToolBar#RailHolder::handle { width: 10px; height: 10px; }` so the style leaves the drawing to `paintEvent`.
- [ ] **Step 4: Run** `python -m pytest tests/test_ui_toolrail_compact.py tests/test_ui_store.py -q -p no:cacheprovider`. Expected: all pass.
- [ ] **Step 5: Confirm the files are tracked.**

### Task 4: The window places the bar

**Files:**
- Modify: `postterra_sketchmapper/gui.py`:
  - `_build_toolbar` around line 1769: `RailBar` replaces the plain `QToolBar`.
  - `apply_ui_layout` around lines 1065-1094: mirror.
  - `__init__` after `apply_ui_layout(store.ui_layout())` at line 566: the start place.
  - `_build_menu`, View: a "Tool bar" submenu.
  - `apply_ui_theme` around line 971: `rail_bar.retint_grip(pal["muted"])`.
- Test: `tests/test_ui_rail_place.py` (new; the `win` fixture as in `tests/test_open_dropped.py:65-76`)

**Interfaces:**
- Consumes: `RailBar`, `placeWanted`, `set_place`, `retint_grip`, `ToolRail.orientation`, `store.rail_place` and `set_rail_place` (Task 3).
- Produces:
  - **`MainWindow.place_rail(place: str) -> None`:**
    - Moves `rail_bar` to that edge and calls `rail_bar.set_place(place)` and `store.set_rail_place(place)`.
    - For `"top"`: `removeToolBar`, then `addToolBarBreak(Qt.TopToolBarArea)`, then `addToolBar(Qt.TopToolBarArea, rail_bar)`, so it gets its own row under `top_bar_holder`.
    - Always `rail_bar.show()`, then `_queue_place_panels()` and `festive.relayout(self)`.
  - **`MainWindow._rail_moved() -> None`:**
    - Connected through `QTimer.singleShot(0, …)` from `rail_bar.topLevelChanged` and `orientationChanged`.
    - When `toolBarArea(rail_bar)` is an edge, it stores that edge and sets the property.
    - On top, if `not toolBarBreak(rail_bar)` or the bar sits above `top_bar_holder`, it calls `place_rail("top")`.
    - When floating it stores nothing.
  - **The View menu** gets a submenu "Tool bar" with "Tool bar on the left / top / right / bottom", each calling `place_rail`. `placeWanted` also connects to `place_rail`.
  - **Mirror** flips the rail only when it sits on the left or right edge, and stores the flipped place if one was stored. The tray bar flips as today.

- [ ] **Step 1: Write the failing tests**

```python
def test_place_rail_top_lies_down_on_its_own_row(win):
    win.show(); _settle(); win.place_rail("top"); _settle()
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea and win.toolBarBreak(win.rail_bar)
    assert win.rail.orientation() == Qt.Horizontal and store.rail_place() == "top"
    assert win.rail_bar.geometry().top() >= win.top_bar_holder.geometry().bottom()

def test_a_bar_dropped_beside_the_top_bar_gets_its_own_row(win):
    win.show(); _settle()
    win.addToolBar(Qt.TopToolBarArea, win.rail_bar)  # what a drop beside the top bar does
    win._rail_moved(); _settle()
    assert win.toolBarBreak(win.rail_bar) and store.rail_place() == "top"

def test_the_place_is_kept_for_the_next_start(win, qapp):
    win.place_rail("bottom")
    from postterra_sketchmapper import gui
    w2 = gui.MainWindow()
    try:
        assert w2.toolBarArea(w2.rail_bar) == Qt.BottomToolBarArea
    finally:
        w2._may_close = lambda: True; w2.close()

def test_mirror_moves_a_side_bar_but_not_a_top_one(win):
    win.place_rail("left"); win.apply_ui_layout({"mirror": True})
    assert win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea and store.rail_place() == "right"
    win.place_rail("top"); win.apply_ui_layout({"mirror": False})
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea

def test_the_view_menu_and_right_click_move_the_bar(win):
    act = next(a for a in _all_actions(win.main_menu) if a.text() == "Tool bar on the top")
    act.trigger(); assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea
    win.rail_bar.placeWanted.emit("right"); assert win.toolBarArea(win.rail_bar) == Qt.RightToolBarArea

def test_a_1366_window_shows_every_tool_on_top(win):
    win.resize(1366, 740); win.show(); win.place_rail("top"); _settle()
    right = win.rail.mapTo(win, QtCore.QPoint(win.rail.width(), 0)).x()
    assert right <= win.width() and all(b.isVisible() for b in win.rail.buttons())
    assert win.top_bar.height() == 54

def test_present_and_back_keeps_the_bar_on_top(win):
    win.show(); win.place_rail("top"); _settle()
    win.enter_present(); win.leave_present(); _settle()
    assert win.toolBarArea(win.rail_bar) == Qt.TopToolBarArea and win.rail.orientation() == Qt.Horizontal
```

Here `_all_actions` walks a menu's submenus, and `_settle` calls `processEvents` five times.

- [ ] **Step 2: Run** `python -m pytest tests/test_ui_rail_place.py -q -p no:cacheprovider`. Expected: failures on `place_rail` missing.
- [ ] **Step 3: Implement as in Interfaces.** The selftest at `gui.py:5581-5591` (mirror moves the rail Right and back) must still hold.
- [ ] **Step 4: Run** the new tests plus `tests/test_ui_theme_studio.py tests/test_ui_festive.py tests/test_ui_widgets.py`. Expected: all pass.
- [ ] **Step 5: Confirm the files are tracked.**

### Task 5: `toolfinder`: collect, rank, box

**Files:**
- Create: `postterra_sketchmapper/ui/toolfinder.py`
- Test: `tests/test_ui_toolfinder.py` (new)

**Interfaces:**
- Consumes: `menupanel.read_menu(menu) -> list[Section]` and `menupanel.plain(text)`.
- Produces:
  - **`@dataclass Entry`:** `action: QAction`, `name: str`, `where: str`, `tip: str`.
  - **`collect(menu: QMenu, extras: list[tuple[QAction, str]]) -> list[Entry]`:**
    - Takes the menu items first. Their where is the section name, or `"Section › group"` when the item sits in a submenu.
    - Then the extras, with the where given.
    - Each action appears once (the first wins), and an action with empty text is skipped.
    - The tip is the action's `toolTip()` when that differs from its text, else `""`.
  - **`rank(entries: list[Entry], query: str) -> list[Entry]`:**
    - The words are `plain(query).lower().split()`. Every word must appear in `(name + " " + tip).lower()`.
    - **Order:** first a name that starts with the query; then entries with all words in the name; then entries with any word only in the tip. Ties keep the input order.
    - An empty query returns `[]`.
  - **`FindBox(QtWidgets.QLineEdit)`:**
    - Placeholder `Find a tool…`, a leading search icon (`th.icon("search", …)`), a clear button, minimum width 140, maximum 220.
    - `set_source(fn: Callable[[], list[Entry]])`.
    - `set_leave_to(w: QWidget)`: who gets the keys after a run or Esc.
    - `set_theme(name: str)`: styles the box and the popup from `th.palette(name)`.
    - `entries() -> list[Entry]`: what the source gives now.
    - `results() -> list[Entry]`: what the popup shows, at most `MAX_ROWS = 8`.
    - `current_row() -> int`.
    - `ran = Signal(QAction)`.
    - `popup`: a `QFrame` with flags `Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus`, `WA_ShowWithoutActivating`, holding a `QListWidget` whose focus policy is `NoFocus`.
    - Each row shows the icon, `name`, the where in muted text and the shortcut (`action.shortcut().toString(QKeySequence.NativeText)`).
    - Disabled actions are shown greyed, without the `ItemIsEnabled` flag.
    - **Keys:** ↑ and ↓ move the current row, skipping disabled ones. Enter triggers the current row's action if it is enabled, then clears the box, hides the popup, emits `ran` and focuses the leave-to widget. Esc clears, hides and focuses the leave-to widget. A click on a row does the same as Enter.
    - **No match:** a non-empty query with no match shows one row without the enabled flag, `Nothing called “<query>”`.

- [ ] **Step 1: Write the failing tests.** The fixture is a `QMenu` with File (`New model…`, `Open project…`), Tools (`Rectangle` with the tip "Click two corners…", `Push/Pull`), View › Camera (`Orbit`), and `Designs…` with the tip "ready buildings, stairs, doors". There are also an extra `Shapes` action ("Tool") and a disabled action `Paste`.

```python
def test_every_word_must_match_in_any_order(entries):
    assert [e.name for e in rank(entries, "model new")] == ["New model…"]

def test_tooltip_words_find_a_command(entries):
    assert [e.name for e in rank(entries, "door")] == ["Designs…"]  # "doors" is only in its tip

def test_name_matches_come_before_tooltip_matches(entries):
    assert [e.name for e in rank(entries, "step")] == ["Steps", "Stairs"]  # Stairs is first in the menu

def test_where_names_the_section_and_submenu(entries):
    assert next(e for e in entries if e.name == "Orbit").where == "View › Camera"

def test_each_command_appears_once(menu, actions):
    got = collect(menu, [(actions["Rectangle"], "Tool"), (actions["Shapes"], "Tool")])
    assert [e.name for e in got].count("Rectangle") == 1

def test_enter_runs_the_first_match_and_clears_the_box(box, actions):
    QTest.keyClicks(box, "push"); QTest.keyClick(box, Qt.Key_Return)
    assert actions["Push/Pull"].fired == 1 and box.text() == "" and not box.popup.isVisible()

def test_arrows_choose_and_enter_runs_the_chosen(box, actions):
    QTest.keyClicks(box, "o"); QTest.keyClick(box, Qt.Key_Down); chosen = box.results()[box.current_row()]
    QTest.keyClick(box, Qt.Key_Return); assert chosen.action.fired == 1

def test_disabled_commands_show_but_do_not_run(box, actions):
    QTest.keyClicks(box, "paste"); QTest.keyClick(box, Qt.Key_Return)
    assert box.results() and actions["Paste"].fired == 0  # 'fired' counts triggered

def test_escape_clears_and_leaves(box):
    QTest.keyClicks(box, "rect"); QTest.keyClick(box, Qt.Key_Escape)
    assert box.text() == "" and not box.popup.isVisible()

def test_no_match_shows_a_greyed_row_and_enter_does_nothing(box):
    QTest.keyClicks(box, "zzz"); item = box.popup_list().item(0)
    assert item.text().startswith("Nothing called") and not (item.flags() & Qt.ItemIsEnabled)
    QTest.keyClick(box, Qt.Key_Return); assert box.text() == "zzz"

def test_at_most_eight_rows(box_many):
    QTest.keyClicks(box_many, "tool"); assert len(box_many.results()) == 8

def test_the_popup_never_takes_the_keyboard(box):
    assert box.popup.windowFlags() & Qt.WindowDoesNotAcceptFocus

def test_the_popup_follows_the_theme(box):
    box.set_theme("dark"); assert th.palette("dark")["text"].lower() in box.popup.styleSheet().lower()
```

The fixture's Tools menu also has `Stairs` (tip "steps up a storey") before `Steps` (no tip). `popup_list() -> QListWidget` is part of the box's interface. Each fixture action counts `fired` through `triggered.connect`.

- [ ] **Step 2: Run** `python -m pytest tests/test_ui_toolfinder.py -q -p no:cacheprovider`. Expected: `ModuleNotFoundError: postterra_sketchmapper.ui.toolfinder`.
- [ ] **Step 3: Implement `toolfinder.py`.** The popup sits under the box (`mapToGlobal(QPoint(0, height() + 4))`) and is the box's width or 360, whichever is wider. It hides on the box's `focusOutEvent` unless the mouse is over the popup.
- [ ] **Step 4: Run it again.** Expected: all pass.
- [ ] **Step 5: Confirm the files are tracked.**

### Task 6: The box on the top bar, Ctrl+K and Present

**Files:**
- Modify: `postterra_sketchmapper/ui/topbar.py`:
  - `__init__`: create `self.find_box = FindBox()` and add it to the layout just before `self.undo_btn`, so `add_panel_toggles`, which inserts at `indexOf(undo_btn)`, puts the toggles right after it.
  - `retint`: `find_box.set_theme`.
  - The menu button's tooltip becomes `"Menu"`.
- Modify: `postterra_sketchmapper/ui/menupanel.py:392`: the footer drops `·   Ctrl+K search`.
- Modify: `postterra_sketchmapper/gui.py`:
  - `_build_menu` "Search commands…" (around line 1970) now calls `self.focus_find_box`.
  - `_present_widgets` adds `self.top_bar.find_box`.
  - After `_init_tray`, the find source: `set_source(lambda: toolfinder.collect(self.main_menu, extras))` with extras `[(self.shapes_act, "Tool"), (self.sun_act, "Tool"), (self.scene_act, "Panel")]` plus every `tray_actions` value with `"Panel"`, and `set_leave_to(self.plotter.interactor)`.
- Modify: `README.md` (CRLF): a sentence on the find box, moving the tool bar and the compact icons, next to the tool rail's description.
- Test: `tests/test_ui_rail_place.py` (the main-window tests), `tests/test_ui_menupanel.py`

**Interfaces:**
- Consumes: `FindBox`, `collect`, `rank` (Task 5); `TopBar.panel_btns` (existing).
- Produces: `MainWindow.focus_find_box() -> None`: shows the window's find box, focuses it with `Qt.ShortcutFocusReason` and selects its text.

- [ ] **Step 1: Write the failing tests**

```python
def test_find_box_sits_just_left_of_the_left_panel_button(win):
    lay = win.top_bar.layout()
    assert lay.indexOf(win.top_bar.find_box) + 1 == lay.indexOf(win.top_bar.panel_btns[0])

def test_ctrl_k_goes_to_the_find_box(win, qapp):
    win.show(); win.activateWindow(); _settle()
    act = next(a for a in _all_actions(win.main_menu) if "Ctrl+K" in [s.toString() for s in a.shortcuts()])
    act.trigger(); _settle()
    assert qapp.focusWidget() is win.top_bar.find_box

def test_the_find_box_runs_a_rail_tool(win):
    win.show(); _settle(); box = win.top_bar.find_box
    QTest.keyClicks(box, "push"); QTest.keyClick(box, Qt.Key_Return)
    assert win.click_mode == "pushpull"

def test_the_find_box_knows_camera_tools_panels_and_commands(win):
    names = {(e.name, e.where) for e in win.top_bar.find_box.entries()}
    assert ("Orbit", "View › Camera") in names and any(w == "Panel" for _, w in names)
    assert any(n.startswith("Import 3D model") for n, _ in names)

def test_typing_in_the_find_box_never_fires_tool_keys(win, qapp):
    win.show(); win.activateWindow(); win.focus_find_box(); _settle()
    before = win.click_mode
    QTest.keyClicks(qapp.focusWidget(), "rl ")
    assert win.click_mode == before and win.top_bar.find_box.text() == "rl "

def test_present_hides_the_find_box(win):
    win.show(); _settle(); win.enter_present()
    assert not win.top_bar.find_box.isVisible()
    win.leave_present(); _settle(); assert win.top_bar.find_box.isVisible()
```

`FindBox.entries() -> list[Entry]` calls the source (Task 5's interface).

- [ ] **Step 2: Run** `python -m pytest tests/test_ui_rail_place.py tests/test_ui_menupanel.py -q -p no:cacheprovider`. Expected: the new tests fail (`AttributeError: 'TopBar' object has no attribute 'find_box'`).
- [ ] **Step 3: Implement as in Files.**
- [ ] **Step 4: Run it again, plus** `tests/test_ui_widgets.py tests/test_ui_festive.py tests/test_feedback_dialog.py`. Expected: all pass.
- [ ] **Step 5: Confirm the files are tracked.**

### Task 7: The whole suite and the real window

**Files:** none new. Scratch scripts only, in `C:/Users/User/AppData/Local/Temp/claude/s/259595635046/scratchpad`.

- [ ] **Step 1: Run the full suite in the background** with `python -m pytest tests -q -p no:cacheprovider -o faulthandler_timeout=90 > <log>`. Expected: everything passes (2,200+ tests).
- [ ] **Step 2: Run the self-test on the hidden desktop** (`selftest_run.py`). Expected: OK.
- [ ] **Step 3: Take pictures on the hidden desktop** (adapt `now_shot.py`) in light and dark themes:
  - the bar on the left;
  - the bar on top, at 1500 wide and at 1366 wide;
  - the find box showing results for "door" and for "push".

  Read each picture. Expected: the compact rail is about 36 px wide, the top row sits under the top bar, the grip dots are visible, and the popup lists matches under the box.
- [ ] **Step 4: Report the pictures to the user** with `SendUserFile`.
