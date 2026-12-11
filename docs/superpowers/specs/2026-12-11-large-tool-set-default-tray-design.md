# Large Tool Set and Default Tray (SketchUp's two panels) — design, 2026-12-11

The user sent a SketchUp 2024 screenshot (kept in `docs/reference/sketchup_2024_large_toolset_default_tray.webp`)
with the left tool bar and the right tray circled: "this panels and window is important for them. can you make the
options for this?"

## What we build

1. **Large Tool Set** (`ui/large_toolset.py`, mixin `LargeToolSet`): a movable bar (a `RailBar`, like the tool
   rail) that always stands two icons per row, in SketchUp's groups split by lines:
   * Select / Lasso, Paint Bucket / Eraser, Tag / Make Component;
   * Line / Freehand, Rectangle / Rotated Rectangle, Circle / Polygon, Arc / 2 Point Arc, 3 Point Arc / Pie;
   * Move / Push/Pull, Rotate / Follow Me, Scale / Offset, Flip / Mirror;
   * Tape Measure / Dimension, Protractor / Text, Axes / 3D Text;
   * Orbit / Pan, Zoom / Zoom Window, Zoom Extents / Previous;
   * Position Camera / Walk, Look Around / Section Plane;
   * Sandbox / Solid Tools.

   The buttons use the window's own actions (the tool actions, Make Component, Zoom Extents, Previous view), so a
   tool picked here is the tool picked everywhere. Flip, Sandbox and Solid Tools open their menus beside the button.
   Mirror and Axes run their commands. 2 Point Arc is our Curve tool. Freehand, Arc (from the centre) and Pie have
   no SketchMapper tool: their buttons are greyed and the tooltip says so. Icons are our own simple line drawings in
   the app's icon style (`icons/su-*.svg`), never SketchUp's art.
2. **Default Tray** (`ui/default_tray.py`, mixin `DefaultTray`): one glass card of folding sections, each with a
   chevron and a close ×. Default sections, in the screenshot's order: Components, Styles, Tags, Shadows, Scenes,
   Instructor, Materials. Any panel of the panel tray can be a section. The sections are the existing panel pages
   (one copy): a page is lent to the Default Tray while it shows there and given back when it closes. A click on a
   panel icon while the Default Tray holds that panel opens its section instead.
   * Tags gets SketchUp's head: add tag, add folder (greyed: no tag folders), search, details; an eye column and a
     Dashes column in the list.
   * Materials gets SketchUp's head: a swatch and the name of the material in use, Select / Edit tabs, back /
     forward / home and a library box (In this app, Brick, Stone, Concrete, Wood, Tiles, Roofing, Glass, Metal,
     Ground, Map pictures) over the thumbnails; a library other than the app's own searches the free ambientCG
     materials for its word.
3. **Options**:
   * ☰ View › Toolbars: Large Tool Set, Drawing tools, Panel icons (each on or off), SketchUp layout (Large Tool Set
     + Default Tray, the drawing tools rail off), PostTerra layout (as before).
   * ☰ Window › Default Tray: show / hide, a tick for every section, dock left, dock right, float, reset to
     SketchUp's sections.
   * Each section folds (click its header) and closes (×); its right-click menu moves it up or down.
   * Every choice is kept for the next start (QSettings under `su/…`, the bar's edge as `layout/lts_place`).
4. **Status line**: the bottom row shows the tool's one-line instruction, as SketchUp's does ("Click or drag to
   select. Shift = add or take out. Ctrl = add. Shift + Ctrl = take out."); messages still take its place while
   they show.

## Defaults

New installs keep today's look (Large Tool Set and Default Tray off); View › Toolbars › SketchUp layout turns both
on in one click. The status line is on.

## Hooks in shared files (small anchored edits)

* `gui.py`: the two mixins in the class line; one init line after `arrange_tools_menu()`; `"lts"` in `_bars()` and
  `BAR_ORDER`; the Default Tray in `_panel_docks()`; both in `_present_widgets()`; the Large Tool Set rail in
  `apply_ui_layout`'s icon sizes; `_retint_su_panels()` in `apply_ui_theme`.
* `ui/tray.py`: `_tray_toggled` first asks `_dt_takes_panel(key)`.
* `ui/store.py`: `set_bar_place` accepts `"lts"`.

## Tests

`tests/test_su_panels.py`, written first: the groups, two per row, shared actions, greyed tools, the flyouts, the
Toolbars menu, the tray's sections, fold, close, move, dock / float, remembering, panel icons opening sections, the
Tags and Materials heads, the status line, the SketchUp layout, Present, every theme.
