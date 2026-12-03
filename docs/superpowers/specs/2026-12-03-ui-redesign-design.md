# PostTerra SketchMapper UI/UX redesign: "Sticker studio" mix (A + B + C + E + F)

Date: 2026-12-03 · Status: draft for approval

Approved mockups (the user said "Looks good"):

| Picture | Shows |
|---|---|
| [1_light_stickers_step.png](2026-12-03-ui-redesign/1_light_stickers_step.png) | The main window in light mode, step 3 Stickers. Pink letters mark which option each part came from. |
| [2_dark_mode.png](2026-12-03-ui-redesign/2_dark_mode.png) | The same in dark mode. |
| [3_buildings_step.png](2026-12-03-ui-redesign/3_buildings_step.png) | Step 2 Buildings: the left panel changes with the step. |
| [4_present_mode.png](2026-12-03-ui-redesign/4_present_mode.png) | Present mode, for showing a design to a customer. |

The mockups are the reference for layout and look. Where this text and a mockup differ, this text wins.

## 1. Intent

The user asked to "mainly change the UI/UX" of PostTerra SketchMapper. Today the app works, but it looks and feels like an engineering
tool:

- The dark 3D view sits next to light-grey default Qt widgets.
- There are 13 text-only toolbar buttons and 5 tabs with about 17 number boxes.
- Point-cloud and mesh settings are shown even when they don't apply (e.g. for an outline BIN).
- Placing a sticker takes 4 separate steps, and the sticker library starts empty.
- Hints are shown twice (3D overlay and status bar), and building names get cut off.

The user looked at six design options (A Dark studio, B Clean light, C Guided steps, D Full-screen canvas, E Sticker
studio, F Plan and 3D). They first picked **E**, then asked for a **mix of A, B, C, E and F**, and approved the mixed
mockups above.

The main job of the app stays the same: open a CloudCompare / Cloud Mapper BIN (or LAS / OBJ / …), get 3D building
blocks, put vinyl stickers and materials on them, and export or show the result. The redesign should make that job
obvious and pleasant, and make the result easy to show to a customer (Present mode).

### What comes from each option

| From | Part of the new UI |
|---|---|
| **A** Dark studio | Tool rail down the left edge; a right-hand properties panel for whatever is selected; Undo / Redo in the top bar; a **dark mode** (moon button). |
| **B** Clean light | Light theme as the default; a word under every tool icon; the **Scene** list of buildings (Anthony's scene tree, restyled). |
| **C** Guided steps | A step bar instead of tabs: **Open file → Buildings → Stickers → Export**; the left panel shows only what the current step needs; rarely used settings fold away under "Advanced"; a "Next" button. |
| **E** Sticker studio | A sticker library with search, categories, upload and "Add text"; corner handles to resize a sticker in 3D; **Design / Present** switch; an **Export** button top right. |
| **F** Plan and 3D | **Plan + 3D** side by side; a wall bar under the views listing the selected building's walls ("South wall · 1 sticker"). |

## 2. Goals, non-goals, anti-goals

**Goals**
1. The window matches the approved mockups: top bar, tool rail, step panel (left), views (centre), Scene + properties
   (right), wall bar (bottom of centre).
2. Light theme by default, dark theme one click away, and the choice is remembered.
3. A first-time user can open a file and place a sticker without reading the guide: the steps and hint card tell them
   what to do next.
4. Every feature that exists today stays reachable, with the same keyboard shortcuts.
5. Present mode lets the user show the decorated buildings to a customer with no editing clutter.

**Non-goals**
- No changes to file loading, outline extraction, extrusion, decal maths or export formats. The project file format
  changes only by one optional `title` entry for Present mode (section 4.10); older `.vynl` files still open.
  The only other additions are small helpers the new UI needs: wall naming, the sticker library store, and step state.
- No new modelling tools. No sloped roofs. No Cloud Mapper wall side-view surfaces.
- No move away from PySide6 + PyVista: no web UI, no QML.
- Not a strict wizard. Steps can be visited in any order at any time.

**Anti-goals** (things that would make this a failure even if it "works")
- Losing a feature, a shortcut, or Anthony's recent work: scene tree, split views, panels left/right, undo/redo/delete.
- A big-bang rewrite of `gui.py` that collides with Anthony's auto-sync pushes and breaks `main` for him.
- Hiding tools so well that beginners can't find them, or making experts click more for common tasks.
- Text that is unreadable in one of the two themes (e.g. the current white 3D hint text on a light background).

## 3. Constraints

- **Shared code, shared branch.** `postterra_sketchmapper/gui.py` (~2,830 lines) is edited by Anthony at the same time. His
  `tools/autosync.py` commits and pushes to `main` every few minutes. The user wants to stay on `main`, without
  branches. So the work must:
  - land in small phases (section 7), each one pushed soon after it is done, using fetch + rebase as described in the
    collaboration notes;
  - put new UI code in new files, so the diffs in `gui.py` stay small.
- **Keep the attribute names other code relies on.** The window self-test (`python -m postterra_sketchmapper --selftest out.png`) and
  Anthony's code use these `MainWindow` attributes, so they must keep the same names and types:
  - `tabs`, `bld_list`, `placed_list`, `lib_list`
  - `s_w`, `s_h`, `s_rot`, `s_op`
  - `t_scope`, `t_target`, `t_source`
  - `snap`, `new_h`, `sun_on`, `sun_time`, `sun_info`
  - `show_outlines`, `show_points`
  - `undo_act`, `redo_act`, `delete_act`, `tool_actions`, `mode_buttons`
  - `scene_tree`, `scene_dock`, `dock`, `order`, `main_view`
  - methods such as `set_mode`, `set_view_count`, `move_view`, `set_panel_side` and `swap_panels`.

  Widgets may move to new parents. They must not be renamed or removed.
- **`tabs` stays a `QTabWidget`**, with its tab bar hidden and driven by the new step bar. The indexes become
  0 Open file, 1 Buildings, 2 Stickers, 3 Export. The Sun page leaves the tabs (section 4.6). The self-test check
  `win.tabs.currentIndex() == 2` after opening an outline BIN must still hold.
- **Platform.** Windows first, with Qt's Fusion style (already used) plus one app-wide stylesheet per theme. The font is
  Segoe UI, falling back to the system font.
- **Icons.** Use the free Tabler icon set (MIT licence), the same icons as in the mockups. Only the ~30 SVG files that
  are needed go into `postterra_sketchmapper/icons/`, together with Tabler's licence file. Each icon is tinted to the theme colour when
  it is loaded. If an icon file is missing, the button shows its text only. *Getting the SVGs is a one-time download;
  ask the user before downloading.*
- **Tests.** The current pytest suite (110+ tests) must keep passing. New pure-logic code needs unit tests. The window
  self-test must be updated to drive the new widgets and must pass. Its modelling part is already flaky (about 1 run
  in 3 fails, even before this work); don't make that worse.
  - The self-test currently finds Undo / Redo / Delete on the "tools" toolbar. They stay the same `QAction` objects;
    update the lookup to the top bar and the ☰ menu.
  - Tests and the self-test must never write to the user's real settings or sticker library. Use
    `QStandardPaths.setTestModeEnabled(True)`, and keep `QSettings` in a temporary INI file.
- **Behaviour that stays the same.** The Delete key still runs `delete_selection` unchanged: selected buildings with
  their stickers, otherwise the selected sticker. Hiding `placed_list` and `bld_list` must not change what is
  selected.

## 4. The design

### 4.1 Window layout

From top to bottom, left to right (see picture 1):

```
┌ Top bar: ☰  PostTerra SketchMapper  file name │  ✓ Open file ─ ✓ Buildings ─ ③ Stickers ─ ④ Export  │ ↶ ↷  [Design|Present]  ☾  [Export] ┐
├ Tool rail │ Step panel (left)        │ View bar: [3D | Plan + 3D | 3 views]      Fit  Show ▾ │ Scene (tree)            ┤
│ (icon +   │ – changes with the step  │ ┌ Plan (top) ┐┌ 3D ───────────────────────────────┐ │                         │
│  word)    │ – hint card              │ │            ││                     status chip    │ │ Selected sticker /      │
│           │ – Advanced ▸ fold-outs   │ └────────────┘└────────────────────────────────────┘ │ building / Drawing /    │
│   Sun     │ [Next: … →]              │ Wall bar: Building 1: South wall · 1 sticker │ East… │ Sun section             │
└───────────┴──────────────────────────┴──────────────────────────────────────────────────────┴─────────────────────────┘
```

- **No menu bar.** A "☰" button at the far left of the top bar opens the same menus as today (File, Edit, Tools, View
  including Split view and Panels, Help). All actions stay added to the window, so every shortcut still works.
- The **step panel** is the current "Workflow" dock (`dock`). It now starts on the **left**. The **Scene** dock
  (`scene_dock`) starts on the **right** and gets the properties sections below the tree. Anthony's
  "Panels → on the left / on the right / Swap" options keep working.
- The status bar stays for messages and the busy indicator. It no longer repeats the step hint.

### 4.2 Theme

- Two themes, **Light** (default) and **Dark**. The moon / sun button in the top bar switches between them. The
  choice is saved with `QSettings` and used again at the next start.
- Colours are taken from the mockups:

  | Role | Light | Dark |
  |---|---|---|
  | Background | `#ffffff` | `#16181d` |
  | Panels | `#fafaf8` | `#1c1f26` |
  | Lines | `#D3D1C7` | `#2c313a` |
  | Text | `#2C2C2A` | `#e4e6ea` |
  | Muted text | `#6b6a65` | `#8b919a` |
  | Accent | `#185FA5` | `#378ADD` |
  | Accent background / text | `#E6F1FB` / `#0C447C` | `#2d3d55` / `#9cc6f0` |
  | Success background / text | `#EAF3DE` / `#27500A` | `#1f3a24` / `#97C459` |

  The builder may tune shades for readability.
- The **3D background** follows the theme:
  - light: a pale blue-grey gradient (`#eef1f4` to near white);
  - dark: the current gradient (`#1d2127` → `#465061`).

  The ground and grid colours, the outline colours and all text drawn in the 3D view (dimension labels, measurements,
  the status chip) must be readable in both themes. The same applies to the extra split-view renderers created in
  `_new_view_renderer`. Outline colours saved in a CloudCompare file keep their hue; in the light theme, very light
  ones (e.g. yellow, white) are drawn darker so they stay visible against the pale background.
- All hard-coded widget colours in `gui.py` move into the theme stylesheet. Examples: the `#2f7de1` checked buttons,
  the view bar's `#2b2f38`, and the grey notes.

### 4.3 Top bar

From left to right:
- ☰ menu
- "PostTerra SketchMapper" and the open file or project name
- the **step bar** (section 4.4)
- Undo and Redo icons, using the existing `undo_act` / `redo_act`, greyed out as they are now
- **Design | Present** switch (section 4.10)
- theme button
- **Export** button, which jumps to step 4

### 4.4 Step bar and step panel

There are four steps. Clicking a step shows its page in the step panel (`tabs.setCurrentIndex`).

- **Ticks.** A step shows a tick when it is done:
  - Open file: data or a scene is loaded;
  - Buildings: at least one 3D building block exists (`building_mesh`), or the target is a mesh;
  - Stickers: at least one sticker is placed or a material is applied;
  - Export: never ticked.
- **Current step.** The step being shown gets the filled number.
- **Automatic step changes.** These stay as they are today:
  - after loading a point cloud or mesh, go to Buildings;
  - after loading an outline BIN with blocks, go to Stickers;
  - after "Build 3D blocks", go to Stickers.
- **Hint card and Next.** Each page ends with a hint card (step guidance, see 4.4.1) and a "Next: … →" button.
  Export has no Next button.

Each page lists the existing widgets, regrouped:

1. **Open file**
   - A large "Open file…" button that accepts every format, as today.
   - "New empty scene" and "Generate demo files".
   - A **Recent files** list: the last 8 paths, saved with `QSettings`. Clicking one opens it.
   - The info card (`info`).
   - **Advanced ▸** (folded): Up axis, .bin layout, and Point display (Colour by, Point size, Show points).
2. **Buildings**
   - A summary card. For example: "4 buildings read from the file · Cloud Mapper outlines" (success colour), or
     "No buildings yet: Find outlines".
   - The selected building: name, height with Set, and Delete / Hide.
   - "Build 3D blocks" (or "Rebuild 3D blocks") and "Remove 3D blocks".
   - "Show outlines".
   - **Find outlines** (Extract outlines): shown only when the data is a point cloud or a mesh.
   - **Advanced: find outlines in a scan ▸** (folded): the point-cloud and mesh settings groups.

   `bld_list` stays as the internal selection list but is **hidden**. The Scene tree is the visible list. Selection
   already syncs both ways between them.
3. **Stickers**: the sticker library (section 4.7) and its hint card. The folded **Surface material ▸** section holds
   the current Surface material group and the wall and roof colour buttons. `placed_list` stays internal and hidden;
   placed stickers appear in the Scene tree under their building (this already happens). `mode_buttons` stays internal
   (hidden), and the tool rail is the visible way to choose Place sticker / Move sticker.
4. **Export**: the current Export groups (GeoJSON, DXF, GLB, OBJ, "Use real-world coordinates", Save screenshot,
   Save/Open project), shown as cards.

#### 4.4.1 Hints

- The **hint card** in the step panel shows guidance for the current step (from `STEP_HINTS`).
- The **status chip** in the bottom-left of the 3D view shows the active tool's hint, or what is selected. For example:
  "PostTerra on the south wall · 4.0 × 2.0 m · drag corners to resize".
- The top-left 3D overlay text is removed. `_hint()` routes the text to these two places.

### 4.5 Tool rail

- The rail is a vertical bar driven by the existing `TOOLS` list, in the same order. Each tool is a button with an
  icon and a short word under it ("Push/pull", "Move sticker" …), using the existing checkable `tool_actions`.
- Tooltips keep the shortcut and the explanation.
- Separators sit where the current toolbar has them.
- **Sun** sits at the bottom of the rail (section 4.6).
- **Snap** and **New height** leave the toolbar and move into a **Drawing** section of the right panel.
- **Delete** leaves the toolbar. It is still available as the Delete key, in ☰ Edit, and as buttons in the right
  panel.
- The old top toolbar goes away.

### 4.6 Right panel: Scene + properties

The right dock shows the Scene tree at the top (Anthony's tree, restyled: tick boxes, rename, right-click menu
unchanged). Below it are sections that appear depending on what is selected or active:

| When | Section | Contents (existing widgets) |
|---|---|---|
| A sticker is selected | **Selected sticker** | thumbnail, name, "Building 1 · south wall"; W `s_w`, H `s_h`, Keep proportions `s_lock`; Rotation `s_rot` shown as a slider with a value; Opacity `s_op`; Delete sticker |
| One or more buildings are selected | **Selected building** | area, height, number of walls, ground height, wall and roof material names; Delete |
| Rectangle or Polygon is active (also Push/Pull, Move and Rotate for Snap) | **Drawing** | New height `new_h`, Snap `snap` |
| The Sun rail button is on | **Sun and shadows** | the current Sun widgets: `sun_on`, latitude, date, `sun_time`, `sun_info` and the note |

- Nothing selected: the tree only.
- The Sun rail button toggles the Sun section and turns `sun_on` on (and off again).

### 4.7 Sticker library (left panel, Stickers step)

The library works like Canva's:
- a search box that filters by name;
- category chips: **All, Logos, Text, Signs, Patterns**;
- a grid of thumbnails, three per row, built on the existing `lib_list`;
- **Upload image** and **Add text** buttons, which use the existing image dialog and `TextStickerDialog`.

**Choosing and placing a sticker**
- Clicking a thumbnail selects it and switches the tool to **Place sticker**. Placing then takes one click on a wall
  (today it takes 4 steps).
- The hint card then says "Now click a wall to place *name*. Drag its corners to resize."
- Dragging a thumbnail onto the 3D view places it where it is dropped. This is optional: build it if it is easy with
  the existing picking, otherwise click-to-place is enough.

**Kept between sessions** (this is new; today the library is lost when the app closes)
- Stickers are stored as PNG files under `QStandardPaths.AppDataLocation/stickers/<category>/`.
- Upload puts the image in the selected category, or in Logos when "All" is selected.
- Add text puts it in Text.
- Right-clicking a thumbnail offers *Rename*, *Move to category ▸* and *Remove from library*.

**Starter stickers**
- So the library is not empty the first time, create about 6 starter stickers on first run with the existing
  `text_image` / PIL. Examples: "OPEN", "SALE", "WELCOME", an arrow, a stripe pattern, a sign plate.
- The user can delete them.

### 4.8 Views (centre)

**View bar** (above the views), built on Anthony's split views:
- A segmented switch: **3D** = `set_view_count(1)`; **Plan + 3D** = two views, Top on the left and 3D on the right;
  **3 views** = `set_view_count(3)`.
- **Fit** (fits all views).
- **Show ▾**, a menu of toggles: points, outlines, ground and grid, measurements.

**Each view** gets a small header with its kind, ◀ ▶ and Fit. This is the existing per-view bar, restyled.
- In the menus and labels, "Top" is shown as **"Plan (top)"**.
- The camera code does not change.

#### 4.8.1 The Plan drawing (decided with the user: "like the picture")

An extra view whose kind is Top shows a **flat plan drawing**, as in mockup 1, instead of the 3D model seen from
above. The main view always shows the 3D model, including when its kind is Top (the V shortcut).

**What the plan draws**, on the ground plane, with a parallel camera from above:
- each building's footprint: a pale fill and a coloured outline, with courtyards cut out;
- the selected buildings in the accent colour;
- every sticker as a short coloured bar on the wall edge it sits on, in the sticker's main colour;
- roof stickers as a small square inside the footprint;
- for the selected building, wall lengths next to each wall ("22 m"); the selected wall from the wall bar is
  thicker and labelled with its name ("South wall · 22 m");
- the light grid, a north arrow and a scale bar (a round length such as 5 / 10 / 20 / 50 m that fits the zoom);
- scan points only when Show ▾ → points is on.

Colours come from the theme (light and dark), and the drawing updates whenever buildings, stickers, materials or the
selection change.

**Clicking in the plan**
- Select: clicking inside a footprint selects that building (Ctrl+click adds). Clicking within a few pixels of a wall
  edge also selects that wall, as if its chip in the wall bar were clicked. Building selection here uses the
  footprint polygons, not VTK picking of the 3D model.
- Rectangle, Polygon, Measure, Move and Rotate work in the plan as they do in today's Top view (they use the ground
  plane).
- Push/Pull, Paint, Place sticker and Move sticker need wall and roof faces. In the plan they do nothing except show
  the hint "Use the 3D view for this tool".

**Changes to Anthony's split-view code.** `_sync_view_props` copies every object in the main view into the other views
before each frame, and removes anything else. It must change:
- each extra view may own extra objects that are never copied or removed;
- a Plan view receives none of the 3D model, sticker or outline actors, but still receives the points actor when
  points are shown.

The plan geometry (footprint rings, wall segments, sticker positions on walls, label positions) is built by a pure
function. It shares the wall helper from section 4.9 and has unit tests. Only turning that geometry into VTK actors
lives in the GUI.

**Views and order.** "Plan + 3D" shows the Plan on the left and 3D on the right. "3 views" shows Plan, 3D and Front.
The Front, Back, Left and Right kinds still show the 3D model, as today.

### 4.9 Wall bar (bottom of the centre)

The wall bar is shown when a building is selected, or when the selected sticker sits on a building.

**One chip per wall group**, then **Roof**.
- Walls are the edges of the building's outer polygon. Inner (courtyard) rings form one group, "Courtyard".
- Neighbouring edges that face the same compass direction are merged into one wall.
- Each wall is named by the direction its outward normal faces, using 8 directions: "North wall", "South-east wall",
  and so on. North is +Y, the convention already used.
- If two separate walls face the same direction, they are numbered: "South wall 1", "South wall 2".
- If there would be more than about 10 chips, the bar scrolls sideways.

**Chip label.** Each chip shows how many stickers are on that wall: "South wall · 1 sticker". A sticker belongs to the
nearest wall edge of its building whose normal matches the sticker's normal; stickers on the roof count under Roof.

**Clicking a chip**
- turns the main 3D camera to face that wall from outside, at a comfortable distance;
- briefly highlights the wall's outline;
- does not change the current tool.

**Other cases**
- No building selected: the bar shows a short tip instead of chips.
- A mesh-only project: the bar is hidden.

The naming and grouping logic is pure geometry. It goes in a small function in a non-GUI module (for example
`outlines.py` or a new `walls.py`) with unit tests.

### 4.10 Present mode

**Turning it on.** Present is selected in the Design | Present switch, or turned on with F5. In Present mode:
- the rail, both docks, the view bar, the per-view headers, the wall bar and the step bar are hidden;
- a single 3D view is used (the split layout comes back when the user leaves Present mode);
- the 3D background becomes a sky gradient in the theme's colours;
- clicks don't edit anything; orbit and zoom work as usual.

**On screen**
- **Title card** (top left): a title in large type and "Vinyl design · <today's date>".
  - The title defaults to the open file's name without its extension (e.g. "St Peter outline").
  - Double-clicking the title lets the user edit it.
  - The title is kept in `Project` as an optional `title` field. *Save project* writes it as an optional `"title"` key
    in `project.json`, and opening a project reads it back. Files without the key fall back to the file name.
  - The app does not need to track which `.vynl` file is open; the title simply travels with the next save.
- **Full-screen button** (top right). Esc leaves full screen first, then Present mode.
- **Floating bar** (bottom centre):
  - **Turn around**: an on/off slow orbit around the buildings (a `QTimer` that changes the camera azimuth).
  - **Before | After**: Before hides all stickers and shows the walls and roof in plain colours. After shows
    everything. On a textured mesh, Before only hides the stickers.
  - **Sun** slider: sets `sun_time` and turns on sun and shadows while in Present mode.
  - **Save picture**: saves the 3D view at its current size without the floating overlays, using the existing
    screenshot code.

**Leaving.** Switching back to Design restores the panels, the views, the sun state and the camera as they were.

### 4.11 Sticker handles in 3D

When a sticker is selected (Select tool), it shows:
- an outline;
- 4 corner handles; dragging one resizes the sticker on its wall (keeping proportions if `s_lock` is on);
- a rotation handle above the top edge; dragging it turns the sticker.

The edits go through the same path as the `s_w` / `s_h` / `s_rot` spin boxes, so they are undoable and the right
panel updates. Dragging the middle of the sticker moves it, as **Move sticker** does today. Handles are drawn as small
actors in screen-constant size and are picked before the model. While a handle is dragged, the camera does not orbit.
This uses the existing sticker drag logic.

## 5. Approaches considered

**Look.** The user saw six options as pictures:
- A Dark studio
- B Clean light
- C Guided steps
- D Full-screen canvas
- E Sticker studio (recommended for showing vinyl designs to customers)
- F Plan and 3D

They picked E, then asked for a mix of A + B + C + E + F, and approved the mixed mockups. D was left out.

**How it gets built** (builder's call, recommended here):
1. *Restyle in place, all inside `gui.py`.* Smallest number of files, but `gui.py` grows past 3,500 lines and every
   change collides with Anthony's edits.
2. **New `postterra_sketchmapper/ui/` package with the new widgets, wired in from `MainWindow` (recommended).** Proposed modules:
   - `theme.py` (stylesheets, colours, theme switching, icon loading)
   - `stepbar.py`
   - `toolrail.py`
   - `library.py` (sticker library widget and store)
   - `wallbar.py`
   - `present.py` (overlay and controller)
   - `handles.py`

   `gui.py` keeps its logic (loading, picking, tools, undo) and its attribute names, and only the
   `_build_panel` / `_build_toolbar` / `_build_menu` / `_build_scene_dock` wiring changes. This makes smaller diffs and
   fewer conflicts, and each piece can be tested on its own.
3. *Rewrite the UI in QML or as a web front end.* Rejected: it would mean re-doing the PyVista / VTK integration and
   every tool, and it goes against the non-goals.

## 6. Decided vs. left to the builder

**Decided with the user:** the mix A + B + C + E + F as in the approved mockups; light and dark modes; Present mode
with Before / After (proposed by Claude and shown in the approved mockup); the Plan view is a real plan drawing like
the picture, not the 3D model seen from above; stay on PySide6 + PyVista; work on `main`.

**Claude's calls, which the user can override:**
- there is no menu bar, only the ☰ button;
- step panel on the left, Scene on the right;
- the four steps and their contents;
- Recent files;
- the library categories, the folder where the library is kept, and the starter stickers;
- the wall-naming rules;
- how the Plan drawing behaves: what it shows, which tools work in it, and clicking a wall there selects it;
- the Present-mode title is saved as an optional entry in the project file;
- Sun moves to the rail and right panel;
- the status chip replaces the 3D overlay hint;
- Tabler icons;
- the `postterra_sketchmapper/ui/` package;
- the phase order below.

**Left to the builder:**
- exact spacing, font sizes and shades (within the palette);
- icon choice per tool;
- animation details;
- the internal structure of the `ui` package;
- the drag-and-drop placement (optional);
- how the handles are drawn.

## 7. Phases

Each phase is usable on its own, gets pushed when it is done, and leaves `main` working.

1. **Theme and frame.**
   - theme stylesheets, light / dark switch, icons;
   - top bar with ☰, step bar, Undo / Redo, theme button and Export button;
   - tool rail replacing the toolbar; Snap and New height go straight into a Drawing section at the bottom of the
     right dock (always visible until phase 3 makes it appear only for drawing tools);
   - `tabs` with its tab bar hidden, driven by the step bar;
   - 3D colours per theme; the hint routed to the status bar for now.
2. **Step pages.** Regroup the four pages, Advanced fold-outs, hint card and Next buttons, Recent files; Sun moves
   out of the tabs.
3. **Right panel.** Scene tree restyle; Selected sticker, Selected building, Drawing and Sun sections; the default
   dock sides.
4. **Sticker library.** Search, categories, persistent store, starter stickers, click-to-place.
5. **Views.** View bar switch, "Plan (top)" naming, Show menu, status chip; wall bar with its geometry helper and tests;
   the Plan drawing and the `_sync_view_props` change (section 4.8.1).
6. **Present mode.**
7. **Sticker handles in 3D.**

After each phase: run pytest and the window self-test (updated as needed), and take screenshots of light and dark
with the scratch tour script, to compare against the mockups.

## 8. Testing

- **Unit tests** (no window):
  - wall grouping and naming: rectangle, L-shape, courtyard, many-sided round building;
  - plan geometry: footprint rings, sticker bars on the right wall edge, wall-length labels, scale bar length;
  - which wall a sticker belongs to;
  - library store: add, rename, move, remove, starter stickers created once;
  - step tick state from a `Project`.
- **Window self-test:**
  - drive the new controls: step bar clicks, rail tools, library pick then place, wall chip click, Present on/off,
    theme switch;
  - check the existing assertions still hold, including the `tabs` index.
- **Manual check:** light and dark screenshots of each step and of Present mode.
