# PostTerra SketchMapper: Design studio (own designs + preset themes)

Date: 2026-12-05 · Status: approved by the user 12-05 ("Yes, build it")

## 1. Intent

The user asked:

- "can you make theme can be customize design? so user can change the ui layout design by their own creativity. make
  an option to modify their own design"
- "also i want you make an option for christmas design for ui layout design"
- "make sure it preset for themes"

They picked **option A**: a design window with live sliders, colour pickers and layout switches, and saved designs.
They did **not** pick B (dragging the top bar, rails and panels anywhere).

Why: today the app has exactly two fixed looks (light and dark). People should be able to make the app look the way
they like and keep that. They should also be able to pick from ready-made themes, including a Christmas one.

## 2. Today (what this builds on)

- `ui/theme.py`:
  - `PALETTES["light" | "dark"]`: about 22 colours, including the glass colours, `backdrop` and 4 `blobs`.
  - The `_QSS` template with `$name` slots; the font is hard-coded as `"Segoe UI"` 9pt, and the radii are hard-coded
    per rule.
  - `VIEW_STYLES` (3D/plan colours), `backdrop(name, size)` (the blob field) and `apply_theme(app, name)`.
- 22 places read `th.PALETTES[<light|dark>]` directly: gui.py ×6, library_panel, mappicker, menupanel ×3, present,
  topbar ×2, tray, viewbar, windowglass ×3, and theme.py itself.
- Caches are keyed by theme name: `_backdrop_base` (lru_cache), `_backdrops`, the windowglass sheets, and the tinted
  icons.
- `MainWindow.set_theme(name)` (gui.py) re-tints everything and saves `store.set_theme`. The top bar's sun/moon
  button toggles light/dark.
- Glass:
  - `GlassBackdrop.attach(widget, radius, blur_radius, style="frost"|"liquid")` in `ui/glass.py`.
  - The side cards use radius `floatpanel.RADIUS` 22, blur 26 and "liquid". Popups and dialogs go through
    `ui/windowglass.py`.
- Layout that can already change:
  - side panel sides: ☰ › View › Panels, `set_panel_side`, `swap_panels`;
  - panel widths (`store.panel_layout`);
  - tool names under the rail icons (`store.rail_labels`).
  - The tool rail sits in `LeftToolBarArea` and the tray rail in `RightToolBarArea`.
  - Card spacing is fixed: `floatpanel.MARGIN` 12, `GAP` 10.
- Animations follow `store.motion()` / `ui/motion.enabled()`.

## 3. Goals

1. **A design** is a named set of choices:
   - **Base**: light or dark. This decides icon tints, text readability rules, and anything that branches on light/dark
     today.
   - **Colours**:
     - accent, plus a second **highlight** colour for small touches (the active step marker, focus ring, the Christmas
       star and bulbs) *(my call: answers "where does Christmas gold live")*;
     - text, muted text, panel/glass tint;
     - window background (`backdrop`) and its 4 colour blobs.

     Every other palette entry is derived from these and the base (hover, soft accent and glass edges are computed, not
     picked).
   - **Glass**:
     - strength (how see-through, 0–100 %);
     - blur amount;
     - style: *Liquid* (today's side cards), *Frosted* (flatter), or *Solid* (no see-through: a flat panel colour,
       also the fast choice for slow PCs).

     The glass settings apply to **every** glass surface: side cards, top bar, rails, dialogs, menus, tooltips, the ☰
     panel and the Location map cards *(my call: one look everywhere)*. Solid turns all of them flat on purpose. The
     anti-goal below is about not breaking glass when the user didn't ask for Solid.
   - **Shape**: roundness (one slider that scales every corner radius: cards, dialogs, buttons, fields, menus).
   - **Text**: font family (from the installed fonts) and size (8–12 pt).
   - **Extras** (any design can turn these on):
     - falling snow (where it shows: §3a);
     - a string of twinkling lights along the top bar;
     - snow caps: a soft white rim of snow on the top edges of the panel cards, the top bar and the command bar.

   **Layout is kept apart from the look** *(my call)*. Choosing a theme never moves bars or panels. Turning on tool
   names from ☰ › View never makes a "(my copy)". People who already set tool names or panel sides keep them. The
   studio has a **Layout** section that edits the app's one layout (the same settings the View menu uses):
   - **Mirror left and right**: the tool rail and the tray rail swap sides, and every panel's side flips with them.
     The tray's panels follow the tray rail. Panel sides one by one stay in ☰ › View › Panels, as today.
   - card spacing (margin and gap: compact / normal / roomy);
   - rail icon size (small / normal / large);
   - tool names under the icons on/off.

   `.ptdesign` files carry the look only.
2. **Preset themes**, ready to pick and locked against change. The first change to a preset makes a copy in *My
   designs* automatically, e.g. "Christmas (my copy)". The presets:

   | Preset | Look |
   |---|---|
   | **Light** | exactly today's light theme |
   | **Dark** | exactly today's dark theme |
   | **Christmas** | dark base; deep pine green panels, red accent, gold highlights; red/green/gold/white blobs; snow, lights and snow caps on; a small gold star before the app name |
   | **Ocean** | light base; teal/blue accent, sea-glass blobs |
   | **Forest** | dark base; moss green accent, earthy blobs |
   | **Sunset** | light base; orange/coral accent, warm pink/peach blobs |
   | **Lavender** | light base; soft purple accent, lilac blobs |
   | **Graphite** | dark base; grey, Solid glass, small radii: plain and fastest |

   Light and Dark stay the defaults. Someone who used dark before this change starts in Dark.
3. **Design studio window** (glass-styled like every other dialog), where people make their own designs:
   - Left: the design list. *Preset themes* are on top and *My designs* below, each with a small swatch picture.
   - Right: the editor, in sections Colours · Glass & shape · Text · Layout · Extras.
   - Every change shows **live on the real window**: the app is the preview.
   - **Changes save themselves** to the design being edited, a moment after each change. The automatic "(my copy)" is
     written to disk at once. *(my call: nothing is lost on Close or a crash)*
   - Buttons: Duplicate · Rename · Delete · Export… · Import… · Reset (back to the preset it came from).
   - Close keeps what is showing. **Undo changes** puts back the design, and the layout, that were showing when the
     window opened, and deletes any "(my copy)" made since then. Picking another design in the list just switches to it:
     the edits so far are already saved.
   - A **readability warning** appears when text and panel colours are too close (contrast below 4.5 : 1). It warns and
     does not block.
3a. **A design is for the UI only** (user, 12-05: "i mean design ui not the 3d or building design"):
   - It changes the bars, rails, panel cards, command bar, buttons, menus and dialogs.
   - It never changes the 3D view (sky, ground, grid) or the buildings. The 3D view keeps following light/dark exactly
     as today, by the design's base.
   - Snow falls only on the UI parts: the top bar, both rails, the panel cards (behind their text), the command bar at
     the bottom, and dialogs. It never falls on the 3D view.
4. **Ways in**:
   - The top bar's sun/moon button becomes a **design picker**: a glass popup with every preset and own design as
     swatches, and *Customize theme…* at the bottom.
   - ☰ › View › *Theme studio…* opens the studio.
   - On screen the words are **theme** / **Theme studio**, never "design" alone. ☰ already has *Designs…*
     (the ready-building library) and the top bar has *Design | Present*. *(my call, after the user's
     "i mean design ui not the 3d or building design")*
5. **Saved and shared**:
   - Own designs are kept as JSON files in `app_data_dir()/designs/`.
   - The chosen design's name is kept in settings, and the app starts with it.
   - Export / Import uses a single `.ptdesign` file (JSON) to pass a design to another PC. Import ignores unknown keys,
     clamps values into range, and refuses a file that isn't a design, with a plain message.

## 4. Non-goals

- Dragging bars, rails or panels to any place (option B, not picked).
- Colours per single widget, own icon packs or uploaded pictures, sounds.
- Changing the 3D view (sky, ground, grid, the view's own overlays) or the colours of the user's models, stickers or
  materials.
- The Windows file Open/Save boxes (they stay native).

## 5. Anti-goals (a failure even if it "works")

- Modelling gets slower. Extras must never make the 3D scene render again:
  - snow and lights are drawn by Qt over cached pictures, never by VTK (where the snow shows: §3a);
  - at most 20 frames a second;
  - they stop when animations are off (`motion.enabled()`), and when the window is minimised or not in front.
- Unreadable text that leaves the user stuck. Reset is always one click away in the studio and in the picker.
- Breaking the light/dark that people already have, or the glass on dialogs, popups and the Location map.

## 6. Approaches

| | Approach | Trade-off |
|---|---|---|
| **A (picked)** | Design studio: colours, glass, shape, text, layout switches, extras, presets, saved/shared designs | Fits the existing theme pipeline; the layout freedom is limited to switches |
| B | A + drag bars and panels anywhere | About twice the work; easy to cover the 3D view or lose a bar |
| C | Presets only, no editor | Quick, but not "their own creativity" |

## 7. How it is built (builder's calls unless marked)

- **New modules** (names are the builder's; they must not clash with the existing `designs.py` / `ui/designs_panel.py`,
  which are the door/window library):
  - `ui/appearance.py`: the design data (dataclass ↔ JSON), presets, derive the full palette and view style from a
    design, load/save/list/import/export, the active design.
  - `ui/design_studio.py`: the window.
  - `ui/festive.py`: the snow and lights painter.
- **One source of colours**: `th.palette()` / `th.view_style()` return the active design's. All 22
  `PALETTES[...]` reads go through it. `PALETTES` stays as the Light/Dark base data.
- `theme_name` keeps meaning **"light" or "dark" (the base)**, so existing branches keep working. The design's id is
  separate.
- Caches keyed by theme name get a key that changes with the design (e.g. a hash of the design).
- **QSS**: the font family/size and the radii become template slots. The roundness slider scales each rule's radius
  from today's value. 1.0 = exactly today.
- **Glass**:
  - strength scales the alpha of the `glass*` colours;
  - blur and style go to `GlassBackdrop.attach` (re-attach on change);
  - Solid paints the panel colour with no see-through.
- **Layout**:
  - Mirror moves the two rail `QToolBar`s between `LeftToolBarArea` and `RightToolBarArea` and flips every panel's
    side (`set_panel_side`). The tray dock's fixed "right" becomes "the tray rail's side", and `_same_column` keeps
    working;
  - spacing changes `floatpanel` MARGIN/GAP, which become settable, then re-places the cards;
  - icon size goes to the rail's `setIconSize`;
  - tool names reuse `store.rail_labels`.
- **`MainWindow.set_design(design)`** does what `set_theme` does today plus the layout and extras.
  `set_theme("light"|"dark")` keeps working and picks the Light/Dark preset, for old callers and tests.
- **Christmas extras**:
  - snow: soft white flakes falling slowly, drawn on the backdrop layer;
  - lights: small red/green/gold/blue bulbs along the bottom edge of the top bar, slowly twinkling;
  - snow caps: a soft white rim drawn on the top edge of each card, the top bar and the command bar (static, no animation);
  - the gold star before the app name.
- **Rules learned in this app**:
  - no Python `eventFilter` on child widgets (crash at exit), so use Qt attributes;
  - other sessions edit `gui.py` at the same time, so keep edits there small;
  - pictures and tests run on the hidden desktop only;
  - one heavy job at a time on this PC.
- **Tests**:
  - design JSON round trip;
  - clamping and bad-file import;
  - every preset applies in a real window with no error;
  - no `PALETTES[` reads left outside theme/appearance;
  - extras off when motion is off;
  - the readability check;
  - Undo changes restores the earlier design and layout, and removes a copy made meanwhile;
  - the old `theme` setting migrates.
  - Plus hidden-desktop pictures of every preset and of the studio.

## 8. Left to the builder

- The exact colour values of each preset, within the looks in the table.
- How the studio's sections are arranged inside the window.
- Which QSS radii the roundness scales, as long as 1.0 is exactly today.
- The snow amount and the bulb spacing, within the 20 fps / UI-only limits.
