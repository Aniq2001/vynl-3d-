# PostTerra SketchMapper: Design studio (own designs + preset themes)

Date: 2026-12-05 · Status: draft for approval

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
   - **Colours**: accent, text, muted text, panel/glass tint, window background (`backdrop`) and its 4 colour blobs, the
     3D view background (bottom/top), and the 3D ground colour. Every other palette entry is derived from these and the
     base (hover, soft accent and glass edges are computed, not picked).
   - **Glass**:
     - strength (how see-through, 0–100 %);
     - blur amount;
     - style: *Liquid* (today's side cards), *Frosted* (flatter), or *Solid* (no see-through: a flat panel colour,
       also the fast choice for slow PCs).
   - **Shape**: roundness (one slider that scales every corner radius: cards, dialogs, buttons, fields, menus).
   - **Text**: font family (from the installed fonts) and size (8–12 pt).
   - **Layout switches**:
     - side panels left/right swapped;
     - tool rail on the left or right (the tray rail goes to the other side);
     - card spacing (margin and gap: compact / normal / roomy);
     - rail icon size (small / normal / large);
     - tool names under icons on/off.
   - **Extras** (any design can turn these on):
     - falling snow;
     - a string of twinkling lights along the top bar;
     - snowy ground in the 3D view.
2. **Preset themes**, ready to pick and locked against change. The first change to a preset makes a copy in *My
   designs* automatically, e.g. "Christmas (my copy)". The presets:

   | Preset | Look |
   |---|---|
   | **Light** | exactly today's light theme |
   | **Dark** | exactly today's dark theme |
   | **Christmas** | dark base; deep pine green panels, red accent, gold highlights; red/green/gold/white blobs; snow, lights and snowy ground on; a small gold star before the app name |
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
   - Buttons: Save · Save as new… · Rename · Duplicate · Delete · Export… · Import… · Reset (back to the preset it came
     from).
   - Close keeps the design that is showing; **Cancel** puts back the design that was showing when the window opened.
   - A **readability warning** appears when text and panel colours are too close (contrast below 4.5 : 1). It warns and
     does not block.
4. **Ways in**:
   - The top bar's sun/moon button becomes a **design picker**: a glass popup with every preset and own design as
     swatches, and *Customize design…* at the bottom.
   - ☰ › View › *Design…* opens the studio.
5. **Saved and shared**:
   - Own designs are kept as JSON files in `app_data_dir()/designs/`.
   - The chosen design's name is kept in settings, and the app starts with it.
   - Export / Import uses a single `.ptdesign` file (JSON) to pass a design to another PC. Import ignores unknown keys,
     clamps values into range, and refuses a file that isn't a design, with a plain message.

## 4. Non-goals

- Dragging bars, rails or panels to any place (option B, not picked).
- Colours per single widget, own icon packs or uploaded pictures, sounds.
- Changing the colours of the user's models, stickers or materials.
- The Windows file Open/Save boxes (they stay native).

## 5. Anti-goals (a failure even if it "works")

- Modelling gets slower. Extras must cost nothing in the 3D view:
  - snow and lights draw only in the window frame (top bar, rails, around the cards) and behind dialogs, never over the
    3D view;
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
  - the rail side moves the two `QToolBar`s between `LeftToolBarArea` and `RightToolBarArea`;
  - the panel swap reuses `swap_panels`;
  - spacing changes `floatpanel` MARGIN/GAP, which become settable, then re-places the cards;
  - icon size goes to the rail's `setIconSize`;
  - tool names reuse `store.rail_labels`.
- **`MainWindow.set_design(design)`** does what `set_theme` does today plus the layout and extras.
  `set_theme("light"|"dark")` keeps working and picks the Light/Dark preset, for old callers and tests.
- **Christmas extras**:
  - snow: soft white flakes falling slowly, drawn on the backdrop layer;
  - lights: small red/green/gold/blue bulbs along the bottom edge of the top bar, slowly twinkling;
  - snowy ground: the 3D ground colour turns near-white with a light blue grid;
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
  - Cancel restores the earlier design;
  - the old `theme` setting migrates.
  - Plus hidden-desktop pictures of every preset and of the studio.

## 8. Left to the builder

- The exact colour values of each preset, within the looks in the table.
- How the studio's sections are arranged inside the window.
- Which QSS radii the roundness scales, as long as 1.0 is exactly today.
- The snow amount and the bulb spacing, within the 20 fps / frame-only limits.
