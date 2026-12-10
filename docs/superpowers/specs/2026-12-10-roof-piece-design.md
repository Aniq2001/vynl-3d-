# Roof as a separate piece + roof tools — design (12-10)

## Why

The user, word for word: "can you make the roof separate from wall or building or something so it easy for user make
a roodf. i also want you to make the tools for make the roofs by manual method". Their screenshot was a box house with
a red gable roof, taken with the Offset tool on. Today a building is one closed shape. Its "roof" is just the faces
that look up, and nothing remembers what roof it has. So a click selects the whole building, a roof can't hang past
the walls, and changing the slope means applying a roof design again, which rebuilds the whole building from its
footprint.

Decisions made with the user on 12-10:
- **A: the roof is a separate piece sitting on the walls, like a lid.** They turned down B: the roof stays joined to
  the walls and is only remembered as "the roof".
- They approved the tools in `roof-design-proposal.md` in the side-session notes: Select a roof, a Roof tool with type
  chips and drag handles, Draw a ridge and lift it, and Line / Move / Push/Pull still working on the roof.

## Goals

- A building can have **one roof piece**. You can select it, change it, replace it or delete it, and its walls don't
  change.
- **Roof tool** (rail button, key **Shift+R**) with chips Flat · Shed · Gable · Hip · Pyramid · Mansard · Gambrel ·
  Butterfly · Saw-tooth · Draw:
  - Click a building and it gets that roof.
  - Drag handles on the roof: drag the ridge up or down to set the ridge height (the slope follows); drag it
    sideways to move the ridge off the middle; drag an eaves edge outwards to set the overhang.
  - Typed values. Tab picks the next type, and a button turns the ridge the other way.
- **Draw**: click a ridge line over the walls (one click = a peak, two = a straight ridge, more = a bent ridge, for
  example along an L-shaped house), then lift it with the mouse or type the height. Slopes run from the top of every
  wall up to the ridge. A ridge end on a wall makes a gable; a ridge end inside the walls makes a hip.
- **Select**: clicking a roof piece selects just the roof (highlight + labels: type, pitch, ridge height, overhang).
  Delete removes it, and the walls are left with a flat top.
- Line, Move (edge / point), Push/Pull, Offset, Cut and Paint work on a roof piece's faces.
- Roof designs in the Designs panel (and `designs.apply_roof`) and ready buildings (`design_buildings.place_building`)
  make roof pieces.
- Each change is **one undo step**. Undo, Redo, Save and Open keep the roof piece. Move, Rotate, Scale, copies and
  groups carry it with its building.
- Every face of a roof piece faces outwards, and every roof piece is a closed solid.

## Non-goals

- A true straight-skeleton hip roof on any footprint. The roof types keep using the footprint's turned bounding
  rectangle, as `designs.roof_facets` does now. Draw covers other shapes.
- Dormers, gutters, roof windows as designs. Follow Me already does eaves and gutters, and Cut can cut a roof window.
- Different pitches typed per side. Moving the ridge sideways gives the uneven gable.
- A separate roof material UI: the existing Roof colour, Surface material "Roof" and Paint already colour roofs.

## Anti-goals (a failure even if it "works")

- Changing the walls when the roof changes: wall faces, Push/Pull edits, doors and windows, Cut openings
  (`CutZone`s), wall colours and wall textures all stay.
- Reversed faces, or a roof piece that isn't closed.
- Surprise changes to tools people already use. The Eraser still deletes the whole building, even when you click
  its roof. Push/Pull on a plain block's top still changes the building's height.
- Silently changing old projects on Open. Old joined roofs stay as they are until a roof tool is used on them.
- A window popping up on the user's screen during checks: real-window checks and pictures run on a hidden desktop.

## Constraints

- Python 3.13 / PySide6 / PyVista. Pure geometry goes in new modules: `roofs.py`, plus `Solid.from_layers` in
  `solid.py`. The UI goes in a new mixin `ui/rooftools.py`. Edits to shared files (`gui.py`, `project.py`,
  `outlines.py`, `designs.py`, `design_buildings.py`, `design_church.py`) are small, anchored and complete on their
  own, because other sessions edit the same folder and an auto-sync job commits about every 5 minutes. Re-read a file
  before editing it.
- Many files use CRLF line endings: use the Edit tool, never `sed -i`. Bash heredocs lose backslashes.
- Offscreen pytest can't pick in 3D, so window checks that click in the view go in `selftest_more.py` and run on the
  hidden desktop (`hidden_desktop.py`).
- Test windows are closed, never `deleteLater`'d. Use `shiboken6.delete` where `tests/test_ui_cut.py` does.
- This is a 16 GB PC: one heavy job at a time, and the full suite (~9 min) runs in the background.
- The SketchUp-tools session (12-10 spec `2026-12-10-sketchup-tools-extensions-design.md`) is adding Solid Tools and
  Round Corner on buildings' solids at the same time. They will need to know about the roof piece: leave them a note
  in the side-session notes when the data model lands.

## Approaches (how the piece is kept)

| | Approach | Trade-off |
|---|---|---|
| **1** | **A roof piece that remembers its type and settings and is rebuilt from them; hand edits turn it into a "hand-made" piece that keeps its faces** | Settings can always be changed by one number; one more thing to save |
| 2 | A roof piece of plain faces only | Simple, but changing the slope later means re-editing faces by hand |
| 3 | The roof as its own building in the list | Move / Eraser / layers would treat it apart from its walls; exports would count two buildings |

**Picked: 1** (approved with the design).

## Design

### Data

- `roofs.RoofSpec` (frozen dataclass) holds:
  - `kind`: flat, shed, gable, hip, pyramid, mansard, gambrel, butterfly, sawtooth, spire, drawn or custom
  - `rise`: ridge height above the eaves, m; for a shed, the rise across it; for a butterfly, how high its sides rise
    over the valley
  - mansard / gambrel: `rise` is the total height; the steep lower pitch is `extra["lower"]` (70° / 60°), and the
    upper slope follows from what is left of the rise
  - `shift`: the ridge moved across, m
  - `turn`: False = ridge along the long side, True = across
  - `overhang`: eaves, m
  - `thickness`: m
  - `spacing`: saw-tooth bay
  - `parapet`: flat roof, m, 0 = none
  - `ridge`: Draw: list of (x, y, z) points
  - `extra`: dict, for example the spire's settings
  - `from_kind`: for custom, what it was before the hand edit
- **Pitch vs ridge height**: `rise` is the stored value. Pitch is shown and typed, and converted with the half-width
  across the ridge (`rise = tan(pitch) * half width`).
- `roofs.RoofPiece` (frozen) = `spec` + `solid` (a `Solid`) + `fit` = (walls' top outline as WKB, eave z) it was built
  on.
- `outlines.Building` gets a new field `roof: RoofPiece | None = None`. `b.solid` / `b.polygon` / `b.base_z` /
  `b.roof_z` stay the **walls**: `roof_z` = the walls' top = the eaves. `b.top_z` = the highest point of walls and roof
  together. `b.height` stays the walls' height.
- Defaults (my call): thickness 0.2 m, overhang 0.4 m for pitched roofs, 0.3 m for a flat slab, 0 when there is a
  parapet. Pitch 30° (25° hip, 10° shed, 10° butterfly, as the designs now).

### Making a piece (`roofs.py`, no Qt)

- **The walls' top**: the union of up-facing faces of the walls at their top height (within 1 cm), else `b.polygon`.
  That outline is F, and its height is the eave z.
- **Underside facets** over F, `[(2D polygon, plane)]`:
  - Types: reuse `designs.roof_facets` geometry with the planes **through the wall line at the eave** (that is the
    underside). Add `shift` (the ridge line moves across) and `turn` (the rectangle's axes swap). `rise` sets the
    slope.
  - Spire: `design_gothic.spire_roof_facets`.
  - Drawn: see Draw below.
- **Overhang**: the region O = F grown by `overhang` with mitred corners. Each facet that touches F's edge is carried
  on outwards over the strip beyond that edge (the same plane, so a rake overhang keeps its slope).
- **`Solid.from_layers(O, top_facets, bottom_facets)`** (new, in `solid.py`, next to `from_facets` and in its style):
  a closed solid between two piecewise-planar surfaces over O.
  - Top = underside + thickness (vertical thickness = thickness / cos pitch, so it is the true slab thickness).
  - Bottom = the eave plane over F (the piece sits on the walls) and the underside planes over the overhang strips
    (a sloping soffit).
  - Vertical faces go where neighbouring cells differ, on top or bottom: the outer edge (fascia, barge boards); the
    step along a gable wall from the eave up to the underside (**the gable triangle**, flush with the wall below);
    and parapets.
  - Ends with `Solid._cleaned` + `merged_coplanar`, like `from_facets`.
- **Face kinds** of a piece: ROOF, except vertical faces that stand on F's outline or are taller than
  max(0.5 m, 2 × thickness). Those are WALL: gable triangles and parapets take the **walls' colour and texture**,
  because `building_textures[bid]["walls"]` applies to WALL triangles of that building.
- **Flat**: slab (eave to eave + thickness) over O. With `parapet` > 0: a ring of parapet walls (0.2 m thick) on the
  slab's edge, outer face flush with the walls, and overhang forced to 0.
- **Spire**: `from_facets`-style attic with no overhang, as today's spire design.

### Draw (a roof by hand)

- The clicks are ridge points over F (xy, snapped like the other tools). A point within 0.3 m of a wall line goes
  onto it, which makes a gable end there.
- One point is a peak. Two or more points make a polyline (no loops).
- **Regions**: every outline vertex of F is joined to its nearest ridge point (a corner joins to the nearer end of
  the ridge; ridge points on the outline split that edge). The pieces between two neighbouring joins, the wall edge
  and the ridge path between them are the roof's regions.
- Each region with its corners at known heights is triangulated (`shapely.constrained_delaunay_triangles`) and
  becomes underside facets; coplanar ones merge.
- **Checks**: regions must not overlap or fall outside F, and every ridge point must lie inside F (or on it).
  Otherwise FaceError with a sentence such as "Draw the ridge inside the walls, without crossing itself".
- Ridge height = the lifted z. Every ridge point lifts together, so a bent ridge is level; Move can raise one point
  afterwards (and the roof becomes hand-made).

### Old joined roofs and hand edits

- `roofs.split_at(solid, z) -> (walls Solid, roof Solid | None)`:
  1. `Solid.cut_walls(z)`, then keep the faces wholly below or wholly above z.
  2. Close each part's open boundary loops at z with flat faces (up for the walls, down for the roof).
  3. Both parts must come out closed, or FaceError: "This roof can't be lifted off its walls; pick a roof type to put
     a new one on."
  4. Nothing above z: roof None.
- The first time any roof-piece action touches a building with a joined shaped roof (Roof tool click, Select-roof +
  Delete, a type chip), it is split at its eave (`b.roof_z`) **in the same undo step**. The upper part becomes a
  `custom` piece, so it looks the same.
- In Select, clicking the roof of an old joined building selects the building as before. The hint says the Roof tool
  makes the roof a piece of its own.
- **Hand edits** on a piece's faces (Line split, Move edge/point, Push/Pull face, Offset) edit `roof.solid` and turn
  the spec into `custom` (`from_kind` remembered). Picking a type again rebuilds it from settings. A Cut does **not**
  make it custom (call 6 below).
- **Cuts in a roof piece** (Cut on a roof face) are `CutZone`s on the roof's solid. When the piece is rebuilt from
  settings, `wallcut.recut` puts them back where they still fit, and the hint says how many came back, as Cut does for
  walls now.

### When the walls change

- `Project._rebuild()` first refits roofs. A building whose roof `fit` (outline, eave) no longer matches its walls'
  top:
  - parametric piece: rebuilt on the new top;
  - custom piece: moved up or down by the eave change, and left alone if the outline changed (it is the user's
    shape).
  - This one place covers set_height, Push/Pull of walls, Scale, Curve, and the other wall changes.
- `_transform_building` (Move / Rotate / Scale / mirror) transforms `roof.solid` and its `fit` with the walls, so no
  rebuild is needed.

### Project API (`project.py`, each one undo step, building keeps id / colours / textures / stickers)

- `set_roof(bid, spec)`: new or replaced piece; splits an old joined roof first.
- `change_roof(bid, checkpoint=True, base=None, **settings)`: drags pass `base` (building_pose) like Push/Pull.
- `delete_roof(bid)`.
- `roof_face_edit(bid, fn)`: like `_face_edit` but on the roof's solid; makes it custom.
- Saving: `_building_row` adds `"roof": {"spec": {...}, "solid": solid.to_dict(), "fit": [wkt, z]}`. Open uses the
  saved solid as it is (never rebuilds on open).

### Drawing, picking and exports

- `BuildingMesh` gets `parts` (0 walls, 1 roof). `extrude_buildings` adds the roof piece's triangles with the
  building's id and the piece's face kinds. Every exporter that reads `building_mesh` (GDB, SLPK, KMZ, OBJ, DAE, SKP)
  then carries the roof with no change.
- Surface objects carry `roof_part` flags per triangle, so `_model_hit` / `_face_under` know a roof face was hit.
  Faces are looked up in `roof.solid` there.
- Exporters or tools that read `b.solid` directly: `export.py` 3D DXF outlines, `communitytools` share,
  `groups.py` hash / bounds, `designs.snap_to_ridge` (crosses onto ridges), `surface_kind_at` (Paint),
  `_outline_polylines` (lines drawn on buildings). Each must include or prefer the roof piece. The plan lists each
  one.

### UI (`ui/rooftools.py`, a mixin like `ui/cuttools.py`)

- **Roof tool**:
  - `TOOLS` entry `("roof", "Roof", "Shift+R", tip)`, on the rail after Cut. Its icon is our own.
  - A glass chip row over the view (like `CutChips`) for the types, and beside it a small value bar: Pitch °,
    Ridge m, Overhang m, Thickness m, Parapet m (flat only), Turn ridge button.
  - Click a building and it gets the lit type (one undo step). That building is then "the roof being edited":
    handles appear on it, and the value bar shows its settings.
  - Handles: the ridge line (or peak, or a shed's high edge) and the eaves edges, drawn as lines + dots. The grab
    distance is 8 px.
  - Ridge: the first 6 px of mouse movement decide the direction (as `_choose_roof_edge` does for flat roofs): up or
    down sets the rise, across sets the shift. Eaves edge: out or in sets the overhang.
  - Drags are live (`LiveBuilding` mixin pattern) and are one `change_roof` at release. After a drag, a typed value
    makes it exact: `30°` / `30d` pitch, a plain number for the dragged quantity.
  - Tab: the next type for the roof being edited. Delete: removes it. Esc: stops editing.
- **Draw chip**: click ridge points on top of the walls (preview line at eave z), press Enter or double-click to
  finish (one click + Enter = peak). Then move the mouse up for the height (live), and click or type it.
- **Select**: clicking a roof-piece face selects the roof:
  - `selected_roof = bid`; the building's list row is selected too.
  - Highlight only the roof's edges, with labels: type, pitch °, ridge height above the eaves, overhang.
  - The value bar shows, so the settings can be typed without switching tools.
  - Delete deletes the roof only. Clicking a wall selects the whole building as now.
- Hints, the right-click menu ("Delete roof", "Roof tool…"), Find a tool, README and the welcome tour's tool list get
  the new tool.

### Testing

- `tests/test_roofs.py` (pure):
  - every kind is closed, faces outwards and has volume > 0;
  - rise, shift, turn, overhang and thickness show in the geometry;
  - gable triangles are WALL;
  - Draw: peak, straight ridge (gable and hip ends) and L ridge; bad ridges are refused;
  - `split_at` on every design roof built the old way.
- `tests/test_project_roofs.py`:
  - set / change / delete are one undo step each, and redo works;
  - save → open round trip;
  - walls' faces, `CutZone`s, colours and textures are unchanged;
  - move / rotate / scale carry the roof; wall height change refits it;
  - an old joined roof is split; hand edit → custom → type again;
  - roof cuts come back after a rebuild.
- Existing tests that read `apply_roof(...).solid` as a joined building (`test_designs`, `test_design_gothic`,
  `test_design_church`, `test_project_cut`, `test_steep_roofs`, `test_ornament`, `test_design_materials`,
  `test_preset_use`, `test_wallcut_preview`, `test_window_speed`) are updated to the new shape (walls `solid` +
  `roof`), keeping what each one checks.
- `tests/test_ui_roofs.py` (offscreen): the tool in TOOLS / rail / key, chips, Tab, the value bar, typed values, and
  the Select roof → Delete path through the project.
- `selftest_more.check_roof_tool_*` (hidden desktop): a real click on a building gives a gable; a ridge drag raises
  it; an eaves drag gives an overhang; Draw a hip; select the roof and Delete it.
- Pictures for the user, taken on the hidden desktop: the Roof tool chips + handles on a house, an overhang, a drawn
  L roof, a selected roof with labels.

## Calls made after the builder check (12-10, mine; the user can overrule)

1. **Where an old joined roof is split.**
   - The split height is the foot of the lowest *sloping* roof face that is open to the sky (not `b.roof_z`, which
     can be a podium's flat top).
   - No sloping roof face: nothing is lifted off. The building stays whole, and a new piece goes on the walls' top F,
     which is the highest up-facing level (a tower's top, not its podium).
   - The part above the split must be one roof. If it holds vertical faces taller than 0.5 m whose foot is above the
     split plane and not on its outline (the walls of a higher block standing on a lower roof), the split is refused:
     "This building has walls above its lowest roof, so the roof tools can't lift that roof off. Use Push/Pull and
     Line on it, or pick a roof type to put a new roof on its top."
   - `roofs.split_at(solid)` works the height out itself; the tests cover a design gable, a podium + gabled tower,
     an Auto 3D stepped roof and a parapet roof.
2. **When an old roof can't be split and the user picks a type**, it does what applying a roof design does today:
   - the walls become a block up to the eave, with the doors, windows, traced ornaments and Cut shapes cut in again
     (`openings_on` + `cut_openings` + `wallcut.recut`), and the new piece goes on top;
   - it is one undo step, and the hint says other wall edits were lost and that Undo brings them back;
   - a type chip is therefore never stuck in a loop.
3. **When a roof can't be refitted after a wall change**, the wall change always goes ahead.
   - Refit never raises: on FaceError the roof is kept as it was, turned `custom`, and moved with the eave.
   - The project notes it (`last_roof_note`) and the window shows it as a hint: "The roof no longer fits the walls,
     so it stays as it was. Pick a roof type to fit it again."
   - Refit runs inside the same change (in `_rebuild`, before the mesh is made). Drags work from `base`, so each step
     starts from the roof before the drag.
4. **Doors, windows, traced ornaments and Cut shapes on gable ends work as today**, anywhere on the gable end:
   - in the triangle (the roof piece), below it (the walls), or across the eave line (cut into both pieces, each with
     its part of the outline and the same depth);
   - `designs.wall_frame` / `opening_place` / `cut_opening`, `ornament.place` and the Cut tool find the face in either
     piece;
   - after a roof rebuild, openings that touch the roof piece (from `openings_on` and the roof's `CutZone`s) are cut
     again where they still fit, and the hint says how many came back.
5. **Push/Pull on a roof face standing flush on a wall** (a gable triangle, a flat slab's edge with no overhang, a
   parapet's outer face) does what it does today. It pushes that wall, and the roof goes with it: a parametric roof
   refits; on a hand-made roof the flush face is pushed by the same distance. Push/Pull on any other roof face is a
   roof edit. Move and Offset on a roof face are always roof edits.
6. **Handles and the value bar work only on roofs built from settings.**
   - On a hand-made roof the bar says "Hand-made roof · pick a type to start again from settings (your hand edits will
     go)", and the type chips are the way back.
   - A Cut in a roof is a `CutZone` on the roof's solid, put back after each rebuild (call 4), so a roof window does not
     freeze the roof's settings.
7. **Shared presets (`.ptpreset`) carry each roof joined back onto its building**, as one solid like today
   (`roofs.joined(walls, roof)`: the walls' top and the roof's bottom over F are removed and the rest is welded;
   if that doesn't come out closed, the two closed shells go in one solid).
   - The preset format, `presets._check_building` and the community review job stay as they are, so nothing needs
     redeploying.
   - A building from a preset arrives with a joined roof that the roof tools split as in call 1.

## Left to the builder

- Exact chip / bar layout and icon.
- Handle drawing style.
- How the snapping tolerances feel.
- How `from_layers` is split into helpers.
- Which old tests change and how, as long as each keeps checking what it checked.
