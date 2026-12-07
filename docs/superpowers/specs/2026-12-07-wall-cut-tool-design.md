# Wall Cut tool: draw a shape on a wall, push it in or pull it out

Date: 2026-12-07. Status: APPROVED by the user 2026-12-07 (approach 1 chosen; "smooth" = both; cuts kept on a roof
change).

## Why

The user cuts doors and windows into building walls. Today that takes two tools (draw a Rectangle on the wall or close a
Line shape, then switch to Push/Pull) and two Undo steps; only rectangles and straight-sided shapes can be drawn on a
wall; round design openings are coarse (a round window has 32 sides); and on a busy model each Push/Pull mouse move
takes about 0.45 s (2 frames a second), measured on 30 blocks + an apartment and an office with 91 doors and windows:
about 150 ms remaking every building (`outlines.extrude_buildings` over all of them) and about 300 ms redrawing every
model actor (`gui.render_model`). Pushing a shape past the back of a building makes a broken solid (the recess back pokes
out of the far wall) instead of a hole.

User's words: "cut holes on wall like want to making the door and windows ... make it smooth ... square, circle, curves
and freeroam option for cutting on the wall to pull or push". Asked what "smooth" means, the user chose **both**:
round shapes look round, and drawing and pushing feel live with no lag.

## Goals

- A new **Cut** tool with four shapes: **Square** (rectangle), **Circle**, **Curve**, **Free draw**.
- Draw the shape on a wall; the push starts at once: move the mouse into the wall (a recess) or out of it (a bump),
  click to finish or type a depth. **One Undo step per cut** (draw + push together).
- Pushing all the way to the back opens a **clean hole right through** the building.
- **Live**: while pushing, only the building being cut is remade and redrawn, so a frame costs about the same on a busy
  model as on a lone building (target under 50 ms a frame on the 32-building scene above).
- **Round shapes look round**: circles and curves get more sides as they get bigger; curved sides show no lines.

## Non-goals

- Cutting imported models, scans or design components (doors and windows from the Designs panel are models): only the
  app's own buildings (`Building` + `Solid`) are cut.
- Changing the Designs library's own round openings and frames (their 32/48-sided openings and frame meshes stay).
- A whole-app speed-up of every redraw: the **Make SketchMapper fast** session is working on speed now; this work stays
  inside the Cut tool's (and Push/Pull's) live drag.
- Changing the existing Rectangle-on-a-face, Line and Push/Pull tools' behaviour (they keep working as now).

## Anti-goals (a failure even if it works)

- A reversed face anywhere: recess sides, backs, bumps and tunnel walls all face outwards from the solid.
- A building losing its colours or textures: the building keeps its id, so its per-building wall/roof textures stay.
- A cut that leaves a broken or open solid, or that can't be undone in one Ctrl+Z.
- A live preview that looks different from the result after the click.

## Approaches considered

1. **One new Cut tool (chosen by the user).** One tool, four shapes, draw then push in one go, one Undo; the live
   drag redraws only the building being cut. Push/Pull's live face drag gets the same speed-up.
2. Teach the existing Rectangle, Circle and Curve tools (and a new Freehand) to draw on walls, then Push/Pull as now.
   SketchUp's way, but two steps and two Undo steps, and Circle / Curve would get a second meaning (today they make a
   round building and bend a whole wall).
3. Speed up the whole app (cache each building's triangles, redraw only what changed). Helps every tool, but bigger
   and collides with the speed session running now.

## How it works for the user

**Picking the tool.** Cut is on the tool rail and in the tools list with key **U** (free today). While Cut is the tool,
a small glass chip row shows at the top of the free view area: `Square · Circle · Curve · Free draw`, the current one
lit. Click a chip to switch; **Tab** cycles them while no shape is under way. The last shape is remembered (setting).

**Drawing** (all on the face under the first click, in that face's plane; snapping as elsewhere):

- **Square**: click a corner, click the opposite corner, or type `width,height`. Shift keeps it square.
- **Circle**: click the centre, move out, click, or type the radius.
- **Curve**: click points round the opening; the outline runs through them as one smooth closed curve. Press **L**
  before a click to make the next side straight (the flat bottom of an arched window), **A** to curve again (the same
  A / L the Polygon tool uses). Click the first point (or Enter) to close.
- **Free draw**: hold the left button and draw like a pencil; let go to close the shape back to its start. The line is
  smoothed (jitter dropped). Clicking instead of dragging places corners; click the first point to close.

A cyan preview follows the mouse while drawing, with its size (as the Rectangle on a face does today).

**Pushing.** As soon as the shape closes, the push starts with no extra click: moving the mouse along the face's
normal pushes in (negative) or pulls out (positive), shown live in the building's own colours and textures, with the
depth in the status chip. Then:

- click: done (one Undo step);
- type a depth + Enter: exactly that, in the drag's direction (minus turns it), as Push/Pull does;
- push to the back: the depth snaps to the back face and the preview shows the hole through; type `through` (or `t`)
  for the same;
- click without moving: the shape is kept as its own face on the wall (as today's Rectangle on a face), to Push/Pull
  later;
- double-click to close a shape: uses the last depth again (many windows of the same depth quickly);
- Esc: drops the shape; nothing changes and no Undo step is made.

## Geometry rules

- **Round shapes**: arcs and circles use sides about 4 cm long, at least 48 and at most 144 sides for a full circle
  (`modeling.arc_steps`-style helper with a length rule). Curved sides fold by less than the Soften angle, so
  `solid_edge_lines` draws no lines on them; the rim where the opening meets the wall keeps its line.
- **Curve**: a closed centripetal Catmull-Rom curve through the clicked points, straight where L was pressed, sampled by
  the same side-length rule.
- **Free draw**: points kept when at least ~2 cm apart on the wall, then smoothed (two Chaikin passes) and simplified
  (Douglas-Peucker, ~5 mm); a self-crossing outline is cleaned with `buffer(0)` and the largest piece kept, with a hint.
- **Shape on the face**: like `Solid.draw_on_face`, a shape running past the face's edge is cut to the face. A shape
  that touches the bottom edge of a wall at the building's base keeps a 2 cm sill (as the Designs doors' threshold), so
  the footprint never notches.
- **In / out**: `Solid.push_pull` on the new face (negative = recess, positive = bump).
- **Through**: the thickness behind the shape is found along the face's inward normal. When the push reaches it, the
  back face is cut with the same outline (projected along the normal onto the back plane) and the recess becomes a
  tunnel: its walls join the front and back hole outlines; nothing else changes. If the back is not one flat face
  that holds the whole outline (an edge or another face is in the way), the push stops 2 cm short and the hint says
  why. The result must be closed (`is_closed`) with volume = before − area × thickness (parallel back) and every face
  facing outwards.
- One project method does the whole cut (draw + push or through) inside one `_face_edit` with one checkpoint.
- **Where a cut may go** (builder's call): in / out works wherever `push_pull` succeeds, on walls and on roofs (a shape
  running onto a side corner makes a corner notch, as Push/Pull does). **Through** only on walls, only when the outline
  leaves at least 2 cm of wall all round (the sill rule at the base still applies) and the back is one flat face that
  holds the whole outline; otherwise the push stops 2 cm short and the hint says why. A Solid stays one body: a
  through cut that would split the building is refused.

## Cut sides look like the wall (builder's call)

Today any face looking up counts as roof (`Solid.roof_faces`, ROOF_NZ 0.3), so the lower half of a round hole, a
square sill, a tunnel floor and the top of a pulled-out bump would get the roof colour or texture, and a bump's top would
lower the building's eave (`heights()` gives roof_z 3.0 instead of 6.0 for a bump at 3 m). Rule: **every face a Cut
makes looks like the face it was cut from** (a wall cut stays wall, as SketchUp keeps the pushed face's material), and
never moves the eave.

How: each cut leaves a small record on the solid, a **cut zone** (the outline in 3D, the face's normal, the depth range,
in / out / through, and the cut face's kind). `Solid.roof_faces` treats a face lying inside a zone (its middle within
the outline's prism over the zone's depth range, 1 mm tolerance) as the zone's kind, so colours, textures, the Paint
Bucket and `heights()` all follow one rule. Zones are kept by `copy`, `to_dict` / `from_dict` (an optional list: older
files open as before), `transformed` (move, turn, mirror), `scaled_z` (Height) and every face edit after the cut
(`_face_edit` carries them from the old solid to the new). Make block drops them with the face edits, as it drops
everything else.

## Cuts stay when the roof changes (user's choice)

The user chose **keep the cuts**. Giving a building a roof from Designs (`designs.apply_roof`, the only place that
remakes a building's solid from its footprint) cuts the Designs doors and windows back in first (as now), then every
cut zone of the old solid, in the order they were made, with the same outline, depth and kind (in / out / through).
A cut that no longer lands on a face (it was on the old roof, or the new roof covers it) is left out, and the status
line says how many came back and how many could not. Undo brings the old roof and all the cuts back in one step.
Make block still drops everything, cuts included (that is what it is for).

## Live preview on busy buildings (builder's call)

Measured: `push_pull` + triangles on a lone 10 × 8 m block with a 100-sided circle is about 77 ms a frame; on a building
with 88 window recesses (the ready office) about 420 ms. So the preview never runs `push_pull` per frame: when the shape
closes, the building's triangles are made once and kept, without the face being cut; each frame then adds only the
cut's own pieces (the face minus the outline, the sides, the back, or the back face's hole for a through cut), a few
ms whatever the building. On click the real cut runs once (up to about half a second on a building like the office,
once). A test checks the preview covers the same surfaces as the result (area per kind within 1 %).

## Live drag (speed)

- While pushing, only the one building is redrawn (see "Live preview on busy buildings"), with that building's own
  colours and textures, as temporary actors. The building's normal surfaces are hidden for the drag; everything else
  in the view is left alone.
- On click, the real project change happens once (one checkpoint, one rebuild, one full redraw), and the temporary
  actors go.
- Push/Pull's face drag on a shaped building gets the "only that building redrawn" part (today it rebuilds every
  building and redraws every model each move); it still runs `push_pull` per frame, so it is as quick as that one
  building allows.
- Hiding the building at the start may cost one full redraw on a busy model; the builder may rebuild only the
  building surfaces instead if that is cleaner.

## Checks

- Pure tests (no window): each shape's outline (round enough, closed, counter-clockwise in the face's axes), cuts in /
  out / through on a block, a 16-sided building and a shaped building, sill rule, refusal cases, one Undo / Redo,
  save and open, textures kept (same building id, per-building textures still applied), all faces outward and closed;
  cut sides are wall kind and the eave stays; zones follow move / turn / mirror / Height; a Designs roof brings the
  cuts back (and reports the ones that can't come back); Make block drops them.
- Window tests offscreen (QT_QPA_PLATFORM=offscreen): tool, chip row, Tab, typed values, Esc leaves no Undo step,
  click-without-move keeps the face, live drag draws only the cut building (count of remade buildings / timings).
- A self-test check in `selftest_more.py` driven on the hidden desktop, and pictures of each shape cut in and pulled out
  (and a hole through) from the hidden desktop for the user. Full pytest must pass.

## Left to the builder

- Module layout (a new `ui/cuttools.py` mixin + pure `wallcut.py`, following `facetools.py` / `sketchup_tools.py`).
- How the chip row is drawn (reuse the glass card styling), icon for the rail.
- The exact snap distance to the back face (pixels or metres) and the double-click timing (reuse `_clicked_again`).
- Coordinating with the speed session before touching `render_model` or `project._rebuild`.
