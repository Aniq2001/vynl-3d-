# Level snap for Push/Pull and Move (SketchUp inference along the drag) — design, 17 Dec 2026

## Why

Tester feedback: "Being able to snap push/pull or move object following other surface level."

Their video (PostTerra): Push/Pull on a wall face of Building #1, trying to make it flush with Building #2. The cursor
stays on the face; they nudge 1.50 → 0.50 → 0.10 → 0.01 → 0.02 m, zoom in, undo, and never get flush (a thin sliver
stays between the two edges).

Example video (SketchUp 2024): Push/Pull on the top of a box under an eave. While dragging, the cursor goes over an
endpoint of the eave: a green dot, an "Endpoint" tag and a dotted line from that point appear, the face jumps to that
point's level and the distance reads `1.18 m` (no `~`). Release keeps it exact.

Goal: make faces, edges and whole items line up exactly with other geometry without measuring the gap.

## Today

* Push/Pull (`ui/facetools.py` `_face_drag_update`, and the `wall` / `roof` kinds in `gui._drag_update`): the distance
  is `line_ray_param(pos, dir, ray)` rounded to the grid step. Nothing looks at what is under the cursor.
* Move near an edge / corner of a shaped building (`kind == "edge"`): raises it straight up, same distance rule.
* Move of items (`kind == "move"`): unlocked = horizontal with 2D inference (`_infer_move_snap`); arrow-key lock =
  `_locked_move` along X / Y / Z; models in Free 3D: Alt = vertical, plus a pick-onto-surface snap
  (`_freemove_pick_other_surface`).
* The 3D pinpoint engine (`pinpoint3d.py`, `ui/pinpoint_tools.py` `pinpoint_pick_3d`) already finds Endpoint /
  Midpoint / Intersection / Center / On Edge / On Face / Guide points across all buildings, roofs and models, with a
  screen-space dot + tag overlay. Its hover is turned off while `self._drag` is set.
* Pulling a flat roof's side already has a one-off magnet (`ROOF_EDGE_SNAP`: stops at the next block's wall).

## Approaches considered

1. **Point to snap only** (SketchUp's rule): during a drag along a line, the point under the cursor (from the pinpoint
   engine) is projected onto the drag line. Exactly the example video; but the tester kept the cursor on the face, so
   on its own it would not have helped them.
2. **Magnet only**: the dragged face snaps when it comes near the level of a parallel face. Helps the tester's way of
   working, but cannot reach a level given only by a point or an edge (the eave corner in the example).
3. **Both** (chosen): point-to-snap as the main rule, plus a magnet for parallel faces. Owner approved this.

## What the user gets

### A. Point to snap (every drag that runs along one line)

Applies to:

* Push/Pull of a face (shaped buildings, roof pieces, free roofs, vertical/angled roof pushes, Ctrl copy), and the
  simple box `wall` and `roof` (height) drags.
* Move near an edge or corner (raise / lower an edge or point). *Later (PR #23 merge with main):* main's
  `ui/edge_drags.py` moves edges and corners any way and snaps them onto a point under the mouse itself
  (`_edge_meets`), so the level snap stands aside for `kind == "edge"`; the tester's case (an edge raised to a
  neighbour's level) is done by that snap.
* Move of buildings / models / groups locked to one axis with an arrow key, and Free 3D model moves with Alt (vertical).

While dragging, if the cursor is over a pinpoint target (endpoint, midpoint, intersection, center, guide point, on
edge, on face) of any visible geometry, the drag distance becomes the target's level along the drag line:
`t = dot(target − pos, dir) / dot(dir, dir)` (pos = the pressed point, dir = the drag direction). So:

* pointing at a corner makes the face / edge / grabbed point level with that corner;
* pointing at a face parallel to the dragged face makes them exactly flush (every point of it gives the same `t`).

Which targets count (so the grid step is not lost whenever the cursor is over anything):

* Points (endpoint, midpoint, intersection, center, guide point) always count.
* **On Edge** counts only when the edge is at more than 60° to the drag line (it then gives a near-constant level); an
  edge running along the drag line (a pushed wall's side-wall edges) is not a target.
* **On Face** counts only when the face is parallel to the dragged face (normal within 1° of the drag line, either way
  round): it then gives one exact level (flush). Other faces are not targets.
* **The cursor on the dragged face itself, or on the moving items, is "no target"** (the pick does not look through
  it), so the magnet (B) applies: this is the tester's way of working. In practice the On Face / On Edge pick skips
  the live preview of the dragged face (its moved position) and the moving items' actors; for a face drag the rest of
  that building's preview still counts.

Shown: the existing pinpoint dot + tag at the target, and a dotted line from the target to its foot on the drag line
(where the dragged face / point now is). Status text, e.g.
`Face pulled out 1.18 m · level with Endpoint (Building #2) · type a distance to make it exact`,
`Edge raised 2.40 m · level with On Face (Building #1)`, `Moved 0.65 m along the blue axis · level with Midpoint`.

### B. Magnet (parallel faces)

When no pinpoint target is under the cursor, and the dragged face (Push/Pull) or any face of the moving items (Move
along an axis / Alt vertical) comes within **8 screen pixels** of the plane of a parallel face elsewhere (normals within
1°, facing the same way or each other), the distance snaps so the two are flush. Status: `… · flush with Building #2`
(and the face's name when we have one, e.g. `East wall`, `Roof`).

Which faces the magnet uses (a whole imported city must not make every flat roof a magnet): only faces **near** the
dragged face / moving items, i.e. a candidate face whose outline, seen along the drag line (projected onto the plane
across it), overlaps or comes within **1 m** of the dragged face's (or moving items') outline. Far-off buildings with
the same roof height do not count. The candidates are gathered once at drag start, stored as faces with their
outlines (not bare levels). When several are within 8 px, the nearest level wins.

### C. Sliding a building flush (unlocked horizontal Move)

Unlocked horizontal Move of buildings / models keeps its 2D inference. Added: when a vertical wall of the moving item
comes within 8 px of a parallel vertical wall of another building (normals within 1°, either way round, near in the
sense of B), the move snaps across that wall so they are flush; the movement along the wall stays free. Status:
`Moved 3.20 m · flush with Building #2`.

With the existing 2D inferences:

* A **point** inference (Endpoint, Midpoint, Intersection, Center) wins; the flush snap does not apply.
* **On Edge / Nearest** do not win: the flush snap applies on top.
* A **direction** inference (red / green axis, Parallel, Perpendicular, Extension, From Point) is kept: the move stays
  on that direction and its distance along it is set so the walls are flush, as long as that direction is within 60°
  of the wall's normal. Otherwise (it runs nearly along the wall) the direction inference wins and there is no flush.

### Rules

* Priority: typed distance > point-to-snap > magnet > grid step.
* The dragged face never snaps to itself; moving items never snap to themselves. For a face drag the rest of the same
  building still counts (a face can be pushed flush with another face of its own building). **The same for raising an
  edge or corner with Move**: only the moved edge / point is left out of the frozen scene, so a ridge point can be
  lifted to the level of its own building's eave.
* **Pulling a flat roof's side out** (`roofedge`) gets point-to-snap too. Its existing gap-closing stop
  (`ROOF_EDGE_SNAP`, 0.35 m to the next block's wall) stays as it is, below point-to-snap and above the new magnet.
* OSNAP off turns A, B and C off (the grid step still applies).
* Release keeps the snapped value exactly; a typed number right after still works as today (it follows the drag's
  sign).
* Hidden geometry and flat ground photos / map plates are not targets (same as pinpoint hover today).

## How (decided)

* **Pure geometry, no Qt** in a new `postterra_sketchmapper/level_snap.py`: the projection of a target onto a drag line,
  collecting parallel-face levels for a direction from the scene, and choosing the magnet level within a tolerance
  given in metres (the caller turns 8 px into metres along the drag line at the pressed point).
* **UI glue** in a new mixin `ui/level_snap_tools.py` on MainWindow: freeze the snap scene at drag start (pinpoint
  `SceneSnap3D` with the moving items hidden, plus the parallel-face levels), call it from each line drag, draw / clear
  the dotted line, add the status suffix. The scene is frozen because Move and edge drags change the project live: the
  normal cache would rebuild every mouse move and snap to the moving geometry.
* Each drag path calls one helper in place of `snap(line_ray_param(...))`; existing behaviour is unchanged when nothing
  snaps. The real paths (checked in the code):
  * Push/Pull face drags run `ui/sketchtools.py` `_face_drag_update` first (the inward carve limit), then
    `ui/facetools.py` `_face_drag_update`. The snapped `t` must feed both, and the carve limit still caps it.
  * Every Move drag (`kind == "move"`) goes through `ui/freemove_tools.py` `_freemove_drag_update` (FreeMoveTools is
    always mixed in): its axis-lock / Alt branch (`free_move_delta` with `axis_lock`) gets A + B, its horizontal
    `_infer_move_snap` branch gets C. `_locked_move` in `ui/sketchup_extras.py` and the horizontal branch in
    `gui._drag_update` are not reached and are left alone.
  * `wall`, `roof` (height) and `edge` drags: `gui._drag_update` / `facetools._face_drag_update`.
* `SceneSnap3D` holds points, edges, centres and guides but no faces; On Face comes from a live VTK pick. So "frozen
  scene" = the `SceneSnap3D` (moving items hidden, a moved edge's own points dropped) plus the magnet's candidate faces,
  both built at drag start; the On Face / On Edge pick is live but skips the preview / moving actors (A).
* Tests: unit tests for `level_snap.py`; offscreen MainWindow tests (like the existing `tests/test_*` suites) for
  Push/Pull to an endpoint of another building, flush with a parallel face (point and magnet), edge raise to a level,
  axis-locked Move to a level, horizontal Move flush with a wall, OSNAP off, and no self-snap.

## Non-goals

* No change to Free 3D unlocked model moves (they already land on surfaces), to Rotate, Scale or the drawing tools.
* No new settings or toggles beyond OSNAP.

## Calls made after the design review (Claude's, not yet confirmed by the owner)

* Cursor on the dragged face / moving items = no target, so the magnet applies (A).
* On Edge only for edges at > 60° to the drag line; On Face only for faces parallel to the dragged face (A).
* Magnet only uses faces whose outline overlaps or comes within 1 m of the dragged face / moving items, seen along the
  drag line; either facing direction counts (B, C).
* Horizontal Move: point inferences beat flush; On Edge / Nearest do not; a direction inference is kept and its
  distance set to flush when within 60° of the wall's normal (C).
* Raising an edge / corner: the rest of its own building counts as a target.
* Flat-roof side pull: gets point-to-snap; its 0.35 m gap-closing stays, between point-to-snap and the magnet.

## Left to the builder

* Exact face names in the status text where the project has them (wall direction, Roof), else the building / model name.
* The dotted line's look (dashed actor or overlay), as long as it reads like the SketchUp inference line.
* How parallel-face levels are gathered from models (triangles grouped by plane is fine).
