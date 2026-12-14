# Scale with stretch (SketchUp grips) — design note, 14 Dec 2026

Owner's feedback: "Scale tool could use stretch function, similar to sketchup" (example video: SketchUp's Scale on a
canopy, green grips, `Red Scale 0.79`, `Red,Blue Scale 0.33,0.72`, "Ctrl = Toggle Scale About Center | Shift = Toggle
Uniform Scale"). Today our Scale (`scalebld`) is a press-drag on the model that scales uniformly in plan distance
about the opposite corner or the middle.

## What the user gets

* **Grips** on the box of what Scale works on: 8 corners, 12 edge middles, 6 face middles (26, as SketchUp), small
  green squares, the one under the mouse red, the box drawn in thin yellow. What Scale works on: the selection
  (buildings, models, groups); with nothing selected, whatever is under the mouse (a building, a model or group, or a
  room). Rooms get their own box in the room's own axes (no up grips on the floor side: 4 corners, 4 side middles in
  plan, and the top for the height).
* **Which way a grip stretches** (as SketchUp): a face grip one axis, an edge grip the two axes of its edge, a corner
  grip all three together (uniform). **Shift** turns that round: face / edge grips keep proportions (uniform), a
  corner grip stretches the two plan axes on their own (the height stays).
* **Ctrl**: about the middle instead of the opposite grip.
* **Mouse**: press on a grip and drag, or click a grip, move, click again (SketchUp's way). Esc puts it back. Moves go
  in whole snap steps of size when the snap is on (the size, not the factor: 6 m wide becomes 8.5 m, not 8.46 m).
* **Typed values** while it is under way or right after (same undo step): `2` (the grip's axes; uniform with a corner),
  `2,1.5` (an edge grip's two axes), `2,1,1` (red, green, blue: x, y, z), `8.5m` (the new size along the grip's
  first axis). Status text: `Red scale 1.42 · 8.50 m`, `Red, Blue scale 0.50, 1.20`.
* The old press anywhere on the model still scales uniformly as before (its tests stay); grips win when pressed.
* **Undo**: one step per scale (the press makes it; a scale that changed nothing drops it again).

## How

* `postterra_sketchmapper/stretch.py` (no Qt): grips of a box, the anchor, factors from a 3D point, the 4x4 matrix,
  typed text, a room stretched in its axes (`stretched_room`: centre-line outline and height scaled about the anchor;
  wall thickness, floor and openings' sizes kept; refused when it would be smaller than a room may be or run into
  another room on its level). `stretch_items(prj, bids, mids, factors, anchor)` goes through
  `Project._transform_items` with a diagonal matrix: buildings (footprint affine, z scaled, shaped solids and roof
  pieces transformed), models and groups (their matrices), dimensions and labels already follow any 4x4.
* `Project._apply_transform`: stickers' sizes follow the stretch along their own axes (only when the transform is not
  a plain move / turn / uniform scale, so nothing else changes).
* `postterra_sketchmapper/ui/scalegrips.py` (mixin `ScaleGrips`): its own VTK observers above the tools (press, move,
  release at priority 27, like ui/rooftools.py), drawing, hover, the scale under way, Esc, typed text.
  Hooks: four lines in gui.py (import, mixin, init, `set_mode`: Esc reaches it through navigation's `escape_pressed`),
  one in navigation `_tool_busy` (a stretch under way is the tool being busy) and one in cadtools `_cmd_submit` (typed text).

## Not in this step

* Scaling round turned axes of buildings and models (SketchUp's component axes): grips are on the world box, so a
  turned building stretched along red leans its walls into a parallelogram footprint (as SketchUp's loose geometry).
  Rooms do use their own axes.
* Grips are not drawn through the model (those on the far side are hidden, as in SketchUp).
