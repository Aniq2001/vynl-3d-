# Floor plan from a picture → DXF (design, 2026-12-14)

## Intent

The owner asked: "I want this can convert to dxf. can you make an smart automation for floor plan converter", with a
3D-rendered top-down apartment plan (`tests/data/floorplans/render_apartment.png`). They want to hand SketchMapper a
picture of a floor plan and get a clean, layered DXF back (for AutoCAD), with the walls, doors, windows and rooms
found by themselves, and the same plan optionally as SketchMapper rooms in the 3D model. "Smart" means: it finds
everything without being told, straightens a picture taken at an angle, and lets the user fix what it got wrong
before saving.

The owner prefers building to answering scoping questions, so every open point below is settled as a recorded call
(marked **Call**). Nobody else signs off on the design.

## Goals

- From a picture (PNG/JPG/BMP/WEBP) of a floor plan, automatically find:
  - walls: straight, square to each other, each a centre line with its own thickness;
  - openings: doors and windows, i.e. gaps in the walls, each with its width;
  - rooms: closed outlines (the clear floor between walls), each with a name and an area in m².
- Works on two kinds of picture, both tested:
  1. a 3D-rendered "dollhouse" plan (dark background, black wall tops, white wall sides, furniture, seen a little in
     perspective) — the owner's example;
  2. a plain black-and-white line plan (black filled walls on white, thin lines for windows, door swings, furniture,
     text and dimension lines).
- Scale: the user types one known length (drag along it on the picture, type its metres), or the wall thickness in
  metres. A second known length across the first fixes the proportions too.
- A preview window over the (straightened) picture where the user can correct the result.
- Export a layered DXF that opens cleanly in AutoCAD: layers WALLS, DOORS, WINDOWS, ROOMS, TEXT (room names and
  areas), plus WALL-AXES (centre lines).
- Optionally put the plan into the 3D model as SketchMapper rooms (feature "rooms") with real doors and windows.
- Reached from the File menu, behind a new feature switch `floorplan` (default False until the final review).

## Non-goals

- Reading text (no OCR): room names are "Room 1…n", renamable in the preview.
- Furniture, stairs, columns, dimension lines, hatch patterns, curved or diagonal walls (walls are square to the
  plan's two main directions; a diagonal wall is left out, and the user can draw square walls in its place).
- Several floors in one picture; PDFs (the user can screenshot a page).
- Sending the picture to any outside service. Everything runs on the user's PC.

## Anti-goals (a failure even if it "works")

- Writing a DXF AutoCAD complains about (audit errors, unreadable text, wrong units).
- Furniture, text or door swings turning into walls in a plain line plan.
- New behaviour visible to users before the switch is flipped; any edit that breaks the live app between commits.
- New pip packages or compiled files. Allowed: numpy, scipy, contourpy, shapely, Pillow, ezdxf, PySide6, `_core`
  (all already dependencies in `pyproject.toml`). OpenCV is installed on the dev PC but is NOT a dependency: never use
  it.

## Constraints (from the brief)

- Auto-sync commits every 5 minutes and live update ships each commit: every file valid after every edit; never
  commit or push by hand.
- New code in new modules. `gui.py` gets one small anchored edit (the File menu entry), re-read right before it.
- Tests offscreen, single files; one heavy job at a time (16 GB PC).
- Test data only under `tests/data/`.

## Approaches considered

1. **Classic image analysis on our own (picked).** Threshold the dark wall strokes, straighten the picture from its
   two families of wall lines (vanishing points → camera → homography), take the walls apart into square
   rectangles, find gaps as openings, and get rooms as the holes in the closed wall mass with shapely. Uses only
   numpy/scipy/shapely/Pillow, fast (< 2 s), fully offline, easy to test with counts on fixtures, and every step is
   explainable in the preview. Weakness: pictures far from these two styles need the user's corrections.
2. **A trained neural network (floor-plan segmentation model).** Best on varied real-world plans, but needs a model
   file of tens of MB plus a runtime (onnxruntime/torch) — a new package and a non-.py file, both forbidden.
3. **An online floor-plan reading service.** Would send the owner's pictures out; forbidden without asking, adds a
   network dependency and an account. Not pursued.

A throwaway check (scratchpad, 14 Dec) confirmed approach 1 on the example: 33 + 26 wall lines found in 0.35 s, the
vertical vanishing point at (287, −1216), the horizontal at (4878, 245), focal length 654 px from the two, and the
straightened picture has every black wall top square to the frame.

## How it works

### Pipeline (pure Python, no Qt) — package `postterra_sketchmapper/planpic/`

1. **Load** (`picture.py`): Pillow → RGB float array; pictures larger than 2400 px on the long side are shrunk.
2. **Background and outside**: the background level is the median of the border pixels; "outside" is everything
   reachable from the border over pixels within ±12 grey levels of it (flood fill, `scipy.ndimage.label`).
3. **Wall strokes**: a dark-stroke mask. Light background (≥ 128): darker than an Otsu threshold of the pixels not
   outside (capped at 140). Dark background (the render): darker than halfway between the 1st percentile of the
   building and the background. A "Wall darkness" slider in the preview overrides the threshold.
4. **Straighten** (`straighten.py`): find straight dark lines with a Hough transform limited to ±30° around the
   picture's two main directions (the dominant angle mod 90° from the accumulator), take line segments greedily
   (subtracting each found line's votes), give each family a vanishing point (smallest eigenvector of the weighted
   line matrix), estimate the focal length from the two (principal point = picture centre; **Call**: fall back to
   1.2 × the diagonal when the estimate is outside 0.3–6 diagonals or a family is parallel), and build the
   homography `H = S · R · K⁻¹` that looks straight down on the plane of the wall tops (R from the two 3D directions
   and their normal; S scales and shifts into the output picture). When both families are already parallel and
   square within 0.3°, only the turn is removed. The output picture is sized so the building's long side is about
   1600 px (small pictures are enlarged; that also thickens 3-px wall tops for the next steps). The straightened
   picture, its mask and `H` are kept; notes like "Straightened: the picture was taken at an angle" go to the user.
5. **Walls** (`walls.py`), on the straightened mask:
   - typical thickness T = the most common short run length (2–60 px) across rows and columns of the mask;
   - drop thin lines (opening with a square of about T/2 when T ≥ 4 px);
   - horizontal pieces = opening with a 1 × L line (L ≈ 2.5 T); vertical likewise; each connected piece becomes a
     rectangle (centre line at the median middle of its runs, thickness the median run), split where the thickness or
     middle jumps by more than half a T;
   - pieces shorter than about 1.5 T or blob-like are dropped (furniture, text);
   - collinear pieces with a gap under ~0.6 T are joined (noise), and wall ends near a perpendicular wall are
     stretched to its far face, so corners and T-junctions close.
6. **Openings** (`openings.py`):
   - a gap between two collinear walls (same line within T/2, similar thickness) 0.45–3.0 m long;
   - a gap between a free wall end and the face of a perpendicular wall ahead of it, 0.45–1.6 m long;
   - window or door: a gap in an exterior wall (one side is outside the building) with something drawn across it
     inside the wall band (thin lines or glass) is a window; every other gap is a door (**Call**). Doors wider than
     1.2 m are double doors (drawn with two leaves).
   - Metric limits use the scale at the time of detection (default: T is 0.20 m). Changing the scale later only works the rooms out again and
     changes the numbers (lengths, areas, the DXF); it does not run detection again (**Call**).
7. **Rooms** (`model.py`, shapely): wall rectangles ∪ opening closures (a rectangle across each gap) = the wall mass.
   The footprint is the wall mass with its holes filled, together with the picture's not-outside area (the render's
   open balcony sides). Rooms are the free parts of the footprint. Dropped (**Call**): under 0.8 m², and strips
   narrower than 0.9 m lying along the picture's outside (the white wall sides of a render). Rooms are named
   "Room 1…n" from top-left to bottom-right; label at the pole of inaccessibility (`shapely.ops.polylabel`).
8. **Result** (`model.py`): a `Plan` holding walls, openings and rooms in straightened-picture pixels, the pixel
   → metre scale (separate x and y scales when two known lengths were given), the picture and notes. Metres are
   x to the right, y up (north up), the plan's lower-left corner at (0, 0). `Plan.recompute_rooms()` re-derives rooms
   after edits, keeping names of rooms that contain the same label point, and leaving out rooms the user deleted
  (each deleted room is remembered by its label point; a recomputed room holding one of those points stays out).
  Each room also records whether it is closed (a hole of the wall mass, walls or openings all round) or open (it
  only closes against the picture's outside, like the render's balcony).

### Scale (**Call**)

- Default: ordinary doors are 0.85 m wide (the most common door width found, at least 3 doors that agree), shown as a
  guess. With fewer doors: walls are 0.20 m thick (T maps to 0.20 m). (Changed 29 Dec: with 0.20 m walls the owner's
  picture came out at 345 m² instead of about 72.)
- "Wall thickness is __ m": T maps to that.
- "A length I know": drag along anything on the straightened picture, type its metres. A second length roughly
  square to the first gives the up-down scale separately (fixes proportions a slanted picture can leave a few %
  off).

### Preview window — `ui/floorplan_dialog.py` (Qt)

A non-modal dialog "Floor plan from a picture" opened from File ▸ "Floor plan from a picture… (to DXF)".

```
┌─────────────────────────────────────────────┬───────────────────────────────┐
│  straightened picture, overlays:            │ Picture: render.png  [Open…]  │
│   walls  (red, translucent, centre line)    │ Straightened (taken at angle) │
│   doors  (green swing)  windows (blue bars) │ Wall darkness  [====|----]    │
│   rooms  (soft fill, "Room 3 / 12.40 m²")   │ Scale ( ) wall thickness 0.20 │
│                                             │       ( ) a length I know __ m│
│  wheel = zoom, middle/right drag = pan      │ Tools: Select · Wall · Door · │
│                                             │        Window · Measure       │
│                                             │ [Door ↔ Window] [Delete]      │
│                                             │ 17 walls, 9 doors, 6 windows, │
│                                             │ 10 rooms, 96.40 m²            │
│                                             │ Wall height 2.70 m            │
│                                             │ [Save DXF…] [Add to 3D model] │
└─────────────────────────────────────────────┴───────────────────────────────┘
```

- Select: click a wall, opening or room; Delete removes a wall or opening, or a room that isn't one (it stays out
  when rooms are recomputed); "Door ↔ Window" flips an opening; double-click a room renames it. Wall: drag to draw a
  straight wall (snaps square, thickness T) — this is also how an open-plan space is split into rooms, and deleting
  the wall between two rooms merges them. Door / Window: drag across a wall to cut an opening. Measure: drag along a
  known length, then type its metres. Ctrl+Z / Ctrl+Y undo and redo inside the dialog. Rooms recompute after every
  edit.
- "Find again" (after moving the Wall darkness slider or the Straighten box) and opening another picture replace
  the whole result, corrections included (**Call**): when there are corrections it asks first ("Find again? Your
  corrections will be replaced."), and Ctrl+Z brings the previous result back.
- "Add to 3D model" is only shown when the "rooms" feature is on.

### DXF — `planpic/dxf.py` (ezdxf, R2010, model space, metres)

- `$INSUNITS` = 6 (metres), `$MEASUREMENT` = 1; the initial view is zoomed to the plan; `doc.audit()` must report
  no errors.
- WALLS (colour 7, 0.50 mm): the wall mass (walls minus openings) as closed polylines, holes included, plus a solid
  hatch (poché).
- WALL-AXES (colour 8, CENTER linetype): each wall's centre line (**Call**: the brief's five layers plus this one,
  because centre lines were asked for and CAD users switch layers off).
- DOORS (colour 3): a leaf line and a 90° swing arc (two of each for double doors), swinging into the room
  (away from outside; for inner doors into the larger room).
- WINDOWS (colour 5): three lines along the opening (both faces and the glass) and the two jamb lines.
- ROOMS (colour 4): each room's outline as a closed polyline.
- TEXT (colour 7, style using arial.ttf): the room name (0.25 m high) and "12.34 m²" (0.18 m) centred at the label.
- No picture underlay (an IMAGE entity needs a side file AutoCAD then looks for). **Call.**

### 3D model — `planpic/to_model.py`

"Add to 3D model" puts the plan into the project in one undo step:
- open rooms (no wall or opening along part of their edge, like the render's balcony) are left out, because a
  SketchMapper room has full-height walls on every edge; the status message says how many (**Call**);
- every closed room becomes a `rooms.Room` (angle 0, counter-clockwise rectilinear centre-line outline: each room edge
  snapped to the nearest wall centre line, else pushed out half a wall), all with one thickness (the median wall
  thickness, 0.08–0.5 m), the chosen wall height (default 2.70 m), base 0, the current layer, the room's name;
- each opening becomes a door or window design in the room wall it lies in (mirroring
  `room_ops.place_in_room_wall` but with `undo=False`, so the whole import is one Ctrl+Z): doors up to 1.3 m
  `door_panel` at their width, wider doors `door_sliding`, windows `window_sliding` with a 0.9 m sill; an opening
  that can't fit is skipped and counted in the status message;
- placed with the plan's lower-left at the world origin, moved right of any existing rooms it would overlap
  (**Call**).

### Feature switch

`features.DEFAULTS["floorplan"] = False  # floor plan from a picture: walls, doors, windows, rooms to DXF and 3D`.
The menu entry is only added while it is on (`POSTTERRA_FEATURES=floorplan` for testing). Flipped to True only after
the final whole-feature review.

## Tests

- Fixtures: `tests/data/floorplans/render_apartment.png` (the owner's picture) and a plain line plan
  `tests/data/floorplans/line_apartment.png` drawn by `tests/data/floorplans/make_line_plan.py` (filled walls 0.25 m
  outside / 0.12 m inside, windows as triple lines, door swings, furniture outlines, room names as text, dimension
  lines) with its truth in `line_apartment.json` (walls, doors, windows, rooms and areas).
- `tests/test_planpic_detect.py`: straighten (vanishing points, square walls after), wall/opening/room counts and
  areas on both fixtures (line plan: exact room count, areas within 5 %; render: 5–8 rooms, ≥ 15 walls, no room
  over half the footprint), furniture/text not walls, runtime < 5 s each.
- `tests/test_planpic_dxf.py`: round trip read back with ezdxf: the six layers exist, entity counts match the plan,
  audit clean, units metres, room texts present with areas; and `dxf_import.read_dxf` reads it.
- `tests/test_planpic_model.py`: edits (delete wall, flip opening, draw wall) and room recompute; scale from one and
  two known lengths.
- `tests/test_planpic_3d.py`: rooms and doors/windows added in one undo step; undo removes them all.
- `tests/test_ui_floorplan.py`: offscreen dialog: opens a fixture, counts shown, Save DXF writes a file, menu entry
  only when the switch is on.

## Left to the builder

Exact thresholds and morphology sizes (tune on the two fixtures, keep them as named constants), drawing styles in the
preview, wording of notes, and the room-label font size in the preview.
