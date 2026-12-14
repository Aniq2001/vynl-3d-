# Floor plan from a picture → DXF — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A picture of a floor plan in, walls / doors / windows / rooms found by themselves, corrected in a preview,
out as a layered DXF (and optionally as SketchMapper rooms in the 3D model).

**Architecture:** A pure-Python package `postterra_sketchmapper/planpic/` (numpy, scipy.ndimage, shapely, Pillow,
ezdxf; no Qt) turns a picture into a `Plan` in straightened-picture pixels plus a pixel→metre `Scale`; the DXF writer
and the 3D import read the `Plan`. A Qt dialog `ui/floorplan_dialog.py` shows and edits it. Everything is hidden
behind the feature switch `floorplan` until the final review.

**Tech Stack:** Python 3.13, numpy, scipy, shapely 2.2, Pillow 12, ezdxf 1.4.5, PySide6, pytest (offscreen).

**Spec:** `docs/superpowers/specs/2026-12-14-floor-plan-converter-design.md` (read it first; it holds the algorithm).

## Global Constraints

- NEVER `git commit`, `git push`, `git stash`, `git reset` or switch branches: a 5-minute auto-sync commits, and live
  update ships every commit to installed copies. So every file must be valid Python after every single edit (write a
  whole new module at once; make small anchored edits to existing files).
- Only `.py` files ship (test data PNG/JSON under `tests/data/` are fine). No new pip packages. Allowed imports:
  numpy, scipy, contourpy, shapely, Pillow, ezdxf, PySide6 and the project's own modules. OpenCV (`cv2`) and
  scikit-image are NOT dependencies: never import them.
- New code goes in new modules. Existing files touched: `postterra_sketchmapper/features.py` (one dict entry,
  Task 1) and `postterra_sketchmapper/gui.py` (one anchored edit, Task 9). Other sessions edit `gui.py`, `skp.py`,
  `export.py`, `ui/save_as.py`, `ui/maptools.py`, `ui/cadtools.py` live: re-read right before editing, never
  reformat them.
- Nothing user-visible before the switch: the File menu entry exists only while `features.enabled("floorplan")`.
- Tests run offscreen (`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`), one test file per run:
  `python -m pytest tests/test_x.py -q`. Never open windows on screen. Never run the full suite.
- Picture coordinates: x to the right, y down (pixels of the straightened picture). Metres: x to the right, y up,
  the plan's lower-left wall corner at (0, 0).
- Default scale: the typical wall thickness is 0.20 m (`DEFAULT_WALL_M = 0.20`).
- Never send a picture to any outside service.
- Plain-English messages for users (short words, no jargon), as the rest of the app does.

## Review Focus

- A picture with no floor plan in it (a photo of a cat, a blank white page): `convert` raises `ValueError` with a
  plain message, the dialog shows it, nothing crashes (Task 6 test `test_no_plan_in_picture`).
- A PNG with a transparent background (common for exported plans): composited on white, then converted like a
  plain line plan (Task 2 test `test_load_transparent_png_on_white`).
- A big scan (6000 × 4500 px): shrunk to 2400 px on the long side; `convert` finishes in under 10 s (Task 2 test
  `test_load_shrinks_big_pictures`, Task 6 timing).
- Room names typed by the user with non-ASCII letters ("Bilik Tidur 1", "客厅") and "m²": the DXF saves, audits
  clean and reads back with the same text (Task 7 test `test_non_ascii_room_names_round_trip`).
- Saving the DXF where it can't be written (file open in AutoCAD, read-only folder): the dialog says so and keeps the
  plan (Task 8 test `test_save_dxf_failure_is_reported`).

---

### Task 1: Feature switch and the plan model

**Files:**
- Modify: `postterra_sketchmapper/features.py` (add one entry to `DEFAULTS`)
- Create: `postterra_sketchmapper/planpic/__init__.py`, `postterra_sketchmapper/planpic/model.py`
- Test: `tests/test_planpic_model.py`

**Interfaces:**
- Produces (all in `planpic/model.py`; coordinates are straightened-picture px unless named `_m`):
  - `DEFAULT_WALL_M = 0.20`, `MIN_ROOM_M2 = 0.8`, `SKIRT_M = 0.9`
  - `@dataclass class Wall: x0, y0, x1, y1: float; thickness: float; exterior: bool = False` — centre line, always
    horizontal (`y0 == y1`, `x0 < x1`) or vertical (`x0 == x1`, `y0 < y1`); properties `horizontal -> bool`,
    `length -> float`; `polygon() -> shapely Polygon` (the body: centre line ± thickness/2, square ends).
  - `@dataclass class Opening: kind: str ("door"|"window"); x0, y0, x1, y1: float; thickness: float;
    exterior: bool = False` — the gap along its wall's centre line; `width -> float`; `polygon() -> Polygon`
    (the closure rectangle, same shape rule as Wall).
  - `@dataclass class Room: name: str; polygon: Polygon; closed: bool = True` — `label_point() -> tuple[float,
    float]` (polylabel, tolerance 1 px). `closed` False for a room that only closes against the picture's outside.
  - `@dataclass(frozen=True) class Scale: sx: float; sy: float; guessed: bool = True` (metres per px);
    `Scale.from_thickness(thickness_px: float, metres: float, guessed: bool = False) -> Scale` (sx = sy =
    metres / thickness_px); `Scale.from_lengths(lengths: list[tuple[tuple, tuple, float]]) -> Scale` (guessed
    False) — one length: uniform; two whose directions differ by ≥ 30°: least squares for (sx², sy²) from
    `(dx·sx)² + (dy·sy)² = m²`, falling back to uniform when the solution isn't positive; raises `ValueError` for no
    length, a length under 2 px, or metres ≤ 0.
  - `@dataclass class Plan: walls: list[Wall]; openings: list[Opening]; rooms: list[Room]; scale: Scale;
    thickness: float; origin_px: tuple[float, float]; picture: np.ndarray | None = None (H×W×3 uint8, straightened);
    outside: np.ndarray | None = None (H×W bool); homography: np.ndarray | None = None (3×3, original px →
    straightened px); notes: list[str] = field(default_factory=list); excluded: list[tuple[float, float]] =
    field(default_factory=list)` (label points of rooms the user deleted)
  - `Plan.to_metres(x: float, y: float) -> tuple[float, float]` = `((x - ox)·sx, (oy - y)·sy)` with
    `(ox, oy) = origin_px` (the wall mass's left and bottom edge at detection time).
  - `Plan.room_area_m2(room) -> float`, `Plan.total_area_m2() -> float`
  - `Plan.wall_mass() -> shapely geometry` = union of wall bodies minus union of opening rectangles.
  - `Plan.recompute_rooms() -> None` — `rooms_from(...)`, keeping the name of an old room whose label point lies in a
    new room; new rooms get the next free "Room N"; a new room containing any `excluded` point is left out.
  - Edits, each followed by `recompute_rooms()`: `add_wall(a: tuple, b: tuple, thickness: float | None = None) ->
    Wall` (made horizontal or vertical by the larger extent, ends kept; default thickness `self.thickness`);
    `add_opening(a: tuple, b: tuple, kind: str) -> Opening | None` (projected onto the nearest wall the line a→b
    crosses within its thickness + 2 px, clipped to that wall; None when it crosses none); `remove(item) -> None`
    (a Wall or Opening; removing a wall removes the openings on it; a Room: its label point joins `excluded`);
    `flip(opening) -> None` (door ↔ window); `rename(room, name: str) -> None`.
  - `Plan.state() -> object` / `Plan.set_state(state) -> None` — a copy of everything the dialog's undo needs:
    deep copies of walls, openings, rooms, excluded, notes; and the scale, thickness, origin_px, and references (not
    copies) to picture, outside and homography — so undoing a "Find again" brings back the old picture too.
  - `rooms_from(walls, openings, outside: np.ndarray | None, scale: Scale) -> list[Room]` — the spec's step 7:
    mass = ∪ wall bodies ∪ ∪ opening rectangles; footprint = mass with holes filled ∪ (not `outside`, as polygons
    from `contourpy`/shapely when given); rooms = parts of footprint − mass; drop parts under `MIN_ROOM_M2` and
    strips (2 × polylabel distance < `SKIRT_M` in metres) touching the outside along ≥ 30 % of their perimeter;
    `closed` True for holes of the mass, False for parts that only close against the outside; named "Room 1…"
    sorted by label point (y, then x, in rows of 1 m).

- [ ] **Step 1: Add the switch.** In `features.py`, after the `"speed"` entry add exactly:
  `"floorplan": False,  # floor plan from a picture: walls, doors, windows and rooms to DXF and the 3D model`

- [ ] **Step 2: Write the failing tests** in `tests/test_planpic_model.py`:
  - `test_switch_exists`: `"floorplan" in features.NAMES`; with `features.DEFAULTS["floorplan"]` monkeypatched to
    False and no `POSTTERRA_FEATURES`, `enabled("floorplan")` is False; with env `POSTTERRA_FEATURES=floorplan` it is
    True. (No test asserts the default itself: Task 11 flips it.)
  - `test_wall_polygon_and_length`: `Wall(10, 20, 110, 20, 8).polygon().bounds == (10, 16, 110, 24)`, length 100.
  - `test_rooms_of_a_box_split_by_a_wall_with_a_door`: four walls of a 400×300 px box (thickness 10) plus a
    vertical wall at x = 200 with a 60 px door gap (two wall pieces + one `Opening("door", 200, 100, 200, 160, 10)`);
    `Scale(0.01, 0.01)`; `rooms_from` gives 2 rooms, areas `(195·290)·1e-4` m² each within 1 %.
  - `test_room_under_min_area_dropped`: a 50×50 px closed box at scale 0.01 (0.25 m²) gives no room.
  - `test_scale_from_thickness_and_lengths`: `Scale.from_thickness(10, 0.2).sx == 0.02`; one length 200 px = 4 m →
    0.02; two lengths (200 px along x = 4 m, 100 px along y = 3 m) → sx 0.02, sy 0.03; zero metres raises.
  - `test_to_metres_y_up`: origin_px (10, 310), scale 0.01: `to_metres(10, 310) == (0, 0)`,
    `to_metres(110, 210) == (1.0, 1.0)`.
  - `test_edits_recompute_rooms_and_keep_names`: start from the split box; rename room 0 "Kitchen"; `remove` the
    middle wall pieces → 1 room, still named "Kitchen" if its label point was in it (assert the name is one of the
    old names); `add_wall((200, 20), (203, 320))` → vertical wall at x 200 (or 201.5) and 2 rooms again;
    `flip(opening)` turns door → window; `state()`/`set_state()` restores the walls exactly.
  - `test_deleted_room_stays_out`: `remove(plan.rooms[0])` → one room fewer; `add_wall` elsewhere (recompute) →
    still left out; `set_state` of the earlier state brings it back.
  - `test_open_room_not_closed`: the split box with its right wall removed and `outside` given as a bool picture
    that is True right of x = 400 → the right room has `closed` False, the left True.
  - `test_add_opening_projects_onto_wall`: `add_opening((195, 120), (205, 150), "window")` on the vertical wall
    gives an Opening on x = 200 spanning y 120–150; a line crossing no wall returns None.

- [ ] **Step 3: Run them** — `python -m pytest tests/test_planpic_model.py -q` → fails (no module).

- [ ] **Step 4: Implement** `planpic/__init__.py` (docstring naming the modules; no imports that pull Qt) and
  `planpic/model.py` per the Interfaces block. Use `shapely.ops.polylabel`, `shapely.union_all`, `shapely.box`.

- [ ] **Step 5: Run** — all tests in the file pass.

- [ ] **Step 6: No commit** (auto-sync). Leave every file valid.

---

### Task 2: Test fixture (line plan) and picture loading

**Files:**
- Create: `tests/data/floorplans/make_line_plan.py`, generated `tests/data/floorplans/line_apartment.png` and
  `tests/data/floorplans/line_apartment.json`
- Create: `postterra_sketchmapper/planpic/picture.py`
- Test: `tests/test_planpic_picture.py`

**Interfaces:**
- Produces:
  - `make_line_plan.draw(png_path, json_path, px_per_m=60) -> dict` (the truth, also written as JSON): a
    plain black-and-white apartment about 12 × 9 m: filled black walls (exterior 0.25 m, interior 0.12 m),
    6 rooms (living, kitchen, two bedrooms, bath, hall), 6 doors: 5 with leaf line and quarter-circle swing (one the
    entrance in an exterior wall) and one 1.0 m doorless passage (kitchen–hall), 5 windows (gap in an exterior wall with three thin parallel lines), furniture
    outlines (bed, sofa, round table, kitchen counter) in 2-px lines, room names as text in the rooms, two dimension
    lines with ticks and numbers outside the walls, white margin of 1 m. Truth JSON (all lengths in metres; points
    with x right, y DOWN, origin at the PNG's top-left pixel, so px = m · px_per_m): `{"px_per_m", "exterior_m",
    "interior_m", "doors": 6, "windows": 5, "walls": [{"x0", "y0", "x1", "y1", "thickness_m"}] (centre lines),
    "openings": [{"kind", "x0", "y0", "x1", "y1", "width_m"}] (each gap's centre line), "furniture": [[x0, y0, x1,
    y1]…], "rooms": [{"name", "area_m2", "x", "y"}…] (x, y a point inside the room), "wall_axis_length_m"}`.
    Run once with `python tests/data/floorplans/make_line_plan.py`; keep the PNG and JSON.
  - `picture.load(source) -> np.ndarray` — a path or an array; RGB uint8; RGBA composited on white; pictures with a
    long side over `MAX_SIDE = 2400` px shrunk (Lanczos); raises `ValueError("Can't read that picture: …")`.
  - `@dataclass class Strokes: gray: np.ndarray (float 0–255); background: float; dark_background: bool;
    outside: np.ndarray (bool); threshold: float; mask: np.ndarray (bool)`
  - `picture.strokes(rgb, threshold: float | None = None) -> Strokes` — spec steps 2–3 (background = median of the
    border pixels; outside = flood from the border over |gray − background| ≤ 12; light background: threshold =
    min(Otsu of not-outside pixels, 140); dark: halfway between the 1st percentile of not-outside pixels and the
    background). `mask = gray < threshold`.

- [ ] **Step 1: Write the generator and run it**; open the PNG (Read tool) and check by eye that it looks like a
  plain line plan.
- [ ] **Step 2: Write the failing tests** in `tests/test_planpic_picture.py`:
  - `test_load_transparent_png_on_white`: an RGBA array with alpha 0 everywhere except a black square → loaded
    pixels outside the square are (255, 255, 255).
  - `test_load_shrinks_big_pictures`: a 6000×4500 array → long side 2400.
  - `test_load_bad_file_says_so`: a `.png` file holding text raises `ValueError` whose message starts with
    "Can't read that picture".
  - `test_strokes_render`: on `render_apartment.png`: `dark_background` True, background within 38–46, the mask
    covers 1–5 % of the picture, and `outside` covers the picture's four corners.
  - `test_strokes_line_plan`: on `line_apartment.png`: `dark_background` False, mask pixels ≥ 90 % black in the
    original, and no wall pixel is outside-marked inside the exterior walls' box (sample the middle of the living
    room from the truth: it is not a stroke).
- [ ] **Step 3: Run** — fail. **Step 4: Implement** `picture.py`. **Step 5: Run** — pass. **Step 6: No commit.**

---

### Task 3: Straightening (lines, vanishing points, homography)

**Files:**
- Create: `postterra_sketchmapper/planpic/straighten.py`
- Test: `tests/test_planpic_straighten.py`

**Interfaces:**
- Consumes: `picture.load`, `picture.strokes`.
- Produces:
  - `@dataclass class Segment: a: tuple; b: tuple; family: int (0 = across, 1 = up-down); weight: float`
  - `segments(mask: np.ndarray, min_len: float = 25) -> list[Segment]` — Hough over line normals within ±30° of the
    dominant angle and of the dominant + 90°, greedy peak picking with vote subtraction, inliers within 2.5 px,
    runs split at gaps > 4 px, total-least-squares refit (the scratch spike found 33 + 26 on the render in 0.35 s).
  - `vanishing_point(segs) -> np.ndarray` (homogeneous 3-vector, unit length).
  - `@dataclass class Straightened: rgb (uint8), outside (bool), H (3×3: original px → straightened px), note: str`
  - `straighten(rgb, strokes, target: int = 1600) -> Straightened` — spec step 4: focal length from the two
    vanishing points with the principal point at the picture centre (`f² = −(v1−p·w1)·(v2−p·w2)/(w1·w2)`),
    fallback `1.2 × diagonal` outside 0.3–6 diagonals or when a family is parallel; `H = S·R·K⁻¹` with R's rows the
    across direction, the up-down direction (made exactly orthogonal) and their normal, signs chosen so x keeps
    going right and y down and the determinant is positive; when both families are within 0.3° of square and
    parallel, `H` is only the turn about the centre; S fits the not-outside area's bounding box to `target` px on
    its long side plus a 4 % margin. Warp with `PIL.Image.transform(..., Image.PERSPECTIVE, ..., BILINEAR,
    fillcolor=<the background colour>)`; outside by NEAREST (fill True). Later steps use `Straightened.outside` as
    it is and only re-threshold the straightened gray for the stroke mask (no second flood fill). `note` is "" or "Straightened: the picture was taken at an angle." or
    "Turned 3.1° to square it up.".

- [ ] **Step 1: Write the failing tests** in `tests/test_planpic_straighten.py`:
  - `test_render_vanishing_points`: on the render, the up-down vanishing point lies above the picture
    (y < −600, 150 < x < 450) and the across one far to the right (x > 2000 or near infinity).
  - `test_render_walls_square_after`: re-run `segments` on the straightened render's strokes: every segment longer
    than 60 px is within 1.0° of horizontal or vertical.
  - `test_line_plan_untouched`: on the line plan, the note is "" and `H` is a similarity (no perspective terms
    > 1e-6 after normalising).
  - `test_rotated_line_plan_squared`: the line plan rotated 4° (`Image.rotate(4, expand=True, fillcolor=white)`) is
    turned back: straightened segments within 0.5° of square, note starts with "Turned".
  - `test_perspective_line_plan_squared`: the line plan warped by a known homography (tilt like the render's) comes
    out with segments within 1.0° of square and the plan's width/height ratio within 5 % of the truth.
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 4: Walls from the straightened picture

**Files:**
- Create: `postterra_sketchmapper/planpic/walls.py`
- Test: `tests/test_planpic_walls.py`

**Interfaces:**
- Consumes: `model.Wall`, `picture.strokes`, `straighten.straighten`.
- Produces:
  - `typical_thickness(mask) -> float` — the most common run length 2–60 px across rows and columns.
  - `find_walls(mask: np.ndarray, thickness: float) -> list[Wall]` — spec step 5: thin lines dropped, horizontal and
    vertical openings with a line of about 2.5 T, pieces → rectangles split at jumps, short / blob-like pieces
    dropped, collinear pieces closer than ~0.6 T joined, wall ends stretched to the far face of a perpendicular wall
    within 1.5 T. `exterior` is set later by `openings`/`detect`. Tuning constants are module-level names.

- [ ] **Step 1: Write the failing tests** in `tests/test_planpic_walls.py` (use the straightened pictures from
  Task 3):
  - `test_line_plan_thickness`: `typical_thickness` within 15 % of `interior_m · px_per_m` or `exterior_m · px_per_m`.
  - `test_line_plan_wall_length`: the walls' total centre-line length, in metres at the truth scale, within 10 % of
    `wall_axis_length_m` minus the openings' widths (truth gives both).
  - `test_line_plan_no_furniture_walls`: no wall lies inside the bed, sofa or table boxes of the truth (the
    generator writes `furniture` boxes in metres into the JSON).
  - `test_render_walls`: at least 15 walls; every wall horizontal or vertical; their bodies cover ≥ 70 % of the
    straightened stroke mask's pixels that are thicker than T/2 (opening with a T/2 square).
- [ ] **Step 2: Run** — fail. **Step 3: Implement**, tuning on both fixtures; save debug overlays only to the
  scratchpad. **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 5: Openings (doors and windows)

**Files:**
- Create: `postterra_sketchmapper/planpic/openings.py`
- Test: `tests/test_planpic_openings.py`

**Interfaces:**
- Consumes: `model.Wall`, `model.Opening`, `model.Scale`.
- Produces: `find_openings(walls: list[Wall], rgb: np.ndarray, mask: np.ndarray, outside: np.ndarray, scale: Scale)
  -> list[Opening]` — spec step 6: collinear gaps 0.45–3.0 m, end-to-face gaps 0.45–1.6 m; `exterior` when one side
  of the gap (probe 1.5 T out on each side) is outside; window when exterior and ≥ 25 % of the gap's length has
  drawn pixels (darker than the room floor next to it by 30 grey levels, or a thin dark line) inside the wall band;
  else door. Also sets `Wall.exterior` for walls with outside on one side (mutates the walls given).

- [ ] **Step 1: Write the failing tests**:
  - `test_line_plan_openings`: exactly 6 doors and 5 windows, each within 0.6 m of a truth opening's middle and its
    width within 15 %.
  - `test_render_openings`: at least 4 doors and 2 windows; every opening lies on a wall line (its middle within T of
    a wall's centre line).
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 6: `convert` — the whole pipeline

**Files:**
- Create: `postterra_sketchmapper/planpic/detect.py`
- Test: `tests/test_planpic_detect.py`

**Interfaces:**
- Consumes: Tasks 1–5.
- Produces:
  - `@dataclass class Settings: threshold: float | None = None; straighten: bool = True; wall_m: float = 0.20`
  - `convert(picture, settings: Settings | None = None) -> Plan` — load → strokes → straighten (skipped when
    `settings.straighten` is False) → strokes again on the straightened picture with the same threshold → thickness
    → walls → scale `Scale.from_thickness(T, wall_m, guessed=True)` → openings → `origin_px` (left, bottom of the wall
    mass) → rooms. Raises `ValueError("No walls found in this picture. Is it a floor plan? Try a clearer picture, or
    move the Wall darkness slider.")` when there are fewer than 3 walls. Notes: the straighten note, "Scale is a
    guess (walls 0.20 m thick): type a length you know." and counts.
  - `planpic.__init__` re-exports `convert`, `Settings`, `Plan`.

- [ ] **Step 1: Write the failing tests** in `tests/test_planpic_detect.py`:
  - `test_line_plan_rooms`: `convert(line_apartment.png)`, then set the true scale: the line plan's `H` is a
    similarity, so `k = sqrt(|det(H[:2, :2] / H[2, 2])|)` and `plan.scale = Scale(1 / (px_per_m · k),
    1 / (px_per_m · k), guessed=False)`; 6 rooms, all `closed`; each truth room matched by area within 5 %.
  - `test_render_rooms`: 7–14 rooms; no room over half the footprint; total room area within the not-outside area;
    ≥ 15 walls; runtime under 5 s.
  - `test_no_plan_in_picture`: a 400×300 picture of random soft noise (seeded) and a plain white picture both raise
    `ValueError` starting "No walls found".
  - `test_big_scan_is_quick`: the line plan scaled up 4× (Lanczos, in memory) converts in under 10 s with the same
    room count.
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 7: DXF writer

**Files:**
- Create: `postterra_sketchmapper/planpic/dxf.py`
- Test: `tests/test_planpic_dxf.py`

**Interfaces:**
- Consumes: `Plan` (Task 1).
- Produces:
  - `LAYERS = {"WALLS": 7, "WALL-AXES": 8, "DOORS": 3, "WINDOWS": 5, "ROOMS": 4, "TEXT": 7}` (ACI colours).
  - `plan_document(plan) -> ezdxf.document.Drawing` and `write_dxf(plan, path) -> Path` — spec "DXF" section:
    R2010, model space in metres (`$INSUNITS` 6, `$MEASUREMENT` 1), WALLS: wall mass as closed LWPOLYLINEs plus a
    SOLID hatch (even-odd, holes); WALL-AXES: one LINE per wall centre line, linetype CENTER (`ezdxf.new(...,
    setup=True)` loads it); DOORS: per leaf a LINE (the leaf, open at 90°) and an ARC (the swing), two each for
    doors wider than 1.2 m, swinging into the room (away from outside; for inner doors into the larger room);
    WINDOWS: three LINEs along the opening (both faces and the middle) and two jamb LINEs; ROOMS: each room's
    outline as a closed LWPOLYLINE; TEXT: per room a TEXT with the name (0.25 m) above the middle and one with
    "12.34 m²" (0.18 m) below, MIDDLE_CENTER, style "Standard" set to arial.ttf; `doc.set_modelspace_vport` to the
    plan's extents. Every point through `plan.to_metres`.
- [ ] **Step 1: Write the failing tests** (build `Plan`s by hand from Task 1 pieces, and one from
  `convert(line_apartment.png)`):
  - `test_round_trip_layers_and_counts`: write to `tmp_path`, read back with `ezdxf.readfile`; the six layers exist;
    entities per layer: WALL-AXES lines == walls; DOORS arcs == doors (+1 per double door); WINDOWS lines ==
    5 × windows; ROOMS closed polylines == rooms; TEXT entities == 2 × rooms.
  - `test_units_and_audit`: `$INSUNITS == 6`; `doc.audit()` has no errors; reading back with
    `ezdxf.recover.readfile` reports no fixes needed.
  - `test_room_area_text`: the TEXT under each room reads its area with two decimals and " m²", and lies inside the
    room's ROOMS polyline.
  - `test_non_ascii_room_names_round_trip`: rooms renamed "Bilik Tidur 1" and "客厅" read back the same.
  - `test_app_reader_reads_it`: `dxf_import.read_dxf(path)` lists the layers and finds the ROOMS outlines as shapes.
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 8: Preview and correction dialog

**Files:**
- Create: `postterra_sketchmapper/ui/floorplan_dialog.py`
- Test: `tests/test_ui_floorplan.py`

**Interfaces:**
- Consumes: `planpic.convert`, `Settings`, `Plan` edits, `Scale`, `dxf.write_dxf`, `facade_dialog.PHOTO_FILTER`,
  `facade_dialog.qimage`; Task 10's `to_model.add_to_project` (imported lazily; the button is hidden when the
  "rooms" feature is off or the module is missing).
- Produces:
  - `add_menu_entry(menu, win) -> QAction | None` — "Floor plan from a picture… (to DXF)" only while
    `features.enabled("floorplan")`.
  - `open_floorplan_dialog(win, path: str | None = None) -> FloorPlanDialog` — one dialog per main window
    (`win._floorplan_dialog`), non-modal; asks for a picture (QFileDialog, `PHOTO_FILTER`) when `path` is None.
  - `class FloorPlanDialog(QtWidgets.QDialog)`: `load_picture(path) -> bool` (shows `ValueError` text in the notes
    line and returns False), `find_again()`, `set_tool(name)` for "select" | "wall" | "door" | "window" |
    "measure", `set_wall_thickness_m(m)`, `add_known_length(a, b, metres)`, `undo()`, `redo()`,
    `delete_selected()`, `flip_selected()`, `rename_room(room, name)`, `summary_text() -> str` (e.g.
    "17 walls, 9 doors, 6 windows, 10 rooms, 96.40 m²"), `save_dxf(path) -> bool` (shows the error and returns
    False on `OSError`), `add_to_model() -> bool`; attribute `plan`, `canvas` (a `PlanCanvas` QWidget).
  - `class PlanCanvas(QtWidgets.QWidget)`: paints the straightened picture and the overlays (walls red 50 %, doors
    green swing, windows blue bars, rooms soft fill with "name / area" labels, the selection highlighted, the
    measure line); wheel zooms about the mouse, middle or right drag pans; `to_picture(QPointF) -> tuple` and
    `to_widget(x, y) -> QPointF`; `item_at(x, y) -> Wall | Opening | Room | None` (openings first, then walls within
    their thickness + 3 px, then rooms); press/move/release run the current tool (wall and opening tools drag
    a → b, measure drags then asks metres with `QInputDialog.getDouble`; double-click a room asks its name with
    `QInputDialog.getText`).
  - `FloorPlanDialog.confirm: Callable[[str], bool]` — asks yes/no (`QMessageBox.question`); tests replace it.
    `find_again()` and `load_picture()` call it with "Find again? Your corrections will be replaced." when the plan
    was edited since the last detection, and stop on False; the replaced plan's `state()` is pushed on the undo
    stack first.
  - Right panel per the spec's sketch: picture name + Open…, notes, Wall darkness slider (0–255, starts at the auto
    threshold, "Find again" re-runs `convert` with it), Straighten checkbox, scale radio (wall thickness m / a
    length I know), tool buttons, Door ↔ Window, Delete, the summary, Wall height (0.5–20 m, 2.70), Save DXF…,
    Add to 3D model. Ctrl+Z / Ctrl+Y shortcuts. Every edit pushes `plan.state()` on the dialog's undo stack.
- [ ] **Step 1: Write the failing tests** in `tests/test_ui_floorplan.py` (offscreen, `qapp` fixture; no main
  window except in the menu tests):
  - `test_menu_entry_only_when_switched_on`: a QMenu and a dummy win: `add_menu_entry` returns None when off
    (`features.DEFAULTS["floorplan"]` monkeypatched False, no `POSTTERRA_FEATURES`);
    with `POSTTERRA_FEATURES=floorplan` it returns an action titled "Floor plan from a picture… (to DXF)".
  - `test_dialog_loads_line_plan_and_summarises`: `FloorPlanDialog(None)`, `load_picture(line_apartment.png)` →
    True; `summary_text()` contains "6 rooms", "6 doors", "5 windows".
  - `test_edit_undo_redo`: delete the first wall via `canvas.item_at` on its middle + `delete_selected()` → one wall
    fewer; `undo()` → back; `redo()` → fewer again.
  - `test_flip_and_rename`: select a door, `flip_selected()` → windows + 1; `rename_room(plan.rooms[0], "Dapur")` →
    the summary is unchanged and `plan.rooms[0].name == "Dapur"`.
  - `test_find_again_asks_and_undoes`: after an edit, `confirm` stubbed to return False → `find_again()` leaves the
    edit in place; stubbed True → the edit is gone; `undo()` → the edit is back.
  - `test_delete_room`: select a room by `item_at` on its label point, `delete_selected()` → rooms − 1.
  - `test_scale_from_known_length`: `add_known_length((0, 0), (100, 0), 2.0)` → `plan.scale.sx == 0.02` and
    `guessed` False.
  - `test_save_dxf_writes_file` and `test_save_dxf_failure_is_reported` (path in a folder that doesn't exist →
    False, the notes line says it couldn't save, `plan` unchanged).
  - `test_bad_picture_message`: `load_picture(text file)` → False and the notes line starts with "Can't read".
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 9: File menu entry in the main window

**Files:**
- Modify: `postterra_sketchmapper/gui.py` (`_build_menu`, File menu, right after the drawing-sheets `try` block)
- Test: `tests/test_ui_floorplan.py` (add two tests)

**Interfaces:**
- Consumes: `ui.floorplan_dialog.add_menu_entry`.

- [ ] **Step 1: Write the failing tests**: `test_main_window_file_menu_has_entry_when_on` (env
  `POSTTERRA_FEATURES=floorplan`, `gui.MainWindow()`, the File submenu of `w.main_menu` has an action whose text
  starts "Floor plan from a picture") and `test_main_window_file_menu_hides_entry_when_off` (monkeypatch
  `features.DEFAULTS["floorplan"]` to False and remove `POSTTERRA_FEATURES`, so it still holds after Task 11).
- [ ] **Step 2: Run** — fail. **Step 3: Re-read `gui.py` around `sheets_window.add_menu_entry(m, self)` right before
  editing**, then insert, right after that `try`/`except` block, the same guarded pattern:
  ```python
        try:  # floor plan from a picture: only while the "floorplan" feature is switched on
            from .ui import floorplan_dialog
            floorplan_dialog.add_menu_entry(m, self)
        except Exception as exc:  # a floor-plan fault must never break the File menu
            print("Floor plan menu:", exc, file=sys.stderr)
  ```
  **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 10: Into the 3D model as rooms with doors and windows

**Files:**
- Create: `postterra_sketchmapper/planpic/to_model.py`
- Test: `tests/test_planpic_3d.py`

**Interfaces:**
- Consumes: `Plan`, `rooms.Room`, `rooms.next_id`, `rectpoly.simplify`, `rectpoly.is_rectilinear`,
  `room_ops._seg_normal`, `designs.design`, `designs.opening_shape`, `designs.build`, `designs._add_component(...,
  undo=False)`, `designs.THRESHOLD`, `designs.MARGIN`.
- Produces: `@dataclass class AddResult: rooms: list[int]; doors: int; windows: int; skipped: int;
  open_left_out: int` and `add_to_project(prj, plan, height: float = 2.7) -> AddResult` — spec "3D model": open
  rooms (`closed` False) left out and counted; one `prj.checkpoint()`, rooms
  with one thickness (median wall thickness in metres, clamped 0.08–0.5), centre-line outlines snapped to wall
  centre lines, `prj.current_layer`, then each opening as `door_panel` (≤ 1.3 m) / `door_sliding` (wider) /
  `window_sliding` (sill 0.9 m) at its width in the room wall it lies in, with `_add_component(..., undo=False)`;
  openings that don't fit are counted in `skipped`; shifted right of existing rooms when they overlap. Raises
  `ValueError` when the plan has no rooms.
- [ ] **Step 1: Write the failing tests** (`Project()` + `new_scene()` as `tests/test_room_project.py` does):
  - `test_line_plan_into_rooms`: converted line plan at the truth scale → 6 rooms added, doors + windows placed
    ≥ 8, `skipped` ≤ 2; each room's `area()` within 10 % of the truth.
  - `test_one_undo_step`: after `add_to_project`, one `prj.undo()` leaves no rooms and no groups.
  - `test_rooms_are_rectilinear_and_ccw`: every added room's outline passes `rectpoly.is_rectilinear` and has
    positive signed area.
  - `test_moved_clear_of_existing_rooms`: adding the same plan twice → the second set doesn't overlap the first.
  - `test_open_rooms_left_out`: a hand-made plan with one closed and one open room → 1 room added,
    `open_left_out == 1`.
- [ ] **Step 2: Run** — fail. **Step 3: Implement.** **Step 4: Run** — pass. **Step 5: No commit.**

---

### Task 11: Final whole-feature review and the switch

**Files:**
- Modify: `postterra_sketchmapper/features.py` (flip `"floorplan"` to True), `README.md` (one row/bullet for the new
  File menu entry, near "Import a DXF drawing…")
- Test: all `tests/test_planpic_*.py` and `tests/test_ui_floorplan.py`, then `tests/test_features*.py` if it exists.

- [ ] **Step 1:** Run every planpic and floorplan test file one at a time; all pass.
- [ ] **Step 2:** Whole-feature review (fresh reviewer): spec coverage, the Review Focus list, offline only, no
  forbidden imports (`grep -r "cv2\|skimage" postterra_sketchmapper/planpic postterra_sketchmapper/ui/floorplan_dialog.py`
  finds nothing), DXF audit clean on both fixtures, overlays checked by eye on both fixtures (offscreen grab of the
  dialog to the scratchpad).
- [ ] **Step 3:** Fix what the review finds; re-run the affected test files.
- [ ] **Step 4:** Flip the switch: `"floorplan": True` and the README entry. Run `tests/test_ui_floorplan.py` again.
- [ ] **Step 5: No commit** (auto-sync ships it).
