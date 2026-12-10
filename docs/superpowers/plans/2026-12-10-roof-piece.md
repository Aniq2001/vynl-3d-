# Roof as a Separate Piece + Roof Tools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A building's roof becomes its own piece that you can select, change, replace or delete without touching the
walls, and a new Roof tool (Shift+R) makes roofs by type, by drag handles and by drawing a ridge.

**Architecture:**
- Pure geometry goes in a new `roofs.py` (`RoofSpec` settings, a `RoofPiece` with its own closed `Solid`, the type /
  drawn / split / join builders) and a new `Solid.from_layers`.
- `outlines.Building` gets a `roof` field. The walls stay in `b.solid` / `b.polygon` as now.
- The project draws, saves, undoes, moves and refits the piece, and routes face edits to the right piece.
- The UI goes in a new mixin, `ui/rooftools.py`, built like `ui/cuttools.py`.

**Tech Stack:** Python 3.13, numpy, shapely 2.2 (`constrained_delaunay_triangles`, polygonize), PySide6, PyVista/VTK,
pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-roof-piece-design.md` (read it first; the "Calls made after the builder
check" section is binding).

## Global Constraints

- App folder: `C:\Users\User\Documents\PostTerra SketchMapper`, package `postterra_sketchmapper`. Run every command from
  there:
  `cd "C:/Users/User/Documents/PostTerra SketchMapper" && QT_QPA_PLATFORM=offscreen python -m pytest <tests> -q`.
- **No commit steps.** An auto-sync job commits and pushes about every 5 minutes. Never `git commit`, stash, reset or
  switch branches. Keep each edit consistent on its own, because a commit can land between two edits.
- Other sessions edit the same files live. **Re-read a file right before editing it.** Edits to shared files (`gui.py`,
  `project.py`, `outlines.py`, `designs.py`, `design_buildings.py`, `design_church.py`, `groups.py`, `export.py`,
  `preset_use.py`, `ui/facetools.py`, `ui/cuttools.py`, `ui/cadtools.py`, `ui/sketchup_extras.py`, `selftest_more.py`,
  `README.md`) are small and anchored.
- CRLF files (`gui.py`, `project.py`, `solid.py`, `wallcut.py`, `ui/*.py`, tests): edit only with the Edit tool,
  never `sed -i`. Write any text with backslashes with Write/Edit, not a Bash heredoc.
- No reversed faces: every roof piece is closed (`Solid.is_closed()`) with `Solid.volume() > 0`.
- Walls never change because of a roof change: wall faces, `CutZone`s, doors and windows, wall colours and textures
  all stay.
- Each user action is one undo step (`project.checkpoint()` once).
- Defaults:
  - thickness 0.2 m;
  - overhang 0.4 m (pitched), 0.3 m (flat slab), 0 m when there is a parapet;
  - pitch: shed 10°, gable 30°, hip 25°, pyramid 30°, mansard 20° upper with a 70° lower slope, gambrel 25° upper
    with a 60° lower slope, butterfly 10°, saw-tooth 25° with 5.0 m bays;
  - parapet walls 0.2 m thick;
  - a Draw ridge point snaps onto a wall line within 0.3 m.
- Roof faces are WALL kind when they are vertical and either stand on the walls' top outline or are taller than
  max(0.5 m, 2 × thickness). All other roof faces are ROOF kind.
- Roof tool: key **Shift+R**, rail button right after Cut. Chip order: Flat · Shed · Gable · Hip · Pyramid · Mansard ·
  Gambrel · Butterfly · Saw-tooth · Draw. Handle grab 8 px; the first 6 px of movement decide the drag direction.
- Window checks that click in 3D go in `selftest_more.py` and run on the hidden desktop only. Helper:
  `C:\Users\User\AppData\Local\Temp\claude\s\444547642982\scratchpad\hidden_desktop.py`. One-check runner pattern:
  `one_check.py` in that folder. Copy both to this session's scratchpad. Never show a window on the user's screen.
- Test windows are closed, never `deleteLater`'d. Stand-in hosts follow `tests/test_ui_cut.py` (a `MADE` list, and
  `shiboken6.delete` in its fixture).
- 16 GB PC: one heavy job at a time. Run the full suite (~9 min) in the background.

## Review Focus

1. **Odd footprints get a type roof**: an L shape, a 48-sided round building, a courtyard (polygon with a hole).
   Expected: a closed piece facing out, or a FaceError sentence. Never a crash or a hole. → Task 2 test
   `test_odd_footprints_closed_or_refused`.
2. **A tiny building with a big overhang or thickness** (a 1.5 × 1 m kiosk, overhang 2 m, thickness 1 m).
   Expected: a closed piece or a FaceError sentence. → Task 2 test `test_tiny_building_closed_or_refused`.
3. **Undo or Open while a roof drag is under way.** Expected: the drag stops and the model is exactly the one before
   the drag. → Task 12 test `test_undo_during_ridge_drag_cancels_it`.
4. **A building on a locked layer, or shut inside a group.** Expected: set / change / delete refuse with the same
   sentence `_face_edit` uses ("Building #N is on a locked layer."). → Task 6 test
   `test_locked_layer_refuses_roof_changes`.
5. **Projects saved before this change** (rows without `"roof"`, joined shaped solids) open unchanged and draw the
   same. → Task 5 test `test_old_rows_open_without_roof`.

---

### Task 1: `Solid.from_layers` (a closed solid between two piecewise-flat surfaces)

**Files:**
- Modify: `postterra_sketchmapper/solid.py`: new classmethod after `from_facets` (around line 380)
- Test: `tests/test_roofs.py` (new)

**Interfaces:**
- Produces: `Solid.from_layers(region: Polygon, top: list[(Polygon, (a, b, c))], bottom: list[(Polygon, (a, b, c))],
  step: float = 0.02) -> Solid`. Each plane is z = a·x + b·y + c. The pieces together cover *region*; small gaps and
  overlaps are fine, as in `from_facets`. Raises `FaceError("The roof's underside comes through its top.")` when
  bottom ≥ top anywhere.

- [ ] **Step 1: Write the failing tests**

```python
from shapely.geometry import box
from postterra_sketchmapper.solid import FaceError, Solid

def _ok(s):
    assert s.is_closed() and s.volume() > 0

def test_from_layers_flat_slab():
    O = box(0, 0, 4, 2)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(O, (0, 0, 2.8))])
    _ok(s)
    assert abs(s.volume() - 1.6) < 1e-6

def test_from_layers_bottom_step_makes_vertical_faces():
    O, F = box(0, 0, 6, 4), box(1, 1, 5, 3)
    ring = O.difference(F)
    s = Solid.from_layers(O, [(O, (0, 0, 3.0))], [(F, (0, 0, 2.0)), (ring, (0, 0, 2.5))])
    _ok(s)
    assert abs(s.volume() - (24 * 0.5 + 8 * 0.5)) < 1e-6
    west = [f for f in range(len(s.faces)) if s.normal(f)[0] < -0.99 and abs(s.centroid(f)[0] - 1.0) < 1e-6]
    assert west and all(2.0 - 1e-6 <= z <= 2.5 + 1e-6 for f in west for z in s.loop_points(f)[:, 2])

def test_from_layers_sloped_gable_slab():
    O = box(0, 0, 10, 6)
    south, north = box(0, 0, 10, 3), box(0, 3, 10, 6)
    top = [(south, (0, 0.5, 6.2)), (north, (0, -0.5, 9.2))]
    bottom = [(south, (0, 0.5, 6.0)), (north, (0, -0.5, 9.0))]
    _ok(Solid.from_layers(O, top, bottom))

def test_from_layers_refuses_inside_out():
    O = box(0, 0, 2, 2)
    with pytest.raises(FaceError, match="underside comes through its top"):
        Solid.from_layers(O, [(O, (0, 0, 1.0))], [(O, (0, 0, 2.0))])
```

- [ ] **Step 2: Run them and see them fail**

Run: `... -m pytest tests/test_roofs.py -q`. Expected: `AttributeError: type object 'Solid' has no attribute 'from_layers'`.

- [ ] **Step 3: Implement `Solid.from_layers` in the style of `from_facets`**

The algorithm (the code doesn't follow from the tests alone):
- Polygonize the region boundary together with every top and bottom piece boundary into cells inside *region*.
- For each cell, find its top owner and its bottom owner by largest overlap.
- Snap node heights to groups per (node, owner) separately for the top and for the bottom, as `from_facets` does.
- Directed edge (p, q) → (top owner, bottom owner) of the cell on its left.
- A boundary edge with no reverse gets an outer wall `[p_bot, q_bot, q_top, p_top]`.
- An interior edge whose top owners differ gets the `from_facets` top step (the face looks toward the lower top;
  where the two cross, it becomes two triangles).
- An interior edge whose bottom owners differ gets a bottom step from the lower bottom to the higher bottom, facing
  the side with the higher bottom. It uses the same quad / two-triangle cases, mirrored.
- Top faces: each top owner's cells unioned, counter-clockwise, at their node heights.
- Bottom faces: the same per bottom owner, loops reversed.
- Check every node: bottom < top − 1e-6, else the FaceError above.
- Finish with `Solid._cleaned(V, faces, drop_degenerate=True).merged_coplanar()`.

- [ ] **Step 4: Run the tests and see them pass**

Run: `... -m pytest tests/test_roofs.py tests/test_solid*.py -q`. Expected: all pass.

---

### Task 2: `roofs.py`: settings, pieces and the roof types

**Files:**
- Create: `postterra_sketchmapper/roofs.py`
- Test: `tests/test_roofs.py`

**Interfaces:**
- Consumes: `Solid.from_layers` (Task 1); `designs._rectangle_axes(poly)`, `designs._plane_through(edge_point,
  inward, slope, eave)`; `design_gothic.spire_roof_facets(poly, values, eave)`; `outlines.ROOF`, `outlines.WALL`.
- Produces:
  - `KINDS = ("flat", "shed", "gable", "hip", "pyramid", "mansard", "gambrel", "butterfly", "sawtooth")`;
    `LABELS` (kind → chip text, plus "spire": "Spire", "drawn": "Drawn", "custom": "Hand-made").
  - `DEFAULT_PITCH`, `LOWER_PITCH = {"mansard": 70, "gambrel": 60}`, `THICKNESS = 0.2`, `OVERHANG = 0.4`,
    `FLAT_OVERHANG = 0.3`, `PARAPET_THICK = 0.2`, `RIDGE_SNAP = 0.3`.
  - `@dataclass(frozen=True) class RoofSpec`, fields:
    - `kind: str`
    - `pitch: float | None = None`
    - `rise: float | None = None`
    - `shift: float = 0.0`
    - `turn: bool = False`
    - `overhang: float | None = None`
    - `thickness: float = THICKNESS`
    - `spacing: float = 5.0`
    - `parapet: float = 0.0`
    - `ridge: tuple = ()`
    - `extra: dict = field(default_factory=dict)`
    - `from_kind: str = ""`
    - methods: `to_dict() -> dict`, `classmethod from_dict(d) -> RoofSpec`
  - `@dataclass(frozen=True) class RoofPiece`, fields `spec: RoofSpec` (resolved: pitch, rise and overhang filled in),
    `solid: Solid`, `outline: Polygon` (the walls' top, F), `eave: float`. Methods:
    - `parametric -> bool` (property)
    - `kinds() -> np.ndarray` (ROOF / WALL per face of `solid`)
    - `top() -> float`
    - `axes() -> (centre (2,), along (2,), across (2,), half_length, half_width)`: F's turned rectangle, with along
      and across swapped when `turn`
    - `ridge_line() -> np.ndarray | None`: (k, 3) points; None for flat and custom
    - `eave_edges() -> list[(a (3,), b (3,), out (2,))]`
    - `pitch_deg() -> float | None`
    - `fits(outline, eave) -> bool` (same within 1 mm)
    - `transformed(a: 4×4) -> RoofPiece`, `moved_z(dz) -> RoofPiece`
    - `with_solid(solid) -> RoofPiece`: a hand edit; kind "custom", `from_kind` set, zones kept on the new solid
    - `to_dict() -> dict`, `classmethod from_dict(d) -> RoofPiece`
  - `walls_top(walls: Solid | None, polygon: Polygon, roof_z: float) -> tuple[Polygon, float]`
  - `build(spec: RoofSpec, outline: Polygon, eave: float) -> RoofPiece` (raises FaceError)
  - `face_kinds(solid: Solid, outline: Polygon, thickness: float) -> np.ndarray`

- [ ] **Step 1: Write the failing tests** (in `tests/test_roofs.py`; `W = box(0, 0, 10, 6)`, eave 6.0)

```python
import math, numpy as np, pytest
from shapely.geometry import Point, Polygon, box
from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.roofs import RoofSpec

W = box(0, 0, 10, 6)

@pytest.mark.parametrize("kind", roofs.KINDS)
def test_every_kind_is_closed_and_faces_out(kind):
    _ok(roofs.build(RoofSpec(kind), W, 6.0).solid)

def test_gable_rise_from_pitch_and_top():
    p = roofs.build(RoofSpec("gable", pitch=30, overhang=0), W, 6.0)
    assert p.spec.rise == pytest.approx(3 * math.tan(math.radians(30)))
    assert p.top() == pytest.approx(6.0 + p.spec.rise + 0.2 / math.cos(math.radians(30)), abs=1e-6)

def test_rise_sets_pitch():
    p = roofs.build(RoofSpec("gable", rise=3.0, overhang=0), W, 6.0)
    assert p.pitch_deg() == pytest.approx(45.0)

def test_shift_moves_the_ridge_across():
    p = roofs.build(RoofSpec("gable", shift=1.0, overhang=0), W, 6.0)
    c, along, across, L, Wd = p.axes()
    mid = p.ridge_line()[:, :2].mean(0)
    assert np.allclose(mid, c + 1.0 * across, atol=1e-6)

def test_turn_puts_the_ridge_across_the_short_side():
    r = roofs.build(RoofSpec("gable", turn=True, overhang=0), W, 6.0).ridge_line()
    d = r[-1, :2] - r[0, :2]
    assert abs(d[0]) < 1e-6 and abs(abs(d[1]) - 6.0) < 1e-6

def test_overhang_reaches_past_the_walls_and_sits_on_them():
    p = roofs.build(RoofSpec("gable", overhang=0.5), W, 6.0)
    lo, hi = p.solid.vertices[:, :2].min(0), p.solid.vertices[:, :2].max(0)
    assert (*lo, *hi) == pytest.approx((-0.5, -0.5, 10.5, 6.5), abs=1e-6)
    seat = [f for f in range(len(p.solid.faces)) if p.solid.normal(f)[2] < -0.999
            and np.allclose(p.solid.loop_points(f)[:, 2], 6.0)]
    assert sum(p.solid.area(f) for f in seat) == pytest.approx(60.0, abs=1e-6)

def test_flat_slab_thickness():
    p = roofs.build(RoofSpec("flat", thickness=0.3), W, 6.0)
    assert p.top() == pytest.approx(6.3) and p.spec.overhang == pytest.approx(0.3)

def test_gable_triangles_are_wall_kind_and_slopes_roof():
    p = roofs.build(RoofSpec("gable", overhang=0), W, 6.0)
    k, s = p.kinds(), p.solid
    ends = [f for f in range(len(s.faces)) if abs(s.normal(f)[0]) > 0.99 and s.area(f) > 1.0]
    assert ends and all(k[f] == WALL for f in ends)
    assert all(k[f] == ROOF for f in range(len(s.faces)) if s.normal(f)[2] > 0.3)

def test_parapet_forces_no_overhang_and_is_wall_coloured():
    p = roofs.build(RoofSpec("flat", parapet=1.0), W, 6.0)
    assert p.spec.overhang == 0.0 and p.top() == pytest.approx(6.0 + 0.2 + 1.0)
    outer = [f for f in range(len(p.solid.faces)) if abs(p.solid.normal(f)[2]) < 0.01
             and W.exterior.distance(Point(*p.solid.centroid(f)[:2])) < 1e-6]
    assert outer and all(p.kinds()[f] == WALL for f in outer)

def test_shift_past_the_walls_is_refused():
    with pytest.raises(FaceError, match="ridge can't go past the walls"):
        roofs.build(RoofSpec("gable", shift=3.0), W, 6.0)

def test_spire_piece():
    _ok(roofs.build(RoofSpec("spire", extra={"sides": 8, "height": 10.0}), box(0, 0, 6, 6), 9.0).solid)

def test_spec_and_piece_round_trip():
    p = roofs.build(RoofSpec("hip", shift=0.5, overhang=0.3), W, 6.0)
    q = roofs.RoofPiece.from_dict(p.to_dict())
    assert q.spec == p.spec and np.allclose(q.solid.vertices, p.solid.vertices) and q.eave == p.eave

def test_walls_top_of_a_block_and_of_a_stepped_solid():
    F, z = roofs.walls_top(None, W, 6.0)
    assert F.equals(W) and z == 6.0
    tower = Solid.from_facets(box(0, 0, 20, 20), 0.0, [(box(0, 0, 20, 20), (0, 0, 5.0)), (box(5, 5, 15, 15), (0, 0, 15.0))])
    F, z = roofs.walls_top(tower, tower.footprint(), 5.0)
    assert z == pytest.approx(15.0) and F.area == pytest.approx(100.0)

# Review Focus 1 and 2
@pytest.mark.parametrize("fp", [Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]),
                                Point(0, 0).buffer(5, 12), box(0, 0, 20, 20).difference(box(8, 8, 12, 12))])
@pytest.mark.parametrize("kind", roofs.KINDS)
def test_odd_footprints_closed_or_refused(fp, kind):
    try:
        _ok(roofs.build(RoofSpec(kind), fp, 6.0).solid)
    except FaceError as e:
        assert str(e).endswith(".") and len(str(e)) > 10

@pytest.mark.parametrize("kind", roofs.KINDS)
def test_tiny_building_closed_or_refused(kind):
    try:
        _ok(roofs.build(RoofSpec(kind, overhang=2.0, thickness=1.0), box(0, 0, 1.5, 1.0), 3.0).solid)
    except FaceError as e:
        assert str(e).endswith(".")
```

- [ ] **Step 2: Run them and see them fail**

Run: `... -m pytest tests/test_roofs.py -q`. Expected: `ModuleNotFoundError: postterra_sketchmapper.roofs`.

- [ ] **Step 3: Implement `roofs.py`**

- **Underside facets**: per kind, the same pieces as `designs.roof_facets`, with the planes through the wall line at
  the eave. Changes from `roof_facets`:
  - `grow = overhang + 1.0`;
  - axes from `_rectangle_axes`, with (a, L) and (b, Wd) swapped when `turn`;
  - the ridge / valley / apex line moved by `shift` along `across`; each side's slope = rise ÷ its own run
    (Wd − shift or Wd + shift);
  - `|shift| ≥ Wd − 0.1` raises `FaceError("The ridge can't go past the walls.")`.
- **Pitch and rise**: rise = tan(pitch) × run, where the run is Wd for gable, hip, pyramid and butterfly; 2·Wd for a
  shed; the bay for a saw-tooth. Mansard / gambrel: rise = d·tan(lower) + (Wd − d)·tan(pitch) with
  d = min(1.2, 0.35·Wd), solved the other way when `rise` is given. An upper pitch ≤ 0 raises
  `FaceError("That ridge is too low for this roof's steep lower slopes.")`.
- **Building the piece**:
  - O = F grown by the overhang with mitred corners (`F.buffer(d, join_style="mitre", mitre_limit=3)`), clipped
    pieces;
  - top = underside c + thickness·√(1 + a² + b²);
  - bottom = `[(F, (0, 0, eave))]` + underside planes over O − F;
  - `Solid.from_layers`.
- **Flat**: the slab is the top at eave + thickness. With `parapet > 0` the overhang is 0, and a parapet ring
  (F − F.buffer(−PARAPET_THICK)) rises to eave + thickness + parapet. Build it with `from_layers`, whose top surface
  has two owners: ring and inner.
- **Spire**: `Solid.from_facets(F, eave, spire_roof_facets(F, extra, eave))` raised to keep the eave, with no
  overhang. It must be closed, else `FaceError("That spire roof didn't come out whole on this building: try another
  number of sides.")`.
- **`face_kinds`**: the rule in Global Constraints. "Stands on the outline" means the face's xy lies within 1 cm of
  F's boundary.
- `kinds()` is kept with `solid.kept("roof_kinds", …)` (it needs the outline: use a key holding F's wkb hash).

- [ ] **Step 4: Run the tests and see them pass**

Run: `... -m pytest tests/test_roofs.py -q`. Expected: all pass.

---

### Task 3: Draw: roof planes from a ridge drawn by hand

**Files:**
- Modify: `postterra_sketchmapper/roofs.py`
- Test: `tests/test_roofs.py`

**Interfaces:**
- Consumes: `build` (Task 2).
- Produces:
  - `drawn_facets(outline: Polygon, eave: float, ridge) -> list[(Polygon, (a, b, c))]`
  - `snap_ridge_point(outline: Polygon, xy, tol: float = RIDGE_SNAP) -> np.ndarray`
  - `build(RoofSpec("drawn", ridge=((x, y, z), ...)), F, eave)` works and uses them, with the overhang strips of
    Task 2's rule: each outline edge carries its neighbouring facet's plane outwards.

- [ ] **Step 1: Write the failing tests**

```python
def test_drawn_peak_is_a_pyramid():
    p = roofs.build(RoofSpec("drawn", ridge=((4, 4, 9.0),), overhang=0), box(0, 0, 8, 8), 6.0)
    _ok(p.solid)
    assert sum(1 for f in range(len(p.solid.faces)) if p.solid.normal(f)[2] > 0.3) == 4

def test_drawn_ridge_inside_makes_hips():
    p = roofs.build(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0)), overhang=0), W, 6.0)
    _ok(p.solid)
    assert sum(1 for f in range(len(p.solid.faces)) if p.solid.normal(f)[2] > 0.3) == 4

def test_drawn_ridge_on_the_walls_makes_gables():
    p = roofs.build(RoofSpec("drawn", ridge=((0, 3, 8.0), (10, 3, 8.0)), overhang=0), W, 6.0)
    s, k = p.solid, p.kinds()
    assert sum(1 for f in range(len(s.faces)) if s.normal(f)[2] > 0.3) == 2
    assert sum(1 for f in range(len(s.faces)) if abs(s.normal(f)[0]) > 0.99 and k[f] == WALL and s.area(f) > 1) == 2

def test_drawn_l_ridge_on_an_l_house():
    L = Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)])
    p = roofs.build(RoofSpec("drawn", ridge=((10, 2, 8.0), (2, 2, 8.0), (2, 10, 8.0)), overhang=0.3), L, 6.0)
    _ok(p.solid)

@pytest.mark.parametrize("ridge", [((12, 3, 8.0),), ((1, 1, 8), (9, 5, 8), (9, 1, 8), (1, 5, 8))])
def test_bad_ridges_are_refused(ridge):
    with pytest.raises(FaceError, match="Draw the ridge inside the walls, without crossing itself"):
        roofs.build(RoofSpec("drawn", ridge=ridge), W, 6.0)

def test_ridge_points_snap_onto_a_wall():
    assert np.allclose(roofs.snap_ridge_point(W, (0.2, 3.0)), (0.0, 3.0))
    assert np.allclose(roofs.snap_ridge_point(W, (0.5, 3.0)), (0.5, 3.0))
```

- [ ] **Step 2: Run them and see them fail** (`... -k drawn or ridge`). Expected: FaceError / AttributeError.

- [ ] **Step 3: Implement**

The region method in the spec's "Draw" section:
1. Ridge points on the outline split those edges.
2. Each outline vertex joins its nearest ridge point.
3. The regions between consecutive joins are bounded by the wall edge and the ridge path.
4. Every region is valid, regions don't overlap each other, and they lie within F. Otherwise raise the FaceError
   above, with a full stop at its end.
5. Each region is triangulated with `shapely.constrained_delaunay_triangles` and gets a plane per triangle from the
   corner heights (eave on the outline, ridge z on the ridge).
6. `merged_coplanar` in `from_layers` joins them back.

- [ ] **Step 4: Run them and see them pass** (`... tests/test_roofs.py -q`).

---

### Task 4: Lifting an old roof off, and joining a piece back

**Files:**
- Modify: `postterra_sketchmapper/roofs.py`
- Test: `tests/test_roofs.py`

**Interfaces:**
- Produces:
  - `split_at(solid: Solid) -> tuple[Solid, Solid | None, float]`: (walls, roof or None, split z), per spec call 1.
    The refusal is `FaceError("This building has walls above its lowest roof, so the roof tools can't lift that roof
    off. Use Push/Pull and Line on it, or pick a roof type to put a new roof on its top.")`.
  - `joined(walls: Solid, roof: Solid) -> Solid`: per spec call 7. Falls back to both shells in one Solid.
  - `whole(b) -> Solid`: building *b*'s walls (`b.solid` or a prism) joined with `b.roof.solid`. Kept on the walls
    solid with `kept`, and checked against the roof solid's identity. Without a roof, this is the walls.

- [ ] **Step 1: Write the failing tests**

```python
from postterra_sketchmapper import designs as ds

def test_split_a_design_gable():
    old = ds.roof_solid(W, "roof_gable", {"pitch": 30}, 0.0, 6.0)
    walls, roof, z = roofs.split_at(old)
    assert z == pytest.approx(6.0)
    _ok(walls); _ok(roof)
    assert walls.volume() == pytest.approx(360.0, abs=1e-6)
    assert walls.volume() + roof.volume() == pytest.approx(old.volume(), abs=1e-6)

def _clipped(poly, key, eave):  # a design roof's pieces kept inside *poly* (roof_facets reach 1 m past it)
    return [(p.intersection(poly), abc) for p, abc in ds.roof_facets(poly, key, {"pitch": 30}, eave)]

def test_split_a_podium_with_a_gabled_tower_keeps_the_tower_walls():
    tower = box(5, 5, 15, 15)
    old = Solid.from_facets(box(0, 0, 20, 20), 0.0,
                            [(box(0, 0, 20, 20).difference(tower), (0, 0, 5.0))] + _clipped(tower, "roof_gable", 15.0))
    walls, roof, z = roofs.split_at(old)
    assert z == pytest.approx(15.0)
    assert np.allclose(roof.vertices[:, :2].min(0), (5, 5)) and np.allclose(roof.vertices[:, :2].max(0), (15, 15))
    _ok(walls); _ok(roof)

def test_split_refuses_walls_above_the_lowest_roof():
    old = Solid.from_facets(box(0, 0, 20, 10), 0.0, _clipped(box(0, 0, 10, 10), "roof_gable", 5.0)
                            + _clipped(box(10, 0, 20, 10), "roof_gable", 8.0))
    with pytest.raises(FaceError, match="walls above its lowest roof"):
        roofs.split_at(old)

@pytest.mark.parametrize("old", [Solid.from_prism(W, 0.0, 6.0), ds.roof_solid(W, "roof_parapet", {}, 0.0, 6.0)])
def test_nothing_to_lift_off_a_flat_top(old):
    walls, roof, z = roofs.split_at(old)
    assert roof is None and walls is old

@pytest.mark.parametrize("overhang", [0.0, 0.4])
def test_joined_is_one_closed_building(overhang):
    walls = Solid.from_prism(W, 0.0, 6.0)
    p = roofs.build(RoofSpec("gable", overhang=overhang), W, 6.0)
    j = roofs.joined(walls, p.solid)
    _ok(j)
    assert j.volume() == pytest.approx(walls.volume() + p.solid.volume(), abs=1e-6)
    if overhang == 0.0:  # the gable end and the wall under it are one face again
        assert sum(1 for f in range(len(j.faces)) if j.normal(f)[0] < -0.99) == 1
```

(Check that the test solids themselves come out closed, with `_ok(old)`, before testing the split.)

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement** `split_at` (cut_walls(z) → faces wholly below / above → each open boundary loop at z
  capped by a flat face (up for the walls, down for the roof) → both parts `_cleaned` and closed, else FaceError),
  `joined` and `whole`.

- [ ] **Step 4: Run them and see them pass** (`... tests/test_roofs.py -q`).

---

### Task 5: The roof on the building: drawn, saved, undone, moved, refitted

**Files:**
- Modify:
  - `postterra_sketchmapper/outlines.py`: `Building.roof`; `BuildingMesh.parts`; `extrude_buildings`
  - `postterra_sketchmapper/openings.py`: keep `parts` in both `BuildingMesh(...)` calls
  - `postterra_sketchmapper/project.py`: `_building_row`, `_building_from_row`, `_transform_building`, `_with_solid`,
    `_rebuild`, `_mesh_objects`, `preview_objects`, new `_refit_roofs`, `last_roof_note`
- Test: `tests/test_project_roofs.py` (new)

**Interfaces:**
- Consumes: `roofs.build`, `RoofPiece.fits / transformed / moved_z / kinds / top / to_dict / from_dict`,
  `roofs.walls_top`.
- Produces:
  - `Building.roof: RoofPiece | None = None`
  - `BuildingMesh.parts: np.ndarray | None = None` (0 walls, 1 roof, per triangle)
  - every building surface object from `_mesh_objects` has `roof_part` (bool array per triangle)
  - `Project.last_roof_note: str`
  - `Project._refit_roofs() -> None`, called first in `_rebuild()`

- [ ] **Step 1: Write the failing tests**

```python
from dataclasses import replace
from shapely.geometry import box
from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec

def _house(spec=RoofSpec("gable")):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    piece = roofs.build(spec, *roofs.walls_top(None, b.polygon, b.roof_z))
    prj.buildings[0] = replace(b, roof=piece, top_z=piece.top())
    prj._rebuild()
    return prj, prj.buildings[0]

def test_mesh_carries_the_roof_as_part_one():
    prj, b = _house()
    bm = prj.building_mesh
    assert bm.parts is not None and (bm.parts == 1).any() and (bm.parts == 0).any()
    assert set(bm.kinds[bm.parts == 1]) >= {ROOF, WALL}
    assert all(hasattr(o, "roof_part") for o in prj.model_objects())

def test_save_open_round_trip(tmp_path):
    prj, b = _house(RoofSpec("hip", shift=0.5))
    prj.save(tmp_path / "h.ptsm")
    q = Project.open(tmp_path / "h.ptsm").buildings[0]
    assert q.roof.spec == b.roof.spec and np.allclose(q.roof.solid.vertices, b.roof.solid.vertices)

def test_old_rows_open_without_roof():  # Review Focus 5
    from postterra_sketchmapper.project import _building_from_row, _building_row
    row = _building_row(_house()[1]); row.pop("roof")
    assert _building_from_row(row).roof is None

def test_undo_brings_the_roof_back():
    prj, b = _house()
    prj.checkpoint(); prj.buildings[0] = replace(b, roof=None); prj._rebuild()
    assert prj.undo() and prj.buildings[0].roof is not None

def test_move_and_rotate_carry_the_roof():
    prj, b = _house()
    prj.move_buildings([b.id], 5.0, 2.0)
    assert np.allclose(prj.buildings[0].roof.solid.vertices[:, :2].min(0), b.roof.solid.vertices[:, :2].min(0) + (5, 2))
    prj.rotate_buildings([b.id], 90.0)
    assert prj.buildings[0].roof.fits(*roofs.walls_top(None, prj.buildings[0].polygon, prj.buildings[0].roof_z))

def test_wall_height_change_refits_a_parametric_roof():
    prj, b = _house()
    prj.set_building_height(b.id, 8.0)
    r = prj.buildings[0].roof
    assert r.eave == pytest.approx(8.0) and r.spec.kind == "gable"
    assert prj.buildings[0].top_z == pytest.approx(r.top())

def test_a_roof_that_no_longer_fits_stays_and_says_so():
    prj, b = _house(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0))))
    prj.push_pull_wall(b.id, 0, 1, -7.0)  # the east wall in past the ridge's end
    r = prj.buildings[0].roof
    assert r.spec.kind == "custom" and "no longer fits the walls" in prj.last_roof_note
```

(`push_pull_wall(bid, ring, edge, distance)` is the existing plain-block wall push; pick the edge index of the east
wall from `b.polygon`.)

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement**
  - `extrude_buildings`: after a building's walls, add `b.roof.solid.triangles()` with `b.roof.kinds()[owner]`,
    parts 1. The walls have parts 0.
  - `openings.py`: carry `parts` through.
  - `_mesh_objects`: `obj.roof_part = (bm.parts[mask] == 1) if bm.parts is not None else zeros`.
  - Rows: `"roof": None | piece.to_dict()`.
  - `_transform_building`: `roof=b.roof.transformed(a)`.
  - `_with_solid` and `_refit_roofs`: `top_z = max(walls top, roof top)`.
  - `_refit_roofs`, per building with a roof whose `fits(*walls_top(...))` is False:
    - parametric: `roofs.build(spec, F, eave)`, plus `wallcut.recut` of its zones;
    - custom, or on FaceError: `moved_z(eave − old eave)`, `with_solid` → custom;
    - `last_roof_note = "The roof no longer fits the walls, so it stays as it was. Pick a roof type to fit it
      again."` (cleared to "" at the start of each `_rebuild`).
  - `_state` copies `replace(b)`. That is enough, because pieces are frozen.

- [ ] **Step 4: Run them and see them pass**, plus the neighbours:
  `... tests/test_project_roofs.py tests/test_project*.py tests/test_outlines*.py tests/test_openings*.py -q`.

---

### Task 6: Project roof actions (set, change, delete, hand edit, old roofs)

**Files:**
- Modify: `postterra_sketchmapper/project.py` (new section "roof pieces", next to "SketchUp-style face editing")
- Test: `tests/test_project_roofs.py`

**Interfaces:**
- Consumes: Tasks 2–5; `designs.openings_on`, `designs.cut_openings`, `wallcut.recut`.
- Produces (each one undo step; id, colours, textures and stickers kept):
  - `Project.set_roof(bid: int, spec: RoofSpec, checkpoint: bool = True) -> Building`
  - `Project.change_roof(bid: int, checkpoint: bool = True, base=None, **settings) -> Building`
    (settings = RoofSpec field names). On a custom roof it raises `FaceError("Hand-made roof · pick a type to start
    again from settings (your hand edits will go)")`.
  - `Project.delete_roof(bid: int) -> Building`: the walls stay; nothing to delete raises
    `ValueError(f"Building #{bid} has no roof piece.")`.
  - `Project.roof_face_edit(bid: int, fn, checkpoint: bool = True, base=None) -> Building`: fn(roof Solid) → Solid;
    the piece becomes custom.
  - `Project.lifted(b: Building) -> Building`: an old joined roof as a custom piece (spec calls 1–2), no checkpoint.
  - `Project.last_recut: tuple[int, int]` (kept, lost), set after every rebuild from settings.

- [ ] **Step 1: Write the failing tests**

```python
def test_set_change_delete_are_one_undo_step_each():
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    n = len(prj._undo)
    prj.set_roof(b.id, RoofSpec("gable")); assert len(prj._undo) == n + 1
    prj.change_roof(b.id, rise=2.5); assert len(prj._undo) == n + 2
    assert prj.buildings[0].roof.spec.rise == pytest.approx(2.5)
    prj.delete_roof(b.id); assert len(prj._undo) == n + 3 and prj.buildings[0].roof is None
    prj.undo(); assert prj.buildings[0].roof.spec.rise == pytest.approx(2.5)
    prj.redo(); assert prj.buildings[0].roof is None

def test_walls_colours_textures_and_cuts_stay():
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.cut_shape(b.id, (5, 0, 3), (0, -1, 0), [(4, 0, 2), (6, 0, 2), (6, 0, 4), (4, 0, 4)], -0.3)
    brick = SurfaceTexture(np.zeros((4, 4, 3), np.uint8), 1.0, 1.0, "Brick")
    prj.building_textures[b.id] = {"walls": brick}
    prj.colors[WALL] = (200, 10, 10)
    walls = prj.buildings[0].solid
    prj.set_roof(b.id, RoofSpec("hip")); prj.change_roof(b.id, overhang=0.8); prj.set_roof(b.id, RoofSpec("shed"))
    after = prj.buildings[0]
    assert after.solid is walls and after.solid.zones == walls.zones
    assert prj.building_textures[b.id]["walls"] is brick and prj.colors[WALL] == (200, 10, 10)

def test_an_old_joined_roof_is_lifted_off_in_the_same_step():
    import postterra_sketchmapper.designs as ds
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj._face_edit(b.id, lambda s: ds.roof_solid(b.polygon, "roof_gable", {"pitch": 30}, 0.0, 6.0))  # the old way
    n = len(prj._undo)
    prj.set_roof(b.id, RoofSpec("hip"))
    assert len(prj._undo) == n + 1 and prj.buildings[0].roof.spec.kind == "hip"
    assert prj.buildings[0].solid.volume() == pytest.approx(360.0, abs=1e-6)

def test_an_old_roof_that_cant_be_lifted_falls_back_to_a_block_with_its_openings():
    ...  # the two-eave solid of Task 4 as b.solid, with one Cut below the low eave;
    # set_roof(gable) works, the cut is back (zones), and "other wall edits were lost" in prj.last_roof_note

def test_hand_edit_makes_it_custom_then_a_type_starts_again():
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable"))
    prj.roof_face_edit(b.id, lambda s: s.move_vertices([int(np.argmax(s.vertices[:, 2]))], (0, 0, 1.0)))
    r = prj.buildings[0].roof
    assert r.spec.kind == "custom" and r.spec.from_kind == "gable"
    with pytest.raises(FaceError, match="Hand-made roof"):
        prj.change_roof(b.id, rise=2.0)
    prj.set_roof(b.id, RoofSpec("gable")); assert prj.buildings[0].roof.parametric

def test_roof_cuts_come_back_after_a_rebuild():
    ...  # set gable (overhang 0), cut a 1 m circle in the west gable triangle with prj.cut_shape (routed to the roof
    # in Task 8, so this test lands with Task 8), change_roof(rise=3.0): last_recut == (1, 0), roof zones == 1

def test_locked_layer_refuses_roof_changes():  # Review Focus 4
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_layer_locked(b.layer, True)
    for act in (lambda: prj.set_roof(b.id, RoofSpec("gable")), lambda: prj.delete_roof(b.id)):
        with pytest.raises(ValueError, match="locked layer"):
            act()
```

Fill in the two `...` tests with real assertions, as their comments say.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.**
  - One private `_roof_edit(bid, make_piece, checkpoint, base)` that does the lock checks of `_face_edit`, then
    `lifted`, then the checkpoint, then the swap, then `_rebuild`.
  - `set_roof` → `roofs.build(spec, *walls_top)`.
  - `change_roof` → `replace(spec, **settings)` then build.
  - The fallback for a roof that can't be split is spec call 2. Its note:
    `"The old roof couldn't be lifted off, so the walls were rebuilt up to the eaves with their doors, windows and
    cuts; other wall edits were lost (Undo brings them back)."`

- [ ] **Step 4: Run them and see them pass.**

---

### Task 7: Designs roofs and ready buildings make pieces

**Files:**
- Modify:
  - `postterra_sketchmapper/designs.py`: `apply_roof`; a new `ROOF_KIND` map from design key to `RoofSpec`
  - `postterra_sketchmapper/design_buildings.py`: `place_building`; keep `preview` as it is
  - `ui/designtools.py`: the roof-placed hint reads `prj.last_recut`, as now
- Tests to update: `tests/test_designs.py`, `test_design_gothic.py`, `test_design_church.py`, `test_project_cut.py`,
  `test_steep_roofs.py`, `test_ornament.py`, `test_design_materials.py`, `test_preset_use.py`,
  `test_wallcut_preview.py`, `test_window_speed.py`

**Interfaces:**
- Consumes: `Project.set_roof` (Task 6).
- Produces:
  - `designs.ROOF_KIND = {"roof_gable": "gable", "roof_hip": "hip", "roof_shed": "shed", "roof_pyramid": "pyramid",
    "roof_mansard": "mansard", "roof_gambrel": "gambrel", "roof_butterfly": "butterfly", "roof_sawtooth": "sawtooth",
    "roof_parapet": "flat", "roof_spire": "spire"}`
  - `designs.roof_spec(key, values) -> RoofSpec`. The pitch maps across; mansard / gambrel `pitch` = the design's
    "top" and `extra["lower"]` = its "pitch"; parapet → `parapet` + `thickness` = the design's "thick"; spire →
    `extra` = its values. Design roofs keep **no overhang** (`overhang=0`), so they look as they do today.
  - `apply_roof(prj, key, bid, values=None) -> Building` = `prj.set_roof(bid, roof_spec(key, values))`.
  - `place_building`: walls = `Solid.from_prism(poly, base, base + height)` with the openings cut in, plus
    `roof=roofs.build(roof_spec(p.roof, p.roof_values), poly, base + height)` when `p.roof`, all in its one undo
    step.

- [ ] **Step 1: Write the failing tests** (in `tests/test_designs.py`)

```python
@pytest.mark.parametrize("key", list(ds.ROOF_KIND))
def test_roof_designs_make_a_piece_and_leave_the_walls(key):
    prj = Project(); b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    walls = ds.apply_roof(prj, key, b.id).solid
    nb = prj.buildings[0]
    assert nb.roof is not None and nb.roof.spec.kind == ds.ROOF_KIND[key]
    assert nb.solid is walls and (walls is None or walls.volume() == pytest.approx(360.0))

def test_a_ready_house_has_a_gable_piece_and_its_windows_in_the_walls():
    prj = Project()
    b, groups, skipped = db.place_building(prj, "house_gable", (0.0, 0.0, 0.0))
    assert b.roof.spec.kind == "gable" and not skipped and b.solid.zones is None
    assert len(prj._undo) == 1
```

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement**, then go through the listed old tests. Each one that reads
  `apply_roof(...).solid` / `place_building(...)[0].solid` as the joined building now reads `roofs.whole(b)` (or
  `b.roof.solid` where it checks only the roof). Each must keep checking what it checked. Don't weaken any assertion.

- [ ] **Step 4: Run them and see them pass:**
  `... tests/test_designs.py tests/test_design_gothic.py tests/test_design_church.py tests/test_project_cut.py
  tests/test_steep_roofs.py tests/test_ornament.py tests/test_design_materials.py tests/test_preset_use.py
  tests/test_wallcut_preview.py tests/test_window_speed.py tests/test_roofs.py tests/test_project_roofs.py -q`.

---

### Task 8: Tools find faces in both pieces; openings and cuts across the eave

**Files:**
- Modify:
  - `postterra_sketchmapper/project.py`: `cut_shape`, `push_pull_face`, `split_face`, `offset_face`, `move_edge`,
    `surface_kind_at`, new `piece_at`, `view_solid`
  - `postterra_sketchmapper/designs.py`: `wall_frame`, a new `cut_opening_at` used by `place_in_wall` (line ~1770)
  - `postterra_sketchmapper/ornament.py`: `place` (line ~1084)
  - `ui/facetools.py`: `_face_under` (line ~154), `_edge_under`, live drag solid (lines ~611, ~631)
- Test: `tests/test_project_roofs.py`, `tests/test_roof_routing.py` (new)

**Interfaces:**
- Consumes: Tasks 4–6.
- Produces:
  - `Project.view_solid(bid) -> Solid`: `roofs.whole(b)`, for finding faces and drawing outlines.
  - `Project.piece_at(bid, point, normal) -> "roof" | "walls"`: "roof" when the roof solid has a face at *point*
    (`face_at`, tol 0.05) that is not a WALL-kind face standing flush on the walls' outline (spec call 5).
  - Face edits route by `piece_at`: a roof gets `roof_face_edit`; the walls get `_face_edit`. Push/Pull of a flush
    roof face pushes the wall under it (a point 1 cm below the eave on the same plane). Its roof refits (parametric),
    or its flush face is pushed by the same distance (custom).
  - Cut-like edits (`cut_shape`, `designs.cut_opening_at(prj, bid, key, axes, vals)`, ornament placing) clip the
    outline at the eave plane in the face's plane:
    - the part below goes to the walls (`plan_cut` / `draw_on_face` + `push_pull` on the walls' face);
    - the part above goes to the roof's face there, with the same depth;
    - it is all one checkpoint;
    - if a part has no face in its piece, `FaceError("That doesn't fit on the wall.")`.
  - After any rebuild from settings, openings from `openings_on` that reach above the eave are cut into the new roof
    again, and that counts in `last_recut`.

- [ ] **Step 1: Write the failing tests** (`tests/test_roof_routing.py`; a 10 × 6 × 6 m house with
  `set_roof(gable, overhang=0)`, ridge along x, gable ends at x = 0 and x = 10)

```python
def test_a_cut_in_the_gable_triangle_goes_into_the_roof():
    ...  # circle r 0.5 at (0, 3, 6.9) on the west end, normal (-1, 0, 0), depth -0.3:
    # prj.buildings[0].solid is unchanged, roof.solid.zones has 1 zone, roof stays parametric

def test_a_rose_window_across_the_eave_is_cut_into_both():
    ...  # circle r 1.0 at (0, 3, 6.0): walls zones 1, roof zones 1, one new undo step;
    # roofs.whole(b) is closed and its volume = before − the hole's volume (±1e-6)

def test_push_pull_of_a_gable_triangle_pushes_the_end_wall():
    ...  # push_pull_face at (0, 3, 6.5) normal (-1,0,0) by 1.0: footprint x0 == -1.0, roof refitted (parametric,
    # roof bounds x0 == -1.0)

def test_line_on_a_roof_slope_is_a_roof_hand_edit():
    ...  # split_face on the south slope: walls unchanged, roof.spec.kind == "custom"

def test_paint_kind_of_a_gable_triangle_is_walls_and_a_slope_roof():
    ...  # surface_kind_at(...) == "walls" at (0, 3, 6.5) normal (-1,0,0); "roof" on a slope

def test_door_design_still_fits_on_a_gable_end_wall():
    ...  # ds.opening_place(prj, "door_panel", bid, (0, 3, 1.0), (-1, 0, 0)) works and its cut goes into the walls
```

Fill each `...` with real assertions as described.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.**
  - `wall_frame` uses `prj.view_solid(bid)`, so the gable end is one face, as today.
  - `FaceTools._face_under` / `_edge_under` / the live Push/Pull preview use `view_solid`. The final edit goes through
    the routing above.
  - `_edge_under` on a roof edge → `move_edge` → `roof_face_edit`.

- [ ] **Step 4: Run them and see them pass**, plus
  `tests/test_wallcut*.py tests/test_cut_zones.py tests/test_project_cut.py tests/test_ui_cut.py tests/test_designs.py
  tests/test_ornament.py tests/test_roof_edge_and_select_move.py -q`.

---

### Task 9: Everything else that reads a building's faces

**Files:**
- Modify:
  - `design_church.py` `snap_to_ridge` (line ~366): use the roof piece's level edges when there is one
  - `export.py` `outline_3d_lines` (line ~66): use `roofs.whole(b)`
  - `ui/communitytools.py` (line ~318): `roofs.whole(b).triangles()`
  - `groups.py` hash (line ~94) and `_items_points` (line ~266): include `b.roof.solid`
  - `preset_use.py` (line ~335): `replace(b, layer=DEFAULT_LAYER, roof=None, solid=roofs.whole(b))` when `b.roof`
  - `gui.py` `_outline_polylines`: `self.project.view_solid(b.id)` for a building with a roof
  - `ui/tray.py` (line ~440): the Shape row shows `"Faces (shaped)"` / `"Block"` + `" · roof: <LABELS[kind]>"`
- Test: `tests/test_roof_readers.py` (new)

**Interfaces:**
- Consumes: `roofs.whole`, `RoofPiece`.

- [ ] **Step 1: Write the failing tests**
  - `test_cross_snaps_to_the_roof_pieces_ridge`: a gable piece; `snap_to_ridge(prj, <a cross key in ON_RIDGE>, hit on
    the south slope)` returns a point with z == the ridge's z (±1e-6).
  - `test_3d_dxf_outline_includes_the_roof`: the max z in `outline_3d_lines(b)` == `b.roof.top()`.
  - `test_group_hash_changes_with_the_roof`: the hash before and after `change_roof(rise=…)` differs.
  - `test_preset_building_arrives_joined`: through the preset content path, the building has `roof is None` and a
    closed `solid` whose volume equals walls + roof.
  - `test_shared_triangles_include_the_roof`: the communitytools triangle count == walls + roof triangles.

- [ ] **Step 2: Run them and see them fail. Step 3: Implement. Step 4: Run them and see them pass**, plus
  `tests/test_groups*.py tests/test_preset*.py tests/test_export*.py tests/test_community*.py
  tests/test_design_church.py -q`.

---

### Task 10: Select a roof; Delete removes just the roof

**Files:**
- Modify:
  - `gui.py`: `_model_hit` (add `"roof": bool` from `obj.roof_part[cell]`), the select branch of `click_at`
    (~4600), `_render_outlines_now` / `_render_dimensions`, `delete_selection`, `new_scene` / `_project_opened`
    (clear it)
  - `ui/sketchup_extras.py` `view_menu_at`: "Delete roof" and "Roof tool…" (switches to the Roof tool with that
    roof being edited) when the hit is a roof piece
- Create: `postterra_sketchmapper/ui/roofsel.py` (mixin `RoofSelect`: selection state, highlight + labels text,
  delete)
- Test: `tests/test_ui_roofs.py` (new, offscreen stand-in), `selftest_more.check_select_a_roof_and_delete_it`
  (hidden desktop)

**Interfaces:**
- Produces:
  - `win.selected_roof: int | None`
  - `RoofSelect.select_roof(bid)`, `RoofSelect.clear_roof_selection()`, `RoofSelect.delete_selected_roof() -> bool`
  - `roof_labels(piece) -> list[tuple[np.ndarray, str]]`: label points and texts. Texts:
    `f"{LABELS[kind]} roof"`, `f"pitch {pitch:.0f}°"`, `f"ridge {rise:.2f} m"`, `f"eaves {overhang:.2f} m"`.
    Flat roofs show the thickness (and the parapet) instead of pitch and ridge.

- [ ] **Step 1: Write the failing tests**
  - In `tests/test_ui_roofs.py`, with a stand-in host as in `test_ui_cut.py`:
    - `select_roof(bid)` sets `selected_roof`;
    - `roof_labels(gable piece)` has the four texts with the right numbers;
    - `delete_selected_roof()` calls `project.delete_roof` (roof None, walls the same object, one undo step) and
      clears `selected_roof`.
  - In `selftest_more.py`, `check_select_a_roof_and_delete_it`:
    - Real window, a gabled house. A click on the south slope gives `win.selected_roof == bid` and the building's row
      selected; the highlight polylines lie on the roof only (min z ≥ eave − 0.01).
    - Delete leaves the roof None and the walls the same.
    - A click on a wall selects the building with `selected_roof is None`.
    - The right-click menu on the roof has "Delete roof".
    - Undo brings the roof back.

- [ ] **Step 2: Run them and see them fail** (pytest; and the check through `hidden_desktop.py` + `one_check.py`).

- [ ] **Step 3: Implement** (the highlight is the piece's `feature_edges`, drawn the way `highlight_actor` is now).

- [ ] **Step 4: Run them and see them pass.**
  - pytest: `tests/test_ui_roofs.py tests/test_ui_cut.py tests/test_roof_edge_and_select_move.py -q`
  - hidden desktop: `python -I <scratch>/hidden_desktop.py --log <scratch>/roofsel.log roofdesk <python.exe>
    -u <scratch>/one_check.py check_select_a_roof_and_delete_it`
  - Expected: `PASS check_select_a_roof_and_delete_it`.

---

### Task 11: The Roof tool: rail button, key, chips, value bar, click to put a roof on

**Files:**
- Create:
  - `postterra_sketchmapper/ui/rooftools.py`: mixin `RoofTools`, `RoofChips(Segmented)`, `RoofBar(QWidget)`,
    `_RoofKeys(QObject)`
  - `postterra_sketchmapper/icons/roof.svg`: our own 24 × 24 outline of a house roof, in the rail's stroke style
- Modify:
  - `gui.py`: `TOOLS` (after "cut": `("roof", "Roof", "Shift+R", "Pick a roof type in the chips, then click a
    building · drag the ridge up or down, or across · drag an eaves edge out for the overhang · Tab: next type ·
    then type an exact value")`); `MODEL_TOOLS` gets "roof"; the mixin in `MainWindow`'s bases; `_init_roof_tools()`
    next to `_init_cut_tools()`; `set_mode` → `_roof_mode_changed`; `click_at` → `_roof_click` before the cut
    branch; the free-view placement call next to `_place_cut_chips`
  - `ui/theme.py` `TOOL_ICONS["roof"] = "roof"`
  - `ui/cadtools.py` `_cmd_submit`: `_roof_typed(text)` right after `_cut_typed`
- Test: `tests/test_ui_roofs.py`

**Interfaces:**
- Consumes: `Project.set_roof / change_roof / delete_roof`, `roofs.KINDS / LABELS`, `RoofPiece` accessors.
- Produces:
  - `ROOF_CHIPS = roofs.KINDS + ("drawn",)` (the chip text "Draw"); `SHAPE_KEY = "roof/kind"` in `store.settings()`
  - `RoofTools.roof_kind: str`, `choose_roof_kind(kind)`, `next_roof_kind()`
  - `RoofTools.roof_editing: int | None` (the building whose roof shows handles)
  - `RoofTools._roof_click(x, y, ctrl) -> bool`, `_roof_typed(text) -> bool`, `_roof_mode_changed(mode)`
  - `RoofBar` with `pitch`, `ridge`, `overhang`, `thickness`, `parapet` value boxes (QDoubleSpinBox) and a
    `turn_btn`:
    - `show_piece(piece)` fills them, and shows the hand-made sentence instead on a custom roof;
    - `edited(name, value)` is a signal → `change_roof`.

- [ ] **Step 1: Write the failing tests** (stand-in host like `test_ui_cut.Host`; `_roof_click` gets the hit through
  a stubbed `_model_hit` returning `{"bid", "pos", "normal", "roof"}`)
  - `test_roof_tool_in_tools_rail_and_key`: `"roof"` is in `[t[0] for t in gui.TOOLS]` right after "cut", with key
    "Shift+R"; `"roof" in gui.MODEL_TOOLS`; `TOOL_ICONS["roof"] == "roof"` and the icon file exists.
  - `test_chips_and_tab_cycle_and_are_remembered`: the chips' texts == `[LABELS[k] for k in KINDS] + ["Draw"]`; Tab
    goes to the next; `store.settings().value("roof/kind")` follows.
  - `test_click_puts_the_lit_type_on_and_edits_it`: chip Hip, then a click on a block puts a hip on (one undo step)
    and `roof_editing == bid`; a second click with Gable lit changes the type (one more step).
  - `test_value_bar_changes_the_roof`: setting `ridge` to 2.5 → `rise == 2.5`; turn → `spec.turn` flips; each one
    undo step.
  - `test_typed_values`: `_roof_typed("30°")` and `_roof_typed("30d")` → pitch 30; `_roof_typed("2.5")` right after
    a ridge drag → rise 2.5 (Task 12 adds the drag; here, with no drag, a plain number sets the rise).
  - `test_hand_made_roof_bar_says_so`: a custom roof → the bar shows "Hand-made roof · pick a type to start again
    from settings (your hand edits will go)", and its value boxes are disabled.
  - `test_delete_and_esc`: with `roof_editing` set, Delete removes the roof; Esc clears `roof_editing`.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement**, modelled on `ui/cuttools.py` (`CutChips`, `_place_cut_chips`, `_CutKeys`). The value bar
  sits under the chips with the same glass attach. Both show while the tool is "roof", or while `selected_roof` is set
  in Select.

- [ ] **Step 4: Run them and see them pass**, plus `tests/test_ui_cut.py tests/test_toolrail*.py
  tests/test_toolfinder*.py -q`. Check that Find a tool lists "Roof"; if it reads `tool_actions`, a test assertion
  covers it.

---

### Task 12: Drag handles on the roof (ridge height, ridge across, overhang), live

**Files:**
- Modify: `postterra_sketchmapper/ui/rooftools.py`
- Test: `tests/test_ui_roofs.py`, `selftest_more.check_roof_tool_handles_drag` (hidden desktop)

**Interfaces:**
- Consumes: `RoofPiece.ridge_line() / eave_edges() / axes()`, `Project.change_roof(..., checkpoint=False, base=...)`,
  `Project.building_pose`, the `LiveBuilding` mixin (`_live_show(bid, V, F, K)`, `_live_clear()`).
- Produces:
  - `RoofTools._roof_handle_at(x, y) -> dict | None`: `{"kind": "ridge" | "eave", "bid", "point", "edge"}`, within
    8 px on screen
  - VTK observers at priority 26 (press / move / release), as `_cut_vtk_*`
  - drag state `self._roof_drag`; the first 6 px decide ridge "rise" or "shift" (the screen direction of `across` vs
    up)
  - `_roof_typed` after a drag sets that quantity exactly

- [ ] **Step 1: Write the failing tests** (stand-in host; `_roof_handle_at` and the display↔world helpers stubbed as
  in `test_ui_cut`'s pixel→metre map)
  - `test_ridge_drag_up_sets_the_rise`: a press on the ridge, a move 40 px up (= 0.4 m), release → rise + 0.4 (±0.01),
    one undo step.
  - `test_ridge_drag_across_sets_the_shift`: the same sideways → shift ≈ the move.
  - `test_eave_drag_out_sets_the_overhang`.
  - `test_typed_after_a_drag_is_exact`: after the ridge drag, `_roof_typed("3")` → rise 3.0, still one more undo step
    in all.
  - `test_undo_during_ridge_drag_cancels_it` (Review Focus 3): mid-drag, `undo()` through the window's undo path
    → `_roof_drag is None`, the live mesh is cleared, and the building is the one before the drag.
  - `test_handles_hidden_on_a_hand_made_roof`: `_roof_handle_at` → None for a custom roof.

- [ ] **Step 2: Run them and see them fail.**

- [ ] **Step 3: Implement.**
  - Live: each mouse move does `change_roof(..., checkpoint=False, base=pose)` on a copy, and `_live_show` of that
    building's walls + new roof triangles.
  - Release: one checkpoint and `change_roof`.
  - `gui.undo` / `redo` / open call `_roof_interrupted()` like `_cut_interrupted`.
  - Handles are drawn as lines + dots (actor name `"roof_handles"`) on the edited roof.

- [ ] **Step 4: Run them and see them pass**, and run `check_roof_tool_handles_drag` on the hidden desktop. That
  check clicks a house with Gable, drags the ridge up 60 px, drags an eaves edge out, and Ctrl+Z twice gets back to
  the plain gable. Expected: `PASS`.

---

### Task 13: Draw a roof by hand (the Draw chip)

**Files:**
- Modify: `postterra_sketchmapper/ui/rooftools.py`
- Test: `tests/test_ui_roofs.py`, `selftest_more.check_roof_draw_a_hip_by_hand` (hidden desktop)

**Interfaces:**
- Consumes: `roofs.snap_ridge_point`, `RoofSpec("drawn", ridge=...)`, `Project.set_roof`.
- Produces:
  - Draw state `self._roof_draw = {"bid", "pts": [xy...], "stage": "points" | "lift", "z"}`.
  - Points: a click on the building (roof or wall top) starts it. Points are picked on the plane z = eave (the walls'
    top) and snapped with `snap_ridge_point`. A preview line runs at eave + 0.05.
  - Enter or a double-click ends the points (one point + Enter = a peak). Then "lift": the mouse's height above the
    first point sets z (live preview through `_live_show`). A click, or a typed number (the height above the eaves),
    ends it with one `set_roof`. Esc drops it.

- [ ] **Step 1: Write the failing tests**
  - `test_draw_two_points_then_type_height_makes_a_drawn_roof`: the points (2, 3), (8, 3) on a 10 × 6 house, Enter,
    `_roof_typed("2")` → `roof.spec.kind == "drawn"`, ridge z == eave + 2, one undo step.
  - `test_draw_one_point_is_a_peak`.
  - `test_a_point_near_a_wall_snaps_onto_it`: (0.2, 3) → (0, 3).
  - `test_draw_refused_outside_the_walls_says_why`: a point at (12, 3) → the hint has "Draw the ridge inside the
    walls"; the project is unchanged.
  - `test_esc_drops_the_drawing`.

- [ ] **Step 2: Run them and see them fail. Step 3: Implement. Step 4: Run them and see them pass**, and run
  `check_roof_draw_a_hip_by_hand` on the hidden desktop: real clicks draw a two-point ridge inside a house, lift it,
  and you get 4 sloping faces. Expected: `PASS`.

---

### Task 14: Docs, the window self-test list, pictures, the full suite

**Files:**
- Modify:
  - `README.md`: a **Roof** (Shift+R) entry after **Cut**, plus a line in "Roofs by hand" pointing to Draw
  - `selftest_more.py` `CHECKS`: add the three new checks
- Create (scratchpad, not the repo): `shots_roof.py`, the picture script, modelled on `shots_cut.py`
- Side-session note: `roof-piece-for-other-sessions.md` in the shared notes folder. It tells the SketchUp-tools
  session (Solid Tools / Round Corner) that buildings now have `b.roof`, and to use `roofs.whole(b)` for the whole
  shape and `Project.roof_face_edit` for roof edits.

- [ ] **Step 1: Pictures on the hidden desktop** (never on the user's screen):
  1. the Roof tool chips + value bar + handles on a gable house;
  2. a hip with a 0.8 m overhang;
  3. a roof drawn by hand on an L-shaped house;
  4. a selected roof with its labels;
  5. the walls left with a flat top after Delete.
  - Run: `python -I <scratch>/hidden_desktop.py --log <scratch>/shots_roof.log roofshots <python.exe> -u
    <scratch>/shots_roof.py <scratch>/roof_shots`.
  - Expected: 5 PNGs, and the log ends without a traceback. Look at each picture before sending.

- [ ] **Step 2: Full suite in the background**
  - Run: `cd "C:/Users/User/Documents/PostTerra SketchMapper" && QT_QPA_PLATFORM=offscreen python -m pytest -q -p
    no:cacheprovider > <scratch>/full_suite.log 2>&1` with `run_in_background`.
  - Expected: `passed`, with no failures or errors. Check the tail of the log.

- [ ] **Step 3: The whole window self-test on the hidden desktop.** Run
  `python -m postterra_sketchmapper --selftest <png>` through `hidden_desktop.py` (only after the full suite has
  finished). Expected: it ends with every check passed.

- [ ] **Step 4: Send the pictures** with SendUserFile (`display: "render"`, one call, a one-line caption), and write
  the side-session note.
