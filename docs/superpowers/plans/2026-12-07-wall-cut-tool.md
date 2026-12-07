# Wall Cut Tool Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Cut tool (key U) that draws a Square, Circle, Curve or Free-draw shape on a building face and pushes it in,
pulls it out or opens it right through, live and in one Undo step; cut sides keep the wall's look and come back after a
roof change.

**Architecture:** Pure geometry in a new `wallcut.py` (outlines, plan/cut/recut, a fast `CutPreview`), a small `CutZone`
record carried by `Solid` (it decides the kind of cut faces and lets `apply_roof` re-cut), one `Project.cut_shape`
call per cut, and a `CutTools` window mixin in `ui/cuttools.py` that hooks into `gui.py` the way `SketchUpTools` does.
The live drag draws only the building being cut; Push/Pull's face drag gets the same "only this building" redraw.

**Tech Stack:** Python 3.13, numpy, shapely 2 (`constrained_delaunay_triangles`), PySide6, PyVista/VTK, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-wall-cut-tool-design.md` (approved 2026-12-07).

## Global Constraints

- App root: `C:\Users\User\Documents\Vynl 3D`, package `postterra_sketchmapper`. Run tests from the app root:
  `python -m pytest tests/<file> -q` (tests/conftest.py sets `QT_QPA_PLATFORM=offscreen` and a temp `POSTTERRA_HOME`).
- **Never commit by hand**: an auto-sync job commits and pushes every ~5 minutes. Each "Checkpoint" step below means:
  the task's tests pass, then `git log -1 --stat` within ~5 minutes shows the files.
- **Other sessions edit the same files live**: re-read a file right before editing it; edit with the Edit tool.
  CRLF files (`gui.py`, `project.py`, `solid.py`, `designs.py`, `outlines.py`, `ui/facetools.py`, `ui/cadtools.py`,
  `ui/components.py`, `selftest_more.py`) must keep CRLF: never `sed -i`; Bash heredocs collapse `\\` (use Write/Edit).
- **No reversed faces**: every cut keeps the solid closed (`Solid.is_closed()`) with positive volume.
- **Colours and textures stay**: the building keeps its id; cut faces take the kind of the face they were cut from.
- **Never pop a window**: window pictures and the self-test run on a hidden desktop (scratch `hidden_desktop.py`,
  launched through `bash.exe`); unit tests use offscreen Qt.
- **One heavy job at a time** on this 16 GB PC: no full pytest while another session's full run or build is going.
- Numbers from the spec (put them in `wallcut.py` as constants): `SIDE = 0.04` m, `MIN_SIDES = 48`,
  `MAX_SIDES = 144`, `SILL = 0.02`, `WALL_LEFT = 0.02` (wall left round a through hole, and how far short of the
  back a too-deep push stops), `SNAP_BACK = 0.05` m, `ZONE_TOL = 1e-3`, free draw `KEEP = 0.02`, two Chaikin passes,
  `SIMPLIFY = 0.005`; preview area per kind within 1 %; a preview frame under 50 ms.
- UI words (exact): tool label `Cut`, key `U`, chips `Square`, `Circle`, `Curve`, `Free draw`; typed `through` or `t`.

## Review Focus

1. A new cut overlapping an earlier cut or a Designs door/window recess on the same wall: the shape is cut to the face
   under the first click, the solid stays closed (test in Task 3: `test_a_cut_over_an_earlier_cut_stays_closed`).
2. A shape drawn across two facets of a many-sided (curved) wall: it is cut to the clicked facet only, closed
   (Task 3: `test_a_shape_on_a_16_sided_wall_is_cut_to_its_facet`).
3. A building with its own wall texture: preview and result show the wall texture on the cut sides (Task 5:
   `test_preview_objects_use_the_buildings_own_textures`; Task 3 checks the result's kinds).
4. Esc during the push, then Ctrl+Z: nothing was changed and the Undo stack is as before (Task 7:
   `test_esc_during_the_push_changes_nothing_and_adds_no_undo_step`).
5. A cut building moved, turned or mirrored, then given a new roof: the cuts come back in the right place (Task 4:
   `test_cuts_follow_a_move_and_a_mirror_then_come_back_after_a_roof`).

---

### Task 1: Shape outlines (`wallcut.py`)

**Files:**
- Create: `postterra_sketchmapper/wallcut.py`
- Test: `tests/test_wallcut.py`

**Interfaces:**
- Produces (all return `(N, 2)` float arrays, counter-clockwise, no repeated last point, in a face's own (u, v) axes):
  - `round_sides(radius: float) -> int` = `clip(ceil(2*pi*radius / SIDE), MIN_SIDES, MAX_SIDES)`
  - `square_outline(a, b, square: bool = False) -> np.ndarray` (4 corners; `square` makes both sides the longer one,
    keeping the drag's directions)
  - `circle_outline(centre, radius: float) -> np.ndarray` (`round_sides(radius)` points)
  - `curve_outline(points, straight=()) -> np.ndarray` (closed curve through every point; `straight` = indices i of
    sides points[i] -> points[i+1] that stay straight)
  - `free_outline(points) -> np.ndarray`
  - All raise `solid.FaceError` for a shape under 1 cm across or under 3 distinct points.

- [ ] **Step 1: Write the failing tests** in `tests/test_wallcut.py`:

```python
def test_circle_gets_more_sides_as_it_grows():
    assert len(wc.circle_outline((0, 0), 0.2)) == 48
    assert len(wc.circle_outline((0, 0), 0.5)) == 79  # ceil(2π·0.5 / 0.04)
    assert len(wc.circle_outline((0, 0), 3.0)) == 144

def test_circle_is_round_and_counter_clockwise():
    c = wc.circle_outline((1, 2), 0.5)
    assert np.allclose(np.hypot(c[:, 0] - 1, c[:, 1] - 2), 0.5)
    assert Polygon(c).exterior.is_ccw and Polygon(c).area == pytest.approx(math.pi * 0.25, rel=0.002)

def test_square_from_two_corners_in_any_order_and_kept_square():
    assert Polygon(wc.square_outline((2, 1), (0, 0))).bounds == (0, 0, 2, 1)
    assert Polygon(wc.square_outline((0, 0), (2, -1), square=True)).bounds == (0, -2, 2, 0)
    assert Polygon(wc.square_outline((0, 0), (2, 1))).exterior.is_ccw

def test_curve_runs_through_every_point_and_bends_softly():
    pts = [(0, 0), (2, 0), (2, 2), (0, 2)]
    c = wc.curve_outline(pts)
    assert all(np.min(np.hypot(*(c - p).T)) < 1e-9 for p in pts)
    assert Polygon(c).is_valid and Polygon(c).exterior.is_ccw
    assert max_turn_deg(c) < 20.0  # helper in the test: largest angle between consecutive sides

def test_curve_straight_sides_stay_straight():  # an arched window: flat bottom and jambs
    pts = [(0, 0), (2, 0), (2, 1.5), (1, 2.5), (0, 1.5)]
    c = wc.curve_outline(pts, straight={0, 1, 4})
    i = index_of(c, (0, 0))
    assert np.allclose(c[(i + 1) % len(c)], (2, 0))  # nothing between the bottom corners
    assert Polygon(c).area > 2 * 1.5  # the round top adds area over the rectangle

def test_free_draw_drops_jitter_smooths_and_closes():
    t = np.linspace(0, 2 * math.pi, 400, endpoint=False)
    pts = np.column_stack([np.cos(t), np.sin(t)]) + np.random.default_rng(1).normal(0, 0.002, (400, 2))
    out = wc.free_outline(pts)
    assert Polygon(out).is_valid and Polygon(out).exterior.is_ccw and 30 <= len(out) < 400
    assert Polygon(out).area == pytest.approx(math.pi, rel=0.03)

def test_free_draw_figure_eight_keeps_the_bigger_loop():
    big = [(np.cos(a) * 2 + 2, np.sin(a) * 2) for a in np.linspace(math.pi, -math.pi, 60)]
    small = [(np.cos(a) * 0.5 - 0.5, np.sin(a) * 0.5) for a in np.linspace(0, 2 * math.pi, 30)]
    out = wc.free_outline(big + small)
    assert Polygon(out).is_valid and Polygon(out).area == pytest.approx(math.pi * 4, rel=0.05)

@pytest.mark.parametrize("fn, args", [(wc.free_outline, ([(0, 0), (0.001, 0)],)),
                                      (wc.square_outline, ((0, 0), (0.005, 2))),
                                      (wc.circle_outline, ((0, 0), 0.004))])
def test_tiny_shapes_are_refused(fn, args):
    with pytest.raises(FaceError):
        fn(*args)
```

- [ ] **Step 2: Run them to see them fail.** `python -m pytest tests/test_wallcut.py -q` → FAIL (no module
  `postterra_sketchmapper.wallcut`).

- [ ] **Step 3: Implement the five functions.** Curve: centripetal Catmull-Rom (alpha 0.5), closed, each curved side
  sampled with `clip(ceil(chord / SIDE), 8, 64)` steps, the clicked points kept exactly; straight sides are just their
  two ends. Free draw: keep a point only when ≥ `KEEP` from the last kept one, two closed Chaikin passes, shapely
  `simplify(SIMPLIFY)`, then `buffer(0)` and the largest polygon; `orient(…, 1.0)` everywhere.

- [ ] **Step 4: Run them to see them pass.** `python -m pytest tests/test_wallcut.py -q` → all pass.

- [ ] **Step 5: Checkpoint** (auto-sync shows `wallcut.py` and `tests/test_wallcut.py`).

---

### Task 2: Cut zones on `Solid`

**Files:**
- Modify: `postterra_sketchmapper/solid.py` (class `Solid`: `__slots__`, `__init__`, `copy`, `to_dict`, `from_dict`,
  `transformed`, `scaled_z`, `roof_faces`; new `CutZone`, `Solid.with_zones`)
- Modify: `postterra_sketchmapper/project.py` (`_with_solid`, about line 314)
- Test: `tests/test_cut_zones.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class CutZone` in `solid.py`: `outline: np.ndarray` (N, 3) world points on the cut face's
    plane, CCW seen from outside; `normal: np.ndarray` (3,) outward normal of the face that was cut; `depth: float`
    (signed: < 0 in, > 0 out; for through, minus the thickness); `through: bool`; `kind: str` (`"wall"` | `"roof"`).
    Methods: `to_dict() -> dict`, `from_dict(d) -> CutZone`, `transformed(a: 4x4) -> CutZone` (reverses the outline when
    `det < 0`), `scaled_z(base, factor) -> CutZone` (normal re-worked from the scaled outline), `holds(point) -> bool`
    (point's plane offset `t = (p - outline[0]) · normal` within `[min(depth, 0) - ZONE_TOL, max(depth, 0) + ZONE_TOL]`
    and its foot inside the outline buffered by `ZONE_TOL`).
  - `Solid.zones`: `None` (not set) or a tuple of `CutZone`; `Solid(vertices, faces, zones=None)`;
    `Solid.with_zones(zones) -> Solid` (shares vertices/faces). `copy`, `to_dict` (key `"z"` only when zones),
    `from_dict` (no `"z"` → `None`), `transformed`, `scaled_z` carry zones.
  - `Solid.roof_faces()`: after the current rules, a face whose `centroid` is held by a zone gets that zone's kind
    (`"wall"` → False, `"roof"` → True). `heights()` and `outlines.extrude_buildings` follow without changes.
  - `project._with_solid(b, solid)`: when `solid.zones is None` and `b.solid` has zones, the new solid takes them
    (before `heights()` runs). A solid with `zones == ()` keeps `()`.

- [ ] **Step 1: Write the failing tests** (`block()` = `Solid.from_prism(box(0, 0, 10, 8), 0, 6)`;
  `ring(c, r)` = a circle on the south wall, y = 0, in 3D; `recess(s, depth)` = `draw_on_face` + `push_pull` by hand):

```python
def test_round_hole_sides_are_wall_and_the_eave_stays():
    s = recess(block(), -0.3)
    up = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.3 and s.centroid(f)[1] > 0.001]
    assert up and all(s.roof_faces()[up])  # today's rule: the lower half of the hole is roof
    z = s.with_zones((CutZone(ring((5, 3), 1), np.array([0, -1, 0.]), -0.3, False, "wall"),))
    assert not any(z.roof_faces()[up]) and z.heights()[1] == pytest.approx(6.0)

def test_a_pulled_out_bump_keeps_the_eave():
    s = recess(block(), 0.4).with_zones((CutZone(ring((5, 3), 1), np.array([0, -1, 0.]), 0.4, False, "wall"),))
    assert s.heights() == pytest.approx((0.0, 6.0, 6.0))

def test_zones_are_saved_and_old_files_have_none():
    s = block().with_zones((zone(),))
    back = Solid.from_dict(s.to_dict())
    assert len(back.zones) == 1 and np.allclose(back.zones[0].outline, s.zones[0].outline)
    assert Solid.from_dict({"v": s.to_dict()["v"], "f": s.faces}).zones is None

def test_zones_follow_move_turn_mirror_and_height():
    s = block().with_zones((zone(),))
    moved = s.transformed(translate(5, 1, 0))
    assert np.allclose(moved.zones[0].outline, s.zones[0].outline + [5, 1, 0])
    mirrored = s.transformed(np.diag([-1.0, 1, 1, 1]))
    assert Polygon(mirrored.zones[0].outline[:, [0, 2]] * [-1, 1]).exterior.is_ccw  # still CCW seen from outside
    tall = s.scaled_z(0.0, 1.5)
    assert tall.zones[0].outline[:, 2].max() == pytest.approx(s.zones[0].outline[:, 2].max() * 1.5)

def test_with_solid_carries_zones_into_a_later_edit_but_not_over_an_explicit_set():
    b = _with_solid(Building(...block…), block().with_zones((zone(),)))
    assert len(_with_solid(b, block()).solid.zones) == 1
    assert _with_solid(b, block().with_zones(())).solid.zones == ()
```

- [ ] **Step 2: Run them to see them fail.** `python -m pytest tests/test_cut_zones.py -q` → FAIL (no `CutZone`).

- [ ] **Step 3: Implement `CutZone`, the `zones` slot and the carry rules** as listed under Interfaces. Every other
  `Solid(...)` call site stays as it is (zones `None` = "carry from before" in `_with_solid`).

- [ ] **Step 4: Run them, then the solid/face suites.** `python -m pytest tests/test_cut_zones.py
  tests/test_project_faces.py tests/test_wall_lines.py tests/test_designs.py tests/test_design_gothic.py -q` → pass.

- [ ] **Step 5: Checkpoint.**

---

### Task 3: The cut (`wallcut.plan_cut`, `wallcut.cut`, `Project.cut_shape`)

**Files:**
- Modify: `postterra_sketchmapper/wallcut.py`
- Modify: `postterra_sketchmapper/project.py` (new `cut_shape` next to `draw_on_face`, about line 900)
- Test: `tests/test_wallcut.py`, `tests/test_project_cut.py`

**Interfaces:**
- Consumes: Task 1 outlines; Task 2 `CutZone`, `Solid.with_zones`.
- Produces:
  - `@dataclass class CutPlan`: `face: int`, `outline: np.ndarray` (N, 2) in the face's axes after cutting to the face
    and the sill rule, `o, u, v, n` (the face's `polygon2d` origin/axes and normal), `kind: str`,
    `inside: bool` (the outline keeps `WALL_LEFT` of face all round), `thickness: float | None` (distance along `-n`
    to the first face behind, smallest over the outline points and its middle), `back: int | None` (that face, when
    every point lands on it), `through_reason: str | None` (None when a through cut is allowed), and
    `max_depth: float` (`thickness - WALL_LEFT`, or inf). Method `points3d() -> (N, 3)`.
  - `plan_cut(s: Solid, f: int, outline3d, tris=None) -> CutPlan` (`tris` = optional `(V, F)` triangles of `s` to
    ray-cast against, so a caller can reuse the building mesh). Raises `FaceError("Draw the shape on the face.")`.
  - `cut(s: Solid, plan: CutPlan, depth: float, through: bool = False) -> Solid`: `depth == 0` → the shape only drawn
    as its own face (no zone); `depth < 0` clamps to `-plan.max_depth`; `through=True` needs `plan.through_reason is
    None` else `FaceError(plan.through_reason)`. Returns the new solid with `zones = (s.zones or ()) + (zone,)`.
  - `Project.cut_shape(bid: int, point, normal, outline3d, depth: float, through: bool = False) -> Building`: one
    `_face_edit` (one checkpoint) doing `plan_cut` + `cut`.
- Sill rule: on a wall face (`|n_z| < 0.3`) whose lowest point is the building's base, an outline reaching lower than
  base + `SILL` is clipped to base + `SILL`.
- Through geometry: replace the front face by (face − shape), the back face by (back − shape projected along `-n`
  onto its plane), and add one side quad per outline edge between the two rings (the way `designs.cut_openings`
  builds recess sides), then `Solid._cleaned`. Refusals (exact `through_reason` text): `"Leave 2 cm of wall round a
  hole through"`, `"The back isn't one flat wall behind the shape"`, `"A hole through goes through a wall, not a roof
  or floor"`. (The spec's "would cut the building in two" can't happen: the 2 cm of wall left round the hole keeps
  the solid in one piece, so it needs no check.)

- [ ] **Step 1: Write the failing tests** (`area` = `Polygon(outline).area` of the shape used):

```python
def test_circle_pushed_in_is_a_closed_recess():
    s = block(); f = s.face_at((5, 0, 3), (0, -1, 0)); plan = wc.plan_cut(s, f, ring((5, 3), 1))
    out = wc.cut(s, plan, -0.3)
    assert out.is_closed() and out.volume() == pytest.approx(480 - area * 0.3, rel=1e-6)
    assert len(out.zones) == 1 and out.zones[0].kind == "wall" and out.zones[0].depth == pytest.approx(-0.3)

def test_circle_pulled_out_is_a_closed_bump():
    assert wc.cut(s, plan, 0.4).volume() == pytest.approx(480 + area * 0.4, rel=1e-6)

def test_through_a_block_makes_a_tunnel():
    out = wc.cut(s, plan, 0.0, through=True)
    assert plan.thickness == pytest.approx(8.0) and out.is_closed()
    assert out.volume() == pytest.approx(480 - area * 8.0, rel=1e-6)
    north = out.face_at((5, 8, 0.5), (0, 1, 0)); assert len(out.faces[north]) == 2  # a hole loop
    assert out.zones[0].through and out.heights()[1] == pytest.approx(6.0)

def test_through_is_refused_with_a_reason():
    touching = wc.plan_cut(s, f, rect3d((0, 1), (2, 3)))      # runs onto the west edge
    assert touching.through_reason == "Leave 2 cm of wall round a hole through"
    stepped = Solid.from_prism(Polygon([(0, 0), (10, 0), (10, 8), (5, 8), (5, 7), (0, 7)]), 0, 6)
    across = wc.plan_cut(stepped, stepped.face_at((5, 0, 3), (0, -1, 0)), ring((5, 3), 1))
    assert across.through_reason == "The back isn't one flat wall behind the shape"
    with pytest.raises(FaceError):
        wc.cut(stepped, across, 0.0, through=True)
    on_roof = wc.plan_cut(s, s.face_at((5, 4, 6), (0, 0, 1)), roof_ring((5, 4), 1))
    assert on_roof.through_reason == "A hole through goes through a wall, not a roof or floor"

def test_round_cut_sides_draw_no_lines():
    lines = facetools.solid_edge_lines(wc.cut(s, plan, -0.3), lift=0.0)
    inside = [l for l in lines if all(0.001 < p[1] < 0.299 for p in l)]  # strictly between the wall (y 0) and the back
    assert inside == []  # only the rim and the back ring are drawn

def test_a_door_to_the_floor_keeps_a_2cm_sill_and_the_footprint():
    plan = wc.plan_cut(s, f, rect3d((4, 0), (5, 2.1)))
    assert plan.outline[:, 1].min() == pytest.approx(0.02)  # v is up, origin at the face's corner on the ground
    out = wc.cut(s, plan, -0.3); assert out.footprint().area == pytest.approx(80.0)

def test_a_push_past_the_back_stops_2cm_short():
    assert wc.cut(s, plan, -9.0).volume() == pytest.approx(480 - area * 7.98, rel=1e-6)

def test_a_cut_over_an_earlier_cut_stays_closed():
    one = wc.cut(s, plan, -0.3)
    g = one.face_at((5.5, 0, 3.0), (0, -1, 0))
    two = wc.cut(one, wc.plan_cut(one, g, rect3d((5.5, 2), (7, 4))), -0.2)
    assert two.is_closed() and len(two.zones) == 2

def test_a_shape_on_a_16_sided_wall_is_cut_to_its_facet():
    t = Solid.from_prism(regular_polygon((0, 0), 8.0, sides=16), 0, 10)
    f = t.face_at(…facet middle…); out = wc.cut(t, wc.plan_cut(t, f, ring_on_facet(t, f, r=1.5)), -0.3)
    assert out.is_closed()

def test_project_cut_is_one_undo_step_keeps_textures_and_saves(tmp_path):
    prj = Project(); prj.new_scene(); prj.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    prj.set_surface_texture("walls", brick_img, 2, 2, "Brick", building_ids=[1])
    n = len(prj._undo)
    b = prj.cut_shape(1, (5, 0, 3), (0, -1, 0), ring((5, 3), 1), -0.3)
    assert b.id == 1 and len(prj._undo) == n + 1
    walls = [o for o in prj.model_objects() if "Brick" in o.name]
    assert walls and any(cut_face_triangles_in(o) for o in walls)  # the hole's sides are drawn with the brick
    prj.save(tmp_path / "c.ptsm"); assert len(Project.open(tmp_path / "c.ptsm").building(1).solid.zones) == 1
    prj.undo(); assert prj.building(1).solid is None
    prj.redo(); assert len(prj.building(1).solid.zones) == 1

def test_depth_zero_keeps_the_shape_as_its_own_face():
    b = prj.cut_shape(1, (5, 0, 3), (0, -1, 0), ring((5, 3), 1), 0.0)
    assert len(b.solid.faces) == 7 and not b.solid.zones
```

- [ ] **Step 2: Run them to see them fail.** `python -m pytest tests/test_wallcut.py tests/test_project_cut.py -q`.

- [ ] **Step 3: Implement `CutPlan`, `plan_cut`, `cut`, `Project.cut_shape`.** Ray-cast with numpy Möller–Trumbore
  over `tris` (or `s.triangles()`), ignoring hits on face `f`'s plane; the back face is `s.face_at(mean hit, tol=0.01)`
  and must hold every projected point with `WALL_LEFT` margin. In/out go through `draw_on_face` + `push_pull` (as
  `designs.cut_opening` does); through builds the faces directly as described above.

- [ ] **Step 4: Run them to see them pass**, then `tests/test_project_faces.py tests/test_designs.py -q`.

- [ ] **Step 5: Checkpoint.**

---

### Task 4: Cuts come back after a roof change

**Files:**
- Modify: `postterra_sketchmapper/wallcut.py` (`recut`)
- Modify: `postterra_sketchmapper/designs.py` (`apply_roof`, about line 1898)
- Modify: `postterra_sketchmapper/ui/designtools.py` (the roof message, about line 289)
- Test: `tests/test_project_cut.py`

**Interfaces:**
- Consumes: Task 3 `plan_cut`, `cut`; Task 2 zones.
- Produces: `recut(s: Solid, zones) -> tuple[Solid, int, int]` (solid with the zones that came back, kept, lost): each
  zone in order, `f = s.face_at(outline middle, zone.normal, tol=0.05)`; no face or a `FaceError` → lost.
  `apply_roof` re-cuts the old solid's zones after `cut_openings`, returns the solid `with_zones(kept ones)`, and sets
  `prj.last_recut = (kept, lost)` (`(0, 0)` when there were none). The roof message adds
  `" · {kept} cut(s) back in"` and, when lost, `" · {lost} cut(s) didn't fit the new roof"`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_a_designs_roof_brings_the_cuts_back():
    prj.cut_shape(1, (5, 0, 3), S, ring((5, 3), 1), -0.3); prj.cut_shape(1, (2, 0, 1), S, rect3d((1.5, 0), (2.5, 2.1)), -0.3)
    v = prj.building(1).solid.volume()
    b = ds.apply_roof(prj, "roof_hip", 1)
    assert prj.last_recut == (2, 0) and len(b.solid.zones) == 2 and b.solid.is_closed()
    assert recess_volume(b.solid) == pytest.approx(480 - v, rel=1e-3)  # helper: volume lost to the two cuts

def test_a_cut_on_the_old_flat_roof_cannot_come_back():
    prj.cut_shape(1, (5, 4, 6), (0, 0, 1), roof_ring((5, 4), 1), -0.3)
    ds.apply_roof(prj, "roof_hip", 1); assert prj.last_recut == (0, 1)

def test_undo_after_a_roof_brings_back_the_old_roof_and_cuts():
    …cut…; ds.apply_roof(prj, "roof_hip", 1); prj.undo()
    assert prj.building(1).solid.zones and prj.building(1).top_z == pytest.approx(6.0)

def test_make_block_drops_the_cuts():
    …cut…; assert prj.make_block(1).solid is None

def test_cuts_follow_a_move_and_a_mirror_then_come_back_after_a_roof():
    …cut…; prj.move_buildings([1], 5.0, 1.0); new, _ = prj.mirror_items([1], [], (0, -100), (0, 100))
    b = ds.apply_roof(prj, "roof_hip", new[0]); assert prj.last_recut == (1, 0) and b.solid.is_closed()
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `recut`, the `apply_roof` change and the message.**
- [ ] **Step 4: Run them, then `tests/test_designs.py tests/test_design_gothic.py -q`** → pass.
- [ ] **Step 5: Checkpoint.**

---

### Task 5: The live preview (`wallcut.CutPreview`, `Project.preview_objects`)

**Files:**
- Modify: `postterra_sketchmapper/wallcut.py`
- Modify: `postterra_sketchmapper/project.py` (split `_building_mesh_objects` into `_mesh_objects(bm, hidden, plain)`
  used by it; new `preview_objects`)
- Test: `tests/test_wallcut_preview.py`

**Interfaces:**
- Consumes: Task 3 `CutPlan`, `cut`.
- Produces:
  - `class CutPreview(s: Solid, plan: CutPlan, V, F, kinds)` where `V, F, kinds` are the building's own triangles
    and kinds (from `prj.building_mesh` rows with `building_ids == bid`). At init it drops the triangles lying on face
    `plan.face` (plane distance < 1e-5 and middle inside its outline) and makes the fixed pieces once (front face
    minus shape, the shape's cap triangles in 2D, and for through the back face minus the hole). `exact: bool` is
    True when `not plan.inside`: then `mesh()` runs the real `cut` + triangles (a shape on an edge).
  - `CutPreview.mesh(depth: float, through: bool = False) -> tuple[V, F, kinds]` (kinds use `outlines.WALL/ROOF/FLOOR`;
    the cut's own triangles take the plan's kind).
  - `Project.preview_objects(bid: int, V, F, kinds) -> list` of `exp.SceneObject` exactly as `model_objects` would
    draw that building (its own textures and colours), via `_mesh_objects(BuildingMesh(V, F, kinds, ids))`.

- [ ] **Step 1: Write the failing tests:**

```python
@pytest.mark.parametrize("depth, through", [(-0.3, False), (0.4, False), (0.0, True)])
def test_preview_covers_the_same_surfaces_as_the_cut(depth, through):
    real = outlines.extrude_buildings([_with_solid(b, wc.cut(s, plan, depth, through))])
    V, F, K = wc.CutPreview(s, plan, *own_tris(prj, 1)).mesh(depth, through)
    for kind in (WALL, ROOF, FLOOR):
        assert area(V, F[K == kind]) == pytest.approx(area(real.vertices, real.faces[real.kinds == kind]), rel=0.01)

def test_a_preview_frame_is_quick_on_a_busy_building():
    b = place_office(prj)  # design_buildings.place_building(prj, "office", (0, 0, 0)): 88 recesses
    pv = wc.CutPreview(b.solid, plan_on_its_south_wall, *own_tris(prj, b.id))
    times = [timed(pv.mesh, -0.05 * k) for k in range(1, 11)]
    assert sorted(times)[5] < 0.05

def test_a_shape_on_the_edge_uses_the_exact_path():
    pv = wc.CutPreview(s, wc.plan_cut(s, f, rect3d((0, 1), (2, 3))), *own_tris(prj, 1))
    assert pv.exact and area_of(pv.mesh(-0.3)) == pytest.approx(area_of_real_cut, rel=1e-6)

def test_preview_objects_use_the_buildings_own_textures():
    prj.set_surface_texture("walls", brick_img, 2, 2, "Brick", building_ids=[1])
    objs = prj.preview_objects(1, *wc.CutPreview(s, plan, *own_tris(prj, 1)).mesh(-0.3))
    assert any("Brick" in o.name for o in objs)
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement `CutPreview` and `preview_objects`** (no shapely or triangulation inside `mesh()` on the
  fast path: only numpy offsets of the fixed pieces).
- [ ] **Step 4: Run them, then `tests/test_project_faces.py tests/test_design_materials.py -q`** → pass.
- [ ] **Step 5: Checkpoint.**

---

### Task 6: The Cut tool: picking a shape and drawing it on a face

**Files:**
- Create: `postterra_sketchmapper/ui/cuttools.py` (`CutTools` mixin, `CutChips` glass chip row)
- Create: `postterra_sketchmapper/icons/scissors.svg` (Tabler "scissors", same format as `icons/square.svg`)
- Modify: `postterra_sketchmapper/gui.py`: `TOOLS` gets `("cut", "Cut", "U", "Draw a square, circle, curve or free
  shape on a wall, then push it in, pull it out or right through · Tab: next shape")` after `"offset"`;
  `MODEL_TOOLS` gets `"cut"`; `MainWindow` bases get `CutTools`; `__init__` calls `self._init_cut_tools()` after
  `_init_sketchup_tools()`; `set_mode` calls `self._cut_mode_changed(mode)`; `click_at` routes `mode == "cut"` to
  `self._cut_click(x, y, ctrl)` before the `_in_plan` check; `_on_mouse_move` calls `self._cut_move(x, y)`.
- Modify: `postterra_sketchmapper/ui/theme.py` (`TOOL_ICONS["cut"] = "scissors"`)
- Modify: `postterra_sketchmapper/ui/components.py` (`_tool_chosen`: `if self._cut_key(mode): return` first)
- Modify: `postterra_sketchmapper/ui/cadtools.py` (`_cmd_submit`: `self._cut_typed(text)` before `_su_typed`)
- Modify: `postterra_sketchmapper/ui/navigation.py` (`_tool_busy`: `or getattr(self, "_cut", None) is not None`)
- Test: `tests/test_ui_cut.py` (a `Host(CutTools, QtWidgets.QWidget)` stand-in as in `tests/test_ui_ornament.py`,
  with `_face_under` / `_on_face_plane` returning set values and a fake plotter)

**Interfaces:**
- Consumes: Task 1 outlines; `FaceTools._face_under(x, y)` dict `{"bid", "solid", "face", "pos", "normal"}`,
  `_on_face_plane(x, y, fd)`, `_show_preview(lines, label_pts, labels)`, `_snap_step()`.
- Produces (state and methods Task 7 builds on):
  - `CUT_SHAPES = ("square", "circle", "curve", "free")`, labels `Square`, `Circle`, `Curve`, `Free draw`;
    `self.cut_shape_kind` (setting `cut/shape`, default `"square"`); `next_cut_shape()` (Tab while no shape is under
    way).
  - `self._cut`: `None` or `{"stage": "draw" | "push", "fd": face dict, "shape": kind, "pts": [2D points in the face
    axes], "straight": set, "outline": (N, 2) once closed}`.
  - `_cut_closed(outline2d)`: called when a shape closes; Task 7 fills it in (here it only stores the outline and
    sets `stage = "push"`).
  - Free draw uses VTK observers at priority 26 (press / move / release, like `SketchUpTools._walk_press`): a press on
    a face in Free draw starts a stroke, moves add points, release closes it; clicks without moving place corners.
  - Square: two clicks or typed `w,h` (Shift = square). Circle: centre click, then a click or typed radius. Curve:
    clicks, L / A via `_cut_key("line" | "curve")`, the first point or Enter closes. A cyan preview with the size label
    follows the mouse (`_show_preview`).

- [ ] **Step 1: Write the failing tests:**

```python
def test_tab_cycles_the_shapes_and_is_remembered(host): …next_cut_shape() ×4 → square, circle, curve, free, square;
    a new Host reads the setting back

def test_the_chip_row_shows_only_while_cut_is_the_tool(host): set_mode("cut") → chips visible, lit chip text
    "Square"; set_mode("select") → hidden

def test_square_by_two_clicks_closes_with_its_outline(host):
    host._cut_click(…), host._cut_click(…)  # face points (4, 0, 1) then (6, 0, 2.5)
    assert host._cut["stage"] == "push" and Polygon(host._cut["outline"]).area == pytest.approx(3.0)

def test_square_typed_size_and_circle_typed_radius(host): "2,1.5" → area 3.0; circle centre then "0.5" →
    79 sides

def test_curve_l_makes_the_next_side_straight(host): clicks + _cut_key("line") → straight contains that side

def test_free_draw_stroke_closes_on_release(host): press, 200 moves round a circle, release → stage "push",
    outline valid

def test_esc_while_drawing_drops_the_shape_and_changes_nothing(host): escape → host._cut is None and
    host.project._undo unchanged

def test_a_click_off_any_building_hints_and_starts_nothing(host): host.face = None → hint mentions "wall", _cut None
```

- [ ] **Step 2: Run them to see them fail.** `python -m pytest tests/test_ui_cut.py -q`.
- [ ] **Step 3: Implement `CutTools` (drawing stage), `CutChips` (a row of checkable buttons styled with the glass
  card style of `ui/floatpanel.py`, placed at the top of `free_view_rect()`), the icon and the gui/theme/components/
  cadtools/navigation hooks listed above.**
- [ ] **Step 4: Run them, then `tests/test_window_parts.py tests/test_cad.py tests/test_ui_widgets.py -q`** (the tool
  list, shortcuts and command suggestions: update any expected tool lists there to include Cut).
- [ ] **Step 5: Checkpoint.**

---

### Task 7: The live push, finishing a cut, and a faster Push/Pull drag

**Files:**
- Modify: `postterra_sketchmapper/ui/cuttools.py`
- Modify: `postterra_sketchmapper/ui/facetools.py` (`_face_drag_update`, `_face_drag_typed`) and
  `postterra_sketchmapper/gui.py` (`_end_drag`: for `kind == "face"` commit once before `_after_model_change`)
- Test: `tests/test_ui_cut.py`

**Interfaces:**
- Consumes: Task 3 `plan_cut`, `cut`, `Project.cut_shape`; Task 5 `CutPreview`, `Project.preview_objects`; Task 6 state.
- Produces:
  - `_cut_closed(outline2d)`: builds the plan (`tris` from the building's rows of `prj.building_mesh`), the
    `CutPreview`, hides the building in the drawn surfaces by swapping each building actor's mesh for the rows of
    other buildings (`obj.building_ids != bid`; the old meshes kept to put back), and starts following the mouse:
    depth = `line_ray_param(shape middle, n, ray)` snapped like Push/Pull; within `SNAP_BACK` of the thickness with
    `through_reason is None` → through; deeper than `max_depth` → clamped, hint = the reason.
  - Preview actors named `cut_preview_<i>` drawn from `prj.preview_objects(...)` with the same colour / texture /
    shading calls `render_model` uses; status: `"Pushed in 0.30 m · type a depth, or t for through"` /
    `"Pulled out 0.40 m"` / `"Through the wall (8.00 m)"`.
  - Finish (a click; typed depth + Enter in the drag's direction, minus turns it; typed `t` / `through`): one
    `prj.cut_shape(...)`, then `_after_model_change(select=[bid])`; `self._last_cut_depth` remembered; a double-click
    that closes a shape (`_clicked_again`) uses it at once. A click without moving: depth 0 (the shape stays as a
    face). Esc: preview actors removed, building meshes put back, no project change.
  - Push/Pull face drag: each move computes `base solid.push_pull(...)` for that one building and draws it with
    `preview_objects` (no `prj.push_pull_face` per move); `_end_drag` makes the one real `push_pull_face(...,
    checkpoint=False, base=…)` call, then the full redraw. Typed values after the drag work as before.

- [ ] **Step 1: Write the failing tests:**

```python
def test_the_push_follows_the_mouse_and_only_the_cut_building_is_redrawn(host):
    close_a_circle(host); host._cut_move_to_depth(-0.3)  # helper in the stand-in: a ray giving that depth
    assert host.project.building(1).solid is None  # nothing changed yet
    assert any(n.startswith("cut_preview_") for n in host.plotter.actors) and host.render_model_calls == 0

def test_a_click_finishes_in_one_undo_step(host): … click → building 1 has 1 zone, depth -0.3, undo once → block

def test_typed_depth_goes_the_drag_way_and_t_goes_through(host): drag in, type "0.5" → zone depth -0.5;
    next shape, type "t" → zone through

def test_pushing_to_the_back_snaps_through(host): depth -7.97 on the 8 m block → status "Through the wall"

def test_too_deep_without_through_stops_2cm_short(host): shape on the west edge, depth -9 → zone depth -7.98 and the
    hint "Leave 2 cm of wall round a hole through"

def test_double_click_repeats_the_last_depth(host): finish at -0.3; next shape closed by a double click → zone depth -0.3

def test_click_without_moving_keeps_the_shape_as_a_face(host): → solid has one more face, no zone

def test_esc_during_the_push_changes_nothing_and_adds_no_undo_step(host):
    n = len(host.project._undo); close_a_circle(host); host._cut_move_to_depth(-0.3); host.escape_pressed()
    assert host._cut is None and len(host.project._undo) == n and not any(k.startswith("cut_preview_") for k in host.plotter.actors)
    host.project.undo() if n else None  # Ctrl+Z after Esc undoes whatever was before, not a cut

def test_push_pull_drag_redraws_one_building_and_commits_once(host_window): (stand-in with FaceTools) a face drag over
    5 moves → prj.push_pull_face called once (at the end) and the result equals a direct push_pull of the same distance
```

- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement the push stage, finish / cancel, and the Push/Pull drag change.**
- [ ] **Step 4: Run them, then `tests/test_project_faces.py tests/test_wall_lines.py tests/test_sketchup_extras.py
  tests/test_sketchup_tools.py -q`** → pass.
- [ ] **Step 5: Checkpoint.**

---

### Task 8: Self-test on the hidden desktop, README, pictures, full suite

**Files:**
- Modify: `postterra_sketchmapper/selftest_more.py` (new `check_the_cut_tool_draws_and_pushes_on_walls`, added to the
  list the self-test runs)
- Modify: `README.md` (a "Cut tool" row/section: the four shapes, in / out / through, one Undo, cuts kept on a roof
  change)
- Scratch (not in the repo): `shots_cut.py` for pictures

**Interfaces:**
- Consumes: everything above, through the real `gui.MainWindow`.

- [ ] **Step 1: Write the self-test check**: a 12 × 8 × 9 m block; for each shape, real clicks on the south wall from
  the window's own view (as `check_lines_on_walls_push_in_and_out` drives the Line tool): a square pushed in 0.3, a
  circle pulled out 0.4, a curve (arched window), a free-drawn shape pushed through; then assert zones (4), closed
  solid, one Undo step per cut, cut faces drawn with the wall colour, roof_z unchanged, and that a push frame on the
  32-building scene of the spec (30 blocks + apartment + office) takes under 50 ms (median of 10 moves).
- [ ] **Step 2: Run it on the hidden desktop** (through `bash.exe` + scratch `hidden_desktop.py`):
  `python -m postterra_sketchmapper --selftest <png>` → passes, exit code 0.
- [ ] **Step 3: Pictures**: scratch `shots_cut.py` on the hidden desktop: each shape cut in, a bump pulled out, a hole
  through (seen at an angle, sky visible through it), the chip row, a round window close up (no facet lines); send
  them to the user.
- [ ] **Step 4: README section.**
- [ ] **Step 5: Full suite** (when no other heavy job runs): `python -u -m pytest -q` from the app root → all pass,
  exit code 0 (rerun once before chasing an exit-time 0xC0000005, per the project notes).
- [ ] **Step 6: Checkpoint**, and update the memory note `sketchmapper-app.md` with one line on the Cut tool.
