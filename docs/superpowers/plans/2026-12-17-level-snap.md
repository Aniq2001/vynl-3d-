# Level Snap for Push/Pull and Move Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** While dragging Push/Pull or Move along a line, pointing at other geometry snaps the drag to that point's level
(SketchUp inference), a parallel face nearby pulls the dragged face flush (magnet), and a building slid sideways goes
flush with a neighbour's wall.

**Architecture:** Pure geometry (no Qt) in a new `postterra_sketchmapper/level_snap.py`. A new MainWindow mixin
`ui/level_snap_tools.py` (`LevelSnapTools`) freezes the snap scene once per drag direction, finds the target under the
cursor (existing pinpoint engine + a VTK pick), applies the magnet, draws the dotted line and sets a status note. Each
existing line drag swaps `snap(line_ray_param(...))` for one call to `self._level_t(...)`.

**Tech Stack:** Python 3, NumPy, Shapely, PySide6, PyVista/VTK, pytest (offscreen MainWindow tests).

**Spec:** `docs/superpowers/specs/2026-12-17-level-snap-design.md` (read it first; this plan argues from it).

## Global Constraints

- Priority: typed distance > point-to-snap > magnet > grid step. Flat-roof side pull: point-to-snap > its existing
  `ROOF_EDGE_SNAP` gap stop > magnet.
- Parallel = normals within **1°**, either way round. On Edge counts only when the edge is at **more than 60°** to the
  drag line. Magnet / flush tolerance **8 screen pixels**. Magnet / flush candidates only within **1 m** (outlines seen
  along the drag line). Horizontal flush keeps a direction inference only within **60°** of the wall's normal.
- OSNAP off (`self.osnap_on is False`) turns all of it off; the grid step still applies.
- The dragged face / moving items never snap to themselves; the cursor on them is "no target". For face drags and
  edge raises the rest of the same building counts (only the moved edge's points are dropped).
- Hidden geometry and flat ground photos / map plates are never targets.
- Behaviour with nothing snapped is unchanged: all existing tests must still pass.
- Status notes: `level with {label} ({owner})` and `flush with {owner}` (plus ` · {name}` when a face name is known),
  inserted before the first ` · type` of the existing message, else appended with ` · `. Owners: `Building #{id}` or the
  building's name; `Model #{id}` or the model's name.
- Work on branch `feat/level-snap`; commit with the session's attribution trailer.

## Review Focus

1. A whole imported city (thousands of buildings): the drag must not stall at its start. Owner: Task 2
   (`test_near_faces_is_fast_on_a_city`).
2. Rotated buildings (walls at e.g. 30°): parallel / flush must work off-axis. Owner: Task 6
   (`test_slide_flush_rotated_pair`).
3. Push/Pull's Up/V toggle changes the drag direction mid-drag: the frozen session must not be reused for the new
   direction. Owner: Task 3 (`test_session_follows_direction_toggle`).
4. A hidden building must not pull or catch anything. Owner: Task 3 (`test_hidden_building_is_not_a_magnet`).
5. A snapped Push/Pull must commit as one undo step and an exact number typed right after still works. Owner: Task 3
   (`test_snapped_push_commits_one_undo_and_typed_after`).

---

### Task 1: Branch, spec commit, and the target rules in `level_snap.py`

**Files:**
- Create: `postterra_sketchmapper/level_snap.py`
- Test: `tests/test_level_snap.py`
- Commit also: `docs/superpowers/specs/2026-12-17-level-snap-design.md`, this plan

**Interfaces:**
- Produces (in `level_snap.py`):
  - Constants `PARALLEL_DEG = 1.0`, `EDGE_MIN_DEG = 60.0`, `MAGNET_PX = 8.0`, `NEAR_REACH_M = 1.0`,
    `SLIDE_MAX_DEG = 60.0`, `POINT_KINDS_2D = frozenset({"end", "mid", "int", "cen"})`.
  - `@dataclass(frozen=True) class LevelTarget: point: np.ndarray; kind: str; label: str; owner: str`
  - `@dataclass(frozen=True) class FlushFace: point: np.ndarray; normal: np.ndarray; outline: np.ndarray; owner: str;
    name: str = ""; key: tuple = ()` (`outline` is the outer loop, (N, 3); `key` e.g. `("b", bid, face_index)`).
  - `level_along(pos, direction, point) -> float` = `dot(point - pos, direction) / dot(direction, direction)`.
  - `is_parallel(normal, direction, tol_deg: float = PARALLEL_DEG) -> bool` (either way round).
  - `edge_crosses(a, b, direction, min_deg: float = EDGE_MIN_DEG) -> bool` (angle between the edge line and the
    drag line > min_deg; a zero-length edge → False).
  - `crossing_scene(snap: SceneSnap3D, direction, min_deg: float = EDGE_MIN_DEG, drop_points=()) -> SceneSnap3D`:
    a copy keeping only edges that cross (with their owners), and without endpoints / midpoints within 1e-6 of any
    `drop_points` nor edges touching them. Other arrays unchanged.
  - `accept_face_hit(hit_pos, hit_normal, pos, direction, t_now, tol_deg: float = PARALLEL_DEG, eps: float = 1e-3)
    -> bool`: parallel, and not on the dragged face's current plane (`abs(level_along(pos, direction, hit_pos) - t_now)
    > eps`).
  - `with_level_note(msg: str, note: str | None) -> str`.

- [ ] **Step 1: Create the branch and commit the spec and plan**

```bash
git switch -c feat/level-snap
git add -- docs/superpowers/specs/2026-12-17-level-snap-design.md docs/superpowers/plans/2026-12-17-level-snap.md
git commit -m "docs: level snap design and plan" -- docs/superpowers/specs/2026-12-17-level-snap-design.md docs/superpowers/plans/2026-12-17-level-snap.md
```

- [ ] **Step 2: Write the failing tests** in `tests/test_level_snap.py`

```python
def test_level_along_projects_a_point_on_the_drag_line():
    assert level_along((10, 3, 3), (1, 0, 0), (10.5, 0, 4)) == pytest.approx(0.5)
    assert level_along((10, 3, 3), (0, 0, 1), (10.5, 0, 4)) == pytest.approx(1.0)

def test_is_parallel_either_way_within_one_degree():
    assert is_parallel((1, 0, 0), (-1, 0, 0))
    a = math.radians(0.9); assert is_parallel((math.cos(a), math.sin(a), 0), (1, 0, 0))
    a = math.radians(1.2); assert not is_parallel((math.cos(a), math.sin(a), 0), (1, 0, 0))

def test_edge_crosses_only_beyond_sixty_degrees():
    assert edge_crosses((0, 0, 0), (0, 1, 0), (1, 0, 0))          # 90°
    assert not edge_crosses((0, 0, 0), (1, 0, 0), (1, 0, 0))      # along the drag
    a = math.radians(55); assert not edge_crosses((0, 0, 0), (math.cos(a), math.sin(a), 0), (1, 0, 0))
    assert not edge_crosses((1, 1, 1), (1, 1, 1), (1, 0, 0))      # zero length

def test_crossing_scene_drops_along_edges_and_moved_points():
    # edges: one across x, one along x; endpoint (5,0,6) dropped with the edge touching it
    out = crossing_scene(snap, (1, 0, 0), drop_points=[(5, 0, 6)])
    assert len(out.edges_a) == 1 and not np.any(np.all(np.isclose(out.endpoints, (5, 0, 6)), axis=1))

def test_accept_face_hit_parallel_and_not_the_moving_plane():
    assert accept_face_hit((10.5, 2, 2), (-1, 0, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)
    assert not accept_face_hit((11.3, 2, 2), (1, 0, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)   # the dragged face
    assert not accept_face_hit((10.5, 2, 2), (0, 1, 0), (10, 3, 3), (1, 0, 0), t_now=1.3)   # side wall

def test_with_level_note_goes_before_the_typing_hint():
    assert with_level_note("Face pulled out 0.50 m · type a distance to make it exact", "level with Endpoint (Building #2)") \
        == "Face pulled out 0.50 m · level with Endpoint (Building #2) · type a distance to make it exact"
    assert with_level_note("Edge raised 1.50 m", "flush with Building #2") == "Edge raised 1.50 m · flush with Building #2"
    assert with_level_note("x", None) == "x"
```

(Build the `snap` fixture with `SceneSnap3D(endpoints=..., edges_a=..., edges_b=..., edge_owners=(("b", 1), ("b", 1)))`.)

- [ ] **Step 3: Run them to see them fail**

Run: `python -m pytest tests/test_level_snap.py -q`
Expected: FAIL (ImportError: `postterra_sketchmapper.level_snap`).

- [ ] **Step 4: Implement the Interfaces above in `postterra_sketchmapper/level_snap.py`** (module docstring in the
  project's style; `dataclasses.replace` for `crossing_scene`).

- [ ] **Step 5: Run the tests to see them pass**

Run: `python -m pytest tests/test_level_snap.py -q`
Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add postterra_sketchmapper/level_snap.py tests/test_level_snap.py
git commit -m "feat(snap): level snap target rules"
```

---

### Task 2: Faces, the magnet and the horizontal flush slide in `level_snap.py`

**Files:**
- Modify: `postterra_sketchmapper/level_snap.py`
- Test: `tests/test_level_snap.py`

**Interfaces:**
- Consumes: Task 1.
- Produces:
  - `solid_faces(solid, owner: str, key_prefix: tuple = (), skip=()) -> list[FlushFace]` — one per face of a
    `solid.Solid` (outer loop as outline, `solid.normal(f)`), face indices in `skip` left out; `key = (*key_prefix, f)`;
    `name = "Roof"` when `normal[2] > 0.99`, else `""`.
  - `box_faces(lo, hi, owner: str, key_prefix: tuple = ()) -> list[FlushFace]` — the 6 faces of an axis-aligned box.
  - `near_faces(faces, moving, direction, reach: float = NEAR_REACH_M, tol_deg: float = PARALLEL_DEG)
    -> list[FlushFace]` — faces whose normal is parallel to `direction` and whose outline, projected onto the plane
    across `direction` (axes from `solid.face_axes(direction)`), is within `reach` of the projected outline of any
    face in `moving` (Shapely distance; degenerate outlines as lines). Use an `STRtree` so a city is quick.
  - `magnet_level(faces, pos, direction, t: float, tol_m: float, offsets=(0.0,), skip_zero: bool = True)
    -> tuple[float, FlushFace] | None` — candidate `t_f = level_along(pos, direction, f.point) - o` for each face and
    each offset `o`; nearest with `abs(t_f - t) <= tol_m`; with `skip_zero`, candidates with `abs(t_f) < 1e-6` are
    ignored (a face never sticks to where it started).
  - `flush_slide(delta_xy, line_dir, moving_walls, walls, tol_for, reach: float = NEAR_REACH_M,
    max_deg: float = SLIDE_MAX_DEG) -> tuple[np.ndarray, FlushFace] | None` — see algorithm below.

- [ ] **Step 1: Write the failing tests**

```python
def test_magnet_level_snaps_flush_within_tolerance():
    b1 = Solid.from_prism(box(0, 0, 10, 6), 0.0, 6.0); b2 = Solid.from_prism(box(10.5, 0, 14, 6), 0.0, 4.0)
    moving = [f for f in solid_faces(b1, "Building #1") if np.allclose(f.normal, (1, 0, 0))]
    cands = near_faces(solid_faces(b2, "Building #2"), moving, (1, 0, 0))
    t, face = magnet_level(cands, (10, 3, 3), (1, 0, 0), 0.46, 0.08)
    assert t == pytest.approx(0.5) and face.owner == "Building #2"
    assert magnet_level(cands, (10, 3, 3), (1, 0, 0), 0.40, 0.08) is None

def test_near_faces_ignores_far_parallel_faces():
    far = Solid.from_prism(box(10.47, 50, 13, 56), 0.0, 6.0)
    assert near_faces(solid_faces(far, "Building #3"), moving, (1, 0, 0)) == []

def test_magnet_offsets_for_moving_items_and_skip_zero():
    # a box whose bottom is 0.0 below pos and top 2.0 above, moving up toward a roof at z=6.0
    t, _ = magnet_level([roof_at_6], (0, 0, 3.0), (0, 0, 1), 0.97, 0.08, offsets=(-3.0, 2.0))
    assert t == pytest.approx(1.0)                 # its top (offset 2.0) meets z = 6.0
    assert magnet_level([own_plane_face], (10, 3, 3), (1, 0, 0), 0.03, 0.08) is None   # t_f == 0

def test_flush_slide_free_and_along_a_direction():
    # moving B (box(0,0,4,4)) east toward A's west wall at x=10.5 (faces each other)
    new, w = flush_slide((6.45, 0.3), None, moving_walls, walls, lambda n: 0.08)
    assert new == pytest.approx((6.5, 0.3))
    new, _ = flush_slide((6.45, 0.0), (1.0, 0.0), moving_walls, walls, lambda n: 0.08)    # red axis kept
    assert new == pytest.approx((6.5, 0.0))
    assert flush_slide((6.45, 0.3), (0.0, 1.0), moving_walls, walls, lambda n: 0.08) is None  # along the wall

def test_near_faces_is_fast_on_a_city():
    faces = [f for i in range(2000) for f in box_faces((i * 20, 0, 0), (i * 20 + 8, 8, 6), f"B{i}")]
    t0 = time.perf_counter(); near_faces(faces, moving, (0, 0, 1)); assert time.perf_counter() - t0 < 0.5
```

(Fill the fixtures `moving_walls`, `walls`, `roof_at_6`, `own_plane_face` with `solid_faces` / `box_faces`.)

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/test_level_snap.py -q`
Expected: the new tests FAIL (names not defined).

- [ ] **Step 3: Implement the Interfaces above.** `flush_slide`, for each moving wall `mw` and wall `w` with
  `is_parallel(w.normal, mw.normal)` (both vertical, `abs(normal[2]) < 0.1`):

```text
n  = unit(w.normal[:2]);  shift = (delta_xy[0], delta_xy[1], 0)
near: mw.outline + shift and w.outline, projected along (n, 0), within reach   (as near_faces)
g  = dot(w.point[:2] - (mw.point[:2] + delta_xy), n)            # gap across the wall
if |g| > tol_for(n): skip
if line_dir is None: cand = delta_xy + g * n
else: u = unit(line_dir); c = dot(u, n)
      if |c| < cos(max_deg): skip                               # runs nearly along the wall
      cand = delta_xy + (g / c) * u
keep the candidate with the smallest |g|; return (cand, w) or None
```

- [ ] **Step 4: Run the tests to see them pass**

Run: `python -m pytest tests/test_level_snap.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add postterra_sketchmapper/level_snap.py tests/test_level_snap.py
git commit -m "feat(snap): flush faces, magnet and horizontal flush slide"
```

---

### Task 3: `LevelSnapTools` mixin and Push/Pull face drags

**Files:**
- Create: `postterra_sketchmapper/ui/level_snap_tools.py`
- Modify: `postterra_sketchmapper/gui.py` (MainWindow bases; `_drag_update`; `_end_drag`)
- Modify: `postterra_sketchmapper/ui/facetools.py` (`_face_drag_update` first line)
- Modify: `postterra_sketchmapper/ui/sketchtools.py` (`_face_drag_update` line computing `t`)
- Test: `tests/test_level_snap_ui.py`

**Interfaces:**
- Consumes: Tasks 1–2; `pinpoint3d.extract_scene_snap_3d`, `pinpoint3d.find_pinpoint_3d`, `PinpointHit`;
  `self._pp_make_projector(ren)`, `self._pp_show_hit(hit, ren=...)`, `self._pp_clear()`, `self._pick(x, y, actors)`,
  `self._label_display(point) -> (x, y)`, `self._hidden_now()`, `self.osnap_on`.
- Produces (methods on MainWindow, all new names):
  - `_level_t(self, d, o, ray, snap, *, direction=None, pos=None, magnet: bool = True) -> float` — defaults
    `direction = d["dir"]`, `pos = d["pos"]`. Raw `t = line_ray_param(pos, direction, o, ray)`. Sets
    `d["_lvl_kind"]` to `"point"`, `"magnet"` or `None` and `d["_lvl_note"]` (str or None). OSNAP off → `snap(raw)`.
    Memoised per mouse move in `d["_lvl_memo"]` keyed on rounded `(o, ray, direction, pos, magnet)` so SketchTools and
    FaceTools share one pick.
  - `_level_find(self, d, o, ray, t_raw: float, direction, pos) -> LevelTarget | None` — the only VTK-touching part:
    reads `d.get("_xy")` (None → None); picks `self.model_actors` plus the live preview actors
    (`self._live["names"]`), passes the picked position as `hit_point` to
    `find_pinpoint_3d(..., session scene, allow_face=False, px_tol=11 * dpr)`; a pinpoint hit → target. Else a picked
    face accepted by `accept_face_hit(..., t_now=t_raw)` → `LevelTarget(pos, "on_face", "On Face", owner)`. Picks on
    actors of moving items (Move) are ignored.
  - `_level_magnet(self, d, t: float, *, direction=None, pos=None) -> tuple[float, FlushFace] | None` — tolerance
    `MAGNET_PX * self._metres_per_px(pos, direction)`.
  - `_metres_per_px(self, pos, direction) -> float` — `1 / |display(pos + unit(direction)) - display(pos)|` via
    `self._label_display`; `inf`-safe (no pixels → 0.0 tolerance).
  - `_level_session(self, d, direction) -> dict` — built lazily, cached in `d["_lvl"][dir_key]` (dir_key = direction
    rounded to 1e-6): `{"scene": SceneSnap3D, "faces": list[FlushFace], "moving": list[FlushFace],
    "offsets": tuple[float, ...]}`. For a face drag: scene = `crossing_scene(extract_scene_snap_3d(prj, hidden...),
    direction)`; moving = the dragged face (`view_solid(bid, base=d["base"]).face_at(pos, normal)`); faces =
    `near_faces(all visible buildings' solid_faces (own building minus the dragged face) + models' box_faces, moving,
    direction)`; offsets `(0.0,)`. "Visible" = not in `self._hidden_now()`, and models for which
    `pinpoint3d._is_flat_ground_model(m)` is true (ground photos, map plates) are left out.
  - `_level_owner(self, owner_key) -> str` (`("b", id)` → building name or `Building #{id}`; models → name or
    `Model #{id}`; use the model key `extract_scene_snap_3d` gives).
  - `_level_show(self, target, foot) / _level_hide(self)` — dotted line actor named `"level_snap_line"` from the
    target to its foot on the drag line, plus `_pp_show_hit` for the dot and tag; `_level_end(self)` hides both.
- Wiring:
  - `gui._drag_update`: `d["_xy"] = (x, y)` before `o, ray = self._display_ray(x, y)`; apply
    `with_level_note(msg, d.get("_lvl_note"))` where the face branch shows its message, before the GPU-path show and
    the final show.
  - `gui._end_drag`: call `self._level_end()` next to `_infer_clear`.
  - `facetools._face_drag_update`: `t = self._level_t(d, o, ray, snap, magnet=not d.get("roofedge"))`.
  - `sketchtools._face_drag_update`: `t = self._level_t(d, o, ray, snap)` (the carve limit still clamps it).
  - Add `LevelSnapTools` to MainWindow's bases next to `PinpointTools`.

- [ ] **Step 1: Write the failing tests** in `tests/test_level_snap_ui.py` — fixture `win` as in
  `tests/test_roof_gable_align.py` (fake `_ray`, `_screen`, `_label_display`, snap step 0). Scene: B1 =
  `add_building(box(0, 0, 10, 6), 6.0)`, B2 = `add_building(box(10.5, 0, 14, 6), 4.0)`; Push/Pull on B1's east wall
  (`pos (10, 3, 3)`, normal `(1, 0, 0)`) via `_begin_face_drag` + `d["base"]`, then `win._drag = d;
  win._drag_update(*_screen(pos + (raw, 0, 0))[:2])`; status from `win.statusBar().currentMessage()`.

```python
def test_point_snap_to_other_buildings_endpoint(win, monkeypatch):
    monkeypatch.setattr(win, "_level_find", lambda *a: LevelTarget(np.array([10.5, 0, 4.0]), "endpoint", "Endpoint", "Building #2"))
    drag(win, d, raw=1.3)
    assert d["t"] == pytest.approx(0.5, abs=1e-9)
    assert "level with Endpoint (Building #2)" in win.statusBar().currentMessage()

def test_cursor_on_dragged_face_uses_magnet(win, monkeypatch):   # _level_find -> None; 100 px per metre
    drag(win, d, raw=0.46); assert d["t"] == pytest.approx(0.5) and "flush with Building #2" in status(win)
    drag(win, d, raw=0.40); assert d["t"] == pytest.approx(0.40)

def test_far_parallel_wall_is_not_a_magnet(win, monkeypatch):    # B3 = box(10.47, 50, 13, 56)
    drag(win, d, raw=0.46); assert d["t"] == pytest.approx(0.5)

def test_osnap_off_keeps_the_raw_distance(win, monkeypatch):
    win.osnap_on = False; drag(win, d, raw=0.46); assert d["t"] == pytest.approx(0.46)

def test_carve_limit_still_caps_a_snapped_push(win, monkeypatch):
    # target far inside B1 (x = -5): t = -15 → clamped to the carve limit, status says "Offset limited"

def test_session_follows_direction_toggle(win, monkeypatch):     # sloped roof face, toggle_push_vertical mid-drag
    assert len(d["_lvl"]) == 2

def test_hidden_building_is_not_a_magnet(win, monkeypatch):      # hide B2 → raw 0.46 stays 0.46

def test_snapped_push_commits_one_undo_and_typed_after(win, monkeypatch):
    # snapped to 0.5, _end_drag → B1 east wall at x = 10.5; one undo restores x = 10; typing "0.7" right after → 10.7

def test_end_drag_removes_the_dotted_line(win, monkeypatch):
    assert "level_snap_line" not in win.plotter.actors
```

- [ ] **Step 2: Run them to see them fail**

Run: `python -m pytest tests/test_level_snap_ui.py -q`
Expected: FAIL (`_level_find` / `_level_t` missing).

- [ ] **Step 3: Implement `ui/level_snap_tools.py` and the wiring above.**

- [ ] **Step 4: Run the new tests and the Push/Pull suites**

Run: `python -m pytest tests/test_level_snap_ui.py tests/test_roof_gable_align.py tests/test_sketchup_modeling_workflows.py tests/test_fine_snap_and_pinpoint.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add postterra_sketchmapper/ui/level_snap_tools.py postterra_sketchmapper/gui.py postterra_sketchmapper/ui/facetools.py postterra_sketchmapper/ui/sketchtools.py tests/test_level_snap_ui.py
git commit -m "feat(snap): Push/Pull snaps to other geometry's level and flush faces"
```

---

### Task 4: Edge / corner raise, box wall and height drags, flat-roof side pull

**Files:**
- Modify: `postterra_sketchmapper/ui/level_snap_tools.py` (`_level_session` for `kind == "edge"`, `"wall"`, `"roof"`)
- Modify: `postterra_sketchmapper/gui.py` (`_drag_update` `wall` and `roof` branches)
- Modify: `postterra_sketchmapper/ui/facetools.py` (`_roof_edge_update`)
- Test: `tests/test_level_snap_ui.py`

**Interfaces:**
- Consumes: Task 3 (`_level_t`, `_level_magnet`, `_level_session`).
- Session rules: `edge` → scene with `drop_points=[d["a"], d["b"]]` (the rest of the building stays); moving = `[]`,
  faces = `[]` — the spec gives edge raises point-to-snap only, no magnet.
  `wall` → like a face drag with moving = that wall's face of `_solid_of(b)`. `roof` (height) → moving = the top face.
- Wiring:
  - `wall`: `t = self._level_t(d, o, ray, snap)`.
  - `roof`: `t = self._level_t(d, o, ray, lambda v: snap(d["h0"] + v) - d["h0"])`; `h = max(0.5, d["h0"] + t)`.
  - `_roof_edge_update`: skip the gap stop when `d.get("_lvl_kind") == "point"`; when neither point nor gap applied,
    `m = self._level_magnet(d, t)` and use `m[0]`, setting `d["_lvl_kind"] = "magnet"` and the note.

- [ ] **Step 1: Write the failing tests**

```python
def test_edge_raise_to_other_buildings_level(win, monkeypatch):
    # shaped B1 (Solid set), Move near its top edge; target (10.5, 0, 7.5) → move_edge by exactly +1.5
def test_edge_raise_session_drops_the_moved_points(win):
    assert not any(np.allclose(p, d["a"]) for p in win._level_session(d, d["dir"])["scene"].endpoints)
def test_box_height_drag_snaps_to_level(win, monkeypatch):      # simple B1 roof drag; target z = 7.25 → height 7.25
def test_roof_side_pull_point_beats_gap_and_gap_beats_magnet(win, monkeypatch):
```

- [ ] **Step 2: Run them to see them fail** — `python -m pytest tests/test_level_snap_ui.py -q` → new tests FAIL.
- [ ] **Step 3: Implement the session rules and wiring above.**
- [ ] **Step 4: Run** `python -m pytest tests/test_level_snap_ui.py tests/test_roof_gable_align.py -q` → all pass.
- [ ] **Step 5: Commit** — `git commit -m "feat(snap): level snap for edge raise, box drags and roof side pull"`
  (add the three modified files and the test file).

---

### Task 5: Move along an axis (arrow lock) and Alt vertical

**Files:**
- Modify: `postterra_sketchmapper/ui/freemove_tools.py` (`_freemove_drag_update`, the `free_move_delta` branch)
- Modify: `postterra_sketchmapper/ui/level_snap_tools.py` (`_level_session` for `kind == "move"`)
- Test: `tests/test_level_snap_ui.py`

**Interfaces:**
- Consumes: Task 3.
- Session for `move` with direction `u = AXIS_VECTORS[lock]`: scene from `extract_scene_snap_3d` with
  `hidden_bids ∪ d["ids"]` and `hidden_mids ∪ d["mids"]` (moving items left out), `crossing_scene(..., u)`; moving =
  their `solid_faces` (buildings, at `d["base"]`) and `box_faces` (models, `bounds()` at drag start) with normals
  parallel to `u`; offsets = `level_along(d["pos"], u, f.point)` for each moving face; faces = `near_faces(...)` of
  everything else visible.
- Wiring: when `axis_lock is not None` and not in plan view, replace the `free_move_delta` call with
  `t = self._level_t(d, o, ray, lambda v: _snap(v, step), direction=u)`, `dx, dy, dz = u * t`. Unlocked moves keep
  `free_move_delta`.

- [ ] **Step 1: Write the failing tests**

```python
def test_blue_locked_move_of_a_model_to_a_roof_corner(win, monkeypatch):
    # model at (2, -5, 0), d["lock"] = "z", pos = its top; target endpoint (10, 0, 6) → dz == level_along(...) exactly
def test_blue_locked_move_magnet_puts_model_bottom_on_roof(win, monkeypatch):
    # model above B1's roof; raw dz brings its bottom 0.04 m above z = 6 → snaps so bottom z == 6.0
def test_moving_items_do_not_snap_to_themselves(win):
    sess = win._level_session(d, (0, 0, 1)); assert all(f.key[:2] != ("m", mid) for f in sess["faces"])
```

- [ ] **Step 2: Run them to see them fail** — `python -m pytest tests/test_level_snap_ui.py -q`.
- [ ] **Step 3: Implement the session and wiring above.**
- [ ] **Step 4: Run** `python -m pytest tests/test_level_snap_ui.py tests/test_freemove_3d.py -q` → all pass.
- [ ] **Step 5: Commit** — `git commit -m "feat(snap): axis-locked and Alt moves snap to other geometry's level"`.

---

### Task 6: Horizontal Move slides flush with a neighbour's wall

**Files:**
- Modify: `postterra_sketchmapper/ui/freemove_tools.py` (the `_infer_move_snap` branch of `_freemove_drag_update`)
- Modify: `postterra_sketchmapper/ui/level_snap_tools.py` (new `_level_slide`)
- Test: `tests/test_level_snap_ui.py`

**Interfaces:**
- Consumes: Task 2 `flush_slide`, Task 3 session helpers.
- Produces: `_level_slide(self, d, dx: float, dy: float, infer_res) -> tuple[float, float]` — returns the move unchanged
  when OSNAP is off or `infer_res.kind in POINT_KINDS_2D`; `line_dir = infer_res.line_dir` for direction inferences
  (any kind not in `POINT_KINDS_2D | {"near", "on_edge"}` with a `line_dir`), else `None`; moving walls = vertical
  faces of the moving buildings and models (at drag start), walls = vertical faces of other visible buildings (cached
  in `d["_lvl"]["slide"]`); `tol_for(n) = MAGNET_PX * self._metres_per_px(d["pos"], (n[0], n[1], 0))`. Sets
  `d["_lvl_note"] = "flush with …"` when it snaps, else `None`.
- Wiring: right after `dx, dy, infer_res = self._infer_move_snap(...)` (and its grid / ortho handling), call
  `dx, dy = self._level_slide(d, dx, dy, infer_res)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_slide_flush_across_facing_walls(win, monkeypatch):        # B moves east; ends with east wall at x = 10.5
def test_slide_point_inference_wins(win, monkeypatch):             # infer kind "end" → move unchanged
def test_slide_keeps_red_axis_and_sets_distance(win, monkeypatch): # axis_x inference, dy stays 0, wall flush
def test_slide_along_the_wall_does_not_flush(win, monkeypatch):    # line_dir parallel to the wall → unchanged
def test_slide_flush_rotated_pair(win, monkeypatch):               # both buildings rotated 30°: flush within 1e-6
```

(Monkeypatch `_infer_move_snap` to return the wanted `InferenceResult`.)

- [ ] **Step 2: Run them to see them fail** — `python -m pytest tests/test_level_snap_ui.py -q`.
- [ ] **Step 3: Implement `_level_slide` and the wiring.**
- [ ] **Step 4: Run** `python -m pytest tests/test_level_snap_ui.py tests/test_freemove_3d.py tests/test_smart_inference.py -q`
  → all pass.
- [ ] **Step 5: Commit** — `git commit -m "feat(snap): horizontal Move slides flush with a neighbour's wall"`.

---

### Task 7: Whole suite and a real-app check

**Files:** none new (fixes only if something fails).

- [ ] **Step 1: Run the whole suite**

Run: `python -m pytest -q -x -p no:cacheprovider`
Expected: no failures (compare any failure against `main` before blaming this branch:
`git stash; git switch main; python -m pytest <that test>; git switch feat/level-snap; git stash pop`).

- [ ] **Step 2: Launch the app and repeat the tester's case**

Run: `python -m postterra_sketchmapper`. Open the sample house, Push/Pull a wall toward the second building: hovering
its corner shows the dot, tag and dotted line and lands exactly; keeping the cursor on the face snaps flush within a
few pixels; OSNAP off removes both.

- [ ] **Step 3: Commit any fixes** with a message naming what was fixed.
