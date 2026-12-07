# Gothic Pieces Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add 8 Gothic designs to the Designs panel (lancet, twin lancets, rose window, pointed door, pinnacle, spire,
flying buttress, spire roof), with the two fixes they need: a "too big for this wall" check that answers at once, and
one shared rule that counts steep roof faces as roof. Then rebuild St Peter's Church with them.

**Architecture:** The builders and their `Design` entries live in a new `postterra_sketchmapper/design_gothic.py`,
added to the catalogue at the bottom of `designs.py` (the pattern `design_buildings.py` already uses). `designs.py`
gets only the hooks the wall-cutting and roof code call: the pointed arch outline, the rose outline, the spire roof
branch, the size check and two colours. The roof rule is one method, `Solid.roof_faces()`, used by every place that
decides wall versus roof.

**Tech Stack:** Python 3.13, numpy, shapely 2, PySide6, PyVista/VTK. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-07-gothic-pieces-design.md`

## Global Constraints

- **New designs:** append them after the existing ones in `DESIGNS`, in this order: `window_lancet`,
  `window_twin_lancet`, `window_rose`, `door_pointed`, `pinnacle`, `spire_octagon`, `flying_buttress`, `roof_spire`.
  `CATEGORIES` is unchanged.
- **Tips:** every new design's tip starts with "Gothic".
- **Pointed door:** category `"Doors"`, and its key starts with `door_`.
- **Default sizes:** window heights are ≤ 2.9 m (the wall test clicks at z = 1.6).
- **Colours:** `LEAD = (92, 98, 108)` is textured as metal and named "lead". `STAINED_GLASS = (40, 70, 150)` is
  textured as the new "stained" kind and named "stained glass". All stone uses `ds.STONE`.
- **Small diffs in Anthony's files:**
  - Anthony's files are `designs.py`, `design_materials.py`, `ui/designs_panel.py`, `ui/designtools.py`,
    `solid.py`, `outlines.py`, `project.py`, `gui.py`, `ui/components.py`, `ui/sketchup_extras.py` and
    `ui/mappaint.py`. Keep changes there to small, single-purpose edits.
  - Do not touch `ui/appearance.py`, `ui/theme_studio.py` or `ui/festive.py`.
  - Never call this a "theme" or "design studio".
- **Tests:**
  - Run them with `python -m pytest -p no:anyio -q`.
  - Tests never touch real settings (use `POSTTERRA_HOME` as the self-test does) and make no network calls.
  - `tests/test_window_parts.py` fails if two window mixins define the same method name, so check new method names
    in `ui/` against the other mixins.
- **Self-test:** `POSTTERRA_HOME=$(mktemp -d) python -X faulthandler -u -m postterra_sketchmapper --selftest <png>`.
  Its picker step `_selftest_themes` is flaky when another app window has focus. If it fails, rerun that step alone.
- **Git:**
  - Work on `main` and commit per task.
  - Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  - Push only when the user says so, by the push procedure:
    1. `git fetch`;
    2. `git rebase -X ignore-cr-at-eol origin/main`;
    3. run the tests;
    4. `git push origin main`;
    5. `git push mine origin/main:refs/heads/main`.
- **Pictures:** off-screen renders and `win.grab()` only. Never capture the user's screen.
- **Scratch folder:** `SP=C:/Users/User/AppData/Local/Temp/claude/e61096b478b8f42e/14235347-4039-415f-b2bc-d0abd76b6483/scratchpad`
  holds `one_gui_step.py`, `render_church.py` and the v2 church pictures.
- **Read-only:** `D:\` files are never modified.

## Review Focus

1. **Another roof on a spire tower.** After a Spire roof, putting another roof on the same tower must start at the
   old eaves (20 m), not at the spire's tip. Tested in Task 9.
2. **A turned tower.** A Spire roof on a square tower turned 30° must still line up with the tower's own edges and be
   closed. Tested in Task 9.
3. **Saving and opening.** A project with Gothic windows and a Spire roof must reopen with the same roof height, top,
   models and part names. Tested in Task 10.
4. **3D outline export.** The DXF/GeoJSON 3D outline export of a spire tower must list the spire's faces as roof
   outlines. Tested in Task 2.
5. **Wide and low pointed windows.** At their smallest heights, every pointed window and door must stay inside the
   height asked for (never poke above it). Tested in Task 4 (arch helper) and Task 5 (twin lancets at 4.0 × 1.6).

---

### Task 1: Too-big openings are refused at once

**Files:**
- Modify: `postterra_sketchmapper/designs.py` (constants near `MARGIN` at :42; `opening_place` at :1480-1540)
- Test: `tests/test_design_gothic.py` (new file)

**Interfaces:**
- Produces: `ds.SLIDE_BUDGET: int = 6000` (the most `fits` checks one slide search makes).

- [ ] **Step 1: Write the failing tests** in a new `tests/test_design_gothic.py`. Its module docstring describes the
  Gothic pieces and their fixes. Add a `_block(w, d, h)` helper copied from `tests/test_designs.py:26`.
  Imports for the whole file: `time`, `SimpleNamespace`, `numpy as np`, `pytest`, `shapely` and `shapely.affinity`,
  `Polygon` and `box`, `coo_matrix`, `connected_components`, `designs as ds`, `design_gothic as dg` (from Task 4
  on), `design_materials as dm`, and `Project`.

```python
def test_a_window_too_big_for_its_wall_is_refused_at_once():
    prj, bid = _block(w=30.0, d=8.0, h=2.5)
    t = time.perf_counter()
    with pytest.raises(ValueError, match="no room"):
        ds.opening_place(prj, "window_round", bid, (15.0, 0.0, 1.25), (0.0, -1.0, 0.0), {"width": 2.5, "height": 2.5})
    assert time.perf_counter() - t < 0.1


def test_the_slide_search_has_a_budget(monkeypatch):
    prj, bid = _block(w=4.0, d=4.0, h=3.0)
    monkeypatch.setattr(ds, "SLIDE_BUDGET", 10)
    with pytest.raises(ValueError, match="no room"):  # this one slides in from the corner when the budget is normal
        ds.place_in_wall(prj, "window_casement", bid, (3.9, 0.0, 2.8), (0.0, -1.0, 0.0))
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py`
  - Expected: both FAIL. The first fails on its time assert (it takes seconds). The second fails on `AttributeError`
    for `SLIDE_BUDGET`, or because the window still slides into place.
- [ ] **Step 3: Implement the check and the cap.**
  - In `opening_place`, before the `if not fits(cu, z0):` slide loop (:1513), raise the existing "There's no room…"
    `ValueError`, with the same text, when `w + 2 * MARGIN > hi_u - lo_u` or `h + 2 * MARGIN > hi_z - lo_z`.
  - In the slide loop, count `fits` calls. When the count passes `SLIDE_BUDGET`, stop the search and raise the same
    message.
  - Add `SLIDE_BUDGET = 6000` beside `MARGIN`, with a one-line comment.
- [ ] **Step 4: Run the new tests and the existing opening tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py`
  - Expected: all PASS, including `test_an_opening_slides_to_fit_or_says_why_not`.
- [ ] **Step 5: Commit** with the message "Designs: a door or window too big for its wall is refused at once".

---

### Task 2: One rule for steep roof faces

**Files:**
- Modify:
  - `postterra_sketchmapper/solid.py` (`heights` :478-492, `cut_walls` :688, and new `roof_faces`);
  - `postterra_sketchmapper/outlines.py:720`;
  - `postterra_sketchmapper/ui/designs_panel.py:97`;
  - `postterra_sketchmapper/design_buildings.py:391`;
  - `postterra_sketchmapper/export.py` (`outline_3d_lines`, the `roof_faces` line);
  - `postterra_sketchmapper/designs.py:1469` (`wall_frame`).
- Test: `tests/test_steep_roofs.py` (new file)

**Interfaces:**
- Produces: `Solid.roof_faces(self) -> np.ndarray` (bool, one per face).
- Also produces module constants in `solid.py`: `ROOF_NZ = 0.3` and `LEAN_NZ = 0.02`.
- The rule: a face is roof when its normal's z > `ROOF_NZ` (unchanged, whether covered or not), **or** when all of
  these hold:
  - its normal's z > `LEAN_NZ`;
  - its lowest point is above the solid's lowest point + 0.05;
  - it is not under cover (reuse `_under_cover` with the same `down` list `heights` builds).

- [ ] **Step 1: Write the failing tests** in a new `tests/test_steep_roofs.py`.
  Imports: `numpy as np`, `pytest`, `box`, `designs as ds`, `export as exp`, `outlines as ol`, `Building` from
  `outlines`, `Project` and `SurfaceTexture` from `project`, and `Solid`.

```python
def _spire_solid(pitch=78.0):
    poly = box(0, 0, 6, 6)
    return poly, Solid.from_roof(poly, 0.0, ds.roof_facets(poly, "roof_pyramid", {"pitch": pitch}, 20.0))


def _steep(s):
    return [f for f in range(len(s.faces)) if s.vertices[s.faces[f][0], 2].max() > 20.5]


def test_a_steep_spire_counts_as_roof():
    _poly, s = _spire_solid()
    roof = s.roof_faces()
    assert len(roof) == len(s.faces) and _steep(s) and all(roof[f] for f in _steep(s))
    assert s.heights()[1] == pytest.approx(20.0)  # the eaves, not the tip


def test_a_battered_wall_from_the_ground_stays_a_wall():
    lo, hi = [(0, 0), (6, 0), (6, 6), (0, 6)], [(0.5, 0.5), (5.5, 0.5), (5.5, 5.5), (0.5, 5.5)]
    V = [(x, y, 0.0) for x, y in lo] + [(x, y, 10.0) for x, y in hi]
    F = [[[3, 2, 1, 0]], [[4, 5, 6, 7]]] + [[[i, (i + 1) % 4, 4 + (i + 1) % 4, 4 + i]] for i in range(4)]
    s = Solid(V, F)
    roof = s.roof_faces()
    assert s.is_closed() and roof.tolist() == [False, True, False, False, False, False]
    assert s.heights()[1] == pytest.approx(10.0)


def test_a_round_window_recess_leaves_the_roof_height():
    prj = Project(); prj.new_scene()
    b = prj.add_building(box(0, 0, 12, 8), 9.0)
    b = ds.place_in_wall(prj, "window_round", b.id, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0),
                         {"width": 2.5, "height": 2.5, "depth": 0.5})[0]
    assert b.roof_z == pytest.approx(9.0)


def test_a_spire_is_drawn_in_the_roof_colour():
    _poly, s = _spire_solid()
    b = Building(polygon=box(0, 0, 6, 6), base_z=0.0, roof_z=20.0, id=1, top_z=s.heights()[2], solid=s)
    bm = ol.extrude_buildings([b])
    high = bm.vertices[bm.faces].mean(axis=1)[:, 2] > 20.5
    assert high.any() and (bm.kinds[high] == ol.ROOF).all()


def test_windows_are_refused_on_a_spire_face():
    prj = Project(); prj.new_scene()
    b = prj.add_building(box(0, 0, 6, 6), 20.0)
    _poly, s = _spire_solid()
    prj._face_edit(b.id, lambda _s: s)
    f = _steep(s)[0]
    with pytest.raises(ValueError, match="not a roof"):
        ds.place_in_wall(prj, "window_casement", b.id, s.centroid(f), s.normal(f))


def test_the_3d_outline_export_lists_the_spire_as_roof():
    _poly, s = _spire_solid()
    b = Building(polygon=box(0, 0, 6, 6), base_z=0.0, roof_z=20.0, id=1, top_z=s.heights()[2], solid=s)
    assert len(exp.outline_3d_lines(b)["roof"]) == len([f for f in range(len(s.faces)) if s.roof_faces()[f]])
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_steep_roofs.py`
  - Expected: FAIL with `AttributeError: 'Solid' object has no attribute 'roof_faces'`. The roof-colour test fails on
    its kinds assert, and the window test does not raise. The round window test and the battered wall's heights may
    already pass, because they guard what must not change.
  - The tests raise `ValueError` through `FaceError`. If `FaceError` is not a `ValueError` subclass, check `solid.py`
    and match `FaceError` instead.
- [ ] **Step 3: Implement `Solid.roof_faces()`** and switch every site to it:
  - `heights` uses `up = np.flatnonzero(self.roof_faces())` and keeps its existing `open_up` filter.
  - `cut_walls` skips a face when `roof[f] or n[2] < -ROOF_NZ`.
  - `outlines.py:720` uses `np.where(s.roof_faces(), ROOF, …)`.
  - `designs_panel.py:97` and `design_buildings.py:391` use `s.roof_faces()[faces]`.
  - `export.outline_3d_lines` builds its roof face list from `s.roof_faces()`.
  - `wall_frame` refuses when `s.roof_faces()[f] or n[2] < -0.3`, with the same message.
- [ ] **Step 4: Run the new tests and the whole suite.**
  - Run: `python -m pytest -p no:anyio -q tests/test_steep_roofs.py`, then `python -m pytest -p no:anyio -q`.
  - Expected: all PASS. The existing roof-height tests (`tests/test_designs.py:128, 158, 172`) pass unchanged.
- [ ] **Step 5: Commit** with the message "Steep faces off the ground count as roof (spires, steep mansards): one
  rule, Solid.roof_faces".

---

### Task 3: The Paint Bucket and the roof photo follow the rule

**Files:**
- Modify:
  - `postterra_sketchmapper/project.py`: a new `surface_kind_at` method; `_surface_object` and
    `_building_mesh_objects` (:1895-1930).
  - The Paint Bucket roof-or-walls choice at four sites:
    - `postterra_sketchmapper/gui.py:4385`;
    - `postterra_sketchmapper/ui/components.py:1025`;
    - `postterra_sketchmapper/ui/sketchup_extras.py:900`;
    - `postterra_sketchmapper/ui/mappaint.py:283`.
- Test: `tests/test_steep_roofs.py`

**Interfaces:**
- Consumes: `Solid.roof_faces()` (Task 2).
- Produces: `Project.surface_kind_at(self, bid: int, point, normal) -> str`, which returns `"roof"`, `"floor"` or
  `"walls"`:
  - `"floor"` when the normal's z < -0.5;
  - otherwise it finds the face with `_solid_of(b).face_at(point, normal, tol=0.1)`, then returns `"roof"` if
    `roof_faces()[f]`, else `"walls"`;
  - when no face is found, it falls back to the old rule (`"roof"` if the normal's z > 0.5).

- [ ] **Step 1: Write the failing tests** (append to `tests/test_steep_roofs.py`).

```python
def _spire_project():
    prj = Project(); prj.new_scene()
    b = prj.add_building(box(0, 0, 6, 6), 20.0)
    _poly, s = _spire_solid()
    prj._face_edit(b.id, lambda _s: s)
    return prj, b.id, s


def test_the_paint_bucket_paints_a_spire_as_roof():
    prj, bid, s = _spire_project()
    f = _steep(s)[0]
    assert prj.surface_kind_at(bid, s.centroid(f), s.normal(f)) == "roof"
    assert prj.surface_kind_at(bid, (3.0, 0.0, 10.0), (0.0, -1.0, 0.0)) == "walls"
    assert prj.surface_kind_at(bid, (3.0, 3.0, 0.0), (0.0, 0.0, -1.0)) == "floor"


def test_a_map_photo_on_a_spire_is_laid_from_above_and_slate_is_not():
    prj, bid, _s = _spire_project()
    img = np.full((8, 8, 3), 120, np.uint8)
    for name, from_above in (("Satellite photo", True), ("Slate", False)):
        prj.building_textures[bid] = {"roof": SurfaceTexture(img, 6.0, 6.0, name)}
        obj = next(o for o in prj.model_objects() if o.name == f"roof_{name}")
        high = obj.vertices[:, 2] > 20.5
        plan = np.allclose(obj.uv[high], obj.vertices[high, :2] / 6.0)
        assert plan == from_above, name
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_steep_roofs.py -k "paint_bucket or map_photo"`
  - Expected: FAIL with `AttributeError` (`surface_kind_at`), and the photo's spire uv not in plan.
  - If `model_objects()` does not rebuild `building_mesh` after `_face_edit` in a test, use the call the existing
    texture tests use to refresh it.
- [ ] **Step 3: Implement it.**
  - Add `surface_kind_at`.
  - Replace each `kind = "roof" if nz > 0.5 else …` line at the four sites with
    `kind = self.project.surface_kind_at(hit["bid"], hit["pos"], hit["normal"])` (the `bid`-only branch of
    `_paint_group` uses the clicked `hit`).
  - In `_building_mesh_objects`, when `kname == "roof"` and `mapphoto.material_source(tex.name)` is not None, pass
    `wall_limit=0.0` through `_surface_object` to `box_uv`. Every roof face is then mapped from above.
- [ ] **Step 4: Run the tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_steep_roofs.py`, then
    `grep -n 'kind = "roof" if nz > 0.5' postterra_sketchmapper -r`.
  - Expected: PASS, and the grep prints nothing.
- [ ] **Step 5: Commit** with the message "Paint Bucket and roof photo: a spire is roof (the shared rule)".

---

### Task 4: The Gothic module, pointed arch, stained glass and the Lancet window

**Files:**
- Create: `postterra_sketchmapper/design_gothic.py`
- Modify:
  - `postterra_sketchmapper/designs.py`:
    - colour constants (:44-48) and `ARCH_RATIO` next to `ARCHED` (:50);
    - `COLOUR_WORDS` (:335);
    - `opening_outline` (:640) and a new `_pointed_ring`;
    - the registration at the end of the file.
  - `postterra_sketchmapper/design_materials.py`:
    - `ROLE`, `NAMES`, `TILE` (:29-45);
    - `pattern` (:63-96): a 3-channel "stained" branch.
- Test: `tests/test_design_gothic.py`

**Interfaces:**
- Produces in `designs.py`:
  - `LEAD = (92, 98, 108)` and `STAINED_GLASS = (40, 70, 150)`, added to `COLOUR_WORDS` as "lead" and
    "stained glass";
  - `ARCH_RATIO = {"window_lancet": 1.5, "window_twin_lancet": 1.0, "door_pointed": 1.0}`;
  - `_pointed_ring(w: float, h: float, k: float = 1.0, n: int = 12) -> tuple[np.ndarray, float, float]`, which
    returns `(ring, spring, rise)`. The ring starts `[(-w/2, 0), (w/2, 0)]`, then 12 points per arc, counter-clockwise,
    with the apex once.
  - In `opening_outline`: `if key in ARCH_RATIO: return _pointed_ring(w, h, ARCH_RATIO[key])[0]`.
- Produces in `design_gothic.py`:
  - `DESIGNS: tuple` (grows task by task, in the Global Constraints order);
  - `BUILDERS: dict`;
  - `_add_all(m, colour, geom, y0: float, y1: float, piece: str | None = None)`, which runs `front_profile` over
    every polygon of `geom` (`solid._polygons`).
- Produces in `design_materials.py`:
  - `ROLE[ds.LEAD] = "metal"` and `ROLE[ds.STAINED_GLASS] = "stained"`;
  - `NAMES["stained"] = "Stained glass"` and `TILE["stained"] = (0.8, 0.8)`.
- Registration (end of `designs.py`):

```python
from . import design_gothic as _gothic  # noqa: E402  the Gothic pieces (pointed windows, rose, spire, ...)

DESIGNS = DESIGNS + _gothic.DESIGNS
BY_KEY.update({d.key: d for d in _gothic.DESIGNS})
BUILDERS.update(_gothic.BUILDERS)
```

**The arch.** `rise = w·√(k − 0.25)` and `spring = h − rise`. The two arc centres are at x = ∓(k − 0.5)·w, and the
radius is k·w.
- If `h − rise < 0.05`, set `k = max(0.55, ((h − 0.05)/w)² + 0.25)`.
- If the rise at k = 0.55 still exceeds `h − 0.05`, scale the arc's heights above the springing line by
  `(h − 0.05)/rise` (a squashed pointed top).
- The ring's top is always exactly h.

**The lancet.** Width 0.7 (0.3–2.0), height 2.8 (0.8–8.0), push in 0.25 (0.05–0.6, step 0.05). Its tip:
"Gothic lancet: a tall window with a pointed top, stained glass and lead bars, in a stone surround".
- The stone frame is `outer − outer.buffer(-0.07, join_style=2)`, from y 0.02 to `max(0.06, d − 0.01)`,
  `piece="frame"`.
- One `STAINED_GLASS` part, `piece="glass"`, at y `d/2` to `d/2 + 0.01`.
- `LEAD` saddle bars (no piece name, so the word is "lead"), 4 of them below `spring`.
- `ds._sill`.

**The stained-glass pattern** is an (H, W, 3) array of tint ÷ `STAINED_GLASS`, so that `material()` multiplies it back
to tints.
- Pieces about 10 cm on a 256 px tile, mostly blue, with ruby, gold and green pieces mixed in. Ruby is
  (150, 40, 50), gold (200, 160, 50) and green (60, 120, 70).
- Lead lines are about 15% of the pixels, at about 25/255.
- In `material()`, the existing `p[..., None]` reshape must not be applied to it.

- [ ] **Step 1: Write the failing tests** (append to `tests/test_design_gothic.py`).

```python
@pytest.mark.parametrize("w,h,k", [(0.7, 2.8, 1.5), (1.4, 2.9, 1.0), (1.2, 2.8, 1.0), (0.3, 8.0, 1.5),
                                   (2.0, 0.8, 1.5), (4.0, 1.6, 1.0), (3.0, 2.0, 1.0)])
def test_a_pointed_arch_has_the_asked_size_and_one_point(w, h, k):
    ring, spring, rise = ds._pointed_ring(w, h, k)
    assert ring[:, 0].min() == pytest.approx(-w / 2) and ring[:, 0].max() == pytest.approx(w / 2)
    assert ring[:, 1].min() == pytest.approx(0.0) and ring[:, 1].max() == pytest.approx(h)
    top = np.flatnonzero(np.isclose(ring[:, 1], h))
    assert len(top) == 1 and ring[top[0], 0] == pytest.approx(0.0, abs=1e-9)
    assert np.allclose(np.sort(ring[:, 0]), np.sort(-ring[:, 0]))  # symmetric
    assert Polygon(ring).is_valid and Polygon(ring).exterior.is_ccw and spring >= 0.05 - 1e-9
    assert spring + rise == pytest.approx(h)


def test_a_lancet_has_stained_glass_lead_bars_and_a_stone_surround():
    parts = ds.build("window_lancet")
    words = {ds.part_word("Lancet window", p): tuple(p.color) for p in parts}
    assert words["glass"] == ds.STAINED_GLASS and words["lead"] == ds.LEAD
    assert words["frame"] == ds.STONE and words["sill"] == ds.STONE
    assert ds.opening_outline("window_lancet", 0.7, 2.8)[:, 1].max() == pytest.approx(2.8)


def test_stained_glass_is_mostly_blue_pieces_between_lead_lines():
    img, name, _tile = dm.material("stained", ds.STAINED_GLASS)
    px = img.reshape(-1, 3).astype(float)
    assert name == "Stained glass" and img.shape[2] == 3
    assert abs(px.mean() - np.mean(ds.STAINED_GLASS)) < 25
    assert px[:, 2].mean() > px[:, 0].mean() and px[:, 2].mean() > px[:, 1].mean()  # mostly blue
    assert ((px[:, 0] > 120) & (px[:, 2] < 90)).mean() > 0.04  # ruby and gold pieces
    assert (px.max(axis=1) < 50).mean() > 0.05  # lead lines
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py`
  - Expected: FAIL with `AttributeError: … '_pointed_ring'`, `ValueError: There is no design called
    'window_lancet'`, and a missing "stained" role.
- [ ] **Step 3: Implement** the colours, `ARCH_RATIO`, `_pointed_ring`, the `opening_outline` branch, the "stained"
  texture role, `design_gothic.py` with `_add_all` and `_window_lancet`, and the registration.
- [ ] **Step 4: Run the Gothic tests, the catalogue-wide tests and the texture tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_design_materials.py`
  - Expected: all PASS. `window_lancet` passes the closed-model, wall push-in, panel picture, texture and
    unique-name tests.
- [ ] **Step 5: Commit** with the message "Designs: Gothic lancet window (pointed arch, stained glass), in its own
  design_gothic.py".

---

### Task 5: Twin lancets and the rose window

**Files:**
- Modify:
  - `postterra_sketchmapper/design_gothic.py`;
  - `postterra_sketchmapper/designs.py` (`opening_outline`: a `window_rose` branch).
- Test: `tests/test_design_gothic.py`

**Interfaces:**
- Consumes: `_pointed_ring`, `_add_all`, `STAINED_GLASS`, `LEAD` (Task 4).
- Produces:
  - `opening_outline("window_rose", w, h)`: 48 points round an ellipse w × h, from the bottom, counter-clockwise
    (like `window_round`, with `linspace(-π/2, 1.5π, 49)[:-1]`);
  - `design_gothic.rose_layout(w: float, h: float, lights: int) -> tuple[list[Polygon], list[Polygon]]`, which
    returns the (roundels, lights) glass holes in the window's (x, z).

**Twin lancets.** Width 1.4 (0.9–4.0), height 2.9 (1.6–9.0), push in 0.25 (0.05–0.6). Tip: "Gothic twin lancets: two
pointed lights and a round eye under one pointed arch (plate tracery)".
- The outline is one k = 1 arch.
- Mullion b = 0.1.
- The tracery is the inner arch minus two k = 1.25 lights. Each light is `(wi − b)/2` wide and shares the outer arch's
  springing line.
- The oculus has radius `ρ = Wc·(K − 0.25)/(2K + k)` and stands at height `√((k·a + ρ)² − (k·a)²)` above the spring.
  Its glass radius is `ρ − b/2`. Leave the eye out when the glass radius is < 0.12, or when the eye,
  grown by b, is not inside the inner arch (a low, wide window has no room for it).
- `STONE` tracery, `piece="tracery"`, from y 0.02 to d/2.
- One `STAINED_GLASS` part, `piece="glass"`, filling the lights and the eye.
- `ds._sill`.

**Rose window.** Width 2.4 (1.0–8.0), height 2.4 (1.0–8.0), push in 0.3 (0.05–0.8), and lights 12 (6–24, step 1,
unit `""`, decimals 0). Tip: "Gothic rose window: a round window of stone tracery, pointed lights round a hub and a
ring of roundels".
- Lay it out for D = min(w, h), then scale it to w × h with `shapely.affinity.scale`.
- Frame f = max(0.08, D/30). Bar b = max(0.05, D/33). R = D/2 − f.
- There are 2N roundels of radius `ρ = R·sin(π/2N)/(1 + sin(π/2N))` at R − ρ.
- There are N pointed lights, from the hub `Rh = max(0.16R, (b + 0.15)/(2·sin(π/N)))` out to `R − 2ρ`.
- Lower N, one at a time down to 6, while `2·(R − 2ρ)·sin(π/N) − b < 0.30`.
- `STONE` frame `piece="frame"`, from 0.02 to `max(0.06, d − 0.01)`. `STONE` tracery `piece="tracery"`, from 0.02
  to d/2.
- One `STAINED_GLASS` disc, `piece="glass"`, at d/2.

- [ ] **Step 1: Write the failing tests.**

```python
def _pieces(part):
    V, F = np.asarray(part.vertices, float), np.asarray(part.faces)
    uniq, inv = np.unique(np.round(V, 6), axis=0, return_inverse=True)
    F = inv.ravel()[F]
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(uniq),) * 2))[0]


@pytest.mark.parametrize("vals,lights", [(None, 3), ({"width": 4.0, "height": 1.6}, 2)])
def test_twin_lancets_have_two_lights_and_an_eye_when_there_is_room(vals, lights):
    parts = {ds.part_word("Twin lancets", p): p for p in ds.build("window_twin_lancet", vals)}
    assert _pieces(parts["glass"]) == lights and tuple(parts["tracery"].color) == ds.STONE
    v = ds.design("window_twin_lancet").values(vals)
    assert ds.opening_outline("window_twin_lancet", v["width"], v["height"])[:, 1].max() == pytest.approx(v["height"])


def test_a_rose_window_has_its_lights_and_roundels():
    roundels, lights = dg.rose_layout(2.4, 2.4, 12)
    assert (len(roundels), len(lights)) == (24, 12)
    small = dg.rose_layout(1.0, 1.0, 24)[1]
    assert 6 <= len(small) < 24  # too thin to read: fewer lights
    oval = ds.opening_outline("window_rose", 3.0, 2.0)
    assert len(oval) == 48 and np.ptp(oval[:, 0]) == pytest.approx(3.0) and np.ptp(oval[:, 1]) == pytest.approx(2.0)
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k "twin or rose"`
  - Expected: FAIL with `ValueError: There is no design called 'window_twin_lancet'` and
    `AttributeError: … 'rose_layout'`.
- [ ] **Step 3: Implement** `_window_twin_lancet`, `rose_layout`, `_window_rose`, the rose outline branch, and both
  `Design` entries.
- [ ] **Step 4: Run the Gothic, catalogue and texture tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_design_materials.py`
  - Expected: all PASS. Both windows pass the wall push-in test (centred at z 1.6) and the tile coverage test
    (> 0.08).
- [ ] **Step 5: Commit** with the message "Designs: Gothic twin lancets and rose window".

---

### Task 6: The pointed door

**Files:**
- Modify: `postterra_sketchmapper/design_gothic.py`
- Test: `tests/test_design_gothic.py`

**Interfaces:**
- Consumes: `_pointed_ring` and `ARCH_RATIO["door_pointed"] = 1.0` (Task 4).

**The door.** Width 1.2 (0.8–3.0), height 2.8 (2.0–5.0), push in 0.3 (0.05–0.8), and orders 1 (0–3, step 1,
unit `""`, decimals 0). Tip: "Gothic pointed door: a plank door with iron straps under a pointed arch, with stone
orders stepped back into the doorway".
- Follow the pattern of `_door_arched` (`designs.py:924-941`):
  - `WOOD` leaf and `WOOD_DARK` plank joints, with the same `strip.geom_type == "Polygon"` guard;
  - `DARK` straps at 0.35 and at `min(h·0.5, spring − 0.15)`, where `spring` comes from `_pointed_ring`;
  - a `BRASS` handle.
- The frame is `STONE`, `piece="frame"`.
- The orders: order i (1..orders) is the ring `outer.buffer(-0.15·(i − 1)) − outer.buffer(-0.15·i)`, starting at
  depth `d·i/(orders + 1)`. Each is `STONE`, `piece="orders"`. Leave out any ring that is empty, or that is not one
  polygon when the door is narrow.

- [ ] **Step 1: Write the failing tests.**

```python
def test_a_pointed_door_stands_on_the_floor_when_clicked_high():
    prj, bid = _block()
    _b, g, _m = ds.place_in_wall(prj, "door_pointed", bid, (6.0, 0.0, 6.0), (0.0, -1.0, 0.0))
    assert g.matrix[2, 3] == pytest.approx(ds.THRESHOLD)
    assert ds.design("door_pointed").category == "Doors"


def test_a_pointed_door_has_stone_orders_when_asked():
    words = lambda vals: [ds.part_word("Pointed door", p) for p in ds.build("door_pointed", vals)]
    assert "orders" in words({"orders": 3}) and "orders" not in words({"orders": 0})
    assert {"frame", "timber"} <= set(words(None))
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k door`
  - Expected: FAIL with `ValueError: There is no design called 'door_pointed'`.
- [ ] **Step 3: Implement** `_door_pointed` and its `Design` entry.
- [ ] **Step 4: Run the Gothic, catalogue and texture tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_design_materials.py`
  - Expected: all PASS, including `test_a_ready_building_is_whole_and_one_undo_step` (it looks for a `door_` key).
- [ ] **Step 5: Commit** with the message "Designs: Gothic pointed door with stone orders".

---

### Task 7: Pinnacle and Spire, and the spire's snap to the tower

**Files:**
- Modify:
  - `postterra_sketchmapper/design_gothic.py`;
  - `postterra_sketchmapper/ui/designtools.py` (`_design_ground_point` :113-122).
- Test: `tests/test_design_gothic.py`

**Interfaces:**
- Produces:
  - `design_gothic._pinnacle_at(m, x: float, y: float, z: float, p: float, h: float)`: a pinnacle of width p and
    height h, base middle at (x, y, z);
  - `design_gothic._pyramid(r: float, z0: float, z1: float, n: int, turn: float) -> (V, F)`: an n-sided pyramid
    with a single apex vertex (no zero-area triangles), turned by `turn`;
  - `design_gothic.snap_to_tower(prj, key: str, hit: dict | None) -> np.ndarray | None`, which returns
    `(cx, cy, hit z)` of the clicked building's footprint centroid when:
    - `key == "spire_octagon"`;
    - `hit["bid"]` is a building;
    - `hit["normal"][2] > 0.7`.
    Otherwise it returns None.

**Pinnacle.** Width 0.6 (0.3–1.5), height 4.0 (1.0–10.0). Tip: "Gothic pinnacle: a slender stone shaft with little
gables, a pointed cap and a finial".
- Plinth, 0.3p tall and 1.1p wide.
- Shaft up to `plinth + max(0.3, 0.38·(h − plinth))`.
- 4 gablets, `piece="gablets"`.
- A 4-sided `_pyramid` cap, turned π/4, `piece="cap"`.
- An `_ellipsoid` finial, `piece="finial"`.
- The top is exactly h.

**Spire.** Across 3.0 (1.0–10.0), height 12.0 (3.0–40.0, step 0.5). Tip: "Gothic spire: an eight-sided spire with
dormers and a cross; click a tower's flat top and it goes in the middle".
- r = F/2/cos(π/8).
- Base course `STONE`, `piece="base"`: 1.08r, up to hb = min(0.6, 0.05H).
- Cone: `LEAD`, `_pyramid(r, hb, 0.94H, 8, π/8)`, `piece="spire"`.
- 4 gabled lucarnes, `STONE`, `piece="lucarnes"`, at 0.15 of the height.
- `BRASS` cross, `piece="cross"`, its top at exactly H.

- [ ] **Step 1: Write the failing tests.**

```python
def _top(key, vals=None):
    return max(p.vertices[:, 2].max() for p in ds.build(key, vals))


def test_a_pinnacle_and_a_spire_reach_their_height():
    assert _top("pinnacle", {"height": 4.0}) == pytest.approx(4.0)
    assert _top("spire_octagon", {"height": 12.0}) == pytest.approx(12.0)
    words = {ds.part_word("Spire", p): tuple(p.color) for p in ds.build("spire_octagon")}
    assert words["spire"] == ds.LEAD and {"base", "lucarnes", "cross"} <= set(words)


def test_the_spire_snaps_to_the_middle_of_a_tower_top():
    prj = Project(); prj.new_scene()
    b = prj.add_building(box(10, 20, 16, 26), 20.0)
    hit = {"bid": b.id, "mid": None, "pos": np.array([11.0, 21.5, 20.0]), "normal": np.array([0.0, 0.0, 1.0])}
    assert np.allclose(dg.snap_to_tower(prj, "spire_octagon", hit), (13.0, 23.0, 20.0))
    assert dg.snap_to_tower(prj, "pinnacle", hit) is None
    assert dg.snap_to_tower(prj, "spire_octagon", {**hit, "bid": None}) is None
    from postterra_sketchmapper.ui.designtools import DesignTools
    host = SimpleNamespace(project=prj, _design_key="spire_octagon", _model_hit=lambda x, y: hit,
                           _in_plan=lambda x, y: False)
    assert np.allclose(DesignTools._design_ground_point(host, 0, 0), (13.0, 23.0, 20.0))
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k "pinnacle or snaps"`
  - Expected: FAIL with `ValueError: There is no design called 'pinnacle'` and a missing `snap_to_tower`.
- [ ] **Step 3: Implement** the helpers, both builders and both `Design` entries.
  - In `_design_ground_point`, when the floor hit is taken, return
    `dg.snap_to_tower(self.project, getattr(self, "_design_key", None), hit)` if it is not None, else the hit's
    `pos` as today.
- [ ] **Step 4: Run the Gothic, catalogue and texture tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_design_materials.py tests/test_window_parts.py`
  - Expected: all PASS, including the tile coverage (> 0.08) for both.
- [ ] **Step 5: Commit** with the message "Designs: Gothic pinnacle and spire (snaps to the middle of a tower top)".

---

### Task 8: The flying buttress

**Files:**
- Modify: `postterra_sketchmapper/design_gothic.py`
- Test: `tests/test_design_gothic.py`

**Interfaces:**
- Consumes: `_pinnacle_at` (Task 7).
- Produces: `design_gothic.arm_lines(values: dict) -> tuple[LineString, LineString]`, which returns the arm's
  (coping, underside) in the model's (y, z).

**The buttress.** Reach 3.5 (2.0–6.0), height at the wall 12.5 (4.0–25.0, step 0.5), arm width 0.5 (0.3–1.0), pier
width 0.9 (0.6–1.4). Tip: "Gothic flying buttress: a pier with a pinnacle and a half-arch reaching to the wall (turn
it to face the wall)".
- **The pier.** x from −pier/2 to pier/2 and y from 0 to 1.5·pier, on a plinth.
- **The coping.** It runs straight from the wall head (`1.5·pier + reach`, height) down towards the pier at 33°. Its
  pier end stays at least 0.4·height up.
- **The underside.** A circular arc through three points, with its sag (as a share of the chord) at most 0.12. The
  builder lowers the sag, then deepens the arm's ends, until the thinnest gap from coping to underside is ≥
  `max(0.35, reach/8)`.
- **The arm.** The polygon between the two lines, swept with `side_profile(-width/2, width/2)`, `piece="arm"`.
- **The pinnacle.** `_pinnacle_at` on the pier top, with p = 0.65·pier and h = 6.6p.

- [ ] **Step 1: Write the failing tests.**

```python
EXTREMES = [dict(reach=r, height=h, width=w, pier=p) for r in (2.0, 6.0) for h in (4.0, 25.0)
            for w in (0.3, 1.0) for p in (0.6, 1.4)]


@pytest.mark.parametrize("vals", [None] + EXTREMES)
def test_a_flying_buttress_arm_is_never_paper_thin(vals):
    v = ds.design("flying_buttress").values(vals)
    coping, under = dg.arm_lines(v)
    assert coping.distance(under) >= max(0.35, v["reach"] / 8) - 1e-6
    assert Polygon(list(coping.coords) + list(under.coords)[::-1]).is_valid
    assert coping.coords[0] == pytest.approx((1.5 * v["pier"] + v["reach"], v["height"]))  # the head, at the wall
    ymax = max(p.vertices[:, 1].max() for p in ds.build("flying_buttress", vals))
    assert ymax == pytest.approx(1.5 * v["pier"] + v["reach"])
```

- [ ] **Step 2: Run it and check it fails.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k buttress`
  - Expected: FAIL with `ValueError: There is no design called 'flying_buttress'`.
- [ ] **Step 3: Implement** `arm_lines`, `_flying_buttress` and the `Design` entry.
- [ ] **Step 4: Run the Gothic, catalogue and texture tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_design_materials.py`
  - Expected: all PASS.
- [ ] **Step 5: Commit** with the message "Designs: Gothic flying buttress (the arm keeps its thickness at every
  size)".

---

### Task 9: The Spire roof

**Files:**
- Modify:
  - `postterra_sketchmapper/design_gothic.py`;
  - `postterra_sketchmapper/designs.py` (`roof_facets`, before the `raise` at :1787);
  - `postterra_sketchmapper/ui/designs_panel.py` (:88-94: a square footprint for `roof_spire`);
  - `postterra_sketchmapper/ui/designtools.py:99` (the roof hint).
- Test:
  - `tests/test_design_gothic.py`;
  - `tests/test_designs.py:177-179` (one line in the `top` dict).

**Interfaces:**
- Consumes: `Solid.roof_faces()` (Task 2).
- Produces: `design_gothic.spire_roof_facets(poly: Polygon, values: dict, eave: float) -> list`, giving
  `[(Polygon, (a, b, c))]` for `Solid.from_roof`. `roof_facets` calls it for `key == "roof_spire"` (a lazy import).

**The Spire roof.** Spire height 10 (2–40, step 0.5), sides 8 (4–12, step 1, unit `""`, decimals 0). Tip: "Gothic
spire roof: a tall pointed spire rising from a tower top; on a square tower its corners stay flat for pinnacles".
- If `poly.convex_hull.area > poly.area · 1.001`, raise `ValueError("A spire roof needs a building with no inward
  corners.")`.
- θ is the direction of the longest edge (oriented counter-clockwise). c is the centroid. r is the distance from c to
  the footprint's boundary, and R = r/cos(π/N).
- The N-gon has vertices at angles `θ − π/2 + 2πk/N − π/N`, at radius R from c. Clip it to the footprint (`base`).
- For each edge (p, q) of `base`, the region is `Polygon(c, c + (p − c)·1.6, c + (q − c)·1.6) ∩ base`. Its plane
  goes through (p, eave), (q, eave) and (c, eave + height), from a 3-point solve.
- Each part of `poly − base` larger than 1e-4 m² gets the plane `(0, 0, eave)`.
- The hint is `extra = f" ({v['pitch']:g}°)" if "pitch" in v else (f" ({v['height']:g} m)" if "height" in v else
  f" ({v['parapet']:g} m)")`.

- [ ] **Step 1: Write the failing tests.** Add `"roof_spire": 9 + v["height"]` to the `top` dict in
  `tests/test_designs.py:177-179`. Append the following to `tests/test_design_gothic.py`.

```python
def _steep(s, eave):
    return [f for f in range(len(s.faces)) if s.vertices[s.faces[f][0], 2].max() > eave + 0.5]


def test_a_spire_roof_on_a_square_tower():
    prj, bid = _block(6.0, 6.0, 20.0)
    b = ds.apply_roof(prj, "roof_spire", bid, {"height": 10.0})
    s = b.solid
    assert s.is_closed() and b.roof_z == pytest.approx(20.0) and b.top_z == pytest.approx(30.0)
    assert len(_steep(s, 20.0)) == 8 and all(s.roof_faces()[f] for f in _steep(s, 20.0))
    ledges = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.99 and s.vertices[s.faces[f][0], 2].max() < 20.01]
    assert len(ledges) == 4  # the corners stay flat for pinnacles
    four = ds.apply_roof(prj, "roof_spire", bid, {"height": 10.0, "sides": 4}).solid
    assert len(_steep(four, 20.0)) == 4


def test_a_spire_roof_on_a_turned_tower_follows_its_edges():
    prj = Project(); prj.new_scene()
    sq = shapely.affinity.rotate(box(0, 0, 6, 6), 30, origin="centroid")
    b = prj.add_building(sq, 20.0)
    s = ds.apply_roof(prj, "roof_spire", b.id).solid
    assert s.is_closed() and len(_steep(s, 20.0)) == 8 and s.heights()[1] == pytest.approx(20.0)


def test_another_roof_after_a_spire_starts_at_the_old_eaves():
    prj, bid = _block(6.0, 6.0, 20.0)
    ds.apply_roof(prj, "roof_spire", bid, {"sides": 4})  # no flat ledges: only the rule keeps the eaves
    b = ds.apply_roof(prj, "roof_pyramid", bid, {"pitch": 30})
    assert b.roof_z == pytest.approx(20.0) and b.top_z == pytest.approx(20.0 + 3.0 * np.tan(np.radians(30)))


def test_a_spire_roof_needs_no_inward_corners():
    prj = Project(); prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (8, 0), (8, 3), (3, 3), (3, 8), (0, 8)]), 10.0)
    with pytest.raises(ValueError, match="no inward corners"):
        ds.apply_roof(prj, "roof_spire", b.id)


def test_the_roof_hint_shows_the_spire_height():
    from postterra_sketchmapper.ui.designtools import DesignTools
    said = []
    host = SimpleNamespace(_design=lambda: ds.design("roof_spire"), _design_values=lambda: {"height": 10.0, "sides": 8.0},
                           _hint=said.append)
    DesignTools._design_hint(host)
    assert said[0].startswith("Click a building to give it a spire roof (10 m)")
```

- [ ] **Step 2: Run them and check they fail.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k spire_roof tests/test_designs.py -k roofs_keep`
  - Expected: FAIL with `ValueError: There is no design called 'roof_spire'`.
- [ ] **Step 3: Implement** `spire_roof_facets`, the `roof_facets` branch, the `Design` entry, the panel's square
  footprint and the hint.
- [ ] **Step 4: Run the Gothic, catalogue and steep-roof tests.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py tests/test_designs.py tests/test_steep_roofs.py`
  - Expected: all PASS, including `test_roofs_keep_the_walls_and_their_openings[roof_spire]` (top 19 on the
    12 × 8 block) and the tile coverage.
- [ ] **Step 5: Commit** with the message "Designs: Gothic spire roof (an eight-sided spire on any tower, its eaves
  kept)".

---

### Task 10: Catalogue check, saving, README, full suite and self-test

**Files:**
- Modify: `README.md` (:448-466, the Designs section)
- Test: `tests/test_design_gothic.py`

- [ ] **Step 1: Write the tests.**

```python
GOTHIC = ("window_lancet", "window_twin_lancet", "window_rose", "door_pointed", "pinnacle", "spire_octagon",
          "flying_buttress", "roof_spire")


def test_the_gothic_pieces_come_after_the_others_in_their_kinds(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel
    assert tuple(d.key for d in ds.DESIGNS[-8:]) == GOTHIC
    kinds = {k: ds.design(k).category for k in GOTHIC}
    assert kinds == {"window_lancet": "Windows", "window_twin_lancet": "Windows", "window_rose": "Windows",
                     "door_pointed": "Doors", "pinnacle": "Pillars", "spire_octagon": "Pillars",
                     "flying_buttress": "Pillars", "roof_spire": "Roofs"}
    assert all(ds.design(k).tip.startswith("Gothic") for k in GOTHIC)
    panel = DesignsPanel()
    assert {d.key for d in panel.find("gothic")} == set(GOTHIC)
    panel.deleteLater()


def test_gothic_pieces_and_a_spire_roof_save_and_open(tmp_path):
    prj, bid = _block(12.0, 8.0, 9.0)
    tower = prj.add_building(box(20, 0, 26, 6), 20.0)
    ds.place_in_wall(prj, "window_rose", bid, (6.0, 0.0, 4.5), (0.0, -1.0, 0.0))
    ds.place_in_wall(prj, "door_pointed", bid, (3.0, 0.0, 1.0), (0.0, -1.0, 0.0))
    ds.apply_roof(prj, "roof_spire", tower.id)
    ds.place_model(prj, "pinnacle", (20.4, 0.4, 20.0))
    prj.save(tmp_path / "g.ptsm")
    back = Project.open(tmp_path / "g.ptsm")
    t = back.building(tower.id)
    assert (t.roof_z, t.top_z) == pytest.approx((20.0, 30.0))
    assert sorted(m.name for m in back.models) == sorted(m.name for m in prj.models)
    assert sorted(p.name for m in back.models for p in m.parts) == sorted(p.name for m in prj.models for p in m.parts)
```

- [ ] **Step 2: Run them.**
  - Run: `python -m pytest -p no:anyio -q tests/test_design_gothic.py -k "after_the_others or save_and_open"`
  - Expected: PASS. Both guard work the earlier tasks did. If either fails, find which task broke the order or the
    saving, and fix it there.
- [ ] **Step 3: Update the README.**
  - Change "84 designs" to "92 designs".
  - In the table, add to the rows:
    - Pillars: "pinnacle, spire, flying buttress";
    - Doors: "pointed";
    - Windows: "lancet, twin lancets, rose";
    - Roofs: "spire".
  - Add one bullet, **Gothic pieces**. Say that searching *gothic* finds them all; that the Spire goes to the middle
    of a tower top it's clicked on; that the Spire roof is the tower's own roof; that steep faces starting above the
    ground count as roof (colour, roof height, Paint Bucket, the photo from above); and that each Gothic window has
    one stained-glass part that a picture can be fitted to.
- [ ] **Step 4: Run the full suite and the self-test.**
  - Run: `python -m pytest -p no:anyio -q > "$SP/gothic_suite.txt" 2>&1; tail -5 "$SP/gothic_suite.txt"`
  - Expected: "N passed", 0 failed.
  - Run: `POSTTERRA_HOME=$(mktemp -d) python -X faulthandler -u -m postterra_sketchmapper --selftest "$SP/gothic_selftest.png"`
  - Expected: every check OK. If only `_selftest_themes` fails, rerun it alone with
    `python "$SP/one_gui_step.py" . _selftest_themes`.
- [ ] **Step 5: Commit** with the message "Gothic pieces: README, catalogue and save tests".

---

### Task 11: St Peter's Church v3 with the new pieces (outside the repo)

**Files:**
- Create:
  - `C:\Users\User\Documents\St Peters Church Kuching - build script v3.py`, started from the v2 script beside it;
  - `C:\Users\User\Documents\St Peters Church Kuching (Gothic).ptsm`.
- Pictures go in `$SP/v3`, from `$SP/render_church.py`.
- No repo change and no commit.

- [ ] **Step 1: Write the v3 script.** Start from the v2 script and make these changes:
  - `door_arched` becomes `door_pointed`, with `orders` 2 on the west and transept doors;
  - `window_arched` becomes `window_lancet` (and `window_twin_lancet` in the aisle bays);
  - the west front and the transept ends get `window_rose` (width 5.0, lights 16);
  - the two towers get `apply_roof(…, "roof_spire", …, {"height": 10.9})`, replacing v2's hand-made spire facets;
  - `place_model(…, "pinnacle", …)` goes on the 4 corner ledges;
  - `flying_buttress` models stand at the v2 piers, turned to the nave;
  - stained-glass pictures are fitted onto the main windows' part named "… glass", found by part name, not by
    `ds.GLASS`.
- [ ] **Step 2: Run it.**
  - Run: `PYTHONPATH=. python "C:/Users/User/Documents/St Peters Church Kuching - build script v3.py" "C:/Users/User/Documents/St Peters Church Kuching (Gothic).ptsm"`
  - Expected: it prints the saved counts, and nothing is skipped (or each skip is explained and fixed by moving the
    piece).
- [ ] **Step 3: Render the 4 views and compare them with v2.**
  - Run: `python "$SP/render_church.py" "C:/Users/User/Documents/St Peters Church Kuching (Gothic).ptsm" "$SP/v3"`
  - Expected: 4 PNGs. Looked at side by side with `$SP/v2`, v3 is at least as detailed: pointed arches, rose windows,
    spires in roof colour, pinnacles and flying buttresses.
- [ ] **Step 4: Send the pictures to the user** with SendUserFile.
