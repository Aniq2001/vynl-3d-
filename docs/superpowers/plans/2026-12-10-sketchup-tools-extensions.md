# SketchUp Tools + Extensions batch — implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Quick-win tools, Dimensions, Pipe / Copy Along Path, Curtain wall / Lattice, Solid Tools (own CSG in Rust
with a Python twin) + Check solid, Round Corner, and SketchUp-style Tools + Extensions menus in SketchMapper.

**Architecture:** Geometry in new Qt-free modules (`quick_ops.py`, `dimensions.py`, `pathtools.py`, `curtain.py`,
`csg.py`, `solid_ops.py`; Rust `rust/src/csg.rs`); UI in one new mixin `ui/extension_tools.py` (`ExtensionTools`)
placed before `SketchUpTools` in `MainWindow`'s bases, chaining the existing hooks with `super()`. Shared files get
small anchored edits only.

**Tech Stack:** Python 3.13 (the `python` on PATH; never `-I`, PySide6 is in the user site), PySide6, PyVista/VTK,
numpy, shapely; Rust 1.100 (`~/.cargo/bin`), PyO3 0.23, numpy crate 0.23.

**Spec:** `docs/superpowers/specs/2026-12-10-sketchup-tools-extensions-design.md` (read it with this plan; its
"Calls made after the builder check" section is binding).

## Global Constraints

- No third-party extension code, icons or names in code, UI text, tooltips or README.
- Every model-changing action is one undo step (`project.checkpoint()` once, before the change).
- New keys only (never re-bind an existing shortcut); nothing removed or renamed in the menus.
- Off-screen tests (`tests/conftest.py` sets `QT_QPA_PLATFORM=offscreen`); real-window checks only on a hidden
  desktop (`python <scratch>/hidden_desktop.py <desktop> <exe> <args>`); real-app waits: QEventLoop +
  QTimer.singleShot, not QTest.qWait.
- One heavy job at a time: before any test run of more than one file, check no other `python -m pytest tests` runs.
- Don't commit or push: the 5-minute auto-sync commits. So every edit must leave the app working on its own.
- Other sessions edit the same folder: re-read a shared file just before editing it; anchored edits only.
- `_core.pyd` is rebuilt only when no Python has it loaded (check processes first); build:
  `python tools/build_rust.py`.
- Status / hint text is plain short English like the existing tools ("Click the first point · Esc cancels").

## Review Focus

1. **Faces lying on faces** (two buildings sharing a wall, a roof flush with another): Solid Tools must give a closed
   result with no face left between them — test `test_union_of_touching_blocks_is_one_closed_box` (Task 12/13).
2. **A cutter that misses** (Subtract with no overlap): nothing changes and the user is told — test
   `test_subtract_without_overlap_changes_nothing` (Task 14).
3. **Undo after every new tool** returns exactly the state before (dimensions, attached models, paint, tags, CSG) —
   each task's `..._is_one_undo_step` test.
4. **Old project files** (no `dimensions` / `attached` keys) open, and new ones round-trip — tests in Tasks 5 and 9.
5. **Locked tags and locked groups** are never changed by Tag, Stretch, Round Corner, Solid Tools — tests
   `test_locked_items_are_left_alone` in Tasks 3, 4, 14, 17.

---

## Part A — scaffolding and quick wins

### Task 1: ExtensionTools mixin wired into the window

**Files:**
- Create: `postterra_sketchmapper/ui/extension_tools.py`
- Modify: `postterra_sketchmapper/gui.py` (import; `MainWindow` bases: `ExtensionTools` before `SketchUpTools`;
  `self._init_extension_tools()` right after `self._init_sketchup_tools()`; `click_at`: `mode in SU_CLICK_TOOLS or
  mode in EXT_CLICK_TOOLS`)
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- Produces: `EXT_CLICK_TOOLS: tuple[str, ...]`; `EXT_LABELS: dict[mode, label]`, `EXT_HINTS`, `EXT_INSTRUCTOR`
  (registered like `sketchup_tools._init_sketchup_tools` does: `gui.STEP_HINTS`, `tray.INSTRUCTOR`,
  `self.tool_labels`, `self.tool_actions[mode]` in the select action group); `self.extensions_menu: QMenu`
  (top-level "&Extensions" in `self.main_menu`, inserted after Tools); `self._ext_state: dict | None` (the clicks
  a tool has so far, reset on mode change).
- Hooks overridden with `super()` chaining: `_su_tools_mode_changed(mode)`, `_su_tools_click(mode, x, y, ctrl)`,
  `_su_tools_move(x, y)`, `_su_typed(text)`, `_sketch_after_render()`.

- [ ] Step 1: test `test_window_has_extension_tools_and_menu` (one `gui.MainWindow()`, module-scoped fixture
  `win` reused by later UI tests in this file): `"Extensions" in` the ☰ menu titles; for each mode in
  `EXT_LABELS`, `win.tool_actions[mode]` exists and choosing it sets `win.click_mode == mode`.
- [ ] Step 2: run `python -m pytest tests/test_extension_tools.py -q` → FAIL (module missing).
- [ ] Step 3: write the module skeleton (empty tool tables filled by later tasks) and the four gui.py edits.
- [ ] Step 4: run the test → PASS; also `python -m pytest tests/test_sketchup_tools.py tests/test_ui_toolfinder.py -q`
  → PASS.

### Task 2: Lasso select

**Files:**
- Modify: `postterra_sketchmapper/ui/sketchup_extras.py` (`box_hits` accepts a shapely polygon as *rect*;
  `_begin_box_select(x, y, lasso=False)`, `_box_drag_to` / `_end_box` handle `d["lasso"]`; `items_in_box(ren,
  rect, crossing)` accepts a polygon), `postterra_sketchmapper/gui.py` (`_on_left_press`: `elif self.click_mode ==
  "lasso" and self._begin_box_select(x, y, lasso=True)`)
- Modify: `ui/extension_tools.py` (mode `"lasso"`, label "Lasso", key Shift+Space if `QKeySequence("Shift+Space")`
  is unused in the window, else no key)
- Test: `tests/test_sketchup_extras.py`, `tests/test_extension_tools.py`

**Interfaces:**
- Produces: `loop_is_anticlockwise(pts_display: (N,2)) -> bool` in `sketchup_extras.py` (display y points up, so
  anticlockwise on screen = positive shoelace area).
- Loop drawn as a dashed/solid outline widget like `_SelectBox` (a `QPainterPath` of the points).

- [ ] Step 1: tests `test_box_hits_takes_a_loop` (L-shaped loop: a square wholly in the L's foot is inside; one in
  the notch is not; crossing: touching counts) and `test_anticlockwise_loop_means_crossing`;
  window test `test_lasso_selects_what_is_inside` (two blocks; drive `_begin_box_select(..., lasso=True)`,
  `_box_drag_to` over a loop round the first block's screen points, `_end_box`) → only the first selected.
- [ ] Step 2: run → FAIL. Step 3: implement. Step 4: run both test files → PASS.

### Task 3: Tag tool, Select same, Show only this material

**Files:**
- Create: `postterra_sketchmapper/quick_ops.py`
- Modify: `ui/extension_tools.py` (mode `"tagtool"` "Tag"; Edit > Select submenu: *Same material*, *Same tag*,
  *All buildings*, *All models*; right-click menu gets *Select same material* / *Select same tag* / *Show only this
  material* when something is selected — add through the existing context-menu builder in `sketchup_extras.py`
  with one anchored call `self._ext_context_items(menu)` guarded by `hasattr`)
- Test: `tests/test_quick_ops.py`, `tests/test_extension_tools.py`

**Interfaces:**
- `material_key(prj, kind: str, iid: int) -> tuple` — building: `("b", wall texture name or colour, roof texture
  name or colour)` from `building_textures[bid]` else `prj.textures` / `prj.colors`; model: `("m", color or "own")`.
- `same_material(prj, kind, iid) -> tuple[set, set]`; `same_tag(prj, kind, iid) -> tuple[set, set]`.
- `tag_items(prj, bids, mids, tag: str) -> int` (count changed; one undo step via `prj.move_to_layer`; locked
  items skipped).
- Tag tool: click → the clicked thing (group: all members via `prj.group_items`) to `prj.current_layer`;
  Alt+click → `prj.current_layer = that thing's layer`; sticker click → status "Stickers follow their wall".
- Show only this material: `self._hide(everything not in same_material(...), ...)` (existing `_hide`).

- [ ] Step 1: tests `test_same_material_groups_by_wall_and_roof`, `test_same_tag`, `test_tag_items_is_one_undo_step`,
  `test_locked_items_are_left_alone` (item on a locked tag keeps its tag), window test
  `test_show_only_this_material_hides_the_rest_and_unhide_all_brings_it_back`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 4: Flip upside down, Purge unused, Remove all paint, Stretch to area

**Files:**
- Modify: `postterra_sketchmapper/quick_ops.py`, `ui/extension_tools.py`, `ui/sketchup_extras.py`
  (`flip_selection(axis)` accepts `"z"`; Flip Along menu gets *Blue Direction*)
- Test: `tests/test_quick_ops.py`

**Interfaces:**
- `flip_z(prj, bids, mids) -> int` — models: matrix ← reflection in Z about the selection's middle height;
  buildings with a solid: `solid.transformed(reflection)` through `_with_solid`; blocks unchanged. One undo step.
- `purge_unused(prj) -> dict[str, list[str]]` — `{"components": prj.purge_definitions() names, "tags": removed
  layer names}`; never tag "0" or `prj.current_layer`; one undo step (skip checkpoint when nothing to purge).
- `remove_all_paint(prj) -> int` — clears `prj.building_textures`, sets every `model.color = None`; returns how many
  things changed; one undo step. UI asks Yes/No first (`QMessageBox.question`, default No).
- `stretch_to_area(prj, bid, area: float, axis: str | None = None) -> Building` — factor `sqrt(area/old)` both
  ways, or `area/old` along `"x"` / `"y"`, about the footprint centroid; solid scaled the same; `ValueError` for
  area ≤ 0. UI: select one building, command `STRETCH` or Extensions item, then type `120`, `120,x`, `120,y`.

- [ ] Step 1: tests `test_flip_z_turns_a_model_upside_down` (z of the top vertex becomes the bottom, x/y unchanged),
  `test_flip_z_leaves_a_block_alone`, `test_purge_removes_unused_components_and_empty_tags_only`,
  `test_remove_all_paint_and_undo`, `test_stretch_to_area_even` (10×10 → 200 m²: area 200 ± 1e-6, centroid same),
  `test_stretch_to_area_along_x` (width ×2, depth same), `test_locked_items_are_left_alone` (stretch refuses a
  locked building with ValueError).
- [ ] Step 2–4: FAIL → implement → PASS.

## Part B — Dimensions

### Task 5: Dimension records in the project

**Files:**
- Create: `postterra_sketchmapper/dimensions.py`
- Modify: `postterra_sketchmapper/project.py` (`self.dimensions: list[dict] = []` in `__init__`, `_state`,
  `_restore`, `new_scene` reset, `save` key `"dimensions"`, `open` reads `doc.get("dimensions", [])`;
  `item_pose` / `_apply_transform` move owned dimensions; `remove_items` drops dimensions owned by removed items)
- Test: `tests/test_dimensions.py`

**Interfaces:**
- `make_dimension(a, b, offset, owner=None, text="") -> dict` (keys `a`, `b`, `offset` lists of 3 floats; `owner`
  `["b", id] | ["m", id] | None`; `text`).
- `offset_towards(a, b, p) -> np.ndarray` — the part of `p - a` square to AB (0 vector when p is on AB).
- `dimension_geometry(d, tick=None) -> (points (N,3), segments (K,2) int)` — dimension line a+o → b+o, extension
  lines a → a+o·1.05 and b → b+o·1.05, two ticks at 45° in the plane of AB and o, tick length
  `0.03 * |AB|` clamped to 0.05–0.4 m.
- `dimension_text(d, unit_m: float = 1.0, unit_name: str = "m", decimals: int = 2) -> str` — `text` with `<>`
  replaced by the length, else the length like `"12.35 m"`.
- `Project.add_dimension(a, b, offset, owner=None, text="") -> int`, `Project.remove_dimension(i)`,
  `Project.set_dimension_text(i, text)` — each one undo step.
- Owner rule: owned by a building when both points are within 0.05 m of its solid's surface; by a model when within
  0.05 m of its world mesh (nearest-vertex/triangle distance via its bounds then triangles).
- Following: in `item_pose`, `"dims": {i: (a, b, o)}` for dimensions owned by the posed items; `_apply_transform`
  sets `a, b ← a·T`, `o ← R·o` (R = linear part).

- [ ] Step 1: tests `test_offset_is_square_to_the_line`, `test_geometry_has_line_extensions_and_ticks`,
  `test_text_with_length_placeholder`, `test_add_dimension_is_one_undo_step`,
  `test_dimensions_round_trip_in_the_project_file`, `test_old_project_without_dimensions_opens`,
  `test_owned_dimension_moves_and_turns_with_its_building`, `test_owned_dimension_goes_with_its_building`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 6: Dimension tool

**Files:**
- Modify: `ui/extension_tools.py` (mode `"dimension"` "Dimension"; `render_dimensions(render=True)` called from
  `_sketch_after_render`; View menu checkable *Dimensions* `self.show_dims_act`; Eraser: `_ext_erase_at(x, y)`
  hooked by one anchored line in `ui/sketchtools.py` eraser before the annotation check; Select click near a
  dimension selects it, Delete removes it)
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- Points from `self._tape_locked(self._tape_point(x, y), x, y)` (same snapping as Measure).
- `dimension_click_at(p: np.ndarray) -> bool` (three calls: a, b, offset point) — testable without the mouse.
- Actors `"dimensions"` (lines, `pickable=False`, dark line like Measure, width 1.5) and `"dimension_labels"`
  (`add_point_labels`, label style as `render_annotations`).
- Typed text right after placing → `set_dimension_text(last, text)`.
- Units: Model Info's unit if the project has one (read `prj` unit field if present), else metres.

- [ ] Step 1: window tests `test_three_points_make_a_dimension` (via `dimension_click_at`), `test_typed_text_replaces_label`,
  `test_dimensions_hide_with_the_view_switch`, `test_eraser_removes_a_dimension` (via `_ext_erase_at` on the
  projected label point).
- [ ] Step 2–4: FAIL → implement → PASS.

## Part C — Pipe and Copy Along Path

### Task 7: Path geometry

**Files:**
- Create: `postterra_sketchmapper/pathtools.py`
- Test: `tests/test_pathtools.py`

**Interfaces:**
- `pipe_mesh(path: (N,3), radius: float, sides: int = 16, closed: bool = False) -> (V, F)` — rings at every point,
  mitred (ring at a bend lies in the bisecting plane, scaled by 1/cos(half-turn), capped at 4×); open pipes get
  flat end caps; outward faces; ValueError for < 2 distinct points or radius ≤ 0.
- `points_along(path: (N,3), count: int | None = None, spacing: float | None = None) -> (pos (K,3), heading_deg (K,))`
  — count: K = count points from start to end inclusive (count ≥ 2; count 1 = the start); spacing: from the
  start every `spacing` m, the end only if it falls on a step; heading = direction of travel seen from above, in
  degrees from +X (the segment's, at a corner the outgoing one).

- [ ] Step 1: tests `test_straight_pipe_volume` (L=10, r=0.1 → π·0.01·10 within 2 % at 16 sides... use the polygon
  area `0.5·16·r²·sin(2π/16)·L` within 1e-6), `test_pipe_is_closed` (every edge used twice, open and closed
  paths), `test_mitre_keeps_the_radius_at_a_right_angle` (distance from bend centre-line ≥ r·0.999),
  `test_points_along_count_hits_both_ends`, `test_points_along_spacing`, `test_headings_follow_the_path`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 8: Pipe and Copy Along Path tools

**Files:**
- Modify: `ui/extension_tools.py` (modes `"pipe"` "Pipe Along Path", `"copypath"` "Copy Along Path")
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- Path clicks: `path_click_at(p)`; finish with Enter (`_ext_finish()` from the window's Enter handling the same way
  Polygon finishes — find the Polygon Enter path in gui.py and add the call there) or clicking the first point
  (closes). Preview line actor `"ext_preview"`.
- Pipe: radius typed any time (`0.05` default, `self._pipe_radius`); result via `self._add_shape_model("Pipe", V, F,
  (150, 155, 160), "pipe")`; Alt+click a building = its roof edge ring (`b.polygon.exterior` at `b.roof_z`, closed)
  and the pipe is attached to it (Task 9 API).
- Copy Along Path: needs a selection when the tool starts (else hint "Select what to copy first"); after Enter the
  prompt "Type how many copies, or the spacing like 2.5m"; `10` → count, `2.5m` → spacing; Tab toggles "turn with
  the path"; transforms: translation from the selection's bottom-centre to each point (+ `_rotation_z(heading -
  heading0)` about that point when turning) → `prj._copy_with(bids, mids, transforms)`.

- [ ] Step 1: window tests `test_pipe_from_three_points_is_one_model_and_one_undo_step`,
  `test_copy_along_path_makes_ten_copies_ending_at_the_end`, `test_copy_along_path_spacing`,
  `test_copies_turn_with_the_path_unless_tab`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 9: Models attached to a building

**Files:**
- Modify: `postterra_sketchmapper/project.py` (`self.attached: dict[int, int] = {}` model id → building id in
  `__init__`, `_state`, `_restore`, `new_scene`, `save` (`"attached": [[mid, bid], ...]`), `open`;
  `_transform_items`: add attached models of the moved buildings to `mids` before posing; `remove_items`: removing
  a building removes its attached models; removing a model drops its link; `_copy_with`: copies of a building get
  copies of its attached models, linked to the copy)
- Test: `tests/test_attached_models.py`

**Interfaces:**
- `Project.attach_model(mid, bid)`, `Project.attached_models(bid) -> list[int]` (no undo step of their own: they are
  called inside the step that made the model).

- [ ] Step 1: tests `test_attached_model_moves_turns_and_mirrors_with_its_building`,
  `test_attached_model_is_deleted_with_its_building`, `test_moving_the_model_alone_keeps_the_link`,
  `test_copying_a_building_copies_its_attached_models`, `test_attached_round_trip_and_old_files`.
- [ ] Step 2–4: FAIL → implement → PASS.

## Part D — Curtain wall and Lattice

### Task 10: Curtain wall and lattice meshes

**Files:**
- Create: `postterra_sketchmapper/curtain.py`
- Test: `tests/test_curtain.py`

**Interfaces:**
- `face_frame(outline3d: (N,3), normal) -> (origin, u, v)` — u horizontal along the face (for a roof: along its
  longest edge), v = n × u.
- `curtain_parts(outline3d, normal, cols: int, rows: int, frame: float = 0.1, depth: float = 0.12, gap: float = 0.01,
  glass: bool = True, pattern: str = "square", holes=()) -> list[tuple[str, V, F, rgb]]` — `"Frame"` (boxes for the
  outline and the grid lines, clipped to the outline minus holes with shapely in (u, v)) and `"Glass"` (one flat
  quad/polygon per pane, 2 cm thick, colour (170, 196, 210)) placed `gap` out from the face; `pattern="diagonal"`
  = grid lines at ±45°.
- `cells_for_sizes(width, height, size_u, size_v) -> (cols, rows)` (round to nearest, ≥ 1).

- [ ] Step 1: tests `test_four_by_three_gives_twelve_panes`, `test_frames_and_panes_stay_inside_a_gable`,
  `test_hole_in_the_face_is_left_open`, `test_diagonal_lattice_bars_are_at_45_degrees`,
  `test_everything_sits_a_centimetre_out`, `test_sizes_to_cells`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 11: Curtain wall and Lattice tools

**Files:**
- Modify: `ui/extension_tools.py` (modes `"curtain"` "Curtain wall", `"lattice"` "Lattice")
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- Click → `hit = self._model_hit(x, y)`; building: `s = _solid_of(b)`, `f = s.face_at(hit["pos"], hit["normal"])`,
  outline `s.loop_points(f, 0)`, holes `s.loop_points(f, i)` for i ≥ 1, normal `s.normal(f)`; curtain refuses
  faces with |nz| > 0.3 ("Click a wall"). Typed `4,3` or `1.5m,3.6m` (before or right after; after: replaces the
  last one, same undo step via `_replace_shape_model`). Tab: frame 0.06 / 0.1 / 0.15 (curtain), square / diagonal
  (lattice). Result: one model with the parts (`prj._add_geo_model` with several `MeshPart`s), attached to the
  building (Task 9).
- `curtain_on_face(bid, point, normal, cols, rows) -> int` (model id) — testable without the mouse.

- [ ] Step 1: window tests `test_curtain_wall_on_a_block_wall_is_attached_and_one_undo_step`,
  `test_curtain_refuses_a_roof`, `test_typed_size_after_replaces_the_last_one`.
- [ ] Step 2–4: FAIL → implement → PASS.

## Part E — Solid Tools and Check solid

### Task 12: CSG engine, Python twin

**Files:**
- Create: `postterra_sketchmapper/csg.py`
- Test: `tests/test_csg.py`

**Interfaces:**
- Mesh tuple: `(V (n,3) float64, F (m,3) int64, UV (n,2) float64 | None, tag (m,) int64)`.
- `csg(op: str, a: tuple, b: tuple, engine: str = "auto") -> tuple` — op in `"union" | "subtract" | "intersect"`
  (a − b for subtract); `engine` `"auto"` (Rust if `_core.csg` exists), `"python"`, `"rust"`; returns a triangle
  mesh (polygons fan-triangulated), UV interpolated linearly on every split, tags carried.
- `mesh_volume(V, F) -> float`, `open_edges(F) -> int` (edges used once), `box_mesh(lo, hi, tag=0) -> tuple`
  (test helper, also used by Round Corner).
- `TooBig(Exception)` raised by the twin when more than `TWIN_LIMIT = 20_000` triangles would enter the tree.
- Algorithm (the classic BSP polygon CSG): polygons with vertices (pos, uv), plane from the polygon;
  `split(poly, plane, eps=1e-6)` → coplanar-front / coplanar-back / front / back, interpolating pos and uv; node
  build picks the first polygon's plane; `clip_to`, `invert`, `all_polygons`; union = a.clip(b); b.clip(a);
  b.invert(); b.clip(a); b.invert(); a.build(b.all()); subtract and intersect as usual. **Box guard:** triangles of
  either input wholly outside the other's bounding box (grown by eps) skip the trees: kept for union, kept from a
  for subtract (dropped from b), dropped for intersect. Output polygons go through a vertex weld (1e-7) before
  fan triangulation.

- [ ] Step 1: tests `test_union_of_overlapping_cubes_volume` (unit cubes offset 0.5 in x → 1.5), `test_subtract`
  (→ 0.5), `test_intersect` (→ 0.5), `test_union_of_touching_blocks_is_one_closed_box` (cubes sharing a face → 2,
  `open_edges == 0` after `solid_ops` clean-up is Task 14; here: volume 2 and total area 10), `test_results_are_closed`
  (`open_edges == 0` for overlap cases), `test_tags_and_uv_survive_splits` (UV at a split point = linear mix),
  `test_disjoint_union_keeps_both_untouched`, `test_twin_refuses_too_big`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 13: CSG engine in Rust

**Files:**
- Create: `rust/src/csg.rs`; Modify: `rust/src/lib.rs` (`mod csg;` + `m.add_function(wrap_pyfunction!(csg::csg, m)?)?`),
  `rust/Cargo.toml` description line
- Modify: `postterra_sketchmapper/csg.py` (uses `_core.csg` when present)
- Test: `tests/test_csg.py` (parametrize the Task 12 cases over `["python", "rust"]`, Rust skipped when
  `not hasattr(_core, "csg")`), plus `test_engines_agree_on_random_boxes` (30 seeded pairs of random boxes rotated
  about Z, all three ops: volumes within 1e-6, areas within 1e-5).

**Interfaces:**
- `_core.csg(op: str, va, fa, uva, taga, vb, fb, uvb, tagb) -> (v, f, uv, tag)` with numpy arrays
  (float64 (n,3), int64 (m,3), float64 (n,2) — zeros when no UV, int64 (m,)); same algorithm and epsilon as the
  twin; no TooBig limit; tree built iteratively (an explicit stack, no recursion depth limit).

- [ ] Step 1: add the parametrized tests → Rust cases SKIP (not built yet).
- [ ] Step 2: write csg.rs; check no Python holds `_core.pyd`
  (`Get-Process python* | Select Id,Path` and other sessions' pytest), then `python tools/build_rust.py` → "Built".
- [ ] Step 3: run `python -m pytest tests/test_csg.py -q` → all PASS, none skipped.

### Task 14: Solid Tools on buildings and models

**Files:**
- Create: `postterra_sketchmapper/solid_ops.py`
- Test: `tests/test_solid_ops.py`

**Interfaces:**
- `mesh_of_building(b) -> mesh tuple` (`_solid_of(b).triangles()`, tag 0), `mesh_of_model(m) -> mesh tuple` (world
  coordinates, tag = part index, UV from parts or None).
- `solid_from_mesh(V, F) -> Solid` — `Solid._cleaned(V, [[tri] for tri in F], drop_degenerate=True)` then
  `.merged_coplanar()`; raises `FaceError("The result isn't closed.")` when `not is_closed()`.
- `solid_op(prj, op: str, first: tuple[str, int], second: tuple[str, int]) -> dict` — op in `"union" | "subtract"
  | "intersect" | "trim" | "split"`; items `("b"|"m"|"g", id)` (group: its members joined first; a component copy
  made unique first); returns `{"buildings": [ids], "models": [ids], "message": str}`; one undo step; the result
  keeps the first's id, name, tag, paint (Calls §6); `ValueError` with the user's sentence for: open model, locked,
  no overlap (nothing changes), empty result.
- `outer_shell(prj, items: list[tuple[str, int]]) -> dict` — union of all, inside faces gone.
- Stickers kept when their centre is within 0.05 m of the result's surface; owned dimensions kept likewise.

- [ ] Step 1: tests `test_union_of_two_blocks_is_one_editable_building` (result has a solid, `is_closed`, faces
  merged: a 2×1×1 box from two unit cubes has 6 faces), `test_subtract_cuts_a_notch` (volume), `test_trim_keeps_the_cutter`,
  `test_split_gives_three_pieces`, `test_intersect`, `test_outer_shell_of_three`, `test_subtract_without_overlap_changes_nothing`
  (ValueError "They don't overlap", undo stack unchanged), `test_open_model_is_refused`,
  `test_building_and_model_make_a_model_with_colours`, `test_result_keeps_the_first_ones_name_tag_paint`,
  `test_component_copy_is_made_unique_first`, `test_locked_items_are_left_alone`, `test_solid_op_is_one_undo_step`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 15: Check solid and Fix

**Files:**
- Modify: `postterra_sketchmapper/solid_ops.py`
- Test: `tests/test_solid_ops.py`

**Interfaces:**
- `check_mesh(V, F) -> dict` — `{"open_edges": (k,2) vertex pairs, "many_edges": (k,2), "flipped": int,
  "tiny": int, "closed": bool}` (after welding at 1e-6; tiny = area < 1e-10 m²; flipped = faces whose winding
  disagrees with the majority of their connected piece).
- `fix_mesh(V, F) -> (V, F, dict)` — weld (`compact.weld`), drop tiny and duplicate faces, make winding consistent
  per piece (BFS over shared edges), turn each closed piece outward (signed volume > 0), fill each boundary loop
  with a fan from its centroid; the dict says what was done and what is left (`check_mesh` again).
- `check_item(prj, kind, iid) -> dict`, `fix_model(prj, mid) -> dict` (one undo step; buildings are always closed:
  "This building is a closed solid").

- [ ] Step 1: tests `test_cube_is_closed`, `test_cube_with_a_missing_face_has_four_open_edges`,
  `test_fix_fills_the_hole_and_closes_it`, `test_fix_turns_a_flipped_face`, `test_fix_drops_tiny_and_duplicates`,
  `test_two_cubes_sharing_an_edge_report_many_edges`, `test_fix_model_is_one_undo_step`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 16: Solid Tools and Check solid in the window

**Files:**
- Modify: `ui/extension_tools.py` (Tools > *Solid Tools* submenu: Union, Subtract, Intersect, Trim, Split;
  *Outer Shell* action; modes `"solid_subtract"`, `"solid_trim"` and click modes for the others when nothing is
  selected; Extensions > *Check solid* and *Fix solid*; red edges actor `"solid_problems"` until the selection
  changes)
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- `run_solid_op(op, first=None, second=None)` — with a valid selection (2 items; Outer Shell ≥ 2) runs at once for
  union / intersect / split / outer shell; subtract / trim always ask for two clicks ("Click the cutter",
  "Click what it cuts"). More than ~5 000 triangles in the inputs → runs on a helper thread (the app's existing
  busy-job helper used by other long tools — find it in gui.py, e.g. how Auto 3D model runs) with "Working…".
- Messages from `solid_op` / `ValueError` go to the status bar and command log.

- [ ] Step 1: window tests `test_union_of_selection_from_the_menu`, `test_subtract_by_two_clicks` (drive via
  `run_solid_op("subtract", ("b", a), ("b", c))`), `test_check_solid_shows_problem_edges_then_fix_clears_them`.
- [ ] Step 2–4: FAIL → implement → PASS.

## Part F — Round Corner

### Task 17: Round Corner geometry

**Files:**
- Modify: `postterra_sketchmapper/solid_ops.py`
- Test: `tests/test_round_corner.py`

**Interfaces:**
- `rounded_footprint(poly, r, style: str = "round") -> Polygon` — convex corners: `buffer(-r, join_style="round"
  | "bevel").buffer(r, join_style=same)`; concave corners: `buffer(r).buffer(-r)` the same way; both applied.
- `round_building(prj, bid, r: float, style: str = "round", which: str = "corners") -> Building` — `which` in
  `"corners" | "roof" | "both"`; block + corners → new footprint, stays a block; otherwise through
  `csg("subtract")`: corner cutters (at each vertical edge whose two faces turn by > 30°: a prism of the square
  r×r corner minus the quarter disc / triangle, full height) and the roof-edge cutter (sweep along the roof edge
  ring of the profile "square r×r minus quarter disc / triangle", built with `sketchup_shapes.sweep_ring`);
  ValueError when r ≥ half the shortest wall; one undo step; locked refused.

- [ ] Step 1: tests `test_rounded_rectangle_area` (10×6, r=1 → 60 − (4 − π)), `test_cut_off_rectangle_area`
  (→ 60 − 2), `test_rounded_block_stays_a_block`, `test_round_roof_edge_volume` (10×6×3 box, r=0.5 → 180 −
  (1 − π/4)·0.25·32 within 1 %), `test_round_corners_of_a_shaped_building` (L-shaped solid: closed, volume less),
  `test_radius_too_big_is_refused`, `test_locked_items_are_left_alone`, `test_round_is_one_undo_step`.
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 18: Round Corner tool

**Files:**
- Modify: `ui/extension_tools.py` (Extensions > *Round Corner*; command `ROUND`)
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- With buildings selected: prompt "Type the radius · Tab: Round / Cut off · Corners / Roof edge / Both";
  `round_selected(r)`; Tab cycles style then which (status shows the current choice).

- [ ] Step 1: window test `test_round_corner_on_the_selection_by_typed_radius`.
- [ ] Step 2–4: FAIL → implement → PASS.

## Part G — menus, commands, README, check

### Task 19: Tools menu order, Extensions menu, commands, Find a tool

**Files:**
- Modify: `ui/extension_tools.py` (`arrange_tools_menu()` called at the end of `MainWindow.__init__` through one
  anchored line in gui.py after every `_init_*`; Extensions menu filled), `postterra_sketchmapper/cad.py`
  (`_cmd` entries: `lasso`, `tag`, `dimension` (`dim`), `pipe`, `copypath` (`cpath`), `curtain` (`cw`), `lattice`,
  `union`, `subtract`, `intersect`, `trim`, `split`, `shell`, `checksolid` (`cs`), `fixsolid`, `round`,
  `stretch`, `purge`, `nopaint`), and `_cmd_<name>` methods on the mixin
- Test: `tests/test_extension_tools.py`

**Interfaces:**
- Tools order (spec §7): Select, Lasso, Eraser, Paint, Tag | Move, Rotate, Scale, Flip Along ▸ | Push/Pull,
  Follow Me ▸, Offset | Outer Shell, Solid Tools ▸ | Measure, Protractor | Dimension, Text, 3D Text… | Section |
  Rectangle, Rotated Rectangle, Polygon, Circle, Curve, Line, Cut | Sandbox ▸ | Place sticker, Move sticker | the
  rest as they were (Auto 3D model… to List the commands). Items moved by `removeAction` + `insertAction`, never
  re-created.
- Extensions groups: Check solid, Fix solid | Pipe Along Path, Copy Along Path, Curtain wall, Lattice, Round
  Corner, Stretch to area | Purge unused, Remove all paint, Show only this material, Select same material, Select
  same tag | Stairs and doors (Designs…), Mirror, Rotated Rectangle, Unhide All, Units (Model Info), North angle
  (Location on Earth…).

- [ ] Step 1: tests `test_tools_menu_follows_sketchups_order` (the first 20 non-separator texts in order),
  `test_no_tool_lost_when_reordering` (set of action ids before == after), `test_extensions_menu_has_our_names`
  (no forbidden third-party names from a list), `test_find_a_tool_finds_the_new_tools` (`toolfinder.collect` +
  `rank` for "pipe", "curtain", "subtract", "dimension", "lasso" → first result is ours),
  `test_new_commands_resolve` (`cad.resolve_command` for each new name and alias).
- [ ] Step 2–4: FAIL → implement → PASS.

### Task 20: README, real-window check, full tests

**Files:**
- Modify: `README.md` (tool list: one line per new tool, where it is, keys)
- Create (scratchpad, not the repo): `<scratch>/check_ext_tools.py` — starts the app on a hidden desktop, makes two
  blocks, runs each new tool through its methods with QEventLoop waits, saves a screenshot per tool and a JSON of
  results.

- [ ] Step 1: update README.
- [ ] Step 2: run the hidden-desktop check; look at every screenshot; fix what's wrong (back to the owning task).
- [ ] Step 3: check no other `python -m pytest tests` is running, then run the full suite in the background
  (`python -m pytest tests -q -x --timeout=...` as the project usually runs it); all pass.
- [ ] Step 4: leave a hand-over note in the side-session notes folder.
