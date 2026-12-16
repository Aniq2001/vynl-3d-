"""Regression suite for SketchUp-style Single-Face Paint Bucket (per-face building textures).

Covers:
1. Plain Paint Bucket click on one wall paints ONLY that 1 face (other 3 walls + roof keep previous material),
   verified both in `project.face_textures` and in actual emitted `SceneObject` triangles from `model_objects()`.
2. Two different walls of the same building painted with two different textures remain distinct while other faces stay plain.
3. Split/shaped wall (`b.solid is not None`, e.g. split by Line tool) paints ONLY the clicked split sub-face.
4. Gabled / hipped roof piece (`b.roof is not None`, `part == 1`) paints ONLY one roof slope, leaving the opposite slope plain.
5. Sample Paint (Eyedropper / Alt+click) samples the per-face material on the painted wall and plain wall colour on unpainted walls.
6. Modifier keys: Ctrl+Shift+click paints all matching faces on the building; Shift+click paints matching faces across the
   whole model (keeping differently painted faces); Ctrl+click paints connected buildings.
7. Full lifecycle: Undo / Redo, `.ptsm` zip Save / Load round-trip, Duplicate (`copy_items`), Clipboard Copy / Paste,
   Delete, and bulk `set_surface_texture` / `clear_surface_texture` override & clear.
8. OBJ / GLB export emits separate textured surface groups for the painted face vs unpainted faces.
9. 4-Pin Texture Positioner edits and restores `face_textures` in place without mutating `building_textures`.
10. Exact 1-to-1 `face_ids` alignment between `BuildingMesh` (plain prism with courtyard hole) and `Solid.from_prism`.
"""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import export as exp
from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import FLOOR, ROOF, WALL, extrude_buildings
from postterra_sketchmapper.project import KNOWN_KEYS, Project
from postterra_sketchmapper.solid import Solid
from postterra_sketchmapper.texturing import preset_texture
from postterra_sketchmapper.ui.clipboard_tools import duplicate_items, paste_snapshot, snapshot_selection


def _make_window(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    qapp.processEvents()
    return win


def _hit_for_face(prj: Project, bid: int, point, normal, *, roof_part: bool = False) -> dict:
    """Build a synthetic `_model_hit`-style dict matching what VTK picking returns on a building face."""
    face_ref = prj.face_ref_at(bid, point, normal, roof_part=roof_part)
    assert face_ref is not None, f"Could not resolve face at {point} normal={normal}"
    part, fidx = face_ref
    return {
        "bid": int(bid),
        "mid": None,
        "pos": np.asarray(point, dtype=float),
        "normal": np.asarray(normal, dtype=float),
        "obj": None,
        "cell": None,
        "part": None,
        "roof": bool(part == 1),
        "face": int(fidx),
    }


def _paint_face(win, bid: int, point, normal, *, roof_part: bool = False, ctrl: bool = False, shift: bool = False):
    """Drive `MainWindow._paint_click` directly with a mocked `_model_hit` and modifier state."""
    hit = _hit_for_face(win.project, bid, point, normal, roof_part=roof_part)
    iren = win.plotter.iren.interactor
    with (
        mock.patch.object(win, "_model_hit", return_value=hit),
        mock.patch.object(win, "_alt_held", return_value=False),
        mock.patch.object(iren, "GetControlKey", return_value=1 if ctrl else 0),
        mock.patch.object(iren, "GetShiftKey", return_value=1 if shift else 0),
    ):
        return win._paint_click(100, 100)


def _wall_objs_for(prj: Project, bid: int) -> list:
    """All emitted wall SceneObjects containing triangles belonging to *bid*."""
    out = []
    for obj in prj.model_objects():
        if obj.building_ids is not None and (obj.building_ids == bid).any() and obj.name.startswith("walls"):
            out.append(obj)
    return out


# ===========================================================================
# 1. Exact face_ids alignment with Solid.from_prism (including holes)
# ===========================================================================
def test_prism_face_ids_match_solid_from_prism_with_courtyard():
    outer = [(0, 0), (10, 0), (10, 8), (0, 8)]
    hole = [(3, 2), (7, 2), (7, 6), (3, 6)]
    poly = Polygon(outer, [hole])
    prj = Project()
    prj.new_scene()
    b = prj.add_building(poly, 4.0, base_z=0.0)
    bm = extrude_buildings([b])
    assert bm.face_ids is not None and bm.face_ids.dtype == np.int32
    assert len(bm.face_ids) == len(bm.faces)

    solid = Solid.from_prism(b.polygon, b.base_z, b.roof_z)
    # Every wall/roof/floor triangle centroid in BuildingMesh must resolve to the EXACT same face_id in Solid.from_prism
    centroids = bm.vertices[bm.faces].mean(axis=1)
    v0, v1, v2 = bm.vertices[bm.faces[:, 0]], bm.vertices[bm.faces[:, 1]], bm.vertices[bm.faces[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    for c, n, fid, k in zip(centroids, normals, bm.face_ids, bm.kinds):
        resolved = solid.face_at(c, n, tol=0.05)
        assert resolved == int(fid), f"Mismatch at {c} kind={k}: bm={fid} vs solid={resolved}"


# ===========================================================================
# 2. Single-face Paint Bucket on a 4-wall prism & multiple distinct walls
# ===========================================================================
def test_plain_paint_click_paints_only_clicked_wall(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win._after_model_change()

    south_pt, south_n = (5.0, 0.0, 2.0), (0.0, -1.0, 0.0)
    east_pt, east_n = (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)
    north_pt, north_n = (5.0, 8.0, 2.0), (0.0, 1.0, 0.0)
    west_pt, west_n = (0.0, 4.0, 2.0), (-1.0, 0.0, 0.0)
    roof_pt, roof_n = (5.0, 4.0, 4.0), (0.0, 0.0, 1.0)

    win.t_source.setCurrentText("Brick")
    win.set_mode("paint")
    assert _paint_face(win, b.id, south_pt, south_n) is True

    # Only South wall is painted; building_textures untouched; other 3 walls & roof remain None
    assert b.id not in prj.building_textures
    assert len(prj.face_textures[b.id]) == 1
    south_ref = prj.face_ref_at(b.id, south_pt, south_n)
    assert prj.face_texture_at(b.id, south_pt, south_n).name == "Brick"
    assert prj.face_texture_at(b.id, east_pt, east_n) is None
    assert prj.face_texture_at(b.id, north_pt, north_n) is None
    assert prj.face_texture_at(b.id, west_pt, west_n) is None
    assert prj.face_texture_at(b.id, roof_pt, roof_n) is None

    # Verify emitted SceneObjects from model_objects()
    wall_objs = _wall_objs_for(prj, b.id)
    textured = [o for o in wall_objs if o.image is not None]
    plain = [o for o in wall_objs if o.image is None]
    assert len(textured) == 1 and len(plain) == 1
    # 4 rectangular walls = 8 triangles total: 2 on the painted South wall, 6 on the remaining 3 walls
    assert len(textured[0].faces) == 2
    assert set(textured[0].face_ids.tolist()) == {south_ref[1]}
    assert len(plain[0].faces) == 6
    assert south_ref[1] not in set(plain[0].face_ids.tolist())

    # Paint East wall with a DIFFERENT material ("Facade windows") -> both stay distinct!
    win.t_source.setCurrentText("Facade windows")
    assert _paint_face(win, b.id, east_pt, east_n) is True
    east_ref = prj.face_ref_at(b.id, east_pt, east_n)
    assert east_ref != south_ref
    assert prj.face_texture_at(b.id, south_pt, south_n).name == "Brick"
    assert prj.face_texture_at(b.id, east_pt, east_n).name == "Facade windows"
    assert prj.face_texture_at(b.id, north_pt, north_n) is None
    assert prj.face_texture_at(b.id, west_pt, west_n) is None
    assert prj.face_texture_at(b.id, roof_pt, roof_n) is None

    wall_objs2 = _wall_objs_for(prj, b.id)
    tex_objs2 = [o for o in wall_objs2 if o.image is not None]
    plain_objs2 = [o for o in wall_objs2 if o.image is None]
    assert len(tex_objs2) == 2 and len(plain_objs2) == 1
    assert sorted(o.name for o in tex_objs2) == ["walls_Brick", "walls_Facade windows"]
    assert all(len(o.faces) == 2 for o in tex_objs2)
    assert len(plain_objs2[0].faces) == 4  # West + North walls remain unpainted


# ===========================================================================
# 3. Split / shaped wall (b.solid is not None)
# ===========================================================================
def test_paint_single_subface_of_split_shaped_wall(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    # Split the South wall (y=0) vertically down the middle at x=5 with Line tool
    prj.split_face(b.id, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0), (5.0, 0.0, 0.0), (5.0, 0.0, 4.0))
    win._after_model_change()
    assert prj.building(b.id).solid is not None

    left_pt, right_pt, south_n = (2.5, 0.0, 2.0), (7.5, 0.0, 2.0), (0.0, -1.0, 0.0)
    left_ref = prj.face_ref_at(b.id, left_pt, south_n)
    right_ref = prj.face_ref_at(b.id, right_pt, south_n)
    assert left_ref is not None and right_ref is not None and left_ref != right_ref

    win.t_source.setCurrentText("Brick")
    win.set_mode("paint")
    assert _paint_face(win, b.id, left_pt, south_n) is True

    assert prj.face_texture_at(b.id, left_pt, south_n).name == "Brick"
    assert prj.face_texture_at(b.id, right_pt, south_n) is None
    assert prj.face_texture_at(b.id, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)) is None

    wall_objs = _wall_objs_for(prj, b.id)
    tex = [o for o in wall_objs if o.image is not None]
    plain = [o for o in wall_objs if o.image is None]
    assert len(tex) == 1 and set(tex[0].face_ids.tolist()) == {left_ref[1]}
    assert right_ref[1] in set(plain[0].face_ids.tolist())


# ===========================================================================
# 4. Single sloped face of a gabled roof piece (b.roof is not None, part == 1)
# ===========================================================================
def test_paint_single_slope_of_gabled_roof(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    prj.set_roof(b.id, roofs.RoofSpec(kind="gable", rise=2.5))
    win._after_model_change()

    bld = prj.building(b.id)
    assert bld.roof is not None
    rs = bld.roof.solid
    rk = bld.roof.kinds()
    rn = rs.normals()
    # Find the two opposing sloped top faces of the gable roof (nz > 0.2 and ROOF kind)
    slopes = [int(i) for i in range(len(rs.faces)) if rk[i] == ROOF and rn[i, 2] > 0.2]
    assert len(slopes) >= 2, f"Expected >=2 gable slopes, found {slopes}"
    f_a, f_b = slopes[0], slopes[1]
    pt_a = rs.vertices[rs.faces[f_a][0]].mean(axis=0)
    pt_b = rs.vertices[rs.faces[f_b][0]].mean(axis=0)

    win.t_source.setCurrentText("Roof tiles")
    win.set_mode("paint")
    assert _paint_face(win, b.id, pt_a, rn[f_a], roof_part=True) is True

    assert prj.face_texture_at(b.id, pt_a, rn[f_a], roof_part=True).name == "Roof tiles"
    assert prj.face_texture_at(b.id, pt_b, rn[f_b], roof_part=True) is None
    assert b.id not in prj.building_textures

    # Check emitted roof SceneObjects: painted slope is textured, opposite slope is plain
    roof_objs = [o for o in prj.model_objects() if o.building_ids is not None and o.name.startswith("roof")]
    tex_roof = [o for o in roof_objs if o.image is not None]
    plain_roof = [o for o in roof_objs if o.image is None]
    assert len(tex_roof) == 1 and set(tex_roof[0].face_ids.tolist()) == {f_a}
    assert all(tex_roof[0].roof_part)
    assert any(f_b in set(o.face_ids.tolist()) for o in plain_roof)


# ===========================================================================
# 5. Sample Paint (Eyedropper / Alt+click) per-face
# ===========================================================================
def test_eyedropper_samples_painted_face_and_plain_face_separately(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win._after_model_change()

    south_pt, south_n = (5.0, 0.0, 2.0), (0.0, -1.0, 0.0)
    east_pt, east_n = (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)

    win.t_source.setCurrentText("Brick")
    win.set_mode("paint")
    assert _paint_face(win, b.id, south_pt, south_n) is True

    # Switch bucket to Concrete, then sample the Brick-painted South wall -> becomes Brick
    win.t_source.setCurrentText("Concrete")
    south_hit = _hit_for_face(prj, b.id, south_pt, south_n)
    with mock.patch.object(win, "_model_hit", return_value=south_hit):
        assert win.sample_at(100, 100) is True
    assert win.t_source.currentText() == "Brick"

    # Sample the unpainted East wall -> samples plain wall colour (NOT Brick!)
    east_hit = _hit_for_face(prj, b.id, east_pt, east_n)
    with mock.patch.object(win, "_model_hit", return_value=east_hit):
        assert win.sample_at(100, 100) is True
    assert win.t_source.currentText() != "Brick"
    assert "Colour" in win.t_source.currentText() or win._copied_texture.kind == "color"


# ===========================================================================
# 6. Modifier keys: Ctrl+Shift, Shift, Ctrl with per-face overrides
# ===========================================================================
def test_paint_modifier_keys_ctrl_shift_and_shift_and_ctrl(qapp):
    win = _make_window(qapp)
    prj = win.project
    a = prj.add_building(box(0, 0, 6, 4), 3.0, base_z=0.0)
    b = prj.add_building(box(6, 0, 12, 4), 3.0, base_z=0.0)  # touching a (connected)
    c = prj.add_building(box(30, 0, 36, 4), 3.0, base_z=0.0)  # disconnected
    win._after_model_change()
    win.set_mode("paint")

    def eff_wall(bid, pt, n):
        t = prj.face_texture_at(bid, pt, n) or prj.building_textures.get(bid, {}).get("walls")
        return None if t is None else t.name

    # 1. Plain click on building a's north wall with Brick -> ONLY north wall of a gets Brick
    win.t_source.setCurrentText("Brick")
    assert _paint_face(win, a.id, (3.0, 4.0, 1.5), (0.0, 1.0, 0.0)) is True
    assert eff_wall(a.id, (3.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Brick"
    assert eff_wall(a.id, (3.0, 0.0, 1.5), (0.0, -1.0, 0.0)) is None

    # 2. Shift+click on building b's plain north wall with Concrete -> every plain wall in the model becomes Concrete,
    #    while a's Brick north wall keeps Brick!
    win.t_source.setCurrentText("Concrete")
    assert _paint_face(win, b.id, (9.0, 4.0, 1.5), (0.0, 1.0, 0.0), shift=True) is True
    assert eff_wall(a.id, (3.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Brick"
    assert eff_wall(a.id, (3.0, 0.0, 1.5), (0.0, -1.0, 0.0)) == "Concrete"
    assert eff_wall(b.id, (9.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Concrete"
    assert eff_wall(c.id, (33.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Concrete"

    # 3. Ctrl+click on building b's Concrete wall with Facade windows -> connected buildings (a's Concrete walls +
    #    b's walls) become Facade windows, while disconnected c stays Concrete and a's Brick wall stays Brick!
    win.t_source.setCurrentText("Facade windows")
    assert _paint_face(win, b.id, (9.0, 4.0, 1.5), (0.0, 1.0, 0.0), ctrl=True) is True
    assert eff_wall(a.id, (3.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Brick"
    assert eff_wall(a.id, (3.0, 0.0, 1.5), (0.0, -1.0, 0.0)) == "Facade windows"
    assert eff_wall(b.id, (9.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Facade windows"
    assert eff_wall(c.id, (33.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Concrete"

    # 4. Ctrl+Shift+click on building c's Concrete wall with Glass curtain wall -> paints ALL 4 matching walls of
    #    building c without affecting a or b!
    win.t_source.setCurrentText("Glass curtain wall")
    assert _paint_face(win, c.id, (33.0, 4.0, 1.5), (0.0, 1.0, 0.0), ctrl=True, shift=True) is True
    assert eff_wall(c.id, (33.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Glass curtain wall"
    assert eff_wall(c.id, (33.0, 0.0, 1.5), (0.0, -1.0, 0.0)) == "Glass curtain wall"
    assert eff_wall(b.id, (9.0, 4.0, 1.5), (0.0, 1.0, 0.0)) == "Facade windows"


# ===========================================================================
# 7. Lifecycle: Undo/Redo, Save/Load (.ptsm), Duplicate, Copy/Paste, Bulk Override
# ===========================================================================
def test_face_textures_full_lifecycle(tmp_path):
    assert "face_textures" in KNOWN_KEYS
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)

    brick_img = preset_texture("Brick")[0]
    concrete_img = preset_texture("Concrete")[0]
    south_ref = prj.face_ref_at(b.id, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    east_ref = prj.face_ref_at(b.id, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0))
    assert south_ref is not None and east_ref is not None

    # Set + Undo + Redo
    prj.set_face_texture(b.id, south_ref, brick_img, 2.0, 2.0, "Brick")
    assert prj.face_texture_at(b.id, face_ref=south_ref).name == "Brick"
    assert prj.undo() is True
    assert prj.face_texture_at(b.id, face_ref=south_ref) is None
    assert prj.redo() is True
    assert prj.face_texture_at(b.id, face_ref=south_ref).name == "Brick"

    # Save / Open .ptsm zip round-trip
    ptsm = tmp_path / "single_face.ptsm"
    prj.save(ptsm)
    loaded = Project.open(ptsm)
    assert "face_textures" not in loaded.extra_doc
    assert loaded.face_texture_at(b.id, face_ref=south_ref) is not None
    assert loaded.face_texture_at(b.id, face_ref=south_ref).name == "Brick"
    assert loaded.face_texture_at(b.id, face_ref=east_ref) is None
    assert np.array_equal(
        np.asarray(loaded.face_texture_at(b.id, face_ref=south_ref).image)[..., :3],
        np.asarray(brick_img)[..., :3],
    )

    # Duplicate via project.copy_items
    new_b, _ = prj.copy_items([b.id], [], 15.0, 0.0)
    assert len(new_b) == 1
    assert prj.face_texture_at(new_b[0], face_ref=south_ref).name == "Brick"
    assert prj.face_texture_at(new_b[0], face_ref=east_ref) is None

    # Clipboard Copy / Paste (snapshot_selection / paste_snapshot / duplicate_items)
    snap = snapshot_selection(prj, [b.id], [])
    pasted_b, _ = paste_snapshot(prj, snap, offset=(0.0, 15.0, 0.0))
    assert len(pasted_b) == 1
    assert prj.face_texture_at(pasted_b[0], face_ref=south_ref).name == "Brick"
    dup_b, _ = duplicate_items(prj, [b.id], [])
    assert len(dup_b) == 1
    assert prj.face_texture_at(dup_b[0], face_ref=south_ref).name == "Brick"

    # Delete building cleans up face_textures
    prj.remove_items([dup_b[0]], [])
    assert dup_b[0] not in prj.face_textures

    # Bulk set_surface_texture overrides wall per-face textures on target building, leaving other buildings alone
    prj.set_surface_texture("walls", concrete_img, 2.0, 2.0, "Concrete", building_ids=[b.id])
    assert b.id not in prj.face_textures
    assert prj.building_textures[b.id]["walls"].name == "Concrete"
    assert prj.face_texture_at(new_b[0], face_ref=south_ref).name == "Brick"

    # Bulk clear_surface_texture clears per-face textures of matching kind
    prj.clear_surface_texture("walls", building_ids=[new_b[0]])
    assert new_b[0] not in prj.face_textures


# ===========================================================================
# 8. OBJ & GLB Export emit separate textured surface groups
# ===========================================================================
def test_obj_and_glb_export_separate_painted_face_from_unpainted_faces(tmp_path):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    brick_img = preset_texture("Brick")[0]
    south_ref = prj.face_ref_at(b.id, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    prj.set_face_texture(b.id, south_ref, brick_img, 2.0, 2.0, "Brick")

    objs = prj.model_objects()
    wall_objs = [o for o in objs if o.name.startswith("walls")]
    assert len(wall_objs) == 2
    assert sum(1 for o in wall_objs if o.image is not None and o.uv is not None) == 1
    assert sum(1 for o in wall_objs if o.image is None) == 1

    obj_path = tmp_path / "one_wall.obj"
    exp.export_obj(objs, obj_path)
    mtl_text = (tmp_path / "one_wall.mtl").read_text(encoding="utf-8")
    assert "map_Kd " in mtl_text
    assert mtl_text.count("map_Kd ") == 1  # only the 1 painted wall has a texture map

    glb_path = tmp_path / "one_wall.glb"
    exp.export_glb(objs, glb_path)
    assert glb_path.is_file() and glb_path.stat().st_size > 100


# ===========================================================================
# 9. 4-Pin Texture Positioner edits per-face texture without touching building_textures
# ===========================================================================
def test_texture_positioner_respects_per_face_texture(qapp):
    win = _make_window(qapp)
    prj = win.project
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win._after_model_change()

    south_pt, south_n = (5.0, 0.0, 2.0), (0.0, -1.0, 0.0)
    east_pt, east_n = (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)
    brick_img = preset_texture("Brick")[0]
    south_ref = prj.face_ref_at(b.id, south_pt, south_n)
    orig_tex = prj.set_face_texture(b.id, south_ref, brick_img, 2.0, 2.0, "Brick")

    hit = _hit_for_face(prj, b.id, south_pt, south_n)
    assert win.begin_texture_position(hit) is True
    assert win._texpos_state["face_ref"] == south_ref

    p0 = win._texpos_state["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 0.5, p0[1] + 0.25)) is True
    assert b.id not in prj.building_textures
    assert prj.face_texture_at(b.id, face_ref=south_ref) is not orig_tex
    assert prj.face_texture_at(b.id, east_pt, east_n) is None

    # Cancel restores the exact original per-face texture
    assert win.cancel_texture_position() is True
    assert prj.face_texture_at(b.id, face_ref=south_ref) is orig_tex
    assert b.id not in prj.building_textures
