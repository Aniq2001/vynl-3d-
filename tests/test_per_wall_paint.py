"""Comprehensive tests for SketchUp-style single-face / per-wall Paint Bucket.

Covers:
1. 4 walls of the same plain building painted with 4 distinct materials via 1-click Paint Bucket
2. Shaped Solid buildings (Line-split walls, Push/Pull texture carry-over, pitched roof slopes)
3. Alt+click Sample Paint (`sample_at`) per wall face
4. Ctrl+click (connected), Shift+click (all matching in model), Ctrl+Shift+click (this building)
5. Undo / Redo step-by-step restoration
6. `.ptsm` Save / Load round-trip (including ComponentDef per-face textures & legacy backwards compat)
7. Copy / Duplicate / Clipboard snapshot / Component sync / Delete cleanup
8. 3D export (`.obj` + `.glb`) writing all distinct per-wall materials
9. Texture -> Position (4 Pins) on a per-face painted wall
10. Ecosystem integration (`compact`, `quick_ops`, `steps`, `scene_outline`, `wallcut.slice_building`,
    and whole-surface `set_surface_texture` clearing stale per-face overrides)
"""
from __future__ import annotations

import json
import zipfile
from unittest import mock

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import compact, export, quick_ops, steps, wallcut
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.texturing import PRESETS, preset_texture
from postterra_sketchmapper.ui import clipboard_tools


def _solid_img(rgb: tuple[int, int, int], size: int = 32) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :] = rgb
    return img


def _checkered_img(w: int = 64, h: int = 64) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[: h // 2, : w // 2] = (220, 40, 40)
    img[: h // 2, w // 2 :] = (40, 200, 60)
    img[h // 2 :, : w // 2] = (40, 80, 220)
    img[h // 2 :, w // 2 :] = (235, 205, 40)
    return img


def _make_window(qapp):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    qapp.processEvents()
    return win


def _box_wall_hits(bid: int, x0=0.0, y0=0.0, x1=10.0, y1=8.0, z=2.0):
    """Return synthetic `_model_hit` dicts for the 4 vertical walls (South, East, North, West) and roof."""
    mx, my = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    return {
        "south": {"bid": bid, "mid": None, "pos": np.array([mx, y0, z]), "normal": np.array([0.0, -1.0, 0.0]), "roof": False},
        "east": {"bid": bid, "mid": None, "pos": np.array([x1, my, z]), "normal": np.array([1.0, 0.0, 0.0]), "roof": False},
        "north": {"bid": bid, "mid": None, "pos": np.array([mx, y1, z]), "normal": np.array([0.0, 1.0, 0.0]), "roof": False},
        "west": {"bid": bid, "mid": None, "pos": np.array([x0, my, z]), "normal": np.array([-1.0, 0.0, 0.0]), "roof": False},
        "roof": {"bid": bid, "mid": None, "pos": np.array([mx, my, 4.0]), "normal": np.array([0.0, 0.0, 1.0]), "roof": False},
    }


def _paint_click_hit(win, hit, *, ctrl: bool = False, shift: bool = False) -> bool:
    """Invoke `win._paint_click` with a mocked `_model_hit` and modifier key state."""
    iren = win.plotter.iren.interactor
    with (
        mock.patch.object(win, "_model_hit", return_value=hit),
        mock.patch.object(iren, "GetAltKey", return_value=0),
        mock.patch.object(iren, "GetControlKey", return_value=1 if ctrl else 0),
        mock.patch.object(iren, "GetShiftKey", return_value=1 if shift else 0),
    ):
        return bool(win._paint_click(100, 100))


# ===========================================================================
# 1. Plain building: 4 walls painted with 4 distinct materials via 1-click
# ===========================================================================
def test_four_walls_four_distinct_materials_single_click(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win.render_model()

    hits = _box_wall_hits(b.id)
    materials = [
        ("south", "Brick"),
        ("east", "Concrete"),
        ("north", "Roof tiles"),
        ("west", "Facade windows"),
    ]
    for side, mat_name in materials:
        win.choose_material(mat_name)
        assert _paint_click_hit(win, hits[side])
        msg = win.statusBar().currentMessage()
        assert "wall face" in msg and mat_name in msg and "Ctrl+click" in msg

    # Each wall has its own distinct texture; roof remains unpainted default!
    for side, mat_name in materials:
        tex = prj.face_texture_at(b.id, hits[side]["pos"], hits[side]["normal"])
        assert tex is not None and tex.name == mat_name, (side, tex)

    assert prj.face_texture_at(b.id, hits["roof"]["pos"], hits["roof"]["normal"]) is None
    assert b.id not in prj.building_textures
    assert len(prj.building_face_textures[b.id]) == 4

    # Renderable SceneObjects must contain 4 distinct textured wall groups + 1 untextured roof
    objs = prj.scene_objects()
    wall_objs = [o for o in objs if o.name.startswith("walls")]
    roof_objs = [o for o in objs if o.name.startswith("roof")]
    assert len(wall_objs) == 4
    assert all(o.image is not None and o.uv is not None for o in wall_objs)
    assert all(getattr(o, "face_keys", None) is not None for o in wall_objs)
    assert len(roof_objs) == 1 and roof_objs[0].image is None


# ===========================================================================
# 2. Shaped Solid (Line split + Push/Pull) & pitched RoofPiece slopes
# ===========================================================================
def test_shaped_solid_split_wall_push_pull_and_pitched_roof_slopes():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    bid = b.id

    brick_img = preset_texture("Brick")[0]
    concrete_img = preset_texture("Concrete")[0]
    tile_img = preset_texture("Roof tiles")[0]
    metal_img = _solid_img((90, 130, 180))

    # Paint South wall with Brick and East wall with Concrete BEFORE solid promotion
    fk_south = prj.face_key_at(bid, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    fk_east = prj.face_key_at(bid, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0))
    assert fk_south and fk_east and fk_south != fk_east
    prj.set_face_texture(bid, fk_south, brick_img, 2.0, 2.0, "Brick")
    prj.set_face_texture(bid, fk_east, concrete_img, 2.0, 2.0, "Concrete")

    # Split the South wall vertically down the middle at x=5 -> promotes to Solid & migrates Brick to BOTH halves
    prj.split_face(bid, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0), (5.0, 0.0, 0.0), (5.0, 0.0, 4.0))
    assert prj.building(bid).solid is not None

    fk_left = prj.face_key_at(bid, (2.5, 0.0, 2.0), (0.0, -1.0, 0.0))
    fk_right = prj.face_key_at(bid, (7.5, 0.0, 2.0), (0.0, -1.0, 0.0))
    assert fk_left and fk_right and fk_left != fk_right
    assert prj.face_texture_at(bid, (2.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(bid, (7.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(bid, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)).name == "Concrete"

    # Paint the right half of the split South wall independently -> left stays Brick, right becomes Concrete
    prj.set_face_texture(bid, fk_right, concrete_img, 2.0, 2.0, "Concrete")
    assert prj.face_texture_at(bid, (2.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(bid, (7.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Concrete"

    # Push/Pull the East wall out by +2.0m -> pushed East face keeps Concrete!
    prj.push_pull_face(bid, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0), 2.0)
    east_after = prj.face_texture_at(bid, (12.0, 4.0, 2.0), (1.0, 0.0, 0.0))
    assert east_after is not None and east_after.name == "Concrete"

    # Add a pitched gable RoofPiece -> paint its two roof slopes with 2 different materials independently!
    prj.set_roof(bid, RoofSpec("gable", pitch=30.0))
    roof_fkeys = [fk for fk, kind in prj.building_face_keys(bid) if fk.startswith("roof_solid:") and kind == "roof"]
    assert len(roof_fkeys) >= 2, roof_fkeys

    prj.set_face_texture(bid, roof_fkeys[0], tile_img, 2.0, 2.0, "Roof tiles")
    prj.set_face_texture(bid, roof_fkeys[1], metal_img, 2.0, 2.0, "Metal blue")
    assert prj.face_texture_at(bid, face_key=roof_fkeys[0]).name == "Roof tiles"
    assert prj.face_texture_at(bid, face_key=roof_fkeys[1]).name == "Metal blue"

    objs = prj.scene_objects()
    roof_textured = [o for o in objs if o.name.startswith("roof") and o.image is not None]
    assert len(roof_textured) == 2


# ===========================================================================
# 3. Alt+click Sample Paint (`sample_at`) per wall face
# ===========================================================================
def test_sample_paint_alt_click_per_wall(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win.render_model()

    hits = _box_wall_hits(b.id)
    win.choose_material("Brick")
    assert _paint_click_hit(win, hits["south"])
    win.choose_material("Concrete")
    assert _paint_click_hit(win, hits["east"])

    # Sample Wall 1 (South = Brick)
    win.choose_material("Roof tiles")
    with mock.patch.object(win, "_model_hit", return_value=hits["south"]):
        assert win.sample_at(100, 100)
    assert win.t_source.currentText() == "Brick"

    # Sample Wall 2 (East = Concrete)
    with mock.patch.object(win, "_model_hit", return_value=hits["east"]):
        assert win.sample_at(100, 100)
    assert win.t_source.currentText() == "Concrete"

    # Sample Wall 3 (North = unpainted plain colour) -> NOT Brick or Concrete
    with mock.patch.object(win, "_model_hit", return_value=hits["north"]):
        assert win.sample_at(100, 100)
    assert win.t_source.currentText() not in ("Brick", "Concrete")


# ===========================================================================
# 4. Ctrl+click, Shift+click, Ctrl+Shift+click modifier bulk paint
# ===========================================================================
def test_paint_modifier_keys_ctrl_shift_ctrl_shift(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.new_scene()
    # Building A and Building B touch along x=10; Building C is detached at x=30..40
    a = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    b = prj.add_building(box(10, 0, 20, 8), 4.0, base_z=0.0)
    c = prj.add_building(box(30, 0, 40, 8), 4.0, base_z=0.0)
    win.render_model()

    hits_a = _box_wall_hits(a.id, 0, 0, 10, 8)
    hits_b = _box_wall_hits(b.id, 10, 0, 20, 8)
    hits_c = _box_wall_hits(c.id, 30, 0, 40, 8)

    # Single-click paint South wall of A and South wall of C with Brick
    win.choose_material("Brick")
    assert _paint_click_hit(win, hits_a["south"])
    assert _paint_click_hit(win, hits_c["south"])

    # Ctrl+click unpainted East wall of A with Concrete -> paints all matching unpainted walls of connected A & B,
    # leaving A's Brick south wall intact and detached C's unpainted walls untouched!
    win.choose_material("Concrete")
    assert _paint_click_hit(win, hits_a["east"], ctrl=True)
    assert prj.face_texture_at(a.id, hits_a["south"]["pos"], hits_a["south"]["normal"]).name == "Brick"
    assert prj.face_texture_at(a.id, hits_a["east"]["pos"], hits_a["east"]["normal"]).name == "Concrete"
    assert prj.face_texture_at(a.id, hits_a["north"]["pos"], hits_a["north"]["normal"]).name == "Concrete"
    assert prj.face_texture_at(a.id, hits_a["west"]["pos"], hits_a["west"]["normal"]).name == "Concrete"
    assert prj.face_texture_at(b.id, hits_b["east"]["pos"], hits_b["east"]["normal"]).name == "Concrete"
    assert prj.face_texture_at(c.id, hits_c["east"]["pos"], hits_c["east"]["normal"]) is None
    assert prj.face_texture_at(c.id, hits_c["south"]["pos"], hits_c["south"]["normal"]).name == "Brick"

    # Shift+click Brick on South wall of A with Roof tiles -> replaces Brick across WHOLE model (A south & C south)
    win.choose_material("Roof tiles")
    assert _paint_click_hit(win, hits_a["south"], shift=True)
    assert prj.face_texture_at(a.id, hits_a["south"]["pos"], hits_a["south"]["normal"]).name == "Roof tiles"
    assert prj.face_texture_at(c.id, hits_c["south"]["pos"], hits_c["south"]["normal"]).name == "Roof tiles"
    # Concrete walls stay Concrete
    assert prj.face_texture_at(a.id, hits_a["east"]["pos"], hits_a["east"]["normal"]).name == "Concrete"

    # Ctrl+Shift+click Concrete on East wall of A with Facade windows -> replaces Concrete ONLY on building A!
    win.choose_material("Facade windows")
    assert _paint_click_hit(win, hits_a["east"], ctrl=True, shift=True)
    assert prj.face_texture_at(a.id, hits_a["east"]["pos"], hits_a["east"]["normal"]).name == "Facade windows"
    assert prj.face_texture_at(a.id, hits_a["north"]["pos"], hits_a["north"]["normal"]).name == "Facade windows"
    assert prj.face_texture_at(a.id, hits_a["south"]["pos"], hits_a["south"]["normal"]).name == "Roof tiles"
    # Connected B keeps Concrete!
    assert prj.face_texture_at(b.id, hits_b["east"]["pos"], hits_b["east"]["normal"]).name == "Concrete"

    # 1-step Undo restores building A's walls back to Concrete
    assert prj.undo()
    assert prj.face_texture_at(a.id, hits_a["east"]["pos"], hits_a["east"]["normal"]).name == "Concrete"


# ===========================================================================
# 5. Undo / Redo step-by-step per wall
# ===========================================================================
def test_undo_redo_per_wall_paint():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    hits = _box_wall_hits(b.id)
    fk_s = prj.face_key_at(b.id, hits["south"]["pos"], hits["south"]["normal"])
    fk_e = prj.face_key_at(b.id, hits["east"]["pos"], hits["east"]["normal"])
    fk_n = prj.face_key_at(b.id, hits["north"]["pos"], hits["north"]["normal"])

    prj.set_face_texture(b.id, fk_s, _solid_img((200, 50, 50)), 2.0, 2.0, "Mat1")
    prj.set_face_texture(b.id, fk_e, _solid_img((50, 200, 50)), 2.0, 2.0, "Mat2")
    prj.set_face_texture(b.id, fk_n, _solid_img((50, 50, 200)), 2.0, 2.0, "Mat3")

    assert prj.undo()
    assert prj.face_texture_at(b.id, face_key=fk_n) is None
    assert prj.face_texture_at(b.id, face_key=fk_e).name == "Mat2"

    assert prj.undo()
    assert prj.face_texture_at(b.id, face_key=fk_e) is None
    assert prj.face_texture_at(b.id, face_key=fk_s).name == "Mat1"

    assert prj.undo()
    assert prj.face_texture_at(b.id, face_key=fk_s) is None
    assert b.id not in prj.building_face_textures

    assert prj.redo() and prj.face_texture_at(b.id, face_key=fk_s).name == "Mat1"
    assert prj.redo() and prj.face_texture_at(b.id, face_key=fk_e).name == "Mat2"
    assert prj.redo() and prj.face_texture_at(b.id, face_key=fk_n).name == "Mat3"


# ===========================================================================
# 6. `.ptsm` Save / Load round-trip & legacy backwards compatibility
# ===========================================================================
def test_save_load_ptsm_roundtrip_and_legacy_compat(tmp_path):
    prj = Project()
    prj.new_scene()
    b1 = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    b2 = prj.add_building(box(15, 0, 25, 8), 4.0, base_z=0.0)
    prj.set_roof(b2.id, RoofSpec("gable", pitch=25.0))

    hits1 = _box_wall_hits(b1.id, 0, 0, 10, 8)
    fk1_s = prj.face_key_at(b1.id, hits1["south"]["pos"], hits1["south"]["normal"])
    fk1_e = prj.face_key_at(b1.id, hits1["east"]["pos"], hits1["east"]["normal"])
    img_a = _solid_img((180, 60, 40))
    img_b = _solid_img((60, 110, 180))
    prj.set_face_texture(b1.id, fk1_s, img_a, 2.5, 1.5, "RedBrick")
    prj.set_face_texture(b1.id, fk1_e, img_b, 3.0, 3.0, "BluePanel")

    # Also paint a roof slope on b2 and put b2 inside a ComponentDef to test component serialization
    roof_fkeys = [fk for fk, k in prj.building_face_keys(b2.id) if fk.startswith("roof_solid:") and k == "roof"]
    prj.set_face_texture(b2.id, roof_fkeys[0], img_a, 4.0, 2.0, "SlopeRed")
    prj.make_component([b2.id], [], name="RoofComp")

    out = tmp_path / "per_wall.ptsm"
    prj.save(out)

    back = Project.open(out)
    t_s = back.face_texture_at(b1.id, hits1["south"]["pos"], hits1["south"]["normal"])
    t_e = back.face_texture_at(b1.id, hits1["east"]["pos"], hits1["east"]["normal"])
    t_n = back.face_texture_at(b1.id, hits1["north"]["pos"], hits1["north"]["normal"])
    assert t_s is not None and t_s.name == "RedBrick" and (t_s.tile_w, t_s.tile_h) == (2.5, 1.5)
    assert np.array_equal(t_s.image[..., :3], img_a)
    assert t_e is not None and t_e.name == "BluePanel" and (t_e.tile_w, t_e.tile_h) == (3.0, 3.0)
    assert np.array_equal(t_e.image[..., :3], img_b)
    assert t_n is None

    # Component definition preserved its per-face textures too: placing a new copy inherits them!
    g_new = back.place_component("RoofComp", matrix=np.array([[1, 0, 0, 40], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float))
    new_bid = g_new.buildings[0]
    assert back.face_texture_at(new_bid, face_key=roof_fkeys[0]).name == "SlopeRed"

    # Legacy `.ptsm` without `building_face_textures` key opens cleanly
    legacy = tmp_path / "legacy.ptsm"
    with zipfile.ZipFile(out, "r") as zin, zipfile.ZipFile(legacy, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == "project.json":
                doc = json.loads(data)
                doc.pop("building_face_textures", None)
                data = json.dumps(doc).encode("utf-8")
            zout.writestr(item, data)
    legacy_prj = Project.open(legacy)
    assert legacy_prj.building_face_textures == {}
    assert len(legacy_prj.buildings) == len(prj.buildings)


# ===========================================================================
# 7. Copy, Duplicate, Clipboard Snapshot, Component Sync, and Delete
# ===========================================================================
def test_copy_duplicate_clipboard_groups_and_delete():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    hits = _box_wall_hits(b.id)
    fk_s = prj.face_key_at(b.id, hits["south"]["pos"], hits["south"]["normal"])
    fk_e = prj.face_key_at(b.id, hits["east"]["pos"], hits["east"]["normal"])
    prj.set_face_texture(b.id, fk_s, _solid_img((210, 70, 50)), 2.0, 2.0, "WallA")
    prj.set_face_texture(b.id, fk_e, _solid_img((50, 70, 210)), 2.0, 2.0, "WallB")

    # Direct copy_items
    copied_b, _ = prj.copy_items([b.id], [], 20.0, 0.0, 0.0)
    cid = copied_b[0]
    assert prj.building_face_textures[cid][fk_s].name == "WallA"
    assert prj.building_face_textures[cid][fk_e].name == "WallB"

    # Clipboard snapshot + paste
    snap = clipboard_tools.snapshot_selection(prj, [b.id], [])
    pasted_b, _ = clipboard_tools.paste_snapshot(prj, snap, offset=(0.0, 15.0, 0.0))
    pid = pasted_b[0]
    assert prj.building_face_textures[pid][fk_s].name == "WallA"
    assert prj.building_face_textures[pid][fk_e].name == "WallB"

    # Component sync propagates per-face edit to sibling copy
    _cdef, g1 = prj.make_component([b.id], [], name="PaintedBox")
    g2 = prj.place_component("PaintedBox", matrix=np.array([[1, 0, 0, 40], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float))
    b1_id, b2_id = g1.buildings[0], g2.buildings[0]
    assert prj.building_face_textures[b2_id][fk_s].name == "WallA"
    fk_n = prj.face_key_at(b1_id, hits["north"]["pos"], hits["north"]["normal"])
    prj.set_face_texture(b1_id, fk_n, _solid_img((40, 180, 90)), 2.0, 2.0, "WallC")
    assert prj.sync_definition(g1.id)
    b2_id = g2.buildings[0]
    assert prj.building_face_textures[b2_id][fk_n].name == "WallC"

    # Deleting copied building removes its per-face texture map cleanly
    prj.remove_items([cid, pid], [])
    assert cid not in prj.building_face_textures
    assert pid not in prj.building_face_textures


# ===========================================================================
# 8. 3D Export (`.obj` + `.glb`) writes all distinct per-wall materials
# ===========================================================================
def test_3d_export_obj_and_glb_per_wall_materials(tmp_path):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    hits = _box_wall_hits(b.id)
    specs = [
        ("south", (220, 40, 40), "NorthRed"),
        ("east", (40, 220, 40), "EastGreen"),
        ("north", (40, 40, 220), "SouthBlue"),
        ("west", (220, 200, 40), "WestYellow"),
    ]
    for side, rgb, name in specs:
        fk = prj.face_key_at(b.id, hits[side]["pos"], hits[side]["normal"])
        prj.set_face_texture(b.id, fk, _solid_img(rgb), 2.0, 2.0, name)

    objs = prj.scene_objects()
    obj_path = tmp_path / "house.obj"
    export.export_obj(objs, obj_path)
    mtl_text = (tmp_path / "house.mtl").read_text(encoding="utf-8")
    assert mtl_text.count("map_Kd ") == 4
    assert mtl_text.count("newmtl ") >= 5  # 4 textured walls + 1 plain roof
    assert len(list(tmp_path.glob("house_tex*.png"))) == 4

    glb_path = tmp_path / "house.glb"
    export.export_glb(objs, glb_path)
    assert glb_path.is_file() and glb_path.stat().st_size > 100
    loaded = trimesh.load(str(glb_path))
    assert isinstance(loaded, trimesh.Scene)
    assert len(loaded.geometry) == len(objs)


# ===========================================================================
# 9. Texture -> Position (4 Pins) works on a per-face painted wall
# ===========================================================================
def test_texture_position_on_per_face_wall(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    hits = _box_wall_hits(b.id)
    fk_s = prj.face_key_at(b.id, hits["south"]["pos"], hits["south"]["normal"])
    fk_e = prj.face_key_at(b.id, hits["east"]["pos"], hits["east"]["normal"])
    orig_s = _checkered_img()
    orig_e = _solid_img((80, 160, 200))
    prj.set_face_texture(b.id, fk_s, orig_s, 3.0, 3.0, "Checkered")
    prj.set_face_texture(b.id, fk_e, orig_e, 3.0, 3.0, "EastSolid")
    win.render_model()

    hit_s = dict(hits["south"], face_key=fk_s)
    assert win.begin_texture_position(hit_s)
    assert win.is_texture_positioning()
    st = win._texpos_state
    assert st["face_key"] == fk_s

    # Drag red pin and cancel -> original per-face texture restored
    p0 = st["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 1.0, p0[1] + 0.5))
    assert win.cancel_texture_position()
    assert np.array_equal(prj.building_face_textures[b.id][fk_s].image, orig_s)
    assert np.array_equal(prj.building_face_textures[b.id][fk_e].image, orig_e)

    # Drag red pin and commit -> only South face updates, East stays untouched, Undo restores South!
    assert win.begin_texture_position(hit_s)
    p0 = win._texpos_state["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 1.2, p0[1] + 0.4))
    assert win.finish_texture_position()
    assert not np.array_equal(prj.building_face_textures[b.id][fk_s].image, orig_s)
    assert np.array_equal(prj.building_face_textures[b.id][fk_e].image, orig_e)
    assert b.id not in prj.building_textures

    assert prj.undo()
    assert np.array_equal(prj.building_face_textures[b.id][fk_s].image, orig_s)


# ===========================================================================
# 10. Ecosystem: compact, steps, scene_outline, quick_ops, wallcut, whole-surface clear
# ===========================================================================
def test_ecosystem_compact_steps_outline_quick_ops_wallcut_and_surface_override():
    prj = Project()
    prj.new_scene()
    b1 = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    b2 = prj.add_building(box(15, 0, 25, 8), 4.0, base_z=0.0)
    hits1 = _box_wall_hits(b1.id, 0, 0, 10, 8)
    fk_s = prj.face_key_at(b1.id, hits1["south"]["pos"], hits1["south"]["normal"])
    fk_e = prj.face_key_at(b1.id, hits1["east"]["pos"], hits1["east"]["normal"])
    fk_r = prj.face_key_at(b1.id, hits1["roof"]["pos"], hits1["roof"]["normal"])

    assert 2 not in steps.done_steps(prj)
    prj.set_face_texture(b1.id, fk_s, _solid_img((200, 40, 40)), 2.0, 2.0, "Brick")
    prj.set_face_texture(b1.id, fk_e, _solid_img((40, 200, 40)), 2.0, 2.0, "Concrete")
    prj.set_face_texture(b1.id, fk_r, _solid_img((40, 40, 200)), 2.0, 2.0, "Roof tiles")

    assert 2 in steps.done_steps(prj)
    assert compact.texture_count(prj) == 3

    # scene_outline reflects per-face wall & roof paint
    outline = prj.scene_outline()
    row1 = next(r for r in outline["buildings"] if r["id"] == b1.id)
    assert "mixed" in row1["walls"]
    assert "Roof tiles" in row1["roof"]

    # quick_ops.material_key distinguishes per-face painted b1 from unpainted b2
    assert quick_ops.material_key(prj, "building", b1.id) != quick_ops.material_key(prj, "building", b2.id)

    # Whole-surface set_surface_texture("walls") clears per-face wall overrides on b1, keeps roof face override
    prj.set_surface_texture("walls", _solid_img((150, 150, 150)), 2.0, 2.0, "Plaster", building_ids=[b1.id])
    assert fk_s not in prj.building_face_textures.get(b1.id, {})
    assert fk_e not in prj.building_face_textures.get(b1.id, {})
    assert fk_r in prj.building_face_textures.get(b1.id, {})
    assert prj.undo()  # back to per-face Brick/Concrete/Roof tiles

    # wallcut.slice_building preserves per-face textures on sliced halves
    bid_a, bid_b = wallcut.slice_building(prj, b1.id, (5.0, 0.0, 0.0), (5.0, 0.0, 4.0), (0.0, -1.0, 0.0))
    west_bid, east_bid = (bid_a, bid_b) if prj.building(bid_a).polygon.centroid.x < 5.0 else (bid_b, bid_a)
    assert prj.face_texture_at(west_bid, (2.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(east_bid, (7.5, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(east_bid, (10.0, 4.0, 2.0), (1.0, 0.0, 0.0)).name == "Concrete"

    # quick_ops.remove_all_paint clears building_face_textures in one undo step
    removed = quick_ops.remove_all_paint(prj)
    assert removed >= 2
    assert prj.building_face_textures == {}
    assert prj.undo()
    assert prj.building_face_textures != {}


# ===========================================================================
# 11. End-to-end VTK ray-pick `_model_hit` returns exact `face_key` per wall
# ===========================================================================
def test_vtk_pick_populates_face_key_and_paints_single_wall(qapp):
    win = _make_window(qapp)
    win.resize(900, 650)
    win.show()
    win.plotter.ren_win.SetSize(800, 600)
    qapp.processEvents()
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    win.render_model()

    # Aim camera at South-East corner so BOTH South wall (y=0) and East wall (x=10) are clearly visible
    cam = win.plotter.renderer.GetActiveCamera()
    cam.SetFocalPoint(5.0, 4.0, 2.0)
    cam.SetPosition(25.0, -18.0, 10.0)
    cam.SetViewUp(0.0, 0.0, 1.0)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    qapp.processEvents()

    def world_to_px(pt):
        ren = win.plotter.renderer
        ren.SetWorldPoint(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
        ren.WorldToDisplay()
        dx, dy, _dz = ren.GetDisplayPoint()
        return int(round(dx)), int(round(dy))

    sx, sy = world_to_px((5.0, 0.0, 2.0))
    ex, ey = world_to_px((10.0, 4.0, 2.0))
    hit_s = win._model_hit(sx, sy)
    hit_e = win._model_hit(ex, ey)
    assert hit_s is not None and hit_s["bid"] == b.id and hit_s.get("face_key")
    assert hit_e is not None and hit_e["bid"] == b.id and hit_e.get("face_key")
    assert hit_s["face_key"] != hit_e["face_key"]

    win.set_mode("paint")
    win.choose_material("Brick")
    assert win._paint_click(sx, sy)
    win.choose_material("Concrete")
    assert win._paint_click(ex, ey)

    assert prj.face_texture_at(b.id, face_key=hit_s["face_key"]).name == "Brick"
    assert prj.face_texture_at(b.id, face_key=hit_e["face_key"]).name == "Concrete"
    assert prj.face_texture_at(b.id, (5.0, 8.0, 2.0), (0.0, 1.0, 0.0)) is None
    assert prj.face_texture_at(b.id, (5.0, 4.0, 4.0), (0.0, 0.0, 1.0)) is None


# ===========================================================================
# 12. Audit regressions: push_pull_wall, curve_wall, make_block, preview_objects
# ===========================================================================
def test_push_pull_wall_curve_wall_make_block_and_preview_preserve_face_textures():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    bid = b.id
    hits = _box_wall_hits(bid, 0, 0, 10, 8)
    fk_s = prj.face_key_at(bid, hits["south"]["pos"], hits["south"]["normal"])
    fk_e = prj.face_key_at(bid, hits["east"]["pos"], hits["east"]["normal"])
    fk_n = prj.face_key_at(bid, hits["north"]["pos"], hits["north"]["normal"])

    prj.set_face_texture(bid, fk_s, _solid_img((210, 60, 40)), 2.0, 2.0, "Brick")
    prj.set_face_texture(bid, fk_e, _solid_img((60, 160, 210)), 2.0, 2.0, "Concrete")

    # 1. push_pull_wall on East wall (edge 0 of oriented box) preserves BOTH South Brick and pushed East Concrete
    prj.push_pull_wall(bid, 0, 0, 2.0)
    assert prj.face_texture_at(bid, (6.0, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(bid, (12.0, 4.0, 2.0), (1.0, 0.0, 0.0)).name == "Concrete"
    assert prj.face_texture_at(bid, (6.0, 8.0, 2.0), (0.0, 1.0, 0.0)) is None

    # 2. preview_objects preserves per-face wall textures (no gray flash during Cut drag preview)
    V, F, K = prj.building_triangles(bid)
    pobjs = prj.preview_objects(bid, V, F, K)
    wall_pobjs = [o for o in pobjs if o.name.startswith("walls") and o.image is not None]
    assert len(wall_pobjs) == 2

    # 3. curve_wall on East edge keeps untouched painted South & North walls intact
    prj.undo()  # back to 10x8
    prj.set_face_texture(bid, fk_n, _solid_img((50, 200, 90)), 2.0, 2.0, "NorthGreen")
    prj.curve_wall(bid, 0, 0, 1.5, per_turn=12)
    assert prj.face_texture_at(bid, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert prj.face_texture_at(bid, (5.0, 8.0, 2.0), (0.0, 1.0, 0.0)).name == "NorthGreen"

    # 4. make_block migrates Solid per-face textures back to plain wall:* keys with zero orphaned solid:* keys
    prj.undo()  # back to straight walls
    prj.push_pull_face(bid, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0), 1.0)
    assert prj.building(bid).solid is not None
    prj.make_block(bid)
    assert prj.building(bid).solid is None
    assert prj.face_texture_at(bid, (5.0, -1.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"
    assert all(not k.startswith("solid:") for k in prj.building_face_textures.get(bid, {}))


# ===========================================================================
# 13. Audit regressions: map_texture_copy & mapphoto clear stale per-face overrides
# ===========================================================================
def test_map_texture_copy_and_mapphoto_clear_stale_per_face_overrides():
    from postterra_sketchmapper import map_texture_copy, mapphoto

    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    hits = _box_wall_hits(b.id)
    fk_s = prj.face_key_at(b.id, hits["south"]["pos"], hits["south"]["normal"])
    fk_r = prj.face_key_at(b.id, hits["roof"]["pos"], hits["roof"]["normal"])

    prj.set_face_texture(b.id, fk_s, _solid_img((210, 50, 50)), 2.0, 2.0, "PerFaceBrick")
    prj.set_face_texture(b.id, fk_r, _solid_img((50, 50, 210)), 2.0, 2.0, "PerFaceRoof")

    # Ctrl+Shift+V paste onto walls clears per-face wall override while keeping roof override
    sample = map_texture_copy.MapTextureSample(
        kind="material",
        label="PastedConcrete",
        image=_solid_img((140, 140, 140)),
        tile=(2.0, 2.0),
    )
    assert map_texture_copy.apply_sample_to_building(prj, b.id, sample, surface="walls")
    assert prj.face_texture_at(b.id, hits["south"]["pos"], hits["south"]["normal"]).name == "PastedConcrete"
    assert fk_s not in prj.building_face_textures.get(b.id, {})
    assert prj.face_texture_at(b.id, hits["roof"]["pos"], hits["roof"]["normal"]).name == "PerFaceRoof"

    # mapphoto.apply_map_photo clears per-face roof override so aerial map shows cleanly
    mapphoto.apply_map_photo(prj, {b.id: (_solid_img((30, 160, 70)), 10.0, 8.0)}, "AerialMap")
    assert prj.face_texture_at(b.id, hits["roof"]["pos"], hits["roof"]["normal"]).name == "AerialMap"
    assert b.id not in prj.building_face_textures


# ===========================================================================
# 14. Audit regressions: live component sync & scoped Shift+click inside open group
# ===========================================================================
def test_open_component_live_sync_and_scoped_shift_paint(qapp):
    win = _make_window(qapp)
    prj = win.project
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 8), 4.0, base_z=0.0)
    outside = prj.add_building(box(0, 25, 10, 33), 4.0, base_z=0.0)
    _cdef, g1 = prj.make_component([b.id], [], name="WallComp")
    g2 = prj.place_component("WallComp", matrix=np.array([[1, 0, 0, 30], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float))
    win.render_model()

    # Open g1 and 1-click paint South wall -> sibling copy g2 updates IMMEDIATELY while still open!
    win.open_group(g1.id)
    b1_id = g1.buildings[0]
    hits1 = _box_wall_hits(b1_id, 0, 0, 10, 8)
    win.choose_material("Brick")
    assert _paint_click_hit(win, hits1["south"])

    b2_id = g2.buildings[0]
    assert prj.face_texture_at(b2_id, (35.0, 0.0, 2.0), (0.0, -1.0, 0.0)).name == "Brick"

    # Shift+click unpainted East wall inside open g1 -> paints matching walls in g1 (& syncs g2),
    # MUST NOT paint faded outside building!
    win.choose_material("Concrete")
    assert _paint_click_hit(win, hits1["east"], shift=True)
    assert prj.face_texture_at(b1_id, hits1["east"]["pos"], hits1["east"]["normal"]).name == "Concrete"
    b2_id = g2.buildings[0]
    assert prj.face_texture_at(b2_id, (40.0, 4.0, 2.0), (1.0, 0.0, 0.0)).name == "Concrete"
    assert prj.face_texture_at(outside.id, (5.0, 25.0, 2.0), (0.0, -1.0, 0.0)) is None
    win.close_group()


