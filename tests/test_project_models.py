"""Imported 3D models, layers, the move/rotate/scale/mirror/copy/array commands, export formats and
project files (version 3 and old .vynl files)."""
import json
import zipfile

import numpy as np
import pytest
import trimesh
from shapely.geometry import box

from postterra_sketchmapper import export
from postterra_sketchmapper.loaders import MODEL_EXTS, z_up_to_y_up
from postterra_sketchmapper.project import DEFAULT_LAYER, PROJECT_EXT, Project

Y_UP = {".obj", ".gltf", ".glb", ".dae"}


def red(w=40, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = img[..., 3] = 255
    return img


def area(st):
    return trimesh.Trimesh(st.decal.vertices, st.decal.faces, process=False).area


def signed_volume(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def box_file(folder, ext=".stl", extents=(2, 4, 6), centre=(50, 7, 3), name="box"):
    """A box (Z-up size *extents*, centred on *centre*) written the way that format is usually oriented."""
    m = trimesh.creation.box(extents=extents)
    m.apply_translation(centre)
    if ext in Y_UP:
        m = trimesh.Trimesh(z_up_to_y_up(np.asarray(m.vertices)), m.faces, process=False)
    m.visual.face_colors = [30, 140, 60, 255]
    path = folder / f"{name}{ext}"
    m.export(path)
    return path


@pytest.fixture
def scene():
    prj = Project()
    prj.new_scene()
    return prj


@pytest.fixture
def stl(tmp_path):
    return box_file(tmp_path, ".ply")  # PLY keeps the box's colour


@pytest.fixture
def full(scene, stl):
    """A 10 x 6 x 8 m building at the origin with a sticker on its south wall, and a 2 x 4 x 6 m box model
    standing at (20, 0) with a sticker on its +X side."""
    b = scene.add_building(box(0, 0, 10, 6), height=8)
    m = scene.import_model(stl, position=(20, 0))
    sb = scene.add_sticker(red(), center=(5, 0, 4), normal=(0, -1, 0), width=2.0, name="shop")
    sm = scene.add_sticker(red(), center=(21, 0, 3), normal=(1, 0, 0), width=1.0, name="logo")
    return scene, b, m, sb, sm


# ---------------------------------------------------------------- import
@pytest.mark.parametrize("ext", sorted(MODEL_EXTS - {".skp"}))  # SketchUp: tests/test_skp.py
def test_every_model_format_imports_standing_on_its_base_centre(scene, tmp_path, ext):
    m = scene.import_model(box_file(tmp_path, ext))

    lo, hi = m.bounds()
    assert lo == pytest.approx([-1, -2, 0], abs=1e-5) and hi == pytest.approx([1, 2, 6], abs=1e-5)
    assert m.triangles == 12 and m.name == "box" and m.layer == DEFAULT_LAYER and m.source.endswith(ext)


def test_unit_scale_and_placement_next_to_what_is_there(scene, stl):
    scene.add_building(box(0, 0, 10, 6), height=8)

    m = scene.import_model(stl, unit_scale=0.5)

    lo, hi = m.bounds()
    assert hi - lo == pytest.approx([1, 2, 3])
    assert lo[0] == pytest.approx(12.0)  # 2 m gap on the +X side
    assert (lo[1] + hi[1]) / 2 == pytest.approx(3.0) and lo[2] == pytest.approx(0.0)


def test_first_model_at_the_origin_or_where_asked(scene, stl):
    a = scene.import_model(stl)
    b = scene.import_model(stl, position=(5, 6, 7))

    assert a.matrix[:3, 3] == pytest.approx([0, 0, 0])
    assert b.matrix[:3, 3] == pytest.approx([5, 6, 7])


def test_model_names_and_ids_are_unique(scene, stl):
    ms = [scene.import_model(stl) for _ in range(3)]

    assert [m.name for m in ms] == ["box", "box 2", "box 3"]
    assert [m.id for m in ms] == [1, 2, 3]
    assert scene.model(2) is ms[1] and scene.model(9) is None


def test_import_is_one_undo_step_and_bad_files_are_refused(scene, stl, tmp_path):
    scene.import_model(stl)
    scene.undo()
    assert scene.models == [] and not scene.can_undo

    cloud = tmp_path / "cloud.ply"
    trimesh.PointCloud(np.random.default_rng(0).random((50, 3))).export(cloud)
    (tmp_path / "notes.txt").write_text("hello")
    for bad in (cloud, tmp_path / "notes.txt", tmp_path / "missing.obj"):
        with pytest.raises(ValueError):
            scene.import_model(bad)
    with pytest.raises(ValueError):
        scene.import_model(stl, unit_scale=0)
    assert scene.models == [] and not scene.can_undo


def test_models_are_drawn_with_their_own_or_painted_colour(full):
    scene, _b, m, _sb, _sm = full
    mine = lambda objs: [o for o in objs if o.model_id == m.id]

    objs = mine(scene.model_objects())
    assert [o.name for o in objs] == [f"box_{p.name}" for p in m.parts]
    assert objs[0].color == (30, 140, 60) and objs[0].building_ids is None

    scene.set_model_color(m.id, (200, 0, 0))
    assert mine(scene.model_objects())[0].color == (200, 0, 0)
    assert mine(scene.model_objects(plain=True))[0].color == (30, 140, 60)
    scene.undo()
    assert scene.model(m.id).color is None


def test_stickers_stick_to_models_and_go_away_with_them(full):
    scene, b, m, sb, sm = full

    assert (sb.building_id, sb.model_id) == (b.id, None)
    assert (sm.building_id, sm.model_id) == (None, m.id)
    assert area(sm) == pytest.approx(0.5, rel=1e-3)
    v, f = scene.target_mesh()
    assert len(f) == len(scene.building_mesh.faces) + m.triangles

    scene.remove_models([m.id])
    assert scene.stickers == [sb] and scene.models == []
    scene.undo()
    assert len(scene.models) == 1 and len(scene.stickers) == 2


def test_scene_outline_lists_models_and_their_stickers(full):
    scene, b, m, _sb, _sm = full
    scene.rename_model(m.id, "Kiosk")

    out = scene.scene_outline()

    assert out["buildings"][0]["layer"] == DEFAULT_LAYER
    assert out["models"] == [{"id": m.id, "name": "Kiosk", "label": "Kiosk  (model)", "layer": DEFAULT_LAYER,
                              "triangles": 12, "locked": False, "stickers": [{"index": 1, "name": "logo"}]}]
    assert out["other_stickers"] == []


# ---------------------------------------------------------------- transforms
def test_move_takes_buildings_models_and_stickers_along_in_one_undo_step(full):
    scene, b, m, sb, sm = full

    scene.move_items([b.id], [m.id], 5, 1, 2)

    nb = scene.building(b.id)
    assert nb.polygon.bounds == pytest.approx((5, 1, 15, 7))
    assert (nb.base_z, nb.roof_z) == pytest.approx((2, 10))
    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([25, 1, 2])
    assert sb.center == pytest.approx([10, 1, 6]) and sm.center == pytest.approx([26, 1, 5])
    assert area(sm) == pytest.approx(0.5, rel=1e-3)
    scene.undo()
    assert scene.building(b.id).polygon.bounds == pytest.approx((0, 0, 10, 6))
    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([20, 0, 0])
    assert scene.stickers[1].center == pytest.approx([21, 0, 3])


def test_a_drag_with_a_base_pose_does_not_add_up(full):
    scene, b, m, _sb, _sm = full
    base = scene.item_pose([b.id], [m.id])
    scene.checkpoint()
    for step in (1, 2, 3):
        scene.move_items([b.id], [m.id], step, 0, checkpoint=False, base=base)

    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([23, 0, 0])
    assert scene.building(b.id).polygon.bounds[0] == pytest.approx(3)
    scene.undo()
    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([20, 0, 0])


def test_rotate_turns_models_and_their_sticker_normals(full):
    scene, b, m, _sb, sm = full

    scene.rotate_items([b.id], [m.id], 90, origin=(0, 0))

    lo, hi = scene.model(m.id).bounds()
    assert lo[:2] == pytest.approx([-2, 19]) and hi[:2] == pytest.approx([2, 21])
    assert scene.building(b.id).polygon.bounds == pytest.approx((-6, 0, 0, 10))
    assert sm.center == pytest.approx([0, 21, 3]) and sm.normal == pytest.approx([0, 1, 0])
    assert area(sm) == pytest.approx(0.5, rel=1e-3)


def test_rotate_defaults_to_the_middle_of_the_selection(full):
    scene, _b, m, _sb, _sm = full

    scene.rotate_items([], [m.id], 90)

    lo, hi = scene.model(m.id).bounds()
    assert (lo + hi)[:2] / 2 == pytest.approx([20, 0])
    assert hi - lo == pytest.approx([4, 2, 6])


def test_scale_about_the_lowest_point(full):
    scene, b, m, _sb, sm = full

    scene.scale_items([b.id], [m.id], 2, origin=(0, 0))

    nb = scene.building(b.id)
    assert nb.polygon.bounds == pytest.approx((0, 0, 20, 12)) and (nb.base_z, nb.roof_z) == pytest.approx((0, 16))
    lo, hi = scene.model(m.id).bounds()
    assert lo == pytest.approx([38, -4, 0]) and hi == pytest.approx([42, 4, 12])
    assert sm.center == pytest.approx([42, 0, 6]) and (sm.width, sm.height) == pytest.approx((2, 1))
    assert area(sm) == pytest.approx(2.0, rel=1e-3)


def test_mirror_makes_copies_facing_the_right_way(full):
    scene, b, m, sb, sm = full

    new_b, new_m = scene.mirror_items([b.id], [m.id], (30, 0), (30, 1))

    assert len(new_b) == len(new_m) == 1 and new_b[0] != b.id and new_m[0] != m.id
    cb, cm = scene.building(new_b[0]), scene.model(new_m[0])
    assert cb.polygon.bounds == pytest.approx((50, 0, 60, 6)) and cb.polygon.exterior.is_ccw
    assert np.linalg.det(cm.matrix[:3, :3]) < 0
    assert signed_volume(*cm.world_mesh()) > 0  # faces turned round: still pointing outwards
    lo, hi = cm.bounds()
    assert (lo + hi)[0] / 2 == pytest.approx(40)
    copied = {st.name: st for st in scene.stickers[2:]}
    assert copied["logo"].model_id == cm.id and copied["logo"].center == pytest.approx([39, 0, 3])
    assert copied["logo"].normal == pytest.approx([-1, 0, 0]) and area(copied["logo"]) == pytest.approx(0.5, rel=1e-3)
    assert copied["shop"].building_id == cb.id and copied["shop"].center == pytest.approx([55, 0, 4])
    assert area(copied["shop"]) == pytest.approx(2.0, rel=1e-3)
    assert scene.building(b.id).polygon.bounds == pytest.approx((0, 0, 10, 6))  # originals stay
    scene.undo()
    assert len(scene.buildings) == 1 and len(scene.models) == 1 and len(scene.stickers) == 2


def test_mirror_in_place(full):
    scene, b, m, _sb, sm = full

    ids = scene.mirror_items([b.id], [m.id], (30, 0), (30, 1), keep_original=False)

    assert ids == ([b.id], [m.id])
    assert scene.building(b.id).polygon.bounds == pytest.approx((50, 0, 60, 6))
    assert scene.building(b.id).polygon.exterior.is_ccw
    assert sm.center == pytest.approx([39, 0, 3]) and sm.normal == pytest.approx([-1, 0, 0])


def test_copy_keeps_layer_materials_and_stickers_and_shares_model_geometry(full):
    scene, b, m, _sb, _sm = full
    scene.set_surface_texture("roof", red(8, 8), 2.0, name="Tiles", building_ids=[b.id])

    new_b, new_m = scene.copy_items([b.id], [m.id], 0, 30)

    cb, cm = scene.building(new_b[0]), scene.model(new_m[0])
    assert cb.polygon.bounds == pytest.approx((0, 30, 10, 36))
    assert scene.building_textures[cb.id]["roof"].name == "Tiles"
    assert cm.name == "box copy" and cm.parts[0] is m.parts[0] and cm.layer == m.layer
    assert {(st.name, st.building_id, st.model_id) for st in scene.stickers[2:]} == {
        ("shop", cb.id, None), ("logo", None, cm.id)}
    scene.undo()
    assert len(scene.buildings) == 1 and len(scene.models) == 1 and len(scene.stickers) == 2
    assert cb.id not in scene.building_textures


def test_rectangular_array(full):
    scene, b, m, _sb, _sm = full

    new_b, new_m = scene.array_items([b.id], [m.id], rows=2, cols=3, dx=40, dy=20)

    assert len(new_b) == len(new_m) == 5
    corners = {scene.building(i).polygon.bounds[:2] for i in new_b}
    assert corners == {(40, 0), (80, 0), (0, 20), (40, 20), (80, 20)}
    scene.undo()
    assert len(scene.buildings) == 1 and len(scene.models) == 1


def test_polar_array(full):
    scene, _b, m, _sb, _sm = full

    _nb, new_m = scene.polar_array_items([], [m.id], 4, center=(0, 0))
    centres = sorted(tuple(np.round((lo + hi)[:2] / 2, 6)) for lo, hi in (scene.model(i).bounds() for i in new_m))
    assert centres == sorted([(0.0, 20.0), (-20.0, 0.0), (0.0, -20.0)])

    scene.undo()
    _nb, new_m = scene.polar_array_items([], [m.id], 3, center=(0, 0), total_angle=180)
    centres = sorted(tuple(np.round((lo + hi)[:2] / 2, 6)) for lo, hi in (scene.model(i).bounds() for i in new_m))
    assert centres == sorted([(0.0, 20.0), (-20.0, 0.0)])


@pytest.mark.parametrize("command", [
    lambda p, b, m: p.move_items([], [], 1, 0),
    lambda p, b, m: p.move_items([99], [98], 1, 0),
    lambda p, b, m: p.scale_items([b], [m], 0),
    lambda p, b, m: p.rotate_items([b], [m], float("nan")),
    lambda p, b, m: p.mirror_items([b], [m], (1, 1), (1, 1)),
    lambda p, b, m: p.array_items([b], [m], 0, 3, 1, 1),
    lambda p, b, m: p.polar_array_items([b], [m], 1, (0, 0)),
    lambda p, b, m: p.copy_items([], [], 1, 1),
    lambda p, b, m: p.move_to_layer([b], [m], "nope"),
])
def test_bad_input_is_refused_before_anything_changes(full, command):
    scene, b, m, _sb, _sm = full
    undo_steps = len(scene._undo)

    with pytest.raises(ValueError):
        command(scene, b.id, m.id)

    assert len(scene._undo) == undo_steps
    assert len(scene.buildings) == 1 and len(scene.models) == 1
    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([20, 0, 0])


# ---------------------------------------------------------------- layers
def test_new_items_go_on_the_current_layer(scene, stl):
    scene.add_layer("Trees")
    scene.set_current_layer("Trees")

    assert scene.add_building(box(0, 0, 4, 4), 3).layer == "Trees"
    assert scene.import_model(stl).layer == "Trees"
    with pytest.raises(ValueError):
        scene.set_current_layer("nope")


def test_locked_layers_stay_put_but_can_be_copied(full):
    scene, b, m, _sb, sm = full
    scene.add_layer("Fixed")
    scene.move_to_layer([b.id], [m.id], "Fixed")
    scene.set_layer_locked("Fixed", True)
    steps = len(scene._undo)

    scene.move_items([b.id], [m.id], 5, 5)
    scene.rotate_items([b.id], [m.id], 30)
    scene.scale_items([b.id], [m.id], 2)
    scene.mirror_items([b.id], [m.id], (30, 0), (30, 1), keep_original=False)
    scene.remove_models([m.id])
    scene.remove_buildings([b.id])

    assert len(scene._undo) == steps
    assert scene.building(b.id).polygon.bounds == pytest.approx((0, 0, 10, 6))
    assert scene.model(m.id).matrix[:3, 3] == pytest.approx([20, 0, 0]) and sm.center == pytest.approx([21, 0, 3])
    assert scene.locked_items() == ({b.id}, {m.id})
    new_b, new_m = scene.copy_items([b.id], [m.id], 0, 30)
    assert scene.building(new_b[0]).layer == "Fixed" and scene.model(new_m[0]).layer == "Fixed"


def test_hidden_layers_leave_the_view(full):
    scene, b, m, sb, sm = full
    scene.add_layer("Trees")
    scene.move_to_layer([], [m.id], "Trees")

    scene.set_layer_visible("Trees", False)

    assert scene.hidden_items() == (set(), {m.id})
    assert all(o.model_id != m.id for o in scene.model_objects())
    assert [o.name for o in scene.sticker_objects()] == ["sticker_shop"]
    scene.undo()
    assert any(o.model_id == m.id for o in scene.model_objects())
    assert all(o.model_id != m.id for o in scene.model_objects(hidden_models={m.id}))
    assert [o.name for o in scene.sticker_objects(hidden={b.id}, hidden_models={m.id})] == []


def test_layers_rename_and_remove(full):
    scene, b, m, _sb, _sm = full
    trees = scene.add_layer("Trees")
    assert trees.color != scene.layer("0").color
    scene.move_to_layer([b.id], [m.id], "Trees")
    scene.set_current_layer("Trees")
    for bad in (lambda: scene.add_layer("trees"), lambda: scene.add_layer("  "),
                lambda: scene.rename_layer("0", "Base"), lambda: scene.remove_layer("0"),
                lambda: scene.rename_layer("Trees", "0")):
        with pytest.raises(ValueError):
            bad()

    scene.rename_layer("Trees", "Plants")
    assert (scene.building(b.id).layer, scene.model(m.id).layer, scene.current_layer) == ("Plants", "Plants", "Plants")

    scene.remove_layer("Plants")
    assert [lay.name for lay in scene.layers] == ["0"] and scene.current_layer == "0"
    assert (scene.building(b.id).layer, scene.model(m.id).layer) == ("0", "0")

    scene.undo()
    assert scene.layer("Plants") is not None and scene.model(m.id).layer == "Plants"
    scene.undo()
    assert scene.layer("Trees") is not None and scene.building(b.id).layer == "Trees"


def test_new_scene_clears_models_and_layers(full):
    scene, *_ = full
    scene.add_layer("Trees")

    scene.new_scene()

    assert scene.models == [] and [lay.name for lay in scene.layers] == ["0"] and scene.current_layer == "0"


# ---------------------------------------------------------------- export
def test_export_formats_are_listed_in_order():
    keys = list(export.EXPORT_FORMATS)
    assert keys[:7] == [".obj", ".glb", ".gltf", ".stl", ".ply", ".off", ".3mf"]
    with pytest.raises(ValueError):
        export.export_mesh([], "scene.xyz")


@pytest.mark.parametrize("ext", [e for e in export.EXPORT_FORMATS if e != ".skp"])  # SketchUp: test_skp.py
def test_export_round_trip(full, tmp_path, ext):
    scene, *_ = full
    objs = scene.scene_objects()
    (tmp_path / "out").mkdir()
    out = tmp_path / "out" / f"scene{ext}"

    scene.export_3d(out)

    loaded = trimesh.load_scene(str(out))
    geoms = loaded.dump(concatenate=False)
    assert sum(len(g.faces) for g in geoms) == sum(len(o.faces) for o in objs)
    v = np.vstack([o.vertices for o in objs])
    if ext in export.Y_UP_FORMATS:
        v = z_up_to_y_up(v)
    assert loaded.bounds[0] == pytest.approx(v.min(axis=0), abs=1e-3)
    assert loaded.bounds[1] == pytest.approx(v.max(axis=0), abs=1e-3)
    if ext == ".gltf":
        assert [p.name for p in out.parent.iterdir()] == ["scene.gltf"]  # one self-contained file
    if ext in (".ply", ".3mf"):
        assert len(geoms) == (1 if ext == ".ply" else len(objs))


def test_flat_formats_get_each_objects_colour(full, tmp_path):
    scene, *_ = full
    scene.export_3d(tmp_path / "scene.ply")
    ply = trimesh.load(tmp_path / "scene.ply", process=False)
    colours = {tuple(c[:3]) for c in ply.visual.face_colors}
    assert (30, 140, 60) in colours and (255, 255, 255) in colours

    scene.export_3d(tmp_path / "scene.off")
    face_line = next(line for line in (tmp_path / "scene.off").read_text().splitlines() if line.startswith("3 "))
    assert len(face_line.split()) == 8  # 3 a b c r g b a


# ---------------------------------------------------------------- save / open
def test_save_and_open_keeps_models_layers_and_stickers(full, tmp_path, stl):
    scene, b, m, _sb, sm = full
    scene.add_layer("Street", color=(10, 20, 30))
    scene.move_to_layer([b.id], [], "Street")
    scene.set_layer_locked("Street", True)
    scene.set_current_layer("Street")
    scene.set_model_color(m.id, (200, 0, 0))
    _nb, (copy_id,) = scene.copy_items([], [m.id], 0, 10)
    scene.rotate_items([], [copy_id], 30)
    path = tmp_path / f"job{PROJECT_EXT}"
    scene.save(path)
    stl.unlink()  # the project keeps its own copy of the geometry

    again = Project.open(path)

    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read("project.json"))["version"] == 3
        assert sum(n.endswith(".npz") for n in z.namelist()) == 1  # the copy shares its geometry
    assert [(x.name, x.color, x.locked) for x in again.layers] == [("0", (120, 120, 120), False),
                                                                    ("Street", (10, 20, 30), True)]
    assert again.current_layer == "Street" and again.building(b.id).layer == "Street"
    a, c = again.model(m.id), again.model(copy_id)
    assert (a.name, a.color, c.name) == ("box", (200, 0, 0), "box copy")
    assert c.matrix == pytest.approx(scene.model(copy_id).matrix)
    assert c.parts[0] is a.parts[0]
    assert a.parts[0].vertices == pytest.approx(m.parts[0].vertices)
    logos = [st for st in again.stickers if st.name == "logo"]
    assert {st.model_id for st in logos} == {m.id, copy_id}
    assert all(area(st) == pytest.approx(area(sm), rel=1e-3) for st in logos)


def _old_project(path, source, buildings, stickers):
    doc = {"version": 2, "source": str(source), "title": "", "up_axis": "auto", "bin_layout": "auto",
           "offset": [0, 0, 0], "outline_params": {}, "buildings": buildings, "built_3d": False,
           "colors": {}, "textures": {}, "building_textures": {}, "stickers": stickers}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("project.json", json.dumps(doc))
        if stickers:
            from PIL import Image
            import io
            buf = io.BytesIO()
            Image.fromarray(red()).save(buf, format="PNG")
            z.writestr("images/sticker_0.png", buf.getvalue())


def test_an_old_project_on_a_mesh_file_opens_with_that_mesh_as_a_model(tmp_path):
    obj = box_file(tmp_path, ".obj", centre=(50, 7, 3))  # loads Z-up, centred at (50, 7, 3)
    old = tmp_path / "old.vynl"
    _old_project(old, obj,
                 buildings=[{"id": 1, "wkt": box(0, 0, 10, 6).wkt, "base_z": 0.0, "roof_z": 8.0}],
                 stickers=[{"name": "logo", "file": "images/sticker_0.png", "center": [51, 7, 3],
                            "normal": [1, 0, 0], "width": 1.0, "height": 0.5, "rotation": 0, "opacity": 1,
                            "building_id": None}])

    prj = Project.open(old)

    assert prj.data is None and len(prj.models) == 1
    m = prj.models[0]
    assert m.matrix == pytest.approx(np.eye(4)) and m.name == "box"
    lo, hi = m.bounds()
    assert lo == pytest.approx([49, 5, 0]) and hi == pytest.approx([51, 9, 6])  # its original place
    assert prj.buildings[0].layer == DEFAULT_LAYER
    st = prj.stickers[0]
    assert st.model_id == m.id and area(st) == pytest.approx(0.5, rel=1e-3)


def test_an_old_project_on_a_point_cloud_keeps_just_its_buildings(tmp_path):
    xyz = tmp_path / "scan.xyz"
    xyz.write_text("0 0 0\n1 1 1\n2 2 2\n")
    old = tmp_path / "old.vynl"
    _old_project(old, xyz, buildings=[{"id": 4, "wkt": box(0, 0, 10, 6).wkt, "base_z": 1.0, "roof_z": 9.0}],
                 stickers=[])

    prj = Project.open(old)

    assert prj.data is None and prj.models == []
    assert [b.id for b in prj.buildings] == [4] and prj.buildings[0].layer == DEFAULT_LAYER
    assert any(o.building_ids is not None for o in prj.model_objects())  # shown as blocks
