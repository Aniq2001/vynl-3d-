"""Save as SketchUp (.skp) without Trimble's SDK: skp_save writes SketchUp 2017 files through OpenSKP's writer,
behind the "skp_open" switch (the SDK writer is still used when the SDK is set up)."""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from shapely.geometry import Polygon, box as rect

sys.path.insert(0, str(Path(__file__).parent))

from skp_helpers import header_version, model_area, model_box, textured_part  # noqa: E402

from postterra_sketchmapper import features, skp, skp_open, skp_save  # noqa: E402
from postterra_sketchmapper.export import SceneObject, base_rgba  # noqa: E402
from postterra_sketchmapper.project import Project  # noqa: E402
from postterra_sketchmapper.third_party.openskp.model import SkpFile  # noqa: E402

IMAGE = (np.arange(32, dtype=np.uint8).reshape(2, 4, 4) * 7 + 3)  # 2 x 4 RGBA, every byte different


@pytest.fixture
def on(monkeypatch):
    """The switch on and no SketchUp SDK: saving goes through OpenSKP."""
    monkeypatch.setenv("POSTTERRA_FEATURES", "skp_open")
    monkeypatch.setattr(skp, "status", lambda: (False, ""))
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)


@pytest.fixture
def off(monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "skp_open", False)


def fail(*a, **k):
    raise AssertionError("must not be called")


# ---------------------------------------------------------------- scene items
def box_object(name, size, color=(180, 90, 40), at=(0.0, 0.0, 0.0)):
    """A closed box from *at* to *at* + *size* (metres): 8 corners, 12 triangles facing out."""
    sx, sy, sz = size
    v = np.array([[x, y, z] for z in (0, sz) for y in (0, sy) for x in (0, sx)], float) + np.asarray(at, float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    faces = [[a, b, c] for a, b, c, _d in quads] + [[a, c, d] for a, _b, c, d in quads]
    return SceneObject(name=name, vertices=v, faces=np.array(faces, np.int64), color=color)


def textured_quad(name):
    """A wall 1 x 1 m (facing -Y), corner u/v (0,0) (2,0) (2,1) (0,1), the 2 x 4 RGBA image."""
    v = np.array([[5, 0, 0], [6, 0, 0], [6, 0, 1], [5, 0, 1]], float)
    uv = np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float)
    return SceneObject(name=name, vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]], np.int64), uv=uv,
                       image=IMAGE.copy(), color=(255, 255, 255))


def soup(triangles, name="Odd", textured=True):
    """One item from loose triangles: each a list of three (point, uv) corners, every corner its own vertex."""
    pts = [p for t in triangles for p, _uv in t]
    uvs = [uv for t in triangles for _p, uv in t]
    return SceneObject(name=name, vertices=np.array(pts, float),
                       faces=np.arange(len(pts), dtype=np.int64).reshape(-1, 3),
                       uv=np.array(uvs, float) if textured else None, image=IMAGE.copy() if textured else None,
                       color=(200, 200, 200))


def grid(z, skip=(), size=3):
    """Unit squares of a size x size grid at height z (squares named by their lower-left corner left out), two
    triangles each facing up, u/v = x/y."""
    tris = []
    for x in range(size):
        for y in range(size):
            if (x, y) in skip:
                continue
            a, b, c, d = (x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)
            for t in ((a, b, c), (a, c, d)):
                tris.append([((px, py, z), (px, py)) for px, py in t])
    return tris


def area(o) -> float:
    t = np.asarray(o.vertices, float)[np.asarray(o.faces, np.int64).reshape(-1, 3)]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def objects_box(objs):
    v = np.vstack([np.asarray(o.vertices, float) for o in objs])
    return v.min(axis=0), v.max(axis=0)


def definition_of(model, name):
    found = [i for i in model.root.instances if i.name == name]
    assert len(found) == 1
    return model.definitions[found[0].ref_idx]


@pytest.fixture
def saved(on, tmp_path):
    objs = [box_object("Box", (2, 3, 4)), textured_quad("Wall")]
    path = tmp_path / "d.skp"
    skp_save.save(objs, path)
    return objs, path


@pytest.fixture
def design():
    """The three buildings of tests/test_map_formats.py's design (an L and one with a courtyard among them)."""
    prj = Project()
    prj.new_scene()
    prj.add_building(rect(0, 0, 20, 12), 10.0)
    prj.add_building(Polygon([(30, 0), (50, 0), (50, 20), (40, 20), (40, 10), (30, 10)]), 6.0)
    prj.add_building(rect(0, 30, 40, 60).difference(rect(10, 40, 30, 50)), 14.0)  # a courtyard
    return prj


# ---------------------------------------------------------------- the file
def test_a_saved_design_opens_again_with_the_same_area_and_box(saved):
    objs, path = saved
    assert header_version(path).startswith("{17.")
    m = skp_open.load(path)
    assert model_area(m) == pytest.approx(sum(area(o) for o in objs), rel=1e-6)
    lo, hi = model_box(m)
    want_lo, want_hi = objects_box(objs)
    assert np.allclose(lo, want_lo, atol=1e-6) and np.allclose(hi, want_hi, atol=1e-6)


def test_materials_survive(saved):
    objs, path = saved
    parts = {p.name: p for p in skp_open.load(path).parts}
    assert set(parts) == {"Box_0", "Wall_1"} and parts["Box_0"].color == base_rgba(objs[0])[:3]


def test_flat_sides_become_single_faces_and_each_item_is_one_named_group(saved):
    _objs, path = saved
    model = SkpFile.open(path).parse()
    assert sorted(i.name for i in model.root.instances) == ["Box", "Wall"]
    assert len(definition_of(model, "Box").faces) == 6  # 12 triangles, 6 faces
    assert len(definition_of(model, "Wall").faces) == 1  # two triangles on one texture map
    assert not model.root.faces  # nothing loose outside the groups


def test_textures_and_their_placement_survive(saved):
    objs, path = saved
    quad = objs[1]
    m = skp_open.load(path)
    part = textured_part(m)
    assert np.array_equal(part.image, IMAGE)
    corners = np.asarray(part.vertices, float) + np.asarray(m.offset, float)
    assert len(corners) >= 3
    for p, uv in zip(corners, part.uv):
        k = np.flatnonzero(np.linalg.norm(quad.vertices - p, axis=1) < 1e-6)
        assert len(k) == 1, p
        assert np.allclose(uv, quad.uv[k[0]], atol=1e-6), (p, uv, quad.uv[k[0]])


def test_awkward_surfaces_still_save_with_the_same_area(on, tmp_path):
    flat = [((0, 0, 0), (0, 0)), ((1, 0, 0), (1, 0)), ((2, 0, 0), (2, 0))]  # no area
    bow_tie = [[((0, 0, 2), (0, 0)), ((1, 0, 2), (1, 0)), ((1, 1, 2), (1, 1))],  # touch at (1, 1) only
               [((1, 1, 2), (1, 1)), ((2, 1, 2), (2, 1)), ((2, 2, 2), (2, 2))]]
    pinched = grid(4, skip={(1, 1), (0, 0)})  # one flat piece whose outline touches itself at (1, 1)
    seam = [[((0, 0, 6), (0, 0)), ((1, 0, 6), (1, 0)), ((1, 1, 6), (1, 1))],  # one plane, two texture maps
            [((0, 0, 6), (0, 0)), ((1, 1, 6), (2, 2)), ((0, 1, 6), (0, 2))]]
    good = soup(bow_tie + pinched + seam)
    o = soup([flat] + bow_tie + pinched + seam)
    path = tmp_path / "odd.skp"
    skp_save.save([o], path)
    assert model_area(skp_open.load(path)) == pytest.approx(area(good), rel=1e-6)
    model = SkpFile.open(path).parse()
    assert len(definition_of(model, "Odd").faces) == 2 + 14 + 2  # the pinched piece triangle by triangle


def test_textured_triangles_whose_uv_have_no_area_still_save(on, tmp_path):
    one_texel = [[((0, 0, 0), (0.5, 0.5)), ((1, 0, 0), (0.5, 0.5)), ((1, 1, 0), (0.5, 0.5))]]
    on_a_line = [[((0, 0, 0), (0, 0)), ((1, 1, 0), (1, 1)), ((0, 1, 0), (2, 2))]]  # collinear u/v
    patch = [[((0, 0, 2), (0.3, 0.3)), ((1, 0, 2), (0.3, 0.3)), ((1, 1, 2), (0.3, 0.3))],  # a flat patch on one texel
             [((0, 0, 2), (0.3, 0.3)), ((1, 1, 2), (0.3, 0.3)), ((0, 1, 2), (0.3, 0.3))]]
    o = soup(one_texel + on_a_line + patch + grid(4, size=1), name="Atlas")
    path = tmp_path / "atlas.skp"
    skp_save.save([o], path)
    m = skp_open.load(path)
    assert model_area(m) == pytest.approx(area(o), rel=1e-6)
    assert np.array_equal(textured_part(m).image, IMAGE)  # all of it in the textured material
    assert len(definition_of(SkpFile.open(path).parse(), "Atlas").faces) == 1 + 1 + 1 + 1

    alone = tmp_path / "dot.skp"
    skp_save.save([soup(one_texel, name="Dot")], alone)
    assert [i.name for i in SkpFile.open(alone).parse().root.instances] == ["Dot"]
    assert model_area(skp_open.load(alone)) == pytest.approx(0.5, rel=1e-6)


def test_a_flat_ring_becomes_one_face_with_a_hole(on, tmp_path):
    ring = soup(grid(0, skip={(1, 1)}), name="Ring", textured=False)
    path = tmp_path / "ring.skp"
    skp_save.save([ring], path)
    faces = list(definition_of(SkpFile.open(path).parse(), "Ring").faces.values())
    assert len(faces) == 1 and len(faces[0].loops) == 2
    assert model_area(skp_open.load(path)) == pytest.approx(8.0, rel=1e-9)


def test_a_t_junction_inside_a_flat_area_leaves_no_sliver_hole(on, tmp_path):
    # the centre square of a 3 x 3 grid: one side of its diagonal (1,1)-(2,2) is cut at (1.37, 1.37), the other not,
    # so its outline has a loop with no area; turned and moved 12 fixed ways (float noise gives that loop either sign)
    square = [t for t in grid(0, skip={(1, 1)})]
    corners = [((1, 1), (2, 1), (2, 2)), ((1, 1), (1.37, 1.37), (1, 2)), ((1.37, 1.37), (2, 2), (1, 2))]
    square += [[((x, y, 0), (x, y)) for x, y in t] for t in corners]
    rng = np.random.default_rng(1)
    for k in range(12):
        q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
        q[:, 0] *= np.sign(np.linalg.det(q))  # a turn, not a mirror
        shift = rng.uniform(-50, 50, 3)
        o = soup([[(q @ np.asarray(p, float) + shift, uv) for p, uv in t] for t in square], name="T", textured=False)
        path = tmp_path / f"t{k}.skp"
        skp_save.save([o], path)
        faces = list(definition_of(SkpFile.open(path).parse(), "T").faces.values())
        assert [len(f.loops) for f in faces] == [1], k  # one face, its outline only
        assert model_area(skp_open.load(path)) == pytest.approx(9.0, rel=1e-9), k


def test_items_with_the_same_name_stay_apart(on, tmp_path):
    objs = [box_object("Wall", (1, 1, 1), color=(255, 0, 0)), box_object("Wall", (1, 1, 1), (0, 0, 255), (3, 0, 0))]
    path = tmp_path / "walls.skp"
    skp_save.save(objs, path)
    model = SkpFile.open(path).parse()
    assert [i.name for i in model.root.instances] == ["Wall", "Wall"]
    parts = {p.name: p for p in skp_open.load(path).parts}
    assert set(parts) == {"Wall_0", "Wall_1"}
    assert parts["Wall_0"].color == (255, 0, 0) and parts["Wall_1"].color == (0, 0, 255)


def test_items_without_triangles_are_left_out_and_unnamed_ones_get_a_name(on, tmp_path):
    empty = SceneObject(name="Empty", vertices=np.zeros((0, 3)), faces=np.zeros((0, 3), np.int64))
    path = tmp_path / "e.skp"
    skp_save.save([empty, box_object("", (1, 1, 1))], path)
    assert [i.name for i in SkpFile.open(path).parse().root.instances] == ["Surface 2"]


def test_see_through_items_keep_their_opacity(on, tmp_path):
    glass = box_object("Glass", (1, 1, 1), color=(120, 200, 255))
    glass.opacity = 0.4
    path = tmp_path / "glass.skp"
    skp_save.save([glass], path)
    mats = {m.name: m for m in SkpFile.open(path).parse().materials}
    assert mats["Glass_0"].transparency == pytest.approx(0.4)


def test_the_offset_is_added(on, tmp_path):
    box = box_object("Box", (2, 3, 4))
    path = tmp_path / "far.skp"
    skp_save.save([box], path, offset=(10.0, 20.0, 0.0))
    assert np.allclose(model_box(skp_open.load(path))[0], np.min(box.vertices, 0) + [10, 20, 0], atol=1e-6)


# ---------------------------------------------------------------- the switch
def test_export_skp_uses_the_sdk_when_it_is_set_up_else_openskp(on, monkeypatch, tmp_path):
    box = box_object("Box", (1, 1, 1))
    calls = []
    monkeypatch.setattr(skp_save, "save", lambda *a: calls.append(a))
    skp.export_skp([box], tmp_path / "a.skp", (1.0, 2.0, 3.0))
    assert len(calls) == 1 and calls[0][0][0] is box and calls[0][1:] == (tmp_path / "a.skp", (1.0, 2.0, 3.0))

    class Sdk(Exception):
        pass

    def sdk():
        raise Sdk()

    monkeypatch.setattr(skp, "status", lambda: (True, "SketchUp SDK found"))
    monkeypatch.setattr(skp, "_api", sdk)
    with pytest.raises(Sdk):
        skp.export_skp([box], tmp_path / "b.skp")
    assert len(calls) == 1


def test_switch_off_saving_still_needs_the_sdk(off, monkeypatch, tmp_path):
    monkeypatch.setattr(skp, "find_dll", lambda: None)
    monkeypatch.setattr(skp, "_api_instance", None)
    monkeypatch.setattr(skp, "status", lambda: (False, "Needs the SketchUp C SDK."))
    monkeypatch.setattr(skp_save, "save", fail)
    with pytest.raises(skp.SketchUpUnavailable):
        skp.export_skp([box_object("Box", (1, 1, 1))], tmp_path / "x.skp")


def test_a_project_saves_as_skp_without_the_sdk(on, design, tmp_path):
    start = time.perf_counter()
    design.export_3d(tmp_path / "d.skp")
    took = time.perf_counter() - start
    m = skp.load_skp(tmp_path / "d.skp")
    assert model_area(m) == pytest.approx(sum(area(o) for o in design.scene_objects()), rel=1e-6)
    assert took < 10.0


# ---------------------------------------------------------------- a save that fails keeps the old file
def test_a_failed_save_keeps_the_old_file(on, tmp_path, monkeypatch):
    path = tmp_path / "design.skp"
    path.write_bytes(b"the old design")
    real = Path.write_bytes

    def disk_full(self, data):
        real(self, data[:len(data) // 2])
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(Path, "write_bytes", disk_full)
    with pytest.raises(OSError, match="No space"):
        skp_save.save([box_object("Box", (1, 1, 1))], path)
    monkeypatch.setattr(Path, "write_bytes", real)
    assert path.read_bytes() == b"the old design"
    assert [p.name for p in tmp_path.iterdir()] == ["design.skp"]  # nothing left beside it
    skp_save.save([box_object("Box", (1, 1, 1))], path)  # a save that works replaces it
    assert model_area(skp.load_skp(path)) == pytest.approx(6.0, rel=1e-9)
    assert [p.name for p in tmp_path.iterdir()] == ["design.skp"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows refuses to replace a read-only file; others don't")
def test_a_read_only_old_file_stays_and_nothing_is_left_beside_it(on, tmp_path):
    path = tmp_path / "locked.skp"
    path.write_bytes(b"the old design")
    path.chmod(0o444)
    try:
        with pytest.raises(PermissionError):
            skp_save.save([box_object("Box", (1, 1, 1))], path)
        assert path.read_bytes() == b"the old design" and [p.name for p in tmp_path.iterdir()] == ["locked.skp"]
    finally:
        path.chmod(0o644)


class FakeSdk:
    """Trimble's SDK writer standing in: SUModelSaveToFile writes to the path it is given, then fails when *fails*."""

    def __init__(self, fails):
        self.fails = fails
        self.lib = SimpleNamespace(SUModelRelease=lambda *a: None)

    def __call__(self, name, *args):
        if name == "SUModelSaveToFile":
            Path(args[1].decode("utf-8")).write_bytes(b"half a file" if self.fails else b"the new design")
            if self.fails:
                raise skp.SketchUpError("SketchUp could not save the file (error 7).")


def test_a_failed_sdk_save_keeps_the_old_file(on, tmp_path, monkeypatch):
    monkeypatch.setattr(skp, "status", lambda: (True, "SketchUp SDK found"))
    path = tmp_path / "design.skp"
    path.write_bytes(b"the old design")
    monkeypatch.setattr(skp, "_api", lambda: FakeSdk(fails=True))
    with pytest.raises(skp.SketchUpError):
        skp.export_skp([], path)
    assert path.read_bytes() == b"the old design" and [p.name for p in tmp_path.iterdir()] == ["design.skp"]
    monkeypatch.setattr(skp, "_api", lambda: FakeSdk(fails=False))
    skp.export_skp([], path)
    assert path.read_bytes() == b"the new design" and [p.name for p in tmp_path.iterdir()] == ["design.skp"]


# ---------------------------------------------------------------- a big design says how long saving takes
BIG_LABEL = "Saving SKP: 4,000,000 triangles, about 2 minutes and 6 GB of memory…"


def models(*triangles):
    """A project standing in, with models of so many triangles."""
    return SimpleNamespace(models=[SimpleNamespace(triangles=t) for t in triangles], source="")


def test_a_big_design_says_how_long_saving_as_skp_takes():
    assert skp_save.busy_label("Saving SKP…", models(600_000, 399_999)) == "Saving SKP…"
    assert skp_save.busy_label("Saving SKP…", models(3_000_000, 1_000_000)) == BIG_LABEL
    assert skp_save.busy_label("Exporting…", models(1_000_000)) == ("Exporting: 1,000,000 triangles, about 1 minute "
                                                                    "and 2 GB of memory…")


def test_save_as_and_export_say_it_while_they_save(on, monkeypatch, tmp_path):
    from PySide6 import QtWidgets

    from postterra_sketchmapper.ui import save_as
    from postterra_sketchmapper.ui.cadtools import CadTools

    labels = []
    win = SimpleNamespace(sketchup_ready_or_explain=lambda: True, error=fail, project=models(4_000_000),
                          run_task=lambda label, fn, done: labels.append(label), is_presenting=False,
                          georef=SimpleNamespace(isChecked=lambda: False))
    save_as.save_as(win, tmp_path / "big.skp")
    save_as.save_as(win, tmp_path / "big.obj")
    assert labels == [BIG_LABEL, "Saving OBJ…"]
    labels.clear()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(tmp_path / "big.skp"), "SketchUp (*.skp)")))
    CadTools.export_model_dialog(win)
    CadTools.export_all(win, {"folder": str(tmp_path), "name": "big", "kinds": [".obj", ".skp"]})
    CadTools.export_all(win, {"folder": str(tmp_path), "name": "big", "kinds": [".obj"]})
    big = "Exporting: 4,000,000 triangles, about 2 minutes and 6 GB of memory…"
    assert labels == [big, big, "Exporting…"]


def test_saving_skp_no_longer_asks_for_the_sdk(on):
    from postterra_sketchmapper.ui.maptools import MapTools

    host = SimpleNamespace(show_sketchup_setup=fail)
    assert MapTools.sketchup_ready_or_explain(host) is True
