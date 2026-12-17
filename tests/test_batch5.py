"""Section box, cutting with a plane, loose pieces, 3D Text changed later, templates, north: the parts without a window."""
import json

import numpy as np
import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import batch5 as b5
from postterra_sketchmapper import panel_data, solid_ops
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project


def cube(lo, size=1.0):
    P, F = b5.half_space(np.array([[0, 0, 0], [1, 1, 1.0]]), [0, 0, 0], [0, 0, 1])
    V = np.array([[x, y, z] for z in (0, 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], float)
    return V * size + np.asarray(lo, float), F


def volume(prj, kind, i):
    m = solid_ops.mesh_of_building(prj.building(i)) if kind == "b" else solid_ops.mesh_of_model(prj.model(i))
    assert solid_ops._closed(m[0], m[1])
    return abs(solid_ops._volume(m))


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def test_a_face_of_the_box_never_passes_the_other():
    box = b5.box_round([0, 0, 0], [10, 8, 6], margin=0)
    moved = b5.move_face(box, 1, -100)
    assert moved["hi"][0] - moved["lo"][0] == pytest.approx(b5.MIN_SIDE)
    assert b5.move_face(box, 4, -2)["lo"][2] == pytest.approx(box["lo"][2] + 2)


def test_only_faces_inside_the_model_cut_and_the_deepest_come_first():
    box = {"lo": [2, -1, -1], "hi": [11, 5, 9], "on": True}
    planes = b5.box_planes(box, [0, 0, 0], [10, 8, 6])
    assert [p["id"] for p in planes] == [-4, -1]  # high y is 3 m in, low x is 2 m in
    assert planes[1]["normal"] == [1, 0, 0]
    assert len(b5.box_planes(box, [0, 0, 0], [10, 8, 6], room=1)) == 1


def test_a_building_cut_in_two_keeps_its_volume(prj):
    b = prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    bid = getattr(b, "id", b)
    steps = len(prj._undo)
    out = b5.split_by_plane(prj, {bid}, set(), [4, 0, 0], [1, 0, 0])
    assert len(prj._undo) == steps + 1
    assert sorted(volume(prj, "b", i) for i in out["buildings"]) == pytest.approx([192, 288])
    prj.undo()
    assert len(prj.buildings) == 1 and volume(prj, "b", bid) == pytest.approx(480)


def test_a_u_shaped_building_cut_across_its_arms_gives_three(prj):
    b = prj.add_building(Polygon([(0, 0), (9, 0), (9, 9), (6, 9), (6, 3), (3, 3), (3, 9), (0, 9)]), 4.0)
    out = b5.split_by_plane(prj, {getattr(b, "id", b)}, set(), [0, 6, 0], [0, 1, 0])
    assert len(out["buildings"]) == 3 and len(prj.buildings) == 3


def test_a_level_cut_and_a_cut_that_misses(prj):
    b = prj.add_building(Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]), 6.0)
    bid = getattr(b, "id", b)
    with pytest.raises(ValueError):
        b5.split_by_plane(prj, {bid}, set(), [40, 0, 0], [1, 0, 0])
    out = b5.split_by_plane(prj, {bid}, set(), [0, 0, 2], [0, 0, 1])
    parts = [("b", i) for i in out["buildings"]] + [("m", i) for i in out["models"]]
    assert sorted(volume(prj, *p) for p in parts) == pytest.approx([32, 64])


def test_a_model_cut_at_a_slope(prj):
    V, F = cube([0, 0, 0], 2.0)
    m = prj._add_geo_model("Box", [MeshPart(vertices=V, faces=F, color=(10, 20, 30), name="box")], "test")
    out = b5.split_by_plane(prj, set(), {m.id}, [1, 1, 1], [1, 0, 1])
    assert len(out["models"]) == 2 and m.id in out["models"]
    assert [volume(prj, "m", i) for i in out["models"]] == pytest.approx([4, 4])


def test_loose_parts_come_apart(prj):
    (A, F), (B, _f) = cube([0, 0, 0]), cube([3, 0, 0])
    m = prj._add_geo_model("Two", [MeshPart(vertices=np.vstack([A, B]), faces=np.vstack([F, F + 8]), color=(9, 9, 9),
                                            name="two")], "test")
    out = b5.split_into_pieces(prj, set(), {m.id})
    assert len(out["models"]) == 2
    assert sorted(prj.model(i).bounds()[0][0] if hasattr(prj.model(i), "bounds") else
                  prj.model(i).world_mesh()[0][:, 0].min() for i in out["models"]) == pytest.approx([0, 3])
    with pytest.raises(ValueError):
        b5.split_into_pieces(prj, set(), {out["models"][0]})


def test_north_goes_there_and_back():
    for a in (0, 30, 90, 200, 359):
        d = b5.north_direction((-a) % 360)
        assert b5.north_from_direction(*d) == pytest.approx((-a) % 360, abs=1e-6)
    assert b5.north_from_direction(1, 0) == pytest.approx(270)


def test_a_damaged_file_cannot_bring_in_nonsense():
    assert b5.clean_box({"lo": [0, 0, 0], "hi": [1, 1, float("nan")]}) is None
    assert b5.clean_box({"lo": [0, 0, 0], "hi": [-1, 1, 1]}) is None and b5.clean_box("x") is None
    assert b5.clean_texts({"m1": {"text": "A"}, "x": 3}) == {}
    got = panel_data.clean({"section_box": {"lo": [0, 0, 0], "hi": [1, 2, 3], "on": False}, "north": 30,
                            "texts": {"m1": 4}})
    assert got == {"section_box": {"lo": [0.0, 0.0, 0.0], "hi": [1.0, 2.0, 3.0], "on": False}, "north": 30.0}
    json.dumps(got)


def test_template_names(tmp_path):
    assert b5.template_file(tmp_path, 'Shop: "two" floors').name == "Shop two floors.ptsm"
    with pytest.raises(ValueError):
        b5.template_file(tmp_path, " .. ")
