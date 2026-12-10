"""Everything turns (turning.py): models and groups of models tilt round the red and green axes as well as the blue,
buildings stay upright, a dimension turns on its own, text labels go with what they point at, and the scan turns
round its middle; each is one undo step."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import turning
from postterra_sketchmapper.loaders import MeshPart, PointCloud
from postterra_sketchmapper.project import Project, Sticker


def _cube_model(prj, lo=(0.0, 0.0, 0.0), size=1.0):
    v = np.array([[x, y, z] for z in (0, size) for y in (0, size) for x in (0, size)], float) + lo
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    return prj._add_geo_model("Cube", [MeshPart(vertices=v, faces=f, name="cube")], "solid")


def test_a_model_tilts_round_the_red_axis_in_one_undo_step():
    prj = Project()
    m = _cube_model(prj)
    undo = len(prj._undo)
    turning.turn_items(prj, [], [m.id], 90.0, "x", centre=(0.0, 0.0, 0.0))
    lo, hi = prj.model(m.id).bounds()
    assert np.allclose(lo, (0, -1, 0)) and np.allclose(hi, (1, 0, 1))
    assert len(prj._undo) == undo + 1
    prj.undo()
    lo, hi = prj.model(m.id).bounds()
    assert np.allclose(lo, (0, 0, 0)) and np.allclose(hi, (1, 1, 1))


def test_a_model_tilts_round_the_green_axis():
    prj = Project()
    m = _cube_model(prj)
    turning.turn_items(prj, [], [m.id], 90.0, "y", centre=(0.0, 0.0, 0.0))
    lo, hi = prj.model(m.id).bounds()
    assert np.allclose(lo, (0, 0, -1)) and np.allclose(hi, (1, 1, 0))


def test_a_tilted_model_takes_its_stickers_with_it():
    prj = Project()
    m = _cube_model(prj)
    prj.stickers.append(Sticker(name="logo", image=np.zeros((4, 4, 4), np.uint8), center=np.array([0.5, 0.0, 0.5]),
                                normal=np.array([0.0, -1.0, 0.0]), width=0.2, height=0.2, model_id=m.id))
    turning.turn_items(prj, [], [m.id], 90.0, "x", centre=(0.0, 0.0, 0.0))
    st = prj.stickers[0]
    assert np.allclose(st.center, (0.5, -0.5, 0.0)) and np.allclose(st.normal, (0, 0, -1))


def test_buildings_stay_upright():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    m = _cube_model(prj, lo=(10, 0, 0))
    undo = len(prj._undo)
    with pytest.raises(ValueError, match="upright"):
        turning.turn_items(prj, [b.id], [m.id], 30.0, "x")
    assert len(prj._undo) == undo and np.allclose(prj.model(m.id).bounds()[0], (10, 0, 0))


def test_round_the_blue_axis_is_the_usual_rotate():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 2), 3.0, base_z=0.0)
    turning.turn_items(prj, [b.id], [], 90.0, "z", centre=(0.0, 0.0, 0.0))
    assert np.allclose(prj.building(b.id).polygon.bounds, (-2, 0, 0, 4))


def test_a_free_dimension_turns_round_its_middle():
    prj = Project()
    i = prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0))
    undo = len(prj._undo)
    turning.turn_dimension(prj, i, 90.0)
    d = prj.dimensions[i]
    assert np.allclose(d["a"], (5, -5, 0)) and np.allclose(d["b"], (5, 5, 0)) and np.allclose(d["offset"], (1, 0, 0))
    assert len(prj._undo) == undo + 1


def test_a_text_label_goes_with_the_building_it_points_at():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    on = prj.add_annotation("Door", (10.0, 3.0, 1.0))  # on the east wall
    off = prj.add_annotation("Tree", (30.0, 3.0, 0.0))
    prj.rotate_items([b.id], [], 90.0, origin=(5.0, 3.0))
    assert np.allclose(prj.annotations[on]["point"], (5, 8, 1))
    assert np.allclose(prj.annotations[off]["point"], (30, 3, 0))
    prj.move_items([b.id], [], 1.0, 0.0)
    assert np.allclose(prj.annotations[on]["point"], (6, 8, 1))


def test_the_scan_turns_round_its_middle_and_undo_turns_it_back():
    prj = Project()
    prj.set_data(PointCloud(points=np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 2.0]])), "scan.las")
    undo = len(prj._undo)
    turning.turn_scan(prj, 90.0)
    assert np.allclose(prj.points_data.points, [[5, -5, 1], [5, 5, 2]])
    assert len(prj._undo) == undo + 1
    prj.undo()
    assert np.allclose(prj.points_data.points, [[0, 0, 1], [10, 0, 2]])
    prj.redo()
    assert np.allclose(prj.points_data.points, [[5, -5, 1], [5, 5, 2]])


def test_a_mesh_scan_turns_too():
    from postterra_sketchmapper.loaders import MeshModel

    v = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 2.0, 0.0]])
    prj = Project()
    prj.set_data(MeshModel(parts=[MeshPart(vertices=v, faces=np.array([[0, 1, 2]]), name="ground")]), "scan.obj")
    turning.turn_scan(prj, 180.0)
    V, _F = prj.mesh_data.combined()
    assert np.allclose(V, [[10, 2, 0], [0, 2, 0], [0, 0, 0]])
