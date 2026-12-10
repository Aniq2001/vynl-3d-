"""Dimensions that stay in the model (dimensions.py, Project.dimensions): the line, its extension lines and ticks, its
label, one undo step each, saved in the project file, and they go with the building or model they measure."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import dimensions as dm
from postterra_sketchmapper.project import Project


def test_offset_is_square_to_the_line():
    a, b = np.array([0.0, 0.0, 0.0]), np.array([10.0, 0.0, 0.0])
    assert np.allclose(dm.offset_towards(a, b, np.array([3.0, 2.0, 0.0])), (0.0, 2.0, 0.0))
    assert np.allclose(dm.offset_towards(a, b, np.array([7.0, 0.0, -1.5])), (0.0, 0.0, -1.5))
    assert np.allclose(dm.offset_towards(a, b, np.array([4.0, 0.0, 0.0])), (0.0, 0.0, 0.0))


def test_geometry_has_line_extensions_and_ticks():
    d = dm.make_dimension((0, 0, 0), (10, 0, 0), (0, 2, 0))
    pts, segs = dm.dimension_geometry(d)
    lines = [(tuple(np.round(pts[i], 6)), tuple(np.round(pts[j], 6))) for i, j in segs]
    assert ((0.0, 2.0, 0.0), (10.0, 2.0, 0.0)) in lines  # the dimension line
    assert ((0.0, 0.0, 0.0), (0.0, 2.1, 0.0)) in lines  # an extension line, a little past the dimension line
    assert ((10.0, 0.0, 0.0), (10.0, 2.1, 0.0)) in lines
    assert len(segs) == 5  # line, two extension lines, two ticks
    tick = [s for s in lines if s not in (((0.0, 2.0, 0.0), (10.0, 2.0, 0.0)),
                                          ((0.0, 0.0, 0.0), (0.0, 2.1, 0.0)), ((10.0, 0.0, 0.0), (10.0, 2.1, 0.0)))]
    for p, q in tick:  # 45° in the plane of the line and its offset
        v = np.subtract(q, p)
        assert abs(abs(v[0]) - abs(v[1])) < 1e-9 and v[2] == 0
        assert 0.05 - 1e-9 <= np.linalg.norm(v) <= 0.4 + 1e-9


def test_text_with_length_placeholder():
    d = dm.make_dimension((0, 0, 0), (12.345, 0, 0), (0, 1, 0))
    assert dm.dimension_text(d) == "12.35 m"
    assert dm.dimension_text(dict(d, text="Hall <>")) == "Hall 12.35 m"
    assert dm.dimension_text(dict(d, text="Gate")) == "Gate"
    assert dm.dimension_text(d, unit_m=0.3048, unit_name="ft", decimals=1) == "40.5 ft"


def test_add_dimension_is_one_undo_step():
    prj = Project()
    undo = len(prj._undo)
    i = prj.add_dimension((0, 0, 0), (5, 0, 0), (0, 1, 0))
    assert i == 0 and len(prj.dimensions) == 1 and len(prj._undo) == undo + 1
    prj.set_dimension_text(0, "Wall <>")
    assert prj.dimensions[0]["text"] == "Wall <>" and len(prj._undo) == undo + 2
    prj.undo()
    prj.undo()
    assert prj.dimensions == []
    prj.redo()
    assert len(prj.dimensions) == 1


def test_dimensions_round_trip_in_the_project_file(tmp_path):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    prj.add_dimension((0, 0, 0), (10, 0, 0), (0, -1, 0), owner=["b", b.id], text="Front <>")
    path = tmp_path / "dims.ptsm"
    prj.save(path)
    back = Project.open(path)
    assert back.dimensions == [{"a": [0.0, 0.0, 0.0], "b": [10.0, 0.0, 0.0], "offset": [0.0, -1.0, 0.0],
                                "owner": ["b", b.id], "text": "Front <>"}]


def test_old_project_without_dimensions_opens(tmp_path):
    import json
    import zipfile

    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    path = tmp_path / "old.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:  # take the key out, as a file from before dimensions
        names = {n: z.read(n) for n in z.namelist()}
    key = next(n for n in names if n.endswith(".json"))
    doc = json.loads(names[key])
    doc.pop("dimensions", None)
    names[key] = json.dumps(doc).encode()
    with zipfile.ZipFile(path, "w") as z:
        for n, data in names.items():
            z.writestr(n, data)
    assert Project.open(path).dimensions == []


def test_owner_is_found_from_the_surface():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    assert dm.owner_of(prj, (0, 0, 1.0), (10, 0, 2.0)) == ["b", b.id]  # both on its front wall
    assert dm.owner_of(prj, (0, 0, 1.0), (20, 0, 0.0)) is None  # one end on the ground


def test_owned_dimension_moves_and_turns_with_its_building():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    prj.add_dimension((0, 0, 3), (10, 0, 3), (0, -1, 0), owner=["b", b.id])
    prj.add_dimension((0, -5, 0), (10, -5, 0), (0, -1, 0))  # on the ground: stays
    prj.move_items([b.id], [], 5.0, 2.0)
    d, free = prj.dimensions
    assert np.allclose(d["a"], (5, 2, 3)) and np.allclose(d["b"], (15, 2, 3))
    assert np.allclose(free["a"], (0, -5, 0))
    prj.rotate_items([b.id], [], 90.0, origin=(5.0, 2.0))
    d = prj.dimensions[0]
    assert np.allclose(d["a"], (5, 2, 3)) and np.allclose(d["b"], (5, 12, 3))
    assert np.allclose(d["offset"], (1, 0, 0))


def test_owned_dimension_goes_with_its_building():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 3.0, base_z=0.0)
    prj.add_dimension((0, 0, 3), (10, 0, 3), (0, -1, 0), owner=["b", b.id])
    prj.add_dimension((0, -5, 0), (10, -5, 0), (0, -1, 0))
    prj.remove_items([b.id], [])
    assert len(prj.dimensions) == 1 and prj.dimensions[0]["owner"] is None
    prj.undo()
    assert len(prj.dimensions) == 2
