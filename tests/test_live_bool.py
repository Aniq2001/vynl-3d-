"""Live booleans kept in the project (live_bool.py, ported from IngeTrazo's core/live_cut.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import live_bool as lb
from postterra_sketchmapper import solid_ops as so
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of


def box_model(prj, lo, hi, name="Cutter"):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])], float)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    return prj._add_geo_model(name, [MeshPart(vertices=v, faces=f, color=(90, 90, 200), name="c")], "test")


def vol(prj, b):
    return _solid_of(prj.building(b.id)).volume()


def test_a_live_hole_follows_its_piece_and_undo_puts_it_back():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = box_model(prj, (1, 1, 1), (2, 2, 4))
    lb.make(prj, ("m", c.id), ("b", b.id), "subtract")
    assert prj.model(c.id) is None and vol(prj, b) == pytest.approx(48 - 2)
    rec = lb.record_of(prj, "b", b.id)
    assert [p["op"] for p in rec["pieces"]] == ["subtract"]
    mid = lb.open_piece(prj, f"b{b.id}", 0)
    m = prj.model(mid)
    m.matrix = m.matrix.copy()
    m.matrix[2, 3] -= 0.5  # down 0.5 m: the hole gets deeper
    prj.checkpoint()
    assert lb.sync(prj) and vol(prj, b) == pytest.approx(48 - 2.5)
    assert lb.close_pieces(prj) and prj.model(mid) is None
    assert vol(prj, b) == pytest.approx(48 - 2.5) and lb.pieces_shown(prj)
    assert lb.remove(prj, f"b{b.id}") and vol(prj, b) == pytest.approx(48)
    assert len(prj.models) == 1 and not lb.records(prj)
    prj.undo()
    assert vol(prj, b) == pytest.approx(48 - 2.5) and not prj.models


def test_moving_the_target_takes_its_pieces_along():
    prj = Project()
    t = box_model(prj, (0, 0, 0), (4, 4, 3), "Block")
    c = box_model(prj, (1, 1, 1), (2, 2, 4))
    lb.make(prj, ("m", c.id), ("m", t.id), "subtract")
    m = prj.model(t.id)
    m.matrix = m.matrix.copy()
    m.matrix[0, 3] += 10
    assert lb.sync(prj)
    V = lb._mesh(lb.record_of(prj, "m", t.id)["pieces"][0])[0]
    assert V[:, 0].min() == pytest.approx(11) and not lb.sync(prj)


def test_refusals_and_the_target_going_brings_the_piece_back():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    far = box_model(prj, (10, 10, 0), (11, 11, 1))
    with pytest.raises(ValueError, match="no overlap"):
        lb.make(prj, ("m", far.id), ("b", b.id), "subtract")
    c = box_model(prj, (1, 1, 1), (2, 2, 4))
    lb.make(prj, ("m", c.id), ("b", b.id), "union")
    assert vol(prj, b) == pytest.approx(48 + 1)
    with pytest.raises(ValueError, match="cutter in a cut"):
        lb.make(prj, ("b", b.id), ("m", far.id), "subtract")
    assert lb.set_op(prj, f"b{b.id}", 0, "subtract") and vol(prj, b) == pytest.approx(48 - 2)
    prj.remove_buildings([b.id])
    assert not lb.records(prj) and {m.name for m in prj.models} >= {"Cutter"}


def test_a_live_record_is_saved(tmp_path):
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0, base_z=0.0)
    c = box_model(prj, (1, 1, 1), (2, 2, 4))
    lb.make(prj, ("m", c.id), ("b", b.id), "subtract")
    prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm")
    assert lb.record_of(back, "b", b.id)["pieces"][0]["op"] == "subtract"
    assert so._closed(*lb._mesh(lb.record_of(back, "b", b.id)["pieces"][0])[:2])
