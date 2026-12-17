"""The ring, Loft (loft.py) and the lines where surfaces cross (mesh_cross.py)."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import csg, loft
from postterra_sketchmapper import face_make as fm
from postterra_sketchmapper import lines3d as ln
from postterra_sketchmapper import mesh_cross as mc
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid_ops import _closed

SQ = np.array([[0.0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]])


def circle(n, r, c):
    a = 2 * math.pi * np.arange(n) / n
    return np.column_stack([r * np.cos(a), r * np.sin(a), np.zeros(n)]) + c


def solid(V, F):
    import trimesh

    t = trimesh.Trimesh(V, F, process=False)
    assert _closed(V, F) and t.is_winding_consistent
    return csg.mesh_volume(V, F)


def test_ring_is_a_closed_solid_of_the_right_size():
    V, F = loft.ring_mesh(2, 0.5, 96, 48)
    assert solid(V, F) == pytest.approx(2 * math.pi ** 2 * 2 * 0.25, rel=0.005)
    assert np.allclose([V.min(axis=0), V.max(axis=0)], [[-2.5, -2.5, 0], [2.5, 2.5, 1]], atol=1e-3)
    prj = Project()
    i = loft.add_ring(prj, (5, 6, 7), 2, 0.5)
    lo, hi = prj.model(i).bounds()
    assert np.allclose(lo, [2.5, 3.5, 7]) and hi[2] == pytest.approx(8)
    prj.undo()
    assert prj.models == []
    for bad in ((0, 1), (1, 0), (1, 1), (1, 2), (float("nan"), 1), (float("inf"), 1)):
        with pytest.raises(ValueError):
            loft.add_ring(prj, (0, 0, 0), *bad)
    assert prj.models == [] and not prj.can_undo


@pytest.mark.parametrize("turn, back", [(0, False), (1, False), (2, True), (3, True)])
def test_loft_between_equal_outlines_is_straight_however_they_were_drawn(turn, back):
    top = np.roll(SQ, turn, axis=0) + [0, 0, 3]
    V, F, closed = loft.loft_mesh([(SQ, True), (top[::-1] if back else top, True)])
    assert closed and len(V) == 8 and len(F) == 12 and solid(V, F) == pytest.approx(48)


def test_loft_of_square_and_circle_small_and_turned_and_out_of_order():
    ring = circle(24, 2.0, [2, 2, 6])
    V, F, closed = loft.loft_mesh([(SQ, True), (ring, True)])
    assert closed and 16 * 6 * 0.75 < solid(V, F) < 16 * 6
    stack = [(circle(16, r, [0, 0, z]), True) for z, r in ((0, 1), (9, 1), (3, 2), (6, 2))]
    V, F, closed = loft.loft_mesh(stack)
    area = 8 * math.sin(math.pi / 8)
    cone = 3 * area * (1 + 2 + 4) / 3
    assert solid(V, F) == pytest.approx(2 * cone + 3 * 4 * area, rel=1e-6)
    V2, F2, _c = loft.loft_mesh(stack, steps=8)
    assert solid(V2, F2) > solid(V, F) and V2[:, 2].min() == pytest.approx(0)
    tilted = circle(16, 1.0, [0, 0, 0]) @ np.array([[0, 0, 1.0], [0, 1, 0], [-1, 0, 0]]) + [5, 0, 5]  # a pipe's bend
    V, F, closed = loft.loft_mesh([(circle(16, 1.0, [0, 0, 0]), True), (tilted, True)])
    assert closed and solid(V, F) > 5


def test_loft_open_curves_round_and_without_caps():
    a = [([[0, 0, 0], [1, 0, 1], [2, 0, 0]], False), ([[2, 5, 0], [1, 5, 2], [0, 5, 0]], False)]
    V, F, closed = loft.loft_mesh(a)
    assert not closed and len(V) == 6 and len(F) == 4
    _V, F, closed = loft.loft_mesh([(SQ, True), (SQ + [0, 0, 1], True)], caps=False)
    assert not closed and len(F) == 8
    rings = []
    for k in range(6):
        t = k * math.pi / 3
        c = circle(12, 0.5, [0, 0, 0])
        rings.append((np.column_stack([(3 + c[:, 0]) * math.cos(t), (3 + c[:, 0]) * math.sin(t), c[:, 1]]), True))
    V, F, closed = loft.loft_mesh(rings, around=True, steps=6)
    assert closed and solid(V, F) == pytest.approx(2 * math.pi * 3 * 3 * 0.25, rel=0.05)


def test_loft_refuses_what_it_cannot_skin():
    line = ([[0, 0, 0], [1, 0, 0]], False)
    for rows, word in (([(SQ, True)], "two or more"), ([(SQ, True), line], "one kind"),
                       ([(SQ, True), (SQ, True)], "exactly on")):
        with pytest.raises(ValueError, match=word):
            loft.loft_mesh(rows)
    with pytest.raises(ValueError, match="three or more"):
        loft.loft_mesh([(SQ, True), (SQ + 1, True)], around=True)


def test_loft_in_a_project_takes_lines_and_faces_in_one_step():
    prj = Project()
    prj.add_layer("T")
    face = fm.auto_face(prj, SQ, True)["faces"][0]
    prj.move_to_layer([], [face], "T")
    lid = ln.add_lines(prj, [(circle(20, 1.5, [2, 2, 5]), True)]).id
    steps = len(prj._undo)
    got = loft.add_loft(prj, [face, lid])
    m = prj.model(got["id"])
    assert got["solid"] and [x.id for x in prj.models] == [m.id] and m.layer == "T" and len(prj._undo) == steps + 1
    assert solid(*m.world_mesh()) > 20
    prj.undo()
    loft.add_loft(prj, [face, lid], keep=True)
    assert len(prj.models) == 3
    with pytest.raises(ValueError, match="not an outline"):
        loft.add_loft(prj, [got["id"], lid])


# ---------------------------------------------------------------------------------------------- crossing lines
def sheet(prj, P, F=((0, 1, 2), (0, 2, 3))):
    return prj._add_geo_model("Sheet", [MeshPart(vertices=np.asarray(P, float), faces=np.array(F), name="s")], "")


def test_where_a_sheet_goes_through_a_building():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 3), 5.0)
    m = sheet(prj, [[-5, -5, 2], [9, -5, 2], [9, 9, 2], [-5, 9, 2]])
    runs = mc.crossing_runs(prj, [("b", b.id), ("m", m.id)])
    (P, closed), = runs
    assert closed and len(P) == 4 and ln.run_length(P, closed) == pytest.approx(14) and np.allclose(P[:, 2], 2)
    i = mc.add_crossing(prj, runs)
    assert ln.is_lines(prj.model(i)) and prj.building(b.id) is b
    got = mc.crossing_runs(prj, [("b", b.id)], [("m", m.id), ("b", b.id), ("m", i)])  # with the rest of the design
    assert len(got) == 1 and len(got[0][0]) == 4
    assert fm.make_faces(prj, [i])["faces"]
    prj.undo()


def test_crossing_of_tilted_round_and_open_things():
    prj = Project()
    a = loft.add_ring(prj, (0, 0, 0), 3, 1, 64, 32)
    m = sheet(prj, [[-9, -9, 1], [9, -9, 1], [9, 9, 1], [-9, 9, 1]])
    runs = mc.crossing_runs(prj, [("m", a), ("m", m.id)])
    sizes = sorted(ln.run_length(*r) for r in runs)
    assert [c for _p, c in runs] == [True, True]
    assert sizes == pytest.approx([2 * math.pi * 2, 2 * math.pi * 4], rel=0.005)
    s1 = sheet(prj, [[0, 0, 20], [4, 0, 20], [4, 4, 22], [0, 4, 22]])
    s2 = sheet(prj, [[1, -1, 19], [1, 5, 19], [1, 5, 25], [1, -1, 25]])
    (P, closed), = mc.crossing_runs(prj, [("m", s1.id), ("m", s2.id)])
    assert not closed and np.allclose(sorted(map(tuple, P)), [(1, 0, 20), (1, 4, 22)], atol=1e-6)
    for one in ([("m", a)], []):
        with pytest.raises(ValueError, match="two or more"):
            mc.crossing_runs(prj, one)
    assert mc.crossing_runs(prj, [("m", a), ("m", s1.id)]) == []
    with pytest.raises(ValueError, match="do not cross"):
        mc.add_crossing(prj, [])


def test_crossing_with_a_shaped_building_and_a_group():
    from postterra_sketchmapper.roofs import RoofSpec

    prj = Project()
    b = prj.add_building(box(0, 0, 8, 6), 3.0)
    prj.set_roof(b.id, RoofSpec(kind="gable"))
    top = prj.building(b.id).roof.solid.vertices[:, 2].max()
    m = sheet(prj, [[-5, 3, -1], [12, 3, -1], [12, 3, 20], [-5, 3, 20]])
    g = prj.make_group([b.id], [], "House")
    runs = mc.crossing_runs(prj, [("g", g.id), ("m", m.id)])
    P = np.vstack([p for p, _c in runs])
    assert np.allclose(P[:, 1], 3) and P[:, 2].min() == pytest.approx(0) and P[:, 2].max() == pytest.approx(top)
