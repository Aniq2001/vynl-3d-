"""Free lines in space (lines3d.py): kept as models, joined, taken apart, divided, extended, rounded, saved as DXF."""
import math

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import lines3d as ln
from postterra_sketchmapper.project import Project

ZIG = np.array([[0.0, 0, 0], [3, 0, 0], [3, 4, 0], [3, 4, 5]])


def circle(n=24, r=2.0, z=1.0, part=1.0):
    a = np.linspace(0, 2 * math.pi * part, n, endpoint=part < 1.0)
    return np.column_stack([r * np.cos(a) + 5, r * np.sin(a) + 6, np.full(n, z)])


def one(prj, points, closed=False, **kw):
    prj.checkpoint()
    return ln.add_lines(prj, [(points, closed)], **kw)


def same_run(a, b):
    return a[1] == b[1] and np.allclose(a[0], b[0], atol=1e-9)


def test_a_line_is_an_object_moved_copied_turned_undone_and_tagged():
    prj = Project()
    b = prj.add_building(box(0, 0, 4, 4), 3.0)
    m = one(prj, ZIG)
    assert ln.is_lines(m) and same_run(ln.runs_of(m)[0], (ZIG, False))
    lo, hi = m.bounds()
    assert np.allclose(lo, [0, 0, 0]) and np.allclose(hi, [3, 4, 5])
    prj.move_items([], [m.id], 1, 2, 3)
    assert np.allclose(ln.runs_of(prj.model(m.id))[0][0], ZIG + [1, 2, 3])
    _b, (c,) = prj.copy_items([], [m.id], 10, 0)
    assert np.allclose(ln.runs_of(prj.model(c))[0][0], ZIG + [11, 2, 3])
    prj.mirror_items([], [c], (0, 0), (0, 1), keep_original=False)  # turns its "triangles" round: still the same line
    assert np.allclose(ln.runs_of(prj.model(c))[0][0], (ZIG + [11, 2, 3]) * [-1, 1, 1])
    prj.rotate_items([], [c], 90, origin=(0, 0))
    prj.add_layer("Wires")
    prj.move_to_layer([], [m.id], "Wires")
    assert prj.model(m.id).layer == "Wires"
    prj.remove_items([], [m.id])
    assert prj.model(m.id) is None
    prj.undo()
    assert ln.is_lines(prj.model(m.id))
    assert [o.model_id for o in prj.model_objects() if getattr(o, "model_id", None)] == []
    assert prj.building(b.id) is not None


@pytest.mark.parametrize("compact", [False, True])
def test_lines_are_saved_and_come_back(tmp_path, compact):
    prj = Project()
    ring = circle()
    m = ln.add_lines(prj, [(ZIG, False), (ring, True), (ZIG + 7.123456, False)], "Wire", color=(200, 30, 30))
    m.layer = "0"
    if compact:
        from postterra_sketchmapper import compact as cp

        cp.save_compact_copy(prj, tmp_path / "a.ptsm", cp.CompactOptions())
    else:
        prj.save(tmp_path / "a.ptsm")
    back = Project.open(tmp_path / "a.ptsm").models[0]
    assert ln.is_lines(back) and back.name == "Wire" and back.parts[0].color == (200, 30, 30)
    runs = ln.runs_of(back)
    assert [c for _p, c in runs] == [False, True, False]
    assert all(np.allclose(p, q, atol=5e-4) for (p, _c), q in zip(runs, (ZIG, ring, ZIG + 7.123456)))


def test_a_very_long_run_is_kept_whole():
    n = ln.MAX_PIECES * 2 + 17
    t = np.linspace(0, 60, n)
    P = np.column_stack([np.cos(t), np.sin(t), t / 10])
    m = ln.add_lines(Project(), [(P, False)])
    assert len(m.parts) == 3 and max(len(p.faces) for p in m.parts) == ln.MAX_PIECES
    (back, closed), = ln.runs_of(m)
    assert not closed and np.allclose(back, P)


def test_bad_lines_are_refused():
    prj = Project()
    for bad in ([[0, 0, 0]], [[0, 0, 0], [0, 0, 0]], [[0, 0], [1, 1]], [[0, 0, 0], [np.nan, 0, 0]], []):
        with pytest.raises(ValueError):
            ln.add_lines(prj, [(bad, False)])
    assert prj.models == [] and ln.line_models(prj) == []
    for fn in (ln.weld, ln.explode):
        with pytest.raises(ValueError):
            fn(prj, [])
    with pytest.raises(ValueError, match="exactly two"):
        ln.meet(prj, [])


def test_weld_joins_ends_that_touch_whatever_way_they_run():
    prj = Project()
    prj.add_layer("Wires")
    a = one(prj, ZIG[:2], name="First", layer="Wires")
    b = one(prj, ZIG[2:][::-1])
    c = one(prj, ZIG[1:3])
    undo = len(prj._undo)
    got = ln.weld(prj, [a.id, b.id, c.id])
    assert got == [a.id] and len(prj.models) == 1 and len(prj._undo) == undo + 1
    m = prj.model(a.id)
    (P, closed), = ln.runs_of(m)
    assert not closed and (np.allclose(P, ZIG) or np.allclose(P, ZIG[::-1])) and m.name == "First" and m.layer == "Wires"
    prj.undo()
    assert len(prj.models) == 3
    far = one(prj, ZIG + 50)
    with pytest.raises(ValueError, match="do not touch"):
        ln.weld(prj, [a.id, far.id])
    square = [one(prj, p) for p in ([[0, 0, 9], [1, 0, 9]], [[1, 0, 9], [1, 1, 9]], [[1, 1, 9], [0, 1, 9], [0, 0, 9]])]
    i, = ln.weld(prj, [m.id for m in square])
    assert ln.runs_of(prj.model(i))[0][1] and len(ln.runs_of(prj.model(i))[0][0]) == 4


def test_explode_and_divide_keep_length_tag_and_group():
    prj = Project()
    m = one(prj, ZIG, color=(1, 2, 3))
    other = prj.add_building(box(50, 50, 52, 52), 3.0)
    g = prj.make_group([other.id], [m.id], "G")
    ids = ln.explode(prj, [m.id])
    assert len(ids) == 3 and ids[0] == m.id and all(prj.model(i).parts[0].color == (1, 2, 3) for i in ids)
    assert set(ids) == set(prj.group_items(g.id)[1])
    with pytest.raises(ValueError, match="one straight line"):
        ln.explode(prj, ids)
    prj.undo()
    ids = ln.divide(prj, [m.id], 5)
    lengths = [ln.run_length(*ln.runs_of(prj.model(i))[0]) for i in ids]
    assert len(ids) == 5 and np.allclose(lengths, 12 / 5)
    ring = one(prj, circle(), True)
    parts = ln.divide(prj, [ring.id], 4)
    assert np.allclose([ln.run_length(*ln.runs_of(prj.model(i))[0]) for i in parts], ln.run_length(circle(), True) / 4)
    for bad in (0, 1, 501):
        with pytest.raises(ValueError):
            ln.divide(prj, [ids[0]], bad)


def test_centre_of_arcs_and_circles():
    assert ln.centres([(ZIG, False)]) == []
    (c, r), = ln.centres([(circle(), True)])
    assert np.allclose(c, [5, 6, 1]) and r == pytest.approx(2)
    straight_then_arc = np.vstack([[[7, 0, 1]], circle(9, part=0.25)])
    (c, r), = ln.centres([(straight_then_arc, False)])
    assert np.allclose(c, [5, 6, 1]) and r == pytest.approx(2)


def test_two_lines_to_their_crossing():
    prj = Project()
    a, b = one(prj, [[0, 0, 2], [3, 0, 2]]), one(prj, [[5, -4, 2], [5, 1, 2]])
    got = ln.meet(prj, [a.id, b.id], trim=False)  # a is too short, b goes past
    assert np.allclose(got["point"], [5, 0, 2]) and got["ids"] == [a.id] and got["words"] == ["2.00 m added"]
    assert np.allclose(ln.runs_of(prj.model(a.id))[0][0][-1], [5, 0, 2])
    got = ln.meet(prj, [a.id, b.id])
    assert got["words"] == ["1.00 m cut off"]
    P = ln.runs_of(prj.model(b.id))[0][0]
    assert np.allclose(sorted(P[:, 1]), [-4, 0])
    with pytest.raises(ValueError, match="meet already"):
        ln.meet(prj, [a.id, b.id])
    above, side = one(prj, [[0, 0, 3], [0, 5, 3]]), one(prj, [[0, 9, 2], [1, 9, 2]])
    with pytest.raises(ValueError, match="1.000 m from"):
        ln.meet(prj, [a.id, above.id])
    with pytest.raises(ValueError, match="parallel"):
        ln.meet(prj, [a.id, side.id])


def test_fillet_two_lines_and_the_corners_of_one():
    prj = Project()
    a, b = one(prj, [[0, 0, 2], [3, 0, 2]]), one(prj, [[5, 1, 2], [5, 6, 2]])
    with pytest.raises(ValueError, match="at most 5.00 m"):
        ln.fillet(prj, [a.id, b.id], 9)
    assert len(prj.models) == 2
    got = ln.fillet(prj, [a.id, b.id], 1.5)
    (P, closed), = ln.runs_of(prj.model(got["ids"][0]))
    assert len(prj.models) == 1 and not closed and np.allclose(P[0], [0, 0, 2]) and np.allclose(P[-1], [5, 6, 2])
    (c, r), = ln.centres([(P, False)])
    assert np.allclose(c, [3.5, 1.5, 2]) and r == pytest.approx(1.5)
    prj.undo()
    ln.fillet(prj, [a.id, b.id], 0)
    assert np.allclose(ln.runs_of(prj.model(a.id))[0][0], [[0, 0, 2], [5, 0, 2], [5, 6, 2]])
    z = one(prj, ZIG)
    got = ln.fillet(prj, [z.id], 1.0)
    assert got["corners"] == 2 and len(ln.centres(ln.runs_of(prj.model(z.id)))) == 2
    with pytest.raises(ValueError, match="does not fit|no corner"):
        ln.fillet(prj, [one(prj, ZIG).id], 50)
    sq = one(prj, [[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], True)
    assert ln.fillet(prj, [sq.id], 2.0)["corners"] == 4  # a full circle: each side is used up from both ends
    (c, r), = ln.centres(ln.runs_of(prj.model(sq.id)))
    assert np.allclose(c, [2, 2, 0]) and r == pytest.approx(2)


def test_dxf_has_the_lines_in_3d_on_their_tags(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    prj = Project()
    prj.add_layer("Überkabel 1")
    one(prj, ZIG[:2], layer="Überkabel 1")
    one(prj, circle(12), True)
    one(prj, ZIG)
    with pytest.raises(ValueError):
        ln.save_dxf(prj, tmp_path / "x.dxf", ids=[99])
    assert ln.save_dxf(prj, tmp_path / "x.dxf", offset=(1000.5, 0, 0)) == 3
    msp = ezdxf.readfile(tmp_path / "x.dxf").modelspace()
    line, = msp.query("LINE")
    assert line.dxf.layer == "_BERKABEL_1" and tuple(line.dxf.end) == pytest.approx((1003.5, 0, 0))
    polys = list(msp.query("POLYLINE"))
    assert [(p.is_closed, p.is_3d_polyline, len(p)) for p in polys] == [(True, True, 12), (False, True, 4)]
    assert tuple(polys[1].vertices[-1].dxf.location) == pytest.approx((1003.5, 4, 5))
    # and with the buildings' 3D outlines, also when there is no building
    prj.export_outlines(tmp_path / "o.dxf", three_d=True)
    assert len(ezdxf.readfile(tmp_path / "o.dxf").modelspace()) == 3
    with pytest.raises(ValueError, match="no buildings"):
        prj.export_outlines(tmp_path / "o.geojson", three_d=True)
    prj.add_building(box(0, 0, 4, 4), 3.0)
    prj.export_outlines(tmp_path / "o.dxf", three_d=True)
    msp = ezdxf.readfile(tmp_path / "o.dxf").modelspace()
    assert len(msp.query("LINE")) == 5 and len(msp.query("POLYLINE")) == 4


def test_locked_lines_stay_as_they_are():
    prj = Project()
    prj.add_layer("L")
    m = one(prj, ZIG, layer="L")
    prj.set_layer_locked("L", True)
    with pytest.raises(ValueError, match="locked"):
        ln.explode(prj, [m.id])
    assert len(ln.runs_of(prj.model(m.id))[0][0]) == 4


@pytest.mark.parametrize("ext", [".obj", ".glb", ".ply", ".stl"])
def test_lines_never_put_empty_triangles_in_an_export(tmp_path, ext):
    trimesh = pytest.importorskip("trimesh")
    prj = Project()
    one(prj, ZIG)
    with pytest.raises(ValueError):
        prj.export_3d(tmp_path / f"a{ext}")
    prj.add_building(box(0, 0, 4, 4), 3.0)
    prj.build_3d()
    prj.export_3d(tmp_path / f"a{ext}")
    mesh = trimesh.load(tmp_path / f"a{ext}", force="mesh")
    assert mesh.area_faces.min() > 1e-9
