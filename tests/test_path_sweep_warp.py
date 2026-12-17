"""Follow Me along lines and edges, carving (path_sweep.py), and Bend, Taper, Twist (warp.py)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import lines3d, path_sweep as ps, solid, warp
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.solid_ops import _closed, _volume

X, Y, Z = np.eye(3)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def vol(V, F):
    return abs(_volume((V, F, None, None)))


# ------------------------------------------------------------------------------------------------ paths
def test_lines_join_into_one_path():
    P, closed = ps.one_path([([(0, 0, 0), (1, 0, 0)], False), ([(1, 1, 0), (1, 0, 0)], False)])
    assert len(P) == 3 and not closed
    ring = [([(0, 0, 0), (1, 0, 0)], False), ([(1, 0, 0), (1, 1, 0)], False), ([(0, 0, 0), (1, 1, 0)], False)]
    assert ps.one_path(ring)[1]
    with pytest.raises(ValueError, match="2 separate"):
        ps.one_path([([(0, 0, 0), (1, 0, 0)], False), ([(5, 0, 0), (6, 0, 0)], False)])


def test_the_path_starts_at_the_shape():
    shape = box(-0.1, -0.1, 0.1, 0.1)  # upright, across the x direction at x = 5
    path = [(0, 0, 0), (5, 0, 0)]
    s, P = ps.prepared(shape, (5, 0, 0), Y, Z, X, path, False)
    assert P[0].tolist() == [5, 0, 0] and s.anchor.tolist() == [5, 0, 0]
    made = ps.swept(s, P, False)
    assert vol(made.vertices, made.faces) == pytest.approx(0.04 * 5) and _closed(made.vertices, made.faces)
    lo, hi = made.vertices.min(0), made.vertices.max(0)
    assert np.allclose(lo, (0, -.1, -.1)) and np.allclose(hi, (5, .1, .1))
    ring = [(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]  # the shape is in the middle of one side
    s, P = ps.prepared(shape, (5, 0, 0), Y, Z, X, ring, True)
    assert np.allclose(P[0], (5, 0, 0)) and len(P) == 5
    made = ps.swept(s, P, True)
    assert _closed(made.vertices, made.faces) and vol(made.vertices, made.faces) == pytest.approx(0.04 * 40)


def test_carving_a_groove_along_a_roof_edge(prj):
    b = prj.add_building(box(0, 0, 10, 6), 3, base_z=0.0)
    notch = Polygon([(-0.5, 0), (0, 0), (0, -0.5), (-0.5, -0.5)])  # right at the corner of the end wall x = 10
    made = ps.carver(notch, (10, 6, 3), Y, Z, X, [(0, 6, 3), (10, 6, 3)], False)
    steps = len(prj._undo)
    got = ps.carve(prj, made, ("b", b.id))
    assert got["buildings"] == [b.id] and len(prj._undo) == steps + 1 and not prj.models
    s = prj.building(b.id).solid
    assert s.is_closed() and s.volume() == pytest.approx(180 - 2.5, abs=0.15) and len(s.faces) == 8
    # all the way round the top
    ring = [(0, 0, 3), (10, 0, 3), (10, 6, 3), (0, 6, 3)]
    c = prj.add_building(box(20, 0, 30, 6), 3, base_z=0.0)
    ring = [(x + 20, y, z) for x, y, z in ring]
    made = ps.carver(Polygon([(0, 0), (0.5, 0), (0.5, -0.5), (0, -0.5)]), (25, 0, 3), Y, Z, X, ring, True)
    ps.carve(prj, made, ("b", c.id))
    s = prj.building(c.id).solid
    assert s.is_closed() and s.volume() == pytest.approx(180 - 0.5 * (60 - 45), abs=0.3)
    with pytest.raises(ValueError, match="nothing to carve"):
        ps.carve(prj, ps.carver(notch, (90, 6, 3), Y, Z, X, [(80, 6, 3), (90, 6, 3)], False), ("b", c.id))
    assert not prj.models


# ------------------------------------------------------------------------------------------------ warps
def beam(prj, poly=box(0, 0, 10, 1), z0=0, z1=1, uv=False):
    v, f, _ = solid.Solid.from_prism(poly, z0, z1).triangles()
    p = MeshPart(vertices=v, faces=f, color=(1, 2, 3), name="beam")
    if uv:
        p.uv, p.image, p.color = v[:, :2] / 10, np.zeros((4, 4, 3), np.uint8), None
    return prj._add_geo_model("Beam", [p], "x")


def test_cut_triangles_keep_the_surface_and_the_picture(prj):
    m = beam(prj, uv=True)
    V, F = m.world_mesh()
    UV = m.parts[0].uv[F]
    T, U, tag = warp.sliced(V[F], UV, np.zeros(len(F), int), 0, np.linspace(0, 10, 14)[1:-1])
    flat = T.reshape(-1, 3)
    assert len(T) > 40 and _closed(flat, np.arange(len(flat)).reshape(-1, 3))
    assert vol(flat, np.arange(len(flat)).reshape(-1, 3)) == pytest.approx(10)
    assert np.allclose(U.reshape(-1, 2) * 10, flat[:, :2]) and len(tag) == len(T)


def test_bend(prj):
    m = beam(prj)
    got = warp.apply(prj, [], [m.id], "bend", "x", 90, 24, "z")
    m = prj.model(got["models"][0])
    V, F = m.world_mesh()
    assert _closed(V, F) and vol(V, F) == pytest.approx(10, rel=0.01)
    r = 10 / (np.pi / 2)
    lo, hi = V.min(0), V.max(0)
    assert hi[0] == pytest.approx(r + 0.5, abs=1e-6) and hi[2] == pytest.approx(0.5 + r, abs=1e-6)
    assert np.allclose(lo, 0, atol=1e-6)
    with pytest.raises(ValueError, match="too tight"):
        warp.Warp("bend", (0, 0, 0), (2, 1, 2), "x", 180, 12, "z")


def test_taper_and_twist(prj):
    m = beam(prj, box(0, 0, 2, 2), 0, 6)
    warp.apply(prj, [], [m.id], "taper", "z", 50)
    V, F = prj.models[0].world_mesh()
    top = V[V[:, 2] > 5.9]
    assert np.ptp(top[:, 0]) == pytest.approx(1) and vol(V, F) == pytest.approx(6 * (4 + 1 + 2) / 3)
    n = beam(prj, box(10, 0, 12, 2), 0, 6)
    warp.apply(prj, [], [n.id], "twist", "z", 90, 30)
    V, F = prj.model(n.id).world_mesh()
    assert _closed(V, F) and vol(V, F) == pytest.approx(24, rel=0.02)
    low = np.sort(V[V[:, 2] < 1e-6][:, 0])
    assert np.allclose((low[0], low[-1]), (10, 12))
    w = warp.Warp("twist", (0, 0, 0), (2, 2, 6), "z", 90)
    assert np.allclose(w([2, 1, 6]), (1, 2, 6))  # anticlockwise from above
    point = beam(prj, box(20, 0, 22, 2), 0, 3)
    warp.apply(prj, [], [point.id], "taper", "z", 0)
    V, F = prj.model(point.id).world_mesh()
    assert vol(V, F) == pytest.approx(4)


def test_a_building_a_line_and_one_step(prj):
    b = prj.add_building(box(0, 0, 3, 3), 9, base_z=0.0)
    line = lines3d.add_lines(prj, [(np.array([(0, 0, 0), (0, 0, 9.0)]), False)])
    steps = len(prj._undo)
    got = warp.apply(prj, [b.id], [line.id], "bend", "z", 45, 10, "x")
    assert got["buildings"] == 1 and len(prj._undo) == steps + 1 and not prj.buildings and len(prj.models) == 2
    P, _c = lines3d.runs_of(lines3d.line_models(prj)[0])[0]
    assert len(P) == 11 and P[-1][0] > 2
    prj.undo()
    assert _solid_of(prj.building(b.id)).volume() == pytest.approx(81)
    for bad in (dict(axis="q", amount=5), dict(axis="z", amount=0), dict(axis="z", amount=float("nan"))):
        with pytest.raises(ValueError):
            warp.apply(prj, [b.id], [], "twist", **bad)
    with pytest.raises(ValueError, match="Select"):
        warp.apply(prj, [], [], "twist", "z", 5)


def test_a_twist_has_no_splinters_and_looks_round_and_undo_takes_both_back():
    prj = Project()
    b = prj.add_building(box(0, 0, 6, 6), 6.0)
    (mid,) = warp.apply(prj, [b.id], [], "twist", "z", 60.0, 12)["models"]
    V, F = prj.model(mid).world_mesh()
    T = V[F]
    wall = np.ptp(T[:, :, 2], axis=1) > 0.01
    sides = np.linalg.norm(T[wall] - np.roll(T[wall], 1, axis=1), axis=2)
    assert sides.max() < 1.0  # it was the whole wall, 6 m
    assert prj.soft_models == {mid: warp.SOFT}
    prj.undo()
    assert not prj.models and not prj.soft_models and [x.id for x in prj.buildings] == [b.id]
