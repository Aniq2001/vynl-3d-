"""Lines dropped onto a terrain, the terrain cut along them (drape_lines.py), and a section cut as a group
(section_group.py)."""
import numpy as np
import pytest
import shapely
from shapely.geometry import box

from postterra_sketchmapper import drape_lines as dl, lines3d, sandbox, section_group, solid
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def hills(prj, n=20, size=20.0, at=(0, 0), picture=False):
    V, F = sandbox.grid_terrain(at[0], at[1], at[0] + size, at[1] + size, 0.0, size / n)[:2]
    V = np.array(V, float)
    V[:, 2] = 1.5 * np.sin(V[:, 0] / 3) + 0.1 * V[:, 1]
    p = MeshPart(vertices=V, faces=np.asarray(F), color=(90, 140, 80), name="terrain")
    if picture:
        p.uv, p.image, p.color = (V[:, :2] - at) / size, np.zeros((8, 8, 3), np.uint8), None
    return prj._add_geo_model("Terrain", [p], "sandbox:scratch")


def on_it(m, P):
    V, F = m.world_mesh()
    return np.abs(sandbox.heights(V, F, P[:, :2]) - P[:, 2])


def test_a_line_lies_on_the_terrain(prj):
    t = hills(prj)
    line = lines3d.add_lines(prj, [(np.array([(1.3, 2.1, 9), (17.2, 13.7, 4.0)]), False)])
    steps = len(prj._undo)
    got = dl.drape(prj, t.id, [], [line.id])
    P, closed = lines3d.runs_of(prj.model(got["lines"][0]))[0]
    assert not closed and len(P) == 18 and np.allclose(P[[0, -1], :2], [(1.3, 2.1), (17.2, 13.7)], atol=1e-6)
    assert np.nanmax(on_it(t, P)) < 1e-6 and len(prj._undo) == steps + 1
    mid = (P[1:] + P[:-1]) / 2
    assert np.nanmax(on_it(t, mid)) < 1e-6  # between its corners too
    assert got["length"] > np.hypot(15.9, 11.6)


def test_past_the_edge_and_round(prj):
    t = hills(prj, at=(500_000, 170_000))  # real map coordinates
    o = np.array([500_000, 170_000, 0.0])
    over = lines3d.add_lines(prj, [(np.array([(-5, 5, 0), (25, 5, 0)]) + o, False),
                                   (np.array([(40, 5, 0), (45, 5, 0)]) + o, False)])
    b = prj.add_building(box(500_005, 170_005, 500_009, 170_008), 5, base_z=0.0)
    got = dl.drape(prj, t.id, [b.id], [over.id])
    runs = lines3d.runs_of(prj.model(got["lines"][0]))
    assert got["missed"] == 1 and sorted(c for _p, c in runs) == [False, True]
    for P, _closed in runs:
        assert np.nanmax(on_it(t, P)[1:-1]) < 1e-4
    with pytest.raises(ValueError, match="over the terrain"):
        dl.drape(prj, t.id, [], [lines3d.add_lines(prj, [(np.array([(0, 0, 0), (1, 0, 0.0)]), False)]).id])


def test_the_terrain_is_cut_along_an_outline(prj):
    t = hills(prj, picture=True)
    ring = shapely.Point(10, 9).buffer(4.3, quad_segs=8)
    line = lines3d.add_lines(prj, [(np.column_stack([np.asarray(ring.exterior.coords)[:-1], np.zeros(32)]), True)])
    V0, F0 = t.world_mesh()
    area0 = np.linalg.norm(np.cross(V0[F0][:, 1] - V0[F0][:, 0], V0[F0][:, 2] - V0[F0][:, 0]), axis=1).sum()
    steps = len(prj._undo)
    got = dl.cut_terrain(prj, t.id, [], [line.id])
    m = prj.model(t.id)
    assert got["parts"] == 1 and [p.name for p in m.parts] == ["terrain", "Inside"] and len(prj._undo) == steps + 1
    inside = m.parts[1]
    T = m._to_world(inside.vertices)[inside.faces]
    assert shapely.area(shapely.polygons(T[:, :, :2])).sum() == pytest.approx(ring.area, abs=1e-6)
    V, F = m.world_mesh()
    n = np.cross(V[F][:, 1] - V[F][:, 0], V[F][:, 2] - V[F][:, 0])
    assert np.linalg.norm(n, axis=1).sum() == pytest.approx(area0, abs=1e-4) and n[:, 2].min() > -1e-5
    for p in m.parts:  # the picture stays where it was
        assert np.allclose(p.uv, m._to_world(p.vertices)[:, :2] / 20, atol=1e-5) and p.image is not None
    # no cracks: every edge inside the outline's line is shared
    from postterra_sketchmapper.solid_ops import _welded
    W, G = _welded(V, F, 1e-5)
    e = np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    lone = W[u[c == 1]].mean(axis=1)
    assert max(min(p[0], p[1], 20 - p[0], 20 - p[1]) for p in lone) < 1e-5  # only the terrain's own rim is open
    with pytest.raises(ValueError, match="nothing to cut"):
        dl.cut_terrain(prj, t.id, [prj.add_building(box(-5, -5, 30, 30), 2, base_z=0.0).id], [])
    with pytest.raises(ValueError, match="closed line"):
        dl.cut_terrain(prj, t.id, [], [lines3d.add_lines(prj, [(np.array([(0, 0, 0), (1, 0, 0.0)]), False)]).id])


def test_a_section_cut_as_a_group(prj):
    b = prj.add_building(box(0, 0, 10, 6), 3, base_z=0.0)
    v, f, _o = solid.Solid.from_prism(box(20, 1, 22, 3), 0, 1).triangles()
    prj._add_geo_model("Crate", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="c")], "x")
    with pytest.raises(ValueError):
        section_group.make(prj)
    prj.add_section_plane((5, 2, 1), (0, 1, 0))
    steps = len(prj._undo)
    got = section_group.make(prj)
    assert len(got["faces"]) == 2 and got["area"] == pytest.approx(30 + 2, abs=1e-3) and len(prj._undo) == steps + 1
    g = prj.group(got["group"])
    assert set(g.models) == {*got["faces"], *got["lines"]}
    for i in g.models:
        lo, hi = prj.model(i).bounds()
        assert lo[1] == pytest.approx(2, abs=1e-6) and hi[1] == pytest.approx(2, abs=1e-6)
    lo = np.min([prj.model(i).bounds()[0] for i in got["faces"]], axis=0)
    hi = np.max([prj.model(i).bounds()[1] for i in got["faces"]], axis=0)
    assert np.allclose(lo, (0, 2, 0), atol=1e-4) and np.allclose(hi, (22, 2, 3), atol=1e-4)
    prj.undo()
    assert len(prj.models) == 1 and prj.building(b.id) is not None
    prj.section_planes = []
    prj.add_section_plane((0, 0, 1.5), (0.3, 0.1, -1))  # leaning
    got = section_group.make(prj)
    n = np.array([0.3, 0.1, -1])
    for i in got["faces"]:
        V, _F = prj.model(i).world_mesh()
        assert np.abs((V - (0, 0, 1.5)) @ n).max() < 1e-4
