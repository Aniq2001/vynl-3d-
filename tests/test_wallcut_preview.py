"""wallcut.CutPreview: the live mesh while a shape is pushed or pulled covers the same surfaces as the real cut, is
quick on a busy building, and is drawn with the building's own textures (Project.preview_objects)."""
import time

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import design_buildings as db
from postterra_sketchmapper import outlines
from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.outlines import FLOOR, ROOF, WALL
from postterra_sketchmapper.project import Project, _solid_of, _with_solid

SOUTH = (0.0, -1.0, 0.0)


def on_south(xz):
    xz = np.asarray(xz, float)
    return np.column_stack([xz[:, 0], np.zeros(len(xz)), xz[:, 1]])


def ring(centre, r):
    return on_south(wc.circle_outline(centre, r))


def rect3d(a, b):
    return on_south(wc.square_outline(a, b))


def area(V, F) -> float:
    if not len(F):
        return 0.0
    T = np.asarray(V, float)[np.asarray(F)]
    return float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum() / 2)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    p.add_building(box(0, 0, 10, 8), 6.0, base_z=0.0)
    return p


def south(prj, outline):
    b = prj.building(1)
    s = _solid_of(b)
    f = s.face_at((5, 0, 3), SOUTH)
    return b, s, wc.plan_cut(s, f, outline)


@pytest.mark.parametrize("depth, through", [(-0.3, False), (0.4, False), (0.0, True)])
def test_preview_covers_the_same_surfaces_as_the_cut(prj, depth, through):
    b, s, plan = south(prj, ring((5, 3), 1))
    real = outlines.extrude_buildings([_with_solid(b, wc.cut(s, plan, depth, through))])
    pv = wc.CutPreview(s, plan, *prj.building_triangles(1))
    assert not pv.exact
    V, F, K = pv.mesh(depth, through)
    for kind in (WALL, ROOF, FLOOR):
        assert area(V, F[K == kind]) == pytest.approx(area(real.vertices, real.faces[real.kinds == kind]), rel=0.01)


def signed_volume(V, F) -> float:
    T = np.asarray(V, float)[np.asarray(F)]
    return float(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6)


@pytest.mark.parametrize("depth, through", [(-0.3, False), (0.4, False), (0.0, True)])
def test_preview_faces_point_out_of_the_building(prj, depth, through):
    _b, s, plan = south(prj, ring((5, 3), 1))
    V, F, _K = wc.CutPreview(s, plan, *prj.building_triangles(1)).mesh(depth, through)
    assert signed_volume(V, F) == pytest.approx(wc.cut(s, plan, depth, through).volume(), rel=1e-6)


def test_a_door_bump_has_the_same_kinds_as_the_cut(prj):
    b, s, plan = south(prj, rect3d((1.5, 0), (2.5, 2.1)))
    real = outlines.extrude_buildings([_with_solid(b, wc.cut(s, plan, 0.4))])
    V, F, K = wc.CutPreview(s, plan, *prj.building_triangles(1)).mesh(0.4)
    for kind in (WALL, ROOF, FLOOR):
        assert area(V, F[K == kind]) == pytest.approx(area(real.vertices, real.faces[real.kinds == kind]), rel=0.01)


def test_a_preview_frame_is_quick_on_a_busy_building(prj):
    b, _groups, _skipped = db.place_building(prj, "apartment", (40.0, 0.0, 0.0), textured=False)  # 80+ openings
    s = b.solid
    f = max((g for g in range(len(s.faces)) if s.normal(g) @ SOUTH > 0.99), key=lambda g: s.polygon2d(g)[0].area)
    poly, o, u, v = s.polygon2d(f)
    q = poly.buffer(-0.4).representative_point()
    xy = wc.circle_outline((q.x, q.y), 0.3)
    pv = wc.CutPreview(s, wc.plan_cut(s, f, o + xy[:, :1] * u + xy[:, 1:] * v), *prj.building_triangles(b.id))
    assert not pv.exact
    times = []
    for k in range(1, 11):
        t0 = time.perf_counter()
        pv.mesh(-0.05 * k)
        times.append(time.perf_counter() - t0)
    assert sorted(times)[5] < 0.05


def test_a_shape_on_the_edge_uses_the_exact_path(prj):
    b, s, plan = south(prj, rect3d((0, 1), (2, 3)))
    pv = wc.CutPreview(s, plan, *prj.building_triangles(1))
    real = outlines.extrude_buildings([_with_solid(b, wc.cut(s, plan, -0.3))])
    V, F, _K = pv.mesh(-0.3)
    assert pv.exact and area(V, F) == pytest.approx(area(real.vertices, real.faces), rel=1e-6)


def test_a_through_preview_that_cannot_be_made_says_why(prj):
    _b, s, plan = south(prj, ring((5, 3), 1))
    plan.through_reason = "Leave 2 cm of wall round a hole through"
    with pytest.raises(wc.FaceError, match="2 cm"):
        wc.CutPreview(s, plan, *prj.building_triangles(1)).mesh(0.0, True)


def test_preview_objects_use_the_buildings_own_textures(prj):
    img = np.zeros((8, 8, 3), np.uint8)
    img[::2] = (180, 60, 40)
    prj.set_surface_texture("walls", img, 2.0, 2.0, "Brick", building_ids=[1])
    _b, s, plan = south(prj, ring((5, 3), 1))
    objs = prj.preview_objects(1, *wc.CutPreview(s, plan, *prj.building_triangles(1)).mesh(-0.3))
    assert any("Brick" in o.name for o in objs)
    assert all(np.all(o.building_ids == 1) for o in objs)
