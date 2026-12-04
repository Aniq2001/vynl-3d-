"""Cut opening: a window or door glued to a wall (or roof) cuts a hole through that one surface."""
import numpy as np
from shapely import affinity
from shapely.geometry import box

from postterra_sketchmapper.openings import Opening, cut_openings
from postterra_sketchmapper.outlines import FLOOR, ROOF, WALL, Building, extrude_buildings
from postterra_sketchmapper.solid import Solid

SOUTH = np.array([0.0, -1.0, 0.0])
UP = np.array([0.0, 0.0, 1.0])


def block(solid=False, bid=1):
    poly = box(0, 0, 10, 8)
    b = Building(poly, 0.0, 6.0, id=bid, solid=Solid.from_prism(poly, 0.0, 6.0) if solid else None)
    return extrude_buildings([b])


def window(x0, x1, z0, z1, y=0.0, depth=0.1, **kw):
    """A box-shaped component on the south wall (it sticks out a little, as a real window would)."""
    pts = np.array([(x, y + d, z) for x in (x0, x1) for z in (z0, z1) for d in (-depth / 2, depth / 2)])
    return Opening(origin=np.array([(x0 + x1) / 2, y, (z0 + z1) / 2]), normal=SOUTH, outline=pts, **kw)


def triangles(mesh):
    return mesh.vertices[mesh.faces]


def normals(mesh):
    t = triangles(mesh)
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])


def areas(mesh):
    return np.linalg.norm(normals(mesh), axis=1) / 2


def on_plane(mesh, point, normal, tol=1e-6):
    """Faces whose three corners lie on the plane."""
    d = (triangles(mesh) - point) @ normal
    return np.abs(d).max(axis=1) < tol


def covered(mesh, point, normal):
    """Is *point* inside any triangle lying on the plane through it?"""
    t = triangles(mesh)[on_plane(mesh, point, normal)]
    for a, b, c in t:
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-12:
            continue
        signs = [np.dot(np.cross(q - p, point - p), n) for p, q in ((a, b), (b, c), (c, a))]
        if all(s >= -1e-12 for s in signs) or all(s <= 1e-12 for s in signs):
            return True
    return False


def off_plane_triangles(mesh, point, normal):
    """Sorted corner coordinates of every face not on the plane, to compare meshes face for face."""
    t = triangles(mesh)[~on_plane(mesh, point, normal)]
    return sorted(tuple(np.round(tri, 9).ravel()) for tri in t)


def same(a, b):
    return (np.array_equal(a.vertices, b.vertices) and np.array_equal(a.faces, b.faces)
            and np.array_equal(a.kinds, b.kinds) and np.array_equal(a.building_ids, b.building_ids))


# ---------------------------------------------------------------------------------------------- walls
def test_window_cuts_exactly_its_area_from_the_south_wall():
    mesh = block()
    before = [a.copy() for a in (mesh.vertices, mesh.faces, mesh.kinds, mesh.building_ids)]
    out = cut_openings(mesh, [window(4, 6, 2.25, 3.75)])

    origin = np.zeros(3)
    wall_before = areas(mesh)[on_plane(mesh, origin, SOUTH)].sum()
    wall_after = areas(out)[on_plane(out, origin, SOUTH)].sum()
    assert np.isclose(wall_before, 60.0) and np.isclose(wall_before - wall_after, 3.0, atol=1e-9)
    assert np.isclose(areas(mesh).sum() - areas(out).sum(), 3.0, atol=1e-9)

    assert covered(mesh, np.array([5.0, 0.0, 3.0]), SOUTH)
    assert not covered(out, np.array([5.0, 0.0, 3.0]), SOUTH)
    assert covered(out, np.array([1.0, 0.0, 3.0]), SOUTH)  # the rest of the wall is still there
    assert covered(out, np.array([5.0, 0.0, 1.0]), SOUTH)
    assert off_plane_triangles(mesh, origin, SOUTH) == off_plane_triangles(out, origin, SOUTH)

    # the input is untouched
    for a, b in zip(before, (mesh.vertices, mesh.faces, mesh.kinds, mesh.building_ids)):
        assert np.array_equal(a, b)


def test_new_wall_triangles_still_face_outwards():
    out = cut_openings(block(), [window(4, 6, 2.25, 3.75)])
    wall = on_plane(out, np.zeros(3), SOUTH)
    n = normals(out)[wall]
    n /= np.linalg.norm(n, axis=1)[:, None]
    assert len(n) > 2 and np.allclose(n, SOUTH, atol=1e-9)
    assert (out.kinds[wall] == WALL).all() and (out.building_ids[wall] == 1).all()


def test_wall_at_an_angle():
    poly = affinity.rotate(box(0, 0, 10, 8), 30, origin=(0, 0))
    mesh = extrude_buildings([Building(poly, 0.0, 6.0, id=1)])
    a = np.pi / 6
    along, out_dir = np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0])  # the south wall
    pts = np.array([s * along + d * out_dir + np.array([0, 0, z])
                    for s in (4, 6) for d in (-0.05, 0.05) for z in (2, 3.5)])
    out = cut_openings(mesh, [Opening(5 * along + np.array([0, 0, 2.75]), out_dir, pts)])
    assert np.isclose(areas(mesh).sum() - areas(out).sum(), 3.0, atol=1e-9)
    assert not covered(out, 5 * along + np.array([0, 0, 2.75]), out_dir)
    n = normals(out)[on_plane(out, np.zeros(3), out_dir)]
    assert len(n) > 2 and (n @ out_dir > 0).all()


def test_normal_sign_does_not_matter():
    a = cut_openings(block(), [window(4, 6, 2.25, 3.75)])
    op = window(4, 6, 2.25, 3.75)
    op.normal = -op.normal
    b = cut_openings(block(), [op])
    assert np.isclose(areas(a).sum(), areas(b).sum())
    assert not covered(b, np.array([5.0, 0.0, 3.0]), SOUTH)


def test_skip_ids_leaves_the_building_alone():
    mesh = block()
    assert same(cut_openings(mesh, [window(4, 6, 2.25, 3.75, skip_ids=frozenset({1}))]), mesh)
    assert not same(cut_openings(mesh, [window(4, 6, 2.25, 3.75, skip_ids=frozenset({2}))]), mesh)


def test_opening_away_from_any_face_changes_nothing():
    mesh = block()
    assert same(cut_openings(mesh, [window(4, 6, 2.25, 3.75, y=-1.0)]), mesh)
    assert same(cut_openings(mesh, [window(20, 22, 2.25, 3.75)]), mesh)  # on the plane, beside the wall


def test_flat_outline_cuts_nothing():
    flat = Opening(np.array([5.0, 0, 3]), SOUTH, np.array([[4.0, -0.1, 3], [4.0, 0.1, 3], [6.0, 0, 3]]))
    mesh = block()
    assert same(cut_openings(mesh, [flat]), mesh)


def test_two_openings_on_one_wall():
    mesh = block()
    out = cut_openings(mesh, [window(2, 4, 2.25, 3.75), window(6, 8, 2.25, 3.75)])
    assert np.isclose(areas(mesh).sum() - areas(out).sum(), 6.0, atol=1e-9)
    assert not covered(out, np.array([3.0, 0.0, 3.0]), SOUTH)
    assert not covered(out, np.array([7.0, 0.0, 3.0]), SOUTH)
    assert covered(out, np.array([5.0, 0.0, 3.0]), SOUTH)  # the pier between them


def test_overlapping_openings_remove_their_union():
    out = cut_openings(block(), [window(2, 5, 2, 4), window(4, 7, 2, 4)])
    assert np.isclose(areas(block()).sum() - areas(out).sum(), 10.0, atol=1e-9)


def test_opening_bigger_than_the_wall_removes_the_overlap_only():
    mesh = block()
    out = cut_openings(mesh, [window(-5, 15, 2, 4)])
    assert np.isclose(areas(mesh).sum() - areas(out).sum(), 20.0, atol=1e-9)
    assert off_plane_triangles(mesh, np.zeros(3), SOUTH) == off_plane_triangles(out, np.zeros(3), SOUTH)
    whole = cut_openings(mesh, [window(-5, 15, -1, 7)])
    assert not on_plane(whole, np.zeros(3), SOUTH).any()


# ---------------------------------------------------------------------------------------------- roof
def test_roof_opening_removes_its_area_from_the_roof():
    mesh = block()
    pts = np.array([(x, y, z) for x in (3, 6) for y in (3, 5) for z in (5.9, 6.3)], float)
    out = cut_openings(mesh, [Opening(np.array([4.5, 4.0, 6.0]), UP, pts)])

    roof_before, roof_after = areas(mesh)[mesh.kinds == ROOF].sum(), areas(out)[out.kinds == ROOF].sum()
    assert np.isclose(roof_before, 80.0) and np.isclose(roof_before - roof_after, 6.0, atol=1e-9)
    assert np.isclose(areas(mesh)[mesh.kinds == FLOOR].sum(), areas(out)[out.kinds == FLOOR].sum())
    assert not covered(out, np.array([4.5, 4.0, 6.0]), UP)
    assert covered(out, np.array([4.5, 4.0, 0.0]), UP)  # the floor below is not cut
    assert (normals(out)[out.kinds == ROOF][:, 2] > 0).all()


# ---------------------------------------------------------------------------------------------- shaped buildings
def test_shaped_building_gets_cut_too():
    mesh = block(solid=True)
    out = cut_openings(mesh, [window(4, 6, 2.25, 3.75)])
    assert np.isclose(areas(mesh).sum() - areas(out).sum(), 3.0, atol=1e-9)
    assert not covered(out, np.array([5.0, 0.0, 3.0]), SOUTH)
    n = normals(out)[on_plane(out, np.zeros(3), SOUTH)]
    assert (n @ SOUTH > 0).all()


def test_neighbour_building_on_the_same_plane_is_cut_by_its_own_overlap_only():
    a = Building(box(0, 0, 10, 8), 0.0, 6.0, id=1)
    b = Building(box(10, 0, 20, 8), 0.0, 6.0, id=2)
    mesh = extrude_buildings([a, b])
    out = cut_openings(mesh, [window(9, 11, 2, 3, skip_ids=frozenset({2}))])
    lost = {bid: areas(mesh)[mesh.building_ids == bid].sum() - areas(out)[out.building_ids == bid].sum()
            for bid in (1, 2)}
    assert np.isclose(lost[1], 1.0) and np.isclose(lost[2], 0.0)


# ---------------------------------------------------------------------------------------------- no work
def test_no_openings_returns_the_same_arrays():
    mesh = block()
    for ops in ([], (), None):
        out = cut_openings(mesh, ops)
        assert same(out, mesh)
        assert out.vertices is mesh.vertices and out.faces is mesh.faces
