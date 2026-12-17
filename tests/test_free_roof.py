"""A roof of its own (owner, 14 Dec: "make sure the roof can be edit height/width and can be pull and push. dont make it
stick with blocks unless user lock it with block"). A roof piece is free unless locked: free, it stays where it is when
its walls change, and its height, width and length can be typed or pushed and pulled without the walls changing.
Locked, it is fitted to its walls as before (docs/superpowers/specs/2026-12-14-free-roof-design.md)."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import roof_alone, stretch
from postterra_sketchmapper.project import Project, _building_from_row, _building_row
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError


def _house(spec=RoofSpec("gable"), locked=False):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, spec)
    if locked:
        prj.set_roof_locked(b.id, True)
    return prj, prj.building(b.id)


def _walls(b):
    return (np.asarray(b.polygon.exterior.coords).copy(), float(b.roof_z),
            None if b.solid is None else b.solid.vertices.copy())


def _same_walls(b, w):
    poly, roof_z, verts = w
    assert np.allclose(np.asarray(b.polygon.exterior.coords), poly) and b.roof_z == pytest.approx(roof_z)
    if verts is not None:
        assert np.allclose(b.solid.vertices, verts)


def _face(piece, normal, outer=True):
    """(a point inside the roof face facing *normal*, its normal): the outermost such face (*outer*), or the innermost
    (a gable triangle standing on its wall, behind the barge board)."""
    s = piece.solid
    n0 = np.asarray(normal, float) / np.linalg.norm(normal)
    N = s.normals()
    fs = [f for f in range(len(s.faces)) if float(N[f] @ n0) > 0.999]
    assert fs

    def key(f):
        return float(s.vertices[s.faces[f][0]].mean(axis=0) @ n0)

    f = max(fs, key=key) if outer else min(fs, key=key)
    V = s.vertices[s.faces[f][0]]
    e1 = (V[1] - V[0]) / np.linalg.norm(V[1] - V[0])
    e2 = np.cross(N[f], e1)
    q = Polygon([((v - V[0]) @ e1, (v - V[0]) @ e2) for v in V]).representative_point()
    return V[0] + q.x * e1 + q.y * e2, N[f]


def _span(piece, axis):
    v = piece.solid.vertices[:, axis]
    return float(v.min()), float(v.max())


# =========================================================================== the lock
def test_a_new_roof_is_free():
    _prj, b = _house()
    assert b.roof.spec.locked is False


def test_a_free_roof_stays_where_it_is_when_the_walls_are_raised():
    prj, b = _house()
    before = b.roof.solid.vertices.copy()
    prj.set_building_height(b.id, 8.0)
    nb = prj.building(b.id)
    assert nb.roof_z == pytest.approx(8.0)
    assert np.allclose(nb.roof.solid.vertices, before) and nb.roof.eave == pytest.approx(6.0)
    assert nb.top_z == pytest.approx(max(8.0, nb.roof.top()))


def test_a_locked_roof_is_fitted_to_raised_walls():
    prj, b = _house(locked=True)
    prj.set_building_height(b.id, 8.0)
    nb = prj.building(b.id)
    assert nb.roof.eave == pytest.approx(8.0) and nb.roof.spec.locked is True


def test_a_wall_pushed_out_takes_only_its_gables_triangle_along():
    prj, b = _house()
    c = np.asarray(b.polygon.exterior.coords)
    edge = next(i for i in range(len(c) - 1) if abs(c[i, 0] - 10) < 1e-9 and abs(c[i + 1, 0] - 10) < 1e-9)
    prj.push_pull_wall(b.id, 0, edge, 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0)
    X = nb.roof.solid.vertices[:, 0]
    assert float(X.max()) == pytest.approx(12.0, abs=1e-6) and np.any(np.abs(X - 10.4) < 1e-6)  # the eaves stay
    assert nb.roof.spec.locked is False and nb.roof.parametric


def test_a_wall_pushed_out_leaves_a_detached_free_roof_as_it_is():
    prj, b = _house()
    prj.move_items([b.id], [], 2.0, 0.0, 0.0, base=prj.roof_pose(b.id))
    before = prj.building(b.id).roof.solid.vertices.copy()
    c = np.asarray(b.polygon.exterior.coords)
    edge = next(i for i in range(len(c) - 1) if abs(c[i, 0] - 10) < 1e-9 and abs(c[i + 1, 0] - 10) < 1e-9)
    prj.push_pull_wall(b.id, 0, edge, 2.0)
    nb = prj.building(b.id)
    assert nb.polygon.bounds[2] == pytest.approx(12.0) and np.allclose(nb.roof.solid.vertices, before)


def test_locking_fits_the_roof_on_its_walls_in_one_undo_step():
    prj, b = _house()
    prj.set_building_height(b.id, 8.0)
    steps = len(prj._undo)
    nb = prj.set_roof_locked(b.id, True)
    assert len(prj._undo) == steps + 1
    assert nb.roof.spec.locked is True and nb.roof.eave == pytest.approx(8.0)
    prj.undo()
    assert prj.building(b.id).roof.spec.locked is False and prj.building(b.id).roof.eave == pytest.approx(6.0)


def test_unlocking_leaves_the_roof_where_it_is():
    prj, b = _house(locked=True)
    before = prj.building(b.id).roof.solid.vertices.copy()
    nb = prj.set_roof_locked(b.id, False)
    assert nb.roof.spec.locked is False and np.allclose(nb.roof.solid.vertices, before)


def test_a_building_without_a_roof_piece_has_no_roof_to_lock():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0)
    with pytest.raises(ValueError):
        prj.set_roof_locked(b.id, True)


def test_a_new_type_keeps_the_lock():
    prj, b = _house(locked=True)
    assert prj.set_roof(b.id, RoofSpec("hip")).roof.spec.locked is True


def test_a_free_roof_saves_as_before_and_a_locked_one_says_so():
    _prj, b = _house()
    assert "locked" not in _building_row(b)["roof"]["spec"]
    _prj, lb = _house(locked=True)
    row = _building_row(lb)
    assert row["roof"]["spec"]["locked"] is True
    assert _building_from_row(row).roof.spec.locked is True


def test_old_files_open_with_free_roofs(tmp_path):
    prj, b = _house(locked=True)
    row = _building_row(b)
    del row["roof"]["spec"]["locked"]  # as saved before the lock
    assert _building_from_row(row).roof.spec.locked is False


def test_moving_the_whole_building_takes_a_free_roof_along():
    prj, b = _house()
    x0, x1 = _span(b.roof, 0)
    prj.move_items([b.id], [], 3.0, 0.0)
    nb = prj.building(b.id)
    assert _span(nb.roof, 0) == pytest.approx((x0 + 3.0, x1 + 3.0))


# =========================================================================== height and width typed
def test_roof_size_is_its_width_length_and_ridge_height():
    _prj, b = _house()
    s = roof_alone.size_of(b.roof)
    assert s["width"] == pytest.approx(6.8) and s["length"] == pytest.approx(10.8)
    assert s["height"] == pytest.approx(np.tan(np.radians(30)) * 3.0)


def test_a_typed_width_stretches_a_free_roof_about_its_middle():
    prj, b = _house()
    walls = _walls(b)
    nb = prj.set_roof_size(b.id, width=8.0)
    s = roof_alone.size_of(nb.roof)
    assert s["width"] == pytest.approx(8.0) and s["length"] == pytest.approx(10.8)
    assert s["height"] == pytest.approx(b.roof.spec.rise)  # the ridge stays as high
    assert nb.roof.parametric and nb.roof.spec.kind == "gable" and nb.roof.spec.overhang == pytest.approx(0.4)
    assert _span(nb.roof, 1) == pytest.approx((-1.0, 7.0))  # both eaves out by 0.6
    _same_walls(nb, walls)


def test_a_typed_length_stretches_it_along_the_ridge():
    prj, b = _house()
    nb = prj.set_roof_size(b.id, length=12.0)
    assert roof_alone.size_of(nb.roof)["length"] == pytest.approx(12.0)
    assert _span(nb.roof, 0) == pytest.approx((-1.0, 11.0))


def test_a_typed_height_sets_the_ridge_height():
    prj, b = _house()
    walls = _walls(b)
    nb = prj.set_roof_size(b.id, height=3.0)
    assert nb.roof.spec.rise == pytest.approx(3.0) and nb.roof.spec.kind == "gable"
    assert roof_alone.size_of(nb.roof)["height"] == pytest.approx(3.0)
    _same_walls(nb, walls)


def test_a_flat_roofs_height_is_its_thickness():
    prj, b = _house(RoofSpec("flat"))
    nb = prj.set_roof_size(b.id, height=0.5)
    assert nb.roof.spec.thickness == pytest.approx(0.5) and roof_alone.size_of(nb.roof)["height"] == pytest.approx(0.5)


def test_a_hand_made_roofs_height_stretches_it_up_from_its_eaves():
    prj, b = _house()
    prj.roof_face_edit(b.id, lambda s: s)  # now hand-made
    hb = prj.building(b.id)
    h0 = roof_alone.size_of(hb.roof)["height"]
    nb = prj.set_roof_size(b.id, height=2 * h0)
    assert not nb.roof.parametric
    assert roof_alone.size_of(nb.roof)["height"] == pytest.approx(2 * h0)
    seat = np.abs(hb.roof.solid.vertices[:, 2] - hb.roof.eave) < 1e-6  # where it sits on the walls: stays there
    assert seat.any() and np.allclose(nb.roof.solid.vertices[seat, 2], hb.roof.eave)


def test_a_locked_roof_refuses_a_typed_width_but_takes_a_height():
    prj, b = _house(locked=True)
    with pytest.raises(ValueError, match="unlock"):
        prj.set_roof_size(b.id, width=8.0)
    assert prj.set_roof_size(b.id, height=2.5).roof.spec.rise == pytest.approx(2.5)


def test_a_width_inside_the_overhangs_is_refused():
    prj, b = _house()
    steps = len(prj._undo)
    with pytest.raises(ValueError):
        prj.set_roof_size(b.id, width=0.5)
    assert len(prj._undo) == steps


# =========================================================================== Push/Pull on the roof alone
def test_push_pull_up_on_a_free_slope_raises_the_ridge_and_leaves_the_walls():
    prj, b = _house()
    walls = _walls(b)
    p, n = _face(b.roof, (0.0, -0.5, 0.866))
    nb = prj.push_pull_face(b.id, p, n, 1.0)
    assert nb.roof.parametric and nb.roof.spec.rise == pytest.approx(b.roof.spec.rise + 1.0)
    _same_walls(nb, walls)


def test_push_pull_on_a_free_flat_top_thickens_it():
    prj, b = _house(RoofSpec("flat"))
    p, n = _face(b.roof, (0.0, 0.0, 1.0))
    nb = prj.push_pull_face(b.id, p, n, 0.3)
    assert nb.roof.parametric and nb.roof.spec.thickness == pytest.approx(0.5)


def test_push_pull_on_a_free_gable_end_lengthens_the_roof_on_that_side():
    prj, b = _house()
    walls = _walls(b)
    p, n = _face(b.roof, (1.0, 0.0, 0.0))
    nb = prj.push_pull_face(b.id, p, n, 1.0)
    assert _span(nb.roof, 0) == pytest.approx((-0.4, 11.4)) and nb.roof.parametric
    _same_walls(nb, walls)


def test_push_pull_on_a_free_fascia_widens_the_roof_on_that_side():
    prj, b = _house()
    p, n = _face(b.roof, (0.0, -1.0, 0.0))
    nb = prj.push_pull_face(b.id, p, n, 0.5)
    assert _span(nb.roof, 1) == pytest.approx((-0.9, 6.4))


def test_push_pull_on_a_locked_gable_end_pushes_the_wall_as_before():
    prj, b = _house(locked=True)
    p, n = _face(b.roof, (1.0, 0.0, 0.0), outer=False)  # the gable triangle, standing on the wall
    nb = prj.push_pull_face(b.id, p, n, 1.0)
    assert nb.polygon.bounds[2] == pytest.approx(11.0) and nb.roof.eave == pytest.approx(6.0)


def test_roof_pushed_draws_without_changing_the_project():
    prj, b = _house()
    steps = len(prj._undo)
    p, n = _face(b.roof, (0.0, -0.5, 0.866))
    nb = prj.roof_pushed(b.id, p, n, 1.0)
    assert nb.roof.spec.rise == pytest.approx(b.roof.spec.rise + 1.0)
    assert prj.building(b.id).roof.spec.rise == pytest.approx(b.roof.spec.rise) and len(prj._undo) == steps


# =========================================================================== Move / Rotate / Scale the roof alone
def test_moving_the_roof_alone_leaves_the_walls():
    prj, b = _house()
    walls = _walls(b)
    prj.move_items([b.id], [], 2.0, 0.0, 1.0, base=prj.roof_pose(b.id))
    nb = prj.building(b.id)
    assert _span(nb.roof, 0) == pytest.approx((1.6, 12.4)) and nb.roof.eave == pytest.approx(7.0)
    assert nb.roof.parametric
    _same_walls(nb, walls)
    prj.undo()
    assert _span(prj.building(b.id).roof, 0) == pytest.approx((-0.4, 10.4))


def test_a_moved_free_roof_keeps_its_place_when_its_settings_change():
    prj, b = _house()
    prj.move_items([b.id], [], 2.0, 0.0, base=prj.roof_pose(b.id))
    nb = prj.change_roof(b.id, pitch=40.0)
    assert _span(nb.roof, 0) == pytest.approx((1.6, 12.4))


def test_turning_the_roof_alone():
    prj, b = _house()
    prj.rotate_items([b.id], [], 90.0, origin=(5.0, 3.0), base=prj.roof_pose(b.id))
    nb = prj.building(b.id)
    assert _span(nb.roof, 0) == pytest.approx((5.0 - 3.4, 5.0 + 3.4))
    assert nb.polygon.bounds == pytest.approx((0, 0, 10, 6))


def test_stretching_the_roof_alone_keeps_it_a_type_roof():
    prj, b = _house()
    walls = _walls(b)
    stretch.stretch_items(prj, [b.id], [], (1.0, 2.0, 1.0), np.array([5.0, 3.0, 6.0]), base=prj.roof_pose(b.id))
    nb = prj.building(b.id)
    assert nb.roof.parametric and nb.roof.spec.kind == "gable"
    assert _span(nb.roof, 1)[1] - _span(nb.roof, 1)[0] > 12.0
    _same_walls(nb, walls)


def test_a_roof_poses_bounds_are_the_roofs():
    prj, b = _house()
    lo, hi = prj._pose_bounds(prj.roof_pose(b.id))
    assert lo[2] == pytest.approx(float(b.roof.solid.vertices[:, 2].min()))
    assert hi[2] == pytest.approx(b.roof.top()) and lo[0] == pytest.approx(-0.4)


def test_push_pull_refused_on_a_roof_face_that_is_not_there():
    prj, b = _house()
    with pytest.raises(FaceError):
        prj.roof_pushed(b.id, np.array([50.0, 50.0, 50.0]), np.array([0.0, 0.0, 1.0]), 1.0)


def test_a_spires_height_is_typed():
    prj, b = _house(RoofSpec("spire"))
    nb = prj.set_roof_size(b.id, height=6.0)
    assert nb.roof.spec.kind == "spire" and roof_alone.size_of(nb.roof)["height"] == pytest.approx(6.0)


def test_a_drawn_roofs_height_raises_its_ridge():
    prj, b = _house(RoofSpec("drawn", ridge=((2, 3, 8.0), (8, 3, 8.0))))
    nb = prj.set_roof_size(b.id, height=3.0)
    assert nb.roof.spec.kind == "drawn" and max(p[2] for p in nb.roof.spec.ridge) == pytest.approx(9.0)


def test_a_hand_made_roofs_width_stretches_it():
    prj, b = _house()
    hb = prj.roof_face_edit(b.id, lambda s: s)
    nb = prj.set_roof_size(b.id, width=8.0)
    assert not nb.roof.parametric and roof_alone.size_of(nb.roof)["width"] == pytest.approx(8.0)
    assert roof_alone.size_of(nb.roof)["length"] == pytest.approx(roof_alone.size_of(hb.roof)["length"])
