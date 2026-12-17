"""Report 12 regressions: roof gable ends stay strictly aligned to their walls when walls are pushed/pulled, live
Push/Pull drag preview matches committed geometry with zero snap-back for both aligned and free roofs,
align_roof_to_walls snaps detached roofs flush in one undo step, and locked/free states round-trip cleanly."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import Point, box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.outlines import WALL
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec

D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])


def _screen(p):
    x, y, z = (float(c) for c in np.asarray(p, float)[:3])
    return 100 * x + 30 * y, 100 * z + 30 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100 * D, D


def _assert_gable_ends_flush_with_walls(b, tol=1e-4):
    """Assert every flush vertical end face (gable triangles, shed high wall) sits strictly coplanar (<= tol) with
    the building's walls' top outline, and only the overhang slab extends beyond the walls."""
    r = b.roof
    assert r is not None
    F, eave = roofs.walls_top(b.solid, b.polygon, b.roof_z)
    assert r.fits(F, eave)
    assert abs(r.eave - eave) <= tol
    s = r.solid
    N = s.normals()
    kinds = r.kinds()
    flush_faces = [f for f in range(len(s.faces)) if Project._flush(r, f)]
    assert flush_faces, f"Expected flush gable/wall end faces on {r.spec.kind} roof"
    boundary = F.boundary
    x0, y0, x1, y1 = F.bounds
    for f in flush_faces:
        assert kinds[f] == WALL
        verts = s.vertices[s.faces[f][0]]
        assert abs(float(verts[:, 2].min()) - eave) <= tol
        for v in verts:
            assert boundary.distance(Point(float(v[0]), float(v[1]))) <= tol
    # Also confirm overhang slab extends symmetrically around F by spec.overhang
    ov = float(r.spec.overhang or 0.0)
    rx0, rx1 = float(s.vertices[:, 0].min()), float(s.vertices[:, 0].max())
    ry0, ry1 = float(s.vertices[:, 1].min()), float(s.vertices[:, 1].max())
    assert abs(rx0 - (x0 - ov)) <= tol and abs(rx1 - (x1 + ov)) <= tol
    assert abs(ry0 - (y0 - ov)) <= tol and abs(ry1 - (y1 + ov)) <= tol
    # Joined walls + roof solid must remain closed and valid
    assert roofs.whole(b).is_closed()


def _solid_signature(s):
    """Canonical sorted vertex set + volume + bounds for comparing live preview vs committed solid."""
    pts = np.unique(np.round(np.asarray(s.vertices, float), 5), axis=0)
    return pts, float(s.volume()), (s.vertices.min(axis=0), s.vertices.max(axis=0))


def _assert_solids_match(a, b, tol=1e-4):
    pts_a, vol_a, (lo_a, hi_a) = _solid_signature(a)
    pts_b, vol_b, (lo_b, hi_b) = _solid_signature(b)
    assert vol_a == pytest.approx(vol_b, abs=1e-3)
    assert np.allclose(lo_a, lo_b, atol=tol)
    assert np.allclose(hi_a, hi_b, atol=tol)
    assert pts_a.shape == pts_b.shape
    assert np.allclose(pts_a, pts_b, atol=tol)


# =========================================================================== 1. Default alignment & wall push/pull
@pytest.mark.parametrize("kind", ["gable", "shed", "gambrel", "butterfly", "hip", "flat"])
def test_new_roofs_default_to_sitting_flush_aligned(kind):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    nb = prj.set_roof(b.id, RoofSpec(kind))
    assert nb.roof.spec.locked is False
    assert nb.roof.fits(*roofs.walls_top(nb.solid, nb.polygon, nb.roof_z))


@pytest.mark.parametrize("kind", ["gable", "shed"])
@pytest.mark.parametrize("wall_pt,normal,dist,expected_bounds", [
    ((10.0, 3.0, 3.0), (1.0, 0.0, 0.0), 2.5, (0.0, 0.0, 12.5, 6.0)),   # east gable end outward
    ((10.0, 3.0, 3.0), (1.0, 0.0, 0.0), -2.5, (0.0, 0.0, 7.5, 6.0)),   # east gable end inward
    ((0.0, 3.0, 3.0), (-1.0, 0.0, 0.0), 1.5, (-1.5, 0.0, 10.0, 6.0)),  # west gable end outward
    ((0.0, 3.0, 3.0), (-1.0, 0.0, 0.0), -1.5, (1.5, 0.0, 10.0, 6.0)),  # west gable end inward
    ((5.0, 6.0, 3.0), (0.0, 1.0, 0.0), 2.0, (0.0, 0.0, 10.0, 8.0)),    # north side wall outward
    ((5.0, 6.0, 3.0), (0.0, 1.0, 0.0), -1.5, (0.0, 0.0, 10.0, 4.5)),   # north side wall inward
    ((5.0, 0.0, 3.0), (0.0, -1.0, 0.0), 2.0, (0.0, -2.0, 10.0, 6.0)),  # south side wall outward
    ((5.0, 0.0, 3.0), (0.0, -1.0, 0.0), -1.5, (0.0, 1.5, 10.0, 6.0)),  # south side wall inward
])
def test_gable_and_shed_ends_stay_flush_on_all_four_walls(kind, wall_pt, normal, dist, expected_bounds):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec(kind, locked=True))
    nb = prj.push_pull_face(b.id, wall_pt, normal, dist)
    assert nb.polygon.bounds == pytest.approx(expected_bounds, abs=1e-4)
    _assert_gable_ends_flush_with_walls(nb)


@pytest.mark.parametrize("kind", ["gable", "shed"])
def test_pushing_gable_wall_past_square_preserves_ridge_orientation_and_flush_ends(kind):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    b = prj.set_roof(b.id, RoofSpec(kind, locked=True))
    _c0, _a0, b0, _L0, _W0 = b.roof.axes()

    # Push east gable end inward 5 m so building becomes 5 x 6 (shorter along ridge than across it)
    nb = prj.push_pull_face(b.id, (10.0, 3.0, 3.0), (1.0, 0.0, 0.0), -5.0)
    assert nb.polygon.bounds == pytest.approx((0.0, 0.0, 5.0, 6.0), abs=1e-4)
    _c1, _a1, b1, _L1, _W1 = nb.roof.axes()
    assert float(b0 @ b1) == pytest.approx(1.0, abs=1e-6)
    _assert_gable_ends_flush_with_walls(nb)

    # Pull north side wall outward 6 m so building becomes 5 x 12; orientation still preserved
    nb2 = prj.push_pull_face(b.id, (2.5, 6.0, 3.0), (0.0, 1.0, 0.0), 6.0)
    assert nb2.polygon.bounds == pytest.approx((0.0, 0.0, 5.0, 12.0), abs=1e-4)
    _c2, _a2, b2, _L2, _W2 = nb2.roof.axes()
    assert float(b0 @ b2) == pytest.approx(1.0, abs=1e-6)
    _assert_gable_ends_flush_with_walls(nb2)


@pytest.mark.parametrize("kind", ["gable", "shed"])
def test_pushing_flush_gable_triangle_directly_keeps_wall_and_gable_flush(kind):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec(kind, locked=True))
    nb = prj.push_pull_face(b.id, (10.0, 3.0, 6.4), (1.0, 0.0, 0.0), -2.0)
    assert nb.polygon.bounds == pytest.approx((0.0, 0.0, 8.0, 6.0), abs=1e-4)
    _assert_gable_ends_flush_with_walls(nb)


# =========================================================================== 2. Live drag preview vs commit (zero snap-back)
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._grip_ray = w._display_ray = _ray
    w._grip_screen = _screen
    w._label_display = lambda p: _screen(p)[:2]
    w._grip_keys = lambda: (False, False)
    w._view_at = lambda x, y: w.main_view
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    yield w
    w._may_close = lambda: True
    w.close()


def _setup_window_building(win, kind, locked, hit_pos, hit_normal):
    b = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win.project.set_roof(b.id, RoofSpec(kind, locked=locked))
    win._after_model_change()
    win.set_mode("pushpull")
    hit = {"bid": b.id, "mid": None, "pos": np.asarray(hit_pos, float), "normal": np.asarray(hit_normal, float)}
    d = win._begin_face_drag(hit, win.project.building(b.id))
    assert d is not None
    d["base"] = win.project.building_pose([b.id])
    return b.id, d


@pytest.mark.parametrize("kind", ["gable", "shed"])
@pytest.mark.parametrize("locked", [True, False])
@pytest.mark.parametrize("hit_pos,normal,delta_screen", [
    ((10.0, 3.0, 3.0), (1.0, 0.0, 0.0), (200.0, 0.0)),   # east gable wall pulled +2 m
    ((10.0, 3.0, 3.0), (1.0, 0.0, 0.0), (-200.0, 0.0)),  # east gable wall pushed -2 m
    ((5.0, 0.0, 3.0), (0.0, -1.0, 0.0), (-60.0, -60.0)),  # south side wall dragged
])
def test_live_push_pull_preview_matches_committed_solid_with_zero_snap_back(
    win, kind, locked, hit_pos, normal, delta_screen
):
    bid, d = _setup_window_building(win, kind, locked, hit_pos, normal)
    roof_verts_before = win.project.building(bid).roof.solid.vertices.copy()
    sx0, sy0 = _screen(hit_pos)[:2]
    o, ray = _ray(sx0 + delta_screen[0], sy0 + delta_screen[1])

    win._face_drag_update(d, o, ray, lambda v: v)
    assert win._live is not None and win._live["solid"] is not None
    preview_solid = win._live["solid"]

    win._face_drag_commit(d)
    committed_b = win.project.building(bid)
    committed_solid = win.project.view_solid(bid)

    _assert_solids_match(preview_solid, committed_solid)
    if locked:  # fitted to the walls again; a free roof stays where it is (tests/test_push_only_the_wall.py)
        _assert_gable_ends_flush_with_walls(committed_b)


@pytest.mark.parametrize("kind", ["gable", "shed"])
def test_live_push_pull_preview_leaves_detached_free_roof_stationary(win, kind):
    hit_pos = (10.0, 3.0, 3.0)
    normal = (1.0, 0.0, 0.0)
    b = win.project.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    win.project.set_roof(b.id, RoofSpec(kind, locked=False))
    win.project.move_items([b.id], [], 2.0, 0.0, 0.0, base=win.project.roof_pose(b.id))
    win._after_model_change()
    win.set_mode("pushpull")
    hit = {"bid": b.id, "mid": None, "pos": np.asarray(hit_pos, float), "normal": np.asarray(normal, float)}
    d = win._begin_face_drag(hit, win.project.building(b.id))
    assert d is not None
    d["base"] = win.project.building_pose([b.id])
    roof_verts_before = win.project.building(b.id).roof.solid.vertices.copy()
    sx0, sy0 = _screen(hit_pos)[:2]
    o, ray = _ray(sx0 + 200.0, sy0)

    win._face_drag_update(d, o, ray, lambda v: v)
    preview_solid = win._live["solid"]
    win._face_drag_commit(d)
    committed_b = win.project.building(b.id)
    committed_solid = win.project.view_solid(b.id)

    _assert_solids_match(preview_solid, committed_solid)
    assert np.allclose(committed_b.roof.solid.vertices, roof_verts_before, atol=1e-5)


@pytest.mark.parametrize("kind", ["gable", "shed"])
def test_live_push_pull_on_locked_flush_gable_triangle_matches_commit(win, kind):
    hit_pos = (10.0, 3.0, 6.4)
    normal = (1.0, 0.0, 0.0)
    bid, d = _setup_window_building(win, kind, True, hit_pos, normal)
    sx0, sy0 = _screen(hit_pos)[:2]
    o, ray = _ray(sx0 - 200.0, sy0)  # push inward 2 m

    win._face_drag_update(d, o, ray, lambda v: v)
    preview_solid = win._live["solid"]

    win._face_drag_commit(d)
    committed_b = win.project.building(bid)
    committed_solid = win.project.view_solid(bid)

    assert committed_b.polygon.bounds == pytest.approx((0.0, 0.0, 8.0, 6.0), abs=1e-4)
    _assert_solids_match(preview_solid, committed_solid)
    _assert_gable_ends_flush_with_walls(committed_b)


# =========================================================================== 3. Project.align_roof_to_walls + undo
@pytest.mark.parametrize("kind", ["gable", "shed"])
def test_align_roof_to_walls_snaps_detached_free_roof_flush_with_one_undo_step(kind):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec(kind, locked=False))
    # Detach free roof by moving it 3 m off the walls
    prj.move_items([b.id], [], 3.0, 0.0, 0.0, base=prj.roof_pose(b.id))
    detached = prj.building(b.id)
    detached_verts = detached.roof.solid.vertices.copy()
    assert not detached.roof.fits(*roofs.walls_top(detached.solid, detached.polygon, detached.roof_z))

    steps = len(prj._undo)
    aligned = prj.align_roof_to_walls(b.id)
    assert len(prj._undo) == steps + 1
    assert aligned.roof.spec.locked is False  # preserves unlocked setting
    _assert_gable_ends_flush_with_walls(aligned)

    # Idempotent when already aligned (adds no extra undo step)
    prj.align_roof_to_walls(b.id)
    assert len(prj._undo) == steps + 1

    # Single undo restores the detached state
    assert prj.undo()
    restored = prj.building(b.id)
    assert restored.roof.spec.locked is False
    assert np.allclose(restored.roof.solid.vertices, detached_verts)


def test_align_roof_to_walls_snaps_moved_hand_made_roof_back():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", locked=False))
    prj.roof_face_edit(b.id, lambda s: s)  # hand-made custom roof
    prj.move_items([b.id], [], 3.0, -2.0, 1.5, base=prj.roof_pose(b.id))
    moved = prj.building(b.id)
    assert moved.roof.eave == pytest.approx(7.5)

    aligned = prj.align_roof_to_walls(b.id)
    assert aligned.roof.eave == pytest.approx(6.0)
    assert aligned.roof.outline.bounds == pytest.approx((0.0, 0.0, 10.0, 6.0))
    assert float(aligned.roof.solid.vertices[:, 0].min()) == pytest.approx(-0.4, abs=1e-4)
    assert float(aligned.roof.solid.vertices[:, 0].max()) == pytest.approx(10.4, abs=1e-4)


# =========================================================================== 4. Save / Load round-trip
def test_save_load_round_trips_both_locked_and_free_roofs(tmp_path):
    prj = Project()
    b_locked = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b_locked.id, RoofSpec("gable", locked=True))
    b_free = prj.add_building(box(20, 0, 30, 6), 6.0, base_z=0.0)
    prj.set_roof(b_free.id, RoofSpec("shed", locked=False))

    path = tmp_path / "roof_lock_roundtrip.ptsm"
    prj.save(path)
    loaded = Project.open(path)

    lb = loaded.building(b_locked.id)
    fb = loaded.building(b_free.id)
    assert lb.roof.spec.locked is True and lb.roof.spec.kind == "gable"
    assert fb.roof.spec.locked is False and fb.roof.spec.kind == "shed"
