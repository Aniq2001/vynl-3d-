"""Direct resize/rotate grips on ground photos, flat-Z photo moving, simultaneous move+scale in Scale mode,
and SketchUp-style 2-click / click-drag placement for non-georeferenced .tif / ground photos."""
from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project
from postterra_sketchmapper.ui.photo_grips import (
    ROTATE_GRIP,
    corners_for_placement,
    is_only_photo_grounds,
    is_photo_ground,
    parse_photo_size_text,
    photo_grip_points,
    photo_world_corners,
    resize_photo_matrix,
    rotate_photo_matrix,
    set_photo_size_matrix,
)


def _sample_image(w: int = 80, h: int = 40) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 200
    img[:, :, 1] = 150
    img[:, :, 2] = 90
    return img


def _write_plain_tif(path, w: int = 80, h: int = 40):
    Image.fromarray(_sample_image(w, h)).save(path, format="TIFF")
    return path


def _make_box_model(mid: int = 99) -> ModelObject:
    verts = np.array(
        [
            [0, 0, 0],
            [2, 0, 0],
            [2, 2, 0],
            [0, 2, 0],
            [0, 0, 2],
            [2, 0, 2],
            [2, 2, 2],
            [0, 2, 2],
        ],
        float,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
        ],
        int,
    )
    return ModelObject(id=mid, name="Box", parts=[MeshPart(name="box", vertices=verts, faces=faces)], matrix=np.eye(4))


def _dims(m: ModelObject) -> tuple[float, float, float]:
    c = photo_world_corners(m)
    w = float(np.linalg.norm(c[1] - c[0]))
    h = float(np.linalg.norm(c[0] - c[3]))
    z = float(np.mean(c[:, 2]))
    return w, h, z


# =========================================================================== pure geometry & project helpers
def test_is_photo_ground_and_only_photo_grounds(tmp_path):
    prj = Project()
    tif = _write_plain_tif(tmp_path / "plan.tif")
    photo = prj.add_photo_ground(tif, local_corners=[[0, 10], [20, 10], [20, 0], [0, 0]])
    cube = _make_box_model(mid=prj._next_model_id())
    prj.models.append(cube)
    bld = prj.add_building(box(0, 0, 5, 5), 4.0)

    assert is_photo_ground(photo)
    assert not is_photo_ground(cube)
    assert not is_photo_ground(None)

    assert is_only_photo_grounds(prj, [], [photo.id])
    assert not is_only_photo_grounds(prj, [], [])
    assert not is_only_photo_grounds(prj, [bld.id], [photo.id])
    assert not is_only_photo_grounds(prj, [], [photo.id, cube.id])
    assert not is_only_photo_grounds(prj, [], [cube.id])


def test_add_photo_ground_local_corners_keeps_location_and_offset(tmp_path):
    prj = Project()
    tif = _write_plain_tif(tmp_path / "site.tif")
    corners = np.array([[5.0, 18.0], [25.0, 18.0], [25.0, 8.0], [5.0, 8.0]], float)
    steps = len(prj._undo)

    before_loc = (prj.location.epsg, prj.location.lat, prj.location.lon)
    before_off = np.array(prj.offset, float)
    m = prj.add_photo_ground(tif, local_corners=corners)
    assert (prj.location.epsg, prj.location.lat, prj.location.lon) == before_loc
    np.testing.assert_allclose(prj.offset, before_off)
    assert len(prj._undo) == steps + 1
    got = photo_world_corners(m)
    np.testing.assert_allclose(got[:, :2], corners, atol=1e-6)
    np.testing.assert_allclose(got[:, 2], prj.ground_z() + 0.005, atol=1e-6)

    with pytest.raises(ValueError):
        prj.add_photo_ground(tif, local_corners=[[0, 0], [1, 1]])
    with pytest.raises(ValueError):
        prj.add_photo_ground(tif, local_corners=[[0, np.nan], [1, 0], [1, 1], [0, 1]])


def test_resize_rotate_and_exact_size_math(tmp_path):
    prj = Project()
    tif = _write_plain_tif(tmp_path / "plan.tif", w=80, h=40)
    m = prj.add_photo_ground(tif, local_corners=[[0, 10], [20, 10], [20, 0], [0, 0]])
    verts = np.array(m.parts[0].vertices, float)
    base = np.array(m.matrix, float)

    grips = photo_grip_points(photo_world_corners(m))
    assert len(grips) == 9
    assert grips[ROTATE_GRIP][1] > 10.0

    # Corner 1 (UR at (20, 10)) dragged to (40, 20): aspect-locked 2:1 -> 40 x 20, LL (0, 0) anchored
    mat, nw, nh = resize_photo_matrix(base, verts, 1, np.array([40.0, 20.0, 0.0]), free=False, by_center=False)
    assert math.isclose(nw, 40.0, abs_tol=1e-5)
    assert math.isclose(nh, 20.0, abs_tol=1e-5)
    m.matrix = mat
    c = photo_world_corners(m)
    np.testing.assert_allclose(c[3, :2], [0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(c[1, :2], [40.0, 20.0], atol=1e-5)

    # Corner 1 free stretch (Shift): independent width & height
    mat_free, fw, fh = resize_photo_matrix(base, verts, 1, np.array([30.0, 25.0, 0.0]), free=True, by_center=False)
    assert math.isclose(fw, 30.0, abs_tol=1e-5)
    assert math.isclose(fh, 25.0, abs_tol=1e-5)
    m.matrix = mat_free

    # Corner 1 about centre (Ctrl): centre stays at (10, 5)
    mat_ctr, cw, ch = resize_photo_matrix(base, verts, 1, np.array([30.0, 15.0, 0.0]), free=False, by_center=True)
    m.matrix = mat_ctr
    c_ctr = photo_world_corners(m)
    np.testing.assert_allclose(c_ctr.mean(axis=0)[:2], [10.0, 5.0], atol=1e-5)
    assert math.isclose(cw, 40.0, abs_tol=1e-5)
    assert math.isclose(ch, 20.0, abs_tol=1e-5)

    # Right side midpoint (handle 6) stretches width only, keeping height = 10 and left edge x = 0
    mat_side, sw, sh = resize_photo_matrix(base, verts, 6, np.array([35.0, 5.0, 0.0]))
    assert math.isclose(sw, 35.0, abs_tol=1e-5)
    assert math.isclose(sh, 10.0, abs_tol=1e-5)
    m.matrix = mat_side
    c_side = photo_world_corners(m)
    np.testing.assert_allclose(c_side[0, 0], 0.0, atol=1e-5)
    np.testing.assert_allclose(c_side[1, 0], 35.0, atol=1e-5)

    # Rotate 35 deg then resize along rotated local axes: stays rectangular and preserves angle
    rot = rotate_photo_matrix(base, verts, 35.0)
    m.matrix = rot
    w_rot, h_rot, _ = _dims(m)
    assert math.isclose(w_rot, 20.0, abs_tol=1e-5)
    assert math.isclose(h_rot, 10.0, abs_tol=1e-5)
    c_rot = photo_world_corners(m)
    u_dir = (c_rot[1] - c_rot[0]) / np.linalg.norm(c_rot[1] - c_rot[0])
    target_pt = c_rot[3] + 30.0 * u_dir + 15.0 * ((c_rot[0] - c_rot[3]) / np.linalg.norm(c_rot[0] - c_rot[3]))
    mat_rot_resized, rw, rh = resize_photo_matrix(rot, verts, 1, target_pt, free=False)
    assert math.isclose(rw, 30.0, abs_tol=1e-4)
    assert math.isclose(rh, 15.0, abs_tol=1e-4)
    m.matrix = mat_rot_resized
    c_rr = photo_world_corners(m)
    # Edges remain orthogonal
    e_u = c_rr[1] - c_rr[0]
    e_v = c_rr[0] - c_rr[3]
    assert abs(float(np.dot(e_u, e_v))) < 1e-4

    # Exact size helper
    exact_mat = set_photo_size_matrix(base, verts, 25.0, 12.5, handle_idx=1, by_center=False)
    m.matrix = exact_mat
    ew, eh, _ = _dims(m)
    assert math.isclose(ew, 25.0, abs_tol=1e-5)
    assert math.isclose(eh, 12.5, abs_tol=1e-5)


def test_corners_for_placement_and_parse_size():
    # Dragging into negative quadrant still produces ordered [UL, UR, LR, LL]
    c, w, h = corners_for_placement((10.0, 10.0), (-10.0, 0.0), aspect_wh=2.0, free=False, by_center=False)
    assert math.isclose(w, 20.0, abs_tol=1e-5)
    assert math.isclose(h, 10.0, abs_tol=1e-5)
    assert c[0, 0] < c[1, 0] and c[0, 1] > c[3, 1]

    # From centre
    c2, w2, h2 = corners_for_placement((5.0, 5.0), (15.0, 10.0), aspect_wh=2.0, free=False, by_center=True)
    np.testing.assert_allclose(c2.mean(axis=0), [5.0, 5.0], atol=1e-5)
    assert math.isclose(w2, 20.0, abs_tol=1e-5)
    assert math.isclose(h2, 10.0, abs_tol=1e-5)

    assert parse_photo_size_text("25", 2.0) == pytest.approx((25.0, 12.5))
    assert parse_photo_size_text("25m", 2.0) == pytest.approx((25.0, 12.5))
    assert parse_photo_size_text("25,18", 2.0) == pytest.approx((25.0, 18.0))
    assert parse_photo_size_text("25 x 18", 2.0) == pytest.approx((25.0, 18.0))
    assert parse_photo_size_text("hello", 2.0) is None
    assert parse_photo_size_text("-5", 2.0) is None


# =========================================================================== MainWindow integration tests
def _ortho_screen(p):
    # Top-down synthetic display mapping: world (X, Y, Z) -> display (100 + 10*X, 100 + 10*Y, Z)
    x, y, z = (float(v) for v in p)
    return np.array([100.0 + 10.0 * x, 100.0 + 10.0 * y, z], float)


def _ortho_ray(sx, sy):
    # Ray pointing straight down (-Z) from above world ((sx - 100)/10, (sy - 100)/10)
    wx = (float(sx) - 100.0) / 10.0
    wy = (float(sy) - 100.0) / 10.0
    return np.array([wx, wy, 50.0], float), np.array([0.0, 0.0, -1.0], float)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    # Deterministic projection helpers for fast offscreen handle / placement testing
    w._display_ray = _ortho_ray
    w._photo_grips_screen = lambda m: [_ortho_screen(p) for p in w._photo_grips_world(m)]
    w._photo_modifiers = lambda: (False, False)
    w._view_at = lambda x, y: w.main_view
    w._in_plan = lambda x, y: False
    w._ground_point = lambda x, y: np.array([(float(x) - 100.0) / 10.0, (float(y) - 100.0) / 10.0, w.project.ground_z()], float)
    yield w
    w._may_close = lambda: True
    w.close()


def _add_selected_photo(win, tmp_path, corners=None):
    tif = _write_plain_tif(tmp_path / "map.tif", w=80, h=40)
    if corners is None:
        corners = [[0.0, 10.0], [20.0, 10.0], [20.0, 0.0], [0.0, 0.0]]
    m = win.project.add_photo_ground(tif, local_corners=corners)
    win._after_model_change()
    win.selected_models = {m.id}
    win._model_selection_changed()
    return m


def test_direct_grips_resize_rotate_vcb_esc_undo_and_lock(win, tmp_path):
    m = _add_selected_photo(win, tmp_path)
    assert win.click_mode == "select"
    assert win._photo_grip_key is not None
    assert len(win._photo_grip_props) == 3

    # 1. Corner 1 (UR at (20, 10) -> screen (300, 200)) dragged to (40, 20) -> screen (500, 300)
    steps = len(win.project._undo)
    assert win._begin_photo_grip_drag(300, 200)
    win._drag_update(500, 300)
    win._end_drag()
    w1, h1, z1 = _dims(m)
    assert math.isclose(w1, 40.0, abs_tol=1e-4)
    assert math.isclose(h1, 20.0, abs_tol=1e-4)
    assert math.isclose(z1, win.project.ground_z() + 0.005, abs_tol=1e-4)
    assert len(win.project._undo) == steps + 1

    # 2. VCB exact size right after grip drag ("25" -> 25 x 12.5, then "30,15")
    win._cmd_submit("25")
    w2, h2, _ = _dims(m)
    assert math.isclose(w2, 25.0, abs_tol=1e-4)
    assert math.isclose(h2, 12.5, abs_tol=1e-4)

    win._cmd_submit("30,15")
    w3, h3, _ = _dims(m)
    assert math.isclose(w3, 30.0, abs_tol=1e-4)
    assert math.isclose(h3, 15.0, abs_tol=1e-4)

    # 3. Esc mid-drag cancels cleanly with no extra undo checkpoint
    mid = m.id
    win.undo()
    win.undo()
    win.undo()
    m = win.project.model(mid)
    assert math.isclose(_dims(m)[0], 20.0, abs_tol=1e-4)
    steps_before_esc = len(win.project._undo)
    assert win._begin_photo_grip_drag(300, 200)
    win._drag_update(450, 275)
    assert _dims(m)[0] > 25.0
    win.escape_pressed()
    assert win._drag is None
    m = win.project.model(mid)
    assert math.isclose(_dims(m)[0], 20.0, abs_tol=1e-4)
    assert len(win.project._undo) == steps_before_esc

    # 4. In Move mode, side midpoint grip (right edge (20, 5) -> screen (300, 150)) works without switching tools
    win.set_mode("movebld")
    assert win._photo_grip_key is not None
    assert win._begin_photo_grip_drag(300, 150)
    win._drag_update(400, 150)  # stretch right edge to x = 30
    win._end_drag()
    ws, hs, _ = _dims(m)
    assert math.isclose(ws, 30.0, abs_tol=1e-4)
    assert math.isclose(hs, 10.0, abs_tol=1e-4)

    # 5. Rotate handle turns photo around its centre
    rot_pt = _ortho_screen(win._photo_grips_world(m)[ROTATE_GRIP])
    ctr_before = photo_world_corners(m).mean(axis=0)
    assert win._begin_photo_grip_drag(rot_pt[0], rot_pt[1])
    # Drag rotate handle to the right of centre -> ~ -90 deg
    ctr_scr = _ortho_screen(ctr_before)
    win._drag_update(ctr_scr[0] + 100.0, ctr_scr[1])
    win._end_drag()
    ctr_after = photo_world_corners(m).mean(axis=0)
    np.testing.assert_allclose(ctr_after, ctr_before, atol=1e-4)
    assert math.isclose(_dims(m)[0], 30.0, abs_tol=1e-3)

    # 6. Locked layer hides grips and blocks resize
    win.project.set_layer_locked(m.layer, True)
    win._refresh_sections()
    assert win._photo_grip_key is None
    assert not win._begin_photo_grip_drag(300, 200)


def test_scale_mode_moves_photo_when_dragging_inside_away_from_grips(win, tmp_path):
    m = _add_selected_photo(win, tmp_path)
    win.set_mode("scalebld")
    assert win._grip_target is not None
    z0 = _dims(m)[2]
    steps = len(win.project._undo)

    # Pressing inside the photo away from green grips starts a ground-plane MOVE drag (not uniform scale!)
    hit = {"mid": m.id, "bid": None, "pos": np.array([10.0, 5.0, z0], float)}
    assert win._begin_item_drag(hit)
    assert win._drag["kind"] == "move"
    assert win._drag["free_3d"] is False

    # Drag 6m right, 4m north: screen (200, 150) -> (260, 190)
    win._drag_update(260, 190)
    win._end_drag()

    c = photo_world_corners(m)
    np.testing.assert_allclose(c.mean(axis=0)[:2], [16.0, 9.0], atol=1e-4)
    assert math.isclose(_dims(m)[0], 20.0, abs_tol=1e-4)  # unchanged size!
    assert math.isclose(_dims(m)[2], z0, abs_tol=1e-5)  # stays flat on ground!
    assert len(win.project._undo) == steps + 1

    # Single Ctrl+Z puts it back
    mid = m.id
    win.undo()
    m = win.project.model(mid)
    np.testing.assert_allclose(photo_world_corners(m).mean(axis=0)[:2], [10.0, 5.0], atol=1e-4)


def test_photo_move_stays_flat_with_free_3d_on_while_regular_3d_model_still_lifts(win, tmp_path):
    # Oblique camera so a free_3d drag changes Z if free_3d is active
    win.plotter.camera.position = (30.0, -30.0, 25.0)
    win.plotter.camera.focal_point = (10.0, 5.0, 0.0)
    win.set_free_3d(True)
    assert win.is_free_3d()

    # Add a tall building nearby to ensure surface snapping doesn't pull the photo up
    win.project.add_building(box(12, 2, 18, 8), 9.0)
    m = _add_selected_photo(win, tmp_path)
    z0 = _dims(m)[2]

    # Oblique ray pointing slightly downward across the scene
    def tilted_ray(sx, sy):
        wx = (float(sx) - 100.0) / 10.0
        wy = (float(sy) - 100.0) / 10.0
        d = np.array([-0.3, 0.3, -1.0], float)
        d /= np.linalg.norm(d)
        return np.array([wx, wy, 20.0], float) - 20.0 * d, d

    win._display_ray = tilted_ray
    # Simulate a surface snap hit on top of the 9m building
    win._freemove_pick_other_surface = lambda *a, **k: np.array([15.0, 5.0, 9.0], float)

    # 1. Select-mode drag on photo stays flat at z0
    win.set_mode("select")
    win._model_hit = lambda x, y: {"mid": m.id, "bid": None, "pos": np.array([10.0, 5.0, z0], float)}
    assert win._begin_select_move(200, 150)
    win._drag_update(250, 200)  # past drag threshold -> transitions to move
    assert win._drag["kind"] == "move"
    assert win._drag["free_3d"] is False
    win._drag_update(280, 230)
    win._end_drag()
    assert math.isclose(_dims(m)[2], z0, abs_tol=1e-5)

    # 2. Move-mode drag on photo also stays flat at z0
    win.set_mode("movebld")
    hit = {"mid": m.id, "bid": None, "pos": np.array([10.0, 5.0, z0], float)}
    assert win._begin_item_drag(hit)
    win._drag_update(310, 240)
    win._end_drag()
    assert math.isclose(_dims(m)[2], z0, abs_tol=1e-5)

    # 3. Explicit Z axis lock (as when holding Alt) CAN lift the photo intentionally
    win._freemove_alt_held = lambda: True
    assert win._begin_item_drag({"mid": m.id, "bid": None, "pos": photo_world_corners(m).mean(axis=0)})
    win._drag_update(310, 320)
    win._end_drag()
    assert abs(_dims(m)[2] - z0) > 0.1
    win._freemove_alt_held = lambda: False

    # 4. Regular 3D model STILL snaps/lifts in Free 3D mode (untouched!)
    cube = _make_box_model(mid=win.project._next_model_id())
    win.project.models.append(cube)
    win._after_model_change()
    win.selected_models = {cube.id}
    win._model_selection_changed()
    cube_z0 = float(cube.bounds()[0][2])
    assert win._begin_item_drag({"mid": cube.id, "bid": None, "pos": np.array([1.0, 1.0, 1.0], float)})
    win._drag_update(250, 200)
    win._end_drag()
    assert float(cube.bounds()[0][2]) > cube_z0 + 5.0


def test_interactive_two_click_drag_vcb_cancel_and_geotiff_auto_place(win, tmp_path):
    plain_tif = _write_plain_tif(tmp_path / "plain.tif", w=80, h=40)

    # 1. Interactive 2-click placement
    res = win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert res is None
    assert win._photo_place is not None

    # Stage 1 hover shows live ghost preview
    assert win._photo_place_move(150, 150)
    assert win._photo_place["corners"] is not None

    # Click corner 1 at (5, 5) -> screen (150, 150), release without dragging
    assert win._photo_place_press(150, 150)
    assert win._photo_place_release(150, 150)
    assert win._photo_place is not None  # still waiting for second corner

    # Move to (25, 15) -> screen (350, 250) and click corner 2 to commit
    assert win._photo_place_move(350, 250)
    assert win._photo_place_press(350, 250)
    assert win._photo_place is None
    assert len(win.project.models) == 1
    m1 = win.project.models[0]
    w1, h1, _ = _dims(m1)
    assert math.isclose(w1, 20.0, abs_tol=1e-4)
    assert math.isclose(h1, 10.0, abs_tol=1e-4)
    assert win.selected_models == {m1.id}
    assert win._photo_grip_key is not None
    assert win.project.location.epsg is None and win.project.location.lat is None
    np.testing.assert_allclose(win.project.offset, [0.0, 0.0, 0.0])

    # 2. Click-and-drag placement commits on release
    win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert win._photo_place_press(100, 100)  # world (0, 0)
    assert win._photo_place_move(400, 250)   # world (30, 15)
    assert win._photo_place_release(400, 250)
    assert win._photo_place is None
    assert len(win.project.models) == 2
    assert math.isclose(_dims(win.project.models[1])[0], 30.0, abs_tol=1e-4)

    # 3. Typing exact width during placement commits immediately
    win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert win._photo_place_press(100, 100)
    assert win._photo_place_release(100, 100)
    assert win._photo_place_move(200, 150)
    win._cmd_submit("40")
    assert win._photo_place is None
    assert len(win.project.models) == 3
    w3, h3, _ = _dims(win.project.models[2])
    assert math.isclose(w3, 40.0, abs_tol=1e-4)
    assert math.isclose(h3, 20.0, abs_tol=1e-4)

    # 4. Esc cancels placement cleanly without adding a model
    win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert win._photo_place_press(100, 100)
    win.escape_pressed()
    assert win._photo_place is None
    assert len(win.project.models) == 3

    # 5. Programmatic call (path given, interactive=None) still auto-places (selftest_more compatibility)
    m_auto = win.add_photo_ground_dialog(plain_tif)
    assert m_auto is not None
    assert win._photo_place is None
    assert len(win.project.models) == 4

    # 6. Georeferenced photo (with world file) ALWAYS auto-places even if interactive=True
    geo_tif = _write_plain_tif(tmp_path / "ortho.tif", w=80, h=40)
    (tmp_path / "ortho.tfw").write_text("0.5\n0.0\n0.0\n-0.5\n100.0\n200.0\n", encoding="utf-8")
    m_geo = win.add_photo_ground_dialog(geo_tif, interactive=True)
    assert m_geo is not None
    assert win._photo_place is None
    assert len(win.project.models) == 5


def test_two_click_release_and_sky_click_do_not_leak_to_click_at(win, tmp_path):
    """Releasing the mouse on corner 2 (or clicking sky mid-placement) must not trigger click_at."""
    from PySide6 import QtWidgets

    plain_tif = _write_plain_tif(tmp_path / "release_guard.tif", w=80, h=40)
    clicks: list[tuple[int, int, bool]] = []
    win.click_at = lambda x, y, ctrl=False, **k: clicks.append((x, y, ctrl)) or False

    class _FakeIren:
        def __init__(self, pos):
            self._pos = pos

        def GetEventPosition(self):
            return self._pos

        def GetControlKey(self):
            return 0

    win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert win._busy_opening() is True

    # Sky click (no ground intersection) during stage 1 must not leak a click on release
    orig_gp = win._ground_point
    win._ground_point = lambda x, y: None
    win._press_pos = (50, 50)
    assert win._photo_place_press(50, 50)
    assert win._photo_place_release(50, 50)
    QtWidgets.QApplication.processEvents()
    assert clicks == []
    win._ground_point = orig_gp

    # Corner 1 press + release
    win._press_pos = (150, 150)
    assert win._photo_place_press(150, 150)
    assert win._photo_place_release(150, 150)

    # Corner 2 press commits, then full _on_left_release must swallow the release so selection stays
    win._photo_place_move(350, 250)
    win._press_pos = (350, 250)
    assert win._photo_place_press(350, 250)
    assert win._photo_place is None
    assert win._busy_opening() is False
    placed = win.project.models[-1]
    assert win.selected_models == {placed.id}

    win._on_left_release(_FakeIren((350, 250)), "LeftButtonReleaseEvent")
    QtWidgets.QApplication.processEvents()
    assert clicks == []
    assert win.selected_models == {placed.id}


def test_side_grip_single_number_vcb_keeps_orthogonal_axis(win, tmp_path):
    """After dragging a side midpoint grip, typing one number updates only that stretched axis."""
    m = _add_selected_photo(win, tmp_path, corners=[[0.0, 5.0], [10.0, 5.0], [10.0, 0.0], [0.0, 0.0]])
    win.set_mode("select")

    # Right midpoint grip (handle 6): drag then type "16" -> width=16, height stays 5
    grips = win._photo_grips_screen(m)
    gx, gy = float(grips[6][0]), float(grips[6][1])
    assert win._begin_photo_grip_drag(gx, gy)
    win._drag_update(gx + 40.0, gy)
    win._end_drag()
    win._cmd_submit("16")
    w, h, _ = _dims(m)
    assert math.isclose(w, 16.0, abs_tol=1e-4)
    assert math.isclose(h, 5.0, abs_tol=1e-4)

    # Top midpoint grip (handle 5): drag then type "9" -> width stays 16, height=9
    grips = win._photo_grips_screen(m)
    gx, gy = float(grips[5][0]), float(grips[5][1])
    assert win._begin_photo_grip_drag(gx, gy)
    win._drag_update(gx, gy + 30.0)
    win._end_drag()
    win._cmd_submit("9")
    w2, h2, _ = _dims(m)
    assert math.isclose(w2, 16.0, abs_tol=1e-4)
    assert math.isclose(h2, 9.0, abs_tol=1e-4)

    # Typing an explicit W,H pair after a side drag still sets both axes
    win._cmd_submit("12,7")
    w3, h3, _ = _dims(m)
    assert math.isclose(w3, 12.0, abs_tol=1e-4)
    assert math.isclose(h3, 7.0, abs_tol=1e-4)


def test_clear_photo_grips_resets_hover_cursor_and_rejects_degenerate_corners(win, tmp_path):
    """Deselecting a photo clears any grip hover cursor, and zero-area local_corners raises ValueError."""
    from PySide6.QtCore import Qt

    m = _add_selected_photo(win, tmp_path, corners=[[0.0, 5.0], [10.0, 5.0], [10.0, 0.0], [0.0, 0.0]])
    win.set_mode("select")
    grips = win._photo_grips_screen(m)
    assert win._photo_grip_cursor(float(grips[4][0]), float(grips[4][1])) is True
    assert win.plotter.interactor.cursor().shape() == Qt.PointingHandCursor

    # Deselecting hides grips and restores the default viewport cursor
    win.selected_models.clear()
    win._model_selection_changed()
    assert win._photo_grip_key is None
    assert win.plotter.interactor.cursor().shape() != Qt.PointingHandCursor

    # Zero-area / collinear local_corners must be rejected
    tif = _write_plain_tif(tmp_path / "degen.tif")
    with pytest.raises(ValueError, match="non-zero area"):
        win.project.add_photo_ground(tif, local_corners=[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="non-zero area"):
        win.project.add_photo_ground(tif, local_corners=[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])


def test_placement_clears_building_selection_and_layer_hide_lock_updates_grips(win, tmp_path):
    """Placing a photo clears stale building selection; locking/hiding layers or models clears grips."""
    b = win.project.add_building(box(0, 0, 5, 5), 6.0)
    win._after_model_change()
    win._set_selection({b.id}, set())
    assert win._selected_building_ids() == [b.id]

    plain_tif = _write_plain_tif(tmp_path / "clears_bld.tif", w=80, h=40)

    # 1. Interactive placement clears stale building selection so grips appear immediately
    win.add_photo_ground_dialog(plain_tif, interactive=True)
    assert win._photo_place_press(150, 150)
    assert win._photo_place_release(150, 150)
    assert win._photo_place_move(350, 250)
    assert win._photo_place_press(350, 250)
    m1 = win.project.models[-1]
    assert win._selected_building_ids() == []
    assert win.selected_models == {m1.id}
    assert len(win._photo_grip_props) == 3

    # 2. Non-interactive placement also clears stale building selection
    win._set_selection({b.id}, set())
    m2 = win.add_photo_ground_dialog(plain_tif)
    assert m2 is not None
    assert win._selected_building_ids() == []
    assert win.selected_models == {m2.id}
    assert len(win._photo_grip_props) == 3

    # 3. Adding a building to the selection hides grips and blocks VCB photo resize
    win._set_selection({b.id}, {m2.id})
    assert win._photo_grip_props == []
    w_before = _dims(m2)[0]
    assert win._photo_typed("42") is False
    assert math.isclose(_dims(m2)[0], w_before, abs_tol=1e-4)

    # 4. Layer lock, layer hide, and set_model_hidden immediately hide and restore grips
    win._set_selection(set(), {m2.id})
    assert len(win._photo_grip_props) == 3

    win.project.set_layer_locked(m2.layer, True)
    win._layers_changed()
    assert win._photo_grip_props == []
    win.project.set_layer_locked(m2.layer, False)
    win._layers_changed()
    assert len(win._photo_grip_props) == 3

    win.project.set_layer_visible(m2.layer, False)
    win._layers_changed()
    assert win._selected_photo_ground() is None
    assert win._photo_grip_props == []
    win.project.set_layer_visible(m2.layer, True)
    win._layers_changed()
    assert len(win._photo_grip_props) == 3

    win.set_model_hidden(m2.id, True)
    assert win._photo_grip_props == []
    win.set_model_hidden(m2.id, False)
    assert len(win._photo_grip_props) == 3


def test_vcb_spaced_units_and_rotate_clears_photo_grip_last(win, tmp_path):
    """Spaced units like '25 m' and '25 m, 18 m' parse cleanly, and rotating clears _photo_grip_last."""
    assert parse_photo_size_text("25 m", 2.0) == (25.0, 12.5)
    assert parse_photo_size_text("25 m, 18 m", 2.0) == (25.0, 18.0)
    assert parse_photo_size_text("25 m x 18 m", 2.0) == (25.0, 18.0)
    assert parse_photo_size_text("25,", 2.0) is None

    m = _add_selected_photo(win, tmp_path, corners=[[0.0, 5.0], [10.0, 5.0], [10.0, 0.0], [0.0, 0.0]])
    win.set_mode("select")

    # Side grip drag + spaced single length ("15 m") keeps orthogonal height = 5 m
    grips = win._photo_grips_screen(m)
    assert win._begin_photo_grip_drag(float(grips[6][0]), float(grips[6][1]))
    win._drag_update(float(grips[6][0]) + 40.0, float(grips[6][1]))
    win._end_drag()
    assert win._photo_grip_last is not None
    win._cmd_submit("15 m")
    w, h, _ = _dims(m)
    assert math.isclose(w, 15.0, abs_tol=1e-4)
    assert math.isclose(h, 5.0, abs_tol=1e-4)

    # Rotating via handle 4 clears _photo_grip_last so a later number does not resize back
    grips = win._photo_grips_screen(m)
    assert win._begin_photo_grip_drag(float(grips[ROTATE_GRIP][0]), float(grips[ROTATE_GRIP][1]))
    win._drag_update(float(grips[ROTATE_GRIP][0]) + 40.0, float(grips[ROTATE_GRIP][1]) - 20.0)
    win._end_drag()
    assert win._photo_grip_last is None
