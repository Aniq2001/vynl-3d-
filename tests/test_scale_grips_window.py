"""Scale grips in the real window (ui/scalegrips.py), as SketchUp's: the Scale tool shows grips on the selection's
box; a face grip stretches one way, Ctrl about the middle, Shift keeps proportions; drag, or click-move-click; a
typed 2,1,1 makes it exact; Esc puts it back; one undo step.

The 3D view is mapped as an oblique drawing: world (X, Y, Z) is drawn at screen (100 X + 30 Y, 100 Z + 30 Y), Y
deeper; a mouse ray runs along (-0.3, 1, -0.3)."""
import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box

D = np.array([-0.3, 1.0, -0.3]) / np.linalg.norm([-0.3, 1.0, -0.3])


def _screen(p):
    x, y, z = (float(c) for c in p)
    return 100 * x + 30 * y, 100 * z + 30 * y, y


def _ray(sx, sy):
    return np.array([sx / 100.0, 0.0, sy / 100.0]) - 100 * D, D


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._grip_ray = _ray
    w._grip_screen = _screen
    w._grip_keys = lambda: (False, False)  # (Ctrl, Shift)
    w._model_hit = lambda x, y: None
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))  # no snap step: sizes as dragged
    yield w
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def bld(win):
    b = win.project.add_building(box(0, 0, 6, 4), 3.0)
    win._after_model_change()  # the building list too
    win._select_building(b.id)
    win.set_mode("scalebld")
    return b.id


def _bounds(win, bid):
    b = win.project.building(bid)
    return tuple(round(v, 6) for v in b.polygon.bounds), round(b.roof_z - b.base_z, 6)


def _drag(win, a, b):
    assert win._grip_press(*a)
    win._grip_move(*b)
    win._grip_release(*b)


def test_scale_shows_26_grips_on_the_selection(win, bld):
    assert win._grip_target is not None
    assert len(win._grip_list) == 26
    assert "scale_grips" in win.plotter.actors


def test_a_face_grip_stretches_one_way_in_one_undo_step(win, bld):
    steps = len(win.project._undo)
    _drag(win, (660, 210), (960, 210))  # the right face's grip (6, 2, 1.5) to x = 9
    assert _bounds(win, bld) == ((0, 0, 9, 4), 3)
    assert len(win.project._undo) == steps + 1
    win.undo()
    assert _bounds(win, bld) == ((0, 0, 6, 4), 3)


def test_click_move_click(win, bld):
    assert win._grip_press(660, 210)
    win._grip_release(660, 210)  # a click on the grip: the stretch is under way
    win._grip_move(960, 210)
    assert _bounds(win, bld) == ((0, 0, 9, 4), 3)
    assert win._grip_press(960, 210)  # the second click ends it
    win._grip_release(960, 210)
    assert win._grip is None


def test_ctrl_scales_about_the_middle(win, bld):
    win._grip_keys = lambda: (True, False)
    _drag(win, (660, 210), (960, 210))
    assert _bounds(win, bld) == ((-3, 0, 9, 4), 3)


def test_shift_keeps_proportions(win, bld):
    win._grip_keys = lambda: (False, True)
    _drag(win, (660, 210), (960, 210))  # x 1.5 every way, from the left face's middle on the ground
    assert _bounds(win, bld) == ((0, -1, 9, 5), 4.5)


def test_a_value_typed_after_the_stretch_makes_it_exact(win, bld):
    steps = len(win.project._undo)
    _drag(win, (660, 210), (960, 210))
    win._cmd_submit("2,1,1")
    assert _bounds(win, bld) == ((0, 0, 12, 4), 3)
    assert len(win.project._undo) == steps + 1  # still the one step
    win._cmd_submit("8m")  # the new length along the grip
    assert _bounds(win, bld) == ((0, 0, 8, 4), 3)


def test_esc_puts_it_back(win, bld):
    steps = len(win.project._undo)
    assert win._grip_press(660, 210)
    win._grip_move(960, 210)
    win.escape_pressed()
    assert _bounds(win, bld) == ((0, 0, 6, 4), 3)
    assert len(win.project._undo) == steps
    assert win.click_mode == "scalebld"


def test_a_press_away_from_the_grips_is_the_old_scale(win, bld):
    assert not win._grip_press(100, 600)


def test_a_room_stretches_in_its_own_axes(win):
    room, _names = win.project.add_room((0.0, 0.0), (4.0, 3.0))
    win.render_model()
    win._room_wall_under = lambda x, y: (room.id, 0, np.zeros(3))  # the mouse on its wall
    win.set_mode("scalebld")
    win._grip_move(500, 500)  # hover: the room's grips
    assert win._grip_target is not None and win._grip_target[0] == "room"
    t, h = room.thickness, room.height
    g = (4 + t / 2, 1.5, room.base_z + h / 2)  # its east wall's outer face
    sx, sy, _ = _screen(g)
    ex, ey, _ = _screen((6 + t / 2, 1.5, g[2]))
    _drag(win, (sx, sy), (ex, ey))
    new = next(r for r in win.project.rooms if r.id == room.id)
    xs, ys = zip(*new.world_outline())
    assert (min(xs), min(ys), max(xs), max(ys)) == pytest.approx((0, 0, 6, 3), abs=1e-6)
    assert new.height == pytest.approx(h) and new.thickness == pytest.approx(t)


def test_the_grips_of_a_turned_building_are_on_its_own_walls(win):
    from shapely.affinity import rotate

    b = win.project.add_building(rotate(box(0, 0, 10, 6), 25, origin=(0, 0)), 4.0)
    win._after_model_change(select=[b.id])
    win.set_mode("scalebld")
    win._grip_refresh(force=True)
    P = np.asarray(b.polygon.exterior.coords)[:4, :2]
    feet = np.array([p[:2] for k, p in win._grip_list if 0 not in k and k[2] == -1])
    assert len(feet) == 4 and all(np.min(np.linalg.norm(feet - p, axis=1)) < 1e-6 for p in P)
    assert win._grip_box[2].turn == pytest.approx(25)


def test_a_press_near_a_turned_corner_holds_the_opposite_one_still(win):
    bid = win.project.add_building(affinity.rotate(box(0, 0, 6, 4), 25, origin=(0, 0)), 3.0).id
    win._after_model_change()
    win._select_building(bid)
    win.set_mode("scalebld")
    walls = np.asarray(win.project.building(bid).polygon.exterior.coords)[:-1]
    pos = np.array([*walls[2] * 0.99, 1.0])
    win._model_hit = lambda x, y: {"bid": bid, "mid": None, "pos": pos, "normal": np.array([0, 0, 1.0])}
    assert win._begin_item_drag({"bid": bid, "mid": None, "pos": pos})
    assert np.allclose(win._drag["origin"], walls[0], atol=1e-6)
    win._drag = None
