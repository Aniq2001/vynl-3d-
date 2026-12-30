"""A line goes where the mouse is (video of 30 December: "line any angle still stuck and not freely at all").

A line near the red or green axis, or along or square to an edge, is pulled onto it. That was only judged in degrees, so
the longer the line, the further away it still held: a side of 1000 px let go at 87 px. Now a pull also ends at 15 px
from the mouse, and one that holds at 20 px. And on a ground photo there is one pull, along the building on the map; it
was that one and the plain axis next to it.

The real window, its view mapped PX px = 1 m on the ground."""
import numpy as np
import pytest
from shapely.geometry import Polygon

PX = 700.0
START = (500.0, 500.0)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._in_plan = lambda x, y: False
    w._model_hit = lambda x, y: None
    _look(w)
    _snap(w, 0.0)
    yield w
    w._may_close = lambda: True
    w.close()


def _look(win, px=PX, low=1.0):
    """The view: *px* pixels a metre, and *low* times as many going away from you (a slanted view)."""
    win._ground_point = lambda x, y: np.array([x / px, y / (px * low), 0.0])


def _snap(win, step):
    win.snap.setCurrentIndex(win.snap.findData(step))
    assert win._snap_step() == step


def _start(win, tool, at=START):
    base = win._ground_point(*at)
    win.set_mode(tool)
    win._axis_held = None
    if tool == "rrect":
        win._su_state = {"mode": "rrect", "pts": [base]}
        return lambda x, y: np.asarray(win._plan_point(x, y, base), float)[:2]
    win._draw_pts = [base[:2]]
    return lambda x, y: np.asarray(win._cad_xy(win._ground_point(x, y)[:2], base, (x, y))[0], float)[:2]


def _off(win, end, x, y):
    """How far (px) the end of the line is from the mouse at (x, y)."""
    return float(np.hypot(*(end(x, y) - win._ground_point(x, y)[:2]))) * PX


TOOLS = ["rrect", "poly"]


@pytest.mark.parametrize("tool", TOOLS)
def test_a_long_line_near_an_axis_goes_where_the_mouse_is(win, tool):
    end = _start(win, tool)
    for way in ((1, 0), (0, 1), (-1, 0), (0, -1)):
        a = np.array(way, float)
        side = np.array([-a[1], a[0]])
        for off in [*range(200, 17, -7), 16, *range(21, 200, 7)]:  # coming towards the axis, and going away again
            if off == 21:  # (on the axis in between)
                assert _off(win, end, *(START + 1000 * a)) < 1e-6
            x, y = START + 1000 * a + off * side
            assert _off(win, end, x, y) < 1e-6, (way, off)


@pytest.mark.parametrize("tool", TOOLS)
def test_close_to_the_axis_it_is_still_made_straight_and_holds_a_little(win, tool):
    end = _start(win, tool)
    for off in (14, 3, -3, -14, 17, 19):  # within 15 px it is pulled, and it holds to 20 px: no flicker at the edge
        assert end(1500, 500 + off) == pytest.approx((1500 / PX, 500 / PX)), off
    assert _off(win, end, 1500, 521) < 1e-6
    assert _off(win, end, 1500, 517) < 1e-6  # once let go it is pulled only from 15 px again
    assert end(1500, 514) == pytest.approx((1500 / PX, 500 / PX))


@pytest.mark.parametrize("tool", TOOLS)
def test_a_short_line_is_pulled_no_further_than_before(win, tool):
    end = _start(win, tool)
    assert _off(win, end, 600, 506) < 1e-6  # 3.4 degrees off, though only 6 px
    assert end(600, 504) == pytest.approx((600 / PX, 500 / PX))


@pytest.mark.parametrize("tool", TOOLS)
def test_along_or_square_to_an_edge_a_long_line_is_free_too(win, tool):
    t = np.radians(20.0)
    u, n = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
    o = np.array([900.0, 640.0]) / PX  # a building turned 20 degrees, right by the line
    win.project.add_building(Polygon([o, o + u, o + u + n, o + n]), height=3.0)
    win._snap_cache = None
    end = _start(win, tool)
    for off in (40, 25, 16):
        x, y = np.array(START) + 1000 * u - off * n
        assert _off(win, end, x, y) < 1e-6, off
    x, y = np.array(START) + 1000 * u - 7 * n
    assert _off(win, end, x, y) == pytest.approx(7.0, abs=0.1)  # near: along the edge


@pytest.mark.parametrize("low", [0.2, 5.0])
def test_in_a_slanted_view_it_is_the_distance_on_the_screen_that_counts(win, low):
    _look(win, low=low)
    end = _start(win, "poly")
    straight = 500 / (PX * low)
    assert end(1500, 510)[1] == pytest.approx(straight)
    assert end(1500, 522)[1] == pytest.approx(522 / (PX * low))


def test_with_a_grid_step_a_side_still_holds_for_most_of_a_step(win):
    _snap(win, 0.05)  # 35 px
    end = _start(win, "poly")
    assert end(1500, 525)[1] == pytest.approx(500 / PX)
    assert end(1500, 545)[1] == pytest.approx(0.80)  # 0.779 m: the grid line there


def test_with_no_place_on_the_screen_it_is_as_before(win):
    _start(win, "poly")
    base = np.array([0.0, 0.0, 0.0])
    assert np.allclose(win._cad_xy(np.array([20.0, 0.3]), base)[0], (20.0, 0.0))


# --------------------------------------------------------------------------- on a photo of the ground
@pytest.fixture
def on_map(win, monkeypatch):
    from postterra_sketchmapper import map_axes

    def turned(deg):
        monkeypatch.setattr(map_axes, "map_angle_at", lambda *a, **k: deg)
        win._mxa_cache = None
    return turned


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("deg", [-0.6, 4.0])
def test_on_a_photo_only_the_direction_of_the_building_pulls(win, on_map, tool, deg):
    on_map(deg)
    end = _start(win, tool)
    u = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    n = np.array([-u[1], u[0]])
    east = -1000 * np.tan(np.radians(deg))  # there the line is on the plain axis
    for off in [*range(120, 15, -5), *range(-120, -15, 5), 0, 21, 30, 60]:
        if deg == 4.0 and abs(off - east) < 21:
            continue  # that one pulls too: the next test
        x, y = np.array(START) + 1000 * u + off * n
        if off == 0:
            assert abs(float((end(x, y) - np.array(START) / PX) @ n)) < 1e-9
        else:
            assert _off(win, end, x, y) < 1e-6, off


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("deg", [4.0, 6.0, -9.0])
def test_by_a_building_a_little_turned_on_the_photo_north_and_east_pull_from_nearby(win, on_map, tool, deg):
    on_map(deg)
    end = _start(win, tool)
    for length in (300, 1000):
        for way in ((1, 0), (0, 1), (-1, 0), (0, -1)):
            a = np.array(way, float)
            win._axis_held = None
            x, y = np.array(START) + length * a + np.array([-a[1], a[0]])  # 1 px beside it
            assert end(x, y) == pytest.approx((np.array(START) + length * a) / PX), (length, way)
    for between in (0.62, 0.7):  # between the two it is free
        t = np.radians(deg * between)
        x, y = np.array(START) + 1000 * np.array([np.cos(t), np.sin(t)])
        win._axis_held = None
        assert _off(win, end, x, y) < 1e-6 or abs(deg) < 5.0


@pytest.mark.parametrize("tool", TOOLS)
@pytest.mark.parametrize("scale", [1.5, 2.0])
def test_on_a_scaled_screen_it_pulls_from_as_near_as_on_a_plain_one(win, monkeypatch, tool, scale):
    monkeypatch.setattr(win, "_guide_px", lambda: scale)
    end = _start(win, tool)
    straight = pytest.approx((500 + 1000 * scale) / PX), pytest.approx(500 / PX)
    for off, pulled in ((30, False), (21, False), (14, True), (19, True), (21, False), (17, False)):
        x, y = 500 + 1000 * scale, 500 + off * scale
        got = end(x, y)
        assert (tuple(got) == straight) == pulled, off
        assert pulled or _off(win, end, x, y) < 1e-6


@pytest.mark.parametrize("tool", TOOLS)
def test_by_a_building_well_turned_on_the_photo_north_and_east_still_pull(win, on_map, tool):
    on_map(30.0)
    end = _start(win, tool)
    assert end(1500, 505) == pytest.approx((1500 / PX, 500 / PX))
    assert end(495, 1500) == pytest.approx((500 / PX, 1500 / PX))


def test_the_label_on_a_photo_names_the_direction_it_follows(win, on_map):
    on_map(-0.6)
    end = _start(win, "rrect")
    u = np.array([np.cos(np.radians(-0.6)), np.sin(np.radians(-0.6))])
    b = np.array(START) / PX

    def label(p):
        return win._rrect_side_label(end(*p) - b)

    assert label(np.array(START) + 1000 * u) == "1.43 m at -0.6° · along the building on the map"
    square = np.array(START) + 1000 * np.array([-u[1], u[0]])
    assert label(square) == "1.43 m at 89.4° · square to the building on the map"
    assert label((1500, 530)) == "1.43 m at 1.7°"
    on_map(None)
    win._axis_held = None
    assert label((1500, 500)) == "1.43 m at 0.0° · on the red axis"
