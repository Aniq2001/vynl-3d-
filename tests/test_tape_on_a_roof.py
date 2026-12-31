"""The Tape Measure's guide goes where the mouse is, on a roof too (video of 30 December: "measurement tape isn't
accurate"). Pulled off a roof's edge, the guide was put where the mouse's line of sight met the ground behind the
building: on a 2 m high one, seen at a slant, 1 m on the roof read 2.90 m. And once the mouse had been over the wall and
above it, the guide kept going up in the air although the mouse was back on the roof."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper.roofs import RoofSpec

from test_erase_edges import aim, box_model, px, win  # noqa: F401

VIEWS = {"from above": ((6.0, 9.9, 45.0), (6.0, 10.0, 0.0)), "slanted": ((34.0, -10.0, 26.0), (7.0, 10.0, 1.0)),
         "low": ((36.0, -6.0, 9.0), (8.0, 10.0, 1.0))}


@pytest.fixture
def house(win, monkeypatch):  # noqa: F811
    """The building of the video: 2 m high, notches in its east side. Its east roof edge runs along x = 12."""
    monkeypatch.setattr(win.plotter.interactor, "width", lambda: 800)  # (as wide as the view: the dot's reach)
    outline = Polygon([(0, 0), (12, 0), (12, 4), (8, 4), (8, 8), (12, 8), (12, 20), (0, 20)])
    win.project.add_building(outline, height=2.0)
    win.project.build_3d()
    win._after_model_change(select=[])
    win.snap.setCurrentIndex(win.snap.findData(0.0))
    win.set_mode("tape")
    win._guide_mode = True
    return win


def _from_the_edge(win, view):
    aim(win, *VIEWS[view])
    assert win._guide_click(*px(win, (12.0, 15.3, 2.0)))
    g = win._guide
    assert g["kind"] == "line" and g["z"] == pytest.approx(2.0) and abs(g["u"][0]) < 1e-9
    return g


def _reads(win, g, p):
    """(metres from the edge, is it going up) with the mouse on the point *p*, after the preview of it."""
    at = px(win, p)
    win._guide_preview(*at)
    return abs(win._guide_target(g, *at)), bool(g["up"])


@pytest.mark.parametrize("view", VIEWS)
def test_on_the_roof_the_guide_is_as_far_as_the_mouse(house, view):
    g = _from_the_edge(house, view)
    for far in (1.0, 3.0, 6.0, 10.0):
        d, up = _reads(house, g, (12.0 - far, 15.3, 2.0))
        assert not up and d == pytest.approx(far, abs=0.06), far


@pytest.mark.parametrize("view, high", [("slanted", 12.0), ("low", 5.0)])  # so high that the roof is not behind it
def test_back_on_the_roof_after_the_wall_and_the_air_above_it(house, view, high):
    g = _from_the_edge(house, view)
    assert _reads(house, g, (12.0, 15.3, 1.0)) == (pytest.approx(1.0, abs=0.06), True)  # down the wall: as before
    assert _reads(house, g, (12.0, 15.3, high)) == (pytest.approx(high - 2.0, abs=0.1), True)  # up over it: as before
    for far in (3.0, 6.0):
        d, up = _reads(house, g, (12.0 - far, 15.3, 2.0))
        assert not up and d == pytest.approx(far, abs=0.06), far


@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("step", [0.0, 0.5])
def test_onto_a_corner_of_the_roof_it_is_exact(house, view, step):
    house.snap.setCurrentIndex(house.snap.findData(step))
    house.project.add_building(Polygon([(20, 0), (23.37, 0), (23.37, 5), (20, 5)]), height=2.0)
    house.project.build_3d()
    house._after_model_change(select=[])
    g = _from_the_edge(house, view)
    house._guide_preview(*px(house, (9.0, 15.3, 2.0)))
    for x, y in ((8.0, 8.0), (23.37, 5.0)):
        at = [int(v) + 3 for v in px(house, (x, y, 2.0))]  # near the corner: the dot jumps onto it
        house._guide_preview(*at)
        assert house._pp_last.kind == "endpoint"
        assert abs(house._guide_target(g, *at)) == pytest.approx(abs(12.0 - x), abs=1e-6)


def test_the_click_puts_the_guide_there(house):
    _from_the_edge(house, "slanted")
    at = px(house, (9.0, 15.3, 2.0))
    house._guide_preview(*at)
    assert house._guide_click(*at)
    g = house.guides[-1]
    assert g["z"] == pytest.approx(2.0) and float(np.asarray(g["p"])[0]) == pytest.approx(9.0, abs=0.06)


def test_a_typed_distance_goes_the_way_the_mouse_is(house):
    _from_the_edge(house, "low")
    house._guide_preview(*px(house, (9.0, 15.3, 2.0)))
    house._cmd_submit("2.5")
    g = house.guides[-1]
    assert g["z"] == pytest.approx(2.0) and float(np.asarray(g["p"])[0]) == pytest.approx(9.5)


def test_on_the_ground_beside_the_building_it_is_as_before(house):
    g = _from_the_edge(house, "from above")
    house._guide_preview(*px(house, (11.0, 15.3, 2.0)))
    d, up = _reads(house, g, (15.0, 15.3, 0.0))
    assert not up and d == pytest.approx(3.0, abs=0.06)


def test_onto_an_edge_alongside_it_is_exact_and_along_a_crossing_one_it_goes_by_the_grid(house):
    house.snap.setCurrentIndex(house.snap.findData(0.5))
    house.project.add_building(Polygon([(20, 0), (23.37, 0), (23.37, 5), (20, 5)]), height=2.0)
    house.project.build_3d()
    house._after_model_change(select=[])
    g = _from_the_edge(house, "from above")
    for p, far in (((23.37, 1.0, 2.0), 11.37), ((22.6, 5.0, 2.0), 10.5)):
        at = px(house, p)
        house._guide_preview(*at)
        assert house._pp_last.kind == "on_edge"
        assert abs(house._guide_target(g, *at)) == pytest.approx(far, abs=1e-6)


# --------------------------------------------------------------------------- off the roof it goes up or out as before
@pytest.fixture
def yard(win, monkeypatch):  # noqa: F811
    monkeypatch.setattr(win.plotter.interactor, "width", lambda: 800)
    win.snap.setCurrentIndex(win.snap.findData(0.0))
    win.set_mode("tape")
    win._guide_mode = True

    def build(*houses, roof=None):
        for x0, y0, x1, y1, high in houses:
            b = win.project.add_building(box(x0, y0, x1, y1), height=high)
            if roof is not None:
                win.project.set_roof(b.id, roof)
        win.project.build_3d()
        win._after_model_change(select=[])
        return win
    return build


SOUTH = ((5.0, -25.0, 14.0), (5.0, 8.0, 2.0))
SOUTH_EAST = ((26.0, -18.0, 14.0), (5.0, 4.0, 2.0))
STEEP = ((12.0, -14.0, 26.0), (5.0, 4.0, 2.0))


def _start(win, at):  # noqa: F811
    assert win._guide_click(*px(win, at))
    g = win._guide
    assert g["kind"] == "line" and g["z"] == pytest.approx(at[2], abs=0.02)
    return g


def _lead(win, at, to, steps):  # noqa: F811
    """The mouse goes from the world point *at* to the screen point *to*, *steps* pixels a move."""
    a, b = np.array(px(win, at), float), np.array(to, float)
    n = max(1, int(np.hypot(*(b - a)) / steps))
    for t in np.linspace(0, 1, n + 1)[1:]:
        win._guide_preview(*(int(round(v)) for v in a + (b - a) * t))


@pytest.mark.parametrize("steps", [2, 5])
@pytest.mark.parametrize("view", [SOUTH, SOUTH_EAST, STEEP])
@pytest.mark.parametrize("at, out", [((4.3, 8.0, 3.0), (0.0, 1.0)), ((0.0, 3.1, 3.0), (-1.0, 0.0))])
def test_off_a_far_edge_over_the_ground_behind_it_goes_outwards(yard, view, at, out, steps):
    win = yard((0, 0, 10, 8, 3.0))  # noqa: F811
    for typed in (False, True):
        aim(win, *view)
        _start(win, at)
        a, b = (np.array(px(win, (at[0] + k * out[0], at[1] + k * out[1], 3.0)), float) for k in (0.0, 4.0))
        end = [int(v) for v in a + (b - a) / np.hypot(*(b - a)) * 90]
        assert win._model_hit(*end) is None, "the ground"
        _lead(win, at, end, steps)
        far = float((win._ground_point(*end)[:2] - np.array(at[:2])) @ np.array(out))
        if typed:
            win._cmd_submit("1")
        else:
            assert win._guide_click(*end)
        g = win.guides[-1]
        assert g["z"] == pytest.approx(3.0, abs=0.01), "it went up in the air"
        got = float((np.asarray(g["p"], float)[:2] - np.array(at[:2])) @ np.array(out))
        assert got == pytest.approx(1.0 if typed else far, abs=0.02)


@pytest.mark.parametrize("high", [3.0, 6.0])
def test_dragged_up_past_a_house_behind_it_goes_on_up(yard, high):
    win = yard((0, 0, 10, 8, 3.0), (0, 14, 10, 20, high))  # noqa: F811
    aim(win, *SOUTH)
    g = _start(win, (4.3, 8.0, 3.0))
    x, y = px(win, (4.3, 8.0, 3.0))
    for up in range(14, 180, 2):  # past its wall and its roof, and over the ground behind it
        win._guide_preview(x, y + up)
        assert g["up"], up


@pytest.mark.parametrize("view", [SOUTH, SOUTH_EAST, ((-16.0, 26.0, 14.0), (5.0, 4.0, 2.0))])
@pytest.mark.parametrize("nudge", [3, 6, 10, 15])
def test_typed_after_a_small_nudge_onto_the_roof_it_goes_onto_the_roof(yard, view, nudge):
    win = yard((0, 0, 10, 8, 3.0))  # noqa: F811
    for at, on in (((4.3, 0.0, 3.0), (0, 1)), ((4.3, 8.0, 3.0), (0, -1)), ((10.0, 3.1, 3.0), (-1, 0)),
                   ((0.0, 3.1, 3.0), (1, 0))):
        aim(win, *view)
        _start(win, at)
        a, b = (np.array(px(win, (at[0] + k * on[0], at[1] + k * on[1], 3.0)), float) for k in (0.0, 1.0))
        _lead(win, at, a + (b - a) / np.hypot(*(b - a)) * nudge, 1)
        win._cmd_submit("1")
        g = win.guides[-1]
        assert float((np.asarray(g["p"], float)[:2] - np.array(at[:2])) @ np.array(on)) == pytest.approx(1.0), at
        assert g["z"] == pytest.approx(3.0, abs=0.01)


@pytest.mark.parametrize("kind", ["gable", "hip"])
@pytest.mark.parametrize("over", [0.0, 0.5])
def test_back_on_a_sloped_roof_after_the_wall_and_the_air_above_it(yard, kind, over):
    win = yard((0, 0, 10, 8, 3.0), roof=RoofSpec(kind, pitch=20.0, overhang=over))  # noqa: F811
    aim(win, *SOUTH)
    solid = win.project.buildings[0].roof.solid
    z = float(np.asarray(solid.vertices)[:, 2].min())
    at = (4.3, -over, z)
    g = _start(win, at)
    if not over:  # (an edge that hangs over has no wall straight under it)
        win._guide_preview(*px(win, (4.3, 0.0, z - 1.0)))
    win._guide_preview(*px(win, (4.3, -over, z + 6.0)))
    assert g["up"] and abs(win._guide_target(g, *px(win, (4.3, -over, z + 6.0)))) == pytest.approx(6.0, abs=0.1)
    for far in (1.5, 3.0):
        x, y = px(win, (4.3, far - over, z + far * np.tan(np.radians(20.0))))
        d, up = _reads(win, g, (4.3, far - over, z + far * np.tan(np.radians(20.0))))
        there = win._model_hit(x, y)["pos"]
        assert not up and d == pytest.approx(float(there[1]) + over, abs=0.12), far


def test_from_a_foot_edge_up_the_wall_and_over_the_roof_it_goes_on_up(yard):
    win = yard((0, 0, 10, 8, 3.0), roof=RoofSpec("gable", pitch=20.0, overhang=0.0))  # noqa: F811
    aim(win, *SOUTH)
    g = _start(win, (4.3, 0.0, 0.0))
    for p in ((4.3, 0.0, 1.0), (4.3, 0.0, 2.5), (4.3, 1.5, 3.5), (4.3, 3.0, 4.1), (4.3, 0.0, 9.0)):
        win._guide_preview(*px(win, p))
        assert g["up"], p


ON = {"a slab": (0.3, lambda win: (win.project.add_building(box(-8, -5, 18, 30), height=0.3),
                                   win.project.add_building(box(0, 0, 10, 6), height=3.0, base_z=0.3))),
      "a podium": (3.0, lambda win: (win.project.add_building(box(-8, -5, 18, 30), height=3.0),
                                     win.project.add_building(box(0, 0, 10, 6), height=3.0, base_z=3.0))),
      "a slab, a garden wall": (0.3, lambda win: (win.project.add_building(box(-8, -5, 18, 30), height=0.3),
                                                  win.project.add_building(box(0, 0, 10, 0.2), height=1.0,
                                                                           base_z=0.3))),
      "a 3D model": (0.5, lambda win: (win.project.add_building(box(40, 0, 46, 6), height=3.0),
                                       box_model(win.project, (-6, -6, 0.0), (26, 40, 0.5)),
                                       win.project.add_building(box(0, 0, 10, 6), height=3.0, base_z=0.5)))}


@pytest.mark.parametrize("on", ON)
def test_from_the_foot_of_what_stands_on_something_it_goes_on_up_past_the_top(yard, on):
    """The mouse goes up the wall and past the top, where the slab shows again behind: that is not the edge's roof."""
    z, build = ON[on]
    win = yard()  # noqa: F811
    build(win)
    win.project.build_3d()
    win._after_model_change(select=[])
    aim(win, (5.0, -22.0, 14.0), (5.0, 4.0, 2.0))
    g = _start(win, (4.3, 0.0, z))
    top = px(win, (4.3, 0.0, z + (1.8 if "garden" in on else 6.0)))
    _lead(win, (4.3, 0.0, z), top, 4)
    behind = win._model_hit(*top)
    assert behind is not None and behind["pos"][2] == pytest.approx(z, abs=0.02), "the slab"
    assert g["up"] and win._guide_target(g, *top) == pytest.approx(1.8 if "garden" in on else 6.0, abs=0.1)
    win._cmd_submit("5")
    assert win.guides[-1]["z"] == pytest.approx(z + 5.0, abs=0.01)


@pytest.mark.parametrize("view", [SOUTH, SOUTH_EAST, ((-16.0, 26.0, 14.0), (5.0, 4.0, 2.0))])
def test_typed_right_after_the_click_it_goes_away_from_the_viewer_as_before(yard, view):
    win = yard((0, 0, 10, 8, 3.0))  # noqa: F811
    for at, on in (((4.3, 0.0, 3.0), (0, 1)), ((4.3, 8.0, 3.0), (0, 1)), ((10.0, 3.1, 3.0), (1, 0)),
                   ((0.0, 3.1, 3.0), (1, 0))):
        aim(win, *view)
        _start(win, at)
        win.plotter.iren.interactor.SetEventInformation(*(int(v) for v in px(win, at)), 0, 0, "\0", 0)
        win._cmd_submit("1")
        g, way = win.guides[-1], np.array(on, float)
        way *= np.sign((np.array(at[:2]) - np.array(view[0][:2])) @ way)
        assert g["z"] == pytest.approx(3.0, abs=0.01)
        assert float((np.asarray(g["p"], float)[:2] - np.array(at[:2])) @ way) == pytest.approx(1.0), at


@pytest.mark.parametrize("view", [SOUTH, SOUTH_EAST, ((-16.0, 26.0, 14.0), (5.0, 4.0, 2.0))])
def test_typed_right_after_a_click_beside_a_ground_edge_it_goes_the_same_way_every_time(yard, view):
    """A few pixels beside the edge are less than the grid step: they don't say a side (as before)."""
    win = yard((0, 0, 10, 8, 3.0))  # noqa: F811
    win.snap.setCurrentIndex(win.snap.findData(0.5))
    for at, way, out in (((4.3, 0.0, 0.0), 1, -1), ((10.0, 3.1, 0.0), 0, 1), ((0.0, 3.1, 0.0), 0, -1),
                         ((4.3, 8.0, 0.0), 1, 1)):
        if (view[0][way] - at[way]) * out < 5.0:
            continue  # (behind the house)
        went = set()
        for beside in ((0, 0), (3, 3), (-3, -3)):
            aim(win, *view)
            x, y = (int(v) + d for v, d in zip(px(win, at), beside))
            win.plotter.iren.interactor.SetEventInformation(x, y, 0, 0, "\0", 0)
            assert win._guide_click(x, y)
            assert win._guide["kind"] == "line"
            win._cmd_submit("1")
            went.add(round(float(win.guides[-1]["p"][way]) - at[way], 2))
        assert len(went) == 1, (at, went)
