"""The Tape Measure's guide goes where the mouse is, on a roof too (video of 30 December: "measurement tape isn't
accurate"). Pulled off a roof's edge, the guide was put where the mouse's line of sight met the ground behind the
building: on a 2 m high one, seen at a slant, 1 m on the roof read 2.90 m. And once the mouse had been over the wall and
above it, the guide kept going up in the air although the mouse was back on the roof."""
import numpy as np
import pytest
from shapely.geometry import Polygon

from test_erase_edges import aim, px, win  # noqa: F401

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
