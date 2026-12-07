"""The Gothic pieces of the design library (design_gothic.py) and the fixes they need: a door or window too big for
its wall is refused at once (no slow search), pointed arches keep the asked size, stained glass is one part, the
spire snaps to a tower's middle, a flying buttress arm is never paper-thin, and a spire roof keeps its tower's eaves."""
import time

import pytest
from shapely.geometry import Polygon

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper.project import Project


def _block(w=12.0, d=8.0, h=9.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(Polygon([(0, 0), (w, 0), (w, d), (0, d)]), h)
    return prj, b.id


# ------------------------------------------------------------------ too big for the wall
def test_a_window_too_big_for_its_wall_is_refused_at_once():
    prj, bid = _block(w=30.0, d=8.0, h=2.5)
    t = time.perf_counter()
    with pytest.raises(ValueError, match="no room"):
        ds.opening_place(prj, "window_round", bid, (15.0, 0.0, 1.25), (0.0, -1.0, 0.0), {"width": 2.5, "height": 2.5})
    assert time.perf_counter() - t < 0.1


def test_the_slide_search_has_a_budget(monkeypatch):
    prj, bid = _block(w=4.0, d=4.0, h=3.0)
    monkeypatch.setattr(ds, "SLIDE_BUDGET", 10, raising=False)
    with pytest.raises(ValueError, match="no room"):  # this one slides in from the corner when the budget is normal
        ds.place_in_wall(prj, "window_casement", bid, (3.9, 0.0, 2.8), (0.0, -1.0, 0.0))
