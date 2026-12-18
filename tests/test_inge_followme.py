"""Follow Me as IngeTrazo's (ui/inge_followme.py): the profile first, then the path from the edges touched."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import lines3d
from postterra_sketchmapper.ui.inge_followme import IngeFollowMe
from test_erase_edges import aim, px

X, Y, Z = np.eye(3)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


class _Shape:
    anchor = np.zeros(3)
    normal = Y


def test_the_path_grows_backs_up_and_closes():
    st = {"pts": [], "shape": _Shape()}
    a, b, c, d = (np.array(p, float) for p in ((0, 0, 0), (0, 4, 0), (3, 4, 0), (3, 0, 0)))
    grow = IngeFollowMe._ig_fm_grow
    assert grow(st, b, a) and np.allclose(st["pts"], [a, b])  # from the end nearest the profile
    assert grow(st, b, c) and len(st["pts"]) == 3
    assert grow(st, c, b) and len(st["pts"]) == 2  # back over the last edge: off again
    assert grow(st, b, c) and grow(st, c, d) and len(st["pts"]) == 4
    assert grow(st, d, a) and st["ig_closed"]  # back to the first point: closed
    assert not grow(st, np.array([9.0, 9, 9]), np.array([9.0, 9, 8]))  # not joined: nothing
    st["ig_closed"] = False
    assert grow(st, a, b) and len(st["pts"]) == 2  # an edge earlier on the path: back to it


def test_follow_me_starts_with_the_profile_and_follows_touched_edges(win):
    prj = win.project
    lines3d.add_lines(prj, [(np.array([(0, 0, 0), (0, 4, 0), (3, 4, 0)], float), False)])
    win._after_model_change()
    aim(win, (1.5, -6, 9), (1.5, 2, 0))
    win.set_mode("followme")
    assert win.fm_profile == "own" and "click the profile" in win._last_hint
    assert win.own_take_shape(box(-0.1, 0, 0.1, 0.2), np.zeros(3), X, Z, -Y, (0, 0, 0))
    assert "drag along the path" in win._last_hint
    for p in ((0, 2, 0), (1.5, 4, 0)):
        win._own_move(*px(win, p))
    st = win._own_state()
    assert st["ig_edges"] and len(st["pts"]) == 3 and "ig_fm_path" in win.plotter.actors
    n = len(prj.models)
    assert win._own_click(*px(win, (1.5, 4, 0)))
    assert len(prj.models) == n + 1 and "ig_fm_path" not in win.plotter.actors
    assert not win._own_state()["pts"]  # the shape stays in hand for another path
