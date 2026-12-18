"""The Protractor as IngeTrazo's (ui/inge_protractor.py)."""
import math

import numpy as np
import pytest


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def _based(win):
    win.set_mode("protractor")
    win._su_state = {"mode": "protractor", "c": np.zeros(3), "n": np.array([0.0, 0, 1]), "label": "On Blue Axis",
                     "u": np.array([1.0, 0.0]), "u3": None}


def _deg(g):
    return math.degrees(math.atan2(g["u"][1], g["u"][0]))


def test_ticks_near_the_vertex_free_farther_out(win, monkeypatch):
    _based(win)
    q = np.array([math.cos(math.radians(33.33)), math.sin(math.radians(33.33)), 0.0])
    monkeypatch.setattr(win, "_ig_pr_near", lambda: True)
    assert win._protractor_angle(q) == pytest.approx(30.0)
    monkeypatch.setattr(win, "_ig_pr_near", lambda: False)
    assert win._protractor_angle(q) == pytest.approx(33.3)


def test_typed_size_goes_the_way_of_the_mouse_and_a_retype_turns_that_guide(win, monkeypatch):
    _based(win)
    monkeypatch.setattr(win, "_ig_pr_near", lambda: False)
    win._last_mouse = (10, 10)
    monkeypatch.setattr(win, "_protractor_plane_point", lambda x, y, c, n: np.array([1.0, -0.8, 0.0]))
    n = len(win.guides)
    win._cmd_submit("30")  # the mouse is below the base line: -30
    assert len(win.guides) == n + 1 and _deg(win.guides[-1]) == pytest.approx(-30.0, abs=1e-6)
    steps = len(win.project._undo)
    win._cmd_submit("45")  # straight after: that guide turns, same side
    assert len(win.guides) == n + 1 and _deg(win.guides[-1]) == pytest.approx(-45.0, abs=1e-6)
    assert len(win.project._undo) == steps + 1
    win._cmd_submit("-20")  # minus: the other side
    assert len(win.guides) == n + 1 and _deg(win.guides[-1]) == pytest.approx(20.0, abs=1e-6)
    win.undo()
    assert _deg(win.guides[-1]) == pytest.approx(-45.0, abs=1e-6)


def test_typing_before_the_base_line_does_nothing(win):
    win.set_mode("protractor")
    win._su_state = {"mode": "protractor", "c": np.zeros(3), "n": np.array([0.0, 0, 1]), "label": "On Blue Axis",
                     "u": None, "u3": None}
    n = len(win.guides)
    win._cmd_submit("30")
    assert len(win.guides) == n and win._su_state is not None


def test_ctrl_says_create_guides_and_picking_the_tool_turns_guides_on(win):
    win.set_mode("protractor")
    win._ctrl_tapped()
    assert win.statusBar().currentMessage() == "Create guides: off - measure only"
    assert win.add_angle_guide((0.0, 0.0, 0.0), (1.0, 0.0), 30.0)
    assert win.statusBar().currentMessage() == "Angle: +30.0°"
    win.set_mode("select")
    win.set_mode("protractor")
    assert not win._protractor_measure
    win._ctrl_tapped()
    win._ctrl_tapped()
    assert win.statusBar().currentMessage() == "Create guides: on"
