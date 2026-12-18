"""The Tape Measure's modes as IngeTrazo's (ui/inge_tape.py)."""
from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w._in_plan = lambda x, y: False
    w._model_hit = lambda x, y: None
    w._face_under = lambda x, y: None
    yield w
    w._may_close = lambda: True
    w.close()


def _at(win, xy):
    win._tape_point = lambda x, y: np.array([xy[0], xy[1], 0.0])


def test_tape_starts_with_guide_lines_and_ctrl_cycles_three_modes(win):
    win.set_mode("tape")
    assert win._ig_tape == "lines" and win._guide_mode
    win._ctrl_tapped()
    assert win._ig_tape == "points" and win._guide_mode
    assert "Guides: guide points" in win.statusBar().currentMessage()
    win._ctrl_tapped()
    assert win._ig_tape == "measure" and not win._guide_mode
    assert "measure only" in win.statusBar().currentMessage()
    win._ctrl_tapped()
    assert win._ig_tape == "lines"
    win._ctrl_tapped()
    win.set_mode("select")
    win.set_mode("tape")  # each pick-up starts with guide lines again
    assert win._ig_tape == "lines" and win._guide_mode


def test_guide_points_mode_leaves_a_point_anywhere(win):
    win.set_mode("tape")
    win._ctrl_tapped()  # guide points
    n = len(win.project.guide_points)
    _at(win, (1.0, 1.0))
    assert win._guide_click(10, 10)
    _at(win, (4.0, 5.0))
    assert win._guide_click(40, 50)
    assert len(win.project.guide_points) == n + 1


def test_guide_lines_from_open_space_only_measures(win):
    win.set_mode("tape")
    _at(win, (50.0, 50.0))  # nothing near
    assert win._guide_click(10, 10)
    assert win._guide is None and win._tape_start is not None  # the second click measures
