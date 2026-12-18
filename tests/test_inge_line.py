"""Line on open ground as IngeTrazo's (ui/inge_line.py): the tool stays Line, every click keeps one piece at once
(one undo step each), a click on the start closes the pieces into a face, Ctrl+Z takes the last piece back."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import Qt

from postterra_sketchmapper import lines3d

PX = 20.0  # 20 px = 1 m on the ground


class _Mouse:
    def __init__(self, x, y):
        self.xy = (int(x), int(y))

    def GetEventPosition(self):
        return self.xy


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.snap.setCurrentIndex(max(0, w.snap.findData(0.0)))
    w._in_plan = lambda x, y: False
    w._ground_point = lambda x, y: np.array([x / PX, y / PX, float(w.project.ground_z())])
    w._model_hit = lambda x, y: None  # open ground
    w.set_mode("line")
    yield w
    w._may_close = lambda: True
    w.close()


def _lines(win):
    return lines3d.line_models(win.project)


def _square(win, close=True):
    for x, y in ((40, 40), (200, 40), (200, 160), (40, 160)):
        assert win.click_at(x, y)
    if close:
        assert win.click_at(40, 40)


def test_tool_stays_line_and_each_click_keeps_a_piece(win):
    undo0 = len(win.project._undo)
    assert win.click_at(40, 40)
    assert win.click_mode == "line" and win._il is not None
    assert not _lines(win)  # the start alone is no piece
    assert win.click_at(200, 40)
    assert win.click_mode == "line"
    assert len(_lines(win)) == 1
    runs = lines3d.runs_of(_lines(win)[0])
    assert len(runs) == 1 and len(runs[0][0]) == 2
    assert win.click_at(200, 160)
    assert len(_lines(win)) == 1 and len(lines3d.runs_of(_lines(win)[0])[0][0]) == 3
    assert len(win.project._undo) == undo0 + 2  # one undo step for each piece


def test_click_on_start_closes_into_a_flat_face_and_ends_the_line(win):
    _square(win)
    assert win._il is None  # the next click starts a new line
    assert win.click_mode == "line"
    assert not _lines(win)  # the pieces became the face
    faces = [m for m in win.project.models if not lines3d.is_lines(m)]
    assert len(faces) == 1
    lo, hi = faces[0].bounds()
    assert hi[0] - lo[0] == pytest.approx(8.0, abs=1e-3) and hi[1] - lo[1] == pytest.approx(6.0, abs=1e-3)


def test_close_makes_a_block_when_new_height_is_set(win):
    win.new_h.setValue(6.0)
    _square(win)
    assert len(win.project.buildings) == 1
    assert win.project.buildings[0].polygon.area == pytest.approx(48.0, abs=0.5)


def test_closing_is_one_undo_step_and_the_pieces_come_back(win):
    _square(win, close=False)
    n = len(win.project._undo)
    assert win.click_at(40, 40)
    assert len(win.project._undo) == n + 1
    win.undo()
    assert len(_lines(win)) == 1 and not [m for m in win.project.models if not lines3d.is_lines(m)]


def test_ctrl_z_while_drawing_takes_the_last_piece_back(win):
    _square(win, close=False)
    n = len(win.project._undo)
    win.undo()  # Ctrl+Z
    assert win._il is not None and len(win._il["pts"]) == 3
    assert len(win.project._undo) == n - 1
    assert len(lines3d.runs_of(_lines(win)[0])[0][0]) == 3
    win.undo()
    win.undo()  # the first piece back: only the start is left, no line
    assert win._il is not None and len(win._il["pts"]) == 1 and not _lines(win)
    win.undo()  # the start is let go
    assert win._il is None


def test_esc_and_enter_end_the_line_and_keep_the_pieces(win):
    _square(win, close=False)
    win.escape_pressed()
    assert win._il is None and len(_lines(win)) == 1 and win.click_mode == "line"
    assert win.click_at(40, 300)
    assert win.click_at(200, 300)
    assert win.finish_polygon()  # Enter
    assert win._il is None and len(_lines(win)) == 2


def test_same_point_again_does_nothing(win):
    assert win.click_at(40, 40)
    assert win.click_at(200, 40)
    n = len(win.project._undo)
    assert win.click_at(200, 40)
    assert len(win.project._undo) == n and len(win._il["pts"]) == 2


def test_typed_length_and_dx_dy_dz(win):
    assert win.click_at(40, 40)  # (2, 2)
    win._on_mouse_move(_Mouse(200, 40), "MouseMoveEvent")  # the mouse shows the way: +x
    assert win._su_draw_typed("3")
    assert np.allclose(win._il["pts"][-1][:2], (5.0, 2.0))
    assert win._su_draw_typed("0;2;0")
    assert np.allclose(win._il["pts"][-1][:2], (5.0, 4.0))
    win._on_mouse_move(_Mouse(200, 80), "MouseMoveEvent")
    assert win._su_draw_typed("-1")  # a minus goes the other way
    assert len(win._il["pts"]) == 4


def test_right_arrow_holds_the_red_axis(win):
    assert win.click_at(40, 40)
    assert win.arrow_lock(Qt.Key_Right)
    assert win._il["lock"] == "x"
    assert win.arrow_lock(Qt.Key_Right)  # the same arrow again lets go
    assert win._il["lock"] is None


def test_line_on_a_building_face_still_splits_the_face(win):
    from shapely.geometry import box

    b = win.project.add_building(box(0, 0, 10, 8), 4.0)
    win._after_model_change()
    win._model_hit = lambda x, y: {"bid": b.id, "mid": None, "pos": np.zeros(3), "normal": np.array([0, 0, 1.0])}
    win._is_ground_model_hit = lambda hit: False
    assert win._cad_click(40, 40) is False  # left to the face line (ui/facetools.py)
    assert win._il is None


def test_another_tool_keeps_what_was_drawn(win):
    _square(win, close=False)
    win.set_mode("select")
    assert win._il is None and len(_lines(win)) == 1


def test_line_closing_a_loop_with_an_arc_makes_the_face(win):
    win.set_mode("arc3")
    assert win.click_at(40, 40) and win.click_at(120, 100) and win.click_at(200, 40)  # (2,2) .. (10,2)
    assert win.click_mode == "arc3" and len(_lines(win)) == 1
    win.set_mode("line")
    assert win.click_at(200, 40)
    assert win.click_at(200, -60)  # (10, -3)
    assert win.click_at(40, -60)
    assert win._il is not None
    assert win.click_at(40, 40)  # back on the arc's start: the loop is closed
    assert win._il is None
    faces = [m for m in win.project.models if not lines3d.is_lines(m)]
    assert len(faces) == 1 and not _lines(win)  # the arc and the pieces went into the face
