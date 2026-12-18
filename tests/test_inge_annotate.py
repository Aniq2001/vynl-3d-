"""Dimension and Text as IngeTrazo's (ui/inge_annotate.py)."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box

from test_erase_edges import aim, px


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_a_click_on_an_edge_body_takes_both_ends(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("dimension")
    assert win._last_hint == "Click the first point of the dimension"
    x, y = px(win, (3, 0, 4))  # on the top edge of the front wall, away from its corners and middle
    assert win._su_tools_click("dimension", x + 1, y + 1)
    pts = win._ext_state["pts"]
    assert len(pts) == 2 and np.linalg.norm(pts[1] - pts[0]) == pytest.approx(10.0, abs=1e-6)
    n = len(prj.dimensions)
    assert win._su_tools_click("dimension", *px(win, (5, 0, 5.5)))
    assert len(prj.dimensions) == n + 1


def test_text_on_empty_space_takes_two_clicks_and_offers_the_coordinates(win, monkeypatch):
    asked = {}

    def fake(parent, title, label, text=""):
        asked.update(title=title, label=label, text=text)
        return "A note", True

    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(fake))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: None)
    monkeypatch.setattr(win, "_pick", lambda *a, **k: None)
    monkeypatch.setattr(win, "pinpoint_pick_3d", lambda *a, **k: None)
    monkeypatch.setattr(win, "_ground_point", lambda x, y: np.array([1.0, 2.0, 0.0]))
    monkeypatch.setattr(win, "_text_callout_endpoint_at", lambda x, y, anc: np.array([1.05, 2.0, 0.05]))
    win.set_mode("text")
    assert win._text_at(10, 10)  # the point: nothing made yet
    assert win._text_callout_pending is not None and not win.project.annotations and not asked
    assert win._text_at(12, 12)  # where the label goes: then the text
    assert asked == {"title": "Text", "label": "Label text:", "text": "(1.00, 2.00, 0.00)"}
    a = win.project.annotations[0]
    assert a["text"] == "A note"
    assert np.allclose(a.get("leader_end", a.get("end", (1.05, 2.0, 0.05))), (1.05, 2.0, 0.05))  # no 15 cm minimum


def test_editing_a_text_blank_or_unchanged_does_nothing(win, monkeypatch):
    win.project.add_annotation("Hello", (0.0, 0.0, 0.0))
    n = len(win.project._undo)
    for answer in (("", True), ("Hello", True), ("Bye", False)):
        monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(lambda *a, r=answer, **k: r))
        assert not win.edit_annotation(0)
    assert len(win.project._undo) == n and win.project.annotations[0]["text"] == "Hello"
    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(lambda *a, **k: ("Two\nlines", True)))
    assert win.edit_annotation(0) and win.project.annotations[0]["text"] == "Two\nlines"
