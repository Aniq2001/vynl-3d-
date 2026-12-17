"""A tag's dash style is drawn in the 3D view (ui/tag_dashes.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.ui import tag_dashes as td


@pytest.mark.parametrize("style", list(td.PATTERNS))
def test_the_dashes_of_an_edge(style):
    _px, parts = td.PATTERNS[style]
    a, b = td.pattern_lines([[0, 0, 0], [5, 0, 0]], [[10, 0, 0], [5, 0, 0.01]], 1.0, parts)
    x = np.sort(np.concatenate([a[:, 0], b[:, 0]])[np.concatenate([a[:, 2], b[:, 2]]) == 0])
    assert abs(x.min()) < 1e-9 and abs(x.max() - 10) < 1e-9  # a dash at both corners
    long = np.abs(b[:, 0] - a[:, 0])
    share = long.sum() / 10
    assert abs(share - sum(q - p for p, q in parts)) < 0.08
    assert np.isclose(np.linalg.norm(b - a, axis=1), 0.01).any()  # the tiny edge is whole
    order = np.argsort(a[:, 0])
    assert len(a) > 8 and np.all(np.diff(a[order][:, 0]) >= 0)


def test_no_edges_and_the_limit():
    a, b = td.pattern_lines(np.zeros((0, 3)), np.zeros((0, 3)), 1.0, ((0.0, 0.5),))
    assert a.shape == b.shape == (0, 3)
    a, _b = td.pattern_lines([[0, 0, 0]], [[1e6, 0, 0]], 0.01, ((0.0, 0.5),), limit=1000)
    assert len(a) <= 1001


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w._create_building(box(0, 0, 10, 6))
    w._create_building(box(20, 0, 26, 8))
    yield w
    w._may_close = lambda *a: True
    w.close()


def test_a_dashed_tag_in_the_view(win):
    prj = win.project
    assert "tag_dashes" not in win.plotter.actors
    prj.add_layer("Plan")
    b = prj.buildings[1]
    prj.move_to_layer([b.id], [], "Plan")
    assert prj.buildings[1].layer == "Plan"
    win.render_outlines()
    assert "tag_dashes" not in win.plotter.actors
    assert win.set_tag_dash("Plan", "Dashed")
    assert "tag_dashes" in win.plotter.actors and win.outline_actor is not None
    (style, (P, Q), _rgb), = win._tag_dash_edges
    assert style == "Dashed" and P[:, 0].min() >= 20 - 1e-6 and len(P) == len(Q) >= 12
    made = win._tag_dash_drawn
    cam = win._main_camera()
    cam.SetPosition(*(np.array(cam.GetFocalPoint()) + (np.array(cam.GetPosition()) - cam.GetFocalPoint()) * 50))
    cam.SetParallelScale(cam.GetParallelScale() * 50)
    win._tag_dashes_settled()
    assert win._tag_dash_drawn > made  # farther away: longer dashes, the same on the screen
    win.show_outlines.setChecked(False)
    win.render_outlines()
    assert "tag_dashes" not in win.plotter.actors
    win.show_outlines.setChecked(True)
    win.render_outlines()
    assert "tag_dashes" in win.plotter.actors
    assert win.set_tag_dash("Plan", "Default")
    assert "tag_dashes" not in win.plotter.actors
