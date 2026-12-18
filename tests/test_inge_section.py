"""The Section Plane tool as IngeTrazo's (ui/inge_section.py)."""
import numpy as np
import pytest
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


def test_a_glyph_then_one_plane_at_the_point_and_back_to_select(win):
    prj = win.project
    prj.add_building(box(0, 0, 10, 6), 4.0)
    win._after_model_change()
    aim(win, (5, -18, 8), (5, 0, 2))
    win.set_mode("section")
    at = px(win, (5, 0, 2))
    win._su_draw_move(*at)
    assert "ig_sec_glyph" in win.plotter.actors
    n = len(prj._undo)
    assert win._begin_drag(*at)
    sp = prj.section_planes[-1]
    assert np.asarray(sp["origin"], float)[1] == pytest.approx(0.0, abs=0.02)  # on the wall, not 0.3 m in
    assert np.allclose(sp["normal"], (0, 1, 0), atol=1e-6) and sp["name"] == "Section 1"
    assert win.click_mode == "select" and len(prj._undo) == n + 1 and win._drag is None
    assert "ig_sec_glyph" not in win.plotter.actors and "Section plane placed" in win.statusBar().currentMessage()
    win.set_mode("section")
    assert win._begin_drag(*px(win, (5, 0, 3)))
    act = prj.active_section_planes()
    assert len(act) == 1 and act[0]["name"] == "Section 2"  # the one active cut
    win.undo()
    assert [s["name"] for s in prj.active_section_planes()] == ["Section 1"]
