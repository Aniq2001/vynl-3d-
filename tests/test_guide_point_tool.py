"""The Guide Point tool (ui/guide_point_part.py): one click leaves a guide point where the snap lands; typed x,y,z
and @dx,dy,dz place one exactly; each is one undo step, and it is the Measure tool's own guide point."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper.ui import guide_point_part as gpp


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()  # (ui/more_tools.py gives it the Guide Point tool)
    w.synchronous = True
    w._may_close = lambda *a: True
    w._gpt_specs, w._gpt_runs = ([s for s in w._more_specs if s[0] in ('guidepoint',)], {n: r for word, (n, r) in w._more_runners.items() if word == n and n in ('guidepoint',)})
    yield w
    w._may_close = lambda *a: True
    w.close()


def aim(win, position, focal, size=(800, 600)):
    win.plotter.interactor.resize(*size)  # the hidden view is 100 px wide: the snap would read its pixels 8 times larger
    win.plotter.ren_win.SetSize(*size)
    cam = win.plotter.camera
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()


def px(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return tuple(float(v) for v in _world_to_display(win.plotter, p, win.plotter.renderer))


def event(win, name, p):
    iren = win.plotter.iren.interactor
    iren.SetEventInformation(int(round(p[0])), int(round(p[1])), 0, 0)
    {"LeftButtonPressEvent": win._on_left_press, "MouseMoveEvent": win._on_mouse_move,
     "LeftButtonReleaseEvent": win._on_left_release}[name](iren, name)


@pytest.fixture
def house(win):
    b = win.project.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    win._after_model_change(select=[])
    aim(win, (18, -24, 16), (5, 4, 3))
    win._snap_step = lambda: 0.0
    win.osnap_on = True
    win._tool_chosen(gpp.MODE)
    return b


def gpts(win):
    return [np.asarray(q, float) for q in win.project.guide_points]


def test_the_tool_is_installed(win):
    act = win.tool_actions[gpp.MODE]
    assert act.text() == "Guide Point" and act.property("tablerIcon") == "guide-point"
    assert win.tool_labels[gpp.MODE] == "Guide Point"
    acts = win._menu_named("Tools").actions()
    assert acts[acts.index(win.tool_actions["tape"]) + 1] is act  # just after the Measure tool
    assert [s[0] for s in win._gpt_specs] == [gpp.MODE] and gpp.MODE in win._gpt_runs
    win._tool_chosen(gpp.MODE)
    assert win.click_mode == gpp.MODE and act.isChecked()


def test_a_click_on_a_corner_leaves_a_guide_point_there_one_undo_step(win, house):
    prj = win.project
    steps, rev = len(prj._undo), prj._rev
    assert win.click_at(*px(win, (10, 0, 6)))
    assert len(gpts(win)) == 1 and gpts(win)[0] == pytest.approx([10, 0, 6], abs=1e-6)
    assert len(prj._undo) == steps + 1 and prj._rev == rev  # a guide, like the Measure tool's: no "save changes?"
    assert "guides" in win.plotter.actors
    win.undo()
    assert gpts(win) == []
    win.redo()
    assert gpts(win)[0] == pytest.approx([10, 0, 6], abs=1e-6)


def test_a_midpoint_and_a_spot_on_a_wall(win, house):
    assert win.click_at(*px(win, (5.03, 0, 6)))  # near the top edge's middle: the midpoint
    assert gpts(win)[-1] == pytest.approx([5, 0, 6], abs=1e-6)
    assert win.click_at(*px(win, (3.3, 0, 2.2)))  # in the wall, away from its edges: on the face
    q = gpts(win)[-1]
    assert q[1] == pytest.approx(0, abs=1e-3) and q[0] == pytest.approx(3.3, abs=0.1) \
        and q[2] == pytest.approx(2.2, abs=0.1)


def test_a_click_on_the_ground(win):
    aim(win, (5, -20, 15), (5, 5, 0))
    win._snap_step = lambda: 0.0
    win._tool_chosen(gpp.MODE)
    assert win.click_at(*px(win, (3, 4, 0)))
    q = gpts(win)[0]
    assert q[:2] == pytest.approx([3, 4], abs=0.05) and q[2] == pytest.approx(win.project.ground_z())


def test_the_crossing_of_two_guides(win):
    aim(win, (5, -20, 15), (5, 5, 0))
    win._snap_step = lambda: 0.0
    win.osnap_on = True
    win.project.add_guide([0.0, 3.0], [1.0, 0.0], 0.0)
    win.project.add_guide([4.0, 0.0], [0.0, 1.0], 0.0)
    win.render_guides()
    win._tool_chosen(gpp.MODE)
    assert win.click_at(*px(win, (4.05, 3.04, 0)))
    assert gpts(win)[0] == pytest.approx([4, 3, 0], abs=0.04)


def test_the_real_mouse_moves_shows_the_snap_and_clicks(win, house):
    at = px(win, (10, 8, 6))
    event(win, "MouseMoveEvent", at)
    win._hover_update_paced(*at)  # (the window paces its moves)
    assert win._gpt_at is not None and win._gpt_at[0] == pytest.approx([10, 8, 6], abs=1e-6)
    assert win._gpt_at[1] == "Endpoint" and "preview" in win.plotter.actors
    assert win._pp_last is not None and win._pp_last.kind == "endpoint"  # the snap's own dot stays shown
    event(win, "LeftButtonPressEvent", at)
    event(win, "LeftButtonReleaseEvent", at)
    for _ in range(5):  # the window clicks once the release has been handled
        QtWidgets.QApplication.processEvents()
    assert len(gpts(win)) == 1 and gpts(win)[0] == pytest.approx([10, 8, 6], abs=1e-6)
    win.set_mode("select")
    assert "preview" not in win.plotter.actors


def test_typed_points_exact_and_from_the_last(win, house):
    prj = win.project
    steps = len(prj._undo)
    assert win._su_draw_typed("2,3,4")
    assert win._su_draw_typed("@1,0,-1")
    assert win._su_draw_typed("@0,2")  # no height typed: the last point's
    assert win._su_draw_typed("7,1")  # no height typed: on the ground
    pts = gpts(win)
    assert pts[0] == pytest.approx([2, 3, 4]) and pts[1] == pytest.approx([3, 3, 3])
    assert pts[2] == pytest.approx([3, 5, 3]) and pts[3] == pytest.approx([7, 1, prj.ground_z()])
    assert len(prj._undo) == steps + 4
    win.undo()
    assert len(gpts(win)) == 3
    assert not win._su_draw_typed("line")  # not a point: left for the command line
    assert win._su_draw_typed("a,b") and len(gpts(win)) == 3  # meant as a point but unreadable: only a hint
    assert win._gpt_runs[gpp.MODE]("1,1,1") and gpts(win)[-1] == pytest.approx([1, 1, 1])  # GUIDEPOINT 1,1,1


def test_at_needs_a_last_point(win):
    win._last_pt = None
    win._tool_chosen(gpp.MODE)
    assert win._su_draw_typed("@1,1,1") and gpts(win) == []
    assert not win.place_guide_point_typed("@1,1,1")


def test_the_same_point_twice_is_one_guide_point(win, house):
    assert win.click_at(*px(win, (10, 0, 6)))
    steps = len(win.project._undo)
    assert win.click_at(*px(win, (10, 0, 6)))
    assert len(gpts(win)) == 1 and len(win.project._undo) == steps


def test_it_is_the_measure_tools_guide_point(win, house, tmp_path):
    from postterra_sketchmapper.project import Project

    assert win._su_draw_typed("2,6,0")
    assert win._su_draw_typed("12,2,0")
    win.project.save(tmp_path / "a.ptsm")
    assert [list(q) for q in Project.open(tmp_path / "a.ptsm").guide_points] == [[2, 6, 0], [12, 2, 0]]
    # the next tools snap to it
    snap = win._pp_scene_snap()
    assert any(np.allclose(q, [12, 2, 0]) for q in snap.guide_pts)
    # the Eraser takes one away, Edit › Delete Guides the rest; undo brings them back
    win.set_mode("eraser")
    assert win.click_at(*px(win, (12, 2, 0)))
    assert [list(q) for q in gpts(win)] == [[2, 6, 0]]
    assert win.delete_guides() == 1 and gpts(win) == []
    win.undo()
    assert len(gpts(win)) == 1


def test_enter_ends_the_tool(win, house):
    assert win._ext_finish() and win.click_mode == "select"
    assert not win._ext_finish()
