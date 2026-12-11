"""Profile path tool and Profile window (ui/profile_window.py): clicking a path over a terrain makes a Profile item
(one undo step), the window shows its chart and table and exports CSV. Off-screen; no dialogs."""
import sys
import types

import numpy as np
import pytest


def _window(monkeypatch, tmp_path, on=True, sheets=False):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    names = [n for n, want in (("survey", on), ("sheets", sheets)) if want]
    if names:
        monkeypatch.setenv("POSTTERRA_FEATURES", ",".join(names))
    else:
        monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    return w


def _close(w):
    pw = getattr(w, "_profile_window", None)
    if pw is not None:
        pw.close()
    w._may_close = lambda: True
    w.close()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    w = _window(monkeypatch, tmp_path)
    yield w
    _close(w)


def _slope(win):
    """A 20 x 10 m terrain whose height is 10 + 0.5 x."""
    xs, ys = np.meshgrid(np.arange(0, 21, 2.0), np.arange(0, 11, 2.0))
    V = np.c_[xs.ravel(), ys.ravel(), 10 + 0.5 * xs.ravel()]
    nx = xs.shape[1]
    F = []
    for r in range(xs.shape[0] - 1):
        for c in range(nx - 1):
            a = r * nx + c
            F += [[a, a + 1, a + nx + 1], [a, a + nx + 1, a + nx]]
    return win._add_terrain(V, np.array(F), "Slope")


def _path(win, pts):
    from postterra_sketchmapper.ui import profile_window as pw

    assert pw.start_profile_path(win) is not False
    for p in pts:
        assert win.profile_add_point(np.asarray(p, float))


def test_tool_needs_the_survey_switch(qapp, tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import profile_window as pw

    w = _window(monkeypatch, tmp_path, on=False)
    try:
        assert pw.start_profile_path(w) is None
        assert w.click_mode != pw.PROFILE_MODE
        assert pw.open_profiles(w) is None
    finally:
        _close(w)


def test_path_makes_a_profile_in_one_undo_step(win):
    from postterra_sketchmapper.survey import model as sm
    from postterra_sketchmapper.ui import profile_window as pw

    t = _slope(win)
    win.start_profile_path()
    assert win.click_mode == pw.PROFILE_MODE
    for p in ([-4, 5, 0], [6, 5, 0], [16, 5, 0]):
        assert win.profile_add_point(np.asarray(p, float))
    n_undo = len(win.project._undo)
    assert win.finish_polygon()  # Enter
    assert len(win.project._undo) == n_undo + 1
    profs = sm.profiles_from_dicts(win.project.profiles)
    assert len(profs) == 1
    assert profs[0].terrain_id == t.id
    assert np.allclose(profs[0].path, [[-4, 5], [6, 5], [16, 5]])
    assert win.click_mode == pw.PROFILE_MODE and win._profile_pts == []  # ready for another path
    win.undo()
    assert win.project.profiles == []


def test_path_off_every_terrain_makes_nothing(win):
    _slope(win)
    _path(win, ([100, 100, 0], [120, 100, 0]))
    assert not win.finish_polygon()
    assert win.project.profiles == []


def test_clicks_add_points_and_a_double_click_finishes(win):
    from postterra_sketchmapper.ui.sketchup_extras import project_to_display

    _slope(win)
    win.plotter.ren_win.SetSize(800, 600)
    win.plotter.view_xy()
    win.plotter.reset_camera()
    win.start_profile_path()
    xy, _front = project_to_display(win.plotter.renderer, np.array([[2.5, 4.5, 11.25], [17.5, 4.5, 18.75]]))
    (x0, y0), (x1, y1) = xy
    assert win.click_at(x0, y0)
    assert len(win._profile_pts) == 1
    win.click_at(x1, y1)
    win.click_at(x1, y1)  # the second click of a double click ends the path
    assert len(win.project.profiles) == 1
    path = np.asarray(win.project.profiles[0]["path"])
    assert len(path) == 2
    assert path[0] == pytest.approx([2.5, 4.5], abs=0.75) and path[1] == pytest.approx([17.5, 4.5], abs=0.75)  # or snapped


def test_typed_point_and_escape(win):
    from postterra_sketchmapper.ui import profile_window as pw

    _slope(win)
    win.start_profile_path()
    assert win._su_typed("2,5")
    assert len(win._profile_pts) == 1 and win._profile_pts[0][:2] == pytest.approx([2, 5])
    win.escape_pressed()  # drops the path, stays in the tool
    assert win._profile_pts == [] and win.click_mode == pw.PROFILE_MODE
    win.escape_pressed()
    assert win.click_mode == "select"


def test_window_table_chart_and_csv(win, tmp_path):
    from postterra_sketchmapper.ui import profile_window as pw

    _slope(win)
    _path(win, ([2, 5, 0], [6, 5, 0], [6, 9, 0]))
    win.finish_polygon()
    w = pw.open_profiles(win)
    assert w is not None and w is win._profile_window
    t = w.table
    assert t.rowCount() == 3
    assert [t.item(r, 1).text() for r in range(3)] == ["0.00", "4.00", "8.00"]
    assert [t.item(r, 2).text() for r in range(3)] == ["11.00", "13.00", "13.00"]
    assert w.exaggeration_box.count() == 4
    assert not w.chart.grab().isNull()  # paints
    out = tmp_path / "p.csv"
    assert w.export_csv(out)
    text = out.read_text(encoding="utf-8").splitlines()
    assert text[0] == "chainage_m,height_m,x,y,point"
    assert len(text) - 1 >= 9  # every metre at least
    assert text[1].startswith("0.000,11.000,2.000,5.000,1")


def test_exaggeration_is_saved_in_one_undo_step(win):
    from postterra_sketchmapper.ui import profile_window as pw

    _slope(win)
    _path(win, ([2, 5, 0], [12, 5, 0]))
    win.finish_polygon()
    w = pw.open_profiles(win)
    n = len(win.project._undo)
    w.set_exaggeration(5)
    assert win.project.profiles[0]["exaggeration"] == 5
    assert len(win.project._undo) == n + 1
    assert w.chart.exaggeration == 5
    w.chart.grab()


def test_sheet_button_only_with_sheets_and_the_module(qapp, tmp_path, monkeypatch):
    from postterra_sketchmapper.ui import profile_window as pw

    calls = []
    fake = types.ModuleType("postterra_sketchmapper.survey.sheet_views")
    fake.add_profile_sheet = lambda project, pid: calls.append((project, pid))
    monkeypatch.setitem(sys.modules, "postterra_sketchmapper.survey.sheet_views", fake)
    w = _window(monkeypatch, tmp_path, sheets=True)
    try:
        _slope(w)
        _path(w, ([2, 5, 0], [12, 5, 0]))
        w.finish_polygon()
        pwin = pw.open_profiles(w)
        assert not pwin.sheet_button.isHidden()
        pwin.sheet_button.click()
        assert calls == [(w.project, w.project.profiles[0]["id"])]
    finally:
        _close(w)


def test_sheet_button_hidden_without_sheets(win):
    from postterra_sketchmapper.ui import profile_window as pw

    _slope(win)
    _path(win, ([2, 5, 0], [12, 5, 0]))
    win.finish_polygon()
    assert pw.open_profiles(win).sheet_button.isHidden()


def test_profiles_window_with_none_says_so(win):
    from postterra_sketchmapper.ui import profile_window as pw

    assert pw.open_profiles(win) is None
