"""Scale Manager, as IngeTrazo's: typed sizes, a factor or a percent, the lock, the pivot (box points or picked in the
view), Apply as one undo step, Cancel changing nothing (scale_manager.py, ui/scale_manager_part.py)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely import affinity
from shapely.geometry import Polygon, box

from test_erase_edges import aim, px

from postterra_sketchmapper import scale_manager as sm
from postterra_sketchmapper.ui import scale_manager_part as smp


# ------------------------------------------------------------------ the sums
def test_factors_from_sizes_factors_and_percents():
    sizes = np.array([10.0, 8.0, 6.0])
    assert sm.to_factors([20, 8, 3], sizes, "size") == pytest.approx([2.0, 1.0, 0.5])
    assert sm.to_factors([2, 1, 0.5], sizes, "factor") == pytest.approx([2.0, 1.0, 0.5])
    assert sm.to_factors([200, 100, 50], sizes, "percent") == pytest.approx([2.0, 1.0, 0.5])
    flat = np.array([10.0, 8.0, 0.0])  # a flat thing keeps no height to scale
    assert sm.to_factors([20, 16, 0], flat, "size") == pytest.approx([2.0, 2.0, 1.0])
    with pytest.raises(ValueError, match="no height"):
        sm.to_factors([20, 16, 3], flat, "size")
    for bad in ([0, 8, 6], [-10, 8, 6]):
        with pytest.raises(ValueError, match="more than 0"):
            sm.to_factors(bad, sizes, "size")


def test_lock_keeps_proportions_and_modes_convert():
    sizes = np.array([10.0, 8.0, 6.0])
    assert sm.in_proportion([20, 0, 0], sizes, 0, "size") == pytest.approx([20, 16, 12])
    assert sm.in_proportion([0, 4, 0], sizes, 1, "size") == pytest.approx([5, 4, 3])
    assert sm.in_proportion([0, 0, 150], sizes, 2, "percent") == pytest.approx([150, 150, 150])
    assert sm.convert([20, 8, 3], sizes, "size", "percent") == pytest.approx([200, 100, 50])
    assert sm.convert([2, 1, 0.5], sizes, "factor", "size") == pytest.approx([20, 8, 3])


def test_typed_values_read():
    assert sm.parse("12.5", "size") == pytest.approx(12.5)
    assert sm.parse("350cm", "size") == pytest.approx(3.5)
    assert sm.parse("12,5", "size") == pytest.approx(12.5)
    assert sm.parse("150%", "percent") == pytest.approx(150)
    assert sm.parse("x2", "factor") == pytest.approx(2)
    for text, mode in (("abc", "size"), ("two", "factor"), ("", "percent")):
        with pytest.raises(ValueError):
            sm.parse(text, mode)


def test_pivot_names_and_the_box_moved():
    assert sm.describe_pivot((0, 0, 0)) == "centre"
    assert sm.describe_pivot((-1, -1, -1)) == "bottom, front left corner"
    assert sm.describe_pivot((1, 0, 1)) == "top, right middle"
    assert sm.describe_pivot(None, (1, 2, 3)).startswith("picked point (1.00, 2.00, 3.00")
    b = sm.Box(np.array([0.0, 0, 0]), np.array([10.0, 8, 6]))
    nb = sm.scaled_box(b, [2, 1, 0.5], b.point((-1, -1, -1)))
    assert nb.lo == pytest.approx([0, 0, 0]) and nb.hi == pytest.approx([20, 8, 3])


# ------------------------------------------------------------------ the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()  # (ui/more_tools.py gives it the Scale Manager)
    w.synchronous = True
    w._may_close = lambda *a: True
    w._sm_specs = ([s for s in w._more_specs if s[0] in ('scalemanager',)], {n: r for word, (n, r) in w._more_runners.items() if word == n and n in ('scalemanager',)})
    yield w
    if w._sm_window is not None:
        w._sm_end_pick(None, show=False)
        w._sm_window.hide()
    w.close()


def _house(win, poly=None, h=6.0):
    prj = win.project
    b = prj.add_building(poly if poly is not None else box(0, 0, 10, 8), h, base_z=0.0)
    win._after_model_change(select=[b.id])
    win._set_selection({b.id}, set())
    return b


def _bounds(win, bid):
    b = win.project.building(bid)
    x0, y0, x1, y1 = b.polygon.bounds
    return np.array([x0, y0, b.base_z]), np.array([x1, y1, b.roof_z])


def _type(dlg, axis, text):
    e = dlg.fields[axis]
    e.setText(text)
    e.textEdited.emit(text)


def test_menu_entry_after_scale_and_the_typed_command(win):
    tools = win._menu_named("Tools")
    texts = [a.text().replace("&", "") for a in tools.actions() if not a.isSeparator()]
    assert texts.index(smp.LABEL) == texts.index("Scale") + 1
    specs, runners = win._sm_specs
    assert specs[0][0] == "scalemanager" and "scalemanager" in runners
    assert runners["scalemanager"]("") is None  # nothing selected: no window, a line in the status bar
    assert win._sm_window is None


def test_width_to_a_size_from_a_corner_is_one_undo_step_and_the_window_stays(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    assert dlg is not None and dlg.isVisible()
    assert dlg.box.sizes == pytest.approx([10, 8, 6])
    assert [e.text() for e in dlg.fields] == ["10", "8", "6"]
    dlg.set_box_pivot((-1, -1), "bottom")
    n = len(win.project._undo)
    _type(dlg, 0, "20")
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert lo == pytest.approx([0, 0, 0]) and hi == pytest.approx([20, 8, 6])
    assert len(win.project._undo) == n + 1  # one undo step
    assert dlg.isVisible() and [e.text() for e in dlg.fields] == ["20", "8", "6"]  # the new sizes
    assert "Scaled to 20.000 m x 8.000 m x 6.000 m" in dlg.message.text()
    win.project.undo()
    win._after_model_change()
    lo, hi = _bounds(win, b.id)
    assert hi == pytest.approx([10, 8, 6])


def test_the_lock_keeps_proportions_about_the_centre_bottom(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    dlg.lock.setChecked(True)
    _type(dlg, 1, "4")  # depth 8 -> 4: half
    assert [e.text() for e in dlg.fields] == ["5", "4", "3"]
    assert dlg.pivot_key() == (0, 0, -1)  # the middle at the bottom: it stays on the ground
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert lo == pytest.approx([2.5, 2, 0]) and hi == pytest.approx([7.5, 6, 3])


def test_percent_about_the_top_and_factor_about_the_centre(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    dlg.set_mode("percent")
    assert [e.text() for e in dlg.fields] == ["100", "100", "100"]
    dlg.set_box_pivot((1, 1), "top")
    _type(dlg, 2, "50%")
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert lo == pytest.approx([0, 0, 3]) and hi == pytest.approx([10, 8, 6])  # the top stayed
    dlg.set_mode("factor")
    dlg.centre_btn.click()
    assert dlg.pivot_key() == (0, 0, 0)
    for i in range(3):
        _type(dlg, i, "2")
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert lo == pytest.approx([-5, -4, 1.5]) and hi == pytest.approx([15, 12, 7.5])


def test_switching_the_way_of_typing_keeps_what_was_typed(win):
    _house(win)
    dlg = win.open_scale_manager()
    _type(dlg, 0, "15")
    dlg.set_mode("percent")
    assert [e.text() for e in dlg.fields] == ["150", "100", "100"]
    dlg.set_mode("factor")
    assert [e.text() for e in dlg.fields] == ["1.5", "1", "1"]


def test_a_building_and_a_model_scale_together(win):
    from sheets_fixtures import add_model, box_mesh

    b = _house(win)
    m = add_model(win.project, "Box", *box_mesh(12, 0, 0, 14, 2, 2))
    win._after_model_change()
    win._set_selection({b.id}, {m.id})
    dlg = win.open_scale_manager()
    assert dlg.box.sizes == pytest.approx([14, 8, 6])
    dlg.set_box_pivot((-1, -1), "bottom")
    _type(dlg, 0, "28")
    assert dlg.apply()
    lo, hi = win.project.model(m.id).bounds()
    assert lo == pytest.approx([24, 0, 0]) and hi == pytest.approx([28, 2, 2])
    assert _bounds(win, b.id)[1] == pytest.approx([20, 8, 6])


def test_a_group_scales_as_a_whole(win):
    from sheets_fixtures import add_model, box_mesh

    b = _house(win)
    m = add_model(win.project, "Box", *box_mesh(12, 0, 0, 14, 2, 2))
    g = win.project.make_group([b.id], [m.id], name="Block")
    win._after_model_change()
    win.select_group(g.id)
    dlg = win.open_scale_manager()
    assert dlg.target == ((b.id,), (m.id,))
    dlg.set_mode("factor")
    dlg.set_box_pivot((-1, -1), "bottom")
    dlg.lock.setChecked(True)
    _type(dlg, 0, "0.5")
    assert dlg.apply()
    assert _bounds(win, b.id)[1] == pytest.approx([5, 4, 3])
    assert win.project.model(m.id).bounds()[1] == pytest.approx([7, 1, 1])


def test_a_turned_building_scales_along_its_own_walls(win):
    poly = affinity.rotate(box(0, 0, 10, 4), 30, origin=(0, 0))
    b = _house(win, poly)
    dlg = win.open_scale_manager()
    assert dlg.box.turn == pytest.approx(30, abs=0.5)
    assert dlg.box.sizes == pytest.approx([10, 4, 6], abs=1e-6)
    dlg.set_box_pivot((-1, -1), "bottom")
    _type(dlg, 0, "20")
    assert dlg.apply()
    P = np.asarray(win.project.building(b.id).polygon.exterior.coords)[:-1]
    sides = sorted(np.round(np.hypot(*np.diff(np.vstack([P, P[:1]]), axis=0).T), 6))
    assert sides == pytest.approx([4, 4, 20, 20])
    assert win.project.building(b.id).polygon.area == pytest.approx(80)


def test_cancel_changes_nothing(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    n = len(win.project._undo)
    _type(dlg, 0, "30")
    dlg.cancel_btn.click()
    assert not dlg.isVisible()
    assert len(win.project._undo) == n
    assert _bounds(win, b.id)[1] == pytest.approx([10, 8, 6])
    assert "scale_manager_pivot" not in win.plotter.actors


def test_bad_values_say_so_and_change_nothing(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    n = len(win.project._undo)
    _type(dlg, 0, "abc")
    assert not dlg.apply() and dlg.message.text().startswith("Width:")
    _type(dlg, 0, "-3")
    assert not dlg.apply() and "more than 0" in dlg.message.text()
    _type(dlg, 0, "10")
    assert not dlg.apply() and "nothing to change" in dlg.message.text()
    assert len(win.project._undo) == n and _bounds(win, b.id)[1] == pytest.approx([10, 8, 6])


def test_live_a_new_selection_shows_at_once_and_typed_values_go_with_the_old_one(win):
    a = _house(win)
    other = win.project.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[a.id])
    win._set_selection({a.id}, set())
    dlg = win.open_scale_manager()
    _type(dlg, 0, "20")
    win._set_selection({other.id}, set())  # no need to come back to the window
    assert dlg.target == ((other.id,), ())
    assert [e.text() for e in dlg.fields] == ["4", "4", "3"]
    assert "ghost" not in " ".join(n for n in win.plotter.actors if n.startswith("scale_manager_ghost"))
    assert not dlg.apply()  # nothing typed for it: nothing to change
    assert _bounds(win, a.id)[1] == pytest.approx([10, 8, 6])


def test_live_a_click_on_a_building_in_the_list_is_followed(win):
    a = _house(win)
    other = win.project.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[a.id])
    win._set_selection({a.id}, set())
    dlg = win.open_scale_manager()
    lst = win.bld_list
    for i in range(lst.count()):  # as a click does: the list's own signal
        lst.item(i).setSelected(lst.item(i).data(QtCore.Qt.UserRole) == other.id)
    assert dlg.target == ((other.id,), ())
    assert dlg.box.sizes == pytest.approx([4, 4, 3])


def test_live_moved_by_another_tool_keeps_what_is_typed(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    _type(dlg, 0, "20")
    win.project.scale_items([b.id], [], 0.5)  # the Scale tool, evenly
    win._after_model_change()
    assert dlg.box.sizes == pytest.approx([5, 4, 3])
    assert [e.text() for e in dlg.fields] == ["20", "4", "3"]  # typed stays, the rest follow
    assert dlg.now_labels[1].text() == "now 4.000 m"
    win.undo()
    assert dlg.box.sizes == pytest.approx([10, 8, 6])
    assert [e.text() for e in dlg.fields] == ["20", "8", "6"]
    win.redo()
    assert dlg.box.sizes == pytest.approx([5, 4, 3])


def test_live_with_the_lock_the_others_follow_the_typed_one(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    dlg.lock.setChecked(True)
    _type(dlg, 0, "20")
    assert [e.text() for e in dlg.fields] == ["20", "16", "12"]
    win.project.scale_items([b.id], [], 0.5)
    win._after_model_change()
    assert [e.text() for e in dlg.fields] == ["20", "16", "12"]  # what was typed stays: now 4 times 5 x 4 x 3
    assert dlg.factors() == pytest.approx([4, 4, 4])


def test_live_deleted_says_nothing_selected(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    _type(dlg, 0, "20")
    assert win.delete_items([b.id], [])
    assert dlg.box is None and not dlg.apply_btn.isEnabled()
    assert dlg.what.text().startswith("Nothing selected")
    assert not any(n.startswith("scale_manager_") for n in win.plotter.actors)  # no ghost, no box
    win.undo()
    win._set_selection({b.id}, set())
    assert dlg.apply_btn.isEnabled() and dlg.box.sizes == pytest.approx([10, 8, 6])


def test_live_preview_ghost_with_the_new_sizes(win):
    b = _house(win)
    dlg = win.open_scale_manager()
    dlg.set_box_pivot((-1, -1), "bottom")
    assert "scale_manager_ghost" not in win.plotter.actors
    _type(dlg, 0, "20")
    assert "scale_manager_ghost" in win.plotter.actors
    pts = np.asarray(win.plotter.actors["scale_manager_ghost"].GetMapper().GetInput().GetPoints().GetData())
    assert pts.min(axis=0) == pytest.approx([0, 0, 0]) and pts.max(axis=0) == pytest.approx([20, 8, 6])
    shapes = np.asarray(win.plotter.actors["scale_manager_ghost_shapes"].GetMapper().GetInput().GetPoints().GetData())
    assert shapes.max(axis=0) == pytest.approx([20, 8, 6])  # the footprint, stretched
    assert win._sm_ghost_texts == ["Width 20.000 m", "Depth 8.000 m", "Height 6.000 m"]
    assert dlg.message.text().startswith("New size 20.000 m x 8.000 m x 6.000 m")
    assert _bounds(win, b.id)[1] == pytest.approx([10, 8, 6])  # only a preview
    dlg.set_box_pivot((1, 1), "bottom")  # another pivot: the ghost moves
    pts = np.asarray(win.plotter.actors["scale_manager_ghost"].GetMapper().GetInput().GetPoints().GetData())
    assert pts.min(axis=0) == pytest.approx([-10, 0, 0])
    _type(dlg, 0, "-2")  # a bad value: the reason, no ghost
    assert "more than 0" in dlg.message.text() and dlg.message.styleSheet() == smp.ERROR_STYLE
    assert "scale_manager_ghost" not in win.plotter.actors
    _type(dlg, 0, "20")
    n = len(win.project._undo)
    assert dlg.apply() and len(win.project._undo) == n + 1
    assert "scale_manager_ghost" not in win.plotter.actors  # done: the ghost is the model now
    _type(dlg, 2, "9")
    assert "scale_manager_ghost" in win.plotter.actors
    dlg.reject()  # Esc / Cancel: the ghost goes, nothing changes
    assert not any(n.startswith("scale_manager_") for n in win.plotter.actors)
    assert _bounds(win, b.id)[1] == pytest.approx([10, 8, 6])


def test_sizes_in_the_projects_unit(win):
    b = _house(win)
    win.project.display_unit = "ft"
    dlg = win.open_scale_manager()
    assert dlg.mode_box.itemText(0) == "Sizes (ft)"
    assert dlg.fields[0].text() == "32.808" and dlg.now_labels[0].text() == "now 32.808 ft"
    dlg.set_box_pivot((-1, -1), "bottom")
    _type(dlg, 0, "65.617")  # feet
    assert dlg.apply()
    assert _bounds(win, b.id)[1] == pytest.approx([20, 8, 6], abs=1e-4)  # depth and height exactly as they were
    _type(dlg, 0, "10m")  # a size with its own unit
    assert dlg.apply()
    assert _bounds(win, b.id)[1][0] == pytest.approx(10)
    win.project.display_unit = "ft_in"
    win._after_model_change()  # the window follows the unit too
    assert dlg.fields[0].text() == "32'-9 11/16\""
    _type(dlg, 2, "39'4 1/2\"")
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert hi == pytest.approx([10, 8, 12.0015], abs=1e-4)  # width and depth not nudged by the rounded text


def _press_release(win, p):
    iren = win.plotter.iren.interactor
    x, y = int(round(p[0])), int(round(p[1]))
    iren.SetEventInformation(x, y, 0, 0)
    iren.InvokeEvent("MouseMoveEvent")
    iren.InvokeEvent("LeftButtonPressEvent")
    iren.InvokeEvent("LeftButtonReleaseEvent")


def test_esc_ends_the_pick_and_the_window_comes_back(win, qapp):
    _house(win)
    dlg = win.open_scale_manager()
    dlg.pick_btn.click()
    assert win._sm_picking and not dlg.isVisible()
    QtWidgets.QApplication.sendEvent(win, QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape,
                                                          QtCore.Qt.NoModifier))
    assert not win._sm_picking and dlg.isVisible()
    assert dlg.picked is None and dlg.pivot_key() == (0, 0, -1)
    assert win._sm_obs is None


def test_a_point_picked_in_the_view_is_the_pivot(win):
    b = _house(win)
    aim(win, (30, -30, 25), (5, 4, 3))
    dlg = win.open_scale_manager()
    sel = set(win._selected_building_ids())
    dlg.pick_btn.click()
    corner = np.array([10.0, 8.0, 6.0])  # the top back right corner
    _press_release(win, np.asarray(px(win, corner)) + (3, -2))  # near it: it catches
    assert not win._sm_picking and dlg.isVisible()
    assert dlg.picked == pytest.approx(corner)
    assert "picked point (10.00, 8.00, 6.00)" in dlg.pivot_label.text()
    assert set(win._selected_building_ids()) == sel  # the click selected nothing else
    assert "scale_manager_pivot" in win.plotter.actors
    dlg.set_mode("factor")
    dlg.lock.setChecked(True)
    _type(dlg, 0, "0.5")
    assert dlg.apply()
    lo, hi = _bounds(win, b.id)
    assert lo == pytest.approx([5, 4, 3]) and hi == pytest.approx([10, 8, 6])  # the picked corner stayed
    dlg.set_cell((0, 0))  # a box point again: the picked point is let go
    assert dlg.picked is None and dlg.cell_buttons[(0, 0)].isChecked()


def test_live_in_the_app_several_changes_make_one_refresh_a_moment_later(win, qapp, monkeypatch):
    a = _house(win)
    other = win.project.add_building(box(20, 0, 24, 4), 3.0, base_z=0.0)
    win._after_model_change(select=[a.id])
    win._set_selection({a.id}, set())
    dlg = win.open_scale_manager()
    win.synchronous = False  # as in the app
    calls = []
    real = dlg.follow
    monkeypatch.setattr(dlg, "follow", lambda: (calls.append(1), real()))
    win._set_selection({other.id}, set())
    win._model_selection_changed()
    assert dlg.target == ((a.id,), ()) and calls == []  # not yet
    qapp.processEvents()
    assert calls == [1] and dlg.target == ((other.id,), ())
