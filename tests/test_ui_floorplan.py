"""Offscreen UI tests for the Floor plan from a picture dialog (Task 8) and File menu entry (Task 9)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore, QtTest, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper import features
from postterra_sketchmapper.planpic import picture
from postterra_sketchmapper.planpic.model import Opening, Room, Wall
from postterra_sketchmapper.ui import floorplan_dialog as fpd

FIXTURES = Path(__file__).parent / "data" / "floorplans"
LINE_PLAN = FIXTURES / "line_apartment.png"
RENDER_PLAN = FIXTURES / "render_apartment.png"


class _DummyWin(QtWidgets.QWidget):
    def __init__(self, project=None):
        super().__init__()
        self.project = project
        self.refreshed = False

    def _after_model_change(self):
        self.refreshed = True


def _file_menu_texts(win) -> list[str]:
    menus = {a.menu().title().replace("&", ""): a.menu() for a in win.main_menu.actions() if a.menu() is not None}
    file_menu = menus["File"]
    return [a.text().replace("&", "") for a in file_menu.actions() if not a.isSeparator()]


# ================================================================================================ Task 8: dialog
def test_menu_entry_only_when_switched_on(qapp, monkeypatch):
    host = _DummyWin()
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "floorplan", False)
    assert fpd.add_menu_entry(QtWidgets.QMenu(), host) is None

    monkeypatch.setenv("POSTTERRA_FEATURES", "floorplan")
    menu = QtWidgets.QMenu()
    act = fpd.add_menu_entry(menu, host)
    assert act is not None
    assert act.text() == "Floor plan from a picture… (to DXF)"
    assert act in menu.actions()


def test_dialog_loads_line_plan_and_summarises(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    assert dlg.plan is not None
    summary = dlg.summary_text()
    assert "6 rooms" in summary
    assert "6 doors" in summary
    assert "5 windows" in summary
    assert dlg.summary_label.text() == summary
    # Auto threshold applied to slider
    assert 0 <= dlg.darkness_slider.value() <= 255


def test_edit_undo_redo(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    n_walls = len(dlg.plan.walls)
    assert n_walls > 0
    w0 = dlg.plan.walls[0]
    mid_x, mid_y = (w0.x0 + w0.x1) / 2.0, (w0.y0 + w0.y1) / 2.0
    hit = dlg.canvas.item_at(mid_x, mid_y)
    assert isinstance(hit, Wall)
    dlg.canvas.set_selected(hit)
    assert dlg.delete_selected() is True
    assert len(dlg.plan.walls) == n_walls - 1

    assert dlg.undo() is True
    assert len(dlg.plan.walls) == n_walls

    assert dlg.redo() is True
    assert len(dlg.plan.walls) == n_walls - 1


def test_flip_and_rename(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    doors = [o for o in dlg.plan.openings if o.kind == "door"]
    assert doors
    n_win_before = sum(1 for o in dlg.plan.openings if o.kind == "window")

    dlg.canvas.set_selected(doors[0])
    assert dlg.flip_selected() is True
    assert sum(1 for o in dlg.plan.openings if o.kind == "window") == n_win_before + 1

    summary_before = dlg.summary_text()
    assert dlg.rename_room(dlg.plan.rooms[0], "Dapur") is True
    assert dlg.plan.rooms[0].name == "Dapur"
    assert dlg.summary_text() == summary_before


def test_find_again_asks_and_undoes(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    orig_walls = len(dlg.plan.walls)

    # Make an edit (delete first wall)
    dlg.canvas.set_selected(dlg.plan.walls[0])
    assert dlg.delete_selected() is True
    assert len(dlg.plan.walls) == orig_walls - 1

    asked: list[str] = []

    def deny(msg: str) -> bool:
        asked.append(msg)
        return False

    dlg.confirm = deny
    assert dlg.find_again() is False
    assert asked == ["Find again? Your corrections will be replaced."]
    assert len(dlg.plan.walls) == orig_walls - 1

    asked.clear()

    def allow(msg: str) -> bool:
        asked.append(msg)
        return True

    dlg.confirm = allow
    assert dlg.find_again() is True
    assert asked == ["Find again? Your corrections will be replaced."]
    assert len(dlg.plan.walls) == orig_walls

    assert dlg.undo() is True
    assert len(dlg.plan.walls) == orig_walls - 1


def test_delete_room(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    n_rooms = len(dlg.plan.rooms)
    assert n_rooms == 6
    lx, ly = dlg.plan.rooms[0].label_point()
    hit = dlg.canvas.item_at(lx, ly)
    assert isinstance(hit, Room)
    dlg.canvas.set_selected(hit)
    assert dlg.delete_selected() is True
    assert len(dlg.plan.rooms) == n_rooms - 1


def test_scale_from_known_length(qapp):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    dlg.add_known_length((0.0, 0.0), (100.0, 0.0), 2.0)
    assert dlg.plan.scale.sx == pytest.approx(0.02)
    assert dlg.plan.scale.sy == pytest.approx(0.02)
    assert dlg.plan.scale.guessed is False


def test_save_dxf_writes_file(qapp, tmp_path):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    out = tmp_path / "floorplan.dxf"
    assert dlg.save_dxf(out) is True
    assert out.is_file() and out.stat().st_size > 0


def test_save_dxf_failure_is_reported(qapp, tmp_path):
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(LINE_PLAN) is True
    before_summary = dlg.summary_text()
    before_walls = len(dlg.plan.walls)
    bad = tmp_path / "no_such_folder" / "floorplan.dxf"
    assert dlg.save_dxf(bad) is False
    note = dlg.notes_label.text().lower()
    assert "couldn't save" in note or "could not save" in note
    assert dlg.summary_text() == before_summary
    assert len(dlg.plan.walls) == before_walls


def test_bad_picture_message(qapp, tmp_path):
    bad = tmp_path / "not_a_picture.txt"
    bad.write_text("hello, not an image", encoding="utf-8")
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.load_picture(bad) is False
    assert dlg.plan is None
    assert dlg.notes_label.text().startswith("Can't read")


def test_canvas_coordinates_and_tools(qapp):
    dlg = fpd.FloorPlanDialog(None)
    dlg.resize(1200, 800)
    dlg.show()
    qapp.processEvents()
    assert dlg.load_picture(LINE_PLAN) is True
    for name in ("select", "wall", "door", "window", "measure"):
        dlg.set_tool(name)
        assert dlg.canvas.tool == name
        assert dlg.tool_buttons[name].isChecked()
    pt = (123.5, 245.25)
    wpt = dlg.canvas.to_widget(*pt)
    back = dlg.canvas.to_picture(wpt)
    assert back[0] == pytest.approx(pt[0], abs=1e-4)
    assert back[1] == pytest.approx(pt[1], abs=1e-4)
    dlg.close()


def test_add_to_model_button_hidden_when_rooms_off(qapp, monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "rooms", False)
    dlg = fpd.FloorPlanDialog(None)
    assert dlg.add_model_btn.isHidden()


def test_add_to_model_adds_rooms(qapp):
    from postterra_sketchmapper.project import Project

    prj = Project()
    prj.new_scene()
    host = _DummyWin(project=prj)
    dlg = fpd.FloorPlanDialog(host)
    assert dlg.load_picture(LINE_PLAN) is True
    assert dlg.add_to_model() is True
    assert len(prj.rooms) == 6
    assert host.refreshed is True
    assert "6 rooms" in dlg.notes_label.text()
    dlg.close()


def test_open_floorplan_dialog_reuses_one_window(qapp):
    host = _DummyWin()
    d1 = fpd.open_floorplan_dialog(host, path=str(LINE_PLAN))
    d2 = fpd.open_floorplan_dialog(host, path=str(LINE_PLAN))
    assert d1 is d2
    assert host._floorplan_dialog is d1
    assert not d1.isModal()
    d1.close()


# ================================================================================================ final fix wave
def _dialog(path=None, win=None):
    dlg = fpd.FloorPlanDialog(win)
    dlg.confirm = lambda message: True
    if path is not None:
        assert dlg.load_picture(path) is True
    return dlg


def _wall_m(dlg) -> float:
    """The typical wall thickness in metres by the plan's scale."""
    return dlg.plan.thickness * dlg.plan.scale.sx


def _longest_wall(dlg) -> Wall:
    return max((w for w in dlg.plan.walls if w.horizontal), key=lambda w: w.length)


def _type(box, text: str, end=Qt.Key_Return) -> None:
    box.setFocus()
    box.lineEdit().selectAll()
    QtTest.QTest.keyClicks(box.lineEdit(), text)
    if end is not None:
        QtTest.QTest.keyClick(box.lineEdit(), end)


def _faint(tmp_path) -> Path:
    """The line plan with its black drawn in a light grey, too faint for the automatic darkness."""
    grey = np.asarray(Image.open(LINE_PLAN).convert("L")).astype(float)
    path = tmp_path / "faint.png"
    Image.fromarray((170 + 85 * grey / 255).astype(np.uint8)).save(path)
    return path


def _white(tmp_path) -> Path:
    path = tmp_path / "white.png"
    Image.new("RGB", (400, 300), "white").save(path)
    return path


def test_a_picture_without_walls_can_be_tried_again(qapp, tmp_path):
    dlg = _dialog()
    path = _faint(tmp_path)
    assert dlg.load_picture(path) is False
    assert dlg.plan is None
    assert dlg.notes_label.text().startswith("No walls found") and "Find again" in dlg.notes_label.text()
    assert dlg.find_again_btn.isEnabled()
    assert dlg.picture_label.text() == "Picture: faint.png"
    rgb = picture.load(path)
    assert dlg.canvas._pic_size == (rgb.shape[1], rgb.shape[0]) and dlg.canvas._pixmap is not None
    assert dlg.darkness_slider.value() == round(picture.strokes(rgb).threshold)

    dlg.darkness_slider.setValue(200)
    assert dlg.find_again() is True
    assert "6 rooms" in dlg.summary_text()


def test_a_second_picture_that_fails_leaves_the_first_to_undo(qapp, tmp_path):
    dlg = _dialog(LINE_PLAN)
    assert dlg.load_picture(_white(tmp_path)) is False
    assert dlg.plan is None and dlg.picture_label.text() == "Picture: white.png"
    assert not dlg.save_dxf_btn.isEnabled()
    dlg.darkness_slider.setValue(120)
    assert dlg.find_again() is False and dlg.plan is None  # looked for in the white picture, not in the first
    assert dlg.undo_btn.isEnabled() and dlg.undo() is True
    assert "6 rooms" in dlg.summary_text() and dlg.picture_label.text() == "Picture: line_apartment.png"
    assert dlg.redo() is True
    assert dlg.plan is None and dlg.picture_label.text() == "Picture: white.png"
    assert dlg.notes_label.text().startswith("No walls found")


def test_a_file_that_is_no_picture_leaves_everything(qapp, tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_text("no picture", encoding="utf-8")
    dlg = _dialog(LINE_PLAN)
    assert dlg.load_picture(bad) is False
    assert dlg.notes_label.text().startswith("Can't read")
    assert "6 rooms" in dlg.summary_text() and dlg.picture_label.text() == "Picture: line_apartment.png"


def test_find_again_that_fails_keeps_the_plan(qapp):
    dlg = _dialog(LINE_PLAN)
    dlg.darkness_slider.setValue(0)
    assert dlg.find_again() is False
    assert "6 rooms" in dlg.summary_text()
    assert dlg.notes_label.text().startswith("No walls found")


def test_find_again_keeps_the_known_lengths(qapp):
    dlg = _dialog(RENDER_PLAN)
    w = _longest_wall(dlg)
    dlg.add_known_length((w.x0, w.y0), (w.x1, w.y1), 5.0)
    back = np.linalg.inv(dlg.plan.homography) @ np.array([[w.x0, w.x1], [w.y0, w.y1], [1.0, 1.0]])
    dlg.straighten_cb.setChecked(False)  # now the plan is found in the picture as it is
    assert dlg.find_again() is True
    (a, b, metres), = dlg._known_lengths
    assert metres == 5.0
    assert np.allclose([a, b], (back[:2] / back[2]).T, atol=0.5)
    dx, dy = (b[0] - a[0]) * dlg.plan.scale.sx, (b[1] - a[1]) * dlg.plan.scale.sy
    assert np.hypot(dx, dy) == pytest.approx(5.0)
    assert not dlg.plan.scale.guessed and dlg.scale_length_radio.isChecked()
    assert "guess" not in dlg.notes_label.text()


def test_find_again_keeps_a_typed_thickness_and_guesses_a_guess_afresh(qapp):
    dlg = _dialog(LINE_PLAN)
    dlg.darkness_slider.setValue(dlg.darkness_slider.value() + 3)
    assert dlg.find_again() is True
    assert dlg.plan.scale.guessed and "Scale is a guess" in dlg.notes_label.text()

    _type(dlg.wall_thick_spin, "0.31")
    assert _wall_m(dlg) == pytest.approx(0.31)
    assert dlg.find_again() is True
    assert _wall_m(dlg) == pytest.approx(0.31) and not dlg.plan.scale.guessed


def test_the_thickness_box_shows_what_the_scale_means(qapp):
    dlg = _dialog(LINE_PLAN)
    assert dlg.plan.scale.guessed
    assert dlg.wall_thick_spin.value() == pytest.approx(_wall_m(dlg), abs=0.006)
    w = _longest_wall(dlg)
    dlg.add_known_length((w.x0, w.y0), (w.x1, w.y1), 12.25)
    assert dlg.wall_thick_spin.value() == pytest.approx(_wall_m(dlg), abs=0.006)
    assert not dlg.plan.scale.guessed and dlg._known_lengths  # showing it is not typing it


def test_undo_and_redo_bring_the_scale_controls_along(qapp):
    dlg = _dialog(LINE_PLAN)
    guess = dlg.wall_thick_spin.value()
    _type(dlg.wall_thick_spin, "0.31")
    assert dlg.undo() is True
    assert dlg.wall_thick_spin.value() == guess and dlg.plan.scale.guessed
    _type(dlg.wall_thick_spin, "0.31")  # the same again works
    assert _wall_m(dlg) == pytest.approx(0.31)

    w = _longest_wall(dlg)
    dlg.add_known_length((w.x0, w.y0), (w.x1, w.y1), 12.25)
    assert dlg.scale_length_radio.isChecked() and dlg.scale_length_label.text() == "12.25 m"
    dlg.undo()
    assert dlg.scale_thick_radio.isChecked() and dlg.scale_length_label.text() == "use Measure tool"
    assert dlg.wall_thick_spin.value() == pytest.approx(0.31) and _wall_m(dlg) == pytest.approx(0.31)
    dlg.redo()
    assert dlg.scale_length_radio.isChecked() and dlg.scale_length_label.text() == "12.25 m"


def test_the_shown_thickness_can_be_confirmed(qapp):
    dlg = _dialog(LINE_PLAN)
    shown = dlg.wall_thick_spin.value()
    _type(dlg.wall_thick_spin, f"{shown:.2f}")
    assert not dlg.plan.scale.guessed and _wall_m(dlg) == pytest.approx(shown)
    steps = len(dlg._undo_stack)
    _type(dlg.wall_thick_spin, f"{shown:.2f}")  # nothing new: no step to undo
    assert len(dlg._undo_stack) == steps


@pytest.mark.parametrize("cancel", ["esc", "emptied"])
def test_cancelled_typing_in_the_thickness_box_keeps_the_measured_length(qapp, cancel):
    dlg = _dialog(LINE_PLAN)
    dlg.show()
    try:
        top = _longest_wall(dlg)
        dlg.add_known_length((top.x0, top.y0), (top.x1, top.y1), 10.0)
        scale, lengths, steps = dlg.plan.scale, list(dlg._known_lengths), len(dlg._undo_stack)
        box = dlg.wall_thick_spin
        if cancel == "esc":
            _type(box, "0.3", end=Qt.Key_Escape)
        else:
            _type(box, "", end=Qt.Key_Delete)
        box.editingFinished.emit()  # what leaving the box does
        assert dlg.plan.scale == scale and dlg._known_lengths == lengths and len(dlg._undo_stack) == steps
    finally:
        dlg.hide()


def test_undo_goes_back_to_the_first_picture_whole(qapp):
    dlg = _dialog(LINE_PLAN)
    slider, source = dlg.darkness_slider.value(), dlg._source_rgb
    assert dlg.load_picture(RENDER_PLAN) is True
    other = dlg.darkness_slider.value()
    dlg.undo()
    assert dlg.picture_label.text() == "Picture: line_apartment.png"
    assert dlg._source_rgb is source and dlg._source_path == LINE_PLAN
    assert dlg.darkness_slider.value() == slider != other
    assert dlg.find_again() is True
    assert "6 doors, 5 windows, 6 rooms" in dlg.summary_text()
    dlg.undo()
    assert dlg.load_picture(RENDER_PLAN) is True and dlg.undo() and dlg.redo()
    assert dlg.picture_label.text() == "Picture: render_apartment.png" and dlg.darkness_slider.value() == other


def test_undo_of_find_again_brings_its_settings_back(qapp):
    dlg = _dialog(LINE_PLAN)
    auto = dlg.darkness_slider.value()
    dlg.darkness_slider.setValue(auto + 5)
    dlg.straighten_cb.setChecked(False)
    assert dlg.find_again() is True
    dlg.undo()
    assert dlg.darkness_slider.value() == auto and dlg.straighten_cb.isChecked()
    assert dlg._threshold_overridden is False
    dlg.redo()
    assert dlg.darkness_slider.value() == auto + 5 and not dlg.straighten_cb.isChecked()
    assert dlg._threshold_overridden is True


def test_undo_keeps_fifty_steps(qapp):
    dlg = _dialog(LINE_PLAN)
    for k in range(60):
        assert dlg.rename_room(dlg.plan.rooms[0], f"Name {k}") is True
    assert len(dlg._undo_stack) == 50
    while dlg.undo():
        pass
    assert dlg.plan.rooms[0].name == "Name 9"


def test_enter_in_a_number_box_presses_no_button(qapp, monkeypatch):
    dlg = _dialog(LINE_PLAN)
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (asked.append(1), ("", ""))[1])
    dlg.show()
    qapp.processEvents()
    for box in (dlg.wall_thick_spin, dlg.wall_height_spin):
        _type(box, "0.62")
    assert asked == []
    assert not any(b.autoDefault() or b.isDefault() for b in dlg.findChildren(QtWidgets.QPushButton))
    dlg.close()


def test_a_missed_drag_keeps_redo_and_says_how(qapp):
    dlg = _dialog(LINE_PLAN)
    dlg.canvas.set_selected(dlg.plan.walls[0])
    dlg.delete_selected()
    dlg.undo()
    x, y = max(dlg.plan.rooms, key=lambda r: r.polygon.area).label_point()
    dlg._on_opening_drawn((x, y), (x + 20, y), "door")
    assert dlg.notes_label.text() == "Drag along the wall, from one side of the opening to the other."
    dlg._on_wall_drawn((x, y), (x + 0.2, y))
    assert len(dlg._redo_stack) == 1 and len(dlg._undo_stack) == 0
    assert dlg.redo() is True


def test_ctrl_z_in_a_number_box_undoes_the_plan(qapp):
    dlg = _dialog(LINE_PLAN)
    dlg.show()
    dlg.activateWindow()
    qapp.processEvents()
    guess = _wall_m(dlg)
    box = dlg.wall_thick_spin
    _type(box, "0.31")
    QtTest.QTest.keyClick(box.lineEdit(), Qt.Key_Z, Qt.ControlModifier)
    assert _wall_m(dlg) == pytest.approx(guess)
    assert len(dlg._undo_stack) == 0 and len(dlg._redo_stack) == 1  # one step, not two
    QtTest.QTest.keyClick(box.lineEdit(), Qt.Key_Y, Qt.ControlModifier)
    assert _wall_m(dlg) == pytest.approx(0.31)
    QtTest.QTest.keyClick(box, Qt.Key_Z, Qt.ControlModifier)
    assert _wall_m(dlg) == pytest.approx(guess)
    QtTest.QTest.keyClick(box.lineEdit(), Qt.Key_Z, Qt.ControlModifier | Qt.ShiftModifier)
    assert _wall_m(dlg) == pytest.approx(0.31)

    _type(box, "0.4", end=None)  # still typing: the box undoes its own text
    QtTest.QTest.keyClick(box.lineEdit(), Qt.Key_Z, Qt.ControlModifier)
    assert _wall_m(dlg) == pytest.approx(0.31) and box.lineEdit().text() != "0.4"
    dlg.close()


def test_a_new_scale_works_the_rooms_out_again(qapp):
    dlg = _dialog(LINE_PLAN)
    w = _longest_wall(dlg)
    dlg.add_known_length((w.x0, w.y0), (w.x1, w.y1), 2.0)  # a slip: most rooms are far too small now
    assert len(dlg.plan.rooms) < 6
    dlg.add_known_length((w.x0, w.y0), (w.x1, w.y1), 12.25)
    assert len(dlg.plan.rooms) == 6 and dlg.scale_length_label.text() == "12.25 m"
    assert w.length * dlg.plan.scale.sx == pytest.approx(12.25)


def test_escape_cancels_the_drag_then_the_selection_and_never_closes(qapp):
    dlg = _dialog(LINE_PLAN)
    dlg.show()
    qapp.processEvents()
    n = len(dlg.plan.walls)
    dlg.set_tool("wall")
    dlg.canvas._drag_start, dlg.canvas._drag_end = (300.0, 300.0), (500.0, 300.0)
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_Escape)
    assert dlg.canvas._drag_start is None and dlg.canvas.tool == "wall" and len(dlg.plan.walls) == n
    dlg.canvas.set_selected(dlg.plan.walls[0])
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_Escape)
    assert dlg.canvas.selected is None and dlg.canvas.tool == "select" and dlg.tool_buttons["select"].isChecked()
    QtTest.QTest.keyClick(dlg.canvas, Qt.Key_Escape)
    shown = dlg.wall_thick_spin.text()
    _type(dlg.wall_thick_spin, "0.9", end=Qt.Key_Escape)
    assert dlg.wall_thick_spin.text() == shown and dlg.plan.scale.guessed
    assert dlg.isVisible()
    dlg.close()
    assert not dlg.isVisible()  # the window's own close button still works


def test_the_menu_entry_brings_the_window_back_as_it_was(qapp, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *a, **k: (asked.append(1), ("", ""))[1])
    monkeypatch.setenv("POSTTERRA_FEATURES", "floorplan")
    host = _DummyWin()
    menu = QtWidgets.QMenu()
    act = fpd.add_menu_entry(menu, host)
    act.trigger()
    assert asked == [1]  # nothing loaded: asks for a picture
    dlg = host._floorplan_dialog
    assert dlg.load_picture(LINE_PLAN) is True
    dlg.canvas.set_selected(dlg.plan.walls[0])
    dlg.delete_selected()
    plan, n = dlg.plan, len(dlg.plan.walls)
    dlg.close()
    act.trigger()
    assert asked == [1] and dlg.isVisible() and dlg.plan is plan and len(plan.walls) == n
    dlg.confirm = lambda message: True
    assert dlg.load_picture(_white(tmp_path)) is False
    act.trigger()
    assert asked == [1]  # a picture without a plan yet counts too
    dlg.close()


def test_closing_the_app_asks_about_unsaved_corrections(qapp, tmp_path):
    host = _DummyWin()
    assert fpd.may_close(host) is True  # the window was never opened
    dlg = _dialog(LINE_PLAN, host)
    host._floorplan_dialog = dlg
    asked, answer = [], [False]
    dlg.confirm = lambda message: (asked.append(message), answer[0])[1]
    assert fpd.may_close(host) is True and asked == []  # nothing corrected

    dlg.canvas.set_selected(dlg.plan.walls[0])
    dlg.delete_selected()
    assert fpd.may_close(host) is False
    assert asked == ["Your floor plan corrections aren't saved. Close anyway?"]
    answer[0] = True
    assert fpd.may_close(host) is True and len(asked) == 2
    host.synchronous = True
    assert fpd.may_close(host) is True and len(asked) == 2  # tests are never asked
    host.synchronous = False

    assert dlg.save_dxf(tmp_path / "plan.dxf") is True
    assert fpd.may_close(host) is True and len(asked) == 2
    dlg.rename_room(dlg.plan.rooms[0], "Kitchen")
    fpd.may_close(host)
    assert len(asked) == 3
    dlg.undo()  # back at what was saved
    assert fpd.may_close(host) is True and len(asked) == 3
    dlg.close()


def test_corrections_added_to_the_model_are_safe(qapp):
    from postterra_sketchmapper.project import Project

    host = _DummyWin(project=Project())
    host.project.new_scene()
    dlg = host._floorplan_dialog = _dialog(LINE_PLAN, host)
    dlg.rename_room(dlg.plan.rooms[0], "Kitchen")
    assert dlg.has_unsaved_corrections()
    assert dlg.add_to_model() is True
    assert not dlg.has_unsaved_corrections()
    dlg.close()


def test_the_wall_preview_is_the_wall_that_is_made(qapp):
    dlg = _dialog(LINE_PLAN)
    room = max(dlg.plan.rooms, key=lambda r: r.polygon.area)
    x0, y0, x1, y1 = room.polygon.bounds
    a, b = (x0 + 3, (y0 + y1) / 2), (x1 - 3, (y0 + y1) / 2 + 2)
    n = len(dlg.plan.rooms)
    shown = dlg.plan.snapped_wall(a, b)
    dlg.set_tool("wall")
    dlg.canvas._drag_start, dlg.canvas._drag_end = a, b
    assert dlg.canvas.drag_wall() == shown
    dlg._on_wall_drawn(a, b)
    made = dlg.plan.walls[-1]
    assert (made.x0, made.y0, made.x1, made.y1) == (shown.x0, shown.y0, shown.x1, shown.y1)
    assert len(dlg.plan.rooms) == n + 1


# ================================================================================================ Task 9: File menu
def _close_event(monkeypatch, answer):
    """What the main window's close event does with the floor plan's answer: (accepted, panels saved)."""
    from postterra_sketchmapper import gui

    class _Torn(Exception):
        pass

    class _Win:
        saved = False
        _floorplan_dialog = object()  # the floor plan window was opened

        def _may_close(self):
            return True

        def _save_panel_layout(self):
            self.saved = True

        def stop_autosave(self):
            raise _Torn  # from here on the window is taken down

    monkeypatch.setattr(fpd, "may_close", answer)
    from PySide6 import QtGui

    win, event = _Win(), QtGui.QCloseEvent()
    try:
        gui.MainWindow.closeEvent(win, event)
    except _Torn:
        pass
    return event.isAccepted(), win.saved


def test_the_main_window_asks_before_it_is_taken_down(qapp, monkeypatch):
    assert _close_event(monkeypatch, lambda win: False) == (False, False)
    assert _close_event(monkeypatch, lambda win: True) == (True, True)

    def broken(win):
        raise RuntimeError("anything")

    assert _close_event(monkeypatch, broken) == (True, True)  # a fault here never keeps the app open


def test_main_window_file_menu_has_entry_when_on(qapp, monkeypatch):
    monkeypatch.setenv("POSTTERRA_FEATURES", "floorplan")
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    texts = _file_menu_texts(w)
    assert any(t.startswith("Floor plan from a picture") for t in texts)


def test_main_window_file_menu_hides_entry_when_off(qapp, monkeypatch):
    monkeypatch.delenv("POSTTERRA_FEATURES", raising=False)
    monkeypatch.setitem(features.DEFAULTS, "floorplan", False)
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    texts = _file_menu_texts(w)
    assert not any(t.startswith("Floor plan from a picture") for t in texts)
