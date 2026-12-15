"""Offscreen UI tests for the Floor plan from a picture dialog (Task 8) and File menu entry (Task 9)."""
from __future__ import annotations

from pathlib import Path

import pytest
from PySide6 import QtCore, QtWidgets

from postterra_sketchmapper import features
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


# ================================================================================================ Task 9: File menu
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
