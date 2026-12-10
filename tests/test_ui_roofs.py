"""Select a roof piece (ui/roofsel.py): a click on a roof selects just the roof, its labels say its type, pitch,
ridge height and eaves, and Delete takes just the roof off. A stand-in window stands for the main window."""
import numpy as np
import pytest
import shiboken6
from PySide6 import QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.roofsel import RoofSelect, roof_labels

MADE = []


class Host(RoofSelect, QtWidgets.QWidget):
    """What RoofSelect uses of the main window."""

    def __init__(self, prj):
        QtWidgets.QWidget.__init__(self)
        MADE.append(self)
        self.project = prj
        self.selected, self.status, self.hints = [], [], []
        self.changes = self.outline_calls = 0
        self._init_roof_select()

    def _select_building(self, bid, toggle=False):
        self.selected = [bid]

    def _selected_building_ids(self):
        return list(self.selected)

    def render_outlines(self):
        self.outline_calls += 1

    def statusBar(self):
        return self

    def showMessage(self, text):
        self.status.append(text)

    def _hint(self, text):
        self.hints.append(text)

    def _after_model_change(self, select=None):
        self.changes += 1


@pytest.fixture
def host(qapp):
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable"))
    w = Host(prj)
    yield w
    shiboken6.delete(w)


def test_select_roof_selects_the_roof_and_its_building(host):
    assert host.select_roof(1) and host.selected_roof == 1 and host.selected == [1]
    assert host.selected_roof_building().id == 1 and host.outline_calls >= 1
    assert "Gable roof" in host.hints[-1]


def test_a_roof_is_no_longer_selected_once_its_building_is_not(host):
    host.select_roof(1)
    host.selected = []
    assert host.selected_roof_building() is None and host.selected_roof is None


def test_a_building_without_a_roof_piece_has_no_roof_to_select(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    w = Host(prj)
    try:
        assert not w.select_roof(1) and w.selected_roof is None
    finally:
        shiboken6.delete(w)


def test_roof_labels_of_a_gable(host):
    labels = roof_labels(host.project.building(1).roof)
    assert [t for _p, t in labels] == ["Gable roof", "pitch 30°", "ridge 1.73 m", "eaves 0.40 m"]
    assert all(np.asarray(p, float).shape == (3,) for p, _t in labels)


def test_roof_labels_of_a_flat_roof_with_a_parapet():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    nb = prj.set_roof(b.id, RoofSpec("flat", parapet=1.0))
    assert [t for _p, t in roof_labels(nb.roof)] == ["Flat roof", "thick 0.20 m", "parapet 1.00 m",
                                                     f"eaves {nb.roof.spec.overhang:.2f} m"]


def test_delete_selected_roof_takes_just_the_roof_off(host):
    prj = host.project
    walls = prj.building(1).solid
    steps = len(prj._undo)
    host.select_roof(1)
    assert host.delete_selected_roof()
    b = prj.building(1)
    assert b.roof is None and b.solid is walls and len(prj._undo) == steps + 1
    assert host.selected_roof is None and host.changes == 1
    assert not host.delete_selected_roof()  # nothing selected now


def test_clear_roof_selection(host):
    host.select_roof(1)
    host.clear_roof_selection()
    assert host.selected_roof is None


def test_a_roof_is_selected_only_while_its_building_is_selected_alone(host):
    host.select_roof(1)
    host.selected = [1, 2]  # Ctrl added another building: a roof alone is no longer what is selected
    assert host.selected_roof_building() is None and host.selected_roof is None


# ---------------------------------------------------------------------------------------------- the Roof tool
from PySide6 import QtCore, QtGui  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402

from postterra_sketchmapper import roofs  # noqa: E402
from postterra_sketchmapper.ui import store  # noqa: E402
from postterra_sketchmapper.ui.rooftools import ROOF_CHIPS, RoofTools  # noqa: E402


class _Plotter:
    def __init__(self):
        self.actors = {}

    def remove_actor(self, name, render=False):
        self.actors.pop(name, None)

    def render(self):
        pass


class ToolHost(RoofTools, Host):
    """What the Roof tool uses of the main window; _model_hit gives what self.hit says."""

    def __init__(self, prj):
        Host.__init__(self, prj)
        self.resize(900, 600)
        self.click_mode = "select"
        self.plotter = _Plotter()
        self.hit = None
        self._init_roof_tools()

    def set_mode(self, mode):
        self.click_mode = mode
        self._roof_mode_changed(mode)

    def free_view_rect(self):
        return QtCore.QRect(0, 0, 900, 600)

    def _model_hit(self, x, y):
        return self.hit


@pytest.fixture
def tool(qapp):
    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    w = ToolHost(prj)
    w.set_mode("roof")
    yield w
    shiboken6.delete(w)


def _on_top(w, bid=1):
    w.hit = {"bid": bid, "mid": None, "pos": np.array([5.0, 3.0, 6.0]), "normal": np.array([0.0, 0.0, 1.0]),
             "roof": False}


def test_roof_tool_in_tools_rail_and_key():
    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui import theme

    keys = [t[0] for t in gui.TOOLS]
    assert keys[keys.index("cut") + 1] == "roof"
    assert next(t for t in gui.TOOLS if t[0] == "roof")[2] == "Shift+R"
    assert "roof" in gui.MODEL_TOOLS and theme.TOOL_ICONS["roof"] == "roof"
    assert (theme.ICON_DIR / "roof.svg").is_file()


def test_chips_and_tab_cycle_and_are_remembered(tool):
    assert ROOF_CHIPS == roofs.KINDS + ("drawn",)
    assert tool.roof_chips.texts() == [roofs.LABELS[k] for k in roofs.KINDS] + ["Draw"]
    tool.choose_roof_kind("hip")
    assert store.settings().value("roof/kind") == "hip" and tool.roof_chips.lit_text() == "Hip"
    tab = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
    assert tool._roof_keys.eventFilter(tool, tab)
    assert tool.roof_kind == "pyramid" and store.settings().value("roof/kind") == "pyramid"
    tool.choose_roof_kind("sawtooth")
    tool.next_roof_kind()
    tool.next_roof_kind()
    assert tool.roof_kind == "flat"  # round past Draw


def test_click_puts_the_lit_type_on_and_edits_it(tool):
    prj = tool.project
    steps = len(prj._undo)
    tool.choose_roof_kind("hip")
    _on_top(tool)
    assert tool._roof_click(10, 10)
    assert prj.building(1).roof.spec.kind == "hip" and tool.roof_editing == 1 and len(prj._undo) == steps + 1
    tool.choose_roof_kind("gable")  # a chip (or Tab) changes the roof being edited
    assert prj.building(1).roof.spec.kind == "gable" and len(prj._undo) == steps + 2
    assert tool._roof_click(10, 10)  # the same type again: just goes on editing it
    assert len(prj._undo) == steps + 2
    tool.escape_roof()
    assert tool.roof_editing is None
    tool.choose_roof_kind("flat")  # nothing being edited: the chip alone changes no roof
    assert prj.building(1).roof.spec.kind == "gable"
    assert tool._roof_click(10, 10)
    assert prj.building(1).roof.spec.kind == "flat" and len(prj._undo) == steps + 3


def test_a_click_off_the_buildings_puts_no_roof_on(tool):
    tool.hit = None
    assert not tool._roof_click(10, 10)
    assert tool.project.building(1).roof is None and tool.roof_editing is None


def test_value_bar_changes_the_roof(tool):
    prj = tool.project
    _on_top(tool)
    tool.choose_roof_kind("gable")
    tool._roof_click(10, 10)
    steps = len(prj._undo)
    assert tool.roof_bar.isVisibleTo(tool)
    tool.roof_bar.ridge.setValue(2.5)
    assert prj.building(1).roof.spec.rise == pytest.approx(2.5) and len(prj._undo) == steps + 1
    turn = prj.building(1).roof.spec.turn
    tool.roof_bar.turn_btn.click()
    assert prj.building(1).roof.spec.turn is (not turn) and len(prj._undo) == steps + 2
    tool.roof_bar.pitch.setValue(40.0)
    assert prj.building(1).roof.pitch_deg() == pytest.approx(40.0) and len(prj._undo) == steps + 3
    tool.roof_bar.overhang.setValue(0.8)
    assert prj.building(1).roof.spec.overhang == pytest.approx(0.8)
    assert tool.roof_bar.ridge.value() == pytest.approx(prj.building(1).roof.spec.rise, abs=0.01)


def test_flat_roof_bar_shows_the_parapet_not_the_pitch(tool):
    _on_top(tool)
    tool.choose_roof_kind("flat")
    tool._roof_click(10, 10)
    bar = tool.roof_bar
    assert bar.parapet.isVisibleTo(bar) and not bar.pitch.isVisibleTo(bar) and not bar.ridge.isVisibleTo(bar)
    bar.parapet.setValue(1.0)
    assert tool.project.building(1).roof.spec.parapet == pytest.approx(1.0)


def test_typed_values(tool):
    prj = tool.project
    _on_top(tool)
    tool.choose_roof_kind("gable")
    tool._roof_click(10, 10)
    assert tool._roof_typed("30°") and prj.building(1).roof.pitch_deg() == pytest.approx(30.0)
    assert tool._roof_typed("35d") and prj.building(1).roof.pitch_deg() == pytest.approx(35.0)
    assert tool._roof_typed("2.5") and prj.building(1).roof.spec.rise == pytest.approx(2.5)
    assert tool._roof_typed("abc")  # said, not passed on
    assert "pitch" in tool.hints[-1].lower() or "number" in tool.hints[-1].lower()
    tool.escape_roof()
    assert not tool._roof_typed("2.5")  # no roof being edited: for someone else


def test_hand_made_roof_bar_says_so(tool):
    prj = tool.project
    _on_top(tool)
    tool.choose_roof_kind("gable")
    tool._roof_click(10, 10)
    b = prj.building(1)
    prj.roof_face_edit(b.id, lambda s: s)  # any hand edit makes it hand-made
    assert not prj.building(1).roof.parametric
    tool._roof_click(10, 10)  # a click on a hand-made roof: edits it, keeps the hand edits
    bar = tool.roof_bar
    assert prj.building(1).roof.spec.kind == "custom"
    assert bar.note.isVisibleTo(bar) and bar.note.text() == roofs.HAND_MADE
    assert not any(box.isEnabled() for box in (bar.pitch, bar.ridge, bar.overhang, bar.thickness, bar.parapet))
    tool.choose_roof_kind("hip")  # picking a type starts again from settings
    assert prj.building(1).roof.spec.kind == "hip" and bar.pitch.isEnabled()


def test_delete_and_esc(tool):
    prj = tool.project
    _on_top(tool)
    tool._roof_click(10, 10)
    assert tool.delete_edited_roof()
    assert prj.building(1).roof is None and tool.roof_editing is None
    tool._roof_click(10, 10)
    assert tool.roof_editing == 1 and tool._roof_busy()
    tool.escape_roof()
    assert tool.roof_editing is None and not tool.roof_bar.isVisibleTo(tool)


def test_value_bar_shows_for_a_roof_selected_in_select(tool):
    _on_top(tool)
    tool._roof_click(10, 10)
    tool.set_mode("select")
    assert not tool.roof_bar.isVisibleTo(tool)
    tool.select_roof(1)
    tool._roof_bar_update()
    assert tool.roof_bar.isVisibleTo(tool)
    tool.roof_bar.overhang.setValue(0.9)
    assert tool.project.building(1).roof.spec.overhang == pytest.approx(0.9)
