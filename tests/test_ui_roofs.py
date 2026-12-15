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
    assert [t for _p, t in labels] == ["Gable roof", "pitch 30°", "ridge 1.73 m", "eaves 0.40 m", "width 6.80 m",
                                       "length 10.80 m"]  # width and length: owner 14 Dec (tests/test_free_roof*)
    assert all(np.asarray(p, float).shape == (3,) for p, _t in labels)


def test_roof_labels_of_a_flat_roof_with_a_parapet():
    prj = Project()
    b = prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    nb = prj.set_roof(b.id, RoofSpec("flat", parapet=1.0))
    assert [t for _p, t in roof_labels(nb.roof)] == ["Flat roof", "thick 0.20 m", "parapet 1.00 m",
                                                     f"eaves {nb.roof.spec.overhang:.2f} m", "width 6.00 m",
                                                     "length 10.00 m"]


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


def test_after_delete_the_hint_says_the_roof_is_off(host):
    # the chip in the 3D view said 'Gable roof ... Delete takes the roof off' after the roof was off
    host.select_roof(1)
    host.delete_selected_roof()
    assert "Delete takes the roof off" not in host.hints[-1]
    assert host.hints[-1].startswith("The roof of building #1 is off")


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

    def add_mesh(self, mesh, name=None, **kw):
        self.actors[name] = mesh
        return mesh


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

    @staticmethod
    def _roof_screen(p):
        """Metres to pixels: x and y (plan) both run across the screen, z up it; 100 px a metre."""
        p = np.asarray(p, float)
        return float(100.0 * (p[0] + p[1])), float(100.0 * p[2])

    def _live_actor(self, o, name):
        self.plotter.actors[name] = o

    @staticmethod
    def _roof_plane_point(x, y, z):
        """Draw's points: pixels straight onto the plan, 100 px a metre."""
        return np.array([x / 100.0, y / 100.0])

    def undo(self):
        """As the window's undo: a roof drag under way is cancelled first, and nothing is undone."""
        if self._roof_interrupted():
            return
        self.project.undo()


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
    assert ROOF_CHIPS == roofs.KINDS + (
        "drawn", "dormer", "hip_dormer", "cupola", "autofold", "wing", "extrude", "split",
    )
    assert tool.roof_chips.texts() == [roofs.LABELS[k] for k in roofs.KINDS] + [
        "Draw", "Dormer", "Hip Dormer", "Cupola", "Fold / Pull",
        "Draw Wing", "Extrude Profile", "Split Face",
    ]
    tool.choose_roof_kind("hip")
    assert store.settings().value("roof/kind") == "hip" and tool.roof_chips.lit_text() == "Hip"
    tab = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, Qt.Key_Tab, Qt.NoModifier)
    assert tool._roof_keys.eventFilter(tool, tab)
    assert tool.roof_kind == "pyramid" and store.settings().value("roof/kind") == "pyramid"
    tool.choose_roof_kind("cupola")
    tool.next_roof_kind()
    assert tool.roof_kind == "autofold"
    tool.next_roof_kind()
    assert tool.roof_kind == "wing"
    tool.next_roof_kind()
    assert tool.roof_kind == "extrude"
    tool.next_roof_kind()
    assert tool.roof_kind == "split"
    tool.next_roof_kind()
    assert tool.roof_kind == "flat"  # round past Split Face


def test_click_puts_the_lit_type_on_and_edits_it(tool):
    prj = tool.project
    steps = len(prj._undo)
    tool.choose_roof_kind("hip")
    _on_top(tool)
    assert tool._roof_click(10, 10)
    assert prj.building(1).roof.spec.kind == "hip" and tool.roof_editing == 1 and len(prj._undo) == steps + 1
    tool.choose_roof_kind("gable")  # a chip lights the type for the next click; the roof edited stays (picked
    assert prj.building(1).roof.spec.kind == "hip" and len(prj._undo) == steps + 1  # for the next building, say)
    assert tool._roof_click(10, 10)  # a click with Gable lit: a gable
    assert prj.building(1).roof.spec.kind == "gable" and len(prj._undo) == steps + 2
    assert tool._roof_click(10, 10)  # the same type again: just goes on editing it
    assert len(prj._undo) == steps + 2
    tool.escape_roof()
    assert tool.roof_editing is None
    tool.choose_roof_kind("flat")
    assert tool._roof_click(10, 10)
    assert prj.building(1).roof.spec.kind == "flat" and len(prj._undo) == steps + 3


def test_tab_changes_the_roof_being_edited(tool):
    prj = tool.project
    tool.choose_roof_kind("gable")
    _on_top(tool)
    tool._roof_click(10, 10)
    steps = len(prj._undo)
    tool.next_roof_kind()  # Tab
    assert tool.roof_kind == "hip" and prj.building(1).roof.spec.kind == "hip" and len(prj._undo) == steps + 1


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
    tool.escape_roof()
    tool._roof_click(10, 10)  # a first click on a hand-made roof: edits it, keeps the hand edits
    bar = tool.roof_bar
    assert prj.building(1).roof.spec.kind == "custom"
    assert bar.note.isVisibleTo(bar) and bar.note.text() == roofs.HAND_MADE
    assert not any(box.isEnabled() for box in (bar.pitch, bar.ridge, bar.overhang, bar.thickness, bar.parapet))
    tool.choose_roof_kind("hip")
    assert prj.building(1).roof.spec.kind == "custom"  # the chip alone: still hand-made
    tool._roof_click(10, 10)  # a type picked, the roof clicked again: starts again from settings
    assert prj.building(1).roof.spec.kind == "hip" and bar.pitch.isEnabled()


def test_delete_and_esc(tool):
    prj = tool.project
    _on_top(tool)
    tool._roof_click(10, 10)
    assert tool.delete_edited_roof()
    assert prj.building(1).roof is None and tool.roof_editing is None
    assert tool.hints[-1].startswith("The roof of building #1 is off")  # not the stale 'Gable roof on ...'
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


# ---------------------------------------------------------------------------------------------- handles and drags
def _gable(tool):
    _on_top(tool)
    tool.choose_roof_kind("gable")
    tool._roof_click(10, 10)
    return tool.project.building(1)


def _ridge(tool, b):
    p, q = b.roof.ridge_line()
    return {"kind": "ridge", "bid": b.id, "point": (np.asarray(p) + np.asarray(q)) / 2, "edge": None}


def _eave(tool, b, out):
    p, q, o = next(e for e in b.roof.eave_edges() if np.allclose(e[2], out))
    return {"kind": "eave", "bid": b.id, "point": (p + q) / 2, "edge": (p, q, o)}


def _drag(tool, h, dx, dy, monkeypatch, release=True):
    monkeypatch.setattr(tool, "_roof_handle_at", lambda x, y: h)
    x0, y0 = tool._roof_screen(h["point"])
    assert tool._roof_press(x0, y0)
    for t in (0.25, 0.5, 1.0):
        tool._roof_drag_move(x0 + t * dx, y0 + t * dy)
    if release:
        tool._roof_release(x0 + dx, y0 + dy)


def test_ridge_drag_up_sets_the_rise(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    rise, steps = b.roof.spec.rise, len(prj._undo)
    _drag(tool, _ridge(tool, b), 0, 40, monkeypatch, release=False)
    assert "cut_preview_0" in tool.plotter.actors and prj.building(1) is b  # drawn live, the project unchanged
    tool._roof_release(*np.add(tool._roof_screen(_ridge(tool, b)["point"]), (0, 40)))
    nb = prj.building(1)
    assert nb.roof.spec.rise == pytest.approx(rise + 0.4, abs=0.01) and len(prj._undo) == steps + 1
    assert tool._roof_drag is None and tool._live is None


def test_ridge_drag_across_sets_the_shift(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    _drag(tool, _ridge(tool, b), 50, 0, monkeypatch)
    assert prj.building(1).roof.spec.shift == pytest.approx(0.5, abs=0.01)
    assert prj.building(1).roof.spec.rise == pytest.approx(b.roof.spec.rise)


def test_eave_drag_out_sets_the_overhang(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    o = b.roof.spec.overhang
    _drag(tool, _eave(tool, b, (0.0, -1.0, 0.0)), -30, 0, monkeypatch)  # south eaves: out is -y, -100 px a metre
    assert prj.building(1).roof.spec.overhang == pytest.approx(o + 0.3, abs=0.01)


def test_typed_after_a_drag_is_exact(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    steps = len(prj._undo)
    _drag(tool, _ridge(tool, b), 0, 40, monkeypatch)
    assert tool._roof_typed("3")
    assert prj.building(1).roof.spec.rise == pytest.approx(3.0) and len(prj._undo) == steps + 1
    _drag(tool, _eave(tool, prj.building(1), (0.0, 1.0, 0.0)), 20, 0, monkeypatch)
    assert tool._roof_typed("0.75")  # after an eaves drag: the overhang
    assert prj.building(1).roof.spec.overhang == pytest.approx(0.75) and len(prj._undo) == steps + 2
    prj.undo()
    assert prj.building(1).roof.spec.overhang == pytest.approx(b.roof.spec.overhang)
    assert prj.building(1).roof.spec.rise == pytest.approx(3.0)


def test_a_small_wiggle_changes_nothing(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    steps = len(prj._undo)
    _drag(tool, _ridge(tool, b), 2, 2, monkeypatch)
    assert len(prj._undo) == steps and prj.building(1) is b


def test_undo_during_ridge_drag_cancels_it(tool, monkeypatch):
    prj = tool.project
    b = _gable(tool)
    steps = len(prj._undo)
    _drag(tool, _ridge(tool, b), 0, 40, monkeypatch, release=False)
    tool.undo()
    assert tool._roof_drag is None and tool._live is None and "cut_preview_0" not in tool.plotter.actors
    assert prj.building(1) is b and len(prj._undo) == steps
    tool._roof_release(0, 0)  # the release after it does nothing
    assert prj.building(1) is b


def test_handles_hidden_on_a_hand_made_roof(tool):
    prj = tool.project
    b = _gable(tool)
    x, y = tool._roof_screen(_ridge(tool, b)["point"])
    assert tool._roof_handle_at(x, y) is not None
    assert "roof_handles" in tool.plotter.actors
    prj.roof_face_edit(b.id, lambda s: s)
    assert tool._roof_handle_at(x, y) is None
    tool.escape_roof()  # a hand edit is made with another tool, which ends the Roof tool's editing
    tool._roof_click(10, 10)
    assert prj.building(1).roof.spec.kind == "custom"
    assert tool._roof_handle_at(x, y) is None and "roof_handles" not in tool.plotter.actors


def test_handle_at_finds_the_ridge_and_the_eaves(tool):
    b = _gable(tool)
    x, y = tool._roof_screen(_ridge(tool, b)["point"])
    h = tool._roof_handle_at(x + 3, y)
    assert h is not None and h["kind"] == "ridge" and h["bid"] == b.id
    p, q, _o = next(e for e in b.roof.eave_edges() if e[2][1] < 0)
    x, y = tool._roof_screen((p + q) / 2)
    h = tool._roof_handle_at(x, y - 4)
    assert h is not None and h["kind"] == "eave"
    assert tool._roof_handle_at(x, y - 40) is None


# ---------------------------------------------------------------------------------------------- the Draw chip
def _start_draw(tool):
    prj = tool.project
    tool.choose_roof_kind("drawn")
    _on_top(tool)
    return len(prj._undo)


def test_draw_two_points_then_type_height_makes_a_drawn_roof(tool):
    prj = tool.project
    steps = _start_draw(tool)
    assert tool._roof_click(200, 300) and tool._roof_draw["pts"][0] == pytest.approx((2.0, 3.0))
    assert "roof_draw" in tool.plotter.actors  # the line drawn so far
    tool.hit = None  # the next points needn't be over the building's faces
    assert tool._roof_click(800, 300)
    assert tool._roof_typed("")  # Enter: the points are done, now the height
    assert tool._roof_draw["stage"] == "lift" and prj.building(1).roof is None
    assert tool._roof_typed("2")
    r = prj.building(1).roof
    assert r.spec.kind == "drawn" and [tuple(p) for p in r.spec.ridge] == [(2.0, 3.0, 8.0), (8.0, 3.0, 8.0)]
    assert len(prj._undo) == steps + 1 and tool._roof_draw is None and tool.roof_editing == 1
    assert "roof_draw" not in tool.plotter.actors
    n = r.solid.normals()
    assert int(((n[:, 2] > 0.05) & (n[:, 2] < 0.999)).sum()) == 4  # a hip: four slopes


def test_draw_one_point_is_a_peak(tool):
    prj = tool.project
    _start_draw(tool)
    tool._roof_click(500, 300)
    tool._roof_typed("")
    tool._roof_typed("3")
    assert [tuple(p) for p in prj.building(1).roof.spec.ridge] == [(5.0, 3.0, 9.0)]


def test_a_second_click_on_the_same_point_ends_the_points(tool):
    _start_draw(tool)
    tool._roof_click(200, 300)
    tool._roof_click(800, 300)
    tool._roof_click(800, 300)  # a double click
    assert tool._roof_draw["stage"] == "lift" and len(tool._roof_draw["pts"]) == 2


def test_a_point_near_a_wall_snaps_onto_it(tool):
    _start_draw(tool)
    tool._roof_click(20, 300)
    assert tool._roof_draw["pts"][0] == pytest.approx((0.0, 3.0))


def test_draw_refused_outside_the_walls_says_why(tool):
    prj = tool.project
    steps = _start_draw(tool)
    tool._roof_click(200, 300)
    tool._roof_click(1200, 300)
    assert "Draw the ridge inside the walls" in tool.hints[-1]
    assert len(tool._roof_draw["pts"]) == 1 and prj.building(1).roof is None and len(prj._undo) == steps


def test_lift_with_the_mouse_then_click(tool):
    prj = tool.project
    _start_draw(tool)
    tool._roof_click(200, 300)
    tool._roof_click(800, 300)
    tool._roof_typed("")
    tool._roof_draw_move(200, 750)  # 1.5 m above the eaves (100 px a metre up the screen)
    assert "cut_preview_0" in tool.plotter.actors and prj.building(1).roof is None
    tool._roof_click(200, 750)
    assert [p[2] for p in prj.building(1).roof.spec.ridge] == pytest.approx([7.5, 7.5])
    assert tool._live is None


def test_esc_drops_the_drawing(tool):
    prj = tool.project
    steps = _start_draw(tool)
    tool._roof_click(200, 300)
    assert tool._roof_busy()
    tool.escape_roof()
    assert tool._roof_draw is None and "roof_draw" not in tool.plotter.actors
    assert prj.building(1).roof is None and len(prj._undo) == steps


def test_undo_during_a_drawing_drops_it(tool):
    prj = tool.project
    steps = _start_draw(tool)
    tool._roof_click(200, 300)
    tool.undo()
    assert tool._roof_draw is None and len(prj._undo) == steps


def test_rough_clicks_snap_to_the_middle_and_square_to_the_walls(tool):
    prj = tool.project
    _start_draw(tool)
    tool._roof_click(200, 308)  # 8 cm off the middle line: onto it
    tool._roof_click(800, 280)  # 20 cm off it, but less than 3° off square: in line with the first
    assert tool._roof_draw["pts"][0] == pytest.approx((2.0, 3.0)) and tool._roof_draw["pts"][1] == pytest.approx((8.0, 3.0))
    tool._roof_typed("")
    tool._roof_typed("2")
    n = prj.building(1).roof.solid.normals()
    assert int(((n[:, 2] > 0.05) & (n[:, 2] < 0.999)).sum()) == 4


def test_a_point_well_off_square_is_kept_where_it_is(tool):
    _start_draw(tool)
    tool._roof_click(200, 300)
    tool._roof_click(700, 500)  # 22° off square: a crooked ridge on purpose
    assert tool._roof_draw["pts"][1] == pytest.approx((7.0, 5.0))


# =========================================================================== final review 6: closed groups
def test_roof_tool_refuses_a_building_shut_inside_a_closed_group(qapp):
    from postterra_sketchmapper.ui.components import ComponentTools

    class GroupHost(ComponentTools, ToolHost):
        edit_path = []  # no group opened

    prj = Project()
    prj.add_building(box(0, 0, 10, 6), 6.0, base_z=0.0)
    prj.make_group([1], [], "Terrace")
    w = GroupHost(prj)
    try:
        w.set_mode("roof")
        _on_top(w)
        steps = len(prj._undo)
        for kind in ("gable", "drawn"):
            w.choose_roof_kind(kind)
            w._roof_click(10, 10)
            assert prj.building(1).roof is None and len(prj._undo) == steps and w._roof_draw is None, kind
            assert "double-click it to edit inside it" in w.hints[-1]
        prj.set_roof(1, RoofSpec("hip"), checkpoint=False)  # (put on inside the group, earlier)
        w.edit_roof_with_tool(1)  # the right-click menu's "Roof tool…"
        assert w.roof_editing is None and "double-click it to edit inside it" in w.hints[-1]
        w.edit_path = [prj.groups[0].id]  # opened: its buildings can be edited
        w.choose_roof_kind("gable")
        w._roof_click(10, 10)
        assert prj.building(1).roof.spec.kind == "gable"
    finally:
        shiboken6.delete(w)


def test_new_or_open_forgets_the_roof_being_edited(tool):  # final review 7
    _on_top(tool)
    tool.choose_roof_kind("gable")
    tool._roof_click(10, 10)
    assert tool.roof_editing == 1 and tool.roof_bar.isVisibleTo(tool)
    tool._roof_project_changed()  # New, or another project opened: ids start at 1 again
    assert tool.roof_editing is None and tool._roof_last is None and not tool.roof_bar.isVisibleTo(tool)
    assert "roof_handles" not in tool.plotter.actors


def test_a_roof_note_shows_once_after_a_change(host):  # final review 8: the spec's hints outside the Roof tool
    host.project.last_roof_note = "The roof no longer fits the walls, so it stays as it was."
    host._show_roof_note()
    QtWidgets.QApplication.processEvents()  # after the tool's own message
    assert host.hints[-1] == "The roof no longer fits the walls, so it stays as it was."
    assert host.project.last_roof_note == ""
    n = len(host.hints)
    host._show_roof_note()
    QtWidgets.QApplication.processEvents()
    assert len(host.hints) == n  # once
