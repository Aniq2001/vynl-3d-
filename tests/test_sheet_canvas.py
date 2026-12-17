"""Working on the sheet itself in the Drawing sheets window: order and names of sheets, dimensions, details and lines by
clicks, choosing, moving, the menus and small windows (ui/sheet_canvas, sheet_picking, sheet_menus, sheet_more_dialogs)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtTest, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.sheets import anchors, arrange, details, handdims, hatchrules, kinds, layout, shapes, store
from postterra_sketchmapper.sheets.model import Sheet, ViewSpec
from postterra_sketchmapper.ui import sheet_dialogs, sheet_more_dialogs
from postterra_sketchmapper.ui import sheets_window as sw
from sheets_fixtures import add_model, box_mesh, design_courtyard, design_gable, design_l_shape, room_ring_mesh

PAT = ";%UNITS=MM\n*ANSI31, steel\n45, 0,0, 0,3.175\n*BRK, brick\n0, 0,0, 0,3\n90, 0,0, 3,4, 3,-3\n"


class Host(QtWidgets.QWidget):
    _more_sheets = True

    def __init__(self, prj):
        super().__init__()
        self.project = prj
        self.selected_models, self.section = set(), None

    def _selected_building_ids(self):
        return []

    def undo(self):
        self.project.undo()

    def redo(self):
        self.project.redo()


def design():
    prj = Project()
    prj.add_building(box(0, 0, 12, 8), 6.0)
    add_model(prj, "House", *room_ring_mesh(16, 1, 26, 8, 0.3, 3))
    add_model(prj, "Pier", *box_mesh(20, 3, 0, 21.5, 4.5, 3), layer="Piers")
    return prj


@pytest.fixture
def win(qapp):
    prj = design()
    store.set_sheets(prj, [
        Sheet(name="Plan", paper="A2", number="1", views=[ViewSpec("plan", 100, x=200.0, y=220.0),
                                                          ViewSpec("note", 100, x=430.0, y=300.0,
                                                                   options={"text": "Read me"})]),
        Sheet(name="Front", paper="A3", number="2", views=[ViewSpec("elevation", 100, options={"side": "S"})])])
    host = Host(prj)
    w = sw.SheetsWindow(host)
    w.resize(1500, 950)
    w.show()
    w.host = host
    yield w
    w.close()
    host.deleteLater()


def put(w, *xyz):
    """The place on the paper of a model point on the first view."""
    sd = w._cv_now()
    v = np.asarray(sd.results[0].ctx.to_view(np.array([xyz], float)), float)[0] + sd.places[0]
    return float(v[0]), float(v[1])


def send(w, kind, at, button=Qt.LeftButton, buttons=None, mods=Qt.NoModifier):
    pos = w._cv_pixel(*at)
    down = button if buttons is None else buttons
    if kind == QtCore.QEvent.MouseButtonRelease:
        down = Qt.NoButton
    e = QtGui.QMouseEvent(kind, pos, w.preview.mapToGlobal(pos), button, down, mods)
    QtWidgets.QApplication.sendEvent(w.preview, e)


def click(w, at, mods=Qt.NoModifier, button=Qt.LeftButton):
    send(w, QtCore.QEvent.MouseButtonPress, at, button, mods=mods)
    send(w, QtCore.QEvent.MouseButtonRelease, at, button, mods=mods)


def hover(w, at, mods=Qt.NoModifier):
    send(w, QtCore.QEvent.MouseMove, at, Qt.NoButton, Qt.NoButton, mods)


def drag(w, a, b, mods=Qt.NoModifier):
    send(w, QtCore.QEvent.MouseButtonPress, a, mods=mods)
    for t in (0.3, 0.7, 1.0):
        p = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
        send(w, QtCore.QEvent.MouseMove, p, Qt.NoButton, Qt.LeftButton, mods)
    send(w, QtCore.QEvent.MouseButtonRelease, b, mods=mods)


def key(w, k, mods=Qt.NoModifier):
    QtTest.QTest.keyClick(w.preview, k, mods)


def saved(w):
    return store.sheets_of(w.prj)


def steps(w):
    return len(w.prj._undo)


def texts_of(menu):
    return [a.text() for a in menu.actions() if a.text()]


# =========================================================================== sheets
def test_duplicate_rename_and_reorder(win):
    n = steps(win)
    win.duplicate_sheet()
    assert [s.name for s in saved(win)] == ["Plan", "Plan copy", "Front"] and steps(win) == n + 1
    assert win.sheet_list.currentRow() == 1
    win.sheet_list.item(1).setText("Second plan")  # typed over in the list
    assert saved(win)[1].name == "Second plan" and steps(win) == n + 2
    win.sheet_list.item(1).setText("   ")
    assert win.sheet_list.item(1).text() == "Second plan" and steps(win) == n + 2
    assert win.move_sheet(1) and [s.name for s in saved(win)] == ["Plan", "Front", "Second plan"]
    assert not win.move_sheet(1)
    win.number_sheets()
    assert [s.number for s in saved(win)] == ["1", "2", "3"]
    # dragged in the list
    m = win.sheet_list.model()
    assert m.moveRow(QtCore.QModelIndex(), 2, QtCore.QModelIndex(), 0)
    QtWidgets.QApplication.processEvents()
    assert [s.name for s in saved(win)] == ["Second plan", "Plan", "Front"]
    assert [win.sheet_list.item(i).text() for i in range(3)] == ["Second plan", "Plan", "Front"]
    for _ in range(steps(win) - n):
        win._mn_undo("undo")
    assert [s.name for s in saved(win)] == ["Plan", "Front"] and win.sheet_list.count() == 2
    win._mn_undo("redo")
    assert len(saved(win)) == 3


def test_rename_by_the_menu(win, monkeypatch):
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(lambda *a, **k: ("Level  0", True)))
    assert win.ask_sheet_name() and saved(win)[0].name == "Level 0"


# =========================================================================== dimensions
def test_one_size_by_three_clicks_follows_the_model(win):
    n = steps(win)
    assert win.start_tool("dim-line")
    a, b = put(win, 0, 0, 0), put(win, 12, 0, 0)
    hover(win, a)
    click(win, (a[0] + 0.6, a[1] - 0.5))  # near the corner: it snaps
    hover(win, b)
    click(win, b)
    hover(win, (a[0] + 30, a[1] - 14))
    assert win._cv_ghost().prims
    click(win, (a[0] + 30, a[1] - 14))
    dim = handdims.of(saved(win)[0].views[0])[0]
    assert steps(win) == n + 1 and dim["off"] == pytest.approx(-14, abs=0.6) and dim["ends"][0]["on"] == ["b", 1]
    assert win._tool is not None  # the next one, until Esc
    key(win, Qt.Key_Escape)
    assert win._tool is None and win.isVisible()
    words = [p.text for _w, d in win._sd.drawn for p in d.prims if hasattr(p, "text")]
    assert words == ["12.00"]
    win.prj.checkpoint()
    win.prj.buildings[0].polygon = box(0, 0, 13.5, 8)
    win.prj._rev += 1
    win.reload_if_changed()
    assert [p.text for _w, d in win._cv_now().drawn for p in d.prims if hasattr(p, "text")] == ["13.50"]


def test_a_chain_ends_with_enter_and_shift_measures_level(win):
    win.start_tool("dim-chain")
    P = [put(win, *p) for p in ((0, 8, 0), (12, 8, 0), (16, 8, 0), (26, 8, 0))]
    click(win, P[0])
    click(win, P[1])
    click(win, (P[0][0] + 20, P[0][1] + 15), Qt.ShiftModifier)
    click(win, P[2])
    click(win, P[3])
    key(win, Qt.Key_Return)
    d = handdims.of(saved(win)[0].views[0])[0]
    assert d["kind"] == "chain" and len(d["ends"]) == 4 and d["dir"] == 0
    key(win, Qt.Key_Escape)
    words = [p.text for _w, g in win._cv_now().drawn for p in g.prims if hasattr(p, "text")]
    assert words == ["12.00", "4.00", "10.00"]


def test_baseline_ends_with_the_right_button_and_an_angle(win):
    win.start_tool("dim-base")
    for p in ((0, 0, 0), (12, 0, 0)):
        click(win, put(win, *p))
    x, y = put(win, 0, 0, 0)
    click(win, (x + 10, y - 12))
    click(win, put(win, 16, 1, 0))
    click(win, (x, y - 30), button=Qt.RightButton)
    assert win._tool is None and win._skip_menu
    win.start_tool("dim-angle")
    for p in ((0, 0, 0), (12, 0, 0), (12, 8, 0)):
        click(win, put(win, *p))
    click(win, (x + 25, y + 5))
    key(win, Qt.Key_Escape)
    kinds_ = [d["kind"] for d in handdims.of(saved(win)[0].views[0])]
    assert kinds_ == ["base", "angle"]
    words = [p.text for _w, g in win._cv_now().drawn for p in g.prims if hasattr(p, "text")]
    assert words[:2] == ["12.00", "16.00"] and words[2].endswith("°")


def _with_a_dim(win):
    win.start_tool("dim-line")
    a, b = put(win, 0, 0, 0), put(win, 16, 1, 0)
    for at in (a, b, (a[0] + 60, a[1] - 20)):
        click(win, at)
    key(win, Qt.Key_Escape)
    d = next(g for w, g in win._cv_now().drawn if w[0] == "dim")
    t = next(p for p in d.prims if hasattr(p, "text"))
    return tuple(float(v) for v in t.corners().mean(0))


def test_a_dimension_is_dragged_worded_turned_and_deleted(win, monkeypatch):
    at = _with_a_dim(win)
    click(win, at)
    assert win._picked == [("dim", 0, 0)]
    off = handdims.of(saved(win)[0].views[0])[0]["off"]
    n = steps(win)
    drag(win, at, (at[0], at[1] - 10))
    new = handdims.of(saved(win)[0].views[0])[0]["off"]
    assert off - new == pytest.approx(10, abs=0.6) and steps(win) == n + 1
    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(lambda *a, **k: ("<> clear", True)))
    assert win.edit_thing(("dim", 0, 0), (at[0], at[1] - 10))
    assert handdims.of(saved(win)[0].views[0])[0]["texts"] == {"0": "<> clear"}
    win.measure_along(("dim", 0, 0), 0.0)
    words = [p.text for _w, g in win._cv_now().drawn for p in g.prims if hasattr(p, "text")]
    assert words == ["16.00 clear"]
    assert win.set_dim_text(("dim", 0, 0), 0, "<>") and "texts" not in handdims.of(saved(win)[0].views[0])[0]
    win.pick([("dim", 0, 0)])
    key(win, Qt.Key_Delete)
    assert handdims.of(saved(win)[0].views[0]) == []
    win._mn_undo("undo")
    assert len(handdims.of(saved(win)[0].views[0])) == 1


def test_a_click_beside_the_views_says_what_to_do(win):
    win.start_tool("dim-line")
    click(win, (500, 30))
    assert "Click on a plan" in win.warnings.text() and not win._tool["hits"]
    win.sheet_list.setCurrentRow(1)
    assert win._tool is None  # another sheet: the tool stops
    win._sheets[1].views.clear()
    win._commit()
    win._show_sheet()
    assert not win.start_tool("dim-line") and "There is no plan" in win.warnings.text()


# =========================================================================== details and marks
@pytest.mark.parametrize("tool,shape", [("detail-circle", "circle"), ("detail-box", "box")])
def test_a_detail_by_two_clicks(win, tool, shape):
    n = steps(win)
    win.start_tool(tool)
    x, y = put(win, 20, 3, 0)
    click(win, (x, y))
    hover(win, (x + 10, y + 8))
    click(win, (x + 10, y + 8))
    sh = saved(win)[0]
    v = sh.views[-1]
    assert steps(win) == n + 1 and v.kind == "detail" and v.options["shape"] == shape and v.scale == 25
    assert v.options["of"] == details.view_id(sh.views[0]) and details.view_id(v)
    sd = win._cv_now()
    b = sd.boxes[-1]
    assert b[0] >= 0 and b[1] >= 0 and b[2] <= sd.width and b[3] <= sd.height
    x0, y0, x1, y1 = layout.view_area(sh)
    click(win, (300, 200))  # where its middle goes
    b = win._cv_now().boxes[-1]
    assert (b[0] + b[2]) / 2 == pytest.approx(300, abs=1) and (b[1] + b[3]) / 2 == pytest.approx(200, abs=1)
    assert [win.view_list.item(i).text() for i in range(3)][-1].startswith("Detail")


def test_too_small_a_detail_is_refused(win):
    win.start_tool("detail-box")
    x, y = put(win, 23, 6, 0)
    click(win, (x, y))
    click(win, (x + 10, y + 0.05))
    assert "too small" in win.warnings.text() and len(saved(win)[0].views) == 2


def test_section_marks_grid_and_turning(win, monkeypatch):
    win.pick([("view", 0)])
    assert win.show_section_marks(True) and "There is no section" in win.warnings.text()
    assert saved(win)[0].views[0].options["sections"] is True
    assert win.set_coordinate_grid({"step": 5.0, "look": "crosses"})
    assert win.turn_views(30.0) and saved(win)[0].views[0].options["turn"] == 30.0
    assert win._picked == [("view", 0)]
    assert win.turn_views(None) and "turn" not in saved(win)[0].views[0].options  # north is up already
    monkeypatch.setattr(QtWidgets.QInputDialog, "getDouble", staticmethod(lambda *a, **k: (-90.0, True)))
    assert win.ask_turn() and saved(win)[0].views[0].options["turn"] == 270.0


# =========================================================================== choosing, moving, arranging
def test_choosing_several_and_dragging_them(win):
    note = arrange.box_of(win._cv_now(), ("view", 1))
    at = ((note[0] + note[2]) / 2, (note[1] + note[3]) / 2)
    inside = put(win, 5, 5, 0)
    click(win, inside)
    assert win._picked == [("view", 0)] and win.view_list.currentRow() == 0
    click(win, at, Qt.ShiftModifier)
    assert win._picked == [("view", 0), ("view", 1)] and len(win.view_list.selectedItems()) == 2
    before = [(v.x, v.y) for v in saved(win)[0].views]
    n = steps(win)
    drag(win, inside, (inside[0] + 12, inside[1] + 7))
    after = [(v.x, v.y) for v in saved(win)[0].views]
    for a, b in zip(before, after):
        assert np.subtract(b, a) == pytest.approx((12, 7), abs=0.8)
    assert steps(win) == n + 1
    key(win, Qt.Key_Right)
    key(win, Qt.Key_Up, Qt.ShiftModifier)
    assert np.subtract([(v.x, v.y) for v in saved(win)[0].views], after) == pytest.approx(
        np.array([[1, 10], [1, 10]]), abs=1e-6)
    click(win, at[:1] + (at[1] + 10,), Qt.ShiftModifier)  # off again
    key(win, Qt.Key_Escape)
    assert win._picked == []
    drag(win, (5, 5), (590, 415))  # a box round everything
    assert set(win._picked) >= {("view", 0), ("view", 1)}


def test_lock_group_align_and_the_remove_button(win):
    arrange.add_shape(win._cur_sheet(), {"t": "rect", "pts": [[20, 60], [40, 70]], **shapes.STYLE})
    win._cv_commit()
    win.pick([("view", 0), ("shape", 0)])
    assert win.group_picked(True)
    win.pick([("shape", 0)])
    assert set(win._picked) == {("view", 0), ("shape", 0)}
    win.lock_picked(True)
    assert win.move_picked(5, 5) == 0 and "locked" in win.warnings.text()
    assert win.delete_picked() == 0
    win.lock_picked(False)
    assert win.align_picked("left") >= 1
    b = [arrange.box_of(win._cv_now(), r) for r in win._picked]
    assert b[0][0] == pytest.approx(b[1][0], abs=0.01)
    assert win.group_picked(False)
    win.pick([("view", 0), ("view", 1)])
    win.remove_view()
    assert saved(win)[0].views == [] and len(shapes.of(saved(win)[0])) == 1


def test_a_view_goes_to_another_sheet(win):
    win.pick([("view", 0)])
    assert win.move_to_sheet(1) == 1
    a, b = saved(win)
    assert [v.kind for v in a.views] == ["note"] and [v.kind for v in b.views] == ["elevation", "plan"]
    assert win.sheet_list.currentRow() == 1


def test_guides_hold_things_and_go_when_dragged_off(win):
    win.start_tool("guide-x")
    click(win, (300, 100))
    assert arrange.guides(saved(win)[0])[0][1] == pytest.approx(300, abs=0.5)
    g = arrange.guides(saved(win)[0])[0][1]
    win.pick([])
    win.start_tool("line")
    click(win, (g + 0.8, 60))
    click(win, (g + 0.8, 100))
    key(win, Qt.Key_Escape)
    assert [p[0] for p in shapes.of(saved(win)[0])[0]["pts"]] == pytest.approx([g, g])
    drag(win, (g, 250), (340, 250))
    assert arrange.guides(saved(win)[0])[0][1] == pytest.approx(340, abs=0.8)
    g = arrange.guides(saved(win)[0])[0][1]
    win._zoom = 1.0
    drag(win, (g, 250), (-4, 250))
    assert arrange.guides(saved(win)[0]) == []


# =========================================================================== drawing on the paper
def test_every_drawing_tool(win, monkeypatch):
    monkeypatch.setattr(win, "_ask_words", lambda *a: "Hello\nthere")
    win._style.update(weight=0.5, rgb=[200, 0, 0], dash="dashed")
    for name, pts in (("line", [(30, 60), (60, 60)]), ("rect", [(70, 60), (90, 75)]), ("circle", [(110, 70), (118, 70)]),
                      ("arrow", [(130, 60), (150, 75)]), ("text", [(160, 60), (190, 80)]), ("textbox", [(230, 80)])):
        assert win.start_tool(name)
        for p in pts:
            hover(win, p)
            click(win, p)
        key(win, Qt.Key_Escape)
    win.start_tool("polyline")
    for p in ((30, 90), (60, 90), (60, 110)):
        click(win, p)
    click(win, (30, 90))  # back to the first: closed
    key(win, Qt.Key_Escape)
    got = shapes.of(saved(win)[0])
    assert [s["t"] for s in got] == ["line", "rect", "circle", "line", "text", "text", "line"]
    assert got[3]["arrow"] == "end" and got[4]["to"] and not got[5]["to"] and got[6]["closed"]
    assert all(s["weight"] == 0.5 and s["rgb"] == [200, 0, 0] and s["dash"] == "dashed" for s in got)
    assert len([1 for w, _d in win._cv_now().drawn if w[0] == "shape"]) == 7


def test_look_order_words_and_shift_keeps_straight(win, monkeypatch):
    win.start_tool("line")
    click(win, (30, 60))
    click(win, (80, 62), Qt.ShiftModifier)
    key(win, Qt.Key_Escape)
    a, b = shapes.of(saved(win)[0])[0]["pts"]
    assert a[1] == pytest.approx(b[1], abs=0.01)
    arrange.add_shape(win._cur_sheet(), {"t": "text", "at": [30, 90], "text": "x", **shapes.STYLE})
    win._cv_commit()

    def accept(d):
        d.weight.setCurrentIndex(d.weight.findData(1.0))
        d.filled.setChecked(True)
        if d.box is not None:
            d.box.setChecked(False)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(sheet_more_dialogs.LookDialog, "exec", accept)
    assert win.edit_look([("shape", 1)])
    s = shapes.of(saved(win)[0])[1]
    assert s["weight"] == 1.0 and s["fill"] and s["box"] is False
    assert win.order_shapes([("shape", 1)], False)
    assert [s["t"] for s in shapes.of(saved(win)[0])] == ["text", "line"] and win._picked == [("shape", 0)]
    monkeypatch.setattr(win, "_ask_words", lambda _t, now: now + "y")
    assert win.edit_thing(("shape", 0)) and shapes.of(saved(win)[0])[0]["text"] == "xy"
    assert win.edit_style() and win._style["weight"] == 1.0


def test_only_what_changed_is_drawn_again(win, monkeypatch):
    win._cv_now()
    calls = []
    real = kinds.build_view
    monkeypatch.setattr(layout, "_build", lambda *a: calls.append(1) or real(*a[:2]))
    win.start_tool("line")
    click(win, (30, 60))
    click(win, (80, 60))
    assert not calls and win._sd.drawn


# =========================================================================== zoom, menus, small windows
def test_the_wheel_zooms_about_the_mouse_and_clicks_still_hit(win):
    at = put(win, 12, 8, 0)
    pos = win._cv_pixel(*at)
    for d in (120, 120, 120):
        e = QtGui.QWheelEvent(pos, win.preview.mapToGlobal(pos), QtCore.QPoint(), QtCore.QPoint(0, d), Qt.NoButton,
                              Qt.NoModifier, Qt.NoScrollPhase, False)
        QtWidgets.QApplication.sendEvent(win.preview, e)
    assert win._zoom == pytest.approx(1.25 ** 3)
    q = win._cv_pixel(*at)
    assert (q.x(), q.y()) == pytest.approx((pos.x(), pos.y()), abs=0.5)
    assert win.paper_point(q) == pytest.approx(at, abs=0.1)
    win.start_tool("line")
    click(win, at)
    assert win._tool["hits"][0]["at"] == pytest.approx(at, abs=0.05)  # on the line end
    win.stop_tool()
    win.zoom_sheet(1e-6)
    assert win._zoom == 1.0


def test_the_menus_are_filled_for_each_thing(win):
    more = texts_of(win.more_menu)
    assert more[:8] == ["Sheet", "Dimension", "Marks on a plan", "Detail", "Draw on the paper", "Arrange",
                        "Guides and grid", "Hatches by material, tag or group…"]
    assert "Title block… (company, logo, client)" in more
    for sub in win._mn_subs.values():
        sub.aboutToShow.emit()
        assert sub.actions()
    arrange.add_shape(win._cur_sheet(), {"t": "line", "pts": [[30, 60], [60, 60]], **shapes.STYLE})
    arrange.set_guides(win._cur_sheet(), [["x", 20.0]])
    win._cv_commit()
    _with_a_dim(win)
    for refs, want in (([("view", 0)], ["Options…", "Marks on a plan", "Turn", "Arrange", "Move to sheet", "Delete"]),
                       ([("view", 1)], ["Options…", "Arrange", "Delete"]),
                       ([("shape", 0)], ["Look…", "To the front", "Arrange", "Delete"]),
                       ([("dim", 0, 0)], ["Change the words…", "Measure", "Delete"]),
                       ([("guide", 0)], ["Place…", "Delete"]),
                       ([("view", 0), ("shape", 0)], ["Arrange", "Delete"])):
        m = QtWidgets.QMenu()
        win.fill_thing_menu(m, refs)
        assert set(want) <= set(texts_of(m)), refs
    m = QtWidgets.QMenu()
    win.fill_paper_menu(m)
    assert texts_of(m) == ["Dimension", "Draw on the paper", "Detail", "Guides and grid"]


def test_the_right_click_opens_a_menu_of_what_is_there(win, monkeypatch):
    got = []
    monkeypatch.setattr(QtWidgets.QMenu, "popup", lambda self, *_a: got.append(texts_of(self)))
    for at in (put(win, 5, 5, 0), (560, 100)):
        p = win._cv_pixel(*at).toPoint()
        QtWidgets.QApplication.sendEvent(win.preview, QtGui.QContextMenuEvent(
            QtGui.QContextMenuEvent.Mouse, p, win.preview.mapToGlobal(p)))
    win.sheet_list.customContextMenuRequested.emit(QtCore.QPoint(5, 5))
    win.view_list.customContextMenuRequested.emit(QtCore.QPoint(5, 5))
    assert got[0][0] == "Options…" and got[1][0] == "Dimension" and got[2][0] == "Duplicate" and got[3][0] == "Options…"


def test_hatches_window_and_a_hatch_file(win, tmp_path, monkeypatch):
    f = tmp_path / "x.pat"
    f.write_text(PAT)
    monkeypatch.setattr(sheet_more_dialogs.PatternDialog, "exec",
                        lambda d: (d.which.setCurrentIndex(1), d.size_box.setValue(1.5), QtWidgets.QDialog.Accepted)[-1])
    win.prj.add_layer("Piers")
    win.reload_if_changed()
    d = sheet_more_dialogs.HatchRulesDialog(hatchrules.of_project(win._sheets), hatchrules.targets(win.prj), win)
    d.add({"by": "tag", "of": "Piers", "name": "Piers", "hatch": "brick"})
    d.add({"by": "tag", "of": "Gone", "name": "Gone", "hatch": "earth"})
    d.table.setCurrentCell(0, 0)
    assert d.read(str(f))
    hs = d.value()
    assert hs.rules[0]["hatch"] == "pat:BRK" and hs.rules[1]["of"] == "Gone"
    d.resize_pattern()
    d.shift(1)
    assert [r["of"] for r in d.value().rules] == ["Gone", "Piers"]
    n = steps(win)
    assert win.set_hatches(d.value()) and steps(win) == n + 1
    for s in saved(win):
        assert s.extra["hatches"]["patterns"]["BRK"]["size"] == 1.5
    assert win.duplicate_sheet().extra["hatches"]
    win.add_sheet()
    assert saved(win)[-1].extra["hatches"]["rules"]
    f.write_bytes(b"\x00\x01")
    assert not d.read(str(f)) and "not" in d.say.text()
    d.remove()
    d.table.setCurrentCell(0, 0)
    d.remove()
    assert d.value().rules == []


def test_a_pattern_chosen_in_the_options_of_a_view(win, tmp_path, monkeypatch):
    f = tmp_path / "x.pat"
    f.write_text(PAT)
    monkeypatch.setattr(sheet_more_dialogs.PatternDialog, "exec", lambda d: QtWidgets.QDialog.Accepted)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(f), "")))

    def choose(d):
        next(b for b in d.findChildren(QtWidgets.QPushButton) if b.text() == "Read a hatch file…").click()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(sheet_dialogs.ViewOptions, "exec", choose)
    win.pick([("view", 0)])
    assert win.edit_view_options()
    assert saved(win)[0].views[0].options["hatch"] == "pat:ANSI31"
    assert "ANSI31" in saved(win)[1].extra["hatches"]["patterns"]
    d = sheet_dialogs.ViewOptions(win.win, saved(win)[0].views[0])
    assert d.new_patterns == {}
    s = saved(win)[0].views[0]
    d.apply(s)
    assert s.options["hatch"] == "pat:ANSI31"


def test_the_small_windows_give_back_what_they_show(win):
    d = sheet_more_dialogs.CoordinateGridDialog({"step": 5, "look": "crosses"}, "x")
    assert d.value() == {"step": 5.0, "look": "crosses"}
    d.on.setChecked(False)
    assert d.value() is None
    d = sheet_more_dialogs.PaperGridDialog(0.0, False)
    assert d.value() == (10.0, True)
    d.on.setChecked(False)
    assert d.value()[0] == 0.0
    det = ViewSpec("detail", 20, options={"shape": "circle", "r": 1.5, "of": "v1"})
    d = sheet_dialogs.ViewOptions(win.win, det)
    d.apply(det)
    assert det.options == {"shape": "circle", "r": 1.5, "of": "v1"}


def test_undo_behind_a_tool_and_a_hidden_window(win):
    win.start_tool("dim-line")
    click(win, put(win, 0, 0, 0))
    win.prj.undo()
    win.reload_if_changed()
    assert win._tool is None
    win.hide()
    if not win._sheets:
        win.add_sheet()
    assert win._cv_now() is not None


@pytest.mark.parametrize("make", [design_l_shape, design_courtyard, design_gable, design])
def test_points_stay_on_every_kind_of_building(make):
    prj = make()
    for spec in (ViewSpec("plan", 100), ViewSpec("elevation", 100, options={"side": "S"}), ViewSpec("site", 200)):
        _res, ctx = kinds.run_view(prj, spec)
        _v, W = anchors.snap_points(ctx)
        assert len(W)
        kept = [anchors.make(prj, ctx.scene, w) for w in W[:60]]
        for w, a in zip(W, kept):
            assert np.linalg.norm(anchors.where(prj, a)[0] - w) < 0.011


def test_in_the_real_window(qapp):
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    try:
        w.synchronous = True
        w.project.add_building(box(0, 0, 12, 8), 6.0)
        s = w._moresheets_window()
        s.resize(1400, 900)
        qapp.processEvents()
        n = len(s._sheets)
        s.duplicate_sheet()
        assert len(store.sheets_of(w.project)) == n + 1
        s._mn_undo("undo")
        assert len(s._sheets) == n
        s.start_tool("line")
        click(s, (30, 60))
        click(s, (80, 60))
        assert len(shapes.of(store.sheets_of(w.project)[0])) == 1
        w.undo()
        s.reload_if_changed()
        assert not shapes.of(s._sheets[0]) and not s._cv_now().drawn
        s.close()
    finally:
        w._may_close = lambda *a: True
        w.close()
