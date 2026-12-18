"""Tools that act as IngeTrazo's: Ctrl guide circles, Ctrl rectangles from the centre, double-clicks on dimensions,
text and section planes (ui/inge_tools.py)."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from test_click_drags import no_snap, win  # noqa: F401
from test_erase_edges import aim, px

from postterra_sketchmapper import lines3d
from postterra_sketchmapper.ui import inge_tools


@pytest.fixture
def ground(win):
    win.new_h.setValue(6.0)  # blocks at once, to tell a building from a guide
    aim(win, (18, -24, 16), (5, 4, 0))
    no_snap(win)
    return win


def _rings(win):
    return [m for m in lines3d.line_models(win.project) if m.name == inge_tools.GUIDE_NAME]


def test_ctrl_makes_a_guide_circle_not_a_building_and_delete_guides_takes_it(ground):
    win = ground
    win.set_mode("circle")
    n = len(win.project.buildings)
    assert win._ctrl_tapped() and win._ig_guide
    win._circle_xy((4, 4))
    assert win._circle_radius(3.0)
    assert len(win.project.buildings) == n and len(_rings(win)) == 1
    lo, hi = _rings(win)[0].bounds()
    assert hi[0] - lo[0] == pytest.approx(6.0, abs=0.05) and hi[2] - lo[2] < 1e-6
    assert win._ctrl_tapped() is True and not win._ig_guide  # tapped again: faces again
    win._circle_xy((20, 4))
    win._circle_radius(2.0)
    assert len(win.project.buildings) == n + 1 and len(_rings(win)) == 1
    win.project.undo()
    win.project.undo()
    assert _rings(win) == []
    win.project.redo()
    win._after_model_change(select=[])
    assert len(_rings(win)) == 1
    assert win.delete_guides() >= 1 and _rings(win) == []


def test_the_guide_choice_ends_with_the_tool(ground):
    win = ground
    win.set_mode("circle")
    win._ctrl_tapped()
    win.set_mode("select")
    win.set_mode("circle")
    assert not win._ig_guide


def test_ctrl_switches_the_rectangle_to_from_the_centre_before_or_after_the_first_click(ground):
    win = ground
    win.set_mode("rect")
    win._ctrl_tapped()
    win._rect_xy((10, 10))
    assert win._rect_from_centre
    win._rect_xy((12, 11))
    b = win.project.buildings[-1]
    assert b.polygon.bounds == pytest.approx((8, 9, 12, 11))
    win._rect_xy((0, 0))  # from the centre still: the tool keeps it
    assert win._rect_from_centre
    win._ctrl_tapped()  # after the first click: back to a corner
    assert not win._rect_from_centre
    win._rect_xy((3, 2))
    assert win.project.buildings[-1].polygon.bounds == pytest.approx((0, 0, 3, 2))


def test_a_double_click_on_a_dimension_edits_its_text(ground, monkeypatch):
    win = ground
    i = win.project.add_dimension((0, 0, 0), (10, 0, 0), (0, -2, 0))
    win.render_dimensions()
    win.set_mode("select")
    asked = []

    def ask(*a, **k):
        asked.append(k.get("text"))
        return "Wall <>", True

    monkeypatch.setattr(inge_tools.QtWidgets.QInputDialog, "getText", ask)
    hit = None
    for t in np.linspace(0.1, 0.9, 17):  # find where its label is drawn
        for off in (-2.0, -2.3, -1.7):
            x, y = px(win, (10 * t, off, 0))
            if win.label_at(x, y) == ("dimension", i):
                hit = (x, y)
                break
        if hit:
            break
    assert hit is not None
    win.select_label_at(*hit)
    assert asked == []  # one click picks it
    win.select_label_at(*hit)
    assert asked == ["<>"] and win.project.dimensions[i]["text"] == "Wall <>"
    win.project.undo()
    assert not win.project.dimensions[i].get("text")


def test_a_double_click_on_a_section_plane_switches_its_cut(ground):
    win = ground
    win.project.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    win._after_model_change(select=[])
    win.add_section_plane((5, 4, 3), (1, 0, 0))
    sp = win.project.section_planes[-1]
    sid = int(sp["id"])
    x, y = px(win, (5, 4, 3))
    assert win.section_plane_at(x, y) == sid
    win.set_mode("select")
    on = sp.get("active", True)
    win.select_label_at(x, y)
    assert win.project.section_planes[-1].get("active", True) == on
    assert win.select_label_at(x, y)
    assert win.project.section_planes[-1].get("active", True) == (not on)
    win._ig_click = None
    win.set_section_plane_visible(sid, False)
    assert win.section_plane_at(x, y) is None


def test_alt_moves_a_wall_glued_window_off_its_wall(win, monkeypatch):
    from shapely.geometry import box

    from postterra_sketchmapper import solid
    from postterra_sketchmapper.loaders import MeshPart
    from test_shape_tools import S, drag_move, look

    prj = win.project
    prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    v, f, _ = solid.Solid.from_prism(box(20, 20, 21, 20.1), 0, 1).triangles()
    m = prj._add_geo_model("W", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="w")], "x")
    prj.make_component([], [m.id], "Win", glue="vertical")
    a, axis = prj.glue_matrix("Win", (1, 0, 1), S)
    g = prj.place_component("Win", a, glue_axis=axis)
    prj.move_items([], prj.group_items(g.id)[1], 0, -.1, 0)
    prj.group(g.id).matrix[1, 3] = 0.0
    win._after_model_change()
    look(win)
    win.select_group(g.id)

    def spot():
        return np.array(prj.model(prj.group(g.id).models[0]).bounds()[0])

    at = spot()
    monkeypatch.setattr(win, "_alt_held", lambda: True)
    drag_move(win, at + (.5, 0, .5), at + (2.5, -1.5, .5))
    assert abs(spot()[1] - at[1]) > .05, "with Alt it leaves the wall"
    monkeypatch.setattr(win, "_alt_held", lambda: False)
    win.set_mode("select")
    win.select_group(g.id)
    at = spot()
    drag_move(win, at + (.5, 0, .5), at + (2.5, -1.5, .5))
    assert abs(spot()[1] - at[1]) < 1e-9, "without Alt it stays on the wall"


def test_follow_me_with_the_path_selected_first(qapp, tmp_path, monkeypatch):
    import test_followme_own as fo

    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from shapely.geometry import box

    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    try:
        w.new_h.setValue(6.0)
        w.synchronous = True
        w._create_building(box(0, 0, 10, 6))
        w._create_building(box(20, 0, 20.3, 0.2))
        path = lines3d.add_lines(w.project, [(np.array([(0, 20, 0), (0, 25, 0), (4, 25, 0)], float), False)])
        w._after_model_change(select=[])
        w._set_selection(set(), {path.id})
        w.set_mode("followme")
        f = fo._face(w, 1, (0, 0, 1))
        f["pos"] = np.array([20.01, 0.01, f["pos"][2]])
        monkeypatch.setattr(w, "_in_plan", lambda x, y: False)
        monkeypatch.setattr(w, "_face_under", lambda x, y: f)
        monkeypatch.setattr(w, "_model_hit", lambda x, y: f)
        before = len(w.project._undo)
        assert w._su_tools_click("followme", 1, 1)
        m = w.project.models[-1]
        lo, hi = m.bounds()
        assert m.source == "followme:own" and len(w.project._undo) == before + 1
        assert np.allclose(lo, [0, 20, 0], atol=1e-6) and np.allclose(hi, [4, 25, 0.2], atol=1e-6)
        assert w._own_state() is None  # the tool's own profile is back for the next click
        bent = lines3d.add_lines(w.project, [(np.array([(30, 0, 0), (31, 0, 0)], float), False)])
        w._set_selection(set(), {path.id, bent.id})  # two lines that don't meet: not one path
        assert not w._su_tools_click("followme", 1, 1)
    finally:
        w._may_close = lambda: True
        w.close()


def test_push_pull_says_when_several_faces_go_together(ground):
    win = ground
    said = []
    win._hint = lambda text, *a, **k: said.append(text)
    win._fs_faces = {(1, 0), (1, 2)}
    win.set_mode("pushpull")
    assert any("2 faces selected" in t for t in said)


def test_tool_buttons_show_short_tips_name_and_key_only(win):
    from PySide6 import QtCore, QtGui, QtWidgets

    act = win.tool_actions["roof"]
    assert " · " in act.toolTip()  # the long text stays with the action (the status line and menus use it)
    assert inge_tools.short_tip(act) == "Roof (Shift+R)"
    assert inge_tools.short_tip(win.tool_actions["paint"]) == "Paint (B)"
    btn = QtWidgets.QToolButton(win)
    btn.setDefaultAction(act)
    ev = QtGui.QHelpEvent(QtCore.QEvent.ToolTip, QtCore.QPoint(2, 2), btn.mapToGlobal(QtCore.QPoint(2, 2)))
    assert win._ig_tips.eventFilter(btn, ev) is True
    plain = QtWidgets.QToolButton(win)  # a button without a tool: left alone
    assert win._ig_tips.eventFilter(plain, ev) is False
