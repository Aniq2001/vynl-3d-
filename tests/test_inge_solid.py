"""The Solid Tools as IngeTrazo's (ui/inge_solid.py)."""
import numpy as np
import pytest
from shapely.geometry import box


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def _three(win):
    prj = win.project
    a = prj.add_building(box(0, 0, 2, 2), 2.0, base_z=0.0)
    b = prj.add_building(box(1, 0, 3, 2), 2.0, base_z=0.0)
    c = prj.add_building(box(2, 0, 4, 2), 2.0, base_z=0.0)
    win._after_model_change()
    return a, b, c


def _open_box(win):
    from postterra_sketchmapper.loaders import MeshPart

    v = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], float) + (10, 10, 0)
    f = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
                  [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]], np.int64)
    m = win.project._add_geo_model("Open box", [MeshPart(vertices=v, faces=f[2:], name="c")], "test")
    win._after_model_change()
    return m


def test_union_runs_at_once_on_every_selected_solid_then_select(win):
    a, b, c = _three(win)
    win.set_mode("lasso")
    win._set_selection({a.id, b.id, c.id}, set())
    win.run_solid_op("union")
    prj = win.project
    assert len(prj.buildings) == 1 and win.click_mode == "select"
    assert len(prj._undo) == 1 or "Union done" in win.statusBar().currentMessage()


def test_subtract_with_a_selection_asks_for_the_clicks(win):
    a, b, _c = _three(win)
    win._set_selection({a.id, b.id}, set())
    win.run_solid_op("subtract")
    assert win.click_mode == "solid_subtract" and win._selection() == ([], [])
    assert win.statusBar().currentMessage() == "Click the solid that cuts, then the one it cuts"
    assert win._last_hint == "Click the solid that cuts (1)."


def test_union_clicks_keep_adding_to_the_result(win):
    a, b, c = _three(win)
    win._set_selection(set(), set())
    win.run_solid_op("union")
    assert win.click_mode == "solid_union" and win._last_hint == "Click a solid group or component (1)."
    assert win.solid_pick(("b", a.id)) and win._selection()[0] == [a.id]
    assert "(2)" in win._last_hint
    assert not win.solid_pick(("b", a.id))  # the picked one again: nothing
    assert win.solid_pick(("b", b.id)) and len(win.project.buildings) == 2
    first = win._ig_sol["first"]
    assert first is not None and win.click_mode == "solid_union"
    assert win.solid_pick(("b", c.id)) and len(win.project.buildings) == 1


def test_not_a_solid_and_a_refusal_in_ingetrazos_words(win):
    a, _b, _c = _three(win)
    far = win.project.add_building(box(20, 0, 22, 2), 2.0, base_z=0.0)
    m = _open_box(win)
    win.run_solid_op("intersect")
    assert not win.solid_pick(("m", m.id))
    assert win.statusBar().currentMessage().startswith("That is not a solid")
    assert win.solid_pick(("b", a.id))
    assert not win.solid_pick(("b", far.id))
    assert win.statusBar().currentMessage() == "The two solids do not overlap"
    assert win._selection() == ([], []) and win._ig_sol.get("first") is None
    assert win._last_hint == "Click a solid group or component (1)."


def test_esc_drops_the_first_pick_and_the_pointer_shows_the_pick(win):
    from postterra_sketchmapper.ui import inge_solid

    a, b, _c = _three(win)
    win.run_solid_op("split")
    win._ig_sol_item_at = lambda x, y: ("b", b.id)
    win._ext_tools_move(10, 10)
    assert win._ig_sol_badge == "1"
    assert win._tool_cursor().pixmap().cacheKey() == inge_solid.solid_cursor("1").pixmap().cacheKey()
    win.solid_pick(("b", a.id))
    win._ext_tools_move(10, 10)
    assert win._ig_sol_badge == "2"
    win._ig_sol_item_at = lambda x, y: ("b", a.id)  # the one already picked
    win._ext_tools_move(10, 10)
    assert win._ig_sol_badge == "no"
    win.escape_pressed()
    assert win._ig_sol.get("first") is None and win._selection() == ([], [])
    assert win.click_mode == "solid_split"


def test_outer_shell_has_clicks_too(win):
    a, b, _c = _three(win)
    win._set_selection(set(), set())
    win.run_solid_op("shell")
    assert win.click_mode == "solid_shell"
    assert win.solid_pick(("b", a.id)) and win.solid_pick(("b", b.id))
    assert len(win.project.buildings) == 2 and win._ig_sol["first"] is not None


def test_real_clicks_pick_the_solids_under_the_mouse(win):
    from test_erase_edges import aim, px

    a, b, _c = _three(win)
    aim(win, (2, -12, 6), (2, 1, 1))
    win.run_solid_op("subtract")
    assert not win._solid_click(5, 5)  # empty sky: nothing, silently
    assert win._solid_click(*px(win, (2.5, 0, 1)))  # b (in front of c there), the cutter
    assert win._ig_sol["first"] in (("b", b.id), ("b", _c.id))
    assert win._solid_click(*px(win, (0.5, 0, 1)))  # a: what it cuts
    assert len(win.project.buildings) == 2 and win.click_mode == "solid_subtract"


def test_split_with_plane_makes_a_level_cut_plane_then_enter_splits(win, qapp):
    from postterra_sketchmapper import solid_ops as so
    from postterra_sketchmapper.ui import inge_solid

    prj = win.project
    a = prj.add_building(box(0, 0, 4, 2), 3.0, base_z=0.0)
    win._after_model_change()
    win._set_selection({a.id}, set())
    win._tool_chosen("splitplane")
    qapp.processEvents()
    assert win.click_mode == "movebld" and win.statusBar().currentMessage() == inge_solid.PLACE
    plane = [m for m in prj.models if m.source == "cutplane"]
    assert len(plane) == 1 and win._selection() == ([], [plane[0].id])
    V = so.mesh_of_model(plane[0])[0]
    assert V[:, 2] == pytest.approx(1.5) and V[:, 0].min() == pytest.approx(-0.4)
    assert any(abs(act.GetProperty().GetOpacity() - 0.35) < 1e-6 for act in win.model_actors)
    menu = __import__("PySide6.QtWidgets", fromlist=["QMenu"]).QMenu()
    win._ext_context_items(menu)
    assert "Split with This Plane" in [x.text() for x in menu.actions()]
    steps = len(prj._undo)
    assert win._ext_finish()
    assert not any(m.source == "cutplane" for m in prj.models) and len(prj._undo) == steps + 1
    assert len(prj.buildings) + len(prj.models) == 2 and win.click_mode == "select"
    win.undo()
    assert len(prj.buildings) == 1 and [m.source for m in prj.models] == ["cutplane"]


def test_a_flat_face_of_ones_own_splits_what_it_crosses_and_nothing_selected_says_so(win, qapp):
    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.ui import inge_solid

    prj = win.project
    a = prj.add_building(box(0, 0, 4, 2), 3.0, base_z=0.0)
    far = prj.add_building(box(10, 0, 12, 2), 3.0, base_z=0.0)
    quad = np.array([[1, -1, -1], [1, 3, -1], [1, 3, 4], [1, -1, 4]], float)
    m = prj._add_geo_model("Wall face", [MeshPart(vertices=quad, faces=np.array([[0, 1, 2], [0, 2, 3]]))], "test")
    win._after_model_change()
    win._set_selection(set(), set())
    assert not win.split_plane_tool()
    assert win.statusBar().currentMessage() == inge_solid.SELECT_FIRST and win.click_mode == "select"
    win._set_selection(set(), {m.id})
    assert win.split_plane_tool()
    assert prj.model(m.id) is None and prj.building(far.id) is not None
    assert sorted(round(b.polygon.area, 6) for b in prj.buildings if b.id != far.id) == [2.0, 6.0]
