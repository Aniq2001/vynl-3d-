"""3D Line, Give It Thickness, Ring and the commands on lines and models in the window (ui/more_drawing.py)."""
import numpy as np
import pytest
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import face_make, lines3d, loft
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.ui import more_drawing as md


@pytest.fixture(scope="module")
def made(qapp, tmp_path_factory):
    import os

    os.environ["POSTTERRA_HOME"] = str(tmp_path_factory.mktemp("home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1200, 800)
    w.snap.setCurrentIndex(w.snap.findData(0.0))
    yield w
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def win(made):
    from postterra_sketchmapper.project import Project

    w = made
    w.set_mode("select")
    w._md_state = None
    prj = Project()
    prj.new_scene()
    w.project = prj
    w.hidden_ids, w.hidden_models = set(), set()
    w._after_model_change()
    w.selected_models = set()
    look(w)
    return w


def look(w, eye=(18, -22, 16), at=(3, 3, 1)):
    ren = w.plotter.renderer
    if w.plotter.interactor.width() != 1000:  # offscreen the view is never laid out
        w.plotter.interactor.resize(1000, 700)
    ren.GetRenderWindow().SetSize(1000, 700)
    cam = ren.GetActiveCamera()
    cam.SetParallelProjection(False)
    cam.SetPosition(*eye)
    cam.SetFocalPoint(*at)
    cam.SetViewUp(0, 0, 1)
    ren.ResetCameraClippingRange(-100, 100, -100, 100, -100, 100)


def px(w, p):
    xy, front = w._pp_make_projector(w.plotter.renderer)(np.array([p], float))
    assert front[0]
    return float(xy[0, 0]), float(xy[0, 1])


def click(w, p, off=(0, 0)):
    x, y = px(w, p)
    w._su_draw_move(x + off[0], y + off[1])
    assert w.click_at(x + off[0], y + off[1], keys=False)


def move(w, p, off=(0, 0)):
    x, y = px(w, p)
    w._last_mouse = (x + off[0], y + off[1])
    w._su_draw_move(*w._last_mouse)


def said(w):
    return w.statusBar().currentMessage()


def select(w, mids=(), bids=()):
    w._set_selection(set(bids), set(mids))


def runs(prj, k=-1):
    return lines3d.runs_of(lines3d.line_models(prj)[k])


# ------------------------------------------------------------------------------------------------ 3D Line
def test_points_typed_make_a_line_in_one_step(win):
    prj = win.project
    steps = len(prj._undo)
    assert win.run_command("line3d 1,2,3") and win.click_mode == "line3d"
    win._cmd_submit("@1,0,2")
    win._cmd_submit("[5,5,5]")
    win._cmd_submit("<0,0,-1>")
    win._cmd_submit("@2<90")
    win._cmd_submit("1,1,1")
    win._cmd_submit("u")
    assert prj.models == [] and win._tool_busy()
    assert win.finish_drawing() if hasattr(win, "finish_drawing") else win._ext_finish()
    (P, closed), = runs(prj)
    assert not closed and np.allclose(P, [(1, 2, 3), (2, 2, 5), (5, 5, 5), (5, 5, 4), (5, 7, 4)])
    assert len(prj._undo) == steps + 1 and win.selected_models == {prj.models[0].id}
    assert "3D line made" in said(win) and win.click_mode == "line3d"
    win.undo()
    assert prj.models == [] and win._md_drawn == {}


def test_bad_typing_is_said_and_changes_nothing(win):
    win.run_command("line3d")
    for text, word in (("5", "first point"), ("@1,0", "previous point"), ("<1,2>", "three numbers"), ("x,y", "Type")):
        win._cmd_submit(text)
        assert word in said(win), text
    win._cmd_submit("0,0,0")
    for text, word in (("5", "which way"), ("0,0,0", "same place"), ("c", "three points"), ("1e12,0,0", "")):
        win._cmd_submit(text)
        assert word in said(win), text
        assert len(win._md_state["pts"]) == 1
    win._ext_finish()
    assert win.project.models == [] and win._md_state is None


def test_clicks_catch_corners_and_go_up_the_blue_axis(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    win._after_model_change()
    look(win)
    win._tool_chosen("line3d")
    click(win, (6, 0, 3), (2, -2))  # the near top corner
    assert np.allclose(win._md_state["pts"][0], (6, 0, 3), atol=1e-6)
    move(win, (6, 0, 5), (3, 0))  # nearly straight up: on the blue axis
    assert np.allclose(win._md_state["way"], (0, 0, 1))
    win._cmd_submit("2.5")
    assert np.allclose(win._md_state["pts"][1], (6, 0, 5.5))
    click(win, (3, 0, 3), (1, 1))  # the middle of the top edge
    assert np.allclose(win._md_state["pts"][2], (3, 0, 3), atol=1e-6)
    click(win, (3, 0, 1.2))  # on the wall
    assert np.allclose(win._md_state["pts"][3], (3, 0, 1.2), atol=1e-3)
    assert "preview" in win.plotter.actors
    win._ext_finish()
    assert len(runs(prj)[0][0]) == 4 and prj.building(b.id) is b


def test_arrow_keys_hold_one_piece(win):
    win.run_command("line3d 1,1,1")
    look(win)
    move(win, (4, 4, 1))
    assert win.arrow_lock(Qt.Key_Right)
    assert np.allclose(np.abs(win._md_state["way"]), (1, 0, 0), atol=1e-6)
    click(win, (4, 4, 1))
    p = win._md_state["pts"][1]
    assert p[1] == pytest.approx(1) and p[2] == pytest.approx(1) and win._md_state["lock"] is None
    win.arrow_lock(Qt.Key_Up)
    move(win, (4, 4, 4))
    win._cmd_submit("2")
    assert np.allclose(win._md_state["pts"][2] - p, (0, 0, 2), atol=1e-6)
    win.arrow_lock(Qt.Key_Left)
    assert win._md_state["lock"] == "y"
    win.arrow_lock(Qt.Key_Left)
    assert win._md_state["lock"] is None


def test_a_loop_closed_on_its_start_is_a_face(win):
    prj = win.project
    win.run_command("line3d 0,0,2")
    for t in ("4,0,2", "4,3,2", "0,3,2"):
        win._cmd_submit(t)
    look(win)
    click(win, (0, 0, 2), (3, 1))
    (m,) = prj.models
    assert face_make.face_of(m)[1].area == pytest.approx(12) and "Face made" in said(win)
    assert win.click_mode == "line3d" and win._md_state is None
    win.run_command("line3d 1,1,2")
    for t in ("2,1,2", "2,2,2", "1,2,2", "c"):
        win._cmd_submit(t)
    assert sorted(round(face_make.face_of(m)[1].area, 6) for m in prj.models) == [1, 11]
    undo, redo = len(prj._undo), len(prj._redo)
    win.run_command("line3d 1,1,2")
    for t in ("2,1,2", "2,2,2", "1,2,2", "close"):
        win._cmd_submit(t)
    assert "there already" in said(win) and (len(prj._undo), len(prj._redo)) == (undo, redo) and len(prj.models) == 2


def test_esc_another_tool_and_undo_while_drawing(win):
    prj = win.project
    for t in ("line3d 0,0,0", "1,0,0", "1,1,1"):
        win.run_command(t) if "line" in t else win._cmd_submit(t)
    win.undo()
    assert len(win._md_state["pts"]) == 2 and prj.models == []
    win.escape_pressed()
    assert len(prj.models) == 1 and win._md_state is None and win.click_mode == "line3d"
    win._cmd_submit("5,5,5")
    win.escape_pressed()
    assert len(prj.models) == 1 and win._md_state is None
    win.escape_pressed()
    assert win.click_mode == "select"
    win.run_command("line3d 3,3,3")
    win._cmd_submit("3,3,6")
    win.set_mode("movebld")
    assert len(prj.models) == 2 and win.click_mode == "movebld"
    win.run_command("line3d 3,3,3")
    win._cmd_submit("ring")  # a command's name is a command, also in the tool
    assert win.click_mode == "ring3d" and len(prj.models) == 2


# ------------------------------------------------------------------------------------------------ seeing and clicking
def test_lines_are_drawn_clicked_moved_hidden_and_erased(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 6, 4), 3.0)
    front = lines3d.add_lines(prj, [([[0, -1, 1], [6, -1, 1]], False)])
    behind = lines3d.add_lines(prj, [([[0, 9, 0.5], [6, 9, 0.5]], False)], color=(10, 20, 200))
    win._after_model_change()
    look(win)
    assert {o.model_id for o in win.model_objs} >= {front.id, behind.id}
    assert len(win.model_objs) == len(win.model_actors) == len(win._model_meta)
    assert np.allclose(win._md_drawn[behind.id][1].prop.color.int_rgb, (10, 20, 200))
    click(win, (2, -1, 1), (3, 2))
    assert win.selected_models == {front.id}
    click(win, (3, 0, 2.5))
    assert win._selected_building_ids() == [b.id] or set(win._selected_building_ids()) == {b.id}
    look(win, (3, -30, 1.5), (3, 0, 1.5))
    x, y = px(win, (3, 9, 0.5))  # behind the building now
    win.click_at(x, y, keys=False)
    assert win.selected_models == set()
    look(win)
    old = win._md_drawn[front.id][1]
    win.render_model()
    assert win._md_drawn[front.id][1] is old  # an unchanged line keeps its actor
    prj.checkpoint()
    prj.move_items([], [front.id], 0, 0, 2)
    win._after_model_change()
    x, y = px(win, (2, -1, 3))
    assert win._model_hit(x, y)["mid"] == front.id
    win.set_mode("pushpull")
    got = win._model_hit(x, y)
    assert got is None or got["mid"] != front.id  # in no other tool's way
    win.set_mode("select")
    win.hidden_models = {front.id}
    win.render_model()
    assert front.id not in {o.model_id for o in win.model_objs}
    win.hidden_models = set()
    win.render_model()
    ren = win.plotter.renderer
    assert ren.HasViewProp(win._md_drawn[front.id][1])
    actor = win._md_drawn[front.id][1]
    select(win, [front.id])
    win.delete_items(*win._selection())
    assert prj.model(front.id) is None and front.id not in win._md_drawn and not ren.HasViewProp(actor)


def test_corners_of_lines_are_caught_and_not_the_middles_helpers(win):
    prj = win.project
    lines3d.add_lines(prj, [([[0, 0, 1], [4, 0, 1], [4, 4, 5]], False)])
    win._after_model_change()
    s = win._pp_scene_snap()
    assert len(s.endpoints) == 3 and len(s.midpoints) == 2 and len(s.edges_a) == 2
    assert win._pp_scene_snap() is s
    assert len(win._snap_geometry()[0]) == 2
    look(win)
    win._tool_chosen("line3d")
    click(win, (4, 4, 5), (2, 2))
    assert np.allclose(win._md_state["pts"][0], (4, 4, 5))
    win._md_drop()


def test_dashed_and_coloured_tags_groups_sections_and_styles(win):
    prj = win.project
    prj.add_layer("Wires")
    m = lines3d.add_lines(prj, [([[0, 0, 1], [8, 0, 1]], False)], layer="Wires")
    n = lines3d.add_lines(prj, [([[0, 2, 1], [8, 2, 1]], False)])
    prj.add_building(box(0, 4, 4, 8), 3.0)
    g = prj.make_group([], [m.id], "G")
    next(x for x in prj.layers if x.name == "Wires").dash = "Dashed"
    look(win)
    for style in ("textured", "shaded", "hidden", "wireframe", "xray", "textured"):
        win.face_style = style
        win._after_model_change()
    assert win._md_drawn[m.id][1].GetMapper().GetInput().GetNumberOfCells() > 5
    assert win._md_drawn[n.id][1].GetMapper().GetInput().GetNumberOfCells() == 1
    win._tag_dashes_settled()
    win.select_group(g.id)
    win.open_selected_group()
    assert n.id not in {getattr(o, "model_id", None) for o in win.model_objs}
    assert win._md_drawn[n.id][1].prop.opacity < 0.5
    win.close_group()
    assert win._md_drawn[n.id][1].prop.opacity == 1.0


# ------------------------------------------------------------------------------------------------ commands
def line(prj, *rows):
    return lines3d.add_lines(prj, [(np.array(r, float), False) for r in rows]).id


def test_line_commands(win):
    prj = win.project
    run = win.run_command
    a, b = line(prj, [[0, 0, 0], [4, 0, 0]]), line(prj, [[6, 2, 0], [6, 5, 0]])
    win._after_model_change()
    select(win, [a, b])
    assert run("meetlines") and np.allclose(runs(prj, 0)[0][0][-1], (6, 0, 0)), said(win)
    run("roundlines 1")
    assert "1 corner" in said(win)
    got = prj.guide_points[:]
    run("arccentre")
    assert len(prj.guide_points) == len(got) + 1 and np.allclose(prj.guide_points[-1], (5, 1, 0), atol=1e-6)
    run("weldlines")
    assert len(win.selected_models) == 1
    n = len(lines3d.segments(runs(prj))[0])
    run("breakcurve")
    assert len(prj.models) == n == len(win.selected_models)
    select(win, [prj.models[0].id])
    run("dividecurve 3")
    assert len(win.selected_models) == 3
    for cmd, word in (("dividecurve x", "how many"), ("roundlines 0", ""), ("meetlines", "two")):
        before = len(prj._undo)
        run(cmd)
        assert word in said(win) and len(prj._undo) == before, cmd


def test_faces_thickness_and_edges(win):
    prj = win.project
    ids = [line(prj, [p, q]) for p, q in (((0, 0, 1), (5, 0, 1)), ((5, 0, 1), (5, 4, 1)), ((5, 4, 1), (0, 4, 1)),
                                          ((0, 4, 1), (0, 0, 1)))]
    win._after_model_change()
    select(win, ids)
    win.run_command("makeface")
    (m,) = prj.models
    assert win.selected_models == {m.id}
    look(win)
    win._tool_chosen("thickface")
    click(win, (2, 2, 1))
    move(win, (2, 2, 2))
    assert "preview" in win.plotter.actors
    win._cmd_submit("0.5")
    assert prj.model(m.id).bounds()[1][2] == pytest.approx(1.5) and win._md_state is None  # up, the way it was pulled
    click(win, (2, 2, 1.5))
    assert "closed solid already" in said(win)
    prj.undo()
    win._after_model_change()
    select(win, [m.id])
    win.run_command("thickness -0.25")
    lo, hi = prj.model(m.id).bounds()
    assert (lo[2], hi[2]) == pytest.approx((0.75, 1.0))
    win.run_command("edgelines")
    assert sum(len(lines3d.segments([r])[0]) for r in runs(prj)) == 12
    b = prj.add_building(box(10, 0, 13, 2), 3.0)
    win._after_model_change()
    select(win, (), [b.id])
    win.run_command("edgelines")
    assert len(lines3d.segments(runs(prj))[0]) == 12


def test_crossing_ring_and_loft(win, monkeypatch):
    prj = win.project
    b = prj.add_building(box(-1, -1, 1, 1), 3.0)
    win._after_model_change()
    look(win)
    win.run_command("ring 2,0.5")
    click(win, (0, 4, 0))
    ring = prj.models[-1]
    lo, hi = ring.bounds()
    assert hi[0] - lo[0] == pytest.approx(5, abs=0.02) and hi[2] == pytest.approx(1, abs=0.02)
    win._cmd_submit("2,3")
    assert "smaller" in said(win)
    click(win, (9, 9, 0))
    win._cmd_submit("1")
    win._cmd_submit("0.25")
    assert len(prj.models) == 2 and prj.models[-1].bounds()[1][2] == pytest.approx(0.5, abs=0.01)
    prj.move_items([], [ring.id], 0, -4, 0)
    win._after_model_change()
    select(win, [ring.id])
    win.run_command("crosslines")
    assert "do not cross" in said(win)
    prj.move_items([], [ring.id], 1.5, 0, 0)
    win._after_model_change()
    select(win, [ring.id])
    win.run_command("crosslines")
    assert lines3d.is_lines(prj.models[-1]) and prj.building(b.id) is b
    sq = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0]], float) + [20, 0, 0]
    ids = [lines3d.add_lines(prj, [(sq + [0, 0, 3 * k], True)]).id for k in range(3)]
    win._after_model_change()
    select(win, ids)
    asked = []
    monkeypatch.setattr(win, "_md_ask", lambda *a: asked.append(a) or {"steps": 4, "caps": True, "round": False,
                                                                       "keep": True})
    win.run_command("loft")
    assert asked and "closed solid" in said(win) and all(prj.model(i) is not None for i in ids)
    select(win, ids)
    win.run_command("loft 2 open")
    assert "open surface" in said(win) and prj.model(ids[0]) is None
    win.run_command("loft sideways")
    assert len(asked) == 1


def test_smooth_simplify_and_soft_edges(win, monkeypatch):
    import trimesh

    prj = win.project
    c = trimesh.creation.cylinder(1, 2, sections=12)
    m = prj._add_geo_model("C", [MeshPart(vertices=c.vertices, faces=c.faces, name="c")], "solid")
    other = prj._add_geo_model("D", [MeshPart(vertices=c.vertices + 5, faces=c.faces, name="c")], "solid")
    win.face_style = "hidden"
    win._after_model_change()

    def drawn(i):
        return next(e.n_cells for x, e in win._model_edges() if x.id == i)

    assert drawn(m.id) == drawn(other.id) == 36
    select(win, [m.id])
    win.run_command("softedges 40")
    assert prj.soft_models == {m.id: 40} and drawn(m.id) == 24 and drawn(other.id) == 36
    a = next(a for a, o in zip(win.model_actors, win.model_objs) if o.model_id == m.id)
    n = np.asarray(a.GetMapper().GetInput().GetPointData().GetNormals())
    assert len(np.unique(np.round(n, 3), axis=0)) == 14  # 12 round the wall, up and down
    win.run_command("softedges off")
    assert drawn(m.id) == 36
    win.run_command("smoothmodel 2,60")
    assert prj.model(m.id).triangles > 200 and "became" in said(win)
    win.run_command("simplifymodel 50%")
    assert "Simplified" in said(win)
    for bad in ("smoothmodel 9", "smoothmodel x", "simplifymodel lots", "softedges 900"):
        steps = len(prj._undo)
        win.run_command(bad)
        assert len(prj._undo) == steps, bad
    b = prj.add_building(box(10, 0, 13, 2), 3.0)
    win._after_model_change()
    select(win, (), [b.id])
    monkeypatch.setattr(win, "_md_ask", lambda *a: {"levels": 1, "sharp": True, "angle": 30.0})
    win.run_command("smoothmodel")
    assert prj.buildings == [] and len(win.selected_models) == 1
    win.face_style = "textured"


def test_save_lines_and_reopen(win, tmp_path):
    import ezdxf

    from postterra_sketchmapper.project import Project

    prj = win.project
    win.run_command(f"linesdxf {tmp_path / 'x.dxf'}")
    assert "no 3D lines" in said(win)
    line(prj, [[0, 0, 0], [4, 0, 2]])
    win.run_command(f"linesdxf {tmp_path / 'x'}")
    assert len(ezdxf.readfile(tmp_path / "x.dxf").modelspace()) == 1
    prj.save(tmp_path / "a.ptsm")
    win.project = Project.open(tmp_path / "a.ptsm")
    win._after_model_change()
    assert len(win._md_drawn) == 1


def test_every_command_on_an_empty_project_and_the_dialogs(win, monkeypatch):
    monkeypatch.setattr(md.AskDialog, "exec", lambda self: 0)  # (never a real window)
    monkeypatch.setattr(md.QtWidgets.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    prj = win.project
    steps = len(prj._undo)
    for name, *_ in md.COMMANDS:
        assert win.run_command(name), name
        assert said(win)
        win.set_mode("select")
    assert len(prj._undo) == steps and prj.models == []
    dlg = md.AskDialog(win, "T", "N", [("a", "A", "whole", 3, (1, 5)), ("b", "B", "yes", True, None),
                                       ("c", "C", "text", "x", None), ("d", "D", "number", 2.0, (0, 9))], "OK")
    assert dlg.values() == {"a": 3, "b": True, "c": "x", "d": 2.0}
    dlg.deleteLater()


def test_right_click_on_lines_and_faces(win):
    from PySide6 import QtWidgets

    prj = win.project
    a, b = line(prj, [[0, 0, 0], [4, 0, 0]]), line(prj, [[4, 0, 0], [4, 5, 0]])
    f = face_make.auto_face(prj, [[0, 0, 5], [1, 0, 5], [1, 1, 5]], True)["faces"][0]
    win._after_model_change()
    for ids, word in (([a, b], "Join Lines into a Curve"), ([f], "Give It Thickness")):
        select(win, ids)
        menu = QtWidgets.QMenu()
        win._ext_context_items(menu)
        assert word in [x.text() for x in menu.actions()]


def test_lines_are_never_merged_into_a_surface_where_they_would_not_show(win):
    prj = win.project
    a, b = line(prj, [[0, 0, 0], [4, 0, 0]]), line(prj, [[4, 0, 0], [4, 5, 0]])
    f = face_make.auto_face(prj, [[0, 0, 5], [1, 0, 5], [1, 1, 5]], True)["faces"][0]
    win._after_model_change()
    select(win, [a, f])
    assert not win.merge_selected() and "Make Group" in said(win) and len(prj.models) == 3
    select(win, [a, b])
    assert win.merge_selected() and len(lines3d.line_models(prj)) == 1


def test_a_line_under_way_never_goes_into_another_project(win):
    from postterra_sketchmapper.project import Project

    win.run_command("line3d 1,1,1")
    win._cmd_submit("2,2,2")
    other = Project()
    win.project = other
    win._cmd_submit("7,7,7")
    assert len(win._md_state["pts"]) == 1 and win._md_state["project"] is other
    win.escape_pressed()
    assert other.models == []


def test_lines_show_and_can_be_clicked_in_a_plan_view(win):
    prj = win.project
    prj.add_building(box(0, 0, 6, 4), 3.0)
    a = line(prj, [[0, -2, 1], [6, -2, 1]])
    win._after_model_change()
    try:
        win.set_view_count(3)
        win.render_plan()
        plan = next(v for v in win.order if win._is_plan(v))
        assert plan.renderer.HasViewProp(win._md_drawn[a][1])
    finally:
        win.set_view_count(1)
    win.render_plan()


def test_dragging_and_painting_a_line(win):
    prj = win.project
    a = line(prj, [[0, 0, 1], [6, 0, 1]])
    win._after_model_change()
    look(win)
    select(win, [a])
    win.move_selected(0, 0, 2) if hasattr(win, "move_selected") else prj.move_items([], [a], 0, 0, 2)
    win._after_model_change()
    assert runs(prj)[0][0][0][2] == pytest.approx(3)
    from postterra_sketchmapper.design_materials import paint_models

    rows = [len(P) for P, _c in runs(prj)]
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2] = 200
    paint_models(prj, [a], img, (1.0, 1.0))
    win._after_model_change()
    assert [len(P) for P, _c in runs(prj)] == rows
    assert tuple(win._md_drawn[a][1].prop.color.int_rgb) == (100, 100, 100)
    prj.set_model_color(a, (200, 10, 10))
    win._after_model_change()
    assert tuple(win._md_drawn[a][1].prop.color.int_rgb) == (200, 10, 10)


def test_the_menu(win):
    texts = [a.text() for a in win.md_menu.actions() if not a.isSeparator()]
    assert len(texts) == len(set(texts)) == 17 and win.md_menu.menuAction() in win._menu_named("Tools").actions()
    assert loft.ring_mesh(1, 0.2)[1].shape[1] == 3
