"""The second half of Tools > Faces and Edges in the window (ui/shape_tools.py): Follow Me and carving along lines and
edges, Bend/Taper/Twist, lines on a terrain, section groups, doors that fit an opening, glue."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, face_make, lines3d, opening_fit, solid
from postterra_sketchmapper.loaders import MeshPart
from test_drape_section import hills
from test_face_editing import box_model, event, win  # noqa: F401 (win is a fixture)
from test_more_drawing import look, made, px, said, select  # noqa: F401 (made is a fixture)

S = (0, -1, 0)


def click(w, at):
    x, y = px(w, at)
    event(w, x, y)
    return w.click_at(x, y, keys=False)


def volume(prj, bid):
    return prj.view_solid(bid).volume()


def drag_move(w, at, to):
    look(w)  # (the bars of the group shown at the side changed the view)
    w.set_mode("movebld")
    x, y = px(w, at)
    event(w, x, y)
    assert w._begin_drag(x, y)
    x, y = px(w, to)
    event(w, x, y)
    w._drag_update(x, y)
    w._end_drag()


def test_menu_holds_them_and_they_refuse_kindly(win):
    names = [a.text() for a in win.fe_menu.actions()]
    for name in ("Follow Lines or Edges", "Carve along Lines or Edges", "Bend…", "Taper…", "Twist…",
                 "Lines onto Terrain", "Cut Terrain along Outline", "Group from Section Cut", "Fit into an Opening",
                 "Unglue", "Glue to the Wall"):
        assert names.count(name) == 1
    for cmd in ("followpath", "carvepath", "bendmodel", "tapermodel", "twistmodel", "drapelines", "cutterrain",
                "sectionlines", "fitopening", "unglue", "glueagain"):  # in an empty project
        steps = len(win.project._undo)
        win.statusBar().clearMessage()
        win.run_command(cmd)
        assert len(said(win)) > 20 and len(win.project._undo) == steps and win._st_wait is None, cmd


def test_a_free_face_runs_along_selected_lines(win):
    prj = win.project
    line = lines3d.add_lines(prj, [(np.array([(0, 0, 0), (0, 5, 0), (4, 5, 0.0)]), False)])
    f = face_make.add_face(prj, face_make.Plane.of((0, 0, 0), S), box(-.2, -.2, .2, .2))
    win._after_model_change()
    select(win, mids=[line.id, f.id])
    steps = len(prj._undo)
    win.run_command("followpath")
    m = prj.models[-1]
    lo, hi = m.bounds()
    assert "Follow Me done" in said(win) and len(prj._undo) == steps + 1
    assert np.allclose(lo, (-.2, 0, -.2), atol=1e-6) and np.allclose(hi, (4, 5.2, .2), atol=1e-6)


def test_a_clicked_face_runs_along_chosen_edges_and_esc_leaves(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    crate = box_model(prj, box(8, 0, 8.3, .3), 2.7, 3)
    win._after_model_change()
    look(win)
    part = ("b", b.id, "walls")
    s = win._fs_solid(part)
    top = s.face_at((3, 2, 3), (0, 0, 1))
    win._fs_set({(part, top)})
    win.run_command("followpath")
    assert "click the face" in said(win) and win._st_wait is not None
    win.escape_pressed()
    assert win._st_wait is None and win._fs_faces  # only the waiting ended
    win.run_command("followpath")
    win.click_at(3, 3, keys=False)  # the sky
    assert win._st_wait is not None and "Click a flat face" in said(win)
    assert click(win, (8.15, 0, 2.85)) and "Follow Me done" in said(win), said(win)
    m = prj.models[-1]
    assert m.id != crate.id and prj.attached[m.id] == b.id and win._st_wait is None and not win._fs_chosen()


def test_carving_along_edges(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    f = face_make.add_face(prj, face_make.Plane.of((3, 2, 3), S), box(-.5, -.5, .5, .5))
    line = lines3d.add_lines(prj, [(np.array([(3, 0, 3), (3, 5, 3.0)]), False)])
    win._after_model_change()
    select(win, mids=[line.id, f.id])
    win.run_command("carvepath")
    assert "Select that building" in said(win)
    select(win, bids=[b.id], mids=[line.id, f.id])
    steps = len(prj._undo)
    win.run_command("carvepath")
    assert "Carved" in said(win), said(win)
    left = [volume(prj, x.id) for x in prj.buildings]
    assert sum(left) == pytest.approx(90 - 1 * .5 * 5, abs=0.06) and len(prj._undo) == steps + 1
    prj.undo()
    assert volume(prj, b.id) == pytest.approx(90)


def test_bend_taper_twist(win):
    prj = win.project
    m = box_model(prj, box(0, 0, 1, 1), 0, 6)
    b = prj.add_building(box(4, 0, 6, 2), 6, base_z=0.0)
    win._after_model_change()
    select(win, mids=[m.id])
    win.run_command("tapermodel 50 z")
    V = prj.model(m.id).world_mesh()[0]
    assert np.allclose(np.ptp(V[V[:, 2] > 5.99], axis=0), (.5, .5, 0), atol=1e-6) and "50 %" in said(win)
    win.run_command("twistmodel 90 z 8")
    win.run_command("bendmodel 90 z x 10")
    assert "Bent 90" in said(win) and prj.model(m.id).bounds()[1][2] < 5
    for bad in ("bendmodel hello", "bendmodel 1 2 3", "twistmodel 90 x y", "tapermodel nan", "bendmodel 90 z z"):
        steps = len(prj._undo)
        win.run_command(bad)
        assert len(prj._undo) == steps, bad
    select(win, bids=[b.id])
    asked = []
    win._md_ask = lambda title, note, fields, button: asked.append((title, note)) or {"amount": "30", "axis": "z",
                                                                                     "steps": "6"}
    win.run_command("twistmodel")
    del win._md_ask
    assert asked[0][0] == "Twist" and "become models" in asked[0][1] and not prj.buildings and len(prj.models) == 2
    assert "is a model now" in said(win)


def test_lines_on_the_terrain_and_cutting_it(win):
    prj = win.project
    t = hills(prj)
    line = lines3d.add_lines(prj, [(np.array([(4, 4, 9), (12, 4, 9), (12, 11, 9), (4, 11, 9.0)]), True)])
    win._after_model_change()
    select(win, mids=[line.id])
    win.run_command("drapelines")
    assert "Lines on the terrain" in said(win) and lines3d.is_lines(prj.models[-1])
    select(win, mids=[line.id])
    win.run_command("cutterrain")
    assert "cut along the outline" in said(win) and len(prj.model(t.id).parts) == 2, said(win)
    # the Paint Bucket paints the inside alone
    win._current_material = lambda: ("Grass", np.arange(48, dtype=np.uint8).reshape(4, 4, 3) * 5)
    assert win._paint_part_click({"mid": t.id, "part": 1, "bid": None})
    del win._current_material
    parts = prj.model(t.id).parts
    assert parts[1].image is not None and parts[0].image is None
    select(win, mids=[t.id])
    win.run_command("cutterrain")
    assert "closed line" in said(win)


def test_a_chosen_face_drops_its_outline(win):
    prj = win.project
    hills(prj)
    b = prj.add_building(box(5, 5, 9, 8), 6, base_z=3.0)
    win._after_model_change()
    part = ("b", b.id, "walls")
    f = win._fs_solid(part).face_at((7, 6, 9), (0, 0, 1))
    win._fs_set({(part, f)})
    win.run_command("drapelines")
    P, closed = lines3d.runs_of(prj.models[-1])[0]
    assert closed and np.allclose([P[:, :2].min(axis=0), P[:, :2].max(axis=0)], [(5, 5), (9, 8)], atol=1e-6)


def test_section_group(win):
    prj = win.project
    prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    prj.add_section_plane((3, 2, 1), (0, 1, 0))
    win._after_model_change()
    win.run_command("sectionlines")
    assert len(prj.groups) == 1 and win.selected_group_ids() == [prj.groups[0].id] and "1 face " in said(win)


def holed(prj):
    b = prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    prj.draw_on_face(b.id, (3, 0, 1.5), S, [(2, 0, 1), (4, 0, 1), (4, 0, 2.5), (2, 0, 2.5)])
    prj.push_pull_face(b.id, (3, 0, 1.5), S, -.4)
    return b


def test_a_model_fits_the_recess_clicked(win):
    prj = win.project
    b = holed(prj)
    m = box_model(prj, box(9, 0, 10, .1), 0, 2)
    win._after_model_change()
    look(win)
    select(win, bids=[b.id])
    win.run_command("fitopening")
    assert "Make into a Model" in said(win) and win._st_wait is None
    select(win, mids=[m.id])
    win.run_command("fitopening")
    assert click(win, (3, .4, 1.7)) and "fills the recess" in said(win), said(win)
    lo, hi = prj.model(m.id).bounds()
    assert np.allclose((lo[0], lo[2], hi[0], hi[2]), (2, 1, 4, 2.5), atol=1e-6) and win._st_wait is None
    assert win._selection()[1] == {m.id} or set(win._selection()[1]) == {m.id}


def test_a_glued_window_slides_and_unglue_lets_it_go(win):
    prj = win.project
    b = prj.add_building(box(0, 0, 6, 5), 3, base_z=0.0)
    v, f, _ = solid.Solid.from_prism(box(20, 20, 21, 20.1), 0, 1).triangles()
    m = prj._add_geo_model("W", [MeshPart(vertices=v, faces=f, color=(9, 9, 9), name="w")], "x")
    prj.make_component([], [m.id], "Win", glue="vertical")
    a, axis = prj.glue_matrix("Win", (1, 0, 1), S)
    g = prj.place_component("Win", a, glue_axis=axis)
    prj.move_items([], prj.group_items(g.id)[1], 0, -.1, 0)  # in front of the wall, so that a press meets it
    prj.group(g.id).matrix[1, 3] = 0.0
    win._after_model_change()
    look(win)
    win.select_group(g.id)

    def spot():
        return np.array(prj.model(prj.group(g.id).models[0]).bounds()[0])
    at = spot()
    drag_move(win, at + (.5, 0, .5), at + (2.5, -1.5, .5))
    moved = spot() - at
    assert abs(moved[1]) < 1e-9 and moved[0] > .5 and "along its wall" in said(win)
    win.set_mode("select")
    win.select_group(g.id)
    at = spot()
    for key in ("up", "down", "left", "right"):
        assert win.nudge_selection(key) and abs(spot()[1] - at[1]) < 1e-9
    assert "item_pose" not in vars(prj)
    win.run_command("unglue")
    assert "Unglued" in said(win) and opening_fit.glued_normal(prj, [], prj.group(g.id).models) is None
    win.select_group(g.id)
    at = spot()
    drag_move(win, at + (.5, 0, .5), at + (.5, -4, .5))  # out in the yard (over the wall the mouse catches the wall)

    assert abs(spot()[1] - at[1]) > .05
    prj.move_items([], prj.group(g.id).models, *(at + (0, -.1, 0) - spot()))  # near the wall again
    win._after_model_change()
    win.select_group(g.id)
    win.set_mode("select")
    win.select_group(g.id)
    win.run_command("glueagain")
    assert "Glued" in said(win), said(win)
    assert b.id == opening_fit.wall_of(prj, prj.group(g.id))[0]


def test_a_placed_window_design_fits_too(win):
    prj = win.project
    b = holed(prj)
    key = next(k for k, d in ds.BY_KEY.items() if d.place == "wall")
    _b, g, _m = ds.place_in_wall(prj, key, b.id, (6, 2.5, 1.5), (1, 0, 0))
    win._after_model_change()
    look(win)
    win.select_group(g.id)
    win.run_command("fitopening")
    click(win, (3, .4, 1.7))
    P = prj._items_points(*prj.group_items(g.id))
    assert np.allclose((P[:, 0].min(), P[:, 2].min(), P[:, 0].max(), P[:, 2].max()), (2, 1, 4, 2.5), atol=1e-6), said(win)
