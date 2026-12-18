"""Explode a building as SketchUp does (video of 17 December: the Eraser was clicked on a pulled out rectangle again
and again and nothing went): its walls and roof become one shape of loose faces and edges. One click in Select takes
one face or edge, Delete takes just that, and the Eraser takes one edge, never the whole house."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import face_pick as fp
from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project, SurfaceTexture, _solid_of


def picture(*rgb):
    return SurfaceTexture(np.full((8, 8, 3), rgb, np.uint8), 1.0, 1.0, "paint")


def house(prj, depth=0.22, roof=True):
    """The video's house: walls, a gable roof, and a door-like rectangle pulled out at the foot of the front wall."""
    b = prj.add_building(box(0, 0, 12, 8), 4.0)
    if roof:
        prj.set_roof(b.id, roofs.RoofSpec("gable"))
    if depth:
        prj.cut_shape(b.id, (5, 0, 1), (0, -1, 0), [(4, 0, 0), (6, 0, 0), (6, 0, 2), (4, 0, 2)], depth)
    return prj.building(b.id)


@pytest.fixture
def prj():
    p = Project()
    p.new_scene()
    return p


def face(s, point, normal):
    f = s.face_at(np.asarray(point, float), np.asarray(normal, float), tol=0.02)
    assert f is not None
    return int(f)


def edge(s, a, b, tol=0.05):
    e = fp.find_edge(s, a, b, tol=tol)
    assert e is not None
    return e


# ---------------------------------------------------------------------------------------------- the project
def test_the_house_becomes_one_shape_of_loose_faces(prj):
    b = house(prj)
    looks = roofs.whole(b)
    steps = len(prj._undo)
    got = prj.explode_building(b.id)
    assert got.id == b.id and got.exploded and got.roof is None and len(prj._undo) == steps + 1
    assert got.solid.is_closed() and len(got.solid.faces) == len(looks.faces)
    assert np.allclose(got.solid.vertices.max(axis=0), looks.vertices.max(axis=0))  # nothing moved
    prj.undo()
    assert not prj.building(b.id).exploded and prj.building(b.id).roof is not None


def test_a_plain_block_explodes_too_and_goes_back_to_whole(prj):
    b = house(prj, depth=0, roof=False)
    assert b.solid is None
    b = prj.explode_building(b.id)
    assert b.exploded and len(b.solid.faces) == 6
    with pytest.raises(ValueError, match="already"):
        prj.explode_building(b.id)
    b = prj.make_building_whole(b.id)
    assert not b.exploded and len(b.solid.faces) == 6
    with pytest.raises(ValueError, match="one piece"):
        prj.make_building_whole(b.id)


def test_a_locked_building_stays(prj):
    b = house(prj)
    prj.layer(b.layer).locked = True
    steps = len(prj._undo)
    with pytest.raises(ValueError, match="locked"):
        prj.explode_building(b.id)
    assert len(prj._undo) == steps and prj.building(b.id).roof is not None


def eaves(s):
    """(a point, the normal) under the front eaves of the exploded house."""
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] < -0.5 and s.normal(f)[1] < -0.1)
    return fp.inside_point(s, f), s.normal(f).copy()


def test_the_paint_stays_where_it_was(prj):
    b = house(prj)
    red, blue, tiles = picture(200, 0, 0), picture(0, 0, 200), picture(90, 60, 30)
    prj.building_textures[b.id] = {"roof": tiles}
    s = b.roof.solid
    front, back = (next(f for f in range(len(s.faces)) if s.normal(f) @ (0, y, 0.866) > 0.99) for y in (-0.5, 0.5))
    prj.building_face_textures[b.id] = {prj.face_key_at(b.id, (5, -0.22, 1), (0, -1, 0)): red,
                                        f"roof_solid:{front}": blue}
    b = prj.explode_building(b.id)

    def at(p, n):
        return prj.face_texture_at(b.id, p, n)
    assert at((5, -0.22, 1), (0, -1, 0)) is red
    assert at(fp.inside_point(s, front), s.normal(front)) is blue
    assert at(fp.inside_point(s, back), s.normal(back)) is tiles
    assert at(*eaves(b.solid)) is tiles  # under the eaves it still looks like the roof
    assert at((2, 0, 1), (0, -1, 0)) is None  # an unpainted wall stays the walls' colour


def test_under_the_eaves_keeps_the_roof_s_colour(prj):
    from postterra_sketchmapper.outlines import ROOF, WALL

    prj.colors.update({WALL: (240, 240, 240), ROOF: (150, 80, 60)})
    b = prj.explode_building(house(prj).id)
    look = prj.face_texture_at(b.id, *eaves(b.solid))
    assert look is not None and tuple(look.image[0, 0]) == (150, 80, 60)


def test_with_one_colour_for_all_no_paint_is_added(prj):
    for k in prj.colors:
        prj.colors[k] = (255, 255, 255)
    b = prj.explode_building(house(prj).id)
    assert b.id not in prj.building_face_textures


def test_it_is_kept_in_the_file(prj, tmp_path):
    b = house(prj)
    whole = prj.add_building(box(20, 0, 24, 4), 3.0)
    prj.explode_building(b.id)
    path = tmp_path / "a.ptsm"
    prj.save(path)
    again = Project.open(path)
    assert again.building(b.id).exploded and not again.building(whole.id).exploded
    from postterra_sketchmapper.project import _building_row

    assert "exploded" not in _building_row(prj.building(whole.id))  # files without one stay as they were


def test_a_new_roof_goes_on_an_exploded_house(prj):
    b = prj.explode_building(house(prj).id)
    prj.set_roof(b.id, roofs.RoofSpec("hip"))
    b = prj.building(b.id)
    assert b.roof is not None
    b = prj.explode_building(b.id)  # and it comes apart again
    assert b.roof is None and b.exploded and b.solid.is_closed()


def test_copies_of_a_component_come_apart_with_it(prj):
    b = house(prj)
    _d, g = prj.make_component([b.id], [], "House")
    prj.copy_items([b.id], [], 0, 20)
    copies = [x for x in prj.buildings if x.id != b.id]
    assert len(copies) == 1 and not copies[0].exploded
    prj.explode_building(b.id)
    assert prj.sync_definition(g.id)
    assert len(prj.buildings) == 2 and all(x.exploded and x.roof is None for x in prj.buildings)
    prj.make_building_whole(b.id)
    assert prj.sync_definition(g.id) and not any(x.exploded for x in prj.buildings)


# ---------------------------------------------------------------------------------------------- one edge of a shape
def test_the_line_where_a_shape_meets_its_wall_takes_the_shape_and_closes_the_wall(prj):
    for depth in (0.22, -0.22):
        b = prj.explode_building(house(prj, depth).id)
        s = b.solid
        z = float(s.loop_points(face(s, (5, -depth, 1), (0, -1, 0)))[:, 2].min())
        out, what = fp.without(s, (), [edge(s, (4, 0, z), (4, 0, 2))])
        assert out.is_closed() and len(out.faces) == len(s.faces) - 5 and what["open"] == 0 and what["closed"] == 1
        front = out.polygon2d(face(out, (5, 0, 1), (0, -1, 0)))[0]
        assert front.area == pytest.approx(48.0) and not front.interiors


def test_another_edge_of_the_shape_takes_its_two_faces(prj):
    s = prj.explode_building(house(prj).id).solid
    z = float(s.loop_points(face(s, (5, -0.22, 1), (0, -1, 0)))[:, 2].min())
    out, what = fp.without(s, (), [edge(s, (4, -0.22, z), (4, -0.22, 2))])
    assert len(out.faces) == len(s.faces) - 2 and what["faces"] == 2 and what["open"] == 1
    # the three sides left go too: the hole in the wall stays, and its line closes it
    left = [f for f in range(len(out.faces)) if out.loop_points(f)[:, 1].min() < -0.2
            and out.loop_points(f)[:, 2].max() < 2.1]
    out, _ = fp.without(out, left)
    assert len(out.faces) == len(s.faces) - 5 and not out.is_closed()
    out, what = fp.without(out, (), [edge(out, (4, 0, z), (4, 0, 2))])
    assert out.is_closed() and what["closed"] == 1 and what["faces"] == 0


def test_a_hole_right_through_closes_on_both_sides(prj):
    b = prj.add_building(box(0, 0, 6, 1), 4.0)
    prj.cut_shape(b.id, (3, 0, 2), (0, -1, 0), [(2, 0, 1), (4, 0, 1), (4, 0, 3), (2, 0, 3)], 0.0, through=True)
    s = _solid_of(prj.building(b.id))
    assert len(s.faces) == 10
    out, what = fp.without(s, (), [edge(s, (2, 0, 1), (2, 0, 3))])
    assert out.is_closed() and len(out.faces) == 6 and what["closed"] == 2


def test_the_foot_of_a_house_on_a_step_takes_one_wall_not_the_house(prj):
    b = prj.add_building(box(0, 0, 12, 10), 0.3)
    prj.cut_shape(b.id, (6, 5, 0.3), (0, 0, 1), [(1, 1, 0.3), (11, 1, 0.3), (11, 9, 0.3), (1, 9, 0.3)], 5.0)
    s = _solid_of(prj.building(b.id))
    out, what = fp.without(s, (), [edge(s, (1, 1, 0.3), (11, 1, 0.3))])
    assert what["faces"] == 1 and len(out.faces) == len(s.faces) - 1


# ---------------------------------------------------------------------------------------------- the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def aim(win, position=(1, -12, 5), focal=(5, 0, 1.5), size=(800, 600)):
    win.plotter.ren_win.SetSize(*size)
    cam = win.plotter.camera
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()


def px(win, p):
    from postterra_sketchmapper.gui import _world_to_display

    return tuple(float(v) for v in _world_to_display(win.plotter, p, win.plotter.renderer))


def said(win):
    return win.statusBar().currentMessage()


def later(win):
    """A click that is no part of a double click."""
    win._fs_clicks = win._last_click = None


@pytest.fixture
def exploded(win):
    b = house(win.project)
    win._after_model_change()
    aim(win)
    win._set_selection({b.id}, set())
    assert win.explode_act.isEnabled()
    assert win.explode_selected()
    return win, b.id


def test_explode_works_on_a_selected_building(exploded):
    win, bid = exploded
    b = win.project.building(bid)
    assert b.exploded and b.roof is None and win._selection()[0] == [bid]
    assert "one face or edge" in said(win)
    assert not win.explode_act.isEnabled()  # it is apart already
    assert win.whole_act.isEnabled()
    win.undo()
    assert not win.project.building(bid).exploded


def test_one_click_takes_one_face_three_the_whole(exploded):
    win, bid = exploded
    later(win)
    assert win.click_at(*px(win, (5, -0.22, 1.0)))
    assert len(win._fs_faces) == 1 and not win._has_selection()
    later(win)
    assert win.click_at(*px(win, (4, -0.22, 1.0)))
    assert len(win._fs_edges) == 1 and not win._fs_faces
    later(win)
    for _ in range(3):
        win.click_at(*px(win, (2, 0, 1.0)))
    assert win._selection()[0] == [bid] and not win._fs_chosen()


def test_other_buildings_are_still_taken_whole(exploded):
    win, _bid = exploded
    other = win.project.add_building(box(14, 0, 18, 4), 3.0)
    win._after_model_change()
    aim(win, (16, -14, 5), (16, 0, 1.5))
    later(win)
    win.click_at(*px(win, (16, 0, 1.5)))
    assert win._selection()[0] == [other.id] and not win._fs_chosen()


def test_delete_takes_one_face_only(exploded):
    win, bid = exploded
    n = len(win.project.building(bid).solid.faces)
    later(win)
    win.click_at(*px(win, (5, -0.22, 1.0)))
    win.delete_selection()
    b = win.project.building(bid)
    assert len(b.solid.faces) == n - 1 and not b.solid.is_closed() and b.exploded


def test_the_delete_key_is_on_for_a_chosen_face_and_takes_it(exploded):
    """Pressing Delete runs delete_act; it was off while only faces were chosen, so the key did nothing."""
    win, bid = exploded
    later(win)
    assert win.click_at(*px(win, (5, -0.22, 1.0)))
    assert len(win._fs_faces) == 1 and win.delete_act.isEnabled()
    faces = len(win.project.building(bid).solid.faces)
    win.delete_act.trigger()
    assert len(win.project.building(bid).solid.faces) == faces - 1 and "deleted" in said(win)
    assert not win._fs_chosen() and not win.delete_act.isEnabled()


def test_the_delete_key_is_on_for_a_face_of_a_whole_building_too(win):
    b = house(win.project)
    win._after_model_change()
    win._fs_set({(("b", b.id, "walls"), 0)})
    assert win.delete_act.isEnabled()
    win._fs_clear()
    assert not win.delete_act.isEnabled()


def test_the_eraser_takes_the_pulled_out_rectangle_not_the_house(exploded):
    win, bid = exploded
    prj = win.project
    n, steps = len(prj.building(bid).solid.faces), len(prj._undo)
    win.set_mode("eraser")
    assert win.click_at(*px(win, (5, -0.22, 1.0)))  # the middle of a face: that face only (the owner, 18 Dec)
    assert len(prj.building(bid).solid.faces) == n - 1 and len(prj._undo) == steps + 1
    win.undo()
    aim(win, (9, -12, 3), (5, 0, 1.5))
    assert win.click_at(*px(win, (6, 0, 1.2)))  # where it meets the wall, on the side that is seen
    b = prj.building(bid)
    assert b is not None and b.solid.is_closed() and len(b.solid.faces) == n - 5 and len(prj._undo) == steps + 1
    win.undo()
    assert win.click_at(*px(win, (6, -0.22, 1.2)))  # its own corner: that edge with its two faces
    assert len(prj.building(bid).solid.faces) == n - 2


def test_the_eraser_takes_an_edge_of_the_outline(exploded):
    win, bid = exploded
    n = len(win.project.building(bid).solid.faces)
    win.set_mode("eraser")
    aim(win, (6, -30, 2), (6, 0, 2))
    x, y = px(win, (0, 0, 1.5))
    assert win.click_at(x - 3, y)  # just outside the house, beside its corner
    b = win.project.building(bid)
    assert b is not None and len(b.solid.faces) < n


def test_a_sweep_takes_the_edges_it_crosses_in_one_step(exploded):
    win, bid = exploded
    prj = win.project
    n, steps = len(prj.building(bid).solid.faces), len(prj._undo)
    win.set_mode("eraser")
    x, y = px(win, (3.5, 0, 1.0))
    x2, y2 = px(win, (5.0, -0.22, 1.0))
    assert win._begin_eraser_drag(x, y)
    win._drag_update(x2, y2)
    assert prj.building(bid) is not None and len(prj.building(bid).solid.faces) == n  # not yet: lit up
    marks = (win._drag or {}).get("ig_marks", {})  # the Eraser marks what it will take in red (ui/inge_eraser.py)
    assert win._fs_edges or any(k[0] == "loose" for k in marks)
    win._end_drag()
    b = prj.building(bid)
    assert b is not None and b.solid.is_closed() and len(b.solid.faces) == n - 5
    assert len(prj._undo) == steps + 1 and not win._fs_chosen()


def test_esc_in_a_sweep_keeps_everything(exploded):
    win, bid = exploded
    prj = win.project
    n, steps = len(prj.building(bid).solid.faces), len(prj._undo)
    win.set_mode("eraser")
    assert win._begin_eraser_drag(*px(win, (3.5, 0, 1.0)))
    win._drag_update(*px(win, (5.0, -0.22, 1.0)))
    win._cancel_active_drag()
    assert len(prj.building(bid).solid.faces) == n and len(prj._undo) == steps and not win._fs_chosen()


def test_an_edge_of_a_whole_building_takes_its_faces_and_explodes_it_in_one_step(win):
    """SketchUp's Eraser (the owner's video of 18 December): no need to Explode first."""
    b = house(win.project)
    n = len(win.project.view_solid(b.id).faces)
    win._after_model_change()
    aim(win, (9, -12, 3), (5, 0, 1.5))
    win.set_mode("eraser")
    steps = len(win.project._undo)
    assert win.click_at(*px(win, (6, -0.22, 1.2)))
    nb = win.project.building(b.id)
    assert nb.exploded and len(nb.solid.faces) < n and len(win.project._undo) == steps + 1
    win.undo()
    assert not win.project.building(b.id).exploded


def test_make_whole_again(exploded):
    win, bid = exploded
    win.whole_act.trigger()
    assert not win.project.building(bid).exploded
    later(win)
    win.click_at(*px(win, (2, 0, 1.0)))
    assert win._selection()[0] == [bid] and not win._fs_chosen()


def test_in_a_group_it_is_one_thing_until_the_group_is_open(exploded):
    win, bid = exploded
    assert win.make_group_dialog(name="House")
    g = win.project.groups[0]
    win._set_selection(set(), set())
    later(win)
    win.click_at(*px(win, (2, 0, 1.0)))
    assert win._selection()[0] == [bid] and not win._fs_chosen()
    win.open_group(g.id)
    later(win)
    win.click_at(*px(win, (2, 0, 1.0)))
    assert len(win._fs_faces) == 1


def test_the_panel_offers_it(win):
    from PySide6 import QtWidgets

    b = house(win.project)
    win._after_model_change()
    win._set_selection({b.id}, set())

    def names(lay):
        out = set()
        for i in range(lay.count()):
            it = lay.itemAt(i)
            if it.layout() is not None:
                out |= names(it.layout())
            elif isinstance(it.widget(), QtWidgets.QPushButton):
                out.add(it.widget().text())
        return out
    win._fill_entity()
    assert "Explode" in names(win.ei_box) and "Make Whole" not in names(win.ei_box)
    win.explode_selected()
    win._fill_entity()
    assert "Explode" not in names(win.ei_box) and "Make Whole" in names(win.ei_box)


def test_many_at_once_are_one_step_and_one_redraw(win, monkeypatch):
    prj = win.project
    ids = [prj.add_building(box(6 * i, 0, 6 * i + 4, 4), 3.0).id for i in range(12)]
    win._after_model_change()
    win._set_selection(set(ids), set())
    steps, count, usual = len(prj._undo), [], prj._rebuild
    monkeypatch.setattr(prj, "_rebuild", lambda *a, **k: (count.append(1), usual(*a, **k))[1])
    assert win.explode_selected() and "12 buildings" in said(win)
    assert all(b.exploded for b in prj.buildings) and len(prj._undo) == steps + 1
    assert len(count) <= 2, f"the model was rebuilt {len(count)} times"
    win._set_selection(set(ids), set())
    assert win.make_whole_selected() and not any(b.exploded for b in prj.buildings)
    assert len(prj._undo) == steps + 2


def test_one_that_is_locked_keeps_all_as_they_were(prj):
    a, b = (prj.add_building(box(x, 0, x + 4, 4), 3.0) for x in (0, 10))
    prj.add_layer("Shut")
    prj.move_to_layer([b.id], [], "Shut")
    prj.layer("Shut").locked = True
    with pytest.raises(ValueError, match="locked"):
        prj.explode_buildings([a.id, b.id])
    assert not prj.building(a.id).exploded
